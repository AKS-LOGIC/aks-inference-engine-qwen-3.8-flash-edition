//! Single-path loader for optimal Wave-8 `.aksie` containers (`DevelopingDad-opt-v1.aksie`).
//!
//! Enforces the locked single-path container schema BEFORE uploading a single byte to GPU:
//! - Native `MXFP8` (`F8_E4M3` + `U8` `UE8M0/32` scale) for `lm_head` (`head_fp8 = true`),
//!   all 97 Hyper-Connection mixers (`hc_fp8 = true`), and all 48 dense trunk layers
//!   (`trunk_nvfp4 = false`).
//! - Pre-tiled `NVFP4_TILED` + `E4M3_TILED` + container `F32` `weight_scale_2` for all
//!   routed MoE experts (zero `AKS_UNCALIBRATED` fallback).
//! - Zero `mtp.*` tensors (`AKS_MTP` refused at boot).
//! - Host-mapped `PleResidency::Hmm` ONLY for the 28.8 GB PLE n-gram table (`0 B` in VRAM;
//!   `AKS_PLE_VRAM` and `AKS_PLE_HMM=0` refused at boot).

use aks_core::container::{AksieMetadata, AksieReader};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Selected PLE table residency: Wave-8 single-path serves host-mapped HMM ONLY (`0 B` in VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleResidency {
    Hmm,
}

impl PleResidency {
    fn select(hmm: Option<&str>, vram: Option<&str>) -> Result<Self> {
        let vram_enabled = vram
            .map(|value| {
                let s = value.trim();
                !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false")
            })
            .unwrap_or(false);
        ensure!(
            !vram_enabled,
            "GUARD tag=L7_PLE_TABLE_VRAM site=PleResidency::from_env verdict=REFUSE: \
             Wave-8 single-path refuses PLE residency Vram (AKS_PLE_VRAM={vram:?}): \
             L7 keeps the 28.8 GB n-gram table in host RAM via HMM (0 B VRAM) — unset AKS_PLE_VRAM"
        );
        match hmm.map(str::trim) {
            None | Some("") | Some("1") => Ok(Self::Hmm),
            Some("0") => anyhow::bail!(
                "GUARD tag=AKS_FUSED_PLE_HMM site=PleResidency::from_env verdict=REFUSE: \
                 legacy PleResidency::Cpu (AKS_PLE_HMM=0) is removed in Wave-8 single-path; \
                 unset AKS_PLE_HMM or set AKS_PLE_HMM=1 for host-mapped HMM PLE"
            ),
            Some(value) => anyhow::bail!(
                "invalid AKS_PLE_HMM value {value:?}; Wave-8 single-path expects unset or 1"
            ),
        }
    }

    fn from_env(ctx: &CudaContext) -> Result<Self> {
        let hmm = match std::env::var("AKS_PLE_HMM") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error).context("AKS_PLE_HMM must be valid UTF-8"),
        };
        let vram = match std::env::var("AKS_PLE_VRAM") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error).context("AKS_PLE_VRAM must be valid UTF-8"),
        };
        let pin = match std::env::var("AKS_PLE_PIN") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error).context("AKS_PLE_PIN must be valid UTF-8"),
        };
        let mode = Self::select(hmm.as_deref(), vram.as_deref())?;
        use cudarc::driver::sys::CUdevice_attribute;
        let pageable =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)?;
        let unified =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)?;
        ensure!(
            pageable == 1 && unified == 1,
            "GUARD tag=AKS_FUSED_PLE_HMM site=PleResidency::from_env verdict=REFUSE \
             arm=STAGE_S_PLE_GATHER: PLE residency Hmm requires \
             CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS(88)=1 (got {pageable}) and \
             CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING(41)=1 (got {unified})"
        );
        eprintln!(
            "[aksie loader] PLE residency resolved: {mode:?} (AKS_PLE_HMM={hmm:?} \
             AKS_PLE_VRAM={vram:?} AKS_PLE_PIN={pin:?}) — 16 rows/token x 90 B/row = \
             1440 B/token host RAM read IN PLACE by megakernel over unified addressing (0 B VRAM)"
        );
        Ok(mode)
    }
}

// ---------------------------------------------------------------------------
// C05 — the PLE page-cache warm path: the knob, the residency probe and the
// outcome accounting.
//
// The 28.8 GB n-gram table is read through the container mmap on every token, so
// a boot is either warm (the sweep below has pulled the pages into the page
// cache once — 4.7 s on this box) or cold (the gather pays 16 serialised NVMe
// page faults per token). Before this row neither state was observable and the
// transition between them was not controllable:
//   * nothing measured residency, so "was this boot warm?" was unanswerable;
//   * a failing `pread` returned out of the thread silently, so a 20 GB partial
//     warm printed the same readiness line as a 28.8 GB complete one;
//   * the sweep ran only in a detached thread whose line landed wherever the
//     scheduler put it, so two identical boots did not produce identical logs.
//
// `AKS_PLE_WARM=sync` (the default) runs the sweep inside `load()`, so the
// loader returns only with the table provably resident and a cold boot
// converges on the same post-boot state as a warm one; `off` skips the sweep
// for a cold-boot baseline. The legacy detached `async` warmer is removed.
//
// Host-side only, exactly like the H01 block below it: `mincore(2)` reads the
// kernel's page table for a mapping this process already owns, and the sweep is
// a 2-pass mmap prefault. Nothing here allocates or uploads device memory, so
// D7 and G-PLE (`ple_vram_bytes == 0` while the table is host-resident) hold.
// ---------------------------------------------------------------------------

/// What `AKS_PLE_WARM` asks for. Unset defaults to [`PleWarmMode::Sync`] so
/// the 28.8 GB PLE table is provably resident before the first prefill/decode
/// step at `AGENTS=5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleWarmMode {
    /// Sweep inside `load()`: the loader returns only once the table is resident.
    Sync,
    /// Do not sweep at all — the cold-boot baseline.
    Off,
}

impl PleWarmMode {
    fn select(warm: Option<&str>) -> Result<Self> {
        match warm.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("1") | Some("sync") | Some("join") => Ok(Self::Sync),
            Some("0") | Some("off") | Some("none") | Some("cold") => Ok(Self::Off),
            Some("async") | Some("background") => anyhow::bail!(
                "GUARD tag=AKS_PLE_WARM_ASYNC site=PleWarmMode::select verdict=REFUSE: \
                 legacy async background PLE warmer is removed in Wave-9; \
                 unset AKS_PLE_WARM or set AKS_PLE_WARM=sync"
            ),
            Some(value) => anyhow::bail!(
                "invalid AKS_PLE_WARM value {value:?}; expected unset, sync, or off"
            ),
        }
    }

    fn from_env() -> Result<Self> {
        Self::select(std::env::var("AKS_PLE_WARM").ok().as_deref())
    }

    fn label(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Off => "off",
        }
    }
}

/// What one sweep of the table achieved, in bytes the `pread`s actually
/// returned. Anything short of `expected_bytes` is a shortfall the boot says out
/// loud instead of hiding behind the readiness line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleWarmOutcome {
    pub expected_bytes: u64,
    pub read_bytes: u64,
    pub secs: f64,
}

impl PleWarmOutcome {
    fn shortfall_bytes(&self) -> u64 { self.expected_bytes.saturating_sub(self.read_bytes) }
}

/// A cold/warm classification from a residency measurement, as one stable word
/// the logs can be diffed on. `None` means `mincore` could not answer, which is
/// reported as its own verdict rather than folded into "cold".
fn ple_warm_verdict(resident_bytes: Option<u64>, table_bytes: u64) -> &'static str {
    let Some(resident) = resident_bytes else { return "unmeasured" };
    if table_bytes == 0 {
        return "empty";
    }
    let pct = (resident as u128 * 100) / table_bytes as u128;
    if pct >= 99 { "warm" } else if pct >= 50 { "partial" } else { "cold" }
}

/// The warm path's CLOCK-FREE state, as one stable word two boots can be diffed
/// on. [`PleWarmOutcome::secs`] is wall clock, so the readiness line drifts on
/// every boot and condition 7's "cold boot deterministic" clause cannot be read
/// off it; this classifier is a pure function of the mode, the two byte counts
/// and the residency verdict, so two identical `AKS_PLE_WARM=sync` boots must
/// agree here — any disagreement is the page cache, not the scheduler.
///
/// The distinction that matters for grading is between the last four and the
/// first two: only a state that actually read bytes may report warm-path seconds.
/// `ple_warm_sweep` returns `read_bytes = 0, secs = 0.0` when it cannot reopen the
/// container or its `pread` fails, and the readiness line rendered from that
/// outcome is what `tools/ple_pin_leg.sh:336` feeds to `ple_warm_ms` — a warm path
/// that never happened used to print `in 0.0s (mode=sync)` and therefore PASS the
/// bound at zero. Absence is FAIL (§0.8), so those states emit
/// [`ple_warm_absent_line`] instead, which the leg's regex deliberately cannot
/// match and grades `ple_warm_ms FAIL` naming the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PleWarmState {
    /// `AKS_PLE_WARM=off`: no sweep by policy — the deliberate cold baseline.
    Skipped,
    /// No table bytes to warm: the container carries no `ple_embedding` tensor.
    Empty,
    /// A sweep ran and read nothing: the boot asked to warm and did not.
    Failed,
    /// A sweep ran and a measurable tail of the table never arrived.
    Short,
    /// The whole table was read but `mincore` could not confirm it resident.
    Unconfirmed,
    /// The whole table was read and `mincore` confirms it resident.
    Warmed,
}

impl PleWarmState {
    fn label(self) -> &'static str {
        match self {
            Self::Skipped => "skipped",
            Self::Empty => "empty",
            Self::Failed => "failed",
            Self::Short => "short",
            Self::Unconfirmed => "unconfirmed",
            Self::Warmed => "warmed",
        }
    }

    /// States that read bytes, so states allowed to claim warm-path timing.
    fn has_measured_warm_path(self) -> bool {
        matches!(self, Self::Short | Self::Unconfirmed | Self::Warmed)
    }

    /// States where the unread tail is a fault of the warm path rather than a
    /// policy or a nothing-to-do case, and must therefore be said out loud as a
    /// shortfall — the same set the previous generation printed for, plus
    /// [`Self::Failed`], which previously hid behind a zero-second readiness line.
    fn is_short(self) -> bool { matches!(self, Self::Failed | Self::Short) }
}

/// Classify one warm-path outcome without looking at the clock.
fn ple_warm_state(mode: PleWarmMode, outcome: &PleWarmOutcome, after: Option<u64>) -> PleWarmState {
    if mode == PleWarmMode::Off {
        return PleWarmState::Skipped;
    }
    if outcome.expected_bytes == 0 {
        return PleWarmState::Empty;
    }
    if outcome.read_bytes == 0 {
        return PleWarmState::Failed;
    }
    if outcome.shortfall_bytes() > 0 {
        return PleWarmState::Short;
    }
    if ple_warm_verdict(after, outcome.expected_bytes) == "warm" {
        PleWarmState::Warmed
    } else {
        PleWarmState::Unconfirmed
    }
}

/// Bytes of these mapping-relative spans the kernel holds in the page cache
/// right now. One `mincore(2)` per span and one answer byte per 4 KiB page, so
/// the whole table costs ~7 MB of scratch and no I/O.
fn ple_resident_bytes(reader: &AksieReader, spans: &[(u64, u64)]) -> Option<u64> {
    let base = reader.mapping_base() as u64;
    let mut resident = 0u64;
    for &(start, end) in spans {
        let from = (base + start).div_ceil(PLE_PIN_PAGE) * PLE_PIN_PAGE;
        let to = (base + end) / PLE_PIN_PAGE * PLE_PIN_PAGE;
        if to <= from {
            continue;
        }
        let mut vec = vec![0u8; ((to - from) / PLE_PIN_PAGE) as usize];
        // SAFETY: [from, to) lies inside this process' own read-only file
        // mapping and is page-aligned at both ends, and `vec` has exactly one
        // byte per page in that range, which is what mincore(2) writes there.
        let rc = unsafe {
            libc::mincore(from as *mut libc::c_void, (to - from) as usize, vec.as_mut_ptr())
        };
        if rc != 0 {
            return None;
        }
        resident += vec.iter().filter(|&&b| b & 1 != 0).count() as u64 * PLE_PIN_PAGE;
    }
    Some(resident)
}

/// Per-thread `MADV_WILLNEED` readahead window during Pass 1 of the 2-pass
/// `mmap` prefault (`16 MiB`, aligned to both 4 KiB base pages and 2 MiB THPs).
/// Pipelining one window ahead across worker threads saturates NVMe queue depth
/// while keeping unmapped readahead bounded (~128-256 MiB across 8 threads) so
/// every folio is mapped into CPU PTEs immediately instead of self-evicting in
/// Linux MGLRU tier 0.
const PLE_WARM_WILLNEED_WINDOW: usize = 16 << 20;

/// Post-Pass-2 `mincore(2)` residency floor below which a single targeted retry
/// runs over absent pages only.
const PLE_WARM_RETRY_MIN_RESIDENCY_PCT: u64 = 100;

/// Minimum host `MemAvailable` headroom above the absent (unmapped) PLE bytes
/// required before attempting the targeted absent-page retry pass (`4 GB`).
const PLE_WARM_RETRY_HEADROOM_BYTES: u64 = 4_000_000_000;

/// Read `/proc/meminfo` `MemAvailable` in bytes (`0` if unreadable).
fn read_mem_available_bytes() -> u64 {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    meminfo
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse::<u64>().ok())
        .map(|kib| kib.saturating_mul(1024))
        .unwrap_or(0)
}

/// Decide whether to run the single targeted retry pass over absent `mincore`
/// pages: true only when residency is `< 100%` (`resident < table_bytes`) AND
/// `MemAvailable >= absent_bytes + 4 GB` (already-resident bytes are already
/// mapped in host RAM, so the retry only consumes at most `absent_bytes`
/// additional RAM).
fn ple_warm_should_retry(
    resident_bytes: Option<u64>,
    table_bytes: u64,
    absent_bytes: u64,
    mem_available_bytes: u64,
) -> bool {
    let Some(resident) = resident_bytes else {
        return false;
    };
    if table_bytes == 0 || absent_bytes == 0 {
        return false;
    }
    let under_threshold = (resident as u128).saturating_mul(100)
        < (table_bytes as u128).saturating_mul(PLE_WARM_RETRY_MIN_RESIDENCY_PCT as u128);
    let has_headroom =
        mem_available_bytes >= absent_bytes.saturating_add(PLE_WARM_RETRY_HEADROOM_BYTES);
    under_threshold && has_headroom
}

/// Pure `mincore(2)` bitmap scanner: coalesces contiguous absent (`b & 1 == 0`)
/// 4 KiB pages starting at mapping-relative `span_start` into `(offset, len)`
/// byte runs and returns `(resident_bytes, absent_runs)`.
fn ple_mincore_absent_runs(span_start: u64, bitmap: &[u8]) -> (u64, Vec<(u64, u64)>) {
    let mut resident_pages = 0u64;
    let mut absent: Vec<(u64, u64)> = Vec::new();
    let mut idx = 0usize;
    while idx < bitmap.len() {
        if bitmap[idx] & 1 != 0 {
            resident_pages += 1;
            idx += 1;
        } else {
            let run_start = idx;
            while idx < bitmap.len() && bitmap[idx] & 1 == 0 {
                idx += 1;
            }
            let off = span_start + (run_start as u64) * PLE_PIN_PAGE;
            let len = ((idx - run_start) as u64) * PLE_PIN_PAGE;
            absent.push((off, len));
        }
    }
    (resident_pages * PLE_PIN_PAGE, absent)
}

/// Probe `mincore(2)` across `spans` and return `(resident_bytes, absent_runs)`
/// where every absent run is a mapping-relative page-aligned `(offset, len)`.
fn ple_absent_runs(reader: &AksieReader, spans: &[(u64, u64)]) -> Option<(u64, Vec<(u64, u64)>)> {
    let base = reader.mapping_base() as u64;
    let mut resident = 0u64;
    let mut absent: Vec<(u64, u64)> = Vec::new();
    for &(start, end) in spans {
        let from = (base + start).div_ceil(PLE_PIN_PAGE) * PLE_PIN_PAGE;
        let to = (base + end) / PLE_PIN_PAGE * PLE_PIN_PAGE;
        if to <= from {
            continue;
        }
        let mut vec = vec![0u8; ((to - from) / PLE_PIN_PAGE) as usize];
        // SAFETY: `[from, to)` lies inside this process' own read-only file
        // mapping and is page-aligned at both ends, and `vec` has one byte per page.
        let rc = unsafe {
            libc::mincore(
                from as *mut libc::c_void,
                (to - from) as usize,
                vec.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return None;
        }
        let rel_start = from - base;
        let (span_resident, mut span_absent) = ple_mincore_absent_runs(rel_start, &vec);
        resident += span_resident;
        absent.append(&mut span_absent);
    }
    Some((resident, absent))
}

/// Switch the PLE n-gram table VMA spans to `MADV_RANDOM`, overriding `open()`'s
/// `MADV_SEQUENTIAL` so post-warm random single-row gathers do not trigger
/// sequential readahead. Advisory only; failures are logged and non-fatal.
fn advise_ple_random_spans(mapping_base: *const u8, spans: &[(u64, u64)]) -> (usize, u64) {
    let base = mapping_base as usize;
    let mut hint_spans = 0usize;
    let mut hint_bytes = 0u64;
    for &(start, end) in spans {
        if end <= start {
            continue;
        }
        let addr = (base + start as usize) as *mut libc::c_void;
        // SAFETY: `ple_pin_spans` page-aligns every span and clamps it to
        // `mapping_len()`, so `addr..addr + (end - start)` is wholly inside the
        // mapping `reader` owns; `MADV_RANDOM` only updates VMA readahead flags.
        match unsafe { libc::madvise(addr, (end - start) as usize, libc::MADV_RANDOM) } {
            0 => {
                hint_spans += 1;
                hint_bytes += end - start;
            }
            other => eprintln!(
                "[aksie loader] PLE MADV_RANDOM hint failed on {start}..{end} (rc={other}): {} -- advisory only, the gather still reads the same bytes",
                std::io::Error::last_os_error(),
            ),
        }
    }
    (hint_spans, hint_bytes)
}

/// Pass 1 worker on one page-aligned `(off, size)` piece: pipelines
/// `MADV_WILLNEED` one 16 MiB window ahead while faulting every 4 KiB page via
/// `read_volatile` (`folio_mapped = true`, pre-populating CPU PTEs with 0 extra
/// heap buffers).
fn ple_prefault_piece_pass1(base: usize, off: u64, size: u64) -> u64 {
    let mut pages = 0u64;
    let start = base + off as usize;
    let end = start + size as usize;
    let mut cur = start;
    let first_end = cur.saturating_add(PLE_WARM_WILLNEED_WINDOW).min(end);
    if first_end > cur {
        // SAFETY: `[cur, first_end)` is page-aligned inside `reader`'s live
        // read-only file mapping; `MADV_WILLNEED` is advisory readahead.
        unsafe {
            libc::madvise(
                cur as *mut libc::c_void,
                first_end - cur,
                libc::MADV_WILLNEED,
            );
        }
    }
    while cur < end {
        let win_end = cur.saturating_add(PLE_WARM_WILLNEED_WINDOW).min(end);
        let next_end = win_end.saturating_add(PLE_WARM_WILLNEED_WINDOW).min(end);
        if next_end > win_end {
            // SAFETY: `[win_end, next_end)` is page-aligned inside the same live mapping.
            unsafe {
                libc::madvise(
                    win_end as *mut libc::c_void,
                    next_end - win_end,
                    libc::MADV_WILLNEED,
                );
            }
        }
        let mut p = cur;
        while p < win_end {
            // SAFETY: `p` is page-aligned inside the live read-only mapping;
            // volatile read faults the page into the CPU PTE without writing.
            unsafe { std::ptr::read_volatile(p as *const u8) };
            pages += 1;
            p += PLE_PIN_PAGE as usize;
        }
        cur = win_end;
    }
    pages
}

/// Pass 2 worker on one page-aligned `(off, size)` piece: fast RAM stride touch
/// via `read_volatile` to set the CPU PTE Accessed bit a second time so Linux
/// MGLRU promotes PLE folios out of tier 0 and `kswapd` reclaims cold unmapped
/// cache / `SReclaimable` slab instead of PLE.
fn ple_prefault_piece_pass2(base: usize, off: u64, size: u64) -> u64 {
    let mut pages = 0u64;
    let mut p = base + off as usize;
    let end = p + size as usize;
    while p < end {
        // SAFETY: `p` is page-aligned inside the live read-only mapping;
        // volatile read sets the PTE Accessed bit without writing.
        unsafe { std::ptr::read_volatile(p as *const u8) };
        pages += 1;
        p += PLE_PIN_PAGE as usize;
    }
    pages
}

/// Run Pass 1 (pipelined `MADV_WILLNEED` + `read_volatile`) then Pass 2 (fast
/// RAM `read_volatile` stride touch) in parallel across `bins`. Returns
/// `(pass1_pages, pass2_pages, pass1_secs, pass2_secs)`.
fn ple_prefault_two_pass(base: usize, bins: &[Vec<(u64, u64)>]) -> (u64, u64, f64, f64) {
    let t1 = std::time::Instant::now();
    let pass1_pages: u64 = std::thread::scope(|group| {
        let joins: Vec<_> = bins
            .iter()
            .map(|bin| {
                group.spawn(move || {
                    let mut done = 0u64;
                    for &(off, size) in bin {
                        done += ple_prefault_piece_pass1(base, off, size);
                    }
                    done
                })
            })
            .collect();
        joins.into_iter().map(|j| j.join().unwrap_or(0)).sum()
    });
    let pass1_secs = t1.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    let pass2_pages: u64 = std::thread::scope(|group| {
        let joins: Vec<_> = bins
            .iter()
            .map(|bin| {
                group.spawn(move || {
                    let mut done = 0u64;
                    for &(off, size) in bin {
                        done += ple_prefault_piece_pass2(base, off, size);
                    }
                    done
                })
            })
            .collect();
        joins.into_iter().map(|j| j.join().unwrap_or(0)).sum()
    });
    let pass2_secs = t2.elapsed().as_secs_f64();
    (pass1_pages, pass2_pages, pass1_secs, pass2_secs)
}

/// The sweep: 2-pass parallel `mmap` `read_volatile` prefault over `reader`'s
/// existing file mapping (`0` extra heap buffers, `0` B VRAM). Shared by the
/// async and sync arms so a warm boot warms through exactly one code path.
///
/// Replaces unmapped single-touch `pread`, whose tier-0 folios self-evicted
/// under Linux MGLRU once `MemFree` filled mid-sweep (leaving ~13.56 / 28.80 GB
/// resident):
/// 1. Clears `open()`'s `MADV_SEQUENTIAL` via `MADV_NORMAL` + `MADV_HUGEPAGE`
///    and pipelines `MADV_WILLNEED` per 16 MiB window ahead of Pass 1.
/// 2. Pass 1 faults all `28.80 GB` into the VMA (`folio_mapped = true`,
///    pre-populating CPU PTEs for HMM); Pass 2 (~50 ms RAM stride touch across
///    worker threads) sets the PTE Accessed bit a second time so MGLRU promotes
///    PLE folios out of tier 0 and `kswapd` reclaims cold unmapped cache /
///    `SReclaimable` slab instead of PLE.
/// 3. Switches `spans` to `MADV_RANDOM` right after Pass 2, probes `mincore(2)`,
///    and if `< 100%` resident AND `MemAvailable >= absent_bytes + 4 GB`, runs
///    one targeted retry pass ONLY over absent pages in the `mincore` bitmap.
fn ple_warm_sweep(
    reader: &AksieReader,
    spans: &[(u64, u64)],
    expected_bytes: u64,
) -> (PleWarmOutcome, Option<u64>) {
    if spans.is_empty() || expected_bytes == 0 {
        let resident = ple_resident_bytes(reader, spans);
        return (
            PleWarmOutcome {
                expected_bytes,
                read_bytes: 0,
                secs: 0.0,
            },
            resident,
        );
    }
    let base = reader.mapping_base() as usize;
    let mapping_len = reader.mapping_len() as u64;
    let mut span_ranges: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    let mut clamped_spans: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    let mut total_span_bytes = 0u64;
    for &(start, end) in spans {
        let from = start.div_ceil(PLE_PIN_PAGE).saturating_mul(PLE_PIN_PAGE);
        let to = (end.min(mapping_len) / PLE_PIN_PAGE) * PLE_PIN_PAGE;
        if to > from {
            let len = to - from;
            span_ranges.push((from, len));
            clamped_spans.push((from, to));
            total_span_bytes = total_span_bytes.saturating_add(len);
        }
    }
    if span_ranges.is_empty() {
        let resident = ple_resident_bytes(reader, spans);
        return (
            PleWarmOutcome {
                expected_bytes,
                read_bytes: 0,
                secs: 0.0,
            },
            resident,
        );
    }

    let t = std::time::Instant::now();
    // Override `AksieReader::open`'s `MADV_SEQUENTIAL` before warming: clear
    // `VM_SEQ_READ` via `MADV_NORMAL` and request THP/large folios via
    // `MADV_HUGEPAGE` (when `AKS_PLE_THP` is enabled), then pipeline
    // `MADV_WILLNEED` per window during Pass 1.
    for &(from, len) in &span_ranges {
        let addr = (base + from as usize) as *mut libc::c_void;
        // SAFETY: `[from, from + len)` is page-aligned inside `reader`'s live
        // read-only file mapping; `MADV_NORMAL` only updates VMA readahead flags.
        unsafe {
            libc::madvise(addr, len as usize, libc::MADV_NORMAL);
        }
    }
    if ple_thp_enabled() {
        let _ = advise_ple_thp_spans(reader.mapping_base(), &clamped_spans);
    }

    let threads = ple_prefetch_threads();
    let bins = ple_warm_bins(&span_ranges, threads);
    let pieces: usize = bins.iter().map(Vec::len).sum();
    let readers = bins.len();

    let (pass1_pages, pass2_pages, pass1_secs, pass2_secs) = ple_prefault_two_pass(base, &bins);

    // Switch the PLE VMA spans to `MADV_RANDOM` right after Pass 2 so runtime
    // random 16-row gathers do not trigger sequential readahead.
    let (rand_spans, rand_bytes) = advise_ple_random_spans(reader.mapping_base(), &clamped_spans);
    eprintln!(
        "[aksie loader] PLE gather access pattern: MADV_RANDOM over {rand_spans} span(s) ({:.2} GB) \
         of the container mapping, switched immediately after 2-pass mmap prefault",
        rand_bytes as f64 / 1e9,
    );

    // Verify residency via `mincore(2)` after Pass 2; if `< 100%` resident
    // (`resident < expected_bytes`) AND `MemAvailable >= absent_bytes + 4 GB`,
    // run 1 targeted retry pass ONLY over absent pages in the `mincore` bitmap.
    let probe_after = ple_absent_runs(reader, &clamped_spans);
    let mut resident_after = probe_after.as_ref().map(|pair| pair.0);
    let mem_avail = read_mem_available_bytes();
    let mut retry_note = "none".to_string();
    if let Some((_, absent_runs)) = probe_after {
        let absent_bytes: u64 = absent_runs.iter().map(|&(_, len)| len).sum();
        if !absent_runs.is_empty()
            && ple_warm_should_retry(resident_after, expected_bytes, absent_bytes, mem_avail)
        {
            let retry_bins = ple_warm_bins(&absent_runs, threads);
            let (r1_pages, r2_pages, r1_secs, r2_secs) =
                ple_prefault_two_pass(base, &retry_bins);
            let before_retry = resident_after;
            resident_after = ple_resident_bytes(reader, &clamped_spans);
            eprintln!(
                "[aksie loader] PLE warm retry: targeted {} absent run(s) ({}, {} + {} pages in {:.2}s + {:.2}s, MemAvailable {}): resident {} -> {}",
                absent_runs.len(),
                fmt_gb(absent_bytes),
                r1_pages,
                r2_pages,
                r1_secs,
                r2_secs,
                fmt_gb(mem_avail),
                before_retry
                    .map(fmt_gb)
                    .unwrap_or_else(|| "unmeasured".to_string()),
                resident_after
                    .map(fmt_gb)
                    .unwrap_or_else(|| "unmeasured".to_string()),
            );
            retry_note = format!("1({} absent)", fmt_gb(absent_bytes));
        }
    }

    // A panicked worker contributes 0 pages, which surfaces as a warm SHORTFALL
    // in `ple_warm_report` rather than as a silently full table.
    let touched_bytes = pass1_pages.min(pass2_pages).saturating_mul(PLE_PIN_PAGE);
    let missing_bytes = total_span_bytes.saturating_sub(touched_bytes);
    let read_bytes = expected_bytes.saturating_sub(missing_bytes);
    let secs = t.elapsed().as_secs_f64();
    let rate = if secs > 0.0 {
        read_bytes as f64 / 1e9 / secs
    } else {
        0.0
    };
    eprintln!(
        "[aksie loader] PLE warm sweep: {:.2} GB of {} in {} piece(s) over {} reader thread(s) \
         (2-pass mmap prefault, AKS_PLE_PIN_THREADS={}, {} MiB MADV_WILLNEED window/thread; \
         pass1 {:.2}s, pass2 {:.2}s, retry {retry_note}) in {:.1}s = {:.2} GB/s",
        read_bytes as f64 / 1e9,
        fmt_gb(expected_bytes),
        pieces,
        readers,
        threads,
        PLE_WARM_WILLNEED_WINDOW >> 20,
        pass1_secs,
        pass2_secs,
        secs,
        rate,
    );
    (
        PleWarmOutcome {
            expected_bytes,
            read_bytes,
            secs,
        },
        resident_after,
    )
}

/// One authority for the readahead width. `AKS_PLE_PIN_THREADS` (default 8,
/// clamped 1..64) used to be read only by the pin path, which never runs on an
/// unpinned boot; both prefetch arms take the same value from here now.
fn ple_prefetch_threads() -> usize {
    std::env::var("AKS_PLE_PIN_THREADS").ok()
        .and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(8).clamp(1, 64)
}

/// Minimum piece quantum for [`ple_warm_bins`] (`4 MiB`, page-aligned) so a
/// many-shard table stays balanced without splitting into tiny pieces.
const PLE_WARM_WINDOW_BYTES: usize = 4 << 20;

/// Cut the table ranges into page-aligned pieces of at most one reader's fair
/// share and hand each piece to the least-loaded bin, so `threads` workers get
/// comparable work with no mutex. A piece never straddles a range, so a short
/// sweep still costs exactly one range's tail and lands in `PleWarmOutcome`.
fn ple_warm_bins(ranges: &[(u64, u64)], threads: usize) -> Vec<Vec<(u64, u64)>> {
    let threads = threads.clamp(1, 64);
    let total: u64 = ranges.iter().map(|&(_, size)| size).sum();
    // Round up to `PLE_PIN_PAGE` (and at least `PLE_WARM_WINDOW_BYTES`) so
    // page-aligned spans split into page-aligned pieces for `madvise` / prefault.
    let step = total
        .div_ceil(threads as u64)
        .div_ceil(PLE_PIN_PAGE)
        .saturating_mul(PLE_PIN_PAGE)
        .max(PLE_WARM_WINDOW_BYTES as u64);
    let mut pieces: Vec<(u64, u64)> = Vec::new();
    for &(off, size) in ranges {
        let mut p = off;
        while p < off + size {
            let n = (off + size - p).min(step);
            pieces.push((p, n));
            p += n;
        }
    }
    // Longest-first, then onto the emptiest bin. Ordering ACROSS ranges may look
    // like a change of association, and it is not one: this path only moves pages
    // into the page cache, it reads nothing into the model and writes no tensor, so
    // which shard warms first cannot alter a value — only the wall clock.
    pieces.sort_by_key(|&(_, size)| std::cmp::Reverse(size));
    let bins = threads.min(pieces.len().max(1));
    let mut out: Vec<Vec<(u64, u64)>> = vec![Vec::new(); bins];
    let mut loads = vec![0u64; bins];
    for piece in pieces {
        let target = loads
            .iter_mut()
            .enumerate()
            .min_by_key(|(_, load)| **load)
            .map(|(index, _)| index)
            .unwrap_or(0);
        out[target].push(piece);
        loads[target] += piece.1;
    }
    out
}

/// The warm-path readiness line, built as a PURE function so a unit test can pin
/// its shape. That shape is a contract with `tools/ple_pin_leg.sh` (§2.1
/// condition 7), which parses it with
///   sed -E 's/.*PLE table warmed: .* in ([0-9]+\.[0-9]+)s \(mode=[a-z]+\).*/\1/p'
/// and falls back to it for `ple_warm_ms` whenever the boot carries no `[prof]`
/// per-token line. The group therefore has to CLOSE before the residency fields:
/// the line this row shipped with read `(mode=sync, resident now: …`, the leg's
/// literal `)` met a comma, matched nothing, and `ple_warm_ms` graded FAIL on
/// every non-profiling boot — condition 7 ungraded, not a slower pass. Seconds
/// keep `{:.1}` for the same reason: `[0-9]+\.[0-9]+` refuses an integer second.
/// `ple_resident_bytes` parses `resident now: ([0-9]+\.[0-9]+) GB`, which
/// `fmt_gb`'s two decimals satisfy; that field must stay after the closed group.
fn ple_warm_line(
    mode: PleWarmMode,
    outcome: &PleWarmOutcome,
    before: Option<u64>,
    after: Option<u64>,
) -> String {
    let table = outcome.expected_bytes;
    let show = |bytes: Option<u64>| match bytes {
        Some(b) if table > 0 => format!("{} ({:.1}%)", fmt_gb(b), (b as f64 / table as f64) * 100.0),
        Some(b) => format!("{} (no table)", fmt_gb(b)),
        None => "unmeasured".to_string(),
    };
    format!(
        "[aksie loader] PLE table warmed: {:.1} GB of {} in {:.1}s (mode={}), resident now: {} => {}, \
         resident at launch: {} => {}",
        outcome.read_bytes as f64 / 1e9,
        fmt_gb(table),
        outcome.secs,
        mode.label(),
        show(after),
        ple_warm_verdict(after, table),
        show(before),
        ple_warm_verdict(before, table),
    )
}

/// The cold-side twin of [`ple_warm_line`], built pure for the same reason: the
/// readiness line is a claim that a warm path ran, and states without one must
/// not print it. Deliberately absent are (a) the `PLE table warmed` tag — the
/// tripwire in `the_warm_path_is_host_only_and_has_one_readiness_emitter` keeps
/// exactly one emitter of it — (b) any `…s (mode=…)` group, so `ple_warm_ms`
/// falls through to its FAIL branch instead of reading a fake 0.0 ms, and (c) the
/// `PLE warm SKIPPED` banner, which belongs to the policy cold baseline printed
/// at the call site and would mis-attribute a failed sweep as a deliberate one.
fn ple_warm_absent_line(
    state: PleWarmState,
    mode: PleWarmMode,
    outcome: &PleWarmOutcome,
    before: Option<u64>,
    after: Option<u64>,
) -> String {
    let table = outcome.expected_bytes;
    format!(
        "[aksie loader] PLE warm NOT MEASURED: state={} mode={} of {} — no warm-path seconds \
         are claimed; resident at launch {} => {}, resident at finish {} => {}",
        state.label(),
        mode.label(),
        fmt_gb(table),
        ple_warm_verdict(before, table),
        before.map(fmt_gb).unwrap_or_else(|| "unmeasured".to_string()),
        ple_warm_verdict(after, table),
        after.map(fmt_gb).unwrap_or_else(|| "unmeasured".to_string()),
    )
}

/// The clock-free identity of this warm path, printed for every state including
/// the unmeasured ones. Every field is a function of the mode and of byte counts
/// — no seconds, no throughput, no thread scheduling — which is what makes
/// "cold-boot behaviour, deterministic either way" checkable: two boots of the
/// same mode that end in the same page-cache state produce byte-identical
/// identity lines, and any drift between them is a real difference in the bytes
/// warmed rather than in how long the sweep took.
fn ple_warm_identity_line(
    state: PleWarmState,
    mode: PleWarmMode,
    outcome: &PleWarmOutcome,
    before: Option<u64>,
    after: Option<u64>,
) -> String {
    let table = outcome.expected_bytes;
    format!(
        "[aksie loader] PLE warm identity: state={} mode={} table={} read={} shortfall={} \
         resident_at_launch={} resident_at_finish={}",
        state.label(),
        mode.label(),
        fmt_gb(table),
        fmt_gb(outcome.read_bytes),
        fmt_gb(outcome.shortfall_bytes()),
        ple_warm_verdict(before, table),
        ple_warm_verdict(after, table),
    )
}

/// Emit the completion line and its two determinism facts: the verdict at launch
/// and the verdict at finish. The readiness tag itself lives in exactly one place
/// — [`ple_warm_line`], reached only from here — so the harness wait can never be
/// satisfied by an arm that did not read the table, and so condition 7's leg has
/// exactly one warm-path emitter to grade. A state that read no bytes goes to
/// [`ple_warm_absent_line`] instead of borrowing that shape, and every state also
/// gets the clock-free [`ple_warm_identity_line`].
fn ple_warm_report(
    mode: PleWarmMode,
    outcome: &PleWarmOutcome,
    before: Option<u64>,
    after: Option<u64>,
) {
    let state = ple_warm_state(mode, outcome, after);
    if state.has_measured_warm_path() {
        eprintln!("{}", ple_warm_line(mode, outcome, before, after));
    } else {
        eprintln!("{}", ple_warm_absent_line(state, mode, outcome, before, after));
    }
    eprintln!("{}", ple_warm_identity_line(state, mode, outcome, before, after));
    if state.is_short() && outcome.shortfall_bytes() > 0 {
        eprintln!(
            "[aksie loader] PLE warm SHORTFALL: {} of {} never read (mode={}, state={}); the tokens after \
             this boot pay the page faults",
            fmt_gb(outcome.shortfall_bytes()), fmt_gb(outcome.expected_bytes),
            mode.label(), state.label(),
        );
    }
}

// ---------------------------------------------------------------------------
// H01 — page-locking the host PLE table.
//
// `PleResidency::Cpu` is an `Mmap::map` of the container (crates/core/src/
// container.rs:73): the 28.8 GB n-gram table is *resident in the page cache*,
// which means it is evictable, and every eviction puts a 16-row gather back on
// NVMe. Page-locking (pinning) the table's pages makes them unevictable. D7 is
// NOT relaxed here: this allocates no device memory, maps nothing into the GPU
// address space (no `CU_MEMHOSTREGISTER_DEVICEMAP`) and uploads nothing, so
// G-PLE — `ple_vram_bytes == 0` while the table is host-resident
// (crates/engine/src/lib.rs:975) — still holds by construction.
//
// `cudaHostAlloc` (the `tools/pcie_bw.cu:13` precedent) is the *other* way to
// obtain pinned RAM: it would need a second 28.8 GB of anonymous memory plus a
// full copy of the table, which is what the MemAvailable gate below exists to
// catch. In-place `cudaHostRegister` (`cuMemHostRegister_v2`) is what we use.
// ---------------------------------------------------------------------------

/// What `AKS_PLE_PIN` asks for. Explicit values keep H01's meanings
/// (0/off = Off, 1/hot, 2/full). K15 changes only the UNSET default on the
/// host-resident path: [`PlePinMode::Full`], because SHARED §0.2.2, L7 and
/// Phase-1 gate 7 make the pinned table a lock, not an option. See
/// [`PlePinMode::resolve`] for the resolution and [`pin_ple_table`] for how an
/// implicit pin degrades loudly instead of refusing the boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlePinMode {
    Off,
    /// Pin a bounded prefix of the table — the hot set — sized by `AKS_PLE_PIN_BYTES`.
    Hot,
    /// Pin the whole table. Refused unless all three §0.6 preconditions pass.
    Full,
}

impl PlePinMode {
    fn select(pin: Option<&str>) -> Result<Self> {
        Ok(match pin.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("0") | Some("off") | Some("none") => Self::Off,
            Some("1") | Some("hot") => Self::Hot,
            Some("2") | Some("full") | Some("all") => Self::Full,
            Some(value) => anyhow::bail!(
                "invalid AKS_PLE_PIN value {value:?}; expected unset, 0, 1/hot, or 2/full"),
        })
    }

    /// Resolve the PLE host-pin mode for HMM residency: returns `(mode, explicit)`.
    /// Unset/empty defaults to `Full` (`AKS_PLE_PIN=2`, implicit), while `0`/`off`/`none`
    /// explicitly disables pinning and `1`/`2` explicitly enforce strict gates.
    fn resolve(_residency: PleResidency) -> Result<(Self, bool)> {
        match std::env::var("AKS_PLE_PIN") {
            Ok(raw) => {
                if raw.trim().is_empty() {
                    eprintln!(
                        "[aksie loader] AKS_PLE_PIN set but empty; using default mode=full"
                    );
                    return Ok((Self::Full, false));
                }
                Ok((Self::select(Some(raw.as_str()))?, true))
            }
            Err(std::env::VarError::NotPresent) => Ok((Self::Full, false)),
            Err(err) => Err(err).context(
                "AKS_PLE_PIN must be unset, empty/0/off, 1/hot or 2/full",
            ),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hot => "hot",
            Self::Full => "full",
        }
    }
}

/// Gate 1 headroom: the plan prices the full pin at 28.8 GB + 8.0 GB = 36.8 GB.
const PLE_PIN_HEADROOM_BYTES: u64 = 8_000_000_000;
/// Wave-1 H01 (record/fuse/sat/H01.md, "Recommendation" 3) pre-registered the
/// hot-set coverage floor below which a full pin buys nothing.
const PLE_PIN_MIN_COVERAGE_DEFAULT: f64 = 0.60;
/// K15: the RLIMIT gate by name. Hard for an explicit pin (H01's contract);
/// ADVISORY for the implicit default, because kernel >= 5.12 charges
/// `pin_user_pages` pins to the cgroup instead of `RLIMIT_MEMLOCK` — the
/// post-registration readout in [`memlock_verdict`] is the real authority.
const PLE_PIN_MEMLOCK_GATE: &str = "LimitMEMLOCK=infinity or CAP_IPC_LOCK";
/// Order-of-magnitude hot set from the wave-1 probe (2 GB).
const PLE_PIN_HOT_BYTES_DEFAULT_GB: f64 = 2.0;
/// Registration and prefault granularity: the base page the mapping faults at.
const PLE_PIN_PAGE: u64 = 4096;

fn fmt_gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

/// Parse a float knob as a required value; a typo must not silently un-gate a pin.
fn ple_pin_env_f64(name: &str, default: f64) -> Result<f64> {
    match std::env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<f64>()
            .with_context(|| format!("invalid {name} value {raw:?}; expected a number")),
        _ => Ok(default),
    }
}

/// Parse a float knob that may be absent (= never measured).
fn ple_pin_opt_env_f64(name: &str) -> Result<Option<f64>> {
    match std::env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => Ok(Some(raw.trim().parse::<f64>()
            .with_context(|| format!("invalid {name} value {raw:?}; expected a number"))?)),
        _ => Ok(None),
    }
}

/// One §0.6 precondition, carrying both the requirement and the measured value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlePinGate {
    pub name: &'static str,
    pub required: String,
    pub measured: String,
    pub passed: bool,
}

/// The three §0.6 preconditions as data, so the arithmetic is unit-testable
/// without touching /proc, the driver, or the container.
#[derive(Debug, Clone, Copy)]
pub struct PlePinInputs {
    /// Bytes about to be page-locked.
    pub pin_bytes: u64,
    /// Whole host table, for the coverage denominator.
    pub table_bytes: u64,
    /// Gate 1 numerator: /proc/meminfo `MemAvailable`.
    pub mem_available_bytes: u64,
    /// Gate 2: `RLIMIT_MEMLOCK` soft (`u64::MAX` == infinity).
    pub memlock_soft_bytes: u64,
    /// Gate 2 alternative: CAP_IPC_LOCK (bit 14) in /proc/self/status `CapEff`.
    pub cap_ipc_lock: bool,
    /// Gate 3: hot-set bytes / table bytes; `None` = never measured.
    pub hotset_coverage: Option<f64>,
    pub min_coverage: f64,
    /// A full pin makes coverage a hard gate; a hot pin only reports it.
    pub coverage_is_gate: bool,
}

impl PlePinInputs {
    /// Read this box. Call this AFTER the loader's page-cache drop, so
    /// `MemAvailable` reflects the RAM the pinned table must live in.
    fn measure(pin_bytes: u64, table_bytes: u64, coverage_is_gate: bool) -> Result<Self> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let mem_available_bytes = meminfo
            .lines()
            .find(|line| line.starts_with("MemAvailable:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|value| value.parse::<u64>().ok())
            .map(|kib| kib.saturating_mul(1024))
            .unwrap_or(0);
        let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `rl` is a live writable struct on this stack frame.
        unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let cap_eff = status
            .lines()
            .find(|line| line.starts_with("CapEff:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|value| u64::from_str_radix(value, 16).ok())
            .unwrap_or(0);
        let hotset_gb = ple_pin_opt_env_f64("AKS_PLE_HOTSET_GB")?;
        Ok(Self {
            pin_bytes,
            table_bytes,
            mem_available_bytes,
            memlock_soft_bytes: rl.rlim_cur,
            cap_ipc_lock: cap_eff & (1u64 << 14) != 0,
            hotset_coverage: hotset_gb
                .map(|gb| (gb * 1e9 / table_bytes.max(1) as f64).clamp(0.0, 1.0)),
            min_coverage: ple_pin_env_f64(
                "AKS_PLE_PIN_MIN_COVERAGE", PLE_PIN_MIN_COVERAGE_DEFAULT)?,
            coverage_is_gate,
        })
    }

    fn evaluate(&self) -> Vec<PlePinGate> {
        let need = self.pin_bytes.saturating_add(PLE_PIN_HEADROOM_BYTES);
        let memlock_measured = if self.cap_ipc_lock {
            "CAP_IPC_LOCK held".to_string()
        } else if self.memlock_soft_bytes == u64::MAX {
            "ulimit -l = unlimited".to_string()
        } else {
            format!("ulimit -l = {}", fmt_gb(self.memlock_soft_bytes))
        };
        vec![
            PlePinGate {
                name: "MemAvailable covers the pin plus 8 GB headroom",
                required: fmt_gb(need),
                measured: fmt_gb(self.mem_available_bytes),
                passed: self.mem_available_bytes >= need,
            },
            PlePinGate {
                name: PLE_PIN_MEMLOCK_GATE,
                required: format!("unlimited or >= {}", fmt_gb(self.pin_bytes)),
                measured: memlock_measured,
                passed: self.cap_ipc_lock
                    || self.memlock_soft_bytes == u64::MAX
                    || self.memlock_soft_bytes >= self.pin_bytes,
            },
            PlePinGate {
                name: "hot-set coverage measured and above the floor",
                required: format!("{:.0}% of the table", self.min_coverage * 100.0),
                measured: match self.hotset_coverage {
                    Some(coverage) => format!("{:.1}%", coverage * 100.0),
                    None => "never measured (set AKS_PLE_HOTSET_GB)".to_string(),
                },
                passed: !self.coverage_is_gate
                    || self.hotset_coverage.is_some_and(|c| c >= self.min_coverage),
            },
        ]
    }

    /// Print the three preconditions with their measured values (gate report).
    fn report(&self, mode: PlePinMode) {
        for gate in self.evaluate() {
            eprintln!(
                "[aksie loader] PLE pin gate [{}] mode={} :: {} :: measured {}, required {}",
                if gate.passed { "PASS" } else { "FAIL" },
                mode.label(), gate.name, gate.measured, gate.required
            );
        }
    }

    #[allow(dead_code)]
    fn failures(&self) -> Vec<String> {
        self.evaluate()
            .into_iter()
            .filter(|gate| !gate.passed)
            .map(|gate| format!("{} (measured {}, required {})", gate.name, gate.measured, gate.required))
            .collect()
    }

    fn blocking_failures(&self, explicit: bool) -> Vec<String> {
        self.evaluate()
            .into_iter()
            .filter(|gate| !gate.passed && (explicit || gate.name != PLE_PIN_MEMLOCK_GATE))
            .map(|gate| format!("{} (measured {}, required {})", gate.name, gate.measured, gate.required))
            .collect()
    }
}

/// Page-align outwards and merge touching tensor ranges of the mapping.
/// Input and output are (start, end) file offsets, end exclusive.
fn ple_pin_spans(ranges: &[(u64, u64)], mmap_len: u64) -> Vec<(u64, u64)> {
    let mut aligned: Vec<(u64, u64)> = ranges
        .iter()
        .filter_map(|&(offset, size)| {
            if size == 0 { return None; }
            let start = offset & !(PLE_PIN_PAGE - 1);
            let end = (offset + size + PLE_PIN_PAGE - 1) & !(PLE_PIN_PAGE - 1);
            let end = end.min(mmap_len);
            if end <= start { None } else { Some((start, end)) }
        })
        .collect();
    aligned.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(aligned.len());
    for (start, end) in aligned {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

/// Keep the first `budget_bytes` of the merged spans, in shard order: the bounded
/// hot-set step between "prefault" and "pin the whole table".
fn ple_pin_budget(spans: &[(u64, u64)], budget_bytes: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut left = budget_bytes;
    for &(start, end) in spans {
        if left == 0 { break; }
        let take = (end - start).min(left);
        out.push((start, start + take));
        left -= take;
    }
    out
}

/// Split spans into page-aligned stripes for the parallel prefault.
#[allow(dead_code)]
fn ple_pin_stripes(spans: &[(u64, u64)], threads: usize) -> Vec<(u64, u64)> {
    let total: u64 = spans.iter().map(|&(s, e)| e - s).sum();
    let step = (total / threads.clamp(1, 64) as u64)
        .max(PLE_PIN_PAGE)
        & !(PLE_PIN_PAGE - 1);
    let mut out = Vec::new();
    for &(start, end) in spans {
        let mut p = start;
        while p < end {
            let stop = p.saturating_add(step).min(end);
            out.push((p, stop));
            p = stop;
        }
    }
    out
}

/// Prefault absolute stripes: `MADV_WILLNEED` starts the readahead, then one
/// volatile read per page waits for it. Registration over untouched pages makes
/// the driver fault 28.8 GB serially, so this runs FIRST (plan §P2 order).
/// One thread per stripe; `ple_pin_stripes` already sized them for the width.
#[allow(dead_code)]
fn ple_pin_prefault(stripes: &[(usize, usize)]) -> u64 {
    for &(start, end) in stripes {
        // SAFETY: every stripe lies inside this process' own mapping;
        // MADV_WILLNEED only asks the kernel to start readahead.
        let _ = unsafe {
            libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_WILLNEED)
        };
    }
    let mut pages = 0u64;
    std::thread::scope(|group| {
        let joins: Vec<_> = stripes
            .iter()
            .map(|&(start, end)| {
                group.spawn(move || {
                    let mut n = 0u64;
                    let mut p = start;
                    while p < end {
                        // SAFETY: p is page-aligned and inside the mapping, which
                        // outlives this scope; the read writes nothing.
                        unsafe { std::ptr::read_volatile(p as *const u8) };
                        n += 1;
                        p += PLE_PIN_PAGE as usize;
                    }
                    n
                })
            })
            .collect();
        pages = joins.into_iter().map(|j| j.join().unwrap_or(0)).sum();
    });
    pages
}

/// `cudaHostRegister` over each 512 MiB `MAP_PRIVATE | PROT_READ | PROT_WRITE` stripe,
/// preferring `PORTABLE | DEVICEMAP` (verifying UVA `dptr == start`) and evicting the
/// duplicate file page-cache window after each stripe is pinned so peak RAM stays ~28.8 GB.
fn ple_pin_register_streaming(
    reader: &AksieReader,
    fd: std::os::unix::io::RawFd,
    stripes: &[(u64, usize, usize)],
) -> Result<u32> {
    use cudarc::driver::sys::{
        CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE, cuMemHostGetDevicePointer_v2,
    };
    let flag_candidates = [
        CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
        CU_MEMHOSTREGISTER_PORTABLE,
    ];
    let mut done: Vec<usize> = Vec::with_capacity(stripes.len());
    let mut used_flags: Option<u32> = None;
    for (idx, &(file_off, start, end)) in stripes.iter().enumerate() {
        if let Some(&(next_off, next_s, next_e)) = stripes.get(idx + 1) {
            // SAFETY: best-effort sequential readahead hint on the open read-only container fd.
            unsafe {
                let _ = libc::posix_fadvise(
                    fd,
                    next_off as libc::off_t,
                    (next_e - next_s) as libc::off_t,
                    libc::POSIX_FADV_WILLNEED,
                );
            }
        }
        let len = end - start;
        let ptr = start as *mut libc::c_void;
        let mut last = None;
        for flags in flag_candidates {
            // SAFETY: `ptr..ptr+len` is inside our live `MAP_PRIVATE | PROT_READ | PROT_WRITE`
            // mapping kept alive by `PlePinnedTable`.
            let rc = unsafe { cudarc::driver::sys::cuMemHostRegister_v2(ptr, len, flags) };
            if rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                if flags & CU_MEMHOSTREGISTER_DEVICEMAP != 0 {
                    let mut dptr: cudarc::driver::sys::CUdeviceptr = 0;
                    // SAFETY: `ptr` was just registered with `CU_MEMHOSTREGISTER_DEVICEMAP`.
                    let drc = unsafe { cuMemHostGetDevicePointer_v2(&mut dptr, ptr, 0) };
                    if drc != cudarc::driver::sys::CUresult::CUDA_SUCCESS || dptr != start as u64 {
                        // SAFETY: unwind non-identity registration and try next candidate.
                        unsafe { cudarc::driver::sys::cuMemHostUnregister(ptr) };
                        last = Some((flags, drc));
                        continue;
                    }
                }
                used_flags = Some(match used_flags {
                    None => flags,
                    Some(prev) => prev & flags,
                });
                last = None;
                break;
            }
            last = Some((flags, rc));
        }
        if let Some((flags, rc)) = last {
            // Roll the partial pin back: a half-pinned table reported as a failure
            // would otherwise hold GBs of unevictable RAM for the whole run.
            for &earlier in &done {
                // SAFETY: `earlier` was registered by this loop.
                unsafe {
                    cudarc::driver::sys::cuMemHostUnregister(earlier as *mut libc::c_void)
                };
            }
            anyhow::bail!(
                "cuMemHostRegister_v2({start:#x}, {}) failed with {rc:?} (flags {flags:#x}); \
                 raise LimitMEMLOCK or grant CAP_IPC_LOCK, or set AKS_PLE_PIN=0",
                fmt_gb(len as u64)
            );
        }
        done.push(start);
        // Evict duplicate file page-cache copy immediately so pinned RssAnon doesn't double-buffer.
        let _ = reader.drop_file_range(file_off, len as u64);
    }
    Ok(used_flags.unwrap_or(0))
}

/// K15: what the KERNEL says this process has locked, in bytes.
/// `VmPin` in /proc/self/status counts pages pinned through `pin_user_pages`
/// (the FOLL_PIN path a CUDA >= 12 / Linux >= 5.12 registration lands on);
/// the system-wide `Mlocked` in /proc/meminfo is the fallback for kernels
/// that account the pin the classic way. `None` = no ledger readable at all.
fn ple_lock_ledger() -> Option<u64> {
    fn kb_line(path: &str, key: &str) -> Option<u64> {
        std::fs::read_to_string(path).ok()?
            .lines()
            .find(|line| line.starts_with(key))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()
            .map(|kb| kb.saturating_mul(1024))
    }
    match kb_line("/proc/self/status", "VmPin:") {
        Some(v) => Some(v),
        None => kb_line("/proc/meminfo", "Mlocked:"),
    }
}

/// K15: the "memlock confirmed" decision, pure so it is unit-testable without
/// a driver or a container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleMemlockVerdict {
    /// The lock ledger covers the registered bytes (1% tolerance).
    Confirmed { reported: u64 },
    /// A ledger was readable but does NOT cover them — the registration must
    /// be rolled back, "pinned" cannot honestly be claimed.
    Unconfirmed { reported: Option<u64> },
    /// No ledger readable (procfs without VmPin and without Mlocked) — the
    /// driver's yes is accepted, but the boot says UNVERIFIABLE, not CONFIRMED.
    Unknown,
}

fn memlock_verdict(ledger: Option<u64>, expected_bytes: u64) -> PleMemlockVerdict {
    match ledger {
        None => PleMemlockVerdict::Unknown,
        Some(reported) if reported.saturating_add(expected_bytes / 100) >= expected_bytes => {
            PleMemlockVerdict::Confirmed { reported }
        }
        Some(reported) => PleMemlockVerdict::Unconfirmed { reported: Some(reported) },
    }
}

/// Owner of the page-locked PLE ranges. Unregisters on drop and keeps the reader
/// alive so the mapping can never be torn down under a live registration. Like
/// [`HmmPleTables`] it stores addresses as `u64`, so the model stays `Send + Sync`.
pub struct PlePinnedTable {
    /// Absolute (start, end) of each registered range, end exclusive.
    pub spans: Vec<(u64, u64)>,
    /// Private RW mappings `(file_start, file_end, map_base_addr)` backing pinned zero-copy shards.
    private_maps: Vec<(u64, u64, u64)>,
    /// Bytes page-locked.
    pub pinned_bytes: u64,
    /// Host pages touched/registered by the pin sequence.
    pub prefaulted_pages: u64,
    /// Mode the operator asked for; `Hot` pins a prefix, `Full` the whole table.
    pub mode: PlePinMode,
    /// Wall-clock milliseconds the registration + ledger read-back took.
    pub pin_ms: f64,
    /// Bytes the kernel lock ledger (`VmPin`, else `Mlocked`) reported AFTER the
    /// registration. `None` = no ledger readable at all or driver-confirmed via NVIDIA `FOLL_PIN`.
    pub ledger_bytes: Option<u64>,
    /// `confirmed`, `driver_confirmed`, or `unverifiable`.
    pub memlock: &'static str,
    _reader: Arc<AksieReader>,
}

impl PlePinnedTable {
    /// Bytes pinned — the number the engine may assert on, never a literal.
    pub fn pinned_bytes(&self) -> u64 { self.pinned_bytes }

    /// Translate a container file byte range `[file_off, file_off + len)` into
    /// the pinned zero-copy host virtual address if covered by a private pinned map.
    pub fn translate_file_offset(&self, file_off: u64, len: usize) -> Option<u64> {
        let end = file_off.checked_add(len as u64)?;
        for &(fstart, fend, base) in &self.private_maps {
            if file_off >= fstart && end <= fend {
                return base.checked_add(file_off - fstart);
            }
        }
        None
    }
}

impl Drop for PlePinnedTable {
    fn drop(&mut self) {
        for &(start, end) in &self.spans {
            // SAFETY: registered by `ple_pin_register_streaming` from `self.private_maps`.
            let rc = unsafe {
                cudarc::driver::sys::cuMemHostUnregister(start as usize as *mut libc::c_void)
            };
            if rc != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                eprintln!(
                    "[aksie loader] PLE cuMemHostUnregister({start:#x}, {}) -> {rc:?}",
                    fmt_gb(end - start)
                );
            }
        }
        for &(fstart, fend, base) in &self.private_maps {
            // SAFETY: mapped by `pin_and_confirm` and unregistered by the loop above.
            unsafe {
                libc::munmap(base as usize as *mut libc::c_void, (fend - fstart) as usize);
            }
        }
    }
}

/// Enforce the §0.6 pin sequence: measure preconditions -> prefault ->
/// `cudaHostRegister` -> confirm against the kernel lock ledger / driver return.
/// Gate 3 (`coverage_is_gate`) is informational so default full-pin needs no `AKS_PLE_HOTSET_GB`.
fn pin_ple_table(
    reader: &Arc<AksieReader>,
    mode: PlePinMode,
    explicit: bool,
) -> Result<PlePinnedTable> {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for (name, desc) in reader.metadata.tensors.iter() {
        if name.contains("ple_embedding") {
            ranges.push((desc.offset, desc.size));
        }
    }
    ensure!(!ranges.is_empty(),
        "PLE pin requested but the container carries no ple_embedding tensors");
    let table = ple_pin_spans(&ranges, reader.mapping_len() as u64);
    let table_bytes: u64 = table.iter().map(|&(s, e)| e - s).sum();
    ensure!(mode != PlePinMode::Off, "pin_ple_table must never be called with mode=off");
    let hot_bytes =
        (ple_pin_env_f64("AKS_PLE_PIN_BYTES", PLE_PIN_HOT_BYTES_DEFAULT_GB)? * 1e9) as u64;

    let pin_spans = match mode {
        PlePinMode::Full => table,
        PlePinMode::Hot => ple_pin_budget(&table, hot_bytes),
        PlePinMode::Off => unreachable!("guaranteed above"),
    };
    ensure!(
        !pin_spans.is_empty(),
        "AKS_PLE_PIN={} refused: pin budget rounded down to zero bytes",
        mode.label(),
    );
    let pin_bytes: u64 = pin_spans.iter().map(|&(s, e)| e - s).sum();
    eprintln!(
        "[aksie loader] PLE pin mode={} ({}): {:.2} GB of a {:.2} GB host table across {} span(s) \
         (system RAM only, 0 B VRAM)",
        mode.label(),
        if explicit { "explicit" } else { "default" },
        pin_bytes as f64 / 1e9,
        table_bytes as f64 / 1e9,
        pin_spans.len(),
    );

    let inputs = PlePinInputs::measure(pin_bytes, table_bytes, false)?;
    inputs.report(mode);
    let failures = inputs.blocking_failures(explicit);
    ensure!(
        failures.is_empty(),
        "AKS_PLE_PIN={} ({}) refused, preconditions unmet: {}",
        mode.label(),
        if explicit { "explicit" } else { "default" },
        failures.join("; "),
    );
    pin_and_confirm(reader, &inputs, mode, &pin_spans, pin_bytes).with_context(|| {
        format!(
            "AKS_PLE_PIN={} ({}) failed",
            mode.label(),
            if explicit { "explicit" } else { "default" },
        )
    })
}

/// prefault -> `cudaHostRegister` -> confirm against the kernel lock ledger.
/// A genuinely partial registration (ledger increased above baseline yet fell short
/// of `pin_bytes`) is rolled back, while kernels where `nvidia.ko` doesn't bump
/// `/proc/self/status` `VmPin` accept `cuMemHostRegister_v2` as `driver_confirmed`.
fn pin_and_confirm(
    reader: &Arc<AksieReader>,
    inputs: &PlePinInputs,
    mode: PlePinMode,
    pin_spans: &[(u64, u64)],
    pin_bytes: u64,
) -> Result<PlePinnedTable> {
    const PLE_PIN_STRIPE_BYTES: u64 = 512 * 1024 * 1024;
    let fd = reader.raw_fd().context("PLE pin requires a file-backed AksieReader fd")?;
    let mut private_maps: Vec<(u64, u64, u64)> = Vec::with_capacity(pin_spans.len());
    for &(file_start, file_end) in pin_spans {
        let len = (file_end - file_start) as usize;
        // SAFETY: `fd` is an open read-only descriptor kept valid by `reader`,
        // `file_start` is page-aligned, and `MAP_PRIVATE` never modifies the backing file.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE,
                fd,
                file_start as libc::off_t,
            )
        };
        if mapped == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            for &(fs, fe, b) in &private_maps {
                // SAFETY: unwinding partial mappings after mmap failure.
                unsafe { libc::munmap(b as usize as *mut libc::c_void, (fe - fs) as usize) };
            }
            anyhow::bail!(
                "mmap(MAP_PRIVATE, PROT_READ|PROT_WRITE, off={file_start}, len={len}) failed: {err}"
            );
        }
        private_maps.push((file_start, file_end, mapped as usize as u64));
    }

    let mut stripes: Vec<(u64, usize, usize)> = Vec::new();
    for &(file_start, file_end, map_base) in &private_maps {
        let span_len = file_end - file_start;
        let mut rel = 0u64;
        while rel < span_len {
            let take = PLE_PIN_STRIPE_BYTES.min(span_len - rel);
            stripes.push((
                file_start + rel,
                (map_base + rel) as usize,
                (map_base + rel + take) as usize,
            ));
            rel += take;
        }
    }
    if stripes.is_empty() || !stripes.iter().all(|&(_, s, e)| e > s) {
        for &(fs, fe, b) in &private_maps {
            unsafe { libc::munmap(b as usize as *mut libc::c_void, (fe - fs) as usize) };
        }
        anyhow::bail!("PLE pin stripe range is empty");
    }

    let t_pin = std::time::Instant::now();
    let ledger_before = ple_lock_ledger();
    let used_flags = match ple_pin_register_streaming(reader, fd, &stripes) {
        Ok(f) => f,
        Err(e) => {
            for &(fs, fe, b) in &private_maps {
                // SAFETY: `ple_pin_register_streaming` already unregistered any partial stripes.
                unsafe { libc::munmap(b as usize as *mut libc::c_void, (fe - fs) as usize) };
            }
            return Err(e);
        }
    };
    let pages = pin_bytes / PLE_PIN_PAGE;
    let reg_s = t_pin.elapsed().as_secs_f64();
    let devicemap = used_flags & cudarc::driver::sys::CU_MEMHOSTREGISTER_DEVICEMAP != 0;
    eprintln!(
        "[aksie loader] PLE table PINNED mode={}: {}, {} span(s), registered in {:.1}s \
         ({:.2} GB/s, {}x512MiB stripes, flags={used_flags:#x} devicemap={devicemap}, RLIMIT_MEMLOCK soft {}, MemAvailable at pin time {})",
        mode.label(), fmt_gb(pin_bytes), pin_spans.len(), reg_s,
        if reg_s > 0.0 { pin_bytes as f64 / 1e9 / reg_s } else { 0.0 },
        stripes.len(),
        if inputs.memlock_soft_bytes == u64::MAX { "unlimited".to_string() }
            else { fmt_gb(inputs.memlock_soft_bytes) },
        fmt_gb(inputs.mem_available_bytes)
    );
    let ledger_after = ple_lock_ledger();
    let (memlock, ledger_bytes) = match memlock_verdict(ledger_after, pin_bytes) {
        PleMemlockVerdict::Confirmed { reported } => {
            eprintln!(
                "[aksie loader] PLE memlock CONFIRMED: kernel lock ledger reports {reported} B of \
                 {pin_bytes} B registered (VmPin/Mlocked readout)");
            ("confirmed", Some(reported))
        }
        PleMemlockVerdict::Unconfirmed { reported }
            if reported.unwrap_or(0) <= ledger_before.unwrap_or(0) =>
        {
            eprintln!(
                "[aksie loader] PLE memlock DRIVER_CONFIRMED: cuMemHostRegister_v2 succeeded on all \
                 {pin_bytes} B (flags={used_flags:#x}, devicemap={devicemap}); /proc ledger unchanged ({} B -> {} B)",
                ledger_before.unwrap_or(0),
                reported.unwrap_or(0),
            );
            ("driver_confirmed", None)
        }
        PleMemlockVerdict::Unconfirmed { reported } => {
            for &(_, start, _) in &stripes {
                // SAFETY: `ple_pin_register_streaming` created each of these registrations.
                unsafe { cudarc::driver::sys::cuMemHostUnregister(start as *mut libc::c_void) };
            }
            for &(fs, fe, b) in &private_maps {
                // SAFETY: all stripes above were unregistered before unmapping.
                unsafe { libc::munmap(b as usize as *mut libc::c_void, (fe - fs) as usize) };
            }
            let locked = reported.unwrap_or(0);
            anyhow::bail!(
                "PLE PIN SHORTFALL {} B: the driver accepted the registration but the kernel lock \
                 ledger reports only {locked} B of {pin_bytes} B page-locked (RLIMIT_MEMLOCK soft \
                 {}); all {} registration(s) rolled back — pin NOT confirmed and nothing is \
                 claimed unevictable",
                pin_bytes.saturating_sub(locked),
                if inputs.memlock_soft_bytes == u64::MAX { "unlimited".to_string() }
                    else { fmt_gb(inputs.memlock_soft_bytes) },
                stripes.len());
        }
        PleMemlockVerdict::Unknown => {
            eprintln!(
                "[aksie loader] PLE memlock UNVERIFIABLE: neither VmPin nor Mlocked readable in /proc — \
                 accepting the driver registration WITHOUT a confirmation claim");
            ("unverifiable", None)
        }
    };
    Ok(PlePinnedTable {
        spans: stripes.into_iter().map(|(_, s, e)| (s as u64, e as u64)).collect(),
        private_maps,
        pinned_bytes: pin_bytes,
        prefaulted_pages: pages,
        mode,
        pin_ms: reg_s * 1000.0,
        ledger_bytes,
        memlock,
        _reader: Arc::clone(reader),
    })
}

const PLE_SHARD_COUNT: usize = 128;
const PLE_ROWS_PER_SHARD: usize = 2_500_012;

// ---------------------------------------------------------------------------
// K15 (plan-7 recut): the ONE machine-readable PLE residency record.
//
// Condition 7 is only gradeable if a boot states its residency facts in a line a
// script can parse. Everything above prints prose carrying `GB` floats, and — the
// hole this closes — a PINNED boot printed no residency number at all, because
// the warmer block that owns the `mincore` probe is skipped whenever the pin
// succeeded. `tools/ple_pin_leg.sh` therefore had nothing to key on for exactly
// the default boot gate 7 is about.
//
// One record per boot, printed at the end of PLE bring-up on every arm (pinned,
// warm sync/async/off, and the HMM/VRAM boots that permit neither), on a prefix
// no prose line shares. The keys carry the leg's tag names verbatim:
// `ple_resident_bytes` `ple_memlock` `ple_warm_ms` `ple_pin_default_on`.
// A measurement this kernel could not give prints the literal `unmeasured`,
// never a zero: absence is FAIL and a fabricated zero would read as PASS.
// ---------------------------------------------------------------------------

/// Stable prefix of the residency record. Human lines use `[aksie loader]`;
/// `[aksie ple]` belongs to this record alone, so
/// `grep '^\[aksie ple\] PLE RESIDENT' boot.log` matches exactly one line.
const PLE_RECORD_PREFIX: &str = "[aksie ple]";

/// Everything PLE bring-up proved about this boot, as data. `Copy` so the async
/// warmer can take its own copy into the sweep thread and print the record once
/// the sweep — not the loader — is what actually knows.
#[derive(Debug, Clone, Copy)]
pub struct PleResidencyRecord {
    /// `full` / `hot` / `off`, as `AKS_PLE_PIN` resolved it.
    pub pin_mode: &'static str,
    /// Whether the operator named a mode or the default supplied it.
    pub pin_explicit: bool,
    /// `confirmed` / `unverifiable` / `unpinned` / `not_attempted`.
    pub memlock: &'static str,
    /// Bytes page-locked in SYSTEM RAM. 0 on every unpinned arm.
    pub pinned_bytes: u64,
    /// Bytes the kernel lock ledger reported back (`None` = nothing readable).
    pub ledger_bytes: Option<u64>,
    /// Whole host table: the denominator for both shortfalls.
    pub table_bytes: u64,
    /// `mincore(2)` bytes of that table resident in system RAM right now.
    pub resident_bytes: Option<u64>,
    /// `pin` when the pin itself was the warm path, else the `AKS_PLE_WARM`
    /// label, or `none` when neither ran (HMM / VRAM residency).
    pub warm_mode: &'static str,
    /// Measured ms from bring-up start until the table was usable by the first token.
    pub warm_ms: Option<f64>,
    /// Bytes the page-cache sweep actually `pread`; `None` when no sweep ran.
    pub warm_read_bytes: Option<u64>,
}

impl PleResidencyRecord {
    /// Bytes of the table this boot did NOT page-lock: non-zero on a hot-set pin
    /// and on every unpinned arm. The leg's `ple_memlock` shortfall numerator.
    pub fn pin_shortfall_bytes(&self) -> u64 {
        self.table_bytes.saturating_sub(self.pinned_bytes)
    }

    /// Bytes the sweep failed to pull in — the whole table when no sweep ran.
    pub fn warm_shortfall_bytes(&self) -> u64 {
        self.warm_read_bytes
            .map(|read| self.table_bytes.saturating_sub(read))
            .unwrap_or(self.table_bytes)
    }

    /// The record as ONE line of `key=value` fields in a FIXED order. No value
    /// contains whitespace, so both `awk`-over-fields and
    /// `sed -n 's/.*ple_resident_bytes=\([0-9]\{1,\}\).*/\1/p'` grade it.
    pub fn line(&self) -> String {
        let bytes = |v: Option<u64>| {
            v.map(|b| b.to_string()).unwrap_or_else(|| "unmeasured".to_string())
        };
        let ms = |v: Option<f64>| {
            v.map(|m| format!("{m:.2}")).unwrap_or_else(|| "unmeasured".to_string())
        };
        format!(
            "{PLE_RECORD_PREFIX} PLE RESIDENT ple_pin_mode={} ple_pin_default_on={} ple_memlock={} \
             ple_pinned_bytes={} ple_ledger_bytes={} ple_table_bytes={} ple_shortfall_bytes={} \
             ple_resident_bytes={} ple_state={} ple_warm_mode={} ple_warm_ms={} \
             ple_warm_read_bytes={} ple_warm_shortfall_bytes={} ple_vram_bytes=0",
            self.pin_mode,
            if !self.pin_explicit && self.pin_mode != "off" { 1 } else { 0 },
            self.memlock,
            self.pinned_bytes,
            bytes(self.ledger_bytes),
            self.table_bytes,
            self.pin_shortfall_bytes(),
            bytes(self.resident_bytes),
            ple_warm_verdict(self.resident_bytes, self.table_bytes),
            self.warm_mode,
            ms(self.warm_ms),
            bytes(self.warm_read_bytes),
            self.warm_shortfall_bytes(),
        )
    }

    /// Print the record. `load` calls this exactly once per boot.
    pub fn emit(&self) {
        eprintln!("{}", self.line());
    }
}

/// Retain this owner with native bindings until all GPU reads have completed.
pub struct HmmPleTables {
    weight_ptrs: Vec<u64>,
    scale_ptrs: Vec<u64>,
    _reader: Arc<AksieReader>,
    _pinned: Option<Arc<PlePinnedTable>>,
}

impl HmmPleTables {
    /// Validate and expose HMM / pinned zero-copy table addresses without uploading table data.
    /// Retain the returned reader/pin owners until all GPU reads have completed.
    pub fn from_reader(
        reader: Arc<AksieReader>,
        pinned: Option<Arc<PlePinnedTable>>,
        stream: &Arc<cudarc::driver::CudaStream>,
        offsets: &[u64; 16],
        vocab: &[u64; 16],
    ) -> Result<Self> {
        use cudarc::driver::sys::CUdevice_attribute;
        let ctx = stream.context();
        ensure!(ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)? == 1,
            "PLE HMM requires CUDA pageable memory access (attribute 88)");
        ensure!(ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)? == 1,
            "PLE HMM requires CUDA unified addressing");
        validate_ple_ranges(offsets, vocab)?;
        let mut weight_ptrs = Vec::with_capacity(PLE_SHARD_COUNT);
        let mut scale_ptrs = Vec::with_capacity(PLE_SHARD_COUNT);
        let mut pinned_shards = 0usize;
        for i in 0..PLE_SHARD_COUNT {
            for scales in [false, true] {
                let suffix = if scales { "weight_scale" } else { "weight" };
                let name = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.{suffix}");
                let range = reader.tensor_range(&name)?;
                let desc = reader.metadata.tensors.get(&name).context("missing PLE descriptor")?;
                validate_ple_geometry(&desc.dtype, &desc.shape, range.len(), scales)
                    .with_context(|| format!("validate {name}"))?;
                let address = if let Some(pin) = pinned.as_ref()
                    && let Some(pinned_addr) = pin.translate_file_offset(range.start as u64, range.len())
                {
                    pinned_shards += 1;
                    pinned_addr
                } else {
                    let addr = (reader.mapping_base() as usize).checked_add(range.start)
                        .context("PLE mapping address overflow")?;
                    u64::try_from(addr).context("PLE mapping address exceeds u64")?
                };
                if scales { scale_ptrs.push(address); } else { weight_ptrs.push(address); }
            }
        }
        if pinned_shards > 0 {
            eprintln!(
                "[aksie loader] HmmPleTables bound: {pinned_shards}/256 shard pointers routed to zero-copy pinned host RAM"
            );
        }
        Ok(Self { weight_ptrs, scale_ptrs, _reader: reader, _pinned: pinned })
    }

    pub fn weight_ptrs(&self) -> &[u64] { &self.weight_ptrs }
    pub fn scale_ptrs(&self) -> &[u64] { &self.scale_ptrs }
}


fn validate_ple_geometry(dtype: &str, shape: &[usize], len: usize, scales: bool) -> Result<()> {
    let (expected_dtype, width) = if scales { ("F8_E4M3", 10) } else { ("U8", 80) };
    ensure!(dtype == expected_dtype, "unexpected PLE dtype {dtype}, expected {expected_dtype}");
    ensure!(shape == [PLE_ROWS_PER_SHARD, width], "unexpected PLE shard shape {shape:?}");
    let expected_len = PLE_ROWS_PER_SHARD.checked_mul(width).context("PLE shard size overflow")?;
    ensure!(len == expected_len, "unexpected PLE shard byte length {len}, expected {expected_len}");
    Ok(())
}

fn validate_ple_ranges(offsets: &[u64; 16], vocab: &[u64; 16]) -> Result<()> {
    let total = (PLE_SHARD_COUNT as u64).checked_mul(PLE_ROWS_PER_SHARD as u64)
        .context("PLE row count overflow")?;
    for (i, (&offset, &size)) in offsets.iter().zip(vocab).enumerate() {
        ensure!(size != 0, "PLE head {i} has zero vocabulary");
        let end = offset.checked_add(size).with_context(|| format!("PLE head {i} range overflow"))?;
        ensure!(end <= total, "PLE head {i} range {offset}..{end} exceeds {total} rows");
    }
    Ok(())
}

pub(crate) fn decode_ple_u64s<const N: usize>(bytes: &[u8], name: &str) -> Result<[u64; N]> {
    let expected = N.checked_mul(8).context("PLE parameter size overflow")?;
    ensure!(bytes.len() == expected, "PLE {name} must contain {expected} bytes, got {}", bytes.len());
    let mut values = [0; N];
    let (chunks, _) = bytes.as_chunks::<8>();
    for (value, &chunk) in values.iter_mut().zip(chunks) {
        *value = u64::from_le_bytes(chunk);
    }
    Ok(values)
}

/// Weight storage format tag for canonical Wave-8 `.aksie` tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    /// BF16 / F16 / F32 / I64 / opaque U8 (PLE n-gram table): no scale metadata.
    Plain,
    /// Native MXFP8: `F8_E4M3` codes + `U8` `UE8M0/32` block scales.
    Mxfp8,
    /// e2m1 codes + E4M3/16 block scales, row-major. Requires `weight_scale_2`.
    Nvfp4,
    /// e2m1 codes + E4M3/16 block scales, pre-tiled K1. Requires `weight_scale_2`.
    Nvfp4Tiled,
}

impl WeightFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "PLAIN",
            Self::Mxfp8 => "MXFP8",
            Self::Nvfp4 => "NVFP4",
            Self::Nvfp4Tiled => "NVFP4_TILED",
        }
    }
}

/// Where a format's global scale lives. The PLE n-gram table stores ONE
/// `weight_scale_2` for all 128 shards, not one per shard tensor.
pub fn global_scale_name(base: &str) -> String {
    if let Some(pos) = base.find(".ple_embedding.ngram_embedding.shard_") {
        format!("{}.ple_embedding.ngram_embedding.weight_scale_2", &base[..pos])
    } else {
        format!("{base}.weight_scale_2")
    }
}

// ===========================================================================
// Loader byte census
// ===========================================================================

/// Tensor families for the Wave-8 byte census (zero `mtp.*` families).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Family {
    EmbedHead,
    HcHead,
    HcLayer,
    Router,
    SharedExpert,
    Gdn,
    Qsa,
    ExpertsNvfp4,
    PleProj,
    PleParams,
    PleTable,
    Visual,
    Other,
}

pub const FAMILIES: &[Family] = &[
    Family::EmbedHead,
    Family::HcHead,
    Family::HcLayer,
    Family::Router,
    Family::SharedExpert,
    Family::Gdn,
    Family::Qsa,
    Family::ExpertsNvfp4,
    Family::PleProj,
    Family::PleParams,
    Family::PleTable,
    Family::Visual,
    Family::Other,
];

impl Family {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EmbedHead => "embed_head",
            Self::HcHead => "hc_head",
            Self::HcLayer => "hc_layer",
            Self::Router => "router",
            Self::SharedExpert => "shared_expert",
            Self::Gdn => "gdn",
            Self::Qsa => "qsa",
            Self::ExpertsNvfp4 => "experts_nvfp4",
            Self::PleProj => "ple_proj",
            Self::PleParams => "ple_params",
            Self::PleTable => "ple_table",
            Self::Visual => "visual",
            Self::Other => "other",
        }
    }

    pub fn classify(name: &str) -> Family {
        if name.contains("ple_embedding") {
            return if name.contains(".shard_") { Family::PleTable } else { Family::PleParams };
        }
        if name.starts_with("model.language_model.layers.1.ple.") {
            return Family::PleProj;
        }
        if name.contains(".mlp.experts.") {
            return Family::ExpertsNvfp4;
        }
        if name.contains("embed_tokens") || name.starts_with("lm_head") {
            return Family::EmbedHead;
        }
        if name.starts_with("model.language_model.hyper_connection_mixer.") {
            return Family::HcHead;
        }
        if name.contains("hyper_connection") {
            return Family::HcLayer;
        }
        if name.ends_with(".mlp.gate.weight") {
            return Family::Router;
        }
        if name.contains(".mlp.shared_expert") {
            return Family::SharedExpert;
        }
        if name.contains(".linear_attn.") {
            return Family::Gdn;
        }
        if name.contains(".self_attn.") {
            return Family::Qsa;
        }
        if name.starts_with("model.visual.") {
            return Family::Visual;
        }
        Family::Other
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FamilyBytes {
    pub tensors: u64,
    pub bytes: u64,
}

impl FamilyBytes {
    fn add(&mut self, bytes: u64) {
        self.tensors += 1;
        self.bytes += bytes;
    }
    pub fn gb(self) -> f64 {
        self.bytes as f64 / 1e9
    }
}

/// One census row: what the loader uploaded vs what the container inventory says.
#[derive(Debug, Clone, Copy)]
pub struct CensusRow {
    pub family: Family,
    /// Bytes read from the container for device upload (the ledger).
    pub uploaded: FamilyBytes,
    /// Bytes read and decoded on the host instead of uploaded (PLE parameters).
    pub host: FamilyBytes,
    /// All container bytes in this family, from `metadata.tensors[].size`.
    pub metadata: FamilyBytes,
    /// Container bytes in this family that this load never touched.
    pub untouched: FamilyBytes,
}

/// Per-family byte census with an exact cross-check against the container
/// inventory and against the independent `memcpy_htod` byte counter.
#[derive(Debug, Clone, Default)]
pub struct ByteCensus {
    uploaded: BTreeMap<Family, FamilyBytes>,
    host: BTreeMap<Family, FamilyBytes>,
    seen_device: HashSet<(u64, u64)>,
    seen_host: HashSet<(u64, u64)>,
    rows: Vec<CensusRow>,
    pub metadata_total: u64,
    pub uploaded_total: u64,
    pub host_total: u64,
    pub untouched_total: u64,
    pub memcpy_total: u64,
    pub reconciled: bool,
}

impl ByteCensus {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a container tensor read whose bytes go to the device.
    pub fn record_device(&mut self, family: Family, offset: u64, size: u64, len: usize) -> Result<()> {
        ensure!(
            len as u64 == size,
            "census: read {} bytes for a tensor whose metadata says {size}",
            len
        );
        self.uploaded.entry(family).or_default().add(size);
        self.seen_device.insert((offset, size));
        Ok(())
    }

    /// Record a container tensor read that is decoded on the host, not uploaded.
    pub fn record_host(&mut self, family: Family, offset: u64, size: u64, len: usize) -> Result<()> {
        ensure!(
            len as u64 == size,
            "census: read {} bytes for a tensor whose metadata says {size}",
            len
        );
        self.host.entry(family).or_default().add(size);
        self.seen_host.insert((offset, size));
        Ok(())
    }

    /// Cross-check the ledger against the inventory. Fails loudly on any
    /// disagreement: a family whose uploaded bytes differ from the accounted
    /// metadata bytes, a ledger total that differs from the memcpy counter, or
    /// an inventory that does not partition into uploaded + host + untouched.
    pub fn reconcile(&mut self, metadata: &AksieMetadata, memcpy_total: u64) -> Result<()> {
        let mut meta: BTreeMap<Family, FamilyBytes> = BTreeMap::new();
        let mut acc_dev: BTreeMap<Family, FamilyBytes> = BTreeMap::new();
        let mut acc_host: BTreeMap<Family, FamilyBytes> = BTreeMap::new();
        let mut untouched: BTreeMap<Family, FamilyBytes> = BTreeMap::new();
        let mut total = 0u64;
        for (name, desc) in metadata.tensors.iter() {
            let fam = Family::classify(name);
            meta.entry(fam).or_default().add(desc.size);
            total += desc.size;
            let key = (desc.offset, desc.size);
            if self.seen_device.contains(&key) {
                acc_dev.entry(fam).or_default().add(desc.size);
            } else if self.seen_host.contains(&key) {
                acc_host.entry(fam).or_default().add(desc.size);
            } else {
                untouched.entry(fam).or_default().add(desc.size);
            }
        }
        let mut rows = Vec::new();
        for &fam in FAMILIES {
            let up = self.uploaded.get(&fam).copied().unwrap_or_default();
            let ho = self.host.get(&fam).copied().unwrap_or_default();
            let me = meta.get(&fam).copied().unwrap_or_default();
            let ad = acc_dev.get(&fam).copied().unwrap_or_default();
            let ah = acc_host.get(&fam).copied().unwrap_or_default();
            let un = untouched.get(&fam).copied().unwrap_or_default();
            ensure!(
                up == ad,
                "census: family {} uploaded {:?} but accounted metadata {:?}",
                fam.as_str(), up, ad
            );
            ensure!(
                ho == ah,
                "census: family {} host-decoded {:?} but accounted metadata {:?}",
                fam.as_str(), ho, ah
            );
            ensure!(
                me.bytes == ad.bytes + ah.bytes + un.bytes && me.tensors == ad.tensors + ah.tensors + un.tensors,
                "census: family {} inventory does not partition ({} vs {}+{}+{})",
                fam.as_str(), me.bytes, ad.bytes, ah.bytes, un.bytes
            );
            if me.tensors == 0 && up.tensors == 0 && ho.tensors == 0 {
                continue;
            }
            rows.push(CensusRow { family: fam, uploaded: up, host: ho, metadata: me, untouched: un });
        }
        let uploaded_total: u64 = rows.iter().map(|r| r.uploaded.bytes).sum();
        let host_total: u64 = rows.iter().map(|r| r.host.bytes).sum();
        let untouched_total: u64 = rows.iter().map(|r| r.untouched.bytes).sum();
        ensure!(
            uploaded_total == memcpy_total,
            "census: ledger says {uploaded_total} device bytes but the memcpy counter says {memcpy_total}"
        );
        ensure!(
            uploaded_total + host_total + untouched_total == total,
            "census: {} + {} + {} != inventory total {total}",
            uploaded_total, host_total, untouched_total
        );
        self.rows = rows;
        self.metadata_total = total;
        self.uploaded_total = uploaded_total;
        self.host_total = host_total;
        self.untouched_total = untouched_total;
        self.memcpy_total = memcpy_total;
        self.reconciled = true;
        Ok(())
    }

    pub fn rows(&self) -> &[CensusRow] {
        &self.rows
    }

    /// Uploaded bytes for one family (0 when the family was not uploaded).
    pub fn family_bytes(&self, family: Family) -> u64 {
        self.rows.iter().find(|r| r.family == family).map(|r| r.uploaded.bytes).unwrap_or(0)
    }

    pub fn family_bytes_by_name(&self, name: &str) -> u64 {
        self.rows.iter().find(|r| r.family.as_str() == name).map(|r| r.uploaded.bytes).unwrap_or(0)
    }

    pub fn total_uploaded_bytes(&self) -> u64 {
        self.uploaded_total
    }

    /// The honest "container loaded" figure: every byte this load put in VRAM,
    /// not just the expert tiers.
    pub fn print(&self) {
        eprintln!("[census] {:<16} {:>9} {:>12} {:>12} {:>12}  inventory GB",
            "family", "tensors", "uploaded GB", "host GB", "untouched GB");
        for r in &self.rows {
            eprintln!("[census] {:<16} {:>9} {:>12.4} {:>12.6} {:>12.4}  {:>12.4}",
                r.family.as_str(),
                r.uploaded.tensors + r.host.tensors + r.untouched.tensors,
                r.uploaded.gb(), r.host.gb(), r.untouched.gb(), r.metadata.gb());
        }
        eprintln!("[census] {:<16} {:>9} {:>12.4} {:>12.6} {:>12.4}  {:>12.4}",
            "TOTAL",
            self.rows.iter().map(|r| r.uploaded.tensors + r.host.tensors + r.untouched.tensors).sum::<u64>(),
            self.uploaded_total as f64 / 1e9,
            self.host_total as f64 / 1e9,
            self.untouched_total as f64 / 1e9,
            self.metadata_total as f64 / 1e9);
        eprintln!("[census] cross-check: ledger == memcpy counter == {} B; inventory partition exact; reconciled={}",
            self.memcpy_total, self.reconciled);
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "schema": "aks.loader-census/1",
            "reconciled": self.reconciled,
            "memcpy_total_bytes": self.memcpy_total,
            "uploaded_total_bytes": self.uploaded_total,
            "host_total_bytes": self.host_total,
            "untouched_total_bytes": self.untouched_total,
            "metadata_total_bytes": self.metadata_total,
            "families": self.rows.iter().map(|r| serde_json::json!({
                "family": r.family.as_str(),
                "uploaded": {"tensors": r.uploaded.tensors, "bytes": r.uploaded.bytes},
                "host": {"tensors": r.host.tensors, "bytes": r.host.bytes},
                "untouched": {"tensors": r.untouched.tensors, "bytes": r.untouched.bytes},
                "metadata": {"tensors": r.metadata.tensors, "bytes": r.metadata.bytes},
            })).collect::<Vec<_>>(),
        })
    }

    /// Emit the machine-readable census for `tools/census.py --loader-census`.
    pub fn write_json(&self, path: &Path) -> Result<()> {
        let blob = serde_json::to_vec_pretty(&self.to_json())?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(path, blob).with_context(|| format!("write census {}", path.display()))?;
        eprintln!("[census] wrote {}", path.display());
        Ok(())
    }
}

/// Authoritative per-pass DRAM byte census derived directly from `AksieMetadata`
/// tensors at container load (`p3_15`). Eliminates hardcoded NVFP4/FP8 literals
/// (`4.395434` / `5.335823`) on `DevelopingDad-plan11-pristine.aksie`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassByteCensus {
    /// GDN + QSA (excl. dormant indexer) + shared expert + router + hc_layer +
    /// hc_head + ple_proj + embed_tokens(1 row) + minor norms.
    pub dense_trunk_no_lmhead_bytes: u64,
    /// 10/512 active routed experts across 48 layers + `weight_scale_2`.
    pub experts_per_row_bytes: u64,
    /// Full 512/512 routed expert pool across 48 layers + `weight_scale_2`.
    pub experts_pool_bytes: u64,
    /// `lm_head` (+ `lm_head.weight_scale` if FP8).
    pub lm_head_bytes: u64,
    /// Dormant `self_attn.indexer` bytes (tracked for audit, excluded from active pass).
    pub qsa_indexer_bytes: u64,
    /// 36 * 48 * 128 * 128 * 2 * 2 = 113,246,208 B (BF16 GDN state R+W).
    pub gdn_state_rw_bytes: u64,
    /// 36 * (3 + 4) * 10240 * 4 + 491,520 = 10,813,440 B (GDN + PLE conv hist R+W).
    pub conv_hist_rw_bytes: u64,
    /// M=1 split-K partials when not L2-pinned (`39,321,600 B`, or `0` once fused/L2-pinned).
    pub scratch_m1_bytes: u64,
    /// QSA K8V4 bytes per cached token across 12 QSA layers (`12 * 804 = 9,648 B/tok`).
    pub qsa_kv_bytes_per_tok: u64,
    /// Host-RAM HMM PLE gather bytes per token (`1,440 B/tok`, PCIe/HMM, NEVER GDDR7 DRAM).
    pub ple_host_hmm_bytes_per_tok: u64,
}

impl PassByteCensus {
    pub fn from_metadata(meta: &AksieMetadata) -> Self {
        let mut dense_trunk_no_lmhead_bytes: u64 = 5_120; // 1 row BF16 embed_tokens
        let mut experts_pool_bytes: u64 = 0;
        let mut lm_head_bytes: u64 = 0;
        let mut qsa_indexer_bytes: u64 = 0;

        for (name, desc) in &meta.tensors {
            if name.starts_with("lm_head.") {
                lm_head_bytes += desc.size;
                continue;
            }
            if name.contains(".self_attn.indexer.") {
                qsa_indexer_bytes += desc.size;
                continue;
            }
            let fam = Family::classify(name);
            match fam {
                Family::ExpertsNvfp4 => experts_pool_bytes += desc.size,
                Family::Gdn
                | Family::Qsa
                | Family::SharedExpert
                | Family::Router
                | Family::HcLayer
                | Family::HcHead
                | Family::PleProj => dense_trunk_no_lmhead_bytes += desc.size,
                Family::Other => {
                    if !name.contains("embed_tokens") && !name.contains("lm_head") {
                        dense_trunk_no_lmhead_bytes += desc.size;
                    }
                }
                Family::EmbedHead
                | Family::PleTable
                | Family::PleParams
                | Family::Visual => {}
            }
        }
        // 10 active experts of 512 per layer (exact integer math matching tiled + wscale_2).
        let experts_per_row_bytes = (experts_pool_bytes * 10) / 512;
        Self {
            dense_trunk_no_lmhead_bytes,
            experts_per_row_bytes,
            experts_pool_bytes,
            lm_head_bytes,
            qsa_indexer_bytes,
            gdn_state_rw_bytes: 36 * 48 * 128 * 128 * 2 * 2,
            conv_hist_rw_bytes: 36 * (3 + 4) * 10_240 * 4 + 491_520,
            scratch_m1_bytes: 0, // 0 once L2-pinned / split-K eliminated in Phase 3
            qsa_kv_bytes_per_tok: 12 * 804,
            ple_host_hmm_bytes_per_tok: 1_440,
        }
    }

    #[inline]
    pub fn base_weights_bytes(&self) -> u64 {
        self.dense_trunk_no_lmhead_bytes + self.experts_per_row_bytes + self.lm_head_bytes
    }
}

// Independent counter of the bytes actually handed to `memcpy_htod`, so the
// per-tensor ledger can be cross-checked against something it did not produce.
thread_local! {
    static DEVICE_UPLOAD_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn note_device_upload(len: usize) {
    DEVICE_UPLOAD_BYTES.with(|c| c.set(c.get().saturating_add(len as u64)));
}

pub fn device_upload_bytes() -> u64 {
    DEVICE_UPLOAD_BYTES.with(|c| c.get())
}

fn reset_device_upload_bytes() {
    DEVICE_UPLOAD_BYTES.with(|c| c.set(0));
}

// ===========================================================================
// Wave-8 optimal single-path container schema validation
// ===========================================================================

fn require_tensor<'a>(
    meta: &'a AksieMetadata,
    name: &str,
    expected_dtype: &str,
    role: &str,
) -> Result<&'a aks_core::container::TensorDescriptor> {
    let desc = meta.tensors.get(name).with_context(|| {
        format!(
            "SUBOPTIMAL .aksie CONTAINER ({role}): missing required tensor `{name}` \
             (expected dtype `{expected_dtype}`). Repack with `aks-repack opt-aksie` \
             to produce DevelopingDad-opt-v1.aksie"
        )
    })?;
    ensure!(
        desc.dtype == expected_dtype,
        "SUBOPTIMAL .aksie CONTAINER ({role}): tensor `{name}` has dtype `{}` \
         (expected `{expected_dtype}`). Repack with `aks-repack opt-aksie` \
         to produce DevelopingDad-opt-v1.aksie",
        desc.dtype
    );
    Ok(desc)
}

fn require_mxfp8_pair(meta: &AksieMetadata, base: &str, role: &str) -> Result<()> {
    require_tensor(meta, &format!("{base}.weight"), "F8_E4M3", role)?;
    require_tensor(meta, &format!("{base}.weight_scale"), "U8", role)?;
    Ok(())
}

/// Strictly validates the Wave-8 single-path optimal `.aksie` schema BEFORE any GPU upload:
/// - ZERO dead `mtp.*` tensors.
/// - Native `MXFP8` (`F8_E4M3` + `U8` scale) for `lm_head` (`head_fp8 = true`),
///   all `2 * num_layers + 1` (97) Hyper-Connection mixers (`hc_fp8 = true`), and
///   all dense trunk projections (`trunk_nvfp4 = false`).
/// - Pre-tiled `NVFP4_TILED` + `E4M3_TILED` + `F32` `weight_scale_2` for all routed MoE experts.
/// - All `128` host-mapped PLE n-gram shards (`U8` + `F8_E4M3`) + `F32` `weight_scale_2`.
pub fn validate_optimal_container_metadata(meta: &AksieMetadata) -> Result<()> {
    let mtp_count = meta.tensors.keys().filter(|n| n.starts_with("mtp.")).count();
    ensure!(
        mtp_count == 0,
        "SUBOPTIMAL .aksie CONTAINER: found {mtp_count} dead `mtp.*` tensors; \
         Wave-8 single-path requires zero `mtp.*` tensors — repack with `aks-repack opt-aksie`"
    );
    ensure!(
        meta.num_layers > 0 && meta.num_experts > 0,
        "SUBOPTIMAL .aksie CONTAINER: invalid geometry num_layers={} num_experts={}",
        meta.num_layers,
        meta.num_experts
    );

    // 1. Embeddings + native MXFP8 lm_head (`head_fp8 = true`)
    require_tensor(meta, "model.language_model.embed_tokens.weight", "BF16", "embed_tokens")?;
    require_mxfp8_pair(meta, "lm_head", "native MXFP8 lm_head (head_fp8=true)")?;

    // 2. Native MXFP8 head Hyper-Connection mixer (`hc_fp8 = true`)
    require_mxfp8_pair(
        meta,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down",
        "native MXFP8 head HC (hc_fp8=true)",
    )?;
    require_mxfp8_pair(
        meta,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        "native MXFP8 head HC (hc_fp8=true)",
    )?;

    // 3. Per-layer native MXFP8 HC + dense trunk + pre-tiled NVFP4 routed experts
    let num_layers = meta.num_layers;
    let num_experts = meta.num_experts;
    for l in 0..num_layers {
        let lp = format!("model.language_model.layers.{l}");
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for dir in ["input_mix_weight_down", "input_mix_weight_up"] {
                require_mxfp8_pair(
                    meta,
                    &format!("{lp}.{hc}.{dir}"),
                    "native MXFP8 layer HC (hc_fp8=true)",
                )?;
            }
        }
        for sh in ["gate_proj", "up_proj", "down_proj"] {
            require_mxfp8_pair(
                meta,
                &format!("{lp}.mlp.shared_expert.{sh}"),
                "native MXFP8 dense trunk (trunk_nvfp4=false)",
            )?;
        }
        if (l + 1) % 4 == 0 {
            for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                require_mxfp8_pair(
                    meta,
                    &format!("{lp}.self_attn.{p}"),
                    "native MXFP8 QSA trunk (trunk_nvfp4=false)",
                )?;
            }
            require_mxfp8_pair(
                meta,
                &format!("{lp}.self_attn.indexer.index_qk_proj"),
                "native MXFP8 QSA indexer (trunk_nvfp4=false)",
            )?;
        } else {
            for p in ["in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"] {
                require_mxfp8_pair(
                    meta,
                    &format!("{lp}.linear_attn.{p}"),
                    "native MXFP8 GDN trunk (trunk_nvfp4=false)",
                )?;
            }
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            for e in 0..num_experts {
                let ep = format!("{lp}.mlp.experts.{e}.{proj}");
                require_tensor(meta, &format!("{ep}.weight_tiled"), "NVFP4_TILED", "routed MoE")?;
                require_tensor(meta, &format!("{ep}.scale_tiled"), "E4M3_TILED", "routed MoE")?;
                require_tensor(meta, &format!("{ep}.weight_scale_2"), "F32", "routed MoE global scale")?;
            }
        }
    }

    // 4. Host-mapped PLE n-gram table shards + global scale
    for i in 0..PLE_SHARD_COUNT {
        let sp = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}");
        require_tensor(meta, &format!("{sp}.weight"), "U8", "HMM PLE shard")?;
        require_tensor(meta, &format!("{sp}.weight_scale"), "F8_E4M3", "HMM PLE shard scale")?;
    }
    require_tensor(
        meta,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2",
        "F32",
        "HMM PLE global scale",
    )?;
    Ok(())
}

/// Reader wrapper feeding [`ByteCensus`] on every tensor read.
struct Tracked<'a> {
    reader: &'a AksieReader,
    census: RefCell<ByteCensus>,
}

impl<'a> Tracked<'a> {
    fn new(reader: &'a AksieReader) -> Self {
        Self {
            reader,
            census: RefCell::new(ByteCensus::new()),
        }
    }

    fn bytes(&self, name: &str) -> Result<&'a [u8]> {
        let desc = self
            .reader
            .metadata
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found in .aksie container"))?;
        let raw = self.reader.tensor_bytes(name)?;
        let family = Family::classify(name);
        if is_host_decoded(name) {
            self.census
                .borrow_mut()
                .record_host(family, desc.offset, desc.size, raw.len())?;
        } else {
            self.census
                .borrow_mut()
                .record_device(family, desc.offset, desc.size, raw.len())?;
        }
        Ok(raw)
    }

    fn into_census(self) -> ByteCensus {
        self.census.into_inner()
    }

    /// Reads every expert's container `weight_scale_2` through the census, failing loudly
    /// on any missing, non-finite, or non-positive scale (zero uncalibrated fallback).
    fn expert_global_scales(&self, mlp_prefix: &str, proj: &str, experts: usize) -> Result<Vec<f32>> {
        ensure!(experts > 0, "expert_global_scales needs at least one expert");
        let mut values = Vec::with_capacity(experts);
        for e in 0..experts {
            let base = format!("{mlp_prefix}.experts.{e}.{proj}");
            let gname = global_scale_name(&base);
            let wb = self.bytes(&gname)?;
            ensure!(wb.len() >= 4, "{gname} is {} bytes, need 4", wb.len());
            let v = f32::from_le_bytes(wb[0..4].try_into()?);
            ensure!(
                v.is_finite() && v > 0.0,
                "container weight_scale_2 for {base} = {v}: must be positive and finite"
            );
            values.push(v);
        }
        Ok(values)
    }
}

/// The only container reads that are decoded on the host instead of uploaded:
/// the PLE n-gram parameters consumed by `decode_ple_u64s`.
fn is_host_decoded(name: &str) -> bool {
    name.ends_with("ple_embedding.layer_multipliers")
        || name.ends_with("ple_embedding.ngram_heads_offsets")
        || name.ends_with("ple_embedding.ngram_heads_vocab_sizes")
        || name.ends_with("ple_embedding.ngram_embedding.weight_scale_2")
}

pub struct AksieContainerModel {
    pub reader: Arc<AksieReader>,
    /// True when the container stores the trunk projections as packed NVFP4
    /// (2 codes/byte + UE8M0/32 scales) instead of MXFP8.
    pub trunk_nvfp4: bool,
    pub embed_tokens: CudaSlice<u8>,
    pub lm_head: CudaSlice<u8>,
    pub lm_head_s: Option<CudaSlice<u8>>,
    pub head_fp8: bool,
    pub hc_head_norm: CudaSlice<u8>,
    pub hc_head_down: CudaSlice<u8>,
    pub hc_head_up: CudaSlice<u8>,
    pub hc_head_down_s: Option<CudaSlice<u8>>,
    pub hc_head_up_s: Option<CudaSlice<u8>>,
    pub gate_w: Vec<CudaSlice<u8>>,
    pub sh_gate: Vec<CudaSlice<u8>>,
    pub sh_up: Vec<CudaSlice<u8>>,
    pub sh_down: Vec<CudaSlice<u8>>,
    // MXFP8 block scales (U8 [M,K/32] UE8M0) for dense trunk
    pub sh_gate_s: Vec<CudaSlice<u8>>,
    pub sh_up_s: Vec<CudaSlice<u8>>,
    pub sh_down_s: Vec<CudaSlice<u8>>,
    pub sh_gate_scalar: Vec<CudaSlice<u8>>, // BF16 [1,2560]
    pub gdn_qkv: Vec<CudaSlice<u8>>,
    pub gdn_z: Vec<CudaSlice<u8>>,
    pub gdn_out: Vec<CudaSlice<u8>>,
    pub gdn_qkv_s: Vec<CudaSlice<u8>>,
    pub gdn_z_s: Vec<CudaSlice<u8>>,
    pub gdn_out_s: Vec<CudaSlice<u8>>,
    pub gdn_alpha: Vec<CudaSlice<u8>>, // F8 [48,2560]
    pub gdn_alpha_s: Vec<CudaSlice<u8>>,
    pub gdn_beta: Vec<CudaSlice<u8>>,
    pub gdn_beta_s: Vec<CudaSlice<u8>>,
    pub gdn_a_log: Vec<CudaSlice<u8>>, // BF16 [48]
    pub gdn_dt_bias: Vec<CudaSlice<u8>>, // BF16 [48]
    pub gdn_conv: Vec<CudaSlice<u8>>, // BF16 [10240,1,4]
    pub gdn_norm: Vec<CudaSlice<u8>>, // BF16 [128]
    pub qsa_q: Vec<CudaSlice<u8>>,
    pub qsa_k: Vec<CudaSlice<u8>>,
    pub qsa_v: Vec<CudaSlice<u8>>,
    pub qsa_o: Vec<CudaSlice<u8>>,
    pub qsa_q_s: Vec<CudaSlice<u8>>,
    pub qsa_k_s: Vec<CudaSlice<u8>>,
    pub qsa_v_s: Vec<CudaSlice<u8>>,
    pub qsa_o_s: Vec<CudaSlice<u8>>,
    pub qsa_q_norm: Vec<CudaSlice<u8>>, // BF16 [256]
    pub qsa_k_norm: Vec<CudaSlice<u8>>,
    pub qsa_index_qk: Vec<CudaSlice<u8>>, // F8 [640,2560]
    pub qsa_index_qk_s: Vec<CudaSlice<u8>>,
    pub qsa_index_q_norm: Vec<CudaSlice<u8>>, // BF16 [128] (+1 folding done in kernel)
    pub qsa_index_k_norm: Vec<CudaSlice<u8>>,
    // Per-layer hyper-connections (2x per layer + head above; native MXFP8 down/up)
    pub hc_attn_norm: Vec<CudaSlice<u8>>, // F32 [10240]
    pub hc_attn_down: Vec<CudaSlice<u8>>, // F8_E4M3 [320,10240]
    pub hc_attn_up: Vec<CudaSlice<u8>>, // F8_E4M3 [10240,320]
    pub hc_attn_inject: Vec<CudaSlice<u8>>, // BF16 [4,10240]
    pub hc_ffn_norm: Vec<CudaSlice<u8>>,
    pub hc_ffn_down: Vec<CudaSlice<u8>>,
    pub hc_ffn_up: Vec<CudaSlice<u8>>,
    pub hc_attn_down_s: Vec<CudaSlice<u8>>,
    pub hc_attn_up_s: Vec<CudaSlice<u8>>,
    pub hc_ffn_down_s: Vec<CudaSlice<u8>>,
    pub hc_ffn_up_s: Vec<CudaSlice<u8>>,
    pub hc_fp8: bool,
    pub hc_ffn_inject: Vec<CudaSlice<u8>>,
    // PLE (layer 1)
    pub ple_residency: PleResidency,
    /// H01: owner of the page-locked host PLE table (`AKS_PLE_PIN=1|2`); `None`
    /// unless the operator asked for a pin. Page-locking is a SYSTEM-RAM operation
    /// on the container mapping, so since W13-HMM1 it is legal under `Cpu` AND under
    /// `Hmm` (the device reads those very pages); `Vram` + pin stays a config error.
    /// Pins SYSTEM RAM only — D7 and G-PLE hold: 0 table bytes in VRAM either way.
    pub ple_pin: Option<Arc<PlePinnedTable>>,
    /// W13-HMM1 (req 3): owner of the host-mapped n-gram table for the `Hmm`
    /// residency. `Some` on every `Hmm` boot -- the build below makes a `None`
    /// under `Hmm` unrepresentable and the completeness guard after it refuses a
    /// half-built one -- `None` under `Cpu`/`Vram`. It carries the
    /// `PLE_SHARD_COUNT` weight and scale base addresses that feed
    /// `dt[75]`/`dt[76]` (`weight_ptrs()` / `scale_ptrs()`, each
    /// `mapping_base + shard range.start`) plus the `Arc<AksieReader>` those
    /// addresses point into. RETENTION IS DEVICE CORRECTNESS, NOT BOOKKEEPING
    /// (lead binding-interface note, 2026-11-15): the captured graph bakes only
    /// `dt` -- the 128 shard bases are loaded FROM DEVICE MEMORY AT REPLAY TIME,
    /// one `ld.b64` per gathered row -- so the address words stay live long after
    /// `load` returned. If this owner, or the `Arc<AksieReader>` and the mmap
    /// inside it (crates/core/src/container.rs:175-177: `mapping_base()` is
    /// `self.mmap.as_ptr()`), ever drops while the model lives, every later token
    /// dereferences an unmapped host VA: not a refusal, a garbage read. This field
    /// therefore has to live as long as the model, which is exactly as long as the
    /// captured graph can be replayed -- it is not an optimisation and nothing may
    /// take it, clone it away, or drop it after boot. Values are plain `u64` +
    /// `Arc`, so `Send + Sync` holds as the doc at :1108 requires. Never
    /// uploaded: the table stays in SYSTEM RAM. HMM2 reads
    /// `model.cm.ple_hmm` -> `Option<HmmPleTables>`.
    pub ple_hmm: Option<HmmPleTables>,
    /// Measured host-RAM residency (in bytes) of the PLE n-gram table after
    /// boot-time bring-up (`mincore(2)`).
    pub ple_resident_bytes: Option<u64>,
    pub ple_key: CudaSlice<u8>, // BF16 [10240,2560]
    pub ple_value: CudaSlice<u8>, // BF16 [2560,2560]
    pub ple_norm_key: CudaSlice<u8>, // F32 [10240]
    pub ple_norm_query: CudaSlice<u8>,
    pub ple_norm_conv: CudaSlice<u8>,
    pub ple_conv: CudaSlice<u8>, // BF16 [10240,1,4]
    pub ple_mult: [u64; 3],
    pub ple_offsets: [u64; 16],
    pub ple_vocab: [u64; 16],
    pub ple_global_scale: f32,
    pub tier_codes: Vec<CudaSlice<u8>>,
    pub tier_scales: Vec<CudaSlice<u8>>,
    /// Per-tier global weight_scale_2 per expert: [48*3] x [512] F32
    pub tier_wscale: Vec<CudaSlice<f32>>,
    /// Measured per-family byte census cross-checked against container inventory and memcpy counter.
    pub census: ByteCensus,
    /// Authoritative per-pass DRAM byte census derived from container metadata.
    pub pass_census: PassByteCensus,
}

fn up_u8(stream: &Arc<cudarc::driver::CudaStream>, raw: &[u8]) -> Result<CudaSlice<u8>> {
    let mut d = stream.alloc_zeros::<u8>(raw.len())?;
    stream.memcpy_htod(raw, &mut d)?;
    note_device_upload(raw.len());
    Ok(d)
}

fn is_ple_retained_tensor(name: &str) -> bool {
    name.contains("ple_embedding") || name.starts_with("model.language_model.layers.1.ple.")
}

/// Drop already-uploaded dense trunk, embedding, and `lm_head` page-cache
/// pages before the H02 expert-tier loop starts (`~4.69 GB` on the served
/// container), keeping transient boot page cache below 2 GiB.
fn drop_non_ple_trunk_pages(reader: &AksieReader) {
    let names: Vec<&str> = reader
        .metadata
        .tensors
        .keys()
        .filter(|name| !is_ple_retained_tensor(name) && !name.contains(".mlp.experts."))
        .map(String::as_str)
        .collect();
    let _ = reader.drop_tensors_pages(&names);
}

/// Drop one H02 expert tier's uploaded (`weight_tiled`, `scale_tiled`,
/// `weight_scale_2`) and skipped untiled mirror (`weight`, `weight_scale`)
/// pages from Linux page cache after `stream.synchronize()` and after reaping
/// the next-tier readahead worker.
fn h02_drop_tier_pages(reader: &AksieReader, layer: usize, proj: &str, num_experts: usize) {
    let mut names: Vec<String> = Vec::with_capacity(num_experts * 5);
    for e in 0..num_experts {
        let base = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{proj}");
        for suffix in [
            "weight_tiled",
            "scale_tiled",
            "weight_scale_2",
            "weight",
            "weight_scale",
        ] {
            let name = format!("{base}.{suffix}");
            if reader.metadata.tensors.contains_key(&name) {
                names.push(name);
            }
        }
    }
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let _ = reader.drop_tensors_pages(&refs);
}

/// Final merged non-PLE page-cache sweep (`MADV_DONTNEED` +
/// `POSIX_FADV_DONTNEED`), returning total non-PLE tensor payload bytes.
fn drop_all_non_ple_pages(reader: &AksieReader) -> u64 {
    let mut dropped = 0u64;
    let mut names: Vec<&str> = Vec::with_capacity(reader.metadata.tensors.len());
    for (name, desc) in reader.metadata.tensors.iter() {
        if is_ple_retained_tensor(name) {
            continue;
        }
        names.push(name.as_str());
        dropped += desc.size;
    }
    let _ = reader.drop_tensors_pages(&names);
    dropped
}

impl AksieContainerModel {
    /// L5-A2: Total byte size of the host-resident PLE n-gram table in this container (`0 B` VRAM).
    pub fn ple_table_bytes(&self) -> u64 {
        self.reader
            .metadata
            .tensors
            .iter()
            .filter(|(name, _)| name.contains("ple_embedding"))
            .map(|(_, desc)| desc.size)
            .sum()
    }

    /// L5-A2: Bytes of the host PLE n-gram table currently page-locked (`0` when unpinned / HMM warm-only).
    pub fn ple_pinned_bytes(&self) -> u64 {
        self.ple_pin
            .as_ref()
            .map(|p| p.pinned_bytes())
            .unwrap_or(0)
    }

    /// L5-A2: Unpinned host PLE bytes (`ple_table_bytes - ple_pinned_bytes`) that Linux `/proc/meminfo`
    /// counts inside `MemAvailable` even though evicting them degrades PLE gather latency. Pass this
    /// to `HostMemGuard::check_with_ple` / `RadixPrefixCache::set_unpinned_ple_bytes`.
    pub fn unpinned_ple_bytes(&self) -> u64 {
        self.ple_table_bytes().saturating_sub(self.ple_pinned_bytes())
    }

    /// L5-A4: Page-aligned mapping-relative byte spans covering the host PLE n-gram table.
    pub fn ple_spans(&self) -> Vec<(u64, u64)> {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for (name, desc) in self.reader.metadata.tensors.iter() {
            if name.contains("ple_embedding") {
                ranges.push((desc.offset, desc.size));
            }
        }
        ple_pin_spans(&ranges, self.reader.mapping_len() as u64)
    }

    /// Query live host-RAM residency (in bytes) of the PLE n-gram table via `mincore(2)`.
    pub fn query_ple_resident_bytes(&self) -> Option<u64> {
        let spans = self.ple_spans();
        ple_resident_bytes(&self.reader, &spans)
    }

    pub fn load(
        path: &Path,
        ctx: &Arc<CudaContext>,
        stream: &Arc<cudarc::driver::CudaStream>,
    ) -> Result<Self> {
        // Refuse legacy MTP and uncalibrated overrides upfront before touching GPU or disk.
        ensure!(
            !crate::native_engine::env_flag_on("AKS_MTP"),
            "GUARD tag=W13_MTP_ARM site=AksieContainerModel::load verdict=REFUSE arm=MTP_DRAFTER: \
             legacy MTP drafter is deleted in Wave-8 single-path — unset AKS_MTP"
        );
        ensure!(
            !crate::native_engine::env_flag_on("AKS_UNCALIBRATED"),
            "GUARD tag=W8_UNCALIBRATED site=AksieContainerModel::load verdict=REFUSE: \
             AKS_UNCALIBRATED override is deleted in Wave-8 single-path — unset AKS_UNCALIBRATED"
        );

        let ple_residency = PleResidency::from_env(ctx)?;
        let (ple_pin_mode, ple_pin_explicit) = PlePinMode::resolve(ple_residency)?;
        let ple_warm_mode = PleWarmMode::from_env()?;
        if ple_warm_mode == PleWarmMode::Sync && ple_pin_mode != PlePinMode::Off {
            eprintln!(
                "[aksie loader] PLE warm mode={} overridden: AKS_PLE_PIN={} prefaults the same \
                 pages synchronously, so no separate sweep runs",
                ple_warm_mode.label(),
                ple_pin_mode.label(),
            );
        }

        let t0 = std::time::Instant::now();
        eprintln!("[aksie loader] opening container: {}", path.display());
        let reader = Arc::new(
            AksieReader::open(path)
                .with_context(|| format!("open .aksie container {}", path.display()))?,
        );

        // Enforce Wave-8 optimal single-path MXFP8 schema BEFORE uploading a single byte!
        validate_optimal_container_metadata(&reader.metadata)?;

        reset_device_upload_bytes();
        let tr = Tracked::new(&reader);

        eprintln!("[aksie loader] uploading embed_tokens and native MXFP8 lm_head...");
        let embed_raw = tr.bytes("model.language_model.embed_tokens.weight")?;
        let embed_tokens = up_u8(stream, embed_raw)?;

        let head_fp8 = true;
        let lm_head = up_u8(stream, tr.bytes("lm_head.weight")?)?;
        let lm_head_s = Some(up_u8(stream, tr.bytes("lm_head.weight_scale")?)?);

        let hc_fp8 = true;
        let hc_head_norm =
            up_u8(stream, tr.bytes("model.language_model.hyper_connection_mixer.hc_norm.weight")?)?;
        let hc_head_down = up_u8(
            stream,
            tr.bytes("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")?,
        )?;
        let hc_head_up = up_u8(
            stream,
            tr.bytes("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")?,
        )?;
        let hc_head_down_s = Some(up_u8(
            stream,
            tr.bytes("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight_scale")?,
        )?);
        let hc_head_up_s = Some(up_u8(
            stream,
            tr.bytes("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight_scale")?,
        )?);

        let num_layers = reader.metadata.num_layers;
        let num_experts = reader.metadata.num_experts;
        eprintln!(
            "[aksie loader] full residency: {} layers x {} experts (native MXFP8 trunk/HC/head)...",
            num_layers, num_experts
        );

        let mut gate_w: Vec<CudaSlice<u8>> = Vec::with_capacity(num_layers);
        let mut sh_gate = Vec::with_capacity(num_layers);
        let mut sh_up = Vec::with_capacity(num_layers);
        let mut sh_down = Vec::with_capacity(num_layers);
        let mut sh_gate_s = Vec::with_capacity(num_layers);
        let mut sh_up_s = Vec::with_capacity(num_layers);
        let mut sh_down_s = Vec::with_capacity(num_layers);
        let mut sh_gate_scalar = Vec::with_capacity(num_layers);
        let mut gdn_qkv = Vec::with_capacity(36);
        let mut gdn_z = Vec::with_capacity(36);
        let mut gdn_out = Vec::with_capacity(36);
        let mut gdn_qkv_s = Vec::with_capacity(36);
        let mut gdn_z_s = Vec::with_capacity(36);
        let mut gdn_out_s = Vec::with_capacity(36);
        let mut gdn_alpha = Vec::with_capacity(36);
        let mut gdn_alpha_s = Vec::with_capacity(36);
        let mut gdn_beta = Vec::with_capacity(36);
        let mut gdn_beta_s = Vec::with_capacity(36);
        let mut gdn_a_log = Vec::with_capacity(36);
        let mut gdn_dt_bias = Vec::with_capacity(36);
        let mut gdn_conv = Vec::with_capacity(36);
        let mut gdn_norm = Vec::with_capacity(36);
        let mut qsa_q = Vec::with_capacity(12);
        let mut qsa_k = Vec::with_capacity(12);
        let mut qsa_v = Vec::with_capacity(12);
        let mut qsa_o = Vec::with_capacity(12);
        let mut qsa_q_s = Vec::with_capacity(12);
        let mut qsa_k_s = Vec::with_capacity(12);
        let mut qsa_v_s = Vec::with_capacity(12);
        let mut qsa_o_s = Vec::with_capacity(12);
        let mut qsa_q_norm = Vec::with_capacity(12);
        let mut qsa_k_norm = Vec::with_capacity(12);
        let mut qsa_index_qk = Vec::with_capacity(12);
        let mut qsa_index_qk_s = Vec::with_capacity(12);
        let mut qsa_index_q_norm = Vec::with_capacity(12);
        let mut qsa_index_k_norm = Vec::with_capacity(12);
        let mut hc_attn_norm = Vec::with_capacity(num_layers);
        let mut hc_attn_down = Vec::with_capacity(num_layers);
        let mut hc_attn_up = Vec::with_capacity(num_layers);
        let mut hc_attn_inject = Vec::with_capacity(num_layers);
        let mut hc_ffn_norm = Vec::with_capacity(num_layers);
        let mut hc_ffn_down = Vec::with_capacity(num_layers);
        let mut hc_ffn_up = Vec::with_capacity(num_layers);
        let mut hc_ffn_inject = Vec::with_capacity(num_layers);
        let mut hc_attn_down_s = Vec::with_capacity(num_layers);
        let mut hc_attn_up_s = Vec::with_capacity(num_layers);
        let mut hc_ffn_down_s = Vec::with_capacity(num_layers);
        let mut hc_ffn_up_s = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            hc_attn_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.attn_hyper_connection.hc_norm.weight"))?)?);
            hc_attn_down.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.attn_hyper_connection.input_mix_weight_down.weight"))?)?);
            hc_attn_down_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.attn_hyper_connection.input_mix_weight_down.weight_scale"))?)?);
            hc_attn_up.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.attn_hyper_connection.input_mix_weight_up.weight"))?)?);
            hc_attn_up_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.attn_hyper_connection.input_mix_weight_up.weight_scale"))?)?);
            hc_attn_inject.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.attn_hyper_connection.block_inject_weight.weight"))?)?);
            hc_ffn_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp_hyper_connection.hc_norm.weight"))?)?);
            hc_ffn_down.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp_hyper_connection.input_mix_weight_down.weight"))?)?);
            hc_ffn_down_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp_hyper_connection.input_mix_weight_down.weight_scale"))?)?);
            hc_ffn_up.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp_hyper_connection.input_mix_weight_up.weight"))?)?);
            hc_ffn_up_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp_hyper_connection.input_mix_weight_up.weight_scale"))?)?);
            hc_ffn_inject.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp_hyper_connection.block_inject_weight.weight"))?)?);

            gate_w.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.gate.weight"))?)?);
            
            sh_gate.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert.gate_proj.weight"))?)?);
            sh_gate_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert.gate_proj.weight_scale"))?)?);
            sh_up.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert.up_proj.weight"))?)?);
            sh_up_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert.up_proj.weight_scale"))?)?);
            sh_down.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight"))?)?);
            sh_down_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight_scale"))?)?);
            
            sh_gate_scalar.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.mlp.shared_expert_gate.weight"))?)?);

            if (l + 1) % 4 == 0 {
                qsa_q.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.q_proj.weight"))?)?);
                qsa_k.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.k_proj.weight"))?)?);
                qsa_v.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.v_proj.weight"))?)?);
                qsa_o.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.o_proj.weight"))?)?);
                qsa_q_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.q_proj.weight_scale"))?)?);
                qsa_k_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.k_proj.weight_scale"))?)?);
                qsa_v_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.v_proj.weight_scale"))?)?);
                qsa_o_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.o_proj.weight_scale"))?)?);
                qsa_q_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.q_norm.weight"))?)?);
                qsa_k_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.k_norm.weight"))?)?);
                qsa_index_qk.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.indexer.index_qk_proj.weight"))?)?);
                qsa_index_qk_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.indexer.index_qk_proj.weight_scale"))?)?);
                qsa_index_q_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.indexer.q_layernorm.weight"))?)?);
                qsa_index_k_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.self_attn.indexer.k_layernorm.weight"))?)?);
            } else {
                gdn_qkv.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight"))?)?);
                gdn_z.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_z.weight"))?)?);
                gdn_out.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.out_proj.weight"))?)?);
                gdn_qkv_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight_scale"))?)?);
                gdn_z_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_z.weight_scale"))?)?);
                gdn_out_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.out_proj.weight_scale"))?)?);
                gdn_alpha.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_a.weight"))?)?);
                gdn_alpha_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_a.weight_scale"))?)?);
                gdn_beta.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_b.weight"))?)?);
                gdn_beta_s.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.in_proj_b.weight_scale"))?)?);
                gdn_a_log.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.A_log"))?)?);
                gdn_dt_bias.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.dt_bias"))?)?);
                gdn_conv.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.conv1d.weight"))?)?);
                gdn_norm.push(up_u8(stream, tr.bytes(&format!("model.language_model.layers.{l}.linear_attn.norm.weight"))?)?);
            }
        }

        let ple_key = up_u8(stream, tr.bytes("model.language_model.layers.1.ple.key_proj.weight")?)?;
        let ple_value = up_u8(stream, tr.bytes("model.language_model.layers.1.ple.value_proj.weight")?)?;
        let ple_norm_key = up_u8(stream, tr.bytes("model.language_model.layers.1.ple.norm_key.weight")?)?;
        let ple_norm_query = up_u8(stream, tr.bytes("model.language_model.layers.1.ple.norm_query.weight")?)?;
        let ple_norm_conv = up_u8(stream, tr.bytes("model.language_model.layers.1.ple.norm_conv.weight")?)?;
        let ple_conv = up_u8(stream, tr.bytes("model.language_model.layers.1.ple.conv1d.weight")?)?;
        let mb = tr.bytes("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")?;
        let ple_mult = decode_ple_u64s::<3>(mb, "layer_multipliers")?;
        let ob = tr.bytes("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")?;
        let ple_offsets = decode_ple_u64s::<16>(ob, "ngram_heads_offsets")?;
        let vb = tr.bytes("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")?;
        let ple_vocab = decode_ple_u64s::<16>(vb, "ngram_heads_vocab_sizes")?;
        let ple_global_scale_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2";
        let desc = reader
            .metadata
            .tensors
            .get(ple_global_scale_name)
            .with_context(|| format!("missing PLE global scale tensor {ple_global_scale_name}"))?;
        ensure!(desc.dtype == "F32", "{ple_global_scale_name} expected F32, got {}", desc.dtype);
        ensure!(desc.shape == [1], "{ple_global_scale_name} expected shape [1], got {:?}", desc.shape);
        let sb = tr.bytes(ple_global_scale_name)?;
        ensure!(sb.len() >= 4, "{ple_global_scale_name} is {} bytes, need 4", sb.len());
        let ple_global_scale = f32::from_le_bytes(sb[0..4].try_into()?);

        // Synchronize dense/embed/lm_head H2D copies and evict their non-PLE
        // page-cache pages before starting the 67.95 GB H02 expert-tier loop.
        stream.synchronize()?;
        drop_non_ple_trunk_pages(&reader);

        eprintln!(
            "[aksie loader] uploading pre-tiled NVFP4 expert tiers ({} layers x 3 projs x {} experts)...",
            num_layers, num_experts
        );

        const H02_PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

        /// H02 (load-path cut 2): kernel readahead for a set of ABSOLUTE spans,
        /// then one volatile byte per page so the faults land on THIS worker and
        /// not on the `memcpy_htod` that follows. `madvise(MADV_WILLNEED)` alone
        /// only *asks*; the caller would still pay every page fault inline.
        /// Returns the handle plus nothing: a warm-up must never be able to fail
        /// a load, so its page count is read with `unwrap_or(0)`.
        fn h02_warm_ahead(spans: Vec<(usize, usize)>) -> std::thread::JoinHandle<u64> {
            std::thread::spawn(move || {
                for &(start, end) in &spans {
                    // SAFETY: every span is `mapping_base + tensor_range(..)`
                    // inside this process' own read-only shared file mapping,
                    // which `reader` keeps alive for the whole load; MADV_WILLNEED
                    // requests readahead and writes nothing.
                    unsafe {
                        libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_WILLNEED)
                    };
                }
                const H02_PAGE: usize = 4096;
                let mut pages = 0u64;
                for &(start, end) in &spans {
                    let mut p = start & !(H02_PAGE - 1);
                    while p < end {
                        // SAFETY: `p` is page-aligned and stays inside the same
                        // read-only mapping; the read is volatile and discards.
                        unsafe { std::ptr::read_volatile(p as *const u8) };
                        pages += 1;
                        p += H02_PAGE;
                    }
                }
                pages
            })
        }

        // H02 (load-path cut 2): with the staging copies gone (cut 1, landed at
        // 0178da8 as `tile_k1_into` + `code_spans`), the only host traffic left on
        // the 67.95 GB tier path is the page-cache fault-in, and it is SERIALLY
        // interleaved with the H2D: every 512-tensor tier blocks in the kernel
        // while its pages arrive. `AksieReader::open` sets MADV_SEQUENTIAL over
        // the whole mapping (crates/core/src/container.rs:81) and that hint is
        // only right for a forward walk -- this loop consumes 3 spans per 4
        // tensors (the untiled `.weight`/`.weight_scale` mirrors and `scale_2`
        // between them are skipped, 1.4162 GB of dead in-file bytes) and the
        // 4.69 GB of dense/embed/lm_head uploads ahead of it already moved the
        // read pointer, so the fixed readahead window misses. Measured rates for
        // this box (container.rs:75-80): 22.69 GB/s sequential vs 4.64 GB/s plain
        // mmap scan => 3.0 s or 14.6 s for the same 67.95 GB. Warm the NEXT tier
        // on a worker thread while THIS tier's DMA is in flight, so I/O and H2D
        // overlap instead of serialising. Bytes touched are never used as data
        // here -- `tr.bytes` still reads the same slices in the same order, so
        // census, R6 policy accounting and `note_device_upload` totals do not
        // move. Opt out with AKS_TIER_PREFAULT=0.
        let h02_warm_enabled = std::env::var("AKS_TIER_PREFAULT")
            .map(|v| v != "0" && v != "false" && !v.is_empty())
            .unwrap_or(true);
        let h02_map_base = reader.mapping_base() as usize;

        let mut tier_codes = Vec::with_capacity(num_layers * 3);
        let mut tier_scales = Vec::with_capacity(num_layers * 3);
        let mut tier_wscale: Vec<CudaSlice<f32>> = Vec::with_capacity(num_layers * 3);
        let mut total_expert_bytes = 0u64;
        let mut h02_warmed_bytes = 0u64;
        let mut h02_warmed_pages = 0u64;
        let h02_t0 = std::time::Instant::now();

        for l in 0..num_layers {
            for (pi, &proj) in H02_PROJS.iter().enumerate() {
                // Look one tier ahead (the same flat order the uploads run in)
                // and hand its spans to the warmer before this tier is touched.
                let h02_flat = l * 3 + pi;
                let mut h02_next_spans: Vec<(usize, usize)> = Vec::new();
                let mut h02_next_bytes = 0u64;
                if h02_warm_enabled && h02_flat + 1 < num_layers * 3 {
                    let nl = (h02_flat + 1) / 3;
                    let np = H02_PROJS[(h02_flat + 1) % 3];
                    h02_next_spans.reserve(num_experts * 2);
                    for e in 0..num_experts {
                        for suffix in ["weight_tiled", "scale_tiled"] {
                            let name = format!(
                                "model.language_model.layers.{nl}.mlp.experts.{e}.{np}.{suffix}"
                            );
                            // A missing name warms nothing and costs nothing: the
                            // real read below still reports it through `tr.bytes`.
                            if let Ok(range) = reader.tensor_range(&name)
                                && let (Some(s), Some(t)) = (
                                    h02_map_base.checked_add(range.start),
                                    h02_map_base.checked_add(range.end),
                                )
                                && t > s
                            {
                                h02_next_bytes += (t - s) as u64;
                                h02_next_spans.push((s, t));
                            }
                        }
                    }
                }
                let h02_warmer = h02_warm_ahead(h02_next_spans);
                // H02 single-copy: the 512 pre-tiled expert tensors of one tier
                // are NOT contiguous in the container (every one is followed by
                // its untiled mirror + global-scale bytes), so they cannot be
                // uploaded as one span. That does NOT justify staging them into
                // a host Vec first: `Vec::new()` + 512 `extend_from_slice` calls
                // wrote each byte into fresh, never-touched anonymous pages two to
                // three times (this box: warm memcpy 26.6 GB/s of payload, but a
                // fresh page costs 7.0 GB/s to first-touch) before the DMA read it
                // once more. Keep only the slice handles — `Tracked::bytes` hands
                // back `&'a [u8]` straight into the mmap — and scatter them
                // directly into the tier buffer's device sub-ranges. One pass over
                // host memory, per-tensor census and R6 policy accounting exactly
                // as before, and `note_device_upload` totals are unchanged so the
                // census-vs-memcpy reconciliation still holds.
                let mut code_spans = Vec::with_capacity(num_experts);
                let mut scale_spans = Vec::with_capacity(num_experts);
                for e in 0..num_experts {
                    let base = format!("model.language_model.layers.{l}.mlp.experts.{e}.{proj}");
                    code_spans.push(tr.bytes(&format!("{base}.weight_tiled"))?);
                    scale_spans.push(tr.bytes(&format!("{base}.scale_tiled"))?);
                }
                let codes_total: usize = code_spans.iter().map(|s| s.len()).sum();
                let scales_total: usize = scale_spans.iter().map(|s| s.len()).sum();

                let ws = tr.expert_global_scales(
                    &format!("model.language_model.layers.{l}.mlp"),
                    proj,
                    num_experts,
                )?;

                total_expert_bytes += (codes_total + scales_total) as u64;

                let mut d_c = stream.alloc_zeros::<u8>(codes_total)?;
                let mut at = 0usize;
                for span in &code_spans {
                    stream.memcpy_htod(*span, &mut d_c.slice_mut(at..at + span.len()))?;
                    at += span.len();
                }
                note_device_upload(codes_total);
                let mut d_s = stream.alloc_zeros::<u8>(scales_total)?;
                let mut at = 0usize;
                for span in &scale_spans {
                    stream.memcpy_htod(*span, &mut d_s.slice_mut(at..at + span.len()))?;
                    at += span.len();
                }
                note_device_upload(scales_total);
                let mut d_ws = stream.alloc_zeros::<f32>(ws.len())?;
                stream.memcpy_htod(&ws, &mut d_ws)?;
                note_device_upload(ws.len() * 4);

                tier_codes.push(d_c);
                tier_scales.push(d_s);
                tier_wscale.push(d_ws);

                // Ensure this tier's H2D `memcpy_htod` DMA has finished reading
                // the mmap pages before releasing them from Linux page cache;
                // this overlaps with `h02_warmer` prefaulting the next tier.
                stream.synchronize()?;

                // Reap the warmer LAST, after this tier's DMA, so its faults
                // overlapped the upload instead of adding to it. A panicking
                // worker costs zero pages and must never fail the load: the
                // bytes it was warming are re-faulted normally by the next
                // tier's `memcpy_htod`, which is exactly the pre-patch behaviour.
                if h02_warm_enabled {
                    h02_warmed_pages += h02_warmer.join().unwrap_or(0);
                    h02_warmed_bytes += h02_next_bytes;
                } else {
                    // Opted out: the worker was handed no spans, so joining is a
                    // no-op that must still not leak the handle.
                    let _ = h02_warmer.join();
                }
                h02_drop_tier_pages(&reader, l, proj, num_experts);
            }
        }

        // H02: the priced load-path line. `35.48 s for 72.31 GB` was always a
        // whole-boot number that hid which stage paid it; this one isolates the
        // expert-tier stage (67.9477 GB of the 72.6349 GB upload set the
        // manifest actually describes) so the 2.04 GB/s claim can be attributed
        // or refuted per stage instead of per boot.
        let h02_secs = h02_t0.elapsed().as_secs_f64();
        eprintln!(
            "[aksie loader] H02 tier stage: {:.2} s for {:.4} GB = {:.3} GB/s \
             (readahead one tier ahead: {:.4} GB / {} pages, {})",
            h02_secs,
            total_expert_bytes as f64 / 1e9,
            if h02_secs > 0.0 { total_expert_bytes as f64 / 1e9 / h02_secs } else { 0.0 },
            h02_warmed_bytes as f64 / 1e9,
            h02_warmed_pages,
            if h02_warm_enabled { "AKS_TIER_PREFAULT on" } else { "AKS_TIER_PREFAULT off" }
        );

        // Everything above was copied into VRAM. Release non-PLE page cache so the
        // 28.8 GB HMM PLE shards stay resident in host RAM.
        let dropped = drop_all_non_ple_pages(&reader);
        eprintln!("[aksie loader] released {:.1} GB of page cache for the PLE shards", dropped as f64 / 1e9);

        let ple_pin: Option<Arc<PlePinnedTable>> = match ple_pin_mode {
            PlePinMode::Off => None,
            mode => match pin_ple_table(&reader, mode, ple_pin_explicit) {
                Ok(table) => {
                    eprintln!(
                        "[aksie loader] PLE pin under Hmm ({}): {:.2} GB page-locked — zero-copy/eviction protection, 0 B VRAM.",
                        if ple_pin_explicit { "explicit" } else { "default" },
                        table.pinned_bytes() as f64 / 1e9,
                    );
                    Some(Arc::new(table))
                }
                Err(err) if !ple_pin_explicit => {
                    eprintln!(
                        "[aksie loader] WARN: default PLE pin (mode={}) failed ({err:#}); falling back to warm-sweep HMM",
                        mode.label(),
                    );
                    None
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "explicit AKS_PLE_PIN={} failed under PleResidency::Hmm \
                             (set AKS_PLE_PIN=0 for warm-sweep-only HMM)",
                            mode.label(),
                        )
                    });
                }
            },
        };

        // K15: assemble the residency record from the pin's OWN numbers. The
        // `mincore` probe runs over the whole merged table span, so a hot-set
        // pin shows up honestly as resident-but-mostly-not-locked instead of
        // being reported as the full pin the gate asks for.
        let mut ple_ranges: Vec<(u64, u64)> = Vec::new();
        for (name, desc) in reader.metadata.tensors.iter() {
            if name.contains("ple_embedding") {
                ple_ranges.push((desc.offset, desc.size));
            }
        }
        let ple_table_bytes: u64 = ple_ranges.iter().map(|&(_, size)| size).sum();
        let ple_spans = ple_pin_spans(&ple_ranges, reader.mapping_len() as u64);
        let resident_initial = if let Some(ref pin) = ple_pin
            && pin.pinned_bytes() >= ple_table_bytes
        {
            Some(pin.pinned_bytes())
        } else {
            ple_resident_bytes(&reader, &ple_spans)
        };
        // L5-A4 + Stage-3: best-effort Transparent Huge Page (2 MiB / large-folio)
        // advisory hint on the host-resident PLE table spans (`AKS_PLE_THP`, default on)
        // when unpinned (private pinned mappings use `cuMemHostRegister_v2` + page eviction on `reader`).
        if ple_pin.is_none() && !ple_spans.is_empty() && ple_thp_enabled() {
            let (thp_spans, thp_bytes) = advise_ple_thp_spans(reader.mapping_base(), &ple_spans);
            if thp_spans > 0 {
                eprintln!(
                    "[aksie loader] PLE THP hint: MADV_HUGEPAGE accepted on {thp_spans}/{} span(s) ({:.2} GB, advisory only, 0 B VRAM)",
                    ple_spans.len(),
                    thp_bytes as f64 / 1e9,
                );
            }
        }
        let mut ple_record = PleResidencyRecord {
            pin_mode: ple_pin_mode.label(),
            pin_explicit: ple_pin_explicit,
            memlock: ple_pin.as_ref().map_or(
                if ple_pin_mode == PlePinMode::Off { "not_attempted" } else { "unpinned" },
                |table| table.memlock,
            ),
            pinned_bytes: ple_pin.as_ref().map(|t| t.pinned_bytes()).unwrap_or(0),
            ledger_bytes: ple_pin.as_ref().and_then(|t| t.ledger_bytes),
            table_bytes: ple_table_bytes,
            resident_bytes: resident_initial,
            warm_mode: if ple_pin.is_some() { "pin" } else { "none" },
            warm_ms: ple_pin.as_ref().map(|t| t.pin_ms),
            // On the pinned boot the pin IS the warm path, and the pages it
            // actually touched are its read count: `prefaulted_pages` only ever
            // counts pages the fault-in survived, so a truncated prefault shows
            // up as a warm shortfall rather than as an unmeasured field.
            warm_read_bytes: ple_pin.as_ref().map(|t| t.prefaulted_pages * PLE_PIN_PAGE),
        };
        let mut ple_record_emitted = false;
        let mut ple_random_advised = false;

        // The PLE table is 28.8 GB of random single-row reads spread over 128
        // shards. Synchronous 2-pass mmap prefault (`PleWarmMode::Sync`, default)
        // brings the table into RAM before load() returns so the first prefill/decode
        // steps at AGENTS=5 never stall on NVMe faults; an explicit pin already
        // prefaults the same pages synchronously.
        if ple_pin.is_none() {
            let table_bytes = ple_table_bytes;
            let spans = ple_spans.clone();
            let resident_before = resident_initial;
            eprintln!(
                "[aksie loader] PLE warm mode={} across {} span(s): {} of {} resident at launch => {}",
                ple_warm_mode.label(),
                spans.len(),
                resident_before.map(fmt_gb).unwrap_or_else(|| "unmeasured".to_string()),
                fmt_gb(table_bytes),
                ple_warm_verdict(resident_before, table_bytes),
            );
            match ple_warm_mode {
                PleWarmMode::Off => {
                    eprintln!(
                        "[aksie loader] PLE warm SKIPPED (AKS_PLE_WARM=off): cold-boot baseline, the \
                         first tokens pay the page faults"
                    );
                    ple_record.warm_mode = PleWarmMode::Off.label();
                    ple_record.resident_bytes = resident_before;
                    ple_record.emit();
                    ple_record_emitted = true;
                }
                PleWarmMode::Sync => {
                    let (outcome, resident_after) = ple_warm_sweep(&reader, &spans, table_bytes);
                    ple_random_advised = true;
                    ple_warm_report(ple_warm_mode, &outcome, resident_before, resident_after);
                    ple_record.warm_mode = ple_warm_mode.label();
                    ple_record.warm_ms = Some(outcome.secs * 1000.0);
                    ple_record.warm_read_bytes = Some(outcome.read_bytes);
                    ple_record.resident_bytes = resident_after;
                    ple_record.emit();
                    ple_record_emitted = true;
                }
            }
        }

        // K15: exactly one residency record per boot. The warmer arms above print
        // their own; the pinned boot (whose warm path WAS the pin) and a residency
        // that permits no warmer at all are printed here.
        if !ple_record_emitted {
            ple_record.emit();
        }

        let mut census = tr.into_census();
        census
            .reconcile(&reader.metadata, device_upload_bytes())
            .context("loader byte census does not reconcile against the container inventory")?;
        census.print();
        if let Ok(p) = std::env::var("AKS_CENSUS_JSON")
            && !p.trim().is_empty()
        {
            census.write_json(&PathBuf::from(p))?;
        }

        const PLE_PROJECTION_BYTES_EXPECTED: u64 =
            52_428_800 + 13_107_200 + 3 * 40_960 + 81_920;
        let tables = HmmPleTables::from_reader(
            Arc::clone(&reader),
            ple_pin.clone(),
            stream,
            &ple_offsets,
            &ple_vocab,
        )
            .with_context(|| {
                "GUARD tag=AKS_FUSED_PLE_HMM site=AksieContainerModel::load \
                 verdict=REFUSE arm=STAGE_S_PLE_GATHER: failed to build 128 host-mapped PLE \
                 shard addresses for dt[75]/dt[76]"
            })?;
        {
            let weight = tables.weight_ptrs();
            let scale = tables.scale_ptrs();
            let first_null = weight.iter().chain(scale.iter()).position(|a| *a == 0);
            ensure!(
                weight.len() == PLE_SHARD_COUNT
                    && scale.len() == PLE_SHARD_COUNT
                    && first_null.is_none(),
                "GUARD tag=AKS_PLE_HMM_TABLE_INCOMPLETE site=AksieContainerModel::load verdict=REFUSE \
                 arm=STAGE_S_PLE_GATHER: expected {PLE_SHARD_COUNT} non-null weight and scale \
                 addresses, got {} weight / {} scale, first null {:?}",
                weight.len(),
                scale.len(),
                first_null
            );
            if ple_pin.is_none() && !ple_random_advised && !ple_spans.is_empty() {
                let (hint_spans, hint_bytes) =
                    advise_ple_random_spans(reader.mapping_base(), &ple_spans);
                eprintln!(
                    "[aksie loader] PLE gather access pattern: MADV_RANDOM over {hint_spans} span(s) ({:.2} GB) of the container mapping",
                    hint_bytes as f64 / 1e9,
                );
            }
        }
        let ple_hmm = Some(tables);
        {
            let table_dev = census.family_bytes(Family::PleTable);
            let proj_dev = census.family_bytes(Family::PleProj);
            let table_host: u64 = reader
                .metadata
                .tensors
                .iter()
                .filter(|(n, _)| Family::classify(n) == Family::PleTable)
                .map(|(_, d)| d.size)
                .sum();
            ensure!(
                table_dev == 0,
                "L7: PleResidency::Hmm must keep the PLE table in host RAM, but census charges {table_dev} B to VRAM"
            );
            ensure!(
                proj_dev == PLE_PROJECTION_BYTES_EXPECTED,
                "L7: PLE projections must be VRAM-resident: census charges {proj_dev} B, expected {PLE_PROJECTION_BYTES_EXPECTED} B"
            );
            eprintln!(
                "[aksie loader] PLE L7 audit: residency=Hmm table {:.2} GB host ({:.2} GB page-locked, AKS_PLE_PIN mode={}) / 0 B device; 128 weight + 128 scale host-mapped addresses in cm.ple_hmm; projections {proj_dev} B VRAM",
                table_host as f64 / 1e9,
                ple_pin.as_ref().map(|p| p.pinned_bytes()).unwrap_or(0) as f64 / 1e9,
                ple_pin_mode.label(),
            );
        }

        let load_s = t0.elapsed().as_secs_f64();
        let uploaded_gb = census.total_uploaded_bytes() as f64 / 1e9;
        eprintln!(
            "[aksie loader] container loaded in {:.2}s ({:.2} GB at {:.2} GB/s direct VRAM DMA)",
            load_s,
            uploaded_gb,
            uploaded_gb / load_s
        );
        eprintln!(
            "[aksie loader] of which expert tiers {:.2} GB; census total {:.2} GB uploaded + {:.2} GB host + {:.2} GB untouched = {:.2} GB inventory",
            total_expert_bytes as f64 / 1e9,
            uploaded_gb,
            census.host_total as f64 / 1e9,
            census.untouched_total as f64 / 1e9,
            census.metadata_total as f64 / 1e9
        );

        let trunk_nvfp4 = false;
        let pass_census = PassByteCensus::from_metadata(&reader.metadata);
        let ple_resident_bytes_final = ple_record.resident_bytes;
        Ok(Self {
            reader,
            trunk_nvfp4,
            census,
            pass_census,
            embed_tokens,
            lm_head,
            lm_head_s,
            head_fp8,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            hc_head_down_s,
            hc_head_up_s,
            gate_w,
            sh_gate,
            sh_up,
            sh_down,
            sh_gate_s,
            sh_up_s,
            sh_down_s,
            sh_gate_scalar,
            gdn_qkv,
            gdn_z,
            gdn_out,
            gdn_qkv_s,
            gdn_z_s,
            gdn_out_s,
            gdn_alpha,
            gdn_alpha_s,
            gdn_beta,
            gdn_beta_s,
            gdn_a_log,
            gdn_dt_bias,
            gdn_conv,
            gdn_norm,
            qsa_q,
            qsa_k,
            qsa_v,
            qsa_o,
            qsa_q_s,
            qsa_k_s,
            qsa_v_s,
            qsa_o_s,
            qsa_q_norm,
            qsa_k_norm,
            qsa_index_qk,
            qsa_index_qk_s,
            qsa_index_q_norm,
            qsa_index_k_norm,
            hc_attn_norm,
            hc_attn_down,
            hc_attn_up,
            hc_attn_inject,
            hc_ffn_norm,
            hc_ffn_down,
            hc_ffn_up,
            hc_attn_down_s,
            hc_attn_up_s,
            hc_ffn_down_s,
            hc_ffn_up_s,
            hc_fp8,
            hc_ffn_inject,
            ple_residency,
            ple_pin,
            ple_hmm,
            ple_resident_bytes: ple_resident_bytes_final,
            ple_key,
            ple_value,
            ple_norm_key,
            ple_norm_query,
            ple_norm_conv,
            ple_conv,
            ple_mult,
            ple_offsets,
            ple_vocab,
            ple_global_scale,
            tier_codes,
            tier_scales,
            tier_wscale,
        })
    }
}

/// Default eviction-safe host-RAM headroom threshold (`8 GiB`) below which per-chunk
/// `advise_ple_willneed_rows` activates. When `eviction_safe_available_bytes >= 8 GiB`,
/// the 28.8 GB host PLE table is not under kernel page-cache eviction pressure, so the
/// gather path issues zero `madvise` syscalls.
pub const PLE_PRESSURE_WILLNEED_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Pure env parser for `AKS_PLE_THP`: defaults to enabled (`true`) unless explicitly
/// disabled with `0`, `off`, `false`, or `no`.
pub fn ple_thp_select(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether boot-time advisory `MADV_HUGEPAGE` on the host PLE spans is enabled (`AKS_PLE_THP`).
pub fn ple_thp_enabled() -> bool {
    ple_thp_select(std::env::var("AKS_PLE_THP").ok().as_deref())
}

/// Issue best-effort advisory `libc::madvise(..., MADV_HUGEPAGE)` on every page-aligned
/// PLE span inside `mapping_base`. Failures (e.g., filesystems without file-backed THP)
/// are silently ignored; returns `(accepted_spans, accepted_bytes)`.
fn advise_ple_thp_spans(mapping_base: *const u8, spans: &[(u64, u64)]) -> (usize, u64) {
    let base = mapping_base as usize;
    let mut accepted_spans = 0usize;
    let mut accepted_bytes = 0u64;
    for &(start, end) in spans {
        if end > start {
            let addr = (base + start as usize) as *mut libc::c_void;
            // SAFETY: `ple_pin_spans` page-aligns and clamps every span within `reader`'s
            // live read-only mmap; `MADV_HUGEPAGE` only updates VMA metadata and is advisory.
            let rc = unsafe { libc::madvise(addr, (end - start) as usize, libc::MADV_HUGEPAGE) };
            if rc == 0 {
                accepted_spans += 1;
                accepted_bytes += end - start;
            }
        }
    }
    (accepted_spans, accepted_bytes)
}

/// Residency guard for per-chunk `MADV_WILLNEED`: only issue syscalls when eviction-safe
/// host headroom falls below `pressure_threshold_bytes`.
#[inline]
pub const fn should_issue_ple_willneed(
    eviction_safe_bytes: u64,
    pressure_threshold_bytes: u64,
) -> bool {
    eviction_safe_bytes < pressure_threshold_bytes
}

/// Compute sorted, deduplicated 4 KiB page addresses covering all valid PLE weight (`80 B/row`)
/// and scale (`10 B/row`) rows referenced by `row_ids`. Handles rows that straddle a 4 KiB
/// page boundary and skips out-of-range shards or null base pointers.
pub fn collect_ple_row_pages(
    weight_ptrs: &[u64],
    scale_ptrs: &[u64],
    row_ids: &[u64],
) -> Vec<u64> {
    const WEIGHT_ROW_BYTES: u64 = 80;
    const SCALE_ROW_BYTES: u64 = 10;
    let page_mask = !(PLE_PIN_PAGE - 1);
    let mut pages = Vec::with_capacity(row_ids.len().saturating_mul(2));
    for &row in row_ids {
        let shard = (row as usize) / PLE_ROWS_PER_SHARD;
        let local = ((row as usize) % PLE_ROWS_PER_SHARD) as u64;
        if let Some(&w_base) = weight_ptrs.get(shard)
            && w_base != 0
            && let Some(w_start) = local
                .checked_mul(WEIGHT_ROW_BYTES)
                .and_then(|off| w_base.checked_add(off))
        {
            let p0 = w_start & page_mask;
            let p1 = w_start.saturating_add(WEIGHT_ROW_BYTES - 1) & page_mask;
            pages.push(p0);
            if p1 != p0 {
                pages.push(p1);
            }
        }
        if let Some(&s_base) = scale_ptrs.get(shard)
            && s_base != 0
            && let Some(s_start) = local
                .checked_mul(SCALE_ROW_BYTES)
                .and_then(|off| s_base.checked_add(off))
        {
            let p0 = s_start & page_mask;
            let p1 = s_start.saturating_add(SCALE_ROW_BYTES - 1) & page_mask;
            pages.push(p0);
            if p1 != p0 {
                pages.push(p1);
            }
        }
    }
    pages.sort_unstable();
    pages.dedup();
    pages
}

/// Residency-guarded advisory `MADV_WILLNEED` for a batch of upcoming PLE row IDs (`L5-A4`).
///
/// - When `eviction_safe_bytes >= pressure_threshold_bytes`, issues **0 syscalls** and returns `0`.
/// - Under host-RAM pressure (`eviction_safe_bytes < pressure_threshold_bytes`), deduplicates
///   and coalesces adjacent 4 KiB pages touched by `row_ids` and issues advisory `MADV_WILLNEED`.
///
/// # Safety
/// Every non-zero address in `weight_ptrs` and `scale_ptrs` must point to the base of a live,
/// mapped PLE shard (`PLE_ROWS_PER_SHARD * 80` bytes for weights, `PLE_ROWS_PER_SHARD * 10`
/// bytes for scales) belonging to this process.
pub unsafe fn advise_ple_willneed_rows(
    weight_ptrs: &[u64],
    scale_ptrs: &[u64],
    row_ids: &[u64],
    eviction_safe_bytes: u64,
    pressure_threshold_bytes: u64,
) -> usize {
    if !should_issue_ple_willneed(eviction_safe_bytes, pressure_threshold_bytes)
        || row_ids.is_empty()
    {
        0
    } else {
        let pages = collect_ple_row_pages(weight_ptrs, scale_ptrs, row_ids);
        let mut advised_pages = 0usize;
        let mut idx = 0usize;
        while idx < pages.len() {
            let run_start = pages[idx];
            let mut run_end = run_start.saturating_add(PLE_PIN_PAGE);
            let mut run_pages = 1usize;
            idx += 1;
            while idx < pages.len() && pages[idx] == run_end {
                run_end = run_end.saturating_add(PLE_PIN_PAGE);
                run_pages += 1;
                idx += 1;
            }
            let rc = unsafe {
                libc::madvise(
                    run_start as *mut libc::c_void,
                    (run_end - run_start) as usize,
                    libc::MADV_WILLNEED,
                )
            };
            if rc == 0 {
                advised_pages += run_pages;
            }
        }
        advised_pages
    }
}
