//! Wide-`W` (`2048`) prefill double-buffered host staging (`PrefillPingPongStaging`),
//! persistent NUMA-pinned Host-RAM PLE gather pool (`PleGatherPool`), and chunk
//! tiling helpers for `native_engine.rs`.
//!
//! Single-path Wave-9 prefill uses `PREFILL_CHUNK_WIDE_MAX = 2048`, double-buffered
//! `[2]` ping-pong pinned host staging (`pos_bank`, `tok_bank`, packed-row NVFP4+UE8M0
//! `ple_raw_stage`), and bounded per-slot H2D / compute-done CUDA event fences with
//! abort-safe recovery (`acquire_slot_and_wait`, `drain_all`, `reset_after_abort`).

use anyhow::{Context, Result};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtrMut, PinnedHostSlice,
    sys::CUevent_flags,
};
use std::sync::Arc;

/// Wide-`W` Blackwell Tensor Core prefill chunk width (`PRE_W_MAX = 2048`).
pub const PREFILL_CHUNK_WIDE_MAX: usize = 2048;

/// Packed-row Host-RAM PLE staging geometry (`WIDE_W_ABI_CONTRACT.md` §1.2, §6):
/// row-major split-plane per token (`16` n-gram heads x `80 B` NVFP4 codes = `1,280 B`
/// followed by `16` heads x `10 B` UE8M0 scales = `160 B` -> `1,440 B/tok`, 16B-aligned
/// per head with 0 pad bytes; `0 B` VRAM PLE table).
pub const PLE_RAW_HEADS: usize = 16;
pub const PLE_RAW_CODES_BYTES_PER_HEAD: usize = 80;
pub const PLE_RAW_SCALES_BYTES_PER_HEAD: usize = 10;
pub const PLE_RAW_CODES_PER_TOKEN: usize = PLE_RAW_HEADS * PLE_RAW_CODES_BYTES_PER_HEAD; // 1280
pub const PLE_RAW_SCALES_PER_TOKEN: usize = PLE_RAW_HEADS * PLE_RAW_SCALES_BYTES_PER_HEAD; // 160
pub const PLE_RAW_BYTES_PER_TOKEN: usize = PLE_RAW_CODES_PER_TOKEN + PLE_RAW_SCALES_PER_TOKEN; // 1440
pub const PLE_RAW_STAGE_BYTES_PER_BANK: usize = PREFILL_CHUNK_WIDE_MAX * PLE_RAW_BYTES_PER_TOKEN; // 2_949_120
pub const PLE_RAW_STAGE_BYTES_DOUBLE: usize = PING_PONG_SLOTS * PLE_RAW_STAGE_BYTES_PER_BANK; // 5_898_240

/// Number of ping-pong host staging banks (`pos_bank_stage`, `tok_bank_stage`, `ple_raw_stage`).
pub const PING_PONG_SLOTS: usize = 2;

/// Trunk layer count (`Qwen3.8-Flash-Next`: `36` GDN + `12` QSA).
pub const LAYERS: usize = 48;
/// Hidden dimension (`Qwen3.8-Flash-Next`).
pub const HIDDEN: usize = 2560;

/// Fused-prefill launches a prompt of `n_prompt` tokens costs at `min(chunk_tokens, rows_per_launch)`.
pub fn prefill_launches_for(n_prompt: usize, chunk_tokens: usize, rows_per_launch: usize) -> usize {
    n_prompt.div_ceil(chunk_tokens.min(rows_per_launch))
}

/// Full trunk layer walks a prompt costs (`prefill_launches_for * LAYERS`).
pub fn prefill_layer_walks_for(
    n_prompt: usize,
    chunk_tokens: usize,
    rows_per_launch: usize,
) -> usize {
    prefill_launches_for(n_prompt, chunk_tokens, rows_per_launch) * LAYERS
}

const _: () = assert!(
    PREFILL_CHUNK_WIDE_MAX == 2048
        && PLE_RAW_CODES_PER_TOKEN == 1280
        && PLE_RAW_SCALES_PER_TOKEN == 160
        && PLE_RAW_BYTES_PER_TOKEN == 1440
        && PLE_RAW_BYTES_PER_TOKEN.is_multiple_of(16)
        && PLE_RAW_CODES_BYTES_PER_HEAD.is_multiple_of(16)
        && PLE_RAW_STAGE_BYTES_PER_BANK == 2_949_120
        && PLE_RAW_STAGE_BYTES_DOUBLE == 5_898_240,
    "Wide-W 2048 packed PLE staging geometry invariants"
);

// ---- Double-Buffered Pinned Staging Scheduler -----------------------------

/// Where the per-slot completion event (`CUevent`) is recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FencePoint {
    /// H2D uploads run async on the copy stream ahead of the ONE fused prefill
    /// launch; the event is recorded immediately after the H2D copies.
    AfterH2d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Idle,
    HostStaged { chunk_id: u64, len: usize },
    GpuPending { chunk_id: u64, len: usize },
}

/// Commands emitted by [`PingPongScheduler`] to drive zero-`stream.synchronize()`
/// double-buffered prefill staging (`[2]` ping-pong for `pos_bank_stage`,
/// `tok_bank_stage`, and `ple_stage`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDispatchPlan {
    pub chunk_id: u64,
    pub slot: usize,
    pub len: usize,
    /// If `Some(id)`, the caller must wait ONLY on `h2d_events[slot]` (via
    /// `cuEventSynchronize`) before writing host staging for `slot`.
    /// Never calls `stream.synchronize()`.
    pub wait_slot_event: Option<u64>,
    pub fence_point: FencePoint,
}

/// Stateful `[2]` ping-pong scheduler across chunks (and across consecutive
/// `prefill_chunk` invocations within a request!).
#[derive(Debug)]
pub struct PingPongScheduler {
    max_chunk: usize,
    fence_point: FencePoint,
    next_chunk_id: u64,
    slots: [SlotState; PING_PONG_SLOTS],
}

impl PingPongScheduler {
    pub fn new(max_chunk: usize, fence_point: FencePoint) -> Self {
        assert!(max_chunk > 0 && max_chunk <= PREFILL_CHUNK_WIDE_MAX);
        Self {
            max_chunk,
            fence_point,
            next_chunk_id: 0,
            slots: [SlotState::Idle; PING_PONG_SLOTS],
        }
    }

    pub fn fence_point(&self) -> FencePoint {
        self.fence_point
    }

    pub fn max_chunk(&self) -> usize {
        self.max_chunk
    }

    pub fn slot_state(&self, slot: usize) -> SlotState {
        self.slots[slot]
    }

    pub fn next_slot(&self) -> usize {
        (self.next_chunk_id as usize) & 1
    }

    /// Snapshot any slots currently in [`SlotState::GpuPending`] without clearing them.
    pub fn gpu_pending_slots(&self) -> [Option<u64>; PING_PONG_SLOTS] {
        let mut out = [None; PING_PONG_SLOTS];
        for (slot, st) in self.slots.iter().enumerate() {
            if let SlotState::GpuPending { chunk_id, .. } = *st {
                out[slot] = Some(chunk_id);
            }
        }
        out
    }

    /// Transition a single slot back to [`SlotState::Idle`] ONLY after its fence has retired.
    pub fn mark_slot_idle(&mut self, slot: usize) {
        if slot < PING_PONG_SLOTS {
            self.slots[slot] = SlotState::Idle;
        }
    }

    /// Recover a slot left in [`SlotState::HostStaged`] by an aborted prefill before submission.
    /// Returns `Some((chunk_id, len))` if the slot was abandoned in `HostStaged` and reset to `Idle`.
    pub fn release_abandoned_staged(&mut self, slot: usize) -> Option<(u64, usize)> {
        if slot >= PING_PONG_SLOTS {
            return None;
        }
        match self.slots[slot] {
            SlotState::HostStaged { chunk_id, len } => {
                self.slots[slot] = SlotState::Idle;
                Some((chunk_id, len))
            }
            _ => None,
        }
    }

    /// Acquire the next ping-pong slot (`chunk_id & 1`) for a chunk of `len` tokens.
    /// Guarantees that if that slot still has an unawaited GPU read in flight
    /// from chunk `chunk_id - 2`, the caller waits ONLY on that slot's CUDA
    /// event before mutating `pos_bank_stage[slot]`, `tok_bank_stage[slot]`,
    /// or `ple_raw_stage[slot]`.
    pub fn acquire_slot(&mut self, len: usize) -> Result<ChunkDispatchPlan, String> {
        if len == 0 || len > self.max_chunk {
            return Err(format!("chunk len {len} outside [1, {}]", self.max_chunk));
        }
        let chunk_id = self.next_chunk_id;
        let slot = (chunk_id as usize) & 1;
        let wait_slot_event = match self.slots[slot] {
            SlotState::Idle => None,
            SlotState::GpuPending { chunk_id: prev_id, .. } => Some(prev_id),
            SlotState::HostStaged { chunk_id: prev_id, .. } => {
                return Err(format!(
                    "slot {slot} still HostStaged for chunk {prev_id} before submit"
                ));
            }
        };
        self.slots[slot] = SlotState::HostStaged { chunk_id, len };
        self.next_chunk_id += 1;
        Ok(ChunkDispatchPlan {
            chunk_id,
            slot,
            len,
            wait_slot_event,
            fence_point: self.fence_point,
        })
    }

    /// Record that the host finished writing `slot`, queued async H2D copies,
    /// and recorded `events[slot]` at `self.fence_point`.
    pub fn mark_submitted(&mut self, slot: usize) -> Result<(), String> {
        match self.slots[slot] {
            SlotState::HostStaged { chunk_id, len } => {
                self.slots[slot] = SlotState::GpuPending { chunk_id, len };
                Ok(())
            }
            other => Err(format!("cannot mark_submitted slot {slot} in state {other:?}")),
        }
    }

    /// Mark both slots idle after a request-level final drain (e.g. end of prefill).
    pub fn finish_prefill_drain(&mut self) -> Vec<(usize, u64)> {
        let mut pending = Vec::new();
        for (slot, st) in self.slots.iter_mut().enumerate() {
            if let SlotState::GpuPending { chunk_id, .. } = *st {
                pending.push((slot, chunk_id));
            }
            *st = SlotState::Idle;
        }
        pending
    }
}

/// CPU-side staging slice sizes for one `[2]` ping-pong staging set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingBankGeometry {
    pub pos_bank_i32s: usize,
    pub tok_bank_i32s: usize,
    pub ple_f32s: usize,
}

impl StagingBankGeometry {
    pub const fn for_max_chunk(max_chunk: usize) -> Self {
        Self {
            pos_bank_i32s: max_chunk * 2,
            tok_bank_i32s: max_chunk,
            ple_f32s: max_chunk * HIDDEN,
        }
    }

    pub const fn total_bytes_double_buffered(&self) -> usize {
        PING_PONG_SLOTS * (self.pos_bank_i32s * 4 + self.tok_bank_i32s * 4 + self.ple_f32s * 4)
    }

    /// Double-buffered pinned host bytes for Wide-`W` (`W <= 2048`) packed-row NVFP4+UE8M0 PLE
    /// staging (`pos[2*W] + tok[W] + ple_raw[W * 1440 B]`): `5,947,392 B` (`5.672 MiB` < `8 MiB` `ulimit -l`).
    pub const fn wide_packed_ple_bytes_double_buffered(max_chunk: usize) -> usize {
        PING_PONG_SLOTS * (max_chunk * 2 * 4 + max_chunk * 4 + max_chunk * PLE_RAW_BYTES_PER_TOKEN)
    }
}

/// One pinned host staging bank for `[2]` ping-pong prefill uploads (`w <= 2048` Wide-`W`
/// with packed-row `ple_raw_stage` `[2048 * 1440 B]`, `0 B` legacy FP32 `ple_stage`).
pub struct PrefillPingPongBank {
    pub pos_bank_stage: PinnedHostSlice<i32>, // [max_chunk * 2]
    pub tok_bank_stage: PinnedHostSlice<i32>, // [max_chunk]
    pub ple_raw_stage: PinnedHostSlice<u8>,   // [max_chunk * PLE_RAW_BYTES_PER_TOKEN] (2.95 MB @ W=2048)
    // Cached page-locked base pointers so host writes and raw `cuMemcpyHtoDAsync`
    // avoid `cudarc::PinnedHostSlice::as_slice()` / `stream_synced_slice()`
    // (which unconditionally call `cuEventSynchronize` / `cuStreamWaitEvent`).
    pos_ptr: usize,
    tok_ptr: usize,
    ple_raw_ptr: usize,
    max_chunk: usize,
}

impl PrefillPingPongBank {
    /// Allocate one lean Wide-`W` pinned staging bank (`2,973,696 B/bank`, `5.95 MB`
    /// double-buffered) with packed-row `ple_raw_stage` (`1,440 B/tok`, `WIDE_W_ABI_CONTRACT.md` §1.2).
    pub fn new_wide_raw_only(ctx: &Arc<CudaContext>) -> Result<Self> {
        let mc = PREFILL_CHUNK_WIDE_MAX;
        let pos_bank_stage = unsafe { ctx.alloc_pinned::<i32>(mc * 2)? };
        let tok_bank_stage = unsafe { ctx.alloc_pinned::<i32>(mc)? };
        let ple_raw_stage = unsafe { ctx.alloc_pinned::<u8>(mc * PLE_RAW_BYTES_PER_TOKEN)? };
        let pos_ptr = pos_bank_stage.as_slice()?.as_ptr() as usize;
        let tok_ptr = tok_bank_stage.as_slice()?.as_ptr() as usize;
        let ple_raw_ptr = ple_raw_stage.as_slice()?.as_ptr() as usize;
        Ok(Self {
            pos_bank_stage,
            tok_bank_stage,
            ple_raw_stage,
            pos_ptr,
            tok_ptr,
            ple_raw_ptr,
            max_chunk: mc,
        })
    }

    /// Maximum token rows this bank can stage per chunk (`2048` in Wide-`W` mode).
    #[inline]
    pub fn max_chunk(&self) -> usize {
        self.max_chunk
    }

    /// Fill `pos_bank_stage` and `tok_bank_stage` for `toks` starting at `pos0`.
    /// Zero-sync: relies on the slot's H2D fence having already completed in `acquire_slot_and_wait`.
    pub fn stage_pos_tok(&mut self, pos0: usize, toks: &[u32]) -> Result<()> {
        anyhow::ensure!(
            !toks.is_empty() && toks.len() <= self.max_chunk,
            "chunk len {} outside [1, {}]",
            toks.len(),
            self.max_chunk
        );
        anyhow::ensure!(
            pos0.checked_add(toks.len())
                .is_some_and(|end| end <= i32::MAX as usize),
            "stage_pos_tok: pos0 ({pos0}) + len ({}) overflows i32 position bank",
            toks.len()
        );
        unsafe {
            let pos = std::slice::from_raw_parts_mut(
                self.pos_ptr as *mut i32,
                self.max_chunk * 2,
            );
            for t in 0..toks.len() {
                pos[2 * t] = (pos0 + t) as i32;
                pos[2 * t + 1] = (pos0 + t + 1) as i32;
            }
            let tok = std::slice::from_raw_parts_mut(
                self.tok_ptr as *mut i32,
                self.max_chunk,
            );
            for (t, &id) in toks.iter().enumerate() {
                tok[t] = id as i32;
            }
        }
        Ok(())
    }

    /// Mutable `[PLE_RAW_BYTES_PER_TOKEN]` (`1,440 B`) packed NVFP4+UE8M0 slice for token `row`.
    pub fn ple_raw_row_mut(&mut self, row: usize) -> Result<&mut [u8]> {
        anyhow::ensure!(row < self.max_chunk, "ple_raw row {row} >= {}", self.max_chunk);
        let all = unsafe {
            std::slice::from_raw_parts_mut(
                self.ple_raw_ptr as *mut u8,
                self.max_chunk * PLE_RAW_BYTES_PER_TOKEN,
            )
        };
        Ok(&mut all[row * PLE_RAW_BYTES_PER_TOKEN..(row + 1) * PLE_RAW_BYTES_PER_TOKEN])
    }

    /// Mutable `[rows * PLE_RAW_BYTES_PER_TOKEN]` packed NVFP4+UE8M0 staging slice (`0 B` VRAM PLE table).
    pub fn ple_raw_slice_mut(&mut self, rows: usize) -> Result<&mut [u8]> {
        anyhow::ensure!(
            rows > 0 && rows <= self.max_chunk,
            "ple_raw rows {rows} outside [1, {}]",
            self.max_chunk
        );
        let all = unsafe {
            std::slice::from_raw_parts_mut(
                self.ple_raw_ptr as *mut u8,
                self.max_chunk * PLE_RAW_BYTES_PER_TOKEN,
            )
        };
        Ok(&mut all[..rows * PLE_RAW_BYTES_PER_TOKEN])
    }

    /// Raw page-locked base pointer for multi-threaded parallel packed-row PLE staging
    /// (`8` CPU threads packing disjoint `1,440 B` token rows into `ple_raw_stage`).
    #[inline]
    pub fn ple_raw_host_ptr(&self) -> *mut u8 {
        self.ple_raw_ptr as *mut u8
    }

    /// Raw pinned slice of `w * 2` position entries for `cuMemcpyHtoDAsync`.
    #[inline]
    pub fn pos_host_slice(&self, w: usize) -> Result<&[i32]> {
        anyhow::ensure!(w > 0 && w <= self.max_chunk, "chunk width {w} out of bounds");
        Ok(unsafe { std::slice::from_raw_parts(self.pos_ptr as *const i32, w * 2) })
    }

    /// Raw pinned slice of `w` token IDs for `cuMemcpyHtoDAsync`.
    #[inline]
    pub fn tok_host_slice(&self, w: usize) -> Result<&[i32]> {
        anyhow::ensure!(w > 0 && w <= self.max_chunk, "chunk width {w} out of bounds");
        Ok(unsafe { std::slice::from_raw_parts(self.tok_ptr as *const i32, w) })
    }

    /// Raw pinned slice of `w * PLE_RAW_BYTES_PER_TOKEN` packed NVFP4+UE8M0 bytes for `cuMemcpyHtoDAsync`.
    #[inline]
    pub fn ple_raw_host_slice(&self, w: usize) -> Result<&[u8]> {
        anyhow::ensure!(w > 0 && w <= self.max_chunk, "chunk width {w} out of bounds");
        Ok(unsafe {
            std::slice::from_raw_parts(self.ple_raw_ptr as *const u8, w * PLE_RAW_BYTES_PER_TOKEN)
        })
    }
}

/// Real `cudarc` `[2]` ping-pong pinned staging + per-bank H2D and compute-done `CUevent` fences.
///
/// Replaces single-buffered `pos_bank_stage` / `tok_bank_stage` / `ple_raw_stage`,
/// eliminates per-chunk `stream.synchronize()` drains and `PinnedHostSlice` event-sync
/// overhead, and sequences `copy_stream` writes against `compute_stream` reads via
/// `compute_done_events` to prevent device-buffer overwrite races.
pub struct PrefillPingPongStaging {
    pub banks: [PrefillPingPongBank; PING_PONG_SLOTS],
    /// Recorded on `copy_stream` after H2D upload of `banks[slot]`.
    pub events: [CudaEvent; PING_PONG_SLOTS],
    /// Recorded on `compute_stream` after chunk compute finishes reading the device banks.
    pub compute_done_events: [CudaEvent; PING_PONG_SLOTS],
    /// Whether chunk compute on `compute_stream` is pending on GPU and must be waited on in `drain_all`.
    compute_done_pending: [bool; PING_PONG_SLOTS],
    /// Whether `copy_stream` must wait on `compute_done_events[slot]` before overwriting device banks.
    copy_wait_needed: [bool; PING_PONG_SLOTS],
    /// Whether an async H2D copy was started from `banks[slot]` and not yet awaited on host.
    /// Protects against host-bank overwrite if a prior prefill aborted mid-upload before
    /// `mark_submitted_and_record`.
    upload_in_flight: [bool; PING_PONG_SLOTS],
    pub scheduler: PingPongScheduler,
    pub copy_stream: Arc<CudaStream>,
}

impl PrefillPingPongStaging {
    /// Allocate lean Wide-`W` (`w <= 2048`) ping-pong staging (`5.95 MB` double-buffered
    /// pinned host memory, packed-row `ple_raw_stage` `[2048 * 1440 B]` only).
    pub fn new_wide(stream: &Arc<CudaStream>, fence_point: FencePoint) -> Result<Self> {
        let ctx = stream.context();
        let banks = [
            PrefillPingPongBank::new_wide_raw_only(ctx)
                .context("alloc wide prefill ping-pong bank 0")?,
            PrefillPingPongBank::new_wide_raw_only(ctx)
                .context("alloc wide prefill ping-pong bank 1")?,
        ];
        Self::from_banks(stream, banks, PREFILL_CHUNK_WIDE_MAX, fence_point)
    }

    fn from_banks(
        stream: &Arc<CudaStream>,
        banks: [PrefillPingPongBank; PING_PONG_SLOTS],
        max_chunk: usize,
        fence_point: FencePoint,
    ) -> Result<Self> {
        let ctx = stream.context();
        let copy_stream = ctx.new_stream().context("create prefill ping-pong copy stream")?;
        let flags = Some(CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let events = [
            ctx.new_event(flags).context("create prefill ping-pong event 0")?,
            ctx.new_event(flags).context("create prefill ping-pong event 1")?,
        ];
        let compute_done_events = [
            ctx.new_event(flags).context("create prefill compute-done event 0")?,
            ctx.new_event(flags).context("create prefill compute-done event 1")?,
        ];
        Ok(Self {
            banks,
            events,
            compute_done_events,
            compute_done_pending: [false; PING_PONG_SLOTS],
            copy_wait_needed: [false; PING_PONG_SLOTS],
            upload_in_flight: [false; PING_PONG_SLOTS],
            scheduler: PingPongScheduler::new(max_chunk, fence_point),
            copy_stream,
        })
    }

    /// Default drain/slot-wait budget for Wide-`W = 2048` prefill (`15,000 ms`, overridable
    /// via `AKS_PREFILL_DRAIN_BUDGET_MS`).
    #[inline]
    fn slot_wait_budget_ms(&self) -> u64 {
        crate::engine_driver::host_budget_ms(
            "AKS_PREFILL_DRAIN_BUDGET_MS",
            Self::DRAIN_BUDGET_DEFAULT_MS,
        )
    }

    /// The ONE loud line both slot waits share, and the error that fails the request
    /// instead of parking the thread. Field grammar is identical to
    /// `drain_timed_out`'s (`tag`/`site`/`verdict`/`kind`/`slot`/`idx`/`budget_ms`/
    /// `elapsed_ms`/`rows`/`pos0`/`chunk`) with `want_rows` appended, so a single grep
    /// on the tag parses every prefill guard line the boot can produce. Here `idx` and
    /// `rows` describe the upload the host was OWED (that slot's `GpuPending`
    /// chunk_id/width) and `pos0`/`chunk` locate the chunk being acquired. The
    /// driver-fault distinction rides in this same line's prose -- a second line per
    /// expiry would break the one-line-per-wait rule.
    #[allow(clippy::too_many_arguments)]
    fn slot_wait_timed_out(
        site: &str,
        kind: &str,
        slot: usize,
        idx: u64,
        rows: usize,
        pos0: usize,
        budget_ms: u64,
        fault: &(u64, Option<String>),
        chunk_i: u64,
        chunk_n: usize,
        want_rows: Option<usize>,
    ) -> anyhow::Error {
        let (elapsed_ms, query_err) = fault;
        let want = want_rows.map_or_else(|| "n/a".to_string(), |w| w.to_string());
        let detail = match query_err {
            Some(err) => format!(
                "`try_is_complete` returned a driver error rather than NOT_READY, so this wait \
                 ended on a fault code and NOT on a quiet device. err={err}"
            ),
            None => "the event stayed NOT_READY for the whole budget, which is the \
                     never-retiring-upload signature; if a legitimate chunk really is bigger \
                     than the derived default, raise AKS_PREFILL_DRAIN_BUDGET_MS rather than \
                     reading this as a stall bug"
                .to_string(),
        };
        eprintln!(
            "[prefill] LADDER GUARD tag=AKS_PREFILL_DRAIN_TIMEOUT site={site} \
             verdict=TIMED_OUT kind={kind} slot={slot} idx={idx} budget_ms={budget_ms} \
             elapsed_ms={elapsed_ms} rows={rows} pos0={pos0} chunk={chunk_i}/{chunk_n} \
             want_rows={want} \
             -- this is a per-chunk DISPATCH wait, not a drain. It sits in front of a \
             ping-pong slot acquire and waits `events[slot]`, the H2D snapshot \
             `mark_submitted_and_record` recorded on `copy_stream` for chunk {idx}. \
             kind=acquire_slot is the pipelined-loop lookahead and its prologue; \
             kind=begin_chunk is the same wait in `begin_chunk_slot`, which has no caller on \
             this base (DCTX18 addendum) and is guarded only for symmetry. The ring comes \
             back UNMODIFIED on this path: `PingPongScheduler::acquire_slot` is never \
             reached, so `next_chunk_id` does not advance and slot {slot} stays GpuPending. \
             That is deliberate -- clearing it would tell the scheduler a bank is free while \
             its upload is still resident, the same asymmetry DCTX18 kept in `drain_all`. The \
             caller routes this through `abort_prefill`, which bounds its own stream drain. \
             The width being acquired is {want} rows. {detail}",
        );
        anyhow::anyhow!(
            "prefill slot wait did not retire site={site} kind={kind} slot={slot} idx={idx} \
             budget_ms={budget_ms} elapsed_ms={elapsed_ms} rows={rows} pos0={pos0} \
             chunk={chunk_i}/{chunk_n} want_rows={want} verdict=SLOT_WAIT_TIMED_OUT"
        )
    }

    /// Acquire the next ping-pong slot for `len` tokens and wait only on that
    /// slot's H2D `CUevent` if it was still `GpuPending` from `chunk_id - 2`.
    ///
    /// BOUNDED by DCTX20 (was an unbounded `synchronize()` at the head of the prefill
    /// hot path). Success path unchanged: the same `slot_state` predicate gates the same
    /// event, and `scheduler.acquire_slot(len)` still runs after it. On expiry nothing is
    /// mutated, so the scheduler is handed back exactly as it stood -- see
    /// `slot_wait_timed_out`.
    pub fn acquire_slot_and_wait(
        &mut self,
        len: usize,
        pos0: usize,
        chunk_n: usize,
        _stream: &Arc<CudaStream>,
    ) -> Result<ChunkDispatchPlan> {
        let slot = self.scheduler.next_slot();
        match self.scheduler.slot_state(slot) {
            SlotState::Idle => {}
            SlotState::GpuPending {
                chunk_id,
                len: pending,
            } => {
                let budget_ms = self.slot_wait_budget_ms();
                let chunk_i = self.scheduler.next_chunk_id.saturating_sub(1);
                if let Err(fault) = Self::wait_event_bounded(&self.events[slot], budget_ms) {
                    return Err(Self::slot_wait_timed_out(
                        "acquire_slot_and_wait",
                        "acquire_slot",
                        slot,
                        chunk_id,
                        pending,
                        pos0,
                        budget_ms,
                        &fault,
                        chunk_i,
                        chunk_n,
                        Some(len),
                    ));
                }
                self.upload_in_flight[slot] = false;
            }
            SlotState::HostStaged {
                chunk_id,
                len: pending,
            } => {
                // Recovery after a previous request aborted between `acquire_slot_and_wait`
                // and `mark_submitted_and_record` (`abort_prefill` hands the ring back to
                // `model.prefill_staging`). If an async H2D was already started on this bank,
                // fence it bounded before reclaiming the abandoned slot so `PrefillPingPongStaging`
                // can never be permanently poisoned by one failed prefill chunk.
                if self.upload_in_flight[slot] {
                    let budget_ms = self.slot_wait_budget_ms();
                    let chunk_i = self.scheduler.next_chunk_id.saturating_sub(1);
                    if let Err(fault) = Self::wait_event_bounded(&self.events[slot], budget_ms) {
                        return Err(Self::slot_wait_timed_out(
                            "acquire_slot_and_wait",
                            "acquire_slot_abort_recover",
                            slot,
                            chunk_id,
                            pending,
                            pos0,
                            budget_ms,
                            &fault,
                            chunk_i,
                            chunk_n,
                            Some(len),
                        ));
                    }
                    self.upload_in_flight[slot] = false;
                }
                let _ = self.scheduler.release_abandoned_staged(slot);
            }
        }
        self.scheduler
            .acquire_slot(len)
            .map_err(anyhow::Error::msg)
    }

    /// Wide-`W` (`w <= 2048`) async pinned H2D upload of `pos_bank`, `tok_bank`, and optional
    /// packed-row NVFP4+UE8M0 `d_ple_raw` (`1,440 B/tok`, `0 B` VRAM PLE table,
    /// `WIDE_W_ABI_CONTRACT.md` §1.2) onto `stream` (`copy_stream`).
    ///
    /// All slice/length validations run BEFORE any GPU stream wait or `cuMemcpyHtoDAsync` so a
    /// dimension error never leaves a partial H2D transfer in flight.
    ///
    /// # Safety
    /// Caller must ensure `slot < PING_PONG_SLOTS`, that `banks[slot]` is populated for `w` rows,
    /// and that `d_pos_bank`, `d_tok_bank`, and optional `d_ple_raw` remain valid for the async
    /// H2D transfer on `stream`.
    pub unsafe fn upload_bank_wide(
        &mut self,
        slot: usize,
        stream: &Arc<CudaStream>,
        w: usize,
        d_pos_bank: &mut CudaSlice<i32>,
        d_tok_bank: &mut CudaSlice<i32>,
        d_ple_raw: Option<&mut CudaSlice<u8>>,
    ) -> Result<()> {
        anyhow::ensure!(slot < PING_PONG_SLOTS, "invalid ping-pong slot {slot}");
        let bank_max = self.banks[slot].max_chunk();
        anyhow::ensure!(w > 0 && w <= bank_max, "wide chunk width {w} out of bounds (max={bank_max})");
        anyhow::ensure!(
            d_pos_bank.len() >= w * 2 && d_tok_bank.len() >= w,
            "wide device bank slice smaller than chunk width {w}"
        );

        let raw_bytes = w * PLE_RAW_BYTES_PER_TOKEN;
        anyhow::ensure!(
            d_pos_bank.len() >= PING_PONG_SLOTS * PREFILL_CHUNK_WIDE_MAX * 2
                && d_tok_bank.len() >= PING_PONG_SLOTS * PREFILL_CHUNK_WIDE_MAX
                && d_ple_raw
                    .as_ref()
                    .is_none_or(|p| p.len() >= PLE_RAW_STAGE_BYTES_DOUBLE),
            "upload_bank_wide requires double-buffered Wide-W (2 x {PREFILL_CHUNK_WIDE_MAX}) device banks"
        );
        let pos_base = slot * PREFILL_CHUNK_WIDE_MAX * 2;
        let tok_base = slot * PREFILL_CHUNK_WIDE_MAX;
        let raw_base = slot * PLE_RAW_STAGE_BYTES_PER_BANK;
        if let Some(d_raw) = d_ple_raw.as_ref() {
            anyhow::ensure!(
                d_raw.len() >= raw_base + raw_bytes,
                "d_ple_raw len {} < {}",
                d_raw.len(),
                raw_base + raw_bytes
            );
        }
        // Validate pinned host slices before touching any CUDA stream.
        let _ = self.banks[slot].pos_host_slice(w)?;
        let _ = self.banks[slot].tok_host_slice(w)?;
        if d_ple_raw.is_some() {
            let _ = self.banks[slot].ple_raw_host_slice(w)?;
        }

        self.wait_compute_done_on_copy_stream(slot)?;

        stream.context().bind_to_thread()?;
        let cu = stream.cu_stream();
        self.upload_in_flight[slot] = true;
        let copy_res: Result<()> = (|| {
            let bank = &self.banks[slot];
            {
                let pos = bank.pos_host_slice(w)?;
                let mut dst = d_pos_bank.slice_mut(pos_base..pos_base + w * 2);
                let (dst_ptr, _g) = dst.device_ptr_mut(stream);
                unsafe { cudarc::driver::result::memcpy_htod_async(dst_ptr, pos, cu)? };
            }
            {
                let tok = bank.tok_host_slice(w)?;
                let mut dst = d_tok_bank.slice_mut(tok_base..tok_base + w);
                let (dst_ptr, _g) = dst.device_ptr_mut(stream);
                unsafe { cudarc::driver::result::memcpy_htod_async(dst_ptr, tok, cu)? };
            }
            if let Some(d_raw) = d_ple_raw {
                let raw = bank.ple_raw_host_slice(w)?;
                let mut dst = d_raw.slice_mut(raw_base..raw_base + raw_bytes);
                let (dst_ptr, _g) = dst.device_ptr_mut(stream);
                unsafe { cudarc::driver::result::memcpy_htod_async(dst_ptr, raw, cu)? };
            }
            Ok(())
        })();
        if let Err(e) = copy_res {
            // Record a recovery fence on `stream` if any earlier H2D already launched.
            let _ = self.events[slot].record(stream);
            return Err(e);
        }
        Ok(())
    }

    /// Launch chunk `k+1`'s Host-RAM PLE packed-row gather asynchronously into `banks[slot]`
    /// on the persistent NUMA-aware [`PleGatherPool`] (`L5-A4`, `0 B` VRAM PLE table, `0` per-chunk
    /// OS thread spawns!) while chunk `k` executes on GPU.
    ///
    /// # Safety
    /// Caller must ensure `banks[slot]` is idle (acquired via `acquire_slot_and_wait`), all
    /// `weight_ptrs`/`scale_ptrs` remain mapped for the duration of the async gather, and
    /// `ticket.wait()` completes before invoking [`Self::upload_bank_wide`] for `slot`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin_async_ple_gather(
        &self,
        pool: &PleGatherPool,
        slot: usize,
        weight_ptrs: &[u64],
        scale_ptrs: &[u64],
        mult: [u64; 3],
        offs: [u64; 16],
        vocs: [u64; 16],
        toks: &[u32],
        row0_prev: [u32; 2],
    ) -> Result<PleGatherTicket> {
        anyhow::ensure!(slot < PING_PONG_SLOTS, "invalid ping-pong slot {slot}");
        let w = toks.len();
        let bank_max = self.banks[slot].max_chunk();
        anyhow::ensure!(
            w <= bank_max,
            "begin_async_ple_gather: width {w} exceeds bank max {bank_max}"
        );
        let dst_ptr = self.banks[slot].ple_raw_host_ptr();
        let dst_len = bank_max * PLE_RAW_BYTES_PER_TOKEN;
        unsafe {
            pool.submit_gather_async(
                weight_ptrs,
                scale_ptrs,
                mult,
                offs,
                vocs,
                toks,
                row0_prev,
                dst_ptr,
                dst_len,
            )
        }
    }

    /// Record `events[slot]` on `stream` and transition `slot` to `GpuPending`.
    pub fn mark_submitted_and_record(&mut self, slot: usize, stream: &Arc<CudaStream>) -> Result<()> {
        anyhow::ensure!(slot < PING_PONG_SLOTS, "invalid ping-pong slot {slot}");
        self.events[slot]
            .record(stream)
            .with_context(|| format!("record ping-pong event for slot {slot}"))?;
        self.scheduler
            .mark_submitted(slot)
            .map_err(anyhow::Error::msg)
    }

    /// Order `compute_stream` to wait on `events[slot]` (chunk H2D upload completion on copy stream)
    /// on the GPU without stalling the host CPU thread.
    pub fn wait_slot_ready_on_compute_stream(
        &self,
        slot: usize,
        compute_stream: &Arc<CudaStream>,
    ) -> Result<()> {
        anyhow::ensure!(slot < PING_PONG_SLOTS, "invalid ping-pong slot {slot}");
        compute_stream
            .wait(&self.events[slot])
            .with_context(|| format!("stream.wait ping-pong event for slot {slot}"))
    }

    /// Record `compute_done_events[slot]` on `compute_stream` after chunk compute finishes
    /// reading the device buffers for `slot`.
    pub fn record_compute_done(
        &mut self,
        slot: usize,
        compute_stream: &Arc<CudaStream>,
    ) -> Result<()> {
        anyhow::ensure!(slot < PING_PONG_SLOTS, "invalid ping-pong slot {slot}");
        self.compute_done_events[slot]
            .record(compute_stream)
            .with_context(|| format!("record compute-done event for slot {slot}"))?;
        self.compute_done_pending[slot] = true;
        self.copy_wait_needed[slot] = true;
        Ok(())
    }

    /// Order `copy_stream` on the GPU (zero host stall) to wait until `slot`'s prior
    /// compute has finished reading `slot`'s double-buffered device buffers.
    ///
    /// Preserves `compute_done_pending[slot]` for `drain_all` host synchronization.
    pub fn wait_compute_done_on_copy_stream(&mut self, slot: usize) -> Result<()> {
        anyhow::ensure!(slot < PING_PONG_SLOTS, "invalid ping-pong slot {slot}");
        if self.copy_wait_needed[slot] {
            self.copy_stream
                .wait(&self.compute_done_events[slot])
                .with_context(|| format!("copy_stream.wait compute-done event for slot {slot}"))?;
            self.copy_wait_needed[slot] = false;
        }
        Ok(())
    }

    /// Whether `compute_done_events[slot]` has a pending unawaited compute fence on host.
    #[inline]
    pub fn is_compute_done_pending(&self, slot: usize) -> bool {
        slot < PING_PONG_SLOTS && self.compute_done_pending[slot]
    }

    /// Whether any compute-done event is currently pending on the GPU.
    #[inline]
    pub fn has_pending_compute(&self) -> bool {
        self.compute_done_pending.iter().any(|&p| p)
    }

    /// Whether `copy_stream` has a pending wait on compute before next upload to `slot`.
    #[inline]
    pub fn is_copy_wait_needed(&self, slot: usize) -> bool {
        slot < PING_PONG_SLOTS && self.copy_wait_needed[slot]
    }

    /// Wait on any remaining pending H2D and compute-done slot events at the end of a prefill request.
    ///
    /// Guarantees that:
    /// 1. All pending H2D transfers on `copy_stream` are complete.
    /// 2. All pending compute on `compute_stream` is synchronized and complete before returning.
    ///
    /// Both waits are BOUNDED (DCTX18). Until now they were bare
    /// `CudaEvent::synchronize()` calls, and on a fused program that never
    /// retires this thread parked in `cuEventSynchronize` forever -- GPU 100 %
    /// util / 0 % mem, no log line, the HTTP request never answered
    /// (`/tmp/dctxc_stacks.txt` Thread 7 frames #8-#12). Each wait is now
    /// bounded by `AKS_PREFILL_DRAIN_BUDGET_MS`; the first one to expire prints
    /// exactly one self-locating `tag=AKS_PREFILL_DRAIN_TIMEOUT` line naming the
    /// kind/slot/ordinal it was owed and returns `Err`, which `prefill_chunk`
    /// routes through `abort_prefill` (`native_engine.rs:21072`) so the job
    /// reaches `Event::Failed` and the conversation slot is released.
    ///
    /// `rows`/`pos0`/`chunk_n` are the chunk this drain belongs to, supplied by
    /// the caller: the error carries no other way to tell which of a 2,563-chunk
    /// prompt stalled.
    pub fn drain_all(&mut self, rows: usize, pos0: usize, chunk_n: usize) -> Result<()> {
        let budget_ms = crate::engine_driver::host_budget_ms(
            "AKS_PREFILL_DRAIN_BUDGET_MS",
            Self::DRAIN_BUDGET_DEFAULT_MS,
        );
        // Snapshot pending slots BEFORE draining so an expired event NEVER prematurely marks
        // an in-flight H2D bank as `Idle` (preserving the DCTX18 safety invariant).
        let chunk_i = self.scheduler.next_chunk_id.saturating_sub(1);
        let pending_slots = self.scheduler.gpu_pending_slots();
        for slot in 0..PING_PONG_SLOTS {
            if let SlotState::HostStaged { chunk_id, .. } = self.scheduler.slot_state(slot) {
                if self.upload_in_flight[slot] {
                    if let Err(fault) = Self::wait_event_bounded(&self.events[slot], budget_ms) {
                        return Err(Self::drain_timed_out(
                            "ping_pong", slot, chunk_id, budget_ms, &fault, rows, pos0, chunk_i,
                            chunk_n,
                        ));
                    }
                    self.upload_in_flight[slot] = false;
                }
                let _ = self.scheduler.release_abandoned_staged(slot);
            }
        }
        let mut drained: Vec<(usize, u64)> = Vec::new();
        for (slot, pending_opt) in pending_slots.into_iter().enumerate() {
            if let Some(chunk_id) = pending_opt {
                if let Err(fault) = Self::wait_event_bounded(&self.events[slot], budget_ms) {
                    return Err(Self::drain_timed_out(
                        "ping_pong", slot, chunk_id, budget_ms, &fault, rows, pos0, chunk_i, chunk_n,
                    ));
                }
                self.scheduler.mark_slot_idle(slot);
                self.upload_in_flight[slot] = false;
                drained.push((slot, chunk_id));
            }
        }
        for slot in 0..PING_PONG_SLOTS {
            if self.compute_done_pending[slot] {
                // The compute-done event fences the same bank as the H2D event, so
                // its ordinal is the one collected above for that slot; a bank the
                // scheduler had already released falls back to the dispatch ordinal.
                let idx = drained
                    .iter()
                    .find(|(s, _)| *s == slot)
                    .map_or(chunk_i, |(_, c)| *c);
                if let Err(fault) =
                    Self::wait_event_bounded(&self.compute_done_events[slot], budget_ms)
                {
                    return Err(Self::drain_timed_out(
                        "compute_done",
                        slot,
                        idx,
                        budget_ms,
                        &fault,
                        rows,
                        pos0,
                        chunk_i,
                        chunk_n,
                    ));
                }
                self.compute_done_pending[slot] = false;
                self.copy_wait_needed[slot] = false;
            }
        }
        Ok(())
    }

    /// Bounded abort-recovery cleanup for `PrefillPingPongStaging`: drains any live H2D/compute
    /// fences within `budget_ms` and resets ONLY slots whose GPU work actually retired (plus
    /// abandoned `HostStaged` slots that never started an H2D transfer). Guarantees an aborted
    /// prefill never leaks or poisons ping-pong banks while never freeing an active DMA buffer.
    pub fn reset_after_abort(&mut self, budget_ms: u64) -> Result<()> {
        let budget = budget_ms.max(1);
        for slot in 0..PING_PONG_SLOTS {
            match self.scheduler.slot_state(slot) {
                SlotState::Idle => {
                    self.upload_in_flight[slot] = false;
                }
                SlotState::HostStaged { .. } => {
                    if self.upload_in_flight[slot] {
                        Self::wait_event_bounded(&self.events[slot], budget).map_err(|(ms, err)| {
                            anyhow::anyhow!(
                                "reset_after_abort: partial H2D on slot {slot} did not retire in {ms} ms (err={err:?})"
                            )
                        })?;
                        self.upload_in_flight[slot] = false;
                    }
                    let _ = self.scheduler.release_abandoned_staged(slot);
                }
                SlotState::GpuPending { chunk_id, .. } => {
                    Self::wait_event_bounded(&self.events[slot], budget).map_err(|(ms, err)| {
                        anyhow::anyhow!(
                            "reset_after_abort: H2D slot {slot} chunk {chunk_id} did not retire in {ms} ms (err={err:?})"
                        )
                    })?;
                    self.upload_in_flight[slot] = false;
                    self.scheduler.mark_slot_idle(slot);
                }
            }
        }
        for slot in 0..PING_PONG_SLOTS {
            if self.compute_done_pending[slot] {
                Self::wait_event_bounded(&self.compute_done_events[slot], budget).map_err(
                    |(ms, err)| {
                        anyhow::anyhow!(
                            "reset_after_abort: compute_done slot {slot} did not retire in {ms} ms (err={err:?})"
                        )
                    },
                )?;
                self.compute_done_pending[slot] = false;
                self.copy_wait_needed[slot] = false;
            }
        }
        Ok(())
    }

    /// Default bound for one Wide-`W` (`W = 2048`) drain/slot wait, in ms: allows up to two
    /// pipelined `2048`-row chunks in flight on `compute_stream` at `262K`/`1M` context under
    /// `AGENTS = 5` concurrency without false timeouts, while still tripping loudly on a real
    /// GPU hang (`AKS_PREFILL_DRAIN_BUDGET_MS` overrides directly).
    const DRAIN_BUDGET_DEFAULT_MS: u64 = 15_000;

    /// Bounded stand-in for `CudaEvent::synchronize`: poll the non-blocking query
    /// API until the event retires or the deadline passes.
    ///
    /// The cudarc this tree builds has no timeout form of `synchronize` (0.19.10,
    /// `Cargo.lock:451-452`). In
    /// `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/cudarc-0.19.10/src/driver/safe/core.rs`,
    /// `:596` is the blocking `synchronize` these calls used to make and `:625` is
    /// `try_is_complete()`, which maps `CUDA_ERROR_NOT_READY` to `Ok(false)` and
    /// hands every other CUresult back to the caller. `is_complete()` at `:616`
    /// was rejected for this job because it folds a real device fault into `false`
    /// and would spin to the deadline on it.
    ///
    /// `Err((elapsed_ms, query_err))` is the only failure; `query_err` is `Some`
    /// when the driver answered with an error rather than "not ready", which is
    /// reported in the guard line instead of being mistaken for a stall.
    fn wait_event_bounded(
        event: &CudaEvent,
        budget_ms: u64,
    ) -> std::result::Result<(), (u64, Option<String>)> {
        let started = std::time::Instant::now();
        let budget = std::time::Duration::from_millis(budget_ms);
        loop {
            match event.try_is_complete() {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => return Err((started.elapsed().as_millis() as u64, Some(e.to_string()))),
            }
            let elapsed = started.elapsed();
            if elapsed >= budget {
                return Err((elapsed.as_millis() as u64, None));
            }
            std::thread::sleep(std::time::Duration::from_micros(128));
        }
    }

    /// Emit the ONE loud line naming the wait this drain was owed and build the
    /// error that fails the request instead of parking the thread. The `--` prose
    /// is for the next boot's log; the device-side reason a launched fused
    /// program never retires belongs to DCTX16/DCTX19's census, not to this host
    /// guard.
    #[allow(clippy::too_many_arguments)]
    fn drain_timed_out(
        kind: &str,
        slot: usize,
        idx: u64,
        budget_ms: u64,
        fault: &(u64, Option<String>),
        rows: usize,
        pos0: usize,
        chunk_i: u64,
        chunk_n: usize,
    ) -> anyhow::Error {
        let (elapsed_ms, query_err) = (fault.0, fault.1.clone());
        let detail = match &query_err {
            Some(err) => format!(
                "`try_is_complete` returned a driver error rather than NOT_READY, so this                  wait ended on a fault code, not on a quiet device. err={err}"
            ),
            None => "the event stayed NOT_READY for the whole budget, which is the                      never-retiring-launch signature"
                .to_string(),
        };
        eprintln!(
            "[prefill] LADDER GUARD tag=AKS_PREFILL_DRAIN_TIMEOUT site=drain_all \
             verdict=TIMED_OUT kind={kind} slot={slot} idx={idx} budget_ms={budget_ms} \
             elapsed_ms={elapsed_ms} rows={rows} pos0={pos0} chunk={chunk_i}/{chunk_n} \
             -- this host wait never retired. kind=ping_pong is the H2D event on \
             `copy_stream`, kind=compute_done is the fused chunk launch on \
             `compute_stream`. The launch that owes it is issued by \
             `prefill_chunk_device` (native_engine.rs:20926) and fenced by \
             `record_compute_done`; why it does not finish is DCTX16/DCTX19's device-side \
             census. The WAIT is abandoned, not the work. no timeout fired before this \
             line existed. {detail}",
        );
        anyhow::anyhow!(
            "prefill drain did not retire kind={kind} slot={slot} idx={idx} \
             budget_ms={budget_ms} elapsed_ms={elapsed_ms} rows={rows} pos0={pos0} \
             chunk={chunk_i}/{chunk_n} verdict=DRAIN_TIMED_OUT"
        )
    }
}

// =============================================================================
// L5-A4: Persistent NUMA-Pinned Host-RAM PLE Gather Pool (`0 B` VRAM PLE table)
//
// Eliminates per-chunk `std::thread::scope` OS thread spawn/join overhead in
// `gather_ple_raw_host_parallel` (`native_engine.rs:26593-26620`) and enables
// true asynchronous chunk `k+1` Host-RAM PLE gather overlap (`PleGatherTicket`)
// behind chunk `k` GPU prefill.
// =============================================================================

/// EOS sentinel used by PLE n-gram boundary cuts (`native_engine.rs:26535`).
pub const PLE_EOS_TOKEN: u32 = 248_044;

/// Rows per Host-RAM PLE shard (`aksie_loader.rs:PLE_ROWS_PER_SHARD`).
pub const PLE_SHARD_ROWS: u64 = 2_500_012;

/// Number of Host-RAM PLE shards (`aksie_loader.rs:PLE_SHARD_COUNT`).
pub const PLE_GATHER_SHARD_COUNT: usize = 128;

/// Default persistent worker count for Host-RAM PLE gather (`8`, clamped `1..=16`).
pub const PLE_GATHER_DEFAULT_THREADS: usize = 8;

/// Maximum persistent worker count for Host-RAM PLE gather (`16`).
pub const PLE_GATHER_MAX_THREADS: usize = 16;

/// Minimum chunk width (`w >= 64`) before dispatching across persistent worker threads.
pub const PLE_GATHER_PARALLEL_MIN_ROWS: usize = 64;

/// Parse a Linux CPU list string (e.g. `"0-7,16-23"` from `/sys/class/drm/card0/device/local_cpulist`
/// or `AKS_PLE_NUMA_CPUS`) into sorted unique CPU indices without panicking on malformed input.
pub fn parse_numa_cpu_list(raw: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = trimmed.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<usize>(), hi_s.trim().parse::<usize>())
                && lo <= hi
                && (hi - lo) < 4096
            {
                for c in lo..=hi {
                    cpus.push(c);
                }
            }
        } else if let Ok(c) = trimmed.parse::<usize>() {
            cpus.push(c);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

/// Strict parser for operator-supplied `AKS_PLE_NUMA_CPUS` (e.g. `"0-7,16-23"`).
/// Refuses empty, reversed, overly wide, or non-numeric entries instead of silently ignoring them.
pub fn parse_numa_cpu_list_strict(raw: &str) -> Result<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        anyhow::ensure!(
            !trimmed.is_empty(),
            "AKS_PLE_NUMA_CPUS={raw:?} contains an empty CPU entry"
        );
        if let Some((lo_s, hi_s)) = trimmed.split_once('-') {
            let lo = lo_s.trim().parse::<usize>().with_context(|| {
                format!("AKS_PLE_NUMA_CPUS={raw:?} invalid range start {lo_s:?}")
            })?;
            let hi = hi_s.trim().parse::<usize>().with_context(|| {
                format!("AKS_PLE_NUMA_CPUS={raw:?} invalid range end {hi_s:?}")
            })?;
            anyhow::ensure!(
                lo <= hi && (hi - lo) < 4096,
                "AKS_PLE_NUMA_CPUS={raw:?} invalid CPU range {lo}-{hi}"
            );
            for c in lo..=hi {
                cpus.push(c);
            }
        } else {
            let c = trimmed.parse::<usize>().with_context(|| {
                format!("AKS_PLE_NUMA_CPUS={raw:?} invalid CPU index {trimmed:?}")
            })?;
            cpus.push(c);
        }
    }
    anyhow::ensure!(
        !cpus.is_empty(),
        "AKS_PLE_NUMA_CPUS={raw:?} parsed to an empty CPU list"
    );
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

/// Resolve preferred GPU-local NUMA CPU indices (honoring `AKS_PLE_NUMA_CPUS` strictly, then
/// Linux DRM PCIe local cpulist, falling back to `0..n_threads`).
pub fn resolve_ple_gather_cpus(n_threads: usize) -> Result<Vec<usize>> {
    match std::env::var("AKS_PLE_NUMA_CPUS") {
        Ok(env_cpus) => return parse_numa_cpu_list_strict(&env_cpus),
        Err(std::env::VarError::NotUnicode(raw)) => {
            anyhow::bail!("AKS_PLE_NUMA_CPUS is not valid UTF-8: {raw:?}");
        }
        Err(std::env::VarError::NotPresent) => {}
    }
    for path in [
        "/sys/class/drm/card0/device/local_cpulist",
        "/sys/class/drm/card1/device/local_cpulist",
    ] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let parsed = parse_numa_cpu_list(&raw);
            if !parsed.is_empty() {
                return Ok(parsed);
            }
        }
    }
    Ok((0..n_threads).collect())
}

#[cfg(target_os = "linux")]
fn pin_current_thread_to_cpu(cpu_id: usize) {
    if cpu_id < libc::CPU_SETSIZE as usize {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu_id, &mut set);
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread_to_cpu(_cpu_id: usize) {}

/// Gather packed Host-RAM PLE rows (`[16][80 B]` NVFP4 codes + `[16][10 B]` UE8M0 scales =
/// `1,440 B/tok`) for token indices `start_r .. start_r + out_chunk.len() / 1440` into `out_chunk`.
///
/// Bit-exact (`0`-ULP) twin of `native_engine.rs::gather_ple_raw_host_parallel` (`:26534-26590`)
/// and `rustgpu/src/kernels/fused_st_ple_gather.rs:180-223`, with `0 B` VRAM PLE table.
///
/// # Safety
/// Every pointer in `weight_ptrs` and `scale_ptrs` must point to a valid host-mapped PLE shard
/// covering all hashed row indices, and `dst` must cover `toks.len() * PLE_RAW_BYTES_PER_TOKEN`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gather_ple_raw_range(
    weight_ptrs: &[u64; PLE_GATHER_SHARD_COUNT],
    scale_ptrs: &[u64; PLE_GATHER_SHARD_COUNT],
    mult: [u64; 3],
    offs: [u64; 16],
    vocs: [u64; 16],
    toks: &[u32],
    row0_prev: [u32; 2],
    start_r: usize,
    out_chunk: &mut [u8],
) -> Result<()> {
    let row_bytes = PLE_RAW_BYTES_PER_TOKEN; // 1440
    let codes_bytes = PLE_RAW_CODES_PER_TOKEN; // 1280
    anyhow::ensure!(
        out_chunk.len().is_multiple_of(row_bytes),
        "gather_ple_raw_range: out_chunk len {} not a multiple of {row_bytes}",
        out_chunk.len()
    );
    let rows_in_chunk = out_chunk.len() / row_bytes;
    anyhow::ensure!(
        start_r
            .checked_add(rows_in_chunk)
            .is_some_and(|end| end <= toks.len()),
        "gather_ple_raw_range: range {start_r}..+{rows_in_chunk} exceeds toks.len() {}",
        toks.len()
    );
    for (h, &v) in vocs.iter().enumerate() {
        anyhow::ensure!(
            v > 0,
            "gather_ple_raw_range: PLE head {h} has zero vocab divisor"
        );
    }
    for local_r in 0..rows_in_chunk {
        let r = start_r + local_r;
        let tok = toks[r];
        let prev1 = if r == 0 { row0_prev[1] } else { toks[r - 1] };
        let prev2 = if r == 0 {
            row0_prev[0]
        } else if r == 1 {
            row0_prev[1]
        } else {
            toks[r - 2]
        };
        let cut1 = prev1 == PLE_EOS_TOKEN;
        let c0 = tok as u64;
        let c1 = if cut1 { PLE_EOS_TOKEN as u64 } else { prev1 as u64 };
        let cut2 = cut1 || prev2 == PLE_EOS_TOKEN;
        let c2 = if cut2 { PLE_EOS_TOKEN as u64 } else { prev2 as u64 };
        let m0 = c0.wrapping_mul(mult[0]);
        let m1 = c1.wrapping_mul(mult[1]);
        let m2 = c2.wrapping_mul(mult[2]);
        let row_dst = &mut out_chunk[local_r * row_bytes..(local_r + 1) * row_bytes];
        for h in 0..PLE_RAW_HEADS {
            let mut mixed = m0 ^ m1;
            if h >= 8 {
                mixed ^= m2;
            }
            let row_id = (mixed % vocs[h]) + offs[h];
            let shard = (row_id / PLE_SHARD_ROWS) as usize;
            let local = (row_id % PLE_SHARD_ROWS) as usize;
            anyhow::ensure!(
                shard < PLE_GATHER_SHARD_COUNT,
                "gather_ple_raw_range: PLE shard {shard} out of bounds (row_id={row_id}, head={h}, tok={tok})"
            );
            let sw = weight_ptrs[shard];
            let ss = scale_ptrs[shard];
            anyhow::ensure!(
                sw != 0 && ss != 0,
                "gather_ple_raw_range: null PLE shard pointer (shard={shard}, head={h}, row_id={row_id}, sw=0x{sw:x}, ss=0x{ss:x})"
            );
            let code_off = h * PLE_RAW_CODES_BYTES_PER_HEAD;
            let scale_off = codes_bytes + h * PLE_RAW_SCALES_BYTES_PER_HEAD;
            unsafe {
                let w_src = (sw as *const u8).add(local * PLE_RAW_CODES_BYTES_PER_HEAD);
                let s_src = (ss as *const u8).add(local * PLE_RAW_SCALES_BYTES_PER_HEAD);
                std::ptr::copy_nonoverlapping(
                    w_src,
                    row_dst.as_mut_ptr().add(code_off),
                    PLE_RAW_CODES_BYTES_PER_HEAD,
                );
                std::ptr::copy_nonoverlapping(
                    s_src,
                    row_dst.as_mut_ptr().add(scale_off),
                    PLE_RAW_SCALES_BYTES_PER_HEAD,
                );
            }
        }
    }
    Ok(())
}

struct PleGatherJob {
    weight_ptrs: [u64; PLE_GATHER_SHARD_COUNT],
    scale_ptrs: [u64; PLE_GATHER_SHARD_COUNT],
    mult: [u64; 3],
    offs: [u64; 16],
    vocs: [u64; 16],
    row0_prev: [u32; 2],
    toks_ptr: *const u32,
    _owned_toks: Option<Box<[u32]>>,
    w: usize,
    dst_ptr: *mut u8,
    rows_per_chunk: usize,
    n_chunks: usize,
    next_chunk: std::sync::atomic::AtomicUsize,
    remaining_chunks: std::sync::atomic::AtomicUsize,
    error: std::sync::Mutex<Option<String>>,
    done_mu: std::sync::Mutex<bool>,
    done_cv: std::sync::Condvar,
}

unsafe impl Send for PleGatherJob {}
unsafe impl Sync for PleGatherJob {}

impl PleGatherJob {
    fn record_error(&self, msg: String) {
        let mut slot = match self.error.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if slot.is_none() {
            *slot = Some(msg);
        }
    }

    fn finish_one_chunk(&self) {
        if self
            .remaining_chunks
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            let mut done = match self.done_mu.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            *done = true;
            self.done_cv.notify_all();
        }
    }

    unsafe fn run_chunks(&self) {
        struct ChunkFinishGuard<'a> {
            job: &'a PleGatherJob,
            completed: bool,
        }
        impl Drop for ChunkFinishGuard<'_> {
            fn drop(&mut self) {
                if !self.completed {
                    self.job
                        .record_error("PleGatherPool worker panicked mid-chunk".to_string());
                }
                self.job.finish_one_chunk();
            }
        }

        let toks = unsafe { std::slice::from_raw_parts(self.toks_ptr, self.w) };
        loop {
            let ci = self
                .next_chunk
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if ci >= self.n_chunks {
                break;
            }
            let mut guard = ChunkFinishGuard {
                job: self,
                completed: false,
            };
            let start_r = ci * self.rows_per_chunk;
            let end_r = (start_r + self.rows_per_chunk).min(self.w);
            if start_r < end_r {
                let out_ptr = unsafe { self.dst_ptr.add(start_r * PLE_RAW_BYTES_PER_TOKEN) };
                let out_len = (end_r - start_r) * PLE_RAW_BYTES_PER_TOKEN;
                let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
                if let Err(err) = unsafe {
                    gather_ple_raw_range(
                        &self.weight_ptrs,
                        &self.scale_ptrs,
                        self.mult,
                        self.offs,
                        self.vocs,
                        toks,
                        self.row0_prev,
                        start_r,
                        out_slice,
                    )
                } {
                    self.record_error(err.to_string());
                }
            }
            guard.completed = true;
            drop(guard);
        }
    }

    fn take_error(&self) -> Option<String> {
        let mut slot = match self.error.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        slot.take()
    }

    fn is_done(&self) -> bool {
        self.remaining_chunks
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
    }

    fn wait(&self) {
        if self.is_done() {
            return;
        }
        let mut done = match self.done_mu.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        while !*done {
            done = match self.done_cv.wait(done) {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
        }
    }
}

struct PleGatherQueueState {
    queue: std::collections::VecDeque<Arc<PleGatherJob>>,
    shutdown: bool,
}

struct PleGatherShared {
    mu: std::sync::Mutex<PleGatherQueueState>,
    cv: std::sync::Condvar,
}

/// Asynchronous handle for an overlapped chunk `k+1` Host-RAM PLE gather running on
/// [`PleGatherPool`] (`L5-A4`). Automatically drains on [`Drop`] so no worker thread can
/// ever outlive or write into a recycled staging bank.
pub struct PleGatherTicket {
    job: Option<Arc<PleGatherJob>>,
    rows: usize,
}

impl PleGatherTicket {
    /// Non-blocking check: `true` when all worker slices have finished writing `dst`.
    #[inline]
    pub fn is_done(&self) -> bool {
        self.job.as_ref().is_none_or(|j| j.is_done())
    }

    /// Number of prompt rows gathered by this ticket.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Block ONLY until the async gather completes, returning any worker error cleanly without
    /// panicking the caller thread.
    pub fn try_wait(mut self) -> Result<()> {
        if let Some(job) = self.job.take() {
            job.wait();
            if let Some(err) = job.take_error() {
                anyhow::bail!("PleGatherPool async gather failed: {err}");
            }
        }
        Ok(())
    }

    /// Block ONLY until the async gather completes (instantaneous when hidden behind GPU compute!).
    pub fn wait(self) {
        if let Err(err) = self.try_wait() {
            panic!("{err}");
        }
    }
}

impl Drop for PleGatherTicket {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            job.wait();
            // Never panic inside `Drop`: an early `?` error in `stage_and_upload` (e.g. from
            // `stage_pos_tok`) drops this ticket while unwinding toward `abort_prefill`. Draining
            // `job.wait()` above guarantees worker threads no longer touch the staging bank, and
            // logging any worker error keeps the engine actor alive to release the session slot.
            if let Some(err) = job.take_error() {
                eprintln!("[ple-gather] WARN: async gather failed before ticket drop: {err}");
            }
        }
    }
}

/// Persistent NUMA-pinned worker pool for Host-RAM PLE packed-row gather (`L5-A4`).
///
/// Spawned once (`PleGatherPool::global()` or owned per model), eliminating per-chunk
/// `std::thread::scope` OS thread creation/teardown overhead (`~150-350 us/chunk`) while keeping
/// `ple_vram_bytes == 0`.
pub struct PleGatherPool {
    n_workers: usize,
    shared: Arc<PleGatherShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    jobs_completed: std::sync::atomic::AtomicU64,
}

impl PleGatherPool {
    /// Spawn a persistent pool of `n_threads` (`1..=16`) workers pinned best-effort to GPU-local
    /// physical CPU cores (`resolve_ple_gather_cpus`). Fails fast if any worker thread fails to
    /// spawn or `AKS_PLE_NUMA_CPUS` is malformed.
    pub fn new(n_threads: usize) -> Result<Self> {
        let n_workers = n_threads.clamp(1, PLE_GATHER_MAX_THREADS);
        let cpus = resolve_ple_gather_cpus(n_workers)?;
        let shared = Arc::new(PleGatherShared {
            mu: std::sync::Mutex::new(PleGatherQueueState {
                queue: std::collections::VecDeque::new(),
                shutdown: false,
            }),
            cv: std::sync::Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let shared_c = Arc::clone(&shared);
            let pin_cpu = cpus.get(wi % cpus.len().max(1)).copied();
            let handle = std::thread::Builder::new()
                .name(format!("aks-ple-gather-{wi}"))
                .spawn(move || {
                    if let Some(cpu) = pin_cpu {
                        pin_current_thread_to_cpu(cpu);
                    }
                    loop {
                        let job_opt = {
                            let mut st = match shared_c.mu.lock() {
                                Ok(g) => g,
                                Err(e) => e.into_inner(),
                            };
                            loop {
                                while let Some(front) = st.queue.front() {
                                    if front
                                        .next_chunk
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                        >= front.n_chunks
                                    {
                                        st.queue.pop_front();
                                    } else {
                                        break;
                                    }
                                }
                                if let Some(front) = st.queue.front() {
                                    break Some(Arc::clone(front));
                                }
                                if st.shutdown {
                                    break None;
                                }
                                st = match shared_c.cv.wait(st) {
                                    Ok(g) => g,
                                    Err(e) => e.into_inner(),
                                };
                            }
                        };
                        let Some(job) = job_opt else {
                            break;
                        };
                        if let Err(payload) = std::panic::catch_unwind(
                            std::panic::AssertUnwindSafe(|| unsafe { job.run_chunks() }),
                        ) {
                            let msg = payload
                                .downcast_ref::<&str>()
                                .map(|s| (*s).to_string())
                                .or_else(|| payload.downcast_ref::<String>().cloned())
                                .unwrap_or_else(|| "unknown panic payload".to_string());
                            job.record_error(format!(
                                "PleGatherPool worker {wi} caught panic: {msg}"
                            ));
                        }
                    }
                })
                .with_context(|| {
                    format!(
                        "PleGatherPool::new failed to spawn worker thread {wi}/{n_workers}"
                    )
                });
            match handle {
                Ok(h) => workers.push(h),
                Err(err) => {
                    {
                        let mut st = match shared.mu.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                        st.shutdown = true;
                        shared.cv.notify_all();
                    }
                    for h in workers.drain(..) {
                        let _ = h.join();
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            n_workers: workers.len(),
            shared,
            workers,
            jobs_completed: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Process-wide persistent PLE gather pool (`AKS_PLE_GATHER_THREADS`, default `min(avail, 8)`).
    pub fn global() -> &'static Self {
        static GLOBAL: std::sync::OnceLock<PleGatherPool> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(|| {
            let default_n = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(PLE_GATHER_DEFAULT_THREADS)
                .clamp(1, PLE_GATHER_DEFAULT_THREADS);
            let n = match std::env::var("AKS_PLE_GATHER_THREADS") {
                Err(std::env::VarError::NotPresent) => default_n,
                Err(std::env::VarError::NotUnicode(raw)) => {
                    panic!(
                        "AKS_PLE_GATHER_THREADS is not valid UTF-8 ({raw:?}); expected 1..={PLE_GATHER_MAX_THREADS}"
                    )
                }
                Ok(raw) => {
                    let parsed = raw.trim().parse::<usize>().unwrap_or_else(|e| {
                        panic!(
                            "AKS_PLE_GATHER_THREADS={raw:?} is not a valid usize (expected 1..={PLE_GATHER_MAX_THREADS}): {e}"
                        )
                    });
                    assert!(
                        (1..=PLE_GATHER_MAX_THREADS).contains(&parsed),
                        "AKS_PLE_GATHER_THREADS={raw:?} out of range 1..={PLE_GATHER_MAX_THREADS}"
                    );
                    parsed
                }
            };
            Self::new(n).expect("PleGatherPool::global initialization failed")
        })
    }

    #[inline]
    pub fn worker_count(&self) -> usize {
        self.n_workers
    }

    #[inline]
    pub fn jobs_completed(&self) -> u64 {
        self.jobs_completed
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn copy_shard_tables(
        weight_ptrs: &[u64],
        scale_ptrs: &[u64],
    ) -> Result<([u64; PLE_GATHER_SHARD_COUNT], [u64; PLE_GATHER_SHARD_COUNT])> {
        anyhow::ensure!(
            weight_ptrs.len() >= PLE_GATHER_SHARD_COUNT && scale_ptrs.len() >= PLE_GATHER_SHARD_COUNT,
            "PleGatherPool: incomplete HMM shard table ({}/{}, need {PLE_GATHER_SHARD_COUNT})",
            weight_ptrs.len(),
            scale_ptrs.len(),
        );
        let mut w_arr = [0u64; PLE_GATHER_SHARD_COUNT];
        let mut s_arr = [0u64; PLE_GATHER_SHARD_COUNT];
        w_arr.copy_from_slice(&weight_ptrs[..PLE_GATHER_SHARD_COUNT]);
        s_arr.copy_from_slice(&scale_ptrs[..PLE_GATHER_SHARD_COUNT]);
        Ok((w_arr, s_arr))
    }

    /// Submit an asynchronous chunk `k+1` Host-RAM PLE gather writing directly into `dst_ptr`
    /// (`dst_len >= toks.len() * 1440`) and return immediately (`< 2 us`) with a [`PleGatherTicket`]
    /// (`L5-A4` ping-pong overlap).
    ///
    /// # Safety
    /// - `dst_ptr` must remain valid and exclusively writable for `toks.len() * 1440` bytes until
    ///   the returned [`PleGatherTicket`] is awaited or dropped.
    /// - `weight_ptrs` and `scale_ptrs` must remain valid read-only mappings until ticket completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_gather_async(
        &self,
        weight_ptrs: &[u64],
        scale_ptrs: &[u64],
        mult: [u64; 3],
        offs: [u64; 16],
        vocs: [u64; 16],
        toks: &[u32],
        row0_prev: [u32; 2],
        dst_ptr: *mut u8,
        dst_len: usize,
    ) -> Result<PleGatherTicket> {
        let w = toks.len();
        anyhow::ensure!(
            dst_len >= w * PLE_RAW_BYTES_PER_TOKEN,
            "PleGatherPool::submit_gather_async: dst len {dst_len} < {}",
            w * PLE_RAW_BYTES_PER_TOKEN
        );
        if w == 0 {
            return Ok(PleGatherTicket { job: None, rows: 0 });
        }
        anyhow::ensure!(!dst_ptr.is_null(), "PleGatherPool::submit_gather_async: null dst_ptr");
        let (w_arr, s_arr) = Self::copy_shard_tables(weight_ptrs, scale_ptrs)?;
        let owned_toks: Box<[u32]> = toks.to_vec().into_boxed_slice();
        let toks_ptr = owned_toks.as_ptr();
        let target_chunks = if w >= PLE_GATHER_PARALLEL_MIN_ROWS {
            self.n_workers.min(w.div_ceil(32)).max(1)
        } else {
            1
        };
        let rows_per_chunk = w.div_ceil(target_chunks);
        let n_chunks = w.div_ceil(rows_per_chunk);
        let job = Arc::new(PleGatherJob {
            weight_ptrs: w_arr,
            scale_ptrs: s_arr,
            mult,
            offs,
            vocs,
            row0_prev,
            toks_ptr,
            _owned_toks: Some(owned_toks),
            w,
            dst_ptr,
            rows_per_chunk,
            n_chunks,
            next_chunk: std::sync::atomic::AtomicUsize::new(0),
            remaining_chunks: std::sync::atomic::AtomicUsize::new(n_chunks),
            error: std::sync::Mutex::new(None),
            done_mu: std::sync::Mutex::new(false),
            done_cv: std::sync::Condvar::new(),
        });
        {
            let mut st = match self.shared.mu.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            st.queue.push_back(Arc::clone(&job));
            self.shared.cv.notify_all();
        }
        self.jobs_completed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(PleGatherTicket {
            job: Some(job),
            rows: w,
        })
    }
}

impl Drop for PleGatherPool {
    fn drop(&mut self) {
        {
            let mut st = match self.shared.mu.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            st.shutdown = true;
            self.shared.cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}
