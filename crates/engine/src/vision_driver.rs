//! Vision route — WAVE13 F7 disposition: this file ships ONE behaviour. Every route that
//! could launch, capture or fall back to something other than the fused program refuses,
//! loudly and by name. Nothing here spawns a process, opens a pipe, writes a temp file or
//! hands out a default.
//!
//! What was cut, and why (cites are the pre-WAVE13 file, kept here as the record):
//!   * `Command::new(exe).args([..., "--gpu", ...]).spawn()` (old :41-56) started
//!     `bin/aks-vision` as a SECOND GPU process that ran the vision encoder outside the
//!     captured program. WAVE11 graded both of its passes NO-PORT against this same file:
//!     `record/fuse/sat3/plan7/WAVE11/verdicts/P25.tsv:1` (the spawn at old :41) and
//!     `:2` (the `ENC` pass at old :111).
//!   * `ENC <in> <out>` (old :111) was a device-launch instruction issued to that
//!     non-fused process over a work_dir created at old :39 and destroyed at old :139.
//!   * `stderr(Stdio::null())` (old :54) discarded the only output that could have shown
//!     that subprocess refusing — it manufactured silence (F5).
//!   * the geometry came from `trimmed.split_whitespace().nth(1).and_then(parse)`
//!     `.unwrap_or(2560)` (old :71-75) and `guard.as_ref().map(|s| s.dim)`
//!     `.unwrap_or(2560)` (old :89-92): two invented values for an operand with no
//!     producer — F5 zeros, not defaults.
//!   * the test at old :160-163 `return`ed (a silent skip) whenever its artefacts were
//!     absent, so the launch route was never graded on a machine without the weights.
//!
//! Why the verdict is a refusal and not a reroute: the two GAPs WAVE14 named, each with
//! its proof re-anchored on THIS generation's disk (WAVE13's cites below are stale).
//!   * GAP-VISION-WORDS — there is no window to publish into. `ARG_STRIDE = 64`
//!     (rustgpu/src/kernels/fused.rs:754) times `D_MAX = 96` (fused.rs:1055) is
//!     `BLOB_WORDS = 6144` (fused.rs:759), so the blob owns exactly the windows
//!     `sid = 0..95`, and the frozen map spans all of them with no image encoder in it:
//!     decode `S_EMBED = 0`..`S_QUANT_SHARED = 36` (fused.rs:988, :1041), prefill
//!     `P_FIRST = P_EMBED = 37`..`P_LAST = P_MOE_SHDOWN = 63` — 27 windows, fused.rs:1079,
//!     :1105, :1109, :1110, :1113 — and the drafter band from `D_BASE = 64` (fused.rs:1051,
//!     id table fused.rs:1160-1175). `grep -rnE 'mmproj|siglip|patch_embed|image_encoder|
//!     vision|clip_enc|merger|grid_thw' rustgpu/src` returns 9 lines, every one of them the
//!     English word "division" (e.g. fused.rs:2695). This file therefore reads and writes
//!     NO operand word: no `sid * 64 + off` is touched, filled or zeroed here. Giving the
//!     encoder words is a lead decision — the band is closed, and fused.rs:1111-1112 says
//!     a 28th prefill need shares its parent's window with declared word claims, never a
//!     new id — so it is delivered as NEEDS-LEAD, not as an edit here.
//!   * GAP-VISION-PRODUCER — nothing on the served path feeds the encoder. The host
//!     readers exist (`crates/core/src/mmproj.rs` sidecar geometry,
//!     `crates/core/src/preprocess.rs` bytes->grid, `crates/core/src/vit.rs` the CPU
//!     tower), but the only in-tree consumers of `vit::Tower` are the benches
//!     `crates/bench/bin/vit-time.rs:1` and `crates/bench/bin/gv1_compare.rs:3`; no
//!     `fused_args_*` builder names a vision word. The old route's product likewise
//!     reaches no stage: `Job.sve_path` is declared at
//!     `crates/engine/src/engine_driver.rs:838` and stamped at engine_driver.rs:901 and
//!     `crates/engine/src/native_engine.rs:5821` (with `sve_path: None` at
//!     native_engine.rs:1990 and :4997) and is read by nothing inside `native_engine.rs`,
//!     so even a successful encode fed no word of the 6,144-word blob.
//!
//! What WAVE13's header called "no consumer" is only half true now and is corrected here:
//! the chain a successful encode WOULD drive is `crates/cli/src/server.rs:5009-5021`
//! (`sve_records`, `st.images` at :5018, `SveRecord::write_file` at :5034), gated entirely
//! on the `Ok` arm of `encode_image` at server.rs:5014 — an arm that cannot run while this
//! file refuses. Swallowing the refusal there is server.rs's defect, not this file's, so it
//! goes to the lead as NEEDS-LEAD rather than being edited around.
//! A capability with no stage, no window and no producer refuses, loudly and by name, at
//! the API edge; it is never run through a second, unaccountable process. No environment
//! flag reopens the route — printed text that offered one would be F6.

use aks_core::sve::SveRecord;
use anyhow::{anyhow, Error, Result};
use std::path::Path;

/// Tag carried by every guard line and every error this file returns.
const GUARD_TAG: &str = "AKS_FUSED_VISION_ROUTE";

/// The GAP names this refusal stands for. A refusal that does not name its GAP is a dead
/// end for the lead; every line this file prints carries both (WAVE14 packet G-VISION).
const VISION_GAPS: &str = "GAP-VISION-WORDS+GAP-VISION-PRODUCER";

/// The one behaviour of this file: name the refused route on stderr, then hand back the
/// error the caller must propagate. Returns no value, fills no zero, offers no second
/// route (F5, F6, F7).
fn refuse(site: &str, asked: &str) -> Error {
    eprintln!(
        "[fused] LADDER GUARD tag={GUARD_TAG} gap={VISION_GAPS} site={site} verdict=REFUSE \
         arm=VISION asked={asked} \
         -- AKS_FUSED=1 ships the megakernel only: no process is spawned, no encoder kernel \
         is launched, no ENC pass is sent, no temp work dir is created, no stderr is muted, \
         and no eager, graph or subprocess route is available. The fused program has no \
         vision stage (decode S_EMBED=0..S_QUANT_SHARED=36, prefill P_EMBED=37..P_MOE_SHDOWN=63, \
         drafter D_BASE=64..D_MAX=96 — rustgpu/src/kernels/fused.rs:988, :1041, :1079, :1105, \
         :1051, :1055) and no args builder publishes a vision operand word, so images are not \
         encoded on this route. All 96 windows of the 6,144-word blob are claimed, so this \
         file fills no word and defaults no geometry: publishing the vision words is a lead \
         decision, not a zero-fill."
    );
    anyhow!(
        "vision route refused: tag={GUARD_TAG} gap={VISION_GAPS} site={site} \
         verdict=REFUSE arm=VISION asked={asked}"
    )
}

/// Type marker kept for the signatures that still name it — `Option<Arc<VisionDriver>>` at
/// `crates/cli/src/server.rs:5264` (`handle`) and :5510 / :5535 (`spawn`), the parameter
/// lists at server.rs:2250, :2266, :2281, :4325, :4415 and the `vision.as_deref()` borrow at
/// server.rs:5443, with `start` reached from `crates/cli/src/main.rs:1159`. It owns no child,
/// no pipe, no dim and no work dir, because every launch-shaped route here refuses.
#[derive(Debug)]
pub struct VisionDriver;

impl VisionDriver {
    /// REFUSES. This was the route that spawned `bin/aks-vision --gpu` (old :41-56); its
    /// existence probes (old :34-36) gated nothing, they only decided whether to launch.
    /// Existence is now irrelevant — the same named refusal comes back whether or not the
    /// binaries are present, and no probe of them is performed.
    pub fn start(exe: &Path, mmproj: &Path, model: &Path, max_tokens: usize) -> Result<Self> {
        Err(refuse(
            "start",
            &format!(
                "spawn of {} with mmproj {} model {} max_tokens {}",
                exe.display(),
                mmproj.display(),
                model.display(),
                max_tokens
            ),
        ))
    }

    /// TRAPS. Old :89-92 answered `2560` whenever the child was gone; that geometry is
    /// GAP-VISION-PRODUCER's unserved operand, so no value is handed out (F5) — a default
    /// here is precisely the zero that stands in for a producer. WAVE13's note claimed this
    /// was unreachable because `start` is the only constructor; that claim is FALSE and is
    /// corrected here: `pub struct VisionDriver;` is a field-less unit struct, so the value
    /// `VisionDriver` is constructible anywhere the type is nameable, and
    /// `crates/cli/src/main.rs:1166` calls `vd.dim()` on `start`'s `Ok` arm. The panic is
    /// therefore load-bearing, not decorative — it is the loud half of the refusal for any
    /// caller that holds the type without going through the refusing constructor.
    pub fn dim(&self) -> usize {
        panic!("{}", refuse("dim", "vision embedding geometry requested"));
    }

    /// REFUSES. The `ENC` pass (old :108-115) was a launch instruction to the non-fused
    /// process. Its product reaches no stage: `Job.sve_path` is written at
    /// engine_driver.rs:901 / native_engine.rs:5821 and read by nothing in
    /// `native_engine.rs` (header, GAP-VISION-WORDS). What DOES exist in this generation is
    /// a caller-side chain `crates/cli/src/server.rs:5009-5021` gated on this call's `Ok`
    /// arm (`sve_records`, `st.images` at :5018) — server.rs:5014 turns this refusal into an
    /// `if let Ok(_)` swallow, which is F5 silence in a file this row does not own; it ships
    /// to the lead as NEEDS-LEAD. The stopped-check (old :98) and the `OK`-prefix arm (old
    /// :120-123) go with the ENC pass: this returns before touching a path, a pipe or a
    /// byte of the blob.
    pub fn encode_image(&self, img_bytes: &[u8]) -> Result<(SveRecord, f64)> {
        Err(refuse(
            "encode_image",
            &format!("{} image bytes handed to the ENC pass", img_bytes.len()),
        ))
    }
}
