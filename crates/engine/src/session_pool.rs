//! Multi-session isolation table (`AGENTS = 5` @ `262,144` context), S1 two-tier round pricing,
//! chunked Wide-`W = 2048` round scheduler, and RFC-0007 dependency-aware GreedyDual-Size (GDS)
//! hybrid prefix cache eviction (`HybridPrefixCache`).
//!
//! 1. **Slot = Row Session Table (`SessionPool`)**:
//!    - Strong newtypes [`SlotId`], [`RowId`], [`DirtySlot`], [`FreshSlot`], and
//!      [`ZeroReceipt`] prevent cross-stream index confusion and forbid reusing a
//!      retired slot before `gdn`, `hist`, `ple`, `pos = 0`, `prev2 = [248044; 2]`,
//!      and KV scales are zeroed.
//!    - Active streams stay pinned to `si == i` for their batch lifetime; dead or
//!      non-decoding slots inside `0..row_span` are masked by `live_bitmap`.
//!    - Sampling parameters live in a slot-indexed [`SamplingBank`], collapsing
//!      [`DecodeGraphKey`] to `(n_rows, pad)`.
//!
//! 2. **S1 Two-Tier Round Pricing (`RoundPriceModel`, `RoundSpecPolicy`)**:
//!    - Prices the fused speculative legs (`LookupOnly` and `DFlash2`) using
//!      `round_ms(N, R) = C(N) + row_ms * (R - N)` within `TMAX = 64` rows and
//!      `GMAX = 640` expert dispatches.
//!
//! 3. **Chunked Wide-`W = 2048` Round Scheduler & RFC-0007 GDS Prefix Cache**:
//!    - Interleaves ITL-bounded Wide-`W` prefill chunks (`<= 2048`) with multi-stream
//!      `BatchDecode` rounds and guarantees abort/cancel/timeout never leaks slots or
//!      prematurely recycles a `Restoring` slot while Tier-L2 H2D DMA is in flight.
//!    - Manages coherent `(GDN State + PLE State + QSA Index + KV)` recovery points
//!      across Tier-L1 Device VRAM and Tier-L2 Host RAM with RFC-0007 dependency-aware
//!      GreedyDual-Size eviction, Host-suffix route validation, and fresh admission control.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

/// Fixed-capacity stack/inline buffer avoiding dynamic heap allocations on the hot decode path.
#[derive(Clone, Copy)]
pub struct InlineList<T: Copy, const CAP: usize> {
    buf: [MaybeUninit<T>; CAP],
    len: usize,
}

impl<T: Copy, const CAP: usize> InlineList<T, CAP> {
    pub const fn new() -> Self {
        Self {
            buf: [const { MaybeUninit::uninit() }; CAP],
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub const fn capacity(&self) -> usize {
        CAP
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        if self.len >= CAP {
            return Err(value);
        }
        self.buf[self.len].write(value);
        self.len += 1;
        Ok(())
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: elements in `0..self.len` are initialized by `try_push`, and
        // `MaybeUninit<T>` has identical size and alignment to `T`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: elements in `0..self.len` are initialized by `try_push`.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), self.len) }
    }
}

impl<T: Copy, const CAP: usize> Default for InlineList<T, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy, const CAP: usize> Deref for InlineList<T, CAP> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Copy, const CAP: usize> DerefMut for InlineList<T, CAP> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T: Copy + fmt::Debug, const CAP: usize> fmt::Debug for InlineList<T, CAP> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<T: Copy + PartialEq, const CAP: usize> PartialEq for InlineList<T, CAP> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const CAP: usize> Eq for InlineList<T, CAP> {}

impl<T: Copy + PartialEq, const CAP: usize> PartialEq<Vec<T>> for InlineList<T, CAP> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + PartialEq, const CAP: usize> PartialEq<[T]> for InlineList<T, CAP> {
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

/// Default concurrent serving session count (`AGENTS = 5` at `262,144` K8V4 context).
pub const MAX_SERVING_SLOTS: usize = 5;

/// Maximum resident serving slots supported by `SessionPool` (`= AGENTS_MAX`).
pub const MAX_SERVING_SLOTS_CAP: usize = 16;

/// Upper bound on slot indices encoded in `DecodeRoundPlan::live_bitmap: u32`.
pub const MAX_LIVE_MASK_SLOTS: usize = 32;

/// Kernel row ceiling (`row_batch <= TMAX`) per megakernel step (`B=8, M=8 => 64`).
pub const TMAX: usize = 64;

/// Kernel routed expert dispatch ceiling (`rows * EXPERTS_PER_TOKEN <= GMAX`) per step.
pub const GMAX: usize = 640;

/// Active MoE experts dispatched per row.
pub const EXPERTS_PER_TOKEN: usize = 10;

/// Legacy narrow prefill chunk threshold above which L5-A1 ITL dynamic chunk budgeting engages.
pub const PREFILL_CHUNK_MAX: usize = 128;

/// Wide-`W` Blackwell `sm_120a` Tensor Core prefill chunk ceiling (`PRE_W_MAX = 2048`).
pub const PREFILL_CHUNK_WIDE_MAX: usize = 2048;

/// Maximum concurrent decode streams packed into one `fused_batch_decode` launch (`M <= 16`).
pub const BATCH_DECODE_MAX: usize = MAX_SERVING_SLOTS_CAP;

/// Starvation-aging credit per deferred prefill scheduling round in SRPT prefill ordering.
pub const SRPT_AGING_TOKENS_PER_ROUND: usize = 256;

/// Remaining-token threshold (`<= 2048`) qualifying a prefill slot for the L5-B4 ReAct Fast-Lane.
pub const FAST_LANE_PREFILL_THRESHOLD: usize = 2_048;

/// Maximum consecutive deferred rounds before a Cold Bulk (`> 2048`) prefill slot is promoted
/// ahead of Fast-Lane slots to guarantee zero starvation (`L5-B4`).
pub const BULK_STARVATION_CAP_ROUNDS: u32 = 8;

/// Default concurrent decode inter-token latency (ITL) SLA target in milliseconds (`L5-A1`).
pub const DEFAULT_SLA_ITL_MS: f64 = 20.0;

/// Default serving-actor concurrent decode ITL SLA target in milliseconds (`Stage-7E`, overridable
/// via `AKS_SLA_ITL_MS`), allowing wide `512`/`1024`-token Tensor Core prefill chunks without
/// collapsing into the 64-token weight-load death spiral while keeping `DEFAULT_SLA_ITL_MS` intact
/// for existing unit tests.
pub const DEFAULT_SERVING_SLA_ITL_MS: f64 = 260.0;

/// Minimum dynamic prefill chunk width when concurrent decode streams are active (`BM=64` tile).
pub const ITL_MIN_PREFILL_CHUNK: usize = 64;

/// Weight-load-amortized minimum concurrent prefill chunk width when Wide-`W` (`>= 512`) prefill
/// is armed (`Stage-7E`, overridable via `AKS_ITL_MIN_PREFILL_CHUNK`). Prevents a 4.4 GB model
/// weight pass from running on narrow chunks while aligning cleanly to 512-tok KV pages.
pub const ITL_WIDE_MIN_PREFILL_CHUNK: usize = 1024;

/// Tensor Core MMA tile alignment (`prompt_mma` `BM=64`) for dynamic ITL-bounded prefill chunks.
pub const ITL_CHUNK_TILE_ALIGN: usize = 64;

/// Seed EWMA batched decode latency (`ms`) used before live timing observations arrive (`L5-A1`).
pub const DEFAULT_EWMA_DECODE_MS: f64 = 7.6;

/// Seed EWMA wide prefill latency (`ms/token`) used before live timing observations arrive (`L5-A1`).
pub const DEFAULT_EWMA_PREFILL_MS_PER_TOK: f64 = 0.055;

/// Upper position bound where `BATCH_MODE_PACK_MIXED` (`fused_st_qsa_prep::run_batched`) is
/// bit-exact without updating the `>= 2048` QSA Lightning Indexer cache (`L5-A1` soundness guard).
pub const PACK_MIXED_IDX_SAFE_POS_LIMIT: usize = 2_048;

/// EWMA smoothing factor for online decode / prefill step-time tracking (`L5-A1`).
const ITL_EWMA_ALPHA: f64 = 0.25;

/// Maximum speculative verification pad width per stream (`VERIFY_PAD_MAX`).
pub const VERIFY_PAD_MAX: usize = 16;

/// EOS sentinel stored into `prev2` on boot and slot retirement.
pub const EOS_SENTINEL: u32 = 248_044;

/// Alternate EOS token sentinel.
pub const EOS_ALT: u32 = 248_046;

/// Modeled 5-stream plain decode aggregate throughput at 2K context (`tok/s`) for `RoundPriceModel::m7_2k_preset`.
pub const SEEDED_PLAIN_2K_AGG_TOK_S: f64 = 796.0;

/// Strong newtype for a device session/state slot index (`si`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(usize);

impl SlotId {
    /// Construct a validated [`SlotId`] below `max_slots` (capped at `32` so it fits `u32` live masks).
    pub fn new(raw: usize, max_slots: usize) -> Result<Self, PoolError> {
        if max_slots == 0 || max_slots > MAX_LIVE_MASK_SLOTS {
            return Err(PoolError::InvalidConfig(format!(
                "max_slots {max_slots} must be in 1..={MAX_LIVE_MASK_SLOTS}"
            )));
        }
        if raw >= max_slots {
            return Err(PoolError::SlotOutOfRange {
                slot: raw,
                max_slots,
            });
        }
        Ok(Self(raw))
    }

    pub const fn raw(self) -> usize {
        self.0
    }

    /// Under the `Slot = Row` invariant, each slot's pinned base row matches its index.
    pub const fn as_pinned_row(self) -> RowId {
        RowId(self.0)
    }

    /// Single-bit device live-bitmap mask for this slot.
    pub const fn mask_bit(self) -> u32 {
        1u32 << self.0
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slot#{}", self.0)
    }
}

/// Strong newtype for a batch activation row index inside `[0..TMAX)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RowId(usize);

impl RowId {
    pub fn new(raw: usize) -> Result<Self, PoolError> {
        if raw >= TMAX {
            return Err(PoolError::RowLimitExceeded {
                rows: raw + 1,
                tmax: TMAX,
            });
        }
        Ok(Self(raw))
    }

    pub const fn raw(self) -> usize {
        self.0
    }
}

impl fmt::Display for RowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "row#{}", self.0)
    }
}

/// Reason a slot entered retirement and requires full state zeroing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetireReason {
    Completed,
    Cancelled,
    PrefillOnlyZeroMaxTokens,
    EosReached,
}

/// Checklist of per-slot device/host buffers that must be zeroed before reuse (`V4 R9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ZeroingRequirements {
    pub gdn_state: bool,
    pub hist: bool,
    pub ple: bool,
    pub pos_reset: bool,
    pub prev2_eos: bool,
    pub kv_scales: bool,
}

impl ZeroingRequirements {
    /// Complete zeroing checklist required by M7/R9 before re-admitting a retired slot.
    pub const fn all() -> Self {
        Self {
            gdn_state: true,
            hist: true,
            ple: true,
            pos_reset: true,
            prev2_eos: true,
            kv_scales: true,
        }
    }

    pub const fn is_complete(&self) -> bool {
        self.gdn_state
            && self.hist
            && self.ple
            && self.pos_reset
            && self.prev2_eos
            && self.kv_scales
    }
}

/// Proof token attesting that a slot's mutable state was zeroed on device/host.
///
/// Can only be minted via [`ZeroReceipt::verify_and_mint`] when all M7 zeroing
/// invariants (`pos == 0`, `prev2 == [EOS_SENTINEL; 2]`, GDN/hist/PLE/KV-scales cleared)
/// hold for the matching slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroReceipt {
    slot: SlotId,
    pos_after: u32,
    prev2_after: [u32; 2],
    cleared: ZeroingRequirements,
}

impl ZeroReceipt {
    pub fn verify_and_mint(
        slot: SlotId,
        pos_after: u32,
        prev2_after: [u32; 2],
        cleared: ZeroingRequirements,
    ) -> Result<Self, PoolError> {
        if pos_after != 0 {
            return Err(PoolError::IncompleteZeroing {
                slot,
                detail: format!("pos_after must be 0, got {pos_after}"),
            });
        }
        if prev2_after != [EOS_SENTINEL, EOS_SENTINEL] {
            return Err(PoolError::IncompleteZeroing {
                slot,
                detail: format!(
                    "prev2_after must be [{EOS_SENTINEL}, {EOS_SENTINEL}], got {prev2_after:?}"
                ),
            });
        }
        if !cleared.is_complete() {
            return Err(PoolError::IncompleteZeroing {
                slot,
                detail: format!("missing zeroing flags: {cleared:?}"),
            });
        }
        Ok(Self {
            slot,
            pos_after,
            prev2_after,
            cleared,
        })
    }

    pub const fn slot(&self) -> SlotId {
        self.slot
    }

    pub const fn pos_after(&self) -> u32 {
        self.pos_after
    }

    pub const fn prev2_after(&self) -> [u32; 2] {
        self.prev2_after
    }

    pub const fn cleared(&self) -> ZeroingRequirements {
        self.cleared
    }
}

/// Linear handle to a zeroed slot ready for admission into the pool's free list.
#[derive(Debug, PartialEq, Eq)]
pub struct FreshSlot {
    id: SlotId,
}

impl FreshSlot {
    pub const fn id(&self) -> SlotId {
        self.id
    }
}

/// Linear handle to a retired slot that MUST pass [`DirtySlot::retire`] with a
/// valid [`ZeroReceipt`] before it can ever become a [`FreshSlot`].
#[derive(Debug, PartialEq, Eq)]
pub struct DirtySlot {
    id: SlotId,
    stream_id: u64,
    reason: RetireReason,
}

impl DirtySlot {
    pub const fn id(&self) -> SlotId {
        self.id
    }

    pub const fn stream_id(&self) -> u64 {
        self.stream_id
    }

    pub const fn reason(&self) -> RetireReason {
        self.reason
    }

    /// Consume the dirty slot and a matching [`ZeroReceipt`] to yield a clean [`FreshSlot`].
    pub fn retire(self, receipt: ZeroReceipt) -> Result<FreshSlot, (Self, PoolError)> {
        if receipt.slot != self.id {
            let err = PoolError::IncompleteZeroing {
                slot: self.id,
                detail: format!(
                    "zero receipt belongs to {} instead of {}",
                    receipt.slot, self.id
                ),
            };
            return Err((self, err));
        }
        Ok(FreshSlot { id: self.id })
    }
}

/// Boot-time isolation attestation verifying every slot started pre-zeroed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootIsolationCheck {
    pub slots_zeroed: usize,
    pub all_pos_zero: bool,
    pub all_prev2_eos: bool,
    pub all_kv_scales_zeroed: bool,
    pub all_state_buffers_zeroed: bool,
}

impl BootIsolationCheck {
    pub fn verified(slots_zeroed: usize) -> Self {
        Self {
            slots_zeroed,
            all_pos_zero: true,
            all_prev2_eos: true,
            all_kv_scales_zeroed: true,
            all_state_buffers_zeroed: true,
        }
    }

    pub const fn is_valid(&self, expected_slots: usize) -> bool {
        self.slots_zeroed == expected_slots
            && self.all_pos_zero
            && self.all_prev2_eos
            && self.all_kv_scales_zeroed
            && self.all_state_buffers_zeroed
    }
}

/// Sampling parameters uploaded to the pinned device bank per slot (`V4 R9`).
///
/// Stored out-of-band from the CUDA graph capture so graphs never re-capture when
/// `temperature`, `repetition_penalty`, `seed`, `top_k`, or `top_p` change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub top_k: u32,
    pub top_p: f32,
}

impl SamplingParams {
    pub const fn greedy(seed: u64) -> Self {
        Self {
            temperature: 0.0,
            repetition_penalty: 1.0,
            seed,
            top_k: 1,
            top_p: 1.0,
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy(0)
    }
}

/// Slot-indexed pinned sampling bank replacing graph immediate arguments.
#[derive(Debug, Clone)]
pub struct SamplingBank {
    entries: Vec<SamplingParams>,
}

impl SamplingBank {
    pub fn new(max_slots: usize) -> Self {
        Self {
            entries: vec![SamplingParams::default(); max_slots],
        }
    }

    pub fn write(&mut self, slot: SlotId, params: SamplingParams) -> Result<(), PoolError> {
        let max_slots = self.entries.len();
        let entry = self.entries.get_mut(slot.raw()).ok_or(PoolError::SlotOutOfRange {
            slot: slot.raw(),
            max_slots,
        })?;
        *entry = params;
        Ok(())
    }

    pub fn clear(&mut self, slot: SlotId) {
        if let Some(entry) = self.entries.get_mut(slot.raw()) {
            *entry = SamplingParams::default();
        }
    }

    pub fn read(&self, slot: SlotId) -> Option<SamplingParams> {
        self.entries.get(slot.raw()).copied()
    }

    pub fn slice(&self) -> &[SamplingParams] {
        &self.entries
    }
}

/// `(row_start, row_end, slot)` descriptor consumed by `decode_step_device`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedRowGroup {
    pub row_start: RowId,
    pub row_end: usize,
    pub slot: SlotId,
}

impl PinnedRowGroup {
    pub fn row_count(self) -> usize {
        self.row_end.saturating_sub(self.row_start.raw())
    }

    /// Raw tuple matching `native_engine::decode_step_device`'s `groups` argument.
    pub fn to_raw(self) -> (usize, usize, usize) {
        (self.row_start.raw(), self.row_end, self.slot.raw())
    }
}

/// Build strict `Slot = Row` identity groups `(i, i + 1, i)` for `0..row_span` without heap allocation.
pub fn pinned_identity_groups(
    row_span: usize,
    max_slots: usize,
) -> Result<InlineList<PinnedRowGroup, TMAX>, PoolError> {
    if row_span > max_slots || row_span > MAX_LIVE_MASK_SLOTS {
        return Err(PoolError::RowLimitExceeded {
            rows: row_span,
            tmax: max_slots.min(MAX_LIVE_MASK_SLOTS),
        });
    }
    let mut out = InlineList::new();
    for i in 0..row_span {
        let slot = SlotId::new(i, max_slots)?;
        out.try_push(PinnedRowGroup {
            row_start: slot.as_pinned_row(),
            row_end: i + 1,
            slot,
        })
        .map_err(|_| PoolError::RowLimitExceeded {
            rows: out.len() + 1,
            tmax: TMAX,
        })?;
    }
    Ok(out)
}

/// M7 CUDA graph cache key (`V4 R9`): keyed strictly by `(n_rows, pad)`.
///
/// Intentionally omits session IDs, slot tuples, `live_bitmap`, and sampling params
/// because slot identities stay pinned and sampling params reside in [`SamplingBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecodeGraphKey {
    pub n_rows: usize,
    pub pad: usize,
}

impl DecodeGraphKey {
    pub fn new(n_rows: usize, pad: usize) -> Result<Self, PoolError> {
        validate_row_and_expert_budget(n_rows)?;
        Ok(Self { n_rows, pad })
    }

    /// Derive key from an assembled batch row plan; ignores session/sampling metadata.
    pub fn from_groups(groups: &[PinnedRowGroup], pad: usize) -> Result<Self, PoolError> {
        let n_rows = groups.iter().map(|g| g.row_count()).sum();
        Self::new(n_rows, pad)
    }
}

/// Origin of speculative verification rows in a decode round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecOrigin {
    /// Baseline 1-row-per-stream decode (`extra_rows == 0`, `draft_ms == 0.0`).
    AnchorOnly,
    /// S2 n-gram / prompt-lookup match (`draft_ms == 0.0`, exempt from `N >= 2` shutoff).
    LookupOnly,
    /// DFlash 2 parallel block drafting (single fast parallel pass, high acceptance yield).
    DFlash2,
}

/// Cluster-wide speculative policy mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecPolicyMode {
    /// Two-tier pricing ON for the origins with fused legs (`LookupOnly` and `DFlash2`).
    S1Default,
}

/// Reason speculative rows were disabled or clamped for a candidate or round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecDisableReason {
    /// Two-tier pricing predicts lower throughput than plain decode.
    PricingNegativeGain,
    /// Adding extra rows would exceed `TMAX` (`64`) or `GMAX` (`640`).
    RowBudgetExhausted,
    /// `max_tokens == 1` or remaining token budget fits anchor only.
    RemainingBudgetIsOne,
}

/// Candidate speculative extension submitted for one active decoding slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundSpecProposal {
    pub slot: SlotId,
    pub origin: SpecOrigin,
    /// Number of verify rows *beyond* the stream's 1 anchor row (`k`).
    pub extra_rows: usize,
    /// Expected tokens accepted on this step including the anchor bonus (`>= 1.0`, `<= 1.0 + extra_rows`).
    pub expected_accepted: f64,
    /// Drafter overhead in milliseconds (`0.0` for `AnchorOnly` / `LookupOnly`).
    pub draft_ms: f64,
}

impl RoundSpecProposal {
    pub fn anchor_only(slot: SlotId) -> Self {
        Self {
            slot,
            origin: SpecOrigin::AnchorOnly,
            extra_rows: 0,
            expected_accepted: 1.0,
            draft_ms: 0.0,
        }
    }

    pub fn dflash2(
        slot: SlotId,
        extra_rows: usize,
        expected_accepted: f64,
        draft_ms: f64,
    ) -> Self {
        Self {
            slot,
            origin: SpecOrigin::DFlash2,
            extra_rows,
            expected_accepted,
            draft_ms,
        }
    }
}

/// Mia `0009` / M7 two-tier round pricing model: `round_ms(N, R) = C(N) + row_ms * (R - N)`.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundPriceModel {
    base_ms: [f64; TMAX + 1],
    row_ms: f64,
    alpha: f64,
    observations: u64,
}

impl RoundPriceModel {
    /// Construct from per-`N` base latencies (`base_ms[n]` for `n = 1..=base_ms.len()`) and marginal `row_ms`.
    pub fn new(base_for_streams: &[f64], row_ms: f64) -> Result<Self, PoolError> {
        if base_for_streams.is_empty() || base_for_streams.len() > TMAX {
            return Err(PoolError::InvalidConfig(format!(
                "base_for_streams len {} must be in 1..={TMAX}",
                base_for_streams.len()
            )));
        }
        if !row_ms.is_finite() || row_ms < 0.0 {
            return Err(PoolError::InvalidConfig(format!(
                "row_ms must be finite and >= 0, got {row_ms}"
            )));
        }
        let mut base_ms = [0.0_f64; TMAX + 1];
        for (idx, &v) in base_for_streams.iter().enumerate() {
            if !v.is_finite() || v <= 0.0 {
                return Err(PoolError::InvalidConfig(format!(
                    "base latency C({}) must be finite and > 0, got {v}",
                    idx + 1
                )));
            }
            base_ms[idx + 1] = v;
        }
        let last = *base_for_streams.last().unwrap_or(&1.0);
        for v in base_ms.iter_mut().skip(base_for_streams.len() + 1) {
            *v = last;
        }
        Ok(Self {
            base_ms,
            row_ms,
            alpha: 0.2,
            observations: 0,
        })
    }

    /// Modeled 2K baseline matching M7 (`N = 5` plain = `796 tok/s`, MTP `k = 3` = `726 tok/s`).
    ///
    /// - `C(5) = 5000.0 / 796.0 ≈ 6.2814 ms` (`5` tokens in `6.2814 ms` => `796.0 tok/s`).
    /// - Linear interpolation across `N = 1..=5` (`C(1) = 4.65 ms`, `C(5) = 6.2814 ms`)
    ///   with marginal extra-row cost `row_ms = 0.275 ms`.
    pub fn m7_2k_preset() -> Self {
        let c5 = 5000.0 / SEEDED_PLAIN_2K_AGG_TOK_S; // ~6.281407 ms
        let bases = [4.65, 5.05, 5.45, 5.86, c5];
        Self {
            base_ms: Self::expand_bases(&bases),
            row_ms: 0.275,
            alpha: 0.2,
            observations: 0,
        }
    }

    fn expand_bases(bases: &[f64]) -> [f64; TMAX + 1] {
        let mut out = [0.0_f64; TMAX + 1];
        for (i, &v) in bases.iter().enumerate() {
            if i < TMAX {
                out[i + 1] = v;
            }
        }
        let last = bases.last().copied().unwrap_or(1.0);
        for slot in out.iter_mut().skip(bases.len() + 1) {
            *slot = last;
        }
        out
    }

    /// Base plain-round latency `C(N)` in milliseconds (`0.0` when `N == 0`).
    pub fn base_round_ms(&self, active_streams: usize) -> f64 {
        if active_streams == 0 {
            0.0
        } else {
            self.base_ms[active_streams.min(TMAX)]
        }
    }

    pub const fn marginal_row_ms(&self) -> f64 {
        self.row_ms
    }

    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Two-tier round time `round_ms(N, R) = C(N) + row_ms * (R - N)`.
    ///
    /// Matches Mia `0009` where the first `N = min(streams, rows)` rows pay base round
    /// latency `C(N)` and any verify rows `R - N` pay marginal `row_ms` each.
    pub fn round_ms(&self, active_streams: usize, total_rows: usize) -> f64 {
        if active_streams == 0 || total_rows == 0 {
            return 0.0;
        }
        let n = active_streams.min(total_rows);
        let extra = total_rows.saturating_sub(n);
        self.base_round_ms(n) + self.row_ms * (extra as f64)
    }

    /// Expected tokens per second (`tok/s`) given `expected_tokens`, `(N, R)`, and `draft_ms`.
    pub fn predicted_tok_s(
        &self,
        active_streams: usize,
        total_rows: usize,
        expected_tokens: f64,
        draft_ms: f64,
    ) -> f64 {
        let step_ms = self.round_ms(active_streams, total_rows) + draft_ms.max(0.0);
        if step_ms <= 0.0 || expected_tokens <= 0.0 {
            return 0.0;
        }
        expected_tokens * 1000.0 / step_ms
    }

    /// Baseline plain throughput (`R == N`, `expected_tokens == N`, `draft_ms == 0.0`).
    pub fn plain_tok_s(&self, active_streams: usize) -> f64 {
        if active_streams == 0 {
            return 0.0;
        }
        self.predicted_tok_s(active_streams, active_streams, active_streams as f64, 0.0)
    }

    /// Online EWMA calibration from an executed decode round (`R == N` updates `C(N)`, `R > N` updates `row_ms`).
    pub fn record_observation(
        &mut self,
        active_streams: usize,
        total_rows: usize,
        measured_round_ms: f64,
    ) {
        if active_streams == 0 || !measured_round_ms.is_finite() || measured_round_ms <= 0.0 {
            return;
        }
        let n = active_streams.min(TMAX);
        self.observations = self.observations.saturating_add(1);
        if total_rows <= n {
            self.base_ms[n] = (1.0 - self.alpha) * self.base_ms[n] + self.alpha * measured_round_ms;
            return;
        }
        let extra = (total_rows - n) as f64;
        let marginal = ((measured_round_ms - self.base_ms[n]) / extra).max(0.0);
        self.row_ms = (1.0 - self.alpha) * self.row_ms + self.alpha * marginal;
    }
}

/// Decision emitted by [`RoundSpecPolicy`] for one decode round.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecRoundDecision {
    pub policy_mode: SpecPolicyMode,
    pub active_streams: usize,
    pub accepted_extra_rows: InlineList<(SlotId, SpecOrigin, usize), TMAX>,
    pub disabled_reasons: InlineList<(SlotId, SpecDisableReason), TMAX>,
    pub total_rows: usize,
    pub total_draft_ms: f64,
    pub expected_tokens: f64,
    pub predicted_round_ms: f64,
    pub predicted_tok_s: f64,
    pub plain_tok_s: f64,
}

/// Enforces M7 speculative selection rules over [`RoundPriceModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundSpecPolicy {
    pub mode: SpecPolicyMode,
}

impl Default for RoundSpecPolicy {
    fn default() -> Self {
        Self {
            mode: SpecPolicyMode::S1Default,
        }
    }
}

impl RoundSpecPolicy {
    /// Evaluate which candidate speculative extensions run on this round.
    ///
    /// Rules:
    /// - `SpecOrigin::LookupOnly` (`draft_ms` forced `0.0`) and `SpecOrigin::DFlash2` are
    ///   eligible at any `active_streams >= 1` when they improve predicted `tok/s` within
    ///   `TMAX`/`GMAX`.
    /// - Total round rows `R = active_streams + sum(extra_rows)` never exceed `max_rows_cap`
    ///   (`min(TMAX, GMAX / EXPERTS_PER_TOKEN)` = `64`).
    pub fn decide(
        &self,
        price: &RoundPriceModel,
        active_streams: usize,
        row_span: usize,
        proposals: &[RoundSpecProposal],
    ) -> Result<SpecRoundDecision, PoolError> {
        let max_rows = TMAX.min(GMAX / EXPERTS_PER_TOKEN);
        if row_span > max_rows {
            return Err(PoolError::RowLimitExceeded {
                rows: row_span,
                tmax: max_rows,
            });
        }
        let plain_tok_s = price.plain_tok_s(active_streams);
        let mut remaining_row_budget = max_rows.saturating_sub(row_span);

        let mut accepted_extra_rows = InlineList::new();
        let mut disabled_reasons = InlineList::new();
        let mut total_extra = 0usize;
        let mut total_draft_ms = 0.0_f64;
        let mut expected_tokens = active_streams as f64;

        // Evaluate profitable LookupOnly candidates first because they have 0 draft cost.
        let mut ordered: InlineList<&RoundSpecProposal, TMAX> = InlineList::new();
        for p in proposals
            .iter()
            .filter(|p| p.origin != SpecOrigin::AnchorOnly && p.extra_rows > 0)
        {
            ordered.try_push(p).map_err(|_| PoolError::RowLimitExceeded {
                rows: ordered.len() + 1,
                tmax: TMAX,
            })?;
        }
        ordered.as_mut_slice().sort_by(|a, b| {
            let a_lookup = matches!(a.origin, SpecOrigin::LookupOnly);
            let b_lookup = matches!(b.origin, SpecOrigin::LookupOnly);
            b_lookup.cmp(&a_lookup).then_with(|| {
                let gain_a = (a.expected_accepted - 1.0) / (a.extra_rows as f64);
                let gain_b = (b.expected_accepted - 1.0) / (b.extra_rows as f64);
                gain_b
                    .partial_cmp(&gain_a)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });

        for &prop in ordered.as_slice() {
            match prop.origin {
                SpecOrigin::AnchorOnly => {}
                SpecOrigin::LookupOnly | SpecOrigin::DFlash2 => {
                    if !prop.expected_accepted.is_finite() || !prop.draft_ms.is_finite() {
                        disabled_reasons
                            .try_push((prop.slot, SpecDisableReason::PricingNegativeGain))
                            .map_err(|_| PoolError::RowLimitExceeded {
                                rows: disabled_reasons.len() + 1,
                                tmax: TMAX,
                            })?;
                        continue;
                    }
                    if remaining_row_budget == 0 {
                        disabled_reasons
                            .try_push((prop.slot, SpecDisableReason::RowBudgetExhausted))
                            .map_err(|_| PoolError::RowLimitExceeded {
                                rows: disabled_reasons.len() + 1,
                                tmax: TMAX,
                            })?;
                        continue;
                    }
                    let capped_extra = prop.extra_rows.min(remaining_row_budget).min(VERIFY_PAD_MAX);
                    let scale = capped_extra as f64 / prop.extra_rows as f64;
                    let gain_tokens = (prop.expected_accepted - 1.0).max(0.0) * scale;
                    let draft_cost = if matches!(prop.origin, SpecOrigin::DFlash2) {
                        prop.draft_ms.max(0.0)
                    } else {
                        0.0
                    };

                    let cur_rows = row_span + total_extra;
                    let cur_tok_s = price.predicted_tok_s(
                        active_streams,
                        cur_rows,
                        expected_tokens,
                        total_draft_ms,
                    );
                    let next_rows = cur_rows + capped_extra;
                    let next_tok_s = price.predicted_tok_s(
                        active_streams,
                        next_rows,
                        expected_tokens + gain_tokens,
                        total_draft_ms + draft_cost,
                    );
                    let allow = next_tok_s > cur_tok_s.max(plain_tok_s);

                    if allow {
                        accepted_extra_rows
                            .try_push((prop.slot, prop.origin, capped_extra))
                            .map_err(|_| PoolError::RowLimitExceeded {
                                rows: accepted_extra_rows.len() + 1,
                                tmax: TMAX,
                            })?;
                        total_extra += capped_extra;
                        remaining_row_budget -= capped_extra;
                        total_draft_ms += draft_cost;
                        expected_tokens += gain_tokens;
                    } else {
                        disabled_reasons
                            .try_push((prop.slot, SpecDisableReason::PricingNegativeGain))
                            .map_err(|_| PoolError::RowLimitExceeded {
                                rows: disabled_reasons.len() + 1,
                                tmax: TMAX,
                            })?;
                    }
                }
            }
        }

        let total_rows = row_span + total_extra;
        let predicted_round_ms = price.round_ms(active_streams, total_rows);
        let predicted_tok_s =
            price.predicted_tok_s(active_streams, total_rows, expected_tokens, total_draft_ms);

        Ok(SpecRoundDecision {
            policy_mode: self.mode,
            active_streams,
            accepted_extra_rows,
            disabled_reasons,
            total_rows,
            total_draft_ms,
            expected_tokens,
            predicted_round_ms,
            predicted_tok_s,
            plain_tok_s,
        })
    }
}

/// Submission metadata for admitting a stream into [`SessionPool`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamSubmission {
    pub stream_id: u64,
    pub prompt_len: usize,
    pub max_tokens: u64,
    pub sampling: SamplingParams,
}

/// Lifecycle phase of a slot in [`SessionPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPhase {
    Free,
    /// Async Tier-L2 prefix restore in flight on `h2d_stream`; sibling slots keep stepping
    /// on `compute_stream` with `0 ms` ITL stall until [`SessionPool::complete_restore`] runs.
    Restoring,
    Prefill,
    Decode,
    Retiring(RetireReason),
}

#[derive(Debug)]
struct SlotRecord {
    stream_id: Option<u64>,
    prompt_len: usize,
    prefilled: usize,
    generated: u64,
    max_tokens: u64,
    pos: usize,
    restoring: bool,
    cache_hit_fast_lane: bool,
    zero_in_flight: bool,
    prefill_wait_rounds: u32,
    cancel_requested: bool,
    pending_retire: Option<RetireReason>,
    dirty: Option<DirtySlot>,
    fresh: Option<FreshSlot>,
    next_proposal: Option<RoundSpecProposal>,
    pinned_recovery_point: Option<u64>,
}

/// Piggyback prefill tail descriptor eligible for single-pass `BATCH_MODE_PACK_MIXED` execution
/// alongside `m_dec` active decode rows (`1 <= chunk_len <= BATCH_DECODE_MAX - m_dec`, `L5-A1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedMixedPrefillTail {
    pub slot: SlotId,
    pub stream_id: u64,
    pub offset: usize,
    pub chunk_len: usize,
    pub is_final_chunk: bool,
}

/// Plan describing a single decode round assembled by [`SessionPool::plan_next_step`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeRoundPlan {
    pub active_streams: usize,
    /// Number of pinned slots spanned (`highest_decoding_slot + 1`, or `row_span`).
    pub row_span: usize,
    /// Total rows including speculative extensions (`<= TMAX = 64`).
    pub total_rows: usize,
    /// Bit `i` is set iff slot `i` is decoding live on this round (dead/prefill rows masked out).
    pub live_bitmap: u32,
    pub groups: InlineList<PinnedRowGroup, TMAX>,
    pub graph_key: DecodeGraphKey,
    pub spec_decision: SpecRoundDecision,
}

/// Single schedulable unit of work produced by [`SessionPool::plan_next_step`].
///
/// Every variant bounds execution to one chunk (`<= prefill_chunk_max`), one decode round
/// (`R <= 64`, or batched `M <= 16` via [`ScheduledStep::BatchDecode`]), or one slot zeroing
/// op, so cancellation checks run at every chunk/round boundary.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ScheduledStep {
    ZeroSlot {
        slot: SlotId,
        stream_id: u64,
        reason: RetireReason,
        requirements: ZeroingRequirements,
    },
    PrefillChunk {
        slot: SlotId,
        stream_id: u64,
        offset: usize,
        chunk_len: usize,
        is_final_chunk: bool,
    },
    DecodeRound(DecodeRoundPlan),
    /// Multi-agent batched decode round (`MULTISESS_BATCH_ABI_CONTRACT.md` §3.1): sorted ascending
    /// active decoding [`SlotId`]s (`1..=max_slots`), with the full [`DecodeRoundPlan`] cached in
    /// [`SessionPool::last_decode_round_plan`]. Emitted when [`SessionPool::set_batch_decode_enabled`]
    /// is armed.
    BatchDecode(Vec<SlotId>),
    Idle,
}

/// M7 slot table and chunked round scheduler enforcing `Slot = Row` isolation,
/// `(n_rows, pad)` graph-key invariance, S1 round pricing, and chunk/round-boundary
/// cancel latency.
pub struct SessionPool {
    max_slots: usize,
    slot_capacity: usize,
    prefill_chunk_max: usize,
    decode_pad_quantum: usize,
    slots: Vec<SlotRecord>,
    free_queue: VecDeque<SlotId>,
    sampling_bank: SamplingBank,
    spec_policy: RoundSpecPolicy,
    batch_decode_enabled: bool,
    last_decode_plan: Option<DecodeRoundPlan>,
    last_was_prefill: bool,
    rounds_executed: u64,
    prefill_chunks_executed: u64,
    sla_itl_ms: f64,
    itl_min_prefill_chunk: usize,
    ewma_decode_ms: f64,
    ewma_prefill_ms_per_tok: f64,
    itl_chunk_budget_enabled: bool,
    deadline_pacing_enabled: bool,
    accum_prefill_ms_since_decode: f64,
    prefix_cache: HybridPrefixCache,
}

impl SessionPool {
    /// Construct a slot table verified with a boot-zeroed isolation check.
    pub fn new(
        max_slots: usize,
        slot_capacity: usize,
        boot_check: BootIsolationCheck,
        spec_policy: RoundSpecPolicy,
    ) -> Result<Self, PoolError> {
        if max_slots == 0 || max_slots > MAX_LIVE_MASK_SLOTS {
            return Err(PoolError::InvalidConfig(format!(
                "max_slots {max_slots} must be in 1..={MAX_LIVE_MASK_SLOTS}"
            )));
        }
        if slot_capacity == 0 || slot_capacity > aks_core::yarn::MAX_CONTEXT_LEN as usize {
            return Err(PoolError::InvalidConfig(format!(
                "slot_capacity {slot_capacity} must be in 1..={}",
                aks_core::yarn::MAX_CONTEXT_LEN
            )));
        }
        if !boot_check.is_valid(max_slots) {
            return Err(PoolError::InvalidConfig(format!(
                "boot isolation check failed for {max_slots} slots: {boot_check:?}"
            )));
        }
        let mut slots = Vec::with_capacity(max_slots);
        let mut free_queue = VecDeque::with_capacity(max_slots);
        for i in 0..max_slots {
            let id = SlotId::new(i, max_slots)?;
            free_queue.push_back(id);
            slots.push(SlotRecord {
                stream_id: None,
                prompt_len: 0,
                prefilled: 0,
                generated: 0,
                max_tokens: 0,
                pos: 0,
                restoring: false,
                cache_hit_fast_lane: false,
                zero_in_flight: false,
                prefill_wait_rounds: 0,
                cancel_requested: false,
                pending_retire: None,
                dirty: None,
                fresh: Some(FreshSlot { id }),
                next_proposal: None,
                pinned_recovery_point: None,
            });
        }
        Ok(Self {
            max_slots,
            slot_capacity,
            prefill_chunk_max: PREFILL_CHUNK_WIDE_MAX,
            decode_pad_quantum: 1,
            slots,
            free_queue,
            sampling_bank: SamplingBank::new(max_slots),
            spec_policy,
            batch_decode_enabled: false,
            last_decode_plan: None,
            last_was_prefill: false,
            rounds_executed: 0,
            prefill_chunks_executed: 0,
            sla_itl_ms: DEFAULT_SLA_ITL_MS,
            itl_min_prefill_chunk: ITL_MIN_PREFILL_CHUNK,
            ewma_decode_ms: DEFAULT_EWMA_DECODE_MS,
            ewma_prefill_ms_per_tok: DEFAULT_EWMA_PREFILL_MS_PER_TOK,
            itl_chunk_budget_enabled: true,
            deadline_pacing_enabled: false,
            accum_prefill_ms_since_decode: 0.0,
            prefix_cache: HybridPrefixCache::for_agents5_262k(
                0,
                aks_core::capacity::DEFAULT_PREFIX_CACHE_HOST_BYTES,
            ),
        })
    }

    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub const fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    pub const fn prefill_chunk_max(&self) -> usize {
        self.prefill_chunk_max
    }

    /// Set the Wide-`W` prefill chunk width (`1..=PREFILL_CHUNK_WIDE_MAX` = `2048`) when
    /// Wide-`W` Blackwell Tensor Core prefill is armed (`WIDE_W_ABI_CONTRACT.md` §1.1,
    /// `MULTISESS_BATCH_ABI_CONTRACT.md` §3.1). Automatically enables L5-A1 ITL-bounded
    /// dynamic chunk budgeting when `chunk_max > PREFILL_CHUNK_MAX` (active ONLY when
    /// `M_dec > 0`; `M_dec == 0` always preserves full `chunk_max`).
    pub fn set_wide_prefill_chunk_max(&mut self, chunk_max: usize) -> Result<(), PoolError> {
        if chunk_max == 0 || chunk_max > PREFILL_CHUNK_WIDE_MAX {
            return Err(PoolError::InvalidConfig(format!(
                "wide prefill_chunk_max {chunk_max} must be in 1..={PREFILL_CHUNK_WIDE_MAX}"
            )));
        }
        self.prefill_chunk_max = chunk_max;
        self.itl_chunk_budget_enabled = chunk_max > PREFILL_CHUNK_MAX;
        Ok(())
    }

    /// Enable or disable L5-A1 ITL-bounded dynamic prefill chunk sizing when `M_dec > 0`.
    /// When `M_dec == 0`, prefill ALWAYS runs at full `prefill_chunk_max` regardless of this flag.
    pub fn set_itl_chunk_budget_enabled(&mut self, on: bool) {
        self.itl_chunk_budget_enabled = on;
    }

    pub const fn itl_chunk_budget_enabled(&self) -> bool {
        self.itl_chunk_budget_enabled
    }

    /// Configure the concurrent decode ITL SLA target in milliseconds (`L5-A1`, default `20.0 ms`).
    pub fn set_sla_itl_ms(&mut self, sla_ms: f64) -> Result<(), PoolError> {
        if !sla_ms.is_finite() || sla_ms <= 0.0 {
            return Err(PoolError::InvalidConfig(format!(
                "sla_itl_ms must be finite and > 0.0, got {sla_ms}"
            )));
        }
        self.sla_itl_ms = sla_ms;
        Ok(())
    }

    pub const fn sla_itl_ms(&self) -> f64 {
        self.sla_itl_ms
    }

    /// Configure the minimum dynamic prefill chunk floor when concurrent decode streams are active
    /// (`Stage-7E`, power-of-two `BM=64` tile in `ITL_MIN_PREFILL_CHUNK..=PREFILL_CHUNK_WIDE_MAX`).
    /// Setting this to [`ITL_WIDE_MIN_PREFILL_CHUNK`] (`512`) under Wide-`W` serving prevents the
    /// 64-token weight-load death spiral while still aligning cleanly to 512-token KV pages.
    pub fn set_itl_min_prefill_chunk(&mut self, min_chunk: usize) -> Result<(), PoolError> {
        if !(ITL_MIN_PREFILL_CHUNK..=PREFILL_CHUNK_WIDE_MAX).contains(&min_chunk)
            || !min_chunk.is_power_of_two()
        {
            return Err(PoolError::InvalidConfig(format!(
                "itl_min_prefill_chunk {min_chunk} must be a power of two in \
                 {ITL_MIN_PREFILL_CHUNK}..={PREFILL_CHUNK_WIDE_MAX}"
            )));
        }
        self.itl_min_prefill_chunk = min_chunk;
        Ok(())
    }

    pub const fn itl_min_prefill_chunk(&self) -> usize {
        self.itl_min_prefill_chunk
    }

    pub const fn ewma_decode_ms(&self) -> f64 {
        self.ewma_decode_ms
    }

    pub const fn ewma_prefill_ms_per_tok(&self) -> f64 {
        self.ewma_prefill_ms_per_tok
    }

    /// Enable or disable L5-B4 deterministic EWMA ITL-deadline consecutive prefill pacing
    /// (defaults to `false` to preserve strict 1:1 alternation for legacy callers/tests).
    pub fn set_itl_deadline_pacing(&mut self, on: bool) {
        self.deadline_pacing_enabled = on;
        if !on {
            self.accum_prefill_ms_since_decode = 0.0;
        }
    }

    pub const fn itl_deadline_pacing_enabled(&self) -> bool {
        self.deadline_pacing_enabled
    }

    /// Update the online EWMA decode round latency (`ms`) from an executed `BatchDecode` / `DecodeRound` (`L5-A1`).
    pub fn record_decode_timing_ms(&mut self, elapsed_ms: f64) {
        if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.ewma_decode_ms =
                (1.0 - ITL_EWMA_ALPHA) * self.ewma_decode_ms + ITL_EWMA_ALPHA * elapsed_ms;
        }
    }

    /// Update the online EWMA prefill per-token latency (`ms/tok`) from an executed `PrefillChunk` (`L5-A1`).
    /// Ignores sub-tile prompt tails (`tokens < ITL_MIN_PREFILL_CHUNK`) whose latency is dominated
    /// by the fixed model-weight read floor so short tails cannot poison the concurrent chunk EWMA.
    pub fn record_prefill_timing_ms(&mut self, tokens: usize, elapsed_ms: f64) {
        if tokens >= ITL_MIN_PREFILL_CHUNK && elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            let ms_per_tok = elapsed_ms / tokens as f64;
            self.ewma_prefill_ms_per_tok = (1.0 - ITL_EWMA_ALPHA) * self.ewma_prefill_ms_per_tok
                + ITL_EWMA_ALPHA * ms_per_tok;
        }
    }

    /// Compute the current ITL-bounded dynamic chunk ceiling for `m_dec` active decode streams
    /// starting at prompt position `offset` (`L5-A1` / `Stage-7E`).
    ///
    /// Guarantees:
    /// - When `m_dec == 0`: ALWAYS returns `self.prefill_chunk_max` (`W=2048`, zero single-stream regression).
    /// - When `m_dec > 0` and ITL budgeting is armed: snaps down to a power-of-two `BM=64` tile
    ///   in `[itl_min_prefill_chunk, prefill_chunk_max]` fitting `(sla_itl_ms - ewma_decode_ms).max(4.0)`
    ///   and never steps across a `512`-token KV page boundary on mid-page resumes.
    pub fn effective_prefill_chunk_for(&self, offset: usize, remaining: usize, m_dec: usize) -> usize {
        if remaining == 0 {
            return 0;
        }
        let min_floor = ITL_MIN_PREFILL_CHUNK.min(self.prefill_chunk_max);
        let min_chunk = self
            .itl_min_prefill_chunk
            .clamp(min_floor, self.prefill_chunk_max);
        if m_dec == 0
            || !self.itl_chunk_budget_enabled
            || self.prefill_chunk_max <= min_chunk
        {
            return remaining.min(self.prefill_chunk_max);
        }
        let avail_ms = (self.sla_itl_ms - self.ewma_decode_ms).max(4.0);
        let ms_per_tok = self.ewma_prefill_ms_per_tok.max(1e-4);
        let raw_w = (avail_ms / ms_per_tok).floor() as usize;
        let clamped = raw_w.clamp(min_chunk, self.prefill_chunk_max);
        // Snap down to a power-of-two BM=64 tile (`>= min_chunk`) so every chunk
        // cleanly tiles 512-token KV pages and 1024-token prefix checkpoints.
        let mut w_dyn = ITL_MIN_PREFILL_CHUNK;
        while w_dyn.saturating_mul(2) <= clamped {
            w_dyn *= 2;
        }
        if w_dyn < min_chunk {
            w_dyn = min_chunk;
        }
        // If resuming mid-page (`offset % 512 != 0`), stop cleanly on the next 512-token KV page
        // boundary instead of stepping past it.
        let page_mod = offset % crate::KV_PAGE_TOKENS;
        if page_mod != 0 {
            let rem_in_page = crate::KV_PAGE_TOKENS - page_mod;
            if w_dyn > rem_in_page {
                w_dyn = rem_in_page;
            }
        }
        remaining.min(w_dyn.max(1))
    }

    /// Inspect the current dynamic prefill chunk budget (assuming page-aligned `offset = 0`).
    pub fn effective_prefill_chunk_budget(&self) -> usize {
        let m_dec = self.decoding_stream_count();
        self.effective_prefill_chunk_for(0, self.prefill_chunk_max, m_dec)
    }

    /// Select a short prefill tail eligible to piggyback onto a single-pass `BATCH_MODE_PACK_MIXED`
    /// `fused_batch_decode` launch alongside `m_dec` active decode rows (`1 <= k <= 16 - m_dec`, `L5-A1`).
    ///
    /// When `allow_long_ctx_indexer == false`, enforces the `prompt_len <= 2048` soundness guard
    /// because `fused_st_qsa_prep::run_batched` does not emit `d_idx_k_cache`/`d_idx_tail_state`.
    pub fn plan_packed_mixed_candidate(
        &self,
        m_dec: usize,
        allow_long_ctx_indexer: bool,
    ) -> Option<PackedMixedPrefillTail> {
        if m_dec == 0 || m_dec >= BATCH_DECODE_MAX {
            return None;
        }
        let avail_rows = BATCH_DECODE_MAX - m_dec;
        let mut best: Option<(usize, usize)> = None; // (slot_idx, remaining)
        for idx in 0..self.max_slots {
            if self.slot_phase(idx) != SlotPhase::Prefill {
                continue;
            }
            let rec = &self.slots[idx];
            let remaining = rec.prompt_len.saturating_sub(rec.prefilled);
            if remaining == 0 || remaining > avail_rows {
                continue;
            }
            if !allow_long_ctx_indexer && rec.prompt_len > PACK_MIXED_IDX_SAFE_POS_LIMIT {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_idx, best_rem)) => {
                    remaining < best_rem || (remaining == best_rem && idx < best_idx)
                }
            };
            if better {
                best = Some((idx, remaining));
            }
        }
        let (idx, remaining) = best?;
        let rec = &self.slots[idx];
        Some(PackedMixedPrefillTail {
            slot: SlotId(idx),
            stream_id: rec.stream_id?,
            offset: rec.prefilled,
            chunk_len: remaining,
            is_final_chunk: rec.prefilled + remaining >= rec.prompt_len,
        })
    }

    /// Return `2..=BATCH_DECODE_MAX` ready slots for coalesced final-token (`token0`) seed
    /// execution when `decoding_stream_count() == 0`, every active `SlotPhase::Prefill` slot
    /// has `remaining == 1` (`prefilled + 1 == prompt_len`), and none still has `remaining > 1`.
    pub fn plan_coalesced_final_prefill_seeds(&self) -> Vec<SlotId> {
        if self.decoding_stream_count() != 0 {
            return Vec::new();
        }
        let mut ready = Vec::new();
        for idx in 0..self.max_slots {
            if self.slot_phase(idx) == SlotPhase::Prefill {
                let rec = &self.slots[idx];
                let remaining = rec.prompt_len.saturating_sub(rec.prefilled);
                if remaining > 1 {
                    return Vec::new();
                }
                if remaining == 1 && ready.len() < BATCH_DECODE_MAX {
                    ready.push(SlotId(idx));
                }
            }
        }
        if ready.len() >= 2 {
            ready
        } else {
            Vec::new()
        }
    }

    /// Mark a retiring slot as having an asynchronous GPU `ZeroSlot` clear in flight on a utility
    /// stream (`L5-B1`), so `plan_next_step` skips re-emitting `ZeroSlot` and lets sibling agents
    /// keep decoding/prefilling with `0 ms` stall until `complete_zeroed(receipt)` finishes it.
    pub fn begin_async_zero(&mut self, slot: SlotId) -> Result<(), PoolError> {
        let idx = slot.raw();
        let rec = self.slots.get_mut(idx).ok_or(PoolError::SlotOutOfRange {
            slot: idx,
            max_slots: self.max_slots,
        })?;
        if rec.pending_retire.is_none() || rec.dirty.is_none() {
            return Err(PoolError::SlotNotDirty(slot));
        }
        rec.zero_in_flight = true;
        Ok(())
    }

    /// Whether `slot` currently has an asynchronous `ZeroSlot` clear in flight (`L5-B1`).
    pub fn is_zero_in_flight(&self, slot: SlotId) -> bool {
        self.slots
            .get(slot.raw())
            .is_some_and(|rec| rec.zero_in_flight)
    }

    /// Clear `zero_in_flight` if an asynchronous `ZeroSlot` GPU clear failed or was aborted so
    /// `plan_next_step` re-emits `ScheduledStep::ZeroSlot` synchronously instead of leaking the slot.
    pub fn abort_async_zero(&mut self, slot: SlotId) -> Result<(), PoolError> {
        let idx = slot.raw();
        let rec = self.slots.get_mut(idx).ok_or(PoolError::SlotOutOfRange {
            slot: idx,
            max_slots: self.max_slots,
        })?;
        if rec.pending_retire.is_none() || rec.dirty.is_none() {
            return Err(PoolError::SlotNotDirty(slot));
        }
        rec.zero_in_flight = false;
        Ok(())
    }

    /// Enable or disable [`ScheduledStep::BatchDecode`] emission from [`SessionPool::plan_next_step`].
    /// Defaults to `false` so existing `DecodeRound` callers and unit tests stay unchanged.
    pub fn set_batch_decode_enabled(&mut self, on: bool) {
        self.batch_decode_enabled = on;
    }

    pub const fn batch_decode_enabled(&self) -> bool {
        self.batch_decode_enabled
    }

    /// Most recently computed [`DecodeRoundPlan`] (populated for both `DecodeRound` and `BatchDecode`).
    pub fn last_decode_round_plan(&self) -> Option<&DecodeRoundPlan> {
        self.last_decode_plan.as_ref()
    }

    /// Read the active sampling parameters for `slot` from the slot-indexed [`SamplingBank`].
    pub fn slot_sampling(&self, slot: SlotId) -> Option<SamplingParams> {
        self.sampling_bank.read(slot)
    }

    /// Current logical sequence position `pos` of `slot` (`None` if out of range or free).
    pub fn slot_pos(&self, slot: SlotId) -> Option<usize> {
        let rec = self.slots.get(slot.raw())?;
        rec.stream_id.map(|_| rec.pos)
    }

    pub const fn decode_pad_quantum(&self) -> usize {
        self.decode_pad_quantum
    }

    pub fn set_decode_pad_quantum(&mut self, quantum: usize) -> Result<(), PoolError> {
        if quantum == 0 || quantum > TMAX {
            return Err(PoolError::InvalidConfig(format!(
                "decode_pad_quantum {quantum} must be in 1..={TMAX}"
            )));
        }
        self.decode_pad_quantum = quantum;
        Ok(())
    }

    pub fn sampling_bank(&self) -> &SamplingBank {
        &self.sampling_bank
    }

    pub fn set_spec_policy(&mut self, policy: RoundSpecPolicy) {
        self.spec_policy = policy;
    }

    pub const fn spec_policy(&self) -> RoundSpecPolicy {
        self.spec_policy
    }

    pub fn free_slot_count(&self) -> usize {
        self.free_queue.len()
    }

    pub fn active_stream_count(&self) -> usize {
        self.slots.iter().filter(|s| s.stream_id.is_some()).count()
    }

    pub fn decoding_stream_count(&self) -> usize {
        (0..self.max_slots)
            .filter(|&i| self.slot_phase(i) == SlotPhase::Decode)
            .count()
    }

    pub fn restoring_stream_count(&self) -> usize {
        (0..self.max_slots)
            .filter(|&i| self.slot_phase(i) == SlotPhase::Restoring)
            .count()
    }

    /// Current live bitmap where bit `i` = `1` iff slot `i` is in `Decode`.
    pub fn decode_live_bitmap(&self) -> u32 {
        let mut mask = 0u32;
        for i in 0..self.max_slots {
            if self.slot_phase(i) == SlotPhase::Decode {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    pub fn phase(&self, slot: SlotId) -> SlotPhase {
        self.slot_phase(slot.raw())
    }

    fn slot_phase(&self, idx: usize) -> SlotPhase {
        let s = &self.slots[idx];
        if let Some(reason) = s.pending_retire {
            return SlotPhase::Retiring(reason);
        }
        if s.stream_id.is_none() {
            return SlotPhase::Free;
        }
        if s.restoring {
            return SlotPhase::Restoring;
        }
        if s.prefilled < s.prompt_len {
            SlotPhase::Prefill
        } else {
            SlotPhase::Decode
        }
    }

    pub fn slot_for_stream(&self, stream_id: u64) -> Option<SlotId> {
        self.slots
            .iter()
            .enumerate()
            .find(|(_, s)| s.stream_id == Some(stream_id))
            .and_then(|(i, _)| SlotId::new(i, self.max_slots).ok())
    }

    /// Admit a stream into an available zeroed [`FreshSlot`], validating `prompt + max_tokens <= slot_capacity`.
    pub fn enqueue(&mut self, sub: StreamSubmission) -> Result<SlotId, PoolError> {
        self.enqueue_with_prefix(sub, 0)
    }

    /// Admit a stream starting prefill at `matched_prefix_len` (`< prompt_len` when warm prefix KV/GDN restored).
    pub fn enqueue_with_prefix(
        &mut self,
        sub: StreamSubmission,
        matched_prefix_len: usize,
    ) -> Result<SlotId, PoolError> {
        self.enqueue_inner(sub, matched_prefix_len, false)
    }

    /// Admit a stream into [`SlotPhase::Restoring`] while its Tier-L2 prefix transfers asynchronously
    /// on `h2d_stream` (`MULTISESS_BATCH_ABI_CONTRACT.md` §3.1). Sibling slots continue decoding and
    /// prefilling with `0 ms` ITL stall until [`SessionPool::complete_restore`] or
    /// [`SessionPool::fail_restore`] transitions this slot.
    pub fn enqueue_restoring(
        &mut self,
        sub: StreamSubmission,
        matched_prefix_len: usize,
    ) -> Result<SlotId, PoolError> {
        self.enqueue_inner(sub, matched_prefix_len, true)
    }

    fn enqueue_inner(
        &mut self,
        sub: StreamSubmission,
        matched_prefix_len: usize,
        restoring: bool,
    ) -> Result<SlotId, PoolError> {
        if sub.prompt_len == 0 {
            return Err(PoolError::InvalidConfig(
                "prompt_len must be > 0".to_string(),
            ));
        }
        if matched_prefix_len >= sub.prompt_len {
            return Err(PoolError::InvalidConfig(format!(
                "matched_prefix_len {matched_prefix_len} must be < prompt_len {}",
                sub.prompt_len
            )));
        }
        if sub.max_tokens > aks_core::yarn::MAX_OUTPUT_TOKENS {
            return Err(PoolError::InvalidConfig(format!(
                "max_tokens {} exceeds limit {}",
                sub.max_tokens,
                aks_core::yarn::MAX_OUTPUT_TOKENS
            )));
        }
        if self.slot_for_stream(sub.stream_id).is_some() {
            return Err(PoolError::DuplicateStream(sub.stream_id));
        }
        let max_tok = usize::try_from(sub.max_tokens).map_err(|_| {
            PoolError::CapacityExceeded {
                needed: usize::MAX,
                capacity: self.slot_capacity,
            }
        })?;
        let needed = sub
            .prompt_len
            .checked_add(max_tok)
            .ok_or(PoolError::CapacityExceeded {
                needed: usize::MAX,
                capacity: self.slot_capacity,
            })?;
        if needed > self.slot_capacity {
            return Err(PoolError::CapacityExceeded {
                needed,
                capacity: self.slot_capacity,
            });
        }

        let slot = *self.free_queue.front().ok_or(PoolError::PoolFull {
            max_slots: self.max_slots,
        })?;
        if self.slots[slot.raw()].fresh.is_none() {
            return Err(PoolError::SlotNotFresh(slot));
        }
        self.sampling_bank.write(slot, sub.sampling)?;
        let popped = self.free_queue.pop_front().expect("checked front");
        debug_assert_eq!(popped, slot);
        let fresh = self.slots[slot.raw()]
            .fresh
            .take()
            .expect("checked fresh.is_some()");
        debug_assert_eq!(fresh.id(), slot);

        let initial_prefilled = if restoring { 0 } else { matched_prefix_len };
        let rec = &mut self.slots[slot.raw()];
        rec.stream_id = Some(sub.stream_id);
        rec.prompt_len = sub.prompt_len;
        rec.prefilled = initial_prefilled;
        rec.generated = 0;
        rec.max_tokens = sub.max_tokens;
        rec.pos = initial_prefilled;
        rec.restoring = restoring;
        rec.cache_hit_fast_lane = matched_prefix_len > 0;
        rec.zero_in_flight = false;
        rec.prefill_wait_rounds = 0;
        rec.cancel_requested = false;
        rec.pending_retire = None;
        rec.dirty = None;
        rec.next_proposal = Some(RoundSpecProposal::anchor_only(slot));
        rec.pinned_recovery_point = None;
        Ok(slot)
    }

    /// Complete an asynchronous Tier-L2 prefix restore on `slot`, advancing `prefilled` and `pos`
    /// to `restored_len` (`< prompt_len`) and transitioning the slot to [`SlotPhase::Prefill`]
    /// (or [`SlotPhase::Retiring`] if cancelled while restoring).
    pub fn complete_restore(
        &mut self,
        slot: SlotId,
        restored_len: usize,
    ) -> Result<SlotPhase, PoolError> {
        let idx = slot.raw();
        if idx >= self.max_slots {
            return Err(PoolError::SlotOutOfRange {
                slot: idx,
                max_slots: self.max_slots,
            });
        }
        let phase = self.slot_phase(idx);
        match phase {
            SlotPhase::Free | SlotPhase::Retiring(_) => return Err(PoolError::SlotInactive(slot)),
            SlotPhase::Prefill | SlotPhase::Decode => {
                return Err(PoolError::InvalidPhase {
                    slot,
                    expected: SlotPhase::Restoring,
                    actual: phase,
                });
            }
            SlotPhase::Restoring => {}
        }
        let prompt_len = self.slots[idx].prompt_len;
        if restored_len >= prompt_len {
            return Err(PoolError::InvalidConfig(format!(
                "restored_len {restored_len} must be < prompt_len {prompt_len}"
            )));
        }
        let rec = &mut self.slots[idx];
        rec.restoring = false;
        rec.prefilled = restored_len;
        rec.pos = restored_len;
        if restored_len > 0 {
            rec.cache_hit_fast_lane = true;
        }
        rec.prefill_wait_rounds = 0;
        if rec.cancel_requested {
            self.mark_retiring(idx, RetireReason::Cancelled);
        }
        Ok(self.slot_phase(idx))
    }

    /// Abort a failed asynchronous Tier-L2 prefix restore on `slot`, transitioning it to
    /// [`SlotPhase::Retiring`] (`RetireReason::Cancelled`) for clean `ZeroSlot` recycle.
    pub fn fail_restore(&mut self, slot: SlotId) -> Result<(), PoolError> {
        let idx = slot.raw();
        if idx >= self.max_slots {
            return Err(PoolError::SlotOutOfRange {
                slot: idx,
                max_slots: self.max_slots,
            });
        }
        let phase = self.slot_phase(idx);
        match phase {
            SlotPhase::Free | SlotPhase::Retiring(_) => return Err(PoolError::SlotInactive(slot)),
            SlotPhase::Prefill | SlotPhase::Decode => {
                return Err(PoolError::InvalidPhase {
                    slot,
                    expected: SlotPhase::Restoring,
                    actual: phase,
                });
            }
            SlotPhase::Restoring => {}
        }
        self.mark_retiring(idx, RetireReason::Cancelled);
        Ok(())
    }

    /// Attach or update the next speculative proposal for a decoding slot.
    pub fn set_spec_proposal(&mut self, proposal: RoundSpecProposal) -> Result<(), PoolError> {
        if !proposal.expected_accepted.is_finite()
            || proposal.expected_accepted < 0.0
            || !proposal.draft_ms.is_finite()
            || proposal.draft_ms < 0.0
        {
            return Err(PoolError::InvalidConfig(format!(
                "invalid speculative proposal metrics: expected_accepted={}, draft_ms={}",
                proposal.expected_accepted, proposal.draft_ms
            )));
        }
        let idx = proposal.slot.raw();
        let rec = self.slots.get_mut(idx).ok_or(PoolError::SlotOutOfRange {
            slot: idx,
            max_slots: self.max_slots,
        })?;
        if rec.stream_id.is_none() || rec.pending_retire.is_some() {
            return Err(PoolError::SlotInactive(proposal.slot));
        }
        rec.next_proposal = Some(proposal);
        Ok(())
    }

    /// Request cancellation of `stream_id`. Applied at the very next chunk/round boundary.
    pub fn cancel_stream(&mut self, stream_id: u64) -> Result<SlotId, PoolError> {
        let slot = self
            .slot_for_stream(stream_id)
            .ok_or(PoolError::StreamNotFound(stream_id))?;
        self.slots[slot.raw()].cancel_requested = true;
        Ok(slot)
    }

    /// Abort an in-flight prefill/decode/restore slot cleanly (e.g. after `abort_prefill` or
    /// drain timeout) without leaking the slot or poisoning `SessionPool`:
    /// - If `SlotPhase::Restoring`: marks `cancel_requested = true` so `h2d_stream` finishes DMA
    ///   before `complete_restore` / `fail_restore` retires it (zero VRAM write-after-free).
    /// - If `SlotPhase::Prefill` or `SlotPhase::Decode`: transitions immediately to
    ///   `SlotPhase::Retiring(RetireReason::Cancelled)` and releases any prefix-cache pin.
    /// - If already `SlotPhase::Retiring(_)`: idempotent no-op returning the current phase.
    pub fn abort_prefill_slot(&mut self, slot: SlotId) -> Result<SlotPhase, PoolError> {
        let idx = slot.raw();
        if idx >= self.max_slots {
            return Err(PoolError::SlotOutOfRange {
                slot: idx,
                max_slots: self.max_slots,
            });
        }
        match self.slot_phase(idx) {
            SlotPhase::Free => Err(PoolError::SlotInactive(slot)),
            SlotPhase::Restoring => {
                self.slots[idx].cancel_requested = true;
                Ok(SlotPhase::Restoring)
            }
            SlotPhase::Prefill | SlotPhase::Decode => {
                self.mark_retiring(idx, RetireReason::Cancelled);
                Ok(self.slot_phase(idx))
            }
            phase @ SlotPhase::Retiring(_) => Ok(phase),
        }
    }

    fn mark_retiring(&mut self, idx: usize, reason: RetireReason) {
        let slot = SlotId(idx);
        let rec = &mut self.slots[idx];
        let sid = rec.stream_id.unwrap_or(0);
        rec.restoring = false;
        rec.cache_hit_fast_lane = false;
        rec.zero_in_flight = false;
        rec.prefill_wait_rounds = 0;
        rec.cancel_requested = false;
        rec.pending_retire = Some(reason);
        rec.next_proposal = None;
        let prev_rp = rec.pinned_recovery_point.take();
        if rec.dirty.is_none() {
            rec.dirty = Some(DirtySlot {
                id: slot,
                stream_id: sid,
                reason,
            });
        }
        if let Some(rp_id) = prev_rp {
            self.prefix_cache.unpin_recovery_point(rp_id);
        }
    }

    fn flush_cancellations(&mut self) {
        for i in 0..self.max_slots {
            // Do NOT prematurely retire a `Restoring` slot while `h2d_stream` DMA is still
            // writing into its VRAM: `complete_restore` / `fail_restore` observes
            // `cancel_requested` and transitions it cleanly to `Retiring(Cancelled)` once DMA ends.
            if self.slots[i].cancel_requested
                && self.slots[i].pending_retire.is_none()
                && !self.slots[i].restoring
            {
                self.mark_retiring(i, RetireReason::Cancelled);
            }
        }
    }

    fn first_retiring(&self) -> Option<(SlotId, u64, RetireReason)> {
        for (i, rec) in self.slots.iter().enumerate() {
            if rec.zero_in_flight {
                continue;
            }
            if let Some(reason) = rec.pending_retire {
                return Some((SlotId(i), rec.stream_id.unwrap_or(0), reason));
            }
        }
        None
    }

    #[inline]
    fn is_fast_lane_prefill(&self, idx: usize) -> bool {
        let rec = &self.slots[idx];
        rec.cache_hit_fast_lane || rec.prompt_len <= FAST_LANE_PREFILL_THRESHOLD
    }

    /// Non-mutating two-queue MLFQ prefill selection (`L5-B4`):
    /// 1. Starvation-prevention: if any Cold Bulk (`> 2048`, non-cache-hit) slot has waited
    ///    `>= BULK_STARVATION_CAP_ROUNDS` (`8`), promote the most-starved bulk slot.
    /// 2. Fast-Lane: prioritize short (`<= 2048`) or warm prefix-hit ReAct turns via SRPT+aging.
    /// 3. Cold Bulk: fall back to SRPT+aging across remaining bulk prefills.
    fn peek_next_prefill_slot(&self) -> Option<usize> {
        let mut starved_bulk: Option<(usize, u32, i64)> = None;
        let mut best_fast: Option<(usize, i64)> = None;
        let mut best_bulk: Option<(usize, i64)> = None;

        for idx in 0..self.max_slots {
            if self.slot_phase(idx) != SlotPhase::Prefill {
                continue;
            }
            let rec = &self.slots[idx];
            let remaining = rec.prompt_len.saturating_sub(rec.prefilled) as i64;
            let aging = (rec.prefill_wait_rounds as i64)
                .saturating_mul(SRPT_AGING_TOKENS_PER_ROUND as i64);
            let score = remaining.saturating_sub(aging);

            if self.is_fast_lane_prefill(idx) {
                let better = match best_fast {
                    None => true,
                    Some((best_idx, best_score)) => {
                        score < best_score || (score == best_score && idx < best_idx)
                    }
                };
                if better {
                    best_fast = Some((idx, score));
                }
            } else {
                if rec.prefill_wait_rounds >= BULK_STARVATION_CAP_ROUNDS {
                    let better = match starved_bulk {
                        None => true,
                        Some((b_idx, b_wait, b_score)) => {
                            rec.prefill_wait_rounds > b_wait
                                || (rec.prefill_wait_rounds == b_wait
                                    && (score < b_score || (score == b_score && idx < b_idx)))
                        }
                    };
                    if better {
                        starved_bulk = Some((idx, rec.prefill_wait_rounds, score));
                    }
                }
                let better = match best_bulk {
                    None => true,
                    Some((best_idx, best_score)) => {
                        score < best_score || (score == best_score && idx < best_idx)
                    }
                };
                if better {
                    best_bulk = Some((idx, score));
                }
            }
        }

        if let Some((idx, _, _)) = starved_bulk {
            Some(idx)
        } else if let Some((idx, _)) = best_fast {
            Some(idx)
        } else {
            best_bulk.map(|(idx, _)| idx)
        }
    }

    /// ReAct-Urgency Fast-Lane + Cache-Aware MLFQ prefill selection (`L5-B4`) preserving
    /// SRPT+aging (`remaining - wait_rounds * 256`) within each tier and a `8`-round bulk
    /// starvation cap. Resets `prefill_wait_rounds` for the chosen slot and increments it
    /// for every other waiting `Prefill` slot.
    fn next_prefill_slot(&mut self) -> Option<SlotId> {
        let chosen = self.peek_next_prefill_slot()?;
        for idx in 0..self.max_slots {
            if self.slot_phase(idx) == SlotPhase::Prefill {
                if idx == chosen {
                    self.slots[idx].prefill_wait_rounds = 0;
                } else {
                    self.slots[idx].prefill_wait_rounds =
                        self.slots[idx].prefill_wait_rounds.saturating_add(1);
                }
            }
        }
        Some(SlotId(chosen))
    }

    fn has_prefill(&self) -> bool {
        (0..self.max_slots).any(|i| self.slot_phase(i) == SlotPhase::Prefill)
    }

    fn build_decode_round(&mut self, price: &RoundPriceModel) -> Result<DecodeRoundPlan, PoolError> {
        let mut active_indices: InlineList<usize, TMAX> = InlineList::new();
        let mut proposals: InlineList<RoundSpecProposal, TMAX> = InlineList::new();
        for i in 0..self.max_slots {
            if self.slot_phase(i) == SlotPhase::Decode {
                active_indices
                    .try_push(i)
                    .map_err(|_| PoolError::RowLimitExceeded {
                        rows: active_indices.len() + 1,
                        tmax: TMAX,
                    })?;
                let slot = SlotId(i);
                let mut prop = self.slots[i]
                    .next_proposal
                    .replace(RoundSpecProposal::anchor_only(slot))
                    .unwrap_or_else(|| RoundSpecProposal::anchor_only(slot));

                let rem = self.slots[i].max_tokens.saturating_sub(self.slots[i].generated);
                let cap_rem = self.slot_capacity.saturating_sub(self.slots[i].pos);
                let max_step_tokens = usize::try_from(rem).unwrap_or(usize::MAX).min(cap_rem);

                if max_step_tokens <= 1 {
                    prop = RoundSpecProposal::anchor_only(slot);
                } else {
                    let max_extra = max_step_tokens - 1;
                    if prop.extra_rows > max_extra {
                        let orig_extra = prop.extra_rows;
                        prop.extra_rows = max_extra;
                        let scale = max_extra as f64 / orig_extra as f64;
                        prop.expected_accepted =
                            (1.0 + (prop.expected_accepted - 1.0).max(0.0) * scale)
                                .min(max_step_tokens as f64);
                    } else {
                        prop.expected_accepted = prop.expected_accepted.min(max_step_tokens as f64);
                    }
                    if prop.extra_rows == 0 {
                        prop = RoundSpecProposal::anchor_only(slot);
                    }
                }
                proposals
                    .try_push(prop)
                    .map_err(|_| PoolError::RowLimitExceeded {
                        rows: proposals.len() + 1,
                        tmax: TMAX,
                    })?;
            }
        }

        let active_streams = active_indices.len();
        let row_span = active_indices.as_slice().last().map(|i| i + 1).unwrap_or(0);
        let live_bitmap = self.decode_live_bitmap();
        let spec_decision =
            self.spec_policy
                .decide(price, active_streams, row_span, proposals.as_slice())?;

        let groups = assemble_round_groups(
            row_span,
            self.max_slots,
            spec_decision.accepted_extra_rows.as_slice(),
        )?;
        let total_rows = spec_decision.total_rows;
        let max_rows = TMAX.min(GMAX / EXPERTS_PER_TOKEN);
        let bucket_pad = if self.decode_pad_quantum > 1 {
            let rem_pad = (self.decode_pad_quantum - (total_rows % self.decode_pad_quantum))
                % self.decode_pad_quantum;
            if total_rows + rem_pad <= max_rows {
                rem_pad
            } else {
                0
            }
        } else {
            0
        };
        let spec_pad = total_rows.saturating_sub(row_span);
        let pad = if bucket_pad > 0 { bucket_pad } else { spec_pad };
        let graph_key = DecodeGraphKey::from_groups(groups.as_slice(), pad)?;

        Ok(DecodeRoundPlan {
            active_streams,
            row_span,
            total_rows,
            live_bitmap,
            groups,
            graph_key,
            spec_decision,
        })
    }

    /// Select the next bounded step: zeroing retired slots, interleaving
    /// `<= prefill_chunk_max`-token Wide-`W` (`2048`) prefill chunks, and multi-stream
    /// decode rounds.
    pub fn plan_next_step(&mut self, price: &RoundPriceModel) -> Result<ScheduledStep, PoolError> {
        self.flush_cancellations();

        if let Some((slot, stream_id, reason)) = self.first_retiring() {
            return Ok(ScheduledStep::ZeroSlot {
                slot,
                stream_id,
                reason,
                requirements: ZeroingRequirements::all(),
            });
        }

        let has_prefill = self.has_prefill();
        let m_dec = self.decoding_stream_count();
        let has_decode = m_dec > 0;

        let choose_prefill = match (has_prefill, has_decode) {
            (false, false) => return Ok(ScheduledStep::Idle),
            (true, false) => true,
            (false, true) => false,
            (true, true) => {
                if !self.last_was_prefill {
                    true
                } else if self.deadline_pacing_enabled {
                    if let Some(cand_idx) = self.peek_next_prefill_slot() {
                        let rec = &self.slots[cand_idx];
                        let rem = rec.prompt_len.saturating_sub(rec.prefilled);
                        let est_w = self.effective_prefill_chunk_for(rec.prefilled, rem, m_dec);
                        let est_ms = est_w as f64 * self.ewma_prefill_ms_per_tok;
                        self.accum_prefill_ms_since_decode + est_ms + self.ewma_decode_ms
                            <= self.sla_itl_ms
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        };

        if choose_prefill {
            let slot = self.next_prefill_slot().expect("checked has_prefill");
            let (stream_id, offset, prompt_len) = {
                let rec = &self.slots[slot.raw()];
                (
                    rec.stream_id.expect("prefill slot has stream_id"),
                    rec.prefilled,
                    rec.prompt_len,
                )
            };
            let remaining = prompt_len.saturating_sub(offset);
            let chunk_len = self.effective_prefill_chunk_for(offset, remaining, m_dec);
            let is_final_chunk = offset + chunk_len >= prompt_len;
            self.last_was_prefill = true;
            if has_decode {
                self.accum_prefill_ms_since_decode +=
                    chunk_len as f64 * self.ewma_prefill_ms_per_tok;
            } else {
                self.accum_prefill_ms_since_decode = 0.0;
            }
            return Ok(ScheduledStep::PrefillChunk {
                slot,
                stream_id,
                offset,
                chunk_len,
                is_final_chunk,
            });
        }

        self.last_was_prefill = false;
        self.accum_prefill_ms_since_decode = 0.0;
        let plan = self.build_decode_round(price)?;
        if self.batch_decode_enabled {
            let mut active_slots = Vec::with_capacity(plan.active_streams);
            for i in 0..self.max_slots {
                if (plan.live_bitmap & (1u32 << i)) != 0 {
                    active_slots.push(SlotId(i));
                }
            }
            self.last_decode_plan = Some(plan);
            return Ok(ScheduledStep::BatchDecode(active_slots));
        }
        self.last_decode_plan = Some(plan.clone());
        Ok(ScheduledStep::DecodeRound(plan))
    }

    /// Complete a prefill chunk; immediately retires streams with `max_tokens == 0` when prefill finishes.
    pub fn complete_prefill_chunk(
        &mut self,
        slot: SlotId,
        chunk_len: usize,
    ) -> Result<SlotPhase, PoolError> {
        let idx = slot.raw();
        if idx >= self.max_slots {
            return Err(PoolError::SlotOutOfRange {
                slot: idx,
                max_slots: self.max_slots,
            });
        }
        let phase = self.slot_phase(idx);
        match phase {
            SlotPhase::Free | SlotPhase::Retiring(_) => return Err(PoolError::SlotInactive(slot)),
            SlotPhase::Restoring | SlotPhase::Decode => {
                return Err(PoolError::InvalidPhase {
                    slot,
                    expected: SlotPhase::Prefill,
                    actual: phase,
                });
            }
            SlotPhase::Prefill => {}
        }
        let rec = &mut self.slots[idx];
        let next = rec.prefilled.saturating_add(chunk_len).min(rec.prompt_len);
        rec.prefilled = next;
        rec.pos = next;
        self.prefill_chunks_executed = self.prefill_chunks_executed.saturating_add(1);

        if rec.cancel_requested {
            self.mark_retiring(idx, RetireReason::Cancelled);
        } else if next >= rec.prompt_len && rec.max_tokens == 0 {
            self.mark_retiring(idx, RetireReason::PrefillOnlyZeroMaxTokens);
        }
        Ok(self.slot_phase(idx))
    }

    /// Commit accepted tokens from an executed decode round and transition finished slots to `Retiring`.
    pub fn complete_decode_round(
        &mut self,
        outcomes: &[(SlotId, usize, bool)],
    ) -> Result<InlineList<(SlotId, RetireReason), TMAX>, PoolError> {
        let mut newly_retired = InlineList::new();
        self.rounds_executed = self.rounds_executed.saturating_add(1);

        for &(slot, accepted, hit_eos) in outcomes {
            let idx = slot.raw();
            if idx >= self.max_slots {
                return Err(PoolError::SlotOutOfRange {
                    slot: idx,
                    max_slots: self.max_slots,
                });
            }
            let phase = self.slot_phase(idx);
            match phase {
                SlotPhase::Free | SlotPhase::Retiring(_) => continue,
                SlotPhase::Restoring | SlotPhase::Prefill => {
                    return Err(PoolError::InvalidPhase {
                        slot,
                        expected: SlotPhase::Decode,
                        actual: phase,
                    });
                }
                SlotPhase::Decode => {}
            }
            let rec = &mut self.slots[idx];
            let remaining = rec.max_tokens.saturating_sub(rec.generated);
            let commit = (accepted as u64).min(remaining);
            rec.generated = rec.generated.saturating_add(commit);
            rec.pos = rec.pos.saturating_add(commit as usize);

            if rec.cancel_requested {
                self.mark_retiring(idx, RetireReason::Cancelled);
                newly_retired
                    .try_push((slot, RetireReason::Cancelled))
                    .map_err(|_| PoolError::RowLimitExceeded {
                        rows: newly_retired.len() + 1,
                        tmax: TMAX,
                    })?;
            } else if hit_eos {
                self.mark_retiring(idx, RetireReason::EosReached);
                newly_retired
                    .try_push((slot, RetireReason::EosReached))
                    .map_err(|_| PoolError::RowLimitExceeded {
                        rows: newly_retired.len() + 1,
                        tmax: TMAX,
                    })?;
            } else if rec.generated >= rec.max_tokens {
                self.mark_retiring(idx, RetireReason::Completed);
                newly_retired
                    .try_push((slot, RetireReason::Completed))
                    .map_err(|_| PoolError::RowLimitExceeded {
                        rows: newly_retired.len() + 1,
                        tmax: TMAX,
                    })?;
            }
        }
        Ok(newly_retired)
    }

    /// Retire a dirty slot ONLY after receiving a validated [`ZeroReceipt`], returning the [`FreshSlot`] to the free queue.
    pub fn complete_zeroed(&mut self, receipt: ZeroReceipt) -> Result<SlotId, PoolError> {
        let slot = receipt.slot();
        let idx = slot.raw();
        let rec = self.slots.get_mut(idx).ok_or(PoolError::SlotOutOfRange {
            slot: idx,
            max_slots: self.max_slots,
        })?;
        let dirty = rec.dirty.take().ok_or(PoolError::SlotNotDirty(slot))?;
        let fresh = match dirty.retire(receipt) {
            Ok(fresh) => fresh,
            Err((dirty_back, err)) => {
                rec.dirty = Some(dirty_back);
                return Err(err);
            }
        };
        rec.stream_id = None;
        rec.prompt_len = 0;
        rec.prefilled = 0;
        rec.generated = 0;
        rec.max_tokens = 0;
        rec.pos = 0;
        rec.restoring = false;
        rec.cache_hit_fast_lane = false;
        rec.zero_in_flight = false;
        rec.prefill_wait_rounds = 0;
        rec.cancel_requested = false;
        rec.pending_retire = None;
        rec.next_proposal = None;
        let prev_rp = rec.pinned_recovery_point.take();
        rec.fresh = Some(fresh);
        if let Some(rp_id) = prev_rp {
            self.prefix_cache.unpin_recovery_point(rp_id);
        }
        self.sampling_bank.clear(slot);
        self.free_queue.push_back(slot);
        Ok(slot)
    }

    /// Borrow the Wave-9 RFC-0007 dependency-aware GreedyDual-Size hybrid prefix cache.
    pub fn prefix_cache(&self) -> &HybridPrefixCache {
        &self.prefix_cache
    }

    /// Mutably borrow the Wave-9 RFC-0007 dependency-aware GreedyDual-Size hybrid prefix cache.
    pub fn prefix_cache_mut(&mut self) -> &mut HybridPrefixCache {
        &mut self.prefix_cache
    }

    /// Pin a coherent recovery point for `slot` across its restore/prefill lifetime.
    /// Automatically released when the slot retires, aborts, or finishes zeroing.
    pub fn pin_slot_recovery_point(&mut self, slot: SlotId, rp_id: u64) -> Result<bool, PoolError> {
        let idx = slot.raw();
        if idx >= self.max_slots {
            return Err(PoolError::SlotOutOfRange {
                slot: idx,
                max_slots: self.max_slots,
            });
        }
        if self.slots[idx].stream_id.is_none() || self.slots[idx].pending_retire.is_some() {
            return Err(PoolError::SlotInactive(slot));
        }
        if let Some(prev) = self.slots[idx].pinned_recovery_point.take() {
            self.prefix_cache.unpin_recovery_point(prev);
        }
        if self.prefix_cache.pin_recovery_point(rp_id) {
            self.slots[idx].pinned_recovery_point = Some(rp_id);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Release any recovery-point pin held by `slot` (e.g. after async prefix restore completes).
    pub fn unpin_slot_recovery_point(&mut self, slot: SlotId) {
        if let Some(rec) = self.slots.get_mut(slot.raw())
            && let Some(rp_id) = rec.pinned_recovery_point.take()
        {
            self.prefix_cache.unpin_recovery_point(rp_id);
        }
    }

    /// Verify full slot-conservation, linear `FreshSlot`/`DirtySlot` exclusivity, zero leaked
    /// pins, and `HybridPrefixCache` coherency across all `0..max_slots`.
    pub fn verify_invariants(&self) -> bool {
        if self.slots.len() != self.max_slots {
            return false;
        }
        let mut seen_free = HashSet::with_capacity(self.free_queue.len());
        for &sid in &self.free_queue {
            let idx = sid.raw();
            if idx >= self.max_slots || !seen_free.insert(idx) {
                return false;
            }
            let rec = &self.slots[idx];
            if rec.stream_id.is_some()
                || rec.pending_retire.is_some()
                || rec.dirty.is_some()
                || rec.fresh.is_none()
                || rec.pinned_recovery_point.is_some()
                || rec.zero_in_flight
                || rec.restoring
            {
                return false;
            }
        }
        let mut free_cnt = 0usize;
        for (idx, rec) in self.slots.iter().enumerate() {
            match self.slot_phase(idx) {
                SlotPhase::Free => {
                    free_cnt += 1;
                    if !seen_free.contains(&idx) {
                        return false;
                    }
                }
                SlotPhase::Retiring(_) => {
                    if rec.dirty.is_none()
                        || rec.fresh.is_some()
                        || rec.pinned_recovery_point.is_some()
                    {
                        return false;
                    }
                }
                SlotPhase::Restoring | SlotPhase::Prefill | SlotPhase::Decode => {
                    if rec.stream_id.is_none()
                        || rec.fresh.is_some()
                        || rec.dirty.is_some()
                        || rec.zero_in_flight
                    {
                        return false;
                    }
                }
            }
        }
        free_cnt == self.free_queue.len() && self.prefix_cache.verify_coherency()
    }

    pub const fn rounds_executed(&self) -> u64 {
        self.rounds_executed
    }

    pub const fn prefill_chunks_executed(&self) -> u64 {
        self.prefill_chunks_executed
    }
}

fn assemble_round_groups(
    row_span: usize,
    max_slots: usize,
    accepted_extra_rows: &[(SlotId, SpecOrigin, usize)],
) -> Result<InlineList<PinnedRowGroup, TMAX>, PoolError> {
    if accepted_extra_rows.is_empty() {
        return pinned_identity_groups(row_span, max_slots);
    }
    // Preserve base slot=row identity rows (i, i+1, i) across [0..row_span), and
    // append verified speculative rows owned by each live slot within TMAX without heap growth.
    let mut groups = pinned_identity_groups(row_span, max_slots)?;
    let mut cursor = row_span;
    for &(slot, _origin, extra) in accepted_extra_rows {
        let end = cursor + extra;
        validate_row_and_expert_budget(end)?;
        groups
            .try_push(PinnedRowGroup {
                row_start: RowId::new(cursor)?,
                row_end: end,
                slot,
            })
            .map_err(|_| PoolError::RowLimitExceeded {
                rows: end,
                tmax: TMAX,
            })?;
        cursor = end;
    }
    Ok(groups)
}

fn validate_row_and_expert_budget(rows: usize) -> Result<(), PoolError> {
    if rows > TMAX {
        return Err(PoolError::RowLimitExceeded { rows, tmax: TMAX });
    }
    let experts = rows.saturating_mul(EXPERTS_PER_TOKEN);
    if experts > GMAX {
        return Err(PoolError::ExpertBudgetExceeded {
            experts,
            gmax: GMAX,
        });
    }
    Ok(())
}

/// Errors emitted by [`SessionPool`], [`RoundPriceModel`], or slot zeroing transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolError {
    InvalidConfig(String),
    SlotOutOfRange { slot: usize, max_slots: usize },
    RowLimitExceeded { rows: usize, tmax: usize },
    ExpertBudgetExceeded { experts: usize, gmax: usize },
    IncompleteZeroing { slot: SlotId, detail: String },
    CapacityExceeded { needed: usize, capacity: usize },
    PoolFull { max_slots: usize },
    DuplicateStream(u64),
    StreamNotFound(u64),
    SlotNotFresh(SlotId),
    SlotNotDirty(SlotId),
    SlotInactive(SlotId),
    InvalidPhase {
        slot: SlotId,
        expected: SlotPhase,
        actual: SlotPhase,
    },
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid session pool config: {msg}"),
            Self::SlotOutOfRange { slot, max_slots } => {
                write!(f, "slot {slot} out of range 0..{max_slots}")
            }
            Self::RowLimitExceeded { rows, tmax } => {
                write!(f, "batch rows {rows} exceed TMAX={tmax}")
            }
            Self::ExpertBudgetExceeded { experts, gmax } => {
                write!(f, "routed experts {experts} exceed GMAX={gmax}")
            }
            Self::IncompleteZeroing { slot, detail } => {
                write!(f, "incomplete zeroing on {slot}: {detail}")
            }
            Self::CapacityExceeded { needed, capacity } => {
                write!(f, "stream needs {needed} positions > slot capacity {capacity}")
            }
            Self::PoolFull { max_slots } => {
                write!(f, "all {max_slots} serving slots are occupied")
            }
            Self::DuplicateStream(id) => write!(f, "duplicate active stream_id {id}"),
            Self::StreamNotFound(id) => write!(f, "stream_id {id} not found"),
            Self::SlotNotFresh(slot) => write!(f, "{slot} has no FreshSlot token"),
            Self::SlotNotDirty(slot) => write!(f, "{slot} is not awaiting zeroing"),
            Self::SlotInactive(slot) => write!(f, "{slot} is inactive"),
            Self::InvalidPhase {
                slot,
                expected,
                actual,
            } => write!(f, "{slot} in phase {actual:?}, expected {expected:?}"),
        }
    }
}

impl std::error::Error for PoolError {}

// =============================================================================
// Wave-9 Rank 8: RFC-0007 Dependency-Aware GreedyDual-Size (GDS) Hybrid Cache
// Optimized for AGENTS = 5 concurrent sessions at 262,144 context
// =============================================================================

/// FlashStates / RFC-0007 reference context denominator (`2 * 100,000` tokens).
pub const GDS_COST_QUADRATIC_DENOM: f64 = 200_000.0;

/// Per-session QSA Lightning Indexer tail state bytes (`12 QSA layers * 3 tail rows * 128 f32`).
pub const QSA_IDX_TAIL_STATE_BYTES: usize = 12 * 3 * 128 * 4;

/// Memory tier holding cached prefix pages or recurrent checkpoints (`RFC-0007` §2, §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheTier {
    /// Tier-L1 GPU VRAM CoW cache (`512`-tok K8V4+Index pages + pooled VRAM recurrence slots).
    Device,
    /// Tier-L2 pinned Host RAM slab (`DEFAULT_PREFIX_CACHE_HOST_BYTES = 2 GiB`).
    Host,
}

/// Executable recovery route resolved under the RFC-0007 Host-suffix invariant (`Device[0..F) + Host[F..P)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryRoute {
    /// All pages and recurrent state are resident on Tier-L1 Device VRAM (zero H2D load).
    DeviceReady,
    /// Legal single-split mixed or Host-only route: `pages[0..device_prefix_pages]` reside on
    /// Device, `pages[device_prefix_pages..]` reside on Host, and recurrent state resides on
    /// Device or Host. Never allows a `Device / Host / Device` interleaved gap.
    HostSuffix { device_prefix_pages: usize },
    /// No legal executable route exists (missing state or page gap).
    Broken,
}

impl RecoveryRoute {
    pub const fn is_memory_ready(self) -> bool {
        !matches!(self, Self::Broken)
    }

    pub const fn is_device_ready(self) -> bool {
        matches!(self, Self::DeviceReady)
    }
}

/// FlashStates / RFC-0007 explicit prefill recomputation cost model (`C(a, b)`):
///
/// `C(a, b) = linear_d * (b - a) + quadratic_e * (b^2 - a^2) / 200_000.0`
///
/// where `linear_d > 0` prices linear trunk/GDN/MoE/PLE prefill per token and
/// `quadratic_e >= 0` prices cumulative QSA sparse-indexer + attention cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdsPrefillCostModel {
    pub linear_d: f64,
    pub quadratic_e: f64,
}

impl GdsPrefillCostModel {
    pub fn new(linear_d: f64, quadratic_e: f64) -> Result<Self, PoolError> {
        if !linear_d.is_finite() || linear_d <= 0.0 {
            return Err(PoolError::InvalidConfig(format!(
                "GDS linear_d must be finite and > 0, got {linear_d}"
            )));
        }
        if !quadratic_e.is_finite() || quadratic_e < 0.0 {
            return Err(PoolError::InvalidConfig(format!(
                "GDS quadratic_e must be finite and >= 0, got {quadratic_e}"
            )));
        }
        Ok(Self {
            linear_d,
            quadratic_e,
        })
    }

    /// Calibrated for `Qwen3.8-Flash-Next` (`36` GDN + `12` QSA sparse layers at `262,144` ctx):
    /// linear GDN/MoE/PLE trunk dominates (`d = 1.0`) with positive QSA indexer quadratic slope (`e = 0.25`).
    pub const fn qwen38_flash_next_262k() -> Self {
        Self {
            linear_d: 1.0,
            quadratic_e: 0.25,
        }
    }

    /// Pure linear cost model (`quadratic_e = 0.0`).
    pub const fn linear(linear_d: f64) -> Self {
        Self {
            linear_d,
            quadratic_e: 0.0,
        }
    }

    /// Recomputation cost saved between fallback position `a` and recovery position `b`.
    pub fn cost_between(self, a: usize, b: usize) -> f64 {
        if b <= a {
            return 0.0;
        }
        let af = a as f64;
        let bf = b as f64;
        let lin = self.linear_d * (bf - af);
        let quad = self.quadratic_e * (bf * bf - af * af) / GDS_COST_QUADRATIC_DENOM;
        (lin + quad).max(0.0)
    }
}

impl Default for GdsPrefillCostModel {
    fn default() -> Self {
        Self::qwen38_flash_next_262k()
    }
}

/// Byte footprint of the four coupled hybrid state planes forming one coherent
/// recovery point (`GDN State + PLE State + QSA Index + KV`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryComponents {
    pub gdn_state_bytes: usize,
    pub ple_state_bytes: usize,
    pub qsa_index_bytes: usize,
    pub kv_bytes: usize,
}

impl RecoveryComponents {
    /// Exact `Qwen3.8-Flash-Next` K8V4 + QSA Index + GDN + PLE recovery footprint for `prefix_tokens`,
    /// reading `aks_core::capacity::gdn_state_bytes` directly as the single source of truth.
    pub fn for_flash_next_prefix(prefix_tokens: usize) -> Self {
        let g = &aks_core::FLASH_NEXT;
        let gdn_rec = aks_core::capacity::gdn_state_bytes(g) as usize;
        let gdn_hist = aks_core::capacity::gdn_hist_bytes(g) as usize;
        let ple_state = aks_core::capacity::ple_state_bytes(g) as usize;
        let kv_bpp = aks_core::capacity::KvLayout::K8V4.bytes_per_position(g) as usize;
        let idx_bpp = aks_core::capacity::index_bytes_per_position(g) as usize;
        let qsa_index_bytes = if prefix_tokens > 0 {
            prefix_tokens
                .saturating_mul(idx_bpp)
                .saturating_add(QSA_IDX_TAIL_STATE_BYTES)
        } else {
            0
        };
        Self {
            gdn_state_bytes: gdn_rec.saturating_add(gdn_hist),
            ple_state_bytes: ple_state,
            qsa_index_bytes,
            kv_bytes: prefix_tokens.saturating_mul(kv_bpp),
        }
    }

    /// True iff all four hybrid state planes are populated for a non-empty prefix,
    /// guaranteeing the recovery point can resume without partial-state recomputation.
    pub const fn is_coherent(&self, prefix_tokens: usize) -> bool {
        prefix_tokens > 0
            && self.gdn_state_bytes > 0
            && self.ple_state_bytes > 0
            && self.qsa_index_bytes > 0
            && self.kv_bytes > 0
    }

    /// Exclusive non-linear recurrent footprint (`GDN State + PLE State`).
    pub const fn recurrent_bytes(&self) -> usize {
        self.gdn_state_bytes.saturating_add(self.ple_state_bytes)
    }

    /// Prefix-sharable attention footprint (`QSA Index + KV`).
    pub const fn attention_bytes(&self) -> usize {
        self.qsa_index_bytes.saturating_add(self.kv_bytes)
    }

    /// Total logical footprint across all four coupled components.
    pub const fn total_bytes(&self) -> usize {
        self.recurrent_bytes().saturating_add(self.attention_bytes())
    }
}

/// Descriptor for one prefix-sharable `(KV + QSA Index)` `512`-token page in [`HybridPrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPageSpec {
    pub id: u64,
    pub kv_bytes: usize,
    pub qsa_index_bytes: usize,
}

impl PrefixPageSpec {
    /// Exact byte footprint of one full `512`-token `Qwen3.8-Flash-Next` K8V4 + QSA Index page
    /// (`512 * (9,648 + 384) = 5,136,384 B`).
    pub fn flash_next_full_page(id: u64) -> Self {
        let g = &aks_core::FLASH_NEXT;
        let kv_bpp = aks_core::capacity::KvLayout::K8V4.bytes_per_position(g) as usize;
        let idx_bpp = aks_core::capacity::index_bytes_per_position(g) as usize;
        Self {
            id,
            kv_bytes: crate::KV_PAGE_TOKENS * kv_bpp,
            qsa_index_bytes: crate::KV_PAGE_TOKENS * idx_bpp,
        }
    }

    pub const fn byte_len(&self) -> usize {
        self.kv_bytes.saturating_add(self.qsa_index_bytes)
    }
}

/// Insertion payload for a coherent `(GDN State + PLE State + QSA Index + KV)` recovery point.
#[derive(Debug, Clone)]
pub struct RecoveryPointInsert {
    pub id: u64,
    /// Optional explicit parent recovery-point ID on the same prefix lineage (also inferred from `pages`).
    pub parent_id: Option<u64>,
    pub prefix_tokens: usize,
    /// Target tier receiving this publication (`CacheTier::Host` for Tier-L2, `CacheTier::Device` for Tier-L1).
    pub tier: CacheTier,
    pub pages: Vec<PrefixPageSpec>,
    pub components: RecoveryComponents,
    /// Exclusive state bytes freed only when this recovery point is evicted
    /// (typically `GDN + PLE + QSA tail`). If `0`, defaults to `components.recurrent_bytes()`.
    pub exclusive_state_bytes: usize,
    /// Per-entry recomputation cost scale multiplier (`> 0.0`, default `1.0`).
    pub recompute_cost_per_tok: f64,
}

/// Live dependency-aware GreedyDual-Size score for one coherent recovery point in a pressured tier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreedyDualScore {
    pub tier: CacheTier,
    pub recomputation_saved: f64,
    pub exclusive_bytes_freed: usize,
    pub h_value: f64,
    pub delta_tokens: usize,
    pub fallback_tokens: usize,
}

/// Summary of one evicted recovery point (or safe copy-only release) and the resources it released.
#[derive(Debug, Clone, PartialEq)]
pub struct EvictedRecoveryPoint {
    pub id: u64,
    pub tier: CacheTier,
    /// True iff this release only dropped a redundant Device copy while preserving a legal Host route.
    pub copy_only: bool,
    pub freed_bytes: usize,
    pub freed_pages: Vec<u64>,
    pub score: GreedyDualScore,
}

/// Result of RFC-0007 retention admission (`HybridPrefixCache::admit_recovery_point`).
#[derive(Debug, Clone, PartialEq)]
pub enum RetentionDecision {
    /// Recovery point admitted into `tier` (after zero or more safe copy releases / GDS evictions).
    Admitted {
        evicted: Vec<EvictedRecoveryPoint>,
        copy_only_releases: Vec<EvictedRecoveryPoint>,
    },
    /// Fresh incoming recovery point scored strictly below every eligible unpinned resident in the
    /// pressured tier: rejected without evicting any resident or advancing the tier watermark (`RFC-0007` §3).
    RejectedFresh {
        candidate_score: GreedyDualScore,
        min_resident_score: GreedyDualScore,
    },
}

#[derive(Debug, Clone)]
struct HybridPageNode {
    kv_bytes: usize,
    qsa_index_bytes: usize,
    device_refcount: usize,
    host_refcount: usize,
    pin_count: usize,
}

impl HybridPageNode {
    const fn byte_len(&self) -> usize {
        self.kv_bytes.saturating_add(self.qsa_index_bytes)
    }

    const fn has_tier(&self, tier: CacheTier) -> bool {
        match tier {
            CacheTier::Device => self.device_refcount > 0,
            CacheTier::Host => self.host_refcount > 0,
        }
    }

    const fn refcount(&self, tier: CacheTier) -> usize {
        match tier {
            CacheTier::Device => self.device_refcount,
            CacheTier::Host => self.host_refcount,
        }
    }

    fn inc_ref(&mut self, tier: CacheTier) {
        match tier {
            CacheTier::Device => self.device_refcount = self.device_refcount.saturating_add(1),
            CacheTier::Host => self.host_refcount = self.host_refcount.saturating_add(1),
        }
    }

    fn dec_ref(&mut self, tier: CacheTier) {
        match tier {
            CacheTier::Device => self.device_refcount = self.device_refcount.saturating_sub(1),
            CacheTier::Host => self.host_refcount = self.host_refcount.saturating_sub(1),
        }
    }
}

#[derive(Debug, Clone)]
struct RecoveryPointEntry {
    id: u64,
    parent_id: Option<u64>,
    prefix_tokens: usize,
    page_ids: Vec<u64>,
    components: RecoveryComponents,
    device_state_bytes: usize,
    host_state_bytes: usize,
    recompute_cost_scale: f64,
    in_device: bool,
    in_host: bool,
    hit_count: u64,
    pin_count: usize,
    fresh: bool,
    stamp_device: f64,
    stamp_host: f64,
    pub_seq: u64,
    last_access_seq: u64,
}

impl RecoveryPointEntry {
    const fn in_tier(&self, tier: CacheTier) -> bool {
        match tier {
            CacheTier::Device => self.in_device,
            CacheTier::Host => self.in_host,
        }
    }

    const fn state_bytes(&self, tier: CacheTier) -> usize {
        match tier {
            CacheTier::Device => self.device_state_bytes,
            CacheTier::Host => self.host_state_bytes,
        }
    }

    const fn stamp(&self, tier: CacheTier) -> f64 {
        match tier {
            CacheTier::Device => self.stamp_device,
            CacheTier::Host => self.stamp_host,
        }
    }
}

/// RFC-0007 Dependency-Aware GreedyDual-Size Hybrid Prefix Cache (`H_t(u) = stamp_t(u) + C(f(u), p(u)) / s_t(u)`).
///
/// Optimized for `AGENTS = 5` concurrent sessions at `262,144` context:
/// 1. Tracks shared `512`-token `(KV + QSA Index)` pages across Tier-L1 Device VRAM and Tier-L2
///    Host RAM with per-tier dependency refcounts and pin counts, enforcing the single-split
///    Host-suffix route invariant (`Device[0..F) + Host[F..P)`).
/// 2. Computes `exclusive_bytes_freed` strictly inside the pressured tier (excluding pages shared
///    by any sibling/ancestor/descendant recovery point or pinned by active agents) and excludes
///    zero-relief candidates before division.
/// 3. Prices recomputation savings above the nearest surviving usable ancestor using FlashStates'
///    `C(a, b) = d*(b - a) + e*(b^2 - a^2) / 200_000`.
/// 4. Maintains independent Device (`lambda_device`) and Host (`lambda_host`) watermarks, releases
///    redundant Device copies covered by legal Host routes without advancing `lambda_device`,
///    supports RFC-0007 fresh retention rejection (`admit_recovery_point`), and rolls back cleanly
///    on `PoolFull` with zero partial evictions or watermark drift.
#[derive(Debug, Clone)]
pub struct HybridPrefixCache {
    device_budget_bytes: usize,
    host_budget_bytes: usize,
    used_device_bytes: usize,
    used_host_bytes: usize,
    lambda_device: f64,
    lambda_host: f64,
    cost_model: GdsPrefillCostModel,
    access_seq: u64,
    evictions: u64,
    copy_only_releases: u64,
    fresh_rejections: u64,
    evicted_bytes: u64,
    pages: HashMap<u64, HybridPageNode>,
    recovery_points: HashMap<u64, RecoveryPointEntry>,
}

impl HybridPrefixCache {
    /// Create a Host-tier GDS prefix cache with `budget_bytes` (Tier-L2 Host RAM budget).
    pub fn new(budget_bytes: usize) -> Self {
        Self::with_tiers(0, budget_bytes, GdsPrefillCostModel::qwen38_flash_next_262k())
    }

    /// Create a two-tier (Device VRAM + Host RAM) GDS prefix cache tuned for `AGENTS = 5` @ `262,144` ctx.
    pub fn for_agents5_262k(device_budget_bytes: usize, host_budget_bytes: usize) -> Self {
        Self::with_tiers(
            device_budget_bytes,
            host_budget_bytes,
            GdsPrefillCostModel::qwen38_flash_next_262k(),
        )
    }

    /// Create a two-tier GDS prefix cache with explicit tier budgets and FlashStates cost model.
    pub fn with_tiers(
        device_budget_bytes: usize,
        host_budget_bytes: usize,
        cost_model: GdsPrefillCostModel,
    ) -> Self {
        Self {
            device_budget_bytes,
            host_budget_bytes,
            used_device_bytes: 0,
            used_host_bytes: 0,
            lambda_device: 0.0,
            lambda_host: 0.0,
            cost_model,
            access_seq: 0,
            evictions: 0,
            copy_only_releases: 0,
            fresh_rejections: 0,
            evicted_bytes: 0,
            pages: HashMap::new(),
            recovery_points: HashMap::new(),
        }
    }

    pub const fn budget_bytes(&self) -> usize {
        self.host_budget_bytes
    }

    pub const fn tier_budget_bytes(&self, tier: CacheTier) -> usize {
        match tier {
            CacheTier::Device => self.device_budget_bytes,
            CacheTier::Host => self.host_budget_bytes,
        }
    }

    pub fn set_budget_bytes(&mut self, budget_bytes: usize) {
        self.host_budget_bytes = budget_bytes;
    }

    pub fn set_tier_budget_bytes(&mut self, tier: CacheTier, budget_bytes: usize) {
        match tier {
            CacheTier::Device => self.device_budget_bytes = budget_bytes,
            CacheTier::Host => self.host_budget_bytes = budget_bytes,
        }
    }

    pub const fn cost_model(&self) -> GdsPrefillCostModel {
        self.cost_model
    }

    pub fn set_cost_model(&mut self, cost_model: GdsPrefillCostModel) {
        self.cost_model = cost_model;
    }

    pub const fn used_bytes(&self) -> usize {
        self.used_host_bytes
    }

    pub const fn used_tier_bytes(&self, tier: CacheTier) -> usize {
        match tier {
            CacheTier::Device => self.used_device_bytes,
            CacheTier::Host => self.used_host_bytes,
        }
    }

    pub const fn l_clock(&self) -> f64 {
        self.lambda_host
    }

    pub const fn watermark(&self, tier: CacheTier) -> f64 {
        match tier {
            CacheTier::Device => self.lambda_device,
            CacheTier::Host => self.lambda_host,
        }
    }

    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    pub const fn copy_only_releases(&self) -> u64 {
        self.copy_only_releases
    }

    pub const fn fresh_rejections(&self) -> u64 {
        self.fresh_rejections
    }

    pub const fn evicted_bytes(&self) -> u64 {
        self.evicted_bytes
    }

    pub fn recovery_point_count(&self) -> usize {
        self.recovery_points.len()
    }

    pub fn resident_page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn contains_recovery_point(&self, id: u64) -> bool {
        self.recovery_points.contains_key(&id)
    }

    pub fn contains_page(&self, page_id: u64) -> bool {
        self.pages.contains_key(&page_id)
    }

    /// Whether recovery point `id` is still in its initial unused `fresh` state (`RFC-0007` §3).
    pub fn is_fresh(&self, id: u64) -> Option<bool> {
        self.recovery_points.get(&id).map(|e| e.fresh)
    }

    /// True iff removing `entry` from `tier` would drop a page currently pinned by any active
    /// session (`page.refcount(tier) == 1 && page.pin_count > 0`). Such entries MUST NOT be
    /// evicted from `tier` to prevent VRAM/Host UAF on shared `HostSuffix` routes.
    fn would_drop_pinned_page(&self, entry: &RecoveryPointEntry, tier: CacheTier) -> bool {
        entry.page_ids.iter().any(|pid| {
            self.pages
                .get(pid)
                .is_some_and(|p| p.refcount(tier) == 1 && p.pin_count > 0)
        })
    }

    #[inline]
    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.saturating_add(1);
        self.access_seq
    }

    fn dedup_pages(pages: &[PrefixPageSpec]) -> Result<Vec<PrefixPageSpec>, PoolError> {
        let mut seen = HashSet::with_capacity(pages.len());
        let mut out = Vec::with_capacity(pages.len());
        for &p in pages {
            if p.byte_len() == 0 {
                return Err(PoolError::InvalidConfig(format!(
                    "prefix page {} must have non-zero KV/QSA bytes",
                    p.id
                )));
            }
            if seen.insert(p.id) {
                out.push(p);
            }
        }
        if out.is_empty() {
            return Err(PoolError::InvalidConfig(
                "coherent recovery point requires at least one prefix page".to_string(),
            ));
        }
        Ok(out)
    }

    /// Resolve the executable route of recovery point `id` under the RFC-0007 Host-suffix rule:
    /// `Device[0..F) + Host[F..P)` with a single split `F`, plus coherent recurrent state.
    pub fn resolve_route(&self, id: u64) -> RecoveryRoute {
        let Some(entry) = self.recovery_points.get(&id) else {
            return RecoveryRoute::Broken;
        };
        if !entry.components.is_coherent(entry.prefix_tokens)
            || (!entry.in_device && !entry.in_host)
        {
            return RecoveryRoute::Broken;
        }
        let mut device_prefix = 0usize;
        for &pid in &entry.page_ids {
            if self
                .pages
                .get(&pid)
                .is_some_and(|p| p.has_tier(CacheTier::Device))
            {
                device_prefix += 1;
            } else {
                break;
            }
        }
        if device_prefix == entry.page_ids.len() && entry.in_device {
            return RecoveryRoute::DeviceReady;
        }
        // Legal Host-suffix route: every page from `device_prefix..` must exist on Host
        // (and recurrent state is already verified on Device or Host above).
        let suffix_on_host = entry.page_ids[device_prefix..].iter().all(|pid| {
            self.pages
                .get(pid)
                .is_some_and(|p| p.has_tier(CacheTier::Host))
        });
        if suffix_on_host {
            RecoveryRoute::HostSuffix {
                device_prefix_pages: device_prefix,
            }
        } else {
            RecoveryRoute::Broken
        }
    }

    /// True iff `cand` is a strict prefix ancestor of `entry` via explicit lineage or page prefix.
    fn is_ancestor_of(&self, cand: &RecoveryPointEntry, entry: &RecoveryPointEntry) -> bool {
        if cand.id == entry.id || cand.prefix_tokens >= entry.prefix_tokens {
            return false;
        }
        if cand.page_ids.len() <= entry.page_ids.len()
            && entry.page_ids[..cand.page_ids.len()] == cand.page_ids[..]
        {
            return true;
        }
        // Follow explicit `parent_id` lineage (bounded to `recovery_points.len()` against cycles).
        let mut cur = entry.parent_id;
        let mut steps = 0usize;
        let limit = self.recovery_points.len();
        while let Some(pid) = cur {
            if pid == cand.id {
                return true;
            }
            if steps >= limit {
                break;
            }
            steps += 1;
            cur = self.recovery_points.get(&pid).and_then(|p| p.parent_id);
        }
        false
    }

    fn nearest_usable_ancestor_tokens(&self, entry: &RecoveryPointEntry) -> usize {
        let mut best = 0usize;
        for cand in self.recovery_points.values() {
            if cand.prefix_tokens <= best || !self.is_ancestor_of(cand, entry) {
                continue;
            }
            if self.resolve_route(cand.id).is_memory_ready() {
                best = cand.prefix_tokens;
            }
        }
        best
    }

    fn nearest_usable_ancestor_tokens_for_incoming(
        &self,
        incoming_id: u64,
        parent_id: Option<u64>,
        prefix_tokens: usize,
        page_ids: &[u64],
    ) -> usize {
        let mut best = 0usize;
        for cand in self.recovery_points.values() {
            if cand.id == incoming_id
                || cand.prefix_tokens >= prefix_tokens
                || cand.prefix_tokens <= best
            {
                continue;
            }
            let by_pages = cand.page_ids.len() <= page_ids.len()
                && page_ids[..cand.page_ids.len()] == cand.page_ids[..];
            let by_lineage = if by_pages {
                true
            } else {
                let mut cur = parent_id;
                let mut steps = 0usize;
                let limit = self.recovery_points.len();
                let mut found = false;
                while let Some(pid) = cur {
                    if pid == cand.id {
                        found = true;
                        break;
                    }
                    if steps >= limit {
                        break;
                    }
                    steps += 1;
                    cur = self.recovery_points.get(&pid).and_then(|p| p.parent_id);
                }
                found
            };
            if by_lineage && self.resolve_route(cand.id).is_memory_ready() {
                best = cand.prefix_tokens;
            }
        }
        best
    }

    /// Compute the exact bytes exclusively freed in `tier` if recovery point `id` is removed from `tier`.
    /// Returns `0` if `id` is absent from `tier` or if removing it would drop any pinned shared page.
    pub fn exclusive_bytes_freed_in_tier(&self, id: u64, tier: CacheTier) -> usize {
        let Some(entry) = self.recovery_points.get(&id) else {
            return 0;
        };
        if !entry.in_tier(tier) || self.would_drop_pinned_page(entry, tier) {
            return 0;
        }
        let mut freed = entry.state_bytes(tier);
        for &pid in &entry.page_ids {
            if let Some(page) = self.pages.get(&pid)
                && page.refcount(tier) == 1
            {
                freed = freed.saturating_add(page.byte_len());
            }
        }
        freed
    }

    /// Convenience wrapper: exact Host-tier bytes exclusively freed if recovery point `id` is evicted.
    pub fn exclusive_bytes_freed(&self, id: u64) -> usize {
        self.exclusive_bytes_freed_in_tier(id, CacheTier::Host)
    }

    /// Evaluate the live RFC-0007 dependency-aware GDS score for `id` in `tier`.
    /// Returns `None` if `id` is absent from `tier` or supplies `0` exclusive relief (`RFC-0007` §3).
    pub fn score_entry_in_tier(&self, id: u64, tier: CacheTier) -> Option<GreedyDualScore> {
        let entry = self.recovery_points.get(&id)?;
        if !entry.in_tier(tier) {
            return None;
        }
        let exclusive_bytes_freed = self.exclusive_bytes_freed_in_tier(id, tier);
        if exclusive_bytes_freed == 0 {
            return None;
        }
        let fallback_tokens = self.nearest_usable_ancestor_tokens(entry);
        let delta_tokens = entry.prefix_tokens.saturating_sub(fallback_tokens);
        let recomputation_saved = self
            .cost_model
            .cost_between(fallback_tokens, entry.prefix_tokens)
            * entry.recompute_cost_scale;
        let h_value = entry.stamp(tier) + (recomputation_saved / exclusive_bytes_freed as f64);
        Some(GreedyDualScore {
            tier,
            recomputation_saved,
            exclusive_bytes_freed,
            h_value,
            delta_tokens,
            fallback_tokens,
        })
    }

    /// Evaluate the live Host-tier GDS score for recovery point `id`.
    pub fn score_entry(&self, id: u64) -> Option<GreedyDualScore> {
        self.score_entry_in_tier(id, CacheTier::Host)
    }

    fn incoming_bytes_for(
        &self,
        tier: CacheTier,
        unique_pages: &[PrefixPageSpec],
        exclusive_state_bytes: usize,
    ) -> usize {
        let mut bytes = exclusive_state_bytes;
        for p in unique_pages {
            if !self.pages.get(&p.id).is_some_and(|n| n.has_tier(tier)) {
                bytes = bytes.saturating_add(p.byte_len());
            }
        }
        bytes
    }

    /// True iff releasing `id`'s Device copy leaves EVERY resident recovery point with a legal
    /// memory-ready route (`DeviceReady` or `HostSuffix`) without any logical loss (`RFC-0007` §4).
    fn can_safely_release_device_copy(&self, id: u64) -> bool {
        let Some(entry) = self.recovery_points.get(&id) else {
            return false;
        };
        if !entry.in_device || !entry.in_host || entry.pin_count > 0 {
            return false;
        }
        // Every page that would drop from Device (device_refcount == 1) MUST already be backed on
        // Host and MUST NOT create a `Device / Host / Device` gap for any other recovery point.
        let mut dropped_dev_pages: HashSet<u64> = HashSet::new();
        for &pid in &entry.page_ids {
            if let Some(p) = self.pages.get(&pid)
                && p.device_refcount == 1
            {
                if p.pin_count > 0 || p.host_refcount == 0 {
                    return false;
                }
                dropped_dev_pages.insert(pid);
            }
        }
        if dropped_dev_pages.is_empty() && entry.device_state_bytes == 0 {
            return false;
        }
        // Verify every recovery point retains a legal single-split Host-suffix route after release.
        for other in self.recovery_points.values() {
            if other.id != id && !other.in_device && !other.in_host {
                continue;
            }
            let other_dev = if other.id == id { false } else { other.in_device };
            let other_host = other.in_host;
            if !other_dev && !other_host {
                return false;
            }
            let mut dev_prefix = 0usize;
            for &pid in &other.page_ids {
                let on_dev = !dropped_dev_pages.contains(&pid)
                    && self
                        .pages
                        .get(&pid)
                        .is_some_and(|p| p.has_tier(CacheTier::Device));
                if on_dev {
                    dev_prefix += 1;
                } else {
                    break;
                }
            }
            if dev_prefix == other.page_ids.len() && other_dev {
                continue;
            }
            let suffix_on_host = other.page_ids[dev_prefix..].iter().all(|pid| {
                self.pages
                    .get(pid)
                    .is_some_and(|p| p.has_tier(CacheTier::Host))
            });
            if !suffix_on_host {
                return false;
            }
        }
        true
    }

    /// Select a safe copy-only Device release victim (deepest first, deterministic tie on `pub_seq`/`id`)
    /// that preserves every surviving recovery route without advancing `lambda_device` (`RFC-0007` §4).
    fn peek_safe_device_copy_release(&self) -> Option<u64> {
        let mut best: Option<(u64, usize, u64)> = None;
        for entry in self.recovery_points.values() {
            if !self.can_safely_release_device_copy(entry.id) {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_id, best_depth, best_seq)) => {
                    entry.prefix_tokens > best_depth
                        || (entry.prefix_tokens == best_depth
                            && (entry.pub_seq < best_seq
                                || (entry.pub_seq == best_seq && entry.id < best_id)))
                }
            };
            if better {
                best = Some((entry.id, entry.prefix_tokens, entry.pub_seq));
            }
        }
        best.map(|(id, _, _)| id)
    }

    /// Select the lowest-priority unpinned coherent recovery point victim in `tier`.
    /// Skips pinned entries and any entry whose removal would drop a pinned shared page, so
    /// `score.exclusive_bytes_freed == evicted.freed_bytes` holds identically and no pinned page
    /// is ever freed. On exact score ties, retains fresh points (`!fresh` evicted before `fresh`)
    /// per `RFC-0007` §3, then orders deterministically by `(pub_seq, id)`.
    pub fn peek_eviction_victim_in_tier(&self, tier: CacheTier) -> Option<(u64, GreedyDualScore)> {
        let mut best: Option<(u64, GreedyDualScore, bool, u64)> = None;
        for entry in self.recovery_points.values() {
            if entry.pin_count > 0
                || !entry.in_tier(tier)
                || self.would_drop_pinned_page(entry, tier)
            {
                continue;
            }
            let Some(score) = self.score_entry_in_tier(entry.id, tier) else {
                continue;
            };
            let better = match best {
                None => true,
                Some((best_id, best_score, best_fresh, best_seq)) => {
                    match score.h_value.total_cmp(&best_score.h_value) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Greater => false,
                        std::cmp::Ordering::Equal => {
                            (!entry.fresh && best_fresh)
                                || (entry.fresh == best_fresh
                                    && (entry.pub_seq < best_seq
                                        || (entry.pub_seq == best_seq && entry.id < best_id)))
                        }
                    }
                }
            };
            if better {
                best = Some((entry.id, score, entry.fresh, entry.pub_seq));
            }
        }
        best.map(|(id, score, _, _)| (id, score))
    }

    /// Select the lowest-priority unpinned Host-tier coherent recovery point victim.
    pub fn peek_eviction_victim(&self) -> Option<(u64, GreedyDualScore)> {
        self.peek_eviction_victim_in_tier(CacheTier::Host)
    }

    fn release_tier_resources(
        &mut self,
        id: u64,
        tier: CacheTier,
    ) -> Option<(usize, Vec<u64>)> {
        let (page_ids, state_bytes, remove_entry) = {
            let entry = self.recovery_points.get_mut(&id)?;
            if !entry.in_tier(tier) {
                return None;
            }
            let sb = match tier {
                CacheTier::Device => {
                    entry.in_device = false;
                    let b = entry.device_state_bytes;
                    entry.device_state_bytes = 0;
                    b
                }
                CacheTier::Host => {
                    entry.in_host = false;
                    let b = entry.host_state_bytes;
                    entry.host_state_bytes = 0;
                    b
                }
            };
            (entry.page_ids.clone(), sb, !entry.in_device && !entry.in_host)
        };
        if remove_entry {
            self.recovery_points.remove(&id);
        }

        let mut freed_bytes = state_bytes;
        match tier {
            CacheTier::Device => {
                self.used_device_bytes = self.used_device_bytes.saturating_sub(state_bytes);
            }
            CacheTier::Host => {
                self.used_host_bytes = self.used_host_bytes.saturating_sub(state_bytes);
            }
        }
        let mut freed_pages = Vec::new();
        for pid in page_ids {
            let mut drop_node = false;
            let mut freed_page_bytes = 0usize;
            if let Some(page) = self.pages.get_mut(&pid) {
                if page.refcount(tier) > 0 {
                    page.dec_ref(tier);
                    if page.refcount(tier) == 0 {
                        freed_page_bytes = page.byte_len();
                    }
                }
                if page.device_refcount == 0 && page.host_refcount == 0 && page.pin_count == 0 {
                    drop_node = true;
                }
            }
            if freed_page_bytes > 0 {
                match tier {
                    CacheTier::Device => {
                        self.used_device_bytes =
                            self.used_device_bytes.saturating_sub(freed_page_bytes);
                    }
                    CacheTier::Host => {
                        self.used_host_bytes =
                            self.used_host_bytes.saturating_sub(freed_page_bytes);
                    }
                }
                freed_bytes = freed_bytes.saturating_add(freed_page_bytes);
                freed_pages.push(pid);
            }
            if drop_node {
                self.pages.remove(&pid);
            }
        }
        Some((freed_bytes, freed_pages))
    }

    /// Release one safe Device copy covered by a legal Host route without advancing `lambda_device`.
    fn evict_one_safe_device_copy(&mut self) -> Option<EvictedRecoveryPoint> {
        let victim_id = self.peek_safe_device_copy_release()?;
        let score = self.score_entry_in_tier(victim_id, CacheTier::Device)?;
        let (freed_bytes, freed_pages) = self.release_tier_resources(victim_id, CacheTier::Device)?;
        self.copy_only_releases = self.copy_only_releases.saturating_add(1);
        self.evicted_bytes = self.evicted_bytes.saturating_add(freed_bytes as u64);
        Some(EvictedRecoveryPoint {
            id: victim_id,
            tier: CacheTier::Device,
            copy_only: true,
            freed_bytes,
            freed_pages,
            score,
        })
    }

    /// Evict the lowest-priority unpinned recovery point in `tier`, advancing that tier's watermark
    /// and freeing exclusive state + any unshared, unpinned `(KV + QSA Index)` pages.
    pub fn evict_one_victim_in_tier(&mut self, tier: CacheTier) -> Option<EvictedRecoveryPoint> {
        let (victim_id, score) = self.peek_eviction_victim_in_tier(tier)?;
        let (freed_bytes, freed_pages) = self.release_tier_resources(victim_id, tier)?;
        if score.h_value.is_finite() {
            match tier {
                CacheTier::Device => {
                    if score.h_value > self.lambda_device {
                        self.lambda_device = score.h_value;
                    }
                }
                CacheTier::Host => {
                    if score.h_value > self.lambda_host {
                        self.lambda_host = score.h_value;
                    }
                }
            }
        }
        self.evictions = self.evictions.saturating_add(1);
        self.evicted_bytes = self.evicted_bytes.saturating_add(freed_bytes as u64);
        Some(EvictedRecoveryPoint {
            id: victim_id,
            tier,
            copy_only: false,
            freed_bytes,
            freed_pages,
            score,
        })
    }

    /// Evict the lowest-priority unpinned Host-tier recovery point.
    pub fn evict_one_victim(&mut self) -> Option<EvictedRecoveryPoint> {
        self.evict_one_victim_in_tier(CacheTier::Host)
    }

    fn validate_insert(
        &self,
        insert: &RecoveryPointInsert,
    ) -> Result<(Vec<PrefixPageSpec>, usize), PoolError> {
        if !insert.components.is_coherent(insert.prefix_tokens) {
            return Err(PoolError::InvalidConfig(format!(
                "incoherent recovery point {}: tokens={} components={:?}",
                insert.id, insert.prefix_tokens, insert.components
            )));
        }
        if !insert.recompute_cost_per_tok.is_finite() || insert.recompute_cost_per_tok <= 0.0 {
            return Err(PoolError::InvalidConfig(format!(
                "invalid recompute_cost_per_tok {} for recovery point {}",
                insert.recompute_cost_per_tok, insert.id
            )));
        }
        let unique_pages = Self::dedup_pages(&insert.pages)?;
        let exclusive_state_bytes = if insert.exclusive_state_bytes > 0 {
            insert.exclusive_state_bytes
        } else {
            insert.components.recurrent_bytes().max(1)
        };
        let tier_budget = self.tier_budget_bytes(insert.tier);
        let min_entry_bytes = exclusive_state_bytes.saturating_add(
            unique_pages
                .iter()
                .fold(0usize, |acc, p| acc.saturating_add(p.byte_len())),
        );
        if tier_budget == 0 || min_entry_bytes > tier_budget {
            return Err(PoolError::CapacityExceeded {
                needed: min_entry_bytes,
                capacity: tier_budget,
            });
        }
        for p in &unique_pages {
            if let Some(existing_page) = self.pages.get(&p.id)
                && (existing_page.kv_bytes != p.kv_bytes
                    || existing_page.qsa_index_bytes != p.qsa_index_bytes)
            {
                return Err(PoolError::InvalidConfig(format!(
                    "prefix page {} byte geometry mismatch: existing ({}, {}) vs incoming ({}, {})",
                    p.id,
                    existing_page.kv_bytes,
                    existing_page.qsa_index_bytes,
                    p.kv_bytes,
                    p.qsa_index_bytes
                )));
            }
        }
        if let Some(existing) = self.recovery_points.get(&insert.id) {
            if existing.pin_count > 0 && existing.in_tier(insert.tier) {
                return Err(PoolError::InvalidConfig(format!(
                    "cannot replace pinned recovery point {} in {:?}",
                    insert.id, insert.tier
                )));
            }
            if existing.in_tier(insert.tier) {
                let incoming_set: HashSet<u64> = unique_pages.iter().map(|p| p.id).collect();
                let drops_pinned = existing.page_ids.iter().any(|pid| {
                    !incoming_set.contains(pid)
                        && self
                            .pages
                            .get(pid)
                            .is_some_and(|p| p.refcount(insert.tier) == 1 && p.pin_count > 0)
                });
                if drops_pinned {
                    return Err(PoolError::InvalidConfig(format!(
                        "cannot replace recovery point {} in {:?}: would drop pinned shared page",
                        insert.id, insert.tier
                    )));
                }
            }
            let other_tier = match insert.tier {
                CacheTier::Device => CacheTier::Host,
                CacheTier::Host => CacheTier::Device,
            };
            if existing.in_tier(other_tier) {
                let incoming_ids: Vec<u64> = unique_pages.iter().map(|p| p.id).collect();
                if existing.page_ids != incoming_ids
                    || existing.prefix_tokens != insert.prefix_tokens
                {
                    return Err(PoolError::InvalidConfig(format!(
                        "recovery point {} cross-tier page/token mismatch against {:?}",
                        insert.id, other_tier
                    )));
                }
            }
        }
        Ok((unique_pages, exclusive_state_bytes))
    }

    fn admit_inner(
        &mut self,
        insert: RecoveryPointInsert,
        allow_fresh_rejection: bool,
    ) -> Result<RetentionDecision, PoolError> {
        let (unique_pages, exclusive_state_bytes) = self.validate_insert(&insert)?;
        let tier = insert.tier;
        let tier_budget = self.tier_budget_bytes(tier);

        // RFC-0007 §4 transactional preview: run planning on a shadow clone first so any
        // `PoolFull` failure rolls back completely with zero resident mutations or watermark drift.
        let mut shadow = self.clone();

        // If replacing an existing unpinned entry in this tier, release its old tier payload in
        // the shadow first so capacity math reflects the net delta cleanly.
        if shadow
            .recovery_points
            .get(&insert.id)
            .is_some_and(|e| e.in_tier(tier))
        {
            let _ = shadow.release_tier_resources(insert.id, tier);
        }

        let mut copy_only_releases = Vec::new();
        let mut evicted = Vec::new();

        // Phase 1 (Device pressure only): reclaim safe Device copies covered by legal Host routes
        // BEFORE fresh rejection or any logical loss (does not advance `lambda_device`).
        if tier == CacheTier::Device {
            loop {
                let incoming =
                    shadow.incoming_bytes_for(tier, &unique_pages, exclusive_state_bytes);
                if shadow.used_tier_bytes(tier).saturating_add(incoming) <= tier_budget {
                    break;
                }
                let Some(rel) = shadow.evict_one_safe_device_copy() else {
                    break;
                };
                copy_only_releases.push(rel);
            }
        }

        // Phase 2 (RFC-0007 §3 Fresh Retention Admission): under remaining pressure, compare the
        // incoming fresh candidate against the minimum eligible unpinned resident in `tier`.
        // Reject strictly cheaper fresh candidates without evicting residents or advancing `lambda`.
        let incoming_after_safe =
            shadow.incoming_bytes_for(tier, &unique_pages, exclusive_state_bytes);
        if allow_fresh_rejection
            && shadow
                .used_tier_bytes(tier)
                .saturating_add(incoming_after_safe)
                > tier_budget
            && let Some((_, min_res_score)) = shadow.peek_eviction_victim_in_tier(tier)
        {
            let page_ids_tmp: Vec<u64> = unique_pages.iter().map(|p| p.id).collect();
            let fallback_tokens = shadow.nearest_usable_ancestor_tokens_for_incoming(
                insert.id,
                insert.parent_id,
                insert.prefix_tokens,
                &page_ids_tmp,
            );
            let delta_tokens = insert.prefix_tokens.saturating_sub(fallback_tokens);
            let recomputation_saved = shadow
                .cost_model
                .cost_between(fallback_tokens, insert.prefix_tokens)
                * insert.recompute_cost_per_tok;
            let cand_size = incoming_after_safe.max(1);
            let cand_h = shadow.watermark(tier) + (recomputation_saved / cand_size as f64);
            let candidate_score = GreedyDualScore {
                tier,
                recomputation_saved,
                exclusive_bytes_freed: cand_size,
                h_value: cand_h,
                delta_tokens,
                fallback_tokens,
            };
            if candidate_score.h_value < min_res_score.h_value {
                self.fresh_rejections = self.fresh_rejections.saturating_add(1);
                return Ok(RetentionDecision::RejectedFresh {
                    candidate_score,
                    min_resident_score: min_res_score,
                });
            }
        }

        // Phase 3: dependency-aware GDS logical evictions in `tier` until `tier_budget` fits.
        loop {
            let incoming = shadow.incoming_bytes_for(tier, &unique_pages, exclusive_state_bytes);
            if shadow.used_tier_bytes(tier).saturating_add(incoming) <= tier_budget {
                break;
            }
            let Some(victim) = shadow.evict_one_victim_in_tier(tier) else {
                // Transactional rollback: `self` is completely untouched!
                return Err(PoolError::PoolFull {
                    max_slots: self.recovery_points.len(),
                });
            };
            evicted.push(victim);
        }

        // Phase 4: commit incoming recovery point into `shadow`, then swap into `self`.
        let seq = shadow.next_seq();
        let mut page_ids = Vec::with_capacity(unique_pages.len());
        for p in unique_pages {
            page_ids.push(p.id);
            match shadow.pages.get_mut(&p.id) {
                Some(existing) => {
                    let was_present = existing.has_tier(tier);
                    existing.inc_ref(tier);
                    if !was_present {
                        match tier {
                            CacheTier::Device => {
                                shadow.used_device_bytes =
                                    shadow.used_device_bytes.saturating_add(existing.byte_len());
                            }
                            CacheTier::Host => {
                                shadow.used_host_bytes =
                                    shadow.used_host_bytes.saturating_add(existing.byte_len());
                            }
                        }
                    }
                }
                None => {
                    let pb = p.byte_len();
                    let (dref, href) = match tier {
                        CacheTier::Device => {
                            shadow.used_device_bytes = shadow.used_device_bytes.saturating_add(pb);
                            (1, 0)
                        }
                        CacheTier::Host => {
                            shadow.used_host_bytes = shadow.used_host_bytes.saturating_add(pb);
                            (0, 1)
                        }
                    };
                    shadow.pages.insert(
                        p.id,
                        HybridPageNode {
                            kv_bytes: p.kv_bytes,
                            qsa_index_bytes: p.qsa_index_bytes,
                            device_refcount: dref,
                            host_refcount: href,
                            pin_count: 0,
                        },
                    );
                }
            }
        }
        match tier {
            CacheTier::Device => {
                shadow.used_device_bytes =
                    shadow.used_device_bytes.saturating_add(exclusive_state_bytes);
            }
            CacheTier::Host => {
                shadow.used_host_bytes =
                    shadow.used_host_bytes.saturating_add(exclusive_state_bytes);
            }
        }
        let lambda_d = shadow.lambda_device;
        let lambda_h = shadow.lambda_host;
        match shadow.recovery_points.get_mut(&insert.id) {
            Some(existing) => {
                existing.parent_id = insert.parent_id.or(existing.parent_id);
                existing.prefix_tokens = insert.prefix_tokens;
                existing.page_ids = page_ids;
                existing.components = insert.components;
                existing.recompute_cost_scale = insert.recompute_cost_per_tok;
                match tier {
                    CacheTier::Device => {
                        existing.in_device = true;
                        existing.device_state_bytes = exclusive_state_bytes;
                        existing.stamp_device = lambda_d;
                    }
                    CacheTier::Host => {
                        existing.in_host = true;
                        existing.host_state_bytes = exclusive_state_bytes;
                        existing.stamp_host = lambda_h;
                    }
                }
            }
            None => {
                shadow.recovery_points.insert(
                    insert.id,
                    RecoveryPointEntry {
                        id: insert.id,
                        parent_id: insert.parent_id,
                        prefix_tokens: insert.prefix_tokens,
                        page_ids,
                        components: insert.components,
                        device_state_bytes: if tier == CacheTier::Device {
                            exclusive_state_bytes
                        } else {
                            0
                        },
                        host_state_bytes: if tier == CacheTier::Host {
                            exclusive_state_bytes
                        } else {
                            0
                        },
                        recompute_cost_scale: insert.recompute_cost_per_tok,
                        in_device: tier == CacheTier::Device,
                        in_host: tier == CacheTier::Host,
                        hit_count: 1,
                        pin_count: 0,
                        fresh: true,
                        stamp_device: lambda_d,
                        stamp_host: lambda_h,
                        pub_seq: seq,
                        last_access_seq: seq,
                    },
                );
            }
        }

        *self = shadow;
        Ok(RetentionDecision::Admitted {
            evicted,
            copy_only_releases,
        })
    }

    /// RFC-0007 retention admission with fresh-candidate comparison, safe Device copy reclamation,
    /// and full transactional rollback on `PoolFull`.
    pub fn admit_recovery_point(
        &mut self,
        insert: RecoveryPointInsert,
    ) -> Result<RetentionDecision, PoolError> {
        self.admit_inner(insert, true)
    }

    /// Insert a coherent `(GDN State + PLE State + QSA Index + KV)` recovery point unconditionally
    /// (evicting lower-priority unpinned residents via dependency-aware GDS until capacity fits,
    /// with full transactional rollback on `PoolFull`).
    pub fn insert_recovery_point(
        &mut self,
        insert: RecoveryPointInsert,
    ) -> Result<Vec<EvictedRecoveryPoint>, PoolError> {
        match self.admit_inner(insert, false)? {
            RetentionDecision::Admitted {
                mut evicted,
                copy_only_releases,
            } => {
                let mut all = copy_only_releases;
                all.append(&mut evicted);
                Ok(all)
            }
            RetentionDecision::RejectedFresh { .. } => unreachable!("fresh rejection disabled"),
        }
    }

    /// Record a committed reuse hit on recovery point `id`, refreshing its tier stamps to the
    /// current watermarks and ending unused freshness (`RFC-0007` §3).
    pub fn touch_recovery_point(&mut self, id: u64) -> bool {
        if !self.recovery_points.contains_key(&id) {
            return false;
        }
        let seq = self.next_seq();
        let lambda_d = self.lambda_device;
        let lambda_h = self.lambda_host;
        if let Some(entry) = self.recovery_points.get_mut(&id) {
            entry.hit_count = entry.hit_count.saturating_add(1);
            entry.fresh = false;
            if entry.in_device {
                entry.stamp_device = lambda_d;
            }
            if entry.in_host {
                entry.stamp_host = lambda_h;
            }
            entry.last_access_seq = seq;
            true
        } else {
            false
        }
    }

    /// Pin recovery point `id` and all its dependent `(KV + QSA Index)` pages so active
    /// restores/prefills (`AGENTS = 5`) cannot lose backing pages to concurrent eviction.
    pub fn pin_recovery_point(&mut self, id: u64) -> bool {
        let Some(page_ids) = self.recovery_points.get_mut(&id).map(|entry| {
            entry.pin_count = entry.pin_count.saturating_add(1);
            entry.page_ids.clone()
        }) else {
            return false;
        };
        for pid in page_ids {
            if let Some(page) = self.pages.get_mut(&pid) {
                page.pin_count = page.pin_count.saturating_add(1);
            }
        }
        true
    }

    /// Release one pin on recovery point `id` and its dependent pages.
    /// Guards against underflow: returns `false` without touching shared page pins if `pin_count == 0`.
    pub fn unpin_recovery_point(&mut self, id: u64) -> bool {
        let Some(page_ids) = self.recovery_points.get_mut(&id).and_then(|entry| {
            if entry.pin_count == 0 {
                return None;
            }
            entry.pin_count -= 1;
            Some(entry.page_ids.clone())
        }) else {
            return false;
        };
        for pid in page_ids {
            if let Some(page) = self.pages.get_mut(&pid) {
                page.pin_count = page.pin_count.saturating_sub(1);
            }
        }
        true
    }

    /// Verify that every resident recovery point holds coherent `(GDN + PLE + QSA Index + KV)`
    /// components and a legal RFC-0007 route, all required prefix pages remain resident with exact
    /// per-tier dependency refcounts and pin counts, zero orphan pages leak, and both
    /// `used_device_bytes` and `used_host_bytes` match exact physical residency.
    pub fn verify_coherency(&self) -> bool {
        let mut exp_dev_refs: HashMap<u64, usize> = HashMap::with_capacity(self.pages.len());
        let mut exp_host_refs: HashMap<u64, usize> = HashMap::with_capacity(self.pages.len());
        let mut exp_pins: HashMap<u64, usize> = HashMap::with_capacity(self.pages.len());
        let mut exp_dev_bytes = 0usize;
        let mut exp_host_bytes = 0usize;

        for entry in self.recovery_points.values() {
            if !entry.components.is_coherent(entry.prefix_tokens)
                || (!entry.in_device && !entry.in_host)
                || !self.resolve_route(entry.id).is_memory_ready()
            {
                return false;
            }
            if entry.in_device {
                exp_dev_bytes = exp_dev_bytes.saturating_add(entry.device_state_bytes);
            } else if entry.device_state_bytes != 0 {
                return false;
            }
            if entry.in_host {
                exp_host_bytes = exp_host_bytes.saturating_add(entry.host_state_bytes);
            } else if entry.host_state_bytes != 0 {
                return false;
            }
            for &pid in &entry.page_ids {
                if !self.pages.contains_key(&pid) {
                    return false;
                }
                if entry.in_device {
                    *exp_dev_refs.entry(pid).or_insert(0) += 1;
                }
                if entry.in_host {
                    *exp_host_refs.entry(pid).or_insert(0) += 1;
                }
                if entry.pin_count > 0 {
                    *exp_pins.entry(pid).or_insert(0) += entry.pin_count;
                }
            }
        }
        for (pid, page) in &self.pages {
            let dref = exp_dev_refs.get(pid).copied().unwrap_or(0);
            let href = exp_host_refs.get(pid).copied().unwrap_or(0);
            let pins = exp_pins.get(pid).copied().unwrap_or(0);
            if page.device_refcount != dref
                || page.host_refcount != href
                || page.pin_count != pins
            {
                return false;
            }
            if dref == 0 && href == 0 && pins == 0 {
                return false;
            }
            if dref > 0 {
                exp_dev_bytes = exp_dev_bytes.saturating_add(page.byte_len());
            }
            if href > 0 {
                exp_host_bytes = exp_host_bytes.saturating_add(page.byte_len());
            }
        }
        self.used_device_bytes == exp_dev_bytes && self.used_host_bytes == exp_host_bytes
    }
}
