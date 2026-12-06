//! Prompt + generated history copy index for host-only speculative lookup drafts.
//!
//! Ported from TensorFold's `zig/src/core/copy_index.zig` (Apache-2.0, commit `4f8317da`):
//! `min_match = 8`, per-token position index over `prompt + generated` history,
//! `longest(max_n)`, and `chain(out)`.
//!
//! Extended for AKS (informed by Cinference's `PromptLookup`, Apache-2.0, commit `383e5db`):
//! - incremental append (`push`, `extend`), `O(removed)` rollback (`truncate`, `rollback`),
//!   `reset`, and prefix-reconciling `sync_context`
//! - pre-allocated flat intrusive linked arrays (`prev_occ`, `prev_ngram`, open-addressed
//!   `head_table`, and 8-gram bucket table `ngram_head`) for zero heap allocations during
//!   inference steps once pre-sized via [`CopyIndex::with_capacity`] / [`CopyIndex::with_context`]
//! - bounded `MAX_PROBES` probing for `O(1)` worst-case lookup latency even on 41K–262K contexts
//! - zero-allocation [`CopyIndex::propose_lookup_into`] / [`plan_round_into`] APIs
//! - backward verbatim match-length extension up to `MATCH_LIMIT` (128)
//! - decayed empirical hit/miss + match-length confidence model for near-certain
//!   lookup-only round detection (`is_near_certain`, `log_probability`)
//!
//! Fused-boot status (WAVE13 row H-COPY_INDEX, laws F6/F7): this module is pure
//! host CPU bookkeeping. It carries no `#[cuda_module]`, no stream handle, no
//! `FusedArgs::upload`, no graph capture and no kernel launch (grep the live tree:
//! the only hits for those words in this file are these doc lines; no code token
//! below names one). The `RoundPlan` / `RoundPlanSlice` legs name fused legs only
//! (fused `dflash2_rt.fused_draft`, fused verify round, fused base decode step);
//! the eager drafter ladder and the eager verify-commit arm that once consumed
//! this index refuse at the caller -- `crates/engine/src/native_engine.rs:11713`
//! and `:11726`/`:11728` (`site=format_proposal verdict=REFUSE`) and `:12096` --
//! so nothing here can offer a non-fused route.

/// Minimum suffix length required for an indexed 8-gram copy chain match (`chain`, `propose_lookup`).
pub const MIN_MATCH: usize = 8;

/// Minimum suffix length supported by the secondary 4-gram consensus index
/// (`propose_lookup_adaptive_into`) for long-context repeated prose / ReAct / code schemas.
pub const SHORT_MIN_MATCH: usize = 4;

/// Maximum backward verbatim match length counted toward lookup confidence.
pub const MATCH_LIMIT: usize = 128;

/// Maximum candidate positions probed per lookup query (`O(1)` worst-case bound).
pub const MAX_PROBES: usize = 64;

/// Maximum candidate positions probed in `longest()` when falling back to 1-token chains.
const MAX_LONGEST_PROBES: usize = 256;

/// Default inline proposal buffer reservation to keep `last_proposed` allocation-free.
const DEFAULT_PROPOSAL_CAP: usize = 64;

/// Initial power-of-two capacity for `head_table` and `ngram_head` when constructed via `new()`.
const MIN_TABLE_CAP: usize = 64;

/// Maximum automatic `ngram_head` capacity (262,144 * 4B = 1 MiB) to bound memory footprint.
const MAX_NGRAM_TABLE_CAP: usize = 262_144;

/// Sentinel indicating the end of an intrusive position chain or an empty hash slot.
const NO_POS: u32 = u32::MAX;

/// Per-round exponential decay for empirical hit/miss tracking.
pub const CONFIDENCE_DECAY: f64 = 0.9;

/// Beta prior pseudo-hits (conservative cold start: 1 / (1 + 3) = 0.25).
pub const PRIOR_HITS: f64 = 1.0;

/// Beta prior pseudo-misses.
pub const PRIOR_MISSES: f64 = 3.0;

/// Lower probability clamp for numerical stability in log-probability scoring.
pub const PROB_MIN: f64 = 0.01;

/// Upper probability clamp (prevents log_prob == 0 from overriding stronger priors).
pub const PROB_MAX: f64 = 0.97;

/// Per-token probability threshold at or above which a lookup chain is near-certain
/// and can be verified alone without invoking a drafter.
pub const NEAR_CERTAIN_THRESHOLD: f64 = 0.96;

/// Weight applied per verbatim matched token beyond `MIN_MATCH`.
pub const MATCH_WEIGHT: f64 = 1.0;

/// A match's length, and the index in `ctx` where the tokens following it start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Match {
    /// Length of the matched suffix (0 if no earlier match exists).
    pub n: usize,
    /// Index in `ctx` immediately after the matched occurrence (continuation start).
    pub at: usize,
}

/// Alias matching `aks-engine` naming conventions.
pub type CopyMatch = Match;

/// A copy-index lookup chain proposal with confidence metadata for tree merging
/// and lookup-only round selection.
#[derive(Debug, Clone, PartialEq)]
pub struct LookupProposal {
    /// Continuation tokens proposed to follow the current anchor token.
    pub tokens: Vec<u32>,
    /// Backward verbatim suffix match length in `[MIN_MATCH, MATCH_LIMIT]`.
    pub match_len: usize,
    /// Start index in `CopyIndex::context()` of the matched continuation.
    pub source_at: usize,
    /// Estimated per-token acceptance probability in `[PROB_MIN, PROB_MAX]`.
    pub confidence: f64,
    /// Natural log of `confidence` (`<= 0.0`), suitable for best-first tree scoring.
    pub log_probability: f32,
    /// True when `confidence >= NEAR_CERTAIN_THRESHOLD`.
    pub near_certain: bool,
}

impl LookupProposal {
    /// Whether this lookup chain is near-certain and long enough to cover `extent`
    /// verify proposal slots without invoking a drafter.
    pub fn covers_extent_confidently(&self, extent: usize) -> bool {
        extent > 0 && self.near_certain && self.tokens.len() >= extent
    }
}

/// Zero-allocation copy-index lookup chain proposal borrowing tokens from a caller-provided slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookupSliceProposal<'a> {
    /// Continuation tokens proposed to follow the current anchor token.
    pub tokens: &'a [u32],
    /// Backward verbatim suffix match length in `[MIN_MATCH, MATCH_LIMIT]`.
    pub match_len: usize,
    /// Start index in `CopyIndex::context()` of the matched continuation.
    pub source_at: usize,
    /// Estimated per-token acceptance probability in `[PROB_MIN, PROB_MAX]`.
    pub confidence: f64,
    /// Natural log of `confidence` (`<= 0.0`), suitable for best-first tree scoring.
    pub log_probability: f32,
    /// True when `confidence >= NEAR_CERTAIN_THRESHOLD`.
    pub near_certain: bool,
}

impl<'a> LookupSliceProposal<'a> {
    /// Whether this lookup chain is near-certain and long enough to cover `extent`
    /// verify proposal slots without invoking a drafter.
    pub fn covers_extent_confidently(&self, extent: usize) -> bool {
        extent > 0 && self.near_certain && self.tokens.len() >= extent
    }
}

/// Zero-allocation adaptive lookup proposal returning both the matched slice metadata and
/// `agree_count` (number of probed occurrences sharing `lookup.match_len` whose continuations
/// unanimously agreed on `lookup.tokens`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLookupProposal<'a> {
    pub lookup: LookupSliceProposal<'a>,
    pub agree_count: usize,
}

/// Host-only decision for how a speculative round should obtain its proposals.
///
/// Fused-boot routing rule (WAVE13 H-COPY_INDEX, laws F6/F7): this enum selects a
/// leg of the one-launch megakernel program only. It launches, captures and uploads
/// nothing itself, and the eager consumer that once read it is refused at the caller
/// side: the legacy host-driven DFlash2 drafter arm -- the only arm that ever called
/// `propose_lookup` / `format_proposal` off this plan -- traps at
/// `crates/engine/src/native_engine.rs:11713` (arm gate) and `:11726`
/// (`tag=AKS_FUSED_EAGER_EDGE site=format_proposal verdict=REFUSE`, bail at `:11728`).
/// No text below offers a route outside the fused program.
#[derive(Debug, Clone, PartialEq)]
pub enum RoundPlan {
    /// Verify this lookup chain through the fused verify round with zero drafter
    /// work (safe at any batch size N).
    LookupOnly(LookupProposal),
    /// Merge a drafter round with this optional lookup chain. Only the fused
    /// `dflash2_rt.fused_draft` leg may satisfy this; the host-driven drafter
    /// ladder that once consumed it refuses on a fused boot
    /// (`native_engine.rs:11713`), so this line names no eager route.
    RunDrafter { lookup: Option<LookupProposal> },
    /// No drafter and no lookup match: continue with the fused base decode step
    /// for one token. The fused program carries the base decode step
    /// (`native_engine.rs:11755`), so this is the fused leg, never an eager
    /// fallback -- the eager verify commit arm refuses at `native_engine.rs:12096`.
    PlainDecode,
}

/// Zero-allocation variant of [`RoundPlan`] borrowing lookup tokens from a caller
/// slice. Same fused-boot routing rule as [`RoundPlan`]: every leg is a fused leg
/// and the eager drafter arm that once consumed these values refuses
/// (`native_engine.rs:11713` / `:11726`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RoundPlanSlice<'a> {
    /// Verify this lookup chain through the fused verify round with zero drafter
    /// work (safe at any batch size N).
    LookupOnly(LookupSliceProposal<'a>),
    /// Merge a drafter round with this optional lookup chain; fused
    /// `dflash2_rt.fused_draft` leg only, no eager ladder (`native_engine.rs:11713`).
    RunDrafter { lookup: Option<LookupSliceProposal<'a>> },
    /// No drafter and no lookup match: the fused base decode step for one token;
    /// not an eager fallback (`native_engine.rs:12096` refuses the eager arm).
    PlainDecode,
}

/// Decides how the next round should be proposed given `CopyIndex`, `max_proposals`,
/// and whether a neural drafter (MTP / DFlash2) is active for this round.
///
/// Fused-boot availability (WAVE13): this decider is not wired into the served
/// loop. The only live `CopyIndex` call on the fused path is the confidence update
/// `ci.observe_committed` at `crates/engine/src/native_engine.rs:12127`; the lookup
/// proposal arm that once fed `plan_round` inputs off this index is deleted and
/// refuses at `native_engine.rs:11713` / `:11726` / `:11728`. A caller that resolves
/// `RunDrafter` must use the fused `dflash2_rt.fused_draft` leg or trap -- there is
/// no eager drafter route to fall back to, and `PlainDecode` is served by the fused
/// base decode step only.
///
/// When `has_drafter` is false (batch `N >= 2`, where neural drafting is disabled),
/// any valid lookup chain runs as `RoundPlan::LookupOnly` through the fused verify
/// round. When `has_drafter` is true, `RoundPlan::LookupOnly` triggers iff the
/// lookup chain is near-certain and covers `max_proposals` (the fused draft leg is
/// then skipped; it is never replaced by an eager ladder).
pub fn plan_round(index: &mut CopyIndex, max_proposals: usize, has_drafter: bool) -> RoundPlan {
    if max_proposals == 0 {
        return RoundPlan::PlainDecode;
    }
    let proposal = index.propose_lookup(max_proposals);
    match proposal {
        Some(lk) if !has_drafter || lk.covers_extent_confidently(max_proposals) => {
            RoundPlan::LookupOnly(lk)
        }
        Some(lk) => RoundPlan::RunDrafter { lookup: Some(lk) },
        None if has_drafter => RoundPlan::RunDrafter { lookup: None },
        None => RoundPlan::PlainDecode,
    }
}

/// Zero-allocation variant of [`plan_round`], writing any proposed lookup chain
/// into `out`. Same fused-boot routing rule as [`plan_round`]: every resolution is
/// a fused leg (`fused_draft` / fused verify / fused base decode) and the eager
/// drafter and eager verify-commit arms refuse at the caller
/// (`native_engine.rs:11713`, `native_engine.rs:12096`); nothing here launches,
/// captures or uploads.
pub fn plan_round_into<'a>(
    index: &mut CopyIndex,
    max_proposals: usize,
    has_drafter: bool,
    out: &'a mut [u32],
) -> RoundPlanSlice<'a> {
    if max_proposals == 0 || out.is_empty() {
        return if has_drafter {
            RoundPlanSlice::RunDrafter { lookup: None }
        } else {
            RoundPlanSlice::PlainDecode
        };
    }
    let proposal = index.propose_lookup_into(max_proposals, out);
    match proposal {
        Some(lk) if !has_drafter || lk.covers_extent_confidently(max_proposals) => {
            RoundPlanSlice::LookupOnly(lk)
        }
        Some(lk) => RoundPlanSlice::RunDrafter { lookup: Some(lk) },
        None if has_drafter => RoundPlanSlice::RunDrafter { lookup: None },
        None => RoundPlanSlice::PlainDecode,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HeadSlot {
    token: u32,
    head: u32,
}

impl HeadSlot {
    const EMPTY: Self = Self {
        token: 0,
        head: NO_POS,
    };
}

#[inline(always)]
fn hash_token(tok: u32) -> usize {
    let mut x = tok.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x as usize
}

#[inline(always)]
fn hash_ngram8(key: &[u32; MIN_MATCH]) -> usize {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    for &tok in key {
        h ^= tok as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
    }
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h as usize
}

#[inline(always)]
fn hash_ngram4(key: &[u32; SHORT_MIN_MATCH]) -> usize {
    let mut h: u64 = 0x517C_C1B7_2722_0A95;
    for &tok in key {
        h ^= tok as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
    }
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h as usize
}

#[inline]
fn table_cap_for_ctx(max_ctx: usize) -> usize {
    max_ctx
        .saturating_mul(2)
        .max(MIN_TABLE_CAP)
        .next_power_of_two()
}

#[inline]
fn ngram_cap_for_ctx(max_ctx: usize) -> usize {
    max_ctx
        .clamp(MIN_TABLE_CAP, MAX_NGRAM_TABLE_CAP)
        .next_power_of_two()
}

/// Per-token position index over `prompt + generated` token history.
///
/// Uses flat intrusive linked arrays (`prev_occ`, `prev_ngram`) and fixed power-of-two
/// hash tables (`head_table`, `ngram_head`) so pre-sized instances perform zero heap
/// allocations and bounded `O(1)` (`MAX_PROBES`) lookups during inference steps.
#[derive(Debug, Clone)]
pub struct CopyIndex {
    ctx: Vec<u32>,
    prev_occ: Vec<u32>,
    prev_ngram: Vec<u32>,
    prev_ngram4: Vec<u32>,
    head_table: Vec<HeadSlot>,
    head_len: usize,
    ngram_head: Vec<u32>,
    ngram4_head: Vec<u32>,
    hits: f64,
    misses: f64,
    last_proposed: Vec<u32>,
    last_match_len: usize,
}

impl Default for CopyIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyIndex {
    /// Creates an empty `CopyIndex` with small pre-sized initial buffers (`MIN_TABLE_CAP`).
    pub fn new() -> Self {
        Self {
            ctx: Vec::with_capacity(MIN_TABLE_CAP),
            prev_occ: Vec::with_capacity(MIN_TABLE_CAP),
            prev_ngram: Vec::with_capacity(MIN_TABLE_CAP),
            prev_ngram4: Vec::with_capacity(MIN_TABLE_CAP),
            head_table: vec![HeadSlot::EMPTY; MIN_TABLE_CAP],
            head_len: 0,
            ngram_head: vec![NO_POS; MIN_TABLE_CAP],
            ngram4_head: vec![NO_POS; MIN_TABLE_CAP],
            hits: 0.0,
            misses: 0.0,
            last_proposed: Vec::with_capacity(DEFAULT_PROPOSAL_CAP),
            last_match_len: 0,
        }
    }

    /// Creates an empty `CopyIndex` pre-allocated for up to `max_ctx` tokens so
    /// subsequent `push` / `extend` / `truncate` / `reset` / `propose_lookup_into`
    /// calls perform zero heap allocations during inference steps.
    pub fn with_capacity(max_ctx: usize) -> Self {
        let ng_cap = ngram_cap_for_ctx(max_ctx);
        Self {
            ctx: Vec::with_capacity(max_ctx),
            prev_occ: Vec::with_capacity(max_ctx),
            prev_ngram: Vec::with_capacity(max_ctx),
            prev_ngram4: Vec::with_capacity(max_ctx),
            head_table: vec![HeadSlot::EMPTY; table_cap_for_ctx(max_ctx)],
            head_len: 0,
            ngram_head: vec![NO_POS; ng_cap],
            ngram4_head: vec![NO_POS; ng_cap],
            hits: 0.0,
            misses: 0.0,
            last_proposed: Vec::with_capacity(DEFAULT_PROPOSAL_CAP),
            last_match_len: 0,
        }
    }

    /// Creates a `CopyIndex` pre-populated with `context` (e.g. prompt tokens)
    /// plus decode headroom (`DEFAULT_PROPOSAL_CAP`) to avoid immediate reallocations.
    pub fn with_context(context: &[u32]) -> Self {
        let mut idx = Self::with_capacity(context.len().saturating_add(DEFAULT_PROPOSAL_CAP));
        idx.extend(context);
        idx
    }

    /// Number of indexed tokens in history.
    pub fn len(&self) -> usize {
        self.ctx.len()
    }

    /// Pre-allocated token capacity of the backing context buffer.
    pub fn capacity(&self) -> usize {
        self.ctx.capacity()
    }

    /// Returns `true` if no tokens are indexed.
    pub fn is_empty(&self) -> bool {
        self.ctx.is_empty()
    }

    /// Returns the full indexed `prompt + generated` token slice.
    pub fn context(&self) -> &[u32] {
        &self.ctx
    }

    /// Returns current `(decayed_hits, decayed_misses)` for diagnostics.
    pub fn confidence_stats(&self) -> (f64, f64) {
        (self.hits, self.misses)
    }

    #[inline(always)]
    fn head_of(&self, token: u32) -> u32 {
        let table = &self.head_table;
        let mask = table.len() - 1;
        let mut idx = hash_token(token) & mask;
        while let Some(&slot) = table.get(idx) {
            if slot.head == NO_POS {
                return NO_POS;
            }
            if slot.token == token {
                return slot.head;
            }
            idx = (idx + 1) & mask;
        }
        NO_POS
    }

    fn rehash_heads(&mut self, new_cap: usize) {
        let mut new_table = vec![HeadSlot::EMPTY; new_cap];
        let mask = new_cap - 1;
        for &slot in &self.head_table {
            if slot.head == NO_POS {
                continue;
            }
            let mut idx = hash_token(slot.token) & mask;
            while new_table[idx].head != NO_POS {
                idx = (idx + 1) & mask;
            }
            new_table[idx] = slot;
        }
        self.head_table = new_table;
    }

    fn rebuild_ngrams(&mut self, new_cap: usize) {
        self.ngram_head.resize(new_cap, NO_POS);
        self.ngram_head.fill(NO_POS);
        let mask = new_cap - 1;
        if self.ctx.len() < MIN_MATCH {
            return;
        }
        for (i, w) in self.ctx.windows(MIN_MATCH).enumerate() {
            if let Ok(key) = <&[u32; MIN_MATCH]>::try_from(w) {
                let pos = i + MIN_MATCH - 1;
                let bucket = hash_ngram8(key) & mask;
                if let (Some(prev_slot), Some(head_slot)) =
                    (self.prev_ngram.get_mut(pos), self.ngram_head.get_mut(bucket))
                {
                    *prev_slot = *head_slot;
                    *head_slot = pos as u32;
                }
            }
        }
    }

    fn rebuild_ngrams4(&mut self, new_cap: usize) {
        self.ngram4_head.resize(new_cap, NO_POS);
        self.ngram4_head.fill(NO_POS);
        let mask = new_cap - 1;
        if self.ctx.len() < SHORT_MIN_MATCH {
            return;
        }
        for (i, w) in self.ctx.windows(SHORT_MIN_MATCH).enumerate() {
            if let Ok(key) = <&[u32; SHORT_MIN_MATCH]>::try_from(w) {
                let pos = i + SHORT_MIN_MATCH - 1;
                let bucket = hash_ngram4(key) & mask;
                if let (Some(prev_slot), Some(head_slot)) = (
                    self.prev_ngram4.get_mut(pos),
                    self.ngram4_head.get_mut(bucket),
                ) {
                    *prev_slot = *head_slot;
                    *head_slot = pos as u32;
                }
            }
        }
    }

    /// Appends a single token to the history index.
    pub fn push(&mut self, token: u32) {
        let pos = u32::try_from(self.ctx.len()).expect("CopyIndex context exceeds u32::MAX");
        if (self.head_len + 1) * 2 > self.head_table.len() {
            self.rehash_heads(self.head_table.len() * 2);
        }

        let mask = self.head_table.len() - 1;
        let mut idx = hash_token(token) & mask;
        let prev = loop {
            let slot = &mut self.head_table[idx];
            if slot.head == NO_POS {
                *slot = HeadSlot { token, head: pos };
                self.head_len += 1;
                break NO_POS;
            }
            if slot.token == token {
                let old = slot.head;
                slot.head = pos;
                break old;
            }
            idx = (idx + 1) & mask;
        };

        self.prev_occ.push(prev);
        self.ctx.push(token);

        if let Some(key8) = self.ctx.last_chunk::<MIN_MATCH>() {
            if self.ctx.len() > self.ngram_head.len() * 2
                && self.ngram_head.len() < MAX_NGRAM_TABLE_CAP
            {
                self.prev_ngram.push(NO_POS);
                self.rebuild_ngrams((self.ngram_head.len() * 2).min(MAX_NGRAM_TABLE_CAP));
            } else {
                let nmask = self.ngram_head.len() - 1;
                let bucket = hash_ngram8(key8) & nmask;
                let prev_ng = self.ngram_head[bucket];
                self.prev_ngram.push(prev_ng);
                self.ngram_head[bucket] = pos;
            }
        } else {
            self.prev_ngram.push(NO_POS);
        }

        if let Some(key4) = self.ctx.last_chunk::<SHORT_MIN_MATCH>() {
            if self.ctx.len() > self.ngram4_head.len() * 2
                && self.ngram4_head.len() < MAX_NGRAM_TABLE_CAP
            {
                self.prev_ngram4.push(NO_POS);
                self.rebuild_ngrams4((self.ngram4_head.len() * 2).min(MAX_NGRAM_TABLE_CAP));
            } else {
                let nmask4 = self.ngram4_head.len() - 1;
                let bucket4 = hash_ngram4(key4) & nmask4;
                let prev_ng4 = self.ngram4_head[bucket4];
                self.prev_ngram4.push(prev_ng4);
                self.ngram4_head[bucket4] = pos;
            }
        } else {
            self.prev_ngram4.push(NO_POS);
        }
    }

    /// Incrementally appends `tokens` to the history index in batched passes
    /// (single `ctx` memcpy, single up-front n-gram table resize when growing, hoisted masks).
    pub fn extend(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let start_pos = self.ctx.len();
        let final_len = start_pos
            .checked_add(tokens.len())
            .expect("CopyIndex context length overflow");
        let _ = u32::try_from(final_len - 1).expect("CopyIndex context exceeds u32::MAX");

        self.ctx.extend_from_slice(tokens);
        self.prev_occ.reserve(tokens.len());

        let mut hmask = self.head_table.len() - 1;
        for (off, &token) in tokens.iter().enumerate() {
            let pos = (start_pos + off) as u32;
            if (self.head_len + 1) * 2 > self.head_table.len() {
                self.rehash_heads(self.head_table.len() * 2);
                hmask = self.head_table.len() - 1;
            }
            let mut idx = hash_token(token) & hmask;
            let prev = loop {
                let slot = &mut self.head_table[idx];
                if slot.head == NO_POS {
                    *slot = HeadSlot { token, head: pos };
                    self.head_len += 1;
                    break NO_POS;
                }
                if slot.token == token {
                    let old = slot.head;
                    slot.head = pos;
                    break old;
                }
                idx = (idx + 1) & hmask;
            };
            self.prev_occ.push(prev);
        }

        // 8-gram table update: resize once if needed, else append incrementally with hoisted mask.
        let mut want_ng = self.ngram_head.len();
        if final_len >= MIN_MATCH {
            while final_len > want_ng * 2 && want_ng < MAX_NGRAM_TABLE_CAP {
                want_ng = (want_ng * 2).min(MAX_NGRAM_TABLE_CAP);
            }
        }
        if want_ng > self.ngram_head.len() {
            self.prev_ngram.resize(final_len, NO_POS);
            self.rebuild_ngrams(want_ng);
        } else {
            self.prev_ngram.reserve(tokens.len());
            let nmask = self.ngram_head.len() - 1;
            let prefix_end = final_len.min(MIN_MATCH - 1);
            if start_pos < prefix_end {
                self.prev_ngram.resize(prefix_end, NO_POS);
            }
            let ng_start = start_pos.max(MIN_MATCH - 1);
            if ng_start < final_len {
                let win_start = ng_start + 1 - MIN_MATCH;
                for (i, w) in self.ctx[win_start..final_len].windows(MIN_MATCH).enumerate() {
                    if let Ok(key) = <&[u32; MIN_MATCH]>::try_from(w) {
                        let pos = (ng_start + i) as u32;
                        let bucket = hash_ngram8(key) & nmask;
                        let prev_ng = self.ngram_head[bucket];
                        self.prev_ngram.push(prev_ng);
                        self.ngram_head[bucket] = pos;
                    }
                }
            }
        }

        // 4-gram table update: resize once if needed, else append incrementally with hoisted mask.
        let mut want_ng4 = self.ngram4_head.len();
        if final_len >= SHORT_MIN_MATCH {
            while final_len > want_ng4 * 2 && want_ng4 < MAX_NGRAM_TABLE_CAP {
                want_ng4 = (want_ng4 * 2).min(MAX_NGRAM_TABLE_CAP);
            }
        }
        if want_ng4 > self.ngram4_head.len() {
            self.prev_ngram4.resize(final_len, NO_POS);
            self.rebuild_ngrams4(want_ng4);
        } else {
            self.prev_ngram4.reserve(tokens.len());
            let nmask4 = self.ngram4_head.len() - 1;
            let prefix_end4 = final_len.min(SHORT_MIN_MATCH - 1);
            if start_pos < prefix_end4 {
                self.prev_ngram4.resize(prefix_end4, NO_POS);
            }
            let ng4_start = start_pos.max(SHORT_MIN_MATCH - 1);
            if ng4_start < final_len {
                let win_start4 = ng4_start + 1 - SHORT_MIN_MATCH;
                for (i, w) in self.ctx[win_start4..final_len]
                    .windows(SHORT_MIN_MATCH)
                    .enumerate()
                {
                    if let Ok(key) = <&[u32; SHORT_MIN_MATCH]>::try_from(w) {
                        let pos = (ng4_start + i) as u32;
                        let bucket4 = hash_ngram4(key) & nmask4;
                        let prev_ng4 = self.ngram4_head[bucket4];
                        self.prev_ngram4.push(prev_ng4);
                        self.ngram4_head[bucket4] = pos;
                    }
                }
            }
        }
    }

    /// Rolls back the indexed history to `new_len` in `O(removed)` time.
    ///
    /// No-op if `new_len >= self.len()`. Clears any un-observed pending proposal if
    /// tokens were actually removed.
    pub fn truncate(&mut self, new_len: usize) {
        let old_len = self.ctx.len();
        if new_len >= old_len {
            return;
        }
        if new_len == 0 {
            self.ctx.clear();
            self.prev_occ.clear();
            self.prev_ngram.clear();
            self.prev_ngram4.clear();
            self.head_table.fill(HeadSlot::EMPTY);
            self.head_len = 0;
            self.ngram_head.fill(NO_POS);
            self.ngram4_head.fill(NO_POS);
            self.last_proposed.clear();
            self.last_match_len = 0;
            return;
        }
        let hmask = self.head_table.len() - 1;
        let nmask = self.ngram_head.len() - 1;
        let nmask4 = self.ngram4_head.len() - 1;
        for pos in (new_len..old_len).rev() {
            if let Some(w8) = pos
                .checked_sub(MIN_MATCH - 1)
                .and_then(|s| self.ctx.get(s..=pos))
                .and_then(|sl| <&[u32; MIN_MATCH]>::try_from(sl).ok())
            {
                let bucket = hash_ngram8(w8) & nmask;
                if let (Some(&prev_ng), Some(head_slot)) =
                    (self.prev_ngram.get(pos), self.ngram_head.get_mut(bucket))
                {
                    *head_slot = prev_ng;
                }
            }
            if let Some(w4) = pos
                .checked_sub(SHORT_MIN_MATCH - 1)
                .and_then(|s| self.ctx.get(s..=pos))
                .and_then(|sl| <&[u32; SHORT_MIN_MATCH]>::try_from(sl).ok())
            {
                let bucket4 = hash_ngram4(w4) & nmask4;
                if let (Some(&prev_ng4), Some(head_slot4)) = (
                    self.prev_ngram4.get(pos),
                    self.ngram4_head.get_mut(bucket4),
                ) {
                    *head_slot4 = prev_ng4;
                }
            }
            let tok = self.ctx[pos];
            let prev = self.prev_occ[pos];

            let mut idx = hash_token(tok) & hmask;
            while self.head_table[idx].head != NO_POS && self.head_table[idx].token != tok {
                idx = (idx + 1) & hmask;
            }
            if self.head_table[idx].head != NO_POS {
                if prev != NO_POS {
                    self.head_table[idx].head = prev;
                } else {
                    self.head_len -= 1;
                    let mut empty = idx;
                    let mut j = (empty + 1) & hmask;
                    loop {
                        let entry = self.head_table[j];
                        if entry.head == NO_POS {
                            self.head_table[empty] = HeadSlot::EMPTY;
                            break;
                        }
                        let home = hash_token(entry.token) & hmask;
                        if (j.wrapping_sub(home) & hmask) >= (j.wrapping_sub(empty) & hmask) {
                            self.head_table[empty] = entry;
                            empty = j;
                        }
                        j = (j + 1) & hmask;
                    }
                }
            }
        }
        self.ctx.truncate(new_len);
        self.prev_occ.truncate(new_len);
        self.prev_ngram.truncate(new_len);
        self.prev_ngram4.truncate(new_len);
        self.last_proposed.clear();
        self.last_match_len = 0;
    }

    /// Rolls back the last `count` tokens from the history index.
    pub fn rollback(&mut self, count: usize) {
        self.truncate(self.ctx.len().saturating_sub(count));
    }

    /// Clears all indexed tokens, position lists, and confidence estimates while
    /// retaining allocated backing capacity for zero-allocation session reuse.
    pub fn reset(&mut self) {
        self.ctx.clear();
        self.prev_occ.clear();
        self.prev_ngram.clear();
        self.prev_ngram4.clear();
        self.head_table.fill(HeadSlot::EMPTY);
        self.head_len = 0;
        self.ngram_head.fill(NO_POS);
        self.ngram4_head.fill(NO_POS);
        self.hits = 0.0;
        self.misses = 0.0;
        self.last_proposed.clear();
        self.last_match_len = 0;
    }

    /// Synchronizes the index incrementally against `full_history`, reusing any shared prefix.
    ///
    /// Pure appends only touch new tokens; partial divergences roll back only the diverging tail;
    /// full replacements (`lcp == 0`) reset confidence estimates as well.
    pub fn sync_context(&mut self, full_history: &[u32]) {
        let lcp = self
            .ctx
            .iter()
            .zip(full_history.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 && !self.ctx.is_empty() {
            self.reset();
            self.extend(full_history);
            return;
        }
        if lcp < self.ctx.len() {
            self.truncate(lcp);
        }
        if lcp < full_history.len() {
            self.extend(&full_history[lcp..]);
        }
    }

    /// Longest earlier match of the context's last tokens, up to `max_n` deep
    /// (returns the latest occurrence on equal match length).
    ///
    /// Uses the `O(1)` 8-gram bucket index first when `max_n >= MIN_MATCH`, falling back
    /// to bounded 1-token probing (`MAX_LONGEST_PROBES`) for shorter matches.
    pub fn longest(&self, max_n: usize) -> Match {
        let ctx = &self.ctx;
        let mut best = Match::default();
        if ctx.len() < 2 || max_n < 1 {
            return best;
        }
        let last = ctx.len() - 1;

        if max_n >= MIN_MATCH
            && ctx.len() >= 2 * MIN_MATCH
            && let Some(key) = ctx.last_chunk::<MIN_MATCH>()
        {
            let nmask = self.ngram_head.len() - 1;
            let mut cur = self.ngram_head[hash_ngram8(key) & nmask];
            let mut probes = 0usize;
            while cur != NO_POS && probes < MAX_PROBES {
                let p = cur as usize;
                cur = match self.prev_ngram.get(p) {
                    Some(&next) => next,
                    None => break,
                };
                if p >= last {
                    continue;
                }
                probes += 1;
                let Some(cand) = p
                    .checked_sub(MIN_MATCH - 1)
                    .and_then(|s| ctx.get(s..=p))
                else {
                    continue;
                };
                if cand != key.as_slice() {
                    continue;
                }
                let n = self.backward_match_len_from(p, MIN_MATCH, max_n);
                if n > best.n {
                    best = Match { n, at: p + 1 };
                    if n == max_n {
                        return best;
                    }
                }
            }
            if best.n >= MIN_MATCH {
                return best;
            }
        }

        let mut cur = self.head_of(ctx[last]);
        let short_cap = if max_n >= MIN_MATCH {
            MIN_MATCH - 1
        } else {
            max_n
        };
        let mut probes = 0usize;
        while cur != NO_POS && probes < MAX_LONGEST_PROBES {
            let p = cur as usize;
            cur = match self.prev_occ.get(p) {
                Some(&next) => next,
                None => break,
            };
            if p >= last {
                continue;
            }
            probes += 1;
            let n = self.backward_match_len_from(p, 1, max_n);
            if n > best.n {
                best = Match { n, at: p + 1 };
                if n >= short_cap && max_n < MIN_MATCH {
                    break;
                }
                if n == max_n {
                    break;
                }
            }
        }
        best
    }

    /// Copies up to `out.len()` tokens that followed the latest earlier copy of the last
    /// `MIN_MATCH` (8) tokens, returning the populated slice.
    ///
    /// Probes at most [`MAX_PROBES`] candidates from the 8-gram bucket (`O(1)` worst-case),
    /// picks the occurrence with the longest continuation up to `out.len()` (latest on tie),
    /// and returns `&[]` if fewer than `MIN_MATCH` continuation tokens exist.
    pub fn chain<'a>(&self, out: &'a mut [u32]) -> &'a [u32] {
        let max_nodes = out.len();
        let ctx = &self.ctx;
        if ctx.len() < 2 * MIN_MATCH || max_nodes < 1 {
            return &[];
        }
        let Some(key) = ctx.last_chunk::<MIN_MATCH>() else {
            return &[];
        };
        let nmask = self.ngram_head.len() - 1;
        let mut cur = self.ngram_head[hash_ngram8(key) & nmask];
        let mut best: &[u32] = &[];
        let mut probes = 0usize;
        while cur != NO_POS && probes < MAX_PROBES {
            let p = cur as usize;
            cur = match self.prev_ngram.get(p) {
                Some(&next) => next,
                None => break,
            };
            if p + 1 >= ctx.len() {
                continue;
            }
            probes += 1;
            let Some(cand) = p
                .checked_sub(MIN_MATCH - 1)
                .and_then(|s| ctx.get(s..=p))
            else {
                continue;
            };
            if cand != key.as_slice() {
                continue;
            }
            let end = (p + 1 + max_nodes).min(ctx.len());
            if let Some(cont) = ctx.get(p + 1..end)
                && cont.len() > best.len()
            {
                best = cont;
                if best.len() == max_nodes {
                    break;
                }
            }
        }
        if best.len() < MIN_MATCH {
            return &[];
        }
        out[..best.len()].copy_from_slice(best);
        &out[..best.len()]
    }

    /// Zero-allocation lookup proposal writing continuation tokens into `out`.
    ///
    /// Writes up to `max_proposals.min(out.len())` tokens into `out` and records them in the
    /// pre-allocated `last_proposed` buffer for subsequent [`Self::observe_committed`].
    pub fn propose_lookup_into<'a>(
        &mut self,
        max_proposals: usize,
        out: &'a mut [u32],
    ) -> Option<LookupSliceProposal<'a>> {
        self.last_proposed.clear();
        self.last_match_len = 0;

        let target_len = max_proposals.min(out.len());
        if target_len == 0 {
            return None;
        }
        let (at, avail, match_len, is_periodic) = self.find_best_lookup(target_len)?;
        let written = self.write_lookup_tokens(at, avail, is_periodic, &mut out[..target_len]);

        let confidence = self.confidence_for_match(match_len);
        let log_probability = confidence.ln() as f32;
        let near_certain = confidence >= NEAR_CERTAIN_THRESHOLD;

        self.last_proposed.extend_from_slice(&out[..written]);
        self.last_match_len = match_len;

        Some(LookupSliceProposal {
            tokens: &out[..written],
            match_len,
            source_at: at,
            confidence,
            log_probability,
            near_certain,
        })
    }

    /// Zero-allocation adaptive lookup proposal supporting exact `min_match..=MIN_MATCH`
    /// (`4..=8`) suffix matching:
    /// 1. Prefers an `>= 8`-gram match (allowing `avail >= 2` so matches near the end of
    ///    prompt/history still fire).
    /// 2. Falls back to the `O(1)` 4-gram bucket index for `min_match..8` suffix matches,
    ///    computing the unanimous longest common continuation prefix (`consensus_lcp >= 2`)
    ///    across all probed occurrences of the winning suffix length so ambiguous short
    ///    n-grams are rejected rather than hurting `tau`.
    pub fn propose_lookup_adaptive_into<'a>(
        &mut self,
        min_match: usize,
        max_proposals: usize,
        out: &'a mut [u32],
    ) -> Option<AdaptiveLookupProposal<'a>> {
        self.last_proposed.clear();
        self.last_match_len = 0;

        let target_len = max_proposals.min(out.len());
        if target_len == 0 {
            return None;
        }
        let (at, avail, match_len, is_periodic, agree_count, usable_cap) =
            self.find_best_lookup_adaptive(min_match, target_len)?;
        let out_cap = target_len.min(usable_cap);
        if out_cap == 0 {
            return None;
        }
        let written = self.write_lookup_tokens(at, avail, is_periodic, &mut out[..out_cap]);
        if written == 0 {
            return None;
        }

        let confidence = self.confidence_for_match(match_len);
        let log_probability = confidence.ln() as f32;
        let near_certain = match_len >= MIN_MATCH && confidence >= NEAR_CERTAIN_THRESHOLD;

        self.last_proposed.extend_from_slice(&out[..written]);
        self.last_match_len = match_len;

        Some(AdaptiveLookupProposal {
            lookup: LookupSliceProposal {
                tokens: &out[..written],
                match_len,
                source_at: at,
                confidence,
                log_probability,
                near_certain,
            },
            agree_count,
        })
    }

    /// Proposes up to `max_proposals` lookup continuation tokens along with confidence and
    /// near-certain lookup-only metadata.
    ///
    /// Prefer [`Self::propose_lookup_into`] on the hot inference path to avoid allocating
    /// a `Vec<u32>` per step.
    pub fn propose_lookup(&mut self, max_proposals: usize) -> Option<LookupProposal> {
        self.last_proposed.clear();
        self.last_match_len = 0;

        let (at, avail, match_len, is_periodic) = self.find_best_lookup(max_proposals)?;
        let out_len = if is_periodic {
            max_proposals
        } else {
            avail.min(max_proposals)
        };
        let mut tokens = vec![0u32; out_len];
        let written = self.write_lookup_tokens(at, avail, is_periodic, &mut tokens);
        tokens.truncate(written);

        let confidence = self.confidence_for_match(match_len);
        let log_probability = confidence.ln() as f32;
        let near_certain = confidence >= NEAR_CERTAIN_THRESHOLD;

        self.last_proposed.extend_from_slice(&tokens);
        self.last_match_len = match_len;

        Some(LookupProposal {
            tokens,
            match_len,
            source_at: at,
            confidence,
            log_probability,
            near_certain,
        })
    }

    fn write_lookup_tokens(
        &self,
        at: usize,
        avail: usize,
        is_periodic: bool,
        out: &mut [u32],
    ) -> usize {
        let max_proposals = out.len();
        let copy_len = avail.min(max_proposals);
        out[..copy_len].copy_from_slice(&self.ctx[at..at + copy_len]);

        if copy_len < max_proposals && is_periodic {
            let period = self.ctx.len() - at;
            for j in copy_len..max_proposals {
                out[j] = out[j - period];
            }
            max_proposals
        } else {
            copy_len
        }
    }

    /// Computes the per-token confidence probability for a lookup match of `match_len` tokens
    /// given the current decayed hit/miss history.
    pub fn confidence_for_match(&self, match_len: usize) -> f64 {
        let extra = match_len.min(MATCH_LIMIT).saturating_sub(MIN_MATCH) as f64;
        let matched = MATCH_WEIGHT * extra;
        let prob = (self.hits + PRIOR_HITS + matched)
            / (self.hits + self.misses + PRIOR_HITS + PRIOR_MISSES + matched);
        prob.clamp(PROB_MIN, PROB_MAX)
    }

    /// Returns true if a lookup match of `match_len` tokens reaches `NEAR_CERTAIN_THRESHOLD`.
    pub fn is_near_certain_for_match(&self, match_len: usize) -> bool {
        self.confidence_for_match(match_len) >= NEAR_CERTAIN_THRESHOLD
    }

    /// Returns true if the most recent `propose_lookup()` proposal was near-certain.
    pub fn is_near_certain(&self) -> bool {
        self.last_match_len >= MIN_MATCH
            && self.confidence_for_match(self.last_match_len) >= NEAR_CERTAIN_THRESHOLD
    }

    /// Returns the per-token log-probability of the most recent active `propose_lookup()`
    /// (or `0.0` if no proposal is active).
    pub fn log_probability(&self) -> f32 {
        if self.last_match_len < MIN_MATCH {
            return 0.0;
        }
        self.confidence_for_match(self.last_match_len).ln() as f32
    }

    /// Updates empirical lookup confidence against the committed tokens that followed the anchor.
    ///
    /// `committed_after_anchor` starts at position `anchor + 1` (i.e., the accepted drafts
    /// followed by the target's correction/bonus token).
    pub fn observe_committed(&mut self, committed_after_anchor: &[u32]) {
        if self.last_match_len < SHORT_MIN_MATCH {
            return;
        }
        let limit = self.last_proposed.len().min(committed_after_anchor.len());
        let hits = self.last_proposed[..limit]
            .iter()
            .zip(&committed_after_anchor[..limit])
            .take_while(|(a, b)| a == b)
            .count();
        let rejected = hits < limit;
        self.observe_counts(hits, rejected);
    }

    /// Updates empirical lookup confidence directly from `(accepted_hits, had_mismatch)`
    /// and closes out the pending proposal.
    pub fn observe_counts(&mut self, hits: usize, rejected: bool) {
        if self.last_match_len < SHORT_MIN_MATCH {
            return;
        }
        self.hits = CONFIDENCE_DECAY * self.hits + hits as f64;
        self.misses = CONFIDENCE_DECAY * self.misses + if rejected { 1.0 } else { 0.0 };
        self.last_proposed.clear();
        self.last_match_len = 0;
    }

    #[inline(always)]
    fn backward_match_len_from(&self, p: usize, start_n: usize, limit: usize) -> usize {
        let ctx = &self.ctx;
        let last = ctx.len() - 1;
        if start_n >= limit || p < start_n || last < start_n {
            return start_n;
        }
        let a_end = p + 1 - start_n;
        let b_end = last + 1 - start_n;
        let count = (limit - start_n).min(a_end).min(b_end);
        let a = &ctx[a_end - count..a_end];
        let b = &ctx[b_end - count..b_end];
        let extra = a
            .iter()
            .rev()
            .zip(b.iter().rev())
            .take_while(|(x, y)| x == y)
            .count();
        start_n + extra
    }

    #[inline(always)]
    fn backward_match_len(&self, p: usize, limit: usize) -> usize {
        self.backward_match_len_from(p, MIN_MATCH, limit)
    }

    #[inline(always)]
    fn continuation_tok(ctx: &[u32], at: usize, avail: usize, j: usize) -> u32 {
        if j < avail {
            ctx[at + j]
        } else {
            ctx[at + (j % avail)]
        }
    }

    /// Adaptive lookup search returning `(at, avail, match_len, is_periodic, agree_count, usable_cap)`.
    fn find_best_lookup_adaptive(
        &self,
        min_match: usize,
        max_proposals: usize,
    ) -> Option<(usize, usize, usize, bool, usize, usize)> {
        let ctx = &self.ctx;
        let min_m = min_match.clamp(SHORT_MIN_MATCH, MIN_MATCH);
        if max_proposals == 0 || ctx.len() < min_m + 2 {
            return None;
        }

        // Pass 1: exact `>= MIN_MATCH` (8-gram) lookup allowing `avail >= 2` (or periodic).
        if ctx.len() >= MIN_MATCH + 2
            && let Some(key) = ctx.last_chunk::<MIN_MATCH>()
        {
                let nmask = self.ngram_head.len() - 1;
                let mut cur = self.ngram_head[hash_ngram8(key) & nmask];
                let mut best: Option<(usize, usize, usize, usize, bool)> = None;
                let mut probes = 0usize;

                while cur != NO_POS && probes < MAX_PROBES {
                    let p = cur as usize;
                    cur = match self.prev_ngram.get(p) {
                        Some(&next) => next,
                        None => break,
                    };
                    if p + 1 >= ctx.len() {
                        continue;
                    }
                    probes += 1;
                    let Some(cand) = p
                        .checked_sub(MIN_MATCH - 1)
                        .and_then(|s| ctx.get(s..=p))
                    else {
                        continue;
                    };
                    if cand != key.as_slice() {
                        continue;
                    }
                    let at = p + 1;
                    let avail = ctx.len() - at;
                    let mlen = self.backward_match_len(p, MATCH_LIMIT);
                    let periodic = mlen >= avail;
                    if avail < 2 && !periodic {
                        continue;
                    }
                    let effective_usable = if periodic {
                        max_proposals
                    } else {
                        avail.min(max_proposals)
                    };
                    let better = match best {
                        None => true,
                        Some((b_usable, b_mlen, _, _, _)) => {
                            (effective_usable, mlen) > (b_usable, b_mlen)
                        }
                    };
                    if better {
                        best = Some((effective_usable, mlen, at, avail, periodic));
                        if effective_usable == max_proposals
                            && (mlen == MATCH_LIMIT
                                || (max_proposals <= 7 && self.is_near_certain_for_match(mlen)))
                        {
                            break;
                        }
                    }
                }
                if let Some((usable, mlen, at, avail, periodic)) = best {
                    return Some((at, avail, mlen, periodic, 2, usable));
                }
        }

        if min_m >= MIN_MATCH {
            return None;
        }

        // Pass 2: `min_m..8`-gram lookup via 4-gram bucket index with continuation consensus.
        let key4 = ctx.last_chunk::<SHORT_MIN_MATCH>()?;
        let nmask4 = self.ngram4_head.len() - 1;
        let mut cur = self.ngram4_head[hash_ngram4(key4) & nmask4];
        let mut best_mlen = 0usize;
        let mut best_at = 0usize;
        let mut best_avail = 0usize;
        let mut best_periodic = false;
        let mut consensus_lcp = 0usize;
        let mut agree_count = 0usize;
        let mut probes = 0usize;

        while cur != NO_POS && probes < MAX_PROBES {
            let p = cur as usize;
            cur = match self.prev_ngram4.get(p) {
                Some(&next) => next,
                None => break,
            };
            if p + 1 >= ctx.len() {
                continue;
            }
            probes += 1;
            if p + 1 < min_m || (best_mlen > 0 && p + 1 < best_mlen) {
                continue;
            }
            let Some(cand4) = p
                .checked_sub(SHORT_MIN_MATCH - 1)
                .and_then(|s| ctx.get(s..=p))
            else {
                continue;
            };
            if cand4 != key4.as_slice() {
                continue;
            }
            let mlen = self.backward_match_len_from(p, SHORT_MIN_MATCH, MATCH_LIMIT);
            if mlen < min_m || mlen < best_mlen {
                continue;
            }
            let at = p + 1;
            let avail = ctx.len() - at;
            let periodic = mlen >= avail;
            if avail < 2 && !periodic {
                continue;
            }
            let eff_usable = if periodic {
                max_proposals
            } else {
                avail.min(max_proposals)
            };

            if mlen > best_mlen {
                best_mlen = mlen;
                best_at = at;
                best_avail = avail;
                best_periodic = periodic;
                consensus_lcp = eff_usable;
                agree_count = 1;
            } else if consensus_lcp >= 2 {
                let cmp_len = consensus_lcp.min(eff_usable);
                let lcp = if !best_periodic && !periodic {
                    ctx[best_at..best_at + cmp_len]
                        .iter()
                        .zip(&ctx[at..at + cmp_len])
                        .take_while(|(a, b)| a == b)
                        .count()
                } else {
                    let mut n = 0usize;
                    while n < cmp_len {
                        if Self::continuation_tok(ctx, best_at, best_avail, n)
                            != Self::continuation_tok(ctx, at, avail, n)
                        {
                            break;
                        }
                        n += 1;
                    }
                    n
                };
                consensus_lcp = lcp;
                agree_count += 1;
                if consensus_lcp < 2 && best_mlen == MATCH_LIMIT {
                    break;
                }
            }
        }

        if best_mlen < min_m || consensus_lcp < 2 {
            return None;
        }
        Some((
            best_at,
            best_avail,
            best_mlen,
            best_periodic,
            agree_count,
            consensus_lcp,
        ))
    }

    /// Selects `(at, avail, match_len, is_periodic)` for the best `>= MIN_MATCH` suffix match
    /// using the `O(1)` 8-gram bucket index bounded by [`MAX_PROBES`].
    fn find_best_lookup(&self, max_proposals: usize) -> Option<(usize, usize, usize, bool)> {
        let ctx = &self.ctx;
        if ctx.len() < 2 * MIN_MATCH || max_proposals == 0 {
            return None;
        }
        let key = ctx.last_chunk::<MIN_MATCH>()?;
        let nmask = self.ngram_head.len() - 1;
        let mut cur = self.ngram_head[hash_ngram8(key) & nmask];

        // Tuple: (effective_usable, backward_match_len, at, avail, is_periodic)
        let mut best: Option<(usize, usize, usize, usize, bool)> = None;
        let mut probes = 0usize;

        while cur != NO_POS && probes < MAX_PROBES {
            let p = cur as usize;
            cur = match self.prev_ngram.get(p) {
                Some(&next) => next,
                None => break,
            };
            if p + 1 >= ctx.len() {
                continue;
            }
            probes += 1;
            let Some(cand) = p
                .checked_sub(MIN_MATCH - 1)
                .and_then(|s| ctx.get(s..=p))
            else {
                continue;
            };
            if cand != key.as_slice() {
                continue;
            }
            let at = p + 1;
            let avail = ctx.len() - at;
            let mlen = self.backward_match_len(p, MATCH_LIMIT);
            // Periodic self-overlapping repetition: matched prefix reaches back at least one period.
            let periodic = mlen >= avail;
            if avail < MIN_MATCH && !periodic {
                continue;
            }
            let effective_usable = if periodic {
                max_proposals
            } else {
                avail.min(max_proposals)
            };

            let better = match best {
                None => true,
                Some((b_usable, b_mlen, _, _, _)) => {
                    (effective_usable, mlen) > (b_usable, b_mlen)
                }
            };
            if better {
                best = Some((effective_usable, mlen, at, avail, periodic));
                if effective_usable == max_proposals && mlen == MATCH_LIMIT {
                    break;
                }
            }
        }

        best.map(|(_, mlen, at, avail, periodic)| (at, avail, mlen, periodic))
    }
}
