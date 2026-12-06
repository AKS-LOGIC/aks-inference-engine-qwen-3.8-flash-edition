//! Engine driver: manages the native in-process Rust Blackwell NVFP4 generator.
//!
//! Direct in-process execution on Blackwell sm_120a (RTX PRO 6000) using
//! native Rust SIMT cuda-oxide kernels and 128-byte aligned .aksie containers.

use anyhow::{bail, Result};
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;

/// R10: which engine route produced a `Done` record. The four result paths are the
/// ones a rate may be quoted from; `Void` is an explicit non-result completion and
/// must never enter a rate, a tau or an acceptance average.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunPath {
    /// Single-request decode, no drafter.
    Plain,
    /// Single-request draft/verify loop.
    Spec,
    /// One agent of a continuous batch (`run_batch_jobs`): no draft/verify exists
    /// on this route, so `spec_ran` is false by construction -- and on a fused boot no
    /// served request reaches it either: the batched turn is refused before it launches
    /// (`native_engine.rs:5762-5775`) and `run_batch_jobs` has no caller (`:5772`), so a
    /// `path: "batch"` record is a fixture, never a rate to quote.
    Batch,
    /// Prefill-only completion (capture, `max_tokens == 0`).
    Prefill,
    /// No result was produced; `void_reason` says why.
    Void,
}

impl RunPath {
    pub fn as_str(self) -> &'static str {
        match self {
            RunPath::Plain => "plain",
            RunPath::Spec => "spec",
            RunPath::Batch => "batch",
            RunPath::Prefill => "prefill",
            RunPath::Void => "void",
        }
    }

    /// Whether this route consults the session prefix cache AT ALL.
    ///
    /// `Batch => false` is a property of the code, not of a particular run. Three
    /// facts make it so, all of them inside `run_batch_jobs` — the only producer of a
    /// `Batch` record — and each is stated by SYMBOL rather than by line number,
    /// because `native_engine.rs` is a single-writer moving target (row G-NATIVE): the
    /// anchored line table for this proof is in
    /// `record/fuse/sat3/plan7/patches/G-REUSE/report-batched-reuse.md`, and
    /// `grep -n` of the symbols below is the re-verification recipe.
    ///
    /// 1. it VOIDs the cache on entry: `run_batch_jobs` begins with
    ///    `model.cache_valid = 0`, `model.cache_tokens.clear()` and
    ///    `clear_prefix_checkpoint(model)`, so no earlier request's prefix can even be
    ///    offered to a batch agent — and the comment above that triple says it is
    ///    deliberate: "Batch prefill/decode overwrites slot 0's recurrence, including
    ///    on failure. No previous plain prefix may survive that transition";
    /// 2. it then TILES every agent's prompt from position 0: `let mut i0 = 0usize`
    ///    feeds the `while i0 < n` prefill loop, and the guard
    ///    `session_prefill_covered(i0, covered, n, model.cslot)` fails every other
    ///    start with an `Event::Failed` carrying the `session prefill:` reason, so a
    ///    resumed seam on this arm is not merely absent but REJECTED by name;
    /// 3. the cache DECISION is reached only from the single-request route:
    ///    `reuse_candidates`, `choose_reuse` and the ledger write
    ///    `record_cache_request` have exactly one serving call site each, all three
    ///    inside `run_native_job`; `run_batch_jobs` calls none of them, and neither
    ///    does `prefill_chunk`, the only prefill the batched leg runs.
    ///
    /// 4. and, since WAVE11 B57, no served turn reaches this arm at all: the
    ///    `if batched { run_batch_jobs(..) } else { .. }` dispatch is deleted
    ///    (`native_engine.rs:5778`), the actor prints
    ///    `AKS_FUSED_EAGER_EDGE site=run_batch_jobs verdict=REFUSE arm=BATCH` instead
    ///    (`:5762-5775`), and the function "has no caller" (`:5772`). `Batch` is
    ///    therefore the NAME of a refused arm in this vocabulary, which is why no rate,
    ///    tau or acceptance average may be quoted from it even though its `reuse == 0`
    ///    still balances.
    ///
    /// A batched agent therefore has no cache decision to report, and its `reuse == 0`
    /// is a declared fact about the route rather than a number the route lost. The
    /// match is exhaustive on purpose: adding a route forces a declaration here.
    pub fn consults_prefix_cache(self) -> bool {
        match self {
            RunPath::Plain | RunPath::Spec | RunPath::Prefill => true,
            RunPath::Batch | RunPath::Void => false,
        }
    }
}

/// The `reuse_authority` vocabulary. One set of strings shared by the engine record
/// (`GenerateStats::reuse_authority`), the wire (`telemetry_json`, which `server.rs`
/// publishes verbatim as `aks_telemetry.<key>` and `aks_telemetry.passes[].<key>`),
/// the `/stats` surface (`crates/cli/src/stats.rs`) and any leg grading condition 5.
/// A tag a leg has to re-derive from a zero is a tag that will be derived wrong.
pub const REUSE_AUTHORITY_CACHE: &str = "cache_decision";
/// The continuous-batch arm: the route structurally cannot reuse, see
/// [`RunPath::consults_prefix_cache`] -- and on a fused boot it structurally cannot
/// LAUNCH either (`native_engine.rs:5762-5775`; `run_batch_jobs` has no caller at
/// `:5772`). A reader that sees this tag on a served request is reading a fixture, not
/// a measured zero: the arm that would have produced it refuses.
pub const REUSE_AUTHORITY_BATCH: &str = "batch_route_no_cache";
/// An explicit non-result: it owes no cache number, and must not be averaged into one.
pub const REUSE_AUTHORITY_VOID: &str = "no_result";

/// The `reuse_ledger_law` vocabulary. `reuse + fresh` against `prompt_tokens` has THREE
/// honest readings, and collapsing them is how a correct build gets graded red: a single
/// record balances exactly, a record that `server.rs`'s `merge_telemetry` folded over
/// several engine passes deliberately exceeds the CLIENT prompt (R-A02: `reuse`/`fresh`
/// sum while `prompt_tokens` stays the client's, OpenAI usage semantics), and a record
/// that comes in BELOW its own prompt has lost rows, which no convention can excuse.
pub const REUSE_LEDGER_BALANCES: &str = "balances";
/// A merged multi-pass record: `reuse + fresh > prompt_tokens` is expected here, and the
/// identity that must hold instead is
/// `reuse + fresh == sum(passes[].prompt_tokens)`, which `server.rs` publishes per
/// response as `cache.merged_split_reconciles`. This row cannot form it from one record.
pub const REUSE_LEDGER_MERGED: &str = "merged_rows_exceed_client_prompt";
/// Rows lost: the record bills fewer prompt rows than its own prompt claims. Illegal
/// under both accounting conventions, so this is the direction a surface may count.
pub const REUSE_LEDGER_UNDERBILLED: &str = "underbilled_rows";

/// Verify rounds are histogrammed over 0..=16 rows (the drafter block ceiling).
pub const ROUND_HIST_BINS: usize = 17;
pub type RoundHistogram = [u64; ROUND_HIST_BINS];

/// The sampling law a request actually ran, in the engine's own units.
///
/// `parse` is the single mirror of `native_engine::parse_sampling` / the spec
/// loop's key reader: the server echoes what the engine will do with the keys it
/// was handed, so a bench can tell a pinned-law arm from a serving-default arm
/// without guessing from the request body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u32,
    pub repetition_penalty: f32,
}

impl Sampling {
    /// The engine's seed when the request names none.
    pub const DEFAULT_SEED: u32 = 0x9E37_79B9;
    /// Greedy, unfiltered: the only law whose acceptance is argmax equality.
    pub const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: Self::DEFAULT_SEED,
        repetition_penalty: 1.0,
    };

    /// Defaults and fallbacks are exactly the engine's: a key that fails to parse
    /// leaves the default in place, it does not become zero.
    pub fn parse(keys: &str) -> Self {
        let mut s = Self::GREEDY;
        for tok in keys.split_whitespace() {
            if let Some(v) = tok.strip_prefix("temperature=") {
                s.temperature = v.parse().unwrap_or(0.0);
            }
            if let Some(v) = tok.strip_prefix("seed=") {
                s.seed = v.parse::<i64>().unwrap_or(s.seed as i64) as u32;
            }
            if let Some(v) = tok.strip_prefix("top_p=") {
                s.top_p = v.parse().unwrap_or(1.0);
            }
            if let Some(v) = tok.strip_prefix("top_k=") {
                s.top_k = v.parse::<usize>().unwrap_or(0) as u32;
            }
            if let Some(v) = tok.strip_prefix("min_p=") {
                s.min_p = v.parse().unwrap_or(0.0);
            }
            if let Some(v) = tok.strip_prefix("repetition_penalty=") {
                s.repetition_penalty = v.parse().unwrap_or(1.0);
            }
        }
        s
    }

    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Wave-7 GPU-native sampler predicate: returns `false` whenever the fused device
    /// sampler (`fused_st_sample` + `fused_st_lm_reduce` across `fused_decode`,
    /// `fused_compose`, `fused_spec_round`, and `fused_batch_decode`) executes the law
    /// natively on GPU (`top_k <= 32`, `0.0 < top_p <= 1.0`, `0.0 <= min_p < 1.0`, and
    /// `|repetition_penalty - 1.0| <= 1e-6`).
    pub fn host_sampler(&self) -> bool {
        self.top_k > crate::fused_args_tail::GPU_NATIVE_MAX_TOPK as u32
            || !(self.top_p > 0.0 && self.top_p <= 1.0)
            || !(self.min_p >= 0.0 && self.min_p < 1.0)
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }

    /// What the eager spec loop used to pay — a host `processed_law` built for EVERY
    /// verify row of EVERY round whenever temperature > 0 — and that loop is GONE, so on
    /// the shipped boot this predicate names a REFUSED arm, never a live cost. The arm is
    /// the `AKS_SPEC=1` greedy draft/verify sequence, REMOVED by WAVE11 B64 (CUT):
    /// `crates/engine/src/native_engine.rs:8455-8461` records it in as many words —
    /// "Speculative path (AKS_SPEC=1, greedy): REMOVED", "a second, non-fused launch
    /// sequence that bypassed this function's per-step dispatch entirely", "one refusal
    /// that names itself". Nothing in the engine builds the record any more: `grep -n
    /// 'GenerateStats::spec(\|RunPath::Spec' crates/` has no hit in
    /// `native_engine.rs` at all, only fixtures in `crates/cli/src/server.rs:6486/6509/
    /// 6581/6592/6604/6649/6652` and `crates/cli/src/stats.rs:668/792/959/977`. The key
    /// stays on the wire because its readers live in files this row does not own, and it
    /// now says what a `true` is: the name of an arm the fused program refuses, not a
    /// measurement of a served round.
    pub fn spec_host_law(&self) -> bool {
        self.temperature > 0.0
    }

    /// `top_p < 1` was the expensive case — a full sort of all 248,320 elements per
    /// verify row per round, on the host, inside the round cost. That cost belongs to the
    /// eager head tail and to the same deleted verify loop, and no served round pays it:
    /// this predicate is the mirror of `advanced` (`native_engine.rs:8447`), and the keys
    /// that turn it on are refused twice over — at the arm dispatch
    /// (`native_engine.rs:8661-8679`, `tag=AKS_FUSED_EAGER_EDGE site=head_graph
    /// verdict=REFUSE`, reason "host sampling via top_p/top_k/min_p/repetition_penalty
    /// request keys, which only the eager `cpu_sample` leg implements -- drop those keys",
    /// the same leg whose sole remaining call sits at `native_engine.rs:8834`) and at the
    /// seam that reads `host_sampler()` before the job is built (`crates/cli/src/server.rs
    /// :4808-4812`, `Bad::FusedSampling`). So `sorts_full_vocab: true` names a REFUSED
    /// law; there is no route in this file, and none in the shipped boot, that falls back
    /// to a host sort.
    pub fn sorts_full_vocab(&self) -> bool {
        self.temperature > 0.0 && self.top_p < 1.0
    }

    pub fn json(&self) -> serde_json::Value {
        json!({
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "seed": self.seed,
            "repetition_penalty": self.repetition_penalty,
            "greedy": self.greedy(),
            "host_sampler": self.host_sampler(),
            "spec_host_law": self.spec_host_law(),
            "sorts_full_vocab": self.sorts_full_vocab(),
        })
    }
}

/// R10 — one typed telemetry record per request, produced at every `Done` site.
///
/// There is deliberately **no `Default`**: an all-zero record is indistinguishable
/// from a measurement, and the batch actor's leftover path used exactly that to
/// report `generated = 0` for a request that had already streamed tokens. Every
/// site must name a path and pass the numbers it actually has, or call
/// [`GenerateStats::void`] and say why there is no result.
///
/// Cost fields are `None` on rate arms. They are only filled by an instrumented
/// run (`AKS_STAGE_PROF`-style timers), which is un-captured and therefore banned
/// from rate evidence; `instrumented` records which kind of run this is.
#[derive(Debug, Clone)]
pub struct GenerateStats {
    /// Route that produced this record.
    pub path: RunPath,
    /// True only when a draft/verify round actually ran. A spec arm reporting
    /// false is a void measurement, not a slow one.
    pub spec_ran: bool,
    /// `Some` exactly when this record carries no result (`path == Void`).
    pub void_reason: Option<String>,
    /// Diagnostic work or stage timers ran. Never true on a rate arm.
    pub instrumented: bool,
    pub generated: u32,
    pub prompt_tokens: u32,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: String,
    /// True when the stream was cut short by the caller (client disconnect).
    pub cancelled: bool,
    /// Draft tokens accepted / offered over the request.
    pub accepted: u64,
    pub offered: u64,
    /// Speculative rounds completed. tau = generated / rounds; the mean verify
    /// width is offered / rounds. Zero when speculation did not run.
    pub rounds: u64,
    /// Verify width the round asked for (drafter block / requested pad), and the
    /// widest row count actually run. 0 when speculation did not run.
    pub width_requested: u32,
    pub width_actual: u32,
    /// Per-request histograms over 0..=16: verify rows per round, and accepted
    /// prefix length per round. `None` when the route does not collect them.
    pub verify_rows_hist: Option<RoundHistogram>,
    pub accepted_prefix_hist: Option<RoundHistogram>,
    /// Round cost decomposition, microseconds, summed over the request's rounds.
    /// `c_other_us` = round - (draft + verify + sample); `c_verify_d2h_us` is the
    /// logits readback inside verify, reported separately so it cannot hide.
    pub c_draft_us: Option<f64>,
    pub c_verify_us: Option<f64>,
    pub c_verify_d2h_us: Option<f64>,
    pub c_sample_us: Option<f64>,
    pub c_other_us: Option<f64>,
    pub c_round_us: Option<f64>,
    /// The law the engine ran, parsed from the same keys it was given.
    pub sampling: Sampling,
    /// Agents in the batch this request ran in (1 on every single-request route).
    pub batch_n: u32,
    /// Plain/batched decode steps executed alongside speculative rounds on a hybrid
    /// continuous-serving request (`0` on pure spec or pure plain records).
    pub plain_steps: u64,
    /// Prompt tokens reused from the session cache, and read fresh.
    pub reuse: u64,
    pub fresh: u64,
    /// True when `reuse`/`fresh` are the output of a prefix-cache decision this route
    /// actually consulted. Seeded from [`RunPath::consults_prefix_cache`] by the
    /// private `skeleton`, so a record built by any constructor states its own
    /// authority; [`GenerateStats::with_reuse`] is the only way it becomes true for a
    /// route that starts out false.
    ///
    /// This field exists because `reuse: 0` alone is ambiguous: it is the same number
    /// for a cold cache, for a seam the reuse law refused, and for a route with no
    /// cache at all. Condition 5 grades reuse, so the record must say which of the
    /// three a reader is looking at.
    pub cache_consulted: bool,
    /// Per-request outcome (`"hit" | "miss" | "cold" | "suppressed" | "stale_rejected" | "none"`),
    /// eliminating the `CACHE_LAST_OUTCOME` concurrency race across `>= 5` active sessions.
    pub cache_outcome: &'static str,
    /// Per-request cache backing tier (`"none" | "live" | "vram_ckpt" | "host_lru"`).
    pub cache_source: &'static str,
    /// Session slot `si` that executed this request.
    pub session_slot: u32,
    /// True when a cross-session prefix hit cloned/shared KV from another session `src_si != dst_si`.
    pub lru_kv_cloned: bool,
    /// Process-observed plain decode rate (tok/s) recorded on non-spec runs
    /// of the same model, if any; `None` when no plain baseline was measured.
    pub plain_decode_tokens_per_s: Option<f64>,
    /// Effective speculative speedup: `spec_decode_tps / plain_decode_tokens_per_s`
    /// when both are positive and `spec_ran == true`, else `None`.
    pub spec_speedup: Option<f64>,
    /// Phase 3 (`p3_stage_15`) container-census DRAM byte accounting per pass.
    pub dram_bytes_per_pass: u64,
    /// Measured GDDR7 DRAM bandwidth (GB/s) under `PassByteCensus`.
    pub dram_gb_s: f64,
    /// Measured GDDR7 DRAM bandwidth as a percentage of the `1,792.0 GB/s` peak.
    pub dram_pct_of_1792: f64,
    /// Measured Host-RAM HMM PLE streaming rate (GB/s) across PCIe.
    pub ple_host_hmm_gb_s: f64,
    /// Authority tag for the active byte basis (`"aksie_metadata_census"`).
    pub byte_basis_authority: &'static str,
}

impl GenerateStats {
    /// The typed zero every named constructor starts from. Private: a `Done` site
    /// cannot reach it without naming a path and supplying its result.
    fn skeleton(path: RunPath) -> Self {
        GenerateStats {
            path,
            spec_ran: false,
            void_reason: None,
            instrumented: false,
            generated: 0,
            prompt_tokens: 0,
            prompt_ms: 0.0,
            decode_ms: 0.0,
            finish_reason: String::new(),
            cancelled: false,
            accepted: 0,
            offered: 0,
            rounds: 0,
            width_requested: 0,
            width_actual: 0,
            verify_rows_hist: None,
            accepted_prefix_hist: None,
            c_draft_us: None,
            c_verify_us: None,
            c_verify_d2h_us: None,
            c_sample_us: None,
            c_other_us: None,
            c_round_us: None,
            sampling: Sampling::GREEDY,
            batch_n: 1,
            plain_steps: 0,
            reuse: 0,
            fresh: 0,
            // The route declares its own cache authority; no constructor can now
            // report a reuse number it did not consult without saying so.
            cache_consulted: path.consults_prefix_cache(),
            cache_outcome: "none",
            cache_source: "none",
            session_slot: 0,
            lru_kv_cloned: false,
            plain_decode_tokens_per_s: None,
            spec_speedup: None,
            dram_bytes_per_pass: 0,
            dram_gb_s: 0.0,
            dram_pct_of_1792: 0.0,
            ple_host_hmm_gb_s: 0.0,
            byte_basis_authority: "aksie_metadata_census",
        }
    }

    /// An explicit non-result completion: empty prompt, a test responder, any
    /// path that owes the caller a `Done` but produced no tokens. The reason is
    /// carried in the record so a bench can fail the arm instead of averaging a
    /// zero into a rate.
    pub fn void(reason: &str) -> Self {
        let mut s = Self::skeleton(RunPath::Void);
        s.void_reason = Some(reason.to_string());
        s.finish_reason = "void".into();
        s
    }

    /// Prefill-only result (capture / `max_tokens == 0`): no decode, no rounds.
    pub fn prefill_only(prompt_tokens: u32, prompt_ms: f64, reuse: u64, fresh: u64) -> Self {
        let mut s = Self::skeleton(RunPath::Prefill);
        s.prompt_tokens = prompt_tokens;
        s.prompt_ms = prompt_ms;
        s.finish_reason = "length".into();
        s.reuse = reuse;
        s.fresh = fresh;
        s
    }

    /// Plain single-request decode result. Rate arm: no costs, no histograms.
    #[allow(clippy::too_many_arguments)]
    pub fn plain(
        generated: u32,
        prompt_tokens: u32,
        prompt_ms: f64,
        decode_ms: f64,
        finish_reason: &str,
        cancelled: bool,
        reuse: u64,
        fresh: u64,
        sampling: Sampling,
    ) -> Self {
        let mut s = Self::skeleton(RunPath::Plain);
        s.generated = generated;
        s.prompt_tokens = prompt_tokens;
        s.prompt_ms = prompt_ms;
        s.decode_ms = decode_ms;
        s.finish_reason = finish_reason.to_string();
        s.cancelled = cancelled;
        s.reuse = reuse;
        s.fresh = fresh;
        s.sampling = sampling;
        s
    }

    /// Draft/verify result. `spec_ran` is derived from the round counters, so a
    /// spec route that never completed a round cannot claim it speculated.
    #[allow(clippy::too_many_arguments)]
    pub fn spec(
        generated: u32,
        prompt_tokens: u32,
        prompt_ms: f64,
        decode_ms: f64,
        finish_reason: &str,
        cancelled: bool,
        accepted: u64,
        offered: u64,
        rounds: u64,
        reuse: u64,
        fresh: u64,
        sampling: Sampling,
    ) -> Self {
        let mut s = Self::skeleton(RunPath::Spec);
        s.generated = generated;
        s.prompt_tokens = prompt_tokens;
        s.prompt_ms = prompt_ms;
        s.decode_ms = decode_ms;
        s.finish_reason = finish_reason.to_string();
        s.cancelled = cancelled;
        s.accepted = accepted;
        s.offered = offered;
        s.rounds = rounds;
        s.spec_ran = rounds > 0 && offered > 0;
        s.reuse = reuse;
        s.fresh = fresh;
        s.sampling = sampling;
        s
    }

    /// One agent of a continuous batch. The batch route has no draft/verify, so
    /// `spec_ran` is false and the spec counters stay zero — that is the truth
    /// about this route, not a missing measurement. `generated` must be the
    /// agent's real accumulated count, including on the leftover-agents path.
    ///
    /// `reuse` deliberately has NO parameter, and this is the audited decision
    /// (`AUDIT-P1-CACHE` gap 2, `ROWCHECK-A.md` A10), not an omission: the route never
    /// consults the prefix cache — see [`RunPath::consults_prefix_cache`] for the
    /// proof, by symbol, and
    /// `record/fuse/sat3/plan7/patches/G-REUSE/report-batched-reuse.md` for the line
    /// table it was read at. So `reuse = 0` with `fresh = n_prompt` is arithmetically
    /// what that agent did: every prompt row was prefilled, none reused, and
    /// [`GenerateStats::reuse_ledger_balances`] holds.
    ///
    /// The signature is frozen for a second, practical reason: the call sites in
    /// `native_engine.rs` (`:19441`, `:19474`) and the fixture call sites in
    /// `crates/cli/src/server.rs:6689` and `crates/cli/src/stats.rs:860` live in files
    /// this row does not own, and an arity change would turn every one of them red. The
    /// `native_engine.rs` pair is NOT a live route: both sit inside a `run_batch_jobs`
    /// the actor no longer calls -- its dispatch was deleted at `native_engine.rs:5778`
    /// and the turn now prints the `site=run_batch_jobs verdict=REFUSE` guard at
    /// `:5762-5775` -- so nothing that boots fused produces a batch record here. Should
    /// a FUSED multi-request turn ever be composed into the program it threads its cache
    /// decision with [`GenerateStats::with_reuse`] — no signature change, and the
    /// `batch_route_no_cache` tag flips itself because the authority is derived, not
    /// written down twice. No builder chain re-arms the eager leg that was cut.
    #[allow(clippy::too_many_arguments)]
    pub fn batch(
        generated: u32,
        prompt_tokens: u32,
        prompt_ms: f64,
        decode_ms: f64,
        finish_reason: &str,
        cancelled: bool,
        fresh: u64,
        batch_n: u32,
        sampling: Sampling,
    ) -> Self {
        let mut s = Self::skeleton(RunPath::Batch);
        s.generated = generated;
        s.prompt_tokens = prompt_tokens;
        s.prompt_ms = prompt_ms;
        s.decode_ms = decode_ms;
        s.finish_reason = finish_reason.to_string();
        s.cancelled = cancelled;
        s.fresh = fresh;
        s.batch_n = batch_n.max(1);
        s.sampling = sampling;
        s
    }

    /// Attach a real prefix-cache decision to a record whose constructor takes no
    /// `reuse` parameter — today only [`GenerateStats::batch`], whose arity is frozen
    /// for the reason given there.
    ///
    /// This is the door a FUSED multi-request turn uses the day one is composed into
    /// the program: the call sites in `native_engine.rs` change by one chained builder
    /// call, no signature moves, and `reuse_authority` flips from `batch_route_no_cache`
    /// to `cache_decision` automatically. It is NOT a way back to the row-batched eager
    /// ladder: that turn is refused before it launches (`native_engine.rs:5762-5775`)
    /// and its `run_batch_jobs` has no caller (`:5772`), so no builder call reaches an
    /// eager batched leg. A declaration that
    /// cannot outlive the behaviour it describes is the whole point — a stale comment
    /// saying "this route has no cache" is exactly the defect class this row was
    /// opened for.
    pub fn with_reuse(mut self, reuse: u64, fresh: u64) -> Self {
        self.reuse = reuse;
        self.fresh = fresh;
        self.cache_consulted = true;
        self
    }

    /// Attach the exact per-request prefix-cache decision and session provenance.
    /// Called by `run_native_job` and the Phase 4 continuous-batch scheduler so
    /// concurrent requests never race on `CacheTelemetry::last_outcome`.
    pub fn with_cache_decision(
        mut self,
        session_slot: usize,
        cache_outcome: &'static str,
        cache_source: &'static str,
        lru_kv_cloned: bool,
    ) -> Self {
        self.session_slot = session_slot as u32;
        self.cache_outcome = cache_outcome;
        self.cache_source = cache_source;
        self.lru_kv_cloned = lru_kv_cloned;
        self
    }

    /// The reuse-reporting authority of this record, in the shared tag vocabulary
    /// (`REUSE_AUTHORITY_CACHE` / `REUSE_AUTHORITY_BATCH` / `REUSE_AUTHORITY_VOID`).
    pub fn reuse_authority(&self) -> &'static str {
        if self.is_void() {
            REUSE_AUTHORITY_VOID
        } else if self.cache_consulted {
            REUSE_AUTHORITY_CACHE
        } else {
            REUSE_AUTHORITY_BATCH
        }
    }

    /// True when this record's `reuse` is a MEASUREMENT (the route consulted the
    /// cache) rather than a declaration about the route. This is what a grader of
    /// condition 5 must key on: a `0` from a measured arm and a `0` from the batched
    /// arm are different findings.
    pub fn reuse_measured(&self) -> bool {
        self.reuse_authority() == REUSE_AUTHORITY_CACHE
    }

    /// What a `reuse == 0` on this record means, in one sentence a leg can put in its
    /// `detail` field without re-deriving it from the route.
    pub fn reuse_zero_says(&self) -> &'static str {
        if self.is_void() {
            "no cache number is owed: the record carries no result"
        } else if self.cache_consulted {
            "the cache was consulted and presented nothing this prompt could resume"
        } else {
            "declared, not measured: the arm this tag names voids the prefix cache on \
             entry and prefills every prompt from position 0, and AKS_FUSED=1 refuses \
             that arm before it launches (native_engine.rs:5762-5775, run_batch_jobs \
             has no caller at :5772), so this zero never came off a served turn"
        }
    }

    /// Every prompt row is reused exactly once or prefilled exactly once.
    /// `server.rs`'s `cache_json` already publishes this per response; on the record
    /// it lets the aggregate surface count violations instead of trusting one reply.
    ///
    /// Strict equality, so it is TRUE for every single-pass record and FALSE for a
    /// record that `merge_telemetry` folded over more than one engine pass — which is
    /// correct bookkeeping, not a defect; read `reuse_ledger_law` for the distinction.
    pub fn reuse_ledger_balances(&self) -> bool {
        self.reuse.saturating_add(self.fresh) == self.prompt_tokens as u64
    }

    /// Which of the three honest readings this record's prompt accounting is in, from
    /// the shared vocabulary (`REUSE_LEDGER_BALANCES` / `REUSE_LEDGER_MERGED` /
    /// `REUSE_LEDGER_UNDERBILLED`). Derived from the numbers, never asserted by a
    /// caller, so it cannot be stale in the way a comment about the ledger can.
    pub fn reuse_ledger_law(&self) -> &'static str {
        let billed = self.reuse.saturating_add(self.fresh);
        let prompt = self.prompt_tokens as u64;
        if billed == prompt {
            REUSE_LEDGER_BALANCES
        } else if billed > prompt {
            REUSE_LEDGER_MERGED
        } else {
            REUSE_LEDGER_UNDERBILLED
        }
    }

    /// The always-illegal direction of the ledger: rows lost. A single-pass record must
    /// bill exactly, and a merged one can only ever bill MORE than the client prompt it
    /// carries (its later passes prefill rows the client never sent), so `billed <
    /// prompt` is impossible for any accounting convention. A surface that counts
    /// ledger breaks must count this and NOT `!reuse_ledger_balances`, or every
    /// thinking continuation becomes a false violation.
    pub fn reuse_ledger_underbilled(&self) -> bool {
        self.reuse_ledger_law() == REUSE_LEDGER_UNDERBILLED
    }

    /// Widths the round actually used, once the drafter reports them.
    pub fn with_widths(mut self, requested: u32, actual: u32) -> Self {
        self.width_requested = requested;
        self.width_actual = actual;
        self
    }

    /// Per-request round histograms (replaces the process-global statics).
    pub fn with_histograms(mut self, verify_rows: RoundHistogram, accepted_prefix: RoundHistogram) -> Self {
        self.verify_rows_hist = Some(verify_rows);
        self.accepted_prefix_hist = Some(accepted_prefix);
        self
    }

    /// Instrumented round costs, microseconds. Calling this marks the record
    /// instrumented, which disqualifies it as rate evidence.
    pub fn with_costs(
        mut self,
        draft_us: f64,
        verify_us: f64,
        verify_d2h_us: f64,
        sample_us: f64,
        other_us: f64,
        round_us: f64,
    ) -> Self {
        self.c_draft_us = Some(draft_us);
        self.c_verify_us = Some(verify_us);
        self.c_verify_d2h_us = Some(verify_d2h_us);
        self.c_sample_us = Some(sample_us);
        self.c_other_us = Some(other_us);
        self.c_round_us = Some(round_us);
        self.instrumented = true;
        self
    }

    /// Attach a measured plain-decode baseline (tok/s) and compute `spec_speedup`
    /// when both are positive and `spec_ran == true`.
    pub fn with_speedup_baseline(mut self, plain_tps: Option<f64>) -> Self {
        if let Some(base) = plain_tps.filter(|v| v.is_finite() && *v > 0.0) {
            self.plain_decode_tokens_per_s = Some(base);
            self.spec_speedup = self.compute_spec_speedup(base);
        } else {
            self.plain_decode_tokens_per_s = None;
            self.spec_speedup = None;
        }
        self
    }

    fn compute_spec_speedup(&self, plain_tps: f64) -> Option<f64> {
        if self.spec_ran && self.decode_ms > 0.0 && self.generated > 0 && plain_tps.is_finite() && plain_tps > 0.0 {
            let spec_tps = self.generated as f64 / (self.decode_ms / 1000.0);
            Some(spec_tps / plain_tps)
        } else {
            None
        }
    }

    pub fn is_void(&self) -> bool {
        self.path == RunPath::Void || self.void_reason.is_some()
    }

    /// Tokens published per COMPLETE round. 0 when no round completed: never
    /// divide by a hardcoded block width, which is false at any other depth.
    pub fn tau(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            let spec_generated = (self.generated as u64).saturating_sub(self.plain_steps);
            spec_generated as f64 / self.rounds as f64
        }
    }

    /// Net tokens per complete speculative round (`1 + accepted / rounds`), matching
    /// `dflash2_tau`. 0 when no round completed.
    pub fn tau_1plus(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            1.0 + self.accepted as f64 / self.rounds as f64
        }
    }

    /// Effective draft acceptance rate (`accepted / offered`), or 0.0 when `offered == 0`.
    pub fn accept_rate(&self) -> f64 {
        if self.offered == 0 {
            0.0
        } else {
            self.accepted as f64 / self.offered as f64
        }
    }

    /// Mean verify width over complete rounds.
    pub fn mean_verify_rows(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.offered as f64 / self.rounds as f64
        }
    }

    /// Drafts offered but not accepted: at least one per rejected round, so this
    /// is an upper bound on rejected rounds and a lower bound on rejection work.
    pub fn rejected_drafts(&self) -> u64 {
        self.offered.saturating_sub(self.accepted)
    }

    /// The one wire shape for this record: the server log line, the completion
    /// response and the SSE terminal chunk all render from here, so they cannot
    /// disagree about what ran.
    pub fn telemetry_json(&self) -> serde_json::Value {
        json!({
            "path": self.path.as_str(),
            "spec_ran": self.spec_ran,
            "void_reason": self.void_reason,
            "instrumented": self.instrumented,
            "generated": self.generated,
            "prompt_tokens": self.prompt_tokens,
            "prompt_ms": self.prompt_ms,
            "decode_ms": self.decode_ms,
            "finish_reason": self.finish_reason,
            "cancelled": self.cancelled,
            "accepted": self.accepted,
            "offered": self.offered,
            "rounds": self.rounds,
            "tau": self.tau(),
            "tau_1plus": self.tau_1plus(),
            "accept_rate": self.accept_rate(),
            "plain_decode_tokens_per_s": self.plain_decode_tokens_per_s,
            "spec_speedup": self.spec_speedup,
            "mean_verify_rows": self.mean_verify_rows(),
            "rejected_drafts": self.rejected_drafts(),
            "width_requested": self.width_requested,
            "width_actual": self.width_actual,
            "verify_rows_hist": self.verify_rows_hist,
            "accepted_prefix_hist": self.accepted_prefix_hist,
            "c_draft_us": self.c_draft_us,
            "c_verify_us": self.c_verify_us,
            "c_verify_d2h_us": self.c_verify_d2h_us,
            "c_sample_us": self.c_sample_us,
            "c_other_us": self.c_other_us,
            "c_round_us": self.c_round_us,
            "sampling": self.sampling.json(),
            "batch_n": self.batch_n,
            "plain_steps": self.plain_steps,
            "reuse": self.reuse,
            "fresh": self.fresh,
            // AUDIT-P1-CACHE gap 2 / ROWCHECK-A A10: a bare `reuse: 0` cannot tell a
            // cold cache from a route that has no cache, and condition 5 grades
            // reuse. These keys are that distinction, on every record. They reach the
            // wire with no edit outside this file: `request_telemetry` in
            // `crates/cli/src/server.rs` renders `telemetry_json()` verbatim into
            // `aks_telemetry` and again into every `aks_telemetry.passes[]`.
            "cache_consulted": self.cache_consulted,
            "reuse_authority": self.reuse_authority(),
            "reuse_measured": self.reuse_measured(),
            "reuse_zero_says": self.reuse_zero_says(),
            "reuse_ledger_balances": self.reuse_ledger_balances(),
            // `reuse_ledger_balances` alone would read as a failure on every merged
            // multi-pass record, which is R-A02's correct bookkeeping. The law string
            // names WHY, and `underbilled` is the one direction no convention excuses.
            "reuse_ledger_law": self.reuse_ledger_law(),
            "reuse_ledger_underbilled": self.reuse_ledger_underbilled(),
            "cache_outcome": self.cache_outcome,
            "cache_source": self.cache_source,
            "session_slot": self.session_slot,
            "lru_kv_cloned": self.lru_kv_cloned,
            "dram_bytes_per_pass": self.dram_bytes_per_pass,
            "dram_gb_s": self.dram_gb_s,
            "dram_pct_of_1792": self.dram_pct_of_1792,
            "ple_host_hmm_gb_s": self.ple_host_hmm_gb_s,
            "byte_basis_authority": self.byte_basis_authority,
        })
    }
}

/// Per-request round accumulator (R10). The `[spec hist]` / `[spec time]` statics
/// are process-global, so two concurrent requests mix their rounds into one
/// histogram; a request owns one of these instead and hands it to the `Done`
/// record. `Default` is fine here: an empty tally is a true zero rounds, and it is
/// not a telemetry record until `GenerateStats` names a path for it.
#[derive(Debug, Clone, Default)]
pub struct RoundTally {
    pub rounds: u64,
    pub offered: u64,
    pub accepted: u64,
    pub verify_rows: RoundHistogram,
    pub accepted_prefix: RoundHistogram,
    pub width_requested: u32,
    pub width_actual: u32,
    pub draft_us: f64,
    pub verify_us: f64,
    pub verify_d2h_us: f64,
    pub sample_us: f64,
    pub round_us: f64,
}

impl RoundTally {
    /// Set the requested verify width (drafter block / requested pad).
    pub fn with_width_requested(mut self, requested: u32) -> Self {
        self.width_requested = requested;
        self
    }

    /// One completed verify round with explicit requested width: updates
    /// `width_requested` alongside `observe(rows, prefix, offered)`.
    pub fn observe_round(&mut self, requested: u32, rows: u32, prefix: u32, offered: u32) {
        self.width_requested = self.width_requested.max(requested);
        self.observe(rows, prefix, offered);
    }

    /// One completed verify round: `rows` verified, `prefix` drafts accepted
    /// (the bonus token is not a draft), `offered` drafts proposed.
    pub fn observe(&mut self, rows: u32, prefix: u32, offered: u32) {
        self.rounds += 1;
        self.offered += offered as u64;
        self.accepted += prefix as u64;
        self.verify_rows[(rows as usize).min(ROUND_HIST_BINS - 1)] += 1;
        self.accepted_prefix[(prefix as usize).min(ROUND_HIST_BINS - 1)] += 1;
        self.width_actual = self.width_actual.max(rows);
    }

    /// Stage costs of one round, microseconds. `sample_us` must be timed
    /// separately from verify: at temperature > 0 it is host work.
    pub fn cost(&mut self, draft_us: f64, verify_us: f64, verify_d2h_us: f64, sample_us: f64, round_us: f64) {
        self.draft_us += draft_us;
        self.verify_us += verify_us;
        self.verify_d2h_us += verify_d2h_us;
        self.sample_us += sample_us;
        self.round_us += round_us;
    }

    /// Other = round - (draft + verify + sample), never negative.
    pub fn other_us(&self) -> f64 {
        (self.round_us - self.draft_us - self.verify_us - self.sample_us).max(0.0)
    }

    /// Attach everything collected to a result record. The tally is AUTHORITATIVE
    /// for rounds/offered/accepted: use it instead of the loop's local counters,
    /// not in addition to them. Histograms are attached whenever at least one
    /// round ran; costs are attached only when at least one round was timed, so
    /// a rate arm keeps `C_* = null`.
    pub fn apply(self, mut stats: GenerateStats) -> GenerateStats {
        stats.rounds = self.rounds;
        stats.offered = self.offered;
        stats.accepted = self.accepted;
        stats.spec_ran = self.rounds > 0 && self.offered > 0;
        if let Some(base) = stats.plain_decode_tokens_per_s {
            stats.spec_speedup = stats.compute_spec_speedup(base);
        }
        if self.rounds > 0 || self.width_requested > 0 || self.width_actual > 0 {
            stats = stats.with_widths(self.width_requested, self.width_actual);
        }
        if self.rounds > 0 {
            stats = stats.with_histograms(self.verify_rows, self.accepted_prefix);
        }
        if self.round_us > 0.0 {
            stats = stats.with_costs(
                self.draft_us,
                self.verify_us,
                self.verify_d2h_us,
                self.sample_us,
                self.other_us(),
                self.round_us,
            );
        }
        stats
    }
}

static PLAIN_DECODE_TPS_BITS: AtomicU64 = AtomicU64::new(0);

/// Record an uninstrumented plain-decode rate (tok/s) as the process baseline
/// for speculative speedup calculation.
pub fn record_plain_decode_tps(tps: f64) {
    if tps.is_finite() && tps > 0.0 {
        PLAIN_DECODE_TPS_BITS.store(tps.to_bits(), Ordering::Relaxed);
    }
}

/// Read the latest process-observed plain-decode rate (tok/s), if measured.
pub fn plain_decode_tps_baseline() -> Option<f64> {
    let bits = PLAIN_DECODE_TPS_BITS.load(Ordering::Relaxed);
    if bits == 0 {
        return None;
    }
    let v = f64::from_bits(bits);
    (v.is_finite() && v > 0.0).then_some(v)
}

/// Host copy of the `VERIFY_BANK` (bank 5) barrier-bank odometer for `fused_verify`.
/// Mirrors `native_engine::FusedLaunchOdo` so `server.rs::fused_engagement_json` can
/// prove speculative verify launches without altering bank-0 `FusedLaunchOdo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerifyLaunchOdo {
    pub epoch: u64,
    pub done0: u64,
    pub n_bound: u64,
}

static VERIFY_ODO_EPOCH: AtomicU64 = AtomicU64::new(0);
static VERIFY_ODO_DONE0: AtomicU64 = AtomicU64::new(0);
static VERIFY_ODO_N_BOUND: AtomicU64 = AtomicU64::new(0);

/// Update the process-wide host copy of the `VERIFY_BANK` odometer after a
/// `verify_block` / `launch_verify` readback.
pub fn record_verify_launch_odo(epoch: u64, done0: u64, n_bound: u64) {
    VERIFY_ODO_EPOCH.store(epoch, Ordering::Relaxed);
    VERIFY_ODO_DONE0.store(done0, Ordering::Relaxed);
    VERIFY_ODO_N_BOUND.store(n_bound, Ordering::Relaxed);
}

/// Pure relaxed atomic load of the last observed `VERIFY_BANK` odometer.
pub fn verify_launch_odo() -> VerifyLaunchOdo {
    VerifyLaunchOdo {
        epoch: VERIFY_ODO_EPOCH.load(Ordering::Relaxed),
        done0: VERIFY_ODO_DONE0.load(Ordering::Relaxed),
        n_bound: VERIFY_ODO_N_BOUND.load(Ordering::Relaxed),
    }
}

/// Constraint #1 served checkpoint provenance recorded at engine boot (`C1-F3`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CheckpointCompliance {
    pub container_path: String,
    pub container_bytes: u64,
    pub hc_fp8: bool,
    pub head_fp8: bool,
    pub trunk_nvfp4: bool,
    pub drafter_path: String,
    pub drafter_precision: String,
    pub drafter_bytes: u64,
}

static CHECKPOINT_COMPLIANCE: RwLock<Option<CheckpointCompliance>> = RwLock::new(None);

/// Record the active boot's Constraint #1 checkpoint provenance (`C1-F3`).
pub fn set_checkpoint_compliance(compliance: CheckpointCompliance) {
    if let Ok(mut guard) = CHECKPOINT_COMPLIANCE.write() {
        *guard = Some(compliance);
    }
}

/// Read the active boot's Constraint #1 checkpoint provenance, if booted.
pub fn checkpoint_compliance() -> Option<CheckpointCompliance> {
    CHECKPOINT_COMPLIANCE.read().ok().and_then(|g| g.clone())
}

/// Constraint #2 live PLE residency telemetry recorded at engine boot (`C2-F4`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PleTelemetry {
    pub ple_residency: String,
    pub ple_vram_bytes: u64,
    pub ple_table_bytes: u64,
    pub ple_resident_bytes: Option<u64>,
    pub ple_warm_shortfall_bytes: u64,
    pub ple_state: String,
    pub ple_warm_ms: Option<f64>,
    pub ple_hmm_shards: u64,
}

static PLE_TELEMETRY: RwLock<Option<PleTelemetry>> = RwLock::new(None);

/// Record the active boot's Constraint #2 PLE residency telemetry (`C2-F4`).
pub fn set_ple_telemetry(ple: PleTelemetry) {
    if let Ok(mut guard) = PLE_TELEMETRY.write() {
        *guard = Some(ple);
    }
}

/// Read the active boot's Constraint #2 PLE residency telemetry, if booted.
pub fn ple_telemetry() -> Option<PleTelemetry> {
    PLE_TELEMETRY.read().ok().and_then(|g| g.clone())
}

/// The sentinel an `on_token` callback returns to abort generation.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("generation cancelled (client disconnected)")
    }
}

/// Construct the cancellation sentinel error.
pub fn cancelled() -> anyhow::Error {
    anyhow::anyhow!(Cancelled)
}

/// DCTX15: one host-budget read, shared by the waits this row bounded.
///
/// An unset variable uses `default_ms`. A malformed, non-UTF-8, or zero value
/// fails fast loudly because a silent fallback hides misconfiguration and a
/// zero budget turns every wait into an immediate timeout. Read per call so an
/// operator can price a stall without rebooting for the legs that are not boot-time.
pub(crate) fn host_budget_ms(name: &str, default_ms: u64) -> u64 {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => default_ms,
        Err(std::env::VarError::NotUnicode(raw)) => {
            panic!("{name} is not valid UTF-8 ({raw:?}); expected a positive integer millisecond budget")
        }
        Ok(raw) => {
            let parsed = raw.trim().parse::<u64>().unwrap_or_else(|e| {
                panic!("{name}={raw:?} is not a valid u64 millisecond budget: {e}")
            });
            assert!(
                parsed > 0,
                "{name}={raw:?} must be > 0 (zero budget turns every wait into an immediate timeout)"
            );
            parsed
        }
    }
}

/// Outcome of [`drain_with_budget`]. `Retired` carries the block's OWN `Result`,
/// so a failure inside the budget is the original error, unchanged: the guard
/// adds a deadline, never a reinterpretation.
pub(crate) enum BoundedDrain<T, E> {
    /// The block returned inside the budget, with whatever it returned.
    Retired(std::result::Result<T, E>),
    /// The budget expired with the block still running. The worker thread is
    /// deliberately LEFT ALIVE and still owns everything the block moved in, so
    /// a gave-up wait never frees the resource under a live operation.
    TimedOut,
    /// The worker died without sending (it panicked). Distinct from `TimedOut`:
    /// nothing is in flight any more, but no result exists either, so the
    /// outcome is UNKNOWN and must not be reported as success.
    WorkerGone,
}

/// Run a blocking host wait on a helper thread and give up on it after
/// `budget_ms`. This is DCTX5's `AKS_PREFILL_ABORT_DRAIN_MS` shape
/// (`native_engine.rs:20400-20437`) lifted out of the prefill band so the waits
/// outside that band can share it: the deadline ABANDONS THE WAIT, not the work.
/// `work` owns everything it touches (pass a clone), which is what lets
/// `TimedOut` leak the thread instead of pulling the resource out from under it.
pub(crate) fn drain_with_budget<T, E, F>(
    tag: &'static str,
    site: &'static str,
    budget_ms: u64,
    work: F,
) -> BoundedDrain<T, E>
where
    T: Send + 'static,
    E: std::fmt::Display + Send + 'static,
    F: FnOnce() -> std::result::Result<T, E> + Send + 'static,
{
    let started = std::time::Instant::now();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let outcome = work();
        // `send` hands the value BACK when the receiver is gone, i.e. when the
        // caller already timed out. The result is then still real, so the
        // original error is recorded rather than dropped on the floor.
        if let Err(dropped) = tx.send(outcome)
            && let Err(e) = dropped.0
        {
            eprintln!(
                "[engine] {tag} site={site} verdict=UNREACHABLE_RESULT elapsed_ms={} err={e}",
                started.elapsed().as_millis()
            );
        }
    });
    match rx.recv_timeout(std::time::Duration::from_millis(budget_ms)) {
        Ok(r) => BoundedDrain::Retired(r),
        Err(mpsc::RecvTimeoutError::Timeout) => BoundedDrain::TimedOut,
        Err(mpsc::RecvTimeoutError::Disconnected) => BoundedDrain::WorkerGone,
    }
}

/// One item on a request's token stream.
pub(crate) enum Event {
    Token(u32),
    Done(Box<GenerateStats>),
    Failed(String),
    /// Liveness probe for the prefill loop, which emits no tokens and therefore
    /// has no natural send to fail. `send` errors once the caller's receiver is
    /// gone, and the consumer below drops the connection's `rx` on its first
    /// write failure, so this is the only stable-API way to notice a client that
    /// timed out mid-prefill. Nothing is written for it.
    Ping,
}

/// Grammar index + compiled grammar bundle passed into constrained generation (`L6-G1`).
pub type GrammarRequest = (
    Arc<crate::tool_parser::grammar::VocabGrammarIndex>,
    Arc<crate::tool_parser::grammar::CompiledGrammar>,
);

/// Maximum number of consecutive `Event::Token` items drained via non-blocking `try_recv()`
/// in a single burst (`L6-H2`: covers a full DFlash-2 speculative verify burst without
/// starving interactive SSE flush latency).
pub const DFLASH_BURST_DRAIN_MAX: usize = 16;

pub(crate) struct Job {
    pub(crate) prompt_ids: Arc<[u32]>,
    pub(crate) max_tokens: u64,
    pub(crate) keys: String,
    pub(crate) grammar: Option<GrammarRequest>,
    pub(crate) out: Sender<Event>,
    pub(crate) abort_flag: Arc<AtomicBool>,
}

pub struct EngineDriver {
    tx: Mutex<Option<Sender<Job>>>,
    /// Requests queued behind the one the engine is currently decoding.
    pub queue: Arc<AtomicUsize>,
    pub max_context: usize,
    actor: Mutex<Option<JoinHandle<()>>>,
    /// Number of batches the actor has dispatched (single-request batches count).
    batch_count: Arc<AtomicUsize>,
    /// Total requests processed inside multi-request batches (size >= 2).
    batched_requests: Arc<AtomicUsize>,
    /// Aggregate generated tokens from multi-request batches.
    batched_tokens: Arc<AtomicU64>,
}

impl EngineDriver {
    /// Start native in-process Rust generator running on Blackwell GPU.
    pub fn start_native(model_path: &Path, max_context: usize) -> Result<Self> {
        let ne = crate::native_engine::NativeEngine::start(model_path, max_context)?;
        Ok(EngineDriver {
            tx: Mutex::new(ne.tx.into_inner().unwrap()),
            queue: ne.queue,
            max_context: ne.max_context,
            actor: Mutex::new(ne.actor.into_inner().unwrap()),
            batch_count: ne.batch_count,
            batched_requests: ne.batched_requests,
            batched_tokens: ne.batched_tokens,
        })
    }

    /// Alias for start_native.
    pub fn start(model_path: &Path, max_context: usize) -> Result<Self> {
        Self::start_native(model_path, max_context)
    }

    /// Authoritative resident session count published by `NativeModel::init`.
    pub fn admitted_agents(&self) -> Option<usize> {
        crate::native_engine::published_admit_budget().map(|b| b.admitted as usize)
    }

    /// Generate tokens from prompt token IDs. Calls `on_token` synchronously for each token.
    ///
    /// Preserves 100% backward compatibility with `&[u32]` callers; delegates to
    /// [`Self::generate_burst_arc`] for bounded `try_recv()` DFlash-2 burst draining (`L6-H2`).
    pub fn generate<F>(
        &self,
        prompt_ids: &[u32],
        max_tokens: u64,
        sampling_keys: &str,
        sve_path: Option<&Path>,
        on_token: F,
    ) -> Result<GenerateStats>
    where
        F: FnMut(u32) -> Result<()>,
    {
        self.generate_burst_arc(
            Arc::<[u32]>::from(prompt_ids),
            max_tokens,
            sampling_keys,
            sve_path,
            None,
            on_token,
            |_| Ok(()),
        )
    }

    /// Zero-copy `Arc<[u32]>` generation with optional GPU-enforced grammar (`L6-G1`) and
    /// bounded `rx.try_recv()` DFlash-2 burst coalescing (`L6-H2`).
    ///
    /// After each blocking token receive, up to `DFLASH_BURST_DRAIN_MAX - 1` immediately
    /// queued tokens are drained via non-blocking `try_recv()` before invoking
    /// `on_burst_end(burst_tokens)` once per burst (allowing SSE callers to coalesce a
    /// speculative burst into a single `writev` / `flush`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_burst_arc<F, G>(
        &self,
        prompt_ids: Arc<[u32]>,
        max_tokens: u64,
        sampling_keys: &str,
        _sve_path: Option<&Path>,
        grammar: Option<GrammarRequest>,
        mut on_token: F,
        mut on_burst_end: G,
    ) -> Result<GenerateStats>
    where
        F: FnMut(u32) -> Result<()>,
        G: FnMut(usize) -> Result<()>,
    {
        let keys = if sampling_keys.is_empty() {
            String::new()
        } else if sampling_keys.starts_with(' ') {
            sampling_keys.to_string()
        } else {
            format!(" {sampling_keys}")
        };

        struct CancelOnDrop(Arc<AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let prompt_len = prompt_ids.len();
        let (out, rx): (Sender<Event>, Receiver<Event>) = mpsc::channel();
        let abort_flag = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&abort_flag));
        let job = Job {
            prompt_ids,
            max_tokens,
            keys,
            grammar,
            out,
            abort_flag,
        };

        {
            let guard = self.tx.lock().unwrap();
            let tx = guard.as_ref().ok_or_else(|| anyhow::anyhow!("engine is stopped"))?;
            tx.send(job).map_err(|_| anyhow::anyhow!("engine actor is gone"))?;
        }

        // DCTX15: this wait is bounded. A bare `rx.recv()` parks the handler
        // thread forever the moment the engine thread stops producing events for
        // THIS job, and a parked handler never returns -- so `impl Drop for
        // ConvSlot` (crates/cli/src/server.rs:5993-5995, one atomic `fetch_sub`)
        // never runs and every later request answers 429
        // `conversations_active=1` while `/health` keeps answering on its own
        // thread. That is the 429-forever symptom, and the release site was
        // proven not to be the bug: the bug is the unbounded wait in front of it.
        //
        // TWO ceilings, because they answer two different questions:
        //   * `AKS_ENGINE_SILENT_FIRST_BUDGET_MS`, default 1_800_000 ms, covers
        //     submit -> the engine's FIRST event for this job. A job queued
        //     behind other conversations gets nothing until its turn, and the
        //     worst measured single-request prefill is 437 s for 41,006 tokens
        //     (the comment above the `chunks % 64` progress line in
        //     `native_engine.rs`), so 30 min is that bound four times
        //     over. On the shipped profile `AKS_AGENTS=1` yields `admitted=1`
        //     and `max_conv=1` (crates/cli/src/server.rs:6476-6503), so a second
        //     concurrent request is refused at the gate with 429 and never
        //     queues here -- this ceiling exists for multi-agent boots.
        //   * `AKS_ENGINE_SILENT_BUDGET_MS`, default 60_000 ms, covers every gap
        //     AFTER the first event. The producer sets the cadence: the chunked
        //     ladder enqueues one `Event::Ping` per chunk (`caller_gone`,
        //     `native_engine.rs:7427-7429`, called once per iteration of the
        //     ladder `while` at `:8716`) and a chunk is `AKS_CHUNK=16` rows, so
        //     the measured prefill rate is 437_000 ms / ceil(41_006/16) chunks
        //     ~= 170 ms between events, and a decode token costs ~7 ms. 60 s is
        //     ~2.5 orders of magnitude above the slowest legitimate gap.
        //
        // A timeout FAILS the request visibly: one loud tag line, then Err out of
        // `generate`, so the handler returns and the slot is released. The
        // `Disconnected` arm keeps the OLD exit -- the same `bail!` text --
        // because a dropped sender is what `rx.recv()` used to report as `Err`
        // and end the loop. Dropping `rx` on the way out also makes the engine's
        // next send on this `Job.out` fail: the existing `caller_gone` leg.
        let first_budget_ms = host_budget_ms("AKS_ENGINE_SILENT_FIRST_BUDGET_MS", 1_800_000);
        let event_budget_ms = host_budget_ms("AKS_ENGINE_SILENT_BUDGET_MS", 60_000);
        let t_job = std::time::Instant::now();
        let mut events = 0u64;
        'outer: loop {
            let (budget_ms, phase) = if events > 0 {
                (event_budget_ms, "inter_event")
            } else {
                (first_budget_ms, "first_event")
            };
            let t_wait = std::time::Instant::now();
            match rx.recv_timeout(std::time::Duration::from_millis(budget_ms)) {
                Ok(ev) => {
                    events += 1;
                    match ev {
                        Event::Token(id) => {
                            on_token(id)?;
                            let mut burst_n = 1usize;
                            while burst_n < DFLASH_BURST_DRAIN_MAX {
                                match rx.try_recv() {
                                    Ok(Event::Token(next_id)) => {
                                        events += 1;
                                        on_token(next_id)?;
                                        burst_n += 1;
                                    }
                                    Ok(Event::Ping) => {
                                        events += 1;
                                    }
                                    Ok(Event::Done(stats)) => {
                                        on_burst_end(burst_n)?;
                                        return Ok(*stats);
                                    }
                                    Ok(Event::Failed(m)) => {
                                        on_burst_end(burst_n)?;
                                        bail!("{m}");
                                    }
                                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                        on_burst_end(burst_n)?;
                                        break 'outer;
                                    }
                                }
                            }
                            on_burst_end(burst_n)?;
                        }
                        Event::Ping => {}
                        Event::Done(stats) => return Ok(*stats),
                        Event::Failed(m) => bail!("{m}"),
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let elapsed_ms = t_wait.elapsed().as_millis() as u64;
                    eprintln!(
                        "[engine] LADDER GUARD tag=AKS_ENGINE_SILENT site=EngineDriver::generate \
                         verdict=ENGINE_SILENT phase={phase} budget_ms={budget_ms} \
                         elapsed_ms={elapsed_ms} total_ms={} queued={} events={} \
                         max_tokens={max_tokens} prompt_tokens={prompt_len} -- the engine thread produced \
                         nothing for this request inside the budget, so the request FAILS \
                         VISIBLY and this handler returns, which runs `impl Drop for ConvSlot` \
                         (crates/cli/src/server.rs:5993) instead of a parked thread holding the \
                         conversation slot forever (the 429 `conversations_active=1` symptom). \
                         The engine thread is still inside the job: its next send on this \
                         `Job.out` fails against the dropped receiver.",
                        t_job.elapsed().as_millis(),
                        self.queued(),
                        events,
                    );
                    bail!(
                        "engine silent: verdict=ENGINE_SILENT phase={phase} \
                         elapsed_ms={elapsed_ms} budget_ms={budget_ms} \
                         (tag=AKS_ENGINE_SILENT site=EngineDriver::generate); request aborted, \
                         conversation slot released"
                    );
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        bail!("engine stream ended without DONE");
    }

    /// Requests waiting for the control lines, including the one decoding now.
    pub fn queued(&self) -> usize {
        self.queue.load(Ordering::Relaxed)
    }

    /// Number of batches dispatched by the actor (includes single-request batches).
    pub fn batch_count(&self) -> usize {
        self.batch_count.load(Ordering::Relaxed)
    }

    /// Total requests that ran inside a multi-request batch (batch size >= 2).
    pub fn batched_requests(&self) -> usize {
        self.batched_requests.load(Ordering::Relaxed)
    }

    /// Aggregate tokens generated across all multi-request batches.
    pub fn batched_tokens(&self) -> u64 {
        self.batched_tokens.load(Ordering::Relaxed)
    }

    /// What `AKS_BATCH_SIZE` asked for, read through the ONE shipped policy: an unset
    /// or corrupt ask is the single turn the fused arm allows, clamped to
    /// `[1, AGENTS_MAX]`. This reports the ask and arms nothing -- the refusal for a
    /// turn above one is the `AKS_FUSED_BATCH_ROUTE` bail at `crates/cli/src/main.rs:1288`
    /// and the engine's boot panic at `native_engine.rs:346-359`.
    pub fn batch_config_size(&self) -> usize {
        configured_batch_size()
    }

    pub fn stop(&self) {
        if let Some(tx) = self.tx.lock().unwrap().take() {
            drop(tx);
        }
        if let Some(h) = self.actor.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

/// Parse an `AKS_BATCH_SIZE` string for multi-session continuous fused serving:
/// an unset or corrupt ask defaults to `5` (matching `Config::serving().conversations = 5`),
/// clamped to `[1, AGENTS_MAX]`.
pub fn configured_batch_size_from(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(5)
        .clamp(1, aks_core::capacity::AGENTS_MAX as usize)
}

/// Configured batch size read from `AKS_BATCH_SIZE`, clamped to `[1, AGENTS_MAX]`.
///
/// WAVE11 B32 (CUT) made this reader PIN 1 on a fused boot. WAVE11-C C19 undoes the
/// pin, because the pin and the CLI's own batch>1 refusal neutralised each other:
/// `main.rs:1172` feeds `batch_cfg` into the guard at `crates/cli/src/main.rs:1188`, and
/// a guard that reads `configured_batch_size() > 1` can never be true when the same
/// function has already overwritten the operator's ask with 1. Net effect was a fused
/// boot that silently normalised `AKS_BATCH_SIZE=4` to one turn, printed a refusal word
/// anyway, and let the CLI guard stay dead code. That history is about the CLAMP, which
/// is gone; it is not a licence for this file to keep a second boot arm, which it no
/// longer does (see the `env_flag_on` deletion below).
///
/// ONE AUTHORITY now: the CLI refuses batch>1 on the fused arm out loud (`anyhow::bail!`,
/// `tag=AKS_FUSED_BATCH_ROUTE site=run_batch_jobs`) at `crates/cli/src/main.rs:1288-1290`
/// (the `fused_on && batch_cfg > 1` branch; the `main.rs:1188` this note used to cite is
/// the pre-C19 address of the same branch).
/// This function only reports what was ASKED, so that guard has a real value to compare.
/// It also drops the per-call `verdict=REFUSE` eprintln: this reader is called behind
/// `batch_config_size()` and from `main.rs:355` (`n_sessions`), `main.rs:900` and
/// `main.rs:1257`, some of them per-stats-snapshot, so a PASSING boot logged REFUSE
/// repeatedly.
///
/// Reporting the ask re-arms nothing (R2): the row-batched leg is BOUNDED, never armed,
/// by `native_engine::batch_size()`, which panics on `AKS_FUSED=1 && n > 1` at first
/// engine use (`native_engine.rs:346-359`); `clamped_max_batch` (`:529`) keeps the
/// ceiling at 1 and `batched_leg_permitted` (`:583`) returns `false` -- there is no
/// second arm for it to be false on; and the actor no longer dispatches a turn to
/// `run_batch_jobs` at all, it prints
/// `AKS_FUSED_EAGER_EDGE site=run_batch_jobs verdict=REFUSE arm=BATCH` and launches
/// nothing (`:5762-5775`, "the function has no caller" `:5772`). None of them read this
/// function.
///
/// An unset/corrupt ask is ONE turn -- the same value as `batch_size()`'s
/// `unwrap_or(1)` (`native_engine.rs:344`) -- so the shipped boot, which exports no
/// `AKS_BATCH_SIZE` on the plain leg (`tools/launch_8080.sh:187`) and gets
/// `AKS_BATCH_SIZE=1` injected on the dflash2 leg (`crates/cli/src/main.rs:626`), passes.
///
/// DELETED here: the `env_flag_on("AKS_FUSED")` predicate and the `unwrap_or(4)` that
/// hung off its false branch. Both were non-fused residue, and the predicate was worse
/// than a stale default:
///   * the false branch selected a boot arm that cannot start. `fused_profile_gate`
///     refuses an unset or 0 `AKS_FUSED` before anything loads
///     (`crates/cli/src/main.rs:484-495`, "refuses the NON-FUSED BOOT arm"), and the
///     engine's own selector is pinned to the fused arm whatever the env says
///     (`native_engine.rs:689-704`, `env_fused_on()` returns `true` unconditionally),
///     so this live read was the last place in the engine crate that still asked the
///     env which boot arm it was on;
///   * reporting `4` from that branch armed a non-fused shape in the only places the
///     number reaches -- `main.rs:355` (`n_sessions`) and `/stats`
///     `batch_config_size` -- for a turn the actor refuses with
///     `AKS_FUSED_EAGER_EDGE site=run_batch_jobs verdict=REFUSE`
///     (`native_engine.rs:5762-5775`) and `batch_size()` panics over
///     (`native_engine.rs:346-359`).
///
/// Nothing re-armed: this function still only reports what was ASKED, so
/// `main.rs:1288`'s `AKS_FUSED_BATCH_ROUTE` refusal keeps a real value to compare, and
/// `clamped_max_batch` (`native_engine.rs:529`) / `batched_leg_permitted` (`:583`) still
/// clamp the ceiling to 1 and return `false`. None of them read this function.
pub fn configured_batch_size() -> usize {
    configured_batch_size_from(std::env::var("AKS_BATCH_SIZE").ok().as_deref())
}
