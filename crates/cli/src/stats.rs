//! Live counters for `aksie` (D3). Dependency-free: the TUI crate is not in the offline
//! registry cache, so the panel is hand-rendered ANSI and the numbers come from atomics.
//!
//! G8 (host loop <= 1.5 ms per decode step) and G4 (acceptance >= 1.3) are reported here
//! with their gate markers, so the operator sees a miss on the panel, not in a log file.
//!
//! R10: every speculative number here comes from the engine's typed `GenerateStats`
//! record, per request. Acceptance is `1 + accepted/rounds` over COMPLETE rounds —
//! never `1 + depth*accepted/drafted`, which assumes a block width the engine does
//! not necessarily run. A gauge with no producer is deleted, not left at zero.

use aks_engine::engine_driver::{
    checkpoint_compliance, ple_telemetry, GenerateStats, RunPath, REUSE_AUTHORITY_BATCH,
    REUSE_AUTHORITY_CACHE, ROUND_HIST_BINS,
};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

fn put(slot: &AtomicU64, v: f64) {
    slot.store(v.to_bits(), Ordering::Relaxed);
}
fn get(slot: &AtomicU64) -> f64 {
    f64::from_bits(slot.load(Ordering::Relaxed))
}
fn add(slot: &AtomicU64, n: u64) {
    slot.fetch_add(n, Ordering::Relaxed);
}
fn add_f64(slot: &AtomicU64, delta: f64) {
    if delta == 0.0 || !delta.is_finite() {
        return;
    }
    let _ = slot.try_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
        Some((f64::from_bits(bits) + delta).to_bits())
    });
}

/// G8 target, microseconds of CPU per decode step.
pub const CPU_GATE_US: f64 = 1500.0;
/// G4 target, NET tokens per COMPLETE speculative round (tau).
pub const ACCEPT_GATE: f64 = 1.3;
/// Phase 2 DFlash2 target, NET tokens per COMPLETE speculative round (`tau >= 2.0`).
pub const DFLASH2_TAU_GATE: f64 = 2.0;

/// Number of lock-free histogram buckets for per-stage latency telemetry (`L6-O1`).
pub const LATENCY_HIST_BINS: usize = 16;

/// Upper bounds in microseconds for buckets `0..15` (`bucket 15` is `> 5_000_000 us`).
pub const LATENCY_HIST_BOUNDS_US: [u64; LATENCY_HIST_BINS] = [
    100,
    250,
    500,
    1_000,
    2_500,
    5_000,
    10_000,
    25_000,
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_500_000,
    5_000_000,
    u64::MAX,
];

/// Lock-free 16-bucket microsecond latency histogram (`[AtomicU64; 16]`, zero mutexes /
/// zero heap allocations on hot paths). Emits `null` summary percentiles when `count == 0`
/// (F5: never report a zero measurement when no producer has recorded a sample).
#[derive(Default)]
pub struct Log2Hist16 {
    pub buckets: [AtomicU64; LATENCY_HIST_BINS],
    pub count: AtomicU64,
    pub sum_us: AtomicU64,
    pub max_us: AtomicU64,
}

impl Log2Hist16 {
    #[inline]
    pub fn bucket_index(us: u64) -> usize {
        for (i, &bound) in LATENCY_HIST_BOUNDS_US[..LATENCY_HIST_BINS - 1]
            .iter()
            .enumerate()
        {
            if us <= bound {
                return i;
            }
        }
        LATENCY_HIST_BINS - 1
    }

    #[inline]
    pub fn observe_us(&self, us: u64) {
        let idx = Self::bucket_index(us);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
    }

    fn percentile_us(
        buckets: &[u64; LATENCY_HIST_BINS],
        count: u64,
        max_us: u64,
        num: u64,
        den: u64,
    ) -> Option<u64> {
        if count == 0 {
            return None;
        }
        let target = count.saturating_mul(num).div_ceil(den).max(1);
        let mut acc = 0u64;
        for (i, &b) in buckets.iter().enumerate() {
            acc = acc.saturating_add(b);
            if acc >= target {
                return Some(LATENCY_HIST_BOUNDS_US[i].min(max_us));
            }
        }
        Some(max_us)
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let mut buckets = [0u64; LATENCY_HIST_BINS];
        for (i, slot) in self.buckets.iter().enumerate() {
            buckets[i] = slot.load(Ordering::Relaxed);
        }
        let count = self.count.load(Ordering::Relaxed);
        let sum_us = self.sum_us.load(Ordering::Relaxed);
        let max_us = self.max_us.load(Ordering::Relaxed);
        let mean_us = (count > 0).then(|| sum_us as f64 / count as f64);
        let p50_us = Self::percentile_us(&buckets, count, max_us, 50, 100);
        let p95_us = Self::percentile_us(&buckets, count, max_us, 95, 100);
        let p99_us = Self::percentile_us(&buckets, count, max_us, 99, 100);
        let max_opt = (count > 0).then_some(max_us);
        json!({
            "count": count,
            "mean_us": mean_us,
            "p50_us": p50_us,
            "p95_us": p95_us,
            "p99_us": p99_us,
            "max_us": max_opt,
            "buckets": buckets,
        })
    }
}

/// Cache-line aligned live counters (`#[repr(C, align(64))]`) so hot per-connection
/// HTTP atomics do not false-share cache lines with inference rate/speculation gauges.
#[repr(C, align(64))]
#[derive(Default)]
pub struct Stats {
    // --- Cache line 0: hot HTTP traffic counters ---
    /// Every HTTP request, including /stats polls, so the panel row cannot be inflated by an
    /// operator watching the terminal.
    pub http_requests: AtomicU64,
    _pad_http_requests: [u64; 7],

    // --- Cache line 1: hot in-flight gauge ---
    pub inflight: AtomicU64,
    _pad_inflight: [u64; 7],

    // --- Cache line 2: inference request counter ---
    /// Inference requests (the /v1 completions routes). Panel and G5 arithmetic read this.
    pub requests: AtomicU64,
    _pad_requests: [u64; 7],

    // --- Cache line 3: rate, latency, and queue gauges ---
    pub decode_tps: AtomicU64,
    pub prefill_tps: AtomicU64,
    pub ttft_ms: AtomicU64,
    pub tree_verify_latency_us: AtomicU64,
    /// Requests the engine actor is holding: queued behind the one decoding now.
    pub engine_queue: AtomicU64,
    pub cpu_us_per_step: AtomicU64,
    /// G8 samples published via `set_cpu_us_per_step`. 0 means the gauge has no live
    /// producer: the snapshot then serves `null` and the panel prints `n/a`, so a gate
    /// can never pass on a silent zero (F5).
    pub cpu_samples: AtomicU64,
    pub vision_ms_per_image: AtomicU64,
    pub images: AtomicU64,

    // --- Cache line 4: speculative decode totals ---
    /// Draft tokens OFFERED to verify, summed over requests (`offered`).
    pub drafted: AtomicU64,
    pub accepted: AtomicU64,
    /// Complete speculative rounds, summed over requests. The acceptance divisor.
    pub rounds: AtomicU64,
    /// First-class DFlash 2 speculative decode metrics.
    pub dflash2_rounds_total: AtomicU64,
    pub dflash2_tokens_accepted_total: AtomicU64,
    pub dflash2_tokens_drafted_total: AtomicU64,
    /// Requests that produced a result, split by whether speculation actually ran.
    pub spec_requests: AtomicU64,
    pub spec_ran_requests: AtomicU64,

    // --- Cache line 5: per-request outcome & token accounting counters ---
    /// Explicit non-result completions (`GenerateStats::void`): never rate evidence.
    pub void_requests: AtomicU64,
    pub cancelled_requests: AtomicU64,
    /// Tokens the engine says it published, summed over requests. Cross-checks the
    /// server's own collector count, which is what `usage.completion_tokens` reports.
    pub generated_tokens: AtomicU64,
    pub prompt_tokens_exact: AtomicU64,
    pub prompt_tokens_estimated: AtomicU64,
    pub visual_tokens_total: AtomicU64,
    pub instrumented_requests: AtomicU64,
    pub cost_requests: AtomicU64,

    // --- Cache line 6: batch scheduling & width counters ---
    /// Batch scheduling stats (updated by the server from engine counters).
    pub batch_dispatched: AtomicU64,
    pub batch_multi_requests: AtomicU64,
    pub batch_multi_tokens: AtomicU64,
    pub batch_config_size: AtomicU64,
    /// Per-round width, histogram, and cost totals fed from `GenerateStats` / `RoundTally`.
    pub width_requested: AtomicU64,
    pub width_actual: AtomicU64,
    pub hist_requests: AtomicU64,
    _pad_batch: u64,

    // --- Cache line 7: stage cost accumulators ---
    pub c_draft_us: AtomicU64,
    pub c_verify_us: AtomicU64,
    pub c_verify_d2h_us: AtomicU64,
    pub c_sample_us: AtomicU64,
    pub c_other_us: AtomicU64,
    pub c_round_us: AtomicU64,
    _pad_cost: [u64; 2],

    // --- Cache lines 8+: residency, config, and histograms ---
    // R10/F5 applied to the KV/PLE trio: `kv_pages_used`, `evictions` and `ple_lookups`
    // had NO writer anywhere in `crates/` (they were stored at zero forever), so they are
    // deleted rather than served as permanent measurement-looking zeros. `kv_fill` died
    // with its numerator. A replacement must arrive WITH its producer.
    pub kv_pages_total: AtomicU64,
    pub vram_used_mib: AtomicU64,
    pub vram_total_mib: AtomicU64,
    pub ram_used_gib: AtomicU64,
    pub ram_total_gib: AtomicU64,
    pub ram_available_gib: AtomicU64,
    pub ram_eviction_safe_gib: AtomicU64,
    pub swap_used_gib: AtomicU64,

    /// Prompt accounting, split by honesty: counted by the checkpoint's own tokenizer vs
    /// estimated by the whitespace fallback, plus the visual tokens the images cost.
    /// 1 when the checkpoint's own tokenizer is loaded: text tokens are then COUNTED.
    /// 0 means the whitespace fallback, and the panel must say so.
    pub tokenizer_exact: AtomicU64,
    pub enforced_context: AtomicU64,
    pub device_window_positions: AtomicU64,
    pub max_agents: AtomicU64,
    pub gb_per_token: AtomicU64,
    /// Latest measured uninstrumented plain decode rate (tok/s, f64 bits), 0 = unset.
    pub plain_decode_tps: AtomicU64,
    /// Latest measured speculative decode rate (tok/s, f64 bits), 0 = unset.
    pub spec_decode_tps: AtomicU64,
    /// Phase 3 (`p3_stage_15`) container-census DRAM & HMM PLE telemetry slots.
    pub dram_bytes_per_pass: AtomicU64,
    pub dram_gb_s: AtomicU64,
    pub dram_pct_of_1792: AtomicU64,
    pub ple_host_hmm_gb_s: AtomicU64,

    // --- Cache line: prefix-reuse reporting, split by WHOSE ZERO IT IS ---
    // AUDIT-P1-CACHE gap 2 / ROWCHECK-A A10. `observe_request` used to read none of
    // `GenerateStats::{reuse, fresh, cache_consulted}`, so the panel had no reuse
    // number at all — the batched arm was only the half that the brief could see.
    // Every counter below is written from the record's OWN declared authority, so a
    // reused row is never silently summed together with a route that cannot reuse.
    /// Prompt rows reused from the session prefix cache, over records whose route
    /// actually consulted it (`reuse_measured`).
    pub cache_reuse_tokens: AtomicU64,
    /// Prompt rows those same cache-route records read fresh (prefilled).
    pub cache_fresh_tokens: AtomicU64,
    /// Result records from a cache-consulting route: the denominator of the rate.
    pub cache_route_requests: AtomicU64,
    /// Result records from the continuous-batch route. Its reuse is NOT counted above:
    /// `run_batch_jobs` voids the prefix cache on entry and prefills every prompt from
    /// position 0 (proof in `RunPath::consults_prefix_cache`), so it has none to count.
    pub batch_route_requests: AtomicU64,
    /// Prompt rows the batch route prefilled cold, which is its entire prompt.
    pub batch_route_prompt_tokens: AtomicU64,
    /// Records that LOST prompt rows: `reuse + fresh < prompt_tokens`. Only the
    /// under-billed direction is counted, because that is the only one both ledger
    /// conventions agree is illegal — `merge_telemetry` folds a multi-pass request's
    /// `reuse`/`fresh` while `prompt_tokens` stays the CLIENT prompt (R-A02), so a
    /// thinking continuation legitimately bills MORE than one prompt and counting the
    /// strict inequality would grade every such request as a violation. The per-record
    /// `reuse_ledger_law` string on the wire says which case a record is in.
    pub reuse_ledger_violations: AtomicU64,
    /// Batch records that arrived carrying a cache number anyway — i.e. the batched
    /// leg grew a cache decision and `with_reuse` was not used, so the declared
    /// `batch_route_no_cache` authority is now a lie. Non-zero means read
    /// `RunPath::consults_prefix_cache` again before trusting any reuse figure. Only
    /// `reuse` is tested here; a batch record's billing shape is the ledger counters'
    /// business and a merged one over-bills by design.
    pub batch_reuse_contract_violations: AtomicU64,
    /// Tripwire: a record whose `reuse_authority` this surface does not know — a route
    /// added on the engine side without updating the reporting side. Never folded into
    /// the reuse rate, which is exactly how a permanent zero gets mistaken for a
    /// measurement. Zero is the healthy value; it is a refusal counter, not a gauge.
    pub reuse_unknown_authority_requests: AtomicU64,

    pub verify_rows_hist: [AtomicU64; ROUND_HIST_BINS],
    pub accepted_prefix_hist: [AtomicU64; ROUND_HIST_BINS],
    /// Lock-free `[AtomicU64; 16]` per-stage latency histograms (`L6-O1`).
    pub ttft_hist: Log2Hist16,
    pub itl_hist: Log2Hist16,
    pub queue_wait_hist: Log2Hist16,
    pub tokenize_hist: Log2Hist16,
    pub grammar_hist: Log2Hist16,
    model: OnceLock<String>,
}

impl Stats {
    pub fn new() -> Arc<Stats> {
        Arc::new(Stats::default())
    }

    pub fn set_model(&self, id: &str) {
        let _ = self.model.set(id.to_string());
    }
    pub fn model(&self) -> &str {
        self.model.get().map(String::as_str).unwrap_or("")
    }

    // Typed setters: the counters are bit-cast f64 slots, so callers must not hand-code
    // that. F5: no `#[allow(dead_code)]` below may claim a caller that does not exist.
    // Each setter keeping its allow is listed with its real status in WAVE13 row C-STATS.
    pub fn set_decode_tps(&self, v: f64) { put(&self.decode_tps, v) } // live: server.rs:2928
    /// Publish the engine queue depth (the request decoding now counts as 1).
    pub fn set_engine_queue(&self, v: u64) { self.engine_queue.store(v, Ordering::Relaxed); }
    pub fn set_prefill_tps(&self, v: f64) { put(&self.prefill_tps, v) } // live: server.rs:2993
    pub fn set_ttft_ms(&self, v: f64) { put(&self.ttft_ms, v) } // live: server.rs:2930
    #[inline]
    pub fn observe_ttft_us(&self, us: u64) { self.ttft_hist.observe_us(us); }
    #[inline]
    pub fn observe_itl_us(&self, us: u64) { self.itl_hist.observe_us(us); }
    #[inline]
    pub fn observe_queue_us(&self, us: u64) { self.queue_wait_hist.observe_us(us); }
    #[inline]
    pub fn observe_tokenize_us(&self, us: u64) { self.tokenize_hist.observe_us(us); }
    #[inline]
    pub fn observe_grammar_us(&self, us: u64) { self.grammar_hist.observe_us(us); }
    pub fn set_gb_per_token(&self, v: f64) { put(&self.gb_per_token, v) }
    pub fn get_gb_per_token(&self) -> f64 { get(&self.gb_per_token) }
    pub fn set_tokenizer_exact(&self, yes: bool) {
        self.tokenizer_exact.store(yes as u64, Ordering::Relaxed);
    }
    /// One accepted request's accounting. Exact and estimated never share a counter, so the
    /// panel cannot quietly present an estimate as a count.
    pub fn add_prompt_tokens(&self, exact: u64, estimated: u64, visual: u64) {
        add(&self.prompt_tokens_exact, exact);
        add(&self.prompt_tokens_estimated, estimated);
        add(&self.visual_tokens_total, visual);
    }
    pub fn set_vision_ms_per_image(&self, v: f64) { put(&self.vision_ms_per_image, v) } // live: server.rs:4896
    pub fn set_ram_used_gib(&self, v: f64) { put(&self.ram_used_gib, v) }
    pub fn set_ram_total_gib(&self, v: f64) { put(&self.ram_total_gib, v) }
    pub fn set_ram_available_gib(&self, v: f64) { put(&self.ram_available_gib, v) }
    pub fn set_ram_eviction_safe_gib(&self, v: f64) { put(&self.ram_eviction_safe_gib, v) }
    pub fn set_swap_used_gib(&self, v: f64) { put(&self.swap_used_gib, v) }
    pub fn set_vram_used_mib(&self, v: u64) { self.vram_used_mib.store(v, Ordering::Relaxed) }
    pub fn set_vram_total_mib(&self, v: u64) { self.vram_total_mib.store(v, Ordering::Relaxed) }
    pub fn set_enforced_context(&self, v: u64) { self.enforced_context.store(v, Ordering::Relaxed) }
    pub fn set_device_window_positions(&self, v: u64) {
        self.device_window_positions.store(v, Ordering::Relaxed);
    }
    /// Live KV window capacity (`262,144` default when unseeded; up to `1,000,000` on 1M boot).
    pub fn effective_device_window(&self) -> u64 {
        let v = self.device_window_positions.load(Ordering::Relaxed);
        if v == 0 {
            aks_core::yarn::DEFAULT_CONTEXT_LEN
        } else {
            v.min(aks_core::yarn::MAX_CONTEXT_LEN)
        }
    }
    /// Live enforced context (`262,144` default when unseeded).
    pub fn effective_enforced_context(&self) -> u64 {
        let v = self.enforced_context.load(Ordering::Relaxed);
        if v == 0 {
            aks_core::yarn::DEFAULT_CONTEXT_LEN
        } else {
            v
        }
    }
    pub fn set_max_agents(&self, v: u64) { self.max_agents.store(v, Ordering::Relaxed) }
    pub fn set_kv_pages_total(&self, v: u64) { self.kv_pages_total.store(v, Ordering::Relaxed) }
    /// Publish batch scheduling stats from the engine.
    pub fn set_batch_stats(&self, dispatched: u64, multi_requests: u64, multi_tokens: u64, config_size: u64) {
        self.batch_dispatched.store(dispatched, Ordering::Relaxed);
        self.batch_multi_requests.store(multi_requests, Ordering::Relaxed);
        self.batch_multi_tokens.store(multi_tokens, Ordering::Relaxed);
        self.batch_config_size.store(config_size, Ordering::Relaxed);
    }

    pub fn set_tree_verify_latency_us(&self, v: f64) {
        put(&self.tree_verify_latency_us, v);
    }

    /// One request's typed telemetry record (R10). This is the only producer of
    /// the speculative counters: rounds come from the engine's complete-round
    /// count, so acceptance cannot be computed against an assumed block width.
    /// A void record moves the void gauge and nothing else — it is not a result.
    pub fn observe_request(&self, s: &GenerateStats) {
        if s.is_void() {
            add(&self.void_requests, 1);
            return;
        }
        self.note_reuse_reporting(s);
        add(&self.spec_requests, 1);
        add(&self.generated_tokens, s.generated as u64);
        add(&self.accepted, s.accepted);
        add(&self.drafted, s.offered);
        add(&self.rounds, s.rounds);
        add(&self.dflash2_tokens_accepted_total, s.accepted);
        add(&self.dflash2_tokens_drafted_total, s.offered);
        add(&self.dflash2_rounds_total, s.rounds);
        if s.spec_ran {
            add(&self.spec_ran_requests, 1);
        }
        if s.cancelled {
            add(&self.cancelled_requests, 1);
        }
        if s.width_requested > 0 {
            self.width_requested.fetch_max(s.width_requested as u64, Ordering::Relaxed);
        }
        if s.width_actual > 0 {
            self.width_actual.fetch_max(s.width_actual as u64, Ordering::Relaxed);
        }
        if let Some(vh) = s.verify_rows_hist {
            add(&self.hist_requests, 1);
            for (slot, count) in self.verify_rows_hist.iter().zip(vh.iter()) {
                add(slot, *count);
            }
        }
        if let Some(ah) = s.accepted_prefix_hist {
            for (slot, count) in self.accepted_prefix_hist.iter().zip(ah.iter()) {
                add(slot, *count);
            }
        }
        if s.instrumented {
            add(&self.instrumented_requests, 1);
        }
        if s.c_round_us.is_some() || s.c_sample_us.is_some() {
            add(&self.cost_requests, 1);
            if let Some(v) = s.c_draft_us { add_f64(&self.c_draft_us, v); }
            if let Some(v) = s.c_verify_us { add_f64(&self.c_verify_us, v); }
            if let Some(v) = s.c_verify_d2h_us { add_f64(&self.c_verify_d2h_us, v); }
            if let Some(v) = s.c_sample_us { add_f64(&self.c_sample_us, v); }
            if let Some(v) = s.c_other_us { add_f64(&self.c_other_us, v); }
            if let Some(v) = s.c_round_us { add_f64(&self.c_round_us, v); }
        }
        if let Some(v) = s.c_verify_us {
            let per_round = if s.rounds > 0 {
                v / s.rounds as f64
            } else {
                v
            };
            put(&self.tree_verify_latency_us, per_round);
        }
        if !s.spec_ran && s.path == RunPath::Plain && s.decode_ms > 0.0 && s.generated >= 16 {
            let tps = s.generated as f64 / (s.decode_ms / 1000.0);
            if tps.is_finite() && tps > 0.0 {
                put(&self.plain_decode_tps, tps);
            }
        } else if let Some(base) = s.plain_decode_tokens_per_s.filter(|v| v.is_finite() && *v > 0.0)
            && self.plain_decode_tps.load(Ordering::Relaxed) == 0
        {
            put(&self.plain_decode_tps, base);
        }
        if s.spec_ran && s.decode_ms > 0.0 && s.generated > 0 {
            let tps = s.generated as f64 / (s.decode_ms / 1000.0);
            if tps.is_finite() && tps > 0.0 {
                put(&self.spec_decode_tps, tps);
            }
        }
        if s.dram_bytes_per_pass > 0 {
            self.dram_bytes_per_pass
                .store(s.dram_bytes_per_pass, Ordering::Relaxed);
            self.set_gb_per_token(s.dram_bytes_per_pass as f64 / 1e9);
        }
        if s.dram_gb_s.is_finite() && s.dram_gb_s > 0.0 {
            put(&self.dram_gb_s, s.dram_gb_s);
        }
        if s.dram_pct_of_1792.is_finite() && s.dram_pct_of_1792 > 0.0 {
            put(&self.dram_pct_of_1792, s.dram_pct_of_1792);
        }
        if s.ple_host_hmm_gb_s.is_finite() && s.ple_host_hmm_gb_s > 0.0 {
            put(&self.ple_host_hmm_gb_s, s.ple_host_hmm_gb_s);
        }
    }

    /// Split one record's prompt accounting by the reuse authority the ENGINE declared
    /// for it, rather than by a guess made here. This is what makes a batched
    /// request's `reuse: 0` answer condition 5 instead of dodging it: the batched
    /// route's rows are billed where they actually happened (cold, in
    /// `batch_route_prompt_tokens`) and are never summed into a reuse rate they did
    /// not contribute to, while the routes that did consult the cache keep their real
    /// numerator. `AUDIT-P1-CACHE` gap 2 asked for either the field or the proof; this
    /// is the proof turned into arithmetic, plus the tripwires that make a stale proof
    /// impossible to keep silently.
    fn note_reuse_reporting(&self, s: &GenerateStats) {
        let prompt = s.prompt_tokens as u64;
        // The always-illegal direction only: rows lost. An over-billed record is what
        // a merged multi-pass request looks like here, and R-A02 says that is correct.
        if s.reuse_ledger_underbilled() {
            add(&self.reuse_ledger_violations, 1);
        }
        let authority = s.reuse_authority();
        if authority == REUSE_AUTHORITY_CACHE {
            add(&self.cache_reuse_tokens, s.reuse);
            add(&self.cache_fresh_tokens, s.fresh);
            add(&self.cache_route_requests, 1);
        } else if authority == REUSE_AUTHORITY_BATCH {
            // The signal is a cache NUMBER arriving with the batched arm's declared
            // authority. Billing shape is the ledger counters' job, not this one's:
            // a merged batch record would over-bill legitimately.
            if s.reuse != 0 {
                add(&self.batch_reuse_contract_violations, 1);
            }
            add(&self.batch_route_requests, 1);
            add(&self.batch_route_prompt_tokens, prompt);
            // Once per process, the same discipline as the fused arm's
            // `[fused] EAGER EDGE` line: the batched route's zero is a DECLARATION
            // about the route, and a leg must be able to read that from the boot log
            // instead of inferring it from the absence of a hit.
            static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            SAID.get_or_init(|| {
                // Symbols, not line numbers: this line is read by humans and by a
                // boot-log grep, and `native_engine.rs` moves under row G-NATIVE.
                // The numbered proof lives in `RunPath::consults_prefix_cache`.
                eprintln!(
                    "[batch-reuse] batched_route_never_consults_cache PASS reuse=0 is declared, \
                     not missing: `run_batch_jobs` voids the prefix cache on entry \
                     (`model.cache_valid = 0` / `model.cache_tokens.clear()` / \
                     `clear_prefix_checkpoint`) and prefills every prompt from position 0 \
                     (`let mut i0 = 0usize` guarded by `session_prefill_covered`), so \
                     `reuse_candidates` / `choose_reuse` / `record_cache_request` — called \
                     only from the single-request `run_native_job` — are never reached on \
                     this arm; authority={} — its prompt rows are counted in \
                     `batch_route_prompt_tokens`, never in the reuse rate, and a real cache \
                     number reaches this arm only through `GenerateStats::with_reuse`, which \
                     flips this tag itself",
                    REUSE_AUTHORITY_BATCH
                );
            });
        } else {
            // A route the engine declares but this surface does not know. Counted,
            // never folded into the rate, never printed as a zero.
            add(&self.reuse_unknown_authority_requests, 1);
        }
    }

    /// Share of prompt rows the cache-consulting routes did not have to prefill:
    /// `reuse / (reuse + fresh)` over those routes only. 0.0 with no cache-route
    /// request at all — which is why `cache_route_requests` is published beside it:
    /// a rate with an empty denominator must never read as "no reuse happened".
    pub fn reuse_rate(&self) -> f64 {
        let r = self.cache_reuse_tokens.load(Ordering::Relaxed);
        let f = self.cache_fresh_tokens.load(Ordering::Relaxed);
        let total = r.saturating_add(f);
        if total == 0 {
            0.0
        } else {
            r as f64 / total as f64
        }
    }
    /// Every accepted connection: counted as traffic and put on the in-flight gauge.
    pub fn note_http_request(&self) {
        add(&self.http_requests, 1);
        add(&self.inflight, 1);
    }
    /// An attempt on a /v1 completion route: the number the panel and the G5 arithmetic use,
    /// so that watching the terminal (a /stats poll) cannot inflate it. Attempts, including
    /// ones refused with 400/413; the token counters only move for validated requests.
    pub fn note_model_request(&self) {
        add(&self.requests, 1);
    }
    pub fn note_request_end(&self) {
        // Atomic saturating decrement: never underflows or loses concurrent updates.
        let _ = self
            .inflight
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |prev| {
                Some(prev.saturating_sub(1))
            });
    }

    /// NET tokens per COMPLETE speculative round — the G4 quantity and the tau
    /// the throughput model uses: each round publishes its accepted drafts plus
    /// one bonus token, so tau = 1 + accepted/rounds.
    /// With no completed round there is no speculative gain to report, so this
    /// returns the baseline 1.0 and `spec_rounds` says why.
    pub fn acceptance(&self) -> f64 {
        let r = self.rounds.load(Ordering::Relaxed);
        if r == 0 {
            return 1.0;
        }
        1.0 + self.accepted.load(Ordering::Relaxed) as f64 / r as f64
    }
    /// Mean verify width over complete rounds: offered/rounds. 0 with no rounds.
    pub fn mean_verify_rows(&self) -> f64 {
        let r = self.rounds.load(Ordering::Relaxed);
        if r == 0 {
            return 0.0;
        }
        self.drafted.load(Ordering::Relaxed) as f64 / r as f64
    }
    /// First-class DFlash 2 speculative decode tau (average accepted tokens per spec step).
    /// tau = 1 + accepted / rounds; with no completed rounds this returns baseline 1.0.
    pub fn dflash2_tau(&self) -> f64 {
        let r = self.dflash2_rounds_total.load(Ordering::Relaxed);
        if r == 0 {
            return 1.0;
        }
        1.0 + self.dflash2_tokens_accepted_total.load(Ordering::Relaxed) as f64 / r as f64
    }
    /// Effective draft acceptance rate (`accepted / offered`), or 0.0 when no drafts were offered.
    pub fn dflash2_accept_rate(&self) -> f64 {
        let d = self.dflash2_tokens_drafted_total.load(Ordering::Relaxed);
        if d == 0 {
            return 0.0;
        }
        self.dflash2_tokens_accepted_total.load(Ordering::Relaxed) as f64 / d as f64
    }
    /// Latest measured plain-decode rate (tok/s), or `None` until observed.
    pub fn plain_decode_tokens_per_s(&self) -> Option<f64> {
        let bits = self.plain_decode_tps.load(Ordering::Relaxed);
        if bits == 0 {
            return None;
        }
        let v = f64::from_bits(bits);
        (v.is_finite() && v > 0.0).then_some(v)
    }
    /// Latest measured speculative-decode rate (tok/s), or `None` until observed.
    pub fn spec_decode_tokens_per_s(&self) -> Option<f64> {
        let bits = self.spec_decode_tps.load(Ordering::Relaxed);
        if bits == 0 {
            return None;
        }
        let v = f64::from_bits(bits);
        (v.is_finite() && v > 0.0).then_some(v)
    }
    /// Measured speedup ratio (`spec_decode_tps / plain_decode_tps`), or `None` until both exist.
    pub fn spec_speedup(&self) -> Option<f64> {
        match (self.spec_decode_tokens_per_s(), self.plain_decode_tokens_per_s()) {
            (Some(spec), Some(plain)) if plain > 0.0 => Some(spec / plain),
            _ => None,
        }
    }
    // `kv_fill()` deleted with its producerless numerator `kv_pages_used` (see struct).

    /// Built as a map of shallow values rather than one `json!` object literal:
    /// the literal's macro expansion exceeds the crate's recursion limit once the
    /// R10 counters are in, and the limit lives in `main.rs`, not here.
    pub fn snapshot(&self) -> serde_json::Value {
        use std::sync::atomic::Ordering::Relaxed as R;
        let wr = self.width_requested.load(R);
        let wa = self.width_actual.load(R);
        let has_hist = self.hist_requests.load(R) > 0;
        let has_costs = self.cost_requests.load(R) > 0;
        // G8 has no live producer until a decode-path row calls `set_cpu_us_per_step`:
        // until then the gauge and its gate are served as null, never as a zero that
        // reads as a met gate (F5).
        let has_cpu = self.cpu_samples.load(R) > 0;
        let cc = checkpoint_compliance();
        let ple = ple_telemetry();
        let cache_snap = aks_engine::native_engine::cache_telemetry();
        let load_hist = |bins: &[AtomicU64; ROUND_HIST_BINS]| -> Option<Vec<u64>> {
            has_hist.then(|| bins.iter().map(|b| b.load(R)).collect())
        };
        let load_cost = |slot: &AtomicU64| -> Option<f64> {
            has_costs.then(|| get(slot))
        };
        serde_json::Value::Object(serde_json::Map::from_iter([
            ("model".into(), json!(self.model())),
            ("decode_tokens_per_s".into(), json!(get(&self.decode_tps))),
            ("prefill_tokens_per_s".into(), json!(get(&self.prefill_tps))),
            ("ttft_ms".into(), json!(get(&self.ttft_ms))),
            ("gb_per_token".into(), json!(get(&self.gb_per_token))),
            ("dram_gb_per_pass".into(), json!(self.dram_bytes_per_pass.load(R) as f64 / 1e9)),
            ("dram_gb_s".into(), json!(get(&self.dram_gb_s))),
            ("dram_pct_of_1792".into(), json!(get(&self.dram_pct_of_1792))),
            ("ple_host_hmm_gb_s".into(), json!(get(&self.ple_host_hmm_gb_s))),
            ("byte_basis_authority".into(), json!("aksie_metadata_census")),
            ("spec_acceptance".into(), json!(self.acceptance())),
            ("spec_acceptance_gate".into(), json!(ACCEPT_GATE)),
            ("accepted_tokens".into(), json!(self.accepted.load(R))),
            // One name for one number: these are the drafts OFFERED to verify.
            ("offered_tokens".into(), json!(self.drafted.load(R))),
            ("spec_rounds".into(), json!(self.rounds.load(R))),
            ("mean_verify_rows".into(), json!(self.mean_verify_rows())),
            ("dflash2_tau".into(), json!(self.dflash2_tau())),
            ("dflash2_tau_gate".into(), json!(DFLASH2_TAU_GATE)),
            ("dflash2_accept_rate".into(), json!(self.dflash2_accept_rate())),
            ("plain_decode_tokens_per_s".into(), json!(self.plain_decode_tokens_per_s())),
            ("spec_decode_tokens_per_s".into(), json!(self.spec_decode_tokens_per_s())),
            ("spec_speedup".into(), json!(self.spec_speedup())),
            ("dflash2_rounds_total".into(), json!(self.dflash2_rounds_total.load(R))),
            ("dflash2_tokens_accepted_total".into(), json!(self.dflash2_tokens_accepted_total.load(R))),
            ("dflash2_tokens_drafted_total".into(), json!(self.dflash2_tokens_drafted_total.load(R))),
            ("tree_verify_latency_us".into(), json!(get(&self.tree_verify_latency_us))),
            ("width_requested".into(), json!((wr > 0).then_some(wr))),
            ("width_actual".into(), json!((wa > 0).then_some(wa))),
            ("verify_rows_hist".into(), json!(load_hist(&self.verify_rows_hist))),
            ("accepted_prefix_hist".into(), json!(load_hist(&self.accepted_prefix_hist))),
            ("spec_requests".into(), json!(self.spec_requests.load(R))),
            ("spec_ran_requests".into(), json!(self.spec_ran_requests.load(R))),
            ("void_requests".into(), json!(self.void_requests.load(R))),
            ("cancelled_requests".into(), json!(self.cancelled_requests.load(R))),
            ("instrumented_requests".into(), json!(self.instrumented_requests.load(R))),
            ("c_draft_us".into(), json!(load_cost(&self.c_draft_us))),
            ("c_verify_us".into(), json!(load_cost(&self.c_verify_us))),
            ("c_verify_d2h_us".into(), json!(load_cost(&self.c_verify_d2h_us))),
            ("c_sample_us".into(), json!(load_cost(&self.c_sample_us))),
            ("c_other_us".into(), json!(load_cost(&self.c_other_us))),
            ("c_round_us".into(), json!(load_cost(&self.c_round_us))),
            ("engine_generated_tokens".into(), json!(self.generated_tokens.load(R))),
            ("kv_pages_total".into(), json!(self.kv_pages_total.load(R))),
            ("vram_used_mib".into(), json!(self.vram_used_mib.load(R))),
            ("vram_total_mib".into(), json!(self.vram_total_mib.load(R))),
            ("ram_used_gib".into(), json!(get(&self.ram_used_gib))),
            ("ram_total_gib".into(), json!(get(&self.ram_total_gib))),
            ("ram_available_gib".into(), json!(get(&self.ram_available_gib))),
            ("ram_eviction_safe_gib".into(), json!(get(&self.ram_eviction_safe_gib))),
            ("swap_used_gib".into(), json!(get(&self.swap_used_gib))),
            ("requests_total".into(), json!(self.requests.load(R))),
            ("http_requests_total".into(), json!(self.http_requests.load(R))),
            ("requests_in_flight".into(), json!(self.inflight.load(R))),
            ("engine_queue".into(), json!(self.engine_queue.load(R))),
            ("cpu_us_per_decode_step".into(), json!(has_cpu.then(|| get(&self.cpu_us_per_step)))),
            ("cpu_gate_us".into(), json!(CPU_GATE_US)),
            ("cpu_gate_met".into(), json!(has_cpu.then(|| get(&self.cpu_us_per_step) <= CPU_GATE_US))),
            ("vision_ms_per_image".into(), json!(get(&self.vision_ms_per_image))),
            ("images_encoded".into(), json!(self.images.load(R))),
            ("token_accounting".into(), json!(if self.tokenizer_exact.load(R) > 0 { "counted" } else { "ESTIMATED" })),
            ("prompt_tokens_exact".into(), json!(self.prompt_tokens_exact.load(R))),
            ("prompt_tokens_estimated".into(), json!(self.prompt_tokens_estimated.load(R))),
            ("visual_tokens_total".into(), json!(self.visual_tokens_total.load(R))),
            ("enforced_context_tokens".into(), json!(self.enforced_context.load(R))),
            ("device_window_positions".into(), json!(self.effective_device_window())),
            ("max_context_positions".into(), json!(aks_core::yarn::MAX_CONTEXT_LEN)),
            ("max_agents_resident".into(), json!(self.max_agents.load(R))),
            ("batch_dispatched".into(), json!(self.batch_dispatched.load(R))),
            ("batch_multi_requests".into(), json!(self.batch_multi_requests.load(R))),
            ("batch_multi_tokens".into(), json!(self.batch_multi_tokens.load(R))),
            ("batch_config_size".into(), json!(self.batch_config_size.load(R))),
            // --- prefix-reuse reporting, split by the authority the engine declared ---
            // Condition 5's producer on this surface. The two authority strings are
            // published unconditionally, so a leg can tell "the batched route never
            // reuses" from "this build does not report reuse at all" — the first is
            // true, the second would be a regression, and only an absent key can say
            // which one the reader is looking at.
            ("cache_reuse_tokens".into(), json!(self.cache_reuse_tokens.load(R))),
            ("cache_prefilled_tokens".into(), json!(self.cache_fresh_tokens.load(R))),
            ("cache_route_requests".into(), json!(self.cache_route_requests.load(R))),
            ("cache_route_reuse_authority".into(), json!(REUSE_AUTHORITY_CACHE)),
            ("prefix_reuse_rate".into(), json!(self.reuse_rate())),
            ("batch_route_requests".into(), json!(self.batch_route_requests.load(R))),
            ("batch_route_prompt_tokens".into(), json!(self.batch_route_prompt_tokens.load(R))),
            ("batch_route_reuse_authority".into(), json!(REUSE_AUTHORITY_BATCH)),
            ("reuse_ledger_violations".into(), json!(self.reuse_ledger_violations.load(R))),
            ("batch_reuse_contract_violations".into(), json!(self.batch_reuse_contract_violations.load(R))),
            ("reuse_unknown_authority_requests".into(), json!(self.reuse_unknown_authority_requests.load(R))),
            ("lru_hits".into(), json!(cache_snap.lru_hits)),
            ("lru_cross_session_hits".into(), json!(cache_snap.lru_cross_session_hits)),
            ("lru_stores".into(), json!(cache_snap.lru_stores)),
            ("lru_evictions".into(), json!(cache_snap.lru_evictions)),
            ("lru_slots_used".into(), json!(cache_snap.lru_slots_used)),
            ("lru_slots_capacity".into(), json!(cache_snap.lru_slots_capacity)),
            ("lru_host_bytes".into(), json!(cache_snap.lru_host_bytes)),
            ("lru_host_budget_bytes".into(), json!(cache_snap.lru_host_budget_bytes)),
            ("checkpoint_compliance".into(), json!(cc)),
            ("container_path".into(), json!(cc.as_ref().map(|c| c.container_path.as_str()))),
            ("container_bytes".into(), json!(cc.as_ref().map(|c| c.container_bytes))),
            ("hc_fp8".into(), json!(cc.as_ref().map(|c| c.hc_fp8))),
            ("head_fp8".into(), json!(cc.as_ref().map(|c| c.head_fp8))),
            ("trunk_nvfp4".into(), json!(cc.as_ref().map(|c| c.trunk_nvfp4))),
            ("drafter_path".into(), json!(cc.as_ref().map(|c| c.drafter_path.as_str()))),
            ("drafter_precision".into(), json!(cc.as_ref().map(|c| c.drafter_precision.as_str()))),
            ("drafter_bytes".into(), json!(cc.as_ref().map(|c| c.drafter_bytes))),
            ("ple".into(), json!(ple)),
            ("ple_residency".into(), json!(ple.as_ref().map(|p| p.ple_residency.as_str()))),
            ("ple_vram_bytes".into(), json!(ple.as_ref().map(|p| p.ple_vram_bytes))),
            ("ple_table_bytes".into(), json!(ple.as_ref().map(|p| p.ple_table_bytes))),
            ("ple_resident_bytes".into(), json!(ple.as_ref().and_then(|p| p.ple_resident_bytes))),
            ("ple_warm_shortfall_bytes".into(), json!(ple.as_ref().map(|p| p.ple_warm_shortfall_bytes))),
            ("ple_state".into(), json!(ple.as_ref().map(|p| p.ple_state.as_str()))),
            ("ple_warm_ms".into(), json!(ple.as_ref().and_then(|p| p.ple_warm_ms))),
            ("ple_hmm_shards".into(), json!(ple.as_ref().map(|p| p.ple_hmm_shards))),
            (
                "latency_histograms".into(),
                json!({
                    "bounds_us": &LATENCY_HIST_BOUNDS_US[..LATENCY_HIST_BINS - 1],
                    "ttft_us": self.ttft_hist.snapshot(),
                    "itl_us": self.itl_hist.snapshot(),
                    "queue_wait_us": self.queue_wait_hist.snapshot(),
                    "tokenize_us": self.tokenize_hist.snapshot(),
                    "grammar_us": self.grammar_hist.snapshot(),
                }),
            ),
        ]))
    }

    /// The terminal panel (ANSI, no crate). Rendered from the same snapshot the HTTP
    /// surface serves, so the two can never disagree.
    pub fn panel(&self) -> String {
        Self::render_panel(&self.snapshot())
    }

    pub fn render_panel(s: &serde_json::Value) -> String {
        // F5: a numeric panel key that is missing or null means a gauge reached the
        // panel with no producer. Trap loudly; never render a zero as a measurement.
        let f = |k: &str| -> f64 {
            s[k].as_f64().unwrap_or_else(|| panic!(
                "stats panel: {k} is not a number — no producer reached the surface (F5)"
            ))
        };
        let u = |k: &str| -> u64 {
            s[k].as_u64().unwrap_or_else(|| panic!(
                "stats panel: {k} is not an integer — no producer reached the surface (F5)"
            ))
        };
        let mark = |ok: bool| if ok { "\x1b[32mOK\x1b[0m" } else { "\x1b[31mMISS\x1b[0m" };
        // G8 is served null until `set_cpu_us_per_step` has a live producer: the panel
        // prints n/a and the gate marker prints n/a — a never-measured loop cannot read
        // as a met gate (the deleted clause was `|| cpu == 0.0`).
        let cpu_label = match s["cpu_us_per_decode_step"].as_f64() {
            Some(v) => format!("{v:.0}"),
            None => "n/a".to_string(),
        };
        let cpu_mark = match s["cpu_gate_met"].as_bool() {
            Some(ok) => mark(ok),
            None => "\x1b[33mn/a\x1b[0m",
        };
        let acc = f("spec_acceptance");
        let vram_pct = if u("vram_total_mib") > 0 {
            100.0 * u("vram_used_mib") as f64 / u("vram_total_mib") as f64
        } else {
            0.0
        };
        let ctx = u("enforced_context_tokens");
        let win = u("device_window_positions");
        // No complete round means there is no tau to show: print n/a rather than
        // the 1.0 baseline, which would read as a measured acceptance.
        let tau_label = if u("spec_rounds") == 0 { "n/a".to_string() } else { format!("{acc:.2}") };
        format!(
            concat!(
                "\x1b[1mAKS Inference Engine\x1b[0m  {}  \x1b[2mctx enforced {} (win {}) · text {}\x1b[0m\n",
                "  decode {:>8.0} tok/s   prefill {:>8.0} tok/s   TTFT {:>6.1} ms   tau {}/1.3 spec {}\n",
                "  GB/tok floor {:>5.3}   host loop {:>7} us/step  {}\n",
                "  VRAM {:>6}/{:<6} MiB ({:>4.1}%)   RAM {:>4.1}/{:<4.1} GiB   agents max {}\n",
                "  KV pages total {:<6}   spec rounds {:>7}\n",
                "  vision {:>6.1} ms/img   images {:>4}\n",
                "  requests {:>5} total  {:>3} in flight  {:>3} queued  {:>3} void\n",
                "  batch {:>5} dispatched  {:>5} multi-req  {:>7} multi-tok  size {:>2}\n",
                "  prompt tokens {:>10} exact {:>10} est {:>10} visual\n",
                "  prefix reuse {:>10} tok  cold {:>10} tok  rate {:>5.1}%  over {:>6} cache reqs\n",
                "  batch route  {:>6} reqs  {:>10} tok cold  reuse authority {}\n"
            ),
            s["model"].as_str().unwrap_or("?"),
            if ctx > 0 { ctx.to_string() } else { "unset".into() },
            win,
            s["token_accounting"].as_str().unwrap_or("ESTIMATED"),
            f("decode_tokens_per_s"),
            f("prefill_tokens_per_s"),
            f("ttft_ms"),
            tau_label,
            mark(acc >= ACCEPT_GATE),
            f("gb_per_token"),
            cpu_label,
            cpu_mark,
            u("vram_used_mib"),
            u("vram_total_mib"),
            vram_pct,
            f("ram_used_gib"),
            f("ram_total_gib"),
            u("max_agents_resident"),
            u("kv_pages_total"),
            u("spec_rounds"),
            f("vision_ms_per_image"),
            u("images_encoded"),
            u("requests_total"),
            u("requests_in_flight"),
            u("engine_queue"),
            u("void_requests"),
            u("batch_dispatched"),
            u("batch_multi_requests"),
            u("batch_multi_tokens"),
            u("batch_config_size"),
            u("prompt_tokens_exact"),
            u("prompt_tokens_estimated"),
            u("visual_tokens_total"),
            u("cache_reuse_tokens"),
            u("cache_prefilled_tokens"),
            100.0 * f("prefix_reuse_rate"),
            u("cache_route_requests"),
            u("batch_route_requests"),
            u("batch_route_prompt_tokens"),
            s["batch_route_reuse_authority"].as_str().unwrap_or("ABSENT"),
        )
    }
}

const _: () = assert!(std::mem::align_of::<Stats>() >= 64);
const _: () = assert!(
    std::mem::offset_of!(Stats, inflight) - std::mem::offset_of!(Stats, http_requests) >= 64
);
const _: () = assert!(
    std::mem::offset_of!(Stats, requests) - std::mem::offset_of!(Stats, inflight) >= 64
);
const _: () = assert!(
    std::mem::offset_of!(Stats, decode_tps) - std::mem::offset_of!(Stats, requests) >= 64
);
const _: () = assert!(LATENCY_HIST_BINS == 16 && LATENCY_HIST_BOUNDS_US[LATENCY_HIST_BINS - 1] == u64::MAX);
