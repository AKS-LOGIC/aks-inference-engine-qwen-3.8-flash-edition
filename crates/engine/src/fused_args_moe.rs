//! Host-only argument fill for the **MoE half** of the `fused_decode` blob.
//!
//! Slice 48 (PLAN.md §2 row 48, host fill split): a pure module. No CUDA, no
//! `unsafe`, no stream, no engine handle — [`fill_fused_args_moe`] takes the
//! blob and a plain `u64` operand struct, so it is unit-testable with
//! `cargo test` and with `rustc --test` on this file alone.
//!
//! ## The windows this file owns
//!
//! Contract: `record/fuse/CONTRACT.md`; kernel ABI:
//! `rustgpu/src/kernels/fused.rs`. One launch replays a whole decode token;
//! stage `SID` reads slots `[SID*ARG_STRIDE, SID*ARG_STRIDE+ARG_STRIDE)` with
//! `ARG_STRIDE = 64`, and the blob is `D_MAX(96) * 64 = 6144` u64 = 48 KB.
//!
//! | stage | id | window | slot layout source |
//! |---|---|---|---|
//! | `S_MOE_ROUTER`   | 16 | 1024..1088 | `fused_st_moe_router.rs:47-94` ARG PLAN, `run` at `:542-564` |
//! | `S_MOE_GU`       | 17 | 1088..1152 | `fused_st_moe_gu.rs:12-31` ARG PLAN, `run` at `:113-136` |
//! | `S_MOE_DOWN`     | 18 | 1152..1216 | `fused_st_moe_down.rs:12-27` ARG PLAN, `run` at `:122-141` |
//! | `S_MOE_SHDOWN`   | 26 | 1664..1728 | **DERIVED, since CONFIRMED** — `fused_st_moe_shdown.rs` (slice 9) landed and its ARG PLAN at `:102-112` names this module's table as its source; the order is `gemv_nv_row4`'s `[w, sc, x, out, m, k]` (`native_engine.rs` `gemv_nv_row4`, the `tstage 30` call) as `fused_st_out_proj.rs` uses it. It runs as the +17 interval's barrier-free tail (`fused.rs:607`), so it bills no boundary |
//! | `S_COMBINE_MEGA` | 32 | 2048..2112 | `fused_st_combine_mega.rs:33-40` ARG PLAN, `run` at `:117-125` |
//! | `S_MOE_GATEUP`   | 35 | 2240..2304 | `fused_st_moe_gateup.rs:38-45` ARG PLAN, `run` at `:273-289` |
//! | `S_QUANT_SHARED` | 36 | 2304..2368 | **DERIVED, since CONFIRMED** — `fused_st_quant_shared.rs` (slice 10) landed; its ARG PLAN `:60-68` is the five-word producer contract `2304 A_X | 2305 A_A4 | 2306 A_ASC | 2307 A_MBLOCKS | 2308 A_K`, i.e. the eager `f_quant_shared` launch `quantize_a4_shared(d_cur, d_a4, d_asc, 10, 2560)` (`rustgpu/src/main.rs:656-691`, launched at `native_engine.rs` `tstage 28`). It runs barrier-free inside the router's +17 interval (`fused.rs:587-590`), so it bills no boundary |
//!
//! Stage 36 is the new base id of the contract (`S_QUANT_SHARED = 36`,
//! `S_MAX = 37` for the base program) and its window `[2304, 2368)` is the
//! first one that lies **beyond the old 2304-word blob**: the pre-contract
//! `S_MAX(36) * 64` blob could not address it at all. The compile-time
//! assertions below are the proof that the frozen 6144-word blob covers it.
//!
//! ## Slot classes (`WRITTEN`'s fourth field)
//!
//! * `Live` — the ported body dereferences it (`cx.a64`/`cx.ap` in the table
//!   above). Every `Live` slot in these seven windows is written here.
//! * `Inert` — written for documentation only; the body stopped reading it:
//!   router 1028 `A_KSTAGE` / 1029 `A_BPL` (the lead's running `k_base` replaced
//!   them, `fused_st_moe_router.rs:533-541`) and 1030 `A_GATE_W` (gate_w moved to
//!   `cx.wt[l*84 + MG_W_ROUTER]` in S_MOE_GATEUP), plus down 1152/1153/1158
//!   (`fused_st_moe_down.rs:26-38`: the tier-2 trio now resolves per layer from
//!   `cx.wt`, so the port reads no slot for it).
//! * `Pending` — ABOLISHED by this row (WAVE13, F5). The class existed while
//!   windows 26 and 36 were derived but unlanded. Both ports have since landed
//!   (`rustgpu/src/kernels/fused_st_moe_shdown.rs`,
//!   `rustgpu/src/kernels/fused_st_quant_shared.rs`) and all eleven rows are now
//!   `Live` or `Inert` against their read lists, so the enum has two kinds: a
//!   word whose producer has not landed is a GAP named in a report and caught by
//!   [`unwritten_device_reads`], not a kind parked in
//!   `record/fuse/ARGS-SLOT-MAP.md` (slice 80).
//!
//! ## What this file does NOT do
//!
//! It allocates nothing and reads nothing off the model: every value is either
//! a baked scalar or a `u64` somebody else owns, handed in through
//! [`MoeFusedOperands`]. It also does not touch a single slot outside its seven
//! windows: stages 1..4 (HC/combine eager) are `fused_args_ffn`/`fused_args_hc`,
//! 5..15 `fused_args_attn`, 19..25/27..31/33/34 `fused_args_head`, 37..95 the
//! drafter waves. The test `no_cross_sid_writes` proves it.
//!
//! ## Per-layer weights: slots vs `cx.wt`
//!
//! The MoE ports take two different routes for layer-varying weights and the
//! difference is the whole reason three down slots are `Inert`:
//!
//! * **table route** (S_MOE_GU): slot 1088/1089/1090 hold *device* `u64[144]`
//!   banks and the body indexes them itself with `l*3` (`moe_gu.rs:114-121`), so
//!   one host write serves all 48 layers ([`moe_tier_slot`] documents the index).
//! * **wt route** (S_MOE_GATEUP, S_MOE_DOWN, and S_MOE_SHDOWN when it lands):
//!   the body indexes `cx.wt[l*MG_W_STRIDE(84) + MG_W_*]`
//!   (`moe_gateup.rs:50-56`, `moe_down.rs:32-35`), a table `build_mega` already
//!   fills per layer — no blob slot moves either.
//! * **layer-blind slot route** (the leftovers): a body that reads a weight
//!   straight out of its slot and ignores `l` can only ever be one-layer
//!   correct, which is exactly the `moe_down.md` "single-layer launch only"
//!   finding. [`MoeLayerWeights`] carries those values and
//!   [`moe_layer_weights_from_wt`] derives any layer's set from a host copy of
//!   the wt table, so the lead can see — and test — that the layer-0 entry the
//!   slot holds is literally `wt[l*84 + field]` for `l = 0`.
//!
//! ## Divergences this slice reports (it does not fix them)
//!
//! Items 1 and 3 have since closed and are marked CLOSED with the live count and
//! the file:line it comes from; the counterfactual they quoted stays as history
//! but its numeral is not printed (`NBOUND.md` §1). Items 2, 5 and 6 are as first
//! reported; item 4 keeps the table's census and records what has changed in it.
//!
//! 1. **CLOSED — stage 36 no longer duplicates a wired body, and it bills 0
//!    boundaries.** PLAN.md §0 listed `f_quant_shared` as unported while
//!    `fused_st_moe_router.rs` carried it inline as the router's `[A2]` (and
//!    `fused_st_moe_gu.rs:37-43` said so), and the worry was that slice 10 would
//!    quantize `d_cur` twice per layer and pay one more boundary per layer on top
//!    of the frozen `BPL_DECODE = 20` — never 18, see item 3. Neither
//!    happened: the
//!    `[A2]` arm is deleted (`fused_st_moe_router.rs:14-24`), id 36 is the one
//!    port (`fused.rs:194-197` — the quant runs exactly once per token), and it
//!    runs barrier-free inside the router's +17 interval (`fused.rs:587-590`, the
//!    single close `b!()` at `fused.rs:608`), so it adds nothing to `k` and the
//!    executed base total stands at 973 — the 877 lead-side `b!()` walk PLUS the
//!    router's 96 live internal bills (item 3). That single writer is what settles
//!    ownership of `d_a4`/`d_asc`; this module still fills both spellings
//!    consistently (`quant_buffers_agree`).
//! 2. **`A_KSK = 20` is not a MoE slot.** The only `A_KSK` in the tree is
//!    `fused_st_qsa_kv.rs:126` (slot 713, stage 11) and `fused_st_hc_down.rs`'s
//!    `A_KS` (slot 136, stage 2). The MoE profile is `A_SPK = 8` (slot 1102) +
//!    `A_SPLIT_K = 4` (slot 1166); the `20` that does appear in MoE geometry is
//!    GU's baked virtual grid z (`moe_gu.rs:86`), not a slot.
//! 3. **CLOSED (task #74 re-measured) — `n_bound` is the EXECUTED base total,
//!    973, and the two +17 tails bill 0.** Slot 1027 `A_NBOUND` here
//!    (`router::A_NBOUND`, filled from `FUSED_A_NBOUND_LAUNCH`, which is derived
//!    from `crate::fused_profile::N_BOUND` in the "Program geometry" block
//!    below) is the same integer `fused_decode`'s `n_bound` argument carries:
//!    `fused.rs` `BPL_DECODE = 20` with the closed form
//!    `1 + 20*48 + 5 + 7 = 973`, host mirror `fused_args.rs`. This file's
//!    `FUSED_N_BOUND` = `1 + 18*48 + 5 + 7 = 877` is the LEAD-SIDE SUBTOTAL —
//!    the `b!()` walk alone, `fused.rs` `LEAD_B_TOTAL` — and is deliberately not
//!    what the slot carries.
//!    What this item used to assert is FALSE and is corrected here: "M1 — order
//!    proved legal by sat2/B01, landed by A05 — retired the router's 96 internal
//!    bills: the [A1]->[B]->[C] handovers run on private barrier id 3 inside the
//!    +17 interval, so the layer block fell 20 -> 18 and the token total
//!    973 -> 877". M1's KERNEL half never landed: `fused.rs` still declares
//!    `ROUTER_INTERNAL = 2` and still executes `k += ROUTER_INTERNAL` after the
//!    router call, `fused_st_moe_router.rs:850`/`:865` still bill through
//!    `boundary()` -> `stage_sync`, `bar.sync 3` appears NOWHERE in the
//!    installed PTX, and `fused_decode` emits 76 `bar.sync 2` (2 x 36 from the
//!    `b!()` macro + 2 x 2 attributed to `fused_st_moe_router.rs:401`) where a
//!    877-arity program would emit 72. Only this file's host mirrors were
//!    re-priced, which is exactly the stale-arity split the co-commit law in
//!    sat3/C09.md §Risks forbids; the K04 guards below now tie the two halves
//!    together with `FUSED_N_BOUND + ROUTER_INTERNAL_TOTAL ==
//!    FUSED_A_NBOUND_LAUNCH` instead of trusting a commit message.
//!    What this item reported as pending was the pre-compose counterfactual in
//!    which each wired tail got an interval of its own — a per-layer count above
//!    the block and a token total above the frozen value. That variant was never
//!    wired and is SUPERSEDED (`NBOUND.md` §1 bars printing it). Both files
//!    landed as barrier-free tails of the router's +17 interval — quant_shared,
//!    shdown, ONE close `b!()`, the group still priced "THREE stage bodies ...
//!    the two wired tails add nothing to `k`" — and THAT half stands: the tails
//!    bill 0, the router's own two internals do not. The arithmetic is
//!    const-gated; what V1 (self-test boundary count) still owes is the counter
//!    READ-BACK, which NBOUND.md records as derived-only so far.
//! 4. **No slot a kernel reads is left unwritten** in windows 16/17/18/26/32/35/36
//!    — cross-checked slot by slot against the `cx.a64`/`cx.ap` reads of each
//!    port (the `Live` rows of [`WRITTEN`], 69 of them). The reverse does happen:
//!    8 `Inert` slots are written and unread (router 1028/1029/1030, down
//!    1152/1153/1158, shdown 1664/1665). The 11 rows that windows 26 and 36
//!    carried as `Pending` are re-classified here against the landed bodies —
//!    shdown reads A_X/A_OUT/A_M/A_K at `fused_st_moe_shdown.rs:670-673` (and
//!    again in its pre-run at `:740-743`), its A_W/A_SC stay inert behind the
//!    `cx.wt` route, and quant_shared reads all five words at
//!    `fused_st_quant_shared.rs:591-595` (consts `:213-217`) — which closes the
//!    note that had deferred the change to the lead: this file is this row's.
//!    It is not a boundary change either way: both stages run barrier-free inside
//!    the router's +17 interval (`fused.rs:1644` shdown, `fused.rs:1651`
//!    quant_shared; prefill twins at `fused.rs:1812`/`:1813`), so the lead-side
//!    `FUSED_BPL` walk (18 calls per layer, 877 subtotal) — and with it the
//!    executed 973 — are unaffected. `BPL_DECODE` itself is 20 and is not this
//!    file's number.
//! 5. **CLOSED by this row — `d_sh_out` has a producer on both bands, and every
//!    host route to it refuses a null.** The item was true only while slice 9 was
//!    unwired; the chain, end to end:
//!    * device, decode: the +17 interval calls `fused_st_moe_shdown::run`
//!      (`fused.rs:1644`); the body takes its sink from word 1667
//!      (`fused_st_moe_shdown.rs:671` `let out = cx.ap::<f32>(A_OUT);`, same read
//!      pair in the pre-run at `:741`) and publishes the shared-expert down result
//!      with `*out.add(row) = …` at `:566`; `fused_st_moe_down.rs:722`/`:781` then
//!      read word 1159 as `sh_out` for the finalize add. Both bodies sit behind a
//!      null trap that names `out` (`fused_st_moe_shdown.rs:692`, `:762`), so an
//!      unfilled 1667 refuses the stage instead of folding zeros.
//!    * device, prefill: the twin `run_pre` (`fused.rs:1812`) reads `S_OUT` at
//!      `fused_st_moe_shdown.rs:974` and refuses a null base at `:986-989`.
//!    * host, decode: ONE operand word feeds both spellings —
//!      `set(blob, moe_shdown::SID, moe_shdown::A_OUT, ops.sh_out)` and
//!      `set(blob, moe_down::SID, moe_down::A_SH_OUT, ops.sh_out)` in
//!      `fill_fused_args_moe`, tied by the `d_sh_out` assert of
//!      `zero_blob_fill_is_deterministic` — and `MoeFusedOperands::validate`'s
//!      `need("sh_out (d_sh_out)", …)` row refuses it by name, as does
//!      `fused_args_ffn.rs:1680` on its own snapshot. The address itself is
//!      `model.d_sh_out` (allocated `native_engine.rs:4264`, installed into the
//!      FFN operand snapshot at `:14276`, mirrored as `dt[39]` at `:15592`).
//!    * host, prefill: word 63.1 comes from `pre_inputs_ffn`'s `sh_out_rows`
//!      (`native_engine.rs:18126`, the `Batch.shared` row tile), so the prefill
//!      twin has a producer bank too.
//!
//!    What the "documented gap" actually was is this file's own table: window 26's
//!    words still claimed `Pending`, i.e. a body that did not exist. Settled as
//!    `Live`/`Inert` above, with no zero-fill and no `unwrap_or` anywhere on the
//!    route.
//! 6. The three existing builders (`fused_args_attn/ffn/head`) still assert the
//!    old 2304-word blob; this module is sized for the contract's 6144, so
//!    slice 4 must widen them before `fill_fused_args_moe` can share an array
//!    with them. `lib.rs` also needs `mod fused_args_moe;` (slice 8).

// ---------------------------------------------------------------------------
// Blob geometry — mirrored from rustgpu/src/kernels/fused.rs + CONTRACT.md.
// The engine crate does not depend on the kernel crate, so these copies are
// asserted, never inferred. (Post-contract values: `fused.rs` still says
// `S_MAX = 36` and has no `S_QUANT_SHARED`; slice 2 lands both.)
// ---------------------------------------------------------------------------

/// u64 arg slots owned by one stage (`fused.rs` `ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// Base-program stage count (`S_MAX = 37` after `S_QUANT_SHARED = 36`).
pub(crate) const S_MAX_BASE: usize = 37;
/// First drafter id (`D_BASE = 64`).
pub(crate) const D_BASE: usize = 64;
/// Highest id + 1 (`D_MAX = 96`): the blob is `D_MAX` windows wide.
pub(crate) const D_MAX: usize = 96;
/// Blob length in u64 words: `D_MAX * ARG_STRIDE` = 6144 = 48 KB, allocated
/// once and never resized.
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;
/// The pre-contract blob (`S_MAX(36) * 64` = 2304 words), kept so the delta is
/// explicit: stage 36's window starts exactly where it ended.
pub(crate) const BLOB_U64_OLD: usize = 36 * ARG_STRIDE;
/// Resident CTA count (`FUSED_CTAS`); the barrier deadlocks if it differs.
pub(crate) const FUSED_CTAS: usize = crate::fused_profile::CTAS as usize;

// Stage ids (fused.rs + the contract's new base id).
pub(crate) const S_MOE_ROUTER: usize = 16;
pub(crate) const S_MOE_GU: usize = 17;
pub(crate) const S_MOE_DOWN: usize = 18;
pub(crate) const S_MOE_SHDOWN: usize = 26;
pub(crate) const S_COMBINE_MEGA: usize = 32;
pub(crate) const S_MOE_GATEUP: usize = 35;
/// New base id (`f_quant_shared`, `quantize_a4_shared`).
pub(crate) const S_QUANT_SHARED: usize = 36;

/// Every window this module owns, ascending. Also the module's write set: the
/// fill clears and repopulates exactly these, and nothing else.
pub(crate) const MOE_OWNED_SIDS: &[usize] = &[
    S_MOE_ROUTER,
    S_MOE_GU,
    S_MOE_DOWN,
    S_MOE_SHDOWN,
    S_COMBINE_MEGA,
    S_MOE_GATEUP,
    S_QUANT_SHARED,
];

/// `LAYERS` in `native_engine.rs` (private there, mirrored here).
pub(crate) const MOE_LAYERS: usize = 48;
/// `HIDDEN` in `native_engine.rs` (`pub(crate)` there): the model width 2560.
pub(crate) const MOE_HIDDEN: u64 = 2560;
/// Shared-expert intermediate width: GU's `n`, DOWN's `k`, SHDOWN's `k`,
/// GATEUP's `sh_m` (the wired host literal `640i32`).
pub(crate) const MOE_SH_N: u64 = 640;
/// `A_NE` — routed experts (`n_experts`; both wired launches pass 512).
pub(crate) const MOE_EXPERTS: u64 = 512;
/// `A_NSEL` = `10 * t` at decode `t = 1`, and `[A2]`/stage 36's `m_blocks`.
pub(crate) const MOE_NSEL_DECODE: u64 = 10;
/// The Phase 3 `moe_splits` profile `(ks_gu, ks_down)` = `(8, 10)`
/// (`native_engine.rs` `moe_splits_from_values`, matching `fused_args_ffn.rs` `MOE_KS_DOWN = 10`
/// and `fused_st_moe_down.rs` `SPK = 10`).
pub(crate) const MOE_KS_GU: u64 = 8;
pub(crate) const MOE_KS_DOWN: u64 = 10;
/// GU's static virtual-grid extents: original `(10, ks, 20)` — `x` is the
/// selection, `y` is the runtime `A_SPK`, `z` is the baked 20 = 10 column tiles
/// x 2 projections (gate, up). NOTE this `20` is *geometry*, not a slot: the
/// `A_KSK = 20` slot named in the brief belongs to `fused_st_qsa_kv.rs:126`
/// (slot 713, stage 11) and `fused_st_hc_down.rs` `A_KS` (slot 136, stage 2) —
/// neither is a MoE stage, and no MoE body reads a 20-wide split.
pub(crate) const MOE_GU_X: u64 = 10;
pub(crate) const MOE_GU_Z: u64 = 20;
/// DOWN's static virtual-grid extents: Phase 3 `(160, ks, 10)` (`16`-col tiles).
pub(crate) const MOE_DOWN_X: u64 = 160;
pub(crate) const MOE_DOWN_Z: u64 = 10;
/// Column-tile width in elements: GU has `n`/64 = 10 tiles, DOWN 160 (`2560/16`),
/// and the quant 40 (`ki = k`/64).
pub(crate) const MOE_COL_TILE_W: u64 = 64;
/// `d_moe_nctr` arrival-counter buckets are one u64 on a 128-byte line.
pub(crate) const MOE_NCTR_LINE: u64 = 16;
/// GU buckets = 10 selections x 10 column tiles = 100.
pub(crate) const MOE_GU_BUCKETS: u64 = MOE_NSEL_DECODE * (MOE_SH_N / MOE_COL_TILE_W);
/// DOWN buckets = 160 (`fused_st_moe_down.rs:572-573`, keys `100..259`, words `1600..4144`);
/// one per 16-col output tile.
pub(crate) const MOE_DOWN_BUCKETS: u64 = MOE_DOWN_X;
/// Minimum live `d_moe_nctr` footprint in u64 words (the wired allocation is
/// `max(LM_NCTR, 640*16)` = 286720, far larger).
pub(crate) const MOE_NCTR_WORDS_MIN: u64 = 4145;

// ---------------------------------------------------------------------------
// Per-layer weight indexing: `cx.wt[l*84 + MG_W_*]`.
// Mirrors rustgpu/src/main.rs:7910 and :8001-8070 (private there).
// ---------------------------------------------------------------------------

/// `MG_W_STRIDE` — u64 weight-table entries per layer row.
pub(crate) const MG_W_STRIDE: usize = 84;
/// Minimum `d_wt` length that covers all 48 MoE-capable layer rows.
pub(crate) const MOE_WT_WORDS_MIN: usize = MOE_LAYERS * MG_W_STRIDE; // 4032
/// Tier banks (`cm.tier_*`) are `48 layers x 3 tiers` (gate, up, down); GU's
/// device table is exactly this long (`TIER_TABLE_U64` in fused_args_ffn).
pub(crate) const MOE_TIERS: usize = 3;
pub(crate) const TIER_TABLE_U64: usize = MOE_LAYERS * MOE_TIERS; // 144

/// The `wt` index of one layer's field. Const so the arithmetic is checkable
/// without a device: layer `l`'s down codes are `wt[moe_wt_slot(l, MG_W_T2C)]`.
pub(crate) const fn moe_wt_slot(l: usize, field: usize) -> usize {
    assert!(field < MG_W_STRIDE, "wt field past the layer row");
    l * MG_W_STRIDE + field
}

// ---------------------------------------------------------------------------
// Split-K (8,4) arithmetic. These are the formulas the ports bake; a different
// profile changes both the grid and the fold order, so it is not bit-identical.
// ---------------------------------------------------------------------------

/// GU virtual CTAs: `10 x ks_gu x 20` = 1600 at ks = 8.
pub(crate) const fn moe_gu_ctas(ks: u64) -> u64 {
    MOE_GU_X * ks * MOE_GU_Z
}
/// DOWN virtual CTAs: `40 x ks_down x 10` = 1600 at ks = 4.
pub(crate) const fn moe_down_ctas(ks: u64) -> u64 {
    MOE_DOWN_X * ks * MOE_DOWN_Z
}
/// DOWN bucket word for a column tile: `((100 + tile)*16)`, live range
/// 1600..1744 — DISJOINT from GU's, same never-reset buffer (`moe_down.rs:75-77`).
pub(crate) const fn moe_down_nctr_word(tile: u64) -> u64 {
    (MOE_GU_BUCKETS + tile) * MOE_NCTR_LINE
}

/// `[A2]`/stage 36 tile count: the wired grid is `(40,1,1) x (4,1,1)` with 16
/// f32 per lane, so `40 * 4 * 16 == 2560 == HIDDEN` exactly.
pub(crate) const QUANT_CTAS: u64 = 40;
pub(crate) const QUANT_LANES: u64 = 4;
pub(crate) const QUANT_LANE_ELEMS: u64 = 16;

// ---------------------------------------------------------------------------
// Program geometry the router's barrier slots need. Frozen by CONTRACT.md.
// ---------------------------------------------------------------------------

/// Boundaries per layer that the LEAD'S `b!()` walk executes — the mirror of
/// the kernel's `LEAD_B_PER_LAYER` (3 attn hc + 5 branch + 2 post-attn + 3 ffn
/// hc + gateup + router close + 3 MoE = 18), NOT of `BPL_DECODE`, which is 20.
/// Task #74 re-measured the M1 story this line used to carry ("the router's two
/// internal barriers became private `bar.sync 3, 256` handovers, so the block
/// fell 20 -> 18"): it never landed. `fused.rs` still declares
/// `pub const ROUTER_INTERNAL: u32 = 2` and still runs `k += ROUTER_INTERNAL`
/// after every `fused_st_moe_router::run`; `fused_st_moe_router.rs:850`/`:865`
/// still call `boundary()`, whose body is `super::stage_sync(...)` — a real
/// `done[0]` grid barrier — and `bar.sync 3` is emitted NOWHERE in the
/// installed PTX. So this is this file's lead-side SUBTOTAL, 18 at this
/// generation; the layer the program executes is
/// `FUSED_BPL + ROUTER_INTERNAL = 20` wide and the token is 973, pinned below by
/// the `877 + 96 == 973` bridge.
/// S09 audit: the `18` was TYPED, which made the subtotal a copy of the no-rung
/// generation rather than the mirror of `LEAD_B_PER_LAYER` this comment claims.
/// It now reads the host ladder's own region sum, so it stays 18 while no rung
/// has landed, becomes 17 the day the M2+M3 fold lands with its `b!()`
/// deletions, and is left alone by M1 — which removes the ROUTER's bills, not
/// the lead's.
pub(crate) const FUSED_BPL: u64 = crate::fused_profile::LEAD_B_PER_LAYER as u64;
pub(crate) const FUSED_BPL_QSA: u64 = crate::fused_profile::LEAD_B_QSA_LAYER as u64;
pub(crate) const FUSED_BPL_GDN: u64 = crate::fused_profile::LEAD_B_GDN_LAYER as u64;
/// Layer 1's PLE block and the head tail — DERIVED from the single host
/// authority, mirrors of device `fused.rs` `PLE_STAGES`/`TAIL_STAGES`.
pub(crate) const FUSED_PLE_STAGES: u64 = crate::fused_profile::PLE_STAGES as u64;
pub(crate) const FUSED_TAIL_STAGES: u64 = crate::fused_profile::TAIL_STAGES as u64;
pub(crate) const FUSED_N_BOUND: u64 = {
    let n_qsa = crate::fused_profile::n_qsa_layers(MOE_LAYERS as u32) as u64;
    let n_gdn = crate::fused_profile::n_gdn_layers(MOE_LAYERS as u32) as u64;
    crate::fused_profile::EMBED_STAGES as u64
        + n_qsa * FUSED_BPL_QSA
        + n_gdn * FUSED_BPL_GDN
        + FUSED_PLE_STAGES
        + FUSED_TAIL_STAGES
};
/// What slot 1027 `A_NBOUND` and `fused_decode`'s `n_bound` argument ACTUALLY
/// carry: the boundary count the base program EXECUTES, taken from the one host
/// authority — `crate::fused_profile::N_BOUND`, itself const-asserted equal to
/// `n_bound_decode(LAYERS)`. No number is typed here.
pub(crate) const FUSED_A_NBOUND_LAUNCH: u64 = crate::fused_profile::N_BOUND as u64;
/// COMPARATOR STATUS (task #74): stays strict when `ROUTER_INTERNAL > 0`, or
/// equal when `MERGE_M1_LANDED` eliminates the router's internal bills.
const _: () = assert!(
    crate::fused_profile::MERGE_M1_LANDED || FUSED_A_NBOUND_LAUNCH > FUSED_N_BOUND,
    "A_NBOUND must carry the executed launch count (the lead-side subtotal plus the router's \
     own internal barriers); a value at or below this file's subtotal under-counts every replay \
     after the first and spins the barrier instead of differing"
);
/// Boundaries before layer `l` starts ON THIS FILE'S SUBTOTAL LADDER:
/// `1 + 15*n_qsa(l) + 14*n_gdn(l) + 3*[l >= 2]` (Phase 3 QSA/GDN split).
pub(crate) const fn fused_k0(l: u64) -> u64 {
    let n_qsa = l / 4;
    let n_gdn = l - n_qsa;
    crate::fused_profile::EMBED_STAGES as u64
        + n_qsa * FUSED_BPL_QSA
        + n_gdn * FUSED_BPL_GDN
        + if l >= 2 { FUSED_PLE_STAGES } else { 0 }
}
/// Where the router's stage group sits on the subtotal ladder:
/// `k_base = K0(l) + ROUTER_K_OFF` (`11` for GDN layers; `12` for QSA layers).
pub(crate) const fn fused_router_k_base(l: u64) -> u64 {
    fused_k0(l) + ROUTER_K_OFF
}
/// Slot 1028 `A_KSTAGE`: the layer-0 value, baked and UNREAD (the lead passes
/// its running counter as `k_base`, because layer 1 carries the PLE block).
pub(crate) const FUSED_A_KSTAGE: u64 = fused_router_k_base(0);

// Layout invariants, compile time rather than runtime.
const _: () = assert!(BLOB_U64 == 6144 && ARG_STRIDE == 64 && D_MAX == 96);
const _: () = assert!(BLOB_U64_OLD == 2304);
const _: () = assert!(S_QUANT_SHARED == S_MAX_BASE - 1);
/// Stage 36's window is `[2304, 2368)`: it begins exactly where the old blob
/// ended, and the frozen 6144-word blob covers it with 3776 words to spare.
const _: () = assert!(S_QUANT_SHARED * ARG_STRIDE == BLOB_U64_OLD);
// W55-41: 2368 is not this file's number to type. It is `fused_args`'s derived
// `COMPOSED_TOTAL_WORD` (= `win_lo(S_MAX)`, the first word of the unallocated
// reserve), and the composed round's counter space is sized from it; this file
// cross-checks against that single authority instead of spelling the word again.
const _: () = assert!((S_QUANT_SHARED + 1) * ARG_STRIDE == crate::fused_args::COMPOSED_TOTAL_WORD);
const _: () = assert!((S_QUANT_SHARED + 1) * ARG_STRIDE <= BLOB_U64);
const _: () = assert!(D_MAX * ARG_STRIDE == BLOB_U64 && S_MAX_BASE <= D_MAX);
/// W7-fusedargsmoers (S09/02 h3, re-anchored from patch line 383): the base
/// count is the LADDER'S, not a remembered literal — the host authority
/// `N_BOUND` (973) less the router's own bills `ROUTER_INTERNAL_TOTAL`
/// (48 x 2 = 96) IS this file's 877 subtotal. The 829 the source patch typed
/// prices a 17-wide layer, which nothing in this tree is.
const _: () = assert!(
    FUSED_N_BOUND == crate::fused_profile::N_BOUND as u64 - ROUTER_INTERNAL_TOTAL
        && FUSED_A_KSTAGE == fused_router_k_base(0),
    "the MoE mirror's base count IS the host launch count less the router's \
     internal bills; neither 829 (a 17-wide layer) nor a typed 877 is this \
     file's number to remember"
);
const _: () = assert!(moe_wt_slot(MOE_LAYERS - 1, MG_W_STRIDE - 1) + 1 == MOE_WT_WORDS_MIN);
const _: () = assert!(TIER_TABLE_U64 == 144 && MOE_GU_BUCKETS == 100 && MOE_DOWN_BUCKETS == 160);
const _: () = assert!(moe_gu_ctas(MOE_KS_GU) == 1600 && moe_down_ctas(MOE_KS_DOWN) == 16000);
const _: () = assert!(QUANT_CTAS * QUANT_LANES * QUANT_LANE_ELEMS == MOE_HIDDEN);
const _: () = assert!(moe_down_nctr_word(MOE_DOWN_BUCKETS - 1) + 1 == MOE_NCTR_WORDS_MIN);

// ---------------------------------------------------------------------------
// K04 composition guards, RE-MEASURED for task #74 (was: "re-priced for M1 by
// A05"). The kernel's per-layer router interval runs `k += ROUTER_INTERNAL`
// (`fused.rs`, the line after `super::fused_st_moe_router::run(&cx, l, k,
// n_bound)`): TWO internal boundaries per layer, so across the 48 MoE-capable
// layers the router bills 96 internal boundaries into the same monotone
// `done[0]` stream as the lead's 877 `b!()` calls, and the launch executes
// 877 + 96 = 973.
//
// What this block used to assert — "M1 replaced those two per layer with
// private `bar.sync 3, 256` handovers, so the router bills ZERO" — is FALSE on
// the shipped program, and the measurement is in the record, not in a comment:
//   * `fused.rs` still declares `pub const ROUTER_INTERNAL: u32 = 2` and still
//     executes `k += ROUTER_INTERNAL as u64;` after the router call;
//   * `fused.rs`'s own build gate `LEAD_B_PER_LAYER + ROUTER_INTERNAL ==
//     BPL_DECODE` still prices 18 + 2 == 20;
//   * `fused_st_moe_router.rs:850`/`:865` still call `boundary()`, whose body
//     (`:401`) is `super::stage_sync(done, grp, epoch, target, 0, ...)` — the
//     same `done[0]` grid barrier the lead's `b!()` uses, not a private
//     handover;
//   * the installed PTX emits `bar.sync 3` NOWHERE (0 hits tree-wide), and
//     inside `.entry fused_decode` it emits 76 `bar.sync 2` = 2 x 38 rendezvous
//     sites: 72 (2 x 36) from the `b!()` macro and 4 (2 x 2) whose `inlined_at`
//     resolves to `fused_st_moe_router.rs:401`. A 877-arity program would print
//     72.
// The `cx.sync_n(32)` pair at `fused_st_moe_router.rs:545`/`:561` that
// `ROWCHECK-PS.md` measured is real but is a DIFFERENT thing: those are
// `bar.sync 0, 32` intra-CTA handoffs inside `router_topk10`, they are not
// billed boundaries, and they are not what retired 96 boundaries (nothing did).
// So the asserts below pin the LIVE 2-per-interval bill and the exact
// subtotal -> launch bridge.
// Mirrored-and-asserted, never inferred, exactly like the block above.
// ---------------------------------------------------------------------------

/// Mirror of the kernel's `ROUTER_INTERNAL`: internal `done[0]` bills per
/// interval. DERIVED, not typed: it is exactly the gap between the device's
/// `BPL_DECODE` (20) and this file's lead-side `FUSED_BPL` (18) — the same
/// formula `fused_args_ffn.rs` uses for its `ROUTER_INTERNAL_BPL`, so neither
/// half can name its own per-layer number. It is 2, because `k +=
/// ROUTER_INTERNAL` is live (`fused.rs`, after `fused_st_moe_router::run`); the
/// 0 this line carried was the un-landed M1 counterfactual.
pub(crate) const ROUTER_INTERNAL: u64 = crate::fused_profile::BPL_DECODE as u64 - FUSED_BPL;
/// The router's whole-token bill: `ROUTER_INTERNAL x MOE_LAYERS = 96`, live.
/// (113.6 us/token of barrier dead time is what an M1 that actually landed
/// would buy — it has not, so the bill stands and `A_NBOUND` must keep naming
/// 973.)
pub(crate) const ROUTER_INTERNAL_TOTAL: u64 = (MOE_LAYERS as u64) * ROUTER_INTERNAL;
/// Boundaries preceding the router's first body inside its layer
/// (`fused_router_k_base = fused_k0(l) + ROUTER_K_OFF`). Read from
/// `fused_profile::PRE_ROUTER_BOUNDARIES`, the host mirror of the device's own
/// derived const of the same name — the value the M2+M3 fold moves 14 -> 13.
/// Typed here it stayed 14 while a landed rung moved the device's `k_base`, and
/// NOTHING in this crate could see the difference: `A_KSTAGE` and the router's
/// spin targets `k_base + 1` / `k_base + 2` would then name boundaries one late,
/// which is a hang on replay 2 rather than a build error. `fused.rs` names this
/// file and `fused_args_ffn.rs` as the two copies that lagged the derivation.
pub(crate) const ROUTER_K_OFF: u64 =
    crate::fused_profile::PRE_ROUTER_BOUNDARIES as u64;
/// CTA-fold of the grid barrier (`fused.rs` FOLD); arrivals per boundary.
pub(crate) const FUSED_FOLD: u64 = crate::fused_profile::FOLD as u64;
/// `FUSED_INC = 376 / 8 = 47` arrivals per boundary — the barrier law
/// `done0 == launches x n_bound x 47`. Never shrink the grid: this number is
/// the barrier arithmetic itself.
pub(crate) const FUSED_INC: u64 = (FUSED_CTAS as u64) / FUSED_FOLD;

// The pre-ladder values, pinned only for as long as they are still what the
// walk bills. `ROUTER_INTERNAL`, `ROUTER_K_OFF` and their token product are all
// DERIVED above now, so an absolute `== 2` / `== 14` / `== 96` here is a freeze
// of the no-rung generation: it refuses a rung that the device and
// `fused_profile` both accept, which is the defect S09's mirror audit exists to
// remove. `rustgpu/src/kernels/fused.rs` already gates its own pre-ladder pins
// on `MERGE_TIERS == 0`; this is the same idiom. `FUSED_FOLD` stays absolute —
// it is a grid shape, not a boundary count.
const _: () = assert!(
    (crate::fused_profile::MERGE_M1_LANDED
        || (ROUTER_INTERNAL == 2 && ROUTER_INTERNAL_TOTAL == 96))
        && (crate::fused_profile::MERGE_TIERS != 0 || ROUTER_K_OFF == 14)
        && (!crate::fused_profile::MERGE_GDN_CONV_L2
            || !crate::fused_profile::MERGE_M6_LANDED
            || crate::fused_profile::STAGE3_F1_LANDED
            || crate::fused_profile::STAGE3_F2_LANDED
            || ROUTER_K_OFF == 11)
        && (!crate::fused_profile::MERGE_GDN_CONV_L2
            || !crate::fused_profile::MERGE_M6_LANDED
            || !crate::fused_profile::STAGE3_F1_LANDED
            || !crate::fused_profile::STAGE3_F2_LANDED
            || crate::fused_profile::STAGE7_F3F4_LANDED
            || crate::fused_profile::STAGE7_F5_LANDED
            || crate::fused_profile::STAGE7_F6_LANDED
            || ROUTER_K_OFF == 8)
        && (!crate::fused_profile::STAGE7_F3F4_LANDED
            || !crate::fused_profile::STAGE7_F5_LANDED
            || !crate::fused_profile::STAGE7_F6_LANDED
            || ROUTER_K_OFF == 3)
);
const _: () = assert!(FUSED_FOLD == 8);
/// Task #74's arity bridge, written as an EQUALITY instead of relying on the
/// loose `>` in the geometry block: what slot 1027 `A_NBOUND` carries is this
/// file's lead-side subtotal PLUS the router's live 96 internal bills. Both
/// sides are derived (`fused_profile::N_BOUND`, `fused_profile::BPL_DECODE`),
/// so an arity that stops matching the walk the kernel executes — in EITHER
/// direction, and across any layer count — is a build error here rather than a
/// spin on replay 2. This is the "same commit" requirement made mechanical.
const _: () = assert!(
    MOE_LAYERS as u64 == crate::fused_profile::LAYERS as u64
        && FUSED_N_BOUND + ROUTER_INTERNAL_TOTAL == FUSED_A_NBOUND_LAUNCH
);
const _: () = assert!(FUSED_INC == 47 && (FUSED_CTAS as u64).is_multiple_of(FUSED_FOLD));
/// The stage group fits the layer with room: `ROUTER_K_OFF` (11 on GDN) lead-side
/// boundaries precede the router, its `ROUTER_INTERNAL` bills stay ahead of
/// the close, and the remaining lead-side calls belong to post-router work.
const _: () = assert!(ROUTER_K_OFF + ROUTER_INTERNAL < FUSED_BPL);
/// The subtotal's own arithmetic: split QSA/GDN walk summed over the 48 layers
/// plus `FUSED_PLE_STAGES` and `FUSED_TAIL_STAGES` must equal `FUSED_N_BOUND`
/// (and `FUSED_N_BOUND + ROUTER_INTERNAL_TOTAL == N_BOUND`).
const _: () = assert!(
    ROUTER_INTERNAL_TOTAL < (MOE_LAYERS as u64) * FUSED_BPL
        && (MOE_LAYERS as u64) * FUSED_BPL == (crate::fused_profile::LAYERS as u64) * FUSED_BPL
        && crate::fused_profile::EMBED_STAGES as u64
            + (crate::fused_profile::n_qsa_layers(MOE_LAYERS as u32) as u64) * FUSED_BPL_QSA
            + (crate::fused_profile::n_gdn_layers(MOE_LAYERS as u32) as u64) * FUSED_BPL_GDN
            + FUSED_PLE_STAGES
            + FUSED_TAIL_STAGES
            == FUSED_N_BOUND,
    "the layer term and the closed form must be the ladder's QSA/GDN split, not a remembered 864/877."
);

/// Every layer's router interval closes (`k_base + ROUTER_INTERNAL`) inside
/// its own block and the final one stays below the token's lead-side subtotal,
/// const-evaluated over all 48 layers: an interval that leaks across a layer
/// boundary — or a tail that starts billing — fails the build, not the run.
const fn router_intervals_nested() -> bool {
    let mut l = 0u64;
    while l < (MOE_LAYERS as u64) {
        let layer_bpl = if (l + 1).is_multiple_of(4) {
            FUSED_BPL_QSA
        } else {
            FUSED_BPL_GDN
        };
        let k_off = if (l + 1).is_multiple_of(4) {
            ROUTER_K_OFF + (FUSED_BPL_QSA - FUSED_BPL_GDN)
        } else {
            ROUTER_K_OFF
        };
        if fused_k0(l) + k_off + ROUTER_INTERNAL > fused_k0(l) + layer_bpl {
            return false;
        }
        l += 1;
    }
    fused_k0((MOE_LAYERS as u64) - 1)
        + ROUTER_K_OFF
        + (FUSED_BPL_QSA - FUSED_BPL_GDN)
        + ROUTER_INTERNAL
        <= FUSED_N_BOUND
}
const _: () = assert!(router_intervals_nested());

// ---------------------------------------------------------------------------
// W09 composition words — MoE x PLE in the one composed blob. This block
// prices WORDS, not boundaries: the router's COMPOSED boundary total is W06's
// word (`fused_args_head.rs`'s `N_BOUND_TOTAL_COMPOSED`) and is deliberately
// NOT re-derived here — nothing below names 1055. The PLE block's bounds are
// MIRRORED, never imported, exactly like `ROUTER_INTERNAL` above: both files
// keep the standalone `rustc --test` build their headers promise, and a stale
// mirror is caught by the runtime census rather than silently accepted.
// ---------------------------------------------------------------------------

/// Mirror of `fused_args_ple::PLE_WINDOW_LO` — `S_PLE_GATHER(21) * ARG_STRIDE`.
pub(crate) const PLE_BLOCK_LO: usize = 21 * ARG_STRIDE;
/// Mirror of `fused_args_ple::PLE_WINDOW_HI` — `(S_PLE_CONV(25) + 1) * 64`.
/// Equals `S_MOE_SHDOWN(26) * ARG_STRIDE`: the two families are ADJACENT, and
/// an off-by-one window in either one turns that adjacency into an overlap the
/// build below refuses.
pub(crate) const PLE_BLOCK_HI: usize = 26 * ARG_STRIDE;

/// The span the seven MoE windows fall inside: `[1024, 2368)`. Word 2368 is the
/// first word of the composed-launch padding band `2368..4096` (ids
/// `S_MAX_BASE(37) .. D_BASE(64)`), where the composed-total word lands and
/// which this fill must never reach.
pub(crate) const MOE_COMPOSED_LO: usize = S_MOE_ROUTER * ARG_STRIDE;
pub(crate) const MOE_COMPOSED_HI: usize = (S_QUANT_SHARED + 1) * ARG_STRIDE;
/// Words COMPOSED (7 windows x 64 = 448), not words spanned (1344): the holes
/// between the windows belong to other owners and the fill may not write them.
pub(crate) const MOE_COMPOSED_WORDS: usize = MOE_OWNED_SIDS.len() * ARG_STRIDE;

const _: () = assert!(MOE_COMPOSED_LO == 1024 && MOE_COMPOSED_HI == 2368);
const _: () = assert!(MOE_COMPOSED_WORDS == 448);
const _: () = assert!(PLE_BLOCK_HI - PLE_BLOCK_LO == 320 && PLE_BLOCK_LO == 1344);
/// The MoE write set ends exactly at the padding band and stays out of the
/// drafter band, so composing base + draft cannot move a MoE word onto a word
/// another owner owns.
const _: () =
    assert!(MOE_COMPOSED_HI == S_MAX_BASE * ARG_STRIDE && MOE_COMPOSED_HI < D_BASE * ARG_STRIDE);
/// The base entry's only boundary word is 1027 `A_NBOUND`, written from
/// `FUSED_A_NBOUND_LAUNCH` (= 973, derived) by the fill below and never edited
/// to a composed value: the composed total is a SECOND word in the padding
/// band, W06's. It is NOT written from `FUSED_N_BOUND` — that one is the
/// 877-word lead-side subtotal, and the assert below pins the slot's address
/// and the subtotal's value together.
// W7-fusedargsmoers (S09/02 h4, re-anchored from patch line 500): the slot's
// address pin is unchanged; the subtotal pin stops typing 877 and states the
// bridge instead -- 877 + 96 == the host ladder's 973. The hunk's own 829 is
// refused: it is 1 + 48 x 17 + 5 + 7, and this file's layer is 18 wide.
const _: () = assert!(
    router::A_NBOUND == MOE_COMPOSED_LO + 3
        && FUSED_N_BOUND + ROUTER_INTERNAL_TOTAL == crate::fused_profile::N_BOUND as u64
);

/// Owned stage ids strictly ascending => the seven 64-word windows are pairwise
/// disjoint, so 448 distinct words of the frozen 6144 and no self-aliasing.
const fn moe_sids_strictly_ascending() -> bool {
    let mut i = 1;
    while i < MOE_OWNED_SIDS.len() {
        if MOE_OWNED_SIDS[i] <= MOE_OWNED_SIDS[i - 1] {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(moe_sids_strictly_ascending());

/// MoE ∩ PLE = ∅ in the composed blob: no owned MoE window straddles the
/// mirrored PLE block. `moe_shdown` (26) touching it edge-to-edge is lawful;
/// one word of overlap is not.
const fn moe_ple_words_disjoint() -> bool {
    let mut i = 0;
    while i < MOE_OWNED_SIDS.len() {
        let lo = MOE_OWNED_SIDS[i] * ARG_STRIDE;
        let hi = lo + ARG_STRIDE;
        if lo < PLE_BLOCK_HI && hi > PLE_BLOCK_LO {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(moe_ple_words_disjoint());
const _: () = assert!(S_MOE_SHDOWN * ARG_STRIDE == PLE_BLOCK_HI);

// ---------------------------------------------------------------------------
// Slot names, one module per stage, spelling each stage file's `A_*` verbatim.
// ---------------------------------------------------------------------------

/// `S_MOE_ROUTER` (16), window 1024..1088. 24 slots, `A_DONE`..`A_ASC`.
pub(crate) mod router {
    use super::*;
    pub(crate) const SID: usize = S_MOE_ROUTER;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 1024
    pub(crate) const A_DONE: usize = BASE;
    pub(crate) const A_GRP: usize = BASE + 1;
    pub(crate) const A_EPOCH: usize = BASE + 2;
    pub(crate) const A_NBOUND: usize = BASE + 3;
    pub(crate) const A_KSTAGE: usize = BASE + 4;
    pub(crate) const A_BPL: usize = BASE + 5;
    pub(crate) const A_GATE_W: usize = BASE + 6;
    pub(crate) const A_X: usize = BASE + 7;
    pub(crate) const A_SLOT_MAP: usize = BASE + 8;
    pub(crate) const A_RW: usize = BASE + 9;
    pub(crate) const A_NE: usize = BASE + 10;
    pub(crate) const A_DIM: usize = BASE + 11;
    pub(crate) const A_NSEL: usize = BASE + 12;
    pub(crate) const A_EL: usize = BASE + 13;
    pub(crate) const A_MO: usize = BASE + 14;
    pub(crate) const A_MS: usize = BASE + 15;
    pub(crate) const A_NK: usize = BASE + 16;
    pub(crate) const A_GO: usize = BASE + 17;
    pub(crate) const A_GC: usize = BASE + 18;
    pub(crate) const A_GS: usize = BASE + 19;
    pub(crate) const A_NG: usize = BASE + 20;
    pub(crate) const A_LOGITS: usize = BASE + 21;
    pub(crate) const A_A4: usize = BASE + 22;
    pub(crate) const A_ASC: usize = BASE + 23;
    pub(crate) const LAST: usize = A_ASC;
}

/// `S_MOE_GU` (17), window 1088..1152. 15 slots, `A_CODES`..`A_SPK`.
pub(crate) mod moe_gu {
    use super::*;
    pub(crate) const SID: usize = S_MOE_GU;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 1088
    pub(crate) const A_CODES: usize = BASE;
    pub(crate) const A_SCALES: usize = BASE + 1;
    pub(crate) const A_WSC: usize = BASE + 2;
    pub(crate) const A_SLOT: usize = BASE + 3;
    pub(crate) const A_A4: usize = BASE + 4;
    pub(crate) const A_ASC: usize = BASE + 5;
    pub(crate) const A_OUTG: usize = BASE + 6;
    pub(crate) const A_OUTU: usize = BASE + 7;
    pub(crate) const A_MOUT: usize = BASE + 8;
    pub(crate) const A_A4D: usize = BASE + 9;
    pub(crate) const A_ASCD: usize = BASE + 10;
    pub(crate) const A_NCTR: usize = BASE + 11;
    pub(crate) const A_K: usize = BASE + 12;
    pub(crate) const A_N: usize = BASE + 13;
    pub(crate) const A_SPK: usize = BASE + 14;
    pub(crate) const LAST: usize = A_SPK;
}

/// `S_MOE_DOWN` (18), window 1152..1216. 15 slots, `A_W4`..`A_SPLIT_K`.
pub(crate) mod moe_down {
    use super::*;
    pub(crate) const SID: usize = S_MOE_DOWN;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 1152
    pub(crate) const A_W4: usize = BASE;
    pub(crate) const A_W_SCALE: usize = BASE + 1;
    pub(crate) const A_SLOT_MAP: usize = BASE + 2;
    pub(crate) const A_A4: usize = BASE + 3;
    pub(crate) const A_A_SCALE: usize = BASE + 4;
    pub(crate) const A_RW: usize = BASE + 5;
    pub(crate) const A_WSD: usize = BASE + 6;
    pub(crate) const A_SH_OUT: usize = BASE + 7;
    pub(crate) const A_GATE_SCALAR: usize = BASE + 8;
    pub(crate) const A_DOWN16: usize = BASE + 9;
    pub(crate) const A_FINAL_OUT: usize = BASE + 10;
    pub(crate) const A_NCTR: usize = BASE + 11;
    pub(crate) const A_K: usize = BASE + 12;
    pub(crate) const A_N: usize = BASE + 13;
    pub(crate) const A_SPLIT_K: usize = BASE + 14;
    pub(crate) const LAST: usize = A_SPLIT_K;
}

/// `S_MOE_SHDOWN` (26), window 1664..1728. DERIVED: six slots in the
/// `gemv_nv_row4` argument order; `fused_st_moe_shdown.rs` (slice 9) confirms
/// or replaces them.
pub(crate) mod moe_shdown {
    use super::*;
    pub(crate) const SID: usize = S_MOE_SHDOWN;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 1664
    pub(crate) const A_W: usize = BASE;
    pub(crate) const A_SC: usize = BASE + 1;
    pub(crate) const A_X: usize = BASE + 2;
    pub(crate) const A_OUT: usize = BASE + 3;
    pub(crate) const A_M: usize = BASE + 4;
    pub(crate) const A_K: usize = BASE + 5;
    pub(crate) const LAST: usize = A_K;
}

/// `S_COMBINE_MEGA` (32), window 2048..2112. Five slots FILLED; `A_OUT` aliases
/// `A_RES` (the wired host passes `res` twice), and SIX words are READ:
/// `A_RESFP` below is the one word the device port of a window this module owns
/// reads that this fill does not write.
pub(crate) mod combine_mega {
    use super::*;
    pub(crate) const SID: usize = S_COMBINE_MEGA;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 2048
    pub(crate) const A_RES: usize = BASE;
    pub(crate) const A_BLOCK_OUT: usize = BASE + 1;
    pub(crate) const A_INJECT: usize = BASE + 2;
    pub(crate) const A_OUT: usize = BASE + 3;
    pub(crate) const A_DIM: usize = BASE + 4;
    /// `fused_st_combine_mega.rs:161`, dereferenced at `:421` as `cx.ap::<f64>`:
    /// the WE-F2 residual-fingerprint bank base. The port READS it; this module
    /// does NOT write it, which is legal only because `fused_args.rs`'s
    /// `BASE_POINTER_EXEMPTIONS` declares `(32, 5)` null until `AKS_RESFP=1`
    /// (`fused_args.rs:1045-1051`; the host side of the bank is W55-46's).
    /// Named here so [`DEVICE_READ_SPAN`] can cover the device read exactly
    /// instead of letting a composed round take an undeclared word.
    pub(crate) const A_RESFP: usize = BASE + 5;
    pub(crate) const LAST: usize = A_DIM;
    /// Highest word the device port of this window reads — one past `LAST`.
    pub(crate) const DEVICE_HI: usize = A_RESFP;
}

/// `S_MOE_GATEUP` (35), window 2240..2304. Seven slots; the six per-layer
/// weights come from `cx.wt`, not from here.
pub(crate) mod moe_gateup {
    use super::*;
    pub(crate) const SID: usize = S_MOE_GATEUP;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 2240
    pub(crate) const A_X: usize = BASE;
    pub(crate) const A_OUT: usize = BASE + 1;
    pub(crate) const A_M: usize = BASE + 2;
    pub(crate) const A_K: usize = BASE + 3;
    pub(crate) const A_SCALAR_OUT: usize = BASE + 4;
    pub(crate) const A_SH_OUT: usize = BASE + 5;
    pub(crate) const A_SH_M: usize = BASE + 6;
    pub(crate) const LAST: usize = A_SH_M;
}

/// PF17 (WAVE11-P1) — the three **prefill** MoE windows. `P_MOE_ROUTER` = 58,
/// `P_MOE_GATEUP` = 61, `P_QUANT_SHARED` = 62 (BRIEF-P1 §2.4, authoritative
/// table). Device sources: `run_pre` in `fused_st_moe_router.rs`,
/// `fused_st_moe_gateup.rs`, `fused_st_quant_shared.rs`.
///
/// These ids live in the `[S_MAX(37), D_BASE(64))` headroom INSIDE the frozen
/// `BLOB_WORDS = D_MAX * ARG_STRIDE = 6144` blob: no `D_MAX` move, no
/// `BLOB_WORDS` move, no second blob, and nothing here is added to
/// [`DEVICE_READ_SPAN`] / [`WRITTEN`] — those two tables are the BASE band's
/// authority and are const-gated to `sid < S_MAX_BASE`, which is exactly why
/// the prefill band gets its own table and its own gate below.
///
/// BOUNDARY PRICING THIS FILE RECORDS FOR PF01 (`n_bound_prefill`):
///
/// | window | stage | `stage_sync` calls in `run_pre` | per 48 layers |
/// |---|---|---|---|
/// | `P_MOE_GATEUP`   | 61 | 0 internal (its own interval: 1 lead `b!()`) | 0 |
/// | `P_MOE_ROUTER`   | 58 | **2 internal** (`j = 1, 2`), width-invariant | **96** |
/// | `P_QUANT_SHARED` | 62 | 0 (barrier-free tail, as in decode) | 0 |
///
/// The 2 is NOT 2 x width: rows are resolved inside interval 1 (one row per
/// virtual CTA, private arena) and the [B]/[C] scans' rendezvous count is a
/// function of `num_experts`, not of the selection count. A masked tail chunk
/// therefore retires the same count as a full 16-row chunk, which is the law
/// `n_bound_prefill(n_layers)` being a function of layers only exists to serve.
///
/// BYTES: 0 new. Every prefill operand this band names is satisfied inside
/// allocations that already exist at `PREFILL_CHUNK_MAX = 128` rows (see
/// [`MOE_PRE_BYTES`] and [`MOE_PRE_NEW_BYTES`]).
pub(crate) mod p_moe_router {
    use super::*;
    /// BRIEF-P1 §2.4. Mirrors the device `fused.rs` const PF01 publishes; the
    /// import swap is PF17's `## NEEDS-PF01` line (the numbers are pinned equal
    /// by [`prefill_ids_match_the_brief`] below, so a swap cannot move a word).
    pub(crate) const SID: usize = 58;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3712
    /// Boundaries before layer 0's router interval opens, on the prefill ladder.
    pub(crate) const A_K0: usize = BASE + 4;
    /// The prefill ladder's per-layer width. A constant, because no block hangs
    /// inside a prefill layer — that is what licenses
    /// `k_base = A_K0 + A_BPL_PRE * l` in the device body.
    pub(crate) const A_BPL_PRE: usize = BASE + 5;
    /// Per-row router logits — produced by `p_moe_gateup::A_OUT`.
    pub(crate) const A_LOGITS: usize = BASE + 6;
    pub(crate) const A_LOGITS_STRIDE: usize = BASE + 7;
    pub(crate) const A_SLOT: usize = BASE + 8;
    pub(crate) const A_SLOT_STRIDE: usize = BASE + 9;
    pub(crate) const A_RW: usize = BASE + 10;
    pub(crate) const A_RW_STRIDE: usize = BASE + 11;
    pub(crate) const A_NE: usize = BASE + 12;
    /// `10 * rows` — the flattened chunk selection list.
    pub(crate) const A_NSEL: usize = BASE + 13;
    pub(crate) const A_ROWS: usize = BASE + 14;
    /// The union-arm index sinks, all resident at `10 * PREFILL_CHUNK_MAX`
    /// (native_engine.rs:4375-4382). Dead under `AKS_MOE_UNION = 0` and billed
    /// by the two internal barriers exactly as the decode arm bills them.
    pub(crate) const A_EL: usize = BASE + 15;
    pub(crate) const A_MO: usize = BASE + 16;
    pub(crate) const A_MS: usize = BASE + 17;
    pub(crate) const A_NK: usize = BASE + 18;
    pub(crate) const A_GO: usize = BASE + 19;
    pub(crate) const A_GC: usize = BASE + 20;
    pub(crate) const A_GS: usize = BASE + 21;
    pub(crate) const A_NG: usize = BASE + 22;
    /// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2): MoE tile M (`32`, `64`, or `128`; `0` = legacy `16`).
    pub(crate) const A_TILE_BM: usize = BASE + 23; // 3735
    /// Wide-`W`: mode bitmask (bit 0 `wide_hist_tiledesc`, bit 1 `lpt_2tier_sort`, bit 2 `skip_reduce_sh_when_sk1`).
    pub(crate) const A_MODE_FLAGS: usize = BASE + 24; // 3736
    pub(crate) const LAST: usize = A_MODE_FLAGS;
}

/// `P_MOE_GATEUP` (61), window 3904..3968. The six per-layer weights still come
/// from `cx.wt[l*84 + MG_W_*]`; width is not a weight.
pub(crate) mod p_moe_gateup {
    use super::*;
    pub(crate) const SID: usize = 61;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3904
    /// Wide-`W`: flags (bit 0 `wide_tc_sk1_fused_swiglu`).
    pub(crate) const A_GU_FLAGS: usize = BASE + 16; // 3920
    pub(crate) const LAST: usize = A_GU_FLAGS;
}

/// `P_QUANT_SHARED` (62), window 3968..4032. The prefill arm is NOT the decode
/// NVFP4 quantiser: it is `prompt_mma`'s E4M3 + `UE8M0/32` map
/// (`quant_e4m3_ue8m0`, prompt_mma.rs:167-199) writing the row-major
/// `dense_a8` / `dense_a8_sc` tiles, plus Wide-`W` 1x token-indexed NVFP4
/// (`A_A4_1X`/`A_ASC_1X`/`A_QS_FLAGS`).
pub(crate) mod p_quant_shared {
    use super::*;
    pub(crate) const SID: usize = 62;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3968
    pub(crate) const A_X: usize = BASE;
    pub(crate) const A_K: usize = BASE + 1;
    pub(crate) const A_X_STRIDE: usize = BASE + 2;
    pub(crate) const A_A8: usize = BASE + 3;
    pub(crate) const A_A8_STRIDE: usize = BASE + 4;
    pub(crate) const A_A8_SC: usize = BASE + 5;
    pub(crate) const A_A8_SC_STRIDE: usize = BASE + 6;
    pub(crate) const A_ROWS: usize = BASE + 7;
    /// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2): 1x token-indexed NVFP4 codes `[W, 40, 32 B]`.
    pub(crate) const A_A4_1X: usize = BASE + 8; // 3976
    /// Wide-`W`: 1x token-indexed NVFP4 scales `[W, 40, 4 B]`.
    pub(crate) const A_ASC_1X: usize = BASE + 9; // 3977
    /// Wide-`W`: flags (bit 0 `tok1x_nvfp4_only` — skip redundant `dense_a8`).
    pub(crate) const A_QS_FLAGS: usize = BASE + 10; // 3978
    pub(crate) const LAST: usize = A_QS_FLAGS;
}

/// The legacy prefill width (`PRE_W = 16`).
pub(crate) const PRE_W: usize = 16;
/// Wide-`W` maximum prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.2).
pub(crate) const PRE_W_MAX: usize = 2048;
/// Rows the resident chunk tiles are already sized for
/// (`native_engine.rs:315` `PREFILL_CHUNK_MAX = 128`, `t_max` at `:4309`).
pub(crate) const RESIDENT_ROWS: usize = 128;
/// `dense_a8` row stride in bytes, from its allocation
/// `PREFILL_CHUNK_MAX * HIDDEN` (`native_engine.rs:4356`).
///
/// WAVE13-CORRECTIONS C2a LEAD RULING (this constant, the `A8_SC_ROW` below,
/// the builder's `x_stride` and the pool allocation moved together): the row
/// pitch used to be 6144, the `MMA_SHAPES` K of the deleted `prompt_mma` lane,
/// while the only stage that still writes this bank — `P_QUANT_SHARED`, window
/// 62 — quantises a `k = MOE_HIDDEN = 2560` element row. The device arm
/// addresses its own outputs as `a8 + tok*a8s + g*32 + lane` (code store
/// `fused_st_quant_shared.rs:815-816`) and `sc + tok*scs + g` (scale store
/// `:807`), so a 6144 pitch left 3,584 of every 6,144 code bytes unwritten by
/// the stage that owns them: the same stale-byte region C4 refuses elsewhere.
/// The equalities the
/// device demands (`xs == k*4`, `a8s == k`, `scs == k/32`,
/// `fused_st_quant_shared.rs:754-756`) are therefore the true geometry, not an
/// over-tightening, and the host now satisfies them instead of editing the
/// law. They are mirrored by `MoeQuantSharedPreOperands::validate`, so a k
/// moved WITHOUT its two pitches is refused host-side; 6144/192 survives only
/// as the rejected side of this ruling, and the fixture in
/// `tests_w12_g_moe_pre` pins that. No other live reader names these banks
/// (repo-wide `dense_a8` grep: allocation, field decl, the window-62 operands,
/// and comments).
pub(crate) const A8_ROW: usize = MOE_HIDDEN as usize;
/// `dense_a8_sc` row stride: `A8_ROW / 32` (`native_engine.rs:4357`) — one
/// `UE8M0/32` group scale per 32 elements, written by lane 0 of its warp.
pub(crate) const A8_SC_ROW: usize = A8_ROW / 32;
/// Router experts / selections per row / shared-expert rows.
pub(crate) const PRE_NE: usize = 512;
pub(crate) const PRE_NSEL_PER_ROW: usize = 10;

/// THE WAVE'S VRAM ANSWER FOR THIS ROW, as a build error rather than prose: the
/// quant path claims **0 new device bytes**, because `quant_e4m3_ue8m0` is a
/// pure warp-local map whose two outputs are already allocated and resident for
/// 128 rows. The asymmetry is on the other side of the ledger and is named in
/// numbers: the three DECODE-shaped router buffers are depth-1 today (`d_slot`
/// 10 i32 at native_engine.rs:4253, `d_rweights` 10 f32 at :4254,
/// `d_router_logits` 512 f32 at :4297 = [`DECODE_ROUTER_TILES_BYTES`] bytes
/// together). Pointing the prefill words at the 128-row tiles costs 0 B;
/// pointing them at fresh 16-row allocations costs [`MOE_PRE_SLOT_LOGIT_BYTES`].
/// The fill is PF03/PF04's call, so both numbers ship with the row.
pub(crate) const MOE_PRE_NEW_BYTES: usize = 0;
pub(crate) const DECODE_ROUTER_TILES_BYTES: usize = PRE_NSEL_PER_ROW * 4 * 2 + PRE_NE * 4;
pub(crate) const MOE_PRE_SLOT_LOGIT_BYTES: usize =
    PRE_W * PRE_NE * 4 + PRE_W * PRE_NSEL_PER_ROW * 4 * 2;
const _: () = assert!(MOE_PRE_NEW_BYTES == 0);
// 10 i32 slots (40 B) + 10 f32 weights (40 B) + 512 f32 logits (2,048 B)
// = 2,128 B. The 2,600 this line used to pin is 472 B more than the three
// tiles it names, i.e. it was priced against a buffer that does not exist.
const _: () = assert!(DECODE_ROUTER_TILES_BYTES == 2_128);
const _: () = assert!(MOE_PRE_SLOT_LOGIT_BYTES == 34_048);
const _: () = assert!(A8_SC_ROW == 80 && RESIDENT_ROWS * A8_ROW == 327_680);
const _: () = assert!(RESIDENT_ROWS * A8_SC_ROW == 10_240);
const _: () = assert!(
    RESIDENT_ROWS * PRE_NE * 4 == 262_144 && RESIDENT_ROWS * PRE_NSEL_PER_ROW == 1_280,
    "the 128-row tiles the prefill band aliases"
);
const _: () = assert!(
    RESIDENT_ROWS > PRE_W,
    "16 of 128 resident rows: a subset, not a copy"
);

/// The prefill band's geometry, checked the way the base band's is: three
/// windows, ids ascending, each entirely inside `[S_MAX*64, D_BASE*64)`, none
/// reaching `D_MAX*64`, none overlapping a base window or the drafter band.
const fn prefill_window_ok(sid: usize, base: usize, last: usize) -> bool {
    sid >= S_MAX_BASE
        && sid < 64
        && base == sid * ARG_STRIDE
        && last >= base
        && last < base + ARG_STRIDE
        && (sid + 1) * ARG_STRIDE <= BLOB_U64
}
const fn prefill_ids_match_the_brief() -> bool {
    p_moe_router::SID == 58
        && p_moe_gateup::SID == 61
        && p_quant_shared::SID == 62
        && p_moe_router::SID < p_moe_gateup::SID
        && p_moe_gateup::SID < p_quant_shared::SID
}
const _: () = assert!(
    prefill_ids_match_the_brief(),
    "BRIEF-P1 §2.4 is the authority for 58 / 61 / 62"
);
const _: () = assert!(
    prefill_window_ok(p_moe_router::SID, p_moe_router::BASE, p_moe_router::LAST)
        && prefill_window_ok(p_moe_gateup::SID, p_moe_gateup::BASE, p_moe_gateup::LAST)
        && prefill_window_ok(
            p_quant_shared::SID,
            p_quant_shared::BASE,
            p_quant_shared::LAST
        ),
    "a prefill window left the [S_MAX, D_BASE) headroom or its own 64 words"
);
/// The device words each `run_pre` reads are contiguous from its window base —
/// the tie [`DEVICE_READ_SPAN`] enforces for the base band, restated here
/// because a prefill row may not enter that table (it is gated to
/// `sid < S_MAX_BASE`) and an unledgered device read is exactly the failure the
/// base-band table exists to catch.
const _: () = assert!(
    p_moe_router::LAST == p_moe_router::BASE + 24
        && p_moe_gateup::LAST == p_moe_gateup::BASE + 16
        && p_quant_shared::LAST == p_quant_shared::BASE + 10,
    "the three prefill MoE ports read 25 / 17 / 11 contiguous words from their window base"
);

/// `S_QUANT_SHARED` (36), window 2304..2368. DERIVED from the wired launch
/// `quantize_a4_shared(x, a4, asc, m_blocks, k)`: five slots, the first window
/// outside the old blob.
pub(crate) mod quant_shared {
    use super::*;
    pub(crate) const SID: usize = S_QUANT_SHARED;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 2304
    pub(crate) const A_X: usize = BASE;
    pub(crate) const A_A4: usize = BASE + 1;
    pub(crate) const A_ASC: usize = BASE + 2;
    pub(crate) const A_M_BLOCKS: usize = BASE + 3;
    pub(crate) const A_K: usize = BASE + 4;
    pub(crate) const LAST: usize = A_K;
}

/// Why a slot is in the table (see the module docs). TWO kinds on purpose:
/// WAVE13 F5 forbids a class that parks a word whose producer has not landed —
/// such a word is a GAP named in this file's report, and the compile-time
/// [`unwritten_device_reads`] gate is the machine check that none is read while
/// unwritten. The old third kind, `Pending`, went with windows 26 and 36 when
/// their ports landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotKind {
    /// The ported body reads it.
    Live,
    /// The ported body no longer reads it; kept for window documentation.
    Inert,
}

/// One row of [`WRITTEN`], built from a stage module's own constants so the
/// table can never name a slot the module does not declare, and `stringify!`
/// can never drift from the `A_*` spelling the body reads.
macro_rules! slot {
    ($m:ident, $a:ident, $k:ident) => {
        ($m::SID, $m::$a, stringify!($a), SlotKind::$k)
    };
}

/// `(sid, slot, name, kind)` for every slot this module writes: the evidence
/// table `record/fuse/ARGS-SLOT-MAP.md` (slice 80) regenerates from, and the
/// set the tests below check for cross-SID writes.
pub(crate) const WRITTEN: &[(usize, usize, &str, SlotKind)] = &[
    // S_MOE_ROUTER (16) — consts :173-200, reads :543-564.
    slot!(router, A_DONE, Live),
    slot!(router, A_GRP, Live),
    slot!(router, A_EPOCH, Live),
    slot!(router, A_NBOUND, Live),
    slot!(router, A_KSTAGE, Inert),
    slot!(router, A_BPL, Inert),
    slot!(router, A_GATE_W, Inert),
    slot!(router, A_X, Live),
    slot!(router, A_SLOT_MAP, Live),
    slot!(router, A_RW, Live),
    slot!(router, A_NE, Live),
    slot!(router, A_DIM, Live),
    slot!(router, A_NSEL, Live),
    slot!(router, A_EL, Live),
    slot!(router, A_MO, Live),
    slot!(router, A_MS, Live),
    slot!(router, A_NK, Live),
    slot!(router, A_GO, Live),
    slot!(router, A_GC, Live),
    slot!(router, A_GS, Live),
    slot!(router, A_NG, Live),
    slot!(router, A_LOGITS, Live),
    slot!(router, A_A4, Live),
    slot!(router, A_ASC, Live),
    // S_MOE_GU (17) — consts :93-107, reads :114-136 (the l*3 banks live here).
    slot!(moe_gu, A_CODES, Live),
    slot!(moe_gu, A_SCALES, Live),
    slot!(moe_gu, A_WSC, Live),
    slot!(moe_gu, A_SLOT, Live),
    slot!(moe_gu, A_A4, Live),
    slot!(moe_gu, A_ASC, Live),
    slot!(moe_gu, A_OUTG, Live),
    slot!(moe_gu, A_OUTU, Live),
    slot!(moe_gu, A_MOUT, Live),
    slot!(moe_gu, A_A4D, Live),
    slot!(moe_gu, A_ASCD, Live),
    slot!(moe_gu, A_NCTR, Live),
    slot!(moe_gu, A_K, Live),
    slot!(moe_gu, A_N, Live),
    slot!(moe_gu, A_SPK, Live),
    // S_MOE_DOWN (18) — consts :95-111, reads :130-141; the tier-2 trio moved
    // to cx.wt and is inert here.
    slot!(moe_down, A_W4, Inert),
    slot!(moe_down, A_W_SCALE, Inert),
    slot!(moe_down, A_SLOT_MAP, Live),
    slot!(moe_down, A_A4, Live),
    slot!(moe_down, A_A_SCALE, Live),
    slot!(moe_down, A_RW, Live),
    slot!(moe_down, A_WSD, Inert),
    slot!(moe_down, A_SH_OUT, Live),
    slot!(moe_down, A_GATE_SCALAR, Live),
    slot!(moe_down, A_DOWN16, Live),
    slot!(moe_down, A_FINAL_OUT, Live),
    slot!(moe_down, A_NCTR, Live),
    slot!(moe_down, A_K, Live),
    slot!(moe_down, A_N, Live),
    slot!(moe_down, A_SPLIT_K, Live),
    // S_MOE_SHDOWN (26) — derived when the body did not exist yet (slice 9); the
    // body has landed and this row re-anchors the kinds to its reads: A_X/A_OUT/
    // A_M/A_K are taken at `fused_st_moe_shdown.rs:670-673` (and again at
    // `:740-743` in the pre-run, where `:692`/`:762`/`:986-989` refuse a null
    // `out`), so they are `Live`; A_W/A_SC are `Inert` because the body resolves
    // the shared-down weight pair from `cx.wt[l*84 + MG_W_SHD_W(17)/
    // MG_W_SHD_S(18)]` instead of the slot, which is why `fused_args_ffn.rs:1680`
    // calls the same buffer's weight row documentation-only. A_OUT (1667) is
    // `d_sh_out`'s PRODUCER word and A_SH_OUT (1159, below) its consumer — one
    // operand address, written twice here, head of the chain that closes
    // divergence item 5. Boundary-wise nothing moves: the stage is the +17
    // interval's barrier-free tail (`fused.rs:1644`, prefill twin `fused.rs:1812`),
    // already inside the 18-call lead-side walk and its 877 subtotal — the launch
    // count itself is 973 (`FUSED_A_NBOUND_LAUNCH`).
    slot!(moe_shdown, A_W, Inert),
    slot!(moe_shdown, A_SC, Inert),
    slot!(moe_shdown, A_X, Live),
    slot!(moe_shdown, A_OUT, Live),
    slot!(moe_shdown, A_M, Live),
    slot!(moe_shdown, A_K, Live),
    // S_COMBINE_MEGA (32) — consts :70-74, reads :121-125.
    slot!(combine_mega, A_RES, Live),
    slot!(combine_mega, A_BLOCK_OUT, Live),
    slot!(combine_mega, A_INJECT, Live),
    slot!(combine_mega, A_OUT, Live),
    slot!(combine_mega, A_DIM, Live),
    // S_MOE_GATEUP (35) — consts :112-124, reads :283-289.
    slot!(moe_gateup, A_X, Live),
    slot!(moe_gateup, A_OUT, Live),
    slot!(moe_gateup, A_M, Live),
    slot!(moe_gateup, A_K, Live),
    slot!(moe_gateup, A_SCALAR_OUT, Live),
    slot!(moe_gateup, A_SH_OUT, Live),
    slot!(moe_gateup, A_SH_M, Live),
    // S_QUANT_SHARED (36) — derived from the wired f_quant_shared launch
    // (quantize_a4_shared: x, a4, asc, m_blocks, k). Slice 10's body has landed
    // and reads all five words (`fused_st_quant_shared.rs:591-595`, consts
    // `:213-217`), so all five are `Live` — the same re-classification this row
    // applied to window 26. Barrier-wise nothing changes: the port runs as the
    // +17 interval's barrier-free tail (`fused.rs:1651`, prefill twin
    // `fused.rs:1813`), so it bills 0 of the lead-side walk (18 per layer, 877
    // subtotal); the launch count stays the derived 973.
    slot!(quant_shared, A_X, Live),
    slot!(quant_shared, A_A4, Live),
    slot!(quant_shared, A_ASC, Live),
    slot!(quant_shared, A_M_BLOCKS, Live),
    slot!(quant_shared, A_K, Live),
];

// ---------------------------------------------------------------------------
// THE ONE SPAN MAP FOR THE MoE-OWNED WINDOWS (W55-41, condition 1).
//
// Host-vs-device reconciliation BEFORE COMPOSING. These seven windows are read
// by seven device ports, and until now the map was spelled twice on the host:
// here as the `WRITTEN` census (what the fill writes) and in `fused_args.rs` as
// the K11 ledger (what an executed port dereferences), tied to each other by
// prose only. The composed launch — base 973 + draft 82 = 1055 boundaries in ONE
// launch, the base count written to slot 1027 LAST by `fused_args.rs:2291` —
// makes the tie load-bearing: a word a device port reads that no host declares
// is a word the composed round can take for its own counter band without any
// name changing anywhere.
//
// [`DEVICE_READ_SPAN`] is that tie and the single authority for it: one row per
// owned window, spelled ONLY from this file's stage-module consts (never a
// literal, never the ledger), naming the first and last word the device port
// reads. The asserts below are the gate: per owned window, ascending, starting
// at the window base, ending inside that same `ARG_STRIDE` window, strictly
// below the composed pad word, and covering `WRITTEN` with exactly ONE named
// gap — SID 32's `A_RESFP`, exempt in `fused_args.rs`, and the count is tied
// there to `BASE_POINTER_EXEMPTIONS.len()`. A port that starts reading another
// word, or a fill that stops writing one it reads, now fails at compile time in
// BOTH files instead of replaying a stale word on the device.
// ---------------------------------------------------------------------------

/// `(sid, first word the device port reads, last word it reads)`, one row per
/// element of [`MOE_OWNED_SIDS`]. The device sources are the `A_*` consts of the
/// matching `fused_st_*.rs`, quoted per row.
const DEVICE_READ_SPAN: &[(usize, usize, usize)] = &[
    (router::SID, router::A_DONE, router::LAST), // fused_st_moe_router.rs:307-339
    (moe_gu::SID, moe_gu::A_CODES, moe_gu::LAST), // fused_st_moe_gu.rs:177-191
    (moe_down::SID, moe_down::A_W4, moe_down::LAST), // fused_st_moe_down.rs:143-159
    (moe_shdown::SID, moe_shdown::A_W, moe_shdown::LAST), // fused_st_moe_shdown.rs:292-303, reads :670-673
    (
        combine_mega::SID,
        combine_mega::A_RES,
        combine_mega::DEVICE_HI,
    ), // fused_st_combine_mega.rs:154-161
    (moe_gateup::SID, moe_gateup::A_X, moe_gateup::LAST), // fused_st_moe_gateup.rs:128-140
    (quant_shared::SID, quant_shared::A_X, quant_shared::LAST), // fused_st_quant_shared.rs:213-217, reads :591-595
];

/// Words inside [`DEVICE_READ_SPAN`] that `WRITTEN` does not name: the device
/// reads them, this fill does not write them. Exactly one today, and it is
/// declared exempt where the ledger lives.
pub(crate) const fn unwritten_device_reads() -> usize {
    let mut missing = 0usize;
    let mut r = 0usize;
    while r < DEVICE_READ_SPAN.len() {
        let sid = DEVICE_READ_SPAN[r].0;
        let mut w = DEVICE_READ_SPAN[r].1;
        while w <= DEVICE_READ_SPAN[r].2 {
            let mut i = 0usize;
            let mut written = false;
            while i < WRITTEN.len() {
                written |= WRITTEN[i].0 == sid && WRITTEN[i].1 == w;
                i += 1;
            }
            if !written {
                missing += 1;
            }
            w += 1;
        }
        r += 1;
    }
    missing
}

/// The span geometry, checked at compile time: one row per owned window, ids
/// ascending, each span starting at its window base and ending inside that same
/// window, everything inside the live base band and below the composed pad word.
const fn span_rows_are_windows() -> bool {
    let mut r = 0usize;
    let mut ok = true;
    while r < DEVICE_READ_SPAN.len() {
        let row = DEVICE_READ_SPAN[r];
        let mut i = 0usize;
        let mut owned = false;
        while i < MOE_OWNED_SIDS.len() {
            owned |= MOE_OWNED_SIDS[i] == row.0;
            i += 1;
        }
        ok &= owned;
        ok &= row.0 < S_MAX_BASE;
        ok &= row.1 == row.0 * ARG_STRIDE;
        ok &= row.2 >= row.1;
        ok &= row.2 < (row.0 + 1) * ARG_STRIDE;
        ok &= row.2 < MOE_COMPOSED_HI;
        ok &= r == 0usize || row.0 > DEVICE_READ_SPAN[r - 1].0;
        r += 1;
    }
    ok
}

const _: () = assert!(DEVICE_READ_SPAN.len() == MOE_OWNED_SIDS.len());
const _: () = assert!(
    span_rows_are_windows(),
    "the MoE span map is not a per-window tiling: a row names a window this module does not \
     own, starts somewhere other than its base, reaches past its own ARG_STRIDE window, or \
     touches the composed pad word"
);
const _: () = assert!(
    unwritten_device_reads() == 1,
    "the MoE ports read exactly one word this fill does not write — SID 32 `combine_mega::A_RESFP` \
     (2053), the WE-F2 bank, exempt in fused_args.rs's BASE_POINTER_EXEMPTIONS. A second one is \
     an unledgered device read that the composed launch replays as whatever the base build left."
);
const _: () = assert!(
    combine_mega::DEVICE_HI == combine_mega::LAST + 1
        && combine_mega::A_RESFP == combine_mega::BASE + 5,
    "SID 32 is the ONE window whose device span ends exactly one word past what the fill writes"
);
const _: () = assert!(
    router::A_ASC < D_BASE * ARG_STRIDE
        && combine_mega::DEVICE_HI < D_BASE * ARG_STRIDE
        && quant_shared::A_K < D_BASE * ARG_STRIDE,
    "no MoE port read reaches the unallocated reserve [S_MAX*64, D_BASE*64) or the drafter band"
);

// ---------------------------------------------------------------------------
// Operands: plain u64 device addresses + scalars. No stream, no engine.
// ---------------------------------------------------------------------------

/// The layer-varying MoE weights that a layer-blind slot can only hold one of.
///
/// Constructed from a host copy of the fused `wt` table by
/// [`moe_layer_weights_from_wt`], i.e. from exactly the entries `build_mega`
/// publishes per layer, so a slot's value is `wt[l*84 + MG_W_*]` for `l = 0`
/// and the per-layer route (`cx.wt`) needs no host change at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeLayerWeights {
    /// `cm.gate_w[l]`          = `wt[l*84 + MG_W_ROUTER(12)]`
    pub gate_w: u64,
    /// `cm.sh_gate[l]`          = `wt[l*84 + MG_W_SHG_W(13)]`
    pub sh_gate: u64,
    /// `cm.sh_gate_s[l]`        = `wt[l*84 + MG_W_SHG_S(14)]`
    pub sh_gate_s: u64,
    /// `cm.sh_up[l]`            = `wt[l*84 + MG_W_SHU_W(15)]`
    pub sh_up: u64,
    /// `cm.sh_up_s[l]`          = `wt[l*84 + MG_W_SHU_S(16)]`
    pub sh_up_s: u64,
    /// `cm.sh_down[l]`          = `wt[l*84 + MG_W_SHD_W(17)]` — slot 1664
    pub sh_down: u64,
    /// `cm.sh_down_s[l]`        = `wt[l*84 + MG_W_SHD_S(18)]` — slot 1665
    pub sh_down_s: u64,
    /// `cm.sh_gate_scalar[l]`   = `wt[l*84 + MG_W_SHSCALAR(19)]`
    pub sh_gate_scalar: u64,
    /// `cm.tier_codes[l*3+2]`   = `wt[l*84 + MG_W_T2C(24)]`  — slot 1152
    pub t2_codes: u64,
    /// `cm.tier_scales[l*3+2]`  = `wt[l*84 + MG_W_T2S(25)]`  — slot 1153
    pub t2_scales: u64,
    /// `cm.tier_wscale[l*3+2]`  = `wt[l*84 + MG_W_WS2(28)]`  — slot 1158
    pub t2_wscale: u64,
}

/// Every device address and scalar the seven MoE windows need, as `u64`s.
///
/// Grouped in the order the stages consume them. `Default` (all zeros) is the
/// "nothing installed" state that [`MoeFusedOperands::validate`] rejects; the
/// pure fill itself never validates, so a test can drive it with a hand-made
/// value set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeFusedOperands {
    // ---- step buffers (layer-invariant) ----
    /// `d_cur` f32[HIDDEN]: router `A_X` (1031), gateup `A_X` (2240),
    /// quant `A_X` (2304).
    pub cur: u64,
    /// `d_attn_out` f32[HIDDEN]: down `A_FINAL_OUT` (1162) and the combine's
    /// `A_BLOCK_OUT` (2049).
    pub attn_out: u64,
    /// `d_res_hc` f32[4*HIDDEN]: combine `A_RES` (2048) and `A_OUT` (2051) —
    /// the wired host passes the SAME address twice, so both slots must agree.
    pub res_hc: u64,
    /// `d_inject` f32[4]: combine `A_INJECT` (2050).
    pub inject: u64,
    // ---- router / top-10 ----
    /// `d_router_logits` f32[512]: gateup output (2241), router input (1045).
    pub router_logits: u64,
    /// `d_slot` i32[10]: router 1032, GU 1091, down 1154.
    pub slot_map: u64,
    /// `d_rweights` f32[10]: router 1033, down 1157.
    pub rweights: u64,
    /// `mu_el` i32[512] — union index bank, router 1037.
    pub mu_el: u64,
    /// `mu_mo` i32[513] — router 1038.
    pub mu_mo: u64,
    /// `mu_ms` i32[10*t] — router 1039.
    pub mu_ms: u64,
    /// `mu_nk` i32[1] — router 1040.
    pub mu_nk: u64,
    /// `mu_go` i32[512] — router 1041.
    pub mu_go: u64,
    /// `mu_gc` i32[10*t] — router 1042.
    pub mu_gc: u64,
    /// `mu_gs` i32[16*10*t] — router 1043.
    pub mu_gs: u64,
    /// `mu_ng` i32[1] — router 1044.
    pub mu_ng: u64,
    // ---- activation quant pair (written by [A2] / stage 36, read by GU) ----
    /// `d_a4` u8 act codes: router 1046, GU 1092, quant 2305.
    pub a4: u64,
    /// `d_asc` u8 act scales: router 1047, GU 1093, quant 2306.
    pub asc: u64,
    /// `d_a4_down` u8: GU 1097, down 1155.
    pub a4_down: u64,
    /// `d_asc_down` u8: GU 1098, down 1156.
    pub asc_down: u64,
    // ---- expert split-K scratch ----
    /// `d_gate_k1` f32: GU `A_OUTG` (1094).
    pub gate_k1: u64,
    /// `d_up_k1` f32: GU `A_OUTU` (1095).
    pub up_k1: u64,
    /// `d_down_k1` f32: down `A_DOWN16` (1161).
    pub down_k1: u64,
    /// `d_moe_m` f32[10*640]: GU `A_MOUT` (1096).
    pub moe_m: u64,
    /// `d_moe_nctr` u64[]: GU 1099 AND down 1163 — the same allocation, never
    /// reset; their bucket ranges (0..1584 / 1600..1744) are disjoint.
    pub moe_nctr: u64,
    // ---- shared expert ----
    /// `d_sh_m` f32[640]: gateup `A_SH_OUT` (2245), shdown `A_X` (1666).
    pub sh_m: u64,
    /// `d_sh_out` f32[HIDDEN]: shdown `A_OUT` (1667), down `A_SH_OUT` (1159).
    /// The wired node 30 produces it; stage 26 is the missing port.
    pub sh_out: u64,
    /// `d_moe_g` f32 scalar: gateup `A_SCALAR_OUT` (2244), down 1160.
    pub moe_g: u64,
    // ---- device pointer banks (48*3 entries, allocated by the orchestrator) ----
    /// `u64[144]` of `cm.tier_codes[j]`: GU `A_CODES` (1088), indexed `l*3`, `l*3+1`.
    pub tier_codes: u64,
    /// `u64[144]` of `cm.tier_scales[j]`: GU `A_SCALES` (1089).
    pub tier_scales: u64,
    /// `u64[144]` of `cm.tier_wscale[j]`: GU `A_WSC` (1090).
    pub tier_wscale: u64,
    // ---- layer-blind weight slots (see `MoeLayerWeights`) ----
    /// The layer-0 row: feeds the three inert down slots (1152/1153/1158), the
    /// inert router gate_w slot (1030) and the derived shdown pair (1664/1665).
    pub wt_l0: MoeLayerWeights,
    // ---- grid-barrier counters (router 1024/1025/1026) ----
    /// The same `done` base `fused_decode` is launched with.
    pub done: u64,
    /// The same `grp` base.
    pub grp: u64,
    /// The same `epoch` base.
    pub epoch: u64,
    // ---- profile scalars ----
    /// `model.moe_splits.0` — GU `A_SPK` (1102). Must be 8.
    pub ks_gu: u64,
    /// `model.moe_splits.1` — down `A_SPLIT_K` (1166). Must be 4.
    pub ks_down: u64,
    /// `10 * t` with decode `t = 1` — router `A_NSEL` (1036), quant
    /// `A_M_BLOCKS` (2307). Must be 10.
    pub n_sel: u64,
}

/// [`MoeFusedOperands::validate`]'s error: every problem, named, in one pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeOperandError {
    pub unset: Vec<&'static str>,
    pub bad_profile: Vec<String>,
}

impl std::fmt::Display for MoeOperandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.unset.is_empty() {
            write!(f, "unset operand(s): {}", self.unset.join(", "))?;
        }
        if !self.bad_profile.is_empty() {
            if !self.unset.is_empty() {
                write!(f, "; ")?;
            }
            write!(f, "profile: {}", self.bad_profile.join("; "))?;
        }
        if self.unset.is_empty() && self.bad_profile.is_empty() {
            write!(f, "no operand problem")?;
        }
        Ok(())
    }
}

impl std::error::Error for MoeOperandError {}

impl MoeFusedOperands {
    /// True when the three profile scalars are the frozen `(8, 4)` / `t = 1`
    /// set the ports bake. A different split changes the virtual grid, the
    /// swiglu tail (`while sp < 8`), the reduce (`sp < 4`) and the arrival
    /// gates (`o % 16 == 15`, `o % 40 == 39`), so the stage stops being
    /// bit-identical — this is a hard ABI check, not a preference.
    pub(crate) fn profile_ok(&self) -> bool {
        self.profile_problems().is_empty()
    }

    /// The profile violations, named, without the pointer checks.
    pub(crate) fn profile_problems(&self) -> Vec<String> {
        let mut v = Vec::new();
        if self.ks_gu != MOE_KS_GU {
            v.push(format!(
                "A_SPK(1102) must be {MOE_KS_GU} (moe_splits.0), got {}",
                self.ks_gu
            ));
        }
        if self.ks_down != MOE_KS_DOWN {
            v.push(format!(
                "A_SPLIT_K(1166) must be {MOE_KS_DOWN} (moe_splits.1), got {}",
                self.ks_down
            ));
        }
        if self.n_sel != MOE_NSEL_DECODE {
            v.push(format!(
                "A_NSEL(1036)/A_M_BLOCKS(2307) must be {MOE_NSEL_DECODE} (10*t at t=1), got {}",
                self.n_sel
            ));
        }
        v
    }

    /// Every operand a stage dereferences must be a real address, and the
    /// profile must be the baked one. Call this before filling; the pure fill
    /// deliberately does not (it must stay testable with a hand-made set).
    pub(crate) fn validate(&self) -> Result<(), MoeOperandError> {
        let mut unset: Vec<&'static str> = Vec::new();
        let mut need = |name: &'static str, v: u64| {
            if v == 0 {
                unset.push(name);
            }
        };
        need("cur (d_cur)", self.cur);
        need("attn_out (d_attn_out)", self.attn_out);
        need("res_hc (d_res_hc)", self.res_hc);
        need("inject (d_inject)", self.inject);
        need("router_logits (d_router_logits)", self.router_logits);
        need("slot_map (d_slot)", self.slot_map);
        need("rweights (d_rweights)", self.rweights);
        need("mu_el", self.mu_el);
        need("mu_mo", self.mu_mo);
        need("mu_ms", self.mu_ms);
        need("mu_nk", self.mu_nk);
        need("mu_go", self.mu_go);
        need("mu_gc", self.mu_gc);
        need("mu_gs", self.mu_gs);
        need("mu_ng", self.mu_ng);
        need("a4 (d_a4)", self.a4);
        need("asc (d_asc)", self.asc);
        need("a4_down (d_a4_down)", self.a4_down);
        need("asc_down (d_asc_down)", self.asc_down);
        need("gate_k1 (d_gate_k1)", self.gate_k1);
        need("up_k1 (d_up_k1)", self.up_k1);
        need("down_k1 (d_down_k1)", self.down_k1);
        need("moe_m (d_moe_m)", self.moe_m);
        need("moe_nctr (d_moe_nctr)", self.moe_nctr);
        need("sh_m (d_sh_m)", self.sh_m);
        need("sh_out (d_sh_out)", self.sh_out);
        need("moe_g (d_moe_g)", self.moe_g);
        need("tier_codes (d_tier_code_ptrs, u64[144])", self.tier_codes);
        need(
            "tier_scales (d_tier_scale_ptrs, u64[144])",
            self.tier_scales,
        );
        need(
            "tier_wscale (d_tier_wscale_ptrs, u64[144])",
            self.tier_wscale,
        );
        need("done (A_DONE 1024)", self.done);
        need("grp (A_GRP 1025)", self.grp);
        need("epoch (A_EPOCH 1026)", self.epoch);
        // Only the slots some body still reads need a non-zero value: the three
        // inert down/router weight slots are documentation, and shdown's pair is
        // inert too — the landed port takes `cx.wt[l*84 + MG_W_SHD_W(17)/
        // MG_W_SHD_S(18)]` instead of these words (`fused_st_moe_shdown.rs:357-360`,
        // slots marked INERT at `:218-221`).
        need("wt_l0.sh_down (A_W 1664)", self.wt_l0.sh_down);
        need("wt_l0.sh_down_s (A_SC 1665)", self.wt_l0.sh_down_s);

        let bad_profile = self.profile_problems();
        if unset.is_empty() && bad_profile.is_empty() {
            Ok(())
        } else {
            Err(MoeOperandError { unset, bad_profile })
        }
    }

}

// ---------------------------------------------------------------------------
// Window plumbing.
// ---------------------------------------------------------------------------

/// The 64-slot window `sid` owns. The blob is a fixed-size array, so a window
/// can never run past it: `sid < D_MAX` is the only condition, asserted here
/// and proven per window by the const block below.
fn window(blob: &mut [u64; BLOB_U64], sid: usize) -> &mut [u64] {
    debug_assert!(sid < D_MAX, "stage id {sid} is outside 0..{D_MAX}");
    let (win, _) = blob[sid * ARG_STRIDE..].split_at_mut(ARG_STRIDE);
    win
}

/// Write one slot, with the cross-SID invariant checked: `slot / 64 == sid`, so
/// no stage can ever land a value in its neighbour's block.
fn set(blob: &mut [u64; BLOB_U64], sid: usize, slot: usize, v: u64) {
    debug_assert_eq!(
        slot / ARG_STRIDE,
        sid,
        "slot {slot} does not belong to stage {sid}"
    );
    debug_assert!(
        slot < BLOB_U64,
        "slot {slot} is past the {BLOB_U64}-word blob"
    );
    blob[slot] = v;
}

/// The 64-slot windows this module owns, each checked against its stage id.
const fn window_ok(sid: usize, base: usize, last: usize) -> bool {
    base == sid * ARG_STRIDE && last < base + ARG_STRIDE && last < BLOB_U64 && sid < D_MAX
}
const _: () = assert!(window_ok(router::SID, router::BASE, router::LAST));
const _: () = assert!(window_ok(moe_gu::SID, moe_gu::BASE, moe_gu::LAST));
const _: () = assert!(window_ok(moe_down::SID, moe_down::BASE, moe_down::LAST));
const _: () = assert!(window_ok(
    moe_shdown::SID,
    moe_shdown::BASE,
    moe_shdown::LAST
));
const _: () = assert!(window_ok(
    combine_mega::SID,
    combine_mega::BASE,
    combine_mega::LAST
));
const _: () = assert!(window_ok(
    moe_gateup::SID,
    moe_gateup::BASE,
    moe_gateup::LAST
));
const _: () = assert!(window_ok(
    quant_shared::SID,
    quant_shared::BASE,
    quant_shared::LAST
));

// ---------------------------------------------------------------------------
// The fill.
// ---------------------------------------------------------------------------

/// Fill the MoE half of the host-built `fused_decode` argument blob: the seven
/// windows of stages 16, 17, 18, 26, 32, 35 and 36. Pure: no CUDA, no `unsafe`,
/// no allocation, no I/O, and no read of anything outside `blob` and `ops`.
///
/// Determinism: every owned window is cleared before it is repopulated, so the
/// result depends only on `ops` — rebuilding into a dirty or already-filled
/// blob yields the identical 6144 words. Windows that are not owned are never
/// written, which is what lets the attn/ffn/hc/head/draft builders fill their
/// own halves of the same array in any order.
///
/// The caller must have run [`MoeFusedOperands::validate`] (the builders in
/// group A do); the profile check below is a `debug_assert`, so a wrong
/// `moe_splits` is caught by every test run rather than silently baking a
/// non-bit-identical grid into the blob.
pub(crate) fn fill_fused_args_moe(blob: &mut [u64; BLOB_U64], ops: &MoeFusedOperands) {
    debug_assert!(
        ops.profile_ok(),
        "fused_args_moe: {}",
        ops.profile_problems().join("; ")
    );

    // Deterministic start: clear exactly the windows this module owns.
    let mut i = 0;
    while i < MOE_OWNED_SIDS.len() {
        window(blob, MOE_OWNED_SIDS[i]).fill(0);
        i += 1;
    }

    let w = &ops.wt_l0;

    // ---- S_MOE_ROUTER (16) — [A1] top-10 + [A2] quant + [B]/[C] index ----
    // 1024/1025/1026 are the SAME three counter bases fused_decode is launched
    // with (the stage's two internal boundaries call stage_sync itself), and
    // 1027 is the SAME baked n_bound, so its spin targets cannot desynchronise.
    set(blob, router::SID, router::A_DONE, ops.done);
    set(blob, router::SID, router::A_GRP, ops.grp);
    set(blob, router::SID, router::A_EPOCH, ops.epoch);
    set(blob, router::SID, router::A_NBOUND, FUSED_A_NBOUND_LAUNCH);
    set(blob, router::SID, router::A_KSTAGE, FUSED_A_KSTAGE);
    set(blob, router::SID, router::A_BPL, FUSED_BPL);
    set(blob, router::SID, router::A_GATE_W, w.gate_w);
    set(blob, router::SID, router::A_X, ops.cur);
    set(blob, router::SID, router::A_SLOT_MAP, ops.slot_map);
    set(blob, router::SID, router::A_RW, ops.rweights);
    set(blob, router::SID, router::A_NE, MOE_EXPERTS);
    set(blob, router::SID, router::A_DIM, MOE_HIDDEN);
    set(blob, router::SID, router::A_NSEL, ops.n_sel);
    set(blob, router::SID, router::A_EL, ops.mu_el);
    set(blob, router::SID, router::A_MO, ops.mu_mo);
    set(blob, router::SID, router::A_MS, ops.mu_ms);
    set(blob, router::SID, router::A_NK, ops.mu_nk);
    set(blob, router::SID, router::A_GO, ops.mu_go);
    set(blob, router::SID, router::A_GC, ops.mu_gc);
    set(blob, router::SID, router::A_GS, ops.mu_gs);
    set(blob, router::SID, router::A_NG, ops.mu_ng);
    // [A1]'s input is gateup's output; [A2]'s outputs are GU's act pair.
    set(blob, router::SID, router::A_LOGITS, ops.router_logits);
    set(blob, router::SID, router::A_A4, ops.a4);
    set(blob, router::SID, router::A_ASC, ops.asc);

    // ---- S_MOE_GU (17) — moe_gate_up_swiglu_quant ------------------------
    // Slots 1088/1089/1090 are DEVICE banks the body indexes with l*3 itself,
    // so this window is layer-correct as written once. A_SPK is grid-determining.
    set(blob, moe_gu::SID, moe_gu::A_CODES, ops.tier_codes);
    set(blob, moe_gu::SID, moe_gu::A_SCALES, ops.tier_scales);
    set(blob, moe_gu::SID, moe_gu::A_WSC, ops.tier_wscale);
    set(blob, moe_gu::SID, moe_gu::A_SLOT, ops.slot_map);
    set(blob, moe_gu::SID, moe_gu::A_A4, ops.a4);
    set(blob, moe_gu::SID, moe_gu::A_ASC, ops.asc);
    set(blob, moe_gu::SID, moe_gu::A_OUTG, ops.gate_k1);
    set(blob, moe_gu::SID, moe_gu::A_OUTU, ops.up_k1);
    set(blob, moe_gu::SID, moe_gu::A_MOUT, ops.moe_m);
    set(blob, moe_gu::SID, moe_gu::A_A4D, ops.a4_down);
    set(blob, moe_gu::SID, moe_gu::A_ASCD, ops.asc_down);
    set(blob, moe_gu::SID, moe_gu::A_NCTR, ops.moe_nctr);
    set(blob, moe_gu::SID, moe_gu::A_K, MOE_HIDDEN);
    set(blob, moe_gu::SID, moe_gu::A_N, MOE_SH_N);
    set(blob, moe_gu::SID, moe_gu::A_SPK, ops.ks_gu);

    // ---- S_MOE_DOWN (18) — moe_down_reduce_finalize ----------------------
    // 1152/1153/1158 are INERT (the port resolves the tier-2 trio from
    // cx.wt[l*84 + 24/25/28]); they carry layer 0's row so the window still
    // documents the wired 15-argument order. A_SPLIT_K is grid-determining.
    set(blob, moe_down::SID, moe_down::A_W4, w.t2_codes);
    set(blob, moe_down::SID, moe_down::A_W_SCALE, w.t2_scales);
    set(blob, moe_down::SID, moe_down::A_SLOT_MAP, ops.slot_map);
    set(blob, moe_down::SID, moe_down::A_A4, ops.a4_down);
    set(blob, moe_down::SID, moe_down::A_A_SCALE, ops.asc_down);
    set(blob, moe_down::SID, moe_down::A_RW, ops.rweights);
    set(blob, moe_down::SID, moe_down::A_WSD, w.t2_wscale);
    set(blob, moe_down::SID, moe_down::A_SH_OUT, ops.sh_out);
    set(blob, moe_down::SID, moe_down::A_GATE_SCALAR, ops.moe_g);
    set(blob, moe_down::SID, moe_down::A_DOWN16, ops.down_k1);
    set(blob, moe_down::SID, moe_down::A_FINAL_OUT, ops.attn_out);
    set(blob, moe_down::SID, moe_down::A_NCTR, ops.moe_nctr);
    set(blob, moe_down::SID, moe_down::A_K, MOE_SH_N);
    set(blob, moe_down::SID, moe_down::A_N, MOE_HIDDEN);
    set(blob, moe_down::SID, moe_down::A_SPLIT_K, ops.ks_down);

    // ---- S_MOE_SHDOWN (26) — gemv_nv_row4, shared expert down ------------
    // DERIVED, and slice 9 CONFIRMED it: `fused_st_moe_shdown.rs` now exists and
    // its ARG PLAN (`:102-112`) reproduces this order, which copies the wired
    // call `gemv_nv_row4(cm.sh_down[l], cm.sh_down_s[l], d_sh_m, d_sh_out,
    // 2560, 640)` and `fused_st_out_proj.rs`, which ports the same kernel. The
    // weight pair is layer-blind here for the same reason as down's trio; the
    // body reads `cx.wt[l*84 + 17/18]` instead (`:357-360`), which is why its
    // header marks 1664/1665 INERT (`:218-221`). This stage gets no `b!()` of
    // its own — it is one of the +17 interval's two barrier-free tails
    // (`fused.rs:607`, single close `fused.rs:608`), already inside the
    // 18-call lead-side walk and the 877 subtotal (the launch runs 973).
    set(blob, moe_shdown::SID, moe_shdown::A_W, w.sh_down);
    set(blob, moe_shdown::SID, moe_shdown::A_SC, w.sh_down_s);
    set(blob, moe_shdown::SID, moe_shdown::A_X, ops.sh_m);
    set(blob, moe_shdown::SID, moe_shdown::A_OUT, ops.sh_out);
    set(blob, moe_shdown::SID, moe_shdown::A_M, MOE_HIDDEN);
    set(blob, moe_shdown::SID, moe_shdown::A_K, MOE_SH_N);

    // ---- S_COMBINE_MEGA (32) — hc_combine_kernel, the wired mix -----------
    // Table-free and layer-invariant; `l` is ignored by the body. A_OUT ALIASES
    // A_RES — the host passes `res` twice (residual and out), so writing two
    // different addresses here is the bug, not the option.
    set(blob, combine_mega::SID, combine_mega::A_RES, ops.res_hc);
    set(
        blob,
        combine_mega::SID,
        combine_mega::A_BLOCK_OUT,
        ops.attn_out,
    );
    set(blob, combine_mega::SID, combine_mega::A_INJECT, ops.inject);
    set(blob, combine_mega::SID, combine_mega::A_OUT, ops.res_hc);
    set(blob, combine_mega::SID, combine_mega::A_DIM, MOE_HIDDEN);
    debug_assert_eq!(combine_mega::A_OUT, combine_mega::A_RES + 3);

    // ---- S_MOE_GATEUP (35) — router_sh_gateup ----------------------------
    // Layer-invariant by construction: all six per-layer weights come from
    // cx.wt[l*84 + 12/13/14/15/16/19] (the launch parameter), never a slot.
    set(blob, moe_gateup::SID, moe_gateup::A_X, ops.cur);
    set(blob, moe_gateup::SID, moe_gateup::A_OUT, ops.router_logits);
    set(blob, moe_gateup::SID, moe_gateup::A_M, MOE_EXPERTS);
    set(blob, moe_gateup::SID, moe_gateup::A_K, MOE_HIDDEN);
    set(blob, moe_gateup::SID, moe_gateup::A_SCALAR_OUT, ops.moe_g);
    set(blob, moe_gateup::SID, moe_gateup::A_SH_OUT, ops.sh_m);
    set(blob, moe_gateup::SID, moe_gateup::A_SH_M, MOE_SH_N);

    // ---- S_QUANT_SHARED (36) — quantize_a4_shared ------------------------
    // DERIVED, and slice 10 CONFIRMED it: `fused_st_quant_shared.rs` now exists
    // and its ARG PLAN (`:60-68`) is the five-word producer contract for exactly
    // the wired launch `f_quant_shared(d_cur, d_a4, d_asc, 10, 2560)` at grid
    // (40,1,1) x (4,1,1). It runs with NO barrier — `fused.rs:587-590` calls it
    // as a tail inside the router's +17 interval, whose single close `b!()` is
    // `fused.rs:608` — which is exactly why this stage bills 0 and the lead's
    // per-layer `b!()` walk stays at 18 (`FUSED_BPL`, `fused.rs`
    // `LEAD_B_PER_LAYER`) with `FUSED_N_BOUND` on the 877 subtotal, while the
    // launch itself stays at 973 (`fused_args.rs` mirror): a `b!()` here would
    // add one boundary per layer to the contract, and a stamp/body mismatch is a
    // hang, not a diff (`NBOUND.md` §0). Note that the router's OWN two internal
    // boundaries are not part of this tail's zero bill — they are live and are
    // bridged in the K04 guards. Its two outputs are exactly the router
    // 1046/1047 and GU 1092/1093 operands — one buffer, three spellings of the
    // same address.
    set(blob, quant_shared::SID, quant_shared::A_X, ops.cur);
    set(blob, quant_shared::SID, quant_shared::A_A4, ops.a4);
    set(blob, quant_shared::SID, quant_shared::A_ASC, ops.asc);
    set(blob, quant_shared::SID, quant_shared::A_M_BLOCKS, ops.n_sel);
    set(blob, quant_shared::SID, quant_shared::A_K, MOE_HIDDEN);
}

// ===========================================================================
// W12-G-moe: the `P_MOE_ROUTER` (58) and `P_QUANT_SHARED` (62) prefill
// producers. Words 0..=3 are the orchestrator's bank-2 odometer (the
// `A_DONE_P..A_NBOUND_P` claims) and stay untouched here.
//
// W14-G-PK0 closes this row's GAP on WORD 4. The collision WAVE12 F3 left to
// row H is ruled on this tree: `A_PRE_LAYER_TABLE` is DELETED and blob word
// 3716 is the router's own layer-0 boundary COUNT, owned by this file --
// `fused_args.rs:845` ("the device reads that word as the router's own `P_K0`
// layer-0 boundary count, which `fused_args_moe` claims in its own file") and
// `fused_args.rs:1536-1539` ("this file may not write it ... Row G claims it in
// `fused_args_moe`"). The device consumes it at
// `rustgpu/src/kernels/fused_st_moe_router.rs:1056` (`let k0 = cx.a64(P_K0)`)
// and traps on a 0 there at `:1128`; until this wave nothing published it, so
// the guard compared against 0 and the drift check at `:1147` could never
// fire - C4 with a guard instead of a store. The builder now publishes the
// derived value; `fill_fused_args_router_pre` writes offsets 4..=22 of window
// 58 and 0..=7 of window 62 and nothing else; the tests below pin read-list
// <-> write-list equality against the device `run_pre` bodies.
// ===========================================================================

/// Word 58.4 `p_moe_router::A_K0`: boundaries THIS launch had already retired
/// when layer 0's router interval opened. DERIVED, never typed:
/// `fused_router_k_base(0)` = `fused_k0(0) + 14`, which is embed's 1 lead
/// boundary plus the 14 `bp!()` sites of layer 0's trunk - exactly the walk
/// `prefill_round` runs before it calls the router: `fused.rs:1747` embed,
/// `:1765-1767` attn-tap HC x3, `:1772-1785` the five-boundary branch arm
/// (layer 0 takes the GDN five, since `(0 + 1) % 4 != 0`), `:1789-1790`
/// out-proj + combine, `:1792-1794` ffn-tap HC x3, `:1796` gate-up; the round
/// is entered with `k = 0` (`fused.rs:2556` passes the `k0` argument as 0) and
/// the PLE five land only at `l == 1` (`:1755`), so layer 0 opens the router
/// after 15 boundaries. Both legs share that trunk position, so the prefill
/// origin equals the decode `A_KSTAGE` this file bakes at `:1740`; the pin
/// below holds the equality instead of a literal.
///
/// A property of the PROGRAM, not of the chunk, so the builder publishes it
/// and the seam passes nothing: `PrefillMoeInputs` (`fused_args.rs:3132-3152`)
/// deliberately carries no `k0` field and `native_engine.rs:17978-18000` hands
/// back no such value - a runtime parameter here would be a second staging
/// copy of a constant (F2) and a slot for a half-installed pointer (F3).
pub(crate) const FUSED_A_K0_PRE: u64 =
    1 + crate::fused_profile::PRE_ROUTER_BOUNDARIES_PRE as u64;
const _: () = assert!(
    FUSED_A_K0_PRE == 12
        && FUSED_A_K0_PRE
            == FUSED_A_KSTAGE
                + (if crate::fused_profile::STAGE3_F1_LANDED { 2 } else { 0 })
                + (if crate::fused_profile::STAGE3_F2_LANDED { 1 } else { 0 })
                + (if crate::fused_profile::STAGE7_F1_LANDED { 1 } else { 0 })
                + (if crate::fused_profile::STAGE7_F3F4_LANDED { 2 } else { 0 })
                + (if crate::fused_profile::STAGE7_F5_LANDED { 1 } else { 0 })
                + (if crate::fused_profile::STAGE7_F6_LANDED { 2 } else { 0 })
        && FUSED_A_K0_PRE > 0,
    "the prefill router's odometer origin IS the layer-0 prefill trunk position \
     (1 + PRE_ROUTER_BOUNDARIES_PRE = 12; Stage-3 + Stage-7 flags shrink decode's FUSED_A_KSTAGE only); \
     a 0 (or any value off it) is the never-written-word class the device traps on at \
     `fused_st_moe_router.rs:1128`"
);

/// One field per word of `p_moe_router` that `run_pre` reads and this row
/// owns (offsets 5..=22). Plain `u64` values only (WAVE12 F4): no
/// `&NativeModel`, no stream, no device call - the seam passes the live
/// pointers for the resident 128-row router/union tiles.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MoeRouterPreOperands {
    /// 4: boundaries this launch had retired before layer 0's router interval
    /// opened - the origin of `run_pre`'s one-sided odometer guard
    /// (`k_base < k0 + bpl_pre * l`, `fused_st_moe_router.rs:1147`). A plain
    /// `u64` count, never a pointer: parking an address here is the retired
    /// `A_PRE_LAYER_TABLE` corruption (F3), so the builder bakes the derived
    /// [`FUSED_A_K0_PRE`] rather than taking a call-site value.
    pub k0: u64,
    /// 5: the prefill ladder's per-layer width in this launch; device
    /// traps on 0 (`bpl_pre == 0` in the run_pre refusal).
    pub bpl_pre: u64,
    /// 6: per-row logits base - the buffer `p_moe_gateup::A_OUT` writes.
    pub logits: u64,
    /// 7: f32 between logits rows (device demands == ne).
    pub logits_stride: u64,
    /// 8: per-row top-10 slot base.
    pub slot: u64,
    /// 9: i32 between slot rows (device demands == 10).
    pub slot_stride: u64,
    /// 10: per-row softmax weight base.
    pub rw: u64,
    /// 11: f32 between weight rows (device demands == 10).
    pub rw_stride: u64,
    /// 12: experts per row.
    pub ne: u64,
    /// 13: flattened selections this launch indexes (== 10 * rows).
    pub nsel: u64,
    /// 14: rows (== PRE_W; the masked tail is not a skip).
    pub rows: u64,
    /// 15..=22: the union-arm index sinks (`mu_el/mu_mo/mu_ms/mu_nk/mu_go/
    /// mu_gc/mu_gs/mu_ng`), resident at `10 * PREFILL_CHUNK_MAX` - device
    /// pointers, never counts, billed by the two internal barriers.
    pub expert_list: u64,
    pub memb_off: u64,
    pub memb_slot: u64,
    pub nk: u64,
    pub grp_off: u64,
    pub grp_cnt: u64,
    pub grp_slot: u64,
    pub ng: u64,
    /// 23: Wide-`W` MoE tile M (`32`, `64`, or `128`; `0` = legacy `16`).
    pub tile_bm: u64,
    /// 24: Wide-`W` mode bitmask (bit 0 `wide_hist_tiledesc`, bit 1 `lpt_2tier_sort`, bit 2 `skip_reduce_sh_when_sk1`).
    pub mode_flags: u64,
}

/// Wide-`W` (`1..=PRE_W_MAX`) builder attaching dynamic `rows`, `tile_bm`, and `mode_flags`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_router_pre_wide_operands(
    logits: u64,
    slot: u64,
    rw: u64,
    expert_list: u64,
    memb_off: u64,
    memb_slot: u64,
    nk: u64,
    grp_off: u64,
    grp_cnt: u64,
    grp_slot: u64,
    ng: u64,
    bpl_pre: u64,
    rows: u64,
    tile_bm: u64,
    mode_flags: u64,
) -> MoeRouterPreOperands {
    MoeRouterPreOperands {
        // Word 4 comes from this file, not from a caller: the seam has no
        // odometer-origin input to pass, and 0 is not a legal value there.
        k0: FUSED_A_K0_PRE,
        bpl_pre,
        logits,
        logits_stride: MOE_EXPERTS,
        slot,
        slot_stride: PRE_NSEL_PER_ROW as u64,
        rw,
        rw_stride: PRE_NSEL_PER_ROW as u64,
        ne: MOE_EXPERTS,
        nsel: PRE_NSEL_PER_ROW as u64 * rows,
        rows,
        expert_list,
        memb_off,
        memb_slot,
        nk,
        grp_off,
        grp_cnt,
        grp_slot,
        ng,
        tile_bm,
        mode_flags,
    }
}

impl MoeRouterPreOperands {
    /// Every predicate `fused_st_moe_router::run_pre` traps on, refused
    /// host-side first (WAVE12 F6: refusal over silence). Remedy-free text
    /// (F7): names the word, offers no way out.
    pub(crate) fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("logits (word 58.6)", self.logits),
            ("slot (word 58.8)", self.slot),
            ("rw (word 58.10)", self.rw),
            ("expert_list (word 58.15)", self.expert_list),
            ("memb_off (word 58.16)", self.memb_off),
            ("memb_slot (word 58.17)", self.memb_slot),
            ("nk (word 58.18)", self.nk),
            ("grp_off (word 58.19)", self.grp_off),
            ("grp_cnt (word 58.20)", self.grp_cnt),
            ("grp_slot (word 58.21)", self.grp_slot),
            ("ng (word 58.22)", self.ng),
        ] {
            if v == 0 {
                return Err(format!(
                    "P_MOE_ROUTER operand {name} is null: run_pre dereferences \
                     it in intervals [A1]/[B]/[C] and the launch would read \
                     address 0 behind a boundary that passed"
                ));
            }
        }
        // Word 4, the C4 word this row exists to close. A never-written 0
        // leaves the drift guard unable to fire, which is the silent route F5
        // refuses; the value is a program constant, so it is checked against
        // the derivation rather than against a caller.
        if self.k0 == 0 {
            return Err(
                "P_MOE_ROUTER word 4 (A_K0) is zero: run_pre compares k_base \
                 against k0 + bpl_pre * l (`fused_st_moe_router.rs:1147`), so \
                 a 0 there is a guard that can never trip and the prefill MoE \
                 lane mis-prices its K loop behind a boundary that passed \
                 (C4)"
                    .to_string(),
            );
        }
        // The other direction is the same defect class in reverse: a k0 above
        // the true layer-0 position trips that device guard on a launch that
        // is perfectly in step, i.e. DriverError(719) and a red gate.
        if self.k0 != FUSED_A_K0_PRE {
            return Err(format!(
                "P_MOE_ROUTER word 4 (A_K0) is {} but this program's layer-0 \
                 router interval opens after {} boundaries (`FUSED_A_K0_PRE`, \
                 derived from fused_k0(0) + 14): a k0 off the true position \
                 trips the device guard at `fused_st_moe_router.rs:1147` \
                 either way",
                self.k0, FUSED_A_K0_PRE
            ));
        }
        if self.bpl_pre == 0 {
            return Err(
                "P_MOE_ROUTER word 5 (A_BPL_PRE) is zero: the odometer guard \
                 would aim every internal target at the epoch's own base"
                    .to_string(),
            );
        }
        if self.rows == 0
            || self.rows > PRE_W_MAX as u64
            || self.ne != MOE_EXPERTS
            || self.nsel != PRE_NSEL_PER_ROW as u64 * self.rows
            || self.logits_stride != self.ne
            || self.slot_stride != PRE_NSEL_PER_ROW as u64
            || self.rw_stride != PRE_NSEL_PER_ROW as u64
            || (self.tile_bm != 0
                && self.tile_bm != 32
                && self.tile_bm != 64
                && self.tile_bm != 128)
            || (self.tile_bm == 32 && self.rows > 512)
        {
            return Err(format!(
                "P_MOE_ROUTER geometry drifted from the device width law: \
                 rows {} ne {} nsel {} logits_stride {} slot_stride {} \
                 rw_stride {} tile_bm {}",
                self.rows,
                self.ne,
                self.nsel,
                self.logits_stride,
                self.slot_stride,
                self.rw_stride,
                self.tile_bm
            ));
        }
        Ok(())
    }
}

/// One field per word of `p_quant_shared` that
/// `fused_st_quant_shared::run_pre` reads (offsets 0..=10). Plain-valued
/// (WAVE12 F4).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MoeQuantSharedPreOperands {
    /// 0: f32 row-major hidden input base for this chunk.
    pub x: u64,
    /// 1: elements per row.
    pub k: u64,
    /// 2: stride between input rows.
    pub x_stride: u64,
    /// 3: E4M3 code out base (resident `dense_a8`; optional when `qs_flags & 1 != 0`).
    pub a8: u64,
    /// 4: stride between code rows (`A8_ROW`, the resident row pitch).
    pub a8_stride: u64,
    /// 5: UE8M0/32 scale out base (resident `dense_a8_sc`; optional when `qs_flags & 1 != 0`).
    pub sc: u64,
    /// 6: stride between scale rows (`A8_SC_ROW`).
    pub sc_stride: u64,
    /// 7: rows (`1..=PRE_W_MAX`).
    pub rows: u64,
    /// 8: Wide-`W` 1x token-indexed NVFP4 codes `[W, 40, 32 B]`.
    pub a4_1x: u64,
    /// 9: Wide-`W` 1x token-indexed NVFP4 scales `[W, 40, 4 B]`.
    pub asc_1x: u64,
    /// 10: Wide-`W` flags (bit 0 `tok1x_nvfp4_only` — skip redundant `dense_a8`).
    pub qs_flags: u64,
}

/// Wide-`W` (`1..=PRE_W_MAX`) builder attaching 1x NVFP4 buffers and `qs_flags`.
pub(crate) fn moe_quant_shared_pre_wide_operands(
    x: u64,
    a8: u64,
    a8_sc: u64,
    rows: u64,
    a4_1x: u64,
    asc_1x: u64,
    qs_flags: u64,
) -> MoeQuantSharedPreOperands {
    MoeQuantSharedPreOperands {
        x,
        k: MOE_HIDDEN,
        x_stride: MOE_HIDDEN * 4,
        a8,
        a8_stride: A8_ROW as u64,
        sc: a8_sc,
        sc_stride: A8_SC_ROW as u64,
        rows,
        a4_1x,
        asc_1x,
        qs_flags,
    }
}

impl MoeQuantSharedPreOperands {
    pub(crate) fn validate(&self) -> Result<(), String> {
        let tok1x_only = (self.qs_flags & 1) != 0;
        if self.x == 0 {
            return Err(
                "P_QUANT_SHARED operand x (word 62.0) is null: the barrier-free \
                 quant arm dereferences it for every row"
                    .to_string(),
            );
        }
        if !tok1x_only {
            for (name, v) in [("a8 (word 62.3)", self.a8), ("sc (word 62.5)", self.sc)] {
                if v == 0 {
                    return Err(format!(
                        "P_QUANT_SHARED operand {name} is null: the barrier-free \
                         quant arm dereferences it for every row"
                    ));
                }
            }
        }
        if !self.k.is_multiple_of(32) {
            return Err(format!(
                "P_QUANT_SHARED word 62.1 k {} is not a whole number of the \
                 32-element groups the quant arm tiles by (device trap \
                 fused_st_quant_shared.rs:753)",
                self.k
            ));
        }
        if self.x_stride != self.k * 4
            || (!tok1x_only && (self.a8_stride != self.k || self.sc_stride != self.k / 32))
        {
            return Err(format!(
                "P_QUANT_SHARED stride law broken: k {} with x_stride {} (device \
                 wants k*4 = {}), a8_stride {} (wants k = {}), sc_stride {} \
                 (wants k/32 = {}) — cite for cite \
                 fused_st_quant_shared.rs:754-756",
                self.k,
                self.x_stride,
                self.k * 4,
                self.a8_stride,
                self.k,
                self.sc_stride,
                self.k / 32
            ));
        }
        if self.k == 0
            || self.x_stride == 0
            || (!tok1x_only && (self.a8_stride == 0 || self.sc_stride == 0))
            || self.rows == 0
            || self.rows > PRE_W_MAX as u64
            || (self.a4_1x != 0 && (self.a4_1x & 15) != 0)
            || (self.asc_1x != 0 && (self.asc_1x & 3) != 0)
        {
            return Err(format!(
                "P_QUANT_SHARED geometry drifted: k {} x_stride {} a8_stride \
                 {} sc_stride {} rows {}",
                self.k, self.x_stride, self.a8_stride, self.sc_stride, self.rows
            ));
        }
        Ok(())
    }
}

/// Publish `P_MOE_ROUTER` offsets 4..=24 of the prefill band. Writes exactly
/// the 21 words this row owns (`A_K0..=A_MODE_FLAGS`). Only offsets 0..=3, the
/// orchestrator's bank-2/bank-6 odometer, are left as they were found.
pub(crate) fn fill_fused_args_router_pre(blob: &mut [u64; BLOB_U64], o: &MoeRouterPreOperands) {
    if let Err(e) = o.validate() {
        panic!("{e}");
    }
    blob[p_moe_router::A_K0] = o.k0;
    blob[p_moe_router::A_BPL_PRE] = o.bpl_pre;
    blob[p_moe_router::A_LOGITS] = o.logits;
    blob[p_moe_router::A_LOGITS_STRIDE] = o.logits_stride;
    blob[p_moe_router::A_SLOT] = o.slot;
    blob[p_moe_router::A_SLOT_STRIDE] = o.slot_stride;
    blob[p_moe_router::A_RW] = o.rw;
    blob[p_moe_router::A_RW_STRIDE] = o.rw_stride;
    blob[p_moe_router::A_NE] = o.ne;
    blob[p_moe_router::A_NSEL] = o.nsel;
    blob[p_moe_router::A_ROWS] = o.rows;
    blob[p_moe_router::A_EL] = o.expert_list;
    blob[p_moe_router::A_MO] = o.memb_off;
    blob[p_moe_router::A_MS] = o.memb_slot;
    blob[p_moe_router::A_NK] = o.nk;
    blob[p_moe_router::A_GO] = o.grp_off;
    blob[p_moe_router::A_GC] = o.grp_cnt;
    blob[p_moe_router::A_GS] = o.grp_slot;
    blob[p_moe_router::A_NG] = o.ng;
    blob[p_moe_router::A_TILE_BM] = o.tile_bm;
    blob[p_moe_router::A_MODE_FLAGS] = o.mode_flags;
}

/// Publish `P_QUANT_SHARED` offsets 0..=10 - the whole device read-list of
/// `fused_st_quant_shared::run_pre` in this window.
pub(crate) fn fill_fused_args_quant_shared_pre(
    blob: &mut [u64; BLOB_U64],
    o: &MoeQuantSharedPreOperands,
) {
    if let Err(e) = o.validate() {
        panic!("{e}");
    }
    blob[p_quant_shared::A_X] = o.x;
    blob[p_quant_shared::A_K] = o.k;
    blob[p_quant_shared::A_X_STRIDE] = o.x_stride;
    blob[p_quant_shared::A_A8] = o.a8;
    blob[p_quant_shared::A_A8_STRIDE] = o.a8_stride;
    blob[p_quant_shared::A_A8_SC] = o.sc;
    blob[p_quant_shared::A_A8_SC_STRIDE] = o.sc_stride;
    blob[p_quant_shared::A_ROWS] = o.rows;
    blob[p_quant_shared::A_A4_1X] = o.a4_1x;
    blob[p_quant_shared::A_ASC_1X] = o.asc_1x;
    blob[p_quant_shared::A_QS_FLAGS] = o.qs_flags;
}
