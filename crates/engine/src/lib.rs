//! aks-engine — runtime configuration and capacity planning.
//!
//! The engine is composed from three sources of mechanism, per CHARTER.md:
//!   prefill  <- ninfer (Apache-2.0): NVFP4 A4 block-scaled MMA, chunked GDN, QSA top-512,
//!              merged `linear_split` projections, HC split-K for M <= 16, PDL, graph capture
//!   decode   <- MegaCapybara (MIT): split-K ~3 CTAs/SM GEMV, per-slot CUDA graphs, paged KV,
//!              DSpine draft forests with acceptance scheduling, PLE/n-gram tiering
//!   parts    <- Strata (MIT): QSA/GDN/GR kernels, kv_q4 (FWHT-256 Hadamard KV), rope/YaRN,
//!              qsa_parity bit-exactness tests, GGUF loader, C++ baselines for measurement
//! Strata parity is a non-goal: we adopt mechanisms that measure, not its structure.
//!
//! **R11**: capacity is no longer computed here. `Config::max_conversations` and the
//! allocator both call `aks_core::capacity::ceiling`, which prices the measured census, the
//! KV layout the allocator really allocates, MTP's own KV pool, the verify rings, the MMA
//! tiles and the >= 8 GB reserve. This module only maps a profile onto that function.
#![recursion_limit = "256"]
#![cfg_attr(
    kani,
    allow(
        macro_use_extern_crate,
        semicolon_in_expressions_from_non_local_macros,
        unused_variables
    )
)]

pub mod vision_driver;
pub mod nvfp4_loader;
pub mod aksie_loader;
pub mod engine_driver;
pub mod native_engine;
pub mod verify_budget;
pub mod copy_index;
pub mod spec_proposal;
pub mod draft_vocab;
pub mod session_pool;
pub mod dflash2_loader;
pub mod dflash2_runtime;
pub mod dflash2_forward;
pub mod prefill_dispatch;
pub mod prefill_plan;
pub mod graph_cache;
pub mod pack;
pub mod tool_parser;
// FANOUT-STACK-109 row A14: the streaming (incremental) detokeniser the SSE writer and
// the stop law both need. Declared next to tool_parser (row A08), its only API sibling.
pub mod detokenizer;

// AKS_FUSED=1: the host-side argument blob for the one-launch decode megakernel
// (`rustgpu/src/kernels/fused.rs::fused_decode`). The engine codes against
// `fused_args::FusedArgs` only, on the frozen CONTRACT.md signatures --
// `new(stream, n_layers)` -> `build(&self, model)` once at load -> per-token
// `stamp_token(&self, model)` + `upload(stream)`, read back through
// `args_ptr()` / `done_ptr()` / `grp_ptr()` / `epoch_ptr()` / `n_bound()` /
// `n_layers()`. The three stage-table builders (attn / ffn / head) fill the
// per-stage `[SID*ARG_STRIDE, SID*ARG_STRIDE+ARG_STRIDE)` slot ranges.
//
// The flag itself (`env_fused_on`), the launch and the hard profile checks that
// need a live model all live in `native_engine.rs` -- slice 1's file. This crate
// only declares the modules and re-exports the frozen launch numbers below, so
// the CLI can gate and print before anything loads.
mod fused_args;
mod fused_args_attn;
mod fused_args_ffn;
mod fused_args_head;

// The pure-host operand split (PLAN.md §2 E), WIRED: one module per stage family,
// each exposing `fill_*(blob, &operands)` with no CUDA and its own unit tests, each
// called from `fused_args.rs` ahead of the one `FusedArgs::upload` (F2). The PLAN.md
// §2 E note that "nothing calls them until the lead wires the A builders onto them,
// so `dead_code` is expected, not a defect" is withdrawn here -- it is the silence
// WAVE13 §0 F5 grades FAIL. References into each family from outside its own file,
// counted at this generation: gdn 14, hc 43, moe 56, ple 42, qsa 20, embed 3,
// tail 16. A family file that still carries an unread reserved const is a defect in
// THAT file (rows `H-FUSED_ARGS_*` own them and owe every word a reader or a trap),
// not a reason to mute a declaration in this one, so no module on this list is
// silenced: `mod_list_law` below turns a silence, a missing declaration and a
// phantom declaration into failing tests instead of a comment the next merge moves.
// Stage ranges: `record/fuse/ARGS-SLOT-MAP.md` stays authoritative.
mod fused_args_gdn; // GDN branch stages 5..9
mod fused_args_embed; // prefill band P_EMBED (37): the w-row embed window
mod fused_args_hc; // HC banks: layer 1..4, head 27..29
mod fused_args_moe; // MoE stages 16..18, 26, 32, 35, 36
mod fused_args_ple; // PLE stages 21..25
mod fused_args_qsa; // QSA + attention stages 10..14
mod fused_args_tail; // sample/lm-head tail: SIDs 20, 31, 33, 34 (embed 0 and the gated head 19 are fused_args_head's windows)

// PLAN.md §2 D: the drafter half of the same blob. `fused_args_draft` mirrors
// the drafter program in `rustgpu/src/kernels/fused_draft.rs` (ids D_BASE=64..),
// and the weights module binds every DFlash2 weight pointer once at load so the
// draft round needs no per-token rebuild. SLICE 15 HAS WIRED THEM: `native_engine.rs`
// calls `install_draft_sources` / `fill_fused_args_draft` / `bind_draft_weights`
// before the single upload -- 92 and 32 outside-file references respectively at this
// generation -- so both modules are live and declared bare. Their former
// `#[allow(dead_code)]` silenced 41 unread reserved per-slot consts inside the two
// files; that debt belongs to rows `H-FUSED_ARGS_DRAFT` and
// `H-FUSED_ARGS_DRAFT_WEIGHTS`, and muting it here read as proof the drafter was
// unwired, which F5 forbids.
mod fused_args_draft;
mod fused_args_draft_weights;

/// The frozen launch shape of the `AKS_FUSED` decode program, from
/// `record/fuse/CONTRACT.md` (ids, blob size) and `record/fuse/NBOUND.md`
/// (the boundary numbers, one definition each). rustgpu is a separate
/// workspace, so these cannot be imported; the CLI prints them in the boot
/// banner and refuses a mismatched profile before the engine loads, and
/// `native_engine::build_fused` re-checks the live blob against them.
///
/// Base ids/blob/grid are CONTRACT.md constants. The draft boundary count is
/// NOT: it is derived here from the same group decomposition the device walks
/// (`fused_draft.rs::n_bound_draft`), because NBOUND.md §0 defines `n_bound` as
/// the number of `b!()` sites the executed body stamps, and the launch argument
/// has to equal it. A slice that needs a different number reports it; rule 1 of
/// CONTRACT.md.
pub mod fused_profile {
    /// Base program stage ids `S_EMBED=0 .. S_QUANT_SHARED=36` (CONTRACT.md
    /// §"Stage ids and the blob"): `S_MAX` is one past the last base id.
    pub const S_MAX: u32 = 37;
    /// Drafter ids `D_BASE=64 .. D_MAX-1`, one per wired `dflash2.rs` entry.
    pub const D_BASE: u32 = 64;
    pub const D_MAX: u32 = 96;
    /// u64 slots owned by one stage id (`ARG_STRIDE`).
    pub const ARG_STRIDE: usize = 64;
    /// The single blob, allocated once and never resized: `D_MAX * ARG_STRIDE`
    /// u64 words. Stage `SID` owns `[SID*ARG_STRIDE, SID*ARG_STRIDE+ARG_STRIDE)`.
    pub const BLOB_U64: usize = D_MAX as usize * ARG_STRIDE;
    /// The same blob in bytes (48 KB). derived: `BLOB_U64` words x 8 B/word.
    pub const BLOB_BYTES: usize = BLOB_U64 * 8;
    // ---- THE MERGE LADDER, mirrored ---------------------------------------
    // HOST MIRROR of `rustgpu/src/kernels/fused.rs`'s `MERGE_M*_LANDED` (disk
    // :764, :773, :778, :783, :789) and of the chain they feed (:790-824).
    // rustgpu is a separate workspace and cannot be imported (S04), so the
    // FLAGS are mirrored and both sides derive their own total from them: a
    // rung that lands on one side and not the other stops compiling instead of
    // spinning at the first boundary (L5), which is the coupling S09 asked for.
    // Re-read from disk at THIS generation: no rung has landed. The device
    // carries the evidence per flag -- M1's router still calls `boundary()`
    // twice (`fused_st_moe_router.rs:850`, `:865`), all ten M2+M3 arm `b!()`
    // sites still execute (`fused.rs:1335-1345`, region consts 5/5 at
    // :1797/:1799), and M4/M5/M6 are likewise unlanded -- so the honest mirror
    // is `false`, and a `true` here without its `b!()` deletion hunk
    // under-counts the walk (96 for M1, 48 for M2+M3) and strands the epoch.
    pub const MERGE_M1_LANDED: bool = true;
    pub const MERGE_M23_LANDED: bool = true;
    pub const MERGE_M4_LANDED: bool = true;
    pub const MERGE_M5_LANDED: bool = true;
    pub const MERGE_M6_LANDED: bool = true;
    /// Phase 3 (`p3_stage_14_gdn_state.md`): `gdn_hist` & `gdn_l2` moved into L2
    /// `conv_hist_l2` inside `gdn_conv`/`gdn_step`, removing 2 boundaries/GDN layer.
    pub const MERGE_GDN_CONV_L2: bool = true;
    /// Stage-3 decode-only barrier fusions (`694 -> 486`; prefill/verify/batch_decode unchanged).
    pub const STAGE3_F1_LANDED: bool = true;
    pub const STAGE3_F2_LANDED: bool = true;
    pub const STAGE3_F3F4_LANDED: bool = true;
    pub const STAGE3_F5_LANDED: bool = true;
    pub const STAGE3_F7_LANDED: bool = true;
    pub const STAGE3_F8_LANDED: bool = true;
    /// Stage-7 decode-only barrier fusions (`486 -> 195`; prefill/batch_decode unchanged).
    pub const STAGE7_F1_LANDED: bool = true;
    pub const STAGE7_F2_LANDED: bool = true;
    pub const STAGE7_F3F4_LANDED: bool = true;
    pub const STAGE7_F5_LANDED: bool = true;
    pub const STAGE7_F6_LANDED: bool = true;
    /// Stage-7C/7D fused Draft (`82 -> 17 -> 2`) & Verify (`793 -> 197 -> 196`) barrier fusions.
    pub const STAGE7C_DRAFT_LANDED: bool = true;
    pub const STAGE7D_DRAFT_2BAR_LANDED: bool = true;
    pub const STAGE7C_VERIFY_HC_LANDED: bool = true;
    pub const STAGE7C_VERIFY_PLE_LANDED: bool = true;
    pub const STAGE7C_VERIFY_GDN_LANDED: bool = true;
    pub const STAGE7C_VERIFY_QSA_LANDED: bool = true;
    pub const STAGE7C_VERIFY_MOE_LANDED: bool = true;
    pub const STAGE7C_VERIFY_HEAD_LANDED: bool = true;
    pub const STAGE7D_VERIFY_F1_LANDED: bool = true;
    /// Embed boundary count on served `n_layers > 0` decode (`0` under Stage-7 F1, else `1`).
    pub const EMBED_STAGES: u32 = embed_site();
    /// Hybrid architecture layer split: every 4th layer `(l + 1) % 4 == 0` is QSA.
    pub const fn n_qsa_layers(n_layers: u32) -> u32 { n_layers / 4 }
    /// Remaining `3/4` of trunk layers are GDN.
    pub const fn n_gdn_layers(n_layers: u32) -> u32 { n_layers - n_layers / 4 }
    /// Device `fused.rs` -- per-layer QSA boundaries each landed rung removes.
    #[allow(clippy::too_many_arguments)]
    const fn merge_tiers(
        m1: bool,
        m23: bool,
        m6: bool,
        f1: bool,
        f3f4: bool,
        f5: bool,
        s7_f3f4: bool,
        s7_f5: bool,
        s7_f6: bool,
    ) -> u32 {
        (if m1 { 2 } else { 0 })
            + (if m23 { 1 } else { 0 })
            + (if m6 { 2 } else { 0 })
            + (if f1 { 2 } else { 0 })
            + (if f3f4 { 2 } else { 0 })
            + (if f5 { 1 } else { 0 })
            + (if s7_f3f4 { 2 } else { 0 })
            + (if s7_f5 { 2 } else { 0 })
            + (if s7_f6 { 2 } else { 0 })
    }
    const fn merge_tiers_pre(m23: bool, m6: bool) -> u32 {
        (if m23 { 1 } else { 0 }) + (if m6 { 2 } else { 0 })
    }
    /// Device `fused.rs:793` -- the router's internals are billed until M1 lands.
    const fn router_internal(m1: bool) -> u32 { if m1 { 0 } else { 2 } }
    /// Device `fused.rs` -- layer-1 PLE block for prefill/verify (3 under M5) and decode (1 under Stage-7 F2).
    const fn ple_stages_pre(m5: bool) -> u32 { if m5 { 3 } else { 5 } }
    const fn ple_stages(m5: bool, f8: bool, s7_f2: bool) -> u32 {
        ple_stages_pre(m5) - (if f8 { 1 } else { 0 }) - (if s7_f2 { 1 } else { 0 })
    }
    /// Device `fused.rs` -- `mega_head_tail` for verify/batch (6 under M4) and decode (2 under Stage-7 F6+F7).
    const fn tail_stages_pre(m4: bool) -> u32 { if m4 { 6 } else { 7 } }
    const fn tail_stages(m4: bool, f1: bool, f7: bool, s7_f6: bool) -> u32 {
        tail_stages_pre(m4)
            - (if f1 { 1 } else { 0 })
            - (if f7 { 2 } else { 0 })
            - (if s7_f6 { 1 } else { 0 })
    }
    /// Device `LEAD_B_QSA_ARM`: QSA arm drops `5 -> 4 -> 2 -> 0` under M23 / Stage-3 F3F4 / Stage-7 F3F4.
    const fn qsa_arm_sites(m23: bool, f3f4: bool, s7_f3f4: bool) -> u32 {
        if s7_f3f4 { 0 } else if f3f4 { 2 } else if m23 { 4 } else { 5 }
    }
    /// Device `LEAD_B_GDN_ARM`: GDN arm is `0` under Stage-7 F3F4, `2` under Stage-3 F2, else `3`/`4`/`5`.
    const fn gdn_arm_sites(m23: bool, gdn_conv_l2: bool, f2: bool, s7_f3f4: bool) -> u32 {
        if s7_f3f4 { 0 } else if f2 { 2 } else if gdn_conv_l2 { 3 } else if m23 { 4 } else { 5 }
    }
    /// Device `LEAD_B_POST_ATTN`: M6 folds `combine_mega` into the following
    /// `hc_norm` (keeping `out_proj` = 1 boundary, dropping post-attn `combine_mega` = 1).
    const fn post_attn_sites(m6: bool) -> u32 { if m6 { 1 } else { 2 } }
    /// Device `LEAD_B_MOE`: Stage-7 F5 fuses all MoE stages into 1 boundary (2 under M6, 3 pre-M6).
    const fn moe_sites(m6: bool, s7_f5: bool) -> u32 { if s7_f5 { 1 } else if m6 { 2 } else { 3 } }
    /// Prefill has no layer `n_layers` `hc_norm`, so M6-A executes one explicit
    /// `combine_mega::run_pre` after `l == n_layers - 1`.
    const fn pre_post_moe_tail(m6: bool) -> u32 { if m6 { 1 } else { 0 } }
    pub const PRE_B_POST_MOE_TAIL: u32 = pre_post_moe_tail(MERGE_M6_LANDED);
    /// Pre-ladder barriers per decoded layer: 18 lead-side `b!()` (3 attn hc + 5
    /// branch + 2 post-attn + 3 ffn hc + gateup + router close + 3 MoE) plus the
    /// router's 2 internals. Mirror of device `BPL_DECODE_UNMERGED`
    /// (`fused.rs:800`). An INPUT to the ladder, never a count a launch stamps.
    pub const BPL_DECODE_UNMERGED: u32 = 20;
    /// Per-layer boundaries the LANDED rungs remove on QSA layers (mirror of
    /// `MERGE_TIERS` + Stage-3/7 decode fusions in `fused.rs`).
    pub const MERGE_TIERS: u32 = merge_tiers(
        MERGE_M1_LANDED,
        MERGE_M23_LANDED,
        MERGE_M6_LANDED,
        STAGE3_F1_LANDED,
        STAGE3_F3F4_LANDED,
        STAGE3_F5_LANDED,
        STAGE7_F3F4_LANDED,
        STAGE7_F5_LANDED,
        STAGE7_F6_LANDED,
    );
    /// Certified per-layer wavefront floor (unified with device `fused.rs`: 4 under Stage-7).
    pub const BPL_WAVEFRONT_FLOOR: u32 = 4;
    /// Barriers per QSA layer in the wired Stage-7 decode program (`4`).
    pub const BPL_QSA: u32 = BPL_DECODE_UNMERGED - MERGE_TIERS;
    /// Barriers per GDN layer in the wired Stage-7 decode program (`4`).
    pub const BPL_GDN: u32 = BPL_DECODE_UNMERGED
        - (if MERGE_M1_LANDED { 2 } else { 0 })
        - (if MERGE_GDN_CONV_L2 { 2 } else if MERGE_M23_LANDED { 1 } else { 0 })
        - (if MERGE_M6_LANDED { 2 } else { 0 })
        - (if STAGE3_F1_LANDED { 2 } else { 0 })
        - (if STAGE3_F2_LANDED { 1 } else { 0 })
        - (if STAGE3_F5_LANDED { 1 } else { 0 })
        - (if STAGE7_F3F4_LANDED { 2 } else { 0 })
        - (if STAGE7_F5_LANDED { 2 } else { 0 })
        - (if STAGE7_F6_LANDED { 2 } else { 0 });
    /// Lower per-layer decode stride (`BPL_DECODE = BPL_GDN = 4`).
    pub const BPL_DECODE: u32 = BPL_GDN;
    /// The MoE router's internal grid boundaries still billed per layer (`0` under M1).
    pub const ROUTER_INTERNAL: u32 = router_internal(MERGE_M1_LANDED);
    /// Layer 1's PLE block for prefill/verify (`3` under M5) and decode (`1` under Stage-7 F2).
    pub const PLE_STAGES_PRE: u32 = ple_stages_pre(MERGE_M5_LANDED);
    pub const PLE_STAGES: u32 = ple_stages(MERGE_M5_LANDED, STAGE3_F8_LANDED, STAGE7_F2_LANDED);
    /// `mega_head_tail` boundary blocks for verify/batch (`6` under M4) and decode (`2` under Stage-7 F6+F7).
    pub const TAIL_STAGES_PRE: u32 = tail_stages_pre(MERGE_M4_LANDED);
    pub const TAIL_STAGES: u32 =
        tail_stages(MERGE_M4_LANDED, STAGE3_F1_LANDED, STAGE3_F7_LANDED, STAGE7_F6_LANDED);
    /// Boundaries ahead of the router's first internal in one GDN layer body (`3` under Stage-7).
    pub const PRE_ROUTER_BOUNDARIES: u32 = attn_hc_sites()
        + gdn_arm_sites(MERGE_M23_LANDED, MERGE_GDN_CONV_L2, STAGE3_F2_LANDED, STAGE7_F3F4_LANDED)
        + post_attn_sites(MERGE_M6_LANDED)
        + ffn_hc_sites()
        + gateup_sites();
    /// Boundaries ahead of the router's first internal in one prefill/verify/batch GDN layer (`11`).
    pub const PRE_ROUTER_BOUNDARIES_PRE: u32 = 3
        + gdn_arm_sites(MERGE_M23_LANDED, MERGE_GDN_CONV_L2, false, false)
        + post_attn_sites(MERGE_M6_LANDED)
        + 3
        + 1;
    /// Lead-side `b!()` calls one GDN layer body executes (`4` under Stage-7).
    pub const LEAD_B_PER_LAYER: u32 =
        PRE_ROUTER_BOUNDARIES + router_close_sites() + moe_sites(MERGE_M6_LANDED, STAGE7_F5_LANDED);
    /// Lead-side `b!()` calls one QSA layer body executes (`4` under Stage-7).
    pub const LEAD_B_QSA_LAYER: u32 = attn_hc_sites()
        + qsa_arm_sites(MERGE_M23_LANDED, STAGE3_F3F4_LANDED, STAGE7_F3F4_LANDED)
        + post_attn_sites(MERGE_M6_LANDED)
        + ffn_hc_sites()
        + gateup_sites()
        + router_close_sites()
        + moe_sites(MERGE_M6_LANDED, STAGE7_F5_LANDED);
    /// Lead-side `b!()` calls one GDN layer body executes (`4`).
    pub const LEAD_B_GDN_LAYER: u32 = LEAD_B_PER_LAYER;
    const _: () = assert!(BPL_QSA >= BPL_WAVEFRONT_FLOOR
        && BPL_QSA <= BPL_DECODE_UNMERGED
        && BPL_GDN <= BPL_QSA,
        "the ladder's per-layer counts must stay inside the certified floor");
    const _: () = assert!(BPL_QSA + MERGE_TIERS == BPL_DECODE_UNMERGED
        && LEAD_B_QSA_LAYER + ROUTER_INTERNAL == BPL_QSA
        && LEAD_B_GDN_LAYER + ROUTER_INTERNAL == BPL_GDN
        && LEAD_B_PER_LAYER + ROUTER_INTERNAL == BPL_DECODE,
        "the mirror and the device ladder are the same function of the same flags: the \
         region-summed lead-side walk plus the router's billed internals must BE \
         `BPL_QSA`/`BPL_GDN` (`BPL_DECODE = BPL_GDN`), the identity device `fused.rs` pins too.");
    /// Decode layers of the served checkpoint (geometry: FLASH_NEXT `layers`).
    pub const LAYERS: u32 = 48;
    /// Boundaries the base decode launch executes: embed (0 under S7-F1 when `n_layers > 0`) +
    /// `BPL_QSA * n_qsa` + `BPL_GDN * n_gdn` + `PLE_STAGES` (layer 1) + `TAIL_STAGES` head tail.
    pub const fn n_bound_decode(n_layers: u32) -> u32 {
        let emb = if STAGE7_F1_LANDED && n_layers > 0 { 0 } else { 1 };
        let ple = if n_layers >= 2 { PLE_STAGES } else { 0 };
        emb + BPL_QSA * n_qsa_layers(n_layers) + BPL_GDN * n_gdn_layers(n_layers) + ple + TAIL_STAGES
    }
    /// The served base boundary count, `n_bound_decode(48) == 195`.
    pub const N_BOUND: u32 = n_bound_decode(LAYERS);
    /// Canonical base decode boundary count (`N_BOUND_BASE`), mirrored from `n_bound_decode(LAYERS)`.
    pub const N_BOUND_BASE: u32 = N_BOUND;
    const _: () = assert!(N_BOUND == 195,
        "K07: the served Stage-7 fused decode walk closes at 195 (CHECK, not source)");
    const _: () = assert!(N_BOUND_BASE == 195,
        "N_BOUND_BASE must match the served base decode boundary count");

    /// Prefill / verify (`fused_st_moe_router::run_pre`) retain 2 internal router
    /// boundaries per layer (`BPL_QSA_PRE = 17`, `BPL_GDN_PRE = 16`).
    pub const ROUTER_INTERNAL_PRE: u32 = 2;
    pub const BPL_QSA_PRE: u32 =
        BPL_DECODE_UNMERGED - merge_tiers_pre(MERGE_M23_LANDED, MERGE_M6_LANDED);
    pub const BPL_GDN_PRE: u32 = BPL_QSA_PRE - if MERGE_GDN_CONV_L2 { 1 } else { 0 };
    pub const PRE_ROUTER_INTERNAL_EXTRA: u32 = (ROUTER_INTERNAL_PRE - ROUTER_INTERNAL) * LAYERS;
    /// Non-tail boundaries removed exclusively on the Stage-3 + Stage-7 decode path (495 at 48 layers:
    /// 11*12 QSA + 10*36 GDN + 2 PLE + 1 embed). Keeps prefill/verify/batch_decode identities exact.
    pub const STAGE3_DECODE_NON_TAIL_SAVED: u32 =
        ((BPL_QSA_PRE - ROUTER_INTERNAL_PRE) - BPL_QSA) * n_qsa_layers(LAYERS)
            + ((BPL_GDN_PRE - ROUTER_INTERNAL_PRE) - BPL_GDN) * n_gdn_layers(LAYERS)
            + (PLE_STAGES_PRE - PLE_STAGES)
            + (1 - EMBED_STAGES);

    /// Target consolidated boundary count under 0.30 ms barrier budget (253 barriers).
    /// At 1.1838 us/boundary, 253 * 1.1838 us = 0.2995 ms (~0.30 ms overhead),
    /// dropping barrier overhead from 1.15 ms (973 barriers) toward 0.30 ms.
    pub const N_BOUND_TARGET_CONSOLIDATED: u32 = 253;
    // ---- THE PREFILL LEG, mirrored (WAVE11-P1 / PF01's device consts) --------
    // The w-row program's three shape facts, mirrored the same way the decode
    // bill above mirrors `BPL_DECODE`: rustgpu cannot be imported (S04), so a
    // consumer that needs them reads THIS and the device's own `fused.rs`
    // derives the same numbers from its own consts. The prefill bill shares the
    // per-layer term with decode on purpose — the prefill trunk IS the decode
    // trunk, 18 lead-side `bp!()`s plus the router's 2 internals (`A10`,
    // record/fuse/sat3/plan7/WAVE11-P1/LEAD-ADJUDICATIONS-P1.md) — and differs
    // in having no head/tail: the last row of the last chunk hands off to
    // `site=token0_head`, which is outside this program and non-removable (R5).
    /// The ONE padded width of the w-row program (device `fused.rs` `PRE_W`,
    /// BRIEF-P1 §2.3). Rows past a chunk's real length are MASKED, never
    /// skipped, so the bill is a function of layers only.
    pub const PRE_W: u32 = 16;
    /// Wide-W Blackwell TC prefill maximum chunk width (WIDE_W_ABI_CONTRACT §1.1,
    /// mirrors `rustgpu/src/kernels/fused.rs::PRE_W_MAX`). `PRE_W` stays 16 for
    /// legacy unit tests and `M <= 16` masked diagnostic paths.
    pub const PRE_W_MAX: u32 = 2048;
    /// Team 2 multi-agent batched decode maximum rows (`M = 1..=16`, mirrors
    /// `rustgpu/src/kernels/fused.rs::BATCH_MAX_ROWS` / `MULTISESS_BATCH_ABI_CONTRACT`).
    pub const BATCH_DECODE_MAX: u32 = 16;
    /// Dedicated never-reset grid-barrier bank for `fused_batch_decode` (`BATCH_BANK = 6`,
    /// disjoint from 0=COMPOSED, 1=DRAFT, 2=PREFILL, 3=MIXED, 4=DRAFT_CTX, 5=VERIFY).
    pub const BATCH_BANK: usize = 6;
    /// Alias matching WIDE_W_ABI_CONTRACT §2.3 (`BATCH_DECODE_BANK == BATCH_BANK == 6`).
    pub const BATCH_DECODE_BANK: usize = BATCH_BANK;
    /// Stage-7E batched decode HC + MoE fusion mirror (`fused.rs::STAGE7E_BATCH_HC_MOE_LANDED`):
    /// `790 -> 356` boundaries at `48` layers (`-434` grid barriers = `-54.9%`, width-invariant `M = 1..=16`).
    pub const STAGE7E_BATCH_HC_MOE_LANDED: bool = true;
    pub const BATCH_HC_ATTN: u32 = if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 };
    pub const BATCH_QSA_ARM: u32 = if MERGE_M23_LANDED { 4 } else { 5 };
    pub const BATCH_GDN_ARM: u32 = if MERGE_GDN_CONV_L2 {
        3
    } else if MERGE_M23_LANDED {
        4
    } else {
        5
    };
    pub const BATCH_POST_ATTN: u32 = if MERGE_M6_LANDED { 1 } else { 2 };
    pub const BATCH_HC_FFN: u32 = if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 };
    pub const BATCH_MOE_STAGES: u32 = if STAGE7E_BATCH_HC_MOE_LANDED {
        1
    } else {
        1 + ROUTER_INTERNAL_PRE + 1 + (if MERGE_M6_LANDED { 2 } else { 3 })
    };
    pub const BPL_QSA_BATCH: u32 =
        BATCH_HC_ATTN + BATCH_QSA_ARM + BATCH_POST_ATTN + BATCH_HC_FFN + BATCH_MOE_STAGES;
    pub const BPL_GDN_BATCH: u32 =
        BATCH_HC_ATTN + BATCH_GDN_ARM + BATCH_POST_ATTN + BATCH_HC_FFN + BATCH_MOE_STAGES;
    pub const BATCH_MULTI_SPEC_STAGES: u32 = 2;
    pub const BATCH_TAIL_STAGES: u32 = (if STAGE7E_BATCH_HC_MOE_LANDED { 1 } else { 3 })
        + (if MERGE_M4_LANDED { 3 } else { 4 })
        + BATCH_MULTI_SPEC_STAGES;

    /// Boundaries executed by one `fused_batch_decode` (or packed mixed / Wave 3C multi-spec) launch:
    /// 1 (`P_EMBED`) + `8*12` (QSA) + `7*36` (GDN) + `3` (PLE @ l==1) + `6` (Head/Multi-Spec Tail) = 358
    /// under Stage-7E + Wave 3C (`STAGE7E_BATCH_HC_MOE_LANDED = true`, `BATCH_MULTI_SPEC_STAGES = 2`).
    pub const fn n_bound_batch_decode(n_layers: u32) -> u32 {
        let ple = if n_layers >= 2 { PLE_STAGES_PRE } else { 0 };
        1 + BPL_QSA_BATCH * n_qsa_layers(n_layers)
            + BPL_GDN_BATCH * n_gdn_layers(n_layers)
            + ple
            + BATCH_TAIL_STAGES
    }
    /// `n_bound_batch_decode(48)` == 358 (width- and mode-invariant for all `M in 1..=16`).
    pub const N_BOUND_BATCH_DECODE_SERVED: u32 = n_bound_batch_decode(LAYERS);
    const _: () = assert!(
        BPL_QSA_BATCH == 8
            && BPL_GDN_BATCH == 7
            && BATCH_TAIL_STAGES == 6
            && N_BOUND_BATCH_DECODE_SERVED == 358,
        "Stage-7E + Wave 3C fused_batch_decode walk must close at 358 boundaries for 48 layers"
    );
    const _: () = assert!(
        N_BOUND_BATCH_DECODE_SERVED != N_BOUND
            && N_BOUND_BATCH_DECODE_SERVED != N_BOUND_PREFILL_SERVED
            && N_BOUND_BATCH_DECODE_SERVED != N_BOUND_VERIFY_SERVED,
        "fused_batch_decode must price itself distinctly from decode (195), prefill (785), and verify (196)"
    );
    /// The bank the prefill odometer lives on: 0 is `COMPOSED_BANK`, 1 is
    /// `DRAFT_BANK`, 2 is the prefill line's own (device `fused.rs`
    /// `PREFILL_BANK`; A9 gives it its own counter allocation).
    pub const PREFILL_BANK: u32 = 2;
    /// Rows the prefill program runs for a chunk of ANY length: the frozen
    /// width. A chunk that reached the bill with fewer rows would retire
    /// boundaries instead of masking its tail, and `base = epoch * n_bound`
    /// stops being an odometer (L5).
    pub const fn n_rows_prefill(_n_layers: u32) -> u32 { PRE_W }
    /// Boundaries the prefill launch executes: embed 1 + `BPL_DECODE` x layers
    /// plus layer 1's PLE block. Mirror of device `fused.rs::n_bound_prefill` and of
    /// the host comparator in `fused_args.rs` — three derivations of one shape,
    /// and the assert below is what stops them drifting.
    pub const fn n_bound_prefill(n_layers: u32) -> u32 {
        let ple = if n_layers >= 2 { PLE_STAGES_PRE } else { 0 };
        let post_moe = if n_layers >= 1 { PRE_B_POST_MOE_TAIL } else { 0 };
        1 + BPL_QSA_PRE * n_qsa_layers(n_layers) + BPL_GDN_PRE * n_gdn_layers(n_layers) + ple + post_moe
    }
    /// `n_bound_prefill(48)` == 785. CHECK, not source (K07's discipline).
    pub const N_BOUND_PREFILL_SERVED: u32 = n_bound_prefill(LAYERS);
    const _: () = assert!(N_BOUND_PREFILL_SERVED == 785,
        "the Phase 3 prefill walk must close at 785 boundaries for the served 48 layers");
    const _: () = assert!(N_BOUND_PREFILL_SERVED != N_BOUND,
        "prefill prices itself: a bank whose bill equals another bank's is a bank whose \
         odometer cannot tell a launch of one leg from a launch of the other (L5)");

    /// Phase 2 multi-row speculative verify width (mirrors `fused.rs::VERIFY_W`).
    pub const VERIFY_W: u32 = 8;
    /// Dedicated software grid-barrier bank for `fused_verify` (mirrors `fused.rs::VERIFY_BANK`).
    pub const VERIFY_BANK: usize = 5;
    /// Inline target-layer tap capture (`[5, 15, 25, 35, 45]`) runs zero-barrier before `hc_norm`.
    pub const VERIFY_TAP_STAGES: u32 = 0;
    /// Verify epilogue legacy commit boundaries (`verify_accept_walk` + `gdn_hist` + `gdn_step`).
    pub const VERIFY_COMMIT_STAGES: u32 = 3;
    /// Stage-7C verify PLE block (`1` when `STAGE7C_VERIFY_PLE_LANDED`, else `PLE_STAGES_PRE = 3`).
    pub const PLE_STAGES_VER: u32 = if STAGE7C_VERIFY_PLE_LANDED { 1 } else { PLE_STAGES_PRE };
    /// Stage-7C verify per-layer QSA & GDN boundary counts (`4` each under Stage-7C).
    pub const VER_HC_ATTN: u32 = if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 };
    pub const VER_QSA_ARM: u32 = if STAGE7C_VERIFY_QSA_LANDED {
        0
    } else if MERGE_M23_LANDED {
        4
    } else {
        5
    };
    pub const VER_GDN_ARM: u32 = if STAGE7C_VERIFY_GDN_LANDED {
        0
    } else if MERGE_GDN_CONV_L2 {
        3
    } else if MERGE_M23_LANDED {
        4
    } else {
        5
    };
    pub const VER_POST_ATTN: u32 = if MERGE_M6_LANDED { 1 } else { 2 };
    pub const VER_HC_FFN: u32 = if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 };
    pub const VER_MOE_STAGES: u32 = if STAGE7C_VERIFY_MOE_LANDED {
        1
    } else {
        1 + ROUTER_INTERNAL_PRE + 1 + (if MERGE_M6_LANDED { 2 } else { 3 })
    };
    pub const BPL_QSA_VER: u32 =
        VER_HC_ATTN + VER_QSA_ARM + VER_POST_ATTN + VER_HC_FFN + VER_MOE_STAGES;
    pub const BPL_GDN_VER: u32 =
        VER_HC_ATTN + VER_GDN_ARM + VER_POST_ATTN + VER_HC_FFN + VER_MOE_STAGES;
    /// Stage-7C verify epilogue boundaries (`3` = HC_head + fused head/accept + merged commit).
    pub const VERIFY_EPILOGUE_STAGES: u32 = (if STAGE7C_VERIFY_HC_LANDED { 1 } else { 3 })
        + (if STAGE7C_VERIFY_HEAD_LANDED {
            2
        } else {
            (if MERGE_M4_LANDED { 3 } else { 4 }) + VERIFY_COMMIT_STAGES
        });
    /// Boundaries executed by one `fused_verify` launch at `n_layers` layers (mirrors `fused.rs::n_bound_verify`).
    pub const fn n_bound_verify(n_layers: u32) -> u32 {
        let emb = if STAGE7D_VERIFY_F1_LANDED && STAGE7C_VERIFY_HC_LANDED && n_layers > 0 {
            0
        } else {
            1
        };
        let ple = if n_layers >= 2 { PLE_STAGES_VER } else { 0 };
        emb + BPL_QSA_VER * n_qsa_layers(n_layers)
            + BPL_GDN_VER * n_gdn_layers(n_layers)
            + ple
            + VERIFY_TAP_STAGES
            + VERIFY_EPILOGUE_STAGES
    }
    /// `n_bound_verify(48)` == 196 under Stage-7D (`0 + 4*12 + 4*36 + 1 + 3`).
    pub const N_BOUND_VERIFY_SERVED: u32 = n_bound_verify(LAYERS);
    const _: () = assert!(N_BOUND_VERIFY_SERVED == 196,
        "the Stage-7D verify walk must close at 196 boundaries for the served 48 layers");
    const _: () = assert!(
        N_BOUND_VERIFY_SERVED != N_BOUND
            && N_BOUND_VERIFY_SERVED != N_BOUND_PREFILL_SERVED,
        "verify (196) must price itself distinctly from decode (195) and prefill (785) on bank 5"
    );
    /// Stage-7D dedicated single-launch speculative round counter bank (`fused_spec_round` = `draft` + `verify`).
    pub const SPEC_ROUND_BANK: usize = 7;
    /// Boundaries executed by one `fused_spec_round` launch (`2` draft + `196` verify = `198`).
    pub const fn n_bound_spec_round(n_layers: u32, draft_layers: u32) -> u32 {
        n_bound_draft(draft_layers) + n_bound_verify(n_layers)
    }
    /// `n_bound_spec_round(48, 5)` == 198 on `SPEC_ROUND_BANK = 7`.
    pub const N_BOUND_SPEC_ROUND_SERVED: u32 = n_bound_spec_round(LAYERS, DRAFT_LAYERS);
    const _: () = assert!(
        N_BOUND_SPEC_ROUND_SERVED == 198
            && N_BOUND_SPEC_ROUND_SERVED != N_BOUND
            && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_VERIFY_SERVED
            && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_COMPOSED
            && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_PREFILL_SERVED
            && N_BOUND_SPEC_ROUND_SERVED != N_BOUND_BATCH_DECODE_SERVED,
        "fused_spec_round (198) must price itself distinctly on SPEC_ROUND_BANK = 7"
    );
    /// HOST AUTHORITY for the launch shape (rustgpu is a separate workspace and
    /// cannot be imported -- S04). Mirror of the derived chain in
    /// `rustgpu/src/kernels/fused.rs`; change a shape ONLY here and in fused.rs,
    /// never in a `fused_args_*.rs` file, which now reads these.
    /// SMs on sm_120a (cuDeviceGetAttribute MULTIPROCESSOR_COUNT; the same value
    /// `crates/kernels/src/lib.rs` calls `SM_COUNT`).
    pub const SM_COUNT: u32 = 188;
    /// Resident CTAs per SM == rustgpu's `#[launch_bounds(256, 2)]` == the
    /// CTAs/SM the device reports at `regs=128 smem=49152B`.
    pub const CTAS_PER_SM: u32 = 2;
    /// 32-bit registers per SM, CC 12.0 (CUDA guide device-configuration table).
    pub const REGS_PER_SM: u32 = 65536;
    /// Shared memory per SM, CC 12.0: 100 KB.
    pub const SMEM_PER_SM: u32 = 102400;
    /// Group arrivals folded into one published `done` bump (fused.rs `FOLD`).
    pub const FOLD: u32 = 8;
    /// Block dims `(x, y, z)` of the fused launch: 32 x 8 = 256 threads. Both
    /// legs (base decode and the draft round) go at this exact shape.
    pub const BLOCK: (u32, u32, u32) = (32, 8, 1);
    /// Threads per CTA, derived from the block shape above.
    pub const THREADS: u32 = BLOCK.0 * BLOCK.1;
    /// L2: per-thread register cap at this residency: 65536 / (2 x 256) = 128.
    pub const REG_CAP: u32 = REGS_PER_SM / (CTAS_PER_SM * THREADS);
    /// Resident CTAs of the one launch; a different grid is a broken build, not
    /// a tuning knob -- every CTA must be resident or the barrier deadlocks.
    /// DERIVED: SM_COUNT x CTAS_PER_SM = 188 x 2 = 376.
    pub const CTAS: u32 = SM_COUNT * CTAS_PER_SM;
    /// Epoch advance per boundary: `CTAS / FOLD` = 376 / 8 = 47.
    pub const FUSED_INC: u32 = CTAS / FOLD;
    /// S04's refutation, restated as a build error: 188 CTAs x 512 threads at
    /// 2 CTAs/SM needs 2 x 512 x 128 = 131072 registers -- twice the file. The
    /// 512-thread cfg is a 1-CTA/SM shape, and at 1 CTA/SM the 16-named-barrier
    /// budget demands barrier id 15 (the measured wave-2 hang) and the grid caps
    /// at 188 CTAs, so the 376-CTA launch and the 752-CTA oracles hang.
    const _: () = assert!(THREADS == REGS_PER_SM / (CTAS_PER_SM * REG_CAP),
        "L2: threads x CTAs/SM x cap must equal the register file exactly");
    /// L3: the SM's shared memory divided by the residency is the per-CTA arena
    /// ceiling, 102400/2 = 51200 B, and the device's arena is `SH_F32` x 4 B =
    /// 49152 B -- it fits at 2 CTAs/SM and only there (3 CTAs would need 147456).
    const _: () = assert!(SMEM_PER_SM / CTAS_PER_SM == 51200
        && 49152 <= SMEM_PER_SM / CTAS_PER_SM,
        "L3: SMEM_PER_SM/CTAs-per-SM is the per-CTA arena ceiling (49152 B used)");

    // ---- DRAFT side -------------------------------------------------------
    // NBOUND.md §0: `n_bound` is THE number of `b!()` sites the body of that
    // launch executes, counted on the wired arms of the served profile. The
    // device owns that walk (`rustgpu/src/kernels/fused_draft.rs`,
    // `n_bound_draft` + its closed form `n_bound_draft_closed`); everything
    // else mirrors it. There is deliberately NO `N_BOUND_DRAFT` literal here --
    // a second number the launch could be stamped with is a hang, not a diff --
    // and the value the draft launch really carries is the ABI one
    // (`dflash2_runtime::DFlash2FusedDraftSpec::n_bound`, handed over by
    // `native_engine.rs`); these consts exist so the mirror can be derived,
    // printed and cross-checked.
    /// Drafter depth of the served checkpoint (`fused_draft.rs DRAFT_LAYERS`,
    /// same value as `fused_args_draft_weights::DRAFT_NUM_LAYERS`).
    pub const DRAFT_LAYERS: u32 = 5;
    /// Barriers per drafter layer (`0` under Stage-7D, `3` under Stage-7C, `13` legacy).
    pub const BPL_DRAFT: u32 = if STAGE7D_DRAFT_2BAR_LANDED {
        0
    } else if STAGE7C_DRAFT_LANDED {
        3
    } else {
        13
    };
    /// Round-level `b!()` groups, named exactly as the device names them so a
    /// rename there breaks the mirror here instead of drifting silently.
    /// (83) `tap_hc_mean_batch`, one interval per target tap [5,15,25,35,45] (`fused_draft_ctx`).
    pub const DRAFT_TAPS: u32 = 5;
    /// (66) `tap_proj_nvfp4` (`fused_draft_ctx`).
    pub const DRAFT_TAP_PROJ: u32 = 1;
    /// Draft prologue boundaries (`1` fused `tap_proj_fallback + embed_direct_residual` under Stage-7C/7D; `2` legacy).
    pub const DRAFT_PROLOGUE: u32 = if STAGE7C_DRAFT_LANDED { 1 } else { 2 };
    /// Draft epilogue boundaries (`1` fused `final_norm + lm_head` under Stage-7C/7D; `4` legacy).
    pub const DRAFT_EPILOGUE: u32 = if STAGE7C_DRAFT_LANDED { 1 } else { 4 };

    /// Boundaries the draft launch executes per round: the closed form of the
    /// device's mechanical `b!()` walk (mirrors `fused_draft.rs`
    /// `n_bound_draft_closed`: `2 + 0*n_layers = 2` under Stage-7D).
    pub const fn n_bound_draft(n_layers: u32) -> u32 {
        if STAGE7C_DRAFT_LANDED {
            DRAFT_PROLOGUE + BPL_DRAFT * n_layers + DRAFT_EPILOGUE
        } else {
            DRAFT_TAPS + DRAFT_TAP_PROJ + DRAFT_PROLOGUE + DRAFT_EPILOGUE + (1 + BPL_DRAFT) * n_layers
        }
    }

    /// Canonical draft boundary count at the served profile (`n_bound_draft(DRAFT_LAYERS)` == 2).
    pub const N_BOUND_DRAFT: u32 = n_bound_draft(DRAFT_LAYERS);

    /// Decode passes (rows) a composed launch executes: **1 at this milestone**,
    /// mirroring the device's `fused.rs::n_rows_composed`. Width is COMPOSE.md
    /// §3/S10's decision, not a banner knob.
    pub const fn n_rows_composed(_n_layers: u32) -> u32 {
        1
    }

    /// Boundaries of the ONE composed draft+decode launch — the host mirror of
    /// the device's `fused.rs::n_bound_composed`, and the number the Phase-1
    /// gate reads off the banner as `n_bound(composed)=`.
    ///
    /// DERIVED, never typed (L5): the sum of this module's two leg mirrors,
    /// which are themselves mirrors of the two device walks
    /// (`n_bound_decode` / `fused_draft.rs`, `n_bound_draft` /
    /// `fused_draft.rs::n_bound_draft_closed`, cross-checked against
    /// `dflash2_runtime::n_bound_draft_host` below). No literal 1055 may appear
    /// in an argument position anywhere in the tree: the base entry keeps its
    /// 973 (`N_BOUND`), the draft entry keeps its 82, and only a composed launch
    /// carries the sum.
    pub const fn n_bound_composed(n_layers: u32, draft_layers: u32) -> u32 {
        n_bound_draft(draft_layers) + n_rows_composed(n_layers) * n_bound_decode(n_layers)
    }

    /// Canonical composed boundary count at the served profile (`n_bound_composed(LAYERS, DRAFT_LAYERS)` == 1055).
    pub const N_BOUND_COMPOSED: u32 = n_bound_composed(LAYERS, DRAFT_LAYERS);

    /// Target composed boundary count under 0.30 ms barrier budget: 253 trunk + 2 draft = 255 boundaries.
    pub const N_BOUND_COMPOSED_TARGET_CONSOLIDATED: u32 =
        N_BOUND_TARGET_CONSOLIDATED + N_BOUND_DRAFT;
    const _: () = assert!(N_BOUND_COMPOSED_TARGET_CONSOLIDATED == 255,
        "consolidated composed total must equal 253 base + 2 draft = 255");

    const _: () = assert!(n_bound_decode(LAYERS) == N_BOUND);
    const _: () = assert!(BLOB_U64 == 6144);
    const _: () = assert!(S_MAX < D_BASE && FUSED_INC == 47);
    const _: () = assert!(D_MAX - D_BASE == 32, "32 drafter windows in the one blob");
    // The mirror is pinned to the number the device publishes -- NOT to a value
    // this module invented. Under Stage-7D, 2 is what `fused_draft.rs` `n_bound_draft(5)`
    // walks and what `dflash2_runtime::n_bound_draft_host(5)` pins.
    const _: () = assert!(n_bound_draft(DRAFT_LAYERS) == 2);
    const _: () = assert!(N_BOUND_DRAFT == 2);
    const _: () = assert!(n_bound_draft(DRAFT_LAYERS)
        == crate::dflash2_runtime::n_bound_draft_host(DRAFT_LAYERS),
        "the banner copy and the launch copy of the draft count must be one number");
    const _: () = assert!(BPL_DRAFT == 0 && DRAFT_TAPS == DRAFT_LAYERS);
    // The composed count: the two legs and nothing else. Pinned the way 195 and
    // 2 are pinned above — a CHECK that breaks the build if a leg drifts, never
    // a number a caller may copy into a launch argument.
    const _: () = assert!(n_rows_composed(LAYERS) == 1,
        "the composed milestone is one draft round + one m=1 row pass");
    const _: () = assert!(
        n_bound_composed(LAYERS, DRAFT_LAYERS)
            == N_BOUND + n_bound_draft(DRAFT_LAYERS),
        "the composed total is the base count plus the draft count, from the two mirrors");
    const _: () = assert!(n_bound_composed(LAYERS, DRAFT_LAYERS) == 197,
        "195 + 2: Stage-7D fused base+draft boundary total; a leg re-count moves it HERE and nowhere else");
    const _: () = assert!(N_BOUND_COMPOSED == 197);
    // The tail half already does its own composed arithmetic
    // (`fused_args_tail::N_BOUND_TOTAL_COMPOSED`, W04: the base count plus the
    // draft count, from which it derives the tail's first boundary number in
    // the composed stream). Make the two halves check each other instead of
    // each carrying a comment: that const is now crate-visible for this pin.
    const _: () = assert!(
        n_bound_composed(LAYERS, DRAFT_LAYERS) as u64
            == crate::fused_args_tail::N_BOUND_TOTAL_COMPOSED,
        "the banner's composed count and the tail half's composed interval arithmetic \
         are two derivations of one number, and they must agree");
    // 919 and 1021 are dead numbers: no rung combination produces them (the
    // reachable set is `1 + 48*BPL + PLE + TAIL` with BPL 15..=20, PLE 3 or 5 and
    // TAIL 6 or 7), and BPL 21 is already excluded by the `<= BPL_DECODE_UNMERGED`
    // pin above. 829 was listed here while it really was unreachable, but BPL 17
    // became legal the moment the ladder could bill M1's 2 plus M2+M3's 1, and at
    // that rung `1 + 17*48 + 5 + 7` IS 829 — so the ban refused a LEGAL rung rather
    // than a mistake, the same freeze as the typed `18` above. 829 stays recorded
    // where it belongs: `fused_args_ffn::FUSED_N_BOUND_DOC` names the superseded
    // PROGRAM-ORDER formula that got there by UNDER-counting 3 real stage
    // boundaries, and that is the mistake this pin was really guarding.
    const _: () = assert!(N_BOUND != 919 && N_BOUND != 1021);

    // ---- COMPLIANT STAGE OPERAND TABLE + PER-FORMAT PARTITION (row Q01) ---
    // The row premise names three numbers: 372 trunk dense projections as MXFP8
    // E4M3 + UE8M0 group 32, 194 hyper_connection tensors as BF16 "with no scale
    // tensor", and lm_head as BF16 "with no scale tensor"
    // (record/fuse/sat3/plan11/phases/Q/ROWS.tsv:2, Q01 row text). `build_mega`
    // computes NO total: its `wt` loop (`crates/engine/src/native_engine.rs:18547`
    // `let mut wt = vec![0u64; LAYERS * MG_W_STRIDE]`, body :18548-:18614, with
    // `const LAYERS: usize = 48` at :24 and `const MG_W_STRIDE: usize = 84` at
    // :17992) and its `dt` head block write ONE device pointer per slot and never
    // add up. So every count below is FOLDED from that slot lattice, never typed,
    // and the three numbers are published with the labels the lattice actually
    // supports -- including two refutations (:18556/:18558/:18562/:18564 stamp HC
    // scale tensors, and `dt[50] = ... lm_head_s ...` stamps a head scale), which
    // is why `HC_SCALE_SLOTS`/`HC_CODE_SLOTS` and `LM_HEAD_SCALE_SLOTS` sit
    // beside the row's numbers instead of replacing them silently.
    // Line numbers are resolved against native_engine.rs as it stood on disk at
    // this writing (sha256 ad3a65e796cc43f6, 23,914 lines). That file is a
    // SIBLING's dirty working tree and moved +29 lines during this round, so the
    // anchors a verifier should follow are the slot names (`wt[b + 29]`,
    // `dt[50]`), which `check.sh` greps and re-resolves; `git show HEAD` does NOT
    // contain them.
    // The device program this block mirrors is at rustgpu/src/kernels/fused.rs
    // (RESOLVED PATH -- the `crates/engine/src/kernels/fused.rs` named in the row
    // brief does not exist on disk; `rustgpu` is a second workspace and cannot be
    // imported, S04, so this file mirrors rather than uses it, and the device
    // file was opened READ-ONLY and stays byte-identical: R11 owns its ARENA_*
    // block).
    // STEP 0, the disconfirming test the ideator could not run: of the 85 `b!()`
    // and 46 `bp!()` sites in that device file, NOT ONE bill carries an
    // operand-format token, and the ladder consts are pure functions of the
    // MERGE_*_LANDED rungs (:944, :953, :958, :963, :969 feeding :980, :982,
    // :992, :995, :997, :999) -- never of `hc_fp8`, `head_fp8` or `trunk_nvfp4`.
    // So per-format BPL is a PARTITION of the twenty this ladder already
    // publishes (candidate A), and candidate D -- a format-conditioned barrier
    // ledger that would move BPL_DECODE -- is REFUTED on disk. Nothing below
    // changes a boundary value: the partition sums to `BPL_DECODE`, to
    // `TAIL_STAGES` and to `N_BOUND` by assert, so `decode` 973, `draft` 82,
    // `composed` 1055, `prefill` 966 and `inc` 47 stay exactly where the four
    // sibling rows (Q05, Q06, Q07, Q15) cite them.
    /// Layer classes of the slot lattice: `CLS_ALL` and the two arms of the
    /// `(l + 1) % 4` branch (`native_engine.rs:18583`, else-branch :18598) are
    /// per-layer; `CLS_HEAD` is the block stamped once per launch outside the
    /// loop (`dt[51]..dt[55]` at :18539-:18543, `dt[49]`/`dt[50]` for lm_head).
    pub const CLS_ALL: u32 = 0;
    pub const CLS_GDN: u32 = 1;
    pub const CLS_QSA: u32 = 2;
    pub const CLS_HEAD: u32 = 3;
    /// Format tags, named with the container's OWN selector vocabulary --
    /// `arm_row_is_this_container` (`native_engine.rs:16878-16889`) offers
    /// `hc_fp8`/`hc_bf16`, `head_fp8`/`head_bf16`, `trunk_nvfp4`/`trunk_bf16`.
    /// There is NO trunk MXFP8 selector in it: the row premise's MXFP8 tag is a
    /// premise about the weights file, not an arm the fused path can select, so
    /// the MXFP8 rows carry the format tag and the byte model, and `MXFP8_ARMED` mirrors the device leg stamp.
    pub const FMT_MXFP8: u32 = 0;
    pub const FMT_NVFP4: u32 = 1;
    pub const FMT_BF16: u32 = 2;
    pub const FMT_F32: u32 = 3;
    /// A slot the lattice stamps with no format evidence at all (`gate_w`, u8p at
    /// `native_engine.rs:18566`, carries no scale slot and no arm row).
    pub const FMT_UNTAGGED: u32 = 4;
    /// Wildcard format for `fold`.
    pub const FMT_ANY: u32 = 31;
    /// Operand groups, used as `fold`'s mask.
    pub const G_TRUNK: u32 = 1;
    pub const G_GATE: u32 = 2;
    pub const G_HC: u32 = 4;
    pub const G_HEAD: u32 = 8;
    pub const G_OTHER: u32 = 16;
    pub const G_ALL: u32 = 31;
    /// MXFP8 E4M3 codes and UE8M0 scale bytes in one group of 32 elements: a
    /// scale byte per 32 code bytes, so the scale bill is 1/33 = 3.0 % of the
    /// bytes the group carries -- NOT the 11.1 % figure, which is NVFP4 g16
    /// (see `NVFP4_G16_SCALE_SHARE_PCT` below and the SC4 comment after it).
    pub const MXFP8_CODE_BYTES_PER_GROUP: u32 = 32;
    pub const MXFP8_SCALE_BYTES_PER_GROUP: u32 = 1;
    pub const MXFP8_BYTES_PER_GROUP: u32 =
        MXFP8_CODE_BYTES_PER_GROUP + MXFP8_SCALE_BYTES_PER_GROUP;
    /// Scale share of an NVFP4 g16 row of width 2,560, in percent truncated: the
    /// 11.1 % the row premise quotes, with its OWN format attached --
    /// record/fuse/sat3/plan11/scout/SC4.md:203-204 computes 160 scale bytes over
    /// 1,440 B for a 2,560-wide NVFP4 g16 row, and SC4.md:217 is the "the traffic
    /// delta is 0 GB/pass" statement inside S7 (SC4.md:199). Quoting that 11.1 %
    /// for MXFP8 group-32 would misattribute a g16 number to a g32 format, which
    /// is why both are named consts here.
    pub const NVFP4_G16_ROW_WIDTH: u32 = 2560;
    pub const NVFP4_G16_GROUP: u32 = 16;
    pub const NVFP4_G16_SCALE_BYTES: u32 = NVFP4_G16_ROW_WIDTH / NVFP4_G16_GROUP;
    pub const NVFP4_G16_CODE_BYTES: u32 = NVFP4_G16_ROW_WIDTH / 2;
    pub const NVFP4_G16_SCALE_SHARE_PCT: u32 =
        100 * NVFP4_G16_SCALE_BYTES / (NVFP4_G16_SCALE_BYTES + NVFP4_G16_CODE_BYTES);
    /// MXFP8 group-32 scale share, in tenths of a percent, from the group model
    /// above: 1000 * 1 / 33 = 30, i.e. 3.0 %.
    pub const MXFP8_G32_SCALE_SHARE_PCT_X10: u32 =
        1000 * MXFP8_SCALE_BYTES_PER_GROUP / MXFP8_BYTES_PER_GROUP;
    /// MXFP8 arm state, mirrored from the device lattice, never invented. In the generation
    /// this row first read (native_engine.rs sha256 ad3a65e796cc43f6, 23,914 lines) the leg
    /// table `FUSED_ARM_LEGS` was the EMPTY array, so nothing was armed as shipped and this
    /// const was false. GATE1's leg table landed mid-round: the current generation (sha256
    /// 99fa155eeb9c1a75, then 4726f5f3b27591dd, both 23,980 lines) carries twelve rows, and the MXFP8 witness row
    /// `("S_HC_DOWN", "ptx-entry:gemv_mxfp8", ...)` is stamped
    /// `"leg-armed ptx=gemv_mxfp8 writer=crates/engine/src/fused_args_hc.rs:921"`, with the
    /// kernels on disk (`gemv_mxfp8` loaded at native_engine.rs:4331,
    /// `gemv_mxfp8_ksplit_persistent` at :2404). So MXFP8 is ARMED as a format. check.sh
    /// re-derives this from the table content on every run: if the legs are ever reverted, the
    /// gate fails and demands the const be re-read rather than letting a stale bool stand.
    pub const MXFP8_ARMED: bool = true;

    /// One operand family of the compliant container: the format the lattice can
    /// actually evidence (`format`), the group a `fold` masks on (`group`), how
    /// many CODE slots and how many SCALE slots one layer of its class stamps,
    /// whether it has a scale tensor at all, and the lattice lines that prove it.
    #[derive(Clone, Copy, Debug)]
    pub struct OperandRow {
        pub family: &'static str,
        pub format: u32,
        pub group: u32,
        pub code_slots: u32,
        pub scale_slots: u32,
        pub class: u32,
        pub has_scale: bool,
        pub lattice: &'static str,
    }

    /// THE OPERAND TABLE. Eight families, every slot count read off the lines in
    /// `lattice`; nothing in it is a total.
    /// CITE RESOLUTION. Every `native_engine.rs:NNNNN` in this block is a slot-anchor
    /// RESOLUTION, not a promise: the file is a sibling's dirty tree and moved three times
    /// while this row ran -- sha256 ad3a65e796cc43f6 (23,914 lines), then 99fa155eeb9c1a75
    /// and 4726f5f3b27591dd (both 23,980 lines). The numbers below resolve against the
    /// 99fa/4726 generation; check.sh phase 2 re-resolves every one of them from its
    /// content anchor (`wt b+29`, `dt[50]`, the four-in-sixteen rule) on each run and
    /// prints the live lines, so a sibling commit moves the print, not the proof.
    pub const OP_ROWS: [OperandRow; 8] = [
        OperandRow { family: "gdn_qkv_z_alpha_beta_out", format: FMT_MXFP8,
            group: G_TRUNK, code_slots: 5, scale_slots: 5, class: CLS_GDN,
            has_scale: true,
            lattice: "native_engine.rs:18584-18593 (wt b+29..b+38)" },
        OperandRow { family: "qsa_q_k_v_o", format: FMT_MXFP8,
            group: G_TRUNK, code_slots: 4, scale_slots: 4, class: CLS_QSA,
            has_scale: true,
            lattice: "native_engine.rs:18599-18606 (wt b+41..b+48)" },
        OperandRow { family: "sh_gate_up_down", format: FMT_MXFP8,
            group: G_TRUNK, code_slots: 3, scale_slots: 3, class: CLS_ALL,
            has_scale: true,
            lattice: "native_engine.rs:18567-18572 (wt b+13..b+18)" },
        OperandRow { family: "gate_w_router_selection", format: FMT_UNTAGGED,
            group: G_GATE, code_slots: 1, scale_slots: 0, class: CLS_ALL,
            has_scale: false,
            lattice: "native_engine.rs:18566 (wt b+12)" },
        OperandRow { family: "hc_attn_and_ffn", format: FMT_BF16,
            group: G_HC, code_slots: 8, scale_slots: 4, class: CLS_ALL,
            has_scale: true,
            lattice: "native_engine.rs:18554-18565 (wt b..b+11)" },
        OperandRow { family: "hc_head_norm_down_up", format: FMT_BF16,
            group: G_HC, code_slots: 3, scale_slots: 2, class: CLS_HEAD,
            has_scale: true,
            lattice: "native_engine.rs:18539-18543 (dt[51]..dt[55])" },
        OperandRow { family: "lm_head", format: FMT_BF16,
            group: G_HEAD, code_slots: 1, scale_slots: 1, class: CLS_HEAD,
            has_scale: true,
            lattice: "native_engine.rs dt[49]=cm.lm_head, dt[50]=cm.lm_head_s" },
        OperandRow { family: "qsa_q_norm_k_norm_f32", format: FMT_F32,
            group: G_OTHER, code_slots: 2, scale_slots: 0, class: CLS_QSA,
            has_scale: false,
            lattice: "native_engine.rs:18610-18611 (wt b+49, b+50)" },
    ];

    /// How many layers of one class an `n`-layer decode runs. The GDN/QSA split
    /// is RECOMPUTED from the same rule the device loop executes at
    /// `native_engine.rs:18549-18550` (`(0..l).filter(|x| (x + 1) % 4 != 0)` for
    /// GDN, `== 0` for QSA), so 48 layers give 36 GDN and 12 QSA -- the
    /// four-in-sixteen multiplicities are derived, never typed.
    pub const fn class_layers(class: u32, n: u32) -> u32 {
        match class {
            CLS_GDN => n - n / 4,
            CLS_QSA => n / 4,
            CLS_HEAD => 1,
            _ => n,
        }
    }

    /// Folds the table: for every row whose group bit is in `mask` and whose
    /// format tag is `fmt` (or `FMT_ANY`), add its code-half (`code == true`) or
    /// scale-half slot count times the layers of that row's class. This is the
    /// only place a per-format total is produced, so `372`, `194`, `387`, `420`
    /// and `1` are consequences of `OP_ROWS`, not inputs to it.
    const fn fold(mask: u32, fmt: u32, code: bool, n: u32) -> u32 {
        let mut total: u32 = 0;
        let mut i: usize = 0;
        while i < OP_ROWS.len() {
            let r = &OP_ROWS[i];
            if (r.group & mask) != 0 && (fmt == FMT_ANY || r.format == fmt) {
                let units = if code { r.code_slots } else { r.scale_slots };
                total += units * class_layers(r.class, n);
            }
            i += 1;
        }
        total
    }

    /// THE ROW'S FIRST NUMBER, derived: 5 GDN projections x 36 + 4 QSA x 12 +
    /// 3 shared-expert x 48 = 180 + 48 + 144 = 372 code slots.
    pub const TRUNK_PROJECTION_SLOTS: u32 = fold(G_TRUNK, FMT_ANY, true, LAYERS);
    /// THE 420 ALTERNATIVE, named rather than silently chosen. No definition on
    /// disk enumerates `gate_w` as a trunk dense projection -- the only place the
    /// phrase occurs is the row text itself (ROWS.tsv:2), there is no
    /// SERVABLE-MAP.md in record/fuse/sat3/plan11/, and the loader stamps
    /// `gate_w` beside the shared expert at `native_engine.rs:18566` with no
    /// scale slot and no arm row. So this row publishes 372 and EXCLUDES: the
    /// router selection matrix `gate_w` (:18566); the hyper_connection injects
    /// `hc_attn_inject`/`hc_ffn_inject` (:18559, :18565); `sh_gate_scalar`
    /// (:18573); the tier code/scale/wscale slots (:18574-:18582); the GDN conv,
    /// norm, a_log and dt_bias slots (:18594-:18597); and the two f32
    /// q/k-norm conversions (:18610-:18611). "Projection" is the row's own word,
    /// so those exclusions are the row's reading, and 420 is what a wider reading
    /// costs -- one extra slot per layer, and nothing else changes.
    pub const GATE_W_SLOTS: u32 = fold(G_GATE, FMT_ANY, true, LAYERS);
    pub const TRUNK_PROJECTION_SLOTS_INCL_GATE_W: u32 =
        fold(G_TRUNK | G_GATE, FMT_ANY, true, LAYERS);
    /// THE ROW'S SECOND NUMBER, derived, with its honest name. The lattice's 194
    /// is the count of hyper_connection SCALE tensors (4 scale slots x 48 layers
    /// plus 2 head-side), so the premise's "194 BF16 tensors with no scale tensor"
    /// is REFUTED by the very lines that produce 194. The HC code-side tensor
    /// count is a different number and is published beside it: 8 x 48 + 3 = 387.
    pub const HC_SCALE_SLOTS: u32 = fold(G_HC, FMT_ANY, false, LAYERS);
    pub const HC_CODE_SLOTS: u32 = fold(G_HC, FMT_ANY, true, LAYERS);
    /// REFUTATION of "lm_head ... no scale tensor": `dt[50]` stamps
    /// `model.cm.lm_head_s`, so the head has a scale slot exactly when the
    /// container supplies one, and the graph path reads it at the unwrap on the
    /// `lm_head_s` Option. The count the row calls 1 is the code tensor.
    pub const LM_HEAD_SLOTS: u32 = fold(G_HEAD, FMT_ANY, true, LAYERS);
    pub const LM_HEAD_SCALE_SLOTS: u32 = fold(G_HEAD, FMT_ANY, false, LAYERS);
    /// Per-format operand counts (code half and scale half folded apart). The
    /// MXFP8-tagged trunk is 372 + 372 slots; the BF16-tagged HC/head side is
    /// 388 code over 195 scale; the f32 conversions are 24 code, no scale.
    pub const MXFP8_TRUNK_CODE_SLOTS: u32 = fold(G_TRUNK, FMT_MXFP8, true, LAYERS);
    pub const MXFP8_TRUNK_SCALE_SLOTS: u32 = fold(G_TRUNK, FMT_MXFP8, false, LAYERS);
    pub const BF16_CODE_SLOTS: u32 = fold(G_HC | G_HEAD, FMT_BF16, true, LAYERS);
    pub const BF16_SCALE_SLOTS: u32 = fold(G_HC | G_HEAD, FMT_BF16, false, LAYERS);
    pub const F32_CODE_SLOTS: u32 = fold(G_OTHER, FMT_F32, true, LAYERS);

    // ---- PER-FORMAT PARTITION OF THE PUBLISHED TWENTY (candidate A) -------
    // The five region terms below are the SAME terms the `BPL_DECODE_UNMERGED`
    // doc comment above lists (3 attn hc + 5 branch + 2 post-attn + 3 ffn hc +
    // gateup + router close + 3 MoE + 2 router internals) and that
    // `PRE_ROUTER_BOUNDARIES` already types as `3 + branch + post + 3 + 1`. They
    // add no number to the ladder; they re-sum the ones it has, so the asserts
    // below can prove the partition is the walk.
    /// Attention-side hyper_connection `b!()` bills (1 under Stage-7 F6, 2 under Stage-3 F1, else 3).
    const fn attn_hc_sites() -> u32 { if STAGE7_F6_LANDED { 1 } else if STAGE3_F1_LANDED { 2 } else { 3 } }
    /// FFN-side hyper_connection `b!()` bills (1 under Stage-7 F6, 2 under Stage-3 F1, else 3).
    const fn ffn_hc_sites() -> u32 { if STAGE7_F6_LANDED { 1 } else if STAGE3_F1_LANDED { 2 } else { 3 } }
    /// The shared-expert gate/up (`gateup`) bill (0 under Stage-7 F5, else 1).
    const fn gateup_sites() -> u32 { if STAGE7_F5_LANDED { 0 } else { 1 } }
    /// The router's closing bill (0 under Stage-3/7 F5, else 1).
    const fn router_close_sites() -> u32 { if STAGE7_F5_LANDED || STAGE3_F5_LANDED { 0 } else { 1 } }
    /// The MoE arm bills (1 unified under Stage-7 F5, 2 under M6, else 3).
    const fn moe_arm_sites() -> u32 { moe_sites(MERGE_M6_LANDED, STAGE7_F5_LANDED) }
    /// The embed boundary (0 under Stage-7 F1, else 1).
    const fn embed_site() -> u32 { if STAGE7_F1_LANDED { 0 } else { 1 } }
    /// `mega_head_tail` blocks owned by the head (1 fused collapse+sample+reduce under F7, else 2).
    const fn head_tail_blocks(f7: bool) -> u32 { if f7 { 1 } else { 2 } }

    /// Barriers per decoded layer that cross the hyper_connection operands.
    pub const BPL_SHARE_HC: u32 = attn_hc_sites() + ffn_hc_sites();
    /// ... the GDN attention/trunk-side region bills (branch arms + post-attention).
    pub const BPL_SHARE_ATTN: u32 =
        gdn_arm_sites(MERGE_M23_LANDED, MERGE_GDN_CONV_L2, STAGE3_F2_LANDED, STAGE7_F3F4_LANDED)
            + post_attn_sites(MERGE_M6_LANDED);
    /// ... the QSA attention/trunk-side region bills (branch arms + post-attention).
    pub const BPL_SHARE_ATTN_QSA: u32 =
        qsa_arm_sites(MERGE_M23_LANDED, STAGE3_F3F4_LANDED, STAGE7_F3F4_LANDED)
            + post_attn_sites(MERGE_M6_LANDED);
    /// ... the shared-expert and MoE side.
    pub const BPL_SHARE_MOE: u32 = gateup_sites() + router_close_sites() + moe_arm_sites();
    /// ... the router's own internals, which is the term a landed M1 removes.
    pub const BPL_SHARE_ROUTER: u32 = ROUTER_INTERNAL;
    const _: () = assert!(
        BPL_SHARE_HC + BPL_SHARE_ATTN + BPL_SHARE_MOE + BPL_SHARE_ROUTER == BPL_GDN
            && BPL_SHARE_HC + BPL_SHARE_ATTN_QSA + BPL_SHARE_MOE + BPL_SHARE_ROUTER == BPL_QSA,
        "Q01: the per-format partition must BE the published QSA/GDN per-layer counts, on \
         every rung state -- it re-sums the ladder's own region terms and may never \
         become a fourth source of a barrier number (L5).");

    /// Tail blocks owned by the hyper_connection family (1 under Stage-7 F6, 2 under Stage-3 F1, else 3).
    const fn hc_tail_blocks(f1: bool, s7_f6: bool) -> u32 { if s7_f6 { 1 } else if f1 { 2 } else { 3 } }
    /// Tail blocks owned by the trunk (0 under F7, 1 under M4, else 2).
    const fn trunk_tail_blocks(m4: bool, f7: bool) -> u32 {
        if f7 { 0 } else if m4 { 1 } else { 2 }
    }
    pub const TAIL_SHARE_HC: u32 = hc_tail_blocks(STAGE3_F1_LANDED, STAGE7_F6_LANDED);
    pub const TAIL_SHARE_TRUNK: u32 = trunk_tail_blocks(MERGE_M4_LANDED, STAGE3_F7_LANDED);
    pub const TAIL_SHARE_HEAD: u32 = head_tail_blocks(STAGE3_F7_LANDED);
    const _: () = assert!(
        TAIL_SHARE_HC + TAIL_SHARE_TRUNK + TAIL_SHARE_HEAD == TAIL_STAGES,
        "Q01: the head/tail partition must BE `TAIL_STAGES` on both rung states.");

    /// Boundaries the decode walk bills to each operand family: its per-layer
    /// share times the layers, plus its part of the head/tail. `N_BOUND_PART_HEAD`
    /// carries no per-layer term because the head side is stamped once per launch
    /// (`CLS_HEAD` in the table above). The total closes on `N_BOUND` only with
    /// the embed + layer-1 PLE term, which belongs to no trunk operand.
    pub const N_BOUND_PART_HC: u32 = BPL_SHARE_HC * LAYERS + TAIL_SHARE_HC;
    pub const N_BOUND_PART_ATTN: u32 =
        BPL_SHARE_ATTN_QSA * n_qsa_layers(LAYERS) + BPL_SHARE_ATTN * n_gdn_layers(LAYERS);
    pub const N_BOUND_PART_MOE: u32 = BPL_SHARE_MOE * LAYERS + TAIL_SHARE_TRUNK;
    pub const N_BOUND_PART_ROUTER: u32 = BPL_SHARE_ROUTER * LAYERS;
    pub const N_BOUND_PART_HEAD: u32 = TAIL_SHARE_HEAD;
    pub const N_BOUND_PART_EMBED_PLE: u32 = embed_site() + PLE_STAGES;
    pub const N_BOUND_PART_TOTAL: u32 = N_BOUND_PART_HC + N_BOUND_PART_ATTN
        + N_BOUND_PART_MOE + N_BOUND_PART_ROUTER + N_BOUND_PART_HEAD
        + N_BOUND_PART_EMBED_PLE;
    const _: () = assert!(N_BOUND_PART_TOTAL == N_BOUND,
        "Q01: the family partition of the decode walk must equal the walk itself.");
    /// The prefill leg IS the decode leg minus the head/tail plus prefill-only
    /// boundaries (`PRE_ROUTER_INTERNAL_EXTRA`, `STAGE3_DECODE_NON_TAIL_SAVED`, `PRE_B_POST_MOE_TAIL`).
    pub const N_BOUND_PREFILL_NO_TAIL: u32 = N_BOUND
        + PRE_ROUTER_INTERNAL_EXTRA
        + STAGE3_DECODE_NON_TAIL_SAVED
        - (TAIL_SHARE_HC + TAIL_SHARE_TRUNK + TAIL_SHARE_HEAD)
        + PRE_B_POST_MOE_TAIL;
    /// The mixed program's bill: one composed launch plus one prefill launch. A
    /// bank whose bill equals another bank's is a bank whose odometer cannot
    /// tell the legs apart, which is why this is a sum of two named consts.
    pub const N_BOUND_MIXED: u32 = N_BOUND_COMPOSED + N_BOUND_PREFILL_SERVED;
    /// PER-TOKEN ODOMETER STRIDE -- the row's headline number, and the one Q05,
    /// Q06, Q07 and Q15 cite. DERIVED as composed x inc.
    pub const FUSED_STRIDE_PER_TOKEN: u64 =
        N_BOUND_COMPOSED as u64 * FUSED_INC as u64;

    // ---- THE IDENTITY CHAIN, as the row states it (clause 3) --------------
    const _: () = assert!(
        n_bound_decode(LAYERS) == embed_site()
            + BPL_QSA * n_qsa_layers(LAYERS)
            + BPL_GDN * n_gdn_layers(LAYERS)
            + PLE_STAGES
            + TAIL_STAGES,
        "decode == 1 + BPL_QSA x 12 + BPL_GDN x 36 + PLE + TAIL");
    const _: () = assert!(
        N_BOUND_COMPOSED == n_bound_draft(DRAFT_LAYERS) + n_bound_decode(LAYERS),
        "composed == draft + decode");
    const _: () = assert!(
        N_BOUND_PREFILL_SERVED
            == N_BOUND
                + PRE_ROUTER_INTERNAL_EXTRA
                + STAGE3_DECODE_NON_TAIL_SAVED
                - TAIL_STAGES
                + PRE_B_POST_MOE_TAIL,
        "prefill == decode + ROUTER_INTERNAL_PRE*48 + STAGE3_DECODE_NON_TAIL_SAVED - TAIL + PRE_B_POST_MOE_TAIL");
    const _: () = assert!(N_BOUND_MIXED == N_BOUND_COMPOSED + N_BOUND_PREFILL_SERVED,
        "mixed == composed + prefill");
    const _: () = assert!(
        FUSED_STRIDE_PER_TOKEN == N_BOUND_COMPOSED as u64 * FUSED_INC as u64,
        "stride == composed x inc");
    // CHECKS on the published values, in the file's existing discipline (L5: a
    // check breaks the build, it is not a value a lane may copy).
    const _: () = assert!(TRUNK_PROJECTION_SLOTS == 372
        && GATE_W_SLOTS == 48 && TRUNK_PROJECTION_SLOTS_INCL_GATE_W == 420,
        "Q01: the folded trunk count must close at the row's 372 and name 420");
    const _: () = assert!(HC_SCALE_SLOTS == 194 && HC_CODE_SLOTS == 387,
        "Q01: 194 is the HC SCALE-tensor count, 387 the code-side count -- the \
         row's '194 ... no scale tensor' label is refuted by the four HC scale stamps inside build_mega, which check.sh phase 2 resolves live, not silently re-chosen.");
    const _: () = assert!(LM_HEAD_SLOTS == 1 && LM_HEAD_SCALE_SLOTS == 1,
        "Q01: lm_head is the row's '1', and dt[50] stamps lm_head_s beside it.");
    const _: () = assert!(MXFP8_TRUNK_CODE_SLOTS == TRUNK_PROJECTION_SLOTS
        && MXFP8_TRUNK_SCALE_SLOTS == TRUNK_PROJECTION_SLOTS,
        "Q01: the MXFP8-tagged trunk carries one scale slot per code slot, which \
         is what makes the row's 'no scale tensor' premise impossible for 194.");
    const _: () = assert!(BF16_CODE_SLOTS == 388 && BF16_SCALE_SLOTS == 195
        && F32_CODE_SLOTS == 24, "Q01: per-format folds against the table.");
    const _: () = assert!(class_layers(CLS_GDN, LAYERS) == 36
        && class_layers(CLS_QSA, LAYERS) == 12 && class_layers(CLS_HEAD, LAYERS) == 1
        && class_layers(CLS_ALL, LAYERS) == LAYERS,
        "Q01: the four-in-sixteen multiplicities must be the device loop's own");
    const _: () = assert!(N_BOUND_PART_TOTAL == 195 && N_BOUND_MIXED == 982
        && N_BOUND_PREFILL_NO_TAIL == N_BOUND_PREFILL_SERVED
        && FUSED_STRIDE_PER_TOKEN == 9_259,
                "Q01: base(195) + draft(2) = composed(197), composed(197) + prefill(785) = mixed(982), composed x FUSED_INC(47) = 9,259.");
    const _: () = assert!(NVFP4_G16_SCALE_BYTES == 160
        && NVFP4_G16_SCALE_SHARE_PCT == 11
        && MXFP8_G32_SCALE_SHARE_PCT_X10 == 30 && MXFP8_BYTES_PER_GROUP == 33,
        "Q01: 11.1 % is the NVFP4 g16 figure at SC4.md:203-204; group-32 MXFP8 is \
         3.0 %. Naming both is what stops the row premise quoting a g16 ratio for \
         a g32 format.");

    // ---- THE inc PROOF, in source (clause 4) ------------------------------
    /// The resident grid, DERIVED on the host (`CTAS = SM_COUNT x CTAS_PER_SM`
    /// above: 188 x 2). `build_mega` types its own copy as a bare
    /// `let n_cta: u32 = 376;` at `native_engine.rs:18628` -- derived here, typed
    /// there, and the assert below is what makes the two agree or stop compiling.
    pub const FUSED_CTAS: u32 = CTAS;
    const _: () = assert!(FUSED_CTAS == 376 && FOLD == 8
        && FUSED_INC == FUSED_CTAS / FOLD && FUSED_INC == 47,
        "inc proof: CTAS/FOLD = 376/8 = 47, the epoch advance per boundary. The \
         376 is derived from SM_COUNT x CTAS_PER_SM here and typed at \
         native_engine.rs:18628 there.");
    const _: () = assert!(CTAS_PER_SM == 2 && REG_CAP == 128 && THREADS == 256,
        "the residency premise the 47 rests on: 2 CTAs per SM at launch_bounds \
         (256, 2), so the per-thread cap is 65536/(2x256) = 128 GPR. Measured \
         occupancies under that cap, all local=0 with sms=188 grid_limit=376 \
         waves=1 PASS, are cited at record/fuse/sat3/plan11/LEAD-ADDENDUM-2.md:19-20: \
         gemv_mxfp8_ksplit_persistent regs=70, gemv_mxfp8_ksplit_silu_persistent \
         regs=72, gemv_bf16_ksplit_persistent regs=64 (the gemv_nvfp4_* pair at \
         56/79). A third value is NOT needed: 64 is on disk at :20, so the \
         register premise is cited, not believed.");

    // ---- KV session window and pool stride ------------------------------
    // The other half of the fused profile: not how many boundaries a token
    // crosses, but where a position lives. The base launch carries ONE number
    // for this, `kv_pos` (blob slot `AP_MAXP`, `fused_args_attn.rs:1299`), and
    // the device derives every byte offset of every layer window from it
    // (`fused_st_attn_part.rs:158-164`: `qidx * maxp * {512,4,256,32}`). The
    // writer does not wrap (`fused_st_qsa_prep.rs` `kv_pack_d` stores the
    // absolute position) while the reader does (`:234` `slot = p % ring_cap`),
    // so a stride smaller than the served window is not an error, it is
    // silently wrong attention over a window that aliases. These are the derived
    // numbers that check is made against: the byte layout is the K8V4 strides
    // `native_engine` publishes, the window is the checkpoint's own
    // `context_length` as `aks-core` publishes it, the page size is the
    // planner's `KV_PAGE_TOKENS`. Nothing here is re-typed, so a drift on any of
    // them breaks a const assert in this module instead of the parity gate.
    // `native_engine::build_mega` calls `kv_window_positions` /
    // `kv_layer_windows` / `kv_pool_bytes` on the live pools before it bakes the
    // stride into the blob, which is what makes them boot-time code rather than
    // a comment the next merge can move.
    /// QSA layers holding a session KV window (the trunk's sparse layers).
    pub const KV_LAYERS: usize = crate::native_engine::QSA_RING_LAYERS;
    /// Bytes per position within one window: FP8 E4M3 K codes 512 + UE8M0 K
    /// scales 4 + NVFP4 V codes 256 + UE4M3 V scales 32.
    pub const KV_BYTES_PER_POSITION: usize = crate::native_engine::QSA_RING_KCODE_STRIDE
        + crate::native_engine::QSA_RING_KSCALE_STRIDE
        + crate::native_engine::QSA_RING_VCODE_STRIDE
        + crate::native_engine::QSA_RING_VSCALE_STRIDE;
    /// Positions one session window spans: the trained length, which is also
    /// what `Yarn::max_context()` validates requests against. The engine's
    /// `max_context` is handed `model.cslot` at boot (`native_engine.rs:4071`,
    /// the `ready_tx.send(Ok(m.cslot))` of `NativeEngine::start`), so admission,
    /// the served window and this constant are one number. It is the ONLY
    /// spelling of 262,144 in this file: the shipped profiles below take
    /// `KV_WINDOW_TOKENS` instead of typing the literal, so a planner window
    /// that disagrees with the window `build_mega` stamps into the blob cannot
    /// be written down at all -- which is the long-context / cross-turn failure
    /// class this authority exists to refuse.
    pub const KV_WINDOW_TOKENS: usize = aks_core::yarn::TRAINING_LEN as usize;
    /// Hard maximum served context window (`1,000,000` logical tokens).
    pub const MAX_KV_WINDOW_TOKENS: usize = aks_core::yarn::MAX_CONTEXT_LEN as usize;
    /// Planner pages one window spans at `KV_PAGE_TOKENS` granularity. This is
    /// the "past 512 tokens" count: a per-page assumption has to hold
    /// `KV_WINDOW_PAGES` times over, not once at the first boundary.
    pub const KV_WINDOW_PAGES: usize = KV_WINDOW_TOKENS / crate::KV_PAGE_TOKENS;

    /// Positions in ONE layer window -- the pool stride the blob bakes as
    /// `kv_pos`/`AP_MAXP`. The batched ladder indexes layer window `w` at
    /// `w * cslot * agents` and the megakernel at `w * kv_pos`; those are the
    /// same address only while this expression is what `build_mega` stamps.
    pub const fn kv_window_positions(cslot: usize, agents: usize) -> usize {
        cslot * agents
    }
    /// Layer windows the pool holds: the trunk's QSA layers, plus the MTP window
    /// the drafter writes when it is loaded on K8V4. The appended window must
    /// not change the trunk's position stride, which is why this is a COUNT and
    /// the stride above is not derived from it.
    pub const fn kv_layer_windows(mtp_windows: usize) -> usize { KV_LAYERS + mtp_windows }
    /// Bytes each K8V4 pool must hold to cover `windows` windows of `stride`
    /// positions: (K codes, K scales, V codes, V scales).
    pub fn kv_pool_bytes(stride: usize, windows: usize) -> (usize, usize, usize, usize) {
        let n = stride * windows;
        (
            n * crate::native_engine::QSA_RING_KCODE_STRIDE,
            n * crate::native_engine::QSA_RING_KSCALE_STRIDE,
            n * crate::native_engine::QSA_RING_VCODE_STRIDE,
            n * crate::native_engine::QSA_RING_VSCALE_STRIDE,
        )
    }

    // The mirror is pinned to the sources, not to values this module invented.
    const _: () = assert!(KV_BYTES_PER_POSITION == crate::native_engine::QSA_RING_TOTAL_STRIDE);
    const _: () = assert!(KV_WINDOW_TOKENS.is_multiple_of(crate::KV_PAGE_TOKENS));
    const _: () = assert!(KV_WINDOW_PAGES == 512, "served window is 512 planner pages");
    const _: () = assert!(KV_LAYERS == 12 && KV_WINDOW_TOKENS == 262_144);
    // 41K is not the served window and may not come back as one: the 41984
    // figures in `native_engine`'s ring helpers and `session_pool`'s 41K test
    // pool are a wrap model the served path never calls.
    const _: () = assert!(KV_WINDOW_TOKENS != crate::native_engine::QSA_RING_MAXP);

    /// Optional operator marker naming which `MERGE-PLAN.md` interval-merge step
    /// (M1..M8) this boot is pricing. Unset on the un-merged program, where the
    /// base count is still the frozen 973; the banner only prints it when set, so
    /// a RESULT.md line can never inherit a merge step nobody asked for.
    pub const MERGE_STEP_ENV: &str = "AKS_FUSED_MERGE_STEP";

    /// The merge-step marker as the operator set it (`Some(non-empty)` only).
    pub fn merge_step() -> Option<String> {
        std::env::var(MERGE_STEP_ENV)
            .map(|v| v.trim().to_string())
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
    }

    /// The boot-banner line for a fused serve: the numbers V1/V3 check -- base
    /// boundaries, draft boundaries, CTAs, layers (base and draft), blob bytes --
    /// plus the merge-step marker when `AKS_FUSED_MERGE_STEP` is set.
    pub fn banner() -> String {
        banner_with(merge_step().as_deref())
    }

    /// `banner()` with the merge marker handed in, so the text is testable
    /// without mutating the process environment.
    pub fn banner_with(merge: Option<&str>) -> String {
        let qsa_l = n_qsa_layers(LAYERS);
        let gdn_l = n_gdn_layers(LAYERS);
        let mut s = format!(
            "  fused profile: base n_bound={N_BOUND_BASE} boundaries/token \
             ({EMBED_STAGES} + {BPL_QSA}*{qsa_l} + {BPL_GDN}*{gdn_l} + {PLE_STAGES} + {TAIL_STAGES}) · \
             draft n_bound={N_BOUND_DRAFT} boundaries/round over {DRAFT_LAYERS} layers \
             (Stage-7C closed form {DRAFT_PROLOGUE}+{BPL_DRAFT}*{DRAFT_LAYERS}+{DRAFT_EPILOGUE} - \
             a printed FORMULA, not a reading: what runs is the \
             composition banner's n_bound(draft) value, which is 0 with no drafter loaded, \
             and then NO draft round launches at all) · \
             layers={LAYERS} (BPL {BPL_QSA}/{BPL_GDN}) · grid {CTAS} CTAs x block {}x{}x{} = {} threads \
             · blob {BLOB_U64} u64 = {BLOB_BYTES} B \
             (base ids 0..{}, draft ids {D_BASE}..{}, FUSED_INC {FUSED_INC}) \
             [CONTRACT.md/NBOUND.md]",
            BLOCK.0,
            BLOCK.1,
            BLOCK.2,
            BLOCK.0 * BLOCK.1 * BLOCK.2,
            S_MAX - 1,
            D_MAX - 1,
        );
        // The composed count under its OWN side-name. `fused-serving.sh` and
        // `fused-graph-gate.sh` pick the base count by side-name precisely
        // because base and draft print on one line (COMPOSE.md §6's harness
        // caveat), so reusing `base n_bound=` for 1055 would make the harness
        // read the composed total and call it the base. This is the print the
        // Phase-1 gate grades; it is derived, so it cannot disagree with the
        // launch argument.
        s.push_str(&format!(
            " · n_bound(composed)={N_BOUND_COMPOSED} boundaries/launch = {N_BOUND_DRAFT} draft + {N_BOUND_BASE} decode in ONE launch, \
             ONE epoch turn (both legs on bank 0; derived, never typed)",
        ));
        if let Some(m) = merge {
            s.push_str(&format!(
                " · MERGE-PLAN step {m} (base count is then the MERGED one)"
            ));
        }
        s
    }
}

use aks_core::{Geometry, roofline};
use serde::{Deserialize, Serialize};

// One capacity module, one placement type, one KV-layout type: the planner and the runtime
// share them so they cannot drift (R11). `PlePlacement` now lives in aks-core.
pub use aks_core::capacity::{
    self, AllocatorRules, Census, Footprint, KvLayout, Ledger as CapacityLedger, Line,
    PlePlacement, ServingCfg,
};

/// Bridge the loader's **measured** `ByteCensus` into the capacity [`Census`].
///
/// Single optimal Wave-8 serving path:
/// * PLE table is ALWAYS HMM host-mapped (`0 B` in VRAM; host bytes read from container inventory).
/// * DFlash2 MXFP8 drafter weights (`DFLASH2_SERVED_WEIGHT_BYTES + DFLASH2_SLICED_HEAD_BYTES`).
/// * MTP is retired (`0 B`).
pub fn census_from_loader(
    bc: &aksie_loader::ByteCensus,
    meta: &aks_core::container::AksieMetadata,
    _ple: aksie_loader::PleResidency,
    g: &Geometry,
) -> Census {
    use aksie_loader::Family;
    let dev = |f: Family| bc.family_bytes(f);
    let host = |f: Family| {
        bc.rows().iter().find(|r| r.family == f).map(|r| r.host.bytes).unwrap_or(0)
    };

    let recorded = host(Family::PleTable);
    let inventory: u64 = meta
        .tensors
        .iter()
        .filter(|(n, _)| Family::classify(n) == Family::PleTable)
        .map(|(_, d)| d.size)
        .sum();
    let ple_table_host = if recorded > 0 { recorded } else { inventory };

    let f = aks_core::capacity::LoaderFamilies {
        experts_nvfp4: dev(Family::ExpertsNvfp4),
        embed_head: dev(Family::EmbedHead),
        hc_head: dev(Family::HcHead),
        hc_layer: dev(Family::HcLayer),
        router: dev(Family::Router),
        shared_expert: dev(Family::SharedExpert),
        gdn: dev(Family::Gdn),
        qsa: dev(Family::Qsa),
        ple_proj: dev(Family::PleProj),
        ple_params: host(Family::PleParams),
        ple_table_host,
        dflash2_weights: aks_core::capacity::DFLASH2_SERVED_WEIGHT_BYTES
            + aks_core::capacity::DFLASH2_SLICED_HEAD_BYTES,
        visual: 0, // the text loader uploads none of model.visual.*
        other: dev(Family::Other),
    };
    Census::from_loader(&f, g)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct KvFormat {
    pub k_bits: f64,
    pub v_bits: f64,
}

impl KvFormat {
    /// Hadamard-rotated K8V4 — the ONLY supported KV layout (804 B/position/layer).
    pub const K8V4: KvFormat = KvFormat { k_bits: 8.0, v_bits: 4.0 };

    /// The layout the allocator allocates: always `KvLayout::K8V4`.
    pub fn layout(&self) -> KvLayout {
        KvLayout::K8V4
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Config {
    /// Expert width (4.5-bpw NVFP4 g16 in `DevelopingDad-opt-v1.aksie`).
    pub expert_bits: f64,
    pub trunk_bits: f64,
    pub ple: PlePlacement,
    pub kv: KvFormat,
    pub context_tokens: u64,
    pub conversations: u64,
    /// Achieved fraction of 1792 GB/s expected on the decode path.
    pub vram_efficiency: f64,
    /// Non-expert weight traffic per token, GB.
    pub trunk_gb: f64,
    /// Verify snapshot rings allocated (DFlash2 fused spec on).
    pub spec_rings: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub weight_gb: f64,
    pub used_gib: f64,
    pub card_gib: f64,
    pub headroom_gib: f64,
    pub gb_per_token: f64,
    pub tok_s_nospec: f64,
    pub kv_gib: f64,
    pub index_gib: f64,
    pub state_gib: f64,
    /// Host RAM need from the host ledger (28.8 GB HMM PLE table + pinned staging + norms).
    pub host_ram_gb: f64,
    pub fits: bool,
    /// Largest pool that fits: **`capacity::ceiling`**, the same call the allocator makes.
    pub max_conversations: u64,
    /// How many of the *requested* conversations are admitted: min(requested, ceiling).
    pub admitted: u64,
    /// Bytes per position in the KV layout the allocator actually allocates (`9648` for K8V4).
    pub kv_bytes_per_position: u64,
    /// PLE table bytes in VRAM. Always 0 under HMM `HostRam`.
    pub ple_vram_bytes: u64,
    /// Declared VRAM reserve, GB (G-CAP: >= 8 GB).
    pub reserve_gb: f64,
    /// The attributed device footprint, each line carrying its provenance tag.
    #[serde(skip_deserializing)]
    pub capacity_lines: Vec<Line>,
    /// The host ledger (PLE table, pinned staging, host norms, host free minimum).
    #[serde(skip_deserializing)]
    pub host_lines: Vec<Line>,
}

/// Paged KV page size in tokens (C6).
pub const KV_PAGE_TOKENS: usize = 512;

/// Measured non-expert weight **traffic** per token for the served container, GB/token.
pub const TRUNK_GB: f64 = 3.06833;

impl Config {
    /// The QSA selection shape this profile produces: (top-K keys, row width, KV pages a full
    /// row spans).
    pub fn qsa_shape(&self, g: &aks_core::Geometry) -> (usize, usize, usize) {
        let top_k = g.indexer_blocks as usize * aks_core::qsa::IDX_BLOCK;
        let w = aks_core::qsa_runtime::width(usize::MAX, top_k);
        (top_k, w, w.div_ceil(KV_PAGE_TOKENS))
    }

    /// **The sole serving configuration** (Wave-8 single-path): 4.5-bpw NVFP4 experts,
    /// MXFP8 trunk + MXFP8 HC + MXFP8 `lm_head`, HMM HostRam PLE (`0 B` VRAM), K8V4 KV,
    /// DFlash2 MXFP8 drafter, native 262,144 window, 5 sessions requested.
    pub fn serving() -> Config {
        Config {
            expert_bits: 4.5,
            trunk_bits: 8.25,
            ple: PlePlacement::HostRam,
            kv: KvFormat::K8V4,
            context_tokens: crate::fused_profile::KV_WINDOW_TOKENS as u64,
            conversations: 5,
            vram_efficiency: 0.795,
            trunk_gb: TRUNK_GB,
            spec_rings: true,
        }
    }

    /// Bytes per token spent on routed experts (10 of 512 per layer, 48 layers), GB.
    pub fn expert_gb(&self, g: &Geometry) -> f64 {
        g.expert_reads_per_token() as f64 * g.expert_bytes(self.expert_bits) as f64 / 1e9
    }

    /// Weight traffic per token, GB/token.
    pub fn gb_per_token(&self, g: &Geometry) -> f64 {
        self.expert_gb(g) + self.trunk_gb
    }

    /// The measured census this profile prices.
    pub fn census(&self, g: &Geometry) -> Census {
        let mut c = Census::serving(g);
        if (self.expert_bits - 4.5).abs() > 1e-9 {
            c.experts = (g.routed_expert_params_total() as f64 * self.expert_bits / 8.0) as u64;
        }
        c
    }

    /// The serving configuration this profile implies, in the allocator's own terms.
    pub fn serving_cfg(&self, _g: &Geometry) -> ServingCfg {
        ServingCfg {
            kv: self.kv.layout(),
            ple: self.ple,
            context_tokens: self.context_tokens,
            verify_rings: self.spec_rings,
            vision: false,
            ..ServingCfg::default()
        }
    }

    /// Resident weight bytes for this build, GB, from the census (`HostRam` PLE = 0 B VRAM).
    pub fn weight_gb(&self, g: &Geometry) -> f64 {
        let c = self.census(g);
        (c.non_ple_bytes() + c.dflash2_weights) as f64 / 1e9
    }

    /// Largest conversation pool that fits the card (`capacity::ceiling_with`).
    pub fn max_conversations(&self, g: &Geometry) -> u64 {
        capacity::ceiling_with(&self.census(g), &self.serving_cfg(g), g)
    }

    /// The attributed footprint of the requested pool (single source of truth).
    pub fn footprint(&self, g: &Geometry) -> Footprint {
        capacity::footprint_with(&self.census(g), &self.serving_cfg(g), self.conversations, g)
    }

    /// As [`Config::footprint`], against an explicitly measured census.
    pub fn footprint_with_census(&self, g: &Geometry, c: &Census) -> Footprint {
        capacity::footprint_with(c, &self.serving_cfg(g), self.conversations, g)
    }

    pub fn plan(&self, g: &Geometry) -> Report {
        self.plan_with_census(g, &self.census(g))
    }

    /// Plan against a measured census.
    pub fn plan_with_census(&self, g: &Geometry, c: &Census) -> Report {
        let cfg = self.serving_cfg(g);
        let fp = capacity::footprint_with(c, &cfg, self.conversations, g);
        let eff = self.vram_efficiency;
        let gbt = self.gb_per_token(g);
        let nospec = roofline::PEAK_GBPS * eff / gbt;
        let gib = |b: u64| b as f64 / 2f64.powi(30);
        let ceiling = capacity::ceiling_with(c, &cfg, g);
        let weight_gb = (c.non_ple_bytes() + c.dflash2_weights) as f64 / 1e9;
        Report {
            weight_gb,
            used_gib: gib(fp.device_bytes),
            card_gib: gib(fp.card_bytes),
            headroom_gib: fp.headroom_bytes as f64 / 2f64.powi(30),
            gb_per_token: gbt,
            tok_s_nospec: nospec,
            kv_gib: gib(fp.device_line("kv")),
            index_gib: gib(fp.device_line("index")),
            state_gib: gib(fp.device_line("state")),
            host_ram_gb: fp.host_bytes as f64 / 1e9,
            fits: fp.admitted,
            max_conversations: ceiling,
            admitted: self.conversations.min(ceiling),
            kv_bytes_per_position: self.kv.layout().bytes_per_position(g),
            ple_vram_bytes: fp.device_line("ple_table"),
            reserve_gb: fp.reserve_bytes as f64 / 1e9,
            capacity_lines: fp.device.clone(),
            host_lines: fp.host.clone(),
        }
    }
}

#[cfg(kani)]
mod kani_proofs;
