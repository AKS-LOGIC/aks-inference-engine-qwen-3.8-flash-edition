//! Host builder for the FFN half of the `fused_decode` argument blob.
//!
//! Contract: `rustgpu/src/kernels/fused.rs` + `record/fuse/CONTRACT.md` (read
//! them first). One launch replays a whole decode token; every stage reads its
//! operands from ONE host-built device blob of `u64` slots and owns the window
//! `SID*ARG_STRIDE .. SID*ARG_STRIDE+ARG_STRIDE` (`ARG_STRIDE = 64`).
//!
//! Blob geometry per the frozen contract: base ids `0 .. S_MAX-1` with
//! **`S_MAX = 37`** (`S_QUANT_SHARED = 36` is the new base id; `fused.rs`'s own
//! `S_MAX` constant is still 36 because that move is slice 2's deliverable), so
//! the base program occupies `[0, 37*64) = [0, 2368)` words. The orchestrator
//! allocates the blob ONCE at **`D_MAX * ARG_STRIDE` = 96 * 64 = 6144 u64 = 48
//! KB** and the drafter ids start at `D_BASE = 64`, i.e. at word
//! `64*64 = 4096`: everything this file can write is strictly below that and it
//! never touches the drafter band ([`BASE_REGION_U64`], asserted).
//!
//! This file fills the FFN-half windows:
//!
//! | stage | id | window | source of the ARG PLAN |
//! |---|---|---|---|
//! | `S_HC_NORM`      | 1  | 64..128    | **NOT FILLED HERE** — owner `crate::fused_args_hc` |
//! | `S_HC_DOWN`      | 2  | 128..192   | **NOT FILLED HERE** — owner `crate::fused_args_hc` |
//! | `S_HC_UP`        | 3  | 192..256   | **NOT FILLED HERE** — owner `crate::fused_args_hc` |
//! | `S_COMBINE`      | 4  | 256..320   | `fused_st_combine.rs:56-68` (EAGER twin — filled anyway) |
//!
//! Windows 1/2/3 (words `64..256`, 30 slots) used to be duplicated here; wave 2
//! slice 10 deleted that block, because `fused_args_hc.rs::fill_fused_args_hc`
//! owns the hyper-connection windows now (its `hc_norm`/`hc_down`/`hc_up` slot
//! modules and `HC_SLOTS` are the single authority, and
//! `tests::hc_block_is_gone_and_the_owner_reproduces_it` proves the owner writes
//! the same 30 words). `S_COMBINE` (4) stays here and still reads the SAME
//! `hc_norm` 97-word bank in slot 259.
//! | `S_MOE_ROUTER`   | 16 | 1024..1088 | `fused_st_moe_router.rs` ARG PLAN (24 slots: `A_DONE`..`A_ASC`) |
//! | `S_MOE_GU`       | 17 | 1088..1152 | `fused_st_moe_gu.rs:12-36` |
//! | `S_MOE_DOWN`     | 18 | 1152..1216 | `fused_st_moe_down.rs:10-26` (1152/1153/1158 INERT since slice 12) |
//! | `S_MOE_SHDOWN`   | 26 | 1664..1728 | DERIVED — slice 9's `fused_st_moe_shdown.rs` is not in the tree yet; the order copies `fused_st_out_proj.rs:125-131`, the port of the SAME `gemv_nvfp4_row4` kernel |
//! | `S_COMBINE_MEGA` | 32 | 2048..2112 | `fused_st_combine_mega.rs:33-49` (2053 is the WE-F2 `AKS_RESFP` diagnostic word, written by NO fill) |
//! | `S_MOE_GATEUP`   | 35 | 2240..2304 | `fused_st_moe_gateup.rs:30-44` |
//!
//! `S_QUANT_SHARED` (36, window 2304..2368) is deliberately **NOT filled here**:
//! its body is slice 10's `fused_st_quant_shared.rs` and does not exist in the
//! tree yet, and until its header publishes an ARG PLAN any slot order this
//! file invented would be a second, disagreeing value (CONTRACT: "it reports the
//! need and stops; it does not edit another agent's file or invent a second
//! value"). The wired body it ports is `quantize_a4_shared`
//! (`rustgpu/src/main.rs:656-691`, host launch `native_engine.rs:9063-9065`,
//! grid (40,1,1) x block (4,1,1)), whose five operands are
//! `[x, a4_out, asc_out, m_blocks, k]` and are ALL already in the snapshot: see
//! [`quant_shared`] for the slot-by-slot source expression, and note that the
//! same body is duplicated as the router's [A2] today (`fused_st_moe_router.rs:5
//! ,25-27`), reading slots 1031/1035/1036/1046/1047 — slice 10 moves it out of
//! SID 16, which frees those five router slots and needs SID 36 filled instead.
//!
//! `S_HEAD_NORM` (27) / `S_HEAD_DOWN` (28) / `S_HEAD_UP` (29) deliberately get
//! NO slots: the head taps replay the `S_HC_*` bodies with tap index `l = 96`,
//! and those bodies address their slots off the `S_HC_*` SID constants, so
//! windows 1728/1792/1856 stay zero (`record/fuse/bind/head-taps.md` §3, §7.8).
//!
//! The ports are being composed while this file is written, so a citation that
//! names a `rustgpu` line number is "as of this writing": where it matters the
//! citation names the symbol or the header block instead.
//!
//! ## What this file does NOT do
//!
//! It allocates nothing. Every value it writes is either a baked scalar or a
//! `u64` device address that somebody else owns. Two classes of that second
//! kind exist:
//!
//! 1. **Reuse of the wired mega's own buffers.** `d_partials`, `d_down_ctr`,
//!    `d_inj_ctr`, `d_hc_part`, `d_moe_nctr`, `d_sh_m`, `d_sh_out`, `d_moe_g`,
//!    `d_router_logits`, `d_cur`, `d_res_hc`, `d_xn`, `d_lo`, `d_gate`,
//!    `d_inject`, `d_attn_out`, `d_slot`, `d_rweights`, `d_a4*`, `d_asc*`,
//!    `d_gate_k1`, `d_up_k1`, `d_down_k1`, `d_moe_m`, `mu_*` are `NativeModel`
//!    fields allocated in `NativeModel::init` (`native_engine.rs:2380-2495` of
//!    the tree this file was written against) and re-published in the `dt`
//!    descriptor table by `build_mega`. The fused path binds the *same*
//!    allocations the reference (wired mega) path uses, so a fused run and a
//!    `moe_stages_cert` run are comparable bit-for-bit.
//! 2. **New device tables** that the wired path has no equivalent for: the
//!    97-entry HC pointer banks, the 144-entry MoE tier pointer banks, the head
//!    tap's private split-K counter, and the three grid-barrier counters. Those
//!    are built by the orchestrator with the mechanism `build_mega` already
//!    uses for every pointer bank — `crate::graph_cache::alloc_zeros::<u64>` +
//!    `stream.memcpy_htod` (see `d_ple_shard_w` / `d_dt` / `d_wt` in
//!    `build_mega`) — and handed in through [`FfnOperands`]. This file exports
//!    their required lengths ([`HC_TABLE_U64`], [`TIER_TABLE_U64`],
//!    [`CTR_HEAD_U64`], [`FUSED_DONE_U64`], [`FUSED_GRP_U64`],
//!    [`FUSED_EPOCH_U64`]) and the host-side content builders
//!    ([`hc_pointer_table`], [`tier_pointer_table`]).
//!
//!    Since wave 2 the six `u64[97]` banks and the [`CTR_HEAD_U64`] bank are
//!    **handoff only** for the HC windows: this file keeps the lengths, the
//!    names and the builders (so the allocator in `native_engine.rs` has exactly
//!    one place to read them from and never allocates the head counter twice —
//!    `native_engine.rs:8162-8164` is the single allocation), but only
//!    [`FfnTables::hc_norm`] is still written into a blob here, into
//!    `S_COMBINE` slot 259. `fused_args_hc` consumes the rest through its own
//!    `HcTables`/`HcBuffers`.
//!
//! ## Why `build_fused_args_ffn` takes `&FfnOperands` material
//!
//! `NativeEngine` (`native_engine.rs:354`) is the actor handle — it holds a job
//! channel, four atomics and a `JoinHandle`, not the model; `NativeModel` and
//! all of its fields are private to `native_engine`, so no sibling module can
//! read a single device pointer off it. The operands are therefore installed
//! once by whoever owns the model, through [`install_ffn_operands`] (called
//! from inside `native_engine`, next to `build_mega`), and this entry point
//! reads them back. The requested signature is kept verbatim.

use crate::native_engine::{NativeEngine, HC_DIM, HIDDEN};

// ---------------------------------------------------------------------------
// ABI constants mirrored from rustgpu/src/kernels/fused.rs. The engine crate
// does not depend on the kernel crate, so these are the host-side copies;
// `native_engine.rs:8186-8221` mirrors `MG_D_*`/`MG_W_STRIDE` the same way.
// ---------------------------------------------------------------------------

/// Every stage owns 64 u64 arg slots (fused.rs:131 `ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// Highest base stage id + 1 (`CONTRACT.md`, `S_QUANT_SHARED = 36`): the base
/// program's windows are `0 .. S_MAX`. `fused.rs:239` still says 36 — that move
/// is slice 2's deliverable; this mirror follows the contract, exactly as
/// `fused_args_attn.rs:147` does.
pub(crate) const S_MAX: usize = 37;
/// First drafter id (`CONTRACT.md`: `D_BASE = 64 .. 95`, `D_MAX = 96`).
pub(crate) const D_BASE: usize = 64;
/// One past the last drafter id: the frozen blob is `D_MAX * ARG_STRIDE` words.
pub(crate) const D_MAX: usize = 96;
/// DECODE-band width: the words the base program's windows (`S_MAX * ARG_STRIDE`
/// = 2368) occupy — the minimum every DECODE builder (and this file's
/// `fill_fused_args_ffn`) demands. It is NOT the blob: anything addressing the
/// prefill band [37, 64) or the drafter band must be sized against the frozen
/// [`CONTRACT_BLOB_U64`] the orchestrator allocates, exactly as
/// `fused_args_attn.rs` distinguishes `BLOB_WORDS` from `FULL_BLOB_WORDS`.
pub(crate) const BLOB_U64: usize = S_MAX * ARG_STRIDE;
/// The frozen allocation from `CONTRACT.md`: 96 * 64 = 6144 u64 = 48 KB, built
/// once and never resized, because a captured graph bakes its address. This is
/// `fused.rs`'s `BLOB_WORDS` (`D_MAX * ARG_STRIDE`), the one blob authority
/// every whole-blob size, scan bound and test mirror in this file uses.
pub(crate) const CONTRACT_BLOB_U64: usize = D_MAX * ARG_STRIDE;
/// First word owned by a drafter stage: `D_BASE * ARG_STRIDE` = 4096. No base
/// write — and no window this file can name — reaches it, which is what
/// [`NO_WRITE_LEAVES_THE_BASE_BAND`] asserts.
pub(crate) const BASE_REGION_U64: usize = D_BASE * ARG_STRIDE;

// Stage ids (fused.rs:192-237 plus the contract's new id 36).
// 1/2/3 are named here ONLY to state which windows this file must not write:
// their slot maps live in `crate::fused_args_hc` (wave 2 slice 10 deleted the
// duplicate block that used to sit at the foot of this file's slot-name
// section). `HC_DELEGATED_SIDS` + the const assert below enforce it.
pub(crate) const S_HC_NORM: usize = 1;
pub(crate) const S_HC_DOWN: usize = 2;
pub(crate) const S_HC_UP: usize = 3;
pub(crate) const S_COMBINE: usize = 4;
pub(crate) const S_MOE_ROUTER: usize = 16;
pub(crate) const S_MOE_GU: usize = 17;
pub(crate) const S_MOE_DOWN: usize = 18;
pub(crate) const S_MOE_SHDOWN: usize = 26;
pub(crate) const S_HEAD_NORM: usize = 27;
pub(crate) const S_HEAD_DOWN: usize = 28;
pub(crate) const S_HEAD_UP: usize = 29;
pub(crate) const S_COMBINE_MEGA: usize = 32;
pub(crate) const S_MOE_GATEUP: usize = 35;
/// `f_quant_shared` / `quantize_a4_shared` — the new base id (slice 10). Its
/// window exists and is reachable, its slots are NOT filled by this file.
pub(crate) const S_QUANT_SHARED: usize = 36;

/// Stage ids whose 64-slot window must stay EMPTY, because their bodies live in
/// another stage file and key their slots off that file's SID (`head-taps.md`
/// §3: "S_HEAD_NORM=27 / S_HEAD_DOWN=28 / S_HEAD_UP=29 are program/barrier ids
/// only: their 64-slot blocks (1728, 1792, 1856) stay empty").
pub(crate) const IDLE_WINDOW_SIDS: &[usize] = &[S_HEAD_NORM, S_HEAD_DOWN, S_HEAD_UP];

/// `LAYERS` in `native_engine.rs:24` (private there, mirrored here).
pub(crate) const FFN_LAYERS: usize = 48;
/// `HC_LR` in `native_engine.rs:29` (private there): the HC low-rank width.
pub(crate) const FFN_HC_LR: usize = 320;
/// `HC` in `native_engine.rs:27` is `pub(crate)`; kept local for readability.
const FFN_HC: usize = 4;
/// One MXFP8 down GEMV row block count: grid x of `gemv_mxfp8_ksplit_silu`.
const DOWN_ROW_BLOCKS: usize = 80;
/// `hc_mix`'s hardcoded split-K for the HC down GEMV (native_engine `hc_mix`,
/// `let ks = 20usize` — `fused_st_hc_down.rs:9-10`).
const HC_DOWN_KS: usize = 20;
/// The head tap's split-K: `ksplit_pick(320, 10240) = ks_canonical = 10`
/// (`head-taps.md` §1, `fused_st_hc_down.rs:45-48`).
const HC_DOWN_KS_HEAD: usize = 10;
/// MoE experts (`A_NE`, the live launches pass 512 — router header:37).
const MOE_EXPERTS: u64 = 512;
/// MoE selections per token at `t = 1` (`A_NSEL = 10 * t`, router header:39).
const MOE_NSEL_DECODE: u64 = 10;
/// Shared-expert intermediate width (GU's `n`, DOWN's `k`, SHDOWN's `k`).
const MOE_SH_N: u64 = 640;
/// `model.moe_splits` is `(8, 4)` by default (`moe_splits_from_values`,
/// native_engine.rs:965, test at :981; PROGRAM-ORDER §0 row "moe_splits").
/// Both ports bake the number twice, once in a slot and once in a literal, so
/// the slot MUST be exactly this or the partials mis-index.
const MOE_KS_GU: u64 = 8;
const MOE_KS_DOWN: u64 = 10;     // Phase 3 S_MOE_DOWN (16 cols, spk=10 -> 98.96% wave eff)
const MOE_KS_DOWN_PRE: u64 = 2;  // Phase 3 P_MOE_DOWN (32 cols, spk=2  -> 99.87% wave eff)
/// S_MOE_GU's arrival gate: 8 k-slices x 2 projections = 16 arrivals per
/// bucket, `o % 16 == 15` (`fused_st_moe_gu.rs:50-60`).
const MOE_GU_ARRIVALS: u64 = MOE_KS_GU * 2;
/// S_MOE_DOWN's: `split_k`(10, the slot) x `m_block`(10) = 100 arrivals per
/// bucket, `o % 100 == 99` (`fused_st_moe_down.rs`, `p3_10`).
const MOE_DOWN_ARRIVALS: u64 = MOE_KS_DOWN * 10; // 100
/// The last bucket word S_MOE_GU touches: `((9*10 + 9) * 16)` = 1584
/// (`fused_st_moe_gu.rs:57-60`).
const MOE_GU_NCTR_TOP: usize = (9 * 10 + 9) * 16;
/// The first bucket word S_MOE_DOWN touches: `(100 + 0) * 16` = 1600
/// (`fused_st_moe_down.rs:74-77`). Both index the SAME never-reset
/// `d_moe_nctr`, so the two ranges must not overlap.
const MOE_DOWN_NCTR_BASE: usize = 100 * 16;
const _: () = assert!(MOE_KS_GU == 8 && MOE_KS_DOWN == 10 && MOE_KS_DOWN_PRE == 2);
const _: () = assert!(MOE_GU_ARRIVALS == 16 && MOE_DOWN_ARRIVALS == 100);
const _: () = assert!(MOE_GU_NCTR_TOP < MOE_DOWN_NCTR_BASE);

// ---------------------------------------------------------------------------
// Table lengths (the head-tap contract) and the grid-barrier resource sizes.
// ---------------------------------------------------------------------------

/// HC per-tap pointer banks are `attn 0..48`, `ffn 48..96`, `head 96`:
/// **97 entries**, not 96. `fused_st_hc_norm.rs:59-61`, `fused_st_hc_down.rs:41-44`,
/// `fused_st_hc_up.rs:59-61` were all patched for the head tap (`HEAD_TAP = 96`)
/// and index the tables with the tap index `l`, which reaches 96.
/// `S_COMBINE`'s `A_NORM` (slot 259) never indexes past 95, so it shares the
/// SAME 97-word allocation (`bind/hc_norm.md` §2: "allocate one `CudaSlice<u64>`
/// ... and bind both"); the length it needs is 96, the length the allocation
/// must have is 97.
pub(crate) const HC_TABLE_U64: usize = FFN_LAYERS * 2 + 1; // 97
/// `S_HC_NORM` slot 66 / `S_COMBINE` slot 259: `[0..48) hc_attn_norm`,
/// `[48..96) hc_ffn_norm`, `[96] hc_head_norm`.
pub(crate) const T_HC_NORM: &str = "d_hc_norm_ptrs";
/// `S_HC_DOWN` slot 128: `hc_attn_down` / `hc_ffn_down` / `hc_head_down`.
pub(crate) const T_HC_DOWN: &str = "d_hc_down_ptrs";
/// `S_HC_DOWN` slot 129: the matching MXFP8 UE8M0 scale banks.
pub(crate) const T_HC_DOWN_S: &str = "d_hc_down_s_ptrs";
/// `S_HC_UP` slot 192: `hc_attn_up` / `hc_ffn_up` / `hc_head_up`.
pub(crate) const T_HC_UP: &str = "d_hc_up_ptrs";
/// `S_HC_UP` slot 193: the matching scale banks.
pub(crate) const T_HC_UP_S: &str = "d_hc_up_s_ptrs";
/// `S_HC_UP` slot 197: `hc_attn_inject` / `hc_ffn_inject`; entry `[96]` is
/// unread (the head tap has no inject, `fused_st_hc_up.rs:32-34`), so the
/// table is 97 wide with a zero tail rather than 96.
pub(crate) const T_HC_INJECT: &str = "d_hc_inject_ptrs";
/// MoE tier banks are `48 layers x 3 tiers` (gate, up, down) and `S_MOE_GU`
/// indexes them with `l*3` / `l*3+1` (`fused_st_moe_gu.rs:14-19`).
pub(crate) const TIER_TABLE_U64: usize = FFN_LAYERS * 3; // 144
/// `S_HC_DOWN` slot 139 `A_CTR_HEAD`: a counter bank with the SAME shape as
/// `d_down_ctr` (`u64[80*16]`, native_engine.rs:2418) but its own storage. The
/// head tap folds after 10 arrivals, the layer taps after 20, and sharing one
/// monotone counter would leave it mis-aligned mod 20 for the next token
/// (`fused_st_hc_down.rs:55-60`, `head-taps.md` §7.2). Never bind
/// `d_down_ctr` here.
///
/// HANDOFF ONLY since wave 2: slot 139 is written by `fused_args_hc`, and
/// `native_engine.rs:8162-8164` allocates this bank exactly once
/// (`add_device_table(stream, &vec![0u64; ffn::CTR_HEAD_U64])`) and passes it to
/// `install_ffn_operands`. The blob owner must route that same address to
/// `HcBuffers::down_ctr_head` — a second allocation is the failure mode this
/// constant exists to prevent.
pub(crate) const CTR_HEAD_U64: usize = DOWN_ROW_BLOCKS * 16; // 1280

/// `stage_sync` (rustgpu/src/main.rs:2700-2790) indexes its counters as
/// `done[stage * STAGE_STRIDE]` and
/// `grp[(stage * STAGE_GROUPS + bx / FOLD) * STAGE_STRIDE]`, with `FOLD = 8`
/// (main.rs:2725) and `STAGE_STRIDE = 16` u64 per 128-byte line (main.rs:2721).
/// `fused_decode`'s `b!()` macro always passes `stage = 0` (fused.rs:276), and
/// the router's internal boundaries pass `stage = 0` too (`boundary()` in
/// `fused_st_moe_router.rs`), so ONE `done` line is live for the whole launch.
pub(crate) const STAGE_STRIDE: usize = 16;

// ---------------------------------------------------------------------------
// Boundary constants: fused.rs (the contract) vs PROGRAM-ORDER §3 (stale).
// ---------------------------------------------------------------------------

/// Boundaries per layer — `fused.rs:237 BPL_DECODE`. 18 lead-side `b!()` calls
/// (3 attn hc `fused.rs:535-537` + 5 branch `:542-546` **xor** `:548-552` +
/// out_proj `:557` + post-attn mix `:558` + 3 ffn hc `:562-564` + gateup `:572`
/// plus router close `:608` + GU `:610` + DOWN `:611` + post-MoE mix `:612`) plus
/// the router's 2 internal barriers (`fused.rs:239 ROUTER_INTERNAL`, billed by
/// the lead's `k += ROUTER_INTERNAL` at `fused.rs:580`, never by a `b!()`) = 20.
/// PROGRAM-ORDER §3:76 still says 17: it counts the FFN hc_mix triple as ONE
/// boundary (row 11; the wired `hc_mix` at `moe_stages_cert` is three launches,
/// +2) and folds `router_sh_gateup` into the router row instead of giving
/// S_MOE_GATEUP its own interval (+1). 17 + 3 = 20.
pub(crate) const FUSED_BPL: u64 = crate::fused_profile::BPL_DECODE as u64;
pub(crate) const FUSED_BPL_QSA: u64 = crate::fused_profile::BPL_QSA as u64;
pub(crate) const FUSED_BPL_GDN: u64 = crate::fused_profile::BPL_GDN as u64;
/// Layer 1's PLE block and the head tail (`fused.rs:241 PLE_STAGES`,
/// `fused.rs:243 TAIL_STAGES`).  DERIVED, not typed, and read from the ONE host
/// authority for the launch shape: `fused_profile` now names both
/// (`lib.rs:137 PLE_STAGES = 5`, `lib.rs:141 TAIL_STAGES = 7`) and its
/// `n_bound_decode` (`lib.rs:148`) carries no typed `+ 5 + 7` any more.  The
/// previous source, `fused_args_tail` (`:239`, `:241`), is a `fused_args_*`
/// file — exactly the place `lib.rs:159` says must read the profile instead of
/// owning a copy — so its literals are pinned here rather than inherited.
pub(crate) const FUSED_PLE_STAGES: u64 = crate::fused_profile::PLE_STAGES as u64;
pub(crate) const FUSED_TAIL_STAGES: u64 = crate::fused_profile::TAIL_STAGES as u64;
const _: () = assert!(
    FUSED_PLE_STAGES == crate::fused_args_tail::PLE_STAGES as u64
        && FUSED_TAIL_STAGES == crate::fused_args_tail::TAIL_STAGES as u64,
    "the tail half must execute the PLE and head-tail blocks this mirror counts; a split is a \
     build error here, not a barrier spin at replay 2"
);
/// Boundaries completed before layer `l` starts: `1 + 20*l + 5*[l >= 2]`, the
/// 5 being layer 1's PLE block (`fused.rs:75`, and `fused.rs:658-660`
/// `n_bound_decode`'s `n_layers >= 2` guard).
pub(crate) const fn fused_k0(l: u64) -> u64 {
    let n_qsa = l / 4;
    let n_gdn = l - n_qsa;
    crate::fused_profile::EMBED_STAGES as u64
        + n_qsa * FUSED_BPL_QSA
        + n_gdn * FUSED_BPL_GDN
        + if l >= 2 { FUSED_PLE_STAGES } else { 0 }
}
/// The router's internal barriers complete at `k_base + 1` / `k_base + 2` with
/// `k_base = K0(l) + PRE_ROUTER_BOUNDARIES` — 14 boundaries precede its first
/// body on this generation: 3 attn hc + 5 branch + out_proj + mix + 3 ffn hc +
/// gateup.  The offset is NOT typed here.  It arrives through
/// `fused_args_moe::ROUTER_K_OFF`, which is a read of
/// `crate::fused_profile::PRE_ROUTER_BOUNDARIES` — the host mirror of the
/// device's own derived `PRE_ROUTER_BOUNDARIES` (`rustgpu/src/kernels/fused.rs`,
/// summed from its `LEAD_B_*` region consts, which read `MERGE_M23_LANDED` and
/// `MERGE_M6_LANDED`).  rustgpu is a separate workspace this crate cannot import
/// (S04), so that mirror is the only way this offset can move WITH a rung: the
/// claim this comment used to carry — that `PRE_ROUTER_BOUNDARIES` "is NOT a
/// host constant" and `fused_profile` "has nothing here to take it from" — was
/// written before the mirror existed and is false on this tree, where
/// `fused_profile::PRE_ROUTER_BOUNDARIES` is ladder-derived and pinned equal to
/// the device's 14.
pub(crate) const fn fused_router_k_base(l: u64) -> u64 {
    fused_k0(l) + crate::fused_args_moe::ROUTER_K_OFF
}
/// `A_KSTAGE` = the layer-0 value, `K0(0) + 14 = 15`. Baked but UNREAD:
/// `fused_st_moe_router.rs::run(cx, _l, k_base)` takes the lead's running
/// counter, because the program is non-uniform (layer 1 carries the PLE
/// block) so `A_KSTAGE + l*A_BPL` drifts by 5 from layer 2 on.  DERIVED from the
/// function it is defined to equal (the pin below, `FUSED_A_KSTAGE ==
/// fused_router_k_base(0)`, is now true by construction and survives only to
/// document that): the literal 15 was a second copy that could rot.
pub(crate) const FUSED_A_KSTAGE: u64 = fused_router_k_base(0); // == 15
/// `A_NBOUND` = embed 1 + `BPL_DECODE` per layer + the PLE block + the head
/// tail, all derived below; the arithmetic is the device's
/// (`fused.rs` `n_bound_decode`), the number is whatever that walk says.
/// `A_NBOUND`: the boundaries the base decode launch EXECUTES, DERIVED — never a
/// typed number in this file. Same closed form as the device
/// (`fused.rs` `n_bound_decode`, `BPL_DECODE` per layer) and cross-checked
/// against `fused_profile::n_bound_decode` below, so a drift is a compile error
/// rather than a barrier spin. This slot IS read
/// (`fused_st_moe_router.rs::run`, `cx.a64(A_NBOUND)`) and must equal
/// `fused_decode`'s `n_bound` argument, or every internal spin target is stale
/// and the launch deadlocks on the router's first boundary.
pub(crate) const FUSED_N_BOUND: u64 = n_bound_decode_rs(FFN_LAYERS as u64);
const _: () = assert!(
    crate::fused_profile::LAYERS as usize == FFN_LAYERS,
    "this file bakes the served profile's layer count; another FFN_LAYERS makes FUSED_N_BOUND \
     the count of a program that is not the one launched"
);
const _: () = assert!(
    FUSED_N_BOUND == crate::fused_profile::n_bound_decode(crate::fused_profile::LAYERS) as u64,
    "fused_args_ffn's A_NBOUND is not the profile's/device boundary count for the launch"
);
/// The router's per-layer internal barriers: the difference between the device's
/// `BPL_DECODE` and the lead-side `b!()` walk the MoE half counts, so the two
/// halves cannot name their own per-layer number.
pub(crate) const ROUTER_INTERNAL_BPL: u64 = FUSED_BPL - crate::fused_args_moe::FUSED_BPL;
/// The LEAD-SIDE SUBTOTAL of the same walk — the count you get when the router's
/// `ROUTER_INTERNAL_BPL` per-layer barriers (billed by the lead's
/// `k += ROUTER_INTERNAL`, not by a `b!()`) are left out. It is the number
/// `fused_args_moe.rs` calls its `FUSED_N_BOUND`, and it is NOT a value slot 1027
/// may ever carry: the router prices its own two internal targets from
/// `A_NBOUND`, so feeding it the subtotal under-counts replay N by
/// `(N-1) * ROUTER_INTERNAL_BPL * FFN_LAYERS` boundaries and hangs the launch
/// instead of differing. Named here, with the bridge asserted, so no reader can
/// mistake a subtotal for the launch count.
pub(crate) const FUSED_LEAD_ONLY_N_BOUND: u64 =
    FUSED_N_BOUND - ROUTER_INTERNAL_BPL * (FFN_LAYERS as u64);
const _: () = assert!(
    FUSED_LEAD_ONLY_N_BOUND + ROUTER_INTERNAL_BPL * FFN_LAYERS as u64 == FUSED_N_BOUND,
    "the MoE half's lead-side subtotal plus the router's internal barriers must be EXACTLY \
     the launch's A_NBOUND"
);
const _: () = assert!(
    FUSED_LEAD_ONLY_N_BOUND == crate::fused_args_moe::FUSED_N_BOUND,
    "the MoE half's FUSED_N_BOUND is this walk's LEAD-SIDE SUBTOTAL, not the launch count: if \
     the two ever stop being related this way, it must stop being baked into A_NBOUND there"
);
const _: () = assert!(FUSED_A_KSTAGE == fused_router_k_base(0));
// ---- COMPOSE GUARD (K10) --------------------------------------------------
// This constant is not only the launch argument's twin, it is ALSO the router
// port's private copy of the barrier base: `fused_st_moe_router.rs:397` rebuilds
// `let target = (e * n_bound + k_base + j) * FUSED_INC;` from `cx.a64(A_NBOUND)`
// (`:680`) and an `epoch` word it re-loads itself (`:396`). So the slot is only
// correct for the launch shape it names — a STANDALONE decode leg, where the
// kernel's `n_bound` argument and this 973 are the same number.
//
// In a COMPOSED launch (`decode_round` then `draft_round` in one entry) the
// launch total is the decode-leg count PLUS the draft leg's, the lead's base is
// `epoch * total`, and any FFN-side port that re-derives the base from a baked
// constant is off by `epoch * draft_count` from the second replay on — a spin,
// not a wrong answer. Two rules, both this file's:
//   * a composed stamp must carry the launch TOTAL, and it must be DERIVED
//     (draft boundaries + this 973), never copied;
//   * `k0` shifts every decode-leg port's absolute `k_base` by the same amount,
//     so the lead's running `k` — which `run(cx, _l, k_base)` already takes — is
//     the only legal source for a stage's barrier index, never
//     `A_KSTAGE + l * A_BPL`. That is why 1028/1029 stay inert.
// Pinned: no port-internal boundary may occupy the `k == n_bound` slot, or the
// epoch advances twice per launch. The last router internal is
// `K0(47) + 14 + ROUTER_INTERNAL`; the launch's last is the tail's `lm_reduce`.
const _: () = assert!(
    fused_router_k_base(FFN_LAYERS as u64 - 1) + 2 < FUSED_N_BOUND,
    "a router-internal boundary must never claim the launch's `last` slot"
);

// ---- COMPOSE WORDS (W08) --------------------------------------------------
// The block above prices a STANDALONE decode leg. A composed launch runs
// `draft_round` then `decode_round` in ONE entry (COMPOSE.md §2.4, PLAN S2), so
// the counters the FFN-side ports rebuild are a different number, and the two
// must never be confused:
//   * slot 1027 (`A_NBOUND`) stays the BASE 973. It is the launch argument's
//     twin for `fused_decode` and `fused_barrier`, and COMPOSE.md §2.3 item 3
//     forbids editing any host mirror to the composed count;
//   * the composed total is a NEW derived quantity with one authority — the sum
//     of the two existing device counts, never a literal, never copied;
//   * `k0` shifts every decode-leg stage's ABSOLUTE boundary by the draft leg's
//     count, so the composed `k_base` is `fused_router_k_base(l) + draft`, and
//     the launch's `last` is the decode tail's `lm_reduce` at that total. The
//     draft leg's own last boundary sits at `k = draft` < total, so it cannot
//     claim `last` either and the epoch advances exactly once per launch.
/// The draft leg's boundary count for the served drafter depth, DERIVED from
/// the profile's own authority (`fused_profile::n_bound_draft`, the device
/// mirror of `fused_draft.rs`) — the same call K09's head builder uses, so the
/// two halves cannot invent two different numbers.
pub(crate) const FUSED_DRAFT_N_BOUND: u64 =
    crate::fused_profile::n_bound_draft(crate::fused_profile::DRAFT_LAYERS) as u64;
/// The composed launch's boundary count: decode leg + draft leg.
pub(crate) const fn n_bound_composed_rs(n_layers: u64) -> u64 {
    n_bound_decode_rs(n_layers) + FUSED_DRAFT_N_BOUND
}
pub(crate) const FUSED_N_BOUND_COMPOSED: u64 = n_bound_composed_rs(FFN_LAYERS as u64);
const _: () = assert!(
    FUSED_N_BOUND_COMPOSED == FUSED_N_BOUND + FUSED_DRAFT_N_BOUND,
    "the composed count must be the SUM of the two device authorities"
);
const _: () = assert!(
    FUSED_N_BOUND_COMPOSED > FUSED_N_BOUND,
    "composition adds boundaries; a total that is not larger is a copied number"
);
/// The same sum K09 derives in `fused_args_head.rs` (`N_BOUND_TOTAL_COMPOSED`),
/// from the same two authorities, so neither half can invent its own total.
const _: () = assert!(
    FUSED_N_BOUND_COMPOSED
        == crate::fused_profile::N_BOUND as u64
            + crate::fused_profile::n_bound_draft(crate::fused_profile::DRAFT_LAYERS) as u64,
    "the composed total is the profile's own base count plus the profile's own draft count"
);
/// The same shift for the router's two internal barriers — the absolute `k`
/// values a composed launch publishes on `done[0]`.
pub(crate) const fn fused_router_k_base_composed(l: u64) -> u64 {
    fused_router_k_base(l) + FUSED_DRAFT_N_BOUND
}
const _: () = assert!(
    fused_router_k_base_composed(FFN_LAYERS as u64 - 1) + 2 < FUSED_N_BOUND_COMPOSED,
    "a router-internal boundary must never claim the COMPOSED launch's `last` slot"
);
const _: () = assert!(
    FUSED_DRAFT_N_BOUND < FUSED_N_BOUND_COMPOSED,
    "the draft leg's own last boundary must not claim the composed launch's `last`"
);

/// `n_bound_decode` mirrored from `fused.rs`
pub(crate) const fn n_bound_decode_rs(n_layers: u64) -> u64 {
    let n_qsa = n_layers / 4;
    let n_gdn = n_layers - n_qsa;
    crate::fused_profile::EMBED_STAGES as u64
        + n_qsa * FUSED_BPL_QSA
        + n_gdn * FUSED_BPL_GDN
        + FUSED_PLE_STAGES
        + FUSED_TAIL_STAGES
}
pub(crate) const FUSED_N_BOUND_FUSED_RS: u64 = n_bound_decode_rs(FFN_LAYERS as u64);
const _: () = assert!(FUSED_N_BOUND_FUSED_RS == FUSED_N_BOUND);

/// Boundaries the body actually issues, counted from the `b!()` calls
/// themselves: 1 embed + 48 x (lead-side `FUSED_BPL` + router-internal
/// `ROUTER_INTERNAL`) + `FUSED_PLE_STAGES` + `FUSED_TAIL_STAGES`. Equal to
/// `n_bound_decode`, which is the condition for `k == n_bound` to fire exactly
/// once, on the last boundary (the `b!()` macro at `fused.rs:510-516` passes
/// `k == n_bound` as `last`, and its walk comment `fused.rs:496-507` prices the
/// same lead-side + router-internal split, so an off-by-one here means the epoch
/// never advances and the second replay spins).
///
/// The `(18 + 2)` that stood here typed the PRE-LADDER walk. Both terms now come
/// from the MoE half, which derives them from `fused_profile`'s MERGE ladder, so
/// landing a rung moves this b!()-count and the closed form in `FUSED_N_BOUND`
/// together, instead of tripping the assert below with a number that no longer
/// describes any program.
pub(crate) const FUSED_N_BOUND_BODY: u64 = {
    let n_qsa = (FFN_LAYERS as u64) / 4;
    let n_gdn = (FFN_LAYERS as u64) - n_qsa;
    crate::fused_profile::EMBED_STAGES as u64
        + n_qsa * FUSED_BPL_QSA
        + n_gdn * (crate::fused_args_moe::FUSED_BPL + crate::fused_args_moe::ROUTER_INTERNAL)
        + FUSED_PLE_STAGES
        + FUSED_TAIL_STAGES
};
const _: () = assert!(FUSED_N_BOUND_BODY == FUSED_N_BOUND);

// ---------------------------------------------------------------------------
// Slot names, one module per stage, matching each stage file's `A_*` spelling.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// S_HC_NORM (1) / S_HC_DOWN (2) / S_HC_UP (3): NOT THIS FILE'S BLOCK ANY MORE.
// The slot maps and the fill of words 64..256 (30 words: 64..68, 128..139,
// 192..204) belong to `crate::fused_args_hc` — see its `hc_norm`/`hc_down`/
// `hc_up` modules, `HC_SLOTS`, `HC_WINDOWS` and `fill_fused_args_hc`. Wave 2
// slice 10 deleted the duplicate that lived here (old lines 357-405 and the
// three matching `set()` sections); `tests::
// hc_block_is_gone_and_the_owner_reproduces_it` shows the owner writes the same
// 30 words with the same values, and `S_COMBINE` (4) below still points slot
// 259 at the SAME `hc_norm` bank that fills slot 66.
// ---------------------------------------------------------------------------

pub(crate) mod combine {
    use super::*;
    pub(crate) const SID: usize = S_COMBINE;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 256
    pub(crate) const A_RES: usize = BASE;
    pub(crate) const A_BLOCK_OUT: usize = BASE + 1;
    pub(crate) const A_INJECT: usize = BASE + 2;
    pub(crate) const A_NORM: usize = BASE + 3;
    pub(crate) const A_XN: usize = BASE + 4;
    pub(crate) const A_DIM: usize = BASE + 5;
    pub(crate) const A_EPS: usize = BASE + 6;
}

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
    /// [A1]'s input: the 512 logits S_MOE_GATEUP wrote (`d_router_logits`).
    pub(crate) const A_LOGITS: usize = BASE + 21;
    /// [A2]'s outputs, the NVFP4 activation codes/scales S_MOE_GU reads as its
    /// own slots 1092/1093.
    pub(crate) const A_A4: usize = BASE + 22;
    pub(crate) const A_ASC: usize = BASE + 23;
}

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
}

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
}

/// DERIVED when slice 9's port was still missing — that premise is
/// SUPERSEDED: `rustgpu/src/kernels/fused_st_moe_shdown.rs` now exists, and
/// `fused.rs:188-192` explicitly removes S_MOE_SHDOWN (26) (and S_QUANT_SHARED
/// (36)) from that file's "NOT IN THIS PROGRAM" list, because both are wired as
/// the barrier-free tails of the router's +17 interval (`fused.rs:96-97`, called
/// at `fused.rs:607`). The eager body this window prices is
/// `gemv_nv_row4(model, &cm.sh_down[l], &cm.sh_down_s[l], &d_sh_m, &d_sh_out,
/// 2560, 640)` (`moe_stages_cert` tstage 30, native_engine.rs:9068-9069; the
/// wrapper at :3654-3670 launches `cfg1((m,1,1),(128,1,1))` with
/// `[w, sc, x, out, m, k]`).
///
/// The slot order below copies `fused_st_out_proj.rs:125-131`
/// (`A_W, A_S, A_X, A_O, A_N, A_K`), the port of that SAME
/// `gemv_nvfp4_row4` kernel — written as a guess, now CONFIRMED: the landed
/// header's ARG PLAN (`fused_st_moe_shdown.rs:102-112`) names this module as its
/// source and keeps the same `[w, sc, x, out, m, k]` order, so the window is the
/// 6-slot copy its header says it is. Both spellings of the row count stay
/// exported (`A_M` = `A_N` = BASE+4).
///
/// BOUNDARY GEOMETRY (contract-correct, and it retires the note it used to
/// contradict): when this paragraph was written, the pre-compose prose in
/// `fused.rs` priced the port as one extra interval after +17 — a per-layer
/// count one above the frozen 20, hence a token total above 973 — and this list
/// flagged the two as irreconcilable. The counterfactual is SUPERSEDED, not
/// pending, and its number is not printable (`NBOUND.md` §1): `fused.rs:131-143`
/// now states `BPL_DECODE = 20` (`fused.rs:237`) with
/// `n_bound_decode(48) = 973` (`fused.rs:658-660`, asserted `fused.rs:671-672`;
/// `CONTRACT.md:19`) as the ONLY pair this program has ever been wired with, and
/// the body bills one interval for the whole +17 group — three stage bodies, one
/// close: `fused_st_moe_router::run` + `k += ROUTER_INTERNAL` at `fused.rs:579-580`,
/// quant_shared at `fused.rs:590`, shdown at `fused.rs:607`, the single `b!()` at
/// `fused.rs:608`, with `fused.rs:508-509` stating "the two wired tails add
/// nothing to `k`". So the one interval that carries this stage is already among
/// the 20 boundaries per layer — the +17 close `b!()` at `fused.rs:608`, which
/// `MERGE-PLAN.md:70` bills as `none — already a 3-body interval` for the
/// "+17 close {router[C], quant_shared, shdown}" row.
/// Note the merge this paragraph first assumed (`hc_norm(ffn) + moe_shdown`, old
/// wave-1 M4) is REJECTED at `MERGE-PLAN.md:130`, because shdown reads `d_sh_m`
/// that S_MOE_GATEUP publishes one interval later — folding it there would leak
/// the previous layer's gateup output. Landing slice 9 therefore must NOT bump
/// `FUSED_BPL`/`FUSED_N_BOUND`: a stamp that differs from what the body executes
/// is a hang, not a diff (`NBOUND.md` §0), and `A_NBOUND` (slot 1027) plus
/// `fused_decode`'s `n_bound` argument have to keep agreeing on the frozen 973
/// (`fused_args.rs:415-418`, `native_engine.rs:8152`). Nothing left to report.
pub(crate) mod moe_shdown {
    use super::*;
    pub(crate) const SID: usize = S_MOE_SHDOWN;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 1664
    /// `cm.sh_down[l]` — layer-blind as filled (see [`FfnLayer0`]); slice 9 DID
    /// move to `cx.wt[l*84 + MG_W_SHD_W(17)]` the way S_MOE_DOWN and
    /// S_MOE_GATEUP did (`fused_st_moe_shdown.rs:357-360`), which makes this slot
    /// the inert reservation its header marks it (`:218-221`).
    pub(crate) const A_W: usize = BASE;
    /// `cm.sh_down_s[l]` (`wt[l*84 + MG_W_SHD_S(18)]` under the same route).
    pub(crate) const A_SC: usize = BASE + 1;
    /// `d_sh_m` — written by S_MOE_GATEUP's shared arm (slot 2245).
    pub(crate) const A_X: usize = BASE + 2;
    /// `d_sh_out` — consumed by S_MOE_DOWN's finalize add (slot 1159).
    pub(crate) const A_OUT: usize = BASE + 3;
    /// Row count `m` = HIDDEN = 2560; `fused_st_out_proj.rs` spells it `A_N`.
    pub(crate) const A_M: usize = BASE + 4;
    /// Reduction depth `k` = 640 (`MOE_SH_N`).
    pub(crate) const A_K: usize = BASE + 5;
}

/// `S_QUANT_SHARED = 36` — slice 10's port of `quantize_a4_shared`
/// (`rustgpu/src/main.rs:656-691`), the act-quant that fills `d_a4`/`d_asc` for
/// S_MOE_GU. DOCUMENTED, NOT FILLED: the file does not exist yet, so no header
/// fixes its slot order and this module invents none (CONTRACT: "it does not
/// edit another agent's file or invent a second value").
///
/// What it needs, and where each value already lives in the snapshot (the wired
/// launch is `.arg(&model.d_cur).arg(&model.d_a4).arg(&model.d_asc).arg(&10i32)
/// .arg(&2560i32)` at native_engine.rs:9063-9065, grid (40,1,1) x block (4,1,1),
/// with `ki = k/64 = 40` == grid.x):
///
/// | slot | operand | host source | already reachable |
/// |---|---|---|---|
/// | 2304+0 | `x` f32[2560] | `model.d_cur` | `bufs.cur` (also slot 1031) |
/// | 2304+1 | `a4` u8 out | `model.d_a4` | `bufs.a4` (also slot 1046) |
/// | 2304+2 | `asc` u8 out | `model.d_asc` | `bufs.asc` (also slot 1047) |
/// | 2304+3 | `m_blocks` = 10 | `10i32` = `A_NSEL` | `o.n_sel` (slot 1036) |
/// | 2304+4 | `k` = 2560 | `2560i32` = `A_DIM` | `HIDDEN` (slot 1035) |
///
/// So stage 36 needs NO new allocation and no pointer the snapshot does not
/// already carry — the test [`tests::stage36_operands_are_reachable`] proves it
/// against the installed-type struct. Slice 10 must still publish the ARG PLAN
/// (and slice 11's router must then drop its [A2] copy, freeing slots
/// 1031/1035/1036/1046/1047 from that role) before these five words are
/// written; the window 2304..2368 also presumes the blob reaches at least the
/// [`BLOB_U64`] = 2368-word DECODE band — the orchestrator's frozen blob is the
/// 6144-word [`CONTRACT_BLOB_U64`], so the window exists with room for the whole
/// prefill band above it.
pub(crate) mod quant_shared {
    use super::*;
    pub(crate) const SID: usize = S_QUANT_SHARED;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 2304
    /// The highest slot the documented plan reaches; the rest of the window is
    /// reserved.
    pub(crate) const A_LAST: usize = BASE + 4;
}

pub(crate) mod combine_mega {
    use super::*;
    pub(crate) const SID: usize = S_COMBINE_MEGA;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 2048
    pub(crate) const A_RES: usize = BASE;
    pub(crate) const A_BLOCK_OUT: usize = BASE + 1;
    pub(crate) const A_INJECT: usize = BASE + 2;
    pub(crate) const A_OUT: usize = BASE + 3;
    pub(crate) const A_DIM: usize = BASE + 4;
    // ---- WE-F2 per-layer residual fingerprint (`AKS_RESFP`) ----------------
    // Slot 2053 = the 6th word of this stage's window. It was UNWRITTEN before
    // the instrument (this file's `set` calls stop at A_DIM, and
    // `fused_args_moe.rs`'s duplicate map + `WRITTEN` ledger list exactly the
    // five rows above, which is why adding a const here changes neither the
    // 77-row ledger nor its "only the slots in WRITTEN changed" test: the
    // ledger tracks what a FILL writes, and no fill writes this word).
    // `native_engine.rs::fused_args_build` stamps it, through
    // `FusedArgs::with_blob_mut` + `refreeze_static`, ONLY when `AKS_RESFP` is
    // on; every other boot leaves it at the `fill(0)` value, i.e. a null
    // pointer, and the kernel's fingerprint branch is never entered. No
    // existing index shifted. Device authority:
    // `rustgpu/src/kernels/fused_st_combine_mega.rs:153-176`.
    pub(crate) const A_RESFP: usize = BASE + 5;
    /// Rows the stage writes: one per combine tap, 2 x every layer (post-attn
    /// tap `l`, post-MoE tap `FFN_LAYERS + l`). Must equal the device's
    /// `RESFP_TAPS`; a host that read fewer words than the kernel wrote would
    /// silently truncate the profile, so the equality is pinned to `LAYERS`.
    pub(crate) const RESFP_TAPS: usize = 2 * FFN_LAYERS;
    /// f64 words per row: `[0] sum`, `[1] sum of squares`, `[2] element count`.
    /// The count is the self-check: it must come back as `4 * HIDDEN` (10240)
    /// for every tap, which is what proves the bank row was filled by exactly
    /// the 40x256 coverage this stage has rather than by half of it twice.
    pub(crate) const RESFP_COLS: usize = 3;
    /// The bank's length in f64 words, i.e. what the host allocates, zeroes and
    /// reads back. 96 x 3 x 8 B = 2304 B.
    pub(crate) const RESFP_WORDS: usize = RESFP_TAPS * RESFP_COLS;
    // The stamped word must stay inside this stage's own 64-word window, and the
    // row count must stay a whole number of taps of 48 layers.
    const _: () = assert!(A_RESFP < (SID + 1) * ARG_STRIDE);
    const _: () = assert!(RESFP_TAPS == 96 && RESFP_WORDS == 288);
}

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
}

// ---------------------------------------------------------------------------
// Window invariants (CONTRACT.md "Blob = D_MAX * ARG_STRIDE"; fused.rs:44-45
// "Each stage owns a disjoint 64-slot block, so no two stages can collide").
// Every constant is named so a renumbered base or an offset past 64 fails the
// build instead of silently corrupting a neighbour's operands; the same values
// are re-checked at run time by `tests::no_sid_window_collision_or_cross_sid_write`.
// ---------------------------------------------------------------------------

/// The SIDs whose windows this file writes, and the three it zeroes.
/// 1/2/3 are gone from this list: `fused_args_hc` owns them (see
/// [`HC_DELEGATED_SIDS`]), which is also why `fill` no longer CLEARS them.
pub(crate) const OWNED_SIDS: &[usize] = &[
    S_COMBINE,
    S_MOE_ROUTER,
    S_MOE_GU,
    S_MOE_DOWN,
    S_MOE_SHDOWN,
    S_COMBINE_MEGA,
    S_MOE_GATEUP,
];

/// The three hyper-connection windows this file used to duplicate and now
/// delegates to `crate::fused_args_hc`. Named as data so the const assert below
/// and the tests can prove this builder never writes or clears them.
pub(crate) const HC_DELEGATED_SIDS: &[usize] = &[S_HC_NORM, S_HC_DOWN, S_HC_UP];

/// `(SID, BASE, highest slot written)` for every window `fill` touches.
const WRITTEN_WINDOWS: [(usize, usize, usize); 7] = [
    (combine::SID, combine::BASE, combine::A_EPS),
    (router::SID, router::BASE, router::A_ASC),
    (moe_gu::SID, moe_gu::BASE, moe_gu::A_SPK),
    (moe_down::SID, moe_down::BASE, moe_down::A_SPLIT_K),
    (moe_shdown::SID, moe_shdown::BASE, moe_shdown::A_K),
    (combine_mega::SID, combine_mega::BASE, combine_mega::A_DIM),
    (moe_gateup::SID, moe_gateup::BASE, moe_gateup::A_SH_M),
];

const _: () = {
    // (a) geometry: a base is its SID times the stride, and 64 words per stage.
    let mut i = 0;
    while i < WRITTEN_WINDOWS.len() {
        let (sid, base, hi) = WRITTEN_WINDOWS[i];
        assert!(
            base == sid * ARG_STRIDE,
            "window base is not SID * ARG_STRIDE"
        );
        assert!(sid < S_MAX, "written stage id is outside the base program");
        // (b) no cross-SID write: the highest slot stays inside its own block,
        // which is only true if the offset never reaches ARG_STRIDE.
        assert!(
            hi < base + ARG_STRIDE && hi >= base,
            "a slot leaves its stage window"
        );
        assert!(hi / ARG_STRIDE == sid, "a slot belongs to another stage");
        // (c) no SID window collision with the drafter band: base ids are all
        // below D_BASE, so nothing this file writes can reach word 4096.
        assert!(sid < D_BASE, "a base stage id collides with a drafter id");
        i += 1;
    }
    // (d) the SIDs this file owns are pairwise distinct (so no two of its
    // windows can ever overlap).
    let mut a = 0;
    while a < WRITTEN_WINDOWS.len() {
        let mut b = a + 1;
        while b < WRITTEN_WINDOWS.len() {
            assert!(
                WRITTEN_WINDOWS[a].0 != WRITTEN_WINDOWS[b].0,
                "duplicate SID"
            );
            b += 1;
        }
        a += 1;
    }
    // (e) blob arithmetic: 37 base windows inside the frozen 6144-word blob,
    // and the whole base band strictly below the drafter band.
    assert!(BLOB_U64 == S_MAX * ARG_STRIDE);
    assert!(CONTRACT_BLOB_U64 == D_MAX * ARG_STRIDE && CONTRACT_BLOB_U64 == 6144);
    assert!(BASE_REGION_U64 == D_BASE * ARG_STRIDE && BASE_REGION_U64 == 4096);
    assert!(BLOB_U64 == 2368 && BLOB_U64 <= BASE_REGION_U64);
    assert!(
        S_QUANT_SHARED == S_MAX - 1,
        "S_QUANT_SHARED must be the top base id"
    );
    assert!(
        quant_shared::A_LAST < BLOB_U64,
        "stage 36 window needs a 2368-word blob"
    );
    assert!(
        moe_gateup::A_SH_M < BASE_REGION_U64,
        "a base write reaches 4096+"
    );
    // (f) the hc delegation: none of the three hyper-connection windows may be
    // written OR cleared by this file any more. If the block is ever pasted
    // back, or a delegated SID reappears in OWNED_SIDS, the build fails here
    // instead of producing two authorities over words 64..256.
    let mut h = 0;
    while h < HC_DELEGATED_SIDS.len() {
        let sid = HC_DELEGATED_SIDS[h];
        let mut w = 0;
        while w < WRITTEN_WINDOWS.len() {
            assert!(WRITTEN_WINDOWS[w].0 != sid, "the hc block came back");
            w += 1;
        }
        let mut o = 0;
        while o < OWNED_SIDS.len() {
            assert!(OWNED_SIDS[o] != sid, "a delegated hc SID is still owned");
            o += 1;
        }
        h += 1;
    }
    // The one HC value this file still writes: S_COMBINE slot 259, the SAME
    // u64[97] norm bank the owner puts in slot 66.
    assert!(combine::A_NORM == S_COMBINE * ARG_STRIDE + 3);
};

// ---------------------------------------------------------------------------
// Operands.
// ---------------------------------------------------------------------------

/// Every device address the FFN windows need, as raw `u64`s.
///
/// The field docs give the host expression that produces the value today, in
/// `native_engine.rs` of the tree this file was written against (line numbers
/// drift: the mega block moved ~+345 while this file was being written, so
/// trust the function names).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FfnBuffers {
    /// `model.d_res_hc` (`dt[1]`), f32[4*HIDDEN].
    pub res_hc: u64,
    /// `model.d_xn` (`dt[3]`), f32[4*HIDDEN].
    pub xn: u64,
    /// `model.d_lo` (`dt[4]`), f32[HC_LR = 320].
    pub lo: u64,
    /// `model.d_cur` (`dt[2]`), f32[HIDDEN].
    pub cur: u64,
    /// `model.d_gate` (`dt[7]`), f32[4*HIDDEN]; head-up output tap.
    pub gate: u64,
    /// `model.d_inject` (`dt[5]`), f32[4].
    pub inject: u64,
    /// `model.d_hc_part` (`build_mega` dt has no slot; allocated at
    /// native_engine.rs:2415 as f32[320*8]) — the inject partials.
    pub hc_part: u64,
    /// `model.d_inj_ctr` (:2416), u64[16*4].
    pub inj_ctr: u64,
    /// `model.d_down_ctr` (:2418), u64[80*16]; layer taps only.
    pub down_ctr: u64,
    /// NEW `u64[80*16]` zeroed bank ([`CTR_HEAD_U64`]) for the head tap.
    pub down_ctr_head: u64,
    /// `model.d_partials` (:2421), f32[4 Mi]; `hc_mix` binds its first
    /// `320*20 = 6400` words, whose base is the flat base of the allocation.
    pub partials: u64,
    /// `model.d_attn_out` (`dt[6]`), f32[HIDDEN]: the block output the combines
    /// mix in, and MoE down's `final_out`.
    pub attn_out: u64,
    /// `model.d_router_logits` (`dt[25]`, :2420), f32[512].
    pub router_logits: u64,
    /// `model.d_slot` (`dt[26]`), i32[10].
    pub slot: u64,
    /// `model.d_rweights` (`dt[27]`), f32[10].
    pub rweights: u64,
    /// `model.d_a4` / `d_asc` (`dt[28]`, `dt[29]`), u8 act codes / scales.
    pub a4: u64,
    pub asc: u64,
    /// `model.d_a4_down` / `d_asc_down` (`dt[30]`, `dt[31]`).
    pub a4_down: u64,
    pub asc_down: u64,
    /// `model.d_gate_k1` / `d_up_k1` / `d_down_k1` (`dt[33]`, `dt[34]`,
    /// `dt[35]`), the split-K expert scratch.
    pub gate_k1: u64,
    pub up_k1: u64,
    pub down_k1: u64,
    /// `model.d_moe_m` (`dt[32]`), f32[10*640].
    pub moe_m: u64,
    /// `model.d_moe_nctr` (:2495), u64[max(LM_NCTR, 640*16)]; shared by GU and
    /// DOWN and never reset (both stage headers say so).
    pub moe_nctr: u64,
    /// `model.d_sh_m` (`dt[38]`, :2380), f32[640]: shared gate/up swiglu out.
    pub sh_m: u64,
    /// `model.d_sh_out` (`dt[39]`), f32[HIDDEN]: shared-expert down output.
    pub sh_out: u64,
    /// `model.d_moe_g` (`dt[40]`, :2382), f32 (scalar) inside a [10*640] bank:
    /// the shared gate scalar.
    pub moe_g: u64,
    /// `model.mu_el` / `mu_mo` / `mu_ms` / `mu_nk` / `mu_go` / `mu_gc` /
    /// `mu_gs` / `mu_ng` (:2498-2505), the union index banks the router's [B]
    /// and [C] write.
    pub mu_el: u64,
    pub mu_mo: u64,
    pub mu_ms: u64,
    pub mu_nk: u64,
    pub mu_go: u64,
    pub mu_gc: u64,
    pub mu_gs: u64,
    pub mu_ng: u64,
}

/// Device pointer banks that do not exist on the wired path and must be
/// allocated + uploaded by the orchestrator (`alloc_zeros::<u64>` +
/// `memcpy_htod`, the `build_mega` mechanism for `d_ple_shard_w`/`d_dt`/`d_wt`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FfnTables {
    /// u64[`HC_TABLE_U64`] -> slots 66 (`S_HC_NORM`) and 259 (`S_COMBINE`).
    pub hc_norm: u64,
    /// u64[97] -> slot 128.
    pub hc_down: u64,
    /// u64[97] -> slot 129.
    pub hc_down_s: u64,
    /// u64[97] -> slot 192.
    pub hc_up: u64,
    /// u64[97] -> slot 193.
    pub hc_up_s: u64,
    /// u64[97] -> slot 197 (`[96]` unread).
    pub hc_inject: u64,
    /// u64[`TIER_TABLE_U64`] -> slots 1088/1089/1090 (`S_MOE_GU`).
    pub tier_codes: u64,
    pub tier_scales: u64,
    pub tier_wscale: u64,
}

/// Everything that is not derivable from a table: the layer-varying weight
/// addresses the layer-blind stage bodies read straight out of a slot.
///
/// The per-layer divergence has moved twice since this struct was written, and
/// only ONE field pair is live now:
///   * `fused_st_moe_down.rs` reads its tier-2 trio from the fused weight table
///     (`cx.wt[l*MG_W_STRIDE(84) + MG_W_T2C/T2S/WS2]`, header :27-37, body
///     `:126-129`), so slots 1152/1153/1158 are INERT reservations and the old
///     "single-layer launch only" limit (`bind/moe_down.md`:81) is gone. The
///     trio is still exported so a host that has the pointers can document the
///     window, and `validate()` no longer requires it.
///   * the router's `A_GATE_W` (1030) is inert for the same kind of reason: [A]
///     became [A1]/[A2] and S_MOE_GATEUP takes gate_w from
///     `cx.wt[l*84 + MG_W_ROUTER(12)]`.
///   * `sh_down`/`sh_down_s` (1664/1665) are the remaining LIVE layer-blind
///     pair, because slice 9's shared-expert-down port does not exist yet and
///     the derived body takes the final address straight from the slot. The
///     per-layer fix needs no new allocation: `cx.wt` already carries both —
///     `MG_W_SHD_W/SHD_S` = 17/18 (`rustgpu/src/main.rs:8013-8029`, filled per
///     layer by `build_mega`), which is the route slice 9 is expected to take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FfnLayer0 {
    /// `model.cm.gate_w[0]` (slot 1030 `A_GATE_W`, INERT; per layer
    /// `wt[l*84 + MG_W_ROUTER(12)]`, read by S_MOE_GATEUP).
    pub gate_w: u64,
    /// `model.cm.tier_codes[0*3 + 2]` (slot 1152 `A_W4`, INERT since slice 12).
    pub tier2_codes: u64,
    /// `model.cm.tier_scales[0*3 + 2]` (slot 1153 `A_W_SCALE`, INERT).
    pub tier2_scales: u64,
    /// `model.cm.tier_wscale[0*3 + 2]` (slot 1158 `A_WSD`, INERT).
    pub tier2_wscale: u64,
    /// `model.cm.sh_down[0]` (slot 1664 `A_W`, LIVE; `wt[l*84 + 17]` once slice
    /// 9 lands).
    pub sh_down: u64,
    /// `model.cm.sh_down_s[0]` (slot 1665 `A_SC`, LIVE; `wt[l*84 + 18]`).
    pub sh_down_s: u64,
}

/// The full operand set: buffers + tables + the layer-blind scalars + the three
/// grid-barrier counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FfnOperands {
    pub bufs: FfnBuffers,
    pub tables: FfnTables,
    pub l0: FfnLayer0,
    /// A_DONE (slot 1024): the same `*mut u64` handed to `fused_decode`.
    pub done: u64,
    /// A_GRP (slot 1025).
    pub grp: u64,
    /// A_EPOCH (slot 1026).
    pub epoch: u64,
    /// `model.moe_splits.0` (slot 1102 `A_SPK`); default 8.
    pub ks_gu: u64,
    /// `model.moe_splits.1` (slot 1166 `A_SPLIT_K`); default 4.
    pub ks_down: u64,
    /// Batch width `t` behind `A_NSEL = 10 * t` (slot 1036); 1 for decode.
    pub n_sel: u64,
}

static FFN_OPERANDS: std::sync::OnceLock<FfnOperands> = std::sync::OnceLock::new();

/// Install the operand snapshot. Called from `native_engine` (the only module
/// that can read `NativeModel`'s private fields) right after `build_mega`, once
/// per process; the values are static per token, so nothing re-calls this.
///
/// The signature takes the snapshot BY VALUE and no receiver: it needs no
/// `&NativeEngine`, no `&NativeModel`, no `&CudaStream` and no allocation, so
/// slice 1 can call it the moment `build_mega` has returned, before
/// `FusedArgs::new`, and in any order relative to `set_fused_attn_sources`.
/// Every consumer downstream ([`fill_fused_args_ffn`], and therefore
/// [`NativeEngine::build_fused_args_ffn`], which ignores `self`) is a pure
/// function of this snapshot plus the blob it writes.
pub(crate) fn install_ffn_operands(o: FfnOperands) -> anyhow::Result<()> {
    if FFN_OPERANDS.set(o).is_err() {
        anyhow::bail!(
            "fused_args_ffn: operands already installed (re-install needs a new process)"
        );
    }
    Ok(())
}

/// The installed snapshot, if any.
pub(crate) fn ffn_operands() -> Option<FfnOperands> {
    FFN_OPERANDS.get().copied()
}

// ---------------------------------------------------------------------------
// Host-side table content builders (the orchestrator uploads the result).
// ---------------------------------------------------------------------------

/// Word 96 of an HC pointer bank for a head tap the model does not have. This
/// is a DECLARED refusal value, not a zero-fill: the fused HC stages read the
/// word as a pointer and their own null guard
/// (`fused_st_hc_down.rs:164-167` in `run`, `:705-706` in `run_pre`) traps on
/// it, so an absent optional head weight costs the round a trap and never a
/// silently-zero tap.
pub(crate) const HC_TAP_ABSENT: u64 = 0;

/// One HC bank: `attn 0..48`, `ffn 48..96`, head tap `96`.
///
/// `attn`/`ffn` come from the same `Vec<CudaSlice<u8>>` banks `build_mega`'s wt
/// fill walks (`wt[b + 0..6]` attn, `wt[b + 6..12]` ffn), i.e.
/// `(0..48).map(|i| model.cm.hc_attn_norm[i].device_ptr(&stream).0)`, and
/// `head` is `cm.hc_head_norm.device_ptr(&stream).0` — the pointer already in
/// `dt[51]` (`head-taps.md` §3's host-append block). The bank is ALWAYS
/// `HC_TABLE_U64` = 97 words, so `None` does not shorten it: it parks the
/// sentinel `HC_TAP_ABSENT` in word 96, and the head tap (`l = 96`) reads that
/// null straight into the device's own `is_null()` refusal
/// (`fused_st_hc_down.rs:164-167`, `:705-706`), which traps. There is no
/// shorter table and no unfused route to fall back to.
pub(crate) fn hc_pointer_table(attn: &[u64], ffn: &[u64], head: Option<u64>) -> Vec<u64> {
    debug_assert_eq!(attn.len(), FFN_LAYERS, "hc attn bank must have 48 entries");
    debug_assert_eq!(ffn.len(), FFN_LAYERS, "hc ffn bank must have 48 entries");
    let mut t = Vec::with_capacity(HC_TABLE_U64);
    t.extend_from_slice(attn);
    t.extend_from_slice(ffn);
    // F5: `None` is not a default to swallow, it is the ABSENT head tap of an
    // optional bank (`native_engine.rs:14226` passes
    // `model.cm.hc_head_down_s.as_ref().map(u8p)`). Word 96 carries that
    // absence as a declared null so the device refuses, instead of a
    // `.unwrap_or(0)` that reads as a value.
    let head = match head {
        Some(p) => p,
        None => HC_TAP_ABSENT,
    };
    t.push(head);
    debug_assert_eq!(t.len(), HC_TABLE_U64);
    t
}

/// One MoE tier bank: `[l*3 + 0] = gate`, `[l*3 + 1] = up`, `[l*3 + 2] = down`,
/// i.e. the flat `cm.tier_codes` / `cm.tier_scales` / `cm.tier_wscale` vectors
/// (`moe_stages_cert` passes `&model.cm.tier_codes[l*3]`, `[l*3+1]`, `[l*3+2]`).
pub(crate) fn tier_pointer_table(banks: &[u64]) -> Vec<u64> {
    debug_assert_eq!(
        banks.len(),
        TIER_TABLE_U64,
        "tier banks are 48*3 = 144 entries"
    );
    banks.to_vec()
}

// ---------------------------------------------------------------------------
// Window plumbing.
// ---------------------------------------------------------------------------

/// The 64-slot window `sid` owns. Debug-asserts the blob is long enough for the
/// whole `S_MAX` table, so a short blob fails loudly at the first write instead
/// of silently truncating the last stages.
fn window(blob: &mut [u64], sid: usize) -> &mut [u64] {
    debug_assert!(
        blob.len() >= BLOB_U64,
        "fused args blob is {} u64, needs {BLOB_U64} (S_MAX {S_MAX} * ARG_STRIDE {ARG_STRIDE})",
        blob.len(),
    );
    debug_assert!(sid < S_MAX, "stage id {sid} is outside 0..{S_MAX}");
    let (_, rest) = blob.split_at_mut(sid * ARG_STRIDE);
    let (win, _) = rest.split_at_mut(ARG_STRIDE);
    win
}

/// Write one slot of one stage's window, with the window invariant asserted
/// (`slot / 64 == sid`): a stage can never write into its neighbour's block.
fn set(blob: &mut [u64], sid: usize, slot: usize, v: u64) {
    debug_assert_eq!(
        slot / ARG_STRIDE,
        sid,
        "slot {slot} does not belong to stage {sid}"
    );
    debug_assert!(
        blob.len() >= BLOB_U64 && slot < blob.len(),
        "slot {slot} past the blob"
    );
    blob[slot] = v;
}

/// `f32` operands travel as their bit pattern (`cx.a64(A_SCALE)` reinterprets).
const EPS_BITS: u64 = 1e-6f32.to_bits() as u64;
const SILU_SCALE_BITS: u64 = 0.25f32.to_bits() as u64;

/// The HC geometry constants below are DOCUMENTATION of the owner's window:
/// they mirror `fused_args_hc`'s `HC_LR` / `HC_DIM` / `HC_DOWN_KS` /
/// `HC_DOWN_KS_HEAD` / `EPS_BITS` / `SILU_SCALE_BITS`, i.e. the values the
/// deleted block baked into words 64..256. The asserts tie them to this file's
/// own numbers, so a drift between the two mirrors still fails the build HERE
/// even though this file no longer writes those words.
const _: () =
    assert!(FFN_HC_LR == 320 && HC_DOWN_KS == 20 && HC_DOWN_KS_HEAD == 10 && DOWN_ROW_BLOCKS == 80);
const _: () = assert!(HC_DIM == FFN_HC * HIDDEN);

// ===========================================================================
// PF18-MOE-FFN (WAVE11-P1): the prefill band's FFN operand words.
//
// The device twins are `fused_st_moe_gu::run_pre` (P_MOE_GU = 59),
// `fused_st_moe_down::run_pre` (P_MOE_DOWN = 60) and
// `fused_st_moe_shdown::run_pre` (P_MOE_SHDOWN = 63); BRIEF-P1 §2.4 fixes the
// ids, §2.6 fixes the read form (`cx.a64(P_x * ARG_STRIDE + off)`). Only the
// words named here are written; every other word of the three windows stays
// ZERO, and `run_pre` refuses a window whose reserved half is non-zero - that
// is the guard against pointing a prefill body at a decode-shaped window.
//
// Band discipline: these are PREFILL base writes (S_MAX = 37 <= sid < D_BASE =
// 64). `assert_slot_discipline` in `crates/engine/src/fused_args.rs` still
// admits only `< S_MAX`; PF02 relaxes it to the three classes (BRIEF §2.3 of
// PACKETS-P1, item 1) and adds the windows to `WINDOW_OWNERS` + the
// `P_CLEARED` step-1 clear. Until that lands, a `debug_assert` in `set`/
// `window` will name this band - see report-pf18-moe-ffn.md ## NEEDS-OWNER.
// ===========================================================================

/// Prefill SIDs: ONE authority. PF02 publishes the host-side ids in
/// `crate::fused_args` (1158-1162, with `WINDOW_OWNERS`/`PREFILL_OWNER_ROWS`
/// registering them at :1171-1172 and :1286), and W07's one-map law admits no
/// second table in a family file; PF01's device-side twins are
/// `rustgpu/src/kernels/fused.rs:1101-1105`. The pin below is the mirror, not a
/// redeclaration.
use crate::fused_args::{P_MOE_DOWN, P_MOE_GATEUP, P_MOE_GU, P_MOE_SHDOWN};
/// `fused::PRE_W` - the legacy padded width of the w-row program (§2.3).
pub const PRE_W: usize = 16;
/// Wide-`W` maximum prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.2).
pub const PRE_W_MAX: usize = 2048;
/// Words per SID window (`fused::ARG_STRIDE`).
const PRE_ARG_STRIDE: usize = 64;
/// Selections per token; `MOE_NSEL_DECODE` is the same 10 the decode windows
/// key their `m_block` axis by, so `plane = row * NSEL + sel` is a bijection
/// onto the 160 row slots `d_gate_k1`/`d_down_k1` already carry.
const PRE_NSEL: usize = MOE_NSEL_DECODE as usize;

const _: () = assert!(P_MOE_GU == 59 && P_MOE_DOWN == 60 && P_MOE_SHDOWN == 63);
const _: () = assert!(PRE_W == 16 && PRE_NSEL == 10 && PRE_ARG_STRIDE == 64);
/// The prefill band is the headroom between `S_MAX` and `D_BASE` and reaches
/// neither: `D_MAX`/`BLOB_WORDS` do not move (BRIEF §2.4).
const _: () = assert!(P_MOE_GU < P_MOE_DOWN && P_MOE_DOWN < P_MOE_SHDOWN);
const _: () = assert!((P_MOE_SHDOWN + 1) * PRE_ARG_STRIDE <= 6144);

// ---- P_MOE_GATEUP (61): the window row G-moe enumerated and no WAVE12 row ----
// owned. `rustgpu/src/kernels/fused_st_moe_gateup.rs:506-532` declares its 12
// read words contiguously (`P_X .. P_ROWS` = offsets 0..=11, i.e. blob words
// 3904..3915) and `run_pre` :552-563 reads exactly those 12, no more: four
// `cx.ap::<f32>` tile bases and eight `cx.a64` geometry words. The device pins
// the window in its own const assert (`PBASE == 3904 && P_ROWS == 3915`), which
// the two asserts below mirror host-side rather than redeclare.
pub(crate) const GATEUP_PRE_BASE: usize = P_MOE_GATEUP * PRE_ARG_STRIDE;
/// The legacy device read-list length of window 61 (offsets 0..=11).
pub(crate) const GATEUP_PRE_WORDS: usize = 12;
/// Additional Wide-`W` words in window 61 (offsets 12..=16: `GU_X_E4M3..GU_FLAGS`).
pub(crate) const GATEUP_PRE_WIDE_WORDS: usize = 5;
/// Full window 61 device read-list length (offsets 0..=16 = 17 words).
pub(crate) const GATEUP_PRE_TOTAL_WORDS: usize = GATEUP_PRE_WORDS + GATEUP_PRE_WIDE_WORDS;
/// The stage's virtual-CTA grid: `1 + m + sh_m` = 1153, the device's own
/// `const _: () = assert!(GRID.0 == 1 + 512 + 640)` (`fused_st_moe_gateup.rs:539`).
/// `run_pre` traps unless `m + sh_m + 1 == GRID.0`, so solving that predicate
/// backwards fixes `m = MOE_EXPERTS` and `sh_m = MOE_SH_N` once and for all.
const MOE_GU_PRE_GRID0: u64 = 1 + MOE_EXPERTS + MOE_SH_N;
const _: () = assert!(P_MOE_GATEUP == 61 && GATEUP_PRE_BASE == 3904);
const _: () = assert!(GATEUP_PRE_BASE + GATEUP_PRE_WORDS - 1 == 3915);
const _: () = assert!(P_MOE_GU < P_MOE_GATEUP && P_MOE_GATEUP < P_MOE_SHDOWN);
const _: () = assert!((P_MOE_GATEUP + 1) * PRE_ARG_STRIDE <= 6144);
const _: () = assert!(MOE_GU_PRE_GRID0 == 1153 && MOE_EXPERTS == 512 && MOE_SH_N == 640);
/// The `k` arm predicates (`k % 32 == 0`, `(k / 4) % 64 == 0`) hold for the one
/// hidden width this engine has, so `P_K` is `HIDDEN` and nothing else.
const _: () = assert!(HIDDEN == 2560 && HIDDEN.is_multiple_of(32) && (HIDDEN / 4).is_multiple_of(64));

/// GU's output-column tiles PER SELECTION: `fused_st_moe_gu::GRID.0` = 10 tiles
/// of 64 columns, so one selection of gate/up projects K = 2560 onto N = 640 =
/// `MOE_SH_N`. `P_MOE_GU` word 9 carries `N per selection` and the device arm
/// compares it against `GRID.0 * 64`, so this is the only value that does not
/// trap. Spelled here rather than imported: the host cannot read the `rustgpu`
/// consts, and the pin below is the mirror of the device-side assert.
const MOE_GU_N_PER_SEL: usize = 10;

const _: () = assert!(MOE_GU_N_PER_SEL * 64 == MOE_SH_N as usize);

// ---- Byte extents of the row-strided tiles (all ZERO new allocations) ------
/// GU's compact activation codes: 32 B per (plane, 64-element k-tile), K = 2560
/// -> 40 tiles -> 160 planes * 40 * 32 = 204 800 B. Per the CLOSED C2a ruling
/// the pool is **`HIDDEN` = 2560 B x 128 rows = 327 680 B** (`native_engine.rs:4354`
/// `alloc_zeros::<u8>(PREFILL_CHUNK_MAX * HIDDEN)`), NOT the 6144 B x 128 =
/// 786 432 B (P0-C8:3) this note used to cite, so one 16-token chunk of ten
/// selections still fits it — with 122 880 B to spare, not 574 432: 0 new bytes.
/// `MOE_PRE_GU_A4_BYTES` below is unchanged: C2a moved the CEILING this cite
/// points at, not the footprint being priced, and 204 800 <= 327 680 either way.
/// Only the CODES' fit is claimed here; `MOE_PRE_GU_ASC_BYTES` (25 600 B) is not
/// covered by this sentence, and the C2a sibling `dense_a8_sc` is
/// 80 B x 128 rows = 10 240 B (`:4355`), which does not hold it.
pub const MOE_PRE_GU_A4_BYTES: usize = PRE_W * PRE_NSEL * (HIDDEN / 64) * 32;
/// DOWN's compact codes: the same shape at K = 640 -> 10 tiles per plane =
/// 51 200 B, written by GU's fused epilogue and read by DOWN's `run_pre`.
pub const MOE_PRE_DOWN_A4_BYTES: usize = PRE_W * PRE_NSEL * (MOE_SH_N as usize / 64) * 32;
/// The 160-plane partial depth DOWN keeps at split_k = 4 - EXACTLY the shipped
/// `d_down_k1` (10 selections x 16 tile rows x 2560 x 4): decode writes 10 of
/// the 160 planes and reads one sub-row of each, prefill writes and reads all
/// 160. The alias is the reason this row claims 0 new bytes.
pub const MOE_PRE_DOWN_PART_FLOATS: usize =
    PRE_W * PRE_NSEL * HIDDEN * (MOE_KS_DOWN_PRE as usize);

const _: () = assert!(MOE_PRE_GU_A4_BYTES == 204_800 && MOE_PRE_DOWN_A4_BYTES == 51_200);
const _: () = assert!(MOE_PRE_DOWN_PART_FLOATS == 10 * 16 * HIDDEN * 2);

/// The operand set `fill_fused_args_ffn_pre` publishes. Every pointer is a
/// device u64 the seam owner already allocated: PF17 fills `slot_rows`/`a4`/
/// `a4_sc` (its router + quant legs), this row fills the FFN-side tiles, and
/// `residual`/`hidden_out` are PF02's `A_X`-family w-row extents.
#[derive(Debug, Clone, Copy, Default)]
pub struct PreFfnOperands {
    /// `cm.tier_codes.device_ptr()` base (`u64[144]`, index `l * 3 + 0/1/2`).
    pub tier_codes: u64,
    pub tier_scales: u64,
    pub tier_wscale: u64,
    /// i32[PRE_W * 10] row-major top-k slots (PF17's `P_MOE_ROUTER` output).
    pub slot_rows: u64,
    /// u8 GU activation codes / scales, compact per (plane, k-tile).
    pub a4: u64,
    pub a4_sc: u64,
    /// u8 DOWN activation codes / scales, written by GU's fused epilogue.
    pub a4_down: u64,
    pub asc_down: u64,
    /// f32 DOWN partial planes (`d_down_k1`, re-keyed), routing weights, out.
    pub down_part: u64,
    pub rw_rows: u64,
    pub hidden_out: u64,
    pub residual: u64,
    /// f32[PRE_W] shared-expert gate scalars + the shared row tiles.
    pub sh_gate: u64,
    pub sh_x_rows: u64,
    pub sh_out_rows: u64,
    /// `d_moe_nctr`: the never-reset arrival table DOWN's gate keys (100 +
    /// colblk) * 16 into. GU's prefill arm does not touch it (ks = 1).
    pub nctr: u64,
    // ---- window 61, `P_MOE_GATEUP`: one field per word the device reads ----
    // Named by their word, in device read order, so the read-list <->
    // write-list test has nothing to guess. The four pointers are operands; the
    // eight geometry words are the device's trap predicates solved backwards
    // (`ffn_gateup_pre_operands` is what sets all twelve).
    /// 61.0 `P_X`: f32[PRE_W][K] chunk activation tile - the prefill `d_cur`.
    pub gateup_x: u64,
    /// 61.1 `P_M`: router rows, 512 (`GRID.0 - 1 - sh_m`).
    pub gateup_m: u64,
    /// 61.2 `P_K`: hidden reduction depth, 2560.
    pub gateup_k: u64,
    /// 61.3 `P_OUT`: f32[PRE_W][M] logits tile - the same buffer the
    /// `P_MOE_ROUTER` leg's `logits` reads, so 58 and 61 cannot disagree.
    pub gateup_out: u64,
    /// 61.4 `P_SCALAR_OUT`: f32[PRE_W] shared-expert gate scalars. Written
    /// here, read by word 60.8 (`sh_gate`) - the same address, not a copy.
    pub gateup_scalar_out: u64,
    /// 61.5 `P_SH_OUT`: f32[PRE_W][SH_M] swiglu tile. Written here, read by
    /// word 63.0 (`sh_x_rows`); the decode fill keeps the same identity
    /// (`blob[moe_shdown::A_X] == blob[moe_gateup::A_SH_OUT]`).
    pub gateup_sh_out: u64,
    /// 61.6 `P_SH_M`: shared-expert rows, 640.
    pub gateup_sh_m: u64,
    /// 61.7 `P_X_STRIDE`: frozen by the device to `k`.
    pub gateup_x_stride: u64,
    /// 61.8 `P_OUT_STRIDE`: frozen by the device to `m`.
    pub gateup_out_stride: u64,
    /// 61.9 `P_SCALAR_STRIDE`: frozen by the device to 1.
    pub gateup_scalar_stride: u64,
    /// 61.10 `P_SH_STRIDE`: frozen by the device to `sh_m`.
    pub gateup_sh_stride: u64,
    /// 61.11 `P_ROWS`: `1..=PRE_W_MAX` (`PRE_W` for legacy <= 16 masked chunks).
    pub gateup_rows: u64,
    // ---- Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) extensions (0 = legacy) ----
    /// Chunk row count (`0` defaults to `PRE_W = 16`, `1..=PRE_W_MAX` for Wide-`W`)
    /// stamped into `P_MOE_GU+10`, `P_MOE_DOWN+13`, `P_MOE_SHDOWN+4`.
    pub rows: u64,
    /// `P_MOE_GU` word 59+14 (`Q_WIDE_FLAGS`, 3790).
    pub gu_wide_flags: u64,
    /// `P_MOE_DOWN` word 60+12 (`R_SPK`): `0` auto-selects `1` in Wide-`W` else `MOE_KS_DOWN_PRE` (`2`).
    pub down_split_k: u64,
    /// `P_MOE_DOWN` word 60+15 (`R_WIDE_FLAGS`, 3855).
    pub down_wide_flags: u64,
    /// `P_MOE_GATEUP` words 61+12..=16 (`GU_X_E4M3..GU_FLAGS`, 3916..=3920).
    pub gateup_x_e4m3: u64,
    pub gateup_x_sc: u64,
    pub gateup_sh_e4m3: u64,
    pub gateup_sh_sc: u64,
    pub gateup_flags: u64,
    /// `P_MOE_SHDOWN` words 63+7..=9 (`SD_X_E4M3..SD_FLAGS`, 4039..=4041).
    pub shdown_x_e4m3: u64,
    pub shdown_x_sc: u64,
    pub shdown_flags: u64,
}

/// Wide-`W` (`1..=PRE_W_MAX`) window-61 builder attaching dynamic `rows`,
/// pre-quantized `b.cur_e4m3`/`b.cur_sc`, fused shared `b.sh_e4m3`/`b.sh_sc`,
/// and `GU_FLAGS`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ffn_gateup_pre_wide_operands(
    o: PreFfnOperands,
    x: u64,
    out: u64,
    rows: u64,
    x_e4m3: u64,
    x_sc: u64,
    sh_e4m3: u64,
    sh_sc: u64,
    gu_flags: u64,
) -> PreFfnOperands {
    PreFfnOperands {
        gateup_x: x,
        gateup_m: MOE_EXPERTS,
        gateup_k: HIDDEN as u64,
        gateup_out: out,
        gateup_scalar_out: o.sh_gate,
        gateup_sh_out: o.sh_x_rows,
        gateup_sh_m: MOE_SH_N,
        gateup_x_stride: HIDDEN as u64,
        gateup_out_stride: MOE_EXPERTS,
        gateup_scalar_stride: 1,
        gateup_sh_stride: MOE_SH_N,
        gateup_rows: rows,
        gateup_x_e4m3: x_e4m3,
        gateup_x_sc: x_sc,
        gateup_sh_e4m3: sh_e4m3,
        gateup_sh_sc: sh_sc,
        gateup_flags: gu_flags,
        ..o
    }
}

/// Window 61's armedness, kept next to the device's own arm predicates.
impl PreFfnOperands {
    /// Why window 61 is not armed - or `Ok(())`. Every rejection is a word of
    /// `run_pre`'s trap disjunction (`fused_st_moe_gateup.rs:569-591`) read
    /// host-side, so a `Err` here is exactly a launch that would trap. The
    /// messages name the missing operand and carry no remedy (F7/R1).
    pub(crate) fn validate_gateup(&self) -> Result<(), String> {
        for (name, v) in [
            ("gateup_x (word 61.0)", self.gateup_x),
            ("gateup_out (word 61.3)", self.gateup_out),
            ("gateup_scalar_out (word 61.4)", self.gateup_scalar_out),
            ("gateup_sh_out (word 61.5)", self.gateup_sh_out),
        ] {
            if v == 0 {
                return Err(format!(
                    "P_MOE_GATEUP operand {name} is null: this stage's run_pre \
                     dereferences it in every one of the 1153 virtual CTAs it \
                     replays per row"
                ));
            }
        }
        if self.gateup_m + self.gateup_sh_m + 1 != MOE_GU_PRE_GRID0 {
            return Err(format!(
                "P_MOE_GATEUP row split drifted: m {} + sh_m {} + 1 != GRID.0 {MOE_GU_PRE_GRID0} \
                 (the device traps on the same sum)",
                self.gateup_m, self.gateup_sh_m
            ));
        }
        if self.gateup_k == 0 || !self.gateup_k.is_multiple_of(32) || !(self.gateup_k / 4).is_multiple_of(64) {
            return Err(format!(
                "P_MOE_GATEUP reduction depth {} is not a k the four-warp K split can walk",
                self.gateup_k
            ));
        }
        if self.gateup_rows == 0 || self.gateup_rows > PRE_W_MAX as u64 {
            return Err(format!(
                "P_MOE_GATEUP rows {} must be in 1..={PRE_W_MAX}",
                self.gateup_rows
            ));
        }
        if self.gateup_x_stride != self.gateup_k
            || self.gateup_out_stride != self.gateup_m
            || self.gateup_scalar_stride != 1
            || self.gateup_sh_stride != self.gateup_sh_m
        {
            return Err(format!(
                "P_MOE_GATEUP row strides drifted: x {} out {} scalar {} sh {} - a stride that \
                 is not the arm's own row count interleaves two tokens' logits",
                self.gateup_x_stride,
                self.gateup_out_stride,
                self.gateup_scalar_stride,
                self.gateup_sh_stride
            ));
        }
        Ok(())
    }

    /// The 12 words in device read order, or `None` when the window is unarmed.
    /// `None` is a state, not an error: the fill then writes 12 zeros and the
    /// stage reaches its own refusal instead of computing on half a declaration
    /// (F6). Nothing in this file invents an address to avoid it.
    pub(crate) fn gateup_pre_words(&self) -> Option<[u64; GATEUP_PRE_WORDS]> {
        self.validate_gateup().ok().map(|_| {
            [
                self.gateup_x,
                self.gateup_m,
                self.gateup_k,
                self.gateup_out,
                self.gateup_scalar_out,
                self.gateup_sh_out,
                self.gateup_sh_m,
                self.gateup_x_stride,
                self.gateup_out_stride,
                self.gateup_scalar_stride,
                self.gateup_sh_stride,
                self.gateup_rows,
            ]
        })
    }
}

/// Publish the four FFN windows of the prefill band: 59, 60, 63 as row G
/// delivered them (F8: this row moves none of their words) plus 61, whose 12
/// device-read words had no producer. Mirrors `fill_fused_args_ffn`'s slot
/// order for the words that mean the same thing and leaves the retired decode
/// operands (partial bases, `d_moe_m`, GU's arrival keys) unwritten.
pub fn fill_fused_args_ffn_pre(blob: &mut [u64], o: &PreFfnOperands) {
    assert!(
        blob.len() >= (P_MOE_SHDOWN + 1) * PRE_ARG_STRIDE,
        "blob shorter than the prefill band: BLOB_WORDS moved"
    );
    let g = P_MOE_GU * PRE_ARG_STRIDE;
    let d = P_MOE_DOWN * PRE_ARG_STRIDE;
    let s = P_MOE_SHDOWN * PRE_ARG_STRIDE;
    let rows = if o.rows == 0 { PRE_W as u64 } else { o.rows };
    let down_spk = if o.down_split_k != 0 {
        o.down_split_k
    } else if rows > PRE_W as u64 || (o.down_wide_flags & 3) != 0 {
        1
    } else {
        MOE_KS_DOWN_PRE
    };
    // P_MOE_GU (59): 0 codes, 1 scales, 2 wscale, 3 slot rows, 4 a4, 5 a4 sc,
    // 6 a4 down, 7 asc down, 8 K, 9 N, 10 rows; 11..=12 MUST stay 0; 14 wide_flags.
    blob[g] = o.tier_codes;
    blob[g + 1] = o.tier_scales;
    blob[g + 2] = o.tier_wscale;
    blob[g + 3] = o.slot_rows;
    blob[g + 4] = o.a4;
    blob[g + 5] = o.a4_sc;
    blob[g + 6] = o.a4_down;
    blob[g + 7] = o.asc_down;
    blob[g + 8] = HIDDEN as u64;
    blob[g + 9] = (MOE_GU_N_PER_SEL as u64) * 64;
    blob[g + 10] = rows;
    // Words 11 and 12 are on the DEVICE read-list: the run_pre refusal
    // guard reads `cx.a64(PB + 11) != 0 || cx.a64(PB + 12) != 0` and traps
    // on a DECODE-shaped window parked here.
    blob[g + 11] = 0;
    blob[g + 12] = 0;
    blob[g + 14] = o.gu_wide_flags;
    // P_MOE_DOWN (60): 0 slots, 1 a4, 2 asc, 3 rw, 4 partials, 5 out,
    // 6 residual, 7 shared out, 8 gate scalars, 9 nctr, 10 K, 11 N,
    // 12 split_k, 13 rows, 15 wide_flags.
    blob[d] = o.slot_rows;
    blob[d + 1] = o.a4_down;
    blob[d + 2] = o.asc_down;
    blob[d + 3] = o.rw_rows;
    blob[d + 4] = o.down_part;
    blob[d + 5] = o.hidden_out;
    blob[d + 6] = o.residual;
    blob[d + 7] = o.sh_out_rows;
    blob[d + 8] = o.sh_gate;
    blob[d + 9] = o.nctr;
    blob[d + 10] = MOE_SH_N;
    blob[d + 11] = HIDDEN as u64;
    blob[d + 12] = down_spk;
    blob[d + 13] = rows;
    blob[d + 15] = o.down_wide_flags;
    // P_MOE_SHDOWN (63): 0 x, 1 out, 2 m, 3 k, 4 rows, 5 x row floats,
    // 6 out row floats, 7 x_e4m3, 8 x_sc, 9 sd_flags.
    blob[s] = o.sh_x_rows;
    blob[s + 1] = o.sh_out_rows;
    blob[s + 2] = HIDDEN as u64;
    blob[s + 3] = MOE_SH_N;
    blob[s + 4] = rows;
    blob[s + 5] = MOE_SH_N;
    blob[s + 6] = HIDDEN as u64;
    blob[s + 7] = o.shdown_x_e4m3;
    blob[s + 8] = o.shdown_x_sc;
    blob[s + 9] = o.shdown_flags;
    // P_MOE_GATEUP (61): 0..=11 mandatory words + 12..=16 Wide-`W` sidecar words.
    match o.gateup_pre_words() {
        Some(words) => {
            for (i, v) in words.iter().enumerate() {
                blob[GATEUP_PRE_BASE + i] = *v;
            }
            blob[GATEUP_PRE_BASE + 12] = o.gateup_x_e4m3;
            blob[GATEUP_PRE_BASE + 13] = o.gateup_x_sc;
            blob[GATEUP_PRE_BASE + 14] = o.gateup_sh_e4m3;
            blob[GATEUP_PRE_BASE + 15] = o.gateup_sh_sc;
            blob[GATEUP_PRE_BASE + 16] = o.gateup_flags;
        }
        None => {
            for i in 0..GATEUP_PRE_TOTAL_WORDS {
                blob[GATEUP_PRE_BASE + i] = 0;
            }
        }
    }
}

const _: () = assert!(
    EPS_BITS == 1e-6f32.to_bits() as u64
        && SILU_SCALE_BITS == 0.25f32.to_bits() as u64
        && CTR_HEAD_U64 == DOWN_ROW_BLOCKS * 16
);

impl FfnOperands {
    /// Every operand a stage dereferences must be a real address. The scalar
    /// slots are checked against their literal values in `fill`.
    fn validate(&self) -> anyhow::Result<()> {
        let mut missing: Vec<&'static str> = Vec::new();
        let b = &self.bufs;
        let mut need = |name: &'static str, v: u64| {
            if v == 0 {
                missing.push(name);
            }
        };
        need("bufs.res_hc (d_res_hc)", b.res_hc);
        need("bufs.xn (d_xn)", b.xn);
        need("bufs.cur (d_cur)", b.cur);
        need("bufs.inject (d_inject)", b.inject);
        need("bufs.attn_out (d_attn_out)", b.attn_out);
        need("bufs.router_logits (d_router_logits)", b.router_logits);
        need("bufs.slot (d_slot)", b.slot);
        need("bufs.rweights (d_rweights)", b.rweights);
        need("bufs.a4 (d_a4)", b.a4);
        need("bufs.asc (d_asc)", b.asc);
        need("bufs.a4_down (d_a4_down)", b.a4_down);
        need("bufs.asc_down (d_asc_down)", b.asc_down);
        need("bufs.gate_k1 (d_gate_k1)", b.gate_k1);
        need("bufs.up_k1 (d_up_k1)", b.up_k1);
        need("bufs.down_k1 (d_down_k1)", b.down_k1);
        need("bufs.moe_m (d_moe_m)", b.moe_m);
        need("bufs.moe_nctr (d_moe_nctr)", b.moe_nctr);
        need("bufs.sh_m (d_sh_m)", b.sh_m);
        need("bufs.sh_out (d_sh_out)", b.sh_out);
        need("bufs.moe_g (d_moe_g)", b.moe_g);
        need("bufs.mu_el", b.mu_el);
        need("bufs.mu_mo", b.mu_mo);
        need("bufs.mu_ms", b.mu_ms);
        need("bufs.mu_nk", b.mu_nk);
        need("bufs.mu_go", b.mu_go);
        need("bufs.mu_gc", b.mu_gc);
        need("bufs.mu_gs", b.mu_gs);
        need("bufs.mu_ng", b.mu_ng);
        need(
            "tables.hc_norm (d_hc_norm_ptrs, u64[97])",
            self.tables.hc_norm,
        );
        need("tables.tier_codes", self.tables.tier_codes);
        need("tables.tier_scales", self.tables.tier_scales);
        need("tables.tier_wscale", self.tables.tier_wscale);
        // HANDOFF, NOT REQUIRED ANY MORE: `tables.hc_down`, `hc_down_s`,
        // `hc_up`, `hc_up_s`, `hc_inject` and the buffer fields `lo`, `gate`,
        // `hc_part`, `inj_ctr`, `down_ctr`, `down_ctr_head`, `partials` name the
        // allocations the HC stages read. Since wave 2 they are consumed by
        // `crate::fused_args_hc` (`HcTables`/`HcBuffers`), whose
        // `HcFusedOperands::gaps()` is the one check that they are all set, and
        // that also rejects the two head-tap aliasing traps (`down_ctr ==
        // down_ctr_head`, `gate == cur`). Requiring them HERE as well would
        // make this builder gate operands it no longer writes; the fields stay
        // so the installer has a single, documented snapshot type, and the
        // blob owner maps them into the owner's types once
        // (`fused_args.rs::hc_operands`), never twice.
        // INERT reservations, deliberately NOT required: slot 1030 (`A_GATE_W`)
        // stopped being read when [A] split into [A1]/[A2] and S_MOE_GATEUP took
        // gate_w from `cx.wt[l*84 + MG_W_ROUTER]`; slots 1152/1153/1158 stopped
        // being read when slice 12 resolved the tier-2 trio from
        // `cx.wt[l*84 + MG_W_T2C/T2S/WS2]`. Filling them is documentation, so a
        // zero there is allowed and boot must not hinge on it. The layer-blind
        // pair below IS required, because S_MOE_SHDOWN has no `cx.wt` route yet
        // (slice 9 has not landed) and its body will dereference 1664/1665.
        need("l0.sh_down", self.l0.sh_down);
        need("l0.sh_down_s", self.l0.sh_down_s);
        need("done (A_DONE)", self.done);
        need("grp (A_GRP)", self.grp);
        need("epoch (A_EPOCH)", self.epoch);
        if !missing.is_empty() {
            anyhow::bail!(
                "fused_args_ffn: {} operand(s) unset: {}. Install the snapshot with \
                 install_ffn_operands() once the mega buffers and the {} pointer banks \
                 this builder writes exist (nine banks are allocated; the five \
                 other HC banks belong to `fused_args_hc` and are gated there).",
                missing.len(),
                missing.join(", "),
                4,
            );
        }
        anyhow::ensure!(
            self.ks_gu == MOE_KS_GU && self.ks_down == MOE_KS_DOWN,
            "fused_args_ffn: split-K baked by the ports is ({MOE_KS_GU}, {MOE_KS_DOWN}) \
             (PROGRAM-ORDER §0), got ({}, {}): a different split changes both the grid and \
             the fold association, so the stage is no longer bit-identical",
            self.ks_gu,
            self.ks_down,
        );
        anyhow::ensure!(
            self.n_sel == MOE_NSEL_DECODE,
            "fused_args_ffn: A_NSEL must be 10*t with t = 1 (single-token decode), got {}",
            self.n_sel,
        );
        Ok(())
    }
}

impl NativeEngine {
    /// Fill the FFN half of the host-built `fused_decode` argument blob:
    /// stages 4, 16, 17, 18, 26, 32, 35 (windows `SID*64 .. SID*64+64`), and
    /// zero the windows the head taps must leave alone (27, 28, 29).
    ///
    /// Stages 1, 2, 3 (words `64..256`) are NOT written or cleared here: the
    /// hyper-connection windows belong to `crate::fused_args_hc`, whose
    /// `fill_fused_args_hc` the blob owner calls with the `HcFusedOperands` it
    /// derives from this very snapshot (`fused_args.rs::hc_operands`).
    ///
    /// Windows owned by the attention half (0, 5..15, 19..25, 30, 31, 33, 34)
    /// are not touched, so the two halves can be built independently into the
    /// same blob. The blob must be at least [`BLOB_U64`] = 2368 u64 words (the
    /// base band); the orchestrator allocates the frozen
    /// [`CONTRACT_BLOB_U64`] = 6144-word blob once, and nothing this file writes
    /// reaches word [`BASE_REGION_U64`] = 4096, where the drafter windows start.
    /// Upload it with `alloc_zeros::<u64>` + `memcpy_htod` and pass its device
    /// address as `fused_decode`'s `args` parameter.
    ///
    /// `unsafe` because the operand addresses are only meaningful while the
    /// buffers they name are alive: the blob holds raw device pointers, with
    /// nothing keeping `NativeModel` (which owns every one of them) alive.
    pub(crate) unsafe fn build_fused_args_ffn(&self, blob: &mut [u64]) -> anyhow::Result<()> {
        let _ = self; // the handle owns no CUDA state; operands come from the install.
        anyhow::ensure!(
            blob.len() >= BLOB_U64,
            "fused_args_ffn: blob is {} u64, needs {BLOB_U64}",
            blob.len(),
        );
        let o = ffn_operands().ok_or_else(|| {
            anyhow::anyhow!(
                "fused_args_ffn: no operand snapshot installed — call \
                 install_ffn_operands(FfnOperands {{ bufs, tables, l0, done, grp, epoch, \
                 ks_gu: {MOE_KS_GU}, ks_down: {MOE_KS_DOWN}, n_sel: {MOE_NSEL_DECODE} }}) \
                 from native_engine once build_mega has run (NativeModel's fields are \
                 private to that module, so nothing here can read the device pointers)"
            )
        })?;
        o.validate()?;
        fill_fused_args_ffn(blob, &o)?;
        Ok(())
    }
}

/// The pure fill, split out of the entry point so it is testable with a
/// hand-made [`FfnOperands`] and no CUDA context.
pub(crate) fn fill_fused_args_ffn(blob: &mut [u64], o: &FfnOperands) -> anyhow::Result<()> {
    anyhow::ensure!(
        blob.len() >= BLOB_U64,
        "fused_args_ffn: blob is {} u64, needs {BLOB_U64}",
        blob.len()
    );
    let b = &o.bufs;
    let t = &o.tables;
    let l0 = &o.l0;

    // Deterministic start: clear exactly the windows this file owns, plus the
    // three idle head-tap blocks, so a rebuilt blob cannot inherit slots.
    // The HC windows (1/2/3) are NOT cleared here any more: `fused_args_hc`
    // owns them and clears them itself, and a builder must not zero a window it
    // does not fill.
    for sid in OWNED_SIDS
        .iter()
        .copied()
        .chain(IDLE_WINDOW_SIDS.iter().copied())
    {
        window(blob, sid).fill(0);
    }

    // ---- S_HC_NORM (1) / S_HC_DOWN (2) / S_HC_UP (3): see fused_args_hc ----
    // Words 64..256 are the hyper-connection owner's windows. The block that
    // used to fill them here is deleted (wave 2 slice 10); the owner's
    // `fill_fused_args_hc` writes all 30 words, and
    // `tests::hc_block_is_gone_and_the_owner_reproduces_it` pins both halves
    // of that claim: this fill leaves 64..256 untouched, and the owner's fill
    // produces exactly the values this file used to produce.
    debug_assert!(
        HC_DELEGATED_SIDS
            .iter()
            .all(|sid| !OWNED_SIDS.contains(sid)),
        "the hc windows must not be owned here"
    );

    // ---- S_COMBINE (4) — hc_combine_norm_fused, the EAGER twin -------------
    // `fused_st_combine.rs:21-31`. The wired mega runs `f_hc_combine` instead
    // (S_COMBINE_MEGA, 32), so this window serves the eager oracle; it is filled
    // anyway so both programs can be built from one blob. Slot 259 reuses slot
    // 66's table: the combine's taps are `48 + l` (ffn norm) and `l + 1`
    // (next attn norm), both < 96, so 97 words cover it (`bind/hc_norm.md` §2).
    set(blob, S_COMBINE, combine::A_RES, b.res_hc);
    set(blob, S_COMBINE, combine::A_BLOCK_OUT, b.attn_out);
    set(blob, S_COMBINE, combine::A_INJECT, b.inject);
    set(blob, S_COMBINE, combine::A_NORM, t.hc_norm);
    set(blob, S_COMBINE, combine::A_XN, b.xn);
    set(blob, S_COMBINE, combine::A_DIM, HIDDEN as u64);
    set(blob, S_COMBINE, combine::A_EPS, EPS_BITS);
    debug_assert_eq!(combine::A_NORM, S_COMBINE * ARG_STRIDE + 3);

    // ---- S_MOE_ROUTER (16) — [A1] top-10 + [A2] quant + [B]/[C] index -----
    // `fused_st_moe_router.rs:59-94`, slots 1024..1047.
    // 1024/1025/1026 are the SAME three counter bases `fused_decode` is launched
    // with (the stage's internal boundaries call `stage_sync` directly), 1027 is
    // the same baked `n_bound` (`run` reads it), and 1028/1029/1030 are
    // reservations the body no longer reads: the lead's running `k` replaced the
    // first two (`run(cx, _l, k_base)`, fused.rs:336-342) and gate_w belongs to
    // S_MOE_GATEUP now (`cx.wt[l*84 + MG_W_ROUTER]`). They are still filled so
    // the window documents itself; `const _: [usize; 3]` names them in the port.
    set(blob, S_MOE_ROUTER, router::A_DONE, o.done);
    set(blob, S_MOE_ROUTER, router::A_GRP, o.grp);
    set(blob, S_MOE_ROUTER, router::A_EPOCH, o.epoch);
    set(blob, S_MOE_ROUTER, router::A_NBOUND, FUSED_N_BOUND);
    set(blob, S_MOE_ROUTER, router::A_KSTAGE, FUSED_A_KSTAGE);
    set(blob, S_MOE_ROUTER, router::A_BPL, FUSED_BPL);
    set(blob, S_MOE_ROUTER, router::A_GATE_W, l0.gate_w);
    set(blob, S_MOE_ROUTER, router::A_X, b.cur);
    set(blob, S_MOE_ROUTER, router::A_SLOT_MAP, b.slot);
    set(blob, S_MOE_ROUTER, router::A_RW, b.rweights);
    set(blob, S_MOE_ROUTER, router::A_NE, MOE_EXPERTS);
    set(blob, S_MOE_ROUTER, router::A_DIM, HIDDEN as u64);
    set(blob, S_MOE_ROUTER, router::A_NSEL, o.n_sel);
    set(blob, S_MOE_ROUTER, router::A_EL, b.mu_el);
    set(blob, S_MOE_ROUTER, router::A_MO, b.mu_mo);
    set(blob, S_MOE_ROUTER, router::A_MS, b.mu_ms);
    set(blob, S_MOE_ROUTER, router::A_NK, b.mu_nk);
    set(blob, S_MOE_ROUTER, router::A_GO, b.mu_go);
    set(blob, S_MOE_ROUTER, router::A_GC, b.mu_gc);
    set(blob, S_MOE_ROUTER, router::A_GS, b.mu_gs);
    set(blob, S_MOE_ROUTER, router::A_NG, b.mu_ng);
    // [A1] reads the logits S_MOE_GATEUP wrote; [A2] writes the nvfp4 act pair
    // S_MOE_GU reads as its own slots 1092/1093 — the same buffers the `dt`
    // table already carries (MG_D_ROUTER/MG_D_A4/MG_D_ASC). [A2] is the body
    // slice 10 extracts as S_QUANT_SHARED (36): it then takes x / a4 / asc /
    // m_blocks / k from SID 36 (see [`quant_shared`]), which makes router slots
    // 1031 (A_X), 1035 (A_DIM), 1046 (A_A4) and 1047 (A_ASC) unused by [A1] —
    // while 1036 (A_NSEL) stays live, because [B]'s index build takes `nsel` too
    // (`fused_st_moe_router.rs:599`). They are still filled from the same
    // snapshot values, which is why nothing here changes when slice 10 lands.
    set(blob, S_MOE_ROUTER, router::A_LOGITS, b.router_logits);
    set(blob, S_MOE_ROUTER, router::A_A4, b.a4);
    set(blob, S_MOE_ROUTER, router::A_ASC, b.asc);

    // ---- S_MOE_GU (17) — moe_gate_up_swiglu_quant -------------------------
    // `fused_st_moe_gu.rs:12-36`. The three 144-entry tables are indexed by the
    // body with `l*3` / `l*3+1`, so this window IS layer-correct as filled.
    // `A_NCTR` is shared with S_MOE_DOWN and never reset (header:33-36).
    set(blob, S_MOE_GU, moe_gu::A_CODES, t.tier_codes);
    set(blob, S_MOE_GU, moe_gu::A_SCALES, t.tier_scales);
    set(blob, S_MOE_GU, moe_gu::A_WSC, t.tier_wscale);
    set(blob, S_MOE_GU, moe_gu::A_SLOT, b.slot);
    set(blob, S_MOE_GU, moe_gu::A_A4, b.a4);
    set(blob, S_MOE_GU, moe_gu::A_ASC, b.asc);
    set(blob, S_MOE_GU, moe_gu::A_OUTG, b.gate_k1);
    set(blob, S_MOE_GU, moe_gu::A_OUTU, b.up_k1);
    set(blob, S_MOE_GU, moe_gu::A_MOUT, b.moe_m);
    set(blob, S_MOE_GU, moe_gu::A_A4D, b.a4_down);
    set(blob, S_MOE_GU, moe_gu::A_ASCD, b.asc_down);
    set(blob, S_MOE_GU, moe_gu::A_NCTR, b.moe_nctr);
    set(blob, S_MOE_GU, moe_gu::A_K, HIDDEN as u64);
    set(blob, S_MOE_GU, moe_gu::A_N, MOE_SH_N);
    set(blob, S_MOE_GU, moe_gu::A_SPK, o.ks_gu);

    // ---- S_MOE_DOWN (18) — moe_down_reduce_finalize ----------------------
    // `fused_st_moe_down.rs:10-26`, reads verified against the body (`:130-141`
    // + `:126-129`). Slots 1152/1153/1158 are now INERT RESERVATIONS: slice 12
    // resolved the tier-2 down trio per layer from the fused weight table
    // instead (`cx.wt[l*84 + MG_W_T2C/T2S/WS2]`, header "PER-LAYER WEIGHTS"
    // :27-37), so the body never loads them (`A_W4`/`A_W_SCALE`/`A_WSD` are
    // `#[allow(dead_code)]` there). They stay filled with layer 0's values so
    // the window documents the wired 15-arg order, and `validate()` no longer
    // demands `l0.tier2_*` for that reason alone. `A_SPLIT_K` (1166) is the one
    // slot the body really reads and whose value is baked twice: the reduce's
    // `sp < 4` and the counter gate `o % 40 == 39` are literals, hence the
    // (8,4) invariant check in `validate`.
    set(blob, S_MOE_DOWN, moe_down::A_W4, l0.tier2_codes);
    set(blob, S_MOE_DOWN, moe_down::A_W_SCALE, l0.tier2_scales);
    set(blob, S_MOE_DOWN, moe_down::A_SLOT_MAP, b.slot);
    set(blob, S_MOE_DOWN, moe_down::A_A4, b.a4_down);
    set(blob, S_MOE_DOWN, moe_down::A_A_SCALE, b.asc_down);
    set(blob, S_MOE_DOWN, moe_down::A_RW, b.rweights);
    set(blob, S_MOE_DOWN, moe_down::A_WSD, l0.tier2_wscale);
    set(blob, S_MOE_DOWN, moe_down::A_SH_OUT, b.sh_out);
    set(blob, S_MOE_DOWN, moe_down::A_GATE_SCALAR, b.moe_g);
    set(blob, S_MOE_DOWN, moe_down::A_DOWN16, b.down_k1);
    set(blob, S_MOE_DOWN, moe_down::A_FINAL_OUT, b.attn_out);
    set(blob, S_MOE_DOWN, moe_down::A_NCTR, b.moe_nctr);
    set(blob, S_MOE_DOWN, moe_down::A_K, MOE_SH_N);
    set(blob, S_MOE_DOWN, moe_down::A_N, HIDDEN as u64);
    set(blob, S_MOE_DOWN, moe_down::A_SPLIT_K, o.ks_down);

    // ---- S_MOE_SHDOWN (26) — gemv_nvfp4_row4, shared expert down ---------
    // Window FILLED as derived, and the derivation HELD: slice 9's
    // `fused_st_moe_shdown.rs` has landed and its ARG PLAN (`:102-112`) names
    // this module as its source — same order as the S_OUT_PROJ port of the same
    // kernel, and `A_M`/`A_N` do name the same slot 1668.
    // x = d_sh_m (what S_MOE_GATEUP slot 2245 writes), out = d_sh_out (what
    // S_MOE_DOWN slot 1159 adds in), m = 2560 = the kernel's own grid.x,
    // k = 640. Weight pair layer-blind as filled (`FfnLayer0`): the landed port
    // DID move to `cx.wt[l*84 + MG_W_SHD_W(17)/MG_W_SHD_S(18)]`
    // (`fused_st_moe_shdown.rs:357-360`), exactly as slices 11/12 did for the
    // router and the tier-2 trio, so 1664/1665 are exactly the inert
    // reservations that header marks them (`:218-221`) and `l0.sh_down*` can go.
    // No new boundary: the stage runs barrier-free inside the router's +17
    // interval (`fused.rs:607`, the one close `b!()` at `fused.rs:608`, and
    // `fused.rs:508-509` "the two wired tails add nothing to `k`"), so BPL stays
    // 20 (`fused.rs:237`) and `A_NBOUND` keeps the derived launch count above
    // (`fused.rs:658-660`, CONTRACT.md:19) — never the lead-side subtotal.
    set(blob, S_MOE_SHDOWN, moe_shdown::A_W, l0.sh_down);
    set(blob, S_MOE_SHDOWN, moe_shdown::A_SC, l0.sh_down_s);
    set(blob, S_MOE_SHDOWN, moe_shdown::A_X, b.sh_m);
    set(blob, S_MOE_SHDOWN, moe_shdown::A_OUT, b.sh_out);
    set(blob, S_MOE_SHDOWN, moe_shdown::A_M, HIDDEN as u64);
    set(blob, S_MOE_SHDOWN, moe_shdown::A_K, MOE_SH_N);

    // ---- S_COMBINE_MEGA (32) — hc_combine_kernel, the wired mix -----------
    // `fused_st_combine_mega.rs:33-40`. `out` aliases `residual` (the host
    // passes `res` twice, `hc_combine`); the table-free mix is layer-invariant
    // and `l` is ignored by the body.
    set(blob, S_COMBINE_MEGA, combine_mega::A_RES, b.res_hc);
    set(blob, S_COMBINE_MEGA, combine_mega::A_BLOCK_OUT, b.attn_out);
    set(blob, S_COMBINE_MEGA, combine_mega::A_INJECT, b.inject);
    set(blob, S_COMBINE_MEGA, combine_mega::A_OUT, b.res_hc);
    set(blob, S_COMBINE_MEGA, combine_mega::A_DIM, HIDDEN as u64);
    debug_assert_eq!(combine_mega::A_OUT, combine_mega::A_RES + 3);

    // ---- S_MOE_GATEUP (35) — router_sh_gateup ----------------------------
    // `fused_st_moe_gateup.rs:30-44`. Layer-invariant by construction: the six
    // per-layer weights come from `cx.wt[l*84 + 12/19/13/14/15/16]`, the launch
    // parameter, not from this window (header:46-57).
    set(blob, S_MOE_GATEUP, moe_gateup::A_X, b.cur);
    set(blob, S_MOE_GATEUP, moe_gateup::A_OUT, b.router_logits);
    set(blob, S_MOE_GATEUP, moe_gateup::A_M, MOE_EXPERTS);
    set(blob, S_MOE_GATEUP, moe_gateup::A_K, HIDDEN as u64);
    set(blob, S_MOE_GATEUP, moe_gateup::A_SCALAR_OUT, b.moe_g);
    set(blob, S_MOE_GATEUP, moe_gateup::A_SH_OUT, b.sh_m);
    set(blob, S_MOE_GATEUP, moe_gateup::A_SH_M, MOE_SH_N);

    // ---- S_QUANT_SHARED (36) — NOT filled, deliberately ------------------
    // Window 2304..2368 belongs to slice 10's `f_quant_shared` port, which is
    // not in the tree; its five operands and their snapshot sources are listed
    // in [`quant_shared`]. This file neither writes nor zeroes those words:
    // inventing a slot order here would put a second, disagreeing value in the
    // blob, and zeroing them would delete whatever the lead fills there later.
    // Everything the stage needs already exists (`bufs.cur`, `bufs.a4`,
    // `bufs.asc`, `o.n_sel`, `HIDDEN`), so slice 10 costs no new allocation.
    const {
        assert!(
            quant_shared::A_LAST < BLOB_U64 && S_QUANT_SHARED == S_MAX - 1,
            "stage 36's window must be inside the base band this file must not exceed"
        );
    }

    // ---- the idle head-tap blocks, asserted empty ------------------------
    for sid in IDLE_WINDOW_SIDS {
        debug_assert!(
            window(blob, *sid).iter().all(|&w| w == 0),
            "window of stage {sid} must stay empty: the head taps read the S_HC_* bases"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WAVE12B row G61: the three-part grade for `P_MOE_GATEUP` (61), the window
// `WAVE12.md` §1 items 1-5 shape requires of every producer: read-list <->
// write-list equality, a null operand clearing the window instead of writing
// half of it, and idempotence.
// ---------------------------------------------------------------------------
