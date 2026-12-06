//! Pure host fill for the hyper-connection stages of the `fused_decode`
//! argument blob: `S_HC_NORM` (1), `S_HC_DOWN` (2), `S_HC_UP` (3) and the
//! head-tap region they also serve.
//!
//! PLAN.md §2 row 47 (host fill split, section E). Contract:
//! `record/fuse/CONTRACT.md`; bodies: `rustgpu/src/kernels/fused_st_hc_norm.rs`,
//! `fused_st_hc_down.rs`, `fused_st_hc_up.rs` (slices 14/15/16 own those — this
//! file reads them and never edits them); head-tap record:
//! `record/fuse/bind/head-taps.md`; slot map: `record/fuse/ARGS-SLOT-MAP.md`
//! §S_HC_NORM/S_HC_DOWN/S_HC_UP.
//!
//! ## What lives here
//!
//! CUDA-free by construction: no `CudaStream`, no `NativeModel`, no `unsafe`,
//! no allocation on the fill path, no external crate. The operands are plain
//! `u64`s — every one is either a device address somebody else produced or a
//! baked scalar — so this module compiles and unit-tests as a crate root on its
//! own, and it can be wired into `fused_args_ffn`/`fused_args` (the A builders)
//! without touching a driver call.
//!
//! | window | SID | slots used | content |
//! |---|---|---|---|
//! | 64..128    | `S_HC_NORM` 1 | 64..68    | norm tap: `d_res_hc`, `d_xn`, `u64[97]` norm bank, 2560, `1e-6f32` |
//! | 128..192   | `S_HC_DOWN` 2 | 128..139  | down tap: banks, `d_xn`, `d_partials`, `d_lo`, ctr/ctr_head, 320/10240/20/0.25, ks_head 10 |
//! | 192..256   | `S_HC_UP`   3 | 192..204  | up tap: banks, `d_xn`, `d_lo`, `d_cur`, inject trio, 2560/320/10240, `d_gate` |
//!
//! ## What this file must NOT touch
//!
//! * `S_HEAD_NORM`/`S_HEAD_DOWN`/`S_HEAD_UP` (27/28/29, words 1728/1792/1856)
//!   stay EMPTY — `head-taps.md` §3 and §7.8: the head taps replay the `S_HC_*`
//!   bodies with tap index `l = 96`, and those bodies address their slots off
//!   the `S_HC_*` SID constants. Filling 27/28/29 instead would leave the head
//!   taps reading layer pointers with the wrong weights, silently. Those three
//!   windows belong to `fused_args_head.rs` (slice 7), which owns 0, 19..25,
//!   27..31, 33, 34; this file only asserts that its own fill cannot reach them.
//! * `S_SILU_SCALE` (33) and `S_COLLAPSE` (34): stage 28 and stage 33 are only
//!   correct as a pair (`head-taps.md` §5, §7.7), but their windows are slice 7's.
//! * The drafter windows 82/83 (§"BASE→DRAFTER TAP SEAM" below): this file
//!   documents the pointer/stride contract and never writes them — slice 42
//!   (`fused_args_draft.rs`) fills them.
//!
//! ## Ownership overlap the lead must resolve
//!
//! `fused_args_ffn.rs` (slice 6) currently fills windows 64/128/192 itself with
//! the identical slot map. When the E modules are wired in, that block is
//! deleted and `build_fused_args_ffn` delegates to
//! [`fill_fused_args_hc`]; the two fills must not both run into one blob (they
//! write the same values, so a double fill is harmless, but only one owner is
//! auditable).
//!
//! ## Blob size
//!
//! `u64[6144]` = `D_MAX * ARG_STRIDE` = 96 * 64 = 48 KB (CONTRACT.md "Stage ids
//! and the blob"). The base program only needs `S_MAX * 64` = 2304 words; the
//! frozen length already covers the drafter wave, so nothing resizes later.
//! [`fill_fused_args_hc`] takes `&mut [u64; BLOB_U64]`, so the window bounds are
//! checked by the type system; [`try_fill_fused_args_hc`] adapts a slice.

// WAVE13 F5: no file-wide `#![allow(dead_code)]`. The operand paths ARE wired —
// `fill_fused_args_hc` runs from production `fused_args.rs:3564` (operands from
// `hc_operands`, `fused_args.rs:3519`/`2650`), and `fill_pre_hc`/`hc_pre_operands`
// from `fused_args.rs:3316`/`3333`. Helpers that still have NO production caller
// carry an item-level `#[allow(dead_code)]` with the named reason (bank-builder
// chain, drafter seam awaiting slices 35/36, test-only audit value), so a future
// dead OPERAND helper can never hide behind module-wide silence.

// ---------------------------------------------------------------------------
// ABI constants mirrored from rustgpu/src/kernels/fused.rs (the engine crate
// does not depend on the kernel crate).
// ---------------------------------------------------------------------------

/// Every stage owns 64 u64 arg slots (fused.rs `ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// One past the last drafter id (CONTRACT.md: `64..D_MAX`).
pub(crate) const D_MAX: usize = 96;
/// Frozen blob length in u64 words: `D_MAX * ARG_STRIDE` = 6144 = 48 KB.
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;

// Stage ids of this module's three windows (fused.rs `S_HC_*`).
pub(crate) const S_HC_NORM: usize = 1;
pub(crate) const S_HC_DOWN: usize = 2;
pub(crate) const S_HC_UP: usize = 3;
// Program/barrier ids whose windows must stay empty (documented, never written).

// Model geometry (`native_engine.rs:24-29`, mirrored; HIDDEN/HC_DIM/HC are
// `pub(crate)` there but this file stays dependency-free).
/// `LAYERS` — the base model depth, i.e. the number of attn taps and of ffn taps.
pub(crate) const LAYERS: u64 = 48;
/// `HIDDEN`.
pub(crate) const HIDDEN: u64 = 2560;
/// `HC` — hyper-connection streams.
pub(crate) const HC_STREAMS: u64 = 4;
/// `HC_DIM` = `HC * HIDDEN`, the low-rank GEMV's K.
pub(crate) const HC_DIM: u64 = 10240;
/// `HC_LR` — the HC low-rank width, i.e. the down GEMV's M.
pub(crate) const HC_LR: u64 = 320;

/// `hc_mix`'s hardcoded split-K for the HC down GEMV (layer taps).
pub(crate) const HC_DOWN_KS: u64 = 20;
/// The head tap's split-K: `ksplit_pick(320, 10240) = ks_canonical = 10`
/// (`head-taps.md` §1, `fused_st_hc_down.rs` HEAD TAP).
pub(crate) const HC_DOWN_KS_HEAD: u64 = 10;
/// `gemv_mxfp8_ksplit_silu` grid x: `ceil(m/4)` with m = 320.
pub(crate) const DOWN_ROW_BLOCKS: u64 = 80;
/// Both split-K counters are `u64[DOWN_ROW_BLOCKS * 16]`.
pub(crate) const DOWN_CTR_U64: usize = (DOWN_ROW_BLOCKS as usize) * 16; // 1280
/// Words of `d_partials` the down stage binds: `m * ks` at the LARGEST ks.
pub(crate) const DOWN_PARTIAL_WORDS: usize = (HC_LR as usize) * (HC_DOWN_KS as usize); // 6400
/// `d_inj_ctr` is `u64[16*4]`.
pub(crate) const INJ_CTR_U64: usize = 16 * 4;

/// `A_NORM`/`A_EPS` travel as bits: `grouped_rmsnorm_4x`'s eps at the wired call
/// site (`hc_mix`) and in `mega_head_tail` are both literally `1e-6f32`.
const EPS_BITS: u64 = 1e-6f32.to_bits() as u64;
/// `A_SCALE` for the layer arm's fused silu (`v = acc * 0.25`).
const SILU_SCALE_BITS: u64 = 0.25f32.to_bits() as u64;

// `build_mega`'s weight-descriptor table: test-only bank-builder constants.

// ---------------------------------------------------------------------------
// Slot names, one module per stage, spelling-identical to the stage files.
// ---------------------------------------------------------------------------

/// `S_HC_NORM` (1), base 64. `fused_st_hc_norm.rs:107-111`.
pub(crate) mod hc_norm {
    use super::*;
    pub(crate) const SID: usize = S_HC_NORM;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 64
    pub(crate) const A_RES: usize = BASE; // 64
    pub(crate) const A_XN: usize = BASE + 1; // 65
    pub(crate) const A_NORM: usize = BASE + 2; // 66
    pub(crate) const A_DIM: usize = BASE + 3; // 67
    pub(crate) const A_EPS: usize = BASE + 4; // 68
    /// Highest slot written, and how many of the 64 are live.
    pub(crate) const LAST: usize = A_EPS;
    pub(crate) const LIVE: usize = 5;
}

/// `S_HC_DOWN` (2), base 128. `fused_st_hc_down.rs:84-95`.
pub(crate) mod hc_down {
    use super::*;
    pub(crate) const SID: usize = S_HC_DOWN;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 128
    pub(crate) const A_DOWN: usize = BASE; // 128
    pub(crate) const A_DOWN_S: usize = BASE + 1; // 129
    pub(crate) const A_X: usize = BASE + 2; // 130
    pub(crate) const A_PART: usize = BASE + 3; // 131
    pub(crate) const A_OUT: usize = BASE + 4; // 132
    pub(crate) const A_CTR: usize = BASE + 5; // 133
    pub(crate) const A_M: usize = BASE + 6; // 134
    pub(crate) const A_K: usize = BASE + 7; // 135
    pub(crate) const A_KS: usize = BASE + 8; // 136
    pub(crate) const A_SCALE: usize = BASE + 9; // 137
    pub(crate) const A_KS_HEAD: usize = BASE + 10; // 138 (head arm only)
    pub(crate) const A_CTR_HEAD: usize = BASE + 11; // 139 (head arm only)
    pub(crate) const LAST: usize = A_CTR_HEAD;
    pub(crate) const LIVE: usize = 12;
}

/// `S_HC_UP` (3), base 192. `fused_st_hc_up.rs:90-103`.
pub(crate) mod hc_up {
    use super::*;
    pub(crate) const SID: usize = S_HC_UP;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 192
    pub(crate) const A_W: usize = BASE; // 192
    pub(crate) const A_SC: usize = BASE + 1; // 193
    pub(crate) const A_XN: usize = BASE + 2; // 194
    pub(crate) const A_LO: usize = BASE + 3; // 195
    pub(crate) const A_CUR: usize = BASE + 4; // 196
    pub(crate) const A_INJW: usize = BASE + 5; // 197
    pub(crate) const A_INJ_OUT: usize = BASE + 6; // 198
    pub(crate) const A_INJ_PART: usize = BASE + 7; // 199
    pub(crate) const A_INJ_CTR: usize = BASE + 8; // 200
    pub(crate) const A_M: usize = BASE + 9; // 201
    pub(crate) const A_K: usize = BASE + 10; // 202
    pub(crate) const A_KN: usize = BASE + 11; // 203
    pub(crate) const A_GATE: usize = BASE + 12; // 204 (head arm only)
    pub(crate) const LAST: usize = A_GATE;
    pub(crate) const LIVE: usize = 13;
}

// Window bounds are a compile-time fact, not a test-time one.
const _: () = assert!(hc_norm::BASE / ARG_STRIDE == S_HC_NORM);
const _: () = assert!(hc_norm::LAST / ARG_STRIDE == S_HC_NORM);
const _: () = assert!(hc_down::BASE / ARG_STRIDE == S_HC_DOWN);
const _: () = assert!(hc_down::LAST / ARG_STRIDE == S_HC_DOWN);
const _: () = assert!(hc_up::BASE / ARG_STRIDE == S_HC_UP);
const _: () = assert!(hc_up::LAST / ARG_STRIDE == S_HC_UP);
const _: () = assert!(BLOB_U64 == 6144);
const _: () = assert!(hc_up::LAST < BLOB_U64);

// ---------------------------------------------------------------------------
// ARMH1 - THE TWO BF16 FORMAT-SELECTOR WORDS (blob 148 and 212)
// ---------------------------------------------------------------------------
//
// Both HC stage bodies branch on a word at offset 20 of their OWN window, and
// both words are unpublished by this file today, so both legs are compiled,
// statically reachable and DARK:
//
//   * `S_HC_DOWN` + 20 = blob word 148 (`fused_st_hc_down.rs:869-870`,
//     branched `if cx.a64(A_DOWN_BF16) != 0` at :145). This one is NOT a tag:
//     :935 casts the word to `*const u64`, :936 dereferences `*bank.add(l)`,
//     and :937-940 refuse a non-null selector whose tap row is null. The only
//     legal non-zero value is the address of a `u64` bank of per-tap BF16 down
//     rows, indexed exactly as `A_DOWN` (128) is. Writing a literal `1` here
//     selects the leg and then dereferences 1 as an address.
//   * `S_HC_UP` + 20 = blob word 212 (`fused_st_hc_up.rs:176-177`, branched
//     `!= 0` at :515). This one IS a plain non-zero tag, and 0 keeps selecting
//     the MXFP8 leg (`:505-511`'s operand refusal is the fp8 leg's own).
//
// Polarity is a per-stage fact, never a global one: 148 and 212 select on
// NON-ZERO, while `fused_st_head.rs:262` (word 1281) and
// `fused_st_ple_value.rs:364` (word 1477) select on ZERO.
//
// Deliberately NOT entered in `HC_SLOTS` / `HC_LIVE_SLOTS` /
// `HC_POINTER_SLOTS`. A slot-table entry would move
// `assert!(HC_LIVE_SLOTS == HC_SLOTS.len())` (same module, below the fills), re-open the slice-9
// diff against `record/fuse/ARGS-SLOT-MAP.md`, and declare a tier-1 base
// operand whose ledger row lives in `fused_args.rs` (`:2322` == 140 pointers /
// `:2326` == 8 scalars), which a DARK word cannot be added to. The publish is
// therefore a `set()` that NAMES the word, which is what the kernel comment
// itself asks for (`fused_st_hc_up.rs:158-170`: the word is unnamed by
// `HC_SLOTS`, outside `HC_POINTER_SLOTS` and outside `DEV_READ_HC_UP`'s
// offsets 0..17, so reading offset 20 starts no operand the tier-1 ledger must
// first declare). Every index below is a descriptor index (`sid * ARG_STRIDE +
// off`, `ARG_STRIDE` = 64 at `rustgpu/src/kernels/fused.rs:920`), never an arm
// name, and this adds no `load_function` call.

/// `S_HC_DOWN` window offset 20 == blob word 148 (retired BF16 down-row selector; always 0 for MXFP8).
pub(crate) const HC_A_DOWN_BF16: usize = hc_down::SID * ARG_STRIDE + 20;
/// `S_HC_UP` window offset 20 == blob word 212 (retired BF16 up-leg selector; always 0 for MXFP8).
pub(crate) const HC_A_UP_BF16: usize = hc_up::SID * ARG_STRIDE + 20;

const _: () = assert!(HC_A_DOWN_BF16 == 148, "S_HC_DOWN selector is word 148");
const _: () = assert!(HC_A_UP_BF16 == 212, "S_HC_UP selector is word 212");
const _: () = assert!(HC_A_DOWN_BF16 - hc_down::BASE == 20);
const _: () = assert!(HC_A_UP_BF16 - hc_up::BASE == 20);
const _: () = assert!(HC_A_DOWN_BF16 - hc_down::BASE < ARG_STRIDE,
    "word 148 stays inside stage 2's own 64-word window");
const _: () = assert!(HC_A_UP_BF16 - hc_up::BASE < ARG_STRIDE,
    "word 212 stays inside stage 3's own 64-word window");

/// The three windows this module owns, in blob order.
pub(crate) const HC_WINDOWS: [usize; 3] = [S_HC_NORM, S_HC_DOWN, S_HC_UP];

// ---------------------------------------------------------------------------
// THE HEAD-TAP REGION (tap index 96)
// ---------------------------------------------------------------------------
//
// The head tail is not a fourth window: it is a third VALUE of `l` on the same
// three windows. `fused.rs` calls `run(cx, 96)` for boundaries 967/968/970
// (`HEAD_TAP` in each stage file), so every operand the head needs is either
//
//   * a table entry at index 96 — the six `u64[97]` banks, or
//   * a slot the layer arms never read — 138 `A_KS_HEAD`, 139 `A_CTR_HEAD`,
//     204 `A_GATE`, or
//   * layer-invariant and shared verbatim — 64 `A_RES`, 65 `A_XN`, 67 `A_DIM`,
//     68 `A_EPS`, 130 `A_X`, 131 `A_PART`, 132 `A_OUT`, 194 `A_XN`, 195 `A_LO`.
//
// | tap slot | head meaning | source of the value |
//|---|---|---|
// | 66 `[96]`   | `cm.hc_head_norm` f32[4*HIDDEN] | `dt[51]` |
// | 128 `[96]`  | `cm.hc_head_down` F8_E4M3 [320,10240] | `dt[52]` |
// | 129 `[96]`  | `cm.hc_head_down_s` UE8M0 | `dt[53]` |
// | 192 `[96]`  | `cm.hc_head_up` F8_E4M3 [10240,320] | `dt[54]` |
// | 193 `[96]`  | `cm.hc_head_up_s` UE8M0 (10 groups/row) | `dt[55]` |
// | 197 `[96]`  | unread (the head tap has no inject) | written 0 |
// | 138         | `ks` for the head down = 10 | baked |
// | 139         | head-private split-K counter `u64[1280]`, zero-initialised | operand |
// | 204         | `d_gate` f32[4*HIDDEN], the head up's destination | operand |
//
// Three head-tap invariants the fill cannot express but every caller must keep,
// because breaking them is silent (`head-taps.md` §7):
//
// 1. **139 must not alias 133.** `A_CTR` is phase-sensitive at 20 arrivals per
//    row block; a 10-arrival head tap leaves it at 10 (mod 20), so the next
//    token's first layer tap folds half-way through its group.
//    [`HcFusedOperands::gaps`] rejects the alias.
// 2. **204 must not alias 196 (`d_cur`).** The head up writes `d_gate` and
//    `S_COLLAPSE` (34) turns `d_gate` into `d_cur`; writing `d_cur` directly
//    makes the collapse gate an already-collapsed vector.
// 3. **138 is 10, never 20.** Reusing `A_KS` gives a 20-slice fold on a
//    1600-CTA virtual grid: different association, different bits.
//
// The head norm additionally changes THREAD COUNT (layer taps replay
// `ORIG_NTHR = 1024`, the head tap runs `HEAD_NTHR = 256` — the fused CTA is
// exactly 256). That is keyed off `l == 96` inside the body and has no slot.

// ---------------------------------------------------------------------------
// BASE -> DRAFTER TAP SEAM  (read this, do not re-derive it)
// ---------------------------------------------------------------------------
//
// The five HC taps `[5, 15, 25, 35, 45]` (`DFLASH2_TARGET_LAYERS` ==
// `dflash2_serve::TARGET_LAYER_IDS`, both length `DFLASH2_NUM_LAYERS = 5`) are
// the ONLY data the base decode step hands to the drafter. The wired producer
// is `native_engine.rs:4644-4658` (decode) / `capture_grouped_taps`
// `:9797-9815` (batched), both routed through
// `dflash2_forward::launch_dflash2_tap_capture_step` / `_batch`, whose kernels
// are `dflash2_tap_hc_mean` and `dflash2_tap_hc_mean_batch`
// (`rustgpu/src/kernels/dflash2.rs:1170` / `:1195`). Slices 35/36 port those
// two kernels as drafter ids 82/83; slices 7/31/32 bind the pointers.
//
// ### Producer geometry (one tap)
//
// | quantity | value | where it comes from |
// |---|---|---|
// | source pointer | `d_res_hc` device base | [`HcBuffers::res_hc`] — the SAME word as blob slot 64 |
// | source layout | stream-major `f32[4][2560]` | `device_tap_hc_mean_row` reads `res[i]`, `res[d+i]`, `res[2d+i]`, `res[3d+i]` (dflash2.rs:1150-1153) |
// | per-stream stride | 2560 f32 = 10240 B | `DFLASH2_HIDDEN_SIZE` |
// | reduction | `(s0+s1+s2+s3) * 0.25f32` | dflash2.rs:1154, fixed order, no tree |
// | destination | `d_taps + (row*12800 + slot*2560) f32` | [`HcTapRegion::dst`] |
// | tap slot stride | 2560 f32 = 10240 B | one `hidden` per slot |
// | feature row stride | 12800 f32 = 51200 B | `DFLASH2_FEATURE_DIM = NUM_TAPS * HIDDEN` |
// | guard | `slot < 5 && hidden > 0`, else the CTA returns | dflash2.rs:1176 |
// | grid / block (step) | `(ceil(2560/256), 1) = (10, 1)`, `(256, 1, 1)` | `launch_dflash2_tap_capture_view` |
// | grid / block (batch) | `(10, n_rows)`, `(256, 1, 1)` | `launch_dflash2_tap_capture_batch` |
//
// ### When each slot is written
//
// The tap of layer `l` fires AFTER that layer's post-MoE combine, i.e. after
// `S_COMBINE_MEGA (tap 48+l)`: boundary `K0(l) + 20` = 126, 326, 526, 726, 926
// for `l = 5, 15, 25, 35, 45` ([`tap_boundary_after_layer`]; layer 47's is 966,
// right before the 967 head norm). It reads the residual, not `d_cur`/`d_xn`,
// so it needs no operand beyond `d_res_hc` and its `d_taps` slice. `d_res_hc`
// is overwritten by the very next combine, which is why all five slots must
// land inside one fused launch (`fused.rs` lists the eager `capture_tap` nodes
// as "no stage id" — ids 82/83 are what closes that gap).
//
// ### Consumers of the same buffer (so the bind is done once)
//
// | id | kernel | reads |
// |---|---|---|
// | 64 | `dflash2_tap_proj` | `taps + tok*12800` rows x `fc_w [2560,12800]` BF16 |
// | 83 | `dflash2_tap_hc_mean_batch` | writes slot `s` of rows `0..n_rows` |
//
// Row 0 of `d_taps` is the current token at decode; the verify path commits
// accepted rows `0..n_accepted` before the next draft
// (`dflash2_forward.rs:2171-2192`), so `n_rows` is the ONLY per-round variable
// in the region.
//
// ### Drafter window (DERIVED — proposal, not authority)

// ---------------------------------------------------------------------------
// PF15-HC-MIX: the P_HC_* PREFILL WINDOWS (BRIEF-P1 §2.4 ids 54/55/56, §2.3
// PRE_W = 16, §2.6 run_pre contract). Host-side word map + CUDA-free fill for
// the w-row twins `run_pre` in the three stage files. The S_* -> P_* word
// mapping claimed by those files is stamped HERE and is the authority:
//   S_HC_NORM (1) -> P_HC_NORM (54)  words 0..4 mirror A_RES..A_EPS verbatim
//   S_HC_DOWN (2)-> P_HC_DOWN (55)  words 0..9 mirror A_DOWN..A_SCALE
//   S_HC_UP   (3)-> P_HC_UP   (56)  words 0..11 mirror A_W..A_KN
// (the head-arm-only slots 138/139/204 and word-10/11 A_KS_HEAD/A_CTR_HEAD of
// DOWN have NO prefill analogue: prefill never runs tap 96; `run_pre` refuses
// it). Words 10+ are the new prefill claims: rows, per-row strides and the
// fold capacity. All three windows sit in the deliberately-unallocated [37,64)
// headroom inside the frozen 6144-word blob — D_MAX, BLOB_U64 and S_* fills
// do not move, and no byte of device memory is allocated: every per-row base
// is an existing 128-deep Batch twin (`b.res/b.xn/b.lo/b.cur/b.gate/b.inject`,
// the same fields the deleted `hc_mix_batch` consumed; `native_engine.rs:
// 4301-4304` allocs) or the existing counter banks indexed to fill
// (`d_down_ctr` u64[80*16] == DOWN_ROW_BLOCKS * PRE_W exactly;
// `d_inj_ctr` u64[16*4] == PRE_W * 4 exactly).
// ---------------------------------------------------------------------------

/// BRIEF-P1 §2.3: the ONE prefill width. Rows past the chunk's real length
/// are masked, never skipped; this is also the `bt > 16` boundary — the HC-up
/// leg is the lane that refuses if the width ever grows (native_engine.rs:
/// 10389 is PF04's range; this wave does NOT raise it).
pub(crate) const PRE_W: u64 = 16;
/// Wide-`W` maximum prefill chunk rows (`WIDE_W_ABI_CONTRACT.md` §2.2).
/// `PRE_W` stays `16` for legacy masked-width invariants and `<= 16` chunks.
pub(crate) const PRE_W_MAX: u64 = 2048;
/// SID band of the prefill windows (§2.4). Mirrors the `fused.rs` consts the
/// way `S_HC_*` above mirrors them; PF01 publishes the authoritative pair.
pub(crate) const P_HC_NORM: usize = 54;
pub(crate) const P_HC_DOWN: usize = 55;
pub(crate) const P_HC_UP: usize = 56;
/// The twin of `S_COMBINE_MEGA` (32), NOT of the eager `S_COMBINE` (4) whose
/// 1024-thread combine+norm body has no w-row sibling; `fused.rs:1099`.
pub(crate) const P_COMBINE: usize = 57;

/// `P_HC_NORM` (54), base 3456. Words 0..4 are the `hc_norm` 64..68 map at
/// the batch bases; 5..7 are the row claim and the two HC_DIM row strides.
pub(crate) mod hc_norm_pre {
    use super::*;
    pub(crate) const SID: usize = P_HC_NORM;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3456
    pub(crate) const A_RES: usize = BASE; // b.res batch base
    pub(crate) const A_XN: usize = BASE + 1; // b.xn batch base
    pub(crate) const A_NORM: usize = BASE + 2; // SAME u64[97] bank as slot 66
    pub(crate) const A_DIM: usize = BASE + 3; // HIDDEN
    pub(crate) const A_EPS: usize = BASE + 4; // 1e-6 bits
    pub(crate) const A_ROWS: usize = BASE + 5; // 1..=PRE_W_MAX real rows
    pub(crate) const A_RES_STRIDE: usize = BASE + 6; // HC * HIDDEN
    pub(crate) const A_XN_STRIDE: usize = BASE + 7; // HC * HIDDEN
}

/// `P_HC_DOWN` (55), base 3520. Words 0..9 are the `hc_down` 128..137 layer
/// map; 10..14 carry the row claim and the per-row fold geometry; 15..16 carry
/// Wide-`W` BF16 TC inputs/outputs.
pub(crate) mod hc_down_pre {
    use super::*;
    pub(crate) const SID: usize = P_HC_DOWN;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3520
    pub(crate) const A_DOWN: usize = BASE;
    pub(crate) const A_DOWN_S: usize = BASE + 1;
    pub(crate) const A_X: usize = BASE + 2; // b.xn batch base
    pub(crate) const A_PART: usize = BASE + 3; // per-row partials region base
    pub(crate) const A_OUT: usize = BASE + 4; // b.lo batch base
    pub(crate) const A_CTR: usize = BASE + 5; // d_down_ctr (1280 u64, see proof)
    pub(crate) const A_M: usize = BASE + 6; // HC_LR = 320
    pub(crate) const A_K: usize = BASE + 7; // HC_DIM = 10240 (trunk-widest K)
    pub(crate) const A_KS: usize = BASE + 8; // 20
    pub(crate) const A_SCALE: usize = BASE + 9; // 0.25 bits
    pub(crate) const A_ROWS: usize = BASE + 10;
    pub(crate) const A_X_STRIDE: usize = BASE + 11; // HC_DIM
    pub(crate) const A_OUT_STRIDE: usize = BASE + 12; // HC_LR
    pub(crate) const A_PART_STRIDE: usize = BASE + 13; // HC_LR * HC_DOWN_KS
    pub(crate) const A_PART_CAP: usize = BASE + 14; // words available
}

/// `P_HC_UP` (56), base 3584. Words 0..11 are the `hc_up` 192..203 layer map
/// (no A_GATE analogue); 12..17 carry the row claim and per-row strides;
/// 18..21 carry Wide-`W` BF16 inputs and fused MXFP8 `b.cur` outputs.
pub(crate) mod hc_up_pre {
    use super::*;
    pub(crate) const SID: usize = P_HC_UP;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3584
    pub(crate) const A_W: usize = BASE;
    pub(crate) const A_SC: usize = BASE + 1;
    pub(crate) const A_XN: usize = BASE + 2;
    pub(crate) const A_LO: usize = BASE + 3;
    pub(crate) const A_CUR: usize = BASE + 4;
    pub(crate) const A_INJW: usize = BASE + 5;
    pub(crate) const A_INJ_OUT: usize = BASE + 6;
    pub(crate) const A_INJ_PART: usize = BASE + 7;
    pub(crate) const A_INJ_CTR: usize = BASE + 8;
    pub(crate) const A_M: usize = BASE + 9; // HIDDEN
    pub(crate) const A_K: usize = BASE + 10; // HC_LR
    pub(crate) const A_KN: usize = BASE + 11; // HC_DIM
    pub(crate) const A_ROWS: usize = BASE + 12;
    pub(crate) const A_XN_STRIDE: usize = BASE + 13; // HC_DIM (== A_KN)
    pub(crate) const A_LO_STRIDE: usize = BASE + 14; // HC_LR
    pub(crate) const A_CUR_STRIDE: usize = BASE + 15; // HIDDEN
    pub(crate) const A_INJ_PART_STRIDE: usize = BASE + 16; // 32 words/row
    pub(crate) const A_INJ_OUT_STRIDE: usize = BASE + 17; // 4 f32/row
    /// Wide-`W`: fused E4M3 quantized `b.cur` output (`b.cur_e4m3`, `0` = disabled).
    pub(crate) const A_CUR_E4M3: usize = BASE + 20; // 3604
    /// Wide-`W`: fused UE8M0 scale output (`b.cur_sc`, `0` = disabled).
    pub(crate) const A_CUR_SC: usize = BASE + 21; // 3605
    pub(crate) const LAST: usize = A_CUR_SC;
}

/// `P_COMBINE` (57), base 3648 — the twin of `S_COMBINE_MEGA` (32), NOT of the
/// eager `S_COMBINE` (4), whose 1024-thread combine+norm port gets no w-row
/// sibling (`fused_st_combine_mega.rs`'s own ARG PLAN block is the authority;
/// the offsets below are that file's `PRE_*` consts re-derived from
/// `super::fused::P_COMBINE as usize * ARG_STRIDE`, disk :521-531).
///
/// The mix reads no tap-indexed table, so `l` enters the device body and is
/// ignored; nothing here is layer-varying. Word 9 is the stage's OWN loud
/// channel: `refuse_pre` (`fused_st_combine_mega.rs:549-556`) stores the
/// constant 1 from one thread of CTA 0 into the u64 it points at, before
/// `trap;`. What it must point at is what the device/host pair actually
/// stamps today: this window's word of the `done` bank's per-port refusal
/// region — `done_ptr + (PART_OFF_REFUSE + P_COMBINE) * 8` = word 1241 of the
/// 1280-word allocation (`fused_args.rs:439-457`, PART_OFF_REFUSE = 1184, 96
/// words, one per blob window id, D2H-graded; armed at
/// `native_engine.rs:17976-17986`, the same idiom `refuse_stamp_pre` uses for
/// P_EMBED at `fused_st_embed.rs:468-474`). It is NOT in the prefill barrier
/// counter bank: `PREFILL_BANK = 2` is a stage index into `stage_sync`'s
/// addressing, not a region anyone reads back (`fused_args.rs:3401-3404`). 0
/// for a standalone launch is tolerated by the device skipping the stamp —
/// and trapping anyway.
pub(crate) mod combine_pre {
    use super::*;
    pub(crate) const SID: usize = P_COMBINE;
    pub(crate) const BASE: usize = SID * ARG_STRIDE; // 3648
    /// `b.res` batch base, f32[PRE_W][4*HIDDEN] — read.
    pub(crate) const A_RES: usize = BASE;
    /// `b.attn` batch base, f32[PRE_W][HIDDEN] — the block output.
    pub(crate) const A_ATTN: usize = BASE + 1;
    /// `b.inject` batch base, f32[PRE_W][4] — the four HC stream gates.
    pub(crate) const A_INJECT: usize = BASE + 2;
    /// `b.res` AGAIN: the mix is in place, exactly as the m=1 host passes `res`
    /// twice through the same wrapper (`:619`, `PRE_OUT`).
    pub(crate) const A_OUT: usize = BASE + 3;
    /// `HIDDEN` = 2560.
    pub(crate) const A_DIM: usize = BASE + 4;
    /// `HC_DIM` = 4*HIDDEN = the res row stride the device pins to
    /// `GRID.0 * BLOCK` (= 40 * 256); a stride that is not four streams means
    /// the port is pointed at the wrong bank.
    pub(crate) const A_RES_ROW: usize = BASE + 5;
    /// `4` — the HC streams per row (`inj_row`, refused under 4).
    pub(crate) const A_INJ_ROW: usize = BASE + 6;
    /// `PRE_W` = 16: the PADDED program width, never the chunk length
    /// (`rows != PRE_W` is the masking-law refusal, `:656`).
    pub(crate) const A_ROWS: usize = BASE + 7;
    /// The chunk's REAL row count, 1..=16: the mask parameter. Rows at or past
    /// it run the identical instruction stream with a null store target.
    pub(crate) const A_NREAL: usize = BASE + 8;
    /// The refusal stamp flag (`PRE_REFUSE`): this stage's stamp destination.
    /// Armed by the host as the `P_COMBINE` word of the `done` bank's
    /// `PART_OFF_REFUSE` region; 0 is the standalone arm (stamp skipped,
    /// trap still fires).
    pub(crate) const A_REFUSE: usize = BASE + 9;
    pub(crate) const LAST: usize = A_REFUSE;
    /// The device's own `PRE_WORDS` (`fused_st_combine_mega.rs:535`) — 10 of
    /// the 64 words in the window are addressed.
    pub(crate) const WORDS: usize = 10;
}

/// The four prefill windows this file owns, in band order: 54 begins at word
/// 3456 immediately after PF14's out-proj window (53*64 = 3392..3456), and 57
/// at 3648; the neighbouring device asserts are the authority for that
/// arithmetic (`fused_st_hc_norm.rs:300`, `fused_st_hc_down.rs:489`,
/// `fused_st_hc_up.rs:528`, `fused_st_combine_mega.rs:153/521`).
pub(crate) const HC_PRE_WINDOWS: [usize; 4] = [P_HC_NORM, P_HC_DOWN, P_HC_UP, P_COMBINE];

const _: () = assert!(P_HC_NORM >= 37 && P_HC_NORM < 64);
const _: () = assert!(P_COMBINE >= 37 && P_COMBINE < 64);
const _: () = assert!(hc_norm_pre::BASE / ARG_STRIDE == P_HC_NORM);
const _: () = assert!(hc_down_pre::BASE / ARG_STRIDE == P_HC_DOWN);
const _: () = assert!(hc_up_pre::BASE / ARG_STRIDE == P_HC_UP);
const _: () = assert!(combine_pre::BASE / ARG_STRIDE == P_COMBINE);
const _: () = assert!(hc_norm_pre::BASE == 54 * ARG_STRIDE);
const _: () = assert!(combine_pre::BASE == 3648);
// 54/55/56/57 are four consecutive, disjoint 64-word windows inside the
// frozen band: no word of 57 leaks past BLOB_U64 and none overlaps 53.
const _: () = assert!(combine_pre::LAST / ARG_STRIDE == P_COMBINE);
const _: () = assert!(combine_pre::BASE == hc_up_pre::BASE + ARG_STRIDE);
const _: () = assert!(combine_pre::WORDS == 10 && combine_pre::A_REFUSE - combine_pre::A_RES == 9);
const _: () = assert!(hc_up_pre::LAST < BLOB_U64); // frozen blob, D_MAX unmoved
// Window-relative anchors must equal the S-side anchors the stage files assert
// (fused_st_hc_norm.rs:300-301, fused_st_hc_down.rs:489-491,
// fused_st_hc_up.rs:528-529), so the twins read the same words at the same
// offsets — the S_* -> P_* mapping re-verified, not copied.
const _: () = assert!(hc_norm_pre::A_EPS - hc_norm_pre::A_RES == 4);
const _: () = assert!(hc_down_pre::A_SCALE - hc_down_pre::A_DOWN == 9);
const _: () = assert!(hc_up_pre::A_KN - hc_up_pre::A_W == 11);
// Counter-buffer fit proofs (0 new bytes; PRE_W is pinned at exactly 16 by
// these, matching the :10389 boundary — a wider PRE_W must grow BOTH banks,
// which is a refusal, not a chunk raise).
const _: () = assert!(DOWN_CTR_U64 == DOWN_ROW_BLOCKS as usize * PRE_W as usize);
const _: () = assert!(INJ_CTR_U64 == PRE_W as usize * 4);
// Partials demand: PRE_W rows x HC_LR x ks(20) f32 words. At-risk leg of §3:
// k = HC_DIM = 10240 f32/row = 40,960 B against a dense_a8 ceiling of 128 x
// HIDDEN(2560) = 327,680 B (NOT the 128 x 6144 = 786,432 B claimed here) = 8
// rows < PRE_W = 16: REFUSES; the shipped port reads b.xn directly, 0 new bytes.
const DOWN_PRE_PARTIAL_WORDS: usize = HC_LR as usize * PRE_W as usize * HC_DOWN_KS as usize;

/// The per-row (128-deep) buffer bases [`fill_pre_hc`] stamps into the four
/// P windows. Every field is an existing allocation the engine already owns;
/// `partials_pre` is the per-row fold region claim and `partials_pre_words`
/// its capacity, which `run_pre` re-tests at dispatch and refuses under.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HcPreBuffers {
    /// Batch twin `b.res`, f32[rows][HC*HIDDEN] -> 54+0, and BOTH of the
    /// combine window's in-place pair 57+0 `A_RES` / 57+3 `A_OUT`.
    pub res: u64,
    /// Batch twin `b.attn`, f32[rows][HIDDEN] -> 57+1 (the post-attention
    /// block output the mix folds into `b.res`).
    pub attn: u64,
    /// Batch twin `b.xn` -> 54+1, 55+2, 56+2.
    pub xn: u64,
    /// Batch twin `b.lo`, f32[rows][HC_LR] -> 55+4, 56+3.
    pub lo: u64,
    /// Batch twin `b.cur`, f32[rows][HIDDEN] -> 56+4.
    pub cur: u64,
    /// Batch twin `b.inject`, f32[rows][4] -> 56+6 and 57+2 (the same bank,
    /// whose 4-f32 row pitch 57+6 restates as `inj_row`).
    pub inject: u64,
    /// Per-row partials region base -> 55+3.
    pub partials_pre: u64,
    /// f32 words that region holds; must be >= DOWN_PRE_PARTIAL_WORDS.
    pub partials_pre_words: u64,
    /// `d_hc_part` (320*8 f32; 16 rows x 32-word pitch = 512 <= 2560) -> 56+7.
    pub hc_part: u64,
    /// `d_down_ctr` u64[80*16] -> 55+5 (exactly PRE_W slots per row block).
    pub down_ctr: u64,
    /// `d_inj_ctr` u64[16*4] -> 56+8 (exactly PRE_W*4 slots).
    pub inj_ctr: u64,
    /// This window's refusal stamp word (`combine_pre::A_REFUSE`, 57+9):
    /// `refuse_pre` stores 1 into the u64 it points at, then traps. The
    /// engine arms it with `done_ptr + (PART_OFF_REFUSE + P_COMBINE) * 8` —
    /// word 1241 of the `done` bank's 96-word per-port refuse region
    /// (`fused_args.rs:439-457`; the same region `refuse_stamp_pre` stamps
    /// for P_EMBED, `fused_st_embed.rs:474`), NOT the prefill barrier counter
    /// bank (`PREFILL_BANK = 2` is a `stage_sync` stage index only,
    /// `fused_args.rs:3401-3404`). 0 is the standalone-launch arm — the
    /// device skips the stamp and traps anyway, so 0 is never a silent pass
    /// and never a gap.
    pub refuse_word: u64,
    /// Real rows in this chunk, 1..=PRE_W_MAX.
    pub rows: u64,
    /// Wide-`W`: fused E4M3 quantized `b.cur` (`b.cur_e4m3`, `0` = disabled)
    /// -> 56+20.
    pub cur_e4m3: u64,
    /// Wide-`W`: fused UE8M0 scales for `b.cur` (`b.cur_sc`, `0` = disabled)
    /// -> 56+21.
    pub cur_sc: u64,
}

/// Everything [`fill_pre_hc`] needs beyond the three P-window buffer sets:
/// the six banks and the layer count are SHARED with the m=1 windows — the
/// P twins index the identical u64[97] banks, so no second table is built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HcPreOperands {
    pub pre: HcPreBuffers,
    pub tables: HcTables,
    pub n_layers: u64,
}

impl HcPreOperands {
    /// Loud-before-launch gap list, same style as [`HcFusedOperands::gaps`]:
    /// absence is FAIL at the fill, not a zero at the dispatch.
    pub(crate) fn pre_gaps(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = Vec::new();
        let p = &self.pre;
        let t = &self.tables;
        let mut need = |name: &'static str, x: u64| {
            if x == 0 {
                v.push(name);
            }
        };
        // `A_RES`/`A_OUT` are the two required-non-null words of the combine
        // window (57+0 / 57+3, the same base twice) and the norm window's
        // source (54+0); `b.attn` is 57+1. All three name the stage that
        // refuses without them (`refuse_pre` stamps 57+9, then traps).
        need("pre.res (b.res twin, 54+0 and 57+0 A_RES / 57+3 A_OUT)", p.res);
        need("pre.attn (b.attn twin, 57+1)", p.attn);
        need("pre.xn (b.xn twin, +1/+2)", p.xn);
        need("pre.lo (b.lo twin, DOWN+4/UP+3)", p.lo);
        need("pre.cur (b.cur twin, UP+4)", p.cur);
        need("pre.inject (b.inject twin, 56+6 and 57+2)", p.inject);
        need("pre.partials_pre (DOWN+3)", p.partials_pre);
        need("pre.hc_part (UP+7)", p.hc_part);
        need("pre.down_ctr (DOWN+5)", p.down_ctr);
        need("pre.inj_ctr (UP+8)", p.inj_ctr);
        need("tables.norm (P_HC_NORM+2)", t.norm);
        need("tables.down (DOWN+0)", t.down);
        need("tables.down_s (DOWN+1)", t.down_s);
        need("tables.up (UP+0)", t.up);
        need("tables.up_s (UP+1)", t.up_s);
        need("tables.inject (UP+5)", t.inject);
        if p.rows == 0 || p.rows > PRE_W_MAX {
            v.push("pre.rows must be 1..=2048 (PRE_W_MAX; masked <= 16, wide TC > 16)");
        }
        if p.rows <= PRE_W && p.partials_pre_words < DOWN_PRE_PARTIAL_WORDS as u64 {
            v.push("pre.partials_pre_words < PRE_W*HC_LR*HC_DOWN_KS (fold would read a short region)");
        }
        if self.n_layers != LAYERS {
            v.push("n_layers must be 48: the prefill banks are [0..48) attn, [48..96) ffn");
        }
        v
    }
}

/// WAVE12 F-hc builder: the plain-valued (F4) constructor of
/// [`HcPreOperands`] for ONE prefill chunk. Every argument is a device `u64`
/// base, a word/f32 count, or the chunk's real row count as `usize` — there is
/// no `&NativeModel`, no `Batch`, no GPU call and no stream here, so the seam
/// row (H) can call it from `install_fused_prefill_chunk` without importing
/// engine internals into the args layer. The 48-deep `u64[97]` banks come in
/// through [`HcTables`], the same six bases the m=1 windows index: the P twins
/// read those very banks at tap index `l`, so prefill builds no second table.
///
/// `rows` is the chunk's REAL length (`1..=PRE_W_MAX`). Legacy callers leave
/// Wide-`W` BF16/E4M3 sidecar pointers zeroed; Wide-`W` callers use
/// [`hc_pre_wide_operands`].
/// Wide-`W` (`1..=PRE_W_MAX`) builder attaching fused MXFP8 `cur` outputs (`cur_e4m3`, `cur_sc`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_pre_wide_operands(
    res: u64,
    attn: u64,
    xn: u64,
    lo: u64,
    cur: u64,
    inject: u64,
    partials_pre: u64,
    partials_pre_words: u64,
    hc_part: u64,
    down_ctr: u64,
    inj_ctr: u64,
    refuse_word: u64,
    rows: usize,
    tables: HcTables,
    n_layers: u64,
    cur_e4m3: u64,
    cur_sc: u64,
) -> HcPreOperands {
    HcPreOperands {
        pre: HcPreBuffers {
            res,
            attn,
            xn,
            lo,
            cur,
            inject,
            partials_pre,
            partials_pre_words,
            hc_part,
            down_ctr,
            inj_ctr,
            refuse_word,
            rows: rows as u64,
            cur_e4m3,
            cur_sc,
        },
        tables,
        n_layers,
    }
}

/// Fill the four `P_HC_*`/`P_COMBINE` windows (54/55/56/57) for one prefill
/// chunk of `rows` real rows (1..=PRE_W). CUDA-free: pure u64 stamps into the
/// frozen blob; the S_* windows and their [`fill_fused_args_hc`] stay exactly
/// as they are (the m=1 legs still own decode/draft).
///
/// R7/F6 arm: the four windows are cleared to zeros FIRST and are only written
/// when [`HcPreOperands::pre_gaps`] is empty, so a null operand never reaches
/// the stage as a half-filled window with live pointers next to a zero — which
/// is the exact shape that reads as a valid operand to one leg and a corrupt one
/// to the next. Zero-filling a single word to pass a test is not what this does.
///
/// N06 (PLAN-9 §5): the clear is NOT the refusal — [`refuse_pre_hc`] is. The
/// gap arm used to `return` quietly here, which left the device's `trap;` as the
/// only thing that ever spoke, and a trap blames the kernel and takes the CUDA
/// context with it. The clear stays for a different reason: an armed window must
/// not survive into a chunk that has no operands for it (C4 stale bytes), and a
/// standalone slice launch that never calls this fill still has the stage's own
/// `a64(base)==0` / `l >= HEAD_TAP` guards and the combine stamp at 57+9.
pub(crate) fn fill_pre_hc(blob: &mut [u64; BLOB_U64], op: &HcPreOperands) {
    for sid in HC_PRE_WINDOWS {
        let (_, rest) = blob.split_at_mut(sid * ARG_STRIDE);
        let (win, _) = rest.split_at_mut(ARG_STRIDE);
        win.fill(0);
    }
    let gaps = op.pre_gaps();
    if !gaps.is_empty() {
        refuse_pre_hc(op, &gaps);
    }
    let p = &op.pre;
    let t = &op.tables;
    // P_HC_NORM (54): words 0..4 = the m=1 map at the batch bases.
    set(blob, P_HC_NORM, hc_norm_pre::A_RES, p.res);
    set(blob, P_HC_NORM, hc_norm_pre::A_XN, p.xn);
    set(blob, P_HC_NORM, hc_norm_pre::A_NORM, t.norm);
    set(blob, P_HC_NORM, hc_norm_pre::A_DIM, HIDDEN);
    set(blob, P_HC_NORM, hc_norm_pre::A_EPS, EPS_BITS);
    set(blob, P_HC_NORM, hc_norm_pre::A_ROWS, p.rows);
    set(blob, P_HC_NORM, hc_norm_pre::A_RES_STRIDE, HC_DIM);
    set(blob, P_HC_NORM, hc_norm_pre::A_XN_STRIDE, HC_DIM);
    // P_HC_DOWN (55).
    set(blob, P_HC_DOWN, hc_down_pre::A_DOWN, t.down);
    set(blob, P_HC_DOWN, hc_down_pre::A_DOWN_S, t.down_s);
    set(blob, P_HC_DOWN, hc_down_pre::A_X, p.xn);
    set(blob, P_HC_DOWN, hc_down_pre::A_PART, p.partials_pre);
    set(blob, P_HC_DOWN, hc_down_pre::A_OUT, p.lo);
    set(blob, P_HC_DOWN, hc_down_pre::A_CTR, p.down_ctr);
    set(blob, P_HC_DOWN, hc_down_pre::A_M, HC_LR);
    set(blob, P_HC_DOWN, hc_down_pre::A_K, HC_DIM);
    set(blob, P_HC_DOWN, hc_down_pre::A_KS, HC_DOWN_KS);
    set(blob, P_HC_DOWN, hc_down_pre::A_SCALE, SILU_SCALE_BITS);
    set(blob, P_HC_DOWN, hc_down_pre::A_ROWS, p.rows);
    set(blob, P_HC_DOWN, hc_down_pre::A_X_STRIDE, HC_DIM);
    set(blob, P_HC_DOWN, hc_down_pre::A_OUT_STRIDE, HC_LR);
    set(blob, P_HC_DOWN, hc_down_pre::A_PART_STRIDE, DOWN_PARTIAL_WORDS as u64);
    set(blob, P_HC_DOWN, hc_down_pre::A_PART_CAP, p.partials_pre_words);
    // P_HC_UP (56).
    set(blob, P_HC_UP, hc_up_pre::A_W, t.up);
    set(blob, P_HC_UP, hc_up_pre::A_SC, t.up_s);
    set(blob, P_HC_UP, hc_up_pre::A_XN, p.xn);
    set(blob, P_HC_UP, hc_up_pre::A_LO, p.lo);
    set(blob, P_HC_UP, hc_up_pre::A_CUR, p.cur);
    set(blob, P_HC_UP, hc_up_pre::A_INJW, t.inject);
    set(blob, P_HC_UP, hc_up_pre::A_INJ_OUT, p.inject);
    set(blob, P_HC_UP, hc_up_pre::A_INJ_PART, p.hc_part);
    set(blob, P_HC_UP, hc_up_pre::A_INJ_CTR, p.inj_ctr);
    set(blob, P_HC_UP, hc_up_pre::A_M, HIDDEN);
    set(blob, P_HC_UP, hc_up_pre::A_K, HC_LR);
    set(blob, P_HC_UP, hc_up_pre::A_KN, HC_DIM);
    set(blob, P_HC_UP, hc_up_pre::A_ROWS, p.rows);
    set(blob, P_HC_UP, hc_up_pre::A_XN_STRIDE, HC_DIM);
    set(blob, P_HC_UP, hc_up_pre::A_LO_STRIDE, HC_LR);
    set(blob, P_HC_UP, hc_up_pre::A_CUR_STRIDE, HIDDEN);
    set(blob, P_HC_UP, hc_up_pre::A_INJ_PART_STRIDE, 32);
    set(blob, P_HC_UP, hc_up_pre::A_INJ_OUT_STRIDE, 4);
    set(blob, P_HC_UP, hc_up_pre::A_CUR_E4M3, p.cur_e4m3);
    set(blob, P_HC_UP, hc_up_pre::A_CUR_SC, p.cur_sc);
    // P_COMBINE (57): the plain residual mix, 10 words, `fused_st_combine_mega
    // ::run_pre`'s own PRE_* map. `res` is stamped twice (+0 and +3) because
    // the mix is in place — the same base the m=1 host hands `combine_cta` as
    // both `residual` and `out`. +7 is `p.rows.max(PRE_W)` (`PRE_W` for <=16,
    // `p.rows` for Wide-`W` >16); +8 is `p.rows`, the mask parameter; +9 is the
    // refuse-region stamp word (`done + PART_OFF_REFUSE + 57` when armed).
    set(blob, P_COMBINE, combine_pre::A_RES, p.res);
    set(blob, P_COMBINE, combine_pre::A_ATTN, p.attn);
    set(blob, P_COMBINE, combine_pre::A_INJECT, p.inject);
    set(blob, P_COMBINE, combine_pre::A_OUT, p.res);
    set(blob, P_COMBINE, combine_pre::A_DIM, HIDDEN);
    set(blob, P_COMBINE, combine_pre::A_RES_ROW, HC_DIM);
    set(blob, P_COMBINE, combine_pre::A_INJ_ROW, HC_STREAMS);
    set(blob, P_COMBINE, combine_pre::A_ROWS, p.rows.max(PRE_W));
    set(blob, P_COMBINE, combine_pre::A_NREAL, p.rows);
    set(blob, P_COMBINE, combine_pre::A_REFUSE, p.refuse_word);
}

/// N06 — the named host refusal [`fill_pre_hc`] owes for this band, on the
/// channel the rest of the prefill fills already use: `fill_fused_args_embed_pre`
/// panics on its own `missing_operands()` (`fused_args_embed.rs:257`),
/// `fill_fused_args_ple_pre` on `assert_ne!` of each operand, and
/// `fill_fused_args_router_pre`/`fill_fused_args_quant_shared_pre`
/// `panic!("{e}")` off `validate()` (`fused_args_moe.rs:2839`, `:2870`). HC was
/// the one family fill in the `[37, 64)` band that answered a lost operand with
/// a bare `return`, so `fused_args.rs:3210`'s promise that "embed / GDN / QSA /
/// HC clear their windows when unarmed (the stage's own `refuse_pre` / R7 trap
/// is the loud half)" was the *only* reporting channel HC had — and a device
/// trap names neither the operand nor its producer, and destroys the CUDA
/// context on the way (`fused_st_hc_norm.rs:357`, `fused_st_hc_down.rs:121`,
/// `fused_st_hc_up.rs:355`, `fused_st_combine_mega.rs:548`).
///
/// The launch is refused either way, so this costs nothing the trap did not
/// already cost and buys the operand's name. A panic rather than a `Result`
/// because this module is CUDA-free and dependency-free by contract (module
/// header, `:15`): the seam call site that would carry an `Err` lives in
/// `fused_args.rs`, which this row does not own — see NEEDS-LEAD 1 for the
/// `Result` upgrade once that hunk lands.
///
/// `#[cold]`, `#[inline(never)]`: this is the abort path, and inlining a
/// `format!` into the fill would grow the one path the served chunk takes.
#[cold]
#[inline(never)]
fn refuse_pre_hc(op: &HcPreOperands, gaps: &[&'static str]) -> ! {
    let t = &op.tables;
    // Six zero banks at once is not a per-chunk gap: it is one specific
    // producer, and it is worth naming apart from a null `b.*` tile.
    let banks_lost =
        t.norm == 0 && t.down == 0 && t.down_s == 0 && t.up == 0 && t.up_s == 0 && t.inject == 0;
    let mut msg = format!(
        "P_HC_NORM/P_HC_DOWN/P_HC_UP/P_COMBINE (SID {}..{}, blob words {}..{}) refuse to arm \
         this prefill chunk: {:?} has no value. The four windows were cleared first and stay \
         dark, so a refusal never leaves the band half-live; the launch does not happen. Fix \
         the PRODUCER, never the window: `pre_inputs_hc` in native_engine.rs builds every \
         `pre.*` word from `Batch`/`d_partials`/`d_hc_part`/the two counters, and \
         `fused_args_ffn::install_ffn_operands` publishes the six `u64[97]` banks behind every \
         `tables.*` word.",
        P_HC_NORM,
        P_COMBINE,
        hc_norm_pre::BASE,
        combine_pre::LAST + 1,
        gaps,
    );
    if banks_lost {
        msg.push_str(
            " All SIX banks are zero together, which is the zero-valued `Option` arm: the \
             `None` side of `crate::fused_args_ffn::ffn_operands()` in `pre_inputs_hc` \
             (native_engine.rs:17970) handed back `HcTables::default()`, i.e. the FFN/HC \
             `OnceLock` snapshot at `fused_args_ffn.rs:1131` was never installed by \
             `install_fused_operands` (native_engine.rs:14194) before this chunk was built. \
             That is a boot-order defect, not a chunk defect.",
        );
    }
    panic!("{msg}");
}

// DFlash2-side constants (`dflash2_forward.rs:54-79`, mirrored so the seam is
// checkable without importing that module).
/// `DFLASH2_TARGET_LAYERS`: the base layers that produce a tap, in slot order.
pub(crate) const DFLASH2_TARGET_LAYERS: [u64; 5] = [5, 15, 25, 35, 45];

// ---------------------------------------------------------------------------
// Operands
// ---------------------------------------------------------------------------

/// The HC scratch/output buffers, all layer-invariant. Each doc gives the
/// `NativeModel` field the host reads it from
/// (`model.<field>.device_ptr(&stream).0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HcBuffers {
    /// `d_res_hc`, f32[4*HIDDEN] — slot 64 `A_RES`, and the tap region source.
    pub res_hc: u64,
    /// `d_xn`, f32[4*HIDDEN] — slots 65 `A_XN`, 130 `A_X`, 194 `A_XN`.
    pub xn: u64,
    /// `d_lo`, f32[320] — slots 132 `A_OUT`, 195 `A_LO`.
    pub lo: u64,
    /// `d_cur`, f32[HIDDEN] — slot 196 `A_CUR` (layer arms only).
    pub cur: u64,
    /// `d_gate`, f32[4*HIDDEN] — slot 204 `A_GATE` (head arm only).
    pub gate: u64,
    /// `d_inject`, f32[4] — slot 198 `A_INJ_OUT`.
    pub inject: u64,
    /// `d_hc_part`, f32[320*8] — slot 199 `A_INJ_PART`.
    pub hc_part: u64,
    /// `d_inj_ctr`, u64[16*4] — slot 200 `A_INJ_CTR`.
    pub inj_ctr: u64,
    /// `d_down_ctr`, u64[1280] — slot 133 `A_CTR` (layer arms, 20 arrivals).
    pub down_ctr: u64,
    /// NEW zeroed `u64[1280]` for the head tap — slot 139 `A_CTR_HEAD`, 10
    /// arrivals. Must never be `down_ctr`.
    pub down_ctr_head: u64,
    /// `d_partials`, f32; the down stage binds the first
    /// [`DOWN_PARTIAL_WORDS`] words — slot 131 `A_PART`.
    pub partials: u64,
}

/// Device bases of the six `u64[97]` banks (contents built by [`hc_banks_from_wt`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HcTables {
    /// u64[97] -> slot 66 `A_NORM` (also `S_COMBINE` slot 259).
    pub norm: u64,
    /// u64[97] -> slot 128 `A_DOWN`.
    pub down: u64,
    /// u64[97] -> slot 129 `A_DOWN_S`.
    pub down_s: u64,
    /// u64[97] -> slot 192 `A_W`.
    pub up: u64,
    /// u64[97] -> slot 193 `A_SC`.
    pub up_s: u64,
    /// u64[97] -> slot 197 `A_INJW` (entry 96 unread).
    pub inject: u64,
}

/// The base->drafter tap region: what the seam needs beyond `bufs.res_hc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HcTapRegion {
    /// `dflash2_forward::DFlash2ForwardBuffers::d_taps` base —
    /// `f32[max_chunk][12800]`, row-major, one row per token.
    pub taps: u64,
    /// Rows this launch fills; 1 for decode, `n_accepted`/chunk width otherwise.
    pub n_rows: u64,
    /// Rows the allocation holds (`max_chunk`), so the fill can bound
    /// `n_rows` without seeing the allocation.
    pub capacity_rows: u64,
}

/// Everything [`fill_fused_args_hc`] needs. Plain `u64`s and scalars only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HcFusedOperands {
    pub bufs: HcBuffers,
    pub tables: HcTables,
    pub taps: HcTapRegion,
    /// Layer count the banks were built for; must be [`LAYERS`]. The tap domain
    /// `0..48`/`48..96` and the head entry `96` both fall out of it, so a
    /// mismatch means the banks and the program disagree.
    pub n_layers: u64,
}

impl HcFusedOperands {
    /// Every operand a stage dereferences must be a real address, and the two
    /// head-tap invariants (counter aliasing, `d_gate` vs `d_cur`) must hold.
    /// Returns the empty set when the blob can be filled. Pure, so the A
    /// builders can turn each entry into their own error type.
    pub(crate) fn gaps(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = Vec::new();
        let b = &self.bufs;
        let t = &self.tables;
        let mut need = |name: &'static str, x: u64| {
            if x == 0 {
                v.push(name);
            }
        };
        need("bufs.res_hc (d_res_hc, slot 64)", b.res_hc);
        need("bufs.xn (d_xn, slots 65/130/194)", b.xn);
        need("bufs.lo (d_lo, slots 132/195)", b.lo);
        need("bufs.cur (d_cur, slot 196)", b.cur);
        need("bufs.gate (d_gate, slot 204, head tap)", b.gate);
        need("bufs.inject (d_inject, slot 198)", b.inject);
        need("bufs.hc_part (d_hc_part, slot 199)", b.hc_part);
        need("bufs.inj_ctr (d_inj_ctr, slot 200)", b.inj_ctr);
        need("bufs.down_ctr (d_down_ctr, slot 133)", b.down_ctr);
        need(
            "bufs.down_ctr_head (d_down_ctr_head, slot 139)",
            b.down_ctr_head,
        );
        need("bufs.partials (d_partials, slot 131)", b.partials);
        need("tables.norm (u64[97], slot 66)", t.norm);
        need("tables.down (u64[97], slot 128)", t.down);
        need("tables.down_s (u64[97], slot 129)", t.down_s);
        need("tables.up (u64[97], slot 192)", t.up);
        need("tables.up_s (u64[97], slot 193)", t.up_s);
        need("tables.inject (u64[97], slot 197)", t.inject);

        // head-taps.md §7.2 — a shared split-K counter shifts every later layer
        // fold by half a group and the corruption is silent.
        if b.down_ctr != 0 && b.down_ctr == b.down_ctr_head {
            v.push("bufs.down_ctr_head aliases bufs.down_ctr (A_CTR/A_CTR_HEAD must be distinct allocations, head-taps.md §7.2)");
        }
        // head-taps.md §7.4 — the head up writes d_gate, never d_cur.
        if b.gate != 0 && b.gate == b.cur {
            v.push("bufs.gate aliases bufs.cur (slot 204 must not be d_cur, head-taps.md §7.4)");
        }
        // One block serves both the layer and the head arm; xn/lo are shared by
        // design, but the weight banks must be distinct allocations — two banks
        // at one address means a host that built only half the table.
        for (a, an, c, cn) in [
            (t.norm, "tables.norm", t.down, "tables.down"),
            (t.down, "tables.down", t.down_s, "tables.down_s"),
            (t.up, "tables.up", t.up_s, "tables.up_s"),
            (t.norm, "tables.norm", t.up, "tables.up"),
        ] {
            if a != 0 && a == c {
                v.push(Box::leak(format!("{an} aliases {cn}").into_boxed_str()));
            }
        }
        if self.n_layers != LAYERS {
            v.push("n_layers must be 48: the banks are [0..48) attn, [48..96) ffn, [96] head");
        }
        v
    }
}

// ---------------------------------------------------------------------------
// COMPOSE ARM: each window is wired all-or-nothing
// ---------------------------------------------------------------------------
//
// The composed launch (base 973 + draft 82 boundaries, `fused_args_head.rs`
// `N_BOUND_TOTAL_COMPOSED`) reads these three windows for BOTH legs: the layer
// arms at bank index `l < 48`, the head arm at `l == HEAD_TAP` (slots
// 138/139/204), and the drafter seam ids 82/83 through `A_RES`/the banks. A
// half-wired snapshot is therefore not a local defect: it hands the ports live
// pointers sitting next to null ones, the stage runs, and it writes garbage
// through the live half. `debug_assert!`s do not exist in a release build, so
// the arm is a runtime decision made by the fill itself.
//
// This mirrors the wave-3 GDN guard (`fused_args_gdn.rs::stage_armed`, K03).
// Two deliberate differences from GDN: an unarmed HC window keeps its BAKED
// scalars (they are host constants, correct whatever the snapshot says, and
// `scalar_only_fill_never_depends_on_gpu_state` pins that they survive a null
// fill), and arming is per stage, so a dead `S_HC_UP` never darkens
// `S_HC_NORM`/`S_HC_DOWN`.

/// The most device addresses any single HC stage dereferences (`S_HC_UP`: 10).
pub(crate) const HC_MAX_STAGE_ADDR: usize = 10;

/// `true` when every entry of `items` is a real device address. Runtime, not
/// debug-only — see the section header.
fn hc_all_nonzero(items: &[u64]) -> bool {
    !items.contains(&0)
}

/// The pointer slots of each window, in the order
/// [`HcFusedOperands::stage_addr_set`] answers for. `0` padding past the count
/// is never a live slot word (every real slot of these three stages is >= 64).
const HC_POINTER_SLOTS: [([usize; HC_MAX_STAGE_ADDR], usize); 3] = [
    (
        [hc_norm::A_RES, hc_norm::A_XN, hc_norm::A_NORM, 0, 0, 0, 0, 0, 0, 0],
        3,
    ),
    (
        [
            hc_down::A_DOWN,
            hc_down::A_DOWN_S,
            hc_down::A_X,
            hc_down::A_PART,
            hc_down::A_OUT,
            hc_down::A_CTR,
            hc_down::A_CTR_HEAD,
            0,
            0,
            0,
        ],
        7,
    ),
    (
        [
            hc_up::A_W,
            hc_up::A_SC,
            hc_up::A_XN,
            hc_up::A_LO,
            hc_up::A_CUR,
            hc_up::A_INJW,
            hc_up::A_INJ_OUT,
            hc_up::A_INJ_PART,
            hc_up::A_INJ_CTR,
            hc_up::A_GATE,
        ],
        10,
    ),
];

impl HcFusedOperands {
    /// The device addresses stage `sid` dereferences, as `(words, count)`.
    /// Baked scalars (`A_DIM`/`A_EPS`/`A_M`/`A_K`/`A_KS`/`A_SCALE`/`A_KS_HEAD`/
    /// `A_KN`) are excluded on purpose: they are not addresses and cannot be
    /// missing. Fixed-size return so the fill path allocates nothing, as the
    /// module header promises.
    pub(crate) fn stage_addr_set(&self, sid: usize) -> ([u64; HC_MAX_STAGE_ADDR], usize) {
        let b = &self.bufs;
        let t = &self.tables;
        if sid == S_HC_NORM {
            ([b.res_hc, b.xn, t.norm, 0, 0, 0, 0, 0, 0, 0], 3)
        } else if sid == S_HC_DOWN {
            (
                [
                    t.down,
                    t.down_s,
                    b.xn,
                    b.partials,
                    b.lo,
                    b.down_ctr,
                    b.down_ctr_head,
                    0,
                    0,
                    0,
                ],
                7,
            )
        } else if sid == S_HC_UP {
            (
                [
                    t.up, t.up_s, b.xn, b.lo, b.cur, t.inject, b.inject, b.hc_part, b.inj_ctr,
                    b.gate,
                ],
                10,
            )
        } else {
            ([0; HC_MAX_STAGE_ADDR], 0)
        }
    }

    /// Stage `sid` arms only when EVERY address it dereferences is non-null.
    /// All-or-nothing per stage: `S_HC_UP` cannot survive with a live `d_w`
    /// (192) and a null `d_gate` (204), because the head arm then folds into an
    /// allocation the collapse stage (`S_COLLAPSE`, 34) never fills.
    pub(crate) fn stage_armed(&self, sid: usize) -> bool {
        let (words, n) = self.stage_addr_set(sid);
        n > 0 && hc_all_nonzero(&words[..n])
    }

    /// The three arms in `HC_WINDOWS` order (norm, down, up).
    pub(crate) fn hc_stages_armed(&self) -> [bool; 3] {
        [
            self.stage_armed(S_HC_NORM),
            self.stage_armed(S_HC_DOWN),
            self.stage_armed(S_HC_UP),
        ]
    }

}

// ---------------------------------------------------------------------------
// The fill
// ---------------------------------------------------------------------------

/// Write one word, with a debug-only guard that it lands in `sid`'s window.
///
/// The assert is the load-bearing part of this helper: it is what makes
/// "no cross-SID write" a checked property rather than a comment. It can only
/// fire in a debug build, which is what the slice-9 gate runs.
fn set(blob: &mut [u64; BLOB_U64], sid: usize, slot: usize, v: u64) {
    debug_assert_eq!(
        slot / ARG_STRIDE,
        sid,
        "slot {slot} is not in stage {sid}'s window"
    );
    blob[slot] = v;
}

/// Zero the three HC windows before filling. Idempotency comes from here: a
/// dirty blob and a fresh one must produce identical bytes.
fn clear(blob: &mut [u64; BLOB_U64]) {
    for sid in HC_WINDOWS {
        let (_, rest) = blob.split_at_mut(sid * ARG_STRIDE);
        let (win, _) = rest.split_at_mut(ARG_STRIDE);
        win.fill(0);
    }
}

/// Fill the `S_HC_NORM`/`S_HC_DOWN`/`S_HC_UP` windows (blobs words
/// `64..256`) of the `fused_decode` device arg blob.
///
/// Every value written is either a plain device pointer from `ops` or a scalar
/// baked from this file's consts, so the function is deterministic, has no
/// side effects beyond `blob`, and touches no CUDA, no stream, no engine.
///
/// COMPOSE ARM (see the section above): a stage's pointer words are written
/// only when [`stage_armed`] says its whole operand set is present, so a
/// half-wired snapshot leaves that window dark instead of mixing live and null
/// addresses. The decision is runtime and per stage; an armed fill is
/// byte-identical to the pre-arm image, which is what keeps V7 parity and the
/// `fused_args_ffn` cross-check untouched. The one production caller
/// (`fused_args.rs::fill_base_regions`) additionally `bail!`s on a non-empty
/// [`HcFusedOperands::gaps`] BEFORE it calls this fill, so the guard dominates
/// the first read of the blob; this arm is what protects every other caller.
///
/// Two shapes share these windows. The per-layer arm runs with tap index
/// `l < 48` and reads `A_KS`/`A_CTR`/`A_CUR`; the head arm (`l == HEAD_TAP`)
/// reads `A_KS_HEAD`/`A_CTR_HEAD`/`A_GATE`. Both sets of slots are filled
/// unconditionally once the stage is armed — the arms are distinguished by the
/// tap index the program hands the stage, not by anything in the blob, so
/// leaving a head slot zero would only make a mis-set tap index fail silently.
///
/// Windows `27/28/29` (`S_HEAD_NORM/DOWN/UP`) are deliberately not touched:
/// per `record/fuse/bind/head-taps.md` §3 and §7.8 they stay EMPTY because the
/// head is served by the tap index on these very bodies. See
/// [`IDLE_HEAD_TAP_WINDOWS`].
///
/// [`stage_armed`]: HcFusedOperands::stage_armed
pub(crate) fn fill_fused_args_hc(blob: &mut [u64; BLOB_U64], ops: &HcFusedOperands) {
    clear(blob);

    let armed = ops.hc_stages_armed();
    fill_hc_norm(blob, ops, armed[0]);
    fill_hc_down(blob, ops, armed[1]);
    fill_hc_up(blob, ops, armed[2]);

    // Containment, debug-only like `set`: an unarmed window must hold no live
    // address at all. This is the checked form of "all-or-nothing".
    debug_assert!(
        (0..HC_WINDOWS.len()).all(|i| {
            if armed[i] {
                true
            } else {
                let (slots, n) = HC_POINTER_SLOTS[i];
                slots[..n].iter().all(|&w| blob[w] == 0)
            }
        }),
        "an unarmed HC window left a live pointer behind"
    );
}

/// `S_HC_NORM` (sid 1, window 64..128): RMSNorm of the 4 HC streams.
/// `A_DIM` is the per-stream width, `A_EPS` the norm epsilon; the stage indexes
/// bank `A_NORM` at its own tap.
fn fill_hc_norm(blob: &mut [u64; BLOB_U64], ops: &HcFusedOperands, arm: bool) {
    if arm {
        set(blob, S_HC_NORM, hc_norm::A_RES, ops.bufs.res_hc);
        set(blob, S_HC_NORM, hc_norm::A_XN, ops.bufs.xn);
        set(blob, S_HC_NORM, hc_norm::A_NORM, ops.tables.norm);
    }
    set(blob, S_HC_NORM, hc_norm::A_DIM, HIDDEN);
    set(blob, S_HC_NORM, hc_norm::A_EPS, EPS_BITS);
}

/// `S_HC_DOWN` (sid 2, window 128..192): 320x10240 narrow GEMM + SiLU,
/// k-split across 20 CTAs with a counter arrival.
fn fill_hc_down(blob: &mut [u64; BLOB_U64], ops: &HcFusedOperands, arm: bool) {
    let b = &ops.bufs;
    let t = &ops.tables;

    if arm {
        set(blob, S_HC_DOWN, hc_down::A_DOWN, t.down);
        set(blob, S_HC_DOWN, hc_down::A_DOWN_S, t.down_s);
        set(blob, S_HC_DOWN, hc_down::A_X, b.xn);
        set(blob, S_HC_DOWN, hc_down::A_PART, b.partials);
        set(blob, S_HC_DOWN, hc_down::A_OUT, b.lo);
        set(blob, S_HC_DOWN, hc_down::A_CTR, b.down_ctr);
        set(blob, S_HC_DOWN, hc_down::A_CTR_HEAD, b.down_ctr_head);
    }
    // Wave-8 native MXFP8 HC only: BF16 HC down leg is retired; slot 148 stays 0 unconditionally.
    set(blob, S_HC_DOWN, HC_A_DOWN_BF16, 0);
    set(blob, S_HC_DOWN, hc_down::A_M, HC_LR);
    set(blob, S_HC_DOWN, hc_down::A_K, HC_DIM);
    set(blob, S_HC_DOWN, hc_down::A_KS, HC_DOWN_KS);
    set(blob, S_HC_DOWN, hc_down::A_SCALE, SILU_SCALE_BITS);
    set(blob, S_HC_DOWN, hc_down::A_KS_HEAD, HC_DOWN_KS_HEAD);
}

/// `S_HC_UP` (sid 3, window 192..256): 10240x320 narrow GEMM, the residual
/// re-injection epilogue, and (head arm) the gated write to `d_gate`.
fn fill_hc_up(blob: &mut [u64; BLOB_U64], ops: &HcFusedOperands, arm: bool) {
    let b = &ops.bufs;
    let t = &ops.tables;

    if arm {
        set(blob, S_HC_UP, hc_up::A_W, t.up);
        set(blob, S_HC_UP, hc_up::A_SC, t.up_s);
        set(blob, S_HC_UP, hc_up::A_XN, b.xn);
        set(blob, S_HC_UP, hc_up::A_LO, b.lo);
        set(blob, S_HC_UP, hc_up::A_CUR, b.cur);
        set(blob, S_HC_UP, hc_up::A_INJW, t.inject);
        set(blob, S_HC_UP, hc_up::A_INJ_OUT, b.inject);
        set(blob, S_HC_UP, hc_up::A_INJ_PART, b.hc_part);
        set(blob, S_HC_UP, hc_up::A_INJ_CTR, b.inj_ctr);
        set(blob, S_HC_UP, hc_up::A_GATE, b.gate);
    }
    // Wave-8 native MXFP8 HC only: BF16 HC up leg is retired; slot 212 stays 0 unconditionally.
    set(blob, S_HC_UP, HC_A_UP_BF16, 0);
    set(blob, S_HC_UP, hc_up::A_M, HIDDEN);
    set(blob, S_HC_UP, hc_up::A_K, HC_LR);
    set(blob, S_HC_UP, hc_up::A_KN, HC_DIM);
}

/// Every slot this module owns, as `"<word> <name>"`. For the slice-9 gate to
/// diff against `record/fuse/ARGS-SLOT-MAP.md` without re-reading the kernel.
pub(crate) const HC_SLOTS: &[&str] = &[
    "64 A_RES",
    "65 A_XN",
    "66 A_NORM",
    "67 A_DIM",
    "68 A_EPS",
    "128 A_DOWN",
    "129 A_DOWN_S",
    "130 A_X",
    "131 A_PART",
    "132 A_OUT",
    "133 A_CTR",
    "134 A_M",
    "135 A_K",
    "136 A_KS",
    "137 A_SCALE",
    "138 A_KS_HEAD",
    "139 A_CTR_HEAD",
    "192 A_W",
    "193 A_SC",
    "194 A_XN",
    "195 A_LO",
    "196 A_CUR",
    "197 A_INJW",
    "198 A_INJ_OUT",
    "199 A_INJ_PART",
    "200 A_INJ_CTR",
    "201 A_M",
    "202 A_K",
    "203 A_KN",
    "204 A_GATE",
];

/// How many of the 192 words in the three windows this module actually writes.
pub(crate) const HC_LIVE_SLOTS: usize = hc_norm::LIVE + hc_down::LIVE + hc_up::LIVE;
const _: () = assert!(HC_LIVE_SLOTS == HC_SLOTS.len());

// ---- N08 (2026-11-15): the `dense_a8` ceiling, re-derived. Appended at EOF ---
// so NO cited line above moves — the stage files read `:805`, `:837`, `:839`,
// `:840`, `:852`, `:892`, `:997`, `:999`, `:1014`, `:1031`, `:1429` and `:1431`
// by number, and a row that grew this comment block would stale-ify all twelve.
//
// WHAT WAS WRONG. Three notes priced an HC prefill variant against a `dense_a8`
// of `PREFILL_CHUNK_MAX x 6144` = 786,432 B (this file's `:708-711`,
// `fused_st_hc_down.rs:593`, `fused_st_hc_up.rs:856`, and the same 6144 in
// `fused_st_quant_shared.rs:673-675`). The pool is not that wide: its per-row k
// is `HIDDEN`, not 6144. The allocations are
// `PREFILL_CHUNK_MAX * HIDDEN` and `PREFILL_CHUNK_MAX * (HIDDEN / 32)` bytes
// (`native_engine.rs:4356-4357`), `HIDDEN` = 2560 (`:25`) and
// `PREFILL_CHUNK_MAX` = 128 (`:315`), and the quant leg documents its own k as
// HIDDEN = MOE_HIDDEN = 2560 per row (`native_engine.rs:18021`). So the ceiling
// is 327,680 B of codes plus 10,240 B of scales — 2.4x smaller than claimed.
//
// WHY IT IS NOT A TYPO. The widest HC GEMV row is `HC_DIM` = 10240 f32 =
// 40,960 B, so the real ceiling buys 8 rows while the shipped prefill chunk is
// `PRE_W` = 16. The stale note concluded "a dense_a8-based variant caps at 19
// rows, 16 fits" and read as headroom; the correct reading is that a
// dense_a8-based HC-DOWN or HC-UP-inject operand is already OVER the ceiling at
// today's width and must refuse (F5), not be reached for.
/// `PREFILL_CHUNK_MAX x HIDDEN` bytes of E4M3 codes; the authority is the
/// allocation at `native_engine.rs:4356`. Mirrored dependency-free, like the
/// `HIDDEN`/`HC_DIM` mirrors at `:113-120`.
const DENSE_A8_BYTES: usize = 128 * (HIDDEN as usize);
/// `PREFILL_CHUNK_MAX x (HIDDEN / 32)` UE8M0 scale bytes (`native_engine.rs:4357`).
const DENSE_A8_SC_BYTES: usize = 128 * ((HIDDEN as usize) / 32);
/// Rows of the trunk's widest GEMV (`HC_DIM` f32 = 40,960 B/row) a dense_a8-based
/// A tile can carry.
const DENSE_A8_WIDEST_ROWS: usize = DENSE_A8_BYTES / (HC_DIM as usize * 4);
const _: () = assert!(
    DENSE_A8_BYTES == 327_680 && DENSE_A8_SC_BYTES == 10_240,
    "N08: dense_a8 is PREFILL_CHUNK_MAX x HIDDEN = 128 x 2560 B and its scale twin 128 x 80 B \
     (native_engine.rs:4356-4357); move HIDDEN or the chunk and the HC width notes move with it"
);
const _: () = assert!(
    DENSE_A8_WIDEST_ROWS == 8,
    "N08: the widest-K A tile caps at 8 rows, not the 19 the superseded 786,432 B ceiling implied"
);
const _: () = assert!(
    DENSE_A8_WIDEST_ROWS < PRE_W as usize,
    "N08: 8 < PRE_W = 16, so routing the HC prefill A operand through dense_a8 does not cover the \
     shipped chunk — that is an F5 refusal, not a chunk raise"
);
