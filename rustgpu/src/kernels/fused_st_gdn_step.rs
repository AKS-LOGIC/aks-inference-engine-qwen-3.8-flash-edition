// Stage `gdn_step` (id S_GDN_STEP = 9, prefill id P_GDN_STEP = 47). Contract: ../fused.rs.
//
// Phase 3 `p3_12` + `p3_18` rewrite, layered on Phase 2 Window 92 (`VGDN_*`):
//   * Single-pass register-resident `S` in decode `run` (`ld.global.cs.b64` once
//     + `st.global.b64` once), eliminating the 113.25 MB/pass Pass-2 L2 re-read.
//   * `STEP_COL_TILES = 16` (`8` cols/tile = 32 B sector), `NV_TILES = 48 * 16 = 768`,
//     `BLOCK = 256` (`0` dead warps): Waves 1+2 run 752/768 (97.92%) across all
//     188 SMs at 512 threads/SM (`8.2–16.4 KB/SM` in flight vs `3.34 KB/SM` RTT floor).
//   * Each lane holds `[2 rows x 2 cols]` = 4 `f32` state registers `(s00, s01, s10, s11)`
//     (`<= 48` GPRs total, `0 B` `.local` spills), reducing `8` intra-warp rows via
//     `warp::shuffle_xor_f32` masks `(16, 8, 4)` into `RED_{KV,O}[64]`.
//   * Uniform `cx.sync_n(256)` barriers across `run`, `run_pre`, and `run_commit_accepted`.
//   * Preserves Phase 2 Window `92` (`VGDN_*`), `w_rows` in `{PRE_W (16), VERIFY_ROWS_MAX (8)}`,
//     `cx.ap_row`, `VGDN_SKIP_WRITE`, and 4-reg `run_commit_accepted` (`commit_len = (*meta as usize) + 1`).

use super::fused::{Ctx, FUSED_CTAS};
use super::gdn_prefill::{
    GDN_HEAD_DIM, GDN_NORM_EPS, GDN_NUM_QK_HEADS, GDN_NUM_V_HEADS, GDN_Q_SCALE,
};
use super::*;
use cuda_device::{shared, warp};

pub const GRID: (u32, u32) = (48, 16);
pub const BLOCK: usize = 256;

/// Column tile width (`8` cols = 32 B GDDR7 sector) & tile count (`16` tiles/head).
/// Note: `gdn_prefill.rs` retains `GDN_COL_TILE = 32` / `GDN_COL_TILES = 4` for its
/// standalone `gdn_step_batch_tiled` oracle.
pub const STEP_COL_TILE: usize = 8;
pub const STEP_COL_TILES: usize = GDN_HEAD_DIM / STEP_COL_TILE; // 16
pub const NV_TILES: usize = GDN_NUM_V_HEADS * STEP_COL_TILES; // 768

/// Wave 4 16-column (`32 B`/lane `LDG.256`/`STG.256`, `8` tiles/head, `384` tiles/group)
/// geometry for batched decode, multi-spec, sequential prefill/verify, and post-accept commit.
/// Cuts GDN CTA waves in HALF vs `8`-col while advancing `W_NCTR` by `+2` (`8 * 2 == 16`,
/// strictly preserving `0 mod 16` interop with `8`-col callers).
const BATCH_COL_TILE: u32 = 16;
const BATCH_COL_TILES: u32 = (GDN_HEAD_DIM as u32) / BATCH_COL_TILE; // 8
const BATCH_NV_TILES: u32 = (GDN_NUM_V_HEADS as u32) * BATCH_COL_TILES; // 384

/// Shared arena layout: RED_KV[64] | RED_O[64] | DELTA[8] | SSUM[128] | FLAG[1].
/// In `16`-col tiles: RED_KV/RED_O share `[0..128)` (`8 warps x 16 cols`), DELTA uses
/// `[128..144)` (`16 B`-aligned, strictly before `SH_FLAG = 264`), and `gdn_step_norm_row`
/// uses `SSUM[136..264)` + `DELTA[128]` sequentially after DELTA[128..144) is dead.
pub const SH_F32: usize = 64 + 64 + STEP_COL_TILE + GDN_HEAD_DIM + 1; // 265

const SH_RED_KV: usize = 0;
const SH_RED_O: usize = 64;
const SH_DELTA: usize = 128;
const SH_SSUM: usize = 136;
const SH_FLAG: usize = 264;

const _: () = assert!(
    BATCH_COL_TILE == 16
        && BATCH_COL_TILES == 8
        && BATCH_NV_TILES == 384
        && (STEP_COL_TILES as u32) == BATCH_COL_TILES * 2
        && SH_RED_KV + 8 * (BATCH_COL_TILE as usize) <= SH_DELTA
        && SH_DELTA % 4 == 0
        && SH_DELTA + (BATCH_COL_TILE as usize) <= SH_FLAG
        && SH_SSUM + GDN_HEAD_DIM <= SH_FLAG
        && SH_FLAG < SH_F32,
    "16-col GDN tile SMEM layout or W_NCTR x2 stride invariant drifted"
);

/// Dual 128T (`BarId<0>`/`BarId<1>`) concurrent half-CTA decode layout inside the same
/// `SH_F32 = 265` arena: each half owns 128 words (`RED[0..64)` reused after barrier +
/// `DELTA[64..72)` during recurrence/out, aliased by `SSUM[0..128)` during RMSNorm)
/// plus 1 flag word (`256` / `257`). Eliminates the 16-tile Wave-3 tail on `run`.
const HALF_BLOCK: usize = BLOCK / 2; // 128
const HALF_WARPS: usize = HALF_BLOCK / 32; // 4
const DEC_FLAG_BASE: usize = 256;
const WAVE_TILES: usize = 2 * FUSED_CTAS; // 752
const _: () = assert!(
    HALF_BLOCK == 128
        && HALF_WARPS == 4
        && DEC_FLAG_BASE + 2 <= SH_F32
        && WAVE_TILES < NV_TILES
        && NV_TILES - WAVE_TILES <= FUSED_CTAS,
    "2x128T gdn_step half-CTA layout overflowed SH_F32 or WAVE_TILES"
);

const BASE: usize = super::fused::S_GDN_STEP as usize * super::fused::ARG_STRIDE;
const A_Q: usize = BASE + 0;
const A_K: usize = BASE + 1;
const A_V: usize = BASE + 2;
const A_STATE: usize = BASE + 3;
const A_OO: usize = BASE + 4;
const A_DECAY: usize = BASE + 5;
const A_BETA: usize = BASE + 6;
const A_Z: usize = BASE + 7;
const A_GAMMA: usize = BASE + 8;
const A_OUT: usize = BASE + 9;
const A_NCTR: usize = BASE + 10;

const GQA: usize = GDN_NUM_V_HEADS / GDN_NUM_QK_HEADS; // 3
const QK_STRIDE: usize = GDN_NUM_QK_HEADS * GDN_HEAD_DIM; // 2048
const V_STRIDE: usize = GDN_NUM_V_HEADS * GDN_HEAD_DIM; // 6144
const QKV_STRIDE: usize = 2 * QK_STRIDE + V_STRIDE; // 10240
const F32_BYTES: u64 = 4;
const DECAY_STRIDE: usize = GDN_NUM_V_HEADS; // 48
const HEAD_STRIDE: usize = GDN_HEAD_DIM * GDN_HEAD_DIM; // 16384
const STATE_SLICE: usize = GDN_NUM_V_HEADS * HEAD_STRIDE; // 786432

// ---- P_GDN_STEP window (id 47), 64 words ------------------------------------
const WBASE: usize = super::fused::P_GDN_STEP as usize * super::fused::ARG_STRIDE;
const W_QS: usize = WBASE + 0;
const W_KS: usize = WBASE + 1;
const W_VS: usize = WBASE + 2;
const W_STATE: usize = WBASE + 3;
const W_OUT: usize = WBASE + 4;
const W_DECAY: usize = WBASE + 5;
const W_BETA: usize = WBASE + 6;
const W_Z: usize = WBASE + 7;
const W_GAMMA: usize = WBASE + 8;
const W_NCTR: usize = WBASE + 9;
const W_RING: usize = WBASE + 10;
const W_RING_STRIDE: usize = WBASE + 11;
const W_T0: usize = WBASE + 12;
const W_TREAL: usize = WBASE + 13;
// Wide-W WY Chunked GDN TC slots (`WIDE_W_ABI_CONTRACT.md` §2.2, window 47 offsets 14..=20)
const W_CONV_BF16: usize = WBASE + 14; // 3022: PS_CONV_BF16 (`b.conv_bf16` [W][10240] bf16; 0 = read FP32 W_QS)
const W_WY_SCRATCH: usize = WBASE + 15; // 3023: PS_WY_SCRATCH (`b.gdn_wy` [NT][48][40,960 B])
const W_OUT_E4M3: usize = WBASE + 16; // 3024: PS_OUT_E4M3 (`b.gdn_out_e4m3` [W][6144] u8; 0 = off)
const W_OUT_SC: usize = WBASE + 17; // 3025: PS_OUT_SC (`b.gdn_out_sc` [W][192] u8; 0 = off)
const W_SUB_DONE: usize = WBASE + 18; // 3026: PS_SUB_DONE (`d_pre_sub_done` *mut u64)
const W_SUB_GRP: usize = WBASE + 19; // 3027: PS_SUB_GRP (`d_pre_sub_grp` *mut u64)
const W_WY_FLAGS: usize = WBASE + 20; // 3028: PS_WY_FLAGS (bit 0 = wy_enable, bit 1 = wy_tf32_high_prec)
const W_DONE: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE;

/// P_QKV + 27 (`PQ_FLAGS`): bit 2 = `emit_log_decay_gamma` (1 => `b.decay` holds raw log-decay `gamma_t <= 0`,
/// 0 => `b.decay` holds `exp(gamma_t)`). Checked so both sequential and WY modes stay invariant.
const PQ_FLAGS_SLOT: usize = super::fused::P_QKV as usize * super::fused::ARG_STRIDE + 27;

const PRE_W_LEGACY: u32 = 16;
const PRE_W_MAX: u32 = 2048;
const WY_CHUNK_C: usize = 64;
const WY_OFF_W_U16: usize = 0; // [64, 128] bf16 = 8,192 u16 = 16,384 B
const WY_OFF_U_U16: usize = 8_192; // [64, 128] bf16 = 8,192 u16 = 16,384 B
const WY_OFF_P_U16: usize = 16_384; // [64, 64]  bf16 = 4,096 u16 =  8,192 B
const WY_TILE_U16: usize = 20_480; // 40,960 B per (chunk, head)
const WY_SH_F32: usize = 5_760; // 23,040 B <= 24,576 B (`ARENA_WIRED_MAX = 6,144` words)

// ---- Team 2 Multi-Agent Batched Decode Window 93 (`MULTISESS_BATCH_ABI_CONTRACT.md` §1.1-§1.2) ----
const B_META_BASE: usize = 93 * super::fused::ARG_STRIDE; // 5952
const B_ROW_META_PTR: usize = B_META_BASE + 0; // 5952: *const BatchRowMeta ([16], 64 B/row)
const B_NUM_DECODE_ROWS: usize = B_META_BASE + 2; // 5954: M_dec in 1..=M
const B_MODE_FLAGS: usize = B_META_BASE + 10; // 5962: bit 0 = PACK_MIXED_ACTIVE, bit 3 = BATCH_MODE_MULTI_SPEC
const B_SPEC_CTRL_PTR: usize = B_META_BASE + 14; // 5966: *mut BatchSpecCtrl (256 B)
const BATCH_MODE_MULTI_SPEC: u64 = 1 << 3;
const BATCH_MAX_ROWS: u32 = 16;
const BATCH_META_STRIDE_B: u64 = 64;
const BATCH_META_OFF_GDN_STATE: u64 = 0; // BatchRowMeta.gdn_state_ptr at byte offset 0x00
const CTRL_OFF_NGROUPS: u64 = 0x00;
const CTRL_OFF_ROW_START: u64 = 0x08;
const CTRL_OFF_ROW_LEN: u64 = 0x10;
const CTRL_OFF_ACC_CNT: u64 = 0x58;
const CTRL_MAX_GROUPS: u32 = 8;

/// H3 refuse region constants (anchored at `PART_VISIT_WORDS = 1056` so
/// `PART_OFF_REFUSE == 1184` stays pinned to `crates/engine/src/fused_args.rs`).
const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;

const _: () = assert!(
    W_CONV_BF16 == 3022
        && W_WY_SCRATCH == 3023
        && W_OUT_E4M3 == 3024
        && W_OUT_SC == 3025
        && W_SUB_DONE == 3026
        && W_SUB_GRP == 3027
        && W_WY_FLAGS == 3028
        && WY_TILE_U16 == 20_480
        && WY_SH_F32 <= super::fused::ARENA_WIRED_MAX,
    "P_GDN_STEP WY ABI slots or SMEM ceiling drifted"
);
const _: () = assert!(
    B_META_BASE == 5952
        && B_ROW_META_PTR == 5952
        && B_NUM_DECODE_ROWS == 5954
        && B_MODE_FLAGS == 5962
        && B_SPEC_CTRL_PTR == 5966
        && BATCH_MODE_MULTI_SPEC == 8
        && BATCH_META_STRIDE_B == 64
        && BATCH_META_OFF_GDN_STATE == 0,
    "Window 93 B_* batch decode slots drifted"
);

const _: () = assert!(
    STEP_COL_TILE == 8 && STEP_COL_TILES == 16 && NV_TILES == 768 && STEP_COL_TILE % 2 == 0,
    "GDN step requires 16 x 8-col tiles (even col width for 8 B b64)"
);
const _: () = assert!(
    GRID.0 as usize == GDN_NUM_V_HEADS && GRID.1 as usize == STEP_COL_TILES,
    "GRID must mirror 48 heads x 16 col tiles"
);
const _: () = assert!(
    BLOCK == super::fused::FUSED_THREADS && SH_F32 == 265 && SH_F32 <= super::fused::SH_F32,
    "gdn_step arena must fit inside fused CTA budget at 256 threads"
);
const _: () = assert!(
    GQA == 3
        && QK_STRIDE == 2048
        && V_STRIDE == 6144
        && DECAY_STRIDE == 48
        && QKV_STRIDE == 10_240
        && STATE_SLICE == 786_432
        && HEAD_STRIDE == 16_384,
    "gdn_step geometry drifted"
);
const _: () = assert!(
    PART_OFF_REFUSE == 1184
        && PART_PORT_SLOTS == 96
        && (super::fused::S_GDN_STEP as usize) < 96
        && (super::fused::P_GDN_STEP as usize) < 96,
    "H3 refuse region or port id drifted"
);
const _: () = assert!(W_DONE == 1024, "router window moved off blob word 1024");
const _: () = assert!(A_STATE == 579, "S_GDN_STEP A_STATE moved off blob word 579");

/// Coherent 8-byte (2 x f32) store (`st.global.b64`), used for FP32 WY output / scratch tiles.
#[inline(always)]
unsafe fn st_b64(p: *mut f32, v0: f32, v1: f32) {
    let bits = (v0.to_bits() as u64) | ((v1.to_bits() as u64) << 32);
    cuda_device::ptx_asm!("st.global.b64 [%0], %1;", in("l") p, in("l") bits);
}

#[inline(always)]
unsafe fn refuse_stamp_sid(cx: &Ctx, sid: usize) {
    let done = cx.a64(W_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + sid) = 1;
    }
}

/// Explicit non-contracting `mul.rn.f32` + `mul.rn.f32` + `add.rn.f32` (`#1541` Option A):
/// prevents LLVM/ptxas FMA contraction so Decode, Prefill, Verify, and `run_commit_accepted`
/// match `gdn_conv_step_unified` bit-for-bit (`0`-ULP across all 36 GDN layers).
#[inline(always)]
unsafe fn dot2_nc_f32(a0: f32, b0: f32, a1: f32, b1: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "{ .reg .f32 %%p0, %%p1; mul.rn.f32 %%p0, %1, %2; mul.rn.f32 %%p1, %3, %4; add.rn.f32 %0, %%p0, %%p1; }",
        out("=f") out,
        in("f") a0,
        in("f") b0,
        in("f") a1,
        in("f") b1,
    );
    out
}

/// Explicit non-contracting `mul.rn.f32` (`#1641` `P4_512` `0`-diff parity fix):
/// prevents NVPTX DAGCombiner from contracting `s * k_r` / `s * q_r` across
/// `shfl.sync.bfly.b32(..., 16)` into asymmetric `fma.rn.f32`, preserving `0`-ULP
/// Decode-vs-Verify parity across all 36 GDN layers.
#[inline(always)]
unsafe fn mul_nc_f32(a: f32, b: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "mul.rn.f32 %0, %1, %2;",
        out("=f") out,
        in("f") a,
        in("f") b,
    );
    out
}

/// Pinned operand-order `fma.rn.f32(k, d, mul.rn.f32(s, g))` so `s * g + k * d` never flips
/// FMA contraction order between `gdn_step_tile_delta` and `gdn_conv_step_unified`.
#[inline(always)]
unsafe fn s_update_rn_f32(s: f32, g: f32, k: f32, d: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "{ .reg .f32 %%sg; mul.rn.f32 %%sg, %1, %2; fma.rn.f32 %0, %3, %4, %%sg; }",
        out("=f") out,
        in("f") s,
        in("f") g,
        in("f") k,
        in("f") d,
    );
    out
}

/// Shared 256-thread delta-rule recurrence step on `[2 rows x 2 cols]` in registers
/// `(s00, s01, s10, s11)`. Used identically by `run_pre` and `run_commit_accepted`
/// for 0-ULP parity across decode, prefill, verify trunk, and verify commit.
#[inline(always)]
unsafe fn gdn_step_tile_delta(
    k0: f32,
    k1: f32,
    v_col: f32,
    g: f32,
    b: f32,
    s00: &mut f32,
    s01: &mut f32,
    s10: &mut f32,
    s11: &mut f32,
    tid: u32,
    warp_id: u32,
    lane: u32,
    c_pair: u32,
    cx: &Ctx,
) {
    let mut kv0 = dot2_nc_f32(*s00, k0, *s10, k1);
    let mut kv1 = dot2_nc_f32(*s01, k0, *s11, k1);
    kv0 += warp::shuffle_xor_f32(kv0, 16);
    kv1 += warp::shuffle_xor_f32(kv1, 16);
    kv0 += warp::shuffle_xor_f32(kv0, 8);
    kv1 += warp::shuffle_xor_f32(kv1, 8);
    kv0 += warp::shuffle_xor_f32(kv0, 4);
    kv1 += warp::shuffle_xor_f32(kv1, 4);
    let red_kv = cx.sh_f32(SH_RED_KV);
    if lane < 4 {
        let idx = (warp_id * STEP_COL_TILE as u32 + c_pair * 2) as usize;
        *red_kv.add(idx) = kv0;
        *red_kv.add(idx + 1) = kv1;
    }
    cx.sync_n(BLOCK as u32);
    let delta = cx.sh_f32(SH_DELTA);
    if tid < STEP_COL_TILE as u32 {
        let mut t = 0.0f32;
        let mut w_i = 0u32;
        while w_i < 8 {
            t += *red_kv.add((w_i * STEP_COL_TILE as u32 + tid) as usize);
            w_i += 1;
        }
        *delta.add(tid as usize) = (v_col - g * t) * b;
    }
    cx.sync_n(BLOCK as u32);

    let d0 = *delta.add((c_pair * 2) as usize);
    let d1 = *delta.add((c_pair * 2 + 1) as usize);
    *s00 = s_update_rn_f32(*s00, g, k0, d0);
    *s01 = s_update_rn_f32(*s01, g, k0, d1);
    *s10 = s_update_rn_f32(*s10, g, k1, d0);
    *s11 = s_update_rn_f32(*s11, g, k1, d1);
}

/// Shared 256-thread output projection + warp-shuffle reduction for one token step.
#[inline(always)]
unsafe fn gdn_step_tile_out(
    q0: f32,
    q1: f32,
    s00: f32,
    s01: f32,
    s10: f32,
    s11: f32,
    tid: u32,
    warp_id: u32,
    lane: u32,
    c_pair: u32,
    out_off: usize,
    live: bool,
    cx: &Ctx,
) {
    let mut o0 = dot2_nc_f32(s00, q0, s10, q1);
    let mut o1 = dot2_nc_f32(s01, q0, s11, q1);
    o0 += warp::shuffle_xor_f32(o0, 16);
    o1 += warp::shuffle_xor_f32(o1, 16);
    o0 += warp::shuffle_xor_f32(o0, 8);
    o1 += warp::shuffle_xor_f32(o1, 8);
    o0 += warp::shuffle_xor_f32(o0, 4);
    o1 += warp::shuffle_xor_f32(o1, 4);
    let red_o = cx.sh_f32(SH_RED_O);
    if lane < 4 {
        let idx = (warp_id * STEP_COL_TILE as u32 + c_pair * 2) as usize;
        *red_o.add(idx) = o0;
        *red_o.add(idx + 1) = o1;
    }
    cx.sync_n(BLOCK as u32);
    if tid < STEP_COL_TILE as u32 {
        let mut t = 0.0f32;
        let mut w_i = 0u32;
        while w_i < 8 {
            t += *red_o.add((w_i * STEP_COL_TILE as u32 + tid) as usize);
            w_i += 1;
        }
        let out_ptr = cx.ap::<f32>(W_OUT).add(out_off);
        *out_ptr.add(tid as usize) = if live { t * GDN_Q_SCALE } else { 0.0f32 };
    }
}

/// Shared 128-wide RMSNorm + `sigmoid(z)` gate tail (256-thread uniform 2-barrier cadence).
/// Uses the exact `M=1` `gdn_step_quarter_dec_single_wave` warp-shuffle reduction tree
/// (`(*ssum[l] + *ssum[l+64]) + (*ssum[l+32] + *ssum[l+96])` + `shuffle_down_f32(16,8,4,2,1)`)
/// for `0`-ULP bit-for-bit parity with the `st=64..1` halving tree while cutting `10 -> 2`
/// CTA barriers per row. Stores `rms` in dead `SH_DELTA[0]` (disjoint from `SH_SSUM[0..128)`),
/// keeping multi-row loops (`gdn_pre_step_tile`, `gdn_batched_pack_prefill_tile`) race-free
/// without a trailing barrier (all callers sync after `if *flag != 0` before reusing SMEM).
#[inline(always)]
unsafe fn gdn_step_norm_row(
    oo_row: *const f32,
    z_row: *const f32,
    out_row: *mut f32,
    gamma: *const f32,
    tid: u32,
    live: bool,
    cx: &Ctx,
) {
    if live {
        let ssum = cx.sh_f32(SH_SSUM);
        let rms_slot = cx.sh_f32(SH_DELTA);
        let o = if tid < GDN_HEAD_DIM as u32 {
            let v = *oo_row.add(tid as usize);
            *ssum.add(tid as usize) = v * v;
            v
        } else {
            0.0f32
        };
        cx.sync_n(BLOCK as u32);
        if tid < 32 {
            // Exact bit-for-bit parenthesization of the st=64, 32, 16, 8, 4, 2, 1 halving tree.
            let l = tid as usize;
            let mut v =
                (*ssum.add(l) + *ssum.add(l + 64)) + (*ssum.add(l + 32) + *ssum.add(l + 96));
            v += warp::shuffle_down_f32(v, 16);
            v += warp::shuffle_down_f32(v, 8);
            v += warp::shuffle_down_f32(v, 4);
            v += warp::shuffle_down_f32(v, 2);
            v += warp::shuffle_down_f32(v, 1);
            if tid == 0 {
                *rms_slot = 1.0f32 / (v / (GDN_HEAD_DIM as f32) + GDN_NORM_EPS).sqrt();
            }
        }
        cx.sync_n(BLOCK as u32);
        if tid < GDN_HEAD_DIM as u32 {
            let rms = *rms_slot;
            *out_row.add(tid as usize) =
                o * rms * *gamma.add(tid as usize) * sigmoid(*z_row.add(tid as usize));
        }
    } else if tid < GDN_HEAD_DIM as u32 {
        *out_row.add(tid as usize) = 0.0f32;
    }
}

#[inline(always)]
unsafe fn dec_inputs_bad(cx: &Ctx, g_u: u32) -> bool {
    let q = cx.ap::<f32>(A_Q);
    let k = cx.ap::<f32>(A_K);
    let v = cx.ap::<f32>(A_V);
    let state_raw = cx.a64(A_STATE);
    let oo = cx.ap::<f32>(A_OO);
    let decay = cx.ap::<f32>(A_DECAY);
    let beta = cx.ap::<f32>(A_BETA);
    let z = cx.ap::<f32>(A_Z);
    let gtab = cx.a64(A_GAMMA) as *const u64;
    let out = cx.ap::<f32>(A_OUT);
    let nctr = cx.ap::<u64>(A_NCTR);

    if q.is_null()
        || k.is_null()
        || v.is_null()
        || state_raw == 0
        || oo.is_null()
        || decay.is_null()
        || beta.is_null()
        || z.is_null()
        || gtab.is_null()
        || out.is_null()
        || nctr.is_null()
    {
        return true;
    }
    let gamma = (*gtab.add(g_u as usize)) as *const f32;
    gamma.is_null()
}

/// Concurrent 64-thread quarter-CTA single-wave decode tile (`2` quarters = `128T` on
/// `360` CTAs, `3` quarters = `192T` on `16` distinct-SM CTAs `(bx & 1) == 0 && bx < 32` ->
/// `360*2 + 16*3 = 768` tiles in `1.000` SINGLE WAVE, `nctr[h] == 16` exact).
///
/// Upgraded to 128-bit streaming state ops (`4x ld.global.cs.v4.f32` + `4x st.global.cs.v4.f32`,
/// `4 rows x 4 cols = 16 f32/lane`, halving state/k/q loads & stores), explicit `.shared`
/// `sts_v4_f32_s`/`lds_v4_f32_s` (`0` generic `LD.E` on SMEM), `7 -> 2` CTA barriers
/// (`bar.sync 0, n_active` ONLY), and warp-0-only `LDG.128`/`STG.128` RMSNorm (`0 B` `ssum`/`flag`).
/// SMEM footprint: `3 * 32 = 96` f32 words (`384 B <= SH_F32 * 4 = 1,060 B`).
#[inline(always)]
unsafe fn gdn_step_quarter_dec_single_wave(
    mut args_u: u64,
    l_u: u32,
    mut h: u32,
    mut cg: u32,
    mut q: u32,
    mut ltid: u32,
    mut n_active: u32,
) {
    const Q_BYTES: u32 = 128; // [0..64): red_kv [2 warps][8 f32], [64..128): red_o [2 warps][8 f32]
    const _: () = assert!(
        GDN_HEAD_DIM % 4 == 0
            && STEP_COL_TILE % 4 == 0
            && HEAD_STRIDE % 4 == 0
            && STATE_SLICE % 4 == 0
            && 3 * (Q_BYTES as usize) <= SH_F32 * 4,
        "gdn_step 128-bit v4.f32 alignment or quarter SMEM layout drifted"
    );

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") h,
        inout("+r") cg,
        inout("+r") q,
        inout("+r") ltid,
        inout("+r") n_active,
        clobber("memory"),
    );
    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let qw = ltid >> 5; // 0 or 1 (2 warps per 64T quarter)
    let lane = ltid & 31;
    let c_quad = lane & 1; // 0 -> cols 0..4, 1 -> cols 4..8 (16 B aligned)
    let r_in_warp = lane >> 1; // 0..16 (16 rows per warp)
    let r_base = qw * 64 + r_in_warp;
    let c0 = cg * STEP_COL_TILE as u32 + c_quad * 4;

    let (
        mut s00,
        mut s01,
        mut s02,
        mut s03,
        mut s10,
        mut s11,
        mut s12,
        mut s13,
        mut s20,
        mut s21,
        mut s22,
        mut s23,
        mut s30,
        mut s31,
        mut s32,
        mut s33,
    ) = {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let s = lcx
            .ap_row::<u16>(A_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32) as usize);
        let (a0, a1, a2, a3) =
            ld_cs_v4_bf16_as_f32(s.add(((r_base + 0) * GDN_HEAD_DIM as u32 + c0) as usize));
        let (b0, b1, b2, b3) =
            ld_cs_v4_bf16_as_f32(s.add(((r_base + 16) * GDN_HEAD_DIM as u32 + c0) as usize));
        let (c_0, c_1, c_2, c_3) =
            ld_cs_v4_bf16_as_f32(s.add(((r_base + 32) * GDN_HEAD_DIM as u32 + c0) as usize));
        let (d0, d1, d2, d3) =
            ld_cs_v4_bf16_as_f32(s.add(((r_base + 48) * GDN_HEAD_DIM as u32 + c0) as usize));
        (
            a0, a1, a2, a3, b0, b1, b2, b3, c_0, c_1, c_2, c_3, d0, d1, d2, d3,
        )
    };

    {
        let kh = lcx
            .ap::<f32>(A_K)
            .add(((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
        let k0 = *kh.add((r_base + 0) as usize);
        let k1 = *kh.add((r_base + 16) as usize);
        let k2 = *kh.add((r_base + 32) as usize);
        let k3 = *kh.add((r_base + 48) as usize);
        let g = *lcx.ap::<f32>(A_DECAY).add(h as usize);
        let b = *lcx.ap::<f32>(A_BETA).add(h as usize);

        let mut kv0 = dot2_nc_f32(s00, k0, s10, k1) + dot2_nc_f32(s20, k2, s30, k3);
        let mut kv1 = dot2_nc_f32(s01, k0, s11, k1) + dot2_nc_f32(s21, k2, s31, k3);
        let mut kv2 = dot2_nc_f32(s02, k0, s12, k1) + dot2_nc_f32(s22, k2, s32, k3);
        let mut kv3 = dot2_nc_f32(s03, k0, s13, k1) + dot2_nc_f32(s23, k2, s33, k3);
        kv0 += warp::shuffle_xor_f32(kv0, 16);
        kv1 += warp::shuffle_xor_f32(kv1, 16);
        kv2 += warp::shuffle_xor_f32(kv2, 16);
        kv3 += warp::shuffle_xor_f32(kv3, 16);
        kv0 += warp::shuffle_xor_f32(kv0, 8);
        kv1 += warp::shuffle_xor_f32(kv1, 8);
        kv2 += warp::shuffle_xor_f32(kv2, 8);
        kv3 += warp::shuffle_xor_f32(kv3, 8);
        kv0 += warp::shuffle_xor_f32(kv0, 4);
        kv1 += warp::shuffle_xor_f32(kv1, 4);
        kv2 += warp::shuffle_xor_f32(kv2, 4);
        kv3 += warp::shuffle_xor_f32(kv3, 4);
        kv0 += warp::shuffle_xor_f32(kv0, 2);
        kv1 += warp::shuffle_xor_f32(kv1, 2);
        kv2 += warp::shuffle_xor_f32(kv2, 2);
        kv3 += warp::shuffle_xor_f32(kv3, 2);

        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(0) as *const u8);
        let red_kv_s = sm_s + q * Q_BYTES;
        if lane < 2 {
            super::sts_v4_f32_s(red_kv_s + qw * 32 + c_quad * 16, kv0, kv1, kv2, kv3);
        }
        lcx.sync_n_id::<0>(n_active);

        let (kv0_a, kv1_a, kv2_a, kv3_a) = super::lds_v4_f32_s(red_kv_s + c_quad * 16);
        let (kv0_b, kv1_b, kv2_b, kv3_b) = super::lds_v4_f32_s(red_kv_s + 32 + c_quad * 16);
        let vh = lcx
            .ap::<f32>(A_V)
            .add((h * GDN_HEAD_DIM as u32 + c0) as usize);
        let (v0, v1, v2, v3) = super::ld_v4_f32(vh);
        let d0 = (v0 - g * (kv0_a + kv0_b)) * b;
        let d1 = (v1 - g * (kv1_a + kv1_b)) * b;
        let d2 = (v2 - g * (kv2_a + kv2_b)) * b;
        let d3 = (v3 - g * (kv3_a + kv3_b)) * b;

        s00 = s_update_rn_f32(s00, g, k0, d0);
        s01 = s_update_rn_f32(s01, g, k0, d1);
        s02 = s_update_rn_f32(s02, g, k0, d2);
        s03 = s_update_rn_f32(s03, g, k0, d3);
        s10 = s_update_rn_f32(s10, g, k1, d0);
        s11 = s_update_rn_f32(s11, g, k1, d1);
        s12 = s_update_rn_f32(s12, g, k1, d2);
        s13 = s_update_rn_f32(s13, g, k1, d3);
        s20 = s_update_rn_f32(s20, g, k2, d0);
        s21 = s_update_rn_f32(s21, g, k2, d1);
        s22 = s_update_rn_f32(s22, g, k2, d2);
        s23 = s_update_rn_f32(s23, g, k2, d3);
        s30 = s_update_rn_f32(s30, g, k3, d0);
        s31 = s_update_rn_f32(s31, g, k3, d1);
        s32 = s_update_rn_f32(s32, g, k3, d2);
        s33 = s_update_rn_f32(s33, g, k3, d3);
    }

    // Fence 1: delta-rule update -> 128-bit streaming state writeback & output projection.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") h,
        inout("+r") cg,
        inout("+r") q,
        inout("+r") ltid,
        inout("+r") n_active,
        inout("+f") s00,
        inout("+f") s01,
        inout("+f") s02,
        inout("+f") s03,
        inout("+f") s10,
        inout("+f") s11,
        inout("+f") s12,
        inout("+f") s13,
        inout("+f") s20,
        inout("+f") s21,
        inout("+f") s22,
        inout("+f") s23,
        inout("+f") s30,
        inout("+f") s31,
        inout("+f") s32,
        inout("+f") s33,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let qw = ltid >> 5;
        let lane = ltid & 31;
        let c_quad = lane & 1;
        let r_in_warp = lane >> 1;
        let r_base = qw * 64 + r_in_warp;
        let c0 = cg * STEP_COL_TILE as u32 + c_quad * 4;

        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let s = lcx
            .ap_row::<u16>(A_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32) as usize);
        st_cs_v4_f32_as_bf16(
            s.add(((r_base + 0) * GDN_HEAD_DIM as u32 + c0) as usize),
            s00,
            s01,
            s02,
            s03,
        );
        st_cs_v4_f32_as_bf16(
            s.add(((r_base + 16) * GDN_HEAD_DIM as u32 + c0) as usize),
            s10,
            s11,
            s12,
            s13,
        );
        st_cs_v4_f32_as_bf16(
            s.add(((r_base + 32) * GDN_HEAD_DIM as u32 + c0) as usize),
            s20,
            s21,
            s22,
            s23,
        );
        st_cs_v4_f32_as_bf16(
            s.add(((r_base + 48) * GDN_HEAD_DIM as u32 + c0) as usize),
            s30,
            s31,
            s32,
            s33,
        );

        let qh = lcx
            .ap::<f32>(A_Q)
            .add(((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
        let q0 = *qh.add((r_base + 0) as usize);
        let q1 = *qh.add((r_base + 16) as usize);
        let q2 = *qh.add((r_base + 32) as usize);
        let q3 = *qh.add((r_base + 48) as usize);

        let mut o0 = dot2_nc_f32(s00, q0, s10, q1) + dot2_nc_f32(s20, q2, s30, q3);
        let mut o1 = dot2_nc_f32(s01, q0, s11, q1) + dot2_nc_f32(s21, q2, s31, q3);
        let mut o2 = dot2_nc_f32(s02, q0, s12, q1) + dot2_nc_f32(s22, q2, s32, q3);
        let mut o3 = dot2_nc_f32(s03, q0, s13, q1) + dot2_nc_f32(s23, q2, s33, q3);
        o0 += warp::shuffle_xor_f32(o0, 16);
        o1 += warp::shuffle_xor_f32(o1, 16);
        o2 += warp::shuffle_xor_f32(o2, 16);
        o3 += warp::shuffle_xor_f32(o3, 16);
        o0 += warp::shuffle_xor_f32(o0, 8);
        o1 += warp::shuffle_xor_f32(o1, 8);
        o2 += warp::shuffle_xor_f32(o2, 8);
        o3 += warp::shuffle_xor_f32(o3, 8);
        o0 += warp::shuffle_xor_f32(o0, 4);
        o1 += warp::shuffle_xor_f32(o1, 4);
        o2 += warp::shuffle_xor_f32(o2, 4);
        o3 += warp::shuffle_xor_f32(o3, 4);
        o0 += warp::shuffle_xor_f32(o0, 2);
        o1 += warp::shuffle_xor_f32(o1, 2);
        o2 += warp::shuffle_xor_f32(o2, 2);
        o3 += warp::shuffle_xor_f32(o3, 2);

        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(0) as *const u8);
        let red_o_s = sm_s + q * Q_BYTES + 64;
        if lane < 2 {
            super::sts_v4_f32_s(red_o_s + qw * 32 + c_quad * 16, o0, o1, o2, o3);
        }
        lcx.sync_n_id::<0>(n_active);
    }

    // Fence 2: output projection -> warp-0 `STG.128` `oo`, `nctr` atomic & `0`-barrier RMSNorm.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") h,
        inout("+r") cg,
        inout("+r") q,
        inout("+r") ltid,
        clobber("memory"),
    );

    if ltid < 32 {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let oo = lcx.ap::<f32>(A_OO);
        let h_off = (h * GDN_HEAD_DIM as u32) as usize;
        let mut do_norm_u = 0u32;
        if ltid == 0 {
            let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(0) as *const u8);
            let red_o_s = sm_s + q * Q_BYTES + 64;
            let (a0, a1, a2, a3) = super::lds_v4_f32_s(red_o_s);
            let (b0, b1, b2, b3) = super::lds_v4_f32_s(red_o_s + 32);
            let (c_0, c_1, c_2, c_3) = super::lds_v4_f32_s(red_o_s + 16);
            let (d0, d1, d2, d3) = super::lds_v4_f32_s(red_o_s + 48);
            let oo_tile = oo.add(h_off + (cg * STEP_COL_TILE as u32) as usize);
            super::st_v4_f32(
                oo_tile,
                (a0 + b0) * GDN_Q_SCALE,
                (a1 + b1) * GDN_Q_SCALE,
                (a2 + b2) * GDN_Q_SCALE,
                (a3 + b3) * GDN_Q_SCALE,
            );
            super::st_v4_f32(
                oo_tile.add(4),
                (c_0 + d0) * GDN_Q_SCALE,
                (c_1 + d1) * GDN_Q_SCALE,
                (c_2 + d2) * GDN_Q_SCALE,
                (c_3 + d3) * GDN_Q_SCALE,
            );
            let nctr = lcx.ap::<u64>(A_NCTR);
            let old = lcx.blob_add_acq_rel(nctr.add(h as usize), 1);
            if old % (STEP_COL_TILES as u64) == (STEP_COL_TILES - 1) as u64 {
                do_norm_u = 1;
            }
        }
        let do_norm = warp::shuffle(do_norm_u, 0) != 0;
        if do_norm {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let idx4 = (ltid as usize) * 4;
            let (o0, o1, o2, o3) = super::ld_v4_f32(oo.add(h_off + idx4));
            let mut sq = dot2_nc_f32(o0, o0, o1, o1) + dot2_nc_f32(o2, o2, o3, o3);
            sq += warp::shuffle_xor_f32(sq, 16);
            sq += warp::shuffle_xor_f32(sq, 8);
            sq += warp::shuffle_xor_f32(sq, 4);
            sq += warp::shuffle_xor_f32(sq, 2);
            sq += warp::shuffle_xor_f32(sq, 1);
            let rms = 1.0f32 / (sq / (GDN_HEAD_DIM as f32) + GDN_NORM_EPS).sqrt();
            let mut l_loc = l_u;
            cuda_device::ptx_asm!("", inout("+r") l_loc);
            let g_u = l_loc - (l_loc >> 2);
            let gtab = lcx.a64(A_GAMMA) as *const u64;
            let gamma = (*gtab.add(g_u as usize)) as *const f32;
            let z = lcx.ap::<f32>(A_Z);
            let out = lcx.ap::<f32>(A_OUT);
            let (g0, g1, g2, g3) = super::ld_v4_f32(gamma.add(idx4));
            let (z0, z1, z2, z3) = super::ld_v4_f32(z.add(h_off + idx4));
            super::st_v4_f32(
                out.add(h_off + idx4),
                o0 * rms * g0 * sigmoid(z0),
                o1 * rms * g1 * sigmoid(z1),
                o2 * rms * g2 * sigmoid(z2),
                o3 * rms * g3 * sigmoid(z3),
            );
        }
    }
}

// ---- Stage-4 F2: Unified 1-Wave 48-Head Fused `gdn_conv + hist + L2 + gdn_step` (`run_fused_conv_step`) ----
//
// Fuses `fused_st_gdn_conv::run` (`conv1d + SiLU + 3-tap hist update + Q/K L2 norm`)
// inline into `fused_st_gdn_step` prologue (`-36` grid barriers across 36 GDN layers)
// and distributes ALL `48` V-heads (`6,144` independent `(h, c)` state columns) uniformly
// across all `376` CTAs in `1.000` SINGLE WAVE (`0` Part B, `0` idle CTAs, `0` scalar 4B loads):
//   * `40` heads (`h in 0..40`) x `8` CTAs (`16` cols = `64 B`/row) = `320` CTAs
//   * `8` heads (`h in 40..48`) x `7` CTAs (`2` x `24` cols = `96 B`/row + `5` x `16` cols = `64 B`/row) = `56` CTAs
//   * Total = `376` CTAs: `360` CTAs own `16` contiguous cols (`32 B`-aligned `LDG.256`/`STG.256`),
//     `16` distinct-SM CTAs (`(bx & 1) == 0 && bx < 32`) own `24` contiguous cols (`32 B`-aligned
//     `LDG.256`/`STG.256` on `[c0..c0+16)` + `16 B`-aligned `LDG.128`/`STG.128` on `[c0+16..c0+24)`),
//     achieving exact `1.000x` 32 B GDDR7 sector efficiency on every load/store of all 48 heads.
//   * Eliminates `fcs_inline_conv_l2_qk` 24x streaming re-reads under Mode-1 `missProp = STREAMING`:
//     uses `createpolicy.fractional.L2::evict_normal.b64` + `L1::evict_last.L2::cache_hint` on
//     shared Q/K `conv1d.weight` (`32 KB/layer`), Q/K `hist` (`48 KB/layer`), and `gamma` (`512 B/layer`).
//   * Exact `0`-ULP `fused_verify` (`run_pre` + `run_commit_accepted`) parity: both `kv` and `o`
//     reductions use the exact 16-row intra-warp halving tree (`shuffle_xor` `16, 8, 4, 2`)
//     followed by left-associative `w_i = 0..8` warp sum (`gdn_step_tile_delta` / `gdn_step_tile_out`),
//     and per-head RMSNorm uses the exact `st = 64, 32, 16, 8, 4, 2, 1` halving tree.
//   * Uniform `nctr[h]` protocol across all `48` heads: each CTA adds `c_cnt >> 3` (`2` or `3`)
//     to `lo_u32(nctr[h])` (`8*2 = 16` or `5*2 + 2*3 = 16`, strictly `0 mod 16` at exit), and the
//     unique 3rd V-head finalizer of `h_qk` commits rolled Q/K `hist[h_qk]` WAR-race-free.

const A_CONV_HIST: usize = super::fused::S_GDN_CONV as usize * super::fused::ARG_STRIDE + 0;
const CONV_HIST_STRIDE: usize = 3 * QKV_STRIDE; // 30,720 f32

const FCS_SH_L2_RED: usize = 0; // [0..256): L2-norm scratch (256), reused sequentially as RED_KV[192] then RED_O[192]
const FCS_SH_Q: usize = 256; // [256..384): L2-normalized Q[h_qk, 0..128]
const FCS_SH_K: usize = 384; // [384..512): L2-normalized K[h_qk, 0..128]
const FCS_SH_QK_V1: usize = 512; // [512..768): pre-writeback hist tap 1 for Q[h_qk] (128) + K[h_qk] (128)
const FCS_SH_QK_V2: usize = 768; // [768..1024): pre-writeback hist tap 2 for Q[h_qk] (128) + K[h_qk] (128)
const FCS_SH_V: usize = 1024; // [1024..1048): conv+SiLU V[h, c0..c0+c_cnt] (c_cnt in {16, 24})
const FCS_SH_DELTA: usize = 1048; // [1048..1072): delta[0..c_cnt] (16 B aligned: 1048 % 4 == 0)
const FCS_SH_CTRL: usize = 1072; // [1072..1076): [do_norm, do_qk_hist, scale_q, scale_k]
const FCS_SH_WORDS: usize = 1076;

const _: () = assert!(
    A_CONV_HIST == 384
        && CONV_HIST_STRIDE == 30_720
        && FUSED_CTAS == 376
        && FCS_SH_DELTA % 4 == 0
        && FCS_SH_WORDS <= super::fused::ARENA_WIRED_MAX,
    "run_fused_conv_step SMEM, FUSED_CTAS, or S_GDN_CONV A_HIST slot drifted"
);

/// 128-bit (`16 B/lane`, 8 x `bf16` -> 8 x `f32`) L1-bypass coherent global state load
/// (`ld.global.L1::no_allocate.v4.u32`). Caller guarantees `p` is 16-byte aligned.
#[inline(always)]
unsafe fn ld_na_v8_bf16_as_f32(p: *const u16) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let (w0, w1, w2, w3): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];",
        out("=r") w0,
        out("=r") w1,
        out("=r") w2,
        out("=r") w3,
        in("l") p,
    );
    let (f0, f1) = bf16x2_to_f32x2(w0);
    let (f2, f3) = bf16x2_to_f32x2(w1);
    let (f4, f5) = bf16x2_to_f32x2(w2);
    let (f6, f7) = bf16x2_to_f32x2(w3);
    (f0, f1, f2, f3, f4, f5, f6, f7)
}

/// 128-bit (`16 B/lane`, 8 x `f32` -> 8 x `bf16`) L1-bypass coherent global state store
/// (`st.global.L1::no_allocate.v4.u32`). Caller guarantees `p` is 16-byte aligned.
#[inline(always)]
unsafe fn st_na_v8_f32_as_bf16(
    p: *mut u16,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
) {
    let w0 = cvt_rn_bf16x2(s0, s1);
    let w1 = cvt_rn_bf16x2(s2, s3);
    let w2 = cvt_rn_bf16x2(s4, s5);
    let w3 = cvt_rn_bf16x2(s6, s7);
    cuda_device::ptx_asm!(
        "st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};",
        in("l") p,
        in("r") w0,
        in("r") w1,
        in("r") w2,
        in("r") w3,
    );
}

/// Same as `st_na_v8_f32_as_bf16`, also returning the BF16-rounded FP32 values unpacked from
/// `w0..w3` (`0` extra memory/cvt ops; guarantees exact `0`-ULP parity between deferred verify
/// Step 2.5 and flushed/plain decode).
#[inline(always)]
unsafe fn st_na_v8_f32_as_bf16_round(
    p: *mut u16,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let w0 = cvt_rn_bf16x2(s0, s1);
    let w1 = cvt_rn_bf16x2(s2, s3);
    let w2 = cvt_rn_bf16x2(s4, s5);
    let w3 = cvt_rn_bf16x2(s6, s7);
    cuda_device::ptx_asm!(
        "st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};",
        in("l") p,
        in("r") w0,
        in("r") w1,
        in("r") w2,
        in("r") w3,
    );
    let (r0, r1) = bf16x2_to_f32x2(w0);
    let (r2, r3) = bf16x2_to_f32x2(w1);
    let (r4, r5) = bf16x2_to_f32x2(w2);
    let (r6, r7) = bf16x2_to_f32x2(w3);
    (r0, r1, r2, r3, r4, r5, r6, r7)
}

/// Streaming 8-byte (`4 x bf16` -> `4 x f32`) state load (`ld.global.cs.v2.u32`).
#[inline(always)]
unsafe fn ld_cs_v4_bf16_as_f32(p: *const u16) -> (f32, f32, f32, f32) {
    let (w0, w1): (u32, u32);
    cuda_device::ptx_asm!(
        "ld.global.cs.v2.u32 {%0,%1}, [%2];",
        out("=r") w0,
        out("=r") w1,
        in("l") p,
    );
    let (f0, f1) = bf16x2_to_f32x2(w0);
    let (f2, f3) = bf16x2_to_f32x2(w1);
    (f0, f1, f2, f3)
}

/// Streaming 8-byte (`4 x f32` -> `4 x bf16`) state store (`st.global.cs.v2.u32`).
#[inline(always)]
unsafe fn st_cs_v4_f32_as_bf16(p: *mut u16, a: f32, b: f32, c: f32, d: f32) {
    let w0 = cvt_rn_bf16x2(a, b);
    let w1 = cvt_rn_bf16x2(c, d);
    cuda_device::ptx_asm!(
        "st.global.cs.v2.u32 [%0], {%1,%2};",
        in("l") p,
        in("r") w0,
        in("r") w1,
    );
}

/// Same as `st_cs_v4_f32_as_bf16`, also returning the BF16-rounded FP32 values unpacked from
/// `w0..w1` (`0` extra memory/cvt ops; exact `0`-ULP parity for deferred verify extra cols).
#[inline(always)]
unsafe fn st_cs_v4_f32_as_bf16_round(
    p: *mut u16,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
) -> (f32, f32, f32, f32) {
    let w0 = cvt_rn_bf16x2(a, b);
    let w1 = cvt_rn_bf16x2(c, d);
    cuda_device::ptx_asm!(
        "st.global.cs.v2.u32 [%0], {%1,%2};",
        in("l") p,
        in("r") w0,
        in("r") w1,
    );
    let (r0, r1) = bf16x2_to_f32x2(w0);
    let (r2, r3) = bf16x2_to_f32x2(w1);
    (r0, r1, r2, r3)
}

/// Streaming 4-byte (`2 x bf16` -> `2 x f32`) state load (`ld.global.cs.u32`).
#[inline(always)]
unsafe fn ld_cs_v2_bf16_as_f32(p: *const u16) -> (f32, f32) {
    let w0: u32;
    cuda_device::ptx_asm!(
        "ld.global.cs.u32 %0, [%1];",
        out("=r") w0,
        in("l") p,
    );
    bf16x2_to_f32x2(w0)
}

/// Streaming 4-byte (`2 x f32` -> `2 x bf16`) state store (`st.global.cs.u32`).
#[inline(always)]
unsafe fn st_cs_v2_f32_as_bf16(p: *mut u16, a: f32, b: f32) {
    let w0 = cvt_rn_bf16x2(a, b);
    cuda_device::ptx_asm!(
        "st.global.cs.u32 [%0], %1;",
        in("l") p,
        in("r") w0,
    );
}

/// Coherent 4-byte (`2 x bf16` -> `2 x f32`) state store (`st.global.u32`).
#[inline(always)]
unsafe fn st_b32_f32_as_bf16(p: *mut u16, a: f32, b: f32) {
    *(p as *mut u32) = cvt_rn_bf16x2(a, b);
}

/// L2 `evict_normal` cache policy (`PTX ISA 7.4+`, SM_80+), overriding Mode-1 `missProp=STREAMING`
/// for small multi-CTA-reused Q/K `conv1d.weight`, Q/K `hist`, and `gamma` buffers.
#[inline(always)]
unsafe fn fcs_l2_policy_evict_normal() -> u64 {
    let policy: u64;
    cuda_device::ptx_asm!(
        "createpolicy.fractional.L2::evict_normal.b64 %0, %1;",
        out("=l") policy,
        in("f") 1.0f32,
    );
    policy
}

#[inline(always)]
unsafe fn fcs_ld_nc_l1el_l2hint_u64(p: *const u8, policy: u64) -> u64 {
    let w8: u64;
    cuda_device::ptx_asm!(
        "ld.global.nc.L1::evict_last.L2::cache_hint.b64 %0, [%1], %2;",
        out("=l") w8,
        in("l") p,
        in("l") policy,
    );
    w8
}

#[inline(always)]
unsafe fn fcs_ld_l1el_l2hint_f32(p: *const f32, policy: u64) -> f32 {
    let bits: u32;
    cuda_device::ptx_asm!(
        "ld.global.L1::evict_last.L2::cache_hint.b32 %0, [%1], %2;",
        out("=r") bits,
        in("l") p,
        in("l") policy,
    );
    f32::from_bits(bits)
}

#[inline(always)]
unsafe fn fcs_ld_nc_l1el_l2hint_f32(p: *const f32, policy: u64) -> f32 {
    let bits: u32;
    cuda_device::ptx_asm!(
        "ld.global.nc.L1::evict_last.L2::cache_hint.b32 %0, [%1], %2;",
        out("=r") bits,
        in("l") p,
        in("l") policy,
    );
    f32::from_bits(bits)
}

#[inline(always)]
unsafe fn atom_add_release_u32(p: *mut u32, val: u32) -> u32 {
    let old: u32;
    cuda_device::ptx_asm!(
        "atom.release.gpu.global.add.u32 %0, [%1], %2;",
        out("=r") old,
        in("l") p,
        in("r") val,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn st_zero_u32(p: *mut u32) {
    cuda_device::ptx_asm!("st.global.b32 [%0], 0;", in("l") p, clobber("memory"));
}

#[inline(always)]
unsafe fn s7_ld_relaxed_gpu_u32(ptr: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") ptr,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn s7_red_release_gpu_add_u32(ptr: *mut u32, val: u32) {
    cuda_device::ptx_asm!(
        "red.release.gpu.global.add.u32 [%0], %1;",
        in("l") ptr,
        in("r") val,
        clobber("memory"),
    );
}

/// Bijective 1-wave 48-head partition across all `376` CTAs (`0` idle CTAs, `0` Part B):
/// - `(bx & 1) == 0 && bx < 32` (`16` distinct-SM CTAs): `h in 40..48`, `c0 in {0, 24}`, `c_cnt = 24`.
/// - Remaining `360` CTAs: `h in 0..40` x `8` (`c0 = 0..112` step 16) and `h in 40..48` x `5`
///   (`c0 = 48..112` step 16), all `c_cnt = 16`.
#[inline(always)]
fn fcs_map_cta(bx_u: u32) -> (u32, u32, u32) {
    if (bx_u & 1) == 0 && bx_u < 32 {
        let idx = bx_u >> 1;
        (40 + (idx >> 1), (idx & 1) * 24, 24)
    } else {
        let s_idx = if bx_u < 32 { bx_u >> 1 } else { bx_u - 16 };
        if s_idx < 320 {
            (s_idx >> 3, (s_idx & 7) << 4, 16)
        } else {
            let rem = s_idx - 320;
            let h_off = rem / 5;
            let blk = rem - h_off * 5;
            (40 + h_off, 48 + (blk << 4), 16)
        }
    }
}

/// Stage-7 `S7-F3` group-local bijection of `3` V-heads (`3*h_qk..+3`) across `grp_ctas in {23, 24}`:
/// - `grp_ctas == 24`: `3 x 8` CTAs x `16` cols (`0` extra8).
/// - `grp_ctas == 23`: `2 x 8` CTAs x `16` cols + even-spaced `2 x 24` cols (`lcta == 16 -> c0 = 0`,
///   `lcta == 18 -> c0 = 24`) + `5 x 16` cols (`lcta == 17 -> c0 = 48`, `lcta in 19..23 -> c0 = 64..112`).
///   Stage-7C remap places all `16` 24-col CTAs on `16` distinct SMs (`48 -> 40` max cols/SM).
#[inline(always)]
fn fcs_map_cta_s7_f3(h_qk: u32, lcta: u32, grp_ctas: u32) -> (u32, u32, u32) {
    if grp_ctas == 24 || lcta < 16 {
        (h_qk * (GQA as u32) + (lcta >> 3), (lcta & 7) << 4, 16)
    } else if lcta == 16 {
        (h_qk * (GQA as u32) + 2, 0, 24)
    } else if lcta == 17 {
        (h_qk * (GQA as u32) + 2, 48, 16)
    } else if lcta == 18 {
        (h_qk * (GQA as u32) + 2, 24, 24)
    } else {
        (h_qk * (GQA as u32) + 2, 64 + ((lcta - 19) << 4), 16)
    }
}

/// Inline Q+K causal `conv1d + SiLU + L2 norm` for QK-head `h_qk in 0..16` across all 256 threads
/// (`tid < 128` computes Q-head `h_qk`, `tid >= 128` computes K-head `h_qk`), saving `(v1, v2)`
/// in `FCS_SH_QK_V1` / `FCS_SH_QK_V2` prior to any `hist[h_qk]` writeback.
/// Pins shared Q/K `conv1d.weight` (`2 KB/head`) and `hist` (`3 KB/head`) with `L1::evict_last` +
/// `L2::evict_normal` so all `21..24` CTAs sharing `h_qk` hit L1/L2 under Mode-1 `missProp=STREAMING`.
/// When `publish_tmp_qk` is true (the unique `c0 == 0 && (h % 3) == 0` leader CTA for `h_qk`),
/// also writes `y_l2` to `d_gdn_tmp[ch_qk]` so `d_gdn_tmp[0..4096]` stays 100% populated.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fcs_inline_conv_l2_qk(
    lcx: &Ctx,
    dt_u: u64,
    wt_u: u64,
    args_u: u64,
    l_u: u32,
    g_u: u32,
    h_qk: u32,
    h: u32,
    c0: u32,
    c_cnt: u32,
    tid_u: u32,
    publish_tmp_qk: bool,
) {
    let is_k = tid_u >= GDN_HEAD_DIM as u32;
    let ltid = if is_k {
        tid_u - GDN_HEAD_DIM as u32
    } else {
        tid_u
    };
    let ch_qk =
        (if is_k { QK_STRIDE as u32 } else { 0u32 } + h_qk * GDN_HEAD_DIM as u32 + ltid) as usize;

    let l2_pol = fcs_l2_policy_evict_normal();
    let w_conv = super::arg_u64(
        wt_u,
        l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    ) as *const u8;
    let w4 = fcs_ld_nc_l1el_l2hint_u64(w_conv.add(ch_qk * 8), l2_pol);
    let hist_layer =
        (super::arg_u64(args_u, A_CONV_HIST) as *const f32).add(g_u as usize * CONV_HIST_STRIDE);
    let h0 = hist_layer.add(ch_qk);
    let v0 = fcs_ld_l1el_l2hint_f32(h0, l2_pol);
    let v1 = fcs_ld_l1el_l2hint_f32(h0.add(QKV_STRIDE), l2_pol);
    let v2 = fcs_ld_l1el_l2hint_f32(h0.add(2 * QKV_STRIDE), l2_pol);
    let cur = super::arg_u64(dt_u, super::MG_D_QKV) as *const f32;
    let x = *cur.add(ch_qk);

    *lcx.sh_f32(FCS_SH_QK_V1).add(tid_u as usize) = v1;
    *lcx.sh_f32(FCS_SH_QK_V2).add(tid_u as usize) = v2;

    let mut acc = 0.0f32;
    acc += super::fused_st_gdn_conv::bf16_tap(w4, 0) * v0;
    acc += super::fused_st_gdn_conv::bf16_tap(w4, 1) * v1;
    acc += super::fused_st_gdn_conv::bf16_tap(w4, 2) * v2;
    acc += super::fused_st_gdn_conv::bf16_tap(w4, 3) * x;
    let mut y_out = acc * sigmoid(acc);

    // Exact 0-ULP `st = 64, 32, 16, 8, 4, 2, 1` halving tree for Q (`[0..128)`) and K
    // (`[128..256)`) using uniform full-CTA `bar.sync 0, 256` ONLY (2 barriers instead of 8;
    // zero partial `bar.sync 0, 128` hazards before full-CTA barriers).
    // Stage-7E: overlap disjoint `c_cnt` (`16` or `24`) V-channel conv+SiLU+hist on idle Warp 1
    // (`tid_u in 32..32+c_cnt`) concurrently with Warp 0 (Q) & Warp 4 (K) L2 reductions!
    *lcx.sh_f32(FCS_SH_L2_RED).add(tid_u as usize) = y_out * y_out;
    lcx.sync_n(BLOCK as u32);
    if ltid < 32 {
        let ss = lcx.sh_f32(if is_k {
            FCS_SH_L2_RED + GDN_HEAD_DIM
        } else {
            FCS_SH_L2_RED
        });
        let l = ltid as usize;
        let mut v = (*ss.add(l) + *ss.add(l + 64)) + (*ss.add(l + 32) + *ss.add(l + 96));
        v += warp::shuffle_down_f32(v, 16);
        v += warp::shuffle_down_f32(v, 8);
        v += warp::shuffle_down_f32(v, 4);
        v += warp::shuffle_down_f32(v, 2);
        v += warp::shuffle_down_f32(v, 1);
        if ltid == 0 {
            *lcx.sh_f32(FCS_SH_CTRL).add(if is_k { 3 } else { 2 }) = 1.0f32 / (v + 1e-6f32).sqrt();
        }
    } else if tid_u >= 32 && tid_u < 32 + c_cnt {
        let col = tid_u - 32;
        let ch_v = (2 * QK_STRIDE as u32 + h * GDN_HEAD_DIM as u32 + c0 + col) as usize;
        let w4_v = super::fused_st_gdn_conv::bf16x4_at_cs(w_conv, ch_v);
        let hv = (super::arg_u64(args_u, A_CONV_HIST) as *mut f32)
            .add(g_u as usize * CONV_HIST_STRIDE + ch_v);
        let vv0 = *hv;
        let vv1 = *hv.add(QKV_STRIDE);
        let vv2 = *hv.add(2 * QKV_STRIDE);
        let xv = *cur.add(ch_v);
        let mut acc_v = 0.0f32;
        acc_v += super::fused_st_gdn_conv::bf16_tap(w4_v, 0) * vv0;
        acc_v += super::fused_st_gdn_conv::bf16_tap(w4_v, 1) * vv1;
        acc_v += super::fused_st_gdn_conv::bf16_tap(w4_v, 2) * vv2;
        acc_v += super::fused_st_gdn_conv::bf16_tap(w4_v, 3) * xv;
        let y_v = acc_v * sigmoid(acc_v);
        *lcx.sh_f32(FCS_SH_V).add(col as usize) = y_v;
        *hv = vv1;
        *hv.add(QKV_STRIDE) = vv2;
        *hv.add(2 * QKV_STRIDE) = xv;
        let out_tmp = super::arg_u64(dt_u, super::MG_D_GDN_TMP) as *mut f32;
        if !out_tmp.is_null() {
            *out_tmp.add(ch_v) = y_v;
        }
    }
    lcx.sync_n(BLOCK as u32);
    let scale = *lcx.sh_f32(FCS_SH_CTRL).add(if is_k { 3 } else { 2 });
    y_out *= scale;
    *lcx.sh_f32(FCS_SH_Q).add(tid_u as usize) = y_out;
    if publish_tmp_qk {
        let out_tmp = super::arg_u64(dt_u, super::MG_D_GDN_TMP) as *mut f32;
        if !out_tmp.is_null() {
            *out_tmp.add(ch_qk) = y_out;
        }
    }
}

/// Stage-7E Warp-0 inline RMSNorm + `sigmoid(z)` gate + immediate `red.release.gpu [half_ctr], 1`
/// (runs strictly inside Warp 0 BEFORE the closing `do_qk_hist` CTA barrier -> eliminates `bar 9`
/// AND removes `2` CTA barriers from the critical `gdn_step -> out_proj` handoff!).
#[inline(always)]
unsafe fn fcs_warp0_norm_and_signal(
    lcx: &Ctx,
    g_u: u32,
    h: u32,
    tid_u: u32,
    half_ctr: *mut u32,
) {
    cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
    let l = tid_u as usize;
    let h_off = (h * GDN_HEAD_DIM as u32) as usize;
    let oo = lcx.ap::<f32>(A_OO).add(h_off);
    let o0 = *oo.add(l);
    let o32 = *oo.add(l + 32);
    let o64 = *oo.add(l + 64);
    let o96 = *oo.add(l + 96);
    // Exact bit-for-bit non-contracting parenthesization of `gdn_step_norm_row`'s `st = 64, 32, 16, 8, 4, 2, 1` tree.
    let mut sq = dot2_nc_f32(o0, o0, o64, o64) + dot2_nc_f32(o32, o32, o96, o96);
    sq += warp::shuffle_xor_f32(sq, 16);
    sq += warp::shuffle_xor_f32(sq, 8);
    sq += warp::shuffle_xor_f32(sq, 4);
    sq += warp::shuffle_xor_f32(sq, 2);
    sq += warp::shuffle_xor_f32(sq, 1);
    let rms = 1.0f32 / (sq / (GDN_HEAD_DIM as f32) + GDN_NORM_EPS).sqrt();

    let l2_pol = fcs_l2_policy_evict_normal();
    let gtab = lcx.a64(A_GAMMA) as *const u64;
    let gamma = (*gtab.add(g_u as usize)) as *const f32;
    let z = lcx.ap::<f32>(A_Z).add(h_off);
    let out = lcx.ap::<f32>(A_OUT).add(h_off);
    *out.add(l) =
        o0 * rms * fcs_ld_nc_l1el_l2hint_f32(gamma.add(l), l2_pol) * sigmoid(*z.add(l));
    *out.add(l + 32) = o32
        * rms
        * fcs_ld_nc_l1el_l2hint_f32(gamma.add(l + 32), l2_pol)
        * sigmoid(*z.add(l + 32));
    *out.add(l + 64) = o64
        * rms
        * fcs_ld_nc_l1el_l2hint_f32(gamma.add(l + 64), l2_pol)
        * sigmoid(*z.add(l + 64));
    *out.add(l + 96) = o96
        * rms
        * fcs_ld_nc_l1el_l2hint_f32(gamma.add(l + 96), l2_pol)
        * sigmoid(*z.add(l + 96));
    if !half_ctr.is_null() {
        // All 128 `out` stores live in Warp 0 -> `bar.warp.sync` + `red.release.gpu` (0 CTA bar!).
        cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        if tid_u == 0 {
            s7_red_release_gpu_add_u32(half_ctr, 1);
        }
    }
}

/// Shared epilogue for QK-head `h_qk` history writeback (`do_qk_hist`, unique 3rd V-head
/// finalizer): all 256 threads write rolled `(v1, v2, x)` to `hist[h_qk]` (128 Q + 128 K).
#[inline(always)]
unsafe fn fcs_finalize_qk_hist(
    lcx: &Ctx,
    dt_u: u64,
    args_u: u64,
    g_u: u32,
    h_qk: u32,
    tid_u: u32,
) {
    let ctrl = lcx.sh_f32(FCS_SH_CTRL) as *const u32;
    if *ctrl.add(1) != 0 {
        // Formal all-256-thread GPU acquire after `tid_u == 0`'s `atom_add_release_u32(qk_hi_ptr)`
        // + CTA sync so Warps 1..7 formally acquire all peers' `hist[h_qk]` reads before writeback.
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let is_k = tid_u >= GDN_HEAD_DIM as u32;
        let ltid = if is_k {
            tid_u - GDN_HEAD_DIM as u32
        } else {
            tid_u
        };
        let ch_qk = (if is_k { QK_STRIDE as u32 } else { 0u32 } + h_qk * GDN_HEAD_DIM as u32 + ltid)
            as usize;
        let v1 = *lcx.sh_f32(FCS_SH_QK_V1).add(tid_u as usize);
        let v2 = *lcx.sh_f32(FCS_SH_QK_V2).add(tid_u as usize);
        let cur = super::arg_u64(dt_u, super::MG_D_QKV) as *const f32;
        let x = *cur.add(ch_qk);
        let h0 = (super::arg_u64(args_u, A_CONV_HIST) as *mut f32)
            .add(g_u as usize * CONV_HIST_STRIDE + ch_qk);
        *h0 = v1;
        *h0.add(QKV_STRIDE) = v2;
        *h0.add(2 * QKV_STRIDE) = x;
    }
}

/// Unified 1-wave 48-head `gdn_conv + hist + L2 + gdn_step` core (`376` CTAs, `0` Part B):
/// - `S7_F3 == false`: standalone `run_fused_conv_step` (`fcs_map_cta(bx_u)`).
/// - `S7_F3 == true`: Stage-7 `S7-F3` group-localized (`fcs_map_cta_s7_f3`), pre-issuing streaming
///   state loads BEFORE waiting on `grp_ctr >= grp_tgt`, and signaling `half_ctr` per finalized V-head.
/// - All `24` delta/output multiplies use explicit non-contracting `mul_nc_f32` (`#1641` `0`-ULP fix).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_conv_step_unified_core<const S7_F3: bool>(
    mut dt_u: u64,
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut meta_in: u32,
    mut grp_ctr_u: u64,
    mut grp_tgt: u32,
    mut half_ctr_u: u64,
) {
    if S7_F3 {
        cuda_device::ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") meta_in,
            inout("+l") grp_ctr_u,
            inout("+r") grp_tgt,
            inout("+l") half_ctr_u,
            clobber("memory"),
        );
    } else {
        cuda_device::ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            clobber("memory"),
        );
    }
    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: dt_u,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let (h, c0, c_cnt) = if S7_F3 {
        (meta_in >> 16, (meta_in >> 8) & 0xFF, meta_in & 0xFF)
    } else {
        fcs_map_cta(bx_u)
    };
    let has_extra8 = c_cnt == 24;
    let h_qk = h / GQA as u32; // 0..15
    let warp_id = tid_u >> 5; // 0..7
    let lane = tid_u & 31;
    let r = (warp_id << 4) + (lane >> 1); // 0..127
    let half = lane & 1; // 0 or 1
    let c_lane = c0 + (half << 3); // 32 B aligned

    // 1. Issue streaming state loads (`LDG.256` + optional `LDG.128`) first to overlap
    //    `gdn_grp_ctr` wait (in `S7-F3`) and inline conv+L2.
    let (
        mut s0,
        mut s1,
        mut s2,
        mut s3,
        mut s4,
        mut s5,
        mut s6,
        mut s7,
        mut e0,
        mut e1,
        mut e2,
        mut e3,
    ) = {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let s_row = lcx
            .ap_row::<u16>(A_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
        let (a0, a1, a2, a3, a4, a5, a6, a7) = ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize));
        let (b0, b1, b2, b3) = if has_extra8 {
            ld_cs_v4_bf16_as_f32(s_row.add((c0 + 16 + (half << 2)) as usize))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        (a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3)
    };

    if S7_F3 {
        if tid_u == 0 {
            while (s7_ld_relaxed_gpu_u32(grp_ctr_u as *const u32).wrapping_sub(grp_tgt) as i32) < 0
            {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    // 2. While state loads are in flight from GDDR7, compute inline Q/K/V conv + SiLU + L2 norm
    //    (V-channel conv overlaps on idle Warp 1 concurrently with Warp 0/4 Q/K L2 reductions).
    {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let publish_tmp_qk = c0 == 0 && (h % (GQA as u32)) == 0;
        fcs_inline_conv_l2_qk(
            &lcx,
            dt_u,
            wt_u,
            args_u,
            l_loc,
            g_u,
            h_qk,
            h,
            c0,
            c_cnt,
            tid_u,
            publish_tmp_qk,
        );
        lcx.sync_n(BLOCK as u32);
    }

    // 3. Delta-rule recurrence (`0`-ULP identical reduction tree to `gdn_step_tile_delta`,
    //    explicit non-contracting `mul_nc_f32` per `#1641`).
    {
        let k_r = *lcx.sh_f32(FCS_SH_K).add(r as usize);
        let g = *lcx.ap::<f32>(A_DECAY).add(h as usize);
        let b = *lcx.ap::<f32>(A_BETA).add(h as usize);
        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(FCS_SH_L2_RED) as *const u8);

        {
            let mut kv0 = mul_nc_f32(s0, k_r);
            let mut kv1 = mul_nc_f32(s1, k_r);
            let mut kv2 = mul_nc_f32(s2, k_r);
            let mut kv3 = mul_nc_f32(s3, k_r);
            let mut kv4 = mul_nc_f32(s4, k_r);
            let mut kv5 = mul_nc_f32(s5, k_r);
            let mut kv6 = mul_nc_f32(s6, k_r);
            let mut kv7 = mul_nc_f32(s7, k_r);

            macro_rules! xor_fold8 {
                ($mask:expr) => {{
                    kv0 += warp::shuffle_xor_f32(kv0, $mask);
                    kv1 += warp::shuffle_xor_f32(kv1, $mask);
                    kv2 += warp::shuffle_xor_f32(kv2, $mask);
                    kv3 += warp::shuffle_xor_f32(kv3, $mask);
                    kv4 += warp::shuffle_xor_f32(kv4, $mask);
                    kv5 += warp::shuffle_xor_f32(kv5, $mask);
                    kv6 += warp::shuffle_xor_f32(kv6, $mask);
                    kv7 += warp::shuffle_xor_f32(kv7, $mask);
                }};
            }
            xor_fold8!(16);
            xor_fold8!(8);
            xor_fold8!(4);
            xor_fold8!(2);

            if lane < 2 {
                let off_s = sm_s + (warp_id * 24 + half * 8) * 4;
                super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
            }
        }
        if has_extra8 {
            let mut ekv0 = mul_nc_f32(e0, k_r);
            let mut ekv1 = mul_nc_f32(e1, k_r);
            let mut ekv2 = mul_nc_f32(e2, k_r);
            let mut ekv3 = mul_nc_f32(e3, k_r);

            macro_rules! xor_fold4 {
                ($mask:expr) => {{
                    ekv0 += warp::shuffle_xor_f32(ekv0, $mask);
                    ekv1 += warp::shuffle_xor_f32(ekv1, $mask);
                    ekv2 += warp::shuffle_xor_f32(ekv2, $mask);
                    ekv3 += warp::shuffle_xor_f32(ekv3, $mask);
                }};
            }
            xor_fold4!(16);
            xor_fold4!(8);
            xor_fold4!(4);
            xor_fold4!(2);

            if lane < 2 {
                let off_s = sm_s + (warp_id * 24 + 16 + half * 4) * 4;
                super::sts_v4_f32_s(off_s, ekv0, ekv1, ekv2, ekv3);
            }
        }
        lcx.sync_n(BLOCK as u32);

        if tid_u < c_cnt {
            let red_kv = lcx.sh_f32(FCS_SH_L2_RED);
            let mut t = 0.0f32;
            let mut w_i = 0u32;
            while w_i < 8 {
                t += *red_kv.add((w_i * 24 + tid_u) as usize);
                w_i += 1;
            }
            let v_col = *lcx.sh_f32(FCS_SH_V).add(tid_u as usize);
            *lcx.sh_f32(FCS_SH_DELTA).add(tid_u as usize) = (v_col - g * t) * b;
        }
        lcx.sync_n(BLOCK as u32);

        let delta_base_s =
            shared::cvta_generic_to_shared_u32(lcx.sh_f32(FCS_SH_DELTA) as *const u8);
        {
            let delta_s = delta_base_s + (half * 8) * 4;
            let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
            let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
            s0 = s_update_rn_f32(s0, g, k_r, d0);
            s1 = s_update_rn_f32(s1, g, k_r, d1);
            s2 = s_update_rn_f32(s2, g, k_r, d2);
            s3 = s_update_rn_f32(s3, g, k_r, d3);
            s4 = s_update_rn_f32(s4, g, k_r, d4);
            s5 = s_update_rn_f32(s5, g, k_r, d5);
            s6 = s_update_rn_f32(s6, g, k_r, d6);
            s7 = s_update_rn_f32(s7, g, k_r, d7);
        }
        if has_extra8 {
            let delta_es = delta_base_s + (16 + half * 4) * 4;
            let (ed0, ed1, ed2, ed3) = super::lds_v4_f32_s(delta_es);
            e0 = s_update_rn_f32(e0, g, k_r, ed0);
            e1 = s_update_rn_f32(e1, g, k_r, ed1);
            e2 = s_update_rn_f32(e2, g, k_r, ed2);
            e3 = s_update_rn_f32(e3, g, k_r, ed3);
        }
    }

    // Fence: delta update -> streaming state writeback (`STG.256` + optional `STG.128`) & output proj.
    if S7_F3 {
        cuda_device::ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+l") args_u,
            inout("+l") half_ctr_u,
            inout("+r") meta_in,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+f") s0,
            inout("+f") s1,
            inout("+f") s2,
            inout("+f") s3,
            inout("+f") s4,
            inout("+f") s5,
            inout("+f") s6,
            inout("+f") s7,
            inout("+f") e0,
            inout("+f") e1,
            inout("+f") e2,
            inout("+f") e3,
            clobber("memory"),
        );
    } else {
        cuda_device::ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+f") s0,
            inout("+f") s1,
            inout("+f") s2,
            inout("+f") s3,
            inout("+f") s4,
            inout("+f") s5,
            inout("+f") s6,
            inout("+f") s7,
            inout("+f") e0,
            inout("+f") e1,
            inout("+f") e2,
            inout("+f") e3,
            clobber("memory"),
        );
    }

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: dt_u,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let (h, c0, c_cnt) = if S7_F3 {
            (meta_in >> 16, (meta_in >> 8) & 0xFF, meta_in & 0xFF)
        } else {
            fcs_map_cta(bx_u)
        };
        let has_extra8 = c_cnt == 24;
        let h_qk = h / GQA as u32;
        let warp_id = tid_u >> 5;
        let lane = tid_u & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let c_lane = c0 + (half << 3);

        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let s_row = lcx
            .ap_row::<u16>(A_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
        st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);
        if has_extra8 {
            st_cs_v4_f32_as_bf16(s_row.add((c0 + 16 + (half << 2)) as usize), e0, e1, e2, e3);
        }

        let q_r = *lcx.sh_f32(FCS_SH_Q).add(r as usize);
        let sm_o_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(FCS_SH_L2_RED) as *const u8);
        {
            let mut o0 = mul_nc_f32(s0, q_r);
            let mut o1 = mul_nc_f32(s1, q_r);
            let mut o2 = mul_nc_f32(s2, q_r);
            let mut o3 = mul_nc_f32(s3, q_r);
            let mut o4 = mul_nc_f32(s4, q_r);
            let mut o5 = mul_nc_f32(s5, q_r);
            let mut o6 = mul_nc_f32(s6, q_r);
            let mut o7 = mul_nc_f32(s7, q_r);

            macro_rules! xor_fold8_o {
                ($mask:expr) => {{
                    o0 += warp::shuffle_xor_f32(o0, $mask);
                    o1 += warp::shuffle_xor_f32(o1, $mask);
                    o2 += warp::shuffle_xor_f32(o2, $mask);
                    o3 += warp::shuffle_xor_f32(o3, $mask);
                    o4 += warp::shuffle_xor_f32(o4, $mask);
                    o5 += warp::shuffle_xor_f32(o5, $mask);
                    o6 += warp::shuffle_xor_f32(o6, $mask);
                    o7 += warp::shuffle_xor_f32(o7, $mask);
                }};
            }
            xor_fold8_o!(16);
            xor_fold8_o!(8);
            xor_fold8_o!(4);
            xor_fold8_o!(2);

            if lane < 2 {
                let off_s = sm_o_s + (warp_id * 24 + half * 8) * 4;
                super::sts_v4_f32_s(off_s, o0, o1, o2, o3);
                super::sts_v4_f32_s(off_s + 16, o4, o5, o6, o7);
            }
        }
        if has_extra8 {
            let mut eo0 = mul_nc_f32(e0, q_r);
            let mut eo1 = mul_nc_f32(e1, q_r);
            let mut eo2 = mul_nc_f32(e2, q_r);
            let mut eo3 = mul_nc_f32(e3, q_r);

            macro_rules! xor_fold4_o {
                ($mask:expr) => {{
                    eo0 += warp::shuffle_xor_f32(eo0, $mask);
                    eo1 += warp::shuffle_xor_f32(eo1, $mask);
                    eo2 += warp::shuffle_xor_f32(eo2, $mask);
                    eo3 += warp::shuffle_xor_f32(eo3, $mask);
                }};
            }
            xor_fold4_o!(16);
            xor_fold4_o!(8);
            xor_fold4_o!(4);
            xor_fold4_o!(2);

            if lane < 2 {
                let off_s = sm_o_s + (warp_id * 24 + 16 + half * 4) * 4;
                super::sts_v4_f32_s(off_s, eo0, eo1, eo2, eo3);
            }
        }
        lcx.sync_n(BLOCK as u32);

        if tid_u < 32 {
            if tid_u < c_cnt {
                let red_o = lcx.sh_f32(FCS_SH_L2_RED);
                let mut t = 0.0f32;
                let mut w_i = 0u32;
                while w_i < 8 {
                    t += *red_o.add((w_i * 24 + tid_u) as usize);
                    w_i += 1;
                }
                let oo = lcx.ap::<f32>(A_OO);
                *oo.add((h * GDN_HEAD_DIM as u32 + c0 + tid_u) as usize) = t * GDN_Q_SCALE;
            }
            // Ensure all `c_cnt` (`16` or `24`) `oo` stores in warp 0 are issued before `tid_u == 0` signals `nctr[h]`.
            cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let mut do_norm_l0 = 0u32;
            if tid_u == 0 {
                let ctrl = lcx.sh_f32(FCS_SH_CTRL) as *mut u32;
                let nctr = lcx.ap::<u64>(A_NCTR);
                let lo_ptr = nctr.add(h as usize) as *mut u32;
                let inc = c_cnt >> 3; // 2 (16 cols) or 3 (24 cols); sums to 16 for every head
                // Stage-7C hygiene: release-only RMW avoids wasted non-finisher `CCTL.IVALL`;
                // finishers execute `fence.acquire.gpu;` inside `fcs_warp0_norm_and_signal` and `fcs_finalize_qk_hist`.
                let old_lo = atom_add_release_u32(lo_ptr, inc);
                let mut do_qk_hist = 0u32;
                if ((old_lo + inc) & 15) == 0 {
                    do_norm_l0 = 1;
                    let qk_hi_ptr = (nctr.add((h_qk * 3) as usize) as *mut u32).add(1);
                    let qk_old = atom_add_release_u32(qk_hi_ptr, 1);
                    if qk_old == 2 {
                        st_zero_u32(qk_hi_ptr);
                        do_qk_hist = 1;
                    }
                }
                *ctrl.add(1) = do_qk_hist;
            }
            // Stage-7E: broadcast `do_norm` within Warp 0 (`0` CTA bar) and run RMSNorm +
            // `red.release.gpu [half_ctr], 1` IMMEDIATELY before `bar 8`, cutting `bar 9` (-36 bars)
            // and removing `2` CTA barriers from the `gdn_step -> out_proj` critical path!
            if warp::shuffle(do_norm_l0, 0) != 0 {
                fcs_warp0_norm_and_signal(
                    &lcx,
                    g_u,
                    h,
                    tid_u,
                    if S7_F3 {
                        half_ctr_u as *mut u32
                    } else {
                        core::ptr::null_mut()
                    },
                );
            }
        }
        lcx.sync_n(BLOCK as u32);
        fcs_finalize_qk_hist(&lcx, dt_u, args_u, g_u, h_qk, tid_u);
    }
}

/// Unified 1-wave 48-head `gdn_conv + hist + L2 + gdn_step` body (`376` CTAs, `0` Part B).
#[inline(always)]
unsafe fn gdn_conv_step_unified(
    dt_u: u64,
    wt_u: u64,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
) {
    gdn_conv_step_unified_core::<false>(dt_u, wt_u, args_u, bx_u, tid_u, l_u, 0, 0, 0, 0);
}

/// Stage-7 `S7-F3` Phase-2 entrypoint called by `fused_st_gdn_multi::run_s7_f3_gdn_fused`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7_f3_conv_step_group(
    cx: &Ctx,
    l: u32,
    h_qk: u32,
    lcta: u32,
    grp_ctas: u32,
    grp_ctr: *const u32,
    grp_tgt: u32,
    half_ctr: *mut u32,
) {
    if (l & 3) == 3 || cx.is_barrier_walk() || cx.dt == 0 || cx.wt == 0 || cx.args == 0 {
        return;
    }
    let g_chk = l - (l >> 2);
    if dec_fused_conv_step_inputs_bad(cx, l, g_chk) {
        super::refuse_trap();
    }
    let (h, c0, c_cnt) = fcs_map_cta_s7_f3(h_qk, lcta, grp_ctas);
    let meta = (h << 16) | (c0 << 8) | c_cnt;
    gdn_conv_step_unified_core::<true>(
        cx.dt,
        cx.wt,
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        l,
        meta,
        grp_ctr as u64,
        grp_tgt,
        half_ctr as u64,
    );
}

// ---- Stage-7C `S7C-F3` Verify Phase 2: 1-Wave 48-Head Fused `gdn_conv + L2 + gdn_step` (M <= 8) ----

const PW_CONV_BASE: usize = super::fused::P_GDN_CONV as usize * super::fused::ARG_STRIDE; // 2816
const PW_CONV_CUR: usize = PW_CONV_BASE + 0; // 2816: d_verify_qkv (`fused_st_gdn_conv::PW_CUR` / `PC_CUR`)
const PW_CONV_HIST: usize = PW_CONV_BASE + 1; // 2817: sess[si].hist (`fused_st_gdn_conv::PW_HIST` / `PC_HALO`)
const PW_CONV_OUT: usize = PW_CONV_BASE + 2; // 2818: d_verify_conv (`fused_st_gdn_conv::PW_OUT` / `PC_OUT`)

const VFCS_SH_SQ: usize = 0; // [0..2048): 8 x 256 L2-norm sq; in Sec 3: RED_KV[0..192) + RED_O_ALL[256..1792)
const VFCS_SH_O_ALL: usize = VFCS_SH_SQ + 256; // [256..1792): 8 rows x 192 f32 deferred output warp partials (+0 B SMEM!)
const VFCS_SH_Q: usize = 2048; // [2048..3072): 8 x 128 L2-normalized Q[h_qk]
const VFCS_SH_K: usize = 3072; // [3072..4096): 8 x 128 L2-normalized K[h_qk]
const VFCS_SH_V: usize = 4096; // [4096..4288): 8 x 24 conv+SiLU V[h, c0..c0+c_cnt]
const VFCS_SH_DELTA: usize = 4288; // [4288..4312): 24 f32 delta (16 B aligned: 4288 % 4 == 0)
const VFCS_SH_CTRL: usize = 4312; // [4312..4336): [0..8) scale_q, [8..16) scale_k, [16] do_norm
const VFCS_SH_GB: usize = 4336; // [4336..4352): [0..8) decay g, [8..16) beta b (0 global LDGs in Sec 3!)
const VFCS_SH_WORDS: usize = 4352; // 17,408 B <= 24,576 B
/// Wave-6 Tree-2 Window 94 ABI constants (numeric to keep `exec_census.py` SID-clean).
const TREE2_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066
const TREE2_POS_DELTAS: usize = 94 * super::fused::ARG_STRIDE + 61; // 6077
const TREE2_WIN_PATH_PTR: usize = 94 * super::fused::ARG_STRIDE + 62; // 6078
const SPEC_FLAG_TREE2_VERIFY: u64 = 1 << 8; // 256
/// Tree-2 conv pre-halo `[0..8)` + small-first DFS schedule `[8..16)` (`64 B` in Bank 0).
const VFCS_SH_TREE_PLAN: usize = VFCS_SH_WORDS; // [4352..4368)
const VFCS_SH_TREE_WORDS: usize = VFCS_SH_TREE_PLAN + 16; // 4368 <= 6144
/// Fallback `gdn_pre_step_tile` Bank-0 Tree-2 snapshot slots (`2 x 2048 f32` + `16 u32` plan).
const PRE_TREE2_SNAP_SH: usize = 288; // [288..4384): 2 slots x 256 threads x 8 f32 (16 B aligned)
const PRE_TREE2_PLAN_SH: usize = PRE_TREE2_SNAP_SH + 2 * (BLOCK * 8); // [4384..4400)

const _: () = assert!(
    PW_CONV_BASE == 2816
        && PW_CONV_CUR == 2816
        && PW_CONV_HIST == 2817
        && PW_CONV_OUT == 2818
        && TREE2_SPEC_MODE_FLAGS == 6066
        && TREE2_POS_DELTAS == 6077
        && TREE2_WIN_PATH_PTR == 6078
        && SPEC_FLAG_TREE2_VERIFY == 256
        && VFCS_SH_O_ALL == 256
        && VFCS_SH_O_ALL >= 192
        && VFCS_SH_O_ALL % 4 == 0
        && VFCS_SH_O_ALL + 8 * 192 == 1792
        && VFCS_SH_O_ALL + 8 * 192 <= VFCS_SH_Q
        && VFCS_SH_DELTA % 4 == 0
        && VFCS_SH_GB % 4 == 0
        && VFCS_SH_WORDS <= super::fused::ARENA_WIRED_MAX
        && VFCS_SH_TREE_WORDS <= super::fused::ARENA_WIRED_MAX
        && 2 * 3 * (BLOCK * 4) == super::fused::SH_VERIFY_EXT_F32
        && PRE_TREE2_SNAP_SH >= SH_F32
        && PRE_TREE2_SNAP_SH % 4 == 0
        && PRE_TREE2_PLAN_SH + 16 <= super::fused::ARENA_WIRED_MAX,
    "S7C-F3 Verify conv_step / Wave-6 Tree-2 SMEM layout or ABI drifted"
);

const VFCS_SH_SQ_PONG_OFF: usize = 1792;
const _: () = assert!(
    VFCS_SH_O_ALL >= VFCS_SH_SQ + 192
        && VFCS_SH_O_ALL + 8 * 192 <= VFCS_SH_SQ + VFCS_SH_SQ_PONG_OFF
        && VFCS_SH_SQ_PONG_OFF + 192 <= 2048
);

#[inline(always)]
unsafe fn gdn_shfl_idx_f32(val: f32, src_lane: u32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;",
        out("=f") out,
        in("f") val,
        in("r") src_lane,
    );
    out
}

/// Build Wave-6 Tree-2 conv1d pre-halo map (`plan_sh[0..n)`) and small-first DFS delta-rule
/// schedule (`plan_sh[8..8+n)`) from high-32b parent nibbles of `W94_TREE2_POS_DELTAS` on `tid == 0`.
/// - `plan_sh[r]` (`0..n`): packed `i0 | (i1<<4) | (i2<<8)` (`0..3` = committed `h0..h2`, `3+k` = `cur[row0+k]`).
/// - `plan_sh[8 + step]` (`0..n`): packed `node | (load_slot << 4) | (save_slot << 8)` where
///   `load_slot`/`save_slot` in `{0=none, 1=slot0, 2=slot1}` (small-first DFS proves `<= 2` live
///   saved state slots for every possible tree of `<= 14` nodes; canonical Tree-2 uses `<= 1`!).
/// Zero local arrays, zero `.local` stack, matching `rustgpu/src/verified/gdn_stage.rs`.
#[inline(always)]
unsafe fn build_gdn_tree2_plan(plan_sh: *mut u32, tree_deltas: u64, live_rows: u32) {
    let n = if live_rows > 8 { 8u32 } else { live_rows };
    if n == 0 {
        return;
    }
    let mut par_pk = 0u32;
    *plan_sh.add(0) = 0x210u32; // [h0, h1, h2]
    *plan_sh.add(8) = 0x321u32; // temporary post-halo[0] = [h1, h2, x0]
    let mut r = 1u32;
    while r < n {
        let raw_p = ((tree_deltas >> (32 + r * 4)) & 0xF) as u32;
        let p = if raw_p < r { raw_p } else { 0u32 };
        par_pk |= p << (r * 4);
        let pre_p = *plan_sh.add(8 + p as usize);
        *plan_sh.add(r as usize) = pre_p;
        *plan_sh.add(8 + r as usize) = ((pre_p >> 4) & 0xFFu32) | ((3 + r) << 8);
        r += 1;
    }
    // Bottom-up subtree sizes (`sz_pk`, 4b/node in `1..=8`) and child counts (`deg_pk`, 4b/node).
    let mut sz_pk = 0x1111_1111u32;
    let mut deg_pk = 0u32;
    let mut i = n;
    while i > 1 {
        i -= 1;
        let p = (par_pk >> (i * 4)) & 0xF;
        let sz_i = (sz_pk >> (i * 4)) & 0xF;
        let sz_p = (sz_pk >> (p * 4)) & 0xF;
        sz_pk = (sz_pk & !(0xFu32 << (p * 4))) | ((sz_p + sz_i) << (p * 4));
        let d_p = (deg_pk >> (p * 4)) & 0xF;
        deg_pk = (deg_pk & !(0xFu32 << (p * 4))) | ((d_p + 1) << (p * 4));
    }
    // Iterative small-first DFS (`<= 2` active snapshot slots on stack).
    let mut visited = 0u32;
    let mut cur = 0u32;
    let mut cur_load = 0u32;
    let mut sp = 0u32;
    let mut slot0 = 0u32;
    let mut slot1 = 0u32;
    let mut step = 0u32;
    while step < n {
        visited |= 1u32 << cur;
        let deg = (deg_pk >> (cur * 4)) & 0xF;
        let save_cmd = if deg >= 2 {
            sp += 1;
            if sp == 1 {
                slot0 = cur;
                1u32
            } else {
                slot1 = cur;
                2u32
            }
        } else {
            0u32
        };
        *plan_sh.add(8 + step as usize) = cur | (cur_load << 4) | (save_cmd << 8);
        step += 1;
        if step == n {
            break;
        }
        let (parent_pick, next_load) = if deg > 0 {
            deg_pk = (deg_pk & !(0xFu32 << (cur * 4))) | ((deg - 1) << (cur * 4));
            (cur, 0u32)
        } else {
            let top_node = if sp == 2 { slot1 } else { slot0 };
            let top_slot = sp;
            let td = (deg_pk >> (top_node * 4)) & 0xF;
            let td_new = td - 1;
            deg_pk = (deg_pk & !(0xFu32 << (top_node * 4))) | (td_new << (top_node * 4));
            if td_new == 0 {
                sp -= 1;
            }
            (top_node, top_slot)
        };
        let mut best_c = 0u32;
        let mut best_sz = 99u32;
        let mut c = 1u32;
        while c < n {
            if ((visited >> c) & 1) == 0 && ((par_pk >> (c * 4)) & 0xF) == parent_pick {
                let sc = (sz_pk >> (c * 4)) & 0xF;
                if sc < best_sz {
                    best_sz = sc;
                    best_c = c;
                }
            }
            c += 1;
        }
        cur = best_c;
        cur_load = next_load;
    }
}

/// Unified 1-wave 48-head Verify (`M <= 8`) `gdn_conv + L2 + gdn_step` core (`376` CTAs):
/// - Pre-issues read-only streaming state loads (`ld_na_v8_f32` + optional `ld_cs_v4_f32`) BEFORE
///   polling `ver_gdn_grp_ctr[h_qk]` (`S7_F3 == true`).
/// - Inline 2-bar parallel 8-warp Q/K/V `conv1d + SiLU + L2` (`64 -> 2` CTA bars across all 8 rows,
///   0 `hist` mutation while `VGDN_HIST_DEFER != 0`, publishes `VGDN_CONV_BASE` for commit).
/// - Multi-row `tt = 0..live_rows` delta+out using exact `mul_nc_f32` + `s_update_rn_f32` (`0`-ULP
///   parity with `M = 1` Decode and `run_commit_accepted`), `W_NCTR` `atom_add_release_u32` +
///   finisher all-256-thread `fence.acquire.gpu;` + 8-warp parallel `0`-bar RMSNorm ->
///   `red.release.gpu [half_ctr], 1`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_conv_step_verify_unified_core<const S7_F3: bool>(
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut aux_lr_u: u32,
    mut meta_in: u32,
    mut grp_ctr_u: u64,
    mut grp_tgt: u32,
    mut half_ctr_u: u64,
) {
    if S7_F3 {
        cuda_device::ptx_asm!(
            "",
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") aux_lr_u,
            inout("+r") meta_in,
            inout("+l") grp_ctr_u,
            inout("+r") grp_tgt,
            inout("+l") half_ctr_u,
            clobber("memory"),
        );
    } else {
        cuda_device::ptx_asm!(
            "",
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") aux_lr_u,
            clobber("memory"),
        );
    }
    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    let (h, c0, c_cnt) = if S7_F3 {
        ((meta_in >> 16) & 0xFF, (meta_in >> 8) & 0xFF, meta_in & 0xFF)
    } else {
        fcs_map_cta(bx_u)
    };
    let has_extra8 = c_cnt == 24;
    let h_qk = h / GQA as u32;
    let warp_id = tid_u >> 5;
    let lane = tid_u & 31;
    let r = (warp_id << 4) + (lane >> 1);
    let half = lane & 1;
    let c_lane = c0 + (half << 3);

    // 1. Pre-issue read-only streaming state loads BEFORE polling `ver_gdn_grp_ctr[h_qk]`.
    let (
        mut s0,
        mut s1,
        mut s2,
        mut s3,
        mut s4,
        mut s5,
        mut s6,
        mut s7,
        mut e0,
        mut e1,
        mut e2,
        mut e3,
    ) = {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let s_row = lcx
            .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
        let (a0, a1, a2, a3, a4, a5, a6, a7) = ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize));
        let (b0, b1, b2, b3) = if has_extra8 {
            ld_cs_v4_bf16_as_f32(s_row.add((c0 + 16 + (half << 2)) as usize))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        (a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3)
    };

    if S7_F3 {
        // Stage-7E/opt-gdn: Warp 0 (`tid_u == 0`) polls `ver_gdn_grp_ctr[h_qk]` immediately
        // with zero `nanosleep`, while Warps 1 & 4..7 concurrently issue zero-GPR L2::evict_normal
        // prefetches of read-only `w_conv` (Q/K + V), `conv_hist` (3 rows Q/K + V), and the full
        // per-head recurrence state `S[h]` `[128, 128]` (`512` x `128 B` lines = `64 KB`) on the
        // unique early `n_tiles == 2` head leader (`lcta in {0, 9, 18}` -> exact `1.000x` across
        // all 48 heads, hiding peer `n_tiles == 3` CTAs' state DRAM latency behind the arrival wait).
        if tid_u == 0 {
            while (s7_ld_relaxed_gpu_u32(grp_ctr_u as *const u32).wrapping_sub(grp_tgt) as i32) < 0
            {}
        } else if tid_u >= 32 && tid_u < 64 {
            let ltid_p = tid_u - 32;
            let mut l_pf = l_u;
            cuda_device::ptx_asm!("", inout("+r") l_pf);
            let g_pf = l_pf - (l_pf >> 2);
            if ltid_p < 18 {
                let w_pf = super::arg_u64(
                    wt_u,
                    l_pf as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
                ) as *const u8;
                if ltid_p < 16 {
                    let is_k_pf = ltid_p >= 8;
                    let line_pf = (ltid_p & 7) as usize;
                    let ch0_pf =
                        (if is_k_pf { QK_STRIDE } else { 0 }) + (h_qk as usize) * GDN_HEAD_DIM;
                    cuda_device::ptx_asm!(
                        "prefetch.global.L2::evict_normal [%0];",
                        in("l") w_pf.add(ch0_pf * 8 + line_pf * 128),
                    );
                } else {
                    let chv0 = 2 * QK_STRIDE + (h as usize) * GDN_HEAD_DIM + (c0 as usize);
                    let v_line = ((ltid_p - 16) as usize) * 128;
                    if v_line < (c_cnt as usize) * 8 {
                        cuda_device::ptx_asm!(
                            "prefetch.global.L2::evict_normal [%0];",
                            in("l") w_pf.add(chv0 * 8 + v_line),
                        );
                    }
                }
            }
            let h_pf = (super::arg_u64(args_u, PW_CONV_HIST) as *const f32)
                .add(g_pf as usize * CONV_HIST_STRIDE);
            if ltid_p < 24 {
                let hr = (ltid_p >> 3) as usize; // 0..3
                let in_r = (ltid_p & 7) as usize; // 0..4 Q, 4..8 K
                let h_ch0 =
                    (if in_r >= 4 { QK_STRIDE } else { 0 }) + (h_qk as usize) * GDN_HEAD_DIM;
                let hp = (h_pf.add(hr * QKV_STRIDE + h_ch0) as *const u8).add((in_r & 3) * 128);
                cuda_device::ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") hp);
            } else if ltid_p < 27 {
                // V-channel `conv_hist` (3 rows x `c_cnt` f32 = 64..96 B/row; cover 2nd line on 24-col/unaligned).
                let hr_v = (ltid_p - 24) as usize; // 0..3
                let chv0 = 2 * QK_STRIDE + (h as usize) * GDN_HEAD_DIM + (c0 as usize);
                let hv_p = h_pf.add(hr_v * QKV_STRIDE + chv0) as *const u8;
                cuda_device::ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") hv_p);
                if c_cnt == 24 || ((hv_p as usize) & 127) + (c_cnt as usize) * 4 > 128 {
                    cuda_device::ptx_asm!(
                        "prefetch.global.L2::evict_normal [%0];",
                        in("l") hv_p.add(((c_cnt as usize) - 1) * 4),
                    );
                }
            }
        } else if tid_u >= 128 && (meta_in >> 24) != 0 {
            let mut l_pf = l_u;
            cuda_device::ptx_asm!("", inout("+r") l_pf);
            let g_pf = l_pf - (l_pf >> 2);
            let r_pf = tid_u - 128; // 0..128 -> 1 thread per row of `S[h]` `[128, 128]`
            let s_pf = lcx
                .ap_row::<u16>(W_STATE, g_pf, (STATE_SLICE * 2) as u64)
                .add((h * HEAD_STRIDE as u32 + r_pf * GDN_HEAD_DIM as u32) as usize)
                as *const u8;
            cuda_device::ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") s_pf);
            cuda_device::ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") s_pf.add(128));
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    // 2. Inline 2-bar parallel 8-warp Q/K/V `conv1d + SiLU + L2` (0 hist mutation; publishes
    //    `VGDN_CONV_BASE` once per Q/K head on leader CTA and per disjoint V channel on all CTAs).
    {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let row0 = lcx.a64(W_T0) as u32;
        let w_treal = lcx.a64(W_TREAL) as u32;
        let live_rows = if aux_lr_u > 0 && aux_lr_u < w_treal {
            aux_lr_u
        } else {
            w_treal
        };
        let qkv_stride = lcx.a64(super::fused::VGDN_QKV_STRIDE);
        let conv_stride = lcx.a64(super::fused::VGDN_CONV_STRIDE);
        let l2_pol = fcs_l2_policy_evict_normal();
        let w_conv = super::arg_u64(
            wt_u,
            l_loc as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
        ) as *const u8;
        let hist_layer =
            (super::arg_u64(args_u, PW_CONV_HIST) as *const f32).add(g_u as usize * CONV_HIST_STRIDE);
        let cur_g = lcx.ap_row::<f32>(PW_CONV_CUR, g_u, qkv_stride * 4) as *const f32;
        let conv_out = lcx.ap_row::<f32>(PW_CONV_OUT, g_u, conv_stride * 4);
        let publish_qk = c0 == 0 && (h % (GQA as u32)) == 0;
        let tree2_on = live_rows <= super::fused::VERIFY_W
            && lcx.a64(B_ROW_META_PTR) == 0
            && (lcx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0;
        let plan_sh = lcx.sh_f32(VFCS_SH_TREE_PLAN) as *mut u32;
        if tree2_on {
            if tid_u == 0 {
                build_gdn_tree2_plan(plan_sh, lcx.a64(TREE2_POS_DELTAS), live_rows);
            }
            lcx.sync_n(BLOCK as u32);
        }

        // 2a. All 256 threads compute raw conv+SiLU across `0..live_rows` for Q (`tid < 128`) & K (`tid >= 128`).
        let is_k = tid_u >= GDN_HEAD_DIM as u32;
        let ltid = tid_u & 127;
        let ch_qk =
            (if is_k { QK_STRIDE as u32 } else { 0u32 } + h_qk * GDN_HEAD_DIM as u32 + ltid)
                as usize;
        let w4 = fcs_ld_nc_l1el_l2hint_u64(w_conv.add(ch_qk * 8), l2_pol);
        let w0 = super::fused_st_gdn_conv::bf16_tap(w4, 0);
        let w1 = super::fused_st_gdn_conv::bf16_tap(w4, 1);
        let w2 = super::fused_st_gdn_conv::bf16_tap(w4, 2);
        let w3 = super::fused_st_gdn_conv::bf16_tap(w4, 3);
        let h0_p = hist_layer.add(ch_qk);
        let mut h0 = fcs_ld_l1el_l2hint_f32(h0_p, l2_pol);
        let mut h1 = fcs_ld_l1el_l2hint_f32(h0_p.add(QKV_STRIDE), l2_pol);
        let mut h2 = fcs_ld_l1el_l2hint_f32(h0_p.add(2 * QKV_STRIDE), l2_pol);

        let sq_sh = lcx.sh_f32(VFCS_SH_SQ);
        let mut y0 = 0.0f32;
        let mut y1 = 0.0f32;
        let mut y2 = 0.0f32;
        let mut y3 = 0.0f32;
        let mut y4 = 0.0f32;
        let mut y5 = 0.0f32;
        let mut y6 = 0.0f32;
        let mut y7 = 0.0f32;

        if tree2_on {
            macro_rules! conv_qk_tree2_tok {
                ($t:expr, $y:ident) => {{
                    if ($t as u32) < live_rows {
                        let pre = *plan_sh.add($t);
                        let i0 = pre & 0xF;
                        let i1 = (pre >> 4) & 0xF;
                        let i2 = (pre >> 8) & 0xF;
                        let v0 = if i0 == 0 {
                            h0
                        } else if i0 == 1 {
                            h1
                        } else if i0 == 2 {
                            h2
                        } else {
                            *cur_g.add(((row0 + i0 - 3) as usize) * QKV_STRIDE + ch_qk)
                        };
                        let v1 = if i1 == 0 {
                            h0
                        } else if i1 == 1 {
                            h1
                        } else if i1 == 2 {
                            h2
                        } else {
                            *cur_g.add(((row0 + i1 - 3) as usize) * QKV_STRIDE + ch_qk)
                        };
                        let v2 = if i2 == 0 {
                            h0
                        } else if i2 == 1 {
                            h1
                        } else if i2 == 2 {
                            h2
                        } else {
                            *cur_g.add(((row0 + i2 - 3) as usize) * QKV_STRIDE + ch_qk)
                        };
                        let x = *cur_g.add((row0 as usize + $t) * QKV_STRIDE + ch_qk);
                        let mut acc = 0.0f32;
                        acc += w0 * v0;
                        acc += w1 * v1;
                        acc += w2 * v2;
                        acc += w3 * x;
                        $y = acc * sigmoid(acc);
                    }
                    *sq_sh.add($t * BLOCK + tid_u as usize) = $y * $y;
                }};
            }
            conv_qk_tree2_tok!(0, y0);
            conv_qk_tree2_tok!(1, y1);
            conv_qk_tree2_tok!(2, y2);
            conv_qk_tree2_tok!(3, y3);
            if live_rows > 4 {
                conv_qk_tree2_tok!(4, y4);
                conv_qk_tree2_tok!(5, y5);
                conv_qk_tree2_tok!(6, y6);
                conv_qk_tree2_tok!(7, y7);
            }
        } else {
            macro_rules! conv_qk_tok {
                ($t:expr, $y:ident, $shift:tt) => {{
                    if ($t as u32) < live_rows {
                        let x = *cur_g.add((row0 as usize + $t) * QKV_STRIDE + ch_qk);
                        let mut acc = 0.0f32;
                        acc += w0 * h0;
                        acc += w1 * h1;
                        acc += w2 * h2;
                        acc += w3 * x;
                        $y = acc * sigmoid(acc);
                        conv_qk_tok!(@shift $shift, x);
                    }
                    *sq_sh.add($t * BLOCK + tid_u as usize) = $y * $y;
                }};
                (@shift shift, $x:ident) => {
                    h0 = h1;
                    h1 = h2;
                    h2 = $x;
                };
                (@shift keep, $x:ident) => {};
            }
            conv_qk_tok!(0, y0, shift);
            conv_qk_tok!(1, y1, shift);
            conv_qk_tok!(2, y2, shift);
            conv_qk_tok!(3, y3, shift);
            if live_rows > 4 {
                conv_qk_tok!(4, y4, shift);
                conv_qk_tok!(5, y5, shift);
                conv_qk_tok!(6, y6, shift);
                conv_qk_tok!(7, y7, keep);
            }
        }

        // 2d (overlapped BEFORE Bar 2a!): 8-warp parallel V-channel conv + SiLU -> `VFCS_SH_V` &
        // `conv_out`, upgraded to L1::evict_last `w_conv`/`hist_layer` (8x L1 hits across warps)
        // so `conv_out` V-stores overlap Bar 2a + 2b + Bar 2b + 2c!
        if lane < c_cnt && warp_id < live_rows {
            let ch_v = (2 * QK_STRIDE as u32 + h * GDN_HEAD_DIM as u32 + c0 + lane) as usize;
            let row_us = (row0 + warp_id) as usize;
            let w4_v = fcs_ld_nc_l1el_l2hint_u64(w_conv.add(ch_v * 8), l2_pol);
            let hv_p = hist_layer.add(ch_v);
            let (vh0, vh1, vh2) = if tree2_on {
                let pre = *plan_sh.add(warp_id as usize);
                let i0 = pre & 0xF;
                let i1 = (pre >> 4) & 0xF;
                let i2 = (pre >> 8) & 0xF;
                let a0 = if i0 < 3 {
                    fcs_ld_l1el_l2hint_f32(hv_p.add((i0 as usize) * QKV_STRIDE), l2_pol)
                } else {
                    *cur_g.add(((row0 + i0 - 3) as usize) * QKV_STRIDE + ch_v)
                };
                let a1 = if i1 < 3 {
                    fcs_ld_l1el_l2hint_f32(hv_p.add((i1 as usize) * QKV_STRIDE), l2_pol)
                } else {
                    *cur_g.add(((row0 + i1 - 3) as usize) * QKV_STRIDE + ch_v)
                };
                let a2 = if i2 < 3 {
                    fcs_ld_l1el_l2hint_f32(hv_p.add((i2 as usize) * QKV_STRIDE), l2_pol)
                } else {
                    *cur_g.add(((row0 + i2 - 3) as usize) * QKV_STRIDE + ch_v)
                };
                (a0, a1, a2)
            } else {
                let a0 = if warp_id < 3 {
                    fcs_ld_l1el_l2hint_f32(hv_p.add((warp_id as usize) * QKV_STRIDE), l2_pol)
                } else {
                    *cur_g.add(((row0 + warp_id - 3) as usize) * QKV_STRIDE + ch_v)
                };
                let a1 = if warp_id < 2 {
                    fcs_ld_l1el_l2hint_f32(hv_p.add(((warp_id + 1) as usize) * QKV_STRIDE), l2_pol)
                } else {
                    *cur_g.add(((row0 + warp_id - 2) as usize) * QKV_STRIDE + ch_v)
                };
                let a2 = if warp_id < 1 {
                    fcs_ld_l1el_l2hint_f32(hv_p.add(2 * QKV_STRIDE), l2_pol)
                } else {
                    *cur_g.add(((row0 + warp_id - 1) as usize) * QKV_STRIDE + ch_v)
                };
                (a0, a1, a2)
            };
            let xv = *cur_g.add(row_us * QKV_STRIDE + ch_v);
            let mut acc = 0.0f32;
            acc += super::fused_st_gdn_conv::bf16_tap(w4_v, 0) * vh0;
            acc += super::fused_st_gdn_conv::bf16_tap(w4_v, 1) * vh1;
            acc += super::fused_st_gdn_conv::bf16_tap(w4_v, 2) * vh2;
            acc += super::fused_st_gdn_conv::bf16_tap(w4_v, 3) * xv;
            let y = acc * sigmoid(acc);
            *lcx.sh_f32(VFCS_SH_V).add((warp_id * 24 + lane) as usize) = y;
            *conv_out.add(row_us * QKV_STRIDE + ch_v) = y;
        }
        // Stage `decay[0..live_rows]` & `beta[0..live_rows]` into `VFCS_SH_GB[0..16)` once
        // (kills `decay`/`beta` global loads & 4 pointer GPRs inside `while tt < live_rows`).
        if tid_u < live_rows {
            let stat_stride = lcx.a64(super::fused::VGDN_STAT_STRIDE);
            let decay = lcx.ap_row::<f32>(W_DECAY, g_u, stat_stride * 4) as *const f32;
            let beta = lcx.ap_row::<f32>(W_BETA, g_u, stat_stride * 4) as *const f32;
            let r_gb = (row0 + tid_u) as usize * DECAY_STRIDE + h as usize;
            let gb_sh = lcx.sh_f32(VFCS_SH_GB);
            *gb_sh.add(tid_u as usize) = *decay.add(r_gb);
            *gb_sh.add(8 + tid_u as usize) = *beta.add(r_gb);
        }
        lcx.sync_n(BLOCK as u32);

        // 2b. All 8 warps reduce Q & K L2 norms for all `live_rows <= 8` in parallel (exact `st=64..1`).
        if warp_id < live_rows {
            let l = lane as usize;
            let ctrl = lcx.sh_f32(VFCS_SH_CTRL);
            let ss_q = sq_sh.add((warp_id as usize) * BLOCK);
            let mut vq =
                (*ss_q.add(l) + *ss_q.add(l + 64)) + (*ss_q.add(l + 32) + *ss_q.add(l + 96));
            vq += warp::shuffle_down_f32(vq, 16);
            vq += warp::shuffle_down_f32(vq, 8);
            vq += warp::shuffle_down_f32(vq, 4);
            vq += warp::shuffle_down_f32(vq, 2);
            vq += warp::shuffle_down_f32(vq, 1);
            if lane == 0 {
                *ctrl.add(warp_id as usize) = 1.0f32 / (vq + 1e-6f32).sqrt();
            }

            let ss_k = ss_q.add(GDN_HEAD_DIM);
            let mut vk =
                (*ss_k.add(l) + *ss_k.add(l + 64)) + (*ss_k.add(l + 32) + *ss_k.add(l + 96));
            vk += warp::shuffle_down_f32(vk, 16);
            vk += warp::shuffle_down_f32(vk, 8);
            vk += warp::shuffle_down_f32(vk, 4);
            vk += warp::shuffle_down_f32(vk, 2);
            vk += warp::shuffle_down_f32(vk, 1);
            if lane == 0 {
                *ctrl.add(8 + warp_id as usize) = 1.0f32 / (vk + 1e-6f32).sqrt();
            }
        }
        lcx.sync_n(BLOCK as u32);

        // 2c. Store L2-normalized Q/K into SMEM (and `conv_out` on unique `publish_qk` leader).
        let qk_dst_sh = lcx.sh_f32(if is_k { VFCS_SH_K } else { VFCS_SH_Q });
        let ctrl_sc = lcx.sh_f32(VFCS_SH_CTRL).add(if is_k { 8 } else { 0 });
        macro_rules! emit_qk_tok {
            ($t:expr, $y:ident) => {{
                let val = if ($t as u32) < live_rows {
                    $y * *ctrl_sc.add($t)
                } else {
                    0.0f32
                };
                if ($t as u32) < live_rows {
                    *qk_dst_sh.add($t * GDN_HEAD_DIM + ltid as usize) = val;
                }
                if publish_qk {
                    *conv_out.add((row0 as usize + $t) * QKV_STRIDE + ch_qk) = val;
                }
            }};
        }
        emit_qk_tok!(0, y0);
        emit_qk_tok!(1, y1);
        emit_qk_tok!(2, y2);
        emit_qk_tok!(3, y3);
        if live_rows > 4 {
            emit_qk_tok!(4, y4);
            emit_qk_tok!(5, y5);
            emit_qk_tok!(6, y6);
            emit_qk_tok!(7, y7);
        }
        // Overlap Phase-3 `out_proj` (`15.73 MB` MXFP8) L2 prefetch with the upcoming 4-token
        // recurrence (`while tt < live_rows`, ~4-5 us of idle GDDR7 bus; +0 GPRs in recurrence!).
        if S7_F3 && (tid_u & 3) == 0 && !super::fused::verify_simt_0ulp(args_u) {
            let w_out = super::arg_u64(
                wt_u,
                l_loc as usize * super::MG_W_STRIDE + super::MG_W_GDN_OUT,
            ) as *const u8;
            if !w_out.is_null() {
                const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
                let h_half = bx_u / HALF_CTAS;
                let lx = bx_u - h_half * HALF_CTAS;
                let r_s = (lx * 2560) / HALF_CTAS;
                let n_rows = ((lx + 1) * 2560) / HALF_CTAS - r_s;
                let rr = lane >> 2;
                let w_r0 = w_out.add(
                    ((r_s + rr) as usize) * 6144
                        + (h_half as usize) * 3072
                        + ((warp_id as usize) << 7),
                );
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0);
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0.add(1024));
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0.add(2048));
                if rr + 8 < n_rows {
                    let w_r1 = w_r0.add(8 * 6144);
                    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r1);
                    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r1.add(1024));
                    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r1.add(2048));
                }
                if warp_id < 2 {
                    let w_out_s = super::arg_u64(
                        wt_u,
                        l_loc as usize * super::MG_W_STRIDE + super::MG_W_GDN_OUT_S,
                    ) as *const u8;
                    if !w_out_s.is_null() {
                        let sc_off =
                            (h_half as usize) * 96 + if warp_id == 0 { 0usize } else { 92usize };
                        cuda_device::ptx_asm!(
                            "prefetch.global.L2 [%0];",
                            in("l") w_out_s.add(((r_s + rr) as usize) * 192 + sc_off),
                        );
                        if rr + 8 < n_rows {
                            cuda_device::ptx_asm!(
                                "prefetch.global.L2 [%0];",
                                in("l") w_out_s.add(((r_s + rr + 8) as usize) * 192 + sc_off),
                            );
                        }
                    }
                }
            }
        }
        lcx.sync_n(BLOCK as u32);
    }

    // 2.5 Wave-9 Rank 1 Deferred Accepted-Prefix GDN Replay:
    //     When `VGDN_PENDING_CTRL` holds `p_steps` (`1..=8`) committed rows from the previous
    //     verify round's `[k, v, decay, beta]` scratch bank, replay them onto `(s0..s7, e0..e3)`
    //     in FP32 registers and store the updated BF16 state ONCE back to `sess[si].gdn`,
    //     eliminating the post-accept `run_commit_accepted` state re-read/re-write pass!
    {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let pctrl_u = lcx.a64(super::fused::VGDN_PENDING_CTRL);
        if pctrl_u != 0 {
            let pctrl = pctrl_u as *const u64;
            let meta0: u64;
            cuda_device::ptx_asm!("ld.global.u64 %0, [%1];", out("=l") meta0, in("l") pctrl);
            let p_steps = meta0 as u32;
            if p_steps > 0 {
                if p_steps > super::fused::VERIFY_ROWS_MAX {
                    cuda_device::ptx_asm!("trap;");
                }
                let win_nibbles = (meta0 >> 32) as u32;
                let p_conv_stride = *pctrl.add(4);
                let p_stat_stride = *pctrl.add(5);
                let p_conv_g = (*pctrl.add(1) as *const f32).add((g_u as usize) * (p_conv_stride as usize));
                let p_decay_g = (*pctrl.add(2) as *const f32).add((g_u as usize) * (p_stat_stride as usize));
                let p_beta_g = (*pctrl.add(3) as *const f32).add((g_u as usize) * (p_stat_stride as usize));
                let kh_base = p_conv_g.add(QK_STRIDE + ((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
                let vh_base = p_conv_g.add(2 * QK_STRIDE + (h * GDN_HEAD_DIM as u32 + c0) as usize);
                let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(VFCS_SH_SQ) as *const u8);
                let mut pt = 0u32;
                while pt < p_steps {
                    let t_row = ((win_nibbles >> (pt * 4)) & 0x7) as usize;
                    let k_r = *kh_base.add(t_row * QKV_STRIDE + r as usize);
                    let g_p = *p_decay_g.add(t_row * DECAY_STRIDE + h as usize);
                    let b_p = *p_beta_g.add(t_row * DECAY_STRIDE + h as usize);
                    let slot_off_w = if (pt & 1) == 0 {
                        0u32
                    } else {
                        VFCS_SH_SQ_PONG_OFF as u32
                    };

                    {
                        let mut kv0 = mul_nc_f32(s0, k_r);
                        let mut kv1 = mul_nc_f32(s1, k_r);
                        let mut kv2 = mul_nc_f32(s2, k_r);
                        let mut kv3 = mul_nc_f32(s3, k_r);
                        let mut kv4 = mul_nc_f32(s4, k_r);
                        let mut kv5 = mul_nc_f32(s5, k_r);
                        let mut kv6 = mul_nc_f32(s6, k_r);
                        let mut kv7 = mul_nc_f32(s7, k_r);
                        macro_rules! pxor8_kv {
                            ($mask:expr) => {{
                                kv0 += warp::shuffle_xor_f32(kv0, $mask);
                                kv1 += warp::shuffle_xor_f32(kv1, $mask);
                                kv2 += warp::shuffle_xor_f32(kv2, $mask);
                                kv3 += warp::shuffle_xor_f32(kv3, $mask);
                                kv4 += warp::shuffle_xor_f32(kv4, $mask);
                                kv5 += warp::shuffle_xor_f32(kv5, $mask);
                                kv6 += warp::shuffle_xor_f32(kv6, $mask);
                                kv7 += warp::shuffle_xor_f32(kv7, $mask);
                            }};
                        }
                        pxor8_kv!(16);
                        pxor8_kv!(8);
                        pxor8_kv!(4);
                        pxor8_kv!(2);
                        if lane < 2 {
                            let off_s = sm_s + (slot_off_w + warp_id * 24 + half * 8) * 4;
                            super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                            super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
                        }
                    }
                    if has_extra8 {
                        let mut ekv0 = mul_nc_f32(e0, k_r);
                        let mut ekv1 = mul_nc_f32(e1, k_r);
                        let mut ekv2 = mul_nc_f32(e2, k_r);
                        let mut ekv3 = mul_nc_f32(e3, k_r);
                        macro_rules! pxor4_kv {
                            ($mask:expr) => {{
                                ekv0 += warp::shuffle_xor_f32(ekv0, $mask);
                                ekv1 += warp::shuffle_xor_f32(ekv1, $mask);
                                ekv2 += warp::shuffle_xor_f32(ekv2, $mask);
                                ekv3 += warp::shuffle_xor_f32(ekv3, $mask);
                            }};
                        }
                        pxor4_kv!(16);
                        pxor4_kv!(8);
                        pxor4_kv!(4);
                        pxor4_kv!(2);
                        if lane < 2 {
                            let off_s = sm_s + (slot_off_w + warp_id * 24 + 16 + half * 4) * 4;
                            super::sts_v4_f32_s(off_s, ekv0, ekv1, ekv2, ekv3);
                        }
                    }
                    lcx.sync_n(BLOCK as u32);

                    let delta_lane = if lane < c_cnt {
                        let red_kv = lcx
                            .sh_f32(VFCS_SH_SQ + slot_off_w as usize)
                            .add(lane as usize);
                        let mut t = 0.0f32;
                        t += *red_kv;
                        t += *red_kv.add(24);
                        t += *red_kv.add(48);
                        t += *red_kv.add(72);
                        t += *red_kv.add(96);
                        t += *red_kv.add(120);
                        t += *red_kv.add(144);
                        t += *red_kv.add(168);
                        let v_col = *vh_base.add(t_row * QKV_STRIDE + lane as usize);
                        (v_col - g_p * t) * b_p
                    } else {
                        0.0f32
                    };

                    let d_base = half << 3;
                    let d0 = gdn_shfl_idx_f32(delta_lane, d_base);
                    let d1 = gdn_shfl_idx_f32(delta_lane, d_base + 1);
                    let d2 = gdn_shfl_idx_f32(delta_lane, d_base + 2);
                    let d3 = gdn_shfl_idx_f32(delta_lane, d_base + 3);
                    s0 = s_update_rn_f32(s0, g_p, k_r, d0);
                    s1 = s_update_rn_f32(s1, g_p, k_r, d1);
                    s2 = s_update_rn_f32(s2, g_p, k_r, d2);
                    s3 = s_update_rn_f32(s3, g_p, k_r, d3);
                    let d4 = gdn_shfl_idx_f32(delta_lane, d_base + 4);
                    let d5 = gdn_shfl_idx_f32(delta_lane, d_base + 5);
                    let d6 = gdn_shfl_idx_f32(delta_lane, d_base + 6);
                    let d7 = gdn_shfl_idx_f32(delta_lane, d_base + 7);
                    s4 = s_update_rn_f32(s4, g_p, k_r, d4);
                    s5 = s_update_rn_f32(s5, g_p, k_r, d5);
                    s6 = s_update_rn_f32(s6, g_p, k_r, d6);
                    s7 = s_update_rn_f32(s7, g_p, k_r, d7);
                    if has_extra8 {
                        let ed_base = 16 + (half << 2);
                        let ed0 = gdn_shfl_idx_f32(delta_lane, ed_base);
                        let ed1 = gdn_shfl_idx_f32(delta_lane, ed_base + 1);
                        let ed2 = gdn_shfl_idx_f32(delta_lane, ed_base + 2);
                        let ed3 = gdn_shfl_idx_f32(delta_lane, ed_base + 3);
                        e0 = s_update_rn_f32(e0, g_p, k_r, ed0);
                        e1 = s_update_rn_f32(e1, g_p, k_r, ed1);
                        e2 = s_update_rn_f32(e2, g_p, k_r, ed2);
                        e3 = s_update_rn_f32(e3, g_p, k_r, ed3);
                    }
                    pt += 1;
                }
                lcx.sync_n(BLOCK as u32);

                let s_row = lcx
                    .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
                    .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
                (s0, s1, s2, s3, s4, s5, s6, s7) = st_na_v8_f32_as_bf16_round(
                    s_row.add(c_lane as usize),
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                );
                if has_extra8 {
                    (e0, e1, e2, e3) = st_cs_v4_f32_as_bf16_round(
                        s_row.add((c0 + 16 + (half << 2)) as usize),
                        e0,
                        e1,
                        e2,
                        e3,
                    );
                }
            }
        }
    }

    // 3. Stage-7E 2-bar/row multi-row (`0..live_rows`) delta-rule recurrence + deferred 8-warp
    //    parallel output reduction (`1,152 -> 612` CTA bars/pass = `-540` CTA bars, `+0 B` SMEM
    //    reusing `VFCS_SH_O_ALL[256..1792)` inside dead `VFCS_SH_SQ[0..2048)`, strict `0`-ULP exact).
    {
        let mut l_loc = l_u;
        cuda_device::ptx_asm!("", inout("+r") l_loc);
        let g_u = l_loc - (l_loc >> 2);
        let row0 = lcx.a64(W_T0) as u32;
        let w_treal = lcx.a64(W_TREAL) as u32;
        let live_rows = if aux_lr_u > 0 && aux_lr_u < w_treal {
            aux_lr_u
        } else {
            w_treal
        };
        let out_base = lcx.ap::<f32>(W_OUT);
        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(VFCS_SH_SQ) as *const u8);
        let sm_o_all_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(VFCS_SH_O_ALL) as *const u8);
        let gb_sh = lcx.sh_f32(VFCS_SH_GB);
        let tree2_on = live_rows <= super::fused::VERIFY_W
            && lcx.a64(B_ROW_META_PTR) == 0
            && (lcx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0;

        let mut step = 0u32;
        while step < live_rows {
            let slot_off_w = if (step & 1) == 0 {
                0u32
            } else {
                VFCS_SH_SQ_PONG_OFF as u32
            };
            let cmd = if tree2_on {
                *(lcx.sh_f32(VFCS_SH_TREE_PLAN) as *const u32).add(8 + step as usize)
            } else {
                step
            };
            let tt = cmd & 0xF;
            if tree2_on {
                let load_slot = (cmd >> 4) & 3;
                if load_slot != 0 {
                    let ext_s = shared::cvta_generic_to_shared_u32(lcx.sh_ext_f32(0) as *const u8);
                    let slot_s = ext_s + ((load_slot - 1) * (3 * 1024) + tid_u * 4) * 4;
                    let (a0, a1, a2, a3) = super::lds_v4_f32_s(slot_s);
                    let (a4, a5, a6, a7) = super::lds_v4_f32_s(slot_s + 1024 * 4);
                    s0 = a0;
                    s1 = a1;
                    s2 = a2;
                    s3 = a3;
                    s4 = a4;
                    s5 = a5;
                    s6 = a6;
                    s7 = a7;
                    if has_extra8 {
                        let (b0, b1, b2, b3) = super::lds_v4_f32_s(slot_s + 2048 * 4);
                        e0 = b0;
                        e1 = b1;
                        e2 = b2;
                        e3 = b3;
                    }
                }
            }
            let k_r = *lcx.sh_f32(VFCS_SH_K).add((tt * 128 + r) as usize);
            let q_r = *lcx.sh_f32(VFCS_SH_Q).add((tt * 128 + r) as usize);
            let g = *gb_sh.add(tt as usize);
            let b = *gb_sh.add(8 + tt as usize);

            {
                let mut kv0 = mul_nc_f32(s0, k_r);
                let mut kv1 = mul_nc_f32(s1, k_r);
                let mut kv2 = mul_nc_f32(s2, k_r);
                let mut kv3 = mul_nc_f32(s3, k_r);
                let mut kv4 = mul_nc_f32(s4, k_r);
                let mut kv5 = mul_nc_f32(s5, k_r);
                let mut kv6 = mul_nc_f32(s6, k_r);
                let mut kv7 = mul_nc_f32(s7, k_r);
                macro_rules! vxor8_kv {
                    ($mask:expr) => {{
                        kv0 += warp::shuffle_xor_f32(kv0, $mask);
                        kv1 += warp::shuffle_xor_f32(kv1, $mask);
                        kv2 += warp::shuffle_xor_f32(kv2, $mask);
                        kv3 += warp::shuffle_xor_f32(kv3, $mask);
                        kv4 += warp::shuffle_xor_f32(kv4, $mask);
                        kv5 += warp::shuffle_xor_f32(kv5, $mask);
                        kv6 += warp::shuffle_xor_f32(kv6, $mask);
                        kv7 += warp::shuffle_xor_f32(kv7, $mask);
                    }};
                }
                vxor8_kv!(16);
                vxor8_kv!(8);
                vxor8_kv!(4);
                vxor8_kv!(2);
                        if lane < 2 {
                            let off_s = sm_s + (slot_off_w + warp_id * 24 + half * 8) * 4;
                            super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                            super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
                        }
                    }
                    if has_extra8 {
                        let mut ekv0 = mul_nc_f32(e0, k_r);
                        let mut ekv1 = mul_nc_f32(e1, k_r);
                        let mut ekv2 = mul_nc_f32(e2, k_r);
                        let mut ekv3 = mul_nc_f32(e3, k_r);
                        macro_rules! vxor4_kv {
                            ($mask:expr) => {{
                                ekv0 += warp::shuffle_xor_f32(ekv0, $mask);
                                ekv1 += warp::shuffle_xor_f32(ekv1, $mask);
                                ekv2 += warp::shuffle_xor_f32(ekv2, $mask);
                                ekv3 += warp::shuffle_xor_f32(ekv3, $mask);
                            }};
                        }
                        vxor4_kv!(16);
                        vxor4_kv!(8);
                        vxor4_kv!(4);
                        vxor4_kv!(2);
                        if lane < 2 {
                            let off_s = sm_s + (slot_off_w + warp_id * 24 + 16 + half * 4) * 4;
                            super::sts_v4_f32_s(off_s, ekv0, ekv1, ekv2, ekv3);
                        }
                    }
                    // Ping-pong 1-bar recurrence: RAW on active `SM_KV[slot_off_w..+192)`.
                    lcx.sync_n(BLOCK as u32);

                    let delta_lane = if lane < c_cnt {
                        let red_kv = lcx
                            .sh_f32(VFCS_SH_SQ + slot_off_w as usize)
                            .add(lane as usize);
                        let r0 = *red_kv;
                        let r1 = *red_kv.add(24);
                        let r2 = *red_kv.add(48);
                        let r3 = *red_kv.add(72);
                        let r4 = *red_kv.add(96);
                        let r5 = *red_kv.add(120);
                        let r6 = *red_kv.add(144);
                        let r7 = *red_kv.add(168);
                        let v_col = *lcx.sh_f32(VFCS_SH_V).add((tt * 24 + lane) as usize);
                        let mut t = 0.0f32;
                        t += r0;
                        t += r1;
                        t += r2;
                        t += r3;
                        t += r4;
                        t += r5;
                        t += r6;
                        t += r7;
                        (v_col - g * t) * b
                    } else {
                        0.0f32
                    };

                    {
                        let d_base = half << 3;
                        let d0 = gdn_shfl_idx_f32(delta_lane, d_base);
                        let d1 = gdn_shfl_idx_f32(delta_lane, d_base + 1);
                        let d2 = gdn_shfl_idx_f32(delta_lane, d_base + 2);
                        let d3 = gdn_shfl_idx_f32(delta_lane, d_base + 3);
                        s0 = s_update_rn_f32(s0, g, k_r, d0);
                        s1 = s_update_rn_f32(s1, g, k_r, d1);
                        s2 = s_update_rn_f32(s2, g, k_r, d2);
                        s3 = s_update_rn_f32(s3, g, k_r, d3);
                        let d4 = gdn_shfl_idx_f32(delta_lane, d_base + 4);
                        let d5 = gdn_shfl_idx_f32(delta_lane, d_base + 5);
                        let d6 = gdn_shfl_idx_f32(delta_lane, d_base + 6);
                        let d7 = gdn_shfl_idx_f32(delta_lane, d_base + 7);
                        s4 = s_update_rn_f32(s4, g, k_r, d4);
                        s5 = s_update_rn_f32(s5, g, k_r, d5);
                        s6 = s_update_rn_f32(s6, g, k_r, d6);
                        s7 = s_update_rn_f32(s7, g, k_r, d7);
                    }
                    if has_extra8 {
                        let ed_base = 16 + (half << 2);
                        let ed0 = gdn_shfl_idx_f32(delta_lane, ed_base);
                        let ed1 = gdn_shfl_idx_f32(delta_lane, ed_base + 1);
                        let ed2 = gdn_shfl_idx_f32(delta_lane, ed_base + 2);
                        let ed3 = gdn_shfl_idx_f32(delta_lane, ed_base + 3);
                        e0 = s_update_rn_f32(e0, g, k_r, ed0);
                        e1 = s_update_rn_f32(e1, g, k_r, ed1);
                        e2 = s_update_rn_f32(e2, g, k_r, ed2);
                        e3 = s_update_rn_f32(e3, g, k_r, ed3);
                    }
            if tree2_on {
                let save_slot = (cmd >> 8) & 3;
                if save_slot != 0 {
                    let ext_s = shared::cvta_generic_to_shared_u32(lcx.sh_ext_f32(0) as *const u8);
                    let slot_s = ext_s + ((save_slot - 1) * (3 * 1024) + tid_u * 4) * 4;
                    super::sts_v4_f32_s(slot_s, s0, s1, s2, s3);
                    super::sts_v4_f32_s(slot_s + 1024 * 4, s4, s5, s6, s7);
                    if has_extra8 {
                        super::sts_v4_f32_s(slot_s + 2048 * 4, e0, e1, e2, e3);
                    }
                }
            }

            // Write warp partials for row `tt` into disjoint `VFCS_SH_O_ALL[tt * 192 .. +192)` ->
            // ZERO `bar 3` and ZERO `bar 4` inside `while step < live_rows`!
            let o_row_s = sm_o_all_s + (tt * 192) * 4;
            {
                let mut o0 = mul_nc_f32(s0, q_r);
                let mut o1 = mul_nc_f32(s1, q_r);
                let mut o2 = mul_nc_f32(s2, q_r);
                let mut o3 = mul_nc_f32(s3, q_r);
                let mut o4 = mul_nc_f32(s4, q_r);
                let mut o5 = mul_nc_f32(s5, q_r);
                let mut o6 = mul_nc_f32(s6, q_r);
                let mut o7 = mul_nc_f32(s7, q_r);
                macro_rules! vxor8_o {
                    ($mask:expr) => {{
                        o0 += warp::shuffle_xor_f32(o0, $mask);
                        o1 += warp::shuffle_xor_f32(o1, $mask);
                        o2 += warp::shuffle_xor_f32(o2, $mask);
                        o3 += warp::shuffle_xor_f32(o3, $mask);
                        o4 += warp::shuffle_xor_f32(o4, $mask);
                        o5 += warp::shuffle_xor_f32(o5, $mask);
                        o6 += warp::shuffle_xor_f32(o6, $mask);
                        o7 += warp::shuffle_xor_f32(o7, $mask);
                    }};
                }
                vxor8_o!(16);
                vxor8_o!(8);
                vxor8_o!(4);
                vxor8_o!(2);
                if lane < 2 {
                    let off_s = o_row_s + (warp_id * 24 + half * 8) * 4;
                    super::sts_v4_f32_s(off_s, o0, o1, o2, o3);
                    super::sts_v4_f32_s(off_s + 16, o4, o5, o6, o7);
                }
            }
            if has_extra8 {
                let mut eo0 = mul_nc_f32(e0, q_r);
                let mut eo1 = mul_nc_f32(e1, q_r);
                let mut eo2 = mul_nc_f32(e2, q_r);
                let mut eo3 = mul_nc_f32(e3, q_r);
                macro_rules! vxor4_o {
                    ($mask:expr) => {{
                        eo0 += warp::shuffle_xor_f32(eo0, $mask);
                        eo1 += warp::shuffle_xor_f32(eo1, $mask);
                        eo2 += warp::shuffle_xor_f32(eo2, $mask);
                        eo3 += warp::shuffle_xor_f32(eo3, $mask);
                    }};
                }
                vxor4_o!(16);
                vxor4_o!(8);
                vxor4_o!(4);
                vxor4_o!(2);
                if lane < 2 {
                    let off_s = o_row_s + (warp_id * 24 + 16 + half * 4) * 4;
                    super::sts_v4_f32_s(off_s, eo0, eo1, eo2, eo3);
                }
            }
            step += 1;
        }

        // Defensive non-verify writeback (always skipped in verify where `VGDN_SKIP_WRITE != 0`).
        if lcx.a64(super::fused::VGDN_SKIP_WRITE) == 0 {
            let s_row = lcx
                .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
                .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
            st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);
            if has_extra8 {
                st_cs_v4_f32_as_bf16(s_row.add((c0 + 16 + (half << 2)) as usize), e0, e1, e2, e3);
            }
        }

        // ONE closing sync + all 8 warps reduce `0..live_rows` and zero pad rows `live_rows..8`
        // in parallel (`8x` faster output reduction, exact `w_i = 0..8` sum order -> `0`-ULP exact).
        lcx.sync_n(BLOCK as u32);
        if lane < c_cnt {
            let row = (row0 + warp_id) as usize;
            let dst = out_base.add(row * V_STRIDE + (h * GDN_HEAD_DIM as u32 + c0 + lane) as usize);
            if warp_id < live_rows {
                let red_o = lcx
                    .sh_f32(VFCS_SH_O_ALL + (warp_id as usize) * 192)
                    .add(lane as usize);
                let r0 = *red_o;
                let r1 = *red_o.add(24);
                let r2 = *red_o.add(48);
                let r3 = *red_o.add(72);
                let r4 = *red_o.add(96);
                let r5 = *red_o.add(120);
                let r6 = *red_o.add(144);
                let r7 = *red_o.add(168);
                let mut t = 0.0f32;
                t += r0;
                t += r1;
                t += r2;
                t += r3;
                t += r4;
                t += r5;
                t += r6;
                t += r7;
                *dst = t * GDN_Q_SCALE;
            } else {
                *dst = 0.0f32;
            }
        }
    }

    // Fence: drop all 12 state registers + conv pointers before W_NCTR release & 8-warp RMSNorm.
    if S7_F3 {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") half_ctr_u,
            inout("+r") meta_in,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") aux_lr_u,
            clobber("memory"),
        );
    } else {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") aux_lr_u,
            clobber("memory"),
        );
    }

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let (h, _c0, c_cnt) = if S7_F3 {
            ((meta_in >> 16) & 0xFF, (meta_in >> 8) & 0xFF, meta_in & 0xFF)
        } else {
            fcs_map_cta(bx_u)
        };
        lcx.sync_n(BLOCK as u32);
        let ctrl = lcx.sh_f32(VFCS_SH_CTRL) as *mut u32;
        if tid_u == 0 {
            let nctr = lcx.ap::<u64>(W_NCTR);
            let lo_ptr = nctr.add(h as usize) as *mut u32;
            let inc = c_cnt >> 3; // 2 or 3, sums to 16 per head -> 0 mod 16 at exit
            let old_lo = atom_add_release_u32(lo_ptr, inc);
            *ctrl.add(16) = if ((old_lo + inc) & 15) == 0 { 1 } else { 0 };
        }
        lcx.sync_n(BLOCK as u32);
        if *ctrl.add(16) != 0 {
            // All-256-thread GPU acquire before parallel 8-warp RMSNorm on peer CTAs' `W_OUT` tiles.
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let w_tok = tid_u >> 5; // 0..8 -> one warp per verify token row!
            let l = (tid_u & 31) as usize;
            let row0 = lcx.a64(W_T0) as u32;
            let w_treal = lcx.a64(W_TREAL) as u32;
            let live_rows = if aux_lr_u > 0 && aux_lr_u < w_treal {
                aux_lr_u
            } else {
                w_treal
            };
            let row_off =
                ((row0 + w_tok) as usize) * V_STRIDE + (h * GDN_HEAD_DIM as u32) as usize;
            let out = lcx.ap::<f32>(W_OUT).add(row_off);
            if w_tok < live_rows {
                let o0 = *out.add(l);
                let o32 = *out.add(l + 32);
                let o64 = *out.add(l + 64);
                let o96 = *out.add(l + 96);
                let mut sq = dot2_nc_f32(o0, o0, o64, o64) + dot2_nc_f32(o32, o32, o96, o96);
                sq += warp::shuffle_xor_f32(sq, 16);
                sq += warp::shuffle_xor_f32(sq, 8);
                sq += warp::shuffle_xor_f32(sq, 4);
                sq += warp::shuffle_xor_f32(sq, 2);
                sq += warp::shuffle_xor_f32(sq, 1);
                let mean = sq.mul_add(1.0f32 / (GDN_HEAD_DIM as f32), GDN_NORM_EPS);
                let r0: f32;
                cuda_device::ptx_asm!("rsqrt.approx.f32 %0, %1;", out("=f") r0, in("f") mean);
                let half_m = mean * 0.5f32;
                let rms = r0.mul_add((-half_m).mul_add(r0 * r0, 0.5f32), r0);
                let mut l_loc = l_u;
                cuda_device::ptx_asm!("", inout("+r") l_loc);
                let g_u = l_loc - (l_loc >> 2);
                let l2_pol = fcs_l2_policy_evict_normal();
                let gtab = lcx.a64(W_GAMMA) as *const u64;
                let gamma = (*gtab.add(g_u as usize)) as *const f32;
                let z = lcx.ap::<f32>(W_Z).add(row_off);
                let g0 = fcs_ld_nc_l1el_l2hint_f32(gamma.add(l), l2_pol);
                let g1 = fcs_ld_nc_l1el_l2hint_f32(gamma.add(l + 32), l2_pol);
                let g2 = fcs_ld_nc_l1el_l2hint_f32(gamma.add(l + 64), l2_pol);
                let g3 = fcs_ld_nc_l1el_l2hint_f32(gamma.add(l + 96), l2_pol);
                let z0 = *z.add(l);
                let z1 = *z.add(l + 32);
                let z2 = *z.add(l + 64);
                let z3 = *z.add(l + 96);
                let (t0, t1, t2, t3): (f32, f32, f32, f32);
                cuda_device::ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t0, in("f") z0 * 0.5f32);
                cuda_device::ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t1, in("f") z1 * 0.5f32);
                cuda_device::ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t2, in("f") z2 * 0.5f32);
                cuda_device::ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t3, in("f") z3 * 0.5f32);
                *out.add(l) = o0 * rms * g0 * t0.mul_add(0.5f32, 0.5f32);
                *out.add(l + 32) = o32 * rms * g1 * t1.mul_add(0.5f32, 0.5f32);
                *out.add(l + 64) = o64 * rms * g2 * t2.mul_add(0.5f32, 0.5f32);
                *out.add(l + 96) = o96 * rms * g3 * t3.mul_add(0.5f32, 0.5f32);
            } else {
                *out.add(l) = 0.0f32;
                *out.add(l + 32) = 0.0f32;
                *out.add(l + 64) = 0.0f32;
                *out.add(l + 96) = 0.0f32;
            }
            if S7_F3 && half_ctr_u != 0 {
                lcx.sync_n(BLOCK as u32);
                if tid_u == 0 {
                    s7_red_release_gpu_add_u32(half_ctr_u as *mut u32, 1);
                }
            }
        }
    }
}

/// Stage-7C `S7C-F3` Verify Phase-2 entrypoint called by `fused_st_gdn_multi::run_s7c_f3_gdn_verify`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7c_f3_conv_step_verify_group(
    cx: &Ctx,
    l: u32,
    h_qk: u32,
    lcta: u32,
    grp_ctas: u32,
    grp_ctr: *const u32,
    grp_tgt: u32,
    half_ctr: *mut u32,
) {
    if (l & 3) == 3 || cx.is_barrier_walk() || cx.wt == 0 || cx.args == 0 {
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        let g_chk = l - (l >> 2);
        let hist = super::arg_u64(cx.args, PW_CONV_HIST);
        let cur = super::arg_u64(cx.args, PW_CONV_CUR);
        let conv_out = super::arg_u64(cx.args, PW_CONV_OUT);
        let w_conv = super::arg_u64(cx.wt, l as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV);
        if hist == 0
            || cur == 0
            || conv_out == 0
            || w_conv == 0
            || cx.a64(super::fused::VGDN_HIST_DEFER) == 0
            || pre_inputs_bad(cx, g_chk)
        {
            super::refuse_trap();
        }
    }
    const _: () = assert!(
        (1 * 64) / 24 - (0 * 64) / 24 == 2
            && (10 * 64) / 24 - (9 * 64) / 24 == 2
            && (19 * 64) / 24 - (18 * 64) / 24 == 2
            && (1 * 64) / 23 - (0 * 64) / 23 == 2
            && (10 * 64) / 23 - (9 * 64) / 23 == 2
            && (19 * 64) / 23 - (18 * 64) / 23 == 2,
        "S7C-F3 early head-leader S[h] prefetch CTAs (lcta 0/9/18) must be 2-tile CTAs"
    );
    let (h, c0, c_cnt) = fcs_map_cta_s7_f3(h_qk, lcta, grp_ctas);
    let is_head_pf: u32 = if lcta == 0 || lcta == 9 || lcta == 18 {
        1
    } else {
        0
    };
    let meta = (is_head_pf << 24) | (h << 16) | (c0 << 8) | c_cnt;
    gdn_conv_step_verify_unified_core::<true>(
        cx.wt,
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        l,
        (cx.aux & 0xF) as u32,
        meta,
        grp_ctr as u64,
        grp_tgt,
        half_ctr as u64,
    );
}

#[inline(always)]
unsafe fn dec_fused_conv_step_inputs_bad(cx: &Ctx, l_u: u32, g_u: u32) -> bool {
    if cx.dt == 0 || cx.wt == 0 || cx.args == 0 {
        return true;
    }
    let hist = super::arg_u64(cx.args, A_CONV_HIST);
    let cur = super::arg_u64(cx.dt, super::MG_D_QKV);
    let w_conv = super::arg_u64(
        cx.wt,
        l_u as usize * super::MG_W_STRIDE + super::MG_W_GDN_CONV,
    );
    if hist == 0 || cur == 0 || w_conv == 0 {
        return true;
    }
    dec_inputs_bad(cx, g_u)
}

/// Stage-3/4 F2 fused entrypoint (`gdn_conv + gdn_hist + gdn_l2 + gdn_step`) for `decode_round`.
#[inline(always)]
pub(crate) unsafe fn run_fused_conv_step(cx: &Ctx, l: u32) {
    if (l & 3) == 3 {
        return;
    }
    if cx.is_barrier_walk() || cx.dt == 0 || cx.wt == 0 {
        return;
    }
    let g_chk = l - (l >> 2);
    if dec_fused_conv_step_inputs_bad(cx, l, g_chk) {
        super::fused_st_gdn_conv::refuse_stamp_dec(cx);
        refuse_stamp_sid(cx, super::fused::S_GDN_STEP as usize);
        if cx.bx == 0 && cx.tid == 0 {
            let out_conv = super::arg_u64(cx.dt, super::MG_D_GDN_TMP) as *mut f32;
            if !out_conv.is_null() {
                *out_conv = f32::NAN;
            }
            let out_step = cx.ap::<f32>(A_OUT);
            if !out_step.is_null() {
                *out_step = f32::NAN;
            }
        }
        return;
    }

    let mut dt_u = cx.dt;
    let mut wt_u = cx.wt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );

    gdn_conv_step_unified(dt_u, wt_u, args_u, bx_u, tid_u, l_u);
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    if (l & 3) == 3 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    // For `(l & 3) != 3`, `l - (l >> 2) == l - if l >= 3 { (l + 1) / 4 } else { 0 }`;
    // recompute locally from already-live `l` inside `gdn_step_quarter_dec_single_wave`
    // so `g_u` never pins an extra GPR across phases (`0 B` spill in `fused_compose`).
    let g_chk = l - (l >> 2);
    if dec_inputs_bad(cx, g_chk) {
        refuse_stamp_sid(cx, super::fused::S_GDN_STEP as usize);
        let out = cx.ap::<f32>(A_OUT);
        if !out.is_null() && cx.bx == 0 && cx.tid == 0 {
            *out = f32::NAN;
        }
        return;
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // Concurrent 3-Quarter Single-Wave schedule (`768` tiles in `1.000` wave):
    //   - `360` CTAs run 2 quarters (`128T`: `q=0 -> bx`, `q=1 -> 376 + bx`)
    //   - `16` CTAs on 16 distinct SMs (`(bx & 1) == 0 && bx < 32`) run 3 quarters
    //     (`192T`: `q=0 -> bx`, `q=1 -> 376 + bx`, `q=2 -> 752 + (bx >> 1)`).
    let is_tri = (bx_u & 1) == 0 && bx_u < 32;
    let n_active: u32 = if is_tri { 192 } else { 128 };
    if tid_u >= n_active {
        return;
    }
    let q = tid_u >> 6;
    let ltid = tid_u & 63;
    let vb = if q == 0 {
        bx_u
    } else if q == 1 {
        FUSED_CTAS as u32 + bx_u
    } else {
        WAVE_TILES as u32 + (bx_u >> 1)
    };
    gdn_step_quarter_dec_single_wave(
        args_u,
        l,
        vb / STEP_COL_TILES as u32,
        vb % STEP_COL_TILES as u32,
        q,
        ltid,
        n_active,
    );
}

// ---- w-row prefill & Phase 2 Window 92 verify (`run_pre`) -------------------

#[inline(always)]
unsafe fn ld_v2_f32(p: *const f32) -> (f32, f32) {
    let (a, b): (f32, f32);
    cuda_device::ptx_asm!(
        "ld.global.v2.f32 {%0,%1}, [%2];",
        out("=f") a,
        out("=f") b,
        in("l") p,
    );
    (a, b)
}

#[inline(always)]
fn bf16x2_to_f32x2(packed: u32) -> (f32, f32) {
    (
        f32::from_bits((packed & 0xFFFF) << 16),
        f32::from_bits(packed & 0xFFFF_0000),
    )
}

#[inline(always)]
unsafe fn mma_m16n8k16_bf16(
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) -> (f32, f32, f32, f32) {
    cuda_device::ptx_asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
        inout("+f") d0,
        inout("+f") d1,
        inout("+f") d2,
        inout("+f") d3,
        in("r") a0,
        in("r") a1,
        in("r") a2,
        in("r") a3,
        in("r") b0,
        in("r") b1,
    );
    (d0, d1, d2, d3)
}

#[inline(always)]
unsafe fn f32_to_tf32(x: f32) -> u32 {
    let out: u32;
    cuda_device::ptx_asm!("cvt.rna.tf32.f32 %0, %1;", out("=r") out, in("f") x);
    out
}

#[inline(always)]
unsafe fn mma_m16n8k8_tf32(
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) -> (f32, f32, f32, f32) {
    cuda_device::ptx_asm!(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
        inout("+f") d0,
        inout("+f") d1,
        inout("+f") d2,
        inout("+f") d3,
        in("r") a0,
        in("r") a1,
        in("r") a2,
        in("r") a3,
        in("r") b0,
        in("r") b1,
    );
    (d0, d1, d2, d3)
}

/// 0-B SMEM XOR swizzle for BF16 matrices loaded via `ldmatrix.m8n8.{x2,x4}`:
///   * `stride_u16 == 16` (32 B/row = 8 banks/row): `col ^ (((row >> 2) & 1) << 3)`
///     stays strictly inside `0..16` (bijective, preserves 16 B chunks) and maps every 8
///     consecutive rows onto all 32 banks (0-way bank conflicts per 8-row `ldmatrix` half).
///   * `stride_u16 == 32` (64 B/row = 16 banks/row): `col ^ (((row >> 1) & 3) << 3)`
///     stays strictly inside `0..32` (bijective, preserves 16 B chunks) and maps every 8
///     consecutive rows onto all 8 distinct 4-bank groups (0-way bank conflicts).
///   * `stride_u16 == 64` or `128` (128/256 B/row = 32-bank aligned): `col ^ ((row & 7) << 3)`
///     stays strictly inside `0..stride_u16` and maps every 8 consecutive rows onto all 8
///     distinct 4-bank groups (0-way bank conflicts).
#[inline(always)]
fn swiz_u16_col(row: u32, col: u32, stride_u16: u32) -> u32 {
    if stride_u16 == 16 {
        col ^ (((row >> 2) & 1) << 3)
    } else if stride_u16 == 32 {
        col ^ (((row >> 1) & 3) << 3)
    } else {
        col ^ ((row & 7) << 3)
    }
}

#[inline(always)]
unsafe fn scale_bf16x2_u32(packed: u32, sc: f32) -> u32 {
    let (e, o) = bf16x2_to_f32x2(packed);
    cvt_rn_bf16x2(e * sc, o * sc)
}

/// `ldmatrix.m8n8.x4` for XOR-swizzled row-major BF16 `A[16, 16]` at `(row0, col0)` in SMEM (`stride_u16`).
#[inline(always)]
unsafe fn ldmatrix_a_row(
    base_u16: *const u16,
    row0: u32,
    col0: u32,
    stride_u16: u32,
    lane: u32,
) -> (u32, u32, u32, u32) {
    let r = row0 + (lane & 15);
    let c = swiz_u16_col(r, col0 + ((lane >> 4) << 3), stride_u16);
    let addr = shared::cvta_generic_to_shared_u32(
        base_u16.add((r * stride_u16 + c) as usize) as *const u8
    );
    let (a0, a1, a2, a3): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
        out("=r") a0,
        out("=r") a1,
        out("=r") a2,
        out("=r") a3,
        in("r") addr,
    );
    (a0, a1, a2, a3)
}

/// `ldmatrix.m8n8.x4.trans` for XOR-swizzled `X[k0..k0+16, m0..m0+16]^T` as `A[16, 16]` in SMEM (`stride_u16`).
#[inline(always)]
unsafe fn ldmatrix_a_trans(
    base_u16: *const u16,
    k0: u32,
    m0: u32,
    stride_u16: u32,
    lane: u32,
) -> (u32, u32, u32, u32) {
    let k = k0 + (lane & 7) + ((lane >> 4) << 3);
    let m = swiz_u16_col(k, m0 + (((lane >> 3) & 1) << 3), stride_u16);
    let addr = shared::cvta_generic_to_shared_u32(
        base_u16.add((k * stride_u16 + m) as usize) as *const u8
    );
    let (a0, a1, a2, a3): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];",
        out("=r") a0,
        out("=r") a1,
        out("=r") a2,
        out("=r") a3,
        in("r") addr,
    );
    (a0, a1, a2, a3)
}

/// `ldmatrix.m8n8.x2` for XOR-swizzled row-major `X[n0..n0+8, k0..k0+16]` (computes `A @ X^T`).
#[inline(always)]
unsafe fn ldmatrix_b_col(
    base_u16: *const u16,
    n0: u32,
    k0: u32,
    stride_u16: u32,
    lane: u32,
) -> (u32, u32) {
    let n = n0 + (lane & 7);
    let k = swiz_u16_col(n, k0 + (((lane >> 3) & 1) << 3), stride_u16);
    let addr = shared::cvta_generic_to_shared_u32(
        base_u16.add((n * stride_u16 + k) as usize) as *const u8
    );
    let (b0, b1): (u32, u32);
    cuda_device::ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
        out("=r") b0,
        out("=r") b1,
        in("r") addr,
    );
    (b0, b1)
}

/// `ldmatrix.m8n8.x2.trans` for XOR-swizzled row-major `Y[k0..k0+16, n0..n0+8]` (computes `A @ Y`).
#[inline(always)]
unsafe fn ldmatrix_b_row_trans(
    base_u16: *const u16,
    k0: u32,
    n0: u32,
    stride_u16: u32,
    lane: u32,
) -> (u32, u32) {
    let k = k0 + (lane & 15);
    let n = swiz_u16_col(k, n0, stride_u16);
    let addr = shared::cvta_generic_to_shared_u32(
        base_u16.add((k * stride_u16 + n) as usize) as *const u8
    );
    let (b0, b1): (u32, u32);
    cuda_device::ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];",
        out("=r") b0,
        out("=r") b1,
        in("r") addr,
    );
    (b0, b1)
}

#[inline(always)]
unsafe fn load_conv_pair_bf16x2(
    conv_bf16: *const u16,
    conv_f32: *const f32,
    row: usize,
    field_off: usize,
    d_even: usize,
) -> u32 {
    let off = row * QKV_STRIDE + field_off + d_even;
    if !conv_bf16.is_null() {
        *(conv_bf16.add(off) as *const u32)
    } else {
        let (e, o) = ld_v2_f32(conv_f32.add(off));
        cvt_rn_bf16x2(e, o)
    }
}

#[inline(always)]
unsafe fn load_conv_pair_f32(
    conv_bf16: *const u16,
    conv_f32: *const f32,
    row: usize,
    field_off: usize,
    d_even: usize,
) -> (f32, f32) {
    let off = row * QKV_STRIDE + field_off + d_even;
    if !conv_bf16.is_null() {
        bf16x2_to_f32x2(*(conv_bf16.add(off) as *const u32))
    } else {
        ld_v2_f32(conv_f32.add(off))
    }
}

#[inline(always)]
unsafe fn load_conv_pair_scaled_bf16x2(
    conv_bf16: *const u16,
    conv_f32: *const f32,
    row: usize,
    field_off: usize,
    d_even: usize,
    scale: f32,
) -> u32 {
    let (e, o) = load_conv_pair_f32(conv_bf16, conv_f32, row, field_off, d_even);
    cvt_rn_bf16x2(e * scale, o * scale)
}

#[inline(always)]
fn fmax_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
unsafe fn gdn_step_quant_head_row_128(
    y_row: *const f32,
    e4m3_row: *mut u8,
    sc_row: *mut u8,
    tid: u32,
) {
    if tid < GDN_HEAD_DIM as u32 {
        let lane = tid & 31;
        let wid = tid >> 5;
        let y = *y_row.add(tid as usize);
        let mut amax = finite_abs_max(0.0f32, y);
        amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 16));
        amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 8));
        amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 4));
        amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 2));
        amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 1));
        let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
        let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
        let y_s = if y.is_finite() { y * qsc } else { 0.0f32 };
        let peer = warp::shuffle_xor_f32(y_s, 1);
        if (lane & 1) == 0 {
            let p = super::prompt_mma::pm_cvt_e4m3x2(y_s, peer);
            *(e4m3_row.add(tid as usize) as *mut u16) = p;
        }
        if lane == 0 {
            *sc_row.add(wid as usize) = sb;
        }
    }
}

/// Load cumulative log-decay `G_sh[0..64]` (`<= 0`) via 2-warp `shuffle_up_f32` prefix sum
/// (`1` CTA barrier instead of serial `tid == 0` 64-step loop + `2` barriers; callers sync
/// unconditionally before any thread reads `g_sh` or `aux_sh`), and optionally `B_sh[0..64]`
/// or `ExpG_sh[0..64]`.
#[inline(always)]
unsafe fn wy_load_chunk_g(
    decay_ptr: *const f32,
    beta_ptr: *const f32,
    g_sh: *mut f32,
    aux_sh: *mut f32,
    aux_is_beta: bool,
    c: u32,
    h: u32,
    row0: u32,
    live_rows: u32,
    pq_log_decay: bool,
    tid: u32,
    cx: &Ctx,
) {
    let mut val = 0.0f32;
    if tid < WY_CHUNK_C as u32 {
        let local_t = c * WY_CHUNK_C as u32 + tid;
        if local_t < live_rows {
            let row = (row0 + local_t) as usize;
            let raw = *decay_ptr.add(row * DECAY_STRIDE + h as usize);
            val = if pq_log_decay {
                if raw > 0.0f32 { 0.0f32 } else { raw }
            } else {
                let clamped = if raw < 1e-20f32 { 1e-20f32 } else { raw };
                clamped.ln()
            };
            if aux_is_beta {
                *aux_sh.add(tid as usize) = *beta_ptr.add(row * DECAY_STRIDE + h as usize);
            }
        } else if aux_is_beta {
            *aux_sh.add(tid as usize) = 0.0f32;
        }
        // Warp-parallel Hillis-Steele inclusive prefix sum across 2 full warps (`tid < 64`).
        let lane = tid & 31;
        let u1 = warp::shuffle_up_f32(val, 1);
        if lane >= 1 {
            val += u1;
        }
        let u2 = warp::shuffle_up_f32(val, 2);
        if lane >= 2 {
            val += u2;
        }
        let u4 = warp::shuffle_up_f32(val, 4);
        if lane >= 4 {
            val += u4;
        }
        let u8 = warp::shuffle_up_f32(val, 8);
        if lane >= 8 {
            val += u8;
        }
        let u16 = warp::shuffle_up_f32(val, 16);
        if lane >= 16 {
            val += u16;
        }
        if tid < 32 {
            *g_sh.add(tid as usize) = val;
            if !aux_is_beta {
                *aux_sh.add(tid as usize) = val.exp();
            }
        }
    }
    cx.sync_n(BLOCK as u32);
    if tid >= 32 && tid < WY_CHUNK_C as u32 {
        let total = *g_sh.add(31) + val;
        *g_sh.add(tid as usize) = total;
        if !aux_is_beta {
            *aux_sh.add(tid as usize) = total.exp();
        }
    }
}

/// Module C Phase 1 (`#1525` P2 #9): GQA-3-Deduplicated Chunk-Parallel Intra-Chunk Prep
/// (`NT * 16` QK-head CTAs = `256` @ `W=1024` -> `1.000` single wave, killing the `768 = 2*376+16`
/// wave-3 tail!). Computes `QKt_raw` and `KKt_raw` ONCE per `(chunk, h_qk)` (`3x` fewer Q/K loads
/// & HMMAs), streams `K`/`Q` via `cp_async16`, emits `P_qk` for all `3` V-heads straight from
/// registers, and loops `s = 0..3` for `solve_tril(64x64)` + vectorized `ld_v4_u32` `WY(W_c, U_c)`
/// with precomputed `be_sh[64]` (`128x` fewer `expf` calls).
/// Peak static SMEM = `22,272 B` (`5,568` f32 words <= `6,144`), peak `~60` GPRs (`0` spills).
#[inline(always)]
unsafe fn wy_phase1_qk_group(
    mut args_u: u64,
    mut c: u32,
    mut h_qk: u32,
    mut tid: u32,
) {
    const P1_SH_G_ALL: usize = 5_120; // [3][64] f32 = 192 words: [5,120 .. 5,312)
    const P1_SH_B_ALL: usize = 5_312; // [3][64] f32 = 192 words: [5,312 .. 5,504)
    const P1_SH_BE: usize = 5_504; // [64] f32 = 64 words: [5,504 .. 5,568)
    const _: () = assert!(P1_SH_BE + WY_CHUNK_C <= WY_SH_F32 && WY_SH_F32 <= super::fused::ARENA_WIRED_MAX);

    // 1A-0: Load cumulative log-decay G_sh[3][64] & B_sh[3][64] across warps 0..6 in parallel,
    // overlapped with vectorized `cp_async16` load of shared `K_sh[64, 128]`.
    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sh_f32 = lcx.sh_f32(0);
        let k_sh = sh_f32 as *mut u16; // [64, 128] bf16: bytes [0 .. 16,384)
        let g_sh_all = sh_f32.add(P1_SH_G_ALL);
        let b_sh_all = sh_f32.add(P1_SH_B_ALL);

        let row0 = lcx.a64(W_T0) as u32;
        let live_rows = lcx.a64(W_TREAL) as u32;
        let pq_log_decay = (lcx.a64(PQ_FLAGS_SLOT) & 4) != 0;
        let decay_ptr = lcx.ap::<f32>(W_DECAY) as *const f32;
        let beta_ptr = lcx.ap::<f32>(W_BETA) as *const f32;
        let h0 = h_qk * GQA as u32;

        let mut g_val = 0.0f32;
        if tid < (GQA * WY_CHUNK_C) as u32 {
            let s = tid >> 6;
            let r = tid & 63;
            let h = h0 + s;
            let local_t = c * WY_CHUNK_C as u32 + r;
            if local_t < live_rows {
                let row = (row0 + local_t) as usize;
                let raw = *decay_ptr.add(row * DECAY_STRIDE + h as usize);
                g_val = if pq_log_decay {
                    if raw > 0.0f32 { 0.0f32 } else { raw }
                } else {
                    let clamped = if raw < 1e-20f32 { 1e-20f32 } else { raw };
                    clamped.ln()
                };
                *b_sh_all.add((s * 64 + r) as usize) =
                    *beta_ptr.add(row * DECAY_STRIDE + h as usize);
            } else {
                *b_sh_all.add((s * 64 + r) as usize) = 0.0f32;
            }
            let lane = tid & 31;
            let u1 = warp::shuffle_up_f32(g_val, 1);
            if lane >= 1 {
                g_val += u1;
            }
            let u2 = warp::shuffle_up_f32(g_val, 2);
            if lane >= 2 {
                g_val += u2;
            }
            let u4 = warp::shuffle_up_f32(g_val, 4);
            if lane >= 4 {
                g_val += u4;
            }
            let u8 = warp::shuffle_up_f32(g_val, 8);
            if lane >= 8 {
                g_val += u8;
            }
            let u16 = warp::shuffle_up_f32(g_val, 16);
            if lane >= 16 {
                g_val += u16;
            }
            if r < 32 {
                *g_sh_all.add((s * 64 + r) as usize) = g_val;
            }
        }

        let conv_bf16 = lcx.ap::<u16>(W_CONV_BF16) as *const u16;
        let conv_f32 = lcx.ap::<f32>(W_QS) as *const f32;
        let conv_vec_ok = !conv_bf16.is_null() && ((conv_bf16 as usize) & 15) == 0;
        let k_field_off = QK_STRIDE + (h_qk as usize) * GDN_HEAD_DIM;
        if conv_vec_ok {
            let mut idx8 = tid as usize;
            while idx8 < 1_024 {
                let r = (idx8 >> 4) as u32;
                let d8 = ((idx8 & 15) << 3) as u32;
                let local_t = c * WY_CHUNK_C as u32 + r;
                let sw_d8 = swiz_u16_col(r, d8, 128);
                let dst = k_sh.add((r * 128 + sw_d8) as usize) as *mut u8;
                if local_t < live_rows {
                    let src = conv_bf16.add(
                        (row0 + local_t) as usize * QKV_STRIDE + k_field_off + d8 as usize,
                    ) as *const u8;
                    cp_async16(dst, src);
                } else {
                    *(dst as *mut u64) = 0;
                    *(dst.add(8) as *mut u64) = 0;
                }
                idx8 += BLOCK;
            }
            cp_commit();
            cp_wait(0);
        } else {
            let mut idx = tid as usize;
            while idx < 4_096 {
                let r = (idx >> 6) as u32;
                let d2 = ((idx & 63) << 1) as u32;
                let local_t = c * WY_CHUNK_C as u32 + r;
                let packed = if local_t < live_rows {
                    load_conv_pair_bf16x2(
                        conv_bf16,
                        conv_f32,
                        (row0 + local_t) as usize,
                        k_field_off,
                        d2 as usize,
                    )
                } else {
                    0u32
                };
                let sw_d2 = swiz_u16_col(r, d2, 128);
                *(k_sh.add((r * 128 + sw_d2) as usize) as *mut u32) = packed;
                idx += BLOCK;
            }
        }
        lcx.sync_n(BLOCK as u32);
        if tid < (GQA * WY_CHUNK_C) as u32 && (tid & 63) >= 32 {
            let s = tid >> 6;
            let r = tid & 63;
            *g_sh_all.add((s * 64 + r) as usize) = *g_sh_all.add((s * 64 + 31) as usize) + g_val;
        }
    }

    // Fence 1A-0 -> 1A-1: drop decay/beta/g_val/pq_log_decay before 16-accumulator QKt MMA.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") c,
        inout("+r") h_qk,
        inout("+r") tid,
        clobber("memory"),
    );

    // 1A-1: Compute shared `QKt_raw [64, 64]` ONCE -> emit `P_qk [64, 64]` for all 3 V-heads.
    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let wm = warp_id >> 1; // 0..4 (M block of 16)
        let wn = warp_id & 1; // 0..2 (N block of 32 = 4 x n8)
        let grp = lane >> 2;
        let th = lane & 3;

        let (mut d00, mut d01, mut d02, mut d03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut d10, mut d11, mut d12, mut d13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut d20, mut d21, mut d22, mut d23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut d30, mut d31, mut d32, mut d33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        {
            let sh_u16 = lcx.sh_f32(0) as *mut u16;
            let k_sh = sh_u16 as *const u16;
            let q_sh = sh_u16.add(8_192); // [64, 32] bf16: bytes [16,384 .. 20,480)
            let row0 = lcx.a64(W_T0) as u32;
            let live_rows = lcx.a64(W_TREAL) as u32;
            let conv_bf16 = lcx.ap::<u16>(W_CONV_BF16) as *const u16;
            let conv_f32 = lcx.ap::<f32>(W_QS) as *const f32;
            let conv_vec_ok = !conv_bf16.is_null() && ((conv_bf16 as usize) & 15) == 0;
            let q_field_off = (h_qk as usize) * GDN_HEAD_DIM;

            let mut d_slab = 0u32;
            while d_slab < 4 {
                let d0 = (d_slab * 32) as usize;
                if conv_vec_ok {
                    let r = tid >> 2;
                    let d8 = (tid & 3) << 3;
                    let local_t = c * WY_CHUNK_C as u32 + r;
                    let sw_d8 = swiz_u16_col(r, d8, 32);
                    let dst = q_sh.add((r * 32 + sw_d8) as usize) as *mut u8;
                    if local_t < live_rows {
                        let src = conv_bf16.add(
                            (row0 + local_t) as usize * QKV_STRIDE + q_field_off + d0 + d8 as usize,
                        ) as *const u8;
                        cp_async16(dst, src);
                    } else {
                        *(dst as *mut u64) = 0;
                        *(dst.add(8) as *mut u64) = 0;
                    }
                    cp_commit();
                    cp_wait(0);
                } else {
                    let mut q_idx = tid as usize;
                    while q_idx < 1_024 {
                        let r = (q_idx >> 4) as u32;
                        let d2 = ((q_idx & 15) << 1) as u32;
                        let local_t = c * WY_CHUNK_C as u32 + r;
                        let packed = if local_t < live_rows {
                            load_conv_pair_bf16x2(
                                conv_bf16,
                                conv_f32,
                                (row0 + local_t) as usize,
                                q_field_off,
                                d0 + d2 as usize,
                            )
                        } else {
                            0u32
                        };
                        let sw_d2 = swiz_u16_col(r, d2, 32);
                        *(q_sh.add((r * 32 + sw_d2) as usize) as *mut u32) = packed;
                        q_idx += BLOCK;
                    }
                }
                lcx.sync_n(BLOCK as u32);

                let mut kk = 0u32;
                while kk < 32 {
                    let (a0, a1, a2, a3) = ldmatrix_a_row(q_sh, wm * 16, kk, 32, lane);
                    let k_col = d_slab * 32 + kk;
                    let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32, k_col, 128, lane);
                    (d00, d01, d02, d03) =
                        mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32 + 8, k_col, 128, lane);
                    (d10, d11, d12, d13) =
                        mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32 + 16, k_col, 128, lane);
                    (d20, d21, d22, d23) =
                        mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32 + 24, k_col, 128, lane);
                    (d30, d31, d32, d33) =
                        mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
                    kk += 16;
                }
                lcx.sync_n(BLOCK as u32);
                d_slab += 1;
            }
        }

        let g_sh_all = lcx.sh_f32(P1_SH_G_ALL);
        let wy_scratch = lcx.ap::<u16>(W_WY_SCRATCH);
        let h0 = h_qk * GQA as u32;
        let r0 = wm * 16 + grp;
        let r1 = r0 + 8;
        let mut s = 0u32;
        while s < GQA as u32 {
            let h = h0 + s;
            let g_sh = g_sh_all.add((s * 64) as usize);
            let gr0 = *g_sh.add(r0 as usize);
            let gr1 = *g_sh.add(r1 as usize);
            let p_dst = wy_scratch
                .add(((c * GDN_NUM_V_HEADS as u32 + h) as usize) * WY_TILE_U16 + WY_OFF_P_U16);

            macro_rules! store_pqk_tile {
                ($ns:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
                    let c0 = wn * 32 + ($ns as u32) * 8 + th * 2;
                    let c1 = c0 + 1;
                    let gc0 = *g_sh.add(c0 as usize);
                    let gc1 = *g_sh.add(c1 as usize);
                    let p00 = if r0 >= c0 {
                        $v0 * (gr0 - gc0).exp()
                    } else {
                        0.0f32
                    };
                    let p01 = if r0 >= c1 {
                        $v1 * (gr0 - gc1).exp()
                    } else {
                        0.0f32
                    };
                    let p10 = if r1 >= c0 {
                        $v2 * (gr1 - gc0).exp()
                    } else {
                        0.0f32
                    };
                    let p11 = if r1 >= c1 {
                        $v3 * (gr1 - gc1).exp()
                    } else {
                        0.0f32
                    };
                    *(p_dst.add((r0 * 64 + c0) as usize) as *mut u32) = cvt_rn_bf16x2(p00, p01);
                    *(p_dst.add((r1 * 64 + c0) as usize) as *mut u32) = cvt_rn_bf16x2(p10, p11);
                }};
            }
            store_pqk_tile!(0, d00, d01, d02, d03);
            store_pqk_tile!(1, d10, d11, d12, d13);
            store_pqk_tile!(2, d20, d21, d22, d23);
            store_pqk_tile!(3, d30, d31, d32, d33);
            s += 1;
        }
    }

    // Fence 1A-1 -> 1A-2: release all QKt accumulators before KKt MMA.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") c,
        inout("+r") h_qk,
        inout("+r") tid,
        clobber("memory"),
    );

    // 1A-2: Compute shared `KKt_raw [64, 64]` ONCE from SMEM-resident `K_sh`, stage FP32
    // `KKt_raw` into L2-hot `wy_base[h0 + 2] + WY_OFF_U_U16` (16 KB, overwritten only at end
    // of `s = 2` `1C`) for `s = 1, 2`, and populate `A_sh[0..4096)` directly for `s = 0`.
    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sh_f32 = lcx.sh_f32(0);
        let k_sh = sh_f32 as *const u16;
        let g_sh0 = sh_f32.add(P1_SH_G_ALL);
        let b_sh0 = sh_f32.add(P1_SH_B_ALL);
        let h0 = h_qk * GQA as u32;
        let kkt_tmp = (lcx.ap::<u16>(W_WY_SCRATCH))
            .add(((c * GDN_NUM_V_HEADS as u32 + h0 + 2) as usize) * WY_TILE_U16 + WY_OFF_U_U16)
            as *mut f32;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let wm = warp_id >> 1;
        let wn = warp_id & 1;
        let grp = lane >> 2;
        let th = lane & 3;

        let (mut d00, mut d01, mut d02, mut d03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut d10, mut d11, mut d12, mut d13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut d20, mut d21, mut d22, mut d23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut d30, mut d31, mut d32, mut d33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut d = 0u32;
        while d < 128 {
            let (a0, a1, a2, a3) = ldmatrix_a_row(k_sh, wm * 16, d, 128, lane);
            let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32, d, 128, lane);
            (d00, d01, d02, d03) = mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
            let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32 + 8, d, 128, lane);
            (d10, d11, d12, d13) = mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);
            let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32 + 16, d, 128, lane);
            (d20, d21, d22, d23) = mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
            let (b0, b1) = ldmatrix_b_col(k_sh, wn * 32 + 24, d, 128, lane);
            (d30, d31, d32, d33) = mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
            d += 16;
        }

        let r0 = wm * 16 + grp;
        let r1 = r0 + 8;
        macro_rules! store_kkt_raw_tile {
            ($ns:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
                let c0 = wn * 32 + ($ns as u32) * 8 + th * 2;
                st_b64(kkt_tmp.add((r0 * 64 + c0) as usize), $v0, $v1);
                st_b64(kkt_tmp.add((r1 * 64 + c0) as usize), $v2, $v3);
            }};
        }
        store_kkt_raw_tile!(0, d00, d01, d02, d03);
        store_kkt_raw_tile!(1, d10, d11, d12, d13);
        store_kkt_raw_tile!(2, d20, d21, d22, d23);
        store_kkt_raw_tile!(3, d30, d31, d32, d33);

        let gr0 = *g_sh0.add(r0 as usize);
        let gr1 = *g_sh0.add(r1 as usize);
        let br0 = *b_sh0.add(r0 as usize);
        let br1 = *b_sh0.add(r1 as usize);

        macro_rules! scale_a_tile {
            ($ns:expr, $v0:ident, $v1:ident, $v2:ident, $v3:ident) => {{
                let c0 = wn * 32 + ($ns as u32) * 8 + th * 2;
                let c1 = c0 + 1;
                let gc0 = *g_sh0.add(c0 as usize);
                let gc1 = *g_sh0.add(c1 as usize);
                $v0 = if r0 > c0 {
                    br0 * (gr0 - gc0).exp() * $v0
                } else {
                    0.0f32
                };
                $v1 = if r0 > c1 {
                    br0 * (gr0 - gc1).exp() * $v1
                } else {
                    0.0f32
                };
                $v2 = if r1 > c0 {
                    br1 * (gr1 - gc0).exp() * $v2
                } else {
                    0.0f32
                };
                $v3 = if r1 > c1 {
                    br1 * (gr1 - gc1).exp() * $v3
                } else {
                    0.0f32
                };
            }};
        }
        scale_a_tile!(0, d00, d01, d02, d03);
        scale_a_tile!(1, d10, d11, d12, d13);
        scale_a_tile!(2, d20, d21, d22, d23);
        scale_a_tile!(3, d30, d31, d32, d33);

        // Wait until all warps finish reading K_sh before overwriting sh_f32[0..4096) with A_sh.
        lcx.sync_n(BLOCK as u32);
        macro_rules! store_a_tile {
            ($ns:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
                let c0 = wn * 32 + ($ns as u32) * 8 + th * 2;
                *sh_f32.add((r0 * 64 + c0) as usize) = $v0;
                *sh_f32.add((r0 * 64 + c0 + 1) as usize) = $v1;
                *sh_f32.add((r1 * 64 + c0) as usize) = $v2;
                *sh_f32.add((r1 * 64 + c0 + 1) as usize) = $v3;
            }};
        }
        store_a_tile!(0, d00, d01, d02, d03);
        store_a_tile!(1, d10, d11, d12, d13);
        store_a_tile!(2, d20, d21, d22, d23);
        store_a_tile!(3, d30, d31, d32, d33);
        lcx.sync_n(BLOCK as u32);
    }

    // Per-V-head loop (`s = 0..3`): 1B (`solve_tril`) + 1C (`W_c, U_c`).
    let mut s = 0u32;
    while s < GQA as u32 {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") c,
            inout("+r") h_qk,
            inout("+r") s,
            inout("+r") tid,
            clobber("memory"),
        );

        {
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let a_sh = lcx.sh_f32(0); // [64, 64] f32: [0 .. 4,096)
            let tmp_sh = a_sh.add(4_096); // [32, 32] f32: [4,096 .. 5,120)
            let g_sh = a_sh.add(P1_SH_G_ALL + (s * 64) as usize);
            let b_sh = a_sh.add(P1_SH_B_ALL + (s * 64) as usize);
            let be_sh = a_sh.add(P1_SH_BE);

            if s > 0 {
                let h0 = h_qk * GQA as u32;
                let kkt_tmp = (lcx.ap::<u16>(W_WY_SCRATCH))
                    .add(((c * GDN_NUM_V_HEADS as u32 + h0 + 2) as usize) * WY_TILE_U16 + WY_OFF_U_U16)
                    as *const f32;
                let kkt_vec_ok = ((kkt_tmp as usize) & 15) == 0;
                let a_sh_s = shared::cvta_generic_to_shared_u32(a_sh as *const u8);
                let mut idx4 = tid as usize;
                while idx4 < 1_024 {
                    let r = (idx4 >> 4) as u32;
                    let c4 = ((idx4 & 15) << 2) as u32;
                    if r > c4 {
                        let (v0, v1, v2, v3) = if kkt_vec_ok {
                            ld_v4_f32(kkt_tmp.add((r * 64 + c4) as usize))
                        } else {
                            let (a, b) = ld_v2_f32(kkt_tmp.add((r * 64 + c4) as usize));
                            let (cc, dd) = ld_v2_f32(kkt_tmp.add((r * 64 + c4 + 2) as usize));
                            (a, b, cc, dd)
                        };
                        let gr = *g_sh.add(r as usize);
                        let br = *b_sh.add(r as usize);
                        let a0 = br * (gr - *g_sh.add(c4 as usize)).exp() * v0;
                        let a1 = if r > c4 + 1 {
                            br * (gr - *g_sh.add((c4 + 1) as usize)).exp() * v1
                        } else {
                            0.0f32
                        };
                        let a2 = if r > c4 + 2 {
                            br * (gr - *g_sh.add((c4 + 2) as usize)).exp() * v2
                        } else {
                            0.0f32
                        };
                        let a3 = if r > c4 + 3 {
                            br * (gr - *g_sh.add((c4 + 3) as usize)).exp() * v3
                        } else {
                            0.0f32
                        };
                        super::sts_v4_f32_s(a_sh_s + (r * 64 + c4) * 4, a0, a1, a2, a3);
                    } else {
                        super::sts_v4_f32_s(a_sh_s + (r * 64 + c4) * 4, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    }
                    idx4 += BLOCK;
                }
                lcx.sync_n(BLOCK as u32);
            }

            let warp_id = tid >> 5;
            let lane = tid & 31;

            // 1B-1: Invert the four 16x16 diagonal blocks T00, T11, T22, T33 in parallel (warps 0..4).
            if warp_id < 4 {
                let base = (warp_id * 16) as usize;
                let mut i = 0u32;
                while i < 16 {
                    let mut val = 0.0f32;
                    if lane < 16 {
                        if lane < i {
                            let mut sum = 0.0f32;
                            let mut k = lane;
                            while k < i {
                                let t_kj = if k == lane {
                                    1.0f32
                                } else {
                                    *a_sh.add((base + k as usize) * 64 + (base + lane as usize))
                                };
                                let a_ik = *a_sh.add((base + i as usize) * 64 + (base + k as usize));
                                sum += a_ik * t_kj;
                                k += 1;
                            }
                            val = -sum;
                        } else if lane == i {
                            val = 1.0f32;
                        }
                    }
                    cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                    if lane < 16 {
                        *a_sh.add((base + i as usize) * 64 + (base + lane as usize)) = val;
                    }
                    cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                    i += 1;
                }
            }
            lcx.sync_n(BLOCK as u32);

            // 1B-2a: M10 = A10 @ T00 -> tmp[0..256), M32 = A32 @ T22 -> tmp[256..512).
            let r16 = (tid >> 4) as usize;
            let c16 = (tid & 15) as usize;
            {
                let mut s10 = 0.0f32;
                let mut s32 = 0.0f32;
                let mut k = c16;
                while k < 16 {
                    s10 += *a_sh.add((16 + r16) * 64 + k) * *a_sh.add(k * 64 + c16);
                    s32 += *a_sh.add((48 + r16) * 64 + (32 + k))
                        * *a_sh.add((32 + k) * 64 + (32 + c16));
                    k += 1;
                }
                *tmp_sh.add(r16 * 16 + c16) = s10;
                *tmp_sh.add(256 + r16 * 16 + c16) = s32;
            }
            lcx.sync_n(BLOCK as u32);

            // 1B-2b: T10 = -(T11 @ M10), T32 = -(T33 @ M32).
            {
                let mut s10 = 0.0f32;
                let mut s32 = 0.0f32;
                let mut k = 0usize;
                while k <= r16 {
                    s10 += *a_sh.add((16 + r16) * 64 + (16 + k)) * *tmp_sh.add(k * 16 + c16);
                    s32 += *a_sh.add((48 + r16) * 64 + (48 + k)) * *tmp_sh.add(256 + k * 16 + c16);
                    k += 1;
                }
                *a_sh.add((16 + r16) * 64 + c16) = -s10;
                *a_sh.add((48 + r16) * 64 + (32 + c16)) = -s32;
            }
            lcx.sync_n(BLOCK as u32);

            // 1B-3a: M_bot[32, 32] = A_bot[32, 32] @ L_top^{-1}[32, 32] -> tmp[0..1024).
            let mut q = 0usize;
            while q < 4 {
                let idx = q * BLOCK + tid as usize;
                let r32 = idx >> 5;
                let c32 = idx & 31;
                let mut sum = 0.0f32;
                let mut k = c32;
                while k < 32 {
                    sum += *a_sh.add((32 + r32) * 64 + k) * *a_sh.add(k * 64 + c32);
                    k += 1;
                }
                *tmp_sh.add(idx) = sum;
                q += 1;
            }
            lcx.sync_n(BLOCK as u32);

            // 1B-3b: T_bot[32, 32] = -(L_bot^{-1}[32, 32] @ M_bot[32, 32]) -> A_sh[32..64, 0..32].
            let mut q = 0usize;
            while q < 4 {
                let idx = q * BLOCK + tid as usize;
                let r32 = idx >> 5;
                let c32 = idx & 31;
                let mut sum = 0.0f32;
                let mut k = 0usize;
                while k <= r32 {
                    sum += *a_sh.add((32 + r32) * 64 + (32 + k)) * *tmp_sh.add(k * 32 + c32);
                    k += 1;
                }
                *a_sh.add((32 + r32) * 64 + c32) = -sum;
                q += 1;
            }
            lcx.sync_n(BLOCK as u32);

            // Pack T [64, 64] FP32 -> XOR-swizzled T_bf16 [64, 64] at sh_u16[0..4096) in-place,
            // and precompute `be_sh[r] = b_sh[r] * exp(g_sh[r])` ONCE for `1C` (128x fewer expf).
            let base16 = tid as usize * 16;
            let p0 = cvt_rn_bf16x2(*a_sh.add(base16), *a_sh.add(base16 + 1));
            let p1 = cvt_rn_bf16x2(*a_sh.add(base16 + 2), *a_sh.add(base16 + 3));
            let p2 = cvt_rn_bf16x2(*a_sh.add(base16 + 4), *a_sh.add(base16 + 5));
            let p3 = cvt_rn_bf16x2(*a_sh.add(base16 + 6), *a_sh.add(base16 + 7));
            let p4 = cvt_rn_bf16x2(*a_sh.add(base16 + 8), *a_sh.add(base16 + 9));
            let p5 = cvt_rn_bf16x2(*a_sh.add(base16 + 10), *a_sh.add(base16 + 11));
            let p6 = cvt_rn_bf16x2(*a_sh.add(base16 + 12), *a_sh.add(base16 + 13));
            let p7 = cvt_rn_bf16x2(*a_sh.add(base16 + 14), *a_sh.add(base16 + 15));
            lcx.sync_n(BLOCK as u32);
            let t_u16 = a_sh as *mut u16;
            let r = tid >> 2;
            let c0 = (tid & 3) * 16;
            let dst0 = t_u16.add((r * 64 + swiz_u16_col(r, c0, 64)) as usize) as *mut u32;
            let dst1 = t_u16.add((r * 64 + swiz_u16_col(r, c0 + 8, 64)) as usize) as *mut u32;
            *dst0.add(0) = p0;
            *dst0.add(1) = p1;
            *dst0.add(2) = p2;
            *dst0.add(3) = p3;
            *dst1.add(0) = p4;
            *dst1.add(1) = p5;
            *dst1.add(2) = p6;
            *dst1.add(3) = p7;
            if tid < WY_CHUNK_C as u32 {
                *be_sh.add(tid as usize) = *b_sh.add(tid as usize) * (*g_sh.add(tid as usize)).exp();
            }
            lcx.sync_n(BLOCK as u32);
        }

        // Fence 1B -> 1C: recompute W_c [64, 128] and U_c [64, 128] bf16.
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") c,
            inout("+r") h_qk,
            inout("+r") s,
            inout("+r") tid,
            clobber("memory"),
        );

        {
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let sh_f32 = lcx.sh_f32(0);
            let t_sh = sh_f32 as *const u16; // [64, 64] bf16: bytes [0 .. 8,192)
            let rhs_sh = (sh_f32 as *mut u16).add(4_096); // [64, 64] bf16: bytes [8,192 .. 16,384)
            let rhs_sh_s = shared::cvta_generic_to_shared_u32(rhs_sh as *const u8);
            let b_sh = sh_f32.add(P1_SH_B_ALL + (s * 64) as usize);
            let be_sh = sh_f32.add(P1_SH_BE);
            let row0 = lcx.a64(W_T0) as u32;
            let live_rows = lcx.a64(W_TREAL) as u32;
            let conv_bf16 = lcx.ap::<u16>(W_CONV_BF16) as *const u16;
            let conv_f32 = lcx.ap::<f32>(W_QS) as *const f32;
            let conv_vec_ok = !conv_bf16.is_null() && ((conv_bf16 as usize) & 15) == 0;
            let h = h_qk * GQA as u32 + s;
            let wy_base = (lcx.ap::<u16>(W_WY_SCRATCH))
                .add(((c * GDN_NUM_V_HEADS as u32 + h) as usize) * WY_TILE_U16);
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let wm = warp_id >> 1;
            let wn = warp_id & 1;
            let grp = lane >> 2;
            let th = lane & 3;

            let mut blk = 0u32;
            while blk < 4 {
                let is_v = blk >= 2;
                let d_base = ((blk & 1) * 64) as usize;
                let field_off = if is_v {
                    2 * QK_STRIDE + (h as usize) * GDN_HEAD_DIM
                } else {
                    QK_STRIDE + (h_qk as usize) * GDN_HEAD_DIM
                };
                let scale_sh = if is_v { b_sh } else { be_sh };
                if conv_vec_ok {
                    let mut idx8 = tid as usize;
                    while idx8 < 512 {
                        let r = (idx8 >> 3) as u32;
                        let d8 = ((idx8 & 7) << 3) as u32;
                        let local_t = c * WY_CHUNK_C as u32 + r;
                        let sw_d8 = swiz_u16_col(r, d8, 64);
                        let dst_s = rhs_sh_s + (r * 64 + sw_d8) * 2;
                        if local_t < live_rows {
                            let sc = *scale_sh.add(r as usize);
                            let (u0, u1, u2, u3) = super::ld_v4_u32(conv_bf16.add(
                                (row0 + local_t) as usize * QKV_STRIDE
                                    + field_off
                                    + d_base
                                    + d8 as usize,
                            ) as *const u32);
                            super::sts_v4_u32_s(
                                dst_s,
                                scale_bf16x2_u32(u0, sc),
                                scale_bf16x2_u32(u1, sc),
                                scale_bf16x2_u32(u2, sc),
                                scale_bf16x2_u32(u3, sc),
                            );
                        } else {
                            super::sts_v4_u32_s(dst_s, 0, 0, 0, 0);
                        }
                        idx8 += BLOCK;
                    }
                } else {
                    let mut idx = tid as usize;
                    while idx < 2_048 {
                        let r = (idx >> 5) as u32;
                        let d2 = ((idx & 31) << 1) as u32;
                        let local_t = c * WY_CHUNK_C as u32 + r;
                        let packed = if local_t < live_rows {
                            load_conv_pair_scaled_bf16x2(
                                conv_bf16,
                                conv_f32,
                                (row0 + local_t) as usize,
                                field_off,
                                d_base + d2 as usize,
                                *scale_sh.add(r as usize),
                            )
                        } else {
                            0u32
                        };
                        let sw_d2 = swiz_u16_col(r, d2, 64);
                        *(rhs_sh.add((r * 64 + sw_d2) as usize) as *mut u32) = packed;
                        idx += BLOCK;
                    }
                }
                lcx.sync_n(BLOCK as u32);

                let (mut d00, mut d01, mut d02, mut d03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut d10, mut d11, mut d12, mut d13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut d20, mut d21, mut d22, mut d23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut d30, mut d31, mut d32, mut d33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

                let kk_lim = (wm + 1) * 16; // T is lower triangular: T[wm*16..+16, kk..] == 0 for kk >= (wm+1)*16
                let mut kk = 0u32;
                while kk < kk_lim {
                    let (a0, a1, a2, a3) = ldmatrix_a_row(t_sh, wm * 16, kk, 64, lane);
                    let (b0, b1) = ldmatrix_b_row_trans(rhs_sh, kk, wn * 32, 64, lane);
                    (d00, d01, d02, d03) =
                        mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_row_trans(rhs_sh, kk, wn * 32 + 8, 64, lane);
                    (d10, d11, d12, d13) =
                        mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_row_trans(rhs_sh, kk, wn * 32 + 16, 64, lane);
                    (d20, d21, d22, d23) =
                        mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_row_trans(rhs_sh, kk, wn * 32 + 24, 64, lane);
                    (d30, d31, d32, d33) =
                        mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
                    kk += 16;
                }

                let dst_base = wy_base.add(if is_v { WY_OFF_U_U16 } else { WY_OFF_W_U16 });
                let r0 = wm * 16 + grp;
                let r1 = r0 + 8;
                macro_rules! store_wu_tile {
                    ($ns:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
                        let c0 = d_base + (wn * 32 + ($ns as u32) * 8 + th * 2) as usize;
                        *(dst_base.add(r0 as usize * 128 + c0) as *mut u32) =
                            cvt_rn_bf16x2($v0, $v1);
                        *(dst_base.add(r1 as usize * 128 + c0) as *mut u32) =
                            cvt_rn_bf16x2($v2, $v3);
                    }};
                }
                store_wu_tile!(0, d00, d01, d02, d03);
                store_wu_tile!(1, d10, d11, d12, d13);
                store_wu_tile!(2, d20, d21, d22, d23);
                store_wu_tile!(3, d30, d31, d32, d33);

                lcx.sync_n(BLOCK as u32);
                blk += 1;
            }
        }
        s += 1;
    }
}

/// Stage-7C Module C Phase 2 (BF16 `m16n8k16`, **`BV = 32`**, **`192` tiles = `1.000` single wave**,
/// killing the `384 = 376 + 8` Wave-2 cliff and halving `W_c`/`Q_c`/`P_qk`/`K_hat` traffic!):
/// - Holds FP32 state `S [128, 32]` in `16` persistent FP32 `m16n8` GPRs/thread (loaded once via
///   `8 x ld_cs_b64`, written once via `8 x st_b64`).
/// - Exact SMEM layout (`20,992 B` = `5,248` f32 words `<= WY_SH_F32 = 5,760 <= 6,144`):
///   `ut_sh[64,32]` (`4,096 B`, `swiz 32`) + `s_bf16[128,32]` (`8,192 B`, `swiz 32`) +
///   `a_slab[64,64]` (`8,192 B`, `swiz 64`, `2` slabs of `64` in Steps 2–3, single pass for `P_qk`) +
///   `g_sh/expg_sh` (`512 B`); Step 4 reuses dead `s_bf16 + a_slab` as single-pass `16,384 B`
///   `khat_sh[64,128]` with `4x` `ldmatrix_a_trans` reuse across `s00..s33`. Peak `~64` GPRs (`0` spill).
#[inline(always)]
unsafe fn wy_phase2_bf16_bv32_tile(
    mut args_u: u64,
    mut g_u: u32,
    h_in: u32,
    v0_in: u32,
    mut tid: u32,
    mut row0: u32,
    mut live_rows: u32,
    nt_in: u32,
    pq_log_decay_in: u32,
) {
    const _: () = assert!(
        (4_096 + 8_192 + 8_192 + 512) / 4 == 5_248
            && 5_248 <= WY_SH_F32
            && WY_SH_F32 <= super::fused::ARENA_WIRED_MAX,
        "WY Phase 2 BV=32 SMEM layout overflowed WY_SH_F32"
    );
    let mut hv: u32 = (h_in << 8) | v0_in;
    let mut ntp: u32 = (nt_in << 1) | (pq_log_decay_in & 1);

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let grp = lane >> 2;
    let th = lane & 3;
    let sr0 = warp_id * 16 + grp;
    let sr1 = sr0 + 8;

    // Load persistent FP32 state S[128, 32] into 16 exact m16n8 accumulator GPRs ONCE.
    let (
        mut s00, mut s01, mut s02, mut s03,
        mut s10, mut s11, mut s12, mut s13,
        mut s20, mut s21, mut s22, mut s23,
        mut s30, mut s31, mut s32, mut s33,
    ) = {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let s = lcx
            .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h_in * HEAD_STRIDE as u32) as usize);
        let c0 = v0_in + th * 2;
        let (a0, a1) = ld_cs_v2_bf16_as_f32(s.add((sr0 * 128 + c0) as usize));
        let (a2, a3) = ld_cs_v2_bf16_as_f32(s.add((sr1 * 128 + c0) as usize));
        let (b0, b1) = ld_cs_v2_bf16_as_f32(s.add((sr0 * 128 + c0 + 8) as usize));
        let (b2, b3) = ld_cs_v2_bf16_as_f32(s.add((sr1 * 128 + c0 + 8) as usize));
        let (c_0, c_1) = ld_cs_v2_bf16_as_f32(s.add((sr0 * 128 + c0 + 16) as usize));
        let (c_2, c_3) = ld_cs_v2_bf16_as_f32(s.add((sr1 * 128 + c0 + 16) as usize));
        let (d0, d1) = ld_cs_v2_bf16_as_f32(s.add((sr0 * 128 + c0 + 24) as usize));
        let (d2, d3) = ld_cs_v2_bf16_as_f32(s.add((sr1 * 128 + c0 + 24) as usize));
        (a0, a1, a2, a3, b0, b1, b2, b3, c_0, c_1, c_2, c_3, d0, d1, d2, d3)
    };

    let mut c = 0u32;
    while c < (ntp >> 1) {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") g_u,
            inout("+r") hv,
            inout("+r") tid,
            inout("+r") row0,
            inout("+r") live_rows,
            inout("+r") ntp,
            inout("+r") c,
            inout("+f") s00, inout("+f") s01, inout("+f") s02, inout("+f") s03,
            inout("+f") s10, inout("+f") s11, inout("+f") s12, inout("+f") s13,
            inout("+f") s20, inout("+f") s21, inout("+f") s22, inout("+f") s23,
            inout("+f") s30, inout("+f") s31, inout("+f") s32, inout("+f") s33,
            clobber("memory"),
        );

        {
            let h = hv >> 8;
            let v0 = hv & 0xFF;
            let pq_log_decay = (ntp & 1) != 0;
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let sh_f32 = lcx.sh_f32(0);
            let sh_u16 = sh_f32 as *mut u16;
            let ut_sh = sh_u16; // [64, 32]  bf16: bytes [0 .. 4,096)
            let s_bf16 = sh_u16.add(2_048); // [128, 32] bf16: bytes [4,096 .. 12,288)
            let a_slab = sh_u16.add(6_144); // [64, 64]  bf16: bytes [12,288 .. 20,480)
            let a_slab_s = shared::cvta_generic_to_shared_u32(a_slab as *const u8);
            let g_sh = sh_f32.add(5_120); // [64] f32: bytes [20,480 .. 20,736)
            let expg_sh = sh_f32.add(5_184); // [64] f32: bytes [20,736 .. 20,992)

            let warp_id = tid >> 5;
            let lane = tid & 31;
            let grp = lane >> 2;
            let th = lane & 3;
            let sr0 = warp_id * 16 + grp;
            let sr1 = sr0 + 8;
            let wm = warp_id >> 1; // 0..4 (16 rows/warp)
            let wn = warp_id & 1; // 0..2 (16 cols/warp = 2 x n8 -> 32 cols total)

            // Step 1: Cast persistent S_fp32 -> XOR-swizzled S_bf16[128, 32] + load G_sh/ExpG_sh.
            let lc0 = th * 2;
            let s_sw0 = swiz_u16_col(sr0, lc0, 32);
            let s_sw1 = swiz_u16_col(sr0, lc0 + 8, 32);
            let s_sw2 = swiz_u16_col(sr0, lc0 + 16, 32);
            let s_sw3 = swiz_u16_col(sr0, lc0 + 24, 32);
            *(s_bf16.add((sr0 * 32 + s_sw0) as usize) as *mut u32) = cvt_rn_bf16x2(s00, s01);
            *(s_bf16.add((sr1 * 32 + s_sw0) as usize) as *mut u32) = cvt_rn_bf16x2(s02, s03);
            *(s_bf16.add((sr0 * 32 + s_sw1) as usize) as *mut u32) = cvt_rn_bf16x2(s10, s11);
            *(s_bf16.add((sr1 * 32 + s_sw1) as usize) as *mut u32) = cvt_rn_bf16x2(s12, s13);
            *(s_bf16.add((sr0 * 32 + s_sw2) as usize) as *mut u32) = cvt_rn_bf16x2(s20, s21);
            *(s_bf16.add((sr1 * 32 + s_sw2) as usize) as *mut u32) = cvt_rn_bf16x2(s22, s23);
            *(s_bf16.add((sr0 * 32 + s_sw3) as usize) as *mut u32) = cvt_rn_bf16x2(s30, s31);
            *(s_bf16.add((sr1 * 32 + s_sw3) as usize) as *mut u32) = cvt_rn_bf16x2(s32, s33);

            let decay_ptr = lcx.ap::<f32>(W_DECAY) as *const f32;
            wy_load_chunk_g(
                decay_ptr,
                core::ptr::null(),
                g_sh,
                expg_sh,
                false,
                c,
                h,
                row0,
                live_rows,
                pq_log_decay,
                tid,
                &lcx,
            );

            let wy_base = (lcx.ap::<u16>(W_WY_SCRATCH) as *const u16)
                .add(((c * GDN_NUM_V_HEADS as u32 + h) as usize) * WY_TILE_U16);
            let wy_vec_ok = ((wy_base as usize) & 15) == 0;
            let conv_bf16 = lcx.ap::<u16>(W_CONV_BF16) as *const u16;
            let conv_f32 = lcx.ap::<f32>(W_QS) as *const f32;
            let conv_vec_ok = !conv_bf16.is_null() && ((conv_bf16 as usize) & 15) == 0;
            let h_qk = (h / GQA as u32) as usize;

            // Step 2: U_tilde [64, 32] = U_c - W_c @ S_bf16 (2 slabs of 64 cols, 2x A-fragment reuse).
            {
                let (mut u00, mut u01, mut u02, mut u03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut u10, mut u11, mut u12, mut u13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let w_src = wy_base.add(WY_OFF_W_U16);
                let mut d_slab = 0u32;
                while d_slab < 2 {
                    let d0 = (d_slab * 64) as usize;
                    if wy_vec_ok {
                        let mut idx8 = tid as usize;
                        while idx8 < 512 {
                            let r = (idx8 >> 3) as u32;
                            let d8 = ((idx8 & 7) << 3) as u32;
                            let sw_d8 = swiz_u16_col(r, d8, 64);
                            cp_async16(
                                a_slab.add((r * 64 + sw_d8) as usize) as *mut u8,
                                w_src.add(r as usize * 128 + d0 + d8 as usize) as *const u8,
                            );
                            idx8 += BLOCK;
                        }
                        cp_commit();
                        cp_wait(0);
                    } else {
                        let mut idx = tid as usize;
                        while idx < 2_048 {
                            let r = (idx >> 5) as u32;
                            let d2 = ((idx & 31) << 1) as u32;
                            let sw_d2 = swiz_u16_col(r, d2, 64);
                            *(a_slab.add((r * 64 + sw_d2) as usize) as *mut u32) =
                                *(w_src.add(r as usize * 128 + d0 + d2 as usize) as *const u32);
                            idx += BLOCK;
                        }
                    }
                    lcx.sync_n(BLOCK as u32);
                    if d_slab == 0 && tid < WY_CHUNK_C as u32 {
                        let u_pf = wy_base.add(WY_OFF_U_U16 + (tid as usize) * 128 + v0 as usize)
                            as *const u8;
                        cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") u_pf);
                    }

                    let mut kk = 0u32;
                    while kk < 64 {
                        let (a0, a1, a2, a3) = ldmatrix_a_row(a_slab, wm * 16, kk, 64, lane);
                        let sk = d_slab * 64 + kk;
                        let (b0, b1) = ldmatrix_b_row_trans(s_bf16, sk, wn * 16, 32, lane);
                        (u00, u01, u02, u03) =
                            mma_m16n8k16_bf16(u00, u01, u02, u03, a0, a1, a2, a3, b0, b1);
                        let (b0, b1) = ldmatrix_b_row_trans(s_bf16, sk, wn * 16 + 8, 32, lane);
                        (u10, u11, u12, u13) =
                            mma_m16n8k16_bf16(u10, u11, u12, u13, a0, a1, a2, a3, b0, b1);
                        kk += 16;
                    }
                    lcx.sync_n(BLOCK as u32);
                    d_slab += 1;
                }

                let u_src = wy_base.add(WY_OFF_U_U16);
                let or0 = wm * 16 + grp;
                let or1 = or0 + 8;
                let oc0 = wn * 16 + th * 2;
                let oc1 = oc0 + 8;
                let (ue00, uo00) = bf16x2_to_f32x2(
                    *(u_src.add(or0 as usize * 128 + (v0 + oc0) as usize) as *const u32),
                );
                let (ue10, uo10) = bf16x2_to_f32x2(
                    *(u_src.add(or1 as usize * 128 + (v0 + oc0) as usize) as *const u32),
                );
                let (ue01, uo01) = bf16x2_to_f32x2(
                    *(u_src.add(or0 as usize * 128 + (v0 + oc1) as usize) as *const u32),
                );
                let (ue11, uo11) = bf16x2_to_f32x2(
                    *(u_src.add(or1 as usize * 128 + (v0 + oc1) as usize) as *const u32),
                );
                let ut_sw0 = swiz_u16_col(or0, oc0, 32);
                let ut_sw1 = swiz_u16_col(or0, oc1, 32);
                *(ut_sh.add((or0 * 32 + ut_sw0) as usize) as *mut u32) =
                    cvt_rn_bf16x2(ue00 - u00, uo00 - u01);
                *(ut_sh.add((or1 * 32 + ut_sw0) as usize) as *mut u32) =
                    cvt_rn_bf16x2(ue10 - u02, uo10 - u03);
                *(ut_sh.add((or0 * 32 + ut_sw1) as usize) as *mut u32) =
                    cvt_rn_bf16x2(ue01 - u10, uo01 - u11);
                *(ut_sh.add((or1 * 32 + ut_sw1) as usize) as *mut u32) =
                    cvt_rn_bf16x2(ue11 - u12, uo11 - u13);
                lcx.sync_n(BLOCK as u32);
            }

            // Step 3: O [64, 32] = ((ExpG * Q_c) @ S_bf16 + P_qk @ U_tilde) * GDN_Q_SCALE -> b.gdn_out.
            {
                let (mut o00, mut o01, mut o02, mut o03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut o10, mut o11, mut o12, mut o13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let q_field_off = h_qk * GDN_HEAD_DIM;
                let mut d_slab = 0u32;
                while d_slab < 2 {
                    let d0 = (d_slab * 64) as usize;
                    if conv_vec_ok {
                        let mut idx8 = tid as usize;
                        while idx8 < 512 {
                            let r = (idx8 >> 3) as u32;
                            let d8 = ((idx8 & 7) << 3) as u32;
                            let local_t = c * WY_CHUNK_C as u32 + r;
                            let sw_d8 = swiz_u16_col(r, d8, 64);
                            let dst_s = a_slab_s + (r * 64 + sw_d8) * 2;
                            if local_t < live_rows {
                                let sc = *expg_sh.add(r as usize);
                                let (u0, u1, u2, u3) = super::ld_v4_u32(conv_bf16.add(
                                    (row0 + local_t) as usize * QKV_STRIDE
                                        + q_field_off
                                        + d0
                                        + d8 as usize,
                                ) as *const u32);
                                super::sts_v4_u32_s(
                                    dst_s,
                                    scale_bf16x2_u32(u0, sc),
                                    scale_bf16x2_u32(u1, sc),
                                    scale_bf16x2_u32(u2, sc),
                                    scale_bf16x2_u32(u3, sc),
                                );
                            } else {
                                super::sts_v4_u32_s(dst_s, 0, 0, 0, 0);
                            }
                            idx8 += BLOCK;
                        }
                    } else {
                        let mut idx = tid as usize;
                        while idx < 2_048 {
                            let r = (idx >> 5) as u32;
                            let d2 = ((idx & 31) << 1) as u32;
                            let local_t = c * WY_CHUNK_C as u32 + r;
                            let packed = if local_t < live_rows {
                                load_conv_pair_scaled_bf16x2(
                                    conv_bf16,
                                    conv_f32,
                                    (row0 + local_t) as usize,
                                    q_field_off,
                                    d0 + d2 as usize,
                                    *expg_sh.add(r as usize),
                                )
                            } else {
                                0u32
                            };
                            let sw_d2 = swiz_u16_col(r, d2, 64);
                            *(a_slab.add((r * 64 + sw_d2) as usize) as *mut u32) = packed;
                            idx += BLOCK;
                        }
                    }
                    lcx.sync_n(BLOCK as u32);
                    if d_slab == 0 && tid < WY_CHUNK_C as u32 {
                        let p_pf =
                            (wy_base.add(WY_OFF_P_U16) as *const u8).add((tid as usize) * 128);
                        cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") p_pf);
                    }

                    let mut kk = 0u32;
                    while kk < 64 {
                        let (a0, a1, a2, a3) = ldmatrix_a_row(a_slab, wm * 16, kk, 64, lane);
                        let sk = d_slab * 64 + kk;
                        let (b0, b1) = ldmatrix_b_row_trans(s_bf16, sk, wn * 16, 32, lane);
                        (o00, o01, o02, o03) =
                            mma_m16n8k16_bf16(o00, o01, o02, o03, a0, a1, a2, a3, b0, b1);
                        let (b0, b1) = ldmatrix_b_row_trans(s_bf16, sk, wn * 16 + 8, 32, lane);
                        (o10, o11, o12, o13) =
                            mma_m16n8k16_bf16(o10, o11, o12, o13, a0, a1, a2, a3, b0, b1);
                        kk += 16;
                    }
                    lcx.sync_n(BLOCK as u32);
                    d_slab += 1;
                }

                // += P_qk @ U_tilde (single pass in `a_slab[64, 64]`), overlapped with Step-4 `kdecay_sh[64]`.
                let p_src = wy_base.add(WY_OFF_P_U16);
                if wy_vec_ok {
                    let mut idx8 = tid as usize;
                    while idx8 < 512 {
                        let r = (idx8 >> 3) as u32;
                        let d8 = ((idx8 & 7) << 3) as u32;
                        let sw_d8 = swiz_u16_col(r, d8, 64);
                        cp_async16(
                            a_slab.add((r * 64 + sw_d8) as usize) as *mut u8,
                            p_src.add((r * 64 + d8) as usize) as *const u8,
                        );
                        idx8 += BLOCK;
                    }
                    cp_commit();
                } else {
                    let mut idx = tid as usize;
                    while idx < 2_048 {
                        let r = (idx >> 5) as u32;
                        let d2 = ((idx & 31) << 1) as u32;
                        let sw_d2 = swiz_u16_col(r, d2, 64);
                        *(a_slab.add((r * 64 + sw_d2) as usize) as *mut u32) =
                            *(p_src as *const u32).add(idx);
                        idx += BLOCK;
                    }
                }
                if tid < WY_CHUNK_C as u32 {
                    let g_last = *g_sh.add(WY_CHUNK_C - 1);
                    *expg_sh.add(tid as usize) = (g_last - *g_sh.add(tid as usize)).exp();
                }
                if wy_vec_ok {
                    cp_wait(0);
                }
                lcx.sync_n(BLOCK as u32);

                let kk_lim = (wm + 1) * 16; // P_qk is lower triangular
                let mut kk = 0u32;
                while kk < kk_lim {
                    let (a0, a1, a2, a3) = ldmatrix_a_row(a_slab, wm * 16, kk, 64, lane);
                    let (b0, b1) = ldmatrix_b_row_trans(ut_sh, kk, wn * 16, 32, lane);
                    (o00, o01, o02, o03) =
                        mma_m16n8k16_bf16(o00, o01, o02, o03, a0, a1, a2, a3, b0, b1);
                    let (b0, b1) = ldmatrix_b_row_trans(ut_sh, kk, wn * 16 + 8, 32, lane);
                    (o10, o11, o12, o13) =
                        mma_m16n8k16_bf16(o10, o11, o12, o13, a0, a1, a2, a3, b0, b1);
                    kk += 16;
                }

                let out_ptr = lcx.ap::<f32>(W_OUT);
                let or0 = wm * 16 + grp;
                let or1 = or0 + 8;
                let oc0 = wn * 16 + th * 2;
                let oc1 = oc0 + 8;
                let t0 = c * WY_CHUNK_C as u32 + or0;
                let t1 = c * WY_CHUNK_C as u32 + or1;
                if t0 < live_rows {
                    let base = (row0 + t0) as usize * V_STRIDE + (h * 128 + v0) as usize;
                    st_b64(out_ptr.add(base + oc0 as usize), o00 * GDN_Q_SCALE, o01 * GDN_Q_SCALE);
                    st_b64(out_ptr.add(base + oc1 as usize), o10 * GDN_Q_SCALE, o11 * GDN_Q_SCALE);
                }
                if t1 < live_rows {
                    let base = (row0 + t1) as usize * V_STRIDE + (h * 128 + v0) as usize;
                    st_b64(out_ptr.add(base + oc0 as usize), o02 * GDN_Q_SCALE, o03 * GDN_Q_SCALE);
                    st_b64(out_ptr.add(base + oc1 as usize), o12 * GDN_Q_SCALE, o13 * GDN_Q_SCALE);
                }
                lcx.sync_n(BLOCK as u32);
            }
        }

        // Fence Step 3 -> Step 4: drop Step 1..3 pointers/accumulators (`0/0/0 B` spills).
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") g_u,
            inout("+r") hv,
            inout("+r") tid,
            inout("+r") row0,
            inout("+r") live_rows,
            inout("+r") ntp,
            inout("+r") c,
            inout("+f") s00, inout("+f") s01, inout("+f") s02, inout("+f") s03,
            inout("+f") s10, inout("+f") s11, inout("+f") s12, inout("+f") s13,
            inout("+f") s20, inout("+f") s21, inout("+f") s22, inout("+f") s23,
            inout("+f") s30, inout("+f") s31, inout("+f") s32, inout("+f") s33,
            clobber("memory"),
        );

        // Step 4 (Single-Pass 8-Warp): `S_fp32 = exp(G_last) * S_fp32 + K_hat^T @ U_tilde`
        // reusing dead `s_bf16 + a_slab` as `16,384 B` `khat_sh[64, 128]` with `4x` A-frag reuse.
        {
            let h = hv >> 8;
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let sh_f32 = lcx.sh_f32(0);
            let sh_u16 = sh_f32 as *mut u16;
            let ut_sh = sh_u16 as *const u16; // [64, 32]  bf16: bytes [0 .. 4,096)
            let khat_sh = sh_u16.add(2_048); // [64, 128] bf16: bytes [4,096 .. 20,480)
            let khat_sh_s = shared::cvta_generic_to_shared_u32(khat_sh as *const u8);
            let g_sh = sh_f32.add(5_120); // [64] f32: bytes [20,480 .. 20,736)
            let kdecay_sh = sh_f32.add(5_184); // [64] f32: precomputed exp(G_last - G_c[r])

            let g_last = *g_sh.add(WY_CHUNK_C - 1);
            let chunk_decay = g_last.exp();
            s00 *= chunk_decay; s01 *= chunk_decay; s02 *= chunk_decay; s03 *= chunk_decay;
            s10 *= chunk_decay; s11 *= chunk_decay; s12 *= chunk_decay; s13 *= chunk_decay;
            s20 *= chunk_decay; s21 *= chunk_decay; s22 *= chunk_decay; s23 *= chunk_decay;
            s30 *= chunk_decay; s31 *= chunk_decay; s32 *= chunk_decay; s33 *= chunk_decay;

            let conv_bf16 = lcx.ap::<u16>(W_CONV_BF16) as *const u16;
            let conv_f32 = lcx.ap::<f32>(W_QS) as *const f32;
            let conv_vec_ok = !conv_bf16.is_null() && ((conv_bf16 as usize) & 15) == 0;
            let h_qk = (h / GQA as u32) as usize;
            let k_field_off = QK_STRIDE + h_qk * GDN_HEAD_DIM;
            if conv_vec_ok {
                let mut idx8 = tid as usize;
                while idx8 < 1_024 {
                    let r = (idx8 >> 4) as u32;
                    let d8 = ((idx8 & 15) << 3) as u32;
                    let local_t = c * WY_CHUNK_C as u32 + r;
                    let sw_d8 = swiz_u16_col(r, d8, 128);
                    let dst_s = khat_sh_s + (r * 128 + sw_d8) * 2;
                    if local_t < live_rows {
                        let sc = *kdecay_sh.add(r as usize);
                        let (u0, u1, u2, u3) = super::ld_v4_u32(conv_bf16.add(
                            (row0 + local_t) as usize * QKV_STRIDE + k_field_off + d8 as usize,
                        ) as *const u32);
                        super::sts_v4_u32_s(
                            dst_s,
                            scale_bf16x2_u32(u0, sc),
                            scale_bf16x2_u32(u1, sc),
                            scale_bf16x2_u32(u2, sc),
                            scale_bf16x2_u32(u3, sc),
                        );
                    } else {
                        super::sts_v4_u32_s(dst_s, 0, 0, 0, 0);
                    }
                    idx8 += BLOCK;
                }
            } else {
                let mut idx = tid as usize;
                while idx < 4_096 {
                    let r = (idx >> 6) as u32;
                    let d2 = ((idx & 63) << 1) as u32;
                    let local_t = c * WY_CHUNK_C as u32 + r;
                    let packed = if local_t < live_rows {
                        load_conv_pair_scaled_bf16x2(
                            conv_bf16,
                            conv_f32,
                            (row0 + local_t) as usize,
                            k_field_off,
                            d2 as usize,
                            *kdecay_sh.add(r as usize),
                        )
                    } else {
                        0u32
                    };
                    let sw_d2 = swiz_u16_col(r, d2, 128);
                    *(khat_sh.add((r * 128 + sw_d2) as usize) as *mut u32) = packed;
                    idx += BLOCK;
                }
            }
            lcx.sync_n(BLOCK as u32);
            if c + 1 < (ntp >> 1) && tid < 128 {
                let w_next_pf = ((lcx.ap::<u16>(W_WY_SCRATCH) as *const u16).add(
                    (((c + 1) * GDN_NUM_V_HEADS as u32 + h) as usize) * WY_TILE_U16 + WY_OFF_W_U16,
                ) as *const u8)
                    .add((tid as usize) * 128);
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_next_pf);
            }
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let m0 = warp_id * 16;
            let mut kk = 0u32;
            while kk < 64 {
                let (a0, a1, a2, a3) = ldmatrix_a_trans(khat_sh, kk, m0, 128, lane);
                let (b0, b1) = ldmatrix_b_row_trans(ut_sh, kk, 0, 32, lane);
                (s00, s01, s02, s03) =
                    mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
                let (b0, b1) = ldmatrix_b_row_trans(ut_sh, kk, 8, 32, lane);
                (s10, s11, s12, s13) =
                    mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
                let (b0, b1) = ldmatrix_b_row_trans(ut_sh, kk, 16, 32, lane);
                (s20, s21, s22, s23) =
                    mma_m16n8k16_bf16(s20, s21, s22, s23, a0, a1, a2, a3, b0, b1);
                let (b0, b1) = ldmatrix_b_row_trans(ut_sh, kk, 24, 32, lane);
                (s30, s31, s32, s33) =
                    mma_m16n8k16_bf16(s30, s31, s32, s33, a0, a1, a2, a3, b0, b1);
                kk += 16;
            }
            lcx.sync_n(BLOCK as u32);
        }
        c += 1;
    }

    // Write persistent FP32 state S[128, 32] back ONCE after chunk NT - 1.
    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    if lcx.a64(super::fused::VGDN_SKIP_WRITE) == 0 {
        let h = hv >> 8;
        let v0 = hv & 0xFF;
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let grp = lane >> 2;
        let th = lane & 3;
        let sr0 = warp_id * 16 + grp;
        let sr1 = sr0 + 8;
        let c0 = v0 + th * 2;
        let s = lcx
            .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32) as usize);
        st_b32_f32_as_bf16(s.add((sr0 * 128 + c0) as usize), s00, s01);
        st_b32_f32_as_bf16(s.add((sr1 * 128 + c0) as usize), s02, s03);
        st_b32_f32_as_bf16(s.add((sr0 * 128 + c0 + 8) as usize), s10, s11);
        st_b32_f32_as_bf16(s.add((sr1 * 128 + c0 + 8) as usize), s12, s13);
        st_b32_f32_as_bf16(s.add((sr0 * 128 + c0 + 16) as usize), s20, s21);
        st_b32_f32_as_bf16(s.add((sr1 * 128 + c0 + 16) as usize), s22, s23);
        st_b32_f32_as_bf16(s.add((sr0 * 128 + c0 + 24) as usize), s30, s31);
        st_b32_f32_as_bf16(s.add((sr1 * 128 + c0 + 24) as usize), s32, s33);
    }
}

/// Module C Phase 2 (High-Precision TF32 `m16n8k8` opt-in via `PS_WY_FLAGS & 2 != 0`,
/// `BV = 16`, `384` tiles, `rel_l2 ~ 4.4e-4`, `20,992 B` SMEM, `~56` GPRs, `0` spills).
#[inline(always)]
unsafe fn wy_phase2_tf32_tile(
    mut args_u: u64,
    mut g_u: u32,
    mut h: u32,
    mut v0: u32,
    mut tid: u32,
    mut row0: u32,
    mut live_rows: u32,
    mut nt: u32,
    mut pq_log_decay: u32,
) {
    let warp_id = tid >> 5;
    let lane = tid & 31;
    let grp = lane >> 2;
    let th = lane & 3;
    let sr0 = warp_id * 16 + grp;
    let sr1 = sr0 + 8;

    let (mut s00, mut s01, mut s02, mut s03, mut s10, mut s11, mut s12, mut s13) = {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let s = lcx
            .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32) as usize);
        let c0 = v0 + th * 2;
        let (a0, a1) = ld_cs_v2_bf16_as_f32(s.add((sr0 * 128 + c0) as usize));
        let (a2, a3) = ld_cs_v2_bf16_as_f32(s.add((sr1 * 128 + c0) as usize));
        let (b0, b1) = ld_cs_v2_bf16_as_f32(s.add((sr0 * 128 + c0 + 8) as usize));
        let (b2, b3) = ld_cs_v2_bf16_as_f32(s.add((sr1 * 128 + c0 + 8) as usize));
        (a0, a1, a2, a3, b0, b1, b2, b3)
    };

    let mut c = 0u32;
    while c < nt {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") g_u,
            inout("+r") h,
            inout("+r") v0,
            inout("+r") tid,
            inout("+r") row0,
            inout("+r") live_rows,
            inout("+r") nt,
            inout("+r") pq_log_decay,
            inout("+r") c,
            inout("+f") s00,
            inout("+f") s01,
            inout("+f") s02,
            inout("+f") s03,
            inout("+f") s10,
            inout("+f") s11,
            inout("+f") s12,
            inout("+f") s13,
            clobber("memory"),
        );

        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sh_f32 = lcx.sh_f32(0);
        let s_f32 = sh_f32; // [128, 16] f32: [0 .. 2,048) = 8,192 B
        let ut_f32 = sh_f32.add(2_048); // [64, 16]  f32: [2,048 .. 3,072) = 4,096 B
        let a_f32 = sh_f32.add(3_072); // [64, 32]  f32: [3,072 .. 5,120) = 8,192 B
        let g_sh = sh_f32.add(5_120);
        let expg_sh = sh_f32.add(5_184);

        let warp_id = tid >> 5;
        let lane = tid & 31;
        let grp = lane >> 2;
        let th = lane & 3;
        let sr0 = warp_id * 16 + grp;
        let sr1 = sr0 + 8;
        let wm = warp_id >> 1; // 0..4
        let wn = warp_id & 1; // 0..2 (1 x n8 = 8 cols/warp)

        let lc0 = th * 2;
        *s_f32.add((sr0 * 16 + lc0) as usize) = s00;
        *s_f32.add((sr0 * 16 + lc0 + 1) as usize) = s01;
        *s_f32.add((sr1 * 16 + lc0) as usize) = s02;
        *s_f32.add((sr1 * 16 + lc0 + 1) as usize) = s03;
        *s_f32.add((sr0 * 16 + lc0 + 8) as usize) = s10;
        *s_f32.add((sr0 * 16 + lc0 + 9) as usize) = s11;
        *s_f32.add((sr1 * 16 + lc0 + 8) as usize) = s12;
        *s_f32.add((sr1 * 16 + lc0 + 9) as usize) = s13;

        let decay_ptr = lcx.ap::<f32>(W_DECAY) as *const f32;
        wy_load_chunk_g(
            decay_ptr,
            core::ptr::null(),
            g_sh,
            expg_sh,
            false,
            c,
            h,
            row0,
            live_rows,
            pq_log_decay != 0,
            tid,
            &lcx,
        );
        lcx.sync_n(BLOCK as u32);

        let wy_base = (lcx.ap::<u16>(W_WY_SCRATCH) as *const u16)
            .add(((c * GDN_NUM_V_HEADS as u32 + h) as usize) * WY_TILE_U16);
        let conv_bf16 = lcx.ap::<u16>(W_CONV_BF16) as *const u16;
        let conv_f32 = lcx.ap::<f32>(W_QS) as *const f32;
        let h_qk = (h / GQA as u32) as usize;

        // Step 2: U_tilde [64, 16] = U_c - W_c @ S_f32 (4 slabs of 32).
        {
            let (mut u0, mut u1, mut u2, mut u3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let w_src = wy_base.add(WY_OFF_W_U16);
            let mut d_slab = 0u32;
            while d_slab < 4 {
                let d0 = (d_slab * 32) as usize;
                let mut idx = tid as usize;
                while idx < 1_024 {
                    let r = idx >> 4;
                    let d2 = (idx & 15) << 1;
                    let (e, o) = bf16x2_to_f32x2(*(w_src.add(r * 128 + d0 + d2) as *const u32));
                    *a_f32.add(r * 32 + d2) = e;
                    *a_f32.add(r * 32 + d2 + 1) = o;
                    idx += BLOCK;
                }
                lcx.sync_n(BLOCK as u32);
                let mut kk = 0u32;
                while kk < 32 {
                    let ar0 = wm * 16 + grp;
                    let ar1 = ar0 + 8;
                    let a0 = f32_to_tf32(*a_f32.add((ar0 * 32 + kk + th) as usize));
                    let a1 = f32_to_tf32(*a_f32.add((ar1 * 32 + kk + th) as usize));
                    let a2 = f32_to_tf32(*a_f32.add((ar0 * 32 + kk + th + 4) as usize));
                    let a3 = f32_to_tf32(*a_f32.add((ar1 * 32 + kk + th + 4) as usize));
                    let bk0 = d_slab * 32 + kk + th;
                    let b0 = f32_to_tf32(*s_f32.add((bk0 * 16 + wn * 8 + grp) as usize));
                    let b1 = f32_to_tf32(*s_f32.add(((bk0 + 4) * 16 + wn * 8 + grp) as usize));
                    (u0, u1, u2, u3) = mma_m16n8k8_tf32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
                    kk += 8;
                }
                lcx.sync_n(BLOCK as u32);
                d_slab += 1;
            }
            let u_src = wy_base.add(WY_OFF_U_U16);
            let or0 = wm * 16 + grp;
            let or1 = or0 + 8;
            let oc0 = wn * 8 + th * 2;
            let (ue0, uo0) = bf16x2_to_f32x2(
                *(u_src.add(or0 as usize * 128 + (v0 + oc0) as usize) as *const u32),
            );
            let (ue1, uo1) = bf16x2_to_f32x2(
                *(u_src.add(or1 as usize * 128 + (v0 + oc0) as usize) as *const u32),
            );
            *ut_f32.add((or0 * 16 + oc0) as usize) = ue0 - u0;
            *ut_f32.add((or0 * 16 + oc0 + 1) as usize) = uo0 - u1;
            *ut_f32.add((or1 * 16 + oc0) as usize) = ue1 - u2;
            *ut_f32.add((or1 * 16 + oc0 + 1) as usize) = uo1 - u3;
            lcx.sync_n(BLOCK as u32);
        }

        // Step 3: O [64, 16] = ((ExpG * Q_c) @ S_f32 + P_qk @ U_tilde) * GDN_Q_SCALE.
        {
            let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let q_field_off = h_qk * GDN_HEAD_DIM;
            let mut d_slab = 0u32;
            while d_slab < 4 {
                let d0 = (d_slab * 32) as usize;
                let mut idx = tid as usize;
                while idx < 1_024 {
                    let r = (idx >> 4) as u32;
                    let d2 = (idx & 15) << 1;
                    let local_t = c * WY_CHUNK_C as u32 + r;
                    let (e, o) = if local_t < live_rows {
                        let sc = *expg_sh.add(r as usize);
                        let (qe, qo) = load_conv_pair_f32(
                            conv_bf16,
                            conv_f32,
                            (row0 + local_t) as usize,
                            q_field_off,
                            d0 + d2,
                        );
                        (qe * sc, qo * sc)
                    } else {
                        (0.0f32, 0.0f32)
                    };
                    *a_f32.add(r as usize * 32 + d2) = e;
                    *a_f32.add(r as usize * 32 + d2 + 1) = o;
                    idx += BLOCK;
                }
                lcx.sync_n(BLOCK as u32);
                let mut kk = 0u32;
                while kk < 32 {
                    let ar0 = wm * 16 + grp;
                    let ar1 = ar0 + 8;
                    let a0 = f32_to_tf32(*a_f32.add((ar0 * 32 + kk + th) as usize));
                    let a1 = f32_to_tf32(*a_f32.add((ar1 * 32 + kk + th) as usize));
                    let a2 = f32_to_tf32(*a_f32.add((ar0 * 32 + kk + th + 4) as usize));
                    let a3 = f32_to_tf32(*a_f32.add((ar1 * 32 + kk + th + 4) as usize));
                    let bk0 = d_slab * 32 + kk + th;
                    let b0 = f32_to_tf32(*s_f32.add((bk0 * 16 + wn * 8 + grp) as usize));
                    let b1 = f32_to_tf32(*s_f32.add(((bk0 + 4) * 16 + wn * 8 + grp) as usize));
                    (o0, o1, o2, o3) = mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
                    kk += 8;
                }
                lcx.sync_n(BLOCK as u32);
                d_slab += 1;
            }

            let p_src = wy_base.add(WY_OFF_P_U16);
            let mut p_slab = 0u32;
            while p_slab < 2 {
                let p0 = (p_slab * 32) as usize;
                let mut idx = tid as usize;
                while idx < 1_024 {
                    let r = idx >> 4;
                    let d2 = (idx & 15) << 1;
                    let (e, o) = bf16x2_to_f32x2(*(p_src.add(r * 64 + p0 + d2) as *const u32));
                    *a_f32.add(r * 32 + d2) = e;
                    *a_f32.add(r * 32 + d2 + 1) = o;
                    idx += BLOCK;
                }
                lcx.sync_n(BLOCK as u32);
                let mut kk = 0u32;
                while kk < 32 {
                    let ar0 = wm * 16 + grp;
                    let ar1 = ar0 + 8;
                    let a0 = f32_to_tf32(*a_f32.add((ar0 * 32 + kk + th) as usize));
                    let a1 = f32_to_tf32(*a_f32.add((ar1 * 32 + kk + th) as usize));
                    let a2 = f32_to_tf32(*a_f32.add((ar0 * 32 + kk + th + 4) as usize));
                    let a3 = f32_to_tf32(*a_f32.add((ar1 * 32 + kk + th + 4) as usize));
                    let bk0 = p_slab * 32 + kk + th;
                    let b0 = f32_to_tf32(*ut_f32.add((bk0 * 16 + wn * 8 + grp) as usize));
                    let b1 = f32_to_tf32(*ut_f32.add(((bk0 + 4) * 16 + wn * 8 + grp) as usize));
                    (o0, o1, o2, o3) = mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
                    kk += 8;
                }
                lcx.sync_n(BLOCK as u32);
                p_slab += 1;
            }

            let out_ptr = lcx.ap::<f32>(W_OUT);
            let or0 = wm * 16 + grp;
            let or1 = or0 + 8;
            let oc0 = wn * 8 + th * 2;
            let t0 = c * WY_CHUNK_C as u32 + or0;
            let t1 = c * WY_CHUNK_C as u32 + or1;
            if t0 < live_rows {
                let row_off = (row0 + t0) as usize * V_STRIDE + (h * 128 + v0 + oc0) as usize;
                st_b64(out_ptr.add(row_off), o0 * GDN_Q_SCALE, o1 * GDN_Q_SCALE);
            }
            if t1 < live_rows {
                let row_off = (row0 + t1) as usize * V_STRIDE + (h * 128 + v0 + oc0) as usize;
                st_b64(out_ptr.add(row_off), o2 * GDN_Q_SCALE, o3 * GDN_Q_SCALE);
            }
        }

        // Step 4: S_fp32 = exp(G_last) * S_fp32 + K_hat^T @ U_tilde (4 slabs of 32 dims).
        let g_last = *g_sh.add(WY_CHUNK_C - 1);
        let chunk_decay = g_last.exp();
        s00 *= chunk_decay;
        s01 *= chunk_decay;
        s02 *= chunk_decay;
        s03 *= chunk_decay;
        s10 *= chunk_decay;
        s11 *= chunk_decay;
        s12 *= chunk_decay;
        s13 *= chunk_decay;

        let k_field_off = QK_STRIDE + h_qk * GDN_HEAD_DIM;
        let mut d_slab = 0u32;
        while d_slab < 4 {
            let d0 = (d_slab * 32) as usize;
            let mut idx = tid as usize;
            while idx < 1_024 {
                let r = (idx >> 4) as u32;
                let d2 = (idx & 15) << 1;
                let local_t = c * WY_CHUNK_C as u32 + r;
                let (e, o) = if local_t < live_rows {
                    let sc = (g_last - *g_sh.add(r as usize)).exp();
                    let (ke, ko) = load_conv_pair_f32(
                        conv_bf16,
                        conv_f32,
                        (row0 + local_t) as usize,
                        k_field_off,
                        d0 + d2,
                    );
                    (ke * sc, ko * sc)
                } else {
                    (0.0f32, 0.0f32)
                };
                *a_f32.add(r as usize * 32 + d2) = e;
                *a_f32.add(r as usize * 32 + d2 + 1) = o;
                idx += BLOCK;
            }
            lcx.sync_n(BLOCK as u32);
            if (warp_id >> 1) == d_slab {
                let m0 = (warp_id & 1) * 16;
                let mut kk = 0u32;
                while kk < 64 {
                    let a0 = f32_to_tf32(*a_f32.add(((kk + th) * 32 + m0 + grp) as usize));
                    let a1 = f32_to_tf32(*a_f32.add(((kk + th) * 32 + m0 + grp + 8) as usize));
                    let a2 = f32_to_tf32(*a_f32.add(((kk + th + 4) * 32 + m0 + grp) as usize));
                    let a3 = f32_to_tf32(*a_f32.add(((kk + th + 4) * 32 + m0 + grp + 8) as usize));
                    let b0 = f32_to_tf32(*ut_f32.add(((kk + th) * 16 + grp) as usize));
                    let b1 = f32_to_tf32(*ut_f32.add(((kk + th + 4) * 16 + grp) as usize));
                    (s00, s01, s02, s03) =
                        mma_m16n8k8_tf32(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
                    let b0 = f32_to_tf32(*ut_f32.add(((kk + th) * 16 + 8 + grp) as usize));
                    let b1 = f32_to_tf32(*ut_f32.add(((kk + th + 4) * 16 + 8 + grp) as usize));
                    (s10, s11, s12, s13) =
                        mma_m16n8k8_tf32(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
                    kk += 8;
                }
            }
            lcx.sync_n(BLOCK as u32);
            d_slab += 1;
        }
        c += 1;
    }

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    if lcx.a64(super::fused::VGDN_SKIP_WRITE) == 0 {
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let grp = lane >> 2;
        let th = lane & 3;
        let sr0 = warp_id * 16 + grp;
        let sr1 = sr0 + 8;
        let c0 = v0 + th * 2;
        let s = lcx
            .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32) as usize);
        st_b32_f32_as_bf16(s.add((sr0 * 128 + c0) as usize), s00, s01);
        st_b32_f32_as_bf16(s.add((sr1 * 128 + c0) as usize), s02, s03);
        st_b32_f32_as_bf16(s.add((sr0 * 128 + c0 + 8) as usize), s10, s11);
        st_b32_f32_as_bf16(s.add((sr1 * 128 + c0 + 8) as usize), s12, s13);
    }
}

/// Module C Phase 3: Embarrassingly-Parallel Warp-Shuffle RMSNorm + exact `sigmoid(z)` (`:313`)
/// + optional fused `k32` MXFP8 quantization (`b.gdn_out_e4m3` + `b.gdn_out_sc`).
/// `0 B` SMEM, `0` CTA barriers, `~28` GPRs (`0` spills).
#[inline(always)]
unsafe fn wy_phase3_norm_gate_quant(
    args_u: u64,
    g_u: u32,
    bx: u32,
    tid: u32,
    row0: u32,
    live_rows: u32,
) {
    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let out = lcx.ap::<f32>(W_OUT);
    let z = lcx.ap::<f32>(W_Z) as *const f32;
    let gtab = lcx.a64(W_GAMMA) as *const u64;
    let gamma = (*gtab.add(g_u as usize)) as *const f32;
    let out_e4m3 = lcx.ap::<u8>(W_OUT_E4M3);
    let out_sc = lcx.ap::<u8>(W_OUT_SC);
    let emit_e4m3 = !out_e4m3.is_null() && !out_sc.is_null();

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let (gm0, gm1, gm2, gm3) = ld_v4_f32(gamma.add((lane * 4) as usize));
    let total_items = live_rows * GDN_NUM_V_HEADS as u32;
    let stride_warps = (FUSED_CTAS as u32) * 8; // 3,008 warps
    let mut item = bx * 8 + warp_id;
    while item < total_items {
        let next_item = item + stride_warps;
        if next_item < total_items && lane == 0 {
            let n_tok = next_item / GDN_NUM_V_HEADS as u32;
            let n_h = next_item - n_tok * GDN_NUM_V_HEADS as u32;
            let n_off = (row0 + n_tok) as usize * V_STRIDE + (n_h * 128) as usize;
            super::prefetch_wt_l2_4x(out.add(n_off) as *const u8);
            super::prefetch_wt_l2_4x(z.add(n_off) as *const u8);
        }
        let tok_local = item / GDN_NUM_V_HEADS as u32;
        let h = item - tok_local * GDN_NUM_V_HEADS as u32;
        let row = (row0 + tok_local) as usize;
        let off = row * V_STRIDE + (h * 128 + lane * 4) as usize;

        let (o0, o1, o2, o3) = ld_v4_f32(out.add(off));
        let (z0, z1, z2, z3) = ld_v4_f32(z.add(off));
        let sq = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
        let sum_sq = warp::reduce_sum_f32(sq);
        let rms = 1.0f32 / (sum_sq * (1.0f32 / (GDN_HEAD_DIM as f32)) + GDN_NORM_EPS).sqrt();

        // Exact `sigmoid(z)` per `fused_st_gdn_step.rs:313` (NOT SiLU!).
        let y0 = o0 * rms * gm0 * sigmoid(z0);
        let y1 = o1 * rms * gm1 * sigmoid(z1);
        let y2 = o2 * rms * gm2 * sigmoid(z2);
        let y3 = o3 * rms * gm3 * sigmoid(z3);
        st_v4_f32(out.add(off), y0, y1, y2, y3);

        if emit_e4m3 {
            // 8 consecutive lanes x 4 dims = 32 contiguous elements = 1 exact k32 MXFP8 block.
            let mut amax = finite_abs_max(0.0f32, y0);
            amax = finite_abs_max(amax, y1);
            amax = finite_abs_max(amax, y2);
            amax = finite_abs_max(amax, y3);
            amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 1));
            amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 2));
            amax = fmax_f32(amax, warp::shuffle_xor_f32(amax, 4));
            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
            let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
            let s0 = if y0.is_finite() { y0 * qsc } else { 0.0f32 };
            let s1 = if y1.is_finite() { y1 * qsc } else { 0.0f32 };
            let s2 = if y2.is_finite() { y2 * qsc } else { 0.0f32 };
            let s3 = if y3.is_finite() { y3 * qsc } else { 0.0f32 };
            let p01 = super::prompt_mma::pm_cvt_e4m3x2(s0, s1) as u32;
            let p23 = super::prompt_mma::pm_cvt_e4m3x2(s2, s3) as u32;
            *(out_e4m3.add(off) as *mut u32) = p01 | (p23 << 16);
            if (lane & 7) == 0 {
                let k_blk = (h * 4 + (lane >> 3)) as usize;
                *out_sc.add(row * 192 + k_blk) = sb;
            }
        }
        item += stride_warps;
    }
}

/// Orchestrates all 3 WY Chunked GDN TC phases inside `P_GDN_STEP::run_pre` using `2`
/// dynamic `sub_bar_sync` calls (`d_pre_sub_{done,grp}` -> `N_BOUND_PREFILL_48 = 785` unchanged!).
/// Tight lifetime scopes + `ptx_asm!` fences keep only `(args_u, g_u, bx, tid, sub_target)` live
/// across Phase 1 / Sub-Barrier 1 / Phase 2 / Sub-Barrier 2 (`0/0/0 B` `.local` spills).
#[inline(always)]
unsafe fn gdn_pre_wy_run(mut args_u: u64, mut g_u: u32, mut bx: u32, mut tid: u32) {
    // Load `sub_done` ONLY to floor-snap `sub_target` to a multiple of `FUSED_INC` (`47`);
    // drop `sub_done`/`sub_grp` immediately before Phase 1 (`#1589` 0-spill fix).
    let mut sub_target = {
        let lcx0 = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sub_done0 = lcx0.ap::<u64>(W_SUB_DONE);
        (super::ld_relaxed_gpu_u64(sub_done0) / super::fused::FUSED_INC) * super::fused::FUSED_INC
    };

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") bx,
        inout("+r") tid,
        inout("+l") sub_target,
        clobber("memory"),
    );

    // Phase 1 (`#1525` P2 #9): NT * 16 QK-head-deduplicated prep CTAs (`256` @ W=1024 -> 1 wave, 0 tail).
    {
        let mut vb = bx;
        loop {
            let lcx1 = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let live_p1 = lcx1.a64(W_TREAL) as u32;
            let p1_total =
                ((live_p1 + (WY_CHUNK_C as u32 - 1)) / (WY_CHUNK_C as u32)) * GDN_NUM_QK_HEADS as u32;
            if vb >= p1_total {
                break;
            }
            let c = vb / GDN_NUM_QK_HEADS as u32;
            let h_qk = vb % GDN_NUM_QK_HEADS as u32;
            wy_phase1_qk_group(args_u, c, h_qk, tid);
            vb += FUSED_CTAS as u32;
        }
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") bx,
        inout("+r") tid,
        inout("+l") sub_target,
        clobber("memory"),
    );

    // Sub-Barrier 1: Phase 1 -> Phase 2 (reload `sub_done`/`sub_grp` right here; all 376 CTAs arrive).
    {
        let lcx1b = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sub_done1 = lcx1b.ap::<u64>(W_SUB_DONE);
        let sub_grp1 = lcx1b.ap::<u64>(W_SUB_GRP);
        super::sub_bar_sync(
            bx as usize,
            tid as usize,
            sub_done1,
            sub_grp1,
            &mut sub_target,
        );
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") bx,
        inout("+r") tid,
        inout("+l") sub_target,
        clobber("memory"),
    );

    // Phase 2: Inter-chunk recurrence + output readout (`BV = 16`, `384` CTAs for both BF16 & TF32).
    // Reload `row0`, `live_rows`, `nt`, `pq_log_decay`, `wy_tf32` fresh after Sub-Barrier 1.
    {
        let lcx2p = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let row0 = lcx2p.a64(W_T0) as u32;
        let live_rows = lcx2p.a64(W_TREAL) as u32;
        let nt = (live_rows + (WY_CHUNK_C as u32 - 1)) / (WY_CHUNK_C as u32);
        let pq_log_decay = if (lcx2p.a64(PQ_FLAGS_SLOT) & 4) != 0 {
            1u32
        } else {
            0u32
        };
        let wy_tf32 = (lcx2p.a64(W_WY_FLAGS) & 2) != 0;
        if !wy_tf32 {
            // Stage-7C `BV = 32` 1-wave fix: `48 x 4 = 192` CTAs (`<= 376` -> 0 Wave-2 cliff!).
            let mut t = bx;
            while t < 192 {
                let h = t >> 2;
                let v0 = (t & 3) * 32;
                wy_phase2_bf16_bv32_tile(
                    args_u,
                    g_u,
                    h,
                    v0,
                    tid,
                    row0,
                    live_rows,
                    nt,
                    pq_log_decay,
                );
                t += FUSED_CTAS as u32;
            }
        } else {
            let mut t = bx;
            while t < 384 {
                let h = t >> 3;
                let v0 = (t & 7) * 16;
                wy_phase2_tf32_tile(args_u, g_u, h, v0, tid, row0, live_rows, nt, pq_log_decay);
                t += FUSED_CTAS as u32;
            }
        }
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") bx,
        inout("+r") tid,
        inout("+l") sub_target,
        clobber("memory"),
    );

    // Sub-Barrier 2: Phase 2 -> Phase 3 (all 376 CTAs arrive unconditionally).
    {
        let lcx2 = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let sub_done2 = lcx2.ap::<u64>(W_SUB_DONE);
        let sub_grp2 = lcx2.ap::<u64>(W_SUB_GRP);
        super::sub_bar_sync(
            bx as usize,
            tid as usize,
            sub_done2,
            sub_grp2,
            &mut sub_target,
        );
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") bx,
        inout("+r") tid,
        clobber("memory"),
    );

    // Phase 3: Warp-shuffle RMSNorm + exact `sigmoid(z)` + fused `k32` MXFP8 quantization.
    // Reload `row0`/`live_rows` fresh after Sub-Barrier 2 (`sub_target` already dead).
    let lcx3 = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let row0_3 = lcx3.a64(W_T0) as u32;
    let live_rows_3 = lcx3.a64(W_TREAL) as u32;
    wy_phase3_norm_gate_quant(args_u, g_u, bx, tid, row0_3, live_rows_3);
}

#[inline(always)]
unsafe fn pre_inputs_bad(cx: &Ctx, g_u: u32) -> bool {
    let v_conv_stride = cx.a64(super::fused::VGDN_CONV_STRIDE);
    let v_stat_stride = cx.a64(super::fused::VGDN_STAT_STRIDE);
    let w_rows_max = if v_conv_stride != 0 || v_stat_stride != 0 {
        super::fused::VERIFY_ROWS_MAX as u64
    } else {
        PRE_W_MAX as u64
    };
    let live_rows = cx.a64(W_TREAL);
    let gtab = cx.a64(W_GAMMA) as *const u64;
    let qs_w = cx.a64(W_QS);
    let ks_w = cx.a64(W_KS);
    let vs_w = cx.a64(W_VS);
    let state_w = cx.a64(W_STATE);
    let out_raw = cx.ap::<f32>(W_OUT);
    let decay_w = cx.a64(W_DECAY);
    let beta_w = cx.a64(W_BETA);
    let z_raw = cx.ap::<f32>(W_Z);
    let nctr_raw = cx.ap::<u64>(W_NCTR);

    let gamma_ptr = if gtab.is_null() {
        core::ptr::null()
    } else {
        (*gtab.add(g_u as usize)) as *const f32
    };
    let bad = qs_w == 0
        || ks_w == 0
        || vs_w == 0
        || z_raw.is_null()
        || state_w == 0
        || out_raw.is_null()
        || decay_w == 0
        || beta_w == 0
        || gamma_ptr.is_null()
        || nctr_raw.is_null()
        || live_rows == 0
        || live_rows > w_rows_max;
    let fields_bad = !bad
        && (ks_w != qs_w + (QK_STRIDE as u64) * F32_BYTES
            || vs_w != qs_w + (2 * QK_STRIDE as u64) * F32_BYTES);
    bad || fields_bad
}

/// Wave 4 `16`-col (`384` tiles = `-50%` waves, `LDG.256`/`STG.256`, 4-step `cxor8`, `0`-ULP
/// exact) sequential prefill / non-S7C verify GDN step tile with next-token `(k, q, v, decay, beta)`
/// L2 prefetching and `+2` `W_NCTR` (`(old & 15) == 14`, `0 mod 16` interop).
#[inline(always)]
unsafe fn gdn_pre_step_tile(mut args_u: u64, mut g_u: u32, mut vb: u32, mut tid: u32) {
    // Phase 0: load recurrent state [1 row x 8 cols] via `LDG.256` and drop state pointer.
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) = {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let h = vb >> 3;
        let cg = vb & 7;
        let c_lane = (cg << 4) + (half << 3);
        let s_row = lcx
            .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
            .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
        ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize))
    };

    // Fence 1: state load -> delta-rule accumulation + output projection loop.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") vb,
        inout("+r") tid,
        inout("+f") s0,
        inout("+f") s1,
        inout("+f") s2,
        inout("+f") s3,
        inout("+f") s4,
        inout("+f") s5,
        inout("+f") s6,
        inout("+f") s7,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let h = vb >> 3;
        let cg = vb & 7;
        let c_lane = (cg << 4) + (half << 3);
        let kh_off = ((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize;
        let vh_off = (h * GDN_HEAD_DIM as u32 + (cg << 4)) as usize;

        let v_conv_stride = lcx.a64(super::fused::VGDN_CONV_STRIDE);
        let v_stat_stride = lcx.a64(super::fused::VGDN_STAT_STRIDE);
        let row0 = lcx.a64(W_T0) as u32;
        let live_rows = lcx.a64(W_TREAL) as u32;
        let w_rows = if v_conv_stride != 0 || v_stat_stride != 0 {
            super::fused::VERIFY_ROWS_MAX
        } else if live_rows <= PRE_W_LEGACY {
            PRE_W_LEGACY
        } else {
            live_rows
        };
        let pq_log_decay = v_stat_stride == 0 && (lcx.a64(PQ_FLAGS_SLOT) & 4) != 0;

        let qh_base = (lcx.ap_row::<f32>(W_QS, g_u, v_conv_stride * 4) as *const f32).add(kh_off);
        let kh_base = (lcx.ap_row::<f32>(W_KS, g_u, v_conv_stride * 4) as *const f32).add(kh_off);
        let vh_base = (lcx.ap_row::<f32>(W_VS, g_u, v_conv_stride * 4) as *const f32).add(vh_off);
        let decay = lcx.ap_row::<f32>(W_DECAY, g_u, v_stat_stride * 4) as *const f32;
        let beta = lcx.ap_row::<f32>(W_BETA, g_u, v_stat_stride * 4) as *const f32;
        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_RED_KV) as *const u8);
        let delta_base_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_DELTA) as *const u8);
        let tree2_on = v_conv_stride != 0
            && live_rows <= super::fused::VERIFY_W
            && lcx.a64(B_ROW_META_PTR) == 0
            && (lcx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0;
        if tree2_on {
            if tid == 0 {
                build_gdn_tree2_plan(
                    lcx.sh_f32(PRE_TREE2_PLAN_SH) as *mut u32,
                    lcx.a64(TREE2_POS_DELTAS),
                    live_rows,
                );
            }
            lcx.sync_n(BLOCK as u32);
        }

        // Wave-9 deferred accepted-prefix replay for `!S7_F3` verify fallback.
        if v_conv_stride != 0 || v_stat_stride != 0 {
            let pctrl_u = lcx.a64(super::fused::VGDN_PENDING_CTRL);
            if pctrl_u != 0 {
                let pctrl = pctrl_u as *const u64;
                let meta0: u64;
                cuda_device::ptx_asm!("ld.global.u64 %0, [%1];", out("=l") meta0, in("l") pctrl);
                let p_steps = meta0 as u32;
                if p_steps > 0 {
                    if p_steps > super::fused::VERIFY_ROWS_MAX {
                        cuda_device::ptx_asm!("trap;");
                    }
                    let win_nibbles = (meta0 >> 32) as u32;
                    let p_conv_stride = *pctrl.add(4);
                    let p_stat_stride = *pctrl.add(5);
                    let p_conv_g = (*pctrl.add(1) as *const f32)
                        .add((g_u as usize) * (p_conv_stride as usize));
                    let p_decay_g = (*pctrl.add(2) as *const f32)
                        .add((g_u as usize) * (p_stat_stride as usize));
                    let p_beta_g = (*pctrl.add(3) as *const f32)
                        .add((g_u as usize) * (p_stat_stride as usize));
                    let p_kh = p_conv_g.add(QK_STRIDE + kh_off);
                    let p_vh = p_conv_g.add(2 * QK_STRIDE + vh_off);
                    let mut pt = 0u32;
                    while pt < p_steps {
                        let t_row = ((win_nibbles >> (pt * 4)) & 0x7) as usize;
                        let k_r = *p_kh.add(t_row * QKV_STRIDE + r as usize);
                        let g_p = *p_decay_g.add(t_row * DECAY_STRIDE + h as usize);
                        let b_p = *p_beta_g.add(t_row * DECAY_STRIDE + h as usize);

                        let mut kv0 = mul_nc_f32(s0, k_r);
                        let mut kv1 = mul_nc_f32(s1, k_r);
                        let mut kv2 = mul_nc_f32(s2, k_r);
                        let mut kv3 = mul_nc_f32(s3, k_r);
                        let mut kv4 = mul_nc_f32(s4, k_r);
                        let mut kv5 = mul_nc_f32(s5, k_r);
                        let mut kv6 = mul_nc_f32(s6, k_r);
                        let mut kv7 = mul_nc_f32(s7, k_r);
                        macro_rules! pre_pxor8_kv {
                            ($mask:expr) => {{
                                kv0 += warp::shuffle_xor_f32(kv0, $mask);
                                kv1 += warp::shuffle_xor_f32(kv1, $mask);
                                kv2 += warp::shuffle_xor_f32(kv2, $mask);
                                kv3 += warp::shuffle_xor_f32(kv3, $mask);
                                kv4 += warp::shuffle_xor_f32(kv4, $mask);
                                kv5 += warp::shuffle_xor_f32(kv5, $mask);
                                kv6 += warp::shuffle_xor_f32(kv6, $mask);
                                kv7 += warp::shuffle_xor_f32(kv7, $mask);
                            }};
                        }
                        pre_pxor8_kv!(16);
                        pre_pxor8_kv!(8);
                        pre_pxor8_kv!(4);
                        pre_pxor8_kv!(2);
                        if lane < 2 {
                            let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                            super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                            super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
                        }
                        lcx.sync_n(BLOCK as u32);
                        if tid < BATCH_COL_TILE {
                            let red_kv = lcx.sh_f32(SH_RED_KV);
                            let mut t = 0.0f32;
                            let mut w_i = 0u32;
                            while w_i < 8 {
                                t += *red_kv.add((w_i * BATCH_COL_TILE + tid) as usize);
                                w_i += 1;
                            }
                            let v_col = *p_vh.add(t_row * QKV_STRIDE + tid as usize);
                            *lcx.sh_f32(SH_DELTA).add(tid as usize) = (v_col - g_p * t) * b_p;
                        }
                        lcx.sync_n(BLOCK as u32);
                        let delta_s = delta_base_s + (half * 8) * 4;
                        let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
                        let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
                        s0 = s_update_rn_f32(s0, g_p, k_r, d0);
                        s1 = s_update_rn_f32(s1, g_p, k_r, d1);
                        s2 = s_update_rn_f32(s2, g_p, k_r, d2);
                        s3 = s_update_rn_f32(s3, g_p, k_r, d3);
                        s4 = s_update_rn_f32(s4, g_p, k_r, d4);
                        s5 = s_update_rn_f32(s5, g_p, k_r, d5);
                        s6 = s_update_rn_f32(s6, g_p, k_r, d6);
                        s7 = s_update_rn_f32(s7, g_p, k_r, d7);
                        pt += 1;
                    }
                    let s_row = lcx
                        .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
                        .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
                    (s0, s1, s2, s3, s4, s5, s6, s7) = st_na_v8_f32_as_bf16_round(
                        s_row.add(c_lane as usize),
                        s0,
                        s1,
                        s2,
                        s3,
                        s4,
                        s5,
                        s6,
                        s7,
                    );
                }
            }
        }

        let mut step = 0u32;
        while step < w_rows {
            let live = step < live_rows;
            let cmd = if tree2_on && live {
                *(lcx.sh_f32(PRE_TREE2_PLAN_SH) as *const u32).add(8 + step as usize)
            } else {
                step
            };
            let tt = if tree2_on && live { cmd & 0xF } else { step };
            let row = (row0 + tt) as usize;
            if live {
                if tree2_on {
                    let load_slot = (cmd >> 4) & 3;
                    if load_slot != 0 {
                        let snap_s = shared::cvta_generic_to_shared_u32(
                            lcx.sh_f32(PRE_TREE2_SNAP_SH) as *const u8,
                        );
                        let slot_s = snap_s + ((load_slot - 1) * (2 * 1024) + tid * 4) * 4;
                        let (a0, a1, a2, a3) = super::lds_v4_f32_s(slot_s);
                        let (a4, a5, a6, a7) = super::lds_v4_f32_s(slot_s + 1024 * 4);
                        s0 = a0;
                        s1 = a1;
                        s2 = a2;
                        s3 = a3;
                        s4 = a4;
                        s5 = a5;
                        s6 = a6;
                        s7 = a7;
                    }
                }
                // Zero-GPR next-token L2 prefetch of `(k, q, v, decay, beta)` hidden behind
                // current-token delta-rule + output projection barriers.
                if !tree2_on && step + 1 < live_rows && tid < 10 {
                    let row_n = (row0 + step + 1) as usize;
                    if tid < 4 {
                        let off = row_n * QKV_STRIDE + (tid as usize) * 32;
                        cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") kh_base.add(off));
                    } else if tid < 8 {
                        let off = row_n * QKV_STRIDE + ((tid - 4) as usize) * 32;
                        cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") qh_base.add(off));
                    } else if tid == 8 {
                        cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") vh_base.add(row_n * QKV_STRIDE));
                    } else {
                        cuda_device::ptx_asm!(
                            "prefetch.global.L2 [%0]; prefetch.global.L2 [%1];",
                            in("l") decay.add(row_n * DECAY_STRIDE + h as usize),
                            in("l") beta.add(row_n * DECAY_STRIDE + h as usize),
                        );
                    }
                }
                let k_r = *kh_base.add(row * QKV_STRIDE + r as usize);
                let raw_g = *decay.add(row * DECAY_STRIDE + h as usize);
                let g = if pq_log_decay { raw_g.exp() } else { raw_g };
                let b = *beta.add(row * DECAY_STRIDE + h as usize);

                {
                    let mut kv0 = mul_nc_f32(s0, k_r);
                    let mut kv1 = mul_nc_f32(s1, k_r);
                    let mut kv2 = mul_nc_f32(s2, k_r);
                    let mut kv3 = mul_nc_f32(s3, k_r);
                    let mut kv4 = mul_nc_f32(s4, k_r);
                    let mut kv5 = mul_nc_f32(s5, k_r);
                    let mut kv6 = mul_nc_f32(s6, k_r);
                    let mut kv7 = mul_nc_f32(s7, k_r);
                    macro_rules! cxor8_kv_pre {
                        ($mask:expr) => {{
                            kv0 += warp::shuffle_xor_f32(kv0, $mask);
                            kv1 += warp::shuffle_xor_f32(kv1, $mask);
                            kv2 += warp::shuffle_xor_f32(kv2, $mask);
                            kv3 += warp::shuffle_xor_f32(kv3, $mask);
                            kv4 += warp::shuffle_xor_f32(kv4, $mask);
                            kv5 += warp::shuffle_xor_f32(kv5, $mask);
                            kv6 += warp::shuffle_xor_f32(kv6, $mask);
                            kv7 += warp::shuffle_xor_f32(kv7, $mask);
                        }};
                    }
                    cxor8_kv_pre!(16);
                    cxor8_kv_pre!(8);
                    cxor8_kv_pre!(4);
                    cxor8_kv_pre!(2);
                    if lane < 2 {
                        let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                        super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                        super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
                    }
                }
                lcx.sync_n(BLOCK as u32);

                if tid < BATCH_COL_TILE {
                    let red_kv = lcx.sh_f32(SH_RED_KV);
                    let mut t = 0.0f32;
                    let mut w_i = 0u32;
                    while w_i < 8 {
                        t += *red_kv.add((w_i * BATCH_COL_TILE + tid) as usize);
                        w_i += 1;
                    }
                    let v_col = *vh_base.add(row * QKV_STRIDE + tid as usize);
                    *lcx.sh_f32(SH_DELTA).add(tid as usize) = (v_col - g * t) * b;
                }
                lcx.sync_n(BLOCK as u32);

                let delta_s = delta_base_s + (half * 8) * 4;
                let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
                let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
                s0 = s_update_rn_f32(s0, g, k_r, d0);
                s1 = s_update_rn_f32(s1, g, k_r, d1);
                s2 = s_update_rn_f32(s2, g, k_r, d2);
                s3 = s_update_rn_f32(s3, g, k_r, d3);
                s4 = s_update_rn_f32(s4, g, k_r, d4);
                s5 = s_update_rn_f32(s5, g, k_r, d5);
                s6 = s_update_rn_f32(s6, g, k_r, d6);
                s7 = s_update_rn_f32(s7, g, k_r, d7);
                if tree2_on {
                    let save_slot = (cmd >> 8) & 3;
                    if save_slot != 0 {
                        let snap_s = shared::cvta_generic_to_shared_u32(
                            lcx.sh_f32(PRE_TREE2_SNAP_SH) as *const u8,
                        );
                        let slot_s = snap_s + ((save_slot - 1) * (2 * 1024) + tid * 4) * 4;
                        super::sts_v4_f32_s(slot_s, s0, s1, s2, s3);
                        super::sts_v4_f32_s(slot_s + 1024 * 4, s4, s5, s6, s7);
                    }
                }

                let ring_stride = lcx.a64(W_RING_STRIDE) as usize;
                if ring_stride > 0 {
                    let ring = lcx.ap::<f32>(W_RING);
                    if !ring.is_null() {
                        let dst = ring.add(
                            row * ring_stride
                                + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32 + c_lane)
                                    as usize,
                        );
                        st_b64(dst, s0, s1);
                        st_b64(dst.add(2), s2, s3);
                        st_b64(dst.add(4), s4, s5);
                        st_b64(dst.add(6), s6, s7);
                    }
                }

                let q_r = *qh_base.add(row * QKV_STRIDE + r as usize);
                {
                    let mut o0 = mul_nc_f32(s0, q_r);
                    let mut o1 = mul_nc_f32(s1, q_r);
                    let mut o2 = mul_nc_f32(s2, q_r);
                    let mut o3 = mul_nc_f32(s3, q_r);
                    let mut o4 = mul_nc_f32(s4, q_r);
                    let mut o5 = mul_nc_f32(s5, q_r);
                    let mut o6 = mul_nc_f32(s6, q_r);
                    let mut o7 = mul_nc_f32(s7, q_r);
                    macro_rules! cxor8_o_pre {
                        ($mask:expr) => {{
                            o0 += warp::shuffle_xor_f32(o0, $mask);
                            o1 += warp::shuffle_xor_f32(o1, $mask);
                            o2 += warp::shuffle_xor_f32(o2, $mask);
                            o3 += warp::shuffle_xor_f32(o3, $mask);
                            o4 += warp::shuffle_xor_f32(o4, $mask);
                            o5 += warp::shuffle_xor_f32(o5, $mask);
                            o6 += warp::shuffle_xor_f32(o6, $mask);
                            o7 += warp::shuffle_xor_f32(o7, $mask);
                        }};
                    }
                    cxor8_o_pre!(16);
                    cxor8_o_pre!(8);
                    cxor8_o_pre!(4);
                    cxor8_o_pre!(2);
                    if lane < 2 {
                        let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                        super::sts_v4_f32_s(off_s, o0, o1, o2, o3);
                        super::sts_v4_f32_s(off_s + 16, o4, o5, o6, o7);
                    }
                }
                lcx.sync_n(BLOCK as u32);

                if tid < BATCH_COL_TILE {
                    let red_o = lcx.sh_f32(SH_RED_KV);
                    let mut t = 0.0f32;
                    let mut w_i = 0u32;
                    while w_i < 8 {
                        t += *red_o.add((w_i * BATCH_COL_TILE + tid) as usize);
                        w_i += 1;
                    }
                    *lcx.ap::<f32>(W_OUT).add(row * V_STRIDE + vh_off + tid as usize) =
                        t * GDN_Q_SCALE;
                }
                lcx.sync_n(BLOCK as u32);
            } else if tid < BATCH_COL_TILE {
                *lcx.ap::<f32>(W_OUT).add(row * V_STRIDE + vh_off + tid as usize) = 0.0f32;
            }
            step += 1;
        }
    }

    // Fence 2: delta-rule accumulation -> `STG.256` state writeback.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") vb,
        inout("+r") tid,
        inout("+f") s0,
        inout("+f") s1,
        inout("+f") s2,
        inout("+f") s3,
        inout("+f") s4,
        inout("+f") s5,
        inout("+f") s6,
        inout("+f") s7,
        clobber("memory"),
    );

    // Phase 2: Window 92 non-mutating verify guard (`VGDN_SKIP_WRITE != 0` skips writeback).
    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        if lcx.a64(super::fused::VGDN_SKIP_WRITE) == 0 {
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let r = (warp_id << 4) + (lane >> 1);
            let half = lane & 1;
            let h = vb >> 3;
            let cg = vb & 7;
            let c_lane = (cg << 4) + (half << 3);
            let s_row = lcx
                .ap_row::<u16>(W_STATE, g_u, (STATE_SLICE * 2) as u64)
                .add((h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize);
            st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);
        }
    }

    // Fence 3: state writeback -> `+2` nctr atomic & output normalization.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") vb,
        inout("+r") tid,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let h = vb >> 3;
    lcx.sync_n(BLOCK as u32);
    let flag = lcx.sh_f32(SH_FLAG) as *mut u32;
    if tid == 0 {
        let nctr = lcx.ap::<u64>(W_NCTR);
        let old: u64;
        cuda_device::ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], 2;",
            out("=l") old,
            in("l") nctr.add(h as usize),
            clobber("memory"),
        );
        *flag = if (old & 15) == 14 { 1 } else { 0 };
    }
    lcx.sync_n(BLOCK as u32);
    if *flag != 0 {
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let v_conv_stride = lcx.a64(super::fused::VGDN_CONV_STRIDE);
        let v_stat_stride = lcx.a64(super::fused::VGDN_STAT_STRIDE);
        let row0 = lcx.a64(W_T0) as u32;
        let live_rows = lcx.a64(W_TREAL) as u32;
        let w_rows = if v_conv_stride != 0 || v_stat_stride != 0 {
            super::fused::VERIFY_ROWS_MAX
        } else if live_rows <= PRE_W_LEGACY {
            PRE_W_LEGACY
        } else {
            live_rows
        };
        let out = lcx.ap::<f32>(W_OUT);
        let z = lcx.ap::<f32>(W_Z);
        let gtab = lcx.a64(W_GAMMA) as *const u64;
        let gamma = (*gtab.add(g_u as usize)) as *const f32;
        let out_e4m3 = lcx.ap::<u8>(W_OUT_E4M3);
        let out_sc = lcx.ap::<u8>(W_OUT_SC);
        let emit_e4m3 =
            v_conv_stride == 0 && v_stat_stride == 0 && !out_e4m3.is_null() && !out_sc.is_null();

        let mut r = 0u32;
        while r < w_rows {
            let row = (row0 + r) as usize;
            let off = row * V_STRIDE + (h * GDN_HEAD_DIM as u32) as usize;
            gdn_step_norm_row(
                out.add(off),
                z.add(off),
                out.add(off),
                gamma,
                tid,
                r < live_rows,
                &lcx,
            );
            if emit_e4m3 && r < live_rows {
                gdn_step_quant_head_row_128(
                    out.add(off),
                    out_e4m3.add(off),
                    out_sc.add(row * 192 + (h as usize) * 4),
                    tid,
                );
            }
            r += 1;
        }
    }
    // Fence before next `vb` iteration reuses `SH_RED_KV` / `SH_FLAG` / `SH_SSUM`.
    lcx.sync_n(BLOCK as u32);
}

#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    if (l + 1) % 4 == 0 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    let g_u = l - if l >= 3 { (l + 1) / 4 } else { 0 };
    if pre_inputs_bad(cx, g_u) {
        refuse_stamp_sid(cx, super::fused::P_GDN_STEP as usize);
        let out_raw = cx.ap::<f32>(W_OUT);
        if !out_raw.is_null() {
            let v_conv_stride = cx.a64(super::fused::VGDN_CONV_STRIDE);
            let v_stat_stride = cx.a64(super::fused::VGDN_STAT_STRIDE);
            let w_rows = if v_conv_stride != 0 || v_stat_stride != 0 {
                super::fused::VERIFY_ROWS_MAX
            } else {
                PRE_W_LEGACY
            };
            let row0 = cx.a64(W_T0) as u32;
            let tid_u = cx.tid as u32;
            let mut vb = cx.bx as u32;
            while vb < NV_TILES as u32 {
                if tid_u < STEP_COL_TILE as u32 {
                    let h = vb / STEP_COL_TILES as u32;
                    let cg = vb % STEP_COL_TILES as u32;
                    let col = cg * STEP_COL_TILE as u32 + tid_u;
                    let mut r = 0u32;
                    while r < w_rows {
                        *out_raw.add(
                            (row0 + r) as usize * V_STRIDE
                                + (h * GDN_HEAD_DIM as u32 + col) as usize,
                        ) = f32::NAN;
                        r += 1;
                    }
                }
                vb += FUSED_CTAS as u32;
            }
        }
        return;
    }

    let mut args_u = cx.args;
    let mut g_u = g_u;
    let mut vb = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") vb,
        inout("+r") tid_u,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let wy_active = lcx.a64(super::fused::VGDN_CONV_STRIDE) == 0
        && lcx.a64(super::fused::VGDN_STAT_STRIDE) == 0
        && lcx.a64(W_RING_STRIDE) == 0
        && (lcx.a64(W_WY_FLAGS) & 1) != 0
        && lcx.a64(W_TREAL) >= 32;

    if wy_active {
        if lcx.a64(W_WY_SCRATCH) == 0 || lcx.a64(W_SUB_DONE) == 0 || lcx.a64(W_SUB_GRP) == 0 {
            super::refuse_trap();
        }
        gdn_pre_wy_run(args_u, g_u, vb, tid_u);
        return;
    }

    while vb < BATCH_NV_TILES {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") g_u,
            inout("+r") vb,
            inout("+r") tid_u,
            clobber("memory"),
        );
        gdn_pre_step_tile(args_u, g_u, vb, tid_u);
        vb += FUSED_CTAS as u32;
    }
}

/// Record deferred accepted-prefix GDN replay metadata into `VGDN_PENDING_CTRL` (`64 B` on device)
/// on CTA 0 thread 0, eliminating the post-accept 36-layer `run_commit_accepted` state pass!
#[inline(always)]
pub unsafe fn record_pending_accepted(cx: &Ctx) {
    if cx.is_barrier_walk() || cx.bx != 0 || cx.tid != 0 {
        return;
    }
    let meta = cx.a64(super::fused::VGDN_ACCEPT_META) as *const u32;
    let pctrl_u = cx.a64(super::fused::VGDN_PENDING_CTRL);
    let gdn_pool_raw = cx.a64(super::fused::VGDN_GDN_POOL);
    let v_conv_raw = cx.a64(super::fused::VGDN_CONV_BASE);
    let v_decay_raw = cx.a64(super::fused::VGDN_DECAY_BASE);
    let v_beta_raw = cx.a64(super::fused::VGDN_BETA_BASE);
    let v_conv_stride = cx.a64(super::fused::VGDN_CONV_STRIDE);
    let v_stat_stride = cx.a64(super::fused::VGDN_STAT_STRIDE);
    if meta.is_null()
        || pctrl_u == 0
        || gdn_pool_raw == 0
        || v_conv_raw == 0
        || v_decay_raw == 0
        || v_beta_raw == 0
        || v_conv_stride == 0
        || v_stat_stride == 0
    {
        cuda_device::ptx_asm!("trap;");
    }
    let meta_val = *meta;
    if meta_val >= super::fused::VERIFY_ROWS_MAX {
        cuda_device::ptx_asm!("trap;");
    }
    let aux_lr = (cx.aux & 0xF) as u32;
    let steps_raw = meta_val + 1;
    let steps = if aux_lr > 0 && steps_raw > aux_lr {
        aux_lr
    } else {
        steps_raw
    };
    let win_nibbles: u32 = if cx.a64(B_ROW_META_PTR) == 0
        && (cx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
    {
        let wp = cx.a64(TREE2_WIN_PATH_PTR) as *const u32;
        if !wp.is_null() {
            if steps > 4 {
                cuda_device::ptx_asm!("trap;");
            }
            let r1 = (*wp.add(1)) & 7;
            let r2 = (*wp.add(2)) & 7;
            let r3 = (*wp.add(3)) & 7;
            (r1 << 4) | (r2 << 8) | (r3 << 12)
        } else {
            0x7654_3210u32
        }
    } else {
        0x7654_3210u32
    };
    let pctrl = pctrl_u as *mut u64;
    *pctrl.add(0) = (steps as u64) | ((win_nibbles as u64) << 32);
    *pctrl.add(1) = v_conv_raw;
    *pctrl.add(2) = v_decay_raw;
    *pctrl.add(3) = v_beta_raw;
    *pctrl.add(4) = v_conv_stride;
    *pctrl.add(5) = v_stat_stride;
    *pctrl.add(6) = gdn_pool_raw;
    *pctrl.add(7) = 0;
}

/// Shared 36-layer BF16 delta-rule commit replay over `0..n_steps` rows indexed by `win_nibbles`.
#[inline(always)]
unsafe fn replay_bf16_pool_steps(
    mut gdn_pool_u: u64,
    mut conv_base_u: u64,
    mut decay_base_u: u64,
    mut beta_base_u: u64,
    mut conv_stride: u64,
    mut stat_stride: u64,
    mut n_steps: u32,
    mut win_nibbles: u32,
    mut sh_f32_u: u64,
) {
    let mut v: u32;
    let tid: u32;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") v,
        out("=r") tid,
        inout("+l") gdn_pool_u,
        inout("+l") conv_base_u,
        inout("+l") decay_base_u,
        inout("+l") beta_base_u,
        inout("+l") conv_stride,
        inout("+l") stat_stride,
        inout("+r") n_steps,
        inout("+r") win_nibbles,
        inout("+l") sh_f32_u,
        clobber("memory"),
    );

    const GDN_LAYERS: u32 = 36;
    const COMMIT_COL_TILE: u32 = 16;
    const COMMIT_COL_TILES: u32 = (GDN_HEAD_DIM as u32) / COMMIT_COL_TILE; // 8
    const COMMIT_NV_TILES: u32 = (GDN_NUM_V_HEADS as u32) * COMMIT_COL_TILES; // 384
    const TOTAL_TILES: u32 = GDN_LAYERS * COMMIT_NV_TILES; // 13,824

    while v < TOTAL_TILES {
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let gg = v / COMMIT_NV_TILES;
        let tile = v % COMMIT_NV_TILES;
        let h = tile >> 3;
        let cg = tile & 7;
        let c_lane = (cg << 4) + (half << 3);

        let s_row = (gdn_pool_u as *mut u16).add(
            (gg as usize) * STATE_SLICE
                + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
        );
        let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) =
            ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize));

        let conv_g = (conv_base_u as *const f32).add((gg as usize) * (conv_stride as usize));
        let decay_g = (decay_base_u as *const f32).add((gg as usize) * (stat_stride as usize));
        let beta_g = (beta_base_u as *const f32).add((gg as usize) * (stat_stride as usize));
        let kh_base = conv_g.add(QK_STRIDE + ((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
        let vh_base = conv_g.add(2 * QK_STRIDE + (h * GDN_HEAD_DIM as u32 + (cg << 4)) as usize);
        let sh_base = sh_f32_u as *mut f32;
        let sm_s = shared::cvta_generic_to_shared_u32(sh_base.add(SH_RED_KV) as *const u8);
        let delta_base_s =
            shared::cvta_generic_to_shared_u32(sh_base.add(SH_DELTA) as *const u8);

        let mut tt = 0u32;
        while tt < n_steps {
            let t_u = ((win_nibbles >> (tt * 4)) & 0x7) as usize;
            let k_r = *kh_base.add(t_u * QKV_STRIDE + r as usize);
            let g = *decay_g.add(t_u * DECAY_STRIDE + h as usize);
            let b = *beta_g.add(t_u * DECAY_STRIDE + h as usize);

            let mut kv0 = mul_nc_f32(s0, k_r);
            let mut kv1 = mul_nc_f32(s1, k_r);
            let mut kv2 = mul_nc_f32(s2, k_r);
            let mut kv3 = mul_nc_f32(s3, k_r);
            let mut kv4 = mul_nc_f32(s4, k_r);
            let mut kv5 = mul_nc_f32(s5, k_r);
            let mut kv6 = mul_nc_f32(s6, k_r);
            let mut kv7 = mul_nc_f32(s7, k_r);
            macro_rules! fxor8_kv {
                ($mask:expr) => {{
                    kv0 += warp::shuffle_xor_f32(kv0, $mask);
                    kv1 += warp::shuffle_xor_f32(kv1, $mask);
                    kv2 += warp::shuffle_xor_f32(kv2, $mask);
                    kv3 += warp::shuffle_xor_f32(kv3, $mask);
                    kv4 += warp::shuffle_xor_f32(kv4, $mask);
                    kv5 += warp::shuffle_xor_f32(kv5, $mask);
                    kv6 += warp::shuffle_xor_f32(kv6, $mask);
                    kv7 += warp::shuffle_xor_f32(kv7, $mask);
                }};
            }
            fxor8_kv!(16);
            fxor8_kv!(8);
            fxor8_kv!(4);
            fxor8_kv!(2);
            if lane < 2 {
                let off_s = sm_s + (warp_id * COMMIT_COL_TILE + half * 8) * 4;
                super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            if tid < COMMIT_COL_TILE {
                let red_kv = sh_base.add(SH_RED_KV);
                let mut t = 0.0f32;
                let mut w_i = 0u32;
                while w_i < 8 {
                    t += *red_kv.add((w_i * COMMIT_COL_TILE + tid) as usize);
                    w_i += 1;
                }
                let v_col = *vh_base.add(t_u * QKV_STRIDE + tid as usize);
                *sh_base.add(SH_DELTA + tid as usize) = (v_col - g * t) * b;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let delta_s = delta_base_s + (half * 8) * 4;
            let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
            let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
            s0 = s_update_rn_f32(s0, g, k_r, d0);
            s1 = s_update_rn_f32(s1, g, k_r, d1);
            s2 = s_update_rn_f32(s2, g, k_r, d2);
            s3 = s_update_rn_f32(s3, g, k_r, d3);
            s4 = s_update_rn_f32(s4, g, k_r, d4);
            s5 = s_update_rn_f32(s5, g, k_r, d5);
            s6 = s_update_rn_f32(s6, g, k_r, d6);
            s7 = s_update_rn_f32(s7, g, k_r, d7);
            tt += 1;
        }

        st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        v += FUSED_CTAS as u32;
    }
}

/// Standalone flush helper for `VGDN_PENDING_CTRL` (called on request end, prefix snapshot,
/// decode fallback, or multi-agent transition when `pending_steps > 0`).
#[inline(always)]
pub unsafe fn run_flush_pending(cx: &Ctx) {
    if cx.is_barrier_walk() {
        return;
    }
    let pctrl_u = cx.a64(super::fused::VGDN_PENDING_CTRL);
    if pctrl_u == 0 {
        return;
    }
    let pctrl = pctrl_u as *const u64;
    let meta0: u64;
    cuda_device::ptx_asm!("ld.global.u64 %0, [%1];", out("=l") meta0, in("l") pctrl);
    let n_steps = meta0 as u32;
    if n_steps == 0 {
        return;
    }
    if n_steps > super::fused::VERIFY_ROWS_MAX {
        cuda_device::ptx_asm!("trap;");
    }
    let win_nibbles = (meta0 >> 32) as u32;
    replay_bf16_pool_steps(
        *pctrl.add(6),
        *pctrl.add(1),
        *pctrl.add(2),
        *pctrl.add(3),
        *pctrl.add(4),
        *pctrl.add(5),
        n_steps,
        win_nibbles,
        cx.sh_f32(0) as u64,
    );
}

/// Phase 2 `fused_verify` post-accept tail: advances BF16 `sess[si].gdn[0..36]` over
/// `0..commit_len` (`commit_len = (*VGDN_ACCEPT_META + 1)`) when deferred replay is disabled.
#[inline(always)]
pub unsafe fn run_commit_accepted(cx: &Ctx) {
    if cx.is_barrier_walk() {
        return;
    }
    let meta = cx.a64(super::fused::VGDN_ACCEPT_META) as *const u32;
    let gdn_pool_raw = cx.a64(super::fused::VGDN_GDN_POOL);
    let v_conv_raw = cx.a64(super::fused::VGDN_CONV_BASE);
    let v_decay_raw = cx.a64(super::fused::VGDN_DECAY_BASE);
    let v_beta_raw = cx.a64(super::fused::VGDN_BETA_BASE);
    let v_conv_stride = cx.a64(super::fused::VGDN_CONV_STRIDE);
    let v_stat_stride = cx.a64(super::fused::VGDN_STAT_STRIDE);
    if meta.is_null()
        || gdn_pool_raw == 0
        || v_conv_raw == 0
        || v_decay_raw == 0
        || v_beta_raw == 0
        || v_conv_stride == 0
        || v_stat_stride == 0
    {
        cuda_device::ptx_asm!("trap;");
    }
    let meta_val = *meta;
    if meta_val >= super::fused::VERIFY_ROWS_MAX {
        cuda_device::ptx_asm!("trap;");
    }
    let aux_lr = (cx.aux & 0xF) as u32;
    let steps_raw = meta_val + 1;
    let steps = if aux_lr > 0 && steps_raw > aux_lr {
        aux_lr
    } else {
        steps_raw
    };
    let win_nibbles: u32 = if cx.a64(B_ROW_META_PTR) == 0
        && (cx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
    {
        let wp = cx.a64(TREE2_WIN_PATH_PTR) as *const u32;
        if !wp.is_null() {
            if steps > 4 {
                cuda_device::ptx_asm!("trap;");
            }
            let r1 = (*wp.add(1)) & 7;
            let r2 = (*wp.add(2)) & 7;
            let r3 = (*wp.add(3)) & 7;
            (r1 << 4) | (r2 << 8) | (r3 << 12)
        } else {
            0x7654_3210u32
        }
    } else {
        0x7654_3210u32
    };
    replay_bf16_pool_steps(
        gdn_pool_raw,
        v_conv_raw,
        v_decay_raw,
        v_beta_raw,
        v_conv_stride,
        v_stat_stride,
        steps,
        win_nibbles,
        cx.sh_f32(0) as u64,
    );
}

/// Wave 4 Multi-Agent Batched Decode (`M = 1..=16`) single independent decode `16`-col tile
/// `(row, h, cg)` (`384` tiles/row = `-50%` waves, `LDG.256`/`STG.256`, 4-step `cxor8`, `0`-ULP
/// bit-identical to `gdn_conv_step_unified_core` & `run_commit_accepted_batched`, `0` spills).
/// Advances `W_NCTR[row * 48 + h]` by `+2` (`8 * 2 == 16`), triggering RMSNorm at `(old & 15) == 14`.
#[inline(always)]
unsafe fn gdn_batched_decode_tile(
    mut args_u: u64,
    mut g_u: u32,
    mut row: u32,
    mut tile: u32,
    mut tid: u32,
) {
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) = {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let h = tile >> 3;
        let cg = tile & 7;
        let c_lane = (cg << 4) + (half << 3);
        let meta_base = lcx.a64(B_ROW_META_PTR);
        let state_base = *((meta_base
            + (row as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_STATE) as *const u64) as *const u16;
        let s_row = state_base.add(
            (g_u as usize) * STATE_SLICE
                + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
        );
        ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize))
    };

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") row,
        inout("+r") tile,
        inout("+r") tid,
        inout("+f") s0,
        inout("+f") s1,
        inout("+f") s2,
        inout("+f") s3,
        inout("+f") s4,
        inout("+f") s5,
        inout("+f") s6,
        inout("+f") s7,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let h = tile >> 3;
        let cg = tile & 7;
        let c_lane = (cg << 4) + (half << 3);
        let row_u = row as usize;
        let kh_off = ((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize;
        let vh_off = (h * GDN_HEAD_DIM as u32 + (cg << 4)) as usize;

        let kh_base = (lcx.ap::<f32>(W_KS) as *const f32).add(row_u * QKV_STRIDE + kh_off);
        let vh_base = (lcx.ap::<f32>(W_VS) as *const f32).add(row_u * QKV_STRIDE + vh_off);
        let k_r = *kh_base.add(r as usize);
        let g = *(lcx.ap::<f32>(W_DECAY) as *const f32).add(row_u * DECAY_STRIDE + h as usize);
        let b = *(lcx.ap::<f32>(W_BETA) as *const f32).add(row_u * DECAY_STRIDE + h as usize);

        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_RED_KV) as *const u8);
        let delta_base_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_DELTA) as *const u8);

        // Delta-rule recurrence (`0`-ULP exact 4-step `cxor8` + left-associative 8-warp sum).
        {
            let mut kv0 = mul_nc_f32(s0, k_r);
            let mut kv1 = mul_nc_f32(s1, k_r);
            let mut kv2 = mul_nc_f32(s2, k_r);
            let mut kv3 = mul_nc_f32(s3, k_r);
            let mut kv4 = mul_nc_f32(s4, k_r);
            let mut kv5 = mul_nc_f32(s5, k_r);
            let mut kv6 = mul_nc_f32(s6, k_r);
            let mut kv7 = mul_nc_f32(s7, k_r);
            macro_rules! cxor8_kv_d {
                ($mask:expr) => {{
                    kv0 += warp::shuffle_xor_f32(kv0, $mask);
                    kv1 += warp::shuffle_xor_f32(kv1, $mask);
                    kv2 += warp::shuffle_xor_f32(kv2, $mask);
                    kv3 += warp::shuffle_xor_f32(kv3, $mask);
                    kv4 += warp::shuffle_xor_f32(kv4, $mask);
                    kv5 += warp::shuffle_xor_f32(kv5, $mask);
                    kv6 += warp::shuffle_xor_f32(kv6, $mask);
                    kv7 += warp::shuffle_xor_f32(kv7, $mask);
                }};
            }
            cxor8_kv_d!(16);
            cxor8_kv_d!(8);
            cxor8_kv_d!(4);
            cxor8_kv_d!(2);
            if lane < 2 {
                let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
            }
        }
        lcx.sync_n(BLOCK as u32);

        if tid < BATCH_COL_TILE {
            let red_kv = lcx.sh_f32(SH_RED_KV);
            let mut t = 0.0f32;
            let mut w_i = 0u32;
            while w_i < 8 {
                t += *red_kv.add((w_i * BATCH_COL_TILE + tid) as usize);
                w_i += 1;
            }
            let v_col = *vh_base.add(tid as usize);
            *lcx.sh_f32(SH_DELTA).add(tid as usize) = (v_col - g * t) * b;
        }
        lcx.sync_n(BLOCK as u32);

        let delta_s = delta_base_s + (half * 8) * 4;
        let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
        let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
        s0 = s_update_rn_f32(s0, g, k_r, d0);
        s1 = s_update_rn_f32(s1, g, k_r, d1);
        s2 = s_update_rn_f32(s2, g, k_r, d2);
        s3 = s_update_rn_f32(s3, g, k_r, d3);
        s4 = s_update_rn_f32(s4, g, k_r, d4);
        s5 = s_update_rn_f32(s5, g, k_r, d5);
        s6 = s_update_rn_f32(s6, g, k_r, d6);
        s7 = s_update_rn_f32(s7, g, k_r, d7);

        let meta_base = lcx.a64(B_ROW_META_PTR);
        let state_base = *((meta_base
            + (row as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_STATE) as *const u64) as *mut u16;
        let s_row = state_base.add(
            (g_u as usize) * STATE_SLICE
                + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
        );
        st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);

        // Output projection reusing `SH_RED_KV[0..128)` (already synced after delta reduction).
        let qh_base = (lcx.ap::<f32>(W_QS) as *const f32).add(row_u * QKV_STRIDE + kh_off);
        let q_r = *qh_base.add(r as usize);
        {
            let mut o0 = mul_nc_f32(s0, q_r);
            let mut o1 = mul_nc_f32(s1, q_r);
            let mut o2 = mul_nc_f32(s2, q_r);
            let mut o3 = mul_nc_f32(s3, q_r);
            let mut o4 = mul_nc_f32(s4, q_r);
            let mut o5 = mul_nc_f32(s5, q_r);
            let mut o6 = mul_nc_f32(s6, q_r);
            let mut o7 = mul_nc_f32(s7, q_r);
            macro_rules! cxor8_o_d {
                ($mask:expr) => {{
                    o0 += warp::shuffle_xor_f32(o0, $mask);
                    o1 += warp::shuffle_xor_f32(o1, $mask);
                    o2 += warp::shuffle_xor_f32(o2, $mask);
                    o3 += warp::shuffle_xor_f32(o3, $mask);
                    o4 += warp::shuffle_xor_f32(o4, $mask);
                    o5 += warp::shuffle_xor_f32(o5, $mask);
                    o6 += warp::shuffle_xor_f32(o6, $mask);
                    o7 += warp::shuffle_xor_f32(o7, $mask);
                }};
            }
            cxor8_o_d!(16);
            cxor8_o_d!(8);
            cxor8_o_d!(4);
            cxor8_o_d!(2);
            if lane < 2 {
                let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                super::sts_v4_f32_s(off_s, o0, o1, o2, o3);
                super::sts_v4_f32_s(off_s + 16, o4, o5, o6, o7);
            }
        }
        lcx.sync_n(BLOCK as u32);

        if tid < BATCH_COL_TILE {
            let red_o = lcx.sh_f32(SH_RED_KV);
            let mut t = 0.0f32;
            let mut w_i = 0u32;
            while w_i < 8 {
                t += *red_o.add((w_i * BATCH_COL_TILE + tid) as usize);
                w_i += 1;
            }
            let out_off = row_u * V_STRIDE + vh_off;
            *lcx.ap::<f32>(W_OUT).add(out_off + tid as usize) = t * GDN_Q_SCALE;
        }
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") row,
        inout("+r") tile,
        inout("+r") tid,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let h = tile >> 3;
    lcx.sync_n(BLOCK as u32);
    let flag = lcx.sh_f32(SH_FLAG) as *mut u32;
    if tid == 0 {
        let nctr = lcx.ap::<u64>(W_NCTR);
        let ctr_idx = (row * GDN_NUM_V_HEADS as u32 + h) as usize;
        // Wave 4 16-col monotonic invariant: 8 tiles/head x `+2` == `+16`, preserving exact
        // `0 mod 16` alignment across `8`-col and `16`-col callers; finisher sees `(old & 15) == 14`.
        let old: u64;
        cuda_device::ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], 2;",
            out("=l") old,
            in("l") nctr.add(ctr_idx),
            clobber("memory"),
        );
        *flag = if (old & 15) == 14 { 1 } else { 0 };
    }
    lcx.sync_n(BLOCK as u32);
    if *flag != 0 {
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let out = lcx.ap::<f32>(W_OUT);
        let z = lcx.ap::<f32>(W_Z);
        let gtab = lcx.a64(W_GAMMA) as *const u64;
        let gamma = (*gtab.add(g_u as usize)) as *const f32;
        let off = (row as usize) * V_STRIDE + (h * GDN_HEAD_DIM as u32) as usize;
        gdn_step_norm_row(
            out.add(off),
            z.add(off),
            out.add(off),
            gamma,
            tid,
            true,
            &lcx,
        );
    }
    lcx.sync_n(BLOCK as u32);
}

/// Optional Packed Mixed prefill tail tile `[m_dec..m_rows)` sharing `meta[m_dec].gdn_state_ptr`.
#[inline(always)]
unsafe fn gdn_batched_pack_prefill_tile(
    mut args_u: u64,
    mut g_u: u32,
    mut tile: u32,
    mut m_dec: u32,
    mut m_rows: u32,
    mut tid: u32,
) {
    let (mut s00, mut s01, mut s10, mut s11) = {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let c_pair = lane & 3;
        let r0 = warp_id * 16 + (lane >> 2);
        let r1 = r0 + 8;
        let h = tile / STEP_COL_TILES as u32;
        let cg = tile % STEP_COL_TILES as u32;
        let c0 = cg * STEP_COL_TILE as u32 + c_pair * 2;
        let meta_base = lcx.a64(B_ROW_META_PTR);
        let state_base = *((meta_base
            + (m_dec as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_STATE) as *const u64) as *mut u16;
        let s = state_base.add((g_u as usize) * STATE_SLICE + (h * HEAD_STRIDE as u32) as usize);
        let (a0, a1) = ld_cs_v2_bf16_as_f32(s.add((r0 * GDN_HEAD_DIM as u32 + c0) as usize));
        let (b0, b1) = ld_cs_v2_bf16_as_f32(s.add((r1 * GDN_HEAD_DIM as u32 + c0) as usize));
        (a0, a1, b0, b1)
    };

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") tile,
        inout("+r") m_dec,
        inout("+r") m_rows,
        inout("+r") tid,
        inout("+f") s00,
        inout("+f") s01,
        inout("+f") s10,
        inout("+f") s11,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let c_pair = lane & 3;
        let r0 = warp_id * 16 + (lane >> 2);
        let r1 = r0 + 8;
        let h = tile / STEP_COL_TILES as u32;
        let cg = tile % STEP_COL_TILES as u32;
        let c0 = cg * STEP_COL_TILE as u32 + c_pair * 2;

        let qh_base = (lcx.ap::<f32>(W_QS) as *const f32)
            .add(((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
        let kh_base = (lcx.ap::<f32>(W_KS) as *const f32)
            .add(((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
        let vh_base = (lcx.ap::<f32>(W_VS) as *const f32)
            .add((h * GDN_HEAD_DIM as u32 + cg * STEP_COL_TILE as u32) as usize);
        let decay = lcx.ap::<f32>(W_DECAY) as *const f32;
        let beta = lcx.ap::<f32>(W_BETA) as *const f32;

        let mut tt = m_dec;
        while tt < m_rows {
            let row = tt as usize;
            let k0 = *kh_base.add(row * QKV_STRIDE + r0 as usize);
            let k1 = *kh_base.add(row * QKV_STRIDE + r1 as usize);
            let v_col = if tid < STEP_COL_TILE as u32 {
                *vh_base.add(row * QKV_STRIDE + tid as usize)
            } else {
                0.0f32
            };
            let g = *decay.add(row * DECAY_STRIDE + h as usize);
            let b = *beta.add(row * DECAY_STRIDE + h as usize);
            gdn_step_tile_delta(
                k0, k1, v_col, g, b, &mut s00, &mut s01, &mut s10, &mut s11, tid, warp_id, lane,
                c_pair, &lcx,
            );
            let q0 = *qh_base.add(row * QKV_STRIDE + r0 as usize);
            let q1 = *qh_base.add(row * QKV_STRIDE + r1 as usize);
            let out_off =
                row * V_STRIDE + (h * GDN_HEAD_DIM as u32 + cg * STEP_COL_TILE as u32) as usize;
            gdn_step_tile_out(
                q0, q1, s00, s01, s10, s11, tid, warp_id, lane, c_pair, out_off, true, &lcx,
            );
            tt += 1;
        }

        let meta_base = lcx.a64(B_ROW_META_PTR);
        let state_base = *((meta_base
            + (m_dec as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_STATE) as *const u64) as *mut u16;
        let s = state_base.add((g_u as usize) * STATE_SLICE + (h * HEAD_STRIDE as u32) as usize);
        st_cs_v2_f32_as_bf16(s.add((r0 * GDN_HEAD_DIM as u32 + c0) as usize), s00, s01);
        st_cs_v2_f32_as_bf16(s.add((r1 * GDN_HEAD_DIM as u32 + c0) as usize), s10, s11);
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") tile,
        inout("+r") m_dec,
        inout("+r") m_rows,
        inout("+r") tid,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let h = tile / STEP_COL_TILES as u32;
    lcx.sync_n(BLOCK as u32);
    let flag = lcx.sh_f32(SH_FLAG) as *mut u32;
    if tid == 0 {
        let nctr = lcx.ap::<u64>(W_NCTR);
        let ctr_idx = (m_dec * GDN_NUM_V_HEADS as u32 + h) as usize;
        let old = lcx.blob_add_acq_rel(nctr.add(ctr_idx), 1);
        *flag = if old % (STEP_COL_TILES as u64) == (STEP_COL_TILES - 1) as u64 {
            1
        } else {
            0
        };
    }
    lcx.sync_n(BLOCK as u32);
    if *flag != 0 {
        let out = lcx.ap::<f32>(W_OUT);
        let z = lcx.ap::<f32>(W_Z);
        let gtab = lcx.a64(W_GAMMA) as *const u64;
        let gamma = (*gtab.add(g_u as usize)) as *const f32;
        let mut tt = m_dec;
        while tt < m_rows {
            let off = (tt as usize) * V_STRIDE + (h * GDN_HEAD_DIM as u32) as usize;
            gdn_step_norm_row(
                out.add(off),
                z.add(off),
                out.add(off),
                gamma,
                tid,
                true,
                &lcx,
            );
            tt += 1;
        }
    }
    lcx.sync_n(BLOCK as u32);
}

/// Wave 4 `BATCH_MODE_MULTI_SPEC` `16`-col group tile (`384` tiles/group = `-50%` waves,
/// `LDG.256`/`STG.256`, 4-step `cxor8`, `0`-ULP exact, `0` spills):
///   * Loads `s0..s7` from `meta[rs].gdn_state_ptr` via `ld_na_v8_f32`.
///   * Immediately commits updated post-anchor `(s0..s7)` back to `meta[rs].gdn_state_ptr` via
///     `st_na_v8_f32` after `tt == rs` (since `1 <= accepted_cnt[g] <= row_len[g]` unconditionally),
///     so `run_commit_accepted_batched` skips `acc_cnt == 1` entirely (`-226 MB`/miss-agent) and
///     loops only `rs + 1 .. rs + acc_cnt` on hits!
///   * Stages disjoint `(k, v)` for draft rows `tt > rs` into `VGDN_CONV_BASE` and normalizes
///     `[rs..row_end)` via `+2` release/acquire `W_NCTR[rs * 48 + h]` (`(old & 15) == 14`).
#[inline(always)]
unsafe fn gdn_batched_multi_spec_tile(
    mut args_u: u64,
    mut g_u: u32,
    mut tile: u32,
    mut rs: u32,
    mut row_end: u32,
    mut tid: u32,
) {
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) = {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let h = tile >> 3;
        let cg = tile & 7;
        let c_lane = (cg << 4) + (half << 3);
        let meta_base = lcx.a64(B_ROW_META_PTR);
        let state_base = *((meta_base
            + (rs as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_STATE) as *const u64) as *const u16;
        let s_row = state_base.add(
            (g_u as usize) * STATE_SLICE
                + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
        );
        ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize))
    };

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") tile,
        inout("+r") rs,
        inout("+r") row_end,
        inout("+r") tid,
        inout("+f") s0,
        inout("+f") s1,
        inout("+f") s2,
        inout("+f") s3,
        inout("+f") s4,
        inout("+f") s5,
        inout("+f") s6,
        inout("+f") s7,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let h = tile >> 3;
        let cg = tile & 7;
        let c_lane = (cg << 4) + (half << 3);
        let kh_off = ((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize;
        let vh_off = (h * GDN_HEAD_DIM as u32 + (cg << 4)) as usize;

        let qh_base = (lcx.ap::<f32>(W_QS) as *const f32).add(kh_off);
        let kh_base = (lcx.ap::<f32>(W_KS) as *const f32).add(kh_off);
        let vh_base = (lcx.ap::<f32>(W_VS) as *const f32).add(vh_off);

        let v_conv_stride = lcx.a64(super::fused::VGDN_CONV_STRIDE);
        let v_stat_stride = lcx.a64(super::fused::VGDN_STAT_STRIDE);
        let v_conv_g = lcx.ap_row::<f32>(super::fused::VGDN_CONV_BASE, g_u, v_conv_stride * 4);
        let v_decay_g = lcx.ap_row::<f32>(super::fused::VGDN_DECAY_BASE, g_u, v_stat_stride * 4)
            as *const f32;
        let v_beta_g = lcx.ap_row::<f32>(super::fused::VGDN_BETA_BASE, g_u, v_stat_stride * 4)
            as *const f32;
        let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_RED_KV) as *const u8);
        let delta_base_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_DELTA) as *const u8);
        let write_k = cg == 0 && (h % GQA as u32) == 0 && half == 0;

        let mut tt = rs;
        while tt < row_end {
            let row = tt as usize;
            let k_r = *kh_base.add(row * QKV_STRIDE + r as usize);
            let g = *v_decay_g.add(row * DECAY_STRIDE + h as usize);
            let b = *v_beta_g.add(row * DECAY_STRIDE + h as usize);

            // Disjoint staging of draft-row `k` (`tt > rs`) into `VGDN_CONV_BASE` for post-accept
            // commit (`tt == rs` anchor state is committed directly below).
            if tt > rs && write_k {
                *v_conv_g.add(row * QKV_STRIDE + QK_STRIDE + kh_off + r as usize) = k_r;
            }

            {
                let mut kv0 = mul_nc_f32(s0, k_r);
                let mut kv1 = mul_nc_f32(s1, k_r);
                let mut kv2 = mul_nc_f32(s2, k_r);
                let mut kv3 = mul_nc_f32(s3, k_r);
                let mut kv4 = mul_nc_f32(s4, k_r);
                let mut kv5 = mul_nc_f32(s5, k_r);
                let mut kv6 = mul_nc_f32(s6, k_r);
                let mut kv7 = mul_nc_f32(s7, k_r);
                macro_rules! cxor8_kv_ms {
                    ($mask:expr) => {{
                        kv0 += warp::shuffle_xor_f32(kv0, $mask);
                        kv1 += warp::shuffle_xor_f32(kv1, $mask);
                        kv2 += warp::shuffle_xor_f32(kv2, $mask);
                        kv3 += warp::shuffle_xor_f32(kv3, $mask);
                        kv4 += warp::shuffle_xor_f32(kv4, $mask);
                        kv5 += warp::shuffle_xor_f32(kv5, $mask);
                        kv6 += warp::shuffle_xor_f32(kv6, $mask);
                        kv7 += warp::shuffle_xor_f32(kv7, $mask);
                    }};
                }
                cxor8_kv_ms!(16);
                cxor8_kv_ms!(8);
                cxor8_kv_ms!(4);
                cxor8_kv_ms!(2);
                if lane < 2 {
                    let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                    super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                    super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
                }
            }
            lcx.sync_n(BLOCK as u32);

            if tid < BATCH_COL_TILE {
                let red_kv = lcx.sh_f32(SH_RED_KV);
                let mut t = 0.0f32;
                let mut w_i = 0u32;
                while w_i < 8 {
                    t += *red_kv.add((w_i * BATCH_COL_TILE + tid) as usize);
                    w_i += 1;
                }
                let v_col = *vh_base.add(row * QKV_STRIDE + tid as usize);
                if tt > rs {
                    *v_conv_g.add(row * QKV_STRIDE + 2 * QK_STRIDE + vh_off + tid as usize) = v_col;
                }
                *lcx.sh_f32(SH_DELTA).add(tid as usize) = (v_col - g * t) * b;
            }
            lcx.sync_n(BLOCK as u32);

            let delta_s = delta_base_s + (half * 8) * 4;
            let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
            let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
            s0 = s_update_rn_f32(s0, g, k_r, d0);
            s1 = s_update_rn_f32(s1, g, k_r, d1);
            s2 = s_update_rn_f32(s2, g, k_r, d2);
            s3 = s_update_rn_f32(s3, g, k_r, d3);
            s4 = s_update_rn_f32(s4, g, k_r, d4);
            s5 = s_update_rn_f32(s5, g, k_r, d5);
            s6 = s_update_rn_f32(s6, g, k_r, d6);
            s7 = s_update_rn_f32(s7, g, k_r, d7);

            // Immediate anchor-row commit (`tt == rs` is unconditionally accepted since
            // `1 <= accepted_cnt[g] <= row_len[g]`): avoids re-reading & re-writing `226 MB`
            // of GDN state in `run_commit_accepted_batched` on draft-miss agents (`acc_cnt == 1`)
            // and removes `1` recurrence step on draft hits (`acc_cnt > 1`)!
            if tt == rs {
                let meta_base = lcx.a64(B_ROW_META_PTR);
                let state_base = *((meta_base
                    + (rs as u64) * BATCH_META_STRIDE_B
                    + BATCH_META_OFF_GDN_STATE) as *const u64) as *mut u16;
                let s_row = state_base.add(
                    (g_u as usize) * STATE_SLICE
                        + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
                );
                st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);
            }

            let q_r = *qh_base.add(row * QKV_STRIDE + r as usize);
            {
                let mut o0 = mul_nc_f32(s0, q_r);
                let mut o1 = mul_nc_f32(s1, q_r);
                let mut o2 = mul_nc_f32(s2, q_r);
                let mut o3 = mul_nc_f32(s3, q_r);
                let mut o4 = mul_nc_f32(s4, q_r);
                let mut o5 = mul_nc_f32(s5, q_r);
                let mut o6 = mul_nc_f32(s6, q_r);
                let mut o7 = mul_nc_f32(s7, q_r);
                macro_rules! cxor8_o_ms {
                    ($mask:expr) => {{
                        o0 += warp::shuffle_xor_f32(o0, $mask);
                        o1 += warp::shuffle_xor_f32(o1, $mask);
                        o2 += warp::shuffle_xor_f32(o2, $mask);
                        o3 += warp::shuffle_xor_f32(o3, $mask);
                        o4 += warp::shuffle_xor_f32(o4, $mask);
                        o5 += warp::shuffle_xor_f32(o5, $mask);
                        o6 += warp::shuffle_xor_f32(o6, $mask);
                        o7 += warp::shuffle_xor_f32(o7, $mask);
                    }};
                }
                cxor8_o_ms!(16);
                cxor8_o_ms!(8);
                cxor8_o_ms!(4);
                cxor8_o_ms!(2);
                if lane < 2 {
                    let off_s = sm_s + (warp_id * BATCH_COL_TILE + half * 8) * 4;
                    super::sts_v4_f32_s(off_s, o0, o1, o2, o3);
                    super::sts_v4_f32_s(off_s + 16, o4, o5, o6, o7);
                }
            }
            lcx.sync_n(BLOCK as u32);

            if tid < BATCH_COL_TILE {
                let red_o = lcx.sh_f32(SH_RED_KV);
                let mut t = 0.0f32;
                let mut w_i = 0u32;
                while w_i < 8 {
                    t += *red_o.add((w_i * BATCH_COL_TILE + tid) as usize);
                    w_i += 1;
                }
                *lcx.ap::<f32>(W_OUT).add(row * V_STRIDE + vh_off + tid as usize) = t * GDN_Q_SCALE;
            }
            // Protect `SH_RED_KV[0..128)` reuse by `tt + 1` AND order `W_OUT` writes before `W_NCTR`.
            lcx.sync_n(BLOCK as u32);
            tt += 1;
        }
        // Draft rows `tt > rs` stay strictly in registers; committed post-accept if `acc_cnt > 1`.
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") tile,
        inout("+r") rs,
        inout("+r") row_end,
        inout("+r") tid,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let h = tile >> 3;
    let flag = lcx.sh_f32(SH_FLAG) as *mut u32;
    if tid == 0 {
        let nctr = lcx.ap::<u64>(W_NCTR);
        let ctr_idx = (rs * GDN_NUM_V_HEADS as u32 + h) as usize;
        let old: u64;
        cuda_device::ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], 2;",
            out("=l") old,
            in("l") nctr.add(ctr_idx),
            clobber("memory"),
        );
        *flag = if (old & 15) == 14 { 1 } else { 0 };
    }
    lcx.sync_n(BLOCK as u32);
    if *flag != 0 {
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let out = lcx.ap::<f32>(W_OUT);
        let z = lcx.ap::<f32>(W_Z);
        let gtab = lcx.a64(W_GAMMA) as *const u64;
        let gamma = (*gtab.add(g_u as usize)) as *const f32;
        let mut tt = rs;
        while tt < row_end {
            let off = (tt as usize) * V_STRIDE + (h * GDN_HEAD_DIM as u32) as usize;
            gdn_step_norm_row(
                out.add(off),
                z.add(off),
                out.add(off),
                gamma,
                tid,
                true,
                &lcx,
            );
            tt += 1;
        }
    }
    lcx.sync_n(BLOCK as u32);
}

/// Team 2 Multi-Agent Batched Decode (`M = 1..=16`), Optional Packed Mixed, & Wave 4 Multi-Spec
/// (`fused_batch_decode`):
///   * When `(B_MODE_FLAGS & 8) != 0` (`BATCH_MODE_MULTI_SPEC`), launches `384 * n_groups` `16`-col
///     `LDG.256`/`STG.256` tiles (`-50%` waves); each group `g` commits post-anchor `(tt == rs)`
///     state immediately to `meta[rs].gdn_state_ptr`, advances draft rows `[rs+1..rs+rl)` in
///     registers, and stages draft `(k, v)` into `VGDN_CONV_BASE`.
///   * Otherwise (`multi_spec == false`), launches `m_dec * 384` `16`-col independent decode tiles
///     + optional packed mixed prefill tail (`0`-ULP exact, `W_NCTR` `0 mod 16` compatible).
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, l: u32, m_rows: u32) {
    if (l + 1) % 4 == 0 {
        return;
    }
    if cx.is_barrier_walk() || m_rows == 0 {
        return;
    }
    let g_u = l - if l >= 3 { (l + 1) / 4 } else { 0 };
    let meta_base = cx.a64(B_ROW_META_PTR);
    let qs_w = cx.a64(W_QS);
    let ks_w = cx.a64(W_KS);
    let vs_w = cx.a64(W_VS);
    let out_w = cx.a64(W_OUT);
    let decay_w = cx.a64(W_DECAY);
    let beta_w = cx.a64(W_BETA);
    let z_w = cx.a64(W_Z);
    let gtab = cx.a64(W_GAMMA) as *const u64;
    let nctr_w = cx.a64(W_NCTR);
    let gamma_bad = gtab.is_null() || (*gtab.add(g_u as usize)) == 0;
    if meta_base == 0
        || m_rows > BATCH_MAX_ROWS
        || qs_w == 0
        || ks_w == 0
        || vs_w == 0
        || out_w == 0
        || decay_w == 0
        || beta_w == 0
        || z_w == 0
        || nctr_w == 0
        || gamma_bad
    {
        cuda_device::ptx_asm!("trap;");
        return;
    }

    let mut args_u = cx.args;
    let mut g_u = g_u;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut m_u = m_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") g_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") m_u,
        clobber("memory"),
    );

    let lcx = Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let mode_flags = lcx.a64(B_MODE_FLAGS);
    if (mode_flags & BATCH_MODE_MULTI_SPEC) != 0 {
        let ctrl_ptr = lcx.a64(B_SPEC_CTRL_PTR);
        let v_conv_raw = lcx.a64(super::fused::VGDN_CONV_BASE);
        let v_decay_raw = lcx.a64(super::fused::VGDN_DECAY_BASE);
        let v_beta_raw = lcx.a64(super::fused::VGDN_BETA_BASE);
        let v_conv_stride = lcx.a64(super::fused::VGDN_CONV_STRIDE);
        let v_stat_stride = lcx.a64(super::fused::VGDN_STAT_STRIDE);
        if ctrl_ptr == 0
            || v_conv_raw == 0
            || v_decay_raw == 0
            || v_beta_raw == 0
            || v_conv_stride == 0
            || v_stat_stride == 0
        {
            cuda_device::ptx_asm!("trap;");
            return;
        }
        let n_groups = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
        if n_groups == 0 || n_groups > CTRL_MAX_GROUPS {
            cuda_device::ptx_asm!("trap;");
            return;
        }
        let total_spec_tiles = n_groups * BATCH_NV_TILES;
        let mut vb = bx_u;
        while vb < total_spec_tiles {
            let grp = vb / BATCH_NV_TILES;
            let tile = vb - grp * BATCH_NV_TILES;
            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (grp as u64)) as *const u8) as u32;
            let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (grp as u64)) as *const u8) as u32;
            if rl == 0 || rs + rl > m_u {
                cuda_device::ptx_asm!("trap;");
                return;
            }
            gdn_batched_multi_spec_tile(args_u, g_u, tile, rs, rs + rl, tid_u);
            vb += FUSED_CTAS as u32;
        }
        return;
    }

    let pack_flag = (mode_flags & 1) != 0;
    let m_dec_raw = lcx.a64(B_NUM_DECODE_ROWS) as u32;
    let m_dec = if m_dec_raw > m_u {
        m_u
    } else if m_dec_raw == 0 && !pack_flag {
        m_u
    } else {
        m_dec_raw
    };
    let pack_mixed = pack_flag && m_dec < m_u;

    // 1. Parallel independent decode `16`-col tiles across distinct sessions (`m_dec * 384` tiles).
    let total_dec_tiles = m_dec * BATCH_NV_TILES;
    let mut vb = bx_u;
    while vb < total_dec_tiles {
        let row = vb / BATCH_NV_TILES;
        let tile = vb - row * BATCH_NV_TILES;
        gdn_batched_decode_tile(args_u, g_u, row, tile, tid_u);
        vb += FUSED_CTAS as u32;
    }

    // 2. Optional packed mixed prefill tail `[m_dec..m_u)` sharing `meta[m_dec].gdn_state_ptr`.
    if pack_mixed {
        let mut tile = bx_u;
        while tile < NV_TILES as u32 {
            gdn_batched_pack_prefill_tile(args_u, g_u, tile, m_dec, m_u, tid_u);
            tile += FUSED_CTAS as u32;
        }
    }
}

/// Wave 4 post-accept batched GDN recurrent state commit (`36` layers x `n_groups` groups x
/// `384` `16`-col tiles, `LDG.256`/`STG.256`, `SH_F32 = 265`, `0`-ULP bit-identical to
/// `run_commit_accepted` & `run_batched`, `0` spills):
///   * Anchor row `rs + 0` was ALREADY committed inside `gdn_batched_multi_spec_tile`!
///   * When `acc_cnt == 1`: skips the group BEFORE issuing any `LDG.256` state loads (`0` reads,
///     `0` math, `0` writes -> `-226 MB` GDDR7 traffic saved per draft-miss agent).
///   * When `acc_cnt > 1`: loads post-anchor state `(s0..s7)` and advances only `rs + 1 .. rs + acc_cnt`.
#[inline(always)]
pub(crate) unsafe fn run_commit_accepted_batched(cx: &Ctx) {
    if cx.is_barrier_walk() || cx.args == 0 {
        return;
    }
    if (cx.a64(B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) == 0 {
        return;
    }
    let mut n_groups_u: u32 = {
        let meta_base = cx.a64(B_ROW_META_PTR);
        let ctrl_ptr = cx.a64(B_SPEC_CTRL_PTR);
        let v_conv_raw = cx.a64(super::fused::VGDN_CONV_BASE);
        let v_decay_raw = cx.a64(super::fused::VGDN_DECAY_BASE);
        let v_beta_raw = cx.a64(super::fused::VGDN_BETA_BASE);
        let v_conv_stride = cx.a64(super::fused::VGDN_CONV_STRIDE);
        let v_stat_stride = cx.a64(super::fused::VGDN_STAT_STRIDE);
        if meta_base == 0
            || ctrl_ptr == 0
            || v_conv_raw == 0
            || v_decay_raw == 0
            || v_beta_raw == 0
            || v_conv_stride == 0
            || v_stat_stride == 0
        {
            cuda_device::ptx_asm!("trap;");
            return;
        }
        let ng = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
        if ng == 0 || ng > CTRL_MAX_GROUPS {
            cuda_device::ptx_asm!("trap;");
            return;
        }
        ng
    };

    let mut args_u = cx.args;
    let mut v = cx.bx as u32;
    let mut tid = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") v,
        inout("+r") tid,
        inout("+r") n_groups_u,
        clobber("memory"),
    );

    const GDN_LAYERS: u32 = 36;
    const COMMIT_COL_TILE: u32 = BATCH_COL_TILE; // 16
    const COMMIT_NV_TILES: u32 = BATCH_NV_TILES; // 384
    const GROUP_TILES: u32 = GDN_LAYERS * COMMIT_NV_TILES; // 13,824
    let total_tiles = n_groups_u * GROUP_TILES;

    while v < total_tiles {
        // Check CTA-uniform `acc_cnt` BEFORE loading state: row `rs + 0` (anchor) is already
        // committed in `gdn_batched_multi_spec_tile`, so `acc_cnt == 1` skips the whole group
        // with ZERO `LDG.256` reads, ZERO delta math, and ZERO `STG.256` writes.
        let skip_grp = {
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let grp = v / GROUP_TILES;
            let ctrl_ptr = lcx.a64(B_SPEC_CTRL_PTR);
            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (grp as u64)) as *const u8) as u32;
            let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (grp as u64)) as *const u8) as u32;
            let acc_cnt = *((ctrl_ptr + CTRL_OFF_ACC_CNT + (grp as u64) * 4) as *const u32);
            if rl == 0 || acc_cnt == 0 || acc_cnt > rl || rs + rl > BATCH_MAX_ROWS {
                cuda_device::ptx_asm!("trap;");
                return;
            }
            if acc_cnt == 1 {
                let grp_end = (grp + 1) * GROUP_TILES;
                let rem_in_grp = grp_end - v;
                let skip_iters =
                    (rem_in_grp + (FUSED_CTAS as u32 - 1)) / (FUSED_CTAS as u32);
                skip_iters
            } else {
                0u32
            }
        };
        if skip_grp != 0 {
            v += skip_grp * (FUSED_CTAS as u32);
            continue;
        }

        let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) = {
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let r = (warp_id << 4) + (lane >> 1);
            let half = lane & 1;
            let grp = v / GROUP_TILES;
            let rem = v - grp * GROUP_TILES;
            let gg = rem / COMMIT_NV_TILES;
            let tile = rem - gg * COMMIT_NV_TILES;
            let h = tile >> 3;
            let cg = tile & 7;
            let c_lane = (cg << 4) + (half << 3);
            let ctrl_ptr = lcx.a64(B_SPEC_CTRL_PTR);
            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (grp as u64)) as *const u8) as u32;
            let meta_base = lcx.a64(B_ROW_META_PTR);
            let state_base = *((meta_base
                + (rs as u64) * BATCH_META_STRIDE_B
                + BATCH_META_OFF_GDN_STATE) as *const u64) as *const u16;
            let s_row = state_base.add(
                (gg as usize) * STATE_SLICE
                    + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
            );
            ld_na_v8_bf16_as_f32(s_row.add(c_lane as usize))
        };

        // Fence 1: state load -> delta-rule accumulation loop (`0/0/0 B` spill).
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") v,
            inout("+r") tid,
            inout("+r") n_groups_u,
            inout("+f") s0,
            inout("+f") s1,
            inout("+f") s2,
            inout("+f") s3,
            inout("+f") s4,
            inout("+f") s5,
            inout("+f") s6,
            inout("+f") s7,
            clobber("memory"),
        );

        {
            let lcx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let warp_id = tid >> 5;
            let lane = tid & 31;
            let r = (warp_id << 4) + (lane >> 1);
            let half = lane & 1;
            let grp = v / GROUP_TILES;
            let rem = v - grp * GROUP_TILES;
            let gg = rem / COMMIT_NV_TILES;
            let tile = rem - gg * COMMIT_NV_TILES;
            let h = tile >> 3;
            let cg = tile & 7;

            let ctrl_ptr = lcx.a64(B_SPEC_CTRL_PTR);
            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (grp as u64)) as *const u8) as u32;
            let acc_cnt = *((ctrl_ptr + CTRL_OFF_ACC_CNT + (grp as u64) * 4) as *const u32);

            let v_conv_stride = lcx.a64(super::fused::VGDN_CONV_STRIDE);
            let v_stat_stride = lcx.a64(super::fused::VGDN_STAT_STRIDE);
            let conv_g = lcx.ap_row::<f32>(super::fused::VGDN_CONV_BASE, gg, v_conv_stride * 4)
                as *const f32;
            let decay_g = lcx.ap_row::<f32>(super::fused::VGDN_DECAY_BASE, gg, v_stat_stride * 4)
                as *const f32;
            let beta_g = lcx.ap_row::<f32>(super::fused::VGDN_BETA_BASE, gg, v_stat_stride * 4)
                as *const f32;

            let kh_base = conv_g.add(QK_STRIDE + ((h / GQA as u32) * GDN_HEAD_DIM as u32) as usize);
            let vh_base = conv_g.add(
                2 * QK_STRIDE + (h * GDN_HEAD_DIM as u32 + (cg << 4)) as usize,
            );
            let sm_s = shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_RED_KV) as *const u8);
            let delta_base_s =
                shared::cvta_generic_to_shared_u32(lcx.sh_f32(SH_DELTA) as *const u8);

            // Start at `rs + 1`: `rs + 0` (anchor) is ALREADY committed in `gdn_state_ptr`.
            let mut tt = rs + 1;
            let tt_end = rs + acc_cnt;
            while tt < tt_end {
                let t_u = tt as usize;
                let k_r = *kh_base.add(t_u * QKV_STRIDE + r as usize);
                let g = *decay_g.add(t_u * DECAY_STRIDE + h as usize);
                let b = *beta_g.add(t_u * DECAY_STRIDE + h as usize);

                let mut kv0 = mul_nc_f32(s0, k_r);
                let mut kv1 = mul_nc_f32(s1, k_r);
                let mut kv2 = mul_nc_f32(s2, k_r);
                let mut kv3 = mul_nc_f32(s3, k_r);
                let mut kv4 = mul_nc_f32(s4, k_r);
                let mut kv5 = mul_nc_f32(s5, k_r);
                let mut kv6 = mul_nc_f32(s6, k_r);
                let mut kv7 = mul_nc_f32(s7, k_r);
                macro_rules! cxor8_kv_b {
                    ($mask:expr) => {{
                        kv0 += warp::shuffle_xor_f32(kv0, $mask);
                        kv1 += warp::shuffle_xor_f32(kv1, $mask);
                        kv2 += warp::shuffle_xor_f32(kv2, $mask);
                        kv3 += warp::shuffle_xor_f32(kv3, $mask);
                        kv4 += warp::shuffle_xor_f32(kv4, $mask);
                        kv5 += warp::shuffle_xor_f32(kv5, $mask);
                        kv6 += warp::shuffle_xor_f32(kv6, $mask);
                        kv7 += warp::shuffle_xor_f32(kv7, $mask);
                    }};
                }
                cxor8_kv_b!(16);
                cxor8_kv_b!(8);
                cxor8_kv_b!(4);
                cxor8_kv_b!(2);
                if lane < 2 {
                    let off_s = sm_s + (warp_id * COMMIT_COL_TILE + half * 8) * 4;
                    super::sts_v4_f32_s(off_s, kv0, kv1, kv2, kv3);
                    super::sts_v4_f32_s(off_s + 16, kv4, kv5, kv6, kv7);
                }
                lcx.sync_n(BLOCK as u32);

                if tid < COMMIT_COL_TILE {
                    let red_kv = lcx.sh_f32(SH_RED_KV);
                    let mut t = 0.0f32;
                    let mut w_i = 0u32;
                    while w_i < 8 {
                        t += *red_kv.add((w_i * COMMIT_COL_TILE + tid) as usize);
                        w_i += 1;
                    }
                    let v_col = *vh_base.add(t_u * QKV_STRIDE + tid as usize);
                    *lcx.sh_f32(SH_DELTA).add(tid as usize) = (v_col - g * t) * b;
                }
                lcx.sync_n(BLOCK as u32);

                let delta_s = delta_base_s + (half * 8) * 4;
                let (d0, d1, d2, d3) = super::lds_v4_f32_s(delta_s);
                let (d4, d5, d6, d7) = super::lds_v4_f32_s(delta_s + 16);
                s0 = s_update_rn_f32(s0, g, k_r, d0);
                s1 = s_update_rn_f32(s1, g, k_r, d1);
                s2 = s_update_rn_f32(s2, g, k_r, d2);
                s3 = s_update_rn_f32(s3, g, k_r, d3);
                s4 = s_update_rn_f32(s4, g, k_r, d4);
                s5 = s_update_rn_f32(s5, g, k_r, d5);
                s6 = s_update_rn_f32(s6, g, k_r, d6);
                s7 = s_update_rn_f32(s7, g, k_r, d7);
                tt += 1;
            }
        }

        // Fence 2: delta-rule accumulation -> streaming `STG.256` state writeback.
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") v,
            inout("+r") tid,
            inout("+r") n_groups_u,
            inout("+f") s0,
            inout("+f") s1,
            inout("+f") s2,
            inout("+f") s3,
            inout("+f") s4,
            inout("+f") s5,
            inout("+f") s6,
            inout("+f") s7,
            clobber("memory"),
        );

        let lcx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let r = (warp_id << 4) + (lane >> 1);
        let half = lane & 1;
        let grp = v / GROUP_TILES;
        let rem = v - grp * GROUP_TILES;
        let gg = rem / COMMIT_NV_TILES;
        let tile = rem - gg * COMMIT_NV_TILES;
        let h = tile >> 3;
        let cg = tile & 7;
        let c_lane = (cg << 4) + (half << 3);
        let ctrl_ptr = lcx.a64(B_SPEC_CTRL_PTR);
        let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (grp as u64)) as *const u8) as u32;
        let meta_base = lcx.a64(B_ROW_META_PTR);
        let state_base = *((meta_base
            + (rs as u64) * BATCH_META_STRIDE_B
            + BATCH_META_OFF_GDN_STATE) as *const u64) as *mut u16;
        let s_row = state_base.add(
            (gg as usize) * STATE_SLICE
                + (h * HEAD_STRIDE as u32 + r * GDN_HEAD_DIM as u32) as usize,
        );
        st_na_v8_f32_as_bf16(s_row.add(c_lane as usize), s0, s1, s2, s3, s4, s5, s6, s7);
        lcx.sync_n(BLOCK as u32);
        v += FUSED_CTAS as u32;
    }
}
