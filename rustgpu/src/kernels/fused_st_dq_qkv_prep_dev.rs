// Stage `dq_qkv_prep_dev` — DFlash2 drafter id 75 = `D_BASE + 11`, slots 4800..4863.
// Contract: ../fused.rs.
//
// Blackwell Stage-7D fused QKV projection + head RMSNorm + exact `f64` Cody-Waite RoPE:
//   - Balanced 376-CTA partition:
//     * CTAs `0..8`: 2 MXFP8 Q 16-row tiles/CTA (heads 0..1, `m16n8k32`, `W94_DRAFT_MXFP8_TBL[4+l*10]`).
//     * CTAs `8..248`: 1 MXFP8 Q 16-row tile/CTA (heads 2..31).
//     * CTAs `248..312`: 1 BF16 K 16-row tile/CTA (heads 0..7, fused with `ctx_n <= 8`).
//     * CTAs `312..376`: 1 BF16 V 16-row tile/CTA (rows 0..1024, fused with `ctx_n <= 8`).
//   - Native `1..=16` multi-agent chunking on both MXFP8 Q and BF16 K/V (`ctx_n == 0` under batch).
//   - Exact `f64` Cody-Waite `2*pi` RoPE (`dqd_ctx_rope_sincos`) for BOTH block Q/K AND context K
//     (zero `f32` phase drift at `pos >= 22k`).
//   - Releases `D_CTR_QKV[l]` (`+376`) via `red.release.gpu` (`SH_F32 = 6144 <= 24,576 B`, `0 B` spills).

use super::dflash2::{
    DFLASH2_HEAD_DIM, DFLASH2_HIDDEN_SIZE, DFLASH2_KV_DIM, DFLASH2_NUM_KV_HEADS,
    DFLASH2_NUM_LAYERS, DFLASH2_NUM_Q_HEADS, DFLASH2_Q_DIM, DFLASH2_ROPE_INV_FREQ,
};
use super::fused::{Ctx, FUSED_CTAS};
use cuda_device::{ptx_asm, warp};

/// Drafter stage id (`D_BASE + 11`).
const SID: usize = super::fused::D_QKV_PREP_DEV as usize;
const BASE: usize = SID * super::fused::ARG_STRIDE;

/// Split factor across Q heads (`DFLASH2_Q_DIM / DFLASH2_HEAD_DIM = 32`).
pub const SPLITS: usize = 32;
/// Virtual grid `(block_size, SPLITS)` metadata preserved for contract checks.
pub const GRID: (u32, u32) = (8, 32);
/// `6,144` f32 words (`24,576 B == ARENA_WIRED_MAX`): `[0..5120)` E4M3/BF16 `x` (`20,480 B`)
/// + `[5120..6144)` UE8M0 `xs` / 8-warp MMA reduction strictly within Bank-0 SMEM.
pub const SH_F32: usize = 6144;
const _: () = assert!(SH_F32 <= super::fused::SH_F32 && SH_F32 <= super::fused::ARENA_WIRED_MAX);

const A_H: usize = BASE + 0;
const A_KW: usize = BASE + 21;
const A_VW: usize = BASE + 26;
const A_QN: usize = BASE + 31;
const A_KN: usize = BASE + 36;
const A_OQ: usize = BASE + 6;
const A_OK: usize = BASE + 7;
const A_OV: usize = BASE + 8;
const A_META: usize = BASE + 9;
const A_B: usize = BASE + 10;
const A_EPS: usize = BASE + 11;
const A_LAST: usize = A_KN;

/// draft_meta word index 2 is blk_pos_base.
const DRAFT_META_BLKPOS: usize = 2;

/// SID 87 (`dq_kv_prep_bf16`) window slots read to fuse context K/V (`1 <= n_ctx <= 8`)
/// into the same BF16 `k_proj`/`v_proj` weight stream.
const BASE87: usize = super::fused::D_KV_PREP_BF16 as usize * super::fused::ARG_STRIDE; // 5568
const A87_H: usize = BASE87 + 0;
const A87_N: usize = BASE87 + 1;
const A87_POS: usize = BASE87 + 2;
const A87_WIN: usize = BASE87 + 3;
const A87_EPS: usize = BASE87 + 4;
const A87_KNORM: usize = BASE87 + 15;
const A87_OUTK: usize = BASE87 + 20;
const A87_OUTV: usize = BASE87 + 25;

/// Window 94 headroom (`6018..6058`): 40 monotone per-head arrival counters (32 Q + 8 K).
const QKV_ARR_CTR_BASE: usize = 6018;
const QK_HEADS: usize = DFLASH2_NUM_Q_HEADS + DFLASH2_NUM_KV_HEADS; // 40

// ---- static gates ----------------------------------------------------------
const _: () = assert!(super::fused::ARG_STRIDE == 64);
const _: () = assert!(SID >= 64 && SID < 96);
const _: () = assert!(BASE == 4800);
const _: () = assert!(BASE87 == 5568 && A87_OUTK == 5588 && A87_OUTV == 5593);
const _: () = assert!(A_LAST < (SID + 1) * super::fused::ARG_STRIDE);
const _: () = assert!(GRID.0 as usize * SPLITS <= FUSED_CTAS);
const _: () = assert!(DFLASH2_NUM_LAYERS == 5);
const _: () = assert!(DFLASH2_HIDDEN_SIZE % 256 == 0);
const _: () = assert!(SPLITS == DFLASH2_NUM_Q_HEADS);
const _: () = assert!(2 * DFLASH2_NUM_KV_HEADS <= SPLITS);
const _: () = assert!(FUSED_CTAS == 376 && QK_HEADS == 40 && QK_HEADS * 8 == 320);
const _: () = assert!(DFLASH2_HEAD_DIM == 128 && DFLASH2_KV_DIM == 1024);
const _: () = assert!(QKV_ARR_CTR_BASE >= 6016 && QKV_ARR_CTR_BASE + QK_HEADS <= 6080);

/// Stage-7D draft counter offsets off `dp = dt[MG_D_DENSE_PART]` for post-barrier
/// `D_CTR_QKV[l]` release (`0` live `sig_u` GPRs across `run_s7c_with_ctx_sig`).
const D_CTR_BASE_OFF_BYTES_LOCAL: u64 = 7_405_568;
const D_CTR_QKV_OFF_LOCAL: u64 = 9_472;
/// Wave 3C multi-session batched drafting metadata slot (`B_META_BASE + 16 = 5968`, `128 B` x `16`).
const B_DRAFT_BATCH_META_PTR_LOCAL: usize = 5968;
const DRAFT_BATCH_META_STRIDE: usize = 128;
const DBM_OFF_BLK_POS_BASE: usize = 0x58;
const DBM_OFF_LOCAL_TOK: usize = 0x6C;
const _: () = assert!(
    D_CTR_BASE_OFF_BYTES_LOCAL == super::fused_draft::D_CTR_BASE_OFF_BYTES
        && D_CTR_QKV_OFF_LOCAL == super::fused_draft::D_CTR_QKV_OFF
        && B_DRAFT_BATCH_META_PTR_LOCAL == 5968
        && DRAFT_BATCH_META_STRIDE == 128
        && DBM_OFF_BLK_POS_BASE == 88
        && DBM_OFF_LOCAL_TOK == 108
);

/// Bit-exact `f64` Cody-Waite `2*pi` RoPE matching `fused_st_dq_kv_prep_bf16::dev_rope_sincos`.
/// Used for BOTH block Q/K AND context K so long-context `pos >= 22k` stays phase-locked.
#[inline(always)]
unsafe fn dqd_ctx_rope_sincos(d: usize, pos: i64) -> (f32, f32) {
    const INV_2PI_F64: f64 = 1.59154943091895346e-01_f64;
    const TWO_PI_HI_F64: f64 = 6.283185303211212_f64;
    const TWO_PI_LO_F64: f64 = 3.96837447692528707e-09_f64;
    let inv_f = DFLASH2_ROPE_INV_FREQ[d & 63] as f64;
    let ang = (pos as f64) * inv_f;
    let cycles = ang * INV_2PI_F64;
    let k: f64;
    ptx_asm!("cvt.rni.f64.f64 %0, %1;", out("=d") k, in("d") cycles);
    let red = ((ang - k * TWO_PI_HI_F64) - k * TWO_PI_LO_F64) as f32;
    let c: f32;
    let s: f32;
    ptx_asm!("cos.approx.f32 %0, %2; sin.approx.f32 %1, %2;", out("=f") c, out("=f") s, in("f") red);
    (c, s)
}

#[inline(always)]
fn dqd_dst_tok_for(pos_base: i64, tok: usize, sliding_window: i32) -> usize {
    if sliding_window > 0 {
        let cap = sliding_window as i64;
        let raw = (pos_base + (tok as i64)) % cap;
        (if raw < 0 { raw + cap } else { raw }) as usize
    } else {
        tok
    }
}

#[inline(always)]
fn dqd_step_dst_tok(dst0: u32, delta: u32, win: i32) -> u32 {
    if delta == 0 || win <= 0 {
        return dst0 + delta;
    }
    let cap = win as u32;
    let d = dst0 + delta;
    if cap >= 8 {
        if d >= cap {
            d - cap
        } else {
            d
        }
    } else {
        d % cap
    }
}

#[inline(always)]
unsafe fn dqd_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

/// 8-warp parallel bit-exact in-place head RMSNorm + `f64` Cody-Waite Neox RoPE
/// (1 warp/token across `block_size`, supporting `1..=16`).
/// When `batch_meta != 0`, computes per-row `pos = DraftBatchRowMeta[tok].blk_pos_base + local_tok`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dqd_head_rmsnorm_rope_parallel(
    out_head_base: *mut f32,
    out_stride: u32,
    norm_w: *const u8,
    block_size: u32,
    blk_pos_base: i64,
    batch_meta: u64,
    eps: f32,
    warp_id: u32,
    lane: u32,
) {
    let mut tok = warp_id;
    while tok < block_size {
        let h_ptr = out_head_base.add((tok as usize) * (out_stride as usize));
        let v0 = *h_ptr.add(lane as usize);
        let v1 = *h_ptr.add((lane + 32) as usize);
        let v2 = *h_ptr.add((lane + 64) as usize);
        let v3 = *h_ptr.add((lane + 96) as usize);
        let mut ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        let mut off = 16u32;
        while off > 0 {
            ss += warp::shuffle_xor_f32(ss, off);
            off /= 2;
        }
        let inv_rms = 1.0f32 / (warp::shuffle_f32(ss, 0) / 128.0f32 + eps).sqrt();
        let pos: i64 = if batch_meta != 0 {
            let row_m = (batch_meta as *const u8).add((tok as usize) * DRAFT_BATCH_META_STRIDE);
            let row_bpb = *(row_m.add(DBM_OFF_BLK_POS_BASE) as *const i64);
            let row_lt = *(row_m.add(DBM_OFF_LOCAL_TOK) as *const u16) as i64;
            row_bpb + row_lt
        } else {
            blk_pos_base + (tok as i64)
        };

        let d_a = lane;
        let d_b = lane + 64;
        let nw_a = super::bf16_at(norm_w, d_a as usize);
        let nw_b = super::bf16_at(norm_w, d_b as usize);
        let x1 = v0 * inv_rms * nw_a;
        let x2 = v2 * inv_rms * nw_b;
        let (c, s) = dqd_ctx_rope_sincos(d_a as usize, pos);
        *h_ptr.add(d_a as usize) = x1 * c - x2 * s;
        *h_ptr.add(d_b as usize) = x1 * s + x2 * c;

        let d_a2 = lane + 32;
        let d_b2 = lane + 96;
        let nw_a2 = super::bf16_at(norm_w, d_a2 as usize);
        let nw_b2 = super::bf16_at(norm_w, d_b2 as usize);
        let x1_2 = v1 * inv_rms * nw_a2;
        let x2_2 = v3 * inv_rms * nw_b2;
        let (c2, s2) = dqd_ctx_rope_sincos(d_a2 as usize, pos);
        *h_ptr.add(d_a2 as usize) = x1_2 * c2 - x2_2 * s2;
        *h_ptr.add(d_b2 as usize) = x1_2 * s2 + x2_2 * c2;

        tok += 8;
    }
}

/// 8-warp parallel bit-exact context K head RMSNorm + `f64` Cody-Waite RoPE (1 warp/token).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dqd_ctx_k_norm_rope_parallel(
    out_k: *mut f32,
    k_norm: *const u8,
    head_local: usize,
    ctx_n: u32,
    pos_base: i64,
    win: i32,
    eps: f32,
    warp_id: u32,
    lane: usize,
) {
    let mut dst0 = dqd_dst_tok_for(pos_base, 0, win) as u32;
    ptx_asm!("", inout("+r") dst0);
    let t = warp_id;
    if t < ctx_n {
        let dst_tok = dqd_step_dst_tok(dst0, t, win) as usize;
        let k_dst = out_k.add((dst_tok * DFLASH2_NUM_KV_HEADS + head_local) * DFLASH2_HEAD_DIM);
        let v0 = *k_dst.add(lane);
        let v1 = *k_dst.add(lane + 32);
        let v2 = *k_dst.add(lane + 64);
        let v3 = *k_dst.add(lane + 96);

        let mut ss0 = v0 * v0;
        let mut ss1 = v1 * v1;
        let mut ss2 = v2 * v2;
        let mut ss3 = v3 * v3;
        let mut off = 16u32;
        while off > 0 {
            ss0 += warp::shuffle_xor_f32(ss0, off);
            ss1 += warp::shuffle_xor_f32(ss1, off);
            ss2 += warp::shuffle_xor_f32(ss2, off);
            ss3 += warp::shuffle_xor_f32(ss3, off);
            off /= 2;
        }
        let tot = ((ss0 + ss1) + ss2) + ss3;
        let inv_rms = 1.0f32 / (tot / (DFLASH2_HEAD_DIM as f32) + eps).sqrt();
        let pos = pos_base + (t as i64);

        let d_a = lane;
        let d_b = lane + 64;
        let nw_a = super::bf16_at(k_norm, d_a);
        let nw_b = super::bf16_at(k_norm, d_b);
        let x1 = v0 * inv_rms * nw_a;
        let x2 = v2 * inv_rms * nw_b;
        let (c, s) = dqd_ctx_rope_sincos(d_a, pos);
        *k_dst.add(d_a) = x1 * c - x2 * s;
        *k_dst.add(d_b) = x1 * s + x2 * c;

        let d_a2 = lane + 32;
        let d_b2 = lane + 96;
        let nw_a2 = super::bf16_at(k_norm, d_a2);
        let nw_b2 = super::bf16_at(k_norm, d_b2);
        let x1_2 = v1 * inv_rms * nw_a2;
        let x2_2 = v3 * inv_rms * nw_b2;
        let (c2, s2) = dqd_ctx_rope_sincos(d_a2, pos);
        *k_dst.add(d_a2) = x1_2 * c2 - x2_2 * s2;
        *k_dst.add(d_b2) = x1_2 * s2 + x2_2 * c2;
    }
}

// =============================================================================
// Blackwell MXFP8 (Q) + BF16 (K/V) Tensor Core Stage-7D `qkv_prep_dev`
// =============================================================================

#[inline(always)]
unsafe fn qkv_tc_prefetch_l2(p: *const u16) {
    ptx_asm!("prefetch.global.L2 [%0];", in("l") p as u64);
}

#[inline(always)]
unsafe fn qkv_tc_ldg_v2_f32(p: *const f32) -> (f32, f32) {
    let (a, b): (f32, f32);
    ptx_asm!(
        "ld.global.v2.f32 {%0,%1}, [%2];",
        out("=f") a,
        out("=f") b,
        in("l") p,
    );
    (a, b)
}

#[inline(always)]
unsafe fn qkv_tc_lds_v4_u32_off<const OFF: u32>(saddr: u32) -> (u32, u32, u32, u32) {
    let (a, b, c, d): (u32, u32, u32, u32);
    match OFF {
        0 => ptx_asm!(
            "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr,
        ),
        256 => ptx_asm!(
            "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+256];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr,
        ),
        _ => ptx_asm!(
            "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+512];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr,
        ),
    }
    (a, b, c, d)
}

#[inline(always)]
unsafe fn qkv_tc_mma_m16n8k16_bf16(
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
    ptx_asm!(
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

/// Packed `b + row_ctx_n <= 4` single-staging of ALL `2,560` cols (`20,480 B`, `0` inner `bar.sync`).
#[inline(always)]
unsafe fn qkv_tc_stage_packed_2560_b4_smem(
    x_blk: *const f32,
    x_ctx: *const f32,
    b: u32,
    row_ctx_n: u32,
    tid_u: u32,
    sh_s: u32,
) {
    let total = b + row_ctx_n;
    let mut idx = tid_u;
    while idx < 1280 {
        let s32 = (idx >> 4) as usize;
        let lane_st = (idx & 15) as usize;
        let tok = (lane_st >> 2) as u32;
        let q = lane_st & 3;
        let (c0, c1, c2, c3) = if tok < total {
            let xr = if tok < b {
                x_blk.add((tok as usize) * DFLASH2_HIDDEN_SIZE + s32 * 32 + (q << 1))
            } else {
                x_ctx.add(((tok - b) as usize) * DFLASH2_HIDDEN_SIZE + s32 * 32 + (q << 1))
            };
            let (e0, o0) = qkv_tc_ldg_v2_f32(xr);
            let (e1, o1) = qkv_tc_ldg_v2_f32(xr.add(8));
            let (e2, o2) = qkv_tc_ldg_v2_f32(xr.add(16));
            let (e3, o3) = qkv_tc_ldg_v2_f32(xr.add(24));
            (
                super::cvt_rn_bf16x2(e0, o0),
                super::cvt_rn_bf16x2(e1, o1),
                super::cvt_rn_bf16x2(e2, o2),
                super::cvt_rn_bf16x2(e3, o3),
            )
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        super::sts_v4_u32_s(sh_s + (idx << 4), c0, c1, c2, c3);
        idx += 256;
    }
}

/// Uninterrupted `5`-step Depth=2 BF16 TC over ALL `K = 2560` from packed `b <= 4` SMEM.
#[inline(always)]
unsafe fn qkv_tc_tile_k40_b4(
    w_proj: *const u16,
    sh_s: u32,
    row_base: u32,
    warp_id: u32,
    lane: u32,
) -> (f32, f32, f32, f32) {
    let mut wp_u = w_proj as u64;
    let mut r_b = row_base;
    let mut w_u = warp_id;
    let mut l_u = lane;
    ptx_asm!("", inout("+l") wp_u, inout("+r") r_b, inout("+r") w_u, inout("+r") l_u);
    let wp = wp_u as *const u16;
    let group_id = l_u >> 2;
    let q = (l_u & 3) as usize;
    let r0 = (r_b + group_id) as usize;
    let r1 = r0 + 8;
    let k64_lo = w_u * 5;
    let k_start = (k64_lo as usize) * 64 + q * 16;
    let mut wrow0 = wp.add(r0 * DFLASH2_HIDDEN_SIZE + k_start);
    let mut wrow1 = wp.add(r1 * DFLASH2_HIDDEN_SIZE + k_start);

    let mut wa = super::w_ldg_v4_u64_l2ef(wrow0 as *const u32);
    let mut wb = super::w_ldg_v4_u64_l2ef(wrow1 as *const u32);
    if q < 2 {
        let pf_off = (q + 1) * 64;
        qkv_tc_prefetch_l2(wrow0.add(pf_off));
        qkv_tc_prefetch_l2(wrow1.add(pf_off));
    }

    let mut s_b = sh_s + (k64_lo << 9) + ((l_u & 15) << 4);
    let is_lo_lane = l_u < 16;
    let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut st = 0u32;
    while st < 5 {
        let cy_s: u32;
        ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_s);
        st = st.wrapping_add(cy_s);
        let (la0, la1, la2, la3) = super::quad_transpose_4x4(
            wa.0 as u32,
            (wa.0 >> 32) as u32,
            wa.1 as u32,
            (wa.1 >> 32) as u32,
            l_u,
        );
        let (ha0, ha1, ha2, ha3) = super::quad_transpose_4x4(
            wa.2 as u32,
            (wa.2 >> 32) as u32,
            wa.3 as u32,
            (wa.3 >> 32) as u32,
            l_u,
        );
        if st + 1 < 5 {
            wrow0 = wrow0.add(64);
            wa = super::w_ldg_v4_u64_l2ef(wrow0 as *const u32);
            if st + 3 < 5 && q == 0 {
                qkv_tc_prefetch_l2(wrow0.add(128));
            }
        }

        let (lb0, lb1, lb2, lb3) = super::quad_transpose_4x4(
            wb.0 as u32,
            (wb.0 >> 32) as u32,
            wb.1 as u32,
            (wb.1 >> 32) as u32,
            l_u,
        );
        let (hb0, hb1, hb2, hb3) = super::quad_transpose_4x4(
            wb.2 as u32,
            (wb.2 >> 32) as u32,
            wb.3 as u32,
            (wb.3 >> 32) as u32,
            l_u,
        );
        if st + 1 < 5 {
            wrow1 = wrow1.add(64);
            wb = super::w_ldg_v4_u64_l2ef(wrow1 as *const u32);
            if st + 3 < 5 && q == 0 {
                qkv_tc_prefetch_l2(wrow1.add(128));
            }
        }

        let (x0_0, x1_0, x0_1, x1_1) = if is_lo_lane {
            qkv_tc_lds_v4_u32_off::<0>(s_b)
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la0, lb0, ha0, hb0, x0_0, x1_0);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la1, lb1, ha1, hb1, x0_1, x1_1);

        let (x0_2, x1_2, x0_3, x1_3) = if is_lo_lane {
            qkv_tc_lds_v4_u32_off::<256>(s_b)
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la2, lb2, ha2, hb2, x0_2, x1_2);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la3, lb3, ha3, hb3, x0_3, x1_3);

        s_b += 512;
        st += 1;
    }
    (d0, d1, d2, d3)
}

/// Stage packed `[block[0..b], ctx[0..row_ctx_n]]` (`b + row_ctx_n <= 8`) across `1,280` cols.
#[inline(always)]
unsafe fn qkv_tc_stage_packed_1280_smem(
    x_blk: *const f32,
    x_ctx: *const f32,
    b: u32,
    row_ctx_n: u32,
    k_base: usize,
    tid_u: u32,
    sh_s: u32,
) {
    let total = b + row_ctx_n;
    let mut idx = tid_u;
    while idx < 1280 {
        let s32 = (idx >> 5) as usize;
        let lane_st = (idx & 31) as usize;
        let tok = (lane_st >> 2) as u32;
        let q = lane_st & 3;
        let (c0, c1, c2, c3) = if tok < total {
            let xr = if tok < b {
                x_blk.add((tok as usize) * DFLASH2_HIDDEN_SIZE + k_base + s32 * 32 + (q << 1))
            } else {
                x_ctx.add(
                    ((tok - b) as usize) * DFLASH2_HIDDEN_SIZE + k_base + s32 * 32 + (q << 1),
                )
            };
            let (e0, o0) = qkv_tc_ldg_v2_f32(xr);
            let (e1, o1) = qkv_tc_ldg_v2_f32(xr.add(8));
            let (e2, o2) = qkv_tc_ldg_v2_f32(xr.add(16));
            let (e3, o3) = qkv_tc_ldg_v2_f32(xr.add(24));
            (
                super::cvt_rn_bf16x2(e0, o0),
                super::cvt_rn_bf16x2(e1, o1),
                super::cvt_rn_bf16x2(e2, o2),
                super::cvt_rn_bf16x2(e3, o3),
            )
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        super::sts_v4_u32_s(sh_s + (idx << 4), c0, c1, c2, c3);
        idx += 256;
    }
}

/// Stage single activation matrix (`cur_n <= 8`) across `640` cols (`10,240 B` Bank-0 SMEM).
#[inline(always)]
unsafe fn qkv_tc_stage_640_smem(
    x_base: *const f32,
    cur_n: u32,
    k_base: usize,
    tid_u: u32,
    sh_s: u32,
) {
    let mut idx = tid_u;
    while idx < 640 {
        let s32 = (idx >> 5) as usize;
        let lane_st = (idx & 31) as usize;
        let tok = (lane_st >> 2) as u32;
        let q = lane_st & 3;
        let (c0, c1, c2, c3) = if tok < cur_n {
            let xr =
                x_base.add((tok as usize) * DFLASH2_HIDDEN_SIZE + k_base + s32 * 32 + (q << 1));
            let (e0, o0) = qkv_tc_ldg_v2_f32(xr);
            let (e1, o1) = qkv_tc_ldg_v2_f32(xr.add(8));
            let (e2, o2) = qkv_tc_ldg_v2_f32(xr.add(16));
            let (e3, o3) = qkv_tc_ldg_v2_f32(xr.add(24));
            (
                super::cvt_rn_bf16x2(e0, o0),
                super::cvt_rn_bf16x2(e1, o1),
                super::cvt_rn_bf16x2(e2, o2),
                super::cvt_rn_bf16x2(e3, o3),
            )
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        super::sts_v4_u32_s(sh_s + (idx << 4), c0, c1, c2, c3);
        idx += 256;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn qkv_tc_tile_k64_range(
    w_proj: *const u16,
    sh_s: u32,
    row_base: u32,
    k_chunk_base: usize,
    k64_lo: u32,
    k64_hi: u32,
    lane: u32,
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
) -> (f32, f32, f32, f32) {
    let mut wp_u = w_proj as u64;
    let mut r_b = row_base;
    let mut l_u = lane;
    ptx_asm!("", inout("+l") wp_u, inout("+r") r_b, inout("+r") l_u);
    let wp = wp_u as *const u16;
    let group_id = l_u >> 2;
    let q = (l_u & 3) as usize;
    let r0 = (r_b + group_id) as usize;
    let r1 = r0 + 8;
    let k_start = k_chunk_base + (k64_lo as usize) * 64 + q * 16;
    let mut wrow0 = wp.add(r0 * DFLASH2_HIDDEN_SIZE + k_start);
    let mut wrow1 = wp.add(r1 * DFLASH2_HIDDEN_SIZE + k_start);

    let mut wa = super::w_ldg_v4_u64_l2ef(wrow0 as *const u32);
    let mut wb = super::w_ldg_v4_u64_l2ef(wrow1 as *const u32);
    if k64_lo + 1 < k64_hi {
        qkv_tc_prefetch_l2(wrow0.add(64));
        qkv_tc_prefetch_l2(wrow1.add(64));
    }

    let mut s_b = sh_s + (k64_lo << 10) + (l_u << 4);
    let mut k64 = k64_lo;
    while k64 < k64_hi {
        let (la0, la1, la2, la3) = super::quad_transpose_4x4(
            wa.0 as u32,
            (wa.0 >> 32) as u32,
            wa.1 as u32,
            (wa.1 >> 32) as u32,
            l_u,
        );
        let (ha0, ha1, ha2, ha3) = super::quad_transpose_4x4(
            wa.2 as u32,
            (wa.2 >> 32) as u32,
            wa.3 as u32,
            (wa.3 >> 32) as u32,
            l_u,
        );
        if k64 + 1 < k64_hi {
            wrow0 = wrow0.add(64);
            wa = super::w_ldg_v4_u64_l2ef(wrow0 as *const u32);
            if k64 + 2 < k64_hi {
                qkv_tc_prefetch_l2(wrow0.add(64));
            }
        }

        let (lb0, lb1, lb2, lb3) = super::quad_transpose_4x4(
            wb.0 as u32,
            (wb.0 >> 32) as u32,
            wb.1 as u32,
            (wb.1 >> 32) as u32,
            l_u,
        );
        let (hb0, hb1, hb2, hb3) = super::quad_transpose_4x4(
            wb.2 as u32,
            (wb.2 >> 32) as u32,
            wb.3 as u32,
            (wb.3 >> 32) as u32,
            l_u,
        );
        if k64 + 1 < k64_hi {
            wrow1 = wrow1.add(64);
            wb = super::w_ldg_v4_u64_l2ef(wrow1 as *const u32);
            if k64 + 2 < k64_hi {
                qkv_tc_prefetch_l2(wrow1.add(64));
            }
        }

        let (x0_0, x1_0, x0_1, x1_1) = qkv_tc_lds_v4_u32_off::<0>(s_b);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la0, lb0, ha0, hb0, x0_0, x1_0);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la1, lb1, ha1, hb1, x0_1, x1_1);

        let (x0_2, x1_2, x0_3, x1_3) = qkv_tc_lds_v4_u32_off::<512>(s_b);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la2, lb2, ha2, hb2, x0_2, x1_2);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la3, lb3, ha3, hb3, x0_3, x1_3);

        s_b += 1024;
        k64 += 1;
    }
    (d0, d1, d2, d3)
}

/// Dual-B `640`-col weight-once TC step for `b + row_ctx_n > 8`: loads each K/V weight ONCE
/// and runs MMAs against both `sh_blk` (`[0..10240 B)`) and `sh_ctx` (`[10240..20480 B)`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn qkv_tc_tile_dual_k64_range(
    w_proj: *const u16,
    sh_blk_s: u32,
    sh_ctx_s: u32,
    row_base: u32,
    k_chunk_base: usize,
    k64_lo: u32,
    k64_hi: u32,
    lane: u32,
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
    mut c0: f32,
    mut c1: f32,
    mut c2: f32,
    mut c3: f32,
) -> ((f32, f32, f32, f32), (f32, f32, f32, f32)) {
    let mut wp_u = w_proj as u64;
    let mut r_b = row_base;
    let mut l_u = lane;
    ptx_asm!("", inout("+l") wp_u, inout("+r") r_b, inout("+r") l_u);
    let wp = wp_u as *const u16;
    let group_id = l_u >> 2;
    let q = (l_u & 3) as usize;
    let r0 = (r_b + group_id) as usize;
    let r1 = r0 + 8;
    let k_start = k_chunk_base + (k64_lo as usize) * 64 + q * 16;
    let mut wrow0 = wp.add(r0 * DFLASH2_HIDDEN_SIZE + k_start);
    let mut wrow1 = wp.add(r1 * DFLASH2_HIDDEN_SIZE + k_start);

    let mut wa = super::w_ldg_v4_u64_l2ef(wrow0 as *const u32);
    let mut wb = super::w_ldg_v4_u64_l2ef(wrow1 as *const u32);
    if k64_lo + 1 < k64_hi {
        qkv_tc_prefetch_l2(wrow0.add(64));
        qkv_tc_prefetch_l2(wrow1.add(64));
    }

    let mut sb_blk = sh_blk_s + (k64_lo << 10) + (l_u << 4);
    let mut sb_ctx = sh_ctx_s + (k64_lo << 10) + (l_u << 4);
    let mut k64 = k64_lo;
    while k64 < k64_hi {
        let (la0, la1, la2, la3) = super::quad_transpose_4x4(
            wa.0 as u32,
            (wa.0 >> 32) as u32,
            wa.1 as u32,
            (wa.1 >> 32) as u32,
            l_u,
        );
        let (ha0, ha1, ha2, ha3) = super::quad_transpose_4x4(
            wa.2 as u32,
            (wa.2 >> 32) as u32,
            wa.3 as u32,
            (wa.3 >> 32) as u32,
            l_u,
        );
        if k64 + 1 < k64_hi {
            wrow0 = wrow0.add(64);
            wa = super::w_ldg_v4_u64_l2ef(wrow0 as *const u32);
            if k64 + 2 < k64_hi {
                qkv_tc_prefetch_l2(wrow0.add(64));
            }
        }

        let (lb0, lb1, lb2, lb3) = super::quad_transpose_4x4(
            wb.0 as u32,
            (wb.0 >> 32) as u32,
            wb.1 as u32,
            (wb.1 >> 32) as u32,
            l_u,
        );
        let (hb0, hb1, hb2, hb3) = super::quad_transpose_4x4(
            wb.2 as u32,
            (wb.2 >> 32) as u32,
            wb.3 as u32,
            (wb.3 >> 32) as u32,
            l_u,
        );
        if k64 + 1 < k64_hi {
            wrow1 = wrow1.add(64);
            wb = super::w_ldg_v4_u64_l2ef(wrow1 as *const u32);
            if k64 + 2 < k64_hi {
                qkv_tc_prefetch_l2(wrow1.add(64));
            }
        }

        let (x0_0, x1_0, x0_1, x1_1) = qkv_tc_lds_v4_u32_off::<0>(sb_blk);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la0, lb0, ha0, hb0, x0_0, x1_0);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la1, lb1, ha1, hb1, x0_1, x1_1);
        let (x0_2, x1_2, x0_3, x1_3) = qkv_tc_lds_v4_u32_off::<512>(sb_blk);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la2, lb2, ha2, hb2, x0_2, x1_2);
        (d0, d1, d2, d3) = qkv_tc_mma_m16n8k16_bf16(d0, d1, d2, d3, la3, lb3, ha3, hb3, x0_3, x1_3);

        let (y0_0, y1_0, y0_1, y1_1) = qkv_tc_lds_v4_u32_off::<0>(sb_ctx);
        (c0, c1, c2, c3) = qkv_tc_mma_m16n8k16_bf16(c0, c1, c2, c3, la0, lb0, ha0, hb0, y0_0, y1_0);
        (c0, c1, c2, c3) = qkv_tc_mma_m16n8k16_bf16(c0, c1, c2, c3, la1, lb1, ha1, hb1, y0_1, y1_1);
        let (y0_2, y1_2, y0_3, y1_3) = qkv_tc_lds_v4_u32_off::<512>(sb_ctx);
        (c0, c1, c2, c3) = qkv_tc_mma_m16n8k16_bf16(c0, c1, c2, c3, la2, lb2, ha2, hb2, y0_2, y1_2);
        (c0, c1, c2, c3) = qkv_tc_mma_m16n8k16_bf16(c0, c1, c2, c3, la3, lb3, ha3, hb3, y0_3, y1_3);

        sb_blk += 1024;
        sb_ctx += 1024;
        k64 += 1;
    }
    ((d0, d1, d2, d3), (c0, c1, c2, c3))
}

/// Reduce 8 warps' `(d0..d3)` in Bank-0 `sh_red` and write coalesced 16-row outputs for
/// packed `[block[tok_base .. tok_base + b], ctx[0..row_ctx_n]]` (`b + row_ctx_n <= 8`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn qkv_tc_reduce_store_packed(
    sh_red: *mut f32,
    args: u64,
    out_slot: u32,
    ctx_out_slot: u32,
    row_base: u32,
    out_stride: u32,
    tok_base: u32,
    b: u32,
    row_ctx_n: u32,
    tid: u32,
    d0: f32,
    d1: f32,
    d2: f32,
    d3: f32,
) {
    let total = b + row_ctx_n;
    let warp_id = (tid >> 5) as usize;
    let lane = (tid & 31) as usize;
    let group_id = lane >> 2;
    let col0 = (lane & 3) << 1;
    let w_off = warp_id * 128;
    if (col0 as u32) < total {
        *sh_red.add(w_off + group_id * 8 + col0) = d0;
        *sh_red.add(w_off + (group_id + 8) * 8 + col0) = d2;
        if (col0 as u32) + 1 < total {
            *sh_red.add(w_off + group_id * 8 + col0 + 1) = d1;
            *sh_red.add(w_off + (group_id + 8) * 8 + col0 + 1) = d3;
        }
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    if tid < (total << 4) {
        let r_loc = (tid & 15) as usize;
        let tok = tid >> 4;
        let off = r_loc * 8 + (tok as usize);
        let mut sum = 0.0f32;
        let mut ww = 0usize;
        while ww < 8 {
            sum += *sh_red.add(ww * 128 + off);
            ww += 1;
        }
        let r_global = (row_base as usize) + r_loc;
        if tok < b {
            let out_base = super::arg_u64(args, out_slot as usize) as *mut f32;
            *out_base.add(((tok_base + tok) as usize) * (out_stride as usize) + r_global) = sum;
        } else if ctx_out_slot != 0 {
            let ctx_out = super::arg_u64(args, ctx_out_slot as usize) as *mut f32;
            let pos_base = super::arg_u64(args, A87_POS) as i64;
            let win = super::arg_u64(args, A87_WIN) as i32;
            let dst0 = dqd_dst_tok_for(pos_base, 0, win) as u32;
            let dst_tok = dqd_step_dst_tok(dst0, tok - b, win) as usize;
            *ctx_out.add(dst_tok * DFLASH2_KV_DIM + r_global) = sum;
        }
    }
}

/// Reduce 8 warps' `(d0..d3)` in `sh_red` and write coalesced 16-row outputs to either block or ctx.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn qkv_tc_reduce_store_single(
    sh_red: *mut f32,
    args: u64,
    out_slot: u32,
    is_ctx_ring: bool,
    row_base: u32,
    out_stride: u32,
    n_toks: u32,
    tid: u32,
    d0: f32,
    d1: f32,
    d2: f32,
    d3: f32,
) {
    let warp_id = (tid >> 5) as usize;
    let lane = (tid & 31) as usize;
    let group_id = lane >> 2;
    let col0 = (lane & 3) << 1;
    let w_off = warp_id * 128;
    if (col0 as u32) < n_toks {
        *sh_red.add(w_off + group_id * 8 + col0) = d0;
        *sh_red.add(w_off + (group_id + 8) * 8 + col0) = d2;
        if (col0 as u32) + 1 < n_toks {
            *sh_red.add(w_off + group_id * 8 + col0 + 1) = d1;
            *sh_red.add(w_off + (group_id + 8) * 8 + col0 + 1) = d3;
        }
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    if tid < (n_toks << 4) {
        let r_loc = (tid & 15) as usize;
        let tok = tid >> 4;
        let off = r_loc * 8 + (tok as usize);
        let mut sum = 0.0f32;
        let mut ww = 0usize;
        while ww < 8 {
            sum += *sh_red.add(ww * 128 + off);
            ww += 1;
        }
        let r_global = (row_base as usize) + r_loc;
        let out_base = super::arg_u64(args, out_slot as usize) as *mut f32;
        if is_ctx_ring {
            let pos_base = super::arg_u64(args, A87_POS) as i64;
            let win = super::arg_u64(args, A87_WIN) as i32;
            let dst0 = dqd_dst_tok_for(pos_base, 0, win) as u32;
            let dst_tok = dqd_step_dst_tok(dst0, tok, win) as usize;
            *out_base.add(dst_tok * DFLASH2_KV_DIM + r_global) = sum;
        } else {
            *out_base.add((tok as usize) * (out_stride as usize) + r_global) = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn qkv_proj_tc_s7c(
    cx: &Ctx,
    s_args: u64,
    s_l: u32,
    wait_u: u64,
    wait_t: u32,
    bx: u32,
    tid: u32,
    b: u32,
    ctx_n: u32,
) {
    let li = s_l as usize;
    // Balanced 376-CTA Q/K/V partition (`8` double-tile MXFP8 Q CTAs + `240` single-tile MXFP8 Q
    // CTAs + `64` single-tile BF16 K CTAs + `64` single-tile BF16 V CTAs).
    let (row_base, w_slot, out_slot, out_stride, ctx_out_slot, row_ctx_n) = if bx < 8 {
        let head_idx = bx >> 2;
        let sub2 = bx & 3;
        (
            head_idx * DFLASH2_HEAD_DIM as u32 + sub2 * 32,
            0u32,
            A_OQ as u32,
            DFLASH2_Q_DIM as u32,
            0u32,
            0u32,
        )
    } else if bx < 248 {
        let q_idx = bx - 8;
        let head_idx = 2 + (q_idx >> 3);
        let sub = q_idx & 7;
        (
            head_idx * DFLASH2_HEAD_DIM as u32 + sub * 16,
            0u32,
            A_OQ as u32,
            DFLASH2_Q_DIM as u32,
            0u32,
            0u32,
        )
    } else if bx < 312 {
        let k_idx = bx - 248;
        let head_local = k_idx >> 3;
        let sub = k_idx & 7;
        (
            head_local * DFLASH2_HEAD_DIM as u32 + sub * 16,
            (A_KW + li) as u32,
            A_OK as u32,
            DFLASH2_KV_DIM as u32,
            if ctx_n > 0 { (A87_OUTK + li) as u32 } else { 0u32 },
            ctx_n,
        )
    } else {
        let v_cta = bx - 312;
        (
            v_cta * 16,
            (A_VW + li) as u32,
            A_OV as u32,
            DFLASH2_KV_DIM as u32,
            if ctx_n > 0 { (A87_OUTV + li) as u32 } else { 0u32 },
            ctx_n,
        )
    };

    // Zero-GPR L2 pre-warm of Wave-0 MXFP8 Q / BF16 K / BF16 V weights before waiting on `D_CTR_CONV_A[l]`.
    {
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let group_id = lane >> 2;
        let q = (lane & 3) as usize;
        if bx < 248 {
            let (qw_mx, qs_mx) = super::fused_draft::draft_mxfp8_pair(s_args, 4 + li * 10);
            let has_extra_q = bx < 8;
            let k128_lo0 = ((warp_id * 20) >> 3) as usize;
            let k128_hi0 = (((warp_id + 1) * 20) >> 3) as usize;
            let qp = qw_mx as *const u8;
            let r0 = (row_base + group_id) as usize;
            let k_off = (k128_lo0 << 7) + (q << 5);
            ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add(r0 * DFLASH2_HIDDEN_SIZE + k_off));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add((r0 + 8) * DFLASH2_HIDDEN_SIZE + k_off));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add(r0 * DFLASH2_HIDDEN_SIZE + k_off + 128));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add((r0 + 8) * DFLASH2_HIDDEN_SIZE + k_off + 128));
            if q == 0 && k128_hi0 - k128_lo0 > 2 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add(r0 * DFLASH2_HIDDEN_SIZE + k_off + 256));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add((r0 + 8) * DFLASH2_HIDDEN_SIZE + k_off + 256));
            }
            if has_extra_q && q == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add((r0 + 16) * DFLASH2_HIDDEN_SIZE + k_off));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") qp.add((r0 + 24) * DFLASH2_HIDDEN_SIZE + k_off));
            }
            if warp_id == 0 && q == 0 {
                let qs = qs_mx as *const u8;
                ptx_asm!("prefetch.global.L2 [%0];", in("l") qs.add(r0 * 80));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") qs.add((r0 + 8) * 80));
                if has_extra_q {
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") qs.add((r0 + 16) * 80));
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") qs.add((r0 + 24) * 80));
                }
            }
        } else {
            let wp = super::arg_u64(s_args, w_slot as usize) as *const u16;
            let k64_lo0 = if b.min(8) + row_ctx_n <= 4 {
                (warp_id * 5) as usize
            } else {
                ((warp_id * 20) >> 3) as usize
            };
            let r0 = (row_base + group_id) as usize;
            let k_off = k64_lo0 * 64 + q * 16;
            qkv_tc_prefetch_l2(wp.add(r0 * DFLASH2_HIDDEN_SIZE + k_off));
            qkv_tc_prefetch_l2(wp.add((r0 + 8) * DFLASH2_HIDDEN_SIZE + k_off));
            qkv_tc_prefetch_l2(wp.add(r0 * DFLASH2_HIDDEN_SIZE + k_off + 64));
            qkv_tc_prefetch_l2(wp.add((r0 + 8) * DFLASH2_HIDDEN_SIZE + k_off + 64));
            if q == 0 {
                qkv_tc_prefetch_l2(wp.add(r0 * DFLASH2_HIDDEN_SIZE + k_off + 128));
                qkv_tc_prefetch_l2(wp.add((r0 + 8) * DFLASH2_HIDDEN_SIZE + k_off + 128));
            }
        }
    }

    if wait_u != 0 {
        if tid == 0 {
            while (dqd_ld_relaxed_gpu_u32(wait_u as *const u32).wrapping_sub(wait_t) as i32) < 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let mut c_args = s_args;
    let mut c_l = s_l;
    let mut c_tid = tid;
    let mut c_bx = bx;
    let mut c_rb = row_base;
    let mut c_ws = w_slot;
    let mut c_os = out_slot;
    let mut c_st = out_stride;
    let mut c_cs = ctx_out_slot;
    let mut c_b = b;
    let mut c_cn = row_ctx_n;
    ptx_asm!(
        "",
        inout("+l") c_args,
        inout("+r") c_l,
        inout("+r") c_tid,
        inout("+r") c_bx,
        inout("+r") c_rb,
        inout("+r") c_ws,
        inout("+r") c_os,
        inout("+r") c_st,
        inout("+r") c_cs,
        inout("+r") c_b,
        inout("+r") c_cn,
        clobber("memory"),
    );

    let sh_ptr = cx.sh_f32(0);
    let sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
    let sh_red = sh_ptr.add(5120);
    let warp_id = c_tid >> 5;
    let lane = c_tid & 31;
    let x_blk = super::arg_u64(c_args, A_H) as *const f32;

    // Blackwell `m16n8k32` native MXFP8 fast path for all 248 Q CTAs (`bx < 248`, `K = 2560`,
    // loops `<= 8`-token chunks natively for `b in 1..=16`; `bx < 8` computes 2 Q tiles sharing SMEM).
    if c_bx < 248 {
        let (qw_mx, qs_mx) = super::fused_draft::draft_mxfp8_pair(c_args, 4 + (c_l as usize) * 10);
        let sh_xs_s = sh_s + 20480;
        let rr = lane >> 2;
        let q = lane & 3;
        let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
        let lane_x_off = sh_s + (lane << 2);
        let tok_xs_off = sh_xs_s + rr * 80;
        let k_lo = (warp_id * 20) >> 3;
        let k_hi = ((warp_id + 1) * 20) >> 3;
        let q_mx = qw_mx as *const u8;
        let q_sc = qs_mx as *const u8;
        let w_row0 =
            q_mx.add(((c_rb + rr) as usize) * DFLASH2_HIDDEN_SIZE + ((q as usize) << 5));
        let w_row1 = w_row0.add(8 * DFLASH2_HIDDEN_SIZE);
        let sc_row = q_sc.add(((c_rb + sfa_lo) as usize) * 80);

        let mut tok_base = 0u32;
        loop {
            let cy_q: u32;
            ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_q);
            tok_base = tok_base.wrapping_add(cy_q);
            if tok_base >= c_b {
                break;
            }
            let cur_b = (c_b - tok_base).min(8);
            let x_chunk = x_blk.add((tok_base as usize) * DFLASH2_HIDDEN_SIZE);
            let tok_live = rr < cur_b;
            super::tc_stage_x_e4m3_groups::<80>(
                x_chunk,
                DFLASH2_HIDDEN_SIZE as u32,
                0,
                cur_b,
                sh_s,
                sh_xs_s,
                c_tid,
            );

            let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            {
                let mut cw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((k_lo as usize) << 7) as *const u32);
                let mut cw1 = super::w_ldg_v4_u64_l2ef(w_row1.add((k_lo as usize) << 7) as *const u32);
                let mut csc = super::tc_ld_nc_u32(sc_row.add((k_lo as usize) << 2) as *const u32);
                let k1 = k_lo + 1;
                let mut nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((k1 as usize) << 7) as *const u32);
                let mut nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add((k1 as usize) << 7) as *const u32);
                let mut nsc = super::tc_ld_nc_u32(sc_row.add((k1 as usize) << 2) as *const u32);
                if q == 0 && k_lo + 2 < k_hi {
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(((k_lo + 2) as usize) << 7));
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row1.add(((k_lo + 2) as usize) << 7));
                }
                if c_bx < 8 {
                    if q == 0 {
                        let w1_0 = w_row0.add(16 * DFLASH2_HIDDEN_SIZE + ((k_lo as usize) << 7));
                        let w1_1 = w_row1.add(16 * DFLASH2_HIDDEN_SIZE + ((k_lo as usize) << 7));
                        ptx_asm!(
                            "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];\n\tprefetch.global.L2 [%2];\n\tprefetch.global.L2 [%3];",
                            in("l") w1_0,
                            in("l") w1_1,
                            in("l") w1_0.add(128),
                            in("l") w1_1.add(128),
                        );
                    }
                    if (q & 2) == 0 {
                        ptx_asm!(
                            "prefetch.global.L2 [%0];",
                            in("l") sc_row.add(16 * 80 + ((k_lo as usize) << 2)),
                        );
                    }
                }
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                let mut c128 = k_lo;
                while c128 < k_hi {
                    ptx_asm!("", inout("+r") c128);
                    let g0 = c128 << 2;
                    let sfb4 = if tok_live {
                        super::tc_lds_u32_s(tok_xs_off + g0)
                    } else {
                        0x7F7F_7F7F
                    };
                    (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                        d0,
                        d1,
                        d2,
                        d3,
                        cw0,
                        cw1,
                        csc,
                        src_lane_hi,
                        lane_x_off + (g0 << 8),
                        sfb4,
                        tok_live,
                        q,
                    );
                    cw0 = nw0;
                    cw1 = nw1;
                    csc = nsc;
                    let nc = c128 + 2;
                    if nc < k_hi {
                        nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((nc as usize) << 7) as *const u32);
                        nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add((nc as usize) << 7) as *const u32);
                        nsc = super::tc_ld_nc_u32(sc_row.add((nc as usize) << 2) as *const u32);
                    }
                    c128 += 1;
                }
            }

            let (mut e0, mut e1, mut e2, mut e3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            if c_bx < 8 {
                let w2_row0 = w_row0.add(16 * DFLASH2_HIDDEN_SIZE);
                let w2_row1 = w_row1.add(16 * DFLASH2_HIDDEN_SIZE);
                let sc2_row = sc_row.add(16 * 80);
                let mut cw0 = super::w_ldg_v4_u64_l2ef(w2_row0.add((k_lo as usize) << 7) as *const u32);
                let mut cw1 = super::w_ldg_v4_u64_l2ef(w2_row1.add((k_lo as usize) << 7) as *const u32);
                let mut csc = super::tc_ld_nc_u32(sc2_row.add((k_lo as usize) << 2) as *const u32);
                let k1 = k_lo + 1;
                let mut nw0 = super::w_ldg_v4_u64_l2ef(w2_row0.add((k1 as usize) << 7) as *const u32);
                let mut nw1 = super::w_ldg_v4_u64_l2ef(w2_row1.add((k1 as usize) << 7) as *const u32);
                let mut nsc = super::tc_ld_nc_u32(sc2_row.add((k1 as usize) << 2) as *const u32);
                if q == 0 && k_lo + 2 < k_hi {
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w2_row0.add(((k_lo + 2) as usize) << 7));
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w2_row1.add(((k_lo + 2) as usize) << 7));
                }
                let mut c128 = k_lo;
                while c128 < k_hi {
                    ptx_asm!("", inout("+r") c128);
                    let g0 = c128 << 2;
                    let sfb4 = if tok_live {
                        super::tc_lds_u32_s(tok_xs_off + g0)
                    } else {
                        0x7F7F_7F7F
                    };
                    (e0, e1, e2, e3) = super::tc_m16n8k32_k128_step(
                        e0,
                        e1,
                        e2,
                        e3,
                        cw0,
                        cw1,
                        csc,
                        src_lane_hi,
                        lane_x_off + (g0 << 8),
                        sfb4,
                        tok_live,
                        q,
                    );
                    cw0 = nw0;
                    cw1 = nw1;
                    csc = nsc;
                    let nc = c128 + 2;
                    if nc < k_hi {
                        nw0 = super::w_ldg_v4_u64_l2ef(w2_row0.add((nc as usize) << 7) as *const u32);
                        nw1 = super::w_ldg_v4_u64_l2ef(w2_row1.add((nc as usize) << 7) as *const u32);
                        nsc = super::tc_ld_nc_u32(sc2_row.add((nc as usize) << 2) as *const u32);
                    }
                    c128 += 1;
                }
            }

            // All warps done reading `sh_x`; reuse Bank-0 `[0..1024)` for 8-warp reduction.
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            qkv_tc_reduce_store_packed(
                sh_ptr, c_args, c_os, 0, c_rb, c_st, tok_base, cur_b, 0, c_tid, d0, d1, d2, d3,
            );
            if c_bx < 8 {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                qkv_tc_reduce_store_packed(
                    sh_ptr, c_args, c_os, 0, c_rb + 16, c_st, tok_base, cur_b, 0, c_tid, e0, e1,
                    e2, e3,
                );
            }
            tok_base += cur_b;
            if tok_base < c_b {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
        return;
    }

    // BF16 Tensor Core for all 128 K/V CTAs (`bx >= 248`, strictly single 16-row tile/CTA).
    let w_proj = super::arg_u64(c_args, c_ws as usize) as *const u16;
    if c_cn == 0 {
        // Pure block K/V (covers single-session `ctx_n == 0` AND multi-agent `b in 1..=16`).
        let mut tok_base = 0u32;
        loop {
            let cy_kv: u32;
            ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_kv);
            tok_base = tok_base.wrapping_add(cy_kv);
            if tok_base >= c_b {
                break;
            }
            let cur_b = (c_b - tok_base).min(8);
            let x_chunk = x_blk.add((tok_base as usize) * DFLASH2_HIDDEN_SIZE);
            if cur_b <= 4 {
                qkv_tc_stage_packed_2560_b4_smem(x_chunk, x_chunk, cur_b, 0, c_tid, sh_s);
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                let (d0, d1, d2, d3) = qkv_tc_tile_k40_b4(w_proj, sh_s, c_rb, warp_id, lane);
                qkv_tc_reduce_store_packed(
                    sh_red, c_args, c_os, 0, c_rb, c_st, tok_base, cur_b, 0, c_tid, d0, d1, d2, d3,
                );
            } else {
                let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut kh = 0u32;
                while kh < 2 {
                    let k_base = (kh as usize) * 1280;
                    qkv_tc_stage_packed_1280_smem(x_chunk, x_chunk, cur_b, 0, k_base, c_tid, sh_s);
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                    let w_eff = warp_id ^ kh;
                    let k64_lo = (w_eff * 20) >> 3;
                    let k64_hi = ((w_eff + 1) * 20) >> 3;
                    (d0, d1, d2, d3) = qkv_tc_tile_k64_range(
                        w_proj, sh_s, c_rb, k_base, k64_lo, k64_hi, lane, d0, d1, d2, d3,
                    );
                    kh += 1;
                    if kh < 2 {
                        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                    }
                }
                qkv_tc_reduce_store_packed(
                    sh_red, c_args, c_os, 0, c_rb, c_st, tok_base, cur_b, 0, c_tid, d0, d1, d2, d3,
                );
            }
            tok_base += cur_b;
            if tok_base < c_b {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
    } else {
        // Fused single-session block (`c_b <= 8`) + context (`1 <= c_cn <= 8`) K/V.
        let x_ctx = super::arg_u64(c_args, A87_H) as *const f32;
        if c_b + c_cn <= 4 {
            qkv_tc_stage_packed_2560_b4_smem(x_blk, x_ctx, c_b, c_cn, c_tid, sh_s);
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            let (d0, d1, d2, d3) = qkv_tc_tile_k40_b4(w_proj, sh_s, c_rb, warp_id, lane);
            qkv_tc_reduce_store_packed(
                sh_red, c_args, c_os, c_cs, c_rb, c_st, 0, c_b, c_cn, c_tid, d0, d1, d2, d3,
            );
        } else if c_b + c_cn <= 8 {
            let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut kh = 0u32;
            while kh < 2 {
                let k_base = (kh as usize) * 1280;
                qkv_tc_stage_packed_1280_smem(x_blk, x_ctx, c_b, c_cn, k_base, c_tid, sh_s);
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                let w_eff = warp_id ^ kh;
                let k64_lo = (w_eff * 20) >> 3;
                let k64_hi = ((w_eff + 1) * 20) >> 3;
                (d0, d1, d2, d3) = qkv_tc_tile_k64_range(
                    w_proj, sh_s, c_rb, k_base, k64_lo, k64_hi, lane, d0, d1, d2, d3,
                );
                kh += 1;
                if kh < 2 {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
            }
            qkv_tc_reduce_store_packed(
                sh_red, c_args, c_os, c_cs, c_rb, c_st, 0, c_b, c_cn, c_tid, d0, d1, d2, d3,
            );
        } else {
            // Mode B (`b + ctx_n > 8`): 4 x 640-col dual-B weight-once MMAs.
            let sh_ctx_s = sh_s + 10240;
            let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut c0, mut c1, mut c2, mut c3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut ch = 0u32;
            while ch < 4 {
                let k_base = (ch as usize) * 640;
                qkv_tc_stage_640_smem(x_blk, c_b, k_base, c_tid, sh_s);
                qkv_tc_stage_640_smem(x_ctx, c_cn, k_base, c_tid, sh_ctx_s);
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                let w_eff = warp_id ^ (ch & 1);
                let k64_lo = (w_eff * 10) >> 3;
                let k64_hi = ((w_eff + 1) * 10) >> 3;
                ((d0, d1, d2, d3), (c0, c1, c2, c3)) = qkv_tc_tile_dual_k64_range(
                    w_proj, sh_s, sh_ctx_s, c_rb, k_base, k64_lo, k64_hi, lane, d0, d1, d2, d3, c0,
                    c1, c2, c3,
                );
                ch += 1;
                if ch < 4 {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
            }
            qkv_tc_reduce_store_single(
                sh_red, c_args, c_os, false, c_rb, c_st, c_b, c_tid, d0, d1, d2, d3,
            );
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            qkv_tc_reduce_store_single(
                sh_red, c_args, c_cs, true, c_rb, c_st, c_cn, c_tid, c0, c1, c2, c3,
            );
        }
    }
}

/// Reload `(b, ctx_n, raw_n_gt8)` locally from read-only `args` slots so neither `raw_n` nor
/// `ctx_n` has to survive in GPRs across `qkv_proj_tc_s7c` / `dqd_head_rmsnorm_rope_parallel`.
#[inline(always)]
unsafe fn dqd_reload_ctx_flags(args: u64) -> (u32, u32, bool) {
    let b = super::arg_u64(args, A_B) as u32;
    let batch_meta_u = super::arg_u64(args, B_DRAFT_BATCH_META_PTR_LOCAL);
    let raw_n = if batch_meta_u == 0 {
        super::arg_u64(args, A87_N) as i32
    } else {
        0i32
    };
    let fuse_ctx = raw_n > 0 && raw_n <= 8 && b <= 8;
    let cn = if fuse_ctx { raw_n as u32 } else { 0u32 };
    (b, cn, raw_n > 0 && !fuse_ctx)
}

/// Stage-7D fused MXFP8 Q + BF16 K/V prep + context-KV prep with `+376` release signal on
/// `D_CTR_QKV[l]` (`d_ctr_base + 9_472 + l*128`).
#[inline(always)]
pub(crate) unsafe fn run_s7c_with_ctx_sig(
    cx: &Ctx,
    l: u32,
    wait_ctr: *const u32,
    wait_tgt: u32,
    _sig_ctr: *mut u32,
) {
    if l >= DFLASH2_NUM_LAYERS as u32 {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    {
        let mut v_args = cx.args;
        let mut v_l = l;
        ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let li = v_l as usize;
        let block_size = super::arg_u64(v_args, A_B) as i32;
        let draft_meta_u = super::arg_u64(v_args, A_META);
        let batch_meta_u = super::arg_u64(v_args, B_DRAFT_BATCH_META_PTR_LOCAL);
        let raw_n = if batch_meta_u == 0 {
            super::arg_u64(v_args, A87_N) as i32
        } else {
            0i32
        };
        let raw_win = super::arg_u64(v_args, A87_WIN) as i32;
        let h87_u = super::arg_u64(v_args, A87_H);
        let kn87_u = super::arg_u64(v_args, A87_KNORM + li);
        let ok87_u = super::arg_u64(v_args, A87_OUTK + li);
        let ov87_u = super::arg_u64(v_args, A87_OUTV + li);
        if !cx.is_barrier_walk() {
            let eps = f32::from_bits(super::arg_u64(v_args, A_EPS) as u32);
            let h_u = super::arg_u64(v_args, A_H);
            let (qw_mx, qs_mx) = super::fused_draft::draft_mxfp8_pair(v_args, 4 + li * 10);
            let kw_u = super::arg_u64(v_args, A_KW + li);
            let vw_u = super::arg_u64(v_args, A_VW + li);
            if block_size <= 0
                || (batch_meta_u != 0 && block_size > 16)
                || !(eps > 0.0)
                || h_u == 0
                || (h_u & 15) != 0
                || qw_mx == 0
                || qs_mx == 0
                || (qw_mx & 31) != 0
                || (qs_mx & 3) != 0
                || kw_u == 0
                || vw_u == 0
                || ((kw_u | vw_u) & 31) != 0
                || super::arg_u64(v_args, A_QN + li) == 0
                || super::arg_u64(v_args, A_KN + li) == 0
                || super::arg_u64(v_args, A_OQ) == 0
                || super::arg_u64(v_args, A_OK) == 0
                || super::arg_u64(v_args, A_OV) == 0
                || (draft_meta_u == 0 && batch_meta_u == 0)
            {
                super::refuse_trap();
            }
            if raw_n > 0
                && (h87_u == 0
                    || kn87_u == 0
                    || ok87_u == 0
                    || ov87_u == 0
                    || raw_win <= 0
                    || (h87_u & 15) != 0)
            {
                super::refuse_trap();
            }
        }
        if cx.is_barrier_walk() || block_size <= 0 || (draft_meta_u == 0 && batch_meta_u == 0) {
            return;
        }
    }

    let mut bx: u32;
    let mut tid: u32;
    let mut s_args = cx.args;
    let mut s_l = l;
    let mut wait_u = wait_ctr as u64;
    let mut wait_t = wait_tgt;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %4, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
        inout("+l") s_args,
        inout("+r") s_l,
        inout("+l") wait_u,
        inout("+r") wait_t,
        out("=r") bx,
        out("=r") tid,
        clobber("memory"),
    );
    if bx >= FUSED_CTAS as u32 {
        return;
    }

    {
        let (b, ctx_n, _) = dqd_reload_ctx_flags(s_args);
        qkv_proj_tc_s7c(cx, s_args, s_l, wait_u, wait_t, bx, tid, b, ctx_n);
    }

    // Opaque lifetime fence before head norm + exact f64 Cody-Waite RoPE (0 flag/wt GPRs carried).
    ptx_asm!(
        "",
        inout("+l") s_args,
        inout("+r") s_l,
        inout("+r") bx,
        inout("+r") tid,
        clobber("memory"),
    );
    let li = s_l as usize;
    let warp_id = tid >> 5;
    let lane = tid & 31;

    if bx < 312 {
        let (head_idx, is_double_q) = if bx < 8 {
            (bx >> 2, true)
        } else if bx < 248 {
            (2 + ((bx - 8) >> 3), false)
        } else {
            (DFLASH2_NUM_Q_HEADS as u32 + ((bx - 248) >> 3), false)
        };
        let is_q = head_idx < DFLASH2_NUM_Q_HEADS as u32;
        let head_local = if is_q {
            head_idx
        } else {
            head_idx - DFLASH2_NUM_Q_HEADS as u32
        };
        let out_slot = (if is_q { A_OQ } else { A_OK }) as u32;
        let out_stride = if is_q {
            DFLASH2_Q_DIM as u32
        } else {
            DFLASH2_KV_DIM as u32
        };

        let sh_flag = cx.sh_f32(0) as *mut u32;
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid == 0 {
            let mut a_args = s_args;
            ptx_asm!("", inout("+l") a_args, clobber("memory"));
            let ctr = (a_args as *mut u64).add(QKV_ARR_CTR_BASE + head_idx as usize);
            let o: u64;
            if is_double_q {
                // 4 CTAs/head x `+2` == `+8`/round: stays mod-8 aligned.
                ptx_asm!(
                    "atom.release.gpu.global.add.u64 %0, [%1], 2;",
                    out("=l") o,
                    in("l") ctr,
                    clobber("memory"),
                );
                *sh_flag = if (o & 7) == 6 { 1 } else { 0 };
            } else {
                ptx_asm!(
                    "atom.release.gpu.global.add.u64 %0, [%1], 1;",
                    out("=l") o,
                    in("l") ctr,
                    clobber("memory"),
                );
                *sh_flag = if (o & 7) == 7 { 1 } else { 0 };
            }
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if *sh_flag != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let mut e_args = s_args;
            let mut w_u = warp_id;
            let mut l_u = lane;
            ptx_asm!(
                "",
                inout("+l") e_args,
                inout("+r") w_u,
                inout("+r") l_u,
                clobber("memory"),
            );
            let out_base = super::arg_u64(e_args, out_slot as usize) as *mut f32;
            let norm_slot = if is_q { A_QN } else { A_KN } + li;
            let norm_w = super::arg_u64(e_args, norm_slot) as *const u8;
            let batch_meta = super::arg_u64(e_args, B_DRAFT_BATCH_META_PTR_LOCAL);
            let blk_pos_base = if batch_meta == 0 {
                let draft_meta = super::arg_u64(e_args, A_META) as *const i64;
                *draft_meta.add(DRAFT_META_BLKPOS)
            } else {
                0i64
            };
            let eps = f32::from_bits(super::arg_u64(e_args, A_EPS) as u32);
            let p_b = super::arg_u64(e_args, A_B) as u32;
            dqd_head_rmsnorm_rope_parallel(
                out_base.add((head_local as usize) * DFLASH2_HEAD_DIM),
                out_stride,
                norm_w,
                p_b,
                blk_pos_base,
                batch_meta,
                eps,
                w_u,
                l_u,
            );
            if !is_q {
                let mut c_args = s_args;
                let mut w_c = warp_id;
                let mut l_c = lane;
                ptx_asm!(
                    "",
                    inout("+l") c_args,
                    inout("+r") w_c,
                    inout("+r") l_c,
                    clobber("memory"),
                );
                let (_, p_cn, _) = dqd_reload_ctx_flags(c_args);
                if p_cn > 0 {
                    let ctx_out_k = super::arg_u64(c_args, A87_OUTK + li) as *mut f32;
                    let ctx_knorm = super::arg_u64(c_args, A87_KNORM + li) as *const u8;
                    let ctx_pos_base = super::arg_u64(c_args, A87_POS) as i64;
                    let ctx_win = super::arg_u64(c_args, A87_WIN) as i32;
                    let ctx_eps = f32::from_bits(super::arg_u64(c_args, A87_EPS) as u32);
                    dqd_ctx_k_norm_rope_parallel(
                        ctx_out_k,
                        ctx_knorm,
                        head_local as usize,
                        p_cn,
                        ctx_pos_base,
                        ctx_win,
                        ctx_eps,
                        w_c,
                        l_c as usize,
                    );
                }
            }
        }
    }

    // Rare fallback (`n_ctx > 8`): reload flag locally so `raw_n` is never live across QKV/RoPE.
    let raw_n_gt8 = {
        let mut f_args = s_args;
        ptx_asm!("", inout("+l") f_args, clobber("memory"));
        dqd_reload_ctx_flags(f_args).2
    };
    if raw_n_gt8 {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        let kcx = Ctx {
            bx: bx as usize,
            tid: tid as usize,
            dt: 0,
            wt: cx.wt,
            args: s_args,
            aux: 0,
        };
        super::fused_st_dq_kv_prep_bf16::run(&kcx, s_l);
    }

    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if tid == 0 {
        let mut dt_u = cx.dt;
        let mut sl_u = s_l;
        ptx_asm!(
            "",
            inout("+l") dt_u,
            inout("+r") sl_u,
            clobber("memory"),
        );
        if dt_u != 0 {
            let dp = *(dt_u as *const u64).add(super::MG_D_DENSE_PART);
            if dp != 0 {
                let sig_ptr =
                    dp + D_CTR_BASE_OFF_BYTES_LOCAL + D_CTR_QKV_OFF_LOCAL + (sl_u as u64) * 128;
                ptx_asm!(
                    "red.release.gpu.global.add.u32 [%0], 1;",
                    in("l") sig_ptr,
                    clobber("memory"),
                );
            }
        }
    }
    ptx_asm!("", clobber("memory"));
}
