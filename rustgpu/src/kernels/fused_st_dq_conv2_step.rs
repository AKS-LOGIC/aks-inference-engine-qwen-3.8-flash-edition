// Stage `dq_conv2_step` — drafter id 69, args slots [4416, 4480).
// Contract: ../fused.rs + record/fuse/CONTRACT.md.
//
// Wave-1 BF16 fast-draft (`el-2-dflash2-elite`): 320-CTA x 8-warp streaming `.cs.v4.u32` BF16 `conv2_step`:
//   1. Doubles active CTAs from `160 -> 320` (`85.1%` SM occupancy, `0` atomics) and activates
//      all `8/8` warps per CTA (`2,560` active warps vs `640` previously -> `4.0x` parallelism):
//      - `stage == 0` (prepare): CTAs `0..160` (`g = bx`) split `K = 2560` across 4 warps/row
//        (`warps 0..3` -> tap 0, `warps 4..7` -> tap 1), reduce in `64` f32 SMEM words (`<= 320`),
//        and apply the 2-tap depthwise conv across `16` channels/group after `1` CTA barrier;
//        CTAs `160..320` (`g = bx - 160`) compute taps `2, 3` (`4` warps/row) in parallel and
//        write directly to `coef_buf`.
//      - `stage == 1` (finish): `320` CTAs (`8` channels/CTA, `0` barriers, `0` SMEM).
//   2. Widens `kernel_proj` weight loads from `4 B` `ld.global.cs.u32` to `16 B`
//      `ld.global.cs.v4.u32` (`DEPTH = 2` prefetch, `512 B`/warp coalesced bursts) +
//      `16 B` `ld.global.v4.f32` `x` loads (`4x` fewer LSU instructions across all `20` calls/round,
//      `SH_F32 = 320`, `<= 48` GPRs, `0` spills).

use super::dflash2::{
    DFLASH2_CONV_GROUP_SIZE, DFLASH2_CONV_NUM_GROUPS, DFLASH2_CONV_PROJ_DIM, DFLASH2_HIDDEN_SIZE,
    DFLASH2_NUM_LAYERS,
};
use super::fused::{Ctx, FUSED_CTAS};
use cuda_device::{thread, warp};

/// Drafter stage id (`D_BASE + 5 = 69`).
pub const SID: u32 = 69;
/// Slots owned: `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` = 4416..4479.
const BASE: usize = SID as usize * super::fused::ARG_STRIDE;

/// Channel-band split factor (`SPLITS = 8`, 20 groups / 320 channels per band)
/// and intra-band sub-split (`SUB_SPLITS = 20`, giving `160` active CTAs across the
/// GPU with `SUB_GROUPS = 1` group / `16` channels per CTA).
pub const SPLITS: usize = 8;
pub const GROUPS_PER: usize = DFLASH2_CONV_NUM_GROUPS / SPLITS;
pub const SUB_SPLITS: usize = 20;
pub const SUB_GROUPS: usize = GROUPS_PER / SUB_SPLITS;
/// Original blockDim.x, and the stride of the channel loops.
pub const BLOCK: usize = 256;
pub const N_WARPS: usize = BLOCK / 32;

const _: () = assert!(DFLASH2_CONV_NUM_GROUPS % (SPLITS * SUB_SPLITS) == 0);
const _: () = assert!(DFLASH2_HIDDEN_SIZE % (SPLITS * SUB_SPLITS) == 0);
const _: () = assert!(4 * SUB_GROUPS <= N_WARPS && N_WARPS % (4 * SUB_GROUPS) == 0);
const _: () = assert!(2 * SUB_GROUPS * 8 <= 320 && SH_F32 == SH_BASE + 320);
const _: () = assert!(SPLITS * SUB_SPLITS <= FUSED_CTAS);
const _: () = assert!(DFLASH2_HIDDEN_SIZE % 512 == 0);
/// Arena window declared for this stage: 320 f32 words at `SH_BASE` (`DELTA_PREP`).
pub const SH_BASE: usize = 0;
/// Highest arena word touched.
pub const SH_F32: usize = SH_BASE + 320;
/// `coef_buf` floats per token: `DFLASH2_CONV_PROJ_DIM / 2` = 320.
pub const COEF_PER_TOKEN: usize = DFLASH2_CONV_PROJ_DIM / 2;
/// Drafter depth.
pub const N_LAYERS: u32 = DFLASH2_NUM_LAYERS as u32;

const A_X_NORM: usize = BASE + 0;
const A_COEF: usize = BASE + 2;
const A_OUT: usize = BASE + 3;
const A_BLOCK_SIZE: usize = BASE + 4;
/// Per-layer groups, 8 slots apart (band columns 0..3 at 8/16/24/32).
const A_ATTN_BASE: usize = BASE + 8;
const A_ATTN_PROJ: usize = BASE + 16;
const A_MLP_BASE: usize = BASE + 24;
const A_MLP_PROJ: usize = BASE + 32;

/// Largest legal `A_BLOCK_SIZE` row bound (drafter cfg validated to `2..=16`).
const MAX_ROWS: i32 = 16;

/// Cross-set residual accumulator slot: SID 89 (`D_VEC_ADD`) slot `+0` = `bufs.d_residual` (`5696`).
const D_RESIDUAL_SLOT: usize = super::fused::D_VEC_ADD as usize * super::fused::ARG_STRIDE;
/// Stage-7C/7D unified draft counter offsets off `dp = dt[MG_D_DENSE_PART]`:
/// `d_ctr_base = dp + 7_405_568`, `D_CTR_CONV_A[l] = +896 + l*128`, `D_CTR_CONV_M[l] = +7936 + l*128`.
const D_CTR_BASE_OFF_BYTES_LOCAL: u64 = 7_405_568;
const D_CTR_CONV_A_OFF: u64 = 896;
const D_CTR_CONV_M_OFF: u64 = 7936;
const RMS_BASE: usize = super::fused_draft::DQ_RMSNORM as usize * super::fused::ARG_STRIDE;
const RMS_W_ATTN: usize = RMS_BASE + 16;
const RMS_W_MLP: usize = RMS_BASE + 21;
const RMS_EPS: usize = RMS_BASE + 49;
/// Wave 3C multi-session batched drafting metadata slot (`B_META_BASE + 16 = 5968`, `128 B` x `16`).
const B_DRAFT_BATCH_META_PTR_LOCAL: usize = 5968;
const DRAFT_BATCH_META_STRIDE: usize = 128;
const DBM_OFF_GROUP_START: usize = 0x68;
const DBM_OFF_GROUP_LEN: usize = 0x6A;
const DBM_OFF_LOCAL_TOK: usize = 0x6C;
const _: () = assert!(
    D_RESIDUAL_SLOT == 5696
        && RMS_BASE == 4288
        && RMS_W_ATTN == 4304
        && RMS_W_MLP == 4309
        && RMS_EPS == 4337
        && A_COEF == 4418
        && A_ATTN_BASE == 4424
        && A_MLP_BASE == 4440
        && D_CTR_BASE_OFF_BYTES_LOCAL == super::fused_draft::D_CTR_BASE_OFF_BYTES
        && D_CTR_BASE_OFF_BYTES_LOCAL == 7_405_568
        && D_CTR_CONV_A_OFF == 896
        && D_CTR_CONV_M_OFF == 7936
        && B_DRAFT_BATCH_META_PTR_LOCAL == 5968
        && DRAFT_BATCH_META_STRIDE == 128
        && DBM_OFF_GROUP_START == 104
        && DBM_OFF_GROUP_LEN == 106
        && DBM_OFF_LOCAL_TOK == 108
);

/// Coherent 16 B L1-pinned activation load (`NO .nc`, safe on mutable `d_h_norm`).
#[inline(always)]
unsafe fn ld_l1_el_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
        "ld.global.L1::evict_last.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn s7c_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") p as u64,
    );
    v
}

#[inline(always)]
unsafe fn conv_ld_nc_u64(p: *const u8) -> u64 {
    let v: u64;
    cuda_device::ptx_asm!("ld.global.nc.u64 %0, [%1];", out("=l") v, in("l") p as u64);
    v
}

#[inline(always)]
unsafe fn s7c_red_release_gpu_add_u32(p: *mut u32) {
    cuda_device::ptx_asm!(
        "red.release.gpu.global.add.u32 [%0], 1;",
        in("l") p as u64,
        clobber("memory"),
    );
}

/// BF16 `u64` quad accumulator (`cur_b <= 4`, zero `s4..s7` GPRs, optional on-the-fly norm scale).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dq_acc_bf16_u64_pair_batch4(
    q: u64,
    nw_q: u64,
    x_base: *const f32,
    col: u32,
    cur_b: u32,
    s0: &mut f32,
    s1: &mut f32,
    s2: &mut f32,
    s3: &mut f32,
) -> *const f32 {
    let b0 = q as u32;
    let b1 = (q >> 32) as u32;
    let n0 = nw_q as u32;
    let n1 = (nw_q >> 32) as u32;
    let w0 = f32::from_bits((b0 & 0xFFFF) << 16) * f32::from_bits((n0 & 0xFFFF) << 16);
    let w1 = f32::from_bits(b0 & 0xFFFF_0000) * f32::from_bits(n0 & 0xFFFF_0000);
    let w2 = f32::from_bits((b1 & 0xFFFF) << 16) * f32::from_bits((n1 & 0xFFFF) << 16);
    let w3 = f32::from_bits(b1 & 0xFFFF_0000) * f32::from_bits(n1 & 0xFFFF_0000);
    let col_u = col as usize;
    macro_rules! tok_acc4 {
        ($xb:expr, $t:expr, $acc:ident) => {
            if cur_b > $t {
                let (x0, x1, x2, x3) =
                    ld_l1_el_v4_f32($xb.add(($t as usize) * DFLASH2_HIDDEN_SIZE + col_u));
                *$acc += w0 * x0 + w1 * x1;
                *$acc += w2 * x2 + w3 * x3;
            }
        };
    }
    let mut xt = super::sched_fence_ptr(x_base as u64) as *const f32;
    tok_acc4!(xt, 0u32, s0);
    tok_acc4!(xt, 1u32, s1);
    if cur_b > 2 {
        xt = super::sched_fence_ptr(xt as u64) as *const f32;
        tok_acc4!(xt, 2u32, s2);
        tok_acc4!(xt, 3u32, s3);
    }
    xt
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dq_acc_bf16_u64_pair_batch8(
    q: u64,
    nw_q: u64,
    x_base: *const f32,
    col: u32,
    cur_b: u32,
    s0: &mut f32,
    s1: &mut f32,
    s2: &mut f32,
    s3: &mut f32,
    s4: &mut f32,
    s5: &mut f32,
    s6: &mut f32,
    s7: &mut f32,
) -> *const f32 {
    let b0 = q as u32;
    let b1 = (q >> 32) as u32;
    let n0 = nw_q as u32;
    let n1 = (nw_q >> 32) as u32;
    let w0 = f32::from_bits((b0 & 0xFFFF) << 16) * f32::from_bits((n0 & 0xFFFF) << 16);
    let w1 = f32::from_bits(b0 & 0xFFFF_0000) * f32::from_bits(n0 & 0xFFFF_0000);
    let w2 = f32::from_bits((b1 & 0xFFFF) << 16) * f32::from_bits((n1 & 0xFFFF) << 16);
    let w3 = f32::from_bits(b1 & 0xFFFF_0000) * f32::from_bits(n1 & 0xFFFF_0000);
    let col_u = col as usize;
    macro_rules! tok_acc {
        ($xb:expr, $t:expr, $acc:ident) => {
            if cur_b > $t {
                let (x0, x1, x2, x3) =
                    ld_l1_el_v4_f32($xb.add(($t as usize) * DFLASH2_HIDDEN_SIZE + col_u));
                *$acc += w0 * x0 + w1 * x1;
                *$acc += w2 * x2 + w3 * x3;
            }
        };
    }
    let mut xt = super::sched_fence_ptr(x_base as u64) as *const f32;
    tok_acc!(xt, 0u32, s0);
    tok_acc!(xt, 1u32, s1);
    if cur_b > 2 {
        xt = super::sched_fence_ptr(xt as u64) as *const f32;
        tok_acc!(xt, 2u32, s2);
        tok_acc!(xt, 3u32, s3);
        if cur_b > 4 {
            xt = super::sched_fence_ptr(xt as u64) as *const f32;
            tok_acc!(xt, 4u32, s4);
            tok_acc!(xt, 5u32, s5);
            if cur_b > 6 {
                xt = super::sched_fence_ptr(xt as u64) as *const f32;
                tok_acc!(xt, 6u32, s6);
                tok_acc!(xt, 7u32, s7);
            }
        }
    }
    xt
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dq_acc_bf16_half_batch8(
    b0: u32,
    b1: u32,
    x_base: *const f32,
    col: u32,
    cur_b: u32,
    s0: &mut f32,
    s1: &mut f32,
    s2: &mut f32,
    s3: &mut f32,
    s4: &mut f32,
    s5: &mut f32,
    s6: &mut f32,
    s7: &mut f32,
) -> *const f32 {
    let w0 = f32::from_bits((b0 & 0xFFFF) << 16);
    let w1 = f32::from_bits(b0 & 0xFFFF_0000);
    let w2 = f32::from_bits((b1 & 0xFFFF) << 16);
    let w3 = f32::from_bits(b1 & 0xFFFF_0000);
    let col_u = col as usize;
    macro_rules! tok_acc {
        ($xb:expr, $t:expr, $acc:ident) => {
            if cur_b > $t {
                let (x0, x1, x2, x3) =
                    super::ld_v4_f32($xb.add(($t as usize) * DFLASH2_HIDDEN_SIZE + col_u));
                *$acc += w0 * x0 + w1 * x1;
                *$acc += w2 * x2 + w3 * x3;
            }
        };
    }
    let mut xt = super::sched_fence_ptr(x_base as u64) as *const f32;
    tok_acc!(xt, 0u32, s0);
    tok_acc!(xt, 1u32, s1);
    if cur_b > 2 {
        xt = super::sched_fence_ptr(xt as u64) as *const f32;
        tok_acc!(xt, 2u32, s2);
        tok_acc!(xt, 3u32, s3);
        if cur_b > 4 {
            xt = super::sched_fence_ptr(xt as u64) as *const f32;
            tok_acc!(xt, 4u32, s4);
            tok_acc!(xt, 5u32, s5);
            if cur_b > 6 {
                xt = super::sched_fence_ptr(xt as u64) as *const f32;
                tok_acc!(xt, 6u32, s6);
                tok_acc!(xt, 7u32, s7);
            }
        }
    }
    xt
}

/// 4-warp split-K BF16 partial dot over `DFLASH2_HIDDEN_SIZE = 2560`:
/// - `32 B` `LDG.256` (`v8`, `DEPTH = 1`, `5` coalesced `1,024 B` warp chunks striped across `sub_w in 0..4`)
///   when `(w_row & 31) == 0 && (DFLASH2_HIDDEN_SIZE & 511) == 0`;
/// - `16 B` `.cs.v4.u32` (`DEPTH = 1`, `10` chunks) when 16 B aligned (caller validates 16 B alignment).
#[inline(always)]
unsafe fn dq_warp_dot_bf16_split4_batch8(
    x_base: *const f32,
    w_row: *const u8,
    cur_b: u32,
    sub_w: u32,
    lane: u32,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let aligned_v8 = (((w_row as u64) & 31) == 0) && ((DFLASH2_HIDDEN_SIZE & 511) == 0);

    if aligned_v8 {
        const N_CHUNKS_V8: u32 = (DFLASH2_HIDDEN_SIZE / 512) as u32;
        let mut x_u = x_base as u64;
        let mut w_u = w_row as u64;
        let mut chunk = sub_w;
        cuda_device::ptx_asm!("", inout("+l") x_u, inout("+l") w_u, inout("+r") chunk);
        let x_b = x_u as *const f32;
        let w_r = w_u as *const u8;
        while chunk < N_CHUNKS_V8 {
            cuda_device::ptx_asm!("", inout("+r") chunk);
            let col = chunk * 512 + lane * 16;
            let (b0, b1, b2, b3, b4, b5, b6, b7) =
                super::w_ldg_v8(w_r.add((col as usize) * 2) as *const u32);
            let xb = dq_acc_bf16_half_batch8(
                b0, b1, x_b, col, cur_b, &mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5,
                &mut s6, &mut s7,
            );
            let xb = dq_acc_bf16_half_batch8(
                b2, b3, xb, col + 4, cur_b, &mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5,
                &mut s6, &mut s7,
            );
            let xb = dq_acc_bf16_half_batch8(
                b4, b5, xb, col + 8, cur_b, &mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5,
                &mut s6, &mut s7,
            );
            let _ = dq_acc_bf16_half_batch8(
                b6, b7, xb, col + 12, cur_b, &mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5,
                &mut s6, &mut s7,
            );
            chunk += 4;
        }
    } else {
        let mut x_u = x_base as u64;
        let mut w_u = w_row as u64;
        let mut chunk = sub_w;
        cuda_device::ptx_asm!("", inout("+l") x_u, inout("+l") w_u, inout("+r") chunk);
        let x_b = x_u as *const f32;
        let w_r = w_u as *const u8;
        while chunk < 10 {
            cuda_device::ptx_asm!("", inout("+r") chunk);
            let col = chunk * 256 + lane * 8;
            let (b0, b1, b2, b3) = super::w_ldg_v4(w_r.add((col as usize) * 2) as *const u32);
            let xb = dq_acc_bf16_half_batch8(
                b0, b1, x_b, col, cur_b, &mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5,
                &mut s6, &mut s7,
            );
            let _ = dq_acc_bf16_half_batch8(
                b2, b3, xb, col + 4, cur_b, &mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5,
                &mut s6, &mut s7,
            );
            chunk += 4;
        }
    }

    let mut off = 16u32;
    while off > 0 {
        s0 += warp::shuffle_xor_f32(s0, off);
        if cur_b > 1 { s1 += warp::shuffle_xor_f32(s1, off); }
        if cur_b > 2 { s2 += warp::shuffle_xor_f32(s2, off); }
        if cur_b > 3 { s3 += warp::shuffle_xor_f32(s3, off); }
        if cur_b > 4 {
            s4 += warp::shuffle_xor_f32(s4, off);
            if cur_b > 5 { s5 += warp::shuffle_xor_f32(s5, off); }
            if cur_b > 6 { s6 += warp::shuffle_xor_f32(s6, off); }
            if cur_b > 7 { s7 += warp::shuffle_xor_f32(s7, off); }
        }
        off /= 2;
    }
    (s0, s1, s2, s3, s4, s5, s6, s7)
}

/// Shared Stage-7D in-register depthwise `conv2_finish` + `vec_add` + Warp-0 3-step `sum_sq`
/// epilogue called across all `32` lanes of Warp 0 in `dq_out_proj` and `dq_mlp_swiglu`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn epilogue_conv2_finish_vec_add_sumsq_batch8(
    args: u64,
    l: u32,
    is_mlp: bool,
    active: bool,
    lane: u32,
    sumsq_ptr: *mut f32,
    c: usize,
    tok_base: usize,
    cur_b: usize,
    s_prev: f32,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
) {
    let mut e_args = args;
    let mut e_l = l;
    cuda_device::ptx_asm!("", inout("+l") e_args, inout("+r") e_l, clobber("memory"));
    let base_slot = if is_mlp { A_MLP_BASE } else { A_ATTN_BASE };
    let base_kernel = super::arg_u64(e_args, base_slot + e_l as usize) as *const u8;
    let coef_buf = super::arg_u64(e_args, A_COEF) as *const f32;
    let d_res = super::arg_u64(e_args, D_RESIDUAL_SLOT) as *mut f32;

    let (b0, b1) = if active {
        (
            super::bf16_at(base_kernel, 2 * DFLASH2_HIDDEN_SIZE + c),
            super::bf16_at(base_kernel, 3 * DFLASH2_HIDDEN_SIZE + c),
        )
    } else {
        (0.0f32, 0.0f32)
    };
    let g = c / DFLASH2_CONV_GROUP_SIZE;

    let start_mask: u32 = {
        let bm = super::arg_u64(e_args, B_DRAFT_BATCH_META_PTR_LOCAL);
        if bm != 0 {
            let mut m = 0u32;
            let mut k = 0usize;
            while k < cur_b {
                let j = tok_base + k;
                let row_m = (bm as *const u8).add(j * DRAFT_BATCH_META_STRIDE);
                let gs = *(row_m.add(DBM_OFF_GROUP_START) as *const u16) as usize;
                let gl = *(row_m.add(DBM_OFF_GROUP_LEN) as *const u16) as usize;
                let lt = *(row_m.add(DBM_OFF_LOCAL_TOK) as *const u16) as usize;
                if j == 0 || lt == 0 || j <= gs || gl == 0 {
                    m |= 1u32 << k;
                }
                k += 1;
            }
            m
        } else if tok_base == 0 {
            1u32
        } else {
            0u32
        }
    };

    macro_rules! finish_add_tok {
        ($t:expr, $x_cur:expr, $x_prev:expr) => {
            if cur_b > $t {
                let mut sq_sum = if active {
                    let j = tok_base + $t;
                    let d0 = *coef_buf.add(j * COEF_PER_TOKEN + g);
                    let d1 = *coef_buf.add(j * COEF_PER_TOKEN + DFLASH2_CONV_NUM_GROUPS + g);
                    let coeff0 = b0 + d0;
                    let coeff1 = b1 + d1;
                    let val = if (start_mask & (1u32 << $t)) != 0 {
                        coeff0 * $x_cur
                    } else {
                        coeff0 * $x_cur + coeff1 * $x_prev
                    };
                    let dst = d_res.add(j * DFLASH2_HIDDEN_SIZE + c);
                    let new_res = *dst + val;
                    *dst = new_res;
                    new_res * new_res
                } else {
                    0.0f32
                };
                sq_sum += warp::shuffle_xor_f32(sq_sum, 4);
                sq_sum += warp::shuffle_xor_f32(sq_sum, 2);
                sq_sum += warp::shuffle_xor_f32(sq_sum, 1);
                if lane == 0 && !sumsq_ptr.is_null() {
                    cuda_device::ptx_asm!(
                        "red.relaxed.gpu.global.add.f32 [%0], %1;",
                        in("l") sumsq_ptr.add(tok_base + $t),
                        in("f") sq_sum,
                        clobber("memory"),
                    );
                }
            }
        };
    }
    finish_add_tok!(0, s0, s_prev);
    finish_add_tok!(1, s1, s0);
    finish_add_tok!(2, s2, s1);
    finish_add_tok!(3, s3, s2);
    if cur_b > 4 {
        finish_add_tok!(4, s4, s3);
        finish_add_tok!(5, s5, s4);
        finish_add_tok!(6, s6, s5);
        finish_add_tok!(7, s7, s6);
    }
}

/// Stage-7C fused `conv2_prep` (`is_mlp = false` attn / `true` MLP), plus Fusion-A on-the-fly
/// DFlash2 RMSNorm when `fused_norm = true` (single unified instantiation for 0 B spills).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn run_s7c_prep_ex(
    cx: &Ctx,
    l: u32,
    is_mlp: bool,
    wait_ctr: *const u32,
    wait_tgt: u32,
    _sig_ctr: *mut u32,
    sig_all_320: bool,
    fused_norm: bool,
    zero_next_sumsq: bool,
) {
    const BF16_ONE_X4: u64 = 0x3F80_3F80_3F80_3F80u64;
    let base_slot = if is_mlp { A_MLP_BASE } else { A_ATTN_BASE };
    let proj_slot = if is_mlp { A_MLP_PROJ } else { A_ATTN_PROJ };
    let rms_w_slot = if is_mlp { RMS_W_MLP } else { RMS_W_ATTN };

    let b = {
        let mut v_args = cx.args;
        let mut v_l = l;
        cuda_device::ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let block_size = super::arg_u64(v_args, A_BLOCK_SIZE) as i32;
        let l_idx = v_l as usize;
        let layer = if l_idx < (N_LAYERS as usize) { l_idx } else { 0 };
        if !cx.is_barrier_walk() && cx.bx == 0 && cx.tid == 0 {
            let proj_u = super::arg_u64(v_args, proj_slot + layer);
            let x_u = super::arg_u64(
                v_args,
                if fused_norm { D_RESIDUAL_SLOT } else { A_X_NORM },
            );
            let norm_bad = if fused_norm {
                let nw_u = super::arg_u64(v_args, rms_w_slot + layer);
                let eps = f32::from_bits(super::arg_u64(v_args, RMS_EPS) as u32);
                let dp = if cx.dt != 0 {
                    *(cx.dt as *const u64).add(super::MG_D_DENSE_PART)
                } else {
                    0u64
                };
                dp == 0 || nw_u == 0 || (nw_u & 7) != 0 || !(eps > 0.0) || (proj_u & 31) != 0
            } else {
                false
            };
            let operand_unpublished = l_idx >= (N_LAYERS as usize)
                || super::arg_u64(v_args, base_slot + layer) == 0
                || proj_u == 0
                || x_u == 0
                || super::arg_u64(v_args, A_COEF) == 0
                || super::arg_u64(v_args, A_OUT) == 0
                || ((proj_u | x_u) & 15) != 0
                || norm_bad;
            let bound_not_a_count = block_size <= 0 || block_size > MAX_ROWS;
            if operand_unpublished || bound_not_a_count {
                super::refuse_trap();
            }
        }
        if block_size > 0 { block_size as u32 } else { 0u32 }
    };
    if b == 0 {
        return;
    }

    let bx_u: u32;
    let tid_u: u32;
    let mut s_args = cx.args;
    let mut s_layer = if (l as usize) < (N_LAYERS as usize) { l } else { 0u32 };
    let mut wait_u = wait_ctr as u64;
    let mut wait_t = wait_tgt;
    let mut fn_u = if fused_norm { 1u32 } else { 0u32 };
    let mut zn_u = if zero_next_sumsq { 1u32 } else { 0u32 };
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %6, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %7, %%ty, 32, %%tx; }",
        inout("+l") s_args,
        inout("+r") s_layer,
        inout("+l") wait_u,
        inout("+r") wait_t,
        inout("+r") fn_u,
        inout("+r") zn_u,
        out("=r") bx_u,
        out("=r") tid_u,
        clobber("memory"),
    );

    if bx_u >= 320 {
        return;
    }

    let (aligned_v8, mut w0, mut w_tail) = {
        let warp_id = tid_u >> 5;
        let lane = tid_u & 31;
        let sub_w = warp_id & 3;
        let g_d = if bx_u >= (DFLASH2_CONV_NUM_GROUPS as u32) {
            bx_u - (DFLASH2_CONV_NUM_GROUPS as u32)
        } else {
            bx_u
        };
        let tap_d =
            (if bx_u >= (DFLASH2_CONV_NUM_GROUPS as u32) { 2u32 } else { 0u32 }) + (warp_id >> 2);
        let row_d = (tap_d * (DFLASH2_CONV_NUM_GROUPS as u32) + g_d) as usize;
        let col0 = sub_w * 512 + lane * 16;
        let col_tail = 2048u32 + sub_w * 128 + lane * 4;
        let kernel_proj = super::arg_u64(s_args, proj_slot + s_layer as usize) as *const u8;
        let w_row = kernel_proj.add(row_d * DFLASH2_HIDDEN_SIZE * 2);
        let ok = (((w_row as u64) & 31) == 0) && ((DFLASH2_HIDDEN_SIZE & 511) == 0);
        if ok {
            let a = super::w_ldg_v4_u64_l2ef(w_row.add((col0 as usize) * 2) as *const u32);
            let wt: u64;
            cuda_device::ptx_asm!(
                "ld.global.cs.b64 %0, [%1];",
                out("=l") wt,
                in("l") w_row.add((col_tail as usize) * 2) as u64,
            );
            if tid_u == 1 && bx_u < (DFLASH2_CONV_NUM_GROUPS as u32) {
                let bk = super::arg_u64(s_args, base_slot + s_layer as usize) as *const u8;
                let c0_b = (bx_u as usize) * DFLASH2_CONV_GROUP_SIZE * 2;
                cuda_device::ptx_asm!(
                    "prefetch.global.L2 [%0];\n\tprefetch.global.L2 [%1];",
                    in("l") bk.add(c0_b),
                    in("l") bk.add(DFLASH2_HIDDEN_SIZE * 2 + c0_b),
                );
            }
            (true, a, wt)
        } else {
            (false, (0u64, 0u64, 0u64, 0u64), 0u64)
        }
    };

    if wait_u != 0 {
        if tid_u == 0 {
            while (s7c_ld_relaxed_gpu_u32(wait_u as *const u32).wrapping_sub(wait_t) as i32) < 0 {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    if zn_u != 0 && bx_u == 0 && tid_u < 16 {
        let dp = if cx.dt != 0 {
            *(cx.dt as *const u64).add(super::MG_D_DENSE_PART)
        } else {
            0u64
        };
        if dp != 0 {
            let next_off = if is_mlp {
                super::fused_draft::D_SUMSQ_A_OFF
            } else {
                super::fused_draft::D_SUMSQ_M_OFF
            };
            let z_p = (dp + D_CTR_BASE_OFF_BYTES_LOCAL + next_off) as *mut f32;
            cuda_device::ptx_asm!(
                "st.relaxed.gpu.global.f32 [%0], %1;",
                in("l") z_p.add(tid_u as usize),
                in("f") 0.0f32,
                clobber("memory"),
            );
        }
    }
    if tid_u < b {
        let inv_rms = if fn_u != 0 {
            let dp = *(cx.dt as *const u64).add(super::MG_D_DENSE_PART);
            let in_off = if is_mlp {
                super::fused_draft::D_SUMSQ_M_OFF
            } else {
                super::fused_draft::D_SUMSQ_A_OFF
            };
            let sumsq_in = (dp + D_CTR_BASE_OFF_BYTES_LOCAL + in_off) as *const f32;
            let ss = *sumsq_in.add(tid_u as usize);
            let eps = f32::from_bits(super::arg_u64(s_args, RMS_EPS) as u32);
            1.0f32 / (ss * (1.0f32 / (DFLASH2_HIDDEN_SIZE as f32)) + eps).sqrt()
        } else {
            1.0f32
        };
        *cx.sh_f32(SH_BASE + 64 + tid_u as usize) = inv_rms;
    }
    if tid_u == 0 {
        *(cx.sh_f32(SH_BASE + 80) as *mut u32) = fn_u;
    }
    thread::sync_threads();

    let mut j_base = 0u32;
    while j_base < b {
        if j_base > 0 {
            thread::sync_threads();
        }
        let rem = b - j_base;
        let cur_b = if rem > 8 { 8 } else { rem };

        let (s0, s1, s2, s3, s4, s5, s6, s7) = if aligned_v8 {
            let mut d_args = s_args;
            let mut d_layer = s_layer;
            let mut d_bx = bx_u;
            let mut d_tid = tid_u;
            cuda_device::ptx_asm!(
                "",
                inout("+l") d_args,
                inout("+r") d_layer,
                inout("+r") d_bx,
                inout("+r") d_tid,
                clobber("memory"),
            );
            let fused_active = *(cx.sh_f32(SH_BASE + 80) as *const u32) != 0;
            let sub_w = (d_tid >> 5) & 3;
            let lane = d_tid & 31;
            let x = super::arg_u64(
                d_args,
                if fused_active { D_RESIDUAL_SLOT } else { A_X_NORM },
            ) as *const f32;
            let norm_w = if fused_active {
                super::arg_u64(d_args, rms_w_slot + d_layer as usize) as *const u8
            } else {
                core::ptr::null()
            };
            let x_b = x.add((j_base as usize) * DFLASH2_HIDDEN_SIZE);
            let col0 = sub_w * 512 + lane * 16;
            let col_tail = 2048u32 + sub_w * 128 + lane * 4;
            if j_base > 0 {
                let g_d = if d_bx >= (DFLASH2_CONV_NUM_GROUPS as u32) {
                    d_bx - (DFLASH2_CONV_NUM_GROUPS as u32)
                } else {
                    d_bx
                };
                let tap_d = (if d_bx >= (DFLASH2_CONV_NUM_GROUPS as u32) {
                    2u32
                } else {
                    0u32
                }) + (d_tid >> 7);
                let row_d = (tap_d * (DFLASH2_CONV_NUM_GROUPS as u32) + g_d) as usize;
                let kp = super::arg_u64(d_args, proj_slot + d_layer as usize) as *const u8;
                let wr = kp.add(row_d * DFLASH2_HIDDEN_SIZE * 2);
                w0 = super::w_ldg_v4_u64_l2ef(wr.add((col0 as usize) * 2) as *const u32);
                cuda_device::ptx_asm!(
                    "ld.global.cs.b64 %0, [%1];",
                    out("=l") w_tail,
                    in("l") wr.add((col_tail as usize) * 2) as u64,
                );
            }
            if cur_b <= 4 {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut xb = x_b;
                let mut q_idx = 0u32;
                while q_idx < 4 {
                    cuda_device::ptx_asm!("", inout("+r") q_idx);
                    let q = if q_idx == 0 {
                        w0.0
                    } else if q_idx == 1 {
                        w0.1
                    } else if q_idx == 2 {
                        w0.2
                    } else {
                        w0.3
                    };
                    let col = col0 + (q_idx << 2);
                    let nw_q = if fused_active {
                        conv_ld_nc_u64(norm_w.add((col as usize) * 2))
                    } else {
                        BF16_ONE_X4
                    };
                    xb = dq_acc_bf16_u64_pair_batch4(
                        q,
                        nw_q,
                        xb,
                        col,
                        cur_b,
                        &mut s0,
                        &mut s1,
                        &mut s2,
                        &mut s3,
                    );
                    q_idx += 1;
                }
                let nw_t = if fused_active {
                    conv_ld_nc_u64(norm_w.add((col_tail as usize) * 2))
                } else {
                    BF16_ONE_X4
                };
                let _ = dq_acc_bf16_u64_pair_batch4(
                    w_tail,
                    nw_t,
                    xb,
                    col_tail,
                    cur_b,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                    &mut s3,
                );
                let mut off = 16u32;
                while off > 0 {
                    s0 += warp::shuffle_xor_f32(s0, off);
                    if cur_b > 1 { s1 += warp::shuffle_xor_f32(s1, off); }
                    if cur_b > 2 { s2 += warp::shuffle_xor_f32(s2, off); }
                    if cur_b > 3 { s3 += warp::shuffle_xor_f32(s3, off); }
                    off /= 2;
                }
                (s0, s1, s2, s3, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
            } else {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut xb = x_b;
                let mut q_idx = 0u32;
                while q_idx < 4 {
                    cuda_device::ptx_asm!("", inout("+r") q_idx);
                    let q = if q_idx == 0 {
                        w0.0
                    } else if q_idx == 1 {
                        w0.1
                    } else if q_idx == 2 {
                        w0.2
                    } else {
                        w0.3
                    };
                    let col = col0 + (q_idx << 2);
                    let nw_q = if fused_active {
                        conv_ld_nc_u64(norm_w.add((col as usize) * 2))
                    } else {
                        BF16_ONE_X4
                    };
                    xb = dq_acc_bf16_u64_pair_batch8(
                        q,
                        nw_q,
                        xb,
                        col,
                        cur_b,
                        &mut s0,
                        &mut s1,
                        &mut s2,
                        &mut s3,
                        &mut s4,
                        &mut s5,
                        &mut s6,
                        &mut s7,
                    );
                    q_idx += 1;
                }
                let nw_t = if fused_active {
                    conv_ld_nc_u64(norm_w.add((col_tail as usize) * 2))
                } else {
                    BF16_ONE_X4
                };
                let _ = dq_acc_bf16_u64_pair_batch8(
                    w_tail,
                    nw_t,
                    xb,
                    col_tail,
                    cur_b,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                    &mut s3,
                    &mut s4,
                    &mut s5,
                    &mut s6,
                    &mut s7,
                );
                let mut off = 16u32;
                while off > 0 {
                    s0 += warp::shuffle_xor_f32(s0, off);
                    s1 += warp::shuffle_xor_f32(s1, off);
                    s2 += warp::shuffle_xor_f32(s2, off);
                    s3 += warp::shuffle_xor_f32(s3, off);
                    s4 += warp::shuffle_xor_f32(s4, off);
                    if cur_b > 5 { s5 += warp::shuffle_xor_f32(s5, off); }
                    if cur_b > 6 { s6 += warp::shuffle_xor_f32(s6, off); }
                    if cur_b > 7 { s7 += warp::shuffle_xor_f32(s7, off); }
                    off /= 2;
                }
                (s0, s1, s2, s3, s4, s5, s6, s7)
            }
        } else {
            let mut d_args = s_args;
            let mut d_layer = s_layer;
            let mut d_bx = bx_u;
            let mut d_tid = tid_u;
            cuda_device::ptx_asm!(
                "",
                inout("+l") d_args,
                inout("+r") d_layer,
                inout("+r") d_bx,
                inout("+r") d_tid,
                clobber("memory"),
            );
            let sub_w = (d_tid >> 5) & 3;
            let lane = d_tid & 31;
            let g_d = if d_bx >= (DFLASH2_CONV_NUM_GROUPS as u32) {
                d_bx - (DFLASH2_CONV_NUM_GROUPS as u32)
            } else {
                d_bx
            };
            let tap_d = (if d_bx >= (DFLASH2_CONV_NUM_GROUPS as u32) {
                2u32
            } else {
                0u32
            }) + (d_tid >> 7);
            let row_d = (tap_d * (DFLASH2_CONV_NUM_GROUPS as u32) + g_d) as usize;
            let kp = super::arg_u64(d_args, proj_slot + d_layer as usize) as *const u8;
            let x = super::arg_u64(d_args, A_X_NORM) as *const f32;
            let wr = kp.add(row_d * DFLASH2_HIDDEN_SIZE * 2);
            let x_b = x.add((j_base as usize) * DFLASH2_HIDDEN_SIZE);
            dq_warp_dot_bf16_split4_batch8(x_b, wr, cur_b, sub_w, lane)
        };

        let delta = cx.sh_f32(SH_BASE);
        if (tid_u & 31) == 0 {
            let tap_l = (tid_u >> 7) as usize;
            let sub_l = ((tid_u >> 5) & 3) as usize;
            let sh_off = tap_l * 32 + sub_l * 8;
            let ir_b = 64 + j_base as usize;
            *delta.add(sh_off + 0) = s0 * *delta.add(ir_b + 0);
            if cur_b > 1 { *delta.add(sh_off + 1) = s1 * *delta.add(ir_b + 1); }
            if cur_b > 2 { *delta.add(sh_off + 2) = s2 * *delta.add(ir_b + 2); }
            if cur_b > 3 { *delta.add(sh_off + 3) = s3 * *delta.add(ir_b + 3); }
            if cur_b > 4 {
                *delta.add(sh_off + 4) = s4 * *delta.add(ir_b + 4);
                if cur_b > 5 { *delta.add(sh_off + 5) = s5 * *delta.add(ir_b + 5); }
                if cur_b > 6 { *delta.add(sh_off + 6) = s6 * *delta.add(ir_b + 6); }
                if cur_b > 7 { *delta.add(sh_off + 7) = s7 * *delta.add(ir_b + 7); }
            }
        }
        thread::sync_threads();

        let mut e_args = s_args;
        let mut e_layer = s_layer;
        let mut e_bx = bx_u;
        let mut e_tid = tid_u;
        cuda_device::ptx_asm!(
            "",
            inout("+l") e_args,
            inout("+r") e_layer,
            inout("+r") e_bx,
            inout("+r") e_tid,
            clobber("memory"),
        );
        let e_bx_u = e_bx as usize;
        let e_tid_u = e_tid as usize;
        let e_is_coef = e_bx_u >= DFLASH2_CONV_NUM_GROUPS;
        let e_g = if e_is_coef {
            e_bx_u - DFLASH2_CONV_NUM_GROUPS
        } else {
            e_bx_u
        };

        if !e_is_coef {
            let total_elems = (cur_b as usize) * DFLASH2_CONV_GROUP_SIZE;
            if e_tid_u < total_elems {
                let e_fused = *(delta.add(80) as *const u32) != 0;
                let base_kernel = super::arg_u64(e_args, base_slot + e_layer as usize) as *const u8;
                let x = super::arg_u64(
                    e_args,
                    if e_fused { D_RESIDUAL_SLOT } else { A_X_NORM },
                ) as *const f32;
                let out = super::arg_u64(e_args, A_OUT) as *mut f32;
                let batch_meta = super::arg_u64(e_args, B_DRAFT_BATCH_META_PTR_LOCAL);
                let c0 = e_g * DFLASH2_CONV_GROUP_SIZE;
                let t = e_tid_u / DFLASH2_CONV_GROUP_SIZE;
                let c_local = e_tid_u % DFLASH2_CONV_GROUP_SIZE;
                let j = (j_base as usize) + t;
                let c = c0 + c_local;
                let d0 = *delta.add(t)
                    + *delta.add(8 + t)
                    + *delta.add(16 + t)
                    + *delta.add(24 + t);
                let d1 = *delta.add(32 + t)
                    + *delta.add(40 + t)
                    + *delta.add(48 + t)
                    + *delta.add(56 + t);
                let b0 = super::bf16_at(base_kernel, c);
                let b1 = super::bf16_at(base_kernel, 1 * DFLASH2_HIDDEN_SIZE + c);
                let coeff0 = b0 + d0;
                let coeff1 = b1 + d1;

                let nw_c = if e_fused {
                    let norm_w = super::arg_u64(e_args, rms_w_slot + e_layer as usize) as *const u8;
                    super::bf16_at(norm_w, c)
                } else {
                    1.0f32
                };
                let x_cur = (*x.add(j * DFLASH2_HIDDEN_SIZE + c) * *delta.add(64 + j)) * nw_c;
                let val = if batch_meta != 0 {
                    let row_m = (batch_meta as *const u8).add(j * DRAFT_BATCH_META_STRIDE);
                    let gs = *(row_m.add(DBM_OFF_GROUP_START) as *const u16) as usize;
                    let gl = *(row_m.add(DBM_OFF_GROUP_LEN) as *const u16) as usize;
                    let lt = *(row_m.add(DBM_OFF_LOCAL_TOK) as *const u16) as usize;
                    if j == 0 || lt == 0 || j <= gs || gl == 0 {
                        coeff0 * x_cur
                    } else {
                        let prev_raw = j - 1;
                        let g_last = gs + gl - 1;
                        let prev_j = if prev_raw < gs {
                            gs
                        } else if prev_raw > g_last {
                            g_last
                        } else {
                            prev_raw
                        };
                        let x_prev =
                            (*x.add(prev_j * DFLASH2_HIDDEN_SIZE + c) * *delta.add(64 + prev_j))
                                * nw_c;
                        coeff0 * x_cur + coeff1 * x_prev
                    }
                } else if j == 0 {
                    coeff0 * x_cur
                } else {
                    let x_prev =
                        (*x.add((j - 1) * DFLASH2_HIDDEN_SIZE + c) * *delta.add(64 + j - 1)) * nw_c;
                    coeff0 * x_cur + coeff1 * x_prev
                };
                *out.add(j * DFLASH2_HIDDEN_SIZE + c) = val;
            }
        } else if e_tid_u < 2 * (cur_b as usize) {
            let coef_buf = super::arg_u64(e_args, A_COEF) as *mut f32;
            let cb = cur_b as usize;
            let tl = e_tid_u / cb;
            let t = e_tid_u % cb;
            let sh_b = tl * 32 + t;
            let val = *delta.add(sh_b)
                + *delta.add(sh_b + 8)
                + *delta.add(sh_b + 16)
                + *delta.add(sh_b + 24);
            let coef_off = tl * DFLASH2_CONV_NUM_GROUPS + e_g;
            *coef_buf.add(((j_base as usize) + t) * COEF_PER_TOKEN + coef_off) = val;
        }

        j_base += 8;
    }

    if sig_all_320 || bx_u < (DFLASH2_CONV_NUM_GROUPS as u32) {
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if tid_u == 0 {
            let mut dt_u = cx.dt;
            let mut sl_u = s_layer;
            cuda_device::ptx_asm!(
                "",
                inout("+l") dt_u,
                inout("+r") sl_u,
                clobber("memory"),
            );
            if dt_u != 0 {
                let dp = *(dt_u as *const u64).add(super::MG_D_DENSE_PART);
                if dp != 0 {
                    let base_off: u64 = if is_mlp {
                        D_CTR_CONV_M_OFF
                    } else {
                        D_CTR_CONV_A_OFF
                    };
                    let sig_ptr = (dp
                        + D_CTR_BASE_OFF_BYTES_LOCAL
                        + base_off
                        + (sl_u as u64) * 128) as *mut u32;
                    s7c_red_release_gpu_add_u32(sig_ptr);
                }
            }
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}
