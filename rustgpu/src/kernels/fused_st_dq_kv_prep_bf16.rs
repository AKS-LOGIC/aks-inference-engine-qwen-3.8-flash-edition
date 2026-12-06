// Stage `dq_kv_prep_bf16` (drafter id 87; `D_BASE=64 + 23`). Contract:
// ../fused.rs and record/fuse/CONTRACT.md.
//
// Phase 3 (`p3_bw_boost`): Weight-once `batch8` BF16 context-KV prep across all 376 CTAs:
//   - Eliminates `n`-way BF16 weight reload (`10.48 MB/layer` loaded ONCE per <=8 tokens instead
//     of up to `8x`), widens `k_proj`/`v_proj` loads from 4B scalar to 16B `ld.global.cs.v4.u32`
//     (DEPTH=2 prefetch) + `ld.global.v4.f32` `h` loads, and activates all `376` CTAs
//     (`188` K-CTAs for `1024` K rows -> `5..6` rows/CTA; `188` V-CTAs for `1024` V rows ->
//     `5..6` rows/CTA) vs `<= 128` active CTAs previously.
//   - K-CTAs (`0..188`) finish all `<=8`-tok K-projection chunks into `out_k[dst_tok]`,
//     then arrive ONCE at Window 94 `KV_ARR_CTR_BASE` (`6017`) + `fence.acq_rel.gpu`, and the
//     188th K-CTA runs bit-exact `K` RMSNorm (`((ss0 + ss1) + ss2) + ss3` left-associative) +
//     `f64` Cody-Waite NeoX RoPE across all `8` warps (`1` warp/KV head, all `n_toks` tokens).
//   - Preserves `SID = 87`, `SH_F32 = 132`, `<= 48` GPRs (`0` spills), `0` stack arrays.

use super::dflash2::{
    DFLASH2_HEAD_DIM, DFLASH2_HIDDEN_SIZE, DFLASH2_KV_DIM, DFLASH2_NUM_KV_HEADS,
    DFLASH2_ROPE_INV_FREQ,
};
use super::fused::{Ctx, FUSED_CTAS};
use cuda_device::{ptx_asm, warp};

pub const SID: u32 = 87;
pub const BLOCK: usize = 256;
pub const SH_F32: usize = DFLASH2_HEAD_DIM + 4;
pub const NUM_LAYERS: usize = 5;

const BASE: usize = SID as usize * super::fused::ARG_STRIDE; // 5568
const A_H: usize = BASE + 0;
const A_N: usize = BASE + 1;
const A_POS: usize = BASE + 2;
const A_WIN: usize = BASE + 3;
const A_EPS: usize = BASE + 4;
const A_KW: usize = BASE + 5;
const A_VW: usize = BASE + 10;
const A_KNORM: usize = BASE + 15;
const A_OUTK: usize = BASE + 20;
const A_OUTV: usize = BASE + 25;

/// Window 94 headroom (`6017`): monotone K-projection arrival counter.
/// Disjoint from Window 92 VGDN (`5888..5900`), Window 93 Batch (`5952..6015`), `tap_proj` (`6016`), and `qkv_prep_dev` (`6018..6057`).
const KV_ARR_CTR_BASE: usize = 6017;
/// Window 93 slot `5968`: optional `*const DraftBatchRowMeta` (`0` = single-session).
const B_DRAFT_BATCH_META_PTR: usize = super::fused::B_DRAFT_BATCH_META_PTR;
const KV_WIDE_TC_SH_F32: usize = 4160; // 64 * 65 f32 = 16,640 B <= 24,576 B
const K_CTAS: usize = FUSED_CTAS / 2; // 188
const V_CTAS: usize = FUSED_CTAS - K_CTAS; // 188

const _: () = assert!(
    FUSED_CTAS == 376
        && DFLASH2_NUM_KV_HEADS == 8
        && DFLASH2_HEAD_DIM == 128
        && DFLASH2_KV_DIM == 1024
        && DFLASH2_HIDDEN_SIZE == 2560
        && B_DRAFT_BATCH_META_PTR == 5968
        && KV_WIDE_TC_SH_F32 <= super::fused::SH_F32
        && KV_WIDE_TC_SH_F32 <= super::fused::ARENA_WIRED_MAX
        && DFLASH2_KV_DIM % 64 == 0
        && DFLASH2_HIDDEN_SIZE % 64 == 0
);
const _: () = assert!(KV_ARR_CTR_BASE >= 6016 && KV_ARR_CTR_BASE < 6080 && SH_F32 >= 1 && BLOCK / 32 == DFLASH2_NUM_KV_HEADS);
const _: () = assert!(
    core::mem::size_of::<super::fused::DraftBatchRowMeta>() == 128
        && core::mem::align_of::<super::fused::DraftBatchRowMeta>() == 64
        && core::mem::offset_of!(super::fused::DraftBatchRowMeta, k_ctx_ptrs) == 0x00
        && core::mem::offset_of!(super::fused::DraftBatchRowMeta, v_ctx_ptrs) == 0x28
        && core::mem::offset_of!(super::fused::DraftBatchRowMeta, blk_pos_base) == 0x58
        && core::mem::offset_of!(super::fused::DraftBatchRowMeta, ring_tail) == 0x64
);

/// `f64` Cody-Waite `2*pi` range reduction into `[-pi, pi]` followed by
/// `cos.approx.f32` / `sin.approx.f32`.
#[inline(always)]
unsafe fn dev_rope_sincos(d: usize, pos: i64) -> (f32, f32) {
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
fn dst_tok_for(pos_base: i64, tok: usize, sliding_window: i32) -> usize {
    if sliding_window > 0 {
        let cap = sliding_window as i64;
        let raw = (pos_base + (tok as i64)) % cap;
        (if raw < 0 { raw + cap } else { raw }) as usize
    } else {
        tok
    }
}

/// Coherent 16 B L1-pinned activation load (`NO .nc`, safe on mutable `d_ctx_hidden`).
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn kv_acc_bf16_u64_pair_batch8(
    q: u64,
    x_base: *const f32,
    col: usize,
    cur_b: usize,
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
    let w0 = f32::from_bits((b0 & 0xFFFF) << 16);
    let w1 = f32::from_bits(b0 & 0xFFFF_0000);
    let w2 = f32::from_bits((b1 & 0xFFFF) << 16);
    let w3 = f32::from_bits(b1 & 0xFFFF_0000);

    macro_rules! tok_acc {
        ($xb:expr, $t:expr, $acc:ident) => {
            if cur_b > $t {
                let (x0, x1, x2, x3) = ld_l1_el_v4_f32($xb.add($t * DFLASH2_HIDDEN_SIZE + col));
                *$acc += w0 * x0 + w1 * x1;
                *$acc += w2 * x2 + w3 * x3;
            }
        };
    }
    let xb0 = super::sched_fence_ptr(x_base as u64) as *const f32;
    tok_acc!(xb0, 0, s0);
    tok_acc!(xb0, 1, s1);
    tok_acc!(xb0, 2, s2);
    tok_acc!(xb0, 3, s3);
    let xb1 = super::sched_fence_ptr(xb0 as u64) as *const f32;
    tok_acc!(xb1, 4, s4);
    tok_acc!(xb1, 5, s5);
    tok_acc!(xb1, 6, s6);
    tok_acc!(xb1, 7, s7);
    xb1
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn kv_acc_bf16_quad_batch8(
    b0: u32,
    b1: u32,
    b2: u32,
    b3: u32,
    x_base: *const f32,
    col: usize,
    cur_b: usize,
    s0: &mut f32,
    s1: &mut f32,
    s2: &mut f32,
    s3: &mut f32,
    s4: &mut f32,
    s5: &mut f32,
    s6: &mut f32,
    s7: &mut f32,
) {
    let w0 = f32::from_bits((b0 & 0xFFFF) << 16);
    let w1 = f32::from_bits(b0 & 0xFFFF_0000);
    let w2 = f32::from_bits((b1 & 0xFFFF) << 16);
    let w3 = f32::from_bits(b1 & 0xFFFF_0000);
    let w4 = f32::from_bits((b2 & 0xFFFF) << 16);
    let w5 = f32::from_bits(b2 & 0xFFFF_0000);
    let w6 = f32::from_bits((b3 & 0xFFFF) << 16);
    let w7 = f32::from_bits(b3 & 0xFFFF_0000);

    macro_rules! tok_acc {
        ($t:expr, $acc:ident) => {
            if cur_b > $t {
                let xr = x_base.add($t * DFLASH2_HIDDEN_SIZE + col);
                let (x0, x1, x2, x3) = ld_l1_el_v4_f32(xr);
                let (x4, x5, x6, x7) = ld_l1_el_v4_f32(xr.add(4));
                *$acc += w0 * x0 + w1 * x1;
                *$acc += w2 * x2 + w3 * x3;
                *$acc += w4 * x4 + w5 * x5;
                *$acc += w6 * x6 + w7 * x7;
            }
        };
    }
    tok_acc!(0, s0);
    tok_acc!(1, s1);
    tok_acc!(2, s2);
    tok_acc!(3, s3);
    tok_acc!(4, s4);
    tok_acc!(5, s5);
    tok_acc!(6, s6);
    tok_acc!(7, s7);
}

#[inline(always)]
unsafe fn kv_warp_dot_bf16_batch8(
    x_base: *const f32,
    w_row: *const u8,
    cur_b: usize,
    lane: usize,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    if ((w_row as u64) & 31) == 0 {
        let mut x_u = x_base as u64;
        let mut w_u = w_row as u64;
        let mut col = (lane * 16) as u32;
        cuda_device::ptx_asm!("", inout("+l") x_u, inout("+l") w_u, inout("+r") col);
        let x_b = x_u as *const f32;
        let w_r = w_u as *const u8;
        let mut nw = super::w_ldg_v4_u64(w_r.add((col as usize) * 2) as *const u32);
        while col < DFLASH2_HIDDEN_SIZE as u32 {
            cuda_device::ptx_asm!("", inout("+r") col);
            let w = nw;
            let next_col = col + 512;
            if next_col < DFLASH2_HIDDEN_SIZE as u32 {
                nw = super::w_ldg_v4_u64(w_r.add((next_col as usize) * 2) as *const u32);
            }
            let c_u = col as usize;
            let mut xb = x_b;
            let mut q_idx = 0u32;
            while q_idx < 4 {
                cuda_device::ptx_asm!("", inout("+r") q_idx);
                let q = if q_idx == 0 {
                    w.0
                } else if q_idx == 1 {
                    w.1
                } else if q_idx == 2 {
                    w.2
                } else {
                    w.3
                };
                xb = kv_acc_bf16_u64_pair_batch8(
                    q,
                    xb,
                    c_u + ((q_idx as usize) << 2),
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
            col = next_col;
        }
    } else {
        let mut col = (lane * 8) as u32;
        let (mut nb0, mut nb1, mut nb2, mut nb3) =
            super::w_ldg_v4(w_row.add((col as usize) * 2) as *const u32);
        while col < DFLASH2_HIDDEN_SIZE as u32 {
            cuda_device::ptx_asm!("", inout("+r") col);
            let (b0, b1, b2, b3) = (nb0, nb1, nb2, nb3);
            let next_col = col + 256;
            if next_col < DFLASH2_HIDDEN_SIZE as u32 {
                (nb0, nb1, nb2, nb3) =
                    super::w_ldg_v4(w_row.add((next_col as usize) * 2) as *const u32);
            }
            kv_acc_bf16_quad_batch8(
                b0, b1, b2, b3, x_base, col as usize, cur_b, &mut s0, &mut s1, &mut s2, &mut s3,
                &mut s4, &mut s5, &mut s6, &mut s7,
            );
            col = next_col;
        }
    }

    let mut off = 16u32;
    while off > 0 {
        s0 += warp::shuffle_xor_f32(s0, off);
        if cur_b > 1 {
            s1 += warp::shuffle_xor_f32(s1, off);
        }
        if cur_b > 2 {
            s2 += warp::shuffle_xor_f32(s2, off);
        }
        if cur_b > 3 {
            s3 += warp::shuffle_xor_f32(s3, off);
        }
        if cur_b > 4 {
            s4 += warp::shuffle_xor_f32(s4, off);
        }
        if cur_b > 5 {
            s5 += warp::shuffle_xor_f32(s5, off);
        }
        if cur_b > 6 {
            s6 += warp::shuffle_xor_f32(s6, off);
        }
        if cur_b > 7 {
            s7 += warp::shuffle_xor_f32(s7, off);
        }
        off /= 2;
    }
    (s0, s1, s2, s3, s4, s5, s6, s7)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn kv_store_batch8(
    out_buf: *mut f32,
    r: usize,
    mut dst0: u32,
    cur_b: u32,
    win: i32,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
) {
    cuda_device::ptx_asm!("", inout("+r") dst0);
    macro_rules! st_tok {
        ($t:expr, $val:expr) => {
            if cur_b > $t {
                let dst = step_dst_tok(dst0, $t, win) as usize;
                *out_buf.add(dst * DFLASH2_KV_DIM + r) = $val;
            }
        };
    }
    st_tok!(0, s0);
    st_tok!(1, s1);
    st_tok!(2, s2);
    st_tok!(3, s3);
    st_tok!(4, s4);
    st_tok!(5, s5);
    st_tok!(6, s6);
    st_tok!(7, s7);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn kv_store_meta_batch8<const IS_K: bool>(
    meta_base: *const super::fused::DraftBatchRowMeta,
    lb: usize,
    r: usize,
    tok_base: u32,
    cur_b: u32,
    win_default: i32,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
) {
    macro_rules! st_meta_tok {
        ($j:expr, $val:expr) => {
            if cur_b > $j {
                let mp = meta_base.add((tok_base + $j) as usize);
                let out_ptr = if IS_K {
                    *core::ptr::addr_of!((*mp).k_ctx_ptrs).cast::<u64>().add(lb) as *mut f32
                } else {
                    *core::ptr::addr_of!((*mp).v_ctx_ptrs).cast::<u64>().add(lb) as *mut f32
                };
                if !out_ptr.is_null() {
                    let blk_pos_base = *core::ptr::addr_of!((*mp).blk_pos_base);
                    let dst_t = dst_tok_for(blk_pos_base, 0, win_default);
                    *out_ptr.add(dst_t * DFLASH2_KV_DIM + r) = $val;
                }
            }
        };
    }
    st_meta_tok!(0, s0);
    st_meta_tok!(1, s1);
    st_meta_tok!(2, s2);
    st_meta_tok!(3, s3);
    st_meta_tok!(4, s4);
    st_meta_tok!(5, s5);
    st_meta_tok!(6, s6);
    st_meta_tok!(7, s7);
}

#[inline(always)]
unsafe fn kv_norm_rope_head_warp(
    out_k: *mut f32,
    k_norm: *const u8,
    dst_tok: usize,
    head: usize,
    pos: i64,
    eps: f32,
    lane: usize,
) {
    let k_dst = out_k.add((dst_tok * DFLASH2_NUM_KV_HEADS + head) * DFLASH2_HEAD_DIM);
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

    let d_a = lane;
    let d_b = lane + 64;
    let nw_a = super::bf16_at(k_norm, d_a);
    let nw_b = super::bf16_at(k_norm, d_b);
    let x1 = v0 * inv_rms * nw_a;
    let x2 = v2 * inv_rms * nw_b;
    let (c, s) = dev_rope_sincos(d_a, pos);
    *k_dst.add(d_a) = x1 * c - x2 * s;
    *k_dst.add(d_b) = x1 * s + x2 * c;

    let d_a2 = lane + 32;
    let d_b2 = lane + 96;
    let nw_a2 = super::bf16_at(k_norm, d_a2);
    let nw_b2 = super::bf16_at(k_norm, d_b2);
    let x1_2 = v1 * inv_rms * nw_a2;
    let x2_2 = v3 * inv_rms * nw_b2;
    let (c2, s2) = dev_rope_sincos(d_a2, pos);
    *k_dst.add(d_a2) = x1_2 * c2 - x2_2 * s2;
    *k_dst.add(d_b2) = x1_2 * s2 + x2_2 * c2;
}

/// One drafter layer's BF16 context-KV append across all `376` CTAs:
/// - `batch_meta == 0 && n >= 16` (`W <= 2048`): Blackwell BF16 `m16n8k16` Tensor Core `64x64x64`
///   GEMM (`188` K-CTAs + `188` V-CTAs) + parallel 188-CTA K-RMSNorm + `f64` Cody-Waite RoPE.
/// - `batch_meta != 0` (`1..=16` multi-agent batched commit) or `n < 16`: weight-once `batch8`
///   with per-row `DraftBatchRowMeta[t]` K/V ring scatter + 188th-CTA K-RMSNorm + RoPE.
#[inline(always)]
pub unsafe fn run(cx: &Ctx, l: u32) {
    if l as usize >= NUM_LAYERS {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    let (n, batch_meta, w_al32) = {
        let mut v_args = cx.args;
        let mut v_l = l;
        cuda_device::ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let n = super::arg_u64(v_args, A_N) as i32;
        if n <= 0 {
            return;
        }
        let win = super::arg_u64(v_args, A_WIN) as i32;
        let lb = v_l as usize;
        let h = super::arg_u64(v_args, A_H) as *const f32;
        let k_proj = super::arg_u64(v_args, A_KW + lb) as *const u8;
        let v_proj = super::arg_u64(v_args, A_VW + lb) as *const u8;
        let k_norm = super::arg_u64(v_args, A_KNORM + lb) as *const u8;
        let out_k = super::arg_u64(v_args, A_OUTK + lb) as *mut f32;
        let out_v = super::arg_u64(v_args, A_OUTV + lb) as *mut f32;
        let batch_meta = super::arg_u64(v_args, B_DRAFT_BATCH_META_PTR);
        if !cx.is_barrier_walk()
            && (h.is_null()
                || k_proj.is_null()
                || v_proj.is_null()
                || k_norm.is_null()
                || (batch_meta == 0 && (out_k.is_null() || out_v.is_null()))
                || win <= 0
                || (((h as u64) | (k_proj as u64) | (v_proj as u64)) & 15) != 0
                || (batch_meta != 0 && ((batch_meta & 63) != 0 || n > 16)))
        {
            super::refuse_trap();
        }
        (n, batch_meta, (((k_proj as u64) | (v_proj as u64)) & 31) == 0)
    };
    if cx.bx >= FUSED_CTAS {
        return;
    }

    if batch_meta == 0 && n >= 16 && w_al32 {
        if cx.bx < K_CTAS {
            kv_prep_wide_tc_arm::<true>(cx.args, cx.bx as u32, cx.tid as u32, l);
        } else {
            kv_prep_wide_tc_arm::<false>(cx.args, cx.bx as u32, cx.tid as u32, l);
        }
        return;
    }

    if cx.bx < K_CTAS {
        kv_prep_bf16_k_arm(cx.args, cx.bx as u32, cx.tid as u32, l);
    } else {
        kv_prep_bf16_v_arm(cx.args, cx.bx as u32, cx.tid as u32, l);
    }
}

/// Lean `<= 8`-token single-session entry for `fused_draft.rs` `CopyIndex` bypass so
/// `fused_compose`/`fused_spec_round`/`fused_draft` keep zero Wide-`W` TC codegen overhead.
#[inline(always)]
pub unsafe fn run_small_only(cx: &Ctx, l: u32) {
    if l as usize >= NUM_LAYERS {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    {
        let mut v_args = cx.args;
        let mut v_l = l;
        cuda_device::ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let n = super::arg_u64(v_args, A_N) as i32;
        if n <= 0 {
            return;
        }
        let win = super::arg_u64(v_args, A_WIN) as i32;
        let lb = v_l as usize;
        let h = super::arg_u64(v_args, A_H) as *const f32;
        let k_proj = super::arg_u64(v_args, A_KW + lb) as *const u8;
        let v_proj = super::arg_u64(v_args, A_VW + lb) as *const u8;
        let k_norm = super::arg_u64(v_args, A_KNORM + lb) as *const u8;
        let out_k = super::arg_u64(v_args, A_OUTK + lb) as *mut f32;
        let out_v = super::arg_u64(v_args, A_OUTV + lb) as *mut f32;
        if !cx.is_barrier_walk()
            && (h.is_null()
                || k_proj.is_null()
                || v_proj.is_null()
                || k_norm.is_null()
                || out_k.is_null()
                || out_v.is_null()
                || win <= 0
                || (((h as u64) | (k_proj as u64) | (v_proj as u64)) & 15) != 0)
        {
            super::refuse_trap();
        }
    }
    if cx.bx >= FUSED_CTAS {
        return;
    }
    if cx.bx < K_CTAS {
        kv_prep_bf16_k_arm(cx.args, cx.bx as u32, cx.tid as u32, l);
    } else {
        kv_prep_bf16_v_arm(cx.args, cx.bx as u32, cx.tid as u32, l);
    }
}

#[inline(always)]
unsafe fn kv_prep_bf16_k_arm(args: u64, bx: u32, tid: u32, l: u32) {
    let mut args_u = args;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let n_toks = super::arg_u64(args_u, A_N) as u32;
    if n_toks == 0 {
        return;
    }
    let pos_init = super::arg_u64(args_u, A_POS) as i64;
    let win = super::arg_u64(args_u, A_WIN) as i32;
    let lb = l_u as usize;
    let h = super::arg_u64(args_u, A_H) as *const f32;
    let k_proj = super::arg_u64(args_u, A_KW + lb) as *const u8;
    let out_k = super::arg_u64(args_u, A_OUTK + lb) as *mut f32;

    let warp_id = tid_u >> 5;
    let lane = (tid_u & 31) as usize;
    let sh_flag = cx.sh_f32(0) as *mut u32;

    let base_r = (DFLASH2_KV_DIM / K_CTAS) as u32;
    let rem_r = (DFLASH2_KV_DIM % K_CTAS) as u32;
    let r_start = bx_u * base_r + bx_u.min(rem_r);
    let r_end = r_start + base_r + if bx_u < rem_r { 1 } else { 0 };

    // Complete ALL K-projection chunks across all 188 K-CTAs BEFORE arriving on
    // `KV_ARR_CTR_BASE` (`6017`) so multi-chunk `n_toks > 8` never races on counter reuse.
    let batch_meta_u = super::arg_u64(args_u, B_DRAFT_BATCH_META_PTR);
    let mut dst0 = dst_tok_for(pos_init, 0, win) as u32;
    let mut tok_base = 0u32;
    while tok_base < n_toks {
        let cur_b = (n_toks - tok_base).min(8);
        let h_base = h.add((tok_base as usize) * DFLASH2_HIDDEN_SIZE);
        let mut r = r_start + warp_id;
        while r < r_end {
            let (s0, s1, s2, s3, s4, s5, s6, s7) = kv_warp_dot_bf16_batch8(
                h_base,
                k_proj.add((r as usize) * DFLASH2_HIDDEN_SIZE * 2),
                cur_b as usize,
                lane,
            );
            if lane == 0 {
                if batch_meta_u != 0 {
                    kv_store_meta_batch8::<true>(
                        batch_meta_u as *const super::fused::DraftBatchRowMeta,
                        lb,
                        r as usize,
                        tok_base,
                        cur_b,
                        win,
                        s0,
                        s1,
                        s2,
                        s3,
                        s4,
                        s5,
                        s6,
                        s7,
                    );
                } else {
                    kv_store_batch8(
                        out_k, r as usize, dst0, cur_b, win, s0, s1, s2, s3, s4, s5, s6, s7,
                    );
                }
            }
            r += 8;
        }
        dst0 = step_dst_tok(dst0, cur_b, win);
        tok_base += cur_b;
    }

    cx.sync_n(256);
    if warp_id == 0 && lane == 0 {
        let ctr = (args_u as *mut u64).add(KV_ARR_CTR_BASE);
        let o: u64;
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], 1;",
            out("=l") o,
            in("l") ctr,
            clobber("memory"),
        );
        *sh_flag = if (o % K_CTAS as u64) == (K_CTAS as u64 - 1) {
            1
        } else {
            0
        };
    }
    cx.sync_n(256);
    if *sh_flag != 0 {
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let mut args_s = args_u;
        let mut l_s = l_u;
        cuda_device::ptx_asm!("", inout("+l") args_s, inout("+r") l_s, clobber("memory"));
        let n_toks_s = super::arg_u64(args_s, A_N) as u32;
        let pos_base = super::arg_u64(args_s, A_POS) as i64;
        let win_s = super::arg_u64(args_s, A_WIN) as i32;
        let eps = f32::from_bits(super::arg_u64(args_s, A_EPS) as u32);
        let lb_s = l_s as usize;
        let k_norm_s = super::arg_u64(args_s, A_KNORM + lb_s) as *const u8;
        let batch_meta_s = super::arg_u64(args_s, B_DRAFT_BATCH_META_PTR);
        if batch_meta_s != 0 {
            let meta_base = batch_meta_s as *const super::fused::DraftBatchRowMeta;
            let mut t = 0u32;
            while t < n_toks_s {
                let mp = meta_base.add(t as usize);
                let k_ptr_t =
                    *core::ptr::addr_of!((*mp).k_ctx_ptrs).cast::<u64>().add(lb_s) as *mut f32;
                if !k_ptr_t.is_null() {
                    let blk_pos_base = *core::ptr::addr_of!((*mp).blk_pos_base);
                    let dst_t = dst_tok_for(blk_pos_base, 0, win_s);
                    kv_norm_rope_head_warp(
                        k_ptr_t,
                        k_norm_s,
                        dst_t,
                        warp_id as usize,
                        blk_pos_base,
                        eps,
                        lane,
                    );
                }
                t += 1;
            }
        } else {
            let out_k_s = super::arg_u64(args_s, A_OUTK + lb_s) as *mut f32;
            let t_start = if n_toks_s > win_s as u32 {
                n_toks_s - win_s as u32
            } else {
                0
            };
            let mut dst_t = dst_tok_for(pos_base, t_start as usize, win_s) as u32;
            let mut t = t_start;
            while t < n_toks_s {
                kv_norm_rope_head_warp(
                    out_k_s,
                    k_norm_s,
                    dst_t as usize,
                    warp_id as usize,
                    pos_base + (t as i64),
                    eps,
                    lane,
                );
                dst_t = step_dst_tok(dst_t, 1, win_s);
                t += 1;
            }
        }
    }
}

#[inline(always)]
unsafe fn kv_prep_bf16_v_arm(args: u64, bx: u32, tid: u32, l: u32) {
    let mut args_u = args;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let n_toks = super::arg_u64(args_u, A_N) as u32;
    if n_toks == 0 {
        return;
    }
    let pos_base = super::arg_u64(args_u, A_POS) as i64;
    let win = super::arg_u64(args_u, A_WIN) as i32;
    let lb = l_u as usize;
    let h = super::arg_u64(args_u, A_H) as *const f32;
    let v_proj = super::arg_u64(args_u, A_VW + lb) as *const u8;
    let out_v = super::arg_u64(args_u, A_OUTV + lb) as *mut f32;
    let batch_meta_u = super::arg_u64(args_u, B_DRAFT_BATCH_META_PTR);

    let warp_id = tid_u >> 5;
    let lane = (tid_u & 31) as usize;
    let v_bx = bx_u - (K_CTAS as u32);
    let base_r = (DFLASH2_KV_DIM / V_CTAS) as u32;
    let rem_r = (DFLASH2_KV_DIM % V_CTAS) as u32;
    let r_start = v_bx * base_r + v_bx.min(rem_r);
    let r_end = r_start + base_r + if v_bx < rem_r { 1 } else { 0 };
    let r0 = r_start + warp_id;

    let mut dst0 = dst_tok_for(pos_base, 0, win) as u32;
    let mut tok_base = 0u32;
    while tok_base < n_toks {
        let cur_b = (n_toks - tok_base).min(8);
        let h_base = h.add((tok_base as usize) * DFLASH2_HIDDEN_SIZE);
        let mut r = r0;
        while r < r_end {
            let (s0, s1, s2, s3, s4, s5, s6, s7) = kv_warp_dot_bf16_batch8(
                h_base,
                v_proj.add((r as usize) * DFLASH2_HIDDEN_SIZE * 2),
                cur_b as usize,
                lane,
            );
            if lane == 0 {
                if batch_meta_u != 0 {
                    kv_store_meta_batch8::<false>(
                        batch_meta_u as *const super::fused::DraftBatchRowMeta,
                        lb,
                        r as usize,
                        tok_base,
                        cur_b,
                        win,
                        s0,
                        s1,
                        s2,
                        s3,
                        s4,
                        s5,
                        s6,
                        s7,
                    );
                } else {
                    kv_store_batch8(
                        out_v, r as usize, dst0, cur_b, win, s0, s1, s2, s3, s4, s5, s6, s7,
                    );
                }
            }
            r += 8;
        }
        dst0 = step_dst_tok(dst0, cur_b, win);
        tok_base += cur_b;
    }
}

#[inline(always)]
unsafe fn kv_cp_async16_s(saddr: u32, src: *const u8) {
    cuda_device::ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") saddr,
        in("l") src as u64,
        clobber("memory"),
    );
}

/// Wave 4 ABI-2: Wide-`W` (`n >= 16`, `W <= 2048`, `batch_meta == 0`) Blackwell BF16
/// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` `64x64x64` Tensor Core arm:
/// - `IS_K == true` (`188` K-CTAs): projects `16 * ceil(n_eff/64)` K tiles into `A_OUTK[l]`,
///   arrives ONCE on `KV_ARR_CTR_BASE` (`6017`, exact `+188`), waits for `(o/188 + 1)*188`,
///   and runs parallel 188-CTA K-RMSNorm + `f64` Cody-Waite NeoX RoPE (`<= 11` tokens/CTA).
/// - `IS_K == false` (`188` V-CTAs): projects `16 * ceil(n_eff/64)` V tiles into `A_OUTV[l]`.
#[inline(always)]
unsafe fn kv_prep_wide_tc_arm<const IS_K: bool>(args: u64, bx: u32, tid: u32, l: u32) {
    let mut args_u = args;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let n_toks = super::arg_u64(args_u, A_N) as u32;
    let win = super::arg_u64(args_u, A_WIN) as i32;
    if n_toks == 0 || win <= 0 {
        return;
    }
    let t_start = if n_toks > win as u32 {
        n_toks - win as u32
    } else {
        0
    };
    let n_eff = n_toks - t_start;
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let sh_ptr = cx.sh_f32(0);
    let sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
    let a_sh_s = sh_s;
    let b_sh_s = sh_s + 8192;

    let arm_bx = if IS_K { bx_u } else { bx_u - (K_CTAS as u32) };
    let n_arm = if IS_K { K_CTAS as u32 } else { V_CTAS as u32 };
    let n_mt: u32 = (DFLASH2_KV_DIM / 64) as u32; // 16
    let n_nt: u32 = (n_eff + 63) >> 6;
    let nv: u32 = n_mt * n_nt;

    let warp_id = tid_u >> 5;
    let lane = tid_u & 31;
    let warp_m = warp_id >> 1;
    let warp_n = warp_id & 1;
    let a_mat = lane >> 3;
    let a_row = warp_m * 16 + (lane & 7) + ((a_mat & 1) << 3);
    let a_half = a_mat >> 1;
    let b_mat = (lane >> 3) & 1;
    let b_lane_r = lane & 7;

    let mut vb = arm_bx;
    while vb < nv {
        let m0 = (vb % n_mt) * 64;
        let n0 = (vb / n_mt) * 64;
        let n_rem = (n_eff - n0).min(64);

        let (mut c0_0, mut c0_1, mut c0_2, mut c0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c1_0, mut c1_1, mut c1_2, mut c1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c2_0, mut c2_1, mut c2_2, mut c2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c3_0, mut c3_1, mut c3_2, mut c3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut k_base = 0u32;
        while k_base < DFLASH2_HIDDEN_SIZE as u32 {
            let cy_k: u32;
            cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_k);
            k_base = k_base.wrapping_add(cy_k);

            {
                let lb = l_u as usize;
                let w_proj = super::arg_u64(args_u, (if IS_K { A_KW } else { A_VW }) + lb) as *const u8;
                let h_eff = (super::arg_u64(args_u, A_H) as *const f32)
                    .add((t_start as usize) * DFLASH2_HIDDEN_SIZE);
                let mut vi = 0u32;
                while vi < 2 {
                    let vec = vi * 256 + tid_u;
                    let r = vec >> 3;
                    let v = vec & 7;
                    let swiz = v ^ (r & 7);
                    kv_cp_async16_s(
                        a_sh_s + r * 128 + swiz * 16,
                        w_proj.add(
                            (((m0 + r) as usize) * DFLASH2_HIDDEN_SIZE + (k_base as usize)) * 2
                                + (v as usize) * 16,
                        ),
                    );
                    vi += 1;
                }
                cuda_device::ptx_asm!("cp.async.commit_group;", clobber("memory"));
                let mut vi2 = 0u32;
                while vi2 < 2 {
                    let vec = vi2 * 256 + tid_u;
                    let tok = vec >> 3;
                    let v = vec & 7;
                    let swiz = v ^ (tok & 7);
                    let (p0, p1, p2, p3) = if tok < n_rem {
                        let xp = h_eff.add(
                            ((n0 + tok) as usize) * DFLASH2_HIDDEN_SIZE
                                + (k_base + v * 8) as usize,
                        );
                        let (x0, x1, x2, x3) = ld_l1_el_v4_f32(xp);
                        let (x4, x5, x6, x7) = ld_l1_el_v4_f32(xp.add(4));
                        (
                            super::cvt_rn_bf16x2(x0, x1),
                            super::cvt_rn_bf16x2(x2, x3),
                            super::cvt_rn_bf16x2(x4, x5),
                            super::cvt_rn_bf16x2(x6, x7),
                        )
                    } else {
                        (0u32, 0u32, 0u32, 0u32)
                    };
                    super::sts_v4_u32_s(b_sh_s + tok * 128 + swiz * 16, p0, p1, p2, p3);
                    vi2 += 1;
                }
                cuda_device::ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let mut k_step = 0u32;
            while k_step < 4 {
                cuda_device::ptx_asm!("", inout("+r") k_step);
                let av = (k_step * 2 + a_half) ^ (a_row & 7);
                let a_addr = a_sh_s + a_row * 128 + av * 16;
                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                cuda_device::ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0,
                    out("=r") a1,
                    out("=r") a2,
                    out("=r") a3,
                    in("r") a_addr,
                );
                macro_rules! kv_bf_nt {
                    ($nt:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                        let br = warp_n * 32 + ($nt) * 8 + b_lane_r;
                        let bv = (k_step * 2 + b_mat) ^ (br & 7);
                        let b_addr = b_sh_s + br * 128 + bv * 16;
                        let (b0, b1): (u32, u32);
                        cuda_device::ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b0,
                            out("=r") b1,
                            in("r") b_addr,
                        );
                        ($d0, $d1, $d2, $d3) = super::tc_mma_m16n8k16_bf16(
                            $d0, $d1, $d2, $d3, a0, a1, a2, a3, b0, b1,
                        );
                    }};
                }
                kv_bf_nt!(0, c0_0, c0_1, c0_2, c0_3);
                kv_bf_nt!(1, c1_0, c1_1, c1_2, c1_3);
                kv_bf_nt!(2, c2_0, c2_1, c2_2, c2_3);
                kv_bf_nt!(3, c3_0, c3_1, c3_2, c3_3);
                k_step += 1;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            k_base += 64;
        }

        // Coalesced `[64][65]` SMEM transpose -> contiguous 128 B cache-line stores into KV ring.
        let r0 = (warp_m * 16 + (lane >> 2)) as usize;
        let r1 = r0 + 8;
        macro_rules! kv_st_smem_nt {
            ($nt:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
                let t0 = (warp_n * 32 + ($nt) * 8 + (lane & 3) * 2) as usize;
                let t1 = t0 + 1;
                *sh_ptr.add(t0 * 65 + r0) = $d0;
                *sh_ptr.add(t1 * 65 + r0) = $d1;
                *sh_ptr.add(t0 * 65 + r1) = $d2;
                *sh_ptr.add(t1 * 65 + r1) = $d3;
            }};
        }
        kv_st_smem_nt!(0, c0_0, c0_1, c0_2, c0_3);
        kv_st_smem_nt!(1, c1_0, c1_1, c1_2, c1_3);
        kv_st_smem_nt!(2, c2_0, c2_1, c2_2, c2_3);
        kv_st_smem_nt!(3, c3_0, c3_1, c3_2, c3_3);
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        {
            let lb = l_u as usize;
            let pos_eff = super::arg_u64(args_u, A_POS) as i64 + (t_start as i64);
            let out_buf =
                super::arg_u64(args_u, (if IS_K { A_OUTK } else { A_OUTV }) + lb) as *mut f32;
            let dst_n0 = dst_tok_for(pos_eff, n0 as usize, win) as u32;
            let cap = win as u32;
            let g = tid_u >> 6;
            let m_loc = tid_u & 63;
            let mut t_loc = g;
            while t_loc < n_rem {
                let d_raw = dst_n0 + t_loc;
                let dst_t = if d_raw < cap {
                    d_raw
                } else if cap >= 64 {
                    d_raw - cap
                } else {
                    d_raw % cap
                };
                *out_buf.add((dst_t as usize) * DFLASH2_KV_DIM + (m0 + m_loc) as usize) =
                    *sh_ptr.add((t_loc as usize) * 65 + (m_loc as usize));
                t_loc += 4;
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        vb += n_arm;
    }

    if IS_K {
        if tid_u == 0 {
            let ctr = (args_u as *mut u64).add(KV_ARR_CTR_BASE);
            let o: u64;
            ptx_asm!(
                "atom.release.gpu.global.add.u64 %0, [%1], 1;",
                out("=l") o,
                in("l") ctr,
                clobber("memory"),
            );
            let tgt = (o / (K_CTAS as u64) + 1) * (K_CTAS as u64);
            loop {
                let cur: u64;
                ptx_asm!(
                    "ld.relaxed.gpu.global.u64 %0, [%1];",
                    out("=l") cur,
                    in("l") ctr,
                );
                if cur >= tgt {
                    break;
                }
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
        let mut args_s = args_u;
        let mut bx_s = bx_u;
        let mut tid_s = tid_u;
        let mut l_s = l_u;
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_s,
            inout("+r") bx_s,
            inout("+r") tid_s,
            inout("+r") l_s,
            clobber("memory"),
        );
        let n_toks_s = super::arg_u64(args_s, A_N) as u32;
        let pos_base = super::arg_u64(args_s, A_POS) as i64;
        let win_s = super::arg_u64(args_s, A_WIN) as i32;
        let eps = f32::from_bits(super::arg_u64(args_s, A_EPS) as u32);
        let lb_s = l_s as usize;
        let k_norm_s = super::arg_u64(args_s, A_KNORM + lb_s) as *const u8;
        let out_k_s = super::arg_u64(args_s, A_OUTK + lb_s) as *mut f32;
        let t_start_s = if n_toks_s > win_s as u32 {
            n_toks_s - win_s as u32
        } else {
            0
        };
        let n_eff_s = n_toks_s - t_start_s;
        let pos_eff_s = pos_base + (t_start_s as i64);
        let warp_e = (tid_s >> 5) as usize;
        let lane_e = (tid_s & 31) as usize;
        let mut t = bx_s;
        while t < n_eff_s {
            let dst_t = dst_tok_for(pos_eff_s, t as usize, win_s);
            kv_norm_rope_head_warp(
                out_k_s,
                k_norm_s,
                dst_t,
                warp_e,
                pos_eff_s + (t as i64),
                eps,
                lane_e,
            );
            t += K_CTAS as u32;
        }
    }
}

#[inline(always)]
fn step_dst_tok(dst0: u32, delta: u32, win: i32) -> u32 {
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
