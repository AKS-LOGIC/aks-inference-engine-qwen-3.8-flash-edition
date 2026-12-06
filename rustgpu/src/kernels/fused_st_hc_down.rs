// Stage `hc_down` (id S_HC_DOWN = 2). Contract: ../fused.rs.
// Native MXFP8 (`F8_E4M3` [320, 10240] + `U8` UE8M0/32 [320, 320]) single-path kernel:
//   - Decode `M = 1` (`run`, `run_fused_norm_down`, `run_s7_norm_down_up`, `preload_dec_w`):
//     4-K-slab full-8-warp (`32` x 8-lane sub-warps) `LDG.256` (`w_ldg_v4_u64`) + hardware
//     `cvt.rn.f16x2.e4m3x2` against XOR-swizzled `sh_x` + Warp-0 self-resetting epilogue.
//   - Wide-W Prefill (`W = 17..=2048`, `run_pre_w`):
//     Native `MXFP8 m16n8k32` (`QMMA.SF`) Tensor Core (`BM=64, BN=64, BK=128`, `4x2` warps,
//     `split_k <= 8` Stream-K, `16,896 B <= 24,576 B`), staging `A_w` via `cp.async.cg.16`
//     overlapped with on-the-fly FP32 `b.xn` -> E4M3 + UE8M0 quantization, writing FP32 `b.lo`.
//   - Verify (`M <= 8`) & Batch (`M <= 16`) (`run_s7c_verify_norm_down_up`, `preload_verify_hc_w0`,
//     `run_pre_w_narrow`, `run_verify`, `run_batched`):
//     Iter-5 4-slab zero-`v_hc_xn_ctr` MXFP8 trunk TC + 1-wave `QMMA.SF` MXFP8 head/narrow TC
//     reading native `A_DOWN`/`A_DOWN_S` and `P_HC_DOWN+0/+1` pointer banks directly.
// Native MXFP8 only: zero BF16 target HC paths, zero sidecar tables, zero BF16 shadow slabs.

use super::fused::{Ctx, FUSED_CTAS};
use super::*;

/// Original launch grid: 80 row blocks x ks (20) split-K slices.
pub const GRID: (u32, u32) = (80, 20);
/// Original blockDim (32, 4, 1) = 128 threads (2x-vCTA packs 2 per 256T CTA).
pub const BLOCK: usize = 128;
/// Two FLAG words at `SH_BASE` (`1024..1026`): `sub = 0` and `sub = 1`.
pub const SH_F32: usize = SH_BASE + 2;

const A_DOWN: usize = super::fused::S_HC_DOWN as usize * super::fused::ARG_STRIDE;
const A_DOWN_S: usize = A_DOWN + 1;
const A_X: usize = A_DOWN + 2;
const A_PART: usize = A_DOWN + 3;
const A_OUT: usize = A_DOWN + 4;
const A_CTR: usize = A_DOWN + 5;
const A_M: usize = A_DOWN + 6;
const A_K: usize = A_DOWN + 7;
const A_SCALE: usize = A_DOWN + 9;
const A_KS_HEAD: usize = A_DOWN + 10;
const A_CTR_HEAD: usize = A_DOWN + 11;

/// Phase 2 Verify [32..48) slots (`S_HC_DOWN = 2`).
const V_XN: usize = A_DOWN + 32;
const V_LO: usize = A_DOWN + 33;
const V_CTR_HEAD: usize = A_DOWN + 34;
const V_PART: usize = A_DOWN + 35;

pub const HEAD_TAP: u32 = 96;
const PRE_W: usize = 16;
const PRE_W_MAX: u32 = 2048;
const BATCH_MAX_ROWS: u32 = 16;
const VERIFY_W: u32 = super::fused::VERIFY_ROWS_MAX;
const P_BASE_DOWN: usize = super::fused::P_HC_DOWN as usize * super::fused::ARG_STRIDE; // 3520
/// Fused `mix_inject_proj` (`S_HC_UP` / `P_HC_UP` inject operands shared with `hc_down`).
const S_UP_INJW: usize = super::fused::S_HC_UP as usize * super::fused::ARG_STRIDE + 5; // 197
const S_UP_INJ_PART: usize = super::fused::S_HC_UP as usize * super::fused::ARG_STRIDE + 7; // 199
const P_UP_INJW: usize = super::fused::P_HC_UP as usize * super::fused::ARG_STRIDE + 5; // 3589
const P_UP_INJ_OUT: usize = super::fused::P_HC_UP as usize * super::fused::ARG_STRIDE + 6; // 3590
const P_UP_INJ_OUT_STRIDE: usize = super::fused::P_HC_UP as usize * super::fused::ARG_STRIDE + 17; // 3601
/// Team 2 Window 93 slot (word 5960): dedicated `[80 * 16]` u64 head-down counter for `run_batched`.
const B_HC_DOWN_HEAD_CTR: usize = 93 * super::fused::ARG_STRIDE + 8;

const _: () = assert!(
    PRE_W == 16
        && PRE_W_MAX == 2048
        && BATCH_MAX_ROWS == 16
        && VERIFY_W == 8
        && P_BASE_DOWN == 3520
        && S_UP_INJW == 197
        && S_UP_INJ_PART == 199
        && P_UP_INJW == 3589
        && P_UP_INJ_OUT == 3590
        && P_UP_INJ_OUT_STRIDE == 3601
        && B_HC_DOWN_HEAD_CTR == 5960
);

/// Fast Blackwell SFU `v * sigmoid(v)` where `v = acc * scale` and `half_scale = 0.5 * scale`:
/// `v * 0.5 * (1.0 + tanh(0.5 * v)) = hv + hv * tanh_approx(hv)` with `hv = acc * half_scale`.
/// Folds `scale = 0.25` into `0.5` (`0.125 = 2^-3`, 0-ULP exact), eliminating slowpath `rcp_rn`.
#[inline(always)]
fn hc_silu_scaled(acc: f32, half_scale: f32) -> f32 {
    let hv = acc * half_scale;
    let t: f32;
    unsafe {
        cuda_device::ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t, in("f") hv);
    }
    hv.mul_add(t, hv)
}

/// Read-only 8 B global non-coherent load (`ld.global.nc.u64`) for 4 packed BF16 `inject_w` weights.
#[inline(always)]
unsafe fn hc_down_ld_nc_u64(p: *const u8) -> u64 {
    let v: u64;
    cuda_device::ptx_asm!("ld.global.nc.u64 %0, [%1];", out("=l") v, in("l") p as u64);
    v
}

/// 4-element BF16x4 (packed in `u64`) x FP32x4 dot product for fused `mix_inject_proj`.
#[inline(always)]
fn dot4_bf16_u64_f32(q: u64, x: (f32, f32, f32, f32)) -> f32 {
    let lo = q as u32;
    let hi = (q >> 32) as u32;
    let w0 = f32::from_bits((lo & 0xFFFF) << 16);
    let w1 = f32::from_bits(lo & 0xFFFF_0000);
    let w2 = f32::from_bits((hi & 0xFFFF) << 16);
    let w3 = f32::from_bits(hi & 0xFFFF_0000);
    w0.mul_add(x.0, w1.mul_add(x.1, w2.mul_add(x.2, w3 * x.3)))
}

/// L2-coherent (L1-bypass) scalar f32 load (`ld.global.cg.f32`) for split-K inject reduction.
#[inline(always)]
unsafe fn ld_cg_f32(p: *const f32) -> f32 {
    let v: f32;
    cuda_device::ptx_asm!(
        "ld.global.cg.f32 %0, [%1];",
        out("=f") v,
        in("l") p,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn refuse_unfilled_window() {
    cuda_device::ptx_asm!("trap;");
}

/// GPU-scope release-only 64-bit atomic add (+n): drains prior stores to GPU scope
/// without issuing `CCTL.IVALL` on non-finisher CTAs.
#[inline(always)]
unsafe fn atom_add_release_u64(ctr: *mut u64, n: u64) -> u64 {
    let old: u64;
    cuda_device::ptx_asm!(
        "atom.release.gpu.global.add.u64 %0, [%1], %2;",
        out("=l") old,
        in("l") ctr as *const u64 as u64,
        in("l") n,
        clobber("memory"),
    );
    old
}

/// Read-only 1 B global non-coherent load (`ld.global.nc.u8`) for UE8M0 group scales.
#[inline(always)]
unsafe fn hc_down_ld_nc_u8(p: *const u8) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_hw(w_u32: u32) -> (f32, f32, f32, f32) {
    let (fa, fb, fc, fd): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
        "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
           .reg .b32 %%f2a, %%f2b; \
           mov.b32 {%%hlo, %%hhi}, %4; \
           cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
           cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
           mov.b32 {%%h0, %%h1}, %%f2a; \
           mov.b32 {%%h2, %%h3}, %%f2b; \
           cvt.f32.f16 %0, %%h0; \
           cvt.f32.f16 %1, %%h1; \
           cvt.f32.f16 %2, %%h2; \
           cvt.f32.f16 %3, %%h3; }",
        out("=f") fa,
        out("=f") fb,
        out("=f") fc,
        out("=f") fd,
        in("r") w_u32,
    );
    (fa, fb, fc, fd)
}

/// Raw-`u64` single-row 32-element E4M3 x FP32 unscaled dot product against XOR-swizzled
/// SMEM `x` (`0`-way SMEM bank conflicts; unpacks `(q as u32, (q >> 32) as u32)` at consumption
/// time so `ptxas` never emits premature `LDG.256 -> MOV` scoreboard stalls).
#[inline(always)]
unsafe fn dot32_e4m3_sh_u64(x_base: u32, sx16: u32, w: (u64, u64, u64, u64)) -> f32 {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0 as u32);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step!(1u32, (w.0 >> 32) as u32);
    step!(2u32, w.1 as u32);
    step!(3u32, (w.1 >> 32) as u32);
    step!(4u32, w.2 as u32);
    step!(5u32, (w.2 >> 32) as u32);
    step!(6u32, w.3 as u32);
    step!(7u32, (w.3 >> 32) as u32);
    d_lo + d_hi
}

/// L2-only async 16 B global -> shared copy (`cp.async.cg.shared.global`) to 32-bit `.shared` addr.
#[inline(always)]
unsafe fn hc_down_cp_async16_s(saddr: u32, src: *const u8) {
    cuda_device::ptx_asm!(
        "cp.async.cg.shared.global [%0], [%1], 16;",
        in("r") saddr,
        in("l") src as u64,
        clobber("memory"),
    );
}

/// L2-coherent (L1-bypass) 16 B global vector load (`ld.global.cg.v4.f32`) for cross-CTA
/// split-K partial reduction.
#[inline(always)]
unsafe fn ld_cg_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
        "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p,
        clobber("memory"),
    );
    (a, b, c, d)
}

#[inline(always)]
unsafe fn shfl_idx_f32(v: f32, src_lane: u32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=f") out,
        in("f") v,
        in("r") src_lane,
    );
    out
}

// ===========================================================================
// Decode M = 1 Fast 4-Slab LDG.256 MXFP8 Pipe (`32` x 8-lane sub-warps)
// ===========================================================================
const SLAB_CTAS: u32 = 94;
const BLKS_PER_ROW: u32 = 10;
const BLKS_PER_GRP: u32 = 40;
const SLAB_BLKS: u32 = 3200;
/// Bank-0 SMEM `[2608..2616)` (8 f32 warp sums for Decode fused `mix_inject_proj`),
/// strictly disjoint from `sh_x[0..2560)`, `sh_part[2560..2600)`, and `S7_SH_TARGET_WORD[2600..2602)`.
const S7_SH_INJ_RED_WORD: usize = 2608;
const _: () = assert!(
    2560 + 40 <= super::fused::ARENA_WIRED_MAX
        && S7_SH_INJ_RED_WORD + 8 <= super::fused::ARENA_WIRED_MAX,
    "hc_down 4-K-slab SMEM (sh_x[2560] + sh_part[40] + sh_inj_red[8]) must fit ARENA_WIRED_MAX"
);

/// Shared 4-K-slab Warp-0 epilogue:
/// - Lanes `0..n_rows` (`<= 5`) reduce their row's `1..10` block sums from `sh_part[0..35)` into
///   `sh_part[35..40)` in parallel (`0` CTA barriers, `1` `bar.warp.sync`).
/// - When `FUSE_INJ && !head && loc_e < 4`, reduces the 8 warp sums of `inject_w[loc_e] . sh_x`
///   from `sh[2608..2616)` and stores `inj_part[loc_e * 4 + ks4_e]` BEFORE `atom_add_release_u64`.
/// - Lane `0` writes those `4..5` row partials to `A_PART` in strict single-thread program order
///   before incrementing self-resetting word-1 (`+ 1`) counters in `A_CTR`/`A_CTR_HEAD`.
/// - The unique last CTA for group `g_lo`/`g_hi` resets word `+1` to `0` and folds all 4 rows
///   of the group in parallel via 8-lane butterfly (`shuffle_xor 4/2/1`) + SiLU into `A_OUT`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_down_4slab_epilogue<const FUSE_INJ: bool>(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    ks4: u32,
    loc_bx: u32,
    s_loc: u32,
    e_loc: u32,
    head: bool,
    hc_lo_ctr: *mut u64,
) {
    if tid_u < 32 {
        let mut post_args = args_u;
        let mut ks4_e = ks4;
        let mut loc_e = loc_bx;
        let mut s_e = s_loc;
        let mut e_e = e_loc;
        cuda_device::ptx_asm!(
            "",
            inout("+l") post_args,
            inout("+r") ks4_e,
            inout("+r") loc_e,
            inout("+r") s_e,
            inout("+r") e_e,
            clobber("memory"),
        );
        let r_lo = s_e / BLKS_PER_ROW;
        let r_hi = (e_e - 1) / BLKS_PER_ROW;
        let n_rows = r_hi - r_lo + 1;
        let g_lo = r_lo >> 2;
        let g_hi = r_hi >> 2;

        let sh_p = cx.sh_f32(2560);
        if tid_u < n_rows {
            let r = r_lo + tid_u;
            let b_start = if s_e > r * BLKS_PER_ROW {
                s_e
            } else {
                r * BLKS_PER_ROW
            };
            let b_end = if e_e < (r + 1) * BLKS_PER_ROW {
                e_e
            } else {
                (r + 1) * BLKS_PER_ROW
            };
            let mut rsum = 0.0f32;
            let mut bi = b_start;
            while bi < b_end {
                rsum += *sh_p.add((bi - s_e) as usize);
                bi += 1;
            }
            *sh_p.add(35 + tid_u as usize) = rsum;
        }
        let inj_sum = if FUSE_INJ && !head && loc_e < 4 {
            let mut isum = if tid_u < 8 {
                *cx.sh_f32(S7_SH_INJ_RED_WORD + tid_u as usize)
            } else {
                0.0f32
            };
            isum += warp::shuffle_xor_f32(isum, 4);
            isum += warp::shuffle_xor_f32(isum, 2);
            isum += warp::shuffle_xor_f32(isum, 1);
            isum
        } else {
            0.0f32
        };
        cuda_device::ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

        let mut flags_u = 0u32;
        if tid_u == 0 {
            if FUSE_INJ && !head && loc_e < 4 {
                let inj_part = arg_u64(post_args, S_UP_INJ_PART) as *mut f32;
                *inj_part.add(loc_e as usize * 4 + ks4_e as usize) = inj_sum;
            }
            let part = arg_u64(post_args, A_PART) as *mut f32;
            let mut ri = 0u32;
            while ri < n_rows {
                let r = r_lo + ri;
                let bf_r = ((r * BLKS_PER_ROW + 1) * SLAB_CTAS - 1) / SLAB_BLKS;
                let sl_loc = loc_e - bf_r;
                *part.add(r as usize * 8 + ks4_e as usize * 2 + sl_loc as usize) =
                    *sh_p.add(35 + ri as usize);
                ri += 1;
            }

            let ctr = arg_u64(post_args, if head { A_CTR_HEAD } else { A_CTR }) as *mut u64;
            let bf_g0 = ((g_lo * BLKS_PER_GRP + 1) * SLAB_CTAS - 1) / SLAB_BLKS;
            let bl_g0 = (((g_lo + 1) * BLKS_PER_GRP) * SLAB_CTAS - 1) / SLAB_BLKS;
            let ng0 = (bl_g0 - bf_g0 + 1) as u64 * 4;
            let slot0 = ctr.add(g_lo as usize * 16 + 1);
            let o0 = atom_add_release_u64(slot0, 1);
            if o0 == ng0 - 1 {
                cuda_device::ptx_asm!(
                    "st.global.u64 [%0], %1;",
                    in("l") slot0,
                    in("l") 0u64,
                    clobber("memory"),
                );
                flags_u |= 1;
            }
            if g_hi != g_lo {
                let bf_g1 = ((g_hi * BLKS_PER_GRP + 1) * SLAB_CTAS - 1) / SLAB_BLKS;
                let bl_g1 = (((g_hi + 1) * BLKS_PER_GRP) * SLAB_CTAS - 1) / SLAB_BLKS;
                let ng1 = (bl_g1 - bf_g1 + 1) as u64 * 4;
                let slot1 = ctr.add(g_hi as usize * 16 + 1);
                let o1 = atom_add_release_u64(slot1, 1);
                if o1 == ng1 - 1 {
                    cuda_device::ptx_asm!(
                        "st.global.u64 [%0], %1;",
                        in("l") slot1,
                        in("l") 0u64,
                        clobber("memory"),
                    );
                    flags_u |= 2;
                }
            }
        }
        let flags: u32;
        cuda_device::ptx_asm!(
            "shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;",
            out("=r") flags,
            in("r") flags_u,
        );
        if flags != 0 {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let part = arg_u64(post_args, A_PART) as *const f32;
            let half_scale = f32::from_bits(arg_u64(post_args, A_SCALE) as u32) * 0.5f32;
            let out = arg_u64(post_args, A_OUT) as *mut f32;
            let r_sub = tid_u >> 3;
            let w_sub = tid_u & 7;
            let sl_e = w_sub & 1;
            if (flags & 1) != 0 {
                let r = g_lo * 4 + r_sub;
                let bf = ((r * BLKS_PER_ROW + 1) * SLAB_CTAS - 1) / SLAB_BLKS;
                let bl = (((r + 1) * BLKS_PER_ROW) * SLAB_CTAS - 1) / SLAB_BLKS;
                let n_loc = bl - bf + 1;
                let mut acc = if sl_e < n_loc {
                    *part.add(r as usize * 8 + w_sub as usize)
                } else {
                    0.0f32
                };
                acc += warp::shuffle_xor_f32(acc, 4);
                acc += warp::shuffle_xor_f32(acc, 2);
                acc += warp::shuffle_xor_f32(acc, 1);
                let val = if head && !super::fused::MERGE_M4_LANDED {
                    acc
                } else {
                    hc_silu_scaled(acc, half_scale)
                };
                let v1 = shfl_idx_f32(val, 8);
                let v2 = shfl_idx_f32(val, 16);
                let v3 = shfl_idx_f32(val, 24);
                if tid_u == 0 {
                    let o4 = g_lo as usize * 4;
                    *out.add(o4) = val;
                    *out.add(o4 + 1) = v1;
                    *out.add(o4 + 2) = v2;
                    *out.add(o4 + 3) = v3;
                }
            }
            if (flags & 2) != 0 {
                let r = g_hi * 4 + r_sub;
                let bf = ((r * BLKS_PER_ROW + 1) * SLAB_CTAS - 1) / SLAB_BLKS;
                let bl = (((r + 1) * BLKS_PER_ROW) * SLAB_CTAS - 1) / SLAB_BLKS;
                let n_loc = bl - bf + 1;
                let mut acc = if sl_e < n_loc {
                    *part.add(r as usize * 8 + w_sub as usize)
                } else {
                    0.0f32
                };
                acc += warp::shuffle_xor_f32(acc, 4);
                acc += warp::shuffle_xor_f32(acc, 2);
                acc += warp::shuffle_xor_f32(acc, 1);
                let val = if head && !super::fused::MERGE_M4_LANDED {
                    acc
                } else {
                    hc_silu_scaled(acc, half_scale)
                };
                let v1 = shfl_idx_f32(val, 8);
                let v2 = shfl_idx_f32(val, 16);
                let v3 = shfl_idx_f32(val, 24);
                if tid_u == 0 {
                    let o4 = g_hi as usize * 4;
                    *out.add(o4) = val;
                    *out.add(o4 + 1) = v1;
                    *out.add(o4 + 2) = v2;
                    *out.add(o4 + 3) = v3;
                }
            }
            if tid_u == 0 && !hc_lo_ctr.is_null() {
                let n_fin = ((flags & 1) + ((flags >> 1) & 1)) as u64;
                cuda_device::ptx_asm!(
                    "red.release.gpu.global.add.u64 [%0], %1;",
                    in("l") hc_lo_ctr as u64,
                    in("l") n_fin,
                    clobber("memory"),
                );
            }
        }
    }
}

/// Full-8-warp (`32` x 8-lane sub-warps, `0` idle warps) `LDG.256` (`w_ldg_v4_u64`) MXFP8 GEMV
/// + optional Decode fused `mix_inject_proj` (`FUSE_INJ`: 16 CTAs `loc_bx < 4` read `sh_x` directly
/// from SMEM with 0 global `xn` reads and 0 extra CTA barriers).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_down_4slab_mxfp8_gemv_and_epilogue<const FUSE_INJ: bool>(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    tap_u: u32,
    ks4: u32,
    loc_bx: u32,
    s_loc: u32,
    e_loc: u32,
    sh_x_s: u32,
    w0: (u64, u64, u64, u64),
    sc0: u32,
    w1: (u64, u64, u64, u64),
    sc1: u32,
    head: bool,
    hc_lo_ctr: *mut u64,
) {
    let wy = tid_u >> 5;
    let sub8 = tid_u >> 3;
    let sl = tid_u & 7;
    let n_blks = e_loc - s_loc;
    let sh_part = cx.sh_f32(2560);
    let sx16 = sl << 4;

    // Wave 0 (`b0 = s_loc + sub8`, ALL 8/8 warps active, zero branch).
    {
        let kb0 = (s_loc + sub8) % BLKS_PER_ROW;
        let x_base0 = sh_x_s + (kb0 << 10) + (sl << 7);
        let mut acc0 = dot32_e4m3_sh_u64(x_base0, sx16, w0) * f32::from_bits(sc0 << 23);
        acc0 += warp::shuffle_xor_f32(acc0, 4);
        acc0 += warp::shuffle_xor_f32(acc0, 2);
        acc0 += warp::shuffle_xor_f32(acc0, 1);
        if sl == 0 {
            *sh_part.add(sub8 as usize) = acc0;
        }
    }

    // Tail Wave 1 (`b1 = s_loc + 32 + sub8`, warp-uniform `wy == 0`, `2..3` sub-warps).
    if wy == 0 {
        let has_b1 = (32 + sub8) < n_blks;
        let mut acc1 = if has_b1 {
            let kb1 = (s_loc + 32 + sub8) % BLKS_PER_ROW;
            let x_base1 = sh_x_s + (kb1 << 10) + (sl << 7);
            dot32_e4m3_sh_u64(x_base1, sx16, w1) * f32::from_bits(sc1 << 23)
        } else {
            0.0f32
        };
        acc1 += warp::shuffle_xor_f32(acc1, 4);
        acc1 += warp::shuffle_xor_f32(acc1, 2);
        acc1 += warp::shuffle_xor_f32(acc1, 1);
        if has_b1 && sl == 0 {
            *sh_part.add((32 + sub8) as usize) = acc1;
        }
    }

    // Fused `mix_inject_proj` (`FUSE_INJ` Decode S7-F6): all 256 threads of `loc_bx < 4`
    // (16 CTAs = 4 slabs x 4 inject rows) dot `inject_w[loc_bx, ks4*2560..+2560]` directly against
    // XOR-swizzled SMEM `sh_x` (`w0/w1` are dead; zero global `xn` reads; zero extra barriers).
    if FUSE_INJ && !head && loc_bx < 4 {
        let mut inj_args = args_u;
        let mut inj_tid = tid_u;
        let mut inj_tap = tap_u;
        let mut inj_ks4 = ks4;
        let mut inj_loc = loc_bx;
        let mut inj_shx = sh_x_s;
        cuda_device::ptx_asm!(
            "",
            inout("+l") inj_args,
            inout("+r") inj_tid,
            inout("+r") inj_tap,
            inout("+r") inj_ks4,
            inout("+r") inj_loc,
            inout("+r") inj_shx,
            clobber("memory"),
        );
        let inj_w = (*(arg_u64(inj_args, S_UP_INJW) as *const u64).add(inj_tap as usize)
            as *const u8)
            .add((inj_loc as usize * 10240 + inj_ks4 as usize * 2560) * 2);
        let swz0 = inj_tid ^ ((inj_tid >> 3) & 7);
        let s_base = inj_shx + (swz0 << 4);
        let i0 = (inj_tid * 4) as usize;
        let x0 = super::lds_v4_f32_s(s_base);
        let x1 = super::lds_v4_f32_s(s_base + 4096);
        let mut acc = dot4_bf16_u64_f32(hc_down_ld_nc_u64(inj_w.add(i0 * 2)), x0)
            + dot4_bf16_u64_f32(hc_down_ld_nc_u64(inj_w.add((i0 + 1024) * 2)), x1);
        if inj_tid < 128 {
            let x2 = super::lds_v4_f32_s(s_base + 8192);
            acc += dot4_bf16_u64_f32(hc_down_ld_nc_u64(inj_w.add((i0 + 2048) * 2)), x2);
        }
        let wsum = warp::reduce_sum_f32(acc);
        if (inj_tid & 31) == 0 {
            *cx.sh_f32(S7_SH_INJ_RED_WORD + (inj_tid >> 5) as usize) = wsum;
        }
    }

    thread::sync_threads();
    hc_down_4slab_epilogue::<FUSE_INJ>(
        cx, args_u, tid_u, ks4, loc_bx, s_loc, e_loc, head, hc_lo_ctr,
    );
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if l > HEAD_TAP {
        refuse_unfilled_window();
    }
    let head = l == HEAD_TAP;
    let down_ptrs = cx.ap::<u64>(A_DOWN) as *const u64;
    let down_s_ptrs = cx.ap::<u64>(A_DOWN_S) as *const u64;
    let w_chk = if down_ptrs.is_null() {
        core::ptr::null()
    } else {
        *down_ptrs.add(l as usize) as *const u8
    };
    let sc_chk = if down_s_ptrs.is_null() {
        core::ptr::null()
    } else {
        *down_s_ptrs.add(l as usize) as *const u8
    };
    let x_u = cx.a64(A_X);
    let m = cx.a64(A_M) as i32;
    let kk = cx.a64(A_K) as usize;
    let ctr_u = cx.a64(if head { A_CTR_HEAD } else { A_CTR });
    if FUSED_CTAS != 376
        || m != 320
        || kk != 10240
        || w_chk.is_null()
        || sc_chk.is_null()
        || ((w_chk as usize) & 31) != 0
        || x_u == 0
        || (x_u & 15) != 0
        || cx.a64(A_PART) == 0
        || cx.a64(A_OUT) == 0
        || ctr_u == 0
    {
        refuse_unfilled_window();
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        clobber("memory"),
    );

    let ks4 = bx_u / SLAB_CTAS;
    let loc_bx = bx_u - ks4 * SLAB_CTAS;
    let s_loc = (loc_bx * SLAB_BLKS) / SLAB_CTAS;
    let e_loc = ((loc_bx + 1) * SLAB_BLKS) / SLAB_CTAS;
    let n_blks = e_loc - s_loc;
    let sub8 = tid_u >> 3;
    let sl = tid_u & 7;

    let w_slab = w_chk.add(ks4 as usize * 2560);
    let s_slab = sc_chk.add(ks4 as usize * 80);
    let b0 = s_loc + sub8;
    let r0 = b0 / BLKS_PER_ROW;
    let kb0 = b0 - r0 * BLKS_PER_ROW;
    let w0 = super::w_ldg_v4_u64(
        w_slab.add(r0 as usize * 10240 + (kb0 * 256) as usize + (sl * 32) as usize) as *const u32,
    );
    let sc0 = hc_down_ld_nc_u8(s_slab.add(r0 as usize * 320 + (kb0 * 8 + sl) as usize));
    let (w1, sc1) = if (32 + sub8) < n_blks {
        let b1 = s_loc + 32 + sub8;
        let r1 = b1 / BLKS_PER_ROW;
        let kb1 = b1 - r1 * BLKS_PER_ROW;
        (
            super::w_ldg_v4_u64(
                w_slab.add(r1 as usize * 10240 + (kb1 * 256) as usize + (sl * 32) as usize)
                    as *const u32,
            ),
            hc_down_ld_nc_u8(s_slab.add(r1 as usize * 320 + (kb1 * 8 + sl) as usize)),
        )
    } else {
        ((0u64, 0u64, 0u64, 0u64), 0x7Fu32)
    };

    // Stage `A_X[ks4*2560 .. +2560]` into XOR-swizzled `sh_x` while `w0, w1` are in flight.
    let sh_x_s = cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    {
        let x_slab = (arg_u64(args_u, A_X) as *const f32).add(ks4 as usize * 2560);
        let i0 = (tid_u * 4) as usize;
        let i1 = i0 + 1024;
        let i2 = i1 + 1024;
        let swz0 = tid_u ^ ((tid_u >> 3) & 7);
        let s_base = sh_x_s + (swz0 << 4);
        let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(x_slab.add(i0));
        let (b0v, b1v, b2v, b3v) = super::tc_ld_l1el_v4_f32(x_slab.add(i1));
        super::sts_v4_f32_s(s_base, a0, a1, a2, a3);
        super::sts_v4_f32_s(s_base + 4096, b0v, b1v, b2v, b3v);
        if i2 + 3 < 2560 {
            let (c0, c1, c2, c3) = super::tc_ld_l1el_v4_f32(x_slab.add(i2));
            super::sts_v4_f32_s(s_base + 8192, c0, c1, c2, c3);
        }
    }
    thread::sync_threads();

    hc_down_4slab_mxfp8_gemv_and_epilogue::<false>(
        cx,
        args_u,
        tid_u,
        tap_u,
        ks4,
        loc_bx,
        s_loc,
        e_loc,
        sh_x_s,
        w0,
        sc0,
        w1,
        sc1,
        head,
        core::ptr::null_mut(),
    );
}

#[inline(always)]
pub(crate) unsafe fn run_fused_norm_down(cx: &Ctx, tap: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if tap > HEAD_TAP {
        refuse_unfilled_window();
    }
    let head = tap == HEAD_TAP;
    let fold_combine = super::fused::MERGE_M6_LANDED && tap != 0 && tap != 1;
    let norm_ok = super::fused_st_hc_norm::validate_fused_norm_slab(cx, tap, fold_combine);

    let m = cx.a64(A_M) as i32;
    let kk = cx.a64(A_K) as usize;
    let ctr_u = cx.a64(if head { A_CTR_HEAD } else { A_CTR });
    let ctr_head_u = cx.a64(A_CTR_HEAD);
    let bank = cx.ap::<u64>(A_DOWN) as *const u64;
    let bank_s = cx.ap::<u64>(A_DOWN_S) as *const u64;
    let w_chk = if bank.is_null() {
        core::ptr::null()
    } else {
        *bank.add(tap as usize) as *const u8
    };
    let sc_chk = if bank_s.is_null() {
        core::ptr::null()
    } else {
        *bank_s.add(tap as usize) as *const u8
    };
    if !norm_ok
        || FUSED_CTAS != 376
        || m != 320
        || kk != 10240
        || w_chk.is_null()
        || sc_chk.is_null()
        || ((w_chk as usize) & 31) != 0
        || cx.a64(A_PART) == 0
        || cx.a64(A_OUT) == 0
        || ctr_u == 0
    {
        refuse_unfilled_window();
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = tap;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        clobber("memory"),
    );

    let ks4 = bx_u / SLAB_CTAS;
    let loc_bx = bx_u - ks4 * SLAB_CTAS;
    let s_loc = (loc_bx * SLAB_BLKS) / SLAB_CTAS;
    let e_loc = ((loc_bx + 1) * SLAB_BLKS) / SLAB_CTAS;
    let n_blks = e_loc - s_loc;
    let sub8 = tid_u >> 3;
    let sl = tid_u & 7;
    let sh_x_s = cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let slab_ctr_base = if ctr_head_u != 0 { ctr_head_u } else { ctr_u } as *mut u64;
    let slab_ctr = slab_ctr_base.add(ks4 as usize * 16 + 2);

    let w_slab = w_chk.add(ks4 as usize * 2560);
    let s_slab = sc_chk.add(ks4 as usize * 80);
    let b0 = s_loc + sub8;
    let r0 = b0 / BLKS_PER_ROW;
    let kb0 = b0 - r0 * BLKS_PER_ROW;
    let w0 = super::w_ldg_v4_u64(
        w_slab.add(r0 as usize * 10240 + (kb0 * 256) as usize + (sl * 32) as usize) as *const u32,
    );
    let sc0 = hc_down_ld_nc_u8(s_slab.add(r0 as usize * 320 + (kb0 * 8 + sl) as usize));
    let (w1, sc1) = if (32 + sub8) < n_blks {
        let b1 = s_loc + 32 + sub8;
        let r1 = b1 / BLKS_PER_ROW;
        let kb1 = b1 - r1 * BLKS_PER_ROW;
        (
            super::w_ldg_v4_u64(
                w_slab.add(r1 as usize * 10240 + (kb1 * 256) as usize + (sl * 32) as usize)
                    as *const u32,
            ),
            hc_down_ld_nc_u8(s_slab.add(r1 as usize * 320 + (kb1 * 8 + sl) as usize)),
        )
    } else {
        ((0u64, 0u64, 0u64, 0u64), 0x7Fu32)
    };

    super::fused_st_hc_norm::stage_norm_slab_to_shx(
        cx,
        args_u,
        tid_u,
        tap_u,
        ks4,
        loc_bx,
        sh_x_s,
        slab_ctr,
        fold_combine,
    );

    hc_down_4slab_mxfp8_gemv_and_epilogue::<false>(
        cx,
        args_u,
        tid_u,
        tap_u,
        ks4,
        loc_bx,
        s_loc,
        e_loc,
        sh_x_s,
        w0,
        sc0,
        w1,
        sc1,
        head,
        core::ptr::null_mut(),
    );

    if super::fused::MERGE_M5_LANDED && tap == super::fused::HC_FFN_TAP {
        cuda_device::ptx_asm!("", clobber("memory"));
        super::fused_st_ple_gather::run_overlap_at(
            cx,
            super::fused_st_ple_gather::L0_GATHER_FFN_HC_CTA_BASE,
        );
    }
}

/// Unified Stage-7 Zero-VRAM Counter Bank (`d_dense_part + 7_340_032`) offset `+128 B`:
/// never-reset monotonic `hc_lo_ctr: u64` (`S7-F6`, `+80`/tap).
const S7_HC_CTR_OFF_BYTES: u64 = 7_340_032 + 128;
/// Arena word `[2600..2602)` (`8 B` aligned): per-CTA `hc_target: u64`,
/// strictly disjoint from `sh_x[0..2560)`, `sh_part[2560..2600)`, and `hc_up` `[0..460)`.
const S7_SH_TARGET_WORD: usize = 2600;
const _: () = assert!(
    S7_HC_CTR_OFF_BYTES == 7_340_160
        && S7_HC_CTR_OFF_BYTES + 128 <= 8 * 1024 * 1024
        && S7_SH_TARGET_WORD % 2 == 0
        && S7_SH_TARGET_WORD + 2 <= super::fused::ARENA_WIRED_MAX
);

/// Wave-0 MXFP8 weight preload handle carried across a preceding `b_wait!()`:
/// holds raw `4 x u64` (`8` GPRs) from `super::w_ldg_v4_u64` (`LDG.256`).
#[derive(Clone, Copy)]
pub(crate) struct HcDownPreload {
    w0: (u64, u64, u64, u64),
    valid: bool,
}

/// Pre-issues Wave-0 (`w0`, `3.01 MB` grid-wide `LDG.256`, `L1::no_allocate`) native MXFP8
/// weights for `hc_down(tap)` ahead of `b_wait!()`.
#[inline(always)]
pub(crate) unsafe fn preload_dec_w(cx: &Ctx, tap: u32) -> HcDownPreload {
    let empty = HcDownPreload {
        w0: (0, 0, 0, 0),
        valid: false,
    };
    if cx.is_barrier_walk() || tap > HEAD_TAP || FUSED_CTAS != 376 {
        return empty;
    }
    let bank_u = cx.a64(A_DOWN);
    let bank_s = cx.a64(A_DOWN_S);
    if bank_u == 0 || bank_s == 0 {
        return empty;
    }
    if cx.a64(A_M) as i32 != 320 || cx.a64(A_K) as usize != 10240 {
        return empty;
    }
    let w_chk = *(bank_u as *const u64).add(tap as usize) as *const u8;
    if w_chk.is_null() || ((w_chk as usize) & 31) != 0 {
        return empty;
    }
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let ks4 = bx_u / SLAB_CTAS;
    let loc_bx = bx_u - ks4 * SLAB_CTAS;
    let s_loc = (loc_bx * SLAB_BLKS) / SLAB_CTAS;
    let sub8 = tid_u >> 3;
    let sl = tid_u & 7;
    let b0 = s_loc + sub8;
    let r0 = b0 / BLKS_PER_ROW;
    let kb0 = b0 - r0 * BLKS_PER_ROW;
    let ptr = w_chk.add(
        ks4 as usize * 2560 + r0 as usize * 10240 + (kb0 * 256) as usize + (sl * 32) as usize,
    ) as *const u32;
    HcDownPreload {
        w0: super::w_ldg_v4_u64(ptr),
        valid: true,
    }
}

/// Stage-7 fused `[embed | hc_norm] + hc_down + hc_up` (native MXFP8, zero grid barrier between
/// `hc_down` and `hc_up` via `hc_lo_ctr`, consuming optional `HcDownPreload` from `preload_dec_w`).
#[inline(always)]
pub(crate) unsafe fn run_s7_norm_down_up(
    cx: &Ctx,
    tap: u32,
    from_embed: bool,
    preload: Option<HcDownPreload>,
) {
    if cx.is_barrier_walk() {
        return;
    }
    if tap > HEAD_TAP {
        refuse_unfilled_window();
    }
    let head = tap == HEAD_TAP;
    let fold_combine = !from_embed && super::fused::MERGE_M6_LANDED && tap != 0 && tap != 1;
    let norm_ok = super::fused_st_hc_norm::validate_fused_norm_slab(cx, tap, fold_combine);

    let m = cx.a64(A_M) as i32;
    let kk = cx.a64(A_K) as usize;
    let ctr_u = cx.a64(if head { A_CTR_HEAD } else { A_CTR });
    let ctr_head_u = cx.a64(A_CTR_HEAD);
    let bank = cx.ap::<u64>(A_DOWN) as *const u64;
    let bank_s = cx.ap::<u64>(A_DOWN_S) as *const u64;
    let w_chk = if bank.is_null() {
        core::ptr::null()
    } else {
        *bank.add(tap as usize) as *const u8
    };
    let sc_chk = if bank_s.is_null() {
        core::ptr::null()
    } else {
        *bank_s.add(tap as usize) as *const u8
    };
    let bank_inj = cx.ap::<u64>(S_UP_INJW) as *const u64;
    let inj_w_ok = head
        || (!bank_inj.is_null() && {
            let iw = *bank_inj.add(tap as usize);
            iw != 0 && (iw & 7) == 0
        } && cx.a64(S_UP_INJ_PART) != 0
            && (cx.a64(S_UP_INJ_PART) & 15) == 0);
    if !norm_ok
        || !inj_w_ok
        || FUSED_CTAS != 376
        || m != 320
        || kk != 10240
        || w_chk.is_null()
        || sc_chk.is_null()
        || ((w_chk as usize) & 31) != 0
        || cx.a64(A_PART) == 0
        || cx.a64(A_OUT) == 0
        || ctr_u == 0
    {
        refuse_unfilled_window();
    }

    let dp_u = if cx.dt != 0 {
        *(cx.dt as *const u64).add(super::MG_D_DENSE_PART)
    } else {
        0u64
    };
    let hc_lo_ctr_u = if dp_u != 0 {
        dp_u + S7_HC_CTR_OFF_BYTES
    } else {
        let base_u = if ctr_head_u != 0 { ctr_head_u } else { ctr_u };
        base_u + (4 * 16 + 2) * 8
    };
    let hc_lo_ctr = hc_lo_ctr_u as *mut u64;

    if cx.tid == 0 {
        let cur = super::ld_relaxed_gpu_u64(hc_lo_ctr);
        *(cx.sh_f32(S7_SH_TARGET_WORD) as *mut u64) = (cur / 80 + 1) * 80;
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = tap;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        clobber("memory"),
    );

    {
        let ks4 = bx_u / SLAB_CTAS;
        let loc_bx = bx_u - ks4 * SLAB_CTAS;
        let s_loc = (loc_bx * SLAB_BLKS) / SLAB_CTAS;
        let e_loc = ((loc_bx + 1) * SLAB_BLKS) / SLAB_CTAS;
        let n_blks = e_loc - s_loc;
        let sub8 = tid_u >> 3;
        let sl = tid_u & 7;
        let sh_x_s = cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let slab_ctr_base = if ctr_head_u != 0 { ctr_head_u } else { ctr_u } as *mut u64;
        let slab_ctr = slab_ctr_base.add(ks4 as usize * 16 + 2);

        let w_slab = w_chk.add(ks4 as usize * 2560);
        let s_slab = sc_chk.add(ks4 as usize * 80);
        let b0 = s_loc + sub8;
        let r0 = b0 / BLKS_PER_ROW;
        let kb0 = b0 - r0 * BLKS_PER_ROW;
        let w0 = if let Some(pre) = preload {
            if pre.valid {
                pre.w0
            } else {
                super::w_ldg_v4_u64(
                    w_slab.add(r0 as usize * 10240 + (kb0 * 256) as usize + (sl * 32) as usize)
                        as *const u32,
                )
            }
        } else {
            super::w_ldg_v4_u64(
                w_slab.add(r0 as usize * 10240 + (kb0 * 256) as usize + (sl * 32) as usize)
                    as *const u32,
            )
        };
        let sc0 = hc_down_ld_nc_u8(s_slab.add(r0 as usize * 320 + (kb0 * 8 + sl) as usize));
        let (w1, sc1) = if (32 + sub8) < n_blks {
            let b1 = s_loc + 32 + sub8;
            let r1 = b1 / BLKS_PER_ROW;
            let kb1 = b1 - r1 * BLKS_PER_ROW;
            (
                super::w_ldg_v4_u64(
                    w_slab.add(r1 as usize * 10240 + (kb1 * 256) as usize + (sl * 32) as usize)
                        as *const u32,
                ),
                hc_down_ld_nc_u8(s_slab.add(r1 as usize * 320 + (kb1 * 8 + sl) as usize)),
            )
        } else {
            ((0u64, 0u64, 0u64, 0u64), 0x7Fu32)
        };

        if from_embed {
            if !super::fused_st_hc_norm::stage_embed_norm_slab_to_shx(
                cx, args_u, cx.dt, tid_u, ks4, loc_bx, sh_x_s,
            ) {
                return;
            }
        } else {
            super::fused_st_hc_norm::stage_norm_slab_to_shx(
                cx,
                args_u,
                tid_u,
                tap_u,
                ks4,
                loc_bx,
                sh_x_s,
                slab_ctr,
                fold_combine,
            );
        }

        hc_down_4slab_mxfp8_gemv_and_epilogue::<true>(
            cx, args_u, tid_u, tap_u, ks4, loc_bx, s_loc, e_loc, sh_x_s, w0, sc0, w1, sc1, head,
            hc_lo_ctr,
        );
    }

    let mut up_args = args_u;
    let mut up_bx = bx_u;
    let mut up_tid = tid_u;
    let mut up_tap = tap_u;
    let mut up_ctr = hc_lo_ctr_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") up_args,
        inout("+r") up_bx,
        inout("+r") up_tid,
        inout("+r") up_tap,
        inout("+l") up_ctr,
        clobber("memory"),
    );

    super::fused_st_hc_up::run_s7_after_down(
        cx,
        up_args,
        up_bx,
        up_tid,
        up_tap,
        up_ctr as *mut u64,
    );

    if super::fused::MERGE_M5_LANDED && up_tap == super::fused::HC_FFN_TAP {
        cuda_device::ptx_asm!("", clobber("memory"));
        super::fused_st_ple_gather::run_overlap_at(
            cx,
            super::fused_st_ple_gather::L0_GATHER_FFN_HC_CTA_BASE,
        );
    }
}

// ===========================================================================
// Wide-W MXFP8 m16n8k32 (`QMMA.SF`) Tensor Core (`W = 17..=2048`)
// ===========================================================================
const HC_DOWN_TC_BM: usize = 64;
const HC_DOWN_TC_BN: usize = 64;
const HC_DOWN_TC_BK: usize = 128; // 4 MXFP8 groups of 32
const HC_DOWN_TC_A_BYTES: usize = HC_DOWN_TC_BM * HC_DOWN_TC_BK; // 8,192 B
const HC_DOWN_TC_B_BYTES: usize = HC_DOWN_TC_BN * HC_DOWN_TC_BK; // 8,192 B
const HC_DOWN_TC_SFA_BYTES: usize = HC_DOWN_TC_BM * (HC_DOWN_TC_BK / 32); // 256 B
const HC_DOWN_TC_SFB_BYTES: usize = HC_DOWN_TC_BN * (HC_DOWN_TC_BK / 32); // 256 B
const HC_DOWN_TC_SMEM_BYTES: usize =
    HC_DOWN_TC_A_BYTES + HC_DOWN_TC_B_BYTES + HC_DOWN_TC_SFA_BYTES + HC_DOWN_TC_SFB_BYTES; // 16,896 B
const HC_DOWN_TC_EP_WORDS: usize = HC_DOWN_TC_BM * HC_DOWN_TC_BN; // 4,096 f32 = 16,384 B
const _: () = assert!(
    HC_DOWN_TC_SMEM_BYTES == 16_896
        && HC_DOWN_TC_SMEM_BYTES <= super::fused::ARENA_WIRED_MAX * 4
        && HC_DOWN_TC_EP_WORDS + 1 <= super::fused::ARENA_WIRED_MAX
);

/// Native `MXFP8 m16n8k32` (`QMMA.SF`) Tensor Core Wide-`W` (`17..=2048`) `hc_down` +
/// fused `mix_inject_proj`:
/// - `BM=64, BN=64, BK=128` (`16,896 B <= 24,576 B` == `ARENA_WIRED_MAX`), `4x2` warp grid
///   (`16` `QMMA.SF` ops per `bar.sync`, `16` scalar FP32 acc GPRs, `0` spills).
/// - Overlaps `cp.async.cg.16` MXFP8 weight staging (`A_w`) with 256-thread on-the-fly FP32
///   `b.xn` -> E4M3 + UE8M0 quantization (`B_x`, `SFB`) into XOR-swizzled `0`-bank-conflict SMEM.
/// - Fused `mix_inject_proj`: on `tm == 0` tiles, reuses the live FP32 `(x0..x7)` registers to
///   dot all 4 BF16 `inject_w` rows into Bank-1 SMEM `u_ext[0..256)` (`1,024 B <= 24,576 B`),
///   writing `b.inject` directly in the epilogue (`-80 MiB` `b.xn` re-reads per tap at `W=2048`).
/// - Single-wave Stream-K `split_k` (`split_k = 2` -> `320` CTAs @ `W=2048`; `split_k = 4` @ `W=1024`;
///   up to `8` for smaller `W`), fused `tanh.approx.f32` SiLU writing FP32 `b.lo`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn hc_down_mxfp8_wide_tc(
    sh0: *mut f32,
    u_ext: *mut f32,
    args: u64,
    bx_cta: u32,
    tid: u32,
    tap: u32,
    m: u32,
    kk: u32,
    n_rows: u32,
) {
    let mut sh_u = sh0 as u64;
    let mut u_ext_u = u_ext as u64;
    let mut args_u = args;
    let mut bx_u = bx_cta;
    let mut tid_u = tid;
    let mut tap_u = tap;
    let mut m_u = m;
    let mut kk_u = kk;
    let mut nr_u = n_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") sh_u,
        inout("+l") u_ext_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") m_u,
        inout("+r") kk_u,
        inout("+r") nr_u,
        clobber("memory"),
    );

    let w_ptr_chk = *(arg_u64(args_u, P_BASE_DOWN) as *const u64).add(tap_u as usize);
    let s_ptr_chk = *(arg_u64(args_u, P_BASE_DOWN + 1) as *const u64).add(tap_u as usize);
    let x_ptr_chk = arg_u64(args_u, P_BASE_DOWN + 2);
    let out_ptr_chk = arg_u64(args_u, P_BASE_DOWN + 4);
    let xs_raw = arg_u64(args_u, P_BASE_DOWN + 11) as u32;
    let x_stride = if xs_raw != 0 { xs_raw } else { kk_u };
    let os_raw = arg_u64(args_u, P_BASE_DOWN + 12) as u32;
    let out_stride_chk = if os_raw != 0 { os_raw } else { m_u };
    let inj_bank_chk = arg_u64(args_u, P_UP_INJW) as *const u64;
    let inj_w_chk = if inj_bank_chk.is_null() {
        0u64
    } else {
        *inj_bank_chk.add(tap_u as usize)
    };
    if (kk_u & 127) != 0
        || (m_u & 3) != 0
        || (w_ptr_chk & 15) != 0
        || (s_ptr_chk & 3) != 0
        || x_ptr_chk == 0
        || (x_ptr_chk & 15) != 0
        || (x_stride & 3) != 0
        || out_ptr_chk == 0
        || (out_ptr_chk & 15) != 0
        || (out_stride_chk & 3) != 0
        || inj_w_chk == 0
        || (inj_w_chk & 7) != 0
        || arg_u64(args_u, P_UP_INJ_OUT) == 0
    {
        refuse_unfilled_window();
    }

    let sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_u as *const u8);
    let u_ext_s = cuda_device::shared::cvta_generic_to_shared_u32(u_ext_u as *const u8);
    let a_sh_s = sh_s;
    let b_sh_s = sh_s + HC_DOWN_TC_A_BYTES as u32;
    let sfa_sh_s = b_sh_s + HC_DOWN_TC_B_BYTES as u32;
    let sfb_sh_s = sfa_sh_s + HC_DOWN_TC_SFA_BYTES as u32;

    let warp_id = tid_u >> 5;
    let lane = tid_u & 31;
    let warp_m = warp_id >> 1; // 0..4
    let warp_n = warp_id & 1; // 0..2
    let a_mat = lane >> 3;
    let a_row = warp_m * 16 + (lane & 7) + ((a_mat & 1) << 3);
    let a_half = a_mat >> 1;
    let b_mat = (lane >> 3) & 1;
    let b_lane_r = lane & 7;
    let sfa_lo = ((lane & 1) << 3) | (lane >> 2);
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let b_sf_lane = lane >> 2;

    let k_steps = kk_u / HC_DOWN_TC_BK as u32;
    let kk_groups = kk_u >> 5;
    let tm_tot = m_u.div_ceil(HC_DOWN_TC_BM as u32);
    let tn_tot = nr_u.div_ceil(HC_DOWN_TC_BN as u32);
    let n_out_tiles = tm_tot * tn_tot;

    let split_k: u32 = {
        let part_u = arg_u64(args_u, P_BASE_DOWN + 3);
        let ctr_u = arg_u64(args_u, P_BASE_DOWN + 5);
        let part_cap = arg_u64(args_u, P_BASE_DOWN + 14);
        if part_u != 0
            && ctr_u != 0
            && (part_u & 15) == 0
            && n_out_tiles > 0
            && n_out_tiles <= 80 * 13
            && k_steps >= 2
        {
            let sk_grid = (FUSED_CTAS as u32) / n_out_tiles;
            let per_sk_words =
                n_out_tiles as u64 * HC_DOWN_TC_EP_WORDS as u64 + tn_tot as u64 * 256;
            let sk_part = (part_cap / per_sk_words) as u32;
            let mut sk = if sk_grid < sk_part { sk_grid } else { sk_part };
            if sk > 8 {
                sk = 8;
            }
            if sk > k_steps {
                sk = k_steps;
            }
            if sk < 1 { 1 } else { sk }
        } else {
            1
        }
    };
    let n_work = n_out_tiles * split_k;

    let mut vb = bx_u;
    while vb < n_work {
        let mut sp = 0u32;
        let mut tile_id = vb;
        while tile_id >= n_out_tiles {
            tile_id -= n_out_tiles;
            sp += 1;
        }
        let (tm, tn) =
            super::fused_st_gdn_multi::swizzle_tile_along_m::<2>(tile_id, tm_tot, tn_tot);
        let m0 = tm * HC_DOWN_TC_BM as u32;
        let n0 = tn * HC_DOWN_TC_BN as u32;
        if m0 >= m_u || n0 >= nr_u {
            vb += FUSED_CTAS as u32;
            continue;
        }
        let n_rem = if nr_u - n0 < 64 { nr_u - n0 } else { 64 };
        let (k_begin, k_end) = if split_k == 1 {
            (0u32, k_steps)
        } else {
            ((sp * k_steps) / split_k, ((sp + 1) * k_steps) / split_k)
        };

        let (mut c0_0, mut c0_1, mut c0_2, mut c0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c1_0, mut c1_1, mut c1_2, mut c1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c2_0, mut c2_1, mut c2_2, mut c2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c3_0, mut c3_1, mut c3_2, mut c3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut ki = k_begin;
        while ki < k_end {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") ki,
            );
            let k_base = ki << 7;
            {
                let w_mx =
                    *(arg_u64(args_u, P_BASE_DOWN) as *const u64).add(tap_u as usize) as *const u8;
                let w_sc = *(arg_u64(args_u, P_BASE_DOWN + 1) as *const u64).add(tap_u as usize)
                    as *const u8;
                let x_f32 = arg_u64(args_u, P_BASE_DOWN + 2) as *const f32;

                // 1. Async L2-cached stage of A_w [64, 128] E4M3 (2 x 16B / thread, XOR-swizzled).
                let mut vi = 0u32;
                while vi < 2 {
                    let vec = vi * 256 + tid_u;
                    let r = vec >> 3;
                    let v = vec & 7;
                    let swiz = v ^ (r & 7);
                    let dst_s = a_sh_s + r * 128 + swiz * 16;
                    let row = m0 + r;
                    if row < m_u {
                        let src =
                            w_mx.add((row as usize) * (kk_u as usize) + (k_base + v * 16) as usize);
                        hc_down_cp_async16_s(dst_s, src);
                    } else {
                        super::sts_v4_u32_s(dst_s, 0, 0, 0, 0);
                    }
                    vi += 1;
                }
                cuda_device::ptx_asm!("cp.async.commit_group;", clobber("memory"));

                // 2. Stage SFA [64, 4] UE8M0 scales (4 B aligned).
                if tid_u < 64 {
                    let row = m0 + tid_u;
                    let sc4 = if row < m_u {
                        let sp_ptr = w_sc
                            .add((row as usize) * (kk_groups as usize) + (k_base >> 5) as usize);
                        super::tc_ld_nc_u32(sp_ptr as *const u32)
                    } else {
                        0x7F7F_7F7F
                    };
                    super::tc_sts_u32_s(sfa_sh_s + tid_u * 4, sc4);
                }

                // 3. On-the-fly FP32 b.xn -> E4M3 + UE8M0 quantization into B_x / SFB SMEM
                //    + fused `mix_inject_proj` (`tm == 0` dots all 4 BF16 `inject_w` rows
                //    against live `(x0..x7)` registers into Bank-1 SMEM `u_ext[0..256)`).
                let q = lane & 3;
                let mut it = 0u32;
                while it < 4 {
                    let grp_idx = it * 64 + warp_id * 8 + (lane >> 2);
                    let tok = grp_idx >> 2;
                    let g = grp_idx & 3;
                    let active = tok < n_rem;
                    let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                        let xp = x_f32.add(
                            ((n0 + tok) as usize) * (x_stride as usize)
                                + (k_base + (g << 5) + (q << 2)) as usize,
                        );
                        let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(xp);
                        let (a4, a5, a6, a7) = super::tc_ld_l1el_v4_f32(xp.add(16));
                        (a0, a1, a2, a3, a4, a5, a6, a7)
                    } else {
                        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
                    };
                    if tm == 0 {
                        let inj_w = *(arg_u64(args_u, P_UP_INJW) as *const u64).add(tap_u as usize)
                            as *const u8;
                        let w_row_bytes = (kk_u as usize) * 2;
                        let k_off = (k_base + (g << 5) + (q << 2)) as usize;
                        let mut r_inj = 0u32;
                        while r_inj < 4 {
                            cuda_device::ptx_asm!(
                                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                                inout("+r") r_inj,
                            );
                            let wp = inj_w.add((r_inj as usize) * w_row_bytes + k_off * 2);
                            let mut s = if active {
                                dot4_bf16_u64_f32(hc_down_ld_nc_u64(wp), (x0, x1, x2, x3))
                                    + dot4_bf16_u64_f32(
                                        hc_down_ld_nc_u64(wp.add(32)),
                                        (x4, x5, x6, x7),
                                    )
                            } else {
                                0.0f32
                            };
                            s += warp::shuffle_xor_f32(s, 1);
                            s += warp::shuffle_xor_f32(s, 2);
                            s += warp::shuffle_xor_f32(s, 4);
                            s += warp::shuffle_xor_f32(s, 8);
                            if (lane & 15) == 0 && active {
                                let s_off = u_ext_s + ((tok * 4 + r_inj) << 2);
                                let prev = if ki == k_begin {
                                    0.0f32
                                } else {
                                    super::tc_lds_f32_s(s_off)
                                };
                                super::tc_sts_f32_s(s_off, prev + s);
                            }
                            r_inj += 1;
                        }
                    }
                    let mut amax = 0.0f32;
                    amax = super::finite_abs_max(amax, x0);
                    amax = super::finite_abs_max(amax, x1);
                    amax = super::finite_abs_max(amax, x2);
                    amax = super::finite_abs_max(amax, x3);
                    amax = super::finite_abs_max(amax, x4);
                    amax = super::finite_abs_max(amax, x5);
                    amax = super::finite_abs_max(amax, x6);
                    amax = super::finite_abs_max(amax, x7);
                    let sh1 = warp::shuffle_xor_f32(amax, 1);
                    if sh1 > amax {
                        amax = sh1;
                    }
                    let sh2 = warp::shuffle_xor_f32(amax, 2);
                    if sh2 > amax {
                        amax = sh2;
                    }
                    let (b0, b1, sb) = if active {
                        let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                        let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                        let p0 = (super::prompt_mma::pm_cvt_e4m3x2(
                            super::scale_finite(x0, qsc),
                            super::scale_finite(x1, qsc),
                        ) as u32)
                            | ((super::prompt_mma::pm_cvt_e4m3x2(
                                super::scale_finite(x2, qsc),
                                super::scale_finite(x3, qsc),
                            ) as u32)
                                << 16);
                        let p1 = (super::prompt_mma::pm_cvt_e4m3x2(
                            super::scale_finite(x4, qsc),
                            super::scale_finite(x5, qsc),
                        ) as u32)
                            | ((super::prompt_mma::pm_cvt_e4m3x2(
                                super::scale_finite(x6, qsc),
                                super::scale_finite(x7, qsc),
                            ) as u32)
                                << 16);
                        (p0, p1, sb)
                    } else {
                        (0u32, 0u32, 0x7Fu8)
                    };
                    let v0 = (g * 2) ^ (tok & 7);
                    let v1 = (g * 2 + 1) ^ (tok & 7);
                    super::tc_sts_u32_s(b_sh_s + tok * 128 + v0 * 16 + q * 4, b0);
                    super::tc_sts_u32_s(b_sh_s + tok * 128 + v1 * 16 + q * 4, b1);
                    if q == 0 {
                        super::tc_sts_u8_s(sfb_sh_s + tok * 4 + g, sb);
                    }
                    it += 1;
                }
                cuda_device::ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let sc4_lo = super::tc_lds_u32_s(sfa_sh_s + (warp_m * 16 + sfa_lo) * 4);
            let sc4_hi = super::tc_lds_u32_s(sfa_sh_s + (warp_m * 16 + sfa_hi) * 4);
            let sfb4_0 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + b_sf_lane) * 4);
            let sfb4_1 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 8 + b_sf_lane) * 4);
            let sfb4_2 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 16 + b_sf_lane) * 4);
            let sfb4_3 = super::tc_lds_u32_s(sfb_sh_s + (warp_n * 32 + 24 + b_sf_lane) * 4);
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
                let sh = k_step * 8;
                let sfa = ((sc4_lo >> sh) & 0xFF) | (((sc4_hi >> sh) & 0xFF) << 8);
                macro_rules! mx_nt_down {
                    ($nt:expr, $sfb4:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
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
                        let sfb = ($sfb4 >> sh) & 0xFF;
                        super::mma_m16n8k32_e4m3(
                            &mut $d0, &mut $d1, &mut $d2, &mut $d3, a0, a1, a2, a3, b0, b1, sfa,
                            sfb,
                        );
                    }};
                }
                mx_nt_down!(0, sfb4_0, c0_0, c0_1, c0_2, c0_3);
                mx_nt_down!(1, sfb4_1, c1_0, c1_1, c1_2, c1_3);
                mx_nt_down!(2, sfb4_2, c2_0, c2_1, c2_2, c2_3);
                mx_nt_down!(3, sfb4_3, c3_0, c3_1, c3_2, c3_3);
                k_step += 1;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            ki += 1;
        }

        // Transpose-stage [64 tok][64 row] into sh_ep (16,384 B <= 24,576 B) for coalesced 128-bit IO.
        let sh_ep = sh_u as *mut f32;
        let mut st_tid = tid_u;
        cuda_device::ptx_asm!("", inout("+r") st_tid);
        let wid_s = st_tid >> 5;
        let lane_s = st_tid & 31;
        let wm0_s = (wid_s >> 1) * 16;
        let wn0_s = (wid_s & 1) * 32;
        let rr_s = lane_s >> 2;
        let cc_s = (lane_s & 3) * 2;
        if split_k == 1 {
            let half_scale = f32::from_bits(arg_u64(args_u, P_BASE_DOWN + 9) as u32) * 0.5f32;
            macro_rules! stage_silu_quad {
                ($n_off:expr, $v0:ident, $v1:ident, $v2:ident, $v3:ident) => {{
                    let mr0 = wm0_s + rr_s;
                    let mr1 = mr0 + 8;
                    let tr0 = wn0_s + ($n_off) + cc_s;
                    let tr1 = tr0 + 1;
                    *sh_ep.add((tr0 * 64 + mr0) as usize) = hc_silu_scaled($v0, half_scale);
                    *sh_ep.add((tr1 * 64 + mr0) as usize) = hc_silu_scaled($v1, half_scale);
                    *sh_ep.add((tr0 * 64 + mr1) as usize) = hc_silu_scaled($v2, half_scale);
                    *sh_ep.add((tr1 * 64 + mr1) as usize) = hc_silu_scaled($v3, half_scale);
                }};
            }
            stage_silu_quad!(0, c0_0, c0_1, c0_2, c0_3);
            stage_silu_quad!(8, c1_0, c1_1, c1_2, c1_3);
            stage_silu_quad!(16, c2_0, c2_1, c2_2, c2_3);
            stage_silu_quad!(24, c3_0, c3_1, c3_2, c3_3);
            cuda_device::ptx_asm!("bar.sync 0, 256;");

            let mut ep_args = args_u;
            let mut ep_tid = tid_u;
            cuda_device::ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_tid,
                clobber("memory"),
            );
            let out_f32 = arg_u64(ep_args, P_BASE_DOWN + 4) as *mut f32;
            let out_stride_raw = arg_u64(ep_args, P_BASE_DOWN + 12) as u32;
            let out_stride = if out_stride_raw != 0 {
                out_stride_raw
            } else {
                m_u
            };
            let sh_ep_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ep as *const u8);
            let mut q = 0u32;
            while q < 4 {
                let ep_idx = (q * 256 + ep_tid) * 4;
                let t_loc = ep_idx >> 6;
                let r_loc = ep_idx & 63;
                let tok = n0 + t_loc;
                if tok < nr_u && m0 + r_loc + 3 < m_u {
                    let (e0, e1, e2, e3) = super::lds_v4_f32_s(sh_ep_s + ep_idx * 4);
                    super::st_v4_f32(
                        out_f32.add((tok * out_stride + m0 + r_loc) as usize),
                        e0,
                        e1,
                        e2,
                        e3,
                    );
                }
                q += 1;
            }
            if tm == 0 {
                let tok_i = ep_tid >> 2;
                let r_i = ep_tid & 3;
                if n0 + tok_i < nr_u {
                    let inject_out = arg_u64(ep_args, P_UP_INJ_OUT) as *mut f32;
                    let io_raw = arg_u64(ep_args, P_UP_INJ_OUT_STRIDE) as u32;
                    let io_stride = if io_raw != 0 { io_raw } else { 4 };
                    let v = super::tc_lds_f32_s(u_ext_s + ep_tid * 4);
                    *inject_out.add(((n0 + tok_i) * io_stride + r_i) as usize) = v;
                }
            }
        } else {
            macro_rules! stage_raw_quad {
                ($n_off:expr, $v0:ident, $v1:ident, $v2:ident, $v3:ident) => {{
                    let mr0 = wm0_s + rr_s;
                    let mr1 = mr0 + 8;
                    let tr0 = wn0_s + ($n_off) + cc_s;
                    let tr1 = tr0 + 1;
                    *sh_ep.add((tr0 * 64 + mr0) as usize) = $v0;
                    *sh_ep.add((tr1 * 64 + mr0) as usize) = $v1;
                    *sh_ep.add((tr0 * 64 + mr1) as usize) = $v2;
                    *sh_ep.add((tr1 * 64 + mr1) as usize) = $v3;
                }};
            }
            stage_raw_quad!(0, c0_0, c0_1, c0_2, c0_3);
            stage_raw_quad!(8, c1_0, c1_1, c1_2, c1_3);
            stage_raw_quad!(16, c2_0, c2_1, c2_2, c2_3);
            stage_raw_quad!(24, c3_0, c3_1, c3_2, c3_3);
            cuda_device::ptx_asm!("bar.sync 0, 256;");

            let mut ep_args = args_u;
            let mut ep_tid = tid_u;
            cuda_device::ptx_asm!(
                "",
                inout("+l") ep_args,
                inout("+r") ep_tid,
                clobber("memory"),
            );
            let part = arg_u64(ep_args, P_BASE_DOWN + 3) as *mut f32;
            let part_base = part.add(((tile_id * split_k + sp) as usize) * HC_DOWN_TC_EP_WORDS);
            let sh_ep_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ep as *const u8);
            let mut q = 0u32;
            while q < 4 {
                let ep_idx = (q * 256 + ep_tid) * 4;
                let (p0, p1, p2, p3) = super::lds_v4_f32_s(sh_ep_s + ep_idx * 4);
                super::st_v4_f32(part_base.add(ep_idx as usize), p0, p1, p2, p3);
                q += 1;
            }
            if tm == 0 {
                let inj_part_off = (n_out_tiles * split_k) as usize * HC_DOWN_TC_EP_WORDS
                    + ((tn * split_k + sp) as usize) * 256;
                *part.add(inj_part_off + ep_tid as usize) =
                    super::tc_lds_f32_s(u_ext_s + ep_tid * 4);
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;");

            let sh_flag = (sh_u as *mut u32).add(HC_DOWN_TC_EP_WORDS);
            if ep_tid == 0 {
                let ctr = arg_u64(ep_args, P_BASE_DOWN + 5) as *mut u64;
                let ctr_off = (tile_id % 80) * 16 + 3 + (tile_id / 80);
                let slot = ctr.add(ctr_off as usize);
                let o = atom_add_release_u64(slot, 1);
                if o == (split_k - 1) as u64 {
                    cuda_device::ptx_asm!(
                        "fence.acquire.gpu;\n\tst.global.u64 [%0], %1;",
                        in("l") slot,
                        in("l") 0u64,
                        clobber("memory"),
                    );
                    *sh_flag = 1;
                } else {
                    *sh_flag = 0;
                }
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;");

            if *(sh_flag as *const u32) != 0 {
                cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                let out_f32 = arg_u64(ep_args, P_BASE_DOWN + 4) as *mut f32;
                let out_stride_raw = arg_u64(ep_args, P_BASE_DOWN + 12) as u32;
                let out_stride = if out_stride_raw != 0 {
                    out_stride_raw
                } else {
                    m_u
                };
                let half_scale = f32::from_bits(arg_u64(ep_args, P_BASE_DOWN + 9) as u32) * 0.5f32;
                let tile_part =
                    (part as *const f32).add(((tile_id * split_k) as usize) * HC_DOWN_TC_EP_WORDS);
                let mut q = 0u32;
                while q < 4 {
                    let ep_idx = (q * 256 + ep_tid) * 4;
                    let t_loc = ep_idx >> 6;
                    let r_loc = ep_idx & 63;
                    let tok = n0 + t_loc;
                    if tok < nr_u && m0 + r_loc + 3 < m_u {
                        let mut a0 = 0.0f32;
                        let mut a1 = 0.0f32;
                        let mut a2 = 0.0f32;
                        let mut a3 = 0.0f32;
                        let mut s = 0u32;
                        while s < split_k {
                            let (v0, v1, v2, v3) = ld_cg_v4_f32(
                                tile_part
                                    .add((s as usize) * HC_DOWN_TC_EP_WORDS + ep_idx as usize),
                            );
                            a0 += v0;
                            a1 += v1;
                            a2 += v2;
                            a3 += v3;
                            s += 1;
                        }
                        super::st_v4_f32(
                            out_f32.add((tok * out_stride + m0 + r_loc) as usize),
                            hc_silu_scaled(a0, half_scale),
                            hc_silu_scaled(a1, half_scale),
                            hc_silu_scaled(a2, half_scale),
                            hc_silu_scaled(a3, half_scale),
                        );
                    }
                    q += 1;
                }
                if tm == 0 {
                    let tok_i = ep_tid >> 2;
                    let r_i = ep_tid & 3;
                    if n0 + tok_i < nr_u {
                        let inj_tile_part = (part as *const f32).add(
                            (n_out_tiles * split_k) as usize * HC_DOWN_TC_EP_WORDS
                                + ((tn * split_k) as usize) * 256,
                        );
                        let mut acc_i = 0.0f32;
                        let mut s = 0u32;
                        while s < split_k {
                            acc_i += ld_cg_f32(inj_tile_part.add((s as usize) * 256 + ep_tid as usize));
                            s += 1;
                        }
                        let inject_out = arg_u64(ep_args, P_UP_INJ_OUT) as *mut f32;
                        let io_raw = arg_u64(ep_args, P_UP_INJ_OUT_STRIDE) as u32;
                        let io_stride = if io_raw != 0 { io_raw } else { 4 };
                        *inject_out.add(((n0 + tok_i) * io_stride + r_i) as usize) = acc_i;
                    }
                }
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;");
        vb += FUSED_CTAS as u32;
    }
}

// ===========================================================================
// Native MXFP8 Pointer Bank + Verify / Batch / Narrow (`M <= 16`) TC
// ===========================================================================
const _: () = assert!(
    80 / 19 == 4
        && 80u32.div_ceil(18) == 5
        && 10 * 8 == 80
        && 32 * 256 + 8 * 32 <= super::fused::SH_VERIFY_EXT_F32 * 4
);

/// Resolves native MXFP8 HC-down `(weight, scale)` pointers directly from `P_HC_DOWN+0/+1`
/// (layer taps `0..96`) or `S_HC_DOWN` `A_DOWN`/`A_DOWN_S` (head tap `96` or fallback).
#[inline(always)]
pub(crate) unsafe fn hc_down_mx_ptrs(args: u64, tap: u32) -> (*const u8, *const u8) {
    if tap > HEAD_TAP {
        return (core::ptr::null(), core::ptr::null());
    }
    let (wb_u, sb_u) = if tap < HEAD_TAP {
        let pw = arg_u64(args, P_BASE_DOWN);
        let ps = arg_u64(args, P_BASE_DOWN + 1);
        if pw != 0 && ps != 0 {
            (pw, ps)
        } else {
            (arg_u64(args, A_DOWN), arg_u64(args, A_DOWN_S))
        }
    } else {
        (arg_u64(args, A_DOWN), arg_u64(args, A_DOWN_S))
    };
    if wb_u == 0 || sb_u == 0 {
        return (core::ptr::null(), core::ptr::null());
    }
    let dw = *(wb_u as *const u64).add(tap as usize);
    let ds = *(sb_u as *const u64).add(tap as usize);
    if dw == 0 || ds == 0 || (dw & 31) != 0 || (ds & 3) != 0 {
        return (core::ptr::null(), core::ptr::null());
    }
    (dw as *const u8, ds as *const u8)
}

/// Maps CTA `bx_u` to `(mt, loc, n_cta, c_start, c_end)` across `20` `m16` tiles x `80` `k128`
/// MXFP8 chunks (`K = 10240`) with SM-pair co-resident `loc` sharing:
/// - `!HEAD`: `c_len = c_end - c_start in {4, 5}` -> ONE single wave (`wy < c_len`).
/// - `HEAD`:  `bx_u < 200`, `n_cta = 10`, `c_len == 8` -> ONE single wave (`wy < 8`).
#[inline(always)]
pub(crate) fn hc_down_tc_map_cta_mx<const HEAD: bool>(bx_u: u32) -> (u32, u32, u32, u32, u32) {
    let sm = bx_u >> 1;
    let slot = bx_u & 1;
    if HEAD {
        let mp = sm / 10;
        let loc = sm - mp * 10;
        let mt = (mp << 1) | slot;
        let c_start = loc * 8;
        (mt, loc, 10u32, c_start, c_start + 8)
    } else {
        let (mp, loc, n_cta) = if sm < 152 {
            (sm / 19, sm % 19, 19u32)
        } else {
            let rem = sm - 152;
            (8 + rem / 18, rem % 18, 18u32)
        };
        let mt = (mp << 1) | slot;
        let c_start = (loc * 80) / n_cta;
        let c_end = ((loc + 1) * 80) / n_cta;
        (mt, loc, n_cta, c_start, c_end)
    }
}

/// SM-spread 200-CTA (`20 mt x 10 loc`, `c_len = 8` exact = 8/8 warps active) Verify HC Down mapper.
/// Places 1 `hc_down` CTA on every SM (`slot == 0`, `h_idx = sm in 0..188`) plus 12 evenly spaced
/// slot-1 CTAs (`sm < 180 && sm % 15 == 0`, `h_idx = 188 + sm / 15 in 188..200`), freeing 176
/// slot-1 CTAs (one per SM on 176/188 SMs) to enter `hc_up`, pre-issue `hc_up` weights, and run
/// `inject` concurrently on the same SM while slot-0 runs `hc_down`.
#[inline(always)]
pub(crate) const fn hc_down_tc_map_cta_mx_s7c(bx_u: u32) -> (bool, u32, u32, u32, u32, u32) {
    let sm = bx_u >> 1;
    let slot = bx_u & 1;
    let (active, h_idx) = if slot == 0 {
        (sm < 188, sm)
    } else if sm < 180 && sm % 15 == 0 {
        (true, 188 + sm / 15)
    } else {
        (false, 0)
    };
    if !active {
        return (false, 0, 0, 10, 0, 0);
    }
    let mt = h_idx / 10;
    let loc = h_idx - mt * 10;
    let c_start = loc * 8;
    (true, mt, loc, 10u32, c_start, c_start + 8)
}

const _: () = {
    let mut seen = [0u8; 200];
    let mut active_cnt = 0u32;
    let mut bx = 0u32;
    while bx < 376 {
        let (act, mt, loc, n_cta, cs, ce) = hc_down_tc_map_cta_mx_s7c(bx);
        if act {
            assert!(n_cta == 10 && mt < 20 && loc < 10 && ce - cs == 8);
            let idx = (mt * 10 + loc) as usize;
            assert!(seen[idx] == 0);
            seen[idx] = 1;
            active_cnt += 1;
        }
        bx += 1;
    }
    assert!(active_cnt == 200);
};

/// Zero-GPR L2 prefetcher for the calling CTA's upcoming `hc_up` MXFP8 weights (Warps `0..5`)
/// and BF16 `inject_w` weights (Warps `6..7`), overlapped on idle CTAs / winner reduction.
#[inline(always)]
pub(crate) unsafe fn prefetch_hc_up_cta_l2(args_u: u64, bx_u: u32, tid_u: u32, tap_u: u32) {
    if tap_u >= HEAD_TAP {
        return;
    }
    let (mx_uw, mx_us) = super::fused_st_hc_up::hc_up_mx_ptrs(args_u, tap_u);
    if mx_uw.is_null() || mx_us.is_null() {
        return;
    }
    let f_ctas = FUSED_CTAS as u32;
    let i_s_tc = (bx_u * 2560) / f_ctas;
    let i_e_tc = ((bx_u + 1) * 2560) / f_ctas;
    let n_items_tc = i_e_tc - i_s_tc;
    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    if wy < 6 {
        let c_k = if wy < 3 { wy } else { wy - 3 };
        let sub0_a = if wy < 3 { 0u32 } else { 2u32 };
        if rr < n_items_tc && q == 0 {
            let p0 = mx_uw.add(
                (((sub0_a * 2560 + i_s_tc + rr) as usize) * 320) + ((c_k as usize) << 7),
            );
            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") p0);
            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(2560 * 320));
        }
        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
        if q == 0 && (sfa_lo & 7) < n_items_tc {
            let sub_sc = sub0_a + (sfa_lo >> 3);
            let r_sc = sfa_lo & 7;
            let sp = mx_us.add(
                (((sub_sc * 2560 + i_s_tc + r_sc) as usize) * 10) + ((c_k as usize) << 2),
            );
            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") sp);
        }
    } else if (lane & 3) == 0 {
        const P_BASE_UP: usize = super::fused::P_HC_UP as usize * super::fused::ARG_STRIDE;
        let p_blk_pre = bx_u / 47;
        let q_blk_pre = bx_u - p_blk_pre * 47;
        let r_m_pre = (q_blk_pre * 38) % 47;
        if r_m_pre < 16 {
            let inj_r = r_m_pre & 3;
            let inj_off_pre = (inj_r as usize) * 10240 + (p_blk_pre as usize) * 1280;
            let inj_tab = arg_u64(args_u, P_BASE_UP + 5) as *const u64;
            if !inj_tab.is_null() {
                let inject_w = *inj_tab.add(tap_u as usize) as *const u8;
                if !inject_w.is_null() {
                    let wr = inject_w.add(inj_off_pre * 2);
                    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") wr.add((lane * 32) as usize));
                    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") wr.add((1024 + lane * 32) as usize));
                    if (lane & 7) == 0 {
                        cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") wr.add((2048 + lane * 16) as usize));
                    }
                }
            }
        }
    }
}

/// Iter-5 4-slab zero-`v_hc_xn_ctr` MXFP8 trunk HC CTA mapper (`!HEAD`, `376 = 4 x 94` CTAs):
/// returns `(ks4, loc_slab, mt, loc_e, n_cta_e, c_start, c_end)`.
pub(crate) const S7C_V_BASE_FALLBACK_OFF: u64 = 7_356_416;
const S7C_V_HC_LO_CTR_OFF: u64 = 128;
const S7C_V_HC_XN_CTR_OFF: u64 = 256;
/// Strictly disjoint from `s7c_v_base + [0..2048)` (`v_gen`, HC, PLE, Sample) and inside the 16 KiB `v_core` bank.
pub(crate) const S7C_V_HC_SUMSQ_OFF: u64 = 8192;
pub(crate) const S7C_V_SH_SCALE_WORD: usize = 6104;
pub(crate) const S7C_V_SH_PRE_NORM_WORD: usize = 6136;
const S7C_V_SH_SLAB_WIN_WORD: usize = 6138;
const S7C_V_SH_XN_TGT_WORD: usize = 6140;
pub(crate) const S7C_V_SH_LO_TGT_WORD: usize = 6142;
pub(crate) const HC_NORM_RES_SLOT: usize =
    super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
pub(crate) const HC_NORM_W_TAB_SLOT: usize = HC_NORM_RES_SLOT + 2;
pub(crate) const HC_NORM_EPS_SLOT: usize = HC_NORM_RES_SLOT + 4;
pub(crate) const HC_NORM_RES_STRIDE_SLOT: usize = HC_NORM_RES_SLOT + 6;
const P_OUT_PROJ_O_SLOT: usize =
    super::fused::P_OUT_PROJ as usize * super::fused::ARG_STRIDE + 3;
const P_OUT_PROJ_ROWS_SLOT: usize =
    super::fused::P_OUT_PROJ as usize * super::fused::ARG_STRIDE + 6;
const P_OUT_PROJ_OSTRIDE_SLOT: usize =
    super::fused::P_OUT_PROJ as usize * super::fused::ARG_STRIDE + 8;
const P_MOE_DOWN_OUT_SLOT: usize =
    super::fused::P_MOE_DOWN as usize * super::fused::ARG_STRIDE + 5;
const _: () = assert!(
    S7C_V_BASE_FALLBACK_OFF + S7C_V_HC_XN_CTR_OFF + 128 <= 8 * 1024 * 1024
        && S7C_V_BASE_FALLBACK_OFF + S7C_V_HC_SUMSQ_OFF + 256 <= 8 * 1024 * 1024
        && S7C_V_HC_SUMSQ_OFF >= 4096
        && S7C_V_HC_SUMSQ_OFF + 256 <= 16_384
        && S7C_V_SH_SCALE_WORD % 2 == 0
        && S7C_V_SH_SCALE_WORD >= 3072
        && S7C_V_SH_SCALE_WORD + 32 <= S7C_V_SH_PRE_NORM_WORD
        && S7C_V_SH_PRE_NORM_WORD < S7C_V_SH_SLAB_WIN_WORD
        && S7C_V_SH_SLAB_WIN_WORD % 2 == 0
        && S7C_V_SH_SLAB_WIN_WORD + 2 <= S7C_V_SH_XN_TGT_WORD
        && S7C_V_SH_XN_TGT_WORD % 2 == 0
        && S7C_V_SH_LO_TGT_WORD % 2 == 0
        && S7C_V_SH_LO_TGT_WORD + 2 <= super::fused::ARENA_WIRED_MAX
        && 3680 <= S7C_V_SH_SLAB_WIN_WORD
        && 4 * 94 == FUSED_CTAS
        && 35 * 2 + 12 * 2 == 94
        && 14 * 20 + 6 * 16 == FUSED_CTAS
        && 5 * 4 == 20
        && 4 * 5 == 20
        && S7C_V_HC_XN_CTR_OFF + 16 + 3 * 32 + 8 <= S7C_V_HC_XN_CTR_OFF + 128
);

#[inline(always)]
pub(crate) fn hc_down_tc_map_cta_mx_slab4(bx_u: u32) -> (u32, u32, u32, u32, u32, u32, u32) {
    let ks4 = bx_u / 94;
    let loc_slab = bx_u - ks4 * 94;
    let sm_loc = loc_slab >> 1;
    let slot = loc_slab & 1;
    if sm_loc < 35 {
        let mp = sm_loc / 5;
        let s_k = sm_loc - mp * 5;
        let mt = (mp << 1) | slot;
        let c_start = ks4 * 20 + s_k * 4;
        (ks4, loc_slab, mt, ks4 * 5 + s_k, 20u32, c_start, c_start + 4)
    } else {
        let rem = sm_loc - 35;
        let mp = 7 + (rem >> 2);
        let s_k = rem & 3;
        let mt = (mp << 1) | slot;
        let c_start = ks4 * 20 + s_k * 5;
        (ks4, loc_slab, mt, ks4 * 4 + s_k, 16u32, c_start, c_start + 5)
    }
}

/// Shared enable predicate for the Iter-5 4-slab zero-`v_hc_xn_ctr` MXFP8 trunk HC path
/// (`!HEAD`, `tap < HEAD_TAP`), ensuring `prefetch_verify_hc_down`, `preload_verify_hc_w0`,
/// `run_s7c_verify_norm_down_up_impl`, and `run_s7c_verify_after_down` always agree 1:1.
const ENABLE_VERIFY_HC_SLAB4: bool = false;

#[inline(always)]
pub(crate) unsafe fn hc_down_mx_slab4_enabled(args: u64, tap: u32) -> bool {
    if !ENABLE_VERIFY_HC_SLAB4 || tap >= HEAD_TAP {
        return false;
    }
    let (dw, _) = hc_down_mx_ptrs(args, tap);
    let (uw, _) = super::fused_st_hc_up::hc_up_mx_ptrs(args, tap);
    if dw.is_null() || uw.is_null() {
        return false;
    }
    if arg_u64(args, P_BASE_DOWN + 13) < 320 * 20 {
        return false;
    }
    super::fused_st_hc_norm::verify_slab4_align_ok(args, tap)
}

/// Returns `true` when producer-fused `hc_combine + sum_sq` operands are valid for trunk taps
/// `2..HEAD_TAP`, allowing `hc_down`/`hc_up` to normalize on-the-fly without `v_hc_xn_ctr` or `b.xn`.
#[inline(always)]
pub(crate) unsafe fn hc_pre_norm_fused_ok(args: u64, live_rows: u32) -> bool {
    if ENABLE_VERIFY_HC_SLAB4 || live_rows == 0 || live_rows > VERIFY_W || FUSED_CTAS != 376 {
        return false;
    }
    let res = arg_u64(args, HC_NORM_RES_SLOT);
    let norm_tab = arg_u64(args, HC_NORM_W_TAB_SLOT);
    let dim = arg_u64(args, HC_NORM_RES_SLOT + 3);
    let n_rows_blob = arg_u64(args, HC_NORM_RES_SLOT + 5) as u32;
    let res_stride = arg_u64(args, HC_NORM_RES_STRIDE_SLOT);
    let bo = arg_u64(args, super::fused_st_hc_norm::PRE_COMBINE_ATTN);
    let po = arg_u64(args, P_OUT_PROJ_O_SLOT);
    let po_rows = arg_u64(args, P_OUT_PROJ_ROWS_SLOT) as u32;
    let po_os = arg_u64(args, P_OUT_PROJ_OSTRIDE_SLOT);
    let moe_out = arg_u64(args, P_MOE_DOWN_OUT_SLOT);
    let inj = arg_u64(args, super::fused_st_hc_norm::PRE_COMBINE_INJECT);
    let inj_row = arg_u64(args, super::fused_st_hc_norm::PRE_COMBINE_INJ_ROW);
    let nreal = arg_u64(args, super::fused_st_hc_norm::PRE_COMBINE_NREAL) as u32;
    res != 0
        && (res & 15) == 0
        && norm_tab != 0
        && dim == 2560
        && n_rows_blob >= live_rows
        && n_rows_blob <= BATCH_MAX_ROWS
        && res_stride >= 4 * 2560
        && (res_stride & 3) == 0
        && bo != 0
        && (bo & 15) == 0
        && po == bo
        && po_rows >= live_rows
        && po_rows <= VERIFY_W
        && (po_os == 0 || po_os == 2560)
        && moe_out == bo
        && inj != 0
        && inj_row == 4
        && nreal >= live_rows
        && nreal <= BATCH_MAX_ROWS
}

/// Cooperative 256-thread dynamic-`n_groups` E4M3 + UE8M0 on-the-fly `hc_norm` staging from
/// coherent `b.res`, `norm_w`, and pre-computed `inv_rms[tok][stream]` into Bank-1 SMEM.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_down_stage_res_norm_e4m3_dyn(
    res_base: *const f32,
    norm_w: *const f32,
    sh_scale_p: *const f32,
    res_stride_f32: u32,
    k_start: u32,
    n_groups: u32,
    n_rows: u32,
    sh_x_s: u32,
    sh_xs_s: u32,
    tid: u32,
) {
    let wy = tid >> 5;
    let lane = tid & 31;
    let q = lane & 3;
    let l2_pol = super::fused_st_hc_norm::l2_policy_evict_normal();

    macro_rules! quant_one_hc_rn {
        ($g:expr, $tok:expr, $lane_dst:expr) => {{
            let active = ($g) < n_groups && ($tok) < n_rows;
            let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                let x_col = k_start + (($g) << 5) + (q << 2);
                let rp = res_base.add((($tok) as usize) * (res_stride_f32 as usize) + x_col as usize);
                let wp = norm_w.add(x_col as usize);
                let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(rp);
                let (a4, a5, a6, a7) = super::tc_ld_l1el_v4_f32(rp.add(16));
                let (w0, w1, w2, w3) =
                    super::fused_st_hc_norm::w_ldg_nc_l2norm_v4_f32(wp, l2_pol);
                let (w4, w5, w6, w7) =
                    super::fused_st_hc_norm::w_ldg_nc_l2norm_v4_f32(wp.add(16), l2_pol);
                let cc = (k_start >> 7) + (($g) >> 2);
                let stream = if cc < 20 {
                    0u32
                } else if cc < 40 {
                    1u32
                } else if cc < 60 {
                    2u32
                } else {
                    3u32
                };
                let inv = *sh_scale_p.add(((($tok) << 2) | stream) as usize);
                (
                    (a0 * inv) * (w0 + 1.0f32),
                    (a1 * inv) * (w1 + 1.0f32),
                    (a2 * inv) * (w2 + 1.0f32),
                    (a3 * inv) * (w3 + 1.0f32),
                    (a4 * inv) * (w4 + 1.0f32),
                    (a5 * inv) * (w5 + 1.0f32),
                    (a6 * inv) * (w6 + 1.0f32),
                    (a7 * inv) * (w7 + 1.0f32),
                )
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            let mut amax = 0.0f32;
            amax = super::finite_abs_max(amax, x0);
            amax = super::finite_abs_max(amax, x1);
            amax = super::finite_abs_max(amax, x2);
            amax = super::finite_abs_max(amax, x3);
            amax = super::finite_abs_max(amax, x4);
            amax = super::finite_abs_max(amax, x5);
            amax = super::finite_abs_max(amax, x6);
            amax = super::finite_abs_max(amax, x7);
            let sh1 = warp::shuffle_xor_f32(amax, 1);
            if sh1 > amax {
                amax = sh1;
            }
            let sh2 = warp::shuffle_xor_f32(amax, 2);
            if sh2 > amax {
                amax = sh2;
            }
            if active {
                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                let b0 = (super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite(x0, qsc),
                    super::scale_finite(x1, qsc),
                ) as u32)
                    | ((super::prompt_mma::pm_cvt_e4m3x2(
                        super::scale_finite(x2, qsc),
                        super::scale_finite(x3, qsc),
                    ) as u32)
                        << 16);
                let b1 = (super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite(x4, qsc),
                    super::scale_finite(x5, qsc),
                ) as u32)
                    | ((super::prompt_mma::pm_cvt_e4m3x2(
                        super::scale_finite(x6, qsc),
                        super::scale_finite(x7, qsc),
                    ) as u32)
                        << 16);
                let g_off = sh_x_s + (($g) << 8) + (($lane_dst) << 2);
                super::tc_sts_u32_s(g_off, b0);
                super::tc_sts_u32_s(g_off + 128, b1);
                if q == 0 {
                    super::tc_sts_u8_s(sh_xs_s + (($tok) << 5) + ($g), sb);
                }
            }
        }};
    }

    if n_rows <= 4 {
        let half = lane >> 4;
        let tok = (lane >> 2) & 3;
        let lane_dst = (tok << 2) | q;
        let mut g_base = wy << 1;
        while g_base < n_groups {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") g_base,
            );
            quant_one_hc_rn!(g_base + half, tok, lane_dst);
            g_base += 16;
        }
    } else {
        let tok = lane >> 2;
        let mut g = wy;
        while g < n_groups {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") g,
            );
            quant_one_hc_rn!(g, tok, lane);
            g += 8;
        }
    }
}

/// Cooperative 256-thread dynamic-`n_groups` (`16`, `20`, or `32 <= 32`) E4M3 + UE8M0 staging of
/// coherent `b.xn`/`V_XN` into Bank-1 SMEM (`sh_x_s`: `[n_groups][2][32] u32 <= 8,192 B`,
/// `sh_xs_s`: `[8][32] u8 = 256 B` at fixed 32-byte token stride -> always 4 B aligned for `LDS.32`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_down_stage_x_e4m3_dyn(
    x_base: *const f32,
    x_stride_f32: u32,
    k_start: u32,
    n_groups: u32,
    n_rows: u32,
    sh_x_s: u32,
    sh_xs_s: u32,
    tid: u32,
) {
    let wy = tid >> 5;
    let lane = tid & 31;
    let q = lane & 3;

    macro_rules! quant_one_hc {
        ($g:expr, $tok:expr, $lane_dst:expr) => {{
            let active = ($g) < n_groups && ($tok) < n_rows;
            let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                let xp = x_base.add(
                    (($tok) as usize) * (x_stride_f32 as usize)
                        + (k_start + (($g) << 5) + (q << 2)) as usize,
                );
                let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(xp);
                let (a4, a5, a6, a7) = super::tc_ld_l1el_v4_f32(xp.add(16));
                (a0, a1, a2, a3, a4, a5, a6, a7)
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            let mut amax = 0.0f32;
            amax = super::finite_abs_max(amax, x0);
            amax = super::finite_abs_max(amax, x1);
            amax = super::finite_abs_max(amax, x2);
            amax = super::finite_abs_max(amax, x3);
            amax = super::finite_abs_max(amax, x4);
            amax = super::finite_abs_max(amax, x5);
            amax = super::finite_abs_max(amax, x6);
            amax = super::finite_abs_max(amax, x7);
            let sh1 = warp::shuffle_xor_f32(amax, 1);
            if sh1 > amax {
                amax = sh1;
            }
            let sh2 = warp::shuffle_xor_f32(amax, 2);
            if sh2 > amax {
                amax = sh2;
            }
            if active {
                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                let b0 = (super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite(x0, qsc),
                    super::scale_finite(x1, qsc),
                ) as u32)
                    | ((super::prompt_mma::pm_cvt_e4m3x2(
                        super::scale_finite(x2, qsc),
                        super::scale_finite(x3, qsc),
                    ) as u32)
                        << 16);
                let b1 = (super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite(x4, qsc),
                    super::scale_finite(x5, qsc),
                ) as u32)
                    | ((super::prompt_mma::pm_cvt_e4m3x2(
                        super::scale_finite(x6, qsc),
                        super::scale_finite(x7, qsc),
                    ) as u32)
                        << 16);
                let g_off = sh_x_s + (($g) << 8) + (($lane_dst) << 2);
                super::tc_sts_u32_s(g_off, b0);
                super::tc_sts_u32_s(g_off + 128, b1);
                if q == 0 {
                    super::tc_sts_u8_s(sh_xs_s + (($tok) << 5) + ($g), sb);
                }
            }
        }};
    }

    if n_rows <= 4 {
        let half = lane >> 4;
        let tok = (lane >> 2) & 3;
        let lane_dst = (tok << 2) | q;
        let mut g_base = wy << 1;
        while g_base < n_groups {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") g_base,
            );
            quant_one_hc!(g_base + half, tok, lane_dst);
            g_base += 16;
        }
    } else {
        let tok = lane >> 2;
        let mut g = wy;
        while g < n_groups {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") g,
            );
            quant_one_hc!(g, tok, lane);
            g += 8;
        }
    }
}

/// Standalone 1-wave native MXFP8 `m16n8k32` (`QMMA.SF`) TC for narrow prefill (`W <= 16`),
/// standalone verify (`M <= 8`), and standalone batch decode (`M <= 16`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_down_mxfp8_tc_narrow<const HEAD: bool>(
    cx: &Ctx,
    args: u64,
    bx_cta: u32,
    tid: u32,
    tap: u32,
    live_rows: u32,
    ctr_slot: usize,
    ctr_stride: usize,
) {
    if HEAD && bx_cta >= 200 {
        return;
    }
    let mut args_u = args;
    let mut bx_u = bx_cta;
    let mut tid_u = tid;
    let mut tap_u = tap;
    let mut lr_u = live_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") lr_u,
        clobber("memory"),
    );

    let (mx_dw, mx_ds) = hc_down_mx_ptrs(args_u, tap_u);
    let (mt, _, _, c_start, c_end) = hc_down_tc_map_cta_mx::<HEAD>(bx_u);
    let c_len = c_end - c_start;
    let wy = tid_u >> 5;
    let c_w0 = c_start + wy;
    let (
        (mut wf0_0, mut wf0_1, mut wf0_2, mut wf0_3),
        (mut wf1_0, mut wf1_1, mut wf1_2, mut wf1_3),
        mut sc0,
    ) = if c_w0 < c_end {
        let lane = tid_u & 31;
        let rr = lane >> 2;
        let q = lane & 3;
        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
        let w_row0 = mx_dw.add(
            ((mt * 16 + rr) as usize) * 10240 + ((c_w0 as usize) << 7) + ((q as usize) << 5),
        );
        let sc_p = mx_ds.add(((mt * 16 + sfa_lo) as usize) * 320 + ((c_w0 as usize) << 2));
        (
            super::w_ldg_v4_u64(w_row0 as *const u32),
            super::w_ldg_v4_u64(w_row0.add(8 * 10240) as *const u32),
            super::tc_ld_nc_u32(sc_p as *const u32),
        )
    } else {
        ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
    };

    const SH_MX_HI_OFF_B: u32 = 12_288;
    let p_base = P_BASE_DOWN;
    let x_slot = if HEAD { V_XN } else { p_base + 2 };
    let part_slot = if HEAD { V_PART } else { p_base + 3 };
    let out_slot = if HEAD { V_LO } else { p_base + 4 };
    let scale_slot = if HEAD { A_SCALE } else { p_base + 9 };
    let ks_slot = if HEAD { A_KS_HEAD } else { p_base + 8 };

    {
        let sh_x_st =
            cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8);
        let sh_xs_st = sh_x_st + 8192;
        let n_lo_st = if lr_u > 8 { 8u32 } else { lr_u };
        let x_base = arg_u64(args_u, x_slot) as *const f32;
        let x_stride = if HEAD {
            10240u32
        } else {
            arg_u64(args_u, p_base + 11) as u32
        };
        hc_down_stage_x_e4m3_dyn(
            x_base,
            x_stride,
            c_start << 7,
            c_len << 2,
            n_lo_st,
            sh_x_st,
            sh_xs_st,
            tid_u,
        );
        if lr_u > 8 {
            hc_down_stage_x_e4m3_dyn(
                x_base.add(8usize * (x_stride as usize)),
                x_stride,
                c_start << 7,
                c_len << 2,
                lr_u - 8,
                sh_x_st + SH_MX_HI_OFF_B,
                sh_xs_st + SH_MX_HI_OFF_B,
                tid_u,
            );
        }
    }
    thread::sync_threads();
    cuda_device::ptx_asm!(
        "",
        inout("+r") bx_u,
        inout("+r") lr_u,
        inout("+l") wf0_0,
        inout("+l") wf0_1,
        inout("+l") wf0_2,
        inout("+l") wf0_3,
        inout("+l") wf1_0,
        inout("+l") wf1_1,
        inout("+l") wf1_2,
        inout("+l") wf1_3,
        inout("+r") sc0,
        clobber("memory"),
    );

    if wy < c_len {
        let sh_x_s =
            cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8);
        let sh_xs_s = sh_x_s + 8192;
        let lane = tid_u & 31;
        let rr = lane >> 2;
        let q = lane & 3;
        let n_lo = if lr_u > 8 { 8u32 } else { lr_u };
        let tok_live = rr < n_lo;
        let (_, src_lane_hi) = super::tc_sfa_lane_info(lane);
        let sfb4 = if tok_live {
            super::tc_lds_u32_s(sh_xs_s + (rr << 5) + (wy << 2))
        } else {
            0x7F7F_7F7F
        };
        let (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
            0.0f32,
            0.0f32,
            0.0f32,
            0.0f32,
            (wf0_0, wf0_1, wf0_2, wf0_3),
            (wf1_0, wf1_1, wf1_2, wf1_3),
            sc0,
            src_lane_hi,
            sh_x_s + (wy << 10) + (lane << 2),
            sfb4,
            tok_live,
            q,
        );
        let sh_red_s = cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let red_w = sh_red_s + (wy << 9);
        let c0_tok = q << 1;
        if c0_tok < n_lo {
            super::tc_sts_f32_s(red_w + ((c0_tok << 4) + rr) * 4, d0);
            super::tc_sts_f32_s(red_w + ((c0_tok << 4) + rr + 8) * 4, d2);
        }
        if c0_tok + 1 < n_lo {
            super::tc_sts_f32_s(red_w + (((c0_tok + 1) << 4) + rr) * 4, d1);
            super::tc_sts_f32_s(red_w + (((c0_tok + 1) << 4) + rr + 8) * 4, d3);
        }
        if lr_u > 8 {
            let n_hi = lr_u - 8;
            let tok_live_hi = rr < n_hi;
            let sfb4_hi = if tok_live_hi {
                super::tc_lds_u32_s(sh_xs_s + SH_MX_HI_OFF_B + (rr << 5) + (wy << 2))
            } else {
                0x7F7F_7F7F
            };
            let (e0, e1, e2, e3) = super::tc_m16n8k32_k128_step(
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                (wf0_0, wf0_1, wf0_2, wf0_3),
                (wf1_0, wf1_1, wf1_2, wf1_3),
                sc0,
                src_lane_hi,
                sh_x_s + SH_MX_HI_OFF_B + (wy << 10) + (lane << 2),
                sfb4_hi,
                tok_live_hi,
                q,
            );
            let red_w_hi = sh_red_s + 4096 + (wy << 9);
            if c0_tok < n_hi {
                super::tc_sts_f32_s(red_w_hi + ((c0_tok << 4) + rr) * 4, e0);
                super::tc_sts_f32_s(red_w_hi + ((c0_tok << 4) + rr + 8) * 4, e2);
            }
            if c0_tok + 1 < n_hi {
                super::tc_sts_f32_s(red_w_hi + (((c0_tok + 1) << 4) + rr) * 4, e1);
                super::tc_sts_f32_s(red_w_hi + (((c0_tok + 1) << 4) + rr + 8) * 4, e3);
            }
        }
    }
    thread::sync_threads();

    if tid_u < 32 {
        let mut w_args = args_u;
        let mut w_bx = bx_u;
        let mut w_tid = tid_u;
        let mut w_lr = lr_u;
        cuda_device::ptx_asm!(
            "",
            inout("+l") w_args,
            inout("+r") w_bx,
            inout("+r") w_tid,
            inout("+r") w_lr,
            clobber("memory"),
        );
        let (mt_e, loc_e, n_cta_e, cs_e, ce_e) = hc_down_tc_map_cta_mx::<HEAD>(w_bx);
        let c_len_e = ce_e - cs_e;
        let sh_red_e = cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let part_base = arg_u64(w_args, part_slot) as *mut f32;
        let ks_part = if HEAD {
            arg_u64(w_args, ks_slot) as usize
        } else {
            20usize
        };
        let part_cta_words = if w_lr > 8 { 256usize } else { 128usize };
        let r_loc = w_tid & 15;
        let t_half = w_tid >> 4;
        let p_cta =
            part_base.add(((mt_e as usize) * ks_part + (loc_e as usize)) * part_cta_words);
        let n_lo_e = if w_lr > 8 { 8u32 } else { w_lr };
        let mut tok = t_half;
        while tok < n_lo_e {
            let base_r = sh_red_e + ((tok << 4) + r_loc) * 4;
            let mut sum = super::tc_lds_f32_s(base_r);
            sum += super::tc_lds_f32_s(base_r + 512);
            sum += super::tc_lds_f32_s(base_r + 1024);
            sum += super::tc_lds_f32_s(base_r + 1536);
            if HEAD {
                sum += super::tc_lds_f32_s(base_r + 2048);
                sum += super::tc_lds_f32_s(base_r + 2560);
                sum += super::tc_lds_f32_s(base_r + 3072);
                sum += super::tc_lds_f32_s(base_r + 3584);
            } else if c_len_e > 4 {
                sum += super::tc_lds_f32_s(base_r + 2048);
            }
            *p_cta.add(((tok << 4) + r_loc) as usize) = sum;
            tok += 2;
        }
        if w_lr > 8 {
            let n_hi_e = w_lr - 8;
            let mut t_rel = t_half;
            while t_rel < n_hi_e {
                let base_r = sh_red_e + 4096 + ((t_rel << 4) + r_loc) * 4;
                let mut sum = super::tc_lds_f32_s(base_r);
                sum += super::tc_lds_f32_s(base_r + 512);
                sum += super::tc_lds_f32_s(base_r + 1024);
                sum += super::tc_lds_f32_s(base_r + 1536);
                if HEAD {
                    sum += super::tc_lds_f32_s(base_r + 2048);
                    sum += super::tc_lds_f32_s(base_r + 2560);
                    sum += super::tc_lds_f32_s(base_r + 3072);
                    sum += super::tc_lds_f32_s(base_r + 3584);
                } else if c_len_e > 4 {
                    sum += super::tc_lds_f32_s(base_r + 2048);
                }
                *p_cta.add((((t_rel + 8) << 4) + r_loc) as usize) = sum;
                t_rel += 2;
            }
        }
        cuda_device::ptx_asm!(
            "fence.acq_rel.cta; bar.warp.sync 0xffffffff;",
            clobber("memory"),
        );
        let is_win = if w_tid == 0 {
            let ctr = arg_u64(w_args, ctr_slot) as *mut u64;
            let slot = ctr.add((mt_e * 4) as usize * ctr_stride + 1);
            let old = atom_add_release_u64(slot, 1);
            if old == (n_cta_e as u64) - 1 {
                cuda_device::ptx_asm!(
                    "fence.acquire.gpu;\n\tst.global.u64 [%0], %1;",
                    in("l") slot,
                    in("l") 0u64,
                    clobber("memory"),
                );
                1u32
            } else {
                0u32
            }
        } else {
            0u32
        };
        if warp::shuffle(is_win, 0) != 0 {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let p_mt = part_base.add((mt_e as usize) * ks_part * part_cta_words);
            let out_base = arg_u64(w_args, out_slot) as *mut f32;
            let out_stride = if HEAD {
                320usize
            } else {
                arg_u64(w_args, p_base + 12) as usize
            };
            let half_scale = f32::from_bits(arg_u64(w_args, scale_slot) as u32) * 0.5f32;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let t0 = t_half;
            let t1 = t_half + 2;
            let t2 = t_half + 4;
            let t3 = t_half + 6;
            let mut li = 0u32;
            while li < n_cta_e {
                let pl = p_mt.add((li as usize) * part_cta_words);
                if t0 < n_lo_e {
                    a0 += *pl.add(((t0 << 4) + r_loc) as usize);
                }
                if t1 < n_lo_e {
                    a1 += *pl.add(((t1 << 4) + r_loc) as usize);
                }
                if n_lo_e > 4 {
                    if t2 < n_lo_e {
                        a2 += *pl.add(((t2 << 4) + r_loc) as usize);
                    }
                    if t3 < n_lo_e {
                        a3 += *pl.add(((t3 << 4) + r_loc) as usize);
                    }
                }
                li += 1;
            }
            macro_rules! store_lo_n {
                ($tv:expr, $av:expr) => {{
                    if $tv < w_lr {
                        let dst =
                            out_base.add(($tv as usize) * out_stride + (mt_e * 16 + r_loc) as usize);
                        if HEAD && !super::fused::MERGE_M4_LANDED {
                            *dst = $av;
                        } else {
                            *dst = hc_silu_scaled($av, half_scale);
                        }
                    }
                }};
            }
            store_lo_n!(t0, a0);
            store_lo_n!(t1, a1);
            if n_lo_e > 4 {
                store_lo_n!(t2, a2);
                store_lo_n!(t3, a3);
            }
            if w_lr > 8 {
                let mut b0 = 0.0f32;
                let mut b1 = 0.0f32;
                let mut b2 = 0.0f32;
                let mut b3 = 0.0f32;
                let t4 = t_half + 8;
                let t5 = t_half + 10;
                let t6 = t_half + 12;
                let t7 = t_half + 14;
                let mut li2 = 0u32;
                while li2 < n_cta_e {
                    let pl = p_mt.add((li2 as usize) * part_cta_words);
                    if t4 < w_lr {
                        b0 += *pl.add(((t4 << 4) + r_loc) as usize);
                    }
                    if t5 < w_lr {
                        b1 += *pl.add(((t5 << 4) + r_loc) as usize);
                    }
                    if w_lr > 12 {
                        if t6 < w_lr {
                            b2 += *pl.add(((t6 << 4) + r_loc) as usize);
                        }
                        if t7 < w_lr {
                            b3 += *pl.add(((t7 << 4) + r_loc) as usize);
                        }
                    }
                    li2 += 1;
                }
                store_lo_n!(t4, b0);
                store_lo_n!(t5, b1);
                if w_lr > 12 {
                    store_lo_n!(t6, b2);
                    store_lo_n!(t7, b3);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn run_pre_w_impl<const ALLOW_WIDE: bool>(cx: &Ctx, l: u32, width: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if l >= HEAD_TAP {
        refuse_unfilled_window();
    }
    let base = P_BASE_DOWN;
    let n_rows_blob = cx.a64(base + 10) as u32;
    let wide = ALLOW_WIDE && (width > PRE_W as u32 || n_rows_blob > PRE_W as u32);
    let down_ptrs = cx.ap::<u64>(base) as *const u64;
    let down_s_ptrs = cx.ap::<u64>(base + 1) as *const u64;
    let w = if down_ptrs.is_null() {
        core::ptr::null()
    } else {
        *down_ptrs.add(l as usize) as *const u8
    };
    let sc = if down_s_ptrs.is_null() {
        core::ptr::null()
    } else {
        *down_s_ptrs.add(l as usize) as *const u8
    };
    let m = cx.a64(base + 6) as i32;
    let k = cx.a64(base + 7) as i32;
    let ks = cx.a64(base + 8) as i32;
    let narrow_bad = !wide
        && (FUSED_CTAS != 376
            || m != 320
            || k != 10240
            || ((w as usize) & 31) != 0
            || ((sc as usize) & 3) != 0
            || cx.a64(base + 3) == 0
            || cx.a64(base + 5) == 0
            || ks <= 0
            || cx.a64(base + 11) < 10240
            || cx.a64(base + 12) < 320
            || cx.a64(base + 13) < 320 * 20
            || cx.a64(base + 14) < if width > VERIFY_W { 20 * 20 * 256 } else { 20 * 20 * 128 });
    if width == 0
        || width > PRE_W_MAX
        || l >= HEAD_TAP
        || down_ptrs.is_null()
        || down_s_ptrs.is_null()
        || w.is_null()
        || sc.is_null()
        || cx.a64(base + 2) == 0
        || cx.a64(base + 4) == 0
        || m <= 0
        || k <= 0
        || (k & 127) != 0
        || n_rows_blob == 0
        || n_rows_blob > width
        || narrow_bad
    {
        refuse_unfilled_window();
    }
    if ALLOW_WIDE && wide {
        hc_down_mxfp8_wide_tc(
            cx.sh_f32(0),
            cx.sh_ext_f32(0),
            cx.args,
            cx.bx as u32,
            cx.tid as u32,
            l,
            m as u32,
            k as u32,
            n_rows_blob,
        );
    } else {
        hc_down_mxfp8_tc_narrow::<false>(
            cx,
            cx.args,
            cx.bx as u32,
            cx.tid as u32,
            l,
            n_rows_blob,
            P_BASE_DOWN + 5,
            16,
        );
    }
}

#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    run_pre_w_impl::<true>(cx, l, width);
}

#[inline(always)]
pub unsafe fn run_pre_w_narrow(cx: &Ctx, l: u32, width: u32) {
    run_pre_w_impl::<false>(cx, l, width);
}

#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    let w = if cx.is_barrier_walk() {
        PRE_W as u32
    } else {
        let n_rows = cx.a64(P_BASE_DOWN + 10) as u32;
        if n_rows > PRE_W as u32 {
            n_rows
        } else {
            PRE_W as u32
        }
    };
    run_pre_w(cx, l, w);
}

/// Multi-session batched decode (`M in 1..=16`): native MXFP8 `QMMA.SF` 1-wave TC.
#[inline(always)]
pub(crate) unsafe fn run_batched(cx: &Ctx, tap: u32, m_dec: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if m_dec == 0 || m_dec > BATCH_MAX_ROWS || tap > HEAD_TAP {
        refuse_unfilled_window();
    }
    if tap < HEAD_TAP {
        run_pre_w_narrow(cx, tap, m_dec);
        return;
    }
    let (mx_dw, mx_ds) = hc_down_mx_ptrs(cx.args, HEAD_TAP);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    let ks = cx.a64(A_KS_HEAD) as i32;
    if FUSED_CTAS != 376
        || mx_dw.is_null()
        || mx_ds.is_null()
        || cx.a64(V_XN) == 0
        || cx.a64(V_LO) == 0
        || cx.a64(V_PART) == 0
        || cx.a64(B_HC_DOWN_HEAD_CTR) == 0
        || m != 320
        || k != 10240
        || ks < 10
    {
        super::refuse_trap();
    }
    hc_down_mxfp8_tc_narrow::<true>(
        cx,
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        HEAD_TAP,
        m_dec,
        B_HC_DOWN_HEAD_CTR,
        16,
    );
}

/// Multi-row speculative verify head down (`HEAD_TAP = 96`, `M <= 8`): native MXFP8 `QMMA.SF` TC.
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, l: u32, live_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let (mx_dw, mx_ds) = hc_down_mx_ptrs(cx.args, l);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    let ks = cx.a64(A_KS_HEAD) as i32;
    if FUSED_CTAS != 376
        || l != HEAD_TAP
        || live_rows == 0
        || live_rows > VERIFY_W
        || mx_dw.is_null()
        || mx_ds.is_null()
        || cx.a64(V_XN) == 0
        || cx.a64(V_LO) == 0
        || cx.a64(V_CTR_HEAD) == 0
        || cx.a64(V_PART) == 0
        || m != 320
        || k != 10240
        || ks < 10
    {
        refuse_unfilled_window();
    }
    hc_down_mxfp8_tc_narrow::<true>(
        cx,
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        l,
        live_rows,
        V_CTR_HEAD,
        VERIFY_W as usize,
    );
}

/// Wave-0 native MXFP8 weight preload for `run_s7c_verify_norm_down_up` across a preceding
/// `bv_arrive!()`/`bv_wait!()` window (`<= 8` live GPRs, `0` traps, `0` SMEM, `0` spills).
#[inline(always)]
pub(crate) unsafe fn preload_verify_hc_w0<const ALLOW_FUSED_RES_NORM: bool>(
    cx: &Ctx,
    tap: u32,
) -> HcDownPreload {
    let empty = HcDownPreload {
        w0: (0, 0, 0, 0),
        valid: false,
    };
    if cx.is_barrier_walk() || tap > HEAD_TAP || FUSED_CTAS != 376 {
        return empty;
    }
    let (m_ok, k_ok) = if tap == HEAD_TAP {
        (cx.a64(A_M) as i32 == 320, cx.a64(A_K) as usize == 10240)
    } else {
        (
            cx.a64(P_BASE_DOWN + 6) as i32 == 320,
            cx.a64(P_BASE_DOWN + 7) as usize == 10240,
        )
    };
    if !m_ok || !k_ok {
        return empty;
    }
    let (mx_dw, mx_ds) = hc_down_mx_ptrs(cx.args, tap);
    if mx_dw.is_null() || mx_ds.is_null() {
        return empty;
    }
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;

    // Iter-5 4-slab zero-`v_hc_xn_ctr` MXFP8 trunk HC: ALL `376/376` CTAs preload `w0`.
    if tap != HEAD_TAP && hc_down_mx_slab4_enabled(cx.args, tap) {
        let (_, _, mt, _, _, c_start, c_end) = hc_down_tc_map_cta_mx_slab4(bx_u);
        let wy = tid_u >> 5;
        let lane = tid_u & 31;
        let rr = lane >> 2;
        let q = lane & 3;
        let c0 = c_start + wy;
        if c0 < c_end {
            let r0 = mt * 16 + rr;
            let w_r0 =
                mx_dw.add((r0 as usize) * 10240 + ((c0 as usize) << 7) + ((q as usize) << 5));
            let w0 = super::w_ldg_v4_u64_l2ef(w_r0 as *const u32);
            if q == 0 {
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0.add(8 * 10240));
                let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
                let sc_p =
                    mx_ds.add(((mt * 16 + sfa_lo) as usize) * 320 + ((c0 as usize) << 2));
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_p);
            }
            return HcDownPreload { w0, valid: true };
        }
        return HcDownPreload {
            w0: (0, 0, 0, 0),
            valid: true,
        };
    }

    let is_norm_slot = (cx.bx % 11 == 0) && (cx.bx < 352);
    if (!(ALLOW_FUSED_RES_NORM && tap >= 2 && tap < HEAD_TAP) && is_norm_slot)
        || (tap == HEAD_TAP && bx_u >= 200)
    {
        return empty;
    }
    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let (mt, c_start, c_end) = if tap == HEAD_TAP {
        if bx_u >= 200 {
            return empty;
        }
        let (mt, _, _, cs, ce) = hc_down_tc_map_cta_mx::<true>(bx_u);
        (mt, cs, ce)
    } else {
        let (active, mt, _, _, cs, ce) = hc_down_tc_map_cta_mx_s7c(bx_u);
        if !active {
            prefetch_hc_up_cta_l2(cx.args, bx_u, tid_u, tap);
            return empty;
        }
        (mt, cs, ce)
    };
    let c0 = c_start + wy;
    if c0 < c_end {
        let r0 = mt * 16 + rr;
        let w_r0 =
            mx_dw.add((r0 as usize) * 10240 + ((c0 as usize) << 7) + ((q as usize) << 5));
        let w0 = super::w_ldg_v4_u64_l2ef(w_r0 as *const u32);
        if q == 0 {
            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0.add(8 * 10240));
            let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
            let sc_p = mx_ds.add(((mt * 16 + sfa_lo) as usize) * 320 + ((c0 as usize) << 2));
            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_p);
        }
        return HcDownPreload { w0, valid: true };
    }
    HcDownPreload {
        w0: (0, 0, 0, 0),
        valid: true,
    }
}

#[inline(always)]
unsafe fn run_s7c_verify_norm_down_up_impl<const HEAD: bool, const ALLOW_FUSED_RES_NORM: bool>(
    cx: &Ctx,
    tap: u32,
    live_rows: u32,
    s7c_v_base: u64,
    from_embed: bool,
    preload: Option<HcDownPreload>,
) {
    if ALLOW_FUSED_RES_NORM && live_rows > VERIFY_W {
        refuse_unfilled_window();
    }
    let v_base = if s7c_v_base != 0 {
        s7c_v_base
    } else {
        let dp = if cx.dt != 0 {
            *(cx.dt as *const u64).add(super::MG_D_DENSE_PART)
        } else {
            0u64
        };
        if dp != 0 {
            dp + S7C_V_BASE_FALLBACK_OFF
        } else {
            0u64
        }
    };
    if v_base == 0 {
        refuse_unfilled_window();
    }
    let v_hc_lo_ctr = (v_base + S7C_V_HC_LO_CTR_OFF) as *mut u64;
    let v_hc_xn_ctr = (v_base + S7C_V_HC_XN_CTR_OFF) as *mut u64;
    let do_embed = !HEAD && from_embed && tap == 0;
    let fold_combine = !do_embed && super::fused::MERGE_M6_LANDED && (HEAD || (tap != 0 && tap != 1));
    let eff_rows = live_rows;

    if cx.bx == 0 && cx.tid == 0 {
        let (mx_dw_chk, mx_ds_chk) = hc_down_mx_ptrs(cx.args, tap);
        let fast_ok = if mx_dw_chk.is_null()
            || mx_ds_chk.is_null()
            || FUSED_CTAS != 376
            || eff_rows == 0
            || eff_rows > BATCH_MAX_ROWS
        {
            false
        } else {
            let norm_ok = if do_embed {
                super::fused_st_hc_norm::validate_s7c_verify_embed_norm(cx, eff_rows)
            } else {
                super::fused_st_hc_norm::validate_s7c_verify_norm::<HEAD>(
                    cx,
                    tap,
                    eff_rows,
                    fold_combine,
                )
            };
            let up_ok = super::fused_st_hc_up::validate_s7c_verify_up::<HEAD>(cx, tap, eff_rows);
            if !norm_ok || !up_ok {
                false
            } else if HEAD {
                let m = cx.a64(A_M) as i32;
                let kk = cx.a64(A_K) as usize;
                let ks = cx.a64(A_KS_HEAD) as usize;
                let x_u = cx.a64(V_XN);
                m == 320
                    && kk == 10240
                    && ks >= 10
                    && x_u != 0
                    && (x_u & 15) == 0
                    && cx.a64(V_PART) != 0
                    && cx.a64(V_LO) != 0
                    && cx.a64(V_CTR_HEAD) != 0
            } else {
                let p_base = P_BASE_DOWN;
                let m = cx.a64(p_base + 6) as i32;
                let kk = cx.a64(p_base + 7) as usize;
                let ks = cx.a64(p_base + 8) as usize;
                let x_u = cx.a64(p_base + 2);
                let x_stride = cx.a64(p_base + 11) as usize;
                let out_stride = cx.a64(p_base + 12) as usize;
                let part_stride = cx.a64(p_base + 13) as usize;
                m == 320
                    && kk == 10240
                    && ks >= 8
                    && x_u != 0
                    && (x_u & 15) == 0
                    && x_stride >= 10240
                    && (x_stride & 3) == 0
                    && out_stride >= 320
                    && part_stride >= 320 * 20
                    && (eff_rows <= VERIFY_W || cx.a64(p_base + 14) >= 20 * 20 * 256)
                    && cx.a64(p_base + 3) != 0
                    && cx.a64(p_base + 4) != 0
                    && cx.a64(p_base + 5) != 0
            }
        };
        if !fast_ok {
            refuse_unfilled_window();
        }
    }

    let use_pre_norm_init = !HEAD
        && ALLOW_FUSED_RES_NORM
        && tap >= 2
        && tap < HEAD_TAP
        && !hc_down_mx_slab4_enabled(cx.args, tap)
        && hc_pre_norm_fused_ok(cx.args, eff_rows);
    if cx.tid == 0 {
        if !use_pre_norm_init && (HEAD || !hc_down_mx_slab4_enabled(cx.args, tap)) {
            let cur_xn = super::ld_relaxed_gpu_u64(v_hc_xn_ctr);
            *(cx.sh_f32(S7C_V_SH_XN_TGT_WORD) as *mut u64) =
                (cur_xn / (FUSED_CTAS as u64) + 1) * (FUSED_CTAS as u64);
        }
        let cur_lo = super::ld_relaxed_gpu_u64(v_hc_lo_ctr);
        *(cx.sh_f32(S7C_V_SH_LO_TGT_WORD) as *mut u64) = (cur_lo / 80 + 1) * 80;
        *(cx.sh_f32(S7C_V_SH_PRE_NORM_WORD) as *mut u32) = if use_pre_norm_init { 1 } else { 0 };
    }
    if !HEAD && ALLOW_FUSED_RES_NORM && tap < HEAD_TAP && cx.bx == 0 && (cx.tid as u32) < 32 {
        let next_off = S7C_V_HC_SUMSQ_OFF
            + if tap >= super::fused::HC_FFN_TAP {
                0
            } else {
                128
            };
        let z_p = ((v_base + next_off) as *mut f32).add(cx.tid);
        cuda_device::ptx_asm!(
            "st.relaxed.gpu.global.f32 [%0], %1;",
            in("l") z_p,
            in("f") 0.0f32,
            clobber("memory"),
        );
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = tap | if use_pre_norm_init { 0x8000_0000 } else { 0 };
    let mut lr_u = eff_rows;
    let mut lo_ctr_u = v_hc_lo_ctr as u64;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") lr_u,
        inout("+l") lo_ctr_u,
        clobber("memory"),
    );

    let use_pre_norm_p1 = !HEAD && ALLOW_FUSED_RES_NORM && (tap_u & 0x8000_0000) != 0;
    tap_u &= 0x7FFF_FFFF;

    {
        const _: () = assert!(S7C_V_HC_XN_CTR_OFF - S7C_V_HC_LO_CTR_OFF == 128);
        let xn_ctr_u = lo_ctr_u + (S7C_V_HC_XN_CTR_OFF - S7C_V_HC_LO_CTR_OFF);
        let p_base = P_BASE_DOWN;
        let x_slot = if HEAD { V_XN } else { p_base + 2 };
        let part_slot = if HEAD { V_PART } else { p_base + 3 };
        let out_slot = if HEAD { V_LO } else { p_base + 4 };
        let ctr_slot = if HEAD { V_CTR_HEAD } else { p_base + 5 };
        let scale_slot = if HEAD { A_SCALE } else { p_base + 9 };
        let ks_slot = if HEAD { A_KS_HEAD } else { p_base + 8 };
        let ctr_stride: usize = if HEAD { VERIFY_W as usize } else { 16 };
        let (mx_dw, mx_ds) = hc_down_mx_ptrs(args_u, tap_u);

        if !HEAD && hc_down_mx_slab4_enabled(args_u, tap_u) {
            // Iter-5 4-Slab Zero-`v_hc_xn_ctr` MXFP8 Trunk HC (`!HEAD`, taps `0..96`).
            let (ks4_i, loc_slab_i, mt_i, _, _, cs_i, ce_i) = hc_down_tc_map_cta_mx_slab4(bx_u);
            let wy_i = tid_u >> 5;
            let c_w0 = cs_i + wy_i;
            let (
                (mut wf0_0, mut wf0_1, mut wf0_2, mut wf0_3),
                (mut wf1_0, mut wf1_1, mut wf1_2, mut wf1_3),
                mut sc0,
            ) = if c_w0 < ce_i {
                let lane = tid_u & 31;
                let rr = lane >> 2;
                let q = lane & 3;
                let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
                let w_row0 = mx_dw.add(
                    ((mt_i * 16 + rr) as usize) * 10240
                        + ((c_w0 as usize) << 7)
                        + ((q as usize) << 5),
                );
                let ld0 = if let Some(pre) = preload {
                    if pre.valid {
                        pre.w0
                    } else {
                        super::w_ldg_v4_u64(w_row0 as *const u32)
                    }
                } else {
                    super::w_ldg_v4_u64(w_row0 as *const u32)
                };
                let ld1 = super::w_ldg_v4_u64(w_row0.add(8 * 10240) as *const u32);
                let sc_p =
                    mx_ds.add(((mt_i * 16 + sfa_lo) as usize) * 320 + ((c_w0 as usize) << 2));
                (ld0, ld1, super::tc_ld_nc_u32(sc_p as *const u32))
            } else {
                ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
            };

            const SH_MX_HI_OFF_B: u32 = 12_288;
            const _: () = assert!(
                (SH_MX_HI_OFF_B as usize) + 8192 + 256 <= super::fused::SH_VERIFY_EXT_F32 * 4
                    && 8192 <= S7C_V_SH_SLAB_WIN_WORD * 4
            );
            let sh_x_s =
                cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8);
            let sh_xs_s = sh_x_s + 8192;
            let n_lo_i = if lr_u > 8 { 8u32 } else { lr_u };
            super::fused_st_hc_norm::stage_s7c_verify_slab4_norm_e4m3(
                args_u,
                tid_u,
                tap_u,
                n_lo_i,
                0,
                ks4_i,
                loc_slab_i,
                cs_i - ks4_i * 20,
                ce_i - ks4_i * 20,
                sh_x_s,
                sh_xs_s,
                do_embed,
                fold_combine,
            );
            if lr_u > 8 {
                super::fused_st_hc_norm::stage_s7c_verify_slab4_norm_e4m3(
                    args_u,
                    tid_u,
                    tap_u,
                    lr_u - 8,
                    8,
                    ks4_i,
                    loc_slab_i,
                    cs_i - ks4_i * 20,
                    ce_i - ks4_i * 20,
                    sh_x_s + SH_MX_HI_OFF_B,
                    sh_xs_s + SH_MX_HI_OFF_B,
                    do_embed,
                    fold_combine,
                );
            }
            thread::sync_threads();

            cuda_device::ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") bx_u,
                inout("+r") tid_u,
                inout("+r") tap_u,
                inout("+r") lr_u,
                inout("+l") lo_ctr_u,
                inout("+l") wf0_0,
                inout("+l") wf0_1,
                inout("+l") wf0_2,
                inout("+l") wf0_3,
                inout("+l") wf1_0,
                inout("+l") wf1_1,
                inout("+l") wf1_2,
                inout("+l") wf1_3,
                inout("+r") sc0,
                clobber("memory"),
            );

            let (ks4, _, _, _, _, c_start, c_end) = hc_down_tc_map_cta_mx_slab4(bx_u);
            if fold_combine && tid_u == 0 {
                let slab_ctr = (lo_ctr_u
                    + (S7C_V_HC_XN_CTR_OFF - S7C_V_HC_LO_CTR_OFF)
                    + 16
                    + (ks4 as u64) * 32) as *mut u64;
                let o = atom_add_release_u64(slab_ctr, 1);
                let win = if o == 93 {
                    cuda_device::ptx_asm!(
                        "fence.acquire.gpu;\n\tst.global.u64 [%0], %1;",
                        in("l") slab_ctr,
                        in("l") 0u64,
                        clobber("memory"),
                    );
                    1u32
                } else {
                    0u32
                };
                *(cx.sh_f32(S7C_V_SH_SLAB_WIN_WORD) as *mut u32) = win;
            }

            let c_len = c_end - c_start;
            let wy = tid_u >> 5;
            if wy < c_len {
                let sh_x_m = cuda_device::shared::cvta_generic_to_shared_u32(
                    cx.sh_ext_f32(0) as *const u8,
                );
                let sh_xs_m = sh_x_m + 8192;
                let lane = tid_u & 31;
                let rr = lane >> 2;
                let q = lane & 3;
                let n_lo = if lr_u > 8 { 8u32 } else { lr_u };
                let tok_live = rr < n_lo;
                let (_, src_lane_hi) = super::tc_sfa_lane_info(lane);
                let sfb4 = if tok_live {
                    super::tc_lds_u32_s(sh_xs_m + (rr << 5) + (wy << 2))
                } else {
                    0x7F7F_7F7F
                };
                let (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                    0.0f32,
                    0.0f32,
                    0.0f32,
                    0.0f32,
                    (wf0_0, wf0_1, wf0_2, wf0_3),
                    (wf1_0, wf1_1, wf1_2, wf1_3),
                    sc0,
                    src_lane_hi,
                    sh_x_m + (wy << 10) + (lane << 2),
                    sfb4,
                    tok_live,
                    q,
                );
                let sh_red_s =
                    cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
                let red_w = sh_red_s + (wy << 9);
                let c0_tok = q << 1;
                if c0_tok < n_lo {
                    super::tc_sts_f32_s(red_w + ((c0_tok << 4) + rr) * 4, d0);
                    super::tc_sts_f32_s(red_w + ((c0_tok << 4) + rr + 8) * 4, d2);
                }
                if c0_tok + 1 < n_lo {
                    super::tc_sts_f32_s(red_w + (((c0_tok + 1) << 4) + rr) * 4, d1);
                    super::tc_sts_f32_s(red_w + (((c0_tok + 1) << 4) + rr + 8) * 4, d3);
                }
                if lr_u > 8 {
                    let n_hi = lr_u - 8;
                    let tok_live_hi = rr < n_hi;
                    let sfb4_hi = if tok_live_hi {
                        super::tc_lds_u32_s(sh_xs_m + SH_MX_HI_OFF_B + (rr << 5) + (wy << 2))
                    } else {
                        0x7F7F_7F7F
                    };
                    let (e0, e1, e2, e3) = super::tc_m16n8k32_k128_step(
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        (wf0_0, wf0_1, wf0_2, wf0_3),
                        (wf1_0, wf1_1, wf1_2, wf1_3),
                        sc0,
                        src_lane_hi,
                        sh_x_m + SH_MX_HI_OFF_B + (wy << 10) + (lane << 2),
                        sfb4_hi,
                        tok_live_hi,
                        q,
                    );
                    let red_w_hi = sh_red_s + 4096 + (wy << 9);
                    if c0_tok < n_hi {
                        super::tc_sts_f32_s(red_w_hi + ((c0_tok << 4) + rr) * 4, e0);
                        super::tc_sts_f32_s(red_w_hi + ((c0_tok << 4) + rr + 8) * 4, e2);
                    }
                    if c0_tok + 1 < n_hi {
                        super::tc_sts_f32_s(red_w_hi + (((c0_tok + 1) << 4) + rr) * 4, e1);
                        super::tc_sts_f32_s(red_w_hi + (((c0_tok + 1) << 4) + rr + 8) * 4, e3);
                    }
                }
            }
            thread::sync_threads();

            if fold_combine && *(cx.sh_f32(S7C_V_SH_SLAB_WIN_WORD) as *const u32) != 0 {
                cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                super::fused_st_hc_norm::run_s7c_verify_slab4_res_writeback(
                    args_u, tid_u, lr_u, ks4,
                );
                thread::sync_threads();
            }

            if tid_u < 32 {
                let mut w_args = args_u;
                let mut w_bx = bx_u;
                let mut w_tid = tid_u;
                let mut w_lr = lr_u;
                let mut w_lo_ctr = lo_ctr_u;
                cuda_device::ptx_asm!(
                    "",
                    inout("+l") w_args,
                    inout("+r") w_bx,
                    inout("+r") w_tid,
                    inout("+r") w_lr,
                    inout("+l") w_lo_ctr,
                    clobber("memory"),
                );
                let (_, _, mt_e, loc_e, n_cta_e, cs_e, ce_e) = hc_down_tc_map_cta_mx_slab4(w_bx);
                let c_len_e = ce_e - cs_e;
                let sh_red_e =
                    cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
                let part_base = arg_u64(w_args, part_slot) as *mut f32;
                let ks_part = 20usize;
                let part_cta_words = if w_lr > 8 { 256usize } else { 128usize };
                let r_loc = w_tid & 15;
                let t_half = w_tid >> 4;
                let p_cta =
                    part_base.add(((mt_e as usize) * ks_part + (loc_e as usize)) * part_cta_words);
                let n_lo_e = if w_lr > 8 { 8u32 } else { w_lr };
                let mut tok = t_half;
                while tok < n_lo_e {
                    let base_r = sh_red_e + ((tok << 4) + r_loc) * 4;
                    let mut sum = super::tc_lds_f32_s(base_r);
                    sum += super::tc_lds_f32_s(base_r + 512);
                    sum += super::tc_lds_f32_s(base_r + 1024);
                    sum += super::tc_lds_f32_s(base_r + 1536);
                    if c_len_e > 4 {
                        sum += super::tc_lds_f32_s(base_r + 2048);
                    }
                    *p_cta.add(((tok << 4) + r_loc) as usize) = sum;
                    tok += 2;
                }
                if w_lr > 8 {
                    let n_hi_e = w_lr - 8;
                    let mut t_rel = t_half;
                    while t_rel < n_hi_e {
                        let base_r = sh_red_e + 4096 + ((t_rel << 4) + r_loc) * 4;
                        let mut sum = super::tc_lds_f32_s(base_r);
                        sum += super::tc_lds_f32_s(base_r + 512);
                        sum += super::tc_lds_f32_s(base_r + 1024);
                        sum += super::tc_lds_f32_s(base_r + 1536);
                        if c_len_e > 4 {
                            sum += super::tc_lds_f32_s(base_r + 2048);
                        }
                        *p_cta.add((((t_rel + 8) << 4) + r_loc) as usize) = sum;
                        t_rel += 2;
                    }
                }
                cuda_device::ptx_asm!(
                    "fence.acq_rel.cta; bar.warp.sync 0xffffffff;",
                    clobber("memory"),
                );
                let is_win = if w_tid == 0 {
                    let ctr = arg_u64(w_args, ctr_slot) as *mut u64;
                    let slot = ctr.add((mt_e * 4) as usize * ctr_stride + 1);
                    let old = atom_add_release_u64(slot, 1);
                    if old == (n_cta_e as u64) - 1 {
                        cuda_device::ptx_asm!(
                            "fence.acquire.gpu;\n\tst.global.u64 [%0], %1;",
                            in("l") slot,
                            in("l") 0u64,
                            clobber("memory"),
                        );
                        1u32
                    } else {
                        0u32
                    }
                } else {
                    0u32
                };
                if warp::shuffle(is_win, 0) != 0 {
                    cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    let p_mt = part_base.add((mt_e as usize) * ks_part * part_cta_words);
                    let out_base = arg_u64(w_args, out_slot) as *mut f32;
                    let out_stride = arg_u64(w_args, p_base + 12) as usize;
                    let half_scale = f32::from_bits(arg_u64(w_args, scale_slot) as u32) * 0.5f32;
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    let mut a3 = 0.0f32;
                    let t0 = t_half;
                    let t1 = t_half + 2;
                    let t2 = t_half + 4;
                    let t3 = t_half + 6;
                    let mut li = 0u32;
                    while li < n_cta_e {
                        let pl = p_mt.add((li as usize) * part_cta_words);
                        if t0 < n_lo_e {
                            a0 += *pl.add(((t0 << 4) + r_loc) as usize);
                        }
                        if t1 < n_lo_e {
                            a1 += *pl.add(((t1 << 4) + r_loc) as usize);
                        }
                        if n_lo_e > 4 {
                            if t2 < n_lo_e {
                                a2 += *pl.add(((t2 << 4) + r_loc) as usize);
                            }
                            if t3 < n_lo_e {
                                a3 += *pl.add(((t3 << 4) + r_loc) as usize);
                            }
                        }
                        li += 1;
                    }
                    macro_rules! store_lo_slab4 {
                        ($tv:expr, $av:expr) => {{
                            if $tv < w_lr {
                                let dst = out_base.add(
                                    ($tv as usize) * out_stride + (mt_e * 16 + r_loc) as usize,
                                );
                                *dst = hc_silu_scaled($av, half_scale);
                            }
                        }};
                    }
                    store_lo_slab4!(t0, a0);
                    store_lo_slab4!(t1, a1);
                    if n_lo_e > 4 {
                        store_lo_slab4!(t2, a2);
                        store_lo_slab4!(t3, a3);
                    }
                    if w_lr > 8 {
                        let mut b0 = 0.0f32;
                        let mut b1 = 0.0f32;
                        let mut b2 = 0.0f32;
                        let mut b3 = 0.0f32;
                        let t4 = t_half + 8;
                        let t5 = t_half + 10;
                        let t6 = t_half + 12;
                        let t7 = t_half + 14;
                        let mut li2 = 0u32;
                        while li2 < n_cta_e {
                            let pl = p_mt.add((li2 as usize) * part_cta_words);
                            if t4 < w_lr {
                                b0 += *pl.add(((t4 << 4) + r_loc) as usize);
                            }
                            if t5 < w_lr {
                                b1 += *pl.add(((t5 << 4) + r_loc) as usize);
                            }
                            if w_lr > 12 {
                                if t6 < w_lr {
                                    b2 += *pl.add(((t6 << 4) + r_loc) as usize);
                                }
                                if t7 < w_lr {
                                    b3 += *pl.add(((t7 << 4) + r_loc) as usize);
                                }
                            }
                            li2 += 1;
                        }
                        store_lo_slab4!(t4, b0);
                        store_lo_slab4!(t5, b1);
                        if w_lr > 12 {
                            store_lo_slab4!(t6, b2);
                            store_lo_slab4!(t7, b3);
                        }
                    }
                    cuda_device::ptx_asm!(
                        "fence.acq_rel.cta; bar.warp.sync 0xffffffff;",
                        clobber("memory"),
                    );
                    if w_tid == 0 {
                        cuda_device::ptx_asm!(
                            "red.release.gpu.global.add.u64 [%0], %1;",
                            in("l") w_lo_ctr,
                            in("l") 4u64,
                            clobber("memory"),
                        );
                    }
                }
            }
        } else {
            // 1-wave MXFP8 `m16n8k32` (`QMMA.SF`) Verify/Batch Phase-2 `hc_down` (`HEAD` or non-slab4).
            let tc_active = if HEAD {
                bx_u < 200
            } else {
                hc_down_tc_map_cta_mx_s7c(bx_u).0
            };
            macro_rules! map_s7c_down {
                ($bx:expr) => {{
                    if HEAD {
                        hc_down_tc_map_cta_mx::<true>($bx)
                    } else {
                        let (_, mt, loc, n_cta, cs, ce) = hc_down_tc_map_cta_mx_s7c($bx);
                        (mt, loc, n_cta, cs, ce)
                    }
                }};
            }

            let (
                (mut wf0_0, mut wf0_1, mut wf0_2, mut wf0_3),
                (mut wf1_0, mut wf1_1, mut wf1_2, mut wf1_3),
                mut sc0,
            ) = if use_pre_norm_p1 {
                let (w0, w1, sc) = if tc_active {
                    let (mt, _, _, c_start, c_end) = map_s7c_down!(bx_u);
                    let wy = tid_u >> 5;
                    let c_w0 = c_start + wy;
                    if c_w0 < c_end {
                        let lane = tid_u & 31;
                        let rr = lane >> 2;
                        let q = lane & 3;
                        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
                        let w_row0 = mx_dw.add(
                            ((mt * 16 + rr) as usize) * 10240
                                + ((c_w0 as usize) << 7)
                                + ((q as usize) << 5),
                        );
                        let ld0 = if let Some(pre) = preload {
                            if pre.valid {
                                pre.w0
                            } else {
                                super::w_ldg_v4_u64_l2ef(w_row0 as *const u32)
                            }
                        } else {
                            super::w_ldg_v4_u64_l2ef(w_row0 as *const u32)
                        };
                        let ld1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 10240) as *const u32);
                        let sc_p = mx_ds
                            .add(((mt * 16 + sfa_lo) as usize) * 320 + ((c_w0 as usize) << 2));
                        (ld0, ld1, super::tc_ld_nc_u32(sc_p as *const u32))
                    } else {
                        ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
                    }
                } else {
                    ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
                };
                if tid_u < 32 {
                    let cur_off = (S7C_V_HC_SUMSQ_OFF - S7C_V_HC_LO_CTR_OFF)
                        + if tap_u >= super::fused::HC_FFN_TAP {
                            128
                        } else {
                            0
                        };
                    let ssq_p = ((lo_ctr_u + cur_off) as *const f32).add(tid_u as usize);
                    let ssq: f32;
                    cuda_device::ptx_asm!(
                        "ld.relaxed.gpu.global.f32 %0, [%1];",
                        out("=f") ssq,
                        in("l") ssq_p,
                        clobber("memory"),
                    );
                    let eps = f32::from_bits(arg_u64(args_u, HC_NORM_EPS_SLOT) as u32);
                    *(cx.sh_f32(S7C_V_SH_SCALE_WORD + tid_u as usize) as *mut f32) =
                        super::fused_st_hc_norm::hc_inv_rms_2560(ssq, eps);
                }
                thread::sync_threads();
                (w0, w1, sc)
            } else {
                let is_norm_slot = (bx_u % 11 == 0) && (bx_u < 352);
                let norm_idx = bx_u / 11;
                let phase1_active = is_norm_slot && (do_embed || norm_idx < lr_u * 4);
                if phase1_active {
                if tc_active {
                    let (mt_p, _, _, cs_p, ce_p) = map_s7c_down!(bx_u);
                    let c_pf = cs_p + (tid_u >> 5);
                    if c_pf < ce_p {
                        let lane_p = tid_u & 31;
                        let rr_p = lane_p >> 2;
                        let q_p = lane_p & 3;
                        if q_p == 0 {
                            let (sfa_lo_p, _) = super::tc_sfa_lane_info(lane_p);
                            let (dw_p, ds_p) = hc_down_mx_ptrs(args_u, tap_u);
                            let wp_p = dw_p.add(
                                ((mt_p * 16 + rr_p) as usize) * 10240 + ((c_pf as usize) << 7),
                            );
                            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_p);
                            cuda_device::ptx_asm!(
                                "prefetch.global.L2 [%0];",
                                in("l") wp_p.add(8 * 10240),
                            );
                            let sp_p = ds_p.add(
                                ((mt_p * 16 + sfa_lo_p) as usize) * 320 + ((c_pf as usize) << 2),
                            );
                            cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") sp_p);
                        }
                    }
                }
                if do_embed {
                    super::fused_st_hc_norm::run_s7c_verify_embed_norm_cta(
                        cx, args_u, norm_idx, tid_u, lr_u,
                    );
                    if lr_u > VERIFY_W {
                        thread::sync_threads();
                        super::fused_st_hc_norm::run_s7c_verify_embed_norm_cta(
                            cx,
                            args_u,
                            norm_idx + 32,
                            tid_u,
                            lr_u,
                        );
                    }
                } else {
                    super::fused_st_hc_norm::run_s7c_verify_norm_cta::<HEAD>(
                        cx,
                        args_u,
                        norm_idx,
                        tid_u,
                        tap_u,
                        lr_u,
                        fold_combine,
                    );
                    if lr_u > VERIFY_W && norm_idx + 32 < lr_u * 4 {
                        thread::sync_threads();
                        super::fused_st_hc_norm::run_s7c_verify_norm_cta::<HEAD>(
                            cx,
                            args_u,
                            norm_idx + 32,
                            tid_u,
                            tap_u,
                            lr_u,
                            fold_combine,
                        );
                    }
                }
                thread::sync_threads();
                if tid_u == 0 {
                    cuda_device::ptx_asm!(
                        "red.release.gpu.global.add.u64 [%0], 1;",
                        in("l") xn_ctr_u,
                        clobber("memory"),
                    );
                }
                let (wf0, wf1, sc) = if tc_active {
                    let (mt, _, _, c_start, c_end) = map_s7c_down!(bx_u);
                    let wy = tid_u >> 5;
                    let c_w0 = c_start + wy;
                    if c_w0 < c_end {
                        let lane = tid_u & 31;
                        let rr = lane >> 2;
                        let q = lane & 3;
                        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
                        let (dw_l, ds_l) = hc_down_mx_ptrs(args_u, tap_u);
                        let w_row0 = dw_l.add(
                            ((mt * 16 + rr) as usize) * 10240
                                + ((c_w0 as usize) << 7)
                                + ((q as usize) << 5),
                        );
                        let sc_p = ds_l
                            .add(((mt * 16 + sfa_lo) as usize) * 320 + ((c_w0 as usize) << 2));
                        (
                            super::w_ldg_v4_u64_l2ef(w_row0 as *const u32),
                            super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 10240) as *const u32),
                            super::tc_ld_nc_u32(sc_p as *const u32),
                        )
                    } else {
                        ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
                    }
                } else {
                    if !HEAD {
                        prefetch_hc_up_cta_l2(args_u, bx_u, tid_u, tap_u);
                    }
                    ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
                };
                if tid_u == 0 {
                    let tgt = *(cx.sh_f32(S7C_V_SH_XN_TGT_WORD) as *const u64);
                    while super::ld_relaxed_gpu_u64(xn_ctr_u as *const u64) < tgt {}
                }
                thread::sync_threads();
                cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                (wf0, wf1, sc)
            } else {
                if tid_u == 0 {
                    cuda_device::ptx_asm!(
                        "red.release.gpu.global.add.u64 [%0], 1;",
                        in("l") xn_ctr_u,
                        clobber("memory"),
                    );
                }
                let (a0, a1, asc) = if tc_active {
                    let (mt, _, _, c_start, c_end) = map_s7c_down!(bx_u);
                    let wy = tid_u >> 5;
                    let c_w0 = c_start + wy;
                    if c_w0 < c_end {
                        let lane = tid_u & 31;
                        let rr = lane >> 2;
                        let q = lane & 3;
                        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
                        let w_row0 = mx_dw.add(
                            ((mt * 16 + rr) as usize) * 10240
                                + ((c_w0 as usize) << 7)
                                + ((q as usize) << 5),
                        );
                        let ld0 = if let Some(pre) = preload {
                            if pre.valid {
                                pre.w0
                            } else {
                                super::w_ldg_v4_u64_l2ef(w_row0 as *const u32)
                            }
                        } else {
                            super::w_ldg_v4_u64_l2ef(w_row0 as *const u32)
                        };
                        let ld1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 10240) as *const u32);
                        let sc_p = mx_ds
                            .add(((mt * 16 + sfa_lo) as usize) * 320 + ((c_w0 as usize) << 2));
                        (ld0, ld1, super::tc_ld_nc_u32(sc_p as *const u32))
                    } else {
                        ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
                    }
                } else {
                    if !HEAD {
                        prefetch_hc_up_cta_l2(args_u, bx_u, tid_u, tap_u);
                    }
                    ((0, 0, 0, 0), (0, 0, 0, 0), 0x7F7F_7F7F)
                };
                if tid_u == 0 {
                    let tgt = *(cx.sh_f32(S7C_V_SH_XN_TGT_WORD) as *const u64);
                    while super::ld_relaxed_gpu_u64(xn_ctr_u as *const u64) < tgt {}
                }
                thread::sync_threads();
                cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                (a0, a1, asc)
            }
            };

            if tc_active {
                cuda_device::ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") bx_u,
                    inout("+r") tid_u,
                    inout("+r") tap_u,
                    inout("+r") lr_u,
                    inout("+l") lo_ctr_u,
                    inout("+l") wf0_0,
                    inout("+l") wf0_1,
                    inout("+l") wf0_2,
                    inout("+l") wf0_3,
                    inout("+l") wf1_0,
                    inout("+l") wf1_1,
                    inout("+l") wf1_2,
                    inout("+l") wf1_3,
                    inout("+r") sc0,
                    clobber("memory"),
                );

                const SH_MX_HI_OFF_B: u32 = 12_288;
                {
                    let (_, _, _, c_start_st, c_end_st) = map_s7c_down!(bx_u);
                    let c_len_st = c_end_st - c_start_st;
                    let sh_x_st = cuda_device::shared::cvta_generic_to_shared_u32(
                        cx.sh_ext_f32(0) as *const u8,
                    );
                    let sh_xs_st = sh_x_st + 8192;
                    let n_lo_st = if lr_u > 8 { 8u32 } else { lr_u };
                    let use_pre_norm_st = !HEAD
                        && ALLOW_FUSED_RES_NORM
                        && *(cx.sh_f32(S7C_V_SH_PRE_NORM_WORD) as *const u32) != 0;
                    if use_pre_norm_st {
                        let res_base = arg_u64(args_u, HC_NORM_RES_SLOT) as *const f32;
                        let res_stride = arg_u64(args_u, HC_NORM_RES_STRIDE_SLOT) as u32;
                        let norm_w = super::fused_st_hc_norm::norm_table_entry(
                            arg_u64(args_u, HC_NORM_W_TAB_SLOT) as *const u64,
                            tap_u,
                        ) as *const f32;
                        let sh_scale_p = cx.sh_f32(S7C_V_SH_SCALE_WORD) as *const f32;
                        hc_down_stage_res_norm_e4m3_dyn(
                            res_base,
                            norm_w,
                            sh_scale_p,
                            res_stride,
                            c_start_st << 7,
                            c_len_st << 2,
                            n_lo_st,
                            sh_x_st,
                            sh_xs_st,
                            tid_u,
                        );
                    } else {
                        let x_base = arg_u64(args_u, x_slot) as *const f32;
                        let x_stride = if HEAD {
                            10240u32
                        } else {
                            arg_u64(args_u, p_base + 11) as u32
                        };
                        hc_down_stage_x_e4m3_dyn(
                            x_base,
                            x_stride,
                            c_start_st << 7,
                            c_len_st << 2,
                            n_lo_st,
                            sh_x_st,
                            sh_xs_st,
                            tid_u,
                        );
                        if lr_u > 8 {
                            hc_down_stage_x_e4m3_dyn(
                                x_base.add(8usize * (x_stride as usize)),
                                x_stride,
                                c_start_st << 7,
                                c_len_st << 2,
                                lr_u - 8,
                                sh_x_st + SH_MX_HI_OFF_B,
                                sh_xs_st + SH_MX_HI_OFF_B,
                                tid_u,
                            );
                        }
                    }
                }
                thread::sync_threads();
                cuda_device::ptx_asm!(
                    "",
                    inout("+r") bx_u,
                    inout("+r") lr_u,
                    clobber("memory"),
                );

                let (_, _, _, c_start, c_end) = map_s7c_down!(bx_u);
                let c_len = c_end - c_start;
                let wy = tid_u >> 5;
                if wy < c_len {
                    let sh_x_s = cuda_device::shared::cvta_generic_to_shared_u32(
                        cx.sh_ext_f32(0) as *const u8,
                    );
                    let sh_xs_s = sh_x_s + 8192;
                    let lane = tid_u & 31;
                    let rr = lane >> 2;
                    let q = lane & 3;
                    let n_lo = if lr_u > 8 { 8u32 } else { lr_u };
                    let tok_live = rr < n_lo;
                    let (_, src_lane_hi) = super::tc_sfa_lane_info(lane);
                    let sfb4 = if tok_live {
                        super::tc_lds_u32_s(sh_xs_s + (rr << 5) + (wy << 2))
                    } else {
                        0x7F7F_7F7F
                    };
                    let (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        0.0f32,
                        (wf0_0, wf0_1, wf0_2, wf0_3),
                        (wf1_0, wf1_1, wf1_2, wf1_3),
                        sc0,
                        src_lane_hi,
                        sh_x_s + (wy << 10) + (lane << 2),
                        sfb4,
                        tok_live,
                        q,
                    );
                    let sh_red_s = cuda_device::shared::cvta_generic_to_shared_u32(
                        cx.sh_f32(0) as *const u8,
                    );
                    let red_w = sh_red_s + (wy << 9);
                    let c0_tok = q << 1;
                    if c0_tok < n_lo {
                        super::tc_sts_f32_s(red_w + ((c0_tok << 4) + rr) * 4, d0);
                        super::tc_sts_f32_s(red_w + ((c0_tok << 4) + rr + 8) * 4, d2);
                    }
                    if c0_tok + 1 < n_lo {
                        super::tc_sts_f32_s(red_w + (((c0_tok + 1) << 4) + rr) * 4, d1);
                        super::tc_sts_f32_s(red_w + (((c0_tok + 1) << 4) + rr + 8) * 4, d3);
                    }
                    if lr_u > 8 {
                        let n_hi = lr_u - 8;
                        let tok_live_hi = rr < n_hi;
                        let sfb4_hi = if tok_live_hi {
                            super::tc_lds_u32_s(sh_xs_s + SH_MX_HI_OFF_B + (rr << 5) + (wy << 2))
                        } else {
                            0x7F7F_7F7F
                        };
                        let (e0, e1, e2, e3) = super::tc_m16n8k32_k128_step(
                            0.0f32,
                            0.0f32,
                            0.0f32,
                            0.0f32,
                            (wf0_0, wf0_1, wf0_2, wf0_3),
                            (wf1_0, wf1_1, wf1_2, wf1_3),
                            sc0,
                            src_lane_hi,
                            sh_x_s + SH_MX_HI_OFF_B + (wy << 10) + (lane << 2),
                            sfb4_hi,
                            tok_live_hi,
                            q,
                        );
                        let red_w_hi = sh_red_s + 4096 + (wy << 9);
                        if c0_tok < n_hi {
                            super::tc_sts_f32_s(red_w_hi + ((c0_tok << 4) + rr) * 4, e0);
                            super::tc_sts_f32_s(red_w_hi + ((c0_tok << 4) + rr + 8) * 4, e2);
                        }
                        if c0_tok + 1 < n_hi {
                            super::tc_sts_f32_s(red_w_hi + (((c0_tok + 1) << 4) + rr) * 4, e1);
                            super::tc_sts_f32_s(red_w_hi + (((c0_tok + 1) << 4) + rr + 8) * 4, e3);
                        }
                    }
                }
                thread::sync_threads();

                {
                    let mut w_args = args_u;
                    let mut w_bx = bx_u;
                    let mut w_tid = tid_u;
                    let mut w_lr = lr_u;
                    let mut w_lo_ctr = lo_ctr_u;
                    let mut w_tap = tap_u;
                    cuda_device::ptx_asm!(
                        "",
                        inout("+l") w_args,
                        inout("+r") w_bx,
                        inout("+r") w_tid,
                        inout("+r") w_lr,
                        inout("+l") w_lo_ctr,
                        inout("+r") w_tap,
                        clobber("memory"),
                    );
                    let (mt_e, loc_e, n_cta_e, _cs_e, _ce_e) = map_s7c_down!(w_bx);
                    let sh_red_e = cuda_device::shared::cvta_generic_to_shared_u32(
                        cx.sh_f32(0) as *const u8,
                    );
                    let part_base = arg_u64(w_args, part_slot) as *mut f32;
                    let ks_part = if HEAD {
                        arg_u64(w_args, ks_slot) as usize
                    } else {
                        20usize
                    };
                    let part_cta_words = if w_lr > 8 { 256usize } else { 128usize };
                    let p_cta = part_base
                        .add(((mt_e as usize) * ks_part + (loc_e as usize)) * part_cta_words);
                    let n_lo_e = if w_lr > 8 { 8u32 } else { w_lr };
                    if w_tid < 128 {
                        let tok = w_tid >> 4;
                        let r_loc = w_tid & 15;
                        if tok < n_lo_e {
                            let base_r = sh_red_e + ((tok << 4) + r_loc) * 4;
                            let mut sum = super::tc_lds_f32_s(base_r);
                            sum += super::tc_lds_f32_s(base_r + 512);
                            sum += super::tc_lds_f32_s(base_r + 1024);
                            sum += super::tc_lds_f32_s(base_r + 1536);
                            sum += super::tc_lds_f32_s(base_r + 2048);
                            sum += super::tc_lds_f32_s(base_r + 2560);
                            sum += super::tc_lds_f32_s(base_r + 3072);
                            sum += super::tc_lds_f32_s(base_r + 3584);
                            super::st_cg_f32(p_cta.add(((tok << 4) + r_loc) as usize), sum);
                        }
                        if w_lr > 8 && tok + 8 < w_lr {
                            let t_rel = tok;
                            let base_r = sh_red_e + 4096 + ((t_rel << 4) + r_loc) * 4;
                            let mut sum = super::tc_lds_f32_s(base_r);
                            sum += super::tc_lds_f32_s(base_r + 512);
                            sum += super::tc_lds_f32_s(base_r + 1024);
                            sum += super::tc_lds_f32_s(base_r + 1536);
                            sum += super::tc_lds_f32_s(base_r + 2048);
                            sum += super::tc_lds_f32_s(base_r + 2560);
                            sum += super::tc_lds_f32_s(base_r + 3072);
                            sum += super::tc_lds_f32_s(base_r + 3584);
                            super::st_cg_f32(p_cta.add((((t_rel + 8) << 4) + r_loc) as usize), sum);
                        }
                    }
                    thread::sync_threads();
                    if w_tid == 0 {
                        let ctr = arg_u64(w_args, ctr_slot) as *mut u64;
                        let slot = ctr.add((mt_e * 4) as usize * ctr_stride + 1);
                        let old = atom_add_release_u64(slot, 1);
                        let win = if old == (n_cta_e as u64) - 1 {
                            cuda_device::ptx_asm!(
                                "fence.acquire.gpu;\n\tst.global.u64 [%0], %1;",
                                in("l") slot,
                                in("l") 0u64,
                                clobber("memory"),
                            );
                            1u32
                        } else {
                            0u32
                        };
                        *(cx.sh_f32(S7C_V_SH_SLAB_WIN_WORD) as *mut u32) = win;
                    }
                    thread::sync_threads();
                    if *(cx.sh_f32(S7C_V_SH_SLAB_WIN_WORD) as *const u32) != 0 {
                        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                        if !HEAD {
                            prefetch_hc_up_cta_l2(w_args, w_bx, w_tid, w_tap);
                        }
                        let p_mt = part_base.add((mt_e as usize) * ks_part * part_cta_words);
                        let out_base = arg_u64(w_args, out_slot) as *mut f32;
                        let out_stride = if HEAD {
                            320usize
                        } else {
                            arg_u64(w_args, p_base + 12) as usize
                        };
                        let half_scale = f32::from_bits(arg_u64(w_args, scale_slot) as u32) * 0.5f32;
                        let tv = w_tid >> 4;
                        let r_loc = w_tid & 15;
                        if tv < w_lr {
                            let row_off = ((tv << 4) + r_loc) as usize;
                            let acc = if n_cta_e == 10 {
                                let p0 = ld_cg_f32(p_mt.add(row_off));
                                let p1 = ld_cg_f32(p_mt.add(part_cta_words + row_off));
                                let p2 = ld_cg_f32(p_mt.add(2 * part_cta_words + row_off));
                                let p3 = ld_cg_f32(p_mt.add(3 * part_cta_words + row_off));
                                let p4 = ld_cg_f32(p_mt.add(4 * part_cta_words + row_off));
                                let p5 = ld_cg_f32(p_mt.add(5 * part_cta_words + row_off));
                                let p6 = ld_cg_f32(p_mt.add(6 * part_cta_words + row_off));
                                let p7 = ld_cg_f32(p_mt.add(7 * part_cta_words + row_off));
                                let p8 = ld_cg_f32(p_mt.add(8 * part_cta_words + row_off));
                                let p9 = ld_cg_f32(p_mt.add(9 * part_cta_words + row_off));
                                ((((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7) + p8) + p9
                            } else {
                                let mut acc_l = 0.0f32;
                                let mut li = 0u32;
                                while li < n_cta_e {
                                    let pl = p_mt.add((li as usize) * part_cta_words);
                                    acc_l += ld_cg_f32(pl.add(row_off));
                                    li += 1;
                                }
                                acc_l
                            };
                            let dst = out_base.add(
                                (tv as usize) * out_stride + (mt_e * 16 + r_loc) as usize,
                            );
                            if HEAD && !super::fused::MERGE_M4_LANDED {
                                *dst = acc;
                            } else {
                                *dst = hc_silu_scaled(acc, half_scale);
                            }
                        }
                        thread::sync_threads();
                        if w_tid == 0 {
                            cuda_device::ptx_asm!(
                                "red.release.gpu.global.add.u64 [%0], %1;",
                                in("l") w_lo_ctr,
                                in("l") 4u64,
                                clobber("memory"),
                            );
                        }
                    }
                }
            }
        }
    }

    let mut up_args = args_u;
    let mut up_bx = bx_u;
    let mut up_tid = tid_u;
    let mut up_tap = tap_u;
    let mut up_lr = lr_u;
    let mut up_lo_ctr = lo_ctr_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") up_args,
        inout("+r") up_bx,
        inout("+r") up_tid,
        inout("+r") up_tap,
        inout("+r") up_lr,
        inout("+l") up_lo_ctr,
        clobber("memory"),
    );

    super::fused_st_hc_up::run_s7c_verify_after_down::<HEAD, ALLOW_FUSED_RES_NORM>(
        cx,
        up_args,
        up_bx,
        up_tid,
        up_tap,
        up_lr,
        up_lo_ctr as *mut u64,
    );

    if !HEAD && up_tap == super::fused::HC_FFN_TAP {
        const PR_WIN_BASE: usize = 38 * super::fused::ARG_STRIDE;
        if cx.a64(PR_WIN_BASE) != 0 && cx.a64(PR_WIN_BASE + 2) != 0 {
            cuda_device::ptx_asm!("", clobber("memory"));
            let ple_w = if up_lr <= VERIFY_W { VERIFY_W } else { up_lr };
            super::fused_st_ple_gather::run_pre_overlap_at_w(cx, 32, ple_w);
        }
    }
}

/// Fused Verify/Batch HC (`[embed +] hc_norm + hc_down + hc_up`, `3 -> 1` grid barrier across
/// all 97 taps, native MXFP8 `QMMA.SF` only).
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_norm_down_up<const ALLOW_FUSED_RES_NORM: bool>(
    cx: &Ctx,
    tap: u32,
    live_rows: u32,
    s7c_v_base: u64,
    from_embed: bool,
    preload: Option<HcDownPreload>,
) {
    if cx.is_barrier_walk() {
        return;
    }
    if tap > HEAD_TAP {
        refuse_unfilled_window();
    }
    if tap == HEAD_TAP {
        run_s7c_verify_norm_down_up_impl::<true, false>(
            cx, tap, live_rows, s7c_v_base, false, preload,
        );
    } else {
        run_s7c_verify_norm_down_up_impl::<false, ALLOW_FUSED_RES_NORM>(
            cx, tap, live_rows, s7c_v_base, from_embed, preload,
        );
    }
}

const fn pre_tap_out_of_domain(l: u32) -> bool {
    l >= HEAD_TAP
}
const PREFILL_TAP_LAST: u32 = super::fused::HC_FFN_TAP + 47;
const HC_DOWN_TABLE_U64: usize = 97;
const _: () = assert!(HEAD_TAP as usize + 1 == HC_DOWN_TABLE_U64);
const _: () = assert!(PREFILL_TAP_LAST == 95 && HEAD_TAP == 96);
const _: () = assert!(!pre_tap_out_of_domain(0) && !pre_tap_out_of_domain(PREFILL_TAP_LAST));
const _: () = assert!(pre_tap_out_of_domain(HEAD_TAP));
const _: () = assert!(A_DOWN == super::fused::S_HC_DOWN as usize * super::fused::ARG_STRIDE);
const _: () = assert!(V_PART - A_DOWN == 35 && V_PART < A_DOWN + super::fused::ARG_STRIDE);
const _: () = assert!(GRID.0 as usize * 4 == 320 && GRID.1 == 20);
pub const SH_BASE: usize = 1024;
const _: () = assert!(SH_BASE == 1024 && SH_F32 == 1026 && SH_F32 <= 1028);
const _: () = assert!(2 * BLOCK == super::fused::FUSED_THREADS);
