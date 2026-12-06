// Stage `dq_out_proj` (drafter id 77, slots 4928..4991). Contract: ../fused.rs.
//
// Blackwell native MXFP8 (`m16n8k32`) Stage-7D fused `out_proj + conv2_finish_attn + vec_add_attn`
// + `D_CTR_OUT[l]` release:
//   - Zero-split-K, zero-atomic, zero-`d_dense_part` 376-CTA 8-row half-MMA (`6..7` rows/CTA,
//     97.3% SM balance across all 188 SMs, `2 x 2048`-col Bank-0 chunks, `18,976 B <= 24,576 B`).
//   - Supports both single-session (`1..=8`) and multi-agent (`1..=16`) blocks in `<= 8`-token
//     chunks, parking `s_prev[0..n_rows]` in Bank-0 `[4736..4744)` for exact cross-chunk conv2.
//   - Native MXFP8 pair (`W94_DRAFT_MXFP8_TBL[4 + l*10 + 2 .. +4]`) mandatory; traps via
//     `super::refuse_trap()` if missing or misaligned.

use super::dflash2::{DFLASH2_HIDDEN_SIZE, DFLASH2_NUM_LAYERS, DFLASH2_Q_DIM};
use super::fused::{Ctx, FUSED_CTAS};
use cuda_device::ptx_asm;

/// Grid metadata preserved for contract checks (`GRID=(320,1)`, `BLOCK=256`).
pub const GRID: (u32, u32) = (320, 1);
/// All 256 fused CTA threads run (8 warps/CTA).
pub const BLOCK: usize = 256;
/// `20,480 B` (`5,120` f32 words <= `24,576 B`): `[0..4096)` E4M3 `x` (`16,384 B`)
/// + `[4096..4224)` UE8M0 `xs` (`512 B`) + `[4224..4736)` 8-warp MMA reduction (`2,048 B`)
/// + `[4736..4744)` cross-chunk `s_prev` (`32 B`) strictly within Bank-0 SMEM.
pub const SH_F32: usize = 5120;
const _: () = assert!(SH_F32 <= super::fused::SH_F32 && SH_F32 <= super::fused::ARENA_WIRED_MAX);

/// Cross-set slots validated for in-register `conv2_finish + vec_add`.
const A69_COEF: usize = super::fused::D_CONV2_STEP as usize * super::fused::ARG_STRIDE + 2;
const A69_ATTN_BASE: usize = super::fused::D_CONV2_STEP as usize * super::fused::ARG_STRIDE + 8;
const A89_RESIDUAL: usize = super::fused::D_VEC_ADD as usize * super::fused::ARG_STRIDE;
const _: () = assert!(A69_COEF == 4418 && A69_ATTN_BASE == 4424 && A89_RESIDUAL == 5696);

/// Drafter stage id (`D_OUT_PROJ = 77`).
const SID: usize = super::fused::D_OUT_PROJ as usize;
const BASE: usize = SID * super::fused::ARG_STRIDE;
const A_ATTN: usize = BASE + 0;
const A_B: usize = BASE + 3;

const _: () = assert!(super::fused::ARG_STRIDE == 64);
const _: () = assert!(SID >= 64 && SID < 96);
const _: () = assert!(BASE == 4928);
const _: () = assert!(A_B < (SID + 1) * super::fused::ARG_STRIDE);
const _: () = assert!(GRID.0 as usize * (BLOCK / 32) == DFLASH2_HIDDEN_SIZE);
const _: () = assert!(DFLASH2_Q_DIM == 4096 && DFLASH2_HIDDEN_SIZE == 2560);

/// Stage-7D draft counter offsets off `dp = dt[MG_D_DENSE_PART]` for post-barrier
/// `D_CTR_OUT[l]` release (`0` live `sig_u` GPRs across `run_s7c_fused_conv_add_sig`).
const D_CTR_BASE_OFF_BYTES_LOCAL: u64 = 7_405_568;
const D_CTR_OUT_OFF_LOCAL: u64 = 10_112;
const _: () = assert!(
    D_CTR_BASE_OFF_BYTES_LOCAL == super::fused_draft::D_CTR_BASE_OFF_BYTES
        && D_CTR_OUT_OFF_LOCAL == super::fused_draft::D_CTR_OUT_OFF
);

#[inline(always)]
unsafe fn op_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

#[inline(always)]
unsafe fn op_prefetch_l2(p: *const u8) {
    ptx_asm!("prefetch.global.L2 [%0];", in("l") p as u64);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn out_proj_tc_s7c(
    cx: &Ctx,
    s_args: u64,
    s_l: u32,
    wait_u: u64,
    wait_t: u32,
    bx: u32,
    tid: u32,
    block_size: u32,
) {
    let r_start = (bx * (DFLASH2_HIDDEN_SIZE as u32)) / (FUSED_CTAS as u32);
    let r_end = ((bx + 1) * (DFLASH2_HIDDEN_SIZE as u32)) / (FUSED_CTAS as u32);
    let n_rows = r_end - r_start; // strictly 6 or 7

    // Zero-GPR L2 pre-warm of BOTH K-chunks of MXFP8 `o_proj` weights + UE8M0 scales
    // before waiting on `D_CTR_ATTN[l]`.
    {
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let group_id = lane >> 2;
        if group_id < n_rows {
            let (ow_mx, os_mx) =
                super::fused_draft::draft_mxfp8_pair(s_args, 4 + (s_l as usize) * 10 + 2);
            let q = (lane & 3) as usize;
            let r0 = (r_start + group_id) as usize;
            let ow = ow_mx as *const u8;
            let os = os_mx as *const u8;
            // All 4 `q` lanes cooperatively warm chunk 0 (`q=0,1`) and chunk 1 (`q=2,3`)
            // weights with 0 divergence (100% of this CTA's 28 KB `o_proj` footprint).
            let pf_off = ((q & 2) << 10) + ((warp_id as usize) << 8) + ((q & 1) << 7);
            op_prefetch_l2(ow.add(r0 * DFLASH2_Q_DIM + pf_off));
            // Warm both halves (+0, +64) of this row's 128 B UE8M0 scale line on warp 0.
            if warp_id == 0 && (q & 2) == 0 {
                op_prefetch_l2(os.add(r0 * (DFLASH2_Q_DIM / 32) + (q << 6)));
            }
        }
    }

    if wait_u != 0 {
        if tid == 0 {
            while (op_ld_relaxed_gpu_u32(wait_u as *const u32).wrapping_sub(wait_t) as i32) < 0 {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let mut c_args = s_args;
    let mut c_l = s_l;
    let mut c_tid = tid;
    let mut c_b = block_size;
    let mut c_rs = r_start;
    let mut c_nr = n_rows;
    ptx_asm!(
        "",
        inout("+l") c_args,
        inout("+r") c_l,
        inout("+r") c_tid,
        inout("+r") c_b,
        inout("+r") c_rs,
        inout("+r") c_nr,
        clobber("memory"),
    );

    let sh_ptr = cx.sh_f32(0);
    let sh_s = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
    let sh_red = sh_ptr.add(4224);
    let sh_prev = sh_ptr.add(4736);

    let mut tok_base = 0u32;
    loop {
        let cy_t: u32;
        ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_t);
        tok_base = tok_base.wrapping_add(cy_t);
        if tok_base >= c_b {
            break;
        }
        let cur_b = (c_b - tok_base).min(8);
        let warp_id = c_tid >> 5;
        let lane = c_tid & 31;
        let attn_chunk = (super::arg_u64(c_args, A_ATTN) as *const f32)
            .add((tok_base as usize) * DFLASH2_Q_DIM);
        let (ow_mx, os_mx) =
            super::fused_draft::draft_mxfp8_pair(c_args, 4 + (c_l as usize) * 10 + 2);

        // Blackwell `m16n8k32` MXFP8 half-MMA: `2 x 2048`-col Bank-0 chunks (`16,896 B`),
        // exact `2` `k128` steps/warp (100% uniform across all 8 warps, ALL `cur_b <= 8`).
        let (mut d0, mut d1) = (0.0f32, 0.0f32);
        {
            let o_mx = ow_mx as *const u8;
            let o_sc = os_mx as *const u8;
            let sh_xs_s = sh_s + 16384;
            let rr = lane >> 2;
            let q = lane & 3;
            let tok_live = rr < cur_b;
            let row_live = rr < c_nr;
            let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
            let sc_live = sfa_lo < c_nr;
            let lane_x_off = sh_s + (lane << 2);
            let tok_xs_off = sh_xs_s + rr * 64;
            let r_w = if row_live { c_rs + rr } else { c_rs };
            let r_s = if sc_live { c_rs + sfa_lo } else { c_rs };
            let w_row_base = o_mx.add((r_w as usize) * DFLASH2_Q_DIM + ((q as usize) << 5));
            let sc_row_base = o_sc.add((r_s as usize) * (DFLASH2_Q_DIM / 32));
            let k0 = warp_id << 1;
            let k1 = k0 + 1;
            let g0 = k0 << 2;
            let g1 = k1 << 2;

            let mut ch = 0u32;
            while ch < 2 {
                let cy_c: u32;
                ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_c);
                ch = ch.wrapping_add(cy_c);
                let k_base = ch * 2048;
                super::tc_stage_x_e4m3_groups::<64>(
                    attn_chunk,
                    DFLASH2_Q_DIM as u32,
                    k_base,
                    cur_b,
                    sh_s,
                    sh_xs_s,
                    c_tid,
                );

                // Overlap `LDG.256` (`w0a, w0b`) + UE8M0 scale (`sc0, sc1`) fetches and chunk-1
                // weight/scale L2 prefetches directly with `bar.sync 0, 256` arrival (`+0` GPRs).
                let w_ch = w_row_base.add(k_base as usize);
                let sc_ch = sc_row_base.add((ch as usize) * 64);
                let (w0a, w0b) = if row_live {
                    (
                        super::w_ldg_v4_u64_l2ef(w_ch.add((k0 as usize) << 7) as *const u32),
                        super::w_ldg_v4_u64_l2ef(w_ch.add((k1 as usize) << 7) as *const u32),
                    )
                } else {
                    ((0u64, 0u64, 0u64, 0u64), (0u64, 0u64, 0u64, 0u64))
                };
                let (sc0, sc1) = if sc_live {
                    (
                        super::tc_ld_nc_u32(sc_ch.add((k0 as usize) << 2) as *const u32),
                        super::tc_ld_nc_u32(sc_ch.add((k1 as usize) << 2) as *const u32),
                    )
                } else {
                    (0x7F7F_7F7F, 0x7F7F_7F7F)
                };
                if ch == 0 {
                    if row_live && q < 2 {
                        // `q=0` -> chunk-1 `k0`, `q=1` -> chunk-1 `k1` (128 B cache lines).
                        op_prefetch_l2(w_ch.add(2048 + (((k0 + q) as usize) << 7)));
                    } else if sc_live && warp_id == 0 && q == 2 {
                        // `q=2` (`lane & 1 == 0`) covers all `c_nr` rows for chunk-1 UE8M0 scales.
                        op_prefetch_l2(sc_ch.add(64));
                    }
                }
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));

                let sfb0 = if tok_live {
                    super::tc_lds_u32_s(tok_xs_off + g0)
                } else {
                    0x7F7F_7F7F
                };
                (d0, d1) = super::fused_draft::draft_mxfp8_half8_k128_step(
                    d0,
                    d1,
                    w0a,
                    sc0,
                    src_lane_hi,
                    lane_x_off + (g0 << 8),
                    sfb0,
                    tok_live,
                    q,
                );
                let sfb1 = if tok_live {
                    super::tc_lds_u32_s(tok_xs_off + g1)
                } else {
                    0x7F7F_7F7F
                };
                (d0, d1) = super::fused_draft::draft_mxfp8_half8_k128_step(
                    d0,
                    d1,
                    w0b,
                    sc1,
                    src_lane_hi,
                    lane_x_off + (g1 << 8),
                    sfb1,
                    tok_live,
                    q,
                );

                ch += 1;
                if ch < 2 {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
            }
        }

        // Reduce 8 warps in Bank-0 tail `[4224..4736)` (`512` f32 words = `2,048 B`).
        let group_id = (lane >> 2) as usize;
        let col0 = ((lane & 3) as usize) << 1;
        let w_off = (warp_id as usize) * 64;
        if group_id < (c_nr as usize) && (col0 as u32) < cur_b {
            *sh_red.add(w_off + group_id * 8 + col0) = d0;
            if (col0 as u32) + 1 < cur_b {
                *sh_red.add(w_off + group_id * 8 + col0 + 1) = d1;
            }
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        if c_tid < 32 {
            let active = c_tid < c_nr;
            let r_loc = if active { c_tid as usize } else { 0usize };
            let r_global = (c_rs as usize) + r_loc;
            macro_rules! sum_tok {
                ($t:expr) => {{
                    if active && cur_b > $t {
                        let off = r_loc * 8 + ($t as usize);
                        let mut v = 0.0f32;
                        let mut ww = 0usize;
                        while ww < 8 {
                            v += *sh_red.add(ww * 64 + off);
                            ww += 1;
                        }
                        v
                    } else {
                        0.0f32
                    }
                }};
            }
            let s0 = sum_tok!(0u32);
            let s1 = sum_tok!(1u32);
            let s2 = sum_tok!(2u32);
            let s3 = sum_tok!(3u32);
            let (s4, s5, s6, s7) = if cur_b > 4 {
                (
                    sum_tok!(4u32),
                    sum_tok!(5u32),
                    sum_tok!(6u32),
                    sum_tok!(7u32),
                )
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            let s_prev = if active && tok_base > 0 {
                *sh_prev.add(r_loc)
            } else {
                0.0f32
            };
            let dp_sumsq = if cx.dt != 0 {
                *(cx.dt as *const u64).add(super::MG_D_DENSE_PART)
            } else {
                0u64
            };
            let sumsq_ptr = if dp_sumsq != 0 {
                (dp_sumsq + D_CTR_BASE_OFF_BYTES_LOCAL + super::fused_draft::D_SUMSQ_M_OFF)
                    as *mut f32
            } else {
                core::ptr::null_mut()
            };
            super::fused_st_dq_conv2_step::epilogue_conv2_finish_vec_add_sumsq_batch8(
                c_args,
                c_l,
                false,
                active,
                c_tid,
                sumsq_ptr,
                r_global,
                tok_base as usize,
                cur_b as usize,
                s_prev,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
            );
            if active {
                *sh_prev.add(r_loc) = s7;
            }
        }

        tok_base += cur_b;
        if tok_base < c_b {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }
}

/// Stage-7D native MXFP8 in-register 3-way fusion (`out_proj + conv2_finish_attn + vec_add_attn`)
/// + `+376` release signal on `D_CTR_OUT[l]` (`d_ctr_base + 10_112 + l*128`).
#[inline(always)]
pub(crate) unsafe fn run_s7c_fused_conv_add_sig(
    cx: &Ctx,
    l: u32,
    wait_ctr: *const u32,
    wait_tgt: u32,
    _sig_ctr: *mut u32,
) {
    let block_size = {
        let mut v_args = cx.args;
        let mut v_l = l;
        ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let li = v_l as usize;
        let block_size = super::arg_u64(v_args, A_B) as i32;
        if !cx.is_barrier_walk() && cx.bx == 0 && cx.tid == 0 {
            let attn_u = super::arg_u64(v_args, A_ATTN);
            let (ow_mx, os_mx) = if li < DFLASH2_NUM_LAYERS {
                super::fused_draft::draft_mxfp8_pair(v_args, 4 + li * 10 + 2)
            } else {
                (0, 0)
            };
            let coef_u = super::arg_u64(v_args, A69_COEF);
            let base_u = if li < DFLASH2_NUM_LAYERS {
                super::arg_u64(v_args, A69_ATTN_BASE + li)
            } else {
                0
            };
            let res_u = super::arg_u64(v_args, A89_RESIDUAL);
            if li >= DFLASH2_NUM_LAYERS
                || attn_u == 0
                || (attn_u & 15) != 0
                || ow_mx == 0
                || os_mx == 0
                || (ow_mx & 31) != 0
                || (os_mx & 3) != 0
                || coef_u == 0
                || base_u == 0
                || res_u == 0
                || block_size <= 0
            {
                super::refuse_trap();
            }
        }
        if cx.is_barrier_walk() || li >= DFLASH2_NUM_LAYERS || block_size <= 0 {
            return;
        }
        block_size as u32
    };

    let bx: u32;
    let tid: u32;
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

    out_proj_tc_s7c(cx, s_args, s_l, wait_u, wait_t, bx, tid, block_size);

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
                    dp + D_CTR_BASE_OFF_BYTES_LOCAL + D_CTR_OUT_OFF_LOCAL + (sl_u as u64) * 128;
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
