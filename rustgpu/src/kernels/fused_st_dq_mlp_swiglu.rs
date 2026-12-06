// Stage `dq_mlp_swiglu` (drafter id 79, `D_BASE + 15`; slots 5056..5119).
// Contract: ../fused.rs.
//
// Blackwell native MXFP8 (`m16n8k32`) Stage-7D fused SwiGLU MLP + `conv2_finish_mlp + vec_add_mlp`:
//   1. `run_s7c_gu_release` (`7680` rows -> `2..3` 8-row stacked Gate+Up tiles/CTA across all
//      376 CTAs): Depth=2 `w_ldg_v4_u64` + `tc_m16n8k32_k128_step`, Bank-0 `<= 24,256 B`,
//      native `1..=16` chunk loop, releases `D_CTR_MLP_GU[l]` (`+376`).
//   2. `run_s7c_down_conv_add` (`2560` rows -> `6..7` rows/CTA across all 376 CTAs):
//      `3 x 2560`-col Bank-0 chunks (`23,244 B <= 24,576 B`), Depth=2 `draft_mxfp8_half8_k128_step`,
//      native `1..=16` chunk loop with Bank-0 parked `(tok_base, cur_b, s_prev[0..7])`,
//      in-register `conv2_finish_mlp + vec_add_mlp` into `d_residual`, releases `D_CTR_MLP_DONE[l]`.
//   3. Native MXFP8 pairs (`W94_DRAFT_MXFP8_TBL[4 + l*10 + {4,6,8}]`) mandatory; traps via
//      `super::refuse_trap()` if missing or misaligned (`0 B` spills, `<= 128` GPRs).

use super::dflash2::DFLASH2_NUM_LAYERS;
use super::fused::{Ctx, FUSED_CTAS};

/// Drafter stage id (D_BASE + 15). Slot window [5056, 5120).
const SID: u32 = super::fused::D_MLP_SWIGLU as u32;
const BASE: usize = SID as usize * super::fused::ARG_STRIDE;
const A_X: usize = BASE + 0;
const A_ACT: usize = BASE + 1;
const A_B: usize = BASE + 56;

// Numeric cross-window slots for `run_s7c_down_conv_add` validation (SID 69 & SID 89).
const CONV2_COEF_SLOT: usize = 69 * super::fused::ARG_STRIDE + 2; // 4418
const CONV2_MLP_BASE_SLOT: usize = 69 * super::fused::ARG_STRIDE + 24; // 4440 + l
const VEC_RES_SLOT: usize = 89 * super::fused::ARG_STRIDE + 0; // 5696

// Stage-7D unified draft counter offsets off `d_ctr_base = dt[MG_D_DENSE_PART] + 7_405_568`.
const D_CTR_BASE_OFF_BYTES: u64 = 7_340_032 + 65_536; // 7_405_568
const D_CTR_CONV_M_OFF: u64 = 7_936; // + l * 128, target `d_gen * 320`
const D_CTR_MLP_GU_OFF: u64 = 8_576; // + l * 128, target `d_gen * 376`
const D_CTR_MLP_DONE_OFF: u64 = 10_752; // + l * 128, target `d_gen * 376`

/// `6,144` f32 words (`24,576 B == ARENA_WIRED_MAX`): Bank-0 E4M3 `x` + UE8M0 `xs` + reduction + header.
pub const SH_F32: usize = 6144;

const HID: usize = 2560;
const INTER: usize = 7680;

const _: () = assert!(A_B < (SID as usize + 1) * super::fused::ARG_STRIDE);
const _: () = assert!(
    CONV2_COEF_SLOT == 4418
        && CONV2_MLP_BASE_SLOT == 4440
        && VEC_RES_SLOT == 5696
        && D_CTR_BASE_OFF_BYTES == 7_405_568
        && D_CTR_MLP_DONE_OFF == 10_752
);
const _: () = assert!(
    HID == 2560
        && INTER == 7680
        && INTER.div_ceil(FUSED_CTAS) <= 24
        && HID.div_ceil(FUSED_CTAS) <= 8
        && SH_F32 == 6144
        && SH_F32 <= super::fused::SH_F32
        && SH_F32 <= super::fused::ARENA_WIRED_MAX
);

#[inline(always)]
fn dev_silu(x: f32) -> f32 {
    x * super::sigmoid(x)
}

#[inline(always)]
unsafe fn mlp_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") p as u64,
    );
    v
}

#[inline(always)]
unsafe fn mlp_red_release_gpu_add_u32(p: *mut u32) {
    cuda_device::ptx_asm!(
        "red.release.gpu.global.add.u32 [%0], 1;",
        in("l") p as u64,
        clobber("memory"),
    );
}

/// SM120 Memory Model Law: `tid == 0` polls monotonic `u32` counter, followed by
/// CTA-wide `bar.sync 0, 256; fence.acquire.gpu;` on ALL 256 threads.
#[inline(always)]
unsafe fn mlp_wait_ctr_cta(tid: u32, ctr: *const u32, tgt: u32) {
    if tid == 0 {
        while (mlp_ld_relaxed_gpu_u32(ctr).wrapping_sub(tgt) as i32) < 0 {}
    }
    cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
}

/// Zero-GPR L2 prefetch (`prefetch.global.L2`, 128 B cacheline).
#[inline(always)]
unsafe fn mlp_prefetch_l2(p: *const u8) {
    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") p as u64);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn mlp_gu_tc_s7c(
    cx: &Ctx,
    s_args: u64,
    s_l: u32,
    bx: u32,
    tid: u32,
    b: u32,
) {
    // Zero-GPR L2 pre-warm of Wave-0 MXFP8 Gate+Up weights before polling `D_CTR_CONV_M[l]`.
    {
        let t0_pre = (bx * 960) / (FUSED_CTAS as u32);
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let (gw_mx, _) = super::fused_draft::draft_mxfp8_pair(s_args, 4 + (s_l as usize) * 10 + 4);
        let (uw_mx, _) = super::fused_draft::draft_mxfp8_pair(s_args, 4 + (s_l as usize) * 10 + 6);
        let group_id = lane >> 2;
        let q = (lane & 3) as usize;
        let t_half = warp_id >> 2;
        let sub_w = warp_id & 3;
        let r_pre = ((t0_pre + t_half) * 8 + group_id) as usize;
        let off = r_pre * HID + ((sub_w as usize) << 7) + (q << 5);
        let gw = gw_mx as *const u8;
        let uw = uw_mx as *const u8;
        mlp_prefetch_l2(gw.add(off));
        mlp_prefetch_l2(uw.add(off));
        mlp_prefetch_l2(gw.add(off + 512));
        mlp_prefetch_l2(uw.add(off + 512));
    }

    let mut dt_u = cx.dt;
    cuda_device::ptx_asm!("", inout("+l") dt_u, clobber("memory"));
    let (s_ctr, s_gen) = super::fused_draft::d_ctr_base_and_gen(dt_u);
    let conv_ctr = (s_ctr + D_CTR_CONV_M_OFF + (s_l as u64) * 128) as *const u32;
    mlp_wait_ctr_cta(tid, conv_ctr, s_gen.wrapping_mul(320));

    let t0 = (bx * 960) / (FUSED_CTAS as u32);
    let t1 = ((bx + 1) * 960) / (FUSED_CTAS as u32);
    let n_tiles = t1 - t0; // strictly 2 or 3

    let mut c_args = s_args;
    let mut c_ctr = s_ctr;
    let mut c_l = s_l;
    let mut c_t0 = t0;
    let mut c_nt = n_tiles;
    let mut c_tid = tid;
    let mut c_b = b;
    cuda_device::ptx_asm!(
        "",
        inout("+l") c_args,
        inout("+l") c_ctr,
        inout("+r") c_l,
        inout("+r") c_t0,
        inout("+r") c_nt,
        inout("+r") c_tid,
        inout("+r") c_b,
        clobber("memory"),
    );

    // Park all 9 loop-invariant header words into Bank-0 `[5280..5296)` (`44 B` incl. per-chunk
    // `(tok_base, cur_b)` at `+36..+40`, disjoint from `[0..5280)` `sh_x/xs`, `[0..2048)`
    // reduction, and `[5296..6064)` Tile-2 `(d0..d2)` park -> peak `24,256 B <= 24,576 B`).
    let mut sh_hdr_s = {
        let sh_ptr = cx.sh_f32(0);
        let sh_s0 = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
        let hdr_s = sh_s0 + 5280 * 4;
        if c_tid == 0 {
            super::tc_sts_u32_s(hdr_s + 0, c_args as u32);
            super::tc_sts_u32_s(hdr_s + 4, (c_args >> 32) as u32);
            super::tc_sts_u32_s(hdr_s + 8, c_l);
            super::tc_sts_u32_s(hdr_s + 12, c_t0);
            super::tc_sts_u32_s(hdr_s + 16, c_nt);
            super::tc_sts_u32_s(hdr_s + 20, c_b);
            super::tc_sts_u32_s(hdr_s + 24, sh_s0);
            super::tc_sts_u32_s(hdr_s + 28, c_ctr as u32);
            super::tc_sts_u32_s(hdr_s + 32, (c_ctr >> 32) as u32);
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        hdr_s
    };

    let mut tok_base = 0u32;
    loop {
        let cy_l: u32;
        cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_l);
        tok_base = tok_base.wrapping_add(cy_l);
        sh_hdr_s = sh_hdr_s.wrapping_add(cy_l);
        // Stage `x_chunk` into Bank-0 `[0..5280)` (`21,120 B`) and park `(tok_base, cur_b)`
        // in `sh_hdr_s + 36..40` BEFORE `bar.sync` so ONLY `sh_hdr_s` stays live across QMMA.
        {
            let h_b = super::tc_lds_u32_s(sh_hdr_s + 20);
            if tok_base >= h_b {
                break;
            }
            let cur_b = (h_b - tok_base).min(8);
            let h_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
                | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
            let h_sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
            let st_tid: u32;
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; }",
                out("=r") st_tid,
            );
            if st_tid == 0 {
                super::tc_sts_u32_s(sh_hdr_s + 36, tok_base);
                super::tc_sts_u32_s(sh_hdr_s + 40, cur_b);
            }
            let x_chunk =
                (super::arg_u64(h_args, A_X) as *const f32).add((tok_base as usize) * HID);
            super::tc_stage_x_e4m3_groups::<80>(
                x_chunk,
                HID as u32,
                0,
                cur_b,
                h_sh_s,
                h_sh_s + 20480,
                st_tid,
            );
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        // Tiles 0 & 1 concurrently: 4 warps/tile x exact 5 `k128` steps/warp (Depth=2).
        let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        {
            let m_warp: u32;
            let m_lane: u32;
            let cy0: u32;
            cuda_device::ptx_asm!(
                "mov.u32 %0, %%tid.y;\n\tmov.u32 %1, %%tid.x;\n\tmov.u32 %2, %%ctaid.y;",
                out("=r") m_warp,
                out("=r") m_lane,
                out("=r") cy0,
            );
            let h_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
                | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
            let h_l = super::tc_lds_u32_s(sh_hdr_s + 8) as usize;
            let h_t0 = super::tc_lds_u32_s(sh_hdr_s + 12);
            let h_sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
            let cur_b = super::tc_lds_u32_s(sh_hdr_s + 40);
            let (gw_u, gs_u) = super::fused_draft::draft_mxfp8_pair(h_args, 4 + h_l * 10 + 4);
            let (uw_u, us_u) = super::fused_draft::draft_mxfp8_pair(h_args, 4 + h_l * 10 + 6);
            let gate_mx = gw_u as *const u8;
            let gate_sc = gs_u as *const u8;
            let up_mx = uw_u as *const u8;
            let up_sc = us_u as *const u8;
            let rr = m_lane >> 2;
            let q = m_lane & 3;
            let tok_live = rr < cur_b;
            let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(m_lane);
            let lane_x_off = h_sh_s + (m_lane << 2);
            let tok_xs_off = h_sh_s + 20480 + rr * 80;
            let t_half = m_warp >> 2;
            let sub_w = m_warp & 3;
            let r0 = (h_t0 + t_half) * 8;
            let w_row0 = gate_mx.add(((r0 + rr) as usize) * HID + ((q as usize) << 5));
            let w_row1 = up_mx.add(((r0 + rr) as usize) * HID + ((q as usize) << 5));
            let sc_row = if (m_lane & 1) == 0 {
                gate_sc.add(((r0 + sfa_lo) as usize) * 80)
            } else {
                up_sc.add(((r0 + (sfa_lo - 8)) as usize) * 80)
            };
            let b0 = (sub_w as usize) << 7;
            let mut cw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(b0) as *const u32);
            let mut cw1 = super::w_ldg_v4_u64_l2ef(w_row1.add(b0) as *const u32);
            let mut csc = super::tc_ld_nc_u32(sc_row.add((sub_w as usize) << 2) as *const u32);
            let s1_c = 4 + sub_w;
            let b1 = (s1_c as usize) << 7;
            let mut nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(b1) as *const u32);
            let mut nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add(b1) as *const u32);
            let mut nsc = super::tc_ld_nc_u32(sc_row.add((s1_c as usize) << 2) as *const u32);
            if q == 0 {
                mlp_prefetch_l2(w_row0.add(b0 + 1024));
                mlp_prefetch_l2(w_row1.add(b0 + 1024));
                mlp_prefetch_l2(w_row0.add(b0 + 1536));
                mlp_prefetch_l2(w_row1.add(b0 + 1536));
            }
            let mut s = cy0;
            while s < 5 {
                let c128 = (s << 2) + sub_w;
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
                if s + 2 < 5 {
                    let nc = ((s + 2) << 2) + sub_w;
                    let nb = (nc as usize) << 7;
                    nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(nb) as *const u32);
                    nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add(nb) as *const u32);
                    nsc = super::tc_ld_nc_u32(sc_row.add((nc as usize) << 2) as *const u32);
                    if q == 0 && s == 0 {
                        let b4 = ((16 + sub_w) as usize) << 7;
                        mlp_prefetch_l2(w_row0.add(b4));
                        mlp_prefetch_l2(w_row1.add(b4));
                    }
                } else if s == 3 && q == 0 && super::tc_lds_u32_s(sh_hdr_s + 16) > 2 {
                    let w_p: u32;
                    cuda_device::ptx_asm!("mov.u32 %0, %%tid.y;", out("=r") w_p);
                    let k2_lo = ((w_p * 20) >> 3) as usize;
                    let delta2 = (((2 - (w_p >> 2)) * 8) as usize) * HID + (k2_lo << 7);
                    mlp_prefetch_l2(w_row0.add(delta2));
                    mlp_prefetch_l2(w_row1.add(delta2));
                    mlp_prefetch_l2(w_row0.add(delta2 + 128));
                    mlp_prefetch_l2(w_row1.add(delta2 + 128));
                }
                s += 1;
            }
        }

        // Optional Tile 2 across all 8 warps (`2..3` `k128` steps/warp, full Depth=2 double-buffered
        // with `(d0..d2)` parked in thread-private Bank-0 `[5296..6064)`).
        let (mut e0, mut e1, mut e2, mut e3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if super::tc_lds_u32_s(sh_hdr_s + 16) > 2 {
            {
                let p_tid: u32;
                let cy_p: u32;
                cuda_device::ptx_asm!(
                    "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; mov.u32 %1, %%ctaid.y; }",
                    out("=r") p_tid,
                    out("=r") cy_p,
                );
                sh_hdr_s = sh_hdr_s.wrapping_add(cy_p);
                let park_s = super::tc_lds_u32_s(sh_hdr_s + 24) + 5296 * 4 + (p_tid << 2);
                super::tc_sts_f32_s(park_s, d0);
                super::tc_sts_f32_s(park_s + 1024, d1);
                super::tc_sts_f32_s(park_s + 2048, d2);
            }
            let m_warp: u32;
            let m_lane: u32;
            let cy1: u32;
            cuda_device::ptx_asm!(
                "mov.u32 %0, %%tid.y;\n\tmov.u32 %1, %%tid.x;\n\tmov.u32 %2, %%ctaid.y;",
                out("=r") m_warp,
                out("=r") m_lane,
                out("=r") cy1,
            );
            let rr = m_lane >> 2;
            let q = m_lane & 3;
            let tok_live = rr < super::tc_lds_u32_s(sh_hdr_s + 40);
            let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(m_lane);
            let h_sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
            let lane_x_off = h_sh_s + (m_lane << 2);
            let tok_xs_off = h_sh_s + 20480 + rr * 80;
            let k_lo = (m_warp * 20) >> 3;
            let k_hi = ((m_warp + 1) * 20) >> 3;
            let (mut cw0, mut cw1, mut csc, mut nw0, mut nw1, mut nsc) = {
                let h_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
                    | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
                let h_l = super::tc_lds_u32_s(sh_hdr_s + 8) as usize;
                let h_t0 = super::tc_lds_u32_s(sh_hdr_s + 12);
                let (gw_u, gs_u) = super::fused_draft::draft_mxfp8_pair(h_args, 4 + h_l * 10 + 4);
                let (uw_u, us_u) = super::fused_draft::draft_mxfp8_pair(h_args, 4 + h_l * 10 + 6);
                let r2 = (h_t0 + 2) * 8;
                let w_row0 =
                    (gw_u as *const u8).add(((r2 + rr) as usize) * HID + ((q as usize) << 5));
                let w_row1 =
                    (uw_u as *const u8).add(((r2 + rr) as usize) * HID + ((q as usize) << 5));
                let sc_row = if (m_lane & 1) == 0 {
                    (gs_u as *const u8).add(((r2 + sfa_lo) as usize) * 80)
                } else {
                    (us_u as *const u8).add(((r2 + (sfa_lo - 8)) as usize) * 80)
                };
                // `k_hi - k_lo` is strictly `2` or `3` for all `m_warp in 0..8`.
                let cw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((k_lo as usize) << 7) as *const u32);
                let cw1 = super::w_ldg_v4_u64_l2ef(w_row1.add((k_lo as usize) << 7) as *const u32);
                let csc = super::tc_ld_nc_u32(sc_row.add((k_lo as usize) << 2) as *const u32);
                let k1 = k_lo + 1;
                let nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((k1 as usize) << 7) as *const u32);
                let nw1 = super::w_ldg_v4_u64_l2ef(w_row1.add((k1 as usize) << 7) as *const u32);
                let nsc = super::tc_ld_nc_u32(sc_row.add((k1 as usize) << 2) as *const u32);
                if q == 0 && k_lo + 2 < k_hi {
                    mlp_prefetch_l2(w_row0.add(((k_lo + 2) as usize) << 7));
                    mlp_prefetch_l2(w_row1.add(((k_lo + 2) as usize) << 7));
                }
                (cw0, cw1, csc, nw0, nw1, nsc)
            };
            let mut c128 = k_lo.wrapping_add(cy1);
            while c128 < k_hi {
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
                    let n_lane: u32;
                    let cy_n: u32;
                    cuda_device::ptx_asm!(
                        "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%ctaid.y;",
                        out("=r") n_lane,
                        out("=r") cy_n,
                    );
                    let nhdr = sh_hdr_s.wrapping_add(cy_n);
                    let n_args = (super::tc_lds_u32_s(nhdr + 0) as u64)
                        | ((super::tc_lds_u32_s(nhdr + 4) as u64) << 32);
                    let n_l = super::tc_lds_u32_s(nhdr + 8) as usize;
                    let n_t0 = super::tc_lds_u32_s(nhdr + 12);
                    let (ngw, ngs) =
                        super::fused_draft::draft_mxfp8_pair(n_args, 4 + n_l * 10 + 4);
                    let (nuw, nus) =
                        super::fused_draft::draft_mxfp8_pair(n_args, 4 + n_l * 10 + 6);
                    let nr2 = (n_t0 + 2) * 8;
                    let n_rr = n_lane >> 2;
                    let n_q = n_lane & 3;
                    let (n_sfa_lo, _) = super::tc_sfa_lane_info(n_lane);
                    let w_off = ((nr2 + n_rr) as usize) * HID
                        + ((nc as usize) << 7)
                        + ((n_q as usize) << 5);
                    nw0 = super::w_ldg_v4_u64_l2ef((ngw as *const u8).add(w_off) as *const u32);
                    nw1 = super::w_ldg_v4_u64_l2ef((nuw as *const u8).add(w_off) as *const u32);
                    let sc_ptr = if (n_lane & 1) == 0 {
                        (ngs as *const u8).add(((nr2 + n_sfa_lo) as usize) * 80)
                    } else {
                        (nus as *const u8).add(((nr2 + (n_sfa_lo - 8)) as usize) * 80)
                    };
                    nsc = super::tc_ld_nc_u32(sc_ptr.add((nc as usize) << 2) as *const u32);
                }
                c128 += 1;
            }
            {
                let rp_tid: u32;
                let cy_r: u32;
                cuda_device::ptx_asm!(
                    "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; mov.u32 %1, %%ctaid.y; }",
                    out("=r") rp_tid,
                    out("=r") cy_r,
                );
                sh_hdr_s = sh_hdr_s.wrapping_add(cy_r);
                let rpark_s = super::tc_lds_u32_s(sh_hdr_s + 24) + 5296 * 4 + (rp_tid << 2);
                d0 = super::tc_lds_f32_s(rpark_s);
                d1 = super::tc_lds_f32_s(rpark_s + 1024);
                d2 = super::tc_lds_f32_s(rpark_s + 2048);
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        // Reduce in Bank-0 `[0..2048)` (`[0..512)` Tile 0, `[512..1024)` Tile 1, `[1024..2048)` Tile 2).
        let r_warp: u32;
        let r_lane: u32;
        cuda_device::ptx_asm!(
            "mov.u32 %0, %%tid.y;\n\tmov.u32 %1, %%tid.x;",
            out("=r") r_warp,
            out("=r") r_lane,
        );
        let h_sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
        let h_nt = super::tc_lds_u32_s(sh_hdr_s + 16);
        let group_id = r_lane >> 2;
        let col0 = (r_lane & 3) << 1;
        let col1 = col0 + 1;
        let t01_s = h_sh_s + (((r_warp >> 2) * 512 + (r_warp & 3) * 128) << 2);
        super::tc_sts_f32_s(t01_s + ((group_id * 8 + col0) << 2), d0);
        super::tc_sts_f32_s(t01_s + ((group_id * 8 + col1) << 2), d1);
        super::tc_sts_f32_s(t01_s + (((group_id + 8) * 8 + col0) << 2), d2);
        super::tc_sts_f32_s(t01_s + (((group_id + 8) * 8 + col1) << 2), d3);
        if h_nt > 2 {
            let t2_s = h_sh_s + ((1024 + r_warp * 128) << 2);
            super::tc_sts_f32_s(t2_s + ((group_id * 8 + col0) << 2), e0);
            super::tc_sts_f32_s(t2_s + ((group_id * 8 + col1) << 2), e1);
            super::tc_sts_f32_s(t2_s + (((group_id + 8) * 8 + col0) << 2), e2);
            super::tc_sts_f32_s(t2_s + (((group_id + 8) * 8 + col1) << 2), e3);
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let e_tok_base = super::tc_lds_u32_s(sh_hdr_s + 36);
        let e_cur_b = super::tc_lds_u32_s(sh_hdr_s + 40);
        let e_tid = (r_warp << 5) | r_lane;
        let ti = e_tid >> 6;
        let tok = (e_tid >> 3) & 7;
        let r_loc = e_tid & 7;
        if ti < h_nt && tok < e_cur_b {
            let (t_base_s, n_w) = if ti < 2 {
                (h_sh_s + (ti * 512 * 4), 4u32)
            } else {
                (h_sh_s + (1024 * 4), 8u32)
            };
            let row_g_b = (r_loc * 8 + tok) << 2;
            let row_u_b = ((r_loc + 8) * 8 + tok) << 2;
            let mut g_sum = 0.0f32;
            let mut u_sum = 0.0f32;
            let mut ww = 0u32;
            while ww < n_w {
                let b_w = t_base_s + (ww << 9);
                g_sum += super::tc_lds_f32_s(b_w + row_g_b);
                u_sum += super::tc_lds_f32_s(b_w + row_u_b);
                ww += 1;
            }
            let h_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
                | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
            let h_t0 = super::tc_lds_u32_s(sh_hdr_s + 12);
            let act = super::arg_u64(h_args, A_ACT) as *mut f32;
            let row_global = ((h_t0 + ti) as usize) * 8 + (r_loc as usize);
            *act.add(((e_tok_base + tok) as usize) * INTER + row_global) = dev_silu(g_sum) * u_sum;
        }

        tok_base = e_tok_base + e_cur_b;
        if tok_base < super::tc_lds_u32_s(sh_hdr_s + 20) {
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }

    // Signal `D_CTR_MLP_GU[l]` directly from parked Bank-0 `sh_hdr_s`.
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let sig_tx: u32;
    let sig_ty: u32;
    cuda_device::ptx_asm!(
        "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%tid.y;",
        out("=r") sig_tx,
        out("=r") sig_ty,
    );
    if (sig_tx | sig_ty) == 0 {
        let r_ctr = (super::tc_lds_u32_s(sh_hdr_s + 28) as u64)
            | ((super::tc_lds_u32_s(sh_hdr_s + 32) as u64) << 32);
        let r_l = super::tc_lds_u32_s(sh_hdr_s + 8);
        let gu_ctr = (r_ctr + D_CTR_MLP_GU_OFF + (r_l as u64) * 128) as *mut u32;
        mlp_red_release_gpu_add_u32(gu_ctr);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn mlp_down_tc_s7c(
    cx: &Ctx,
    s_args: u64,
    s_l: u32,
    s_ctr: u64,
    s_gen: u32,
    bx: u32,
    tid: u32,
    b: u32,
) {
    // Zero-split-K 376-CTA 8-row MXFP8 half-MMA (`6..7` rows/CTA, 97.3% SM balance).
    let r_start = (bx * (HID as u32)) / (FUSED_CTAS as u32);
    let r_end = ((bx + 1) * (HID as u32)) / (FUSED_CTAS as u32);
    let n_rows = r_end - r_start; // strictly 6 or 7

    // Zero-GPR L2 pre-warm of Wave-0 MXFP8 `down_proj` weights before polling `D_CTR_MLP_GU[l]`.
    {
        let warp_id = tid >> 5;
        let lane = tid & 31;
        let group_id = lane >> 2;
        if group_id < n_rows {
            let (dw_mx, _) =
                super::fused_draft::draft_mxfp8_pair(s_args, 4 + (s_l as usize) * 10 + 8);
            let q = (lane & 3) as usize;
            let r0 = (r_start + group_id) as usize;
            let k128_lo0 = ((warp_id * 20) >> 3) as usize;
            let k128_hi0 = (((warp_id + 1) * 20) >> 3) as usize;
            let dw = dw_mx as *const u8;
            let off = r0 * INTER + (k128_lo0 << 7) + (q << 5);
            mlp_prefetch_l2(dw.add(off));
            mlp_prefetch_l2(dw.add(off + 128));
            if q == 0 && k128_hi0 - k128_lo0 > 2 {
                mlp_prefetch_l2(dw.add(off + 256));
            }
        }
    }

    if s_ctr != 0 {
        let gu_ctr = (s_ctr + D_CTR_MLP_GU_OFF + (s_l as u64) * 128) as *const u32;
        mlp_wait_ctr_cta(tid, gu_ctr, s_gen.wrapping_mul(376));
    }

    let mut c_args = s_args;
    let mut c_ctr = s_ctr;
    let mut c_l = s_l;
    let mut c_tid = tid;
    let mut c_b = b;
    let mut c_rs = r_start;
    let mut c_nr = n_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") c_args,
        inout("+l") c_ctr,
        inout("+r") c_l,
        inout("+r") c_tid,
        inout("+r") c_b,
        inout("+r") c_rs,
        inout("+r") c_nr,
        clobber("memory"),
    );

    // Park all 9 loop-invariant header words into Bank-0 `[5792..5811)` (`76 B` incl.
    // `(tok_base, cur_b)` at `+36..+40` and `s_prev[0..8]` at `+44..+76`, total `23,244 B <= 24,576 B`,
    // disjoint from `[0..5280)` `sh_x/xs` and `[5280..5792)` `sh_red_s`) so ONLY `sh_hdr_s`
    // crosses chunks and QMMA (`0 B` spills).
    let mut sh_hdr_s = {
        let sh_ptr = cx.sh_f32(0);
        let sh_s0 = cuda_device::shared::cvta_generic_to_shared_u32(sh_ptr as *const u8);
        let hdr_s = sh_s0 + 5792 * 4;
        if c_tid == 0 {
            super::tc_sts_u32_s(hdr_s + 0, c_args as u32);
            super::tc_sts_u32_s(hdr_s + 4, (c_args >> 32) as u32);
            super::tc_sts_u32_s(hdr_s + 8, c_l);
            super::tc_sts_u32_s(hdr_s + 12, c_b);
            super::tc_sts_u32_s(hdr_s + 16, c_rs);
            super::tc_sts_u32_s(hdr_s + 20, c_nr);
            super::tc_sts_u32_s(hdr_s + 24, sh_s0);
            super::tc_sts_u32_s(hdr_s + 28, c_ctr as u32);
            super::tc_sts_u32_s(hdr_s + 32, (c_ctr >> 32) as u32);
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        hdr_s
    };

    let mut tok_base = 0u32;
    loop {
        let cy_t: u32;
        cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_t);
        tok_base = tok_base.wrapping_add(cy_t);
        sh_hdr_s = sh_hdr_s.wrapping_add(cy_t);
        {
            let h_b = super::tc_lds_u32_s(sh_hdr_s + 12);
            if tok_base >= h_b {
                break;
            }
            let cur_b = (h_b - tok_base).min(8);
            let st_tx: u32;
            let st_ty: u32;
            cuda_device::ptx_asm!(
                "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%tid.y;",
                out("=r") st_tx,
                out("=r") st_ty,
            );
            if (st_tx | st_ty) == 0 {
                super::tc_sts_u32_s(sh_hdr_s + 36, tok_base);
                super::tc_sts_u32_s(sh_hdr_s + 40, cur_b);
            }
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        // Blackwell `m16n8k32` MXFP8 half-MMA (`3 x 2560`-col Bank-0 `21,120 B` chunks;
        // ONLY `(d0, d1, ch, sh_hdr_s)` live across chunks -> `0 B` spills).
        let (mut d0, mut d1) = (0.0f32, 0.0f32);
        let mut ch = 0u32;
        while ch < 3 {
            let cy_c: u32;
            cuda_device::ptx_asm!("mov.u32 %0, %%ctaid.y;", out("=r") cy_c);
            ch = ch.wrapping_add(cy_c);
            sh_hdr_s = sh_hdr_s.wrapping_add(cy_c);
            {
                let h_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
                    | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
                let h_sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
                let h_tb = super::tc_lds_u32_s(sh_hdr_s + 36);
                let h_cur_b = super::tc_lds_u32_s(sh_hdr_s + 40);
                let st_tid: u32;
                cuda_device::ptx_asm!(
                    "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; }",
                    out("=r") st_tid,
                );
                let h_act = (super::arg_u64(h_args, A_ACT) as *const f32)
                    .add((h_tb as usize) * INTER);
                super::tc_stage_x_e4m3_groups::<80>(
                    h_act,
                    INTER as u32,
                    ch * 2560,
                    h_cur_b,
                    h_sh_s,
                    h_sh_s + 20480,
                    st_tid,
                );
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            {
                let m_warp: u32;
                let m_lane: u32;
                let cy_k: u32;
                cuda_device::ptx_asm!(
                    "mov.u32 %0, %%tid.y;\n\tmov.u32 %1, %%tid.x;\n\tmov.u32 %2, %%ctaid.y;",
                    out("=r") m_warp,
                    out("=r") m_lane,
                    out("=r") cy_k,
                );
                let h_cur_b = super::tc_lds_u32_s(sh_hdr_s + 40);
                let h_sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
                let rr = m_lane >> 2;
                let q = m_lane & 3;
                let tok_live = rr < h_cur_b;
                let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(m_lane);
                let lane_x_off = h_sh_s + (m_lane << 2);
                let tok_xs_off = h_sh_s + 20480 + rr * 80;

                let w_eff = m_warp ^ (ch & 1);
                let k_lo = (w_eff * 20) >> 3;
                let k_hi = ((w_eff + 1) * 20) >> 3;
                let (mut cw0, mut csc, mut nw0, mut nsc) = {
                    let h_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
                        | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
                    let h_l = super::tc_lds_u32_s(sh_hdr_s + 8) as usize;
                    let h_rs = super::tc_lds_u32_s(sh_hdr_s + 16);
                    let h_nr = super::tc_lds_u32_s(sh_hdr_s + 20);
                    let (dw_u, ds_u) =
                        super::fused_draft::draft_mxfp8_pair(h_args, 4 + h_l * 10 + 8);
                    let row_live = rr < h_nr;
                    let sc_live = sfa_lo < h_nr;
                    let r_w = if row_live { h_rs + rr } else { h_rs };
                    let r_s = if sc_live { h_rs + sfa_lo } else { h_rs };
                    let w_ch = (dw_u as *const u8)
                        .add((r_w as usize) * INTER + (ch as usize) * 2560 + ((q as usize) << 5));
                    let sc_ch = (ds_u as *const u8)
                        .add((r_s as usize) * (INTER / 32) + (ch as usize) * 80);
                    let cw0 = if row_live {
                        super::w_ldg_v4_u64_l2ef(w_ch.add((k_lo as usize) << 7) as *const u32)
                    } else {
                        (0u64, 0u64, 0u64, 0u64)
                    };
                    let csc = if sc_live {
                        super::tc_ld_nc_u32(sc_ch.add((k_lo as usize) << 2) as *const u32)
                    } else {
                        0x7F7F_7F7F
                    };
                    let k1 = k_lo + 1;
                    let nw0 = if row_live {
                        super::w_ldg_v4_u64_l2ef(w_ch.add((k1 as usize) << 7) as *const u32)
                    } else {
                        (0u64, 0u64, 0u64, 0u64)
                    };
                    let nsc = if sc_live {
                        super::tc_ld_nc_u32(sc_ch.add((k1 as usize) << 2) as *const u32)
                    } else {
                        0x7F7F_7F7F
                    };
                    if row_live && q == 0 && k_lo + 2 < k_hi {
                        mlp_prefetch_l2(w_ch.add(((k_lo + 2) as usize) << 7));
                    }
                    (cw0, csc, nw0, nsc)
                };
                let mut c128 = k_lo.wrapping_add(cy_k);
                while c128 < k_hi {
                    let g0 = c128 << 2;
                    let sfb4 = if tok_live {
                        super::tc_lds_u32_s(tok_xs_off + g0)
                    } else {
                        0x7F7F_7F7F
                    };
                    (d0, d1) = super::fused_draft::draft_mxfp8_half8_k128_step(
                        d0,
                        d1,
                        cw0,
                        csc,
                        src_lane_hi,
                        lane_x_off + (g0 << 8),
                        sfb4,
                        tok_live,
                        q,
                    );
                    cw0 = nw0;
                    csc = nsc;
                    let nc = c128 + 2;
                    if nc < k_hi {
                        let n_lane: u32;
                        let cy_n: u32;
                        cuda_device::ptx_asm!(
                            "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%ctaid.y;",
                            out("=r") n_lane,
                            out("=r") cy_n,
                        );
                        let nhdr = sh_hdr_s.wrapping_add(cy_n);
                        let n_args = (super::tc_lds_u32_s(nhdr + 0) as u64)
                            | ((super::tc_lds_u32_s(nhdr + 4) as u64) << 32);
                        let n_l = super::tc_lds_u32_s(nhdr + 8) as usize;
                        let n_rs = super::tc_lds_u32_s(nhdr + 16);
                        let n_nr = super::tc_lds_u32_s(nhdr + 20);
                        let (ndw, nds) =
                            super::fused_draft::draft_mxfp8_pair(n_args, 4 + n_l * 10 + 8);
                        let n_rr = n_lane >> 2;
                        let n_q = n_lane & 3;
                        let (n_sfa_lo, _) = super::tc_sfa_lane_info(n_lane);
                        if n_rr < n_nr {
                            let w_off = ((n_rs + n_rr) as usize) * INTER
                                + (ch as usize) * 2560
                                + ((nc as usize) << 7)
                                + ((n_q as usize) << 5);
                            nw0 = super::w_ldg_v4_u64_l2ef((ndw as *const u8).add(w_off) as *const u32);
                        }
                        if n_sfa_lo < n_nr {
                            let sc_off = ((n_rs + n_sfa_lo) as usize) * (INTER / 32)
                                + (ch as usize) * 80
                                + ((nc as usize) << 2);
                            nsc = super::tc_ld_nc_u32((nds as *const u8).add(sc_off) as *const u32);
                        }
                    }
                    c128 += 1;
                }
                if ch < 2 && q == 0 {
                    let p_warp: u32;
                    let p_lane: u32;
                    let cy_p: u32;
                    cuda_device::ptx_asm!(
                        "mov.u32 %0, %%tid.y;\n\tmov.u32 %1, %%tid.x;\n\tmov.u32 %2, %%ctaid.y;",
                        out("=r") p_warp,
                        out("=r") p_lane,
                        out("=r") cy_p,
                    );
                    let phdr = sh_hdr_s.wrapping_add(cy_p);
                    let p_rr = p_lane >> 2;
                    let p_nr = super::tc_lds_u32_s(phdr + 20);
                    if p_rr < p_nr {
                        let p_args = (super::tc_lds_u32_s(phdr + 0) as u64)
                            | ((super::tc_lds_u32_s(phdr + 4) as u64) << 32);
                        let p_l = super::tc_lds_u32_s(phdr + 8) as usize;
                        let p_rs = super::tc_lds_u32_s(phdr + 16);
                        let (pdw, _) =
                            super::fused_draft::draft_mxfp8_pair(p_args, 4 + p_l * 10 + 8);
                        let w_next = p_warp ^ ((ch + 1) & 1);
                        let kn = ((w_next * 20) >> 3) as usize;
                        let off_next = ((p_rs + p_rr) as usize) * INTER
                            + ((ch + 1) as usize) * 2560
                            + (kn << 7);
                        mlp_prefetch_l2((pdw as *const u8).add(off_next));
                        mlp_prefetch_l2((pdw as *const u8).add(off_next + 128));
                    }
                }
            }

            ch += 1;
            if ch < 3 {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }

        // Reduce 8 warps in Bank-0 tail `[5280..5792)` (`512` f32 words = `2,048 B`).
        let sh_s = super::tc_lds_u32_s(sh_hdr_s + 24);
        let sh_red_s = sh_s + 5280 * 4;
        let r_tid: u32;
        cuda_device::ptx_asm!(
            "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %0, %%ty, 32, %%tx; }",
            out("=r") r_tid,
        );
        let r_warp = r_tid >> 5;
        let r_lane = r_tid & 31;
        let group_id = r_lane >> 2;
        let col0 = (r_lane & 3) << 1;
        let w_off = r_warp * 64;
        super::tc_sts_f32_s(sh_red_s + ((w_off + group_id * 8 + col0) << 2), d0);
        super::tc_sts_f32_s(sh_red_s + ((w_off + group_id * 8 + col0 + 1) << 2), d1);
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let e_args = (super::tc_lds_u32_s(sh_hdr_s + 0) as u64)
            | ((super::tc_lds_u32_s(sh_hdr_s + 4) as u64) << 32);
        let e_l = super::tc_lds_u32_s(sh_hdr_s + 8);
        let e_rs = super::tc_lds_u32_s(sh_hdr_s + 16);
        let e_nr = super::tc_lds_u32_s(sh_hdr_s + 20);
        let e_tb = super::tc_lds_u32_s(sh_hdr_s + 36);
        let e_cur_b = super::tc_lds_u32_s(sh_hdr_s + 40);

        if r_tid < 32 {
            let active = r_tid < e_nr;
            let r_loc = if active { r_tid } else { 0u32 };
            let r_global = (e_rs as usize) + (r_loc as usize);
            macro_rules! sum_tok {
                ($t:expr) => {{
                    if active && e_cur_b > $t {
                        let off_b = (r_loc * 8 + $t) << 2;
                        let mut v = 0.0f32;
                        let mut ww = 0u32;
                        while ww < 8 {
                            v += super::tc_lds_f32_s(sh_red_s + (ww << 8) + off_b);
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
            let s4 = sum_tok!(4u32);
            let s5 = sum_tok!(5u32);
            let s6 = sum_tok!(6u32);
            let s7 = sum_tok!(7u32);
            let prev_s = if active && e_tb > 0 {
                super::tc_lds_f32_s(sh_hdr_s + 44 + (r_loc << 2))
            } else {
                0.0f32
            };
            let ep_ctr = (super::tc_lds_u32_s(sh_hdr_s + 28) as u64)
                | ((super::tc_lds_u32_s(sh_hdr_s + 32) as u64) << 32);
            let sumsq_ptr = if ep_ctr != 0 {
                (ep_ctr + super::fused_draft::D_SUMSQ_A_OFF) as *mut f32
            } else {
                core::ptr::null_mut()
            };
            super::fused_st_dq_conv2_step::epilogue_conv2_finish_vec_add_sumsq_batch8(
                e_args,
                e_l,
                true,
                active,
                r_tid,
                sumsq_ptr,
                r_global,
                e_tb as usize,
                e_cur_b as usize,
                prev_s,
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
                super::tc_sts_f32_s(sh_hdr_s + 44 + (r_loc << 2), s7);
            }
        }

        tok_base = e_tb + e_cur_b;
        if tok_base < super::tc_lds_u32_s(sh_hdr_s + 12) {
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }

    // Signal `D_CTR_MLP_DONE[l]` directly from parked Bank-0 `sh_hdr_s`.
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let sig_tx: u32;
    let sig_ty: u32;
    cuda_device::ptx_asm!(
        "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%tid.y;",
        out("=r") sig_tx,
        out("=r") sig_ty,
    );
    if (sig_tx | sig_ty) == 0 {
        let r_ctr = (super::tc_lds_u32_s(sh_hdr_s + 28) as u64)
            | ((super::tc_lds_u32_s(sh_hdr_s + 32) as u64) << 32);
        let r_l = super::tc_lds_u32_s(sh_hdr_s + 8);
        if r_ctr != 0 {
            let done_ctr = (r_ctr + D_CTR_MLP_DONE_OFF + (r_l as u64) * 128) as *mut u32;
            mlp_red_release_gpu_add_u32(done_ctr);
        }
    }
}

/// Stage-7D native MXFP8 `L.3` gate+up+SwiGLU -> release `D_CTR_MLP_GU[l]` (`+376`).
#[inline(always)]
pub(crate) unsafe fn run_s7c_gu_release(cx: &Ctx, l: u32) {
    {
        let mut v_args = cx.args;
        let mut v_l = l;
        cuda_device::ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let li = v_l as usize;
        let block_size = super::arg_u64(v_args, A_B) as i32;
        if !cx.is_barrier_walk() && cx.bx == 0 && cx.tid == 0 {
            let x_u = super::arg_u64(v_args, A_X);
            let act_u = super::arg_u64(v_args, A_ACT);
            let (chk_ctr, _) = super::fused_draft::d_ctr_base_and_gen(cx.dt);
            let (gw_mx, gs_mx) = if li < DFLASH2_NUM_LAYERS {
                super::fused_draft::draft_mxfp8_pair(v_args, 4 + li * 10 + 4)
            } else {
                (0, 0)
            };
            let (uw_mx, us_mx) = if li < DFLASH2_NUM_LAYERS {
                super::fused_draft::draft_mxfp8_pair(v_args, 4 + li * 10 + 6)
            } else {
                (0, 0)
            };
            if block_size <= 0
                || li >= DFLASH2_NUM_LAYERS
                || x_u == 0
                || (x_u & 15) != 0
                || act_u == 0
                || chk_ctr == 0
                || cx.dt == 0
                || gw_mx == 0
                || gs_mx == 0
                || uw_mx == 0
                || us_mx == 0
                || ((gw_mx | uw_mx) & 31) != 0
                || ((gs_mx | us_mx) & 3) != 0
            {
                super::refuse_trap();
            }
        }
        if cx.is_barrier_walk() || block_size <= 0 || li >= DFLASH2_NUM_LAYERS {
            return;
        }
    }

    let bx: u32;
    let tid: u32;
    let mut s_args = cx.args;
    let mut s_l = l;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %2, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %3, %%ty, 32, %%tx; }",
        inout("+l") s_args,
        inout("+r") s_l,
        out("=r") bx,
        out("=r") tid,
        clobber("memory"),
    );
    if bx >= FUSED_CTAS as u32 {
        return;
    }
    let b = super::arg_u64(s_args, A_B) as u32;
    mlp_gu_tc_s7c(cx, s_args, s_l, bx, tid, b);
    cuda_device::ptx_asm!("", clobber("memory"));
}

/// Stage-7D native MXFP8 `L.3` `down_proj + conv2_finish_mlp + vec_add_mlp` -> release `D_CTR_MLP_DONE[l]`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_down_conv_add(cx: &Ctx, l: u32, d_ctr_base: u64, d_gen: u32) {
    {
        let mut v_args = cx.args;
        let mut v_l = l;
        cuda_device::ptx_asm!("", inout("+l") v_args, inout("+r") v_l, clobber("memory"));
        let li = v_l as usize;
        let block_size = super::arg_u64(v_args, A_B) as i32;
        if !cx.is_barrier_walk() && cx.bx == 0 && cx.tid == 0 {
            let act_u = super::arg_u64(v_args, A_ACT);
            let (dw_mx, ds_mx) = if li < DFLASH2_NUM_LAYERS {
                super::fused_draft::draft_mxfp8_pair(v_args, 4 + li * 10 + 8)
            } else {
                (0, 0)
            };
            if block_size <= 0
                || li >= DFLASH2_NUM_LAYERS
                || act_u == 0
                || (act_u & 15) != 0
                || d_ctr_base == 0
                || cx.dt == 0
                || super::arg_u64(v_args, CONV2_COEF_SLOT) == 0
                || super::arg_u64(v_args, CONV2_MLP_BASE_SLOT + li) == 0
                || super::arg_u64(v_args, VEC_RES_SLOT) == 0
                || dw_mx == 0
                || ds_mx == 0
                || (dw_mx & 31) != 0
                || (ds_mx & 3) != 0
            {
                super::refuse_trap();
            }
        }
        if cx.is_barrier_walk() || block_size <= 0 || li >= DFLASH2_NUM_LAYERS {
            return;
        }
    }

    let bx: u32;
    let tid: u32;
    let mut s_args = cx.args;
    let mut s_l = l;
    let mut s_ctr = d_ctr_base;
    let mut s_gen = d_gen;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %4, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %5, %%ty, 32, %%tx; }",
        inout("+l") s_args,
        inout("+r") s_l,
        inout("+l") s_ctr,
        inout("+r") s_gen,
        out("=r") bx,
        out("=r") tid,
        clobber("memory"),
    );
    if bx >= FUSED_CTAS as u32 {
        return;
    }
    let b = super::arg_u64(s_args, A_B) as u32;
    mlp_down_tc_s7c(cx, s_args, s_l, s_ctr, s_gen, bx, tid, b);
    cuda_device::ptx_asm!("", clobber("memory"));
}
