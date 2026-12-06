// Stage `hc_norm` (id S_HC_NORM = 1). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:285-332 (fn grouped_rmsnorm_4x,
//   #[kernel] at :284), duplicated not modified.
// WIRED HOST CALL SITE (megakernel profile, AKS_MEGA=1): `attn_stages` calls
//   hc_mix at native_engine.rs:8707-8711 (attn tap, index l) and
//   `moe_stages_cert` at :9050-9054 (ffn tap, index 48 + l). Both pass
//   inject_w = Some(..), eps = 1e-6 and skip_norm = FALSE, so the launch this
//   stage ports is hc_mix's own (:3563-3567, inside `unsafe fn hc_mix` :3556):
//   cfg1((4,1,1),(1024,1,1)) with args res, norm, &model.d_xn,
//   dim = HIDDEN as i32, eps. VERDICT: this port IS the wired arm. Unlike
//   hc_down, grouped_rmsnorm_4x has no persistent twin -- neither
//   `model.weight_stream` (AKS_PDL_PREFETCH=1/AKS_PDL_CTAS=376, the serving
//   defaults) nor `cm.hc_fp8`/`model.trunk_nvfp4` switches this launch, so the
//   same entry runs under every profile.
//   skip_norm IS set on the EAGER ladder only (step_layer :4565 passes
//   `hc_cnorm_f2_on() && l >= 2`, :4612 the ffn twin), where
//   hc_combine_norm_fused writes d_xn instead. That is not the wired config:
//   the fused program must run the norm at EVERY tap, as it does.
//   Other launches of the same kernel -- :4221 (eager head twin), :9339,
//   :9384, :9397, :9473, :9568, :9579 (MTP/verify) -- have their own
//   res/norm/out and are NOT this stage. `mega_head_tail`'s launch at
//   :9256-9259 IS covered, but as the separate head TAP (l = 96, see HEAD TAP
//   below); the MTP taps remain out of scope.
// ARG PLAN (slot -> host expression that produces the value), base = SID*64:
//   64+0 A_RES  -> model.d_res_hc.device_ptr()                 f32 [HC*HIDDEN]
//   64+1 A_XN   -> model.d_xn.device_ptr()                     f32 [HC*HIDDEN]
//   64+2 A_NORM -> device u64[97] of norm-weight pointers, built once by the
//                  host from the per-layer Vec<CudaSlice<u8>> banks:
//                    entry [0..48)  = cm.hc_attn_norm[i].device_ptr()
//                    entry [48..96) = cm.hc_ffn_norm[i].device_ptr()
//                    entry [96]     = cm.hc_head_norm.device_ptr()  (HEAD TAP)
//                  (each f32 [HC*HIDDEN]; the original `hc_norm` argument of
//                  hc_mix at the call site, indexed per stream inside the body)
//   64+3 A_DIM  -> HIDDEN as u64                               (2560)
//   64+4 A_EPS  -> (1e-6f32).to_bits() as u64
//   `l` selects the A_NORM entry: the original's `hc_norm` is the only
//   layer-varying operand here (res/xn/dim/eps are layer-invariant), so the
//   program passes the layer index for the ATTN tap, `48 + layer` for the FFN
//   tap and 96 for the head tap.
// GRID (4,1,1) BLOCK 1024 original -> BLOCK 256 fused, SH_F32 = SH_BASE + 1024:
//   SUM[1024] (the original's SharedArray<f32,1024>) stands at arena offsets
//   SH_BASE..SH_BASE+1024 = [0,1024) (`SH_BASE = 0`, EOF): 4 KB of the 48 KB.
//
// BLOCK SHAPE (the one non-coordinate part of the port, and why it still is
// bit-identical): the original is 4 CTAs x 1024 threads and its reduction tree
// strides blockDim (SUM[tid] += SUM[tid+stride] for stride = 512,256,...,1),
// the same values in the same pairwise association. Over the fused 256-thread
// CTA every lane owns four VIRTUAL thread ids (vt = tid, tid+256, tid+512,
// tid+768) and replays the original's work for each vt:
//   * phase 1: each vt accumulates its own sum-of-squares with the original
//     loop `i = vt; i += 1024` -- identical add order per vt, SUM[vt] written
//     once, so no re-association;
//   * phase 2: for each tree level the vt set {tid, tid+256, ...} < stride is
//     updated in the original order SUM[vt] + SUM[vt+stride]; each level's
//     writes are a disjoint set whose sources are the previous level's values,
//     so lane-issue order cannot change any result -- the tree is the same
//     tree at the same addresses;
//   * phase 3: write-back `dst[i] = src[i]*scale*(w[i]+1.0)` replayed per vt
//     over i = vt, vt+1024, ... -- distinct indices, identical expression.
// A barrier separates the phases and every tree level, as in the original, so
// all 256 threads reach it (no tid guard, no sync_n). BARRIER LEDGER: every one
// of them is `thread::sync_threads()` = `bar.sync 0` with all 256 threads, so
// the interval has ONE (id, count) pair and id 2 (`stage_sync`) is never used
// inside a body. TRIO REFERENCE (slice 20): `hc_down`/`hc_up` took
// `sync_n(128)` on id 0 -- unsupportable beside this (0,256) inside ONE merged
// interval (qsa_prep/gateup bug class); both now call this exact barrier, so
// the trio satisfies CONTRACT.md's one-(id,count) rule with no second id.
// Layer taps issue 11 barriers (1 + 10 tree levels), the head tap 9 (1 + 8);
// uniform per CTA (`vb` depends only on `cx.bx`), the last one before `SUM[0]`.
//
// HEAD TAP (S_HEAD_NORM = 27; `mega_head_tail`, native_engine.rs:9256-9259):
//   `run(cx, 96)` runs this same body with `cm.hc_head_norm`
//   (loader: `hc_head_norm: CudaSlice<u8>`, F32 [4*HIDDEN] = [10240],
//   aksie_loader.rs:1963 declared / :2097-2098 uploaded) instead of a layer
//   bank. res/xn/dim/eps are the SAME operands (`d_res_hc`, `d_xn`, HIDDEN,
//   1e-6 -- verbatim the args of the :9257-9258 launch), so the tap needs only
//   table entry 96:
//   REQUIRED TABLE LENGTH: A_NORM becomes u64[97] (was u64[96]). The host CAN
//   build it: entries 0..48/48..96 are `cm.hc_attn_norm[i]`/`cm.hc_ffn_norm[i]`
//   (the same two pointers build_mega already stores per layer, wt[b+0] at
//   :8376 and wt[b+6] at :8382) and [96] = cm.hc_head_norm, the same
//   pointer already in `dt[51]` = MG_D_HCH_NORM (:8361). NO PRODUCER EXISTS YET
//   -- build_mega fills wt/dt only; the 97-entry array still has to be
//   allocated and its pointer bound to slot A_NORM.
//   THREAD COUNT: the head launch is `cfg1((4,1,1),(256,1,1))` (:9259) and
//   grouped_rmsnorm_4x uses `nthr = blockDim.x` for the sum stride AND the
//   tree, so the head tap must replay nthr = 256 (one virtual thread id per
//   fused lane, tree 128..1) -- NOT the layer taps' 1024 replay. The fused CTA
//   is exactly 256 threads, so the head tap is the original launch verbatim
//   (no vt replay), while indices 0..95 keep the 4x1024 replay unchanged.
//   HEAD-TAP AUDIT RESULT: `nthr` is the only value keyed on l == 96; for
//   l < 96 the body is byte-for-byte the pre-patch code path (vt_per_lane =
//   1024/256 = 4, tree 512..1), so the patch cannot move a layer tap.
//   ARENA (head tap too): SUM stays at words [0,1024) of the 48 KB CTA arena;
//   the 256-wide head tree only ever reads/writes [0,256), the rest is stale
//   but never addressed, so the same `SH_F32 = 1024` partition serves both.
//   SLOT/BLOB AUDIT (head-taps.md §3 row 1): the head tap addresses slots
//   64/65/66/67/68 off the `S_HC_NORM` base, never off `S_HEAD_NORM` (27 ->
//   1728, whose block stays empty), and `ARG_STRIDE` is 64 in both the old
//   `u64[S_MAX*64]` blob and the frozen `u64[6144]` blob, so NO offset in this
//   file depends on the blob length. The only length this stage can overflow
//   is the `A_NORM` BANK: entry 96 needs 97 words (`HC_NORM_TABLE_U64`), the
//   pre-head-tap 96-word bank would read one word past its end.
use super::fused::{Ctx, FUSED_CTAS};
use super::*;

/// Original launch grid: one CTA per hyper-connection stream (HC = 4).
pub const GRID: (u32, u32) = (4, 1);
/// Fused CTA width.
pub const BLOCK: usize = 256;
/// Shared f32 words: SUM[1024] at `SH_BASE` = 0 (warp-tree path uses [0..8)).
pub const SH_F32: usize = SH_BASE + 1024;

/// The tap index of the head-tail norm (`S_HEAD_NORM = 27`): `run(cx, 96)`
/// selects `A_NORM[96] = cm.hc_head_norm`.
pub const HEAD_TAP: u32 = 96;
const HC_NORM_TABLE_U64: usize = 97;
const _: () = assert!(HEAD_TAP as usize + 1 == HC_NORM_TABLE_U64);
const ORIG_NTHR: usize = 1024;
const HEAD_NTHR: usize = 256;

const A_RES: usize = super::fused::S_HC_NORM as usize * super::fused::ARG_STRIDE;
const A_XN: usize = A_RES + 1;
const A_NORM: usize = A_RES + 2;
const A_DIM: usize = A_RES + 3;
const A_EPS: usize = A_RES + 4;
/// Phase 2 Verify [32..48) slots (`S_HC_NORM = 1`): multi-row `b.res` & `b.xn`.
const V_RES: usize = A_RES + 32;
const V_XN: usize = A_RES + 33;

const S_COMBINE_MEGA_BASE: usize = super::fused::S_COMBINE_MEGA as usize * super::fused::ARG_STRIDE;
const A_COMBINE_BLOCK_OUT: usize = S_COMBINE_MEGA_BASE + 1;
const A_COMBINE_INJECT: usize = S_COMBINE_MEGA_BASE + 2;
/// WE-F2 `A_RESFP` (blob word 2053): preserved under M6 (`M6-C` fix).
const A_COMBINE_RESFP: usize = S_COMBINE_MEGA_BASE + 5;
const RESFP_TAPS: usize = 2 * 48;
const RESFP_COLS: usize = 3;

const PRE_COMBINE_BASE: usize = super::fused::P_COMBINE as usize * super::fused::ARG_STRIDE;
pub(crate) const PRE_COMBINE_ATTN: usize = PRE_COMBINE_BASE + 1;
pub(crate) const PRE_COMBINE_INJECT: usize = PRE_COMBINE_BASE + 2;
pub(crate) const PRE_COMBINE_INJ_ROW: usize = PRE_COMBINE_BASE + 6;
pub(crate) const PRE_COMBINE_NREAL: usize = PRE_COMBINE_BASE + 8;

const PRE_W: usize = 16;
const PRE_W_MAX: u32 = 2048;
const BATCH_MAX_ROWS: u32 = 16;
const VERIFY_W: u32 = super::fused::VERIFY_ROWS_MAX;
const _: () = assert!(PRE_W == 16 && VERIFY_W == 8 && PRE_W_MAX == 2048 && BATCH_MAX_ROWS == 16);

use super::st_v4_f32 as st_v4;

/// Creates an L2 `evict_normal` cache policy descriptor (`PTX ISA 7.4+`, SM_80+),
/// overriding Mode-1 `CU_ACCESS_POLICY_WINDOW` `missProp = STREAMING` (`evict_first`)
/// so `hc_norm.weight` (`10 KB/slab`) stays hot in L2 across all `94` CTAs/slab while
/// `hc_down` weights stream with `L1::no_allocate` / `evict_first`.
#[inline(always)]
pub(crate) unsafe fn l2_policy_evict_normal() -> u64 {
    let policy: u64;
    cuda_device::ptx_asm!(
        "createpolicy.fractional.L2::evict_normal.b64 %0, %1;",
        out("=l") policy,
        in("f") 1.0f32,
    );
    policy
}

/// Prefetches a 128 B line into L2 with `evict_normal` priority (`PTX ISA 7.4+`, SM_80+),
/// preventing Mode-1 `missProp = STREAMING` from tagging `hc_norm.weight` `evict_first`.
#[inline(always)]
unsafe fn prefetch_l2_evict_normal(p: *const u8) {
    cuda_device::ptx_asm!("prefetch.global.L2::evict_normal [%0];", in("l") p);
}

/// Read-only cached 16 B norm weight load (`ld.global.nc.L1::evict_last.L2::cache_hint.b128`,
/// CUDA 13.4 `cccl/cuda/__ptx/instructions/generated/ld.h:3585`): pins `10 KB/slab` in L1
/// across co-resident CTAs on the same SM and in L2 (`evict_normal`) across all `94` CTAs/slab.
#[inline(always)]
pub(crate) unsafe fn w_ldg_nc_l2norm_v4_f32(p: *const f32, policy: u64) -> (f32, f32, f32, f32) {
    let lo: u64;
    let hi: u64;
    cuda_device::ptx_asm!(
        "{ .reg .b128 %%v; ld.global.nc.L1::evict_last.L2::cache_hint.b128 %%v, [%2], %3; mov.b128 {%0, %1}, %%v; }",
        out("=l") lo,
        out("=l") hi,
        in("l") p,
        in("l") policy,
    );
    (
        f32::from_bits(lo as u32),
        f32::from_bits((lo >> 32) as u32),
        f32::from_bits(hi as u32),
        f32::from_bits((hi >> 32) as u32),
    )
}

/// Stage-7 F1 cache-hinted `8 B` (`4 x bf16`) embed-table vector load (`L1::evict_last +
/// L2::evict_normal`) unpacked bit-identically to `fused_st_embed` (`(bits as u32) << 16`).
#[inline(always)]
unsafe fn embed_ldg_v4_bf16_to_f32(
    embed_row: *const u8,
    i: usize,
    l2_pol: u64,
) -> (f32, f32, f32, f32) {
    let bits: u64;
    cuda_device::ptx_asm!(
        "ld.global.nc.L1::evict_last.L2::cache_hint.b64 %0, [%1], %2;",
        out("=l") bits,
        in("l") embed_row.add(i * 2),
        in("l") l2_pol,
    );
    let w0 = bits as u32;
    let w1 = (bits >> 32) as u32;
    (
        f32::from_bits((w0 & 0xFFFF) << 16),
        f32::from_bits(w0 & 0xFFFF_0000),
        f32::from_bits((w1 & 0xFFFF) << 16),
        f32::from_bits(w1 & 0xFFFF_0000),
    )
}

/// GPU-scope release-only 64-bit atomic add (+n): drains prior CTA reads/writes to GPU
/// scope WITHOUT emitting `CCTL.IVALL`, preserving `L1::evict_last` residency of
/// `hc_norm.weight` across co-resident peer CTAs on the same SM (`#1526` Rank #5).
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

#[inline(always)]
unsafe fn shfl_idx0_f32(v: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;",
        out("=f") out,
        in("f") v,
    );
    out
}

#[inline(always)]
unsafe fn red_add_f64(p: *mut f64, v: f64) {
    cuda_device::ptx_asm!("red.global.add.f64 [%0], %1;", in("l") p, in("d") v);
}

#[inline(always)]
unsafe fn resfp_add(row: *mut f64, vs: [f32; 4], n: usize) {
    let mut s = 0.0f64;
    let mut q = 0.0f64;
    let mut i = 0usize;
    while i < n {
        let v = vs[i] as f64;
        s += v;
        q += v * v;
        i += 1;
    }
    red_add_f64(row, s);
    red_add_f64(row.add(1), q);
    red_add_f64(row.add(2), n as f64);
}

#[inline(always)]
unsafe fn a64_row(args: u64, slot: usize, row: u32, stride_bytes: u64) -> u64 {
    arg_u64(args, slot) + row as u64 * stride_bytes
}

#[inline(always)]
unsafe fn combine_fp_ptr(args: u64, l: u32, fold_combine: bool) -> *mut f64 {
    if !fold_combine {
        return core::ptr::null_mut();
    }
    let bank = arg_u64(args, A_COMBINE_RESFP) as *mut f64;
    if bank.is_null() {
        return core::ptr::null_mut();
    }
    let prev_tap = if l < super::fused::HC_FFN_TAP {
        (super::fused::HC_FFN_TAP + l - 1) as usize
    } else if l < HEAD_TAP {
        (l - super::fused::HC_FFN_TAP) as usize
    } else {
        (super::fused::HC_FFN_TAP + 47) as usize
    };
    if prev_tap >= RESFP_TAPS {
        core::ptr::null_mut()
    } else {
        bank.add(prev_tap * RESFP_COLS)
    }
}

#[inline(always)]
pub(crate) fn hc_combine_weight(inj: f32) -> f32 {
    let t: f32;
    unsafe {
        cuda_device::ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t, in("f") inj * 0.125f32);
    }
    1.0f32 + t
}

/// Fast Blackwell SFU `1.0 / sqrt(tot / 2560.0 + eps)` via `rsqrt.approx.f32` + 1 Newton-Raphson
/// refinement (`<= 0.5 ULP` across `[0, f32::MAX]`, 0-ULP identical across all `hc_norm` paths,
/// zero `__cuda_sm3x_div_rn_noftz_f32_slowpath` / `__cuda_sm20_rcp_rn_f32_slowpath` calls).
#[inline(always)]
pub(crate) fn hc_inv_rms_2560(tot: f32, eps: f32) -> f32 {
    let mean = tot.mul_add(1.0f32 / 2560.0f32, eps);
    let y: f32;
    unsafe {
        cuda_device::ptx_asm!("rsqrt.approx.f32 %0, %1;", out("=f") y, in("f") mean);
    }
    let half_m = mean * 0.5f32;
    y.mul_add((-half_m).mul_add(y * y, 0.5f32), y)
}

/// Load Phase 1 residual/combine operands on demand (`a64_row` preserved for `v10_count`).
#[inline(always)]
unsafe fn load_phase1_ptrs<const MODE: u8>(
    args_u: u64,
    tap_u: u32,
    c: u32,
    prow: u32,
    dim: usize,
    fold_combine: bool,
) -> (*const f32, *const f32, f32, *mut f64) {
    let c_usize = c as usize;
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let src_all = if MODE == 0 {
        arg_u64(args_u, A_RES) as *const f32
    } else if MODE == 1 {
        let res_stride_bytes = arg_u64(args_u, p_base + 6) * 4;
        a64_row(args_u, p_base, prow, res_stride_bytes) as *const f32
    } else {
        let row_stride_bytes = GRID.0 as u64 * dim as u64 * 4;
        a64_row(args_u, V_RES, prow, row_stride_bytes) as *const f32
    };
    let src = src_all.add(c_usize * dim);
    if fold_combine {
        if MODE == 0 {
            let bo = arg_u64(args_u, A_COMBINE_BLOCK_OUT) as *const f32;
            let inj = arg_u64(args_u, A_COMBINE_INJECT) as *const f32;
            let cw = hc_combine_weight(*inj.add(c_usize));
            let fp_ptr = combine_fp_ptr(args_u, tap_u, true);
            (src, bo, cw, fp_ptr)
        } else if MODE == 1 {
            let inj_row = arg_u64(args_u, PRE_COMBINE_INJ_ROW) as usize;
            let bo = (arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32).add(prow as usize * dim);
            let inj =
                (arg_u64(args_u, PRE_COMBINE_INJECT) as *const f32).add(prow as usize * inj_row);
            let cw = hc_combine_weight(*inj.add(c_usize));
            (src, bo, cw, core::ptr::null_mut())
        } else {
            let bo = (arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32).add(prow as usize * dim);
            let inj = (arg_u64(args_u, PRE_COMBINE_INJECT) as *const f32).add(prow as usize * 4);
            let cw = hc_combine_weight(*inj.add(c_usize));
            (src, bo, cw, core::ptr::null_mut())
        }
    } else {
        (src, core::ptr::null(), 0.0f32, core::ptr::null_mut())
    }
}

/// Reload Phase 3 weight/output (and residual on uncached path) from `args` after `bar.sync`.
#[inline(always)]
unsafe fn load_phase3_ptrs<const MODE: u8>(
    post_args: u64,
    tap_u: u32,
    c: u32,
    prow: u32,
    dim: usize,
) -> (*const f32, *mut f32, *const f32) {
    let c_usize = c as usize;
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let (w_all, dst_all, src_all) = if MODE == 0 {
        (
            norm_table_entry(arg_u64(post_args, A_NORM) as *const u64, tap_u) as *const f32,
            arg_u64(post_args, A_XN) as *mut f32,
            arg_u64(post_args, A_RES) as *const f32,
        )
    } else if MODE == 1 {
        let xn_stride_bytes = arg_u64(post_args, p_base + 7) * 4;
        let res_stride_bytes = arg_u64(post_args, p_base + 6) * 4;
        (
            norm_table_entry(arg_u64(post_args, p_base + 2) as *const u64, tap_u) as *const f32,
            a64_row(post_args, p_base + 1, prow, xn_stride_bytes) as *mut f32,
            a64_row(post_args, p_base, prow, res_stride_bytes) as *const f32,
        )
    } else {
        let row_stride_bytes = GRID.0 as u64 * dim as u64 * 4;
        (
            norm_table_entry(arg_u64(post_args, A_NORM) as *const u64, tap_u) as *const f32,
            a64_row(post_args, V_XN, prow, row_stride_bytes) as *mut f32,
            a64_row(post_args, V_RES, prow, row_stride_bytes) as *const f32,
        )
    };
    let off = c_usize * dim;
    (w_all.add(off), dst_all.add(off), src_all.add(off))
}

#[inline(always)]
unsafe fn check_vec_ok<const MODE: u8>(
    args_u: u64,
    tap_u: u32,
    c: u32,
    prow: u32,
    dim_u: u32,
    fold_combine: bool,
) -> bool {
    if dim_u % 4 != 0 {
        return false;
    }
    let dim = dim_u as usize;
    let c_usize = c as usize;
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let (src_all, w_ptr, dst_all) = if MODE == 0 {
        (
            arg_u64(args_u, A_RES) as *const f32,
            norm_table_entry(arg_u64(args_u, A_NORM) as *const u64, tap_u) as *const f32,
            arg_u64(args_u, A_XN) as *const f32,
        )
    } else if MODE == 1 {
        let res_stride_bytes = arg_u64(args_u, p_base + 6) * 4;
        let xn_stride_bytes = arg_u64(args_u, p_base + 7) * 4;
        (
            a64_row(args_u, p_base, prow, res_stride_bytes) as *const f32,
            norm_table_entry(arg_u64(args_u, p_base + 2) as *const u64, tap_u) as *const f32,
            a64_row(args_u, p_base + 1, prow, xn_stride_bytes) as *const f32,
        )
    } else {
        let row_stride_bytes = GRID.0 as u64 * dim as u64 * 4;
        (
            a64_row(args_u, V_RES, prow, row_stride_bytes) as *const f32,
            norm_table_entry(arg_u64(args_u, A_NORM) as *const u64, tap_u) as *const f32,
            a64_row(args_u, V_XN, prow, row_stride_bytes) as *const f32,
        )
    };
    let bo_ok = if fold_combine {
        let bo = if MODE == 0 {
            arg_u64(args_u, A_COMBINE_BLOCK_OUT) as *const f32
        } else {
            (arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32).add(prow as usize * dim)
        };
        (bo as usize) & 15 == 0
    } else {
        true
    };
    let off = c_usize * dim;
    (src_all.add(off) as usize) & 15 == 0
        && (w_ptr.add(off) as usize) & 15 == 0
        && (dst_all.add(off) as usize) & 15 == 0
        && bo_ok
}

#[inline(always)]
unsafe fn cached_phase1<const MODE: u8>(
    args_u: u64,
    tid_u: u32,
    tap_u: u32,
    cp: u32,
    fold_combine: bool,
    write_res: bool,
) -> (
    f32,
    (f32, f32, f32, f32),
    (f32, f32, f32, f32),
    (f32, f32, f32, f32),
) {
    let c_stream = cp & 3;
    // Warm all 80 cache lines (10 KB) of stream `c_stream`'s norm weights into L2 (`evict_normal`) at t=0.
    if tid_u < 80 {
        let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
        let norm_slot = if MODE == 1 { p_base + 2 } else { A_NORM };
        let w_base = norm_table_entry(arg_u64(args_u, norm_slot) as *const u64, tap_u);
        if w_base != 0 {
            let w_pre = (w_base as *const u8).add((c_stream as usize) * (2560 * 4));
            prefetch_l2_evict_normal(w_pre.add((tid_u as usize) * 128));
        }
    }
    let (src, block_out, combine_w, fp) =
        load_phase1_ptrs::<MODE>(args_u, tap_u, c_stream, cp >> 2, 2560, fold_combine);
    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;
    if fold_combine {
        // Batch all 6 L1-pinned 16B loads before issuing any store (1 RTT vs 3 serial).
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let b0 = super::tc_ld_l1el_v4_f32(block_out.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let b1 = super::tc_ld_l1el_v4_f32(block_out.add(i1));
        let (r2, b2) = if has2 {
            (
                super::tc_ld_l1el_v4_f32(src.add(i2)),
                super::tc_ld_l1el_v4_f32(block_out.add(i2)),
            )
        } else {
            (
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            )
        };
        let c0 = (
            r0.0 + b0.0 * combine_w,
            r0.1 + b0.1 * combine_w,
            r0.2 + b0.2 * combine_w,
            r0.3 + b0.3 * combine_w,
        );
        let c1 = (
            r1.0 + b1.0 * combine_w,
            r1.1 + b1.1 * combine_w,
            r1.2 + b1.2 * combine_w,
            r1.3 + b1.3 * combine_w,
        );
        let c2 = (
            r2.0 + b2.0 * combine_w,
            r2.1 + b2.1 * combine_w,
            r2.2 + b2.2 * combine_w,
            r2.3 + b2.3 * combine_w,
        );
        if write_res {
            let src_mut = src as *mut f32;
            st_v4(src_mut.add(i0), c0.0, c0.1, c0.2, c0.3);
            st_v4(src_mut.add(i1), c1.0, c1.1, c1.2, c1.3);
            if has2 {
                st_v4(src_mut.add(i2), c2.0, c2.1, c2.2, c2.3);
            }
        }
        if !fp.is_null() {
            resfp_add(fp, [c0.0, c0.1, c0.2, c0.3], 4);
            resfp_add(fp, [c1.0, c1.1, c1.2, c1.3], 4);
            if has2 {
                resfp_add(fp, [c2.0, c2.1, c2.2, c2.3], 4);
            }
        }
        let mut local = c0.0 * c0.0 + c0.1 * c0.1 + c0.2 * c0.2 + c0.3 * c0.3;
        local += c1.0 * c1.0 + c1.1 * c1.1 + c1.2 * c1.2 + c1.3 * c1.3;
        if has2 {
            local += c2.0 * c2.0 + c2.1 * c2.1 + c2.2 * c2.2 + c2.3 * c2.3;
        }
        (local, c0, c1, c2)
    } else {
        let c0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let c1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let c2 = if has2 {
            super::tc_ld_l1el_v4_f32(src.add(i2))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let mut local = c0.0 * c0.0 + c0.1 * c0.1 + c0.2 * c0.2 + c0.3 * c0.3;
        local += c1.0 * c1.0 + c1.1 * c1.1 + c1.2 * c1.2 + c1.3 * c1.3;
        if has2 {
            local += c2.0 * c2.0 + c2.1 * c2.1 + c2.2 * c2.2 + c2.3 * c2.3;
        }
        (local, c0, c1, c2)
    }
}

/// Cached `dim == 2560` path: holds `c0..c2` in registers across the single barrier,
/// ping-ponging `SH_BASE + buf_off` (`0` vs `8`) so multi-row loops (`run_pre_w`) run
/// with `1` `bar.sync` per stream instead of `2` (0-ULP bit-identical to `reduce_sum_cta`),
/// reloads `eps`/`w`/`dst` only after `scale`, and drops all uncached loop state.
#[inline(always)]
unsafe fn hc_norm_cached<const MODE: u8>(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    tap_u: u32,
    c: u32,
    prow: u32,
    fold_combine: bool,
    write_res: bool,
    buf_off: usize,
) {
    let mut args_u = args_u;
    let mut tid_u = tid_u;
    let mut tap_u = tap_u;
    let mut cp = (c & 3) | (prow << 2);
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") cp,
        clobber("memory"),
    );

    let (local, c0, c1, c2) =
        cached_phase1::<MODE>(args_u, tid_u, tap_u, cp, fold_combine, write_res);
    let tot = reduce_sum_cta_1bar_at(cx, tid_u, local, buf_off);

    let mut post_args = args_u;
    cuda_device::ptx_asm!("", inout("+l") post_args, clobber("memory"));
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let eps_slot = if MODE == 1 { p_base + 4 } else { A_EPS };
    let eps = f32::from_bits(arg_u64(post_args, eps_slot) as u32);
    let mut scale = hc_inv_rms_2560(tot, eps);
    cuda_device::ptx_asm!(
        "",
        inout("+l") post_args,
        inout("+f") scale,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") cp,
        clobber("memory"),
    );

    let (w, dst, _) = load_phase3_ptrs::<MODE>(post_args, tap_u, cp & 3, cp >> 2, 2560);
    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;
    // Single `createpolicy` + batched L1::evict_last / L2::evict_normal weight loads before stores.
    let l2_pol = l2_policy_evict_normal();
    let w0 = w_ldg_nc_l2norm_v4_f32(w.add(i0), l2_pol);
    let w1 = w_ldg_nc_l2norm_v4_f32(w.add(i1), l2_pol);
    let w2 = if has2 {
        w_ldg_nc_l2norm_v4_f32(w.add(i2), l2_pol)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };
    st_v4(
        dst.add(i0),
        c0.0 * scale * (w0.0 + 1.0),
        c0.1 * scale * (w0.1 + 1.0),
        c0.2 * scale * (w0.2 + 1.0),
        c0.3 * scale * (w0.3 + 1.0),
    );
    st_v4(
        dst.add(i1),
        c1.0 * scale * (w1.0 + 1.0),
        c1.1 * scale * (w1.1 + 1.0),
        c1.2 * scale * (w1.2 + 1.0),
        c1.3 * scale * (w1.3 + 1.0),
    );
    if has2 {
        st_v4(
            dst.add(i2),
            c2.0 * scale * (w2.0 + 1.0),
            c2.1 * scale * (w2.1 + 1.0),
            c2.2 * scale * (w2.2 + 1.0),
            c2.3 * scale * (w2.3 + 1.0),
        );
    }
}

/// Single-path 16B `v4.f32` vectorized + 1-barrier ping-pong warp-tree stream norm (`dim == 2560`).
#[inline(always)]
unsafe fn hc_norm_stream<const MODE: u8>(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    tap_u: u32,
    c: u32,
    prow: u32,
    dim_u: u32,
    fold_combine: bool,
    write_res: bool,
    buf_off: usize,
) {
    if !check_vec_ok::<MODE>(args_u, tap_u, c, prow, dim_u, fold_combine) || dim_u != 2560 {
        refuse_unfilled_window();
    }
    hc_norm_cached::<MODE>(
        cx,
        args_u,
        tid_u,
        tap_u,
        c,
        prow,
        fold_combine,
        write_res,
        buf_off,
    );
}

#[inline(always)]
unsafe fn reduce_sum_cta_1bar_at(cx: &Ctx, tid_u: u32, local: f32, buf_off: usize) -> f32 {
    let sum = cx.sh_f32(SH_BASE + buf_off);
    let warp = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let wsum = warp::reduce_sum_f32(local);
    if lane == 0 {
        *sum.add(warp) = wsum;
    }
    thread::sync_threads();
    let mut tot = if lane < (BLOCK / 32) {
        *sum.add(lane)
    } else {
        0.0f32
    };
    tot += warp::shuffle_down_f32(tot, 4);
    tot += warp::shuffle_down_f32(tot, 2);
    tot += warp::shuffle_down_f32(tot, 1);
    shfl_idx0_f32(tot)
}

#[inline(always)]
unsafe fn reduce_sum_cta_1bar(cx: &Ctx, tid_u: u32, local: f32) -> f32 {
    reduce_sum_cta_1bar_at(cx, tid_u, local, 0)
}

/// Stage-2 decode-only `hc_norm` fast path (`dim == 2560`, 16B-aligned, `resfp == null`):
/// - Single-pass pointer load (zero 3x `args`/`norm_table` reload stalls)
/// - Upfront L2 prefetch of stream norm weights (`10 KB = 80` lines) at `t = 0`
/// - Batched `ld_v4` of `c0, c1, c2` (+ `bo`) before fire-and-forget `st_v4(src)`
/// - 1-barrier CTA reduction (`reduce_sum_cta_1bar`, cutting 2 -> 1 `bar.sync 0`)
/// - Batched `ld.global.nc.v4.f32` of `w0, w1, w2` before fire-and-forget `st_v4(dst)`
/// - Zero `resfp` branch bloat; exact 0-ULP arithmetic order vs `hc_norm_cached`.
#[inline(always)]
unsafe fn hc_norm_decode_fast(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    c: u32,
    src_all: *const f32,
    dst_all: *mut f32,
    w_all: *const f32,
    bo_ptr: *const f32,
    fold_combine: bool,
) {
    let off = (c as usize) * 2560;
    let src = src_all.add(off);
    let dst = dst_all.add(off);
    let w = w_all.add(off);

    // Warm all 80 cache lines (10 KB) of stream `c`'s norm weights into L2 (`evict_normal`) at t=0.
    if tid_u < 80 {
        prefetch_l2_evict_normal((w as *const u8).add((tid_u as usize) * 128));
    }

    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;

    let (c0, c1, c2, local) = if fold_combine {
        let inj = arg_u64(args_u, A_COMBINE_INJECT) as *const f32;
        let cw = hc_combine_weight(*inj.add(c as usize));

        // Batch all 6 L1-pinned global loads before any global store (no `clobber("memory")` serialization).
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let b0 = super::tc_ld_l1el_v4_f32(bo_ptr.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let b1 = super::tc_ld_l1el_v4_f32(bo_ptr.add(i1));
        let (r2, b2) = if has2 {
            (
                super::tc_ld_l1el_v4_f32(src.add(i2)),
                super::tc_ld_l1el_v4_f32(bo_ptr.add(i2)),
            )
        } else {
            (
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            )
        };

        let m0 = (
            r0.0 + b0.0 * cw,
            r0.1 + b0.1 * cw,
            r0.2 + b0.2 * cw,
            r0.3 + b0.3 * cw,
        );
        let m1 = (
            r1.0 + b1.0 * cw,
            r1.1 + b1.1 * cw,
            r1.2 + b1.2 * cw,
            r1.3 + b1.3 * cw,
        );
        let m2 = (
            r2.0 + b2.0 * cw,
            r2.1 + b2.1 * cw,
            r2.2 + b2.2 * cw,
            r2.3 + b2.3 * cw,
        );

        let src_mut = src as *mut f32;
        st_v4(src_mut.add(i0), m0.0, m0.1, m0.2, m0.3);
        st_v4(src_mut.add(i1), m1.0, m1.1, m1.2, m1.3);
        if has2 {
            st_v4(src_mut.add(i2), m2.0, m2.1, m2.2, m2.3);
        }

        let mut loc = m0.0 * m0.0 + m0.1 * m0.1 + m0.2 * m0.2 + m0.3 * m0.3;
        loc += m1.0 * m1.0 + m1.1 * m1.1 + m1.2 * m1.2 + m1.3 * m1.3;
        if has2 {
            loc += m2.0 * m2.0 + m2.1 * m2.1 + m2.2 * m2.2 + m2.3 * m2.3;
        }
        (m0, m1, m2, loc)
    } else {
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let r2 = if has2 {
            super::tc_ld_l1el_v4_f32(src.add(i2))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let mut loc = r0.0 * r0.0 + r0.1 * r0.1 + r0.2 * r0.2 + r0.3 * r0.3;
        loc += r1.0 * r1.0 + r1.1 * r1.1 + r1.2 * r1.2 + r1.3 * r1.3;
        if has2 {
            loc += r2.0 * r2.0 + r2.1 * r2.1 + r2.2 * r2.2 + r2.3 * r2.3;
        }
        (r0, r1, r2, loc)
    };

    let tot = reduce_sum_cta_1bar(cx, tid_u, local);
    let eps = f32::from_bits(arg_u64(args_u, A_EPS) as u32);
    let scale = hc_inv_rms_2560(tot, eps);

    // Batch all L1::evict_last + L2::evict_normal weight loads before issuing output stores.
    let l2_pol = l2_policy_evict_normal();
    let w0 = w_ldg_nc_l2norm_v4_f32(w.add(i0), l2_pol);
    let w1 = w_ldg_nc_l2norm_v4_f32(w.add(i1), l2_pol);
    let w2 = if has2 {
        w_ldg_nc_l2norm_v4_f32(w.add(i2), l2_pol)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };

    st_v4(
        dst.add(i0),
        c0.0 * scale * (w0.0 + 1.0),
        c0.1 * scale * (w0.1 + 1.0),
        c0.2 * scale * (w0.2 + 1.0),
        c0.3 * scale * (w0.3 + 1.0),
    );
    st_v4(
        dst.add(i1),
        c1.0 * scale * (w1.0 + 1.0),
        c1.1 * scale * (w1.1 + 1.0),
        c1.2 * scale * (w1.2 + 1.0),
        c1.3 * scale * (w1.3 + 1.0),
    );
    if has2 {
        st_v4(
            dst.add(i2),
            c2.0 * scale * (w2.0 + 1.0),
            c2.1 * scale * (w2.1 + 1.0),
            c2.2 * scale * (w2.2 + 1.0),
            c2.3 * scale * (w2.3 + 1.0),
        );
    }
}

/// Validates `S_HC_NORM` (+ `S_COMBINE_MEGA` when `fold_combine`) operands for the
/// Stage-3 fused 4-slab `hc_norm + hc_down` entrypoint (`dim == 2560`, 16B-aligned).
/// Traps on unfilled/null windows (`C4` contract) and returns `true` iff the 16B-aligned
/// `dim == 2560` fused fast path is legal.
#[inline(always)]
pub(crate) unsafe fn validate_fused_norm_slab(cx: &Ctx, tap: u32, fold_combine: bool) -> bool {
    let dim_u = cx.a64(A_DIM) as u32;
    let src_u = cx.a64(A_RES);
    let dst_u = cx.a64(A_XN);
    let norm_tbl_u = cx.a64(A_NORM);
    let w_u = if norm_tbl_u != 0 {
        norm_table_entry(norm_tbl_u as *const u64, tap)
    } else {
        0u64
    };
    let bo_u = if fold_combine {
        cx.a64(A_COMBINE_BLOCK_OUT)
    } else {
        0u64
    };
    let inj_u = if fold_combine {
        cx.a64(A_COMBINE_INJECT)
    } else {
        0u64
    };
    if src_u == 0
        || dst_u == 0
        || w_u == 0
        || dim_u == 0
        || (fold_combine && (bo_u == 0 || inj_u == 0))
    {
        refuse_unfilled_window();
    }
    dim_u == 2560 && ((src_u | dst_u | w_u | bo_u) & 15) == 0
}

/// Stage-3 F1 fused 4-slab `combine + RMSNorm` prologue (`94` CTAs/slab, `ks4 = bx / 94`):
/// - All `94` CTAs in slab `ks4` read stream `ks4`'s `d_res_hc` (+ `block_out`/`inject` when
///   `fold_combine`), compute `combine + RMSNorm` directly into XOR-swizzled `sh_x` (`[0, 2560)`,
///   `0`-way SMEM bank conflicts, exact `0`-ULP arithmetic vs `hc_norm_decode_fast`).
/// - Only `loc_bx == 0` writes global `d_xn[ks4]` (consumed by `hc_up` / `collapse` after the
///   closing grid barrier; never read inside `run_fused_norm_down`).
/// - Race-free in-place `d_res_hc` write-back: after Barrier 1 guarantees all 256 threads of a
///   CTA have finished reading `d_res_hc[ks4]`, `tid == 0` increments self-resetting `slab_ctr`
///   (`atom.acq_rel.gpu.global.add.u64`); ONLY the unique 94th CTA (`o == 93`) resets `slab_ctr`
///   to `0`, writes `c0..c2` back to `d_res_hc[ks4]` after Barrier 2, and handles `A_COMBINE_RESFP`
///   when non-null (zero WAR hazard against the other 93 CTAs of slab `ks4`).
/// - SMEM layout: `[0, 2560)` XOR-swizzled `sh_x`, `[2560, 2568)` reduction scratch (dead at
///   Barrier 2), `[2584]` `u32` last-slab-CTA flag (total `2,585` f32 = `10,340 B <= 24,576 B`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn stage_norm_slab_to_shx(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    tap_u: u32,
    ks4: u32,
    loc_bx: u32,
    sh_x_s: u32,
    slab_ctr: *mut u64,
    fold_combine: bool,
) {
    let off = (ks4 as usize) * 2560;
    let src = (arg_u64(args_u, A_RES) as *const f32).add(off);
    let dst = (arg_u64(args_u, A_XN) as *mut f32).add(off);
    let w = (norm_table_entry(arg_u64(args_u, A_NORM) as *const u64, tap_u) as *const f32).add(off);

    // Warm all 80 cache lines (10 KB) of stream `ks4`'s norm weights once per slab (`evict_normal`).
    if loc_bx == 0 && tid_u < 80 {
        prefetch_l2_evict_normal((w as *const u8).add((tid_u as usize) * 128));
    }

    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;

    let (c0, c1, c2, local) = if fold_combine {
        let bo_ptr = arg_u64(args_u, A_COMBINE_BLOCK_OUT) as *const f32;
        let inj = arg_u64(args_u, A_COMBINE_INJECT) as *const f32;
        let cw = hc_combine_weight(*inj.add(ks4 as usize));

        // Stage-7E: batch all 6 L1-pinned global loads before combine arithmetic (pins 10 KB in L1 across peer CTAs).
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let b0 = super::tc_ld_l1el_v4_f32(bo_ptr.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let b1 = super::tc_ld_l1el_v4_f32(bo_ptr.add(i1));
        let (r2, b2) = if has2 {
            (
                super::tc_ld_l1el_v4_f32(src.add(i2)),
                super::tc_ld_l1el_v4_f32(bo_ptr.add(i2)),
            )
        } else {
            (
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            )
        };

        let m0 = (
            r0.0 + b0.0 * cw,
            r0.1 + b0.1 * cw,
            r0.2 + b0.2 * cw,
            r0.3 + b0.3 * cw,
        );
        let m1 = (
            r1.0 + b1.0 * cw,
            r1.1 + b1.1 * cw,
            r1.2 + b1.2 * cw,
            r1.3 + b1.3 * cw,
        );
        let m2 = (
            r2.0 + b2.0 * cw,
            r2.1 + b2.1 * cw,
            r2.2 + b2.2 * cw,
            r2.3 + b2.3 * cw,
        );

        let mut loc = m0.0 * m0.0 + m0.1 * m0.1 + m0.2 * m0.2 + m0.3 * m0.3;
        loc += m1.0 * m1.0 + m1.1 * m1.1 + m1.2 * m1.2 + m1.3 * m1.3;
        if has2 {
            loc += m2.0 * m2.0 + m2.1 * m2.1 + m2.2 * m2.2 + m2.3 * m2.3;
        }
        (m0, m1, m2, loc)
    } else {
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let r2 = if has2 {
            super::tc_ld_l1el_v4_f32(src.add(i2))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let mut loc = r0.0 * r0.0 + r0.1 * r0.1 + r0.2 * r0.2 + r0.3 * r0.3;
        loc += r1.0 * r1.0 + r1.1 * r1.1 + r1.2 * r1.2 + r1.3 * r1.3;
        if has2 {
            loc += r2.0 * r2.0 + r2.1 * r2.1 + r2.2 * r2.2 + r2.3 * r2.3;
        }
        (r0, r1, r2, loc)
    };

    // Barrier 1: 1-barrier CTA sum reduction; also guarantees all 256 threads have retired
    // `ld_v4(d_res_hc)` before `tid == 0` signals `slab_ctr` via `atom.acq_rel.gpu`.
    let sh_red = cx.sh_f32(2560);
    let warp = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let wsum = warp::reduce_sum_f32(local);
    if lane == 0 {
        *sh_red.add(warp) = wsum;
    }
    thread::sync_threads();

    // Batch norm weight loads up front with L1::evict_last + L2::evict_normal so all 94 CTAs/slab
    // hit L1/L2 under Mode-1 `missProp=STREAMING`; hide `slab_ctr` atomic and `tot`/`rsqrt` underneath.
    let l2_pol = l2_policy_evict_normal();
    let w0 = w_ldg_nc_l2norm_v4_f32(w.add(i0), l2_pol);
    let w1 = w_ldg_nc_l2norm_v4_f32(w.add(i1), l2_pol);
    let w2 = if has2 {
        w_ldg_nc_l2norm_v4_f32(w.add(i2), l2_pol)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };

    if fold_combine && tid_u == 0 {
        let sh_flag = cx.sh_f32(2584) as *mut u32;
        // `#1526` Rank #5: GPU-scope release-only atomic prevents `CCTL.IVALL` from wiping
        // `hc_norm.weight` (`L1::evict_last`) on 93/94 CTAs; only the unique 94th CTA issues
        // `fence.acquire.gpu` (establishing WAR synchronizes-with before Barrier 2 + `d_res_hc` writeback).
        let o = atom_add_release_u64(slab_ctr, 1);
        if o == 93 {
            cuda_device::ptx_asm!(
                "fence.acquire.gpu;\n\tst.global.u64 [%0], %1;",
                in("l") slab_ctr,
                in("l") 0u64,
                clobber("memory"),
            );
            *sh_flag = 1;
        } else {
            *sh_flag = 0;
        }
    }

    let mut tot = if lane < (BLOCK / 32) {
        *sh_red.add(lane)
    } else {
        0.0f32
    };
    tot += warp::shuffle_down_f32(tot, 4);
    tot += warp::shuffle_down_f32(tot, 2);
    tot += warp::shuffle_down_f32(tot, 1);
    let tot_all = shfl_idx0_f32(tot);
    let eps = f32::from_bits(arg_u64(args_u, A_EPS) as u32);
    let scale = hc_inv_rms_2560(tot_all, eps);

    let y0 = (
        c0.0 * scale * (w0.0 + 1.0),
        c0.1 * scale * (w0.1 + 1.0),
        c0.2 * scale * (w0.2 + 1.0),
        c0.3 * scale * (w0.3 + 1.0),
    );
    let y1 = (
        c1.0 * scale * (w1.0 + 1.0),
        c1.1 * scale * (w1.1 + 1.0),
        c1.2 * scale * (w1.2 + 1.0),
        c1.3 * scale * (w1.3 + 1.0),
    );
    // `(tid + 256) >> 3` and `(tid + 512) >> 3` preserve `& 7`, so `swz1 = swz0 + 256`
    // and `swz2 = swz0 + 512` (exact XOR-swizzle bijection, 0-way SMEM bank conflicts).
    let swz0 = tid_u ^ ((tid_u >> 3) & 7);
    let s_base = sh_x_s + (swz0 << 4);
    super::sts_v4_f32_s(s_base, y0.0, y0.1, y0.2, y0.3);
    super::sts_v4_f32_s(s_base + 4096, y1.0, y1.1, y1.2, y1.3);
    if loc_bx == 0 {
        st_v4(dst.add(i0), y0.0, y0.1, y0.2, y0.3);
        st_v4(dst.add(i1), y1.0, y1.1, y1.2, y1.3);
    }
    if has2 {
        let y2 = (
            c2.0 * scale * (w2.0 + 1.0),
            c2.1 * scale * (w2.1 + 1.0),
            c2.2 * scale * (w2.2 + 1.0),
            c2.3 * scale * (w2.3 + 1.0),
        );
        super::sts_v4_f32_s(s_base + 8192, y2.0, y2.1, y2.2, y2.3);
        if loc_bx == 0 {
            st_v4(dst.add(i2), y2.0, y2.1, y2.2, y2.3);
        }
    }

    // Barrier 2: publishes XOR-swizzled `sh_x` and `sh_flag` to all 256 threads.
    thread::sync_threads();

    // Unique 94th CTA of slab `ks4` writes combined `d_res_hc` and optional `A_COMBINE_RESFP`
    // strictly after all 94 CTAs retired their `d_res_hc` reads; all 256 threads execute
    // `fence.acquire.gpu;` after Barrier 2 (`#1709` WAR hygiene, `1/94` CTAs only).
    if fold_combine && *(cx.sh_f32(2584) as *const u32) != 0 {
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let src_mut = src as *mut f32;
        st_v4(src_mut.add(i0), c0.0, c0.1, c0.2, c0.3);
        st_v4(src_mut.add(i1), c1.0, c1.1, c1.2, c1.3);
        if has2 {
            st_v4(src_mut.add(i2), c2.0, c2.1, c2.2, c2.3);
        }
        let fp = combine_fp_ptr(args_u, tap_u, true);
        if !fp.is_null() {
            let mut s = (c0.0 as f64)
                + (c0.1 as f64)
                + (c0.2 as f64)
                + (c0.3 as f64)
                + (c1.0 as f64)
                + (c1.1 as f64)
                + (c1.2 as f64)
                + (c1.3 as f64);
            let mut q = (c0.0 as f64) * (c0.0 as f64)
                + (c0.1 as f64) * (c0.1 as f64)
                + (c0.2 as f64) * (c0.2 as f64)
                + (c0.3 as f64) * (c0.3 as f64)
                + (c1.0 as f64) * (c1.0 as f64)
                + (c1.1 as f64) * (c1.1 as f64)
                + (c1.2 as f64) * (c1.2 as f64)
                + (c1.3 as f64) * (c1.3 as f64);
            let mut n = 8.0f64;
            if has2 {
                s += (c2.0 as f64) + (c2.1 as f64) + (c2.2 as f64) + (c2.3 as f64);
                q += (c2.0 as f64) * (c2.0 as f64)
                    + (c2.1 as f64) * (c2.1 as f64)
                    + (c2.2 as f64) * (c2.2 as f64)
                    + (c2.3 as f64) * (c2.3 as f64);
                n = 12.0f64;
            }
            red_add_f64(fp, s);
            red_add_f64(fp.add(1), q);
            red_add_f64(fp.add(2), n);
        }
    }
}

/// Embed vocabulary extent (`VOCAB = 248_320`) and H3 refusal-stamp offsets (numeric window
/// ids only — avoids naming other stage `S_*` tokens so `exec_census` leaf attribution stays
/// bound to `hc_norm`).
const EMBED_VOCAB: i64 = 248_320;
const EMBED_ROUTER_A_DONE: usize = 16 * super::fused::ARG_STRIDE;
const EMBED_PART_OFF_REFUSE: usize = 2 * 16 + 1056 + (super::fused::D_MAX as usize / 16 * 16);
const _: () = assert!(EMBED_ROUTER_A_DONE == 1024 && EMBED_PART_OFF_REFUSE == 1184);

#[inline(always)]
unsafe fn embed_refuse_stamp_and_poison(cx: &Ctx, args_u: u64, cur_u: u64) {
    let done = arg_u64(args_u, EMBED_ROUTER_A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
    } else if cx.bx == 0 && cx.tid == 0 {
        *done.add(EMBED_PART_OFF_REFUSE) = 1;
    }
    if cur_u != 0 && cx.bx == 0 && cx.tid == 0 {
        *(cur_u as *mut f32) = f32::NAN;
    }
}

/// Stage-7 F1 fused `embed + Layer-0 Attn hc_norm` 4-slab prologue (`-1` grid barrier):
/// - Preserves grid-uniform `embed` refusal semantics (null descriptor/pointers, unaligned table,
///   or out-of-range `tok` stamps `done[PART_OFF_REFUSE + 0] = 1`, poisons `d_cur[0] = NaN`, and
///   returns `false` uniformly across all 376 CTAs).
/// - All `4` slabs (`94` CTAs/slab) load `embed_tokens[tok]` (`5,120 B = 40` L2-hot cache lines)
///   directly via `embed_ldg_v4_bf16_to_f32` (`0`-ULP identical to `fused_st_embed`) while
///   pre-issued `L0 hc_down` `LDG.256` weight loads hide DRAM latency.
/// - Zero-atomic side-effect writeback: `loc_bx == 0` (`bx in {0, 94, 188, 282}`) writes
///   `d_res_hc[ks4]` and `d_xn[ks4]`; `bx == 0` (`ks4 == 0 && loc_bx == 0`) also writes `d_cur`.
/// - Exact `0`-ULP RMSNorm reduction into XOR-swizzled `sh_x[0..2560)` (`sh_red[2560..2568)`,
///   peak `2,568` f32 = `10,272 B`, strictly disjoint from `sh_f32(2600..2602)`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn stage_embed_norm_slab_to_shx(
    cx: &Ctx,
    args_u: u64,
    dt_u: u64,
    tid_u: u32,
    ks4: u32,
    loc_bx: u32,
    sh_x_s: u32,
) -> bool {
    if dt_u == 0 {
        embed_refuse_stamp_and_poison(cx, args_u, 0);
        return false;
    }
    let dt = dt_u as *const u64;
    let table_u = *dt.add(super::MG_D_EMBED);
    let tokpos_u = *dt.add(super::MG_D_TOKPOS);
    let cur_u = *dt.add(super::MG_D_CUR);
    let res_u = *dt.add(super::MG_D_RES);
    if table_u == 0
        || tokpos_u == 0
        || cur_u == 0
        || res_u == 0
        || (table_u & 7) != 0
        || ((cur_u | res_u) & 15) != 0
    {
        embed_refuse_stamp_and_poison(cx, args_u, cur_u);
        return false;
    }
    let tok = *(tokpos_u as *const i32) as i64;
    if tok < 0 || tok >= EMBED_VOCAB {
        embed_refuse_stamp_and_poison(cx, args_u, cur_u);
        return false;
    }

    let off = (ks4 as usize) * 2560;
    let dst = (arg_u64(args_u, A_XN) as *mut f32).add(off);
    let w = (norm_table_entry(arg_u64(args_u, A_NORM) as *const u64, 0) as *const f32).add(off);
    let embed_row = (table_u as *const u8).add((tok as usize) * 5120);

    if loc_bx == 0 && tid_u < 80 {
        prefetch_l2_evict_normal((w as *const u8).add((tid_u as usize) * 128));
    }

    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;

    let l2_pol_e = l2_policy_evict_normal();
    let r0 = embed_ldg_v4_bf16_to_f32(embed_row, i0, l2_pol_e);
    let r1 = embed_ldg_v4_bf16_to_f32(embed_row, i1, l2_pol_e);
    let r2 = if has2 {
        embed_ldg_v4_bf16_to_f32(embed_row, i2, l2_pol_e)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };

    if loc_bx == 0 {
        let res_dst = (res_u as *mut f32).add(off);
        st_v4(res_dst.add(i0), r0.0, r0.1, r0.2, r0.3);
        st_v4(res_dst.add(i1), r1.0, r1.1, r1.2, r1.3);
        if has2 {
            st_v4(res_dst.add(i2), r2.0, r2.1, r2.2, r2.3);
        }
        if ks4 == 0 {
            let cur_dst = cur_u as *mut f32;
            st_v4(cur_dst.add(i0), r0.0, r0.1, r0.2, r0.3);
            st_v4(cur_dst.add(i1), r1.0, r1.1, r1.2, r1.3);
            if has2 {
                st_v4(cur_dst.add(i2), r2.0, r2.1, r2.2, r2.3);
            }
        }
    }

    let mut local = r0.0 * r0.0 + r0.1 * r0.1 + r0.2 * r0.2 + r0.3 * r0.3;
    local += r1.0 * r1.0 + r1.1 * r1.1 + r1.2 * r1.2 + r1.3 * r1.3;
    if has2 {
        local += r2.0 * r2.0 + r2.1 * r2.1 + r2.2 * r2.2 + r2.3 * r2.3;
    }

    let sh_red = cx.sh_f32(2560);
    let warp = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let wsum = warp::reduce_sum_f32(local);
    if lane == 0 {
        *sh_red.add(warp) = wsum;
    }
    thread::sync_threads();

    let l2_pol = l2_policy_evict_normal();
    let w0 = w_ldg_nc_l2norm_v4_f32(w.add(i0), l2_pol);
    let w1 = w_ldg_nc_l2norm_v4_f32(w.add(i1), l2_pol);
    let w2 = if has2 {
        w_ldg_nc_l2norm_v4_f32(w.add(i2), l2_pol)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };

    let mut tot = if lane < (BLOCK / 32) {
        *sh_red.add(lane)
    } else {
        0.0f32
    };
    tot += warp::shuffle_down_f32(tot, 4);
    tot += warp::shuffle_down_f32(tot, 2);
    tot += warp::shuffle_down_f32(tot, 1);
    let tot_all = shfl_idx0_f32(tot);
    let eps = f32::from_bits(arg_u64(args_u, A_EPS) as u32);
    let scale = hc_inv_rms_2560(tot_all, eps);

    let y0 = (
        r0.0 * scale * (w0.0 + 1.0),
        r0.1 * scale * (w0.1 + 1.0),
        r0.2 * scale * (w0.2 + 1.0),
        r0.3 * scale * (w0.3 + 1.0),
    );
    let y1 = (
        r1.0 * scale * (w1.0 + 1.0),
        r1.1 * scale * (w1.1 + 1.0),
        r1.2 * scale * (w1.2 + 1.0),
        r1.3 * scale * (w1.3 + 1.0),
    );
    let swz0 = tid_u ^ ((tid_u >> 3) & 7);
    let s_base = sh_x_s + (swz0 << 4);
    super::sts_v4_f32_s(s_base, y0.0, y0.1, y0.2, y0.3);
    super::sts_v4_f32_s(s_base + 4096, y1.0, y1.1, y1.2, y1.3);
    if loc_bx == 0 {
        st_v4(dst.add(i0), y0.0, y0.1, y0.2, y0.3);
        st_v4(dst.add(i1), y1.0, y1.1, y1.2, y1.3);
    }
    if has2 {
        let y2 = (
            r2.0 * scale * (w2.0 + 1.0),
            r2.1 * scale * (w2.1 + 1.0),
            r2.2 * scale * (w2.2 + 1.0),
            r2.3 * scale * (w2.3 + 1.0),
        );
        super::sts_v4_f32_s(s_base + 8192, y2.0, y2.1, y2.2, y2.3);
        if loc_bx == 0 {
            st_v4(dst.add(i2), y2.0, y2.1, y2.2, y2.3);
        }
    }

    // Barrier 2: publishes XOR-swizzled `sh_x` and `d_res_hc`/`d_cur`/`d_xn` stores to the CTA.
    thread::sync_threads();
    true
}

#[inline(always)]
unsafe fn run_impl(cx: &Ctx, l: u32, allow_combine: bool) {
    if cx.is_barrier_walk() {
        return;
    }
    if l > HEAD_TAP {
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

    // Layer-0 Attn (`tap == 0`) has no prior combine; Layer-1 Attn (`tap == 1`)
    // follows Layer-0 post-MoE `combine_mega(HC_FFN_TAP)` executed before Layer-1 PLE.
    let fold_combine = allow_combine && super::fused::MERGE_M6_LANDED && tap_u != 0 && tap_u != 1;

    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    if vb < nv {
        let dim_u = arg_u64(args_u, A_DIM) as u32;
        if FUSED_CTAS >= 4 && dim_u == 2560 {
            let resfp_u = arg_u64(args_u, A_COMBINE_RESFP);
            if resfp_u == 0 {
                let src_u = arg_u64(args_u, A_RES);
                let dst_u = arg_u64(args_u, A_XN);
                let norm_tbl_u = arg_u64(args_u, A_NORM);
                let w_u = if norm_tbl_u != 0 {
                    norm_table_entry(norm_tbl_u as *const u64, tap_u)
                } else {
                    0u64
                };
                let bo_u = if fold_combine {
                    arg_u64(args_u, A_COMBINE_BLOCK_OUT)
                } else {
                    0u64
                };
                if src_u != 0
                    && dst_u != 0
                    && w_u != 0
                    && (!fold_combine || bo_u != 0)
                    && ((src_u | dst_u | w_u | bo_u) & 15) == 0
                {
                    hc_norm_decode_fast(
                        cx,
                        args_u,
                        tid_u,
                        vb,
                        src_u as *const f32,
                        dst_u as *mut f32,
                        w_u as *const f32,
                        bo_u as *const f32,
                        fold_combine,
                    );
                    return;
                }
            }
        }
        let mut iter = 0u32;
        while vb < nv {
            let ox = vb % GRID.0;
            hc_norm_stream::<0>(
                cx,
                args_u,
                tid_u,
                tap_u,
                ox,
                0,
                dim_u,
                fold_combine,
                true,
                ((iter & 1) * 8) as usize,
            );
            iter += 1;
            vb += FUSED_CTAS as u32;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    run_impl(cx, l, true);
}

/// Seed-tail variant (`M6-A`): `prefill_round` chunk already ran `P_COMBINE(95)`,
/// so `seed_tail` MUST NOT double-combine `HEAD_TAP` against stale `S_COMBINE_MEGA`.
#[inline(always)]
pub(crate) unsafe fn run_no_combine(cx: &Ctx, l: u32) {
    run_impl(cx, l, false);
}

#[inline(always)]
unsafe fn refuse_unfilled_window() {
    cuda_device::ptx_asm!("trap;");
}

/// 16x-parallel prefill/verify trunk norm (`nv = width * 4` CTAs, `1` barrier/CTA).
#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let norm_ptrs = cx.ap::<u64>(base + 2) as *const u64;
    let dim_w = cx.a64(base + 3);
    // Layer-0 Attn (`l == 0`) has no prior combine; Layer-1 Attn (`l == 1`)
    // follows Layer-0 post-MoE `combine_mega(HC_FFN_TAP)` executed before Layer-1 PLE.
    let fold_combine = super::fused::MERGE_M6_LANDED && l != 0 && l != 1;
    let nreal = if fold_combine {
        cx.a64(PRE_COMBINE_NREAL) as usize
    } else {
        width as usize
    };
    let block_out_base = if fold_combine {
        cx.ap::<f32>(PRE_COMBINE_ATTN) as *const f32
    } else {
        core::ptr::null()
    };
    let inject_base = if fold_combine {
        cx.ap::<f32>(PRE_COMBINE_INJECT) as *const f32
    } else {
        core::ptr::null()
    };
    let inj_row = if fold_combine {
        cx.a64(PRE_COMBINE_INJ_ROW) as usize
    } else {
        4
    };

    let n_rows_blob = cx.a64(base + 5) as u32;
    if width == 0
        || width > PRE_W_MAX
        || l >= HEAD_TAP
        || norm_ptrs.is_null()
        || *norm_ptrs.add(l as usize) == 0
        || cx.a64(base) == 0
        || cx.a64(base + 1) == 0
        || n_rows_blob == 0
        || n_rows_blob > width
        || dim_w == 0
        || dim_w >= (1u64 << 31)
        || cx.a64(base + 6) < GRID.0 as u64 * dim_w
        || cx.a64(base + 7) < GRID.0 as u64 * dim_w
        || (fold_combine
            && (block_out_base.is_null()
                || inject_base.is_null()
                || inj_row != 4
                || nreal == 0
                || nreal > width as usize))
    {
        refuse_unfilled_window();
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = l;
    // Skip dead `prow >= n_rows_blob` rows early (cuts inactive CTAs on verify `live_rows <= 4`
    // and prefill tail chunks while keeping `n_rows_blob == width` on barrier walks).
    let mut walk_rows = n_rows_blob;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") walk_rows,
        clobber("memory"),
    );

    let nv = walk_rows * GRID.0;
    let mut vb = bx_u;
    if vb < nv {
        let dim_u = arg_u64(args_u, base + 3) as u32;
        let nreal_u = if fold_combine {
            arg_u64(args_u, PRE_COMBINE_NREAL) as u32
        } else {
            walk_rows
        };
        let mut iter = 0u32;
        while vb < nv {
            let c = vb % GRID.0;
            let prow = vb / GRID.0;
            let write_res = fold_combine && prow < nreal_u;
            hc_norm_stream::<1>(
                cx,
                args_u,
                tid_u,
                tap_u,
                c,
                prow,
                dim_u,
                fold_combine,
                write_res,
                ((iter & 1) * 8) as usize,
            );
            iter += 1;
            vb += FUSED_CTAS as u32;
        }
    }
}

/// Wide-`W` (`1..=2048`) and legacy `16`-row prefill trunk norm.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    let w = if cx.is_barrier_walk() {
        PRE_W as u32
    } else {
        let nr = cx.a64(P_BASE + 5) as u32;
        if nr > PRE_W as u32 { nr } else { PRE_W as u32 }
    };
    run_pre_w(cx, l, w);
}

/// Multi-row speculative verify head norm (`HEAD_TAP = 96`, Phase 2 `[32..48)` slots).
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, l: u32, live_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let norm_ptrs = cx.ap::<u64>(A_NORM) as *const u64;
    let dim_w = cx.a64(A_DIM);
    let fold_combine = super::fused::MERGE_M6_LANDED;
    let block_out_base = if fold_combine {
        cx.ap::<f32>(PRE_COMBINE_ATTN) as *const f32
    } else {
        core::ptr::null()
    };
    let inject_base = if fold_combine {
        cx.ap::<f32>(PRE_COMBINE_INJECT) as *const f32
    } else {
        core::ptr::null()
    };

    if l != HEAD_TAP
        || live_rows == 0
        || live_rows > VERIFY_W
        || norm_ptrs.is_null()
        || *norm_ptrs.add(l as usize) == 0
        || cx.a64(V_RES) == 0
        || cx.a64(V_XN) == 0
        || dim_w == 0
        || dim_w >= (1u64 << 31)
        || (fold_combine && (block_out_base.is_null() || inject_base.is_null()))
    {
        refuse_unfilled_window();
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = l;
    let mut live_u = live_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") live_u,
        clobber("memory"),
    );

    let nv = live_u * GRID.0;
    let mut vb = bx_u;
    if vb < nv {
        let dim_u = arg_u64(args_u, A_DIM) as u32;
        let mut iter = 0u32;
        while vb < nv {
            let c = vb % GRID.0;
            let prow = vb / GRID.0;
            hc_norm_stream::<2>(
                cx,
                args_u,
                tid_u,
                tap_u,
                c,
                prow,
                dim_u,
                fold_combine,
                true,
                ((iter & 1) * 8) as usize,
            );
            iter += 1;
            vb += FUSED_CTAS as u32;
        }
    }
}

/// Stage-7C fused Verify HC operand validator (`!HEAD`: `P_HC_NORM`, `HEAD`: `S_HC_NORM` `V_*`).
/// Returns `true` iff the standard `dim == 2560`, `live_rows in 1..=16`, non-null operands hold;
/// returns `false` on non-standard shapes so `run_s7c_verify_norm_down_up` delegates cleanly to
/// `run_pre_w` / `run_verify` / `run_batched`.
#[inline(always)]
pub(crate) unsafe fn validate_s7c_verify_norm<const HEAD: bool>(
    cx: &Ctx,
    tap: u32,
    live_rows: u32,
    fold_combine: bool,
) -> bool {
    if live_rows == 0 || live_rows > BATCH_MAX_ROWS {
        return false;
    }
    if HEAD {
        if tap != HEAD_TAP {
            return false;
        }
        let norm_ptrs = cx.ap::<u64>(A_NORM) as *const u64;
        let dim_w = cx.a64(A_DIM);
        if norm_ptrs.is_null()
            || *norm_ptrs.add(tap as usize) == 0
            || cx.a64(V_RES) == 0
            || cx.a64(V_XN) == 0
            || dim_w != 2560
        {
            return false;
        }
        if fold_combine
            && (cx.a64(PRE_COMBINE_ATTN) == 0 || cx.a64(PRE_COMBINE_INJECT) == 0)
        {
            return false;
        }
        true
    } else {
        if tap >= HEAD_TAP {
            return false;
        }
        let base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
        let norm_ptrs = cx.ap::<u64>(base + 2) as *const u64;
        let dim_w = cx.a64(base + 3);
        let n_rows_blob = cx.a64(base + 5) as u32;
        if norm_ptrs.is_null()
            || *norm_ptrs.add(tap as usize) == 0
            || cx.a64(base) == 0
            || cx.a64(base + 1) == 0
            || n_rows_blob == 0
            || n_rows_blob > BATCH_MAX_ROWS
            || dim_w != 2560
            || cx.a64(base + 6) < GRID.0 as u64 * dim_w
            || cx.a64(base + 7) < GRID.0 as u64 * dim_w
        {
            return false;
        }
        if fold_combine {
            let nreal = cx.a64(PRE_COMBINE_NREAL) as usize;
            let inj_row = cx.a64(PRE_COMBINE_INJ_ROW) as usize;
            if cx.a64(PRE_COMBINE_ATTN) == 0
                || cx.a64(PRE_COMBINE_INJECT) == 0
                || inj_row != 4
                || nreal == 0
                || nreal > BATCH_MAX_ROWS as usize
            {
                return false;
            }
        }
        true
    }
}

/// Stage-7E batched Verify Phase-1 `hc_norm` fast body (`dim == 2560`, 16B-aligned, FP32 `b.xn`):
/// - Upfront L2 `evict_normal` prefetch of the `10 KB` stream norm weights (`tid < 80`).
/// - Batches all 6 `ld_v4` (`r0, b0, r1, b1, r2, b2`) BEFORE any `st_v4(res)` (1 RTT vs 3 serial).
/// - Single `bar.sync 0` reduction (`SH[1024..1032)`, disjoint from `SH[6140..6144)`).
/// - Single `l2_policy_evict_normal()` + batched `w0, w1, w2` loads BEFORE `st_v4(xn)`.
/// - Exact `0`-ULP arithmetic order vs `hc_norm_cached` and `hc_norm_decode_fast`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn hc_norm_verify_fast_body(
    cx: &Ctx,
    tid_u: u32,
    src: *const f32,
    dst: *mut f32,
    w: *const f32,
    bo_ptr: *const f32,
    cw: f32,
    eps: f32,
    fold_combine: bool,
    write_res: bool,
) {
    if tid_u < 80 {
        prefetch_l2_evict_normal((w as *const u8).add((tid_u as usize) * 128));
    }
    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;

    let (c0, c1, c2, local) = if fold_combine {
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let b0 = super::tc_ld_l1el_v4_f32(bo_ptr.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let b1 = super::tc_ld_l1el_v4_f32(bo_ptr.add(i1));
        let (r2, b2) = if has2 {
            (
                super::tc_ld_l1el_v4_f32(src.add(i2)),
                super::tc_ld_l1el_v4_f32(bo_ptr.add(i2)),
            )
        } else {
            (
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
                (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            )
        };
        let m0 = (
            r0.0 + b0.0 * cw,
            r0.1 + b0.1 * cw,
            r0.2 + b0.2 * cw,
            r0.3 + b0.3 * cw,
        );
        let m1 = (
            r1.0 + b1.0 * cw,
            r1.1 + b1.1 * cw,
            r1.2 + b1.2 * cw,
            r1.3 + b1.3 * cw,
        );
        let m2 = (
            r2.0 + b2.0 * cw,
            r2.1 + b2.1 * cw,
            r2.2 + b2.2 * cw,
            r2.3 + b2.3 * cw,
        );
        if write_res {
            let src_mut = src as *mut f32;
            st_v4(src_mut.add(i0), m0.0, m0.1, m0.2, m0.3);
            st_v4(src_mut.add(i1), m1.0, m1.1, m1.2, m1.3);
            if has2 {
                st_v4(src_mut.add(i2), m2.0, m2.1, m2.2, m2.3);
            }
        }
        let mut loc = m0.0 * m0.0 + m0.1 * m0.1 + m0.2 * m0.2 + m0.3 * m0.3;
        loc += m1.0 * m1.0 + m1.1 * m1.1 + m1.2 * m1.2 + m1.3 * m1.3;
        if has2 {
            loc += m2.0 * m2.0 + m2.1 * m2.1 + m2.2 * m2.2 + m2.3 * m2.3;
        }
        (m0, m1, m2, loc)
    } else {
        let r0 = super::tc_ld_l1el_v4_f32(src.add(i0));
        let r1 = super::tc_ld_l1el_v4_f32(src.add(i1));
        let r2 = if has2 {
            super::tc_ld_l1el_v4_f32(src.add(i2))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let mut loc = r0.0 * r0.0 + r0.1 * r0.1 + r0.2 * r0.2 + r0.3 * r0.3;
        loc += r1.0 * r1.0 + r1.1 * r1.1 + r1.2 * r1.2 + r1.3 * r1.3;
        if has2 {
            loc += r2.0 * r2.0 + r2.1 * r2.1 + r2.2 * r2.2 + r2.3 * r2.3;
        }
        (r0, r1, r2, loc)
    };

    let tot = reduce_sum_cta_1bar_at(cx, tid_u, local, 0);
    let scale = hc_inv_rms_2560(tot, eps);

    let l2_pol = l2_policy_evict_normal();
    let w0 = w_ldg_nc_l2norm_v4_f32(w.add(i0), l2_pol);
    let w1 = w_ldg_nc_l2norm_v4_f32(w.add(i1), l2_pol);
    let w2 = if has2 {
        w_ldg_nc_l2norm_v4_f32(w.add(i2), l2_pol)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };

    st_v4(
        dst.add(i0),
        c0.0 * scale * (w0.0 + 1.0),
        c0.1 * scale * (w0.1 + 1.0),
        c0.2 * scale * (w0.2 + 1.0),
        c0.3 * scale * (w0.3 + 1.0),
    );
    st_v4(
        dst.add(i1),
        c1.0 * scale * (w1.0 + 1.0),
        c1.1 * scale * (w1.1 + 1.0),
        c1.2 * scale * (w1.2 + 1.0),
        c1.3 * scale * (w1.3 + 1.0),
    );
    if has2 {
        st_v4(
            dst.add(i2),
            c2.0 * scale * (w2.0 + 1.0),
            c2.1 * scale * (w2.1 + 1.0),
            c2.2 * scale * (w2.2 + 1.0),
            c2.3 * scale * (w2.3 + 1.0),
        );
    }
}

/// Stage-7C/7E fused Verify HC Phase-1 CTA body (`bx_u < live_rows * 4 <= 32`, called with
/// 32-SM-spread logical `norm_idx` in `0..32`): executes single-path 16B-aligned batched
/// `hc_norm_verify_fast_body` on `SH[1024..1032)`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_norm_cta<const HEAD: bool>(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    tap_u: u32,
    live_rows: u32,
    fold_combine: bool,
) {
    let nv = live_rows * GRID.0;
    if bx_u < nv {
        let c = bx_u % GRID.0;
        let prow = bx_u / GRID.0;
        if HEAD {
            let row_off = prow as usize * 10240 + c as usize * 2560;
            let src = (arg_u64(args_u, V_RES) as *const f32).add(row_off);
            let dst = (arg_u64(args_u, V_XN) as *mut f32).add(row_off);
            let w = (norm_table_entry(arg_u64(args_u, A_NORM) as *const u64, tap_u) as *const f32)
                .add(c as usize * 2560);
            let bo = if fold_combine {
                (arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32).add(prow as usize * 2560)
            } else {
                core::ptr::null()
            };
            if (((src as usize) | (dst as usize) | (w as usize) | (bo as usize)) & 15) != 0 {
                refuse_unfilled_window();
            }
            let cw = if fold_combine {
                let inj =
                    (arg_u64(args_u, PRE_COMBINE_INJECT) as *const f32).add(prow as usize * 4);
                hc_combine_weight(*inj.add(c as usize))
            } else {
                0.0f32
            };
            let eps = f32::from_bits(arg_u64(args_u, A_EPS) as u32);
            hc_norm_verify_fast_body(cx, tid_u, src, dst, w, bo, cw, eps, fold_combine, true);
        } else {
            let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
            let nreal_u = if fold_combine {
                arg_u64(args_u, PRE_COMBINE_NREAL) as u32
            } else {
                live_rows
            };
            let write_res = fold_combine && prow < nreal_u;
            let res_stride = arg_u64(args_u, p_base + 6) as usize;
            let xn_stride = arg_u64(args_u, p_base + 7) as usize;
            let src = (arg_u64(args_u, p_base) as *const f32)
                .add(prow as usize * res_stride + c as usize * 2560);
            let dst = (arg_u64(args_u, p_base + 1) as *mut f32)
                .add(prow as usize * xn_stride + c as usize * 2560);
            let w = (norm_table_entry(arg_u64(args_u, p_base + 2) as *const u64, tap_u)
                as *const f32)
                .add(c as usize * 2560);
            let bo = if fold_combine {
                (arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32).add(prow as usize * 2560)
            } else {
                core::ptr::null()
            };
            if (((src as usize) | (dst as usize) | (w as usize) | (bo as usize)) & 15) != 0 {
                refuse_unfilled_window();
            }
            let cw = if fold_combine {
                let inj_row = arg_u64(args_u, PRE_COMBINE_INJ_ROW) as usize;
                let inj = (arg_u64(args_u, PRE_COMBINE_INJECT) as *const f32)
                    .add(prow as usize * inj_row);
                hc_combine_weight(*inj.add(c as usize))
            } else {
                0.0f32
            };
            let eps = f32::from_bits(arg_u64(args_u, p_base + 4) as u32);
            hc_norm_verify_fast_body(
                cx,
                tid_u,
                src,
                dst,
                w,
                bo,
                cw,
                eps,
                fold_combine,
                write_res,
            );
        }
    }
}

/// Numeric window 37 (`2368`: `+0 table`, `+1 toks`, `+2 res`, `+3 w`) for Stage-7D fused
/// Verify `from_embed` (`tap == 0`), named numerically so `exec_census` port_map stays bound
/// strictly to `hc_norm`.
const S7D_PE_WIN_BASE: usize = 37 * super::fused::ARG_STRIDE;
const _: () = assert!(S7D_PE_WIN_BASE == 2368);

/// Stage-7D `from_embed == true` (`tap == 0`) Verify operand validator: returns `true` iff
/// all embed (`table`, `toks`, `res`, `w`) and `P_HC_NORM` operands are aligned, in-bounds,
/// and all `0..live_rows` token IDs lie in `0..EMBED_VOCAB`, so `run_s7c_verify_embed_norm_cta`
/// produces bit-exact (`0`-ULP) `b.res` + `b.xn` without a separate embed grid barrier;
/// returns `false` on any edge case so the caller falls back cleanly to `fused_st_embed::run_pre`.
#[inline(always)]
pub(crate) unsafe fn validate_s7c_verify_embed_norm(cx: &Ctx, live_rows: u32) -> bool {
    if live_rows == 0 || live_rows > BATCH_MAX_ROWS {
        return false;
    }
    let table_u = cx.a64(S7D_PE_WIN_BASE + 0);
    let toks_u = cx.a64(S7D_PE_WIN_BASE + 1);
    let pe_res_u = cx.a64(S7D_PE_WIN_BASE + 2);
    let pe_w = cx.a64(S7D_PE_WIN_BASE + 3) as u32;
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let res_u = cx.a64(p_base);
    let xn_u = cx.a64(p_base + 1);
    let norm_ptrs = cx.ap::<u64>(p_base + 2) as *const u64;
    let dim_w = cx.a64(p_base + 3);
    let n_rows_blob = cx.a64(p_base + 5) as u32;
    let res_stride = cx.a64(p_base + 6);
    let xn_stride = cx.a64(p_base + 7);
    if table_u == 0
        || (table_u & 7) != 0
        || toks_u == 0
        || pe_res_u == 0
        || pe_res_u != res_u
        || pe_w != live_rows
        || (res_u & 15) != 0
        || xn_u == 0
        || (xn_u & 15) != 0
        || norm_ptrs.is_null()
        || dim_w != 2560
        || n_rows_blob == 0
        || n_rows_blob > BATCH_MAX_ROWS
        || res_stride != 4 * 2560
        || xn_stride < 4 * 2560
        || (xn_stride & 3) != 0
    {
        return false;
    }
    let w0 = *norm_ptrs;
    if w0 == 0 || (w0 & 15) != 0 {
        return false;
    }
    let toks = toks_u as *const i32;
    let mut r = 0u32;
    while r < live_rows {
        let id = *toks.add(r as usize) as i64;
        if id < 0 || id >= EMBED_VOCAB {
            return false;
        }
        r += 1;
    }
    true
}

/// Stage-7D fused Verify `embed + Layer-0 Attn hc_norm` Phase-1 CTA body (`bx_u < 32`):
/// - CTAs `0..4*live_rows`: gather `embed_tokens[d_tok_bank[prow]]` (`5,120 B`), write
///   `b.res[prow][c]` (`0`-ULP identical to `fused_st_embed::run_pre`), compute exact `hc_norm_cached`
///   RMSNorm in-register (`1` `bar.sync 0` on `SH[1024..1032)`, disjoint from `SH[6140..6144)`),
///   and write `b.xn[prow][c]`.
/// - CTAs `4*live_rows..32`: zero padding rows `b.res[prow][c]` matching `fused_st_embed::run_pre_w`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_embed_norm_cta(
    cx: &Ctx,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    live_rows: u32,
) {
    let cap_rows = if live_rows > VERIFY_W {
        BATCH_MAX_ROWS
    } else {
        VERIFY_W
    };
    if bx_u >= cap_rows * GRID.0 {
        return;
    }
    let c = bx_u % GRID.0;
    let prow = bx_u / GRID.0;
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let i0 = (tid_u * 4) as usize;
    let i1 = i0 + BLOCK * 4;
    let i2 = i1 + BLOCK * 4;
    let has2 = i2 + 3 < 2560;
    let res_base = arg_u64(args_u, p_base) as *mut f32;
    let res_dst = res_base.add((prow as usize) * 10240 + (c as usize) * 2560);

    if prow >= live_rows {
        st_v4(res_dst.add(i0), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        st_v4(res_dst.add(i1), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if has2 {
            st_v4(res_dst.add(i2), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        }
        return;
    }

    let table = arg_u64(args_u, S7D_PE_WIN_BASE + 0) as *const u8;
    let toks = arg_u64(args_u, S7D_PE_WIN_BASE + 1) as *const i32;
    let tok = *toks.add(prow as usize) as usize;
    let embed_row = table.add(tok * 5120);
    let w_pre = (norm_table_entry(arg_u64(args_u, p_base + 2) as *const u64, 0) as *const f32)
        .add((c as usize) * 2560);
    if tid_u < 80 {
        prefetch_l2_evict_normal((w_pre as *const u8).add((tid_u as usize) * 128));
    }
    let l2_pol = l2_policy_evict_normal();

    let r0 = embed_ldg_v4_bf16_to_f32(embed_row, i0, l2_pol);
    let r1 = embed_ldg_v4_bf16_to_f32(embed_row, i1, l2_pol);
    let r2 = if has2 {
        embed_ldg_v4_bf16_to_f32(embed_row, i2, l2_pol)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };

    st_v4(res_dst.add(i0), r0.0, r0.1, r0.2, r0.3);
    st_v4(res_dst.add(i1), r1.0, r1.1, r1.2, r1.3);
    if has2 {
        st_v4(res_dst.add(i2), r2.0, r2.1, r2.2, r2.3);
    }

    let mut local = 0.0f32;
    local += r0.0 * r0.0 + r0.1 * r0.1 + r0.2 * r0.2 + r0.3 * r0.3;
    local += r1.0 * r1.0 + r1.1 * r1.1 + r1.2 * r1.2 + r1.3 * r1.3;
    if has2 {
        local += r2.0 * r2.0 + r2.1 * r2.1 + r2.2 * r2.2 + r2.3 * r2.3;
    }
    let tot = reduce_sum_cta_1bar_at(cx, tid_u, local, 0);

    let mut post_args = args_u;
    cuda_device::ptx_asm!("", inout("+l") post_args, clobber("memory"));
    let eps = f32::from_bits(arg_u64(post_args, p_base + 4) as u32);
    let scale = hc_inv_rms_2560(tot, eps);
    let xn_stride = arg_u64(post_args, p_base + 7) as usize;
    let dst = (arg_u64(post_args, p_base + 1) as *mut f32)
        .add((prow as usize) * xn_stride + (c as usize) * 2560);
    let w = (norm_table_entry(arg_u64(post_args, p_base + 2) as *const u64, 0) as *const f32)
        .add((c as usize) * 2560);

    let l2_pol_w = l2_policy_evict_normal();
    let w0 = w_ldg_nc_l2norm_v4_f32(w.add(i0), l2_pol_w);
    let w1 = w_ldg_nc_l2norm_v4_f32(w.add(i1), l2_pol_w);
    let w2 = if has2 {
        w_ldg_nc_l2norm_v4_f32(w.add(i2), l2_pol_w)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };
    st_v4(
        dst.add(i0),
        r0.0 * scale * (w0.0 + 1.0),
        r0.1 * scale * (w0.1 + 1.0),
        r0.2 * scale * (w0.2 + 1.0),
        r0.3 * scale * (w0.3 + 1.0),
    );
    st_v4(
        dst.add(i1),
        r1.0 * scale * (w1.0 + 1.0),
        r1.1 * scale * (w1.1 + 1.0),
        r1.2 * scale * (w1.2 + 1.0),
        r1.3 * scale * (w1.3 + 1.0),
    );
    if has2 {
        st_v4(
            dst.add(i2),
            r2.0 * scale * (w2.0 + 1.0),
            r2.1 * scale * (w2.1 + 1.0),
            r2.2 * scale * (w2.2 + 1.0),
            r2.3 * scale * (w2.3 + 1.0),
        );
    }
}

/// Validates 16-byte alignment for the Iter-5 4-slab zero-`v_hc_xn_ctr`
/// MXFP8 trunk HC path (`!HEAD`, `tap < HEAD_TAP`), shared across `prefetch_verify_hc_down`,
/// `preload_verify_hc_w0`, and `run_s7c_verify_norm_down_up_impl::<false>`.
#[inline(always)]
pub(crate) unsafe fn verify_slab4_align_ok(args_u: u64, tap_u: u32) -> bool {
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let res_u = arg_u64(args_u, p_base);
    let xn_u = arg_u64(args_u, p_base + 1);
    let norm_ptrs = arg_u64(args_u, p_base + 2) as *const u64;
    let res_stride = arg_u64(args_u, p_base + 6);
    let xn_stride = arg_u64(args_u, p_base + 7);
    if res_u == 0
        || xn_u == 0
        || norm_ptrs.is_null()
        || ((res_u | xn_u) & 15) != 0
        || ((res_stride | xn_stride) & 3) != 0
    {
        return false;
    }
    let w_u = *norm_ptrs.add(tap_u as usize);
    if w_u == 0 || (w_u & 15) != 0 {
        return false;
    }
    if super::fused::MERGE_M6_LANDED && tap_u >= 2 {
        let bo_u = arg_u64(args_u, PRE_COMBINE_ATTN);
        let inj_u = arg_u64(args_u, PRE_COMBINE_INJECT);
        if bo_u == 0 || (bo_u & 15) != 0 || inj_u == 0 {
            return false;
        }
    }
    true
}

/// Iter-5 4-slab zero-`v_hc_xn_ctr` fused Verify `[embed | combine +] RMSNorm -> Bank-1 E4M3`:
/// - All `94` CTAs in slab `ks4 = bx / 94` (`0..4`) run in parallel with ZERO `v_hc_xn_ctr`
///   and ZERO inner `bar.sync`: warp `wy < lr_u` owns token `wy`'s stream `ks4` (`2,560` floats =
///   `20` coalesced `k128` chunks via `ld_v4`), reducing sum-of-squares with `warp::reduce_sum_f32`.
/// - Pass 2 loops ONLY `c_start_local..c_end_local` (`4..5` iterations, 100% L1-hot from Pass 1!)
///   on `loc_slab != 0`, and `0..20` on `loc_slab == 0` (writing global `b.xn[wy, ks4]` once per
///   slab; when `do_embed`, `loc_slab == 0` also writes `b.res[0..lr_u]` and zeros padding
///   `b.res[lr_u..VERIFY_W]`).
/// - Quantizes `[c_start_local..c_end_local)` directly into Bank-1 SMEM `sh_x_s` + `sh_xs_s`
///   matching `hc_down_stage_x_e4m3_dyn` bit-for-bit (`8`-lane butterfly per 32-elem group).
/// - When `fold_combine == true`, `b.res` is NOT mutated here (zero WAR hazard across peer CTAs
///   in slab `ks4`); the unique 94th slab CTA calls `run_s7c_verify_slab4_res_writeback` after
///   `atom_add_release_u64(slab_ctr[ks4], 1) == 93` + `fence.acquire.gpu`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn stage_s7c_verify_slab4_norm_e4m3(
    args_u: u64,
    tid_u: u32,
    tap_u: u32,
    lr_u: u32,
    row_base: u32,
    ks4: u32,
    loc_slab: u32,
    c_start_local: u32,
    c_end_local: u32,
    sh_x_s: u32,
    sh_xs_s: u32,
    do_embed: bool,
    fold_combine: bool,
) {
    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let sub_g = lane >> 3;
    let half16 = (lane >> 2) & 1;
    let q = lane & 3;
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let w_ptr = (norm_table_entry(arg_u64(args_u, p_base + 2) as *const u64, tap_u) as *const f32)
        .add((ks4 as usize) * 2560);
    if row_base == 0 {
        if loc_slab == 0 {
            if tid_u < 80 {
                prefetch_l2_evict_normal((w_ptr as *const u8).add((tid_u as usize) * 128));
            }
        } else {
            let n_lines = (c_end_local - c_start_local) << 2;
            if tid_u < n_lines {
                prefetch_l2_evict_normal(
                    (w_ptr as *const u8)
                        .add(((c_start_local as usize) << 9) + ((tid_u as usize) * 128)),
                );
            }
        }
    }

    macro_rules! quant_write_bank1 {
        ($c_loc:expr, $y0:expr, $y1:expr, $y2:expr, $y3:expr) => {{
            let mut amax = 0.0f32;
            amax = super::finite_abs_max(amax, $y0);
            amax = super::finite_abs_max(amax, $y1);
            amax = super::finite_abs_max(amax, $y2);
            amax = super::finite_abs_max(amax, $y3);
            let s1 = warp::shuffle_xor_f32(amax, 1);
            if s1 > amax {
                amax = s1;
            }
            let s2 = warp::shuffle_xor_f32(amax, 2);
            if s2 > amax {
                amax = s2;
            }
            let s4 = warp::shuffle_xor_f32(amax, 4);
            if s4 > amax {
                amax = s4;
            }
            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
            let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
            let b_word = (super::prompt_mma::pm_cvt_e4m3x2(
                super::scale_finite($y0, qsc),
                super::scale_finite($y1, qsc),
            ) as u32)
                | ((super::prompt_mma::pm_cvt_e4m3x2(
                    super::scale_finite($y2, qsc),
                    super::scale_finite($y3, qsc),
                ) as u32)
                    << 16);
            let g_rel = (($c_loc - c_start_local) << 2) + sub_g;
            let dst_b = sh_x_s + (g_rel << 8) + (half16 << 7) + (wy << 4) + (q << 2);
            super::tc_sts_u32_s(dst_b, b_word);
            if (lane & 7) == 0 {
                super::tc_sts_u8_s(sh_xs_s + (wy << 5) + g_rel, sb);
            }
        }};
    }

    if do_embed {
        let tok_row = (row_base + wy) as usize;
        let res_dst =
            (arg_u64(args_u, p_base) as *mut f32).add(tok_row * 10_240 + (ks4 as usize) * 2560);
        if wy >= lr_u {
            if loc_slab == 0 {
                let mut c_loc = 0u32;
                while c_loc < 20 {
                    cuda_device::ptx_asm!(
                        "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                        inout("+r") c_loc,
                    );
                    let off = ((c_loc << 7) | (lane << 2)) as usize;
                    st_v4(res_dst.add(off), 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    c_loc += 1;
                }
            }
            return;
        }
        let table = arg_u64(args_u, S7D_PE_WIN_BASE + 0) as *const u8;
        let toks = arg_u64(args_u, S7D_PE_WIN_BASE + 1) as *const i32;
        let tok = *toks.add(tok_row) as usize;
        let embed_row = table.add(tok * 5120);
        let l2_pol = l2_policy_evict_normal();

        let mut sum_sq = 0.0f32;
        let mut c_loc = 0u32;
        while c_loc < 20 {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") c_loc,
            );
            let off = ((c_loc << 7) | (lane << 2)) as usize;
            let (m0, m1, m2, m3) = embed_ldg_v4_bf16_to_f32(embed_row, off, l2_pol);
            if loc_slab == 0 {
                st_v4(res_dst.add(off), m0, m1, m2, m3);
            }
            sum_sq += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
            c_loc += 1;
        }
        let tot = warp::reduce_sum_f32(sum_sq);
        let eps = f32::from_bits(arg_u64(args_u, p_base + 4) as u32);
        let scale = hc_inv_rms_2560(tot, eps);
        let xn_stride = arg_u64(args_u, p_base + 7) as usize;
        let xn_dst = (arg_u64(args_u, p_base + 1) as *mut f32)
            .add(tok_row * xn_stride + (ks4 as usize) * 2560);

        let mut c2 = if loc_slab == 0 { 0u32 } else { c_start_local };
        let c2_end = if loc_slab == 0 { 20u32 } else { c_end_local };
        while c2 < c2_end {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") c2,
            );
            let off = ((c2 << 7) | (lane << 2)) as usize;
            let (m0, m1, m2, m3) = embed_ldg_v4_bf16_to_f32(embed_row, off, l2_pol);
            let (w0, w1, w2, w3) = w_ldg_nc_l2norm_v4_f32(w_ptr.add(off), l2_pol);
            let y0 = m0 * scale * (w0 + 1.0);
            let y1 = m1 * scale * (w1 + 1.0);
            let y2 = m2 * scale * (w2 + 1.0);
            let y3 = m3 * scale * (w3 + 1.0);
            if loc_slab == 0 {
                st_v4(xn_dst.add(off), y0, y1, y2, y3);
            }
            if c2 >= c_start_local && c2 < c_end_local {
                quant_write_bank1!(c2, y0, y1, y2, y3);
            }
            c2 += 1;
        }
        return;
    }

    if wy >= lr_u {
        return;
    }
    let tok = (row_base + wy) as usize;
    let res_stride = arg_u64(args_u, p_base + 6) as usize;
    let src = (arg_u64(args_u, p_base) as *const f32).add(tok * res_stride + (ks4 as usize) * 2560);
    let bo = if fold_combine {
        (arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32).add(tok * 2560)
    } else {
        core::ptr::null()
    };
    let cw = if fold_combine {
        let inj_row = arg_u64(args_u, PRE_COMBINE_INJ_ROW) as usize;
        let inj = (arg_u64(args_u, PRE_COMBINE_INJECT) as *const f32).add(tok * inj_row);
        hc_combine_weight(*inj.add(ks4 as usize))
    } else {
        0.0f32
    };

    let mut sum_sq = 0.0f32;
    let mut c_loc = 0u32;
    while c_loc < 20 {
        cuda_device::ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
            inout("+r") c_loc,
        );
        let off = ((c_loc << 7) | (lane << 2)) as usize;
        let (r0, r1, r2, r3) = super::tc_ld_l1el_v4_f32(src.add(off));
        let (m0, m1, m2, m3) = if fold_combine {
            let (b0, b1, b2, b3) = super::tc_ld_l1el_v4_f32(bo.add(off));
            (r0 + b0 * cw, r1 + b1 * cw, r2 + b2 * cw, r3 + b3 * cw)
        } else {
            (r0, r1, r2, r3)
        };
        sum_sq += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
        c_loc += 1;
    }
    let tot = warp::reduce_sum_f32(sum_sq);
    let eps = f32::from_bits(arg_u64(args_u, p_base + 4) as u32);
    let scale = hc_inv_rms_2560(tot, eps);
    let l2_pol = l2_policy_evict_normal();
    let xn_stride = arg_u64(args_u, p_base + 7) as usize;
    let xn_dst =
        (arg_u64(args_u, p_base + 1) as *mut f32).add(tok * xn_stride + (ks4 as usize) * 2560);

    let mut c2 = if loc_slab == 0 { 0u32 } else { c_start_local };
    let c2_end = if loc_slab == 0 { 20u32 } else { c_end_local };
    while c2 < c2_end {
        cuda_device::ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
            inout("+r") c2,
        );
        let off = ((c2 << 7) | (lane << 2)) as usize;
        let (r0, r1, r2, r3) = super::tc_ld_l1el_v4_f32(src.add(off));
        let (m0, m1, m2, m3) = if fold_combine {
            let (b0, b1, b2, b3) = super::tc_ld_l1el_v4_f32(bo.add(off));
            (r0 + b0 * cw, r1 + b1 * cw, r2 + b2 * cw, r3 + b3 * cw)
        } else {
            (r0, r1, r2, r3)
        };
        let (w0, w1, w2, w3) = w_ldg_nc_l2norm_v4_f32(w_ptr.add(off), l2_pol);
        let y0 = m0 * scale * (w0 + 1.0);
        let y1 = m1 * scale * (w1 + 1.0);
        let y2 = m2 * scale * (w2 + 1.0);
        let y3 = m3 * scale * (w3 + 1.0);
        if loc_slab == 0 {
            st_v4(xn_dst.add(off), y0, y1, y2, y3);
        }
        if c2 >= c_start_local && c2 < c_end_local {
            quant_write_bank1!(c2, y0, y1, y2, y3);
        }
        c2 += 1;
    }
}

/// Race-free in-place `b.res` write-back executed ONLY by the unique 94th CTA of each slab `ks4`
/// (`4/376` CTAs) strictly after `atom_add_release_u64(slab_ctr[ks4], 1) == 93` + `fence.acquire.gpu`
/// (all 94 CTAs of slab `ks4` done reading `b.res`) and strictly before Warp-0 releases `slot -> v_hc_lo_ctr`
/// (guaranteed finished before `hc_up` / `inject` overwrites `PRE_COMBINE_INJECT`).
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_slab4_res_writeback(
    args_u: u64,
    tid_u: u32,
    lr_u: u32,
    ks4: u32,
) {
    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let nreal_u = arg_u64(args_u, PRE_COMBINE_NREAL) as u32;
    let lim = if lr_u < nreal_u { lr_u } else { nreal_u };
    if wy >= lim {
        return;
    }
    let p_base = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
    let res_stride = arg_u64(args_u, p_base + 6) as usize;
    let res_base = (arg_u64(args_u, p_base) as *mut f32).add((ks4 as usize) * 2560);
    let bo_base = arg_u64(args_u, PRE_COMBINE_ATTN) as *const f32;
    let inj_row = arg_u64(args_u, PRE_COMBINE_INJ_ROW) as usize;
    let inj_base = arg_u64(args_u, PRE_COMBINE_INJECT) as *const f32;

    let mut tok = wy;
    while tok < lim {
        cuda_device::ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
            inout("+r") tok,
        );
        let src = res_base.add((tok as usize) * res_stride);
        let bo = bo_base.add((tok as usize) * 2560);
        let inj = inj_base.add((tok as usize) * inj_row);
        let cw = hc_combine_weight(*inj.add(ks4 as usize));

        let mut c_loc = 0u32;
        while c_loc < 20 {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") c_loc,
            );
            let off = ((c_loc << 7) | (lane << 2)) as usize;
            let (r0, r1, r2, r3) = super::tc_ld_l1el_v4_f32((src as *const f32).add(off));
            let (b0, b1, b2, b3) = super::tc_ld_l1el_v4_f32(bo.add(off));
            st_v4(
                src.add(off),
                r0 + b0 * cw,
                r1 + b1 * cw,
                r2 + b2 * cw,
                r3 + b3 * cw,
            );
            c_loc += 1;
        }
        tok += 8;
    }
}

/// Multi-session batched decode head/trunk norm (`M = 1..=16`, `MULTISESS_BATCH_ABI_CONTRACT.md` §2.2).
/// Preserves `run_verify` (`VERIFY_W = 8`) verbatim; widens `HEAD_TAP = 96` to `m_dec <= 16`.
#[inline(always)]
pub(crate) unsafe fn run_batched(cx: &Ctx, tap: u32, m_dec: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if tap != HEAD_TAP {
        run_pre_w(cx, tap, m_dec);
        return;
    }
    let norm_ptrs = cx.ap::<u64>(A_NORM) as *const u64;
    let dim_w = cx.a64(A_DIM);
    let fold_combine = super::fused::MERGE_M6_LANDED;
    let block_out_base = if fold_combine {
        cx.ap::<f32>(PRE_COMBINE_ATTN) as *const f32
    } else {
        core::ptr::null()
    };
    let inject_base = if fold_combine {
        cx.ap::<f32>(PRE_COMBINE_INJECT) as *const f32
    } else {
        core::ptr::null()
    };

    if m_dec == 0
        || m_dec > BATCH_MAX_ROWS
        || norm_ptrs.is_null()
        || *norm_ptrs.add(tap as usize) == 0
        || cx.a64(V_RES) == 0
        || cx.a64(V_XN) == 0
        || dim_w == 0
        || dim_w >= (1u64 << 31)
        || (fold_combine && (block_out_base.is_null() || inject_base.is_null()))
    {
        refuse_unfilled_window();
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut tap_u = tap;
    let mut live_u = m_dec;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") tap_u,
        inout("+r") live_u,
        clobber("memory"),
    );

    let nv = live_u * GRID.0;
    let mut vb = bx_u;
    if vb < nv {
        let dim_u = arg_u64(args_u, A_DIM) as u32;
        let mut iter = 0u32;
        while vb < nv {
            let c = vb % GRID.0;
            let prow = vb / GRID.0;
            hc_norm_stream::<2>(
                cx,
                args_u,
                tid_u,
                tap_u,
                c,
                prow,
                dim_u,
                fold_combine,
                true,
                ((iter & 1) * 8) as usize,
            );
            iter += 1;
            vb += FUSED_CTAS as u32;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn norm_table_entry(norm_ptrs: *const u64, l: u32) -> u64 {
    if norm_ptrs.is_null() {
        0
    } else {
        *norm_ptrs.add(l as usize)
    }
}

pub const SH_BASE: usize = 0;
const _: () = assert!(SH_F32 == 1024 && SH_BASE == 0 && SH_F32 <= super::fused::SH_F32);
const _: () = assert!(BLOCK == super::fused::FUSED_THREADS);
const _: () = assert!(ORIG_NTHR == 4 * BLOCK && HEAD_NTHR == BLOCK);
const _: () = assert!(A_RES == super::fused::S_HC_NORM as usize * super::fused::ARG_STRIDE);
const _: () = assert!(A_EPS - A_RES == 4 && A_EPS < A_RES + super::fused::ARG_STRIDE);
const _: () = assert!(V_XN - A_RES == 33 && V_XN < A_RES + super::fused::ARG_STRIDE);
const P_BASE: usize = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
const P_LAST: usize = P_BASE + 7;
const _: () = assert!(super::fused::P_HC_NORM == 54 && P_BASE == 3456);
const _: () = assert!(P_LAST < P_BASE + super::fused::ARG_STRIDE);
const _: () = assert!(A_NORM - A_RES == 2 && A_DIM - A_RES == 3 && A_EPS - A_RES == 4);
const _: () = assert!(GRID.0 == 4 && GRID.1 == 1);
const _: () = assert!(HC_NORM_TABLE_U64 == 97 && HEAD_TAP == 96 && PRE_W == 16 && P_HC_WORDS == 8);
const _: () = assert!(PRE_W * GRID.0 as usize <= FUSED_CTAS);
const P_HC_WORDS: usize = 8;
