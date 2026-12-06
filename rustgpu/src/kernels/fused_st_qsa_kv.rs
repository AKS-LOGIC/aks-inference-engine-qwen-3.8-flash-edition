// Stage `qsa_kv` (id S_QSA_KV = 11). Contract: ../fused.rs.
//
// ORIGINAL PATH (split-K, two kernels per projection). The wired megakernel
// does NOT use `gemv_nvfp4_row4`; it dispatches `gemv_nv_auto_ks` with ks=20:
//   host: crates/engine/src/native_engine.rs:8375-8378 (`attn_stages`, `if
//     is_qsa`, `trunk_nvfp4` arm, q_idx = (l+1)/4 - 1), k first, then v:
//       gemv_nv_auto_ks(model, &cm.qsa_k[i], &cm.qsa_k_s[i], &d_cur, &d_kv,
//                       512, 2560, 20)
//       gemv_nv_auto_ks(model, &cm.qsa_v[i], &cm.qsa_v_s[i], &d_cur, &d_vv,
//                       512, 2560, 20)
//   selector: native_engine.rs:3446-3489 `gemv_nv_auto_ks`, ks>1 branch
//     (:3480-3487): ctas = m.div_ceil(4) = 128; part = d_partials[0..m*ks];
//       launch f_gemv_nvfp4_k = gemv_nvfp4_ksplit
//         cfg1((ctas, ks, 1), (32, 4, 1))  -> grid (128,20,1) x block 128
//       launch f_gemv_red = gemv_reduce
//         cfg1((m.div_ceil(256), 1, 1), (256, 1, 1)) -> grid (2,1,1) x 256
//     (the weight-stream arm :3457-3472, `ws.nv_split` =
//      `gemv_nvfp4_ksplit_persistent` at weight_stream.rs:228, uses the SAME
//      association: same begin/end/base walk, same reduce; it is only
//      grid-strided over ctas*ks, so the per-(row,s) partial is the same f32
//      and this port gates against both.)
//   ksplit body: rustgpu/src/main.rs:3111-3151 (`#[kernel] pub unsafe fn
//     gemv_nvfp4_ksplit`, body 3121-3151), duplicated below verbatim.
//   reduce body: rustgpu/src/main.rs:7733-7745 (`gemv_reduce`), duplicated
//     below as the in-register ascending accumulation.
//   helpers unchanged: e2m1_val (main.rs:163-176) is copied verbatim below;
//     warp::reduce_sum_f32 is cuda-device warp.rs:1088-1095 (xor butterfly
//     16,8,4,2,1).
//
// WHY THE ROW4 BODY IS GONE: `gemv_nvfp4_row4` (four K quarters summed by one
//   CTA, SG0+SG1+SG2+SG3) is a different association from 20 K slices plus a
//   20-term sequential sum, so no grid layout could make it bit-identical
//   (bind/qsa_kv.md §1, §5; PROGRAM-ORDER §5 item 8).
//
// ALGORITHM IMPLEMENTED (exact split-K reproduction, one barrier interval).
//   The ksplit/reduce pair spans blockIdx_y (20 slices) AND two launches, so
//   replaying grid (128,20) as virtual CTAs would leave the partials of one
//   (row,s) to be summed by a different physical CTA with no intra-stage grid
//   barrier. This port therefore uses the serialized replay of bind/qsa_kv.md
//   §6.1: each warp owns one row slot and its slice loop runs INSIDE the warp,
//   ascending s = 0..19, with each slice partial accumulated in a register in
//   the same order `gemv_reduce` would read it.
//     virtual CTA ox = 0..127 (== the ksplit grid.x), row = ox*4 + wy
//     for s in 0..19:   total_s = warp loop over [begin, end) of slice s
//                       (verbatim ksplit body) + warp::reduce_sum_f32
//                       acc += total_s                    (== gemv_reduce)
//     lane 0 writes out[row] = acc.
//   BIT-EQUALITY, precisely: the original partial for (row,s) is a pure f32
//   function of (w,sc,x,row,s,lane) — begin = s*kb, end = (s+1==ks)?kk:begin+
//   kb, base = begin/2 + lane*4 with stride 128, guard base+3 < end/2, the
//   same eight `sum += e2m1_val(nib)*scl*x[base*2+j]` steps in j order, then
//   the same `warp::reduce_sum_f32`. The xor-16/8/4/2/1 butterfly is NOT
//   order-independent: its tree is fixed entirely by which lane holds which
//   word (warp-id itself is irrelevant, no shared memory is involved). That
//   mapping is preserved here: lane j still holds the word at
//   base = begin/2 + j*4, and one fused physical warp IS one original warp
//   (lane = tid & 31 = threadIdx_x, wy = tid >> 5 = threadIdx_y, the original
//   blockDim (32,4); tid = threadIdx_y*32 + threadIdx_x is the linear rank, so
//   warps align), so the butterfly returns the bits of part[row*ks+s] exactly.
//   Checked on these numbers: kb = 2560/20 = 128 divides kk (no remainder), so
//   every slice is 64 packed bytes and lanes 16..31 fail the guard and carry
//   sum = 0 in BOTH forms — the same zero padding enters the same tree. Any
//   re-layout of the lane -> word mapping breaks this, which is why the body
//   is a verbatim copy.
//   gemv_reduce (main.rs:7733-7745) runs one thread per row over grid
//   (512.div_ceil(256),1,1)x256 = (2,1,1)x256, so rows 0..511 are all covered
//   once, and does `acc = 0.0; s = 0..ks-1: acc += part[i*ks+s]` with s
//   strictly ascending. This port does `acc = 0.0; s = 0..ks-1: acc += total_s`
//   — the same 20 operands in the same order, so the same bits. No double
//   rounding either way: the partial is an f32 in both, and the original's
//   store-then-reload of an f32 is exact (nothing is widened, and Rust emits
//   no FP contraction, so `acc +=` stays a bare fadd in both).
//   Hence out[row] is bit-identical to ksplit+reduce with no global scratch and
//   no cross-CTA traffic.
//   A counter form (device atomic + last-CTA-reduces, as in
//   fused_st_hc_down.rs / fused_st_moe_gu.rs) is also race-free here — all
//   376 CTAs are resident and the counter rounds are monotone inside the
//   interval — but it needs the 512*20-word `d_partials` scratch and a counter
//   in the args blob (host-side state outside this file). The serialized form
//   needs neither, so it is the one implemented (record's smallest exact fix).
//   k then v: the two host launches stay in host order; v replays the same 128
//   virtual CTAs with its own pointer pair. No shared memory is touched, so no
//   barrier is needed between them (SH_F32 = 0).
//
// ARG PLAN (slot -> host expression), slots start at 704 (11 * 64):
//   704 A_KW  -> device u64[48] per-layer cm.qsa_k[(l+1)/4 - 1].device_ptr()
//   705 A_KS  -> device u64[48]: cm.qsa_k_s[(l+1)/4 - 1]     (u8, k/32 groups)
//   706 A_VW  -> device u64[48]: cm.qsa_v[(l+1)/4 - 1]
//   707 A_VS  -> device u64[48]: cm.qsa_v_s[(l+1)/4 - 1]
//   708 A_X   -> model.d_cur.device_ptr()                (f32 [2560])
//   709 A_KO  -> model.d_kv.device_ptr()                 (f32 [512])
//   710 A_VO  -> model.d_vv.device_ptr()                 (f32 [512])
//   711 A_N   -> 512u64                                  (m, the host's `m`)
//   712 A_K   -> 2560u64                                 (k, the host's `k`)
//   713 A_KSK -> 20u64                                   (ksplit, the host's ks)
//   Unused entries of the per-layer tables are ignored: the stage returns
//   early unless (l+1)%4 == 0.
//
// GRID mapping: GRID = (128, 1) virtual CTAs (ksplit grid.x = m.div_ceil(4));
//   the ksplit grid.y (20 slices) is folded into the per-warp ascending s
//   loop, not replayed as CTAs. BLOCK 128 = the original blockDim (32,4);
//   threads 128..255 return before any work (the body has no barriers, so no
//   sync_n is used). SH_F32 = 0: no shared arena.
//
// BYTES-IN-FLIGHT (P05, PLAN-SATURATION-7 BATCH 5 / wave3 F01 row `qsa_kv`:
// 34 loads / 16 vectorisable / delta 1536 B/warp-trip, anchor `:159` j<8 --
// re-anchored: that `while j < 8` over `*x.add(base*2 + j)` now sits at
// ksplit_slice below). F01's census prices this port at 34 warp-level global
// requests per warp-trip, of which 16 (8 in qsa_k, 8 in qsa_v) are contiguous
// 4 B/lane reads of `d_cur` and therefore vectorisable; the rest are F01's NOT
// class -- the 1 u32/trip weight word (`:154`) and the 1 B/lane scale byte
// (`:155`) per projection, plus the uniform arg-blob fetches fused.rs:312
// charges to the port. None of them is 16 B aligned, so none widens.
//   Change: the 16 scalar reads become 4 x 16 B `ld.global.v4.f32` (2 per
// projection), each pair issued before their first use so both are outstanding
// together. Requests per warp-trip 34 -> 22; per warp per QSA layer 320 -> 80
// (2 projections x 20 slices x 8 -> 4), i.e. 128 virtual CTAs x 4 warps x 12
// QSA layers = 1,966,080 -> 491,520 requests/pass. At F01's 96 B freed per
// folded 4 B load the gain is 96 x 16 = 1536 B/warp-trip [C], against the
// 383 B/warp static ceiling it derives (6.13 KB/SM / 16 warps) -- so this port
// clears its share of the ceiling with margin instead of clogging it.
//   MOVED BYTES: none. The address set is byte-for-byte the same, so W
// (4.395434 GB/pass), state (0.249247 GB/pass) and scratch (0.691142) are
// untouched and C = 5.335823 GB/pass still reconciles; the whole profit is
// request slots, which is the binding term at 16 warps/SM.
//   STATE-BYTES ACCOUNTING (this port touches KV state): the stage runs only
// on QSA layers ((l+1)%4==0 -> 12 of the 48) and writes d_kv + d_vv = 2 x 512
// f32 = 4096 B per layer, so its share of the 0.249247 GB/pass state basis is
// 12 x 4096 = 49,152 B/pass = 0.0197 % of state, 0.00092 % of C. Its reads are
// weights, not state: 12 x 2 x (512 x 1280 packed + 512 x 80 scale) =
// 16,711,680 B/pass, 0.380 % of the W basis. The widening changes neither.
//   BUDGETS: shared memory is untouched (SH_F32 = 0 above, no arena slice, so
// fused.rs's SH_F32 partition and the barrier ids do not move). Registers: the
// fused CTA is `#[launch_bounds(256, 2)]` (fused.rs:573) -> 512 threads/SM ->
// 65536/512 = 128 regs/thread, and the staged window is 8 f32 of transient
// liveness on top of `sum`, `four`, `scl`, `base` -- well inside it, and the
// 8 explicit steps (no array, no `while j`) keep LLVM unrolling so nothing
// falls to ld.local, which is the failure mode qsa_kv.rs's header records.
//   PENDING: prediction only, Batch 5/6 rule -- the counted-bytes and parity
// legs are B4's; the patch must not be landed before the Phase-2 baseline.
//   P05-b (this cut, re-anchored on 0178da8): the 4 x 16 B widening above is
// LANDED -- the live `ld_x_v4` plus its two call sites ARE that patch, whose
// `01-p05-qsa-kv-inflight.patch` now fails `git apply --check`, and whose
// doubled `use cuda_device::ptx_asm;` (last wave's duplicate-import break) is
// repaired to the single import below. What the row still owes is the residual
// that patch named and did not take: outstanding DEPTH, not width. Slice s's
// fadd chain ends in `warp::reduce_sum_f32` and only then does the s loop start
// fetching slice s+1 from cold, so the port runs 2 x 16 B requests in flight
// with a fetch bubble at all 20 slice boundaries. Below, slice s is handed the
// register window fetched while slice s-1 was still summing: 4 x 16 B requests
// outstanding (64 B/warp in flight, against F01's 383 B/warp static ceiling --
// the same headroom argument as the widening, at 1/6 of the ceiling), and the
// SAME 22 requests per warp-trip and 491,520 x requests per pass, because no
// load is added -- only issued one slice earlier. Only an EARLIER stage writes
// `d_cur` (this stage writes d_kv / d_vv), so hoisting a read of x over the
// arithmetic of the previous slice cannot change the value it returns: same
// guard, same base, same bytes, same bits. No new imports -- `ptx_asm` is
// already imported once below, and adding a second copy is the break this row
// took last wave.
use super::fused::{Ctx, FUSED_CTAS};
use super::*;
use cuda_device::ptx_asm;

/// Virtual CTAs: one per ksplit row block (m.div_ceil(4) = 128); grid.y (the
/// 20 slices) is the in-warp ascending loop, not a CTA axis.
pub const GRID: (u32, u32) = (128, 1);

const BASE: usize = super::fused::S_QSA_KV as usize * super::fused::ARG_STRIDE;
const A_KW: usize = BASE + 0;
const A_KS: usize = BASE + 1;
const A_VW: usize = BASE + 2;
const A_VS: usize = BASE + 3;
const A_X: usize = BASE + 4;
const A_KO: usize = BASE + 5;
const A_VO: usize = BASE + 6;
const A_N: usize = BASE + 7;
const A_K: usize = BASE + 8;
const A_KSK: usize = BASE + 9;
/// Standalone MXFP8 Split-K partial scratch & cacheline-padded counter slots.
const A_PART: usize = BASE + 10; // 714
const A_CTR: usize = BASE + 11; // 715


use super::ld_v4_f32 as ld_x_v4;



// ══ ROW N01 A1 · MXFP8 (E4M3 + UE8M0/32) BEMV ARM, S_QSA_KV ══════════════════
// Sibling of `kv_proj` / `ksplit_slice`, reached only from the runtime descriptor
// gate in `run`. The NVFP4 path is untouched: the split-K slice walk, the 16 B
// x-window prefetch, the lane -> word mapping and the 20-term ascending sum all
// stay in `ksplit_slice`, which this arm never calls, so no dequant LUT and no
// `e2m1_val` use appears anywhere in the arm region (D3).
//
// INSTRUCTION — identical template to the S_QSA_Q arm and to the only in-tree
// E4M3 + UE8M0 block-scaled site, prompt_mma.rs:520 (`:539`, `:583`, `:602`),
// with the ONE named deviation: the cited site's type field is `.e4m3.e2m1`
// (MXFP8 activations x NVFP4 weights) and this arm's B side is the E4M3 weight,
// so it reads `.e4m3.e4m3`. No in-tree site spells `.e4m3.e4m3` (and weight_stream.rs carries zero block_scale hits at all); it is unassembled
// here and the lead's build gate is what proves it. See fused_st_qsa_q.rs's arm
// header for the full list of what a static round cannot prove (fragment byte map,
// SF lane law, the missing in-kernel f32 -> E4M3 encode in the eager reference).
//
// SPLIT-K DIVERGENCE (D2/D5, named, not hidden): the NVFP4 arm needs ks = 20
// slices because one warp owns one row; here the m16n8k32 tile gives the whole
// warp 16 rows at once, so the K axis is walked once in ascending 32-element
// groups and `ks` is not reproduced. That changes the reduction order relative to
// the eager splitting twin `gemv_mxfp8_ksplit` (main.rs:8108) and
// `gemv_mxfp8_ksplit_silu` (main.rs:8040), whose bodies are cited by declaration
// line only (not read this round); it MATCHES the non-splitting reference
// `gemv_mxfp8` (main.rs:2762), which accumulates lane-local 4-byte chunks in
// ascending order and closes with one `warp::reduce_sum_f32` (main.rs:2789, :2791).
// The D5 oracle keys its tolerance on that order.
//
// OPERANDS, none added: w/sc = the per-layer entries of the tables at blob words
// A_KW/A_KS and A_VW/A_VS; x = A_X; out = A_KO / A_VO; n = A_N, k = A_K, all read
// exactly where `run` reads them. No shared memory (this stage's SH_F32 is
// already 0), no named barrier, no grid/block/wave change (D6).

/// ROW N01: f32 -> E4M3 pre-quantization of `d_cur` into SMEM (`4` groups/warp =
/// `32` groups/iter across all 256 threads with independent 8-lane sub-group
/// 3-step XOR max reductions, `0`-ULP identical to `warp::reduce_max_f32`).
#[inline(always)]
unsafe fn prequant_d_cur_mxfp8(
    cx: &Ctx,
    x: *const f32,
    sh_x: *mut u32,
    sh_xs_u8: *mut u8,
    groups: usize,
) {
    let lane = cx.tid & 31;
    let wy = cx.tid >> 5;
    let sg = lane >> 3; // 0..4 sub-groups per warp (8 lanes = 32 f32 each)
    let sl = lane & 7;  // 0..8 lanes per group (4 f32 each via ld_x_v4)
    let mut g_base = wy * 4;
    while g_base < groups {
        let g = g_base + sg;
        let (v0, v1, v2, v3) = if g < groups {
            ld_x_v4(x.add(g * 32 + sl * 4))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let mut lmax = 0.0f32;
        lmax = finite_abs_max(lmax, v0);
        lmax = finite_abs_max(lmax, v1);
        lmax = finite_abs_max(lmax, v2);
        lmax = finite_abs_max(lmax, v3);
        // 8-lane sub-group butterfly (XOR 4, 2, 1 never crosses `sg = lane >> 3`).
        let s4 = warp::shuffle_xor_f32(lmax, 4);
        if s4 > lmax {
            lmax = s4;
        }
        let s2 = warp::shuffle_xor_f32(lmax, 2);
        if s2 > lmax {
            lmax = s2;
        }
        let s1 = warp::shuffle_xor_f32(lmax, 1);
        if s1 > lmax {
            lmax = s1;
        }
        if g < groups {
            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(lmax);
            let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
            let w4 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(v0, qsc), scale_finite(v1, qsc))
                as u32)
                | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(v2, qsc), scale_finite(v3, qsc))
                    as u32)
                    << 16);
            *sh_x.add(g * 8 + sl) = w4;
            if sl == 0 {
                *sh_xs_u8.add(g) = sb;
            }
        }
        g_base += 32;
    }
}

#[inline(always)]
unsafe fn load_tile_scales_nc_v4(
    tid: usize,
    sc: *const u8,
    sh_sc_u8: *mut u8,
    row0: usize,
    m_us: usize,
    groups: usize,
    c_lo: usize,
    c_hi: usize,
) {
    if tid < 16 {
        let seg_lo = c_lo / 8;
        let seg_hi = (c_hi - 1) / 8;
        let r = row0 + tid;
        let ok_r = r < m_us;
        let mut seg = seg_lo;
        while seg <= seg_hi {
            let g_base = seg * 16;
            let (v0, v1, v2, v3) = if ok_r {
                nc_ldg_v4_u32(sc.add(r * groups + g_base) as *const u32)
            } else {
                (
                    0x7F7F_7F7Fu32,
                    0x7F7F_7F7Fu32,
                    0x7F7F_7F7Fu32,
                    0x7F7F_7F7Fu32,
                )
            };
            macro_rules! store_sc4 {
                ($gb:expr, $wv:expr) => {{
                    let gb = $gb;
                    let wv = $wv;
                    *sh_sc_u8.add(gb * 16 + tid) = (wv & 0xFF) as u8;
                    *sh_sc_u8.add((gb + 1) * 16 + tid) = ((wv >> 8) & 0xFF) as u8;
                    *sh_sc_u8.add((gb + 2) * 16 + tid) = ((wv >> 16) & 0xFF) as u8;
                    *sh_sc_u8.add((gb + 3) * 16 + tid) = ((wv >> 24) & 0xFF) as u8;
                }};
            }
            store_sc4!(g_base, v0);
            store_sc4!(g_base + 4, v1);
            store_sc4!(g_base + 8, v2);
            store_sc4!(g_base + 12, v3);
            seg += 1;
        }
    }
}

#[inline(always)]
unsafe fn quant_b_8tok(
    cx: &Ctx,
    x_slot: usize,
    tok_base: usize,
    n_rows: usize,
    k0: usize,
    crow: usize,
    kk: usize,
    rr: usize,
) -> (u32, u32, u32) {
    let tok_col = tok_base + rr;
    let (x0, x1, x2, x3, x4, x5, x6, x7) = if tok_col < n_rows {
        let xp = (cx.ap_row::<f32>(x_slot, tok_col as u32, (kk * 4) as u64) as *const f32)
            .add(k0 + crow);
        let (a0, a1, a2, a3) = ld_x_v4(xp);
        let (a4, a5, a6, a7) = ld_x_v4(xp.add(16));
        (a0, a1, a2, a3, a4, a5, a6, a7)
    } else {
        (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        )
    };
    let mut amax = 0.0f32;
    amax = finite_abs_max(amax, x0);
    amax = finite_abs_max(amax, x1);
    amax = finite_abs_max(amax, x2);
    amax = finite_abs_max(amax, x3);
    amax = finite_abs_max(amax, x4);
    amax = finite_abs_max(amax, x5);
    amax = finite_abs_max(amax, x6);
    amax = finite_abs_max(amax, x7);
    let sh1 = warp::shuffle_xor_f32(amax, 1);
    if sh1 > amax {
        amax = sh1;
    }
    let sh2 = warp::shuffle_xor_f32(amax, 2);
    if sh2 > amax {
        amax = sh2;
    }
    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
    let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
    let sfb = sb as u32;
    let b0 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x0, qsc), scale_finite(x1, qsc))
        as u32)
        | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x2, qsc), scale_finite(x3, qsc)) as u32)
            << 16);
    let b1 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x4, qsc), scale_finite(x5, qsc))
        as u32)
        | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x6, qsc), scale_finite(x7, qsc)) as u32)
            << 16);
    (b0, b1, sfb)
}

/// Standalone `376`-CTA flattened `64 B` Split-K MXFP8 K+V decode (`M = 1`, `64` tiles = `2,560` chunks,
/// `6..7` chunks/CTA -> `97.26%` balance, `0` idle CTAs).
#[inline(always)]
unsafe fn qsa_kv_mxfp8_decode_376(
    cx: &Ctx,
    wk: *const u8,
    sk: *const u8,
    ko: *mut f32,
    wv: *const u8,
    sv: *const u8,
    vo: *mut f32,
    x: *const f32,
    partials: *mut f32,
    ctr: *mut u32,
) {
    let kk = K_DIM_KV;
    let groups = kk / 32;
    let sh_x = cx.sh_f32(SH_MX_X) as *mut u32;
    let sh_xs_u8 = cx.sh_f32(SH_MX_XS) as *mut u8;
    let sh_sc_u8 = cx.sh_f32(SH_MX_SC_DEC) as *mut u8;
    let sh_red = cx.sh_f32(SH_MX_RED_DEC);

    prequant_d_cur_mxfp8(cx, x, sh_x, sh_xs_u8, groups);
    cx.sync_n(256);

    let total = KV_TOTAL_TILES * KV_CHUNKS_PER_TILE; // 2,560
    let active_ctas = if total < FUSED_CTAS {
        total
    } else {
        FUSED_CTAS
    }; // 376
    if cx.bx >= active_ctas {
        return;
    }

    let s = (cx.bx * total) / active_ctas;
    let e = ((cx.bx + 1) * total) / active_ctas;
    let t_lo = s / KV_CHUNKS_PER_TILE;
    let t_hi = (e - 1) / KV_CHUNKS_PER_TILE;

    let lane = (cx.tid & 31) as u32;
    let wy = cx.tid >> 5;
    let rr = (lane >> 2) as usize;
    let t_lane = lane & 3;
    let sfa_rr = (((lane & 1) << 3) | (lane >> 2)) as usize;
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };

    let mut t = t_lo;
    while t <= t_hi {
        let (tile_w, tile_sc, tile_out, row0) = if t < KV_HALF_TILES {
            (wk, sk, ko, t * 16)
        } else {
            (wv, sv, vo, (t - KV_HALF_TILES) * 16)
        };

        let g0_chunk = t * KV_CHUNKS_PER_TILE;
        let c_lo = if s > g0_chunk { s - g0_chunk } else { 0 };
        let c_hi = if e < g0_chunk + KV_CHUNKS_PER_TILE {
            e - g0_chunk
        } else {
            KV_CHUNKS_PER_TILE
        };
        let bx_first = ((t * KV_CHUNKS_PER_TILE + 1) * active_ctas + total - 1) / total - 1;
        let bx_last = (((t + 1) * KV_CHUNKS_PER_TILE) * active_ctas - 1) / total;
        let tile_ctas = bx_last - bx_first + 1; // 6 or 7
        let slice_id = cx.bx - bx_first;

        load_tile_scales_nc_v4(
            cx.tid, tile_sc, sh_sc_u8, row0, M_ROWS_KV, groups, c_lo, c_hi,
        );
        cx.sync_n(256);

        let r0 = row0 + rr;
        let r1 = r0 + 8;
        let ok0 = r0 < M_ROWS_KV;
        let ok1 = r1 < M_ROWS_KV;
        let w0_base = tile_w.add(r0 * kk + (t_lane as usize) * 16);
        let w1_base = tile_w.add(r1 * kk + (t_lane as usize) * 16);

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;

        let mut c = c_lo + wy;
        if c < c_hi {
            let mut pw0 = if ok0 {
                nc_ldg_v4_u32(w0_base.add(c * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            let mut pw1 = if ok1 {
                nc_ldg_v4_u32(w1_base.add(c * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            while c < c_hi {
                let c_next = c + 8;
                let nw0 = if c_next < c_hi && ok0 {
                    nc_ldg_v4_u32(w0_base.add(c_next * 64) as *const u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };
                let nw1 = if c_next < c_hi && ok1 {
                    nc_ldg_v4_u32(w1_base.add(c_next * 64) as *const u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };

                let (a0_0, a2_0, a0_1, a2_1) =
                    super::quad_transpose_4x4(pw0.0, pw0.1, pw0.2, pw0.3, t_lane);
                let (a1_0, a3_0, a1_1, a3_1) =
                    super::quad_transpose_4x4(pw1.0, pw1.1, pw1.2, pw1.3, t_lane);

                let g0 = c * 2;
                let sfa0 = (*sh_sc_u8.add(g0 * 16 + sfa_lo) as u32)
                    | ((*sh_sc_u8.add(g0 * 16 + sfa_hi) as u32) << 8);
                let b0_0 = *sh_x.add(g0 * 8 + t_lane as usize);
                let b1_0 = *sh_x.add(g0 * 8 + t_lane as usize + 4);
                let sfb0 = (*sh_xs_u8.add(g0) as u32) * 0x0101_0101;
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0,
                    sfb0,
                );

                let g1 = g0 + 1;
                let sfa1 = (*sh_sc_u8.add(g1 * 16 + sfa_lo) as u32)
                    | ((*sh_sc_u8.add(g1 * 16 + sfa_hi) as u32) << 8);
                let b0_1 = *sh_x.add(g1 * 8 + t_lane as usize);
                let b1_1 = *sh_x.add(g1 * 8 + t_lane as usize + 4);
                let sfb1 = (*sh_xs_u8.add(g1) as u32) * 0x0101_0101;
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1,
                    sfb1,
                );

                pw0 = nw0;
                pw1 = nw1;
                c = c_next;
            }
        }

        if t_lane == 0 {
            *sh_red.add(wy * 16 + rr) = d0;
            *sh_red.add(wy * 16 + rr + 8) = d2;
        }
        cx.sync_n(256);

        if cx.tid < 16 {
            let mut sum = 0.0f32;
            let mut widx = 0usize;
            while widx < 8 {
                sum += *sh_red.add(widx * 16 + cx.tid);
                widx += 1;
            }
            if tile_ctas == 1 {
                if row0 + cx.tid < M_ROWS_KV {
                    *tile_out.add(row0 + cx.tid) = sum;
                }
            } else {
                *partials.add((t * KV_MAX_SPLITS + slice_id) * 16 + cx.tid) = sum;
            }
        }
        if tile_ctas > 1 && wy == 0 {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let is_last_u32 = if cx.tid == 0 {
                let old: u32;
                ptx_asm!(
                    "fence.acq_rel.gpu;\n\t\
                     atom.relaxed.gpu.global.add.u32 %0, [%1], 1;",
                    out("=r") old,
                    in("l") ctr.add(t * 16),
                    clobber("memory"),
                );
                if old == tile_ctas as u32 - 1 {
                    1u32
                } else {
                    0u32
                }
            } else {
                0u32
            };
            let is_last = warp::shuffle(is_last_u32, 0) != 0;
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            if is_last {
                // SM120 memory model law: every reading lane acquires strictly after sync.
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                if cx.tid < 16 {
                    let mut tot = 0.0f32;
                    let mut sl = 0usize;
                    while sl < tile_ctas {
                        tot += *partials.add((t * KV_MAX_SPLITS + sl) * 16 + cx.tid);
                        sl += 1;
                    }
                    if row0 + cx.tid < M_ROWS_KV {
                        *tile_out.add(row0 + cx.tid) = tot;
                    }
                }
                if cx.tid == 0 {
                    ptx_asm!("st.global.u32 [%0], 0;", in("l") ctr.add(t * 16), clobber("memory"));
                }
            }
        }

        t += 1;
    }
}

/// Standalone `376`-CTA flattened `64 B` Split-K MXFP8 K+V verify/short-prefill (`1 <= n_rows <= 8`).
#[inline(always)]
unsafe fn qsa_kv_mxfp8_pre_376_n8(
    cx: &Ctx,
    wk: *const u8,
    sk: *const u8,
    wv: *const u8,
    sv: *const u8,
    x_slot: usize,
    ko_slot: usize,
    vo_slot: usize,
    n_rows: usize,
    partials: *mut f32,
    ctr: *mut u32,
) {
    let kk = K_DIM_KV;
    let groups = kk / 32;
    let sh_sc_u8 = cx.sh_f32(SH_MX_SC_PRE) as *mut u8;
    let sh_red = cx.sh_f32(SH_MX_RED_PRE);

    let total = KV_TOTAL_TILES * KV_CHUNKS_PER_TILE;
    let active_ctas = if total < FUSED_CTAS {
        total
    } else {
        FUSED_CTAS
    };
    if cx.bx >= active_ctas {
        return;
    }

    let s = (cx.bx * total) / active_ctas;
    let e = ((cx.bx + 1) * total) / active_ctas;
    let t_lo = s / KV_CHUNKS_PER_TILE;
    let t_hi = (e - 1) / KV_CHUNKS_PER_TILE;

    let lane = (cx.tid & 31) as u32;
    let wy = cx.tid >> 5;
    let rr = (lane >> 2) as usize;
    let t_lane = lane & 3;
    let crow = (t_lane as usize) * 4;
    let cc2 = (t_lane as usize) * 2;
    let sfa_rr = (((lane & 1) << 3) | (lane >> 2)) as usize;
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let n_out = n_rows * 16;

    let mut t = t_lo;
    while t <= t_hi {
        let (tile_w, tile_sc, tile_out_slot, row0) = if t < KV_HALF_TILES {
            (wk, sk, ko_slot, t * 16)
        } else {
            (wv, sv, vo_slot, (t - KV_HALF_TILES) * 16)
        };

        let g0_chunk = t * KV_CHUNKS_PER_TILE;
        let c_lo = if s > g0_chunk { s - g0_chunk } else { 0 };
        let c_hi = if e < g0_chunk + KV_CHUNKS_PER_TILE {
            e - g0_chunk
        } else {
            KV_CHUNKS_PER_TILE
        };
        let bx_first = ((t * KV_CHUNKS_PER_TILE + 1) * active_ctas + total - 1) / total - 1;
        let bx_last = (((t + 1) * KV_CHUNKS_PER_TILE) * active_ctas - 1) / total;
        let tile_ctas = bx_last - bx_first + 1;
        let slice_id = cx.bx - bx_first;

        load_tile_scales_nc_v4(
            cx.tid, tile_sc, sh_sc_u8, row0, M_ROWS_KV, groups, c_lo, c_hi,
        );
        cx.sync_n(256);

        let r0 = row0 + rr;
        let r1 = r0 + 8;
        let ok0 = r0 < M_ROWS_KV;
        let ok1 = r1 < M_ROWS_KV;
        let w0_base = tile_w.add(r0 * kk + (t_lane as usize) * 16);
        let w1_base = tile_w.add(r1 * kk + (t_lane as usize) * 16);

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;

        let mut c = c_lo + wy;
        if c < c_hi {
            let mut pw0 = if ok0 {
                nc_ldg_v4_u32(w0_base.add(c * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            let mut pw1 = if ok1 {
                nc_ldg_v4_u32(w1_base.add(c * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            while c < c_hi {
                let c_next = c + 8;
                let nw0 = if c_next < c_hi && ok0 {
                    nc_ldg_v4_u32(w0_base.add(c_next * 64) as *const u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };
                let nw1 = if c_next < c_hi && ok1 {
                    nc_ldg_v4_u32(w1_base.add(c_next * 64) as *const u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };

                let (a0_0, a2_0, a0_1, a2_1) =
                    super::quad_transpose_4x4(pw0.0, pw0.1, pw0.2, pw0.3, t_lane);
                let (a1_0, a3_0, a1_1, a3_1) =
                    super::quad_transpose_4x4(pw1.0, pw1.1, pw1.2, pw1.3, t_lane);

                let g0 = c * 2;
                let sfa0 = (*sh_sc_u8.add(g0 * 16 + sfa_lo) as u32)
                    | ((*sh_sc_u8.add(g0 * 16 + sfa_hi) as u32) << 8);
                let (b0_0, b1_0, sfb0) = quant_b_8tok(cx, x_slot, 0, n_rows, g0 * 32, crow, kk, rr);
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0,
                    sfb0,
                );

                let g1 = g0 + 1;
                let sfa1 = (*sh_sc_u8.add(g1 * 16 + sfa_lo) as u32)
                    | ((*sh_sc_u8.add(g1 * 16 + sfa_hi) as u32) << 8);
                let (b0_1, b1_1, sfb1) = quant_b_8tok(cx, x_slot, 0, n_rows, g1 * 32, crow, kk, rr);
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1,
                    sfb1,
                );

                pw0 = nw0;
                pw1 = nw1;
                c = c_next;
            }
        }

        *sh_red.add((wy * 8 + cc2) * 16 + rr) = d0;
        *sh_red.add((wy * 8 + cc2 + 1) * 16 + rr) = d1;
        *sh_red.add((wy * 8 + cc2) * 16 + rr + 8) = d2;
        *sh_red.add((wy * 8 + cc2 + 1) * 16 + rr + 8) = d3;
        cx.sync_n(256);

        let mut sum = 0.0f32;
        if cx.tid < n_out {
            let tok = cx.tid >> 4;
            let r_in = cx.tid & 15;
            let mut widx = 0usize;
            while widx < 8 {
                sum += *sh_red.add((widx * 8 + tok) * 16 + r_in);
                widx += 1;
            }
        }

        if tile_ctas == 1 {
            if cx.tid < n_out {
                let tok = cx.tid >> 4;
                let r_in = cx.tid & 15;
                if row0 + r_in < M_ROWS_KV {
                    let out_row =
                        cx.ap_row::<f32>(tile_out_slot, tok as u32, (M_ROWS_KV * 4) as u64);
                    *out_row.add(row0 + r_in) = sum;
                }
            }
        } else {
            if cx.tid < n_out {
                *partials.add((t * KV_MAX_SPLITS + slice_id) * n_out + cx.tid) = sum;
            }
            cx.sync_n(256);
            if cx.tid == 0 {
                let old: u32;
                ptx_asm!(
                    "fence.acq_rel.gpu;\n\t\
                     atom.relaxed.gpu.global.add.u32 %0, [%1], 1;",
                    out("=r") old,
                    in("l") ctr.add(t * 16),
                    clobber("memory"),
                );
                *(sh_red as *mut u32) = if old == tile_ctas as u32 - 1 {
                    1u32
                } else {
                    0u32
                };
            }
            cx.sync_n(256);
            if *(sh_red as *const u32) != 0 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                if cx.tid < n_out {
                    let tok = cx.tid >> 4;
                    let r_in = cx.tid & 15;
                    let mut tot = 0.0f32;
                    let mut sl = 0usize;
                    while sl < tile_ctas {
                        tot += *partials.add((t * KV_MAX_SPLITS + sl) * n_out + cx.tid);
                        sl += 1;
                    }
                    if row0 + r_in < M_ROWS_KV {
                        let out_row =
                            cx.ap_row::<f32>(tile_out_slot, tok as u32, (M_ROWS_KV * 4) as u64);
                        *out_row.add(row0 + r_in) = tot;
                    }
                }
                if cx.tid == 0 {
                    ptx_asm!("st.global.u32 [%0], 0;", in("l") ctr.add(t * 16), clobber("memory"));
                }
            }
            cx.sync_n(256);
        }

        t += 1;
    }
}

/// Standalone `376`-CTA flattened `64 B` Split-K MXFP8 K+V prefill (`9 <= n_rows <= 16`).
/// Each warp computes both `tok 0..8` (`d0..d3`) and `tok 8..16` (`d4..d7`) sharing `(a0..a3, sfa)`.
#[inline(always)]
unsafe fn qsa_kv_mxfp8_pre_376_n16(
    cx: &Ctx,
    wk: *const u8,
    sk: *const u8,
    wv: *const u8,
    sv: *const u8,
    x_slot: usize,
    ko_slot: usize,
    vo_slot: usize,
    n_rows: usize,
    partials: *mut f32,
    ctr: *mut u32,
) {
    let kk = K_DIM_KV;
    let groups = kk / 32;
    let sh_sc_u8 = cx.sh_f32(SH_MX_SC_PRE) as *mut u8;
    let sh_red = cx.sh_f32(SH_MX_RED_PRE);

    let total = KV_TOTAL_TILES * KV_CHUNKS_PER_TILE;
    let active_ctas = if total < FUSED_CTAS {
        total
    } else {
        FUSED_CTAS
    };
    if cx.bx >= active_ctas {
        return;
    }

    let s = (cx.bx * total) / active_ctas;
    let e = ((cx.bx + 1) * total) / active_ctas;
    let t_lo = s / KV_CHUNKS_PER_TILE;
    let t_hi = (e - 1) / KV_CHUNKS_PER_TILE;

    let lane = (cx.tid & 31) as u32;
    let wy = cx.tid >> 5;
    let rr = (lane >> 2) as usize;
    let t_lane = lane & 3;
    let crow = (t_lane as usize) * 4;
    let cc2 = (t_lane as usize) * 2;
    let sfa_rr = (((lane & 1) << 3) | (lane >> 2)) as usize;
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let n_out = n_rows * 16;

    let mut t = t_lo;
    while t <= t_hi {
        let (tile_w, tile_sc, tile_out_slot, row0) = if t < KV_HALF_TILES {
            (wk, sk, ko_slot, t * 16)
        } else {
            (wv, sv, vo_slot, (t - KV_HALF_TILES) * 16)
        };

        let g0_chunk = t * KV_CHUNKS_PER_TILE;
        let c_lo = if s > g0_chunk { s - g0_chunk } else { 0 };
        let c_hi = if e < g0_chunk + KV_CHUNKS_PER_TILE {
            e - g0_chunk
        } else {
            KV_CHUNKS_PER_TILE
        };
        let bx_first = ((t * KV_CHUNKS_PER_TILE + 1) * active_ctas + total - 1) / total - 1;
        let bx_last = (((t + 1) * KV_CHUNKS_PER_TILE) * active_ctas - 1) / total;
        let tile_ctas = bx_last - bx_first + 1;
        let slice_id = cx.bx - bx_first;

        load_tile_scales_nc_v4(
            cx.tid, tile_sc, sh_sc_u8, row0, M_ROWS_KV, groups, c_lo, c_hi,
        );
        cx.sync_n(256);

        let r0 = row0 + rr;
        let r1 = r0 + 8;
        let ok0 = r0 < M_ROWS_KV;
        let ok1 = r1 < M_ROWS_KV;
        let w0_base = tile_w.add(r0 * kk + (t_lane as usize) * 16);
        let w1_base = tile_w.add(r1 * kk + (t_lane as usize) * 16);

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut d4 = 0.0f32;
        let mut d5 = 0.0f32;
        let mut d6 = 0.0f32;
        let mut d7 = 0.0f32;

        let mut c = c_lo + wy;
        if c < c_hi {
            let mut pw0 = if ok0 {
                nc_ldg_v4_u32(w0_base.add(c * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            let mut pw1 = if ok1 {
                nc_ldg_v4_u32(w1_base.add(c * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            while c < c_hi {
                let c_next = c + 8;
                let nw0 = if c_next < c_hi && ok0 {
                    nc_ldg_v4_u32(w0_base.add(c_next * 64) as *const u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };
                let nw1 = if c_next < c_hi && ok1 {
                    nc_ldg_v4_u32(w1_base.add(c_next * 64) as *const u32)
                } else {
                    (0u32, 0u32, 0u32, 0u32)
                };

                let (a0_0, a2_0, a0_1, a2_1) =
                    super::quad_transpose_4x4(pw0.0, pw0.1, pw0.2, pw0.3, t_lane);
                let (a1_0, a3_0, a1_1, a3_1) =
                    super::quad_transpose_4x4(pw1.0, pw1.1, pw1.2, pw1.3, t_lane);

                let g0 = c * 2;
                let sfa0 = (*sh_sc_u8.add(g0 * 16 + sfa_lo) as u32)
                    | ((*sh_sc_u8.add(g0 * 16 + sfa_hi) as u32) << 8);
                let (b0_0a, b1_0a, sfb0a) =
                    quant_b_8tok(cx, x_slot, 0, n_rows, g0 * 32, crow, kk, rr);
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0_0, a1_0, a2_0, a3_0, b0_0a, b1_0a, sfa0,
                    sfb0a,
                );
                let (b0_0b, b1_0b, sfb0b) =
                    quant_b_8tok(cx, x_slot, 8, n_rows, g0 * 32, crow, kk, rr);
                mma_m16n8k32_e4m3(
                    &mut d4, &mut d5, &mut d6, &mut d7, a0_0, a1_0, a2_0, a3_0, b0_0b, b1_0b, sfa0,
                    sfb0b,
                );

                let g1 = g0 + 1;
                let sfa1 = (*sh_sc_u8.add(g1 * 16 + sfa_lo) as u32)
                    | ((*sh_sc_u8.add(g1 * 16 + sfa_hi) as u32) << 8);
                let (b0_1a, b1_1a, sfb1a) =
                    quant_b_8tok(cx, x_slot, 0, n_rows, g1 * 32, crow, kk, rr);
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, a0_1, a1_1, a2_1, a3_1, b0_1a, b1_1a, sfa1,
                    sfb1a,
                );
                let (b0_1b, b1_1b, sfb1b) =
                    quant_b_8tok(cx, x_slot, 8, n_rows, g1 * 32, crow, kk, rr);
                mma_m16n8k32_e4m3(
                    &mut d4, &mut d5, &mut d6, &mut d7, a0_1, a1_1, a2_1, a3_1, b0_1b, b1_1b, sfa1,
                    sfb1b,
                );

                pw0 = nw0;
                pw1 = nw1;
                c = c_next;
            }
        }

        *sh_red.add((wy * 16 + cc2) * 16 + rr) = d0;
        *sh_red.add((wy * 16 + cc2 + 1) * 16 + rr) = d1;
        *sh_red.add((wy * 16 + cc2) * 16 + rr + 8) = d2;
        *sh_red.add((wy * 16 + cc2 + 1) * 16 + rr + 8) = d3;
        *sh_red.add((wy * 16 + 8 + cc2) * 16 + rr) = d4;
        *sh_red.add((wy * 16 + 8 + cc2 + 1) * 16 + rr) = d5;
        *sh_red.add((wy * 16 + 8 + cc2) * 16 + rr + 8) = d6;
        *sh_red.add((wy * 16 + 8 + cc2 + 1) * 16 + rr + 8) = d7;
        cx.sync_n(256);

        let mut sum = 0.0f32;
        if cx.tid < n_out {
            let tok = cx.tid >> 4;
            let r_in = cx.tid & 15;
            let mut widx = 0usize;
            while widx < 8 {
                sum += *sh_red.add((widx * 16 + tok) * 16 + r_in);
                widx += 1;
            }
        }

        if tile_ctas == 1 {
            if cx.tid < n_out {
                let tok = cx.tid >> 4;
                let r_in = cx.tid & 15;
                if row0 + r_in < M_ROWS_KV {
                    let out_row =
                        cx.ap_row::<f32>(tile_out_slot, tok as u32, (M_ROWS_KV * 4) as u64);
                    *out_row.add(row0 + r_in) = sum;
                }
            }
        } else {
            if cx.tid < n_out {
                *partials.add((t * KV_MAX_SPLITS + slice_id) * n_out + cx.tid) = sum;
            }
            cx.sync_n(256);
            if cx.tid == 0 {
                let old: u32;
                ptx_asm!(
                    "fence.acq_rel.gpu;\n\t\
                     atom.relaxed.gpu.global.add.u32 %0, [%1], 1;",
                    out("=r") old,
                    in("l") ctr.add(t * 16),
                    clobber("memory"),
                );
                *(sh_red as *mut u32) = if old == tile_ctas as u32 - 1 {
                    1u32
                } else {
                    0u32
                };
            }
            cx.sync_n(256);
            if *(sh_red as *const u32) != 0 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                if cx.tid < n_out {
                    let tok = cx.tid >> 4;
                    let r_in = cx.tid & 15;
                    let mut tot = 0.0f32;
                    let mut sl = 0usize;
                    while sl < tile_ctas {
                        tot += *partials.add((t * KV_MAX_SPLITS + sl) * n_out + cx.tid);
                        sl += 1;
                    }
                    if row0 + r_in < M_ROWS_KV {
                        let out_row =
                            cx.ap_row::<f32>(tile_out_slot, tok as u32, (M_ROWS_KV * 4) as u64);
                        *out_row.add(row0 + r_in) = tot;
                    }
                }
                if cx.tid == 0 {
                    ptx_asm!("st.global.u32 [%0], 0;", in("l") ctr.add(t * 16), clobber("memory"));
                }
            }
            cx.sync_n(256);
        }

        t += 1;
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // The QSA key/value projection exists only on the QSA layers.
    if (l + 1) % 4 != 0 {
        return;
    }
    let kw_p = cx.ap::<u64>(A_KW) as *const u64;
    let ks_p = cx.ap::<u64>(A_KS) as *const u64;
    let vw_p = cx.ap::<u64>(A_VW) as *const u64;
    let vs_p = cx.ap::<u64>(A_VS) as *const u64;
    if !cx.is_barrier_walk()
        && (kw_p.is_null() || ks_p.is_null() || vw_p.is_null() || vs_p.is_null())
    {
        ptx_asm!("trap;");
    }
    let kw = *kw_p.add(l as usize) as *const u8;
    let ks = *ks_p.add(l as usize) as *const u8;
    let vw = *vw_p.add(l as usize) as *const u8;
    let vs = *vs_p.add(l as usize) as *const u8;
    let x = cx.ap::<f32>(A_X) as *const f32;
    let ko = cx.ap::<f32>(A_KO);
    let vo = cx.ap::<f32>(A_VO);
    let n = cx.a64(A_N) as i32;
    let kk = cx.a64(A_K) as i32;
    let ksk = cx.a64(A_KSK) as i32;
    if !cx.is_barrier_walk()
        && (x.is_null() || ko.is_null() || vo.is_null() || n <= 0 || kk <= 0 || ksk <= 0)
    {
        ptx_asm!("trap;");
    }
    let wt_mxfp8 = !cx.is_barrier_walk()
        && *((cx.wt + ((l as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let k_mxfp8 = wt_mxfp8
        || ((ks as usize) > (kw as usize)
            && (ks as usize) - (kw as usize) == (n as usize) * (kk as usize));
    let v_mxfp8 = wt_mxfp8
        || ((vs as usize) > (vw as usize)
            && (vs as usize) - (vw as usize) == (n as usize) * (kk as usize));
    if k_mxfp8 && v_mxfp8 {
        if super::fused::MERGE_M23_LANDED {
            // `fused_st_qsa_q::run` already executed the unified 832-tile Q+K+V co-schedule
            // in this same barrier interval.
            return;
        }
        let partials = cx.ap::<f32>(A_PART);
        let ctr = cx.ap::<u32>(A_CTR);
        if !cx.is_barrier_walk()
            && (n != M_ROWS_KV as i32
                || kk != K_DIM_KV as i32
                || partials.is_null()
                || ctr.is_null()
                || (((kw as usize) | (ks as usize) | (vw as usize) | (vs as usize)) & 15) != 0)
        {
            ptx_asm!("trap;");
        }
        qsa_kv_mxfp8_decode_376(cx, kw, ks, ko, vw, vs, vo, x, partials, ctr);
        return;
    }

    if !cx.is_barrier_walk() {
        super::refuse_trap();
    }
}

// ══ PF11-QSA-PROJ · THE w-ROW PREFILL TWIN (`run_pre`, PRE_W = 16) ═══════════
// BRIEF-P1 §2.6 item 6, on window P_QSA_KV = 49 (BRIEF §2.4): base word
// 49*64 = 3136, disjoint from window 11 that `run` reads and below D_BASE = 64.
//
//   READLIST (this window's authority; word -> operand -> read site -> host
//   producer in crates/engine/src/fused_args_qsa.rs; 3140..3199 = zero_tail):
//     3136 PK_X     -> Batch::cur f32[PRE_W][2560] -> run_pre :683 -> put :2286
//     3137 PK_KO    -> Batch::kv  f32[PRE_W][512]  -> run_pre :684 -> put :2287
//     3138 PK_VO    -> Batch::vv  f32[PRE_W][512]  -> run_pre :685 -> put :2288
//     3139 PK_NROWS -> t1 - t0, 1..=PRE_W          -> run_pre :686 -> put :2289
//   Those four `cx.ap`/`cx.a64` reads are the WHOLE window: no `blob_pair`, and
//   no shape word either — m/k/ks are baked at :531-533, 0 new device bytes.
//   Weights come from the `wt` row the q sibling already reads (43/44 = qsa_k
//   and qsa_k_s, 45/46 = qsa_v and qsa_v_s), native_engine.rs:15702-15705.
//
// NO SPLIT-K FOLD, AND NO d_partials WORD IN THIS WINDOW (the packet's forced
// choice, answered with the CTA counts):
//   * `prompt_mma_split_k(512, 2560, _)` = min(ceil(376/16)=24, 1048576/(512*128)
//     =16, 2560/32=80) = 16 (prefill_dispatch.rs:283-293). MMA geometry at ks=16
//     is grid (512/64, 16/64.ceil, 16) = (8,1,16) = 128 CTAs, PLUS a fold stage
//     over m*t*ks = 512*16*16 = 131,072 partials per projection = 512 CTAs of 256
//     threads, x2 projections, +1 boundary, +1,048,576 B of read+write traffic
//     against d_partials (native_engine.rs:4298).
//   * ks=1 in the same geometry is 8 CTAs — 2.1 % of the 376 resident, 4 of 188
//     SMs touched, for that tile column.
//   * THIS twin is neither: it keeps `run`'s serialized in-warp K walk, widened
//     over tokens, at GRID = 128 virtual CTAs x 8 warps = 1024 (row,token-group)
//     warps for 512 rows x 16 tokens. 128 of 376 CTAs busy — 16x the occupancy of
//     the MMA ks=1 option, at zero partial bytes and zero extra boundaries.
//     Picked: ks=1-equivalent (no fold). The fold would buy parallelism we
//     already have and would cost one n_bound_prefill unit per QSA layer.
// The residual under-fill (248 idle CTAs during this interval) is reported as a
// FINDING, not papered over: it is the same 128-CTA shape the m=1 leg shipped
// with, and fixing it needs either a K split across CTAs (the fold) or a wider
// row group (more weight re-reads).
//
// MASKING LAW (BRIEF §2.3): identical to the q twin — all PRE_TOK rows fold for
// every t < 16 and both projections run in full; only the store is masked. The
// body touches NO shared memory (SH_F32 = 0, unchanged) and calls `stage_sync`
// ZERO times, exactly like `run`, so the two projections still share one
// interval and a 3-token tail chunk turns the epoch on the same odometer as a
// 16-token one.
//
// PARITY (§2.6 item 7): no requantisation, no re-association. Per (row, token)
// the K walk is `ksplit_slice`'s guard, its `base` lattice, its eight
// `sum += e2m1_val(nib)*scl*x[..]` steps in j order and ONE
// `warp::reduce_sum_f32`, and the slice axis accumulates ascending exactly as
// `gemv_reduce` does — so run_pre(t) is bit-identical to `run` handed x + t*K.
// The pin is this file's existing decode oracle (bind/qsa_kv.md, graded by
// PF21-ORACLE's same-x bit diff), NOT `oracle_prompt_mma`.
const PRE_BASE: usize = super::fused::P_QSA_KV as usize * super::fused::ARG_STRIDE;
/// 3136 — the PRE_W-row activation slab, f32[PRE_W][K].
const PK_X: usize = PRE_BASE + 0;
/// 3137 — k out, f32[PRE_W][M_ROWS_KV], token-major.
const PK_KO: usize = PRE_BASE + 1;
/// 3138 — v out, same shape.
const PK_VO: usize = PRE_BASE + 2;
/// 3139 — the real chunk length in 1..=PRE_W (tail mask).
const PK_NROWS: usize = PRE_BASE + 3;
/// Prefill / verify standalone MXFP8 Split-K scratch + counter slots.
const PK_PART: usize = PRE_BASE + 4; // 3140
const PK_CTR: usize = PRE_BASE + 5; // 3141
/// Wide-`W` pre-quantized activation & QSA Lightning Indexer projection slots (`WIDE_W_ABI_CONTRACT` §2.2).
const PK_X_E4M3: usize = PRE_BASE + 6; // 3142: *const u8 b.cur_e4m3 [W, 2560]
const PK_X_SC: usize = PRE_BASE + 7; // 3143: *const u8 b.cur_sc [W, 80]
const PK_IDX_QK_W_TAB: usize = PRE_BASE + 8; // 3144: *const u64 [12] qsa_index_qk [640, 2560]
const PK_IDX_QK_S_TAB: usize = PRE_BASE + 9; // 3145: *const u64 [12] qsa_index_qk_s [640, 80]
const PK_IDX_Q_RAW: usize = PRE_BASE + 10; // 3146: *mut f32 b.idx_q_raw [W, 512]
const PK_IDX_K_RAW: usize = PRE_BASE + 11; // 3147: *mut f32 b.idx_k_raw [W, 128]
const PRE_W_MAX: u32 = 2048;
const WIDE_BM: usize = 64;
const WIDE_BN: usize = 128;
const WIDE_BK: usize = 32;
const WIDE_NS: usize = 3;
const WIDE_A_BYTES: usize = WIDE_BM * WIDE_BK; // 2,048 B
const WIDE_B_BYTES: usize = WIDE_BN * WIDE_BK; // 4,096 B
const WIDE_SFA_BYTES: usize = 128;
const WIDE_SFB_BYTES: usize = 128;
const WIDE_STAGE_BYTES: usize = WIDE_A_BYTES + WIDE_B_BYTES + WIDE_SFA_BYTES + WIDE_SFB_BYTES; // 6,400 B
const WIDE_SMEM_WORDS: usize = (WIDE_NS * WIDE_STAGE_BYTES) / 4; // 4,800 words
const _: () = assert!(
    WIDE_SMEM_WORDS == 4800
        && WIDE_SMEM_WORDS <= super::fused::ARENA_WIRED_MAX
        && PK_X_E4M3 == 3142
        && PK_X_SC == 3143
        && PK_IDX_QK_W_TAB == 3144
        && PK_IDX_QK_S_TAB == 3145
        && PK_IDX_Q_RAW == 3146
        && PK_IDX_K_RAW == 3147,
    "WIDE_W_ABI_CONTRACT: QSA_KV wide MXFP8 TC slot & tile invariants"
);

/// 64 B (`2` consecutive `k=32` groups) chunk geometry for `64` K+V tiles (`32 K + 32 V`).
const KV_CHUNKS_PER_TILE: usize = 40;
const KV_HALF_TILES: usize = M_ROWS_KV / 16; // 32
const KV_TOTAL_TILES: usize = 2 * KV_HALF_TILES; // 64
const KV_MAX_SPLITS: usize = 7; // ceil(40 * 376 / 2560) + 1 = 7

/// MXFP8 SMEM arena layout (0-based inside the disjoint S_QSA_KV / P_QSA_KV interval):
const SH_MX_X: usize = 0;
const SH_MX_XS: usize = 640;
const SH_MX_SC_DEC: usize = 660;
const SH_MX_RED_DEC: usize = 980;
const SH_MX_DEC_WORDS: usize = SH_MX_RED_DEC + 8 * 16; // 1,108 words

const SH_MX_SC_PRE: usize = 0;
const SH_MX_RED_PRE: usize = 320;
const SH_MX_PRE8_WORDS: usize = SH_MX_RED_PRE + 8 * 8 * 16; // 1,344 words
const SH_MX_PRE16_WORDS: usize = SH_MX_RED_PRE + 8 * 16 * 16; // 2,368 words

const _: () = assert!(
    A_PART == 714
        && A_CTR == 715
        && PK_PART == 3140
        && PK_CTR == 3141
        && K_DIM_KV % 64 == 0
        && (K_DIM_KV / 32) % 16 == 0
        && M_ROWS_KV % 16 == 0,
    "p3_08: QSA_KV MXFP8 slots & 16 B nc.v4 alignment contract"
);
const _: () = assert!(
    SH_MX_DEC_WORDS <= super::fused::ARENA_W_QSA_KV.1
        && SH_MX_PRE8_WORDS <= super::fused::ARENA_W_QSA_KV.1
        && SH_MX_PRE16_WORDS <= super::fused::ARENA_W_QSA_KV.1
        && super::fused::ARENA_W_QSA_KV.0 == 0
        && super::fused::ARENA_W_QSA_KV.1 <= super::fused::ARENA_WIRED_MAX,
    "p3_08: QSA_KV MXFP8 SMEM footprint must fit ARENA_W_QSA_KV (2,368 words <= ARENA_WIRED_MAX)"
);

/// PF01's frozen width (BRIEF §2.3); pinned by G1-K below.
const PRE_W: u32 = super::fused::PRE_W;
/// The whole 256-thread CTA works: warps 0..3 take token group 0, warps 4..7
/// token group 1, both over the same four weight rows. `run` retires warps 4..7
/// at `cx.tid >= BLOCK` (:393); the twin spends them on the width instead.
pub const PRE_BLOCK: usize = 256;
const PRE_BDY: u32 = (PRE_BLOCK / 32) as u32;
/// Weight rows per virtual CTA, unchanged from m=1 (GRID.0 = m.div_ceil(4)).
const PRE_ROWS: u32 = 4;
/// Token rows one warp folds: 16 / (8/4) = 8.
const PRE_TOK: usize = PRE_W as usize / (PRE_BDY / PRE_ROWS) as usize;
/// Shapes the twin BAKES (the m=1 leg reads 711/712/713 off the blob; the prefill
/// leg has no such word, precisely so no blob scalar can disagree and silently
/// drop the interval — the WE-F1 condition-3 class this file documents at :425).
const M_ROWS_KV: usize = 512;
const K_DIM_KV: usize = 2560;
const KS_KV: usize = 20;
/// One activation row's footprint in the widened slab (10,240 B).
const PRE_X_ROW_BYTES: usize = K_DIM_KV * 4;
/// `u64` words per layer in the host wt row, and the k/v weight+scale words.
const WT_STRIDE: usize = 84;
const WT_K: usize = 43;
const WT_K_S: usize = 44;
const WT_V: usize = 45;
const WT_V_S: usize = 46;
const WT_TRUNK_MXFP8: usize = 83;

// ── TILE EXACTNESS AT 16 ROWS (this file's sibling of the q twin's G1-P) ─────
// Same three obligations: no shortfall (a gap drops the tail of a 32,768-word
// per-projection interval instead of a 2,048-word one), no overlap (at w=16 a
// mis-partitioned token group double-writes d_kv non-deterministically, a
// failure mode m=1 cannot have), and the token stride must be a bijection onto
// [0, PRE_W*M_ROWS_KV).
const _: () = assert!(
    PRE_W == 16 && GRID.0 * PRE_ROWS == M_ROWS_KV as u32,
    "PF11 G1-K(a): 128 CTAs * 4 rows must tile the 512-row k/v weight axis exactly \
     before any width is applied, and the twin is priced at PRE_W = 16"
);
const _: () = assert!(
    (GRID.0 as usize) * (GRID.1 as usize) * (PRE_ROWS as usize) * (PRE_W as usize)
        == M_ROWS_KV as usize * PRE_W as usize
        && M_ROWS_KV as usize * PRE_W as usize == 8192,
    "PF11 G1-K(a): the pair count must cover the WHOLE 8192-word widened k (and v) \
     interval; a shortfall drops its tail interval silently"
);
const _: () = assert!(
    (PRE_BDY as usize) * PRE_TOK == (PRE_ROWS as usize) * (PRE_W as usize)
        && PRE_TOK * (PRE_BDY / PRE_ROWS) as usize == PRE_W as usize,
    "PF11 G1-K(b,c): 8 warps x 8 tokens == 4 rows x 16 tokens, one warp per pair, and \
     the two token groups must partition [0,16) exactly"
);
const _: () = assert!(
    K_DIM_KV % KS_KV == 0 && K_DIM_KV / KS_KV == 128 && KS_KV == 20,
    "PF11 G1-K(d): the serialized slice walk must still tile K exactly (kb = 128, no \
     remainder) — the same pin fused_args_qsa.rs:242 carries from the host side"
);
const _: () = assert!(
    PRE_X_ROW_BYTES == 10_240 && PRE_X_ROW_BYTES % 16 == 0 && PRE_X_ROW_BYTES % 8 == 0,
    "PF11: one activation row (2560 f32 = 10,240 B) must be a whole number of 16 B \
     requests, or re-basing x by t*K breaks the ld_x_v4 alignment proof at :272"
);
const _: () = assert!(
    PK_NROWS < PRE_BASE + super::fused::ARG_STRIDE
        && WT_K + 3 == WT_V_S
        && WT_STRIDE == 84
        && GRID.0 * GRID.1 <= FUSED_CTAS as u32 * 8,
    "PF11: the mask word stays inside window P_QSA_KV, the four wt words stay \
     consecutive, and the k/v replay stays a bounded virtual grid"
);

/// Token rows one warp folds on the `VERIFY_W = 8` path: 8 / (8/4) = 4.
const VERIFY_TOK: usize = super::fused::VERIFY_W as usize / (PRE_BDY / PRE_ROWS) as usize;
const _: () = assert!(
    super::fused::VERIFY_W == 8
        && VERIFY_TOK == 4
        && (PRE_BDY as usize) * VERIFY_TOK
            == (PRE_ROWS as usize) * (super::fused::VERIFY_W as usize)
        && VERIFY_TOK * (PRE_BDY / PRE_ROWS) as usize == super::fused::VERIFY_W as usize,
    "VERIFY_W = 8 must partition evenly into 2 warp groups x 4 tokens/warp"
);


/// w-row prefill twin of `run`. Accepts `1..=PRE_W_MAX` (`2048`), ONE boundary (the
/// lead's `stage_sync` after this call). When `MERGE_M23_LANDED == true` on MXFP8,
/// `fused_st_qsa_q::run_pre_w` already projected `Q + K + V + Indexer_QK`.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_w(cx, l, PRE_W_MAX);
}

/// Parameterized-width trunk twin of `run_pre`: `width` in `1..=PRE_W_MAX` (`VERIFY_W=8`,
/// `PRE_W=16`, batched `M<=16`, or `PRE_W_MAX=2048`).
#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    if (l + 1) % 4 != 0 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    // Weights straight off the published wt row (native_engine.rs:15702-15705):
    // no layer table, so no dependency on the 704..707 fills this window's
    // m=1 sibling needs.
    let wk = *((cx.wt + ((l as usize * WT_STRIDE + WT_K) * 8) as u64) as *const u64) as *const u8;
    let sk = *((cx.wt + ((l as usize * WT_STRIDE + WT_K_S) * 8) as u64) as *const u64) as *const u8;
    let wv = *((cx.wt + ((l as usize * WT_STRIDE + WT_V) * 8) as u64) as *const u64) as *const u8;
    let sv = *((cx.wt + ((l as usize * WT_STRIDE + WT_V_S) * 8) as u64) as *const u64) as *const u8;
    let x = cx.ap::<f32>(PK_X);
    let ko = cx.ap::<f32>(PK_KO);
    let vo = cx.ap::<f32>(PK_VO);
    let n_rows = cx.a64(PK_NROWS) as usize;
    if width == 0
        || width > PRE_W_MAX
        || wk.is_null()
        || sk.is_null()
        || wv.is_null()
        || sv.is_null()
        || x.is_null()
        || ko.is_null()
        || vo.is_null()
        || n_rows == 0
        || n_rows > width as usize
    {
        ptx_asm!("trap;");
    }
    let wt_mxfp8 =
        *((cx.wt + ((l as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let k_mxfp8 = wt_mxfp8
        || ((sk as usize) > (wk as usize) && (sk as usize) - (wk as usize) == M_ROWS_KV * K_DIM_KV);
    let v_mxfp8 = wt_mxfp8
        || ((sv as usize) > (wv as usize) && (sv as usize) - (wv as usize) == M_ROWS_KV * K_DIM_KV);
    if k_mxfp8 && v_mxfp8 {
        if super::fused::MERGE_M23_LANDED {
            // `fused_st_qsa_q::run_pre_w` already executed the unified Q+K+V(+Idx_QK) co-schedule.
            return;
        }
        if width != super::fused::VERIFY_W && n_rows > 16 {
            super::refuse_trap();
        }
        let partials = cx.ap::<f32>(PK_PART);
        let ctr = cx.ap::<u32>(PK_CTR);
        if partials.is_null()
            || ctr.is_null()
            || (((wk as usize) | (sk as usize) | (wv as usize) | (sv as usize)) & 15) != 0
        {
            ptx_asm!("trap;");
        }
        if n_rows <= 8 {
            qsa_kv_mxfp8_pre_376_n8(
                cx, wk, sk, wv, sv, PK_X, PK_KO, PK_VO, n_rows, partials, ctr,
            );
        } else {
            qsa_kv_mxfp8_pre_376_n16(
                cx, wk, sk, wv, sv, PK_X, PK_KO, PK_VO, n_rows, partials, ctr,
            );
        }
        return;
    }

    super::refuse_trap();
}
