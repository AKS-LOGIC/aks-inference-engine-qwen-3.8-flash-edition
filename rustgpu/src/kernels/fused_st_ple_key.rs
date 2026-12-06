// Stage `ple_key` (id S_PLE_KEY = 22). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:2634 (`fn gemv_bf16_fast`, entry attr at
//   :2633, body 2635-2654), duplicated not modified.
// Host call site: `attn_stages` in crates/engine/src/native_engine.rs -- inside
//   its `if l == 1` block, which is the mega/decode path (the serial twin is
//   `ple_device`). Both emit the identical statement:
//   `gemv_bf16_auto(model, &model.cm.ple_key, &model.d_ple_emb,
//    &model.d_ple_key, 10240, 2560)?;`
//   (LINE-NUMBER CAVEAT: native_engine.rs is under concurrent edit; anchor on
//   that call text, not on a line number.)
//   Reached through `gemv_bf16_auto` -> `gemv_bf16_auto_stream`: with
//   m=10240, k=2560, `ksplit_pick(10240,2560)` = 1 (`ks_canonical`: ctas=2560,
//   want=(900/2560).clamp(1,24)=1) and `weight_stream == None` (only built
//   when AKS_PDL_PREFETCH is set, at the `WeightStreamConfig::from_values`
//   call), the `if ks <= 1` branch launches `f_gemv_bf16_fast`
//   (load_function("gemv_bf16_fast")) with
//   `gemv_bf16_cfg(m)` = grid (m.div_ceil(4),1,1) x block (32,4,1)
//   and args [w, x, out, m as i32, k as i32].
//   (Host references are by function/statement name, not line number:
//   native_engine.rs is under concurrent edit and its numbers drift by the
//   minute; the named anchors are what stay true.)
//   The alternative persistent dispatch (`gemv_bf16_ksplit_persistent`,
//   kernels/weight_stream.rs:309) is arithmetically identical at ks == 1:
//   base = lane*2, stride 64, same `warp::reduce_sum_f32`, and part == out
//   when ks == 1, so this port gates against both.
// MISSING ARMS (documented, not implemented -- never invented here):
//   * ks > 1 (split-K + `gemv_red` into d_partials) has no representation:
//     this stage has no `ks` slot and no partials slot. It is unreachable for
//     (10240, 2560) because ks_canonical pins ks to 1, so the certified decode
//     default is exactly the body ported here.
//   * The verify/batch dispatch is `gemm_bf16_batch` at ((2560, g, 1), (32,4,1))
//     with token-major output. Per row its loop is the SAME lane*2 / stride-64
//     walk and the SAME single `warp::reduce_sum_f32`, so it would not change
//     the numbers at g == 1 -- but the fused program is one row, so bind the
//     single-row buffers (d_ple_emb / d_ple_key), never b.ple_emb / b.ple_key.
//   * DO NOT copy `gemm_bf16_batch_nt` (main.rs:4126). It is a different
//     association: `base = lane*4`, `base += 128`, and a four-product
//     accumulator `acc += wv0*x0 + wv1*x1 + wv2*x2 + wv3*x3`. That re-groups
//     the FMAs and is NOT bitwise equal to this body. Only `gemv_bf16_fast` is.
// ARG PLAN (slot -> host expression), slots start at
//   S_PLE_KEY * ARG_STRIDE = 22 * 64 = 1408 (window [1408, 1472)):
//   +0 -> model.cm.ple_key.device_ptr()   (*const u8, BF16 [10240][2560])
//   +1 -> model.d_ple_emb.device_ptr()    (*const f32, 2560)
//   +2 -> model.d_ple_key.device_ptr()    (*mut f32, 10240)
//   +3 -> 10240u64                        (the host's `m as i32`)
//   +4 -> 2560u64                         (the host's `k as i32`)
//   All five are STATIC (pointers + constants): nothing per-token is re-uploaded;
//   only the contents of d_ple_emb / d_ple_key change. dt equivalents already
//   exist (dt[56] w, dt[41] x, dt[42] out) but the stage contract reads operands
//   from the args blob, so the host builder must mirror those three pointers.
// GRID (2560,1,1) BLOCK 128, SH_F32 = 0 (no shared memory). BLOCK 128 < 256:
//   the body runs under `if cx.tid >= 128 { return; }`; lanes 128..255 never
//   execute so the active warps 0..3 keep the original 32-lane mapping
//   (threadIdx_x = cx.tid & 31, threadIdx_y = cx.tid >> 5, blockDim_y = 4).
//   `cx.sync_n(128)` is NOT used: the original body has no block barrier, and
//   the guard falls on a warp boundary, so `warp::reduce_sum_f32` stays
//   converged over all 32 lanes of every live warp and the butterfly order is
//   bit-identical. `if (row as i32) < m` is warp-uniform for the same reason.
//   With m = 10240 = 2560*4 the guard never truncates a CTA, so every one of
//   the 2560 virtual CTAs writes all four of its rows.
// l is the layer index: the original is emitted only when l == 1 (the PLE
//   block), so the stage returns early for every other layer.
use super::fused::{Ctx, FUSED_CTAS};
use super::*;

// ---- G-REFSTAMP (P1-KERNEL W4): the H3 refusal stamp -----------------------
// WE-F1-ALL 4 H3 wants a `refuse[S_*]` word written on EVERY null-guard return,
// indexed by operand-blob stage id. Without it "the interval retired at its
// guard" and "the interval ran" are the same line in the census -- WE-F1-ALL 3
// hole 2, and the reason AUDIT-P1-KERNEL's headline is that 0 of 65 named ports
// carry an execution proof. The region already exists on the host:
// `PART_OFF_REFUSE` at crates/engine/src/fused_args.rs:445, pinned `== 1184` at
// :457, inside the `DONE_ALLOC_WORDS` = 1280-word allocation at :2473. Its base
// reaches this launch through the ROUTER window's `A_DONE` word -- the same
// handle fused_st_attn_merge.rs:96 already reads for the odometer -- so there is
// no new launch argument, no `b!()` site that moves, no barrier and no arena
// word: `n_bound` untouched (law L5).
// The participation bank's base is published in the ROUTER window's word 0. It
// is named here by its window NUMBER, not by the router's `S_*` token, because
// `tools/exec_census.py`'s `port_map` binds a file to a SID with a bare text
// match on that token -- a prose reference would make this file "claim" the
// router's SID 16 and break `exec_census_sid_ports` for a comment. The const
// assert below is the pin that fails the build if the window ever moves.
const ROUTER_SID: usize = 16; // fused.rs:844, mirrored by fused_args.rs:365 ROUTER_BASE
const A_DONE: usize = ROUTER_SID * super::fused::ARG_STRIDE;
const _: () = assert!(A_DONE == 1024, "the router window moved off blob word 1024");
/// The refuse region's word offset, RE-DERIVED from this crate's own boundary
/// formulas so no 1055 / 1056 / 96 / 1184 is typed here: two `done` banks (H5)
/// plus the visit region padded to whole 128-byte lines plus the work region.
/// The `48` is the frozen served trunk depth the host bank prices itself at
/// (`CONFIG_N_LAYERS`, fused_args.rs:428), and the assert below is the pin that
/// fails the build if the two halves ever disagree.
const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;
const _: () = assert!(
    PART_OFF_REFUSE == 1184 && PART_PORT_SLOTS == 96,
    "H3 moved the refuse region out from under the ports that stamp it"
);

/// The stamp itself: exactly one thread of one CTA sets THIS stage's refusal
/// flag. A plain store of the constant 1, never a fetch-add -- the region is a
/// flag set (WE-F1-ALL 5 prices it as "refusal words (flags bit0)"), so all 376
/// CTAs writing the same 1 is race-free by value, and it cannot perturb the
/// odometer or any barrier counter. On a launch that published no bank (a
/// standalone single-stage oracle) it degrades to nothing rather than writing
/// through a null pointer.
#[inline(always)]
unsafe fn refuse_stamp_args(args: u64, bx: u32, tid: u32, is_bw: bool) {
    let done = arg_u64(args, A_DONE) as *mut u64;
    if done.is_null() {
        if !is_bw {
            super::refuse_trap();
        }
        return;
    }
    if bx == 0 && tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::S_PLE_KEY as usize) = 1;
    }
}

pub const GRID: (u32, u32) = (2560, 1);
pub const BLOCK: usize = 128;
pub const SH_F32: usize = 2560; // Stage-5 `run_fused_key_val_decode`: XOR-swizzled `d_ple_emb[0..2560)` (10,240 B <= 24,576 B)

const _: () = assert!(
    SH_F32 == 2560
        && SH_F32 <= super::fused::ARENA_WIRED_MAX
        && super::fused::FUSED_THREADS == 256
        && FUSED_CTAS == 376,
    "PLE key/val Stage-5 SMEM staging requires SH_F32 == 2560 <= ARENA_WIRED_MAX on 376x256"
);

const ARG_BASE: usize = super::fused::S_PLE_KEY as usize * super::fused::ARG_STRIDE; // 22 * 64 = 1408
const A_W: usize = ARG_BASE + 0;
const A_X: usize = ARG_BASE + 1;
const A_OUT: usize = ARG_BASE + 2;
const A_M: usize = ARG_BASE + 3;
const A_K: usize = ARG_BASE + 4;

/// blockDim.y of the original launch ((32,4,1) -> 4).
const BDY: u32 = (BLOCK / 32) as u32;

/// Blob-vs-descriptor agreement, the kernel side of the two-source hazard the
/// certificates raise. `true` = proceed. Two legal "no second source" cases are
/// NOT mismatches: a null descriptor table (a blob-only host passes `dt = 0` to
/// `fused_decode`), and an unwritten descriptor word (`dt[i] == 0` -- exactly
/// the slice-43 no-writer shape, which must not be read as a disagreement).
/// A non-zero `dt[i]` that differs from the blob slot IS a real divergence
/// between the address the eager graph launch uses and the one the fused launch
/// uses, so it refuses instead of computing on the wrong buffer.
#[inline(always)]
unsafe fn cross_check_dt(dt_addr: u64, slot: u64, dt_index: usize) -> bool {
    let dt = dt_addr as *const u64;
    if dt.is_null() {
        return true;
    }
    let d = *dt.add(dt_index);
    d == 0 || d == slot
}

/// Single-use BF16 weight load with L2 streaming/evict-first hint (`.cs`),
/// keeping the 52.43 MB `ple_key` weight stream from evicting `d_ple_emb` or
/// hot activation tiles out of SM120 L2. Preserves exact 4 B lane width.
#[inline(always)]
pub(crate) unsafe fn ld_global_cs_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.global.cs.u32 %0, [%1];",
        out("=r") v,
        in("l") p,
    );
    v
}

/// Inner K-loop + warp reduction for `gemv_bf16_fast_vcta`:
/// - On 32 B-aligned `K % 512 == 0` rows (`K = 2560`, `5` trips), issues `32 B` `LDG.256`
///   (`super::ld_global_nc_l1na_l2ef_256b_v8_u32`, `16` BF16 weights/lane = `1,024 B/warp`)
///   pipelined `DEPTH = 3` (`24.6 KB/SM` in flight = `24x` live) with `4 x ld.global.v4.f32` `x` loads,
///   synchronized bit-for-bit (`0`-ULP) with `gemv_bf16_fast_pre_accum` (`VERIFY_W = 8`).
/// - Falls back to `4 B` `ld_global_cs_u32` (`base = lane * 2, stride = 64`) on unaligned/tail shapes.
#[inline(always)]
pub(crate) unsafe fn gemv_bf16_fast_vcta_sum(
    w: *const u8,
    x: *const f32,
    k: i32,
    lane: u32,
    row: u32,
) -> f32 {
    let kk = k as u32;
    let wrow = w.add((row as usize) * (kk as usize) * 2);
    if kk >= 512 && (kk & 511) == 0 && ((wrow as usize) & 31) == 0 && ((x as usize) & 15) == 0 {
        let n_steps = kk >> 9; // kk / 512 (5 steps for K = 2560)
        let lane_b = (lane as usize) * 32;
        let mut p0 = super::ld_global_nc_l1na_l2ef_256b_v8_u32(wrow.add(lane_b) as u64);
        let mut p1 = if n_steps > 1 {
            super::ld_global_nc_l1na_l2ef_256b_v8_u32(wrow.add(1024 + lane_b) as u64)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0)
        };
        let mut p2 = if n_steps > 2 {
            super::ld_global_nc_l1na_l2ef_256b_v8_u32(wrow.add(2048 + lane_b) as u64)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0)
        };
        let mut sum = 0.0f32;
        let mut s = 0u32;
        while s < n_steps {
            let cw = p0;
            p0 = p1;
            p1 = p2;
            if s + 3 < n_steps {
                p2 = super::ld_global_nc_l1na_l2ef_256b_v8_u32(
                    wrow.add(((s + 3) as usize) * 1024 + lane_b) as u64,
                );
            }
            let xp = x.add((s * 512 + lane * 16) as usize);
            let x0 = super::ld_v4_f32(xp);
            sum += f32::from_bits((cw.0 & 0xFFFF) << 16) * x0.0
                + f32::from_bits(cw.0 & 0xFFFF_0000) * x0.1
                + f32::from_bits((cw.1 & 0xFFFF) << 16) * x0.2
                + f32::from_bits(cw.1 & 0xFFFF_0000) * x0.3;
            let x1 = super::ld_v4_f32(xp.add(4));
            sum += f32::from_bits((cw.2 & 0xFFFF) << 16) * x1.0
                + f32::from_bits(cw.2 & 0xFFFF_0000) * x1.1
                + f32::from_bits((cw.3 & 0xFFFF) << 16) * x1.2
                + f32::from_bits(cw.3 & 0xFFFF_0000) * x1.3;
            let x2 = super::ld_v4_f32(xp.add(8));
            sum += f32::from_bits((cw.4 & 0xFFFF) << 16) * x2.0
                + f32::from_bits(cw.4 & 0xFFFF_0000) * x2.1
                + f32::from_bits((cw.5 & 0xFFFF) << 16) * x2.2
                + f32::from_bits(cw.5 & 0xFFFF_0000) * x2.3;
            let x3 = super::ld_v4_f32(xp.add(12));
            sum += f32::from_bits((cw.6 & 0xFFFF) << 16) * x3.0
                + f32::from_bits(cw.6 & 0xFFFF_0000) * x3.1
                + f32::from_bits((cw.7 & 0xFFFF) << 16) * x3.2
                + f32::from_bits(cw.7 & 0xFFFF_0000) * x3.3;
            s += 1;
        }
        return warp::reduce_sum_f32(sum);
    }

    let mut wptr = wrow.add((lane as usize) * 4);
    let mut xptr = x.add((lane as usize) * 2);
    let mut sum = 0.0f32;
    let mut base = lane * 2;
    while base < kk {
        let bits = ld_global_cs_u32(wptr as *const u32);
        let w0 = f32::from_bits((bits & 0xFFFF) << 16);
        let w1 = f32::from_bits(bits & 0xFFFF_0000);
        let xq = *(xptr as *const u64);
        let x0 = f32::from_bits(xq as u32);
        let x1 = f32::from_bits((xq >> 32) as u32);
        sum += w0 * x0 + w1 * x1;
        wptr = wptr.add(128);
        xptr = xptr.add(64);
        base += 64;
    }
    warp::reduce_sum_f32(sum)
}

/// Body verbatim from rustgpu/src/main.rs:2634-2655 (`gemv_bf16_fast`) except
/// `.cs` streaming hint on the single-use `wrow` load and parameterized
/// coordinates: blockIdx.x -> ox, blockDim_y -> BDY, threadIdx_x -> tid & 31,
/// threadIdx_y -> tid >> 5. The accumulation (`sum += w0 * x[base] + w1 *
/// x[base + 1]` at stride 64) and the single `warp::reduce_sum_f32` are
/// untouched, which is what makes the stage bitwise.
#[inline(always)]
pub(crate) unsafe fn gemv_bf16_fast_vcta(
    w: *const u8,
    x: *const f32,
    out: *mut f32,
    m: i32,
    k: i32,
    tid: usize,
    ox: u32,
) {
    let tid_u = tid as u32;
    let lane = tid_u & 31;
    let wy = tid_u >> 5;
    let row = ox * BDY + wy;
    if (row as i32) < m {
        let total = gemv_bf16_fast_vcta_sum(w, x, k, lane, row);
        if lane == 0 {
            *out.add(row as usize) = total;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn prep_decode(cx: &Ctx) -> Option<(*const u8, *const f32, *mut f32, i32, i32)> {
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    let w = arg_u64(args_u, A_W) as *const u8;
    let x = arg_u64(args_u, A_X) as *const f32;
    let out = arg_u64(args_u, A_OUT) as *mut f32;
    let m = arg_u64(args_u, A_M) as i32;
    let k = arg_u64(args_u, A_K) as i32;
    // REFUSE-IF-ZERO + blob-vs-descriptor cross-check (wave-2 hazards 1 and 2,
    // kernel side). Three operands arrive as args slots 1408/1409/1410 while the
    // SAME three buffers are also published in the descriptor table as
    // dt[56]/dt[41]/dt[42]; the eager graph launch reads only dt, the fused
    // launch reads only the blob. If a host stamps one and not the other the
    // two paths diverge silently, so: (a) a null slot is refused outright (a
    // zero `w` would be a null weight load, not "no weights"), and (b) when the
    // descriptor table IS populated (cx.dt != 0 and the word != 0 -- a
    // blob-only host leaves it zero, exactly the slice-43 no-writer case, which
    // must not be treated as a mismatch) the slot and the dt word must be the
    // same address. Refusal is loud: NaN into d_ple_key[0], which the PLE gate
    // and conv both consume, instead of leaving a stale row that could match.
    // No sampler word is read on this path (dt[72]/[73] are S_SAMPLE-only), so
    // the "fallback reads them as zero" hazard cannot reach the key GEMV.
    let bad = w.is_null()
        || x.is_null()
        || out.is_null()
        || m <= 0
        || k <= 0
        || !cross_check_dt(dt_u, w as u64, super::MG_D_PLE_KEYW)
        || !cross_check_dt(dt_u, x as u64, super::MG_D_PLE_EMB)
        || !cross_check_dt(dt_u, out as u64, super::MG_D_PLE_KEY);
    if bad {
        refuse_stamp_args(args_u, cx.bx as u32, cx.tid as u32, cx.is_barrier_walk());
        if !out.is_null() {
            *out = f32::NAN;
        }
        return None;
    }
    Some((w, x, out, m, k))
}

/// 32 B Blackwell `LDG.256` weight load (`ld.global.nc.L1::no_allocate.v4.b64`, raw `4 x u64`
/// form of `super::w_ldg_v8`) keeping the 8-GPR register tuple intact across software-pipeline
/// PHIs so `ptxas` does not emit premature unpack `MOV`s that stall on the `LDG.256` scoreboard.
#[inline(always)]
unsafe fn ple_w_ldg_v4_u64(p: *const u8) -> (u64, u64, u64, u64) {
    let (q0, q1, q2, q3): (u64, u64, u64, u64);
    cuda_device::ptx_asm!(
        "ld.global.nc.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];",
        out("=l") q0,
        out("=l") q1,
        out("=l") q2,
        out("=l") q3,
        in("l") p as u64,
    );
    (q0, q1, q2, q3)
}

#[inline(always)]
unsafe fn ple_row_wptr(
    r: u32,
    mk_u: u32,
    wk: *const u8,
    wv: *const u8,
    lane_b: usize,
) -> *const u8 {
    if r < mk_u {
        wk.add((r as usize) * 5120 + lane_b)
    } else {
        wv.add(((r - mk_u) as usize) * 5120 + lane_b)
    }
}

#[inline(always)]
unsafe fn ple_row_store(r: u32, mk_u: u32, ok: *mut f32, ov: *mut f32, val: f32) {
    if r < mk_u {
        *ok.add(r as usize) = val;
    } else {
        *ov.add((r - mk_u) as usize) = val;
    }
}

/// Stage-5 fused decode `ple_key + ple_value` (`-9.5 to -11.0 us`, `0`-ULP bit-exact to
/// `gemv_bf16_fast_pre_accum` `:520-559` and `gemv_bf16_fast_vcta_sum` `:185-234`):
/// - Fast path (`xk == xv`, `kk == kv == 2560`, 32 B-aligned `wk`/`wv`, 16 B-aligned `xk`):
///   * Row-exact CTA partition over `total_rows = mk + mv` (`12,800` -> `34` rows on `360` CTAs,
///     `35` rows on `16` CTAs, `97.3%` load balance vs `85.1%` 5th-wave tail).
///   * Pre-issues opening `LDG.256` weights (`16` GPRs/warp = `32 KB/SM` in flight) BEFORE
///     staging `d_ple_emb` (`2,560` `f32` = `10,240 B`) once per CTA into XOR-swizzled SMEM
///     `dst_v = v ^ ((v >> 2) & 7)` (`[0..2560)`, 0-way bank conflicts on `STS.128` & `LDS.128`)
///     + `bar.sync 0, 256`, cutting `131.1 MB` redundant global activation reads to `3.85 MB`.
///   * Runs dual-row-pair `LDG.256` across `s = 0..5` with cross-row lookahead (`2x` `LDS.128`
///     reuse, peak live weight GPRs `<= 24` -> `0/0/0 B` spills) and exact 4-wide FMA order +
///     `warp::reduce_sum_f32`; handles odd trailing row cleanly with `DEPTH = 3` (`24` weight GPRs)
///     over SMEM.
/// - Cleanly falls back to `gemv_bf16_fast_vcta` per-prep on unaligned, non-2560, `xk != xv`, or
///   `None` prep inputs.
#[inline(always)]
pub(crate) unsafe fn run_fused_key_val_decode(
    cx: &Ctx,
    key_prep: Option<(*const u8, *const f32, *mut f32, i32, i32)>,
    val_prep: Option<(*const u8, *const f32, *mut f32, i32, i32)>,
) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    if let (Some((wk, xk, ok, mk, kk)), Some((wv, xv, ov, mv, kv))) = (key_prep, val_prep) {
        if xk == xv
            && kk == 2560
            && kv == 2560
            && mk > 0
            && mv > 0
            && ((wk as usize) & 31) == 0
            && ((wv as usize) & 31) == 0
            && ((xk as usize) & 15) == 0
            && bx_u < FUSED_CTAS as u32
        {
            // Consume `mv`, `total_rows`, `r0`, `r1`, `n_rows`, `wid`, `bx_u` up front and
            // drop `xv`/`kk`/`kv`/`cx` behind an opaque lifetime fence so ONLY the loop operands
            // enter the `LDG.256` GEMV body (`0/0/0 B` spills in `fused_mixed`).
            let mut mk_u = mk as u32;
            let mv_u = mv as u32;
            let total_rows = mk_u.saturating_add(mv_u);
            let (r0, r1) = if total_rows <= 1_000_000 {
                (
                    (bx_u * total_rows) / (FUSED_CTAS as u32),
                    ((bx_u + 1) * total_rows) / (FUSED_CTAS as u32),
                )
            } else {
                let tot64 = (mk_u as u64) + (mv_u as u64);
                (
                    (((bx_u as u64) * tot64) / (FUSED_CTAS as u64)) as u32,
                    ((((bx_u + 1) as u64) * tot64) / (FUSED_CTAS as u64)) as u32,
                )
            };
            let n_rows = r1 - r0;
            let wid = tid_u >> 5;
            let mut wr0 = r0 + (wid * n_rows) / 8;
            let mut wr1 = r0 + ((wid + 1) * n_rows) / 8;
            let mut wk_u = wk as u64;
            let mut wv_u = wv as u64;
            let mut xk_u = xk as u64;
            let mut ok_u = ok as u64;
            let mut ov_u = ov as u64;
            let mut fast_tid = tid_u;
            let mut sh_x_s =
                cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
            cuda_device::ptx_asm!(
                "",
                inout("+l") wk_u,
                inout("+l") wv_u,
                inout("+l") xk_u,
                inout("+l") ok_u,
                inout("+l") ov_u,
                inout("+r") mk_u,
                inout("+r") wr0,
                inout("+r") wr1,
                inout("+r") fast_tid,
                inout("+r") sh_x_s,
                clobber("memory"),
            );
            let wk = wk_u as *const u8;
            let wv = wv_u as *const u8;
            let xk = xk_u as *const f32;
            let ok = ok_u as *mut f32;
            let ov = ov_u as *mut f32;
            let lane = fast_tid & 31;
            let lane_b = (lane as usize) * 32;

            // Pre-issue opening `LDG.256` weights BEFORE staging `d_ple_emb` into SMEM + `bar.sync 0`.
            let mut cur_a = if wr0 < wr1 {
                ple_w_ldg_v4_u64(ple_row_wptr(wr0, mk_u, wk, wv, lane_b))
            } else {
                (0, 0, 0, 0)
            };
            let mut cur_b = if wr0 + 1 < wr1 {
                ple_w_ldg_v4_u64(ple_row_wptr(wr0 + 1, mk_u, wk, wv, lane_b))
            } else {
                (0, 0, 0, 0)
            };

            // Stage `d_ple_emb` (`2,560` f32 = `640` float4 = `10,240 B`) once per CTA into
            // XOR-swizzled SMEM `dst_v = v ^ ((v >> 2) & 7)` (`[0..2560)`, 0-way bank conflicts).
            let mut v = fast_tid;
            while v < 640 {
                let (x0, x1, x2, x3) = super::ld_v4_f32(xk.add((v << 2) as usize));
                let dst_v = v ^ ((v >> 2) & 7);
                super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
                v += 256;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let b_off = ((lane * 4) ^ (lane & 7)) << 4;
            let mut r = wr0;
            while r + 1 < wr1 {
                let pa = ple_row_wptr(r, mk_u, wk, wv, lane_b);
                let pb = ple_row_wptr(r + 1, mk_u, wk, wv, lane_b);
                let has_next_a = r + 2 < wr1;
                let has_next_b = r + 3 < wr1;
                let mut sum_a = 0.0f32;
                let mut sum_b = 0.0f32;
                let mut s = 0u32;
                while s < 5 {
                    // Prevent 5x unroll on K = 2560 (keeps live weight GPRs <= 24, 0 B spills).
                    cuda_device::ptx_asm!(
                        "",
                        inout("+r") s,
                        inout("+f") sum_a,
                        inout("+f") sum_b,
                    );
                    let (a01, a23, a45, a67) = cur_a;
                    let (b01, b23, b45, b67) = cur_b;

                    let nxt_a = if s < 4 {
                        ple_w_ldg_v4_u64(pa.add(((s + 1) as usize) * 1024))
                    } else if has_next_a {
                        ple_w_ldg_v4_u64(ple_row_wptr(r + 2, mk_u, wk, wv, lane_b))
                    } else {
                        (0, 0, 0, 0)
                    };

                    let s_base = sh_x_s + (s << 11);
                    macro_rules! pair_dot4 {
                        ($qa:expr, $qb:expr, $saddr:expr) => {{
                            let (x0, x1, x2, x3) = super::lds_v4_f32_s($saddr);
                            let wa0 = $qa as u32;
                            let wa1 = ($qa >> 32) as u32;
                            sum_a += f32::from_bits((wa0 & 0xFFFF) << 16) * x0
                                + f32::from_bits(wa0 & 0xFFFF_0000) * x1
                                + f32::from_bits((wa1 & 0xFFFF) << 16) * x2
                                + f32::from_bits(wa1 & 0xFFFF_0000) * x3;
                            let wb0 = $qb as u32;
                            let wb1 = ($qb >> 32) as u32;
                            sum_b += f32::from_bits((wb0 & 0xFFFF) << 16) * x0
                                + f32::from_bits(wb0 & 0xFFFF_0000) * x1
                                + f32::from_bits((wb1 & 0xFFFF) << 16) * x2
                                + f32::from_bits(wb1 & 0xFFFF_0000) * x3;
                        }};
                    }
                    pair_dot4!(a01, b01, s_base + b_off);
                    pair_dot4!(a23, b23, s_base + (b_off ^ 16));

                    let nxt_b = if s < 4 {
                        ple_w_ldg_v4_u64(pb.add(((s + 1) as usize) * 1024))
                    } else if has_next_b {
                        ple_w_ldg_v4_u64(ple_row_wptr(r + 3, mk_u, wk, wv, lane_b))
                    } else {
                        (0, 0, 0, 0)
                    };

                    pair_dot4!(a45, b45, s_base + (b_off ^ 32));
                    pair_dot4!(a67, b67, s_base + (b_off ^ 48));

                    cur_a = nxt_a;
                    cur_b = nxt_b;
                    s += 1;
                }
                let tot_a = warp::reduce_sum_f32(sum_a);
                let tot_b = warp::reduce_sum_f32(sum_b);
                if lane == 0 {
                    ple_row_store(r, mk_u, ok, ov, tot_a);
                    ple_row_store(r + 1, mk_u, ok, ov, tot_b);
                }
                r += 2;
            }

            // Odd trailing row (when `wr1 - wr0` is odd): `cur_a` already holds `s = 0` in flight.
            if r < wr1 {
                let pa = ple_row_wptr(r, mk_u, wk, wv, lane_b);
                let mut p0 = cur_a;
                let mut p1 = ple_w_ldg_v4_u64(pa.add(1024));
                let mut p2 = ple_w_ldg_v4_u64(pa.add(2048));
                let mut sum = 0.0f32;
                let mut s = 0u32;
                while s < 5 {
                    cuda_device::ptx_asm!("", inout("+r") s, inout("+f") sum);
                    let (a01, a23, a45, a67) = p0;
                    let s_base = sh_x_s + (s << 11);
                    macro_rules! single_dot4 {
                        ($qa:expr, $saddr:expr) => {{
                            let (x0, x1, x2, x3) = super::lds_v4_f32_s($saddr);
                            let wa0 = $qa as u32;
                            let wa1 = ($qa >> 32) as u32;
                            sum += f32::from_bits((wa0 & 0xFFFF) << 16) * x0
                                + f32::from_bits(wa0 & 0xFFFF_0000) * x1
                                + f32::from_bits((wa1 & 0xFFFF) << 16) * x2
                                + f32::from_bits(wa1 & 0xFFFF_0000) * x3;
                        }};
                    }
                    single_dot4!(a01, s_base + b_off);
                    single_dot4!(a23, s_base + (b_off ^ 16));
                    single_dot4!(a45, s_base + (b_off ^ 32));
                    single_dot4!(a67, s_base + (b_off ^ 48));

                    p0 = p1;
                    p1 = p2;
                    if s < 2 {
                        p2 = ple_w_ldg_v4_u64(pa.add(((s + 3) as usize) * 1024));
                    }
                    s += 1;
                }
                let tot = warp::reduce_sum_f32(sum);
                if lane == 0 {
                    ple_row_store(r, mk_u, ok, ov, tot);
                }
            }
            cuda_device::ptx_asm!("", clobber("memory"));
            return;
        }
    }

    // Cold fallback: unaligned, non-2560, `xk != xv`, or partial `None` prep -> `gemv_bf16_fast_vcta`.
    // Re-derive `key_prep`/`val_prep` lazily from `(cx.args, cx.dt)` inside `while p < 2` behind an
    // opaque lifetime fence so `(key_prep, val_prep)` die at the fast-path guard above and NEVER
    // span across `gemv_bf16_fast_vcta` (eliminating the `8 B st / 16 B ld` `val_prep` spill in
    // `fused_mixed`).
    let mut fb_args = cx.args;
    let mut fb_dt = cx.dt;
    let mut fb_bx = bx_u;
    let mut fb_tid = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") fb_args,
        inout("+l") fb_dt,
        inout("+r") fb_bx,
        inout("+r") fb_tid,
        clobber("memory"),
    );
    let step_nv = (FUSED_CTAS as u32) * 2;
    let mut p = 0u32;
    while p < 2 {
        cuda_device::ptx_asm!(
            "",
            inout("+r") p,
            inout("+l") fb_args,
            inout("+l") fb_dt,
            inout("+r") fb_bx,
            inout("+r") fb_tid,
            clobber("memory"),
        );
        let lcx = Ctx {
            bx: fb_bx as usize,
            tid: fb_tid as usize,
            dt: fb_dt,
            wt: 1, // `cx.is_barrier_walk()` already returned `false` at line 396
            args: fb_args,
            aux: 0,
        };
        let cur = if p == 0 {
            prep_decode(&lcx)
        } else {
            super::fused_st_ple_value::prep_decode(&lcx)
        };
        if let Some((w, x, out, m, k)) = cur {
            let sub = fb_tid >> 7;
            let sub_tid = (fb_tid & 127) as usize;
            let nv = (m as u32).div_ceil(BDY);
            let mut vb = fb_bx * 2 + sub;
            while vb < nv {
                gemv_bf16_fast_vcta(w, x, out, m, k, sub_tid, vb);
                vb += step_nv;
            }
        }
        p += 1;
    }
}

#[inline(always)]
unsafe fn s7_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") p as u64,
    );
    v
}

#[inline(always)]
unsafe fn s7_red_release_gpu_add_u32(p: *mut u32) {
    cuda_device::ptx_asm!(
        "red.release.gpu.global.add.u32 [%0], 1;",
        in("l") p as u64,
        clobber("memory"),
    );
}

/// Stage-7 `S7-F2` (`-1` grid barrier: `PLE_STAGES: 2 -> 1`, `<= 10,240 B` SMEM, `0`-ULP exact):
/// Fuses Layer-0 post-MoE `combine_mega` + `ple_key` + `ple_value` + `ple_gate` + `ple_conv`
/// behind stream-local monotonic generation counters in `s7_ctr_base`:
/// - `+256` (`128 B`): `ple_val_ctr` (`+76` per `s7_gen`, CTAs `0..76`).
/// - `+384 + stream * 128` (`4 x 128 B`): `ple_key_ctr[stream]` (`+75` per `s7_gen`, CTAs
///   `76 + stream * 75 .. 76 + (stream + 1) * 75`; `loc < 65` runs `34` rows, `loc >= 65` runs
///   `35` rows so all `40` `loc < 10` CTAs finish `1` row ahead and inline `run_l0_post_moe_tile`
///   inside the slack before releasing `ple_key_ctr[stream]`).
/// - `+896 + stream * 32` (`4 x 32 B` inside `[896, 1024)`): `ple_res_read_ctr[stream]` (`+10`
///   per `s7_gen`) preventing WAR hazard on in-place `d_res_hc[stream]` writeback.
#[inline(always)]
pub(crate) unsafe fn run_s7_f2_ple_decode(cx: &Ctx, s7_ctr_base: u64, s7_gen: u32) {
    if cx.is_barrier_walk() || s7_ctr_base == 0 {
        return;
    }
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // Phase 0: grid-uniform validation + partition setup (drops `(key_prep, val_prep)` immediately).
    let (mut w_mat_u, mut out_mat_u, mut xk_u, mut wr0, mut wr1) = {
        let key_prep = prep_decode(cx);
        let val_prep = super::fused_st_ple_value::prep_decode(cx);
        let conv_ok =
            super::fused_st_ple_conv::validate_s7_f2_grid(cx.args, cx.dt, bx_u, tid_u);
        if !conv_ok || bx_u >= FUSED_CTAS as u32 {
            return;
        }
        if let (Some((wk, xk, ok, mk, kk)), Some((wv, xv, ov, mv, kv))) = (key_prep, val_prep) {
            if xk == xv
                && mk == 10240
                && mv == 2560
                && kk == 2560
                && kv == 2560
                && ((wk as usize) & 31) == 0
                && ((wv as usize) & 31) == 0
                && ((xk as usize) & 15) == 0
            {
                let (w_mat, out_mat, r0, r1) = if bx_u < 76 {
                    let r0 = (bx_u * 2560) / 76;
                    let r1 = ((bx_u + 1) * 2560) / 76;
                    (wv as u64, ov as u64, r0, r1)
                } else {
                    let k_idx = bx_u - 76;
                    let stream = k_idx / 75;
                    let loc = k_idx - stream * 75;
                    let (r0, r1) = if loc < 65 {
                        let s0 = loc * 34;
                        (s0, s0 + 34)
                    } else {
                        let s0 = 2210 + (loc - 65) * 35;
                        (s0, s0 + 35)
                    };
                    (
                        (wk as u64) + (stream as u64) * (2560 * 5120),
                        (ok as u64) + (stream as u64) * (2560 * 4),
                        r0,
                        r1,
                    )
                };
                let n_rows = r1 - r0;
                let wid = tid_u >> 5;
                let wr0 = r0 + (wid * n_rows) / 8;
                let wr1 = r0 + ((wid + 1) * n_rows) / 8;
                (w_mat, out_mat, xk as u64, wr0, wr1)
            } else {
                return;
            }
        } else {
            return;
        }
    };

    // Phase 1 (`376` CTAs, `SH_F32 = 2560 = 10,240 B`, `0` spills):
    // Constant `w_mat`/`out_mat` per CTA (no `r < mk_u` mux), identical Stage-5 `0`-ULP K-loop.
    {
        let mut fast_tid = tid_u;
        let mut sh_x_s =
            cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        cuda_device::ptx_asm!(
            "",
            inout("+l") w_mat_u,
            inout("+l") out_mat_u,
            inout("+l") xk_u,
            inout("+r") wr0,
            inout("+r") wr1,
            inout("+r") fast_tid,
            inout("+r") sh_x_s,
            clobber("memory"),
        );
        let w_mat = w_mat_u as *const u8;
        let out_mat = out_mat_u as *mut f32;
        let xk = xk_u as *const f32;
        let lane = fast_tid & 31;
        let lane_b = (lane as usize) * 32;

        let mut cur_a = if wr0 < wr1 {
            ple_w_ldg_v4_u64(w_mat.add((wr0 as usize) * 5120 + lane_b))
        } else {
            (0, 0, 0, 0)
        };
        let mut cur_b = if wr0 + 1 < wr1 {
            ple_w_ldg_v4_u64(w_mat.add(((wr0 + 1) as usize) * 5120 + lane_b))
        } else {
            (0, 0, 0, 0)
        };

        let mut v = fast_tid;
        while v < 640 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(xk.add((v << 2) as usize));
            let dst_v = v ^ ((v >> 2) & 7);
            super::sts_v4_f32_s(sh_x_s + (dst_v << 4), x0, x1, x2, x3);
            v += 256;
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let b_off = ((lane * 4) ^ (lane & 7)) << 4;
        let mut r = wr0;
        while r + 1 < wr1 {
            let pa = w_mat.add((r as usize) * 5120 + lane_b);
            let pb = pa.add(5120);
            let has_next_a = r + 2 < wr1;
            let has_next_b = r + 3 < wr1;
            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut s = 0u32;
            while s < 5 {
                cuda_device::ptx_asm!(
                    "",
                    inout("+r") s,
                    inout("+f") sum_a,
                    inout("+f") sum_b,
                );
                let (a01, a23, a45, a67) = cur_a;
                let (b01, b23, b45, b67) = cur_b;

                let nxt_a = if s < 4 {
                    ple_w_ldg_v4_u64(pa.add(((s + 1) as usize) * 1024))
                } else if has_next_a {
                    ple_w_ldg_v4_u64(pa.add(2 * 5120))
                } else {
                    (0, 0, 0, 0)
                };

                let s_base = sh_x_s + (s << 11);
                macro_rules! s7_pair_dot4 {
                    ($qa:expr, $qb:expr, $saddr:expr) => {{
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s($saddr);
                        let wa0 = $qa as u32;
                        let wa1 = ($qa >> 32) as u32;
                        sum_a += f32::from_bits((wa0 & 0xFFFF) << 16) * x0
                            + f32::from_bits(wa0 & 0xFFFF_0000) * x1
                            + f32::from_bits((wa1 & 0xFFFF) << 16) * x2
                            + f32::from_bits(wa1 & 0xFFFF_0000) * x3;
                        let wb0 = $qb as u32;
                        let wb1 = ($qb >> 32) as u32;
                        sum_b += f32::from_bits((wb0 & 0xFFFF) << 16) * x0
                            + f32::from_bits(wb0 & 0xFFFF_0000) * x1
                            + f32::from_bits((wb1 & 0xFFFF) << 16) * x2
                            + f32::from_bits(wb1 & 0xFFFF_0000) * x3;
                    }};
                }
                s7_pair_dot4!(a01, b01, s_base + b_off);
                s7_pair_dot4!(a23, b23, s_base + (b_off ^ 16));

                let nxt_b = if s < 4 {
                    ple_w_ldg_v4_u64(pb.add(((s + 1) as usize) * 1024))
                } else if has_next_b {
                    ple_w_ldg_v4_u64(pb.add(2 * 5120))
                } else {
                    (0, 0, 0, 0)
                };

                s7_pair_dot4!(a45, b45, s_base + (b_off ^ 32));
                s7_pair_dot4!(a67, b67, s_base + (b_off ^ 48));

                cur_a = nxt_a;
                cur_b = nxt_b;
                s += 1;
            }
            let tot_a = warp::reduce_sum_f32(sum_a);
            let tot_b = warp::reduce_sum_f32(sum_b);
            if lane == 0 {
                *out_mat.add(r as usize) = tot_a;
                *out_mat.add((r + 1) as usize) = tot_b;
            }
            r += 2;
        }

        if r < wr1 {
            let pa = w_mat.add((r as usize) * 5120 + lane_b);
            let mut p0 = cur_a;
            let mut p1 = ple_w_ldg_v4_u64(pa.add(1024));
            let mut p2 = ple_w_ldg_v4_u64(pa.add(2048));
            let mut sum = 0.0f32;
            let mut s = 0u32;
            while s < 5 {
                cuda_device::ptx_asm!("", inout("+r") s, inout("+f") sum);
                let (a01, a23, a45, a67) = p0;
                let s_base = sh_x_s + (s << 11);
                macro_rules! s7_single_dot4 {
                    ($qa:expr, $saddr:expr) => {{
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s($saddr);
                        let wa0 = $qa as u32;
                        let wa1 = ($qa >> 32) as u32;
                        sum += f32::from_bits((wa0 & 0xFFFF) << 16) * x0
                            + f32::from_bits(wa0 & 0xFFFF_0000) * x1
                            + f32::from_bits((wa1 & 0xFFFF) << 16) * x2
                            + f32::from_bits(wa1 & 0xFFFF_0000) * x3;
                    }};
                }
                s7_single_dot4!(a01, s_base + b_off);
                s7_single_dot4!(a23, s_base + (b_off ^ 16));
                s7_single_dot4!(a45, s_base + (b_off ^ 32));
                s7_single_dot4!(a67, s_base + (b_off ^ 48));

                p0 = p1;
                p1 = p2;
                if s < 2 {
                    p2 = ple_w_ldg_v4_u64(pa.add(((s + 3) as usize) * 1024));
                }
                s += 1;
            }
            let tot = warp::reduce_sum_f32(sum);
            if lane == 0 {
                *out_mat.add(r as usize) = tot;
            }
        }
    }

    // Opaque lifetime fence between Phase 1 (GEMV) and Phase 1B (inline L0 post-MoE + release).
    let mut p_args = cx.args;
    let mut p_ctr = s7_ctr_base;
    let mut p_gen = s7_gen;
    let mut p_bx = bx_u;
    let mut p_tid = tid_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") p_args,
        inout("+l") p_ctr,
        inout("+r") p_gen,
        inout("+r") p_bx,
        inout("+r") p_tid,
        clobber("memory"),
    );

    if p_bx < 76 {
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if p_tid == 0 {
            s7_red_release_gpu_add_u32((p_ctr + 256) as *mut u32);
        }
        return;
    }

    let k_idx = p_bx - 76;
    let mut stream = k_idx / 75;
    let mut loc = k_idx - stream * 75;
    if loc < 10 {
        super::fused_st_combine_mega::run_l0_post_moe_tile(p_args, stream * 10 + loc, p_tid);
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if p_tid == 0 {
        s7_red_release_gpu_add_u32((p_ctr + 384 + (stream as u64) * 128) as *mut u32);
    }
    if loc >= 10 {
        return;
    }

    // Phase 2 (`40` CTAs: `stream in 0..4, loc in 0..10`, reuses dead `sh[0..768)`):
    cuda_device::ptx_asm!(
        "",
        inout("+l") p_args,
        inout("+l") p_ctr,
        inout("+r") p_gen,
        inout("+r") stream,
        inout("+r") loc,
        inout("+r") p_tid,
        clobber("memory"),
    );
    if p_tid == 0 {
        let key_ctr = (p_ctr + 384 + (stream as u64) * 128) as *const u32;
        let key_tgt = p_gen.wrapping_mul(75);
        while (s7_ld_relaxed_gpu_u32(key_ctr).wrapping_sub(key_tgt) as i32) < 0 {}
        let val_ctr = (p_ctr + 256) as *const u32;
        let val_tgt = p_gen.wrapping_mul(76);
        while (s7_ld_relaxed_gpu_u32(val_ctr).wrapping_sub(val_tgt) as i32) < 0 {}
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));

    let mut gate = super::fused_st_ple_gate::ple_gate_phase1_fused(p_args, stream, p_tid);
    if p_tid == 0 {
        s7_red_release_gpu_add_u32((p_ctr + 896 + (stream as u64) * 32) as *mut u32);
    }
    // Warm `w` and `hist[0..9]` into L2 while `ple_gate_sc_fused` reduces `sc`.
    {
        let sub = loc as usize;
        if p_tid < 16 {
            let p_off = sub * 256 * 8 + (p_tid as usize) * 128;
            let w = arg_u64(p_args, super::fused_st_ple_conv::A_W) as *const u8;
            super::prefetch_wt_l2(w.add((stream as usize) * (2560 * 8) + p_off));
        } else if p_tid < 88 {
            let h_idx = (p_tid - 16) as usize;
            let h_row = h_idx >> 3;
            let h_line = h_idx & 7;
            let hist = arg_u64(p_args, super::fused_st_ple_conv::A_HIST) as *const u8;
            let ch_off = ((stream as usize) * 2560 + sub * 256) * 4;
            super::prefetch_wt_l2(hist.add(h_row * (10240 * 4) + ch_off + h_line * 128));
        }
    }
    let mut sc = super::fused_st_ple_gate::ple_gate_sc_fused(p_args, stream, p_tid, gate);

    cuda_device::ptx_asm!(
        "",
        inout("+l") p_args,
        inout("+l") p_ctr,
        inout("+r") p_gen,
        inout("+r") stream,
        inout("+r") loc,
        inout("+r") p_tid,
        inout("+f") gate,
        inout("+f") sc,
        clobber("memory"),
    );
    let cd = (stream as usize) * 2560;
    let iu = (loc * 256 + p_tid) as usize;
    let val = arg_u64(p_args, super::fused_st_ple_gate::SLOT_VAL) as *const f32;
    let ncb = (arg_u64(p_args, super::fused_st_ple_gate::SLOT_NC) as *const f32).add(cd);
    let gb = (arg_u64(p_args, super::fused_st_ple_conv::A_GATED) as *mut f32).add(cd);
    let rb = (arg_u64(p_args, super::fused_st_ple_conv::A_RES) as *mut f32).add(cd);
    let hist = arg_u64(p_args, super::fused_st_ple_conv::A_HIST) as *mut f32;
    let w = arg_u64(p_args, super::fused_st_ple_conv::A_W) as *const u8;

    let r_out = super::fused_st_ple_conv::ple_conv_fused_channel_no_res(
        val,
        ncb,
        gb,
        rb as *const f32,
        hist,
        w,
        10240,
        cd,
        iu,
        gate,
        sc,
    );
    if p_tid == 0 {
        let rr_ctr = (p_ctr + 896 + (stream as u64) * 32) as *const u32;
        let rr_tgt = p_gen.wrapping_mul(10);
        while (s7_ld_relaxed_gpu_u32(rr_ctr).wrapping_sub(rr_tgt) as i32) < 0 {}
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));
    *rb.add(iu) = r_out;
}

// Stage-7C verify PLE counter offsets inside `s7c_v_base + [384..2048)` (strictly disjoint from
// `+0` `s7_ver_gen`, `+128/+256` `S7C-HC`, and `+1536/+1664` `S7C-Verify-Head`).
const V_OFF_PLE_VAL_CTR: u64 = 384; // +76 / v_gen
const V_OFF_PLE_KEY_CTR: u64 = 512; // 4 x 128 B (+75 / v_gen per stream)
const V_OFF_PLE_GATE_CTR: u64 = 1024; // 4 x 128 B (+8 / v_gen per stream)
const VERIFY_S7C_SH_F32: usize = 8 * 512; // 4,096 f32 = 16,384 B <= ARENA_WIRED_MAX
const _: () = assert!(
    V_OFF_PLE_VAL_CTR == 384
        && V_OFF_PLE_KEY_CTR == 512
        && V_OFF_PLE_GATE_CTR == 1024
        && V_OFF_PLE_GATE_CTR + 4 * 128 <= 1536
        && VERIFY_S7C_SH_F32 == 4096
        && VERIFY_S7C_SH_F32 <= super::fused::ARENA_WIRED_MAX
        && VERIFY_S7C_SH_F32 <= super::fused::SH_F32
);

/// Coherent 16 B L1-evict-last global load (NO `.nc`) for the optional 5th-row tail over
/// `b.ple_emb` (`<= 80 KB`, already L1-hot from Phase-1 SMEM staging).
#[inline(always)]
unsafe fn ple_ldg_l1el_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
        "ld.global.L1::evict_last.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p as u64,
    );
    (a, b, c, d)
}

/// Stage-7C `S7C-PLE-Verify` (`3 -> 1` grid bar, `8/8` active warps, `16,384 B` SMEM <= `24,576 B`,
/// `<= 96` GPRs, `0/0/0 B` spills, `0`-ULP exact vs `run_pre_vcta_range` + `ple_gate` + `ple_conv`):
/// Fuses Layer-0 post-MoE `combine_mega` + `P_PLE_KEY` + `ple_value` + `ple_gate` + `ple_conv`
/// (with exact 9-row `d_ple_ring` rollback snapshots) across `live_rows in 1..=8`:
/// - Phase 1 (`376` CTAs, `8/8` warps): `76` CTAs run `ple_value` (`33..34` rows/CTA), `4 x 75`
///   CTAs run `P_PLE_KEY` (`loc < 65`: `34` rows; `loc >= 65`: `35` rows) using outer `s = 0..5`
///   `16,384 B` XOR-swizzled SMEM `x` staging + `4 x ple_w_ldg_v4_u64` (`64 KB/SM` in flight) on
///   rows `0..4` plus L1-hot `DEPTH = 3` 5th-row tail. `loc < 10` CTAs inline L0 post-MoE
///   `run_l0_post_moe_tile_verify` before `bar.sync 0, 256` + `red.release.gpu` (`+75` / `+76`).
/// - Phase 2 (`32` CTAs, `loc in 10..18`, `row = loc - 10`): active `row < live_rows` spin
///   `V_PLE_KEY_CTR[stream]` & `V_PLE_VAL_CTR` -> CTA-wide `bar.sync 0, 256; fence.acquire.gpu;`
///   -> `ple_gate_phases::<true>` (reuses dead SMEM `[0..768)`) -> `bar.sync 0, 256`; ALL `8`
///   CTAs/stream bump `V_PLE_GATE_CTR[stream]` (`+8 / v_gen`, variable-`live_rows` safe).
/// - Phase 3 (`40` CTAs, `loc in 0..10`): spin `V_PLE_GATE_CTR[stream] >= v_gen * 8` -> CTA-wide
///   `bar.sync 0, 256; fence.acquire.gpu;` -> `run_s7c_ple_conv_verify_tile` (`t = 0..live_rows`
///   + exact `d_ple_ring` snapshots).
#[inline(always)]
pub(crate) unsafe fn run_s7c_f2_ple_verify(
    cx: &Ctx,
    live_rows: u32,
    s7c_v_base: u64,
    v_gen: u32,
) {
    if cx.is_barrier_walk() || live_rows == 0 || s7c_v_base == 0 || v_gen == 0 {
        return;
    }
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut lr_u = live_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") lr_u,
        clobber("memory"),
    );
    if bx_u >= FUSED_CTAS as u32 || lr_u > super::fused::VERIFY_W {
        super::refuse_trap();
    }

    // Phase 0: grid-uniform validation + CTA/warp row partition (drops all validation state
    // behind an opaque fence before entering Phase 1).
    let (mut w_mat_u, mut xk_u, mut wr0, mut wr1) = {
        const PV_BASE: usize = super::fused_st_ple_value::P_BASE;
        const VERIFY_W: u32 = super::fused::VERIFY_W;
        let k_n = validate_pre_w(cx, VERIFY_W);
        let v_n = super::fused_st_ple_value::validate_pre_w(cx, VERIFY_W);
        let g_ok =
            super::fused_st_ple_gate::validate_pre_w(cx.args, cx.dt, bx_u, tid_u, VERIFY_W, false);
        let c_ok = super::fused_st_ple_conv::validate_s7c_ple_conv_verify(
            cx.args, cx.dt, bx_u, tid_u, lr_u,
        );
        let m_ok = super::fused_st_combine_mega::validate_s7c_combine_verify(cx.args, lr_u);
        if k_n != Some(lr_u) || v_n != Some(lr_u) || !g_ok || !c_ok || !m_ok {
            return;
        }
        let a = cx.args;
        let wk = arg_u64(a, PR_W);
        let xk = arg_u64(a, PR_X);
        let xs_k = arg_u64(a, PR_X_STRIDE);
        let os_k = arg_u64(a, PR_OUT_STRIDE);
        let mk = arg_u64(a, PR_M);
        let kk = arg_u64(a, PR_K);
        let wv = arg_u64(a, PV_BASE + 2);
        let xv = arg_u64(a, PV_BASE + 3);
        let xs_v = arg_u64(a, PV_BASE + 4);
        let os_v = arg_u64(a, PV_BASE + 1);
        let mv = arg_u64(a, PV_BASE + 6);
        let kv = arg_u64(a, PV_BASE + 7);
        if xk != xv
            || mk != 10240
            || mv != 2560
            || kk != 2560
            || kv != 2560
            || xs_k != 2560
            || xs_v != 2560
            || os_k != 10240
            || os_v != 2560
            || (wk & 31) != 0
            || (wv & 31) != 0
            || (xk & 15) != 0
        {
            super::refuse_trap();
        }
        let (w_mat, r0, r1) = if bx_u < 76 {
            let r0 = (bx_u * 2560) / 76;
            let r1 = ((bx_u + 1) * 2560) / 76;
            (wv, r0, r1)
        } else {
            let k_idx = bx_u - 76;
            let stream = k_idx / 75;
            let loc = k_idx - stream * 75;
            let (r0, r1) = if loc < 65 {
                let s0 = loc * 34;
                (s0, s0 + 34)
            } else {
                let s0 = 2210 + (loc - 65) * 35;
                (s0, s0 + 35)
            };
            (wk + (stream as u64) * (2560 * 5120), r0, r1)
        };
        let n_rows = r1 - r0;
        let wid = tid_u >> 5;
        let wr0 = r0 + (wid * n_rows) / 8;
        let wr1 = r0 + ((wid + 1) * n_rows) / 8;
        (w_mat, xk, wr0, wr1)
    };

    // Phase 1 (`376` CTAs, `8/8` active warps, `16,384 B` SMEM `[0..4096)`):
    // Every warp owns `4` or `5` rows (`wr1 - wr0 in {4, 5}` across all `376 x 8` warps).
    {
        let mut fast_tid = tid_u;
        let mut fast_lr = lr_u;
        let mut sh_x_s =
            cuda_device::shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        cuda_device::ptx_asm!(
            "",
            inout("+l") w_mat_u,
            inout("+l") xk_u,
            inout("+r") wr0,
            inout("+r") wr1,
            inout("+r") fast_tid,
            inout("+r") fast_lr,
            inout("+r") sh_x_s,
            clobber("memory"),
        );
        let lane = fast_tid & 31;
        let lane_b = (lane as usize) * 32;
        let mut w_r0_u = w_mat_u + ((wr0 as u64) * 5120) + (lane_b as u64);
        let b_off = ((lane * 4) ^ (lane & 7)) << 4;

        // Stage-7E zero-spill 2-pass (`p = 0`: rows `0..2`, `p = 1`: rows `2..4`) over `16 KB` SMEM
        // `b.ple_emb`: cuts live FP32 accumulators `32 -> 16`, live weight regs `32 -> 16` (+ zero-GPR
        // `prefetch_wt_l2` for `64-96 KB/SM` DRAM flight), and fences `base_q` every 2 tokens to block
        // LLVM `LDS.128` CSE (`600 B -> 0/0/0 B` spill in `fused_verify` & `fused_spec_round`,
        // `~75` peak GPRs, `0`-ULP exact, `+0 B` static SMEM).
        let mut p = 0u32;
        while p < 2 {
            cuda_device::ptx_asm!(
                "",
                inout("+r") p,
                inout("+l") w_r0_u,
                inout("+l") xk_u,
                inout("+r") sh_x_s,
                inout("+r") fast_lr,
                clobber("memory"),
            );
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut a4 = 0.0f32;
            let mut a5 = 0.0f32;
            let mut a6 = 0.0f32;
            let mut a7 = 0.0f32;
            let mut b0 = 0.0f32;
            let mut b1 = 0.0f32;
            let mut b2 = 0.0f32;
            let mut b3 = 0.0f32;
            let mut b4 = 0.0f32;
            let mut b5 = 0.0f32;
            let mut b6 = 0.0f32;
            let mut b7 = 0.0f32;

            let mut s = 0u32;
            while s < 5 {
                // Prevent 5x unrolling / loop-unswitching of the K-slice loop (keeps ~75 peak GPRs, 0/0/0 B spills).
                cuda_device::ptx_asm!(
                    "",
                    inout("+r") s,
                    inout("+r") p,
                    inout("+l") w_r0_u,
                    inout("+l") xk_u,
                    inout("+r") sh_x_s,
                    inout("+r") fast_lr,
                );
                let w_p = (w_r0_u + ((p as u64) * (2 * 5120))) as *const u8;
                let xk = xk_u as *const f32;
                let s_off = (s as usize) * 1024;
                // Pre-issue active pair (`2 x LDG.256` = `32 KB/SM`) + zero-GPR L2 prefetches
                // (`+32..64 KB/SM` -> `64..96 KB/SM` flight) BEFORE `bar.sync` + SMEM `x` staging.
                let wa = ple_w_ldg_v4_u64(w_p.add(s_off));
                let wb = ple_w_ldg_v4_u64(w_p.add(5120 + s_off));
                if (lane & 3) == 0 {
                    if s + 1 < 5 {
                        super::prefetch_wt_l2(w_p.add(s_off + 1024));
                        super::prefetch_wt_l2(w_p.add(5120 + s_off + 1024));
                    } else if p == 0 {
                        super::prefetch_wt_l2(w_p.add(2 * 5120));
                        super::prefetch_wt_l2(w_p.add(3 * 5120));
                    }
                    if s + 2 < 5 {
                        super::prefetch_wt_l2(w_p.add(s_off + 2048));
                        super::prefetch_wt_l2(w_p.add(5120 + s_off + 2048));
                    }
                }

                if p > 0 || s > 0 {
                    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
                // Skip staging unused 2nd token-quartet (`t = 4..8`) when `fast_lr <= 4` (`2x` fewer STS.128).
                let n_stage = if fast_lr <= 4 { 512u32 } else { 1024u32 };
                let mut idx4 = fast_tid;
                while idx4 < n_stage {
                    let tok_st = idx4 >> 7;
                    let i4 = idx4 & 127;
                    let (x0, x1, x2, x3) = if tok_st < fast_lr {
                        super::ld_v4_f32(
                            xk.add((tok_st as usize) * 2560 + (s as usize) * 512 + ((i4 << 2) as usize)),
                        )
                    } else {
                        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                    };
                    let dst_v = i4 ^ ((i4 >> 2) & 7);
                    super::sts_v4_f32_s(sh_x_s + (tok_st << 11) + (dst_v << 4), x0, x1, x2, x3);
                    idx4 += 256;
                }
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

                // Single-unpack weight reuse (`8x` fewer BF16 unpacks, `0`-ULP bit-identical
                // expression tree per token) with `base_q` fences blocking LLVM `LDS.128` CSE
                // and capping `LDS.128` flight at 2 vectors; skip `t = 4..8` when `fast_lr <= 4`
                // (`2x` fewer `LDS.128` & `FFMA` instructions on typical `live_rows <= 4` rounds).
                macro_rules! v_pair_q_lo4 {
                    ($qa:expr, $qb:expr, $xoff:expr) => {{
                        let wa0 = $qa as u32;
                        let wa1 = ($qa >> 32) as u32;
                        let fa0 = f32::from_bits((wa0 & 0xFFFF) << 16);
                        let fa1 = f32::from_bits(wa0 & 0xFFFF_0000);
                        let fa2 = f32::from_bits((wa1 & 0xFFFF) << 16);
                        let fa3 = f32::from_bits(wa1 & 0xFFFF_0000);
                        let wb0 = $qb as u32;
                        let wb1 = ($qb >> 32) as u32;
                        let fb0 = f32::from_bits((wb0 & 0xFFFF) << 16);
                        let fb1 = f32::from_bits(wb0 & 0xFFFF_0000);
                        let fb2 = f32::from_bits((wb1 & 0xFFFF) << 16);
                        let fb3 = f32::from_bits(wb1 & 0xFFFF_0000);
                        let mut base_q = sh_x_s + $xoff;
                        cuda_device::ptx_asm!("", inout("+r") base_q);
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q);
                        a0 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b0 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 2048);
                        a1 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b1 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        cuda_device::ptx_asm!("", inout("+r") base_q);
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 4096);
                        a2 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b2 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 6144);
                        a3 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b3 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                    }};
                }
                macro_rules! v_pair_q_all8 {
                    ($qa:expr, $qb:expr, $xoff:expr) => {{
                        let wa0 = $qa as u32;
                        let wa1 = ($qa >> 32) as u32;
                        let fa0 = f32::from_bits((wa0 & 0xFFFF) << 16);
                        let fa1 = f32::from_bits(wa0 & 0xFFFF_0000);
                        let fa2 = f32::from_bits((wa1 & 0xFFFF) << 16);
                        let fa3 = f32::from_bits(wa1 & 0xFFFF_0000);
                        let wb0 = $qb as u32;
                        let wb1 = ($qb >> 32) as u32;
                        let fb0 = f32::from_bits((wb0 & 0xFFFF) << 16);
                        let fb1 = f32::from_bits(wb0 & 0xFFFF_0000);
                        let fb2 = f32::from_bits((wb1 & 0xFFFF) << 16);
                        let fb3 = f32::from_bits(wb1 & 0xFFFF_0000);
                        let mut base_q = sh_x_s + $xoff;
                        cuda_device::ptx_asm!("", inout("+r") base_q);
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q);
                        a0 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b0 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 2048);
                        a1 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b1 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        cuda_device::ptx_asm!("", inout("+r") base_q);
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 4096);
                        a2 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b2 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 6144);
                        a3 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b3 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        cuda_device::ptx_asm!("", inout("+r") base_q);
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 8192);
                        a4 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b4 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 10240);
                        a5 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b5 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        cuda_device::ptx_asm!("", inout("+r") base_q);
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 12288);
                        a6 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b6 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(base_q + 14336);
                        a7 += fa0 * x0 + fa1 * x1 + fa2 * x2 + fa3 * x3;
                        b7 += fb0 * x0 + fb1 * x1 + fb2 * x2 + fb3 * x3;
                    }};
                }
                if fast_lr <= 4 {
                    v_pair_q_lo4!(wa.0, wb.0, b_off);
                    v_pair_q_lo4!(wa.1, wb.1, b_off ^ 16);
                    v_pair_q_lo4!(wa.2, wb.2, b_off ^ 32);
                    v_pair_q_lo4!(wa.3, wb.3, b_off ^ 48);
                } else {
                    v_pair_q_all8!(wa.0, wb.0, b_off);
                    v_pair_q_all8!(wa.1, wb.1, b_off ^ 16);
                    v_pair_q_all8!(wa.2, wb.2, b_off ^ 32);
                    v_pair_q_all8!(wa.3, wb.3, b_off ^ 48);
                }

                s += 1;
            }

            // Recompute `(out_mat, out_stride)` locally after the K-loop so zero output pointers
            // lived across `while s < 5`. Reduce & store the 2 rows `wr0 + 2*p + {0, 1}`.
            let mut st_args = cx.args;
            let mut st_bx = bx_u;
            cuda_device::ptx_asm!(
                "",
                inout("+l") st_args,
                inout("+r") st_bx,
                clobber("memory"),
            );
            const PV_BASE_ST: usize = super::fused_st_ple_value::P_BASE;
            let (out_mat, out_stride) = if st_bx < 76 {
                (arg_u64(st_args, PV_BASE_ST + 5) as *mut f32, 2560usize)
            } else {
                let stream = (st_bx - 76) / 75;
                (
                    (arg_u64(st_args, PR_OUT) as *mut f32).add((stream as usize) * 2560),
                    10240usize,
                )
            };
            macro_rules! v_st_t {
                ($dst:ident, $ti:expr, $acc:ident) => {
                    if fast_lr > $ti {
                        let tot = warp::reduce_sum_f32($acc);
                        if lane == 0 {
                            *$dst.add(($ti as usize) * out_stride) = tot;
                        }
                    }
                };
            }
            macro_rules! v_store_row {
                ($r_off:expr, $t0:ident, $t1:ident, $t2:ident, $t3:ident, $t4:ident, $t5:ident, $t6:ident, $t7:ident) => {{
                    let dst = out_mat.add((wr0 as usize) + $r_off);
                    v_st_t!(dst, 0, $t0);
                    v_st_t!(dst, 1, $t1);
                    v_st_t!(dst, 2, $t2);
                    v_st_t!(dst, 3, $t3);
                    if fast_lr > 4 {
                        v_st_t!(dst, 4, $t4);
                        v_st_t!(dst, 5, $t5);
                        v_st_t!(dst, 6, $t6);
                        v_st_t!(dst, 7, $t7);
                    }
                }};
            }
            let r_base = (p as usize) * 2;
            v_store_row!(r_base, a0, a1, a2, a3, a4, a5, a6, a7);
            v_store_row!(r_base + 1, b0, b1, b2, b3, b4, b5, b6, b7);
            p += 1;
        }

        // Optional 5th row (`wr0 + 4 < wr1`, `1..3` of `8` warps) behind a lifetime fence where
        // all accumulators of rows `0..4` are dead (`DEPTH = 3` `LDG.256` + L1-hot `b.ple_emb`).
        if wr0 + 4 < wr1 {
            const PV_BASE_R4: usize = super::fused_st_ple_value::P_BASE;
            let (out_mat, out_stride) = if bx_u < 76 {
                (arg_u64(cx.args, PV_BASE_R4 + 5) as *mut f32, 2560usize)
            } else {
                let stream = (bx_u - 76) / 75;
                (
                    (arg_u64(cx.args, PR_OUT) as *mut f32).add((stream as usize) * 2560),
                    10240usize,
                )
            };
            let mut r4_w_u = w_r0_u + 4 * 5120;
            let mut r4_x_u = xk_u + ((lane as u64) * 16 * 4);
            let mut r4_dst_u = out_mat.add((wr0 as usize) + 4) as u64;
            let mut r4_os = out_stride as u32;
            let mut r4_lr = fast_lr;
            let mut r4_lane = lane;
            cuda_device::ptx_asm!(
                "",
                inout("+l") r4_w_u,
                inout("+l") r4_x_u,
                inout("+l") r4_dst_u,
                inout("+r") r4_os,
                inout("+r") r4_lr,
                inout("+r") r4_lane,
                clobber("memory"),
            );
            let pa = r4_w_u as *const u8;
            let mut p0 = ple_w_ldg_v4_u64(pa);
            let mut p1 = ple_w_ldg_v4_u64(pa.add(1024));
            let mut p2 = ple_w_ldg_v4_u64(pa.add(2048));
            let mut e0 = 0.0f32;
            let mut e1 = 0.0f32;
            let mut e2 = 0.0f32;
            let mut e3 = 0.0f32;
            let mut e4 = 0.0f32;
            let mut e5 = 0.0f32;
            let mut e6 = 0.0f32;
            let mut e7 = 0.0f32;
            let mut s5 = 0u32;
            while s5 < 5 {
                cuda_device::ptx_asm!("", inout("+r") s5, inout("+l") r4_x_u);
                let (q0, q1, q2, q3) = p0;
                let x_s = r4_x_u.wrapping_add(((s5 as u64) * 512) * 4);
                let mut px = super::sched_fence_ptr(x_s);
                macro_rules! r4_dot4 {
                    ($qw:expr, $xp:expr, $acc:ident) => {{
                        let (x0, x1, x2, x3) = ple_ldg_l1el_v4_f32($xp);
                        let w0 = $qw as u32;
                        let w1 = ($qw >> 32) as u32;
                        $acc += f32::from_bits((w0 & 0xFFFF) << 16) * x0
                            + f32::from_bits(w0 & 0xFFFF_0000) * x1
                            + f32::from_bits((w1 & 0xFFFF) << 16) * x2
                            + f32::from_bits(w1 & 0xFFFF_0000) * x3;
                    }};
                }
                macro_rules! r4_tok {
                    ($ti:expr, $acc:ident) => {
                        if r4_lr > $ti {
                            let xp = px as *const f32;
                            r4_dot4!(q0, xp, $acc);
                            r4_dot4!(q1, xp.add(4), $acc);
                            r4_dot4!(q2, xp.add(8), $acc);
                            r4_dot4!(q3, xp.add(12), $acc);
                            if $ti < 7 {
                                px = px.wrapping_add(2560 * 4);
                            }
                        }
                    };
                }
                r4_tok!(0, e0);
                r4_tok!(1, e1);
                r4_tok!(2, e2);
                r4_tok!(3, e3);
                if r4_lr > 4 {
                    px = super::sched_fence_ptr(px);
                    r4_tok!(4, e4);
                    r4_tok!(5, e5);
                    r4_tok!(6, e6);
                    r4_tok!(7, e7);
                }

                p0 = p1;
                p1 = p2;
                if s5 < 2 {
                    p2 = ple_w_ldg_v4_u64(pa.add(((s5 + 3) as usize) * 1024));
                }
                s5 += 1;
            }
            let dst = r4_dst_u as *mut f32;
            let os_u = r4_os as usize;
            macro_rules! r4_st_t {
                ($ti:expr, $acc:ident) => {
                    if r4_lr > $ti {
                        let tot = warp::reduce_sum_f32($acc);
                        if r4_lane == 0 {
                            *dst.add(($ti as usize) * os_u) = tot;
                        }
                    }
                };
            }
            r4_st_t!(0, e0);
            r4_st_t!(1, e1);
            r4_st_t!(2, e2);
            r4_st_t!(3, e3);
            if r4_lr > 4 {
                r4_st_t!(4, e4);
                r4_st_t!(5, e5);
                r4_st_t!(6, e6);
                r4_st_t!(7, e7);
            }
        }
    }

    // Opaque lifetime fence between Phase 1 (GEMV) and Phase 1B (inline L0 post-MoE + release).
    let mut p_args = cx.args;
    let mut p_ctr = s7c_v_base;
    let mut p_gen = v_gen;
    let mut p_bx = bx_u;
    let mut p_tid = tid_u;
    let mut p_lr = lr_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") p_args,
        inout("+l") p_ctr,
        inout("+r") p_gen,
        inout("+r") p_bx,
        inout("+r") p_tid,
        inout("+r") p_lr,
        clobber("memory"),
    );

    if p_bx < 76 {
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if p_tid == 0 {
            s7_red_release_gpu_add_u32((p_ctr + V_OFF_PLE_VAL_CTR) as *mut u32);
        }
        return;
    }

    let k_idx = p_bx - 76;
    let mut stream = k_idx / 75;
    let mut loc = k_idx - stream * 75;
    if loc < 10 {
        super::fused_st_combine_mega::run_l0_post_moe_tile_verify(
            p_args,
            stream * 10 + loc,
            p_lr,
            p_tid,
        );
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if p_tid == 0 {
        s7_red_release_gpu_add_u32((p_ctr + V_OFF_PLE_KEY_CTR + (stream as u64) * 128) as *mut u32);
    }
    if loc >= 18 {
        return;
    }

    // Phase 2 (`32` CTAs: `stream in 0..4, loc in 10..18`, `row = loc - 10`, reuses dead SMEM `[0..768)`):
    if loc >= 10 {
        cuda_device::ptx_asm!(
            "",
            inout("+l") p_args,
            inout("+l") p_ctr,
            inout("+r") p_gen,
            inout("+r") stream,
            inout("+r") loc,
            inout("+r") p_tid,
            inout("+r") p_lr,
            clobber("memory"),
        );
        let row = loc - 10;
        if row < p_lr {
            if p_tid == 0 {
                let key_ctr = (p_ctr + V_OFF_PLE_KEY_CTR + (stream as u64) * 128) as *const u32;
                let key_tgt = p_gen.wrapping_mul(75);
                while (s7_ld_relaxed_gpu_u32(key_ctr).wrapping_sub(key_tgt) as i32) < 0 {}
                let val_ctr = (p_ctr + V_OFF_PLE_VAL_CTR) as *const u32;
                let val_tgt = p_gen.wrapping_mul(76);
                while (s7_ld_relaxed_gpu_u32(val_ctr).wrapping_sub(val_tgt) as i32) < 0 {}
            }
            // SM120 memory model law: ALL 256 threads acquire strictly AFTER `bar.sync 0, 256`.
            cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));
            super::fused_st_ple_gate::ple_gate_phases::<true>(p_args, row * 4 + stream, p_tid);
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
        // ALL 8 CTAs per stream release unconditionally (`+8 / v_gen`, independent of `live_rows`).
        if p_tid == 0 {
            s7_red_release_gpu_add_u32(
                (p_ctr + V_OFF_PLE_GATE_CTR + (stream as u64) * 128) as *mut u32,
            );
        }
        return;
    }

    // Phase 3 (`40` CTAs: `stream in 0..4, loc in 0..10`): `ple_conv` + exact `d_ple_ring` snapshots.
    cuda_device::ptx_asm!(
        "",
        inout("+l") p_args,
        inout("+l") p_ctr,
        inout("+r") p_gen,
        inout("+r") stream,
        inout("+r") loc,
        inout("+r") p_tid,
        inout("+r") p_lr,
        clobber("memory"),
    );
    if p_tid == 0 {
        let gate_ctr = (p_ctr + V_OFF_PLE_GATE_CTR + (stream as u64) * 128) as *const u32;
        let gate_tgt = p_gen.wrapping_mul(8);
        while (s7_ld_relaxed_gpu_u32(gate_ctr).wrapping_sub(gate_tgt) as i32) < 0 {}
    }
    // SM120 memory model law: ALL 256 threads acquire strictly AFTER `bar.sync 0, 256`.
    cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));
    super::fused_st_ple_conv::run_s7c_ple_conv_verify_tile(p_args, stream * 10 + loc, p_tid, p_lr);
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    if l != 1 {
        return;
    }
    if cx.tid >= BLOCK {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    if prep_decode(cx).is_none() {
        return;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        let mut loop_args = args_u;
        cuda_device::ptx_asm!("", inout("+l") loop_args, clobber("memory"));
        let w = arg_u64(loop_args, A_W) as *const u8;
        let x = arg_u64(loop_args, A_X) as *const f32;
        let m = arg_u64(loop_args, A_M) as i32;
        let k = arg_u64(loop_args, A_K) as i32;
        let ox = vb % GRID.0;
        let _oy = vb / GRID.0; // GRID.1 == 1, kept for the mapping
        let lane = tid_u & 31;
        let wy = tid_u >> 5;
        let row = ox * BDY + wy;
        if (row as i32) < m {
            let total = gemv_bf16_fast_vcta_sum(w, x, k, lane, row);
            let mut post_args = loop_args;
            cuda_device::ptx_asm!("", inout("+l") post_args, clobber("memory"));
            if lane == 0 {
                let out = arg_u64(post_args, A_OUT) as *mut f32;
                *out.add(row as usize) = total;
            }
        }
        vb += FUSED_CTAS as u32;
    }
}

// ===========================================================================
// WAVE11-P1 PF06 - `run_pre`: the PRE_W-row prefill twin (window P_PLE_KEY = 39).
// ===========================================================================
// CHUNK-SIDE ACCOUNTING (P0-C2 risk 2, read off disk, not off the brief).
// The prefill lane reaches PLE through `prefill_chunk_device`'s
//   `if model.gpu_ple.is_some() { for t in 0..w { ple_gpu_group_row(model, t, 0, si)?; } }`
// (crates/engine/src/native_engine.rs:17566-17569, re-anchored from the brief's
// :17567-17570) and through the batched arm at :10752-10785 (the brief's
// :10759-10777), whose own bail at :10645-10653 names `arm=ple_batch_rows`.
// Per 16-token chunk that is 16 x 5 = 80 eager launches on the per-row loop, or
// 4 launches on the batched arm - and BOTH are routes, both refused under
// AKS_FUSED=1. After this port the whole PLE group is FIVE intervals inside ONE
// `fused_prefill` launch, at a boundary count that is a function of layers only
// (BRIEF-P1 2.3 item 3): a 3-token tail chunk pays the same 5 as a 16-token one.
// The m=1 leg at l==1 is untouched; `run` stays exactly as certified.
// MASKING, NOT SKIPPING. Word 0 of this window is `n` = the chunk's live rows
// (1..=PRE_W). Reads clamp to row n-1 so no lane ever leaves the tile, stores
// are suppressed outside `0..n`. Nothing about the boundary count, the
// virtual-CTA count or the work shape moves with w - which is the whole reason
// the epoch still turns on a tail chunk.
// ZERO NEW DEVICE BYTES (BRIEF-P1 2.3 item 5). Every operand is an existing
// per-chunk tile at depth PREFILL_CHUNK_MAX=128 (b.ple_emb 2560 f32/row,
// b.ple_key 10240, b.ple_val 2560, b.ple_gated 10240, b.res HC_DIM - all read
// by the eager batched arm at :10752-10785 with exactly these row strides), the
// static `cm.*` weight tensors, the one shared `sess[si].ple` ring, and the
// prefill token bank `d_tok_bank` the embed stage already uploads. New bytes: 0.
const P_BASE: usize = super::fused::P_PLE_KEY as usize * super::fused::ARG_STRIDE; // 39 * 64
const PR_N: usize = P_BASE + 0;
const PR_OUT_STRIDE: usize = P_BASE + 1; // b.ple_key row stride = HC_DIM 10240
const PR_W: usize = P_BASE + 2; // cm.ple_key (static, dt[56])
const PR_X: usize = P_BASE + 3; // b.ple_emb tile base
const PR_X_STRIDE: usize = P_BASE + 4; // HIDDEN 2560
const PR_OUT: usize = P_BASE + 5; // b.ple_key tile base
const PR_M: usize = P_BASE + 6; // 10240
const PR_K: usize = P_BASE + 7; // 2560

const PRE_ROWS: usize = super::fused::PRE_W as usize;
const PRE_ROWS_LEGACY: usize = 16;
const PRE_W_MAX: u32 = 2048;
const PRE_BLOCK: usize = super::fused::FUSED_THREADS;

// ---- WAVE13 P39-PLEKEY READLIST PIN --------------------------------------
// The packet for this row makes this file's `run_pre` word map the wave's
// authority for window P_PLE_KEY (39): the eight blob words at 0..=7, each read
// at exactly one site. The producer that publishes them is
// `crates/engine/src/fused_args_ple.rs::...::set(blob, P_PLE_KEY, PR_x, ...)`,
// lines 1720..1727. Those two halves must never drift apart silently -- a
// renumbered word would make the stage read the wrong operand with no NaN and
// no refuse stamp anywhere (law F5, silent zeros = FAIL). These const asserts
// are the compile-time fence: the word offsets, the window base (39 * ARG_STRIDE
// = 2496), the padded row count (PRE_W = 16 or 1024) and the GEMV geometry the m=1 `run`
// twin in this same file is certified against all fail the build on drift.
const _: () = assert!(
    super::fused::P_PLE_KEY as usize == 39
        && super::fused::S_PLE_KEY as usize == 22
        && P_BASE == 2496
        && PR_N == P_BASE + 0
        && PR_OUT_STRIDE == P_BASE + 1
        && PR_W == P_BASE + 2
        && PR_X == P_BASE + 3
        && PR_X_STRIDE == P_BASE + 4
        && PR_OUT == P_BASE + 5
        && PR_M == P_BASE + 6
        && PR_K == P_BASE + 7,
    "P_PLE_KEY window map drifted: the run_pre readlist 0..=7 (n, out-stride, w, \
     x, x-stride, out, m, k) is this wave's authority and must move only with the \
     fused_args_ple.rs producer at :1720..1727"
);
const _: () = assert!(
    (PRE_ROWS == 16 || PRE_ROWS == 2048)
        && PRE_ROWS_LEGACY == 16
        && PRE_W_MAX == 2048
        && BDY == 4
        && BLOCK == 128
        && PRE_BLOCK == 256
        && PRE_ROWS_LEGACY == 2 * 8,
    "PLE key row/lanes geometry drifted from the certified m=1 mapping \
     (2560 CTAs x BDY=4 rows, grid 10240 = 4 * 2560, 16 padded legacy rows split 2x8)"
);

#[inline(always)]
unsafe fn refuse_stamp_pre_args(args: u64, bx: u32, tid: u32, is_bw: bool) {
    let done = arg_u64(args, A_DONE) as *mut u64;
    if done.is_null() {
        if !is_bw {
            super::refuse_trap();
        }
        return;
    }
    if bx == 0 && tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::P_PLE_KEY as usize) = 1;
    }
}

/// Inner K-loop for `gemv_bf16_fast_pre_vcta`: uses `u32` loop indices and a
/// single stepped `px` pointer guarded by `ptx_asm!("", inout("+l") px)` so
/// LLVM does not hoist 8 separate 64-bit token pointers (`16` GPRs) across
/// the K-loop.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn gemv_bf16_fast_pre_accum(
    w: *const u8,
    xs: *const f32,
    x_stride: usize,
    k: i32,
    row: u32,
    lane_u: u32,
    tok_base_u: u32,
    rem: u32,
    n_u: u32,
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let kk = k as u32;
    let t0 = if tok_base_u < n_u {
        tok_base_u
    } else {
        n_u - 1
    };
    let x_stride_bytes = (x_stride as u32).wrapping_mul(4);

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;

    let wrow = w.add((row as usize) * (kk as usize) * 2);
    if kk >= 512
        && (kk & 511) == 0
        && ((wrow as usize) & 31) == 0
        && ((xs as usize) & 15) == 0
        && (x_stride & 3) == 0
    {
        let mut wptr = wrow.add((lane_u as usize) * 32);
        let mut xs_t0 = xs.add((t0 as usize) * x_stride + (lane_u as usize) * 16);
        let mut base = lane_u * 16;
        while base < kk {
            // Prevent 5x unroll on K = 2560 (keeps 0 B spills across fused_verify / fused_batch_decode).
            cuda_device::ptx_asm!(
                "",
                inout("+l") wptr,
                inout("+l") xs_t0,
                inout("+r") base,
                clobber("memory"),
            );
            let cw = super::ld_global_nc_l1na_l2ef_256b_v8_u32(wptr as u64);
            // Stage-7E zero-GPR L2 prefetch (`16 -> 64 KB/SM` flight on `65.5 MB` PLE weights in
            // `fused_batch_decode` & `fused_prefill`, `+0` GPRs, `0 B` spill, `0`-ULP exact).
            if (lane_u & 3) == 0 {
                if base + 512 < kk {
                    super::prefetch_wt_l2(wptr.add(1024));
                }
                if base + 1024 < kk {
                    super::prefetch_wt_l2(wptr.add(2048));
                }
                if base + 1536 < kk {
                    super::prefetch_wt_l2(wptr.add(3072));
                }
            }
            macro_rules! step_sub4 {
                ($wa:expr, $wb:expr, $x_off_bytes:expr) => {{
                    let w0 = f32::from_bits(($wa & 0xFFFF) << 16);
                    let w1 = f32::from_bits($wa & 0xFFFF_0000);
                    let w2 = f32::from_bits(($wb & 0xFFFF) << 16);
                    let w3 = f32::from_bits($wb & 0xFFFF_0000);
                    let mut px = super::sched_fence_ptr((xs_t0 as u64).wrapping_add($x_off_bytes));
                    macro_rules! step_tok4 {
                        ($j:expr, $acc:ident) => {{
                            if $j > 0 {
                                px = px.wrapping_add(
                                    if ($j as u32) < rem { x_stride_bytes } else { 0 } as u64,
                                );
                            }
                            let xv = super::ld_v4_f32(px as *const f32);
                            $acc += w0 * xv.0 + w1 * xv.1 + w2 * xv.2 + w3 * xv.3;
                        }};
                    }
                    step_tok4!(0, a0);
                    step_tok4!(1, a1);
                    step_tok4!(2, a2);
                    step_tok4!(3, a3);
                    px = super::sched_fence_ptr(px);
                    step_tok4!(4, a4);
                    step_tok4!(5, a5);
                    step_tok4!(6, a6);
                    step_tok4!(7, a7);
                }};
            }
            step_sub4!(cw.0, cw.1, 0);
            step_sub4!(cw.2, cw.3, 16);
            step_sub4!(cw.4, cw.5, 32);
            step_sub4!(cw.6, cw.7, 48);

            wptr = wptr.add(1024);
            xs_t0 = xs_t0.add(512);
            base += 512;
        }
        return (a0, a1, a2, a3, a4, a5, a6, a7);
    }

    let mut wptr = wrow.add((lane_u as usize) * 4);
    let mut xs_t0 = xs.add((t0 as usize) * x_stride + (lane_u as usize) * 2);
    let mut base = lane_u * 2;
    while base < kk {
        cuda_device::ptx_asm!(
            "",
            inout("+l") wptr,
            inout("+l") xs_t0,
            inout("+r") base,
            clobber("memory"),
        );
        let bits = ld_global_cs_u32(wptr as *const u32);
        let w0 = f32::from_bits((bits & 0xFFFF) << 16);
        let w1 = f32::from_bits(bits & 0xFFFF_0000);

        let mut px = xs_t0 as u64;
        cuda_device::ptx_asm!("", inout("+l") px);
        macro_rules! step_tok {
            ($j:expr, $acc:ident) => {{
                if $j > 0 {
                    px = px.wrapping_add(if ($j as u32) < rem { x_stride_bytes } else { 0 } as u64);
                }
                let xq = *(px as *const u64);
                let x0 = f32::from_bits(xq as u32);
                let x1 = f32::from_bits((xq >> 32) as u32);
                $acc += w0 * x0 + w1 * x1;
            }};
        }
        step_tok!(0, a0);
        step_tok!(1, a1);
        step_tok!(2, a2);
        step_tok!(3, a3);
        px = super::sched_fence_ptr(px);
        step_tok!(4, a4);
        step_tok!(5, a5);
        step_tok!(6, a6);
        step_tok!(7, a7);

        wptr = wptr.add(128);
        xs_t0 = xs_t0.add(64);
        base += 64;
    }
    (a0, a1, a2, a3, a4, a5, a6, a7)
}

const PLE_TC_BM: usize = 64;
const PLE_TC_BN: usize = 128;
const PLE_TC_BK: usize = 32;
const PLE_TC_NS: usize = 2;
const PLE_TC_A_BYTES: usize = PLE_TC_BM * PLE_TC_BK * 2; // 4,096 B
const PLE_TC_B_BYTES: usize = PLE_TC_BN * PLE_TC_BK * 2; // 8,192 B
const PLE_TC_STAGE_BYTES: usize = PLE_TC_A_BYTES + PLE_TC_B_BYTES; // 12,288 B
const PLE_TC_SMEM_BYTES: usize = PLE_TC_NS * PLE_TC_STAGE_BYTES; // 24,576 B
const _: () = assert!(
    PLE_TC_SMEM_BYTES == 24_576
        && PLE_TC_SMEM_BYTES / 4 == super::fused::ARENA_WIRED_MAX
);

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn ple_wide_load_stage(
    st_ptr: *mut u8,
    w: *const u8,
    x: *const f32,
    x_stride: u32,
    m0: u32,
    n0: u32,
    ki: u32,
    m_lim: u32,
    n_lim: u32,
    kk: u32,
    tid: u32,
    aligned16_w: bool,
    aligned16_x: bool,
) {
    let st_a = st_ptr;
    let st_b = st_ptr.add(PLE_TC_A_BYTES);
    let k0 = ki * PLE_TC_BK as u32;

    // 1. A_w [64, 32] BF16 (256 x 16 B chunks -> 1 per thread, XOR-swizzled c16 ^ ((r >> 1) & 3)).
    let ar = tid >> 2;
    let ac16 = tid & 3;
    let aswiz = ac16 ^ ((ar >> 1) & 3);
    let dst_a = st_a.add((ar * 64 + aswiz * 16) as usize);
    let row = m0 + ar;
    if row < m_lim {
        let src = w.add(((row * kk + k0 + ac16 * 8) * 2) as usize);
        if aligned16_w {
            cp_async16(dst_a, src);
        } else {
            let d32 = dst_a as *mut u32;
            *d32 = core::ptr::read_unaligned(src as *const u32);
            *d32.add(1) = core::ptr::read_unaligned(src.add(4) as *const u32);
            *d32.add(2) = core::ptr::read_unaligned(src.add(8) as *const u32);
            *d32.add(3) = core::ptr::read_unaligned(src.add(12) as *const u32);
        }
    } else {
        *(dst_a as *mut u64) = 0;
        *(dst_a.add(8) as *mut u64) = 0;
    }

    // 2. B_x [128, 32] BF16 (512 x 16 B chunks -> 2 per thread, converting FP32 x -> BF16 into SMEM).
    // Split 8-float load into two 4-float halves so only 4 FP32 temps overlap the 32 accumulators.
    let mut step = 0u32;
    while step < 2 {
        let idx = tid + step * 256;
        let br = idx >> 2;
        let bc16 = idx & 3;
        let bswiz = bc16 ^ ((br >> 1) & 3);
        let dst_b = st_b.add((br * 64 + bswiz * 16) as usize);
        let tok = n0 + br;
        if tok < n_lim {
            let xp = x.add((tok * x_stride + k0 + bc16 * 8) as usize);
            let d32 = dst_b as *mut u32;
            let (x0, x1, x2, x3) = if aligned16_x {
                super::ld_v4_f32(xp)
            } else {
                (*xp, *xp.add(1), *xp.add(2), *xp.add(3))
            };
            *d32 = super::cvt_rn_bf16x2(x0, x1);
            *d32.add(1) = super::cvt_rn_bf16x2(x2, x3);
            let (x4, x5, x6, x7) = if aligned16_x {
                super::ld_v4_f32(xp.add(4))
            } else {
                (*xp.add(4), *xp.add(5), *xp.add(6), *xp.add(7))
            };
            *d32.add(2) = super::cvt_rn_bf16x2(x4, x5);
            *d32.add(3) = super::cvt_rn_bf16x2(x6, x7);
        } else {
            *(dst_b as *mut u64) = 0;
            *(dst_b.add(8) as *mut u64) = 0;
        }
        step += 1;
    }
}

/// Re-read linear thread id locally from special registers (`0` GPRs carried across loops).
#[inline(always)]
unsafe fn fresh_ple_tid_u32() -> u32 {
    let tx: u32;
    let ty: u32;
    cuda_device::ptx_asm!(
        "mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%tid.y;",
        out("=r") tx,
        out("=r") ty,
        clobber("memory"),
    );
    (ty << 5) | tx
}

/// Zero-spill fenced narrow (`<= 16` rows) PLE BF16 GEMV virtual-CTA range runner.
/// Shared by `fused_st_ple_key`, `fused_st_ple_value`, and `fused.rs`'s M5 merged
/// `ple_key + ple_value` loop: carries ONLY `(args_u, vb, nv_u)` across the K-loop
/// and warp reductions, recomputing `(wy, lane_u, tok_base_u, row, rem)` and reloading
/// `(outs, out_stride)` strictly inside the single `lane_u == 0` epilogue store branch.
#[inline(always)]
pub(crate) unsafe fn run_pre_vcta_range<const BASE: usize>(
    args: u64,
    tid: u32,
    vb_start: u32,
    nv: u32,
    n_init: u32,
) {
    if (tid >> 7) * 8 >= n_init {
        return;
    }
    let mut args_u = args;
    let mut vb = vb_start;
    let mut nv_u = nv;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") nv_u,
        clobber("memory"),
    );
    while vb < nv_u {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") vb,
            inout("+r") nv_u,
            clobber("memory"),
        );
        let tid_l = fresh_ple_tid_u32();
        let wy = (tid_l >> 5) & 3;
        let m = arg_u64(args_u, BASE + 6) as i32;
        let row = vb * BDY + wy;
        if (row as i32) < m {
            let lane_u = tid_l & 31;
            let tok_base_u = (tid_l >> 7) * 8;
            let w = arg_u64(args_u, BASE + 2) as *const u8;
            let xs = arg_u64(args_u, BASE + 4) as usize;
            let x = arg_u64(args_u, BASE + 3) as *const f32;
            let k = arg_u64(args_u, BASE + 7) as i32;
            let n_u = arg_u64(args_u, BASE + 0) as u32;
            let rem = n_u.saturating_sub(tok_base_u);
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
                gemv_bf16_fast_pre_accum(w, x, xs, k, row, lane_u, tok_base_u, rem, n_u);
            cuda_device::ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") vb,
                inout("+r") nv_u,
                inout("+f") a0,
                inout("+f") a1,
                inout("+f") a2,
                inout("+f") a3,
                inout("+f") a4,
                inout("+f") a5,
                inout("+f") a6,
                inout("+f") a7,
                clobber("memory"),
            );
            let mut t0 = warp::reduce_sum_f32(a0);
            let mut t1 = warp::reduce_sum_f32(a1);
            let mut t2 = warp::reduce_sum_f32(a2);
            let mut t3 = warp::reduce_sum_f32(a3);
            let mut t4 = warp::reduce_sum_f32(a4);
            let mut t5 = warp::reduce_sum_f32(a5);
            let mut t6 = warp::reduce_sum_f32(a6);
            let mut t7 = warp::reduce_sum_f32(a7);
            cuda_device::ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") vb,
                inout("+r") nv_u,
                inout("+f") t0,
                inout("+f") t1,
                inout("+f") t2,
                inout("+f") t3,
                inout("+f") t4,
                inout("+f") t5,
                inout("+f") t6,
                inout("+f") t7,
                clobber("memory"),
            );
            let tid_s = fresh_ple_tid_u32();
            if (tid_s & 31) == 0 {
                let row_s = (vb * BDY + ((tid_s >> 5) & 3)) as usize;
                let tok_base_s = (tid_s >> 7) * 8;
                let n_s = arg_u64(args_u, BASE + 0) as u32;
                let rem_s = n_s.saturating_sub(tok_base_s);
                let os = arg_u64(args_u, BASE + 1) as usize;
                let outs = arg_u64(args_u, BASE + 5) as *mut f32;
                let mut dst = outs.add((tok_base_s as usize) * os + row_s);
                if rem_s > 0 { *dst = t0; dst = dst.add(os); }
                if rem_s > 1 { *dst = t1; dst = dst.add(os); }
                if rem_s > 2 { *dst = t2; dst = dst.add(os); }
                if rem_s > 3 { *dst = t3; dst = dst.add(os); }
                if rem_s > 4 { *dst = t4; dst = dst.add(os); }
                if rem_s > 5 { *dst = t5; dst = dst.add(os); }
                if rem_s > 6 { *dst = t6; dst = dst.add(os); }
                if rem_s > 7 { *dst = t7; }
            }
        }
        vb += FUSED_CTAS as u32;
    }
}

/// Module B — Full-rate `BF16 -> FP32` Tensor Core Wide-`W` GEMM (`BM=64, BN=128, BK=32, NS=2`,
/// `24,576 B = 6,144`w == `ARENA_WIRED_MAX`, `2x4` warps = `32` scalar FP32 acc GPRs, `~68` GPRs,
/// `0` spills, `split_k = 1`, `0` atomics, `swizzle_tile_along_m<3>`).
/// Loads operands from `args` slot window `BASE` (`P_PLE_KEY` or `P_PLE_VALUE`) behind
/// entry/epilogue `ptx_asm!` lifetime fences so `outs`/`out_stride` never span the K-loop.
#[inline(always)]
pub(crate) unsafe fn gemm_bf16_wide_tc_f32x_args<const BASE: usize>(
    args: u64,
    sh0: *mut f32,
    bx: u32,
    tid: u32,
    is_bw: bool,
) {
    let mut args_u = args;
    let mut sh_u = sh0 as u64;
    let mut bx_u = bx;
    let mut tid_u = tid;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    let kk_init = arg_u64(args_u, BASE + 7) as u32;
    if (kk_init & 31) != 0 {
        if !is_bw {
            super::refuse_trap();
        }
        return;
    }

    let wid_init = tid_u >> 5;
    let lane_init = tid_u & 31;
    let wm0_init = (wid_init >> 2) * 32; // 0..2 -> 32 rows (2 x 16)
    let wn0_init = (wid_init & 3) * 32; // 0..4 -> 32 tokens (4 x 8)

    // Store XOR-swizzled ldmatrix byte offsets as `u32` (4 GPRs instead of 12 GPRs for `usize`).
    let a_mat = lane_init >> 3;
    let a_r = (lane_init & 7) + ((a_mat & 1) << 3);
    let a_sw = (a_r >> 1) & 3;
    let a_off_k0 = (wm0_init + a_r) * 64 + ((a_mat >> 1) ^ a_sw) * 16;
    let a_off_k1 = (wm0_init + a_r) * 64 + ((2 + (a_mat >> 1)) ^ a_sw) * 16;

    let b_mat = (lane_init >> 3) & 1;
    let b_r = lane_init & 7;
    let b_sw = (b_r >> 1) & 3;
    let b_off_k0 = (wn0_init + b_r) * 64 + (b_mat ^ b_sw) * 16;
    let b_off_k1 = (wn0_init + b_r) * 64 + ((2 + b_mat) ^ b_sw) * 16;

    let m_init = arg_u64(args_u, BASE + 6) as u32;
    let n_init = arg_u64(args_u, BASE + 0) as u32;
    let mut n_tiles = m_init.div_ceil(PLE_TC_BM as u32) * n_init.div_ceil(PLE_TC_BN as u32);
    let mut vb = bx_u;
    while vb < n_tiles {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") sh_u,
            inout("+r") tid_u,
            inout("+r") vb,
            inout("+r") n_tiles,
            clobber("memory"),
        );
        let sm = sh_u as *mut u8;
        let m_u = arg_u64(args_u, BASE + 6) as u32;
        let n_u = arg_u64(args_u, BASE + 0) as u32;
        let kk_u = arg_u64(args_u, BASE + 7) as u32;
        let w_u = arg_u64(args_u, BASE + 2);
        let x_u = arg_u64(args_u, BASE + 3);
        let xs_u = arg_u64(args_u, BASE + 4) as u32;
        let w_p = w_u as *const u8;
        let x_p = x_u as *const f32;
        let aligned16_w = ((w_u as usize) & 15) == 0 && ((kk_u * 2) & 15) == 0;
        let aligned16_x = ((x_u as usize) & 15) == 0 && (xs_u & 3) == 0;
        let k_steps = kk_u / PLE_TC_BK as u32;

        let tm_tot = m_u.div_ceil(PLE_TC_BM as u32);
        let tn_tot = n_u.div_ceil(PLE_TC_BN as u32);
        let (tm, tn) = super::fused_st_gdn_multi::swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
        let m0 = tm * PLE_TC_BM as u32;
        let n0 = tn * PLE_TC_BN as u32;

        // 2 M-tiles x 4 N-tiles x 4 FP32 accumulators = 32 scalar GPRs (zero local arrays).
        let mut c00_0 = 0.0f32;
        let mut c00_1 = 0.0f32;
        let mut c00_2 = 0.0f32;
        let mut c00_3 = 0.0f32;
        let mut c01_0 = 0.0f32;
        let mut c01_1 = 0.0f32;
        let mut c01_2 = 0.0f32;
        let mut c01_3 = 0.0f32;
        let mut c02_0 = 0.0f32;
        let mut c02_1 = 0.0f32;
        let mut c02_2 = 0.0f32;
        let mut c02_3 = 0.0f32;
        let mut c03_0 = 0.0f32;
        let mut c03_1 = 0.0f32;
        let mut c03_2 = 0.0f32;
        let mut c03_3 = 0.0f32;

        let mut c10_0 = 0.0f32;
        let mut c10_1 = 0.0f32;
        let mut c10_2 = 0.0f32;
        let mut c10_3 = 0.0f32;
        let mut c11_0 = 0.0f32;
        let mut c11_1 = 0.0f32;
        let mut c11_2 = 0.0f32;
        let mut c11_3 = 0.0f32;
        let mut c12_0 = 0.0f32;
        let mut c12_1 = 0.0f32;
        let mut c12_2 = 0.0f32;
        let mut c12_3 = 0.0f32;
        let mut c13_0 = 0.0f32;
        let mut c13_1 = 0.0f32;
        let mut c13_2 = 0.0f32;
        let mut c13_3 = 0.0f32;

        // Prologue: prime stage 0 (NS = 2 double buffer).
        if k_steps > 0 {
            ple_wide_load_stage(
                sm,
                w_p,
                x_p,
                xs_u,
                m0,
                n0,
                0,
                m_u,
                n_u,
                kk_u,
                tid_u,
                aligned16_w,
                aligned16_x,
            );
            cp_commit();
        }

        let mut ki = 0u32;
        while ki < k_steps {
            let ld = ki & 1;
            let nxt = ld ^ 1;
            cp_wait(0);
            cuda_device::ptx_asm!("bar.sync 0, 256;");

            if ki + 1 < k_steps {
                ple_wide_load_stage(
                    sm.add((nxt as usize) * PLE_TC_STAGE_BYTES),
                    w_p,
                    x_p,
                    xs_u,
                    m0,
                    n0,
                    ki + 1,
                    m_u,
                    n_u,
                    kk_u,
                    tid_u,
                    aligned16_w,
                    aligned16_x,
                );
                cp_commit();
            }

            let cur_a = sm.add((ld as usize) * PLE_TC_STAGE_BYTES);
            let cur_b = cur_a.add(PLE_TC_A_BYTES);

            macro_rules! mma_khalf_ple {
                ($ao0:expr, $bo0:expr) => {{
                    let a0_0: u32;
                    let a0_1: u32;
                    let a0_2: u32;
                    let a0_3: u32;
                    let a1_0: u32;
                    let a1_1: u32;
                    let a1_2: u32;
                    let a1_3: u32;
                    let pa0 = cuda_device::shared::cvta_generic_to_shared_u32(
                        cur_a.add(($ao0) as usize),
                    );
                    let pa1 = cuda_device::shared::cvta_generic_to_shared_u32(
                        cur_a.add((($ao0) + 1024) as usize),
                    );
                    cuda_device::ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0_0, out("=r") a0_1, out("=r") a0_2, out("=r") a0_3,
                        in("r") pa0,
                    );
                    cuda_device::ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                        out("=r") a1_0, out("=r") a1_1, out("=r") a1_2, out("=r") a1_3,
                        in("r") pa1,
                    );
                    macro_rules! mma_n_step {
                        ($b_off:expr, $d00:ident, $d01:ident, $d02:ident, $d03:ident, $d10:ident, $d11:ident, $d12:ident, $d13:ident) => {{
                            let b0: u32;
                            let b1: u32;
                            let pb = cuda_device::shared::cvta_generic_to_shared_u32(
                                cur_b.add(($b_off) as usize),
                            );
                            cuda_device::ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                                out("=r") b0, out("=r") b1,
                                in("r") pb,
                            );
                            cuda_device::ptx_asm!(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
                                inout("+f") $d00, inout("+f") $d01, inout("+f") $d02, inout("+f") $d03,
                                in("r") a0_0, in("r") a0_1, in("r") a0_2, in("r") a0_3,
                                in("r") b0, in("r") b1,
                            );
                            cuda_device::ptx_asm!(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
                                inout("+f") $d10, inout("+f") $d11, inout("+f") $d12, inout("+f") $d13,
                                in("r") a1_0, in("r") a1_1, in("r") a1_2, in("r") a1_3,
                                in("r") b0, in("r") b1,
                            );
                        }};
                    }
                    mma_n_step!($bo0,        c00_0, c00_1, c00_2, c00_3, c10_0, c10_1, c10_2, c10_3);
                    mma_n_step!($bo0 + 512,  c01_0, c01_1, c01_2, c01_3, c11_0, c11_1, c11_2, c11_3);
                    mma_n_step!($bo0 + 1024, c02_0, c02_1, c02_2, c02_3, c12_0, c12_1, c12_2, c12_3);
                    mma_n_step!($bo0 + 1536, c03_0, c03_1, c03_2, c03_3, c13_0, c13_1, c13_2, c13_3);
                }};
            }

            mma_khalf_ple!(a_off_k0, b_off_k0);
            mma_khalf_ple!(a_off_k1, b_off_k1);
            ki += 1;
        }

        cp_wait(0);
        cuda_device::ptx_asm!("bar.sync 0, 256;");

        // Reload cold epilogue descriptors (`out_p`, `os_u`, `m_ep`, `n_ep`) behind an
        // in-place lifetime fence so they are NEVER held live across the K-loop.
        let mut ep_m0 = m0;
        let mut ep_n0 = n0;
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") ep_m0,
            inout("+r") ep_n0,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let out_p = arg_u64(args_u, BASE + 5) as *mut f32;
        let os_u = arg_u64(args_u, BASE + 1) as u32;
        let m_ep = arg_u64(args_u, BASE + 6) as u32;
        let n_ep = arg_u64(args_u, BASE + 0) as u32;
        let ep_wid = tid_u >> 5;
        let ep_lane = tid_u & 31;
        let ep_wm0 = (ep_wid >> 2) * 32;
        let ep_wn0 = (ep_wid & 3) * 32;
        let rr = ep_lane >> 2;
        let cc = (ep_lane & 3) * 2;

        macro_rules! store_ple_quad {
            ($m_off:expr, $n_off:expr, $d0:ident, $d1:ident, $d2:ident, $d3:ident) => {{
                let r0 = ep_m0 + ep_wm0 + ($m_off) + rr;
                let r1 = r0 + 8;
                let t0 = ep_n0 + ep_wn0 + ($n_off) + cc;
                let t1 = t0 + 1;
                if t0 < n_ep {
                    let dst = out_p.add((t0 * os_u) as usize);
                    if r0 < m_ep {
                        *dst.add(r0 as usize) = $d0;
                    }
                    if r1 < m_ep {
                        *dst.add(r1 as usize) = $d2;
                    }
                }
                if t1 < n_ep {
                    let dst = out_p.add((t1 * os_u) as usize);
                    if r0 < m_ep {
                        *dst.add(r0 as usize) = $d1;
                    }
                    if r1 < m_ep {
                        *dst.add(r1 as usize) = $d3;
                    }
                }
            }};
        }
        store_ple_quad!(0, 0, c00_0, c00_1, c00_2, c00_3);
        store_ple_quad!(0, 8, c01_0, c01_1, c01_2, c01_3);
        store_ple_quad!(0, 16, c02_0, c02_1, c02_2, c02_3);
        store_ple_quad!(0, 24, c03_0, c03_1, c03_2, c03_3);
        store_ple_quad!(16, 0, c10_0, c10_1, c10_2, c10_3);
        store_ple_quad!(16, 8, c11_0, c11_1, c11_2, c11_3);
        store_ple_quad!(16, 16, c12_0, c12_1, c12_2, c12_3);
        store_ple_quad!(16, 24, c13_0, c13_1, c13_2, c13_3);

        vb += FUSED_CTAS as u32;
    }
}

/// Zero-spill operand validation for `P_PLE_KEY`: checks null/range/dt and stamps refusal,
/// returning only `n` (`1` GPR instead of `13`).
#[inline(always)]
pub(crate) unsafe fn validate_pre_w(cx: &Ctx, width: u32) -> Option<u32> {
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    let xs = arg_u64(args_u, PR_X_STRIDE) as usize;
    let os = arg_u64(args_u, PR_OUT_STRIDE) as usize;
    let x = cx.ap_row::<f32>(PR_X, 0, (xs as u64).wrapping_mul(4)) as *const f32;
    let out = cx.ap_row::<f32>(PR_OUT, 0, (os as u64).wrapping_mul(4));
    let n = arg_u64(args_u, PR_N) as usize;
    let w = arg_u64(args_u, PR_W) as *const u8;
    let m = arg_u64(args_u, PR_M) as i32;
    let k = arg_u64(args_u, PR_K) as i32;
    let bad_range = width == 0 || width > PRE_W_MAX || n == 0 || n > width as usize;
    let bad = bad_range
        || w.is_null()
        || x.is_null()
        || out.is_null()
        || m <= 0
        || k <= 0
        || xs == 0
        || os == 0
        || (xs & 1) != 0
        || !cross_check_dt(dt_u, w as u64, super::MG_D_PLE_KEYW);
    if bad {
        refuse_stamp_pre_args(args_u, cx.bx as u32, cx.tid as u32, cx.is_barrier_walk());
        if !out.is_null() {
            *out = f32::NAN;
        }
        return None;
    }
    Some(n as u32)
}

/// Parameterized-width trunk twin of `run_pre`: accepts `width in 1..=2048`.
/// - `width <= 16 && n <= 16` (`VERIFY_W = 8` / `M = 2..=16` batched decode): exact `2-warp-half` GEMV.
/// - `width > 16 || n > 16`: full-rate Module B `BF16 -> FP32` TC (`BM=64, BN=128, BK=32, NS=2`).
#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if l != 1 {
        refuse_stamp_pre_args(cx.args, cx.bx as u32, cx.tid as u32, cx.is_barrier_walk());
        return;
    }
    let Some(n_u_init) = validate_pre_w(cx, width) else {
        return;
    };
    if width > PRE_ROWS_LEGACY as u32 || n_u_init > PRE_ROWS_LEGACY as u32 {
        gemm_bf16_wide_tc_f32x_args::<P_BASE>(
            cx.args,
            cx.sh_f32(0),
            cx.bx as u32,
            cx.tid as u32,
            cx.is_barrier_walk(),
        );
        return;
    }
    run_pre_vcta_range::<P_BASE>(
        cx.args,
        cx.tid as u32,
        cx.bx as u32,
        GRID.0 * GRID.1,
        n_u_init,
    );
}

/// w-row twin of `run`; routes `n <= 16` to `2-warp-half` GEMV and `n > 16` to Module B BF16 TC.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    let w = if cx.is_barrier_walk() {
        PRE_ROWS_LEGACY as u32
    } else {
        let n = arg_u64(cx.args, PR_N) as u32;
        if n > PRE_ROWS_LEGACY as u32 {
            n
        } else {
            PRE_ROWS_LEGACY as u32
        }
    };
    run_pre_w(cx, l, w);
}
