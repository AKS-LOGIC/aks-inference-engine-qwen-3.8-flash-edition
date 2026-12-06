// Stage `ple_value` (id S_PLE_VALUE = 23). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:2634 (fn gemv_bf16_fast, entry attr at
//   :2633, body 2635-2654), duplicated not modified. It is the B = 128 row-per-
//   CTA BF16 GEMV: 4 rows per CTA over blockDim.y, one warp per row, lane-strided
//   64-element (2 bf16) traversal and a full-warp butterfly
//   `warp::reduce_sum_f32`, lane 0 writes the row.
// Host call site: `attn_stages` (the mega/decode path) and `ple_device` (the
//   serial serving path) emit the identical statement, the second GEMV of the
//   l == 1 PLE block, immediately after the key GEMV:
//   `gemv_bf16_auto(model, &model.cm.ple_value, &model.d_ple_emb,
//    &model.d_ple_val, 2560, 2560)?;`
//   (LINE-NUMBER CAVEAT: native_engine.rs is under concurrent edit; anchor on
//   that call text, not on a line number.)
//   gemv_bf16_auto -> gemv_bf16_auto_stream computes
//   ks = ksplit_pick(2560, 2560) = 1 (ks_canonical: ctas = 640, want =
//   clamp(900/640) = 1, slices = 40 -> best = 1), so with no
//   AKS_PDL_PREFETCH weight stream (WeightStreamConfig::from_values;
//   `weight_stream` is only Some when that env opts in) it
//   takes the `if ks <= 1` branch and launches `f_gemv_bf16_fast`
//   (load_function("gemv_bf16_fast")) with
//   gemv_bf16_cfg(2560) = grid (640,1,1) x block (32,4,1). This port covers that
//   branch, which is the certified default decode path.
//   (Host references are by function/statement name, not line number:
//   native_engine.rs is under concurrent edit and its numbers drift.)
// MISSING ARMS (documented, not implemented -- never invented here):
//   * ks > 1 (split-K partials + `gemv_red`) has no representation: no `ks`
//     slot, no partials slot. Unreachable for (2560, 2560), which pins ks = 1.
//   * Verify/batch dispatch is `gemm_bf16_batch` at ((640, g, 1), (32,4,1));
//     per row it is the same lane*2 / stride-64 walk and the same single warp
//     tree, but it indexes the token off blockIdx_y and writes token-major.
//     The fused program is one row: bind d_ple_emb / d_ple_val, not b.ple_*.
//   * DO NOT copy `gemm_bf16_batch_nt` (main.rs:4126) -- `base = lane*4`,
//     `base += 128`, four-product accumulator. Different association, so not
//     bitwise. Only `gemv_bf16_fast` is the wired form.
// ARG PLAN (slot -> host expression that produces the value), slots start at
//   S_PLE_VALUE * ARG_STRIDE = 23 * 64 = 1472 (window [1472, 1536)):
//   +0 -> model.cm.ple_value.device_ptr()      (w: BF16 row-major [2560,2560],
//                                                  cm is CudaSlice<u8>, read as
//                                                  *const u8, row stride k*2 bytes)
//   +1 -> model.d_ple_emb.device_ptr()         (x: f32[2560], the PLE gather
//                                                  output for this token)
//   +2 -> model.d_ple_val.device_ptr()         (out: f32[2560])
//   +3 -> 2560u64                              (m, loaded as i32)
//   +4 -> 2560u64                              (k, loaded as i32)
//   All five are STATIC device pointers/constants -- no per-token re-upload. The
//   dt equivalents already exist (dt[57] w, dt[41] x, dt[43] out) but the stage
//   contract reads operands from the args blob, so the host builder mirrors them.
// GRID (640,1,1) BLOCK 128, SH_F32 = 0 (the original uses no shared memory).
//   Original block was (32,4,1) = 128 threads, so the body runs under
//   `if cx.tid >= 128 { return; }` and nothing else changes: with the fused
//   launch (32,8,1), cx.tid = threadIdx_y*32 + threadIdx_x, so for tid < 128,
//   lane = tid & 31 is the original threadIdx_x and wy = tid >> 5 is the
//   original threadIdx_y (and therefore the original warp id). 640 virtual CTAs
//   replay over 376 fused CTAs: vb = cx.bx, vb += 376. The original
//   `blockDim_y` row factor is the constant ROWS = 4, NOT the hardware
//   blockDim_y, which is 8 in the fused launch -- reading it from the hardware
//   would double the row stride and is the one way to silently break this stage.
//   The body has no barrier at all, so no sync_threads / sync_n appears (and
//   none may be added: the tid guard returns from `run`, not from the kernel,
//   so the stage's own `bar.sync 2` pair in stage_sync is still reached by all
//   256 threads). `if (row as i32) < m` is warp-uniform (row depends only on ox
//   and wy), so the full-warp shuffle tree in warp::reduce_sum_f32 stays
//   converged and the reduction order is bit-identical. With m = 2560 = 640*4
//   the guard never truncates a CTA.
// l IS the layer index and this stage self-gates on `l == 1` (added here, wave-2
//   slice 21). The header used to claim l was "unused" because `attn_stages`
//   gates the whole PLE block on l == 1 and `fused_decode` does the same
//   (`fused.rs`: `if l == 1 { ... ple_value::run(&cx, l) ... }`), so the guard
//   never fires on the wired path and costs no boundary (the lead's `b!()` is
//   paid regardless). It is there for the unwired case the certificates warn
//   about: a caller that hoists the block out of the l == 1 arm, or a verify
//   replay, would otherwise rewrite d_ple_val from a STALE d_ple_emb gather row
//   -- a silently wrong value, not a crash. Same argument as ids 6/7 (GDN
//   conv/hist), whose in-kernel branch gate is still missing: see the report.
//   Wiring constraint, not an arithmetic defect: calling `run` on any other l
//   would rewrite d_ple_val from a stale gather row.
use super::*;
use super::fused::{Ctx, FUSED_CTAS};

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
unsafe fn refuse_stamp(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::S_PLE_VALUE as usize) = 1;
    }
}

pub const GRID: (u32, u32) = (640, 1);
pub const BLOCK: usize = 128;

const ARG_BASE: usize =
    super::fused::S_PLE_VALUE as usize * super::fused::ARG_STRIDE; // 23 * 64 = 1472
const A_W: usize = ARG_BASE + 0;
const A_X: usize = ARG_BASE + 1;
const A_OUT: usize = ARG_BASE + 2;
const A_M: usize = ARG_BASE + 3;
const A_K: usize = ARG_BASE + 4;

/// Original `blockDim_y` of the (32,4,1) launch: one CTA covers four rows.
/// A constant, never the fused hardware blockDim_y (which is 8).
const ROWS: usize = 4;

#[inline(always)]
unsafe fn cross_check(cx: &Ctx, slot: u64, dt_index: usize) -> bool {
    let dt = cx.dt as *const u64;
    if dt.is_null() {
        return true;
    }
    let d = *dt.add(dt_index);
    d == 0 || d == slot
}

#[inline(always)]
pub(crate) unsafe fn prep_decode(
    cx: &Ctx,
) -> Option<(*const u8, *const f32, *mut f32, i32, i32)> {
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    let fmt = arg_u64(args_u, A_FMT);
    let w = arg_u64(args_u, A_W) as *const u8;
    let x = arg_u64(args_u, A_X) as *const f32;
    let out = arg_u64(args_u, A_OUT) as *mut f32;
    let m = arg_u64(args_u, A_M) as i32;
    let k = arg_u64(args_u, A_K) as i32;
    let bad = fmt != PLE_VALUE_FMT_BF16
        || w.is_null()
        || x.is_null()
        || out.is_null()
        || m <= 0
        || k <= 0
        || !cross_check_dt(dt_u, w as u64, super::MG_D_PLE_VALW)
        || !cross_check_dt(dt_u, x as u64, super::MG_D_PLE_EMB)
        || !cross_check_dt(dt_u, out as u64, super::MG_D_PLE_VAL);
    if bad {
        refuse_stamp(cx);
        if !out.is_null() {
            *out = f32::NAN;
        }
        return None;
    }
    Some((w, x, out, m, k))
}

#[inline(always)]
unsafe fn run_unchecked(cx: &Ctx, l: u32) {
    // Self-gate, see the header: PLE is layer 1 only.
    if l != 1 { return; }
    let w = cx.ap::<u8>(A_W) as *const u8;
    let x = cx.ap::<f32>(A_X) as *const f32;
    let out = cx.ap::<f32>(A_OUT);
    let m = cx.a64(A_M) as i32;
    let k = cx.a64(A_K) as i32;
    // REFUSE-IF-ZERO + blob-vs-descriptor cross-check (wave-2 hazards 1/2,
    // kernel side; the full argument is in fused_st_ple_key.rs, which mirrors
    // this block). Slots 1472/1473/1474 must name the same three buffers the
    // descriptor table publishes as dt[57]/dt[41]/dt[43].
    if w.is_null() || x.is_null() || out.is_null() || m <= 0 || k <= 0 {
        refuse_stamp(cx);
        if !out.is_null() { *out = f32::NAN; }
        return;
    }
    if !cross_check(cx, w as u64, super::MG_D_PLE_VALW)
        || !cross_check(cx, x as u64, super::MG_D_PLE_EMB)
        || !cross_check(cx, out as u64, super::MG_D_PLE_VAL)
    {
        refuse_stamp(cx);
        *out = f32::NAN;
        return;
    }
    // Use all 8 warps/CTA (`376 * 8 = 3,008 >= 2,560` rows) so the entire 2560-row
    // projection completes in 1 single wave instead of 2 waves, with 0 SMEM, 0 barriers,
    // and 0-ULP bit-identical per-row reduction via `gemv_bf16_fast_vcta_sum`.
    let lane = (cx.tid & 31) as u32;
    let wy = cx.tid >> 5;
    let mut row = cx.bx * 8 + wy;
    let m_u = m as usize;
    while row < m_u {
        let total =
            super::fused_st_ple_key::gemv_bf16_fast_vcta_sum(w, x, k, lane, row as u32);
        if lane == 0 {
            *out.add(row) = total;
        }
        row += FUSED_CTAS * 8;
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    ple_value_bf16_auto(cx, l);
}

// ===========================================================================
// ARMB1 (PLAN-SATURATION-11 fleet gen2, lead-added unowned-ARM lane) -- the
// second operand FORM of stage `ple_value`: `ple_value_bf16`.
// ===========================================================================
/// The format tag of the operand the certified body reads: BF16 row-major with
/// row stride `k * 2` bytes (`+0` of the `S_PLE_VALUE` window). Pinned to 0 so an
/// unpublished selector word means exactly this form.
pub const PLE_VALUE_FMT_BF16: u64 = 0;

/// `S_PLE_VALUE` slot +5 (blob word 1477): the PLE value operand format tag,
/// inside this stage's own window and unpublished by the host today.
const A_FMT: usize = ARG_BASE + 5;

/// Refuse, do not misread: this stage's H3 refusal stamp plus the same poison
/// `run` uses for a bad operand (`d_ple_val[0] = NaN`), so an unsupported
/// operand format surfaces at the V4 hash gate instead of as a plausible row.
#[inline(always)]
unsafe fn bf16_form_refuse(cx: &Ctx) {
    refuse_stamp(cx);
    let out = cx.ap::<f32>(A_OUT);
    if !out.is_null() {
        *out = f32::NAN;
    }
}

/// Row ARMB1's arm: stage `ple_value` in the BF16 (pristine-triple) operand form.
/// `run` stays exactly as certified; this is the format-EXPLICIT entry PL3 selects
/// when the container descriptor says the PLE value projection is BF16, and which
/// refuses any other tag rather than reinterpreting foreign bytes as BF16.
///
/// # Safety
/// The contract of `run` (a live `Ctx` for this launch, operands published in the
/// `S_PLE_VALUE` window, `l` the layer index, called in the fused program's stage
/// slot), plus: `fmt` is the container's PLE value operand format tag as read by
/// the host, not a value invented in the kernel.
pub unsafe fn ple_value_bf16(cx: &Ctx, l: u32, fmt: u64) {
    if fmt != PLE_VALUE_FMT_BF16 {
        bf16_form_refuse(cx);
        return;
    }
    run_unchecked(cx, l);
}

/// The same arm with the format tag read from the operand blob (slot +5), for the
/// dispatch shape that keeps the selector in the frozen table rather than in a
/// per-stage host argument.
///
/// # Safety
/// As `ple_value_bf16`; the blob `cx` reads must be the one this launch was bound
/// against, which is the standing operand-table-frozen-at-load contract.
pub unsafe fn ple_value_bf16_auto(cx: &Ctx, l: u32) {
    let fmt = cx.a64(A_FMT);
    ple_value_bf16(cx, l, fmt);
}

// ===========================================================================
// WAVE11-P1 PF06 - `run_pre`: the PRE_W-row prefill twin (window P_PLE_VALUE = 40).
// ===========================================================================
// Same re-shape as fused_st_ple_key.rs's `run_pre`, on the 2560 x 2560
// `cm.ple_value` tensor: 13,107,200 B read once per 16-row chunk instead of 16
// times (209,715,200 B).
pub(crate) const P_BASE: usize =
    super::fused::P_PLE_VALUE as usize * super::fused::ARG_STRIDE; // 40 * 64
const PR_N: usize = P_BASE + 0;
const PR_OUT_STRIDE: usize = P_BASE + 1; // b.ple_val row stride = HIDDEN 2560
const PR_W: usize = P_BASE + 2;          // cm.ple_value (static, dt[57])
const PR_X: usize = P_BASE + 3;          // b.ple_emb tile base
const PR_X_STRIDE: usize = P_BASE + 4;   // HIDDEN 2560
const PR_OUT: usize = P_BASE + 5;        // b.ple_val tile base
const PR_M: usize = P_BASE + 6;          // 2560
const PR_K: usize = P_BASE + 7;          // 2560

const PRE_ROWS: usize = super::fused::PRE_W as usize;
const PRE_ROWS_LEGACY: usize = 16;
const PRE_W_MAX: u32 = 2048;
const PRE_BLOCK: usize = super::fused::FUSED_THREADS;
// W13-P40 job 3 (const assert, not a runtime mask): the live-row bound this
// stage masks against must stay the bound the host fill refuses outside of.
const _: () = assert!(
    super::fused::P_PLE_VALUE as usize == 40
        && P_BASE == 2560
        && PR_N == P_BASE + 0
        && PR_OUT_STRIDE == P_BASE + 1
        && PR_W == P_BASE + 2
        && PR_X == P_BASE + 3
        && PR_X_STRIDE == P_BASE + 4
        && PR_OUT == P_BASE + 5
        && PR_M == P_BASE + 6
        && PR_K == P_BASE + 7
);
const _: () = assert!(
    (PRE_ROWS == 16 || PRE_ROWS == 2048)
        && PRE_ROWS_LEGACY == 16
        && PRE_W_MAX == 2048
        && ROWS == 4
        && BLOCK == 128
        && PRE_BLOCK == 256
        && PRE_ROWS_LEGACY == 2 * 8
);

#[inline(always)]
unsafe fn cross_check_dt(dt_addr: u64, slot: u64, dt_index: usize) -> bool {
    let dt = dt_addr as *const u64;
    if dt.is_null() {
        return true;
    }
    let d = *dt.add(dt_index);
    d == 0 || d == slot
}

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
        *done.add(PART_OFF_REFUSE + super::fused::P_PLE_VALUE as usize) = 1;
    }
}

/// Zero-spill operand validation for `P_PLE_VALUE`: checks null/range/dt and stamps refusal,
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
        || !cross_check_dt(dt_u, w as u64, super::MG_D_PLE_VALW);
    if bad {
        refuse_stamp_pre_args(args_u, cx.bx as u32, cx.tid as u32, cx.is_barrier_walk());
        if !out.is_null() {
            *out = f32::NAN;
        }
        return None;
    }
    Some(n as u32)
}

/// 1-wave (`8` warps/CTA, `320` CTAs for `M = 2560`) narrow verify/decode fast path
/// for `1 <= n_u <= 4` on 32 B-aligned `K % 512 == 0` BF16 weights + 16 B-aligned `x`:
/// - `n_u == 1`: delegates to `gemv_bf16_fast_vcta_sum` (`DEPTH = 3` `LDG.256`, 1 warp reduce).
/// - `2 <= n_u <= 4`: runs `LDG.256` + L2 lookahead prefetches accumulating ONLY tokens `0..n_u`
///   (skipping inactive `t >= live_rows` loads, FMAs, and warp shuffles, `0`-ULP exact).
/// Returns `true` if handled, `false` to fall back to `run_pre_vcta_range`.
#[inline(always)]
unsafe fn try_run_pre_lo4_1wave(cx: &Ctx, n_u: u32) -> bool {
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut n_loc = n_u;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") n_loc,
        clobber("memory"),
    );
    let w = arg_u64(args_u, PR_W) as *const u8;
    let x = arg_u64(args_u, PR_X) as *const f32;
    let xs = arg_u64(args_u, PR_X_STRIDE) as usize;
    let mut m = arg_u64(args_u, PR_M) as u32;
    let k = arg_u64(args_u, PR_K) as u32;
    if k < 512
        || (k & 511) != 0
        || ((w as usize) & 31) != 0
        || ((x as usize) & 15) != 0
        || (xs & 3) != 0
    {
        return false;
    }

    let mut lane = tid_u & 31;
    let wy = tid_u >> 5;
    let mut row = bx_u * 8 + wy;
    if n_loc == 1 {
        let out = arg_u64(args_u, PR_OUT) as *mut f32;
        while row < m {
            let total = super::fused_st_ple_key::gemv_bf16_fast_vcta_sum(
                w, x, k as i32, lane, row,
            );
            if lane == 0 {
                *out.add(row as usize) = total;
            }
            row += (FUSED_CTAS as u32) * 8;
        }
        return true;
    }

    let x_stride_bytes = (xs as u32).wrapping_mul(4);
    while row < m {
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") row,
            inout("+r") m,
            inout("+r") n_loc,
            inout("+r") lane,
            clobber("memory"),
        );
        let w_base = arg_u64(args_u, PR_W) as *const u8;
        let x_base = arg_u64(args_u, PR_X) as *const f32;
        let kk = arg_u64(args_u, PR_K) as u32;
        let mut wptr = w_base.add((row as usize) * (kk as usize) * 2 + (lane as usize) * 32);
        let mut xptr = x_base.add((lane as usize) * 16);
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut base = lane * 16;
        while base < kk {
            cuda_device::ptx_asm!(
                "",
                inout("+l") wptr,
                inout("+l") xptr,
                inout("+r") base,
                clobber("memory"),
            );
            let cw = super::ld_global_nc_l1na_l2ef_256b_v8_u32(wptr as u64);
            if (lane & 3) == 0 {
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
            macro_rules! step_sub4_lo4 {
                ($wa:expr, $wb:expr, $x_off_bytes:expr) => {{
                    let w0 = f32::from_bits(($wa & 0xFFFF) << 16);
                    let w1 = f32::from_bits($wa & 0xFFFF_0000);
                    let w2 = f32::from_bits(($wb & 0xFFFF) << 16);
                    let w3 = f32::from_bits($wb & 0xFFFF_0000);
                    let mut px = (xptr as u64).wrapping_add($x_off_bytes);
                    let xv = super::ld_v4_f32(px as *const f32);
                    a0 += w0 * xv.0 + w1 * xv.1 + w2 * xv.2 + w3 * xv.3;
                    px = px.wrapping_add(x_stride_bytes as u64);
                    let xv = super::ld_v4_f32(px as *const f32);
                    a1 += w0 * xv.0 + w1 * xv.1 + w2 * xv.2 + w3 * xv.3;
                    if n_loc > 2 {
                        px = px.wrapping_add(x_stride_bytes as u64);
                        let xv = super::ld_v4_f32(px as *const f32);
                        a2 += w0 * xv.0 + w1 * xv.1 + w2 * xv.2 + w3 * xv.3;
                    }
                    if n_loc > 3 {
                        px = px.wrapping_add(x_stride_bytes as u64);
                        let xv = super::ld_v4_f32(px as *const f32);
                        a3 += w0 * xv.0 + w1 * xv.1 + w2 * xv.2 + w3 * xv.3;
                    }
                }};
            }
            step_sub4_lo4!(cw.0, cw.1, 0);
            step_sub4_lo4!(cw.2, cw.3, 16);
            step_sub4_lo4!(cw.4, cw.5, 32);
            step_sub4_lo4!(cw.6, cw.7, 48);
            wptr = wptr.add(1024);
            xptr = xptr.add(512);
            base += 512;
        }
        let t0 = warp::reduce_sum_f32(a0);
        let t1 = warp::reduce_sum_f32(a1);
        let t2 = if n_loc > 2 { warp::reduce_sum_f32(a2) } else { 0.0f32 };
        let t3 = if n_loc > 3 { warp::reduce_sum_f32(a3) } else { 0.0f32 };
        if lane == 0 {
            let os = arg_u64(args_u, PR_OUT_STRIDE) as usize;
            let outs = arg_u64(args_u, PR_OUT) as *mut f32;
            let mut dst = outs.add(row as usize);
            *dst = t0;
            dst = dst.add(os);
            *dst = t1;
            if n_loc > 2 {
                dst = dst.add(os);
                *dst = t2;
            }
            if n_loc > 3 {
                dst = dst.add(os);
                *dst = t3;
            }
        }
        row += (FUSED_CTAS as u32) * 8;
    }
    true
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
        super::fused_st_ple_key::gemm_bf16_wide_tc_f32x_args::<P_BASE>(
            cx.args,
            cx.sh_f32(0),
            cx.bx as u32,
            cx.tid as u32,
            cx.is_barrier_walk(),
        );
        return;
    }
    if n_u_init <= 4 && try_run_pre_lo4_1wave(cx, n_u_init) {
        return;
    }
    super::fused_st_ple_key::run_pre_vcta_range::<P_BASE>(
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
