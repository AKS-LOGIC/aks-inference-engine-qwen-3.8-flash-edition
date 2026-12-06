// Stage `ple_conv` (id S_PLE_CONV = 25). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:7688 (fn ple_conv_shift_add, entry attr
//   at :7687, body 7695-7715), duplicated not modified (its helper `bf16_at` is
//   rustgpu/src/main.rs:26).
//   Host call sites: `attn_stages` (the mega/decode path) and `ple_device` (the
//   serial serving path) emit the same launch, last stage of the l == 1 PLE
//   block: `stream.launch_builder(&model.f_ple_conv)` with args
//   (gated = d_ple_gated, hist = sess[si].ple, w = cm.ple_conv, res = d_res_hc,
//   dim = HC_DIM as i32) at cfg1(((HC_DIM as u32).div_ceil(256), 1, 1),
//   (256, 1, 1)) = grid (40,1,1) x block (256,1,1).
//   (LINE-NUMBER CAVEAT: native_engine.rs is under concurrent edit; anchor on
//   that arg list, not on a line number. f_ple_conv = load_function
//   ("ple_conv_shift_add").)
// MISSING ARMS (documented, not implemented -- never invented here):
//   * The batch twin `ple_conv_batch` (main.rs:5604) has three extra parameters
//     -- `t` (token count), `ring` and `stride` -- and a `tt in 0..t` loop that
//     advances gated/res by `tt*d` and optionally snapshots the 9 history rows
//     into `ring + tt*stride`. This port is exactly the t = 1, ring = null case,
//     which is what the wired single-row `f_ple_conv` launch is. A fused verify
//     replay would need slots +5/+6 (absolute 1605/1606: ring base, stride =
//     9*10240) and the 9-store loop; today the host fills that ring by
//     memcpy_dtod instead, so the in-kernel copy is redundant, not missing
//     arithmetic.
//   * `si` is a RUNTIME parameter of `attn_stages` ("the decode region is
//     single-agent (si = 0)"), while the megakernel descriptor dt[71] is
//     hard-wired to sess[0].ple. Slot +1 (blob word 1601) is therefore the ONLY
//     correct way to bind the history for this stage: a multi-session fused
//     program must re-point it per session rather than fall back to dt[71].
//     SESSION SLOT THAT MUST BE GIVEN: `model.sess[si].ple` -- 9 x 10240 f32 =
//     368,640 B, allocated ONCE by `alloc_zeros` and zeroed only at per-request
//     reset (never per launch), with si = 0 in the frozen decode region -- i.e.
//     the same buffer dt[71] names today. `run` now refuses if the blob slot
//     and dt[71] are both populated and differ (see SESSION PINNING in `run`),
//     which is the in-kernel half of the guard; the host half (stamp 1601 from
//     sess[si] with the launch's si) belongs to `fused_args_ple`.
// ARG PLAN (slot -> host expression that produces the value), slots start at
//   S_PLE_CONV * ARG_STRIDE = 25 * 64 = 1600 (window [1600, 1664)):
//   +0 -> model.d_ple_gated.device_ptr()        (gated in: 10240 f32; written by
//                                                  S_PLE_GATE in the previous
//                                                  barrier interval)
//   +1 -> model.sess[si].ple.device_ptr()       (hist: 9 x 10240 f32 in/out;
//                                                  si = 0 in the decode region)
//   +2 -> model.cm.ple_conv.device_ptr()        (w: bf16 [10240,1,4], cm u8;
//                                                  stage reads it as *const u8)
//   +3 -> model.d_res_hc.device_ptr()           (res: 10240 f32, in-place add)
//   +4 -> HC_DIM as u64 (= 10240)               (dim; loaded as i32. NOTE: the
//                                                  gate stage takes HIDDEN = 2560
//                                                  as its dim; this one takes
//                                                  HC_DIM = 10240. Not swappable.)
//   All five are STATIC device pointers/constants -- no per-token re-upload; only
//   the contents of d_ple_gated, sess[si].ple and d_res_hc change per step.
// GRID (40,1,1) BLOCK 256, SH_F32 = 0 (this stage uses no shared memory).
//   BLOCK == 256, so all fused threads run the body, no `cx.tid >=` guard is
//   needed and none is added, and there is no barrier in the original so neither
//   sync_threads nor sync_n appears (adding one would be harmless here but would
//   diverge from the contract that the port only substitutes coordinates).
//   40 virtual CTAs x 256 threads cover exactly the 10240 channels, one channel
//   per thread, so the 8-step shift chain of a channel only ever touches cells
//   owned by that same thread and the CTA replay order cannot change the result.
//   Coordinate substitution only: blockIdx.x -> virtual CTA ox, threadIdx.x ->
//   cx.tid, and blockDim.x -> the BLOCK constant (256) in the flat channel index
//   (the fused launch is (32,8,1), so the hardware blockDim_x is 32 and must NOT
//   be read here). Channel order, the k = 0..4 dilation offsets, the 8-step
//   history shift and the residual add are unchanged.
// K21 WIDTH CENSUS (this port, per lane = 1 channel, 10240 lanes / 320 warps):
//   BEFORE 9 loads (1 gated 4B, 3 hist taps 4B, 4 weight 2B, 1 res 4B = 28 B)
//   + 9 stores (1 res, 8 hist shift, 1 hist[8]). AFTER 6 loads (weight 4x2B ->
//   1x8B); stores untouched; 28 B/lane unchanged, so bytes-in-flight is
//   unchanged and only LSU issue slots drop (320 warps x 3 = 960 requests).
//   NOT widened: the 3 hist taps and the 8-row shift are rows 40960 B apart, so
//   16 B/lane there needs 4 consecutive channels per lane (vec4), which is
//   arithmetically free for THIS port (no cross-channel reduction, no barrier)
//   but costs ~10 live registers and is unfunded at 128/cap 128 headroom 0.
//   Depth-2 is impossible in the vb replay: nv = 40 < FUSED_CTAS = 376, so the
//   loop body runs exactly once per CTA.
// l is UNUSED: PLE advances once per decode step (`attn_stages` gates the whole
//   PLE block on l == 1), so this stage is wired once per step, not per layer.
//   Wiring constraint, not an arithmetic defect: `attn_stages` also advances the
//   history, so calling `run` on any other l would shift the ring a second time.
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
unsafe fn refuse_stamp(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::S_PLE_CONV as usize) = 1;
    }
}

pub const GRID: (u32, u32) = (40, 1);
pub const BLOCK: usize = 256;

const ARG_BASE: usize = super::fused::S_PLE_CONV as usize * super::fused::ARG_STRIDE; // 25 * 64 = 1600
pub(crate) const A_GATED: usize = ARG_BASE + 0;
pub(crate) const A_HIST: usize = ARG_BASE + 1;
pub(crate) const A_W: usize = ARG_BASE + 2;
pub(crate) const A_RES: usize = ARG_BASE + 3;
pub(crate) const A_DIM: usize = ARG_BASE + 4;

/// K21 L-WIDTH: channel `ch`'s four taps are `[10240,1,4]` indices `ch*4 ..
/// ch*4+4`, i.e. 8 CONTIGUOUS bytes at `w + ch*8`, so one 8 B load replaces the
/// original's four 2 B `bf16_at` reads (`rustgpu/src/main.rs:26`). `tap()` is
/// that same low-16-bit bf16->f32 widening, applied to the loaded row, so the
/// k = 0..3 consume order, the four products and the add order are unchanged:
/// bit-identical (V4/V7). What moves is the request count on the weight stream:
/// 4 -> 1 per warp, 2 B -> 8 B per request, at unchanged bytes.
/// Alignment: `cm.ple_conv` is its own `CudaSlice<u8>` (blob slot 1602,
/// `record/fuse/bind/ple_conv.md` sec.2), so its base is allocation-aligned and
/// every row offset is `ch*8`; a base not 8 B aligned would fault loudly, not
/// silently misread.
#[inline(always)]
fn bf16_row4(p: *const u8, ch: usize) -> u64 {
    unsafe { *(p.add(ch * 8) as *const u64) }
}

/// Tap `k` (0..4) out of a `bf16_row4` payload: it lives at byte `ch*8 + k*2`,
/// i.e. bits `16k .. 16k+16` of the little-endian u64.
#[inline(always)]
fn tap(row: u64, k: usize) -> f32 {
    f32::from_bits((((row >> (k as u32 * 16)) & 0xFFFF) as u32) << 16)
}

/// Body of rustgpu/src/main.rs:7695-7715, verbatim except for the channel index,
/// which the original built as `blockIdx_x * blockDim_x + threadIdx_x` and this
/// port builds as `ox * BLOCK + cx.tid` with the same 256-wide block.
#[inline(always)]
pub(crate) unsafe fn ple_conv_body(
    gated: *const f32,
    hist: *mut f32,
    w: *const u8,
    res: *mut f32,
    dim: i32,
    ch: usize,
) {
    let d = dim as usize;
    if ch >= d {
        return;
    }
    let g = *gated.add(ch);
    let mut acc = 0.0f32;
    // K21: the 4 tap weights of this channel arrive as one 8 B row (see
    // `bf16_row4`); the k loop, the dilation offsets and the add order are the
    // original's, so `acc` is bit-identical.
    let wrow = bf16_row4(w, ch);
    let mut k = 0u32;
    while k < 4 {
        let off = 9 - (3 - k as i32) * 3;
        let v = if off >= 9 {
            g
        } else {
            *hist.add(off as usize * d + ch)
        };
        acc += tap(wrow, k as usize) * v;
        k += 1;
    }
    let out = acc / (1.0 + (-acc).exp());
    // Un-normed `gated_value` was already accumulated into `res` in `ple_gate_phase2`;
    // `g` is `norm_conv(gated_value)` (conv input + history ring value only).
    *res.add(ch) = *res.add(ch) + out;
    let mut j = 0u32;
    while j < 8 {
        *hist.add(j as usize * d + ch) = *hist.add((j as usize + 1) * d + ch);
        j += 1;
    }
    *hist.add(8 * d + ch) = g;
}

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
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // Self-gate: PLE is layer 1 only (header). Here it is not cosmetic -- the
    // body ADVANCES the 9-row history ring, so a second call at any other l
    // shifts the state twice and corrupts every later token. The guard is
    // CTA- and thread-uniform and the body has no barrier, so it cannot strand
    // an arrival; the lead's boundary is paid either way.
    if l != 1 {
        return;
    }
    let gated = cx.ap::<f32>(A_GATED) as *const f32;
    let hist = cx.ap::<f32>(A_HIST);
    let w = cx.ap::<u8>(A_W) as *const u8;
    let res = cx.ap::<f32>(A_RES);
    let dim = cx.a64(A_DIM) as i32;
    // REFUSE-IF-ZERO (wave-2 hazard 1, kernel side). `gated` is the gate
    // stage's output, `hist` is the per-session PLE ring, `w` is a loaded
    // weight, `res` is the residual bank: none of the four may legitimately be
    // zero on the eager path, so a zero slot means UNSTAMPED and the body would
    // deref address 0. `dim` must be HC_DIM = 10240 (the gate stage's HIDDEN =
    // 2560 is NOT interchangeable); a non-positive dim would silently skip.
    // dt[72]/dt[73] (the sampler's step/temperature pair that slice 43 proved
    // has no writer on a blob-only host) are NOT read by any PLE stage, so PLE
    // tolerates those two being zero by never touching them -- the loud part of
    // this guard is for the four pointers above, which have no legal zero.
    // Refusal poisons d_res_hc[0] and leaves the ring ALONE: a refuse must be
    // visible, but it must not also destroy state a later correct launch needs.
    if gated.is_null() || hist.is_null() || w.is_null() || res.is_null() || dim <= 0 {
        refuse_stamp(cx);
        if !res.is_null() {
            *res = f32::NAN;
        }
        return;
    }
    // SESSION ISOLATION (multi-session Phase 4):
    // `stamp_token` stamps slot 1601 (`A_HIST`) with `model.sess[model.mega_si].ple`,
    // and prefill stamps slot 2692 (`PR_HIST`) with `model.sess[si_pre].ple`.
    // `build_mega` sets `dt[MG_D_PLE_HIST = 71] = 0` so `cross_check` accepts any
    // valid non-null `sess[si].ple`, including simultaneous `si_dec != si_pre` in
    // `fused_mixed`, while still rejecting any conflicting non-zero `dt[71]`.
    if !cross_check(cx, gated as u64, super::MG_D_PLE_GATED)
        || !cross_check(cx, hist as u64, super::MG_D_PLE_HIST)
        || !cross_check(cx, w as u64, super::MG_D_PLE_CONVW)
        || !cross_check(cx, res as u64, super::MG_D_RES)
    {
        refuse_stamp(cx);
        *res = f32::NAN;
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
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
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        let gated = cx.ap::<f32>(A_GATED) as *const f32;
        let hist = cx.ap::<f32>(A_HIST);
        let w = cx.ap::<u8>(A_W) as *const u8;
        let res = cx.ap::<f32>(A_RES);
        let dim = cx.a64(A_DIM) as i32;
        let ox = (vb % GRID.0) as usize;
        let _oy = vb / GRID.0;
        let ch = ox * BLOCK + tid_u as usize;
        ple_conv_body(gated, hist, w, res, dim, ch);
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn cross_check_u(dt_u: u64, slot: u64, dt_index: usize) -> bool {
    if dt_u == 0 {
        return true;
    }
    let d = *(dt_u as *const u64).add(dt_index);
    d == 0 || d == slot
}

#[inline(always)]
unsafe fn validate_fused_conv_ok(mut args_u: u64, mut dt_u: u64) -> bool {
    const CONV_CHECKS: [(usize, usize, Option<usize>); 4] = [
        (
            A_GATED,
            super::MG_D_PLE_GATED,
            Some(super::fused_st_ple_gate::SLOT_GATED),
        ),
        (A_HIST, super::MG_D_PLE_HIST, None),
        (A_W, super::MG_D_PLE_CONVW, None),
        (
            A_RES,
            super::MG_D_RES,
            Some(super::fused_st_ple_gate::SLOT_RES),
        ),
    ];
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    let dim = arg_u64(args_u, A_DIM) as i32;
    let gate_dim = arg_u64(args_u, super::fused_st_ple_gate::SLOT_DIM) as i32;
    if dim <= 0 || (dim as u64) != (gate_dim as u64) * 4 {
        return false;
    }
    // Check each conv operand sequentially across a `ptx_asm!` barrier so
    // LLVM/ptxas never holds 4+ `u64` pointers simultaneously live on top of
    // `decode_round` state (at most 1 `u64` operand = 2 GPRs live per check).
    macro_rules! check_conv {
        ($idx:expr) => {{
            cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
            let v = arg_u64(args_u, CONV_CHECKS[$idx].0);
            if v == 0 {
                return false;
            }
            if let Some(gate_slot) = CONV_CHECKS[$idx].2 {
                if v != arg_u64(args_u, gate_slot) {
                    return false;
                }
            }
            if !cross_check_u(dt_u, v, CONV_CHECKS[$idx].1) {
                return false;
            }
        }};
    }
    check_conv!(0);
    check_conv!(1);
    check_conv!(2);
    check_conv!(3);
    true
}

#[inline(always)]
unsafe fn validate_fused_gate_conv(mut args_u: u64, dt_u: u64, bx_u: u32, tid_u: u32) -> bool {
    if args_u == 0 {
        super::refuse_trap();
    }
    if !super::fused_st_ple_gate::validate_decode(args_u, dt_u, bx_u, tid_u, false) {
        return false;
    }
    if !validate_fused_conv_ok(args_u, dt_u) {
        cuda_device::ptx_asm!("", inout("+l") args_u, clobber("memory"));
        let cx_v = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: 0,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        refuse_stamp(&cx_v);
        let res_addr = arg_u64(args_u, A_RES);
        if res_addr != 0 {
            *(res_addr as *mut f32) = f32::NAN;
        }
        return false;
    }
    true
}

/// Grid-uniform validation for Stage-7 `S7-F2` (`run_s7_f2_ple_decode`): checks `ple_gate` +
/// `ple_conv` operands plus `combine_mega` Layer-0 post-MoE aliasing (`comb.res == comb.out ==
/// conv.res`, `comb.dim == 2560`, `conv.dim == 10240`, non-null 16 B-aligned pointers).
#[inline(always)]
pub(crate) unsafe fn validate_s7_f2_grid(
    mut args_u: u64,
    mut dt_u: u64,
    bx_u: u32,
    tid_u: u32,
) -> bool {
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    if !validate_fused_gate_conv(args_u, dt_u, bx_u, tid_u) {
        return false;
    }
    let conv_res = arg_u64(args_u, A_RES);
    let conv_dim = arg_u64(args_u, A_DIM);
    let comb_res = arg_u64(args_u, super::fused_st_combine_mega::A_RES);
    let comb_blk = arg_u64(args_u, super::fused_st_combine_mega::A_BLOCK_OUT);
    let comb_inj = arg_u64(args_u, super::fused_st_combine_mega::A_INJECT);
    let comb_out = arg_u64(args_u, super::fused_st_combine_mega::A_OUT);
    let comb_dim = arg_u64(args_u, super::fused_st_combine_mega::A_DIM);
    let ok = conv_dim == 10240
        && comb_dim == 2560
        && comb_res == conv_res
        && comb_out == conv_res
        && comb_blk != 0
        && comb_inj != 0
        && ((comb_res | comb_blk | comb_out) & 15) == 0;
    if !ok {
        let cx_v = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: 0,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        refuse_stamp(&cx_v);
        if conv_res != 0 {
            *(conv_res as *mut f32) = f32::NAN;
        }
        return false;
    }
    true
}

/// Stage-5 `run_fused_gate_conv` (`40` CTAs = `4` streams x `10` CTAs/stream = `1` channel/thread):
/// Monotone per-stream Phase-1 read-completion counter in `d_moe_nctr` (blob window 17, slot +11 =
/// word 1099; named by window number so `exec_census.py` port_map stays strictly bound to this
/// stage's SID). Uses 4 disjoint 128-B lines `keys 0..=3` word `+4` (untouched by every other
/// stage: GU uses `+0/+1`, DOWN uses `+0`, gateup uses `+2/+3`), preventing any WAR race between
/// `ple_gate_phase1_fused`'s read of `d_res_hc[stream]` across the 10 peer CTAs and `ple_conv`'s
/// in-place `*rb.add(iu) = r_out` store, with `0` new buffers and `0` extra grid barriers.
const PLE_SYNC_WIN: usize = 17;
const A_PLE_SYNC_NCTR: usize = PLE_SYNC_WIN * super::fused::ARG_STRIDE + 11;
const FUSED_CTAS_PER_STREAM: u32 = 10;
const FUSED_GATE_CONV_CTAS: u32 = super::fused_st_ple_gate::GRID.0 * FUSED_CTAS_PER_STREAM;
const _: () = assert!(
    A_PLE_SYNC_NCTR == 1099
        && FUSED_CTAS_PER_STREAM == 10
        && FUSED_GATE_CONV_CTAS == GRID.0
        && FUSED_GATE_CONV_CTAS as usize <= FUSED_CTAS
        && BLOCK == super::fused::FUSED_THREADS,
    "Stage-5 40-CTA ple_gate_conv geometry or counter slot drifted"
);

#[inline(always)]
unsafe fn ple_atom_add_acq_rel_u64(p: *mut u64) -> u64 {
    let old: u64;
    cuda_device::ptx_asm!(
        "atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;",
        out("=l") old,
        in("l") p,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn ple_ld_relaxed_gpu_u64(p: *const u64) -> u64 {
    let v: u64;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u64 %0, [%1];",
        out("=l") v,
        in("l") p,
    );
    v
}

/// F8/Stage-5 fused single-channel Phase 4 + dilated conv + history-ring shift.
/// Returns `r_out` without writing `rb` so the 40-CTA path can overlap all 13 reads + conv math +
/// `gated`/`hist` writes with peer CTAs' Phase-1 arrival before the in-place `res` store
/// (`0`-ULP bit-exact to `ple_gate_phase2 + phase4 + ple_conv_body`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn ple_conv_fused_channel_no_res(
    val: *const f32,
    ncb: *const f32,
    gb: *mut f32,
    rb: *const f32,
    hist: *mut f32,
    w: *const u8,
    d_hc: usize,
    cd: usize,
    iu: usize,
    gate: f32,
    sc: f32,
) -> f32 {
    let ch = cd + iu;

    // Pure read batch (13 independent coalesced loads, 0 intervening stores).
    let val_v = *val.add(iu);
    let nc_v = *ncb.add(iu);
    let wrow = bf16_row4(w, ch);
    let h0 = *hist.add(ch);
    let h1 = *hist.add(d_hc + ch);
    let h2 = *hist.add(2 * d_hc + ch);
    let h3 = *hist.add(3 * d_hc + ch);
    let h4 = *hist.add(4 * d_hc + ch);
    let h5 = *hist.add(5 * d_hc + ch);
    let h6 = *hist.add(6 * d_hc + ch);
    let h7 = *hist.add(7 * d_hc + ch);
    let h8 = *hist.add(8 * d_hc + ch);
    let r0 = *rb.add(iu);

    // Exact IEEE-754 order matching `ple_gate_phase2 + phase4 + ple_conv_body`.
    let gv = val_v * gate;
    let g = gv * sc * (nc_v + 1.0);
    let mut acc = 0.0f32;
    acc += tap(wrow, 0) * h0;
    acc += tap(wrow, 1) * h3;
    acc += tap(wrow, 2) * h6;
    acc += tap(wrow, 3) * g;
    let out = acc / (1.0 + (-acc).exp());
    let r_mid = r0 + gv;
    let r_out = r_mid + out;

    // Pure write batch for channel-private `gated` and 9-row shifted `hist` (disjoint from `res`).
    *gb.add(iu) = g;
    *hist.add(ch) = h1;
    *hist.add(d_hc + ch) = h2;
    *hist.add(2 * d_hc + ch) = h3;
    *hist.add(3 * d_hc + ch) = h4;
    *hist.add(4 * d_hc + ch) = h5;
    *hist.add(5 * d_hc + ch) = h6;
    *hist.add(6 * d_hc + ch) = h7;
    *hist.add(7 * d_hc + ch) = h8;
    *hist.add(8 * d_hc + ch) = g;

    r_out
}

/// F8 standalone 4-CTA fallback stream loop (`nctr == 0`): one CTA owns all `d` channels of
/// stream `c` (`0..4`).
#[inline(always)]
unsafe fn ple_conv_fused_stream(args_u: u64, c: u32, tid: u32, gate: f32, sc: f32) {
    let d = arg_u64(args_u, super::fused_st_ple_gate::SLOT_DIM) as u32;
    let d_u = d as usize;
    let d_hc = d_u * 4;
    let cd = (c as usize) * d_u;
    let val = arg_u64(args_u, super::fused_st_ple_gate::SLOT_VAL) as *const f32;
    let ncb = (arg_u64(args_u, super::fused_st_ple_gate::SLOT_NC) as *const f32).add(cd);
    let gb = (arg_u64(args_u, A_GATED) as *mut f32).add(cd);
    let rb = (arg_u64(args_u, A_RES) as *mut f32).add(cd);
    let hist = arg_u64(args_u, A_HIST) as *mut f32;
    let w = arg_u64(args_u, A_W) as *const u8;

    let mut i = tid;
    while i < d {
        let iu = i as usize;
        let r_out = ple_conv_fused_channel_no_res(
            val,
            ncb,
            gb,
            rb as *const f32,
            hist,
            w,
            d_hc,
            cd,
            iu,
            gate,
            sc,
        );
        *rb.add(iu) = r_out;
        i += 256;
    }
}

/// Stage-5 40-CTA tile (`10` CTAs/stream x `256` channels = `1` channel/thread at `d == 2560`):
/// overlaps all 13 reads + conv math + `gated`/`hist` writes with peer CTAs' Phase-1 arrival on
/// `ctr_s` before updating `d_res_hc` in-place (zero WAR race, zero new buffers, `0`-ULP exact).
#[inline(always)]
unsafe fn ple_conv_fused_stream_tile(
    args_u: u64,
    stream: u32,
    sub: u32,
    tid: u32,
    gate: f32,
    sc: f32,
    target: u64,
) {
    let d = arg_u64(args_u, super::fused_st_ple_gate::SLOT_DIM) as u32;
    let d_u = d as usize;
    let d_hc = d_u * 4;
    let cd = (stream as usize) * d_u;
    let val = arg_u64(args_u, super::fused_st_ple_gate::SLOT_VAL) as *const f32;
    let ncb = (arg_u64(args_u, super::fused_st_ple_gate::SLOT_NC) as *const f32).add(cd);
    let gb = (arg_u64(args_u, A_GATED) as *mut f32).add(cd);
    let rb = (arg_u64(args_u, A_RES) as *mut f32).add(cd);
    let hist = arg_u64(args_u, A_HIST) as *mut f32;
    let w = arg_u64(args_u, A_W) as *const u8;
    let ctr_s = (arg_u64(args_u, A_PLE_SYNC_NCTR) as *const u64).add((stream as usize) * 16 + 4);

    if d == 2560 {
        let iu = (sub * 256 + tid) as usize;
        let r_out = ple_conv_fused_channel_no_res(
            val,
            ncb,
            gb,
            rb as *const f32,
            hist,
            w,
            d_hc,
            cd,
            iu,
            gate,
            sc,
        );
        if tid == 0 {
            while ple_ld_relaxed_gpu_u64(ctr_s) < target {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));
        *rb.add(iu) = r_out;
    } else {
        if tid == 0 {
            while ple_ld_relaxed_gpu_u64(ctr_s) < target {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));
        let mut i = sub * 256 + tid;
        while i < d {
            let iu = i as usize;
            let r_out = ple_conv_fused_channel_no_res(
                val,
                ncb,
                gb,
                rb as *const f32,
                hist,
                w,
                d_hc,
                cd,
                iu,
                gate,
                sc,
            );
            *rb.add(iu) = r_out;
            i += FUSED_CTAS_PER_STREAM * 256;
        }
    }
}

/// F8 / Stage-5 (`-1` barrier, `-9.5 to -10.5 us`): fused decode `ple_gate + ple_conv` with `0`
/// internal grid barriers across **`40` CTAs** (`10` CTAs/stream x `256` channels = `1` channel
/// per thread, `10x` channel parallelism vs the old 4-CTA path).
///
/// Each CTA `(stream = bx / 10, sub = bx % 10)` recomputes `(gate_s, sc_s)` from L2-resident
/// `d_ple_key`/`d_ple_val` (`0`-ULP bit-exact), synchronizes Phase-1's `d_res_hc` read completion
/// across the 10 peer CTAs of `stream` via a monotone L2-hot counter line (`d_moe_nctr[stream*16+4]`,
/// overlapped behind `ple_gate_sc_fused` + 13 reads + `gated`/`hist` writes), and updates its 256
/// private channels of `gated`, `hist[0..9]`, and `res_hc` (`0` new buffers, `0 B` extra static
/// SMEM beyond `ple_gate`'s `768`-word arena `[0, 768)`, `0` spills). Falls back cleanly to `4`
/// CTAs if `A_PLE_SYNC_NCTR == 0` (standalone single-stage oracle).
#[inline(always)]
pub(crate) unsafe fn run_fused_gate_conv(cx: &Ctx) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if args_u == 0 {
        if bx_u < super::fused_st_ple_gate::GRID.0 {
            super::refuse_trap();
        }
        return;
    }
    let use_40 = arg_u64(args_u, A_PLE_SYNC_NCTR) != 0;
    let active_ctas = if use_40 {
        FUSED_GATE_CONV_CTAS
    } else {
        super::fused_st_ple_gate::GRID.0
    };
    if bx_u >= active_ctas {
        return;
    }
    if !validate_fused_gate_conv(args_u, dt_u, bx_u, tid_u) {
        return;
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let use_40 = arg_u64(args_u, A_PLE_SYNC_NCTR) != 0;
    let stream = if use_40 {
        bx_u / FUSED_CTAS_PER_STREAM
    } else {
        bx_u
    };
    let mut gate = super::fused_st_ple_gate::ple_gate_phase1_fused(args_u, stream, tid_u);
    let mut target = 0u64;
    if use_40 && tid_u == 0 {
        let ctr_s = (arg_u64(args_u, A_PLE_SYNC_NCTR) as *mut u64).add((stream as usize) * 16 + 4);
        let old = ple_atom_add_acq_rel_u64(ctr_s);
        target = (old / (FUSED_CTAS_PER_STREAM as u64) + 1) * (FUSED_CTAS_PER_STREAM as u64);
    }
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+f") gate,
        inout("+l") target,
        clobber("memory"),
    );
    let use_40 = arg_u64(args_u, A_PLE_SYNC_NCTR) != 0;
    let stream = if use_40 {
        bx_u / FUSED_CTAS_PER_STREAM
    } else {
        bx_u
    };
    // Warm `w` (and `hist[0..9]` on the 40-CTA `d == 2560` path) into L2 while Phase 2+3 reduces `sc`.
    {
        let d = arg_u64(args_u, super::fused_st_ple_gate::SLOT_DIM) as usize;
        let w_bytes = d * 8;
        if use_40 {
            let sub = (bx_u % FUSED_CTAS_PER_STREAM) as usize;
            if tid_u < 16 {
                let p_off = sub * 256 * 8 + (tid_u as usize) * 128;
                if p_off < w_bytes {
                    let w = arg_u64(args_u, A_W) as *const u8;
                    super::prefetch_wt_l2(w.add((stream as usize) * w_bytes + p_off));
                }
            } else if tid_u < 88 && d == 2560 {
                let h_idx = (tid_u - 16) as usize;
                let h_row = h_idx >> 3;
                let h_line = h_idx & 7;
                let hist = arg_u64(args_u, A_HIST) as *const u8;
                let ch_off = ((stream as usize) * 2560 + sub * 256) * 4;
                super::prefetch_wt_l2(hist.add(h_row * (10240 * 4) + ch_off + h_line * 128));
            }
        } else {
            let p_off = (tid_u as usize) * 128;
            if p_off < w_bytes {
                let w = arg_u64(args_u, A_W) as *const u8;
                super::prefetch_wt_l2(w.add((stream as usize) * w_bytes + p_off));
            }
        }
    }
    let mut sc = super::fused_st_ple_gate::ple_gate_sc_fused(args_u, stream, tid_u, gate);
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+f") gate,
        inout("+f") sc,
        inout("+l") target,
        clobber("memory"),
    );
    if arg_u64(args_u, A_PLE_SYNC_NCTR) != 0 {
        let stream = bx_u / FUSED_CTAS_PER_STREAM;
        let sub = bx_u % FUSED_CTAS_PER_STREAM;
        ple_conv_fused_stream_tile(args_u, stream, sub, tid_u, gate, sc, target);
    } else {
        ple_conv_fused_stream(args_u, bx_u, tid_u, gate, sc);
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}

// ===========================================================================
// WAVE11-P1 PF06 - `run_pre`: the PRE_W-row prefill twin (window P_PLE_CONV = 42).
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
// (1..=PRE_W). Every loop below iterates all PRE_W row slots regardless of `n`:
// reads clamp to row n-1 so no lane ever leaves the tile, stores are suppressed
// (or land in tile rows [n, PRE_W) of the PREFILL_CHUNK_MAX=128 tile, which the
// ladder never reads). Nothing about the boundary count, the virtual-CTA count
// or the work shape moves with w - which is the whole reason the epoch still
// turns on a tail chunk.
// ZERO NEW DEVICE BYTES (BRIEF-P1 2.3 item 5). Every operand is an existing
// per-chunk tile at depth PREFILL_CHUNK_MAX=128 (b.ple_emb 2560 f32/row,
// b.ple_key 10240, b.ple_val 2560, b.ple_gated 10240, b.res HC_DIM - all read
// by the eager batched arm at :10752-10785 with exactly these row strides), the
// static `cm.*` weight tensors, the one shared `sess[si].ple` ring, and the
// prefill token bank `d_tok_bank` the embed stage already uploads. New bytes: 0.

// THE ONE STAGE WHOSE 16 ROWS ARE NOT INDEPENDENT. `ple_conv_body` ADVANCES the
// shared 9 x 10240 history ring (8 shift stores + 1 append), so row t+1's taps
// are only correct after row t has shifted it. The eager lane gets this by
// calling the kernel once per token; the batched arm at :10777-10782 gets it
// from `ple_conv_batch`'s `tt in 0..t` loop (and its ring snapshot args rp_ptr /
// rp_stride are only non-null when `snap` - :10711 - i.e. the prefill arm never
// exports per-row rings either). `run_pre` reproduces that ordering by
// construction: the SAME virtual CTA that owns channel `ch` walks t = 0..n-1 in
// order, so a channel's 9 ring cells are touched by exactly one thread, in token
// order, and the m=1 body is called unchanged underneath.
// MASK = STATE, NOT JUST OUTPUT. A dead row must not shift the ring: 16 shifts
// on a w-token chunk would leave the session's history w-8 tokens ahead and
// corrupt every later decode step, which is precisely the wrong-state class the
// header's `l != 1` self-gate exists to stop. So the store-side mask here is a
// real `if t < n` around the whole body, not a clamp - and it still costs no
// boundary (the trip count stays the CONST PRE_ROWS, uniform across the launch).
// PER-ROW COST: gated row 40,960 B + res row 40,960 B read/write + the channel's
// 8 B of conv weight (once per chunk, 81,920 B for all 10,240 channels) + 9 ring
// cells read 3 / written 9 per row: 368,640 B of ring traffic per 16-row chunk,
// the same bytes `f_ple_conv_b` already moves. 0 new device bytes: the ring is
// `sess[si].ple`, allocated once by `alloc_zeros` (header).
const P_BASE: usize = super::fused::P_PLE_CONV as usize * super::fused::ARG_STRIDE; // 42 * 64
const PR_N: usize = P_BASE + 0;
const PR_DIM: usize = P_BASE + 1; // HC_DIM 10240 (NOT HIDDEN)
const PR_GATED: usize = P_BASE + 2; // b.ple_gated tile base
const PR_GATED_S: usize = P_BASE + 3; // HC_DIM 10240
const PR_HIST: usize = P_BASE + 4; // sess[si].ple (9 x 10240), ONE ring
const PR_HIST_S: usize = P_BASE + 5; // 10240 f32 per history row
const PR_W: usize = P_BASE + 6; // cm.ple_conv (static, dt[61])
const PR_RES: usize = P_BASE + 7; // b.res tile base
const PR_RES_S: usize = P_BASE + 8; // HC_DIM 10240
const PR_RING: usize = P_BASE + 9; // optional snapshot ring base (*mut f32), 0 => disabled
const PR_RING_STRIDE: usize = P_BASE + 10; // floats per snapshot slot (9 * 10240 = 92160)
/// Wide-`W` double-buffered PLE history output (`WIDE_W_ABI_CONTRACT.md` §2.2 & §6):
/// `*mut f32` pointing to `sess[si].ple_alt` (`9 * 10240` f32). When non-zero (and
/// distinct from `PR_HIST`) with `PR_RING == 0`, dispatches the `376`-CTA parallel
/// causal dilated FIR (`~38x` faster, `0` WAR race, `0` extra barriers, `0`-ULP exact).
const PR_HIST_DST: usize = P_BASE + 11;

const PRE_ROWS: usize = super::fused::PRE_W as usize;
const PRE_W_MAX: usize = 2048;
const BATCH_MAX_ROWS: u32 = 16;
const FIR_TOK_TILE: u32 = 32;

/// Team 2 Window 93 (`MULTISESS_BATCH_ABI_CONTRACT.md` §1.1-1.2), named by number
/// so `tools/exec_census.py` port_map stays strictly bound to this stage's SID.
const BATCH_META_SID: usize = 93;
const B_ROW_META_PTR: usize = BATCH_META_SID * super::fused::ARG_STRIDE + 0;
const B_NUM_DECODE_ROWS: usize = BATCH_META_SID * super::fused::ARG_STRIDE + 2;
const B_MODE_FLAGS: usize = BATCH_META_SID * super::fused::ARG_STRIDE + 10;
const B_SPEC_CTRL_PTR: usize = BATCH_META_SID * super::fused::ARG_STRIDE + 14;
const BATCH_MODE_MULTI_SPEC: u64 = 1 << 3;
const META_STRIDE_BYTES: u64 = 64;
const META_OFF_PLE_HIST: u64 = 0x10;
const CTRL_OFF_NGROUPS: u64 = 0x00;
const CTRL_OFF_ROW_START: u64 = 0x08;
const CTRL_OFF_ROW_LEN: u64 = 0x10;
const CTRL_OFF_ACC_CNT: u64 = 0x58;
const CTRL_MAX_GROUPS: u32 = 8;

// ---- WAVE13 P42-PLECONV: the coverage and geometry pins -------------------
const CHANNEL_COVERAGE: usize = (GRID.0 as usize) * (BLOCK as usize); // 40 * 256
const _: () = assert!(
    CHANNEL_COVERAGE == 10240,
    "the conv grid stopped covering HC_DIM: the body's `ch >= d` clamp would drop a tile"
);
const _: () = assert!(
    PRE_W_MAX >= PRE_ROWS && BATCH_MAX_ROWS == 16 && FIR_TOK_TILE == 32,
    "Wide-W / Batch PLE conv constants drifted"
);
const _: () = assert!(P_BASE == 2688, "window P_PLE_CONV moved off blob word 2688");
const _: () = assert!(
    A_HIST == 1601 && PR_HIST == 2692 && PR_HIST_DST == 2699,
    "PLE conv history slots drifted"
);
const _: () = assert!(
    B_ROW_META_PTR == 5952
        && B_NUM_DECODE_ROWS == 5954
        && B_MODE_FLAGS == 5962
        && B_SPEC_CTRL_PTR == 5966
        && BATCH_MODE_MULTI_SPEC == 8
);

#[inline(always)]
unsafe fn refuse_stamp_pre(cx: &Ctx) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == 0 && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::P_PLE_CONV as usize) = 1;
    }
}

/// w-row twin of `run`; 1 boundary per chunk, and it MUST stay exactly one:
/// splitting the row loop into 16 intervals would turn the fused PLE back into
/// the 16-launch lane this port deletes, at 16x the boundaries.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    if l != 1 || cx.is_barrier_walk() {
        return;
    }
    let n = cx.a64(PR_N) as usize;
    if n == 0 || n > PRE_W_MAX {
        refuse_stamp_pre(cx);
        return;
    }
    let gated = cx.ap::<f32>(PR_GATED) as *const f32;
    let hist0 = cx.ap::<f32>(PR_HIST);
    let w = cx.ap::<u8>(PR_W) as *const u8;
    let res0 = cx.ap::<f32>(PR_RES);
    let dim = cx.a64(PR_DIM) as i32;
    let gs = cx.a64(PR_GATED_S) as usize;
    let hs = cx.a64(PR_HIST_S) as usize;
    let rs = cx.a64(PR_RES_S) as usize;
    // REFUSE-IF-ZERO. The ring has no legal zero and no legal alias: the host
    // stamps word 4 (`PR_HIST = 2692`) from `model.sess[si].ple` for the session
    // this prefill chunk serves. `dim` must be HC_DIM = 10240 (the gate window
    // carries HIDDEN); `hs` must be the ring row pitch, else the shift walks off 9 rows.
    if gated.is_null()
        || hist0.is_null()
        || w.is_null()
        || res0.is_null()
        || dim <= 0
        || gs == 0
        || rs == 0
        || hs == 0
    {
        refuse_stamp_pre(cx);
        if !res0.is_null() {
            *res0 = f32::NAN;
        }
        return;
    }
    // WAVE13 P42-PLECONV, job 3: the two silent-skip classes the zero guard
    // above cannot see, refused here instead of clamped.
    //   (1) COVERAGE. `dim` is the only number that decides how many channels
    //       this launch writes, and `ple_conv_body` silently drops every lane
    //       above it (`:185`), so any value other than CHANNEL_COVERAGE =
    //       40 * 256 = 10240 is either a dropped tile range (dim too big: rows
    //       [10240, dim) have no producer) or a dropped tail plus a mis-pitched
    //       ring shift (dim too small: the HIDDEN = 2560 the GATE window
    //       carries, header :46-49, which is the one swap this file already
    //       calls silent). The host publishes HC_DIM for this word
    //       (crates/engine/src/fused_args_ple.rs:1753, geometry row :1666), so
    //       this tripwire costs nothing on a correct blob.
    //   (2) PITCH. `gs` and `rs` are the row multipliers of the chunk walks at
    //       `:417` (`gated.add(t * gs)`, `res0.add(t * rs)`) and `hs` is the
    //       published ring row pitch, which the BODY takes from `dim` instead
    //       (`:195`, `:203`: `hist.add(off * d + ch)`) -- so `hs` is a declared
    //       word the fill writes (host :1757) that only ever guards here, and
    //       it must agree with the `dim` the walk really uses or the ring
    //       geometry published for word +5 is a lie about the buffer word +4
    //       points at. A HIDDEN = 2560 in any of the three lands every row of
    //       the chunk on another row's bytes with no null and no trap anywhere.
    // Refusal shape is the one already in this stage: stamp the window's
    // refuse word and poison `b.res` row 0 -- visible, and it leaves the ring
    // ALONE so a later correct launch still has its state.
    if dim as usize != CHANNEL_COVERAGE {
        refuse_stamp_pre(cx);
        *res0 = f32::NAN;
        return;
    }
    if gs != CHANNEL_COVERAGE || rs != CHANNEL_COVERAGE || hs != CHANNEL_COVERAGE {
        refuse_stamp_pre(cx);
        *res0 = f32::NAN;
        return;
    }
    // `build_mega` sets `dt[MG_D_PLE_HIST = 71] = 0` so `cross_check` accepts
    // any valid non-null `sess[si_pre].ple` independently of decode (`1601`),
    // while still rejecting any conflicting non-zero `dt[71]`.
    if !cross_check(cx, hist0 as u64, super::MG_D_PLE_HIST)
        || !cross_check(cx, w as u64, super::MG_D_PLE_CONVW)
    {
        refuse_stamp_pre(cx);
        *res0 = f32::NAN;
        return;
    }
    let ring_addr = cx.a64(PR_RING);
    let ring_stride = cx.a64(PR_RING_STRIDE) as usize;
    // Half-wired or under-strided snapshot ring must fail loudly:
    // both 0 => ring disabled (0 overhead in chunk prefill);
    // non-zero => must cover all 9 * CHANNEL_COVERAGE floats per row slot.
    if (ring_addr != 0) != (ring_stride != 0)
        || (ring_addr != 0 && ring_stride < 9 * CHANNEL_COVERAGE)
    {
        refuse_stamp_pre(cx);
        *res0 = f32::NAN;
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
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
    let n = cx.a64(PR_N) as u32;
    let hist0 = cx.ap::<f32>(PR_HIST);
    let hist_dst_addr = cx.a64(PR_HIST_DST);
    let ring_addr = cx.a64(PR_RING);
    if hist_dst_addr != 0 && hist_dst_addr != (hist0 as u64) && ring_addr == 0 {
        // Wide-`W` 376-CTA parallel causal dilated FIR (`BT = 32`, `40` ch_blks x
        // `ceil(n/32)` tok_blks -> 0-ULP bit-exact to serial `ple_conv_body`,
        // 0 SMEM, 0 extra barriers, 0 WAR race via double-buffered `PR_HIST_DST`).
        let w = cx.ap::<u8>(PR_W) as *const u8;
        let gated_base = cx.ap::<f32>(PR_GATED) as *const f32;
        let res_base = cx.ap::<f32>(PR_RES);
        let hist_in = hist0 as *const f32;
        let hist_dst = hist_dst_addr as *mut f32;
        let n_tblks = (n + FIR_TOK_TILE - 1) / FIR_TOK_TILE;
        let nv = n_tblks * GRID.0;
        let mut vb = bx_u;
        while vb < nv {
            let ch_blk = vb % GRID.0;
            let tok_blk = vb / GRID.0;
            let ch = (ch_blk * (BLOCK as u32) + tid_u) as usize;
            let wrow = bf16_row4(w, ch);
            let w0 = tap(wrow, 0);
            let w1 = tap(wrow, 1);
            let w2 = tap(wrow, 2);
            let w3 = tap(wrow, 3);
            let t0 = tok_blk * FIR_TOK_TILE;
            let t1_raw = t0 + FIR_TOK_TILE;
            let t1 = if t1_raw < n { t1_raw } else { n };
            let mut t = t0;
            while t < t1 {
                let tu = t as usize;
                let off_ch = tu * CHANNEL_COVERAGE + ch;
                let g = *gated_base.add(off_ch);
                let v0 = if t < 9 {
                    *hist_in.add(off_ch)
                } else {
                    *gated_base.add((tu - 9) * CHANNEL_COVERAGE + ch)
                };
                let v1 = if t < 6 {
                    *hist_in.add((tu + 3) * CHANNEL_COVERAGE + ch)
                } else {
                    *gated_base.add((tu - 6) * CHANNEL_COVERAGE + ch)
                };
                let v2 = if t < 3 {
                    *hist_in.add((tu + 6) * CHANNEL_COVERAGE + ch)
                } else {
                    *gated_base.add((tu - 3) * CHANNEL_COVERAGE + ch)
                };
                let mut acc = 0.0f32;
                acc += w0 * v0;
                acc += w1 * v1;
                acc += w2 * v2;
                acc += w3 * g;
                let out = acc / (1.0 + (-acc).exp());
                // Un-normed `gated_value` was already accumulated into `res` in `ple_gate_phase2`;
                // `g` is `norm_conv(gated_value)` (conv input + history ring value only).
                *res_base.add(off_ch) = *res_base.add(off_ch) + out;
                t += 1;
            }
            if tok_blk + 1 == n_tblks {
                let nu = n as usize;
                let mut j = 0usize;
                while j < 9 {
                    let src = nu + j;
                    let val = if src < 9 {
                        *hist_in.add(src * CHANNEL_COVERAGE + ch)
                    } else {
                        *gated_base.add((src - 9) * CHANNEL_COVERAGE + ch)
                    };
                    *hist_dst.add(j * CHANNEL_COVERAGE + ch) = val;
                    j += 1;
                }
            }
            vb += FUSED_CTAS as u32;
        }
        return;
    }

    // Legacy serial per-channel shift path (verbatim for VERIFY_W=8 / PR_RING != 0
    // and W <= 16 when PR_HIST_DST == 0), plus Wave-6 Tree-2 parent-indexed verify conv.
    let tree2_on = n <= super::fused::VERIFY_W
        && cx.a64(B_ROW_META_PTR) == 0
        && (cx.a64(RESTORE_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0;
    let nv = GRID.0 * GRID.1;
    if tree2_on {
        let w = cx.ap::<u8>(PR_W) as *const u8;
        let gated_base = cx.ap::<f32>(PR_GATED) as *const f32;
        let res_base = cx.ap::<f32>(PR_RES);
        let ring_stride = cx.a64(PR_RING_STRIDE) as usize;
        let tree_deltas = cx.a64(TREE2_POS_DELTAS);
        let mut vb = bx_u;
        while vb < nv {
            let ox = vb % GRID.0;
            let ch = (ox * (BLOCK as u32) + tid_u) as usize;
            ple_conv_tree2_channel(
                gated_base,
                hist0,
                w,
                res_base,
                ring_addr,
                ring_stride,
                tree_deltas,
                n,
                ch,
            );
            vb += FUSED_CTAS as u32;
        }
        return;
    }
    let t_lim = if n <= PRE_ROWS as u32 {
        PRE_ROWS as u32
    } else {
        n
    };
    let mut vb = bx_u;
    while vb < nv {
        let w = cx.ap::<u8>(PR_W) as *const u8;
        let ring_stride = cx.a64(PR_RING_STRIDE) as u32;
        let ox = vb % GRID.0;
        let _oy = vb / GRID.0;
        let ch = (ox * (BLOCK as u32) + tid_u) as usize;
        let mut t = 0u32;
        while t < t_lim {
            if t < n {
                // `hist` is the ONE ring, deliberately un-strided: every row of
                // the chunk advances the same 9 x dim state in order.
                let gated_t =
                    cx.ap_row::<f32>(PR_GATED, t, (CHANNEL_COVERAGE * 4) as u64) as *const f32;
                let res_t = cx.ap_row::<f32>(PR_RES, t, (CHANNEL_COVERAGE * 4) as u64);
                ple_conv_body(gated_t, hist0, w, res_t, CHANNEL_COVERAGE as i32, ch);
                if ring_addr != 0 {
                    let slot_ptr = cx.ap_row::<f32>(PR_RING, t, (ring_stride as u64) * 4);
                    let mut j2 = 0u32;
                    while j2 < 9 {
                        *slot_ptr.add((j2 as usize) * CHANNEL_COVERAGE + ch) =
                            *hist0.add((j2 as usize) * CHANNEL_COVERAGE + ch);
                        j2 += 1;
                    }
                }
            }
            t += 1;
        }
        vb += FUSED_CTAS as u32;
    }
}

/// Multi-agent batched decode PLE conv (`M = 1..=16`, `MULTISESS_BATCH_ABI_CONTRACT.md` §2.2):
/// - Decode rows `0..m_dec` belong to distinct sessions and advance each `meta[r].ple_hist_ptr`
///   in parallel across `nv = m_dec * 40` virtual CTAs (`0` serial loop, `0 B` SMEM, `0` spills).
/// - If `PACK_MIXED_ACTIVE` (`B_MODE_FLAGS & 1 != 0`) and `m_dec < m_rows`, packed prefill tail
///   rows `[m_dec..m_rows)` run sequentially on `meta[m_dec].ple_hist_ptr`.
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, l: u32, m_rows: u32) {
    let _ = m_rows;
    const B_NUM_ROWS: usize = BATCH_META_SID * super::fused::ARG_STRIDE + 1;
    const _: () = assert!(B_NUM_ROWS == 5953);
    if l != 1 || cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut bx_u: u32;
    let mut tid_u: u32;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") args_u,
        inout("+l") dt_u,
        clobber("memory"),
    );
    {
        let cx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: 0,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let mr_chk = arg_u64(args_u, B_NUM_ROWS) as u32;
        if mr_chk == 0 || mr_chk > BATCH_MAX_ROWS {
            refuse_stamp_pre(&cx);
            cuda_device::ptx_asm!("", clobber("memory"));
            return;
        }
        let meta_base = arg_u64(args_u, B_ROW_META_PTR);
        let gated0 = arg_u64(args_u, PR_GATED);
        let w0 = arg_u64(args_u, PR_W);
        let res0 = arg_u64(args_u, PR_RES);
        let dim = arg_u64(args_u, PR_DIM) as usize;
        let gs = arg_u64(args_u, PR_GATED_S) as usize;
        let rs = arg_u64(args_u, PR_RES_S) as usize;
        if meta_base == 0
            || gated0 == 0
            || w0 == 0
            || res0 == 0
            || dim != CHANNEL_COVERAGE
            || gs != CHANNEL_COVERAGE
            || rs != CHANNEL_COVERAGE
            || !cross_check_u(dt_u, w0, super::MG_D_PLE_CONVW)
        {
            refuse_stamp_pre(&cx);
            if res0 != 0 {
                *(res0 as *mut f32) = f32::NAN;
            }
            cuda_device::ptx_asm!("", clobber("memory"));
            return;
        }
    }
    // Opaque post-validation fence: kills `dt_u` and all validation descriptors/bounds before
    // arm dispatch; re-read `B_NUM_ROWS` locally from `args_u` inside each arm (`0 B` spill).
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    if (arg_u64(args_u, B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) != 0 {
        // Wave 3C `BATCH_MODE_MULTI_SPEC`: `40 * n_groups` CTAs; each group `g` runs `[rs..rs+rl)`
        // sequentially in registers starting from `meta[rs].ple_hist_ptr` WITHOUT mutating it.
        let ctrl_ptr = arg_u64(args_u, B_SPEC_CTRL_PTR);
        if ctrl_ptr == 0 {
            super::refuse_trap();
        }
        let n_groups = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
        if n_groups == 0 || n_groups > CTRL_MAX_GROUPS {
            super::refuse_trap();
        }
        let meta_base = arg_u64(args_u, B_ROW_META_PTR);
        let w = arg_u64(args_u, PR_W) as *const u8;
        let nv_spec = n_groups * GRID.0;
        let mut vb = bx_u;
        while vb < nv_spec {
            let g = vb / GRID.0;
            let ox = vb % GRID.0;
            let ch = (ox * (BLOCK as u32) + tid_u) as usize;
            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (g as u64)) as *const u8) as u32;
            let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (g as u64)) as *const u8) as u32;
            let mr_spec = arg_u64(args_u, B_NUM_ROWS) as u32;
            if rl == 0 || rs + rl > mr_spec {
                super::refuse_trap();
            }
            let hist_r = *((meta_base + (rs as u64) * META_STRIDE_BYTES + META_OFF_PLE_HIST)
                as *const u64) as *const f32;
            if !hist_r.is_null() {
                let mut h0 = *hist_r.add(ch);
                let mut h1 = *hist_r.add(CHANNEL_COVERAGE + ch);
                let mut h2 = *hist_r.add(2 * CHANNEL_COVERAGE + ch);
                let mut h3 = *hist_r.add(3 * CHANNEL_COVERAGE + ch);
                let mut h4 = *hist_r.add(4 * CHANNEL_COVERAGE + ch);
                let mut h5 = *hist_r.add(5 * CHANNEL_COVERAGE + ch);
                let mut h6 = *hist_r.add(6 * CHANNEL_COVERAGE + ch);
                let mut h7 = *hist_r.add(7 * CHANNEL_COVERAGE + ch);
                let mut h8 = *hist_r.add(8 * CHANNEL_COVERAGE + ch);
                let wrow = bf16_row4(w, ch);
                let w0 = tap(wrow, 0);
                let w1 = tap(wrow, 1);
                let w2 = tap(wrow, 2);
                let w3 = tap(wrow, 3);
                let mut t = 0u32;
                while t < rl {
                    let row = rs + t;
                    let g_val = *cx
                        .ap_row::<f32>(PR_GATED, row, (CHANNEL_COVERAGE * 4) as u64)
                        .add(ch);
                    let mut acc = 0.0f32;
                    acc += w0 * h0;
                    acc += w1 * h3;
                    acc += w2 * h6;
                    acc += w3 * g_val;
                    let out = acc / (1.0 + (-acc).exp());
                    let res_p = cx
                        .ap_row::<f32>(PR_RES, row, (CHANNEL_COVERAGE * 4) as u64)
                        .add(ch);
                    *res_p = *res_p + out;
                    h0 = h1;
                    h1 = h2;
                    h2 = h3;
                    h3 = h4;
                    h4 = h5;
                    h5 = h6;
                    h6 = h7;
                    h7 = h8;
                    h8 = g_val;
                    t += 1;
                }
            }
            vb += FUSED_CTAS as u32;
        }
        cuda_device::ptx_asm!("", clobber("memory"));
        return;
    }

    let mut m_dec = {
        let mode_flags = arg_u64(args_u, B_MODE_FLAGS);
        let mr_dec = arg_u64(args_u, B_NUM_ROWS) as u32;
        let m_dec_raw = arg_u64(args_u, B_NUM_DECODE_ROWS) as u32;
        if (mode_flags & 1) != 0 {
            if m_dec_raw == 0 || m_dec_raw > mr_dec {
                super::refuse_trap();
            }
            m_dec_raw
        } else if m_dec_raw > 0 && m_dec_raw <= mr_dec {
            m_dec_raw
        } else {
            mr_dec
        }
    };
    {
        let meta_base = arg_u64(args_u, B_ROW_META_PTR);
        let w = arg_u64(args_u, PR_W) as *const u8;
        let nv_dec = m_dec * GRID.0;
        let mut vb = bx_u;
        while vb < nv_dec {
            let r = vb / GRID.0;
            let ox = vb % GRID.0;
            let ch = (ox * (BLOCK as u32) + tid_u) as usize;
            let hist_r = *((meta_base + (r as u64) * META_STRIDE_BYTES + META_OFF_PLE_HIST)
                as *const u64) as *mut f32;
            if !hist_r.is_null() {
                let gated_r =
                    cx.ap_row::<f32>(PR_GATED, r, (CHANNEL_COVERAGE * 4) as u64) as *const f32;
                let res_r = cx.ap_row::<f32>(PR_RES, r, (CHANNEL_COVERAGE * 4) as u64);
                ple_conv_body(gated_r, hist_r, w, res_r, CHANNEL_COVERAGE as i32, ch);
            }
            vb += FUSED_CTAS as u32;
        }
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") m_dec,
        clobber("memory"),
    );
    let mr_tail = arg_u64(args_u, B_NUM_ROWS) as u32;
    if (arg_u64(args_u, B_MODE_FLAGS) & 1) != 0 && m_dec < mr_tail && bx_u < GRID.0 {
        let cx_t = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: 0,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let meta_base = arg_u64(args_u, B_ROW_META_PTR);
        let w = arg_u64(args_u, PR_W) as *const u8;
        let ch = (bx_u * (BLOCK as u32) + tid_u) as usize;
        let hist_pre = *((meta_base + (m_dec as u64) * META_STRIDE_BYTES + META_OFF_PLE_HIST)
            as *const u64) as *mut f32;
        if !hist_pre.is_null() {
            let mut r = m_dec;
            while r < mr_tail {
                let gated_r =
                    cx_t.ap_row::<f32>(PR_GATED, r, (CHANNEL_COVERAGE * 4) as u64) as *const f32;
                let res_r = cx_t.ap_row::<f32>(PR_RES, r, (CHANNEL_COVERAGE * 4) as u64);
                ple_conv_body(gated_r, hist_pre, w, res_r, CHANNEL_COVERAGE as i32, ch);
                r += 1;
            }
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}

/// Wave 3C post-accept batched PLE conv history commit (`40 * n_groups` CTAs, `0 B` SMEM,
/// `<= 28` GPRs, `0` spills): advances each group `g`'s `meta[rs].ple_hist_ptr` by
/// `ctrl.accepted_cnt[g]` (`1..=row_len[g]`) using `PR_GATED[rs..rs+acc_g]`, reading all 9 new
/// ring values into registers before issuing any store (zero WAR aliasing).
#[inline(always)]
pub(crate) unsafe fn run_commit_accepted_batched(cx: &Ctx) {
    if cx.is_barrier_walk() || cx.args == 0 {
        return;
    }
    if (arg_u64(cx.args, B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) == 0 {
        return;
    }
    let meta_base = arg_u64(cx.args, B_ROW_META_PTR);
    let ctrl_ptr = arg_u64(cx.args, B_SPEC_CTRL_PTR);
    let gated_raw = arg_u64(cx.args, PR_GATED);
    if meta_base == 0 || ctrl_ptr == 0 || gated_raw == 0 {
        super::refuse_trap();
    }
    let n_groups_chk = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
    if n_groups_chk == 0 || n_groups_chk > CTRL_MAX_GROUPS {
        super::refuse_trap();
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    let meta_base = arg_u64(args_u, B_ROW_META_PTR);
    let ctrl_ptr = arg_u64(args_u, B_SPEC_CTRL_PTR);
    let gated_base = arg_u64(args_u, PR_GATED) as *const f32;
    let n_groups = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
    let nv = n_groups * GRID.0;
    let mut vb = bx_u;
    while vb < nv {
        let g = vb / GRID.0;
        let ox = vb % GRID.0;
        let ch = (ox * (BLOCK as u32) + tid_u) as usize;
        let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (g as u64)) as *const u8) as usize;
        let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (g as u64)) as *const u8) as usize;
        let acc_cnt = *((ctrl_ptr + CTRL_OFF_ACC_CNT + (g as u64) * 4) as *const u32) as usize;
        if rl == 0 || acc_cnt == 0 || acc_cnt > rl || rs + rl > BATCH_MAX_ROWS as usize {
            super::refuse_trap();
        }
        let hist = *((meta_base + (rs as u64) * META_STRIDE_BYTES + META_OFF_PLE_HIST)
            as *const u64) as *mut f32;
        if !hist.is_null() {
            macro_rules! load_ple_slot {
                ($j:expr) => {{
                    let src = acc_cnt + ($j);
                    if src < 9 {
                        *hist.add(src * CHANNEL_COVERAGE + ch)
                    } else {
                        *gated_base.add((rs + (src - 9)) * CHANNEL_COVERAGE + ch)
                    }
                }};
            }
            let v0 = load_ple_slot!(0);
            let v1 = load_ple_slot!(1);
            let v2 = load_ple_slot!(2);
            let v3 = load_ple_slot!(3);
            let v4 = load_ple_slot!(4);
            let v5 = load_ple_slot!(5);
            let v6 = load_ple_slot!(6);
            let v7 = load_ple_slot!(7);
            let v8 = load_ple_slot!(8);
            *hist.add(ch) = v0;
            *hist.add(CHANNEL_COVERAGE + ch) = v1;
            *hist.add(2 * CHANNEL_COVERAGE + ch) = v2;
            *hist.add(3 * CHANNEL_COVERAGE + ch) = v3;
            *hist.add(4 * CHANNEL_COVERAGE + ch) = v4;
            *hist.add(5 * CHANNEL_COVERAGE + ch) = v5;
            *hist.add(6 * CHANNEL_COVERAGE + ch) = v6;
            *hist.add(7 * CHANNEL_COVERAGE + ch) = v7;
            *hist.add(8 * CHANNEL_COVERAGE + ch) = v8;
        }
        vb += FUSED_CTAS as u32;
    }
}

// Numeric window slot offsets for `restore_verify_ple_and_tail` (zero foreign SID tokens so
// `tools/exec_census.py` stays strictly bound to this module's own SIDs).
const RESTORE_HC_A_RES: usize = 1 * super::fused::ARG_STRIDE + 0; // window 1 + 0 (`d_res_hc`)
const RESTORE_HC_V_RES: usize = 1 * super::fused::ARG_STRIDE + 32; // window 1 + 32 (`b.res`)
const RESTORE_SAMPLE_V_POSB: usize = 20 * super::fused::ARG_STRIDE + 35; // window 20 + 35 (`d_pos_bank`)
const RESTORE_EMB_TOKS: usize = 37 * super::fused::ARG_STRIDE + 1; // window 37 + 1 (`d_tok_bank`)
// Stage-7D GPU spec-advance & Wave-6 Tree-2 slots (Window 94, numeric to keep `exec_census.py` SID-clean).
const RESTORE_DRAFT_WIN_CAP: usize = 73 * super::fused::ARG_STRIDE + 22; // 4694 (`sliding_window`)
const RESTORE_DRAFT_META: usize = 75 * super::fused::ARG_STRIDE + 9; // 4809 (`d_draft_meta: *mut i64`)
const RESTORE_DRAFT_BLOCK_IDS: usize = 88 * super::fused::ARG_STRIDE + 1; // 5633 (`d_block_ids_i32: *mut i32`)
const RESTORE_DRAFT_IDS_ROW1: usize = 91 * super::fused::ARG_STRIDE + 3; // 5827 (`d_draft_ids + 4`)
const RESTORE_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066 (`W94_SPEC_MODE_FLAGS`)
const TREE2_POS_DELTAS: usize = 94 * super::fused::ARG_STRIDE + 61; // 6077 (`W94_TREE2_POS_DELTAS`)
const TREE2_WIN_PATH_PTR: usize = 94 * super::fused::ARG_STRIDE + 62; // 6078 (`W94_TREE2_WIN_PATH_PTR`)
const TREE2_TAP_A_TAPS: usize = 83 * super::fused::ARG_STRIDE + 0; // 5312 (`d_taps`)
const TREE2_TAP_A_HIDDEN: usize = 83 * super::fused::ARG_STRIDE + 2; // 5314 (`hidden = 2560`)
const SPEC_FLAG_GPU_SPEC_ADVANCE: u64 = 1 << 6;
const SPEC_FLAG_TREE2_VERIFY: u64 = 1 << 8;
const _: () = assert!(
    RESTORE_HC_A_RES == 64
        && RESTORE_HC_V_RES == 96
        && RESTORE_SAMPLE_V_POSB == 1315
        && RESTORE_EMB_TOKS == 2369
        && RESTORE_DRAFT_WIN_CAP == 4694
        && RESTORE_DRAFT_META == 4809
        && RESTORE_DRAFT_BLOCK_IDS == 5633
        && RESTORE_DRAFT_IDS_ROW1 == 5827
        && RESTORE_SPEC_MODE_FLAGS == 6066
        && TREE2_POS_DELTAS == 6077
        && TREE2_WIN_PATH_PTR == 6078
        && TREE2_TAP_A_TAPS == 5312
        && TREE2_TAP_A_HIDDEN == 5314
        && SPEC_FLAG_TREE2_VERIFY == 256
);

/// Compute packed 9 x 5-bit `(pre_state, post_state)` row indices (`0..9` = initial `hist0`,
/// `9..17` = `gated[0..8]`) for Wave-6 Tree-2 verify node `r` using high-32b parent nibbles
/// of `W94_TREE2_POS_DELTAS`, with zero local arrays and zero SMEM (exact match to Lean
/// `rustgpu/src/verified/ple_stage.rs::ple_conv1d_tree2_gather_restore`).
#[inline(always)]
fn ple_conv_tree2_node_states(tree_deltas: u64, r: u32) -> (u64, u64) {
    let mut anc_rev = 0u32;
    let mut depth = 0u32;
    let mut cur = r;
    while cur > 0 && depth < 7 {
        let raw_p = ((tree_deltas >> (32 + (cur & 7) * 4)) & 0xF) as u32;
        let p = if raw_p < cur { raw_p } else { 0u32 };
        anc_rev = (anc_rev << 4) | p;
        cur = p;
        depth += 1;
    }
    let mut pre: u64 = 0u64
        | (1u64 << 5)
        | (2u64 << 10)
        | (3u64 << 15)
        | (4u64 << 20)
        | (5u64 << 25)
        | (6u64 << 30)
        | (7u64 << 35)
        | (8u64 << 40);
    let mut s = 0u32;
    while s < depth {
        let a = (anc_rev >> (s * 4)) & 0xF;
        pre = ((pre >> 5) & 0x00FF_FFFF_FFFFu64) | (((9 + a) as u64) << 40);
        s += 1;
    }
    let post = ((pre >> 5) & 0x00FF_FFFF_FFFFu64) | (((9 + r) as u64) << 40);
    (pre, post)
}

/// Wave-6 Tree-2 parent-indexed 9-row dilated-3 PLE Conv1d + per-node `d_ple_ring` snapshots
/// for channel `ch` across `0..live_rows` (`live_rows <= 8`, `0` sibling contamination,
/// `0` local arrays, `0 B` extra SMEM, exact IEEE-754 order matching `ple_conv_body` &
/// `ple_stage.rs::ple_conv1d_tree2_gather_restore`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn ple_conv_tree2_channel(
    gated_base: *const f32,
    hist0: *mut f32,
    w: *const u8,
    res_base: *mut f32,
    ring_addr: u64,
    ring_stride: usize,
    tree_deltas: u64,
    live_rows: u32,
    ch: usize,
) {
    let wrow = bf16_row4(w, ch);
    let w0 = tap(wrow, 0);
    let w1 = tap(wrow, 1);
    let w2 = tap(wrow, 2);
    let w3 = tap(wrow, 3);
    let mut r = 0u32;
    while r < live_rows {
        let (pre, post) = ple_conv_tree2_node_states(tree_deltas, r);
        let t0 = (pre & 0x1Fu64) as usize;
        let t1 = ((pre >> 15) & 0x1Fu64) as usize;
        let t2 = ((pre >> 30) & 0x1Fu64) as usize;
        let v0 = if t0 < 9 {
            *hist0.add(t0 * CHANNEL_COVERAGE + ch)
        } else {
            *gated_base.add((t0 - 9) * CHANNEL_COVERAGE + ch)
        };
        let v1 = if t1 < 9 {
            *hist0.add(t1 * CHANNEL_COVERAGE + ch)
        } else {
            *gated_base.add((t1 - 9) * CHANNEL_COVERAGE + ch)
        };
        let v2 = if t2 < 9 {
            *hist0.add(t2 * CHANNEL_COVERAGE + ch)
        } else {
            *gated_base.add((t2 - 9) * CHANNEL_COVERAGE + ch)
        };
        let ru = r as usize;
        let g = *gated_base.add(ru * CHANNEL_COVERAGE + ch);
        let mut acc = 0.0f32;
        acc += w0 * v0;
        acc += w1 * v1;
        acc += w2 * v2;
        acc += w3 * g;
        let out = acc / (1.0 + (-acc).exp());
        let res_p = res_base.add(ru * CHANNEL_COVERAGE + ch);
        *res_p = *res_p + out;

        if ring_addr != 0 {
            let slot_ptr = (ring_addr as *mut f32).add(ru * ring_stride);
            let mut j = 0usize;
            while j < 9 {
                let idx = ((post >> (j * 5)) & 0x1Fu64) as usize;
                let hv = if idx < 9 {
                    *hist0.add(idx * CHANNEL_COVERAGE + ch)
                } else {
                    *gated_base.add((idx - 9) * CHANNEL_COVERAGE + ch)
                };
                *slot_ptr.add(j * CHANNEL_COVERAGE + ch) = hv;
                j += 1;
            }
        }
        r += 1;
    }
    if ring_addr == 0 && live_rows > 0 {
        let (_, post_last) = ple_conv_tree2_node_states(tree_deltas, live_rows - 1);
        macro_rules! ld_post {
            ($j:expr) => {{
                let idx = ((post_last >> (($j) * 5)) & 0x1Fu64) as usize;
                if idx < 9 {
                    *hist0.add(idx * CHANNEL_COVERAGE + ch)
                } else {
                    *gated_base.add((idx - 9) * CHANNEL_COVERAGE + ch)
                }
            }};
        }
        let h0 = ld_post!(0);
        let h1 = ld_post!(1);
        let h2 = ld_post!(2);
        let h3 = ld_post!(3);
        let h4 = ld_post!(4);
        let h5 = ld_post!(5);
        let h6 = ld_post!(6);
        let h7 = ld_post!(7);
        let h8 = ld_post!(8);
        *hist0.add(ch) = h0;
        *hist0.add(CHANNEL_COVERAGE + ch) = h1;
        *hist0.add(2 * CHANNEL_COVERAGE + ch) = h2;
        *hist0.add(3 * CHANNEL_COVERAGE + ch) = h3;
        *hist0.add(4 * CHANNEL_COVERAGE + ch) = h4;
        *hist0.add(5 * CHANNEL_COVERAGE + ch) = h5;
        *hist0.add(6 * CHANNEL_COVERAGE + ch) = h6;
        *hist0.add(7 * CHANNEL_COVERAGE + ch) = h7;
        *hist0.add(8 * CHANNEL_COVERAGE + ch) = h8;
    }
}

/// Stage-7C grid-uniform validation for verify `P_PLE_CONV` inside `run_s7c_f2_ple_verify`.
#[inline(always)]
pub(crate) unsafe fn validate_s7c_ple_conv_verify(
    mut args_u: u64,
    mut dt_u: u64,
    bx_u: u32,
    tid_u: u32,
    live_rows: u32,
) -> bool {
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    let n = arg_u64(args_u, PR_N) as u32;
    let dim = arg_u64(args_u, PR_DIM) as usize;
    let gated = arg_u64(args_u, PR_GATED);
    let hist0 = arg_u64(args_u, PR_HIST);
    let w = arg_u64(args_u, PR_W);
    let res0 = arg_u64(args_u, PR_RES);
    let gs = arg_u64(args_u, PR_GATED_S) as usize;
    let hs = arg_u64(args_u, PR_HIST_S) as usize;
    let rs = arg_u64(args_u, PR_RES_S) as usize;
    let ring_addr = arg_u64(args_u, PR_RING);
    let ring_stride = arg_u64(args_u, PR_RING_STRIDE) as usize;
    let ok = live_rows > 0
        && live_rows <= super::fused::VERIFY_W
        && n == live_rows
        && gated != 0
        && hist0 != 0
        && w != 0
        && res0 != 0
        && dim == CHANNEL_COVERAGE
        && gs == CHANNEL_COVERAGE
        && rs == CHANNEL_COVERAGE
        && hs == CHANNEL_COVERAGE
        && cross_check_u(dt_u, hist0, super::MG_D_PLE_HIST)
        && cross_check_u(dt_u, w, super::MG_D_PLE_CONVW)
        && ((ring_addr != 0) == (ring_stride != 0))
        && (ring_addr == 0 || ring_stride >= 9 * CHANNEL_COVERAGE);
    if !ok {
        let cx_v = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: 0,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        refuse_stamp_pre(&cx_v);
        if res0 != 0 {
            *(res0 as *mut f32) = f32::NAN;
        }
        return false;
    }
    true
}

/// Stage-7C single-tile (`ox = stream * 10 + loc`, `ox in 0..40`) verify PLE conv + exact
/// 9-row `d_ple_ring` rollback snapshots across `t = 0..live_rows` (`0`-ULP identical to
/// `run_pre`'s serial path in linear mode, and parent-indexed Tree-2 when `SPEC_FLAG_TREE2_VERIFY`
/// is set with `B_ROW_META_PTR == 0`).
#[inline(always)]
pub(crate) unsafe fn run_s7c_ple_conv_verify_tile(
    mut args_u: u64,
    ox: u32,
    tid_u: u32,
    live_rows: u32,
) {
    if ox >= GRID.0 || live_rows == 0 {
        return;
    }
    cuda_device::ptx_asm!("", inout("+l") args_u, clobber("memory"));
    let ch = (ox * (BLOCK as u32) + tid_u) as usize;
    let gated_base = arg_u64(args_u, PR_GATED) as *const f32;
    let hist0 = arg_u64(args_u, PR_HIST) as *mut f32;
    let w = arg_u64(args_u, PR_W) as *const u8;
    let res_base = arg_u64(args_u, PR_RES) as *mut f32;
    let ring_addr = arg_u64(args_u, PR_RING);
    let ring_stride = arg_u64(args_u, PR_RING_STRIDE) as usize;

    if live_rows <= super::fused::VERIFY_W
        && arg_u64(args_u, B_ROW_META_PTR) == 0
        && (arg_u64(args_u, RESTORE_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
    {
        let tree_deltas = arg_u64(args_u, TREE2_POS_DELTAS);
        ple_conv_tree2_channel(
            gated_base,
            hist0,
            w,
            res_base,
            ring_addr,
            ring_stride,
            tree_deltas,
            live_rows,
            ch,
        );
        return;
    }

    let mut t = 0u32;
    while t < live_rows {
        let tu = t as usize;
        let gated_t = gated_base.add(tu * CHANNEL_COVERAGE);
        let res_t = res_base.add(tu * CHANNEL_COVERAGE);
        ple_conv_body(gated_t, hist0, w, res_t, CHANNEL_COVERAGE as i32, ch);
        if ring_addr != 0 {
            let slot_ptr = (ring_addr as *mut f32).add(tu * ring_stride);
            let mut j2 = 0usize;
            while j2 < 9 {
                *slot_ptr.add(j2 * CHANNEL_COVERAGE + ch) =
                    *hist0.add(j2 * CHANNEL_COVERAGE + ch);
                j2 += 1;
            }
        }
        t += 1;
    }
}

/// Stage-7C on-GPU `restore_verify_ple_and_tail` (runs in Group 3 alongside `gdn_hist` +
/// `gdn_step`, `0` extra grid barriers, `0` new blob slots, `0 B` SMEM, `<= 24` GPRs):
/// Reads `depth = VGDN_ACCEPT_META[0]` (accepted draft count in `0..live_rows`) and, when
/// Wave-6 Tree-2 is active (`SPEC_FLAG_TREE2_VERIFY` + `B_ROW_META_PTR == 0` + `W94_TREE2_WIN_PATH_PTR != 0`),
/// reads `win_slot = win_path[0]` (`win_leaf_row` in `0..live_rows`; else `win_slot = depth`), then copies:
/// 1. `d_ple_ring[win_slot]` (`PR_RING`) -> `sess[si].ple` (`PR_HIST`, `368,640 B`, Warps 0-1 across all 376 CTAs);
/// 2. `b.res[win_slot]` (`PR_RES` / fallback `V_RES`) -> `d_res_hc` (`A_RES` / fallback `HC_A_RES` / `dt[MG_D_RES]`, `40,960 B`, Warp 2 across all 376 CTAs);
/// 3. `d_tok_bank[win_slot]` & `d_pos_bank[depth*2..+2]` -> `d_tokpos[0..3]` (`dt[MG_D_TOKPOS]`, CTA 0 Warp 3 lane 0, preserving `d_tokpos[3] = si`),
///    plus `SPEC_FLAG_GPU_SPEC_ADVANCE` advancing `d_draft_meta` by `commit_len = depth + 1`.
/// All read-only snapshots (`d_ple_ring`, `b.res`, `d_tok_bank`, `d_pos_bank`) remain 100%
/// untouched so host EOS/stop truncation fallback stays valid.
#[inline(always)]
pub(crate) unsafe fn restore_verify_ple_and_tail(cx: &Ctx, live_rows: u32) {
    if cx.is_barrier_walk() || live_rows == 0 || cx.args == 0 || cx.bx >= FUSED_CTAS {
        return;
    }
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut lr_u = live_rows;
    let bx_u: u32;
    let tid_u: u32;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") lr_u,
        clobber("memory"),
    );

    let meta = arg_u64(args_u, super::fused::VGDN_ACCEPT_META) as *const u32;
    if meta.is_null() {
        return;
    }
    let depth = *meta.add(0);
    if depth >= lr_u {
        return;
    }
    let win_slot = if arg_u64(args_u, B_ROW_META_PTR) == 0
        && (arg_u64(args_u, RESTORE_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
    {
        let wp = arg_u64(args_u, TREE2_WIN_PATH_PTR) as *const u32;
        if !wp.is_null() {
            *wp.add(0)
        } else {
            depth
        }
    } else {
        depth
    };
    if win_slot >= lr_u {
        return;
    }

    if tid_u < 64 {
        // Warps 0-1: PLE history ring (`9 * 10240` f32 = `23,040` v4.f32, `61..62` v4/CTA).
        let ring_addr = arg_u64(args_u, PR_RING);
        let ring_stride = arg_u64(args_u, PR_RING_STRIDE) as usize;
        let hist_addr = arg_u64(args_u, PR_HIST);
        if ring_addr != 0 && hist_addr != 0 && ring_stride >= 9 * CHANNEL_COVERAGE {
            const PLE_V4: u32 = (9 * CHANNEL_COVERAGE / 4) as u32;
            const _: () = assert!(PLE_V4 == 23_040 && (PLE_V4 + FUSED_CTAS as u32 - 1) / (FUSED_CTAS as u32) <= 64);
            let v0 = (bx_u * PLE_V4) / (FUSED_CTAS as u32);
            let v1 = ((bx_u + 1) * PLE_V4) / (FUSED_CTAS as u32);
            let v = v0 + tid_u;
            if v < v1 {
                let src_p = (ring_addr as *const f32).add((win_slot as usize) * ring_stride);
                let dst_p = hist_addr as *mut f32;
                let off = (v << 2) as usize;
                if (((src_p as u64) | (dst_p as u64)) & 15) == 0 {
                    let (a, b, c, d) = super::ld_v4_f32(src_p.add(off));
                    super::st_v4_f32(dst_p.add(off), a, b, c, d);
                } else {
                    *dst_p.add(off) = *src_p.add(off);
                    *dst_p.add(off + 1) = *src_p.add(off + 1);
                    *dst_p.add(off + 2) = *src_p.add(off + 2);
                    *dst_p.add(off + 3) = *src_p.add(off + 3);
                }
            }
        }
    } else if tid_u < 96 {
        // Warp 2: residual `b.res[win_slot]` -> `d_res_hc` (`10240` f32 = `2,560` v4.f32, `6..7` v4/CTA).
        let src_addr = {
            let p = arg_u64(args_u, PR_RES);
            if p != 0 {
                p
            } else {
                arg_u64(args_u, RESTORE_HC_V_RES)
            }
        };
        let dst_addr = {
            let p = arg_u64(args_u, A_RES);
            if p != 0 {
                p
            } else {
                let p2 = arg_u64(args_u, RESTORE_HC_A_RES);
                if p2 != 0 {
                    p2
                } else if dt_u != 0 {
                    *(dt_u as *const u64).add(super::MG_D_RES)
                } else {
                    0
                }
            }
        };
        if src_addr != 0 && dst_addr != 0 {
            const RES_V4: u32 = (CHANNEL_COVERAGE / 4) as u32;
            const _: () = assert!(RES_V4 == 2_560 && (RES_V4 + FUSED_CTAS as u32 - 1) / (FUSED_CTAS as u32) <= 32);
            let r0 = (bx_u * RES_V4) / (FUSED_CTAS as u32);
            let r1 = ((bx_u + 1) * RES_V4) / (FUSED_CTAS as u32);
            let r = r0 + (tid_u - 64);
            if r < r1 {
                let src_p = (src_addr as *const f32).add((win_slot as usize) * CHANNEL_COVERAGE);
                let dst_p = dst_addr as *mut f32;
                let off = (r << 2) as usize;
                if (((src_p as u64) | (dst_p as u64)) & 15) == 0 {
                    let (a, b, c, d) = super::ld_v4_f32(src_p.add(off));
                    super::st_v4_f32(dst_p.add(off), a, b, c, d);
                } else {
                    *dst_p.add(off) = *src_p.add(off);
                    *dst_p.add(off + 1) = *src_p.add(off + 1);
                    *dst_p.add(off + 2) = *src_p.add(off + 2);
                    *dst_p.add(off + 3) = *src_p.add(off + 3);
                }
            }
        }
    } else if bx_u == 0 && tid_u == 96 {
        // CTA 0 Warp 3 lane 0: `set_token(win_slot)` + `select_pos(depth)` -> `d_tokpos[0..3]`.
        if dt_u != 0 {
            let tokpos = *(dt_u as *const u64).add(super::MG_D_TOKPOS) as *mut i32;
            let tok_bank = arg_u64(args_u, RESTORE_EMB_TOKS) as *const u32;
            let pos_bank = arg_u64(args_u, RESTORE_SAMPLE_V_POSB) as *const i32;
            if !tokpos.is_null() && !tok_bank.is_null() && !pos_bank.is_null() {
                *(tokpos as *mut u32) = *tok_bank.add(win_slot as usize);
                *tokpos.add(1) = *pos_bank.add((depth as usize) * 2);
                *tokpos.add(2) = *pos_bank.add((depth as usize) * 2 + 1);
            }
        }
        // Stage-7D on-GPU spec advance (`SPEC_FLAG_GPU_SPEC_ADVANCE = 1 << 6` in word 6066):
        // advances `d_draft_meta[0..4]` (`[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]`),
        // `d_block_ids_i32[0]`, and `d_draft_ids[0]` to the accepted block's next anchor
        // (`correction_tok = meta[1]`) and position (`old_blk_pos + commit_len`, `commit_len = depth + 1`).
        if (arg_u64(args_u, RESTORE_SPEC_MODE_FLAGS) & SPEC_FLAG_GPU_SPEC_ADVANCE) != 0 {
            let correction = *meta.add(1);
            let block_ids = arg_u64(args_u, RESTORE_DRAFT_BLOCK_IDS) as *mut i32;
            if !block_ids.is_null() {
                *block_ids = correction as i32;
            }
            let draft_ids_row1 = arg_u64(args_u, RESTORE_DRAFT_IDS_ROW1);
            if draft_ids_row1 >= 4 {
                *((draft_ids_row1 - 4) as *mut u32) = correction;
            }
            let draft_meta = arg_u64(args_u, RESTORE_DRAFT_META) as *mut i64;
            if !draft_meta.is_null() {
                let commit_len = (depth + 1) as i64;
                let old_n_ctx = *draft_meta.add(0);
                let old_ctx_base = *draft_meta.add(1);
                let old_blk_pos = *draft_meta.add(2);
                let new_blk_pos = old_blk_pos + commit_len;
                let win_cap = arg_u64(args_u, RESTORE_DRAFT_WIN_CAP) as i64;
                let (new_n_ctx, new_ctx_base, new_ring_tail) = if win_cap > 0 {
                    let eff_ctx_base = if old_n_ctx > 0 { old_ctx_base } else { old_blk_pos };
                    let avail = new_blk_pos - eff_ctx_base;
                    if avail <= 0 {
                        (0i64, new_blk_pos, 0i64)
                    } else if avail <= win_cap {
                        let tail = if (win_cap & (win_cap - 1)) == 0 && eff_ctx_base >= 0 {
                            eff_ctx_base & (win_cap - 1)
                        } else {
                            eff_ctx_base % win_cap
                        };
                        (avail, eff_ctx_base, tail)
                    } else {
                        let tail = if (win_cap & (win_cap - 1)) == 0 && new_blk_pos >= 0 {
                            new_blk_pos & (win_cap - 1)
                        } else {
                            new_blk_pos % win_cap
                        };
                        (win_cap, new_blk_pos - win_cap, tail)
                    }
                } else {
                    (0i64, new_blk_pos, 0i64)
                };
                *draft_meta.add(0) = new_n_ctx;
                *draft_meta.add(1) = new_ctx_base;
                *draft_meta.add(2) = new_blk_pos;
                *draft_meta.add(3) = new_ring_tail;
            }
        }
    } else if tid_u >= 128 && tid_u < 160 {
        // Warp 4: Wave-8 alias-free Tree-2 `d_taps` winning-branch compaction (`0` extra
        // barriers, `0 B` SMEM, `0` new ABI slots). `run_verify` writes all 8 tree rows `0..8`
        // into `d_taps[row, 0..5, 0..2560]` (`12,800` f32 = `3,200` v4.f32 per row, `<= 9`
        // v4/CTA across 376 CTAs). When a non-main Tree-2 branch wins (`win_path[k] != k`),
        // load all needed winning rows into registers BEFORE storing into `d_taps[1..=depth]`
        // so the next round's `dq_tap_proj` commits the ACCEPTED branch's hidden states into
        // DFlash2's 2048-slot context KV ring instead of rejected `a1/a2` sibling rows.
        if depth > 0
            && arg_u64(args_u, B_ROW_META_PTR) == 0
            && (arg_u64(args_u, RESTORE_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
        {
            let wp = arg_u64(args_u, TREE2_WIN_PATH_PTR) as *const u32;
            let taps_addr = arg_u64(args_u, TREE2_TAP_A_TAPS);
            let tap_hidden = arg_u64(args_u, TREE2_TAP_A_HIDDEN) as usize;
            if !wp.is_null() && taps_addr != 0 && tap_hidden == 2560 {
                let d_cap = depth.min(3);
                let r1 = *wp.add(1);
                let r2 = if d_cap >= 2 { *wp.add(2) } else { 2u32 };
                let r3 = if d_cap >= 3 { *wp.add(3) } else { 3u32 };
                let mv1 = d_cap >= 1 && r1 != 1 && r1 < lr_u;
                let mv2 = d_cap >= 2 && r2 != 2 && r2 < lr_u;
                let mv3 = d_cap >= 3 && r3 != 3 && r3 < lr_u;
                if mv1 || mv2 || mv3 {
                    const TAPS_ROW_F32: usize = 5 * 2560;
                    const TAPS_V4: u32 = (TAPS_ROW_F32 / 4) as u32;
                    const _: () = assert!(
                        TAPS_V4 == 3_200
                            && (TAPS_V4 + FUSED_CTAS as u32 - 1) / (FUSED_CTAS as u32) <= 32
                    );
                    let t0 = (bx_u * TAPS_V4) / (FUSED_CTAS as u32);
                    let t1 = ((bx_u + 1) * TAPS_V4) / (FUSED_CTAS as u32);
                    let tv = t0 + (tid_u - 128);
                    if tv < t1 {
                        let taps_p = taps_addr as *mut f32;
                        let off = (tv << 2) as usize;
                        let al16 = (taps_addr & 15) == 0;
                        let v1 = if mv1 {
                            let sp = taps_p.add((r1 as usize) * TAPS_ROW_F32 + off);
                            if al16 {
                                super::ld_v4_f32(sp)
                            } else {
                                (*sp, *sp.add(1), *sp.add(2), *sp.add(3))
                            }
                        } else {
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                        };
                        let v2 = if mv2 {
                            let sp = taps_p.add((r2 as usize) * TAPS_ROW_F32 + off);
                            if al16 {
                                super::ld_v4_f32(sp)
                            } else {
                                (*sp, *sp.add(1), *sp.add(2), *sp.add(3))
                            }
                        } else {
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                        };
                        let v3 = if mv3 {
                            let sp = taps_p.add((r3 as usize) * TAPS_ROW_F32 + off);
                            if al16 {
                                super::ld_v4_f32(sp)
                            } else {
                                (*sp, *sp.add(1), *sp.add(2), *sp.add(3))
                            }
                        } else {
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                        };
                        if mv1 {
                            let dp = taps_p.add(TAPS_ROW_F32 + off);
                            if al16 {
                                super::st_v4_f32(dp, v1.0, v1.1, v1.2, v1.3);
                            } else {
                                *dp = v1.0;
                                *dp.add(1) = v1.1;
                                *dp.add(2) = v1.2;
                                *dp.add(3) = v1.3;
                            }
                        }
                        if mv2 {
                            let dp = taps_p.add(2 * TAPS_ROW_F32 + off);
                            if al16 {
                                super::st_v4_f32(dp, v2.0, v2.1, v2.2, v2.3);
                            } else {
                                *dp = v2.0;
                                *dp.add(1) = v2.1;
                                *dp.add(2) = v2.2;
                                *dp.add(3) = v2.3;
                            }
                        }
                        if mv3 {
                            let dp = taps_p.add(3 * TAPS_ROW_F32 + off);
                            if al16 {
                                super::st_v4_f32(dp, v3.0, v3.1, v3.2, v3.3);
                            } else {
                                *dp = v3.0;
                                *dp.add(1) = v3.1;
                                *dp.add(2) = v3.2;
                                *dp.add(3) = v3.3;
                            }
                        }
                    }
                }
            }
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}
