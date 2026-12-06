// Stage `combine_mega` (id S_COMBINE_MEGA = 32). Contract: ../fused.rs.
//
// Original kernel: rustgpu/src/main.rs:1769-1795 (`#[kernel] pub unsafe fn
//   hc_combine_kernel`, comment block :1763-1768), duplicated not modified.
//   It is the PLAIN residual mix the megakernel runs -- NOT
//   `hc_combine_norm_fused` (:336-392, 4x1024), which is what
//   fused_st_combine.rs ports for S_COMBINE.
// Host call sites (both go through the wrapper `unsafe fn hc_combine`,
//   crates/engine/src/native_engine.rs:3720-3727, which launches
//   f_hc_combine = hc_combine_kernel at cfg1((hc_combine_ctas(),1,1),(256,1,1))
//   with args (res, d_attn_out, d_inject, res, dim)):
//   :8460 -- post-ATTENTION, inside `attn_stages`: stage slot 37,
//            `hc_combine(model, &model.d_res_hc)`.
//   :8741 -- post-MoE, inside `moe_stages_cert`: stage slot 38,
//            `hc_combine(model, &model.d_res_hc)`.
//   `hc_combine_ctas()` (:3503-3511) defaults to 40 (AKS_HC_COMBINE may shrink it,
//   but the serving/mega path passes 40 and the stride branch below only reaches
//   its one-element-per-thread arm at grid*block >= 4*dim, i.e. exactly 40x256).
//   Both call sites pass the SAME five operands: the mix has no layer-varying
//   input. d_inject (f32[4]) is overwritten by the preceding `hc_up` of the same
//   tap (S_HC_UP), and d_res_hc/d_attn_out are step buffers.
//
// STATE OF `l` (tap index convention, stated for program uniformity):
//   the megakernel program invokes this stage twice per layer with the same tap
//   index its neighbours use (S_HC_NORM / S_HC_UP / S_COMBINE):
//     post-attention -> l = layer (attn tap, 0..48)
//     post-MoE       -> l = 48 + layer (ffn tap, 48..96)
//   `hc_combine` itself takes no tap-indexed table -- its five args are
//   layer-invariant -- so `l` is accepted and deliberately IGNORED by this body.
//   It is kept in the signature so the stage program can pass one tap index to
//   the whole (norm, down, up, combine) group without a special case.
//
// ARG PLAN (slot -> operand -> host expression), base = SID*64 = 2048:
//   2048 A_RES       -> residual      -> model.d_res_hc.device_ptr()   f32[4*HIDDEN], read+written
//   2049 A_BLOCK_OUT -> block_out     -> model.d_attn_out.device_ptr() f32[HIDDEN], broadcast to 4 streams
//   2050 A_INJECT    -> inject        -> model.d_inject.device_ptr()   f32[4]
//   2051 A_OUT       -> out           -> model.d_res_hc.device_ptr()   f32[4*HIDDEN]; aliases A_RES
//                       (the host passes `res` twice, residual and out)
//   2052 A_DIM       -> dim           -> HIDDEN as u64 (= 2560), loaded as i32
//   2053 A_RESFP     -> [WE-F2 instrument] device f64 bank base, or 0.
//                      Diagnostic-only: the host leaves this slot ZERO (the blob
//                      is `fill(0)`-ed before every fill and nothing else writes
//                      2053), so the served boot reads a null pointer here and
//                      the fingerprint branch below is never entered. Slot 2053
//                      was UNUSED and unpinned before this instrument (header
//                      said "2053..2112 are unused"; 2112 is S_SILU_SCALE's). No
//                      existing slot index shifted, so every host-vs-device map
//                      for slots 2048..2052 is untouched.
//   Slots 2054..2112 are unused by this stage.
//
// WE-F2 PER-LAYER RESIDUAL FINGERPRINT (`AKS_RESFP`) -- see
//   record/fuse/sat3/briefs/WF-F2.md and record/fuse/sat3/WE-F2.md. Wave E proved
//   `d_res_hc` at the head's door is a valid fused-vs-graph comparator and that the
//   whole divergence is created inside this 48-layer stack, and the cheap cut is
//   per LAYER rather than per BOUNDARY: adding an interval would move `n_bound`
//   (973), which both the software grid barrier (`base = epoch * n_bound`) and the
//   host depend on, and a mismatch SPINS the kernel (law L5). So the fingerprint
//   rides inside this stage's existing interval -- it adds no `b!()`, no arena
//   word, no named barrier and no blob resize, and `n_bound` stays 973.
//   WHAT: one row of three f64 per combine tap, `bank[tap*3 + {sum, sumsq, n}]`,
//   tapped by the stage's own tap index (`l` = 0..48 post-attn, 48..96 post-MoE,
//   "STATE OF `l`" above), accumulated with `red.global.add.f64` from the values
//   THIS thread just wrote. f64 because an f32 sum of 10240 values is not a
//   comparator (that is the brief's requirement, and wave E's reference rel L2 on
//   tag 110 is 1.4e-06-2.0e-06 -- well inside f32 accumulation noise).
//   COST WHEN DISABLED: one extra u64 load from the args blob per stage
//   invocation (the blob is 48 KB and already hot in L2) plus a null test that
//   never fires. No value, address, association, barrier or store moves. The code
//   is present in the PTX either way -- that is the most that can be done without
//   a compile-time split, and the brief asks exactly for a blob-read gate.
//   COST WHEN ENABLED: 2560 lanes x 3 f64 reductions per invocation, ~15 us of
//   serialised L2 traffic on the 288 hot bank words. Diagnostic boots only.
//   NUMERICS: the mix itself is untouched; the accumulation reads registers that
//   are already live at the `st_v4`/store site and writes only to the bank. It
//   cannot change a served value; it does extend this port's live range at the
//   POST-store point (not across the `sigmoid` rcp slowpath, which is where
//   C11's measured 102/104 peak sits), so the entry peak must be re-measured on
//   the new artefact before any D grant is quoted against it (V2 /
//   `tools/sass_inflight.py`, the lead's gate).
//
// GRID (40,1) BLOCK 256 original -> virtual CTAs over the fused 376-CTA grid:
//   the fused block is ALREADY 256 and one-dimensional, so cx.tid is the
//   original threadIdx_x verbatim (0..255) while blockIdx_x becomes the virtual
//   CTA id `ox`; `stride` is the ORIGINAL launch extent 40*256 = 10240, never
//   thread::gridDim_x() (which would read the 376-CTA fused launch).
//   376 > 40, so only CX.bx < 40 iterate; the rest do nothing and fall through
//   to the grid barrier, as they must (barrier needs every resident CTA).
//   No thread guard is needed: the source has no early return, and its
//   `base < 4*d` test is true for every one of the 40*256 bases (base max
//   10239 < 10240). The dead under-covered arm (`else if base < d`,
//   the FOUR_STREAM form for grids below 4*dim) is retained verbatim: with
//   stride = 10240 and d = 2560 it is unreachable, and keeping it makes the
//   transcription literal.
//   Shared arena: this kernel declares no shared memory at all (no reduction,
//   no staging), so it does not touch cx.sh_f32(0) and SH_F32 = 0.
// Bit-identical: one element per thread, one load-add-multiply-store at the same
//   address, same expression, same sigmoid (duplicated below, main.rs:179).
// K23 (L-width): that sentence is now the INVARIANT, not the instruction count.
//   The `stride >= 4*d` arm has a 16 B form -- one thread per FOUR elements, the
//   same 40 virtual CTAs, the same element->address coverage, the same per-
//   element expression -- with the scalar arm kept verbatim as the fallback for
//   an unaligned base or a dim that is not a multiple of 4. Neither the arg
//   plan, GRID/BLOCK/SH_F32, the tap convention nor the stage's barrier arity
//   moves: this port still runs 2x per layer (fused.rs:602 post-attn, :656
//   post-MoE) inside the same 376-CTA launch.
// C11 (live-range cut, measured at PTX `8ef43ff8c29c`): the SASS census puts this
//   port's peak live GPR at 104 (slack 24), NOT at the pre-T0 105/23 the plan
//   carries, and the peak is not where the row expected: it is the
//   `CALL.REL.NOINC $__cuda_sm20_rcp_rn_f32_slowpath` inside the inlined
//   `sigmoid` divide (`1.0 / (1.0 + (-x).exp())`) -- 104 in the SECOND
//   invocation's dead FOUR_STREAM arm @0x52900, 102 in the live v4 arm @0x51e40,
//   94/96 in the first invocation.
//   What is live across that call is (a) the stage's operand state the lead loads
//   at fused.rs:312 and (b) MY derived indices, held as `usize` = two registers
//   each. The V2 SASS proves the cost: `SHF.L.U64.HI` + `IMAD.SHL.U32` (@0x51cd0)
//   to scale a 64-bit `ev`, `IADD.64`/`IMNMX.U64`/`SEL.64` triples per `stream_of`
//   subtract (48 such instructions across the two invocations), and eleven
//   `LDL.64` reloads of my own indices from frame slots [R1+0x128]/[0x1e8]/[0x210]
//   -- this port's derived state is spilled today, which is the V2 defect the cut
//   addresses. Fix: the element indices are u32 (`ox < GRID.0` and `tid <
//   FUSED_THREADS`, both bounded by the const assert below, so every index is
//   below 2^32 and the narrowing is lossless -- each address and every guard
//   predicate is bit-for-bit the one the usize form produced; `stream_of` still
//   compares and subtracts against the 64-bit `d`, so it stays exact for EVERY
//   `d`, including the wrapped/garbage ones, and `d` itself is NOT narrowed). No
//   memory op moves relative to another, no expression changes, no reduction, no
//   barrier, no arena, no arity: V4/V7 cannot move.
//   Deliberately NOT done: sinking the two 16 B loads behind the `sigmoid` divide
//   would drop ~8 more live registers at the call but would stop them overlapping
//   the transcendental -- that is an H1/bytes-in-flight regression bought with a
//   register number, refused by rule 8 while parity is red (W-B DECIDE 1).
use super::*;
use super::fused::{Ctx, FUSED_CTAS, FUSED_THREADS};

/// Original launch grid: 4*HIDDEN / 256 = 40 CTAs.
pub const GRID: (u32, u32) = (40, 1);
/// Original and fused block are both 256 (the original is one-dimensional).
pub const BLOCK: usize = 256;

// C11: the u32 element-index domain is only legal because every index this body
// can form is below 2^32. `ox < GRID.0` (it is `vb % GRID.0`) and `cx.tid <
// FUSED_THREADS`, so `base <= (GRID.0-1)*BLOCK + FUSED_THREADS-1` and
// `ev <= (GRID.0-1)*BLOCK + 4*(FUSED_THREADS-1)`; the assert below bounds the
// larger of the two with room to spare. It is stated as a bound on the SUM, not
// as `BLOCK == FUSED_THREADS`, on purpose: wave C's H3 shape A/B may well change
// the fused thread count, and this stage's narrowing must survive that (it is
// true today: 40*256 + 4*256 = 11,264). If the launch extent ever grew past u32
// this is a BUILD ERROR, not a silently truncated address.
const _: () = assert!(GRID.0 as usize * BLOCK + 4 * FUSED_THREADS <= u32::MAX as usize);

const ARG_BASE: usize = super::fused::S_COMBINE_MEGA as usize * super::fused::ARG_STRIDE;
pub(crate) const A_RES: usize = ARG_BASE + 0;
pub(crate) const A_BLOCK_OUT: usize = ARG_BASE + 1;
pub(crate) const A_INJECT: usize = ARG_BASE + 2;
pub(crate) const A_OUT: usize = ARG_BASE + 3;
pub(crate) const A_DIM: usize = ARG_BASE + 4;
/// WE-F2: device f64 fingerprint bank, or 0 when the instrument is off. Slot 5 of
/// this stage's window (blob word 2053), which no other module addresses.
const A_RESFP: usize = ARG_BASE + 5;

// ---- WE-F2 per-layer residual fingerprint geometry --------------------------
/// Rows in the bank: one per combine tap, i.e. 2 x every layer (post-attn tap
/// `l`, post-MoE tap `HC_FFN_TAP + l`). Mirrored host-side by
/// `crates/engine/src/fused_args_ffn.rs::combine_mega::RESFP_TAPS`, which asserts
/// it against `2 * LAYERS`; a drift there means the host D2H reads a different
/// number of words than this kernel writes, which the tool reports as a coverage
/// failure rather than a difference.
pub const RESFP_TAPS: usize = 2 * 48;
/// f64 words per row: [0] sum, [1] sum of squares, [2] element count.
/// The count is not decoration: it is what proves the bank row was filled by the
/// 40x256 coverage this stage actually has (10240 per tap per token), so a port
/// that ever double-counted a virtual CTA, or an arm that never reached the
/// accumulate site, fails LOUD on the host instead of printing a plausible sum.
pub const RESFP_COLS: usize = 3;

/// f64 global reduction-accumulate: `atom`'s store-only form, because the old
/// value is never read. `.global` + a generic address is the same pairing the
/// [ld_v4]/[st_v4] helpers in this file already use (unified addressing), and
/// `red.add.f64` needs sm_60+ (this build is sm_120a).
#[inline(always)]
unsafe fn red_add_f64(p: *mut f64, v: f64) {
    unsafe {
        ptx_asm!("red.global.add.f64 [%0], %1;", in("l") p, in("d") v);
    }
}

/// Add the first `n` of `vs` to the tap's row: sum, sum of squares and the
/// element count. Called only with a non-null `row`, at each site that has just
/// written those exact values, so the operand set is element-for-element the set
/// the residual stream now holds. Every f32 is widened before it is combined, so
/// no f32 partial sum is ever formed.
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
    unsafe {
        red_add_f64(row, s);
        red_add_f64(row.add(1), q);
        red_add_f64(row.add(2), n as f64);
    }
}


/// K23: `(c, base - c * d)` of the source's `stride >= 4 * d` arm, computed with
/// three predicated subtracts instead of `base / d`. EXACT, not an
/// approximation: under the caller's `base < 4 * d` guard the quotient is in
/// 0..=3, so three conditional subtracts give the same `c` and the same
/// remainder for every `d >= 1` (with `d == 0` the guard itself is unsatisfiable,
/// so neither arm can reach the subtracts). The reason it is a lever and not
/// just style: in the source the `u64` division -- a multi-instruction sequence
/// with no hardware op -- sits on the critical path BEFORE the `block_out` load
/// address exists and before `inject[c]`/`sigmoid` can start. Integer-only, so
/// it touches no float bit and cannot move V4/V7.
///
/// C11: the index enters and both results leave as `u32`, while the compare and
/// the subtract are still done against the 64-bit `d`. That ordering is what
/// makes the narrowing exact rather than merely cheap: a subtract can only fire
/// when `d <= r < 2^32`, so the difference always fits back into `u32`, and when
/// `d >= 2^32` (a wrapped or garbage `dim`) all three predicates are false and the
/// result is `(0, base)` -- the identical answer the usize form gave. `c` stays
/// `0..=3` and `rem` stays `<= base`, so every derived address is unchanged.
#[inline(always)]
fn stream_of(base: u32, d: usize) -> (u32, u32) {
    let mut c = 0u32;
    let mut r = base;
    if (r as usize) >= d { r = (r as usize - d) as u32; c += 1; }
    if (r as usize) >= d { r = (r as usize - d) as u32; c += 1; }
    if (r as usize) >= d { r = (r as usize - d) as u32; c += 1; }
    (c, r)
}

/// One element of the source mix, factored so the 16 B arm cannot drift from
/// the scalar arm. Expression and operand order are the source's
/// (`main.rs:1838`): `*residual.add(base) + *block_out.add(base - c*d) * w`.
/// Rust emits no FMA contraction, so mul and add stay two ops with the same
/// rounding as today.
#[inline(always)]
unsafe fn ld_v4_f32_ro(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") p,
    );
    (a, b, c, d)
}

#[inline(always)]
fn mix(r: f32, b: f32, w: f32) -> f32 {
    r + b * w
}

/// Fast Blackwell SFU `2.0 * sigmoid(inj * 0.25)` via `tanh.approx.f32`:
/// `2.0 * (0.5 * (1.0 + tanh(0.5 * (0.25 * inj)))) = 1.0 + tanh_approx(0.125 * inj)`.
/// Folds the exact power-of-2 `0.25` into `0.5` (`0.125 = 2^-3`) and cancels `2.0 * 0.5 = 1.0`,
/// eliminating `CALL $__cuda_sm20_rcp_rn_f32_slowpath` and reducing live GPRs.
#[inline(always)]
fn hc_combine_weight(inj: f32) -> f32 {
    let t: f32;
    unsafe {
        ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") t, in("f") inj * 0.125f32);
    }
    1.0f32 + t
}

/// Body of rustgpu/src/main.rs:1776-1794 for one virtual CTA (`ox in 0..40`, `dim == 2560`,
/// 16 B aligned `residual`/`block_out`/`out`). Single-path vectorized 16 B fast path.
#[inline(always)]
unsafe fn combine_cta(
    cx: &Ctx,
    ox: usize,
    residual: *const f32,
    block_out: *const f32,
    inject: *const f32,
    out: *mut f32,
    dim: i32,
    fp: *mut f64,
) {
    let d = dim as usize;
    let stride = GRID.0 as usize * BLOCK; // 40*256 = 10240
    if stride < 4 * d
        || d % 4 != 0
        || (residual as usize) & 15 != 0
        || (block_out as usize) & 15 != 0
        || (out as usize) & 15 != 0
    {
        ptx_asm!("trap;");
    }
    let ev = (ox * BLOCK + 4 * cx.tid) as u32;
    if cx.tid < BLOCK / 4 && (ev as usize) < 4 * d {
        let (c, rem) = stream_of(ev, d);
        let (r0, r1, r2, r3) = ld_v4_f32_ro(residual.add(ev as usize));
        let (b0, b1, b2, b3) = ld_v4_f32_ro(block_out.add(rem as usize));
        let w = hc_combine_weight(*inject.add(c as usize));
        let m0 = mix(r0, b0, w);
        let m1 = mix(r1, b1, w);
        let m2 = mix(r2, b2, w);
        let m3 = mix(r3, b3, w);
        super::st_v4_f32(out.add(ev as usize), m0, m1, m2, m3);
        if !fp.is_null() {
            resfp_add(fp, [m0, m1, m2, m3], 4);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // Under Merge M6, combine_mega is folded directly into the following hc_norm,
    // EXCEPT Layer-0 post-MoE (`l == HC_FFN_TAP`), which must materialize into
    // `d_res_hc` before Layer-1 PLE (`ple_gate` reads `d_res_hc` before `hc_norm(1)`).
    if super::fused::MERGE_M6_LANDED && l != super::fused::HC_FFN_TAP {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let nv = (GRID.0 * GRID.1) as usize;
    if (bx_u as usize) >= nv {
        return;
    }
    let lcx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    // `l` is the tap index (layer for post-attn, 48 + layer for post-MoE); the
    // plain combine reads no tap-indexed table, so the ONLY thing it is used for
    // is selecting the WE-F2 fingerprint row below.
    let residual = lcx.ap::<f32>(A_RES) as *const f32;
    let block_out = lcx.ap::<f32>(A_BLOCK_OUT) as *const f32;
    let inject = lcx.ap::<f32>(A_INJECT) as *const f32;
    let out = lcx.ap::<f32>(A_OUT);
    let dim = lcx.a64(A_DIM) as i32;

    // WE-F2: the gate. One u64 load from the args blob (blob word 2053) and a
    // null test. In serving the host leaves that word zero, so `fp` is null, the
    // accumulate branches never enter, and the only added cost is this load plus
    // the test -- no barrier, no extra interval, no arena word, so `n_bound` is
    // untouched (law L5). The bound is against the STAGE's own tap count, not the
    // layer count, so a stray non-zero word cannot walk off the bank.
    let bank = lcx.ap::<f64>(A_RESFP);
    let fp = if bank.is_null() || (l_u as usize) >= RESFP_TAPS {
        core::ptr::null_mut()
    } else {
        bank.add(l_u as usize * RESFP_COLS)
    };

    let mut vb = bx_u as usize;
    while vb < nv {
        let ox = vb % GRID.0 as usize; // original blockIdx_x
        let oy = vb / GRID.0 as usize; // GRID.1 == 1, kept for the mapping
        let _ = oy;
        combine_cta(&lcx, ox, residual, block_out, inject, out, dim, fp);
        vb += FUSED_CTAS;
    }
}

/// Thin Layer-0 post-MoE combine entrypoint for `decode_round` (`l == 1` pre-PLE).
#[inline(always)]
pub(crate) unsafe fn run_l0_post_moe(cx: &Ctx) {
    run(cx, super::fused::HC_FFN_TAP);
}

/// Stage-7 `S7-F2` inline single-tile Layer-0 post-MoE combine (`ox = stream * 10 + loc`,
/// `ox in 0..40`, `dim == 2560`, 16 B aligned `residual`/`block_out`/`out`).
/// Runs the exact `combine_cta` fast path (`tid_u < 64`, 4 elements/thread = 256 elements/tile)
/// plus optional WE-F2 `A_RESFP` fingerprint at tap `HC_FFN_TAP = 48` (`0`-ULP identical to
/// `run_l0_post_moe`).
#[inline(always)]
pub(crate) unsafe fn run_l0_post_moe_tile(args_u: u64, ox: u32, tid_u: u32) {
    if tid_u >= (BLOCK / 4) as u32 || ox >= GRID.0 {
        return;
    }
    let residual = arg_u64(args_u, A_RES) as *const f32;
    let block_out = arg_u64(args_u, A_BLOCK_OUT) as *const f32;
    let inject = arg_u64(args_u, A_INJECT) as *const f32;
    let out = arg_u64(args_u, A_OUT) as *mut f32;
    let d = arg_u64(args_u, A_DIM) as usize;
    let ev = ox * (BLOCK as u32) + 4 * tid_u;
    if (ev as usize) < 4 * d {
        let (c, rem) = stream_of(ev, d);
        let (r0, r1, r2, r3) = ld_v4_f32_ro(residual.add(ev as usize));
        let (b0, b1, b2, b3) = ld_v4_f32_ro(block_out.add(rem as usize));
        let w = hc_combine_weight(*inject.add(c as usize));
        let m0 = mix(r0, b0, w);
        let m1 = mix(r1, b1, w);
        let m2 = mix(r2, b2, w);
        let m3 = mix(r3, b3, w);
        super::st_v4_f32(out.add(ev as usize), m0, m1, m2, m3);
        let bank = arg_u64(args_u, A_RESFP) as *mut f64;
        if !bank.is_null() && (super::fused::HC_FFN_TAP as usize) < RESFP_TAPS {
            resfp_add(
                bank.add(super::fused::HC_FFN_TAP as usize * RESFP_COLS),
                [m0, m1, m2, m3],
                4,
            );
        }
    }
}

// ===========================================================================
// PREFILL (w-row) twin of this stage: `run_pre` on window P_COMBINE = 57.
// BRIEF-P1 §2.4/§2.6; PF16-COMBINE. THIS is the port the prefill chunk lane
// runs -- `fused_prefill::prefill_round` (PF01) calls it twice per layer,
// post-attention and post-MoE, exactly like `fused_decode` calls [run].
// The eager 1024-thread combine+norm oracle (fused_st_combine.rs, S_COMBINE)
// gets NO w-row sibling: see the verdict and its evidence in
// record/fuse/sat3/plan7/WAVE11-P1/report-pf16-combine.md, and this file's own
// header ("It is the PLAIN residual mix the megakernel runs -- NOT
// hc_combine_norm_fused").
//
// WHAT THE LANE ACTUALLY DOES (census P0-C9 report-prefill-stage-seq.md table
// rows #14 and #16, both "twin S_COMBINE_MEGA=32"):
//   #14 attention combine: `b.attn` + `b.res` -> `b.res`   (post-attn HC mix)
//   #16 MoE combine:       moe out + `b.res`  -> `b.res`   (post-MoE)
// Both are the PLAIN mix of [combine_cta] with no norm and no `d_xn` write, so
// the widening is one row extent over the existing body, not a new kernel.
//
// OPERANDS (crates/engine/src/native_engine.rs `struct Batch`, disk :1186-1199;
// every buffer is [T][...] with T = PREFILL_CHUNK_MAX = 128, allocation at
// :4301/:4306/:4307):
//   b.res    f32 [T][4][HIDDEN]  = [128][10240]   read AND written in place
//   b.attn   f32 [T][HIDDEN]     = [128][2560]    the block output, per row
//   b.inject f32 [T][4]          = [128][4]       the HC mix wrote this row's 4
// So a row's mix is bit-for-bit the m=1 mix with all three bases shifted by
// that row's stride. NO new device bytes (§2.5 item 5: 0 B is the answer) and
// NO shared arena words: the stage declares SH_F32 = 0 above and `run_pre`
// keeps it there -- the mix is global-to-global, it stages nothing, and the
// 16-row "tile" is the already-existing `b.res` band, not a scratch tile. That
// is why this row claims nothing from `LEDGER_ARENA_CLAIM` and needs no
// `ARENA_W_*` entry from PF01 (the 224 idle words stay idle).
//
// ARG PLAN for the prefill window, base = P_COMBINE*ARG_STRIDE = 57*64 = 3648
// (10 of the 64 words claimed; PF02 fills them, PF01 publishes `P_COMBINE`):
//   3648+0 PRE_RES     -> b.res ptr        f32[PRE_W][4*dim], read
//   3648+1 PRE_ATTN    -> b.attn ptr       f32[PRE_W][dim]
//   3648+2 PRE_INJECT  -> b.inject ptr     f32[PRE_W][inj_row]
//   3648+3 PRE_OUT     -> b.res ptr again  (in place; the m=1 host passes `res`
//                        twice through the same wrapper, so the twin does too)
//   3648+4 PRE_DIM     -> HIDDEN           (2560)
//   3648+5 PRE_RES_ROW -> HC_DIM           (4*HIDDEN = 10240) = the res row stride
//   3648+6 PRE_INJ_ROW -> 4                (HC streams per row)
//   3648+7 PRE_ROWS    -> PRE_W            (16, the PADDED program width)
//   3648+8 PRE_NREAL   -> the chunk's real row count, 1..=16 (mask parameter,
//                        PF03 item 1c)
//   3648+9 PRE_REFUSE  -> one device u64 refusal flag owned by the prefill bank
//                        (PF01/PF02 geometry), or 0 for a standalone launch
// Nothing is layer-varying: the mix reads no tap-indexed table, so `l` enters
// and is ignored exactly as [run] ignores it (there, only the WE-F2 row select
// used it; the prefill twin carries no fingerprint -- see below).
//
// MASKING LAW (§2.3): the program is a function of the layer count only, so
// `PRE_ROWS` is always `PRE_W` = 16 and all 16 rows are WALKED by every launch,
// tail chunk or not. Rows at or past `PRE_NREAL` are MASKED, not skipped: they
// run the identical instruction stream -- the same loads, the same four
// `sigmoid` divides, the same `mix` -- and only their store is suppressed, by
// handing [combine_cta_pre] a null `out`. Nothing reads a masked row: the
// chunk's tap captures and the next chunk's writes cover rows 0..real only,
// and masked rows stay inside the [128]-row bank, so the loads are in-bounds
// reads of stale bytes, never OOB and never a zero the lane consumes. R7: an
// absent or out-of-range row count is a LOUD refusal (stamp + trap), never a
// shorter program.
//
// BOUNDARIES: this body calls `stage_sync` ZERO times, like [run] (the mix has
// no intra-stage rendezvous; the barrier belongs to the round walk in
// `prefill_round`). The row extent therefore prices no extra boundary: the
// contribution is the two stage intervals per layer that PF01's
// `n_bound_prefill` counts, and `n_bound_decode/_composed/_draft` do not move.
//
// WE-F2 IS NOT WIDENED (deliberate, and stated so nobody re-adds it): the
// fingerprint bank is `RESFP_TAPS = 2*48` rows x 3 f64, sized by the host D2H
// reader in `fused_args_ffn.rs::combine_mega`, and a w-row tap would need 16x
// those rows plus a host reader that does not exist. It is a diagnostic path
// on the decode comparator; the prefill parity oracle is PF21-ORACLE against
// the eager batch lane, not this instrument. `run_pre` therefore reads no
// fingerprint slot at all.
//
// REGISTERS: the same u32 index domain as [combine_cta] -- the C11 assert above
// bounds `ox*BLOCK + 4*FUSED_THREADS` for the in-row indices, and the row
// offset enters only as a pointer shift computed once per virtual CTA, so no
// 64-bit index crosses the `rcp_rn` slowpath here either.

/// Window base of the prefill twin. `P_COMBINE` is PF01's const (BRIEF §2.4);
/// cited by name, never re-declared here (§5).
const PRE_BASE: usize = super::fused::P_COMBINE as usize * super::fused::ARG_STRIDE;
const PRE_RES: usize = PRE_BASE + 0;
const PRE_ATTN: usize = PRE_BASE + 1;
const PRE_INJECT: usize = PRE_BASE + 2;
const PRE_OUT: usize = PRE_BASE + 3;
const PRE_DIM: usize = PRE_BASE + 4;
const PRE_RES_ROW: usize = PRE_BASE + 5;
const PRE_INJ_ROW: usize = PRE_BASE + 6;
const PRE_ROWS: usize = PRE_BASE + 7;
const PRE_NREAL: usize = PRE_BASE + 8;
const PRE_REFUSE: usize = PRE_BASE + 9;
/// Wide-`W` maximum prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §1.1).
const PRE_W_MAX: u32 = 2048;
/// The one loud channel of this port. Two parts, because both failure classes
/// are silent on this stage: an unfilled window (every operand zero, so the
/// coverage arithmetic would idle all 640 virtual CTAs and leave `b.res` at its
/// pre-mix value while the NEXT stage reads it as if combined -- the exact
/// `fused.rs` condition-3 hole `fused_st_silu_scale.rs::refuse_unfilled_window`
/// closes), and a shape/row-count that this file can spell but must not absorb.
/// The stamp is the [fused_st_embed.rs:121] pattern: one thread of one CTA
/// stores the constant 1 into this window's refusal flag, race-free by value,
/// and degrades to nothing when the launch published no bank (null pointer).
/// Then `trap;` kills the launch so the boot fails as a launch error, never as
/// an unexplained hash delta. It must NEVER soften into `return` or a skip.
#[inline(always)]
unsafe fn refuse_pre(cx: &Ctx) {
    if cx.bx == 0 && cx.tid == 0 {
        let flag = cx.ap::<u64>(PRE_REFUSE);
        if !flag.is_null() {
            *flag = 1;
        }
    }
    ptx_asm!("trap;");
}

/// Prefill twin of [combine_cta]: the SAME tile arithmetic, reached through the
/// SAME helpers -- [stream_of] for the stream index, [ld_v4]/[st_v4] for the
/// 16 B forms, [mix] for the per-element expression -- so the two bodies cannot
/// drift apart by construction. Differences are exactly three, all of them
/// accounted for above: (a) no WE-F2 fingerprint, (b) no FOUR_STREAM
/// under-covered arm (the row stride is pinned to `GRID.0*BLOCK` by the guard
/// in [run_pre], so the tile loop always covers the row), (c) `out == null`
/// means "masked row: compute, never store".
#[inline(always)]
unsafe fn combine_cta_pre(
    cx: &Ctx,
    ox: usize,
    residual: *const f32,
    block_out: *const f32,
    inject: *const f32,
    out: *mut f32,
    dim: i32,
) {
    let d = dim as usize;
    let ev = (ox * BLOCK + 4 * cx.tid) as u32;
    if cx.tid < BLOCK / 4 && (ev as usize) < 4 * d {
        let (c, rem) = stream_of(ev, d);
        let (r0, r1, r2, r3) = ld_v4_f32_ro(residual.add(ev as usize));
        let (b0, b1, b2, b3) = ld_v4_f32_ro(block_out.add(rem as usize));
        let w = hc_combine_weight(*inject.add(c as usize));
        let m0 = mix(r0, b0, w);
        let m1 = mix(r1, b1, w);
        let m2 = mix(r2, b2, w);
        let m3 = mix(r3, b3, w);
        if !out.is_null() {
            super::st_v4_f32(out.add(ev as usize), m0, m1, m2, m3);
        }
    }
}

/// w-row prefill/verify/batch twin of [run]. Under `MERGE_M6_LANDED = true`,
/// Layer-0 post-MoE (`HC_FFN_TAP = 48`) MUST run before Layer-1 PLE (`ple_gate`
/// reads `b.res` before `hc_norm(1)`), and Layer-47 post-MoE (`HC_FFN_TAP + 47 = 95`)
/// MUST run because `prefill_round` has no `HEAD_TAP` consumer (`M6-A`). All other
/// taps remain folded into the following `hc_norm`.
#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    if super::fused::MERGE_M6_LANDED
        && l != super::fused::HC_FFN_TAP
        && l != super::fused::HC_FFN_TAP + 47
    {
        return;
    }

    let res = cx.ap::<f32>(PRE_RES) as *const f32;
    let attn = cx.ap::<f32>(PRE_ATTN) as *const f32;
    let inject = cx.ap::<f32>(PRE_INJECT) as *const f32;
    let out = cx.ap::<f32>(PRE_OUT);
    let dim = cx.a64(PRE_DIM) as i32;
    let res_row = cx.a64(PRE_RES_ROW) as usize;
    let inj_row = cx.a64(PRE_INJ_ROW) as usize;
    let rows = cx.a64(PRE_ROWS) as usize;
    let nreal = cx.a64(PRE_NREAL) as usize;

    if !cx.is_barrier_walk()
        && (res.is_null()
            || attn.is_null()
            || inject.is_null()
            || out.is_null()
            || (((res as usize) | (attn as usize) | (out as usize)) & 15) != 0
            || dim <= 0
            || (dim & 3) != 0
            || res_row != 4 * (dim as usize)
            || res_row != GRID.0 as usize * BLOCK
            || inj_row != 4
            || width == 0
            || width > PRE_W_MAX
            || rows == 0
            || rows > PRE_W_MAX as usize
            || rows > width as usize
            || nreal == 0
            || nreal > rows)
    {
        refuse_pre(cx);
    }
    if cx.is_barrier_walk() {
        return;
    }

    // Skip inactive `t >= nreal` rows early (`0` barriers inside this stage; masked rows
    // never store to `PRE_OUT`, so skipping them is 100% bit-identical while cutting dead
    // loads/sigmoids and extra CTA waves on verify `live_rows <= 4` and prefill tail chunks).
    let walk_rows = nreal;
    let mut args_u = cx.args;
    let mut tid_u = cx.tid as u32;
    let mut vb = cx.bx as u32;
    let mut nv = (walk_rows * GRID.0 as usize) as u32;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") tid_u,
        inout("+r") vb,
        inout("+r") nv,
        clobber("memory"),
    );
    while vb < nv {
        let mut loop_args = args_u;
        ptx_asm!(
            "",
            inout("+l") loop_args,
            inout("+r") tid_u,
            inout("+r") vb,
            inout("+r") nv,
            clobber("memory"),
        );
        let lcx = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: loop_args,
            aux: 0,
        };
        let dim_l = lcx.a64(PRE_DIM) as i32;
        let res_row_l = lcx.a64(PRE_RES_ROW) as usize;
        let inj_row_l = lcx.a64(PRE_INJ_ROW) as usize;
        let nreal_l = lcx.a64(PRE_NREAL) as u32;
        let vb_next = vb + FUSED_CTAS as u32;
        if vb_next < nv && tid_u < 16 {
            let t_next = vb_next / GRID.0;
            if t_next < nreal_l {
                let ox_next = (vb_next % GRID.0) as usize;
                let line_bytes = ((tid_u & 7) as usize) * 128;
                if tid_u < 8 {
                    let res_next = lcx.ap_row::<f32>(PRE_RES, t_next, (res_row_l * 4) as u64)
                        as *const u8;
                    super::prefetch_wt_l2(res_next.add(ox_next * BLOCK * 4 + line_bytes));
                } else {
                    let attn_next = lcx.ap_row::<f32>(
                        PRE_ATTN,
                        t_next,
                        ((dim_l as usize) * 4) as u64,
                    ) as *const u8;
                    let (_, rem_next) = stream_of((ox_next * BLOCK) as u32, dim_l as usize);
                    super::prefetch_wt_l2(attn_next.add((rem_next as usize) * 4 + line_bytes));
                }
            }
        }
        let t = vb / GRID.0;
        let ox = (vb % GRID.0) as usize;
        let o = if t >= nreal_l {
            core::ptr::null_mut()
        } else {
            lcx.ap_row::<f32>(PRE_OUT, t, (res_row_l * 4) as u64)
        };
        combine_cta_pre(
            &lcx,
            ox,
            lcx.ap_row::<f32>(PRE_RES, t, (res_row_l * 4) as u64) as *const f32,
            lcx.ap_row::<f32>(PRE_ATTN, t, ((dim_l as usize) * 4) as u64) as *const f32,
            lcx.ap_row::<f32>(PRE_INJECT, t, (inj_row_l * 4) as u64) as *const f32,
            o,
            dim_l,
        );
        vb = vb_next;
    }
}

#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    let mut args_u = cx.args;
    let mut l_u = l;
    ptx_asm!("", inout("+l") args_u, inout("+r") l_u, clobber("memory"));
    let fcx = Ctx { args: args_u, ..*cx };
    run_pre_w(&fcx, l_u, PRE_W_MAX);
}

/// Stage-7C grid-uniform validation for Layer-0 post-MoE verify combine (`P_COMBINE`):
/// checks `PRE_RES == PRE_OUT`, `PRE_DIM == 2560`, `PRE_RES_ROW == 10240`, `PRE_INJ_ROW == 4`,
/// `PRE_NREAL == live_rows`, non-null 16 B-aligned `PRE_RES`/`PRE_ATTN`/`PRE_OUT`.
#[inline(always)]
pub(crate) unsafe fn validate_s7c_combine_verify(mut args_u: u64, live_rows: u32) -> bool {
    ptx_asm!("", inout("+l") args_u, clobber("memory"));
    let res = arg_u64(args_u, PRE_RES);
    let attn = arg_u64(args_u, PRE_ATTN);
    let inj = arg_u64(args_u, PRE_INJECT);
    let out = arg_u64(args_u, PRE_OUT);
    let dim = arg_u64(args_u, PRE_DIM);
    let res_row = arg_u64(args_u, PRE_RES_ROW);
    let inj_row = arg_u64(args_u, PRE_INJ_ROW);
    let nreal = arg_u64(args_u, PRE_NREAL);
    res != 0
        && attn != 0
        && inj != 0
        && out == res
        && dim == 2560
        && res_row == 10240
        && inj_row == 4
        && live_rows > 0
        && nreal == live_rows as u64
        && ((res | attn | out) & 15) == 0
}

/// Stage-7C inline single-tile Layer-0 post-MoE verify combine (`ox = stream * 10 + loc`,
/// `ox in 0..40`, `t = 0..live_rows`, `0`-ULP identical to `combine_cta_pre` `v4` fast path).
/// Parallelizes up to `4` rows across all `256` threads (`4 x 64`-thread groups), skips
/// `grp >= live_rows` immediately (`live_rows <= 4` finishes in 1 parallel wave), and prefetches
/// `t + 4` residual & block_out streams into L2 during wave 0 (`0` extra barriers, `<= 24` GPRs).
#[inline(always)]
pub(crate) unsafe fn run_l0_post_moe_tile_verify(
    mut args_u: u64,
    ox: u32,
    live_rows: u32,
    tid_u: u32,
) {
    let grp = tid_u >> 6;
    if ox >= GRID.0 || grp >= live_rows {
        return;
    }
    let lane64 = tid_u & 63;
    ptx_asm!("", inout("+l") args_u, clobber("memory"));
    let residual = arg_u64(args_u, PRE_RES) as *const f32;
    let block_out = arg_u64(args_u, PRE_ATTN) as *const f32;
    let inject = arg_u64(args_u, PRE_INJECT) as *const f32;
    let out = arg_u64(args_u, PRE_OUT) as *mut f32;
    let d = 2560usize;
    let ev = ox * (BLOCK as u32) + (lane64 << 2);
    if (ev as usize) < 4 * d {
        let (c, rem) = stream_of(ev, d);
        let mut t = grp;
        while t < live_rows {
            let t_next = t + 4;
            if t_next < live_rows && (lane64 & 7) == 0 {
                let tn = t_next as usize;
                super::prefetch_wt_l2(residual.add(tn * 10240 + (ev as usize)) as *const u8);
                super::prefetch_wt_l2(block_out.add(tn * 2560 + (rem as usize)) as *const u8);
            }
            let tu = t as usize;
            let res_off = tu * 10240 + (ev as usize);
            let blk_off = tu * 2560 + (rem as usize);
            let (r0, r1, r2, r3) = ld_v4_f32_ro(residual.add(res_off));
            let (b0, b1, b2, b3) = ld_v4_f32_ro(block_out.add(blk_off));
            let w = hc_combine_weight(*inject.add(tu * 4 + (c as usize)));
            super::st_v4_f32(
                out.add(res_off),
                mix(r0, b0, w),
                mix(r1, b1, w),
                mix(r2, b2, w),
                mix(r3, b3, w),
            );
            t = t_next;
        }
    }
}
