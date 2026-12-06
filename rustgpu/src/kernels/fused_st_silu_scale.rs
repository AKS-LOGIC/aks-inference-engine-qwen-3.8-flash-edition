// Stage `silu_scale` (id S_SILU_SCALE = 33, fused.rs:1031). Contract: ../fused.rs.
// Original kernel: `pub unsafe fn silu_scale` at rustgpu/src/main.rs:600,
//   duplicated not modified. Helper `sigmoid` is rustgpu/src/main.rs:186,
//   duplicated below. (WAVE13 re-anchor: the previous cites here -- main.rs:507,
//   :508-514, :509-513, :561-567, :179 -- do not survive grep on this tree and
//   are replaced by the two lines that do.)
// ONLY SHIPPED ROUTE (F7, megakernel only): the fused DECODE program.
//   `decode_round` (rustgpu/src/kernels/fused.rs:1446) calls this `run` at
//   fused.rs:1669, in the head-tail block between `fused_st_hc_down::run(..,
//   HEAD_TAP)` (fused.rs:1666, the producer of `d_lo`) and `fused_st_hc_up::run`
//   (fused.rs:1670, the consumer); entered from `fused_decode` (fused.rs:1393).
// NON-FUSED RESIDUE for the same PTX body (host launches, census verdict per
// site; none of them is this stage, and none is offered as a route):
//   * native_engine.rs:8753, the eager head-tail block :8745-8759 (between the
//     hc_head_down GEMV :8747/:8749 and the hc_head_up GEMV :8755/:8757, grid
//     (2,1,1)x(256,1,1), args [d_lo, 0.25f32, 320i32]). On a fused boot the block
//     REFUSES before reaching it -- :8727-8744 returns "AKS_FUSED=1 refuses the
//     eager head tail" for every step with `generated > 0`, so only the token-0
//     seed still runs it, and that edge is declared, not routed (:8702-8715,
//     verdict=DECLARED_EAGER, "named edge, not a fallback route").
//   * `mega_head_tail` (native_engine.rs:16241) no longer launches it at all: the
//     whole function body is the refusal `bail!` at :16251-16256.
//   * `mega_regions_run` (native_engine.rs:16204) sends `model.fused.is_some()`
//     to `fused_regions_run` (:16209-16211) and refuses every other decode arm
//     (:16212-16229): the captured mode::DECODE graph replay this header used to
//     call the serving path is DELETED, and `AKS_MEGA=1` selects no boot arm --
//     it reports verdict=IGNORED (native_engine.rs:658-661).
//   * DRAFTER lane: `mtp_hc_mix_bf16` (native_engine.rs:16289) launches the body
//     at :16303, the MTP head mix at :16437 and :16694, captured as the
//     mode::MTP region (`mtp_chain_region` :16580, replayed by `mtp_draft_chain`
//     :16604-16609). The drafter has no fused port for this op; that lane is
//     host-side graph replay and belongs to the MTP rows, not to this stage.
// ARG PLAN (slot -> host expression that produces the value), base = SID*64 =
// 2112 (decode band; the prefill band 2368..4096 never touches these words):
//   2112 A_X     -> `d_lo` device ptr, f32[HC_LR], IN PLACE
//                    (fused_args_tail.rs:651 slot SS_X :252, from operand
//                     `d_lo` :413; fused_args_head.rs:891)
//   2113 A_SCALE -> SILU_SCALE_BITS = 0.25f32 bits, a VALUE
//                    (fused_args_tail.rs:652, const :218; fused_args_head.rs:892)
//   2114 A_DIM   -> HC_LR = 320, a VALUE
//                    (fused_args_tail.rs:653, const :214; fused_args_head.rs:893)
//   PRODUCER CENSUS (WAVE13, non-fused residue): ONE builder is live. The
//   three words are written by `build_fused_args_head_static`
//   (fused_args_head.rs:759) at :891-893, reached from `FusedArgs::build`
//   (fused_args.rs:4053). The tail builder's identical writes
//   (fused_args_tail.rs:651-653) are GAP `TAIL-HOOK-UNWIRED`: the tail fill
//   runs only behind `if let Some(ops) = &h.tail` (fused_args.rs:3632-3633)
//   and the one `install_fused_base_operands` call site installs `ple` and
//   leaves `tail: None` (native_engine.rs:14369-14376), so its remaining
//   callers are `#[cfg(test)]` (fused_args.rs:4881, calls at :5743, :6181).
//   Net for this stage: every word it reads is published exactly once per
//   boot -- no unfilled word for the trap below to fire on, and no second
//   producer to drift against unless that hook is ever wired.
// GRID (2,1) BLOCK 256, SH_F32 = 0: the original's 2 CTAs x 256 threads cover
//   512 slots for dim = 320; the `i < dim` guard leaves slots 320..511 idle.
//   The fused CTA is exactly 256 threads, so every thread runs unguarded.
//   2 < FUSED_CTAS, so VIRTUAL-CTA REPLAY IS NOT USED: fused CTAs 0 and 1
//   reproduce original blockIdx_x 0 and 1 directly and the other 374 fused
//   CTAs return from `run` without work (`cx.bx >= GRID.0` guard below).
// K23 (L-width): the covered elements move as 16 B vectors -- 80 of them for
//   dim = 320 -- with the scalar body retained for an unaligned base and for
//   the (unreachable here) dim % 4 tail. Same 2 CTAs, same element set, same
//   per-element expression, same arg plan, no barrier, SH_F32 = 0.
// Coordinate-only: blockIdx_x -> cx.bx, blockDim_x -> BLOCK (= 256, the same
//   value), threadIdx_x -> cx.tid (fused tid = threadIdx_y*32 + threadIdx_x is
//   the 0..255 linear id of the same 256-thread block). The body has no
//   barrier, so no sync_n is needed.
// `l` UNUSED: the head tail runs once per step, not per layer.
use super::*;
use super::fused::Ctx;

/// Original launch grid: 2 CTAs (ceil(320 / 256)).
pub const GRID: (u32, u32) = (2, 1);
/// Original block was (256,1,1) = the fused CTA, so all threads run.
pub const BLOCK: usize = 256;

const BASE: usize = super::fused::S_SILU_SCALE as usize * super::fused::ARG_STRIDE;
const A_X: usize = BASE + 0;
const A_SCALE: usize = BASE + 1;
const A_DIM: usize = BASE + 2;

/// The source's two operations for ONE element, in the source's order
/// (`main.rs:564-565`: `let v = *x.add(i) * scale; *x.add(i) = v * sigmoid(v);`).
/// Factored so the 16 B arm cannot drift from the scalar arm. V7-BREAKING would
/// be any change to these two expressions; there is none.
#[inline(always)]
fn silu_one(x0: f32, scale: f32) -> f32 {
    let v = x0 * scale;
    v * sigmoid(v)
}

/// W8-F1 (condition 3): the one loud channel a stage owns. `Ctx::a64` does no
/// bounds/sanity checking and the blob is allocated zeroed, so an unfilled
/// window here does NOT fail -- it reads `x = null, scale = 0, dim = 0`, every
/// `n = d.saturating_sub(i0).min(BLOCK)` below collapses to 0, both CTAs idle
/// without writing a byte, and `hc_up` (S_HC_UP, called at fused.rs:1670 right
/// after this stage's own call at fused.rs:1669) then consumes a
/// still-UNSCALED, still-UNSIGMOID'd `d_lo`. The launch succeeds and the logits
/// are deterministically wrong: exactly the class `fused.rs` condition 3 exists
/// to stop. Same idiom, same reasoning as
/// `fused_st_quant_shared.rs:355-356` (`refuse_unfilled_window` -> `ptx_asm!
/// ("trap;")`): `trap;` terminates the launch, the stream sync returns an error,
/// and the serving boot fails as a launch error instead of as an unexplained
/// hash mismatch. It must NEVER degrade into a bare `return` or a skip.
/// Precondition for the guard below: 2 CTAs < FUSED_CTAS and the grid is exactly
/// FUSED_CTAS resident, so fused CTAs 0 and 1 always run and this test is
/// reached on every launch.
#[inline(always)]
unsafe fn refuse_unfilled_window() {
    ptx_asm!("trap;");
}

#[inline(always)]
unsafe fn silu_cta(x: *mut f32, ox: usize, tid: usize, d: usize, scale: f32) {
    let i0 = ox * BLOCK;
    if (x as usize) & 15 == 0 {
        let n = d.saturating_sub(i0).min(BLOCK);
        let nv = n / 4;
        if tid < nv {
            let p = x.add(i0 + 4 * tid);
            let (a, b, c, e) = super::ld_v4_f32(p as *const f32);
            super::st_v4_f32(
                p,
                silu_one(a, scale),
                silu_one(b, scale),
                silu_one(c, scale),
                silu_one(e, scale),
            );
        } else if tid < nv + (n - 4 * nv) {
            let i = i0 + 4 * nv + (tid - nv);
            *x.add(i) = silu_one(*x.add(i), scale);
        }
        return;
    }
    let i = i0 + tid;
    if i < d {
        let v = *x.add(i) * scale;
        *x.add(i) = v * sigmoid(v);
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = l;
    // 2 CTAs < FUSED_CTAS: no replay, only fused CTAs 0..2 execute (see the
    // header note).
    if cx.bx >= GRID.0 as usize { return; }

    // The three operand words this stage reads (WAVE13 readlist, base 2112):
    //   2112 A_X     -> `d_lo` (f32[320]) in place, written by S_HC_DOWN
    //   2113 A_SCALE -> 0.25f32 bit pattern (a VALUE, not a pointer)
    //   2114 A_DIM   -> 320 = HC_LR     (a VALUE)
    let x = cx.ap::<f32>(A_X);
    let scale = f32::from_bits(cx.a64(A_SCALE) as u32);
    let dim = cx.a64(A_DIM) as i32;

    // W8-F1 (PLAN-SATURATION-7 §2.1 condition 3): all three operands carry a
    // required VALUE, so an unfilled window is a launch error, not zero work.
    // On the served path this arm is cold: `A_X` is registered required-non-null
    // in the host ledger (`crates/engine/src/fused_args.rs:1653`, `(33, &[0])`,
    // with the two VALUE words in the same file's value ledger at :1670,
    // `(33, &[1, 2])`) and all three slots are installed by the one live arg-builder (PRODUCER CENSUS above)
    // (`fused_args_tail.rs:651-653` from `ops.d_lo` / `ops.silu_scale_bits` /
    // `ops.head_lr`, i.e. `SILU_SCALE_BITS` :218 and `HC_LR = 320` :214, slot
    // consts `SS_X/SS_SCALE/SS_DIM` :252-254; and `fused_args_head.rs:881-883`).
    // It is tested HERE, ahead of the coverage arithmetic, because that
    // arithmetic is what makes the hole silent: `n = 0 -> nv = 0` idles every
    // lane of both CTAs and `hc_up` (`fused.rs:1670`) then reads a still-
    // unscaled `d_lo`. The build's body-free barrier walk zeroes the blob on
    // purpose and is exempt (`Ctx::is_barrier_walk`).
    if !cx.is_barrier_walk() && (x.is_null() || scale.to_bits() == 0 || dim <= 0) {
        refuse_unfilled_window();
    }

    // Body of rustgpu/src/main.rs:509-513 (HEAD :561-567), verbatim index rule:
    // the original element index is blockIdx_x * blockDim_x + threadIdx_x.
    //
    // K23 L-WIDTH. dim = HC_LR = 320 f32, so the whole stage is 1,280 B read +
    // 1,280 B written -- 80 16 B vectors. BLOCK (256) is a multiple of 4, so
    // each CTA's element range starts at a 16 B boundary and the vector form
    // covers EXACTLY the same element set as the scalar form: CTA 0 takes
    // elements 0..255 with tid < 64, CTA 1 takes 256..319 with tid < 16, the
    // other 240+48 lanes of the two CTAs idle. Bytes in flight is unchanged
    // (1,280 B read + 1,280 B written either way -- the footprint is the cap,
    // not the request width); memory instructions drop 4x. Elements past the
    // last whole vector -- only reachable if `dim` is not a multiple of 4, and
    // 320 is -- are still done one per thread by the lanes immediately after
    // the vector lanes, so no element is skipped or double-touched.
    silu_cta(x, cx.bx, cx.tid, dim as usize, scale);
}
