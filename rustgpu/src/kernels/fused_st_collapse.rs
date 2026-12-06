// Stage `collapse` (id S_COLLAPSE = 34). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:493 (`pub unsafe fn hc_collapse_mean`,
//   `#[kernel]` above it), duplicated not modified. `model.f_collapse` is loaded
//   from the `hc_collapse_mean` export (crates/engine/src/native_engine.rs:3881),
//   so this is the exact body the standalone host launch runs. Helper `sigmoid`
//   is rustgpu/src/main.rs:186, duplicated below.
// Host call site: the ONLY serving route to this body is the fused round.
//   Served decode path = THIS port, interval 971 of the head tail
//   (`rustgpu/src/kernels/fused.rs:151` `971 S_COLLAPSE`):
//   `rustgpu/src/kernels/fused.rs:1671` `super::fused_st_collapse::run(&cx, 0)`
//   inside `decode_round` (`rustgpu/src/kernels/fused.rs:1446`), fed by window
//   2176..2179 of the one blob.
//   Non-fused routes, named as CLOSED rather than offered (F6):
//   - the eager head tail that used to launch `f_collapse` refuses by name
//     (`crates/engine/src/native_engine.rs:8728-8742`,
//     `tag=AKS_FUSED_EAGER_EDGE verdict=REFUSE` + `return Err`);
//   - `mega_head_tail` (`crates/engine/src/native_engine.rs:16241`) launches
//     nothing at all: its body is the unconditional `anyhow::bail!` at :16251
//     ("WAVE11 B82: the eager head tail is deleted", :16247-16250), so its only
//     caller (:1539) can never produce a collapse launch;
//   - this file's own previous header cited "native_engine.rs:8905-8907 inside
//     `mega_head_tail` (:8877), the eager twin :4189, the MTP head :9109-9111"
//     as THE serving path. None of those sites is this stage's route any more;
//     the cites were stale and are removed.
//   RESIDUE this row cannot close (host rows own those files; NEEDS-LEAD, with
//   the cites re-verified on this tree): the eager chain's head-tail block has
//   an arm the REFUSE guard leaves open — `if model.fused.is_some() && generated
//   > 0` at `.../native_engine.rs:8727` returns `Err`, so `generated == 0` (the
//   seed-token edge) still launches the standalone export:
//   `.../native_engine.rs:8759`
//   `launch_builder(&model.f_collapse).arg(d_xn).arg(d_gate).arg(d_cur).arg(dim)`
//   (declared-eager, R5; its own producers in that arm are `f_grouped_norm` ->
//   `d_xn` at :8746 and the `hc_head_up` gemv -> `d_gate` at :8755/:8757), and the MTP drafter runs the same export twice more:
//   `mtp_hc_mix_bf16` (def :16289, launch :16307) and `mtp_step_body`
//   (def :16317, launch :16441). The batch twin `hc_collapse_batch`
//   (`f_collapse_b`, load :3953, launch :16703) has NO fused port at all, so a
//   batch-shaped collapse is not served by the megakernel yet.
// READLIST + PRODUCERS (W13 D-COLLAPSE census; base = S_COLLAPSE*ARG_STRIDE =
// 34*64 = 2176; ARG_STRIDE `rustgpu/src/kernels/fused.rs:754`, S_COLLAPSE
// `rustgpu/src/kernels/fused.rs:1033`). Every word is published by exactly one
// host builder, `NativeModel::build_fused_args_head_static`
// (`crates/engine/src/fused_args_head.rs:759`), and all four are live there —
// no GAP in this window:
//   2176 A_XN   <- put(blob, S_COLLAPSE, CO_XN, f32p(&self.d_xn))
//                  (`crates/engine/src/fused_args_head.rs:919`). Stage reads
//                  f32 [4*HIDDEN] = [4][2560], the c = 0..3 rows `c*d + i`.
//                  Device producer of those bytes in the round: S_HC_NORM
//                  head-tap (its `64+1 A_XN` out,
//                  `rustgpu/src/kernels/fused_st_hc_norm.rs:26`), called at
//                  `rustgpu/src/kernels/fused.rs:1665`, i.e. before this
//                  interval.
//   2177 A_GATE  <- put(blob, S_COLLAPSE, CO_GATE, f32p(&self.d_gate)) (:920).
//                  Stage reads f32 [4*HIDDEN] and takes sigmoid(gate) per row.
//                  Device producer: S_HC_UP head arm, its `204 A_GATE` out
//                  (`rustgpu/src/kernels/fused_st_hc_up.rs:46`), called at
//                  `rustgpu/src/kernels/fused.rs:1670`.
//   2178 A_CUR   <- put(blob, S_COLLAPSE, CO_CUR, f32p(&self.d_cur)) (:921).
//                  Stage WRITES f32 [HIDDEN] = `*cur.add(i)`. Sole consumer:
//                  S_SAMPLE (`rustgpu/src/kernels/fused.rs:1008`, called at
//                  `:1678`), whose `SM_X` word 1282
//                  (`crates/engine/src/fused_args_tail.rs:248`) is put from the
//                  same `ops.d_cur` (`crates/engine/src/fused_args_tail.rs:608`)
//                  and asserted equal to this stage's out (`:873`).
//   2179 A_DIM   <- put(blob, S_COLLAPSE, CO_DIM, HIDDEN as u64) (:922),
//                  `HIDDEN = 2560` (`crates/engine/src/fused_args_hc.rs:114`).
//                  Stage reads it as the row pitch AND the coverage bound `d`.
// Words 2180..2239 of the window: written by nothing, read by nothing (this
// stage's window is 2176..2179; `crates/engine/src/fused_args_head.rs:1082`
// pins `window(S_COLLAPSE)` as 2176..2240 and :30 records that the head band
// must stay empty because the tail runs S_COLLAPSE).
// GRID (10,1) BLOCK 256, SH_F32 = 0: 10 CTAs x 256 threads = 2560 = HIDDEN
//   exactly, one output element per thread. The fused CTA is exactly 256
//   threads, so every thread of CTAs 0..9 runs the body.
//   10 < FUSED_CTAS (`rustgpu/src/kernels/fused.rs:358`), so VIRTUAL-CTA REPLAY
//   IS NOT USED: fused CTAs 0..9 reproduce original blockIdx_x 0..9 directly and
//   CTAs 10..FUSED_CTAS return from `run` without work. That `cx.bx >= GRID.0`
//   return is LAYOUT MASKING, not a silent no-op (it is the fixed-grid analogue
//   of a `row >= m` guard: the served grid is always wider than this stage's
//   interval, so the arm fires on every launch by construction and cannot
//   suppress a required write); it stays a bare `return`. What must NOT stay
//   silent is a zeroed/garbage operand window, and that is what the `trap;`
//   below refuses.
// Coordinate-only: blockIdx_x -> cx.bx, blockDim_x -> BLOCK (= 256, the same
//   value), threadIdx_x -> cx.tid (fused tid = threadIdx_y*32 + threadIdx_x is
//   the 0..255 linear id of the same 256-thread block). The body has no
//   barrier, so no sync_n is needed.
// `l` UNUSED: the head tail runs once per step, not per layer.
use super::fused::Ctx;
use super::*;

/// Original launch grid: HIDDEN / 256 = 10 CTAs.
pub const GRID: (u32, u32) = (10, 1);
/// Original block was (256,1,1) = the fused CTA, so all threads run.
pub const BLOCK: usize = 256;

const BASE: usize = super::fused::S_COLLAPSE as usize * super::fused::ARG_STRIDE;
pub(crate) const A_XN: usize = BASE + 0;
pub(crate) const A_GATE: usize = BASE + 1;
pub(crate) const A_CUR: usize = BASE + 2;
pub(crate) const A_DIM: usize = BASE + 3;
const V_XN: usize = BASE + 32;
const V_GATE: usize = BASE + 33;
const V_CUR: usize = BASE + 34;
const VERIFY_W: u32 = super::fused::VERIFY_ROWS_MAX;
const BATCH_MAX_ROWS: u32 = 16;
const _: () = assert!(V_CUR - BASE < super::fused::ARG_STRIDE);
const _: () = assert!((GRID.0 as usize) * (BATCH_MAX_ROWS as usize) <= super::fused::FUSED_CTAS);

#[inline(always)]
unsafe fn ld_v4_f32_ro(p: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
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
unsafe fn collapse_cta(
    xn: *const f32,
    gate: *const f32,
    cur: *mut f32,
    ox: usize,
    tid: usize,
    d: usize,
) {
    if (d & 3) == 0 && (((xn as u64) | (gate as u64) | (cur as u64)) & 15) == 0 {
        if tid >= BLOCK / 4 {
            return;
        }
        let ev = ox * BLOCK + (tid << 2);
        if ev < d {
            // Software-pipelined 16B v4 loads across the 4 HC streams (4x fewer memory ops,
            // 100% coalesced 512B/warp, 0-ULP identical c = 0..3 sum order, <= 36 GPRs).
            let x0 = ld_v4_f32_ro(xn.add(ev));
            let g0 = ld_v4_f32_ro(gate.add(ev));
            let x1 = ld_v4_f32_ro(xn.add(d + ev));
            let g1 = ld_v4_f32_ro(gate.add(d + ev));

            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            s0 += x0.0 * sigmoid(g0.0);
            s1 += x0.1 * sigmoid(g0.1);
            s2 += x0.2 * sigmoid(g0.2);
            s3 += x0.3 * sigmoid(g0.3);

            let x2 = ld_v4_f32_ro(xn.add(2 * d + ev));
            let g2 = ld_v4_f32_ro(gate.add(2 * d + ev));

            s0 += x1.0 * sigmoid(g1.0);
            s1 += x1.1 * sigmoid(g1.1);
            s2 += x1.2 * sigmoid(g1.2);
            s3 += x1.3 * sigmoid(g1.3);

            let x3 = ld_v4_f32_ro(xn.add(3 * d + ev));
            let g3 = ld_v4_f32_ro(gate.add(3 * d + ev));

            s0 += x2.0 * sigmoid(g2.0);
            s1 += x2.1 * sigmoid(g2.1);
            s2 += x2.2 * sigmoid(g2.2);
            s3 += x2.3 * sigmoid(g2.3);

            s0 += x3.0 * sigmoid(g3.0);
            s1 += x3.1 * sigmoid(g3.1);
            s2 += x3.2 * sigmoid(g3.2);
            s3 += x3.3 * sigmoid(g3.3);

            super::st_v4_f32(cur.add(ev), s0 * 0.25, s1 * 0.25, s2 * 0.25, s3 * 0.25);
        }
    } else {
        let i = ox * BLOCK + tid;
        if i < d {
            let x0 = *xn.add(i); // c = 0
            let g0 = *gate.add(i);
            let x1 = *xn.add(1 * d + i); // c = 1
            let g1 = *gate.add(1 * d + i);
            let x2 = *xn.add(2 * d + i); // c = 2
            let g2 = *gate.add(2 * d + i);
            let x3 = *xn.add(3 * d + i); // c = 3
            let g3 = *gate.add(3 * d + i);
            let mut sum = 0.0f32;
            sum += x0 * sigmoid(g0);
            sum += x1 * sigmoid(g1);
            sum += x2 * sigmoid(g2);
            sum += x3 * sigmoid(g3);
            *cur.add(i) = sum * 0.25;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = l;
    // 10 CTAs < FUSED_CTAS: no replay, only fused CTAs 0..10 execute (see the
    // header note).
    if cx.bx >= GRID.0 as usize {
        return;
    }

    let xn = cx.ap::<f32>(A_XN) as *const f32;
    let gate = cx.ap::<f32>(A_GATE) as *const f32;
    let cur = cx.ap::<f32>(A_CUR);
    let dim = cx.a64(A_DIM) as i32;

    // W13 D-COLLAPSE (C4 defect class): the hole this stage used to keep. An
    // unfilled window (words 2176..2179 still the alloc_zeros the blob is built
    // from — producers: the four `put` calls at
    // `crates/engine/src/fused_args_head.rs:919-922`, and nothing else) reads
    // here as `xn = gate = cur = null, dim = 0`, the `i < d` coverage test
    // below then fails for ALL 2,560 threads, the stage writes not one byte,
    // the launch SUCCEEDS, and `S_SAMPLE` (`fused.rs:1678`, whose `SM_X` word
    // 1282 is the very same `d_cur` address —
    // `crates/engine/src/fused_args_tail.rs:608`, equality asserted at `:873`)
    // samples a `d_cur` nobody collapsed: the previous round's bytes consumed
    // as fresh. That is exactly the silent no-op C4 names.
    // The `dim > GRID.0 * BLOCK` arm is the mirror hole: a `dim` wider than the
    // 10x256 = 2,560 this fixed grid can reach leaves the tail of `d_cur`
    // unwritten with the same quiet success.
    // What deliberately does NOT become a trap: the `i < d` test below. With a
    // baked 10-CTA grid and HIDDEN = 2560 it is the layout overhang mask for a
    // narrower `dim` (bytes ARE still written for i < d), so trapping it would
    // be masking a real refusal with a fake one; and the `cx.bx >= GRID.0`
    // return above is the fixed-grid CTA mask, uniform and always taken by
    // CTAs 10..FUSED_CTAS. The degenerate arms — NOTHING written — are the ones
    // that must speak.
    // Both arms are cold on the served path: words 0/1/2 of this window are
    // registered required-non-null in the host ledger
    // (`crates/engine/src/fused_args.rs:1773`, `(34, &[0, 1, 2])  // S_COLLAPSE:
    // xn, gate, cur`) and all four words are installed by the live builder
    // (`crates/engine/src/fused_args_head.rs:759`
    // `build_fused_args_head_static`, `:919-922`) with `dim = HIDDEN = 2560`
    // (`crates/engine/src/fused_args_hc.rs:114`).
    // Placement: CTA-uniform, ahead of the first deref (the eight `*xn.add` /
    // `*gate.add` reads below) and there is no barrier in this port at all —
    // the round's `b!()` sits after the call (`fused.rs:1671`) — so this is
    // before the first `thread::sync_threads()` trivially.
    // Exemption: the build's body-free barrier walk launches this real entry
    // against a ZEROED blob to prove the barrier arithmetic
    // (`Ctx::is_barrier_walk`, `rustgpu/src/kernels/fused.rs:890` = `wt == 0`,
    // its rationale at `:875-889`), so an unconditional trap there is
    // `DriverError(719)` and a red device gate.
    if !cx.is_barrier_walk()
        && (xn.is_null()
            || gate.is_null()
            || cur.is_null()
            || dim <= 0
            || dim as usize > GRID.0 as usize * BLOCK)
    {
        super::refuse_trap();
    }

    // Body of rustgpu/src/main.rs:402-411. The ARITHMETIC is verbatim (same
    // operands, same c = 0..3 order, same `sum`, same `* 0.25`); the original
    // index is blockIdx_x * blockDim_x + threadIdx_x. The only deviation, K22:
    // the four loop trips are hoisted so all 8 loads are in flight before the
    // first arithmetic use (L-depth), see the note at the load block.
    collapse_cta(xn, gate, cur, cx.bx, cx.tid, dim as usize);
}

/// Multi-row verify twin of `run`: collapses `live_rows <= VERIFY_W` rows
/// (`V_XN`, `V_GATE` -> `V_CUR`) using `(10 * live_rows, 1)` CTAs.
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, live_rows: u32) {
    let dim = cx.a64(A_DIM) as i32;
    if !cx.is_barrier_walk()
        && (live_rows == 0
            || live_rows > VERIFY_W
            || cx.a64(V_XN) == 0
            || cx.a64(V_GATE) == 0
            || cx.a64(V_CUR) == 0
            || dim <= 0
            || dim as usize > GRID.0 as usize * BLOCK)
    {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() || live_rows == 0 {
        return;
    }
    let nv = GRID.0 as usize * live_rows as usize;
    if cx.bx >= nv {
        return;
    }
    let row = (cx.bx / GRID.0 as usize) as u32;
    let ox = cx.bx % GRID.0 as usize;
    let d = dim as usize;
    let xn = cx.ap_row::<f32>(V_XN, row, (4 * d) as u64 * 4) as *const f32;
    let gate = cx.ap_row::<f32>(V_GATE, row, (4 * d) as u64 * 4) as *const f32;
    let cur = cx.ap_row::<f32>(V_CUR, row, (d as u64) * 4);
    collapse_cta(xn, gate, cur, ox, cx.tid, d);
}

/// Multi-agent batched decode collapse (`m_dec in 1..=16`, `MULTISESS_BATCH_ABI_CONTRACT.md` §2.2):
/// collapses `m_dec` rows (`V_XN`, `V_GATE` -> `V_CUR`) using `nv = 10 * m_dec <= 160` CTAs
/// in 1 wave (`0 B` SMEM, `<= 32` GPRs, `0` spills), leaving `run()` and `run_verify()` untouched.
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, m_dec: u32) {
    let dim = cx.a64(A_DIM) as i32;
    if !cx.is_barrier_walk()
        && (m_dec == 0
            || m_dec > BATCH_MAX_ROWS
            || cx.a64(V_XN) == 0
            || cx.a64(V_GATE) == 0
            || cx.a64(V_CUR) == 0
            || dim <= 0
            || dim as usize > GRID.0 as usize * BLOCK)
    {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() || m_dec == 0 {
        return;
    }
    let nv = GRID.0 as usize * m_dec as usize;
    if cx.bx >= nv {
        return;
    }
    let row = (cx.bx / GRID.0 as usize) as u32;
    let ox = cx.bx % GRID.0 as usize;
    let d = dim as usize;
    let xn = cx.ap_row::<f32>(V_XN, row, (4 * d) as u64 * 4) as *const f32;
    let gate = cx.ap_row::<f32>(V_GATE, row, (4 * d) as u64 * 4) as *const f32;
    let cur = cx.ap_row::<f32>(V_CUR, row, (d as u64) * 4);
    collapse_cta(xn, gate, cur, ox, cx.tid, d);
}
