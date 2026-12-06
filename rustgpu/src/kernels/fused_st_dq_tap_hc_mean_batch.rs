// Stage `dq_tap_hc_mean_batch` (drafter id 83 = D_BASE+19). Contract: ../fused.rs.
// Drafter block 5312..5375 (id 83), disjoint from every base block and from
// id 82's 5248..5311; like its single-row twin this file reads its input
// pointer from the BASE side of the blob (CROSS-SET BIND below).
//
// Original kernel: rustgpu/src/kernels/dflash2.rs:1112-1137 (`pub unsafe fn
//   dflash2_tap_hc_mean_batch` at :1115, `#[kernel]` at :1113,
//   `#[launch_bounds(256, 4)]` at :1114)
//   over the SAME row helper `device_tap_hc_mean_row` at :1059-1079, which is
//   shared with `dflash2_tap_hc_mean` (id 82). Entry and helper DUPLICATED
//   below, unmodified; the original launch path and its oracle keep working.
//   K31 (this wave) ADDS an alignment-guarded 16 B/lane fast path in front of
//   the verbatim scalar loop in the duplicated helper; the fallback stays
//   byte-for-byte the original and every element's chain is bit-identical (see
//   "K31 L-WIDEN" under ARITHMETIC below). The row loop and the row ->
//   (src, dst) map are UNTOUCHED, so the per-row mean order is unchanged (V7).
//   CPU reference: dflash2.rs:4358-4375 `cpu_tap_hc_mean` applied per row
//   (exactly how the oracle builds `want`); device oracle: dflash2.rs:3285-3326
//   (n_rows = 2, slot 3, grid `(hidden.div_ceil(256), n_rows, 1)` x (256,1,1),
//   plus a poison/replay pass).
//
// Host call sites (the wiring this ports):
//   * crates/engine/src/dflash2_forward.rs:1879-1917 `launch_dflash2_tap_capture_batch`
//     -- grid `((h as u32).div_ceil(256), n_rows as u32, 1)` = (10, n_rows, 1)
//     at :1896, block (256,1,1), `shared_mem_bytes: 0` (`launch_cfg`
//     :1050-1056), args [res_hc_batch, whole `bufs.d_taps` (row 0), n_rows as
//     i32, slot as i32, h as i32]. When the batch entry is missing from the
//     loaded PTX it degrades to one `launch_dflash2_tap_capture_view` per row
//     (:1907-1915) -- i.e. id 82's kernel run n_rows times, which is the
//     equivalence check for this port.
//   * THE ONLY CALLERS: `capture_grouped_taps` native_engine.rs:9797-9815
//     (source `model.b.res` = the grouped `[t][4][2560]` trunk bank, row
//     stride `HC_DIM = 10240`, `:2424`; `rows = n.min(buf.max_chunk)`), reached
//     from the grouped loops at :9940 (verify), :10299 and :10550 (prefill).
//
// VERDICT: WIRED, not oracle-only (WE-F1 execution proof, this patch: the old
//   claim below was stale, the dispatcher contradicts it).
//   `fused_draft.rs:506` runs `fused_st_dq_tap_hc_mean_batch::run(cx, tap)` for
//   tap 0..4 inside the SERVED `draft_round` tap block (`DRAFT_TAPS = 5`,
//   fused_draft.rs:288) and bills those five intervals as boundaries 1..5
//   (`n_bound_draft`, fused_draft.rs:716-721); the id is in the served tables at
//   fused.rs:1051 and fused_args_draft.rs:278. Its :322 guard cannot fire on the
//   served shape -- 5313 `n_rows` is stamped 1 and 5314 `hidden` 2560
//   (fused_args_draft.rs:2196-2197), `l` < 5, and both pointers are installed
//   (5312 = src.d_taps at :2188; X_RES_HC word 64 = ops.bufs.res_hc at
//   fused_args_hc.rs:999). With `A_NROWS == 1` the row loop is
//   address-for-address id 82's, so mismatch risk 1/3's row-stride hole stays
//   closed. The remaining question -- fused_draft.rs:78-96 asks whether the
//   round should fire 82 instead, and id 82's launch count is data-dependent --
//   is the lead's, not a defect of this port. It is NOT a bf16/f32 twin of id 82
//   (same arithmetic, different row loop), which is why the body is ported
//   rather than stubbed.
//
// ARG PLAN (slot -> host expression that produces the value), base = SID*64 =
// 5312 (drafter region; blob = 96*64 = 6144 u64, CONTRACT.md):
//   5312 A_TAPS   -> bufs[si].d_taps ROW-0 base, f32[max_chunk*5*2560]
//                    (dflash2_forward.rs:1615, allocated :1728). The batch call
//                    site passes the whole slice, so NO row offset is folded
//                    here: row addressing is the body's `row * NUM_TAPS * d`.
//   5313 A_NROWS  -> `rows as u64` where `rows = n.min(buf.max_chunk)`
//                    (native_engine.rs:9804); the i32 `n_rows` at :1891.
//                    GRID.1 of the original launch, so it is a runtime operand
//                    (see GRID below). In the frozen decode blob it must be 1
//                    -- see mismatch risk 1.
//   5314 A_HIDDEN -> 2560u64 (`bufs.config.hidden_size`, == engine `HIDDEN`).
//   5315..5375    -> unused. In particular NO residual pointer is bound here:
//                    the input bank is base-side (CROSS-SET BIND below).
//   `l` carries the tap SLOT (0..5), same convention as id 82 and same
//   `dflash2_tap_slot` mapping (`dflash2_serve::TARGET_LAYER_IDS = [5, 15, 25,
//   35, 45]`, :65). DFLASH2_NUM_LAYERS == DFLASH2_NUM_TAPS == 5
//   (dflash2.rs:26, :35): a round has 5 taps, one per draft layer's feeding
//   base layer, and 5 draft layers -- the two counts coincide but this stage
//   is not a per-draft-layer loop.
//
// CROSS-SET BIND -- the seam where the two weight/buffer sets meet in ONE
// launch. The input bank is a BASE-model tensor (the trunk HC residual,
// `[4, 2560]` per row) and its pointer lives on the BASE side of the blob:
// slot `S_HC_NORM * ARG_STRIDE + 0` = 64, which `fused_st_hc_norm.rs:107`
// binds to `model.d_res_hc` (same address also in base slot 2048/2051 of
// `fused_st_combine_mega` and in `dt[MG_D_RES = 1]`). This drafter stage reads
// slot 64 rather than shadowing it, following `bind/head-taps.md` §2/§3: a tap
// reuses the base table through an index instead of getting a second copy of
// the pointer (its §7.8 is exactly the failure mode of binding the wrong
// block). Two consequences:
//   1. ONE source of truth: the drafter never owns the input address; the base
//      region that produced the bank binds it, the drafter reads it.
//   2. It is also a TIME-dependent read: `d_res_hc` is rewritten by
//      `S_COMBINE_MEGA` at every layer's +10/+20, so a tap must run after the
//      post-FFN mix of base layer 5/15/25/35/45 and before that bank is mixed
//      again -- see `fused_st_dq_tap_hc_mean.rs` header, rule 2 (identical for
//      this stage; only the row loop is added).
//   3. ROW STRIDE LIMIT: slot 64's tensor is `HC_DIM = 10240` f32, i.e. exactly
//      ONE `[4, 2560]` row (native_engine.rs:28, d_res_hc alloc). The body
//      derives row r at `r * 4 * hidden`, so with `A_NROWS > 1` this stage
//      reads past the bank the frozen blob binds. A grouped region therefore
//      needs a base-side bind of its row-major bank (`model.b.res`,
//      `[t_max][4][2560]`, native_engine.rs:2424) -- which is slices 4/7's
//      blob, not this file's; per CONTRACT.md this slice reports the need
//      instead of inventing a slot or a second value. With `A_NROWS == 1` the
//      body is address-for-address identical to id 82's.
//
// GRID (10, n_rows) BLOCK 256 SH_F32 = 0 (no `SharedArray` in the original,
//   dflash2.rs:1111 "local_size_bytes == 0"; `shared_mem_bytes: 0` at the call
//   site). VIRTUAL-CTA REPLAY over the launch-site grid `(div_ceil(h,256),
//   n_rows, 1)`: `nv = GRID.0 * n_rows` (n_rows is the runtime GRID.1 from slot
//   5313), `while vb < nv { ox = vb % GRID.0; oy = vb / GRID.0; ...;
//   vb += FUSED_CTAS }`. n_rows <= 37 gives one pass over the 376 resident CTAs;
//   above that a CTA replays several virtual CTAs, which is the case the 10x1
//   single twin never exercises.
//   Coordinate map (coordinate-only):
//     blockIdx_x -> ox = vb % GRID.0        blockIdx_y -> oy = vb / GRID.0
//     blockDim_x -> BLOCK (= 256)           threadIdx_x -> cx.tid
//     gridDim_x  -> GRID.0
//   so the original flat id is `ox * BLOCK + cx.tid` and the original stride is
//   `GRID.0 * BLOCK` = 2560. `GRID.1` is not a compile-time constant here
//   because the launch site builds it from `n_rows` (:1896); `pub const GRID`
//   below records the wired/oracle value (10, 1) and (10, 2) for the oracle.
//
// BARRIERS / ARENA: the body issues NO `bar.sync` -- no `sync_threads()`, no
//   `cx.sync_n(n)`, no `cx.sync_n_id(id, n)` -- so it contributes no (id, count)
//   to its interval and can be folded into any merged interval without
//   violating the one-(id,count)-per-interval rule (CONTRACT.md "Barriers and
//   shared arena"). The only barrier in its interval is the lead's
//   `stage_sync` rendezvous on the reserved id 2, which this file never uses
//   as a partial barrier. Arena words used: ZERO (`SH_F32 = 0`, `cx.sh_f32`
//   never called), so it claims no range in ARENA-PARTITION.md and can coexist
//   with a neighbour that uses offset 0. All early-outs are CTA-uniform (they
//   depend on `l`, the slots and `cx.bx`, never on `cx.tid`), so no CTA ever
//   reaches the interval's rendezvous half-populated.
//
// ARITHMETIC (verbatim): per (row, i) the SAME four loads and the SAME
//   left-associative chain `dst[i] = (s0 + s1 + s2 + s3) * 0.25f32` with
//   s0 = res[4*row*d + i], s1 = res[4*row*d + d + i], s2 = +2d, s3 = +3d --
//   i.e. `device_tap_hc_mean_row` called on `src = res + row*4*d` exactly as
//   dflash2.rs:1133-1135, whose helper body (:1069-1077) is copied unmodified.
//   The destination row offset is `row * DFLASH2_NUM_TAPS * d + slot * d`
//   (:1134, NUM_TAPS = 5). No reduction, no tree, no shuffle, no shared memory,
//   no transcendental, no widening: nothing can re-associate and the result of
//   element (row, i) is independent of which CTA/thread computes it.
// K31 L-WIDEN (this wave): when `d % 4 == 0` and BOTH the row's stream base and
//   the row's dst base are 16 B aligned, each lane owns GROUP g = 4 consecutive
//   elements `4g..4g+3` of its row and the four streams are read with
//   `ld.global.v4.b32` (16 B/lane; 512 B of contiguous useful bytes per warp
//   request instead of 128 B) and written with one `st.global.v4.b32`. Each
//   element still runs the identical ((s0+s1)+s2)+s3 then `* 0.25f32` chain on
//   the identical f32 bits (`f32::from_bits`/`to_bits` are bit-preserving), so
//   the fast path is bit-identical to the verbatim scalar fallback it guards
//   (rule 10). V7: group `g` of row `r` touches only row `r`'s elements and
//   `row`/`src`/`dst` addressing is unchanged, so the per-row mean ORDER is
//   unchanged; the loop form is preserved, just in 16 B units (`g < d/4`,
//   `g += stride`). The guard depends only on `d` and the two base pointers --
//   never on `cx.tid` or `row` -- so like every other early-out here it is
//   CTA-uniform and can never split a block at the interval's rendezvous.
//   Neither base is guaranteed-aligned by contract (both arrive via `cx.ap`),
//   hence a runtime check; at HEAD the bindings are standalone
//   `graph_cache::alloc_zeros` cudaMalloc slices and every row/slot/token
//   offset is a multiple of 4 elements, so the guard passes in production and
//   the fallback is kept only as a safety net.
//
// MISMATCH RISKS
//   WAVE13 RESIDUE PASS (this patch): risks 1, 2, 3 and 5 below were reachable
//   only through the guard's silent `return`, i.e. the file's one non-fused
//   route — F5 makes that a trap. `run` now reads its three window words plus
//   the base-side word 64, takes the body-free barrier-walk no-op door FIRST
//   (`Ctx::is_barrier_walk`, fused.rs:890 — that blob is zero BY DESIGN), and
//   otherwise refuses through `refuse_unfilled_window` (`ptx_asm!("trap;")`,
//   the `fused_st_dq_embed_batch.rs:157` idiom) on a null pointer, a
//   non-positive `n_rows`/`hidden`, an out-of-range tap slot, `n_rows > 1` or a
//   hidden wider than `GRID.0 * BLOCK`. Every arm is CTA-uniform, so no CTA
//   can be left parked, and this stage issues no barrier; the arithmetic, the
//   row loop, the (src, dst) map and the K31 guard are untouched, so on a
//   correctly filled blob the PTX-visible behaviour is bit-identical to before.
//   Words read, all with producers: 5312/5313/5314 (fused_args_draft.rs:2231,
//   :2239, :2240) and 64 (fused_args_hc.rs:1429; the header's older :999 cite
//   is stale). Served call: fused_draft.rs:506 in the `tap 0..DRAFT_TAPS` loop.
//
//   1. `A_NROWS > 1` on the frozen blob reads past `d_res_hc` (CROSS-SET BIND
//      rule 3). Loud only as garbage taps; the fix is a base-side row-major
//      bind owned by slices 4/7, not a value invented here.
//   2. `A_HIDDEN` vs baked GRID.0 = 10: a larger hidden leaves
//      `i >= GRID.0*BLOCK` unwritten (silent stale rows); a smaller one is
//      safe. The call site recomputes the grid from `hidden`, so the two must
//      be kept consistent by whoever fills 5314.
//   3. Slot coverage: `d_taps` is zeroed once at allocation (:1728) and never
//      re-zeroed, so a skipped tap keeps the previous token/chunk's mean.
//   4. Position: as id 82, the tap reads a bank the base program mutates;
//      running it in the wrong interval is a plausible-looking wrong read.
//   5. `l`-as-slot: passing a base layer index (5, 15, ...) trips
//      `slot >= DFLASH2_NUM_TAPS` and writes nothing.
//   6. Half-written feature rows: id 82 fills ONE slot per call, this fills one
//      slot for n_rows rows. Mixing the two arms on the same `d_taps` needs the
//      same row base (id 82 folds the token offset into the pointer, this one
//      addresses rows from the base), otherwise the row maps disagree.
//
// NOT PROVABLE STATICALLY: bit-identity (no GPU in this slice). The arithmetic
//   diff is empty by inspection, the original oracle (dflash2.rs:3285-3326)
//   already pins the kernel against the per-row CPU reference, and the
//   batch-vs-n-singles equivalence is asserted host-side at
//   dflash2_forward.rs:3642 `test_tap_hc_mean_batch_dispatch_and_geometry`.
//   The fused claim lands at V6 (dump `d_taps` on the eager and fused paths;
//   counters never reset, so a replay is a valid probe).
use super::fused::{Ctx, FUSED_CTAS};
use cuda_device::ptx_asm;

/// Drafter stage id (CONTRACT.md: `D_BASE = 64 .. 95`, `D_MAX = 96`). Slice 2
/// adds the `D_*` constants to `fused.rs`; restated here so this file parses
/// without an edit to a file this slice does not own.
pub const SID: u32 = 83;
/// Original launch grid x `div_ceil(hidden, 256)` = 10 at hidden = 2560; the
/// grid y of the real launch is the runtime `n_rows` (slot 5313), and the
/// oracle runs it at (10, 2) -- dflash2.rs:3305.
pub const GRID: (u32, u32) = (10, 1);
/// The original block is (256,1,1) = the fused CTA, so all 256 threads run.
pub const BLOCK: usize = 256;
/// No shared memory in the original and none added by the port.
pub const SH_F32: usize = 0;

/// `dflash2.rs:35` -- tap slots 0..4 for base layers [5, 15, 25, 35, 45]; also
/// the row pitch of `d_taps` in units of `hidden`.
const DFLASH2_NUM_TAPS: usize = 5;
/// HC stream count of the source bank (`4 * hidden` per row, `HC_DIM = 10240`).
const DFLASH2_HC_STREAMS: usize = 4;
/// Maximum row width of `model.b.res` (`fused::PRE_W = 16`).
const PRE_W: usize = super::fused::PRE_W as usize;
/// Maximum row width of `verify_round` (`VERIFY_W = 8`).
const VERIFY_W: usize = 8;

const BASE: usize = SID as usize * super::fused::ARG_STRIDE;
/// `[max_chunk, 5*2560]` tap feature bank, row-0 base (no offset folded in).
const A_TAPS: usize = BASE;
/// Rows of the grouped source bank == the original launch's gridDim.y.
const A_NROWS: usize = BASE + 1;
/// hidden size (2560) as the i32 the call site passes.
const A_HIDDEN: usize = BASE + 2;
/// Non-zero when target `decode_round` / `prefill_round` / `verify_round` has
/// already captured `[5, 15, 25, 35, 45]` taps in-flight (`R1`, `#579` word
/// `5315`): `run` skips overwriting `d_taps` while keeping the `5` `b!()`
/// intervals intact.
const A_TAPS_CAPTURED: usize = BASE + 3;

/// CROSS-SET BIND: base slot `S_HC_NORM * ARG_STRIDE + 0` == 64, the
/// `d_res_hc` f32[4*2560] single-row residual bank (`fused_st_hc_norm.rs:107`).
const X_RES_HC: usize = super::fused::S_HC_NORM as usize * super::fused::ARG_STRIDE;
/// Prefill/verify batch residual bank (`P_HC_NORM * ARG_STRIDE`):
/// `+0` `model.b.res` (`f32[T][4][2560]`), `+5` active rows, `+6` row stride (`HC_DIM`).
const P_BASE: usize = super::fused::P_HC_NORM as usize * super::fused::ARG_STRIDE;
const P_RES_HC: usize = P_BASE;
const P_RES_ROWS: usize = P_BASE + 5;
const P_RES_STRIDE: usize = P_BASE + 6;

const _: () = assert!(
    super::fused::P_HC_NORM == 54
        && P_BASE == 3456
        && X_RES_HC == 64
        && PRE_W == 16
        && VERIFY_W <= PRE_W
        && SH_F32 == 0,
    "SID 83 cross-set base/prefill residual bindings must match fused.rs"
);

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

/// K31 16 B/lane HC-mean row body (`d % 4 == 0` and 16 B alignment validated by caller).
/// Issues all 4 stream `ld.global.v4.f32` loads in parallel (1 RTT vs 4 serial) and preserves
/// the exact `(((s0 + s1) + s2) + s3) * 0.25f32` chain per element.
#[inline(always)]
unsafe fn device_tap_hc_mean_row(res_hc: *const f32, dst: *mut f32, d: u32, tid: u32, stride: u32) {
    let nvec = d >> 2;
    let mut g = tid;
    while g < nvec {
        let o = g << 2;
        let (a0, a1, a2, a3) = ld_v4_f32_ro(res_hc.add(o as usize));
        let (b0, b1, b2, b3) = ld_v4_f32_ro(res_hc.add((d + o) as usize));
        let (c0, c1, c2, c3) = ld_v4_f32_ro(res_hc.add((2 * d + o) as usize));
        let (e0, e1, e2, e3) = ld_v4_f32_ro(res_hc.add((3 * d + o) as usize));
        let r0 = (a0 + b0 + c0 + e0) * 0.25f32;
        let r1 = (a1 + b1 + c1 + e1) * 0.25f32;
        let r2 = (a2 + b2 + c2 + e2) * 0.25f32;
        let r3 = (a3 + b3 + c3 + e3) * 0.25f32;
        super::st_v4_f32(dst.add(o as usize), r0, r1, r2, r3);
        g += stride;
    }
}

/// Shared virtual-CTA replay helper reading `[row][4][hidden]` from `res_slot`
/// at `res_stride` f32 elements per row and writing tap slot `tap_slot` into
/// `A_TAPS` (`d_taps[row, tap_slot, 0..d]`). Dispatches `gx_v = (d/4).div_ceil(256)`
/// (`3` CTAs/row at `d = 2560`, eliminating 70% dead CTAs vs scalar `GRID.0 = 10`).
#[inline(always)]
unsafe fn replay_tap_hc_mean_slot(
    cx: &Ctx,
    res_slot: usize,
    tap_slot: u32,
    gy: u32,
    d: u32,
    res_stride: u32,
) {
    let mut gy_u = gy;
    let mut d_u = d;
    let mut rs_u = res_stride;
    let mut tap_u = tap_slot;
    ptx_asm!(
        "",
        inout("+r") gy_u,
        inout("+r") d_u,
        inout("+r") rs_u,
        inout("+r") tap_u,
        clobber("memory"),
    );
    let gx_v = (d_u >> 2).div_ceil(BLOCK as u32);
    let nv = gx_v * gy_u;
    let mut vb = cx.bx as u32;
    if vb >= nv {
        return;
    }
    let stride = gx_v * (BLOCK as u32);
    let res_base = cx.a64(res_slot) as *const f32;
    let taps_base = cx.a64(A_TAPS) as *mut f32;
    let tap_row_stride = (DFLASH2_NUM_TAPS as usize) * (d_u as usize);
    let tap_off = (tap_u as usize) * (d_u as usize);
    let rs_usize = rs_u as usize;
    while vb < nv {
        let ox = vb % gx_v;
        let row = vb / gx_v;
        let tid = ox * (BLOCK as u32) + (cx.tid as u32);
        let src = res_base.add((row as usize) * rs_usize);
        let dst = taps_base.add((row as usize) * tap_row_stride + tap_off);
        device_tap_hc_mean_row(src, dst, d_u, tid, stride);
        vb += FUSED_CTAS as u32;
    }
    ptx_asm!("", clobber("memory"));
}

/// One HC-mean tap over a grouped bank: `l` is the tap slot in 0..5 (ARG PLAN).
/// Supports `n_rows` in `1..=PRE_W`: `n_rows == 1` reads single-row `X_RES_HC`
/// (`S_HC_NORM` slot 64); `n_rows > 1` reads `P_HC_NORM` batch `b.res` (slot
/// 3456) when bound, or multi-row `X_RES_HC` when `P_RES_HC == 0` (standalone
/// oracle path).
#[inline(always)]
pub unsafe fn run(cx: &Ctx, l: u32) {
    let mut v_args = cx.args;
    ptx_asm!("", inout("+l") v_args, clobber("memory"));
    let n_rows = super::arg_u64(v_args, A_NROWS) as i32;
    let hidden = super::arg_u64(v_args, A_HIDDEN) as i32;
    if cx.is_barrier_walk() {
        return;
    }
    let taps_out = super::arg_u64(v_args, A_TAPS) as *const f32;
    let d = hidden as u32;
    if taps_out.is_null()
        || ((taps_out as u64) & 15) != 0
        || n_rows <= 0
        || n_rows as usize > PRE_W
        || hidden <= 0
        || (d & 3) != 0
        || (l as usize) >= DFLASH2_NUM_TAPS
        || (d as usize) > GRID.0 as usize * BLOCK
    {
        super::refuse_trap();
    }
    if super::arg_u64(v_args, A_TAPS_CAPTURED) != 0 {
        return;
    }

    let p_res = super::arg_u64(v_args, P_RES_HC) as *const f32;
    let x_res = super::arg_u64(v_args, X_RES_HC) as *const f32;
    let (res_slot, res_stride) = if n_rows > 1 && !p_res.is_null() {
        let p_stride = super::arg_u64(v_args, P_RES_STRIDE) as u32;
        let min_stride = (DFLASH2_HC_STREAMS as u32) * d;
        let stride = if p_stride >= min_stride {
            p_stride
        } else {
            min_stride
        };
        if ((p_res as u64) & 15) != 0 || (stride & 3) != 0 {
            super::refuse_trap();
        }
        (P_RES_HC, stride)
    } else {
        if x_res.is_null() || ((x_res as u64) & 15) != 0 {
            super::refuse_trap();
        }
        (X_RES_HC, (DFLASH2_HC_STREAMS as u32) * d)
    };
    replay_tap_hc_mean_slot(cx, res_slot, l, n_rows as u32, d, res_stride);
}

/// Zero-barrier inline tap capture for `decode_round` (`is_prefill == false`,
/// single-row `X_RES_HC`) and `prefill_round` (`is_prefill == true`, multi-row
/// `P_RES_HC` `model.b.res`) at target layers `[5, 15, 25, 35, 45]` (`p2_05`).
/// Returns cleanly when `cx.is_barrier_walk()` or `A_TAPS == 0` (target-only
/// boot with no DFlash2 drafter attached).
#[inline(always)]
pub unsafe fn run_tap_src(cx: &Ctx, l: u32, is_prefill: bool) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut v_args = cx.args;
    ptx_asm!("", inout("+l") v_args, clobber("memory"));
    let taps_out = super::arg_u64(v_args, A_TAPS) as *const f32;
    if taps_out.is_null() {
        return;
    }
    let hidden = super::arg_u64(v_args, A_HIDDEN) as i32;
    let d = hidden as u32;
    if ((taps_out as u64) & 15) != 0
        || hidden <= 0
        || (d & 3) != 0
        || (d as usize) > GRID.0 as usize * BLOCK
        || (l as usize) >= DFLASH2_NUM_TAPS
    {
        super::refuse_trap();
    }
    if is_prefill {
        let res_hc = super::arg_u64(v_args, P_RES_HC) as *const f32;
        let n_rows = super::arg_u64(v_args, P_RES_ROWS) as i32;
        let res_stride = super::arg_u64(v_args, P_RES_STRIDE) as u32;
        if res_hc.is_null()
            || ((res_hc as u64) & 15) != 0
            || n_rows <= 0
            || n_rows as usize > PRE_W
            || res_stride < (DFLASH2_HC_STREAMS as u32) * d
            || (res_stride & 3) != 0
        {
            super::refuse_trap();
        }
        replay_tap_hc_mean_slot(cx, P_RES_HC, l, n_rows as u32, d, res_stride);
    } else {
        let res_hc = super::arg_u64(v_args, X_RES_HC) as *const f32;
        if res_hc.is_null() || ((res_hc as u64) & 15) != 0 {
            super::refuse_trap();
        }
        replay_tap_hc_mean_slot(cx, X_RES_HC, l, 1, d, (DFLASH2_HC_STREAMS as u32) * d);
    }
}

/// Multi-row target tap capture for `verify_round` (`live_rows in 1..=VERIFY_W`,
/// `p2_10` §3.3). Reads `b.res` from `P_RES_HC` (`P_HC_NORM` slot 3456) and writes
/// `d_taps[0..live_rows, tap_slot, 0..d]`. Returns cleanly on barrier walk or
/// when `A_TAPS == 0` (target-only verify without drafter).
#[inline(always)]
pub unsafe fn run_verify(cx: &Ctx, tap_slot: u32, live_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut v_args = cx.args;
    ptx_asm!("", inout("+l") v_args, clobber("memory"));
    let taps_out = super::arg_u64(v_args, A_TAPS) as *const f32;
    if taps_out.is_null() {
        return;
    }
    let hidden = super::arg_u64(v_args, A_HIDDEN) as i32;
    let d = hidden as u32;
    let res_hc = super::arg_u64(v_args, P_RES_HC) as *const f32;
    if res_hc.is_null()
        || (((taps_out as u64) | (res_hc as u64)) & 15) != 0
        || live_rows == 0
        || live_rows as usize > VERIFY_W
        || (tap_slot as usize) >= DFLASH2_NUM_TAPS
        || hidden <= 0
        || (d & 3) != 0
        || (d as usize) > GRID.0 as usize * BLOCK
    {
        super::refuse_trap();
    }
    let p_stride = super::arg_u64(v_args, P_RES_STRIDE) as u32;
    let min_stride = (DFLASH2_HC_STREAMS as u32) * d;
    let res_stride = if p_stride >= min_stride {
        p_stride
    } else {
        min_stride
    };
    if (res_stride & 3) != 0 {
        super::refuse_trap();
    }
    replay_tap_hc_mean_slot(cx, P_RES_HC, tap_slot, live_rows, d, res_stride);
}

/// Stage-7C prologue inline uncaptured-tap fallback (`A_TAPS_CAPTURED == 0` only).
/// Returns `false` immediately on live spec decode (`A_TAPS_CAPTURED != 0`) with zero
/// tap memory traffic while preserving condition-3 validation. When `A_TAPS_CAPTURED == 0`,
/// computes ALL `5` tap slots (`0..DFLASH2_NUM_TAPS`) across all `376` CTAs in a single pass
/// (`0`-ULP bit-identical to 5 calls of `run`) and returns `true` so caller synchronizes.
#[inline(always)]
pub(crate) unsafe fn run_all_taps_if_uncaptured(cx: &Ctx) -> bool {
    let mut v_args = cx.args;
    ptx_asm!("", inout("+l") v_args, clobber("memory"));
    let n_rows = super::arg_u64(v_args, A_NROWS) as i32;
    let hidden = super::arg_u64(v_args, A_HIDDEN) as i32;
    if cx.is_barrier_walk() {
        return false;
    }
    let taps_out = super::arg_u64(v_args, A_TAPS) as *const f32;
    let d = hidden as u32;
    if taps_out.is_null()
        || ((taps_out as u64) & 15) != 0
        || n_rows <= 0
        || n_rows as usize > PRE_W
        || hidden <= 0
        || (d & 3) != 0
        || (d as usize) > GRID.0 as usize * BLOCK
    {
        super::refuse_trap();
    }
    if super::arg_u64(v_args, A_TAPS_CAPTURED) != 0 {
        return false;
    }

    let p_res = super::arg_u64(v_args, P_RES_HC) as *const f32;
    let x_res = super::arg_u64(v_args, X_RES_HC) as *const f32;
    let (res_slot, res_stride) = if n_rows > 1 && !p_res.is_null() {
        let p_stride = super::arg_u64(v_args, P_RES_STRIDE) as u32;
        let min_stride = (DFLASH2_HC_STREAMS as u32) * d;
        let stride = if p_stride >= min_stride {
            p_stride
        } else {
            min_stride
        };
        if ((p_res as u64) & 15) != 0 || (stride & 3) != 0 {
            super::refuse_trap();
        }
        (P_RES_HC, stride)
    } else {
        if x_res.is_null() || ((x_res as u64) & 15) != 0 {
            super::refuse_trap();
        }
        (X_RES_HC, (DFLASH2_HC_STREAMS as u32) * d)
    };

    let mut gy_u = n_rows as u32;
    let mut d_u = d;
    let mut rs_u = res_stride;
    ptx_asm!(
        "",
        inout("+r") gy_u,
        inout("+r") d_u,
        inout("+r") rs_u,
        clobber("memory"),
    );
    let gx_v = (d_u >> 2).div_ceil(BLOCK as u32);
    let per_tap = gx_v * gy_u;
    let nv_total = (DFLASH2_NUM_TAPS as u32) * per_tap;
    let mut vb = cx.bx as u32;
    if vb < nv_total {
        let stride = gx_v * (BLOCK as u32);
        let res_base = cx.a64(res_slot) as *const f32;
        let taps_base = cx.a64(A_TAPS) as *mut f32;
        let tap_row_stride = (DFLASH2_NUM_TAPS as usize) * (d_u as usize);
        let rs_usize = rs_u as usize;
        while vb < nv_total {
            let tap_u = vb / per_tap;
            let rem = vb - tap_u * per_tap;
            let ox = rem % gx_v;
            let row = rem / gx_v;
            let tid = ox * (BLOCK as u32) + (cx.tid as u32);
            let src = res_base.add((row as usize) * rs_usize);
            let dst = taps_base
                .add((row as usize) * tap_row_stride + (tap_u as usize) * (d_u as usize));
            device_tap_hc_mean_row(src, dst, d_u, tid, stride);
            vb += FUSED_CTAS as u32;
        }
        ptx_asm!("", clobber("memory"));
    }
    true
}
