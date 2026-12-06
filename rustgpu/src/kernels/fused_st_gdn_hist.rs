// Stage `gdn_hist` (id S_GDN_HIST = 7). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:534-546 (fn gdn_hist_shift at :535,
//   body 536-545), duplicated then K08-widened (4 f32/lane as one 16 B
//   ld/st.global.v4.f32 per row; the per-element value mapping is unchanged).
// Host call site: crates/engine/src/native_engine.rs:8897-8899, inside
//   `unsafe fn gdn_cert` (:8878, the GDN decode step):
//     f_gdn_hist_shift(model.sess[si].hist, model.d_qkv,
//                      hist_off as i32, 10240)
//     launched cfg1((40,1,1), (256,1,1)), hist_off = g*3*10240 (:8889).
//   Same kernel/shape at the AKS_GDN_LIMIT seam :11189-11192 (sess[0]).
// ENV/FLAG ARMS: none - one unconditional launch_builder call. The batched
//   ladder has no twin of this shift (it rotates the history inside
//   `gdn_conv_batch`, launched from `step_layer_grouped` at :6276-6290), so a
//   single-token decode is the only shape.
// ARG PLAN: S_GDN_HIST (id 7) reads 1 blob slot (window [448, 512)):
//     448 A_HIST -> cx.ap::<f32>(A_HIST) = model.sess[si].hist
//                   (pool base [36][3][10240] f32; + g*3*10240 in-kernel;
//                    dt[MG_D_GDN_HIST = 17] is retired to 0 for multi-session safety)
//     cur        -> cx.dt[MG_D_QKV = 18] (= model.d_qkv)
//     base       -> gg * 3 * 10240 f32
//     dim        -> constant 10240
// LAYER GATE: `run` self-gates with `if (l as usize + 1) % 4 == 0 { return; }`
//   so a QSA layer can never mutate persistent conv history.
// GRID (40,1,1) BLOCK 256, SH_F32 = 0. BLOCK == 256: all threads run the body
//   and the original has no barrier (no sync_n). K08 L-width: WIDTH = 4 f32
//   per lane, so 10 virtual CTAs x 256 lanes x 4 words == the 10240 columns
//   and every access is one 16 B ld/st.global.v4.f32. A lane owns the chunk
//   h[q..q+4], h[d+q..], h[2*d+q..], cur[q..]: it reads ALL three source rows
//   before it writes any, and no other lane touches that chunk, so the triple
//   shift stays bit-identical to the scalar original — a pure copy, each cell
//   receives the same source bits whoever moves them, and the rows are
//   d = 10240 f32 = 40 KiB apart so a 4-word chunk never crosses a row.
//   Alignment: hist = cx.ap::<f32>(A_HIST) and cur = dt[18] are whole-tensor
//   device pointers (model.sess[si].hist / model.d_qkv), cudaMalloc aligned;
//   base (gg*30720 f32) and every chunk offset (q*4 B, q % 4 == 0) are
//   multiples of 16 B.
use super::*;
use super::fused::{Ctx, FUSED_CTAS};

pub const GRID: (u32, u32) = (40, 1);
pub const BLOCK: usize = 256;

/// K08 L-width: f32 words per lane. 4 => every access below is one 16-byte
/// `ld.global.v4.f32` / `st.global.v4.f32`. `DIM % WIDTH == 0`
/// (10240 / 4 = 2560 chunks = 10 virtual CTAs of 256), so the `q < d` guard
/// never splits a chunk.
pub const WIDTH: usize = 4;

/// Original `dim` argument (the host's 10240i32, native_engine.rs:8898).
const DIM: usize = 10240;
/// One layer's conv history is [3][10240] f32 (native_engine.rs:8889).
const HIST_STRIDE: usize = 3 * DIM;

/// S_GDN_HIST (id 7) blob slot: word 0 of window [448, 512).
/// Matches `crates/engine/src/fused_args_gdn.rs::A_GDN_HIST_RING`.
const A_HIST: usize = super::fused::S_GDN_HIST as usize * super::fused::ARG_STRIDE + 0;
const _: () = assert!(A_HIST == 448, "S_GDN_HIST A_HIST moved off blob word 448");

const ROUTER_SID: usize = 16;
const A_DONE: usize = ROUTER_SID * super::fused::ARG_STRIDE;
const _: () = assert!(A_DONE == 1024, "router window moved off blob word 1024");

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
        *done.add(PART_OFF_REFUSE + super::fused::S_GDN_HIST as usize) = 1;
    }
}
/// WAVE13 P45 / job 3: the two `q < d` masks (`gdn_hist_shift` :107,
/// `gdn_hist_shift_pre` :253) are proven never to drop a real chunk instead of
/// being trusted not to. One virtual CTA covers `BLOCK * WIDTH` columns, the
/// walk runs `nv = DIM / (BLOCK * WIDTH)` of them, so the walk tiles DIM
/// EXACTLY (no remainder) and `nv <= GRID.0` keeps `ox = vb % GRID.0 == vb`
/// (no aliasing of two virtual CTAs onto one chunk). The pitch a *served*
/// launch actually uses is the blob word 45+3, and :277 refuses anything but
/// `DIM`, which extends the same proof to the runtime value.
const _: () = assert!(
    DIM % (BLOCK * WIDTH) == 0
        && DIM / (BLOCK * WIDTH) <= GRID.0 as usize
        && (DIM / (BLOCK * WIDTH)) * BLOCK * WIDTH == DIM,
    "gdn_hist: the 10240-column walk no longer tiles DIM exactly, so a masked \
     tail chunk would silently skip real columns of the history"
);

/// Ring shift h0 <= h1, h1 <= h2, h2 <= cur: K08 L-width of gdn_hist_shift
/// (rustgpu/src/main.rs:536-545) with blockIdx_x -> `ox`, threadIdx_x -> `tid`
/// (blockDim_x == BLOCK), base expanded to `base`, dim to `d`. Each lane moves
/// a 4-word chunk; the three vector loads above are all issued before the
/// three stores, so within the lane the read-before-overwrite order of the
/// original per-column sequence is preserved for every element.
#[inline(always)]
unsafe fn gdn_hist_shift(
    ox: usize,
    tid: usize,
    hist: *mut f32,
    cur: *const f32,
    base: usize,
    d: usize,
) {
    let q = (ox * BLOCK + tid) * WIDTH; // first column of this lane's chunk
    if q < d {
        let b = base;
        let h = hist.add(b);
        let (a0, a1, a2, a3) = super::ld_v4_f32(h.add(d + q)); // h[d+q..]   (read before row1 is written)
        let (c0, c1, c2, c3) = super::ld_v4_f32(h.add(2 * d + q)); // h[2d+q..] (read before row2 is written)
        let (v0, v1, v2, v3) = super::ld_v4_f32(cur.add(q)); // cur[q..]
        super::st_v4_f32(h.add(q), a0, a1, a2, a3); // h0 <= h1
        super::st_v4_f32(h.add(d + q), c0, c1, c2, c3); // h1 <= h2
        super::st_v4_f32(h.add(2 * d + q), v0, v1, v2, v3); // h2 <= cur
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // Self-gate on GDN layers only: never shift conv history on a QSA layer.
    if (l as usize + 1) % 4 == 0 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    let dt = cx.dt as *const u64;
    let hist = cx.ap::<f32>(A_HIST);
    if dt.is_null() {
        refuse_stamp(cx);
        return;
    }
    let cur = *dt.add(super::MG_D_QKV) as *const f32;
    if hist.is_null() || cur.is_null() {
        refuse_stamp(cx);
        let tmp = *dt.add(super::MG_D_GDN_TMP) as *mut f32;
        if !tmp.is_null() {
            *tmp = f32::NAN;
        }
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_f = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_f,
        clobber("memory"),
    );
    let cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let gg = l_f - (if l_f >= 3 { (l_f + 1) / 4 } else { 0 });
    let base = gg as usize * HIST_STRIDE;
    let dt = dt_u as *const u64;
    let hist = cx.ap::<f32>(A_HIST);
    let cur = *dt.add(super::MG_D_QKV) as *const f32;

    let nv = (DIM / (BLOCK * WIDTH)) as u32;
    let mut vb = bx_u;
    while vb < nv {
        let ox = (vb % GRID.0) as usize;
        let _oy = vb / GRID.0;
        gdn_hist_shift(ox, tid_u as usize, hist, cur, base, DIM);
        vb += FUSED_CTAS as u32;
    }
}

// ==== WAVE11-P1 PF09: the PRE_W-row prefill twin (`run_pre`) ================
// BRIEF-P1 §2.6 stage API: one `pub unsafe fn run_pre(cx, l)` beside `run`, same
//   module, no `mod` edit, operands from the P_GDN_HIST window (id 45, §2.4),
//   not the S_* one. Width PRE_W = 16 rows, masked tail, never skipped (§2.3).
// WHAT A w-ROW SHIFT IS: `run` is the n = 1 case of one general law. After a
//   chunk of n real rows the layer's 3-row history must hold the rows at
//   absolute positions (end-3, end-2, end-1) with end = n counted from the
//   chunk start. A position < 0 is still inside the OLD history (slot n+i), a
//   position >= 0 is a chunk row (n-3+i). Written as a per-slot source picker
//   that reduces to `run`'s h1, h2, cur at n = 1 -- so the m=1 leg is a special
//   case of this body, not a second implementation of it.
// WIDTH IS NOT WORK HERE: the row dimension is folded into WHICH ROW a lane
//   reads, never into how many lanes or intervals run. The column walk stays
//   DIM / (BLOCK * WIDTH) = 10 virtual CTAs x 256 lanes x 4 words at ANY n, so
//   run_pre executes ZERO grid barriers of its own and its n_bound_prefill
//   contribution is exactly the lead's one `b!()` for the interval -- the count
//   is width-invariant AND chunk-length-invariant, which is what §2.3 demands
//   (a launch executing fewer boundaries than n_bound never turns the epoch and
//   hangs at 376 resident CTAs, fused.rs:1638-1649).
// ORDER: like `run`, this stage runs AFTER the layer's conv stage
//   (fused.rs:1782-1783 prefill; gdn_cert conv :8894 / hist :8897 decode), and
//   THIS port is the pool's ONLY writer: conv's prefill twin reads the incoming
//   [3][10240] window and never stores it -- a second roll over-advances the
//   halo whenever n < HALO_ROWS. Within a lane all three source loads precede
//   any store, and rows are d = 40 KiB apart, so a 4-word chunk never straddles.
// ZERO NEW BYTES: hist -> sess[si].hist, cur -> the w-row conv-input tile (the
//   batch twin of d_qkv, PREFILL_CHUNK_MAX = 128 rows deep). Both operands and
//   every touched row already exist at width 16; nothing here allocates.
// REFUSAL, NOT RETIREMENT (R7 / P0-C5 R-E): a bad window (null base, n outside
//   1..=PRE_W, a row stride that is not the 10240 GDN channel count) poisons the
//   result word with NaN AND stamps this port's refuse flag in the H3 region,
//   and leaves the persistent history ALONE -- the same split fused_st_ple_conv
//   .rs:242-246 makes ("a refuse must be visible in the bits, and must not
//   rotate state").
// ---- P_GDN_HIST (window 45) word claims; PF07 owns the fill ----------------

/// The legacy padded prefill width (`16`) and Wide-`W` maximum chunk width (`1024`).
pub const PRE_W: u32 = 16;
pub const PRE_W_MAX: u32 = 2048;

/// Keep compatibility whether `fused::PRE_W` remains `16` (legacy pin) or moves to `PRE_W_MAX`.
const _: () = assert!(
    super::fused::PRE_W == PRE_W || super::fused::PRE_W == PRE_W_MAX,
    "gdn_hist: `fused::PRE_W` drifted outside {{PRE_W, PRE_W_MAX}}"
);

/// The H3 refuse region, RE-DERIVED from this crate's own formulas exactly as
/// fused_st_ple_conv.rs:104-118 does -- no 1184 / 96 / 1055 typed here.
const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;
const _: () = assert!(
    PART_OFF_REFUSE == 1184 && PART_PORT_SLOTS == 96,
    "H3 moved the refuse region out from under the ports that stamp it"
);






/// Phase 2 post-accept conv1d history commit (`p2_11` §3.5, boundary 975).
///
/// Shifts all 36 GDN layers' `sess[si].hist` (`[36][3][10240]`) by
/// `commit_len = accepted_drafts + 1` (`1..=VERIFY_ROWS_MAX`) using
/// `VGDN_ACCEPT_META[0] = accepted_drafts`. In Wave-6 Tree-2 mode
/// (`SPEC_FLAG_TREE2_VERIFY` set, `B_ROW_META_PTR == 0`, `W94_TREE2_WIN_PATH_PTR != 0`),
/// shifts along the winning branch `[0, win_path[1], ..., win_path[depth]]` (`depth <= 3`).
/// Reads all 3 source rows into registers via 16B `ld_v4` before issuing any `st_v4` store
/// so `commit_len < 3` preserves `old_h1`/`old_h2` without write-after-read aliasing.
#[inline(always)]
pub unsafe fn run_commit_accepted(cx: &Ctx) {
    if cx.is_barrier_walk() {
        return;
    }
    let meta = cx.a64(super::fused::VGDN_ACCEPT_META) as *const u32;
    let hist_pool = cx.a64(super::fused::VGDN_HIST_POOL) as *mut f32;
    let v_qkv_base = cx.a64(super::fused::VGDN_QKV_BASE) as *const f32;
    let v_qkv_stride = cx.a64(super::fused::VGDN_QKV_STRIDE) as usize;
    if meta.is_null() || hist_pool.is_null() || v_qkv_base.is_null() || v_qkv_stride == 0 {
        ptx_asm!("trap;");
    }
    let commit_len = (*meta as usize) + 1;
    if commit_len > super::fused::VERIFY_ROWS_MAX as usize {
        ptx_asm!("trap;");
    }

    let mut args_u = cx.args;
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") args_u,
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
    let meta = cx.a64(super::fused::VGDN_ACCEPT_META) as *const u32;
    let commit_len = (*meta as usize) + 1;
    let v_qkv_stride = cx.a64(super::fused::VGDN_QKV_STRIDE);
    let tree2_wp = if cx.a64(B_ROW_META_PTR) == 0
        && (cx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
    {
        cx.a64(TREE2_WIN_PATH_PTR) as *const u32
    } else {
        core::ptr::null()
    };
    let (tree2_on, tr1, tr2, tr3) = if !tree2_wp.is_null() {
        if commit_len > 4 {
            ptx_asm!("trap;");
        }
        (
            true,
            (*tree2_wp.add(1) as usize) & 7,
            (*tree2_wp.add(2) as usize) & 7,
            (*tree2_wp.add(3) as usize) & 7,
        )
    } else {
        (false, 1usize, 2usize, 3usize)
    };

    const GDN_LAYERS: u32 = 36;
    const VCTAS_PER_LAYER: u32 = (DIM / (BLOCK * WIDTH)) as u32; // 10
    const TOTAL_VCTAS: u32 = GDN_LAYERS * VCTAS_PER_LAYER; // 360 <= 376

    let mut vb = bx_u;
    while vb < TOTAL_VCTAS {
        let gg = vb / VCTAS_PER_LAYER;
        let ox = (vb % VCTAS_PER_LAYER) as usize;
        let q = (ox * BLOCK + tid_u as usize) * WIDTH;
        let h = cx.ap_row::<f32>(super::fused::VGDN_HIST_POOL, gg, (HIST_STRIDE * 4) as u64);
        let qkv = cx.ap_row::<f32>(super::fused::VGDN_QKV_BASE, gg, v_qkv_stride * 4) as *const f32;

        let (r0, r1, r2) = if tree2_on {
            if commit_len == 4 {
                (
                    super::ld_v4_f32(qkv.add(tr1 * DIM + q)),
                    super::ld_v4_f32(qkv.add(tr2 * DIM + q)),
                    super::ld_v4_f32(qkv.add(tr3 * DIM + q)),
                )
            } else if commit_len == 3 {
                (
                    super::ld_v4_f32(qkv.add(q)),
                    super::ld_v4_f32(qkv.add(tr1 * DIM + q)),
                    super::ld_v4_f32(qkv.add(tr2 * DIM + q)),
                )
            } else if commit_len == 2 {
                (
                    super::ld_v4_f32(h.add(2 * DIM + q)), // old_h2
                    super::ld_v4_f32(qkv.add(q)),         // qkv[0]
                    super::ld_v4_f32(qkv.add(tr1 * DIM + q)),
                )
            } else {
                // commit_len == 1 (anchor only; all drafts rejected)
                (
                    super::ld_v4_f32(h.add(1 * DIM + q)), // old_h1
                    super::ld_v4_f32(h.add(2 * DIM + q)), // old_h2
                    super::ld_v4_f32(qkv.add(q)),         // qkv[0]
                )
            }
        } else if commit_len >= 3 {
            let base = commit_len - 3;
            (
                super::ld_v4_f32(qkv.add(base * DIM + q)),
                super::ld_v4_f32(qkv.add((base + 1) * DIM + q)),
                super::ld_v4_f32(qkv.add((base + 2) * DIM + q)),
            )
        } else if commit_len == 2 {
            (
                super::ld_v4_f32(h.add(2 * DIM + q)), // old_h2
                super::ld_v4_f32(qkv.add(q)),         // qkv[0]
                super::ld_v4_f32(qkv.add(DIM + q)),   // qkv[1]
            )
        } else {
            // commit_len == 1 (anchor only; all drafts rejected)
            (
                super::ld_v4_f32(h.add(1 * DIM + q)), // old_h1
                super::ld_v4_f32(h.add(2 * DIM + q)), // old_h2
                super::ld_v4_f32(qkv.add(q)),         // qkv[0]
            )
        };

        super::st_v4_f32(h.add(q), r0.0, r0.1, r0.2, r0.3);
        super::st_v4_f32(h.add(DIM + q), r1.0, r1.1, r1.2, r1.3);
        super::st_v4_f32(h.add(2 * DIM + q), r2.0, r2.1, r2.2, r2.3);
        vb += FUSED_CTAS as u32;
    }
}

// ---- Wave 3C Multi-Agent Batched Speculative Decode Window 93 & Wave-6 Tree-2 Window 94 constants ----
const B_META_BASE: usize = 93 * super::fused::ARG_STRIDE; // 5952
const B_ROW_META_PTR: usize = B_META_BASE + 0; // 5952: *const BatchRowMeta ([16], 64 B/row)
const B_MODE_FLAGS: usize = B_META_BASE + 10; // 5962: bit 3 = BATCH_MODE_MULTI_SPEC
const B_SPEC_CTRL_PTR: usize = B_META_BASE + 14; // 5966: *mut BatchSpecCtrl (256 B)
const BATCH_MODE_MULTI_SPEC: u64 = 1 << 3;
const TREE2_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066
const TREE2_WIN_PATH_PTR: usize = 94 * super::fused::ARG_STRIDE + 62; // 6078
const SPEC_FLAG_TREE2_VERIFY: u64 = 1 << 8; // 256
const BATCH_MAX_ROWS: usize = 16;
const BATCH_META_STRIDE_B: u64 = 64;
const BATCH_META_OFF_GDN_HIST: u64 = 8; // BatchRowMeta.gdn_hist_ptr at byte offset 0x08
const CTRL_OFF_NGROUPS: u64 = 0x00;
const CTRL_OFF_ROW_START: u64 = 0x08;
const CTRL_OFF_ROW_LEN: u64 = 0x10;
const CTRL_OFF_ACC_CNT: u64 = 0x58;
const CTRL_MAX_GROUPS: u32 = 8;

const _: () = assert!(
    B_META_BASE == 5952
        && B_ROW_META_PTR == 5952
        && B_MODE_FLAGS == 5962
        && B_SPEC_CTRL_PTR == 5966
        && BATCH_MODE_MULTI_SPEC == 8
        && TREE2_SPEC_MODE_FLAGS == 6066
        && TREE2_WIN_PATH_PTR == 6078
        && SPEC_FLAG_TREE2_VERIFY == 256
        && BATCH_META_STRIDE_B == 64
        && BATCH_META_OFF_GDN_HIST == 8,
    "Wave 3C gdn_hist Window 93 / Wave-6 Tree-2 Window 94 ABI constants drifted"
);

/// Wave 3C post-accept batched GDN conv1d history commit (`36` GDN layers x `n_groups` groups,
/// `0 B` SMEM, `<= 28` GPRs, `0` spills): advances each group `g`'s `meta[rs].gdn_hist_ptr` across
/// all `36` GDN layers by `ctrl.accepted_cnt[g]` (`1..=row_len[g]`) from `VGDN_QKV_BASE`
/// (`16`-row staging slab), reading all 3 `ld_v4_f32` source rows before any `st_v4_f32` store.
#[inline(always)]
pub(crate) unsafe fn run_commit_accepted_batched(cx: &Ctx) {
    if cx.is_barrier_walk() || cx.args == 0 {
        return;
    }
    if (cx.a64(B_MODE_FLAGS) & BATCH_MODE_MULTI_SPEC) == 0 {
        return;
    }
    let meta_base = cx.a64(B_ROW_META_PTR);
    let ctrl_ptr = cx.a64(B_SPEC_CTRL_PTR);
    let v_qkv_base = cx.a64(super::fused::VGDN_QKV_BASE);
    let v_qkv_stride = cx.a64(super::fused::VGDN_QKV_STRIDE);
    if meta_base == 0 || ctrl_ptr == 0 || v_qkv_base == 0 || v_qkv_stride == 0 {
        ptx_asm!("trap;");
        return;
    }
    let n_groups_chk = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);
    if n_groups_chk == 0 || n_groups_chk > CTRL_MAX_GROUPS {
        ptx_asm!("trap;");
        return;
    }

    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    ptx_asm!(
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
    let meta_base = cx.a64(B_ROW_META_PTR);
    let ctrl_ptr = cx.a64(B_SPEC_CTRL_PTR);
    let v_qkv_stride = cx.a64(super::fused::VGDN_QKV_STRIDE);
    let n_groups = *((ctrl_ptr + CTRL_OFF_NGROUPS) as *const u32);

    const GDN_LAYERS: u32 = 36;
    const VCTAS_PER_LAYER_W4: u32 = (DIM / (BLOCK * WIDTH)) as u32; // 10
    const VCTAS_PER_GROUP_W4: u32 = GDN_LAYERS * VCTAS_PER_LAYER_W4; // 360
    const WIDTH_W8: usize = 8;
    const VCTAS_PER_LAYER_W8: u32 = (DIM / (BLOCK * WIDTH_W8)) as u32; // 5
    const VCTAS_PER_GROUP_W8: u32 = GDN_LAYERS * VCTAS_PER_LAYER_W8; // 180
    const _: () = assert!(
        DIM == (VCTAS_PER_LAYER_W8 as usize) * BLOCK * WIDTH_W8
            && VCTAS_PER_LAYER_W8 == 5
            && VCTAS_PER_GROUP_W8 == 180,
        "gdn_hist batched 2x16B width-8 geometry drifted"
    );

    // For `n_groups >= 2` (2..=8 concurrent agents), use `2 x 16 B` (`WIDTH_W8 = 8` f32/lane,
    // 180 VCTAs/group -> `2` agents fit in 1 wave, `5` agents cut `5 -> 2.4` waves with 2x ILP).
    // For `n_groups == 1`, keep `360` VCTAs (`10`/layer) to fill 360/376 CTAs in 1 wave.
    if n_groups >= 2 {
        let total_vctas = n_groups * VCTAS_PER_GROUP_W8;
        let mut vb = bx_u;
        while vb < total_vctas {
            let g = vb / VCTAS_PER_GROUP_W8;
            let rem = vb - g * VCTAS_PER_GROUP_W8;
            let gg = rem / VCTAS_PER_LAYER_W8;
            let ox = (rem - gg * VCTAS_PER_LAYER_W8) as usize;
            let q = (ox * BLOCK + tid_u as usize) * WIDTH_W8;

            let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (g as u64)) as *const u8) as usize;
            let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (g as u64)) as *const u8) as usize;
            let commit_len =
                *((ctrl_ptr + CTRL_OFF_ACC_CNT + (g as u64) * 4) as *const u32) as usize;
            if rl == 0 || commit_len == 0 || commit_len > rl || rs + rl > BATCH_MAX_ROWS {
                ptx_asm!("trap;");
                return;
            }
            let hist_base =
                *((meta_base + (rs as u64) * BATCH_META_STRIDE_B + BATCH_META_OFF_GDN_HIST)
                    as *const u64) as *mut f32;
            let h = hist_base.add((gg as usize) * HIST_STRIDE);
            let qkv = (cx.ap_row::<f32>(super::fused::VGDN_QKV_BASE, gg, v_qkv_stride * 4)
                as *const f32)
                .add(rs * DIM);

            let (s0, s1, s2) = if commit_len >= 3 {
                let base = commit_len - 3;
                (
                    qkv.add(base * DIM + q),
                    qkv.add((base + 1) * DIM + q),
                    qkv.add((base + 2) * DIM + q),
                )
            } else if commit_len == 2 {
                (h.add(2 * DIM + q) as *const f32, qkv.add(q), qkv.add(DIM + q))
            } else {
                (
                    h.add(1 * DIM + q) as *const f32,
                    h.add(2 * DIM + q) as *const f32,
                    qkv.add(q),
                )
            };

            // Read all 6 16B vectors BEFORE issuing any store (WAR-safe for `commit_len < 3`).
            let r0a = super::ld_v4_f32(s0);
            let r0b = super::ld_v4_f32(s0.add(4));
            let r1a = super::ld_v4_f32(s1);
            let r1b = super::ld_v4_f32(s1.add(4));
            let r2a = super::ld_v4_f32(s2);
            let r2b = super::ld_v4_f32(s2.add(4));

            super::st_v4_f32(h.add(q), r0a.0, r0a.1, r0a.2, r0a.3);
            super::st_v4_f32(h.add(q + 4), r0b.0, r0b.1, r0b.2, r0b.3);
            super::st_v4_f32(h.add(DIM + q), r1a.0, r1a.1, r1a.2, r1a.3);
            super::st_v4_f32(h.add(DIM + q + 4), r1b.0, r1b.1, r1b.2, r1b.3);
            super::st_v4_f32(h.add(2 * DIM + q), r2a.0, r2a.1, r2a.2, r2a.3);
            super::st_v4_f32(h.add(2 * DIM + q + 4), r2b.0, r2b.1, r2b.2, r2b.3);
            vb += FUSED_CTAS as u32;
        }
        return;
    }

    let total_vctas = n_groups * VCTAS_PER_GROUP_W4;

    let mut vb = bx_u;
    while vb < total_vctas {
        let g = vb / VCTAS_PER_GROUP_W4;
        let rem = vb - g * VCTAS_PER_GROUP_W4;
        let gg = rem / VCTAS_PER_LAYER_W4;
        let ox = (rem - gg * VCTAS_PER_LAYER_W4) as usize;
        let q = (ox * BLOCK + tid_u as usize) * WIDTH;

        let rs = *((ctrl_ptr + CTRL_OFF_ROW_START + (g as u64)) as *const u8) as usize;
        let rl = *((ctrl_ptr + CTRL_OFF_ROW_LEN + (g as u64)) as *const u8) as usize;
        let commit_len = *((ctrl_ptr + CTRL_OFF_ACC_CNT + (g as u64) * 4) as *const u32) as usize;
        if rl == 0 || commit_len == 0 || commit_len > rl || rs + rl > BATCH_MAX_ROWS {
            ptx_asm!("trap;");
            return;
        }
        let hist_base = *((meta_base + (rs as u64) * BATCH_META_STRIDE_B + BATCH_META_OFF_GDN_HIST)
            as *const u64) as *mut f32;
        let h = hist_base.add((gg as usize) * HIST_STRIDE);
        let qkv = (cx.ap_row::<f32>(super::fused::VGDN_QKV_BASE, gg, v_qkv_stride * 4)
            as *const f32)
            .add(rs * DIM);

        let (r0, r1, r2) = if commit_len >= 3 {
            let base = commit_len - 3;
            (
                super::ld_v4_f32(qkv.add(base * DIM + q)),
                super::ld_v4_f32(qkv.add((base + 1) * DIM + q)),
                super::ld_v4_f32(qkv.add((base + 2) * DIM + q)),
            )
        } else if commit_len == 2 {
            (
                super::ld_v4_f32(h.add(2 * DIM + q)), // old_h2
                super::ld_v4_f32(qkv.add(q)),         // qkv_g[0]
                super::ld_v4_f32(qkv.add(DIM + q)),   // qkv_g[1]
            )
        } else {
            (
                super::ld_v4_f32(h.add(1 * DIM + q)), // old_h1
                super::ld_v4_f32(h.add(2 * DIM + q)), // old_h2
                super::ld_v4_f32(qkv.add(q)),         // qkv_g[0]
            )
        };

        super::st_v4_f32(h.add(q), r0.0, r0.1, r0.2, r0.3);
        super::st_v4_f32(h.add(DIM + q), r1.0, r1.1, r1.2, r1.3);
        super::st_v4_f32(h.add(2 * DIM + q), r2.0, r2.1, r2.2, r2.3);
        vb += FUSED_CTAS as u32;
    }
}
