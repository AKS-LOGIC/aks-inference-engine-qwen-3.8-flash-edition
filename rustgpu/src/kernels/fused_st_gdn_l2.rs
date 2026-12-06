// Stage `gdn_l2` (id S_GDN_L2 = 8). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:1829-1861 (`fn l2norm_heads_kernel` at
//   1830, body 1831-1860), pass-1 verbatim, pass-2 K08-widened/deepened:
//   in-place L2 normalisation of each head's contiguous 128-wide row,
//   128-thread block, SS[tid] strided load (i += 128) then the exact tree
//   `SS[tid] += SS[tid + st]` for st = 64, 32, 16, 8, 4, 2, 1, then
//   `xt[i] *= 1/(SS[0]+1e-6).sqrt()` — the tree stays SCALAR (lane t owns
//   element t: any regrouping reassociates the sum and moves the V4 hashes),
//   while pass 2 becomes 32 lanes x one hoisted 16 B ld.global.v4.f32 + one
//   st.global.v4.f32 (elementwise scale: bit-identical under any ownership).
// Host call sites:
//   * crates/engine/src/native_engine.rs:8900-8902 (fn gdn_cert at :8878, the
//     mega / decode path): f_l2norm(qk_view, 32, 128) where
//     qk_view = model.d_gdn_tmp.slice(0..4096) -- q (2048) and k (2048) are
//     contiguous in the conv output, so one launch normalises all 32 heads
//     (16 q + 16 k); launched cfg1((32,1,1),(128,1,1)).
//   * serial twin :11201 (the gdn debug/dump path, gdn_step_cpu's prologue),
//     identical args and shape.
// ENV/FLAG ARMS: none. `f_l2norm` is the one entry (load_function
//   "l2norm_heads_kernel"); the batched ladder's `l2norm2_batch` /
//   `l2norm_batch` are different entries with different trees and belong to the
//   n_pos > 1 path only, which a single-token `fused_decode` never reaches.
// ARG PLAN (slot -> host expression that produces the value), slots start at
// 512 (8 * 64):
//   512 A_X     -> model.d_gdn_tmp.slice(0..4096).device_ptr()
//                  (*mut f32, in-place; 32 * 128 = 4096 f32). Layer-invariant:
//                  the conv stage rewrites d_gdn_tmp every layer, so the same
//                  base serves every GDN layer.
//   513 A_HEADS -> 32u64        (the host's `32i32`)
//   514 A_DIM   -> 128u64       (the host's `128i32`)
// GRID (32,1,1) BLOCK 128, SH_F32 = 128: the original `SS: SharedArray<f32,
//   128>` stands at arena offsets 0..128. BLOCK 128 < 256: the body runs under
//   `if cx.tid < 128` with cx.tid as the original threadIdx_x, and every
//   thread::sync_threads() becomes cx.sync_n(128) (same pattern as
//   fused_st_out_proj.rs). No trailing barrier is needed: nv = 32 < 376, so a
//   physical CTA replays at most one virtual CTA and nothing is read after the
//   last barrier.
// l is the layer index: the original is emitted only on GDN layers
//   (is_qsa = (l+1)%4 == 0 selects the QSA branch, native_engine.rs:8670,
//   reaching gdn_cert at :8808), so this stage returns early on QSA layers.
// Coordinate-only port for pass 1: blockIdx.x -> ox, threadIdx_x -> cx.tid,
//   `heads`/`dim` from the args blob; arithmetic, loop form, the strided
//   `i += 128` walk and the 64..1 reduction tree are byte-for-byte the
//   original's. K08 touches pass 2 only: the same 128 elements are read (as
//   one hoisted v4 chunk per lane 0..31, issued BEFORE the reduction, hiding
//   their latency behind the sync_n set) and written back scaled (one v4
//   store). Element e of the row is still x[e] * scale with the same scale
//   register and one rounding step, and nothing writes the row between the
//   hoisted load and the store (the tree touches `ss` only; each virtual CTA
//   owns its own head row; gdn_hist uses dt[17]/dt[18], not d_gdn_tmp), so
//   the output bits are unchanged. If d != 128 (not the wired arg, A_DIM =
//   128u64) the ORIGINAL scalar pass-2 loop runs as fallback.
use super::fused::{Ctx, FUSED_CTAS};

/// Original launch grid: one virtual CTA per head (32 heads = 16 q + 16 k).
pub const GRID: (u32, u32) = (32, 1);
/// Original block was (128,1,1); the fused CTA has 256 threads, so threads
/// 128..255 exit and the body's barriers count 128 arrivals.
pub const BLOCK: usize = 128;

const A_X: usize = super::fused::S_GDN_L2 as usize * super::fused::ARG_STRIDE;
const A_HEADS: usize = A_X + 1;
const A_DIM: usize = A_X + 2;

/// Body from rustgpu/src/main.rs:1830 (`l2norm_heads_kernel`): pass 1 and the
/// SS tree verbatim; K08 hoists and widens pass 2 (see header). Only the
/// coordinates are parameters: blockIdx.x -> `h`, threadIdx_x -> `tid`, and
/// the static `SS` -> the CTA arena word `ss`.
#[inline(always)]
unsafe fn l2norm_heads(
    x: *mut f32,
    heads: i32,
    dim: i32,
    tid: usize,
    h: u32,
    ss: *mut f32,
    cx: &Ctx,
) {
    if (h as i32) < heads {
        let d = dim as usize;
        let xt = x.add(h as usize * d);
        // K08 L-depth: the pass-2 chunks are loaded HERE, as one 16 B stream
        // in flight across the whole sync_n set, instead of being re-read
        // scalarly after it. The bits are the same as that later read: the
        // row's only writer is this virtual CTA's pass 2, which runs after.
        let wide = d == 128;
        let mut pv = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if wide && tid < 32 {
            pv = super::ld_v4_f32(xt.add(tid * 4));
        }
        let mut sum = 0.0f32;
        let mut i = tid;
        while i < d {
            let v = *xt.add(i);
            sum += v * v;
            i += 128;
        }
        *ss.add(tid) = sum;
        cx.sync_n(128);
        let mut st = 64usize;
        while st > 0 {
            if tid < st {
                *ss.add(tid) = *ss.add(tid) + *ss.add(tid + st);
            }
            cx.sync_n(128);
            st /= 2;
        }
        let scale = 1.0 / (*ss.add(0) + 1e-6).sqrt();
        if wide {
            // K08 L-width: 32 lanes x one 16 B store replaces 128 lanes x one
            // 4 B read-modify-write. Element e = pv.j * scale, the same
            // operand bits and the same single rounding as the original RMW.
            if tid < 32 {
                super::st_v4_f32(
                    xt.add(tid * 4),
                    pv.0 * scale,
                    pv.1 * scale,
                    pv.2 * scale,
                    pv.3 * scale,
                );
            }
        } else {
            let mut i = tid;
            while i < d {
                *xt.add(i) *= scale;
                i += 128;
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // GDN layers only (native_engine.rs:8670 / :8808).
    if (l as usize + 1) % 4 == 0 { return; }
    if cx.tid >= BLOCK { return; }
    let x = cx.ap::<f32>(A_X);
    let heads = cx.a64(A_HEADS) as i32;
    let dim = cx.a64(A_DIM) as i32;
    let ss = cx.sh_f32(0);
    let nv = (GRID.0 * GRID.1) as usize;
    let mut vb = cx.bx;
    while vb < nv {
        let ox = (vb % GRID.0 as usize) as u32;
        let _oy = vb / GRID.0 as usize; // GRID.1 == 1, kept for the mapping
        l2norm_heads(x, heads, dim, cx.tid, ox, ss, cx);
        vb += FUSED_CTAS;
    }
}

// ==== WAVE11-P1 PF09: the PRE_W-row prefill twin (`run_pre`) ================
// BRIEF-P1 §2.6 stage API, operands from the P_GDN_L2 window (id 46, §2.4).
// THE "split" LEG IS ADDRESSING, NOT TRAFFIC. The eager arm this port replaces
//   is two launches -- `f_gdn_split_b` (main.rs:5880 `gdn_split_batch(conv,q,k,v)`)
//   then `f_l2norm2_b` (main.rs:6436) -- because the eager GDN step consumes
//   three separate banks. The fused step port does NOT: fused_st_gdn_step.rs:26-28
//   reads q/k/v as three SLICES OF ONE row (d_gdn_tmp 0..2048 / 2048..4096 /
//   4096..10240). So at w rows the split is the expression `row_base + q/k/v
//   sub-offset` and run_pre emits 0 split stores and 0 new device bytes. That
//   is the operand-table fact PF07/PF10 need: the prefill GDN chain stays on
//   ONE 10240-word row per token, exactly like m=1, and nobody needs b.qs/b.ks/
//   b.vs.
// WORK SHAPE: 32 head rows per token (16 q + 16 k) x PRE_W = 512 head rows,
//   each a contiguous 128-wide f32 row normalised in place. One virtual CTA per
//   head row, same 128-lane body as `run`, so THE REDUCTION NEVER CROSSES A
//   BLOCK: 512/376 means 136 CTAs replay a second row, i.e. width costs replayed
//   intra-CTA work, never a new grid interval.
// BARRIER LEDGER: 8 `sync_n(128)` per row (the strided pass-1 handoff + the
//   64..1 tree) plus ONE arena-reuse fence per replay iteration = 9, all on
//   (id 0, count 128) -- one (id, count) for the whole interval, contract-legal,
//   and id 2 (`stage_sync`'s rendezvous) is never taken. GRID BOUNDARIES ADDED:
//   0, at every width and every n. The fence is new and is NOT optional: nv =
//   512 > FUSED_CTAS = 376, so a CTA runs a second row body while a lagging lane
//   of the first row may still be reading ss[0] as its scale, and lane 0 of the
//   second row overwrites ss[0] in pass 1. `run` cannot hit this (nv = 32 < 376,
//   which is why its header says "no trailing barrier is needed").
// MASKING: rows n..PRE_W run the SAME instruction stream -- loads, the tree,
//   all 9 barriers -- and only the two write-backs are predicated off. Skipping
//   them would vary the barrier count with the chunk length (the §2.3 hang);
//   storing into them would leak a masked row's garbage scale into the tile.
// PARITY (BRIEF §2.7): this leg keeps the m=1 tree VERBATIM, so it is
//   bit-identical to `run` per row, and deliberately NOT to the eager
//   `l2norm2_batch` (main.rs:6436), which reduces a q-row and a k-row in two
//   shared arrays inside ONE CTA and pairs them at 128 lanes x 1 row each --
//   same tree shape, different launch, so it is a parity oracle for the eager
//   ladder only. The pin that owns this pair's bits stays
//   `gdn_step_batch_tiled_parity_all_widths`-adjacent V4/V7 hash of the m=1
//   port; run_pre adds no reassociation, so no hash moves.
// ---- P_GDN_L2 (window 46) word claims; PF07 owns the fill ------------------


/// H3 refuse region, anchored at `PART_VISIT_WORDS = 1056` so
/// `PART_OFF_REFUSE == 1184` stays pinned across Phase 3 (`n_bound_composed = 872`).
const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;
const _: () = assert!(
    PART_OFF_REFUSE == 1184
        && PART_PORT_SLOTS == 96
        && PART_VISIT_WORDS
            >= (super::fused::n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) as usize
                + 15)
                / 16
                * 16,
    "H3 moved the refuse region out from under the ports that stamp it"
);
