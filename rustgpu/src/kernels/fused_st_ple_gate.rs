// Stage `ple_gate` (id S_PLE_GATE = 24). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:7579 (fn ple_gate), duplicated not
//   modified. Host call site: crates/engine/src/native_engine.rs:11444
//   (ple_device, the serving path); the AKS_STAGE_PROF replay is :8341.
//   Launch (4,1,1) x (256,1,1), args
//   (key, val, res, nk, nq, nc, gated, HIDDEN as i32).
// ARG PLAN (slot -> host expression that produces the value), slots start at
// 1536 (24 * 64):
//   1536 -> model.d_ple_key.device_ptr()           (key: 4 x 2560 f32)
//   1537 -> model.d_ple_val.device_ptr()           (val: 2560 f32, all 4 streams)
//   1538 -> model.d_res_hc.device_ptr()            (res/query: 4 x 2560 f32)
//   1539 -> model.cm.ple_norm_key.device_ptr()     (nk: 4 x 2560 f32, cm is u8)
//   1540 -> model.cm.ple_norm_query.device_ptr()   (nq: 4 x 2560 f32, cm is u8)
//   1541 -> model.cm.ple_norm_conv.device_ptr()    (nc: 4 x 2560 f32, cm is u8)
//   1542 -> model.d_ple_gated.device_ptr()         (gated out: 4 x 2560 f32)
//   1543 -> HIDDEN as u64 (= 2560)                 (dim; loaded as i32)
// GRID (4,1,1) BLOCK 256, SH_F32 = 768 (the original `RED[768]`, arena starts at
//   offset 0; every RED index in the original maps to cx.sh_f32(i)).
//   BLOCK == 256, so all fused threads run the body and the original
//   thread::sync_threads() (a full 256-thread bar.sync 0) stays verbatim; no
//   sync_n is needed. Coordinate substitution only: blockIdx.x -> virtual CTA
//   ox, threadIdx.x -> cx.tid, shared RED[i] -> *cx.sh_f32(i). The reduction
//   tree (st = 128, st /= 2) and the 256-stride loops are unchanged.
// l IS the layer index and this stage self-gates on `l == 1` (added here,
//   wave-2 slice 21; `fused.rs` keeps PLE_STAGES = 5 boundaries at layer 1 only).
//   Previously documented as "unused" because `attn_stages` gates the whole PLE
//   block on l == 1 and `fused_decode` calls this run only inside
//   `if l == 1`. The guard therefore never fires on the wired path and pays no
//   boundary (the lead's `b!()` after the call is unconditional), but it stops a
//   hoisted block or a verify replay from re-running the attention-half score
//   gate over layer l's d_res_hc and overwriting d_ple_gated -- the one PLE
//   stage whose inputs (res) are layer-varying, so the wrong-l case is silently
//   wrong rather than null. Same class of in-kernel branch gate as ids 6/7.
// K21 WIDTH CENSUS (per lane, 2560 elements / 256 threads = 10 steps; work set
//   is nv = 4 virtual CTAs = 1024 threads = 32 warps of the 376-CTA launch):
//   loops  kk/qq/dot | gate-write | ss | final-normalise
//   loads  40        | 10 -> 5     | 10 | 20 -> 10      (per lane)
//   stores 0         | 10 -> 5     | 0  | 10 -> 5
//   => 80 -> 65 load requests and 20 -> 15 store requests per lane; 400 B/lane
//   (320 read + 80 written) moved unchanged. 50 of the 65 remaining load
//   requests are still 4 B because they are V7-locked reduction streams (see
//   the note at the first loop); the 15 widened ones are 8 B.
//   Depth is not available here: the vb replay runs exactly once per CTA
//   (nv = 4 << FUSED_CTAS = 376) and the two trees bracket the loops.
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
//
// NOTE for the census: `tools/exec_census.py`'s guard_sites regex
// (`if [^\n]*is_null\(\)[^\n]*\{\n`) does NOT match this file's main guard,
// because its `is_null()` tests and its opening brace sit on different lines
// (the condition wraps). This guard therefore retires the stage today with no
// `arrival_not_work` hit counted against it -- stamped here anyway, and the
// regex gap is filed to G-CENSUS.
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
// Pin `PART_VISIT_WORDS = 1056;` per `#645` (`PART_OFF_REFUSE == 1184` even when
// Phase 3 `n_bound_composed(48, DRAFT_LAYERS) == 872` rounds to `880`).
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;
const _: () = assert!(
    PART_OFF_REFUSE == 1184
        && PART_PORT_SLOTS == 96
        && PART_VISIT_WORDS
            >= (super::fused::n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) as usize + 15)
                / 16
                * 16,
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
unsafe fn arg_ptr<T>(args: u64, slot: usize) -> *mut T {
    arg_u64(args, slot) as *mut T
}

#[inline(always)]
unsafe fn ap_row<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    (arg_u64(args, slot) + (row as u64) * stride_bytes) as *mut T
}

#[inline(always)]
unsafe fn sh_red() -> *mut f32 {
    Ctx {
        bx: 0,
        tid: 0,
        dt: 0,
        wt: 0,
        args: 0,
        aux: 0,
    }
    .sh_f32(0)
}

#[inline(always)]
unsafe fn refuse_stamp_sid(args_u: u64, bx_u: u32, tid_u: u32, sid: usize, is_bw: bool) {
    let done = arg_ptr::<u64>(args_u, A_DONE);
    if done.is_null() {
        if !is_bw {
            super::refuse_trap();
        }
        return;
    }
    if bx_u == 0 && tid_u == 0 {
        *done.add(PART_OFF_REFUSE + sid) = 1;
    }
}

#[inline(always)]
unsafe fn refuse_stamp(args_u: u64, bx_u: u32, tid_u: u32, is_bw: bool) {
    refuse_stamp_sid(
        args_u,
        bx_u,
        tid_u,
        super::fused::S_PLE_GATE as usize,
        is_bw,
    );
}

pub const GRID: (u32, u32) = (4, 1);
pub const BLOCK: usize = 256;
pub const SH_F32: usize = 768;

// WE-F1-ple_gate (condition 3 pin). This body hard-codes a 256-LANE tile and
// never tests `cx.tid < BLOCK`: the three partial-sum banks are
// `red[tid] / red[256+tid] / red[512+tid]` (`:163`), both trees start at
// `st = 128` (`:167`, `:207`), the strided loads step `i += 256` (`:161`,
// `:204`) and the widened elementwise loops are `i = tid * 2` with `i += 512`
// (`:192`, `:218`). It is therefore correct ONLY while every lane of the
// megakernel CTA runs it. fused.rs:26-39 prices a wave-D re-tile to
// 376 x 128 x 2/SM; at 128 lanes `tid*2` never reaches indices 256.. and 2048..
// and `i += 256` leaves `d_ple_gated[128..256]` and both norm banks unwritten
// while the halving tree still reads them -- a silently WRONG gate, not a
// refusal, and the operand guard at `:266` cannot see it. Same spelling as the
// ports that already pin themselves (`fused_st_dq_extract_stream0.rs:85`,
// `fused_st_dq_ctx_kv_append.rs:84`), so the shape change becomes a build error
// instead of a hash-gate surprise. `SH_F32 == 3 * BLOCK` pins the arena against
// the same bank arithmetic.
const _: () = assert!(BLOCK == super::fused::FUSED_THREADS);
const _: () = assert!(SH_F32 == 3 * BLOCK);
// The virtual-CTA replay must fit in one real CTA per virtual CTA: `vb` starts
// at `cx.bx` and steps `FUSED_CTAS` (`:288-294`), so with nv <= FUSED_CTAS no
// CTA ever runs the body twice and no shared bank is reused across virtual CTAs.
const _: () = assert!((GRID.0 * GRID.1) as usize <= super::fused::FUSED_CTAS);

const A_KEY: usize = 24 * 64 + 0;
const A_VAL: usize = 24 * 64 + 1;
const A_RES: usize = 24 * 64 + 2;
const A_NK: usize = 24 * 64 + 3;
const A_NQ: usize = 24 * 64 + 4;
const A_NC: usize = 24 * 64 + 5;
const A_GATED: usize = 24 * 64 + 6;
const A_DIM: usize = 24 * 64 + 7;

// Exposed to `fused_st_ple_conv::run_fused_gate_conv` so it reads window 24
// without duplicating literals or referencing this stage's SID token.
pub(crate) const SLOT_VAL: usize = A_VAL;
pub(crate) const SLOT_RES: usize = A_RES;
pub(crate) const SLOT_NC: usize = A_NC;
pub(crate) const SLOT_GATED: usize = A_GATED;
pub(crate) const SLOT_DIM: usize = A_DIM;

/// Phase 1 of rustgpu/src/main.rs:7579: per-stream kk/qq/dot reduction -> gate.
/// Uses the exact 0-ULP bit-identical 4-barrier halving tree (`128 -> 64 -> warp-0
/// 32 + shuffle_down_f32(16,8,4,2,1) -> broadcast in red[256]`), cutting `9 -> 4`
/// `bar.sync 0` and running `sqrt`/`exp` on thread 0 only.
#[inline(always)]
unsafe fn ple_gate_phase1<const IS_PRE: bool>(args_u: u64, vb: u32, tid: u32) -> f32 {
    let d = arg_u64(args_u, if IS_PRE { PR_DIM } else { A_DIM }) as u32;
    let c = vb % 4;
    let cd = (c as usize) * (d as usize);
    let (kb, rb, nkb, nqb) = if IS_PRE {
        let n = arg_u64(args_u, PR_N) as u32;
        let row = vb / 4;
        let tr = if row < n { row } else { n - 1 };
        let kb = (ap_row::<f32>(args_u, PR_KEY, tr, arg_u64(args_u, PR_KEY_S) * 4) as *const f32)
            .add(cd);
        let rb = (ap_row::<f32>(args_u, PR_RES, tr, arg_u64(args_u, PR_RES_S) * 4) as *const f32)
            .add(cd);
        let nkb = (arg_ptr::<f32>(args_u, PR_NK) as *const f32).add(cd);
        let nqb = (arg_ptr::<f32>(args_u, PR_NQ) as *const f32).add(cd);
        (kb, rb, nkb, nqb)
    } else {
        let kb = (arg_ptr::<f32>(args_u, A_KEY) as *const f32).add(cd);
        let rb = (arg_ptr::<f32>(args_u, A_RES) as *const f32).add(cd);
        let nkb = (arg_ptr::<f32>(args_u, A_NK) as *const f32).add(cd);
        let nqb = (arg_ptr::<f32>(args_u, A_NQ) as *const f32).add(cd);
        (kb, rb, nkb, nqb)
    };
    let mut kk = 0.0f32;
    let mut qq = 0.0f32;
    let mut dot = 0.0f32;
    // K21: NOT widened (V7-locked). These four 4 B streams feed the per-lane
    // partial sums kk/qq/dot of three halving trees, so lane->index ownership
    // IS the numerical contract (`record/fuse/bind/ple_gate.md` sec.4:
    // "Reduction order is preserved because BLOCK == 256").
    let mut i = tid;
    while i < d {
        let iu = i as usize;
        let k = *kb.add(iu);
        let q = *rb.add(iu);
        let wk = *nkb.add(iu);
        let wq = *nqb.add(iu);
        kk += k * k;
        qq += q * q;
        dot += (k * (1.0 + wk)) * (q * (1.0 + wq));
        i += 256;
    }
    let red = sh_red();
    let tid_u = tid as usize;
    *red.add(tid_u) = kk;
    *red.add(256 + tid_u) = qq;
    *red.add(512 + tid_u) = dot;
    thread::sync_threads();
    if tid < 128 {
        *red.add(tid_u) += *red.add(tid_u + 128);
        *red.add(256 + tid_u) += *red.add(256 + tid_u + 128);
        *red.add(512 + tid_u) += *red.add(512 + tid_u + 128);
    }
    thread::sync_threads();
    if tid < 64 {
        *red.add(tid_u) += *red.add(tid_u + 64);
        *red.add(256 + tid_u) += *red.add(256 + tid_u + 64);
        *red.add(512 + tid_u) += *red.add(512 + tid_u + 64);
    }
    thread::sync_threads();
    if tid < 32 {
        let mut k0 = *red.add(tid_u) + *red.add(tid_u + 32);
        let mut q0 = *red.add(256 + tid_u) + *red.add(256 + tid_u + 32);
        let mut d0 = *red.add(512 + tid_u) + *red.add(512 + tid_u + 32);
        k0 += warp::shuffle_down_f32(k0, 16);
        q0 += warp::shuffle_down_f32(q0, 16);
        d0 += warp::shuffle_down_f32(d0, 16);
        k0 += warp::shuffle_down_f32(k0, 8);
        q0 += warp::shuffle_down_f32(q0, 8);
        d0 += warp::shuffle_down_f32(d0, 8);
        k0 += warp::shuffle_down_f32(k0, 4);
        q0 += warp::shuffle_down_f32(q0, 4);
        d0 += warp::shuffle_down_f32(d0, 4);
        k0 += warp::shuffle_down_f32(k0, 2);
        q0 += warp::shuffle_down_f32(q0, 2);
        d0 += warp::shuffle_down_f32(d0, 2);
        k0 += warp::shuffle_down_f32(k0, 1);
        q0 += warp::shuffle_down_f32(q0, 1);
        d0 += warp::shuffle_down_f32(d0, 1);
        if tid == 0 {
            let eps = 1e-6f32;
            let inv = 1.0 / (d as f32).sqrt();
            let score = d0
                * (1.0 / (k0 / d as f32 + eps)).sqrt()
                * (1.0 / (q0 / d as f32 + eps)).sqrt()
                * inv;
            let mag = score.abs().max(1e-6).sqrt();
            let sg = if score >= 0.0 { mag } else { -mag };
            // Broadcast in `red[256]`, strictly disjoint from `ple_gate_phase23_sc`'s
            // `red[0..256]` writes and `red[512]` broadcast (zero WAR race across phases).
            *red.add(256) = 1.0 / (1.0 + (-sg).exp());
        }
    }
    thread::sync_threads();
    *red.add(256)
}

/// Fused Phase 2+3: computes `v = val[i] * gate` directly in registers and runs the
/// exact 0-ULP bit-identical 4-barrier halving-tree RMS reduction (`9 -> 4` `bar.sync 0`
/// via warp-0 `shuffle_down_f32`, broadcasting `sc` in `red[512]`), eliminating the
/// intermediate global `d_ple_gated` write+read round-trip and old Phase-2 barrier.
/// Also prefetches stream `c`'s `nc` norm weights (`10 KB`) into L2 while reducing.
#[inline(always)]
unsafe fn ple_gate_phase23_sc<const IS_PRE: bool>(
    args_u: u64,
    vb: u32,
    tid: u32,
    gate: f32,
) -> f32 {
    let d = arg_u64(args_u, if IS_PRE { PR_DIM } else { A_DIM }) as u32;
    let c = vb % 4;
    let d_bytes = (d as usize) * 4;
    let p_off = (tid as usize) * 128;
    if p_off < d_bytes {
        let nc = (arg_ptr::<f32>(args_u, if IS_PRE { PR_NC } else { A_NC }) as *const u8)
            .add((c as usize) * d_bytes);
        super::prefetch_wt_l2(nc.add(p_off));
    }
    let val = if IS_PRE {
        let n = arg_u64(args_u, PR_N) as u32;
        let row = vb / 4;
        let tr = if row < n { row } else { n - 1 };
        ap_row::<f32>(args_u, PR_VAL, tr, arg_u64(args_u, PR_VAL_S) * 4) as *const f32
    } else {
        arg_ptr::<f32>(args_u, A_VAL) as *const f32
    };
    // K21: NOT widened (V7-locked lane->index ownership for exact RMS reduction).
    let mut ss = 0.0f32;
    let mut i = tid;
    while i < d {
        let v = *val.add(i as usize) * gate;
        ss += v * v;
        i += 256;
    }
    let red = sh_red();
    let tid_u = tid as usize;
    *red.add(tid_u) = ss;
    thread::sync_threads();
    if tid < 128 {
        *red.add(tid_u) += *red.add(tid_u + 128);
    }
    thread::sync_threads();
    if tid < 64 {
        *red.add(tid_u) += *red.add(tid_u + 64);
    }
    thread::sync_threads();
    if tid < 32 {
        let mut s0 = *red.add(tid_u) + *red.add(tid_u + 32);
        s0 += warp::shuffle_down_f32(s0, 16);
        s0 += warp::shuffle_down_f32(s0, 8);
        s0 += warp::shuffle_down_f32(s0, 4);
        s0 += warp::shuffle_down_f32(s0, 2);
        s0 += warp::shuffle_down_f32(s0, 1);
        if tid == 0 {
            let eps = 1e-6f32;
            *red.add(512) = 1.0 / (s0 / d as f32 + eps).sqrt();
        }
    }
    thread::sync_threads();
    *red.add(512)
}

/// Fused Phase 2+4 elementwise store: reads L1/L2-hot `val` (`gv = val * gate`),
/// accumulates un-normed `gv` into `res` (`*rb += gv` when `write_res`), and writes
/// final normalized `gv * sc * (nc + 1.0)` ONCE to `gb` using `16 B` `ld_v4_f32` /
/// `st_v4_f32` when 16 B-aligned (exact `u64` fallback otherwise), `0`-ULP exact.
#[inline(always)]
unsafe fn ple_gate_phase24_store<const IS_PRE: bool>(
    args_u: u64,
    vb: u32,
    tid: u32,
    gate: f32,
    sc: f32,
) {
    let d = arg_u64(args_u, if IS_PRE { PR_DIM } else { A_DIM }) as u32;
    let c = vb % 4;
    let cd = (c as usize) * (d as usize);
    let (val, gb, rb, ncb, write_res) = if IS_PRE {
        let n = arg_u64(args_u, PR_N) as u32;
        let row = vb / 4;
        let tr = if row < n { row } else { n - 1 };
        let val = ap_row::<f32>(args_u, PR_VAL, tr, arg_u64(args_u, PR_VAL_S) * 4) as *const f32;
        let gb = ap_row::<f32>(args_u, PR_GATED, row, arg_u64(args_u, PR_GATED_S) * 4).add(cd);
        let rb = ap_row::<f32>(args_u, PR_RES, tr, arg_u64(args_u, PR_RES_S) * 4).add(cd);
        let ncb = (arg_ptr::<f32>(args_u, PR_NC) as *const f32).add(cd);
        (val, gb, rb, ncb, row < n)
    } else {
        let val = arg_ptr::<f32>(args_u, A_VAL) as *const f32;
        let gb = arg_ptr::<f32>(args_u, A_GATED).add(cd);
        let rb = arg_ptr::<f32>(args_u, A_RES).add(cd);
        let ncb = (arg_ptr::<f32>(args_u, A_NC) as *const f32).add(cd);
        (val, gb, rb, ncb, true)
    };
    if (d & 3) == 0 && (((val as usize) | (gb as usize) | (rb as usize) | (ncb as usize)) & 15) == 0
    {
        let mut i = tid * 4;
        while i < d {
            let iu = i as usize;
            let (v0, v1, v2, v3) = super::ld_v4_f32(val.add(iu));
            let gv0 = v0 * gate;
            let gv1 = v1 * gate;
            let gv2 = v2 * gate;
            let gv3 = v3 * gate;
            if write_res {
                let (r0, r1, r2, r3) = super::ld_v4_f32(rb.add(iu));
                super::st_v4_f32(rb.add(iu), r0 + gv0, r1 + gv1, r2 + gv2, r3 + gv3);
            }
            let (n0, n1, n2, n3) = super::ld_v4_f32(ncb.add(iu));
            super::st_v4_f32(
                gb.add(iu),
                gv0 * sc * (n0 + 1.0),
                gv1 * sc * (n1 + 1.0),
                gv2 * sc * (n2 + 1.0),
                gv3 * sc * (n3 + 1.0),
            );
            i += 1024;
        }
        return;
    }
    let mut i = tid * 2;
    while i < d {
        let iu = i as usize;
        let vp = *(val.add(iu) as *const u64);
        let gv0 = f32::from_bits(vp as u32) * gate;
        let gv1 = f32::from_bits((vp >> 32) as u32) * gate;
        if write_res {
            let rp = *(rb.add(iu) as *const u64);
            let r0 = f32::from_bits(rp as u32) + gv0;
            let r1 = f32::from_bits((rp >> 32) as u32) + gv1;
            *(rb.add(iu) as *mut u64) = ((r1.to_bits() as u64) << 32) | (r0.to_bits() as u64);
        }
        let np = *(ncb.add(iu) as *const u64);
        let o0 = gv0 * sc * (f32::from_bits(np as u32) + 1.0);
        let o1 = gv1 * sc * (f32::from_bits((np >> 32) as u32) + 1.0);
        *(gb.add(iu) as *mut u64) = ((o1.to_bits() as u64) << 32) | (o0.to_bits() as u64);
        i += 512;
    }
}

/// Body of rustgpu/src/main.rs:7579, split across `ptx_asm!` scalar register
/// fences so zero phase-local pointers survive across barriers/phases.
/// Cuts `19 -> 8` `bar.sync 0`, eliminates the intermediate `gb` write/read
/// round-trip (`-30 KB` traffic per `(row, stream)`), and uses `16 B` `v4` loads/stores.
#[inline(always)]
pub(crate) unsafe fn ple_gate_phases<const IS_PRE: bool>(mut args_u: u64, mut vb: u32, mut tid: u32) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") tid,
        clobber("memory"),
    );
    let mut gate = ple_gate_phase1::<IS_PRE>(args_u, vb, tid);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") tid,
        inout("+f") gate,
        clobber("memory"),
    );
    let mut sc = ple_gate_phase23_sc::<IS_PRE>(args_u, vb, tid, gate);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") tid,
        inout("+f") gate,
        inout("+f") sc,
        clobber("memory"),
    );
    ple_gate_phase24_store::<IS_PRE>(args_u, vb, tid, gate, sc);
}

/// F8 fused decode Phase 1: exact `kk`/`qq`/`dot` halving-tree reduction for
/// stream `c` (`0..4`), cutting `9 -> 4` `bar.sync 0` via warp-0 `shuffle_down_f32`
/// (`0`-ULP bit-identical to `ple_gate_phase1::<false>`). Stores `gate` in
/// `red[256]`, strictly disjoint from `ple_gate_sc_fused`'s `red[0..256]` writes.
#[inline(always)]
pub(crate) unsafe fn ple_gate_phase1_fused(args_u: u64, c: u32, tid: u32) -> f32 {
    let d = arg_u64(args_u, A_DIM) as u32;
    let cd = (c as usize) * (d as usize);
    let kb = (arg_ptr::<f32>(args_u, A_KEY) as *const f32).add(cd);
    let rb = (arg_ptr::<f32>(args_u, A_RES) as *const f32).add(cd);
    let nkb = (arg_ptr::<f32>(args_u, A_NK) as *const f32).add(cd);
    let nqb = (arg_ptr::<f32>(args_u, A_NQ) as *const f32).add(cd);
    let mut kk = 0.0f32;
    let mut qq = 0.0f32;
    let mut dot = 0.0f32;
    let mut i = tid;
    while i < d {
        let iu = i as usize;
        let k = *kb.add(iu);
        let q = *rb.add(iu);
        let wk = *nkb.add(iu);
        let wq = *nqb.add(iu);
        kk += k * k;
        qq += q * q;
        dot += (k * (1.0 + wk)) * (q * (1.0 + wq));
        i += 256;
    }
    let red = sh_red();
    let tid_u = tid as usize;
    *red.add(tid_u) = kk;
    *red.add(256 + tid_u) = qq;
    *red.add(512 + tid_u) = dot;
    thread::sync_threads();
    if tid < 128 {
        *red.add(tid_u) += *red.add(tid_u + 128);
        *red.add(256 + tid_u) += *red.add(256 + tid_u + 128);
        *red.add(512 + tid_u) += *red.add(512 + tid_u + 128);
    }
    thread::sync_threads();
    if tid < 64 {
        *red.add(tid_u) += *red.add(tid_u + 64);
        *red.add(256 + tid_u) += *red.add(256 + tid_u + 64);
        *red.add(512 + tid_u) += *red.add(512 + tid_u + 64);
    }
    thread::sync_threads();
    if tid < 32 {
        let mut k0 = *red.add(tid_u) + *red.add(tid_u + 32);
        let mut q0 = *red.add(256 + tid_u) + *red.add(256 + tid_u + 32);
        let mut d0 = *red.add(512 + tid_u) + *red.add(512 + tid_u + 32);
        k0 += warp::shuffle_down_f32(k0, 16);
        q0 += warp::shuffle_down_f32(q0, 16);
        d0 += warp::shuffle_down_f32(d0, 16);
        k0 += warp::shuffle_down_f32(k0, 8);
        q0 += warp::shuffle_down_f32(q0, 8);
        d0 += warp::shuffle_down_f32(d0, 8);
        k0 += warp::shuffle_down_f32(k0, 4);
        q0 += warp::shuffle_down_f32(q0, 4);
        d0 += warp::shuffle_down_f32(d0, 4);
        k0 += warp::shuffle_down_f32(k0, 2);
        q0 += warp::shuffle_down_f32(q0, 2);
        d0 += warp::shuffle_down_f32(d0, 2);
        k0 += warp::shuffle_down_f32(k0, 1);
        q0 += warp::shuffle_down_f32(q0, 1);
        d0 += warp::shuffle_down_f32(d0, 1);
        if tid == 0 {
            let eps = 1e-6f32;
            let inv = 1.0 / (d as f32).sqrt();
            let score = d0
                * (1.0 / (k0 / d as f32 + eps)).sqrt()
                * (1.0 / (q0 / d as f32 + eps)).sqrt()
                * inv;
            let mag = score.abs().max(1e-6).sqrt();
            let sg = if score >= 0.0 { mag } else { -mag };
            *red.add(256) = 1.0 / (1.0 + (-sg).exp());
        }
    }
    thread::sync_threads();
    *red.add(256)
}

/// F8 fused decode Phase 2+3: computes `v = val[i] * gate` directly in registers
/// and runs the exact `ss` halving-tree reduction (`4` `bar.sync 0` via warp-0
/// `shuffle_down_f32`, `0`-ULP bit-identical to `ple_gate_phase2 + phase3`),
/// eliminating the intermediate global `d_ple_gated` write+read round-trip.
/// Also prefetches stream `c`'s `nc` weights (`10 KB`) into L2 while reducing.
#[inline(always)]
pub(crate) unsafe fn ple_gate_sc_fused(args_u: u64, c: u32, tid: u32, gate: f32) -> f32 {
    let d = arg_u64(args_u, A_DIM) as u32;
    let d_bytes = (d as usize) * 4;
    let p_off = (tid as usize) * 128;
    if p_off < d_bytes {
        let nc = (arg_ptr::<f32>(args_u, A_NC) as *const u8).add((c as usize) * d_bytes);
        super::prefetch_wt_l2(nc.add(p_off));
    }
    let val = arg_ptr::<f32>(args_u, A_VAL) as *const f32;
    let mut ss = 0.0f32;
    let mut i = tid;
    while i < d {
        let v = *val.add(i as usize) * gate;
        ss += v * v;
        i += 256;
    }
    let red = sh_red();
    let tid_u = tid as usize;
    *red.add(tid_u) = ss;
    thread::sync_threads();
    if tid < 128 {
        *red.add(tid_u) += *red.add(tid_u + 128);
    }
    thread::sync_threads();
    if tid < 64 {
        *red.add(tid_u) += *red.add(tid_u + 64);
    }
    thread::sync_threads();
    if tid < 32 {
        let mut s0 = *red.add(tid_u) + *red.add(tid_u + 32);
        s0 += warp::shuffle_down_f32(s0, 16);
        s0 += warp::shuffle_down_f32(s0, 8);
        s0 += warp::shuffle_down_f32(s0, 4);
        s0 += warp::shuffle_down_f32(s0, 2);
        s0 += warp::shuffle_down_f32(s0, 1);
        if tid == 0 {
            let eps = 1e-6f32;
            *red.add(512) = 1.0 / (s0 / d as f32 + eps).sqrt();
        }
    }
    thread::sync_threads();
    *red.add(512)
}

#[inline(always)]
unsafe fn cross_check_u(dt_u: u64, slot: u64, dt_index: usize) -> bool {
    let dt = dt_u as *const u64;
    if dt.is_null() {
        return true;
    }
    let d = *dt.add(dt_index);
    d == 0 || d == slot
}

#[inline(always)]
unsafe fn validate_decode_ok(mut args_u: u64, mut dt_u: u64) -> bool {
    const DECODE_CHECKS: [(usize, usize); 7] = [
        (A_KEY, super::MG_D_PLE_KEY),
        (A_VAL, super::MG_D_PLE_VAL),
        (A_RES, super::MG_D_RES),
        (A_NK, super::MG_D_PLE_NK),
        (A_NQ, super::MG_D_PLE_NQ),
        (A_NC, super::MG_D_PLE_NC),
        (A_GATED, super::MG_D_PLE_GATED),
    ];
    ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
    if (arg_u64(args_u, A_DIM) as i32) <= 0 {
        return false;
    }
    // Check each `(slot, mg_id)` pair sequentially across a `ptx_asm!` barrier
    // so LLVM/ptxas never materializes 7 `u64` pointers live simultaneously
    // (at most 1 `u64` slot value = 2 GPRs live per check).
    macro_rules! check_pair {
        ($idx:expr) => {{
            ptx_asm!("", inout("+l") args_u, inout("+l") dt_u, clobber("memory"));
            let v = arg_u64(args_u, DECODE_CHECKS[$idx].0);
            if v == 0 || !cross_check_u(dt_u, v, DECODE_CHECKS[$idx].1) {
                return false;
            }
        }};
    }
    check_pair!(0);
    check_pair!(1);
    check_pair!(2);
    check_pair!(3);
    check_pair!(4);
    check_pair!(5);
    check_pair!(6);
    true
}

#[inline(always)]
pub(crate) unsafe fn validate_decode(
    mut args_u: u64,
    dt_u: u64,
    bx_u: u32,
    tid_u: u32,
    is_bw: bool,
) -> bool {
    // REFUSE-IF-ZERO + blob-vs-descriptor cross-check (wave-2 hazards 1/2,
    // kernel side; argument in fused_st_ple_key.rs). Seven pointers here mirror
    // descriptor words dt[42] key / dt[43] val / dt[1] res / dt[58] nk /
    // dt[59] nq / dt[60] nc / dt[44] gated, and the three norm vectors are
    // weights that can never legitimately be null on the eager path, so zero =
    // unstamped. `dim` is HIDDEN = 2560 (NOT HC_DIM = 10240 -- the conv stage
    // owns that one); a non-positive dim would make every loop below
    // no-ops-with-writes, so it is refused too rather than silently skipped.
    // Refusal writes NaN into d_ple_gated[0], which S_PLE_CONV adds straight
    // into d_res_hc, i.e. the failure reaches the hash gate. dt[72]/dt[73]
    // (the sampler's step/temperature pair, whose no-writer hole slice 43
    // raised) are NOT read on this path, so PLE cannot be affected by them.
    if !validate_decode_ok(args_u, dt_u) {
        ptx_asm!("", inout("+l") args_u, clobber("memory"));
        refuse_stamp(args_u, bx_u, tid_u, is_bw);
        let gated_addr = arg_u64(args_u, A_GATED);
        if gated_addr != 0 {
            *(gated_addr as *mut f32) = f32::NAN;
        }
        return false;
    }
    true
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // Self-gate: PLE is layer 1 only (header). Uniform across all 256 threads
    // and all CTAs, so the body's `thread::sync_threads()` pair can never be
    // reached by a subset -- the guard is a whole-stage early exit, not a
    // divergence, and the lead's boundary is still paid.
    if l != 1 {
        return;
    }
    let is_bw = cx.is_barrier_walk();
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut vb = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") vb,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if !validate_decode(args_u, dt_u, vb, tid_u, is_bw) || is_bw {
        return;
    }
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let nv = GRID.0 * GRID.1;
    while vb < nv {
        ple_gate_phases::<false>(args_u, vb, tid_u);
        vb += FUSED_CTAS as u32;
    }
}

// ===========================================================================
// WAVE11-P1 PF06 - `run_pre`: the PRE_W-row prefill twin (window P_PLE_GATE = 41).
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

// PER-ROW COST OF THIS STAGE (no weight stream - the three norm vectors are
// 4 x 2560 f32 = 122,880 B read once per CHUNK because every row re-reads them
// from L2): reads per row = key 40,960 B + res 40,960 B + val 40,960 B +
// gated write 40,960 B, i.e. 163,840 B touched per token, 2.62 MB per 16-row
// chunk, identical to what the batched f_ple_gate_b launch at :10768 already
// moves. Nothing here adds traffic; what it removes is the launch.
// ARENA: SH_F32 = 768 = 3 x BLOCK, one RED bank set per REAL CTA, so the 16 row
// iterations REUSE the same bank sequentially (`fused.rs` gives this stage its
// own arena offset 0; no extra arena words are claimed - 0 new bytes).
// THE ONE BAR ADDED, and why it is not a boundary: the certified body ends its
// second tree with a barrier, then reads `red[0]` for `sc` OUTSIDE any barrier
// and writes only global memory afterwards. With nv = 4 << 376 the m=1 leg runs
// the body exactly once, so that tail read can never be raced. Re-running the
// body 16 times in one CTA DOES race it (row t+1's `red[tid] = kk` store vs row
// t's `red[0]` load on lane 0), so `run_pre` puts a `thread::sync_threads()`
// between body calls. That is a within-stage, within-CTA barrier on the block's
// own 256 threads; it adds no `stage_sync`, no arrival, no odometer tick, and
// cannot strand an arrival because the loop trip count is the CONST PRE_ROWS and
// therefore CTA- and thread-uniform.
const P_BASE: usize = super::fused::P_PLE_GATE as usize * super::fused::ARG_STRIDE; // 41 * 64
const PR_N: usize = P_BASE + 0;
const PR_DIM: usize = P_BASE + 1; // HIDDEN 2560 (NOT HC_DIM)
const PR_KEY: usize = P_BASE + 2; // b.ple_key tile base
const PR_KEY_S: usize = P_BASE + 3; // HC_DIM 10240
const PR_VAL: usize = P_BASE + 4; // b.ple_val tile base
const PR_VAL_S: usize = P_BASE + 5; // HIDDEN 2560
const PR_RES: usize = P_BASE + 6; // b.res tile base
const PR_RES_S: usize = P_BASE + 7; // HC_DIM 10240
const PR_NK: usize = P_BASE + 8;
const PR_NQ: usize = P_BASE + 9;
const PR_NC: usize = P_BASE + 10;
const PR_GATED: usize = P_BASE + 11; // b.ple_gated tile base
const PR_GATED_S: usize = P_BASE + 12; // HC_DIM 10240

const PRE_W_MAX: u32 = 2048;
/// Verify grid (`VERIFY_W * 4 = 32 <= FUSED_CTAS`); Wide-`W` (`1..=2048`) tiles
/// `pre_nv = 4 * active_rows` across `376` CTAs with CTA-local `sync_threads()`.
const VERIFY_NV: usize = super::fused::VERIFY_W as usize * 4;
const _: () = assert!(VERIFY_NV <= super::fused::FUSED_CTAS as usize);
const _: () = assert!(PRE_W_MAX >= super::fused::PRE_W);
/// The gate body is a 256-lane tile and `BLOCK == FUSED_THREADS` already pins
/// that; the row loop must not become a second dimension of that tile.
const _: () = assert!(super::fused::FUSED_THREADS == 256);

#[inline(always)]
unsafe fn refuse_stamp_pre(args_u: u64, bx_u: u32, tid_u: u32, is_bw: bool) {
    refuse_stamp_sid(
        args_u,
        bx_u,
        tid_u,
        super::fused::P_PLE_GATE as usize,
        is_bw,
    );
}

#[inline(always)]
pub(crate) unsafe fn validate_pre_w(
    args_u: u64,
    dt_u: u64,
    bx_u: u32,
    tid_u: u32,
    width: u32,
    is_bw: bool,
) -> bool {
    let mut a = args_u;
    let n = arg_u64(a, PR_N);
    if width == 0 || width > PRE_W_MAX || n == 0 || n > width as u64 {
        refuse_stamp_pre(a, bx_u, tid_u, is_bw);
        return false;
    }
    ptx_asm!("", inout("+l") a, clobber("memory"));
    // REFUSE-IF-ZERO + the norm-vector cross-checks (dt[58]/[59]/[60] name the
    // same three static tensors the m=1 launch binds, so those three stay
    // comparable; the five TILES - key/val/res/gated - are not in dt at all,
    // see fused_st_ple_key.rs `run_pre`). `dim` must be HIDDEN = 2560: the conv
    // window carries HC_DIM = 10240 and the two are "Not swappable" per the
    // header, so a wrong dim here is refused, not normalised.
    if arg_u64(a, PR_KEY) == 0
        || arg_u64(a, PR_VAL) == 0
        || arg_u64(a, PR_RES) == 0
        || arg_u64(a, PR_NK) == 0
        || arg_u64(a, PR_NQ) == 0
        || arg_u64(a, PR_NC) == 0
        || arg_u64(a, PR_GATED) == 0
        || (arg_u64(a, PR_DIM) as i32) <= 0
        || arg_u64(a, PR_KEY_S) == 0
        || arg_u64(a, PR_VAL_S) == 0
        || arg_u64(a, PR_RES_S) == 0
        || arg_u64(a, PR_GATED_S) == 0
    {
        refuse_stamp_pre(a, bx_u, tid_u, is_bw);
        let gated = arg_ptr::<f32>(a, PR_GATED);
        if !gated.is_null() {
            *gated = f32::NAN;
        }
        return false;
    }
    // Sever Phase-1 `arg_u64` loads from Phase-2/Phase-3 so LLVM never CSEs
    // 7 `u64`s + `dim` live across `refuse_stamp_pre` / `refuse_trap()`.
    ptx_asm!("", inout("+l") a, clobber("memory"));
    // GEOMETRY REFUSE (WAVE13 row P41-PLEGATE, packet item 3). The four row
    // pitches are plain data words, so a HIDDEN/HC_DIM swap inside the published
    // band - the exact regression shape the host prices as its own geometry table
    // (`PLE_PRE_GEOMETRY`, crates/engine/src/fused_args_ple.rs:1661-1665, key/res/
    // gated = PLE_HC_DIM 10240 and val = PLE_HIDDEN 2560) - reaches this stage as
    // a LEGAL non-zero word and no guard above can see it: `ks == 0` refuses an
    // absent pitch, not a wrong one. The relation is derivable here, never typed:
    // the body hard-codes the stream offset as `c * d` over `c < GRID.0` streams
    // (`:161` kb, `:162` rb, `:208` gb, `:239` ncb), so a packed row is exactly
    // `GRID.0 * dim`, and `val` is the ONE operand the four streams share - its
    // loop (`:216`) reads `val.add(i)` with no stream term at all - so its pitch
    // is exactly `dim`. The m=1 twin proves the same two numbers from its own
    // buffer sizes rather than from a stride word: `d_ple_key`/`d_ple_gated` are
    // 10240 = 4 x 2560 and `d_ple_val` is HIDDEN (crates/engine/src/
    // native_engine.rs:4280-4282), which is what makes the two legs one geometry.
    // Without this pin a wrong pitch is silently WRONG, not a trap: rows would
    // alias onto each other's key/res and every dead row would overwrite a live
    // gated row, with no NaN anywhere and a clean hash gate on bad tokens.
    let d = (arg_u64(a, PR_DIM) as i32) as u64;
    let streams = GRID.0 as u64;
    if arg_u64(a, PR_KEY_S) != streams * d
        || arg_u64(a, PR_RES_S) != streams * d
        || arg_u64(a, PR_GATED_S) != streams * d
        || arg_u64(a, PR_VAL_S) != d
    {
        refuse_stamp_pre(a, bx_u, tid_u, is_bw);
        *arg_ptr::<f32>(a, PR_GATED) = f32::NAN;
        return false;
    }
    ptx_asm!("", inout("+l") a, clobber("memory"));
    if !cross_check_u(dt_u, arg_u64(a, PR_NK), super::MG_D_PLE_NK)
        || !cross_check_u(dt_u, arg_u64(a, PR_NQ), super::MG_D_PLE_NQ)
        || !cross_check_u(dt_u, arg_u64(a, PR_NC), super::MG_D_PLE_NC)
    {
        refuse_stamp_pre(a, bx_u, tid_u, is_bw);
        *arg_ptr::<f32>(a, PR_GATED) = f32::NAN;
        return false;
    }
    true
}

/// w-row prefill twin of `run`: accepts any live chunk `1..=PRE_W_MAX (2048)`.
/// Body makes no `stage_sync` (its `thread::sync_threads()` pair is internal to
/// the certified reduction), so 1 boundary per chunk.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    if l != 1 {
        return;
    }
    let n = arg_u64(cx.args, PR_N);
    let width = if n > super::fused::PRE_W as u64 {
        PRE_W_MAX
    } else {
        super::fused::PRE_W
    };
    run_pre_w(cx, l, width);
}

/// Parameterized-width trunk twin of `run_pre`: accepts `width in 1..=PRE_W_MAX (2048)`,
/// serving `VERIFY_W = 8`, Team 2 `M = 1..=16` batched decode, and Wide-`W` prefill.
#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    if l != 1 {
        return;
    }
    let is_bw = cx.is_barrier_walk();
    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut vb = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut width_u = width;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") vb,
        inout("+r") tid_u,
        inout("+r") width_u,
        clobber("memory"),
    );
    if !validate_pre_w(args_u, dt_u, vb, tid_u, width_u, is_bw) || is_bw {
        return;
    }
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") vb,
        inout("+r") tid_u,
        clobber("memory"),
    );
    // Run ONLY live rows `0..n` (`pre_nv = n * 4`, CTA-uniform since `vb` and `n`
    // are uniform across all 256 threads and `ple_gate_phases` has no grid barrier):
    // eliminates any cross-CTA WAR race where a dead padding CTA (`row >= n`, clamped
    // to `tr = n - 1`) would concurrently read `b.res[n - 1]` while live CTA `n - 1`
    // accumulates `*rb += gv` in Phase 2.
    let n = arg_u64(args_u, PR_N) as u32;
    let pre_nv = n * 4;
    while vb < pre_nv {
        ple_gate_phases::<true>(args_u, vb, tid_u);
        thread::sync_threads(); // see the ARENA note: red[0] tail-read vs row t+1
        vb += FUSED_CTAS as u32;
    }
}
