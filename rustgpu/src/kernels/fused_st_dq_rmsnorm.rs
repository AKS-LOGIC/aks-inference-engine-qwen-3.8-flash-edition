// Stage `dq_rmsnorm` (id 67 = D_BASE(64) + 3, SLOT WINDOW [67*64, 68*64) =
// [4288, 4352), i.e. slots 4288..4351). Contract: ../fused.rs + record/fuse/
// CONTRACT.md (D_BASE = 64, one 64-slot block per stage id, blob 96*64 = 6144).
//
// Original kernel: rustgpu/src/kernels/dflash2.rs:327-339
//   (`#[kernel] #[launch_bounds(256,2)] pub unsafe fn dflash2_rmsnorm(x, w, out,
//   n_tokens, dim, eps)`), whose entire body is the device helper
//   `device_rmsnorm` at rustgpu/src/kernels/dflash2.rs:262-323. The helper body
//   is DUPLICATED here, never modified: only coordinates, the shared-array
//   naming, and the argument plumbing are substituted (AGENT-BRIEF rule 3/4).
//   The original entry stays in dflash2.rs and keeps its own launch path and
//   its CPU oracle (`cpu_rms_norm`, dflash2.rs:3943) working untouched.
//
// Host call sites (the WIRED draft round, both inside `launch_dflash2_draft_body`,
//   crates/engine/src/dflash2_forward.rs:2402; `k.rmsnorm` is a REQUIRED kernel,
//   loaded at :1099 / field :1063):
//     :2474-2484  input_layernorm
//                 .arg(&bufs.d_residual).arg(lw.input_layernorm)
//                 .arg(&mut bufs.d_h_norm).arg(&b_i).arg(&h_i).arg(&eps)
//                 .launch(launch_cfg((b,1,1),(256,1,1)))
//     :2713-2723  post_attention_layernorm — identical argument list with
//                 .arg(lw.post_attention_layernorm), same grid/block
//   with `b = bufs.draft_block` (:2410; reassigned per round as
//   `block.clamp(2, cfg.block_size)` at :3051 and :3100, `cfg.block_size`
//   validated in 2..=16 at :204, DFLASH2_DEFAULT_BLOCK_SIZE = 8 at :73),
//   `b_i = b as i32` (:2415), `h_i = bufs.config.hidden_size` =
//   DFLASH2_HIDDEN_SIZE = 2560 (:2412, :2416), `eps = bufs.config.rms_norm_eps`
//   (:2413; DFLASH2_RMS_NORM_EPS = 1e-6 is only the Rust default and the value
//   may be re-read from the model JSON, :201). So the round executes this body
//   TWICE per drafter layer, i.e. 2 * DFLASH2_NUM_LAYERS = 10 times per round.
//   The graph-capture description of the same two nodes is
//   dflash2_forward.rs:584-595 (norm0) and :701-712 (norm1); the pure plan
//   mirror is :398-403 (`stage: 0`) and :440-445 (`stage: 1`), and the plan's
//   `stage` field is exactly the band column this port selects (see `l`).
//
// GRID (b,1,1)  BLOCK 256  SH_F32 32:
//   * virtual-CTA replay (AGENT-BRIEF mechanics): nv = b, `vb` starts at
//     `cx.bx` and steps `FUSED_CTAS` = 376; the original extent is
//     gx = b, gy = gz = 1, so vb % GRID.0 == vb for every vb < nv and the
//     virtual id IS the original `blockIdx_x` (the token row). b <= 16 < 376, so
//     each fused CTA runs at most one virtual CTA and CTAs b..375 do no work —
//     the loop is still written in the general replay form so a wider block
//     size (or a batched-token draft) needs no edit.
//   * BLOCK == 256 == FUSED_THREADS, so EVERY thread runs the body and
//     `cx.tid` (= threadIdx_y*32 + threadIdx_x) is numerically identical to the
//     original `threadIdx_x` in 0..256; `tid / 32` is also the real hardware
//     warp id (threadIdx_x varies fastest, 32 lanes/warp), so the two
//     `warp::shuffle_xor_f32` ladders reduce exactly the same lane groups.
//   * the original `thread::sync_threads()` calls are KEPT as
//     `thread::sync_threads()` (full 256-thread `bar.sync 0` with no count
//     operand): this stage is 256-thread, so it arrives on (id 0, count 256) —
//     ONE (id,count) pair for the whole interval, which is exactly the
//     CONTRACT.md barrier rule. Grid barrier id 2 is `stage_sync`'s and is
//     never used here.
//
// ARENA PARTITION: words 0..31 (`SH_BASE = 0`, `SH_F32 = 32`) — the original
//   `SharedArray<f32,32> RED` (dflash2.rs:272), touched at RED[0..8] and
//   declared over 32 words. Legal at offset 0 because rmsnorm owns its own
//   barrier interval (one stage per interval => offset 0 is free, fused.rs:53-57,
//   which routes multi-stage intervals to `record/fuse/ARENA-PARTITION.md`).
//   For a merged interval the partition is: `dq_tap_proj_nvfp4` (id 66) sits at
//   32..63, the base `moe_router` (16) owns 0..2047 and the base `moe_gateup`
//   (35) owns 2048..2079 (`fused_st_moe_gateup.rs:106-108`); none of those can
//   be a partner of this stage anyway — base and drafter ids never share an
//   interval (CONTRACT.md "Base and drafter ids never overlap").
//
// ARG PLAN — every word below is the one the LANDED host builders write, never
//   a word this file invented. The slice 42/43 line numbers this block carried
//   from W8 were ~1350 lines stale; each citation below is re-anchored off this
//   tree for WAVE13. Two host modules own the drafter windows:
//   * `crates/engine/src/fused_args_draft.rs:1902 fill_fused_args_draft` — the
//     `D_RMSNORM` arm is the four `put`s at :1954-1957 — plus `:2621
//     stamp_draft_token` (slice 42): the writer of `[0,48)` operands, `[48,56)`
//     constants and `[56,64)` per-round stamps, partition frozen at its header
//     :77 ("56..=62 canonical per-round stamps").
//   * `crates/engine/src/fused_args_draft_weights.rs` (slice 43) — the writer of
//     the per-layer weight band `sid*64 + D_W(16) + col*5 + row` (`:1091 wslot`,
//     table entry `stage!(3, "dflash2_rmsnorm", Both, [T::InputLayernorm,
//     T::PostAttentionLayernorm])` at :806-812, consumer back-map
//     `(T::InputLayernorm, &[67])` at :2742-2743; the row stride is slice 42's
//     `const NL = DFLASH2_NUM_LAYERS` :211 with `D_W = 16` :344). So this body
//     takes its NORM POINTERS FROM THE BAND, not from 42's duplicate banks.
//   base = 67*64 = 4288. READLIST, word by word, each with its producer:
//     4288+0  A_X       d_residual f32[b][2560] IN  (42 :1954, ReqWord :1725)
//     4288+1  A_OUT     d_h_norm   f32[b][2560] OUT (42 :1955, ReqWord :1726)
//     4288+16 A_W_IN    band col 0 = input_layernorm[l], rows 0..4
//                                    (43 :1091, ReqWord :1727 producer=weights)
//     4288+21 A_W_POST  band col 1 = post_attention_layernorm[l] (ReqWord :1728)
//     4288+48 A_DIM     DFLASH2_HIDDEN_SIZE = 2560   (42 :1956, ReqWord :1729)
//     4288+49 A_EPS     src.eps_bits, f32 bits       (42 :1957, ReqWord :1730)
//     4288+56 A_N_TOKS  block_len, re-stamped each round (42 :1550
//                                            `SF_BLOCK_LEN => tok.block_len`,
//                                            every word >= 56 stamped for each
//                                            wired window by `is_stamped_slot`
//                                            :1504-1508, ReqWord :1731)
//   NO GAP: all seven words stand in slice 42's `ReqWord` census as
//   `served: true` (:1725-1731) and :1571-1572 forbids `fill` from writing the
//   band, so the two weight words can only come from 43.
//   The two DIVERGENCES this block used to hand to the lead are CLOSED by the
//   tree, not by an invented word (both were re-checked against this tree):
//   (i) slice 43's DRAFT_STAMP_TABLE (`fused_args_draft_weights.rs:1692`) now
//       enumerates this stage as `(67,0) x` / `(67,1) out` (:1702-1703) and
//       `(67,48) dim` / `(67,49) eps` (:1814-1815); the eager parameter indices
//       2/3 are gone, so the audit table and this reader agree on `out` at word
//       1 and the row bound at word 56 and nothing here follows a stale table.
//   (ii) slice 42's mirror of the ten norm weights as banks at +2..+6 / +7..+11
//       is GONE: no `put_bank(blob, D_RMSNORM, ..)` call exists anywhere in
//       fused_args_draft.rs (`norm_input` is a source field at :677 that stays
//       out of the blob, :1952) and the fill test pins `get(blob, 67, 2) == 0`
//       and `get(blob, 67, 3) == 0` at :4900-4901. The band is the single
//       canonical weight reader, so no dead bank can shadow `A_W_IN`/`A_W_POST`.
//   Both weight words are `CudaSlice<u8>` BF16 rows of 2560
//   (dflash2_forward.rs:1201-1202, 1181-1182), read by the verbatim bf16
//   loader below.
//
// HOW `l` IS USED — the ten calls of one round. The blob is built once per
//   launch and the round calls this body twice per layer with DIFFERENT
//   weights, so `l` is the (column, layer) selector:
//     run(cx, l)        with l in 0..5  -> band column 0, row l
//     run(cx, 5 + l)    with l in 0..4  -> band column 1, row l
//   i.e. the drafter program calls l = 0,5,1,6,2,7,3,8,4,9 in round order.
//   Any other `l` returns without touching memory (see `wslot`) — it cannot
//   skip the interval's `stage_sync`, which is why `run` early-returns only
//   before any barrier and the row guard stays inside `rmsnorm_row`.
//
// BIT-IDENTITY: coordinate/naming-only. Preserved tree order — per-lane serial
//   `ss += v*v` over i = tid, tid+256, ... (< d, stride literal 256), the
//   16/8/4/2/1 xor ladder, the 8-entry `RED` staging, then the 4/2/1 ladder over
//   `lane < 8` (zeros otherwise), `mean = tot / (d as f32)`,
//   `inv_rms = 1.0 / (mean + eps).sqrt()`, and the final
//   `*dst = *src * inv_rms * weight` in that association (NOT `inv_rms * (src*w)`),
//   applied twice per element slot-free. Nothing re-associated, nothing widened.
use super::dflash2::DFLASH2_NUM_LAYERS;
use super::fused::{Ctx, ARG_STRIDE, D_BASE};
use cuda_device::{thread, warp};

/// Stage id: `fused::D_BASE` (64, CONTRACT.md; landed by slice 2 at
/// fused.rs:351 alongside `S_MAX = 37` :346 and `D_MAX = 96` :355) + 3.
const SID: usize = D_BASE as usize + 3;
/// Slot window base: 67*64 = 4288.
const BASE: usize = SID * ARG_STRIDE;

/// Original block (256,1,1) == the fused CTA, so all threads run unguarded.
pub const BLOCK: usize = 256;
/// Arena window owned by this stage: `RED` f32[32] at words 0..32.
pub const SH_BASE: usize = 0;
pub const SH_F32: usize = SH_BASE + 32;

/// f32[b][2560] residual stream (`bufs.d_residual`), slice 42's word +0.
const A_X: usize = BASE + 0;
/// f32[b][2560] normalized output (`bufs.d_h_norm`), slice 42's word +1.
const A_OUT: usize = BASE + 1;
/// i64 row bound == `block_len` == the original grid.x, re-stamped per draft
/// round by `stamp_draft_token` (`fused_args_draft.rs:2621`, value from
/// `stamp_value`'s `SF_BLOCK_LEN => tok.block_len` at :1550). NEVER a constant:
/// `cfg.block_size` is validated in 2..=16 and `draft_block` moves with the
/// verify width (dflash2_forward.rs:3100), so a baked bound would either drop
/// rows (0 → nothing written, `d_h_norm` keeps the previous round's values,
/// silently) or normalise rows the eager round never touches.
const A_N_TOKS: usize = BASE + 56;
/// i32 dim == DFLASH2_HIDDEN_SIZE (2560) at both wired call sites,
/// slice 42's constant region (C_LO).
const A_DIM: usize = BASE + 48;
/// f32 eps, carried as its bit pattern, slice 42's C_LO+1.
const A_EPS: usize = BASE + 49;
/// First word of slice 43's per-layer weight band (`D_W = PARAM_SLOTS = 16`).
const A_W_BAND: usize = BASE + 16;
/// Band rows per column (`DRAFT_NUM_LAYERS = DFLASH2_NUM_LAYERS`).
const D_LAYERS: usize = DFLASH2_NUM_LAYERS;
/// bf16[2560] `input_layernorm[l]` at `A_W_BAND + 0*D_LAYERS + l`.
const A_W_IN: usize = A_W_BAND;
/// bf16[2560] `post_attention_layernorm[l]` at `A_W_BAND + 1*D_LAYERS + l`,
/// selected by `l - DFLASH2_NUM_LAYERS`.
const A_W_POST: usize = A_W_BAND + D_LAYERS;

/// Slot holding this call's norm weight (see HOW `l` IS USED).
#[inline(always)]
fn wslot(l: u32) -> Option<u32> {
    let n = DFLASH2_NUM_LAYERS as u32;
    if l < n {
        Some(A_W_IN as u32 + l)
    } else if l < 2 * n {
        Some(A_W_POST as u32 + (l - n))
    } else {
        None
    }
}

#[inline(always)]
unsafe fn shfl_idx0_f32(v: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;",
        out("=f") out,
        in("f") v,
    );
    out
}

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
unsafe fn ld_nc_u64(p: *const u8) -> u64 {
    let v: u64;
    cuda_device::ptx_asm!("ld.global.nc.u64 %0, [%1];", out("=l") v, in("l") p);
    v
}

#[inline(always)]
unsafe fn unpack_bf16x4(w64: u64) -> (f32, f32, f32, f32) {
    let b0 = w64 as u32;
    let b1 = (w64 >> 32) as u32;
    (
        f32::from_bits((b0 & 0xFFFF) << 16),
        f32::from_bits(b0 & 0xFFFF_0000),
        f32::from_bits((b1 & 0xFFFF) << 16),
        f32::from_bits(b1 & 0xFFFF_0000),
    )
}

#[inline(always)]
unsafe fn warp_sum5_bfly(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 16);
    v += warp::shuffle_xor_f32(v, 8);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 2);
    v += warp::shuffle_xor_f32(v, 1);
    v
}

/// 1-barrier CTA sum broadcast: reduces 8 warp sums in `red[0..8]` across ALL warps via
/// `shfl.sync.bfly (4, 2, 1)` + `shfl.sync.idx 0`, cutting `2 -> 1` `bar.sync 0` (0-ULP exact).
#[inline(always)]
unsafe fn cta_sum_1bar(red: *mut f32, warp_id: u32, lane: u32, ss: f32) -> f32 {
    let wsum = warp_sum5_bfly(ss);
    if lane == 0 {
        *red.add(warp_id as usize) = wsum;
    }
    thread::sync_threads();
    let mut tot = if lane < 8 {
        *red.add(lane as usize)
    } else {
        0.0f32
    };
    tot += warp::shuffle_xor_f32(tot, 4);
    tot += warp::shuffle_xor_f32(tot, 2);
    tot += warp::shuffle_xor_f32(tot, 1);
    shfl_idx0_f32(tot)
}

/// One DFlash2 RMSNorm row: body of rustgpu/src/kernels/dflash2.rs:262-323
/// (`device_rmsnorm`, called by the `dflash2_rmsnorm` entry at :338), with
/// `blockIdx_x -> tok`, `threadIdx_x -> tid`, `RED[i] -> *red.add(i)`.
#[inline(always)]
unsafe fn rmsnorm_row(args: u64, tid: u32, red: *mut f32, wslot_i: u32, tok: u32, nv: u32, d: u32) {
    // dflash2.rs:273-274. Dead by construction under the replay (the loop bound
    // is `vb < nv` with nv == n_tokens), kept so the transcription stays literal.
    if tok >= nv {
        return;
    }

    let warp_id = tid >> 5;
    let lane = tid & 31;

    // dflash2.rs:284-290: per-lane serial sum of squares, stride literal 256.
    // Phase-local fenced args load frees x/w/out/eps across barriers.
    let mut ss = 0.0f32;
    {
        let mut p1_args = args;
        cuda_device::ptx_asm!("", inout("+l") p1_args, clobber("memory"));
        let x = super::arg_u64(p1_args, A_X) as *const f32;
        let src = x.add((tok as usize) * (d as usize));
        let mut i = tid;
        while i < d {
            let v = *src.add(i as usize);
            ss += v * v;
            i += 256;
        }
    }
    let tot = cta_sum_1bar(red, warp_id, lane, ss);

    // dflash2.rs:317-322: `x * inv_rms * weight`, same association.
    let mut p3_args = args;
    cuda_device::ptx_asm!("", inout("+l") p3_args, clobber("memory"));
    let eps = f32::from_bits(super::arg_u64(p3_args, A_EPS) as u32);
    let mean = tot / (d as f32);
    let inv_rms = 1.0f32 / (mean + eps).sqrt();
    let x = super::arg_u64(p3_args, A_X) as *const f32;
    let w = super::arg_u64(p3_args, wslot_i as usize) as *const u8;
    let out = super::arg_u64(p3_args, A_OUT) as *mut f32;
    let row_off = (tok as usize) * (d as usize);
    let src = x.add(row_off);
    let dst = out.add(row_off);
    let mut j = tid;
    while j < d {
        let weight = super::bf16_at(w, j as usize);
        *dst.add(j as usize) = *src.add(j as usize) * inv_rms * weight;
        j += 256;
    }
}

// ---- WE-F1 condition-3 gates (row W8-F1-dq_rmsnorm) ------------------------
// G1: `wslot`'s domain is [0, 2 * DFLASH2_NUM_LAYERS) and the served table calls
//     this entry with `l` and `DRAFT_LAYERS + l` (fused_draft.rs:538 / :559,
//     loop bound `n_layers` == DFLASH2_NUM_LAYERS per fused_draft.rs:284,
//     entered with `dl = DRAFT_LAYERS` at fused.rs:2067). The old `>=` did NOT
//     close the hole: `wslot` splits the two band columns at DFLASH2_NUM_LAYERS
//     while the CALLER offsets by DRAFT_LAYERS, so with DRAFT_LAYERS <
//     DFLASH2_NUM_LAYERS the post_attention calls stay inside the domain and
//     land on `A_W_IN + (DRAFT_LAYERS + l)` — the interval then norms with a
//     LATER LAYER'S input_layernorm and the `else` arm never fires. A wrong
//     weight is worse than a skipped interval and no operand check can see it,
//     so the two counts must be the SAME number at compile time (today they are:
//     DRAFT_LAYERS == 5 at fused_draft.rs:285, DFLASH2_NUM_LAYERS == 5 at
//     dflash2.rs:26, band row count/stride 5 at fused_args_draft.rs:211/:344).
//     Same style as fused_st_dq_vec_add.rs:89-94.
const _: () = assert!(
    DFLASH2_NUM_LAYERS == super::fused_draft::DRAFT_LAYERS as usize,
    "rmsnorm band column split must equal the draft round's layer count"
);
// G3: BLOCK == FUSED_THREADS is what lets this port carry NO `cx.tid >= BLOCK`
//     early return (every thread of the fused CTA runs the body, and `cx.tid`
//     is numerically the original `threadIdx_x`). If that equality breaks, the
//     guard has to come back and this gate fires first.
const _: () = assert!(
    BLOCK == super::fused::FUSED_THREADS,
    "256-thread stage == the fused CTA width, else threads silently skip the body"
);
// G4: this window's own address map, against the words the host builders write:
//     slice 42 fills 0/1/48/49 (`fused_args_draft.rs:1954-1957`, K67_* :358-362
//     with K67_N_TOKENS = S_BLOCK_LEN = 56 :307) and slice 43 owns the band at
//     16 and 16 + rows. A drift here reads a neighbouring stage's words.
const _: () = assert!(
    SID == 67
        && BASE == 4288
        && A_X == BASE
        && A_OUT == BASE + 1
        && A_DIM == BASE + 48
        && A_EPS == BASE + 49
        && A_N_TOKS == BASE + 56
        && A_W_IN == BASE + 16
        && A_W_POST == A_W_IN + D_LAYERS
        && SH_F32 == SH_BASE + 32,
    "id 67 offsets == the words slice 42 fills and slice 43 stamps"
);

/// Vectorized `16 B` `v4` RMSNorm row body (`d % 4 == 0`, 16-B `x`/`out`, 8-B `w`):
/// - For `d == 2560` (served DFlash2 hidden): register-caches all 3 `v4` slices (`c0, c1, c2`,
///   12 f32s) in 1 batched RTT (0 second global read of `d_residual`), prefetches all 40 cache lines
///   (5 KB) of BF16 norm weights into L2 upfront, runs 1-barrier CTA reduction (`shfl.sync.bfly`),
///   and batches read-only `ld.global.nc.u64` weight loads before `st_v4_f32` (`<= 36` GPRs).
#[inline(always)]
unsafe fn rmsnorm_row_v4(args: u64, tid: u32, red: *mut f32, wslot_i: u32, tok: u32, d: u32) {
    let warp_id = tid >> 5;
    let lane = tid & 31;

    if d == 2560 {
        let mut p1_args = args;
        cuda_device::ptx_asm!("", inout("+l") p1_args, clobber("memory"));
        let x = super::arg_u64(p1_args, A_X) as *const f32;
        let w = super::arg_u64(p1_args, wslot_i as usize) as *const u8;
        if tid < 40 {
            super::prefetch_wt_l2(w.add((tid as usize) * 128));
        }
        let src = x.add((tok as usize) * 2560);
        let e0 = (tid as usize) << 2;
        let e1 = e0 + 1024;
        let e2 = e0 + 2048;
        let has2 = tid < 128;
        let c0 = ld_v4_f32_ro(src.add(e0));
        let c1 = ld_v4_f32_ro(src.add(e1));
        let c2 = if has2 {
            ld_v4_f32_ro(src.add(e2))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let mut ss = (c0.0 * c0.0 + c0.1 * c0.1) + (c0.2 * c0.2 + c0.3 * c0.3);
        ss += (c1.0 * c1.0 + c1.1 * c1.1) + (c1.2 * c1.2 + c1.3 * c1.3);
        if has2 {
            ss += (c2.0 * c2.0 + c2.1 * c2.1) + (c2.2 * c2.2 + c2.3 * c2.3);
        }
        let tot = cta_sum_1bar(red, warp_id, lane, ss);

        let mut p3_args = args;
        cuda_device::ptx_asm!("", inout("+l") p3_args, clobber("memory"));
        let eps = f32::from_bits(super::arg_u64(p3_args, A_EPS) as u32);
        let inv_rms = 1.0f32 / (tot / 2560.0f32 + eps).sqrt();
        let w3 = super::arg_u64(p3_args, wslot_i as usize) as *const u8;
        let dst = (super::arg_u64(p3_args, A_OUT) as *mut f32).add((tok as usize) * 2560);

        // Batch read-only BF16 weight loads before issuing global stores.
        let wb0 = ld_nc_u64(w3.add(e0 * 2));
        let wb1 = ld_nc_u64(w3.add(e1 * 2));
        let wb2 = if has2 { ld_nc_u64(w3.add(e2 * 2)) } else { 0u64 };

        let (w00, w01, w02, w03) = unpack_bf16x4(wb0);
        super::st_v4_f32(
            dst.add(e0),
            c0.0 * inv_rms * w00,
            c0.1 * inv_rms * w01,
            c0.2 * inv_rms * w02,
            c0.3 * inv_rms * w03,
        );
        let (w10, w11, w12, w13) = unpack_bf16x4(wb1);
        super::st_v4_f32(
            dst.add(e1),
            c1.0 * inv_rms * w10,
            c1.1 * inv_rms * w11,
            c1.2 * inv_rms * w12,
            c1.3 * inv_rms * w13,
        );
        if has2 {
            let (w20, w21, w22, w23) = unpack_bf16x4(wb2);
            super::st_v4_f32(
                dst.add(e2),
                c2.0 * inv_rms * w20,
                c2.1 * inv_rms * w21,
                c2.2 * inv_rms * w22,
                c2.3 * inv_rms * w23,
            );
        }
        return;
    }

    let d_vec = d >> 2;
    let mut ss = 0.0f32;
    {
        let mut p1_args = args;
        cuda_device::ptx_asm!("", inout("+l") p1_args, clobber("memory"));
        let x = super::arg_u64(p1_args, A_X) as *const f32;
        let src = x.add((tok as usize) * (d as usize));
        let mut g = tid;
        while g < d_vec {
            let (v0, v1, v2, v3) = ld_v4_f32_ro(src.add((g as usize) * 4));
            ss += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
            g += 256;
        }
    }
    let tot = cta_sum_1bar(red, warp_id, lane, ss);

    let mut p3_args = args;
    cuda_device::ptx_asm!("", inout("+l") p3_args, clobber("memory"));
    let eps = f32::from_bits(super::arg_u64(p3_args, A_EPS) as u32);
    let inv_rms = 1.0f32 / (tot / (d as f32) + eps).sqrt();
    let x = super::arg_u64(p3_args, A_X) as *const f32;
    let w = super::arg_u64(p3_args, wslot_i as usize) as *const u8;
    let out = super::arg_u64(p3_args, A_OUT) as *mut f32;
    let row_off = (tok as usize) * (d as usize);
    let src = x.add(row_off);
    let dst = out.add(row_off);
    let mut g = tid;
    while g < d_vec {
        let off_e = (g as usize) * 4;
        let (v0, v1, v2, v3) = ld_v4_f32_ro(src.add(off_e));
        let (w0, w1, w2, w3) = unpack_bf16x4(ld_nc_u64(w.add(off_e * 2)));
        super::st_v4_f32(
            dst.add(off_e),
            v0 * inv_rms * w0,
            v1 * inv_rms * w1,
            v2 * inv_rms * w2,
            v3 * inv_rms * w3,
        );
        g += 256;
    }
}

#[inline(always)]
unsafe fn rms_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

/// Stage-7D `v4`-widened RMSNorm with optional counter wait + fixed `+8` release signal on
/// `D_CTR_RMS_{A,M}[l]`:
/// - When `wait_ctr` is non-null (`D_CTR_OUT[l]` or `D_CTR_MLP_DONE[l - 1]`, target `d_gen * 376`),
///   CTAs `bx < 8` spin `tid == 0` on `wait_ctr >= wait_tgt` followed by ALL-256-thread
///   `bar.sync 0, 256; fence.acquire.gpu;` before reading `d_residual`.
/// - When `wait_ctr` is null (layer 0 after prologue grid bar or Stage-7C `run_s7c_signal`),
///   skips the wait with zero overhead.
/// - CTAs `bx < 8` stride `tok = bx, bx + 8, ... < n_tokens` (`B in 2..=16`) and ALL `8`
///   CTAs `0..8` unconditionally bump `sig_ctr` by `+1` after `bar.sync 0, 256` (`+8` fixed).
/// - CTAs `bx >= 8` return immediately (`0` cycles) to overlap `conv2_prep` Wave-0 `kernel_proj`
///   preload. (`128 B` SMEM, `<= 32` GPRs, `0` spills.)
#[inline(always)]
pub(crate) unsafe fn run_s7c_signal_wait(
    cx: &Ctx,
    l: u32,
    wait_ctr: *const u32,
    wait_tgt: u32,
    sig_ctr: *mut u32,
) {
    const RMS_SIGNAL_CTAS: u32 = 8;

    let Some(wslot_i) = wslot(l) else {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    };

    let (n_tokens, dim, fast_v4) = {
        let mut v_args = cx.args;
        cuda_device::ptx_asm!("", inout("+l") v_args, clobber("memory"));
        let x = super::arg_u64(v_args, A_X) as *const f32;
        let out = super::arg_u64(v_args, A_OUT) as *mut f32;
        let w = super::arg_u64(v_args, wslot_i as usize) as *const u8;
        let n_tokens = super::arg_u64(v_args, A_N_TOKS) as i32;
        let dim = super::arg_u64(v_args, A_DIM) as i32;
        let eps = f32::from_bits(super::arg_u64(v_args, A_EPS) as u32);

        if !cx.is_barrier_walk()
            && cx.bx == 0
            && cx.tid == 0
            && (x.is_null()
                || out.is_null()
                || w.is_null()
                || dim <= 0
                || n_tokens <= 0
                || !(eps > 0.0))
        {
            super::refuse_trap();
        }
        let ok_v4 = dim > 0
            && (dim & 3) == 0
            && (((x as u64) | (out as u64)) & 15) == 0
            && ((w as u64) & 7) == 0;
        (n_tokens, dim, ok_v4)
    };
    if n_tokens <= 0 || dim <= 0 {
        return;
    }

    let bx: u32;
    let tid: u32;
    let mut s_args = cx.args;
    let mut nv = n_tokens as u32;
    let mut d = dim as u32;
    let mut wslot_u = wslot_i;
    let mut wait_u = wait_ctr as u64;
    let mut wait_t = wait_tgt;
    let mut sig_u = sig_ctr as u64;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %7, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %8, %%ty, 32, %%tx; }",
        inout("+l") s_args,
        inout("+r") nv,
        inout("+r") d,
        inout("+r") wslot_u,
        inout("+l") wait_u,
        inout("+r") wait_t,
        inout("+l") sig_u,
        out("=r") bx,
        out("=r") tid,
        clobber("memory"),
    );
    if bx >= RMS_SIGNAL_CTAS {
        return;
    }
    // Skip dead `bx >= nv` (`t >= cur_b`) rows BEFORE spinning on `wait_ctr` or `bar.sync`:
    // since `nv >= 1`, `sig_ctr` cannot reach `d_gen * 8` until all `0..nv` active CTAs finish
    // `wait_ctr` acquire + RMSNorm + `bar.sync 0, 256` + release; idle CTAs start `conv2_prep`
    // Wave-0 weight preloads immediately.
    if bx >= nv {
        if tid == 0 && sig_u != 0 {
            cuda_device::ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], 1;",
                in("l") sig_u,
                clobber("memory"),
            );
        }
        return;
    }
    if wait_u != 0 {
        if tid == 0 {
            while (rms_ld_relaxed_gpu_u32(wait_u as *const u32).wrapping_sub(wait_t) as i32) < 0 {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let red = cx.sh_f32(SH_BASE);
    let mut tok = bx;
    while tok < nv {
        if fast_v4 {
            rmsnorm_row_v4(s_args, tid, red, wslot_u, tok, d);
        } else {
            rmsnorm_row(s_args, tid, red, wslot_u, tok, nv, d);
        }
        tok += RMS_SIGNAL_CTAS;
        if tok < nv {
            thread::sync_threads();
        }
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if tid == 0 && sig_u != 0 {
        cuda_device::ptx_asm!(
            "red.release.gpu.global.add.u32 [%0], 1;",
            in("l") sig_u,
            clobber("memory"),
        );
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}
