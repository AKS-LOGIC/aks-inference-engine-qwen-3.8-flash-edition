// Stage `dq_final_norm` — drafter id 68, args slots [4352, 4416).
// Contract: ../fused.rs + record/fuse/CONTRACT.md. Record: record/fuse/cert/dq-final_norm.md.
//
// WIRED: YES. `dflash2_final_norm` is launched once per draft round,
//   unconditionally, after the 5-layer loop and before the head block. It is
//   NOT a bf16/f32 twin of an unwired kernel, so it carries no oracle-only
//   marking (contrast fused_st_dq_conv2_step.rs, id 69, whose wired arm is the
//   NVFP4 kernel, and id 66/70/78/80/86, which are the twins the wired round
//   prefers).
//
// Original kernel: rustgpu/src/kernels/dflash2.rs:346-354 (`dflash2_final_norm`,
//   doc + attrs 341-345), a thin `#[kernel]` wrapper over the shared device fn
//   `device_rmsnorm` (dflash2.rs:262-323: signature 262-271, body 272-322).
//   Its sibling entry `dflash2_rmsnorm` (dflash2.rs:327-339, drafter id 67,
//   already ported as fused_st_dq_rmsnorm.rs) reaches the SAME device fn but
//   passes a RUNTIME `dim`; this entry bakes `DFLASH2_HIDDEN_SIZE as i32` = 2560
//   at :353. That literal is the entire difference between ids 67 and 68, so it
//   stays a compile-time constant here (`DIM`) and the two ports cannot be
//   conflated. The two weights differ too: id 67 reads the per-layer
//   `input_layernorm`/`post_attention_layernorm` tables, id 68 reads the single
//   round-level `w.norm`.
//   Helper `read_bf16` (dflash2.rs:56-59) is private to the `dflash2` module, so
//   it is duplicated below as `dq_read_bf16` — the same thing peers 67/70 do and
//   what fused_st_ple_conv.rs does with main.rs:26 `bf16_at`.
//
// Eager reference site (ABSORBED — WAVE13 F7: this is NOT a shipped route, the
//   served call is `fused_draft.rs:577`, boundary 79 of the drafter program):
//   crates/engine/src/dflash2_forward.rs:2869-2879, inside
//   `launch_dflash2_draft_body` (fn at :2402), after the
//   `for l in 0..bufs.config.num_layers` loop (:2470-2867):
//     .arg(&bufs.d_residual)  .arg(w.norm)  .arg(&mut bufs.d_h_norm)
//     .arg(&b_i)              .arg(&eps)
//     .launch(launch_cfg((b as u32, 1, 1), (256, 1, 1)))
//   `b   = bufs.draft_block`   (:2410; set per round at :3051/:3100 as
//                               `block.clamp(2, cfg.block_size)`)
//   `b_i = b as i32`           (:2415)
//   `eps = bufs.config.rms_norm_eps` (:2413) — the host value comes from the
//                               MODEL CONFIG; `DFLASH2_RMS_NORM_EPS`
//                               (dflash2.rs:43, 1e-6) is only the Rust-side
//                               default. Bake the config value, never the
//                               constant.
//   `w.norm: &CudaSlice<u8>` [2560] BF16 (DFlash2ForwardWeightsRef:1280; owned
//                               field DFlash2ForwardWeights:1353)
//   `d_residual` in / `d_h_norm` out: f32 [b*2560] each (alloc :1737-1739).
//   CPU-side node spec (same shape, (b,1,1)x(256,1,1)): the `dflash2_draft_graph_nodes`
//   region around :557-880 and the pure-validator header at :365-374.
//
// PTX oracle: rustgpu/src/kernels/dflash2.rs:2655-2723, section "5 & 6.
//   dflash2_rmsnorm & dflash2_final_norm". final_norm arms: :2713 (compare) and
//   :2720 (poison re-run), both at grid (n_tokens,1,1) x (256,1,1) over
//   n_tokens*2560 floats — it exercises this exact body, so V0/V4 have a
//   reference to diff against.
//
// GRID/BLOCK/SHARED. Original: grid (b,1,1) where b is the round's
//   draft_block, block (256,1,1) = 8 warps, static shared
//   `RED: SharedArray<f32, 32>` (dflash2.rs:272; warps 0..7 write words 0..8 and
//   word 0 is then reused to broadcast `inv_rms`). `GRID` below documents the
//   default profile's shape (DFLASH2_DEFAULT_BLOCK_SIZE = 8,
//   dflash2_forward.rs:73); the replay EXTENT is the runtime slot +2, because
//   `cfg.block_size` is validated in 2..=16 (:204) and `draft_block` moves
//   within that band per round (narrow verify widths draft fewer slots,
//   :1678-1680). GRID.1 == 1, so the flat virtual id IS blockIdx_x.
//   b <= 16 << FUSED_CTAS = 376, so each resident CTA runs AT MOST ONE virtual
//   CTA and no vCta-to-vCta state can be carried inside a CTA in the live shape.
//   BLOCK = 256 = the full fused CTA ((32,8,1), fused.rs:122-124): every thread
//   runs the body, no `cx.tid >=` guard is needed or added, and both
//   `thread::sync_threads()` calls stay verbatim (`bar.sync 0` over 256 ==
//   `cx.sync_n(256)`, which is what the fused CTA's full-block barrier is).
//
// BARRIER / ARENA CLAIM (one stage per interval, CONTRACT.md):
//   * id 0, count 256, twice (dflash2.rs:299, :314). ONE (id,count) pair for
//     the whole interval: no `sync_n(32)`/`sync_n(128)` anywhere, so the
//     mixed-count class of bug (qsa_prep, gateup) cannot occur here, and id 2 —
//     the grid barrier's own rendezvous (main.rs:2748) — is never touched.
//   * arena words [0, 32) (`SH_BASE`..`SH_F32`) = `RED`. Declared for
//     ARENA-PARTITION.md as `dq_final_norm -> [0, 32)`. Disjoint from base
//     gateup's claim (words 2048..2079, fused_st_moe_gateup.rs:106 `SH_BASE`),
//     so an arena collision is impossible even in a merged interval; the pair is
//     still NOT mergeable on the barrier rule, because gateup arrives with
//     `sync_n(128)` and this body with a full-CTA `sync_threads()` (and
//     peers 67/70 both claim [0,32)/[0,320), which is legal only while each
//     stage owns its own interval).
//
// ARG PLAN (slot -> host expression that produces the value), base = 68*64 = 4352:
//   4352+0 A_X        -> bufs.d_residual.device_ptr(&stream).0  (f32 [b*2560], in)
//   4352+1 A_W        -> w.norm.device_ptr(&stream).0           (bf16 u8 [5120])
//   4352+2 A_OUT      -> bufs.d_h_norm.device_ptr(&stream).0    (f32 [b*2560], out)
//   4352+56 A_N_TOKS   -> b as u64  (ROUND-VARYING ROW BOUND, canonical
//                                   `S_BLOCK_LEN` mirror — see below)
//   4352+49 A_EPS      -> f32::to_bits(bufs.config.rms_norm_eps) as u64
//                                   (the window's `C_LO + 1` constant region)
//   the rest             unused (reserved; `hidden` at +48 is written by the
//   host but this body bakes DIM, so it reads nothing there).
//   +0/+1/+2/+49 are static for the life of the blob (slice 43 binds them once at
//   load, alongside id 67's norm tables; the three buffers are the same device
//   allocations id 67 already reads, so no new VRAM). +56 is the only slot that
//   moves.
//
// THE ROW BOUND IS STATE, NOT A CONSTANT (A_N_TOKS). `b` = `draft_block` is
//   clamped per round (:3100) and, on the eager path, is baked into the captured
//   graph — it is a field of `draft_graph_key` (:1810), so a width change
//   triggers a re-capture. A single fused drafter program that replays across
//   verify widths has no per-width capture, so the bound must be read from this
//   slot every round rather than folded into the replay extent. Two failure
//   modes, both silent, hence spelled out for the lead:
//   (a) a slot left at 0 — the value an unstamped/zeroed blob has — makes the
//   guard drop EVERY row: nothing is written, `d_h_norm` keeps whatever an
//   EARLIER round left there, and the round still "completes" cleanly. The guard
//   skips the body, never the boundary, so `done[0]` advances exactly as
//   planned: no counter, no barrier and no epoch bump can report it. Because
//   counters are never reset under graph replay, this stale-read is precisely
//   the class of bug a "zero the scratch per launch" harness hides — there is
//   nothing to zero here, the bound is an input.
//   CLOSED WAVE13-D-DQ_FINAL_NORM: `run` now traps (PTX `trap;`, CTA-uniform,
//   ahead of both barriers) on a non-positive +56 or a null +0/+1/+2 before the
//   replay, so mode (a) fails the launch instead of billing a silent no-op.
//   (b) baking +56 to the 16 ceiling would normalise rows the eager round never
//   writes. Bit-identical for rows < b, but it reads and writes `d_residual` /
//   `d_h_norm` beyond `b*2560`, which at b < 16 is outside the region the round
//   owns. Keep the per-round stamp; stamp it with the same mechanism the base
//   uses for `stamp_token`.
//
// l IS UNUSED — a draft round is not layered. One call per round, one weight
//   vector, one eps. `l` is kept for the frozen `run(cx, l)` shape and is the
//   hook for the ONE case that would need it: if a fused launch ever packs
//   several draft rounds (WARM/beam drafting) into one program, `l` must select
//   the per-round IN/OUT sub-window (+0/+2). +1 and +49 are genuinely
//   round-invariant and need no indexing. Nothing in this body may key off `l`
//   today: the norm carries no state.
use super::dflash2::DFLASH2_HIDDEN_SIZE;
use super::fused::Ctx;
use cuda_device::warp;

/// Drafter stage id, CONTRACT.md `D_BASE = 64 .. 95` (`D_BASE + 4`).
pub const SID: u32 = 68;
/// Slots owned: `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` = 4352..4415.
const BASE: usize = SID as usize * super::fused::ARG_STRIDE;

/// Original blockDim.x, and the stride of both channel loops (`cx.tid` in `0..256`).
pub const BLOCK: usize = 256;
/// Arena window this stage declares: 32 f32 words at `SH_BASE` (`RED`).
pub const SH_BASE: usize = 0;
/// Highest arena word touched by scalar fallback (`red[0..32)`).
pub const SH_F32: usize = SH_BASE + 32;
/// Arena window used by the Stage-7C `v4` single-read SMEM path: `red[0..32)` + `x_buf[32..2592)`
/// (`2,592` f32 words = `10,368 B <= 24,576 B`).
pub const SH_F32_V4: usize = SH_BASE + 32 + DIM;
/// `dim`, baked by the original entry (`DFLASH2_HIDDEN_SIZE` = 2560).
pub const DIM: usize = DFLASH2_HIDDEN_SIZE;

const _: () = assert!(
    DIM == 2560
        && DIM % 4 == 0
        && SH_F32 == SH_BASE + 32
        && SH_F32_V4 == 2592
        && SH_F32_V4 <= super::fused::SH_F32
        && SH_F32_V4 <= super::fused::ARENA_WIRED_MAX
);

/// Stage-7C draft counter offset off `d_ctr_base = dt[MG_D_DENSE_PART] + 7_405_568`:
/// fixed `+8` (CTAs `0..8` always arrive, even if `n_tokens < 8`).
const D_CTR_FNORM_OFF: u64 = 9_216;

const A_X: usize = BASE + 0;
const A_W: usize = BASE + 1;
const A_OUT: usize = BASE + 2;
/// Row count, read from the canonical per-round mirror (`S_BLOCK_LEN`, stamped
/// for every wired window) — the same slot id 67's `A_N_TOKS` uses. Slot 3 was
/// what the ORIGINAL launch parameter list implied, not what the blob carries.
const A_N_TOKS: usize = BASE + 56;
/// `rms_norm_eps` bits, from the window's constant region (`C_LO + 1`, written
/// next to the unused `hidden` at `C_LO`).
const A_EPS: usize = BASE + 49;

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
unsafe fn unpack_bf16x4(wb: u64) -> (f32, f32, f32, f32) {
    let wl = wb as u32;
    let wh = (wb >> 32) as u32;
    (
        f32::from_bits((wl & 0xFFFF) << 16),
        f32::from_bits(wl & 0xFFFF_0000),
        f32::from_bits((wh & 0xFFFF) << 16),
        f32::from_bits(wh & 0xFFFF_0000),
    )
}

/// 1-barrier CTA sum broadcast: unrolled `16/8/4/2/1` warp butterfly -> `red[0..8]` ->
/// single `bar.sync 0, 256` -> all-warp `4/2/1` butterfly + `shfl.sync.idx 0` (`0`-ULP exact).
#[inline(always)]
unsafe fn cta_sum_1bar(red: *mut f32, warp_id: usize, lane: usize, mut ss: f32) -> f32 {
    ss += warp::shuffle_xor_f32(ss, 16);
    ss += warp::shuffle_xor_f32(ss, 8);
    ss += warp::shuffle_xor_f32(ss, 4);
    ss += warp::shuffle_xor_f32(ss, 2);
    ss += warp::shuffle_xor_f32(ss, 1);
    if lane == 0 {
        *red.add(warp_id) = ss;
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let mut tot = if lane < 8 { *red.add(lane) } else { 0.0f32 };
    tot += warp::shuffle_xor_f32(tot, 4);
    tot += warp::shuffle_xor_f32(tot, 2);
    tot += warp::shuffle_xor_f32(tot, 1);
    shfl_idx0_f32(tot)
}

/// One virtual CTA == one token row (`0`-ULP bit-identical to `device_rmsnorm` at
/// `dflash2.rs:272-322`):
/// - Fast aligned path (`16 B` `src`/`dst`, `8 B` `w`): prefetches `w` (`5 KB = 40` lines) into L2,
///   batches all 3 `ld_v4_f32_ro` loads (`c0, c1, c2`, 1 RTT) into both registers and SMEM
///   `[32..2592)`, runs exact `256`-stride sum-of-squares + 1-bar `cta_sum_1bar` (`3 -> 2` CTA
///   barriers, `0`-ULP!), batches `ld.global.nc.u64` weights, and writes `st_v4_f32` directly from
///   register-cached `c0, c1, c2` (`0` Pass-3 SMEM loads, `<= 36` GPRs).
/// - Unaligned fallback: verbatim scalar `device_rmsnorm` with 1-bar `cta_sum_1bar` (`2 -> 1` bar).
#[inline(always)]
unsafe fn rmsnorm_row(
    tid: usize,
    red: *mut f32,
    x_smem: *mut f32,
    sh_x_s: u32,
    x: *const f32,
    w: *const u8,
    out: *mut f32,
    tok: usize,
    n_tokens: i32,
    eps: f32,
) {
    if (tok as i32) >= n_tokens {
        return;
    }

    if tid < 40 {
        super::prefetch_wt_l2(w.add(tid * 128));
    }

    let warp_id = tid >> 5;
    let lane = tid & 31;
    let d = DIM;

    let src = x.add(tok * d);
    let dst = out.add(tok * d);
    let aligned_v4 = ((((src as u64) | (dst as u64)) & 15) == 0) && (((w as u64) & 7) == 0);

    if aligned_v4 {
        let i0 = tid << 2;
        let i1 = i0 + 1024;
        let i2 = i0 + 2048;
        let has2 = tid < 128;
        let c0 = ld_v4_f32_ro(src.add(i0));
        let c1 = ld_v4_f32_ro(src.add(i1));
        let c2 = if has2 {
            ld_v4_f32_ro(src.add(i2))
        } else {
            (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        };
        let s0 = sh_x_s + ((tid as u32) << 4);
        super::sts_v4_f32_s(s0, c0.0, c0.1, c0.2, c0.3);
        super::sts_v4_f32_s(s0 + 4096, c1.0, c1.1, c1.2, c1.3);
        if has2 {
            super::sts_v4_f32_s(s0 + 8192, c2.0, c2.1, c2.2, c2.3);
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let mut ss = 0.0f32;
        let mut i = tid;
        while i < d {
            let v = *x_smem.add(i);
            ss += v * v;
            i += BLOCK;
        }
        let tot = cta_sum_1bar(red, warp_id, lane, ss);
        let inv_rms = 1.0f32 / (tot / (d as f32) + eps).sqrt();

        // Batch read-only BF16 weight loads and write directly from register-cached `c0, c1, c2`.
        let wb0 = ld_nc_u64(w.add(i0 * 2));
        let wb1 = ld_nc_u64(w.add(i1 * 2));
        let wb2 = if has2 { ld_nc_u64(w.add(i2 * 2)) } else { 0u64 };

        let (w00, w01, w02, w03) = unpack_bf16x4(wb0);
        super::st_v4_f32(
            dst.add(i0),
            c0.0 * inv_rms * w00,
            c0.1 * inv_rms * w01,
            c0.2 * inv_rms * w02,
            c0.3 * inv_rms * w03,
        );
        let (w10, w11, w12, w13) = unpack_bf16x4(wb1);
        super::st_v4_f32(
            dst.add(i1),
            c1.0 * inv_rms * w10,
            c1.1 * inv_rms * w11,
            c1.2 * inv_rms * w12,
            c1.3 * inv_rms * w13,
        );
        if has2 {
            let (w20, w21, w22, w23) = unpack_bf16x4(wb2);
            super::st_v4_f32(
                dst.add(i2),
                c2.0 * inv_rms * w20,
                c2.1 * inv_rms * w21,
                c2.2 * inv_rms * w22,
                c2.3 * inv_rms * w23,
            );
        }
    } else {
        let mut ss = 0.0f32;
        let mut i = tid;
        while i < d {
            let v = *src.add(i);
            ss += v * v;
            i += BLOCK;
        }
        let tot = cta_sum_1bar(red, warp_id, lane, ss);
        let inv_rms = 1.0f32 / (tot / (d as f32) + eps).sqrt();

        let mut j = tid;
        while j < d {
            let weight = super::bf16_at(w, j);
            *dst.add(j) = *src.add(j) * inv_rms * weight;
            j += BLOCK;
        }
    }
}

/// Stage-7D fused epilogue prologue (`CTAs 0..8` only):
/// Normalizes all `n_tokens` (`stride 8` across CTAs `0..8`, `1` token/CTA for `B <= 8`)
/// via `0`-ULP `v4` SMEM `rmsnorm_row`, then unconditionally releases `D_CTR_FNORM` (`+1`
/// per CTA `0..8` -> fixed target `d_gen * 8`, safe across variable `B in 2..=16`).
/// Opaque `ptx_asm!` fences isolate `final_norm` live ranges from caller `dq_lm_head`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_release(cx: &Ctx, d_ctr_base: u64, d_gen: u32) {
    let _ = d_gen;
    let mut fn_args = cx.args;
    let mut fn_ctr = d_ctr_base;
    let mut fn_bx = cx.bx as u32;
    let mut fn_tid = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") fn_args,
        inout("+l") fn_ctr,
        inout("+r") fn_bx,
        inout("+r") fn_tid,
        clobber("memory"),
    );

    let x = super::arg_u64(fn_args, A_X) as *const f32;
    let w = super::arg_u64(fn_args, A_W) as *const u8;
    let out = super::arg_u64(fn_args, A_OUT) as *mut f32;
    let n_tokens = super::arg_u64(fn_args, A_N_TOKS) as i32;
    let eps = f32::from_bits(super::arg_u64(fn_args, A_EPS) as u32);

    if !cx.is_barrier_walk()
        && (x.is_null()
            || w.is_null()
            || out.is_null()
            || n_tokens <= 0
            || !(eps > 0.0)
            || fn_ctr == 0)
    {
        super::refuse_trap();
    }
    if cx.is_barrier_walk() || n_tokens <= 0 {
        return;
    }

    let bx = fn_bx as usize;
    if bx >= 8 {
        return;
    }
    let tid = fn_tid as usize;
    let nv = n_tokens as usize;
    // Skip dead `bx >= nv` (`t >= cur_b`) rows early without touching SMEM or trailing `bar.sync`.
    if bx >= nv {
        if tid == 0 {
            let fnorm_ctr = fn_ctr + D_CTR_FNORM_OFF;
            cuda_device::ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], 1;",
                in("l") fnorm_ctr,
                clobber("memory"),
            );
        }
        return;
    }
    let red = cx.sh_f32(SH_BASE);
    let x_smem = cx.sh_f32(SH_BASE + 32);
    let sh_x_s = cuda_device::shared::cvta_generic_to_shared_u32(x_smem as *const u8);
    let mut vb = bx;
    while vb < nv {
        rmsnorm_row(tid, red, x_smem, sh_x_s, x, w, out, vb, n_tokens, eps);
        vb += 8;
        if vb < nv {
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
    }
    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if tid == 0 {
        let fnorm_ctr = fn_ctr + D_CTR_FNORM_OFF;
        cuda_device::ptx_asm!(
            "red.release.gpu.global.add.u32 [%0], 1;",
            in("l") fnorm_ctr,
            clobber("memory"),
        );
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}
