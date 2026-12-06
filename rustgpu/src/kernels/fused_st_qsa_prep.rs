// Stage `qsa_prep` (id S_QSA_PREP = 12). Contract: ../fused.rs.
//
// One barrier interval runs THREE original kernels back to back, in their
// original launch order, each with its own arguments and its own virtual-CTA
// replay:
//   1. rustgpu/src/kernels/qsa_kv.rs:813  (`fn qsa_k_stage_d`, body 814-848)
//   2. rustgpu/src/kernels/qsa_kv.rs:857  (`fn kv_pack_d`,     body 862-919)
//   3. rustgpu/src/kernels/qsa_kv.rs:927  (`fn qsa_q_prep_rot_d`, body 930-968)
// Duplicated, not modified: the `#[kernel]` originals stay untouched.
//
// Host call sites (the decode/K8V4 path, one `tstage` closure, in this order):
//   crates/engine/src/native_engine.rs:8754  f_k_stage_d
//   crates/engine/src/native_engine.rs:8758  f_kv_pack_d
//   crates/engine/src/native_engine.rs:8762  f_q_prep_rot_d
// inside `attn_stages` (fn at :8656), `if model.kv8` block :8733-8767, which is
// reached only for `is_qsa = (l+1)%4 == 0` (:8670) with
// `q_idx = (l+1)/4 - 1` (:8721); kv_pos = model.mega.kv_pos (:8747), the
// per-layer byte-cache slices are at :8748-8751, kst = d_kstage[0..512]
// (:8752), dpos = d_tokpos[1..2] (:8753).
// The same trio is launched again by the MTP replay at :9422/:9425/:9429 and
// :9597-9600 (kstage = mb.d_mtp_kc there). qsa_step is the serial twin and
// launches the *batch* twins of the same math, so this stage gates against the
// :8754-8765 decode form, which is the one the fused step replaces.
// (native_engine.rs is under concurrent edit: the numbers above were true at
// the time of this audit; the anchors are the function name and the call text.)
// The f32-cache twins of these three kernels (the `else` arm at :8773) are
// unported, exactly as for S_ATTN_PART/S_ATTN_MERGE; `build_fused` refuses to
// boot AKS_FUSED unless `model.kv8 && env_qsa_kv()` (native_engine.rs:8040),
// so the fused program can only ever run this arm.
//
// ARG PLAN (slot -> host expression that produces the value), slots start at
// 768 (12 * 64):
//   768  A_QN   -> device u64[12]: d_q_norm[i].device_ptr(), i = 0..11
//                  (f32 [256]; host builds the per-QSA-layer table once)
//   769  A_KN   -> device u64[12]: d_k_norm[i].device_ptr()   (f32 [256])
//   770  A_KV   -> model.d_kv.device_ptr()          (f32 [512], `kv`)
//   771  A_KST  -> model.d_kstage.device_ptr()      (f32 [512] = :8752 slice(0..512))
//   772  A_VV   -> model.d_vv.device_ptr()          (f32 [512], `vstage`)
//   773  A_QF   -> model.d_qfull.device_ptr()       (f32 [12288], `qfull`)
//   774  A_QOUT -> model.d_qnormed.device_ptr()     (f32 [12288], `out_q`)
//   775  A_DPOS -> model.d_tokpos.device_ptr() + 4 bytes  (= :8753 slice(1..2),
//                  the host slice already carries the offset; i32, *dpos)
//   776  A_KC   -> device u64[12]: d_kcode.device_ptr()  + i*kv_pos*512 bytes
//   777  A_KS   -> device u64[12]: d_kscale.device_ptr() + i*kv_pos*4   bytes
//   778  A_VC   -> device u64[12]: d_vcode.device_ptr()  + i*kv_pos*256 bytes
//   779  A_VS   -> device u64[12]: d_vscale.device_ptr() + i*kv_pos*32  bytes
//                  (the strides are exactly :8748-8751 with kv_pos = mega.kv_pos)
//   780  A_NKV  -> 2u64        (host `2i32`: :8756 / :8760)
//   781  A_NH   -> 24u64       (host `24i32`: :8764)
// `l` selects the q_idx entry of the A_QN/A_KN/A_KC/A_KS/A_VC/A_VS tables; the
// remaining operands are layer-invariant (single decode row).
//
// GRID/BLOCK/SH_F32 per kernel (each replayed as virtual CTAs, vb starts at
// cx.bx and steps FUSED_CTAS = 376):
//   1. k_stage_d   : GRID (2,1) BLOCK 256 -- all 256 threads, cx.sync_n(256)
//   2. kv_pack_d   : GRID (2,1) BLOCK  32 -- work regions under `tid < 32`
//                    (warp 0 only, exactly the original's one warp per KV head),
//                    barriers at cx.sync_n(256): see the BARRIERS note. The
//                    brief's `sync_n(32)` recipe is NOT usable in this interval.
//   3. q_prep_rot_d: GRID (24,1) BLOCK 256 -- all 256 threads, cx.sync_n(256)
//   SH_F32 = 256: the originals' `SharedArray<f32, 256>` (RED for kernels 1/3,
//   ROT for kernel 2) all stand at arena offsets 0..256, so the three kernels
//   must be mutually EXCLUDED in time, not merely separated by their own
//   internal barriers: kernel 2's replay ends with a whole-CTA barrier before
//   kernel 3's first shared write, and kernel 1's ends with one (plus the
//   inserted one below) before kernel 2's first ROT write.
//   BLOCK above is the stage envelope (kernel 3, the widest grid); the per-kernel
//   constants GK/GP/GQ below are what the replays use.
//
// BARRIERS (the only deviation, and it carries no arithmetic):
//   * ONE cx.sync_n(256) is inserted between the k_stage_d replay and the
//     kv_pack_d replay. The originals were two launches, so the staging row
//     d_kstage written by kernel 1 was globally visible to kernel 2. With
//     nv = 2 < 376 every row is produced and consumed by the SAME physical CTA
//     (row h <-> fused CTA h), but by different warps (k_stage: all 256 write
//     dst; kv_pack: warp 0 reads it), so the launch boundary must be replaced by
//     a block barrier + fence. This is the "inter-launch dependency" case; no
//     cross-CTA traffic exists (no CTA reads another CTA's row).
//   * kv_pack_d's two barriers per pass are 256-count and reached by all 256
//     threads, with the pack work itself gated to warp 0. Two things are wrong
//     with gating the whole replay (`if cx.tid < 32`) and keeping sync_n(32):
//     (a) red and rot are the SAME arena words (0..256), so warps 1..7, which
//     had run ahead into kernel 3, write RED[tid >> 5] = words 1..7 while warp 0
//     is still reading and writing ROT at those words -- the quantised K/V bytes
//     and d_qnormed would both be garbage, in a way no oracle on the standalone
//     kernels can show; (b) the interval would then carry a 32-count and a
//     256-count arrival on named barrier 0 at the same time, whose combination
//     PTX does not define. A whole-CTA barrier rendezvouses the same two memory
//     regions as the original's warp-only one (it is strictly stronger, and the
//     other warps touch nothing in this region), so every value is unchanged.
//   * No barrier is needed between kv_pack_d and q_prep_rot_d beyond the one
//     that ends kernel 2's last pass: q_prep reads only d_qfull/dpos and writes
//     d_qnormed, all disjoint from kv_pack's byte cache, so the original had no
//     dependency there; the arena handover is what the final pass barrier gives.
//     No trailing barrier either; the stage boundary that follows (stage_sync)
//     orders d_qnormed for S_ATTN_PART.
//   * Lead-level note, still open and NOT fixable here: a single-kernel stage of
//     BLOCK 128 (S_QSA_Q, S_QSA_KV) keeps the brief's `if cx.tid >= 128 return`
//     + sync_n(128) form. That is safe only because the idle warps leave the
//     stage and park on stage_sync's `bar.sync 2`, a different barrier id, and
//     because those stages own no shared window another stage's warps enter.
//     Any future stage that mixes widths inside one interval must follow this
//     file's rule: one whole-CTA barrier set per interval.
//
// Coordinate-only otherwise: blockIdx_x -> ox, threadIdx_x -> cx.tid, the static
// RED/ROT -> cx.sh_f32(0), `n_kv`/`n_heads` from the args blob, sync_threads()
// -> cx.sync_n(256). Loop forms are kept verbatim (`while` in
// k_stage/q_prep, the unrolled `for r in 0..8` / `for j in 0..8` / `for pass in
// 0..2` in kv_pack), so the H256 register state stays in registers. All
// arithmetic, reduction trees (the 128..1 shared tree of kernel 1, the warp
// shuffle + `for w in 0..8` sequential sum of kernel 3, the 16..1 scale shuffle
// of kernel 2) and memory order are the originals'.
//
// K15 WIDTH/DEPTH CENSUS (global accesses of the three replays, B/lane as the
// source builds them; the K15 edits are marked W=width, D=depth):
//   k_stage_d     *dpos 4 B (uniform) | src[tid] 4 B (D: hoisted above the RMS
//                 tree AND cached, the tail pass no longer reloads it) | kn[tid]
//                 4 B (D: hoisted) | dst[tid] one STG.32 (one element per lane;
//                 nothing to fuse) | RoPE pair 8 B r + 8 B w (W: was 4+4 / 4+4)
//   kv_pack_d     src[lane+32r] x8 - stride 32 f32. Each instruction is 32 lanes
//                 x 4 B CONTIGUOUS (128 B/request, already fully coalesced), but
//                 one lane's 8 values sit 128 B apart, so widening them merges
//                 nothing and re-owning them breaks the H256 butterfly => refused
//                 under rule 10. | rot: LDS/STS only, no DRAM | kc STG.U64 x1
//                 (W: was 8 x STG.U8) | vc STG.U32 x1 (W: was 4 x STG.U8) | ks,
//                 vs: STG.U8, 2 and 16 writers per warp - no adjacent pair to
//                 merge, not widenable.
//   q_prep_rot_d  as k_stage_d (src/qn 4 B hoisted+cached, RoPE 8 B) plus the
//                 H256 stage on dst[lane+32r]: 8 x 4 B r + 8 x 4 B w, contiguous
//                 per request, same structural gather as kv_pack's.
//   NOT deepenable: the three `vb` replay loops. FUSED_CTAS = 376 > GK = GP = 2
//   and > GQ = 24, so `vb = cx.bx; while vb < G { ..; vb += 376 }` executes 0 or
//   1 times: this stage has NO sequential replay depth to buy, and only CTAs
//   bx < 24 do kernel-3 work (bx < 2 does kernels 1 and 2).
//   SEQUENTIAL-PATH DISCIPLINE (the "fragile" of RFIT2:89): every hoist stays
//   inside ONE body - nothing live in body 1 is carried into body 2 or 3. The
//   naive ~110 estimate is exactly what cross-body co-residence costs, and with
//   the 32 B frame already booked that is the path that blows the 128 cap.
use super::fused::{Ctx, FUSED_CTAS};
use super::*;

/// All three replays run with the full fused CTA: kernel 2's pack work is
/// warp 0 only, but its barriers are whole-CTA (see the BARRIERS note).
pub const BLOCK: usize = 256;

const BASE: usize = super::fused::S_QSA_PREP as usize * super::fused::ARG_STRIDE;
const A_QN: usize = BASE + 0;
const A_KN: usize = BASE + 1;
const A_KV: usize = BASE + 2;
const A_KST: usize = BASE + 3;
const A_VV: usize = BASE + 4;
const A_QF: usize = BASE + 5;
const A_QOUT: usize = BASE + 6;
const A_DPOS: usize = BASE + 7;
const A_KC: usize = BASE + 8;
const A_KS: usize = BASE + 9;
const A_VC: usize = BASE + 10;
const A_VS: usize = BASE + 11;
const A_NKV: usize = BASE + 12;
const A_NH: usize = BASE + 13;
const A_CSLOT: usize = BASE + 14;
const A_PAGETBL: usize = BASE + 15;
const A_MAX_PAGES: usize = BASE + 16;
const A_AGENTS: usize = BASE + 17;
const _: () = assert!(A_AGENTS < BASE + super::fused::ARG_STRIDE);

/// Kernel 1 grid: cfg1((2,1,1),(256,1,1)) at native_engine.rs:8757.
const GK: usize = 2;
/// Kernel 2 grid: cfg1((2,1,1),(32,1,1)) at native_engine.rs:8761.
const GP: usize = 2;
/// Kernel 3 grid: cfg1((24,1,1),(256,1,1)) at native_engine.rs:8765.
const GQ: usize = 24;

/// Exact 64-bit inverse frequencies for QSA RoPE (`theta = 10_000_000.0`,
/// `n_rot = 64`, 32 interleaved pairs). Eliminates runtime `__nv_powf` and
/// `f32` angle truncation up to `pos = 1_000_000`.
const QSA_ROPE_INV_FREQ_F64: [f64; 32] = [
    1.00000000000000000e+00_f64,
    6.04296390238132863e-01_f64,
    3.65174127254837722e-01_f64,
    2.20673406908458991e-01_f64,
    1.33352143216332403e-01_f64,
    8.05842187761481865e-02_f64,
    4.86967525165863113e-02_f64,
    2.94272717620928173e-02_f64,
    1.77827941003892293e-02_f64,
    1.07460782832131743e-02_f64,
    6.49381631576211298e-03_f64,
    3.92418975848453627e-03_f64,
    2.37137370566165538e-03_f64,
    1.43301257023696268e-03_f64,
    8.65964323360065387e-04_f64,
    5.23299114681494734e-04_f64,
    3.16227766016837939e-04_f64,
    1.91095297497044048e-04_f64,
    1.15478198468945822e-04_f64,
    6.97830584859866353e-05_f64,
    4.21696503428582224e-05_f64,
    2.54829674797934641e-05_f64,
    1.53992652605949185e-05_f64,
    9.30572040929699043e-06_f64,
    5.62341325190349121e-06_f64,
    3.39820832894255927e-06_f64,
    2.05352502645714607e-06_f64,
    1.24093776075171953e-06_f64,
    7.49894209332455848e-07_f64,
    4.53158363760081793e-07_f64,
    2.73841963426436139e-07_f64,
    1.65481709994318135e-07_f64,
];

/// Computes `(sin(pos * inv_freq[i]), cos(pos * inv_freq[i]))` in registers
/// using `f64` Cody-Waite `2*pi` range reduction into `[-pi, pi]` followed by
/// PTX `cos.approx.f32` / `sin.approx.f32` (zero Payne-Hanek `.local` spills).
#[inline(always)]
pub(crate) unsafe fn qsa_rope_sincos(i: usize, pos: usize) -> (f32, f32) {
    const INV_2PI_F64: f64 = 1.59154943091895346e-01_f64;
    // 0x401921fb54000000: top 29 bits of 2*pi; k * TWO_PI_HI_F64 is exact in f64 for |k| < 2^24.
    const TWO_PI_HI_F64: f64 = 6.283185303211212_f64;
    const TWO_PI_LO_F64: f64 = 3.96837431872216170e-09_f64;
    let ang = (pos as f64) * QSA_ROPE_INV_FREQ_F64[i & 31];
    let cycles = ang * INV_2PI_F64;
    let k: f64;
    ptx_asm!("cvt.rni.f64.f64 %0, %1;", out("=d") k, in("d") cycles);
    let red = ((ang - k * TWO_PI_HI_F64) - k * TWO_PI_LO_F64) as f32;
    let c: f32;
    let s: f32;
    ptx_asm!(
        "cos.approx.f32 %0, %2; sin.approx.f32 %1, %2;",
        out("=f") c,
        out("=f") s,
        in("f") red
    );
    (s, c)
}

/// Resolves logical `(si, logical_pos)` into a 64-bit physical position index
/// within a layer KV window:
/// - `pagetbl.is_null()`: segmented fallback `si * cslot + logical_pos`
/// - `!pagetbl.is_null()`: paged `pagetbl[si * max_pages + (logical_pos >> 9)] * 512 + (logical_pos & 511)`
#[inline(always)]
unsafe fn kv_phys_pos(
    si: usize,
    logical_pos: usize,
    cslot: usize,
    pagetbl: *const u32,
    max_pages: usize,
) -> usize {
    if pagetbl.is_null() {
        si * cslot + logical_pos
    } else {
        let lpage = logical_pos >> 9;
        let off = logical_pos & 511;
        let ppage = *pagetbl.add(si * max_pages + lpage);
        if ppage == u32::MAX {
            ptx_asm!("trap;");
        }
        (ppage as usize) * 512 + off
    }
}

#[inline(always)]
unsafe fn arg_ptr<T>(args_u: u64, slot: usize) -> *mut T {
    arg_u64(args_u, slot) as *mut T
}

#[inline(always)]
unsafe fn ap_row<T>(args_u: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    (arg_u64(args_u, slot) + row as u64 * stride_bytes) as *mut T
}

/// Body from rustgpu/src/kernels/qsa_kv.rs (`qsa_k_stage_d`), using register-only
/// `qsa_rope_sincos` (f64 Cody-Waite + PTX sin/cos.approx) to eliminate the 28 B
/// `[7 x i32]` Payne-Hanek `.local` spill and preserve 1M-context phase accuracy;
/// only the coordinates are parameters: blockIdx_x -> `h`, threadIdx_x -> `tid_u`,
/// the static RED -> the CTA arena `cx.sh_f32(0)`, sync_threads() -> cx.sync_n(256).
#[inline(always)]
unsafe fn k_stage_d(
    kv: *const f32,
    kn: *const f32,
    kout: *mut f32,
    dpos: *const i32,
    n_kv: i32,
    h: usize,
    tid_u: u32,
    cx: &Ctx,
) {
    if (h as i32) >= n_kv {
        return;
    }
    k_stage_d_pos(kv, kn, kout, *dpos, n_kv, h, tid_u, cx);
}

#[inline(always)]
unsafe fn k_stage_d_pos(
    kv: *const f32,
    kn: *const f32,
    kout: *mut f32,
    raw_pos: i32,
    n_kv: i32,
    h: usize,
    mut tid_u: u32,
    cx: &Ctx,
) {
    if (h as i32) >= n_kv {
        return;
    }
    if raw_pos < 0 {
        return;
    }
    // `pos` here is a RoPE ANGLE INPUT, not a cache index: its only use is
    // `qsa_rope_sincos(i, pos)` in the rotation below (the row it addresses is
    // the 512-float staging row `dst = kout.add(h * 256)`, position-independent).
    // It must stay ABSOLUTE -- wrapping it would rotate every key past the
    // window by the wrong angle while the byte layout below stayed put, and the
    // parity anchor `qsa_kv.rs` does not wrap it either. See the note on
    // `pos` in `kv_pack_d` for the ring/overflow question.
    let mut pos_u = raw_pos as u32;
    let tid = tid_u as usize;
    let src = kv.add(h * 256);
    let mut dst_u = kout.add(h * 256) as u64;
    // ---- K15 L-DEPTH: hoist both cold global reads above the RMS tree --------
    // BLOCK == 256 == the row width, so the original's
    // `let mut d = tid; while d < 256 { ...; d += 256 }` is EXACTLY ONE TRIP for
    // every tid < BLOCK, and both passes touch element `tid` only. Hoisting here
    // (a) puts 2 x 4 B/lane in flight across the 9-barrier tree (1 + 8 sync_n),
    // a window in which this CTA's LSU was otherwise idle, and takes two cold
    // loads off the critical tail, and (b) removes the second pass's reload of
    // `*src.add(tid)` from the SAME address: this stage's only global writes are
    // kst / kc / ks / vc / vs / qnormed, `kv` and `kn` are read-only here, and no
    // other CTA of this stage writes them, so the hoisted word is bit-for-bit the
    // word the reload returned. `0.0f32 + x * x` keeps the original's first
    // addend literally; a square is never -0.0, so ss is unchanged. Cost: 2 f32
    // live across the tree, inside ONE body only (no cross-body co-residence -
    // that is the naive ~110 path this stage must not create).
    let x = *src.add(tid);
    let knv = *kn.add(tid);
    let red = cx.sh_f32(0);
    let ss = 0.0f32 + x * x;
    *red.add(tid) = ss;
    cx.sync_n(256);
    let mut st = 128u32;
    while st > 0 {
        if tid_u < st {
            *red.add(tid) = *red.add(tid) + *red.add(tid + st as usize);
        }
        cx.sync_n(256);
        st >>= 1;
    }
    let sc = 1.0 / (*red.add(0) / 256.0 + 1e-6).sqrt();
    *(dst_u as *mut f32).add(tid) = x * sc * (knv + 1.0);
    cx.sync_n(256);
    ptx_asm!(
        "",
        inout("+l") dst_u,
        inout("+r") pos_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if tid_u < 32 {
        let i = tid_u as usize;
        let (s2, c2) = qsa_rope_sincos(i, pos_u as usize);
        // ---- NeoX split-half RoPE (i, i + 32): 2 x 128 B contiguous warp reads + writes ----
        let dst = dst_u as *mut f32;
        let u = *dst.add(i);
        let v = *dst.add(i + 32);
        *dst.add(i) = u * c2 - v * s2;
        *dst.add(i + 32) = v * c2 + u * s2;
    }
}

#[inline(always)]
fn enc_e4m3_byte(val: f32, inv: f32) -> u8 {
    let x = val * inv;
    let mut b = enc_e4m3(x.abs());
    if x < 0.0 {
        b |= 0x80;
    }
    b
}

/// Pass 0 (K) warp-0 quantization from `rot[0..256]` (arena offset 0) into
/// packed 8x FP8 E4M3 codes (`u64`) and UE8M0 scale (`u8`), without holding
/// destination global pointers live across `hadamard256_sh` or the shuffle tree.
#[inline(always)]
pub(crate) unsafe fn kv_pack_k_encode(rot: *const f32, lane: u32) -> (u64, u8) {
    // FP8 E4M3, one UE8M0 scale per 128 dims (lanes 0..15, 16..31).
    // ---- P13 RE-INDEX (shared re-read): 16 LDS.32 -> 8 LDS.32 ----
    // The max loop and the code loop below read the SAME eight shared words
    // `rot[lane*8 .. lane*8+8]`, twelve instructions apart. Holding them once
    // in registers removes the second eight.
    let base = (lane as usize) * 8;
    let r0 = *rot.add(base + 0);
    let r1 = *rot.add(base + 1);
    let r2 = *rot.add(base + 2);
    let r3 = *rot.add(base + 3);
    let r4 = *rot.add(base + 4);
    let r5 = *rot.add(base + 5);
    let r6 = *rot.add(base + 6);
    let r7 = *rot.add(base + 7);
    let mut local = 0.0f32;
    local = local.max(r0.abs());
    local = local.max(r1.abs());
    local = local.max(r2.abs());
    local = local.max(r3.abs());
    local = local.max(r4.abs());
    local = local.max(r5.abs());
    local = local.max(r6.abs());
    local = local.max(r7.abs());
    let mut mx = local;
    let mut mask = 1u32;
    while mask < 16 {
        let peer = warp::shuffle_xor_f32(mx, mask);
        mx = mx.max(peer);
        mask <<= 1;
    }
    let (scale_code, inv) = e8m0_for(mx);
    let mut kw = enc_e4m3_byte(r0, inv) as u64;
    kw |= (enc_e4m3_byte(r1, inv) as u64) << 8;
    kw |= (enc_e4m3_byte(r2, inv) as u64) << 16;
    kw |= (enc_e4m3_byte(r3, inv) as u64) << 24;
    kw |= (enc_e4m3_byte(r4, inv) as u64) << 32;
    kw |= (enc_e4m3_byte(r5, inv) as u64) << 40;
    kw |= (enc_e4m3_byte(r6, inv) as u64) << 48;
    kw |= (enc_e4m3_byte(r7, inv) as u64) << 56;
    (kw, scale_code)
}

/// Pass 1 (V) warp-0 quantization from `rot[0..256]` (arena offset 0) into
/// packed 8x NVFP4 nibbles (`u32`) and E4M3 G16 scale (`u8`), without holding
/// destination global pointers live across `hadamard256_sh` or the shuffle.
#[inline(always)]
pub(crate) unsafe fn kv_pack_v_encode(rot: *const f32, lane: u32) -> (u32, u8) {
    let base = (lane as usize) * 8;
    let r0 = *rot.add(base + 0);
    let r1 = *rot.add(base + 1);
    let r2 = *rot.add(base + 2);
    let r3 = *rot.add(base + 3);
    let r4 = *rot.add(base + 4);
    let r5 = *rot.add(base + 5);
    let r6 = *rot.add(base + 6);
    let r7 = *rot.add(base + 7);
    let mut local = 0.0f32;
    local = local.max(r0.abs());
    local = local.max(r1.abs());
    local = local.max(r2.abs());
    local = local.max(r3.abs());
    local = local.max(r4.abs());
    local = local.max(r5.abs());
    local = local.max(r6.abs());
    local = local.max(r7.abs());
    let mx = local.max(warp::shuffle_xor_f32(local, 1));
    let sd = if mx == 0.0 { 0.5 } else { mx / 6.0 };
    let sb = enc_e4m3(sd);
    let sf = e4m3_to_f32(sb);
    let mut vw = (q_e2m1_dev(r0 / sf) | (q_e2m1_dev(r1 / sf) << 4)) as u32;
    vw |= ((q_e2m1_dev(r2 / sf) | (q_e2m1_dev(r3 / sf) << 4)) as u32) << 8;
    vw |= ((q_e2m1_dev(r4 / sf) | (q_e2m1_dev(r5 / sf) << 4)) as u32) << 16;
    vw |= ((q_e2m1_dev(r6 / sf) | (q_e2m1_dev(r7 / sf) << 4)) as u32) << 24;
    (vw, sb)
}

/// Body from rustgpu/src/kernels/qsa_kv.rs (`qsa_q_prep_rot_d`), using
/// register-only `qsa_rope_sincos` (f64 Cody-Waite + PTX sin/cos.approx) to
/// eliminate the 28 B `[7 x i32]` Payne-Hanek `.local` spill and preserve
/// 1M-context phase accuracy; only the coordinates are parameters:
/// blockIdx_x -> `h`, threadIdx_x -> `tid_u`, the static RED -> the CTA arena
/// `cx.sh_f32(0)`, sync_threads() -> cx.sync_n(256).
#[inline(always)]
unsafe fn q_prep_rot_d(
    qfull: *const f32,
    qn: *const f32,
    out_q: *mut f32,
    dpos: *const i32,
    n_heads: i32,
    h: usize,
    mut tid_u: u32,
    cx: &Ctx,
) {
    if (h as i32) >= n_heads {
        return;
    }
    let mut pos_u = (*dpos).max(0) as u32;
    let tid = tid_u as usize;
    let src = qfull.add(h * 512);
    let mut dst_u = out_q.add(h * 256) as u64;
    // ---- K15 L-DEPTH: same hoist as k_stage_d (see the note there) -----------
    // One trip per loop (BLOCK == 256 == the row width, d starts at tid < 256),
    // so element `tid` is the only element either pass touches. Both cold reads
    // now issue before the 5-shuffle butterfly, the red store and the 8 shared
    // loads of the head-sum, i.e. they overlap the reduce instead of trailing it,
    // and the second pass no longer reloads `*src.add(tid)` - `qfull` and `qn`
    // are read-only for this stage, whose only global writes are kst/kc/ks/vc/vs/
    // qnormed. `0.0f32 + x * x` keeps the original first addend literally.
    let x = *src.add(tid);
    let qnv = *qn.add(tid);
    let mut ss = 0.0f32 + x * x;
    let mut off = 16u32;
    while off > 0 {
        ss += warp::shuffle_xor_f32(ss, off);
        off >>= 1;
    }
    let red = cx.sh_f32(0);
    if (tid_u & 31) == 0 {
        *red.add((tid_u >> 5) as usize) = ss;
    }
    cx.sync_n(256);
    let mut tot = 0.0f32;
    let mut w = 0u32;
    while w < 8 {
        tot += *red.add(w as usize);
        w += 1;
    }
    let sc = 1.0 / (tot / 256.0 + 1e-6).sqrt();
    *(dst_u as *mut f32).add(tid) = x * sc * (qnv + 1.0);
    cx.sync_n(256);
    ptx_asm!(
        "",
        inout("+l") dst_u,
        inout("+r") pos_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if tid_u < 32 {
        let i = tid_u as usize;
        let (s2, c2) = qsa_rope_sincos(i, pos_u as usize);
        // ---- NeoX split-half RoPE (i, i + 32): 2 x 128 B contiguous warp reads + writes ----
        let dst = dst_u as *mut f32;
        let u = *dst.add(i);
        let v = *dst.add(i + 32);
        *dst.add(i) = u * c2 - v * s2;
        *dst.add(i + 32) = v * c2 + u * s2;
    }
    cx.sync_n(256);
    ptx_asm!(
        "",
        inout("+l") dst_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if tid_u < 32 {
        let dst = dst_u as *mut f32;
        super::fused_st_attn_merge::hadamard256_sh(dst, dst, tid_u as usize);
    }
}

/// L3-A3: 1-warp-per-head register-only `q_prep_rot_d` (`8` warps/CTA = `8` concurrent
/// `(tok, head)` jobs, `0` CTA barriers, `0 B` SMEM, `0` global RMW on `out_q`).
///
/// Strict `0`-ULP parity vs `q_prep_rot_d`:
/// - Lane `l in 0..32` owns `src[r * 32 + l]` (`r in 0..8`) — the exact 32-element block
///   owned by warp `r` in `q_prep_rot_d`, reducing each `s_r` via `shuffle_xor_f32`
///   (`16, 8, 4, 2, 1`) and summing `s0..s7` sequentially for bit-identical `8x32` RMSNorm.
/// - NeoX `(i, i + 32)` RoPE operates directly on `(v0, v1)` in registers.
/// - Normalized Sylvester H256 matches `hadamard256_sh` instruction-for-instruction in registers.
#[inline(always)]
unsafe fn q_prep_rot_warp(
    src: *const f32,
    qn: *const f32,
    dst: *mut f32,
    dpos: *const i32,
    lane_u: u32,
) {
    q_prep_rot_warp_pos(src, qn, dst, (*dpos).max(0) as u32, lane_u);
}

#[inline(always)]
unsafe fn q_prep_rot_warp_pos(
    src: *const f32,
    qn: *const f32,
    dst: *mut f32,
    pos_u: u32,
    lane_u: u32,
) {
    let lane = lane_u as usize;
    let x0 = *src.add(lane);
    let x1 = *src.add(lane + 32);
    let x2 = *src.add(lane + 64);
    let x3 = *src.add(lane + 96);
    let x4 = *src.add(lane + 128);
    let x5 = *src.add(lane + 160);
    let x6 = *src.add(lane + 192);
    let x7 = *src.add(lane + 224);

    let mut s0 = 0.0f32 + x0 * x0;
    let mut s1 = 0.0f32 + x1 * x1;
    let mut s2 = 0.0f32 + x2 * x2;
    let mut s3 = 0.0f32 + x3 * x3;
    let mut s4 = 0.0f32 + x4 * x4;
    let mut s5 = 0.0f32 + x5 * x5;
    let mut s6 = 0.0f32 + x6 * x6;
    let mut s7 = 0.0f32 + x7 * x7;
    let mut off = 16u32;
    while off > 0 {
        s0 += warp::shuffle_xor_f32(s0, off);
        s1 += warp::shuffle_xor_f32(s1, off);
        s2 += warp::shuffle_xor_f32(s2, off);
        s3 += warp::shuffle_xor_f32(s3, off);
        s4 += warp::shuffle_xor_f32(s4, off);
        s5 += warp::shuffle_xor_f32(s5, off);
        s6 += warp::shuffle_xor_f32(s6, off);
        s7 += warp::shuffle_xor_f32(s7, off);
        off >>= 1;
    }
    let mut tot = 0.0f32;
    tot += s0;
    tot += s1;
    tot += s2;
    tot += s3;
    tot += s4;
    tot += s5;
    tot += s6;
    tot += s7;
    let sc = 1.0 / (tot / 256.0 + 1e-6).sqrt();

    let mut v0 = x0 * sc * (*qn.add(lane) + 1.0);
    let mut v1 = x1 * sc * (*qn.add(lane + 32) + 1.0);
    let mut v2 = x2 * sc * (*qn.add(lane + 64) + 1.0);
    let mut v3 = x3 * sc * (*qn.add(lane + 96) + 1.0);
    let mut v4 = x4 * sc * (*qn.add(lane + 128) + 1.0);
    let mut v5 = x5 * sc * (*qn.add(lane + 160) + 1.0);
    let mut v6 = x6 * sc * (*qn.add(lane + 192) + 1.0);
    let mut v7 = x7 * sc * (*qn.add(lane + 224) + 1.0);

    // NeoX split-half RoPE `(i, i + 32)` directly on `(v0, v1)`.
    let (sin_v, cos_v) = qsa_rope_sincos(lane, pos_u as usize);
    let u = v0;
    let v = v1;
    v0 = u * cos_v - v * sin_v;
    v1 = v * cos_v + u * sin_v;

    // Normalized Sylvester H256 directly in registers (bit-identical to `hadamard256_sh`).
    let mut stride = 1u32;
    while stride <= 16 {
        let pos = (lane_u & stride) == 0;
        let p0 = warp::shuffle_xor_f32(v0, stride);
        v0 = if pos { v0 + p0 } else { p0 - v0 };
        let p1 = warp::shuffle_xor_f32(v1, stride);
        v1 = if pos { v1 + p1 } else { p1 - v1 };
        let p2 = warp::shuffle_xor_f32(v2, stride);
        v2 = if pos { v2 + p2 } else { p2 - v2 };
        let p3 = warp::shuffle_xor_f32(v3, stride);
        v3 = if pos { v3 + p3 } else { p3 - v3 };
        let p4 = warp::shuffle_xor_f32(v4, stride);
        v4 = if pos { v4 + p4 } else { p4 - v4 };
        let p5 = warp::shuffle_xor_f32(v5, stride);
        v5 = if pos { v5 + p5 } else { p5 - v5 };
        let p6 = warp::shuffle_xor_f32(v6, stride);
        v6 = if pos { v6 + p6 } else { p6 - v6 };
        let p7 = warp::shuffle_xor_f32(v7, stride);
        v7 = if pos { v7 + p7 } else { p7 - v7 };
        stride <<= 1;
    }

    let (a0, a1) = (v0 + v1, v0 - v1);
    let (a2, a3) = (v2 + v3, v2 - v3);
    let (a4, a5) = (v4 + v5, v4 - v5);
    let (a6, a7) = (v6 + v7, v6 - v7);

    let (b0, b2) = (a0 + a2, a0 - a2);
    let (b1, b3) = (a1 + a3, a1 - a3);
    let (b4, b6) = (a4 + a6, a4 - a6);
    let (b5, b7) = (a5 + a7, a5 - a7);

    *dst.add(lane) = (b0 + b4) * 0.0625;
    *dst.add(lane + 32) = (b1 + b5) * 0.0625;
    *dst.add(lane + 64) = (b2 + b6) * 0.0625;
    *dst.add(lane + 96) = (b3 + b7) * 0.0625;
    *dst.add(lane + 128) = (b0 - b4) * 0.0625;
    *dst.add(lane + 160) = (b1 - b5) * 0.0625;
    *dst.add(lane + 192) = (b2 - b6) * 0.0625;
    *dst.add(lane + 224) = (b3 - b7) * 0.0625;
}

/// Stage-3 F3: 1-warp register-only Q RMSNorm + NeoX `(lane, lane + 32)` RoPE +
/// Normalized Sylvester H256 writing directly into `attn_part`'s bank-conflict-free
/// swizzled `qsm_head[256]` SMEM tile (`0`-ULP vs `q_prep_rot_d`, `0` CTA barriers,
/// `0` global `d_qnormed` R/W).
#[inline(always)]
pub(crate) unsafe fn q_prep_to_qsm_warp(
    src: *const f32,
    qn: *const f32,
    qsm_head: *mut f32,
    pos_u: u32,
    lane_u: u32,
) {
    let lane = lane_u as usize;
    let x0 = *src.add(lane);
    let x1 = *src.add(lane + 32);
    let x2 = *src.add(lane + 64);
    let x3 = *src.add(lane + 96);
    let x4 = *src.add(lane + 128);
    let x5 = *src.add(lane + 160);
    let x6 = *src.add(lane + 192);
    let x7 = *src.add(lane + 224);

    let mut s0 = 0.0f32 + x0 * x0;
    let mut s1 = 0.0f32 + x1 * x1;
    let mut s2 = 0.0f32 + x2 * x2;
    let mut s3 = 0.0f32 + x3 * x3;
    let mut s4 = 0.0f32 + x4 * x4;
    let mut s5 = 0.0f32 + x5 * x5;
    let mut s6 = 0.0f32 + x6 * x6;
    let mut s7 = 0.0f32 + x7 * x7;
    let mut off = 16u32;
    while off > 0 {
        s0 += warp::shuffle_xor_f32(s0, off);
        s1 += warp::shuffle_xor_f32(s1, off);
        s2 += warp::shuffle_xor_f32(s2, off);
        s3 += warp::shuffle_xor_f32(s3, off);
        s4 += warp::shuffle_xor_f32(s4, off);
        s5 += warp::shuffle_xor_f32(s5, off);
        s6 += warp::shuffle_xor_f32(s6, off);
        s7 += warp::shuffle_xor_f32(s7, off);
        off >>= 1;
    }
    let mut tot = 0.0f32;
    tot += s0;
    tot += s1;
    tot += s2;
    tot += s3;
    tot += s4;
    tot += s5;
    tot += s6;
    tot += s7;
    let sc = 1.0 / (tot / 256.0 + 1e-6).sqrt();

    let mut v0 = x0 * sc * (*qn.add(lane) + 1.0);
    let mut v1 = x1 * sc * (*qn.add(lane + 32) + 1.0);
    let mut v2 = x2 * sc * (*qn.add(lane + 64) + 1.0);
    let mut v3 = x3 * sc * (*qn.add(lane + 96) + 1.0);
    let mut v4 = x4 * sc * (*qn.add(lane + 128) + 1.0);
    let mut v5 = x5 * sc * (*qn.add(lane + 160) + 1.0);
    let mut v6 = x6 * sc * (*qn.add(lane + 192) + 1.0);
    let mut v7 = x7 * sc * (*qn.add(lane + 224) + 1.0);

    // NeoX split-half RoPE `(i, i + 32)` directly on `(v0, v1)`.
    let (sin_v, cos_v) = qsa_rope_sincos(lane, pos_u as usize);
    let u = v0;
    let v = v1;
    v0 = u * cos_v - v * sin_v;
    v1 = v * cos_v + u * sin_v;

    // Normalized Sylvester H256 directly in registers (bit-identical to `hadamard256_sh`).
    let mut stride = 1u32;
    while stride <= 16 {
        let pos = (lane_u & stride) == 0;
        let p0 = warp::shuffle_xor_f32(v0, stride);
        v0 = if pos { v0 + p0 } else { p0 - v0 };
        let p1 = warp::shuffle_xor_f32(v1, stride);
        v1 = if pos { v1 + p1 } else { p1 - v1 };
        let p2 = warp::shuffle_xor_f32(v2, stride);
        v2 = if pos { v2 + p2 } else { p2 - v2 };
        let p3 = warp::shuffle_xor_f32(v3, stride);
        v3 = if pos { v3 + p3 } else { p3 - v3 };
        let p4 = warp::shuffle_xor_f32(v4, stride);
        v4 = if pos { v4 + p4 } else { p4 - v4 };
        let p5 = warp::shuffle_xor_f32(v5, stride);
        v5 = if pos { v5 + p5 } else { p5 - v5 };
        let p6 = warp::shuffle_xor_f32(v6, stride);
        v6 = if pos { v6 + p6 } else { p6 - v6 };
        let p7 = warp::shuffle_xor_f32(v7, stride);
        v7 = if pos { v7 + p7 } else { p7 - v7 };
        stride <<= 1;
    }

    let (a0, a1) = (v0 + v1, v0 - v1);
    let (a2, a3) = (v2 + v3, v2 - v3);
    let (a4, a5) = (v4 + v5, v4 - v5);
    let (a6, a7) = (v6 + v7, v6 - v7);

    let (b0, b2) = (a0 + a2, a0 - a2);
    let (b1, b3) = (a1 + a3, a1 - a3);
    let (b4, b6) = (a4 + a6, a4 - a6);
    let (b5, b7) = (a5 + a7, a5 - a7);

    // For `d = r * 32 + lane`: `q_r = d & 7 = lane & 7`, `q_l = d >> 3 = (r << 2) | (lane >> 3)`,
    // `q_col = q_l ^ (q_r << 2) = ((r ^ q_r) << 2) | (lane >> 3)`. Bijection on 0..31 per `r` (0 bank conflicts).
    let q_r = lane & 7;
    let q_base = q_r * 32;
    let q_lo = lane >> 3;
    *qsm_head.add(q_base + (((0 ^ q_r) << 2) | q_lo)) = (b0 + b4) * 0.0625;
    *qsm_head.add(q_base + (((1 ^ q_r) << 2) | q_lo)) = (b1 + b5) * 0.0625;
    *qsm_head.add(q_base + (((2 ^ q_r) << 2) | q_lo)) = (b2 + b6) * 0.0625;
    *qsm_head.add(q_base + (((3 ^ q_r) << 2) | q_lo)) = (b3 + b7) * 0.0625;
    *qsm_head.add(q_base + (((4 ^ q_r) << 2) | q_lo)) = (b0 - b4) * 0.0625;
    *qsm_head.add(q_base + (((5 ^ q_r) << 2) | q_lo)) = (b1 - b5) * 0.0625;
    *qsm_head.add(q_base + (((6 ^ q_r) << 2) | q_lo)) = (b2 - b6) * 0.0625;
    *qsm_head.add(q_base + (((7 ^ q_r) << 2) | q_lo)) = (b3 - b7) * 0.0625;
}

/// Stage-3 F3: 1-warp K RMSNorm (`128..1` exact tree of `k_stage_d`) +
/// NeoX `(lane, lane + 32)` RoPE + Normalized Sylvester H256 + FP8 E4M3/UE8M0 pack.
/// Always writes CTA-local `sh_kcode`/`sh_kscale` for race-free same-CTA `p == raw_pos`
/// lookup; when `write_kv` is true (unique owner `g == 0`), also persists into global
/// paged/segmented KV cache (`kc_write`, `ks_write`). Zero CTA barriers, zero `d_kstage` R/W.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn k_stage_pack_warp(
    src: *const f32,
    kn: *const f32,
    rot_k: *mut f32,
    sh_kcode: *mut u32,
    sh_kscale: *mut u32,
    kc_write: *mut u8,
    ks_write: *mut u8,
    write_kv: bool,
    pos_u: u32,
    lane_u: u32,
) {
    let lane = lane_u as usize;
    let x0 = *src.add(lane);
    let x1 = *src.add(lane + 32);
    let x2 = *src.add(lane + 64);
    let x3 = *src.add(lane + 96);
    let x4 = *src.add(lane + 128);
    let x5 = *src.add(lane + 160);
    let x6 = *src.add(lane + 192);
    let x7 = *src.add(lane + 224);

    // Exact 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1 reduction tree of `k_stage_d`:
    let s0 = (0.0f32 + x0 * x0) + (0.0f32 + x4 * x4);
    let s1 = (0.0f32 + x1 * x1) + (0.0f32 + x5 * x5);
    let s2 = (0.0f32 + x2 * x2) + (0.0f32 + x6 * x6);
    let s3 = (0.0f32 + x3 * x3) + (0.0f32 + x7 * x7);
    let t0 = s0 + s2;
    let t1 = s1 + s3;
    let mut u = t0 + t1;
    let mut st = 16u32;
    while st > 0 {
        let peer = warp::shuffle_xor_f32(u, st);
        u += peer;
        st >>= 1;
    }
    let tot = warp::shuffle_f32(u, 0);
    let sc = 1.0 / (tot / 256.0 + 1e-6).sqrt();

    let mut v0 = x0 * sc * (*kn.add(lane) + 1.0);
    let mut v1 = x1 * sc * (*kn.add(lane + 32) + 1.0);
    let mut v2 = x2 * sc * (*kn.add(lane + 64) + 1.0);
    let mut v3 = x3 * sc * (*kn.add(lane + 96) + 1.0);
    let mut v4 = x4 * sc * (*kn.add(lane + 128) + 1.0);
    let mut v5 = x5 * sc * (*kn.add(lane + 160) + 1.0);
    let mut v6 = x6 * sc * (*kn.add(lane + 192) + 1.0);
    let mut v7 = x7 * sc * (*kn.add(lane + 224) + 1.0);

    // NeoX split-half RoPE `(i, i + 32)` directly on `(v0, v1)`.
    let (sin_v, cos_v) = qsa_rope_sincos(lane, pos_u as usize);
    let ru = v0;
    let rv = v1;
    v0 = ru * cos_v - rv * sin_v;
    v1 = rv * cos_v + ru * sin_v;

    // Normalized Sylvester H256 -> warp-private `rot_k[0..256]` for 8-elem/lane transpose.
    let mut stride = 1u32;
    while stride <= 16 {
        let pos = (lane_u & stride) == 0;
        let p0 = warp::shuffle_xor_f32(v0, stride);
        v0 = if pos { v0 + p0 } else { p0 - v0 };
        let p1 = warp::shuffle_xor_f32(v1, stride);
        v1 = if pos { v1 + p1 } else { p1 - v1 };
        let p2 = warp::shuffle_xor_f32(v2, stride);
        v2 = if pos { v2 + p2 } else { p2 - v2 };
        let p3 = warp::shuffle_xor_f32(v3, stride);
        v3 = if pos { v3 + p3 } else { p3 - v3 };
        let p4 = warp::shuffle_xor_f32(v4, stride);
        v4 = if pos { v4 + p4 } else { p4 - v4 };
        let p5 = warp::shuffle_xor_f32(v5, stride);
        v5 = if pos { v5 + p5 } else { p5 - v5 };
        let p6 = warp::shuffle_xor_f32(v6, stride);
        v6 = if pos { v6 + p6 } else { p6 - v6 };
        let p7 = warp::shuffle_xor_f32(v7, stride);
        v7 = if pos { v7 + p7 } else { p7 - v7 };
        stride <<= 1;
    }

    let (a0, a1) = (v0 + v1, v0 - v1);
    let (a2, a3) = (v2 + v3, v2 - v3);
    let (a4, a5) = (v4 + v5, v4 - v5);
    let (a6, a7) = (v6 + v7, v6 - v7);

    let (b0, b2) = (a0 + a2, a0 - a2);
    let (b1, b3) = (a1 + a3, a1 - a3);
    let (b4, b6) = (a4 + a6, a4 - a6);
    let (b5, b7) = (a5 + a7, a5 - a7);

    *rot_k.add(lane) = (b0 + b4) * 0.0625;
    *rot_k.add(lane + 32) = (b1 + b5) * 0.0625;
    *rot_k.add(lane + 64) = (b2 + b6) * 0.0625;
    *rot_k.add(lane + 96) = (b3 + b7) * 0.0625;
    *rot_k.add(lane + 128) = (b0 - b4) * 0.0625;
    *rot_k.add(lane + 160) = (b1 - b5) * 0.0625;
    *rot_k.add(lane + 192) = (b2 - b6) * 0.0625;
    *rot_k.add(lane + 224) = (b3 - b7) * 0.0625;
    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));

    let (kw, scale_code) = kv_pack_k_encode(rot_k, lane_u);
    *sh_kcode.add(lane * 2) = kw as u32;
    *sh_kcode.add(lane * 2 + 1) = (kw >> 32) as u32;
    if lane_u == 0 || lane_u == 16 {
        *sh_kscale.add(lane >> 4) = scale_code as u32;
    }
    if write_kv {
        *(kc_write.add(lane * 8) as *mut u64) = kw;
        if lane_u == 0 || lane_u == 16 {
            *ks_write.add(lane >> 4) = scale_code;
        }
    }
}

/// Stage-3 F3: 1-warp V Normalized Sylvester H256 + NVFP4 E2M1/E4M3-G16 pack.
/// Always writes CTA-local `sh_vcode`/`sh_vscale` for race-free same-CTA `p == raw_pos`
/// lookup; when `write_kv` is true (unique owner `g == 0`), also persists into global
/// paged/segmented KV cache (`vc_write`, `vs_write`). Zero CTA barriers.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v_pack_warp(
    src: *const f32,
    rot_v: *mut f32,
    sh_vcode: *mut u32,
    sh_vscale: *mut u32,
    vc_write: *mut u8,
    vs_write: *mut u8,
    write_kv: bool,
    lane_u: u32,
) {
    let lane = lane_u as usize;
    super::fused_st_attn_merge::hadamard256_sh(src, rot_v, lane);
    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    let (vw, sb) = kv_pack_v_encode(rot_v, lane_u);
    *sh_vcode.add(lane) = vw;
    if (lane_u & 1) == 0 {
        *sh_vscale.add(lane >> 1) = sb as u32;
    }
    if write_kv {
        *(vc_write.add(lane * 4) as *mut u32) = vw;
        if (lane_u & 1) == 0 {
            *vs_write.add(lane >> 1) = sb;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // QSA layers only: is_qsa = (l + 1) % 4 == 0 (native_engine.rs:8670).
    if (l as usize + 1) % 4 != 0 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut q_idx_u = (l + 1) / 4 - 1;
    let mut tid_u = cx.tid as u32;
    {
        let qn_tab = arg_ptr::<u64>(args_u, A_QN) as *const u64;
        let kn_tab = arg_ptr::<u64>(args_u, A_KN) as *const u64;
        let kc_tab = arg_ptr::<u64>(args_u, A_KC) as *const u64;
        let ks_tab = arg_ptr::<u64>(args_u, A_KS) as *const u64;
        let vc_tab = arg_ptr::<u64>(args_u, A_VC) as *const u64;
        let vs_tab = arg_ptr::<u64>(args_u, A_VS) as *const u64;
        let dpos = arg_ptr::<i32>(args_u, A_DPOS) as *const i32; // points to d_tokpos[1]
        if q_idx_u >= 12
            || qn_tab.is_null()
            || kn_tab.is_null()
            || kc_tab.is_null()
            || ks_tab.is_null()
            || vc_tab.is_null()
            || vs_tab.is_null()
            || arg_u64(args_u, A_KV) == 0
            || arg_u64(args_u, A_KST) == 0
            || arg_u64(args_u, A_VV) == 0
            || arg_u64(args_u, A_QF) == 0
            || arg_u64(args_u, A_QOUT) == 0
            || dpos.is_null()
        {
            ptx_asm!("trap;");
            return;
        }
        let qi = q_idx_u as usize;
        if *qn_tab.add(qi) == 0
            || *kn_tab.add(qi) == 0
            || *kc_tab.add(qi) == 0
            || *ks_tab.add(qi) == 0
            || *vc_tab.add(qi) == 0
            || *vs_tab.add(qi) == 0
        {
            ptx_asm!("trap;");
            return;
        }
        let raw_pos = *dpos;
        let si_i32 = *dpos.add(2); // d_tokpos[3] = si
        let cslot = arg_u64(args_u, A_CSLOT) as usize;
        let pagetbl = arg_ptr::<u32>(args_u, A_PAGETBL) as *const u32;
        let max_pages = arg_u64(args_u, A_MAX_PAGES) as usize;
        let agents = arg_u64(args_u, A_AGENTS) as usize;
        if raw_pos < 0
            || si_i32 < 0
            || (si_i32 as usize) >= agents
            || (raw_pos as usize) >= cslot
            || (!pagetbl.is_null() && (max_pages == 0 || cslot > max_pages * 512))
        {
            ptx_asm!("trap;");
            return;
        }
        let _ = kv_phys_pos(si_i32 as usize, raw_pos as usize, cslot, pagetbl, max_pages);
    }

    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 1. qsa_k_stage_d: RMS(256) * (kn+1) + RoPE staging row (logical *dpos for 1M RoPE) -----------
    {
        let mut vb = cx.bx as u32;
        while vb < GK as u32 {
            let ox = (vb % GK as u32) as usize;
            let kn_tab = arg_ptr::<u64>(args_u, A_KN) as *const u64;
            let kn = *kn_tab.add(q_idx_u as usize) as *const f32;
            let kv = arg_ptr::<f32>(args_u, A_KV) as *const f32;
            let kst = arg_ptr::<f32>(args_u, A_KST);
            let dpos = arg_ptr::<i32>(args_u, A_DPOS) as *const i32;
            let n_kv = arg_u64(args_u, A_NKV) as i32;
            k_stage_d(kv, kn, kst, dpos, n_kv, ox, tid_u, cx);
            vb += FUSED_CTAS as u32;
        }
    }
    // Launch-boundary replacement: kernel 2's warp 0 reads the row kernel 1's
    // 256 threads just wrote (see the BARRIERS note in the header).
    cx.sync_n(256);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 2. kv_pack_d: H256-rotate + FP8/NVFP4 pack into resolved physical write_pos, warp 0 does the work --
    // NO `if cx.tid < 32` wrapper here: every thread of the CTA must reach the
    // two barriers per pass (they are 256-count), while the gated regions keep
    // the actual pack on warp 0, exactly as the 32-thread launch did. Warps 1..7
    // must NOT run ahead into kernel 3, which writes the same arena words the
    // pack is reading (see the BARRIERS note in the header).
    {
        let mut vb = cx.bx as u32;
        while vb < GP as u32 {
            let ox = vb % GP as u32;
            let n_kv = arg_u64(args_u, A_NKV) as i32;
            if (ox as i32) < n_kv {
                if tid_u < 32 {
                    let kst = arg_ptr::<f32>(args_u, A_KST) as *const f32;
                    let rot = cx.sh_f32(0);
                    super::fused_st_attn_merge::hadamard256_sh(
                        kst.add((ox as usize) * 256),
                        rot,
                        tid_u as usize,
                    );
                }
                cx.sync_n(256);
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") vb,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                if tid_u < 32 {
                    let (mut kw, scale_code) = kv_pack_k_encode(cx.sh_f32(0), tid_u);
                    let mut sc_u = scale_code as u32;
                    ptx_asm!(
                        "",
                        inout("+l") args_u,
                        inout("+l") kw,
                        inout("+r") sc_u,
                        inout("+r") q_idx_u,
                        inout("+r") vb,
                        inout("+r") tid_u,
                        clobber("memory"),
                    );
                    let dpos = arg_ptr::<i32>(args_u, A_DPOS) as *const i32;
                    let write_pos = kv_phys_pos(
                        (*dpos.add(2)) as usize,
                        (*dpos) as usize,
                        arg_u64(args_u, A_CSLOT) as usize,
                        arg_ptr::<u32>(args_u, A_PAGETBL) as *const u32,
                        arg_u64(args_u, A_MAX_PAGES) as usize,
                    );
                    let ox_u = (vb % GP as u32) as usize;
                    let lane_u = tid_u as usize;
                    let kc_tab = arg_ptr::<u64>(args_u, A_KC) as *const u64;
                    let ks_tab = arg_ptr::<u64>(args_u, A_KS) as *const u64;
                    let kc = *kc_tab.add(q_idx_u as usize) as *mut u8;
                    let ks = *ks_tab.add(q_idx_u as usize) as *mut u8;
                    *(kc.add(write_pos * 512 + ox_u * 256 + lane_u * 8) as *mut u64) = kw;
                    if tid_u == 0 || tid_u == 16 {
                        *ks.add(write_pos * 4 + ox_u * 2 + lane_u / 16) = sc_u as u8;
                    }
                }
                cx.sync_n(256);
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") vb,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                if tid_u < 32 {
                    let ox_u = (vb % GP as u32) as usize;
                    let vv = arg_ptr::<f32>(args_u, A_VV) as *const f32;
                    let rot = cx.sh_f32(0);
                    super::fused_st_attn_merge::hadamard256_sh(
                        vv.add(ox_u * 256),
                        rot,
                        tid_u as usize,
                    );
                }
                cx.sync_n(256);
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") vb,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                if tid_u < 32 {
                    let (mut vw, sb) = kv_pack_v_encode(cx.sh_f32(0), tid_u);
                    let mut sb_u = sb as u32;
                    ptx_asm!(
                        "",
                        inout("+l") args_u,
                        inout("+r") vw,
                        inout("+r") sb_u,
                        inout("+r") q_idx_u,
                        inout("+r") vb,
                        inout("+r") tid_u,
                        clobber("memory"),
                    );
                    let dpos = arg_ptr::<i32>(args_u, A_DPOS) as *const i32;
                    let write_pos = kv_phys_pos(
                        (*dpos.add(2)) as usize,
                        (*dpos) as usize,
                        arg_u64(args_u, A_CSLOT) as usize,
                        arg_ptr::<u32>(args_u, A_PAGETBL) as *const u32,
                        arg_u64(args_u, A_MAX_PAGES) as usize,
                    );
                    let ox_u = (vb % GP as u32) as usize;
                    let g_u = (tid_u / 2) as usize;
                    let off = ox_u * 128 + g_u * 8 + ((tid_u & 1) as usize) * 4;
                    let vc_tab = arg_ptr::<u64>(args_u, A_VC) as *const u64;
                    let vs_tab = arg_ptr::<u64>(args_u, A_VS) as *const u64;
                    let vc = *vc_tab.add(q_idx_u as usize) as *mut u8;
                    let vs = *vs_tab.add(q_idx_u as usize) as *mut u8;
                    *(vc.add(write_pos * 256 + off) as *mut u32) = vw;
                    if (tid_u & 1) == 0 {
                        *vs.add(write_pos * 32 + ox_u * 16 + g_u) = sb_u as u8;
                    }
                }
                cx.sync_n(256);
            }
            vb += FUSED_CTAS as u32;
        }
    }
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 3. qsa_q_prep_rot_d: RMS + (qn+1) + RoPE (logical *dpos for 1M RoPE) + block H256 -------------
    {
        let mut vb = cx.bx as u32;
        while vb < GQ as u32 {
            let ox = (vb % GQ as u32) as usize;
            let qn_tab = arg_ptr::<u64>(args_u, A_QN) as *const u64;
            let qn = *qn_tab.add(q_idx_u as usize) as *const f32;
            let qf = arg_ptr::<f32>(args_u, A_QF) as *const f32;
            let qo = arg_ptr::<f32>(args_u, A_QOUT);
            let dpos = arg_ptr::<i32>(args_u, A_DPOS) as *const i32;
            let n_heads = arg_u64(args_u, A_NH) as i32;
            q_prep_rot_d(qf, qn, qo, dpos, n_heads, ox, tid_u, cx);
            vb += FUSED_CTAS as u32;
        }
    }
}

// ============================================================================
// WAVE11-P1 PF12 — the w-row prefill twin: `run_pre`.
//
// Same three bodies, verbatim, replayed over (row, head) JOBS instead of over
// virtual CTAs of one row. PRE_W = 16 rows, tail masked, 0 new device bytes,
// 0 new arena words.
//
// WHAT IT WRITES (all of it already exists at PREFILL_CHUNK_MAX = 128 rows,
// native_engine.rs:4301-4350 / :4250, so the answer to BRIEF-P1 §2.3 rule 5 is
// 0 B):
//   b.kv  [128][512] f32   -> read   (:4308)      K of the chunk, 2 heads x 256
//   b.vv  [128][512] f32   -> read   (:4309)      V of the chunk
//   b.kstage [128][512] f32 -> write  (:4250)     staged K, private to this stage
//   b.qfull [128][12288] f32 -> read  (:4307)     24 heads x 512
//   b.qsa [128][6144] f32  -> write  (:4311)      24 heads x 256, the attn Q tile
//   d_kcode/d_kscale/d_vcode/d_vscale (u8 pools, :2463-2466, :4235-4238)
//     -> write, at position index (q_idx*kv_pos + si*cslot) + pos, i.e. the
//     same address the m=1 leg reaches through byte_cache_window() plus
//     fused_args_qsa.rs:758's q_idx*kv_pos rebase. For si = 0 (the shipped
//     AKS_BATCH_SIZE=1 / --agents 1 boot) the two are the identical byte.
//   d_pos_bank [128][2] i32 -> read (:4283, filled once per chunk at :17858,
//     word 2t = pos0 + t = row t's ABSOLUTE position, un-wrapped, exactly the
//     word select_pos() (:9095) copies into d_tokpos[1] for the m=1 tap). NO
//     new install is needed: the bank is already 128 rows deep and this stage
//     indexes it with stride 2.
//
// ARENA (obligation 1a, the 224-word idle pool). This leg claims NOTHING new:
// RED and ROT stay at cx.sh_f32(0), words 0..256, i.e. exactly the SH_F32 = 256
// window the m=1 leg already books, and the two legs are never live in the same
// CTA at the same time (fused_prefill is a different #[kernel] from
// fused_compose). It is deliberately GLOBAL-MEMORY-DRIVEN: the staged row is
// read back from b.kstage across the barrier rather than held in shared, and
// the packed bytes go straight to the byte pool. The tempting alternative --
// one shared tile for the whole 16-row KV pack -- is a BUILD ERROR here, not a
// trade-off: 16 x 6144 B of E4M3 codes = 98,304 B = 24,576 f32 words against
// the 224 words / 896 B idle (SH_F32 = ARENA_WIRED_MAX = 3360, BRIEF-P1 §4),
// i.e. ~110x the free pool; even the K+V byte footprint of 16 positions
// (16 x 804 B = 12,864 B = 3,216 words) does not fit. shipping either would
// require SH_F32 / ARENA_TABLE_WORDS / LEDGER_ARENA_CLAIM to move in the same
// commit, and those are fused.rs = PF01's file. Delta claimed by this row:
// ARENA_W_* 0 words, LEDGER_ARENA_CLAIM unchanged, so no ## NEEDS-PF01 on the
// arena and no 896 B/CTA build error.
//
// BARRIERS (obligation 1b, why session task #14's kv_pack barrier/arena race
// is NOT recreated). Task #14 fixed the m=1 port letting warps 1..7 run ahead
// from kernel 2 (ROT, arena 0..256) into kernel 3 (RED, the SAME arena 0..256)
// while warp 0 was still reading/writing ROT, plus a 32-count and a 256-count
// arrival on named barrier id 0 in one interval. The w-row leg keeps every
// part of that fix:
//   1. No `if cx.tid < 32` wrapper around any replay loop and no sync_n(32)
//      anywhere: every barrier is cx.sync_n(256) and is reached by all 256
//      threads of the CTA, exactly as the header's BARRIERS note requires. The
//      only sub-256 regions are the ones inside the original bodies (rot/RED
//      producers under tid < 32), which are unchanged.
//   2. One whole-CTA cx.sync_n(256) between the kernel-1 loop and the
//      kernel-2 loop -- the launch-boundary replacement -- and NO barrier
//      needed between kernel 2 and kernel 3 beyond the one that ends
//      kv_pack_d's last pass (both loops run over the same fixed job space, so
//      every CTA reaches that trailing pass barrier or exits both loops
//      together; the m=1 exclusion argument transfers verbatim).
//   3. Producer and consumer of a staged row stay in the SAME physical CTA:
//      k_stage and kv_pack enumerate the identical job map (v -> t = v / nk,
//      h = v % nk, v starting at cx.bx and stepping FUSED_CTAS), so job v is
//      written and read by one CTA and the block barrier is sufficient. There
//      is no cross-CTA traffic on b.kstage, and b.qsa / the byte pool are read
//      only after the stage boundary's grid barrier.
//   4. Every guard that can skip barriers is CTA-UNIFORM: `t < g` is a function
//      of the loop counter and of g, which every thread reads from the same
//      blob word; nk/nh/pos guards are uniform reads too. No thread can ever be
//      left at a barrier its own CTA passed -- the precise failure mode #14 was.
//   5. The job space is FIXED (np = PRE_W * nk = 32, nq = PRE_W * nh = 384) and
//      does not depend on g, so a tail-masked chunk runs the same program shape
//      as a full one (BRIEF-P1 §2.3 rule 3: masked, never skipped). Masked rows
//      take no global access at all -- in particular they never write the KV
//      byte pool, which is what would have happened if they had been allowed to
//      pack d_pos_bank's zeroed tail (pos 0) over position 0's real bytes.
//   stage_sync calls in this body: 0 (same as run()); the stage contributes one
//   boundary, the driver's, and n_bound_prefill stays a function of layers only.
//   Replay depth: CTAs 0..31 take one K job, 32..375 none; CTAs 0..7 take two Q
//   jobs, 8..375 one. Barrier counts per CTA are 10 (K) + 4 (pack) + 1 (the
//   inserted handover), or 3 (Q) / 6 (Q x2).
//
// REFUSALS (R7, never quieter). Every guard below that fires writes NaN into
// the stage's own outputs and stamps this stage's refusal word -- no silent
// zero, no silent skip, and the predicate is a spellable value, never a flag
// offering AKS_FUSED=0 (R1). The position check is the loud version of the
// m=1 `raw_pos < 0` early return: at w rows a negative or out-of-window
// position is a host bug, not a not-yet-started decode, so it refuses instead
// of skipping.
//
// WHAT run_pre DEPENDS ON and does not own:
//   * `cbase = (qsa_idx * agents + si) * cslot` (native_engine.rs:10834) is the
//     KV-slot authority per chunk and is dead on every boot today, sitting
//     below the unconditional W11C-D02 bail at :10823. This file re-derives it
//     as `q_idx * kv_pos + si_cbase` (algebraically the same number, since
//     kv_pos = cslot * agents at :15257-15262), which is exact for one session
//     per launch.
//   * W13 note (was "no producer"): the PF04 hand-off HAS landed on the host
//     side. `si_cbase`, `kv_pos` and `g` are derived live from the group tuple
//     (t0, t1, si) by `qsa_pre_operands` (crates/engine/src/fused_args_qsa.rs
//     :2190, `si_cbase: si.saturating_mul(cslot)` :2226) and installed by
//     `fill_fused_args_qsa_pre` (:2265) as words 3212/3213/3214 (:2306-2309),
//     after `QsaPrefillOperands::check` (:2150) refuses `n_rows == 0` (:2156),
//     `n_rows > PRE_W` (:2159), `kv_pos == 0` (:2165) and `si_cbase >= kv_pos`
//     (:2168). All 18 window words therefore have a producer; GUARD 1 keeps the
//     device-side arms anyway, because a fill that skipped `check` would
//     otherwise mask every store (see the `g == 0` arm).
//   * the 18 P_QSA_PREP words below are filled by `fill_fused_args_qsa_pre`
//     (the W12-D-qsa section of fused_args_qsa.rs, :2265-2315).
// ============================================================================

/// Prefill operand window: `P_QSA_PREP * ARG_STRIDE + off` (BRIEF-P1 §2.6 rule
/// 6). The decode leg's `S_QSA_PREP` band (slots 768..781) is untouched.
const PBASE: usize = super::fused::P_QSA_PREP as usize * super::fused::ARG_STRIDE;
const P_KV: usize = PBASE + 0; // b.kv f32 [128][512], read
const P_VV: usize = PBASE + 1; // b.vv f32 [128][512], read
const P_KST: usize = PBASE + 2; // b.kstage f32 [128][512], written
const P_QF: usize = PBASE + 3; // b.qfull f32 [128][12288], read
const P_QOUT: usize = PBASE + 4; // b.qsa f32 [128][6144], written (24 x 256)
const P_KNTAB: usize = PBASE + 5; // u64[12] d_k_norm[q_idx]
const P_QNTAB: usize = PBASE + 6; // u64[12] d_q_norm[q_idx]
const P_KCODE: usize = PBASE + 7; // d_kcode pool base, UNWINDOWED
const P_KSCALE: usize = PBASE + 8; // d_kscale pool base, UNWINDOWED
const P_VCODE: usize = PBASE + 9; // d_vcode pool base, UNWINDOWED
const P_VSCALE: usize = PBASE + 10; // d_vscale pool base, UNWINDOWED
const P_POSBANK: usize = PBASE + 11; // d_pos_bank i32[128][2]; word 2t = row t's pos
const P_SICBASE: usize = PBASE + 12; // si * cslot, positions (this launch's session)
const P_KVPOS: usize = PBASE + 13; // kv_pos = cslot * agents, positions per window
const P_G: usize = PBASE + 14; // real rows in the chunk, <= PRE_W
const P_NKV: usize = PBASE + 15; // 2
const P_NH: usize = PBASE + 16; // 24
const P_REFUSE: usize = PBASE + 17; // u64* this stage's refusal word
const P_SI: usize = PBASE + 18; // active session index si (0..agents)
const P_CSLOT: usize = PBASE + 19; // per-session KV window (backing_cslot)
const P_PAGETBL: usize = PBASE + 20; // u32* d_kv_page_table, 0 = segmented
const P_MAX_PAGES: usize = PBASE + 21; // u32 stride per session in d_kv_page_table
const P_AGENTS: usize = PBASE + 22; // model.agents
/// Wide-`W` QSA Lightning Indexer prep slots (`WIDE_W_ABI_CONTRACT` §2.2, `3223..=3230`).
const PP_IDX_Q_RAW: usize = PBASE + 23; // *const f32 b.idx_q_raw [W, 512] (0 = disabled)
const PP_IDX_K_RAW: usize = PBASE + 24; // *const f32 b.idx_k_raw [W, 128]
const PP_IDX_QN_TAB: usize = PBASE + 25; // *const u64 [12] qsa_index_q_norm BF16 [128]
const PP_IDX_KN_TAB: usize = PBASE + 26; // *const u64 [12] qsa_index_k_norm BF16 [128]
const PP_IDX_Q_FP8: usize = PBASE + 27; // *mut u8 b.idx_q_fp8 [W, 512] E4M3
const PP_IDX_KCACHE: usize = PBASE + 28; // *mut u8 d_idx_k_cache [12, pool_blocks, 128] E4M3
const PP_IDX_TAIL: usize = PBASE + 29; // *mut u16 d_idx_tail_state [12, agents, 3, 128] BF16
const PP_IDX_KSCALE: usize = PBASE + 30; // *mut u8 optional [12, pool_blocks] UE8M0 (0 = unit 0x7F)
const PRE_LAST: usize = PP_IDX_KSCALE;
const PRE_W_MAX: u32 = 2048;
const BATCH_MAX_ROWS: u32 = 16;
const B_ROW_META_PTR: usize = 93 * super::fused::ARG_STRIDE + 0; // 5952 (`MULTISESS_BATCH_ABI_CONTRACT` §1.2)
const PQ_X_SLOT: usize = super::fused::P_QSA_Q as usize * super::fused::ARG_STRIDE + 0; // 3072: b.cur [W, 2560]

/// Boot-invariant QSA Lightning Indexer descriptors in `S_ATTN_PART = 13` (words `838..=855`),
/// shared across decode, verify, spec_round, batch_decode, and prefill without touching `[37, 64)`.
pub(crate) const AP_IDX_BASE: usize = super::fused::S_ATTN_PART as usize * super::fused::ARG_STRIDE; // 832
pub(crate) const AP_IDX_QK_W_TAB: usize = AP_IDX_BASE + 6;       // 838: u64[12] qsa_index_qk [640, 2560] E4M3
pub(crate) const AP_IDX_QK_S_TAB: usize = AP_IDX_BASE + 7;       // 839: u64[12] qsa_index_qk_s [640, 80] UE8M0
pub(crate) const AP_IDX_QN_TAB: usize = AP_IDX_BASE + 8;         // 840: u64[12] qsa_index_q_norm [128] BF16
pub(crate) const AP_IDX_KN_TAB: usize = AP_IDX_BASE + 9;         // 841: u64[12] qsa_index_k_norm [128] BF16
pub(crate) const AP_IDX_KCACHE: usize = AP_IDX_BASE + 10;        // 842: d_idx_k_cache [12, pool_blocks, 128] E4M3
pub(crate) const AP_IDX_TAIL: usize = AP_IDX_BASE + 11;          // 843: d_idx_tail_state [12, agents, 3, 128] BF16
pub(crate) const AP_IDX_VERIFY_STAGE: usize = AP_IDX_BASE + 12;  // 844: d_idx_verify_stage [12, agents, 1032] u16
pub(crate) const AP_IDX_Q_RAW: usize = AP_IDX_BASE + 13;         // 845: b.idx_q_raw [W, 512] f32
pub(crate) const AP_IDX_K_RAW: usize = AP_IDX_BASE + 14;         // 846: b.idx_k_raw [W, 128] f32
pub(crate) const AP_IDX_SCORES: usize = AP_IDX_BASE + 16;        // 848: b.qsa_scores (64 MiB f32)
pub(crate) const AP_IDX_CAND_A: usize = AP_IDX_BASE + 17;        // 849: b.idx_cand_a (16 MiB u64)
pub(crate) const AP_IDX_CAND_B: usize = AP_IDX_BASE + 18;        // 850: b.idx_cand_b (2 MiB u64)
pub(crate) const AP_IDX_BLOCK_IDS: usize = AP_IDX_BASE + 19;     // 851: b.idx_block_ids [W, 512] i32
pub(crate) const AP_IDX_COUNTS: usize = AP_IDX_BASE + 20;        // 852: b.idx_counts [W] i32
pub(crate) const AP_IDX_SUB_DONE: usize = AP_IDX_BASE + 21;      // 853: PRE_SUB_BAR done ptr
pub(crate) const AP_IDX_SUB_GRP: usize = AP_IDX_BASE + 22;       // 854: PRE_SUB_BAR grp ptr
pub(crate) const AP_IDX_FLAGS: usize = AP_IDX_BASE + 23;         // 855: bit 0 sparse_decode, bit 1 kcache_update
pub(crate) const IDX_VERIFY_STAGE_U16_PER_ENTRY: usize = 1032;   // 8 u16 hdr + 8*128 bf16

/// Tree-2 speculative verify ABI contract (`W94` Window 94; matches Lean
/// `rustgpu/src/verified/qsa_prep_out.rs::qsa_tree2_rope_mask_kv_reloc`).
pub(crate) const W94_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066
pub(crate) const SPEC_FLAG_TREE2_VERIFY: u64 = 1u64 << 8;                         // 256
pub(crate) const W94_TREE2_PACKED_MASK: usize = 94 * super::fused::ARG_STRIDE + 60; // 6076
pub(crate) const W94_TREE2_POS_DELTAS: usize = 94 * super::fused::ARG_STRIDE + 61;  // 6077
pub(crate) const W94_TREE2_WIN_PATH_PTR: usize = 94 * super::fused::ARG_STRIDE + 62; // 6078

const _: () = assert!(
    PRE_LAST < PBASE + super::fused::ARG_STRIDE
        && PP_IDX_Q_RAW == 3223
        && PP_IDX_KSCALE == 3230
        && B_ROW_META_PTR == 5952
        && PQ_X_SLOT == 3072
        && AP_IDX_QK_W_TAB == 838
        && AP_IDX_FLAGS == 855
        && W94_SPEC_MODE_FLAGS == 6066
        && SPEC_FLAG_TREE2_VERIFY == 256
        && W94_TREE2_PACKED_MASK == 6076
        && W94_TREE2_POS_DELTAS == 6077
        && W94_TREE2_WIN_PATH_PTR == 6078
        && W94_TREE2_WIN_PATH_PTR < 95 * super::fused::ARG_STRIDE
);

/// True iff solo verify is running in Tree-2 mode (`SPEC_FLAG_TREE2_VERIFY` set and not batched).
#[inline(always)]
pub(crate) unsafe fn tree2_verify_active(args_u: u64) -> bool {
    (arg_u64(args_u, W94_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0
        && arg_u64(args_u, B_ROW_META_PTR) == 0
}

/// Tree-2 rotary position delta for verify slot `row in 0..8` (`[0,1,2,3,1,2,1,2]`).
#[inline(always)]
pub(crate) unsafe fn tree2_pos_delta(args_u: u64, row: u32) -> u32 {
    ((arg_u64(args_u, W94_TREE2_POS_DELTAS) >> ((row & 7) * 4)) & 0xF) as u32
}

/// Rotary position for verify query/key slot `row`:
/// - Linear mode: `posbank[row * 2]` (100% bit-identical to pre-Tree-2).
/// - Tree-2 solo verify (`row < 8`): `posbank[0] + pos_delta(row)`.
#[inline(always)]
pub(crate) unsafe fn tree2_rope_pos(args_u: u64, posbank: *const i32, row: u32) -> u32 {
    if row < 8 && tree2_verify_active(args_u) {
        ((*posbank) as u32).wrapping_add(tree2_pos_delta(args_u, row))
    } else {
        (*posbank.add((row as usize) * 2)) as u32
    }
}

/// Compact 1-row Tree-2 causal mask (`0` in linear mode; `0x8000_0000 | byte_r` in Tree-2 mode).
#[inline(always)]
pub(crate) unsafe fn tree2_row_mask(args_u: u64, row: u32) -> u32 {
    if row < 8 && tree2_verify_active(args_u) {
        let tm = arg_u64(args_u, W94_TREE2_PACKED_MASK);
        0x8000_0000u32 | (((tm >> (row * 8)) as u32) & 0xFF)
    } else {
        0u32
    }
}

/// Compact 2-row (`r0, r0+1`) Tree-2 causal mask (`0` in linear mode;
/// `0x8000_0000 | byte_r0 | (byte_{r0+1} << 8)` in Tree-2 mode).
#[inline(always)]
pub(crate) unsafe fn tree2_pair_mask(args_u: u64, r0: u32) -> u32 {
    if r0 < 8 && tree2_verify_active(args_u) {
        let tm = arg_u64(args_u, W94_TREE2_PACKED_MASK);
        let m0 = ((tm >> (r0 * 8)) as u32) & 0xFF;
        let m1 = if r0 + 1 < 8 {
            ((tm >> ((r0 + 1) * 8)) as u32) & 0xFF
        } else {
            0u32
        };
        0x8000_0000u32 | m0 | (m1 << 8)
    } else {
        0u32
    }
}

/// Byte-exact `BatchRowMeta` reader (`MULTISESS_BATCH_ABI_CONTRACT` §1.1, 64 B aligned).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct BatchRowMeta {
    gdn_state_ptr: u64,     // 0x00
    gdn_hist_ptr: u64,      // 0x08
    ple_hist_ptr: u64,      // 0x10
    kv_page_table_ptr: u64, // 0x18
    pos: u32,               // 0x20
    prev_tok: u32,          // 0x24
    prev2_tok: u32,         // 0x28
    rng_seed: u32,          // 0x2C
    temp_bits: u32,         // 0x30
    top_p_bf16: u16,        // 0x34
    top_k: u16,             // 0x36
    session_idx: u16,       // 0x38
    flags: u16,             // 0x3A
    attn_chunks: u16,       // 0x3C
    attn_part_off: u16,     // 0x3E
}
const _: () = assert!(core::mem::size_of::<BatchRowMeta>() == 64);
const _: () = assert!(core::mem::align_of::<BatchRowMeta>() == 64);

/// K8V4 per-position byte strides of the four pools (fused_args_qsa.rs:253-256,
/// native_engine.rs:2463-2466): K codes 512 B/pos with 4 B of UE8M0 scales per
/// 128 dims, V codes 256 B/pos with 32 B of E4M3 G16 scales.
const PRE_K_BYTES: u64 = 512;
const PRE_K_SCALE_BYTES: u64 = 4;
const PRE_V_BYTES: u64 = 256;
const PRE_V_SCALE_BYTES: u64 = 32;

/// Row widths of the four tiles this w-row leg walks, named instead of literal
/// so that GUARD 1's `nk == 2 / nh == 24` (P_NKV/P_NH, words 3215/3216) and the
/// host's own slab extents (`PRE_KV_ROWS = 512`, `PRE_Q_ROWS = 12288`,
/// `crates/engine/src/fused_args_qsa.rs:1872-1873`) are checked against ONE
/// number per tile. These are the field widths the three shared bodies step by
/// (`h * 256` inside a `nk`-head row, `h * 512` inside an `nh`-head qfull row),
/// so `run` (m=1) and `run_pre` (w-row) cannot drift on row indexing: the m=1
/// leg has exactly one row and passes the base, the w-row leg passes
/// `base + t * <the same row width>`.
const PRE_KV_ROW: usize = 2 * 256; // b.kv / b.vv / b.kstage: words 3200/3201/3202
const PRE_Q_ROW: usize = 24 * 512; // b.qfull: word 3203
const PRE_QSA_ROW: usize = 24 * 256; // b.qsa: word 3204
const _: () = assert!(PRE_KV_ROW == 512 && PRE_Q_ROW == 12288 && PRE_QSA_ROW == 6144);
const _: () = assert!(PRE_QSA_ROW * 2 == PRE_Q_ROW);

/// Loud refusal: one CTA stamps this stage's word, and poison (NaN) is written
/// through the stage's own output tiles so a downstream MMA cannot read a
/// plausible zero. Null-safe (a guard may fire because a pointer is null) and
/// barrier-free on purpose -- a barrier here would need every other CTA to
/// reach it, and the refusal path must not depend on that argument.
///
/// W13 coverage fix: the poison spans the stage's WHOLE band
/// (`PRE_W` rows x the tile row width), not row 0. The bodies mask rows `>= g`,
/// so a refusal that poisoned only row 0 left rows `1..PRE_W` of `b.kstage` and
/// `b.qsa` holding the PREVIOUS window's real numbers -- plausible, finite, and
/// exactly what F5 calls a silent zero with better optics: the attn stage reads
/// them as this window's Q. The band is 16 x 512 + 16 x 6144 f32 = 4096 B +
/// 393216 B of stores on a path that only runs when the round is already dead.
#[inline(always)]
unsafe fn pre_refuse_w(args_u: u64, bx_u: u32, tid_u: u32, width_u: u32) {
    if bx_u != 0 || tid_u >= BLOCK as u32 {
        return;
    }
    let r = arg_ptr::<u64>(args_u, P_REFUSE);
    if !r.is_null() {
        *r = 1;
    }
    let kst = arg_ptr::<f32>(args_u, P_KST);
    if !kst.is_null() {
        let lim = width_u * PRE_KV_ROW as u32;
        let mut i = tid_u;
        while i < lim {
            *kst.add(i as usize) = f32::NAN;
            i += BLOCK as u32;
        }
    }
    let qo = arg_ptr::<f32>(args_u, P_QOUT);
    if !qo.is_null() {
        let lim = width_u * PRE_QSA_ROW as u32;
        let mut i = tid_u;
        while i < lim {
            *qo.add(i as usize) = f32::NAN;
            i += BLOCK as u32;
        }
    }
}

use super::f32_to_bf16 as f32_to_bf16_u16;

#[inline(always)]
pub(crate) fn bf16_u16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline(always)]
pub(crate) fn bf16_round_f32(v: f32) -> f32 {
    bf16_u16_to_f32(f32_to_bf16_u16(v))
}

#[inline(always)]
pub(crate) unsafe fn idx_e4m3x4_f32x4(four: u32) -> (f32, f32, f32, f32) {
    let (fa, fb, fc, fd): (f32, f32, f32, f32);
    ptx_asm!(
        "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
           .reg .b32 %%f2a, %%f2b; \
           mov.b32 {%%hlo, %%hhi}, %4; \
           cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
           cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
           mov.b32 {%%h0, %%h1}, %%f2a; \
           mov.b32 {%%h2, %%h3}, %%f2b; \
           cvt.f32.f16 %0, %%h0; \
           cvt.f32.f16 %1, %%h1; \
           cvt.f32.f16 %2, %%h2; \
           cvt.f32.f16 %3, %%h3; }",
        out("=f") fa,
        out("=f") fb,
        out("=f") fc,
        out("=f") fd,
        in("r") four,
    );
    (fa, fb, fc, fd)
}

#[inline(always)]
fn idx_ue8m0_to_f32(s: u8) -> f32 {
    f32::from_bits((s as u32) << 23)
}

/// Overflow-safe Gemma RMSNorm(`128`, `eps = 1e-6`) + `f64` Cody-Waite **NeoX** RoPE
/// (`rotary_dim = 64`, `theta = 1e7`, pair `(lane, lane + 32)`) on 4 lane-owned dims
/// `(lane, lane + 32, lane + 64, lane + 96)` in registers (`0 B` SMEM, `0` RoPE shuffles!).
#[inline(always)]
pub(crate) unsafe fn idx_norm_neox_rope_4(
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
    norm_bf16: *const u16,
    lane: usize,
    pos: usize,
) -> (f32, f32, f32, f32) {
    let a0 = x0.abs();
    let a1 = x1.abs();
    let a2 = x2.abs();
    let a3 = x3.abs();
    let m01 = if a0 > a1 { a0 } else { a1 };
    let m23 = if a2 > a3 { a2 } else { a3 };
    let mut amax = if m01 > m23 { m01 } else { m23 };
    let mut off = 16u32;
    while off > 0 {
        let ov = warp::shuffle_xor_f32(amax, off);
        if ov > amax {
            amax = ov;
        }
        off >>= 1;
    }
    let inv_rms = if amax > 0.0f32 {
        let s = 1.0f32 / amax;
        let y0 = x0 * s;
        let y1 = x1 * s;
        let y2 = x2 * s;
        let y3 = x3 * s;
        let mut ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
        let mut o2 = 16u32;
        while o2 > 0 {
            ss += warp::shuffle_xor_f32(ss, o2);
            o2 >>= 1;
        }
        s / (ss * (1.0f32 / 128.0f32) + 1e-6f32 * s * s).sqrt()
    } else {
        0.0f32
    };
    let w0 = bf16_u16_to_f32(*norm_bf16.add(lane)) + 1.0f32;
    let w1 = bf16_u16_to_f32(*norm_bf16.add(lane + 32)) + 1.0f32;
    let w2 = bf16_u16_to_f32(*norm_bf16.add(lane + 64)) + 1.0f32;
    let w3 = bf16_u16_to_f32(*norm_bf16.add(lane + 96)) + 1.0f32;
    let a = x0 * inv_rms * w0;
    let b = x1 * inv_rms * w1;
    let (sin_v, cos_v) = qsa_rope_sincos(lane, pos);
    let r0 = a * cos_v - b * sin_v;
    let r1 = b * cos_v + a * sin_v;
    let r2 = x2 * inv_rms * w2;
    let r3 = x3 * inv_rms * w3;
    (r0, r1, r2, r3)
}

/// 128-bit coalesced read-only `f32x4` load for 16-B aligned `b.cur` / `d_cur` activation vectors.
#[inline(always)]
unsafe fn idx_ld_v4_f32(ptr: *const f32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];",
        out("=f") a,
        out("=f") b,
        out("=f") c,
        out("=f") d,
        in("l") ptr,
    );
    (a, b, c, d)
}

/// 376-CTA-parallel MXFP8 E4M3xUE8M0 projection of `qsa_index_qk` (`[640, 2560]` E4M3,
/// `[640, 80]` UE8M0) against FP32 hidden rows `x[0..n_rows, 0..2560]`:
/// - `n_q_rows > 0`: projects rows `0..512` (`Idx_Q`) for `0..n_q_rows` into `q_out` (`[W, 512]`)
///   and rows `512..640` (`Idx_K`) for `0..n_k_rows` into `k_out` (`[W, 128]`) across 320 CTAs
///   (`2` output rows/CTA, `4` warps/row, `128 B` SMEM).
/// - `n_q_rows == 0`: projects K rows `512..640` only across 64 CTAs.
/// - Batches up to 4 tokens per weight walk (`1x` E4M3 weight/scale read + `v4.f32` `x` loads +
///   `2` CTA barriers per 4-token group vs `8`) with bit-exact FP32 sums (`0 B` spills).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn idx_project_qk_grid(
    mut w_qk_u: u64,
    mut s_qk_u: u64,
    mut x_u: u64,
    mut q_out_u: u64,
    mut k_out_u: u64,
    mut n_q_rows: u32,
    mut n_k_rows: u32,
    mut bx_u: u32,
    mut tid_u: u32,
    mut sh_u: u64,
) {
    ptx_asm!(
        "",
        inout("+l") w_qk_u,
        inout("+l") s_qk_u,
        inout("+l") x_u,
        inout("+l") q_out_u,
        inout("+l") k_out_u,
        inout("+r") n_q_rows,
        inout("+r") n_k_rows,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") sh_u,
        clobber("memory"),
    );

    const _: () = assert!(FUSED_CTAS == 376);
    // 1-pass `W = 5..8` specialization (`n_q_rows == 1 && 5 <= n_k_rows <= 8`, 376/376 CTAs):
    // - `bx in 0..240` (240 CTAs): 1 Q pair (`rows 0..480`, `t = 0`).
    // - `bx in 240..248` (8 CTAs): 2 Q pairs (`bx` -> `480..496`, `bx+8` -> `496..512`, `t = 0`).
    // - `bx in 248..312` (64 CTAs): K pairs `0..64` (`rows 512..640`), tokens `0..4`.
    // - `bx in 312..376` (64 CTAs): K pairs `0..64` (`rows 512..640`), tokens `4..n_k_rows`.
    let split_k8 = n_q_rows == 1 && n_k_rows > 4 && n_k_rows <= 8;
    let (row_base0, n_row_pairs, is_q, t_start, t_end) = if split_k8 {
        if bx_u < 248 {
            let np: u32 = if bx_u >= 240 { 2 } else { 1 };
            (bx_u << 1, np, true, 0u32, 1u32)
        } else if bx_u < 376 {
            let k_idx = bx_u - 248;
            let k_pair = k_idx & 63;
            let t0 = (k_idx >> 6) << 2;
            let te = if t0 + 4 < n_k_rows { t0 + 4 } else { n_k_rows };
            (512u32 + (k_pair << 1), 1u32, false, t0, te)
        } else {
            return;
        }
    } else {
        let row_start: u32 = if n_q_rows > 0 { 0 } else { 512 };
        let row_end: u32 = if n_k_rows > 0 { 640 } else { 512 };
        let rb = row_start + (bx_u << 1);
        if rb >= row_end {
            return;
        }
        let iq = rb < 512;
        let tc = if iq { n_q_rows } else { n_k_rows };
        if tc == 0 {
            return;
        }
        (rb, 1u32, iq, 0u32, tc)
    };

    // Pack `(row_base0: u10, n_row_pairs: u2, is_q: u1, t_start: u4, t_end: u15)` into one `u32`
    // behind an opaque fence so `n_q_rows`/`n_k_rows`/`bx_u` die before the weight loop (0 spills).
    let mut meta_qk: u32 = (row_base0 & 0x3FF)
        | ((n_row_pairs & 3) << 10)
        | ((if is_q { 1u32 } else { 0u32 }) << 12)
        | ((t_start & 0xF) << 13)
        | ((t_end & 0x7FFF) << 17);
    ptx_asm!(
        "",
        inout("+l") w_qk_u,
        inout("+l") s_qk_u,
        inout("+l") x_u,
        inout("+l") q_out_u,
        inout("+l") k_out_u,
        inout("+l") sh_u,
        inout("+r") tid_u,
        inout("+r") meta_qk,
        clobber("memory"),
    );

    let warp_id = tid_u >> 5;
    let lane = (tid_u & 31) as usize;
    let half = (warp_id >> 2) as usize; // 0 or 1 (2 rows/CTA, both < 512 or both >= 512)
    let sub_w = (warp_id & 3) as usize; // 0..4 (4 warps split K=2560 into 640 dims/warp)
    let x_base = x_u as *const f32;
    let sh_red = sh_u as *mut f32; // [4][2][4] = 32 f32 = 128 B
    let sc_lane_g = lane >> 3;
    let c0 = sub_w * 5;

    let mut rp = 0u32;
    while rp < ((meta_qk >> 10) & 3) {
        let row_base = (meta_qk & 0x3FF) + (rp << 4);
        let is_q_loc = ((meta_qk >> 12) & 1) != 0;
        let t_end_loc = (meta_qk >> 17) & 0x7FFF;
        let row = (row_base as usize) + half;
        let w_row = (w_qk_u as *const u8).add(row * 2560);
        let s_row = (s_qk_u as *const u8).add(row * 80);

        // Warm all 5x128 B = 640 B weight lines + UE8M0 scale line for this warp (plus the
        // 2nd Q pair on `rp == 0` when `n_row_pairs == 2`) in one parallel L2 prefetch wave.
        if lane < 5 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row.add((c0 + lane) * 128));
        } else if lane == 5 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_row.add(c0 * 4));
        } else if rp == 0 && ((meta_qk >> 10) & 3) == 2 && lane >= 8 && lane < 13 {
            ptx_asm!(
                "prefetch.global.L2 [%0];",
                in("l") w_row.add(16 * 2560 + (c0 + (lane - 8)) * 128),
            );
        } else if rp == 0 && ((meta_qk >> 10) & 3) == 2 && lane == 13 {
            ptx_asm!(
                "prefetch.global.L2 [%0];",
                in("l") s_row.add(16 * 80 + c0 * 4),
            );
        }

        let mut t_base = (meta_qk >> 13) & 0xF;
        while t_base < t_end_loc {
            ptx_asm!("", inout("+r") t_base);
            let rem = t_end_loc - t_base;
            let batch: u32 = if rem >= 4 { 4 } else { rem };
            let x0_p = x_base.add((t_base as usize) * 2560);
            if batch == 1 {
                let mut acc = 0.0f32;
                let mut c = 0usize;
                while c < 5 {
                    let chunk = c0 + c;
                    let col = chunk * 128 + lane * 4;
                    let g = chunk * 4 + sc_lane_g;
                    let sc = idx_ue8m0_to_f32(*s_row.add(g));
                    let w4 = *(w_row.add(col) as *const u32);
                    let (w0, w1, w2, w3) = idx_e4m3x4_f32x4(w4);
                    let (x0, x1, x2, x3) = idx_ld_v4_f32(x0_p.add(col));
                    acc += (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * sc;
                    c += 1;
                }
                let mut off = 16u32;
                while off > 0 {
                    acc += warp::shuffle_xor_f32(acc, off);
                    off >>= 1;
                }
                if lane == 0 {
                    *sh_red.add(half * 4 + sub_w) = acc;
                }
                thread::sync_threads();
                if tid_u < 2 {
                    let h_u = tid_u as usize;
                    let sum = *sh_red.add(h_u * 4)
                        + *sh_red.add(h_u * 4 + 1)
                        + *sh_red.add(h_u * 4 + 2)
                        + *sh_red.add(h_u * 4 + 3);
                    let r_out = (row_base as usize) + h_u;
                    if is_q_loc {
                        *(q_out_u as *mut f32).add((t_base as usize) * 512 + r_out) = sum;
                    } else {
                        *(k_out_u as *mut f32).add((t_base as usize) * 128 + (r_out - 512)) = sum;
                    }
                }
                thread::sync_threads();
            } else {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut c = 0usize;
                while c < 5 {
                    let chunk = c0 + c;
                    let col = chunk * 128 + lane * 4;
                    let g = chunk * 4 + sc_lane_g;
                    let sc = idx_ue8m0_to_f32(*s_row.add(g));
                    let w4 = *(w_row.add(col) as *const u32);
                    let (w0, w1, w2, w3) = idx_e4m3x4_f32x4(w4);
                    let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(col));
                    a0 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                    let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(2560 + col));
                    a1 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                    if batch > 2 {
                        let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(5120 + col));
                        a2 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                    }
                    if batch > 3 {
                        let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(7680 + col));
                        a3 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                    }
                    c += 1;
                }
                let mut off = 16u32;
                while off > 0 {
                    a0 += warp::shuffle_xor_f32(a0, off);
                    a1 += warp::shuffle_xor_f32(a1, off);
                    if batch > 2 {
                        a2 += warp::shuffle_xor_f32(a2, off);
                    }
                    if batch > 3 {
                        a3 += warp::shuffle_xor_f32(a3, off);
                    }
                    off >>= 1;
                }
                if lane == 0 {
                    *sh_red.add(half * 4 + sub_w) = a0;
                    *sh_red.add(8 + half * 4 + sub_w) = a1;
                    if batch > 2 {
                        *sh_red.add(16 + half * 4 + sub_w) = a2;
                    }
                    if batch > 3 {
                        *sh_red.add(24 + half * 4 + sub_w) = a3;
                    }
                }
                thread::sync_threads();
                if tid_u < (batch << 1) {
                    let t_loc = (tid_u >> 1) as usize;
                    let h_u = (tid_u & 1) as usize;
                    let base_r = t_loc * 8 + h_u * 4;
                    let sum = *sh_red.add(base_r)
                        + *sh_red.add(base_r + 1)
                        + *sh_red.add(base_r + 2)
                        + *sh_red.add(base_r + 3);
                    let r_out = (row_base as usize) + h_u;
                    let t_abs = (t_base as usize) + t_loc;
                    if is_q_loc {
                        *(q_out_u as *mut f32).add(t_abs * 512 + r_out) = sum;
                    } else {
                        *(k_out_u as *mut f32).add(t_abs * 128 + (r_out - 512)) = sum;
                    }
                }
                thread::sync_threads();
            }
            t_base += batch;
        }
        rp += 1;
    }
    ptx_asm!("", clobber("memory"));
}

/// 8-CTA (`sub_bx in 0..8`, 16 K rows/CTA = 2 rows/warp, 0 inner CTA `bar.sync`) MXFP8
/// E4M3xUE8M0 projection of `qsa_index_qk[512..640]` into `k_out_u[0..n_k_rows * 128]`.
/// Batches up to 4 tokens per weight walk (`1x` weight read at `W <= 4`, `2x` at `W <= 8`),
/// cutting dense-path `d_qsa_ctr[320/321]` atomic contention 8x vs 64-CTA while leaving 56
/// additional idle CTAs free for `out_proj` preload.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn idx_project_k_8cta(
    mut w_qk_u: u64,
    mut s_qk_u: u64,
    mut x_u: u64,
    mut k_out_u: u64,
    mut n_k_rows: u32,
    mut sub_bx_u: u32,
    mut tid_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") w_qk_u,
        inout("+l") s_qk_u,
        inout("+l") x_u,
        inout("+l") k_out_u,
        inout("+r") n_k_rows,
        inout("+r") sub_bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if n_k_rows == 0 || sub_bx_u >= 8 {
        return;
    }
    let warp_id = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let sc_lane_g = lane >> 3;
    let x_base = x_u as *const f32;
    let k_out = k_out_u as *mut f32;

    let mut t_base = 0u32;
    while t_base < n_k_rows {
        ptx_asm!("", inout("+r") t_base);
        let rem = n_k_rows - t_base;
        let batch: u32 = if rem >= 4 { 4 } else { rem };
        let x0_p = x_base.add((t_base as usize) * 2560);
        let mut j = 0usize;
        while j < 2 {
            let k_idx = (sub_bx_u as usize) * 16 + warp_id * 2 + j;
            let row = 512 + k_idx;
            let w_row = (w_qk_u as *const u8).add(row * 2560);
            let s_row = (s_qk_u as *const u8).add(row * 80);
            // Warm all 20x128 B = 2,560 B weight lines + UE8M0 scale line of row `j`
            // (and opening 10 weight lines + scale line of `j == 1` during `j == 0`) into L2.
            if lane < 20 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row.add(lane * 128));
            } else if lane == 20 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") s_row);
            } else if j == 0 && lane < 31 {
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") w_row.add(2560 + (lane - 21) * 128),
                );
            } else if j == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") s_row.add(80));
            }
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut chunk = 0usize;
            while chunk < 20 {
                let col = chunk * 128 + lane * 4;
                let g = chunk * 4 + sc_lane_g;
                let sc = idx_ue8m0_to_f32(*s_row.add(g));
                let w4 = *(w_row.add(col) as *const u32);
                let (w0, w1, w2, w3) = idx_e4m3x4_f32x4(w4);
                let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(col));
                a0 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                if batch > 1 {
                    let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(2560 + col));
                    a1 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                }
                if batch > 2 {
                    let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(5120 + col));
                    a2 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                }
                if batch > 3 {
                    let (u0, u1, u2, u3) = idx_ld_v4_f32(x0_p.add(7680 + col));
                    a3 += (w0 * u0 + w1 * u1 + w2 * u2 + w3 * u3) * sc;
                }
                chunk += 1;
            }
            let mut off = 16u32;
            while off > 0 {
                a0 += warp::shuffle_xor_f32(a0, off);
                if batch > 1 {
                    a1 += warp::shuffle_xor_f32(a1, off);
                }
                if batch > 2 {
                    a2 += warp::shuffle_xor_f32(a2, off);
                }
                if batch > 3 {
                    a3 += warp::shuffle_xor_f32(a3, off);
                }
                off >>= 1;
            }
            if lane == 0 {
                let tb = t_base as usize;
                *k_out.add(tb * 128 + k_idx) = a0;
                if batch > 1 {
                    *k_out.add((tb + 1) * 128 + k_idx) = a1;
                }
                if batch > 2 {
                    *k_out.add((tb + 2) * 128 + k_idx) = a2;
                }
                if batch > 3 {
                    *k_out.add((tb + 3) * 128 + k_idx) = a3;
                }
            }
            j += 1;
        }
        t_base += batch;
    }
    thread::sync_threads();
    ptx_asm!("", clobber("memory"));
}

/// Single-CTA (`256` threads = 8 warps x 16 rows = 128 K rows) MXFP8 E4M3xUE8M0 projection
/// of `qsa_index_qk[512..640]` into SMEM `k_smem[0..n_rows * 128]` (`n_rows <= 16` -> `<= 8 KiB`).
/// Used on dense paths (`n_pos <= 2051` decode/verify and narrow `w <= 16` prefill tails) with
/// zero cross-CTA barriers and zero global scratch traffic.
#[inline(always)]
pub(crate) unsafe fn idx_project_k_single_cta(
    mut w_qk_u: u64,
    mut s_qk_u: u64,
    mut x_u: u64,
    mut n_rows: u32,
    mut tid_u: u32,
    mut k_smem_u: u64,
) {
    ptx_asm!(
        "",
        inout("+l") w_qk_u,
        inout("+l") s_qk_u,
        inout("+l") x_u,
        inout("+r") n_rows,
        inout("+r") tid_u,
        inout("+l") k_smem_u,
        clobber("memory"),
    );
    let warp_id = (tid_u >> 5) as usize;
    let lane = (tid_u & 31) as usize;
    let sc_lane_g = lane >> 3;
    let x_base = x_u as *const f32;
    let k_smem = k_smem_u as *mut f32;

    let mut j = 0usize;
    while j < 16 {
        let k_idx = warp_id * 16 + j;
        let row = 512 + k_idx;
        let w_row = (w_qk_u as *const u8).add(row * 2560);
        let s_row = (s_qk_u as *const u8).add(row * 80);
        let mut t = 0u32;
        while t < n_rows {
            ptx_asm!("", inout("+r") t);
            let x_t = x_base.add((t as usize) * 2560);
            let mut acc = 0.0f32;
            let mut chunk = 0usize;
            while chunk < 20 {
                let col = chunk * 128 + lane * 4;
                let g = chunk * 4 + sc_lane_g;
                let sc = idx_ue8m0_to_f32(*s_row.add(g));
                let w4 = *(w_row.add(col) as *const u32);
                let (w0, w1, w2, w3) = idx_e4m3x4_f32x4(w4);
                let x0 = *x_t.add(col);
                let x1 = *x_t.add(col + 1);
                let x2 = *x_t.add(col + 2);
                let x3 = *x_t.add(col + 3);
                acc += (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * sc;
                chunk += 1;
            }
            let mut off = 16u32;
            while off > 0 {
                acc += warp::shuffle_xor_f32(acc, off);
                off >>= 1;
            }
            if lane == 0 {
                *k_smem.add((t as usize) * 128 + k_idx) = acc;
            }
            t += 1;
        }
        j += 1;
    }
    thread::sync_threads();
    ptx_asm!("", clobber("memory"));
}

/// 1-warp (`32` lanes x `4` dims = `128`) rollback-safe lazy commit of any previously accepted
/// speculative verify tokens from `d_idx_verify_stage[qi, si]` into `d_idx_tail_state[qi, si]`
/// at the start of the next decode / verify / batch / prefill step (`start_pos`).
#[inline(always)]
pub(crate) unsafe fn idx_drain_verify_stage_warp(
    tail_sess: *mut u16,
    stage_sess: *mut u16,
    start_pos: usize,
    lane: usize,
) {
    if stage_sess.is_null() {
        return;
    }
    let hdr = stage_sess as *mut u32;
    let prev_p0 = *hdr.add(0) as usize;
    let prev_w = *hdr.add(1) as usize;
    if prev_w > 0 {
        if prev_w <= 8 && start_pos > prev_p0 && start_pos <= prev_p0 + prev_w {
            let b_new = start_pos & 3;
            let blk_base = start_pos & !3usize;
            let mut s = 0usize;
            while s < b_new {
                let q = blk_base + s;
                if q >= prev_p0 && q < prev_p0 + prev_w {
                    let src = stage_sess.add(8 + (q - prev_p0) * 128);
                    let dst = tail_sess.add(s * 128);
                    *dst.add(lane) = *src.add(lane);
                    *dst.add(lane + 32) = *src.add(lane + 32);
                    *dst.add(lane + 64) = *src.add(lane + 64);
                    *dst.add(lane + 96) = *src.add(lane + 96);
                }
                s += 1;
            }
        }
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        if lane == 0 {
            *hdr.add(1) = 0u32;
        }
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// 1-warp (`32` lanes x `4` dims = `128`) incremental QSA Lightning Indexer K-cache update for
/// `n_rows` (`1..=16`) consecutive tokens starting at `pos0` for `(qi, si)`:
/// - Drains any pending `d_idx_verify_stage` into `d_idx_tail_state` first.
/// - For every completed 4-token block (`(pos0 + r) & 3 == 3`), computes the BF16-rounded
///   4-token mean, applies Gemma RMSNorm `+1.0` + `f64` Cody-Waite NeoX RoPE at `first_pos = p_end - 3`
///   (matching `qsa_idx_prep_pre` bit-for-bit), quantizes to E4M3, and writes `d_idx_k_cache`
///   at paged `ppage * 128 + (block_id & 127)` or segmented `(si_cbase >> 2) + block_id`.
/// - In committed mode (`!speculative`), updates `d_idx_tail_state` directly.
/// - In speculative verify mode (`speculative`), stages `k_raw[0..n_rows]` BF16 into
///   `d_idx_verify_stage` without clobbering committed `d_idx_tail_state[0..(pos0 & 3)]`
///   (exact for every accept length `1..=n_rows` on the next round).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn idx_commit_k_rows_warp(
    k_raw: *const f32,
    kn: *const u16,
    kcache: *mut u8,
    tail_sess: *mut u16,
    stage_sess: *mut u16,
    pagetbl_si: *const u32,
    si_cbase: usize,
    qi: usize,
    pool_blocks: usize,
    pos0: usize,
    n_rows: usize,
    speculative: bool,
    lane: usize,
) {
    idx_drain_verify_stage_warp(tail_sess, stage_sess, pos0, lane);

    let first_t = 3usize - (pos0 & 3);
    let n_comp = if first_t < n_rows {
        (n_rows - 1 - first_t) / 4 + 1
    } else {
        0
    };
    let mut bi = 0usize;
    while bi < n_comp {
        let t_end = first_t + bi * 4;
        let p_end = pos0 + t_end;
        let block_id = p_end >> 2;
        let first_pos = p_end - 3;

        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut j = 0usize;
        while j < 4 {
            let tok_abs = first_pos + j;
            if tok_abs < pos0 {
                let slot = tok_abs & 3;
                let tp = tail_sess.add(slot * 128);
                s0 += bf16_u16_to_f32(*tp.add(lane));
                s1 += bf16_u16_to_f32(*tp.add(lane + 32));
                s2 += bf16_u16_to_f32(*tp.add(lane + 64));
                s3 += bf16_u16_to_f32(*tp.add(lane + 96));
            } else {
                let kp = k_raw.add((tok_abs - pos0) * 128);
                s0 += bf16_round_f32(*kp.add(lane));
                s1 += bf16_round_f32(*kp.add(lane + 32));
                s2 += bf16_round_f32(*kp.add(lane + 64));
                s3 += bf16_round_f32(*kp.add(lane + 96));
            }
            j += 1;
        }
        let m0 = bf16_round_f32(s0 * 0.25f32);
        let m1 = bf16_round_f32(s1 * 0.25f32);
        let m2 = bf16_round_f32(s2 * 0.25f32);
        let m3 = bf16_round_f32(s3 * 0.25f32);

        let (r0, r1, r2, r3) = idx_norm_neox_rope_4(m0, m1, m2, m3, kn, lane, first_pos);
        let phys_blk: usize = if pagetbl_si.is_null() {
            (si_cbase >> 2) + block_id
        } else {
            let ppage = *pagetbl_si.add(block_id >> 7);
            if ppage == u32::MAX {
                ptx_asm!("trap;");
            }
            (ppage as usize) * 128 + (block_id & 127)
        };
        let dst = kcache.add((qi * pool_blocks + phys_blk) * 128);
        let p01 = super::prompt_mma::pm_cvt_e4m3x2(r0, r1);
        let p23 = super::prompt_mma::pm_cvt_e4m3x2(r2, r3);
        *dst.add(lane) = (p01 & 0xFF) as u8;
        *dst.add(lane + 32) = (p01 >> 8) as u8;
        *dst.add(lane + 64) = (p23 & 0xFF) as u8;
        *dst.add(lane + 96) = (p23 >> 8) as u8;
        bi += 1;
    }

    if !speculative {
        let chunk_end = pos0 + n_rows;
        let tail_start = (chunk_end & !3usize).max(pos0);
        let mut p = tail_start;
        while p < chunk_end {
            let slot = p & 3;
            let kp = k_raw.add((p - pos0) * 128);
            let tp = tail_sess.add(slot * 128);
            *tp.add(lane) = f32_to_bf16_u16(*kp.add(lane));
            *tp.add(lane + 32) = f32_to_bf16_u16(*kp.add(lane + 32));
            *tp.add(lane + 64) = f32_to_bf16_u16(*kp.add(lane + 64));
            *tp.add(lane + 96) = f32_to_bf16_u16(*kp.add(lane + 96));
            p += 1;
        }
    } else if !stage_sess.is_null() && n_rows <= 8 {
        let mut r = 0usize;
        while r < n_rows {
            let kp = k_raw.add(r * 128);
            let sp = stage_sess.add(8 + r * 128);
            *sp.add(lane) = f32_to_bf16_u16(*kp.add(lane));
            *sp.add(lane + 32) = f32_to_bf16_u16(*kp.add(lane + 32));
            *sp.add(lane + 64) = f32_to_bf16_u16(*kp.add(lane + 64));
            *sp.add(lane + 96) = f32_to_bf16_u16(*kp.add(lane + 96));
            r += 1;
        }
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        if lane == 0 {
            let hdr = stage_sess as *mut u32;
            *hdr.add(0) = pos0 as u32;
            *hdr.add(1) = n_rows as u32;
        }
    } else {
        // Fallback when `d_idx_verify_stage` is null: only write slots in the first open block
        // (`(pos0 & 3) + r < 3`), never clobbering committed `0..(pos0 & 3)`.
        let b0 = pos0 & 3;
        let mut r = 0usize;
        while r < n_rows && b0 + r < 3 {
            let slot = b0 + r;
            let kp = k_raw.add(r * 128);
            let tp = tail_sess.add(slot * 128);
            *tp.add(lane) = f32_to_bf16_u16(*kp.add(lane));
            *tp.add(lane + 32) = f32_to_bf16_u16(*kp.add(lane + 32));
            *tp.add(lane + 64) = f32_to_bf16_u16(*kp.add(lane + 64));
            *tp.add(lane + 96) = f32_to_bf16_u16(*kp.add(lane + 96));
            r += 1;
        }
    }
}

/// Stage Q2: Fused QSA Lightning Indexer Q prep (`b.idx_q_fp8`) + 4-token compressed
/// Indexer K (`d_idx_k_cache`, paged `64`-bit `usize`) + race-free cross-chunk `tail_state`
/// carry (`d_idx_tail_state`). Runs inside `P_QSA_PREP` with `0` extra grid barriers,
/// `0 B` SMEM, and strictly **NeoX `(d, d + 32)`** RoPE at `theta = 1e7`.
#[inline(always)]
unsafe fn qsa_idx_prep_pre(cx: &Ctx, args_u: u64, q_idx_u: u32, tid_u: u32) {
    let mut a_u = args_u;
    let mut qi_u = q_idx_u;
    let mut t_u = tid_u;
    let mut bx_u = cx.bx as u32;
    ptx_asm!(
        "",
        inout("+l") a_u,
        inout("+r") qi_u,
        inout("+r") t_u,
        inout("+r") bx_u,
        clobber("memory"),
    );

    let g_u = arg_u64(a_u, P_G) as u32;
    let q_raw = arg_ptr::<f32>(a_u, PP_IDX_Q_RAW) as *const f32;
    let k_raw = arg_ptr::<f32>(a_u, PP_IDX_K_RAW) as *const f32;
    let qn_tab = arg_ptr::<u64>(a_u, PP_IDX_QN_TAB) as *const u64;
    let kn_tab = arg_ptr::<u64>(a_u, PP_IDX_KN_TAB) as *const u64;
    let q_fp8 = arg_ptr::<u8>(a_u, PP_IDX_Q_FP8);
    let kcache = arg_ptr::<u8>(a_u, PP_IDX_KCACHE);
    let tail_buf = arg_ptr::<u16>(a_u, PP_IDX_TAIL);
    if q_raw.is_null()
        || k_raw.is_null()
        || qn_tab.is_null()
        || kn_tab.is_null()
        || q_fp8.is_null()
        || kcache.is_null()
        || tail_buf.is_null()
    {
        ptx_asm!("trap;");
        return;
    }
    let qi = qi_u as usize;
    let qn = *qn_tab.add(qi) as *const u16;
    let kn = *kn_tab.add(qi) as *const u16;
    if qn.is_null() || kn.is_null() {
        ptx_asm!("trap;");
        return;
    }

    let warp_id = t_u >> 5;
    let lane = (t_u & 31) as usize;
    let w_global0 = bx_u * 8 + warp_id;
    let w_stride = (FUSED_CTAS as u32) * 8;

    // ---- Q2a: Indexer Q Prep (`g_u * 4` warps, 1 warp per `(tok, head)`) ----
    {
        let total_q_warps = g_u * 4;
        let mut wg = w_global0;
        while wg < total_q_warps {
            let tok = wg >> 2;
            let h = (wg & 3) as usize;
            let pos = (*ap_row::<i32>(a_u, P_POSBANK, tok, 8)) as usize;
            let src = q_raw.add((tok as usize) * 512 + h * 128);
            let x0 = *src.add(lane);
            let x1 = *src.add(lane + 32);
            let x2 = *src.add(lane + 64);
            let x3 = *src.add(lane + 96);
            let (r0, r1, r2, r3) = idx_norm_neox_rope_4(x0, x1, x2, x3, qn, lane, pos);
            let p01 = super::prompt_mma::pm_cvt_e4m3x2(r0, r1);
            let p23 = super::prompt_mma::pm_cvt_e4m3x2(r2, r3);
            let dst = q_fp8.add((tok as usize) * 512 + h * 128);
            *dst.add(lane) = (p01 & 0xFF) as u8;
            *dst.add(lane + 32) = (p01 >> 8) as u8;
            *dst.add(lane + 64) = (p23 & 0xFF) as u8;
            *dst.add(lane + 96) = (p23 >> 8) as u8;
            wg += w_stride;
        }
    }

    // ---- Q2b: 4-Token Indexer K Compression & Race-Free Tail Carry ----
    // Only block `bi == 0` (when `pos0 % 4 != 0`) reads `d_idx_tail_state`, and only
    // the chunk tail updates `d_idx_tail_state`. Assigning BOTH `bi == 0` AND the tail
    // writeback sequentially to CTA 0 warp 0 (`w_global0 == 0`) makes cross-chunk tail
    // carry 100% race-free with ZERO extra grid barriers!
    let pos0 = (*ap_row::<i32>(a_u, P_POSBANK, 0, 8)) as usize;
    let first_t = 3usize - (pos0 & 3);
    let g_us = g_u as usize;
    let n_comp = if first_t < g_us {
        (g_us - 1 - first_t) / 4 + 1
    } else {
        0
    };
    let si = arg_u64(a_u, P_SI) as usize;
    let agents = arg_u64(a_u, P_AGENTS) as usize;
    let kv_pos = arg_u64(a_u, P_KVPOS) as usize;
    let si_cbase = arg_u64(a_u, P_SICBASE) as usize;
    let pagetbl = arg_ptr::<u32>(a_u, P_PAGETBL) as *const u32;
    let max_pages = arg_u64(a_u, P_MAX_PAGES) as usize;
    let kscale = arg_ptr::<u8>(a_u, PP_IDX_KSCALE);
    let pool_blocks = kv_pos >> 2;
    let tail_sess = tail_buf.add((qi * agents + si) * 3 * 128);

    // Drain any accepted speculative-verify tail before `bi == 0` reads `tail_sess`
    // (only `w_global0 == 0` reads `tail_sess`, so this is 100% race-free with 0 barriers).
    if w_global0 == 0 {
        let stage_buf = arg_ptr::<u16>(a_u, AP_IDX_VERIFY_STAGE);
        if !stage_buf.is_null() {
            let stage_sess = stage_buf.add((qi * agents + si) * IDX_VERIFY_STAGE_U16_PER_ENTRY);
            idx_drain_verify_stage_warp(tail_sess, stage_sess, pos0, lane);
        }
    }

    {
        let mut bi = w_global0 as usize;
        while bi < n_comp {
            let t_end = first_t + bi * 4;
            let p_end = pos0 + t_end;
            let block_id = p_end >> 2;
            let first_pos = p_end - 3;

            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut j = 0usize;
            while j < 4 {
                let tok_abs = first_pos + j;
                if tok_abs < pos0 {
                    let slot = tok_abs & 3;
                    let tp = tail_sess.add(slot * 128);
                    s0 += bf16_u16_to_f32(*tp.add(lane));
                    s1 += bf16_u16_to_f32(*tp.add(lane + 32));
                    s2 += bf16_u16_to_f32(*tp.add(lane + 64));
                    s3 += bf16_u16_to_f32(*tp.add(lane + 96));
                } else {
                    let kp = k_raw.add((tok_abs - pos0) * 128);
                    s0 += bf16_round_f32(*kp.add(lane));
                    s1 += bf16_round_f32(*kp.add(lane + 32));
                    s2 += bf16_round_f32(*kp.add(lane + 64));
                    s3 += bf16_round_f32(*kp.add(lane + 96));
                }
                j += 1;
            }
            let m0 = bf16_round_f32(s0 * 0.25f32);
            let m1 = bf16_round_f32(s1 * 0.25f32);
            let m2 = bf16_round_f32(s2 * 0.25f32);
            let m3 = bf16_round_f32(s3 * 0.25f32);

            // Strata Rule 2: NeoX RoPE at `first = p_end - 3` (NOT `p_end`!).
            let (mut r0, mut r1, mut r2, mut r3) =
                idx_norm_neox_rope_4(m0, m1, m2, m3, kn, lane, first_pos);

            let phys_blk: usize = if pagetbl.is_null() {
                (si_cbase >> 2) + block_id
            } else {
                let lpage = block_id >> 7; // 128 blocks per 512-tok KV page
                let ppage = *pagetbl.add(si * max_pages + lpage);
                if ppage == u32::MAX {
                    ptx_asm!("trap;");
                }
                (ppage as usize) * 128 + (block_id & 127)
            };
            let blk_off = qi * pool_blocks + phys_blk;
            if !kscale.is_null() {
                let a0 = r0.abs();
                let a1 = r1.abs();
                let a2 = r2.abs();
                let a3 = r3.abs();
                let m01 = if a0 > a1 { a0 } else { a1 };
                let m23 = if a2 > a3 { a2 } else { a3 };
                let mut amax = if m01 > m23 { m01 } else { m23 };
                let mut off = 16u32;
                while off > 0 {
                    let ov = warp::shuffle_xor_f32(amax, off);
                    if ov > amax {
                        amax = ov;
                    }
                    off >>= 1;
                }
                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                r0 *= qsc;
                r1 *= qsc;
                r2 *= qsc;
                r3 *= qsc;
                if lane == 0 {
                    *kscale.add(blk_off) = sb;
                }
            }
            let p01 = super::prompt_mma::pm_cvt_e4m3x2(r0, r1);
            let p23 = super::prompt_mma::pm_cvt_e4m3x2(r2, r3);
            let dst = kcache.add(blk_off * 128);
            *dst.add(lane) = (p01 & 0xFF) as u8;
            *dst.add(lane + 32) = (p01 >> 8) as u8;
            *dst.add(lane + 64) = (p23 & 0xFF) as u8;
            *dst.add(lane + 96) = (p23 >> 8) as u8;

            bi += w_stride as usize;
        }
    }

    // CTA 0 warp 0 updates trailing `(chunk_end & 3)` raw K vectors into `d_idx_tail_state`
    // AFTER `bi == 0` finished reading old tail state -> strictly race-free, 0 grid barriers!
    if w_global0 == 0 {
        let chunk_end = pos0 + g_us;
        let tail_start = (chunk_end & !3usize).max(pos0);
        let mut p = tail_start;
        while p < chunk_end {
            let slot = p & 3;
            let kp = k_raw.add((p - pos0) * 128);
            let tp = tail_sess.add(slot * 128);
            *tp.add(lane) = f32_to_bf16_u16(*kp.add(lane));
            *tp.add(lane + 32) = f32_to_bf16_u16(*kp.add(lane + 32));
            *tp.add(lane + 64) = f32_to_bf16_u16(*kp.add(lane + 64));
            *tp.add(lane + 96) = f32_to_bf16_u16(*kp.add(lane + 96));
            p += 1;
        }
    }
}

/// w-row prefill twin of `run`. Accepts `1..=PRE_W_MAX` (`2048`) rows, operands read from
/// `P_QSA_PREP`, arithmetic shared verbatim with `run()`, plus fused Q2 QSA Lightning Indexer
/// prep when `PP_IDX_Q_RAW != 0`.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_w(cx, l, PRE_W_MAX);
}

/// Parameterized-width trunk twin of `run_pre`: `width` in `1..=PRE_W_MAX` (`VERIFY_W=8`,
/// `PRE_W=16`, or `PRE_W_MAX=2048`).
#[inline(always)]
pub unsafe fn run_pre_w(cx: &Ctx, l: u32, width: u32) {
    // QSA layers only, same gate as run(): is_qsa = (l + 1) % 4 == 0.
    if (l as usize + 1) % 4 != 0 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut tid_u = cx.tid as u32;
    let width_ok = width >= 1 && width <= PRE_W_MAX;
    let mut w_rows_u = if width_ok { width } else { super::fused::PRE_W };
    let mut q_idx_u = (l + 1) / 4 - 1;
    let g_val = arg_u64(args_u, P_G);
    let nk_val = arg_u64(args_u, P_NKV);
    let nh_val = arg_u64(args_u, P_NH);
    let kv_pos = arg_u64(args_u, P_KVPOS);
    let si_cbase = arg_u64(args_u, P_SICBASE);
    let si = arg_u64(args_u, P_SI);
    let cslot = arg_u64(args_u, P_CSLOT);
    let pagetbl_u = arg_u64(args_u, P_PAGETBL);
    let max_pages = arg_u64(args_u, P_MAX_PAGES);
    let agents = arg_u64(args_u, P_AGENTS);

    let mut bad = !width_ok
        || arg_u64(args_u, P_KV) == 0
        || arg_u64(args_u, P_VV) == 0
        || arg_u64(args_u, P_KST) == 0
        || arg_u64(args_u, P_QF) == 0
        || arg_u64(args_u, P_QOUT) == 0
        || arg_u64(args_u, P_KNTAB) == 0
        || arg_u64(args_u, P_QNTAB) == 0
        || arg_u64(args_u, P_KCODE) == 0
        || arg_u64(args_u, P_KSCALE) == 0
        || arg_u64(args_u, P_VCODE) == 0
        || arg_u64(args_u, P_VSCALE) == 0
        || arg_u64(args_u, P_POSBANK) == 0
        || nk_val != 2
        || nh_val != 24
        || q_idx_u >= 12
        || kv_pos == 0
        || cslot == 0
        || agents == 0
        || si >= agents
        || (pagetbl_u == 0 && si_cbase >= kv_pos)
        || (pagetbl_u != 0 && (max_pages == 0 || cslot > max_pages * 512 || kv_pos % 512 != 0))
        || g_val == 0
        || g_val > w_rows_u as u64;

    // ---- GUARD 2 (parallelized across 256 threads for W up to PRE_W_MAX = 2048) ----
    if !bad {
        let g_u = g_val as u32;
        let mut local_bad = 0u32;
        let mut t = tid_u;
        while t < g_u {
            let p = *ap_row::<i32>(args_u, P_POSBANK, t, 8);
            if p < 0 || (p as u64) >= cslot || (pagetbl_u == 0 && (p as u64) + si_cbase >= kv_pos) {
                local_bad = 1;
            }
            t += 256;
        }
        let sh = cx.sh_f32(0) as *mut u32;
        if tid_u == 0 {
            *sh = 0;
        }
        cx.sync_n(256);
        if local_bad != 0 {
            *sh = 1;
        }
        cx.sync_n(256);
        if *sh != 0 {
            bad = true;
        }
        cx.sync_n(256);
    }
    if bad {
        let refuse_w = if w_rows_u > super::fused::PRE_W {
            g_val.min(w_rows_u as u64) as u32
        } else {
            w_rows_u
        };
        pre_refuse_w(args_u, cx.bx as u32, tid_u, refuse_w);
        return;
    }

    // For Wide-`W` (`width > 16`), cap virtual job count to exact `g_val` rows so short
    // tail chunks never zero up to 24.8 MB of inactive rows; for `VERIFY_W=8` / `PRE_W=16`
    // preserve exact full-width tail-zeroing.
    if w_rows_u > super::fused::PRE_W {
        w_rows_u = g_val as u32;
    }

    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") w_rows_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 1. qsa_k_stage_d x (w_rows x n_kv heads): RMS(256) * (kn+1)
    // + RoPE by row t's absolute position, staged into b.kstage. ----
    {
        let g_u = arg_u64(args_u, P_G) as u32;
        let np_u = w_rows_u * 2;
        let mut v = cx.bx as u32;
        while v < np_u {
            let t = v / 2;
            let h = v & 1;
            let kst_t = ap_row::<f32>(args_u, P_KST, t, (PRE_KV_ROW * 4) as u64);
            if t < g_u {
                let kn_tab = arg_ptr::<u64>(args_u, P_KNTAB) as *const u64;
                let kn = *kn_tab.add(q_idx_u as usize) as *const f32;
                let kv_t = ap_row::<f32>(args_u, P_KV, t, (PRE_KV_ROW * 4) as u64) as *const f32;
                let raw_pos = if width == super::fused::VERIFY_W && t < 8 && tree2_verify_active(args_u) {
                    let posbank = arg_ptr::<i32>(args_u, P_POSBANK) as *const i32;
                    ((*posbank) as u32).wrapping_add(tree2_pos_delta(args_u, t)) as i32
                } else {
                    *ap_row::<i32>(args_u, P_POSBANK, t, 8)
                };
                k_stage_d_pos(kv_t, kn, kst_t, raw_pos, 2, h as usize, tid_u, cx);
            } else {
                *kst_t.add((h * 256 + tid_u) as usize) = 0.0f32;
            }
            v += FUSED_CTAS as u32;
        }
    }
    cx.sync_n(256);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") w_rows_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 2. kv_pack_d x the SAME job map: H256 rotate + E4M3(NVFP4 for V) ----
    {
        let mut g_u = arg_u64(args_u, P_G) as u32;
        let mut np_u = w_rows_u * 2;
        let mut v = cx.bx as u32;
        while v < np_u {
            let t = v / 2;
            let h = v & 1;
            if t < g_u {
                if tid_u < 32 {
                    let kst_t =
                        ap_row::<f32>(args_u, P_KST, t, (PRE_KV_ROW * 4) as u64) as *const f32;
                    let rot = cx.sh_f32(0);
                    super::fused_st_attn_merge::hadamard256_sh(
                        kst_t.add((h * 256) as usize),
                        rot,
                        tid_u as usize,
                    );
                }
                cx.sync_n(256);
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") w_rows_u,
                    inout("+r") g_u,
                    inout("+r") np_u,
                    inout("+r") v,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                if tid_u < 32 {
                    let (mut kw, scale_code) = kv_pack_k_encode(cx.sh_f32(0), tid_u);
                    let mut sc_u = scale_code as u32;
                    ptx_asm!(
                        "",
                        inout("+l") args_u,
                        inout("+l") kw,
                        inout("+r") sc_u,
                        inout("+r") q_idx_u,
                        inout("+r") w_rows_u,
                        inout("+r") g_u,
                        inout("+r") np_u,
                        inout("+r") v,
                        inout("+r") tid_u,
                        clobber("memory"),
                    );
                    let t_u = v / 2;
                    let h_u = (v & 1) as usize;
                    let lane_u = tid_u as usize;
                    let pos_t = (*ap_row::<i32>(args_u, P_POSBANK, t_u, 8)) as usize;
                    let pagetbl = arg_ptr::<u32>(args_u, P_PAGETBL) as *const u32;
                    let kv_pos = arg_u64(args_u, P_KVPOS);
                    let (cbase, write_pos) = if pagetbl.is_null() {
                        (
                            (q_idx_u as u64) * kv_pos + arg_u64(args_u, P_SICBASE),
                            pos_t,
                        )
                    } else {
                        let si = arg_u64(args_u, P_SI) as usize;
                        let cslot = arg_u64(args_u, P_CSLOT) as usize;
                        let max_pages = arg_u64(args_u, P_MAX_PAGES) as usize;
                        (
                            (q_idx_u as u64) * kv_pos,
                            kv_phys_pos(si, pos_t, cslot, pagetbl, max_pages),
                        )
                    };
                    let kc = arg_ptr::<u8>(args_u, P_KCODE).add((cbase * PRE_K_BYTES) as usize);
                    let ks =
                        arg_ptr::<u8>(args_u, P_KSCALE).add((cbase * PRE_K_SCALE_BYTES) as usize);
                    *(kc.add(write_pos * 512 + h_u * 256 + lane_u * 8) as *mut u64) = kw;
                    if tid_u == 0 || tid_u == 16 {
                        *ks.add(write_pos * 4 + h_u * 2 + lane_u / 16) = sc_u as u8;
                    }
                }
                cx.sync_n(256);
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") w_rows_u,
                    inout("+r") g_u,
                    inout("+r") np_u,
                    inout("+r") v,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                if tid_u < 32 {
                    let t_u = v / 2;
                    let h_u = (v & 1) as usize;
                    let vv_t =
                        ap_row::<f32>(args_u, P_VV, t_u, (PRE_KV_ROW * 4) as u64) as *const f32;
                    let rot = cx.sh_f32(0);
                    super::fused_st_attn_merge::hadamard256_sh(
                        vv_t.add(h_u * 256),
                        rot,
                        tid_u as usize,
                    );
                }
                cx.sync_n(256);
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") w_rows_u,
                    inout("+r") g_u,
                    inout("+r") np_u,
                    inout("+r") v,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                if tid_u < 32 {
                    let (mut vw, sb) = kv_pack_v_encode(cx.sh_f32(0), tid_u);
                    let mut sb_u = sb as u32;
                    ptx_asm!(
                        "",
                        inout("+l") args_u,
                        inout("+r") vw,
                        inout("+r") sb_u,
                        inout("+r") q_idx_u,
                        inout("+r") w_rows_u,
                        inout("+r") g_u,
                        inout("+r") np_u,
                        inout("+r") v,
                        inout("+r") tid_u,
                        clobber("memory"),
                    );
                    let t_u = v / 2;
                    let h_u = (v & 1) as usize;
                    let g_lane = (tid_u / 2) as usize;
                    let off = h_u * 128 + g_lane * 8 + ((tid_u & 1) as usize) * 4;
                    let pos_t = (*ap_row::<i32>(args_u, P_POSBANK, t_u, 8)) as usize;
                    let pagetbl = arg_ptr::<u32>(args_u, P_PAGETBL) as *const u32;
                    let kv_pos = arg_u64(args_u, P_KVPOS);
                    let (cbase, write_pos) = if pagetbl.is_null() {
                        (
                            (q_idx_u as u64) * kv_pos + arg_u64(args_u, P_SICBASE),
                            pos_t,
                        )
                    } else {
                        let si = arg_u64(args_u, P_SI) as usize;
                        let cslot = arg_u64(args_u, P_CSLOT) as usize;
                        let max_pages = arg_u64(args_u, P_MAX_PAGES) as usize;
                        (
                            (q_idx_u as u64) * kv_pos,
                            kv_phys_pos(si, pos_t, cslot, pagetbl, max_pages),
                        )
                    };
                    let vc = arg_ptr::<u8>(args_u, P_VCODE).add((cbase * PRE_V_BYTES) as usize);
                    let vs =
                        arg_ptr::<u8>(args_u, P_VSCALE).add((cbase * PRE_V_SCALE_BYTES) as usize);
                    *(vc.add(write_pos * 256 + off) as *mut u32) = vw;
                    if (tid_u & 1) == 0 {
                        *vs.add(write_pos * 32 + h_u * 16 + g_lane) = sb_u as u8;
                    }
                }
                cx.sync_n(256);
            }
            v += FUSED_CTAS as u32;
        }
    }
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") w_rows_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 3. L3-A3: 8-warp/CTA 1-warp/head `q_prep_rot_warp` x (w_rows x n_heads):
    //         0 CTA barriers, 0 SMEM, exact 8x32 RMSNorm + NeoX RoPE + H256 ----
    {
        let mut nq_u = w_rows_u * 24;
        let mut v = (cx.bx as u32) * 8 + (tid_u >> 5);
        while v < nq_u {
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") q_idx_u,
                inout("+r") nq_u,
                inout("+r") v,
                inout("+r") tid_u,
                clobber("memory"),
            );
            let g_u = arg_u64(args_u, P_G) as u32;
            let lane_u = tid_u & 31;
            let t = v / 24;
            let h = (v % 24) as usize;
            let qo_t = ap_row::<f32>(args_u, P_QOUT, t, (PRE_QSA_ROW * 4) as u64);
            let dst = qo_t.add(h * 256);
            if t < g_u {
                let qn_tab = arg_ptr::<u64>(args_u, P_QNTAB) as *const u64;
                let qn = *qn_tab.add(q_idx_u as usize) as *const f32;
                let qf_t = ap_row::<f32>(args_u, P_QF, t, (PRE_Q_ROW * 4) as u64) as *const f32;
                let pos_u = if width == super::fused::VERIFY_W && t < 8 && tree2_verify_active(args_u) {
                    let posbank = arg_ptr::<i32>(args_u, P_POSBANK) as *const i32;
                    ((*posbank) as u32).wrapping_add(tree2_pos_delta(args_u, t))
                } else {
                    (*ap_row::<i32>(args_u, P_POSBANK, t, 8)).max(0) as u32
                };
                q_prep_rot_warp_pos(qf_t.add(h * 512), qn, dst, pos_u, lane_u);
            } else {
                let lane = lane_u as usize;
                *dst.add(lane) = 0.0f32;
                *dst.add(lane + 32) = 0.0f32;
                *dst.add(lane + 64) = 0.0f32;
                *dst.add(lane + 96) = 0.0f32;
                *dst.add(lane + 128) = 0.0f32;
                *dst.add(lane + 160) = 0.0f32;
                *dst.add(lane + 192) = 0.0f32;
                *dst.add(lane + 224) = 0.0f32;
            }
            v += (FUSED_CTAS as u32) * 8;
        }
    }

    // ---- 4. Fused Q2 QSA Lightning Indexer Q prep + 4-tok K compress + tail carry ----
    if width != super::fused::VERIFY_W && arg_u64(args_u, PP_IDX_Q_RAW) != 0 {
        qsa_idx_prep_pre(cx, args_u, q_idx_u, tid_u);
    } else if (arg_u64(args_u, AP_IDX_FLAGS) & 2) != 0 {
        // Narrow prefill (`w <= 16`) or legacy `!STAGE7C_VERIFY_QSA_LANDED` verify:
        // keep `d_idx_k_cache` + `d_idx_tail_state` updated via boot-invariant `S_ATTN_PART` slots.
        let w_tab = arg_ptr::<u64>(args_u, AP_IDX_QK_W_TAB) as *const u64;
        let s_tab = arg_ptr::<u64>(args_u, AP_IDX_QK_S_TAB) as *const u64;
        let kn_tab = arg_ptr::<u64>(args_u, AP_IDX_KN_TAB) as *const u64;
        let kcache = arg_ptr::<u8>(args_u, AP_IDX_KCACHE);
        let tail_buf = arg_ptr::<u16>(args_u, AP_IDX_TAIL);
        let x_cur = arg_u64(args_u, PQ_X_SLOT);
        if !w_tab.is_null()
            && !s_tab.is_null()
            && !kn_tab.is_null()
            && !kcache.is_null()
            && !tail_buf.is_null()
            && x_cur != 0
        {
            let qi = q_idx_u as usize;
            let w_qk = *w_tab.add(qi);
            let s_qk = *s_tab.add(qi);
            let kn = *kn_tab.add(qi) as *const u16;
            let g_u = arg_u64(args_u, P_G) as u32;
            if w_qk != 0 && s_qk != 0 && !kn.is_null() && g_u > 0 && g_u <= 16 {
                if cx.bx == 0 {
                    cx.sync_n(256);
                    idx_project_k_single_cta(w_qk, s_qk, x_cur, g_u, tid_u, cx.sh_f32(0) as u64);
                    if tid_u < 32 {
                        let pos0 = (*ap_row::<i32>(args_u, P_POSBANK, 0, 8)) as usize;
                        let si = arg_u64(args_u, P_SI) as usize;
                        let agents = arg_u64(args_u, P_AGENTS) as usize;
                        let kv_pos = arg_u64(args_u, P_KVPOS) as usize;
                        let si_cbase = arg_u64(args_u, P_SICBASE) as usize;
                        let pagetbl = arg_ptr::<u32>(args_u, P_PAGETBL) as *const u32;
                        let max_pages = arg_u64(args_u, P_MAX_PAGES) as usize;
                        let pagetbl_si = if pagetbl.is_null() {
                            core::ptr::null()
                        } else {
                            pagetbl.add(si * max_pages)
                        };
                        if agents > 0
                            && si < agents
                            && (kv_pos & 3) == 0
                            && (!pagetbl.is_null() || (si_cbase & 3) == 0)
                        {
                            let stage_buf = arg_ptr::<u16>(args_u, AP_IDX_VERIFY_STAGE);
                            let stage_sess = if stage_buf.is_null() {
                                core::ptr::null_mut()
                            } else {
                                stage_buf.add((qi * agents + si) * IDX_VERIFY_STAGE_U16_PER_ENTRY)
                            };
                            let tail_sess = tail_buf.add((qi * agents + si) * 3 * 128);
                            idx_commit_k_rows_warp(
                                cx.sh_f32(0) as *const f32,
                                kn,
                                kcache,
                                tail_sess,
                                stage_sess,
                                pagetbl_si,
                                si_cbase,
                                qi,
                                kv_pos >> 2,
                                pos0,
                                g_u as usize,
                                width == super::fused::VERIFY_W,
                                (tid_u & 31) as usize,
                            );
                        }
                    }
                    cx.sync_n(256);
                }
            }
        }
    }
}

/// Team 2 (`MULTISESS_BATCH_ABI_CONTRACT` §2.2): Multi-session batched QSA prep (`1 <= m_rows <= 16`).
/// Reads per-row `(pos, kv_page_table_ptr, session_idx)` from Window `93` `BatchRowMeta[r]`,
/// packs K8V4 with `64`-bit `usize` paged addressing, and writes `b.qsa[r]`.
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, l: u32, m_rows: u32) {
    if (l as usize + 1) % 4 != 0 || cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut tid_u = cx.tid as u32;
    let mut m_u = m_rows;
    let mut q_idx_u = (l + 1) / 4 - 1;
    let meta_ptr = arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR) as *const BatchRowMeta;
    let kv_pos = arg_u64(args_u, P_KVPOS);
    let cslot = arg_u64(args_u, P_CSLOT);
    if m_u == 0
        || m_u > BATCH_MAX_ROWS
        || q_idx_u >= 12
        || meta_ptr.is_null()
        || kv_pos == 0
        || cslot == 0
        || arg_u64(args_u, P_KV) == 0
        || arg_u64(args_u, P_VV) == 0
        || arg_u64(args_u, P_KST) == 0
        || arg_u64(args_u, P_QF) == 0
        || arg_u64(args_u, P_QOUT) == 0
        || arg_u64(args_u, P_KNTAB) == 0
        || arg_u64(args_u, P_QNTAB) == 0
        || arg_u64(args_u, P_KCODE) == 0
        || arg_u64(args_u, P_KSCALE) == 0
        || arg_u64(args_u, P_VCODE) == 0
        || arg_u64(args_u, P_VSCALE) == 0
    {
        ptx_asm!("trap;");
        return;
    }
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") m_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 1. k_stage_d over `m_rows * 2` (<= 32 CTAs, 1 wave) ----
    {
        let np_u = m_u * 2;
        let mut v = cx.bx as u32;
        while v < np_u {
            let r = v / 2;
            let h = (v & 1) as usize;
            let meta = (arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR) as *const BatchRowMeta)
                .add(r as usize);
            let kn_tab = arg_ptr::<u64>(args_u, P_KNTAB) as *const u64;
            let kn = *kn_tab.add(q_idx_u as usize) as *const f32;
            let kv_r = ap_row::<f32>(args_u, P_KV, r, (PRE_KV_ROW * 4) as u64) as *const f32;
            let kst_r = ap_row::<f32>(args_u, P_KST, r, (PRE_KV_ROW * 4) as u64);
            let pos_p = &(*meta).pos as *const u32 as *const i32;
            k_stage_d(kv_r, kn, kst_r, pos_p, 2, h, tid_u, cx);
            v += FUSED_CTAS as u32;
        }
    }
    cx.sync_n(256);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") m_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 2. kv_pack over `m_rows * 2` into each row's own `BatchRowMeta[r]` physical slot ----
    {
        let mut np_u = m_u * 2;
        let mut v = cx.bx as u32;
        while v < np_u {
            if tid_u < 32 {
                let r = v / 2;
                let h = (v & 1) as usize;
                let kst_r = ap_row::<f32>(args_u, P_KST, r, (PRE_KV_ROW * 4) as u64) as *const f32;
                let rot = cx.sh_f32(0);
                super::fused_st_attn_merge::hadamard256_sh(kst_r.add(h * 256), rot, tid_u as usize);
            }
            cx.sync_n(256);
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") q_idx_u,
                inout("+r") m_u,
                inout("+r") np_u,
                inout("+r") v,
                inout("+r") tid_u,
                clobber("memory"),
            );
            if tid_u < 32 {
                let (mut kw, scale_code) = kv_pack_k_encode(cx.sh_f32(0), tid_u);
                let mut sc_u = scale_code as u32;
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+l") kw,
                    inout("+r") sc_u,
                    inout("+r") q_idx_u,
                    inout("+r") m_u,
                    inout("+r") np_u,
                    inout("+r") v,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                let r = (v / 2) as usize;
                let h_u = (v & 1) as usize;
                let lane_u = tid_u as usize;
                let meta_p = (arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR)
                    as *const BatchRowMeta)
                    .add(r);
                let pos_r = (*meta_p).pos as usize;
                let kv_pos = arg_u64(args_u, P_KVPOS);
                let cslot = arg_u64(args_u, P_CSLOT) as usize;
                if pos_r >= cslot {
                    ptx_asm!("trap;");
                }
                let pagetbl_si = (*meta_p).kv_page_table_ptr as *const u32;
                let (cbase, write_pos): (u64, usize) = if pagetbl_si.is_null() {
                    (
                        (q_idx_u as u64) * kv_pos + ((*meta_p).session_idx as u64) * (cslot as u64),
                        pos_r,
                    )
                } else {
                    let pp = *pagetbl_si.add(pos_r >> 9);
                    if pp == u32::MAX {
                        ptx_asm!("trap;");
                    }
                    (
                        (q_idx_u as u64) * kv_pos,
                        (pp as usize) * 512 + (pos_r & 511),
                    )
                };
                let kc = arg_ptr::<u8>(args_u, P_KCODE).add((cbase * PRE_K_BYTES) as usize);
                let ks = arg_ptr::<u8>(args_u, P_KSCALE).add((cbase * PRE_K_SCALE_BYTES) as usize);
                *(kc.add(write_pos * 512 + h_u * 256 + lane_u * 8) as *mut u64) = kw;
                if tid_u == 0 || tid_u == 16 {
                    *ks.add(write_pos * 4 + h_u * 2 + lane_u / 16) = sc_u as u8;
                }
            }
            cx.sync_n(256);
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") q_idx_u,
                inout("+r") m_u,
                inout("+r") np_u,
                inout("+r") v,
                inout("+r") tid_u,
                clobber("memory"),
            );
            if tid_u < 32 {
                let r = v / 2;
                let h_u = (v & 1) as usize;
                let vv_r = ap_row::<f32>(args_u, P_VV, r, (PRE_KV_ROW * 4) as u64) as *const f32;
                let rot = cx.sh_f32(0);
                super::fused_st_attn_merge::hadamard256_sh(
                    vv_r.add(h_u * 256),
                    rot,
                    tid_u as usize,
                );
            }
            cx.sync_n(256);
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") q_idx_u,
                inout("+r") m_u,
                inout("+r") np_u,
                inout("+r") v,
                inout("+r") tid_u,
                clobber("memory"),
            );
            if tid_u < 32 {
                let (mut vw, sb) = kv_pack_v_encode(cx.sh_f32(0), tid_u);
                let mut sb_u = sb as u32;
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") vw,
                    inout("+r") sb_u,
                    inout("+r") q_idx_u,
                    inout("+r") m_u,
                    inout("+r") np_u,
                    inout("+r") v,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                let r = (v / 2) as usize;
                let h_u = (v & 1) as usize;
                let g_lane = (tid_u / 2) as usize;
                let off = h_u * 128 + g_lane * 8 + ((tid_u & 1) as usize) * 4;
                let meta_p = (arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR)
                    as *const BatchRowMeta)
                    .add(r);
                let pos_r = (*meta_p).pos as usize;
                let kv_pos = arg_u64(args_u, P_KVPOS);
                let cslot = arg_u64(args_u, P_CSLOT) as usize;
                let pagetbl_si = (*meta_p).kv_page_table_ptr as *const u32;
                let (cbase, write_pos): (u64, usize) = if pagetbl_si.is_null() {
                    (
                        (q_idx_u as u64) * kv_pos + ((*meta_p).session_idx as u64) * (cslot as u64),
                        pos_r,
                    )
                } else {
                    let pp = *pagetbl_si.add(pos_r >> 9);
                    if pp == u32::MAX {
                        ptx_asm!("trap;");
                    }
                    (
                        (q_idx_u as u64) * kv_pos,
                        (pp as usize) * 512 + (pos_r & 511),
                    )
                };
                let vc = arg_ptr::<u8>(args_u, P_VCODE).add((cbase * PRE_V_BYTES) as usize);
                let vs = arg_ptr::<u8>(args_u, P_VSCALE).add((cbase * PRE_V_SCALE_BYTES) as usize);
                *(vc.add(write_pos * 256 + off) as *mut u32) = vw;
                if (tid_u & 1) == 0 {
                    *vs.add(write_pos * 32 + h_u * 16 + g_lane) = sb_u as u8;
                }
            }
            cx.sync_n(256);
            v += FUSED_CTAS as u32;
        }
    }
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") m_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // ---- 3. L3-A3: 8-warp/CTA 1-warp/head `q_prep_rot_warp` over `m_rows * 24`
    //         (<= 384 warps = <= 48 CTAs, 1 wave, 0 CTA barriers, exact 8x32 RMSNorm) ----
    {
        let mut nq_u = m_u * 24;
        let mut v = (cx.bx as u32) * 8 + (tid_u >> 5);
        while v < nq_u {
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") q_idx_u,
                inout("+r") nq_u,
                inout("+r") v,
                inout("+r") tid_u,
                clobber("memory"),
            );
            let lane_u = tid_u & 31;
            let r = v / 24;
            let h = (v % 24) as usize;
            let meta = (arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR) as *const BatchRowMeta)
                .add(r as usize);
            let qn_tab = arg_ptr::<u64>(args_u, P_QNTAB) as *const u64;
            let qn = *qn_tab.add(q_idx_u as usize) as *const f32;
            let qf_r = ap_row::<f32>(args_u, P_QF, r, (PRE_Q_ROW * 4) as u64) as *const f32;
            let qo_r = ap_row::<f32>(args_u, P_QOUT, r, (PRE_QSA_ROW * 4) as u64);
            let pos_p = &(*meta).pos as *const u32 as *const i32;
            q_prep_rot_warp(qf_r.add(h * 512), qn, qo_r.add(h * 256), pos_p, lane_u);
            v += (FUSED_CTAS as u32) * 8;
        }
    }

    // ---- 4. Batched QSA Lightning Indexer Q/K projection (globally published by the
    //         existing `bb!(7, l, BATCH_QSA_KV_OFF + 1)` grid barrier before `attn_part`) ----
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") q_idx_u,
        inout("+r") m_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let ap_flags = arg_u64(args_u, AP_IDX_FLAGS);
    if (ap_flags & 2) != 0 {
        let w_tab = arg_ptr::<u64>(args_u, AP_IDX_QK_W_TAB) as *const u64;
        let s_tab = arg_ptr::<u64>(args_u, AP_IDX_QK_S_TAB) as *const u64;
        let k_raw = arg_u64(args_u, AP_IDX_K_RAW);
        let q_raw = arg_u64(args_u, AP_IDX_Q_RAW);
        let x_cur = arg_u64(args_u, PQ_X_SLOT);
        if !w_tab.is_null() && !s_tab.is_null() && k_raw != 0 && x_cur != 0 {
            // Normal path (`AP_IDX_K_RAW != 0`): project `b.idx_k_raw[0..m_u]` (and optional
            // `b.idx_q_raw`) across the grid; `bb!(7, l, BATCH_QSA_KV_OFF + 1)` publishes it to
            // `fused_st_attn_part::run_batched` Step B1, which commits EVERY contiguous
            // `BATCH_ROW_LIVE` session span (both `BATCH_ROW_DECODE` and `BATCH_ROW_PREFILL`) once.
            // (Do not double-commit here when `k_raw != 0`, as a second `idx_commit_k_rows_warp`
            // after `d_idx_tail_state` update would corrupt newly completed 4-tok K-cache blocks.)
            let qi = q_idx_u as usize;
            let w_qk = *w_tab.add(qi);
            let s_qk = *s_tab.add(qi);
            if w_qk != 0 && s_qk != 0 {
                let mut need_q = false;
                if (ap_flags & 1) != 0 && q_raw != 0 {
                    let meta_ptr =
                        arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR) as *const BatchRowMeta;
                    let mut r = 0u32;
                    while r < m_u {
                        let mp = meta_ptr.add(r as usize);
                        if ((*mp).flags & super::fused::BATCH_ROW_LIVE) != 0 && (*mp).pos + 1 > 2051 {
                            need_q = true;
                        }
                        r += 1;
                    }
                }
                cx.sync_n(256);
                idx_project_qk_grid(
                    w_qk,
                    s_qk,
                    x_cur,
                    q_raw,
                    k_raw,
                    if need_q { m_u } else { 0 },
                    m_u,
                    cx.bx as u32,
                    tid_u,
                    cx.sh_f32(0) as u64,
                );
            }
        } else if !w_tab.is_null() && !s_tab.is_null() && k_raw == 0 && x_cur != 0 && cx.bx == 0 {
            // Fallback when `AP_IDX_K_RAW == 0` (`attn_part::run_batched` Step B1 inactive):
            // if any `BATCH_ROW_PREFILL` row exists, project `m_u <= 16` rows locally into CTA-0
            // SMEM (`<= 8 KiB <= 24,576 B`, zero cross-CTA race, zero extra grid barriers) and
            // commit each contiguous `BATCH_ROW_PREFILL` session span on CTA 0 Warp 0.
            unsafe {
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") q_idx_u,
                    inout("+r") m_u,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                let w_tab_f = arg_ptr::<u64>(args_u, AP_IDX_QK_W_TAB) as *const u64;
                let s_tab_f = arg_ptr::<u64>(args_u, AP_IDX_QK_S_TAB) as *const u64;
                let kn_tab = arg_ptr::<u64>(args_u, AP_IDX_KN_TAB) as *const u64;
                let kcache = arg_ptr::<u8>(args_u, AP_IDX_KCACHE);
                let tail_buf = arg_ptr::<u16>(args_u, AP_IDX_TAIL);
                let x_cur_f = arg_u64(args_u, PQ_X_SLOT);
                let qi = q_idx_u as usize;
                if !kn_tab.is_null() && !kcache.is_null() && !tail_buf.is_null() {
                    let w_qk = *w_tab_f.add(qi);
                    let s_qk = *s_tab_f.add(qi);
                    let kn = *kn_tab.add(qi) as *const u16;
                    let meta_ptr =
                        arg_ptr::<BatchRowMeta>(args_u, B_ROW_META_PTR) as *const BatchRowMeta;
                    let mut any_prefill = false;
                    let mut r_chk = 0u32;
                    while r_chk < m_u {
                        let mp = meta_ptr.add(r_chk as usize);
                        if ((*mp).flags & super::fused::BATCH_ROW_PREFILL) != 0 {
                            any_prefill = true;
                            break;
                        }
                        r_chk += 1;
                    }
                    if any_prefill && w_qk != 0 && s_qk != 0 && !kn.is_null() {
                        let kv_pos_u = arg_u64(args_u, P_KVPOS) as usize;
                        let cslot_u = arg_u64(args_u, P_CSLOT) as usize;
                        let agents_pp = arg_u64(args_u, P_AGENTS) as usize;
                        let agents_u = if agents_pp > 0 {
                            agents_pp
                        } else {
                            arg_u64(args_u, A_AGENTS) as usize
                        };
                        if agents_u > 0 && (kv_pos_u & 3) == 0 && (cslot_u & 3) == 0 {
                            cx.sync_n(256);
                            let k_smem = cx.sh_f32(0);
                            idx_project_k_single_cta(w_qk, s_qk, x_cur_f, m_u, tid_u, k_smem as u64);
                            if tid_u < 32 {
                                let stage_buf = arg_ptr::<u16>(args_u, AP_IDX_VERIFY_STAGE);
                                let lane = (tid_u & 31) as usize;
                                let mut r0 = 0u32;
                                while r0 < m_u {
                                    let mp0 = meta_ptr.add(r0 as usize);
                                    if ((*mp0).flags & super::fused::BATCH_ROW_PREFILL) == 0 {
                                        r0 += 1;
                                        continue;
                                    }
                                    let sess0 = (*mp0).session_idx;
                                    let pos0_m = (*mp0).pos;
                                    let mut span_len = 1u32;
                                    while r0 + span_len < m_u {
                                        let nmp = meta_ptr.add((r0 + span_len) as usize);
                                        if ((*nmp).flags & super::fused::BATCH_ROW_PREFILL) != 0
                                            && (*nmp).session_idx == sess0
                                            && (*nmp).pos == pos0_m + span_len
                                        {
                                            span_len += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                    let si = sess0 as usize;
                                    if si < agents_u {
                                        let pagetbl_si = (*mp0).kv_page_table_ptr as *const u32;
                                        let tail_sess =
                                            tail_buf.add((qi * agents_u + si) * 3 * 128);
                                        let stage_sess = if stage_buf.is_null() {
                                            core::ptr::null_mut()
                                        } else {
                                            stage_buf.add(
                                                (qi * agents_u + si)
                                                    * IDX_VERIFY_STAGE_U16_PER_ENTRY,
                                            )
                                        };
                                        idx_commit_k_rows_warp(
                                            (k_smem as *const f32).add((r0 as usize) * 128),
                                            kn,
                                            kcache,
                                            tail_sess,
                                            stage_sess,
                                            pagetbl_si,
                                            si * cslot_u,
                                            qi,
                                            kv_pos_u >> 2,
                                            pos0_m as usize,
                                            span_len as usize,
                                            false,
                                            lane,
                                        );
                                    }
                                    r0 += span_len;
                                }
                            }
                            cx.sync_n(256);
                        }
                    }
                }
            }
        }
    }
}

/// Tree-2 post-accept alias-free in-place QSA KV commit (called in parallel with GDN/PLE
/// commit inside `fused.rs` `[3]` commit block — zero extra grid barriers, zero spills).
///
/// When `SPEC_FLAG_TREE2_VERIFY` is set, `W94_TREE2_WIN_PATH_PTR != 0`, and `B_ROW_META_PTR == 0`:
/// - Reads `depth = VGDN_ACCEPT_META[0].min(3)` and `win_path[1..=depth] = [r_1, r_2, r_3]`.
/// - Across CTAs `bx in 0..12` (1 CTA per QSA layer), loads all needed winning-path K8V4 cells
///   (`kcode`, `vcode`, `vscale`, `kscale`) from logical slots `(pos0 + r_d)` into registers BEFORE
///   writing logical slots `(pos0 + d)` in ascending order `d = 1..=depth` (100% alias-free,
///   zero CTA barriers, early-returns with zero writes when main chain wins `r_d == d`).
/// - On Warp 7 (`tid in 224..256`), keeps QSA Lightning Indexer `d_idx_verify_stage` relocated
///   to the winning branch and recomputes the single completed 4-token `d_idx_k_cache` block (if
///   `first_t = 3 - (pos0 & 3)` lies in `1..=depth`).
#[inline(always)]
pub(crate) unsafe fn run_commit_tree_kv(cx: &Ctx) {
    if cx.is_barrier_walk() || cx.args == 0 || cx.bx >= 12 {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut qi_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") qi_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    if !tree2_verify_active(args_u) {
        return;
    }
    let win_path = arg_ptr::<u32>(args_u, W94_TREE2_WIN_PATH_PTR) as *const u32;
    let meta = arg_ptr::<u32>(args_u, super::fused::VGDN_ACCEPT_META) as *const u32;
    if win_path.is_null() || meta.is_null() {
        return;
    }
    let depth = (*meta).min(3);
    if depth == 0 {
        return;
    }
    let r1 = *win_path.add(1);
    let r2 = if depth >= 2 { *win_path.add(2) } else { 2u32 };
    let r3 = if depth >= 3 { *win_path.add(3) } else { 3u32 };
    let mv1 = depth >= 1 && r1 != 1 && r1 < 8;
    let mv2 = depth >= 2 && r2 != 2 && r2 < 8;
    let mv3 = depth >= 3 && r3 != 3 && r3 < 8;
    if !mv1 && !mv2 && !mv3 {
        return;
    }

    let posbank = arg_ptr::<i32>(args_u, P_POSBANK) as *const i32;
    if posbank.is_null() {
        return;
    }
    let pos0_i = *posbank;
    if pos0_i < 0 {
        return;
    }
    let pos0 = pos0_i as usize;
    let kv_pos = arg_u64(args_u, P_KVPOS) as usize;
    let cslot = arg_u64(args_u, P_CSLOT) as usize;
    let si = arg_u64(args_u, P_SI) as usize;
    let si_cbase = arg_u64(args_u, P_SICBASE) as usize;
    let pagetbl = arg_ptr::<u32>(args_u, P_PAGETBL) as *const u32;
    let max_pages = arg_u64(args_u, P_MAX_PAGES) as usize;
    if kv_pos == 0
        || cslot == 0
        || pos0 + (depth as usize) >= cslot
        || (mv1 && pos0 + (r1 as usize) >= cslot)
        || (mv2 && pos0 + (r2 as usize) >= cslot)
        || (mv3 && pos0 + (r3 as usize) >= cslot)
        || (!pagetbl.is_null() && max_pages == 0)
    {
        return;
    }

    let qi = qi_u as usize;

    // ---- 1. K8V4 cache relocation (`tid in 0..=200`, 100% coalesced, load-before-store) ----
    if tid_u <= 200 {
        let dtb = dt_u as *const u64;
        let kc_u = {
            let p = arg_u64(args_u, P_KCODE);
            if p != 0 {
                p
            } else if !dtb.is_null() {
                super::mg_ptr(dtb, super::qsa_kv::MG_D_KCODE as usize)
            } else {
                0
            }
        };
        let ks_u = {
            let p = arg_u64(args_u, P_KSCALE);
            if p != 0 {
                p
            } else if !dtb.is_null() {
                super::mg_ptr(dtb, super::qsa_kv::MG_D_KSCALE as usize)
            } else {
                0
            }
        };
        let vc_u = {
            let p = arg_u64(args_u, P_VCODE);
            if p != 0 {
                p
            } else if !dtb.is_null() {
                super::mg_ptr(dtb, super::qsa_kv::MG_D_VCODE as usize)
            } else {
                0
            }
        };
        let vs_u = {
            let p = arg_u64(args_u, P_VSCALE);
            if p != 0 {
                p
            } else if !dtb.is_null() {
                super::mg_ptr(dtb, super::qsa_kv::MG_D_VSCALE as usize)
            } else {
                0
            }
        };
        if kc_u != 0 && ks_u != 0 && vc_u != 0 && vs_u != 0 {
            let layer_cbase = if pagetbl.is_null() {
                qi * kv_pos + si_cbase
            } else {
                qi * kv_pos
            };
            let phys_slot = |lp: usize| -> usize {
                if pagetbl.is_null() {
                    layer_cbase + lp
                } else {
                    layer_cbase + kv_phys_pos(si, lp, cslot, pagetbl, max_pages)
                }
            };
            let s1 = if mv1 { phys_slot(pos0 + r1 as usize) } else { 0 };
            let d1 = if mv1 { phys_slot(pos0 + 1) } else { 0 };
            let s2 = if mv2 { phys_slot(pos0 + r2 as usize) } else { 0 };
            let d2 = if mv2 { phys_slot(pos0 + 2) } else { 0 };
            let s3 = if mv3 { phys_slot(pos0 + r3 as usize) } else { 0 };
            let d3 = if mv3 { phys_slot(pos0 + 3) } else { 0 };

            let (base_u, stride_bytes, elem_off) = if tid_u < 128 {
                (kc_u, 512usize, (tid_u as usize) * 4)
            } else if tid_u < 192 {
                (vc_u, 256usize, ((tid_u - 128) as usize) * 4)
            } else if tid_u < 200 {
                (vs_u, 32usize, ((tid_u - 192) as usize) * 4)
            } else {
                (ks_u, 4usize, 0usize)
            };
            let base = base_u as *mut u8;
            let v1 = if mv1 {
                *(base.add(s1 * stride_bytes + elem_off) as *const u32)
            } else {
                0u32
            };
            let v2 = if mv2 {
                *(base.add(s2 * stride_bytes + elem_off) as *const u32)
            } else {
                0u32
            };
            let v3 = if mv3 {
                *(base.add(s3 * stride_bytes + elem_off) as *const u32)
            } else {
                0u32
            };
            if mv1 {
                *(base.add(d1 * stride_bytes + elem_off) as *mut u32) = v1;
            }
            if mv2 {
                *(base.add(d2 * stride_bytes + elem_off) as *mut u32) = v2;
            }
            if mv3 {
                *(base.add(d3 * stride_bytes + elem_off) as *mut u32) = v3;
            }
        }
        return;
    }

    // ---- 2. Warp 7 (`tid in 224..256`): Lightning Indexer verify_stage + k_cache consistency ----
    if tid_u >= 224 && (arg_u64(args_u, AP_IDX_FLAGS) & 2) != 0 {
        let mut idx_args = args_u;
        let mut idx_qi = qi_u;
        let mut idx_lane = tid_u - 224;
        let mut idx_pos0 = pos0 as u32;
        let mut idx_meta = (depth & 3)
            | ((r1 & 7) << 2)
            | ((r2 & 7) << 5)
            | ((r3 & 7) << 8)
            | ((mv1 as u32) << 11)
            | ((mv2 as u32) << 12)
            | ((mv3 as u32) << 13);
        ptx_asm!(
            "",
            inout("+l") idx_args,
            inout("+r") idx_qi,
            inout("+r") idx_lane,
            inout("+r") idx_pos0,
            inout("+r") idx_meta,
            clobber("memory"),
        );

        let agents_p = arg_u64(idx_args, P_AGENTS) as usize;
        let agents = if agents_p > 0 {
            agents_p
        } else {
            arg_u64(idx_args, A_AGENTS) as usize
        };
        let si_i = arg_u64(idx_args, P_SI) as usize;
        let stage_buf = arg_ptr::<u16>(idx_args, AP_IDX_VERIFY_STAGE);
        if agents == 0 || si_i >= agents || stage_buf.is_null() {
            return;
        }
        let qi_i = idx_qi as usize;
        let lane = idx_lane as usize;
        let pos0_i = idx_pos0 as usize;
        let depth_i = (idx_meta & 3) as usize;
        let r1_i = ((idx_meta >> 2) & 7) as usize;
        let r2_i = ((idx_meta >> 5) & 7) as usize;
        let r3_i = ((idx_meta >> 8) & 7) as usize;
        let mv1_i = ((idx_meta >> 11) & 1) != 0;
        let mv2_i = ((idx_meta >> 12) & 1) != 0;
        let mv3_i = ((idx_meta >> 13) & 1) != 0;

        let stage_sess = stage_buf.add((qi_i * agents + si_i) * IDX_VERIFY_STAGE_U16_PER_ENTRY);
        let hdr = stage_sess as *const u32;
        let prev_p0 = *hdr.add(0) as usize;
        let prev_w = *hdr.add(1) as usize;
        if prev_p0 != pos0_i
            || prev_w == 0
            || prev_w > 8
            || (mv1_i && r1_i >= prev_w)
            || (mv2_i && r2_i >= prev_w)
            || (mv3_i && r3_i >= prev_w)
        {
            return;
        }

        // Load all moved BF16 lanes into registers BEFORE writing so relocation is 100% alias-free.
        let mut q = 0usize;
        while q < 4 {
            let off = lane + q * 32;
            let b1 = if mv1_i { *stage_sess.add(8 + r1_i * 128 + off) } else { 0u16 };
            let b2 = if mv2_i { *stage_sess.add(8 + r2_i * 128 + off) } else { 0u16 };
            let b3 = if mv3_i { *stage_sess.add(8 + r3_i * 128 + off) } else { 0u16 };
            if mv1_i {
                *stage_sess.add(8 + 1 * 128 + off) = b1;
            }
            if mv2_i {
                *stage_sess.add(8 + 2 * 128 + off) = b2;
            }
            if mv3_i {
                *stage_sess.add(8 + 3 * 128 + off) = b3;
            }
            q += 1;
        }

        // If the winning path completes a 4-token block (`first_t in 1..=depth`), recompute that
        // single `d_idx_k_cache` block using committed `tail_sess` + relocated `stage_sess[0..=depth]`.
        let first_t = 3usize - (pos0_i & 3);
        if first_t >= 1 && first_t <= depth_i {
            let kn_tab = arg_ptr::<u64>(idx_args, AP_IDX_KN_TAB) as *const u64;
            let kcache = arg_ptr::<u8>(idx_args, AP_IDX_KCACHE);
            let tail_buf = arg_ptr::<u16>(idx_args, AP_IDX_TAIL);
            let kv_pos_i = arg_u64(idx_args, P_KVPOS) as usize;
            let si_cbase_i = arg_u64(idx_args, P_SICBASE) as usize;
            let pagetbl_i = arg_ptr::<u32>(idx_args, P_PAGETBL) as *const u32;
            let max_pages_i = arg_u64(idx_args, P_MAX_PAGES) as usize;
            if !kn_tab.is_null()
                && !kcache.is_null()
                && !tail_buf.is_null()
                && (kv_pos_i & 3) == 0
                && (!pagetbl_i.is_null() || (si_cbase_i & 3) == 0)
            {
                let kn = *kn_tab.add(qi_i) as *const u16;
                if !kn.is_null() {
                    let tail_sess = tail_buf.add((qi_i * agents + si_i) * 3 * 128);
                    let p_end = pos0_i + first_t;
                    let block_id = p_end >> 2;
                    let first_pos = p_end - 3;
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;
                    let mut j = 0usize;
                    while j < 4 {
                        let tok_abs = first_pos + j;
                        let src_p = if tok_abs < pos0_i {
                            tail_sess.add((tok_abs & 3) * 128)
                        } else {
                            stage_sess.add(8 + (tok_abs - pos0_i) * 128)
                        };
                        s0 += bf16_u16_to_f32(*src_p.add(lane));
                        s1 += bf16_u16_to_f32(*src_p.add(lane + 32));
                        s2 += bf16_u16_to_f32(*src_p.add(lane + 64));
                        s3 += bf16_u16_to_f32(*src_p.add(lane + 96));
                        j += 1;
                    }
                    let m0 = bf16_round_f32(s0 * 0.25f32);
                    let m1 = bf16_round_f32(s1 * 0.25f32);
                    let m2 = bf16_round_f32(s2 * 0.25f32);
                    let m3 = bf16_round_f32(s3 * 0.25f32);
                    let (r0_v, r1_v, r2_v, r3_v) =
                        idx_norm_neox_rope_4(m0, m1, m2, m3, kn, lane, first_pos);
                    let phys_blk: usize = if pagetbl_i.is_null() {
                        (si_cbase_i >> 2) + block_id
                    } else {
                        let ppage = *pagetbl_i.add(si_i * max_pages_i + (block_id >> 7));
                        if ppage == u32::MAX {
                            ptx_asm!("trap;");
                        }
                        (ppage as usize) * 128 + (block_id & 127)
                    };
                    let dst = kcache.add((qi_i * (kv_pos_i >> 2) + phys_blk) * 128);
                    let p01 = super::prompt_mma::pm_cvt_e4m3x2(r0_v, r1_v);
                    let p23 = super::prompt_mma::pm_cvt_e4m3x2(r2_v, r3_v);
                    *dst.add(lane) = (p01 & 0xFF) as u8;
                    *dst.add(lane + 32) = (p01 >> 8) as u8;
                    *dst.add(lane + 64) = (p23 & 0xFF) as u8;
                    *dst.add(lane + 96) = (p23 >> 8) as u8;
                }
            }
        }
    }
}
