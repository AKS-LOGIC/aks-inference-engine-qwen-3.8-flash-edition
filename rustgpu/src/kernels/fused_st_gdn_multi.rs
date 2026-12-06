// Stage `gdn_multi` (id S_QKV = 5). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:2874-2968 (`fn gdn_multi_gemv` at 2875,
//   body 2876-2968; the two `static mut` LUT/FLAG at 2885-2886), duplicated not
//   modified. One launch fuses the GDN layer's QKV
//   (10240 rows), z/gate (6144), alpha (48) and beta (48) NVFP4 GEMVs and, in
//   the last-arriving CTA, the decay/beta squash for all 48 heads. Helpers it
//   calls are used unchanged: `warp::reduce_sum_f32` is the cuda_device one
//   (imported at main.rs:12; main.rs:121 is an unrelated CPU helper) and
//   `sigmoid` is rustgpu/src/main.rs:179.
// Host call site: crates/engine/src/native_engine.rs:3617 (`unsafe fn
//   gdn_multi`, body 3617-3655), launched at :3639 (weight-stream arm) /
//   :3649 (plain arm) as cfg1((n_ctas,1,1),(32,4,1)) with
//   n_ctas = (10240+6144+48+48).div_ceil(4) = 4120. Reached from `gdn_cert`
//   :8888 (tstage idx 33) on the GDN branch of `attn_stages` (QSA layers use
//   is_qsa = (l+1)%4 == 0 at :8670 and take :8712; the GDN arm calls `gdn_cert`
//   at :8808); serial twin `gdn_multi(model, g_idx)` in the AKS_GDN_LIMIT dump
//   seam at :11142.
// ENV/FLAG ARM (oracle must pin `AKS_PDL_PREFETCH`): the host has TWO arms and
//   they are the SAME kernel - `model.f_gdn_multi` = PTX entry `gdn_multi_gemv`
//   (loaded at native_engine.rs:2092) - at the SAME grid (n_ctas,1,1) and block
//   (32,4,1) with the SAME 26 operands in the SAME order (:3625-3638 vs
//   :3642-3649). `weight_stream` only (a) issues two read-only L2-warming
//   launches of the qkv/z weight bytes (`prefetch_weight`, :1061-1067: 188x256
//   into a sink, gated on `w.len() >= 1 MiB`, results discarded) and (b) sets
//   CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION via `launch_ex`
//   (:8468). Neither touches an output the port reproduces, and the fused
//   ABI replaces the PDL handoff with the `stage_sync` boundary, so this stage
//   needs NO second body: `AKS_PDL_PREFETCH=0` and `=1` must both bit-match it.
//   There is no persistent-grid twin here (unlike the MoE/out-proj GEMVs, whose
//   `ws.config.grid()` can shrink the grid - `gdn_multi` passes a fixed n_ctas
//   in both arms).
// Per-layer: `l` is the layer index. The original host maps it to the GDN layer
//   g = l - (if l >= 3 { (l+1)/4 } else { 0 }) (:8887) and indexes every
//   per-layer weight/scalar bank with g. This stage returns immediately on QSA
//   layers so the fused layer loop may call it unconditionally; only GDN layers
//   touch the arrival counter / o2 / o3 epilogue.
// ARG PLAN (slot -> host expression that produces the value), base = 5*64 = 320:
//   320 A_W0    -> device u64[36]: cm.gdn_qkv[i].device_ptr()      (u8, NVFP4)
//   321 A_W0_S  -> device u64[36]: cm.gdn_qkv_s[i].device_ptr()    (u8 scales)
//   322 A_W1    -> device u64[36]: cm.gdn_z[i].device_ptr()
//   323 A_W1_S  -> device u64[36]: cm.gdn_z_s[i].device_ptr()
//   324 A_W2    -> device u64[36]: cm.gdn_alpha[i].device_ptr()
//   325 A_W2_S  -> device u64[36]: cm.gdn_alpha_s[i].device_ptr()
//   326 A_W3    -> device u64[36]: cm.gdn_beta[i].device_ptr()
//   327 A_W3_S  -> device u64[36]: cm.gdn_beta_s[i].device_ptr()
//                   (36 = GDN_LAYERS; the body only ever reads entry g, 0..35)
//   328 A_O0    -> model.d_qkv.device_ptr()      f32 [10240] (qkv out)
//   329 A_O1    -> model.d_z.device_ptr()        f32 [6144]  (gate out)
//   330 A_O2    -> model.d_alpha.device_ptr()    f32 [48]    (alpha out)
//   331 A_O3    -> model.d_beta.device_ptr()     f32 [48]    (beta out)
//   332 A_X     -> model.d_cur.device_ptr()      f32 [2560]  (GEMV input)
//   333 A_ALOG  -> model.d_a_log.device_ptr()    f32, base of the whole array;
//                   the body offsets by g*48 (host used slice(g*48..g*48+48))
//   334 A_DTBIAS-> model.d_dt_bias.device_ptr()  f32, same g*48 offset rule
//   335 A_DECAY -> model.d_decay.device_ptr()    f32 [48]
//   336 A_BS    -> model.d_beta_s.device_ptr()   f32 [48] (sigmoid(beta))
//   337 A_CTR   -> model.d_gdn_ctr.device_ptr()  u32 [1], must start at 0
//                   (graph_cache::alloc_zeros, native_engine.rs:2509); the last
//                   arrival resets it, so it is 0 at every stage exit
//   338 A_NCTAS -> 4120u64                       (the original n_ctas arg)
//   339 A_NHEAD -> 48u64                         (n_heads)
//   340 A_M0    -> 10240u64
//   341 A_M1    -> 6144u64
//   342 A_M2    -> 48u64
//   343 A_M3    -> 48u64
//   344 A_K     -> 2560u64
// GRID (4120, 1) — the original (n_ctas,1,1); BLOCK 128 — the original is
//   (32,4,1), so threads 128..255 exit in the NVFP4 arm and every original
//   thread::sync_threads() is cx.sync_n(128). MXFP8 decode and prefill/verify
//   run all 256 threads (`ARENA_W_GDN_MULTI = (0, 4352)`).
use super::fused::{Ctx, FUSED_CTAS};
use super::*;

/// Original launch grid: n_ctas = (10240 + 6144 + 48 + 48).div_ceil(4) = 4120.
pub const GRID: (u32, u32) = (4120, 1);
/// NVFP4 blockDim (32, 4, 1) = 128 threads; MXFP8 decode and all prefill/verify
/// arms run all FUSED_THREADS = 256 threads (8 warps/CTA).
pub const BLOCK: usize = 128;
/// Declared arena window for `gdn_multi` (`WIDE_W_ABI_CONTRACT.md` §3.3: `4,800`w <= `6,144`w).
/// - Decode (`run`): `[0..284)` + `ARENA_W_X_STAGE` `[3584..6144)`.
/// - Prefill/Verify (`<= 16` rows): `[0..4416)`.
/// - Wide-`W` Module A `QMMA.SF` (`64x128x32, NS=3`): `19,200 B` = `4,800` words (`<= 6,144`).
pub const SH_F32: usize = 4800;
/// Word offset of the cut-D 4-stream pointer table (4-byte aligned via u32 halves).
const TBL: usize = 40;
/// Word offset after `tbl[24]` (`[40..64)`) for MXFP8 scratch / staging.
const MX_SH_BASE: usize = 64;
/// Decode MXFP8 max local rows/CTA (`ceil(16480 / 376) = 44`) and 512B chunks (`2560 / 512 = 5`).
const DEC_MAX_LOCAL_ROWS: usize = 44;
const DEC_MAX_CHUNKS: usize = 5;

const BASE: usize = super::fused::S_QKV as usize * super::fused::ARG_STRIDE;
const A_W0: usize = BASE + 0;
const A_W0_S: usize = BASE + 1;
const A_O0: usize = BASE + 8;
const A_O2: usize = BASE + 10;
const A_O3: usize = BASE + 11;
const A_X: usize = BASE + 12;
const A_ALOG: usize = BASE + 13;
const A_DTBIAS: usize = BASE + 14;
const A_DECAY: usize = BASE + 15;
const A_BS: usize = BASE + 16;
const A_CTR: usize = BASE + 17;
const A_NCTAS: usize = BASE + 18;
const A_NHEAD: usize = BASE + 19;
const A_M0: usize = BASE + 20;
const A_M1: usize = BASE + 21;
const A_M2: usize = BASE + 22;
const A_M3: usize = BASE + 23;
const A_K: usize = BASE + 24;
const WT_STRIDE: usize = 84;
const WT_TRUNK_MXFP8: usize = 83;

/// Cut D: slot `s` (0..12) of the arena pointer table occupies two u32 words at
/// `TBL + 2s` (low) and `TBL + 2s + 1` (high). Every access is 4-byte aligned,
/// which is all a `.align 4` shared arena guarantees. Little-endian GPU, so low
/// half first reproduces the pointer bit-for-bit.
#[inline(always)]
unsafe fn tbl_put(base: *mut u32, s: usize, ptr: u64) {
    *base.add(s * 2) = ptr as u32;
    *base.add(s * 2 + 1) = (ptr >> 32) as u32;
}

#[inline(always)]
unsafe fn tbl_get(base: *const u32, s: usize) -> u64 {
    (*base.add(s * 2) as u64) | ((*base.add(s * 2 + 1) as u64) << 32)
}

/// Cache-streaming 16 B global load (`ld.global.cs.v4.u32`) for 1-pass streaming weights & scales.
use super::w_ldg_v4 as ld_nc_v4_u32;

/// Cache-streaming 8 B global load (`ld.global.cs.v2.u32`) for 1-pass 8-byte scale runs.
#[inline(always)]
unsafe fn ld_nc_v2_u32(p: *const u32) -> (u32, u32) {
    let a: u32;
    let b: u32;
    unsafe {
        ptx_asm!(
            "ld.global.cs.v2.u32 {%0,%1}, [%2];",
            out("=r") a, out("=r") b,
            in("l") p,
        );
    }
    (a, b)
}

/// Cache-streaming 4 B global load (`ld.global.cs.u32`) for coalesced 4-byte scale words.
#[inline(always)]
unsafe fn ld_nc_u32(p: *const u32) -> u32 {
    let a: u32;
    unsafe {
        ptx_asm!(
            "ld.global.cs.u32 %0, [%1];",
            out("=r") a,
            in("l") p,
        );
    }
    a
}

/// Two adjacent even-aligned operand slots `(s, s+1)` read via one 16 B `ld_v4_u32`.
#[inline(always)]
unsafe fn blob_pair(cx: &Ctx, slot: usize, wide: bool) -> (u64, u64) {
    if wide {
        let p = (cx.args + slot as u64 * 8) as *const u32;
        let (a, b, c, d) = ld_v4_u32(p);
        (
            (a as u64) | ((b as u64) << 32),
            (c as u64) | ((d as u64) << 32),
        )
    } else {
        (cx.a64(slot), cx.a64(slot + 1))
    }
}

#[inline(always)]
fn ue8m0_to_f32(sb: u8) -> f32 {
    if sb == 0 {
        f32::from_bits(1u32 << 22)
    } else if sb >= 255 {
        0.0f32
    } else {
        f32::from_bits((sb as u32) << 23)
    }
}

/// Hardware E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
/// Compliant `DevelopingDad-plan11-pristine` MXFP8 weights saturate at 0x7E/0xFE
/// (`<= 448.0`), matching `mma.sync...e4m3` directly with zero branch overhead.
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_hw(four: u32) -> (f32, f32, f32, f32) {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
               .reg .b32 %%f2a, %%f2b; \
               .reg .f32 %%fa, %%fb, %%fc, %%fd; \
               mov.b32 {%%hlo, %%hhi}, %4; \
               cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
               cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
               mov.b32 {%%h0, %%h1}, %%f2a; \
               mov.b32 {%%h2, %%h3}, %%f2b; \
               cvt.f32.f16 %%fa, %%h0; \
               cvt.f32.f16 %%fb, %%h1; \
               cvt.f32.f16 %%fc, %%h2; \
               cvt.f32.f16 %%fd, %%h3; \
               mov.b32 %0, %%fa; \
               mov.b32 %1, %%fb; \
               mov.b32 %2, %%fc; \
               mov.b32 %3, %%fd; }",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("r") four,
        );
    }
    (
        f32::from_bits(a),
        f32::from_bits(b),
        f32::from_bits(c),
        f32::from_bits(d),
    )
}

/// Direct `=f` hardware E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`,
/// zero redundant `.b32` output move).
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_f(four: u32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    unsafe {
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
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") four,
        );
    }
    (a, b, c, d)
}

/// Stage-6 raw-`u64` first 16-element half (`0, 256, 512, 768` B) of dual-row-pair E4M3 x FP32
/// dot product: unpacks `(q as u32, (q >> 32) as u32)` strictly at consumption time after
/// hoisting `LDS.128`, eliminating `LDG.256 -> MOV` scoreboard stalls (`0`-ULP identical to
/// `dot16_e4m3_pair_lo`).
#[inline(always)]
unsafe fn dot16_e4m3_pair_lo_u64(
    a01: u64,
    a23: u64,
    b01: u64,
    b23: u64,
    xb_s: u32,
) -> (f32, f32) {
    let (x0, x1, x2, x3): (f32, f32, f32, f32);
    let (x4, x5, x6, x7): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3,
        in("r") xb_s,
    );
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+256];",
        out("=f") x4, out("=f") x5, out("=f") x6, out("=f") x7,
        in("r") xb_s,
    );
    let (fa0, fa1, fa2, fa3) = e4m3x4_to_f32x4_f(a01 as u32);
    let mut da = fa0 * x0;
    da = fa1.mul_add(x1, da);
    da = fa2.mul_add(x2, da);
    da = fa3.mul_add(x3, da);
    let (fb0, fb1, fb2, fb3) = e4m3x4_to_f32x4_f(b01 as u32);
    let mut db = fb0 * x0;
    db = fb1.mul_add(x1, db);
    db = fb2.mul_add(x2, db);
    db = fb3.mul_add(x3, db);

    let (x8, x9, x10, x11): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+512];",
        out("=f") x8, out("=f") x9, out("=f") x10, out("=f") x11,
        in("r") xb_s,
    );
    let (fa4, fa5, fa6, fa7) = e4m3x4_to_f32x4_f((a01 >> 32) as u32);
    da = fa4.mul_add(x4, da);
    da = fa5.mul_add(x5, da);
    da = fa6.mul_add(x6, da);
    da = fa7.mul_add(x7, da);
    let (fb4, fb5, fb6, fb7) = e4m3x4_to_f32x4_f((b01 >> 32) as u32);
    db = fb4.mul_add(x4, db);
    db = fb5.mul_add(x5, db);
    db = fb6.mul_add(x6, db);
    db = fb7.mul_add(x7, db);

    let (x12, x13, x14, x15): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+768];",
        out("=f") x12, out("=f") x13, out("=f") x14, out("=f") x15,
        in("r") xb_s,
    );
    let (fa8, fa9, fa10, fa11) = e4m3x4_to_f32x4_f(a23 as u32);
    da = fa8.mul_add(x8, da);
    da = fa9.mul_add(x9, da);
    da = fa10.mul_add(x10, da);
    da = fa11.mul_add(x11, da);
    let (fb8, fb9, fb10, fb11) = e4m3x4_to_f32x4_f(b23 as u32);
    db = fb8.mul_add(x8, db);
    db = fb9.mul_add(x9, db);
    db = fb10.mul_add(x10, db);
    db = fb11.mul_add(x11, db);

    let (fa12, fa13, fa14, fa15) = e4m3x4_to_f32x4_f((a23 >> 32) as u32);
    da = fa12.mul_add(x12, da);
    da = fa13.mul_add(x13, da);
    da = fa14.mul_add(x14, da);
    da = fa15.mul_add(x15, da);
    let (fb12, fb13, fb14, fb15) = e4m3x4_to_f32x4_f((b23 >> 32) as u32);
    db = fb12.mul_add(x12, db);
    db = fb13.mul_add(x13, db);
    db = fb14.mul_add(x14, db);
    db = fb15.mul_add(x15, db);
    (da, db)
}

/// Stage-6 raw-`u64` second 16-element half (`1024..1792` B) of dual-row-pair E4M3 x FP32 dot product.
#[inline(always)]
unsafe fn dot16_e4m3_pair_hi_u64(
    a45: u64,
    a67: u64,
    b45: u64,
    b67: u64,
    xb_s: u32,
) -> (f32, f32) {
    let (y0, y1, y2, y3): (f32, f32, f32, f32);
    let (y4, y5, y6, y7): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1024];",
        out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3,
        in("r") xb_s,
    );
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1280];",
        out("=f") y4, out("=f") y5, out("=f") y6, out("=f") y7,
        in("r") xb_s,
    );
    let (ga0, ga1, ga2, ga3) = e4m3x4_to_f32x4_f(a45 as u32);
    let mut da = ga0 * y0;
    da = ga1.mul_add(y1, da);
    da = ga2.mul_add(y2, da);
    da = ga3.mul_add(y3, da);
    let (gb0, gb1, gb2, gb3) = e4m3x4_to_f32x4_f(b45 as u32);
    let mut db = gb0 * y0;
    db = gb1.mul_add(y1, db);
    db = gb2.mul_add(y2, db);
    db = gb3.mul_add(y3, db);

    let (y8, y9, y10, y11): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1536];",
        out("=f") y8, out("=f") y9, out("=f") y10, out("=f") y11,
        in("r") xb_s,
    );
    let (ga4, ga5, ga6, ga7) = e4m3x4_to_f32x4_f((a45 >> 32) as u32);
    da = ga4.mul_add(y4, da);
    da = ga5.mul_add(y5, da);
    da = ga6.mul_add(y6, da);
    da = ga7.mul_add(y7, da);
    let (gb4, gb5, gb6, gb7) = e4m3x4_to_f32x4_f((b45 >> 32) as u32);
    db = gb4.mul_add(y4, db);
    db = gb5.mul_add(y5, db);
    db = gb6.mul_add(y6, db);
    db = gb7.mul_add(y7, db);

    let (y12, y13, y14, y15): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1792];",
        out("=f") y12, out("=f") y13, out("=f") y14, out("=f") y15,
        in("r") xb_s,
    );
    let (ga8, ga9, ga10, ga11) = e4m3x4_to_f32x4_f(a67 as u32);
    da = ga8.mul_add(y8, da);
    da = ga9.mul_add(y9, da);
    da = ga10.mul_add(y10, da);
    da = ga11.mul_add(y11, da);
    let (gb8, gb9, gb10, gb11) = e4m3x4_to_f32x4_f(b67 as u32);
    db = gb8.mul_add(y8, db);
    db = gb9.mul_add(y9, db);
    db = gb10.mul_add(y10, db);
    db = gb11.mul_add(y11, db);

    let (ga12, ga13, ga14, ga15) = e4m3x4_to_f32x4_f((a67 >> 32) as u32);
    da = ga12.mul_add(y12, da);
    da = ga13.mul_add(y13, da);
    da = ga14.mul_add(y14, da);
    da = ga15.mul_add(y15, da);
    let (gb12, gb13, gb14, gb15) = e4m3x4_to_f32x4_f((b67 >> 32) as u32);
    db = gb12.mul_add(y12, db);
    db = gb13.mul_add(y13, db);
    db = gb14.mul_add(y14, db);
    db = gb15.mul_add(y15, db);
    (da, db)
}

/// Stage-6 raw-`u64` single-row first 16-element half (`0..768` B).
#[inline(always)]
unsafe fn dot16_e4m3_single_lo_u64(a01: u64, a23: u64, xb_s: u32) -> f32 {
    let (x0, x1, x2, x3): (f32, f32, f32, f32);
    let (x4, x5, x6, x7): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];",
        out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3,
        in("r") xb_s,
    );
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+256];",
        out("=f") x4, out("=f") x5, out("=f") x6, out("=f") x7,
        in("r") xb_s,
    );
    let (fa0, fa1, fa2, fa3) = e4m3x4_to_f32x4_f(a01 as u32);
    let mut da = fa0 * x0;
    da = fa1.mul_add(x1, da);
    da = fa2.mul_add(x2, da);
    da = fa3.mul_add(x3, da);

    let (x8, x9, x10, x11): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+512];",
        out("=f") x8, out("=f") x9, out("=f") x10, out("=f") x11,
        in("r") xb_s,
    );
    let (fa4, fa5, fa6, fa7) = e4m3x4_to_f32x4_f((a01 >> 32) as u32);
    da = fa4.mul_add(x4, da);
    da = fa5.mul_add(x5, da);
    da = fa6.mul_add(x6, da);
    da = fa7.mul_add(x7, da);

    let (x12, x13, x14, x15): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+768];",
        out("=f") x12, out("=f") x13, out("=f") x14, out("=f") x15,
        in("r") xb_s,
    );
    let (fa8, fa9, fa10, fa11) = e4m3x4_to_f32x4_f(a23 as u32);
    da = fa8.mul_add(x8, da);
    da = fa9.mul_add(x9, da);
    da = fa10.mul_add(x10, da);
    da = fa11.mul_add(x11, da);

    let (fa12, fa13, fa14, fa15) = e4m3x4_to_f32x4_f((a23 >> 32) as u32);
    da = fa12.mul_add(x12, da);
    da = fa13.mul_add(x13, da);
    da = fa14.mul_add(x14, da);
    da = fa15.mul_add(x15, da);
    da
}

/// Stage-6 raw-`u64` single-row second 16-element half (`1024..1792` B).
#[inline(always)]
unsafe fn dot16_e4m3_single_hi_u64(a45: u64, a67: u64, xb_s: u32) -> f32 {
    let (y0, y1, y2, y3): (f32, f32, f32, f32);
    let (y4, y5, y6, y7): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1024];",
        out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3,
        in("r") xb_s,
    );
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1280];",
        out("=f") y4, out("=f") y5, out("=f") y6, out("=f") y7,
        in("r") xb_s,
    );
    let (ga0, ga1, ga2, ga3) = e4m3x4_to_f32x4_f(a45 as u32);
    let mut da = ga0 * y0;
    da = ga1.mul_add(y1, da);
    da = ga2.mul_add(y2, da);
    da = ga3.mul_add(y3, da);

    let (y8, y9, y10, y11): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1536];",
        out("=f") y8, out("=f") y9, out("=f") y10, out("=f") y11,
        in("r") xb_s,
    );
    let (ga4, ga5, ga6, ga7) = e4m3x4_to_f32x4_f((a45 >> 32) as u32);
    da = ga4.mul_add(y4, da);
    da = ga5.mul_add(y5, da);
    da = ga6.mul_add(y6, da);
    da = ga7.mul_add(y7, da);

    let (y12, y13, y14, y15): (f32, f32, f32, f32);
    ptx_asm!(
        "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1792];",
        out("=f") y12, out("=f") y13, out("=f") y14, out("=f") y15,
        in("r") xb_s,
    );
    let (ga8, ga9, ga10, ga11) = e4m3x4_to_f32x4_f(a67 as u32);
    da = ga8.mul_add(y8, da);
    da = ga9.mul_add(y9, da);
    da = ga10.mul_add(y10, da);
    da = ga11.mul_add(y11, da);

    let (ga12, ga13, ga14, ga15) = e4m3x4_to_f32x4_f((a67 >> 32) as u32);
    da = ga12.mul_add(y12, da);
    da = ga13.mul_add(y13, da);
    da = ga14.mul_add(y14, da);
    da = ga15.mul_add(y15, da);
    da
}

/// Stage-7F single-row first 16-element half (`0, 256, 512, 768` B) across up to `4` contiguous
/// tokens (`rem_toks >= 1`): unpacks each `e4m3x4` (`4` weights = `4` f32 GPRs) ONCE per `q = 0..4`
/// and reuses it across all active tokens (`4x` fewer `F2FP`/`HADD2` ops vs 1-token sequential,
/// strict `0`-ULP identical left-to-right FMA order to `dot16_e4m3_single_lo_u64`).
#[inline(always)]
unsafe fn dot16_e4m3_single_lo_tok4_u64(
    a01: u64,
    a23: u64,
    xb_s: u32,
    rem_toks: u32,
) -> (f32, f32, f32, f32) {
    let mut d0;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    {
        let (f0, f1, f2, f3) = e4m3x4_to_f32x4_f(a01 as u32);
        let (x0, x1, x2, x3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
        d0 = f0 * x0;
        d0 = f1.mul_add(x1, d0);
        d0 = f2.mul_add(x2, d0);
        d0 = f3.mul_add(x3, d0);
        if rem_toks > 1 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+2048];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d1 = f0 * x0;
            d1 = f1.mul_add(x1, d1);
            d1 = f2.mul_add(x2, d1);
            d1 = f3.mul_add(x3, d1);
        }
        if rem_toks > 2 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+4096];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d2 = f0 * x0;
            d2 = f1.mul_add(x1, d2);
            d2 = f2.mul_add(x2, d2);
            d2 = f3.mul_add(x3, d2);
        }
        if rem_toks > 3 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+6144];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d3 = f0 * x0;
            d3 = f1.mul_add(x1, d3);
            d3 = f2.mul_add(x2, d3);
            d3 = f3.mul_add(x3, d3);
        }
    }
    {
        let (f0, f1, f2, f3) = e4m3x4_to_f32x4_f((a01 >> 32) as u32);
        let (x0, x1, x2, x3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+256];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
        d0 = f0.mul_add(x0, d0);
        d0 = f1.mul_add(x1, d0);
        d0 = f2.mul_add(x2, d0);
        d0 = f3.mul_add(x3, d0);
        if rem_toks > 1 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+2304];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d1 = f0.mul_add(x0, d1);
            d1 = f1.mul_add(x1, d1);
            d1 = f2.mul_add(x2, d1);
            d1 = f3.mul_add(x3, d1);
        }
        if rem_toks > 2 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+4352];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d2 = f0.mul_add(x0, d2);
            d2 = f1.mul_add(x1, d2);
            d2 = f2.mul_add(x2, d2);
            d2 = f3.mul_add(x3, d2);
        }
        if rem_toks > 3 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+6400];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d3 = f0.mul_add(x0, d3);
            d3 = f1.mul_add(x1, d3);
            d3 = f2.mul_add(x2, d3);
            d3 = f3.mul_add(x3, d3);
        }
    }
    {
        let (f0, f1, f2, f3) = e4m3x4_to_f32x4_f(a23 as u32);
        let (x0, x1, x2, x3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+512];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
        d0 = f0.mul_add(x0, d0);
        d0 = f1.mul_add(x1, d0);
        d0 = f2.mul_add(x2, d0);
        d0 = f3.mul_add(x3, d0);
        if rem_toks > 1 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+2560];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d1 = f0.mul_add(x0, d1);
            d1 = f1.mul_add(x1, d1);
            d1 = f2.mul_add(x2, d1);
            d1 = f3.mul_add(x3, d1);
        }
        if rem_toks > 2 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+4608];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d2 = f0.mul_add(x0, d2);
            d2 = f1.mul_add(x1, d2);
            d2 = f2.mul_add(x2, d2);
            d2 = f3.mul_add(x3, d2);
        }
        if rem_toks > 3 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+6656];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d3 = f0.mul_add(x0, d3);
            d3 = f1.mul_add(x1, d3);
            d3 = f2.mul_add(x2, d3);
            d3 = f3.mul_add(x3, d3);
        }
    }
    {
        let (f0, f1, f2, f3) = e4m3x4_to_f32x4_f((a23 >> 32) as u32);
        let (x0, x1, x2, x3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+768];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
        d0 = f0.mul_add(x0, d0);
        d0 = f1.mul_add(x1, d0);
        d0 = f2.mul_add(x2, d0);
        d0 = f3.mul_add(x3, d0);
        if rem_toks > 1 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+2816];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d1 = f0.mul_add(x0, d1);
            d1 = f1.mul_add(x1, d1);
            d1 = f2.mul_add(x2, d1);
            d1 = f3.mul_add(x3, d1);
        }
        if rem_toks > 2 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+4864];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d2 = f0.mul_add(x0, d2);
            d2 = f1.mul_add(x1, d2);
            d2 = f2.mul_add(x2, d2);
            d2 = f3.mul_add(x3, d2);
        }
        if rem_toks > 3 {
            let (x0, x1, x2, x3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+6912];", out("=f") x0, out("=f") x1, out("=f") x2, out("=f") x3, in("r") xb_s);
            d3 = f0.mul_add(x0, d3);
            d3 = f1.mul_add(x1, d3);
            d3 = f2.mul_add(x2, d3);
            d3 = f3.mul_add(x3, d3);
        }
    }
    (d0, d1, d2, d3)
}

/// Stage-7F single-row second 16-element half (`1024, 1280, 1536, 1792` B) across up to `4`
/// contiguous tokens (`rem_toks >= 1`), strict `0`-ULP identical to `dot16_e4m3_single_hi_u64`.
#[inline(always)]
unsafe fn dot16_e4m3_single_hi_tok4_u64(
    a45: u64,
    a67: u64,
    xb_s: u32,
    rem_toks: u32,
) -> (f32, f32, f32, f32) {
    let mut d0;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    {
        let (g0, g1, g2, g3) = e4m3x4_to_f32x4_f(a45 as u32);
        let (y0, y1, y2, y3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1024];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
        d0 = g0 * y0;
        d0 = g1.mul_add(y1, d0);
        d0 = g2.mul_add(y2, d0);
        d0 = g3.mul_add(y3, d0);
        if rem_toks > 1 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+3072];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d1 = g0 * y0;
            d1 = g1.mul_add(y1, d1);
            d1 = g2.mul_add(y2, d1);
            d1 = g3.mul_add(y3, d1);
        }
        if rem_toks > 2 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+5120];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d2 = g0 * y0;
            d2 = g1.mul_add(y1, d2);
            d2 = g2.mul_add(y2, d2);
            d2 = g3.mul_add(y3, d2);
        }
        if rem_toks > 3 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+7168];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d3 = g0 * y0;
            d3 = g1.mul_add(y1, d3);
            d3 = g2.mul_add(y2, d3);
            d3 = g3.mul_add(y3, d3);
        }
    }
    {
        let (g0, g1, g2, g3) = e4m3x4_to_f32x4_f((a45 >> 32) as u32);
        let (y0, y1, y2, y3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1280];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
        d0 = g0.mul_add(y0, d0);
        d0 = g1.mul_add(y1, d0);
        d0 = g2.mul_add(y2, d0);
        d0 = g3.mul_add(y3, d0);
        if rem_toks > 1 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+3328];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d1 = g0.mul_add(y0, d1);
            d1 = g1.mul_add(y1, d1);
            d1 = g2.mul_add(y2, d1);
            d1 = g3.mul_add(y3, d1);
        }
        if rem_toks > 2 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+5376];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d2 = g0.mul_add(y0, d2);
            d2 = g1.mul_add(y1, d2);
            d2 = g2.mul_add(y2, d2);
            d2 = g3.mul_add(y3, d2);
        }
        if rem_toks > 3 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+7424];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d3 = g0.mul_add(y0, d3);
            d3 = g1.mul_add(y1, d3);
            d3 = g2.mul_add(y2, d3);
            d3 = g3.mul_add(y3, d3);
        }
    }
    {
        let (g0, g1, g2, g3) = e4m3x4_to_f32x4_f(a67 as u32);
        let (y0, y1, y2, y3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1536];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
        d0 = g0.mul_add(y0, d0);
        d0 = g1.mul_add(y1, d0);
        d0 = g2.mul_add(y2, d0);
        d0 = g3.mul_add(y3, d0);
        if rem_toks > 1 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+3584];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d1 = g0.mul_add(y0, d1);
            d1 = g1.mul_add(y1, d1);
            d1 = g2.mul_add(y2, d1);
            d1 = g3.mul_add(y3, d1);
        }
        if rem_toks > 2 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+5632];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d2 = g0.mul_add(y0, d2);
            d2 = g1.mul_add(y1, d2);
            d2 = g2.mul_add(y2, d2);
            d2 = g3.mul_add(y3, d2);
        }
        if rem_toks > 3 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+7680];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d3 = g0.mul_add(y0, d3);
            d3 = g1.mul_add(y1, d3);
            d3 = g2.mul_add(y2, d3);
            d3 = g3.mul_add(y3, d3);
        }
    }
    {
        let (g0, g1, g2, g3) = e4m3x4_to_f32x4_f((a67 >> 32) as u32);
        let (y0, y1, y2, y3): (f32, f32, f32, f32);
        ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1792];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
        d0 = g0.mul_add(y0, d0);
        d0 = g1.mul_add(y1, d0);
        d0 = g2.mul_add(y2, d0);
        d0 = g3.mul_add(y3, d0);
        if rem_toks > 1 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+3840];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d1 = g0.mul_add(y0, d1);
            d1 = g1.mul_add(y1, d1);
            d1 = g2.mul_add(y2, d1);
            d1 = g3.mul_add(y3, d1);
        }
        if rem_toks > 2 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+5888];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d2 = g0.mul_add(y0, d2);
            d2 = g1.mul_add(y1, d2);
            d2 = g2.mul_add(y2, d2);
            d2 = g3.mul_add(y3, d2);
        }
        if rem_toks > 3 {
            let (y0, y1, y2, y3): (f32, f32, f32, f32);
            ptx_asm!("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+7936];", out("=f") y0, out("=f") y1, out("=f") y2, out("=f") y3, in("r") xb_s);
            d3 = g0.mul_add(y0, d3);
            d3 = g1.mul_add(y1, d3);
            d3 = g2.mul_add(y2, d3);
            d3 = g3.mul_add(y3, d3);
        }
    }
    (d0, d1, d2, d3)
}

/// Stage-7F combined 32-element E4M3 x FP32 unscaled dot across up to `4` contiguous tokens
/// (`0`-ULP exact `lo + hi` split, `4x` fewer `F2FP`/`HADD2` ops, `<= 24` peak temp GPRs).
/// Splits `lo` (`w.0, w.1`) and `hi` (`w.2, w.3`) across an opaque CTA-uniform SMEM branch
/// (`gdn_sh_ld_u32(nr_sh_s) != 0`, always taken when `rem_toks >= 1`) so `ptxas` cannot
/// interleave `hi`'s 16 unpacked `f32` weights + `LDS.128` batch into `lo` (`-16..22` GPRs).
#[inline(always)]
unsafe fn dot16_e4m3_single_tok4_u64(
    w: (u64, u64, u64, u64),
    xb_s: u32,
    rem_toks: u32,
    nr_sh_s: u32,
) -> (f32, f32, f32, f32) {
    let (lo0, lo1, lo2, lo3) = dot16_e4m3_single_lo_tok4_u64(w.0, w.1, xb_s, rem_toks);
    let (hi0, hi1, hi2, hi3) = if gdn_sh_ld_u32(nr_sh_s) != 0 {
        dot16_e4m3_single_hi_tok4_u64(w.2, w.3, xb_s, rem_toks)
    } else {
        (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    };
    (lo0 + hi0, lo1 + hi1, lo2 + hi2, lo3 + hi3)
}

/// Stage `tbl[0..16]` and transposed `x_sh` (`ARENA_W_X_STAGE`) once per CTA + single `bar.sync`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_gdn_x_and_tbl(
    args_u: u64,
    g_layer: usize,
    tid_u: u32,
    kk: u32,
    x: *const f32,
    tbl: *mut u32,
    x_sh_s: u32,
    stage_x: bool,
) {
    if tid_u == 0 {
        let mut p = 0usize;
        while p < 4 {
            let wp_tbl = *((args_u + ((A_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
            let sp_tbl = *((args_u + ((A_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
            tbl_put(tbl, p * 2, *wp_tbl.add(g_layer));
            tbl_put(tbl, p * 2 + 1, *sp_tbl.add(g_layer));
            p += 1;
        }
    }
    if stage_x {
        let xwide_st = (x as usize) % 16 == 0;
        let n_v4 = kk >> 2;
        let mut i4 = tid_u;
        while i4 < n_v4 {
            let base = (i4 << 2) as usize;
            let (a0, a1, a2, a3) = if xwide_st {
                ld_v4_u32(x.add(base) as *const u32)
            } else {
                (
                    (*x.add(base)).to_bits(),
                    (*x.add(base + 1)).to_bits(),
                    (*x.add(base + 2)).to_bits(),
                    (*x.add(base + 3)).to_bits(),
                )
            };
            let kc_st = i4 >> 7;
            let sl_st = (i4 >> 3) & 15;
            let q_st = i4 & 7;
            let dst_off = ((kc_st << 9) | (q_st << 6) | (sl_st << 2)) << 2;
            super::sts_v4_u32_s(x_sh_s + dst_off, a0, a1, a2, a3);
            i4 += super::fused::FUSED_THREADS as u32;
        }
    }
    ptx_asm!(
        "bar.sync 0, %0;",
        in("r") super::fused::FUSED_THREADS as u32,
        clobber("memory"),
    );
}

/// 4-way interleaved warp butterfly reduction matching `warp::reduce_sum_f32` tree order.
#[inline(always)]
unsafe fn warp_reduce4_sum_f32(
    mut a0: f32,
    mut a1: f32,
    mut a2: f32,
    mut a3: f32,
) -> (f32, f32, f32, f32) {
    a0 += warp::shuffle_xor_f32(a0, 16);
    a1 += warp::shuffle_xor_f32(a1, 16);
    a2 += warp::shuffle_xor_f32(a2, 16);
    a3 += warp::shuffle_xor_f32(a3, 16);
    a0 += warp::shuffle_xor_f32(a0, 8);
    a1 += warp::shuffle_xor_f32(a1, 8);
    a2 += warp::shuffle_xor_f32(a2, 8);
    a3 += warp::shuffle_xor_f32(a3, 8);
    a0 += warp::shuffle_xor_f32(a0, 4);
    a1 += warp::shuffle_xor_f32(a1, 4);
    a2 += warp::shuffle_xor_f32(a2, 4);
    a3 += warp::shuffle_xor_f32(a3, 4);
    a0 += warp::shuffle_xor_f32(a0, 2);
    a1 += warp::shuffle_xor_f32(a1, 2);
    a2 += warp::shuffle_xor_f32(a2, 2);
    a3 += warp::shuffle_xor_f32(a3, 2);
    a0 += warp::shuffle_xor_f32(a0, 1);
    a1 += warp::shuffle_xor_f32(a1, 1);
    a2 += warp::shuffle_xor_f32(a2, 1);
    a3 += warp::shuffle_xor_f32(a3, 1);
    (a0, a1, a2, a3)
}

/// 2-way interleaved warp butterfly reduction matching `warp::reduce_sum_f32` tree order.
#[inline(always)]
unsafe fn warp_reduce2_sum_f32(mut a0: f32, mut a1: f32) -> (f32, f32) {
    a0 += warp::shuffle_xor_f32(a0, 16);
    a1 += warp::shuffle_xor_f32(a1, 16);
    a0 += warp::shuffle_xor_f32(a0, 8);
    a1 += warp::shuffle_xor_f32(a1, 8);
    a0 += warp::shuffle_xor_f32(a0, 4);
    a1 += warp::shuffle_xor_f32(a1, 4);
    a0 += warp::shuffle_xor_f32(a0, 2);
    a1 += warp::shuffle_xor_f32(a1, 2);
    a0 += warp::shuffle_xor_f32(a0, 1);
    a1 += warp::shuffle_xor_f32(a1, 1);
    (a0, a1)
}

/// 16-lane half-warp butterfly tail (`xor 8, 4, 2, 1`) matching `warp::reduce_sum_f32`
/// after the caller already performed the `xor 16` half-fold (`ea + oa`).
#[inline(always)]
unsafe fn half_warp_reduce_sum_f32(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 8);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 2);
    v += warp::shuffle_xor_f32(v, 1);
    v
}

/// Resolves global row `g_row in 0..(m0+m1+m2+m3)` to `(tp, r_idx)`.
#[inline(always)]
fn resolve_gdn_tp_row(g_row: u32, m0: u32, m01: u32, m012: u32) -> (u32, u32) {
    let mut tp = 0u32;
    let mut r_idx = g_row;
    if g_row >= m0 {
        r_idx = g_row - m0;
        tp = 1;
    }
    if g_row >= m01 {
        r_idx = g_row - m01;
        tp = 2;
    }
    if g_row >= m012 {
        r_idx = g_row - m012;
        tp = 3;
    }
    (tp, r_idx)
}

/// Resolves global row `g_row` to `(tp, r_idx, w_ptr, sc_ptr)` from weight/scale-only `tbl[0..8]`.
#[inline(always)]
unsafe fn resolve_gdn_row_ws(
    tbl: *const u32,
    g_row: u32,
    m0: u32,
    m01: u32,
    m012: u32,
) -> (u32, u32, *const u8, *const u8) {
    let (tp, r_idx) = resolve_gdn_tp_row(g_row, m0, m01, m012);
    let tw = tbl_get(tbl, tp as usize * 2) as *const u8;
    let tsc = tbl_get(tbl, tp as usize * 2 + 1) as *const u8;
    (tp, r_idx, tw, tsc)
}

/// Resolves output pointer for projection `tp in 0..4` from `args` after the K-loop.
#[inline(always)]
unsafe fn load_decode_out_ptr(args: u64, tp: u32) -> *mut f32 {
    *((args + ((A_O0 + tp as usize) as u64) * 8) as *const u64) as *mut f32
}

/// Depth-4 `ld.global.nc.v4.u32` MXFP8 decode path (`256` threads, `0` dead vCTAs,
/// `ARENA_W_X_STAGE` once-per-CTA `d_cur` staging, `0` `ld.b8` scale loads, `0` E4M3
/// activation quantization error on all 4 projections).
#[inline(always)]
unsafe fn run_decode_mxfp8_256(args: u64, wt: u64, bx: u32, tid: u32, l: u32, sh0: *mut f32) {
    let mut args_u = args;
    let mut wt_u = wt;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let _ = wt_u;
    let tbl = sh0.add(TBL) as *mut u32;
    let flag = sh0.add(16) as *mut u32;

    let n_ctas = *((args_u + (A_NCTAS as u64) * 8) as *const u64) as u32;
    let grid_ctas = if n_ctas < FUSED_CTAS as u32 {
        n_ctas
    } else {
        FUSED_CTAS as u32
    };
    if bx_u >= grid_ctas {
        return;
    }

    let kk = *((args_u + (A_K as u64) * 8) as *const u64) as u32;
    let x = *((args_u + (A_X as u64) * 8) as *const u64) as *const f32;
    let m0u = *((args_u + (A_M0 as u64) * 8) as *const u64) as u32;
    let m1u = *((args_u + (A_M1 as u64) * 8) as *const u64) as u32;
    let m2u = *((args_u + (A_M2 as u64) * 8) as *const u64) as u32;
    let m3u = *((args_u + (A_M3 as u64) * 8) as *const u64) as u32;
    let m01 = m0u + m1u;
    let m012 = m01 + m2u;
    let total = m012 + m3u;
    let g_layer = (l_u - (l_u >> 2)) as usize;

    // Stage d_cur once per CTA into ARENA_W_X_STAGE [3584..6144) in transposed v4
    // layout `(kc * 512 + q * 64 + sub_lane * 4)` when `kk` is a 512-multiple <= 2560
    // so both `aligned32` (`LDG.256`) and `aligned16` emit explicit `.shared` `LDS.128`
    // with 0 generic `LD.E` collapse and 0 SMEM bank conflicts.
    const _: () = assert!(DEC_MAX_CHUNKS * 512 <= super::fused::ARENA_W_X_STAGE.1);
    let stage_x = (kk & 511) == 0 && (kk as usize) <= DEC_MAX_CHUNKS * 512;
    let x_sh = sh0.add(super::fused::ARENA_W_X_STAGE.0);
    let x_sh_s = shared::cvta_generic_to_shared_u32(x_sh as *const u8);

    let lane = tid_u & 31;
    let wid = thread::threadIdx_y() as u32;

    // Pre-check CTA-uniform `aligned32 && kk == 2560 && quad-aligned` BEFORE staging `x` so
    // Wave-1's opening 4 x `w_ldg_v4_u64` (`64 KB/SM` in flight) overlap `x` SMEM staging
    // with ZERO PHI-copy `MOV` stalls.
    let fast_2560_al32 = if kk == 2560 && ((m0u | m1u | m2u | m3u) & 3) == 0 {
        let mut low_or_pre = 0u64;
        let mut p = 0usize;
        while p < 4 {
            let wp_tbl = *((args_u + ((A_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
            let sp_tbl = *((args_u + ((A_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
            low_or_pre |= *wp_tbl.add(g_layer) | *sp_tbl.add(g_layer);
            p += 1;
        }
        (low_or_pre & 31) == 0
    } else {
        false
    };

    if fast_2560_al32 {
        // Stage-6 Whole-Quad + Tail Whole-Pair `Depth=4` `w_ldg_v4_u64` (`LDG.256`, `4 KB/warp`
        // = `64 KB/SM` in flight) saturation path with ZERO register-swap PHIs, ZERO `MOV` stalls,
        // and Wave-1 opening `LDG.256`s overlapped with `x` SMEM staging + `bar.sync 0, 256`:
        // - Every row `r` runs the exact same 32-elem/lane `(da_even + da_odd)` FMA chain, fixed
        //   `kc={0,2,4}` vs `{1,3}` warp-half fold, and `xor 16..1` butterfly as `gdn_pre_ver_mxfp8_2560`
        //   -> strict 0-ULP `Plain == Spec` parity.
        let total_quads = total >> 2;
        let q_s = (bx_u * total_quads) / grid_ctas;
        let q_e = ((bx_u + 1) * total_quads) / grid_ctas;
        let n_quads = q_e - q_s;
        let half = lane >> 4;
        let sl = lane & 15;
        let sl_off_s = x_sh_s + (sl << 4);
        let s_lane_off = if lane < 8 {
            (lane << 2) as usize
        } else if lane < 16 {
            (160 + ((lane - 8) << 2)) as usize
        } else {
            0usize
        };
        let sc_sh = (lane & 3) << 3;

        let mut q_done = 0u32;
        if n_quads >= 8 {
            // Wave 1 (hot production wave `q_done == 0`, 100% of 376 CTAs): pre-issue opening
            // 4 x `w_ldg_v4_u64` BEFORE `x` SMEM staging, then run pure-SSA unrolled 5-step
            // ping-pong (`0` register-swap PHIs, `0` `MOV` scoreboard stalls).
            let g_quad0 = q_s + wid;
            let (tp0, r0) = resolve_gdn_tp_row(g_quad0 * 4, m0u, m01, m012);
            let wp_tbl0 =
                *((args_u + ((A_W0 + (tp0 as usize) * 2) as u64) * 8) as *const u64) as *const u64;
            let sp_tbl0 = *((args_u + ((A_W0 + (tp0 as usize) * 2 + 1) as u64) * 8) as *const u64)
                as *const u64;
            let tw0 = *wp_tbl0.add(g_layer) as *const u8;
            let tsc0 = *sp_tbl0.add(g_layer) as *const u8;
            let w_ptr0 = tw0.add(r0 as usize * 2560 + (lane * 32) as usize);
            let s_ptr0 = tsc0.add(r0 as usize * 80 + s_lane_off);

            let w0a = super::w_ldg_v4_u64(w_ptr0 as *const u32);
            let sc0 = if lane < 16 {
                ld_nc_u32(s_ptr0 as *const u32)
            } else {
                0u32
            };
            let w0b = super::w_ldg_v4_u64(w_ptr0.add(5120) as *const u32);
            let w1a = super::w_ldg_v4_u64(w_ptr0.add(1024) as *const u32);
            let sc1 = if lane < 16 {
                ld_nc_u32(s_ptr0.add(32) as *const u32)
            } else {
                0u32
            };
            let w1b = super::w_ldg_v4_u64(w_ptr0.add(6144) as *const u32);

            stage_gdn_x_and_tbl(args_u, g_layer, tid_u, kk, x, tbl, x_sh_s, true);

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;

            // Step 0 (`kb = 0`): `kc = half` (`0` or `1`), unconditionally `acc0`/`acc2`.
            let (w2a, sc2, w2b) = {
                let scl_a = ue8m0_to_f32(((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let scl_b =
                    ue8m0_to_f32(((warp::shuffle(sc0, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + (half << 11);
                let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w0a.0, w0a.1, w0b.0, w0b.1, xb_s);
                let nw_a = super::w_ldg_v4_u64(w_ptr0.add(2048) as *const u32);
                let nsc = if lane < 16 {
                    ld_nc_u32(s_ptr0.add(64) as *const u32)
                } else {
                    0u32
                };
                let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w0a.2, w0a.3, w0b.2, w0b.3, xb_s);
                acc0 = scl_a.mul_add(da_e + da_o, acc0);
                acc2 = scl_b.mul_add(db_e + db_o, acc2);
                let nw_b = super::w_ldg_v4_u64(w_ptr0.add(7168) as *const u32);
                (nw_a, nsc, nw_b)
            };
            // Step 1 (`kb = 1`): `kc = 2 + half` (`2` or `3`), unconditionally `acc0`/`acc2`.
            let (w3a, sc3, w3b) = {
                let scl_a = ue8m0_to_f32(((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let scl_b =
                    ue8m0_to_f32(((warp::shuffle(sc1, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + ((2 + half) << 11);
                let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w1a.0, w1a.1, w1b.0, w1b.1, xb_s);
                let nw_a = super::w_ldg_v4_u64(w_ptr0.add(3072) as *const u32);
                let nsc = if lane < 16 {
                    ld_nc_u32(s_ptr0.add(96) as *const u32)
                } else {
                    0u32
                };
                let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w1a.2, w1a.3, w1b.2, w1b.3, xb_s);
                acc0 = scl_a.mul_add(da_e + da_o, acc0);
                acc2 = scl_b.mul_add(db_e + db_o, acc2);
                let nw_b = super::w_ldg_v4_u64(w_ptr0.add(8192) as *const u32);
                (nw_a, nsc, nw_b)
            };
            // Step 2 (`kb = 2`): `half == 0` -> `kc = 4, acc0/acc2`; `half == 1` -> `kc = 0, acc1/acc3`.
            let (w4a, sc4, w4b) = {
                let scl_a = ue8m0_to_f32(((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let scl_b =
                    ue8m0_to_f32(((warp::shuffle(sc2, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
                let kc = if half == 0 { 4u32 } else { 0u32 };
                let xb_s = sl_off_s + (kc << 11);
                let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w2a.0, w2a.1, w2b.0, w2b.1, xb_s);
                let nw_a = super::w_ldg_v4_u64(w_ptr0.add(4096) as *const u32);
                let nsc = if lane < 16 {
                    ld_nc_u32(s_ptr0.add(128) as *const u32)
                } else {
                    0u32
                };
                let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w2a.2, w2a.3, w2b.2, w2b.3, xb_s);
                let sa = da_e + da_o;
                let sb = db_e + db_o;
                if half == 0 {
                    acc0 = scl_a.mul_add(sa, acc0);
                    acc2 = scl_b.mul_add(sb, acc2);
                } else {
                    acc1 = scl_a.mul_add(sa, acc1);
                    acc3 = scl_b.mul_add(sb, acc3);
                }
                let nw_b = super::w_ldg_v4_u64(w_ptr0.add(9216) as *const u32);
                (nw_a, nsc, nw_b)
            };
            // Step 3 (`kb = 3`): `kc = 1 + half` (`1` or `2`), unconditionally `acc1`/`acc3`.
            {
                let scl_a = ue8m0_to_f32(((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let scl_b =
                    ue8m0_to_f32(((warp::shuffle(sc3, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + ((1 + half) << 11);
                let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w3a.0, w3a.1, w3b.0, w3b.1, xb_s);
                let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w3a.2, w3a.3, w3b.2, w3b.3, xb_s);
                acc1 = scl_a.mul_add(da_e + da_o, acc1);
                acc3 = scl_b.mul_add(db_e + db_o, acc3);
            }
            // Step 4 (`kb = 4`): `kc = 3 + half` (`3` or `4`), unconditionally `acc1`/`acc3`.
            {
                let scl_a = ue8m0_to_f32(((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let scl_b =
                    ue8m0_to_f32(((warp::shuffle(sc4, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + ((3 + half) << 11);
                let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w4a.0, w4a.1, w4b.0, w4b.1, xb_s);
                let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w4a.2, w4a.3, w4b.2, w4b.3, xb_s);
                acc1 = scl_a.mul_add(da_e + da_o, acc1);
                acc3 = scl_b.mul_add(db_e + db_o, acc3);
            }

            let (s0, s1, s2, s3) = warp_reduce4_sum_f32(acc0, acc1, acc2, acc3);
            if lane == 0 {
                let to = load_decode_out_ptr(args_u, tp0).add(r0 as usize);
                if ((to as usize) & 15) == 0 {
                    super::st_v4_f32(to, s0, s1, s2, s3);
                } else {
                    *to = s0;
                    *to.add(1) = s1;
                    *to.add(2) = s2;
                    *to.add(3) = s3;
                }
            }
            q_done = 8;

            // Cold extra-wave loop (0 trips on production 376 CTAs where `n_quads in 10..=11`;
            // keeps `.text.fused_decode` I-cache compact on smaller synthetic grids).
            while q_done + 8 <= n_quads {
                let g_quad = q_s + q_done + wid;
                let (_, r0, tw, tsc) = resolve_gdn_row_ws(tbl, g_quad * 4, m0u, m01, m012);
                let w_ptr = tw.add(r0 as usize * 2560 + (lane * 32) as usize);
                let s_ptr = tsc.add(r0 as usize * 80 + s_lane_off);
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;
                let mut kb = 0u32;
                while kb < 5 {
                    let wa = super::w_ldg_v4_u64(w_ptr.add((kb * 1024) as usize) as *const u32);
                    let wb =
                        super::w_ldg_v4_u64(w_ptr.add((kb * 1024 + 5120) as usize) as *const u32);
                    let sc = if lane < 16 {
                        ld_nc_u32(s_ptr.add((kb * 32) as usize) as *const u32)
                    } else {
                        0u32
                    };
                    let scl_a =
                        ue8m0_to_f32(((warp::shuffle(sc, lane >> 2) >> sc_sh) & 0xFF) as u8);
                    let scl_b = ue8m0_to_f32(
                        ((warp::shuffle(sc, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8,
                    );
                    let kc_raw = (kb << 1) + half;
                    let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
                    let xb_s = sl_off_s + (kc << 11);
                    let (da_e, db_e) = dot16_e4m3_pair_lo_u64(wa.0, wa.1, wb.0, wb.1, xb_s);
                    let (da_o, db_o) = dot16_e4m3_pair_hi_u64(wa.2, wa.3, wb.2, wb.3, xb_s);
                    let sa = da_e + da_o;
                    let sb = db_e + db_o;
                    if kc_raw < 5 {
                        acc0 = scl_a.mul_add(sa, acc0);
                        acc2 = scl_b.mul_add(sb, acc2);
                    } else {
                        acc1 = scl_a.mul_add(sa, acc1);
                        acc3 = scl_b.mul_add(sb, acc3);
                    }
                    kb += 1;
                }
                let (s0, s1, s2, s3) = warp_reduce4_sum_f32(acc0, acc1, acc2, acc3);
                if lane == 0 {
                    let (tp, r_idx) = resolve_gdn_tp_row(g_quad * 4, m0u, m01, m012);
                    let to = load_decode_out_ptr(args_u, tp).add(r_idx as usize);
                    if ((to as usize) & 15) == 0 {
                        super::st_v4_f32(to, s0, s1, s2, s3);
                    } else {
                        *to = s0;
                        *to.add(1) = s1;
                        *to.add(2) = s2;
                        *to.add(3) = s3;
                    }
                }
                q_done += 8;
            }
        } else {
            stage_gdn_x_and_tbl(args_u, g_layer, tid_u, kk, x, tbl, x_sh_s, true);
        }

        // Wave 2: tail whole 2-row pairs (`4..6` pairs/CTA -> `8..12` active warps/SM at `Depth=4`)
        // using pure-SSA `w_ldg_v4_u64` (`0` premature unpack `MOV` stalls).
        let rem_p = (n_quads - q_done) << 1;
        let p_base = (q_s + q_done) << 1;
        let s_pair_off = ((lane & 7) << 2) as usize;
        let mut lp = wid;
        while lp < rem_p {
            let g_pair = p_base + lp;
            let (_, r0, tw, tsc) = resolve_gdn_row_ws(tbl, g_pair * 2, m0u, m01, m012);
            let w_ptr = tw.add(r0 as usize * 2560 + (lane * 32) as usize);
            let s_ptr = tsc.add(r0 as usize * 80 + s_pair_off);

            // Prologue: issue 4 x LDG.256 (`4 KB/warp` in flight across all active tail warps).
            let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
            let sc0 = if lane < 8 {
                ld_nc_u32(s_ptr as *const u32)
            } else {
                0u32
            };
            let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
            let sc1 = if lane < 8 {
                ld_nc_u32(s_ptr.add(32) as *const u32)
            } else {
                0u32
            };
            let w2 = super::w_ldg_v4_u64(w_ptr.add(2048) as *const u32);
            let sc2 = if lane < 8 {
                ld_nc_u32(s_ptr.add(64) as *const u32)
            } else {
                0u32
            };
            let w3 = super::w_ldg_v4_u64(w_ptr.add(3072) as *const u32);
            let sc3 = if lane < 8 {
                ld_nc_u32(s_ptr.add(96) as *const u32)
            } else {
                0u32
            };

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;

            // Step 0 (`kb = 0`): `kc = half` (`0` or `1`), unconditionally `acc0`.
            {
                let scl = ue8m0_to_f32(((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + (half << 11);
                let da_even = dot16_e4m3_single_lo_u64(w0.0, w0.1, xb_s);
                let da_odd = dot16_e4m3_single_hi_u64(w0.2, w0.3, xb_s);
                acc0 = scl.mul_add(da_even + da_odd, acc0);
            }
            // Issue step 4 (`kb = 4`) into fresh SSA `w4` (`4 KB/warp` stays in flight).
            let w4 = super::w_ldg_v4_u64(w_ptr.add(4096) as *const u32);
            let sc4 = if lane < 8 {
                ld_nc_u32(s_ptr.add(128) as *const u32)
            } else {
                0u32
            };

            // Step 1 (`kb = 1`): `kc = 2 + half` (`2` or `3`), unconditionally `acc0`.
            {
                let scl = ue8m0_to_f32(((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + ((2 + half) << 11);
                let da_even = dot16_e4m3_single_lo_u64(w1.0, w1.1, xb_s);
                let da_odd = dot16_e4m3_single_hi_u64(w1.2, w1.3, xb_s);
                acc0 = scl.mul_add(da_even + da_odd, acc0);
            }
            // Step 2 (`kb = 2`): `half == 0` -> `kc = 4, acc0`; `half == 1` -> `kc = 0, acc1`.
            {
                let scl = ue8m0_to_f32(((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let kc = if half == 0 { 4u32 } else { 0u32 };
                let xb_s = sl_off_s + (kc << 11);
                let da_even = dot16_e4m3_single_lo_u64(w2.0, w2.1, xb_s);
                let da_odd = dot16_e4m3_single_hi_u64(w2.2, w2.3, xb_s);
                let sa = da_even + da_odd;
                if half == 0 {
                    acc0 = scl.mul_add(sa, acc0);
                } else {
                    acc1 = scl.mul_add(sa, acc1);
                }
            }
            // Step 3 (`kb = 3`): `kc = 1 + half` (`1` or `2`), unconditionally `acc1`.
            {
                let scl = ue8m0_to_f32(((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + ((1 + half) << 11);
                let da_even = dot16_e4m3_single_lo_u64(w3.0, w3.1, xb_s);
                let da_odd = dot16_e4m3_single_hi_u64(w3.2, w3.3, xb_s);
                acc1 = scl.mul_add(da_even + da_odd, acc1);
            }
            // Step 4 (`kb = 4`): `kc = 3 + half` (`3` or `4`), unconditionally `acc1`.
            {
                let scl = ue8m0_to_f32(((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + ((3 + half) << 11);
                let da_even = dot16_e4m3_single_lo_u64(w4.0, w4.1, xb_s);
                let da_odd = dot16_e4m3_single_hi_u64(w4.2, w4.3, xb_s);
                acc1 = scl.mul_add(da_even + da_odd, acc1);
            }

            let (s0, s1) = warp_reduce2_sum_f32(acc0, acc1);
            if lane == 0 {
                let (tp, r_idx) = resolve_gdn_tp_row(g_pair * 2, m0u, m01, m012);
                let to = load_decode_out_ptr(args_u, tp).add(r_idx as usize);
                *to = s0;
                *to.add(1) = s1;
            }
            lp += 8;
        }
    } else {
        stage_gdn_x_and_tbl(args_u, g_layer, tid_u, kk, x, tbl, x_sh_s, stage_x);
        let r_base = total / grid_ctas;
        let r_extra = total % grid_ctas;
        let total_my_rows = if bx_u < r_extra { r_base + 1 } else { r_base };
        let cta_row0 = if bx_u < r_extra {
            bx_u * (r_base + 1)
        } else {
            r_extra * (r_base + 1) + (bx_u - r_extra) * r_base
        };
        let groups = kk / 32;
        let low_or = *tbl.add(0)
            | *tbl.add(2)
            | *tbl.add(4)
            | *tbl.add(6)
            | *tbl.add(8)
            | *tbl.add(10)
            | *tbl.add(12)
            | *tbl.add(14);
        let aligned16 = (kk & 511) == 0 && (groups & 15) == 0 && (low_or & 15) == 0;
        let n_chunks = kk / 512;
        let part_sh = sh0.add(MX_SH_BASE);

        if aligned16 && n_chunks <= DEC_MAX_CHUNKS as u32 {
        // Process in slices of <= DEC_MAX_LOCAL_ROWS (44); on served 376 CTAs, runs in 1 pass.
        let mut r_off = 0u32;
        while r_off < total_my_rows {
            let batch_rows = if total_my_rows - r_off > DEC_MAX_LOCAL_ROWS as u32 {
                DEC_MAX_LOCAL_ROWS as u32
            } else {
                total_my_rows - r_off
            };
            let n_tasks = batch_rows * n_chunks;
            let n_wt = if wid < n_tasks {
                (n_tasks - 1 - wid) / 8 + 1
            } else {
                0
            };

            macro_rules! issue_chunk {
                ($j:expr) => {{
                    let t_idx = wid + ($j) * 8;
                    if t_idx < n_tasks {
                        let lr = t_idx / n_chunks;
                        let kc = t_idx % n_chunks;
                        let (_, r_idx, tw, tsc) =
                            resolve_gdn_row_ws(tbl, cta_row0 + r_off + lr, m0u, m01, m012);
                        let wp = tw.add((r_idx * kk + kc * 512 + lane * 16) as usize);
                        let (w0, w1, w2, w3) = ld_nc_v4_u32(wp as *const u32);
                        let sc_u32 = if lane < 4 {
                            let sp = tsc.add((r_idx * groups + kc * 16 + lane * 4) as usize);
                            ld_nc_u32(sp as *const u32)
                        } else {
                            0u32
                        };
                        (w0, w1, w2, w3, sc_u32)
                    } else {
                        (0u32, 0u32, 0u32, 0u32, 0u32)
                    }
                }};
            }

            // Depth-4 software pipeline: keep 4 x 512B chunks in flight per warp (32 KB/SM).
            let mut p0 = if n_wt > 0 {
                issue_chunk!(0)
            } else {
                (0, 0, 0, 0, 0)
            };
            let mut p1 = if n_wt > 1 {
                issue_chunk!(1)
            } else {
                (0, 0, 0, 0, 0)
            };
            let mut p2 = if n_wt > 2 {
                issue_chunk!(2)
            } else {
                (0, 0, 0, 0, 0)
            };
            let mut p3 = if n_wt > 3 {
                issue_chunk!(3)
            } else {
                (0, 0, 0, 0, 0)
            };

            let mut j = 0u32;
            while j < n_wt {
                let (cw0, cw1, cw2, cw3, csc) = p0;
                p0 = p1;
                p1 = p2;
                p2 = p3;
                if j + 4 < n_wt {
                    p3 = issue_chunk!(j + 4);
                }

                let t_idx = wid + j * 8;
                let lr = t_idx / n_chunks;
                let kc = t_idx % n_chunks;

                let sw = warp::shuffle(csc, lane >> 3);
                let sb = ((sw >> (((lane >> 1) & 3) * 8)) & 0xFF) as u8;
                let scl = ue8m0_to_f32(sb);

                let sub_l = lane >> 1;
                let q_base = (lane & 1) << 2;
                let xb_s = x_sh_s + (kc << 11) + (q_base << 8) + (sub_l << 4);
                let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(cw0);
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(xb_s);
                let mut acc = f0 * x0 + f1 * x1 + f2 * x2 + f3 * x3;
                let (f4, f5, f6, f7) = e4m3x4_to_f32x4_hw(cw1);
                let (x4, x5, x6, x7) = super::lds_v4_f32_s(xb_s + 256);
                acc = acc + f4 * x4 + f5 * x5 + f6 * x6 + f7 * x7;
                let (f8, f9, f10, f11) = e4m3x4_to_f32x4_hw(cw2);
                let (x8, x9, x10, x11) = super::lds_v4_f32_s(xb_s + 512);
                acc = acc + f8 * x8 + f9 * x9 + f10 * x10 + f11 * x11;
                let (f12, f13, f14, f15) = e4m3x4_to_f32x4_hw(cw3);
                let (x12, x13, x14, x15) = super::lds_v4_f32_s(xb_s + 768);
                acc = acc + f12 * x12 + f13 * x13 + f14 * x14 + f15 * x15;
                acc *= scl;

                let chunk_sum = warp::reduce_sum_f32(acc);
                if lane == 0 {
                    *part_sh.add((lr * n_chunks + kc) as usize) = chunk_sum;
                }
                j += 1;
            }

            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );
            if tid_u < batch_rows {
                let mut total_row = 0.0f32;
                let mut kc = 0u32;
                while kc < n_chunks {
                    total_row += *part_sh.add((tid_u * n_chunks + kc) as usize);
                    kc += 1;
                }
                let (tp, r_idx) = resolve_gdn_tp_row(cta_row0 + r_off + tid_u, m0u, m01, m012);
                let to = load_decode_out_ptr(args_u, tp);
                *to.add(r_idx as usize) = total_row;
            }
            r_off += batch_rows;
            if r_off < total_my_rows {
                ptx_asm!(
                    "bar.sync 0, %0;",
                    in("r") super::fused::FUSED_THREADS as u32,
                    clobber("memory"),
                );
            }
        }
    } else {
        // Unaligned / small synthetic K fallback: 1 warp per row, ascending K.
        let mut r = wid;
        while r < total_my_rows {
            let (tp, r_idx, tw, tsc) = resolve_gdn_row_ws(tbl, cta_row0 + r, m0u, m01, m012);
            let wrow = tw.add((r_idx * kk) as usize);
            let srow = tsc.add((r_idx * groups) as usize);
            let mut sum = 0.0f32;
            let mut base = lane * 4;
            while base < kk {
                let four = *(wrow.add(base as usize) as *const u32);
                let scl = ue8m0_to_f32(*srow.add((base / 32) as usize));
                let (wf0, wf1, wf2, wf3) = e4m3x4_to_f32x4_hw(four);
                let xr = x.add(base as usize);
                sum += (wf0 * *xr + wf1 * *xr.add(1) + wf2 * *xr.add(2) + wf3 * *xr.add(3)) * scl;
                base += 128;
            }
            let total_row = warp::reduce_sum_f32(sum);
            if lane == 0 {
                let to = load_decode_out_ptr(args_u, tp);
                *to.add(r_idx as usize) = total_row;
            }
            r += 8;
        }
    }
    }

    // Arrival epilogue: all 376 (or `grid_ctas`) physical CTAs arrive once.
    ptx_asm!("bar.sync 0, %0;", in("r") super::fused::FUSED_THREADS as u32);
    if tid_u == 0 {
        let ctr = *((args_u + (A_CTR as u64) * 8) as *const u64) as *mut u32;
        let old: u32;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;",
            out("=r") old,
            in("l") ctr,
            clobber("memory"),
        );
        *flag = if old == grid_ctas - 1 { 1 } else { 0 };
    }
    ptx_asm!("bar.sync 0, %0;", in("r") super::fused::FUSED_THREADS as u32);
    if *flag != 0 {
        // Stage-6 #1541 Coherency Fix: `tid_u == 0` acquired via `atom.acq_rel`, so threads
        // `1..47` need GPU-scope acquire fence + `.cg` loads before reading peer-CTA `*o2`/`*o3`.
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let n_heads_ep = *((args_u + (A_NHEAD as u64) * 8) as *const u64) as u32;
        if tid_u < n_heads_ep {
            let g = (l_u - (l_u >> 2)) as usize;
            let o2 = *((args_u + (A_O2 as u64) * 8) as *const u64) as *const f32;
            let o3 = *((args_u + (A_O3 as u64) * 8) as *const u64) as *const f32;
            let a_log = (*((args_u + (A_ALOG as u64) * 8) as *const u64) as *const f32).add(g * 48);
            let dt_bias =
                (*((args_u + (A_DTBIAS as u64) * 8) as *const u64) as *const f32).add(g * 48);
            let decay = *((args_u + (A_DECAY as u64) * 8) as *const u64) as *mut f32;
            let beta_s = *((args_u + (A_BS as u64) * 8) as *const u64) as *mut f32;
            let tid_us = tid_u as usize;
            let o2_v: f32;
            let o3_v: f32;
            ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") o2_v, in("l") o2.add(tid_us));
            ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") o3_v, in("l") o3.add(tid_us));
            let a = -(*a_log.add(tid_us)).exp();
            let xx = o2_v + *dt_bias.add(tid_us);
            let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
            *decay.add(tid_us) = (sp * a).exp();
            *beta_s.add(tid_us) = sigmoid(o3_v);
        }
        if tid_u == 0 {
            let ctr = *((args_u + (A_CTR as u64) * 8) as *const u64) as *mut u32;
            ptx_asm!(
                "st.global.b32 [%0], 0;",
                in("l") ctr,
            );
        }
    }
}


#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // GDN gate: attn_stages:8670 routes is_qsa = (l+1)%4 == 0 to QSA, and only
    // the other layers call gdn_cert -> gdn_multi.
    let li = l as usize;
    if (li + 1) % 4 == 0 {
        return;
    }

    // gdn_cert:8887 — the GDN layer index from the layer index.
    let g = li - if li >= 3 { (li + 1) / 4 } else { 0 };

    let abwide = (cx.args % 16) == 0;
    let (v_nctas, v_nhead) = blob_pair(cx, A_NCTAS, abwide);
    let (v_m0, v_m1) = blob_pair(cx, A_M0, abwide);
    let (v_m2, v_m3) = blob_pair(cx, A_M2, abwide);
    let n_ctas = v_nctas as u32;
    let n_heads_chk = v_nhead as i32;
    let m0 = v_m0 as i32;
    let m1 = v_m1 as i32;
    let m2 = v_m2 as i32;
    let m3 = v_m3 as i32;
    let k = cx.a64(A_K) as i32;

    const GDN_BANK_LEN: usize = 36;
    let wt_mxfp8 = !cx.is_barrier_walk()
        && *((cx.wt + ((li * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let arm16_top = (m0 & 15) == 0 && (m1 & 15) == 0 && (m2 & 15) == 0 && (m3 & 15) == 0;
    if !cx.is_barrier_walk()
        && (g >= GDN_BANK_LEN
            || n_ctas == 0
            || n_heads_chk <= 0
            || k <= 0
            || m0 <= 0
            || m1 <= 0
            || m2 <= 0
            || m3 <= 0
            || m2 != n_heads_chk
            || m3 != n_heads_chk
            || (wt_mxfp8 && (!arm16_top || (k & 31) != 0)))
    {
        cuda_device::ptx_asm!("trap;");
    }

    const _: () = assert!(WT_STRIDE == 84 && WT_TRUNK_MXFP8 == 83);
    const _: () = assert!(super::fused::ARG_STRIDE == 64 && BASE == 5 * 64);
    const _: () = assert!(A_NCTAS == BASE + 18 && A_M0 == BASE + 20 && A_K == BASE + 24);
    const _: () =
        assert!((A_W0 - BASE) % 2 == 0 && (A_O0 - BASE) % 2 == 0 && (A_NCTAS - BASE) % 2 == 0);
    const _: () = assert!(TBL + 12 * 2 <= MX_SH_BASE);
    const _: () = assert!(
        MX_SH_BASE + DEC_MAX_LOCAL_ROWS * DEC_MAX_CHUNKS <= super::fused::ARENA_W_X_STAGE.0
    );
    const _: () = assert!(
        super::fused::ARENA_W_X_STAGE.0 + super::fused::ARENA_W_X_STAGE.1 <= super::fused::SH_F32
    );
    const _: () = assert!(SH_F32 <= super::fused::SH_F32);
    const _: () = assert!(GRID.0 == 4120 && GRID.1 == 1 && BLOCK == 128);
    const _: () = assert!(BLOCK <= super::fused::FUSED_THREADS as usize);

    if cx.is_barrier_walk() {
        return;
    }
    let mxfp8_mode = arm16_top
        && (wt_mxfp8 || {
            let (v_w0, v_w0s) = blob_pair(cx, A_W0, abwide);
            let w0 = *(v_w0 as *const u64).add(g);
            let s0 = *(v_w0s as *const u64).add(g);
            s0 > w0 && (s0 - w0) == (m0 as u64) * (k as u64)
        });
    if !mxfp8_mode {
        super::refuse_trap();
    }
    run_decode_mxfp8_256(cx.args, cx.wt, cx.bx as u32, cx.tid as u32, l, cx.sh_f32(0));
}

// ===========================================================================
// Stage-7 `S7-F3` + `S7-F7`: Fused `gdn_multi -> gdn_conv_step -> out_proj`
//   (-72 grid barriers/pass across 36 GDN layers, 0-ULP Verify parity)
// ===========================================================================

/// Wave-1 preloaded opening `4 x w_ldg_v4_u64` (`64 KB/SM`) + `2 x u32` scales carried across `B2`
/// wait (`S7-F7`, `35` GPRs, `0` extra pointers live across `B2`).
#[derive(Copy, Clone)]
pub(crate) struct GdnWave1Preload {
    w0a: (u64, u64, u64, u64),
    w0b: (u64, u64, u64, u64),
    w1a: (u64, u64, u64, u64),
    w1b: (u64, u64, u64, u64),
    sc0: u32,
    sc1: u32,
    valid: u32,
}

impl GdnWave1Preload {
    #[inline(always)]
    pub(crate) const fn invalid() -> Self {
        Self {
            w0a: (0, 0, 0, 0),
            w0b: (0, 0, 0, 0),
            w1a: (0, 0, 0, 0),
            w1b: (0, 0, 0, 0),
            sc0: 0,
            sc1: 0,
            valid: 0,
        }
    }
}

/// Maps physical CTA `bx in 0..376` to `(h_half, lx, h_qk, lcta, grp_ctas)` for `S7-F3`:
/// `2` halves x `8` `h_qk` groups (`4` groups of `24` CTAs + `4` groups of `23` CTAs = `188` CTAs/half).
#[inline(always)]
fn s7_f3_map_cta(bx: u32) -> (u32, u32, u32, u32, u32) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    let h_half = bx / HALF_CTAS;
    let lx = bx - h_half * HALF_CTAS;
    let (g_loc, lcta, grp_ctas) = if lx < 96 {
        (lx / 24, lx % 24, 24u32)
    } else {
        let rem = lx - 96;
        (4 + rem / 23, rem % 23, 23u32)
    };
    let h_qk = (h_half << 3) + g_loc;
    (h_half, lx, h_qk, lcta, grp_ctas)
}

/// Maps group-local quad `lq in 0..256` of QK-head `h_qk in 0..16` to `(tp, r0)`:
/// - `0..32`:    `Q[h_qk]` (`tp=0`, rows `h_qk*128 .. +128`)
/// - `32..64`:   `K[h_qk]` (`tp=0`, rows `2048 + h_qk*128 .. +128`)
/// - `64..160`:  `V[3*h_qk..+3]` (`tp=0`, rows `4096 + h_qk*384 .. +384`)
/// - `160..256`: `Z[3*h_qk..+3]` (`tp=1`, rows `h_qk*384 .. +384`)
#[inline(always)]
fn s7_f3_resolve_quad(h_qk: u32, lq: u32) -> (u32, u32) {
    if lq < 32 {
        (0, (h_qk << 7) + (lq << 2))
    } else if lq < 64 {
        (0, 2048 + (h_qk << 7) + ((lq - 32) << 2))
    } else if lq < 160 {
        (0, 4096 + h_qk * 384 + ((lq - 64) << 2))
    } else {
        (1, h_qk * 384 + ((lq - 160) << 2))
    }
}

/// Maps group-local 16-row tile `lt in 0..64` of QK-head `h_qk in 0..16` for TC Verify:
/// - `0..8`:   `Q[h_qk]` (`tp=0`, rows `h_qk*128 .. +128`)
/// - `8..16`:  `K[h_qk]` (`tp=0`, rows `2048 + h_qk*128 .. +128`)
/// - `16..40`: `V[3*h_qk..+3]` (`tp=0`, rows `4096 + h_qk*384 .. +384`)
/// - `40..64`: `Z[3*h_qk..+3]` (`tp=1`, rows `h_qk*384 .. +384`)
#[inline(always)]
fn s7c_f3_resolve_tile(h_qk: u32, lt: u32) -> (u32, u32) {
    if lt < 8 {
        (0, (h_qk << 7) + (lt << 4))
    } else if lt < 16 {
        (0, 2048 + (h_qk << 7) + ((lt - 8) << 4))
    } else if lt < 40 {
        (0, 4096 + h_qk * 384 + ((lt - 16) << 4))
    } else {
        (1, h_qk * 384 + ((lt - 40) << 4))
    }
}

/// Maps group-local row `lr in 0..1030` of QK-head `h_qk in 0..16` for Stage-7C Verify `S7C-F3`:
/// - `0..128`:     `Q[h_qk]` (`tp=0`, rows `h_qk*128 .. +128`)
/// - `128..256`:   `K[h_qk]` (`tp=0`, rows `2048 + h_qk*128 .. +128`)
/// - `256..640`:   `V[3*h_qk..+3]` (`tp=0`, rows `4096 + h_qk*384 .. +384`)
/// - `640..1024`:  `Z[3*h_qk..+3]` (`tp=1`, rows `h_qk*384 .. +384`)
/// - `1024..1027`: `alpha[3*h_qk..+3]` (`tp=2`, rows `h_qk*3 .. +3`)
/// - `1027..1030`: `beta[3*h_qk..+3]`  (`tp=3`, rows `h_qk*3 .. +3`)
#[inline(always)]
fn s7c_f3_resolve_row(h_qk: u32, lr: u32) -> (u32, u32) {
    if lr < 128 {
        (0, (h_qk << 7) + lr)
    } else if lr < 256 {
        (0, 2048 + (h_qk << 7) + (lr - 128))
    } else if lr < 640 {
        (0, 4096 + h_qk * 384 + (lr - 256))
    } else if lr < 1024 {
        (1, h_qk * 384 + (lr - 640))
    } else if lr < 1027 {
        (2, h_qk * 3 + (lr - 1024))
    } else {
        (3, h_qk * 3 + (lr - 1027))
    }
}

/// Local quad range `[lq_s .. lq_e)` in `0..256` for `lcta in 0..grp_ctas`:
/// - `lcta == 0`: `[0..9)` (`9` quads + `6` alpha/beta rows -> 8/8 warps in Wave 1 and Wave 2).
/// - `lcta > 0`:  even split of remaining `247` quads (`10..=12` quads/CTA -> `0` Wave 3).
#[inline(always)]
fn s7_f3_cta_quad_range(lcta: u32, grp_ctas: u32) -> (u32, u32) {
    if lcta == 0 {
        (0, 9)
    } else {
        let rem_ctas = grp_ctas - 1;
        let lc1 = lcta - 1;
        (9 + (lc1 * 247) / rem_ctas, 9 + ((lc1 + 1) * 247) / rem_ctas)
    }
}

/// Stage-7 `S7-F7` Wave-1 opening `4 x w_ldg_v4_u64` + `2 x u32` scale preload issued between
/// `B2` arrive and `B2` wait (`0`-PHI raw `u64` bindings, safe on barrier walk / non-MXFP8).
#[inline(always)]
pub(crate) unsafe fn preload_s7_f3_wave1(cx: &Ctx, l: u32) -> GdnWave1Preload {
    const _: () = assert!(
        FUSED_CTAS == 376
            && 4 * 24 + 4 * 23 == 188
            && 32 + 32 + 96 + 96 == 256
            && 9 + 247 == 256
            && 247 / 23 == 10
            && 247u32.div_ceil(22) == 12
            && (12 - 8) * 2 == 8,
        "S7-F3 CTA/quad partition invariants drifted"
    );
    if (l & 3) == 3 || cx.is_barrier_walk() || cx.args == 0 || cx.wt == 0 || cx.bx >= FUSED_CTAS {
        return GdnWave1Preload::invalid();
    }
    let kk = *((cx.args + (A_K as u64) * 8) as *const u64) as u32;
    let m0u = *((cx.args + (A_M0 as u64) * 8) as *const u64) as u32;
    let m1u = *((cx.args + (A_M1 as u64) * 8) as *const u64) as u32;
    let m2u = *((cx.args + (A_M2 as u64) * 8) as *const u64) as u32;
    let m3u = *((cx.args + (A_M3 as u64) * 8) as *const u64) as u32;
    let wt_mxfp8 =
        *((cx.wt + ((l as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let g_layer = (l - (l >> 2)) as usize;
    let ok_shape = kk == 2560 && m0u == 10240 && m1u == 6144 && m2u == 48 && m3u == 48 && g_layer < 36;
    if !ok_shape {
        return GdnWave1Preload::invalid();
    }
    let mut low_or = 0u64;
    let mut p = 0usize;
    while p < 4 {
        let wp_tbl = *((cx.args + ((A_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
        let sp_tbl = *((cx.args + ((A_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
        if wp_tbl.is_null() || sp_tbl.is_null() {
            return GdnWave1Preload::invalid();
        }
        let wv = *wp_tbl.add(g_layer);
        let sv = *sp_tbl.add(g_layer);
        if wv == 0 || sv == 0 {
            return GdnWave1Preload::invalid();
        }
        low_or |= wv | sv;
        p += 1;
    }
    let mxfp8_ok = wt_mxfp8 || {
        let wp0 = *((cx.args + (A_W0 as u64) * 8) as *const u64) as *const u64;
        let sp0 = *((cx.args + (A_W0_S as u64) * 8) as *const u64) as *const u64;
        let w0 = *wp0.add(g_layer);
        let s0 = *sp0.add(g_layer);
        s0 > w0 && (s0 - w0) == 10240u64 * 2560u64
    };
    if !mxfp8_ok || (low_or & 31) != 0 {
        return GdnWave1Preload::invalid();
    }

    let tid_u = cx.tid as u32;
    let lane = tid_u & 31;
    let wid = tid_u >> 5;
    let (_, _, h_qk, lcta, grp_ctas) = s7_f3_map_cta(cx.bx as u32);
    let (lq_s, _) = s7_f3_cta_quad_range(lcta, grp_ctas);
    let (tp0, r0) = s7_f3_resolve_quad(h_qk, lq_s + wid);
    let wp_tbl0 = *((cx.args + ((A_W0 + (tp0 as usize) * 2) as u64) * 8) as *const u64) as *const u64;
    let sp_tbl0 =
        *((cx.args + ((A_W0 + (tp0 as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
    let tw0 = *wp_tbl0.add(g_layer) as *const u8;
    let tsc0 = *sp_tbl0.add(g_layer) as *const u8;
    let s_lane_off = if lane < 8 {
        (lane << 2) as usize
    } else if lane < 16 {
        (160 + ((lane - 8) << 2)) as usize
    } else {
        0usize
    };
    let w_ptr0 = tw0.add(r0 as usize * 2560 + (lane * 32) as usize);
    let s_ptr0 = tsc0.add(r0 as usize * 80 + s_lane_off);

    let w0a = super::w_ldg_v4_u64(w_ptr0 as *const u32);
    let sc0 = if lane < 16 {
        ld_nc_u32(s_ptr0 as *const u32)
    } else {
        0u32
    };
    let w0b = super::w_ldg_v4_u64(w_ptr0.add(5120) as *const u32);
    let w1a = super::w_ldg_v4_u64(w_ptr0.add(1024) as *const u32);
    let sc1 = if lane < 16 {
        ld_nc_u32(s_ptr0.add(32) as *const u32)
    } else {
        0u32
    };
    let w1b = super::w_ldg_v4_u64(w_ptr0.add(6144) as *const u32);
    GdnWave1Preload {
        w0a,
        w0b,
        w1a,
        w1b,
        sc0,
        sc1,
        valid: 1,
    }
}

/// Stage-7D `HC_ATTN -> GDN` Verify Wave-0 preload (`36` GDN layers):
/// - Strictly read-only (`0` traps, `0` barriers, `0` writes, never touches `PB_X` / `d_cur`).
/// - Pre-issues `kc = 0` (`k0 = 0`) row `a` (`lr_s + hw`) + row `b` (`lr_s + hw + 16`)
///   `2 x w_ldg_v4_u64` (`32 KB/SM` in flight) + `2 x u32` scales across `HC_ATTN -> GDN`
///   barrier RTT (`19` live GPRs; `w1a/w1b` are compile-time zeros -> `0` spill risk).
#[inline(always)]
pub(crate) unsafe fn preload_verify_gdn_wave0(cx: &Ctx, l: u32) -> GdnWave1Preload {
    const _: () = assert!(
        FUSED_CTAS == 376
            && 1030 / 24 == 42
            && 32 <= 42
            && 1030u32.div_ceil(23) == 45,
        "S7D verify GDN Wave-0 preload requires >= 32 rows/CTA so has_a & has_b always hold"
    );
    if (l & 3) == 3 || cx.is_barrier_walk() || cx.args == 0 || cx.wt == 0 || cx.bx >= FUSED_CTAS {
        return GdnWave1Preload::invalid();
    }
    let g_layer = (l - (l >> 2)) as usize;
    let kk = *((cx.args + (PB_K as u64) * 8) as *const u64) as u32;
    let m0 = *((cx.args + (PB_M0 as u64) * 8) as *const u64) as u32;
    let m1 = *((cx.args + (PB_M1 as u64) * 8) as *const u64) as u32;
    let m2 = *((cx.args + (PB_M2 as u64) * 8) as *const u64) as u32;
    let m3 = *((cx.args + (PB_M3 as u64) * 8) as *const u64) as u32;
    let prew = *((cx.args + (PB_PREW as u64) * 8) as *const u64) as u32;
    let n_row = *((cx.args + (PB_NROW as u64) * 8) as *const u64) as u32;
    if g_layer >= GDN_BANK_LEN_PRE
        || kk != 2560
        || m0 != 10240
        || m1 != 6144
        || m2 != 48
        || m3 != 48
        || prew == 0
        || prew > super::fused::VERIFY_W
        || n_row == 0
        || n_row > prew
    {
        return GdnWave1Preload::invalid();
    }
    let wt_mxfp8 =
        *((cx.wt + ((l as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let tid_u = cx.tid as u32;
    let (_, _, h_qk, lcta, grp_ctas) = s7_f3_map_cta(cx.bx as u32);
    if !super::fused::verify_simt_0ulp(cx.args) {
        let wy = tid_u >> 5;
        let lane = tid_u & 31;
        let rr = lane >> 2;
        let q = lane & 3;
        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
        let lt_s = (lcta * 64) / grp_ctas;
        let lt = lt_s + (wy >> 2);
        let sub_w = wy & 3;
        let (tp, r0) = s7c_f3_resolve_tile(h_qk, lt);
        let wp =
            *((cx.args + ((PB_W0 + (tp as usize) * 2) as u64) * 8) as *const u64) as *const u64;
        let sp =
            *((cx.args + ((PB_W0 + (tp as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
        if wp.is_null() || sp.is_null() {
            return GdnWave1Preload::invalid();
        }
        let w_base = *wp.add(g_layer);
        let s_base = *sp.add(g_layer);
        if w_base == 0 || s_base == 0 || ((w_base | s_base) & 31) != 0 {
            return GdnWave1Preload::invalid();
        }
        let mxfp8_ok = wt_mxfp8 || {
            let (w0, s0) = if tp == 0 {
                (w_base, s_base)
            } else {
                let wp0 = *((cx.args + (PB_W0 as u64) * 8) as *const u64) as *const u64;
                let sp0 = *((cx.args + ((PB_W0 + 1) as u64) * 8) as *const u64) as *const u64;
                if wp0.is_null() || sp0.is_null() {
                    (0u64, 0u64)
                } else {
                    (*wp0.add(g_layer), *sp0.add(g_layer))
                }
            };
            s0 > w0 && (s0 - w0) == 10240u64 * 2560u64
        };
        if !mxfp8_ok {
            return GdnWave1Preload::invalid();
        }
        let tw = w_base as *const u8;
        let tsc = s_base as *const u8;
        let k_off = (sub_w << 7) + (q << 5);
        let p0 = tw.add(((r0 + rr) * 2560 + k_off) as usize);
        let p1 = tw.add(((r0 + rr + 8) * 2560 + k_off) as usize);
        let w0a = super::w_ldg_v4_u64_l2ef(p0 as *const u32);
        let w0b = super::w_ldg_v4_u64_l2ef(p1 as *const u32);
        let sc0 = super::tc_ld_nc_u32(
            tsc.add(((r0 + sfa_lo) * 80 + (sub_w << 2)) as usize) as *const u32,
        );
        if q == 0 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(512));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p1.add(512));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(1024));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p1.add(1024));
            // Warm all 16 rows x 80 B = 1,280 B (10+1 L2 lines) of Tiles 0 & 1 UE8M0 scales.
            let sl_p = (sub_w << 3) | rr;
            if sl_p <= 10 {
                let sc_off = if sl_p < 10 { sl_p << 7 } else { 1276u32 };
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") tsc.add((r0 * 80 + sc_off) as usize),
                );
            }
        }
        return GdnWave1Preload {
            w0a,
            w0b,
            w1a: (0, 0, 0, 0),
            w1b: (0, 0, 0, 0),
            sc0,
            sc1: 0,
            valid: 1,
        };
    }

    let mut low_or = 0u64;
    let mut p = 0usize;
    while p < 4 {
        let wp_tbl = *((cx.args + ((PB_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
        let sp_tbl = *((cx.args + ((PB_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
        if wp_tbl.is_null() || sp_tbl.is_null() {
            return GdnWave1Preload::invalid();
        }
        let wv = *wp_tbl.add(g_layer);
        let sv = *sp_tbl.add(g_layer);
        if wv == 0 || sv == 0 {
            return GdnWave1Preload::invalid();
        }
        low_or |= wv | sv;
        p += 1;
    }
    let mxfp8_ok = wt_mxfp8 || {
        let wp0 = *((cx.args + (PB_W0 as u64) * 8) as *const u64) as *const u64;
        let sp0 = *((cx.args + ((PB_W0 + 1) as u64) * 8) as *const u64) as *const u64;
        let w0 = *wp0.add(g_layer);
        let s0 = *sp0.add(g_layer);
        s0 > w0 && (s0 - w0) == 10240u64 * 2560u64
    };
    if !mxfp8_ok || (low_or & 31) != 0 {
        return GdnWave1Preload::invalid();
    }

    let hw = tid_u >> 4; // 0..15
    let sl = tid_u & 15; // 0..15
    let lr_s = (lcta * 1030) / grp_ctas;

    let (tp_a, r_a) = s7c_f3_resolve_row(h_qk, lr_s + hw);
    let wp_a = *((cx.args + ((PB_W0 + (tp_a as usize) * 2) as u64) * 8) as *const u64) as *const u64;
    let sp_a =
        *((cx.args + ((PB_W0 + (tp_a as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
    let tw_a = *wp_a.add(g_layer) as *const u8;
    let tsc_a = *sp_a.add(g_layer) as *const u8;
    let w0a = super::w_ldg_v4_u64_l2ef(tw_a.add((r_a * 2560 + (sl << 5)) as usize) as *const u32);
    let sc0 = if sl < 4 {
        ld_nc_u32(tsc_a.add((r_a * 80 + (sl << 2)) as usize) as *const u32)
    } else {
        0u32
    };

    let (tp_b, r_b) = s7c_f3_resolve_row(h_qk, lr_s + hw + 16);
    let wp_b = *((cx.args + ((PB_W0 + (tp_b as usize) * 2) as u64) * 8) as *const u64) as *const u64;
    let sp_b =
        *((cx.args + ((PB_W0 + (tp_b as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
    let tw_b = *wp_b.add(g_layer) as *const u8;
    let tsc_b = *sp_b.add(g_layer) as *const u8;
    let w0b = super::w_ldg_v4_u64_l2ef(tw_b.add((r_b * 2560 + (sl << 5)) as usize) as *const u32);
    let sc1 = if sl < 4 {
        ld_nc_u32(tsc_b.add((r_b * 80 + (sl << 2)) as usize) as *const u32)
    } else {
        0u32
    };

    GdnWave1Preload {
        w0a,
        w0b,
        w1a: (0, 0, 0, 0),
        w1b: (0, 0, 0, 0),
        sc0,
        sc1,
        valid: 1,
    }
}

/// Stage-7 `S7-F3` Phase-1 group-localized MXFP8 `gdn_multi`:
/// - Consumes pre-issued `GdnWave1Preload` directly across `stage_gdn_x_and_tbl` (`0` PHI `MOV`s).
/// - `lcta == 0` computes `alpha[3*h_qk..+3]` + `beta[3*h_qk..+3]` on Wave-2 warps `2..8` and writes
///   BOTH `d_alpha`/`d_decay` and `d_beta`/`d_beta_s` inline (`0` `d_gdn_ctr` atomics, `0`-ULP exact).
/// - Signals `gdn_grp_ctr[h_qk]` via `red.release.gpu.global.add.u32` after `bar.sync 0, 256`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s7_f3_gdn_multi_group(
    args_in: u64,
    bx_in: u32,
    tid_in: u32,
    l_in: u32,
    sh0: *mut f32,
    grp_ctr_in: u64,
    preload: GdnWave1Preload,
) {
    let mut args_u = args_in;
    let mut bx_u = bx_in;
    let mut tid_u = tid_in;
    let mut l_u = l_in;
    let mut grp_ctr_u = grp_ctr_in;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+l") grp_ctr_u,
        clobber("memory"),
    );

    let g_layer = (l_u - (l_u >> 2)) as usize;
    let x = *((args_u + (A_X as u64) * 8) as *const u64) as *const f32;
    let tbl = sh0.add(TBL) as *mut u32;
    let x_sh = sh0.add(super::fused::ARENA_W_X_STAGE.0);
    let x_sh_s = shared::cvta_generic_to_shared_u32(x_sh as *const u8);

    let lane = tid_u & 31;
    let wid = tid_u >> 5;
    let half = lane >> 4;
    let sl = lane & 15;
    let sl_off_s = x_sh_s + (sl << 4);
    let sc_sh = (lane & 3) << 3;
    let s_lane_off = if lane < 8 {
        (lane << 2) as usize
    } else if lane < 16 {
        (160 + ((lane - 8) << 2)) as usize
    } else {
        0usize
    };

    let (_, _, h_qk, lcta, grp_ctas) = s7_f3_map_cta(bx_u);
    let (lq_s, lq_e) = s7_f3_cta_quad_range(lcta, grp_ctas);
    let n_quads = lq_e - lq_s; // 9 on lcta == 0, 10..=12 on lcta > 0

    // ---- Wave 1 (8/8 warps, quads `lq_s + 0..8`) -----------------------------
    let (tp0, r0) = s7_f3_resolve_quad(h_qk, lq_s + wid);
    if preload.valid != 0 {
        // Overlap `B2`-preloaded `64 KB/SM` weight flight directly with `x` SMEM staging (`0` PHIs).
        stage_gdn_x_and_tbl(args_u, g_layer, tid_u, 2560, x, tbl, x_sh_s, true);

        let tw0 = tbl_get(tbl, tp0 as usize * 2) as *const u8;
        let tsc0 = tbl_get(tbl, tp0 as usize * 2 + 1) as *const u8;
        let w_ptr0 = tw0.add(r0 as usize * 2560 + (lane * 32) as usize);
        let s_ptr0 = tsc0.add(r0 as usize * 80 + s_lane_off);

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        // Step 0 (`kb = 0`): consume `preload.w0a/w0b/sc0`, issue `kb = 2`.
        let (w2a, sc2, w2b) = {
            let scl_a = ue8m0_to_f32(((warp::shuffle(preload.sc0, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let scl_b =
                ue8m0_to_f32(((warp::shuffle(preload.sc0, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + (half << 11);
            let (da_e, db_e) =
                dot16_e4m3_pair_lo_u64(preload.w0a.0, preload.w0a.1, preload.w0b.0, preload.w0b.1, xb_s);
            let nw_a = super::w_ldg_v4_u64(w_ptr0.add(2048) as *const u32);
            let nsc = if lane < 16 {
                ld_nc_u32(s_ptr0.add(64) as *const u32)
            } else {
                0u32
            };
            let (da_o, db_o) =
                dot16_e4m3_pair_hi_u64(preload.w0a.2, preload.w0a.3, preload.w0b.2, preload.w0b.3, xb_s);
            acc0 = scl_a.mul_add(da_e + da_o, acc0);
            acc2 = scl_b.mul_add(db_e + db_o, acc2);
            let nw_b = super::w_ldg_v4_u64(w_ptr0.add(7168) as *const u32);
            (nw_a, nsc, nw_b)
        };
        // Step 1 (`kb = 1`): consume `preload.w1a/w1b/sc1`, issue `kb = 3`.
        let (w3a, sc3, w3b) = {
            let scl_a = ue8m0_to_f32(((warp::shuffle(preload.sc1, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let scl_b =
                ue8m0_to_f32(((warp::shuffle(preload.sc1, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((2 + half) << 11);
            let (da_e, db_e) =
                dot16_e4m3_pair_lo_u64(preload.w1a.0, preload.w1a.1, preload.w1b.0, preload.w1b.1, xb_s);
            let nw_a = super::w_ldg_v4_u64(w_ptr0.add(3072) as *const u32);
            let nsc = if lane < 16 {
                ld_nc_u32(s_ptr0.add(96) as *const u32)
            } else {
                0u32
            };
            let (da_o, db_o) =
                dot16_e4m3_pair_hi_u64(preload.w1a.2, preload.w1a.3, preload.w1b.2, preload.w1b.3, xb_s);
            acc0 = scl_a.mul_add(da_e + da_o, acc0);
            acc2 = scl_b.mul_add(db_e + db_o, acc2);
            let nw_b = super::w_ldg_v4_u64(w_ptr0.add(8192) as *const u32);
            (nw_a, nsc, nw_b)
        };
        // Step 2 (`kb = 2`): issue `kb = 4`.
        let (w4a, sc4, w4b) = {
            let scl_a = ue8m0_to_f32(((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let scl_b =
                ue8m0_to_f32(((warp::shuffle(sc2, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
            let kc = if half == 0 { 4u32 } else { 0u32 };
            let xb_s = sl_off_s + (kc << 11);
            let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w2a.0, w2a.1, w2b.0, w2b.1, xb_s);
            let nw_a = super::w_ldg_v4_u64(w_ptr0.add(4096) as *const u32);
            let nsc = if lane < 16 {
                ld_nc_u32(s_ptr0.add(128) as *const u32)
            } else {
                0u32
            };
            let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w2a.2, w2a.3, w2b.2, w2b.3, xb_s);
            let sa = da_e + da_o;
            let sb = db_e + db_o;
            if half == 0 {
                acc0 = scl_a.mul_add(sa, acc0);
                acc2 = scl_b.mul_add(sb, acc2);
            } else {
                acc1 = scl_a.mul_add(sa, acc1);
                acc3 = scl_b.mul_add(sb, acc3);
            }
            let nw_b = super::w_ldg_v4_u64(w_ptr0.add(9216) as *const u32);
            (nw_a, nsc, nw_b)
        };
        // Step 3 (`kb = 3`)
        {
            let scl_a = ue8m0_to_f32(((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let scl_b =
                ue8m0_to_f32(((warp::shuffle(sc3, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((1 + half) << 11);
            let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w3a.0, w3a.1, w3b.0, w3b.1, xb_s);
            let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w3a.2, w3a.3, w3b.2, w3b.3, xb_s);
            acc1 = scl_a.mul_add(da_e + da_o, acc1);
            acc3 = scl_b.mul_add(db_e + db_o, acc3);
        }
        // Stage-7E zero-GPR L2 prefetch of Wave-2 weights (`w0..w2`) while `w3a/w3b` are dead,
        // overlapping ~200 cycles of Wave-2 RTT behind Step 4 + Wave-1 reduce/store (`+0` peak GPRs).
        {
            let rem_p_pf = (n_quads - 8) << 1;
            if wid < rem_p_pf {
                let (tp_pf, rq_pf) = s7_f3_resolve_quad(h_qk, lq_s + 8 + (wid >> 1));
                let r0_pf = rq_pf + ((wid & 1) << 1);
                let tw_pf = tbl_get(tbl, tp_pf as usize * 2) as *const u8;
                let wp_pf = tw_pf.add(r0_pf as usize * 2560 + (lane * 32) as usize);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_pf);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_pf.add(1024));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_pf.add(2048));
            } else if lcta == 0 {
                let is_beta_pf = wid >= 5;
                let tp_pf: u32 = if is_beta_pf { 3 } else { 2 };
                let hv_pf = h_qk * 3 + if is_beta_pf { wid - 5 } else { wid - 2 };
                let tw_pf = tbl_get(tbl, tp_pf as usize * 2) as *const u8;
                let wp_pf = tw_pf.add(hv_pf as usize * 2560 + (lane * 32) as usize);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_pf);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_pf.add(1024));
                if lane < 16 {
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_pf.add(2048));
                }
            }
        }
        // Step 4 (`kb = 4`)
        {
            let scl_a = ue8m0_to_f32(((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let scl_b =
                ue8m0_to_f32(((warp::shuffle(sc4, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((3 + half) << 11);
            let (da_e, db_e) = dot16_e4m3_pair_lo_u64(w4a.0, w4a.1, w4b.0, w4b.1, xb_s);
            let (da_o, db_o) = dot16_e4m3_pair_hi_u64(w4a.2, w4a.3, w4b.2, w4b.3, xb_s);
            acc1 = scl_a.mul_add(da_e + da_o, acc1);
            acc3 = scl_b.mul_add(db_e + db_o, acc3);
        }

        let (s0, s1, s2, s3) = warp_reduce4_sum_f32(acc0, acc1, acc2, acc3);
        if lane == 0 {
            let to = load_decode_out_ptr(args_u, tp0).add(r0 as usize);
            if ((to as usize) & 15) == 0 {
                super::st_v4_f32(to, s0, s1, s2, s3);
            } else {
                *to = s0;
                *to.add(1) = s1;
                *to.add(2) = s2;
                *to.add(3) = s3;
            }
        }
    } else {
        // Cold fallback (if caller passed unpreloaded `GdnWave1Preload::invalid()`).
        stage_gdn_x_and_tbl(args_u, g_layer, tid_u, 2560, x, tbl, x_sh_s, true);
        let tw0 = tbl_get(tbl, tp0 as usize * 2) as *const u8;
        let tsc0 = tbl_get(tbl, tp0 as usize * 2 + 1) as *const u8;
        let w_ptr0 = tw0.add(r0 as usize * 2560 + (lane * 32) as usize);
        let s_ptr0 = tsc0.add(r0 as usize * 80 + s_lane_off);
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut kb = 0u32;
        while kb < 5 {
            let wa = super::w_ldg_v4_u64(w_ptr0.add((kb * 1024) as usize) as *const u32);
            let wb = super::w_ldg_v4_u64(w_ptr0.add((kb * 1024 + 5120) as usize) as *const u32);
            let sc = if lane < 16 {
                ld_nc_u32(s_ptr0.add((kb * 32) as usize) as *const u32)
            } else {
                0u32
            };
            let scl_a = ue8m0_to_f32(((warp::shuffle(sc, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let scl_b = ue8m0_to_f32(((warp::shuffle(sc, 8 + (lane >> 2)) >> sc_sh) & 0xFF) as u8);
            let kc_raw = (kb << 1) + half;
            let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
            let xb_s = sl_off_s + (kc << 11);
            let (da_e, db_e) = dot16_e4m3_pair_lo_u64(wa.0, wa.1, wb.0, wb.1, xb_s);
            let (da_o, db_o) = dot16_e4m3_pair_hi_u64(wa.2, wa.3, wb.2, wb.3, xb_s);
            let sa = da_e + da_o;
            let sb = db_e + db_o;
            if kc_raw < 5 {
                acc0 = scl_a.mul_add(sa, acc0);
                acc2 = scl_b.mul_add(sb, acc2);
            } else {
                acc1 = scl_a.mul_add(sa, acc1);
                acc3 = scl_b.mul_add(sb, acc3);
            }
            kb += 1;
        }
        let (s0, s1, s2, s3) = warp_reduce4_sum_f32(acc0, acc1, acc2, acc3);
        if lane == 0 {
            let to = load_decode_out_ptr(args_u, tp0).add(r0 as usize);
            if ((to as usize) & 15) == 0 {
                super::st_v4_f32(to, s0, s1, s2, s3);
            } else {
                *to = s0;
                *to.add(1) = s1;
                *to.add(2) = s2;
                *to.add(3) = s3;
            }
        }
    }

    // ---- Wave 2: tail pairs (`2..=8`) + `lcta == 0` inline `alpha`/`beta` -> `decay`/`beta_s` ----
    let rem_p = (n_quads - 8) << 1; // 2 on lcta==0, 4..=8 on lcta>0 -> 0 Wave 3!
    let s_pair_off = ((lane & 7) << 2) as usize;
    if wid < rem_p {
        let lq_p = lq_s + 8 + (wid >> 1);
        let (tp, rq) = s7_f3_resolve_quad(h_qk, lq_p);
        let r0 = rq + ((wid & 1) << 1);
        let tw = tbl_get(tbl, tp as usize * 2) as *const u8;
        let tsc = tbl_get(tbl, tp as usize * 2 + 1) as *const u8;
        let w_ptr = tw.add(r0 as usize * 2560 + (lane * 32) as usize);
        let s_ptr = tsc.add(r0 as usize * 80 + s_pair_off);

        let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
        let sc0 = if lane < 8 {
            ld_nc_u32(s_ptr as *const u32)
        } else {
            0u32
        };
        let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
        let sc1 = if lane < 8 {
            ld_nc_u32(s_ptr.add(32) as *const u32)
        } else {
            0u32
        };
        let w2 = super::w_ldg_v4_u64(w_ptr.add(2048) as *const u32);
        let sc2 = if lane < 8 {
            ld_nc_u32(s_ptr.add(64) as *const u32)
        } else {
            0u32
        };
        let w3 = super::w_ldg_v4_u64(w_ptr.add(3072) as *const u32);
        let sc3 = if lane < 8 {
            ld_nc_u32(s_ptr.add(96) as *const u32)
        } else {
            0u32
        };

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;

        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + (half << 11);
            let da_even = dot16_e4m3_single_lo_u64(w0.0, w0.1, xb_s);
            let da_odd = dot16_e4m3_single_hi_u64(w0.2, w0.3, xb_s);
            acc0 = scl.mul_add(da_even + da_odd, acc0);
        }
        let w4 = super::w_ldg_v4_u64(w_ptr.add(4096) as *const u32);
        let sc4 = if lane < 8 {
            ld_nc_u32(s_ptr.add(128) as *const u32)
        } else {
            0u32
        };
        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((2 + half) << 11);
            let da_even = dot16_e4m3_single_lo_u64(w1.0, w1.1, xb_s);
            let da_odd = dot16_e4m3_single_hi_u64(w1.2, w1.3, xb_s);
            acc0 = scl.mul_add(da_even + da_odd, acc0);
        }
        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let kc = if half == 0 { 4u32 } else { 0u32 };
            let xb_s = sl_off_s + (kc << 11);
            let da_even = dot16_e4m3_single_lo_u64(w2.0, w2.1, xb_s);
            let da_odd = dot16_e4m3_single_hi_u64(w2.2, w2.3, xb_s);
            let sa = da_even + da_odd;
            if half == 0 {
                acc0 = scl.mul_add(sa, acc0);
            } else {
                acc1 = scl.mul_add(sa, acc1);
            }
        }
        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((1 + half) << 11);
            let da_even = dot16_e4m3_single_lo_u64(w3.0, w3.1, xb_s);
            let da_odd = dot16_e4m3_single_hi_u64(w3.2, w3.3, xb_s);
            acc1 = scl.mul_add(da_even + da_odd, acc1);
        }
        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((3 + half) << 11);
            let da_even = dot16_e4m3_single_lo_u64(w4.0, w4.1, xb_s);
            let da_odd = dot16_e4m3_single_hi_u64(w4.2, w4.3, xb_s);
            acc1 = scl.mul_add(da_even + da_odd, acc1);
        }
        let (s0, s1) = warp_reduce2_sum_f32(acc0, acc1);
        if lane == 0 {
            let to = load_decode_out_ptr(args_u, tp).add(r0 as usize);
            *to = s0;
            *to.add(1) = s1;
        }
    } else if lcta == 0 {
        // Warps `2..5`: `alpha[3*h_qk + 0..3]` (`tp=2`) -> `*o2` & `*decay`.
        // Warps `5..8`: `beta[3*h_qk + 0..3]`  (`tp=3`) -> `*o3` & `*beta_s`.
        let is_beta = wid >= 5;
        let tp: u32 = if is_beta { 3 } else { 2 };
        let h_v = h_qk * 3 + if is_beta { wid - 5 } else { wid - 2 };
        let tw = tbl_get(tbl, tp as usize * 2) as *const u8;
        let tsc = tbl_get(tbl, tp as usize * 2 + 1) as *const u8;
        let w_ptr = tw.add(h_v as usize * 2560 + (lane * 32) as usize);
        let s_ptr = tsc.add(h_v as usize * 80 + s_pair_off);

        let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
        let sc0 = if lane < 8 {
            ld_nc_u32(s_ptr as *const u32)
        } else {
            0u32
        };
        let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
        let sc1 = if lane < 8 {
            ld_nc_u32(s_ptr.add(32) as *const u32)
        } else {
            0u32
        };
        let w2 = if lane < 16 {
            super::w_ldg_v4_u64(w_ptr.add(2048) as *const u32)
        } else {
            (0, 0, 0, 0)
        };
        let sc2 = if lane < 4 {
            ld_nc_u32(s_ptr.add(64) as *const u32)
        } else {
            0u32
        };

        let mut acc = 0.0f32;
        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + (half << 11);
            let da_e = dot16_e4m3_single_lo_u64(w0.0, w0.1, xb_s);
            let da_o = dot16_e4m3_single_hi_u64(w0.2, w0.3, xb_s);
            acc = scl.mul_add(da_e + da_o, acc);
        }
        {
            let scl = ue8m0_to_f32(((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF) as u8);
            let xb_s = sl_off_s + ((2 + half) << 11);
            let da_e = dot16_e4m3_single_lo_u64(w1.0, w1.1, xb_s);
            let da_o = dot16_e4m3_single_hi_u64(w1.2, w1.3, xb_s);
            acc = scl.mul_add(da_e + da_o, acc);
        }
        {
            let sc2_shfl = warp::shuffle(sc2, (lane & 15) >> 2);
            if half == 0 {
                let scl = ue8m0_to_f32(((sc2_shfl >> sc_sh) & 0xFF) as u8);
                let xb_s = sl_off_s + (4u32 << 11);
                let da_e = dot16_e4m3_single_lo_u64(w2.0, w2.1, xb_s);
                let da_o = dot16_e4m3_single_hi_u64(w2.2, w2.3, xb_s);
                acc = scl.mul_add(da_e + da_o, acc);
            }
        }
        let val = warp::reduce_sum_f32(acc);
        if lane == 0 {
            let to = load_decode_out_ptr(args_u, tp);
            *to.add(h_v as usize) = val;
            if is_beta {
                let beta_s = *((args_u + (A_BS as u64) * 8) as *const u64) as *mut f32;
                *beta_s.add(h_v as usize) = sigmoid(val);
            } else {
                let a_log = (*((args_u + (A_ALOG as u64) * 8) as *const u64) as *const f32)
                    .add(g_layer * 48 + h_v as usize);
                let dt_bias = (*((args_u + (A_DTBIAS as u64) * 8) as *const u64) as *const f32)
                    .add(g_layer * 48 + h_v as usize);
                let decay = *((args_u + (A_DECAY as u64) * 8) as *const u64) as *mut f32;
                let a = -(*a_log).exp();
                let xx = val + *dt_bias;
                let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
                *decay.add(h_v as usize) = (sp * a).exp();
            }
        }
    }

    ptx_asm!(
        "bar.sync 0, %0;",
        in("r") super::fused::FUSED_THREADS as u32,
        clobber("memory"),
    );
    if tid_u == 0 {
        ptx_asm!(
            "red.release.gpu.global.add.u32 [%0], 1;",
            in("l") grp_ctr_u as *mut u32,
            clobber("memory"),
        );
    }
}

/// Stage-7 `S7-F3` locked entrypoint called by `fused.rs::decode_round`:
/// orchestrates Phase 1 (`gdn_multi`) -> `gdn_grp_ctr[h_qk]` -> Phase 2 (`gdn_conv_step`) ->
/// `gdn_half_ctr[h_half]` -> Phase 3 (`out_proj_mxfp8_half_dec_cta_inner`) -> `op_pair_ctr[lx]`
/// with opaque `ptx_asm!` lifetime fences between all 3 phases (`0` spills, `<= 12,288 B` SMEM).
#[inline(always)]
pub(crate) unsafe fn run_s7_f3_gdn_fused(
    cx: &Ctx,
    l: u32,
    s7_ctr_base: u64,
    s7_gen: u32,
    preload: GdnWave1Preload,
) {
    if (l & 3) == 3 || cx.is_barrier_walk() || s7_ctr_base == 0 || cx.bx >= FUSED_CTAS {
        return;
    }

    let (_, _, h_qk0, _, _) = s7_f3_map_cta(cx.bx as u32);
    let grp_ctr0 = s7_ctr_base + 1024 + (h_qk0 as u64) * 128;
    run_s7_f3_gdn_multi_group(
        cx.args,
        cx.bx as u32,
        cx.tid as u32,
        l,
        cx.sh_f32(0),
        grp_ctr0,
        preload,
    );

    // Opaque lifetime fence Phase 1 -> Phase 2 (kills all Phase 1 GPRs).
    let mut dt_u = cx.dt;
    let mut wt_u = cx.wt;
    let mut args_u = cx.args;
    let mut ctr_u = s7_ctr_base;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut gen_u = s7_gen;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+l") ctr_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") gen_u,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: wt_u,
            args: args_u,
            aux: 0,
        };
        let (h_half, _lx, h_qk, lcta, grp_ctas) = s7_f3_map_cta(bx_u);
        let g_layer = l_u - (l_u >> 2);
        let gen_gdn = gen_u.wrapping_sub(1).wrapping_mul(36).wrapping_add(g_layer + 1);
        let grp_ctr = (ctr_u + 1024 + (h_qk as u64) * 128) as *const u32;
        let half_ctr = (ctr_u + 3072 + (h_half as u64) * 128) as *mut u32;
        super::fused_st_gdn_step::run_s7_f3_conv_step_group(
            &lcx,
            l_u,
            h_qk,
            lcta,
            grp_ctas,
            grp_ctr,
            gen_gdn.wrapping_mul(grp_ctas),
            half_ctr,
        );
    }

    // Opaque lifetime fence Phase 2 -> Phase 3 (kills all Phase 2 GPRs).
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+l") ctr_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") gen_u,
        clobber("memory"),
    );

    {
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1, // non-zero sentinel: caller already gated `is_barrier_walk()`; `run_s7_half_dec` never derefs `wt`
            args: args_u,
            aux: 0,
        };
        let (h_half, lx, _h_qk, _lcta, _grp_ctas) = s7_f3_map_cta(bx_u);
        let g_layer = l_u - (l_u >> 2);
        let gen_gdn = gen_u.wrapping_sub(1).wrapping_mul(36).wrapping_add(g_layer + 1);
        let half_ctr = (ctr_u + 3072 + (h_half as u64) * 128) as *const u32;
        let op_pair_ctr = (ctr_u + 4096 + (lx as u64) * 64) as *mut u32;
        super::fused_st_out_proj::run_s7_half_dec(
            &lcx,
            l_u,
            lx,
            h_half,
            half_ctr,
            gen_gdn.wrapping_mul(24),
            op_pair_ctr,
        );
    }
}

// ===========================================================================
// PF07-GDN-PROJ -- `run_pre` / `run_pre_w` / `run_verify`:
//   w-row (`PRE_W = 16` / `VERIFY_W = 8`) prefill & speculative verify twins.
// ===========================================================================

/// P_QKV = 43 window base (BRIEF-P1 2.4); PF01 publishes the const in fused.rs.
const PB: usize = super::fused::P_QKV as usize * super::fused::ARG_STRIDE;
const PB_W0: usize = PB + 0; // 0..7   the four (weight, scale) bank tables
const PB_O0: usize = PB + 8; // 8..11  b.qkv / b.z / b.alpha / b.beta
const PB_X: usize = PB + 12; // 12     b.cur (GEMV input, [t][2560])
const PB_ALOG: usize = PB + 13; // 13     d_a_log flat base, body adds g*48
const PB_DTB: usize = PB + 14; // 14     d_dt_bias flat base, body adds g*48
const PB_DECAY: usize = PB + 15; // 15    b.decay  [t][48]
const PB_BS: usize = PB + 16; // 16     b.beta_s [t][48]
const PB_NROW: usize = PB + 17; // 17     real rows this chunk (1..=PRE_W)
const PB_NHEAD: usize = PB + 18; // 18    48 == the decay/beta_s row stride
const PB_M0: usize = PB + 19; // 19..22 10240 / 6144 / 48 / 48, also the four
const PB_M1: usize = PB + 20; //        out-tile row strides, because every
const PB_M2: usize = PB + 21; //        prefill tile is [t][m] with m the leg
const PB_M3: usize = PB + 22; //        row count (native_engine.rs:4313-4316)
const PB_K: usize = PB + 23; // 23     2560 == the x row stride
const PB_PREW: usize = PB + 24; // 24     the host's PRE_W / VERIFY_W / wide W, re-checked at runtime
const PB_CUR_E4M3: usize = PB + 25; // 25 b.cur_e4m3 [W, 2560] u8 (0 => FP32->E4M3 SMEM fallback)
const PB_CUR_SC: usize = PB + 26; // 26   b.cur_sc   [W, 80]   u8
const PB_FLAGS: usize = PB + 27; // 27    bit 0: wide_tc_mxfp8, bit 1: dual_e4m3, bit 2: emit_log_decay_gamma
/// Words of the P_QKV window this stage dereferences; 28..63 stay zero.
pub const PRE_QKV_USED: usize = 28;
/// Wide-`W` maximum prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §1.1).
const PRE_W_MAX: u32 = 2048;
/// Module A `QMMA.SF` MXFP8 CTA tile geometry (`64 x 128 x 32, NS = 3` -> `19,200 B` = `4,800`w).
const WIDE_BM: usize = 64;
const WIDE_BN: usize = 128;
const WIDE_BK: usize = 32;
const WIDE_NS: usize = 3;
const WIDE_A_BYTES: usize = WIDE_BM * WIDE_BK; // 2,048 B
const WIDE_B_BYTES: usize = WIDE_BN * WIDE_BK; // 4,096 B
const WIDE_SFA_OFF: usize = WIDE_A_BYTES + WIDE_B_BYTES; // 6,144 B
const WIDE_SFB_OFF: usize = WIDE_SFA_OFF + WIDE_BM + 16; // 6,224 B
const WIDE_STAGE_BYTES: usize = 6400; // 6,224 + 144 = 6,368 <= 6,400 (16B aligned)
const WIDE_SMEM_WORDS: usize = (WIDE_NS * WIDE_STAGE_BYTES) / 4; // 4,800 words <= 6,144
/// 36, the same census as `run`'s local `GDN_BANK_LEN`; named apart so
/// neither guard can drift without the assert below firing.
const GDN_BANK_LEN_PRE: usize = 36;
/// All 256 threads work here (unlike `run`'s NVFP4 arm, which parks tid >= 128):
/// 8 warps, so a virtual CTA covers 8 projection rows.
const WARPS_PER_CTA: usize = super::fused::FUSED_THREADS as usize / 32;
const VERIFY_W_US: usize = super::fused::VERIFY_ROWS_MAX as usize;


/// Shared epilogue + PAD-ZERO identity writer for a single token row `r` (`0..PRE_W_US`)
/// of projection leg `p` (`0..4`), preserving `#581` Window `92` `VGDN_STAT_STRIDE` /
/// `VGDN_QKV_STRIDE` offsets and `cx.ap_row` addressing.
#[inline(always)]
unsafe fn store_pre_gdn_row(
    cx: &Ctx,
    li: usize,
    r: usize,
    n_row: u32,
    p: usize,
    row: usize,
    ostride: usize,
    one: f32,
    out: *mut f32,
) {
    let args_u = cx.args;
    let stat_stride = super::arg_u64(args_u, super::fused::VGDN_STAT_STRIDE) as usize;
    let g_ep = ((li as u32) - ((li as u32) >> 2)) as usize;
    if (r as u32) < n_row {
        *out.add(r * ostride + row) = one;
        if p == 2 {
            let nheads_us = super::arg_u64(args_u, PB_NHEAD) as usize;
            let a_log = (super::arg_u64(args_u, PB_ALOG) as *const f32).add(g_ep * 48);
            let dt_bias = (super::arg_u64(args_u, PB_DTB) as *const f32).add(g_ep * 48);
            let decay = (super::arg_u64(args_u, PB_DECAY) as *mut f32)
                .add(r * nheads_us + g_ep * stat_stride);
            let a = -(*a_log.add(row)).exp();
            let xx = one + *dt_bias.add(row);
            let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
            *decay.add(row) = (sp * a).exp();
        } else if p == 3 {
            let nheads_us = super::arg_u64(args_u, PB_NHEAD) as usize;
            let beta_s = (super::arg_u64(args_u, PB_BS) as *mut f32)
                .add(r * nheads_us + g_ep * stat_stride);
            *beta_s.add(row) = sigmoid(one);
        }
    } else {
        let qkv_stride = super::arg_u64(args_u, super::fused::VGDN_QKV_STRIDE) as usize;
        if !(p == 0 && qkv_stride != 0 && r >= VERIFY_W_US) {
            *out.add(r * ostride + row) = 0.0f32;
        }
        if p == 2 && (stat_stride == 0 || r < VERIFY_W_US) {
            let nheads_us = super::arg_u64(args_u, PB_NHEAD) as usize;
            let decay = (super::arg_u64(args_u, PB_DECAY) as *mut f32)
                .add(r * nheads_us + g_ep * stat_stride);
            *decay.add(row) = 1.0f32;
        } else if p == 3 && (stat_stride == 0 || r < VERIFY_W_US) {
            let nheads_us = super::arg_u64(args_u, PB_NHEAD) as usize;
            let beta_s = (super::arg_u64(args_u, PB_BS) as *mut f32)
                .add(r * nheads_us + g_ep * stat_stride);
            *beta_s.add(row) = 0.0f32;
        }
    }
}

/// CUTLASS-style L2 CTA swizzle (`pre_4_tma_pdl_overlap.md` §3.2):
/// maps linear persistent tile `vb` in `0..tm_tot*tn_tot` onto `(tm, tn)` with
/// `AlongM` serpentine rasterization in vertical strips of width `1 << GROUP_N_LOG2`.
/// Zero SMEM, zero barriers, ~4 ALU ops per tile.
/// Branchless 32-bit exact `(rem / width, rem % width)` for `width in 1..=7` and `rem < 2^30`:
/// zero `div.u32`, zero `brx.idx` jump table, zero 64-bit `%rd` registers (`-8` GPRs vs `u64`
/// multiply + eliminates `brx.idx` regalloc spikes across all persistent Wide-`W` TC callers).
#[inline(always)]
fn div_rem_u32_1_to_7(rem: u32, width: u32) -> (u32, u32) {
    let q: u32;
    let r: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .u32 %%m, %%q; .reg .pred %%p; \
               mov.u32 %%m, 0x24924925; \
               setp.eq.u32 %%p, %3, 6; selp.u32 %%m, 0x2AAAAAAB, %%m, %%p; \
               setp.eq.u32 %%p, %3, 5; selp.u32 %%m, 0x33333334, %%m, %%p; \
               setp.eq.u32 %%p, %3, 4; selp.u32 %%m, 0x40000000, %%m, %%p; \
               setp.eq.u32 %%p, %3, 3; selp.u32 %%m, 0x55555556, %%m, %%p; \
               setp.eq.u32 %%p, %3, 2; selp.u32 %%m, 0x80000000, %%m, %%p; \
               mul.hi.u32 %%q, %2, %%m; \
               setp.le.u32 %%p, %3, 1; selp.u32 %%q, %2, %%q, %%p; \
               mul.lo.u32 %%m, %%q, %3; \
               sub.u32 %1, %2, %%m; \
               mov.u32 %0, %%q; }",
            out("=r") q,
            out("=r") r,
            in("r") rem,
            in("r") width,
        );
    }
    (q, r)
}

#[inline(always)]
pub(crate) fn swizzle_tile_along_m<const GROUP_N_LOG2: u32>(
    vb: u32,
    tm_tot: u32,
    tn_tot: u32,
) -> (u32, u32) {
    let gn = 1u32 << GROUP_N_LOG2;
    let tiles_per_strip = tm_tot << GROUP_N_LOG2;
    let mut strip = 0u32;
    let mut rem = vb;
    if tiles_per_strip > 0 {
        while rem >= tiles_per_strip {
            rem -= tiles_per_strip;
            strip += 1;
        }
    }
    let n0 = strip << GROUP_N_LOG2;
    let (tm_raw, tn_off) = if n0 + gn <= tn_tot {
        (rem >> GROUP_N_LOG2, rem & (gn - 1))
    } else {
        let width = tn_tot - n0;
        if GROUP_N_LOG2 <= 3 {
            div_rem_u32_1_to_7(rem, width)
        } else {
            let q = rem / width;
            (q, rem - q * width)
        }
    };
    let tm = if (strip & 1) == 0 {
        tm_raw
    } else {
        tm_tot - 1 - tm_raw
    };
    (tm, n0 + tn_off)
}

use super::cvt_e4m3_f32_hw as e4m3_byte_to_f32;

/// Stages one `[BM=64, BK=32]` weight tile (`A_w` + `SFA`) and one `[BN=128, BK=32]`
/// activation tile (`B_x` + `SFB`) into `st_ptr` (`6,400 B` slot) with 0-bank-conflict
/// XOR half-swizzle (`half ^ ((row >> 2) & 1)`).
/// - Fast path (`!residual_pass`): pure `cp.async.cg.16B` on both A & B (null `x_e4m3`/`x_sc`
///   traps fail-fast in `gemm_mxfp8_wide_tc_tile` / `run_pre_impl`).
/// - Dual-E4M3 path (`residual_pass`): warp-per-k32-group on-the-fly `E4M3` + `UE8M0`
///   quantization of `x - dequant(x_hi)` from FP32 `x_f32` directly into swizzled SMEM.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn wide_mxfp8_load_stage(
    st_ptr: *mut u8,
    w: *const u8,
    w_sc: *const u8,
    x_e4m3: *const u8,
    x_sc: *const u8,
    x_f32: *const f32,
    x_f32_stride: u32,
    m0: u32,
    n0: u32,
    ki: u32,
    m_lim: u32,
    n_lim: u32,
    kk: u32,
    groups: u32,
    tid: u32,
    aligned16_w: bool,
    aligned16_x: bool,
    residual_pass: bool,
) {
    let st_a = st_ptr;
    let st_b = st_ptr.add(WIDE_A_BYTES);
    let st_fa = st_ptr.add(WIDE_SFA_OFF);
    let st_fb = st_ptr.add(WIDE_SFB_OFF);
    let k0 = ki * WIDE_BK as u32;

    // 1. A_w [64, 32] E4M3 (128 x 16 B, tid 0..128)
    if tid < 128 {
        let ar = tid >> 1;
        let ah = tid & 1;
        let aswiz = ah ^ ((ar >> 2) & 1);
        let dst = st_a.add((ar * 32 + aswiz * 16) as usize);
        let row = m0 + ar;
        if row < m_lim {
            let src = w.add((row * kk + k0 + ah * 16) as usize);
            if aligned16_w {
                cp_async16(dst, src);
            } else {
                let d32 = dst as *mut u32;
                *d32 = core::ptr::read_unaligned(src as *const u32);
                *d32.add(1) = core::ptr::read_unaligned(src.add(4) as *const u32);
                *d32.add(2) = core::ptr::read_unaligned(src.add(8) as *const u32);
                *d32.add(3) = core::ptr::read_unaligned(src.add(12) as *const u32);
            }
        } else {
            *(dst as *mut u64) = 0;
            *(dst.add(8) as *mut u64) = 0;
        }
    } else if tid < 192 {
        // 2. SFA [64 + 16 guard] UE8M0 (tid 128..192)
        let si = tid - 128;
        let row = m0 + si;
        *st_fa.add(si as usize) = if row < m_lim {
            *w_sc.add((row * groups + ki) as usize)
        } else {
            127u8
        };
        if si < 16 {
            *st_fa.add((WIDE_BM as u32 + si) as usize) = 127u8;
        }
    } else {
        // 2b. Idle threads (`tid 192..256`, 1 per weight row `0..64`) issue lookahead L2
        // prefetches across next-tile weight lines (`+4`, `+8` K-groups = `+128 B`, `+256 B`)
        // and UE8M0 scale lines (`w_sc`) with zero extra GPRs live across `mma.sync`.
        let pr = tid - 192;
        let row = m0 + pr;
        if row < m_lim {
            if (ki & 3) == 0 {
                let pf1 = ki + 4;
                if pf1 < groups {
                    ptx_asm!(
                        "prefetch.global.L2 [%0];",
                        in("l") w.add((row * kk + pf1 * WIDE_BK as u32) as usize),
                    );
                }
                let pf2 = ki + 8;
                if pf2 < groups {
                    ptx_asm!(
                        "prefetch.global.L2 [%0];",
                        in("l") w.add((row * kk + pf2 * WIDE_BK as u32) as usize),
                    );
                }
            } else if (ki & 63) == 1 {
                let sc_row_off = row * groups;
                let sf1 = ki + 3;
                if sf1 < groups {
                    ptx_asm!(
                        "prefetch.global.L2 [%0];",
                        in("l") w_sc.add((sc_row_off + sf1) as usize),
                    );
                }
                let sf2 = ki + 63;
                if sf2 < groups {
                    ptx_asm!(
                        "prefetch.global.L2 [%0];",
                        in("l") w_sc.add((sc_row_off + sf2) as usize),
                    );
                }
            }
        }
    }

    // 3. B_x [128, 32] E4M3 + SFB [128 + 16 guard] UE8M0
    if !residual_pass {
        let br = tid >> 1;
        let bh = tid & 1;
        let bswiz = bh ^ ((br >> 2) & 1);
        let dst = st_b.add((br * 32 + bswiz * 16) as usize);
        let tok = n0 + br;
        if tok < n_lim {
            let src = x_e4m3.add((tok * kk + k0 + bh * 16) as usize);
            if aligned16_x {
                cp_async16(dst, src);
            } else {
                let d32 = dst as *mut u32;
                *d32 = core::ptr::read_unaligned(src as *const u32);
                *d32.add(1) = core::ptr::read_unaligned(src.add(4) as *const u32);
                *d32.add(2) = core::ptr::read_unaligned(src.add(8) as *const u32);
                *d32.add(3) = core::ptr::read_unaligned(src.add(12) as *const u32);
            }
        } else {
            *(dst as *mut u64) = 0;
            *(dst.add(8) as *mut u64) = 0;
        }
        if tid >= 128 {
            let sj = tid - 128;
            let tok_s = n0 + sj;
            *st_fb.add(sj as usize) = if tok_s < n_lim {
                *x_sc.add((tok_s * groups + ki) as usize)
            } else {
                127u8
            };
            if sj < 16 {
                *st_fb.add((WIDE_BN as u32 + sj) as usize) = 127u8;
            }
        }
    } else {
        // On-the-fly FP32 -> E4M3 + UE8M0 (or Dual-E4M3 residual x - dequant(x_hi))
        let wid = tid >> 5;
        let lane = tid & 31;
        let bh = lane >> 4;
        let lo_byte = lane & 15;
        let mut step = 0u32;
        while step < 16 {
            let br = wid * 16 + step;
            let tok = n0 + br;
            let bswiz = bh ^ ((br >> 2) & 1);
            if tok < n_lim && !x_f32.is_null() {
                let mut v = *x_f32.add((tok * x_f32_stride + k0 + lane) as usize);
                let hi_b = *x_e4m3.add((tok * kk + k0 + lane) as usize);
                let hi_s = ue8m0_to_f32(*x_sc.add((tok * groups + ki) as usize));
                v -= e4m3_byte_to_f32(hi_b) * hi_s;
                let av = finite_abs_max(0.0f32, v);
                let amax = warp::reduce_max_f32(av);
                let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                let sv = scale_finite(v, qsc);
                let nb = warp::shuffle_xor_f32(sv, 1);
                if (lane & 1) == 0 {
                    let packed = super::prompt_mma::pm_cvt_e4m3x2(sv, nb);
                    *(st_b.add((br * 32 + bswiz * 16 + lo_byte) as usize) as *mut u16) = packed;
                }
                if lane == 0 {
                    *st_fb.add(br as usize) = sb;
                }
            } else {
                if (lane & 1) == 0 {
                    *(st_b.add((br * 32 + bswiz * 16 + lo_byte) as usize) as *mut u16) = 0u16;
                }
                if lane == 0 {
                    *st_fb.add(br as usize) = 127u8;
                }
            }
            step += 1;
        }
        if tid < 16 {
            *st_fb.add((WIDE_BN as u32 + tid) as usize) = 127u8;
        }
    }
}

/// Module A — Unified Wide-`W` `QMMA.SF` MXFP8 Tensor Core GEMM tile (`BM=64, BN=128, BK=32, NS=3`).
/// Consumes `19,200 B` (`4,800` f32 words `<= 6,144` `ARENA_WIRED_MAX`), `2x4` warp grid (`32` acc
/// FP32 scalar GPRs, `~82` peak GPRs, `0` spills), `0`-conflict XOR-swizzled `ldmatrix.{x4,x2}`.
/// Computes `out[tok * ostride + row] = sum_k W[row, k] * X[tok, k]` for `row in m0..min(m0+64, m_lim)`
/// and `tok in n0..min(n0+128, n_lim)`. Shared by `fused_st_gdn_multi` (`qkv+z`) and `fused_st_out_proj`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn gemm_mxfp8_wide_tc_tile_inner<const OUT_RELOAD_MODE: u8>(
    sh0: *mut f32,
    w: *const u8,
    w_sc: *const u8,
    x_e4m3: *const u8,
    x_sc: *const u8,
    x_f32: *const f32,
    x_f32_stride: u32,
    out: *mut f32,
    ostride: u32,
    m0: u32,
    n0: u32,
    m_lim: u32,
    n_lim: u32,
    kk: u32,
    tid: u32,
    residual_pass: bool,
    add_out: bool,
    args_out: u64,
    g_out: u32,
    is_z_out: bool,
) {
    let mut sh_u = sh0 as u64;
    let mut w_u = w as u64;
    let mut ws_u = w_sc as u64;
    let mut xe_u = x_e4m3 as u64;
    let mut xs_u = x_sc as u64;
    let mut m0_u = m0;
    let mut n0_u = n0;
    let mut ml_u = m_lim;
    let mut nl_u = n_lim;
    let mut kk_u = kk;
    let mut tid_u = tid;
    ptx_asm!(
        "",
        inout("+l") sh_u,
        inout("+l") w_u,
        inout("+l") ws_u,
        inout("+l") xe_u,
        inout("+l") xs_u,
        inout("+r") m0_u,
        inout("+r") n0_u,
        inout("+r") ml_u,
        inout("+r") nl_u,
        inout("+r") kk_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // Only keep `x_f32` / `x_f32_stride` live when `residual_pass == true` (`-3` GPRs on fast path).
    let (xf_p, xfs_u): (*const f32, u32) = if residual_pass {
        let mut xf_u = x_f32 as u64;
        let mut xfs = x_f32_stride;
        ptx_asm!("", inout("+l") xf_u, inout("+r") xfs);
        (xf_u as *const f32, xfs)
    } else {
        (core::ptr::null(), 0u32)
    };

    let sm = sh_u as *mut u8;
    let w_p = w_u as *const u8;
    let ws_p = ws_u as *const u8;
    let xe_p = xe_u as *const u8;
    let xs_p = xs_u as *const u8;
    if xe_p.is_null() || xs_p.is_null() {
        super::refuse_trap();
    }
    if m0_u >= ml_u || n0_u >= nl_u {
        return;
    }
    let groups = kk_u / WIDE_BK as u32;
    let aligned16_w = ((w_u as usize) & 15) == 0 && (kk_u & 15) == 0;
    let aligned16_x = ((xe_u as usize) & 15) == 0 && (kk_u & 15) == 0;

    let wid = tid_u >> 5;
    let lane = tid_u & 31;
    let warp_m = wid >> 2; // 0..2 -> 32 weight rows
    let warp_n = wid & 3; // 0..4 -> 32 tokens
    let wm0 = warp_m * 32;
    let wn0 = warp_n * 32;

    // 2 M-tiles x 4 N-tiles x 4 FP32 accumulators = 32 scalar GPRs (zero local arrays).
    let mut c00_0 = 0.0f32;
    let mut c00_1 = 0.0f32;
    let mut c00_2 = 0.0f32;
    let mut c00_3 = 0.0f32;
    let mut c01_0 = 0.0f32;
    let mut c01_1 = 0.0f32;
    let mut c01_2 = 0.0f32;
    let mut c01_3 = 0.0f32;
    let mut c02_0 = 0.0f32;
    let mut c02_1 = 0.0f32;
    let mut c02_2 = 0.0f32;
    let mut c02_3 = 0.0f32;
    let mut c03_0 = 0.0f32;
    let mut c03_1 = 0.0f32;
    let mut c03_2 = 0.0f32;
    let mut c03_3 = 0.0f32;

    let mut c10_0 = 0.0f32;
    let mut c10_1 = 0.0f32;
    let mut c10_2 = 0.0f32;
    let mut c10_3 = 0.0f32;
    let mut c11_0 = 0.0f32;
    let mut c11_1 = 0.0f32;
    let mut c11_2 = 0.0f32;
    let mut c11_3 = 0.0f32;
    let mut c12_0 = 0.0f32;
    let mut c12_1 = 0.0f32;
    let mut c12_2 = 0.0f32;
    let mut c12_3 = 0.0f32;
    let mut c13_0 = 0.0f32;
    let mut c13_1 = 0.0f32;
    let mut c13_2 = 0.0f32;
    let mut c13_3 = 0.0f32;

    // Precomputed XOR-swizzled ldmatrix byte offsets as `u32` (5 GPRs vs 16 GPRs for `usize`).
    let a_mat = lane >> 3;
    let a_r = (lane & 7) + ((a_mat & 1) << 3);
    let a_h = (a_mat >> 1) ^ ((a_r >> 2) & 1);
    let a_off0 = (wm0 + a_r) * 32 + a_h * 16;

    let sfa_rr = ((lane & 1) << 3) | (lane >> 2);
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
    let sfa_lo0 = wm0 + sfa_lo;
    let sfa_hi0 = wm0 + sfa_hi;

    let b_mat = (lane >> 3) & 1;
    let b_r_loc = lane & 7;
    let b_h_loc = b_mat ^ ((b_r_loc >> 2) & 1);
    let b_off0 = (wn0 + b_r_loc) * 32 + b_h_loc * 16;
    let sfb_base = wn0 + (lane >> 2);

    // Prologue: prime NS - 1 = 2 stages.
    let mut pf = 0u32;
    while pf < (WIDE_NS - 1) as u32 {
        if pf < groups {
            wide_mxfp8_load_stage(
                sm.add((pf as usize) * WIDE_STAGE_BYTES),
                w_p,
                ws_p,
                xe_p,
                xs_p,
                xf_p,
                xfs_u,
                m0_u,
                n0_u,
                pf,
                ml_u,
                nl_u,
                kk_u,
                groups,
                tid_u,
                aligned16_w,
                aligned16_x,
                residual_pass,
            );
        }
        cp_commit();
        pf += 1;
    }

    let mut ld = 0u32;
    let mut ki = 0u32;
    while ki < groups {
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
            inout("+r") ki,
        );
        cp_wait((WIDE_NS - 2) as u32);
        ptx_asm!("bar.sync 0, 256;");

        let pf_ki = ki + (WIDE_NS - 1) as u32;
        if pf_ki < groups {
            let nxt = (ld as usize + WIDE_NS - 1) % WIDE_NS;
            wide_mxfp8_load_stage(
                sm.add(nxt * WIDE_STAGE_BYTES),
                w_p,
                ws_p,
                xe_p,
                xs_p,
                xf_p,
                xfs_u,
                m0_u,
                n0_u,
                pf_ki,
                ml_u,
                nl_u,
                kk_u,
                groups,
                tid_u,
                aligned16_w,
                aligned16_x,
                residual_pass,
            );
        }
        cp_commit();

        let cur = sm.add((ld as usize) * WIDE_STAGE_BYTES);
        let c_a = cur;
        let c_b = cur.add(WIDE_A_BYTES);
        let c_fa = cur.add(WIDE_SFA_OFF);
        let c_fb = cur.add(WIDE_SFB_OFF);

        let a0: u32;
        let a1: u32;
        let a2: u32;
        let a3: u32;
        let addr_a0 = shared::cvta_generic_to_shared_u32(c_a.add(a_off0 as usize) as *const u8);
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
            out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
            in("r") addr_a0,
        );
        let sfa0 =
            (*c_fa.add(sfa_lo0 as usize) as u32) | ((*c_fa.add(sfa_hi0 as usize) as u32) << 8);

        let a4: u32;
        let a5: u32;
        let a6: u32;
        let a7: u32;
        let addr_a1 =
            shared::cvta_generic_to_shared_u32(c_a.add((a_off0 + 512) as usize) as *const u8);
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
            out("=r") a4, out("=r") a5, out("=r") a6, out("=r") a7,
            in("r") addr_a1,
        );
        let sfa1 = (*c_fa.add((sfa_lo0 + 16) as usize) as u32)
            | ((*c_fa.add((sfa_hi0 + 16) as usize) as u32) << 8);

        macro_rules! mma_nt {
            ($nt:expr, $d00:ident, $d01:ident, $d02:ident, $d03:ident, $d10:ident, $d11:ident, $d12:ident, $d13:ident) => {{
                let b0: u32;
                let b1: u32;
                let addr_b = shared::cvta_generic_to_shared_u32(
                    c_b.add((b_off0 + ($nt) * 256) as usize) as *const u8,
                );
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                    out("=r") b0, out("=r") b1,
                    in("r") addr_b,
                );
                let sfb = *c_fb.add((sfb_base + ($nt) * 8) as usize) as u32;
                ptx_asm!(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                    inout("+f") $d00, inout("+f") $d01, inout("+f") $d02, inout("+f") $d03,
                    in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                    in("r") b0, in("r") b1,
                    in("r") sfa0, in("h") 0u16, in("h") 0u16,
                    in("r") sfb, in("h") 0u16, in("h") 0u16,
                );
                ptx_asm!(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                    inout("+f") $d10, inout("+f") $d11, inout("+f") $d12, inout("+f") $d13,
                    in("r") a4, in("r") a5, in("r") a6, in("r") a7,
                    in("r") b0, in("r") b1,
                    in("r") sfa1, in("h") 0u16, in("h") 0u16,
                    in("r") sfb, in("h") 0u16, in("h") 0u16,
                );
            }};
        }
        mma_nt!(0, c00_0, c00_1, c00_2, c00_3, c10_0, c10_1, c10_2, c10_3);
        mma_nt!(1, c01_0, c01_1, c01_2, c01_3, c11_0, c11_1, c11_2, c11_3);
        mma_nt!(2, c02_0, c02_1, c02_2, c02_3, c12_0, c12_1, c12_2, c12_3);
        mma_nt!(3, c03_0, c03_1, c03_2, c03_3, c13_0, c13_1, c13_2, c13_3);

        ld += 1;
        if ld == WIDE_NS as u32 {
            ld = 0;
        }
        ki += 1;
    }

    cp_wait(0);
    ptx_asm!("bar.sync 0, 256;");

    // Opaque lifetime fence separating the MMA K-loop from the 64x68 SMEM epilogue transpose.
    // `OUT_RELOAD_MODE`:
    //   0 = caller-passed `(out, ostride)` (`gemm_mxfp8_wide_tc_tile`)
    //   1 = `gdn_multi` reload (`PB_O0 + tp`, `VGDN_QKV_STRIDE`, `os = ml_u`) after this fence
    //   2 = `out_proj` reload (`P_OUT_PROJ` `P_O` / `P_OSTRIDE`) after this fence (`-3` GPRs in K-loop)
    let mut sm_ep_u = sh_u;
    let (o_ptr, os_u): (*mut f32, u32) = if OUT_RELOAD_MODE == 1 {
        let mut a_ep = args_out;
        let mut g_ep = g_out;
        ptx_asm!(
            "",
            inout("+l") a_ep,
            inout("+l") sm_ep_u,
            inout("+r") g_ep,
            inout("+r") m0_u,
            inout("+r") n0_u,
            inout("+r") ml_u,
            inout("+r") nl_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let tp_ep = if is_z_out { 1usize } else { 0usize };
        let raw_out = *((a_ep + ((PB_O0 + tp_ep) as u64) * 8) as *const u64) as *mut f32;
        let o = if !is_z_out {
            let qkv_stride =
                *((a_ep + (super::fused::VGDN_QKV_STRIDE as u64) * 8) as *const u64) as usize;
            raw_out.add((g_ep as usize) * qkv_stride)
        } else {
            raw_out
        };
        (o, ml_u)
    } else if OUT_RELOAD_MODE == 2 {
        const P_OUT_BASE: usize = super::fused::P_OUT_PROJ as usize * super::fused::ARG_STRIDE;
        const _: () = assert!(super::fused::P_OUT_PROJ == 53 && super::fused::ARG_STRIDE == 64);
        let mut a_ep = args_out;
        ptx_asm!(
            "",
            inout("+l") a_ep,
            inout("+l") sm_ep_u,
            inout("+r") m0_u,
            inout("+r") n0_u,
            inout("+r") ml_u,
            inout("+r") nl_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        let o = *((a_ep + ((P_OUT_BASE + 3) as u64) * 8) as *const u64) as *mut f32;
        let os_raw = *((a_ep + ((P_OUT_BASE + 8) as u64) * 8) as *const u64) as u32;
        let os_eff = if os_raw == 0 { ml_u } else { os_raw };
        (o, os_eff)
    } else {
        let mut out_u = out as u64;
        let mut os_ep = ostride;
        ptx_asm!(
            "",
            inout("+l") out_u,
            inout("+l") sm_ep_u,
            inout("+r") os_ep,
            inout("+r") m0_u,
            inout("+r") n0_u,
            inout("+r") ml_u,
            inout("+r") nl_u,
            inout("+r") tid_u,
            clobber("memory"),
        );
        (out_u as *mut f32, os_ep)
    };

    // Stage-6 #1525 P2 #7: 0-bank-conflict in-SMEM epilogue transpose reusing `19,200 B` SMEM
    // (`64 tokens x 68 padded f32 = 17,408 B <= 19,200 B`, 2 passes of 64 tokens across all 8
    // warps) for coalesced `st_v4_f32` (`STG.128`) along `row` (eliminates 32 uncoalesced scalar
    // `ST.E`/thread across `P_QKV` & `P_OUT_PROJ`).
    const EP_STRIDE_F32: u32 = 68; // 64 + 4 pad -> 16B-aligned LDS.128 & 0-way STS bank conflicts
    const _: () = assert!(
        (64 * EP_STRIDE_F32 as usize) * 4 <= WIDE_NS * WIDE_STAGE_BYTES,
        "gemm_mxfp8_wide_tc_tile epilogue transpose buffer must fit inside 19,200 B SMEM"
    );
    let sm_s = shared::cvta_generic_to_shared_u32(sm_ep_u as *const u8);

    macro_rules! sts_ep {
        ($t_sub:expr, $r_loc:expr, $val:expr) => {{
            let fv = if ($val).is_finite() { $val } else { 0.0f32 };
            let off_b = (($t_sub) * EP_STRIDE_F32 + ($r_loc)) << 2;
            ptx_asm!(
                "st.shared.f32 [%0], %1;",
                in("r") sm_s + off_b,
                in("f") fv,
                clobber("memory"),
            );
        }};
    }
    macro_rules! scatter_pass_smem {
        (
            $a00:ident, $a01:ident, $a02:ident, $a03:ident, $a10:ident, $a11:ident, $a12:ident, $a13:ident,
            $b00:ident, $b01:ident, $b02:ident, $b03:ident, $b10:ident, $b11:ident, $b12:ident, $b13:ident
        ) => {{
            // Recompute scatter coordinates locally per pass so `r00_l..r11_l`/`ep_wn_idx`/`cp`
            // are not held live across `flush_smem_pass!(0)` alongside the Pass-1 accumulators.
            let ep_wid = tid_u >> 5;
            let ep_lane = tid_u & 31;
            let ep_wm0 = (ep_wid >> 2) * 32;
            let ep_wn_idx = ep_wid & 3;
            let rr = ep_lane >> 2;
            let cp = (ep_lane & 3) * 2;
            let r00_l = ep_wm0 + rr;
            let r01_l = r00_l + 8;
            let r10_l = r00_l + 16;
            let r11_l = r00_l + 24;
            let t0_a = ep_wn_idx * 16 + cp;
            let t1_a = t0_a + 1;
            sts_ep!(t0_a, r00_l, $a00);
            sts_ep!(t1_a, r00_l, $a01);
            sts_ep!(t0_a, r01_l, $a02);
            sts_ep!(t1_a, r01_l, $a03);
            sts_ep!(t0_a, r10_l, $a10);
            sts_ep!(t1_a, r10_l, $a11);
            sts_ep!(t0_a, r11_l, $a12);
            sts_ep!(t1_a, r11_l, $a13);
            let t0_b = t0_a + 8;
            let t1_b = t0_b + 1;
            sts_ep!(t0_b, r00_l, $b00);
            sts_ep!(t1_b, r00_l, $b01);
            sts_ep!(t0_b, r01_l, $b02);
            sts_ep!(t1_b, r01_l, $b03);
            sts_ep!(t0_b, r10_l, $b10);
            sts_ep!(t1_b, r10_l, $b11);
            sts_ep!(t0_b, r11_l, $b12);
            sts_ep!(t1_b, r11_l, $b13);
        }};
    }
    macro_rules! flush_smem_pass {
        ($pass_tok_off:expr) => {{
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            let mut s = 0u32;
            while s < 4 {
                let vec_idx = (s << 8) + tid_u;
                let t_sub = vec_idx >> 4;
                let r_vec = vec_idx & 15;
                let tok = n0_u + ((t_sub >> 4) << 5) + ($pass_tok_off) + (t_sub & 15);
                if tok < nl_u {
                    let row = m0_u + (r_vec << 2);
                    let (v0, v1, v2, v3) =
                        super::lds_v4_f32_s(sm_s + ((t_sub * EP_STRIDE_F32 + (r_vec << 2)) << 2));
                    let dst = o_ptr.add((tok as usize) * (os_u as usize) + (row as usize));
                    if row + 4 <= ml_u && ((dst as usize) & 15) == 0 {
                        if add_out {
                            let (p0, p1, p2, p3) = super::ld_v4_f32(dst);
                            super::st_v4_f32(dst, p0 + v0, p1 + v1, p2 + v2, p3 + v3);
                        } else {
                            super::st_v4_f32(dst, v0, v1, v2, v3);
                        }
                    } else {
                        if row < ml_u {
                            if add_out { *dst += v0; } else { *dst = v0; }
                        }
                        if row + 1 < ml_u {
                            if add_out { *dst.add(1) += v1; } else { *dst.add(1) = v1; }
                        }
                        if row + 2 < ml_u {
                            if add_out { *dst.add(2) += v2; } else { *dst.add(2) = v2; }
                        }
                        if row + 3 < ml_u {
                            if add_out { *dst.add(3) += v3; } else { *dst.add(3) = v3; }
                        }
                    }
                }
                s += 1;
            }
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }};
    }

    // Pass 0: `nt = 0, 1` (`16` tokens/warp_n = `64` tokens total -> coalesced `st_v4_f32`).
    scatter_pass_smem!(
        c00_0, c00_1, c00_2, c00_3, c10_0, c10_1, c10_2, c10_3,
        c01_0, c01_1, c01_2, c01_3, c11_0, c11_1, c11_2, c11_3
    );
    flush_smem_pass!(0u32);

    // Pass 1: `nt = 2, 3` (`16` tokens/warp_n = `64` tokens total -> coalesced `st_v4_f32`).
    scatter_pass_smem!(
        c02_0, c02_1, c02_2, c02_3, c12_0, c12_1, c12_2, c12_3,
        c03_0, c03_1, c03_2, c03_3, c13_0, c13_1, c13_2, c13_3
    );
    flush_smem_pass!(16u32);
}


/// Zero-spill `P_OUT_PROJ` wrapper around `gemm_mxfp8_wide_tc_tile_inner::<2>`:
/// reloads `P_O` and `P_OSTRIDE` from `args_out` strictly AFTER the MMA->epilogue fence
/// and skips unused `x_f32`/`x_f32_stride` (`residual_pass = false`, `add_out = false`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn gemm_mxfp8_wide_tc_tile_out_proj(
    sh0: *mut f32,
    w: *const u8,
    w_sc: *const u8,
    x_e4m3: *const u8,
    x_sc: *const u8,
    m0: u32,
    n0: u32,
    m_lim: u32,
    n_lim: u32,
    kk: u32,
    tid: u32,
    args_out: u64,
) {
    gemm_mxfp8_wide_tc_tile_inner::<2>(
        sh0,
        w,
        w_sc,
        x_e4m3,
        x_sc,
        core::ptr::null(),
        0,
        core::ptr::null_mut(),
        0,
        m0,
        n0,
        m_lim,
        n_lim,
        kk,
        tid,
        false,
        false,
        args_out,
        0,
        false,
    );
}

/// Exact FP32-`x` SIMT isolation tile for `gdn_multi`'s `96` `alpha`/`beta` rows
/// (`8` rows per CTA x `32` tokens per CTA -> `384` tiles @ `W=1024`, `0 B` SMEM, `0` barriers).
/// Writes raw log-decay `gamma_t = sp * a <= 0` when `emit_log_decay == true` (`PB_FLAGS` bit 2),
/// else `exp(gamma_t)` (`WIDE_W_ABI_CONTRACT.md` §6 Q2).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn gdn_pre_wide_alpha_beta_tile(
    mut args_u: u64,
    tbl: *const u32,
    g: usize,
    m2: u32,
    m3: u32,
    kk: u32,
    n_row: u32,
    rb: u32,
    tn: u32,
    tid: u32,
    emit_log_decay: bool,
) {
    let wid = tid >> 5;
    let lane = tid & 31;
    let g_ab = rb * 8 + wid;
    if g_ab >= m2 + m3 {
        return;
    }
    let is_beta = g_ab >= m2;
    let tp = if is_beta { 3usize } else { 2usize };
    let r_idx = if is_beta { g_ab - m2 } else { g_ab };
    let w = tbl_get(tbl, tp * 2) as *const u8;
    let sc = tbl_get(tbl, tp * 2 + 1) as *const u8;
    let x_f32 = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;
    let groups = kk / 32;
    let wrow = w.add((r_idx * kk) as usize);
    let srow = sc.add((r_idx * groups) as usize);
    let xwide = ((x_f32 as usize) & 15) == 0 && (kk & 3) == 0;

    let mut sb = 0u32;
    while sb < 4 {
        let t0 = tn * 32 + sb * 8;
        if t0 >= n_row {
            break;
        }
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;

        let mut base = lane * 4;
        while base < kk {
            let four = ld_nc_u32(wrow.add(base as usize) as *const u32);
            let scl = ue8m0_to_f32(*srow.add((base / 32) as usize));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(four);
            let w0 = f0 * scl;
            let w1 = f1 * scl;
            let w2 = f2 * scl;
            let w3 = f3 * scl;
            macro_rules! dot_ab {
                ($off:expr, $acc:ident) => {{
                    let tk = t0 + ($off);
                    if tk < n_row {
                        let xp = x_f32.add((tk * kk + base) as usize);
                        let (q0, q1, q2, q3) = if xwide {
                            let (u0, u1, u2, u3) = ld_v4_u32(xp as *const u32);
                            (
                                f32::from_bits(u0),
                                f32::from_bits(u1),
                                f32::from_bits(u2),
                                f32::from_bits(u3),
                            )
                        } else {
                            (*xp, *xp.add(1), *xp.add(2), *xp.add(3))
                        };
                        $acc += w0 * q0 + w1 * q1 + w2 * q2 + w3 * q3;
                    }
                }};
            }
            dot_ab!(0, a0);
            dot_ab!(1, a1);
            dot_ab!(2, a2);
            dot_ab!(3, a3);
            dot_ab!(4, a4);
            dot_ab!(5, a5);
            dot_ab!(6, a6);
            dot_ab!(7, a7);
            base += 128;
        }

        // Reload epilogue pointers behind an in-place fence so they don't span the K-loop.
        ptx_asm!("", inout("+l") args_u, clobber("memory"));
        let out = *((args_u + ((PB_O0 + tp) as u64) * 8) as *const u64) as *mut f32;
        let nheads = *((args_u + (PB_NHEAD as u64) * 8) as *const u64) as u32;
        let a_log = (*((args_u + (PB_ALOG as u64) * 8) as *const u64) as *const f32).add(g * 48);
        let dt_bias = (*((args_u + (PB_DTB as u64) * 8) as *const u64) as *const f32).add(g * 48);
        let decay = *((args_u + (PB_DECAY as u64) * 8) as *const u64) as *mut f32;
        let beta_s = *((args_u + (PB_BS as u64) * 8) as *const u64) as *mut f32;
        let ostride = if is_beta { m3 } else { m2 };

        macro_rules! store_ab {
            ($off:expr, $acc:ident) => {{
                let tk = t0 + ($off);
                if tk < n_row {
                    let v = warp::reduce_sum_f32($acc);
                    if lane == 0 {
                        *out.add((tk * ostride + r_idx) as usize) = v;
                        if !is_beta {
                            let a = -(*a_log.add(r_idx as usize)).exp();
                            let xx = v + *dt_bias.add(r_idx as usize);
                            let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
                            let gamma = sp * a;
                            *decay.add((tk * nheads + r_idx) as usize) =
                                if emit_log_decay { gamma } else { gamma.exp() };
                        } else {
                            *beta_s.add((tk * nheads + r_idx) as usize) = sigmoid(v);
                        }
                    }
                }
            }};
        }
        store_ab!(0, a0);
        store_ab!(1, a1);
        store_ab!(2, a2);
        store_ab!(3, a3);
        store_ab!(4, a4);
        store_ab!(5, a5);
        store_ab!(6, a6);
        store_ab!(7, a7);
        sb += 1;
    }
}

/// Wide-`W` (`17..=1024`, or `PB_FLAGS` bit 0) `gdn_multi` MXFP8 TC driver:
/// - `qkv` (`10,240`) + `z` (`6,144`) via Module A `QMMA.SF` (`64x128x32, NS=3`, `19,200 B` SMEM,
///   `swizzle_tile_along_m<3>`, `split_k=1`, reading `b.cur_e4m3`/`b.cur_sc` with FP32 fallback
///   and optional Dual-E4M3 residual when `PB_FLAGS` bit 1 is set).
/// - `alpha` (`48`) + `beta` (`48`) isolated in exact FP32-`x` SIMT on `b.cur`, emitting raw
///   log-decay `gamma_t <= 0` when `PB_FLAGS` bit 2 is set.
#[inline(always)]
unsafe fn gdn_pre_wide_mxfp8_tc(args: u64, bx: u32, tid: u32, l: u32, sh0: *mut f32) {
    let mut args_u = args;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    let mut sh_u = sh0 as u64;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+l") sh_u,
        clobber("memory"),
    );
    let mut g_u = l_u - if l_u >= 3 { (l_u + 1) / 4 } else { 0 };
    let mut n_tc_tiles = {
        let m0_0 = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
        let m1_0 = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
        let n_row_0 = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
        (m0_0.div_ceil(WIDE_BM as u32) + m1_0.div_ceil(WIDE_BM as u32))
            * n_row_0.div_ceil(WIDE_BN as u32)
    };

    // Keep ONLY 8 outer GPRs (`args_u`, `sh_u`, `g_u`, `tid_u`, `vb`, `n_tc_tiles`) live
    // across `gemm_mxfp8_wide_tc_tile`; cold pointers (`x_e4m3`, `x_sc`, `x_f32`, `m0..m3`,
    // `flags`, `w`, `w_sc`, `out`) are reloaded from L1-cached `args_u` per tile/pass.
    let mut vb = bx_u;
    while vb < n_tc_tiles {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") sh_u,
            inout("+r") g_u,
            inout("+r") tid_u,
            inout("+r") vb,
            inout("+r") n_tc_tiles,
            clobber("memory"),
        );
        {
            let g = g_u as usize;
            let m0 = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
            let m1 = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
            let kk = *((args_u + (PB_K as u64) * 8) as *const u64) as u32;
            let n_row = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
            let tm_qkv = m0.div_ceil(WIDE_BM as u32);
            let tm_tot = tm_qkv + m1.div_ceil(WIDE_BM as u32);
            let tn_tot = n_row.div_ceil(WIDE_BN as u32);
            let (tm, tn) = swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
            let is_z = tm >= tm_qkv;
            let row0 = if is_z {
                (tm - tm_qkv) * WIDE_BM as u32
            } else {
                tm * WIDE_BM as u32
            };
            let m_lim = if is_z { m1 } else { m0 };
            let n0 = tn * WIDE_BN as u32;
            if row0 < m_lim && n0 < n_row {
                let tp = if is_z { 1usize } else { 0usize };
                let wp_tbl = *((args_u + ((PB_W0 + tp * 2) as u64) * 8) as *const u64) as *const u64;
                let sp_tbl =
                    *((args_u + ((PB_W0 + tp * 2 + 1) as u64) * 8) as *const u64) as *const u64;
                let w = *wp_tbl.add(g) as *const u8;
                let w_sc = *sp_tbl.add(g) as *const u8;
                let x_e4m3 = *((args_u + (PB_CUR_E4M3 as u64) * 8) as *const u64) as *const u8;
                let x_sc = *((args_u + (PB_CUR_SC as u64) * 8) as *const u64) as *const u8;

                gemm_mxfp8_wide_tc_tile_inner::<1>(
                    sh_u as *mut f32,
                    w,
                    w_sc,
                    x_e4m3,
                    x_sc,
                    core::ptr::null(),
                    0,
                    core::ptr::null_mut(),
                    m_lim,
                    row0,
                    n0,
                    m_lim,
                    n_row,
                    kk,
                    tid_u,
                    false,
                    false,
                    args_u,
                    g_u,
                    is_z,
                );
            }
        }
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") sh_u,
            inout("+r") g_u,
            inout("+r") tid_u,
            inout("+r") vb,
            inout("+r") n_tc_tiles,
            clobber("memory"),
        );
        if ((*((args_u + (PB_FLAGS as u64) * 8) as *const u64)) & 2) != 0 {
            let g = g_u as usize;
            let m0 = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
            let m1 = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
            let kk = *((args_u + (PB_K as u64) * 8) as *const u64) as u32;
            let n_row = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
            let tm_qkv = m0.div_ceil(WIDE_BM as u32);
            let tm_tot = tm_qkv + m1.div_ceil(WIDE_BM as u32);
            let tn_tot = n_row.div_ceil(WIDE_BN as u32);
            let (tm, tn) = swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
            let is_z = tm >= tm_qkv;
            let row0 = if is_z {
                (tm - tm_qkv) * WIDE_BM as u32
            } else {
                tm * WIDE_BM as u32
            };
            let m_lim = if is_z { m1 } else { m0 };
            let n0 = tn * WIDE_BN as u32;
            if row0 < m_lim && n0 < n_row {
                let tp = if is_z { 1usize } else { 0usize };
                let wp_tbl = *((args_u + ((PB_W0 + tp * 2) as u64) * 8) as *const u64) as *const u64;
                let sp_tbl =
                    *((args_u + ((PB_W0 + tp * 2 + 1) as u64) * 8) as *const u64) as *const u64;
                let w = *wp_tbl.add(g) as *const u8;
                let w_sc = *sp_tbl.add(g) as *const u8;
                let x_e4m3 = *((args_u + (PB_CUR_E4M3 as u64) * 8) as *const u64) as *const u8;
                let x_sc = *((args_u + (PB_CUR_SC as u64) * 8) as *const u64) as *const u8;
                let x_f32 = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;

                gemm_mxfp8_wide_tc_tile_inner::<1>(
                    sh_u as *mut f32,
                    w,
                    w_sc,
                    x_e4m3,
                    x_sc,
                    x_f32,
                    kk,
                    core::ptr::null_mut(),
                    m_lim,
                    row0,
                    n0,
                    m_lim,
                    n_row,
                    kk,
                    tid_u,
                    true,
                    true,
                    args_u,
                    g_u,
                    is_z,
                );
            }
        }
        vb += FUSED_CTAS as u32;
    }

    // Co-scheduled FP32-x isolation for `alpha` (48) + `beta` (48) rows.
    // Reuse `sh_ptr[TBL..TBL+16)` safely after TC tiles drained SMEM via `bar.sync 0, 256`.
    // Fence so zero TC loop registers span into the alpha/beta epilogue.
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") g_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let g = g_u as usize;
    let sh_ptr = sh_u as *mut f32;
    let tbl = sh_ptr.add(TBL) as *mut u32;
    if tid_u == 0 {
        let mut p = 2usize;
        while p < 4 {
            let wp_tbl = *((args_u + ((PB_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
            let sp_tbl = *((args_u + ((PB_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
            tbl_put(tbl, p * 2, *wp_tbl.add(g));
            tbl_put(tbl, p * 2 + 1, *sp_tbl.add(g));
            p += 1;
        }
    }
    ptx_asm!("bar.sync 0, 256;");

    let m2 = *((args_u + (PB_M2 as u64) * 8) as *const u64) as u32;
    let m3 = *((args_u + (PB_M3 as u64) * 8) as *const u64) as u32;
    let kk = *((args_u + (PB_K as u64) * 8) as *const u64) as u32;
    let n_row = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
    let emit_log_decay = ((*((args_u + (PB_FLAGS as u64) * 8) as *const u64)) & 4) != 0;
    let rb_tot = (m2 + m3).div_ceil(8);
    let tn_ab = n_row.div_ceil(32);
    let n_ab_tiles = rb_tot * tn_ab;
    let mut ab: u32;
    ptx_asm!("mov.u32 %0, %%ctaid.x;", out("=r") ab);
    while ab < n_ab_tiles {
        let mut tn = 0u32;
        let mut rb = ab;
        if rb_tot > 0 {
            while rb >= rb_tot {
                rb -= rb_tot;
                tn += 1;
            }
        }
        if tn * 32 >= n_row {
            ab += FUSED_CTAS as u32;
            continue;
        }
        gdn_pre_wide_alpha_beta_tile(
            args_u,
            tbl as *const u32,
            g,
            m2,
            m3,
            kk,
            n_row,
            rb,
            tn,
            tid_u,
            emit_log_decay,
        );
        ab += FUSED_CTAS as u32;
    }
}

/// Resolves `(ostride, out_ptr)` for projection leg `tp in 0..4` in prefill/verify,
/// preserving `#581` Window `92` `VGDN_QKV_STRIDE` layer offset on leg 0 (`qkv`).
#[inline(always)]
unsafe fn resolve_pre_out_ptr(
    cx: &Ctx,
    li: usize,
    tp: u32,
    m0: u32,
    m1: u32,
    m2: u32,
    m3: u32,
) -> (usize, *mut f32) {
    let ostride = match tp {
        0 => m0 as usize,
        1 => m1 as usize,
        2 => m2 as usize,
        _ => m3 as usize,
    };
    let raw_out = *((cx.args + ((PB_O0 + tp as usize) as u64) * 8) as *const u64) as *mut f32;
    let to = if tp == 0 {
        let g = li - (li >> 2);
        let qkv_stride = cx.a64(super::fused::VGDN_QKV_STRIDE) as usize;
        raw_out.add(g * qkv_stride)
    } else {
        raw_out
    };
    (ostride, to)
}

/// Shared-memory byte-addressed helpers (`1` 32-bit GPR instead of `64`-bit generic ptrs)
/// used by `gdn_pre_ver_mxfp8_2560_core` to hold CTA-uniform metadata (`sh[0..32)`) and row-`c`
/// odd accumulators (`oc_sh[4160..5952)`, `0`-way bank conflict) with `0/0/0 B` local spill.
#[inline(always)]
unsafe fn gdn_sh_st_u32(saddr: u32, v: u32) {
    ptx_asm!("st.shared.u32 [%0], %1;", in("r") saddr, in("r") v, clobber("memory"));
}

#[inline(always)]
unsafe fn gdn_sh_ld_u32(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr, clobber("memory"));
    v
}

/// Non-CSE / non-hoistable shared-memory u32 load (prevents `ptxas` from hoisting SMEM header
/// values like `nr_init`/`aux`/`dt`/`wt` into registers across DEPTH=2 TC loops).
#[inline(always)]
unsafe fn gdn_sh_ld_vol_u32(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.volatile.shared.u32 %0, [%1];",
        out("=r") v,
        in("r") saddr,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn gdn_sh_st_f32(saddr: u32, v: f32) {
    ptx_asm!("st.shared.f32 [%0], %1;", in("r") saddr, in("f") v, clobber("memory"));
}

#[inline(always)]
unsafe fn gdn_sh_ld_f32(saddr: u32) -> f32 {
    let v: f32;
    ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn gdn_sh_st_v2_u64(saddr: u32, v0: u64, v1: u64) {
    ptx_asm!(
        "st.shared.v2.u64 [%0], {%1, %2};",
        in("r") saddr,
        in("l") v0,
        in("l") v1,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn gdn_sh_ld_v2_u64(saddr: u32) -> (u64, u64) {
    let v0: u64;
    let v1: u64;
    ptx_asm!(
        "ld.shared.v2.u64 {%0, %1}, [%2];",
        out("=l") v0,
        out("=l") v1,
        in("r") saddr,
        clobber("memory"),
    );
    (v0, v1)
}

#[inline(always)]
unsafe fn gdn_sh_ld_u64(saddr: u32) -> u64 {
    let v: u64;
    ptx_asm!("ld.shared.u64 %0, [%1];", out("=l") v, in("r") saddr, clobber("memory"));
    v
}

#[inline(always)]
unsafe fn gdn_ld_v8_u32(p: *const u32) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    ptx_asm!(
        "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];",
        out("=r") a, out("=r") b, out("=r") c, out("=r") d,
        out("=r") e, out("=r") f, out("=r") g, out("=r") h,
        in("l") p,
    );
    (a, b, c, d, e, f, g, h)
}

#[inline(always)]
unsafe fn gdn_tbl_get_s(tbl_s: u32, idx: u32) -> u64 {
    let off = tbl_s + (idx << 3);
    let lo = gdn_sh_ld_u32(off) as u64;
    let hi = gdn_sh_ld_u32(off + 4) as u64;
    lo | (hi << 32)
}

/// Stage-7C/7D `0`-ULP, `0`-spill Verify (`M <= 8`, `K = 2560`, 32-B aligned) core shared by
/// standalone `run_verify` (`S7C_F3 = false`, `43..=44` rows/CTA) and fused `run_s7c_f3_gdn_verify`
/// (`S7C_F3 = true`, `1,030` rows/`h_qk` -> `42..=45` rows/CTA across `23..=24` CTAs):
/// - Flips **`kc` OUTER** (`0..5`, `1x` `x_sh` staging) with **`3` rows per 16-lane half-warp**
///   (`<= 46` rows/batch -> **1 single pass** on all `376` CTAs for both `S7C_F3` and `run_verify`).
/// - **Stage-7D `HC_ATTN -> GDN` Wave-0 Preload (`S7C_F3 = true`)**: peels `kc = 0` so `tbl` +
///   metadata + `kc = 0` `x_sh` staging share **1 `bar.sync 0, 256`** while `preload.w0a/w0b/sc0/sc1`
///   (`32 KB/SM`) are in flight; consumes `preload` directly (`0` PHI `MOV`s) and releases all `19`
///   preload GPRs BEFORE `oa/ob` are born and BEFORE `kc = 1..5`.
/// - **Zero-Spill GPR Surgery (`~82–96` GPRs, `0/0/0 B` spill)**:
///   1. Row-`c` odd accumulators `oc[0..8]` live in bank-conflict-free SMEM `[4160..5952)` (`14 * 8 * 16`
///      = `1,792` words, total `23,808 B <= 24,576 B`) -> `40` acc GPRs instead of `48` (`-8` GPRs).
///   2. Row-`c` `(wc, sc_c)` is loaded AFTER `(wa, wb)` finish and die -> `16` peak weight GPRs
///      instead of `24` (`-8` GPRs).
///   3. CTA-uniform scalars (`grp_ctr`, `h_qk`, `lr_s`, `rows_total`, `s7_ver_branch_base`,
///      `s7_ver_gen` / `cta_row0`, `my_rows`) live in `sh[0..32)` (`0` live across `kc`, `0` hoisted
///      `s7c_f3_resolve_row` constants, single `sh_s: u32` base) -> `-18` GPRs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_pre_ver_mxfp8_2560_core<const S7C_F3: bool>(
    args: u64,
    sh0: *mut f32,
    bx: u32,
    tid: u32,
    l: u32,
    cta_row0: u32,
    my_rows: u32,
    s7_ver_branch_base: u64,
    s7_ver_gen: u32,
    preload: GdnWave1Preload,
) {
    const VER_OC_SH_BASE: usize = MX_SH_BASE + 8 * 512; // 4,160 words = 16,640 B (S7C_F3 == false/true)
    const VER_ROW_PTR_SH_BASE: usize = VER_OC_SH_BASE + 14 * 8 * 16; // 5,952 words = 23,808 B (16 B-aligned)
    const VER_MAX_BATCH_ROWS: u32 = 46; // 16 + 16 + 14; covers S7C_F3 (<=45) & run_verify (<=44) in 1 pass
    const _: () = assert!(
        TBL >= 14
            && MX_SH_BASE == 64
            && VER_OC_SH_BASE == 4160
            && VER_ROW_PTR_SH_BASE == 5952
            && (VER_ROW_PTR_SH_BASE * 4) % 16 == 0
            && VER_ROW_PTR_SH_BASE + 16 * 3 * 4 == 6144
            && VER_ROW_PTR_SH_BASE + 16 * 3 * 4 <= super::fused::ARENA_W_GDN_MULTI.1
            && VER_ROW_PTR_SH_BASE + 16 * 3 * 4 <= super::fused::SH_F32
            && 1030u32.div_ceil(23) == 45
            && 45 <= VER_MAX_BATCH_ROWS
            && 16480u32.div_ceil(FUSED_CTAS as u32) == 44
            && 44 <= VER_MAX_BATCH_ROWS
            && (10240 + 6144 + 48 + 48) == 16 * 1030
    );

    let mut args_u = args;
    let mut sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    let mut cta_row0_u = cta_row0;
    let mut my_rows_u = my_rows;
    let mut branch_base_u = s7_ver_branch_base;
    let mut ver_gen_u = s7_ver_gen;
    if S7C_F3 {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") sh_s,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+l") branch_base_u,
            inout("+r") ver_gen_u,
            clobber("memory"),
        );
    } else {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") sh_s,
            inout("+r") tid_u,
            inout("+r") l_u,
            inout("+r") cta_row0_u,
            inout("+r") my_rows_u,
            clobber("memory"),
        );
    }

    if S7C_F3 {
        // ---- Stage-7F `S7C-F3` Roofline Zero-Spill Single-Pass Path (42..=45 rows/CTA) ----
        // 1. Stash ALL CTA-uniform descriptors in `sh[0..56)` (`14` words << `TBL = 40`):
        //      +0 lr_s, +4 h_qk, +8 my_rows, +12 n_row, +16 l_u, +20 ver_gen_u,
        //      +24..32 grp_ctr, +32..40 args_u, +40..48 branch_base_u, +48..56 x_base_ptr.
        //    (Offsets `+20` and `+40..48` are read by `run_s7c_f3_gdn_verify` after Phase 1!)
        // 2. Pre-resolve all `16` half-warps x `3` rows `(w_row_base, sc_row_base)` ONCE before
        //    the initial `bar.sync 0, 256` into `row_ptr_sh[5952..6144)` (`768 B`, `16 B`-aligned,
        //    total `24,576 B <= 24,576 B` -> `+0 B` static SMEM, `0` extra barriers), eliminating
        //    all `20` `s7c_f3_resolve_row` branch trees/layer inside `kc = 1..5`.
        // 3. Full `w_ldg_v4_u64` overlap + lookahead `prefetch.global.L2` at `<= 112r, 0/0/0 B` spill:
        //    - Before `stage_ver_x_512_s7c!` (2-trip straight-line `LDG.256`): prefetch BOTH `wb(kc)`
        //      and `wc(kc)` to L2 and issue ONLY `wa(kc)` (`9` GPRs vs `18` across `stage_x` + `bar`).
        //    - Immediately AFTER `bar.sync 0, 256` (before `wa(kc)` compute): issue L2-hot `wb(kc)`
        //      (`wb` hides 100% behind all 8 tokens of `wa(kc)`!).
        //    - After `wa(kc)` dies, issue L2-hot `wc(kc)` BEFORE `wb(kc)` compute (`wc` hides 100%
        //      behind all 8 tokens of `wb`!). After `wb` dies, prefetch `wa(kc+1)`/`wb(kc+1)`.
        // 4. `dot16_e4m3_single_tok4_u64` (`4x` fewer `F2FP`/`HADD2` unpacks: `4` f32s at a time
        //    reused across `4` tokens, `lo`/`hi` separated by uniform SMEM `n_row != 0` branch) +
        //    `tid_pre`/`tid_k`/`tid_c` LICM fences (keeping `sh_s` in uniform `UR`) -> `<= 112` peak
        //    GPRs (`0/0/0 B` spill in both `fused_verify` & `fused_spec_round`, `0`-ULP exact).
        let x_base_init = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;
        let n_row_init = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
        let mut tid_init = tid_u;
        ptx_asm!("", inout("+r") tid_init);
        if (tid_init & 15) == 0 {
            let (_, _, h_qk, lcta, grp_ctas) = s7_f3_map_cta(bx_u);
            let lr_s = (lcta * 1030) / grp_ctas;
            let lr_e = ((lcta + 1) * 1030) / grp_ctas;
            let my_rows_i = lr_e - lr_s;
            if tid_init == 0 {
                let grp_ctr = branch_base_u + 1024 + (h_qk as u64) * 128;
                let xb_u64 = x_base_init as u64;
                gdn_sh_st_u32(sh_s, lr_s);
                gdn_sh_st_u32(sh_s + 4, h_qk);
                gdn_sh_st_u32(sh_s + 8, my_rows_i);
                gdn_sh_st_u32(sh_s + 12, n_row_init);
                gdn_sh_st_u32(sh_s + 16, l_u);
                gdn_sh_st_u32(sh_s + 20, ver_gen_u);
                gdn_sh_st_u32(sh_s + 24, grp_ctr as u32);
                gdn_sh_st_u32(sh_s + 28, (grp_ctr >> 32) as u32);
                gdn_sh_st_u32(sh_s + 32, args_u as u32);
                gdn_sh_st_u32(sh_s + 36, (args_u >> 32) as u32);
                gdn_sh_st_u32(sh_s + 40, branch_base_u as u32);
                gdn_sh_st_u32(sh_s + 44, (branch_base_u >> 32) as u32);
                gdn_sh_st_u32(sh_s + 48, xb_u64 as u32);
                gdn_sh_st_u32(sh_s + 52, (xb_u64 >> 32) as u32);
            }
            let hw_i = tid_init >> 4;
            let g_layer = (l_u - (l_u >> 2)) as usize;
            let rptr_s = sh_s + (VER_ROW_PTR_SH_BASE as u32) * 4 + hw_i * 48;
            macro_rules! cache_row_ptr {
                ($slot:expr, $lr_v:expr) => {{
                    let (tp_r, r_r) = s7c_f3_resolve_row(h_qk, $lr_v);
                    let wp_tbl = *((args_u + ((PB_W0 + (tp_r as usize) * 2) as u64) * 8)
                        as *const u64) as *const u64;
                    let sp_tbl = *((args_u + ((PB_W0 + (tp_r as usize) * 2 + 1) as u64) * 8)
                        as *const u64) as *const u64;
                    let w_row = (*wp_tbl.add(g_layer)).wrapping_add((r_r * 2560) as u64);
                    let sc_row = (*sp_tbl.add(g_layer)).wrapping_add((r_r * 80) as u64);
                    gdn_sh_st_v2_u64(rptr_s + (($slot as u32) << 4), w_row, sc_row);
                }};
            }
            cache_row_ptr!(0, lr_s + hw_i);
            cache_row_ptr!(1, lr_s + hw_i + 16);
            if hw_i + 32 < my_rows_i {
                cache_row_ptr!(2, lr_s + hw_i + 32);
            } else {
                gdn_sh_st_v2_u64(rptr_s + 32, 0u64, 0u64);
            }
        }

        macro_rules! stage_ver_x_512_s7c {
            ($x_base:expr, $nr:expr, $k0:expr, $tid_v:expr) => {{
                let xb_p: *const f32 = $x_base;
                let nr_s: u32 = $nr;
                let k0_s: u32 = $k0;
                let tid_s: u32 = $tid_v;
                let x_sh_s_loc = sh_s + (MX_SH_BASE as u32) * 4;
                if ((xb_p as usize) & 31) == 0 {
                    // `nr_s <= 8` -> `total_v8 = nr_s * 64 <= 512` -> exact 2-trip `LDG.256`
                    // (zero loop branches, zero dead 4x-unroll I-cache bloat).
                    let total_v8 = nr_s << 6;
                    let tok0 = tid_s >> 6;
                    let k8 = tid_s & 63;
                    let sl_st = k8 >> 2;
                    let q_st0 = (k8 & 3) << 1;
                    let dst0 = ((tok0 << 9) | (q_st0 << 6) | (sl_st << 2)) << 2;
                    let k_off = k0_s + (k8 << 3);
                    if tid_s < total_v8 {
                        let (a0, a1, a2, a3, a4, a5, a6, a7) = gdn_ld_v8_u32(
                            xb_p.add((tok0 as usize) * 2560 + k_off as usize) as *const u32,
                        );
                        super::sts_v4_u32_s(x_sh_s_loc + dst0, a0, a1, a2, a3);
                        super::sts_v4_u32_s(x_sh_s_loc + dst0 + 256, a4, a5, a6, a7);
                    }
                    if tid_s + 256 < total_v8 {
                        let (b0, b1, b2, b3, b4, b5, b6, b7) = gdn_ld_v8_u32(
                            xb_p.add(((tok0 + 4) as usize) * 2560 + k_off as usize) as *const u32,
                        );
                        super::sts_v4_u32_s(x_sh_s_loc + dst0 + 8192, b0, b1, b2, b3);
                        super::sts_v4_u32_s(x_sh_s_loc + dst0 + 8448, b4, b5, b6, b7);
                    }
                } else if ((xb_p as usize) & 15) == 0 {
                    let total_v4 = nr_s << 7; // nr * 128
                    let mut i4 = tid_s;
                    while i4 < total_v4 {
                        let tok = i4 >> 7;
                        let kv4 = i4 & 127;
                        let (a0, a1, a2, a3) = ld_v4_u32(
                            xb_p.add((tok as usize) * 2560 + (k0_s + (kv4 << 2)) as usize)
                                as *const u32,
                        );
                        let sl_st = kv4 >> 3;
                        let q_st = kv4 & 7;
                        let dst_off = ((tok << 9) | (q_st << 6) | (sl_st << 2)) << 2;
                        super::sts_v4_u32_s(x_sh_s_loc + dst_off, a0, a1, a2, a3);
                        i4 += super::fused::FUSED_THREADS as u32;
                        ptx_asm!("", inout("+r") i4);
                    }
                } else {
                    let total_elts = nr_s << 9; // nr * 512
                    let mut i = tid_s;
                    while i < total_elts {
                        let tok = i >> 9;
                        let off = i & 511;
                        let sl_st = off >> 5;
                        let q_st = (off >> 2) & 7;
                        let j_st = off & 3;
                        let dst_off = ((tok << 9) | (q_st << 6) | (sl_st << 2) | j_st) << 2;
                        gdn_sh_st_f32(
                            x_sh_s_loc + dst_off,
                            *xb_p.add((tok as usize) * 2560 + (k0_s + off) as usize),
                        );
                        i += super::fused::FUSED_THREADS as u32;
                        ptx_asm!("", inout("+r") i);
                    }
                }
            }};
        }

        let mut tid_st0 = tid_u;
        ptx_asm!("", inout("+r") tid_st0);
        stage_ver_x_512_s7c!(x_base_init, n_row_init, 0u32, tid_st0);
        ptx_asm!(
            "bar.sync 0, %0;",
            in("r") super::fused::FUSED_THREADS as u32,
            clobber("memory"),
        );

        macro_rules! load_s7c_row_wsc {
            ($hw_v:expr, $slot:expr, $kc:expr, $sl_v:expr) => {{
                let rptr_off =
                    sh_s + (VER_ROW_PTR_SH_BASE as u32) * 4 + ($hw_v) * 48 + (($slot as u32) << 4);
                let (w_row, sc_row) = gdn_sh_ld_v2_u64(rptr_off);
                let w = super::w_ldg_v4_u64(
                    (w_row as *const u8).add(((($kc) << 9) + (($sl_v) << 5)) as usize) as *const u32,
                );
                let sc = if ($sl_v) < 4 {
                    ld_nc_u32(
                        (sc_row as *const u8).add(((($kc) << 4) + (($sl_v) << 2)) as usize)
                            as *const u32,
                    )
                } else {
                    0u32
                };
                (w, sc)
            }};
        }

        macro_rules! prefetch_s7c_row_l2 {
            ($hw_v:expr, $slot:expr, $kc:expr, $sl_v:expr) => {{
                let rptr_off =
                    sh_s + (VER_ROW_PTR_SH_BASE as u32) * 4 + ($hw_v) * 48 + (($slot as u32) << 4);
                let w_row = gdn_sh_ld_u64(rptr_off);
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") (w_row as *const u8).add(((($kc) << 9) + (($sl_v) << 5)) as usize),
                );
            }};
        }

        macro_rules! init_row_tok4_s7c {
            ($w_val:expr, $sc_u32:expr, $act:expr, $sl_off:expr, $sc_src_v:expr, $sc_sh_v:expr, $nr_v:expr) => {{
                let scl = ue8m0_to_f32(((warp::shuffle($sc_u32, $sc_src_v) >> $sc_sh_v) & 0xFF) as u8);
                let mut r0 = 0.0f32;
                let mut r1 = 0.0f32;
                let mut r2 = 0.0f32;
                let mut r3 = 0.0f32;
                let mut r4 = 0.0f32;
                let mut r5 = 0.0f32;
                let mut r6 = 0.0f32;
                let mut r7 = 0.0f32;
                if $act {
                    let nr = $nr_v;
                    let mut sl_row: u32 = $sl_off;
                    ptx_asm!("", inout("+r") sl_row);
                    let wv = $w_val;
                    if 0u32 < nr {
                        let (d0, d1, d2, d3) = dot16_e4m3_single_tok4_u64(wv, sl_row, nr, sh_s + 12);
                        r0 = scl.mul_add(d0, 0.0f32);
                        if nr > 1 {
                            r1 = scl.mul_add(d1, 0.0f32);
                        }
                        if nr > 2 {
                            r2 = scl.mul_add(d2, 0.0f32);
                        }
                        if nr > 3 {
                            r3 = scl.mul_add(d3, 0.0f32);
                        }
                    }
                    if nr > 4 {
                        let (d4, d5, d6, d7) =
                            dot16_e4m3_single_tok4_u64(wv, sl_row + 8192, nr - 4, sh_s + 12);
                        r4 = scl.mul_add(d4, 0.0f32);
                        if nr > 5 {
                            r5 = scl.mul_add(d5, 0.0f32);
                        }
                        if nr > 6 {
                            r6 = scl.mul_add(d6, 0.0f32);
                        }
                        if nr > 7 {
                            r7 = scl.mul_add(d7, 0.0f32);
                        }
                    }
                }
                (r0, r1, r2, r3, r4, r5, r6, r7)
            }};
        }

        // ---- Peeled `kc = 0`: overlap `wc0` load across `wb0` compute + prefetch `wa(1)/wb(1)` ----
        // ZERO weights live across `kc = 0 -> kc = 1` backedge -> `0/0/0 B` spill!
        let (
            mut ea0, mut ea1, mut ea2, mut ea3, mut ea4, mut ea5, mut ea6, mut ea7,
            mut eb0, mut eb1, mut eb2, mut eb3, mut eb4, mut eb5, mut eb6, mut eb7,
            mut ec0, mut ec1, mut ec2, mut ec3, mut ec4, mut ec5, mut ec6, mut ec7,
        ) = {
            let mut tid_kc0 = tid_u;
            ptx_asm!("", inout("+r") tid_kc0);
            let hw0 = tid_kc0 >> 4;
            let sl0 = tid_kc0 & 15;
            let sl_off0 = sh_s + (MX_SH_BASE as u32) * 4 + (sl0 << 4);
            let sc_src0 = ((hw0 & 1) << 4) | (sl0 >> 2);
            let sc_sh0 = (sl0 & 3) << 3;
            let n_row0 = gdn_sh_ld_u32(sh_s + 12);
            let (wa0, sca0, wb0, scb0) = if preload.valid != 0 {
                (preload.w0a, preload.sc0, preload.w0b, preload.sc1)
            } else {
                let (w_a, s_a) = load_s7c_row_wsc!(hw0, 0, 0u32, sl0);
                let (w_b, s_b) = load_s7c_row_wsc!(hw0, 1, 0u32, sl0);
                (w_a, s_a, w_b, s_b)
            };
            let has_c0 = hw0 + 32 < gdn_sh_ld_u32(sh_s + 8);
            if has_c0 {
                prefetch_s7c_row_l2!(hw0, 2, 0u32, sl0);
            }
            // Step 0a: consume `wa0` (`wa0` dies!).
            let (a0, a1, a2, a3, a4, a5, a6, a7) =
                init_row_tok4_s7c!(wa0, sca0, true, sl_off0, sc_src0, sc_sh0, n_row0);
            // Step 0b: consume `wb0` (`wb0` dies BEFORE `wc0` load -> -9 peak GPRs, 0 B spill!).
            let (b0, b1, b2, b3, b4, b5, b6, b7) =
                init_row_tok4_s7c!(wb0, scb0, true, sl_off0, sc_src0, sc_sh0, n_row0);
            // Load L2-prefetched `wc0` after `wb0` dies, and prefetch `wa(1)/wb(1)` for `kc = 1`.
            let (wc0, scc0) = if has_c0 {
                load_s7c_row_wsc!(hw0, 2, 0u32, sl0)
            } else {
                ((0u64, 0u64, 0u64, 0u64), 0u32)
            };
            // Zero-GPR L2 lookahead prefetch for `wa(1)` & `wb(1)` behind `wc0` compute + `bar.sync`.
            prefetch_s7c_row_l2!(hw0, 0, 1u32, sl0);
            prefetch_s7c_row_l2!(hw0, 1, 1u32, sl0);
            // Step 0c: consume `wc0` (`wc0` dies -> `0` weight GPRs enter `kc = 1..5`!).
            let (c0, c1, c2, c3, c4, c5, c6, c7) =
                init_row_tok4_s7c!(wc0, scc0, has_c0, sl_off0, sc_src0, sc_sh0, n_row0);
            (
                a0, a1, a2, a3, a4, a5, a6, a7,
                b0, b1, b2, b3, b4, b5, b6, b7,
                c0, c1, c2, c3, c4, c5, c6, c7,
            )
        };
        ptx_asm!(
            "bar.sync 0, %0;",
            in("r") super::fused::FUSED_THREADS as u32,
            clobber("memory"),
        );

        // ---- Main loop `kc = 1..5` (40 acc GPRs + `oc` in SMEM `[4160..5952)` + pre-resolved
        //      `row_ptr_sh[5952..6144)` + deferred `wb(kc)` after `bar.sync` + `wc` overlap +
        //      `tid_pre`/`tid_k`/`tid_c` LICM fences + `lo`/`hi`-split `tok4` 4x unpack reuse
        //      -> `<= 112` peak GPRs, `0/0/0 B` spill!) ----
        let mut oa0 = 0.0f32;
        let mut oa1 = 0.0f32;
        let mut oa2 = 0.0f32;
        let mut oa3 = 0.0f32;
        let mut oa4 = 0.0f32;
        let mut oa5 = 0.0f32;
        let mut oa6 = 0.0f32;
        let mut oa7 = 0.0f32;
        let mut ob0 = 0.0f32;
        let mut ob1 = 0.0f32;
        let mut ob2 = 0.0f32;
        let mut ob3 = 0.0f32;
        let mut ob4 = 0.0f32;
        let mut ob5 = 0.0f32;
        let mut ob6 = 0.0f32;
        let mut ob7 = 0.0f32;

        let mut kc = 1u32;
        while kc < 5 {
            // Opaque `tid_pre` prevents LLVM LICM from hoisting `stage_ver_x_512_s7c!` +
            // `load_s7c_row_wsc!` address expressions (`dst0`, `tid+256`, `hw`, `sl<<2`, `sl<<5`)
            // above `while kc < 5` while keeping `sh_s` in uniform `UR`.
            let mut tid_pre = tid_u;
            ptx_asm!("", inout("+r") kc, inout("+r") tid_pre);
            let (wa, sc_a_u32) = {
                let hw_l = tid_pre >> 4;
                let sl_l = tid_pre & 15;
                // Zero-GPR L2 prefetches for `wb(kc)` and `wc(kc)` + ONLY `wa(kc)` `LDG.256`
                // BEFORE `stage_ver_x_512_s7c!` + `bar.sync 0, 256` (`-9` GPRs across `stage_x`!).
                prefetch_s7c_row_l2!(hw_l, 1, kc, sl_l);
                if hw_l + 32 < gdn_sh_ld_u32(sh_s + 8) {
                    prefetch_s7c_row_l2!(hw_l, 2, kc, sl_l);
                }
                load_s7c_row_wsc!(hw_l, 0, kc, sl_l)
            };

            let xb_k = ((gdn_sh_ld_u32(sh_s + 48) as u64)
                | ((gdn_sh_ld_u32(sh_s + 52) as u64) << 32)) as *const f32;
            let nr_k = gdn_sh_ld_u32(sh_s + 12);
            stage_ver_x_512_s7c!(xb_k, nr_k, kc << 9, tid_pre);
            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );

            // Re-anchor `kc` + `tid_k` after `bar.sync` so pre-`bar` `kc`/`sl` byte offsets die
            // before `stage_ver_x_512_s7c!` and never stay live across `wa` compute (`-4` GPRs).
            let mut tid_k = tid_u;
            ptx_asm!("", inout("+r") kc, inout("+r") tid_k);

            // Issue L2-hot `wb(kc)` AFTER `bar.sync 0, 256` (already prefetched in `kc - 1` and
            // before `stage_ver_x_512_s7c!` -> hides 100% behind all 8 tokens of `wa(kc)` compute;
            // scoped `tid_b`/`kc_b` kills `wb`'s 64-bit byte-offset GPRs before `wa` starts).
            let (wb, sc_b_u32) = {
                let mut tid_b = tid_u;
                let mut kc_b = kc;
                ptx_asm!("", inout("+r") tid_b, inout("+r") kc_b);
                load_s7c_row_wsc!(tid_b >> 4, 1, kc_b, tid_b & 15)
            };

            let hw_k = tid_k >> 4;
            let sl_k = tid_k & 15;
            let sl_off_k = sh_s + (MX_SH_BASE as u32) * 4 + (sl_k << 4);
            let sc_src_k = ((hw_k & 1) << 4) | (sl_k >> 2);
            let sc_sh_k = (sl_k & 3) << 3;
            let n_row_k = gdn_sh_ld_u32(sh_s + 12);
            let is_even_kc = (kc & 1) == 0;

            macro_rules! acc_row_tok4_s7c {
                ($w_val:expr, $sc_u32:expr,
                 $e0:ident, $e1:ident, $e2:ident, $e3:ident, $e4:ident, $e5:ident, $e6:ident, $e7:ident,
                 $o0:ident, $o1:ident, $o2:ident, $o3:ident, $o4:ident, $o5:ident, $o6:ident, $o7:ident) => {{
                    let scl =
                        ue8m0_to_f32(((warp::shuffle($sc_u32, sc_src_k) >> sc_sh_k) & 0xFF) as u8);
                    // Per-row opaque SMEM base blocks cross-row CSE; non-dominating `if 0u32 < n_row_k`
                    // + `if n_row_k > 4` + `lo`/`hi` SMEM split blocks `ptxas` from hoisting all 32
                    // unpacked weights across `0..4 -> 4..8` or interleaving `lo` and `hi`.
                    let mut sl_row: u32 = sl_off_k;
                    ptx_asm!("", inout("+r") sl_row);
                    let wv = $w_val;
                    macro_rules! commit_tok {
                        ($t:expr, $dv:expr, $ev:ident, $ov:ident) => {{
                            if ($t as u32) < n_row_k {
                                if is_even_kc {
                                    $ev = scl.mul_add($dv, $ev);
                                } else {
                                    $ov = scl.mul_add($dv, $ov);
                                }
                            }
                        }};
                    }
                    if 0u32 < n_row_k {
                        let (d0, d1, d2, d3) =
                            dot16_e4m3_single_tok4_u64(wv, sl_row, n_row_k, sh_s + 12);
                        commit_tok!(0u32, d0, $e0, $o0);
                        commit_tok!(1u32, d1, $e1, $o1);
                        commit_tok!(2u32, d2, $e2, $o2);
                        commit_tok!(3u32, d3, $e3, $o3);
                    }
                    if n_row_k > 4 {
                        let (d4, d5, d6, d7) =
                            dot16_e4m3_single_tok4_u64(wv, sl_row + 8192, n_row_k - 4, sh_s + 12);
                        commit_tok!(4u32, d4, $e4, $o4);
                        commit_tok!(5u32, d5, $e5, $o5);
                        commit_tok!(6u32, d6, $e6, $o6);
                        commit_tok!(7u32, d7, $e7, $o7);
                    }
                }};
            }

            // 1. Consume `wa(kc)` (`wa` dies -> `9` weight GPRs `wb` remain!).
            acc_row_tok4_s7c!(
                wa, sc_a_u32,
                ea0, ea1, ea2, ea3, ea4, ea5, ea6, ea7,
                oa0, oa1, oa2, oa3, oa4, oa5, oa6, oa7
            );
            // 2. Issue L2-hot `wc(kc)` BEFORE `wb(kc)` compute (`wc` hides behind all 8 tokens of `wb`!),
            //    then consume `wb(kc)` (`wb` dies -> `9` weight GPRs `wc` remain!).
            let has_c = hw_k + 32 < gdn_sh_ld_u32(sh_s + 8);
            let (wc, sc_c_u32) = if has_c {
                load_s7c_row_wsc!(hw_k, 2, kc, sl_k)
            } else {
                ((0u64, 0u64, 0u64, 0u64), 0u32)
            };
            acc_row_tok4_s7c!(
                wb, sc_b_u32,
                eb0, eb1, eb2, eb3, eb4, eb5, eb6, eb7,
                ob0, ob1, ob2, ob3, ob4, ob5, ob6, ob7
            );
            // Zero-GPR L2 lookahead prefetch for `wa(kc+1)` & `wb(kc+1)` behind `wc(kc)` + `bar.sync`.
            if kc < 4 {
                prefetch_s7c_row_l2!(hw_k, 0, kc + 1, sl_k);
                prefetch_s7c_row_l2!(hw_k, 1, kc + 1, sl_k);
            }
            // 3. Consume `wc(kc)` -> `ec` (even `kc`) / `oc_sh` (odd `kc`); `wc` dies (`0` weight GPRs at backedge!).
            {
                let scl_c =
                    ue8m0_to_f32(((warp::shuffle(sc_c_u32, sc_src_k) >> sc_sh_k) & 0xFF) as u8);
                if has_c {
                    // Opaque `tid_c` keeps `oc_base` unborn until `wa` and `wb` have both died.
                    let mut tid_c = tid_u;
                    ptx_asm!("", inout("+r") tid_c);
                    let oc_base = sh_s
                        + (VER_OC_SH_BASE as u32) * 4
                        + ((((tid_c >> 4) << 7) + (tid_c & 15)) << 2);
                    let mut sl_row: u32 = sl_off_k;
                    ptx_asm!("", inout("+r") sl_row);
                    macro_rules! commit_c {
                        ($t:expr, $dv:expr, $ec:ident) => {{
                            if ($t as u32) < n_row_k {
                                if is_even_kc {
                                    $ec = scl_c.mul_add($dv, $ec);
                                } else {
                                    let oa_s = oc_base + ((($t as u32) << 4) << 2);
                                    let prev = if kc == 1 { 0.0f32 } else { gdn_sh_ld_f32(oa_s) };
                                    gdn_sh_st_f32(oa_s, scl_c.mul_add($dv, prev));
                                }
                            } else if kc == 1 {
                                gdn_sh_st_f32(oc_base + ((($t as u32) << 4) << 2), 0.0f32);
                            }
                        }};
                    }
                    if 0u32 < n_row_k {
                        let (d0, d1, d2, d3) =
                            dot16_e4m3_single_tok4_u64(wc, sl_row, n_row_k, sh_s + 12);
                        commit_c!(0u32, d0, ec0);
                        commit_c!(1u32, d1, ec1);
                        commit_c!(2u32, d2, ec2);
                        commit_c!(3u32, d3, ec3);
                    }
                    if n_row_k > 4 {
                        let (d4, d5, d6, d7) =
                            dot16_e4m3_single_tok4_u64(wc, sl_row + 8192, n_row_k - 4, sh_s + 12);
                        commit_c!(4u32, d4, ec4);
                        commit_c!(5u32, d5, ec5);
                        commit_c!(6u32, d6, ec6);
                        commit_c!(7u32, d7, ec7);
                    } else if kc == 1 {
                        gdn_sh_st_f32(oc_base + (4u32 << 6), 0.0f32);
                        gdn_sh_st_f32(oc_base + (5u32 << 6), 0.0f32);
                        gdn_sh_st_f32(oc_base + (6u32 << 6), 0.0f32);
                        gdn_sh_st_f32(oc_base + (7u32 << 6), 0.0f32);
                    }
                }
            }

            // Skip redundant trailing `kc == 4` CTA barrier (`-36` CTA bars/round!).
            if kc < 4 {
                ptx_asm!(
                    "bar.sync 0, %0;",
                    in("r") super::fused::FUSED_THREADS as u32,
                    clobber("memory"),
                );
            }
            kc += 1;
        }

        // Epilogue (`S7C_F3 == true`): reload descriptors from `sh_s[0..48)` AFTER `kc` loop
        // so LLVM never hoists ANY epilogue constants across `kc = 1..5`.
        let mut tid_ep = tid_u;
        ptx_asm!("", inout("+r") tid_ep);
        let hw_ep = tid_ep >> 4;
        let sl_ep = tid_ep & 15;
        let row0_ep = gdn_sh_ld_u32(sh_s);
        let h_qk_ep = gdn_sh_ld_u32(sh_s + 4);
        let has_c_ep = hw_ep + 32 < gdn_sh_ld_u32(sh_s + 8);
        let n_row_ep = gdn_sh_ld_u32(sh_s + 12);
        let li_ep = gdn_sh_ld_u32(sh_s + 16) as usize;
        let args_ep =
            (gdn_sh_ld_u32(sh_s + 32) as u64) | ((gdn_sh_ld_u32(sh_s + 36) as u64) << 32);
        let local_cx_ep = Ctx {
            bx: 0,
            tid: tid_u as usize,
            dt: 0,
            wt: 0,
            args: args_ep,
            aux: 0,
        };
        let m0 = *((args_ep + (PB_M0 as u64) * 8) as *const u64) as u32;
        let m1 = *((args_ep + (PB_M1 as u64) * 8) as *const u64) as u32;
        let m2 = *((args_ep + (PB_M2 as u64) * 8) as *const u64) as u32;
        let m3 = *((args_ep + (PB_M3 as u64) * 8) as *const u64) as u32;
        let prew_ep = *((args_ep + (PB_PREW as u64) * 8) as *const u64) as u32;

        macro_rules! ep_row_s7c_reg {
            ($off:expr,
             $e0:ident, $o0:ident, $e1:ident, $o1:ident, $e2:ident, $o2:ident, $e3:ident, $o3:ident,
             $e4:ident, $o4:ident, $e5:ident, $o5:ident, $e6:ident, $o6:ident, $e7:ident, $o7:ident) => {{
                let (tp_r, r_r, ostride_r, to_r) = if sl_ep == 0 {
                    let (tp, ri) = s7c_f3_resolve_row(h_qk_ep, row0_ep + $off);
                    let (os, to) = resolve_pre_out_ptr(&local_cx_ep, li_ep, tp, m0, m1, m2, m3);
                    (tp, ri, os, to)
                } else {
                    (0u32, 0u32, 0usize, core::ptr::null_mut())
                };
                macro_rules! ep_tok {
                    ($t:expr, $ev:ident, $ov:ident) => {{
                        let v = half_warp_reduce_sum_f32($ev + $ov);
                        if sl_ep == 0 && ($t as u32) < prew_ep {
                            store_pre_gdn_row(
                                &local_cx_ep,
                                li_ep,
                                $t,
                                n_row_ep,
                                tp_r as usize,
                                r_r as usize,
                                ostride_r,
                                v,
                                to_r,
                            );
                        }
                    }};
                }
                ep_tok!(0, $e0, $o0);
                ep_tok!(1, $e1, $o1);
                ep_tok!(2, $e2, $o2);
                ep_tok!(3, $e3, $o3);
                ep_tok!(4, $e4, $o4);
                ep_tok!(5, $e5, $o5);
                ep_tok!(6, $e6, $o6);
                ep_tok!(7, $e7, $o7);
            }};
        }

        ep_row_s7c_reg!(
            hw_ep,
            ea0, oa0, ea1, oa1, ea2, oa2, ea3, oa3, ea4, oa4, ea5, oa5, ea6, oa6, ea7, oa7
        );
        ep_row_s7c_reg!(
            hw_ep + 16,
            eb0, ob0, eb1, ob1, eb2, ob2, eb3, ob3, eb4, ob4, eb5, ob5, eb6, ob6, eb7, ob7
        );
        {
            let (tp_r, r_r, ostride_r, to_r) = if has_c_ep && sl_ep == 0 {
                let (tp, ri) = s7c_f3_resolve_row(h_qk_ep, row0_ep + hw_ep + 32);
                let (os, to) = resolve_pre_out_ptr(&local_cx_ep, li_ep, tp, m0, m1, m2, m3);
                (tp, ri, os, to)
            } else {
                (0u32, 0u32, 0usize, core::ptr::null_mut())
            };
            let oc_base = sh_s + (VER_OC_SH_BASE as u32) * 4 + (((hw_ep << 7) + sl_ep) << 2);
            macro_rules! ep_tok_c {
                ($t:expr, $ev:ident) => {{
                    let ov = if has_c_ep {
                        gdn_sh_ld_f32(oc_base + ((($t as u32) << 4) << 2))
                    } else {
                        0.0f32
                    };
                    let v = half_warp_reduce_sum_f32($ev + ov);
                    if has_c_ep && sl_ep == 0 && ($t as u32) < prew_ep {
                        store_pre_gdn_row(
                            &local_cx_ep,
                            li_ep,
                            $t,
                            n_row_ep,
                            tp_r as usize,
                            r_r as usize,
                            ostride_r,
                            v,
                            to_r,
                        );
                    }
                }};
            }
            ep_tok_c!(0, ec0);
            ep_tok_c!(1, ec1);
            ep_tok_c!(2, ec2);
            ep_tok_c!(3, ec3);
            ep_tok_c!(4, ec4);
            ep_tok_c!(5, ec5);
            ep_tok_c!(6, ec6);
            ep_tok_c!(7, ec7);
        }

        ptx_asm!(
            "bar.sync 0, %0;",
            in("r") super::fused::FUSED_THREADS as u32,
            clobber("memory"),
        );
        if tid_u == 0 {
            let grp_ctr_u =
                (gdn_sh_ld_u32(sh_s + 24) as u64) | ((gdn_sh_ld_u32(sh_s + 28) as u64) << 32);
            ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], 1;",
                in("l") grp_ctr_u as *mut u32,
                clobber("memory"),
            );
        }
        return;
    }

    let tbl_s = sh_s + (TBL as u32) * 4;
    let x_sh_s = sh_s + (MX_SH_BASE as u32) * 4;
    let oc_sh_s = sh_s + (VER_OC_SH_BASE as u32) * 4;
    let li = l_u as usize;
    let hw = tid_u >> 4; // 0..15
    let sl = tid_u & 15; // 0..15
    let sl_off_s = x_sh_s + (sl << 4);
    let sc_src = ((hw & 1) << 4) | (sl >> 2);
    let sc_sh = (sl & 3) << 3;
    let n_row = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
    let local_cx = Ctx {
        bx: 0,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };

    macro_rules! stage_ver_x_512 {
        ($k0:expr) => {{
            let k0_s = $k0;
            let xwide = ((*((args_u + (PB_X as u64) * 8) as *const u64)) & 15) == 0;
            if xwide {
                let total_v4 = n_row << 7; // n_row * 128
                let mut i4 = tid_u;
                while i4 < total_v4 {
                    let tok = i4 >> 7;
                    let kv4 = i4 & 127;
                    let xr = local_cx.ap_row::<f32>(PB_X, tok, 2560 * 4) as *const f32;
                    let (a0, a1, a2, a3) =
                        ld_v4_u32(xr.add((k0_s + (kv4 << 2)) as usize) as *const u32);
                    let sl_st = kv4 >> 3;
                    let q_st = kv4 & 7;
                    let dst_off = ((tok << 9) | (q_st << 6) | (sl_st << 2)) << 2;
                    super::sts_v4_u32_s(x_sh_s + dst_off, a0, a1, a2, a3);
                    i4 += super::fused::FUSED_THREADS as u32;
                }
            } else {
                let total_elts = n_row << 9; // n_row * 512
                let mut i = tid_u;
                while i < total_elts {
                    let tok = i >> 9;
                    let off = i & 511;
                    let sl_st = off >> 5;
                    let q_st = (off >> 2) & 7;
                    let j_st = off & 3;
                    let xr = local_cx.ap_row::<f32>(PB_X, tok, 2560 * 4) as *const f32;
                    let dst_off = ((tok << 9) | (q_st << 6) | (sl_st << 2) | j_st) << 2;
                    gdn_sh_st_f32(x_sh_s + dst_off, *xr.add((k0_s + off) as usize));
                    i += super::fused::FUSED_THREADS as u32;
                }
            }
        }};
    }

    // ---- Standalone `run_verify` / `batch_decode` (`S7C_F3 == false`) ----
    // Stash `cta_row0` and `my_rows` in `sh[0..8)` (`0` live across `kc`, `40` acc GPRs,
    // `16` peak weight GPRs, `oc` in SMEM `[4160..5952)` -> `0/0/0 B` spill).
    let _ = preload;
    if tid_u == 0 {
        gdn_sh_st_u32(sh_s, cta_row0_u);
        gdn_sh_st_u32(sh_s + 4, my_rows_u);
    }
    ptx_asm!(
        "bar.sync 0, %0;",
        in("r") super::fused::FUSED_THREADS as u32,
        clobber("memory"),
    );

    let mut rb = 0u32;
    while rb < gdn_sh_ld_u32(sh_s + 4) {
        let rows_rem = gdn_sh_ld_u32(sh_s + 4) - rb;
        let batch_rows = if rows_rem > VER_MAX_BATCH_ROWS {
            VER_MAX_BATCH_ROWS
        } else {
            rows_rem
        };
        let has_a = hw < batch_rows;
        let has_b = hw + 16 < batch_rows;
        let has_c = hw + 32 < batch_rows;

        let mut ea0 = 0.0f32;
        let mut ea1 = 0.0f32;
        let mut ea2 = 0.0f32;
        let mut ea3 = 0.0f32;
        let mut ea4 = 0.0f32;
        let mut ea5 = 0.0f32;
        let mut ea6 = 0.0f32;
        let mut ea7 = 0.0f32;
        let mut oa0 = 0.0f32;
        let mut oa1 = 0.0f32;
        let mut oa2 = 0.0f32;
        let mut oa3 = 0.0f32;
        let mut oa4 = 0.0f32;
        let mut oa5 = 0.0f32;
        let mut oa6 = 0.0f32;
        let mut oa7 = 0.0f32;

        let mut eb0 = 0.0f32;
        let mut eb1 = 0.0f32;
        let mut eb2 = 0.0f32;
        let mut eb3 = 0.0f32;
        let mut eb4 = 0.0f32;
        let mut eb5 = 0.0f32;
        let mut eb6 = 0.0f32;
        let mut eb7 = 0.0f32;
        let mut ob0 = 0.0f32;
        let mut ob1 = 0.0f32;
        let mut ob2 = 0.0f32;
        let mut ob3 = 0.0f32;
        let mut ob4 = 0.0f32;
        let mut ob5 = 0.0f32;
        let mut ob6 = 0.0f32;
        let mut ob7 = 0.0f32;

        let mut ec0 = 0.0f32;
        let mut ec1 = 0.0f32;
        let mut ec2 = 0.0f32;
        let mut ec3 = 0.0f32;
        let mut ec4 = 0.0f32;
        let mut ec5 = 0.0f32;
        let mut ec6 = 0.0f32;
        let mut ec7 = 0.0f32;

        let mut kc = 0u32;
        while kc < 5 {
            let k0 = kc << 9;
            let (wa, sc_a_u32, wb, sc_b_u32) = {
                let row_base = gdn_sh_ld_u32(sh_s) + rb;
                let m0_v = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
                let m1_v = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
                let m2_v = *((args_u + (PB_M2 as u64) * 8) as *const u64) as u32;
                let m01_k = m0_v + m1_v;
                let m012_k = m01_k + m2_v;
                macro_rules! load_std_wsc {
                    ($act:expr, $off:expr) => {{
                        if $act {
                            let (tp_r, r_r) =
                                resolve_gdn_tp_row(row_base + $off, m0_v, m01_k, m012_k);
                            let tw_r = gdn_tbl_get_s(tbl_s, tp_r * 2) as *const u8;
                            let tsc_r = gdn_tbl_get_s(tbl_s, tp_r * 2 + 1) as *const u8;
                            let w = super::w_ldg_v4_u64(
                                tw_r.add((r_r * 2560 + k0 + (sl << 5)) as usize) as *const u32,
                            );
                            let sc = if sl < 4 {
                                ld_nc_u32(
                                    tsc_r.add((r_r * 80 + (kc << 4) + (sl << 2)) as usize)
                                        as *const u32,
                                )
                            } else {
                                0u32
                            };
                            (w, sc)
                        } else {
                            ((0u64, 0u64, 0u64, 0u64), 0u32)
                        }
                    }};
                }
                let (wa_v, sca_v) = load_std_wsc!(has_a, hw);
                let (wb_v, scb_v) = load_std_wsc!(has_b, hw + 16);
                (wa_v, sca_v, wb_v, scb_v)
            };

            stage_ver_x_512!(k0);
            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );

            let is_even_kc = (kc & 1) == 0;
            {
                let scl_a = ue8m0_to_f32(((warp::shuffle(sc_a_u32, sc_src) >> sc_sh) & 0xFF) as u8);
                let scl_b = ue8m0_to_f32(((warp::shuffle(sc_b_u32, sc_src) >> sc_sh) & 0xFF) as u8);
                if has_b {
                    macro_rules! ver_pair_tok_u64 {
                        ($t:expr, $ea:ident, $oa:ident, $eb:ident, $ob:ident) => {
                            if ($t as u32) < n_row {
                                let xb_s = sl_off_s + (($t as u32) << 11);
                                let (da_lo, db_lo) =
                                    dot16_e4m3_pair_lo_u64(wa.0, wa.1, wb.0, wb.1, xb_s);
                                let (da_hi, db_hi) =
                                    dot16_e4m3_pair_hi_u64(wa.2, wa.3, wb.2, wb.3, xb_s);
                                let sa = da_lo + da_hi;
                                let sb = db_lo + db_hi;
                                if is_even_kc {
                                    $ea = scl_a.mul_add(sa, $ea);
                                    $eb = scl_b.mul_add(sb, $eb);
                                } else {
                                    $oa = scl_a.mul_add(sa, $oa);
                                    $ob = scl_b.mul_add(sb, $ob);
                                }
                            }
                        };
                    }
                    ver_pair_tok_u64!(0, ea0, oa0, eb0, ob0);
                    ver_pair_tok_u64!(1, ea1, oa1, eb1, ob1);
                    ver_pair_tok_u64!(2, ea2, oa2, eb2, ob2);
                    ver_pair_tok_u64!(3, ea3, oa3, eb3, ob3);
                    ver_pair_tok_u64!(4, ea4, oa4, eb4, ob4);
                    ver_pair_tok_u64!(5, ea5, oa5, eb5, ob5);
                    ver_pair_tok_u64!(6, ea6, oa6, eb6, ob6);
                    ver_pair_tok_u64!(7, ea7, oa7, eb7, ob7);
                } else if has_a {
                    macro_rules! ver_single_a_u64 {
                        ($t:expr, $ea:ident, $oa:ident) => {
                            if ($t as u32) < n_row {
                                let xb_s = sl_off_s + (($t as u32) << 11);
                                let da_lo = dot16_e4m3_single_lo_u64(wa.0, wa.1, xb_s);
                                let da_hi = dot16_e4m3_single_hi_u64(wa.2, wa.3, xb_s);
                                let sa = da_lo + da_hi;
                                if is_even_kc {
                                    $ea = scl_a.mul_add(sa, $ea);
                                } else {
                                    $oa = scl_a.mul_add(sa, $oa);
                                }
                            }
                        };
                    }
                    ver_single_a_u64!(0, ea0, oa0);
                    ver_single_a_u64!(1, ea1, oa1);
                    ver_single_a_u64!(2, ea2, oa2);
                    ver_single_a_u64!(3, ea3, oa3);
                    ver_single_a_u64!(4, ea4, oa4);
                    ver_single_a_u64!(5, ea5, oa5);
                    ver_single_a_u64!(6, ea6, oa6);
                    ver_single_a_u64!(7, ea7, oa7);
                }
            }

            // Deferred row-`c` AFTER `wa`/`wb` died.
            {
                let (wc, sc_c_u32) = if has_c {
                    let row_base = gdn_sh_ld_u32(sh_s) + rb;
                    let m0_v = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
                    let m1_v = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
                    let m2_v = *((args_u + (PB_M2 as u64) * 8) as *const u64) as u32;
                    let (tp_r, r_r) =
                        resolve_gdn_tp_row(row_base + hw + 32, m0_v, m0_v + m1_v, m0_v + m1_v + m2_v);
                    let tw_r = gdn_tbl_get_s(tbl_s, tp_r * 2) as *const u8;
                    let tsc_r = gdn_tbl_get_s(tbl_s, tp_r * 2 + 1) as *const u8;
                    let w = super::w_ldg_v4_u64(
                        tw_r.add((r_r * 2560 + k0 + (sl << 5)) as usize) as *const u32,
                    );
                    let sc = if sl < 4 {
                        ld_nc_u32(
                            tsc_r.add((r_r * 80 + (kc << 4) + (sl << 2)) as usize) as *const u32,
                        )
                    } else {
                        0u32
                    };
                    (w, sc)
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u32)
                };
                let scl_c = ue8m0_to_f32(((warp::shuffle(sc_c_u32, sc_src) >> sc_sh) & 0xFF) as u8);
                if has_c {
                    let oc_base = oc_sh_s + (((hw << 7) + sl) << 2);
                    macro_rules! ver_single_c_u64 {
                        ($t:expr, $ec:ident) => {
                            if ($t as u32) < n_row {
                                let xb_s = sl_off_s + (($t as u32) << 11);
                                let dc_lo = dot16_e4m3_single_lo_u64(wc.0, wc.1, xb_s);
                                let dc_hi = dot16_e4m3_single_hi_u64(wc.2, wc.3, xb_s);
                                let sc_v = dc_lo + dc_hi;
                                if is_even_kc {
                                    $ec = scl_c.mul_add(sc_v, $ec);
                                } else {
                                    let oc_addr = oc_base + ((($t as u32) << 4) << 2);
                                    let prev = if kc == 1 {
                                        0.0f32
                                    } else {
                                        gdn_sh_ld_f32(oc_addr)
                                    };
                                    gdn_sh_st_f32(oc_addr, scl_c.mul_add(sc_v, prev));
                                }
                            } else if kc == 1 {
                                let oc_addr = oc_base + ((($t as u32) << 4) << 2);
                                gdn_sh_st_f32(oc_addr, 0.0f32);
                            }
                        };
                    }
                    ver_single_c_u64!(0, ec0);
                    ver_single_c_u64!(1, ec1);
                    ver_single_c_u64!(2, ec2);
                    ver_single_c_u64!(3, ec3);
                    ver_single_c_u64!(4, ec4);
                    ver_single_c_u64!(5, ec5);
                    ver_single_c_u64!(6, ec6);
                    ver_single_c_u64!(7, ec7);
                }
            }

            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );
            kc += 1;
        }

        let row0_ep = gdn_sh_ld_u32(sh_s) + rb;
        let m0 = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
        let m1 = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
        let m2 = *((args_u + (PB_M2 as u64) * 8) as *const u64) as u32;
        let m3 = *((args_u + (PB_M3 as u64) * 8) as *const u64) as u32;
        let prew_ep = *((args_u + (PB_PREW as u64) * 8) as *const u64) as u32;
        let m01 = m0 + m1;
        let m012 = m01 + m2;

        macro_rules! ep_row_std {
            ($active:expr, $off:expr,
             $e0:ident, $o0:ident, $e1:ident, $o1:ident, $e2:ident, $o2:ident, $e3:ident, $o3:ident,
             $e4:ident, $o4:ident, $e5:ident, $o5:ident, $e6:ident, $o6:ident, $e7:ident, $o7:ident) => {{
                let (tp_r, r_r, ostride_r, to_r) = if $active && sl == 0 {
                    let (tp, ri) = resolve_gdn_tp_row(row0_ep + $off, m0, m01, m012);
                    let (os, to) = resolve_pre_out_ptr(&local_cx, li, tp, m0, m1, m2, m3);
                    (tp, ri, os, to)
                } else {
                    (0u32, 0u32, 0usize, core::ptr::null_mut())
                };
                macro_rules! ep_tok {
                    ($t:expr, $ev:ident, $ov:ident) => {{
                        let v = half_warp_reduce_sum_f32($ev + $ov);
                        if $active && sl == 0 && ($t as u32) < prew_ep {
                            store_pre_gdn_row(
                                &local_cx,
                                li,
                                $t,
                                n_row,
                                tp_r as usize,
                                r_r as usize,
                                ostride_r,
                                v,
                                to_r,
                            );
                        }
                    }};
                }
                ep_tok!(0, $e0, $o0);
                ep_tok!(1, $e1, $o1);
                ep_tok!(2, $e2, $o2);
                ep_tok!(3, $e3, $o3);
                ep_tok!(4, $e4, $o4);
                ep_tok!(5, $e5, $o5);
                ep_tok!(6, $e6, $o6);
                ep_tok!(7, $e7, $o7);
            }};
        }

        ep_row_std!(
            has_a, hw, ea0, oa0, ea1, oa1, ea2, oa2, ea3, oa3, ea4, oa4, ea5, oa5, ea6, oa6, ea7,
            oa7
        );
        ep_row_std!(
            has_b,
            hw + 16,
            eb0,
            ob0,
            eb1,
            ob1,
            eb2,
            ob2,
            eb3,
            ob3,
            eb4,
            ob4,
            eb5,
            ob5,
            eb6,
            ob6,
            eb7,
            ob7
        );
        {
            let (tp_r, r_r, ostride_r, to_r) = if has_c && sl == 0 {
                let (tp, ri) = resolve_gdn_tp_row(row0_ep + hw + 32, m0, m01, m012);
                let (os, to) = resolve_pre_out_ptr(&local_cx, li, tp, m0, m1, m2, m3);
                (tp, ri, os, to)
            } else {
                (0u32, 0u32, 0usize, core::ptr::null_mut())
            };
            let oc_base = oc_sh_s + (((hw << 7) + sl) << 2);
            macro_rules! ep_tok_c_std {
                ($t:expr, $ev:ident) => {{
                    let ov = if has_c {
                        gdn_sh_ld_f32(oc_base + ((($t as u32) << 4) << 2))
                    } else {
                        0.0f32
                    };
                    let v = half_warp_reduce_sum_f32($ev + ov);
                    if has_c && sl == 0 && ($t as u32) < prew_ep {
                        store_pre_gdn_row(
                            &local_cx,
                            li,
                            $t,
                            n_row,
                            tp_r as usize,
                            r_r as usize,
                            ostride_r,
                            v,
                            to_r,
                        );
                    }
                }};
            }
            ep_tok_c_std!(0, ec0);
            ep_tok_c_std!(1, ec1);
            ep_tok_c_std!(2, ec2);
            ep_tok_c_std!(3, ec3);
            ep_tok_c_std!(4, ec4);
            ep_tok_c_std!(5, ec5);
            ep_tok_c_std!(6, ec6);
            ep_tok_c_std!(7, ec7);
        }

        rb += batch_rows;
        if rb < gdn_sh_ld_u32(sh_s + 4) {
            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_pre_ver_mxfp8_2560(
    args: u64,
    sh0: *mut f32,
    tid: u32,
    l: u32,
    cta_row0: u32,
    my_rows: u32,
) {
    gdn_pre_ver_mxfp8_2560_core::<false>(
        args,
        sh0,
        0,
        tid,
        l,
        cta_row0,
        my_rows,
        0,
        0,
        GdnWave1Preload::invalid(),
    );
}

/// Wave-3 Mechanism Z (`rem_rows = 4448` -> `11..12` rows/CTA, `99.613%` CTA balance,
/// `0` cross-stage edits) with cooperative `f32` `x` staging in `SH[256..4352)` and
/// `part_sh[12][16]` in `SH[64..256)`, `1x` weight read via `ld.global.nc.v4.u32`,
/// hardware `cvt.rn.f16x2.e4m3x2`, and zero E4M3 activation quantization on `z`/`alpha`/`beta`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_pre_wave3_mech_z<const VERIFY: bool>(
    cx: &Ctx,
    li: usize,
    tbl: *const u32,
    rem_start: u32,
    total: u32,
    m0: u32,
    m1: u32,
    m2: u32,
    m3: u32,
    kk: u32,
    prew_us: u32,
    n_row: u32,
    xwide: bool,
    aligned16: bool,
    aligned32: bool,
) {
    if rem_start >= total {
        return;
    }
    let f_ctas = FUSED_CTAS as u32;
    let rem_total = total - rem_start;
    let r_base = rem_total / f_ctas;
    let r_extra = rem_total % f_ctas;
    let bx_u = cx.bx as u32;
    let my_rows = if bx_u < r_extra { r_base + 1 } else { r_base };
    if my_rows == 0 {
        return;
    }
    let cta_row0 = rem_start
        + if bx_u < r_extra {
            bx_u * (r_base + 1)
        } else {
            r_extra * (r_base + 1) + (bx_u - r_extra) * r_base
        };

    if VERIFY && aligned32 && kk == 2560 && prew_us <= 8 {
        gdn_pre_ver_mxfp8_2560(
            cx.args,
            cx.sh_f32(0),
            cx.tid as u32,
            li as u32,
            cta_row0,
            my_rows,
        );
        return;
    }

    let m01 = m0 + m1;
    let m012 = m01 + m2;
    let groups = kk / 32;
    let kk_bytes = (kk as u64) * 4;
    let tid = cx.tid as u32;
    let wid = tid >> 5;
    let lane = tid & 31;

    let part_sh = cx.sh_f32(MX_SH_BASE); // [64..320): 16 * 16 = 256 words
    let x_sh = cx.sh_f32(MX_SH_BASE + 256); // [320..4416): 4096 words
    let k_step = if VERIFY { 512u32 } else { 256u32 };
    let n_chunks = kk.div_ceil(k_step);
    let max_batch = if VERIFY { 24u32 } else { 16u32 };

    let mut rb = 0u32;
    while rb < my_rows {
        let batch_rows = if my_rows - rb > max_batch {
            max_batch
        } else {
            my_rows - rb
        };
        if tid < batch_rows * prew_us {
            *part_sh.add(tid as usize) = 0.0f32;
        }
        ptx_asm!(
            "bar.sync 0, %0;",
            in("r") super::fused::FUSED_THREADS as u32,
            clobber("memory"),
        );

        let hw_id = tid >> 4; // 0..16
        let h_lane = tid & 15;
        let hw_active = hw_id < batch_rows;

        // Resolve `(w_proj, s_proj)` for this half-warp's row ONCE per `rb` batch when `!VERIFY`
        // (VERIFY uses 1-warp-per-row `r = wid`, so skip half-warp ptr live range on VERIFY).
        let (hw_w_row, hw_s_row) = if !VERIFY && hw_active {
            let (_, r_idx, tw, tsc) = resolve_gdn_row_ws(tbl, cta_row0 + rb + hw_id, m0, m01, m012);
            (
                tw.add((r_idx * kk + h_lane * 16) as usize),
                tsc.add((r_idx * groups) as usize),
            )
        } else {
            (core::ptr::null(), core::ptr::null())
        };

        let x_sh_s = shared::cvta_generic_to_shared_u32(x_sh as *const u8);
        let mut kc = 0u32;
        while kc < n_chunks {
            let k0 = kc * k_step;
            let k_len = if kk - k0 > k_step { k_step } else { kk - k0 };
            let ver512_fast = VERIFY && aligned16 && k_len == 512;
            let pre256_fast = !VERIFY && aligned16 && k_len == 256 && prew_us > 8 && prew_us <= 16;

            // Issue streaming weight + scale loads BEFORE x_sh staging + barrier so DRAM
            // latency is hidden behind SMEM setup when pre256_fast is active.
            let (mut pf_w0, mut pf_w1, mut pf_w2, mut pf_w3) = (0u32, 0u32, 0u32, 0u32);
            let (mut pf_sc0, mut pf_sc1) = (0u32, 0u32);
            if pre256_fast && hw_active {
                if h_lane == 0 {
                    let sc = ld_nc_v2_u32(hw_s_row.add((k0 / 32) as usize) as *const u32);
                    pf_sc0 = sc.0;
                    pf_sc1 = sc.1;
                }
                let wv = ld_nc_v4_u32(hw_w_row.add(k0 as usize) as *const u32);
                pf_w0 = wv.0;
                pf_w1 = wv.1;
                pf_w2 = wv.2;
                pf_w3 = wv.3;
            }

            // Cooperative f32 x staging for [0..prew_us)[k0..k0+k_len].
            let total_elts = prew_us * k_len;
            if xwide && (k0 & 3) == 0 && (k_len & 3) == 0 {
                let total_v4 = total_elts / 4;
                let k_len_v4 = k_len / 4;
                let tok_stride16 = (prew_us * 16) as usize;
                let mut i = tid;
                while i < total_v4 {
                    let tok = i / k_len_v4;
                    let kv4 = i % k_len_v4;
                    let off = kv4 * 4;
                    let (a0, a1, a2, a3) = if tok < n_row {
                        let xr = cx.ap_row::<f32>(PB_X, tok, kk_bytes) as *const f32;
                        ld_v4_u32(xr.add((k0 + off) as usize) as *const u32)
                    } else {
                        (0u32, 0u32, 0u32, 0u32)
                    };
                    if ver512_fast {
                        // Transposed v4 layout `(tok * 4 + q) * 128 + lane * 4` (`0` bank conflicts on LDS.128).
                        let lane_st = kv4 >> 2;
                        let q_st = kv4 & 3;
                        let dst_off = (((tok * 4 + q_st) << 7) | (lane_st << 2)) << 2;
                        super::sts_v4_u32_s(x_sh_s + dst_off, a0, a1, a2, a3);
                    } else if pre256_fast {
                        let hl_st = kv4 >> 2;
                        let q_st = kv4 & 3;
                        let d0 = q_st * 4;
                        let hl = hl_st ^ (q_st * 4);
                        let dst = x_sh.add(((d0 * prew_us + tok) * 16 + hl) as usize);
                        *dst = f32::from_bits(a0);
                        *dst.add(tok_stride16) = f32::from_bits(a1);
                        *dst.add(tok_stride16 * 2) = f32::from_bits(a2);
                        *dst.add(tok_stride16 * 3) = f32::from_bits(a3);
                    } else {
                        let dst = x_sh.add((tok * k_step + off) as usize);
                        *dst = f32::from_bits(a0);
                        *dst.add(1) = f32::from_bits(a1);
                        *dst.add(2) = f32::from_bits(a2);
                        *dst.add(3) = f32::from_bits(a3);
                    }
                    i += super::fused::FUSED_THREADS as u32;
                }
            } else {
                let mut i = tid;
                while i < total_elts {
                    let tok = i / k_len;
                    let off = i % k_len;
                    let dst = if ver512_fast {
                        let lane_st = off >> 4;
                        let q_st = (off >> 2) & 3;
                        let j_st = off & 3;
                        x_sh.add((((tok * 4 + q_st) << 7) | (lane_st << 2) | j_st) as usize)
                    } else if pre256_fast {
                        let hl_st = off >> 4;
                        let d = off & 15;
                        let hl = hl_st ^ ((d >> 2) * 4);
                        x_sh.add(((d * prew_us + tok) * 16 + hl) as usize)
                    } else {
                        x_sh.add((tok * k_step + off) as usize)
                    };
                    if tok < n_row {
                        let xr = cx.ap_row::<f32>(PB_X, tok, kk_bytes) as *const f32;
                        *dst = *xr.add((k0 + off) as usize);
                    } else {
                        *dst = 0.0f32;
                    }
                    i += super::fused::FUSED_THREADS as u32;
                }
            }
            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );

            if ver512_fast {
                // Verify (M <= 8): 1 warp (32 lanes x 16 B) per row with 0-bank-conflict
                // transposed `x_sh` + 4-pass vectorized `LDS.128` (`32` LDS.128 vs `128` 16-way
                // conflicted scalar LDS, `-5..8` GPRs by unpacking 4 weights per pass, `0`-ULP).
                let n_warps = (super::fused::FUSED_THREADS / 32) as u32;
                let xl_s = x_sh_s + (lane << 4);
                let mut r = wid;
                while r < batch_rows {
                    let (_, r_idx0, tw0, tsc0) =
                        resolve_gdn_row_ws(tbl, cta_row0 + rb + r, m0, m01, m012);
                    let (w0, w1, w2, w3) = ld_nc_v4_u32(
                        tw0.add((r_idx0 * kk + k0 + lane * 16) as usize) as *const u32,
                    );
                    let sc_u32 = if lane < 4 {
                        ld_nc_u32(
                            tsc0.add((r_idx0 * groups + k0 / 32 + lane * 4) as usize) as *const u32
                        )
                    } else {
                        0u32
                    };

                    let sw = warp::shuffle(sc_u32, lane >> 3);
                    let sb = ((sw >> (((lane >> 1) & 3) * 8)) & 0xFF) as u8;
                    let scl = ue8m0_to_f32(sb);

                    let mut acc0 = 0.0f32;
                    let mut acc1 = 0.0f32;
                    let mut acc2 = 0.0f32;
                    let mut acc3 = 0.0f32;
                    let mut acc4 = 0.0f32;
                    let mut acc5 = 0.0f32;
                    let mut acc6 = 0.0f32;
                    let mut acc7 = 0.0f32;

                    {
                        let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w0);
                        let wf0 = f0 * scl;
                        let wf1 = f1 * scl;
                        let wf2 = f2 * scl;
                        let wf3 = f3 * scl;
                        macro_rules! pass0_tok {
                            ($tok:expr, $acc:ident) => {
                                if ($tok as u32) < n_row {
                                    let (x0, x1, x2, x3) =
                                        super::lds_v4_f32_s(xl_s + (($tok as u32) * 2048));
                                    $acc = wf0 * x0 + wf1 * x1 + wf2 * x2 + wf3 * x3;
                                }
                            };
                        }
                        pass0_tok!(0, acc0);
                        pass0_tok!(1, acc1);
                        pass0_tok!(2, acc2);
                        pass0_tok!(3, acc3);
                        pass0_tok!(4, acc4);
                        pass0_tok!(5, acc5);
                        pass0_tok!(6, acc6);
                        pass0_tok!(7, acc7);
                    }

                    macro_rules! pass_next_tok {
                        ($w:expr, $q_off:expr) => {{
                            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($w);
                            let wf0 = f0 * scl;
                            let wf1 = f1 * scl;
                            let wf2 = f2 * scl;
                            let wf3 = f3 * scl;
                            macro_rules! acc_t {
                                ($tok:expr, $acc:ident) => {
                                    if ($tok as u32) < n_row {
                                        let (x0, x1, x2, x3) = super::lds_v4_f32_s(
                                            xl_s + (($tok as u32) * 2048 + $q_off),
                                        );
                                        $acc = $acc + wf0 * x0 + wf1 * x1 + wf2 * x2 + wf3 * x3;
                                    }
                                };
                            }
                            acc_t!(0, acc0);
                            acc_t!(1, acc1);
                            acc_t!(2, acc2);
                            acc_t!(3, acc3);
                            acc_t!(4, acc4);
                            acc_t!(5, acc5);
                            acc_t!(6, acc6);
                            acc_t!(7, acc7);
                        }};
                    }
                    pass_next_tok!(w1, 512);
                    pass_next_tok!(w2, 1024);
                    pass_next_tok!(w3, 1536);

                    macro_rules! red_tok8 {
                        ($tok:expr, $acc:ident) => {
                            if ($tok as u32) < n_row {
                                let v = warp::reduce_sum_f32($acc);
                                if lane == 0 {
                                    *part_sh.add((r * prew_us + ($tok as u32)) as usize) += v;
                                }
                            }
                        };
                    }
                    red_tok8!(0, acc0);
                    red_tok8!(1, acc1);
                    red_tok8!(2, acc2);
                    red_tok8!(3, acc3);
                    red_tok8!(4, acc4);
                    red_tok8!(5, acc5);
                    red_tok8!(6, acc6);
                    red_tok8!(7, acc7);

                    r += n_warps;
                }
            } else if pre256_fast {
                // Prefill (8 < M <= 16): 1 half-warp (16 lanes x 16 B) per row -> up to 16 rows in 1 pass,
                // using prefetched weights/scales and 0-bank-conflict transposed x_sh.
                let active = hw_active;
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;
                let mut acc4 = 0.0f32;
                let mut acc5 = 0.0f32;
                let mut acc6 = 0.0f32;
                let mut acc7 = 0.0f32;
                let mut acc8 = 0.0f32;
                let mut acc9 = 0.0f32;
                let mut acc10 = 0.0f32;
                let mut acc11 = 0.0f32;
                let mut acc12 = 0.0f32;
                let mut acc13 = 0.0f32;
                let mut acc14 = 0.0f32;
                let mut acc15 = 0.0f32;

                let src_lane = (hw_id & 1) * 16;
                let sw0 = warp::shuffle(pf_sc0, src_lane);
                let sw1 = warp::shuffle(pf_sc1, src_lane);

                if active {
                    let sw = if h_lane < 8 { sw0 } else { sw1 };
                    let sb = ((sw >> (((h_lane >> 1) & 3) * 8)) & 0xFF) as u8;
                    let scl = ue8m0_to_f32(sb);

                    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(pf_w0);
                    let (f4, f5, f6, f7) = e4m3x4_to_f32x4_hw(pf_w1);
                    let (f8, f9, f10, f11) = e4m3x4_to_f32x4_hw(pf_w2);
                    let (f12, f13, f14, f15) = e4m3x4_to_f32x4_hw(pf_w3);
                    let wf0 = f0 * scl;
                    let wf1 = f1 * scl;
                    let wf2 = f2 * scl;
                    let wf3 = f3 * scl;
                    let wf4 = f4 * scl;
                    let wf5 = f5 * scl;
                    let wf6 = f6 * scl;
                    let wf7 = f7 * scl;
                    let wf8 = f8 * scl;
                    let wf9 = f9 * scl;
                    let wf10 = f10 * scl;
                    let wf11 = f11 * scl;
                    let wf12 = f12 * scl;
                    let wf13 = f13 * scl;
                    let wf14 = f14 * scl;
                    let wf15 = f15 * scl;

                    let hl_us = h_lane as usize;
                    let tok_stride16 = (prew_us * 16) as usize;

                    macro_rules! dot_tok16_p {
                        ($tok:expr, $acc:ident) => {
                            if ($tok as u32) < n_row {
                                let xb = x_sh.add($tok * 16);
                                $acc = wf0 * *xb.add(0 * tok_stride16 + hl_us)
                                    + wf1 * *xb.add(1 * tok_stride16 + hl_us)
                                    + wf2 * *xb.add(2 * tok_stride16 + hl_us)
                                    + wf3 * *xb.add(3 * tok_stride16 + hl_us)
                                    + wf4 * *xb.add(4 * tok_stride16 + (hl_us ^ 4))
                                    + wf5 * *xb.add(5 * tok_stride16 + (hl_us ^ 4))
                                    + wf6 * *xb.add(6 * tok_stride16 + (hl_us ^ 4))
                                    + wf7 * *xb.add(7 * tok_stride16 + (hl_us ^ 4))
                                    + wf8 * *xb.add(8 * tok_stride16 + (hl_us ^ 8))
                                    + wf9 * *xb.add(9 * tok_stride16 + (hl_us ^ 8))
                                    + wf10 * *xb.add(10 * tok_stride16 + (hl_us ^ 8))
                                    + wf11 * *xb.add(11 * tok_stride16 + (hl_us ^ 8))
                                    + wf12 * *xb.add(12 * tok_stride16 + (hl_us ^ 12))
                                    + wf13 * *xb.add(13 * tok_stride16 + (hl_us ^ 12))
                                    + wf14 * *xb.add(14 * tok_stride16 + (hl_us ^ 12))
                                    + wf15 * *xb.add(15 * tok_stride16 + (hl_us ^ 12));
                            }
                        };
                    }
                    dot_tok16_p!(0, acc0);
                    dot_tok16_p!(1, acc1);
                    dot_tok16_p!(2, acc2);
                    dot_tok16_p!(3, acc3);
                    dot_tok16_p!(4, acc4);
                    dot_tok16_p!(5, acc5);
                    dot_tok16_p!(6, acc6);
                    dot_tok16_p!(7, acc7);
                    dot_tok16_p!(8, acc8);
                    dot_tok16_p!(9, acc9);
                    dot_tok16_p!(10, acc10);
                    dot_tok16_p!(11, acc11);
                    dot_tok16_p!(12, acc12);
                    dot_tok16_p!(13, acc13);
                    dot_tok16_p!(14, acc14);
                    dot_tok16_p!(15, acc15);
                }

                // Unmasked 16-lane butterfly reduction across all warps (`shfl_xor` 8/4/2/1).
                macro_rules! red_hw16 {
                    ($tok:expr, $acc:ident) => {
                        if ($tok as u32) < n_row {
                            let mut v = $acc;
                            v += warp::shuffle_xor_f32(v, 8);
                            v += warp::shuffle_xor_f32(v, 4);
                            v += warp::shuffle_xor_f32(v, 2);
                            v += warp::shuffle_xor_f32(v, 1);
                            if active && h_lane == 0 {
                                *part_sh.add((hw_id * prew_us + ($tok as u32)) as usize) += v;
                            }
                        }
                    };
                }
                red_hw16!(0, acc0);
                red_hw16!(1, acc1);
                red_hw16!(2, acc2);
                red_hw16!(3, acc3);
                red_hw16!(4, acc4);
                red_hw16!(5, acc5);
                red_hw16!(6, acc6);
                red_hw16!(7, acc7);
                red_hw16!(8, acc8);
                red_hw16!(9, acc9);
                red_hw16!(10, acc10);
                red_hw16!(11, acc11);
                red_hw16!(12, acc12);
                red_hw16!(13, acc13);
                red_hw16!(14, acc14);
                red_hw16!(15, acc15);
            } else {
                // Scalar tail / unaligned synthetic K fallback: 1 warp per row.
                let mut r = wid;
                while r < batch_rows {
                    let (_, r_idx, tw, tsc) =
                        resolve_gdn_row_ws(tbl, cta_row0 + rb + r, m0, m01, m012);
                    let wrow = tw.add((r_idx * kk + k0) as usize);
                    let srow = tsc.add((r_idx * groups) as usize);
                    let mut tok = 0u32;
                    while tok < n_row {
                        let mut sum = 0.0f32;
                        let mut base = lane * 4;
                        while base < k_len {
                            let four = *(wrow.add(base as usize) as *const u32);
                            let scl = ue8m0_to_f32(*srow.add(((k0 + base) / 32) as usize));
                            let (wf0, wf1, wf2, wf3) = e4m3x4_to_f32x4_hw(four);
                            let xr = x_sh.add((tok * k_step + base) as usize);
                            sum += (wf0 * *xr
                                + wf1 * *xr.add(1)
                                + wf2 * *xr.add(2)
                                + wf3 * *xr.add(3))
                                * scl;
                            base += 128;
                        }
                        let v = warp::reduce_sum_f32(sum);
                        if lane == 0 {
                            *part_sh.add((r * prew_us + tok) as usize) += v;
                        }
                        tok += 1;
                    }
                    r += (super::fused::FUSED_THREADS / 32) as u32;
                }
            }
            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );
            kc += 1;
        }

        // Write outputs + decay/beta squash + pad zeros (resolve `o_proj` from `args` ONLY here!).
        if tid < batch_rows * prew_us {
            let lr = tid / prew_us;
            let tok = (tid % prew_us) as usize;
            let (tp, r_idx) = resolve_gdn_tp_row(cta_row0 + rb + lr, m0, m01, m012);
            let ostride = match tp {
                0 => m0 as usize,
                1 => m1 as usize,
                2 => m2 as usize,
                _ => m3 as usize,
            };
            let raw_out =
                *((cx.args + ((PB_O0 + tp as usize) as u64) * 8) as *const u64) as *mut f32;
            let to = if tp == 0 {
                let g = li - (li >> 2);
                let qkv_stride = cx.a64(super::fused::VGDN_QKV_STRIDE) as usize;
                raw_out.add(g * qkv_stride)
            } else {
                raw_out
            };
            let v = *part_sh.add(tid as usize);
            store_pre_gdn_row(
                cx,
                li,
                tok,
                n_row,
                tp as usize,
                r_idx as usize,
                ostride,
                v,
                to,
            );
        }
        rb += batch_rows;
        if rb < my_rows {
            ptx_asm!(
                "bar.sync 0, %0;",
                in("r") super::fused::FUSED_THREADS as u32,
                clobber("memory"),
            );
        }
    }
}

/// Weight-once dual-tile (`lo8` + `hi8`) MXFP8 `m16n8k32` (`QMMA.SF`) `k = 128` (`4 x k32`) step
/// for `gdn_pre_batch16_tc`: transposes `(w0, w1)` and shuffles `sc4_lo` ONCE across both octets.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_tc_m16n8k32_k128_step_dual(
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
    mut e0: f32,
    mut e1: f32,
    mut e2: f32,
    mut e3: f32,
    w0: (u64, u64, u64, u64),
    w1: (u64, u64, u64, u64),
    sc4_lo: u32,
    src_lane_hi: u32,
    sh_x_lo_s: u32,
    sfb4_lo: u32,
    tok_live_lo: bool,
    sh_x_hi_s: u32,
    sfb4_hi: u32,
    tok_live_hi: bool,
    has_hi: bool,
    q: u32,
) -> ((f32, f32, f32, f32), (f32, f32, f32, f32)) {
    let sc4_hi = warp::shuffle(sc4_lo, src_lane_hi);
    let (a0_0, a0_1, a0_2, a0_3) = super::quad_transpose_4x4(
        w0.0 as u32,
        (w0.0 >> 32) as u32,
        w0.1 as u32,
        (w0.1 >> 32) as u32,
        q,
    );
    let (a2_0, a2_1, a2_2, a2_3) = super::quad_transpose_4x4(
        w0.2 as u32,
        (w0.2 >> 32) as u32,
        w0.3 as u32,
        (w0.3 >> 32) as u32,
        q,
    );
    let (a1_0, a1_1, a1_2, a1_3) = super::quad_transpose_4x4(
        w1.0 as u32,
        (w1.0 >> 32) as u32,
        w1.1 as u32,
        (w1.1 >> 32) as u32,
        q,
    );
    let (a3_0, a3_1, a3_2, a3_3) = super::quad_transpose_4x4(
        w1.2 as u32,
        (w1.2 >> 32) as u32,
        w1.3 as u32,
        (w1.3 >> 32) as u32,
        q,
    );
    macro_rules! grp_mma_dual {
        ($j:literal, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let sfa = ((sc4_lo >> ($j * 8)) & 0xFF) | (((sc4_hi >> ($j * 8)) & 0xFF) << 8);
            let (b0, b1) = if tok_live_lo {
                (
                    super::tc_lds_u32_s(sh_x_lo_s + ($j * 256)),
                    super::tc_lds_u32_s(sh_x_lo_s + ($j * 256 + 128)),
                )
            } else {
                (0u32, 0u32)
            };
            let sfb_lo = (sfb4_lo >> ($j * 8)) & 0xFF;
            super::mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, $a0, $a1, $a2, $a3, b0, b1, sfa, sfb_lo,
            );
            if has_hi {
                let (hb0, hb1) = if tok_live_hi {
                    (
                        super::tc_lds_u32_s(sh_x_hi_s + ($j * 256)),
                        super::tc_lds_u32_s(sh_x_hi_s + ($j * 256 + 128)),
                    )
                } else {
                    (0u32, 0u32)
                };
                let sfb_hi = (sfb4_hi >> ($j * 8)) & 0xFF;
                super::mma_m16n8k32_e4m3(
                    &mut e0, &mut e1, &mut e2, &mut e3, $a0, $a1, $a2, $a3, hb0, hb1, sfa, sfb_hi,
                );
            }
        }};
    }
    grp_mma_dual!(0, a0_0, a1_0, a2_0, a3_0);
    grp_mma_dual!(1, a0_1, a1_1, a2_1, a3_1);
    grp_mma_dual!(2, a0_2, a1_2, a2_2, a3_2);
    grp_mma_dual!(3, a0_3, a1_3, a2_3, a3_3);
    ((d0, d1, d2, d3), (e0, e1, e2, e3))
}

/// Multi-agent `M = 9..=16` (`prew_eff in 9..=16`) weight-once dual-tile MXFP8 Tensor Core
/// (`QMMA.SF m16n8k32`) GDN QKV/Z + exact FP32-`x` SIMT alpha/beta path:
/// - Stages `lo8` (`0..min(n_row,8)`) in Bank 0 `[0..21120)` and `hi8` (`8..n_row`) in Bank 1
///   `SH_VERIFY_EXT[0..21120)` ONCE (`1` `bar.sync`).
/// - Distributes all `1024` `m16` tiles (`640` QKV + `384` Z) across `376` CTAs (`2..3` whole
///   tiles/CTA, `0` Split-K, `0` global atomics); all 8 warps cooperate on `20` `k128` chunks
///   with `DEPTH=2` `w_ldg_v4_u64` loading weights ONCE across `lo8 + hi8`.
/// - Maps the `96` exact FP32-`x` SIMT `alpha`/`beta` rows 1:1 onto 2-tile CTAs `272..368`
///   (`wy == 0` for `lo8`, `wy == 1` for `hi8`), hiding 100% under the 3rd tile of CTAs `0..272`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_pre_batch16_tc(
    args: u64,
    bx: u32,
    tid: u32,
    l: u32,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    prew_eff: u32,
    n_row: u32,
) {
    const SH_X_BYTES: u32 = 80 * 256; // 20,480 B
    const SH_XS_BYTES: u32 = 8 * 80; // 640 B
    const SH_RED_OFF: u32 = SH_X_BYTES + SH_XS_BYTES; // 21,120 B
    const SH_RED_BYTES: u32 = 4 * 8 * 16 * 4; // 2,048 B per bank (4 warps x 8 tok x 16 rows)
    const _: () = assert!(
        SH_RED_OFF + SH_RED_BYTES <= (super::fused::ARENA_W_GDN_MULTI.1 * 4) as u32
            && SH_RED_OFF + SH_RED_BYTES <= (super::fused::SH_VERIFY_EXT_F32 * 4) as u32
            && 1024 - 2 * super::fused::FUSED_CTAS == 272
            && super::fused::FUSED_CTAS - 272 >= 96,
        "gdn_pre_batch16_tc SMEM & CTA-slack invariants"
    );

    let mut args_u = args;
    let mut sh0_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let mut she_s = shared::cvta_generic_to_shared_u32(sh_ext0 as *const u8);
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    let mut prew_u = prew_eff;
    let mut nrow_u = n_row;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") sh0_s,
        inout("+r") she_s,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") prew_u,
        inout("+r") nrow_u,
        clobber("memory"),
    );

    // 1. Stage `lo8` (`0..min(n_row, 8)`) in Bank 0 and `hi8` (`8..n_row`) in Bank 1 ONCE.
    {
        let x_base = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;
        let n_lo = if nrow_u > 8 { 8u32 } else { nrow_u };
        super::tc_stage_x_e4m3_groups::<80>(
            x_base,
            2560,
            0,
            n_lo,
            sh0_s,
            sh0_s + SH_X_BYTES,
            tid_u,
        );
        if nrow_u > 8 {
            super::tc_stage_x_e4m3_groups::<80>(
                x_base.add(8 * 2560),
                2560,
                0,
                nrow_u - 8,
                she_s,
                she_s + SH_X_BYTES,
                tid_u,
            );
        }
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let c0_q = q << 1;
    let has_hi = nrow_u > 8;
    let n_lo = if has_hi { 8u32 } else { nrow_u };
    let n_hi = if has_hi { nrow_u - 8 } else { 0u32 };
    let tok_live_lo = rr < n_lo;
    let tok_live_hi = rr < n_hi;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
    let lane_x_lo_off = sh0_s + (lane << 2);
    let lane_x_hi_off = she_s + (lane << 2);
    let tok_xs_lo_off = sh0_s + SH_X_BYTES + rr * 80;
    let tok_xs_hi_off = she_s + SH_X_BYTES + rr * 80;
    let red_w = if wy < 4 {
        sh0_s + SH_RED_OFF + (wy << 9)
    } else {
        she_s + SH_RED_OFF + ((wy - 4) << 9)
    };
    let g_layer = (l_u - (l_u >> 2)) as usize;

    // 2. Persistent whole-tile `m16` loop over `640` QKV + `384` Z = `1024` tiles.
    let mut t = bx_u;
    while t < 1024 {
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
            inout("+r") t,
            inout("+l") args_u,
            clobber("memory"),
        );
        let tp = if t < 640 { 0u32 } else { 1u32 };
        let r0 = if tp == 0 { t << 4 } else { (t - 640) << 4 };
        let wp = *((args_u + ((PB_W0 + (tp as usize) * 2) as u64) * 8) as *const u64) as *const u64;
        let sp =
            *((args_u + ((PB_W0 + (tp as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
        let tw = *wp.add(g_layer) as *const u8;
        let tsc = *sp.add(g_layer) as *const u8;
        let w_row0 = tw.add(((r0 + rr) * 2560 + (q << 5)) as usize);
        let sc_row = tsc.add(((r0 + sfa_lo) * 80) as usize);

        // DEPTH=2 preload for chunks `c0 = wy` and `c1 = wy + 8` + L2 lookahead for `c2 = wy + 16`.
        let mut cw0 = super::w_ldg_v4_u64(w_row0.add((wy << 7) as usize) as *const u32);
        let mut cw1 =
            super::w_ldg_v4_u64(w_row0.add(8 * 2560 + ((wy << 7) as usize)) as *const u32);
        let mut csc = super::tc_ld_nc_u32(sc_row.add((wy << 2) as usize) as *const u32);
        let c1 = wy + 8;
        let nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((c1 << 7) as usize) as *const u32);
        let nw1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + ((c1 << 7) as usize)) as *const u32);
        let nsc = super::tc_ld_nc_u32(sc_row.add((c1 << 2) as usize) as *const u32);
        if wy < 4 && q == 0 {
            let b2 = ((wy + 16) << 7) as usize;
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(b2));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 2560 + b2));
            if wy == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(64));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(8 * 80 + 64));
            }
        }

        // Step 0 (`c128 = wy`)
        let g0_0 = wy << 2;
        let sfb4_lo_0 = if tok_live_lo {
            super::tc_lds_u32_s(tok_xs_lo_off + g0_0)
        } else {
            0x7F7F_7F7F
        };
        let sfb4_hi_0 = if has_hi && tok_live_hi {
            super::tc_lds_u32_s(tok_xs_hi_off + g0_0)
        } else {
            0x7F7F_7F7F
        };
        let ((mut d0, mut d1, mut d2, mut d3), (mut e0, mut e1, mut e2, mut e3)) =
            gdn_tc_m16n8k32_k128_step_dual(
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_lo_off + (g0_0 << 8),
                sfb4_lo_0,
                tok_live_lo,
                lane_x_hi_off + (g0_0 << 8),
                sfb4_hi_0,
                tok_live_hi,
                has_hi,
                q,
            );

        // Overlap Step 2 (`c2 = wy + 16`) global loads with Step 1 MMA!
        if wy < 4 {
            let c2 = wy + 16;
            cw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((c2 << 7) as usize) as *const u32);
            cw1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + ((c2 << 7) as usize)) as *const u32);
            csc = super::tc_ld_nc_u32(sc_row.add((c2 << 2) as usize) as *const u32);
        }

        // Step 1 (`c128 = wy + 8`)
        let g0_1 = c1 << 2;
        let sfb4_lo_1 = if tok_live_lo {
            super::tc_lds_u32_s(tok_xs_lo_off + g0_1)
        } else {
            0x7F7F_7F7F
        };
        let sfb4_hi_1 = if has_hi && tok_live_hi {
            super::tc_lds_u32_s(tok_xs_hi_off + g0_1)
        } else {
            0x7F7F_7F7F
        };
        ((d0, d1, d2, d3), (e0, e1, e2, e3)) = gdn_tc_m16n8k32_k128_step_dual(
            d0,
            d1,
            d2,
            d3,
            e0,
            e1,
            e2,
            e3,
            nw0,
            nw1,
            nsc,
            src_lane_hi,
            lane_x_lo_off + (g0_1 << 8),
            sfb4_lo_1,
            tok_live_lo,
            lane_x_hi_off + (g0_1 << 8),
            sfb4_hi_1,
            tok_live_hi,
            has_hi,
            q,
        );

        // Step 2 (`c128 = wy + 16`, warps 0..3)
        if wy < 4 {
            let g0_2 = (wy + 16) << 2;
            let sfb4_lo_2 = if tok_live_lo {
                super::tc_lds_u32_s(tok_xs_lo_off + g0_2)
            } else {
                0x7F7F_7F7F
            };
            let sfb4_hi_2 = if has_hi && tok_live_hi {
                super::tc_lds_u32_s(tok_xs_hi_off + g0_2)
            } else {
                0x7F7F_7F7F
            };
            ((d0, d1, d2, d3), (e0, e1, e2, e3)) = gdn_tc_m16n8k32_k128_step_dual(
                d0,
                d1,
                d2,
                d3,
                e0,
                e1,
                e2,
                e3,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_lo_off + (g0_2 << 8),
                sfb4_lo_2,
                tok_live_lo,
                lane_x_hi_off + (g0_2 << 8),
                sfb4_hi_2,
                tok_live_hi,
                has_hi,
                q,
            );
        }

        // Epilogue Pass 1: reduce & store `lo8` (`0..8`, pad-zeroing `n_row..8`).
        super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr) * 4, d0);
        super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr + 8) * 4, d2);
        super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr) * 4, d1);
        super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr + 8) * 4, d3);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let local_cx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let (ostride, to) =
            resolve_pre_out_ptr(&local_cx, l_u as usize, tp, 10240, 6144, 48, 48);
        if tid_u < 128 {
            let tok = tid_u >> 4;
            let r_loc = tid_u & 15;
            let val = if tok < nrow_u {
                let cell = ((tok << 4) + r_loc) * 4;
                ((super::tc_lds_f32_s(sh0_s + SH_RED_OFF + cell)
                    + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 512 + cell))
                    + (super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1024 + cell)
                        + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1536 + cell)))
                    + ((super::tc_lds_f32_s(she_s + SH_RED_OFF + cell)
                        + super::tc_lds_f32_s(she_s + SH_RED_OFF + 512 + cell))
                        + (super::tc_lds_f32_s(she_s + SH_RED_OFF + 1024 + cell)
                            + super::tc_lds_f32_s(she_s + SH_RED_OFF + 1536 + cell)))
            } else {
                0.0f32
            };
            *to.add((tok as usize) * ostride + (r0 + r_loc) as usize) = val;
        }

        // Epilogue Pass 2: reduce & store `hi8` (`8..prew_u`, preserving `VGDN_QKV_STRIDE` pad rule).
        if has_hi {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr) * 4, e0);
            super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr + 8) * 4, e2);
            super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr) * 4, e1);
            super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr + 8) * 4, e3);
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
        let n_hi_slots = (prew_u - 8) << 4;
        if tid_u < n_hi_slots {
            let tok_hi = tid_u >> 4;
            let tok = 8 + tok_hi;
            let r_loc = tid_u & 15;
            if tok < nrow_u {
                let cell = ((tok_hi << 4) + r_loc) * 4;
                let sum = ((super::tc_lds_f32_s(sh0_s + SH_RED_OFF + cell)
                    + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 512 + cell))
                    + (super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1024 + cell)
                        + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1536 + cell)))
                    + ((super::tc_lds_f32_s(she_s + SH_RED_OFF + cell)
                        + super::tc_lds_f32_s(she_s + SH_RED_OFF + 512 + cell))
                        + (super::tc_lds_f32_s(she_s + SH_RED_OFF + 1024 + cell)
                            + super::tc_lds_f32_s(she_s + SH_RED_OFF + 1536 + cell)));
                *to.add((tok as usize) * ostride + (r0 + r_loc) as usize) = sum;
            } else {
                let qkv_stride =
                    *((args_u + (super::fused::VGDN_QKV_STRIDE as u64) * 8) as *const u64) as usize;
                if !(tp == 0 && qkv_stride != 0) {
                    *to.add((tok as usize) * ostride + (r0 + r_loc) as usize) = 0.0f32;
                }
            }
        }

        if t + (FUSED_CTAS as u32) < 1024 {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
        t += FUSED_CTAS as u32;
    }

    // 3. Exact FP32-`x` SIMT `alpha` (48) + `beta` (48) mapped 1:1 onto 2-tile CTAs `272..368`
    //    (100% hidden under the 3rd tile of CTAs `0..272`; `wy == 0` -> `lo8`, `wy == 1` -> `hi8`).
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") prew_u,
        inout("+r") nrow_u,
        clobber("memory"),
    );
    if bx_u >= 272 && bx_u < 272 + 96 {
        let wy_ab = tid_u >> 5;
        let lane_ab = tid_u & 31;
        if wy_ab < 2 {
            let ab = bx_u - 272;
            let tp = if ab < 48 { 2u32 } else { 3u32 };
            let r_abs = if ab < 48 { ab } else { ab - 48 };
            let t_base = wy_ab << 3;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut a4 = 0.0f32;
            let mut a5 = 0.0f32;
            let mut a6 = 0.0f32;
            let mut a7 = 0.0f32;

            if t_base < nrow_u {
                let g_ab = (l_u - (l_u >> 2)) as usize;
                let wp = *((args_u + ((PB_W0 + (tp as usize) * 2) as u64) * 8) as *const u64)
                    as *const u64;
                let sp = *((args_u + ((PB_W0 + (tp as usize) * 2 + 1) as u64) * 8) as *const u64)
                    as *const u64;
                let w_row = (*wp.add(g_ab) as *const u8).add((r_abs as usize) * 2560);
                let sc_row = (*sp.add(g_ab) as *const u8).add((r_abs as usize) * 80);
                let x_base = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;
                let x_al16 = ((x_base as usize) & 15) == 0;
                let n_sub = if nrow_u - t_base > 8 {
                    8u32
                } else {
                    nrow_u - t_base
                };

                let mut g = lane_ab;
                while g < 80 {
                    ptx_asm!(
                        "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                        inout("+r") g,
                    );
                    let wv = super::w_ldg_v4_u64_l2ef(w_row.add((g as usize) * 32) as *const u32);
                    let scl = ue8m0_to_f32(*sc_row.add(g as usize));
                    macro_rules! ab_acc_u64 {
                        ($q64:expr, $koff:literal) => {{
                            let wlo = $q64 as u32;
                            let whi = ($q64 >> 32) as u32;
                            let (f0, f1) = super::cvt_e4m3x2_f32(wlo & 0xFFFF);
                            let (f2, f3) = super::cvt_e4m3x2_f32(wlo >> 16);
                            let (f4, f5) = super::cvt_e4m3x2_f32(whi & 0xFFFF);
                            let (f6, f7) = super::cvt_e4m3x2_f32(whi >> 16);
                            let k_el = (g as usize) * 32 + $koff;
                            macro_rules! ab_tok {
                                ($t:literal, $acc:ident) => {
                                    if ($t as u32) < n_sub {
                                        let xp =
                                            x_base.add(((t_base + $t) as usize) * 2560 + k_el);
                                        let (x0, x1, x2, x3, x4, x5, x6, x7) = if x_al16 {
                                            let (u0, u1, u2, u3) = super::tc_ld_l1el_v4_f32(xp);
                                            let (u4, u5, u6, u7) =
                                                super::tc_ld_l1el_v4_f32(xp.add(4));
                                            (u0, u1, u2, u3, u4, u5, u6, u7)
                                        } else {
                                            (
                                                *xp,
                                                *xp.add(1),
                                                *xp.add(2),
                                                *xp.add(3),
                                                *xp.add(4),
                                                *xp.add(5),
                                                *xp.add(6),
                                                *xp.add(7),
                                            )
                                        };
                                        let dot = ((f0 * x0 + f1 * x1) + (f2 * x2 + f3 * x3))
                                            + ((f4 * x4 + f5 * x5) + (f6 * x6 + f7 * x7));
                                        $acc = scl.mul_add(dot, $acc);
                                    }
                                };
                            }
                            ab_tok!(0, a0);
                            ab_tok!(1, a1);
                            ab_tok!(2, a2);
                            ab_tok!(3, a3);
                            if n_sub > 4 {
                                ab_tok!(4, a4);
                                ab_tok!(5, a5);
                                ab_tok!(6, a6);
                                ab_tok!(7, a7);
                            }
                        }};
                    }
                    ab_acc_u64!(wv.0, 0);
                    ab_acc_u64!(wv.1, 8);
                    ab_acc_u64!(wv.2, 16);
                    ab_acc_u64!(wv.3, 24);
                    g += 32;
                }
            }

            let mut v0 = warp::reduce_sum_f32(a0);
            let mut v1 = warp::reduce_sum_f32(a1);
            let mut v2 = warp::reduce_sum_f32(a2);
            let mut v3 = warp::reduce_sum_f32(a3);
            let mut v4 = warp::reduce_sum_f32(a4);
            let mut v5 = warp::reduce_sum_f32(a5);
            let mut v6 = warp::reduce_sum_f32(a6);
            let mut v7 = warp::reduce_sum_f32(a7);
            if lane_ab == 0 {
                let mut ep_args = args_u;
                let mut ep_l = l_u;
                let mut ep_prew = prew_u;
                let mut ep_nrow = nrow_u;
                let mut ep_tp = tp;
                let mut ep_r = r_abs;
                let mut ep_tb = t_base;
                ptx_asm!(
                    "",
                    inout("+l") ep_args,
                    inout("+r") ep_l,
                    inout("+r") ep_prew,
                    inout("+r") ep_nrow,
                    inout("+r") ep_tp,
                    inout("+r") ep_r,
                    inout("+r") ep_tb,
                    inout("+f") v0,
                    inout("+f") v1,
                    inout("+f") v2,
                    inout("+f") v3,
                    inout("+f") v4,
                    inout("+f") v5,
                    inout("+f") v6,
                    inout("+f") v7,
                    clobber("memory"),
                );
                let local_cx = Ctx {
                    bx: 0,
                    tid: 0,
                    dt: 0,
                    wt: 0,
                    args: ep_args,
                    aux: 0,
                };
                let (ostride, to) =
                    resolve_pre_out_ptr(&local_cx, ep_l as usize, ep_tp, 10240, 6144, 48, 48);
                macro_rules! ab_store {
                    ($t:literal, $val:ident) => {{
                        let tok = ep_tb + ($t as u32);
                        if tok < ep_prew {
                            store_pre_gdn_row(
                                &local_cx,
                                ep_l as usize,
                                tok as usize,
                                ep_nrow,
                                ep_tp as usize,
                                ep_r as usize,
                                ostride,
                                $val,
                                to,
                            );
                        }
                    }};
                }
                ab_store!(0, v0);
                ab_store!(1, v1);
                ab_store!(2, v2);
                ab_store!(3, v3);
                ab_store!(4, v4);
                ab_store!(5, v5);
                ab_store!(6, v6);
                ab_store!(7, v7);
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_pre_mxfp8_arm(
    args: u64,
    wt: u64,
    bx: u32,
    tid: u32,
    l: u32,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    expected_width: u32,
) {
    let mut args_u = args;
    let mut wt_u = wt;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut l_u = l;
    let mut ew_u = expected_width;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") wt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") ew_u,
        clobber("memory"),
    );
    let li = l_u as usize;
    let tbl = sh0.add(TBL) as *mut u32;
    if tid_u == 0 {
        let g = (l_u - (l_u >> 2)) as usize;
        let mut p = 0usize;
        while p < 4 {
            let wp_tbl = *((args_u + ((PB_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
            let sp_tbl = *((args_u + ((PB_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
            tbl_put(tbl, p * 2, *wp_tbl.add(g));
            tbl_put(tbl, p * 2 + 1, *sp_tbl.add(g));
            p += 1;
        }
    }
    ptx_asm!(
        "bar.sync 0, %0;",
        in("r") super::fused::FUSED_THREADS as u32,
        clobber("memory"),
    );

    let m0 = *((args_u + (PB_M0 as u64) * 8) as *const u64) as u32;
    let m1 = *((args_u + (PB_M1 as u64) * 8) as *const u64) as u32;
    let m2 = *((args_u + (PB_M2 as u64) * 8) as *const u64) as u32;
    let m3 = *((args_u + (PB_M3 as u64) * 8) as *const u64) as u32;
    let kk = *((args_u + (PB_K as u64) * 8) as *const u64) as u32;
    let prew = *((args_u + (PB_PREW as u64) * 8) as *const u64) as u32;
    let n_row = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
    let x_base = *((args_u + (PB_X as u64) * 8) as *const u64) as usize;
    let prew_eff = if ew_u != 0 && ew_u < prew { ew_u } else { prew };

    let groups = kk / 32;
    let low_or = *tbl.add(0)
        | *tbl.add(2)
        | *tbl.add(4)
        | *tbl.add(6)
        | *tbl.add(8)
        | *tbl.add(10)
        | *tbl.add(12)
        | *tbl.add(14);
    let aligned16 = (groups & 15) == 0 && (low_or & 15) == 0;
    let aligned32 = aligned16 && (low_or & 31) == 0;
    let xwide = (x_base % 16) == 0 && (kk & 3) == 0;
    let total = m0 + m1 + m2 + m3;
    let local_cx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: wt_u,
        args: args_u,
        aux: 0,
    };
    if prew_eff <= 8 {
        gdn_pre_wave3_mech_z::<true>(
            &local_cx,
            li,
            tbl as *const u32,
            0,
            total,
            m0,
            m1,
            m2,
            m3,
            kk,
            prew_eff,
            n_row,
            xwide,
            aligned16,
            aligned32,
        );
    } else if prew_eff <= 16
        && aligned32
        && kk == 2560
        && m0 == 10240
        && m1 == 6144
        && m2 == 48
        && m3 == 48
        && !super::fused::verify_simt_0ulp(args_u)
    {
        gdn_pre_batch16_tc(args_u, bx_u, tid_u, l_u, sh0, sh_ext0, prew_eff, n_row);
    } else {
        gdn_pre_wave3_mech_z::<false>(
            &local_cx,
            li,
            tbl as *const u32,
            0,
            total,
            m0,
            m1,
            m2,
            m3,
            kk,
            prew_eff,
            n_row,
            xwide,
            aligned16,
            aligned32,
        );
    }
}


/// Shared width-parameterized MXFP8 + NVFP4 prefill/verify implementation.
/// - `ALLOW_WIDE = false` statically DCEs Wide-`W` (`rows > 16`) TC code in `fused_verify` / `fused_batch_decode`.
/// - `STRICT_PREW = true` enforces `PB_PREW <= expected_width` (for `run_verify` negative tests);
///   `STRICT_PREW = false` (`run_pre_w_narrow`) accepts `PB_PREW == 16` with `n_row <= expected_width`
///   and clamps effective width to `min(PB_PREW, expected_width)` (`batch_decode_round` ABI #284).
#[inline(always)]
unsafe fn run_pre_impl<const ALLOW_WIDE: bool, const STRICT_PREW: bool>(
    cx: &Ctx,
    l: u32,
    expected_width: u32,
) {
    if (l & 3) == 3 {
        return;
    }
    // Keep 32-bit `l_loc` fenced and derive `g = l_loc - (l_loc >> 2)` locally per arm
    // so LLVM never hoists a 64-bit `g: usize` live across the MXFP8/NVFP4 dispatch
    // (eliminates the sole remaining 8 B spill in `fused_mixed` -> 256/256 0/0/0 B).
    let mut l_loc = l;
    ptx_asm!("", inout("+r") l_loc, clobber("memory"));

    let abwide = (cx.args % 16) == 0;
    let (v_nhead, v_m0) = blob_pair(cx, PB_NHEAD, abwide);
    let (v_m1, v_m2) = blob_pair(cx, PB_M1, abwide);
    let (v_m3, v_k) = blob_pair(cx, PB_M3, abwide);
    let prew = cx.a64(PB_PREW) as u32;
    let n_row = cx.a64(PB_NROW) as u32;
    let n_heads_chk = v_nhead as i32;
    let m0 = v_m0 as i32;
    let m1 = v_m1 as i32;
    let m2 = v_m2 as i32;
    let m3 = v_m3 as i32;
    let k = v_k as i32;

    const _: () = assert!(super::fused::ARG_STRIDE == 64 && PB == 43 * 64);
    const _: () = assert!(super::fused::P_QKV == 43);
    const _: () = assert!(
        (super::fused::PRE_W == 16 || super::fused::PRE_W == 2048)
            && PRE_W_MAX == 2048
            && PB_FLAGS == PB + 27
    );
    const _: () = assert!(super::fused::VERIFY_W == 8 && VERIFY_W_US == 8 && VERIFY_W_US % 4 == 0);
    const _: () = assert!(GDN_BANK_LEN_PRE == 36);
    const _: () =
        assert!((PB_W0 - PB) % 2 == 0 && (PB_O0 - PB) % 2 == 0 && (PB_NHEAD - PB) % 2 == 0);
    const _: () = assert!(WARPS_PER_CTA * 32 == super::fused::FUSED_THREADS as usize);
    const _: () = assert!(PRE_QKV_USED <= super::fused::ARG_STRIDE);
    const _: () = assert!(TBL + 12 * 2 <= MX_SH_BASE);
    const _: () = assert!(MX_SH_BASE + 2048 + 256 <= SH_F32);
    const _: () = assert!(MX_SH_BASE + 256 + 4096 <= SH_F32);
    const _: () = assert!(WIDE_NS * WIDE_STAGE_BYTES == 19_200 && WIDE_SMEM_WORDS == SH_F32);
    const _: () =
        assert!(SH_F32 <= super::fused::ARENA_WIRED_MAX && SH_F32 <= super::fused::SH_F32);

    let wt_mxfp8 = !cx.is_barrier_walk()
        && *((cx.wt + (((l_loc as usize) * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64)
            != 0;

    let width_ok = (expected_width == 0 && prew >= 1 && prew <= PRE_W_MAX)
        || (expected_width != 0
            && expected_width <= PRE_W_MAX
            && prew >= 1
            && (if STRICT_PREW {
                prew <= expected_width
            } else {
                prew <= PRE_W_MAX && n_row <= expected_width
            }));
    if !cx.is_barrier_walk()
        && ((l_loc - (l_loc >> 2)) as usize >= GDN_BANK_LEN_PRE
            || !width_ok
            || n_row == 0
            || n_row > prew
            || n_heads_chk <= 0
            || k <= 0
            || m0 <= 0
            || m1 <= 0
            || m2 <= 0
            || m3 <= 0
            || m2 != n_heads_chk
            || m3 != n_heads_chk
            || (wt_mxfp8 && (k & 31) != 0))
    {
        cuda_device::ptx_asm!("trap;");
    }
    if cx.is_barrier_walk() {
        cx.sync_n(super::fused::FUSED_THREADS as u32);
        return;
    }

    // Sever prologue validation loads (`m0..m3`, `k`, `prew`, `n_row`, `abwide`) and outer
    // `stage_enter` `(bx, tid)` GPRs from post-trap arm dispatch via fresh hardware S2R.
    let mut args_d = cx.args;
    let mut wt_d = cx.wt;
    let bx_d: u32;
    let tid_d: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_d,
        out("=r") tid_d,
        inout("+l") args_d,
        inout("+l") wt_d,
        inout("+r") l_loc,
        clobber("memory"),
    );

    let mxfp8_pre = wt_mxfp8 || {
        let mut l_chk = l_loc;
        ptx_asm!("", inout("+r") l_chk);
        let g_chk = (l_chk - (l_chk >> 2)) as usize;
        let m0_d = *((args_d + (PB_M0 as u64) * 8) as *const u64);
        let k_d = *((args_d + (PB_K as u64) * 8) as *const u64);
        let v_w0 = *((args_d + (PB_W0 as u64) * 8) as *const u64);
        let v_w0s = *((args_d + ((PB_W0 + 1) as u64) * 8) as *const u64);
        let w0 = *(v_w0 as *const u64).add(g_chk);
        let s0 = *(v_w0s as *const u64).add(g_chk);
        s0 > w0 && (s0 - w0) == m0_d * k_d
    };

    if mxfp8_pre {
        let use_wide_tc = ALLOW_WIDE
            && expected_width != super::fused::VERIFY_W
            && (*((args_d + (PB_PREW as u64) * 8) as *const u64) > 16
                || *((args_d + (PB_NROW as u64) * 8) as *const u64) > 16
                || (*((args_d + (PB_FLAGS as u64) * 8) as *const u64) & 1) != 0);
        if use_wide_tc {
            if *((args_d + (PB_CUR_E4M3 as u64) * 8) as *const u64) == 0
                || *((args_d + (PB_CUR_SC as u64) * 8) as *const u64) == 0
            {
                super::refuse_trap();
            }
            gdn_pre_wide_mxfp8_tc(args_d, bx_d, tid_d, l_loc, cx.sh_f32(0));
            ptx_asm!("", clobber("memory"));
            return;
        }
        gdn_pre_mxfp8_arm(
            args_d,
            wt_d,
            bx_d,
            tid_d,
            l_loc,
            cx.sh_f32(0),
            cx.sh_ext_f32(0),
            expected_width,
        );
        ptx_asm!("", clobber("memory"));
        return;
    }

    if !cx.is_barrier_walk() {
        super::refuse_trap();
    }
    ptx_asm!("", clobber("memory"));
}

/// Prefill / width-parameterized entry (`PRE_W = 16` or Wide-`W` via `PB_PREW`).
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_impl::<true, true>(cx, l, 0);
}

/// Narrow (`width <= 16`) twin for `verify_round` / `batch_decode_round` (`ALLOW_WIDE = false` DCEs Wide-`W` TC).
#[inline(always)]
pub unsafe fn run_pre_w_narrow(cx: &Ctx, l: u32, width: u32) {
    run_pre_impl::<false, false>(cx, l, width);
}

/// Dedicated `VERIFY_W = 8` entry for `verify_round` (`ALLOW_WIDE = false`).
#[inline(always)]
pub unsafe fn run_verify(cx: &Ctx, l: u32) {
    run_pre_impl::<false, true>(cx, l, super::fused::VERIFY_W);
}

/// Default MXFP8 `m16n8k32` (`QMMA.SF`) Tensor Core Verify Phase-1 core for `S7C-F3`:
/// - Bank 0 `SH[256..20736)`: pre-quantized E4M3 activations `[80][2][32] u32` (`20,480 B`) +
///   `SH[20736..21376)`: UE8M0 scales `[8][80] u8` (`640 B`), skipping rows `4..8` when `n_row_eff <= 4`.
/// - Bank 1 `SH_VERIFY_EXT[0..8192)`: disjoint `sh_red_01` (`[0..4096)`) & `sh_red_2` (`[4096..8192)`).
/// - Tiles `0` & `1` execute concurrently (`warps 0..3` & `4..7`, `5 x k128` `w_ldg_v4_u64` `LDG.256`),
///   consuming `preload` on `s = 0`; optional Tile `2` (`n_tiles == 3`) splits `20 x k128` across all 8 warps.
/// - `lcta == 0` (`n_tiles == 2` always) computes `3` alpha + `3` beta rows in exact FP32-`x` SIMT.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_s7c_f3_ver_tc_core(
    cx: &Ctx,
    l: u32,
    s7_ver_branch_base: u64,
    s7_ver_gen: u32,
    preload: GdnWave1Preload,
) {
    const SH_TC_X_OFF_B: u32 = 256;
    const SH_TC_XS_OFF_B: u32 = SH_TC_X_OFF_B + 80 * 256; // 20,736 B
    const SH_TC_TOTAL_B: u32 = SH_TC_XS_OFF_B + 8 * 80; // 21,376 B <= 24,576 B
    const _: () = assert!(
        SH_TC_TOTAL_B <= (super::fused::ARENA_W_GDN_MULTI.1 * 4) as u32
            && SH_TC_TOTAL_B <= (super::fused::SH_F32 * 4) as u32
            && 8192 <= (super::fused::SH_VERIFY_EXT_F32 * 4) as u32
            && 64 / 24 == 2
            && 64u32.div_ceil(23) == 3
    );

    let mut args_u = cx.args;
    let mut sh0_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut she_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8);
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut aux_lr_u = (cx.aux & 0xF) as u32;
    let mut branch_base_u = s7_ver_branch_base;
    let mut ver_gen_u = s7_ver_gen;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") sh0_s,
        inout("+r") she_s,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") aux_lr_u,
        inout("+l") branch_base_u,
        inout("+r") ver_gen_u,
        clobber("memory"),
    );

    let (_, _, h_qk, lcta_init, grp_ctas) = s7_f3_map_cta(bx_u);
    let lt_s = (lcta_init * 64) / grp_ctas;
    let lt_e = ((lcta_init + 1) * 64) / grp_ctas;
    let n_tiles = lt_e - lt_s; // 2 or 3

    // Compute `nr_init` once and park header (`l`, `ver_gen`, `grp_ctr`, `args`, `branch_base`,
    // `nr_init`) in SMEM `[16..52)` (disjoint from `[56..80)` `aux/dt/wt` & `SH_TC_X_OFF_B = 256`)
    // so `nr`/`x_base`/`prew`/`aux`/`dt`/`wt`/`bx`/`tid`/`lcta` NEVER span DEPTH=2 TC MMA.
    {
        let n_row = *((args_u + (PB_NROW as u64) * 8) as *const u64) as u32;
        let nr_init = if aux_lr_u > 0 && aux_lr_u < n_row {
            aux_lr_u
        } else {
            n_row
        };
        if tid_u == 0 {
            let grp_ctr = branch_base_u + 1024 + (h_qk as u64) * 128;
            gdn_sh_st_u32(sh0_s + 16, l_u);
            gdn_sh_st_u32(sh0_s + 20, ver_gen_u);
            gdn_sh_st_u32(sh0_s + 24, grp_ctr as u32);
            gdn_sh_st_u32(sh0_s + 28, (grp_ctr >> 32) as u32);
            gdn_sh_st_u32(sh0_s + 32, args_u as u32);
            gdn_sh_st_u32(sh0_s + 36, (args_u >> 32) as u32);
            gdn_sh_st_u32(sh0_s + 40, branch_base_u as u32);
            gdn_sh_st_u32(sh0_s + 44, (branch_base_u >> 32) as u32);
            gdn_sh_st_u32(sh0_s + 48, nr_init);
        }
        // Overlap Tiles 0 & 1 chunks `s = 1..4` (`34.8 MB` GDDR7 -> L2) + UE8M0 scales
        // (and `s = 0` when `preload.valid == 0`) with `tc_stage_x_e4m3_groups`!
        if (tid_u & 3) == 0 {
            let wy_p = tid_u >> 5;
            let rr_p = (tid_u & 31) >> 2;
            let t_half_p = wy_p >> 2;
            let sub_w_p = wy_p & 3;
            let (tp_p, r0_p) = s7c_f3_resolve_tile(h_qk, lt_s + t_half_p);
            let wp_p = *((args_u + ((PB_W0 + (tp_p as usize) * 2) as u64) * 8) as *const u64)
                as *const u64;
            let g_p = (l_u - (l_u >> 2)) as usize;
            let tw_p = *wp_p.add(g_p) as *const u8;
            let p0 = tw_p.add(((r0_p + rr_p) * 2560 + (sub_w_p << 7)) as usize);
            if preload.valid == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p0);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(512));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 512));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(1024));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 1024));
                let sl_p = (sub_w_p << 3) | rr_p;
                if sl_p <= 10 {
                    let sp_p = *((args_u + ((PB_W0 + (tp_p as usize) * 2 + 1) as u64) * 8)
                        as *const u64) as *const u64;
                    let tsc_p = *sp_p.add(g_p) as *const u8;
                    let sc_off = if sl_p < 10 { sl_p << 7 } else { 1276u32 };
                    ptx_asm!(
                        "prefetch.global.L2 [%0];",
                        in("l") tsc_p.add((r0_p * 80 + sc_off) as usize),
                    );
                }
            }
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(1536));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 1536));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(2048));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 2048));
        }
        let sh_x_s = sh0_s + SH_TC_X_OFF_B;
        let sh_xs_s_st = sh0_s + SH_TC_XS_OFF_B;
        let x_base_st = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;
        super::tc_stage_x_e4m3_groups::<80>(
            x_base_st, 2560, 0, nr_init, sh_x_s, sh_xs_s_st, tid_u,
        );
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    let sh_x_s = sh0_s + SH_TC_X_OFF_B;
    let sh_xs_s = sh0_s + SH_TC_XS_OFF_B;
    let g_layer = (l_u - (l_u >> 2)) as usize;
    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let tok_live = rr < gdn_sh_ld_vol_u32(sh0_s + 48);
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
    let lane_x_off = sh_x_s + (lane << 2);
    let tok_xs_off = sh_xs_s + rr * 80;

    // ---- Tiles 0 & 1 concurrently (DEPTH=2 double-buffered + 2x L2 prefetch, 0 inter-tile bar!) ----
    let (t2_w0, t2_w1, t2_sc) = {
        let t_half = wy >> 2;
        let sub_w = wy & 3;
        let (tp, r0) = s7c_f3_resolve_tile(h_qk, lt_s + t_half);
        let wp = *((args_u + ((PB_W0 + (tp as usize) * 2) as u64) * 8) as *const u64) as *const u64;
        let sp =
            *((args_u + ((PB_W0 + (tp as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
        let tw = *wp.add(g_layer) as *const u8;
        let tsc = *sp.add(g_layer) as *const u8;
        let w_row0 = tw.add(((r0 + rr) * 2560 + (q << 5)) as usize);
        let sc_row = tsc.add(((r0 + sfa_lo) * 80) as usize);

        let (mut cw0, mut cw1, mut csc) = if preload.valid != 0 {
            (preload.w0a, preload.w0b, preload.sc0)
        } else {
            let k_b = (sub_w << 7) as usize;
            (
                super::w_ldg_v4_u64_l2ef(w_row0.add(k_b) as *const u32),
                super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + k_b) as *const u32),
                super::tc_ld_nc_u32(sc_row.add((sub_w << 2) as usize) as *const u32),
            )
        };
        let s1_c = 4 + sub_w;
        let s1_b = (s1_c << 7) as usize;
        let mut nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(s1_b) as *const u32);
        let mut nw1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + s1_b) as *const u32);
        let mut nsc = super::tc_ld_nc_u32(sc_row.add((s1_c << 2) as usize) as *const u32);

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut s = 0u32;
        while s < 5 {
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") s,
            );
            let c128 = (s << 2) + sub_w;
            let g0 = c128 << 2;
            let sfb4 = if tok_live {
                super::tc_lds_u32_s(tok_xs_off + g0)
            } else {
                0x7F7F_7F7F
            };
            (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                d0,
                d1,
                d2,
                d3,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_off + (g0 << 8),
                sfb4,
                tok_live,
                q,
            );
            cw0 = nw0;
            cw1 = nw1;
            csc = nsc;
            if s + 2 < 5 {
                let n_c128 = ((s + 2) << 2) + sub_w;
                let nk_b = (n_c128 << 7) as usize;
                nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add(nk_b) as *const u32);
                nw1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + nk_b) as *const u32);
                nsc = super::tc_ld_nc_u32(sc_row.add((n_c128 << 2) as usize) as *const u32);
                if (s == 0 || s == 1) && n_tiles == 3 && q == 0 {
                    // Advance Tile-2 lookahead (`s == 0` Step-0 + scales, `s == 1` Step-1 + Step-2)
                    // with zero live GPRs across MMA and zero duplicate Tiles 0/1 prefetches.
                    let (tp2, r0_2) = s7c_f3_resolve_tile(h_qk, lt_s + 2);
                    let wp2 = *((args_u + ((PB_W0 + (tp2 as usize) * 2) as u64) * 8) as *const u64)
                        as *const u64;
                    let tw2 = *wp2.add(g_layer) as *const u8;
                    let p2 = tw2.add(((r0_2 + rr) * 2560 + (wy << 7)) as usize);
                    if s == 0 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2);
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(8 * 2560));
                        let sl2 = (wy << 3) | rr;
                        if sl2 <= 10 {
                            let sp2 = *((args_u + ((PB_W0 + (tp2 as usize) * 2 + 1) as u64) * 8)
                                as *const u64) as *const u64;
                            let tsc2 = *sp2.add(g_layer) as *const u8;
                            let sc_off = if sl2 < 10 { sl2 << 7 } else { 1276u32 };
                            ptx_asm!(
                                "prefetch.global.L2 [%0];",
                                in("l") tsc2.add((r0_2 * 80 + sc_off) as usize),
                            );
                        }
                    } else {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(1024));
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(8 * 2560 + 1024));
                        if wy < 4 {
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(2048));
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(8 * 2560 + 2048));
                        }
                    }
                }
            } else if s == 3 && n_tiles == 3 {
                // Pre-load Tile 2 opening chunk (`c128 = wy`) overlapping `s = 4` MMA!
                let (tp2, r0_2) = s7c_f3_resolve_tile(h_qk, lt_s + 2);
                let wp2 = *((args_u + ((PB_W0 + (tp2 as usize) * 2) as u64) * 8) as *const u64)
                    as *const u64;
                let sp2 = *((args_u + ((PB_W0 + (tp2 as usize) * 2 + 1) as u64) * 8) as *const u64)
                    as *const u64;
                let tw2 = *wp2.add(g_layer) as *const u8;
                let tsc2 = *sp2.add(g_layer) as *const u8;
                let p2 = tw2.add(((r0_2 + rr) * 2560 + (q << 5) + (wy << 7)) as usize);
                nw0 = super::w_ldg_v4_u64_l2ef(p2 as *const u32);
                nw1 = super::w_ldg_v4_u64_l2ef(p2.add(8 * 2560) as *const u32);
                nsc = super::tc_ld_nc_u32(
                    tsc2.add(((r0_2 + sfa_lo) * 80 + (wy << 2)) as usize) as *const u32,
                );
            }
            s += 1;
        }

        // Write `(d0..d3)` to Bank 1 `sh_red_01[wy][tok][r_loc]` (`0`-conflict LDS reduction).
        let nr_st = gdn_sh_ld_vol_u32(sh0_s + 48);
        let c0 = q << 1;
        let red_w = she_s + (wy << 9);
        if c0 < nr_st {
            super::tc_sts_f32_s(red_w + ((c0 << 4) + rr) * 4, d0);
            super::tc_sts_f32_s(red_w + ((c0 << 4) + rr + 8) * 4, d2);
        }
        if c0 + 1 < nr_st {
            super::tc_sts_f32_s(red_w + (((c0 + 1) << 4) + rr) * 4, d1);
            super::tc_sts_f32_s(red_w + (((c0 + 1) << 4) + rr + 8) * 4, d3);
        }
        (cw0, cw1, csc)
    };

    // ---- Optional Tile 2 (`n_tiles == 3`, CTA-uniform; disjoint `she_s + 4096`, DEPTH=2!) ----
    if n_tiles == 3 {
        let (tp, r0) = s7c_f3_resolve_tile(h_qk, lt_s + 2);
        let wp = *((args_u + ((PB_W0 + (tp as usize) * 2) as u64) * 8) as *const u64) as *const u64;
        let sp =
            *((args_u + ((PB_W0 + (tp as usize) * 2 + 1) as u64) * 8) as *const u64) as *const u64;
        let tw = *wp.add(g_layer) as *const u8;
        let tsc = *sp.add(g_layer) as *const u8;
        let w_row0 = tw.add(((r0 + rr) * 2560 + (q << 5)) as usize);
        let sc_row = tsc.add(((r0 + sfa_lo) * 80) as usize);

        let mut cw0 = t2_w0;
        let mut cw1 = t2_w1;
        let mut csc = t2_sc;
        let c1 = wy + 8;
        let nw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((c1 << 7) as usize) as *const u32);
        let nw1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + ((c1 << 7) as usize)) as *const u32);
        let nsc = super::tc_ld_nc_u32(sc_row.add((c1 << 2) as usize) as *const u32);

        // Step 0 (`c128 = wy`, already in `cw0/cw1/csc`)
        let g0_0 = wy << 2;
        let sfb4_0 = if tok_live {
            super::tc_lds_u32_s(tok_xs_off + g0_0)
        } else {
            0x7F7F_7F7F
        };
        let (mut d0, mut d1, mut d2, mut d3) = super::tc_m16n8k32_k128_step(
            0.0f32,
            0.0f32,
            0.0f32,
            0.0f32,
            cw0,
            cw1,
            csc,
            src_lane_hi,
            lane_x_off + (g0_0 << 8),
            sfb4_0,
            tok_live,
            q,
        );
        // Load Step 2 (`c128 = wy + 16`, warps 0..3) overlapping Step 1!
        if wy < 4 {
            let c2 = wy + 16;
            cw0 = super::w_ldg_v4_u64_l2ef(w_row0.add((c2 << 7) as usize) as *const u32);
            cw1 = super::w_ldg_v4_u64_l2ef(w_row0.add(8 * 2560 + ((c2 << 7) as usize)) as *const u32);
            csc = super::tc_ld_nc_u32(sc_row.add((c2 << 2) as usize) as *const u32);
        }
        // Step 1 (`c128 = wy + 8`)
        let g0_1 = c1 << 2;
        let sfb4_1 = if tok_live {
            super::tc_lds_u32_s(tok_xs_off + g0_1)
        } else {
            0x7F7F_7F7F
        };
        (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
            d0,
            d1,
            d2,
            d3,
            nw0,
            nw1,
            nsc,
            src_lane_hi,
            lane_x_off + (g0_1 << 8),
            sfb4_1,
            tok_live,
            q,
        );
        // Step 2 (`c128 = wy + 16`, warps 0..3)
        if wy < 4 {
            let g0_2 = (wy + 16) << 2;
            let sfb4_2 = if tok_live {
                super::tc_lds_u32_s(tok_xs_off + g0_2)
            } else {
                0x7F7F_7F7F
            };
            (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                d0,
                d1,
                d2,
                d3,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_off + (g0_2 << 8),
                sfb4_2,
                tok_live,
                q,
            );
        }
        let nr_st2 = gdn_sh_ld_vol_u32(sh0_s + 48);
        let c0 = q << 1;
        let red_w2 = she_s + 4096 + (wy << 9);
        if c0 < nr_st2 {
            super::tc_sts_f32_s(red_w2 + ((c0 << 4) + rr) * 4, d0);
            super::tc_sts_f32_s(red_w2 + ((c0 << 4) + rr + 8) * 4, d2);
        }
        if c0 + 1 < nr_st2 {
            super::tc_sts_f32_s(red_w2 + (((c0 + 1) << 4) + rr) * 4, d1);
            super::tc_sts_f32_s(red_w2 + (((c0 + 1) << 4) + rr + 8) * 4, d3);
        }
    }

    // ---- Spread all 6 exact FP32-`x` SIMT `alpha+beta` rows strictly across `n_tiles == 2` CTAs ----
    // (`grp_ctas == 24`: 1 row each on `lcta in {0,3,6,9,12,15}` `wy == 0`;
    //  `grp_ctas == 23`: 2 rows on `lcta == 0` `wy in 0..2`, 1 row each on `lcta in {4,9,13,18}` `wy == 0`)
    // so `alpha+beta` hides 100% under peer `n_tiles == 3` CTAs before `grp_ctr[h_qk]`!
    {
        const _: () = assert!(
            FUSED_CTAS == 376
                && (1 * 64) / 24 - (0 * 64) / 24 == 2
                && (4 * 64) / 24 - (3 * 64) / 24 == 2
                && (7 * 64) / 24 - (6 * 64) / 24 == 2
                && (10 * 64) / 24 - (9 * 64) / 24 == 2
                && (13 * 64) / 24 - (12 * 64) / 24 == 2
                && (16 * 64) / 24 - (15 * 64) / 24 == 2
                && (1 * 64) / 23 - (0 * 64) / 23 == 2
                && (5 * 64) / 23 - (4 * 64) / 23 == 2
                && (10 * 64) / 23 - (9 * 64) / 23 == 2
                && (14 * 64) / 23 - (13 * 64) / 23 == 2
                && (19 * 64) / 23 - (18 * 64) / 23 == 2
        );
        let bx_ab: u32;
        ptx_asm!("mov.u32 %0, %%ctaid.x;", out("=r") bx_ab);
        let (_, _, h_qk_ab, lcta_ab, grp_ctas_ab) = s7_f3_map_cta(bx_ab);
        let ab_idx: u32 = if grp_ctas_ab == 24 {
            if wy == 0 && lcta_ab <= 15 && (lcta_ab % 3) == 0 {
                lcta_ab / 3
            } else {
                6u32
            }
        } else if grp_ctas_ab == 23 {
            if lcta_ab == 0 && wy < 2 {
                wy
            } else if wy == 0 && lcta_ab == 4 {
                2u32
            } else if wy == 0 && lcta_ab == 9 {
                3u32
            } else if wy == 0 && lcta_ab == 13 {
                4u32
            } else if wy == 0 && lcta_ab == 18 {
                5u32
            } else {
                6u32
            }
        } else if lcta_ab == 0 && wy < 6 {
            wy
        } else {
            6u32
        };
        if ab_idx < 6 {
            let nr_ab = gdn_sh_ld_vol_u32(sh0_s + 48);
            let prew_ab = *((args_u + (PB_PREW as u64) * 8) as *const u64) as u32;
            let x_base = *((args_u + (PB_X as u64) * 8) as *const u64) as *const f32;
            let tp = if ab_idx < 3 { 2u32 } else { 3u32 };
            let r_abs = h_qk_ab * 3 + if ab_idx < 3 { ab_idx } else { ab_idx - 3 };
            let wp =
                *((args_u + ((PB_W0 + (tp as usize) * 2) as u64) * 8) as *const u64) as *const u64;
            let sp = *((args_u + ((PB_W0 + (tp as usize) * 2 + 1) as u64) * 8) as *const u64)
                as *const u64;
            let w_row = (*wp.add(g_layer) as *const u8).add((r_abs as usize) * 2560);
            let sc_row = (*sp.add(g_layer) as *const u8).add((r_abs as usize) * 80);

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut a4 = 0.0f32;
            let mut a5 = 0.0f32;
            let mut a6 = 0.0f32;
            let mut a7 = 0.0f32;
            let mut g = lane;
            while g < 80 {
                ptx_asm!(
                    "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                    inout("+r") g,
                );
                let wv = super::w_ldg_v4_u64_l2ef(w_row.add((g as usize) * 32) as *const u32);
                let scl = ue8m0_to_f32(*sc_row.add(g as usize));
                macro_rules! ab_acc_u64 {
                    ($q64:expr, $koff:literal) => {{
                        let wlo = $q64 as u32;
                        let whi = ($q64 >> 32) as u32;
                        let (f0, f1) = super::cvt_e4m3x2_f32(wlo & 0xFFFF);
                        let (f2, f3) = super::cvt_e4m3x2_f32(wlo >> 16);
                        let (f4, f5) = super::cvt_e4m3x2_f32(whi & 0xFFFF);
                        let (f6, f7) = super::cvt_e4m3x2_f32(whi >> 16);
                        let k_el = (g as usize) * 32 + $koff;
                        let x_al16 = ((x_base as usize) & 15) == 0;
                        macro_rules! ab_tok {
                            ($t:literal, $acc:ident) => {
                                if ($t as u32) < nr_ab {
                                    let xp = x_base.add(($t as usize) * 2560 + k_el);
                                    let (x0, x1, x2, x3, x4, x5, x6, x7) = if x_al16 {
                                        let (a0, a1, a2, a3) = super::tc_ld_l1el_v4_f32(xp);
                                        let (a4, a5, a6, a7) = super::tc_ld_l1el_v4_f32(xp.add(4));
                                        (a0, a1, a2, a3, a4, a5, a6, a7)
                                    } else {
                                        (
                                            *xp,
                                            *xp.add(1),
                                            *xp.add(2),
                                            *xp.add(3),
                                            *xp.add(4),
                                            *xp.add(5),
                                            *xp.add(6),
                                            *xp.add(7),
                                        )
                                    };
                                    let dot = ((f0 * x0 + f1 * x1) + (f2 * x2 + f3 * x3))
                                        + ((f4 * x4 + f5 * x5) + (f6 * x6 + f7 * x7));
                                    $acc = scl.mul_add(dot, $acc);
                                }
                            };
                        }
                        ab_tok!(0, a0);
                        ab_tok!(1, a1);
                        ab_tok!(2, a2);
                        ab_tok!(3, a3);
                        if nr_ab > 4 {
                            ab_tok!(4, a4);
                            ab_tok!(5, a5);
                            ab_tok!(6, a6);
                            ab_tok!(7, a7);
                        }
                    }};
                }
                ab_acc_u64!(wv.0, 0);
                ab_acc_u64!(wv.1, 8);
                ab_acc_u64!(wv.2, 16);
                ab_acc_u64!(wv.3, 24);
                g += 32;
            }

            let local_cx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let (ostride, to) =
                resolve_pre_out_ptr(&local_cx, l_u as usize, tp, 10240, 6144, 48, 48);
            macro_rules! ab_store {
                ($t:literal, $acc:ident) => {{
                    let v = warp::reduce_sum_f32($acc);
                    if lane == 0 && ($t as u32) < prew_ab {
                        store_pre_gdn_row(
                            &local_cx,
                            l_u as usize,
                            $t,
                            nr_ab,
                            tp as usize,
                            r_abs as usize,
                            ostride,
                            v,
                            to,
                        );
                    }
                }};
            }
            ab_store!(0, a0);
            ab_store!(1, a1);
            ab_store!(2, a2);
            ab_store!(3, a3);
            ab_store!(4, a4);
            ab_store!(5, a5);
            ab_store!(6, a6);
            ab_store!(7, a7);
        }
    }

    // Single closing reduction barrier for ALL tiles + opaque lifetime fence before 16x coalesced stores.
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let bx_e: u32;
    let tid_e: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_e,
        out("=r") tid_e,
        inout("+l") args_u,
        inout("+r") sh0_s,
        inout("+r") she_s,
        inout("+r") l_u,
        clobber("memory"),
    );

    let nr_e = gdn_sh_ld_vol_u32(sh0_s + 48);
    let (_, _, h_qk_e, lcta_e, grp_ctas_e) = s7_f3_map_cta(bx_e);
    let lt_s_e = (lcta_e * 64) / grp_ctas_e;
    let lt_e_e = ((lcta_e + 1) * 64) / grp_ctas_e;
    let n_tiles_e = lt_e_e - lt_s_e;

    // 16x coalesced Tiles 0 & 1 store (`t_idx = tid >> 7`, `tok = (tid >> 4) & 7`, `r_loc = tid & 15`).
    {
        let t_idx = tid_e >> 7;
        let tok = (tid_e >> 4) & 7;
        let r_loc = tid_e & 15;
        if tok < nr_e {
            let w_base = t_idx << 2;
            let cell = ((tok << 4) + r_loc) * 4;
            let mut sum = super::tc_lds_f32_s(she_s + (w_base << 9) + cell);
            sum += super::tc_lds_f32_s(she_s + ((w_base + 1) << 9) + cell);
            sum += super::tc_lds_f32_s(she_s + ((w_base + 2) << 9) + cell);
            sum += super::tc_lds_f32_s(she_s + ((w_base + 3) << 9) + cell);
            let (tp, r0) = s7c_f3_resolve_tile(h_qk_e, lt_s_e + t_idx);
            let local_cx = Ctx {
                bx: 0,
                tid: 0,
                dt: 0,
                wt: 0,
                args: args_u,
                aux: 0,
            };
            let (ostride, to) = resolve_pre_out_ptr(&local_cx, l_u as usize, tp, 10240, 6144, 48, 48);
            super::st_cg_f32(to.add((tok as usize) * ostride + (r0 + r_loc) as usize), sum);
        }
    }
    // 16x coalesced Tile 2 store (`tok = tid >> 4`, `r_loc = tid & 15`).
    if n_tiles_e == 3 && tid_e < (nr_e << 4) {
        let tok = tid_e >> 4;
        let r_loc = tid_e & 15;
        let base2 = she_s + 4096 + ((tok << 4) + r_loc) * 4;
        let mut sum = super::tc_lds_f32_s(base2);
        sum += super::tc_lds_f32_s(base2 + 512);
        sum += super::tc_lds_f32_s(base2 + 1024);
        sum += super::tc_lds_f32_s(base2 + 1536);
        sum += super::tc_lds_f32_s(base2 + 2048);
        sum += super::tc_lds_f32_s(base2 + 2560);
        sum += super::tc_lds_f32_s(base2 + 3072);
        sum += super::tc_lds_f32_s(base2 + 3584);
        let (tp, r0) = s7c_f3_resolve_tile(h_qk_e, lt_s_e + 2);
        let local_cx = Ctx {
            bx: 0,
            tid: 0,
            dt: 0,
            wt: 0,
            args: args_u,
            aux: 0,
        };
        let (ostride, to) = resolve_pre_out_ptr(&local_cx, l_u as usize, tp, 10240, 6144, 48, 48);
        super::st_cg_f32(to.add((tok as usize) * ostride + (r0 + r_loc) as usize), sum);
    }

    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if tid_e == 0 {
        let grp_ctr_u = (gdn_sh_ld_vol_u32(sh0_s + 24) as u64)
            | ((gdn_sh_ld_vol_u32(sh0_s + 28) as u64) << 32);
        ptx_asm!(
            "red.release.gpu.global.add.u32 [%0], 1;",
            in("l") grp_ctr_u as *mut u32,
            clobber("memory"),
        );
    }
}

/// Stage-7C/7D `S7C-F3` locked Verify entrypoint (`4 -> 1` bar x `36` GDN layers + Stage-7D
/// `HC_ATTN -> GDN` Wave-0 preload) called by `fused.rs::verify_round`:
/// orchestrates Phase 1 (`gdn_multi` `QMMA.SF` TC default or `AKS_VERIFY_SIMT_0ULP=1` SIMT
/// fallback + `preload` consumption, `0/0/0 B` spill) ->
/// `ver_gdn_grp_ctr[h_qk]` (`+1024`) -> Phase 2 (`gdn_step::run_s7c_f3_conv_step_verify_group`) ->
/// `ver_gdn_half_ctr[h_half]` (`+3072`) -> Phase 3 (`out_proj::run_s7c_half_verify8`) ->
/// `ver_op_pair_ctr[lx]` (`+4096`) with opaque `ptx_asm!` lifetime fences between all 3 phases.
#[inline(always)]
pub(crate) unsafe fn run_s7c_f3_gdn_verify(
    cx: &Ctx,
    l: u32,
    s7_ver_branch_base: u64,
    s7_ver_gen: u32,
    preload: GdnWave1Preload,
) {
    if (l & 3) == 3 || cx.is_barrier_walk() || s7_ver_branch_base == 0 || cx.bx >= FUSED_CTAS {
        return;
    }
    // Validate MXFP8 32B-aligned Verify shape (`K=2560`, `10240/6144/48/48`, `1..=8` rows).
    if cx.bx == 0 && cx.tid == 0 {
        let g_chk = (l - (l >> 2)) as usize;
        let kk = *((cx.args + (PB_K as u64) * 8) as *const u64) as u32;
        let m0 = *((cx.args + (PB_M0 as u64) * 8) as *const u64) as u32;
        let m1 = *((cx.args + (PB_M1 as u64) * 8) as *const u64) as u32;
        let m2 = *((cx.args + (PB_M2 as u64) * 8) as *const u64) as u32;
        let m3 = *((cx.args + (PB_M3 as u64) * 8) as *const u64) as u32;
        let prew = *((cx.args + (PB_PREW as u64) * 8) as *const u64) as u32;
        let n_row = *((cx.args + (PB_NROW as u64) * 8) as *const u64) as u32;
        if g_chk >= GDN_BANK_LEN_PRE
            || kk != 2560
            || m0 != 10240
            || m1 != 6144
            || m2 != 48
            || m3 != 48
            || prew == 0
            || prew > super::fused::VERIFY_W
            || n_row == 0
            || n_row > prew
        {
            super::refuse_trap();
        }
        let mut low_or = 0u64;
        let mut p = 0usize;
        while p < 4 {
            let wp_tbl = *((cx.args + ((PB_W0 + p * 2) as u64) * 8) as *const u64) as *const u64;
            let sp_tbl =
                *((cx.args + ((PB_W0 + p * 2 + 1) as u64) * 8) as *const u64) as *const u64;
            if wp_tbl.is_null() || sp_tbl.is_null() {
                super::refuse_trap();
            }
            let wv = *wp_tbl.add(g_chk);
            let sv = *sp_tbl.add(g_chk);
            if wv == 0 || sv == 0 {
                super::refuse_trap();
            }
            low_or |= wv | sv;
            p += 1;
        }
        if (low_or & 31) != 0 {
            super::refuse_trap();
        }
    }

    // Park `aux`/`dt`/`wt` in disjoint SMEM header `[56..80)` (`< MX_SH_BASE*4 == 256 B`)
    // so ZERO outer `Ctx` GPRs (`aux`, `dt`, `wt`, `args`, `l`, `bx`, `tid`) span Phase 1!
    const _: () = assert!(80 <= MX_SH_BASE * 4);
    if cx.tid == 0 {
        let sh_s_pre = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        gdn_sh_st_u32(sh_s_pre + 56, cx.aux as u32);
        gdn_sh_st_u32(sh_s_pre + 60, (cx.aux >> 32) as u32);
        gdn_sh_st_u32(sh_s_pre + 64, cx.dt as u32);
        gdn_sh_st_u32(sh_s_pre + 68, (cx.dt >> 32) as u32);
        gdn_sh_st_u32(sh_s_pre + 72, cx.wt as u32);
        gdn_sh_st_u32(sh_s_pre + 76, (cx.wt >> 32) as u32);
    }

    if super::fused::verify_simt_0ulp(cx.args) {
        gdn_pre_ver_mxfp8_2560_core::<true>(
            cx.args,
            cx.sh_f32(0),
            cx.bx as u32,
            cx.tid as u32,
            l,
            0,
            0,
            s7_ver_branch_base,
            s7_ver_gen,
            preload,
        );
    } else {
        super::fused::stimer_mark(cx.dt, cx.wt, cx.args, 254);
        gdn_s7c_f3_ver_tc_core(cx, l, s7_ver_branch_base, s7_ver_gen, preload);
    }

    // Reload ALL post-Phase-1 context (`l`, `ver_gen`, `args`, `branch_base`, `aux`, `dt`, `wt`)
    // via non-hoistable `gdn_sh_ld_vol_u32` + S2R (`bx`, `tid`) so ZERO registers span Phase 1.
    let sh_s_post = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut dt_u = (gdn_sh_ld_vol_u32(sh_s_post + 64) as u64)
        | ((gdn_sh_ld_vol_u32(sh_s_post + 68) as u64) << 32);
    let mut wt_u = (gdn_sh_ld_vol_u32(sh_s_post + 72) as u64)
        | ((gdn_sh_ld_vol_u32(sh_s_post + 76) as u64) << 32);
    let mut args_u = (gdn_sh_ld_vol_u32(sh_s_post + 32) as u64)
        | ((gdn_sh_ld_vol_u32(sh_s_post + 36) as u64) << 32);
    let mut aux_u = (gdn_sh_ld_vol_u32(sh_s_post + 56) as u64)
        | ((gdn_sh_ld_vol_u32(sh_s_post + 60) as u64) << 32);
    let mut ctr_u = (gdn_sh_ld_vol_u32(sh_s_post + 40) as u64)
        | ((gdn_sh_ld_vol_u32(sh_s_post + 44) as u64) << 32);
    let mut l_u = gdn_sh_ld_vol_u32(sh_s_post + 16);
    let mut gen_u = gdn_sh_ld_vol_u32(sh_s_post + 20);
    let mut bx_u: u32;
    let mut tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+l") aux_u,
        inout("+l") ctr_u,
        inout("+r") l_u,
        inout("+r") gen_u,
        clobber("memory"),
    );
    super::fused::stimer_mark(dt_u, wt_u, args_u, 13);

    const S7C_GDN_SH_DT_OFF_B: u32 = 24400;
    const _: () = assert!(
        S7C_GDN_SH_DT_OFF_B % 8 == 0
            && (S7C_GDN_SH_DT_OFF_B as usize) + 8 <= super::fused::ARENA_WIRED_MAX * 4
            && S7C_GDN_SH_DT_OFF_B >= 4368 * 4
            && S7C_GDN_SH_DT_OFF_B >= 16468
    );
    if tid_u == 0 {
        let sh_s_dt = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        gdn_sh_st_u32(sh_s_dt + S7C_GDN_SH_DT_OFF_B, dt_u as u32);
        gdn_sh_st_u32(sh_s_dt + S7C_GDN_SH_DT_OFF_B + 4, (dt_u >> 32) as u32);
    }

    {
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: 0,
            wt: wt_u,
            args: args_u,
            aux: aux_u,
        };
        let (h_half, _lx, h_qk, lcta, grp_ctas) = s7_f3_map_cta(bx_u);
        let g_layer = l_u - (l_u >> 2);
        let gen_gdn = gen_u.wrapping_sub(1).wrapping_mul(36).wrapping_add(g_layer + 1);
        let grp_ctr = (ctr_u + 1024 + (h_qk as u64) * 128) as *const u32;
        let half_ctr = (ctr_u + 3072 + (h_half as u64) * 128) as *mut u32;
        super::fused_st_gdn_step::run_s7c_f3_conv_step_verify_group(
            &lcx,
            l_u,
            h_qk,
            lcta,
            grp_ctas,
            grp_ctr,
            gen_gdn.wrapping_mul(grp_ctas),
            half_ctr,
        );
    }

    // Opaque lifetime fence Phase 2 -> Phase 3 (kills all Phase 2 GPRs).
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") aux_u,
        inout("+l") ctr_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") gen_u,
        clobber("memory"),
    );
    let sh_s_p3 = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let dt_p3 = (gdn_sh_ld_vol_u32(sh_s_p3 + S7C_GDN_SH_DT_OFF_B) as u64)
        | ((gdn_sh_ld_vol_u32(sh_s_p3 + S7C_GDN_SH_DT_OFF_B + 4) as u64) << 32);
    super::fused::stimer_mark(dt_p3, 1, args_u, 14);

    {
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_p3,
            wt: 1, // non-zero sentinel: caller already gated `is_barrier_walk()`; `run_s7c_half_verify8` never derefs `wt`
            args: args_u,
            aux: aux_u,
        };
        let (h_half, lx, _h_qk, _lcta, _grp_ctas) = s7_f3_map_cta(bx_u);
        let g_layer = l_u - (l_u >> 2);
        let gen_gdn = gen_u.wrapping_sub(1).wrapping_mul(36).wrapping_add(g_layer + 1);
        let half_ctr = (ctr_u + 3072 + (h_half as u64) * 128) as *const u32;
        let op_pair_ctr = (ctr_u + 4096 + (lx as u64) * 64) as *mut u32;
        super::fused_st_out_proj::run_s7c_half_verify8(
            &lcx,
            l_u,
            lx,
            h_half,
            half_ctr,
            gen_gdn.wrapping_mul(24),
            op_pair_ctr,
        );
        let sh_s_p4 = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
        let dt_p4 = (gdn_sh_ld_vol_u32(sh_s_p4 + S7C_GDN_SH_DT_OFF_B) as u64)
            | ((gdn_sh_ld_vol_u32(sh_s_p4 + S7C_GDN_SH_DT_OFF_B + 4) as u64) << 32);
        super::fused::stimer_mark(dt_p4, 1, args_u, 15);
    }
}
