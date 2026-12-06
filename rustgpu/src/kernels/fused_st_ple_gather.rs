// Stage `ple_gather` (id S_PLE_GATHER = 21). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:8096-8148 (fn mg_ple_gather), duplicated
//   not modified; its entry `s_ple_gather` is rustgpu/src/main.rs:8501 and the
//   helper `e2m1_val` is rustgpu/src/main.rs:164.
//   LINE-NUMBER CAVEAT: both main.rs and native_engine.rs are under concurrent
//   edit while the fusion lands, so host line numbers below drift. Anchor on
//   the quoted statement, not the number.
// Host call site: `attn_stages` in crates/engine/src/native_engine.rs, inside
//   `if l == 1 { if gather_ple { go(0, 16, 128, 0, 4)?; } }` (the mega/decode
//   path). `go` builds
//   launch_ex(stream, st[0], (16,1,1), (128,1,1), [dt, wt, grid=16, l, aux=0]),
//   i.e. grid (16,1,1), block (128,1,1), n_cta_u = 16, l = 1, aux = 0.
//   The SAME `s_ple_gather` entry is also driven by crates/engine/src/gpu_ple.rs
//   (`GpuPle::gather_row` -> load_function("s_ple_gather")) at grid (16,1,1) x
//   (128,1,1): identical kernel and identical descriptor indices 41/75/76/77/78,
//   only the table is per-row (DESCRIPTOR_WORDS = 87, with dt[41]/dt[77] offset
//   by `row`) and args are [descriptor, 0u64, 16u32, 0u32, 0u32]. So it is a
//   second caller of this kernel, not a twin kernel.
// ARG PLAN (slot -> host expression that produces the value):
//   This stage needs NO host-filled slots. Every operand comes from the
//   descriptor table, which arrives in cx.dt (the identical device pointer the
//   host passes as `dt`), reached exactly as the original mg_ptr did:
//     MG_D_PLE_EMB     (41) -> f32[16][160] gathered output (d_ple_emb)
//     MG_D_PLE_CTX     (77) -> i32[4] = [tok, prev[1], prev[0], 0] as stamped
//                                  by native_engine.rs (mega.ple_ctx H2D)
//     MG_D_PLE_SHARD_W (75) -> u64[shards] weight-shard device pointers
//     MG_D_PLE_SHARD_S (76) -> u64[shards] scale-shard device pointers
//     MG_D_PLE_PARAMS  (78) -> u64[36] n-gram params (mult/offs/vocs/scale bits)
//   Original args n_cta_u (`let _ = n_cta_u`), _l and _aux are unused by the
//   body; n_cta_u is not even the loop stride (the body strides by nthr), so
//   nothing is folded into GRID beyond the launch extent itself.
// SLOT WINDOW: sid 21 owns [21*64, 22*64) = [1344, 1408) and consumes NONE of
//   it, so the whole window stays free. Nothing here touches `cx.args`, which
//   is why a zero-filled args blob cannot break this stage.
// GRID (16,1,1) BLOCK 128, SH_F32 = 0 (no arena bytes). BLOCK 128 < 256: the
//   body runs under `if cx.tid >= 128 { return; }` with threadIdx_x = cx.tid and
//   nthr = 128 (the original blockDim_x value the `d += nthr` stride depends
//   on). `cx.sync_n(128)` is NOT used and must not be added: the original body
//   contains no barrier of any kind, so the half-block `return` is safe (the
//   threads that leave return from `run`, not from `fused_decode`, and still
//   reach the stage's `bar.sync 2` pair in `stage_sync`). No shared memory is
//   touched, so arena offset 0 is free for the neighbouring PLE stages.
//   mg_pdl_wait/mg_pdl_signal are dropped: they carry no arithmetic and are
//   no-ops without a PDL attribute; the fused stage is ordered by the grid
//   barrier instead.
// l IS USED, and only l == 1 runs: the host guards the whole PLE block with
//   `if l == 1 { if gather_ple { ... } }` in `attn_stages`. `gather_ple`
//   is the decode-path value (true); the verify replay passes false because it
//   H2D's the row's prepped embedding instead, so that path never reaches this
//   stage.
// F8_E4M3 * weight_scale_2 SCALE DECODE: both HF safetensors and the pristine
//   `.aksie` container store `shard_{0..127}.weight_scale` as FP8 `F8_E4M3`
//   paired with `weight_scale_2` (`3.324236240587197e-5`, passed as
//   `f32::to_bits() as u64` in word 35 of `MG_D_PLE_PARAMS` / `PR_PARAMS`).
//   Every decode and prefill gather path (`mg_ple_gather_vals` fast + fallback,
//   and `dequant_ple_raw_range` Wide-`W` packed-row VRAM dequant) decodes
//   `super::cvt_e4m3_f32_hw(byte) * f32::from_bits(*params.add(35) as u32)`
//   (with E4M3FN `0x7F`/`0xFF` -> `±448.0` clamp).
use super::fused::{Ctx, FUSED_CTAS};

// ---- G-REFSTAMP (P1-KERNEL W4): the H3 refusal stamp -----------------------
// WE-F1-ALL 4 H3 wants a `refuse[S_*]` word written on EVERY null-guard return,
// indexed by operand-blob stage id. Without it "the interval retired at its
// guard" and "the interval ran" are the same line in the census -- WE-F1-ALL 3
// hole 2. The participation bank's base is published in the ROUTER window's
// word 0, named here by window NUMBER rather than token because
// `tools/exec_census.py`'s `port_map` binds a file to a SID with a text match.
const ROUTER_SID: usize = 16; // fused.rs:844, mirrored by fused_args.rs:365 ROUTER_BASE
const A_DONE: usize = ROUTER_SID * super::fused::ARG_STRIDE;
const _: () = assert!(A_DONE == 1024, "the router window moved off blob word 1024");
/// The refuse region's word offset, RE-DERIVED from this crate's own boundary
/// formulas so no 1055 / 1056 / 96 / 1184 is typed here: two `done` banks (H5)
/// plus the visit region padded to whole 128-byte lines plus the work region.
const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;
const _: () = assert!(
    PART_OFF_REFUSE == 1184 && PART_PORT_SLOTS == 96,
    "H3 moved the refuse region out from under the ports that stamp it"
);

use cuda_device::ptx_asm;

pub const GRID: (u32, u32) = (16, 1);
pub const BLOCK: usize = 128;

pub const L0_PREFETCH_CTA_BASE: usize = 4;
pub const L0_GATHER_FFN_HC_CTA_BASE: usize = 4;

const _: () = assert!(L0_PREFETCH_CTA_BASE + 16 <= FUSED_CTAS);
const _: () = assert!(L0_GATHER_FFN_HC_CTA_BASE + 16 <= FUSED_CTAS);

#[inline(always)]
unsafe fn refuse_stamp_at(cx: &Ctx, cta_base: usize) {
    let done = if cx.args == 0 {
        core::ptr::null_mut()
    } else {
        cx.a64(A_DONE) as *mut u64
    };
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == cta_base && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::S_PLE_GATHER as usize) = 1;
    }
}

/// The stamp itself: exactly one thread of one CTA sets THIS stage's refusal
/// flag. A plain store of the constant 1, never a fetch-add.
#[inline(always)]
unsafe fn refuse_stamp(cx: &Ctx) {
    refuse_stamp_at(cx, 0);
}

#[inline(always)]
unsafe fn mg_ptr(dt: *const u64, i: usize) -> u64 {
    *dt.add(i)
}

/// The loud half of REFUSE-IF-ZERO: NaN into this stage's own output row 0
/// (`d_ple_emb[0]`). Reached only on the refuse path; the arithmetic path is
/// untouched, so the F8_E4M3*weight_scale_2 and nibble decode are unaffected.
#[inline(always)]
unsafe fn poison(emb: *mut f32) {
    if (emb as usize) == 0 {
        return;
    }
    *emb = f32::NAN;
}

// ---- P11 COALESCE helpers (gather class) ----------------------------------
#[inline(always)]
unsafe fn ple_ld_nc_u64(p: *const u8) -> u64 {
    let v: u64;
    ptx_asm!("ld.global.nc.u64 %0, [%1];", out("=l") v, in("l") p);
    v
}

#[inline(always)]
unsafe fn ple_ld_nc_u32(p: *const u8) -> u32 {
    let v: u32;
    ptx_asm!("ld.global.nc.u32 %0, [%1];", out("=r") v, in("l") p);
    v
}

#[inline(always)]
unsafe fn ple_ld_nc_u16(p: *const u8) -> u16 {
    let v: u16;
    ptx_asm!("ld.global.nc.u16 %0, [%1];", out("=h") v, in("l") p);
    v
}

#[inline(always)]
unsafe fn ple_ld_nc_u8(p: *const u8) -> u8 {
    let v: u32;
    ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=r") v, in("l") p);
    v as u8
}

#[inline(always)]
unsafe fn ple_shfl_idx_u32(v: u32, src_lane: u32) -> u32 {
    let out: u32;
    ptx_asm!(
        "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
        out("=r") out,
        in("r") v,
        in("r") src_lane,
    );
    out
}

/// Hardware Blackwell `cvt.rn.bf16x2.e2m1x2` (`S01` `0x8 -> +0.0` exact) decode of
/// 8 packed NVFP4 codes (`w4`) scaled by `sc` (`F8_E4M3 * weight_scale_2`) into
/// 2 x `16 B` `st.global.v4.f32` (staggered 4+4 decode cuts 2 live GPRs across store 0).
#[inline(always)]
unsafe fn ple_decode8_store(dst: *mut f32, w4: u32, sc: f32) {
    let p0 = super::cvt_e2m1x2_bf16x2_s01(w4 & 0xFF);
    let p1 = super::cvt_e2m1x2_bf16x2_s01((w4 >> 8) & 0xFF);
    super::st_v4_f32(
        dst,
        f32::from_bits((p0 & 0xFFFF) << 16) * sc,
        f32::from_bits(p0 & 0xFFFF_0000) * sc,
        f32::from_bits((p1 & 0xFFFF) << 16) * sc,
        f32::from_bits(p1 & 0xFFFF_0000) * sc,
    );
    let p2 = super::cvt_e2m1x2_bf16x2_s01((w4 >> 16) & 0xFF);
    let p3 = super::cvt_e2m1x2_bf16x2_s01(w4 >> 24);
    super::st_v4_f32(
        dst.add(4),
        f32::from_bits((p2 & 0xFFFF) << 16) * sc,
        f32::from_bits(p2 & 0xFFFF_0000) * sc,
        f32::from_bits((p3 & 0xFFFF) << 16) * sc,
        f32::from_bits(p3 & 0xFFFF_0000) * sc,
    );
}

/// 8 codes per lane, one row sweep per row: 160 / 8 = 20 active lanes, well
/// inside BLOCK, so the `d += nthr * 8` stride below still exits after one
/// iteration exactly like the original 1-element-per-lane sweep.
const _: () = assert!(160 % 8 == 0 && 160 / 8 <= BLOCK);

// ---- AUDIT-P38-4: ONE row layout for BOTH legs, pinned at build time --------
const PLE_GATHER_ROW_F32: usize = GRID.0 as usize * 160;
const _: () = assert!(GRID.0 == 16 && PLE_GATHER_ROW_F32 == 2560);
const _: () = assert!((GRID.0 as usize - 1) * 160 + 160 <= PLE_GATHER_ROW_F32);

/// Rows per PLE table shard (`FLASH_NEXT.ple_rows = 2_500_012`, `128` shards).
const PLE_SHARD_ROWS: u64 = 2_500_012;
const PLE_SHARD_COUNT: usize = 128;

/// Exact unsigned 64-bit reciprocal `floor(2^64 / d)` for any `d >= 2`.
/// For ALL `n in [0, 2^64)` and `d in [2, 2^64)`, let `q = umulhi(n, recip)` and
/// `r = n - q * d`: `(n - q*d)*2^64 = n*rho + f*d <= (2^64 - 1)*(2*d - 1)`, so
/// `0 <= r <= 2*d - 2 < 2*d`, making a single conditional subtract 100% exact.
const fn ple_recip_u64(d: u64) -> u64 {
    if d < 2 {
        0
    } else {
        ((1u128 << 64) / (d as u128)) as u64
    }
}

const PLE_SHARD_ROWS_RECIP: u64 = ple_recip_u64(PLE_SHARD_ROWS);

/// Canonical 16 Qwen3.8-Flash-Next PLE head primes (`ngram_vocab_size_base = 20_000_000`,
/// sum `== 320_001_446`) paired with their exact `floor(2^64 / d)` reciprocals.
/// Implemented as a `match` (never an indexed local array) so NVPTX emits zero `.local` traffic.
#[inline(always)]
const fn canonical_ple_vocab_recip(h: usize) -> (u64, u64) {
    match h & 15 {
        0 => (20_000_003, ple_recip_u64(20_000_003)),
        1 => (20_000_023, ple_recip_u64(20_000_023)),
        2 => (20_000_033, ple_recip_u64(20_000_033)),
        3 => (20_000_047, ple_recip_u64(20_000_047)),
        4 => (20_000_059, ple_recip_u64(20_000_059)),
        5 => (20_000_063, ple_recip_u64(20_000_063)),
        6 => (20_000_069, ple_recip_u64(20_000_069)),
        7 => (20_000_077, ple_recip_u64(20_000_077)),
        8 => (20_000_081, ple_recip_u64(20_000_081)),
        9 => (20_000_093, ple_recip_u64(20_000_093)),
        10 => (20_000_107, ple_recip_u64(20_000_107)),
        11 => (20_000_147, ple_recip_u64(20_000_147)),
        12 => (20_000_153, ple_recip_u64(20_000_153)),
        13 => (20_000_159, ple_recip_u64(20_000_159)),
        14 => (20_000_161, ple_recip_u64(20_000_161)),
        _ => (20_000_171, ple_recip_u64(20_000_171)),
    }
}

const fn ple_divmod_u64_recip_const(n: u64, d: u64, recip: u64) -> (u64, u64) {
    let q = (((n as u128) * (recip as u128)) >> 64) as u64;
    let r = n.wrapping_sub(q.wrapping_mul(d));
    if r >= d {
        (q.wrapping_add(1), r.wrapping_sub(d))
    } else {
        (q, r)
    }
}

const fn verify_ple_recip_table() -> bool {
    let mut sum = 0u64;
    let mut h = 0usize;
    while h < 16 {
        let (d, recip) = canonical_ple_vocab_recip(h);
        sum += d;
        let tests = [0u64, d - 1, d, (1u64 << 63) - 1, 1u64 << 63, u64::MAX];
        let mut ti = 0usize;
        while ti < tests.len() {
            let n = tests[ti];
            let (q, r) = ple_divmod_u64_recip_const(n, d, recip);
            if q != n / d || r != n % d {
                return false;
            }
            ti += 1;
        }
        h += 1;
    }
    let stests = [0u64, PLE_SHARD_ROWS - 1, PLE_SHARD_ROWS, 320_001_445, u64::MAX];
    let mut si = 0usize;
    while si < stests.len() {
        let n = stests[si];
        let (q, r) = ple_divmod_u64_recip_const(n, PLE_SHARD_ROWS, PLE_SHARD_ROWS_RECIP);
        if q != n / PLE_SHARD_ROWS || r != n % PLE_SHARD_ROWS {
            return false;
        }
        si += 1;
    }
    sum == 320_001_446
        && PLE_SHARD_ROWS_RECIP == 0x0000_06B5_FA8A_4141
        && (sum - 1) / PLE_SHARD_ROWS < PLE_SHARD_COUNT as u64
}
const _: () = assert!(verify_ple_recip_table());

/// Hardware `mul.hi.u64` (`umulhi`) for exact 64-bit reciprocal division/modulo.
#[inline(always)]
unsafe fn ple_umulhi_u64(a: u64, b: u64) -> u64 {
    let hi: u64;
    ptx_asm!("mul.hi.u64 %0, %1, %2;", out("=l") hi, in("l") a, in("l") b);
    hi
}

/// Exact unsigned 64-bit remainder `n % d` using precomputed `recip = floor(2^64 / d)`
/// (`0`-ULP exact for ALL `n in [0, 2^64)` and `d >= 2`, zero 64-bit software div/mod).
#[inline(always)]
unsafe fn ple_rem_u64_recip(n: u64, d: u64, recip: u64) -> u64 {
    let q = ple_umulhi_u64(n, recip);
    let r = n.wrapping_sub(q.wrapping_mul(d));
    if r >= d { r.wrapping_sub(d) } else { r }
}

/// Exact unsigned 64-bit `(n / d, n % d)` using precomputed `recip = floor(2^64 / d)`
/// (`0`-ULP exact for ALL `n in [0, 2^64)` and `d >= 2`, zero 64-bit software div/mod).
#[inline(always)]
unsafe fn ple_divmod_u64_recip(n: u64, d: u64, recip: u64) -> (u64, u64) {
    let q = ple_umulhi_u64(n, recip);
    let r = n.wrapping_sub(q.wrapping_mul(d));
    if r >= d {
        (q.wrapping_add(1), r.wrapping_sub(d))
    } else {
        (q, r)
    }
}

/// Scalar trigram hash + shard/local row pointer derivation (no stack arrays, zero 64-bit `%`/`/`).
/// Caller must guarantee `h < 16` and `*shard_w != 0`.
#[inline(always)]
unsafe fn mg_ple_row_ptrs(
    tok: i32,
    prev1: i32,
    prev2: i32,
    shard_w: *const u64,
    shard_s: *const u64,
    params: *const u64,
    h: usize,
) -> (*const u8, *const u8) {
    let n = if h < 8 { 2usize } else { 3 };
    // EOS token id, NOT VOCAB.
    const PLE_EOS: i64 = 248044;
    let c0 = tok as i64;
    let t1 = prev1 as i64;
    let cut1 = t1 < 0 || t1 == PLE_EOS;
    let c1 = if cut1 { PLE_EOS } else { t1 };
    let t2 = if cut1 { -1 } else { prev2 as i64 };
    let cut2 = cut1 || t2 < 0 || t2 == PLE_EOS;
    let c2 = if cut2 { PLE_EOS } else { t2 };

    let mult0 = ple_ld_nc_u64(params as *const u8);
    let mult1 = ple_ld_nc_u64(params.add(1) as *const u8);
    let mult2 = ple_ld_nc_u64(params.add(2) as *const u8);
    let offs = params.add(3);
    let vocs = params.add(19);
    // Word 35 (`*params.add(35)`) carries `weight_scale_2` (`f32::to_bits() as u64`),
    // multiplied with the decoded `F8_E4M3` block scale in `mg_ple_gather_vals`.
    let mut mixed = (c0 as u64).wrapping_mul(mult0);
    if n >= 2 {
        mixed ^= (c1 as u64).wrapping_mul(mult1);
    }
    if n >= 3 {
        mixed ^= (c2 as u64).wrapping_mul(mult2);
    }
    let voc_h = ple_ld_nc_u64(vocs.add(h) as *const u8);
    let off_h = ple_ld_nc_u64(offs.add(h) as *const u8);
    let (exp_voc, exp_recip) = canonical_ple_vocab_recip(h);
    if voc_h != exp_voc {
        return (core::ptr::null(), core::ptr::null());
    }
    let row = ple_rem_u64_recip(mixed, exp_voc, exp_recip).wrapping_add(off_h);
    let (shard_u64, local_u64) = ple_divmod_u64_recip(row, PLE_SHARD_ROWS, PLE_SHARD_ROWS_RECIP);
    let shard = shard_u64 as usize;
    let local = local_u64 as usize;
    if shard >= PLE_SHARD_COUNT {
        return (core::ptr::null(), core::ptr::null());
    }
    let sw_u64 = ple_ld_nc_u64(shard_w.add(shard) as *const u8);
    let ss_u64 = ple_ld_nc_u64(shard_s.add(shard) as *const u8);
    if sw_u64 == 0 || ss_u64 == 0 {
        return (core::ptr::null(), core::ptr::null());
    }
    (
        (sw_u64 as *const u8).add(local * 80),
        (ss_u64 as *const u8).add(local * 10),
    )
}

#[inline(always)]
unsafe fn prefetch_l2_ple_row(wrow: *const u8, srow: *const u8) {
    if (wrow as usize) == 0 || (srow as usize) == 0 {
        return;
    }
    let waddr = wrow as u64;
    ptx_asm!("prefetch.global.L2 [%0];", in("l") waddr);
    if (waddr & 127) > 48 {
        // wrow is 80 B; byte +79 lies in the second 128 B line whenever (waddr & 127) > 48.
        ptx_asm!("prefetch.global.L2 [%0];", in("l") waddr + 79);
    }
    let saddr = srow as u64;
    ptx_asm!("prefetch.global.L2 [%0];", in("l") saddr);
    if (saddr & 127) > 118 {
        // srow is 10 B; byte +9 lies in the second 128 B line whenever (saddr & 127) > 118.
        ptx_asm!("prefetch.global.L2 [%0];", in("l") saddr + 9);
    }
}

/// Scalar-argument PLE n-gram gather (`0` stack arrays / SROA-immune).
/// Uses non-coherent read-only `ld.global.nc.v4.u32` / `ld.global.nc.u64` / `ld.global.nc.u16`
/// on immutable HMM table VAs so frequent bigrams stay L2-hot without L1 coherence traffic.
#[inline(always)]
unsafe fn mg_ple_gather_vals(
    emb: *mut f32,
    tok: i32,
    prev1: i32,
    prev2: i32,
    shard_w: *const u64,
    shard_s: *const u64,
    params: *const u64,
    cta: usize,
    tid: usize,
    nthr: usize,
) {
    if cta >= 16 {
        return;
    }
    // No VRAM table: the host already uploaded d_ple_emb. The first pointer
    // is zero only in that case.
    if *shard_w == 0 {
        return;
    }
    let (wrow, srow) = mg_ple_row_ptrs(tok, prev1, prev2, shard_w, shard_s, params, cta);
    if (wrow as usize) == 0 || (srow as usize) == 0 {
        return;
    }
    let gscale = f32::from_bits(ple_ld_nc_u64(params.add(35) as *const u8) as u32);
    let base = cta * 160;
    if nthr >= 32 && ((wrow as usize) & 15) == 0 && ((srow as usize) & 1) == 0 {
        if tid < 32 {
            let (q0, q1, q2, q3, s16) = if tid < 5 {
                let (a, b, c, d) = super::ldg_nc_v4_u32(wrow.add(tid * 16));
                let sv = ple_ld_nc_u16(srow.add(tid * 2)) as u32;
                (a, b, c, d, sv)
            } else {
                (0u32, 0u32, 0u32, 0u32, 0u32)
            };
            let src = if tid < 20 { (tid >> 2) as u32 } else { 0u32 };
            let c0 = ple_shfl_idx_u32(q0, src);
            let c1 = ple_shfl_idx_u32(q1, src);
            let c2 = ple_shfl_idx_u32(q2, src);
            let c3 = ple_shfl_idx_u32(q3, src);
            let sv = ple_shfl_idx_u32(s16, src);
            if tid < 20 {
                let w4 = match tid & 3 {
                    0 => c0,
                    1 => c1,
                    2 => c2,
                    _ => c3,
                };
                let sb = ((sv >> (((tid >> 1) & 1) * 8)) & 0xFF) as u8;
                let sc = super::cvt_e4m3_f32_hw(sb) * gscale;
                ple_decode8_store(emb.add(base + tid * 8), w4, sc);
            }
        }
        return;
    }
    if nthr >= 10 && ((wrow as usize) & 7) == 0 {
        if tid < 10 {
            let w8 = ple_ld_nc_u64(wrow.add(tid * 8));
            let sc = super::cvt_e4m3_f32_hw(ple_ld_nc_u8(srow.add(tid))) * gscale;
            let dst = emb.add(base + tid * 16);
            ple_decode8_store(dst, w8 as u32, sc);
            ple_decode8_store(dst.add(8), (w8 >> 32) as u32, sc);
        }
        return;
    }
    let mut d = tid * 8;
    while d < 160 {
        let w4 = ple_ld_nc_u32(wrow.add(d / 2));
        let sc = super::cvt_e4m3_f32_hw(ple_ld_nc_u8(srow.add(d / 16))) * gscale;
        ple_decode8_store(emb.add(base + d), w4, sc);
        d += nthr * 8;
    }
}

/// Thin pointer shim kept for oracle compatibility.
/// `#[rustfmt::skip]` preserves the single-line `if *shard_w == 0 { return; }`
/// sentinel checked by `aksie_loader.rs` HMM8 unit test.
#[rustfmt::skip]
#[inline(always)]
unsafe fn mg_ple_gather(
    emb: *mut f32,
    ctx: *const i32,
    shard_w: *const u64,
    shard_s: *const u64,
    params: *const u64,
    cta: usize,
    tid: usize,
    nthr: usize,
) {
    if cta >= 16 { return; }
    if *shard_w == 0 { return; }
    mg_ple_gather_vals(
        emb, *ctx, *ctx.add(1), *ctx.add(2), shard_w, shard_s, params, cta, tid, nthr,
    );
}

/// Phase A (Layer-0 CTAs `[cta_base .. cta_base + 16)`, `cta_base = 4`):
/// non-blocking `prefetch.global.L2` of the 16 HMM n-gram `(wrow, srow)` entries
/// for `l == 1`. Zero barriers, zero smem, lifetime-fenced (`0` extra live GPRs
/// leaked into `run_fused_norm_down`).
#[inline(always)]
pub(crate) unsafe fn prefetch_l0_at(cx: &Ctx, cta_base: usize) {
    if cx.is_barrier_walk() {
        return;
    }
    if cta_base + 16 > FUSED_CTAS || cx.bx < cta_base || cx.bx >= cta_base + 16 || cx.tid != 0 {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut h_u = (cx.bx - cta_base) as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") h_u,
        clobber("memory"),
    );
    let cx_o = Ctx {
        bx: bx_u as usize,
        tid: 0,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let dt = dt_u as *const u64;
    if dt.is_null() {
        refuse_stamp_at(&cx_o, cta_base);
        return;
    }
    let ctxp = mg_ptr(dt, super::MG_D_PLE_CTX) as *const i32;
    let shard_w = mg_ptr(dt, super::MG_D_PLE_SHARD_W) as *const u64;
    let shard_s = mg_ptr(dt, super::MG_D_PLE_SHARD_S) as *const u64;
    let params = mg_ptr(dt, super::MG_D_PLE_PARAMS) as *const u64;
    if ctxp.is_null() || shard_w.is_null() || shard_s.is_null() || params.is_null() {
        refuse_stamp_at(&cx_o, cta_base);
        return;
    }
    if *shard_w == 0 {
        return;
    }
    let (wrow, srow) = mg_ple_row_ptrs(
        *ctxp,
        *ctxp.add(1),
        *ctxp.add(2),
        shard_w,
        shard_s,
        params,
        h_u as usize,
    );
    prefetch_l2_ple_row(wrow, srow);
    ptx_asm!("", clobber("memory"));
}

/// Phase A default-base wrapper (`L0_PREFETCH_CTA_BASE = 4`).
#[inline(always)]
pub(crate) unsafe fn prefetch_l0(cx: &Ctx) {
    prefetch_l0_at(cx, L0_PREFETCH_CTA_BASE);
}

/// Phase B (Layer-0 FFN `run_fused_norm_down` overlap on CTAs `[cta_base .. cta_base + 16)`):
/// executes decode gather on warp 0 (`tid < 32`, `0 B` SMEM, `0` barriers, lifetime-fenced
/// so `0` PLE pointers leak into `hc_down`'s `Depth=4` inner loop), eliminating the dedicated
/// `l == 1` gather grid barrier. Both fast (`tid < 32`, `shfl.sync` mask `0xffffffff`) and
/// unaligned fallback (`d = tid * 8 < 160` -> `tid < 20`) only touch lanes `0..32`.
#[inline(always)]
pub(crate) unsafe fn run_overlap_at(cx: &Ctx, cta_base: usize) {
    if cx.is_barrier_walk() {
        return;
    }
    if cta_base + 16 > FUSED_CTAS || cx.bx < cta_base || cx.bx >= cta_base + 16 || cx.tid >= 32 {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    let cx_o = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: dt_u,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let dt = dt_u as *const u64;
    if dt.is_null() {
        refuse_stamp_at(&cx_o, cta_base);
        return;
    }
    let emb = mg_ptr(dt, super::MG_D_PLE_EMB) as *mut f32;
    let ctxp = mg_ptr(dt, super::MG_D_PLE_CTX) as *const i32;
    let shard_w = mg_ptr(dt, super::MG_D_PLE_SHARD_W) as *const u64;
    let shard_s = mg_ptr(dt, super::MG_D_PLE_SHARD_S) as *const u64;
    let params = mg_ptr(dt, super::MG_D_PLE_PARAMS) as *const u64;
    if emb.is_null() || ctxp.is_null() || shard_w.is_null() || shard_s.is_null() || params.is_null()
    {
        refuse_stamp_at(&cx_o, cta_base);
        poison(emb);
        return;
    }
    let h = (bx_u as usize) - cta_base;
    mg_ple_gather_vals(
        emb,
        *ctxp,
        *ctxp.add(1),
        *ctxp.add(2),
        shard_w,
        shard_s,
        params,
        h,
        tid_u as usize,
        BLOCK,
    );
    ptx_asm!("", clobber("memory"));
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // Host guard (`if l == 1 { if gather_ple { ... } }` in native_engine.rs
    // `attn_stages`): the whole PLE block is layer-1 only.
    if l != 1 {
        return;
    }
    // Both fast (`tid < 32`) and unaligned fallback (`d = tid * 8 < 160` -> `tid < 20`)
    // only touch warp 0; retiring warps 1..7 avoids 3x redundant 64-bit trigram mod/div.
    if cx.tid >= 32 {
        return;
    }
    let nv = (GRID.0 * GRID.1) as usize;
    let dt = cx.dt as *const u64;
    if dt.is_null() {
        refuse_stamp(cx);
        return;
    }
    let emb = mg_ptr(dt, super::MG_D_PLE_EMB) as *mut f32;
    let ctxp = mg_ptr(dt, super::MG_D_PLE_CTX) as *const i32;
    let shard_w = mg_ptr(dt, super::MG_D_PLE_SHARD_W) as *const u64;
    let shard_s = mg_ptr(dt, super::MG_D_PLE_SHARD_S) as *const u64;
    let params = mg_ptr(dt, super::MG_D_PLE_PARAMS) as *const u64;
    if emb.is_null() || ctxp.is_null() || shard_w.is_null() || shard_s.is_null() || params.is_null()
    {
        refuse_stamp(cx);
        poison(emb);
        return;
    }
    let mut vb = cx.bx;
    while vb < nv {
        let ox = vb % GRID.0 as usize;
        let _oy = vb / GRID.0 as usize; // GRID.1 == 1, kept for the mapping
        mg_ple_gather(emb, ctxp, shard_w, shard_s, params, ox, cx.tid, BLOCK);
        vb += FUSED_CTAS;
    }
}

// ===========================================================================
// WAVE11-P1 PF06 - `run_pre`: the PRE_W-row prefill twin (window P_PLE_GATHER = 38).
// ===========================================================================
/// Window word map, mirrored by `fused_args_ple::fill_fused_args_ple_pre`.
const P_BASE: usize = super::fused::P_PLE_GATHER as usize * super::fused::ARG_STRIDE; // 38 * 64
const PR_N: usize = P_BASE + 0; // live rows, 1..=PRE_W
const PR_STRIDE: usize = P_BASE + 1; // b.ple_emb row stride in f32 = HIDDEN
const PR_EMB: usize = P_BASE + 2; // b.ple_emb device ptr (tile)
const PR_SHARD_W: usize = P_BASE + 3; // 0 on the Cpu arm (legal zero)
const PR_SHARD_S: usize = P_BASE + 4;
const PR_PARAMS: usize = P_BASE + 5;
const PR_TOKS: usize = P_BASE + 6; // prefill token bank, u32 per row
const PR_PREV: usize = P_BASE + 7; // [prev1 | prev2 << 32] for row 0
/// Wide-`W` packed-row NVFP4+F8_E4M3 VRAM staging (`WIDE_W_ABI_CONTRACT.md` §2.2 & §6):
/// row-major split-plane per token, `1,440 B/tok` (`0..1280` = `[16][80 B]` NVFP4 codes,
/// `1280..1440` = `[16][10 B]` F8_E4M3 scales; 16B-aligned per head, `0 B` table VRAM).
const PR_RAW_BUF: usize = P_BASE + 8; // d_ple_raw[slot] (*const u8), 0 = HMM
const PR_MODE: usize = P_BASE + 9; // 0 = HMM gather, 1 = packed-row VRAM dequant

const PRE_W_MAX: u32 = 2048;
const BATCH_MAX_ROWS: u32 = 16;
/// Team 2 Window 93 (`MULTISESS_BATCH_ABI_CONTRACT.md` §1.1-1.2), named by number
/// so `tools/exec_census.py` port_map stays strictly bound to this stage's SID.
const BATCH_META_SID: usize = 93;
const B_ROW_META_PTR: usize = BATCH_META_SID * super::fused::ARG_STRIDE + 0;
const META_STRIDE_BYTES: u64 = 64;
const META_OFF_PREV_TOK: u64 = 0x24;
const META_OFF_PREV2_TOK: u64 = 0x28;

// Wave-6 Tree-2 Window 94 ABI constants (numeric to keep `exec_census.py` SID-clean).
const TREE2_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066
const TREE2_POS_DELTAS: usize = 94 * super::fused::ARG_STRIDE + 61; // 6077
const SPEC_FLAG_TREE2_VERIFY: u64 = 1 << 8; // 256

const PLE_RAW_CODES_BYTES: usize = 16 * 80;
const PLE_RAW_SCALES_BYTES: usize = 16 * 10;
const PLE_RAW_ROW_BYTES: usize = PLE_RAW_CODES_BYTES + PLE_RAW_SCALES_BYTES;
const PLE_BLOCKS_PER_ROW: usize = 16 * 10;

/// Verify-path overlap fits in 1 wave (`VERIFY_W * 16 = 128 <= FUSED_CTAS`).
/// Wide-`W` (`1..=2048`) tiles across all 376 CTAs without an upper `W <= 18` cap.
const VERIFY_NV: usize = super::fused::VERIFY_W as usize * 16;
const _: () = assert!(VERIFY_NV <= super::fused::FUSED_CTAS as usize);
const _: () = assert!(L0_PREFETCH_CTA_BASE + VERIFY_NV <= super::fused::FUSED_CTAS as usize);
const _: () = assert!(L0_GATHER_FFN_HC_CTA_BASE + VERIFY_NV <= super::fused::FUSED_CTAS as usize);
const _: () = assert!(PRE_W_MAX >= super::fused::PRE_W && BATCH_MAX_ROWS == 16);
const _: () = assert!(
    PLE_RAW_CODES_BYTES == 1280
        && PLE_RAW_SCALES_BYTES == 160
        && PLE_RAW_ROW_BYTES == 1440
        && PLE_RAW_ROW_BYTES % 16 == 0
        && PLE_BLOCKS_PER_ROW == 160
);
const _: () = assert!(
    B_ROW_META_PTR == 5952
        && TREE2_SPEC_MODE_FLAGS == 6066
        && TREE2_POS_DELTAS == 6077
        && SPEC_FLAG_TREE2_VERIFY == 256
);

/// Resolve `(cur, prev1, prev2)` trigram tokens for verify/prefill row `row`:
/// - Linear (`!tree2`): `row - 1`, `row - 2` falling back to `(p1, p2)` (100% bit-identical).
/// - Tree-2 (`tree2`): parent and grandparent via high 32b nibbles of `W94_TREE2_POS_DELTAS`
///   (`parent_row(r) < r` for `r in 1..8`), falling back to `(p1, p2)` at/before root `0`.
#[inline(always)]
unsafe fn ple_trigram_toks(
    toks: *const u32,
    row: usize,
    p1: i32,
    p2: i32,
    tree2: bool,
    tree_deltas: u64,
) -> (i32, i32, i32) {
    let cur = *toks.add(row) as i32;
    if !tree2 {
        let q1 = if row >= 1 {
            *toks.add(row - 1) as i32
        } else {
            p1
        };
        let q2 = if row >= 2 {
            *toks.add(row - 2) as i32
        } else if row == 1 {
            p1
        } else {
            p2
        };
        return (cur, q1, q2);
    }
    if row == 0 {
        return (cur, p1, p2);
    }
    let raw_p = ((tree_deltas >> (32 + ((row as u32) & 7) * 4)) & 0xF) as usize;
    let par = if raw_p < row { raw_p } else { 0usize };
    let q1 = *toks.add(par) as i32;
    let q2 = if par == 0 {
        p1
    } else {
        let raw_gp = ((tree_deltas >> (32 + ((par as u32) & 7) * 4)) & 0xF) as usize;
        let gp = if raw_gp < par { raw_gp } else { 0usize };
        *toks.add(gp) as i32
    };
    (cur, q1, q2)
}

/// Bit-exact (`0`-ULP) packed-row NVFP4+F8_E4M3 VRAM dequant from `d_ple_raw[slot]`
/// into `b.ple_emb`, using all `256` threads across CTAs `[cta_base..FUSED_CTAS)`.
/// Uses pure 32-bit (`u32`) index arithmetic + entry/exit `ptx_asm!` lifetime fences and
/// fresh S2R `(bx, tid)` so `0` registers spill across `spec_round`, `verify`, and `batch_decode`.
#[inline(always)]
unsafe fn dequant_ple_raw_range(
    mut args_u: u64,
    mut raw_u: u64,
    mut n_u: u32,
    mut cta_base_u: u32,
    mut gscale: f32,
) {
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") args_u,
        inout("+l") raw_u,
        inout("+r") n_u,
        inout("+r") cta_base_u,
        inout("+f") gscale,
        clobber("memory"),
    );
    let raw_buf = raw_u as *const u8;
    let avail = (FUSED_CTAS as u32) - cta_base_u;
    let thread_stride = avail * (super::fused::FUSED_THREADS as u32);
    let lane_idx = (bx_u - cta_base_u) * (super::fused::FUSED_THREADS as u32) + tid_u;
    let emb_base = super::arg_u64(args_u, PR_EMB) as *mut f32;
    if (raw_u & 15) == 0 {
        // 16 B-aligned packed rows (`1440 B = 1280 B codes + 160 B scales`):
        // process 2 consecutive 16-code blocks per thread via `ld.global.nc.v4.u32` +
        // `ld.global.nc.u16` -> `4 x ple_decode8_store` (`8 x st.global.v4.f32`).
        const PLE_PAIRS_PER_ROW_U32: u32 = (PLE_BLOCKS_PER_ROW / 2) as u32;
        let total_pairs = n_u * PLE_PAIRS_PER_ROW_U32;
        let mut pair = lane_idx;
        while pair < total_pairs {
            let row = pair / PLE_PAIRS_PER_ROW_U32;
            let hp = pair - row * PLE_PAIRS_PER_ROW_U32;
            let raw_row = raw_buf.add((row * (PLE_RAW_ROW_BYTES as u32)) as usize);
            let (w4_0, w4_1, w4_2, w4_3) = super::ldg_nc_v4_u32(raw_row.add((hp << 4) as usize));
            let s16 = ple_ld_nc_u16(raw_row.add(PLE_RAW_CODES_BYTES + ((hp << 1) as usize)));
            let emb_dst = emb_base.add((row * (PLE_GATHER_ROW_F32 as u32) + (hp << 5)) as usize);
            let sc0 = super::cvt_e4m3_f32_hw((s16 & 0xFF) as u8) * gscale;
            ple_decode8_store(emb_dst, w4_0, sc0);
            ple_decode8_store(emb_dst.add(8), w4_1, sc0);
            let sc1 = super::cvt_e4m3_f32_hw((s16 >> 8) as u8) * gscale;
            ple_decode8_store(emb_dst.add(16), w4_2, sc1);
            ple_decode8_store(emb_dst.add(24), w4_3, sc1);
            pair += thread_stride;
        }
        ptx_asm!("", clobber("memory"));
        return;
    }
    const PLE_BLOCKS_PER_ROW_U32: u32 = PLE_BLOCKS_PER_ROW as u32;
    let total_blocks = n_u * PLE_BLOCKS_PER_ROW_U32;
    let mut blk = lane_idx;
    while blk < total_blocks {
        let row = blk / PLE_BLOCKS_PER_ROW_U32;
        let bh = blk - row * PLE_BLOCKS_PER_ROW_U32;
        let raw_row = raw_buf.add((row * (PLE_RAW_ROW_BYTES as u32)) as usize);
        let w8 = ple_ld_nc_u64(raw_row.add((bh << 3) as usize));
        let sc = super::cvt_e4m3_f32_hw(ple_ld_nc_u8(
            raw_row.add(PLE_RAW_CODES_BYTES + (bh as usize)),
        )) * gscale;
        let emb_dst = emb_base.add((row * (PLE_GATHER_ROW_F32 as u32) + (bh << 4)) as usize);
        ple_decode8_store(emb_dst, w8 as u32, sc);
        ple_decode8_store(emb_dst.add(8), (w8 >> 32) as u32, sc);
        blk += thread_stride;
    }
    ptx_asm!("", clobber("memory"));
}

#[inline(always)]
unsafe fn refuse_stamp_pre_at(cx: &Ctx, cta_base: usize) {
    let done = cx.a64(A_DONE) as *mut u64;
    if done.is_null() {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    if cx.bx == cta_base && cx.tid == 0 {
        *done.add(PART_OFF_REFUSE + super::fused::P_PLE_GATHER as usize) = 1;
    }
}

/// Phase A (Layer-0 idle CTAs starting at `cta_base`, e.g. attn `hc_norm(0)`
/// `cta_base = 4`): non-blocking `prefetch.global.L2` of `width * 16` `(row, head)`
/// host HMM n-gram lines (`row` clamped to `n - 1`). No-op when `PR_MODE != 0`
/// (packed-row VRAM mode needs no HMM prefetch). Zero barriers, zero smem.
#[inline(always)]
pub unsafe fn prefetch_l0_pre_at_w(cx: &Ctx, cta_base: usize, width: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if cx.a64(PR_MODE) != 0 {
        return;
    }
    if width == 0 || width > PRE_W_MAX || cta_base >= FUSED_CTAS || cx.bx < cta_base || cx.tid != 0
    {
        return;
    }
    let n = cx.a64(PR_N) as usize;
    if n == 0 || n > width as usize {
        return;
    }
    let shard_w = cx.ap::<u64>(PR_SHARD_W) as *const u64;
    let shard_s = cx.ap::<u64>(PR_SHARD_S) as *const u64;
    let params = cx.ap::<u64>(PR_PARAMS) as *const u64;
    let toks = cx.ap::<u32>(PR_TOKS) as *const u32;
    if shard_w.is_null() || shard_s.is_null() || params.is_null() || toks.is_null() {
        refuse_stamp_pre_at(cx, cta_base);
        return;
    }
    if *shard_w == 0 {
        return;
    }
    let prev = cx.a64(PR_PREV);
    let p1 = prev as u32 as i32;
    let p2 = (prev >> 32) as u32 as i32;
    let tree2 = width <= super::fused::VERIFY_W
        && cx.a64(B_ROW_META_PTR) == 0
        && (cx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0;
    let tree_deltas = if tree2 { cx.a64(TREE2_POS_DELTAS) } else { 0u64 };
    // Skip inactive padding rows (`row >= n`, e.g., dynamic speculative verify rounds
    // with `live_rows < VERIFY_W`): downstream PLE consumers strictly clamp/guard on `n`.
    let pre_nv = n * 16;
    let avail = FUSED_CTAS - cta_base;
    let mut vb = cx.bx - cta_base;
    while vb < pre_nv {
        let row = vb / 16;
        let head = vb % 16;
        let (cur, q1, q2) = ple_trigram_toks(toks, row, p1, p2, tree2, tree_deltas);
        let (wrow, srow) = mg_ple_row_ptrs(cur, q1, q2, shard_w, shard_s, params, head);
        prefetch_l2_ple_row(wrow, srow);
        vb += avail;
    }
}

/// Phase B (Layer-0 idle CTAs `[cta_base .. FUSED_CTAS)`, parameterized `width`
/// in `1..=PRE_W_MAX`): executes prefill/verify gather concurrently with an
/// idle-CTA Layer-0 interval. Supports both `PR_MODE == 0` (HMM gather, verbatim
/// for `VERIFY_W = 8` / legacy `PRE_W = 16`, plus Wave-6 Tree-2 ancestor trigrams)
/// and `PR_MODE == 1` (packed-row VRAM dequant from `d_ple_raw[slot]`).
#[inline(always)]
pub unsafe fn run_pre_overlap_at_w(cx: &Ctx, cta_base: usize, width: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if cta_base >= FUSED_CTAS || cx.bx < cta_base {
        return;
    }
    let mode = cx.a64(PR_MODE);
    // In HMM mode (`mode == 0`), both the 16 B fast path (`tid < 32`) and unaligned
    // fallback (`tid < 20`) only touch warp 0; retiring warps 1..7 avoids redundant hashes.
    if mode == 0 && cx.tid >= 32 {
        return;
    }
    let mut args_u = cx.args;
    let mut w_u = width;
    let mut cb_u = cta_base as u32;
    let bx_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_u,
        out("=r") tid_u,
        inout("+l") args_u,
        inout("+r") w_u,
        inout("+r") cb_u,
        clobber("memory"),
    );
    let lcx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 1,
        args: args_u,
        aux: 0,
    };
    let mode = lcx.a64(PR_MODE);
    let n = lcx.a64(PR_N) as u32;
    if w_u == 0 || w_u > PRE_W_MAX || n == 0 || n > w_u {
        refuse_stamp_pre_at(&lcx, cb_u as usize);
        ptx_asm!("", clobber("memory"));
        return;
    }
    let stride = lcx.a64(PR_STRIDE) as usize;
    let emb = lcx.ap::<f32>(PR_EMB);
    if emb.is_null() || stride != PLE_GATHER_ROW_F32 {
        refuse_stamp_pre_at(&lcx, cb_u as usize);
        poison(emb);
        ptx_asm!("", clobber("memory"));
        return;
    }
    if mode == 1 {
        let raw_u = lcx.a64(PR_RAW_BUF);
        let params = lcx.ap::<u64>(PR_PARAMS) as *const u64;
        if raw_u == 0 || params.is_null() {
            refuse_stamp_pre_at(&lcx, cb_u as usize);
            poison(emb);
            ptx_asm!("", clobber("memory"));
            return;
        }
        let gscale = f32::from_bits(ple_ld_nc_u64(params.add(35) as *const u8) as u32);
        dequant_ple_raw_range(args_u, raw_u, n, cb_u, gscale);
        return;
    }
    if mode != 0 {
        refuse_stamp_pre_at(&lcx, cb_u as usize);
        poison(emb);
        ptx_asm!("", clobber("memory"));
        return;
    }
    let shard_w = lcx.ap::<u64>(PR_SHARD_W) as *const u64;
    let shard_s = lcx.ap::<u64>(PR_SHARD_S) as *const u64;
    let params = lcx.ap::<u64>(PR_PARAMS) as *const u64;
    let toks = lcx.ap::<u32>(PR_TOKS) as *const u32;
    if shard_w.is_null() || shard_s.is_null() || params.is_null() || toks.is_null() {
        refuse_stamp_pre_at(&lcx, cb_u as usize);
        poison(emb);
        ptx_asm!("", clobber("memory"));
        return;
    }
    if *shard_w == 0 {
        ptx_asm!("", clobber("memory"));
        return;
    }
    let prev = lcx.a64(PR_PREV);
    let p1 = prev as u32 as i32;
    let p2 = (prev >> 32) as u32 as i32;
    let tree2 = w_u <= super::fused::VERIFY_W
        && lcx.a64(B_ROW_META_PTR) == 0
        && (lcx.a64(TREE2_SPEC_MODE_FLAGS) & SPEC_FLAG_TREE2_VERIFY) != 0;
    let tree_deltas = if tree2 { lcx.a64(TREE2_POS_DELTAS) } else { 0u64 };
    // Skip inactive padding rows (`row >= n`, e.g., `live_rows < VERIFY_W = 8` in verify):
    // avoids wasted PCIe/HMM RAM reads & global stores for rows never read downstream.
    let pre_nv = (n as usize) * 16;
    let avail = FUSED_CTAS - (cb_u as usize);
    let mut vb = (bx_u as usize) - (cb_u as usize);
    while vb < pre_nv {
        let vb_next = vb + avail;
        if tid_u == 0 && vb_next < pre_nv {
            let nrow = vb_next / 16;
            let nhead = vb_next % 16;
            let (ncur, nq1, nq2) = ple_trigram_toks(toks, nrow, p1, p2, tree2, tree_deltas);
            let (nwrow, nsrow) =
                mg_ple_row_ptrs(ncur, nq1, nq2, shard_w, shard_s, params, nhead);
            prefetch_l2_ple_row(nwrow, nsrow);
        }
        let row = vb / 16;
        let head = vb % 16;
        let (cur, q1, q2) = ple_trigram_toks(toks, row, p1, p2, tree2, tree_deltas);
        let emb_row = lcx.ap_row::<f32>(PR_EMB, row as u32, (PLE_GATHER_ROW_F32 * 4) as u64);
        mg_ple_gather_vals(
            emb_row,
            cur,
            q1,
            q2,
            shard_w,
            shard_s,
            params,
            head,
            tid_u as usize,
            BLOCK,
        );
        vb = vb_next;
    }
    ptx_asm!("", clobber("memory"));
}


/// w-row twin of `run`. Wide-`W` (`1..=2048`) packed-row or HMM gather; 0 internal barriers.
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    if l != 1 || cx.is_barrier_walk() {
        return;
    }
    let n = cx.a64(PR_N) as usize;
    let mode = cx.a64(PR_MODE);
    let width = if mode != 0 || n > super::fused::PRE_W as usize {
        PRE_W_MAX
    } else {
        super::fused::PRE_W
    };
    run_pre_overlap_at_w(cx, 0, width);
}

// ===========================================================================
// Team 2 (`MULTISESS_BATCH_ABI_CONTRACT.md` §2.2): Multi-Session Batched PLE
// Gather (`M = 1..=16`, reading `prev_tok` / `prev2_tok` from `BatchRowMeta[r]`).
// ===========================================================================

/// Layer-0 idle-CTA HMM L2 prefetch for `fused_batch_decode` (`m_rows in 1..=16`,
/// `nv = m_rows * 16 <= 256` fits in 1 wave at `cta_base <= 120`, zero barriers, zero smem).
#[inline(always)]
pub unsafe fn prefetch_l0_batched(cx: &Ctx, cta_base: usize, m_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if m_rows == 0
        || m_rows > BATCH_MAX_ROWS
        || cta_base >= FUSED_CTAS
        || cx.bx < cta_base
        || cx.tid != 0
    {
        return;
    }
    let meta_base = cx.a64(B_ROW_META_PTR);
    let shard_w = cx.ap::<u64>(PR_SHARD_W) as *const u64;
    let shard_s = cx.ap::<u64>(PR_SHARD_S) as *const u64;
    let params = cx.ap::<u64>(PR_PARAMS) as *const u64;
    let toks = cx.ap::<u32>(PR_TOKS) as *const u32;
    if meta_base == 0
        || shard_w.is_null()
        || shard_s.is_null()
        || params.is_null()
        || toks.is_null()
    {
        refuse_stamp_pre_at(cx, cta_base);
        return;
    }
    if *shard_w == 0 {
        return;
    }
    let nv = m_rows as usize * 16;
    let avail = FUSED_CTAS - cta_base;
    let mut vb = cx.bx - cta_base;
    while vb < nv {
        let row = vb / 16;
        let head = vb % 16;
        let cur = *toks.add(row) as i32;
        let row_meta = meta_base + (row as u64) * META_STRIDE_BYTES;
        let q1 = *((row_meta + META_OFF_PREV_TOK) as *const u32) as i32;
        let q2 = *((row_meta + META_OFF_PREV2_TOK) as *const u32) as i32;
        let (wrow, srow) = mg_ple_row_ptrs(cur, q1, q2, shard_w, shard_s, params, head);
        prefetch_l2_ple_row(wrow, srow);
        vb += avail;
    }
}

/// Layer-0 idle-CTA HMM gather for `fused_batch_decode` (`m_rows in 1..=16`, `0 B` VRAM table):
/// reads `tok = d_tok_bank[r]`, `prev1 = meta[r].prev_tok`, `prev2 = meta[r].prev2_tok`.
#[inline(always)]
pub unsafe fn run_batched_overlap_at(cx: &Ctx, cta_base: usize, m_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    if cta_base >= FUSED_CTAS || cx.bx < cta_base || cx.tid >= 32 {
        return;
    }
    if m_rows == 0 || m_rows > BATCH_MAX_ROWS {
        refuse_stamp_pre_at(cx, cta_base);
        return;
    }
    let meta_base = cx.a64(B_ROW_META_PTR);
    let stride = cx.a64(PR_STRIDE) as usize;
    let emb = cx.ap::<f32>(PR_EMB);
    let shard_w = cx.ap::<u64>(PR_SHARD_W) as *const u64;
    let shard_s = cx.ap::<u64>(PR_SHARD_S) as *const u64;
    let params = cx.ap::<u64>(PR_PARAMS) as *const u64;
    let toks = cx.ap::<u32>(PR_TOKS) as *const u32;
    if meta_base == 0
        || emb.is_null()
        || shard_w.is_null()
        || shard_s.is_null()
        || params.is_null()
        || toks.is_null()
        || stride != PLE_GATHER_ROW_F32
    {
        refuse_stamp_pre_at(cx, cta_base);
        poison(emb);
        return;
    }
    if *shard_w == 0 {
        return;
    }
    let nv = m_rows as usize * 16;
    let avail = FUSED_CTAS - cta_base;
    let mut vb = cx.bx - cta_base;
    while vb < nv {
        let vb_next = vb + avail;
        if cx.tid == 0 && vb_next < nv {
            let nrow = vb_next / 16;
            let nhead = vb_next % 16;
            let ncur = *toks.add(nrow) as i32;
            let nrow_meta = meta_base + (nrow as u64) * META_STRIDE_BYTES;
            let nq1 = *((nrow_meta + META_OFF_PREV_TOK) as *const u32) as i32;
            let nq2 = *((nrow_meta + META_OFF_PREV2_TOK) as *const u32) as i32;
            let (nwrow, nsrow) =
                mg_ple_row_ptrs(ncur, nq1, nq2, shard_w, shard_s, params, nhead);
            prefetch_l2_ple_row(nwrow, nsrow);
        }
        let row = vb / 16;
        let head = vb % 16;
        let cur = *toks.add(row) as i32;
        let row_meta = meta_base + (row as u64) * META_STRIDE_BYTES;
        let q1 = *((row_meta + META_OFF_PREV_TOK) as *const u32) as i32;
        let q2 = *((row_meta + META_OFF_PREV2_TOK) as *const u32) as i32;
        let emb_row = cx.ap_row::<f32>(PR_EMB, row as u32, (stride * 4) as u64);
        mg_ple_gather_vals(
            emb_row, cur, q1, q2, shard_w, shard_s, params, head, cx.tid, BLOCK,
        );
        vb = vb_next;
    }
}
