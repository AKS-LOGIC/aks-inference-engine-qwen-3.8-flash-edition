// Stage `sample` (id S_SAMPLE = 20). Contract: ../fused.rs.
// Wave-8 Single-Path Native MXFP8 LM-Head (`A_W` `[248320, 2560]` E4M3 + `A_S` `[248320, 80]`
// UE8M0/32, ZERO BF16 fallbacks, ZERO sidecars):
//   1. Decode (`M = 1`): XOR-swizzled `sx_s` (`0`-way SMEM bank conflicts) + 2-row/warp
//      `LDG.256` (`w_ldg_v4_u64` + hardware `e4m3x4_to_f32x4_hw`, 5 loads/pair, 0 idle lanes)
//      + per-CTA exact Top-32 SMEM bitonic extract on `top_filter_active`.
//   2. Verify (`M <= 8`): native `QMMA.SF m16n8k32` Tensor Core reading `A_W`/`A_S`, Bank-1
//      E4M3 activation staging, ZERO inner CTA barriers, and Bank-0 SMEM Per-CTA Top-32
//      (`256 B/CTA/row` coalesced `st.global.cs`, eliminating `7.95 MB` uncoalesced writes).
//   3. Batch (`M <= 16`): dual-tile `lo8 + hi8` native `QMMA.SF m16n8k32` reading `A_W`/`A_S`,
//      with Bank-1 SMEM Per-CTA Top-32 for `M <= 8` (100% of Wave-8 serving sessions) and
//      exact `PART_CONTIG_TILE16` scratch for `M = 9..=16`.
use super::fused::{Ctx, FUSED_CTAS};
use super::*;

/// Original virtual-CTA grid: one vblock per 8 vocab rows (`248320 / 8 = 31040`).
pub const GRID: (u32, u32) = (BLOCKS, 1);
/// Original block was (256,1,1) = the fused CTA, so all threads run.
pub const BLOCK: usize = 256;
/// Number of per-CTA maxima emitted by `S_SAMPLE::run` (Two-Stage CTA-Fold -> `S_LM_REDUCE`).
pub const CTA_FOLD_SLOTS: usize = FUSED_CTAS;
/// SVAL[32] at 0..32, SIDX[32] at 32..64, staged `d_cur[0..2560]` at 64..2624.
pub const SH_F32: usize = 64 + 2560;

const VOCAB_ROWS: u32 = 248320;
const ROWS_PER_CTA: u32 = (BLOCK as u32) / 32;
const BLOCKS: u32 = VOCAB_ROWS / ROWS_PER_CTA;
/// Per-CTA Top-32 compact stride in `u32`/`f32` words inside existing logits scratch:
/// `[0..32)` descending `f32` vals + `[32..64)` corresponding `i32` vocab ids (`256 B/CTA/row`,
/// `376 * 64 = 24,064 << 248,320` words, `0 B` new VRAM, `0` ABI changes).
const CTA_TOP32_STRIDE_F32: u32 = 64;
const CTA_TOP32_MIN_VOCAB: u32 = (FUSED_CTAS as u32) * CTA_TOP32_STRIDE_F32;

const _: () = assert!(BLOCK == super::fused::FUSED_THREADS);
const _: () = assert!(ROWS_PER_CTA == 8);
const _: () = assert!(VOCAB_ROWS % ROWS_PER_CTA == 0);
const _: () = assert!(GRID.0 == BLOCKS);
const _: () = assert!(GRID.0 as u64 * ROWS_PER_CTA as u64 == VOCAB_ROWS as u64);
const _: () = assert!(BLOCKS == 31040);
const _: () = assert!(GRID.1 == 1);
const _: () = assert!(SH_F32 == 64 + 2560);
const _: () = assert!(SH_F32 <= super::fused::ARENA_WIRED_MAX);
const _: () = assert!(super::fused::FUSED_CTAS < GRID.0 as usize);
const _: () = assert!(CTA_FOLD_SLOTS == 376);
const _: () = assert!(CTA_TOP32_MIN_VOCAB == 24064 && CTA_TOP32_MIN_VOCAB <= VOCAB_ROWS);

const BASE: usize = super::fused::S_SAMPLE as usize * super::fused::ARG_STRIDE;
const A_W: usize = BASE + 0;
const A_S: usize = BASE + 1;
const A_X: usize = BASE + 2;
const A_BMAXV: usize = BASE + 3;
const A_BMAXI: usize = BASE + 4;
const A_VOCAB: usize = BASE + 5;
const A_DIM: usize = BASE + 6;
const A_STEP: usize = BASE + 7;
const A_LAST: usize = BASE + 8;
const A_SEED: usize = BASE + 9;
const A_TEMP: usize = BASE + 10;
const A_PENALTY: usize = BASE + 11;
const A_POSB: usize = BASE + 12;

// Verify-mode multi-row operand slots `[32..42)` inside `S_SAMPLE`.
const V_CUR: usize = BASE + 32;
const V_BMAXV: usize = BASE + 33;
const V_BMAXI: usize = BASE + 34;
const V_POSB: usize = BASE + 35;
const V_PREV_TOKS: usize = BASE + 36;
const V_LOGITS_OUT: usize = BASE + 37;
const V_STEP: usize = BASE + 38;
const V_SEED: usize = BASE + 39;
const V_TEMP: usize = BASE + 40;
const V_PENALTY: usize = BASE + 41;
const VERIFY_W: u32 = super::fused::VERIFY_ROWS_MAX;
const _: () = assert!(V_PENALTY - BASE < super::fused::ARG_STRIDE);

// Wave-6 Window-94 8-node Distinct-Child Gumbel-Tree ABI (`SPEC_FLAG_TREE2_VERIFY`).
const W94_SPEC_MODE_FLAGS: usize = 94 * super::fused::ARG_STRIDE + 50; // 6066
const SPEC_FLAG_COPY_INDEX_BYPASS: u64 = 1u64 << 3; // 8
const SPEC_FLAG_TREE2_VERIFY: u64 = 1u64 << 8; // 256
const W94_TREE2_POS_DELTAS: usize = 94 * super::fused::ARG_STRIDE + 61; // 6077
const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;
const VERIFY_PROP_TOKS_SLOT: usize = 37 * super::fused::ARG_STRIDE + 1; // 2369 (`d_tok_bank`)
const _: () = assert!(
    W94_SPEC_MODE_FLAGS == 6066
        && SPEC_FLAG_COPY_INDEX_BYPASS == 8
        && SPEC_FLAG_TREE2_VERIFY == 256
        && W94_TREE2_POS_DELTAS == 6077
        && VERIFY_PROP_TOKS_SLOT == 2369
);

// Multi-agent batched decode (`M = 1..=16`, Window 93 `5952..6015`).
const BATCH_MAX_ROWS: u32 = 16;
const BATCH_META_SID: usize = 93;
const B_META_BASE: usize = BATCH_META_SID * super::fused::ARG_STRIDE;
const B_ROW_META_PTR: usize = B_META_BASE + 0; // 5952: *const BatchRowMeta (16 x 64 B)
const B_LOGITS_OUT_PTR: usize = B_META_BASE + 5; // 5957: optional [M, VOCAB] logits / Top-32 scratch
const B_HEAD_MAXV_PTR: usize = B_META_BASE + 6; // 5958: [16, FUSED_CTAS] f32
const B_HEAD_MAXI_PTR: usize = B_META_BASE + 7; // 5959: [16, FUSED_CTAS] i32
const B_PENALTY_BITS: usize = B_META_BASE + 9; // 5961: f32::to_bits(default_penalty)
const META_STRIDE_BYTES: u64 = 64;
const META_OFF_PREV_TOK: u64 = 0x24;
const META_OFF_RNG_SEED: u64 = 0x2C;
const META_OFF_TEMP_BITS: u64 = 0x30;
const META_OFF_TOP_P_BF16: u64 = 0x34;
const META_OFF_TOP_K: u64 = 0x36;
const META_OFF_FLAGS: u64 = 0x3A;
const BATCH_ROW_DECODE: u16 = 1 << 1;
const BATCH_ROW_FINAL_PREFILL: u16 = 1 << 3;
const BATCH_ROW_HAS_PENALTY: u16 = 1 << 4;
const BATCH_ROW_GRAMMAR_MASK: u16 = 1 << 6;
const ROW_TOP_FILTER: u32 = 1u32 << 2;

// On-GPU Constrained Decoding Grammar Bitmask ABI (`30.31 KiB` = `7,760` u32 words/row).
const A_GRAMMAR_MASK_PTR: usize = BASE + 50; // 1330
const V_GRAMMAR_MASK_PTR: usize = BASE + 51; // 1331
const B_GRAMMAR_MASK_PTR: usize = B_META_BASE + 13; // 5965
const GRAMMAR_MASK_WORDS: usize = 7760;

// Wave-7 Fused In-Kernel Top-K / Top-P / Min-P + Coupled Gumbel-Max ABI.
const A_LOGITS_SCRATCH: usize = BASE + 52; // 1332
const A_TOPK: usize = BASE + 53; // 1333
const A_TOPP: usize = BASE + 54; // 1334
const A_MINP: usize = BASE + 55; // 1335
const V_TOPK: usize = BASE + 56; // 1336
const V_TOPP: usize = BASE + 57; // 1337
const V_MINP: usize = BASE + 58; // 1338
const V_PRESENCE_PTR: usize = BASE + 59; // 1339: *const u32 (7,760-word presence bitset, 0 = off)
const V_PRESENCE_PENALTY: usize = BASE + 60; // 1340: f32::to_bits(presence_penalty), 0 = off
const B_MIN_P_BITS: usize = B_META_BASE + 17; // 5969

// Decode `M = 1` Bank-0 SMEM layout (`13,184 B <= 24,576 B`):
//   [0..40)     `sval[0..8]` + `sidx[32..40]`
//   [48..58)    `SH_SAMP_OFF` staged sampler params (`sx_s - 64`)
//   [64..2624)  XOR-swizzled `sx_s` (`2560` f32 = `10,240 B`)
//   [2624..3296) `DECODE_SH_CTA_LOGITS` (`672` f32 = `2,688 B` for Per-CTA Top-32)
const SH_SAMP_OFF: usize = 48;
const SH_SAMP_BACK_BYTES: u32 = ((64 - SH_SAMP_OFF) * 4) as u32;
const DECODE_SH_CTA_LOGITS: usize = 64 + 2560; // 2624
const DECODE_CTA_MAX_ROWS: usize = 672;

// Verify `M <= 8` Bank-0 SMEM layout (`22,528 B <= 24,576 B`; Bank 1 holds E4M3 `V_CUR` `21,120 B`):
//   [0..64)      `VERIFY_FAST_SH_BEST_V` (`[8 warps][8 rows]`)
//   [64..128)    `VERIFY_FAST_SH_BEST_I` (`[8 warps][8 rows]`)
//   [128]        `VERIFY_FAST_SH_FLAG` (`u32`)
//   [132..140)   `VERIFY_FAST_SH_TGT` (`u32[8]`)
//   [144..160)   `VERIFY_FAST_SH_SAVE` (`4 x u64 + 8 x u32 = 64 B`)
//   [256..5632)  `VERIFY_SH_CTA_LOGITS` (`8 rows x 672 f32 = 21,504 B` for Per-CTA Top-32)
const CO_V_XN: usize = super::fused_st_collapse::A_XN + 32;
const CO_V_GATE: usize = super::fused_st_collapse::A_XN + 33;
const CO_V_CUR: usize = super::fused_st_collapse::A_XN + 34;
const CO_A_DIM: usize = super::fused_st_collapse::A_DIM;
const V_OFF_COLLAPSE_CTR: u64 = 1536;
const V_OFF_LM_ARR_CTR: u64 = 1664;
const VERIFY_FAST_SH_BEST_V: usize = 0;
const VERIFY_FAST_SH_BEST_I: usize = 64;
const VERIFY_FAST_SH_FLAG: usize = 128;
const VERIFY_FAST_SH_TGT: usize = 132;
const VERIFY_FAST_SH_SAVE: usize = 144;
const VERIFY_CTA_MAX_TILES: usize = 42; // ceil(ceil(248320/16) / 376) = ceil(15520 / 376) = 42
const VERIFY_CTA_ROW_STRIDE: usize = VERIFY_CTA_MAX_TILES * 16; // 672
const VERIFY_SH_CTA_LOGITS: usize = 256;
const VERIFY_SH_TOTAL_WORDS: usize = VERIFY_SH_CTA_LOGITS + 8 * VERIFY_CTA_ROW_STRIDE; // 5632

// Batch `M <= 16` Bank-0 (`22,784 B`) + Bank-1 (`21,120 B` for `hi8` OR `21,504 B` Top-32 when `M <= 8`):
//   Bank 0 [0..5280):    `lo8` E4M3 (`20,480 B`) + UE8M0 (`640 B`)
//   Bank 0 [5280..5408): `BATCH_MX_SH_META` (`16 x 8 u32 = 512 B`)
//   Bank 0 [5408..5440): `BATCH_MX_SH_SAVE` (`32 words = 128 B`)
//   Bank 0 [5440..5568): `BATCH_MX_SH_BEST_V` (`8 warps x 16 rows = 512 B`)
//   Bank 0 [5568..5696): `BATCH_MX_SH_BEST_I` (`8 warps x 16 rows = 512 B`)
const BATCH_MX_SH_META: usize = 5280;
const BATCH_MX_SH_SAVE: usize = BATCH_MX_SH_META + 16 * 8; // 5408
const BATCH_MX_SH_BEST_V: usize = BATCH_MX_SH_SAVE + 32; // 5440
const BATCH_MX_SH_BEST_I: usize = BATCH_MX_SH_BEST_V + 8 * 16; // 5568
const BATCH_MX_SH_TOTAL_WORDS: usize = BATCH_MX_SH_BEST_I + 8 * 16; // 5696

const _: () = assert!(
    B_ROW_META_PTR == 5952
        && B_LOGITS_OUT_PTR == 5957
        && B_HEAD_MAXV_PTR == 5958
        && B_HEAD_MAXI_PTR == 5959
        && B_PENALTY_BITS == 5961
        && B_GRAMMAR_MASK_PTR == 5965
        && B_MIN_P_BITS == 5969
        && A_GRAMMAR_MASK_PTR == 1330
        && V_GRAMMAR_MASK_PTR == 1331
        && GRAMMAR_MASK_WORDS * 32 == VOCAB_ROWS as usize
        && A_LOGITS_SCRATCH == 1332
        && A_TOPK == 1333
        && A_TOPP == 1334
        && A_MINP == 1335
        && V_LOGITS_OUT == 1317
        && V_TOPK == 1336
        && V_TOPP == 1337
        && V_MINP == 1338
        && V_PRESENCE_PTR == 1339
        && V_PRESENCE_PENALTY == 1340
        && V_PRESENCE_PENALTY - BASE < super::fused::ARG_STRIDE
        && META_OFF_TOP_P_BF16 == 0x34
        && META_OFF_TOP_K == 0x36
        && SH_SAMP_OFF >= 40
        && SH_SAMP_OFF + 10 <= 64
        && (SH_SAMP_OFF * 4) % 16 == 0
        && SH_SAMP_BACK_BYTES == 64
        && DECODE_SH_CTA_LOGITS + DECODE_CTA_MAX_ROWS <= super::fused::ARENA_WIRED_MAX
        && ((VOCAB_ROWS as usize / 2 + FUSED_CTAS - 1) / FUSED_CTAS) * 2 <= DECODE_CTA_MAX_ROWS
        && CO_V_XN == 2208
        && CO_V_GATE == 2209
        && CO_V_CUR == 2210
        && CO_A_DIM == 2179
        && V_OFF_COLLAPSE_CTR >= 384
        && V_OFF_LM_ARR_CTR + 128 <= 2048
        && VERIFY_FAST_SH_SAVE == 144
        && (VERIFY_FAST_SH_SAVE * 4) % 16 == 0
        && VERIFY_FAST_SH_SAVE + 16 <= VERIFY_SH_CTA_LOGITS
        && (((VOCAB_ROWS as usize + 15) / 16) + FUSED_CTAS - 1) / FUSED_CTAS <= VERIFY_CTA_MAX_TILES
        && VERIFY_SH_TOTAL_WORDS == 5632
        && VERIFY_SH_TOTAL_WORDS <= super::fused::ARENA_WIRED_MAX
        && VERIFY_SH_TOTAL_WORDS <= super::fused::SH_F32
        && 8 * VERIFY_CTA_ROW_STRIDE <= super::fused::SH_VERIFY_EXT_F32
        && BATCH_MX_SH_META * 4 == 80 * 256 + 8 * 80
        && (BATCH_MX_SH_META * 4) % 16 == 0
        && (BATCH_MX_SH_SAVE * 4) % 16 == 0
        && BATCH_MX_SH_TOTAL_WORDS == 5696
        && BATCH_MX_SH_TOTAL_WORDS <= super::fused::ARENA_WIRED_MAX
        && BATCH_MX_SH_TOTAL_WORDS <= super::fused::SH_F32
        && 80 * 256 + 8 * 80 <= super::fused::SH_VERIFY_EXT_F32 * 4
);

/// `< 7 ns` L2-resident grammar bitmask check (`0 B` SMEM, `0`-ULP when `mask_row.is_null()`).
#[inline(always)]
unsafe fn grammar_token_allowed(mask_row: *const u32, v: u32) -> bool {
    if mask_row.is_null() {
        return true;
    }
    let word = *mask_row.add((v >> 5) as usize);
    ((word >> (v & 31)) & 1) != 0
}

#[inline(always)]
fn gumbel_noise(seed: u32, step: u32, v: u32) -> f32 {
    let premixed = seed
        .wrapping_mul(1664525)
        .wrapping_add(step.wrapping_mul(1013904223));
    gumbel_noise_premixed(premixed, v)
}

#[inline(always)]
fn gumbel_noise_premixed(premixed_seed: u32, v: u32) -> f32 {
    let mut x = premixed_seed.wrapping_add(v.wrapping_mul(2654435761));
    x ^= x >> 16;
    x = x.wrapping_mul(2246822519);
    x ^= x >> 13;
    x = x.wrapping_mul(3266489917);
    x ^= x >> 16;
    let u = ((x >> 8) as f32) * (1.0 / 16777216.0);
    let u = if u > 1e-7 { u } else { 1e-7 };
    -((-u.ln()).ln())
}

/// 32 B Blackwell `LDG.256` weight load (`ld.global.nc.L1::no_allocate.v4.b64`).
#[inline(always)]
unsafe fn w_ldg_v4_u64(p: *const u32) -> (u64, u64, u64, u64) {
    let (q0, q1, q2, q3): (u64, u64, u64, u64);
    cuda_device::ptx_asm!(
        "ld.global.nc.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];",
        out("=l") q0,
        out("=l") q1,
        out("=l") q2,
        out("=l") q3,
        in("l") p as u64,
    );
    (q0, q1, q2, q3)
}

/// Read-only 1 B global non-coherent load (`ld.global.nc.u8`) for UE8M0 group scales.
#[inline(always)]
unsafe fn ld_nc_u8(p: *const u8) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_hw(w_u32: u32) -> (f32, f32, f32, f32) {
    let (fa, fb, fc, fd): (f32, f32, f32, f32);
    cuda_device::ptx_asm!(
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
        in("r") w_u32,
    );
    (fa, fb, fc, fd)
}

/// Raw-`u64` single-row 32-element E4M3 x FP32 unscaled dot product against XOR-swizzled
/// SMEM `sx_s` (`0`-way SMEM bank conflicts, unpacks at consumption time).
#[inline(always)]
unsafe fn dot32_e4m3_sh_u64(x_base: u32, sx16: u32, w: (u64, u64, u64, u64)) -> f32 {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0 as u32);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step!(1u32, (w.0 >> 32) as u32);
    step!(2u32, w.1 as u32);
    step!(3u32, (w.1 >> 32) as u32);
    step!(4u32, w.2 as u32);
    step!(5u32, (w.2 >> 32) as u32);
    step!(6u32, w.3 as u32);
    step!(7u32, (w.3 >> 32) as u32);
    d_lo + d_hi
}

/// Streaming L1-bypass 4 B global store (`st.global.cs.u32`) for coalesced Per-CTA Top-32 emits.
#[inline(always)]
unsafe fn st_cs_u32(p: *mut u32, v: u32) {
    cuda_device::ptx_asm!(
        "st.global.cs.u32 [%0], %1;",
        in("l") p as u64,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn st_global_u64(ptr: *mut u64, val: u64) {
    cuda_device::ptx_asm!(
        "st.global.u64 [%0], %1;",
        in("l") ptr as u64,
        in("l") val,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn atom_add_release_u64(ptr: *mut u64, val: u64) -> u64 {
    let old: u64;
    cuda_device::ptx_asm!(
        "atom.release.gpu.global.add.u64 %0, [%1], %2;",
        out("=l") old,
        in("l") ptr as u64,
        in("l") val,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn atom_add_release_u32(ptr: *mut u32, val: u32) -> u32 {
    let old: u32;
    cuda_device::ptx_asm!(
        "atom.release.gpu.global.add.u32 %0, [%1], %2;",
        out("=r") old,
        in("l") ptr as u64,
        in("r") val,
        clobber("memory"),
    );
    old
}

#[inline(always)]
unsafe fn v_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") p as u64,
    );
    v
}

#[inline(always)]
unsafe fn v_red_release_gpu_add_u32(p: *mut u32) {
    cuda_device::ptx_asm!(
        "red.release.gpu.global.add.u32 [%0], 1;",
        in("l") p as u64,
        clobber("memory"),
    );
}

// ============================================================================
// Exact 1-Warp Per-CTA Bitonic Top-32 Extractor (`0` `.local`, ~12 GPRs)
// ============================================================================

/// Strict total order `(val DESC, idx ASC)` with canonical invalid sentinel `(NEG_INFINITY, -1)`.
#[inline(always)]
fn top32_better(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
    if ia < 0 {
        false
    } else if ib < 0 {
        true
    } else {
        va > vb || (va == vb && ia < ib)
    }
}

#[inline(always)]
unsafe fn bitonic_cmpxchg(v: f32, i: i32, mask: u32, want_better: bool) -> (f32, i32) {
    let ov = warp::shuffle_xor_f32(v, mask);
    let oi = warp::shuffle_xor(i as u32, mask) as i32;
    let peer_better = top32_better(ov, oi, v, i);
    let self_better = top32_better(v, i, ov, oi);
    if (want_better && peer_better) || (!want_better && self_better) {
        (ov, oi)
    } else {
        (v, i)
    }
}

/// 5-step bitonic merge sorting a 32-lane bitonic warp into exact descending order
/// (`lane 0 >= lane 1 >= ... >= lane 31` under `top32_better`).
#[inline(always)]
unsafe fn bitonic_merge_desc_32(mut v: f32, mut i: i32, lane: u32) -> (f32, i32) {
    (v, i) = bitonic_cmpxchg(v, i, 16, (lane & 16) == 0);
    (v, i) = bitonic_cmpxchg(v, i, 8, (lane & 8) == 0);
    (v, i) = bitonic_cmpxchg(v, i, 4, (lane & 4) == 0);
    (v, i) = bitonic_cmpxchg(v, i, 2, (lane & 2) == 0);
    bitonic_cmpxchg(v, i, 1, (lane & 1) == 0)
}

/// 15-step Batcher bitonic sort ordering a 32-lane warp ascending (`lane 0 <= ... <= lane 31`).
#[inline(always)]
unsafe fn bitonic_sort_asc_32(mut v: f32, mut i: i32, lane: u32) -> (f32, i32) {
    let d2 = (lane & 2) != 0;
    (v, i) = bitonic_cmpxchg(v, i, 1, ((lane & 1) != 0) ^ d2);

    let d4 = (lane & 4) != 0;
    (v, i) = bitonic_cmpxchg(v, i, 2, ((lane & 2) != 0) ^ d4);
    (v, i) = bitonic_cmpxchg(v, i, 1, ((lane & 1) != 0) ^ d4);

    let d8 = (lane & 8) != 0;
    (v, i) = bitonic_cmpxchg(v, i, 4, ((lane & 4) != 0) ^ d8);
    (v, i) = bitonic_cmpxchg(v, i, 2, ((lane & 2) != 0) ^ d8);
    (v, i) = bitonic_cmpxchg(v, i, 1, ((lane & 1) != 0) ^ d8);

    let d16 = (lane & 16) != 0;
    (v, i) = bitonic_cmpxchg(v, i, 8, ((lane & 8) != 0) ^ d16);
    (v, i) = bitonic_cmpxchg(v, i, 4, ((lane & 4) != 0) ^ d16);
    (v, i) = bitonic_cmpxchg(v, i, 2, ((lane & 2) != 0) ^ d16);
    (v, i) = bitonic_cmpxchg(v, i, 1, ((lane & 1) != 0) ^ d16);

    (v, i) = bitonic_cmpxchg(v, i, 16, (lane & 16) != 0);
    (v, i) = bitonic_cmpxchg(v, i, 8, (lane & 8) != 0);
    (v, i) = bitonic_cmpxchg(v, i, 4, (lane & 4) != 0);
    (v, i) = bitonic_cmpxchg(v, i, 2, (lane & 2) != 0);
    bitonic_cmpxchg(v, i, 1, (lane & 1) != 0)
}

/// Extracts the exact descending-sorted Top-32 `(val, idx)` pairs from SMEM `sh_row[0..n_elems]`
/// (vocab ids `v_base + pos`) in a single 32-lane warp pass with ballot fast-skip.
#[inline(always)]
unsafe fn extract_smem_top32_warp(
    sh_row: *const f32,
    n_elems: u32,
    v_base: u32,
    lane: u32,
) -> (f32, i32) {
    let mut top_v = f32::NEG_INFINITY;
    let mut top_i = -1i32;
    let mut off = 0u32;
    while off < n_elems {
        let pos = off + lane;
        let (mut cand_v, mut cand_i) = if pos < n_elems {
            let v = *sh_row.add(pos as usize);
            if v > f32::NEG_INFINITY {
                (v, (v_base + pos) as i32)
            } else {
                (f32::NEG_INFINITY, -1i32)
            }
        } else {
            (f32::NEG_INFINITY, -1i32)
        };
        let min_v = warp::shuffle_f32(top_v, 31);
        let min_i = warp::shuffle(top_i as u32, 31) as i32;
        let beats = cand_i >= 0 && top32_better(cand_v, cand_i, min_v, min_i);
        if warp::ballot(beats) != 0 {
            (cand_v, cand_i) = bitonic_sort_asc_32(cand_v, cand_i, lane);
            if top32_better(cand_v, cand_i, top_v, top_i) {
                top_v = cand_v;
                top_i = cand_i;
            }
            (top_v, top_i) = bitonic_merge_desc_32(top_v, top_i, lane);
        }
        off += 32;
    }
    (top_v, top_i)
}

#[inline(always)]
unsafe fn fold_one_into_top32_warp(
    top_v: f32,
    top_i: i32,
    val: f32,
    idx: i32,
    lane: u32,
) -> (f32, i32) {
    let min_v = warp::shuffle_f32(top_v, 31);
    let min_i = warp::shuffle(top_i as u32, 31) as i32;
    if idx >= 0 && val > f32::NEG_INFINITY && top32_better(val, idx, min_v, min_i) {
        let (v, i) = if lane == 31 {
            (val, idx)
        } else {
            (top_v, top_i)
        };
        bitonic_merge_desc_32(v, i, lane)
    } else {
        (top_v, top_i)
    }
}

/// Coalesced streaming write (`2 x 128 B` cache lines per CTA) of Per-CTA Top-32 `(val, idx)`.
#[inline(always)]
unsafe fn emit_top32_warp(
    dst_row_u32: *mut u32,
    bx_u: u32,
    top_v: f32,
    top_i: i32,
    lane: u32,
) {
    let dst = dst_row_u32.add((bx_u as usize) * (CTA_TOP32_STRIDE_F32 as usize));
    st_cs_u32(dst.add(lane as usize), top_v.to_bits());
    st_cs_u32(dst.add(32 + (lane as usize)), top_i as u32);
}

// ============================================================================
// Wave-7 Top-Filter Helpers & Staged Sampler Parameters
// ============================================================================

#[inline(always)]
fn norm_top_k(raw: u64) -> u32 {
    if raw > 32 { 32u32 } else { raw as u32 }
}

#[inline(always)]
fn norm_top_p(bits: u32) -> f32 {
    if bits == 0 {
        return 1.0f32;
    }
    let p = f32::from_bits(bits);
    if p > 0.0f32 && p < 1.0f32 { p } else { 1.0f32 }
}

#[inline(always)]
fn norm_min_p(bits: u32) -> f32 {
    if bits == 0 {
        return 0.0f32;
    }
    let m = f32::from_bits(bits);
    if m > 0.0f32 && m < 1.0f32 { m } else { 0.0f32 }
}

#[inline(always)]
fn top_filter_active(temp: f32, logits_u: u64, top_k: u32, top_p: f32, min_p: f32) -> bool {
    temp > 0.0f32
        && logits_u != 0
        && (top_k > 0 || (top_p > 0.0f32 && top_p < 1.0f32) || (min_p > 0.0f32 && min_p < 1.0f32))
}

#[inline(always)]
unsafe fn decode_filt_logits_ptr(args_u: u64, temperature: f32) -> *mut f32 {
    if args_u == 0 || !(temperature > 0.0f32) {
        return core::ptr::null_mut();
    }
    let logits_u = *((args_u + A_LOGITS_SCRATCH as u64 * 8) as *const u64);
    if logits_u == 0 {
        return core::ptr::null_mut();
    }
    let top_k = norm_top_k(*((args_u + A_TOPK as u64 * 8) as *const u64));
    let top_p = norm_top_p(*((args_u + A_TOPP as u64 * 8) as *const u64) as u32);
    let min_p = norm_min_p(*((args_u + A_MINP as u64 * 8) as *const u64) as u32);
    if top_filter_active(temperature, logits_u, top_k, top_p, min_p) {
        logits_u as *mut f32
    } else {
        core::ptr::null_mut()
    }
}

#[inline(always)]
unsafe fn verify_top_filter_on(r_args: u64, logits_base: *mut f32, temperature: f32) -> bool {
    if r_args == 0 || logits_base.is_null() || !(temperature > 0.0f32) {
        return false;
    }
    let top_k = norm_top_k(*((r_args + V_TOPK as u64 * 8) as *const u64));
    let top_p = norm_top_p(*((r_args + V_TOPP as u64 * 8) as *const u64) as u32);
    let min_p = norm_min_p(*((r_args + V_MINP as u64 * 8) as *const u64) as u32);
    top_filter_active(temperature, logits_base as u64, top_k, top_p, min_p)
}

#[inline(always)]
unsafe fn load_sample_params(args_u: u64, dt_u: u64) -> (u32, u32, u32, f32, f32) {
    let w_step = *((args_u + A_STEP as u64 * 8) as *const u64) as u32;
    let w_last = *((args_u + A_LAST as u64 * 8) as *const u64) as u32;
    let w_seed = *((args_u + A_SEED as u64 * 8) as *const u64) as u32;
    let w_temp = *((args_u + A_TEMP as u64 * 8) as *const u64) as u32;
    let w_pen = *((args_u + A_PENALTY as u64 * 8) as *const u64) as u32;
    if w_step | w_last | w_seed | w_temp | w_pen == 0 {
        let su = mg_ptr(dt_u as *const u64, MG_D_SAMP_U32) as *const u32;
        let sf = mg_ptr(dt_u as *const u64, MG_D_SAMP_F32) as *const f32;
        (*su, *su.add(1), *su.add(2), *sf, *sf.add(1))
    } else {
        (
            w_step,
            w_last,
            w_seed,
            f32::from_bits(w_temp),
            f32::from_bits(w_pen),
        )
    }
}

/// Stages sampler scalars + premixed Gumbel seed + `grammar_mask` + `filt_logits_u` + `dt_u` ONCE
/// per CTA (`tid == 0`, prior to Phase-1 `bar.sync 0`) into SMEM `sx_s - 64` (`cx.sh_f32(48..58)`).
#[inline(always)]
unsafe fn stage_sample_params_smem(mut args_u: u64, mut dt_u: u64, mut sx_s: u32) {
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") sx_s,
        clobber("memory"),
    );
    let (step, last, seed, temperature, penalty) = load_sample_params(args_u, dt_u);
    let grammar_mask = *((args_u + A_GRAMMAR_MASK_PTR as u64 * 8) as *const u64);
    let filt_logits_u = decode_filt_logits_ptr(args_u, temperature) as u64;
    if filt_logits_u != 0 {
        let vocab_u = *((args_u + A_VOCAB as u64 * 8) as *const u64) as u32;
        if vocab_u < CTA_TOP32_MIN_VOCAB || vocab_u > VOCAB_ROWS {
            super::refuse_trap();
        }
    }
    let premixed_seed = seed
        .wrapping_mul(1664525)
        .wrapping_add(step.wrapping_mul(1013904223));
    let sp = sx_s.wrapping_sub(SH_SAMP_BACK_BYTES);
    cuda_device::ptx_asm!(
        "st.shared.v4.b32 [%0], {%1,%2,%3,%4};",
        in("r") sp,
        in("r") premixed_seed,
        in("r") last,
        in("r") temperature.to_bits(),
        in("r") penalty.to_bits(),
        clobber("memory"),
    );
    cuda_device::ptx_asm!(
        "st.shared.b64 [%0+16], %1;",
        in("r") sp,
        in("l") grammar_mask,
        clobber("memory"),
    );
    cuda_device::ptx_asm!(
        "st.shared.b64 [%0+24], %1;",
        in("r") sp,
        in("l") filt_logits_u,
        clobber("memory"),
    );
    cuda_device::ptx_asm!(
        "st.shared.b64 [%0+32], %1;",
        in("r") sp,
        in("l") dt_u,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn sample_score_one_decode(
    total: f32,
    r: u32,
    r_start: u32,
    grammar_mask: *const u32,
    filt_on: bool,
    sh_cta_logits: *mut f32,
    last: u32,
    penalty: f32,
    temperature: f32,
    premixed_seed: u32,
    warp_best_v: &mut f32,
    warp_best_i: &mut i32,
) {
    if grammar_token_allowed(grammar_mask, r) {
        let mut s = total;
        if r == last {
            s -= penalty;
        }
        if filt_on {
            *sh_cta_logits.add((r - r_start) as usize) = s;
        } else if temperature > 0.0 {
            s = s / temperature + gumbel_noise_premixed(premixed_seed, r);
        }
        if !s.is_nan()
            && (*warp_best_i < 0
                || s > *warp_best_v
                || (s == *warp_best_v && (r as i32) < *warp_best_i))
        {
            *warp_best_v = s;
            *warp_best_i = r as i32;
        }
    } else if filt_on {
        *sh_cta_logits.add((r - r_start) as usize) = f32::NEG_INFINITY;
    }
}

#[inline(always)]
unsafe fn sample_score_pair_lane0(
    mut sx_s: u32,
    sh_cta_logits: *mut f32,
    total0: f32,
    mut rr0: u32,
    total1: f32,
    mut rr1: u32,
    r_start: u32,
    warp_best_v: &mut f32,
    warp_best_i: &mut i32,
) {
    cuda_device::ptx_asm!(
        "",
        inout("+r") sx_s,
        inout("+r") rr0,
        inout("+r") rr1,
    );
    let sp = sx_s.wrapping_sub(SH_SAMP_BACK_BYTES);
    let (premixed_seed, last, temp_bits, pen_bits): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];",
        out("=r") premixed_seed,
        out("=r") last,
        out("=r") temp_bits,
        out("=r") pen_bits,
        in("r") sp,
    );
    let gmask_u: u64;
    cuda_device::ptx_asm!(
        "ld.shared.b64 %0, [%1+16];",
        out("=l") gmask_u,
        in("r") sp,
    );
    let fl_u: u64;
    cuda_device::ptx_asm!(
        "ld.shared.b64 %0, [%1+24];",
        out("=l") fl_u,
        in("r") sp,
    );
    let grammar_mask = gmask_u as *const u32;
    let filt_on = fl_u != 0;
    let temperature = f32::from_bits(temp_bits);
    let penalty = f32::from_bits(pen_bits);
    sample_score_one_decode(
        total0,
        rr0,
        r_start,
        grammar_mask,
        filt_on,
        sh_cta_logits,
        last,
        penalty,
        temperature,
        premixed_seed,
        warp_best_v,
        warp_best_i,
    );
    sample_score_one_decode(
        total1,
        rr1,
        r_start,
        grammar_mask,
        filt_on,
        sh_cta_logits,
        last,
        penalty,
        temperature,
        premixed_seed,
        warp_best_v,
        warp_best_i,
    );
}

#[inline(always)]
unsafe fn sample_score_odd_lane0(
    mut sx_s: u32,
    total: f32,
    mut rr: u32,
    warp_best_v: &mut f32,
    warp_best_i: &mut i32,
) -> (f32, i32) {
    cuda_device::ptx_asm!("", inout("+r") sx_s, inout("+r") rr);
    let sp = sx_s.wrapping_sub(SH_SAMP_BACK_BYTES);
    let (premixed_seed, last, temp_bits, pen_bits): (u32, u32, u32, u32);
    cuda_device::ptx_asm!(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];",
        out("=r") premixed_seed,
        out("=r") last,
        out("=r") temp_bits,
        out("=r") pen_bits,
        in("r") sp,
    );
    let gmask_u: u64;
    cuda_device::ptx_asm!("ld.shared.b64 %0, [%1+16];", out("=l") gmask_u, in("r") sp);
    let fl_u: u64;
    cuda_device::ptx_asm!("ld.shared.b64 %0, [%1+24];", out("=l") fl_u, in("r") sp);
    let grammar_mask = gmask_u as *const u32;
    let filt_on = fl_u != 0;
    let temperature = f32::from_bits(temp_bits);
    let penalty = f32::from_bits(pen_bits);
    if grammar_token_allowed(grammar_mask, rr) {
        let mut s = total;
        if rr == last {
            s -= penalty;
        }
        if !filt_on && temperature > 0.0 {
            s = s / temperature + gumbel_noise_premixed(premixed_seed, rr);
        }
        if !s.is_nan()
            && (*warp_best_i < 0
                || s > *warp_best_v
                || (s == *warp_best_v && (rr as i32) < *warp_best_i))
        {
            *warp_best_v = s;
            *warp_best_i = rr as i32;
        }
        if s > f32::NEG_INFINITY {
            (s, rr as i32)
        } else {
            (f32::NEG_INFINITY, -1i32)
        }
    } else {
        (f32::NEG_INFINITY, -1i32)
    }
}

// ============================================================================
// Wave-0 Preloaders (Native MXFP8 `A_W` / `A_S`)
// ============================================================================

#[derive(Clone, Copy)]
pub(crate) struct LmWave0Preload {
    pub(crate) valid: bool,
    pub(crate) w0a: (u64, u64, u64, u64),
    pub(crate) w0b: (u64, u64, u64, u64),
    pub(crate) w1a: (u64, u64, u64, u64),
    pub(crate) w1b: (u64, u64, u64, u64),
}

impl LmWave0Preload {
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self {
            valid: false,
            w0a: (0, 0, 0, 0),
            w0b: (0, 0, 0, 0),
            w1a: (0, 0, 0, 0),
            w1b: (0, 0, 0, 0),
        }
    }
}

/// Pre-issues native MXFP8 Decode Wave-0 (`w0a, w0b, w1a, w1b`: `4 x LDG.256`) across `T2` +
/// `S_COLLAPSE`, plus L2 prefetches Chunk-2 (`2048..2560`) and UE8M0 scales.
#[inline(always)]
pub(crate) unsafe fn preload_lm_wave0(cx: &Ctx) -> LmWave0Preload {
    if cx.is_barrier_walk() || cx.args == 0 || cx.bx >= FUSED_CTAS {
        return LmWave0Preload::empty();
    }
    let args_u = cx.args;
    let head_w_u = *((args_u + A_W as u64 * 8) as *const u64);
    let head_s_u = *((args_u + A_S as u64 * 8) as *const u64);
    let dim = *((args_u + A_DIM as u64 * 8) as *const u64) as i32;
    let vocab = *((args_u + A_VOCAB as u64 * 8) as *const u64) as i32;
    if head_w_u == 0
        || head_s_u == 0
        || (head_w_u & 31) != 0
        || (head_s_u & 3) != 0
        || dim != 2560
        || vocab <= 0
    {
        return LmWave0Preload::empty();
    }
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let lane = tid_u & 31;
    let warp = tid_u >> 5;
    let total_pairs = (vocab as u32) >> 1;
    let p_s = ((bx_u as u64 * total_pairs as u64) / FUSED_CTAS as u64) as u32;
    let p_e = (((bx_u + 1) as u64 * total_pairs as u64) / FUSED_CTAS as u64) as u32;
    let p0 = p_s + warp;
    if p0 >= p_e {
        return LmWave0Preload::empty();
    }
    let head_w = head_w_u as *const u8;
    let head_s = head_s_u as *const u8;
    let r0 = (p0 << 1) as usize;
    let pf_w = head_w.add(r0 * 2560 + ((lane as usize) << 5));
    let w0a = w_ldg_v4_u64(pf_w as *const u32);
    let w0b = w_ldg_v4_u64(pf_w.add(2560) as *const u32);
    let w1a = w_ldg_v4_u64(pf_w.add(1024) as *const u32);
    let w1b = w_ldg_v4_u64(pf_w.add(2560 + 1024) as *const u32);
    if lane == 0 {
        let w2_base = head_w.add(r0 * 2560 + 2048);
        super::prefetch_wt_l2_4x(w2_base);
        super::prefetch_wt_l2_4x(w2_base.add(2560));
        super::prefetch_wt_l2(head_s.add(r0 * 80));
        super::prefetch_wt_l2(head_s.add((r0 + 1) * 80));
    }
    LmWave0Preload {
        valid: true,
        w0a,
        w0b,
        w1a,
        w1b,
    }
}

/// Pre-issues native MXFP8 Verify Wave-0 (`2 x w_ldg_v4_u64` + `tc_ld_nc_u32` scale + `4x` L2
/// lookahead) directly from native `A_W`/`A_S` (`17` live GPRs across `HC_head` + `FUSE_COLLAPSE`).
#[inline(always)]
pub(crate) unsafe fn preload_verify_lm_wave0(cx: &Ctx) -> LmWave0Preload {
    if cx.is_barrier_walk() || cx.args == 0 || cx.bx >= FUSED_CTAS {
        return LmWave0Preload::empty();
    }
    let args_u = cx.args;
    let head_w_u = *((args_u + A_W as u64 * 8) as *const u64);
    let head_s_u = *((args_u + A_S as u64 * 8) as *const u64);
    let dim = *((args_u + A_DIM as u64 * 8) as *const u64) as i32;
    let vocab = *((args_u + A_VOCAB as u64 * 8) as *const u64) as i32;
    let v_cur_u = *((args_u + V_CUR as u64 * 8) as *const u64);
    if head_w_u == 0
        || head_s_u == 0
        || (head_w_u & 31) != 0
        || (head_s_u & 3) != 0
        || dim != 2560
        || vocab <= 0
        || v_cur_u == 0
        || (v_cur_u & 15) != 0
    {
        return LmWave0Preload::empty();
    }
    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let lane = tid_u & 31;
    let warp = tid_u >> 5;
    let rr = lane >> 2;
    let q = lane & 3;
    let vocab_u = vocab as u32;
    let total_tiles = (vocab_u + 15) >> 4;
    let t_s = ((bx_u as u64 * total_tiles as u64) / FUSED_CTAS as u64) as u32;
    let t_e = (((bx_u + 1) as u64 * total_tiles as u64) / FUSED_CTAS as u64) as u32;
    let t0 = t_s + warp;
    if t0 >= t_e {
        return LmWave0Preload::empty();
    }
    let v0 = t0 << 4;
    let v_max = vocab_u - 1;
    let r0 = if v0 + rr < vocab_u { v0 + rr } else { v_max };
    let r1 = if v0 + rr + 8 < vocab_u {
        v0 + rr + 8
    } else {
        v_max
    };
    let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
    let r_sc = if v0 + sfa_lo < vocab_u {
        v0 + sfa_lo
    } else {
        v_max
    };
    let mx_w = head_w_u as *const u8;
    let mx_s = head_s_u as *const u8;
    let pf0 = mx_w.add((r0 as usize) * 2560 + ((q as usize) << 5));
    let pf1 = mx_w.add((r1 as usize) * 2560 + ((q as usize) << 5));
    let w0a = w_ldg_v4_u64(pf0 as *const u32);
    let w0b = w_ldg_v4_u64(pf1 as *const u32);
    let sc0 = super::tc_ld_nc_u32(mx_s.add((r_sc as usize) * 80) as *const u32);
    if q == 0 {
        super::prefetch_wt_l2_4x(pf0.add(128));
        super::prefetch_wt_l2_4x(pf1.add(128));
    }
    LmWave0Preload {
        valid: true,
        w0a,
        w0b,
        w1a: (sc0 as u64, 0, 0, 0),
        w1b: (0, 0, 0, 0),
    }
}

// ============================================================================
// Decode `M = 1` Native MXFP8 `LDG.256` Pipeline (`dim = 2560`, 0 idle lanes)
// ============================================================================

#[inline(always)]
unsafe fn head_sample_mxfp8_2560_pipe_impl<const HAS_PRELOAD: bool>(
    cx: &Ctx,
    mut args_u: u64,
    mut sx_s: u32,
    mut bx_u: u32,
    mut tid_u: u32,
    preload: LmWave0Preload,
) -> (f32, i32) {
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") sx_s,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    let mut warp_best_v = f32::NEG_INFINITY;
    let mut warp_best_i = -1i32;

    let lane = tid_u & 31;
    let warp = tid_u >> 5;
    let sx16 = (lane & 7) << 4;
    let x_base0 = sx_s + (lane << 7);
    let x_base1 = sx_s + ((32 + lane) << 7);
    let is_hi_half = lane >= 16;
    let l16 = lane & 15;
    let x_base2 = sx_s + ((64 + l16) << 7);

    // 1. Balanced static CTA-contiguous 2-row/warp MXFP8 `LDG.256` loop covering `[0, vocab & !1)`.
    {
        let vocab_u = *((args_u + A_VOCAB as u64 * 8) as *const u64) as u32;
        let total_pairs = vocab_u >> 1;
        let p_s = ((bx_u as u64 * total_pairs as u64) / FUSED_CTAS as u64) as u32;
        let p_e = (((bx_u + 1) as u64 * total_pairs as u64) / FUSED_CTAS as u64) as u32;
        let r_start = p_s << 1;
        let p0 = p_s + warp;
        if p0 < p_e {
            const PAIR_STRIDE_W: usize = 16 * 2560;
            const PAIR_STRIDE_S: usize = 16 * 80;
            let head_w = *((args_u + A_W as u64 * 8) as *const u64) as *const u8;
            let head_s = *((args_u + A_S as u64 * 8) as *const u64) as *const u8;
            let sh_cta_logits = cx.sh_f32(DECODE_SH_CTA_LOGITS);
            let mut rem = ((p_e - 1 - p0) >> 3) + 1;
            let mut r0 = p0 << 1;
            let mut pw = head_w.add((r0 as usize) * 2560 + ((lane as usize) << 5));
            let mut ps = head_s.add((r0 as usize) * 80 + (lane as usize));
            let w2_rel: usize = if is_hi_half { 2560 + 2048 } else { 2048 } + ((l16 as usize) << 5);
            let s2_rel: usize = if is_hi_half { 80 + 64 } else { 64 } + (l16 as usize);
            let mut pw2 = head_w.add((r0 as usize) * 2560 + w2_rel);
            let mut ps2 = head_s.add((r0 as usize) * 80 + s2_rel);

            let (mut w0a, mut w0b, mut w1a, mut w1b) = if HAS_PRELOAD && preload.valid {
                (preload.w0a, preload.w0b, preload.w1a, preload.w1b)
            } else {
                (
                    w_ldg_v4_u64(pw as *const u32),
                    w_ldg_v4_u64(pw.add(2560) as *const u32),
                    w_ldg_v4_u64(pw.add(1024) as *const u32),
                    w_ldg_v4_u64(pw.add(2560 + 1024) as *const u32),
                )
            };
            let mut s0a = ld_nc_u8(ps);
            let mut s0b = ld_nc_u8(ps.add(80));
            let mut s1a = ld_nc_u8(ps.add(32));
            let mut s1b = ld_nc_u8(ps.add(80 + 32));

            while rem > 0 {
                let w2 = w_ldg_v4_u64(pw2 as *const u32);
                let s2 = ld_nc_u8(ps2);

                let d0a = dot32_e4m3_sh_u64(x_base0, sx16, w0a);
                let d0b = dot32_e4m3_sh_u64(x_base0, sx16, w0b);
                let mut sum0 = d0a * f32::from_bits(s0a << 23);
                let mut sum1 = d0b * f32::from_bits(s0b << 23);

                if rem > 1 {
                    let nw = pw.add(PAIR_STRIDE_W);
                    let ns = ps.add(PAIR_STRIDE_S);
                    w0a = w_ldg_v4_u64(nw as *const u32);
                    w0b = w_ldg_v4_u64(nw.add(2560) as *const u32);
                    s0a = ld_nc_u8(ns);
                    s0b = ld_nc_u8(ns.add(80));
                }

                let d1a = dot32_e4m3_sh_u64(x_base1, sx16, w1a);
                let d1b = dot32_e4m3_sh_u64(x_base1, sx16, w1b);
                sum0 = d1a.mul_add(f32::from_bits(s1a << 23), sum0);
                sum1 = d1b.mul_add(f32::from_bits(s1b << 23), sum1);

                if rem > 1 {
                    let nw = pw.add(PAIR_STRIDE_W);
                    let ns = ps.add(PAIR_STRIDE_S);
                    w1a = w_ldg_v4_u64(nw.add(1024) as *const u32);
                    w1b = w_ldg_v4_u64(nw.add(2560 + 1024) as *const u32);
                    s1a = ld_nc_u8(ns.add(32));
                    s1b = ld_nc_u8(ns.add(80 + 32));
                }

                let d2 = dot32_e4m3_sh_u64(x_base2, sx16, w2) * f32::from_bits(s2 << 23);
                if is_hi_half {
                    sum1 += d2;
                } else {
                    sum0 += d2;
                }

                let total0 = warp::reduce_sum_f32(sum0);
                let total1 = warp::reduce_sum_f32(sum1);
                if lane == 0 {
                    sample_score_pair_lane0(
                        sx_s,
                        sh_cta_logits,
                        total0,
                        r0,
                        total1,
                        r0 + 1,
                        r_start,
                        &mut warp_best_v,
                        &mut warp_best_i,
                    );
                }
                r0 += 16;
                pw = pw.add(PAIR_STRIDE_W);
                ps = ps.add(PAIR_STRIDE_S);
                pw2 = pw2.add(PAIR_STRIDE_W);
                ps2 = ps2.add(PAIR_STRIDE_S);
                rem -= 1;
            }
        }
    }

    // Live-range fence isolating hot pair loop from odd-vocab tail & Top-32 extraction.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") sx_s,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+f") warp_best_v,
        inout("+r") warp_best_i,
        clobber("memory"),
    );

    // 2. Odd-vocab tail (never entered for `VOCAB_ROWS = 248320`, exact if `vocab & 1 == 1`).
    let vocab_tail = *((args_u + A_VOCAB as u64 * 8) as *const u64) as u32;
    let warp_tail = tid_u >> 5;
    let lane_tail = tid_u & 31;
    let mut odd_v = f32::NEG_INFINITY;
    let mut odd_i = -1i32;
    let has_odd = (vocab_tail & 1) != 0 && bx_u == 0;
    if has_odd && warp_tail == 0 {
        let head_w = *((args_u + A_W as u64 * 8) as *const u64) as *const u8;
        let head_s = *((args_u + A_S as u64 * 8) as *const u64) as *const u8;
        let sx16_t = (lane_tail & 7) << 4;
        let r_last = vocab_tail - 1;
        let wl = head_w.add((r_last as usize) * 2560);
        let sl = head_s.add((r_last as usize) * 80);
        let c0 = w_ldg_v4_u64(wl.add((lane_tail as usize) << 5) as *const u32);
        let c1 = w_ldg_v4_u64(wl.add(1024 + ((lane_tail as usize) << 5)) as *const u32);
        let sc0 = ld_nc_u8(sl.add(lane_tail as usize));
        let sc1 = ld_nc_u8(sl.add(32 + (lane_tail as usize)));
        let mut sum = dot32_e4m3_sh_u64(sx_s + (lane_tail << 7), sx16_t, c0)
            * f32::from_bits(sc0 << 23);
        sum = dot32_e4m3_sh_u64(sx_s + ((32 + lane_tail) << 7), sx16_t, c1)
            .mul_add(f32::from_bits(sc1 << 23), sum);
        if lane_tail < 16 {
            let c2 = w_ldg_v4_u64(wl.add(2048 + ((lane_tail as usize) << 5)) as *const u32);
            let sc2 = ld_nc_u8(sl.add(64 + (lane_tail as usize)));
            sum = dot32_e4m3_sh_u64(sx_s + ((64 + lane_tail) << 7), sx16_t, c2)
                .mul_add(f32::from_bits(sc2 << 23), sum);
        }
        let total = warp::reduce_sum_f32(sum);
        if lane_tail == 0 {
            (odd_v, odd_i) =
                sample_score_odd_lane0(sx_s, total, r_last, &mut warp_best_v, &mut warp_best_i);
        }
        odd_v = warp::shuffle_f32(odd_v, 0);
        odd_i = warp::shuffle(odd_i as u32, 0) as i32;
    }

    // 3. Per-CTA exact Top-32 SMEM extraction & coalesced emit when `filt_logits_u != 0`.
    let fl_u: u64;
    cuda_device::ptx_asm!(
        "ld.shared.b64 %0, [%1+24];",
        out("=l") fl_u,
        in("r") sx_s.wrapping_sub(SH_SAMP_BACK_BYTES),
    );
    if fl_u != 0 {
        cx.sync_n(BLOCK as u32);
        if warp_tail == 0 {
            let total_pairs = vocab_tail >> 1;
            let p_s = ((bx_u as u64 * total_pairs as u64) / FUSED_CTAS as u64) as u32;
            let p_e = (((bx_u + 1) as u64 * total_pairs as u64) / FUSED_CTAS as u64) as u32;
            let r_start = p_s << 1;
            let n_cta_rows = (p_e - p_s) << 1;
            let sh_cta_logits = cx.sh_f32(DECODE_SH_CTA_LOGITS) as *const f32;
            let (mut top_v, mut top_i) =
                extract_smem_top32_warp(sh_cta_logits, n_cta_rows, r_start, lane_tail);
            if has_odd {
                (top_v, top_i) = fold_one_into_top32_warp(top_v, top_i, odd_v, odd_i, lane_tail);
            }
            emit_top32_warp(fl_u as *mut u32, bx_u, top_v, top_i, lane_tail);
            if lane_tail == 0 {
                warp_best_v = top_v;
                warp_best_i = top_i;
            }
        }
    }

    cuda_device::ptx_asm!(
        "",
        inout("+f") warp_best_v,
        inout("+r") warp_best_i,
        clobber("memory"),
    );
    (warp_best_v, warp_best_i)
}

#[inline(always)]
unsafe fn sample_validate_decode(args: u64) {
    let mut args_u = args;
    cuda_device::ptx_asm!("", inout("+l") args_u, clobber("memory"));
    let vocab = *((args_u + A_VOCAB as u64 * 8) as *const u64) as i32;
    let dim = *((args_u + A_DIM as u64 * 8) as *const u64) as i32;
    let head_w_u = *((args_u + A_W as u64 * 8) as *const u64);
    let head_s_u = *((args_u + A_S as u64 * 8) as *const u64);
    let x_u = *((args_u + A_X as u64 * 8) as *const u64);
    let bad = (vocab <= 0)
        | (dim != 2560)
        | (head_w_u == 0)
        | ((head_w_u & 31) != 0)
        | (head_s_u == 0)
        | ((head_s_u & 3) != 0)
        | (x_u == 0)
        | ((x_u & 15) != 0)
        | (*((args_u + A_POSB as u64 * 8) as *const u64) == 0)
        | (*((args_u + A_BMAXV as u64 * 8) as *const u64) == 0)
        | (*((args_u + A_BMAXI as u64 * 8) as *const u64) == 0);
    if bad {
        super::refuse_trap();
    }
}

/// Stage `S_SAMPLE` (`M = 1` standalone decode): native MXFP8 `LDG.256` pipe + CTA-fold epilogue.
#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    let _ = l;
    if cx.is_barrier_walk() {
        return;
    }
    sample_validate_decode(cx.args);

    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // Phase 1: Stage `x[0..2560]` into XOR-swizzled SMEM `sx_s` (`0`-way bank conflicts).
    let mut sx_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(64) as *const u8);
    {
        let x = *((args_u + A_X as u64 * 8) as *const u64) as *const f32;
        let mut i4 = tid_u;
        while i4 < 640 {
            let (x0, x1, x2, x3) = super::ld_v4_f32(x.add((i4 << 2) as usize));
            let dst_off = (i4 ^ ((i4 >> 3) & 7)) << 4;
            super::sts_v4_f32_s(sx_s + dst_off, x0, x1, x2, x3);
            i4 += BLOCK as u32;
        }
        if tid_u == 0 {
            stage_sample_params_smem(args_u, dt_u, sx_s);
        }
        cx.sync_n(BLOCK as u32);
    }

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") sx_s,
        clobber("memory"),
    );

    // Phase 2: Native MXFP8 `LDG.256` matvec + scoring (+ Per-CTA Top-32 on `top_filter_active`).
    let (mut warp_best_v, mut warp_best_i) = head_sample_mxfp8_2560_pipe_impl::<false>(
        cx,
        args_u,
        sx_s,
        bx_u,
        tid_u,
        LmWave0Preload::empty(),
    );

    // Phase 3: CTA-fold epilogue.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+f") warp_best_v,
        inout("+r") warp_best_i,
        clobber("memory"),
    );
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    if lane == 0 {
        let sval = cx.sh_f32(0);
        let sidx = sval.add(32) as *mut i32;
        *sval.add(warp as usize) = warp_best_v;
        *sidx.add(warp as usize) = warp_best_i;
    }
    cx.sync_n(BLOCK as u32);
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if tid_u == 0 {
        let sval = cx.sh_f32(0) as *const f32;
        let sidx = sval.add(32) as *const i32;
        let mut bval = f32::NEG_INFINITY;
        let mut bidx = -1i32;
        let mut w = 0u32;
        while w < 8 {
            let val = *sval.add(w as usize);
            let idx = *sidx.add(w as usize);
            if idx >= 0 && !val.is_nan() && (bidx < 0 || val > bval || (val == bval && idx < bidx))
            {
                bval = val;
                bidx = idx;
            }
            w += 1;
        }
        let bmaxv = *((args_u + A_BMAXV as u64 * 8) as *const u64) as *mut f32;
        let bmaxi = *((args_u + A_BMAXI as u64 * 8) as *const u64) as *mut i32;
        *bmaxv.add(bx_u as usize) = bval;
        *bmaxi.add(bx_u as usize) = if bidx >= 0 { bidx } else { (bx_u * 8) as i32 };
    }
}

#[inline(always)]
fn collapse_elem(x0: f32, g0: f32, x1: f32, g1: f32, x2: f32, g2: f32, x3: f32, g3: f32) -> f32 {
    let mut sum = 0.0f32;
    sum += x0 * sigmoid(g0);
    sum += x1 * sigmoid(g1);
    sum += x2 * sigmoid(g2);
    sum += x3 * sigmoid(g3);
    sum * 0.25
}

#[inline(always)]
unsafe fn sample_validate_fused(args: u64) {
    let mut args_u = args;
    cuda_device::ptx_asm!("", inout("+l") args_u, clobber("memory"));
    let co_dim = *((args_u + super::fused_st_collapse::A_DIM as u64 * 8) as *const u64) as i32;
    let dim = *((args_u + A_DIM as u64 * 8) as *const u64) as i32;
    let vocab = *((args_u + A_VOCAB as u64 * 8) as *const u64) as i32;
    let lr_n = *((args_u + super::fused_st_lm_reduce::A_N as u64 * 8) as *const u64) as i32;
    let head_w_u = *((args_u + A_W as u64 * 8) as *const u64);
    let head_s_u = *((args_u + A_S as u64 * 8) as *const u64);
    let bad = (co_dim != 2560)
        | (dim != 2560)
        | (vocab <= 0)
        | (lr_n <= 0)
        | (head_w_u == 0)
        | ((head_w_u & 31) != 0)
        | (head_s_u == 0)
        | ((head_s_u & 3) != 0)
        | (*((args_u + super::fused_st_collapse::A_XN as u64 * 8) as *const u64) == 0)
        | (*((args_u + super::fused_st_collapse::A_GATE as u64 * 8) as *const u64) == 0)
        | (*((args_u + super::fused_st_collapse::A_CUR as u64 * 8) as *const u64) == 0)
        | (*((args_u + A_POSB as u64 * 8) as *const u64) == 0)
        | (*((args_u + A_BMAXV as u64 * 8) as *const u64) == 0)
        | (*((args_u + A_BMAXI as u64 * 8) as *const u64) == 0)
        | (*((args_u + super::fused_st_lm_reduce::A_OUT as u64 * 8) as *const u64) == 0);
    if bad {
        super::refuse_trap();
    }
}

/// Fused `S_COLLAPSE + S_SAMPLE (native MXFP8 LDG.256) + S_LM_REDUCE` (`M = 1` decode).
#[inline(always)]
pub(crate) unsafe fn run_fused_collapse_sample_reduce(cx: &Ctx) {
    run_fused_collapse_sample_reduce_impl::<false>(cx, LmWave0Preload::empty());
}

/// Preloaded twin consuming `LmWave0Preload` issued across the `T2` grid barrier wait.
#[inline(always)]
pub(crate) unsafe fn run_fused_collapse_sample_reduce_preloaded(
    cx: &Ctx,
    preload: LmWave0Preload,
) {
    run_fused_collapse_sample_reduce_impl::<true>(cx, preload);
}

#[inline(always)]
unsafe fn run_fused_collapse_sample_reduce_impl<const HAS_PRELOAD: bool>(
    cx: &Ctx,
    preload: LmWave0Preload,
) {
    if cx.is_barrier_walk() {
        return;
    }
    sample_validate_fused(cx.args);

    let mut args_u = cx.args;
    let mut dt_u = cx.dt;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    // Phase 1: Fused `S_COLLAPSE` (`4 x 2560`) -> XOR-swizzled SMEM `sx_s` (+ `d_cur` on CTA 0).
    let mut sx_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(64) as *const u8);
    {
        const D: usize = 2560;
        let xn =
            *((args_u + super::fused_st_collapse::A_XN as u64 * 8) as *const u64) as *const f32;
        let gate =
            *((args_u + super::fused_st_collapse::A_GATE as u64 * 8) as *const u64) as *const f32;
        let cur =
            *((args_u + super::fused_st_collapse::A_CUR as u64 * 8) as *const u64) as *mut f32;
        let vec_co = (((xn as u64) | (gate as u64) | (cur as u64)) & 15) == 0;
        if vec_co {
            let mut i4 = tid_u;
            while i4 < 640 {
                let base = (i4 << 2) as usize;
                let (x0_0, x0_1, x0_2, x0_3) = super::ld_v4_f32(xn.add(base));
                let (g0_0, g0_1, g0_2, g0_3) = super::ld_v4_f32(gate.add(base));
                let mut s0 = x0_0 * sigmoid(g0_0);
                let mut s1 = x0_1 * sigmoid(g0_1);
                let mut s2 = x0_2 * sigmoid(g0_2);
                let mut s3 = x0_3 * sigmoid(g0_3);

                let (x1_0, x1_1, x1_2, x1_3) = super::ld_v4_f32(xn.add(D + base));
                let (g1_0, g1_1, g1_2, g1_3) = super::ld_v4_f32(gate.add(D + base));
                s0 += x1_0 * sigmoid(g1_0);
                s1 += x1_1 * sigmoid(g1_1);
                s2 += x1_2 * sigmoid(g1_2);
                s3 += x1_3 * sigmoid(g1_3);

                let (x2_0, x2_1, x2_2, x2_3) = super::ld_v4_f32(xn.add(2 * D + base));
                let (g2_0, g2_1, g2_2, g2_3) = super::ld_v4_f32(gate.add(2 * D + base));
                s0 += x2_0 * sigmoid(g2_0);
                s1 += x2_1 * sigmoid(g2_1);
                s2 += x2_2 * sigmoid(g2_2);
                s3 += x2_3 * sigmoid(g2_3);

                let (x3_0, x3_1, x3_2, x3_3) = super::ld_v4_f32(xn.add(3 * D + base));
                let (g3_0, g3_1, g3_2, g3_3) = super::ld_v4_f32(gate.add(3 * D + base));
                s0 += x3_0 * sigmoid(g3_0);
                s1 += x3_1 * sigmoid(g3_1);
                s2 += x3_2 * sigmoid(g3_2);
                s3 += x3_3 * sigmoid(g3_3);

                let v0 = s0 * 0.25;
                let v1 = s1 * 0.25;
                let v2 = s2 * 0.25;
                let v3 = s3 * 0.25;

                let dst_off = (i4 ^ ((i4 >> 3) & 7)) << 4;
                super::sts_v4_f32_s(sx_s + dst_off, v0, v1, v2, v3);
                if bx_u == 0 {
                    super::st_v4_f32(cur.add(base), v0, v1, v2, v3);
                }
                i4 += BLOCK as u32;
            }
        } else {
            let sx = cx.sh_f32(64);
            let mut i = tid_u as usize;
            while i < D {
                let v = collapse_elem(
                    *xn.add(i),
                    *gate.add(i),
                    *xn.add(D + i),
                    *gate.add(D + i),
                    *xn.add(2 * D + i),
                    *gate.add(2 * D + i),
                    *xn.add(3 * D + i),
                    *gate.add(3 * D + i),
                );
                let i4 = (i as u32) >> 2;
                let rem = (i as u32) & 3;
                let dst_idx = ((i4 ^ ((i4 >> 3) & 7)) << 2) | rem;
                *sx.add(dst_idx as usize) = v;
                if bx_u == 0 {
                    *cur.add(i) = v;
                }
                i += BLOCK;
            }
        }
    }
    if tid_u == 0 {
        stage_sample_params_smem(args_u, dt_u, sx_s);
    }
    cx.sync_n(BLOCK as u32);

    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") sx_s,
        clobber("memory"),
    );

    // Phase 2: Native MXFP8 `LDG.256` matvec + scoring (+ Per-CTA Top-32 when `top_filter_active`).
    let (mut warp_best_v, mut warp_best_i) =
        head_sample_mxfp8_2560_pipe_impl::<HAS_PRELOAD>(cx, args_u, sx_s, bx_u, tid_u, preload);

    // Phase 3: CTA fold + self-resetting last-CTA-wins `A_ARR_CTR` + `reduce_one_row_cg`.
    // Note: `cx.sync_n(BLOCK)` below orders Warp-0's `st.global.cs` Top-32 writes strictly before
    // `tid == 0` releases `A_ARR_CTR` via `atom.release.gpu`.
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+f") warp_best_v,
        inout("+r") warp_best_i,
        clobber("memory"),
    );
    let warp = tid_u >> 5;
    let lane = tid_u & 31;
    if lane == 0 {
        let sval = cx.sh_f32(0);
        let sidx = sval.add(32) as *mut i32;
        *sval.add(warp as usize) = warp_best_v;
        *sidx.add(warp as usize) = warp_best_i;
    }
    cx.sync_n(BLOCK as u32);
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );
    if tid_u == 0 {
        let sval = cx.sh_f32(0) as *const f32;
        let sidx = sval.add(32) as *const i32;
        let mut bval = f32::NEG_INFINITY;
        let mut bidx = -1i32;
        let mut w = 0u32;
        while w < 8 {
            let val = *sval.add(w as usize);
            let idx = *sidx.add(w as usize);
            if idx >= 0 && !val.is_nan() && (bidx < 0 || val > bval || (val == bval && idx < bidx))
            {
                bval = val;
                bidx = idx;
            }
            w += 1;
        }
        let bmaxv = *((args_u + A_BMAXV as u64 * 8) as *const u64) as *mut f32;
        let bmaxi = *((args_u + A_BMAXI as u64 * 8) as *const u64) as *mut i32;
        *bmaxv.add(bx_u as usize) = bval;
        *bmaxi.add(bx_u as usize) = if bidx >= 0 { bidx } else { (bx_u * 8) as i32 };

        let arr_ctr = (args_u as *mut u64).add(super::fused_st_lm_reduce::A_ARR_CTR);
        let o = atom_add_release_u64(arr_ctr, 1);
        let sh_flag = cx.sh_f32(2000) as *mut u32;
        if o == (FUSED_CTAS as u64) - 1 {
            let dyn_ctr = (args_u as *mut u64).add(super::fused_st_lm_reduce::A_DYN_CTR);
            st_global_u64(arr_ctr, 0);
            st_global_u64(dyn_ctr, 0);
            *sh_flag = 1;
        } else {
            *sh_flag = 0;
        }
    }
    cx.sync_n(BLOCK as u32);
    cuda_device::ptx_asm!("", inout("+l") args_u, clobber("memory"));
    let sh_flag = cx.sh_f32(2000) as *const u32;
    if *sh_flag != 0 {
        cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        let mut post_args = args_u;
        let mut post_dt = *(cx.sh_f32(SH_SAMP_OFF + 8) as *const u64);
        cuda_device::ptx_asm!(
            "",
            inout("+l") post_args,
            inout("+l") post_dt,
            clobber("memory"),
        );
        let vals = *((post_args + A_BMAXV as u64 * 8) as *const u64) as *const f32;
        let idx = *((post_args + A_BMAXI as u64 * 8) as *const u64) as *const i32;
        let out =
            *((post_args + super::fused_st_lm_reduce::A_OUT as u64 * 8) as *const u64) as *mut u32;
        super::fused_st_lm_reduce::reduce_one_row_cg(
            cx,
            post_args,
            post_dt,
            vals,
            idx,
            out,
            FUSED_CTAS as i32,
        );
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}

// ============================================================================
// Verify `M <= 8` Native MXFP8 `QMMA.SF` LM-Head + Bank-0 Per-CTA Top-32
// ============================================================================

#[inline(always)]
unsafe fn verify_tree2_ctx(r_args: u64) -> (bool, u64, *const u32) {
    if r_args == 0 {
        return (false, 0, core::ptr::null());
    }
    let is_solo = *((r_args + B_ROW_META_PTR as u64 * 8) as *const u64) == 0;
    let flags = *((r_args + W94_SPEC_MODE_FLAGS as u64 * 8) as *const u64);
    if is_solo
        && (flags & SPEC_FLAG_TREE2_VERIFY) != 0
        && (flags & SPEC_FLAG_COPY_INDEX_BYPASS) == 0
    {
        let raw_d = *((r_args + W94_TREE2_POS_DELTAS as u64 * 8) as *const u64);
        let deltas = if raw_d != 0 {
            raw_d
        } else {
            TREE2_CANONICAL_DELTAS
        };
        let tok_bank =
            *((r_args + VERIFY_PROP_TOKS_SLOT as u64 * 8) as *const u64) as *const u32;
        (true, deltas, tok_bank)
    } else {
        (false, 0, core::ptr::null())
    }
}

#[inline(always)]
unsafe fn verify_row_prev_tok(
    tok_us: usize,
    prev_toks: *const u32,
    tree2_on: bool,
    tree2_deltas: u64,
    tok_bank: *const u32,
) -> u32 {
    if tree2_on && tok_us > 0 && !tok_bank.is_null() {
        let par = ((tree2_deltas >> (32 + tok_us * 4)) & 0xF) as usize;
        *tok_bank.add(par)
    } else {
        *prev_toks.add(tok_us)
    }
}

#[inline(always)]
unsafe fn verify_row_gumbel_key(
    tok_us: usize,
    posb: *const i32,
    pos0: i32,
    step: u32,
    tree2_on: bool,
    tree2_deltas: u64,
) -> u32 {
    let delta = if tree2_on {
        ((tree2_deltas >> (tok_us * 4)) & 0xF) as u32
    } else {
        (*posb.add(2 * tok_us) - pos0) as u32
    };
    step.wrapping_add(delta)
}

/// Native MXFP8 `QMMA.SF m16n8k32` Verify LM-Head (`A_W`/`A_S`, `M <= 8`, ZERO BF16 fallbacks):
/// - Bank-1 `cx.sh_ext_f32(0)` stages quantized `V_CUR` (`21,120 B <= 24,576 B`) once per CTA.
/// - On Wave-7 `top_filter_active`: writes scored logits strictly into Bank-0 SMEM
///   `VERIFY_SH_CTA_LOGITS` (`21,504 B`, total `22,528 B <= 24,576 B`, `0 B` DRAM writes during
///   the vocab loop!), then all 8 warps extract exact per-CTA Top-32 in parallel and emit
///   `256 B/CTA/row` coalesced via `st.global.cs` into `V_LOGITS_OUT` (`~40x` less L2 traffic).
#[inline(always)]
unsafe fn head_verify_m8_mxfp8_core<const HAS_PRELOAD: bool, const FUSE_REDUCE: bool>(
    mx_w_u: u64,
    mx_s_u: u64,
    cx: &Ctx,
    vocab_size: i32,
    live_rows: usize,
    s7c_v_base: u64,
    v_gen: u32,
    preload: LmWave0Preload,
) {
    let tid_u = cx.tid as u32;
    let bx_u = cx.bx as u32;
    let warp_u = tid_u >> 5;
    let warp = warp_u as usize;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let vocab_u = vocab_size as u32;
    let mut args_u = cx.args;
    let mut aux_u = cx.aux;
    let x_base_u = cx.a64(V_CUR);
    let x_base = x_base_u as *const f32;

    let total_tiles = (vocab_u + 15) >> 4;
    let t_s = ((bx_u as u64 * total_tiles as u64) / FUSED_CTAS as u64) as u32;
    let t_e_init = (((bx_u + 1) as u64 * total_tiles as u64) / FUSED_CTAS as u64) as u32;
    let t0 = t_s + warp_u;

    if lane == 0 {
        let sbest_v = cx.sh_f32(VERIFY_FAST_SH_BEST_V);
        let sbest_i = cx.sh_f32(VERIFY_FAST_SH_BEST_I) as *mut i32;
        let base = warp * 8;
        let mut t = 0usize;
        while t < 8 {
            *sbest_v.add(base + t) = f32::NEG_INFINITY;
            *sbest_i.add(base + t) = -1i32;
            t += 1;
        }
    }
    if tid_u == 0 {
        let logits_base = *((args_u + V_LOGITS_OUT as u64 * 8) as *const u64) as *mut f32;
        let v_temp = f32::from_bits(*((args_u + V_TEMP as u64 * 8) as *const u64) as u32);
        let v_filt = verify_top_filter_on(args_u, logits_base, v_temp);
        if v_filt && (vocab_u < CTA_TOP32_MIN_VOCAB || vocab_u > VOCAB_ROWS) {
            super::refuse_trap();
        }
        let sh_u64 = cx.sh_f32(VERIFY_FAST_SH_SAVE) as *mut u64;
        *sh_u64.add(0) = args_u;
        *sh_u64.add(1) = x_base_u;
        *sh_u64.add(2) = s7c_v_base;
        *sh_u64.add(3) = aux_u;
        let sh_u32 = cx.sh_f32(VERIFY_FAST_SH_SAVE + 8) as *mut u32;
        *sh_u32.add(0) = v_gen;
        *sh_u32.add(1) = bx_u;
        *sh_u32.add(2) = vocab_u;
        *sh_u32.add(3) = live_rows as u32;
        *sh_u32.add(4) = if v_filt { 1u32 } else { 0u32 };
        *sh_u32.add(5) = t_s;
        *sh_u32.add(6) = t_e_init;
    }

    let (sfa_lo_i, _) = super::tc_sfa_lane_info(lane);
    let (mut cur_a, mut cur_b, mut cur_sc, mut nxt_a, mut nxt_b, mut nxt_sc) = if t0 < t_e_init {
        let v0 = t0 << 4;
        let v_max = vocab_u - 1;
        let r0 = if v0 + rr < vocab_u { v0 + rr } else { v_max };
        let r1 = if v0 + rr + 8 < vocab_u {
            v0 + rr + 8
        } else {
            v_max
        };
        let r_sc = if v0 + sfa_lo_i < vocab_u {
            v0 + sfa_lo_i
        } else {
            v_max
        };
        let mx_w = mx_w_u as *const u8;
        let mx_s = mx_s_u as *const u8;
        let p0 = mx_w.add((r0 as usize) * 2560 + ((q as usize) << 5));
        let p1 = mx_w.add((r1 as usize) * 2560 + ((q as usize) << 5));
        let ps = mx_s.add((r_sc as usize) * 80);
        let (a0, b0, sc0) = if HAS_PRELOAD && preload.valid {
            (preload.w0a, preload.w0b, preload.w1a.0 as u32)
        } else {
            (
                w_ldg_v4_u64(p0 as *const u32),
                w_ldg_v4_u64(p1 as *const u32),
                super::tc_ld_nc_u32(ps as *const u32),
            )
        };
        let a1 = w_ldg_v4_u64(p0.add(128) as *const u32);
        let b1 = w_ldg_v4_u64(p1.add(128) as *const u32);
        let sc1 = super::tc_ld_nc_u32(ps.add(4) as *const u32);
        if (!HAS_PRELOAD || !preload.valid) && q == 0 {
            super::prefetch_wt_l2_4x(p0.add(256));
            super::prefetch_wt_l2_4x(p1.add(256));
        }
        (a0, b0, sc0, a1, b1, sc1)
    } else {
        (
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            0x7F7F_7F7Fu32,
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            0x7F7F_7F7Fu32,
        )
    };

    let mut sh_x_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8);
    super::tc_stage_x_e4m3_groups::<80>(
        x_base,
        2560,
        0,
        live_rows as u32,
        sh_x_s,
        sh_x_s + 80 * 256,
        tid_u,
    );
    cx.sync_n(BLOCK as u32);

    let mut hw_u = mx_w_u;
    let mut hs_u = mx_s_u;
    let mut t_cur = t0;
    let mut t_e = t_e_init;
    let mut voc_l = vocab_u;
    let mut lr_l = live_rows as u32;
    let mut tid_l = tid_u;
    let mut best_v0 = f32::NEG_INFINITY;
    let mut best_i0 = -1i32;
    let mut best_v1 = f32::NEG_INFINITY;
    let mut best_i1 = -1i32;
    cuda_device::ptx_asm!(
        "",
        inout("+l") hw_u,
        inout("+l") hs_u,
        inout("+r") sh_x_s,
        inout("+r") t_cur,
        inout("+r") t_e,
        inout("+r") voc_l,
        inout("+r") lr_l,
        inout("+r") tid_l,
        inout("+f") best_v0,
        inout("+r") best_i0,
        inout("+f") best_v1,
        inout("+r") best_i1,
        clobber("memory"),
    );

    let lane_l = tid_l & 31;
    let rr_l = lane_l >> 2;
    let q_l = lane_l & 3;
    let c0_l = q_l << 1;
    let tok_live = rr_l < lr_l;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane_l);
    let lane_x_s = sh_x_s + (lane_l << 2);
    let tok_xs_s = (sh_x_s + 80 * 256) + rr_l * 80;

    while t_cur < t_e {
        let hw_p = hw_u as *const u8;
        let hs_p = hs_u as *const u8;
        let v0 = t_cur << 4;
        let v_max = voc_l - 1;
        let r0_s = if v0 + rr_l < voc_l { v0 + rr_l } else { v_max };
        let r1_s = if v0 + rr_l + 8 < voc_l {
            v0 + rr_l + 8
        } else {
            v_max
        };
        let r_sc_s = if v0 + sfa_lo < voc_l {
            v0 + sfa_lo
        } else {
            v_max
        };
        let w_r0 = hw_p.add((r0_s as usize) * 2560 + ((q_l as usize) << 5));
        let w_r1 = hw_p.add((r1_s as usize) * 2560 + ((q_l as usize) << 5));
        let s_r = hs_p.add((r_sc_s as usize) * 80);
        let has_nxt_t = t_cur + 8 < t_e;

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut s = 0u32;
        while s < 20 {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") s,
            );
            if q_l == 0 {
                if s + 5 < 20 {
                    let pf5 = ((s + 5) as usize) << 7;
                    super::prefetch_wt_l2(w_r0.add(pf5));
                    super::prefetch_wt_l2(w_r1.add(pf5));
                } else if has_nxt_t {
                    let mut pf_t = t_cur + 8;
                    cuda_device::ptx_asm!("", inout("+r") pf_t);
                    let nv0 = pf_t << 4;
                    let nr0 = if nv0 + rr_l < voc_l {
                        nv0 + rr_l
                    } else {
                        v_max
                    };
                    let nr1 = if nv0 + rr_l + 8 < voc_l {
                        nv0 + rr_l + 8
                    } else {
                        v_max
                    };
                    let pf_off = ((s - 15) as usize) << 7;
                    super::prefetch_wt_l2(hw_p.add((nr0 as usize) * 2560 + pf_off));
                    super::prefetch_wt_l2(hw_p.add((nr1 as usize) * 2560 + pf_off));
                    if s == 15 {
                        super::prefetch_wt_l2(hs_p.add((nr0 as usize) * 80));
                        super::prefetch_wt_l2(hs_p.add((nr1 as usize) * 80));
                    }
                }
            }
            let sfb4 = if tok_live {
                super::tc_lds_u32_s(tok_xs_s + (s << 2))
            } else {
                0x7F7F_7F7Fu32
            };
            (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                d0,
                d1,
                d2,
                d3,
                cur_a,
                cur_b,
                cur_sc,
                src_lane_hi,
                lane_x_s + (s << 10),
                sfb4,
                tok_live,
                q_l,
            );
            cur_a = nxt_a;
            cur_b = nxt_b;
            cur_sc = nxt_sc;
            if s + 2 < 20 {
                let off = ((s + 2) as usize) << 7;
                nxt_a = w_ldg_v4_u64(w_r0.add(off) as *const u32);
                nxt_b = w_ldg_v4_u64(w_r1.add(off) as *const u32);
                nxt_sc = super::tc_ld_nc_u32(s_r.add(((s + 2) as usize) << 2) as *const u32);
            } else if has_nxt_t {
                let mut nt = t_cur + 8;
                cuda_device::ptx_asm!("", inout("+r") nt);
                let nv0 = nt << 4;
                let nr0 = if nv0 + rr_l < voc_l {
                    nv0 + rr_l
                } else {
                    v_max
                };
                let nr1 = if nv0 + rr_l + 8 < voc_l {
                    nv0 + rr_l + 8
                } else {
                    v_max
                };
                let nr_sc = if nv0 + sfa_lo < voc_l {
                    nv0 + sfa_lo
                } else {
                    v_max
                };
                let (n_off, n_sc_off) = if s == 18 {
                    (0usize, 0usize)
                } else {
                    (128usize, 4usize)
                };
                let np0 = hw_p.add((nr0 as usize) * 2560 + ((q_l as usize) << 5) + n_off);
                let np1 = hw_p.add((nr1 as usize) * 2560 + ((q_l as usize) << 5) + n_off);
                nxt_a = w_ldg_v4_u64(np0 as *const u32);
                nxt_b = w_ldg_v4_u64(np1 as *const u32);
                nxt_sc = super::tc_ld_nc_u32(
                    hs_p.add((nr_sc as usize) * 80 + n_sc_off) as *const u32,
                );
            }
            s += 1;
        }

        if c0_l < lr_l {
            let mut r_args = *(cx.sh_f32(VERIFY_FAST_SH_SAVE) as *const u64).add(0);
            cuda_device::ptx_asm!("", inout("+l") r_args, clobber("memory"));
            let sh_u32 = cx.sh_f32(VERIFY_FAST_SH_SAVE + 8) as *const u32;
            let v_top_filter_on = *sh_u32.add(4) != 0;
            let t_s_l = *sh_u32.add(5);
            let v_vocab = voc_l as usize;
            let logits_base = *((r_args + V_LOGITS_OUT as u64 * 8) as *const u64) as *mut f32;
            let v_grammar_base =
                *((r_args + V_GRAMMAR_MASK_PTR as u64 * 8) as *const u64) as *const u32;
            let posb_l = *((r_args + V_POSB as u64 * 8) as *const u64) as *const i32;
            let prev_toks_l = *((r_args + V_PREV_TOKS as u64 * 8) as *const u64) as *const u32;
            let penalty_l = f32::from_bits(*((r_args + V_PENALTY as u64 * 8) as *const u64) as u32);
            let v_pres_ptr =
                *((r_args + V_PRESENCE_PTR as u64 * 8) as *const u64) as *const u32;
            let pres_pen_l =
                f32::from_bits(*((r_args + V_PRESENCE_PENALTY as u64 * 8) as *const u64) as u32);
            let temperature_l =
                f32::from_bits(*((r_args + V_TEMP as u64 * 8) as *const u64) as u32);
            let seed_l = *((r_args + V_SEED as u64 * 8) as *const u64) as u32;
            let step_l = *((r_args + V_STEP as u64 * 8) as *const u64) as u32;
            let (tree2_on, tree2_deltas, tok_bank_l) = verify_tree2_ctx(r_args);
            let pos0 = if temperature_l > 0.0 && !tree2_on && !v_top_filter_on {
                *posb_l
            } else {
                0
            };
            let sh_cta_logits = cx.sh_f32(VERIFY_SH_CTA_LOGITS);
            let loc_a = (((t_cur - t_s_l) << 4) + rr_l) as usize;
            let loc_b = loc_a + 8;
            let v_a = (v0 + rr_l) as usize;
            let v_b = (v0 + rr_l + 8) as usize;

            macro_rules! mx_score_one {
                ($val:expr, $v:expr, $loc:expr, $tok_u:expr, $bv:ident, $bi:ident) => {{
                    let vu = $v;
                    if vu < v_vocab {
                        let tok_us = $tok_u as usize;
                        let row_mask = if v_grammar_base.is_null() {
                            core::ptr::null()
                        } else {
                            v_grammar_base.add(tok_us * GRAMMAR_MASK_WORDS)
                        };
                        let allowed = grammar_token_allowed(row_mask, vu as u32);
                        if allowed {
                            let mut acc = $val;
                            if vu as u32
                                == verify_row_prev_tok(
                                    tok_us,
                                    prev_toks_l,
                                    tree2_on,
                                    tree2_deltas,
                                    tok_bank_l,
                                )
                            {
                                acc -= penalty_l;
                            }
                            if !v_pres_ptr.is_null() && pres_pen_l != 0.0f32 {
                                let pword = *v_pres_ptr.add(vu >> 5);
                                if ((pword >> (vu & 31)) & 1) != 0 {
                                    acc -= pres_pen_l;
                                }
                            }
                            if v_top_filter_on {
                                *sh_cta_logits.add(tok_us * VERIFY_CTA_ROW_STRIDE + $loc) = acc;
                            } else {
                                if !logits_base.is_null() {
                                    *logits_base.add(tok_us * v_vocab + vu) = $val;
                                }
                                if temperature_l > 0.0 {
                                    let key = verify_row_gumbel_key(
                                        tok_us,
                                        posb_l,
                                        pos0,
                                        step_l,
                                        tree2_on,
                                        tree2_deltas,
                                    );
                                    acc = acc / temperature_l
                                        + gumbel_noise(seed_l, key, vu as u32);
                                }
                                if !acc.is_nan() {
                                    let vi = vu as i32;
                                    if $bi < 0 || acc > $bv || (acc == $bv && vi < $bi) {
                                        $bv = acc;
                                        $bi = vi;
                                    }
                                }
                            }
                        } else if v_top_filter_on {
                            *sh_cta_logits.add(tok_us * VERIFY_CTA_ROW_STRIDE + $loc) =
                                f32::NEG_INFINITY;
                        } else if !logits_base.is_null() {
                            *logits_base.add(tok_us * v_vocab + vu) = f32::NEG_INFINITY;
                        }
                    }
                }};
            }

            mx_score_one!(d0, v_a, loc_a, c0_l, best_v0, best_i0);
            mx_score_one!(d2, v_b, loc_b, c0_l, best_v0, best_i0);
            if c0_l + 1 < lr_l {
                mx_score_one!(d1, v_a, loc_a, c0_l + 1, best_v1, best_i1);
                mx_score_one!(d3, v_b, loc_b, c0_l + 1, best_v1, best_i1);
            }
        }
        t_cur += 8;
    }

    macro_rules! mx_red_rr {
        ($bv:ident, $bi:ident, $mask:literal) => {{
            let ov = warp::shuffle_xor_f32($bv, $mask);
            let oi = warp::shuffle_xor($bi as u32, $mask) as i32;
            if oi >= 0 && !ov.is_nan() && ($bi < 0 || ov > $bv || (ov == $bv && oi < $bi)) {
                $bv = ov;
                $bi = oi;
            }
        }};
    }
    mx_red_rr!(best_v0, best_i0, 16);
    mx_red_rr!(best_v0, best_i0, 8);
    mx_red_rr!(best_v0, best_i0, 4);
    mx_red_rr!(best_v1, best_i1, 16);
    mx_red_rr!(best_v1, best_i1, 8);
    mx_red_rr!(best_v1, best_i1, 4);

    if rr_l == 0 {
        let warp_l = (tid_l >> 5) as usize;
        let sbest_v = cx.sh_f32(VERIFY_FAST_SH_BEST_V);
        let sbest_i = cx.sh_f32(VERIFY_FAST_SH_BEST_I) as *mut i32;
        if c0_l < lr_l {
            let slot0 = warp_l * 8 + c0_l as usize;
            *sbest_v.add(slot0) = best_v0;
            *sbest_i.add(slot0) = best_i0;
        }
        if c0_l + 1 < lr_l {
            let slot1 = warp_l * 8 + (c0_l + 1) as usize;
            *sbest_v.add(slot1) = best_v1;
            *sbest_i.add(slot1) = best_i1;
        }
    }

    // Post-vocab CTA barrier + cold epilogue reload from `VERIFY_FAST_SH_SAVE`.
    cx.sync_n(BLOCK as u32);
    let sh_ep_u64 = cx.sh_f32(VERIFY_FAST_SH_SAVE) as *const u64;
    let sh_ep_u32 = cx.sh_f32(VERIFY_FAST_SH_SAVE + 8) as *const u32;
    args_u = *sh_ep_u64.add(0);
    aux_u = *sh_ep_u64.add(3);
    let mut ep_vbase = *sh_ep_u64.add(2);
    let mut ep_vgen = *sh_ep_u32.add(0);
    let mut ep_bx = *sh_ep_u32.add(1);
    let mut ep_vocab = *sh_ep_u32.add(2);
    let mut ep_lr = *sh_ep_u32.add(3);
    let mut ep_filt = *sh_ep_u32.add(4);
    let mut ep_ts = *sh_ep_u32.add(5);
    let mut ep_te = *sh_ep_u32.add(6);
    let mut ep_tid = tid_l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") aux_u,
        inout("+r") ep_bx,
        inout("+r") ep_tid,
        inout("+r") ep_vocab,
        inout("+r") ep_lr,
        inout("+r") ep_filt,
        inout("+r") ep_ts,
        inout("+r") ep_te,
        inout("+l") ep_vbase,
        inout("+r") ep_vgen,
        clobber("memory"),
    );

    // Parallel 8-warp Per-CTA Top-32 extraction (`1` warp per verify token) when `ep_filt != 0`.
    if ep_filt != 0 {
        let tok_w = ep_tid >> 5;
        let ep_lane = ep_tid & 31;
        if tok_w < ep_lr {
            let v_base = ep_ts << 4;
            let v_end_raw = ep_te << 4;
            let v_end = if v_end_raw < ep_vocab {
                v_end_raw
            } else {
                ep_vocab
            };
            let n_cta_v = if v_end > v_base { v_end - v_base } else { 0u32 };
            let sh_row = cx.sh_f32(VERIFY_SH_CTA_LOGITS + (tok_w as usize) * VERIFY_CTA_ROW_STRIDE)
                as *const f32;
            let (top_v, top_i) = extract_smem_top32_warp(sh_row, n_cta_v, v_base, ep_lane);
            let logits_base = *((args_u + V_LOGITS_OUT as u64 * 8) as *const u64) as *mut u32;
            let dst_row = logits_base.add((tok_w as usize) * (ep_vocab as usize));
            emit_top32_warp(dst_row, ep_bx, top_v, top_i, ep_lane);
            if ep_lane == 0 {
                let row_off = (tok_w as usize) * FUSED_CTAS + (ep_bx as usize);
                let bmv = *((args_u + V_BMAXV as u64 * 8) as *const u64) as *mut f32;
                let bmi = *((args_u + V_BMAXI as u64 * 8) as *const u64) as *mut i32;
                *bmv.add(row_off) = top_v;
                *bmi.add(row_off) = if top_i >= 0 { top_i } else { 0 };
            }
        }
        if FUSE_REDUCE {
            // Order ALL 8 warps' Top-32 + `V_BMAXV/I` stores strictly before `atom.release.gpu`.
            cx.sync_n(BLOCK as u32);
        }
    }

    if FUSE_REDUCE {
        if ep_tid == 0 {
            if ep_filt == 0 {
                let sbest_v = cx.sh_f32(VERIFY_FAST_SH_BEST_V) as *const f32;
                let sbest_i = cx.sh_f32(VERIFY_FAST_SH_BEST_I) as *const i32;
                let bmv_base = *((args_u + V_BMAXV as u64 * 8) as *const u64) as *mut f32;
                let bmi_base = *((args_u + V_BMAXI as u64 * 8) as *const u64) as *mut i32;
                let mut tok = 0u32;
                while tok < ep_lr {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = -1i32;
                    let mut w = 0usize;
                    while w < 8 {
                        let slot = w * 8 + (tok as usize);
                        let v = *sbest_v.add(slot);
                        let i = *sbest_i.add(slot);
                        if i >= 0
                            && !v.is_nan()
                            && (best_i < 0 || v > best_v || (v == best_v && i < best_i))
                        {
                            best_v = v;
                            best_i = i;
                        }
                        w += 1;
                    }
                    let row_off = (tok as usize) * FUSED_CTAS + (ep_bx as usize);
                    *bmv_base.add(row_off) = best_v;
                    *bmi_base.add(row_off) = if best_i >= 0 { best_i } else { 0 };
                    tok += 1;
                }
            }
            let is_last = if ep_vbase != 0 && ep_vgen != 0 {
                let arr_ctr = (ep_vbase + V_OFF_LM_ARR_CTR) as *mut u32;
                let o = atom_add_release_u32(arr_ctr, 1);
                o == ep_vgen.wrapping_mul(FUSED_CTAS as u32).wrapping_sub(1)
            } else {
                let arr_ctr = (args_u as *mut u64).add(super::fused_st_lm_reduce::V_ARR_CTR);
                let o = atom_add_release_u64(arr_ctr, 1);
                if o == (FUSED_CTAS as u64) - 1 {
                    st_global_u64(arr_ctr, 0);
                    true
                } else {
                    false
                }
            };
            *(cx.sh_f32(VERIFY_FAST_SH_FLAG) as *mut u32) = if is_last { 1u32 } else { 0u32 };
        }
        cx.sync_n(BLOCK as u32);
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") aux_u,
            inout("+r") ep_tid,
            inout("+r") ep_lr,
            clobber("memory"),
        );
        if *(cx.sh_f32(VERIFY_FAST_SH_FLAG) as *const u32) != 0 {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let vals = *((args_u + super::fused_st_lm_reduce::V_VALS as u64 * 8) as *const u64)
                as *const f32;
            let idx = *((args_u + super::fused_st_lm_reduce::V_IDX as u64 * 8) as *const u64)
                as *const i32;
            let out = *((args_u + super::fused_st_lm_reduce::V_OUT as u64 * 8) as *const u64)
                as *mut u32;
            let sh_tgt = cx.sh_f32(VERIFY_FAST_SH_TGT) as *mut u32;
            super::fused_st_lm_reduce::reduce_verify_rows_cg_8warp(
                cx, args_u, vals, idx, out, sh_tgt, ep_lr,
            );
            cx.sync_n(BLOCK as u32);
            super::fused_st_lm_reduce::verify_accept_walk_warp0(
                args_u,
                aux_u,
                ep_tid,
                sh_tgt as *const u32,
                ep_lr,
            );
        }
        cuda_device::ptx_asm!("", clobber("memory"));
    } else if ep_filt == 0 && (ep_tid as usize) < (ep_lr as usize) {
        let sbest_v = cx.sh_f32(VERIFY_FAST_SH_BEST_V) as *const f32;
        let sbest_i = cx.sh_f32(VERIFY_FAST_SH_BEST_I) as *const i32;
        let tok = ep_tid as usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = -1i32;
        let mut w = 0usize;
        while w < 8 {
            let slot = w * 8 + tok;
            let v = *sbest_v.add(slot);
            let i = *sbest_i.add(slot);
            if i >= 0 && !v.is_nan() && (best_i < 0 || v > best_v || (v == best_v && i < best_i))
            {
                best_v = v;
                best_i = i;
            }
            w += 1;
        }
        let bv = cx.ap_row::<f32>(V_BMAXV, tok as u32, (FUSED_CTAS * 4) as u64);
        let bi = cx.ap_row::<i32>(V_BMAXI, tok as u32, (FUSED_CTAS * 4) as u64);
        *bv.add(ep_bx as usize) = best_v;
        *bi.add(ep_bx as usize) = if best_i >= 0 { best_i } else { 0 };
    }
}

#[inline(always)]
unsafe fn sample_validate_verify(args: u64, live_rows: u32) {
    let mut args_u = args;
    let mut lr_u = live_rows;
    cuda_device::ptx_asm!("", inout("+l") args_u, inout("+r") lr_u, clobber("memory"));
    let vocab = *((args_u + A_VOCAB as u64 * 8) as *const u64) as i32;
    let dim = *((args_u + A_DIM as u64 * 8) as *const u64) as i32;
    let head_w_u = *((args_u + A_W as u64 * 8) as *const u64);
    let head_s_u = *((args_u + A_S as u64 * 8) as *const u64);
    let v_cur_u = *((args_u + V_CUR as u64 * 8) as *const u64);
    let bad = (lr_u == 0)
        | (lr_u > VERIFY_W)
        | (vocab <= 0)
        | (dim != 2560)
        | (head_w_u == 0)
        | ((head_w_u & 31) != 0)
        | (head_s_u == 0)
        | ((head_s_u & 3) != 0)
        | (v_cur_u == 0)
        | ((v_cur_u & 15) != 0)
        | (*((args_u + V_BMAXV as u64 * 8) as *const u64) == 0)
        | (*((args_u + V_BMAXI as u64 * 8) as *const u64) == 0)
        | (*((args_u + V_POSB as u64 * 8) as *const u64) == 0)
        | (*((args_u + V_PREV_TOKS as u64 * 8) as *const u64) == 0);
    if bad {
        super::refuse_trap();
    }
}

/// Fused Verify Head (`collapse + sample + lm_reduce + accept_walk` in ONE grid-barrier interval).
#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_head<const FUSE_COLLAPSE: bool>(
    cx: &Ctx,
    live_rows: u32,
    s7c_v_base: u64,
    v_gen: u32,
    preload: LmWave0Preload,
) {
    if cx.is_barrier_walk() || live_rows == 0 {
        return;
    }
    sample_validate_verify(cx.args, live_rows);
    {
        let mut a = cx.args;
        cuda_device::ptx_asm!("", inout("+l") a, clobber("memory"));
        let lr_bad = (*((a + super::fused_st_lm_reduce::V_VALS as u64 * 8) as *const u64) == 0)
            | (*((a + super::fused_st_lm_reduce::V_IDX as u64 * 8) as *const u64) == 0)
            | (*((a + super::fused_st_lm_reduce::V_OUT as u64 * 8) as *const u64) == 0);
        if lr_bad {
            super::refuse_trap();
        }
        if FUSE_COLLAPSE {
            let co_dim = *((a + CO_A_DIM as u64 * 8) as *const u64) as i32;
            let co_bad = (s7c_v_base == 0)
                | (v_gen == 0)
                | (co_dim != 2560)
                | (*((a + CO_V_XN as u64 * 8) as *const u64) == 0)
                | (*((a + CO_V_GATE as u64 * 8) as *const u64) == 0)
                | (*((a + CO_V_CUR as u64 * 8) as *const u64) == 0);
            if co_bad {
                super::refuse_trap();
            }
        }
    }

    let mut args_u = cx.args;
    let mut aux_u = cx.aux;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut lr_u = live_rows;
    let mut vbase_u = s7c_v_base;
    let mut vgen_u = v_gen;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") aux_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") lr_u,
        inout("+l") vbase_u,
        inout("+r") vgen_u,
        clobber("memory"),
    );

    if FUSE_COLLAPSE {
        if bx_u < 80 {
            let nv_co = 10u32 * lr_u;
            if bx_u < nv_co {
                const D: usize = 2560;
                let row = (bx_u / 10) as usize;
                let ox = (bx_u % 10) as usize;
                let i = ox * BLOCK + (tid_u as usize);
                if i < D {
                    let xn = (*((args_u + CO_V_XN as u64 * 8) as *const u64) as *const f32)
                        .add(row * 4 * D);
                    let gate = (*((args_u + CO_V_GATE as u64 * 8) as *const u64) as *const f32)
                        .add(row * 4 * D);
                    let cur = (*((args_u + CO_V_CUR as u64 * 8) as *const u64) as *mut f32)
                        .add(row * D);
                    *cur.add(i) = collapse_elem(
                        *xn.add(i),
                        *gate.add(i),
                        *xn.add(D + i),
                        *gate.add(D + i),
                        *xn.add(2 * D + i),
                        *gate.add(2 * D + i),
                        *xn.add(3 * D + i),
                        *gate.add(3 * D + i),
                    );
                }
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            if tid_u == 0 {
                v_red_release_gpu_add_u32((vbase_u + V_OFF_COLLAPSE_CTR) as *mut u32);
            }
        }
        if tid_u == 0 {
            let co_ctr = (vbase_u + V_OFF_COLLAPSE_CTR) as *const u32;
            let co_tgt = vgen_u.wrapping_mul(80);
            while (v_ld_relaxed_gpu_u32(co_ctr).wrapping_sub(co_tgt) as i32) < 0 {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;\n\tfence.acquire.gpu;", clobber("memory"));
        cuda_device::ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") aux_u,
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") lr_u,
            inout("+l") vbase_u,
            inout("+r") vgen_u,
            clobber("memory"),
        );
    }

    let scx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 1,
        args: args_u,
        aux: aux_u,
    };
    let head_w_u = scx.a64(A_W);
    let head_s_u = scx.a64(A_S);
    let vocab = scx.a64(A_VOCAB) as i32;
    head_verify_m8_mxfp8_core::<true, true>(
        head_w_u,
        head_s_u,
        &scx,
        vocab,
        lr_u as usize,
        vbase_u,
        vgen_u,
        preload,
    );
}

/// Verify-mode multi-row standalone entry (`live_rows in 1..=VERIFY_W`, native MXFP8 `A_W`/`A_S`).
#[inline(always)]
pub(crate) unsafe fn run_verify(cx: &Ctx, live_rows: u32) {
    if !cx.is_barrier_walk() {
        sample_validate_verify(cx.args, live_rows);
    }
    if cx.is_barrier_walk() || live_rows == 0 {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut lr_u = live_rows;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") lr_u,
        clobber("memory"),
    );
    let scx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let head_w_u = scx.a64(A_W);
    let head_s_u = scx.a64(A_S);
    let vocab = scx.a64(A_VOCAB) as i32;
    head_verify_m8_mxfp8_core::<false, false>(
        head_w_u,
        head_s_u,
        &scx,
        vocab,
        lr_u as usize,
        0,
        0,
        LmWave0Preload::empty(),
    );
}

// ============================================================================
// Batch `M <= 16` Native MXFP8 `QMMA.SF` Dual-Tile LM-Head (`A_W`/`A_S`)
// ============================================================================

/// Single `k128` (`4` groups) dual-tile (`lo8` + optional `hi8`) `m16n8k32` MXFP8 TC step.
#[inline(always)]
unsafe fn tc_m16n8k32_k128_step_dual(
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

/// Multi-agent `M <= 16` native MXFP8 `QMMA.SF` (`m16n8k32`) LM-Head (`A_W`/`A_S`):
/// - When `M <= 8` (100% of Wave-8 serving sessions), Bank 1 (`SH_VERIFY_EXT`, `24,576 B`)
///   buffers scored logits (`8 x 672 f32 = 21,504 B`) for 8-warp Per-CTA Top-32 extraction and
///   coalesced `256 B/CTA/row` streaming writes (`PART_CTA_TOP32`).
/// - When `M = 9..=16`, Bank 1 holds `hi8` E4M3 activations and `row_top_filter` rows write
///   `B_LOGITS_OUT_PTR` directly (`PART_CONTIG_TILE16`).
#[inline(always)]
unsafe fn head_batch_m16_mxfp8(
    mx_w_u: u64,
    mx_s_u: u64,
    cx: &Ctx,
    meta_base: u64,
    penalty: f32,
    vocab_size: i32,
    live_rows: usize,
) {
    let tid_u = cx.tid as u32;
    let bx_u = cx.bx as u32;
    let warp_u = tid_u >> 5;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let vocab_u = vocab_size as u32;
    let lr_u = live_rows as u32;
    let x_base = cx.ap::<f32>(V_CUR) as *const f32;

    let (sfa_lo_i, _) = super::tc_sfa_lane_info(lane);
    let total_tiles = (vocab_u + 15) >> 4;
    let t_s = ((bx_u as u64 * total_tiles as u64) / FUSED_CTAS as u64) as u32;
    let t_e_init = (((bx_u + 1) as u64 * total_tiles as u64) / FUSED_CTAS as u64) as u32;
    let t0 = t_s + warp_u;

    let (mut cur_a, mut cur_b, mut cur_sc, mut nxt_a, mut nxt_b, mut nxt_sc) = if t0 < t_e_init {
        let v0 = t0 << 4;
        let v_max = vocab_u - 1;
        let r0 = if v0 + rr < vocab_u { v0 + rr } else { v_max };
        let r1 = if v0 + rr + 8 < vocab_u {
            v0 + rr + 8
        } else {
            v_max
        };
        let r_sc = if v0 + sfa_lo_i < vocab_u {
            v0 + sfa_lo_i
        } else {
            v_max
        };
        let mx_w = mx_w_u as *const u8;
        let mx_s = mx_s_u as *const u8;
        let p0 = mx_w.add((r0 as usize) * 2560 + ((q as usize) << 5));
        let p1 = mx_w.add((r1 as usize) * 2560 + ((q as usize) << 5));
        let ps = mx_s.add((r_sc as usize) * 80);
        let a0 = w_ldg_v4_u64(p0 as *const u32);
        let b0 = w_ldg_v4_u64(p1 as *const u32);
        let sc0 = super::tc_ld_nc_u32(ps as *const u32);
        let a1 = w_ldg_v4_u64(p0.add(128) as *const u32);
        let b1 = w_ldg_v4_u64(p1.add(128) as *const u32);
        let sc1 = super::tc_ld_nc_u32(ps.add(4) as *const u32);
        if q == 0 {
            super::prefetch_wt_l2_4x(p0.add(256));
            super::prefetch_wt_l2_4x(p1.add(256));
        }
        (a0, b0, sc0, a1, b1, sc1)
    } else {
        (
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            0x7F7F_7F7Fu32,
            (0, 0, 0, 0),
            (0, 0, 0, 0),
            0x7F7F_7F7Fu32,
        )
    };

    if tid_u < BATCH_MAX_ROWS {
        let r = tid_u as usize;
        let b_grammar_base = cx.ap::<u32>(B_GRAMMAR_MASK_PTR) as *const u32;
        let b_logits_u = cx.a64(B_LOGITS_OUT_PTR);
        let b_min_p = norm_min_p(cx.a64(B_MIN_P_BITS) as u32);
        let (flags_packed, prev_tok, rng_seed, temp_bits, mask_u) = if r < live_rows {
            let rm = meta_base + (r as u64) * META_STRIDE_BYTES;
            let flags = *((rm + META_OFF_FLAGS) as *const u16);
            let prev_tok = *((rm + META_OFF_PREV_TOK) as *const u32);
            let rng_seed = *((rm + META_OFF_RNG_SEED) as *const u32);
            let temp_bits = *((rm + META_OFF_TEMP_BITS) as *const u32);
            let top_p_bf16 = *((rm + META_OFF_TOP_P_BF16) as *const u16);
            let top_k_raw = *((rm + META_OFF_TOP_K) as *const u16);
            let row_emit = (flags & (BATCH_ROW_DECODE | BATCH_ROW_FINAL_PREFILL)) != 0;
            let row_top_filter = row_emit
                && top_filter_active(
                    f32::from_bits(temp_bits),
                    b_logits_u,
                    norm_top_k(top_k_raw as u64),
                    norm_top_p((top_p_bf16 as u32) << 16),
                    b_min_p,
                );
            if row_top_filter
                && lr_u <= 8
                && (vocab_u < CTA_TOP32_MIN_VOCAB || vocab_u > VOCAB_ROWS)
            {
                super::refuse_trap();
            }
            let mask_u = if !b_grammar_base.is_null() && ((flags & BATCH_ROW_GRAMMAR_MASK) != 0) {
                b_grammar_base.add(r * GRAMMAR_MASK_WORDS) as u64
            } else {
                0u64
            };
            let fp = (row_emit as u32)
                | ((((flags & BATCH_ROW_HAS_PENALTY) != 0) as u32) << 1)
                | (if row_top_filter { ROW_TOP_FILTER } else { 0u32 });
            (fp, prev_tok, rng_seed, temp_bits, mask_u)
        } else {
            (0u32, 0u32, 0u32, 0u32, 0u64)
        };
        let dst = (cx.sh_f32(BATCH_MX_SH_META) as *mut u32).add(r * 8);
        *dst.add(0) = flags_packed;
        *dst.add(1) = prev_tok;
        *dst.add(2) = rng_seed;
        *dst.add(3) = temp_bits;
        *(dst.add(4) as *mut u64) = mask_u;
    }
    if tid_u < 128 {
        *cx.sh_f32(BATCH_MX_SH_BEST_V).add(tid_u as usize) = f32::NEG_INFINITY;
        *(cx.sh_f32(BATCH_MX_SH_BEST_I) as *mut i32).add(tid_u as usize) = -1i32;
    }
    if tid_u == 0 {
        let sh_s64 = cx.sh_f32(BATCH_MX_SH_SAVE) as *mut u64;
        *sh_s64.add(0) = cx.args;
        *sh_s64.add(1) = mx_w_u;
        *sh_s64.add(2) = mx_s_u;
        *sh_s64.add(3) = cx.a64(B_LOGITS_OUT_PTR);
        let sh_s32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *mut u32;
        *sh_s32.add(0) = bx_u;
        *sh_s32.add(1) = penalty.to_bits();
        *sh_s32.add(2) = vocab_u;
        *sh_s32.add(3) = lr_u;
        *sh_s32.add(4) = t_s;
        *sh_s32.add(5) = t_e_init;
    }

    let mut sh_x_lo_s = shared::cvta_generic_to_shared_u32(cx.sh_f32(0) as *const u8);
    let mut sh_x_hi_s = shared::cvta_generic_to_shared_u32(cx.sh_ext_f32(0) as *const u8);
    let n_lo_init = if lr_u > 8 { 8u32 } else { lr_u };
    super::tc_stage_x_e4m3_groups::<80>(
        x_base,
        2560,
        0,
        n_lo_init,
        sh_x_lo_s,
        sh_x_lo_s + 80 * 256,
        tid_u,
    );
    if lr_u > 8 {
        super::tc_stage_x_e4m3_groups::<80>(
            x_base.add(8 * 2560),
            2560,
            0,
            lr_u - 8,
            sh_x_hi_s,
            sh_x_hi_s + 80 * 256,
            tid_u,
        );
    }
    cx.sync_n(BLOCK as u32);

    let sh_l32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
    let mut tid_l = tid_u;
    let mut t_cur = *sh_l32.add(4) + (tid_u >> 5);
    let mut best_v0 = f32::NEG_INFINITY;
    let mut best_i0 = -1i32;
    let mut best_v1 = f32::NEG_INFINITY;
    let mut best_i1 = -1i32;
    let mut best_v2 = f32::NEG_INFINITY;
    let mut best_i2 = -1i32;
    let mut best_v3 = f32::NEG_INFINITY;
    let mut best_i3 = -1i32;
    cuda_device::ptx_asm!(
        "",
        inout("+r") sh_x_lo_s,
        inout("+r") sh_x_hi_s,
        inout("+r") t_cur,
        inout("+r") tid_l,
        inout("+f") best_v0,
        inout("+r") best_i0,
        inout("+f") best_v1,
        inout("+r") best_i1,
        inout("+f") best_v2,
        inout("+r") best_i2,
        inout("+f") best_v3,
        inout("+r") best_i3,
        clobber("memory"),
    );

    let lane_l = tid_l & 31;
    let rr_l = lane_l >> 2;
    let q_l = lane_l & 3;
    let c0_l = q_l << 1;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane_l);
    let lane_x_lo_s = sh_x_lo_s + (lane_l << 2);
    let tok_xs_lo_s = (sh_x_lo_s + 80 * 256) + rr_l * 80;
    let lane_x_hi_s = sh_x_hi_s + (lane_l << 2);
    let tok_xs_hi_s = (sh_x_hi_s + 80 * 256) + rr_l * 80;

    loop {
        let sh_t32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
        let t_e_cur = *sh_t32.add(5);
        if t_cur >= t_e_cur {
            break;
        }
        let has_nxt_t = t_cur + 8 < t_e_cur;
        let (w_r0, w_r1, s_r, has_hi_k, tok_live_lo, tok_live_hi) = {
            let sh_t64 = cx.sh_f32(BATCH_MX_SH_SAVE) as *const u64;
            let hw_p = (*sh_t64.add(1)) as *const u8;
            let hs_p = (*sh_t64.add(2)) as *const u8;
            let voc_k = *sh_t32.add(2);
            let lr_k = *sh_t32.add(3);
            let v0 = t_cur << 4;
            let v_max = voc_k - 1;
            let r0_s = if v0 + rr_l < voc_k { v0 + rr_l } else { v_max };
            let r1_s = if v0 + rr_l + 8 < voc_k {
                v0 + rr_l + 8
            } else {
                v_max
            };
            let r_sc_s = if v0 + sfa_lo < voc_k {
                v0 + sfa_lo
            } else {
                v_max
            };
            let has_hi = lr_k > 8;
            let n_lo = if has_hi { 8u32 } else { lr_k };
            let n_hi = if has_hi { lr_k - 8 } else { 0u32 };
            (
                hw_p.add((r0_s as usize) * 2560 + ((q_l as usize) << 5)),
                hw_p.add((r1_s as usize) * 2560 + ((q_l as usize) << 5)),
                hs_p.add((r_sc_s as usize) * 80),
                has_hi,
                rr_l < n_lo,
                has_hi && rr_l < n_hi,
            )
        };

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        let mut e2 = 0.0f32;
        let mut e3 = 0.0f32;
        let mut s = 0u32;
        while s < 20 {
            cuda_device::ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") s,
            );
            if q_l == 0 {
                if s + 5 < 20 {
                    let pf5 = ((s + 5) as usize) << 7;
                    super::prefetch_wt_l2(w_r0.add(pf5));
                    super::prefetch_wt_l2(w_r1.add(pf5));
                } else if has_nxt_t {
                    let sh_p64 = cx.sh_f32(BATCH_MX_SH_SAVE) as *const u64;
                    let sh_p32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
                    let hw_p = (*sh_p64.add(1)) as *const u8;
                    let hs_p = (*sh_p64.add(2)) as *const u8;
                    let voc_p = *sh_p32.add(2);
                    let v_max_p = voc_p - 1;
                    let mut pf_t = t_cur + 8;
                    cuda_device::ptx_asm!("", inout("+r") pf_t);
                    let nv0 = pf_t << 4;
                    let nr0 = if nv0 + rr_l < voc_p {
                        nv0 + rr_l
                    } else {
                        v_max_p
                    };
                    let nr1 = if nv0 + rr_l + 8 < voc_p {
                        nv0 + rr_l + 8
                    } else {
                        v_max_p
                    };
                    let pf_off = ((s - 15) as usize) << 7;
                    super::prefetch_wt_l2(hw_p.add((nr0 as usize) * 2560 + pf_off));
                    super::prefetch_wt_l2(hw_p.add((nr1 as usize) * 2560 + pf_off));
                    if s == 15 {
                        super::prefetch_wt_l2(hs_p.add((nr0 as usize) * 80));
                        super::prefetch_wt_l2(hs_p.add((nr1 as usize) * 80));
                    }
                }
            }
            let sfb4_lo = if tok_live_lo {
                super::tc_lds_u32_s(tok_xs_lo_s + (s << 2))
            } else {
                0x7F7F_7F7Fu32
            };
            let sfb4_hi = if tok_live_hi {
                super::tc_lds_u32_s(tok_xs_hi_s + (s << 2))
            } else {
                0x7F7F_7F7Fu32
            };
            let (d_out, e_out) = tc_m16n8k32_k128_step_dual(
                d0,
                d1,
                d2,
                d3,
                e0,
                e1,
                e2,
                e3,
                cur_a,
                cur_b,
                cur_sc,
                src_lane_hi,
                lane_x_lo_s + (s << 10),
                sfb4_lo,
                tok_live_lo,
                lane_x_hi_s + (s << 10),
                sfb4_hi,
                tok_live_hi,
                has_hi_k,
                q_l,
            );
            (d0, d1, d2, d3) = d_out;
            (e0, e1, e2, e3) = e_out;
            cur_a = nxt_a;
            cur_b = nxt_b;
            cur_sc = nxt_sc;
            if s + 2 < 20 {
                let off = ((s + 2) as usize) << 7;
                nxt_a = w_ldg_v4_u64(w_r0.add(off) as *const u32);
                nxt_b = w_ldg_v4_u64(w_r1.add(off) as *const u32);
                nxt_sc = super::tc_ld_nc_u32(s_r.add(((s + 2) as usize) << 2) as *const u32);
            } else if has_nxt_t {
                let sh_n64 = cx.sh_f32(BATCH_MX_SH_SAVE) as *const u64;
                let sh_n32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
                let hw_p = (*sh_n64.add(1)) as *const u8;
                let hs_p = (*sh_n64.add(2)) as *const u8;
                let voc_n = *sh_n32.add(2);
                let v_max_n = voc_n - 1;
                let mut nt = t_cur + 8;
                cuda_device::ptx_asm!("", inout("+r") nt);
                let nv0 = nt << 4;
                let nr0 = if nv0 + rr_l < voc_n {
                    nv0 + rr_l
                } else {
                    v_max_n
                };
                let nr1 = if nv0 + rr_l + 8 < voc_n {
                    nv0 + rr_l + 8
                } else {
                    v_max_n
                };
                let nr_sc = if nv0 + sfa_lo < voc_n {
                    nv0 + sfa_lo
                } else {
                    v_max_n
                };
                let (n_off, n_sc_off) = if s == 18 {
                    (0usize, 0usize)
                } else {
                    (128usize, 4usize)
                };
                let np0 = hw_p.add((nr0 as usize) * 2560 + ((q_l as usize) << 5) + n_off);
                let np1 = hw_p.add((nr1 as usize) * 2560 + ((q_l as usize) << 5) + n_off);
                nxt_a = w_ldg_v4_u64(np0 as *const u32);
                nxt_b = w_ldg_v4_u64(np1 as *const u32);
                nxt_sc = super::tc_ld_nc_u32(
                    hs_p.add((nr_sc as usize) * 80 + n_sc_off) as *const u32,
                );
            }
            s += 1;
        }

        let sh_r32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
        let lr_r = *sh_r32.add(3);
        if c0_l < lr_r {
            let sh_r64 = cx.sh_f32(BATCH_MX_SH_SAVE) as *const u64;
            let logits_base_u = *sh_r64.add(3);
            let penalty_l = f32::from_bits(*sh_r32.add(1));
            let voc_r = *sh_r32.add(2);
            let t_s_r = *sh_r32.add(4);
            let v_vocab = voc_r as usize;
            let v0 = t_cur << 4;
            let v_a = (v0 + rr_l) as usize;
            let v_b = (v0 + rr_l + 8) as usize;
            let loc_a = (((t_cur - t_s_r) << 4) + rr_l) as usize;
            let loc_b = loc_a + 8;
            let has_hi_r = lr_r > 8;
            let n_lo_r = if has_hi_r { 8u32 } else { lr_r };
            let sh_top_buf = cx.sh_ext_f32(0);

            macro_rules! mx_batch_score_one {
                ($val:expr, $v:expr, $loc:expr, $tok_u:expr, $bv:ident, $bi:ident) => {{
                    let vu = $v;
                    if vu < v_vocab {
                        let tok_us = $tok_u as usize;
                        let m_ptr = (cx.sh_f32(BATCH_MX_SH_META) as *const u32).add(tok_us * 8);
                        let flags_packed = *m_ptr.add(0);
                        if (flags_packed & 1) != 0 {
                            let row_mask = *(m_ptr.add(4) as *const u64) as *const u32;
                            let allowed = grammar_token_allowed(row_mask, vu as u32);
                            let row_top_filter = (flags_packed & ROW_TOP_FILTER) != 0;
                            if allowed {
                                let mut acc = $val;
                                if ((flags_packed & 2) != 0) && (vu as u32) == *m_ptr.add(1) {
                                    acc -= penalty_l;
                                }
                                if row_top_filter {
                                    if !has_hi_r {
                                        *sh_top_buf.add(tok_us * VERIFY_CTA_ROW_STRIDE + $loc) =
                                            acc;
                                    } else {
                                        let lrow = (logits_base_u
                                            + (tok_us as u64) * (voc_r as u64) * 4)
                                            as *mut f32;
                                        *lrow.add(vu) = acc;
                                    }
                                } else {
                                    if logits_base_u != 0 {
                                        let lrow = (logits_base_u
                                            + (tok_us as u64) * (voc_r as u64) * 4)
                                            as *mut f32;
                                        *lrow.add(vu) = $val;
                                    }
                                    let row_temp = f32::from_bits(*m_ptr.add(3));
                                    if row_temp > 0.0 {
                                        acc = acc / row_temp
                                            + gumbel_noise_premixed(*m_ptr.add(2), vu as u32);
                                    }
                                }
                                if !acc.is_nan() {
                                    let vi = vu as i32;
                                    if $bi < 0 || acc > $bv || (acc == $bv && vi < $bi) {
                                        $bv = acc;
                                        $bi = vi;
                                    }
                                }
                            } else if row_top_filter && !has_hi_r {
                                *sh_top_buf.add(tok_us * VERIFY_CTA_ROW_STRIDE + $loc) =
                                    f32::NEG_INFINITY;
                            } else if logits_base_u != 0 {
                                let lrow =
                                    (logits_base_u + (tok_us as u64) * (voc_r as u64) * 4)
                                        as *mut f32;
                                *lrow.add(vu) = f32::NEG_INFINITY;
                            }
                        }
                    }
                }};
            }

            mx_batch_score_one!(d0, v_a, loc_a, c0_l, best_v0, best_i0);
            mx_batch_score_one!(d2, v_b, loc_b, c0_l, best_v0, best_i0);
            if c0_l + 1 < n_lo_r {
                mx_batch_score_one!(d1, v_a, loc_a, c0_l + 1, best_v1, best_i1);
                mx_batch_score_one!(d3, v_b, loc_b, c0_l + 1, best_v1, best_i1);
            }
            if has_hi_r {
                let c2_l = 8 + c0_l;
                if c2_l < lr_r {
                    mx_batch_score_one!(e0, v_a, loc_a, c2_l, best_v2, best_i2);
                    mx_batch_score_one!(e2, v_b, loc_b, c2_l, best_v2, best_i2);
                }
                if c2_l + 1 < lr_r {
                    mx_batch_score_one!(e1, v_a, loc_a, c2_l + 1, best_v3, best_i3);
                    mx_batch_score_one!(e3, v_b, loc_b, c2_l + 1, best_v3, best_i3);
                }
            }
        }
        t_cur += 8;
    }

    let sh_post32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
    let lr_l = *sh_post32.add(3);
    let has_hi = lr_l > 8;
    let n_lo_l = if has_hi { 8u32 } else { lr_l };

    macro_rules! mx_b_red_rr {
        ($bv:ident, $bi:ident, $mask:literal) => {{
            let ov = warp::shuffle_xor_f32($bv, $mask);
            let oi = warp::shuffle_xor($bi as u32, $mask) as i32;
            if oi >= 0 && !ov.is_nan() && ($bi < 0 || ov > $bv || (ov == $bv && oi < $bi)) {
                $bv = ov;
                $bi = oi;
            }
        }};
    }
    mx_b_red_rr!(best_v0, best_i0, 16);
    mx_b_red_rr!(best_v0, best_i0, 8);
    mx_b_red_rr!(best_v0, best_i0, 4);
    mx_b_red_rr!(best_v1, best_i1, 16);
    mx_b_red_rr!(best_v1, best_i1, 8);
    mx_b_red_rr!(best_v1, best_i1, 4);
    if has_hi {
        mx_b_red_rr!(best_v2, best_i2, 16);
        mx_b_red_rr!(best_v2, best_i2, 8);
        mx_b_red_rr!(best_v2, best_i2, 4);
        mx_b_red_rr!(best_v3, best_i3, 16);
        mx_b_red_rr!(best_v3, best_i3, 8);
        mx_b_red_rr!(best_v3, best_i3, 4);
    }

    if rr_l == 0 {
        let warp_l = (tid_l >> 5) as usize;
        let sbest_v = cx.sh_f32(BATCH_MX_SH_BEST_V);
        let sbest_i = cx.sh_f32(BATCH_MX_SH_BEST_I) as *mut i32;
        if c0_l < n_lo_l {
            let slot0 = warp_l * 16 + c0_l as usize;
            *sbest_v.add(slot0) = best_v0;
            *sbest_i.add(slot0) = best_i0;
        }
        if c0_l + 1 < n_lo_l {
            let slot1 = warp_l * 16 + (c0_l + 1) as usize;
            *sbest_v.add(slot1) = best_v1;
            *sbest_i.add(slot1) = best_i1;
        }
        if has_hi {
            let c2_l = 8 + c0_l;
            if c2_l < lr_l {
                let slot2 = warp_l * 16 + c2_l as usize;
                *sbest_v.add(slot2) = best_v2;
                *sbest_i.add(slot2) = best_i2;
            }
            if c2_l + 1 < lr_l {
                let slot3 = warp_l * 16 + (c2_l + 1) as usize;
                *sbest_v.add(slot3) = best_v3;
                *sbest_i.add(slot3) = best_i3;
            }
        }
    }
    cx.sync_n(BLOCK as u32);

    let sh_e64 = cx.sh_f32(BATCH_MX_SH_SAVE) as *const u64;
    let sh_e32 = cx.sh_f32(BATCH_MX_SH_SAVE + 8) as *const u32;
    let mut e_args = *sh_e64.add(0);
    let mut e_logits = *sh_e64.add(3);
    let mut e_bx = *sh_e32.add(0);
    let mut e_vocab = *sh_e32.add(2);
    let mut e_lr = *sh_e32.add(3);
    let mut e_ts = *sh_e32.add(4);
    let mut e_te = *sh_e32.add(5);
    let mut ep_tid = tid_l;
    cuda_device::ptx_asm!(
        "",
        inout("+l") e_args,
        inout("+l") e_logits,
        inout("+r") e_bx,
        inout("+r") e_vocab,
        inout("+r") e_lr,
        inout("+r") e_ts,
        inout("+r") e_te,
        inout("+r") ep_tid,
        clobber("memory"),
    );

    if e_lr <= 8 && e_logits != 0 {
        let tok_w = ep_tid >> 5;
        let ep_lane = ep_tid & 31;
        if tok_w < e_lr {
            let m_ptr = (cx.sh_f32(BATCH_MX_SH_META) as *const u32).add((tok_w as usize) * 8);
            if (*m_ptr.add(0) & ROW_TOP_FILTER) != 0 {
                let v_base = e_ts << 4;
                let v_end_raw = e_te << 4;
                let v_end = if v_end_raw < e_vocab {
                    v_end_raw
                } else {
                    e_vocab
                };
                let n_cta_v = if v_end > v_base { v_end - v_base } else { 0u32 };
                let sh_row =
                    cx.sh_ext_f32((tok_w as usize) * VERIFY_CTA_ROW_STRIDE) as *const f32;
                let (top_v, top_i) = extract_smem_top32_warp(sh_row, n_cta_v, v_base, ep_lane);
                let dst_row = (e_logits as *mut u32).add((tok_w as usize) * (e_vocab as usize));
                emit_top32_warp(dst_row, e_bx, top_v, top_i, ep_lane);
            }
        }
    }

    if ep_tid < e_lr {
        let tok = ep_tid as usize;
        let sbest_v = cx.sh_f32(BATCH_MX_SH_BEST_V) as *const f32;
        let sbest_i = cx.sh_f32(BATCH_MX_SH_BEST_I) as *const i32;
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = -1i32;
        let mut w = 0usize;
        while w < 8 {
            let slot = w * 16 + tok;
            let v = *sbest_v.add(slot);
            let i = *sbest_i.add(slot);
            if i >= 0 && !v.is_nan() && (best_i < 0 || v > best_v || (v == best_v && i < best_i))
            {
                best_v = v;
                best_i = i;
            }
            w += 1;
        }
        let row_off = (tok as u64) * ((FUSED_CTAS * 4) as u64);
        let bv = (*((e_args + B_HEAD_MAXV_PTR as u64 * 8) as *const u64) + row_off) as *mut f32;
        let bi = (*((e_args + B_HEAD_MAXI_PTR as u64 * 8) as *const u64) + row_off) as *mut i32;
        *bv.add(e_bx as usize) = best_v;
        *bi.add(e_bx as usize) = if best_i >= 0 { best_i } else { 0 };
    }
}

/// Multi-agent batched decode entry (`m_dec in 1..=16`, native MXFP8 `A_W`/`A_S` ONLY).
#[inline(always)]
pub unsafe fn run_batched(cx: &Ctx, m_dec: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut md_u = m_dec;
    cuda_device::ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") md_u,
        clobber("memory"),
    );
    let scx = Ctx {
        bx: bx_u as usize,
        tid: tid_u as usize,
        dt: 0,
        wt: 0,
        args: args_u,
        aux: 0,
    };
    let head_w_u = scx.a64(A_W);
    let head_s_u = scx.a64(A_S);
    let v_cur_u = scx.a64(V_CUR);
    let meta_base = scx.a64(B_ROW_META_PTR);
    let vocab = scx.a64(A_VOCAB) as i32;
    let dim = scx.a64(A_DIM) as i32;
    if md_u == 0
        || md_u > BATCH_MAX_ROWS
        || head_w_u == 0
        || (head_w_u & 31) != 0
        || head_s_u == 0
        || (head_s_u & 3) != 0
        || v_cur_u == 0
        || (v_cur_u & 15) != 0
        || meta_base == 0
        || scx.a64(B_HEAD_MAXV_PTR) == 0
        || scx.a64(B_HEAD_MAXI_PTR) == 0
        || vocab <= 0
        || dim != 2560
    {
        super::refuse_trap();
    }
    let penalty = f32::from_bits(scx.a64(B_PENALTY_BITS) as u32);
    head_batch_m16_mxfp8(head_w_u, head_s_u, &scx, meta_base, penalty, vocab, md_u as usize);
}
