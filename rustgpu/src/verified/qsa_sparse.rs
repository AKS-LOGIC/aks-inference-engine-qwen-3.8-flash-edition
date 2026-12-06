//! Formally verified QSA sparse attention, Lightning Indexer, Radix Top-512,
//! dynamic 47/94/188-chunk verify partial-slot bounds, quad-4 merge, and paged
//! causal KV mapping kernels for `Qwen3.8-Flash-Next` (`aks-inference` on `sm_120a`).
//!
//! All dimensions, buffer invariants, and SMEM budgets are derived independently
//! from `crates/core/src/lib.rs` (`FLASH_NEXT`) and `crates/engine/src/native_engine.rs`:
//! - `FLASH_NEXT`: `qsa_layers=12`, `q_heads=24`, `kv_heads=2`, `head_dim=256`,
//!   `indexer_heads=4`, `indexer_head_dim=128`, `indexer_kv_heads=1`,
//!   `indexer_compress=4`, `indexer_blocks=512`, `sparse_positions_max=2051`.
//! - `native_engine.rs`: `d_attn_part` (`24 * 1024 = 24,576` partial slots x `256` dims),
//!   `d_attn_partm`/`d_attn_partl` (`24,576` f32s each), `KV_PAGE_TOKENS=512`
//!   (`128` pooled 4-token blocks per KV page), `FUSED_CTAS=376`, `HALF_CTAS=188`,
//!   `VERIFY_W=8` (`live_rows in 1..=8` -> `chunks in {188, 94, 47}`, max used
//!   partial slots `9,024 <= 24,576`), `MERGE4_ROW_STRIDE=768` (`4 * 768 = 3,072`
//!   f32s = `12,288 B` SMEM <= `48 KiB` verify SMEM budget).
//!
//! Every `#[verify]` kernel below contains **ZERO `unsafe`** and is discharged by
//! Lean 4 (`oxide-proofs-preview`) with `0 sorryAx` and `0` bounds-check `trap;`.

use cuda_device::{
    SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, verify, warp,
};

pub const TRACK_NAME: &str = "qsa_sparse";

/// Block size (`FUSED_THREADS = 256` = `8` warps x `32` lanes).
pub const BLOCK_SIZE: u32 = 256;
pub const WARPS_PER_BLOCK: usize = 8;

/// Independent `FLASH_NEXT` QSA & Lightning Indexer geometry (`crates/core/src/lib.rs`).
pub const QSA_LAYERS: usize = 12;
pub const QSA_HEADS: usize = 24;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_INDEX_Q_HEADS: usize = 4;
pub const QSA_INDEX_HEAD_DIM: usize = 128;
pub const QSA_INDEX_Q_DIM: usize = QSA_INDEX_Q_HEADS * QSA_INDEX_HEAD_DIM; // 512
pub const QSA_BLOCK_SIZE: usize = 4;
pub const IDX_TOP_K: usize = 512;
pub const SPARSE_POSITIONS_MAX: usize = IDX_TOP_K * QSA_BLOCK_SIZE + (QSA_BLOCK_SIZE - 1); // 2051
pub const IDX_SCORE_SCALE: f32 = 0.08838835; // 1.0 / sqrt(128.0)

/// Independent engine allocation capacities (`crates/engine/src/native_engine.rs`).
pub const FUSED_CTAS: usize = 376;
pub const HALF_CTAS: usize = 188;
pub const VERIFY_W: usize = 8;
pub const PART_SLOTS: usize = QSA_HEADS * 1024; // 24,576
pub const VERIFY_PART_USED: usize = 9_024; // 2*24*188 == 4*24*94 == 8*24*47
pub const KV_PAGE_TOKENS: usize = 512;
pub const KV_PAGE_BLOCKS: usize = KV_PAGE_TOKENS / QSA_BLOCK_SIZE; // 128
pub const MERGE4_MAX_CHUNKS: usize = 256; // covers {47, 94, 188}
pub const MERGE4_ROW_STRIDE: usize = QSA_HEAD_DIM + MERGE4_MAX_CHUNKS + MERGE4_MAX_CHUNKS; // 768
pub const MERGE4_SMEM_F32: usize = 4 * MERGE4_ROW_STRIDE; // 3,072 f32 = 12,288 B

/// Dynamic sparse-verify chunk count for `live_rows in 1..=8`:
/// - `1..=2` -> `188` chunks (`<= 2 * 24 * 188 = 9,024 <= 24,576`)
/// - `3..=4` -> `94` chunks (`<= 4 * 24 * 94 = 9,024 <= 24,576`)
/// - `5..=8` -> `47` chunks (`<= 8 * 24 * 47 = 9,024 <= 24,576`)
#[inline(always)]
pub const fn dyn_verify_chunks(live_rows: u32) -> u32 {
    if live_rows <= 2 {
        188
    } else if live_rows <= 4 {
        94
    } else {
        47
    }
}

/// Branchless IEEE FP8 E4M3FN byte decode macro (0 CFG branches, 0 `mir.call`, 0 `unsafe`).
macro_rules! decode_e4m3_byte_inline {
    ($bits:expr) => {{
        let __b: u32 = ($bits) as u32;
        let __sign: u32 = (__b & 0x80) << 24;
        let __exp: u32 = (__b >> 3) & 0x0F;
        let __mant: u32 = __b & 0x07;
        let __is_sub: u32 = (__exp == 0) as u32;
        let __is_nan: u32 = ((__b & 0x7F) == 0x7F) as u32;
        let __norm_bits: u32 = __sign | ((__exp + 120) << 23) | (__mant << 20);
        let __sub_bits: u32 = __sign | ((__mant as f32) * (1.0f32 / 512.0f32)).to_bits();
        let __sub_mask: u32 = 0u32.wrapping_sub(__is_sub);
        let __keep_mask: u32 = 0u32.wrapping_sub(1u32 - __is_nan);
        f32::from_bits(((__sub_bits & __sub_mask) | (__norm_bits & !__sub_mask)) & __keep_mask)
    }};
}

/// Branchless order-preserving IEEE-754 `f32 -> u32` bijection (0 CFG branches, 0 `mir.call`).
macro_rules! float_to_ordered_bits_inline {
    ($v:expr) => {{
        let __b: u32 = ($v).to_bits();
        let __is_nan: u32 = ((__b & 0x7FFF_FFFF) > 0x7F80_0000) as u32;
        let __is_neg: u32 = (__b >> 31) & 1;
        let __ord: u32 = __b ^ (0u32.wrapping_sub(__is_neg) | 0x8000_0000);
        __ord & 0u32.wrapping_sub(1u32 - __is_nan)
    }};
}

/// Branchless IEEE-754 range-reduced `exp(x)` macro (`< 1 ULP` over `[-87, 88]`,
/// 0 CFG branches, 0 `mir.call`, 0 `nvvm.scalar_math`, 0 `unsafe`, 0 `trap;`).
macro_rules! device_expf_inline {
    ($x:expr) => {{
        let __x: f32 = $x;
        let __under: u32 = (__x <= -87.33654f32) as u32;
        let __over: u32 = (__x >= 88.0f32) as u32;
        let __in_range: u32 = 1u32 - (__under | __over);
        let __in_mask: u32 = 0u32.wrapping_sub(__in_range);
        let __xc: f32 = f32::from_bits(__x.to_bits() & __in_mask);
        let __fx: f32 = __xc * 1.4426950408889634f32;
        let __half_signed: f32 = f32::from_bits(0x3F00_0000u32 | (__fx.to_bits() & 0x8000_0000u32));
        let __n: i32 = (__fx + __half_signed) as i32;
        let __nf: f32 = __n as f32;
        let __r: f32 = (__xc - __nf * 0.693145751953125f32) - __nf * 1.428606765330187e-6f32;
        let __p: f32 = 1.0f32
            + __r
                * (1.0f32
                    + __r
                        * (0.5f32
                            + __r
                                * (0.16666667f32
                                    + __r
                                        * (0.041666668f32
                                            + __r * (0.008333334f32 + __r * 0.001388889f32)))));
        let __scale: f32 = f32::from_bits(((__n + 127) as u32) << 23);
        let __val_bits: u32 = (__p * __scale).to_bits();
        let __over_mask: u32 = 0u32.wrapping_sub(__over);
        f32::from_bits((__val_bits & __in_mask) | (0x7F7F_FFFFu32 & __over_mask))
    }};
}

/// Branchless `f32` max without CFG branches (for warp reductions before barriers).
macro_rules! f32_max_branchless {
    ($a:expr, $b:expr) => {{
        let __a: f32 = $a;
        let __b: f32 = $b;
        let __gt_mask: u32 = 0u32.wrapping_sub((__b > __a) as u32);
        f32::from_bits((__b.to_bits() & __gt_mask) | (__a.to_bits() & !__gt_mask))
    }};
}

/// Pure safe IEEE FP8 E4M3FN byte decode (`1` sign, `4` exp bias `7`, `3` mantissa;
/// `0x7F`/`0xFF` NaN -> `0.0`). Used on device without `unsafe` or lookup tables.
#[inline(always)]
pub fn decode_e4m3_byte(bits: u8) -> f32 {
    decode_e4m3_byte_inline!(bits)
}

/// Order-preserving IEEE-754 `f32 -> u32` bijection for deterministic radix Top-512.
/// NaNs map to `0` so they sort strictly below all finite and `-inf` scores.
#[inline(always)]
pub fn float_to_ordered_bits(v: f32) -> u32 {
    float_to_ordered_bits_inline!(v)
}

#[cuda_module]
pub mod kernels {
    use super::*;

    // =========================================================================
    // 1. Lightning Indexer Anchor E4M3 Scoring (`idx_score_anchor_376`)
    // =========================================================================
    // Stages `[4][128] = 512` f32 anchor Q vectors in `SH_Q` (`2,048 B`), then
    // each of the 8 warps scores 1 pooled E4M3 block key (`128` dims, paged at
    // `128` blocks/page or contiguous) across all 4 Q heads with ReLU weighting
    // and `1 / sqrt(128)` scaling.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(SH_Q, q_anchor_e4m3, k_cache_e4m3, page_table, scores_out),
        no_data_race(SH_Q),
        disjoint_writes(scores_out),
        uniform_barriers
    )]
    pub fn qsa_idx_score_anchor_e4m3(
        q_anchor_e4m3: &[u8],
        k_cache_e4m3: &[u8],
        page_table: &[u32],
        use_paged: u32,
        n_blocks: u32,
        scores_out: &mut [f32],
    ) {
        static mut SH_Q: SharedArray<f32, 512> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;

        // Phase 0: 256 threads cooperatively stage all 512 E4M3 anchor Q dims
        // into `SH_Q[tid * 2 + 0..2]` (unrolled disjoint 2-element tiles per thread).
        let q_len = q_anchor_e4m3.len();
        let q_idx0 = tid * 2;
        let mut qv0 = 0.0f32;
        if q_idx0 < q_len {
            qv0 = decode_e4m3_byte_inline!(q_anchor_e4m3[q_idx0]);
        }
        SH_Q[q_idx0] = qv0;
        let q_idx1 = q_idx0 + 1;
        let mut qv1 = 0.0f32;
        if q_idx1 < q_len {
            qv1 = decode_e4m3_byte_inline!(q_anchor_e4m3[q_idx1]);
        }
        SH_Q[q_idx1] = qv1;
        thread::sync_threads();

        // Phase 1: Every lane reads its 4 contiguous dims (`lane * 4 .. +4`)
        // for all 4 Q heads from read-only `SH_Q`, decodes 4 pooled E4M3 K bytes,
        // butterfly-reduces across 32 lanes, and lane 0 writes `scores_out[g]`.
        let d4 = lane * 4;
        let q0_0 = SH_Q[d4];
        let q0_1 = SH_Q[d4 + 1];
        let q0_2 = SH_Q[d4 + 2];
        let q0_3 = SH_Q[d4 + 3];

        let q1_0 = SH_Q[128 + d4];
        let q1_1 = SH_Q[128 + d4 + 1];
        let q1_2 = SH_Q[128 + d4 + 2];
        let q1_3 = SH_Q[128 + d4 + 3];

        let q2_0 = SH_Q[256 + d4];
        let q2_1 = SH_Q[256 + d4 + 1];
        let q2_2 = SH_Q[256 + d4 + 2];
        let q2_3 = SH_Q[256 + d4 + 3];

        let q3_0 = SH_Q[384 + d4];
        let q3_1 = SH_Q[384 + d4 + 1];
        let q3_2 = SH_Q[384 + d4 + 2];
        let q3_3 = SH_Q[384 + d4 + 3];

        let g = bx * 8 + warp_id;
        let nb = n_blocks as usize;
        if g < nb && g < scores_out.len() {
            let k_len = k_cache_e4m3.len();
            let mut k0 = 0.0f32;
            let mut k1 = 0.0f32;
            let mut k2 = 0.0f32;
            let mut k3 = 0.0f32;
            if use_paged != 0 {
                let pg = g >> 7;
                if pg < page_table.len() {
                    let pp = page_table[pg] as usize;
                    let kbase = (pp * 128 + (g & 127)) * 128 + d4;
                    if kbase < k_len && kbase + 3 < k_len {
                        k0 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase]);
                        k1 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase + 1]);
                        k2 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase + 2]);
                        k3 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase + 3]);
                    }
                }
            } else {
                let kbase = g * 128 + d4;
                if kbase < k_len && kbase + 3 < k_len {
                    k0 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase]);
                    k1 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase + 1]);
                    k2 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase + 2]);
                    k3 = decode_e4m3_byte_inline!(k_cache_e4m3[kbase + 3]);
                }
            }

            let s0 = warp::reduce_sum_f32(q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3);
            let s1 = warp::reduce_sum_f32(q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3);
            let s2 = warp::reduce_sum_f32(q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3);
            let s3 = warp::reduce_sum_f32(q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3);

            if lane == 0 {
                let sum = f32_max_branchless!(0.0f32, s0)
                    + f32_max_branchless!(0.0f32, s1)
                    + f32_max_branchless!(0.0f32, s2)
                    + f32_max_branchless!(0.0f32, s3);
                scores_out[g] = sum * IDX_SCORE_SCALE;
            }
        }
    }

    // =========================================================================
    // 2. 2-Level Top-512 Radix Byte Histogram + Descending Scan + Pivot Select
    // =========================================================================
    // Mirrors `select_top512_l1` SMEM phases (`SH_HIST[8][256]`, `SH_TOT[256]`,
    // `SH_WARP_SCAN[8]`, `SH_PIV_W[8]`) with zero SMEM atomics and provably
    // disjoint writes per thread and per warp.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(SH_HIST, SH_TOT, SH_WARP_SCAN, SH_PIV_W, scores, hist_out, desc_exc_out, pivot_out),
        no_data_race(SH_HIST, SH_TOT, SH_WARP_SCAN, SH_PIV_W),
        disjoint_writes(hist_out, desc_exc_out, pivot_out),
        uniform_barriers
    )]
    pub fn qsa_top512_radix_hist_pivot(
        scores: &[f32],
        prefix: u32,
        mask: u32,
        shift: u32,
        rem_k: u32,
        n_items: u32,
        chunk_stride: u32,
        hist_out: &mut [u32],
        desc_exc_out: &mut [u32],
        pivot_out: &mut [u32],
    ) {
        static mut SH_HIST: SharedArray<u32, 2048> = SharedArray::UNINIT;
        static mut SH_TOT: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut SH_WARP_SCAN: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SH_PIV_W: SharedArray<u32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;
        let base_b = (lane * 8) as u32;

        // Phase 0: Warp-private histogram in registers (`lane` owns 8 buckets
        // `[lane*8 .. lane*8+8)`), then disjoint write to `SH_HIST[tid * 8 + z]`.
        let mut c0 = 0u32;
        let mut c1 = 0u32;
        let mut c2 = 0u32;
        let mut c3 = 0u32;
        let mut c4 = 0u32;
        let mut c5 = 0u32;
        let mut c6 = 0u32;
        let mut c7 = 0u32;

        let g_start = bx * (chunk_stride as usize);
        let n_tot = n_items as usize;
        let g_end_raw = g_start + (chunk_stride as usize);
        let g_end = if g_end_raw < n_tot { g_end_raw } else { n_tot };
        let s_len = scores.len();

        let mut base = g_start;
        while base < g_end {
            let idx = base + tid;
            let my_byte = if idx < g_end && idx < s_len {
                let ord = float_to_ordered_bits_inline!(scores[idx]);
                if (ord & mask) == prefix {
                    (ord >> shift) & 0xFF
                } else {
                    256u32
                }
            } else {
                256u32
            };

            let mut s = 0u32;
            while s < 32 {
                let sb = warp::shuffle(my_byte, s);
                c0 += (sb == base_b) as u32;
                c1 += (sb == base_b + 1) as u32;
                c2 += (sb == base_b + 2) as u32;
                c3 += (sb == base_b + 3) as u32;
                c4 += (sb == base_b + 4) as u32;
                c5 += (sb == base_b + 5) as u32;
                c6 += (sb == base_b + 6) as u32;
                c7 += (sb == base_b + 7) as u32;
                s += 1;
            }
            base += 256;
        }

        let hbase = tid * 8;
        SH_HIST[hbase] = c0;
        SH_HIST[hbase + 1] = c1;
        SH_HIST[hbase + 2] = c2;
        SH_HIST[hbase + 3] = c3;
        SH_HIST[hbase + 4] = c4;
        SH_HIST[hbase + 5] = c5;
        SH_HIST[hbase + 6] = c6;
        SH_HIST[hbase + 7] = c7;
        thread::sync_threads();

        // Phase 1: Reduce 8 per-warp histograms into `SH_TOT[256]`.
        let mut bsum = 0u32;
        let mut w = 0usize;
        while w < 8 {
            bsum += SH_HIST[w * 256 + tid];
            w += 1;
        }
        SH_TOT[tid] = bsum;
        let h_out_idx = bx * 256 + tid;
        if h_out_idx < hist_out.len() {
            hist_out[h_out_idx] = bsum;
        }
        thread::sync_threads();

        // Phase 2: Descending warp inclusive prefix sum (`tid=0 -> bucket 255`).
        let b_desc = 255usize - tid;
        let cnt = SH_TOT[b_desc];
        let mut w_inc = cnt;
        let u1 = warp::shuffle_up(w_inc, 1);
        w_inc += u1 & 0u32.wrapping_sub((lane >= 1) as u32);
        let u2 = warp::shuffle_up(w_inc, 2);
        w_inc += u2 & 0u32.wrapping_sub((lane >= 2) as u32);
        let u4 = warp::shuffle_up(w_inc, 4);
        w_inc += u4 & 0u32.wrapping_sub((lane >= 4) as u32);
        let u8 = warp::shuffle_up(w_inc, 8);
        w_inc += u8 & 0u32.wrapping_sub((lane >= 8) as u32);
        let u16 = warp::shuffle_up(w_inc, 16);
        w_inc += u16 & 0u32.wrapping_sub((lane >= 16) as u32);
        if lane == 31 {
            SH_WARP_SCAN[warp_id] = w_inc;
        }
        thread::sync_threads();

        // Phase 3: Block-level descending prefix + race-free warp-OR pivot broadcast.
        let mut warp_off = 0u32;
        let mut u = 0usize;
        while u < 8 {
            warp_off += SH_WARP_SCAN[u] & 0u32.wrapping_sub((u < warp_id) as u32);
            u += 1;
        }
        let desc_inc = warp_off + w_inc;
        let desc_exc = desc_inc - cnt;

        let d_out_idx = bx * 256 + b_desc;
        if d_out_idx < desc_exc_out.len() {
            desc_exc_out[d_out_idx] = desc_exc;
        }

        let is_piv = (cnt > 0) && (desc_exc < rem_k) && (desc_inc >= rem_k);
        let piv_mask = 0u32.wrapping_sub(is_piv as u32);
        let rem_next = (rem_k.wrapping_sub(desc_exc)) & piv_mask;
        let accept_ge = (desc_inc == rem_k) as u32;
        let mut warp_piv = ((1u32 << 31)
            | ((accept_ge & 1) << 30)
            | ((rem_next & 0x3FFF) << 8)
            | (b_desc as u32))
            & piv_mask;
        warp_piv |= warp::shuffle_xor(warp_piv, 16);
        warp_piv |= warp::shuffle_xor(warp_piv, 8);
        warp_piv |= warp::shuffle_xor(warp_piv, 4);
        warp_piv |= warp::shuffle_xor(warp_piv, 2);
        warp_piv |= warp::shuffle_xor(warp_piv, 1);

        if lane == 0 {
            SH_PIV_W[warp_id] = warp_piv;
        }
        thread::sync_threads();

        // Phase 4: Lane 0 of CTA decodes pivot & total active elements into `pivot_out[bx*4..+4]`.
        if tid == 0 {
            let mut piv_code = 0u32;
            let mut total_active = 0u32;
            let mut k = 0usize;
            while k < 8 {
                piv_code |= SH_PIV_W[k];
                total_active += SH_WARP_SCAN[k];
                k += 1;
            }
            let (piv_b, new_rem, acc_ge) = if (piv_code & (1u32 << 31)) != 0 {
                (
                    piv_code & 0xFF,
                    (piv_code >> 8) & 0x3FFF,
                    (piv_code >> 30) & 1,
                )
            } else {
                (256u32, 0u32, 1u32)
            };
            let pbase = bx * 4;
            if pbase < pivot_out.len() {
                pivot_out[pbase] = piv_b;
            }
            if pbase + 1 < pivot_out.len() {
                pivot_out[pbase + 1] = new_rem;
            }
            if pbase + 2 < pivot_out.len() {
                pivot_out[pbase + 2] = acc_ge;
            }
            if pbase + 3 < pivot_out.len() {
                pivot_out[pbase + 3] = total_active;
            }
        }
    }

    // =========================================================================
    // 3. Deterministic Exclusive Prefix-Sum Pull-Compaction (`#1648 C13`)
    // =========================================================================
    // Eliminates atomic warp-order non-determinism: each 256-thread CTA computes
    // deterministic ascending-ID tie-break ranks via 2-level warp/shared exclusive
    // prefix sums (`SH_EQ_WARP[8]`, `SH_TAKE_WARP[8]`, `SH_RANKS[256]`, `SH_TAKEN[256]`)
    // and pull-gathers compact ascending block IDs into `compact_ids_out[bx*256 + tid]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(SH_EQ_WARP, SH_TAKE_WARP, SH_RANKS, SH_TAKEN, scores, eq_before_cta, compact_ids_out, chunk_counts_out, eq_counts_out),
        no_data_race(SH_EQ_WARP, SH_TAKE_WARP, SH_RANKS, SH_TAKEN),
        disjoint_writes(compact_ids_out, chunk_counts_out, eq_counts_out),
        uniform_barriers
    )]
    pub fn qsa_top512_compact_scan(
        scores: &[f32],
        eq_before_cta: &[u32],
        threshold_bits: u32,
        needed_equal: u32,
        n_blocks: u32,
        compact_ids_out: &mut [i32],
        chunk_counts_out: &mut [u32],
        eq_counts_out: &mut [u32],
    ) {
        static mut SH_EQ_WARP: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SH_TAKE_WARP: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut SH_RANKS: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut SH_TAKEN: SharedArray<u32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;

        let b = bx * 256 + tid;
        let in_range = b < (n_blocks as usize) && b < scores.len();
        let ord = if in_range {
            float_to_ordered_bits_inline!(scores[b])
        } else {
            0u32
        };
        let is_gt = in_range && ord > threshold_bits;
        let is_eq = in_range && ord == threshold_bits;

        // Phase 0: Warp inclusive prefix sum of equal-to-threshold flags (branchless).
        let eq_flag = is_eq as u32;
        let mut eq_inc = eq_flag;
        let e1 = warp::shuffle_up(eq_inc, 1);
        eq_inc += e1 & 0u32.wrapping_sub((lane >= 1) as u32);
        let e2 = warp::shuffle_up(eq_inc, 2);
        eq_inc += e2 & 0u32.wrapping_sub((lane >= 2) as u32);
        let e4 = warp::shuffle_up(eq_inc, 4);
        eq_inc += e4 & 0u32.wrapping_sub((lane >= 4) as u32);
        let e8 = warp::shuffle_up(eq_inc, 8);
        eq_inc += e8 & 0u32.wrapping_sub((lane >= 8) as u32);
        let e16 = warp::shuffle_up(eq_inc, 16);
        eq_inc += e16 & 0u32.wrapping_sub((lane >= 16) as u32);
        if lane == 31 {
            SH_EQ_WARP[warp_id] = eq_inc;
        }
        thread::sync_threads();

        // Phase 1: Block equal-rank + deterministic `take` predicate + warp scan (branchless).
        let mut eq_warp_off = 0u32;
        let mut total_eq = 0u32;
        let mut w = 0usize;
        while w < 8 {
            let wt = SH_EQ_WARP[w];
            eq_warp_off += wt & 0u32.wrapping_sub((w < warp_id) as u32);
            total_eq += wt;
            w += 1;
        }
        let eq_before = if bx < eq_before_cta.len() {
            eq_before_cta[bx]
        } else {
            0u32
        };
        let eq_rank = eq_before + eq_warp_off + (eq_inc - eq_flag);
        let take = is_gt || (is_eq && eq_rank < needed_equal);
        let take_flag = take as u32;

        let mut take_inc = take_flag;
        let t1 = warp::shuffle_up(take_inc, 1);
        take_inc += t1 & 0u32.wrapping_sub((lane >= 1) as u32);
        let t2 = warp::shuffle_up(take_inc, 2);
        take_inc += t2 & 0u32.wrapping_sub((lane >= 2) as u32);
        let t4 = warp::shuffle_up(take_inc, 4);
        take_inc += t4 & 0u32.wrapping_sub((lane >= 4) as u32);
        let t8 = warp::shuffle_up(take_inc, 8);
        take_inc += t8 & 0u32.wrapping_sub((lane >= 8) as u32);
        let t16 = warp::shuffle_up(take_inc, 16);
        take_inc += t16 & 0u32.wrapping_sub((lane >= 16) as u32);
        if lane == 31 {
            SH_TAKE_WARP[warp_id] = take_inc;
        }
        thread::sync_threads();

        // Phase 2: Stage per-thread local rank and taken flag into `SH_RANKS`/`SH_TAKEN`.
        let mut take_warp_off = 0u32;
        let mut total_taken = 0u32;
        let mut tw = 0usize;
        while tw < 8 {
            let wt = SH_TAKE_WARP[tw];
            take_warp_off += wt & 0u32.wrapping_sub((tw < warp_id) as u32);
            total_taken += wt;
            tw += 1;
        }
        let local_rank = take_warp_off + (take_inc - take_flag);
        SH_RANKS[tid] = local_rank;
        SH_TAKEN[tid] = take_flag;
        thread::sync_threads();

        // Phase 3: Race-free pull-gather compaction into `compact_ids_out[bx*256 + tid]`.
        let mut out_id = -1i32;
        if (tid as u32) < total_taken {
            let mut s = 0usize;
            while s < 256 {
                if SH_TAKEN[s] != 0 && SH_RANKS[s] == (tid as u32) {
                    out_id = (bx * 256 + s) as i32;
                }
                s += 1;
            }
        }
        if b < compact_ids_out.len() {
            compact_ids_out[b] = out_id;
        }
        if tid == 0 {
            if bx < chunk_counts_out.len() {
                chunk_counts_out[bx] = total_taken;
            }
            if bx < eq_counts_out.len() {
                eq_counts_out[bx] = total_eq;
            }
        }
    }

    // =========================================================================
    // 4. Dynamic 47/94/188-Chunk Verify Partial-Slot Bounds & Capacity Proof
    // =========================================================================
    // Proves `(r * 24 + h) * chunks + c` bijection and `<= 9,024 <= PART_SLOTS (24,576)`
    // budget across all `live_rows in 1..=8` regimes (`1..2 -> 188`, `3..4 -> 94`, `5..8 -> 47`).
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            part_m_in.len() >= slot_out.len(),
            part_l_in.len() >= slot_out.len(),
            scaled_l_out.len() >= slot_out.len(),
            slot_out.len() >= scaled_l_out.len(),
        ),
    )]
    #[verify(
        no_oob_idx(part_m_in, part_l_in, slot_out, scaled_l_out),
        disjoint_writes(slot_out, scaled_l_out),
        writes_all_elems(slot_out)
    )]
    #[kernel]
    pub fn qsa_sparse_dyn_part_bounds(
        part_m_in: &[f32],
        part_l_in: &[f32],
        live_rows: u32,
        slot_out: &mut [u32],
        scaled_l_out: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < slot_out.len() {
            let m2 = (live_rows <= 2) as usize;
            let m4 = ((live_rows > 2) & (live_rows <= 4)) as usize;
            let m8 = (live_rows > 4) as usize;
            let r2 = (idx / 188) / 24;
            let h2 = (idx / 188) % 24;
            let c2 = idx % 188;
            let r4 = (idx / 94) / 24;
            let h4 = (idx / 94) % 24;
            let c4 = idx % 94;
            let r8 = (idx / 47) / 24;
            let h8 = (idx / 47) % 24;
            let c8 = idx % 47;
            let n_chunks = m2 * 188 + m4 * 94 + m8 * 47;
            let r = m2 * r2 + m4 * r4 + m8 * r8;
            let h = m2 * h2 + m4 * h4 + m8 * h8;
            let c = m2 * c2 + m4 * c4 + m8 * c8;
            let slot = (r * 24 + h) * n_chunks + c;
            let ok_u = ((live_rows >= 1)
                & (live_rows <= 8)
                & (r < (live_rows as usize))
                & (slot == idx)
                & (slot < VERIFY_PART_USED)
                & (slot < PART_SLOTS)) as u32;
            let pm = part_m_in[idx];
            let pl = part_l_in[idx];
            let keep_l = ok_u & ((pm > -1e29f32) as u32);
            slot_out[idx] = (ok_u << 31) | (slot as u32);
            scaled_l_out[idx] = f32::from_bits(pl.to_bits() & 0u32.wrapping_sub(keep_l));
        }
    }

    // =========================================================================
    // 5. Verify `merge_quad4` (`4` rows x `768` stride = `3,072` f32 = `12,288 B`)
    // =========================================================================
    // Exact widened Iter-4 `merge_quad4_verify` layout supporting `chunks in {47, 94, 188}`:
    // - `SH_ACC[1024]` (`4 * 256` f32 = `4,096 B`)
    // - `SH_W[1024]`   (`4 * 256` f32 = `4,096 B`)
    // - `SH_L[1024]`   (`4 * 256` f32 = `4,096 B`)
    // Grid: `24 * ceil(live_rows / 4)` CTAs (`bx % 24 = head h`, `bx / 24 = row_group`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(SH_ACC, SH_W, SH_L, part_o, part_m, part_l, gates, out),
        no_data_race(SH_ACC, SH_W, SH_L),
        disjoint_writes(out),
        uniform_barriers
    )]
    pub fn qsa_merge_quad4_verified(
        part_o: &[f32],
        part_m: &[f32],
        part_l: &[f32],
        gates: &[f32],
        live_rows: u32,
        chunks_u: u32,
        out: &mut [f32],
    ) {
        static mut SH_ACC: SharedArray<f32, 1024> = SharedArray::UNINIT;
        static mut SH_W: SharedArray<f32, 1024> = SharedArray::UNINIT;
        static mut SH_L: SharedArray<f32, 1024> = SharedArray::UNINIT;

        let _ = lc;
        let tid = thread::threadIdx_x() as usize;
        let bx = thread::blockIdx_x() as usize;
        let h = bx % 24;
        let rg = bx / 24;
        let r0 = rg * 4;
        let live = live_rows as usize;
        let chunks = if (chunks_u as usize) <= 256 {
            chunks_u as usize
        } else {
            256usize
        };

        let j = tid / 64; // row within quad (0..4)
        let ltid = tid % 64; // thread within row (0..64)
        let lane = tid % 32; // lane within warp (0..32)
        let r = r0 + j;
        let idx_base = (r * 24 + h) * chunks;

        // Phase 0: Each of the 2 warps per row computes `m_glob` over `0..chunks` (branchless),
        // then all 64 threads stage `SH_W[j*256 + cs]` and `SH_L[j*256 + cs]`.
        let mut m_glob = -1e30f32;
        if r < live {
            let pm_len = part_m.len();
            let mut c = lane;
            while c < chunks {
                let gidx = idx_base + c;
                if gidx < pm_len {
                    m_glob = f32_max_branchless!(m_glob, part_m[gidx]);
                }
                c += 32;
            }
        }
        m_glob = f32_max_branchless!(m_glob, warp::shuffle_xor_f32(m_glob, 16));
        m_glob = f32_max_branchless!(m_glob, warp::shuffle_xor_f32(m_glob, 8));
        m_glob = f32_max_branchless!(m_glob, warp::shuffle_xor_f32(m_glob, 4));
        m_glob = f32_max_branchless!(m_glob, warp::shuffle_xor_f32(m_glob, 2));
        m_glob = f32_max_branchless!(m_glob, warp::shuffle_xor_f32(m_glob, 1));

        let pm_len = part_m.len();
        let pl_len = part_l.len();
        let wbase = tid * 4; // == j * 256 + ltid * 4 (exact row-j chunk base!)
        let c4 = ltid * 4;

        let cs0 = c4;
        let g0 = idx_base + cs0;
        let mut w0 = 0.0f32;
        let mut l0 = 0.0f32;
        if r < live && cs0 < chunks && g0 < pm_len && g0 < pl_len {
            w0 = device_expf_inline!(part_m[g0] - m_glob);
            l0 = part_l[g0];
        }
        SH_W[wbase] = w0;
        SH_L[wbase] = l0;

        let cs1 = c4 + 1;
        let g1 = idx_base + cs1;
        let mut w1 = 0.0f32;
        let mut l1 = 0.0f32;
        if r < live && cs1 < chunks && g1 < pm_len && g1 < pl_len {
            w1 = device_expf_inline!(part_m[g1] - m_glob);
            l1 = part_l[g1];
        }
        SH_W[wbase + 1] = w1;
        SH_L[wbase + 1] = l1;

        let cs2 = c4 + 2;
        let g2 = idx_base + cs2;
        let mut w2 = 0.0f32;
        let mut l2 = 0.0f32;
        if r < live && cs2 < chunks && g2 < pm_len && g2 < pl_len {
            w2 = device_expf_inline!(part_m[g2] - m_glob);
            l2 = part_l[g2];
        }
        SH_W[wbase + 2] = w2;
        SH_L[wbase + 2] = l2;

        let cs3 = c4 + 3;
        let g3 = idx_base + cs3;
        let mut w3 = 0.0f32;
        let mut l3 = 0.0f32;
        if r < live && cs3 < chunks && g3 < pm_len && g3 < pl_len {
            w3 = device_expf_inline!(part_m[g3] - m_glob);
            l3 = part_l[g3];
        }
        SH_W[wbase + 3] = w3;
        SH_L[wbase + 3] = l3;
        thread::sync_threads();

        // Phase 1: 64 threads/row accumulate `0..chunks` (`c < 256`) for 4 contiguous dims
        // `t4 = ltid * 4 .. +4`, normalize by `l_sum`, and stage into `SH_ACC[tid*4..+4]`.
        let t4 = ltid * 4;
        let po_len = part_o.len();
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut l_sum = 0.0f32;

        if r < live {
            let mut c = 0usize;
            while c < 256 {
                if c < chunks {
                    let wv = SH_W[j * 256 + c];
                    let lv = SH_L[j * 256 + c];
                    let pbase = (idx_base + c) * 256 + t4;
                    if pbase < po_len && pbase + 3 < po_len {
                        acc0 += part_o[pbase] * wv;
                        acc1 += part_o[pbase + 1] * wv;
                        acc2 += part_o[pbase + 2] * wv;
                        acc3 += part_o[pbase + 3] * wv;
                    }
                    l_sum += lv * wv;
                }
                c += 1;
            }
        }
        let inv_l = if l_sum > 0.0f32 { 1.0f32 / l_sum } else { 0.0f32 };
        let abase = tid * 4;
        SH_ACC[abase] = acc0 * inv_l;
        SH_ACC[abase + 1] = acc1 * inv_l;
        SH_ACC[abase + 2] = acc2 * inv_l;
        SH_ACC[abase + 3] = acc3 * inv_l;
        thread::sync_threads();

        // Phase 2: Sigmoid output gate + padded-tail zero into per-CTA quad buffer
        // `out[bx * 1024 + row_in_quad * 256 + tid]` (`bx = rg * 24 + h`, 4 rows x 256 dims).
        let g_len = gates.len();
        let o_len = out.len();
        let cta_out_base = bx * 1024;

        let mut o0 = 0.0f32;
        let g0_idx = (r0 * 24 + h) * 256 + tid;
        if r0 < live && g0_idx < g_len {
            let sig = 1.0f32 / (1.0f32 + device_expf_inline!(-gates[g0_idx]));
            o0 = SH_ACC[tid] * sig;
        }
        let dst0 = cta_out_base + tid;
        if dst0 < o_len {
            out[dst0] = o0;
        }

        let mut o1 = 0.0f32;
        let g1_idx = ((r0 + 1) * 24 + h) * 256 + tid;
        if r0 + 1 < live && g1_idx < g_len {
            let sig = 1.0f32 / (1.0f32 + device_expf_inline!(-gates[g1_idx]));
            o1 = SH_ACC[256 + tid] * sig;
        }
        let dst1 = cta_out_base + 256 + tid;
        if dst1 < o_len {
            out[dst1] = o1;
        }

        let mut o2 = 0.0f32;
        let g2_idx = ((r0 + 2) * 24 + h) * 256 + tid;
        if r0 + 2 < live && g2_idx < g_len {
            let sig = 1.0f32 / (1.0f32 + device_expf_inline!(-gates[g2_idx]));
            o2 = SH_ACC[512 + tid] * sig;
        }
        let dst2 = cta_out_base + 512 + tid;
        if dst2 < o_len {
            out[dst2] = o2;
        }

        let mut o3 = 0.0f32;
        let g3_idx = ((r0 + 3) * 24 + h) * 256 + tid;
        if r0 + 3 < live && g3_idx < g_len {
            let sig = 1.0f32 / (1.0f32 + device_expf_inline!(-gates[g3_idx]));
            o3 = SH_ACC[768 + tid] * sig;
        }
        let dst3 = cta_out_base + 768 + tid;
        if dst3 < o_len {
            out[dst3] = o3;
        }
    }

    // =========================================================================
    // 6. Virtual-to-Physical Top-512 + Unpooled Causal Tail + Paged KV Mapping
    // =========================================================================
    // Maps sparse virtual KV position `vi` (`0..sel_toks` from Top-512 block IDs,
    // `sel_toks..` from unpooled causal tail `[tail_start .. raw_npos)`) with
    // hard causal visibility clamp `p < raw_npos` and paged KV lookup (`512` tok/page).
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(block_ids, page_table, phys_slot_out),
        disjoint_writes(phys_slot_out)
    )]
    #[kernel]
    pub fn qsa_sparse_vpos_causal_map(
        block_ids: &[i32],
        page_table: &[u32],
        k_cnt: u32,
        tail_start: u32,
        raw_npos: u32,
        use_paged: u32,
        phys_slot_out: &mut [u32],
    ) {
        let vi = thread::index_1d().get();
        if vi < phys_slot_out.len() {
            let sel_toks = (k_cnt as usize) * 4;
            let raw_npos_u = raw_npos as usize;
            let pt_len = page_table.len();
            let mut out_slot = u32::MAX;

            if vi < sel_toks {
                let b_idx = vi >> 2;
                if b_idx < block_ids.len() {
                    let bid = block_ids[b_idx];
                    if bid >= 0 {
                        let p = ((bid as usize) << 2) | (vi & 3);
                        if p < raw_npos_u {
                            if use_paged != 0 {
                                let pg = p >> 9;
                                if pg < pt_len {
                                    let pp = page_table[pg];
                                    if pp != u32::MAX {
                                        out_slot = pp * 512 + ((p & 511) as u32);
                                    }
                                }
                            } else {
                                out_slot = p as u32;
                            }
                        }
                    }
                }
            } else {
                let p = (tail_start as usize) + (vi - sel_toks);
                if p < raw_npos_u {
                    if use_paged != 0 {
                        let pg = p >> 9;
                        if pg < pt_len {
                            let pp = page_table[pg];
                            if pp != u32::MAX {
                                out_slot = pp * 512 + ((p & 511) as u32);
                            }
                        }
                    } else {
                        out_slot = p as u32;
                    }
                }
            }

            phys_slot_out[vi] = out_slot;
        }
    }
}
