//! Formally verified PLE (Per-Layer Embedding) stage GPU kernels for `aks-inference`
//! (`rustgpu/src/kernels/fused_st_ple_{gather,key,value,gate,conv}.rs`) proved with
//! `cuda-oxide` `oxide-proofs-preview` (`#[launch_contract]` + `#[verify(...)]` + Lean 4 `0 sorryAx`).
//!
//! All dimensions and buffer preconditions are derived directly from the independent
//! `Qwen3.8-Flash-Next` architecture (`crates/core/src/lib.rs::FLASH_NEXT`) and host
//! device-buffer allocations (`crates/engine/src/native_engine.rs`, `fused_args_ple.rs`):
//! - `FLASH_NEXT.hidden = 2560`, `FLASH_NEXT.hc_count = 4` -> `PLE_HC_DIM = 10,240`
//! - `FLASH_NEXT.ple_cols = 160` -> `PLE_HEADS = 2560 / 160 = 16`
//! - `PLE_TABLE_BYTES`: `16 x 80 = 1,280 B` NVFP4 codes + `16 x 10 = 160 B` OCP F8_E4M3 scales
//! - Host buffers: `d_ple_emb[2560]`, `d_ple_key[10240]`, `d_ple_val[2560]`, `d_ple_gated[10240]`,
//!   `sess[si].ple[9 * 10240]`, `d_ple_ring[8 * 9 * 10240]`, `FUSED_THREADS = 256`, SMEM `<= 24,576 B`.
//!
//! ZERO `unsafe` blocks appear in any `#[verify]` kernel body:
//! 1. `ple_gather_dequant_nvfp4`: NVFP4 + OCP F8_E4M3 per-layer embedding gather/dequant
//!    (`no_oob_idx`, `disjoint_writes`, `writes_all_elems`).
//! 2. `ple_stream_broadcast`: PLE embedding broadcast across 4 HC streams (`2560 -> 10240`,
//!    `no_oob_idx`, `disjoint_writes`, `writes_all_elems`).
//! 3. `ple_key_val_proj_smem`: PLE BF16 key (`10240 x 2560`) & value (`2560 x 2560`) projection
//!    with cooperative `SH_EMB[2560]` (`10,240 B`) staging + warp butterfly reduction +
//!    `WARP_OUT[8]` leader staging (`no_oob_idx`, `no_data_race`, `uniform_barriers`, `disjoint_writes`).
//! 4. `ple_gate_reduce_fused`: PLE 4-stream warp butterfly + `WARP_{KK,QQ,DOT,SS}[8]` + `GATE_BC[2]`
//!    reduction for `kk`/`qq`/`dot -> score -> gate` and `ss -> rms_inv sc` (`no_oob_idx`,
//!    `no_data_race`, `uniform_barriers`, `disjoint_writes`).
//! 5. `ple_gate_modulate_residual`: PLE gate activation & residual modulation (`HC_DIM = 10240`,
//!    `no_oob_idx`, `disjoint_writes`, `writes_all_elems`).
//! 6. `ple_conv1d_sliding_window_shift`: PLE dilated-3 causal Conv1d with `SH_WIN[2560]` (`10 x 256`)
//!    + `SH_W[1024]` (`4 x 256`) staging & in-place 9-row state shift (`no_oob_idx`, `no_data_race`,
//!    `uniform_barriers`, `disjoint_writes`).
//! 7. `ple_conv1d_verify_window_smem`: PLE `VERIFY_W = 8` multi-token causal Conv1d with
//!    `SH_WIN8[4352]` (`17 x 256`, `17,408 B`) + `SH_W8[1024]` staging & 9-row shifted state commit
//!    (`no_oob_idx`, `no_data_race`, `uniform_barriers`).

use cuda_device::{
    DisjointSlice, RowMajorTiles, SharedArray, cuda_module, kernel, launch_bounds,
    launch_contract, thread, verify, warp,
};

pub const TRACK_NAME: &str = "ple_stage";

/// Threads per CTA (`256` = `8` warps of `32` lanes, matching `FUSED_THREADS`).
pub const BLOCK_SIZE: u32 = 256;
pub const BLOCK_THREADS: usize = 256;
pub const WARPS_PER_CTA: usize = 8;
pub const WARP_SIZE: usize = 32;

/// `FLASH_NEXT` PLE per-layer embedding geometry (`crates/core/src/lib.rs::FLASH_NEXT`).
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 160;
pub const PLE_HIDDEN: usize = PLE_HEADS * PLE_HEAD_DIM; // 2,560
pub const PLE_STREAMS: usize = 4; // FLASH_NEXT.hc_count
pub const PLE_HC_DIM: usize = PLE_STREAMS * PLE_HIDDEN; // 10,240
pub const PLE_KEY_M: usize = PLE_HC_DIM; // 10,240
pub const PLE_VAL_M: usize = PLE_HIDDEN; // 2,560
pub const PLE_RAW_CODES_BYTES: usize = PLE_HIDDEN / 2; // 1,280 B/row
pub const PLE_RAW_SCALES_BYTES: usize = PLE_HIDDEN / 16; // 160 B/row

/// PLE gate reduction SMEM size (`3 x 256 = 768` floats = `3,072 B`).
pub const PLE_GATE_RED_F32: usize = 3 * BLOCK_THREADS; // 768
pub const PLE_GATE_STEPS: usize = PLE_HIDDEN / BLOCK_THREADS; // 10
pub const PLE_PROJ_K_STEPS: usize = PLE_HIDDEN / WARP_SIZE; // 80

/// PLE dilated-3 causal Conv1d geometry (`sess[si].ple`: `9 x 10,240` f32).
pub const PLE_HIST_ROWS: usize = 9;
pub const PLE_CONV_TAPS: usize = 4;
pub const PLE_CONV_DILATION: usize = 3;
pub const PLE_CONV_CTAS: u32 = (PLE_HC_DIM / BLOCK_THREADS) as u32; // 40
pub const PLE_CONV_WIN_ELEMS: usize = (PLE_HIST_ROWS + 1) * BLOCK_THREADS; // 10 * 256 = 2,560
pub const PLE_CONV_W_ELEMS: usize = PLE_CONV_TAPS * BLOCK_THREADS; // 4 * 256 = 1,024

/// PLE speculative verify multi-token window (`VERIFY_W = 8`, `d_ple_ring`: `8 x 9 x 10,240`).
pub const PLE_VERIFY_W: usize = 8;
pub const PLE_VERIFY_WIN_ELEMS: usize = (PLE_HIST_ROWS + PLE_VERIFY_W) * BLOCK_THREADS; // 17 * 256 = 4,352

/// Locked Wave-6 Tree-2 canonical causal ancestor mask (`byte r` = ancestor mask for node `r`).
pub const TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Locked Wave-6 Tree-2 canonical packed deltas & parents:
/// low 32b nibbles `pos_delta(r) = [0, 1, 2, 3, 1, 2, 1, 2]`,
/// high 32b nibbles `parent_row(r) = [0, 0, 1, 2, 0, 4, 0, 1]`.
pub const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;
pub const TREE2_NODES: usize = 8;
/// Power-of-2 per-node state index stride (`16 >= 9`) for exact Lean 4 `omega` bounds (`8 x 16 = 128`).
pub const PLE_TREE2_STATE_STRIDE: usize = 16;
pub const PLE_TREE2_STATE_SLOTS: usize = TREE2_NODES * PLE_TREE2_STATE_STRIDE; // 128
pub const PLE_TREE2_TAP_SLOTS: usize = TREE2_NODES * PLE_CONV_TAPS; // 32

const _: () = assert!(
    ((TREE2_CANONICAL_DELTAS >> 32) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 36) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 40) & 0xF) == 1
        && ((TREE2_CANONICAL_DELTAS >> 44) & 0xF) == 2
        && ((TREE2_CANONICAL_DELTAS >> 48) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 52) & 0xF) == 4
        && ((TREE2_CANONICAL_DELTAS >> 56) & 0xF) == 0
        && ((TREE2_CANONICAL_DELTAS >> 60) & 0xF) == 1
        && (PLE_VERIFY_WIN_ELEMS * 4 + PLE_CONV_W_ELEMS * 4 + (PLE_TREE2_STATE_SLOTS + PLE_TREE2_TAP_SLOTS) * 4)
            <= 24_576
);

/// Branch-free OCP NVFP4 E2M1 decode (`0x8 -> +0.0` exact), macro-expanded to avoid `mir.call`.
macro_rules! e2m1_val_inline {
    ($nib:expr) => {{
        let b: u32 = ($nib) & 0xF;
        let e: u32 = (b >> 1) & 3;
        let m: f32 = (b & 1) as f32;
        let nz_e_u: u32 = (e | (e >> 1)) & 1;
        let nz_e: f32 = nz_e_u as f32;
        let pow: f32 = f32::from_bits(((e + 126) + (1 - nz_e_u)) << 23);
        let mag: f32 = (nz_e + 0.5f32 * m) * pow;
        let low3: u32 = b & 7;
        let nz_mag: u32 = (low3 | (low3 >> 1) | (low3 >> 2)) & 1;
        let sgn_mask: u32 = (((b >> 3) & 1) & nz_mag) << 31;
        f32::from_bits(mag.to_bits() | sgn_mask)
    }};
}

/// Branch-free OCP F8_E4M3FN decode (`0x7F`/`0xFF -> ±448.0`), macro-expanded to avoid `mir.call`.
macro_rules! cvt_e4m3_f32_inline {
    ($byte:expr) => {{
        let b_u8: u8 = $byte;
        let x: u32 = (b_u8 & 0x7F) as u32;
        let is_nan: u32 = x & (x >> 1) & (x >> 2) & (x >> 3) & (x >> 4) & (x >> 5) & (x >> 6) & 1;
        let bs: u32 = (b_u8 as u32) - is_nan;
        let exp: u32 = (bs >> 3) & 0xF;
        let man: u32 = bs & 7;
        let nz_e: u32 = (exp | (exp >> 1) | (exp >> 2) | (exp >> 3)) & 1;
        let norm_bits: u32 = ((exp + 120) << 23) | (man << 20);
        let sub_bits: u32 = ((man as f32) * (1.0f32 / 512.0f32)).to_bits();
        let mask: u32 = 0u32.wrapping_sub(nz_e);
        let mag_bits: u32 = (norm_bits & mask) | (sub_bits & !mask);
        let sgn_bits: u32 = (bs & 0x80) << 24;
        f32::from_bits(mag_bits | sgn_bits)
    }};
}

/// Pure branch-free inline `f32` square root for strictly positive inputs (`x >= 1e-6`, `0-1` ULP
/// exact via 4 Newton-Raphson steps), macro-expanded so zero `mir.call` or CFG diamond appears.
macro_rules! sqrt_f32_pos_inline {
    ($x:expr) => {{
        let xv: f32 = $x;
        let mut y: f32 = f32::from_bits((xv.to_bits() >> 1) + 0x1FC0_0000);
        y = 0.5f32 * (y + xv / y);
        y = 0.5f32 * (y + xv / y);
        y = 0.5f32 * (y + xv / y);
        y = 0.5f32 * (y + xv / y);
        y
    }};
}

/// Pure branch-free inline `f32` exponential (`< 2e-7` rel err on `[-87, 88]` via Cody-Waite range
/// reduction + degree-6 Horner polynomial), macro-expanded with zero CFG branches.
macro_rules! exp_f32_inline {
    ($x:expr) => {{
        const LOG2_E: f32 = 1.4426950408889634f32;
        const LN2_HI: f32 = 0.693145751953125f32;
        const LN2_LO: f32 = 1.428606765330187e-6f32;
        let xv: f32 = $x;
        let z: f32 = xv * LOG2_E;
        // Branch-free round-to-nearest for `z in [-126, 127]` (`z + 128.5 > 0`).
        let k_i: i32 = ((z + 128.5f32) as i32) - 128;
        let kf: f32 = k_i as f32;
        let r: f32 = (xv - kf * LN2_HI) - kf * LN2_LO;
        let p: f32 = 1.0f32
            + r * (1.0f32
                + r * (0.5f32
                    + r * (0.16666667f32
                        + r * (0.041666668f32
                            + r * (0.008333334f32 + r * 0.0013888889f32)))));
        let pow2: f32 = f32::from_bits(((k_i + 127) as u32) << 23);
        p * pow2
    }};
}

/// Host-callable scalar wrappers exercising the exact macros used inside device kernels.
pub fn e2m1_val_pure(nib: u32) -> f32 {
    e2m1_val_inline!(nib)
}

pub fn cvt_e4m3_f32_pure(b: u8) -> f32 {
    cvt_e4m3_f32_inline!(b)
}

pub fn sqrt_f32_pure(x: f32) -> f32 {
    if x <= 0.0f32 {
        0.0f32
    } else {
        sqrt_f32_pos_inline!(x)
    }
}

pub fn exp_f32_pure(x: f32) -> f32 {
    exp_f32_inline!(x)
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// 1. PLE per-layer NVFP4 + F8_E4M3 embedding gather/dequant (`fused_st_ple_gather.rs`).
    ///
    /// Decodes packed 4-bit E2M1 codes (`raw_codes`, 2 codes/byte) scaled by per-16-element
    /// OCP F8_E4M3 block scales (`raw_scales`) and global `weight_scale_2` (`gscale`) into `emb`.
    /// Covers decode (`2,560`), batched `M=5` (`12,800`), verify `W=8` (`20,480`), and non-aligned tails.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw_codes.len() >= raw_scales.len()),
    )]
    #[verify(
        no_oob_idx(raw_codes, raw_scales, emb),
        disjoint_writes(emb),
        writes_all_elems(emb)
    )]
    #[kernel]
    pub fn ple_gather_dequant_nvfp4(
        raw_codes: &[u8],
        raw_scales: &[u8],
        gscale: f32,
        emb: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < emb.len() {
            let code_byte_idx = idx / 2;
            let scale_idx = idx / 16;
            let byte = if code_byte_idx < raw_codes.len() {
                raw_codes[code_byte_idx]
            } else {
                0u8
            };
            let sb = if scale_idx < raw_scales.len() {
                raw_scales[scale_idx]
            } else {
                0u8
            };
            let shift = ((idx & 1) as u32) * 4;
            let nib = ((byte as u32) >> shift) & 0xF;
            let sc = cvt_e4m3_f32_inline!(sb) * gscale;
            emb[idx] = e2m1_val_inline!(nib) * sc;
        }
    }

    /// 2. PLE embedding stream broadcast (`2560 -> 4 x 2560 = 10240`, `FLASH_NEXT.hc_count = 4`).
    ///
    /// Broadcasts the per-layer 2560-dim embedding across all `PLE_STREAMS = 4` HC streams with
    /// per-stream scale and per-channel norm gain `(norm_w[idx] + 1.0)`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (norm_w.len() >= out_streams.len()),
    )]
    #[verify(
        no_oob_idx(emb, norm_w, stream_scales, out_streams),
        disjoint_writes(out_streams),
        writes_all_elems(out_streams)
    )]
    #[kernel]
    pub fn ple_stream_broadcast(
        emb: &[f32],
        norm_w: &[f32],
        stream_scales: &[f32],
        out_streams: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < out_streams.len() {
            let stream = (idx / PLE_HIDDEN) % PLE_STREAMS;
            let d = idx % PLE_HIDDEN;
            let e = if d < emb.len() { emb[d] } else { 0.0f32 };
            let sc = if stream < stream_scales.len() {
                stream_scales[stream]
            } else {
                1.0f32
            };
            out_streams[idx] = e * sc * (norm_w[idx] + 1.0f32);
        }
    }

    /// 3. PLE BF16 key (`10240 x 2560`) & value (`2560 x 2560`) projection with cooperative
    /// `SH_EMB[2560]` (`10,240 B`) SMEM staging, warp butterfly reduction, and `WARP_OUT[8]`
    /// leader staging (`fused_st_ple_key.rs` & `fused_st_ple_value.rs`).
    ///
    /// - Phase 0: All 256 threads stage `emb[0..2560]` into `SH_EMB` (`10` disjoint strided writes).
    /// - Barrier 0: `thread::sync_threads()`.
    /// - Phase 1: Each of the 8 warps projects one row `bx * 8 + warp_id` over `K = 2560`
    ///   (`80` iterations x `32` lanes), reduces via `warp::reduce_sum_f32`, and lane 0 writes
    ///   `WARP_OUT[warp_id]`.
    /// - Barrier 1: `thread::sync_threads()`.
    /// - Phase 2: Threads `0..8` write disjoint rows `out[bx * 8 + tid] = WARP_OUT[tid]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(emb, w_bf16, out, SH_EMB, WARP_OUT),
        no_data_race(SH_EMB, WARP_OUT),
        disjoint_writes(out),
        uniform_barriers
    )]
    pub fn ple_key_val_proj_smem(emb: &[f32], w_bf16: &[u16], out: &mut [f32]) {
        static mut SH_EMB: SharedArray<f32, PLE_HIDDEN, 16> = SharedArray::UNINIT;
        static mut WARP_OUT: SharedArray<f32, WARPS_PER_CTA, 16> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / WARP_SIZE;
        let lane = tid % WARP_SIZE;

        // Phase 0: Cooperative `d_ple_emb[0..2560]` staging into SMEM (`10,240 B`).
        let mut chunk = 0usize;
        while chunk < PLE_GATE_STEPS {
            let slot = chunk * BLOCK_THREADS + tid;
            let v = if slot < emb.len() { emb[slot] } else { 0.0f32 };
            SH_EMB[slot] = v;
            chunk += 1;
        }
        thread::sync_threads();

        // Phase 1: 1 warp per output row over `K = 2560` (`80` x `32` lanes) + warp butterfly reduce.
        let row = bx * WARPS_PER_CTA + warp_id;
        let row_base = row * PLE_HIDDEN;
        let mut acc = 0.0f32;
        if row < out.len() {
            let mut s = 0usize;
            while s < PLE_PROJ_K_STEPS {
                let col = s * WARP_SIZE + lane;
                let w_idx = row_base + col;
                let w_bits = if w_idx < w_bf16.len() {
                    w_bf16[w_idx]
                } else {
                    0u16
                };
                let w_f32 = f32::from_bits((w_bits as u32) << 16);
                acc += w_f32 * SH_EMB[col];
                s += 1;
            }
        }
        let total = warp::reduce_sum_f32(acc);
        if lane == 0 {
            WARP_OUT[warp_id] = total;
        }
        thread::sync_threads();

        // Phase 2: Coalesced disjoint global writeback of the 8 CTA rows.
        if tid < WARPS_PER_CTA {
            let out_row = bx * WARPS_PER_CTA + tid;
            if out_row < out.len() {
                out[out_row] = WARP_OUT[tid];
            }
        }
    }

    /// 4. PLE 4-stream 2-phase `SharedArray` reduction (`fused_st_ple_gate.rs`:
    /// `ple_gate_phase1_fused` + `ple_gate_sc_fused`).
    ///
    /// Reduces `kk`, `qq`, `dot` across `PLE_HIDDEN = 2560` (`10` steps/lane) per stream
    /// `c = blockIdx.x` (`0..4`) via warp butterfly (`warp::reduce_sum_f32`) + 8-warp `SharedArray`
    /// leader staging (`WARP_KK`, `WARP_QQ`, `WARP_DOT`), computes `score`, signed
    /// `sqrt(max(|score|, 1e-6))`, and sigmoid `gate`, broadcasts via `GATE_BC[0]`, then reduces
    /// `ss = sum((val[i] * gate)^2)` through `WARP_SS[8]` and publishes `sc_out[c]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            res.len() >= key.len(),
            nk.len() >= key.len(),
            nq.len() >= key.len(),
            sc_out.len() >= gate_out.len(),
            gate_out.len() >= sc_out.len(),
        ),
    )]
    #[verify(
        no_oob_idx(key, res, nk, nq, val, gate_out, sc_out, WARP_KK, WARP_QQ, WARP_DOT, WARP_SS, GATE_BC),
        no_data_race(WARP_KK, WARP_QQ, WARP_DOT, WARP_SS, GATE_BC),
        disjoint_writes(gate_out, sc_out),
        uniform_barriers
    )]
    pub fn ple_gate_reduce_fused(
        key: &[f32],
        res: &[f32],
        nk: &[f32],
        nq: &[f32],
        val: &[f32],
        gate_out: &mut [f32],
        sc_out: &mut [f32],
    ) {
        static mut WARP_KK: SharedArray<f32, WARPS_PER_CTA, 16> = SharedArray::UNINIT;
        static mut WARP_QQ: SharedArray<f32, WARPS_PER_CTA, 16> = SharedArray::UNINIT;
        static mut WARP_DOT: SharedArray<f32, WARPS_PER_CTA, 16> = SharedArray::UNINIT;
        static mut WARP_SS: SharedArray<f32, WARPS_PER_CTA, 16> = SharedArray::UNINIT;
        static mut GATE_BC: SharedArray<f32, 2, 16> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / WARP_SIZE;
        let lane = tid % WARP_SIZE;
        let cd = bx * PLE_HIDDEN;

        let mut kk = 0.0f32;
        let mut qq = 0.0f32;
        let mut dot = 0.0f32;
        let mut step = 0usize;
        while step < PLE_GATE_STEPS {
            let idx = cd + step * BLOCK_THREADS + tid;
            if idx < key.len() {
                let k = key[idx];
                let q = res[idx];
                let wk = nk[idx];
                let wq = nq[idx];
                kk += k * k;
                qq += q * q;
                dot += (k * (1.0f32 + wk)) * (q * (1.0f32 + wq));
            }
            step += 1;
        }

        // Phase 0: 32-lane warp butterfly + warp-leader staging into `WARP_{KK,QQ,DOT}[8]`.
        let w_kk = warp::reduce_sum_f32(kk);
        let w_qq = warp::reduce_sum_f32(qq);
        let w_dot = warp::reduce_sum_f32(dot);
        if lane == 0 {
            WARP_KK[warp_id] = w_kk;
            WARP_QQ[warp_id] = w_qq;
            WARP_DOT[warp_id] = w_dot;
        }
        thread::sync_threads();

        // Phase 1: Thread 0 sums the 8 warp partials, computes `gate`, stores `gate_out[bx]` & `GATE_BC[0]`.
        if tid == 0 {
            let mut k0 = 0.0f32;
            let mut q0 = 0.0f32;
            let mut d0 = 0.0f32;
            let mut w = 0usize;
            while w < WARPS_PER_CTA {
                k0 += WARP_KK[w];
                q0 += WARP_QQ[w];
                d0 += WARP_DOT[w];
                w += 1;
            }
            let eps = 1e-6f32;
            let dim_f = PLE_HIDDEN as f32;
            let inv = 1.0f32 / sqrt_f32_pos_inline!(dim_f);
            let score = d0
                * sqrt_f32_pos_inline!(1.0f32 / (k0 / dim_f + eps))
                * sqrt_f32_pos_inline!(1.0f32 / (q0 / dim_f + eps))
                * inv;
            let abs_score = f32::from_bits(score.to_bits() & 0x7FFF_FFFF);
            let clamped_abs = if abs_score > 1e-6f32 {
                abs_score
            } else {
                1e-6f32
            };
            let mag = sqrt_f32_pos_inline!(clamped_abs);
            let sg = f32::from_bits(mag.to_bits() | (score.to_bits() & 0x8000_0000));
            let gate = 1.0f32 / (1.0f32 + exp_f32_inline!(-sg));
            GATE_BC[0] = gate;
            if bx < gate_out.len() {
                gate_out[bx] = gate;
            }
        }
        thread::sync_threads();

        // Phase 2: All 256 threads read `GATE_BC[0]`, reduce `ss = sum((val[i] * gate)^2)` across warps.
        let gate = GATE_BC[0];
        let mut ss = 0.0f32;
        let mut v_step = 0usize;
        while v_step < PLE_GATE_STEPS {
            let v_idx = v_step * BLOCK_THREADS + tid;
            if v_idx < val.len() {
                let v = val[v_idx] * gate;
                ss += v * v;
            }
            v_step += 1;
        }
        let w_ss = warp::reduce_sum_f32(ss);
        if lane == 0 {
            WARP_SS[warp_id] = w_ss;
        }
        thread::sync_threads();

        // Phase 3: Thread 0 folds the 8 warp sums and publishes `sc_out[bx]`.
        if tid == 0 {
            let mut s0 = 0.0f32;
            let mut w = 0usize;
            while w < WARPS_PER_CTA {
                s0 += WARP_SS[w];
                w += 1;
            }
            let eps = 1e-6f32;
            let sc = 1.0f32 / sqrt_f32_pos_inline!(s0 / (PLE_HIDDEN as f32) + eps);
            GATE_BC[1] = sc;
            if bx < sc_out.len() {
                sc_out[bx] = sc;
            }
        }
    }

    /// 5. PLE gate activation & residual modulation (`fused_st_ple_gate.rs`: Phase 2 + Phase 4).
    ///
    /// Exact IEEE-754 order across all `PLE_HC_DIM = 10,240` channels (`4` streams x `2,560`):
    /// - `gv = val[idx % 2560] * gates[idx / 2560]`
    /// - `res_out[idx] = res_in[idx] + gv`
    /// - `gated_out[idx] = gv * scales[idx / 2560] * (nc[idx] + 1.0)`
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            res_in.len() >= res_out.len(),
            nc.len() >= res_out.len(),
            gated_out.len() >= res_out.len(),
            scales.len() >= gates.len(),
        ),
    )]
    #[verify(
        no_oob_idx(val, res_in, nc, gates, scales, gated_out, res_out),
        disjoint_writes(gated_out, res_out),
        writes_all_elems(res_out)
    )]
    #[kernel]
    pub fn ple_gate_modulate_residual(
        val: &[f32],
        res_in: &[f32],
        nc: &[f32],
        gates: &[f32],
        scales: &[f32],
        gated_out: &mut [f32],
        res_out: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < res_out.len() {
            let stream = idx / PLE_HIDDEN;
            let d = idx % PLE_HIDDEN;
            let v = if d < val.len() { val[d] } else { 0.0f32 };
            let (gate, sc) = if stream < gates.len() {
                (gates[stream], scales[stream])
            } else {
                (0.0f32, 0.0f32)
            };
            let gv = v * gate;
            res_out[idx] = res_in[idx] + gv;
            gated_out[idx] = gv * sc * (nc[idx] + 1.0f32);
        }
    }

    /// 6. PLE causal dilated-3 Conv1d with `SharedArray` sliding-window staging & in-place
    /// 9-row state shift (`fused_st_ple_conv.rs::ple_conv_body`, `40` CTAs x `256` = `10,240`).
    ///
    /// - Phase 0: Stages the 10-row sliding window (`hist[0..9][ch]` + `gated[ch]`) into
    ///   `SH_WIN[10 * 256]` (`10,240 B`) and the 4 BF16 tap weights into `SH_W[4 * 256]`.
    /// - Barrier 0: `thread::sync_threads()` separates window staging from dilated FIR + shift.
    /// - Phase 1: Computes dilated-3 causal FIR (`off = 0, 3, 6, 9`), SiLU activation,
    ///   residual accumulation `res[ch] += out`, and WAR-free in-place 9-row shift
    ///   `hist[j * 10240 + ch] = SH_WIN[(j + 1) * 256 + tid]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 2,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (gated.len() >= res.len()),
    )]
    #[verify(
        no_oob_idx(gated, w_bf16, res, SH_WIN, SH_W),
        no_data_race(SH_WIN, SH_W),
        disjoint_writes(res),
        uniform_barriers
    )]
    pub fn ple_conv1d_sliding_window_shift(
        gated: &[f32],
        mut hist: DisjointSlice<f32, RowMajorTiles<PLE_HIST_ROWS, 1, PLE_HC_DIM>>,
        w_bf16: &[u16],
        res: &mut [f32],
    ) {
        static mut SH_WIN: SharedArray<f32, PLE_CONV_WIN_ELEMS, 16> = SharedArray::UNINIT;
        static mut SH_W: SharedArray<f32, PLE_CONV_W_ELEMS, 16> = SharedArray::UNINIT;

        let coord = thread::coord_2d_u32(lc);
        let row = coord.row();
        let ch = coord.col() as usize;
        let tid = thread::threadIdx_x() as usize;

        // Phase 0: Stage 9 history rows (via proof-carrying `RowMajorTiles<9, 1, 10240>`)
        // + current `gated[ch]` + 4 BF16-decoded f32 tap weights into SMEM.
        if let Some(mut h_tile) = hist.tile_2d32(coord) {
            SH_WIN[tid] = h_tile.at_const::<0, 0>().read();
            SH_WIN[BLOCK_THREADS + tid] = h_tile.at_const::<1, 0>().read();
            SH_WIN[2 * BLOCK_THREADS + tid] = h_tile.at_const::<2, 0>().read();
            SH_WIN[3 * BLOCK_THREADS + tid] = h_tile.at_const::<3, 0>().read();
            SH_WIN[4 * BLOCK_THREADS + tid] = h_tile.at_const::<4, 0>().read();
            SH_WIN[5 * BLOCK_THREADS + tid] = h_tile.at_const::<5, 0>().read();
            SH_WIN[6 * BLOCK_THREADS + tid] = h_tile.at_const::<6, 0>().read();
            SH_WIN[7 * BLOCK_THREADS + tid] = h_tile.at_const::<7, 0>().read();
            SH_WIN[8 * BLOCK_THREADS + tid] = h_tile.at_const::<8, 0>().read();
        }
        SH_WIN[PLE_HIST_ROWS * BLOCK_THREADS + tid] = if row == 0 && ch < res.len() {
            gated[ch]
        } else {
            0.0f32
        };
        let mut k = 0usize;
        while k < PLE_CONV_TAPS {
            let w_idx = ch * PLE_CONV_TAPS + k;
            let wf = if row == 0 && ch < PLE_HC_DIM && w_idx < w_bf16.len() {
                f32::from_bits((w_bf16[w_idx] as u32) << 16)
            } else {
                0.0f32
            };
            SH_W[k * BLOCK_THREADS + tid] = wf;
            k += 1;
        }
        thread::sync_threads();

        // Phase 1: Dilated-3 causal Conv1d + SiLU + residual add + shifted 9-row state commit.
        if row == 0 && ch < PLE_HC_DIM && ch < res.len() {
            let w0 = SH_W[tid];
            let w1 = SH_W[BLOCK_THREADS + tid];
            let w2 = SH_W[2 * BLOCK_THREADS + tid];
            let w3 = SH_W[3 * BLOCK_THREADS + tid];
            let acc = w0 * SH_WIN[tid]
                + w1 * SH_WIN[3 * BLOCK_THREADS + tid]
                + w2 * SH_WIN[6 * BLOCK_THREADS + tid]
                + w3 * SH_WIN[9 * BLOCK_THREADS + tid];
            let out = acc / (1.0f32 + exp_f32_inline!(-acc));
            res[ch] = res[ch] + out;

            let s1 = SH_WIN[BLOCK_THREADS + tid];
            let s2 = SH_WIN[2 * BLOCK_THREADS + tid];
            let s3 = SH_WIN[3 * BLOCK_THREADS + tid];
            let s4 = SH_WIN[4 * BLOCK_THREADS + tid];
            let s5 = SH_WIN[5 * BLOCK_THREADS + tid];
            let s6 = SH_WIN[6 * BLOCK_THREADS + tid];
            let s7 = SH_WIN[7 * BLOCK_THREADS + tid];
            let s8 = SH_WIN[8 * BLOCK_THREADS + tid];
            let s9 = SH_WIN[9 * BLOCK_THREADS + tid];
            if let Some(mut h_tile) = hist.tile_2d32(thread::coord_2d_u32(lc)) {
                h_tile.at_const::<0, 0>().write(s1);
                h_tile.at_const::<1, 0>().write(s2);
                h_tile.at_const::<2, 0>().write(s3);
                h_tile.at_const::<3, 0>().write(s4);
                h_tile.at_const::<4, 0>().write(s5);
                h_tile.at_const::<5, 0>().write(s6);
                h_tile.at_const::<6, 0>().write(s7);
                h_tile.at_const::<7, 0>().write(s8);
                h_tile.at_const::<8, 0>().write(s9);
            }
        }
    }

    /// 7. PLE speculative verify (`VERIFY_W = 8`) multi-token sliding-window causal Conv1d
    /// (`fused_st_ple_conv.rs::run_s7c_ple_conv_verify_tile`, `40` CTAs x `256` = `10,240`).
    ///
    /// - Phase 0: Stages all `9` initial history rows + `8` verify token rows into
    ///   `SH_WIN8[17 * 256]` (`17,408 B`) and `4` BF16-decoded tap weights into `SH_W8[1024]`
    ///   (`4,096 B`, total `21,504 B <= 24,576 B`).
    /// - Barrier 0: `thread::sync_threads()`.
    /// - Phase 1: Evaluates all `8` causal dilated-3 FIR steps (`t = 0..8`, taps `t + 0, 3, 6, 9`),
    ///   accumulates SiLU outputs into `res[t * 10240 + ch]` (`RowMajorTiles<8, 1, 10240>`), and
    ///   writes the post-8-token shifted 9-row state into `hist_out[j * 10240 + ch]`
    ///   (`RowMajorTiles<9, 1, 10240>`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 2,
        coordinates = u32,
        block = (256, 1, 1),
    )]
    #[verify(
        no_oob_idx(gated, hist_in, w_bf16, SH_WIN8, SH_W8),
        no_data_race(SH_WIN8, SH_W8),
        uniform_barriers
    )]
    pub fn ple_conv1d_verify_window_smem(
        gated: &[f32],
        hist_in: &[f32],
        w_bf16: &[u16],
        mut res: DisjointSlice<f32, RowMajorTiles<PLE_VERIFY_W, 1, PLE_HC_DIM>>,
        mut hist_out: DisjointSlice<f32, RowMajorTiles<PLE_HIST_ROWS, 1, PLE_HC_DIM>>,
    ) {
        static mut SH_WIN8: SharedArray<f32, PLE_VERIFY_WIN_ELEMS, 16> = SharedArray::UNINIT;
        static mut SH_W8: SharedArray<f32, PLE_CONV_W_ELEMS, 16> = SharedArray::UNINIT;

        let coord = thread::coord_2d_u32(lc);
        let row = coord.row();
        let ch = coord.col() as usize;
        let tid = thread::threadIdx_x() as usize;

        // Phase 0: Stage 9 history rows (`0..9`) + 8 verify token rows (`9..17`) + 4 BF16 taps.
        let mut j = 0usize;
        while j < PLE_HIST_ROWS {
            let h_idx = j * PLE_HC_DIM + ch;
            let v = if row == 0 && ch < PLE_HC_DIM && h_idx < hist_in.len() {
                hist_in[h_idx]
            } else {
                0.0f32
            };
            SH_WIN8[j * BLOCK_THREADS + tid] = v;
            j += 1;
        }
        let tok_tid = PLE_HIST_ROWS * BLOCK_THREADS + tid;
        let mut t = 0usize;
        while t < PLE_VERIFY_W {
            let g_idx = t * PLE_HC_DIM + ch;
            let g = if row == 0 && ch < PLE_HC_DIM && g_idx < gated.len() {
                gated[g_idx]
            } else {
                0.0f32
            };
            SH_WIN8[t * BLOCK_THREADS + tok_tid] = g;
            t += 1;
        }
        let mut k = 0usize;
        while k < PLE_CONV_TAPS {
            let w_idx = ch * PLE_CONV_TAPS + k;
            let wf = if row == 0 && ch < PLE_HC_DIM && w_idx < w_bf16.len() {
                f32::from_bits((w_bf16[w_idx] as u32) << 16)
            } else {
                0.0f32
            };
            SH_W8[k * BLOCK_THREADS + tid] = wf;
            k += 1;
        }
        thread::sync_threads();

        // Phase 1: 8-token causal dilated-3 FIR + SiLU + residual update + 9-row state shift.
        if row == 0 && ch < PLE_HC_DIM {
            let w0 = SH_W8[tid];
            let w1 = SH_W8[BLOCK_THREADS + tid];
            let w2 = SH_W8[2 * BLOCK_THREADS + tid];
            let w3 = SH_W8[3 * BLOCK_THREADS + tid];

            let s0 = SH_WIN8[tid];
            let s1 = SH_WIN8[BLOCK_THREADS + tid];
            let s2 = SH_WIN8[2 * BLOCK_THREADS + tid];
            let s3 = SH_WIN8[3 * BLOCK_THREADS + tid];
            let s4 = SH_WIN8[4 * BLOCK_THREADS + tid];
            let s5 = SH_WIN8[5 * BLOCK_THREADS + tid];
            let s6 = SH_WIN8[6 * BLOCK_THREADS + tid];
            let s7 = SH_WIN8[7 * BLOCK_THREADS + tid];
            let s8 = SH_WIN8[8 * BLOCK_THREADS + tid];
            let s9 = SH_WIN8[9 * BLOCK_THREADS + tid];
            let s10 = SH_WIN8[10 * BLOCK_THREADS + tid];
            let s11 = SH_WIN8[11 * BLOCK_THREADS + tid];
            let s12 = SH_WIN8[12 * BLOCK_THREADS + tid];
            let s13 = SH_WIN8[13 * BLOCK_THREADS + tid];
            let s14 = SH_WIN8[14 * BLOCK_THREADS + tid];
            let s15 = SH_WIN8[15 * BLOCK_THREADS + tid];
            let s16 = SH_WIN8[16 * BLOCK_THREADS + tid];

            if let Some(mut r_tile) = res.tile_2d32(coord) {
                macro_rules! verify_add {
                    ($r:literal, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
                        let acc = w0 * $v0 + w1 * $v1 + w2 * $v2 + w3 * $v3;
                        let out = acc / (1.0f32 + exp_f32_inline!(-acc));
                        let mut cell = r_tile.at_const::<$r, 0>();
                        let prev = cell.read();
                        cell.write(prev + out);
                    }};
                }
                verify_add!(0, s0, s3, s6, s9);
                verify_add!(1, s1, s4, s7, s10);
                verify_add!(2, s2, s5, s8, s11);
                verify_add!(3, s3, s6, s9, s12);
                verify_add!(4, s4, s7, s10, s13);
                verify_add!(5, s5, s8, s11, s14);
                verify_add!(6, s6, s9, s12, s15);
                verify_add!(7, s7, s10, s13, s16);
            }

            if let Some(mut ho_tile) = hist_out.tile_2d32(thread::coord_2d_u32(lc)) {
                ho_tile.at_const::<0, 0>().write(s8);
                ho_tile.at_const::<1, 0>().write(s9);
                ho_tile.at_const::<2, 0>().write(s10);
                ho_tile.at_const::<3, 0>().write(s11);
                ho_tile.at_const::<4, 0>().write(s12);
                ho_tile.at_const::<5, 0>().write(s13);
                ho_tile.at_const::<6, 0>().write(s14);
                ho_tile.at_const::<7, 0>().write(s15);
                ho_tile.at_const::<8, 0>().write(s16);
            }
        }
    }

    /// 8. Wave-6 Tree-2 Parent-Indexed 9-Row PLE Dilated-3 Conv Gather & Winning-Branch State Restore.
    ///
    /// - Phase 0: Stages all `9` pre-round history rows (`0..9`) + `8` Tree-2 node gated rows
    ///   (`9..17`) into `SH_WIN17[17 * 256]` (`17,408 B`) and `4` BF16 tap weights into
    ///   `SH_W[4 * 256]` (`4,096 B`), while thread `0` unpacks `parent_row(r)` from the high
    ///   32 bits of `TREE2_CANONICAL_DELTAS` (`[0, 0, 1, 2, 0, 4, 0, 1]`) and packs each node's
    ///   9-row pre-state (`SH_PRE_STATE[8]`, 9 x 5-bit fields in 45 bits) and post-state
    ///   (`SH_POST_STATE[8]`, 64 B each; total SMEM `21,632 B <= 24,576 B`).
    /// - Barrier 0: `thread::sync_threads()`.
    /// - Phase 1: Evaluates all `8` Tree-2 nodes' dilated-3 causal FIR + SiLU residual updates
    ///   into `res[ch * 8 + r]`, and restores the winning-branch (`win_leaf_row < 8`) 9-row
    ///   PLE history state into `hist_out[j * 10240 + ch]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            win_leaf_row < 8,
            gated.len() >= 81920,
            hist_in.len() >= 92160,
            w_bf16.len() >= 40960,
            res.len() >= 81920,
            hist_out.len() >= 92160,
        ),
    )]
    #[verify(
        no_oob_idx(
            gated,
            hist_in,
            w_bf16,
            res,
            hist_out,
            SH_WIN17,
            SH_W,
            SH_PRE_STATE,
            SH_POST_STATE
        ),
        disjoint_writes(res, hist_out),
        no_data_race(SH_WIN17, SH_W, SH_PRE_STATE, SH_POST_STATE),
        uniform_barriers
    )]
    pub fn ple_conv1d_tree2_gather_restore(
        tree_deltas: u64,
        win_leaf_row: u32,
        gated: &[f32],
        hist_in: &[f32],
        w_bf16: &[u16],
        res: &mut [f32],
        hist_out: &mut [f32],
    ) {
        static mut SH_WIN17: SharedArray<f32, PLE_VERIFY_WIN_ELEMS, 16> = SharedArray::UNINIT;
        static mut SH_W: SharedArray<f32, PLE_CONV_W_ELEMS, 16> = SharedArray::UNINIT;
        /// Packed 9 x 5-bit pre-node history row indices (`0..17`) per Tree-2 node (`64 B`).
        static mut SH_PRE_STATE: SharedArray<u64, TREE2_NODES, 16> = SharedArray::UNINIT;
        /// Packed 9 x 5-bit post-node history row indices (`0..17`) per Tree-2 node (`64 B`).
        static mut SH_POST_STATE: SharedArray<u64, TREE2_NODES, 16> = SharedArray::UNINIT;

        let _ = lc;
        let ch = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;

        // Phase 0: Stage 9 pre-round history rows (`0..9`), 8 Tree-2 node rows (`9..17`),
        // 4 BF16 tap weights, and parent-indexed 9-row packed state maps.
        let mut j = 0usize;
        while j < PLE_HIST_ROWS {
            let h_idx = j * PLE_HC_DIM + ch;
            SH_WIN17[j * BLOCK_THREADS + tid] = if ch < PLE_HC_DIM && h_idx < hist_in.len() {
                hist_in[h_idx]
            } else {
                0.0f32
            };
            j += 1;
        }
        let mut t = 0usize;
        while t < TREE2_NODES {
            let g_idx = t * PLE_HC_DIM + ch;
            SH_WIN17[(PLE_HIST_ROWS + t) * BLOCK_THREADS + tid] =
                if ch < PLE_HC_DIM && g_idx < gated.len() {
                    gated[g_idx]
                } else {
                    0.0f32
                };
            t += 1;
        }
        let mut k = 0usize;
        while k < PLE_CONV_TAPS {
            let w_idx = ch * PLE_CONV_TAPS + k;
            SH_W[k * BLOCK_THREADS + tid] = if ch < PLE_HC_DIM && w_idx < w_bf16.len() {
                f32::from_bits((w_bf16[w_idx] as u32) << 16)
            } else {
                0.0f32
            };
            k += 1;
        }
        if tid == 0 {
            // Pre-round 9-row window `[0, 1, 2, 3, 4, 5, 6, 7, 8]` packed in 9 x 5-bit fields.
            let init_state: u64 = 0u64
                | (1u64 << 5)
                | (2u64 << 10)
                | (3u64 << 15)
                | (4u64 << 20)
                | (5u64 << 25)
                | (6u64 << 30)
                | (7u64 << 35)
                | (8u64 << 40);
            SH_PRE_STATE[0] = init_state;
            SH_POST_STATE[0] = ((init_state >> 5) & 0x00FF_FFFF_FFFFu64) | (9u64 << 40);
            let mut r = 1usize;
            while r < TREE2_NODES {
                let raw_p = ((tree_deltas >> ((32 + r * 4) & 63)) & 0xF) as usize;
                let p = if raw_p < r { raw_p } else { 0usize };
                let pre_p = SH_POST_STATE[p];
                SH_PRE_STATE[r] = pre_p;
                SH_POST_STATE[r] =
                    ((pre_p >> 5) & 0x00FF_FFFF_FFFFu64) | (((PLE_HIST_ROWS + r) as u64) << 40);
                r += 1;
            }
        }
        thread::sync_threads();

        // Phase 1: Parent-indexed dilated-3 FIR + SiLU across all 8 Tree-2 nodes (`res[ch * 8 + r]`
        // channel-major for exact `disjoint_writes`), followed by winning-branch (`win_leaf_row < 8`)
        // 9-row state restore into row-major `hist_out[j * 10240 + ch]`.
        if ch < PLE_HC_DIM {
            let w0 = SH_W[tid];
            let w1 = SH_W[BLOCK_THREADS + tid];
            let w2 = SH_W[2 * BLOCK_THREADS + tid];
            let w3 = SH_W[3 * BLOCK_THREADS + tid];

            let mut r = 0usize;
            while r < TREE2_NODES {
                let pre = SH_PRE_STATE[r];
                let t0 = (pre & 0x1Fu64) as usize;
                let t1 = ((pre >> 15) & 0x1Fu64) as usize;
                let t2 = ((pre >> 30) & 0x1Fu64) as usize;
                let v0 = if t0 < 17 {
                    SH_WIN17[t0 * BLOCK_THREADS + tid]
                } else {
                    0.0f32
                };
                let v1 = if t1 < 17 {
                    SH_WIN17[t1 * BLOCK_THREADS + tid]
                } else {
                    0.0f32
                };
                let v2 = if t2 < 17 {
                    SH_WIN17[t2 * BLOCK_THREADS + tid]
                } else {
                    0.0f32
                };
                let v3 = SH_WIN17[(PLE_HIST_ROWS + r) * BLOCK_THREADS + tid];
                let acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
                let out = acc / (1.0f32 + exp_f32_inline!(-acc));
                let res_idx = ch * TREE2_NODES + r;
                if res_idx < res.len() {
                    res[res_idx] = res[res_idx] + out;
                }
                r += 1;
            }

            if 8 * PLE_HC_DIM + ch < hist_out.len() {
                let wl = (win_leaf_row as usize) & 7;
                let st = SH_POST_STATE[wl];
                let r0 = (st & 0x1Fu64) as usize;
                let r1 = ((st >> 5) & 0x1Fu64) as usize;
                let r2 = ((st >> 10) & 0x1Fu64) as usize;
                let r3 = ((st >> 15) & 0x1Fu64) as usize;
                let r4 = ((st >> 20) & 0x1Fu64) as usize;
                let r5 = ((st >> 25) & 0x1Fu64) as usize;
                let r6 = ((st >> 30) & 0x1Fu64) as usize;
                let r7 = ((st >> 35) & 0x1Fu64) as usize;
                let r8 = ((st >> 40) & 0x1Fu64) as usize;
                hist_out[ch] = if r0 < 17 { SH_WIN17[r0 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[PLE_HC_DIM + ch] =
                    if r1 < 17 { SH_WIN17[r1 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[2 * PLE_HC_DIM + ch] =
                    if r2 < 17 { SH_WIN17[r2 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[3 * PLE_HC_DIM + ch] =
                    if r3 < 17 { SH_WIN17[r3 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[4 * PLE_HC_DIM + ch] =
                    if r4 < 17 { SH_WIN17[r4 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[5 * PLE_HC_DIM + ch] =
                    if r5 < 17 { SH_WIN17[r5 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[6 * PLE_HC_DIM + ch] =
                    if r6 < 17 { SH_WIN17[r6 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[7 * PLE_HC_DIM + ch] =
                    if r7 < 17 { SH_WIN17[r7 * BLOCK_THREADS + tid] } else { 0.0f32 };
                hist_out[8 * PLE_HC_DIM + ch] =
                    if r8 < 17 { SH_WIN17[r8 * BLOCK_THREADS + tid] } else { 0.0f32 };
            }
        }
    }
}
