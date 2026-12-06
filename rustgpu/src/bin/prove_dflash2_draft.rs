//! Host driver & live RTX PRO 6000 independent textbook mathematical oracle for Track P4
//! (`verified::dflash2_draft`).
//!
//! Validates ALL 12 Lean 4 formally verified DFlash2 drafter kernels at FULL real
//! `Qwen3.8-Flash-Next` / `DFlash2ForwardBuffers` / `DraftVocab` dimensions (`2560`, `4096`,
//! `7680`, `10240`, `12800`, `2048`-slot KV ring, `79,591`-row non-aligned sliced draft vocab,
//! `W = 1, 4, 5 (M=5), 8`, non-aligned tails, all-zero & large-magnitude edge cases) against
//! independent textbook `f64` mathematical layer equations (`mod math_ref`) plus multi-kernel
//! negative launch-contract rejection checks.

#[path = "../verified/dflash2_draft.rs"]
pub mod dflash2_draft;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use dflash2_draft::{
    BLOCK_SIZE, DFLASH2_CONV_GROUP_SIZE, DFLASH2_CONV_NUM_GROUPS, DFLASH2_DRAFT_BLOCK_SIZE,
    DFLASH2_FEATURE_DIM, DFLASH2_GQA_RATIO, DFLASH2_HALF_HEAD_DIM, DFLASH2_HEAD_DIM,
    DFLASH2_HIDDEN_SIZE, DFLASH2_INTERMEDIATE_SIZE, DFLASH2_KV_DIM, DFLASH2_KV_TILE,
    DFLASH2_LONG_CTX_W, DFLASH2_MXFP8_GROUP_SIZE, DFLASH2_MXFP8_GROUPS_2560, DFLASH2_NUM_KV_HEADS,
    DFLASH2_NUM_Q_HEADS, DFLASH2_NUM_TAPS, DFLASH2_Q_DIM, DFLASH2_RMS_NORM_EPS, DFLASH2_ROPE_THETA,
    DFLASH2_ROW_STRIDE_POW2, DFLASH2_SCALE_STRIDE_POW2, DFLASH2_SLICED_DRAFT_VOCAB,
    DFLASH2_SLIDING_WINDOW, FLASH_NEXT_FULL_VOCAB, FLASH_NEXT_HC_COUNT, FLASH_NEXT_HC_DIM,
    HEAD_BLOCK_SIZE, kernels,
};

/// Independent textbook mathematical layer references computed in `f64` directly from
/// `Qwen3.8-Flash-Next` / `DFlash2` equations (never derived from GPU tiling/bit-split loops).
mod math_ref {
    /// Textbook RMSNorm: `y_i = w_i * x_i / sqrt((1/D) * sum_j x_j^2 + eps)`.
    pub fn rmsnorm_row(x: &[f32], w: &[f32], eps: f64) -> Vec<f32> {
        let d = x.len();
        assert_eq!(w.len(), d);
        let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
        let denom = (mean_sq + eps).sqrt();
        (0..d)
            .map(|i| ((x[i] as f64) / denom * (w[i] as f64)) as f32)
            .collect()
    }

    /// Textbook NeoX half-rotation RoPE for head dimension `D` at position `pos`.
    pub fn neox_rope_tables(
        pos_base: usize,
        n_toks: usize,
        head_dim: usize,
        theta: f64,
    ) -> (Vec<f32>, Vec<f32>) {
        let half = head_dim / 2;
        let mut cos_tbl = vec![0.0f32; n_toks * half];
        let mut sin_tbl = vec![0.0f32; n_toks * half];
        for t in 0..n_toks {
            let pos = (pos_base + t) as f64;
            for j in 0..half {
                let freq = theta.powf(-(2.0 * (j as f64)) / (head_dim as f64));
                let ang = pos * freq;
                cos_tbl[t * half + j] = ang.cos() as f32;
                sin_tbl[t * half + j] = ang.sin() as f32;
            }
        }
        (cos_tbl, sin_tbl)
    }

    /// Textbook 2-tap causal grouped dynamic depthwise convolution (`group_size = 16`).
    pub fn dynamic_conv2(
        x: &[f32],
        kernel_proj: &[f32],
        base_kernel: &[f32],
        n_toks: usize,
        hidden: usize,
        group_size: usize,
    ) -> Vec<f32> {
        let n_groups = hidden / group_size;
        let mut out = vec![0.0f32; n_toks * hidden];
        for t in 0..n_toks {
            let mut d_tap0 = vec![0.0f64; n_groups];
            let mut d_tap1 = vec![0.0f64; n_groups];
            for g in 0..n_groups {
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                for col in 0..hidden {
                    let xv = x[t * hidden + col] as f64;
                    s0 += (kernel_proj[g * hidden + col] as f64) * xv;
                    s1 += (kernel_proj[(n_groups + g) * hidden + col] as f64) * xv;
                }
                d_tap0[g] = s0;
                d_tap1[g] = s1;
            }
            for c in 0..hidden {
                let g = c / group_size;
                let k0 = (base_kernel[c] as f64) + d_tap0[g];
                let k1 = (base_kernel[hidden + c] as f64) + d_tap1[g];
                let cur = x[t * hidden + c] as f64;
                let prev = if t > 0 {
                    x[(t - 1) * hidden + c] as f64
                } else {
                    0.0
                };
                out[t * hidden + c] = (k0 * cur + k1 * prev) as f32;
            }
        }
        out
    }

    /// Textbook two-pass `softmax(Q K^T / sqrt(d_k)) V` for one query head over ring KV positions.
    pub fn attention_head_ring(
        q_head: &[f32],
        k_ring: &[f32],
        v_ring: &[f32],
        h_kv: usize,
        n_kv_heads: usize,
        head_dim: usize,
        ring_tail: usize,
        ctx_len: usize,
        window: usize,
    ) -> Vec<f32> {
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut scores = Vec::with_capacity(ctx_len);
        let mut max_s = f64::NEG_INFINITY;
        for p in 0..ctx_len {
            let phys = (ring_tail + p) % window;
            let kb = (phys * n_kv_heads + h_kv) * head_dim;
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += (q_head[d] as f64) * (k_ring[kb + d] as f64);
            }
            let sc = dot * scale;
            if sc > max_s {
                max_s = sc;
            }
            scores.push(sc);
        }
        let mut denom = 0.0f64;
        let mut acc = vec![0.0f64; head_dim];
        for (p, &sc) in scores.iter().enumerate() {
            let w = (sc - max_s).exp();
            denom += w;
            let phys = (ring_tail + p) % window;
            let vb = (phys * n_kv_heads + h_kv) * head_dim;
            for d in 0..head_dim {
                acc[d] += w * (v_ring[vb + d] as f64);
            }
        }
        acc.into_iter().map(|v| (v / denom) as f32).collect()
    }

    /// Textbook `SiLU(W_gate x) * (W_up x)` in `f64`.
    pub fn swiglu_mlp(x: &[f32], gate_w: &[f32], up_w: &[f32], rows: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let gw = &gate_w[r * k..(r + 1) * k];
            let uw = &up_w[r * k..(r + 1) * k];
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for c in 0..k {
                let xv = x[c] as f64;
                g += xv * (gw[c] as f64);
                u += xv * (uw[c] as f64);
            }
            let silu = g / (1.0 + (-g).exp());
            out[r] = (silu * u) as f32;
        }
        out
    }

    /// Textbook `y = W x` matrix-vector product in `f64`.
    pub fn matvec(x: &[f32], w: &[f32], rows: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &w[r * k..(r + 1) * k];
            let mut s = 0.0f64;
            for c in 0..k {
                s += (x[c] as f64) * (row[c] as f64);
            }
            out[r] = s as f32;
        }
        out
    }

    /// Textbook per-32-element MXFP8 E4M3 block scale `max(|x_g|) / 448` (`1.0` if all-zero).
    pub fn mxfp8_block_scales(x: &[f32], group_size: usize) -> Vec<f32> {
        assert_eq!(x.len() % group_size, 0);
        x.chunks_exact(group_size)
            .map(|grp| {
                let amax = grp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                if amax > 0.0 { amax / 448.0 } else { 1.0 }
            })
            .collect()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // SAFETY: embeds the single `prove_dflash2_draft` PTX module compiled from `dflash2_draft::kernels`.
    let module = unsafe { kernels::load(&ctx) }?;

    // -------------------------------------------------------------------------
    // 1. `dq_residual_vec_add` (W = 1, 4, 5 [M=5], 8, non-aligned tail, zero/large + neg contracts)
    // -------------------------------------------------------------------------
    {
        let mut worst_err = 0.0f32;
        for &n in &[
            1 * DFLASH2_HIDDEN_SIZE,
            DFLASH2_LONG_CTX_W * DFLASH2_HIDDEN_SIZE,
            5 * DFLASH2_HIDDEN_SIZE,
            DFLASH2_DRAFT_BLOCK_SIZE * DFLASH2_HIDDEN_SIZE,
            DFLASH2_HIDDEN_SIZE + 37,
        ] {
            let mut delta: Vec<f32> = (0..n).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
            let mut res_init: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            delta[0] = 0.0;
            res_init[0] = 0.0;
            delta[n - 1] = 1.0e4;
            res_init[n - 1] = -9.5e3;

            let d_delta = DeviceBuffer::from_host(&stream, &delta)?;
            let mut d_res = DeviceBuffer::from_host(&stream, &res_init)?;

            let grid = (n as u32).div_ceil(BLOCK_SIZE);
            let prep = module.prepare_dq_residual_vec_add(LaunchConfig1D::new(grid, BLOCK_SIZE, 0))?;
            module.dq_residual_vec_add(&stream, &prep, &d_delta, &mut d_res)?;
            stream.synchronize()?;

            let got = d_res.to_host_vec(&stream)?;
            let exp: Vec<f32> = res_init
                .iter()
                .zip(delta.iter())
                .map(|(&r, &d)| ((r as f64) + (d as f64)) as f32)
                .collect();
            worst_err = worst_err.max(max_abs_diff(&got, &exp));
        }

        // Negative contract checks: (a) bad block size 128 != 256, (b) delta.len() < residual.len().
        assert!(
            module.prepare_dq_residual_vec_add(LaunchConfig1D::new(10, 128, 0)).is_err(),
            "dq_residual_vec_add failed to reject block size 128 != 256"
        );
        let d_small = DeviceBuffer::<f32>::zeroed(&stream, 1024)?;
        let mut d_big = DeviceBuffer::<f32>::zeroed(&stream, 2560)?;
        let ok_prep = module.prepare_dq_residual_vec_add(LaunchConfig1D::new(10, BLOCK_SIZE, 0))?;
        assert!(
            module.dq_residual_vec_add(&stream, &ok_prep, &d_small, &mut d_big).is_err(),
            "dq_residual_vec_add failed to reject delta.len() < residual.len()"
        );
        assert!(worst_err < 1e-5, "dq_residual_vec_add max err {worst_err}");
        println!(
            "  [1/12]  dq_residual_vec_add             PASS (W=1/4/5/8+tail, max_err={worst_err:.2e}, neg_contracts=2/2)"
        );
    }

    // -------------------------------------------------------------------------
    // 2. `dq_extract_stream0_hc` (FLASH_NEXT 4-stream HC [B, 4, 2560] -> [B, 2560], W=1/4/5/8)
    // -------------------------------------------------------------------------
    {
        let mut worst_err = 0.0f32;
        for &b in &[1usize, DFLASH2_LONG_CTX_W, 5, DFLASH2_DRAFT_BLOCK_SIZE] {
            let hc: Vec<f32> = (0..(b * FLASH_NEXT_HC_DIM))
                .map(|i| (((i * 13 + 7) % 89) as f32 - 44.0) * 0.05)
                .collect();
            let out_len = b * DFLASH2_HIDDEN_SIZE;
            let d_hc = DeviceBuffer::from_host(&stream, &hc)?;
            let mut d_res = DeviceBuffer::<f32>::zeroed(&stream, out_len)?;

            let grid = (out_len as u32).div_ceil(BLOCK_SIZE);
            let prep = module.prepare_dq_extract_stream0_hc(LaunchConfig1D::new(grid, BLOCK_SIZE, 0))?;
            module.dq_extract_stream0_hc(&stream, &prep, &d_hc, &mut d_res)?;
            stream.synchronize()?;

            let got = d_res.to_host_vec(&stream)?;
            let mut exp = vec![0.0f32; out_len];
            for tok in 0..b {
                let src = &hc[tok * FLASH_NEXT_HC_DIM..tok * FLASH_NEXT_HC_DIM + DFLASH2_HIDDEN_SIZE];
                exp[tok * DFLASH2_HIDDEN_SIZE..(tok + 1) * DFLASH2_HIDDEN_SIZE].copy_from_slice(src);
            }
            worst_err = worst_err.max(max_abs_diff(&got, &exp));
        }
        assert!(worst_err == 0.0, "dq_extract_stream0_hc expected bit-exact 0.0, got {worst_err}");
        println!(
            "  [2/12]  dq_extract_stream0_hc           PASS (W=1/4/5/8 x 4x2560->2560, max_err={worst_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 3. `dq_tap_hc_mean_batch` (5 target taps x 4 HC streams x 2560 -> 12800, W=1/4/5/8)
    // -------------------------------------------------------------------------
    {
        let mut worst_err = 0.0f32;
        for &b in &[1usize, DFLASH2_LONG_CTX_W, 5, DFLASH2_DRAFT_BLOCK_SIZE] {
            let out_len = b * DFLASH2_FEATURE_DIM;
            let s0: Vec<f32> = (0..out_len).map(|i| (((i * 7 + 11) % 73) as f32 - 36.0) * 0.04).collect();
            let s1: Vec<f32> = (0..out_len).map(|i| (((i * 11 + 5) % 67) as f32 - 33.0) * 0.04).collect();
            let s2: Vec<f32> = (0..out_len).map(|i| (((i * 13 + 3) % 59) as f32 - 29.0) * 0.04).collect();
            let s3: Vec<f32> = (0..out_len).map(|i| (((i * 17 + 1) % 53) as f32 - 26.0) * 0.04).collect();
            let d_s0 = DeviceBuffer::from_host(&stream, &s0)?;
            let d_s1 = DeviceBuffer::from_host(&stream, &s1)?;
            let d_s2 = DeviceBuffer::from_host(&stream, &s2)?;
            let d_s3 = DeviceBuffer::from_host(&stream, &s3)?;
            let mut d_out = DeviceBuffer::<f32>::zeroed(&stream, out_len)?;

            let grid = (out_len as u32).div_ceil(BLOCK_SIZE);
            let prep = module.prepare_dq_tap_hc_mean_batch(LaunchConfig1D::new(grid, BLOCK_SIZE, 0))?;
            module.dq_tap_hc_mean_batch(&stream, &prep, &d_s0, &d_s1, &d_s2, &d_s3, &mut d_out)?;
            stream.synchronize()?;

            let got = d_out.to_host_vec(&stream)?;
            let exp: Vec<f32> = (0..out_len)
                .map(|i| {
                    (((s0[i] as f64) + (s1[i] as f64) + (s2[i] as f64) + (s3[i] as f64))
                        / (FLASH_NEXT_HC_COUNT as f64)) as f32
                })
                .collect();
            worst_err = worst_err.max(max_abs_diff(&got, &exp));
        }
        assert!(worst_err < 1e-6, "dq_tap_hc_mean_batch max err {worst_err}");
        println!(
            "  [3/12]  dq_tap_hc_mean_batch            PASS (W=1/4/5/8 x 5x4x2560->12800, max_err={worst_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 4. `dq_rmsnorm_2560` (B = 8 x 2560 + all-zero row + large-magnitude 1e3 row)
    // -------------------------------------------------------------------------
    {
        let b = DFLASH2_DRAFT_BLOCK_SIZE;
        let n_in = b * DFLASH2_HIDDEN_SIZE;
        let n_out = b * DFLASH2_ROW_STRIDE_POW2;
        let mut x: Vec<f32> = (0..n_in).map(|i| (((i * 7 + 3) % 97) as f32 - 48.0) * 0.03).collect();
        for c in 0..DFLASH2_HIDDEN_SIZE {
            x[1 * DFLASH2_HIDDEN_SIZE + c] = 0.0;
            x[2 * DFLASH2_HIDDEN_SIZE + c] = (((c % 29) as f32) - 14.0) * 75.0;
        }
        let w: Vec<f32> = (0..DFLASH2_HIDDEN_SIZE)
            .map(|i| 0.8 + ((i % 23) as f32) * 0.02)
            .collect();
        let d_x = DeviceBuffer::from_host(&stream, &x)?;
        let d_w = DeviceBuffer::from_host(&stream, &w)?;
        let mut d_out = DeviceBuffer::<f32>::zeroed(&stream, n_out)?;

        let prep = module.prepare_dq_rmsnorm_2560(LaunchConfig1D::new(b as u32, BLOCK_SIZE, 0))?;
        module.dq_rmsnorm_2560(&stream, &prep, &d_x, &d_w, DFLASH2_RMS_NORM_EPS, &mut d_out)?;
        stream.synchronize()?;

        let got_slab = d_out.to_host_vec(&stream)?;
        assert!(got_slab.iter().all(|v| v.is_finite()), "dq_rmsnorm_2560 produced NaN/Inf");
        let mut worst_err = 0.0f32;
        for tok in 0..b {
            let row = &x[tok * DFLASH2_HIDDEN_SIZE..(tok + 1) * DFLASH2_HIDDEN_SIZE];
            let exp = math_ref::rmsnorm_row(row, &w, DFLASH2_RMS_NORM_EPS as f64);
            let got = &got_slab
                [tok * DFLASH2_ROW_STRIDE_POW2..tok * DFLASH2_ROW_STRIDE_POW2 + DFLASH2_HIDDEN_SIZE];
            worst_err = worst_err.max(max_abs_diff(got, &exp));
        }
        assert!(worst_err < 1e-5, "dq_rmsnorm_2560 max err {worst_err}");
        println!(
            "  [4/12]  dq_rmsnorm_2560                 PASS (B={b}x2560+zero+1e3, max_err={worst_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 5. `dq_conv2_step_160` (160 groups x 16 ch = 2560, W = 1, 4, 8 causal 2-tap conv)
    // -------------------------------------------------------------------------
    {
        let kp_rows = 2 * DFLASH2_CONV_NUM_GROUPS;
        let kp: Vec<f32> = (0..(kp_rows * DFLASH2_HIDDEN_SIZE))
            .map(|i| (((i * 11 + 7) % 41) as f32 - 20.0) * 0.002)
            .collect();
        let bk: Vec<f32> = (0..(2 * DFLASH2_HIDDEN_SIZE))
            .map(|i| 0.5 + ((i % 17) as f32 - 8.0) * 0.03)
            .collect();
        let d_kp = DeviceBuffer::from_host(&stream, &kp)?;
        let d_bk = DeviceBuffer::from_host(&stream, &bk)?;

        let mut worst_err = 0.0f32;
        for &b in &[1usize, DFLASH2_LONG_CTX_W, DFLASH2_DRAFT_BLOCK_SIZE] {
            let x: Vec<f32> = (0..(b * DFLASH2_HIDDEN_SIZE))
                .map(|i| (((i * 5 + 1) % 53) as f32 - 26.0) * 0.02)
                .collect();
            let d_x = DeviceBuffer::from_host(&stream, &x)?;
            let mut d_out = DeviceBuffer::<f32>::zeroed(&stream, DFLASH2_CONV_NUM_GROUPS * 128)?;

            let prep = module.prepare_dq_conv2_step_160(LaunchConfig1D::new(
                DFLASH2_CONV_NUM_GROUPS as u32,
                BLOCK_SIZE,
                0,
            ))?;
            module.dq_conv2_step_160(&stream, &prep, &d_x, &d_kp, &d_bk, b as u32, &mut d_out)?;
            stream.synchronize()?;

            let got_grp = d_out.to_host_vec(&stream)?;
            let exp_flat = math_ref::dynamic_conv2(
                &x,
                &kp,
                &bk,
                b,
                DFLASH2_HIDDEN_SIZE,
                DFLASH2_CONV_GROUP_SIZE,
            );
            for g in 0..DFLASH2_CONV_NUM_GROUPS {
                for tok in 0..b {
                    for cl in 0..DFLASH2_CONV_GROUP_SIZE {
                        let got_v = got_grp[g * 128 + tok * 16 + cl];
                        let exp_v = exp_flat[tok * DFLASH2_HIDDEN_SIZE + g * 16 + cl];
                        worst_err = worst_err.max((got_v - exp_v).abs());
                    }
                }
            }
        }
        assert!(worst_err < 1e-4, "dq_conv2_step_160 max err {worst_err}");
        println!(
            "  [5/12]  dq_conv2_step_160               PASS (160gx16, W=1/4/8, max_err={worst_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 6. `dq_qkv_head_norm_rope_ring` (8 KV heads x 128, wrap @ 2045 & 47K long-ctx!)
    // -------------------------------------------------------------------------
    {
        let norm_w: Vec<f32> = (0..DFLASH2_HEAD_DIM)
            .map(|i| 0.9 + ((i % 13) as f32) * 0.015)
            .collect();
        let d_nw = DeviceBuffer::from_host(&stream, &norm_w)?;
        let ring_len = DFLASH2_SLIDING_WINDOW * DFLASH2_KV_DIM;

        let mut worst_err = 0.0f32;
        for &(pos_base, b) in &[(2045u32, DFLASH2_DRAFT_BLOCK_SIZE), (47_102u32, DFLASH2_LONG_CTX_W)]
        {
            let k_in: Vec<f32> = (0..(b * DFLASH2_KV_DIM))
                .map(|i| (((i * 13 + 5) % 67) as f32 - 33.0) * 0.04)
                .collect();
            let (cos_tbl, sin_tbl) = math_ref::neox_rope_tables(
                pos_base as usize,
                b,
                DFLASH2_HEAD_DIM,
                DFLASH2_ROPE_THETA,
            );

            let d_kin = DeviceBuffer::from_host(&stream, &k_in)?;
            let d_cos = DeviceBuffer::from_host(&stream, &cos_tbl)?;
            let d_sin = DeviceBuffer::from_host(&stream, &sin_tbl)?;
            let mut d_ring = DeviceBuffer::<f32>::zeroed(&stream, ring_len)?;

            let prep = module.prepare_dq_qkv_head_norm_rope_ring(LaunchConfig1D::new(
                (b * DFLASH2_NUM_KV_HEADS) as u32,
                HEAD_BLOCK_SIZE,
                0,
            ))?;
            module.dq_qkv_head_norm_rope_ring(
                &stream,
                &prep,
                &d_kin,
                &d_nw,
                &d_cos,
                &d_sin,
                pos_base,
                b as u32,
                DFLASH2_RMS_NORM_EPS,
                &mut d_ring,
            )?;
            stream.synchronize()?;

            let got = d_ring.to_host_vec(&stream)?;
            let mut exp = vec![0.0f32; ring_len];
            for tok in 0..b {
                for h in 0..DFLASH2_NUM_KV_HEADS {
                    let src = &k_in[(tok * DFLASH2_NUM_KV_HEADS + h) * DFLASH2_HEAD_DIM
                        ..(tok * DFLASH2_NUM_KV_HEADS + h + 1) * DFLASH2_HEAD_DIM];
                    let normed =
                        math_ref::rmsnorm_row(src, &norm_w, DFLASH2_RMS_NORM_EPS as f64);
                    let slot = ((pos_base as usize) + tok) % DFLASH2_SLIDING_WINDOW;
                    let dst = (slot * DFLASH2_NUM_KV_HEADS + h) * DFLASH2_HEAD_DIM;
                    for d in 0..DFLASH2_HALF_HEAD_DIM {
                        let x0 = normed[d] as f64;
                        let x1 = normed[d + DFLASH2_HALF_HEAD_DIM] as f64;
                        let c = cos_tbl[tok * DFLASH2_HALF_HEAD_DIM + d] as f64;
                        let s = sin_tbl[tok * DFLASH2_HALF_HEAD_DIM + d] as f64;
                        exp[dst + d] = (x0 * c - x1 * s) as f32;
                        exp[dst + d + DFLASH2_HALF_HEAD_DIM] = (x1 * c + x0 * s) as f32;
                    }
                }
            }
            worst_err = worst_err.max(max_abs_diff(&got, &exp));
        }
        // Negative block size contract check on 128-thread kernel.
        assert!(
            module
                .prepare_dq_qkv_head_norm_rope_ring(LaunchConfig1D::new(64, 256, 0))
                .is_err(),
            "dq_qkv_head_norm_rope_ring failed to reject block size 256 != 128"
        );
        assert!(worst_err < 1e-5, "dq_qkv_head_norm_rope_ring max err {worst_err}");
        println!(
            "  [6/12]  dq_qkv_head_norm_rope_ring      PASS (8Hx128, wrap@2045 & 47102/2048, max_err={worst_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 7. `dq_block_attn_gqa4_tile` (W = 4, 32Q/8KV x 128, 64 & FULL 2048-slot ring!)
    // -------------------------------------------------------------------------
    {
        let w_toks = DFLASH2_LONG_CTX_W;
        let ring_len = DFLASH2_SLIDING_WINDOW * DFLASH2_KV_DIM;
        let q_in: Vec<f32> = (0..(w_toks * DFLASH2_Q_DIM))
            .map(|i| (((i * 3 + 7) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let mut k_ring = vec![0.0f32; ring_len];
        let mut v_ring = vec![0.0f32; ring_len];
        for phys in 0..DFLASH2_SLIDING_WINDOW {
            for j in 0..DFLASH2_KV_DIM {
                let idx = phys * DFLASH2_KV_DIM + j;
                k_ring[idx] = (((phys * 17 + j * 5 + 1) % 37) as f32 - 18.0) * 0.04;
                v_ring[idx] = (((phys * 11 + j * 3 + 2) % 29) as f32 - 14.0) * 0.05;
            }
        }
        let d_q = DeviceBuffer::from_host(&stream, &q_in)?;
        let d_kr = DeviceBuffer::from_host(&stream, &k_ring)?;
        let d_vr = DeviceBuffer::from_host(&stream, &v_ring)?;

        let mut worst_err = 0.0f32;
        let n_heads_tot = w_toks * DFLASH2_NUM_Q_HEADS; // 128
        for &(ring_tail, n_tiles) in &[(2020u32, 4u32), (1777u32, 128u32)] {
            let mut d_m = DeviceBuffer::from_host(&stream, &vec![-80.0f32; n_heads_tot])?;
            let mut d_l = DeviceBuffer::<f32>::zeroed(&stream, n_heads_tot)?;
            let mut d_acc = DeviceBuffer::<f32>::zeroed(&stream, w_toks * DFLASH2_Q_DIM)?;
            let prep = module.prepare_dq_block_attn_gqa4_tile(LaunchConfig1D::new(
                (w_toks * DFLASH2_NUM_KV_HEADS) as u32,
                HEAD_BLOCK_SIZE,
                0,
            ))?;
            for tile in 0..n_tiles {
                let ring_pos = ring_tail + tile * (DFLASH2_KV_TILE as u32);
                module.dq_block_attn_gqa4_tile(
                    &stream,
                    &prep,
                    &d_q,
                    &d_kr,
                    &d_vr,
                    ring_pos,
                    &mut d_m,
                    &mut d_l,
                    &mut d_acc,
                )?;
            }
            stream.synchronize()?;

            let got_l = d_l.to_host_vec(&stream)?;
            let got_acc = d_acc.to_host_vec(&stream)?;
            let mut got = vec![0.0f32; w_toks * DFLASH2_Q_DIM];
            for tok in 0..w_toks {
                for h_kv in 0..DFLASH2_NUM_KV_HEADS {
                    let bx = tok * DFLASH2_NUM_KV_HEADS + h_kv;
                    for g in 0..DFLASH2_GQA_RATIO {
                        let h_q = h_kv * DFLASH2_GQA_RATIO + g;
                        let h_idx = tok * DFLASH2_NUM_Q_HEADS + h_q;
                        let inv_l = 1.0f32 / got_l[bx * 4 + g];
                        for c in 0..4 {
                            for lane in 0..32 {
                                let d = c * 32 + lane;
                                got[h_idx * DFLASH2_HEAD_DIM + d] =
                                    got_acc[bx * 512 + c * 128 + g * 32 + lane] * inv_l;
                            }
                        }
                    }
                }
            }
            let ctx_len = (n_tiles as usize) * DFLASH2_KV_TILE;
            let mut exp = vec![0.0f32; w_toks * DFLASH2_Q_DIM];
            for h_kv in 0..DFLASH2_NUM_KV_HEADS {
                for tok in 0..w_toks {
                    for g in 0..DFLASH2_GQA_RATIO {
                        let h_q = h_kv * DFLASH2_GQA_RATIO + g;
                        let q_slice = &q_in[(tok * DFLASH2_NUM_Q_HEADS + h_q) * DFLASH2_HEAD_DIM
                            ..(tok * DFLASH2_NUM_Q_HEADS + h_q + 1) * DFLASH2_HEAD_DIM];
                        let head_out = math_ref::attention_head_ring(
                            q_slice,
                            &k_ring,
                            &v_ring,
                            h_kv,
                            DFLASH2_NUM_KV_HEADS,
                            DFLASH2_HEAD_DIM,
                            ring_tail as usize,
                            ctx_len,
                            DFLASH2_SLIDING_WINDOW,
                        );
                        let ob = (tok * DFLASH2_NUM_Q_HEADS + h_q) * DFLASH2_HEAD_DIM;
                        exp[ob..ob + DFLASH2_HEAD_DIM].copy_from_slice(&head_out);
                    }
                }
            }
            worst_err = worst_err.max(max_abs_diff(&got, &exp));
        }
        assert!(worst_err < 1e-4, "dq_block_attn_gqa4_tile max err {worst_err}");
        println!(
            "  [7/12]  dq_block_attn_gqa4_tile         PASS (W=4, 32Q/8KVx128, 64 & FULL 2048-ring, max_err={worst_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 8. `dq_mlp_swiglu_2560_7680` (FULL REAL 2560 -> 7680 = 960 CTAs, SwiGLU)
    // -------------------------------------------------------------------------
    {
        let rows = DFLASH2_INTERMEDIATE_SIZE;
        let n_tiles = rows / 8;
        let x: Vec<f32> = (0..DFLASH2_HIDDEN_SIZE)
            .map(|i| (((i * 7 + 2) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let gate_w: Vec<f32> = (0..(rows * DFLASH2_HIDDEN_SIZE))
            .map(|i| (((i * 3 + 5) % 31) as f32 - 15.0) * 0.005)
            .collect();
        let up_w: Vec<f32> = (0..(rows * DFLASH2_HIDDEN_SIZE))
            .map(|i| (((i * 11 + 1) % 29) as f32 - 14.0) * 0.005)
            .collect();

        let d_x = DeviceBuffer::from_host(&stream, &x)?;
        let d_gw = DeviceBuffer::from_host(&stream, &gate_w)?;
        let d_uw = DeviceBuffer::from_host(&stream, &up_w)?;
        let mut d_act = DeviceBuffer::<f32>::zeroed(&stream, rows)?;

        let prep = module.prepare_dq_mlp_swiglu_2560_7680(LaunchConfig1D::new(
            n_tiles as u32,
            BLOCK_SIZE,
            0,
        ))?;
        module.dq_mlp_swiglu_2560_7680(&stream, &prep, &d_x, &d_gw, &d_uw, &mut d_act)?;
        stream.synchronize()?;

        let got = d_act.to_host_vec(&stream)?;
        let exp = math_ref::swiglu_mlp(&x, &gate_w, &up_w, rows, DFLASH2_HIDDEN_SIZE);
        let err = max_abs_diff(&got, &exp);
        assert!(err < 1e-4, "dq_mlp_swiglu_2560_7680 max err {err}");
        println!(
            "  [8/12]  dq_mlp_swiglu_2560_7680         PASS (FULL 2560->7680 [960 CTAs], max_err={err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 9. `dq_out_proj_conv_add_4096_2560` (FULL REAL 4096 -> 2560 = 320 CTAs + conv + residual)
    // -------------------------------------------------------------------------
    {
        let rows = DFLASH2_HIDDEN_SIZE;
        let n_ctas = rows / 8;
        let attn_out: Vec<f32> = (0..DFLASH2_Q_DIM)
            .map(|i| (((i * 5 + 9) % 41) as f32 - 20.0) * 0.025)
            .collect();
        let o_w: Vec<f32> = (0..(rows * DFLASH2_Q_DIM))
            .map(|i| (((i * 7 + 3) % 37) as f32 - 18.0) * 0.004)
            .collect();
        let base_k: Vec<f32> = (0..rows).map(|i| 0.7 + ((i % 11) as f32) * 0.03).collect();
        let coef: Vec<f32> = (0..DFLASH2_CONV_NUM_GROUPS)
            .map(|g| ((g % 7) as f32 - 3.0) * 0.05)
            .collect();
        let res_init: Vec<f32> = (0..rows).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

        let d_ao = DeviceBuffer::from_host(&stream, &attn_out)?;
        let d_ow = DeviceBuffer::from_host(&stream, &o_w)?;
        let d_bk = DeviceBuffer::from_host(&stream, &base_k)?;
        let d_cf = DeviceBuffer::from_host(&stream, &coef)?;
        let mut d_res = DeviceBuffer::from_host(&stream, &res_init)?;

        let prep = module.prepare_dq_out_proj_conv_add_4096_2560(LaunchConfig1D::new(
            n_ctas as u32,
            BLOCK_SIZE,
            0,
        ))?;
        module.dq_out_proj_conv_add_4096_2560(
            &stream,
            &prep,
            &d_ao,
            &d_ow,
            &d_bk,
            &d_cf,
            &mut d_res,
        )?;
        stream.synchronize()?;

        let got = d_res.to_host_vec(&stream)?;
        let proj = math_ref::matvec(&attn_out, &o_w, rows, DFLASH2_Q_DIM);
        let exp: Vec<f32> = (0..rows)
            .map(|r| {
                let g = r / DFLASH2_CONV_GROUP_SIZE;
                ((res_init[r] as f64)
                    + ((base_k[r] as f64) + (coef[g] as f64)) * (proj[r] as f64))
                    as f32
            })
            .collect();
        let err = max_abs_diff(&got, &exp);
        assert!(err < 1e-4, "dq_out_proj_conv_add_4096_2560 max err {err}");
        println!(
            "  [9/12]  dq_out_proj_conv_add_4096_2560  PASS (FULL 4096->2560 [320 CTAs], max_err={err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 10. `dq_tap_proj_12800_2560` (FULL REAL 12800 -> 2560 = 320 CTAs, 5-chunk)
    // -------------------------------------------------------------------------
    {
        let rows = DFLASH2_HIDDEN_SIZE;
        let n_ctas = rows / 8;
        let taps: Vec<f32> = (0..DFLASH2_FEATURE_DIM)
            .map(|i| (((i * 3 + 1) % 59) as f32 - 29.0) * 0.015)
            .collect();
        let fc_w: Vec<f32> = (0..(rows * DFLASH2_FEATURE_DIM))
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.002)
            .collect();

        let d_taps = DeviceBuffer::from_host(&stream, &taps)?;
        let d_fcw = DeviceBuffer::from_host(&stream, &fc_w)?;
        let mut d_out = DeviceBuffer::<f32>::zeroed(&stream, rows)?;

        let prep = module.prepare_dq_tap_proj_12800_2560(LaunchConfig1D::new(
            n_ctas as u32,
            BLOCK_SIZE,
            0,
        ))?;
        for tap_idx in 0..(DFLASH2_NUM_TAPS as u32) {
            module.dq_tap_proj_12800_2560(&stream, &prep, &d_taps, &d_fcw, tap_idx, &mut d_out)?;
        }
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        let exp = math_ref::matvec(&taps, &fc_w, rows, DFLASH2_FEATURE_DIM);
        let err = max_abs_diff(&got, &exp);
        assert!(err < 1e-4, "dq_tap_proj_12800_2560 max err {err}");
        println!(
            "  [10/12] dq_tap_proj_12800_2560          PASS (FULL 12800->2560 [320 CTAs], max_err={err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 11. `dq_lm_head_argmax_2560` (FULL REAL 79,591 non-aligned sliced DraftVocab x 2560 + l2g)
    // -------------------------------------------------------------------------
    {
        let vocab = DFLASH2_SLICED_DRAFT_VOCAB; // 79,591 (non-aligned: 79,591 % 64 == 39)
        let n_steps = 8u32; // 8 * 8 = 64 rows per CTA
        let rows_per_cta = (n_steps as usize) * 8;
        let n_ctas = (vocab as usize).div_ceil(rows_per_cta); // 1,244 CTAs
        let x: Vec<f32> = (0..DFLASH2_HIDDEN_SIZE)
            .map(|i| (((i * 11 + 3) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let mut head_w = vec![0.0f32; (vocab as usize) * DFLASH2_HIDDEN_SIZE];
        let base_pat: Vec<f32> = (0..DFLASH2_HIDDEN_SIZE)
            .map(|c| (((c * 7 + 1) % 23) as f32 - 11.0) * 0.002)
            .collect();
        for r in 0..(vocab as usize) {
            let scale = 1.0 + ((r % 17) as f32 - 8.0) * 0.01;
            let dst = &mut head_w[r * DFLASH2_HIDDEN_SIZE..(r + 1) * DFLASH2_HIDDEN_SIZE];
            for c in 0..DFLASH2_HIDDEN_SIZE {
                dst[c] = base_pat[c] * scale;
            }
        }
        let l2g: Vec<u32> = (0..(vocab as usize))
            .map(|i| ((i as u32) * 3 + 17) % FLASH_NEXT_FULL_VOCAB)
            .collect();

        let mut planted = vec![0usize; n_ctas];
        for b in 0..n_ctas {
            let start = b * rows_per_cta;
            let span = ((vocab as usize) - start).min(rows_per_cta);
            let win_r = start + ((b * 13 + 7) % span);
            planted[b] = win_r;
            let dst = &mut head_w[win_r * DFLASH2_HIDDEN_SIZE..(win_r + 1) * DFLASH2_HIDDEN_SIZE];
            for c in 0..DFLASH2_HIDDEN_SIZE {
                dst[c] = x[c] * 0.30;
            }
        }

        let d_x = DeviceBuffer::from_host(&stream, &x)?;
        let d_hw = DeviceBuffer::from_host(&stream, &head_w)?;
        let d_l2g = DeviceBuffer::from_host(&stream, &l2g)?;
        let mut d_vals = DeviceBuffer::<f32>::zeroed(&stream, n_ctas)?;
        let mut d_ids = DeviceBuffer::<u32>::zeroed(&stream, n_ctas)?;

        let prep = module.prepare_dq_lm_head_argmax_2560(LaunchConfig1D::new(
            n_ctas as u32,
            BLOCK_SIZE,
            0,
        ))?;
        module.dq_lm_head_argmax_2560(
            &stream,
            &prep,
            &d_x,
            &d_hw,
            &d_l2g,
            n_steps,
            vocab,
            &mut d_vals,
            &mut d_ids,
        )?;
        stream.synchronize()?;

        let got_vals = d_vals.to_host_vec(&stream)?;
        let got_ids = d_ids.to_host_vec(&stream)?;

        let base_dot: f64 = x
            .iter()
            .zip(base_pat.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let win_dot: f64 = x
            .iter()
            .map(|&a| (a as f64) * ((a * 0.30) as f64))
            .sum();
        let mut max_v_err = 0.0f32;
        for b in 0..n_ctas {
            let start = b * rows_per_cta;
            let end = (start + rows_per_cta).min(vocab as usize);
            let mut best_v = f64::NEG_INFINITY;
            let mut best_r = 0usize;
            for r in start..end {
                let d = if r == planted[b] {
                    win_dot
                } else {
                    base_dot * ((1.0 + ((r % 17) as f32 - 8.0) * 0.01) as f64)
                };
                if d > best_v {
                    best_v = d;
                    best_r = r;
                }
            }
            assert_eq!(best_r, planted[b]);
            assert_eq!(
                got_ids[b], l2g[best_r],
                "dq_lm_head_argmax_2560 CTA {b} id mismatch: got {}, expected {}",
                got_ids[b], l2g[best_r]
            );
            max_v_err = max_v_err.max((got_vals[b] - (best_v as f32)).abs());
        }
        assert!(max_v_err < 1e-3, "dq_lm_head_argmax_2560 val err {max_v_err}");
        println!(
            "  [11/12] dq_lm_head_argmax_2560          PASS (FULL 79591v [1244 CTAs, tail=39]+l2g, max_err={max_v_err:.2e})"
        );
    }

    // -------------------------------------------------------------------------
    // 12. `dq_mxfp8_stage_quant_80g` (80g x 32 = 2560, W=1/4/5/8 + all-zero group + large 1e4)
    // -------------------------------------------------------------------------
    {
        let mut worst_sc_err = 0.0f32;
        let mut worst_deq_err = 0.0f32;
        for &b in &[1usize, DFLASH2_LONG_CTX_W, 5, DFLASH2_DRAFT_BLOCK_SIZE] {
            let mut x_in: Vec<f32> = (0..(b * DFLASH2_HIDDEN_SIZE))
                .map(|i| (((i * 9 + 5) % 83) as f32 - 41.0) * 0.12)
                .collect();
            for j in 0..DFLASH2_MXFP8_GROUP_SIZE {
                x_in[j] = 0.0;
            }
            x_in[79 * DFLASH2_MXFP8_GROUP_SIZE + 17] = -12_345.0;

            let d_in = DeviceBuffer::from_host(&stream, &x_in)?;
            let mut d_deq = DeviceBuffer::<f32>::zeroed(&stream, b * DFLASH2_ROW_STRIDE_POW2)?;
            let mut d_sc = DeviceBuffer::<f32>::zeroed(&stream, b * DFLASH2_SCALE_STRIDE_POW2)?;

            let prep = module.prepare_dq_mxfp8_stage_quant_80g(LaunchConfig1D::new(
                b as u32,
                BLOCK_SIZE,
                0,
            ))?;
            module.dq_mxfp8_stage_quant_80g(&stream, &prep, &d_in, &mut d_deq, &mut d_sc)?;
            stream.synchronize()?;

            let got_deq_slab = d_deq.to_host_vec(&stream)?;
            let got_sc_slab = d_sc.to_host_vec(&stream)?;
            let exp_sc = math_ref::mxfp8_block_scales(&x_in, DFLASH2_MXFP8_GROUP_SIZE);
            assert!(
                got_deq_slab.iter().all(|v| v.is_finite()) && got_sc_slab.iter().all(|v| v.is_finite()),
                "dq_mxfp8_stage_quant_80g produced NaN/Inf"
            );
            for tok in 0..b {
                let g_sc = &got_sc_slab[tok * DFLASH2_SCALE_STRIDE_POW2
                    ..tok * DFLASH2_SCALE_STRIDE_POW2 + DFLASH2_MXFP8_GROUPS_2560];
                let e_sc = &exp_sc[tok * DFLASH2_MXFP8_GROUPS_2560
                    ..(tok + 1) * DFLASH2_MXFP8_GROUPS_2560];
                worst_sc_err = worst_sc_err.max(max_abs_diff(g_sc, e_sc));

                let g_deq = &got_deq_slab[tok * DFLASH2_ROW_STRIDE_POW2
                    ..tok * DFLASH2_ROW_STRIDE_POW2 + DFLASH2_HIDDEN_SIZE];
                let e_deq = &x_in[tok * DFLASH2_HIDDEN_SIZE..(tok + 1) * DFLASH2_HIDDEN_SIZE];
                worst_deq_err = worst_deq_err.max(max_abs_diff(g_deq, e_deq));
            }
        }
        assert!(
            worst_sc_err < 1e-4 && worst_deq_err < 2e-3,
            "dq_mxfp8_stage_quant_80g err sc={worst_sc_err} deq={worst_deq_err}"
        );
        println!(
            "  [12/12] dq_mxfp8_stage_quant_80g        PASS (W=1/4/5/8 x 80g+zero+1e4, sc_err={worst_sc_err:.2e}, deq_err={worst_deq_err:.2e})"
        );
    }

    println!(
        "\nALL 12/12 TRACK P4 (`dflash2_draft`) LEAN-VERIFIED GPU KERNELS PASSED ON RTX PRO 6000!"
    );
    Ok(())
}
