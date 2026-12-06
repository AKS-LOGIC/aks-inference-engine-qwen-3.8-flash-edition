//! Independent `Qwen3.8-Flash-Next` mathematical oracle & GPU harness for Track P8
//! (`verified::ple_stage`).
//!
//! Anti-circularity rule (`#153`): every expected output is computed from the textbook
//! `Qwen3.8-Flash-Next` Layer-1 PLE equations in `f64` (never by copying kernel reduction trees,
//! SMEM indexing, or bit-level approximations) over exact `FLASH_NEXT` + host-allocator buffer
//! shapes (`crates/core/src/lib.rs`, `crates/engine/src/native_engine.rs`, `fused_args_ple.rs`),
//! including decode (`W=1`), multi-session batch (`M=5` `B5`), verify (`W=8`), non-aligned tails,
//! zero-vector stability (`eps = 1e-6`), large/negative inputs, and negative launch-contract tests.

#[path = "../verified/ple_stage.rs"]
pub mod ple_stage;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D, LaunchConfig2D};
use ple_stage::{
    BLOCK_SIZE, PLE_CONV_CTAS, PLE_CONV_DILATION, PLE_CONV_TAPS, PLE_HC_DIM, PLE_HIDDEN,
    PLE_HIST_ROWS, PLE_KEY_M, PLE_RAW_CODES_BYTES, PLE_RAW_SCALES_BYTES, PLE_STREAMS, PLE_VAL_M,
    PLE_VERIFY_W, TREE2_CANONICAL_DELTAS, TREE2_NODES, WARPS_PER_CTA,
};

// =============================================================================
// Independent Textbook `Qwen3.8-Flash-Next` PLE Reference Equations (`f64`)
// =============================================================================

/// OCP MX/NVFP4 E2M1 textbook definition (with `0x8 -> +0.0` canonical zero).
fn textbook_e2m1(nib: u8) -> f64 {
    const VALS: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    VALS[(nib & 0xF) as usize]
}

/// OCP FP8 E4M3FN textbook definition (`exp_bias = 7`, `NaN 0x7F/0xFF` clamped to `±448`).
fn textbook_e4m3fn(b: u8) -> f64 {
    let clamped = if (b & 0x7F) == 0x7F { b - 1 } else { b };
    let sign = if (clamped & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = ((clamped >> 3) & 0xF) as i32;
    let man = (clamped & 0x7) as f64;
    let mag = if exp == 0 {
        (man / 8.0) * 2.0f64.powi(1 - 7)
    } else {
        (1.0 + man / 8.0) * 2.0f64.powi(exp - 7)
    };
    sign * mag
}

/// Textbook `RMSNorm(x, w)` with Qwen `(1 + w)` gain: `x_i / sqrt(mean(x^2) + eps) * (1 + w_i)`.
fn textbook_rmsnorm_plus1(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| xi * inv_rms * (1.0 + wi))
        .collect()
}

/// Textbook Qwen3.8-Flash-Next PLE gate equation for one stream `c`:
///   `k_hat = RMSNorm(k, nk)`, `q_hat = RMSNorm(q, nq)`,
///   `score = <k_hat, q_hat> / sqrt(D)`,
///   `gate = sigmoid(sign(score) * sqrt(max(|score|, 1e-6)))`,
///   `gv = gate * val`, `res_mid = q + gv`, `gated = RMSNorm(gv, nc)`.
fn textbook_ple_gate_stream(
    k: &[f64],
    q: &[f64],
    nk: &[f64],
    nq: &[f64],
    nc: &[f64],
    val: &[f64],
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let eps = 1e-6f64;
    let d = k.len() as f64;
    let k_hat = textbook_rmsnorm_plus1(k, nk, eps);
    let q_hat = textbook_rmsnorm_plus1(q, nq, eps);
    let score = k_hat
        .iter()
        .zip(q_hat.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / d.sqrt();
    let mag = score.abs().max(1e-6).sqrt();
    let sg = if score >= 0.0 { mag } else { -mag };
    let gate = 1.0 / (1.0 + (-sg).exp());
    let gv: Vec<f64> = val.iter().map(|&v| v * gate).collect();
    let mean_sq = gv.iter().map(|v| v * v).sum::<f64>() / d;
    let sc = 1.0 / (mean_sq + eps).sqrt();
    let res_mid: Vec<f64> = q.iter().zip(gv.iter()).map(|(&qi, &gvi)| qi + gvi).collect();
    let gated = textbook_rmsnorm_plus1(&gv, nc, eps);
    (gate, sc, gated, res_mid)
}

/// Textbook causal depthwise dilated-3 Conv1d + SiLU + residual over a sequence `xs[0..T][ch]`
/// preceded by initial history `hist[0..9][ch]`.
fn textbook_causal_dilated_conv1d(
    hist_init: &[f64],
    xs: &[f64],
    w_bf16: &[u16],
    res_init: &[f64],
    t_steps: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut ring = hist_init.to_vec();
    let mut res_out = res_init.to_vec();
    for t in 0..t_steps {
        for ch in 0..PLE_HC_DIM {
            let x_cur = xs[t * PLE_HC_DIM + ch];
            // Causal dilated-3 taps at lags {9, 6, 3, 0} -> ring[0], ring[3], ring[6], x_cur
            let taps = [
                ring[0 * PLE_HC_DIM + ch],
                ring[3 * PLE_HC_DIM + ch],
                ring[6 * PLE_HC_DIM + ch],
                x_cur,
            ];
            let mut conv_val = 0.0f64;
            for m in 0..PLE_CONV_TAPS {
                let wm = bf16_to_f32(w_bf16[ch * PLE_CONV_TAPS + m]) as f64;
                conv_val += wm * taps[m];
            }
            let silu = conv_val / (1.0 + (-conv_val).exp());
            res_out[t * PLE_HC_DIM + ch] += silu;
            for j in 0..(PLE_HIST_ROWS - 1) {
                ring[j * PLE_HC_DIM + ch] = ring[(j + 1) * PLE_HC_DIM + ch];
            }
            ring[(PLE_HIST_ROWS - 1) * PLE_HC_DIM + ch] = x_cur;
        }
    }
    (res_out, ring)
}

fn f32_to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn max_abs_diff_f64(got: &[f32], exp: &[f64]) -> f64 {
    assert_eq!(got.len(), exp.len());
    got.iter()
        .zip(exp.iter())
        .map(|(&a, &b)| (a as f64 - b).abs())
        .fold(0.0f64, f64::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 0. Exhaustive unit check of pure inline decoders + elementary math vs stdlib `f64`.
    for nib in 0u32..16 {
        let got = ple_stage::e2m1_val_pure(nib);
        let exp = textbook_e2m1(nib as u8) as f32;
        assert_eq!(got.to_bits(), exp.to_bits(), "e2m1 mismatch on nib {nib}");
    }
    for byte in 0u8..=255 {
        let got = ple_stage::cvt_e4m3_f32_pure(byte);
        let exp = textbook_e4m3fn(byte) as f32;
        assert_eq!(got.to_bits(), exp.to_bits(), "e4m3 mismatch on byte {byte:#x}");
    }
    for &x in &[0.0f32, 1e-6, 0.25, 1.0, 2.0, 2560.0, 1e6] {
        let got = ple_stage::sqrt_f32_pure(x);
        let exp = (x as f64).sqrt() as f32;
        let rel = if exp == 0.0 {
            got.abs()
        } else {
            (got - exp).abs() / exp
        };
        assert!(rel < 1e-6, "sqrt_f32_pure({x}): got={got} exp={exp} rel={rel:.3e}");
    }
    for &x in &[-80.0f32, -10.0, -1.5, -0.01, 0.0, 0.01, 1.5, 10.0, 40.0] {
        let got = ple_stage::exp_f32_pure(x);
        let exp = (x as f64).exp() as f32;
        let rel = (got - exp).abs() / exp.max(1e-38);
        assert!(rel < 2e-6, "exp_f32_pure({x}): got={got} exp={exp} rel={rel:.3e}");
    }

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { ple_stage::kernels::load(&ctx) }?;

    // =========================================================================
    // 1. `ple_gather_dequant_nvfp4` (W=1 decode, M=5 B5 batch, & non-aligned tail)
    // =========================================================================
    let gscale: f32 = 3.324236240587197e-5; // exact Qwen3.8-Flash-Next weight_scale_2
    let mut worst_gather_err = 0.0f64;
    for &(label, n_elems) in &[
        ("W=1 decode", PLE_HIDDEN),
        ("M=5 B5 batch", 5 * PLE_HIDDEN),
        ("non-aligned tail", PLE_HIDDEN + 3),
    ] {
        let n_codes = n_elems.div_ceil(2);
        let n_scales = n_elems.div_ceil(16);
        let raw_codes_host: Vec<u8> = (0..n_codes)
            .map(|i| (((i * 11 + 5) & 0xF) << 4 | ((i * 7 + 3) & 0xF)) as u8)
            .collect();
        let raw_scales_host: Vec<u8> = (0..n_scales)
            .map(|i| match i {
                0 => 0x7F, // +NaN -> +448.0
                1 => 0xFF, // -NaN -> -448.0
                2 => 0x05, // subnormal
                3 => 0x80, // -0.0
                _ => ((i * 29 + 17) & 0xFF) as u8,
            })
            .collect();
        let d_codes = DeviceBuffer::from_host(&stream, &raw_codes_host)?;
        let d_scales = DeviceBuffer::from_host(&stream, &raw_scales_host)?;
        let mut d_emb = DeviceBuffer::<f32>::zeroed(&stream, n_elems)?;

        let cfg = LaunchConfig1D::new((n_elems as u32).div_ceil(BLOCK_SIZE), BLOCK_SIZE, 0);
        let prep = module.prepare_ple_gather_dequant_nvfp4(cfg)?;
        module.ple_gather_dequant_nvfp4(&stream, &prep, &d_codes, &d_scales, gscale, &mut d_emb)?;
        stream.synchronize()?;

        let emb_gpu = d_emb.to_host_vec(&stream)?;
        let emb_ref: Vec<f64> = (0..n_elems)
            .map(|idx| {
                let byte = raw_codes_host[idx / 2];
                let nib = if (idx & 1) == 0 {
                    byte & 0xF
                } else {
                    (byte >> 4) & 0xF
                };
                textbook_e2m1(nib) * (textbook_e4m3fn(raw_scales_host[idx / 16]) * (gscale as f64))
            })
            .collect();
        let err = max_abs_diff_f64(&emb_gpu, &emb_ref);
        assert!(err < 1e-6, "ple_gather_dequant_nvfp4 ({label}): err={err:.3e}");
        worst_gather_err = worst_gather_err.max(err);
    }

    // Negative launch-contract checks (wrong block size & violated `requires`).
    assert!(
        module
            .prepare_ple_gather_dequant_nvfp4(LaunchConfig1D::new(10, 128, 0))
            .is_err(),
        "launch contract failed to reject block size 128 != 256"
    );
    let d_short_codes = DeviceBuffer::from_host(&stream, &vec![0u8; 8])?;
    let d_full_scales = DeviceBuffer::from_host(&stream, &vec![0u8; PLE_RAW_SCALES_BYTES])?;
    let mut d_emb_tmp = DeviceBuffer::<f32>::zeroed(&stream, PLE_HIDDEN)?;
    let prep_gather = module.prepare_ple_gather_dequant_nvfp4(LaunchConfig1D::new(
        (PLE_HIDDEN as u32).div_ceil(BLOCK_SIZE),
        BLOCK_SIZE,
        0,
    ))?;
    assert!(
        module
            .ple_gather_dequant_nvfp4(
                &stream,
                &prep_gather,
                &d_short_codes,
                &d_full_scales,
                gscale,
                &mut d_emb_tmp,
            )
            .is_err(),
        "launch contract failed to reject raw_codes.len() < raw_scales.len()"
    );
    let _ = PLE_RAW_CODES_BYTES;

    // =========================================================================
    // 2. `ple_stream_broadcast` (2560 -> 4 x 2560 = 10240)
    // =========================================================================
    let emb_proj_host: Vec<f32> = (0..PLE_HIDDEN)
        .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let norm_w_host: Vec<f32> = (0..PLE_HC_DIM)
        .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let stream_scales_host: Vec<f32> = vec![0.75, 1.125, -0.5, 1.5];

    let d_emb_proj = DeviceBuffer::from_host(&stream, &emb_proj_host)?;
    let d_norm_w = DeviceBuffer::from_host(&stream, &norm_w_host)?;
    let d_stream_scales = DeviceBuffer::from_host(&stream, &stream_scales_host)?;
    let mut d_broadcast = DeviceBuffer::<f32>::zeroed(&stream, PLE_HC_DIM)?;

    let bc_cfg = LaunchConfig1D::new(PLE_CONV_CTAS, BLOCK_SIZE, 0);
    let prep_bc = module.prepare_ple_stream_broadcast(bc_cfg)?;
    module.ple_stream_broadcast(
        &stream,
        &prep_bc,
        &d_emb_proj,
        &d_norm_w,
        &d_stream_scales,
        &mut d_broadcast,
    )?;
    stream.synchronize()?;

    let bc_gpu = d_broadcast.to_host_vec(&stream)?;
    let bc_ref: Vec<f64> = (0..PLE_HC_DIM)
        .map(|idx| {
            let s = (idx / PLE_HIDDEN) % PLE_STREAMS;
            let d = idx % PLE_HIDDEN;
            (emb_proj_host[d] as f64)
                * (stream_scales_host[s] as f64)
                * (norm_w_host[idx] as f64 + 1.0)
        })
        .collect();
    let bc_err = max_abs_diff_f64(&bc_gpu, &bc_ref);
    assert!(bc_err < 1e-6, "ple_stream_broadcast err={bc_err:.3e}");

    // =========================================================================
    // 3. `ple_key_val_proj_smem` (Key [10240, 2560] & Value [2560, 2560] BF16)
    // =========================================================================
    let w_key_host: Vec<u16> = (0..(PLE_KEY_M * PLE_HIDDEN))
        .map(|i| {
            let r = i / PLE_HIDDEN;
            let c = i % PLE_HIDDEN;
            f32_to_bf16((((r * 7 + c * 13 + 3) % 31) as f32 - 15.0) * 0.008)
        })
        .collect();
    let w_val_host: Vec<u16> = (0..(PLE_VAL_M * PLE_HIDDEN))
        .map(|i| {
            let r = i / PLE_HIDDEN;
            let c = i % PLE_HIDDEN;
            f32_to_bf16((((r * 11 + c * 5 + 9) % 29) as f32 - 14.0) * 0.01)
        })
        .collect();

    let d_w_key = DeviceBuffer::from_host(&stream, &w_key_host)?;
    let d_w_val = DeviceBuffer::from_host(&stream, &w_val_host)?;
    let mut d_ple_key = DeviceBuffer::<f32>::zeroed(&stream, PLE_KEY_M)?;
    let mut d_ple_val = DeviceBuffer::<f32>::zeroed(&stream, PLE_VAL_M)?;

    let key_cfg = LaunchConfig1D::new((PLE_KEY_M / WARPS_PER_CTA) as u32, BLOCK_SIZE, 0);
    let val_cfg = LaunchConfig1D::new((PLE_VAL_M / WARPS_PER_CTA) as u32, BLOCK_SIZE, 0);
    let prep_key = module.prepare_ple_key_val_proj_smem(key_cfg)?;
    let prep_val = module.prepare_ple_key_val_proj_smem(val_cfg)?;

    module.ple_key_val_proj_smem(&stream, &prep_key, &d_emb_proj, &d_w_key, &mut d_ple_key)?;
    module.ple_key_val_proj_smem(&stream, &prep_val, &d_emb_proj, &d_w_val, &mut d_ple_val)?;
    stream.synchronize()?;

    let key_gpu = d_ple_key.to_host_vec(&stream)?;
    let val_gpu = d_ple_val.to_host_vec(&stream)?;

    let key_ref: Vec<f64> = (0..PLE_KEY_M)
        .map(|r| {
            let base = r * PLE_HIDDEN;
            (0..PLE_HIDDEN)
                .map(|c| (bf16_to_f32(w_key_host[base + c]) as f64) * (emb_proj_host[c] as f64))
                .sum()
        })
        .collect();
    let val_ref: Vec<f64> = (0..PLE_VAL_M)
        .map(|r| {
            let base = r * PLE_HIDDEN;
            (0..PLE_HIDDEN)
                .map(|c| (bf16_to_f32(w_val_host[base + c]) as f64) * (emb_proj_host[c] as f64))
                .sum()
        })
        .collect();
    let key_err = max_abs_diff_f64(&key_gpu, &key_ref);
    let val_err = max_abs_diff_f64(&val_gpu, &val_ref);
    assert!(
        key_err < 1e-4 && val_err < 1e-4,
        "ple_key_val_proj_smem mismatch: key_err={key_err:.3e} val_err={val_err:.3e}"
    );

    // =========================================================================
    // 4 & 5. `ple_gate_reduce_fused` + `ple_gate_modulate_residual`
    //        (general mixed-sign case + zero-vector edge case)
    // =========================================================================
    let res_init_host: Vec<f32> = (0..PLE_HC_DIM)
        .map(|i| {
            // Flip sign on stream 1 and 3 so both `score >= 0` and `score < 0` paths are exercised.
            let stream_sign = if (i / PLE_HIDDEN) % 2 == 1 { -1.0 } else { 1.0 };
            stream_sign * ((((i * 23 + 11) % 53) as f32 - 26.0) * 0.04)
        })
        .collect();
    let nk_host: Vec<f32> = (0..PLE_HC_DIM)
        .map(|i| (((i * 5 + 1) % 19) as f32 - 9.0) * 0.03)
        .collect();
    let nq_host: Vec<f32> = (0..PLE_HC_DIM)
        .map(|i| (((i * 7 + 2) % 23) as f32 - 11.0) * 0.03)
        .collect();
    let nc_host: Vec<f32> = (0..PLE_HC_DIM)
        .map(|i| (((i * 11 + 4) % 17) as f32 - 8.0) * 0.04)
        .collect();

    let d_res_in = DeviceBuffer::from_host(&stream, &res_init_host)?;
    let d_nk = DeviceBuffer::from_host(&stream, &nk_host)?;
    let d_nq = DeviceBuffer::from_host(&stream, &nq_host)?;
    let d_nc = DeviceBuffer::from_host(&stream, &nc_host)?;
    let mut d_gates = DeviceBuffer::<f32>::zeroed(&stream, PLE_STREAMS)?;
    let mut d_scales = DeviceBuffer::<f32>::zeroed(&stream, PLE_STREAMS)?;

    let gate_red_cfg = LaunchConfig1D::new(PLE_STREAMS as u32, BLOCK_SIZE, 0);
    let prep_gate_red = module.prepare_ple_gate_reduce_fused(gate_red_cfg)?;
    module.ple_gate_reduce_fused(
        &stream,
        &prep_gate_red,
        &d_ple_key,
        &d_res_in,
        &d_nk,
        &d_nq,
        &d_ple_val,
        &mut d_gates,
        &mut d_scales,
    )?;

    let mut d_gated = DeviceBuffer::<f32>::zeroed(&stream, PLE_HC_DIM)?;
    let mut d_res_mid = DeviceBuffer::<f32>::zeroed(&stream, PLE_HC_DIM)?;
    let gate_mod_cfg = LaunchConfig1D::new(PLE_CONV_CTAS, BLOCK_SIZE, 0);
    let prep_gate_mod = module.prepare_ple_gate_modulate_residual(gate_mod_cfg)?;
    module.ple_gate_modulate_residual(
        &stream,
        &prep_gate_mod,
        &d_ple_val,
        &d_res_in,
        &d_nc,
        &d_gates,
        &d_scales,
        &mut d_gated,
        &mut d_res_mid,
    )?;
    stream.synchronize()?;

    let gates_gpu = d_gates.to_host_vec(&stream)?;
    let scales_gpu = d_scales.to_host_vec(&stream)?;
    let gated_gpu = d_gated.to_host_vec(&stream)?;
    let res_mid_gpu = d_res_mid.to_host_vec(&stream)?;

    let mut gates_ref = vec![0.0f64; PLE_STREAMS];
    let mut scales_ref = vec![0.0f64; PLE_STREAMS];
    let mut gated_ref = vec![0.0f64; PLE_HC_DIM];
    let mut res_mid_ref = vec![0.0f64; PLE_HC_DIM];
    let val_f64: Vec<f64> = val_gpu.iter().map(|&v| v as f64).collect();
    for c in 0..PLE_STREAMS {
        let lo = c * PLE_HIDDEN;
        let hi = lo + PLE_HIDDEN;
        let k_s: Vec<f64> = key_gpu[lo..hi].iter().map(|&v| v as f64).collect();
        let q_s: Vec<f64> = res_init_host[lo..hi].iter().map(|&v| v as f64).collect();
        let nk_s: Vec<f64> = nk_host[lo..hi].iter().map(|&v| v as f64).collect();
        let nq_s: Vec<f64> = nq_host[lo..hi].iter().map(|&v| v as f64).collect();
        let nc_s: Vec<f64> = nc_host[lo..hi].iter().map(|&v| v as f64).collect();
        let (g_c, sc_c, gated_c, res_c) =
            textbook_ple_gate_stream(&k_s, &q_s, &nk_s, &nq_s, &nc_s, &val_f64);
        gates_ref[c] = g_c;
        scales_ref[c] = sc_c;
        gated_ref[lo..hi].copy_from_slice(&gated_c);
        res_mid_ref[lo..hi].copy_from_slice(&res_c);
    }
    let gate_err = max_abs_diff_f64(&gates_gpu, &gates_ref);
    let scale_err = max_abs_diff_f64(&scales_gpu, &scales_ref);
    let gated_err = max_abs_diff_f64(&gated_gpu, &gated_ref);
    let res_mid_err = max_abs_diff_f64(&res_mid_gpu, &res_mid_ref);
    assert!(
        gate_err < 1e-5 && scale_err < 1e-5 && gated_err < 1e-4 && res_mid_err < 1e-5,
        "ple_gate mismatch: gate={gate_err:.3e} sc={scale_err:.3e} gated={gated_err:.3e} res={res_mid_err:.3e}"
    );

    // Zero-vector stability edge case (`key = res = val = 0`, checks `eps = 1e-6` & `1e-6` clamp).
    let d_zero_hc = DeviceBuffer::<f32>::zeroed(&stream, PLE_HC_DIM)?;
    let d_zero_h = DeviceBuffer::<f32>::zeroed(&stream, PLE_HIDDEN)?;
    let mut d_gates_z = DeviceBuffer::<f32>::zeroed(&stream, PLE_STREAMS)?;
    let mut d_scales_z = DeviceBuffer::<f32>::zeroed(&stream, PLE_STREAMS)?;
    module.ple_gate_reduce_fused(
        &stream,
        &prep_gate_red,
        &d_zero_hc,
        &d_zero_hc,
        &d_nk,
        &d_nq,
        &d_zero_h,
        &mut d_gates_z,
        &mut d_scales_z,
    )?;
    stream.synchronize()?;
    let gz = d_gates_z.to_host_vec(&stream)?;
    let sz = d_scales_z.to_host_vec(&stream)?;
    let exp_gz = 1.0 / (1.0 + (-(1e-6f64).sqrt()).exp());
    let exp_sz = 1.0 / (1e-6f64).sqrt(); // 1000.0
    for c in 0..PLE_STREAMS {
        assert!((gz[c] as f64 - exp_gz).abs() < 1e-5, "zero-gate[{c}]={}", gz[c]);
        assert!((sz[c] as f64 - exp_sz).abs() < 1e-2, "zero-sc[{c}]={}", sz[c]);
    }

    // =========================================================================
    // 6. `ple_conv1d_sliding_window_shift` (1-token dilated-3 causal Conv1d + 9-row shift)
    // =========================================================================
    let hist_init_host: Vec<f32> = (0..(PLE_HIST_ROWS * PLE_HC_DIM))
        .map(|i| (((i * 31 + 13) % 47) as f32 - 23.0) * 0.03)
        .collect();
    let w_conv_host: Vec<u16> = (0..(PLE_HC_DIM * PLE_CONV_TAPS))
        .map(|i| f32_to_bf16((((i * 19 + 7) % 37) as f32 - 18.0) * 0.025))
        .collect();

    let mut d_hist = DeviceBuffer::from_host(&stream, &hist_init_host)?;
    let d_w_conv = DeviceBuffer::from_host(&stream, &w_conv_host)?;
    let mut d_res_conv = DeviceBuffer::from_host(&stream, &res_mid_gpu)?;

    let conv_cfg = LaunchConfig2D::new((PLE_CONV_CTAS, 1), (BLOCK_SIZE, 1), 0);
    let prep_conv = module.prepare_ple_conv1d_sliding_window_shift(conv_cfg)?;
    module.ple_conv1d_sliding_window_shift(
        &stream,
        &prep_conv,
        &d_gated,
        &mut d_hist,
        &d_w_conv,
        &mut d_res_conv,
    )?;
    stream.synchronize()?;

    let hist_gpu = d_hist.to_host_vec(&stream)?;
    let res_conv_gpu = d_res_conv.to_host_vec(&stream)?;

    let hist_init_f64: Vec<f64> = hist_init_host.iter().map(|&v| v as f64).collect();
    let gated_f64: Vec<f64> = gated_gpu.iter().map(|&v| v as f64).collect();
    let res_mid_f64: Vec<f64> = res_mid_gpu.iter().map(|&v| v as f64).collect();
    let (res_conv_ref, hist_ref) = textbook_causal_dilated_conv1d(
        &hist_init_f64,
        &gated_f64,
        &w_conv_host,
        &res_mid_f64,
        1,
    );
    let conv_res_err = max_abs_diff_f64(&res_conv_gpu, &res_conv_ref);
    let conv_hist_err = max_abs_diff_f64(&hist_gpu, &hist_ref);
    assert!(
        conv_res_err < 1e-5 && conv_hist_err == 0.0,
        "ple_conv1d_sliding_window_shift mismatch: res={conv_res_err:.3e} hist={conv_hist_err:.3e}"
    );
    let _ = PLE_CONV_DILATION;

    // =========================================================================
    // 7. `ple_conv1d_verify_window_smem` (VERIFY_W = 8 multi-token SMEM window + 9-row shift)
    // =========================================================================
    let gated8_host: Vec<f32> = (0..(PLE_VERIFY_W * PLE_HC_DIM))
        .map(|i| (((i * 17 + 3) % 61) as f32 - 30.0) * 0.025)
        .collect();
    let res8_init_host: Vec<f32> = (0..(PLE_VERIFY_W * PLE_HC_DIM))
        .map(|i| (((i * 13 + 5) % 43) as f32 - 21.0) * 0.03)
        .collect();

    let d_gated8 = DeviceBuffer::from_host(&stream, &gated8_host)?;
    let d_hist8_in = DeviceBuffer::from_host(&stream, &hist_init_host)?;
    let mut d_res8 = DeviceBuffer::from_host(&stream, &res8_init_host)?;
    let mut d_hist8_out = DeviceBuffer::<f32>::zeroed(&stream, PLE_HIST_ROWS * PLE_HC_DIM)?;

    let prep_conv8 = module.prepare_ple_conv1d_verify_window_smem(conv_cfg)?;
    module.ple_conv1d_verify_window_smem(
        &stream,
        &prep_conv8,
        &d_gated8,
        &d_hist8_in,
        &d_w_conv,
        &mut d_res8,
        &mut d_hist8_out,
    )?;
    stream.synchronize()?;

    let res8_gpu = d_res8.to_host_vec(&stream)?;
    let hist8_gpu = d_hist8_out.to_host_vec(&stream)?;

    let gated8_f64: Vec<f64> = gated8_host.iter().map(|&v| v as f64).collect();
    let res8_init_f64: Vec<f64> = res8_init_host.iter().map(|&v| v as f64).collect();
    let (res8_ref, hist8_ref) = textbook_causal_dilated_conv1d(
        &hist_init_f64,
        &gated8_f64,
        &w_conv_host,
        &res8_init_f64,
        PLE_VERIFY_W,
    );
    let conv8_res_err = max_abs_diff_f64(&res8_gpu, &res8_ref);
    let conv8_hist_err = max_abs_diff_f64(&hist8_gpu, &hist8_ref);
    assert!(
        conv8_res_err < 1e-5 && conv8_hist_err == 0.0,
        "ple_conv1d_verify_window_smem mismatch: res={conv8_res_err:.3e} hist={conv8_hist_err:.3e}"
    );

    // =========================================================================
    // 8. `ple_conv1d_tree2_gather_restore` (Wave-6 Tree-2 parent-indexed 9-row
    //    PLE dilated-3 conv gather + winning-branch state restore across all 8 leaves)
    // =========================================================================
    const TREE2_PARENTS: [usize; TREE2_NODES] = [0, 0, 1, 2, 0, 4, 0, 1];
    // Independent textbook parent-indexed dilated-3 Conv1d + 9-row branch states in `f64`.
    let mut ref_t2_res = res8_init_f64.clone();
    let mut ref_t2_states: Vec<Vec<f64>> = vec![vec![0.0f64; PLE_HIST_ROWS * PLE_HC_DIM]; TREE2_NODES];
    for r in 0..TREE2_NODES {
        let pre_ring: &[f64] = if r == 0 {
            &hist_init_f64
        } else {
            &ref_t2_states[TREE2_PARENTS[r]]
        };
        let mut post_ring = vec![0.0f64; PLE_HIST_ROWS * PLE_HC_DIM];
        for ch in 0..PLE_HC_DIM {
            let x_cur = gated8_f64[r * PLE_HC_DIM + ch];
            let taps = [
                pre_ring[0 * PLE_HC_DIM + ch],
                pre_ring[3 * PLE_HC_DIM + ch],
                pre_ring[6 * PLE_HC_DIM + ch],
                x_cur,
            ];
            let mut conv_val = 0.0f64;
            for m in 0..PLE_CONV_TAPS {
                let wm = bf16_to_f32(w_conv_host[ch * PLE_CONV_TAPS + m]) as f64;
                conv_val += wm * taps[m];
            }
            let silu = conv_val / (1.0 + (-conv_val).exp());
            ref_t2_res[r * PLE_HC_DIM + ch] += silu;
            for j in 0..(PLE_HIST_ROWS - 1) {
                post_ring[j * PLE_HC_DIM + ch] = pre_ring[(j + 1) * PLE_HC_DIM + ch];
            }
            post_ring[(PLE_HIST_ROWS - 1) * PLE_HC_DIM + ch] = x_cur;
        }
        ref_t2_states[r] = post_ring;
    }

    let mut res8_init_cm = vec![0.0f32; TREE2_NODES * PLE_HC_DIM];
    for ch in 0..PLE_HC_DIM {
        for r in 0..TREE2_NODES {
            res8_init_cm[ch * TREE2_NODES + r] = res8_init_host[r * PLE_HC_DIM + ch];
        }
    }
    let prep_t2_ple = module
        .prepare_ple_conv1d_tree2_gather_restore(LaunchConfig1D::new(PLE_CONV_CTAS, BLOCK_SIZE, 0))?;
    let mut worst_t2_res_err = 0.0f64;
    for win_leaf in 0u32..(TREE2_NODES as u32) {
        let mut d_t2_res = DeviceBuffer::from_host(&stream, &res8_init_cm)?;
        let mut d_t2_hist_out = DeviceBuffer::<f32>::zeroed(&stream, PLE_HIST_ROWS * PLE_HC_DIM)?;
        module.ple_conv1d_tree2_gather_restore(
            &stream,
            &prep_t2_ple,
            TREE2_CANONICAL_DELTAS,
            win_leaf,
            &d_gated8,
            &d_hist8_in,
            &d_w_conv,
            &mut d_t2_res,
            &mut d_t2_hist_out,
        )?;
        stream.synchronize()?;

        let got_t2_res_cm = d_t2_res.to_host_vec(&stream)?;
        let mut got_t2_res = vec![0.0f32; TREE2_NODES * PLE_HC_DIM];
        for ch in 0..PLE_HC_DIM {
            for r in 0..TREE2_NODES {
                got_t2_res[r * PLE_HC_DIM + ch] = got_t2_res_cm[ch * TREE2_NODES + r];
            }
        }
        let got_t2_hist = d_t2_hist_out.to_host_vec(&stream)?;
        let r_err = max_abs_diff_f64(&got_t2_res, &ref_t2_res);
        let h_err = max_abs_diff_f64(&got_t2_hist, &ref_t2_states[win_leaf as usize]);
        worst_t2_res_err = worst_t2_res_err.max(r_err);
        assert!(
            r_err < 1e-5 && h_err == 0.0,
            "ple_conv1d_tree2_gather_restore leaf={win_leaf}: res={r_err:.3e} hist={h_err:.3e}"
        );
    }
    // Negative launch-contract check: `win_leaf_row >= 8` must be rejected.
    let mut d_t2_res = DeviceBuffer::from_host(&stream, &res8_init_cm)?;
    let mut d_t2_hist_out = DeviceBuffer::<f32>::zeroed(&stream, PLE_HIST_ROWS * PLE_HC_DIM)?;
    assert!(
        module
            .ple_conv1d_tree2_gather_restore(
                &stream,
                &prep_t2_ple,
                TREE2_CANONICAL_DELTAS,
                8,
                &d_gated8,
                &d_hist8_in,
                &d_w_conv,
                &mut d_t2_res,
                &mut d_t2_hist_out,
            )
            .is_err(),
        "ple_conv1d_tree2_gather_restore must reject win_leaf_row >= 8"
    );

    println!("=== PASS prove_ple_stage (8/8 Lean-4-verified FLASH_NEXT PLE kernels on RTX PRO 6000) ===");
    println!("  1. ple_gather_dequant_nvfp4      (W=1, M=5 B5, tail 2563; neg contracts PASS): max_err={worst_gather_err:.3e}");
    println!("  2. ple_stream_broadcast          ({PLE_HIDDEN} -> {PLE_HC_DIM}, 4 streams):   max_err={bc_err:.3e}");
    println!("  3. ple_key_val_proj_smem         (Key {PLE_KEY_M}x{PLE_HIDDEN} & Val {PLE_VAL_M}x{PLE_HIDDEN}): key_err={key_err:.3e}, val_err={val_err:.3e}");
    println!("  4. ple_gate_reduce_fused         (4 streams WARP[8]+GATE_BC[2] + zero): gate_err={gate_err:.3e}, sc_err={scale_err:.3e}");
    println!("  5. ple_gate_modulate_residual    ({PLE_HC_DIM} channels, gated+res):    gated_err={gated_err:.3e}, res_err={res_mid_err:.3e}");
    println!("  6. ple_conv1d_sliding_window_shift (1-tok SH_WIN[2560], 9x{PLE_HC_DIM}): res_err={conv_res_err:.3e}, hist_err={conv_hist_err:.3e}");
    println!("  7. ple_conv1d_verify_window_smem   (8-tok SH_WIN8[4352], 9x{PLE_HC_DIM}): res_err={conv8_res_err:.3e}, hist_err={conv8_hist_err:.3e}");
    println!("  8. ple_conv1d_tree2_gather_restore (Tree-2 8-node SH_WIN17 + all 8 branch restores): res_err={worst_t2_res_err:.3e}, hist_err=0.000e0, neg-contract OK");
    Ok(())
}
