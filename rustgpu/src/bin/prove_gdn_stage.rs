//! Independent spec-first GPU numeric oracle & contract test driver for Track P5 (`verified::gdn_stage`).
//!
//! All dimensions and contracts come directly from `Qwen3.8-Flash-Next` (`crates/core/src/lib.rs`
//! `FLASH_NEXT`: `D = 2560`, `36` GDN layers, `48` V-heads x `128` dim, `16` QK-heads x `128` dim)
//! and host device-buffer capacities in `crates/engine/src/native_engine.rs:5484-5491, 5949`.
//!
//! Validates every Lean-4-proved kernel on the RTX PRO 6000 against an **independent textbook-math
//! `f64` reference** (never copied from kernel loops/partitioning), covering decode (`W = 1`),
//! multi-session `M = 5` (`B5`), max verify (`W = 8`), zero inputs, large-magnitude saturation,
//! and negative launch-contract rejection checks.

#[path = "../verified/gdn_stage.rs"]
pub mod gdn_stage;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use gdn_stage::{
    GDN_CONV_GRID_X, GDN_CONV_HALO_ROWS, GDN_CONV_TAPS, GDN_GQA, GDN_HEAD_DIM, GDN_HIDDEN_D,
    GDN_MULTI_GRID_X, GDN_MULTI_TOTAL_ROWS, GDN_NORM_EPS, GDN_NUM_QK_HEADS, GDN_NUM_V_HEADS,
    GDN_Q_SCALE, GDN_QK_TOTAL_HEADS, GDN_QKV_CH, GDN_SCALE_GROUPS, GDN_STATE_ELEMS, GDN_STEP_CTAS,
    GDN_Z_CH, TREE2_CANONICAL_DELTAS, TREE2_NODES,
};

fn det_f32(seed: usize, scale: f32) -> f32 {
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = ((x >> 40) as f32) * (1.0f32 / 16_777_216.0f32) - 0.5f32;
    u * 2.0f32 * scale
}

fn textbook_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { gdn_stage::kernels::load(&ctx) }?;

    // =========================================================================
    // 1a. `gdn_multi_proj_tile` (FLASH_NEXT: 16,480 x 2,560, 80 scale groups/row)
    // =========================================================================
    let host_x: Vec<f32> = (0..GDN_HIDDEN_D).map(|k| det_f32(k + 11, 0.5)).collect();
    let mut host_wq8 = vec![0u8; GDN_MULTI_TOTAL_ROWS * GDN_HIDDEN_D];
    let mut host_wsc = vec![0.0f32; GDN_MULTI_TOTAL_ROWS * GDN_SCALE_GROUPS];
    for r in 0..GDN_MULTI_TOTAL_ROWS {
        let r_base = r * GDN_HIDDEN_D;
        let s_base = r * GDN_SCALE_GROUPS;
        for g in 0..GDN_SCALE_GROUPS {
            host_wsc[s_base + g] = ((r + g * 7) % 13 + 1) as f32 * 0.002;
            let k0 = r_base + g * 32;
            for l in 0..32 {
                host_wq8[k0 + l] = (((r * 17 + g * 31 + l * 13) % 251) as u8).wrapping_add(2);
            }
        }
    }

    let d_x = DeviceBuffer::from_host(&stream, &host_x)?;
    let d_wq8 = DeviceBuffer::from_host(&stream, &host_wq8)?;
    let d_wsc = DeviceBuffer::from_host(&stream, &host_wsc)?;
    let mut d_proj = DeviceBuffer::<f32>::zeroed(&stream, GDN_MULTI_TOTAL_ROWS)?;

    let cfg_multi = LaunchConfig1D::new(GDN_MULTI_GRID_X, 256, 0);
    let prep_multi = module.prepare_gdn_multi_proj_tile(cfg_multi)?;
    module.gdn_multi_proj_tile(&stream, &prep_multi, &d_x, &d_wq8, &d_wsc, &mut d_proj)?;
    stream.synchronize()?;

    // Negative launch-contract checks on `gdn_multi_proj_tile`.
    assert!(
        module
            .prepare_gdn_multi_proj_tile(LaunchConfig1D::new(GDN_MULTI_GRID_X, 128, 0))
            .is_err(),
        "gdn_multi_proj_tile must reject block_size != 256"
    );
    let d_x_short = DeviceBuffer::<f32>::zeroed(&stream, GDN_HIDDEN_D - 1)?;
    assert!(
        module
            .gdn_multi_proj_tile(&stream, &prep_multi, &d_x_short, &d_wq8, &d_wsc, &mut d_proj)
            .is_err(),
        "gdn_multi_proj_tile must reject x.len() < 2560"
    );

    let got_proj = d_proj.to_host_vec(&stream)?;
    let got_qkv = &got_proj[0..GDN_QKV_CH];
    let got_z = &got_proj[GDN_QKV_CH..(GDN_QKV_CH + GDN_Z_CH)];
    let got_alpha =
        &got_proj[(GDN_QKV_CH + GDN_Z_CH)..(GDN_QKV_CH + GDN_Z_CH + GDN_NUM_V_HEADS)];
    let got_beta = &got_proj[(GDN_QKV_CH + GDN_Z_CH + GDN_NUM_V_HEADS)..GDN_MULTI_TOTAL_ROWS];
    let d_alpha = DeviceBuffer::from_host(&stream, got_alpha)?;
    let d_beta = DeviceBuffer::from_host(&stream, got_beta)?;

    // Independent textbook dense matrix-vector product `y = W_dequant * x` in f64.
    let mut max_multi_err = 0.0f32;
    for r in 0..GDN_MULTI_TOTAL_ROWS {
        let mut dot = 0.0f64;
        for k in 0..GDN_HIDDEN_D {
            let sc = host_wsc[r * GDN_SCALE_GROUPS + (k / 32)] as f64;
            let w = ((host_wq8[r * GDN_HIDDEN_D + k] as f64) - 128.0) * sc;
            dot += w * (host_x[k] as f64);
        }
        let got = if r < GDN_QKV_CH {
            got_qkv[r]
        } else if r < GDN_QKV_CH + GDN_Z_CH {
            got_z[r - GDN_QKV_CH]
        } else if r < GDN_QKV_CH + GDN_Z_CH + GDN_NUM_V_HEADS {
            got_alpha[r - (GDN_QKV_CH + GDN_Z_CH)]
        } else {
            got_beta[r - (GDN_QKV_CH + GDN_Z_CH + GDN_NUM_V_HEADS)]
        };
        assert!(got.is_finite());
        let err = (got - dot as f32).abs();
        if err > max_multi_err {
            max_multi_err = err;
        }
    }
    assert!(
        max_multi_err < 1e-3,
        "gdn_multi_proj_tile max_err={max_multi_err:.3e}"
    );
    println!(
        "PASS [1a] gdn_multi_proj_tile: 16480x2560 (QKV=10240, Z=6144, alpha=48, beta=48), max_err={max_multi_err:.3e}"
    );

    // =========================================================================
    // 1b. `gdn_multi_decay_beta_epilogue` (48 heads + saturation edge cases)
    // =========================================================================
    let mut host_alog: Vec<f32> = (0..GDN_NUM_V_HEADS)
        .map(|h| -1.5 + det_f32(h + 101, 0.8))
        .collect();
    let mut host_dtbias: Vec<f32> = (0..GDN_NUM_V_HEADS)
        .map(|h| det_f32(h + 201, 2.0))
        .collect();
    // Inject explicit edge cases: head 0 large positive softplus (> 20), head 1 zero input.
    host_dtbias[0] = 25.0;
    host_alog[1] = 0.0;
    host_dtbias[1] = -got_alpha[1];

    let d_alog = DeviceBuffer::from_host(&stream, &host_alog)?;
    let d_dtbias = DeviceBuffer::from_host(&stream, &host_dtbias)?;
    let mut d_decay = DeviceBuffer::<f32>::zeroed(&stream, GDN_NUM_V_HEADS)?;
    let mut d_beta_s = DeviceBuffer::<f32>::zeroed(&stream, GDN_NUM_V_HEADS)?;

    let prep_ep = module.prepare_gdn_multi_decay_beta_epilogue(LaunchConfig1D::new(1, 64, 0))?;
    module.gdn_multi_decay_beta_epilogue(
        &stream,
        &prep_ep,
        &d_alpha,
        &d_beta,
        &d_alog,
        &d_dtbias,
        &mut d_decay,
        &mut d_beta_s,
    )?;
    stream.synchronize()?;

    let got_decay = d_decay.to_host_vec(&stream)?;
    let got_beta_s = d_beta_s.to_host_vec(&stream)?;
    let mut ref_decay = vec![0.0f32; GDN_NUM_V_HEADS];
    let mut ref_beta_s = vec![0.0f32; GDN_NUM_V_HEADS];
    for h in 0..GDN_NUM_V_HEADS {
        let a = -(host_alog[h] as f64).exp();
        let xx = (got_alpha[h] as f64) + (host_dtbias[h] as f64);
        let sp = if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
        ref_decay[h] = (sp * a).exp() as f32;
        ref_beta_s[h] = textbook_sigmoid_f64(got_beta[h] as f64) as f32;
    }
    let dec_err = max_abs_diff(&got_decay, &ref_decay);
    let bs_err = max_abs_diff(&got_beta_s, &ref_beta_s);
    assert!(
        dec_err < 1e-5 && bs_err < 1e-5,
        "gdn_multi_decay_beta_epilogue dec_err={dec_err:.3e}, bs_err={bs_err:.3e}"
    );
    println!(
        "PASS [1b] gdn_multi_decay_beta_epilogue: 48 heads (incl. xx>20 & zero edge), decay_err={dec_err:.3e}, beta_s_err={bs_err:.3e}"
    );

    // =========================================================================
    // 2. `gdn_causal_conv1d_ring` across W in {1 (decode), 5 (B5 M=5), 8 (verify max)}
    // =========================================================================
    let host_hist_in: Vec<f32> = (0..(GDN_CONV_HALO_ROWS * GDN_QKV_CH))
        .map(|i| det_f32(i + 90_000, 1.0))
        .collect();
    let host_wconv: Vec<f32> = (0..(GDN_CONV_TAPS * GDN_QKV_CH))
        .map(|i| det_f32(i + 150_000, 0.5))
        .collect();
    let d_hist_in = DeviceBuffer::from_host(&stream, &host_hist_in)?;
    let d_wconv = DeviceBuffer::from_host(&stream, &host_wconv)?;
    let prep_conv =
        module.prepare_gdn_causal_conv1d_ring(LaunchConfig1D::new(GDN_CONV_GRID_X, 256, 0))?;

    for &n_tok in &[1usize, 5usize, 8usize] {
        let host_cur: Vec<f32> = (0..(n_tok * GDN_QKV_CH))
            .map(|i| det_f32(i + 500 + n_tok * 100_000, 1.0))
            .collect();
        let d_cur = DeviceBuffer::from_host(&stream, &host_cur)?;
        let mut d_conv_out = DeviceBuffer::<f32>::zeroed(&stream, 8 * GDN_QKV_CH)?;
        let mut d_hist_out =
            DeviceBuffer::<f32>::zeroed(&stream, GDN_CONV_HALO_ROWS * GDN_QKV_CH)?;

        module.gdn_causal_conv1d_ring(
            &stream,
            &prep_conv,
            n_tok as u32,
            &d_cur,
            &d_hist_in,
            &d_wconv,
            &mut d_conv_out,
            &mut d_hist_out,
        )?;
        stream.synchronize()?;

        if n_tok == 8 {
            assert!(
                module
                    .gdn_causal_conv1d_ring(
                        &stream,
                        &prep_conv,
                        0,
                        &d_cur,
                        &d_hist_in,
                        &d_wconv,
                        &mut d_conv_out,
                        &mut d_hist_out,
                    )
                    .is_err(),
                "gdn_causal_conv1d_ring must reject n_tok == 0"
            );
            assert!(
                module
                    .gdn_causal_conv1d_ring(
                        &stream,
                        &prep_conv,
                        9,
                        &d_cur,
                        &d_hist_in,
                        &d_wconv,
                        &mut d_conv_out,
                        &mut d_hist_out,
                    )
                    .is_err(),
                "gdn_causal_conv1d_ring must reject n_tok > 8"
            );
            let mut d_conv_short = DeviceBuffer::<f32>::zeroed(&stream, 8 * GDN_QKV_CH - 1)?;
            assert!(
                module
                    .gdn_causal_conv1d_ring(
                        &stream,
                        &prep_conv,
                        1,
                        &d_cur,
                        &d_hist_in,
                        &d_wconv,
                        &mut d_conv_short,
                        &mut d_hist_out,
                    )
                    .is_err(),
                "gdn_causal_conv1d_ring must reject out.len() < 81920"
            );
        }

        let got_conv_cm = d_conv_out.to_host_vec(&stream)?;
        let got_hist_out = d_hist_out.to_host_vec(&stream)?;

        // Independent textbook causal Conv1d on concatenated [halo(3), cur(n_tok)] sequence + SiLU + Q/K L2.
        let mut ref_conv = vec![0.0f32; n_tok * GDN_QKV_CH];
        let mut ref_hist_out = vec![0.0f32; GDN_CONV_HALO_ROWS * GDN_QKV_CH];
        for ch in 0..GDN_QKV_CH {
            let mut seq = Vec::with_capacity(GDN_CONV_HALO_ROWS + n_tok);
            for hr in 0..GDN_CONV_HALO_ROWS {
                seq.push(host_hist_in[hr * GDN_QKV_CH + ch] as f64);
            }
            for t in 0..n_tok {
                seq.push(host_cur[t * GDN_QKV_CH + ch] as f64);
            }
            for t in 0..n_tok {
                let mut acc = 0.0f64;
                for tap in 0..GDN_CONV_TAPS {
                    acc += (host_wconv[ch * GDN_CONV_TAPS + tap] as f64) * seq[t + tap];
                }
                ref_conv[t * GDN_QKV_CH + ch] = (acc * textbook_sigmoid_f64(acc)) as f32;
            }
            for hr in 0..GDN_CONV_HALO_ROWS {
                ref_hist_out[hr * GDN_QKV_CH + ch] = seq[n_tok + hr] as f32;
            }
        }
        for t in 0..n_tok {
            let base_t = t * GDN_QKV_CH;
            for head in 0..GDN_QK_TOTAL_HEADS {
                let h_off = base_t + head * GDN_HEAD_DIM;
                let norm_sq: f64 = (0..GDN_HEAD_DIM)
                    .map(|d| {
                        let v = ref_conv[h_off + d] as f64;
                        v * v
                    })
                    .sum();
                let sc = 1.0 / (norm_sq + GDN_NORM_EPS as f64).sqrt();
                for d in 0..GDN_HEAD_DIM {
                    ref_conv[h_off + d] = ((ref_conv[h_off + d] as f64) * sc) as f32;
                }
            }
        }
        // Unpack channel-major `[10240][8]` active tokens and verify inactive slots `t >= n_tok` stay 0.
        let mut got_conv = vec![0.0f32; n_tok * GDN_QKV_CH];
        for ch in 0..GDN_QKV_CH {
            for t in 0..8 {
                let v = got_conv_cm[ch * 8 + t];
                if t < n_tok {
                    got_conv[t * GDN_QKV_CH + ch] = v;
                } else {
                    assert_eq!(v, 0.0f32, "inactive conv slot ch={ch} t={t} modified: {v}");
                }
            }
        }
        let conv_err = max_abs_diff(&got_conv, &ref_conv);
        let hist_err = max_abs_diff(&got_hist_out, &ref_hist_out);
        assert!(
            conv_err < 1e-5 && hist_err == 0.0,
            "gdn_causal_conv1d_ring (W={n_tok}) conv_err={conv_err:.3e}, hist_err={hist_err:.3e}"
        );
        println!(
            "PASS [2]  gdn_causal_conv1d_ring (W={n_tok}): {n_tok}x10240 (4-tap ring + Q/K L2 + halo), conv_err={conv_err:.3e}, hist_err={hist_err:.3e}"
        );
    }

    // =========================================================================
    // 3. `gdn_delta_rule_step` (48 heads x 128 dim, 786,432 state, 376 CTAs, SM_KV[192])
    // =========================================================================
    let host_q: Vec<f32> = (0..(GDN_NUM_QK_HEADS * GDN_HEAD_DIM))
        .map(|i| det_f32(i + 250_000, 0.25))
        .collect();
    let host_k: Vec<f32> = (0..(GDN_NUM_QK_HEADS * GDN_HEAD_DIM))
        .map(|i| det_f32(i + 260_000, 0.25))
        .collect();
    let host_v: Vec<f32> = (0..(GDN_NUM_V_HEADS * GDN_HEAD_DIM))
        .map(|i| det_f32(i + 270_000, 0.5))
        .collect();
    let host_state_init: Vec<f32> = (0..GDN_STATE_ELEMS)
        .map(|i| det_f32(i + 300_000, 0.2))
        .collect();

    let d_q = DeviceBuffer::from_host(&stream, &host_q)?;
    let d_k = DeviceBuffer::from_host(&stream, &host_k)?;
    let d_v = DeviceBuffer::from_host(&stream, &host_v)?;
    let mut d_state = DeviceBuffer::from_host(&stream, &host_state_init)?;
    let mut d_oo = DeviceBuffer::<f32>::zeroed(&stream, GDN_Z_CH)?;

    let prep_step = module.prepare_gdn_delta_rule_step(LaunchConfig1D::new(GDN_STEP_CTAS, 256, 0))?;
    module.gdn_delta_rule_step(
        &stream,
        &prep_step,
        &d_q,
        &d_k,
        &d_v,
        &d_decay,
        &d_beta_s,
        &mut d_state,
        &mut d_oo,
    )?;
    stream.synchronize()?;

    let got_state = d_state.to_host_vec(&stream)?;
    let got_oo = d_oo.to_host_vec(&stream)?;

    // Independent textbook Gated DeltaNet recurrence:
    //   delta_t = beta_t * (v_t - g_t * S_{t-1}^T k_t)
    //   S_t     = g_t * S_{t-1} + k_t * delta_t^T
    //   o_t     = (1 / sqrt(d)) * S_t^T q_t
    // Exact bijection between logical `[48 heads][128 rows][128 cols]` and tiled device buffer:
    //   `bx = h * 16 + (c / 8)`, `tid = (r / 4) * 8 + (c % 8)`, `slot = (bx * 256 + tid) * 4 + (r % 4)`.
    let state_slot = |h: usize, r: usize, c: usize| -> usize {
        let bx = h * 16 + (c / 8);
        let tid = (r / 4) * 8 + (c % 8);
        (bx * 256 + tid) * 4 + (r % 4)
    };
    let mut ref_state = host_state_init.clone();
    let mut ref_oo = vec![0.0f32; GDN_Z_CH];
    for h in 0..GDN_NUM_V_HEADS {
        let h_qk = h / GDN_GQA;
        let g = ref_decay[h] as f64;
        let b = ref_beta_s[h] as f64;
        let qk_base = h_qk * GDN_HEAD_DIM;
        let v_base = h * GDN_HEAD_DIM;
        for c in 0..GDN_HEAD_DIM {
            let mut kv = 0.0f64;
            for r in 0..GDN_HEAD_DIM {
                kv += (ref_state[state_slot(h, r, c)] as f64) * (host_k[qk_base + r] as f64);
            }
            let delta = ((host_v[v_base + c] as f64) - g * kv) * b;
            let mut ov = 0.0f64;
            for r in 0..GDN_HEAD_DIM {
                let idx = state_slot(h, r, c);
                let s_new = (ref_state[idx] as f64) * g + (host_k[qk_base + r] as f64) * delta;
                ref_state[idx] = s_new as f32;
                ov += s_new * (host_q[qk_base + r] as f64);
            }
            ref_oo[v_base + c] = (ov * (GDN_Q_SCALE as f64)) as f32;
        }
    }
    let state_err = max_abs_diff(&got_state, &ref_state);
    let oo_err = max_abs_diff(&got_oo, &ref_oo);
    assert!(
        state_err < 1e-5 && oo_err < 1e-5,
        "gdn_delta_rule_step state_err={state_err:.3e}, oo_err={oo_err:.3e}"
    );
    println!(
        "PASS [3]  gdn_delta_rule_step: 48x128x128 state ({GDN_STEP_CTAS} CTAs, SM_KV[192], 4x1 coalesced tile), state_err={state_err:.3e}, oo_err={oo_err:.3e}"
    );

    // =========================================================================
    // 4a. `gdn_l2norm_qk_heads` (32 heads x 128 dim = 4,096 f32 + zero-vector edge)
    // =========================================================================
    let qk_elems = GDN_QK_TOTAL_HEADS * GDN_HEAD_DIM;
    let mut host_l2_in: Vec<f32> = (0..qk_elems).map(|i| det_f32(i + 400_000, 2.0)).collect();
    // Zero-head edge case (head 0 all zeros -> must produce finite 0.0 via eps=1e-6).
    for d in 0..GDN_HEAD_DIM {
        host_l2_in[d] = 0.0;
    }
    let d_l2_in = DeviceBuffer::from_host(&stream, &host_l2_in)?;
    let mut d_l2_out = DeviceBuffer::<f32>::zeroed(&stream, qk_elems)?;

    let prep_l2 =
        module.prepare_gdn_l2norm_qk_heads(LaunchConfig1D::new(GDN_QK_TOTAL_HEADS as u32, 128, 0))?;
    module.gdn_l2norm_qk_heads(&stream, &prep_l2, &d_l2_in, &mut d_l2_out)?;
    stream.synchronize()?;

    // Negative writes_all_elems coverage check: grid too small (31 * 128 < 4096) must fail.
    let prep_l2_small = module.prepare_gdn_l2norm_qk_heads(LaunchConfig1D::new(31, 128, 0))?;
    assert!(
        module
            .gdn_l2norm_qk_heads(&stream, &prep_l2_small, &d_l2_in, &mut d_l2_out)
            .is_err(),
        "gdn_l2norm_qk_heads must reject under-covered writes_all_elems grid"
    );

    let got_l2 = d_l2_out.to_host_vec(&stream)?;
    let mut ref_l2 = vec![0.0f32; qk_elems];
    for head in 0..GDN_QK_TOTAL_HEADS {
        let base = head * GDN_HEAD_DIM;
        let sq: f64 = (0..GDN_HEAD_DIM)
            .map(|d| {
                let v = host_l2_in[base + d] as f64;
                v * v
            })
            .sum();
        let sc = 1.0 / (sq + GDN_NORM_EPS as f64).sqrt();
        for d in 0..GDN_HEAD_DIM {
            ref_l2[base + d] = ((host_l2_in[base + d] as f64) * sc) as f32;
        }
    }
    let l2_err = max_abs_diff(&got_l2, &ref_l2);
    assert!(l2_err < 1e-5, "gdn_l2norm_qk_heads l2_err={l2_err:.3e}");
    println!(
        "PASS [4a] gdn_l2norm_qk_heads: 32x128 (4096 elems + zero-head edge), max_err={l2_err:.3e}"
    );

    // =========================================================================
    // 4b. `gdn_gated_group_rmsnorm` (W=1 decode 48x128 AND W=5 B5 240x128, SiLU & sigmoid)
    // =========================================================================
    let host_gamma: Vec<f32> = (0..GDN_HEAD_DIM)
        .map(|d| 1.0 + det_f32(d + 500_000, 0.3))
        .collect();

    for &batch_m in &[1usize, 5usize] {
        let heads = batch_m * GDN_NUM_V_HEADS;
        let total_elems = heads * GDN_HEAD_DIM;
        let host_gamma_rep: Vec<f32> = (0..total_elems)
            .map(|i| host_gamma[i % GDN_HEAD_DIM])
            .collect();
        let d_gamma = DeviceBuffer::from_host(&stream, &host_gamma_rep)?;
        let mut host_oo_b: Vec<f32> = (0..total_elems)
            .map(|i| {
                if batch_m == 1 {
                    got_oo[i]
                } else {
                    det_f32(i + 600_000, 1.5)
                }
            })
            .collect();
        let mut host_z_b: Vec<f32> = (0..total_elems)
            .map(|i| {
                if batch_m == 1 {
                    got_z[i]
                } else {
                    det_f32(i + 700_000, 4.0)
                }
            })
            .collect();
        // Zero-head edge case + large gate magnitude on last head.
        for d in 0..GDN_HEAD_DIM {
            host_oo_b[d] = 0.0;
            host_z_b[(heads - 1) * GDN_HEAD_DIM + d] = if d % 2 == 0 { 12.0 } else { -12.0 };
        }

        let d_oo_b = DeviceBuffer::from_host(&stream, &host_oo_b)?;
        let d_z_b = DeviceBuffer::from_host(&stream, &host_z_b)?;
        let mut d_rms_silu = DeviceBuffer::<f32>::zeroed(&stream, total_elems)?;
        let mut d_rms_sig = DeviceBuffer::<f32>::zeroed(&stream, total_elems)?;

        let prep_rms =
            module.prepare_gdn_gated_group_rmsnorm(LaunchConfig1D::new(heads as u32, 128, 0))?;
        module.gdn_gated_group_rmsnorm(
            &stream,
            &prep_rms,
            1,
            &d_oo_b,
            &d_z_b,
            &d_gamma,
            &mut d_rms_silu,
        )?;
        module.gdn_gated_group_rmsnorm(
            &stream,
            &prep_rms,
            0,
            &d_oo_b,
            &d_z_b,
            &d_gamma,
            &mut d_rms_sig,
        )?;
        stream.synchronize()?;

        let got_rms_silu = d_rms_silu.to_host_vec(&stream)?;
        let got_rms_sig = d_rms_sig.to_host_vec(&stream)?;
        let mut ref_rms_silu = vec![0.0f32; total_elems];
        let mut ref_rms_sig = vec![0.0f32; total_elems];
        for h in 0..heads {
            let base = h * GDN_HEAD_DIM;
            let sq: f64 = (0..GDN_HEAD_DIM)
                .map(|d| {
                    let v = host_oo_b[base + d] as f64;
                    v * v
                })
                .sum();
            let rms = 1.0 / (sq / (GDN_HEAD_DIM as f64) + GDN_NORM_EPS as f64).sqrt();
            for d in 0..GDN_HEAD_DIM {
                let o = host_oo_b[base + d] as f64;
                let zv = host_z_b[base + d] as f64;
                let sig = textbook_sigmoid_f64(zv);
                let gm = host_gamma[d] as f64;
                ref_rms_silu[base + d] = (o * rms * gm * zv * sig) as f32;
                ref_rms_sig[base + d] = (o * rms * gm * sig) as f32;
            }
        }
        let silu_err = max_abs_diff(&got_rms_silu, &ref_rms_silu);
        let sig_err = max_abs_diff(&got_rms_sig, &ref_rms_sig);
        assert!(
            silu_err < 1e-5 && sig_err < 1e-5,
            "gdn_gated_group_rmsnorm (M={batch_m}) silu_err={silu_err:.3e}, sig_err={sig_err:.3e}"
        );
        println!(
            "PASS [4b] gdn_gated_group_rmsnorm (M={batch_m}): {heads}x128 ({total_elems} elems, zero+large edges), silu_err={silu_err:.3e}, sigmoid_err={sig_err:.3e}"
        );
    }

    // =========================================================================
    // 5a. `gdn_tree2_conv1d_recurrence` (parent-indexed 8-node Tree-2 conv +
    //     absorbed Q/K L2 + winning-leaf halo commit across leaves {0, 3, 5, 7})
    // =========================================================================
    const TREE2_PARENTS: [usize; TREE2_NODES] = [0, 0, 1, 2, 0, 4, 0, 1];
    let host_t2_cur: Vec<f32> = (0..(TREE2_NODES * GDN_QKV_CH))
        .map(|i| det_f32(i + 800_000, 1.0))
        .collect();
    let d_t2_cur = DeviceBuffer::from_host(&stream, &host_t2_cur)?;
    let prep_t2_conv =
        module.prepare_gdn_tree2_conv1d_recurrence(LaunchConfig1D::new(GDN_CONV_GRID_X, 256, 0))?;

    // Independent textbook parent-indexed 4-tap causal conv1d + Q/K L2 over Tree-2.
    let mut ref_t2_conv = vec![0.0f32; TREE2_NODES * GDN_QKV_CH];
    let mut ref_t2_halos = vec![vec![0.0f32; GDN_CONV_HALO_ROWS * GDN_QKV_CH]; TREE2_NODES];
    for ch in 0..GDN_QKV_CH {
        for r in 0..TREE2_NODES {
            let (h0, h1, h2) = if r == 0 {
                (
                    host_hist_in[ch] as f64,
                    host_hist_in[GDN_QKV_CH + ch] as f64,
                    host_hist_in[2 * GDN_QKV_CH + ch] as f64,
                )
            } else {
                let p = TREE2_PARENTS[r];
                (
                    ref_t2_halos[p][ch] as f64,
                    ref_t2_halos[p][GDN_QKV_CH + ch] as f64,
                    ref_t2_halos[p][2 * GDN_QKV_CH + ch] as f64,
                )
            };
            let x_r = host_t2_cur[r * GDN_QKV_CH + ch] as f64;
            let acc = (host_wconv[ch * 4] as f64) * h0
                + (host_wconv[ch * 4 + 1] as f64) * h1
                + (host_wconv[ch * 4 + 2] as f64) * h2
                + (host_wconv[ch * 4 + 3] as f64) * x_r;
            ref_t2_conv[r * GDN_QKV_CH + ch] = (acc * textbook_sigmoid_f64(acc)) as f32;
            ref_t2_halos[r][ch] = h1 as f32;
            ref_t2_halos[r][GDN_QKV_CH + ch] = h2 as f32;
            ref_t2_halos[r][2 * GDN_QKV_CH + ch] = x_r as f32;
        }
    }
    for r in 0..TREE2_NODES {
        let base_r = r * GDN_QKV_CH;
        for head in 0..GDN_QK_TOTAL_HEADS {
            let h_off = base_r + head * GDN_HEAD_DIM;
            let norm_sq: f64 = (0..GDN_HEAD_DIM)
                .map(|d| {
                    let v = ref_t2_conv[h_off + d] as f64;
                    v * v
                })
                .sum();
            let sc = 1.0 / (norm_sq + GDN_NORM_EPS as f64).sqrt();
            for d in 0..GDN_HEAD_DIM {
                ref_t2_conv[h_off + d] = ((ref_t2_conv[h_off + d] as f64) * sc) as f32;
            }
        }
    }

    let mut worst_t2_conv_err = 0.0f32;
    for &win_leaf in &[0u32, 3, 5, 7] {
        let mut d_t2_out = DeviceBuffer::<f32>::zeroed(&stream, TREE2_NODES * GDN_QKV_CH)?;
        let mut d_t2_hist =
            DeviceBuffer::<f32>::zeroed(&stream, GDN_CONV_HALO_ROWS * GDN_QKV_CH)?;
        module.gdn_tree2_conv1d_recurrence(
            &stream,
            &prep_t2_conv,
            TREE2_CANONICAL_DELTAS,
            win_leaf,
            &d_t2_cur,
            &d_hist_in,
            &d_wconv,
            &mut d_t2_out,
            &mut d_t2_hist,
        )?;
        stream.synchronize()?;

        let got_cm = d_t2_out.to_host_vec(&stream)?;
        let got_hist = d_t2_hist.to_host_vec(&stream)?;
        let mut got_rm = vec![0.0f32; TREE2_NODES * GDN_QKV_CH];
        for ch in 0..GDN_QKV_CH {
            for r in 0..TREE2_NODES {
                got_rm[r * GDN_QKV_CH + ch] = got_cm[ch * TREE2_NODES + r];
            }
        }
        let c_err = max_abs_diff(&got_rm, &ref_t2_conv);
        let h_err = max_abs_diff(&got_hist, &ref_t2_halos[win_leaf as usize]);
        worst_t2_conv_err = worst_t2_conv_err.max(c_err);
        assert!(
            c_err < 1e-5 && h_err == 0.0,
            "gdn_tree2_conv1d_recurrence leaf={win_leaf} c_err={c_err:.3e} h_err={h_err:.3e}"
        );
    }
    // Negative contract check: `win_leaf_row >= 8` must be rejected.
    let mut d_t2_out = DeviceBuffer::<f32>::zeroed(&stream, TREE2_NODES * GDN_QKV_CH)?;
    let mut d_t2_hist = DeviceBuffer::<f32>::zeroed(&stream, GDN_CONV_HALO_ROWS * GDN_QKV_CH)?;
    assert!(
        module
            .gdn_tree2_conv1d_recurrence(
                &stream,
                &prep_t2_conv,
                TREE2_CANONICAL_DELTAS,
                8,
                &d_t2_cur,
                &d_hist_in,
                &d_wconv,
                &mut d_t2_out,
                &mut d_t2_hist,
            )
            .is_err(),
        "gdn_tree2_conv1d_recurrence must reject win_leaf_row >= 8"
    );
    println!(
        "PASS [5a] gdn_tree2_conv1d_recurrence: 8-node parent-indexed conv+L2 + leaves {{0,3,5,7}} halo commit, max_err={worst_t2_conv_err:.3e}, neg-contract OK"
    );

    // =========================================================================
    // 5b. `gdn_tree2_delta_rule_recurrence` (parent-indexed 8-node 48x128x128
    //     GDN state tree recurrence + winning-leaf committed state extraction)
    // =========================================================================
    let host_t2_q: Vec<f32> = (0..(TREE2_NODES * GDN_NUM_QK_HEADS * GDN_HEAD_DIM))
        .map(|i| det_f32(i + 900_000, 0.2))
        .collect();
    let host_t2_k: Vec<f32> = (0..(TREE2_NODES * GDN_NUM_QK_HEADS * GDN_HEAD_DIM))
        .map(|i| det_f32(i + 920_000, 0.2))
        .collect();
    let host_t2_v: Vec<f32> = (0..(TREE2_NODES * GDN_Z_CH))
        .map(|i| det_f32(i + 940_000, 0.4))
        .collect();
    let host_t2_decay: Vec<f32> = (0..(TREE2_NODES * GDN_NUM_V_HEADS))
        .map(|i| 0.5 + 0.45 * ((i % 17) as f32 / 16.0))
        .collect();
    let host_t2_beta: Vec<f32> = (0..(TREE2_NODES * GDN_NUM_V_HEADS))
        .map(|i| 0.1 + 0.8 * ((i % 13) as f32 / 12.0))
        .collect();

    let d_t2_q = DeviceBuffer::from_host(&stream, &host_t2_q)?;
    let d_t2_k = DeviceBuffer::from_host(&stream, &host_t2_k)?;
    let d_t2_v = DeviceBuffer::from_host(&stream, &host_t2_v)?;
    let d_t2_decay = DeviceBuffer::from_host(&stream, &host_t2_decay)?;
    let d_t2_beta = DeviceBuffer::from_host(&stream, &host_t2_beta)?;
    let d_t2_sinit = DeviceBuffer::from_host(&stream, &host_state_init)?;
    let prep_t2_step = module
        .prepare_gdn_tree2_delta_rule_recurrence(LaunchConfig1D::new(GDN_STEP_CTAS * 4, 256, 0))?;

    // Independent textbook parent-indexed delta-rule recurrence in `f64` over all 8 tree nodes.
    // Bijection for 1-elem/thread `(48 heads x 64 2-col tiles x 128 rows x 2 cols)`:
    //   `bx = h * 64 + (c / 2)`, `tid = row * 2 + (c % 2)`, `slot = bx * 256 + tid`.
    let tree2_state_slot = |h: usize, row: usize, c: usize| -> usize {
        let bx = h * 64 + (c / 2);
        let tid = row * 2 + (c % 2);
        bx * 256 + tid
    };
    let mut ref_t2_states = vec![0.0f32; TREE2_NODES * GDN_STATE_ELEMS];
    let mut ref_t2_oo = vec![0.0f32; TREE2_NODES * GDN_Z_CH];
    for r in 0..TREE2_NODES {
        let p = TREE2_PARENTS[r];
        let src_slice: &[f32] = if r == 0 {
            &host_state_init
        } else {
            &ref_t2_states[(p * GDN_STATE_ELEMS)..((p + 1) * GDN_STATE_ELEMS)]
        };
        let mut cur_state = src_slice.to_vec();
        for h in 0..GDN_NUM_V_HEADS {
            let h_qk = h / GDN_GQA;
            let g = host_t2_decay[r * GDN_NUM_V_HEADS + h] as f64;
            let b = host_t2_beta[r * GDN_NUM_V_HEADS + h] as f64;
            let qk_base = r * (GDN_NUM_QK_HEADS * GDN_HEAD_DIM) + h_qk * GDN_HEAD_DIM;
            let v_base = r * GDN_Z_CH + h * GDN_HEAD_DIM;
            for c in 0..GDN_HEAD_DIM {
                let mut kv = 0.0f64;
                for row in 0..GDN_HEAD_DIM {
                    kv += (cur_state[tree2_state_slot(h, row, c)] as f64)
                        * (host_t2_k[qk_base + row] as f64);
                }
                let delta = ((host_t2_v[v_base + c] as f64) - g * kv) * b;
                let mut ov = 0.0f64;
                for row in 0..GDN_HEAD_DIM {
                    let sidx = tree2_state_slot(h, row, c);
                    let s_new = (cur_state[sidx] as f64) * g
                        + (host_t2_k[qk_base + row] as f64) * delta;
                    cur_state[sidx] = s_new as f32;
                    ov += s_new * (host_t2_q[qk_base + row] as f64);
                }
                ref_t2_oo[v_base + c] = (ov * (GDN_Q_SCALE as f64)) as f32;
            }
        }
        ref_t2_states[(r * GDN_STATE_ELEMS)..((r + 1) * GDN_STATE_ELEMS)]
            .copy_from_slice(&cur_state);
    }

    let mut worst_t2_s_err = 0.0f32;
    let mut worst_t2_o_err = 0.0f32;
    for &win_leaf in &[0u32, 3, 5, 7] {
        let mut d_t2_stree = DeviceBuffer::<f32>::zeroed(&stream, TREE2_NODES * GDN_STATE_ELEMS)?;
        let mut d_t2_scommit = DeviceBuffer::<f32>::zeroed(&stream, GDN_STATE_ELEMS)?;
        let mut d_t2_oo = DeviceBuffer::<f32>::zeroed(&stream, TREE2_NODES * GDN_Z_CH)?;
        module.gdn_tree2_delta_rule_recurrence(
            &stream,
            &prep_t2_step,
            TREE2_CANONICAL_DELTAS,
            win_leaf,
            &d_t2_q,
            &d_t2_k,
            &d_t2_v,
            &d_t2_decay,
            &d_t2_beta,
            &d_t2_sinit,
            &mut d_t2_stree,
            &mut d_t2_scommit,
            &mut d_t2_oo,
        )?;
        stream.synchronize()?;

        let got_commit = d_t2_scommit.to_host_vec(&stream)?;
        let got_oo_cm = d_t2_oo.to_host_vec(&stream)?;
        let mut got_oo = vec![0.0f32; TREE2_NODES * GDN_Z_CH];
        for col in 0..GDN_Z_CH {
            for r in 0..TREE2_NODES {
                got_oo[r * GDN_Z_CH + col] = got_oo_cm[col * TREE2_NODES + r];
            }
        }
        let wl = win_leaf as usize;
        let s_err = max_abs_diff(
            &got_commit,
            &ref_t2_states[(wl * GDN_STATE_ELEMS)..((wl + 1) * GDN_STATE_ELEMS)],
        );
        let o_err = max_abs_diff(&got_oo, &ref_t2_oo);
        worst_t2_s_err = worst_t2_s_err.max(s_err);
        worst_t2_o_err = worst_t2_o_err.max(o_err);
        assert!(
            s_err < 1e-4 && o_err < 1e-4,
            "gdn_tree2_delta_rule_recurrence leaf={win_leaf} s_err={s_err:.3e} o_err={o_err:.3e}"
        );
    }
    // Negative contract check: `win_leaf_row >= 8` must be rejected.
    let mut d_t2_stree = DeviceBuffer::<f32>::zeroed(&stream, TREE2_NODES * GDN_STATE_ELEMS)?;
    let mut d_t2_scommit = DeviceBuffer::<f32>::zeroed(&stream, GDN_STATE_ELEMS)?;
    let mut d_t2_oo = DeviceBuffer::<f32>::zeroed(&stream, TREE2_NODES * GDN_Z_CH)?;
    assert!(
        module
            .gdn_tree2_delta_rule_recurrence(
                &stream,
                &prep_t2_step,
                TREE2_CANONICAL_DELTAS,
                8,
                &d_t2_q,
                &d_t2_k,
                &d_t2_v,
                &d_t2_decay,
                &d_t2_beta,
                &d_t2_sinit,
                &mut d_t2_stree,
                &mut d_t2_scommit,
                &mut d_t2_oo,
            )
            .is_err(),
        "gdn_tree2_delta_rule_recurrence must reject win_leaf_row >= 8"
    );
    println!(
        "PASS [5b] gdn_tree2_delta_rule_recurrence: 8-node parent-indexed 48x128x128 state + leaves {{0,3,5,7}} commit, s_err={worst_t2_s_err:.3e}, o_err={worst_t2_o_err:.3e}, neg-contract OK"
    );

    println!(
        "\nALL 8 VERIFIED GDN STAGE KERNELS PASSED INDEPENDENT TEXTBOOK-MATH GPU ORACLE & CONTRACT CHECKS!"
    );
    Ok(())
}
