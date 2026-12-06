//! Independent `Qwen3.8-Flash-Next` (`FLASH_NEXT` + `native_engine.rs`) host GPU
//! numeric self-test suite for all 8 Lean 4 verified `verified::qsa_prep_out` kernels.
//!
//! ANTI-CIRCULARITY: Every CPU reference below is implemented from first-principles
//! textbook mathematics in `f64` (OCP MXFP8 E4M3FN/UE8M0, NVFP4 E2M1 alphabet,
//! direct `(-1)^popcount(i & j) / 16` Sylvester Hadamard matrix multiply, textbook
//! RMSNorm, NeoX split-half RoPE at `theta = 1e7`, and `f64` GEMM) — importing ZERO
//! quantization or transform functions from the GPU kernel module.

#[path = "../verified/qsa_prep_out.rs"]
pub mod qsa_prep_out;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use qsa_prep_out::{
    BLOCK_SIZE, K_BYTES_PER_POS, K_SCALE_PER_POS, KV_PAGE_SIZE, OUT_CTA_SLOTS, OUT_HALF_CTAS,
    OUT_HALF_CTA_SLOTS, OUT_K_DIM, OUT_K_GROUPS, OUT_N_ROWS, OUT_TOTAL_CTAS, QSA_HEAD_DIM,
    QSA_K_DIM, QSA_K_GROUPS, QSA_KV_HEADS, QSA_M_KV, QSA_M_Q, QSA_M_Q_PAD, QSA_Q_FULL_DIM,
    QSA_Q_HEADS, QSA_ROPE_PAIRS, QSA_SH_XE_WORDS, QSA_SH_XS_BYTES, QSA_TOTAL_TILES, QSA_VERIFY_W,
    TREE2_CANONICAL_DELTAS, TREE2_CANONICAL_MASK, TREE2_MAX_POS0, TREE2_NODES, V_BYTES_PER_POS,
    V_SCALE_PER_POS,
};

// =============================================================================
// Independent textbook `f64` `Qwen3.8-Flash-Next` & OCP MXFP8 / NVFP4 oracle
// (ZERO imports of kernel arithmetic helpers!)
// =============================================================================

/// Textbook OCP FP8 E4M3FN byte -> `f64` (bias = 7, no inf, 0x7F/0xFF = NaN).
fn spec_e4m3_to_f64(code: u8) -> f64 {
    let neg = (code & 0x80) != 0;
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = (code & 0x07) as f64;
    let mag = if exp == 0 {
        (mant / 8.0) * 2.0_f64.powi(-6)
    } else if exp == 15 && (code & 0x07) == 7 {
        f64::NAN
    } else {
        (1.0 + mant / 8.0) * 2.0_f64.powi(exp - 7)
    };
    if neg { -mag } else { mag }
}

/// Textbook OCP UE8M0 power-of-two byte -> `f64` (`2^(b - 127)`).
fn spec_ue8m0_to_f64(code: u8) -> f64 {
    2.0_f64.powi(code as i32 - 127)
}

/// Textbook OCP MXFP8 UE8M0 group scale for max magnitude `amax` (`E4M3 max = 448`).
fn spec_ue8m0_scale_code(amax: f64) -> u8 {
    if amax <= 0.0 || !amax.is_finite() {
        return 127;
    }
    let ratio = amax / 448.0;
    if ratio <= 2.0_f64.powi(-126) {
        return 1;
    }
    let e = ratio.log2().ceil() as i32 + 127;
    e.clamp(1, 254) as u8
}

/// Textbook OCP NVFP4 E2M1 nibble decode over `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
const E2M1_TABLE: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn spec_e2m1_decode(nibble: u8) -> f64 {
    let mag = E2M1_TABLE[(nibble & 7) as usize];
    if (nibble & 8) != 0 { -mag } else { mag }
}

/// Independent textbook nearest-E2M1 encoder (exhaustive distance over `E2M1_TABLE`, ties to smaller mag).
fn spec_e2m1_encode(val: f64) -> u8 {
    if !val.is_finite() || val.abs() >= 1e30 {
        return 0;
    }
    let a = val.abs();
    let mut best_i = 0usize;
    let mut best_d = (a - E2M1_TABLE[0]).abs();
    for (i, &lvl) in E2M1_TABLE.iter().enumerate().skip(1) {
        let d = (a - lvl).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    let sign = if val < 0.0 { 8u8 } else { 0u8 };
    (best_i as u8) | sign
}

/// Independent textbook nearest-E4M3FN magnitude encoder (exhaustive search over `0x00..=0x7E`,
/// ties broken to larger code matching round-half-up).
fn spec_e4m3_encode_mag(v: f64) -> u8 {
    if v <= 0.0 || !v.is_finite() {
        return 0;
    }
    let mut best_c = 0u8;
    let mut best_d = f64::INFINITY;
    for c in 0u8..=0x7E {
        let lv = spec_e4m3_to_f64(c);
        let d = (v - lv).abs();
        if d <= best_d {
            best_d = d;
            best_c = c;
        }
    }
    best_c
}

/// Independent textbook Sylvester Hadamard matrix-vector product `H_256 * x` in `f64`:
/// `y[i] = (1 / 16) * sum_{j=0..255} (-1)^popcount(i & j) * x[j]`.
fn spec_hadamard256_matmul(x: &[f64; 256]) -> [f64; 256] {
    let mut y = [0.0_f64; 256];
    for i in 0..256usize {
        let mut acc = 0.0_f64;
        for j in 0..256usize {
            let sign = if (i & j).count_ones() & 1 == 0 {
                1.0_f64
            } else {
                -1.0_f64
            };
            acc += sign * x[j];
        }
        y[i] = acc / 16.0_f64;
    }
    y
}

fn det_val(seed: usize) -> f32 {
    let x = ((seed.wrapping_mul(2_654_435_761) ^ (seed >> 7)) & 0xFFFF) as f32;
    (x / 65536.0f32) * 2.0f32 - 1.0f32
}

fn det_e4m3_byte(seed: usize) -> u8 {
    let raw = ((seed.wrapping_mul(1_103_515_245).wrapping_add(12345)) >> 8) as u8;
    let mag = raw & 0x7F;
    let clamped = if mag >= 0x70 { mag & 0x6F } else { mag };
    (raw & 0x80) | clamped
}

fn det_ue8m0_byte(seed: usize) -> u8 {
    124u8 + (((seed.wrapping_mul(73) ^ (seed >> 3)) % 5) as u8)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Independent check of `FLASH_NEXT` (`crates/core/src/lib.rs`) & `native_engine.rs` capacities.
    assert_eq!(QSA_Q_HEADS, 24);
    assert_eq!(QSA_KV_HEADS, 2);
    assert_eq!(QSA_HEAD_DIM, 256);
    assert_eq!(QSA_Q_FULL_DIM, 512);
    assert_eq!(QSA_K_DIM, 2560);
    assert_eq!(QSA_ROPE_PAIRS * 2, 64);
    assert_eq!(OUT_N_ROWS, 2560);
    assert_eq!(OUT_K_DIM, 6144);
    assert_eq!(OUT_TOTAL_CTAS, 376);
    assert_eq!(
        12 * (K_BYTES_PER_POS + K_SCALE_PER_POS + V_BYTES_PER_POS + V_SCALE_PER_POS),
        9_648
    );

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { qsa_prep_out::kernels::load(&ctx) }?;

    // =========================================================================
    // Test 1a: `qsa_qkv_merged_tile_proj` across W = 1 (decode), W = 5 (`B5`), W = 8 (full verify)
    // =========================================================================
    let host_x: Vec<f32> = (0..QSA_VERIFY_W * QSA_K_DIM)
        .map(|i| det_val(i + 17) * 0.25)
        .collect();
    let host_wq: Vec<u8> = (0..QSA_M_Q * QSA_K_DIM)
        .map(|i| det_e4m3_byte(i + 101))
        .collect();
    let host_sq: Vec<u8> = (0..QSA_M_Q * QSA_K_GROUPS)
        .map(|i| det_ue8m0_byte(i + 203))
        .collect();
    let host_wk: Vec<u8> = (0..QSA_M_KV * QSA_K_DIM)
        .map(|i| det_e4m3_byte(i + 307))
        .collect();
    let host_sk: Vec<u8> = (0..QSA_M_KV * QSA_K_GROUPS)
        .map(|i| det_ue8m0_byte(i + 409))
        .collect();
    let host_wv: Vec<u8> = (0..QSA_M_KV * QSA_K_DIM)
        .map(|i| det_e4m3_byte(i + 521))
        .collect();
    let host_sv: Vec<u8> = (0..QSA_M_KV * QSA_K_GROUPS)
        .map(|i| det_ue8m0_byte(i + 631))
        .collect();

    let d_x = DeviceBuffer::from_host(&stream, &host_x)?;
    let d_wq = DeviceBuffer::from_host(&stream, &host_wq)?;
    let d_sq = DeviceBuffer::from_host(&stream, &host_sq)?;
    let d_wk = DeviceBuffer::from_host(&stream, &host_wk)?;
    let d_sk = DeviceBuffer::from_host(&stream, &host_sk)?;
    let d_wv = DeviceBuffer::from_host(&stream, &host_wv)?;
    let d_sv = DeviceBuffer::from_host(&stream, &host_sv)?;

    let cfg_qkv = LaunchConfig1D::new(QSA_TOTAL_TILES as u32, BLOCK_SIZE, 0);
    let prep_qkv = module.prepare_qsa_qkv_merged_tile_proj(cfg_qkv)?;

    let spec_mxfp8_dot_f64 = |w: &[u8], s: &[u8], tok: usize, row: usize| -> f64 {
        let mut tot = 0.0_f64;
        for g in 0..QSA_K_GROUPS {
            let scl = spec_ue8m0_to_f64(s[row * QSA_K_GROUPS + g]);
            for d in 0..32 {
                let k = g * 32 + d;
                let w_val = spec_e4m3_to_f64(w[row * QSA_K_DIM + k]) * scl;
                tot += w_val * (host_x[tok * QSA_K_DIM + k] as f64);
            }
        }
        tot
    };

    let mut max_err_qkv = 0.0_f64;
    for &verify_w in &[1usize, 5, 8] {
        let mut d_oq = DeviceBuffer::from_host(&stream, &vec![0.0f32; QSA_VERIFY_W * QSA_M_Q_PAD])?;
        let mut d_ok = DeviceBuffer::from_host(&stream, &vec![0.0f32; QSA_VERIFY_W * QSA_M_KV])?;
        let mut d_ov = DeviceBuffer::from_host(&stream, &vec![0.0f32; QSA_VERIFY_W * QSA_M_KV])?;

        module.qsa_qkv_merged_tile_proj(
            &stream,
            &prep_qkv,
            &d_x,
            &d_wq,
            &d_sq,
            &d_wk,
            &d_sk,
            &d_wv,
            &d_sv,
            verify_w as u32,
            &mut d_oq,
            &mut d_ok,
            &mut d_ov,
        )?;
        stream.synchronize()?;

        let got_oq = d_oq.to_host_vec(&stream)?;
        let got_ok = d_ok.to_host_vec(&stream)?;
        let got_ov = d_ov.to_host_vec(&stream)?;

        for tok in 0..verify_w {
            for h in 0..QSA_Q_HEADS {
                for &d in &[0usize, 15, 16, 255, 256, 511] {
                    let row = h * QSA_Q_FULL_DIM + d;
                    let exp = spec_mxfp8_dot_f64(&host_wq, &host_sq, tok, row);
                    let slot_row = if row < 6144 { row } else { row + 512 };
                    let got = got_oq[tok * QSA_M_Q_PAD + slot_row] as f64;
                    let err = (got - exp).abs();
                    if err > max_err_qkv {
                        max_err_qkv = err;
                    }
                    assert!(
                        err < 1e-3,
                        "qsa_qkv_merged_tile_proj Q mismatch W={verify_w} tok={tok} row={row}: got={got} exp={exp}"
                    );
                }
            }
            for row in 0..QSA_M_KV {
                let exp_k = spec_mxfp8_dot_f64(&host_wk, &host_sk, tok, row);
                let got_k = got_ok[tok * QSA_M_KV + row] as f64;
                let ek = (got_k - exp_k).abs();
                if ek > max_err_qkv {
                    max_err_qkv = ek;
                }
                assert!(ek < 1e-3, "K mismatch W={verify_w} tok={tok} row={row}: got={got_k} exp={exp_k}");
                let exp_v = spec_mxfp8_dot_f64(&host_wv, &host_sv, tok, row);
                let got_v = got_ov[tok * QSA_M_KV + row] as f64;
                let ev = (got_v - exp_v).abs();
                if ev > max_err_qkv {
                    max_err_qkv = ev;
                }
                assert!(ev < 1e-3, "V mismatch W={verify_w} tok={tok} row={row}: got={got_v} exp={exp_v}");
            }
        }
        // Inactive verify rows `verify_w..8` must remain strictly untouched (`0.0`).
        for tok in verify_w..QSA_VERIFY_W {
            for row in 0..QSA_M_KV {
                assert_eq!(got_ok[tok * QSA_M_KV + row], 0.0f32);
                assert_eq!(got_ov[tok * QSA_M_KV + row], 0.0f32);
            }
        }
    }

    // Negative launch-contract check: wrong block size rejected before kernel launch.
    assert!(
        module
            .prepare_qsa_qkv_merged_tile_proj(LaunchConfig1D::new(1, 128, 0))
            .is_err(),
        "launch contract failed to reject block size 128 != 256"
    );

    // =========================================================================
    // Test 1b: `qsa_qkv_slot_deinterleave_1d` (`writes_all_elems`, W=5 + non-aligned tail)
    // =========================================================================
    let verify_w = 5usize;
    let split_len = verify_w * QSA_M_Q;
    let host_qfull_split: Vec<f32> = (0..split_len).map(|i| det_val(i + 701)).collect();
    let d_qfull_split = DeviceBuffer::from_host(&stream, &host_qfull_split)?;
    let mut d_split_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; split_len])?;
    let cfg_split = LaunchConfig1D::new((split_len as u32).div_ceil(BLOCK_SIZE), BLOCK_SIZE, 0);
    let prep_split = module.prepare_qsa_qkv_slot_deinterleave_1d(cfg_split)?;
    module.qsa_qkv_slot_deinterleave_1d(&stream, &prep_split, &d_qfull_split, &mut d_split_out)?;
    stream.synchronize()?;
    let got_split = d_split_out.to_host_vec(&stream)?;
    for tok in 0..verify_w {
        for h in 0..QSA_Q_HEADS {
            for d in 0..QSA_HEAD_DIM {
                assert_eq!(
                    got_split[tok * QSA_M_Q + h * QSA_HEAD_DIM + d],
                    host_qfull_split[tok * QSA_M_Q + h * QSA_Q_FULL_DIM + d]
                );
                assert_eq!(
                    got_split[tok * QSA_M_Q + 6144 + h * QSA_HEAD_DIM + d],
                    host_qfull_split[tok * QSA_M_Q + h * QSA_Q_FULL_DIM + 256 + d]
                );
            }
        }
    }

    // =========================================================================
    // Test 1c: `qsa_x_e4m3_stage_n8` (`21,120 B` SMEM, incl. all-zero group & large-mag edge cases)
    // =========================================================================
    let mut host_x_edge = host_x.clone();
    // Group 0 of token 0 = all zeros; Group 1 of token 0 = large values testing saturation safety.
    for d in 0..32 {
        host_x_edge[d] = 0.0f32;
        host_x_edge[32 + d] = if d % 2 == 0 { 440.0f32 } else { -440.0f32 };
    }
    let d_x_edge = DeviceBuffer::from_host(&stream, &host_x_edge)?;
    let mut d_xe = DeviceBuffer::from_host(&stream, &vec![0u32; QSA_SH_XE_WORDS])?;
    let mut d_xs = DeviceBuffer::from_host(&stream, &vec![0u8; QSA_SH_XS_BYTES])?;
    let prep_stage = module.prepare_qsa_x_e4m3_stage_n8(LaunchConfig1D::new(1, BLOCK_SIZE, 0))?;
    module.qsa_x_e4m3_stage_n8(
        &stream,
        &prep_stage,
        &d_x_edge,
        verify_w as u32,
        &mut d_xe,
        &mut d_xs,
    )?;
    stream.synchronize()?;
    let got_xe = d_xe.to_host_vec(&stream)?;
    let got_xs = d_xs.to_host_vec(&stream)?;

    let mut max_rel_err_xe = 0.0_f64;
    for tok in 0..QSA_VERIFY_W {
        for g in 0..QSA_K_GROUPS {
            let kc = g >> 4;
            let sl = g & 15;
            let band = tok >> 2;
            let t_in = tok & 3;
            let got_sb = got_xs[(kc * 16 + sl) * QSA_VERIFY_W + tok];
            if tok < verify_w {
                let mut amax = 0.0_f64;
                for l in 0..32 {
                    amax = amax.max((host_x_edge[tok * QSA_K_DIM + g * 32 + l] as f64).abs());
                }
                let exp_sb = spec_ue8m0_scale_code(amax);
                assert_eq!(got_sb, exp_sb, "stage_n8 UE8M0 mismatch tok={tok} g={g}");
                let scale = spec_ue8m0_to_f64(exp_sb);
                for j in 0..8 {
                    let dst = ((((kc * 8 + j) * 2 + band) * 16 + sl) * 4) + t_in;
                    let w4 = got_xe[dst];
                    for b in 0..4 {
                        let code = ((w4 >> (b * 8)) & 0xFF) as u8;
                        assert_ne!(code & 0x7F, 0x7F, "NaN E4M3 code emitted!");
                        let recon = spec_e4m3_to_f64(code) * scale;
                        let orig = host_x_edge[tok * QSA_K_DIM + g * 32 + j * 4 + b] as f64;
                        let tol = 0.08 * orig.abs().max(scale * 0.0625) + 1e-6;
                        assert!(
                            (recon - orig).abs() <= tol,
                            "stage_n8 E4M3 dequant error tok={tok} g={g} j={j} b={b}: recon={recon} orig={orig}"
                        );
                        if orig.abs() > 1e-3 {
                            max_rel_err_xe = max_rel_err_xe.max((recon - orig).abs() / orig.abs());
                        }
                    }
                }
            } else {
                assert_eq!(got_sb, 127u8, "inactive pad scale must be unit 0x7F");
                for j in 0..8 {
                    let dst = ((((kc * 8 + j) * 2 + band) * 16 + sl) * 4) + t_in;
                    assert_eq!(got_xe[dst], 0u32, "inactive pad E4M3 word must be 0");
                }
            }
        }
    }

    // =========================================================================
    // Test 2: `qsa_qk_rmsnorm_neox_rope_swizzle` vs independent `f64` RMSNorm +
    //         NeoX RoPE (theta=1e7, pos=47K) + direct `(-1)^popcount(i & j) / 16` H256
    // =========================================================================
    let mut host_qfull_prep: Vec<f32> = (0..QSA_VERIFY_W * QSA_M_Q)
        .map(|i| det_val(i + 911) * 1.5)
        .collect();
    // Edge case: head 0 of tok 0 is all zeros (verifies eps = 1e-6 division safety).
    for d in 0..QSA_HEAD_DIM {
        host_qfull_prep[d] = 0.0f32;
    }
    let host_qnorm: Vec<f32> = (0..QSA_HEAD_DIM).map(|i| det_val(i + 1013) * 0.2).collect();
    let mut host_cos = vec![0.0f32; QSA_VERIFY_W * QSA_ROPE_PAIRS];
    let mut host_sin = vec![0.0f32; QSA_VERIFY_W * QSA_ROPE_PAIRS];
    let theta_base = 10_000_000.0_f64;
    for tok in 0..QSA_VERIFY_W {
        let pos = (47_000 + tok) as f64;
        for i in 0..QSA_ROPE_PAIRS {
            let inv_freq = theta_base.powf(-((2 * i) as f64) / 64.0_f64);
            let ang = pos * inv_freq;
            host_cos[tok * QSA_ROPE_PAIRS + i] = ang.cos() as f32;
            host_sin[tok * QSA_ROPE_PAIRS + i] = ang.sin() as f32;
        }
    }

    let d_qfull_prep = DeviceBuffer::from_host(&stream, &host_qfull_prep)?;
    let d_qnorm = DeviceBuffer::from_host(&stream, &host_qnorm)?;
    let d_cos = DeviceBuffer::from_host(&stream, &host_cos)?;
    let d_sin = DeviceBuffer::from_host(&stream, &host_sin)?;
    let mut d_qout = DeviceBuffer::from_host(
        &stream,
        &vec![0.0f32; QSA_VERIFY_W * QSA_Q_HEADS * QSA_HEAD_DIM],
    )?;
    let mut d_qswz = DeviceBuffer::from_host(
        &stream,
        &vec![0.0f32; QSA_VERIFY_W * QSA_Q_HEADS * QSA_HEAD_DIM],
    )?;

    let cfg_prep = LaunchConfig1D::new((verify_w * QSA_Q_HEADS) as u32, BLOCK_SIZE, 0);
    let prep_rope = module.prepare_qsa_qk_rmsnorm_neox_rope_swizzle(cfg_prep)?;
    module.qsa_qk_rmsnorm_neox_rope_swizzle(
        &stream,
        &prep_rope,
        &d_qfull_prep,
        &d_qnorm,
        &d_cos,
        &d_sin,
        verify_w as u32,
        &mut d_qout,
        &mut d_qswz,
    )?;
    stream.synchronize()?;

    let got_qout = d_qout.to_host_vec(&stream)?;
    let got_qswz = d_qswz.to_host_vec(&stream)?;
    let mut max_err_rope = 0.0_f64;
    for tok in 0..verify_w {
        for h in 0..QSA_Q_HEADS {
            let mut vec256 = [0.0_f64; 256];
            let mut ss = 0.0_f64;
            for d in 0..256 {
                let x = host_qfull_prep[tok * QSA_M_Q + h * QSA_Q_FULL_DIM + d] as f64;
                ss += x * x;
                vec256[d] = x;
            }
            let sc = 1.0_f64 / (ss / 256.0_f64 + 1e-6_f64).sqrt();
            for d in 0..256 {
                vec256[d] = vec256[d] * sc * ((host_qnorm[d] as f64) + 1.0_f64);
            }
            for i in 0..QSA_ROPE_PAIRS {
                let c2 = host_cos[tok * QSA_ROPE_PAIRS + i] as f64;
                let s2 = host_sin[tok * QSA_ROPE_PAIRS + i] as f64;
                let u = vec256[i];
                let v = vec256[i + 32];
                vec256[i] = u * c2 - v * s2;
                vec256[i + 32] = v * c2 + u * s2;
            }
            // Independent O(N^2) Sylvester Hadamard matrix-vector multiply!
            let expected = spec_hadamard256_matmul(&vec256);

            let bx = tok * QSA_Q_HEADS + h;
            for d in 0..256 {
                let err = (got_qout[bx * 256 + d] as f64 - expected[d]).abs();
                if err > max_err_rope {
                    max_err_rope = err;
                }
                assert!(
                    err < 1e-4,
                    "qsa_qk_rmsnorm_neox_rope_swizzle mismatch tok={tok} h={h} d={d}: got={} exp={}",
                    got_qout[bx * 256 + d],
                    expected[d]
                );
                let q_r = d & 7;
                let q_l = d >> 3;
                let q_hi = q_l >> 2;
                let q_lo = q_l & 3;
                let swz_slot = q_r * 32 + ((q_hi ^ q_r) << 2) + q_lo;
                let swz_err = (got_qswz[bx * 256 + swz_slot] as f64 - expected[d]).abs();
                assert!(swz_err < 1e-4, "XOR-swizzled QSM_SWZ cell mismatch tok={tok} h={h} d={d}");
            }
        }
    }

    // =========================================================================
    // Test 3: `qsa_k8v4_quant_paged_pack` vs independent `f64` H256 + OCP K8/V4 spec
    // =========================================================================
    let max_pages = 16usize;
    let pool_pages = 8usize;
    let si = 2usize;
    let logical_pos = 3usize * KV_PAGE_SIZE + 137;
    let mut host_pagetbl = vec![0u32; 4 * max_pages];
    let target_ppage = 5usize;
    host_pagetbl[si * max_pages + 3] = target_ppage as u32;
    let expected_write_pos = target_ppage * KV_PAGE_SIZE + 137;

    let host_kstage: Vec<f32> = (0..QSA_M_KV).map(|i| det_val(i + 1301) * 3.0).collect();
    let host_vstage: Vec<f32> = (0..QSA_M_KV).map(|i| det_val(i + 1409) * 2.5).collect();

    let d_kstage = DeviceBuffer::from_host(&stream, &host_kstage)?;
    let d_vstage = DeviceBuffer::from_host(&stream, &host_vstage)?;
    let d_pagetbl = DeviceBuffer::from_host(&stream, &host_pagetbl)?;
    let mut d_kc =
        DeviceBuffer::from_host(&stream, &vec![0u8; pool_pages * KV_PAGE_SIZE * K_BYTES_PER_POS])?;
    let mut d_ks =
        DeviceBuffer::from_host(&stream, &vec![0u8; pool_pages * KV_PAGE_SIZE * K_SCALE_PER_POS])?;
    let mut d_vc =
        DeviceBuffer::from_host(&stream, &vec![0u8; pool_pages * KV_PAGE_SIZE * V_BYTES_PER_POS])?;
    let mut d_vs =
        DeviceBuffer::from_host(&stream, &vec![0u8; pool_pages * KV_PAGE_SIZE * V_SCALE_PER_POS])?;
    let mut d_cta_kc = DeviceBuffer::from_host(&stream, &vec![0u32; QSA_KV_HEADS * 64])?;
    let mut d_cta_ks = DeviceBuffer::from_host(&stream, &vec![0u32; QSA_KV_HEADS * 2])?;
    let mut d_cta_vc = DeviceBuffer::from_host(&stream, &vec![0u32; QSA_KV_HEADS * 32])?;
    let mut d_cta_vs = DeviceBuffer::from_host(&stream, &vec![0u32; QSA_KV_HEADS * 16])?;

    let cfg_kvpack = LaunchConfig1D::new(QSA_KV_HEADS as u32, BLOCK_SIZE, 0);
    let prep_k8 = module.prepare_qsa_k8_quant_paged_pack(cfg_kvpack)?;
    let prep_v4 = module.prepare_qsa_v4_quant_paged_pack(cfg_kvpack)?;
    module.qsa_k8_quant_paged_pack(
        &stream,
        &prep_k8,
        &d_kstage,
        &d_pagetbl,
        si as u32,
        logical_pos as u32,
        max_pages as u32,
        pool_pages as u32,
        &mut d_kc,
        &mut d_ks,
        &mut d_cta_kc,
        &mut d_cta_ks,
    )?;
    module.qsa_v4_quant_paged_pack(
        &stream,
        &prep_v4,
        &d_vstage,
        &d_pagetbl,
        si as u32,
        logical_pos as u32,
        max_pages as u32,
        pool_pages as u32,
        &mut d_vc,
        &mut d_vs,
        &mut d_cta_vc,
        &mut d_cta_vs,
    )?;
    stream.synchronize()?;

    let got_kc = d_kc.to_host_vec(&stream)?;
    let got_ks = d_ks.to_host_vec(&stream)?;
    let got_vc = d_vc.to_host_vec(&stream)?;
    let got_vs = d_vs.to_host_vec(&stream)?;
    let got_cta_kc = d_cta_kc.to_host_vec(&stream)?;
    let got_cta_ks = d_cta_ks.to_host_vec(&stream)?;
    let got_cta_vc = d_cta_vc.to_host_vec(&stream)?;
    let got_cta_vs = d_cta_vs.to_host_vec(&stream)?;

    for h in 0..QSA_KV_HEADS {
        // Independent f64 K8 reference
        let mut kin = [0.0_f64; 256];
        for d in 0..256 {
            kin[d] = host_kstage[h * 256 + d] as f64;
        }
        let krot = spec_hadamard256_matmul(&kin);
        for grp in 0..2 {
            let mut mx = 0.0_f64;
            for d in 0..128 {
                mx = mx.max(krot[grp * 128 + d].abs());
            }
            let exp_sc = spec_ue8m0_scale_code(mx);
            let scale = spec_ue8m0_to_f64(exp_sc);
            assert_eq!(got_ks[expected_write_pos * K_SCALE_PER_POS + h * 2 + grp], exp_sc);
            assert_eq!(got_cta_ks[h * 2 + grp], exp_sc as u32);
            for d in 0..128 {
                let full_d = grp * 128 + d;
                let got_b = got_kc[expected_write_pos * K_BYTES_PER_POS + h * 256 + full_d];
                let cta_w = got_cta_kc[h * 64 + (full_d / 4)];
                let cta_b = ((cta_w >> ((full_d % 4) * 8)) & 0xFF) as u8;
                assert_eq!(cta_b, got_b, "paged vs CTA SMEM K8 byte mismatch");
                let recon = spec_e4m3_to_f64(got_b) * scale;
                let orig = krot[full_d];
                let tol = 0.08 * orig.abs().max(scale * 0.0625) + 1e-4;
                assert!(
                    (recon - orig).abs() <= tol,
                    "K8 reconstruction mismatch h={h} d={full_d}: recon={recon} orig={orig}"
                );
            }
        }

        // Independent f64 V4 reference
        let mut vin = [0.0_f64; 256];
        for d in 0..256 {
            vin[d] = host_vstage[h * 256 + d] as f64;
        }
        let vrot = spec_hadamard256_matmul(&vin);
        for g in 0..16 {
            let mut mx = 0.0_f64;
            for d in 0..16 {
                mx = mx.max(vrot[g * 16 + d].abs());
            }
            let sd = if mx == 0.0 { 0.5 } else { mx / 6.0 };
            let exp_sb = spec_e4m3_encode_mag(sd);
            let sf = spec_e4m3_to_f64(exp_sb);
            assert_eq!(got_vs[expected_write_pos * V_SCALE_PER_POS + h * 16 + g], exp_sb);
            assert_eq!(got_cta_vs[h * 16 + g], exp_sb as u32);
            for j in 0..8 {
                let d0 = g * 16 + 2 * j;
                let exp_lo = spec_e2m1_encode(vrot[d0] / sf);
                let exp_hi = spec_e2m1_encode(vrot[d0 + 1] / sf);
                let got_byte = got_vc[expected_write_pos * V_BYTES_PER_POS + h * 128 + g * 8 + j];
                let lane = g * 2 + (j / 4);
                let cta_w = got_cta_vc[h * 32 + lane];
                let cta_byte = ((cta_w >> ((j % 4) * 8)) & 0xFF) as u8;
                assert_eq!(cta_byte, got_byte, "paged vs CTA SMEM V4 byte mismatch");
                let recon0 = spec_e2m1_decode(got_byte & 0xF) * sf;
                let recon1 = spec_e2m1_decode((got_byte >> 4) & 0xF) * sf;
                let exp0 = spec_e2m1_decode(exp_lo) * sf;
                let exp1 = spec_e2m1_decode(exp_hi) * sf;
                assert!(
                    (recon0 - exp0).abs() < 1e-4 && (recon1 - exp1).abs() < 1e-4,
                    "V4 mismatch h={h} g={g} j={j}: got=({recon0},{recon1}) exp=({exp0},{exp1})"
                );
            }
        }
    }

    // =========================================================================
    // Test 4a + 4b (Chained End-to-End!): `out_proj_verify8_512_stage_dot` (376 CTAs)
    //   -> `out_proj_pair_half_reduce_epilogue` (188 CTAs), W = 1, 5 (`B5`), 8
    // =========================================================================
    let host_op_x: Vec<f32> = (0..QSA_VERIFY_W * OUT_K_DIM)
        .map(|i| det_val(i + 1709) * 0.25)
        .collect();
    let host_op_w: Vec<u8> = (0..OUT_N_ROWS * OUT_K_DIM)
        .map(|i| det_e4m3_byte(i + 1811))
        .collect();
    let host_op_s: Vec<u8> = (0..OUT_N_ROWS * OUT_K_GROUPS)
        .map(|i| det_ue8m0_byte(i + 1907))
        .collect();

    let d_op_x = DeviceBuffer::from_host(&stream, &host_op_x)?;
    let d_op_w = DeviceBuffer::from_host(&stream, &host_op_w)?;
    let d_op_s = DeviceBuffer::from_host(&stream, &host_op_s)?;
    let prep_op_stage = module
        .prepare_out_proj_verify8_512_stage_dot(LaunchConfig1D::new(OUT_TOTAL_CTAS as u32, BLOCK_SIZE, 0))?;
    let prep_op_ep = module
        .prepare_out_proj_pair_half_reduce_epilogue(LaunchConfig1D::new(OUT_HALF_CTAS as u32, BLOCK_SIZE, 0))?;

    let mut max_err_op = 0.0_f64;
    for &w_cur in &[1usize, 5, 8] {
        let mut d_op_part =
            DeviceBuffer::from_host(&stream, &vec![0.0f32; OUT_TOTAL_CTAS * OUT_CTA_SLOTS])?;
        let mut d_op_out =
            DeviceBuffer::from_host(&stream, &vec![99.0f32; OUT_HALF_CTAS * OUT_CTA_SLOTS])?;

        module.out_proj_verify8_512_stage_dot(
            &stream,
            &prep_op_stage,
            &d_op_x,
            &d_op_w,
            &d_op_s,
            w_cur as u32,
            &mut d_op_part,
        )?;
        module.out_proj_pair_half_reduce_epilogue(
            &stream,
            &prep_op_ep,
            &d_op_part,
            w_cur as u32,
            &mut d_op_out,
        )?;
        stream.synchronize()?;

        let got_op_out = d_op_out.to_host_vec(&stream)?;
        for tok in 0..w_cur {
            for lx in 0..OUT_HALF_CTAS {
                let r_s = (lx * OUT_N_ROWS) / OUT_HALF_CTAS;
                let r_e = ((lx + 1) * OUT_N_ROWS) / OUT_HALF_CTAS;
                let n_rows = r_e - r_s;
                for &r_loc in &[0usize, n_rows - 1] {
                    let r = r_s + r_loc;
                    let mut exp = 0.0_f64;
                    for g in 0..OUT_K_GROUPS {
                        let scl = spec_ue8m0_to_f64(host_op_s[r * OUT_K_GROUPS + g]);
                        for d in 0..32 {
                            let k = g * 32 + d;
                            exp += spec_e4m3_to_f64(host_op_w[r * OUT_K_DIM + k])
                                * scl
                                * (host_op_x[tok * OUT_K_DIM + k] as f64);
                        }
                    }
                    let got = got_op_out[lx * OUT_CTA_SLOTS + tok * 16 + r_loc] as f64;
                    let err = (got - exp).abs();
                    if err > max_err_op {
                        max_err_op = err;
                    }
                    assert!(
                        err < 2e-3,
                        "out_proj mismatch W={w_cur} tok={tok} lx={lx} r={r}: got={got} exp={exp}"
                    );
                }
                for r_loc in n_rows..16 {
                    assert_eq!(got_op_out[lx * OUT_CTA_SLOTS + tok * 16 + r_loc], 0.0f32);
                }
            }
        }
        for tok in w_cur..QSA_VERIFY_W {
            for lx in 0..OUT_HALF_CTAS {
                for r_loc in 0..16 {
                    assert_eq!(got_op_out[lx * OUT_CTA_SLOTS + tok * 16 + r_loc], 0.0f32);
                }
            }
        }
    }

    // Explicit NaN / INF clamp + pad-row zeroing check on epilogue.
    let mut nan_part = vec![1.5f32; OUT_TOTAL_CTAS * OUT_CTA_SLOTS];
    nan_part[3 * OUT_CTA_SLOTS + 5] = f32::NAN;
    nan_part[OUT_HALF_CTA_SLOTS + 70 * OUT_CTA_SLOTS + 4] = f32::INFINITY;
    let d_nan_part = DeviceBuffer::from_host(&stream, &nan_part)?;
    let mut d_nan_out =
        DeviceBuffer::from_host(&stream, &vec![7.0f32; OUT_HALF_CTAS * OUT_CTA_SLOTS])?;
    module.out_proj_pair_half_reduce_epilogue(
        &stream,
        &prep_op_ep,
        &d_nan_part,
        2u32,
        &mut d_nan_out,
    )?;
    stream.synchronize()?;
    let got_nan = d_nan_out.to_host_vec(&stream)?;
    assert_eq!(got_nan[3 * OUT_CTA_SLOTS + 5], 0.0f32);
    assert_eq!(got_nan[70 * OUT_CTA_SLOTS + 4], 0.0f32);
    assert_eq!(got_nan[7], 3.0f32);
    assert_eq!(got_nan[2 * 16 + 7], 0.0f32);

    // =========================================================================
    // Test 5: `qsa_tree2_rope_mask_kv_reloc` (Wave-6 Tree-2 pos0+delta RoPE,
    //         causal ancestor mask, and alias-free ascending in-place KV reloc
    //         across ALL 8 reachable Tree-2 branches + negative contract checks)
    // =========================================================================
    const TREE2_EXPECTED_DELTAS: [usize; 8] = [0, 1, 2, 3, 1, 2, 1, 2];
    const TREE2_EXPECTED_PARENTS: [usize; 8] = [0, 0, 1, 2, 0, 4, 0, 1];
    let tree2_pos0 = 128usize;
    let rope_tbl_positions = tree2_pos0 + 8;
    let mut tree2_cos = vec![0.0f32; rope_tbl_positions * QSA_ROPE_PAIRS];
    let mut tree2_sin = vec![0.0f32; rope_tbl_positions * QSA_ROPE_PAIRS];
    for pos in 0..rope_tbl_positions {
        for i in 0..QSA_ROPE_PAIRS {
            let inv_freq = theta_base.powf(-((2 * i) as f64) / 64.0_f64);
            let ang = (pos as f64) * inv_freq;
            tree2_cos[pos * QSA_ROPE_PAIRS + i] = ang.cos() as f32;
            tree2_sin[pos * QSA_ROPE_PAIRS + i] = ang.sin() as f32;
        }
    }
    let tree2_kv_in: Vec<f32> = (0..(TREE2_NODES * QSA_M_KV))
        .map(|i| det_val(i + 2311) * 1.25)
        .collect();
    let tree2_scores: Vec<f32> = (0..64).map(|i| det_val(i + 2503) * 4.0).collect();

    let d_t2_kvin = DeviceBuffer::from_host(&stream, &tree2_kv_in)?;
    let d_t2_cos = DeviceBuffer::from_host(&stream, &tree2_cos)?;
    let d_t2_sin = DeviceBuffer::from_host(&stream, &tree2_sin)?;
    let d_t2_scores = DeviceBuffer::from_host(&stream, &tree2_scores)?;
    let prep_t2 =
        module.prepare_qsa_tree2_rope_mask_kv_reloc(LaunchConfig1D::new(QSA_KV_HEADS as u32, BLOCK_SIZE, 0))?;

    // Every reachable Tree-2 winning branch `(depth, [win_row[0..=3]])`:
    let reachable_branches: &[(u32, [u32; 4])] = &[
        (0, [0, 1, 2, 3]),
        (1, [0, 1, 2, 3]),
        (1, [0, 4, 2, 3]),
        (1, [0, 6, 2, 3]),
        (2, [0, 1, 2, 3]),
        (2, [0, 1, 7, 3]),
        (2, [0, 4, 5, 3]),
        (3, [0, 1, 2, 3]),
    ];

    // Independent textbook ancestor table built directly from `TREE2_EXPECTED_PARENTS`.
    let mut ref_anc = [[0u32; TREE2_NODES]; TREE2_NODES];
    for r in 0..TREE2_NODES {
        let mut cur = r;
        loop {
            ref_anc[r][cur] = 1;
            if cur == 0 {
                break;
            }
            cur = TREE2_EXPECTED_PARENTS[cur];
        }
    }

    let mut max_err_t2_rope = 0.0_f64;
    let total_kv_slots = (tree2_pos0 + TREE2_NODES) * QSA_M_KV;
    let base_kv_slots: Vec<f32> = (0..total_kv_slots)
        .map(|i| det_val(i + 2713) * 2.0)
        .collect();

    for &(depth, win_path) in reachable_branches {
        let d_win = DeviceBuffer::from_host(&stream, &win_path)?;
        let mut d_t2_rope = DeviceBuffer::from_host(&stream, &vec![0.0f32; TREE2_NODES * QSA_M_KV])?;
        let mut d_t2_bits = DeviceBuffer::from_host(&stream, &vec![99u32; 64])?;
        let mut d_t2_mscores = DeviceBuffer::from_host(&stream, &vec![0.0f32; 64])?;
        let mut d_t2_slots = DeviceBuffer::from_host(&stream, &base_kv_slots)?;

        module.qsa_tree2_rope_mask_kv_reloc(
            &stream,
            &prep_t2,
            &d_t2_kvin,
            &d_t2_cos,
            &d_t2_sin,
            &d_t2_scores,
            &d_win,
            tree2_pos0 as u32,
            depth,
            TREE2_CANONICAL_MASK,
            TREE2_CANONICAL_DELTAS,
            &mut d_t2_rope,
            &mut d_t2_bits,
            &mut d_t2_mscores,
            &mut d_t2_slots,
        )?;
        stream.synchronize()?;

        let got_rope = d_t2_rope.to_host_vec(&stream)?;
        let got_bits = d_t2_bits.to_host_vec(&stream)?;
        let got_mscores = d_t2_mscores.to_host_vec(&stream)?;
        let got_slots = d_t2_slots.to_host_vec(&stream)?;

        // 1. Check `pos0 + pos_delta(r)` NeoX RoPE against independent `f64` oracle.
        for r in 0..TREE2_NODES {
            let rope_pos = tree2_pos0 + TREE2_EXPECTED_DELTAS[r];
            for h in 0..QSA_KV_HEADS {
                let base = r * QSA_M_KV + h * QSA_HEAD_DIM;
                for i in 0..QSA_ROPE_PAIRS {
                    let c2 = tree2_cos[rope_pos * QSA_ROPE_PAIRS + i] as f64;
                    let s2 = tree2_sin[rope_pos * QSA_ROPE_PAIRS + i] as f64;
                    let u = tree2_kv_in[base + i] as f64;
                    let v = tree2_kv_in[base + i + 32] as f64;
                    let exp_u = u * c2 - v * s2;
                    let exp_v = v * c2 + u * s2;
                    let eu = (got_rope[base + i] as f64 - exp_u).abs();
                    let ev = (got_rope[base + i + 32] as f64 - exp_v).abs();
                    max_err_t2_rope = max_err_t2_rope.max(eu).max(ev);
                    assert!(eu < 1e-5 && ev < 1e-5, "Tree-2 RoPE mismatch r={r} h={h} i={i}");
                }
                for d in 64..QSA_HEAD_DIM {
                    assert_eq!(got_rope[base + d], tree2_kv_in[base + d]);
                }
            }
        }

        // 2. Check causal ancestor bitmask & masked scores against parent-walk oracle.
        for q_node in 0..TREE2_NODES {
            for k_slot in 0..TREE2_NODES {
                let idx = q_node * TREE2_NODES + k_slot;
                let exp_bit = ref_anc[q_node][k_slot];
                assert_eq!(got_bits[idx], exp_bit, "Tree-2 causal bit mismatch ({q_node},{k_slot})");
                let exp_score = if exp_bit != 0 {
                    tree2_scores[idx]
                } else {
                    -1.0e30f32
                };
                assert_eq!(got_mscores[idx], exp_score);
            }
        }

        // 3. Check zero-temp-buffer ascending in-place relocation equals out-of-place reference copy!
        let mut ref_slots = base_kv_slots.clone();
        for d in 1..=(depth as usize) {
            let src_row = win_path[d] as usize;
            assert!(src_row >= d && src_row < TREE2_NODES);
            let src_off = (tree2_pos0 + src_row) * QSA_M_KV;
            let dst_off = (tree2_pos0 + d) * QSA_M_KV;
            for ch in 0..QSA_M_KV {
                // Out-of-place read from immutable `base_kv_slots`!
                ref_slots[dst_off + ch] = base_kv_slots[src_off + ch];
            }
        }
        assert_eq!(
            got_slots, ref_slots,
            "Tree-2 ascending in-place KV relocation diverged from out-of-place reference (depth={depth}, win={win_path:?})"
        );
    }

    // Negative launch-contract checks on `qsa_tree2_rope_mask_kv_reloc`.
    let d_win_ok = DeviceBuffer::from_host(&stream, &[0u32, 1, 2, 3])?;
    let mut d_t2_rope = DeviceBuffer::from_host(&stream, &vec![0.0f32; TREE2_NODES * QSA_M_KV])?;
    let mut d_t2_bits = DeviceBuffer::from_host(&stream, &vec![0u32; 64])?;
    let mut d_t2_mscores = DeviceBuffer::from_host(&stream, &vec![0.0f32; 64])?;
    let mut d_t2_slots = DeviceBuffer::from_host(&stream, &base_kv_slots)?;
    assert!(
        module
            .qsa_tree2_rope_mask_kv_reloc(
                &stream,
                &prep_t2,
                &d_t2_kvin,
                &d_t2_cos,
                &d_t2_sin,
                &d_t2_scores,
                &d_win_ok,
                tree2_pos0 as u32,
                4,
                TREE2_CANONICAL_MASK,
                TREE2_CANONICAL_DELTAS,
                &mut d_t2_rope,
                &mut d_t2_bits,
                &mut d_t2_mscores,
                &mut d_t2_slots,
            )
            .is_err(),
        "qsa_tree2_rope_mask_kv_reloc must reject depth > 3"
    );
    assert!(
        module
            .qsa_tree2_rope_mask_kv_reloc(
                &stream,
                &prep_t2,
                &d_t2_kvin,
                &d_t2_cos,
                &d_t2_sin,
                &d_t2_scores,
                &d_win_ok,
                TREE2_MAX_POS0 + 1,
                3,
                TREE2_CANONICAL_MASK,
                TREE2_CANONICAL_DELTAS,
                &mut d_t2_rope,
                &mut d_t2_bits,
                &mut d_t2_mscores,
                &mut d_t2_slots,
            )
            .is_err(),
        "qsa_tree2_rope_mask_kv_reloc must reject pos0 > TREE2_MAX_POS0"
    );

    println!("PASS prove_qsa_prep_out (9 Lean-verified SM120 kernels vs independent f64 FLASH_NEXT oracle):");
    println!(
        "  1. qsa_qkv_merged_tile_proj:         832 CTAs (24x512 Q + 2x256 K + 2x256 V, W=1/5/8), max_err={max_err_qkv:.2e}, neg-contract OK"
    );
    println!(
        "  2. qsa_qkv_slot_deinterleave_1d:     {split_len} elems (writes_all_elems, exact match)"
    );
    println!(
        "  3. qsa_x_e4m3_stage_n8:              SH_XE[5120]+SH_XS[640]=21,120 B (W=5/8 + zero/440 edge), max_rel_err={max_rel_err_xe:.2e}"
    );
    println!(
        "  4. qsa_qk_rmsnorm_neox_rope_swizzle: {} CTAs @ pos=47K (RMSNorm+NeoX RoPE+H256+XOR swizzle vs O(N^2) H256), max_err={max_err_rope:.2e}",
        verify_w * QSA_Q_HEADS
    );
    println!(
        "  5. qsa_k8_quant_paged_pack:          2 KV heads -> ppage={target_ppage} slot={expected_write_pos} (paged & CTA SMEM vs f64 OCP K8)"
    );
    println!(
        "  6. qsa_v4_quant_paged_pack:          2 KV heads -> ppage={target_ppage} slot={expected_write_pos} (paged & CTA SMEM vs f64 OCP V4)"
    );
    println!(
        "  7+8. out_proj_verify8_512_stage_dot (376 CTAs) -> out_proj_pair_half_reduce_epilogue (188 CTAs): N=2560 K=6144 W=1/5/8, max_err={max_err_op:.2e}, NaN/INF+pad OK"
    );
    println!(
        "  9. qsa_tree2_rope_mask_kv_reloc:     Tree-2 8-node pos0+delta RoPE + causal mask + 8 reachable in-place KV relocs, rope_err={max_err_t2_rope:.2e}, neg-contract OK"
    );
    Ok(())
}
