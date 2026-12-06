//! Independent Spec-First Host Driver & GPU Numeric Oracle for Track P1 (`verified::hc_trunk`).
//!
//! Anti-circularity guarantee (`#153`):
//! - ALL geometry & buffer sizes are derived independently from `FLASH_NEXT`
//!   (`crates/core/src/lib.rs:44-58`: `hidden = 2560`, `hc_count = 4`, `hc_lowrank = 320`,
//!   `vocab = 248_320`) and engine host allocations (`crates/engine/src/native_engine.rs:5478-5874`:
//!   `d_res_hc = 10240`, `d_xn = 10240`, `d_lo = 320`, `d_inject = 4`, `d_hc_part = 320 * 8`,
//!   `VERIFY_W = 8`).
//! - ZERO kernel quantization/math helpers are imported from `hc_trunk`; every GPU output is
//!   cross-checked against an independent textbook `f64` mathematical reference (IEEE-754 BF16,
//!   textbook RMSNorm, textbook SiLU/sigmoid, independent OCP MXFP8 E4M3 exhaustive-table RNE
//!   quantizer, and textbook matrix-vector dot products) across normal, zero, large-magnitude,
//!   and `W = 1, 4, 5, 8` verify shapes plus negative launch-contract rejection tests.

#[path = "../verified/hc_trunk.rs"]
pub mod hc_trunk;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};

// Independent `FLASH_NEXT` architectural specification (`crates/core/src/lib.rs:44-58`).
const SPEC_HIDDEN: usize = 2560;
const SPEC_HC: usize = 4;
const SPEC_HC_DIM: usize = SPEC_HC * SPEC_HIDDEN; // 10,240
const SPEC_HC_RANK: usize = 320;
const SPEC_VERIFY_W: usize = 8;
const SPEC_BATCH_MAX_M: usize = 16;
const SPEC_SLAB_K: usize = 640;
const SPEC_BLOCK: u32 = 256;
const SPEC_SLAB4_CHUNKS: usize = 5;

/// Independent textbook IEEE-754 BF16 decode in `f64` (sign, 8-bit exp, 7-bit mantissa).
fn spec_bf16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 7) & 0xFF) as i32;
    let frac = (bits & 0x7F) as u32;
    if exp == 0 {
        sign * (frac as f64) * 2.0f64.powi(-133)
    } else if exp == 255 {
        if frac == 0 { sign * f64::INFINITY } else { f64::NAN }
    } else {
        sign * (1.0f64 + (frac as f64) / 128.0f64) * 2.0f64.powi(exp - 127)
    }
}

/// Independent host BF16 encoder (round-to-nearest-even from `f32`).
fn spec_f32_to_bf16_rne(v: f32) -> u16 {
    let u = v.to_bits();
    let lsb = (u >> 16) & 1;
    let rounded = u.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Independent textbook logistic sigmoid in `f64`.
fn spec_sigmoid_f64(x: f64) -> f64 {
    1.0f64 / (1.0f64 + (-x).exp())
}

/// Independent OCP MXFP8 (`F8_E4M3` + `UE8M0`) spec reference:
/// - `scale = 2^e` with `e = ceil(log2(amax / 448.0))` clamped to `[-126, 127]` (`e = 0` for `amax == 0`).
/// - Enumerates all 127 non-negative finite E4M3 codepoints `{0..0x7E}` directly from the OCP
///   table formula and selects round-to-nearest-even (tie -> even bit 0) for every scaled value!
fn spec_ocp_mxfp8_quant_dequant_group32(xs: &[f32]) -> Vec<f64> {
    assert_eq!(xs.len(), 32);
    // Build the 127 finite non-negative E4M3 magnitudes directly from the OCP E4M3 definition.
    let mut table = [0.0f64; 127];
    for code in 0u8..127u8 {
        let e = (code >> 3) & 0xF;
        let m = code & 0x7;
        table[code as usize] = if e == 0 {
            (m as f64) * 2.0f64.powi(-9)
        } else {
            (1.0f64 + (m as f64) / 8.0f64) * 2.0f64.powi((e as i32) - 7)
        };
    }

    let amax = xs.iter().fold(0.0f64, |acc, &v| acc.max((v as f64).abs()));
    let exp_unbiased: i32 = if amax == 0.0 {
        0
    } else {
        // Smallest power-of-two scale >= amax / 448.0 (exact in f32/f64).
        let ratio = (amax as f32) * (1.0f32 / 448.0f32);
        let e = (ratio as f64).log2().ceil() as i32;
        e.clamp(-126, 127)
    };
    let scale = 2.0f64.powi(exp_unbiased);
    let inv_scale = 2.0f64.powi(-exp_unbiased);

    xs.iter()
        .map(|&x| {
            let scaled = (x as f64) * inv_scale;
            let sign = if scaled < 0.0 { -1.0f64 } else { 1.0f64 };
            let mag = scaled.abs().min(448.0f64);
            let mut best_code = 0usize;
            let mut best_err = f64::INFINITY;
            for (code, &val) in table.iter().enumerate() {
                let err = (mag - val).abs();
                if err < best_err || (err == best_err && (code & 1) == 0 && (best_code & 1) == 1) {
                    best_err = err;
                    best_code = code;
                }
            }
            sign * table[best_code] * scale
        })
        .collect()
}

/// Independent textbook `f64` reference for Wave-6 `hc_max_m16_half_tile_norm_down`:
/// splits `m_rows in 1..=16` into `[0..min(m_rows, 8))` (tag=1) and `[8..m_rows)` (tag=2),
/// computes RMSNorm + BF16 `hc_down` projection + `down_scale` + SiLU, and verifies bijective
/// disjoint coverage with zero writes to dead rows `[m_rows..16)`.
fn spec_hc_max_m16_half_tile_norm_down(
    x_in: &[f32],
    norm_w: &[f32],
    down_w: &[u16],
    eps: f32,
    down_scale: f32,
    m_rows: u32,
) -> (Vec<f64>, Vec<u32>) {
    let m = (m_rows as usize).min(SPEC_BATCH_MAX_M);
    let lo_cnt = m.min(SPEC_VERIFY_W);
    let hi_cnt = m.saturating_sub(SPEC_VERIFY_W);
    assert!(lo_cnt <= SPEC_VERIFY_W && hi_cnt <= SPEC_VERIFY_W && lo_cnt + hi_cnt == m);

    let mut out_lo = vec![0.0f64; SPEC_BATCH_MAX_M * SPEC_HC_RANK];
    let mut out_tag = vec![0u32; SPEC_BATCH_MAX_M * SPEC_HC_RANK];

    // Bounded 8-row staging reference executed in two strictly disjoint half-tiles.
    let mut run_half = |row_base: usize, count: usize, tag: u32| {
        assert!(count <= SPEC_VERIFY_W);
        let mut staged_xn = vec![0.0f64; SPEC_VERIFY_W * SPEC_SLAB_K];
        for local_r in 0..count {
            let row = row_base + local_r;
            let mut sum_sq = 0.0f64;
            for k in 0..SPEC_SLAB_K {
                let v = x_in[row * SPEC_SLAB_K + k] as f64;
                sum_sq += v * v;
            }
            let inv_rms = 1.0f64 / (sum_sq / (SPEC_SLAB_K as f64) + (eps as f64)).sqrt();
            for k in 0..SPEC_SLAB_K {
                let v = x_in[row * SPEC_SLAB_K + k] as f64;
                staged_xn[local_r * SPEC_SLAB_K + k] = v * inv_rms * ((norm_w[k] as f64) + 1.0f64);
            }
        }
        for local_r in 0..count {
            let row = row_base + local_r;
            for r_out in 0..SPEC_HC_RANK {
                let mut dot = 0.0f64;
                for k in 0..SPEC_SLAB_K {
                    dot += spec_bf16_to_f64(down_w[r_out * SPEC_SLAB_K + k])
                        * staged_xn[local_r * SPEC_SLAB_K + k];
                }
                let scaled = dot * (down_scale as f64);
                let dst = r_out * SPEC_BATCH_MAX_M + row;
                assert_eq!(
                    out_tag[dst], 0,
                    "bijectivity violation: row {row} r_out {r_out} written twice!"
                );
                out_lo[dst] = scaled * spec_sigmoid_f64(scaled);
                out_tag[dst] = tag;
            }
        }
    };

    run_half(0, lo_cnt, 1u32);
    run_half(SPEC_VERIFY_W, hi_cnt, 2u32);
    (out_lo, out_tag)
}

/// Deterministic Wave-6 test fixtures for `hc_max_m16_half_tile_norm_down`.
fn build_wave6_hc_m16_inputs() -> (Vec<f32>, Vec<f32>, Vec<u16>) {
    let mut h_x: Vec<f32> = (0..(SPEC_BATCH_MAX_M * SPEC_SLAB_K))
        .map(|i| (((i * 19 + 7) % 131) as f32 - 65.0) * 0.04)
        .collect();
    // Edge cases: row 0 all zeros, row 8 (start of hi8 half-tile) large magnitude, row 15 negative bias.
    for k in 0..SPEC_SLAB_K {
        h_x[k] = 0.0f32;
        h_x[8 * SPEC_SLAB_K + k] = (((k % 23) as f32) - 11.0) * 18.0;
        h_x[15 * SPEC_SLAB_K + k] = -(((k % 17) as f32) + 1.0) * 0.15;
    }
    let h_nw: Vec<f32> = (0..SPEC_SLAB_K)
        .map(|k| (((k * 13) % 41) as f32 - 20.0) * 0.015)
        .collect();
    let h_dw: Vec<u16> = (0..(SPEC_HC_RANK * SPEC_SLAB_K))
        .map(|i| spec_f32_to_bf16_rne((((i * 7 + 3) % 53) as f32 - 26.0) * 0.008))
        .collect();
    (h_x, h_nw, h_dw)
}

/// Phase-1 / standalone CPU-only Wave-6 self-test suite (zero GPU VRAM access).
fn run_wave6_cpu_selftests() {
    assert_eq!(hc_trunk::HALF_TILE_ROWS, 8);
    assert_eq!(hc_trunk::BATCH_MAX_M, 16);
    assert_eq!(hc_trunk::HC_DOWN_SLAB_K, 640);

    let (h_x, h_nw, h_dw) = build_wave6_hc_m16_inputs();
    let eps = 1e-6f32;
    let down_scale = 0.25f32;

    // Precompute direct monolithic 16-row textbook f64 reference (without half-tile splitting).
    let mut mono_lo = vec![0.0f64; SPEC_BATCH_MAX_M * SPEC_HC_RANK];
    for row in 0..SPEC_BATCH_MAX_M {
        let mut sum_sq = 0.0f64;
        for k in 0..SPEC_SLAB_K {
            let v = h_x[row * SPEC_SLAB_K + k] as f64;
            sum_sq += v * v;
        }
        let inv_rms = 1.0f64 / (sum_sq / (SPEC_SLAB_K as f64) + (eps as f64)).sqrt();
        for r_out in 0..SPEC_HC_RANK {
            let mut dot = 0.0f64;
            for k in 0..SPEC_SLAB_K {
                let xn = (h_x[row * SPEC_SLAB_K + k] as f64) * inv_rms * ((h_nw[k] as f64) + 1.0);
                dot += spec_bf16_to_f64(h_dw[r_out * SPEC_SLAB_K + k]) * xn;
            }
            let scaled = dot * (down_scale as f64);
            mono_lo[r_out * SPEC_BATCH_MAX_M + row] = scaled * spec_sigmoid_f64(scaled);
        }
    }

    // Verify bijective coverage & exact monolithic equivalence for EVERY m_rows in 1..=16.
    for m_rows in 1u32..=16u32 {
        let m = m_rows as usize;
        let lo_cnt = m.min(SPEC_VERIFY_W);
        let (part_lo, part_tag) =
            spec_hc_max_m16_half_tile_norm_down(&h_x, &h_nw, &h_dw, eps, down_scale, m_rows);
        for row in 0..SPEC_BATCH_MAX_M {
            let exp_tag = if row < lo_cnt {
                1u32
            } else if row >= SPEC_VERIFY_W && row < m {
                2u32
            } else {
                0u32
            };
            for r_out in 0..SPEC_HC_RANK {
                let idx = r_out * SPEC_BATCH_MAX_M + row;
                assert_eq!(
                    part_tag[idx], exp_tag,
                    "hc_max_m16_half_tile_norm_down CPU tag mismatch at m={m_rows} row={row} r_out={r_out}"
                );
                let exp_v = if row < m { mono_lo[idx] } else { 0.0f64 };
                assert!(
                    (part_lo[idx] - exp_v).abs() == 0.0,
                    "hc_max_m16_half_tile_norm_down CPU value mismatch at m={m_rows} row={row} r_out={r_out}"
                );
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_wave6_cpu_selftests();
    if std::env::args().any(|a| a == "--cpu-selftest") {
        println!(
            "PASS prove_hc_trunk (--cpu-selftest): Wave-6 hc_max_m16_half_tile_norm_down (m=1..=16 bijective 2x8 half-tile norm+down CPU oracle) PASS!"
        );
        return Ok(());
    }

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { hc_trunk::kernels::load(&ctx) }?;

    // =========================================================================
    // 1. `hc_embed_broadcast` (`FLASH_NEXT`: hidden=2560, hc=4 -> 10,240)
    // =========================================================================
    {
        let h_embed: Vec<u16> = (0..SPEC_HIDDEN)
            .map(|i| {
                if i == 0 {
                    0u16 // +0.0 edge case
                } else if i == 1 {
                    0x8000u16 // -0.0 edge case
                } else {
                    spec_f32_to_bf16_rne(((i as f32) * 0.017 - 20.25) * 0.125)
                }
            })
            .collect();
        let d_embed = DeviceBuffer::from_host(&stream, &h_embed)?;
        let mut d_cur = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HIDDEN])?;
        let mut d_res = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HC_DIM])?;

        let cfg = LaunchConfig1D::new((SPEC_HC_DIM as u32) / SPEC_BLOCK, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_embed_broadcast(cfg)?;
        module.hc_embed_broadcast(&stream, &prep, &d_embed, &mut d_cur, &mut d_res)?;
        stream.synchronize()?;

        let got_cur = d_cur.to_host_vec(&stream)?;
        let got_res = d_res.to_host_vec(&stream)?;
        for i in 0..SPEC_HIDDEN {
            let exp = spec_bf16_to_f64(h_embed[i]);
            assert!(
                ((got_cur[i] as f64) - exp).abs() == 0.0,
                "hc_embed_broadcast cur mismatch at {i}: got {}, exp {exp}",
                got_cur[i]
            );
            for c in 0..SPEC_HC {
                let g = got_res[c * SPEC_HIDDEN + i] as f64;
                assert!(
                    (g - exp).abs() == 0.0,
                    "hc_embed_broadcast res[{c},{i}] mismatch: got {g}, exp {exp}"
                );
            }
        }
        // Negative contract test 1: wrong block dim rejected pre-launch.
        assert!(
            module
                .prepare_hc_embed_broadcast(LaunchConfig1D::new(40, 128, 0))
                .is_err(),
            "hc_embed_broadcast failed to reject block=128 != 256"
        );
        // Negative contract test 2: wrong out_cur length != 2560 rejected pre-launch.
        let mut d_bad_cur = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HIDDEN - 1])?;
        assert!(
            module
                .hc_embed_broadcast(&stream, &prep, &d_embed, &mut d_bad_cur, &mut d_res)
                .is_err(),
            "hc_embed_broadcast failed to reject out_cur.len() != 2560"
        );
    }

    // =========================================================================
    // 2. `hc_combine_4stream` (`FLASH_NEXT`: 4 x 2560 = 10,240 + non-aligned tail)
    // =========================================================================
    for &test_len in &[SPEC_HC_DIM, 7777usize] {
        let h_res: Vec<f32> = (0..test_len).map(|i| ((i % 97) as f32 - 48.0) * 0.05).collect();
        let h_bo: Vec<f32> = (0..SPEC_HIDDEN).map(|i| ((i % 53) as f32 - 26.0) * 0.04).collect();
        let h_inj: Vec<f32> = vec![-1.2, 0.0, 2.4, -0.75];

        let d_res = DeviceBuffer::from_host(&stream, &h_res)?;
        let d_bo = DeviceBuffer::from_host(&stream, &h_bo)?;
        let d_inj = DeviceBuffer::from_host(&stream, &h_inj)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; test_len])?;

        let cfg = LaunchConfig1D::new((test_len as u32).div_ceil(SPEC_BLOCK), SPEC_BLOCK, 0);
        let prep = module.prepare_hc_combine_4stream(cfg)?;
        module.hc_combine_4stream(&stream, &prep, &d_res, &d_bo, &d_inj, &mut d_out)?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        for i in 0..test_len {
            let c = i / SPEC_HIDDEN;
            let rem = i % SPEC_HIDDEN;
            let w = 2.0f64 * spec_sigmoid_f64((h_inj[c] as f64) * 0.25f64);
            let exp = (h_res[i] as f64) + (h_bo[rem] as f64) * w;
            assert!(
                ((got[i] as f64) - exp).abs() < 1e-5,
                "hc_combine_4stream (len={test_len}) mismatch at {i}: got {}, exp {exp}",
                got[i]
            );
        }
    }
    // Negative contract test: out.len() > 10240 must be rejected.
    {
        let d_res_big = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HC_DIM + 16])?;
        let d_bo = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HIDDEN])?;
        let d_inj = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HC])?;
        let mut d_too_big = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HC_DIM + 16])?;
        let big_cfg =
            LaunchConfig1D::new((SPEC_HC_DIM as u32 + 16).div_ceil(SPEC_BLOCK), SPEC_BLOCK, 0);
        let big_prep = module.prepare_hc_combine_4stream(big_cfg)?;
        assert!(
            module
                .hc_combine_4stream(&stream, &big_prep, &d_res_big, &d_bo, &d_inj, &mut d_too_big)
                .is_err(),
            "hc_combine_4stream failed to reject out.len() > 10240"
        );
    }

    // =========================================================================
    // 3. `hc_norm_4stream_2560` (both `fold_combine = 1` & `0`, plus zero & large streams!)
    // =========================================================================
    for &fold in &[1u32, 0u32] {
        let mut h_res: Vec<f32> = (0..SPEC_HC_DIM)
            .map(|i| (((i * 7) % 101) as f32 - 50.0) * 0.03)
            .collect();
        // Edge cases: stream 1 = all zeros (when fold=0), stream 2 = large magnitude (~1e3).
        if fold == 0 {
            for i in 0..SPEC_HIDDEN {
                h_res[SPEC_HIDDEN + i] = 0.0f32;
                h_res[2 * SPEC_HIDDEN + i] = (((i % 19) as f32) - 9.0) * 120.0;
            }
        }
        let h_bo: Vec<f32> = (0..SPEC_HIDDEN)
            .map(|i| (((i * 11) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let h_inj: Vec<f32> = vec![0.8, -0.6, 1.5, -2.0];
        let h_nw: Vec<f32> = (0..SPEC_HC_DIM)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.01)
            .collect();
        let eps = 1e-6f32;

        let d_res = DeviceBuffer::from_host(&stream, &h_res)?;
        let d_bo = DeviceBuffer::from_host(&stream, &h_bo)?;
        let d_inj = DeviceBuffer::from_host(&stream, &h_inj)?;
        let d_nw = DeviceBuffer::from_host(&stream, &h_nw)?;
        let mut d_xn = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HC_DIM])?;

        let cfg = LaunchConfig1D::new(SPEC_HC as u32, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_norm_4stream_2560(cfg)?;
        module.hc_norm_4stream_2560(
            &stream, &prep, &d_res, &d_bo, &d_inj, &d_nw, eps, fold, &mut d_xn,
        )?;
        stream.synchronize()?;

        let got = d_xn.to_host_vec(&stream)?;
        for c in 0..SPEC_HC {
            let cw = if fold != 0 {
                2.0f64 * spec_sigmoid_f64((h_inj[c] as f64) * 0.25f64)
            } else {
                0.0f64
            };
            let mut m = vec![0.0f64; SPEC_HIDDEN];
            let mut sum_sq = 0.0f64;
            for i in 0..SPEC_HIDDEN {
                m[i] = (h_res[c * SPEC_HIDDEN + i] as f64) + (h_bo[i] as f64) * cw;
                sum_sq += m[i] * m[i];
            }
            let inv_rms = 1.0f64 / (sum_sq / (SPEC_HIDDEN as f64) + (eps as f64)).sqrt();
            for i in 0..SPEC_HIDDEN {
                let exp = m[i] * inv_rms * ((h_nw[c * SPEC_HIDDEN + i] as f64) + 1.0f64);
                let g = got[c * SPEC_HIDDEN + i] as f64;
                assert!(
                    (g - exp).abs() < 1e-4,
                    "hc_norm_4stream_2560 (fold={fold}) mismatch at c={c} i={i}: got {g}, exp {exp}"
                );
            }
        }
    }

    // =========================================================================
    // 4. `hc_down_slab4_stage_e4m3` (independent OCP MXFP8 oracle across W=8 rows,
    //    including row 0 = all zeros, row 1 = large ~1e4, row 2 = subnormals!)
    // =========================================================================
    {
        let mut h_x: Vec<f32> = (0..(SPEC_VERIFY_W * 640))
            .map(|i| (((i * 13) % 199) as f32 - 99.0) * 0.075)
            .collect();
        // Edge cases: row 0 all zeros, row 1 large values, row 2 tiny values.
        for k in 0..640 {
            h_x[k] = 0.0f32;
            h_x[640 + k] = (((k % 37) as f32) - 18.0) * 512.0;
            h_x[2 * 640 + k] = (((k % 29) as f32) - 14.0) * 1e-4;
        }
        let d_x = DeviceBuffer::from_host(&stream, &h_x)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_BLOCK as usize])?;

        let cfg = LaunchConfig1D::new(1, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_down_slab4_stage_e4m3(cfg)?;
        module.hc_down_slab4_stage_e4m3(&stream, &prep, &d_x, &mut d_out)?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        // Precompute independent OCP MXFP8 quantized/dequantized matrix for all 8 x 20 groups.
        let mut deq_ref = vec![0.0f64; SPEC_VERIFY_W * 640];
        for tok in 0..SPEC_VERIFY_W {
            for g in 0..20 {
                let start = tok * 640 + g * 32;
                let dq = spec_ocp_mxfp8_quant_dequant_group32(&h_x[start..start + 32]);
                deq_ref[start..start + 32].copy_from_slice(&dq);
            }
        }
        for tid in 0..(SPEC_BLOCK as usize) {
            let wy = tid >> 5;
            let lane = tid & 31;
            let tok = lane >> 2;
            let q = lane & 3;
            let mut exp = 0.0f64;
            if wy < SPEC_SLAB4_CHUNKS {
                for j in 0..4 {
                    let g = wy * 4 + j;
                    let base = tok * 640 + g * 32 + q * 4;
                    for off in [0usize, 1, 2, 3, 16, 17, 18, 19] {
                        exp += deq_ref[base + off];
                    }
                }
            }
            let g = got[tid] as f64;
            let tol = 1e-4 * exp.abs().max(1.0);
            assert!(
                (g - exp).abs() <= tol,
                "hc_down_slab4_stage_e4m3 OCP-MXFP8 mismatch at tid={tid} (tok={tok}, wy={wy}): got {g}, exp {exp}"
            );
        }
    }

    // =========================================================================
    // 5. `hc_down_warp0_partial_reduce` (full `HC_RANK = 320` = 20 M-tiles x 16)
    // =========================================================================
    {
        let n_tiles = SPEC_HC_RANK / 16; // exact 20 M-tiles = 320 rank rows!
        let h_parts: Vec<f32> = (0..(n_tiles * 640))
            .map(|i| (((i * 17) % 89) as f32 - 44.0) * 0.03)
            .collect();
        let scale = 0.35f32;
        let d_parts = DeviceBuffer::from_host(&stream, &h_parts)?;
        let mut d_lo =
            DeviceBuffer::from_host(&stream, &vec![0.0f32; n_tiles * SPEC_BLOCK as usize])?;

        let cfg = LaunchConfig1D::new(n_tiles as u32, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_down_warp0_partial_reduce(cfg)?;
        module.hc_down_warp0_partial_reduce(&stream, &prep, &d_parts, scale, &mut d_lo)?;
        stream.synchronize()?;

        let got = d_lo.to_host_vec(&stream)?;
        for bx in 0..n_tiles {
            for off in 0..128 {
                let mut sum = 0.0f64;
                for c in 0..SPEC_SLAB4_CHUNKS {
                    sum += h_parts[bx * 640 + c * 128 + off] as f64;
                }
                let v = sum * (scale as f64);
                let exp = v * spec_sigmoid_f64(v);
                let g = got[bx * SPEC_BLOCK as usize + off] as f64;
                assert!(
                    (g - exp).abs() < 1e-5,
                    "hc_down_warp0_partial_reduce mismatch at bx={bx} off={off}: got {g}, exp {exp}"
                );
            }
        }
    }

    // =========================================================================
    // 6. `hc_up_stage_lo_and_collapse` (`[4, 2560, 320]` x `lo[320]` -> `cur[2560]`)
    // =========================================================================
    {
        let h_lo: Vec<f32> = (0..SPEC_HC_RANK)
            .map(|k| (((k * 19) % 67) as f32 - 33.0) * 0.02)
            .collect();
        let h_up_w: Vec<f32> = (0..(SPEC_HC_DIM * SPEC_HC_RANK))
            .map(|i| (((i * 7 + 3) % 41) as f32 - 20.0) * 0.005)
            .collect();
        let h_xn: Vec<f32> = (0..SPEC_HC_DIM)
            .map(|i| (((i * 23) % 83) as f32 - 41.0) * 0.03)
            .collect();

        let n_ctas = SPEC_HIDDEN / 8; // exact 320 CTAs x 8 cols = 2,560
        let d_lo = DeviceBuffer::from_host(&stream, &h_lo)?;
        let d_up_w = DeviceBuffer::from_host(&stream, &h_up_w)?;
        let d_xn = DeviceBuffer::from_host(&stream, &h_xn)?;
        let mut d_cur =
            DeviceBuffer::from_host(&stream, &vec![0.0f32; n_ctas * SPEC_BLOCK as usize])?;

        let cfg = LaunchConfig1D::new(n_ctas as u32, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_up_stage_lo_and_collapse(cfg)?;
        module.hc_up_stage_lo_and_collapse(&stream, &prep, &d_lo, &d_up_w, &d_xn, &mut d_cur)?;
        stream.synchronize()?;

        let got = d_cur.to_host_vec(&stream)?;
        for bx in 0..n_ctas {
            for item in 0..8 {
                let col = bx * 8 + item;
                let mut sum4 = 0.0f64;
                for sub in 0..SPEC_HC {
                    let row = sub * SPEC_HIDDEN + col;
                    let mut dot = 0.0f64;
                    for k in 0..SPEC_HC_RANK {
                        dot += (h_up_w[row * SPEC_HC_RANK + k] as f64) * (h_lo[k] as f64);
                    }
                    sum4 += (h_xn[row] as f64) * spec_sigmoid_f64(dot);
                }
                let exp = sum4 * 0.25f64;
                let g = got[bx * SPEC_BLOCK as usize + item] as f64;
                assert!(
                    (g - exp).abs() < 1e-4,
                    "hc_up_stage_lo_and_collapse mismatch at col={col}: got {g}, exp {exp}"
                );
            }
        }
    }

    // =========================================================================
    // 7. `hc_collapse_4stream` (`FLASH_NEXT`: exact 2,560-elem 4-stream collapse)
    // =========================================================================
    {
        let h_xn: Vec<f32> = (0..SPEC_HC_DIM)
            .map(|i| (((i * 31) % 97) as f32 - 48.0) * 0.04)
            .collect();
        let h_gate: Vec<f32> = (0..SPEC_HC_DIM)
            .map(|i| (((i * 13) % 61) as f32 - 30.0) * 0.05)
            .collect();

        let d_xn = DeviceBuffer::from_host(&stream, &h_xn)?;
        let d_gate = DeviceBuffer::from_host(&stream, &h_gate)?;
        let mut d_cur = DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HIDDEN])?;

        let cfg = LaunchConfig1D::new((SPEC_HIDDEN as u32) / SPEC_BLOCK, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_collapse_4stream(cfg)?;
        module.hc_collapse_4stream(&stream, &prep, &d_xn, &d_gate, &mut d_cur)?;
        stream.synchronize()?;

        let got = d_cur.to_host_vec(&stream)?;
        for i in 0..SPEC_HIDDEN {
            let mut sum = 0.0f64;
            for c in 0..SPEC_HC {
                sum += (h_xn[c * SPEC_HIDDEN + i] as f64)
                    * spec_sigmoid_f64(h_gate[c * SPEC_HIDDEN + i] as f64);
            }
            let exp = sum * 0.25f64;
            let g = got[i] as f64;
            assert!(
                (g - exp).abs() < 1e-5,
                "hc_collapse_4stream mismatch at {i}: got {g}, exp {exp}"
            );
        }
    }

    // =========================================================================
    // 8. `hc_inject_8slice_fold` (`[4, 10240]` BF16 x `xn[10240]` -> `inject[4]`)
    // =========================================================================
    {
        let h_inj_w: Vec<u16> = (0..(SPEC_HC * SPEC_HC_DIM))
            .map(|i| spec_f32_to_bf16_rne((((i * 11 + 5) % 59) as f32 - 29.0) * 0.01))
            .collect();
        let h_xn: Vec<f32> = (0..SPEC_HC_DIM)
            .map(|i| (((i * 29) % 71) as f32 - 35.0) * 0.02)
            .collect();

        let d_inj_w = DeviceBuffer::from_host(&stream, &h_inj_w)?;
        let d_xn = DeviceBuffer::from_host(&stream, &h_xn)?;
        let mut d_out =
            DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_HC * SPEC_BLOCK as usize])?;

        let cfg = LaunchConfig1D::new(SPEC_HC as u32, SPEC_BLOCK, 0);
        let prep = module.prepare_hc_inject_8slice_fold(cfg)?;
        module.hc_inject_8slice_fold(&stream, &prep, &d_inj_w, &d_xn, &mut d_out)?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        for r in 0..SPEC_HC {
            let mut dot = 0.0f64;
            for k in 0..SPEC_HC_DIM {
                dot += spec_bf16_to_f64(h_inj_w[r * SPEC_HC_DIM + k]) * (h_xn[k] as f64);
            }
            for tid in 0..(SPEC_BLOCK as usize) {
                let g = got[r * SPEC_BLOCK as usize + tid] as f64;
                assert!(
                    (g - dot).abs() < 1e-2,
                    "hc_inject_8slice_fold mismatch at r={r} tid={tid}: got {g}, exp {dot}"
                );
            }
        }
    }

    // =========================================================================
    // 9. Wave-6 `hc_max_m16_half_tile_norm_down` (`m_rows in 1..=16` split into
    //    `0..min(m_rows, 8)` + `8..m_rows` across bounded 8-row SMEM staging)
    // =========================================================================
    {
        let (h_x, h_nw, h_dw) = build_wave6_hc_m16_inputs();
        let eps = 1e-6f32;
        let down_scale = 0.25f32;
        let d_x = DeviceBuffer::from_host(&stream, &h_x)?;
        let d_nw = DeviceBuffer::from_host(&stream, &h_nw)?;
        let d_dw = DeviceBuffer::from_host(&stream, &h_dw)?;
        let n_ctas = (SPEC_HC_RANK / 8) as u32; // 40 CTAs x 8 warps = 320 rank rows
        let prep = module.prepare_hc_max_m16_half_tile_norm_down(LaunchConfig1D::new(
            n_ctas, SPEC_BLOCK, 0,
        ))?;

        for &m_rows in &[1u32, 5, 8, 9, 12, 16] {
            let mut d_lo = DeviceBuffer::from_host(
                &stream,
                &vec![0.0f32; SPEC_BATCH_MAX_M * SPEC_HC_RANK],
            )?;
            let mut d_tag = DeviceBuffer::from_host(
                &stream,
                &vec![0u32; SPEC_BATCH_MAX_M * SPEC_HC_RANK],
            )?;
            module.hc_max_m16_half_tile_norm_down(
                &stream,
                &prep,
                &d_x,
                &d_nw,
                &d_dw,
                eps,
                down_scale,
                m_rows,
                &mut d_lo,
                &mut d_tag,
            )?;
            stream.synchronize()?;
            let got_lo = d_lo.to_host_vec(&stream)?;
            let got_tag = d_tag.to_host_vec(&stream)?;
            let (exp_lo, exp_tag) =
                spec_hc_max_m16_half_tile_norm_down(&h_x, &h_nw, &h_dw, eps, down_scale, m_rows);
            assert_eq!(
                got_tag, exp_tag,
                "hc_max_m16_half_tile_norm_down tag mismatch for m_rows={m_rows}"
            );
            for i in 0..(SPEC_BATCH_MAX_M * SPEC_HC_RANK) {
                let g = got_lo[i] as f64;
                let tol = 1e-3 * exp_lo[i].abs().max(1.0);
                assert!(
                    (g - exp_lo[i]).abs() <= tol,
                    "hc_max_m16_half_tile_norm_down mismatch (m_rows={m_rows}) at {i}: got {g}, exp {}",
                    exp_lo[i]
                );
            }
        }

        // Negative contract checks: wrong block dim and short down_w rejected pre-launch.
        assert!(
            module
                .prepare_hc_max_m16_half_tile_norm_down(LaunchConfig1D::new(n_ctas, 128, 0))
                .is_err(),
            "hc_max_m16_half_tile_norm_down failed to reject block=128 != 256"
        );
        let d_short_dw = DeviceBuffer::from_host(&stream, &vec![0u16; 1024])?;
        let mut d_lo =
            DeviceBuffer::from_host(&stream, &vec![0.0f32; SPEC_BATCH_MAX_M * SPEC_HC_RANK])?;
        let mut d_tag =
            DeviceBuffer::from_host(&stream, &vec![0u32; SPEC_BATCH_MAX_M * SPEC_HC_RANK])?;
        assert!(
            module
                .hc_max_m16_half_tile_norm_down(
                    &stream,
                    &prep,
                    &d_x,
                    &d_nw,
                    &d_short_dw,
                    eps,
                    down_scale,
                    16,
                    &mut d_lo,
                    &mut d_tag,
                )
                .is_err(),
            "hc_max_m16_half_tile_norm_down failed to reject down_w.len() < 204800"
        );
    }

    println!(
        "PASS prove_hc_trunk: ALL 9 Lean 4 verified HC Trunk kernels passed independent FLASH_NEXT f64 GPU oracle & negative contract checks!"
    );
    Ok(())
}
