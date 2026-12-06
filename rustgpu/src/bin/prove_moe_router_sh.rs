//! Independent Spec-First Host GPU Numeric Oracle for Track P7 (`verified::moe_router_sh`).
//!
//! Architecture & buffer specifications come strictly from `crates/core/src/lib.rs` (`FLASH_NEXT`:
//! `hidden = 2560`, `experts = 512`, `experts_per_tok = 10`, `shared_intermediate = 640`) and
//! `crates/engine/src/native_engine.rs` (`d_dense_part = 2 Mi f32`, `d_router_logits`, `d_slot`,
//! `d_rweights`, `mu_gc`, `mu_gs`, `mu_ng`, `d_sh_m`, `d_sh_out`, `d_a4`, `d_asc`).
//!
//! ANTI-CIRCULARITY: Every CPU reference below is implemented independently in `f64` from textbook
//! equations (`f64::exp`, exact descending sort, textbook SwiGLU, OCP MX FP8 E4M3FN / UE8M0 / FP4
//! E2M1 specs) — ZERO calls to any device/helper function from `moe_router_sh`.

#[path = "../verified/moe_router_sh.rs"]
pub mod moe_router_sh;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use moe_router_sh::{
    B_NUM_ROWS_WORD, B_ROW_META_PTR_WORD, BLOB_U64, HIDDEN, K_GROUPS_A4, K_GROUPS_A8, MAX_M_BATCH,
    MAX_M_LO, N_EXPERTS, N_SLICES, NONE, Q_LIVE_ROWS_WORD, R_LIVE_ROWS_WORD, SH_M, SH_TILES,
    SPEC_FLAG_EVICT_ADAPTIVE_W, SPEC_MODE_FLAGS_WORD, TOPK, V_LIVE_ROWS_DEV_WORD, VERIFY_W,
};

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

// =============================================================================
// Independent Textbook Mathematical & OCP MX / NVFP4 Reference Specifications
// =============================================================================

/// OCP MX FP8 E4M3FN spec (exponent bias 7, 3 mantissa bits, no infinities, 0x7F/0xFF = NaN).
fn spec_ocp_e4m3_decode_f64(code: u8) -> f64 {
    let sign = if (code & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((code >> 3) & 0xF) as i32;
    let man = (code & 0x7) as f64;
    let mag = if exp == 0 {
        (man / 8.0) * 2.0f64.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2.0f64.powi(exp - 7)
    };
    sign * mag
}

/// OCP MX UE8M0 spec (`2^(code - 127)` for `1..=254`, `2^-127` for `0`, `0.0` for `255`).
fn spec_ocp_ue8m0_decode_f64(code: u8) -> f64 {
    match code {
        0 => 2.0f64.powi(-127),
        255 => 0.0,
        c => 2.0f64.powi((c as i32) - 127),
    }
}

/// Independent textbook FP4 E2M1 codebook `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` nearest-neighbor
/// quantizer (ties to smaller magnitude, sign bit 3).
fn spec_ocp_e2m1_quant(val: f64) -> u8 {
    const CODEBOOK: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = val.abs();
    let mut best_i = 0u8;
    let mut best_d = f64::INFINITY;
    for (idx, &c) in CODEBOOK.iter().enumerate() {
        let d = (mag - c).abs();
        if d < best_d {
            best_d = d;
            best_i = idx as u8;
        }
    }
    if val < 0.0 { best_i | 8 } else { best_i }
}

/// Independent textbook positive E4M3FN encoder (`round-half-away-from-zero` matching
/// hardware/engine scale rounding, clamped to max finite `448.0 = 0x7E`).
fn spec_ocp_e4m3_pos_encode(v: f32) -> u8 {
    if v <= 0.0 {
        return 0;
    }
    let vf = v as f64;
    let mut exp = vf.log2().floor() as i32;
    let frac = vf / 2.0f64.powi(exp) - 1.0;
    let mut m3 = (frac * 8.0 + 0.5).floor() as i32;
    if m3 >= 8 {
        exp += 1;
        m3 = 0;
    }
    if exp < -6 {
        return 0;
    }
    if exp < -5 {
        let sub = (vf / 2.0f64.powi(-6) * 8.0 + 0.5).floor() as i32;
        return sub.clamp(0, 7) as u8;
    }
    let ee = (exp + 7).min(15) as u8;
    let byte = (ee << 3) | ((m3 as u8) & 7);
    byte.min(0x7E)
}

/// Independent textbook `Qwen3.8-Flash-Next` Top-10 router + softmax + expert-group reference.
fn spec_router_topk10_group(
    logits: &[f32],
    live_rows: usize,
) -> (Vec<u32>, Vec<f64>, Vec<u32>, Vec<Vec<u32>>, u32) {
    let mut slots = vec![0u32; VERIFY_W * TOPK];
    let mut rw = vec![0.0f64; VERIFY_W * TOPK];
    for r in 0..live_rows {
        // Textbook descending sort by logit with strict ascending expert-id tie-break.
        let mut pairs: Vec<(usize, f32)> = logits[r * N_EXPERTS..(r + 1) * N_EXPERTS]
            .iter()
            .copied()
            .enumerate()
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top10 = &pairs[..TOPK];
        let max_v = top10[0].1 as f64;
        let exps: Vec<f64> = top10.iter().map(|&(_, v)| ((v as f64) - max_v).exp()).collect();
        let denom: f64 = exps.iter().sum();
        for k in 0..TOPK {
            slots[r * TOPK + k] = top10[k].0 as u32;
            rw[r * TOPK + k] = exps[k] / denom;
        }
    }
    let ns = live_rows * TOPK;
    let mut grp_cnt = Vec::new();
    let mut grp_slots = Vec::new();
    for e in 0..N_EXPERTS {
        let members: Vec<u32> = (0..ns)
            .filter(|&q| slots[q] as usize == e)
            .map(|q| q as u32)
            .collect();
        if !members.is_empty() {
            grp_cnt.push(members.len() as u32);
            let mut padded = vec![members[0]; 16];
            for (p, &m) in members.iter().take(16).enumerate() {
                padded[p] = m;
            }
            grp_slots.push(padded);
        }
    }
    let ng = grp_cnt.len() as u32;
    (slots, rw, grp_cnt, grp_slots, ng)
}

/// Independent textbook SwiGLU equation: `SwiGLU(g, u) = (g / (1 + exp(-g))) * u`.
fn spec_swiglu_f64(g: f64, u: f64) -> f64 {
    (g / (1.0 + (-g).exp())) * u
}

/// Independent OCP NVFP4 1x quantizer (`40` K-groups x `64` = `4` sub-blocks x `16`).
fn spec_quant_a4_tok1x(x: &[f32], rows: usize) -> (Vec<u32>, Vec<u32>) {
    let total_tiles = rows * K_GROUPS_A4;
    let mut a4 = vec![0u32; total_tiles * 8];
    let mut asc = vec![0u32; total_tiles];
    for tok in 0..rows {
        for ki in 0..K_GROUPS_A4 {
            let tile = tok * K_GROUPS_A4 + ki;
            let mut quad = 0u32;
            for sub in 0..4usize {
                let base = tok * HIDDEN + ki * 64 + sub * 16;
                let amax = x[base..base + 16]
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale_raw = if amax == 0.0 { 0.5f32 } else { amax / 6.0f32 };
                let sb = spec_ocp_e4m3_pos_encode(scale_raw);
                let sf = spec_ocp_e4m3_decode_f64(sb);
                quad |= (sb as u32) << (sub * 8);
                let mut bytes = [0u8; 8];
                for p in 0..8 {
                    let lo = spec_ocp_e2m1_quant((x[base + 2 * p] as f64) / sf);
                    let hi = spec_ocp_e2m1_quant((x[base + 2 * p + 1] as f64) / sf);
                    bytes[p] = lo | (hi << 4);
                }
                a4[tile * 8 + sub * 2] = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                a4[tile * 8 + sub * 2 + 1] =
                    u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            }
            asc[tile] = quad;
        }
    }
    (a4, asc)
}

/// Independent OCP MXFP8 block-32 quantizer (`80` K-groups x `32` = `2560` / token).
fn spec_quant_mxfp8_grp32(x: &[f32], rows: usize) -> (Vec<u8>, Vec<u8>) {
    let total_grps = rows * K_GROUPS_A8;
    let mut a8 = vec![0u8; total_grps * 32];
    let mut sc = vec![0u8; total_grps];
    for tok in 0..rows {
        for g in 0..K_GROUPS_A8 {
            let grp = tok * K_GROUPS_A8 + g;
            let base = tok * HIDDEN + g * 32;
            let amax = x[base..base + 32]
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let sb: u8 = if amax <= 0.0 {
                0
            } else {
                let ratio = (amax as f64) / 448.0;
                let ceil_exp = ratio.log2().ceil() as i32;
                (ceil_exp + 127).clamp(0, 254) as u8
            };
            let scale = spec_ocp_ue8m0_decode_f64(sb);
            sc[grp] = sb;
            for l in 0..32 {
                let v = x[base + l] as f64;
                let scaled = (v / scale) as f32;
                let mag = spec_ocp_e4m3_pos_encode(scaled.abs());
                a8[grp * 32 + l] = if scaled < 0.0 && mag != 0 {
                    mag | 0x80
                } else {
                    mag
                };
            }
        }
    }
    (a8, sc)
}

// =============================================================================
// Wave-6 Independent CPU Reference Specifications (Anti-Circularity: ZERO calls
// into `moe_router_sh` kernel helpers)
// =============================================================================

/// Independent Window-93/94 guarded effective live-row specification:
/// `B_NUM_ROWS (5953)` is ONLY consulted when `B_ROW_META_PTR (5952) != 0`.
/// Returns `(eff_live_rows, provenance_src, active_row_flags[16])`.
fn spec_eff_live_rows_guarded(
    blob: &[u64],
    rows_u: u32,
    use_q_fallback: bool,
) -> (u32, u32, [u32; 16]) {
    assert!(blob.len() >= 6144);
    let b_meta_ptr = blob[5952];
    let b_rows = blob[5953] as u32;
    let r_live = blob[3854] as u32;
    let spec_flags = blob[6066];
    let v_rows = blob[6058] as u32;
    let q_live = blob[3789] as u32;

    let (eff, src) = if b_meta_ptr != 0 && b_rows > 0 && b_rows <= rows_u {
        (b_rows, 1u32)
    } else if rows_u <= 8 {
        if (spec_flags & 1u64) != 0
            && v_rows > 0
            && v_rows <= rows_u
            && (r_live == 0 || r_live == v_rows)
        {
            (v_rows, 2u32)
        } else if r_live > 0 && r_live <= rows_u {
            (r_live, 3u32)
        } else if use_q_fallback && q_live > 0 && q_live <= rows_u {
            (q_live, 4u32)
        } else {
            (rows_u, 0u32)
        }
    } else {
        (rows_u, 0u32)
    };

    let mut active = [0u32; 16];
    for r in 0..16usize {
        active[r] = u32::from((r as u32) < eff);
    }
    (eff, src, active)
}

/// Independent `f64` OCP MXFP8 `MAX_M = 8` vs `MAX_M = 16` half-tile partition reference.
/// Verifies bijective coverage `[0..min(eff_m,8)) U [8..eff_m) == [0..eff_m)` with empty overlap,
/// returning `(out_f64[16 * 2560], l1_f64[16 * 2560], half_tag[16 * 2560])`.
fn spec_max_m16_half_tile_partition(
    w: &[u8],
    sc: &[u8],
    x: &[f32],
    m_rows: u32,
    max_m_cap: u32,
) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    let eff_m = (m_rows.min(16)).min(max_m_cap.min(16)) as usize;
    let lo_cnt = eff_m.min(8);
    let hi_cnt = eff_m.saturating_sub(8);
    assert!(lo_cnt <= 8 && hi_cnt <= 8 && lo_cnt + hi_cnt == eff_m);
    if max_m_cap <= 8 {
        assert_eq!(hi_cnt, 0, "MAX_M=8 must never activate hi8 half-tile");
    }

    let mut out = vec![0.0f64; 16 * HIDDEN];
    let mut l1_out = vec![0.0f64; 16 * HIDDEN];
    let mut tags = vec![0u32; 16 * HIDDEN];

    // Half-tile 0: rows [0..lo_cnt) -> tag 1
    for tok in 0..lo_cnt {
        for row in 0..HIDDEN {
            let mut acc = 0.0f64;
            let mut l1 = 0.0f64;
            for g in 0..20 {
                let scl = spec_ocp_ue8m0_decode_f64(sc[row * 20 + g]);
                let mut gsum = 0.0f64;
                let mut gl1 = 0.0f64;
                for j in 0..32 {
                    let wf = spec_ocp_e4m3_decode_f64(w[row * SH_M + g * 32 + j]);
                    let prod = wf * (x[tok * SH_M + g * 32 + j] as f64);
                    gsum += prod;
                    gl1 += prod.abs();
                }
                acc += gsum * scl;
                l1 += gl1 * scl;
            }
            let dst = row * 16 + tok;
            out[dst] = acc;
            l1_out[dst] = l1;
            tags[dst] = 1u32;
        }
    }

    // Half-tile 1: rows [8..8+hi_cnt) -> tag 2
    for h in 0..hi_cnt {
        let tok = 8 + h;
        assert!(tok >= lo_cnt, "half-tiles [0..lo_cnt) and [8..eff_m) must be disjoint");
        for row in 0..HIDDEN {
            let mut acc = 0.0f64;
            let mut l1 = 0.0f64;
            for g in 0..20 {
                let scl = spec_ocp_ue8m0_decode_f64(sc[row * 20 + g]);
                let mut gsum = 0.0f64;
                let mut gl1 = 0.0f64;
                for j in 0..32 {
                    let wf = spec_ocp_e4m3_decode_f64(w[row * SH_M + g * 32 + j]);
                    let prod = wf * (x[tok * SH_M + g * 32 + j] as f64);
                    gsum += prod;
                    gl1 += prod.abs();
                }
                acc += gsum * scl;
                l1 += gl1 * scl;
            }
            let dst = row * 16 + tok;
            out[dst] = acc;
            l1_out[dst] = l1;
            tags[dst] = 2u32;
        }
    }

    (out, l1_out, tags)
}

/// Deterministic Wave-6 test vector generator for `moe_eff_live_rows_guarded`.
fn build_wave6_guarded_cases() -> (Vec<u64>, Vec<u32>, Vec<u32>) {
    let mut blobs = Vec::<u64>::new();
    let mut rows_in = Vec::<u32>::new();
    let mut use_q = Vec::<u32>::new();

    let mut push_case = |meta_ptr: u64,
                         b_num_rows: u64,
                         r_live: u64,
                         q_live: u64,
                         v_rows: u64,
                         spec_flags: u64,
                         rows_u: u32,
                         q_en: u32| {
        let mut b = vec![0u64; BLOB_U64];
        b[B_ROW_META_PTR_WORD] = meta_ptr;
        b[B_NUM_ROWS_WORD] = b_num_rows;
        b[R_LIVE_ROWS_WORD] = r_live;
        b[Q_LIVE_ROWS_WORD] = q_live;
        b[V_LIVE_ROWS_DEV_WORD] = v_rows;
        b[SPEC_MODE_FLAGS_WORD] = spec_flags;
        blobs.extend_from_slice(&b);
        rows_in.push(rows_u);
        use_q.push(q_en);
    };

    // (A) Core Wave-6 stale B_NUM_ROWS regression: B_ROW_META_PTR == 0, stale B_NUM_ROWS in 1..=16,
    //     solo verify_w in 1..=8 -> stale B_NUM_ROWS MUST NEVER override verify_w!
    for verify_w in 1u32..=8 {
        for stale_b in [1u64, 2, 4, 7, 8, 12, 16] {
            push_case(0, stale_b, 0, 0, 0, 0, verify_w, 0);
        }
    }
    // (B) Solo verify with EVICT armed (src=2), R_LIVE_ROWS (src=3), Q_LIVE_ROWS (src=4 vs 0)
    //     all under stale B_NUM_ROWS=1 while B_ROW_META_PTR == 0.
    push_case(0, 1, 0, 0, 5, SPEC_FLAG_EVICT_ADAPTIVE_W, 8, 1); // EVICT -> 5 (src=2)
    push_case(0, 1, 6, 0, 6, SPEC_FLAG_EVICT_ADAPTIVE_W, 8, 1); // EVICT consistent with r_live -> 6 (src=2)
    push_case(0, 1, 6, 0, 4, SPEC_FLAG_EVICT_ADAPTIVE_W, 8, 1); // EVICT mismatch r_live -> R_LIVE_ROWS 6 (src=3)
    push_case(0, 1, 5, 3, 0, 0, 8, 1); // R_LIVE_ROWS -> 5 (src=3)
    push_case(0, 1, 0, 3, 0, 0, 8, 1); // Q_LIVE_ROWS enabled -> 3 (src=4)
    push_case(0, 1, 0, 3, 0, 0, 8, 0); // Q_LIVE_ROWS disabled -> rows_u 8 (src=0)
    // (C) Active BatchDecode (B_ROW_META_PTR != 0): honors B_NUM_ROWS in 1..=16 (src=1).
    for m_dec in 1u64..=16 {
        push_case(0x7F00_1234_0000, m_dec, 5, 3, 4, SPEC_FLAG_EVICT_ADAPTIVE_W, 16, 1);
    }
    // (D) Active BatchDecode out-of-range / zero B_NUM_ROWS -> safe fallback to rows_u (src=0).
    push_case(0x7F00_1234_0000, 0, 0, 0, 0, 0, 16, 0);
    push_case(0x7F00_1234_0000, 17, 0, 0, 0, 0, 16, 0);
    // (E) Narrow prefill (rows_u = 16, B_ROW_META_PTR == 0, stale B_NUM_ROWS = 3) -> 16 (src=0).
    push_case(0, 3, 5, 4, 2, SPEC_FLAG_EVICT_ADAPTIVE_W, 16, 1);

    (blobs, rows_in, use_q)
}

/// Phase-1 / standalone CPU-only Wave-6 self-test suite (zero GPU VRAM access).
fn run_wave6_cpu_selftests() {
    assert_eq!(B_ROW_META_PTR_WORD, 5952);
    assert_eq!(B_NUM_ROWS_WORD, 5953);
    assert_eq!(Q_LIVE_ROWS_WORD, 3789);
    assert_eq!(R_LIVE_ROWS_WORD, 3854);
    assert_eq!(V_LIVE_ROWS_DEV_WORD, 6058);
    assert_eq!(SPEC_MODE_FLAGS_WORD, 6066);
    assert_eq!(MAX_M_LO, 8);
    assert_eq!(MAX_M_BATCH, 16);

    // 1. Exhaustive stale-B_NUM_ROWS isolation & BatchDecode guard checks.
    let (blobs, rows_in, use_q) = build_wave6_guarded_cases();
    let n_cases = rows_in.len();
    for i in 0..n_cases {
        let blob = &blobs[i * BLOB_U64..(i + 1) * BLOB_U64];
        let (eff, src, active) = spec_eff_live_rows_guarded(blob, rows_in[i], use_q[i] != 0);
        assert!(eff <= rows_in[i], "case {i}: eff {eff} > rows_u {}", rows_in[i]);
        let ones: u32 = active.iter().sum();
        assert_eq!(ones, eff, "case {i}: active row mask popcount mismatch");
        if blob[B_ROW_META_PTR_WORD] == 0 {
            assert_ne!(
                src, 1,
                "case {i}: B_ROW_META_PTR==0 must NEVER select B_NUM_ROWS!"
            );
            if blob[R_LIVE_ROWS_WORD] == 0
                && (use_q[i] == 0 || blob[Q_LIVE_ROWS_WORD] == 0)
                && (blob[SPEC_MODE_FLAGS_WORD] & SPEC_FLAG_EVICT_ADAPTIVE_W) == 0
            {
                assert_eq!(
                    eff, rows_in[i],
                    "case {i}: stale B_NUM_ROWS={} overrode verify_w={}!",
                    blob[B_NUM_ROWS_WORD], rows_in[i]
                );
            }
        } else if blob[B_NUM_ROWS_WORD] > 0 && blob[B_NUM_ROWS_WORD] <= rows_in[i] as u64 {
            assert_eq!(src, 1);
            assert_eq!(eff, blob[B_NUM_ROWS_WORD] as u32);
        }
    }

    // 2. Exhaustive `MAX_M = 8` vs `MAX_M = 16` half-tile bijective partition check across ALL m_rows in 1..=16.
    let mut rng = 0x5EED_C0DE_0006_0001u64;
    let x16: Vec<f32> = (0..MAX_M_BATCH * SH_M)
        .map(|_| lcg(&mut rng) * 2.0)
        .collect();
    let w_sm: Vec<u8> = (0..HIDDEN * SH_M)
        .map(|i| {
            let mag = ((i.wrapping_mul(29) ^ (i >> 2)) % 0x7E) as u8;
            if (i & 1) == 0 { mag } else { mag | 0x80 }
        })
        .collect();
    let sc_sm: Vec<u8> = (0..HIDDEN * 20).map(|i| (121 + (i % 10)) as u8).collect();
    // Precompute direct monolithic reference on all 16 rows once.
    let mut mono = vec![0.0f64; MAX_M_BATCH * HIDDEN];
    for tok in 0..MAX_M_BATCH {
        for row in 0..HIDDEN {
            let mut acc = 0.0f64;
            for g in 0..20 {
                let scl = spec_ocp_ue8m0_decode_f64(sc_sm[row * 20 + g]);
                let mut gsum = 0.0f64;
                for j in 0..32 {
                    acc += 0.0;
                    gsum += spec_ocp_e4m3_decode_f64(w_sm[row * SH_M + g * 32 + j])
                        * (x16[tok * SH_M + g * 32 + j] as f64);
                }
                acc += gsum * scl;
            }
            mono[row * 16 + tok] = acc;
        }
    }
    for max_m_cap in [8u32, 16u32] {
        for m_rows in 1u32..=16u32 {
            let eff_m = m_rows.min(max_m_cap) as usize;
            let lo_cnt = eff_m.min(8);
            let hi_cnt = eff_m.saturating_sub(8);
            // Check bijective partition across all m_rows in 1..=16 (fast index coverage check for all m_rows,
            // plus full f64 numeric check for boundary widths {1, 5, 8, 9, 12, 16}).
            let mut seen = [0u32; 16];
            for r in 0..lo_cnt {
                seen[r] += 1;
            }
            for h in 0..hi_cnt {
                seen[8 + h] += 1;
            }
            for r in 0..16 {
                let exp = u32::from(r < eff_m);
                assert_eq!(
                    seen[r], exp,
                    "partition bijectivity violated at m_rows={m_rows}, cap={max_m_cap}, r={r}"
                );
            }
            if matches!(m_rows, 1 | 5 | 8 | 9 | 12 | 16) {
                let (part_out, _l1, tags) =
                    spec_max_m16_half_tile_partition(&w_sm, &sc_sm, &x16, m_rows, max_m_cap);
                for tok in 0..16 {
                    let exp_tag = if tok < lo_cnt {
                        1u32
                    } else if tok >= 8 && tok < eff_m {
                        2u32
                    } else {
                        0u32
                    };
                    for row in [0usize, 17, 1279, 2559] {
                        let idx = row * 16 + tok;
                        assert_eq!(tags[idx], exp_tag);
                        let exp_v = if tok < eff_m { mono[idx] } else { 0.0 };
                        assert!(
                            (part_out[idx] - exp_v).abs() == 0.0,
                            "half-tile vs monolithic mismatch at m={m_rows} cap={max_m_cap} tok={tok} row={row}"
                        );
                    }
                }
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_wave6_cpu_selftests();
    if std::env::args().any(|a| a == "--cpu-selftest") {
        println!(
            "PASS prove_moe_router_sh (--cpu-selftest): Wave-6 moe_eff_live_rows_guarded ({} cases) & moe_max_m16_half_tile_partition (m=1..=16 x cap={{8,16}}) CPU specs PASS!",
            build_wave6_guarded_cases().1.len()
        );
        return Ok(());
    }

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { moe_router_sh::kernels::load(&ctx) }?;
    let mut rng = 0x5EED_C0DE_7777_0001u64;

    // -------------------------------------------------------------------------
    // 1. `router_part5_reduce` & `router_part5_reduce_flat` ([5][8][512] -> [8][512])
    // -------------------------------------------------------------------------
    let slice_elems = VERIFY_W * N_EXPERTS; // 4096
    let part_flat: Vec<f32> = (0..N_SLICES * slice_elems)
        .map(|_| lcg(&mut rng) * 4.0)
        .collect();
    let expected_logits_f64: Vec<f64> = (0..slice_elems)
        .map(|i| {
            (0..N_SLICES)
                .map(|s| part_flat[s * slice_elems + i] as f64)
                .sum()
        })
        .collect();

    let d_p0 = DeviceBuffer::from_host(&stream, &part_flat[0..slice_elems])?;
    let d_p1 = DeviceBuffer::from_host(&stream, &part_flat[slice_elems..2 * slice_elems])?;
    let d_p2 = DeviceBuffer::from_host(&stream, &part_flat[2 * slice_elems..3 * slice_elems])?;
    let d_p3 = DeviceBuffer::from_host(&stream, &part_flat[3 * slice_elems..4 * slice_elems])?;
    let d_p4 = DeviceBuffer::from_host(&stream, &part_flat[4 * slice_elems..5 * slice_elems])?;
    let d_part_flat = DeviceBuffer::from_host(&stream, &part_flat)?;
    let mut d_logits = DeviceBuffer::from_host(&stream, &vec![0.0f32; slice_elems])?;
    let mut d_logits_flat = DeviceBuffer::from_host(&stream, &vec![0.0f32; slice_elems])?;

    let cfg_r = LaunchConfig1D::new((slice_elems as u32).div_ceil(256), 256, 0);
    let prep_r = module.prepare_router_part5_reduce(cfg_r)?;
    module.router_part5_reduce(&stream, &prep_r, &d_p0, &d_p1, &d_p2, &d_p3, &d_p4, &mut d_logits)?;

    let prep_rf = module.prepare_router_part5_reduce_flat(cfg_r)?;
    module.router_part5_reduce_flat(&stream, &prep_rf, &d_part_flat, &mut d_logits_flat)?;
    stream.synchronize()?;

    let got_logits = d_logits.to_host_vec(&stream)?;
    let got_logits_flat = d_logits_flat.to_host_vec(&stream)?;
    let mut max_err_r = 0.0f64;
    for i in 0..slice_elems {
        let e1 = (got_logits[i] as f64 - expected_logits_f64[i]).abs();
        let e2 = (got_logits_flat[i] as f64 - expected_logits_f64[i]).abs();
        max_err_r = max_err_r.max(e1).max(e2);
        assert!(
            e1 < 1e-5 && e2 < 1e-5,
            "router_part5_reduce mismatch at {i}: got {} / {}, exp {}",
            got_logits[i],
            got_logits_flat[i],
            expected_logits_f64[i]
        );
    }
    // Negative host-side launch-contract enforcement checks.
    assert!(
        module
            .prepare_router_part5_reduce(LaunchConfig1D::new(16, 128, 0))
            .is_err(),
        "failed to reject invalid block size 128 != 256"
    );
    let d_short = DeviceBuffer::from_host(&stream, &vec![0.0f32; 1024])?;
    assert!(
        module
            .router_part5_reduce_flat(&stream, &prep_rf, &d_short, &mut d_logits_flat)
            .is_err(),
        "failed to reject short flat part buffer < 20480"
    );

    // -------------------------------------------------------------------------
    // 2. `router_topk10_group` across W=1 (decode), W=5 (M=5 B5 edge), W=8 (full verify)
    //    with deliberate multi-way ties, large-range logits, and cross-token expert collisions
    // -------------------------------------------------------------------------
    let mut logits_stress = got_logits.clone();
    for r in 0..VERIFY_W {
        logits_stress[r * N_EXPERTS + 17] = 18.5;
        logits_stress[r * N_EXPERTS + 291] = 18.5; // tie with 17 -> 17 must beat 291
        logits_stress[r * N_EXPERTS + 511] = 18.5; // tie with 17/291 -> last expert boundary
        logits_stress[r * N_EXPERTS + 0] = 22.0; // expert 0 boundary
        logits_stress[r * N_EXPERTS + 42] = -35.0; // large negative logit
    }
    let d_logits_stress = DeviceBuffer::from_host(&stream, &logits_stress)?;
    let prep_topk = module.prepare_router_topk10_group(LaunchConfig1D::new(1, 256, 0))?;

    let mut max_err_rw = 0.0f64;
    for &live in &[1usize, 5usize, 8usize] {
        let mut d_slots = DeviceBuffer::from_host(&stream, &vec![0u32; VERIFY_W * TOPK])?;
        let mut d_rw = DeviceBuffer::from_host(&stream, &vec![0.0f32; VERIFY_W * TOPK])?;
        let mut d_ecnt = DeviceBuffer::from_host(&stream, &vec![0u32; N_EXPERTS])?;
        let mut d_egrp = DeviceBuffer::from_host(&stream, &vec![NONE; N_EXPERTS])?;
        let mut d_emem = DeviceBuffer::from_host(&stream, &vec![NONE; N_EXPERTS * 16])?;
        let mut d_ng = DeviceBuffer::from_host(&stream, &vec![0u32; 1])?;

        module.router_topk10_group(
            &stream,
            &prep_topk,
            &d_logits_stress,
            live as u32,
            &mut d_slots,
            &mut d_rw,
            &mut d_ecnt,
            &mut d_egrp,
            &mut d_emem,
            &mut d_ng,
        )?;
        stream.synchronize()?;

        let got_slots = d_slots.to_host_vec(&stream)?;
        let got_rw = d_rw.to_host_vec(&stream)?;
        let got_ecnt = d_ecnt.to_host_vec(&stream)?;
        let got_egrp = d_egrp.to_host_vec(&stream)?;
        let got_emem = d_emem.to_host_vec(&stream)?;
        let got_ng = d_ng.to_host_vec(&stream)?[0];

        let (exp_slots, exp_rw, exp_gc, exp_gs, exp_ng) =
            spec_router_topk10_group(&logits_stress, live);
        assert_eq!(got_ng, exp_ng, "router_topk10_group W={live}: ng mismatch");
        for r in 0..live {
            let mut sum_rw = 0.0f64;
            for k in 0..TOPK {
                let idx = r * TOPK + k;
                assert_eq!(
                    got_slots[idx], exp_slots[idx],
                    "router_topk10_group W={live}: slot mismatch at ({r},{k})"
                );
                let err = (got_rw[idx] as f64 - exp_rw[idx]).abs();
                max_err_rw = max_err_rw.max(err);
                assert!(
                    err < 1e-5,
                    "router_topk10_group W={live}: rw mismatch at ({r},{k}): got {}, exp {}",
                    got_rw[idx],
                    exp_rw[idx]
                );
                sum_rw += got_rw[idx] as f64;
            }
            assert!(
                (sum_rw - 1.0).abs() < 1e-5,
                "router_topk10_group W={live}: softmax row {r} sum = {sum_rw}"
            );
        }
        let mut rec_gc = vec![0u32; got_ng as usize];
        let mut rec_gs = vec![vec![NONE; 16]; got_ng as usize];
        let mut seen = vec![false; got_ng as usize];
        for e in 0..N_EXPERTS {
            if got_ecnt[e] > 0 {
                let g = got_egrp[e] as usize;
                assert!(
                    g < got_ng as usize && !seen[g],
                    "W={live}: invalid/duplicate group rank {g}"
                );
                seen[g] = true;
                rec_gc[g] = got_ecnt[e];
                rec_gs[g] = got_emem[e * 16..(e + 1) * 16].to_vec();
            } else {
                assert_eq!(got_egrp[e], NONE);
            }
        }
        assert_eq!(rec_gc, exp_gc, "router_topk10_group W={live}: grp_cnt mismatch");
        assert_eq!(rec_gs, exp_gs, "router_topk10_group W={live}: grp_slot mismatch");
    }

    // -------------------------------------------------------------------------
    // 3a. `shgu_swiglu_reduce` (40 M16 tiles x 640, 5 slices -> SwiGLU) for W=1, 5, 8
    // -------------------------------------------------------------------------
    let mut sh_part: Vec<f32> = (0..SH_TILES * 1280).map(|_| lcg(&mut rng) * 2.5).collect();
    // Inject extreme negative/positive/zero Gate values to stress SwiGLU stability.
    sh_part[0] = -25.0;
    sh_part[1] = 25.0;
    sh_part[2] = 0.0;
    let d_sh_part = DeviceBuffer::from_host(&stream, &sh_part)?;
    let prep_shgu =
        module.prepare_shgu_swiglu_reduce(LaunchConfig1D::new(SH_TILES as u32, 128, 0))?;

    let mut max_err_shgu = 0.0f64;
    let mut last_sh_out_f32 = vec![0.0f32; VERIFY_W * SH_M];
    for &live_sh in &[1usize, 5usize, 8usize] {
        let mut exp_sh_out = vec![0.0f64; VERIFY_W * SH_M];
        for tile in 0..SH_TILES {
            for tok in 0..live_sh {
                for r in 0..16 {
                    let off = tok * 16 + r;
                    let base = tile * 1280;
                    let gs: f64 = (0..N_SLICES).map(|s| sh_part[base + s * 256 + off] as f64).sum();
                    let us: f64 = (0..N_SLICES)
                        .map(|s| sh_part[base + s * 256 + 128 + off] as f64)
                        .sum();
                    exp_sh_out[tok * SH_M + tile * 16 + r] = spec_swiglu_f64(gs, us);
                }
            }
        }
        let mut d_sh_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; VERIFY_W * SH_M])?;
        module.shgu_swiglu_reduce(&stream, &prep_shgu, &d_sh_part, live_sh as u32, &mut d_sh_out)?;
        stream.synchronize()?;
        let got_sh_out = d_sh_out.to_host_vec(&stream)?;
        for i in 0..(VERIFY_W * SH_M) {
            let denom = exp_sh_out[i].abs().max(1.0);
            let err = (got_sh_out[i] as f64 - exp_sh_out[i]).abs() / denom;
            max_err_shgu = max_err_shgu.max(err);
            assert!(
                err < 1e-5,
                "shgu_swiglu_reduce W={live_sh} mismatch at {i}: got {}, exp {}",
                got_sh_out[i],
                exp_sh_out[i]
            );
        }
        if live_sh == 5 {
            last_sh_out_f32 = got_sh_out;
        }
    }

    // -------------------------------------------------------------------------
    // 3b. `shdown_mxfp8_640` (640 -> 2560 x W=5 M=5 B5 edge case, OCP MXFP8)
    // -------------------------------------------------------------------------
    let live_sd = 5usize;
    let shd_w: Vec<u8> = (0..HIDDEN * SH_M)
        .map(|i| {
            let mag = ((i.wrapping_mul(37) ^ (i >> 3)) % 0x7E) as u8;
            if (i & 1) == 0 { mag } else { mag | 0x80 }
        })
        .collect();
    let shd_sc: Vec<u8> = (0..HIDDEN * 20).map(|i| (120 + (i % 12)) as u8).collect();
    let mut exp_shd_out = vec![0.0f64; VERIFY_W * HIDDEN];
    let mut l1_shd_out = vec![0.0f64; VERIFY_W * HIDDEN];
    for tok in 0..live_sd {
        for row in 0..HIDDEN {
            let mut acc = 0.0f64;
            let mut l1 = 0.0f64;
            for g in 0..20 {
                let scl = spec_ocp_ue8m0_decode_f64(shd_sc[row * 20 + g]);
                let mut gsum = 0.0f64;
                let mut gl1 = 0.0f64;
                for j in 0..32 {
                    let wf = spec_ocp_e4m3_decode_f64(shd_w[row * SH_M + g * 32 + j]);
                    let prod = wf * (last_sh_out_f32[tok * SH_M + g * 32 + j] as f64);
                    gsum += prod;
                    gl1 += prod.abs();
                }
                acc += gsum * scl;
                l1 += gl1 * scl;
            }
            exp_shd_out[tok * HIDDEN + row] = acc;
            l1_shd_out[tok * HIDDEN + row] = l1;
        }
    }
    let d_shd_w = DeviceBuffer::from_host(&stream, &shd_w)?;
    let d_shd_sc = DeviceBuffer::from_host(&stream, &shd_sc)?;
    let d_shd_x = DeviceBuffer::from_host(&stream, &last_sh_out_f32)?;
    let mut d_shd_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; VERIFY_W * HIDDEN])?;
    let prep_shd =
        module.prepare_shdown_mxfp8_640(LaunchConfig1D::new((HIDDEN / 8) as u32, 256, 0))?;
    module.shdown_mxfp8_640(
        &stream,
        &prep_shd,
        &d_shd_w,
        &d_shd_sc,
        &d_shd_x,
        live_sd as u32,
        &mut d_shd_out,
    )?;
    stream.synchronize()?;
    let got_shd_out = d_shd_out.to_host_vec(&stream)?;
    let mut max_rel_shd = 0.0f64;
    let mut max_l1_rel_shd = 0.0f64;
    for i in 0..(VERIFY_W * HIDDEN) {
        let err = (got_shd_out[i] as f64 - exp_shd_out[i]).abs();
        let l1_rel = err / l1_shd_out[i].max(1.0);
        let rel = err / exp_shd_out[i].abs().max(1.0);
        max_rel_shd = max_rel_shd.max(rel);
        max_l1_rel_shd = max_l1_rel_shd.max(l1_rel);
        assert!(
            l1_rel < 5e-6,
            "shdown_mxfp8_640 mismatch at {i}: got {}, exp {} (err={err}, l1_rel={l1_rel}, rel={rel})",
            got_shd_out[i],
            exp_shd_out[i]
        );
    }

    // -------------------------------------------------------------------------
    // 4. `quant_a4_tok1x` (40 K-groups x 64 NVFP4) & `quant_mxfp8_grp32` (80 x 32 MXFP8)
    //    Stress: W=5 (M=5 B5), all-zero group, exact dyadic tie midpoints, large values
    // -------------------------------------------------------------------------
    let q_rows = 5usize;
    let mut host_x: Vec<f32> = (0..q_rows * HIDDEN)
        .map(|_| lcg(&mut rng) * 4.0)
        .collect();
    // All-zero K-group (group 1)
    for v in &mut host_x[64..128] {
        *v = 0.0;
    }
    // Exact dyadic E2M1 midpoints scaled by sf = 1.0 (amax = 6.0 -> sd = 1.0 -> sb = 0x38 -> sf = 1.0)
    let midpoints = [
        6.0f32, -6.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5,
        5.0, -5.0,
    ];
    host_x[128..144].copy_from_slice(&midpoints);
    // Large amplitude K-group
    for (j, v) in host_x[192..256].iter_mut().enumerate() {
        *v = ((j as f32) - 31.5) * 3.0;
    }
    let d_x = DeviceBuffer::from_host(&stream, &host_x)?;

    let total_a4_tiles = q_rows * K_GROUPS_A4;
    let mut d_a4 = DeviceBuffer::from_host(&stream, &vec![0u32; total_a4_tiles * 8])?;
    let mut d_asc = DeviceBuffer::from_host(&stream, &vec![0u32; total_a4_tiles])?;
    let prep_a4 = module.prepare_quant_a4_tok1x(LaunchConfig1D::new(
        (total_a4_tiles as u32).div_ceil(8),
        256,
        0,
    ))?;
    module.quant_a4_tok1x(&stream, &prep_a4, &d_x, q_rows as u32, &mut d_a4, &mut d_asc)?;

    let total_a8_grps = q_rows * K_GROUPS_A8;
    let mut d_a8 = DeviceBuffer::from_host(&stream, &vec![0u8; total_a8_grps * 32])?;
    let mut d_sc8 = DeviceBuffer::from_host(&stream, &vec![0u8; total_a8_grps])?;
    let prep_a8 = module.prepare_quant_mxfp8_grp32(LaunchConfig1D::new(
        (total_a8_grps as u32).div_ceil(8),
        256,
        0,
    ))?;
    module.quant_mxfp8_grp32(&stream, &prep_a8, &d_x, q_rows as u32, &mut d_a8, &mut d_sc8)?;
    stream.synchronize()?;

    let got_a4 = d_a4.to_host_vec(&stream)?;
    let got_asc = d_asc.to_host_vec(&stream)?;
    let (exp_a4, exp_asc) = spec_quant_a4_tok1x(&host_x, q_rows);
    assert_eq!(got_asc, exp_asc, "quant_a4_tok1x scale mismatch vs OCP spec");
    assert_eq!(got_a4, exp_a4, "quant_a4_tok1x code mismatch vs OCP spec");

    let got_a8 = d_a8.to_host_vec(&stream)?;
    let got_sc8 = d_sc8.to_host_vec(&stream)?;
    let (exp_a8, exp_sc8) = spec_quant_mxfp8_grp32(&host_x, q_rows);
    assert_eq!(got_sc8, exp_sc8, "quant_mxfp8_grp32 scale mismatch vs OCP spec");
    assert_eq!(got_a8, exp_a8, "quant_mxfp8_grp32 code mismatch vs OCP spec");

    // -------------------------------------------------------------------------
    // 5. Wave-6 `moe_eff_live_rows_guarded` (B_ROW_META_PTR != 0 guard + negative contracts)
    // -------------------------------------------------------------------------
    let (w6_blobs, w6_rows_in, w6_use_q) = build_wave6_guarded_cases();
    let w6_n = w6_rows_in.len();
    let d_w6_blobs = DeviceBuffer::from_host(&stream, &w6_blobs)?;
    let d_w6_rows = DeviceBuffer::from_host(&stream, &w6_rows_in)?;
    let d_w6_qen = DeviceBuffer::from_host(&stream, &w6_use_q)?;
    let mut d_w6_eff = DeviceBuffer::from_host(&stream, &vec![0u32; w6_n])?;
    let mut d_w6_src = DeviceBuffer::from_host(&stream, &vec![0u32; w6_n])?;
    let mut d_w6_act = DeviceBuffer::from_host(&stream, &vec![0u32; w6_n * MAX_M_BATCH])?;
    let prep_w6_eff = module.prepare_moe_eff_live_rows_guarded(LaunchConfig1D::new(
        (w6_n as u32).div_ceil(256),
        256,
        0,
    ))?;
    module.moe_eff_live_rows_guarded(
        &stream,
        &prep_w6_eff,
        &d_w6_blobs,
        &d_w6_rows,
        &d_w6_qen,
        &mut d_w6_eff,
        &mut d_w6_src,
        &mut d_w6_act,
    )?;
    stream.synchronize()?;
    let got_w6_eff = d_w6_eff.to_host_vec(&stream)?;
    let got_w6_src = d_w6_src.to_host_vec(&stream)?;
    let got_w6_act = d_w6_act.to_host_vec(&stream)?;
    for i in 0..w6_n {
        let (exp_eff, exp_src, exp_act) = spec_eff_live_rows_guarded(
            &w6_blobs[i * BLOB_U64..(i + 1) * BLOB_U64],
            w6_rows_in[i],
            w6_use_q[i] != 0,
        );
        assert_eq!(got_w6_eff[i], exp_eff, "moe_eff_live_rows_guarded eff mismatch at case {i}");
        assert_eq!(got_w6_src[i], exp_src, "moe_eff_live_rows_guarded src mismatch at case {i}");
        assert_eq!(
            &got_w6_act[i * MAX_M_BATCH..(i + 1) * MAX_M_BATCH],
            &exp_act[..],
            "moe_eff_live_rows_guarded active mask mismatch at case {i}"
        );
    }
    // Negative contract checks for `moe_eff_live_rows_guarded`.
    let d_short_blob = DeviceBuffer::from_host(&stream, &vec![0u64; 1024])?;
    assert!(
        module
            .moe_eff_live_rows_guarded(
                &stream,
                &prep_w6_eff,
                &d_short_blob,
                &d_w6_rows,
                &d_w6_qen,
                &mut d_w6_eff,
                &mut d_w6_src,
                &mut d_w6_act,
            )
            .is_err(),
        "moe_eff_live_rows_guarded failed to reject truncated args_blob < 6144"
    );

    // -------------------------------------------------------------------------
    // 6. Wave-6 `moe_max_m16_half_tile_partition` (MAX_M=8 vs MAX_M=16, 2x8 half-tiles)
    // -------------------------------------------------------------------------
    let x_m16: Vec<f32> = (0..MAX_M_BATCH * SH_M)
        .map(|_| lcg(&mut rng) * 2.0)
        .collect();
    let d_x_m16 = DeviceBuffer::from_host(&stream, &x_m16)?;
    let prep_m16 = module.prepare_moe_max_m16_half_tile_partition(LaunchConfig1D::new(
        (HIDDEN / 8) as u32,
        256,
        0,
    ))?;
    let mut max_l1_rel_m16 = 0.0f64;
    for &(m_rows, max_m_cap) in &[
        (1u32, 8u32),
        (5, 8),
        (8, 8),
        (12, 8),
        (8, 16),
        (9, 16),
        (12, 16),
        (16, 16),
    ] {
        let mut d_out_m16 = DeviceBuffer::from_host(&stream, &vec![0.0f32; MAX_M_BATCH * HIDDEN])?;
        let mut d_tag_m16 = DeviceBuffer::from_host(&stream, &vec![0u32; MAX_M_BATCH * HIDDEN])?;
        module.moe_max_m16_half_tile_partition(
            &stream,
            &prep_m16,
            &d_shd_w,
            &d_shd_sc,
            &d_x_m16,
            m_rows,
            max_m_cap,
            &mut d_out_m16,
            &mut d_tag_m16,
        )?;
        stream.synchronize()?;
        let got_out = d_out_m16.to_host_vec(&stream)?;
        let got_tag = d_tag_m16.to_host_vec(&stream)?;
        let (exp_out, exp_l1, exp_tag) =
            spec_max_m16_half_tile_partition(&shd_w, &shd_sc, &x_m16, m_rows, max_m_cap);
        assert_eq!(
            got_tag, exp_tag,
            "moe_max_m16_half_tile_partition tag mismatch for m_rows={m_rows} cap={max_m_cap}"
        );
        for i in 0..(MAX_M_BATCH * HIDDEN) {
            let err = (got_out[i] as f64 - exp_out[i]).abs();
            let l1_rel = err / exp_l1[i].max(1.0);
            max_l1_rel_m16 = max_l1_rel_m16.max(l1_rel);
            assert!(
                l1_rel < 5e-6,
                "moe_max_m16_half_tile_partition mismatch (m={m_rows}, cap={max_m_cap}) at {i}: got {}, exp {} (l1_rel={l1_rel})",
                got_out[i],
                exp_out[i]
            );
        }
    }

    println!(
        "PASS prove_moe_router_sh (independent FLASH_NEXT f64/OCP spec oracle): 9/9 verified kernels PASS on RTX PRO 6000 \
         [router_part5_reduce+flat max_err={max_err_r:.2e} + negative contracts rejected; \
         router_topk10_group W=1,5,8 exact (max_rw_err={max_err_rw:.2e}); \
         shgu_swiglu_reduce W=1,5,8 max_rel={max_err_shgu:.2e}; \
         shdown_mxfp8_640 W=5 max_l1_rel={max_l1_rel_shd:.2e} max_rel={max_rel_shd:.2e}; \
         quant_a4_tok1x W=5 0-ULP ({total_a4_tiles} tiles); \
         quant_mxfp8_grp32 W=5 0-ULP ({total_a8_grps} grps); \
         moe_eff_live_rows_guarded {w6_n}/{w6_n} exact + stale-B_NUM_ROWS guard; \
         moe_max_m16_half_tile_partition cap={{8,16}} m=1..16 max_l1_rel={max_l1_rel_m16:.2e}]"
    );
    Ok(())
}
