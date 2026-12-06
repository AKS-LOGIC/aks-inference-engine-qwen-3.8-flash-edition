//! Packager for `.aksie` containers: converts raw safetensors with CSF scales
//! into a single 128-byte aligned `.aksie` file matching the locked Wave-8
//! single-path Blackwell `sm_120a` schema:
//!
//! - Target `lm_head.weight` -> native `MXFP8` (`F8_E4M3` + `U8` `UE8M0/32`, `head_fp8 = true`).
//! - All `2 * num_layers + 1` HyperConnection `input_mix_weight_{down,up}` -> native
//!   `MXFP8` (`F8_E4M3` + `U8` `UE8M0/32`, `hc_fp8 = true`).
//! - Dense trunk (`linear_attn.*`, `self_attn.*`, `shared_expert.*`) -> native `MXFP8`
//!   (`F8_E4M3` + `U8` `UE8M0/32`, `trunk_nvfp4 = false`).
//! - Routed MoE experts -> pre-tiled 64x64 `NVFP4_TILED` + `E4M3_TILED` + required
//!   `weight_scale_2` (+ optional uniform `input_scale`).
//! - Dead `mtp.*` tensors are dropped completely (zero `mtp.*` in output).
//!
//! No fallback route and no guessed values: any missing geometry field, missing
//! expert global scale, unmapped expert suffix, or suboptimal non-MXFP8 trunk
//! weight is a hard REFUSAL.

use aks_core::container::{AksieMetadata, AksieWriter};
use aks_core::csf::{decode_csf_scales, tile_codes_b, tile_scales_b};
use crate::nvfp4_loader::ShardSet;
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::path::Path;

const MXFP8_GROUP_SIZE: usize = 32;
const E4M3_MAX: f32 = 448.0;
const UE8M0_UNIT: u8 = 127;

const DENSE_TRUNK_WEIGHT_SUFFIXES: [&str; 13] = [
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
];

#[inline]
fn is_target_hc_mix_weight(name: &str) -> bool {
    name.starts_with("model.language_model.")
        && (name.ends_with(".input_mix_weight_down.weight")
            || name.ends_with(".input_mix_weight_up.weight"))
}

#[inline]
fn is_dense_trunk_weight(name: &str) -> bool {
    name.starts_with("model.language_model.layers.")
        && DENSE_TRUNK_WEIGHT_SUFFIXES
            .iter()
            .any(|suf| name.ends_with(suf))
}

#[inline]
fn ue8m0_for_e4m3_amax(amax: f32) -> u8 {
    if amax == 0.0 || !amax.is_finite() {
        UE8M0_UNIT
    } else {
        let scaled = amax * (1.0f32 / E4M3_MAX);
        let exp = scaled.to_bits().wrapping_add(0x007F_FFFF) >> 23;
        exp.clamp(1, 254) as u8
    }
}

#[inline]
fn ue8m0_inv_scale(s: u8) -> f32 {
    if s >= 254 {
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits((254u32 - (s as u32)) << 23)
    }
}

/// Exact round-to-nearest-even `f32 -> F8_E4M3` (`E4M3FN`, saturating `±448.0`, never NaN).
#[inline]
fn f32_to_e4m3_rne(v: f32) -> u8 {
    if !v.is_finite() {
        return 0u8;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_v = f32::from_bits(bits & 0x7FFF_FFFF);
    if abs_v >= E4M3_MAX {
        return sign | 0x7E;
    }
    if abs_v == 0.0 {
        return sign;
    }
    let abs_bits = abs_v.to_bits();
    let f32_exp = ((abs_bits >> 23) as i32) - 127;
    if f32_exp >= -6 {
        let e4 = (f32_exp + 7) as u32;
        let f32_mant = abs_bits & 0x007F_FFFF;
        let m3 = f32_mant >> 20;
        let rem = f32_mant & 0x000F_FFFF;
        let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0);
        let code = (((e4 << 3) | m3) + u32::from(round_up)).min(0x7E);
        sign | (code as u8)
    } else {
        let scaled = abs_v * 512.0f32;
        let n = scaled as u32;
        let frac = scaled - (n as f32);
        let round_up = frac > 0.5 || (frac == 0.5 && (n & 1) != 0);
        let code = n + u32::from(round_up);
        sign | (code as u8)
    }
}

fn quantize_bf16_matrix_to_mxfp8(
    bf16_raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        cols > 0 && cols.is_multiple_of(MXFP8_GROUP_SIZE),
        "REFUSED: MXFP8 cols={cols} must be a non-zero multiple of {MXFP8_GROUP_SIZE}"
    );
    let groups = cols / MXFP8_GROUP_SIZE;
    let row_bf16_b = cols * 2;
    ensure!(
        bf16_raw.len() == rows * row_bf16_b,
        "REFUSED: BF16 payload len {} != rows({rows}) * cols({cols}) * 2",
        bf16_raw.len()
    );
    let mut out_w = vec![0u8; rows * cols];
    let mut out_s = vec![0u8; rows * groups];

    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let n_threads = if rows * cols < 65_536 {
        1
    } else {
        max_threads.min(rows.div_ceil(16)).max(1)
    };
    let rows_per_t = rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut rem_b = bf16_raw;
        let mut rem_w = out_w.as_mut_slice();
        let mut rem_s = out_s.as_mut_slice();
        while !rem_w.is_empty() {
            let take = (rem_w.len() / cols).min(rows_per_t);
            let (bc, br) = rem_b.split_at(take * row_bf16_b);
            let (wc, wr) = rem_w.split_at_mut(take * cols);
            let (sc, sr) = rem_s.split_at_mut(take * groups);
            rem_b = br;
            rem_w = wr;
            rem_s = sr;
            scope.spawn(move || {
                let mut vals = [0.0f32; MXFP8_GROUP_SIZE];
                for r in 0..take {
                    let row_b = &bc[r * row_bf16_b..(r + 1) * row_bf16_b];
                    let row_w = &mut wc[r * cols..(r + 1) * cols];
                    let row_s = &mut sc[r * groups..(r + 1) * groups];
                    for (g, slot_s) in row_s.iter_mut().enumerate().take(groups) {
                        let b_off = g * (MXFP8_GROUP_SIZE * 2);
                        let w_off = g * MXFP8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for i in 0..MXFP8_GROUP_SIZE {
                            let x = f32::from_bits(
                                (u16::from_le_bytes([row_b[b_off + i * 2], row_b[b_off + i * 2 + 1]])
                                    as u32)
                                    << 16,
                            );
                            let x_fin = if x.is_finite() { x } else { 0.0f32 };
                            vals[i] = x_fin;
                            let ax = x_fin.abs();
                            if ax > amax {
                                amax = ax;
                            }
                        }
                        let sb = ue8m0_for_e4m3_amax(amax);
                        let inv_s = ue8m0_inv_scale(sb);
                        *slot_s = sb;
                        for i in 0..MXFP8_GROUP_SIZE {
                            row_w[w_off + i] = f32_to_e4m3_rne(vals[i] * inv_s);
                        }
                    }
                }
            });
        }
    });

    Ok((out_w, out_s))
}

/// Read one model-geometry field, or refuse.
fn text_dim(cfg: &serde_json::Value, config_path: &Path, field: &str) -> Result<usize> {
    let v = cfg
        .get(field)
        .and_then(|v| v.as_u64())
        .with_context(|| {
            format!(
                "REFUSED (F5): {field} is missing or not an integer in {} — pack_model \
                 does not guess model geometry; a guessed value sizes the fused banks wrong",
                config_path.display()
            )
        })? as usize;
    ensure!(
        v > 0,
        "REFUSED (F5): {field} is 0 in {} — pack_model does not pack a zero-sized model",
        config_path.display()
    );
    Ok(v)
}

pub fn pack_model(src: &Path, out: &Path) -> Result<()> {
    ensure!(
        out.extension().and_then(|x| x.to_str()) == Some("aksie"),
        "REFUSED: output file must have .aksie extension (got {})",
        out.display()
    );

    let config_path = src.join("config.json");
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&config_path)?)
        .context("parse config.json")?;
    let text_cfg = match cfg.get("text_config") {
        Some(t) => {
            ensure!(
                t.is_object(),
                "REFUSED (F5): text_config in {} is present but is not an object — \
                 pack_model will not fall back to the top-level config and guess the geometry",
                config_path.display()
            );
            t
        }
        None => &cfg,
    };

    let hidden_size = text_dim(text_cfg, &config_path, "hidden_size")?;
    let num_layers = text_dim(text_cfg, &config_path, "num_hidden_layers")?;
    let num_experts = text_dim(text_cfg, &config_path, "num_experts")?;
    let num_experts_per_tok = text_dim(text_cfg, &config_path, "num_experts_per_tok")?;
    let vocab_size = text_dim(text_cfg, &config_path, "vocab_size")?;
    let arch = cfg
        .get("architectures")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|s| s.as_str())
        .map(str::to_string)
        .with_context(|| {
            format!(
                "REFUSED (F5): architectures[0] is absent in {} — the container is not \
                 stamped with a guessed arch; the fused boot dispatches on this string",
                config_path.display()
            )
        })?;

    let meta = AksieMetadata {
        model_name: src
            .file_name()
            .with_context(|| format!("REFUSED: {} has no final path component", src.display()))?
            .to_string_lossy()
            .into_owned(),
        arch,
        hidden_size,
        num_layers,
        num_experts,
        num_experts_per_tok,
        vocab_size,
        tensors: BTreeMap::new(),
    };

    println!("Creating Wave-8 single-path .aksie container: {}", out.display());
    let mut writer = AksieWriter::create(out, meta)?;
    let mut ss = ShardSet::open(src)?;

    // 1. Pack non-expert dense weights:
    //    - Drop all dead `mtp.*` keys.
    //    - Emit `lm_head.weight`, all `2 * num_layers + 1` HC `input_mix_weight_{down,up}`,
    //      and all dense trunk projections in native `MXFP8` (`F8_E4M3` + `U8` `UE8M0/32`).
    println!("--- Section 1: Non-Expert Dense Weights (native MXFP8 head/HC/trunk, zero mtp.*) ---");
    let all_keys: Vec<String> = ss.index.weight_map.keys().cloned().collect();
    let skipped_mtp = all_keys.iter().filter(|k| k.starts_with("mtp.")).count();

    const PACKABLE_EXPERT_SUFFIXES: [&str; 6] = [
        ".weight",
        ".weight_scale",
        ".weight_scale_2",
        ".input_scale",
        ".weight_scale.nvfp4_csf_fixed",
        ".weight_scale.nvfp4_csf_exceptions",
    ];
    let stray: Vec<String> = all_keys
        .iter()
        .filter(|k| {
            !k.starts_with("mtp.")
                && k.contains(".experts.")
                && !PACKABLE_EXPERT_SUFFIXES.iter().any(|&suf| k.ends_with(suf))
        })
        .cloned()
        .collect();
    ensure!(
        stray.is_empty(),
        "REFUSED (F5): {} expert-class checkpoint key(s) match no suffix pack_model tiles: {}",
        stray.len(),
        stray.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
    );

    let dense_keys: Vec<String> = all_keys
        .into_iter()
        .filter(|k| !k.starts_with("mtp.") && !k.contains(".experts."))
        .collect();
    println!(
        "Found {} active dense tensors (dropping {} dead mtp.* keys)...",
        dense_keys.len(),
        skipped_mtp
    );

    let mut dense_bytes = 0u64;
    let mut head_mxfp8_packed = false;
    let mut hc_mxfp8_packed = 0usize;
    let mut trunk_mxfp8_packed = 0usize;

    for (i, name) in dense_keys.iter().enumerate() {
        let t = ss.tensor(name)?;
        let bytes = ss.read(name)?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();

        let is_head = name == "lm_head.weight";
        let is_hc = is_target_hc_mix_weight(name);
        let is_trunk = is_dense_trunk_weight(name);

        if is_head || is_hc || is_trunk {
            match t.dtype_name.as_str() {
                "BF16" => {
                    ensure!(
                        shape.len() == 2 && shape[1].is_multiple_of(MXFP8_GROUP_SIZE),
                        "REFUSED: {name} shape {:?} incompatible with native MXFP8",
                        shape
                    );
                    let s_name = format!("{name}_scale");
                    ensure!(
                        !ss.index.weight_map.contains_key(&s_name),
                        "REFUSED: BF16 tensor {name} unexpectedly already has {s_name}"
                    );
                    let (w_mx, s_mx) = quantize_bf16_matrix_to_mxfp8(&bytes, shape[0], shape[1])?;
                    writer.write_tensor(name, "F8_E4M3", &shape, &w_mx)?;
                    writer.write_tensor(&s_name, "U8", &[shape[0], shape[1] / MXFP8_GROUP_SIZE], &s_mx)?;
                    dense_bytes += (w_mx.len() + s_mx.len()) as u64;
                }
                "F8_E4M3" => {
                    let s_name = format!("{name}_scale");
                    ensure!(
                        ss.index.weight_map.contains_key(&s_name),
                        "REFUSED: F8_E4M3 tensor {name} is missing its UE8M0 scale {s_name}"
                    );
                    let st = ss.tensor(&s_name)?;
                    ensure!(
                        st.dtype_name == "U8",
                        "REFUSED: MXFP8 scale {s_name} must be U8, got {}",
                        st.dtype_name
                    );
                    writer.write_tensor(name, "F8_E4M3", &shape, &bytes)?;
                    dense_bytes += bytes.len() as u64;
                }
                other => bail!(
                    "REFUSED: {name} has unsupported dtype {other:?} — Wave-8 requires native MXFP8 (F8_E4M3+U8) or BF16 source to quantize"
                ),
            }
            if is_head {
                head_mxfp8_packed = true;
            } else if is_hc {
                hc_mxfp8_packed += 1;
            } else if is_trunk {
                trunk_mxfp8_packed += 1;
            }
        } else {
            writer.write_tensor(name, &t.dtype_name, &shape, &bytes)?;
            dense_bytes += bytes.len() as u64;
        }

        if (i + 1).is_multiple_of(500) || i + 1 == dense_keys.len() {
            println!(
                "  wrote {} / {} dense tensors ({:.2} GB)",
                i + 1,
                dense_keys.len(),
                dense_bytes as f64 / 1e9
            );
        }
    }

    let expected_hc_weights = 2 * (2 * num_layers + 1);
    ensure!(
        head_mxfp8_packed,
        "REFUSED (F5): lm_head.weight was not packed as native MXFP8"
    );
    ensure!(
        hc_mxfp8_packed == expected_hc_weights,
        "REFUSED (F5): packed {hc_mxfp8_packed} HC MXFP8 weights, expected {expected_hc_weights}"
    );
    ensure!(
        trunk_mxfp8_packed > 0,
        "REFUSED (F5): packed 0 dense trunk MXFP8 weights"
    );

    // 2. Pack and pre-tile every layer x every expert x 3 projections (`NVFP4_TILED` + `E4M3_TILED`).
    println!(
        "--- Section 2: MoE Expert Arenas ({num_layers} layers x {num_experts} experts x 3 projs) ---"
    );
    let t_experts_start = std::time::Instant::now();
    let mut expert_bytes = 0u64;
    let mut global_scale_packed = 0usize;
    let mut input_scale_packed = 0usize;
    let mut input_scale_missing = 0usize;
    for l in 0..num_layers {
        let t_layer = std::time::Instant::now();
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            for e in 0..num_experts {
                let base = format!("model.language_model.layers.{l}.mlp.experts.{e}.{proj}");
                let w_name = format!("{base}.weight");
                let w = ss.read(&w_name)?;
                let wt = ss.tensor(&w_name)?;
                let (n, k) = (wt.shape[0] as usize, wt.shape[1] as usize * 2);

                let fx_name = format!("{base}.weight_scale.nvfp4_csf_fixed");
                let ex_name = format!("{base}.weight_scale.nvfp4_csf_exceptions");
                let fx = ss.tensor(&fx_name)?;
                let fixed = ss.read(&fx_name)?;
                let exc = ss.read(&ex_name)?;
                let plane = decode_csf_scales(&fixed, fx.shape[0] as usize, fx.shape[1] as usize, &exc)?;
                ensure!(
                    !plane.contains(&0x7f),
                    "CSF scale plane contains E4M3 NaN (0x7f) for {base}"
                );

                let tiled_codes = tile_codes_b(&w, n, k)?;
                let tiled_scales = tile_scales_b(&plane, n, k)?;

                writer.write_tensor(&format!("{base}.weight_tiled"), "NVFP4_TILED", &[n, k], &tiled_codes)?;
                writer.write_tensor(&format!("{base}.scale_tiled"), "E4M3_TILED", &[n, k / 16], &tiled_scales)?;
                expert_bytes += (tiled_codes.len() + tiled_scales.len()) as u64;

                let s2_name = format!("{base}.weight_scale_2");
                ensure!(
                    ss.index.weight_map.contains_key(&s2_name),
                    "REFUSED (F5): {w_name} is an NVFP4 expert with no {s2_name}"
                );
                let s2 = ss.tensor(&s2_name)?;
                let s2_bytes = ss.read(&s2_name)?;
                let s2_shape: Vec<usize> = s2.shape.iter().map(|&d| d as usize).collect();
                writer.write_tensor(&s2_name, &s2.dtype_name, &s2_shape, &s2_bytes)?;
                global_scale_packed += 1;

                let is_name = format!("{base}.input_scale");
                if ss.index.weight_map.contains_key(&is_name) {
                    let it = ss.tensor(&is_name)?;
                    let ib = ss.read(&is_name)?;
                    let i_shape: Vec<usize> = it.shape.iter().map(|&d| d as usize).collect();
                    writer.write_tensor(&is_name, &it.dtype_name, &i_shape, &ib)?;
                    input_scale_packed += 1;
                } else {
                    input_scale_missing += 1;
                }
            }
        }
        let elapsed_layer = t_layer.elapsed().as_secs_f64();
        println!(
            "  Layer {:2}/{} complete ({num_experts} experts, {:.2} GB total expert data, {:.1}s for layer)",
            l + 1,
            num_layers,
            expert_bytes as f64 / 1e9,
            elapsed_layer
        );
    }
    let total_expert_s = t_experts_start.elapsed().as_secs_f64();
    println!(
        "All {} layers of experts packed in {:.1}s ({:.2} GB/s throughput)",
        num_layers,
        total_expert_s,
        (expert_bytes as f64 / 1e9) / total_expert_s
    );
    ensure!(
        global_scale_packed == num_layers * num_experts * 3,
        "REFUSED (F5): wrote {global_scale_packed} expert global scales for a \
         {num_layers}x{num_experts}x3 arena"
    );
    ensure!(
        input_scale_packed == 0 || input_scale_missing == 0,
        "REFUSED (F5): input_scale present for {input_scale_packed} routed expert projs but \
         missing for {input_scale_missing}"
    );

    println!("--- Section 3: Finalizing Container Header ---");
    ensure!(
        expert_bytes > 0 && dense_bytes > 0,
        "REFUSED (F5): {} would carry {} B dense and {} B expert payload",
        out.display(),
        dense_bytes,
        expert_bytes
    );
    writer.finish()?;
    let total_gb = (dense_bytes + expert_bytes) as f64 / 1e9;
    println!(
        "SUCCESS: Wave-8 container packaged -> {} ({:.2} GB total payload, head_fp8=true, hc_fp8=true, trunk_nvfp4=false, mtp=0)",
        out.display(),
        total_gb
    );
    Ok(())
}
