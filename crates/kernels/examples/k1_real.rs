// GPU proof for K1 on real checkpoint bytes. Run:
//   cargo run --release -p aks-kernels --example k1_real
//
// 1. Reads DevelopingDad layer-0 gate_proj experts 0..9 (E2M1 codes + CSF-decoded
//    E4M3 scales repacked into K1's u32 words), uploads them, launches
//    k1_gather_nvfp4, and checks outputs against a CPU reference that dequantizes
//    the SAME bytes and matvecs.
// 2. Times the grid pass and reports GB/s against the measured 1,618.6 GB/s
//    ceiling (gate G1 wants >= 90% of it).
//
// cudarc 0.19 API: CudaContext, stream.alloc_zeros/memcpy_htod/memcpy_dtoh,
// stream.launch_builder(&func).arg(..).launch(LaunchConfig).

use aks_core::csf::{decode_csf_scales, sf_plane_to_k1_words, tile_codes_b, tile_scales_b, tile_codes_a, tile_scales_a};
use aks_core::safetensors::{self, Header, Tensor};
use aks_core::scale_layout::nvfp4_decode_group;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::collections::BTreeMap;
use std::path::Path;

const DD: &str = "model-weights/AKS-inference-engine/DevelopingDad-NVFP4-Abliterated";
const CEILING_GBS: f64 = 1618.6;
const PEAK_GBS: f64 = 1792.0;
const N: usize = 640;
const K: usize = 2560;
const EXPERTS: usize = 10;
const M_TILES: usize = 30; // 16-row activation tiles, 3 per expert
const SPLIT_K: u32 = 8; // K/64 = 40 chunks; 5 per split slice

struct Cache {
    headers: BTreeMap<String, Header>,
}

fn get(
    root: &Path,
    idx: &safetensors::Index,
    cache: &mut Cache,
    name: &str,
) -> Result<(Vec<u8>, Tensor)> {
    let shard = idx
        .weight_map
        .get(name)
        .with_context(|| format!("{name} not in index"))?
        .clone();
    let p = root.join(&shard);
    if !cache.headers.contains_key(&shard) {
        cache
            .headers
            .insert(shard.clone(), safetensors::probe_path(&p, 16 << 20)?);
    }
    let h = &cache.headers[&shard];
    let t = h
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("{name} in {shard} header"))?
        .clone();
    let b = safetensors::read_tensor_bytes(&p, h, &t)?;
    Ok((b, t))
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

fn e2m1(v: u8) -> f32 {
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(v & 7) as usize] * if v & 8 != 0 { -1.0 } else { 1.0 }
}

fn e4m3(b: u8) -> f32 {
    if b == 0x7f {
        return f32::NAN;
    }
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0 {
        sign * m * 2f32.powi(-9)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

fn q_e2m1(v: f32) -> u8 {
    let t = [0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let a = v.abs();
    let mut best = 0usize;
    let mut bd = f32::MAX;
    for (i, &x) in t.iter().enumerate() {
        let d = (a - x).abs();
        if d < bd {
            bd = d;
            best = i;
        }
    }
    if v < 0.0 { (best | 8) as u8 } else { best as u8 }
}

fn f32_to_e4m3_ceil(v: f32) -> u8 {
    let mut best = 0u8;
    let mut bd = f32::INFINITY;
    for b in 0..127u8 {
        let q = e4m3(b);
        if q >= v && q - v < bd {
            bd = q - v;
            best = b;
        }
    }
    best
}

fn quantize_row(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let k = x.len();
    let mut codes = vec![0u8; k / 2];
    let mut scales = vec![0u8; k / 16];
    for g in 0..k / 16 {
        let grp = &x[g * 16..(g + 1) * 16];
        let amax = grp.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
        let sb = f32_to_e4m3_ceil(sd);
        scales[g] = sb;
        let sf = e4m3(sb);
        for j in 0..8 {
            let lo = q_e2m1(grp[2 * j] / sf);
            let hi = q_e2m1(grp[2 * j + 1] / sf);
            codes[g * 8 + j] = lo | (hi << 4);
        }
    }
    (codes, scales)
}

fn dequant_row(codes: &[u8], scales: &[u8]) -> Vec<f32> {
    let k = codes.len() * 2;
    let mut row = vec![0f32; k];
    for g in 0..k / 16 {
        let sf = e4m3(scales[g]);
        for j in 0..16 {
            let byte = codes[g * 8 + j / 2];
            let nib = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
            row[g * 16 + j] = e2m1(nib) * sf;
        }
    }
    row
}

fn main() -> Result<()> {
    let root = Path::new(DD);
    let idx_bytes = std::fs::read(root.join("model.safetensors.index.json"))?;
    let index = safetensors::load_index_json(&idx_bytes)?;
    let mut cache = Cache { headers: BTreeMap::new() };

    println!("K1 GPU proof: DevelopingDad layer-0 gate_proj, {EXPERTS} experts, N={N} K={K}");

    // Weights: per-expert codes [N][K/2]; K1 scale words [N][K/16] (u32-packed
    // per 64-K chunk, row-major, little-endian groups).
    let ablate = std::env::var("K1_ABLATE").is_ok();
    let mut w4 = Vec::new(); // row-major per expert [N][K/2], reference copy
    let mut sfb = Vec::new();
    let mut planes: Vec<Vec<u8>> = Vec::new();
    let mut w4_tiled = Vec::new();
    let mut sfb_tiled = Vec::new();
    for e in 0..EXPERTS {
        let base = format!("model.language_model.layers.0.mlp.experts.{e}.gate_proj");
        let (codes, _tw) = get(root, &index, &mut cache, &format!("{base}.weight"))?;
        ensure!(
            codes.len() == N * K / 2,
            "expert {e} codes {} B, want {}",
            codes.len(),
            N * K / 2
        );
        w4.extend_from_slice(&codes);
        w4_tiled.extend_from_slice(&tile_codes_b(&codes, N, K)?);

        let (fixed, tf) = get(root, &index, &mut cache, &format!("{base}.weight_scale.nvfp4_csf_fixed"))?;
        let (exc, _te) = get(root, &index, &mut cache, &format!("{base}.weight_scale.nvfp4_csf_exceptions"))?;
        let plane = decode_csf_scales(&fixed, tf.shape[0] as usize, tf.shape[1] as usize, &exc)?;
        ensure!(plane.len() == N * K / 16, "plane len {}", plane.len());
        planes.push(plane.clone());
        sfb.extend_from_slice(&sf_plane_to_k1_words(&plane, N, K)?);
        sfb_tiled.extend_from_slice(&tile_scales_b(&plane, N, K)?);
    }
    if ablate {
        for x in w4.iter_mut() { *x = 0x22; }
        for x in w4_tiled.iter_mut() { *x = 0x22; }
        for p in planes.iter_mut() { for x in p.iter_mut() { *x = 0x38; } }
        for x in sfb.iter_mut() { *x = 0x38; }
        for x in sfb_tiled.iter_mut() { *x = 0x38; }
    }
    ensure!(w4.len() == EXPERTS * N * K / 2, "w4 {}", w4.len());
    ensure!(sfb.len() == EXPERTS * N * K / 16, "sfb {}", sfb.len());

    // Activations: M_TILES x 16 rows; quantized, and dequantized from the SAME
    // bytes for the reference (K1 consumes A4 codes: the bit path is identical).
    let mut a4 = Vec::new();
    let mut asf = Vec::new();
    let mut a4_tiled = Vec::new();
    let mut asf_tiled = Vec::new();
    let mut xq: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut seed = 0xdead_beefu64;
    for t in 0..M_TILES {
        let mut tile = Vec::new();
        let mut tile_scales = Vec::new(); // [16][K/16] E4M3, row-major
        for _r in 0..16usize {
            let x: Vec<f32> = (0..K)
                .map(|_| (lcg(&mut seed) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0)
                .collect();
            let (codes, scales) = quantize_row(&x);
            a4.extend_from_slice(&codes);
            tile_scales.extend_from_slice(&scales);
            tile.push(dequant_row(&codes, &scales));
        }
        asf.extend_from_slice(&sf_plane_to_k1_words(&tile_scales, 16, K)?);
        a4_tiled.extend_from_slice(&tile_codes_a(&a4[t*16*(K/2)..(t+1)*16*(K/2)], 16, K)?);
        asf_tiled.extend_from_slice(&tile_scales_a(&tile_scales, 16, K)?);
        xq.push(tile);
    }
    if ablate {
        for x in a4.iter_mut() { *x = 0x22; }
        for x in a4_tiled.iter_mut() { *x = 0x22; }
        for x in asf.iter_mut() { *x = 0x38; }
        for x in asf_tiled.iter_mut() { *x = 0x38; }
    }
    let slot_map: Vec<i32> = (0..M_TILES).map(|t| (t % EXPERTS) as i32).collect();

    let ctx = CudaContext::new(0).context("CudaContext::new(0)")?;
    let module = ctx
        .load_module(Ptx::from_binary(aks_kernels::k1_cubin().to_vec()))
        .context("load_module(k1 cubin)")?;
    let func = module.load_function("k1_gather_nvfp4").context("load_function")?;
    let stream = ctx.default_stream();

    let mut d_w4 = stream.alloc_zeros::<u8>(w4_tiled.len())?;
    stream.memcpy_htod(&w4_tiled, &mut d_w4)?;
    let mut d_sfb = stream.alloc_zeros::<u8>(sfb_tiled.len())?;
    stream.memcpy_htod(&sfb_tiled, &mut d_sfb)?;
    let mut d_slots = stream.alloc_zeros::<i32>(slot_map.len())?;
    stream.memcpy_htod(&slot_map, &mut d_slots)?;
    let mut d_a4 = stream.alloc_zeros::<u8>(a4_tiled.len())?;
    stream.memcpy_htod(&a4_tiled, &mut d_a4)?;
    let mut d_asf = stream.alloc_zeros::<u8>(asf_tiled.len())?;
    stream.memcpy_htod(&asf_tiled, &mut d_asf)?;
    let out_len = M_TILES * 16 * N * SPLIT_K as usize;
    let mut d_out = stream.alloc_zeros::<f32>(out_len)?;

    let k_i32 = K as i32;
    let n_i32 = N as i32;
    let sk_i32 = SPLIT_K as i32;
    let cfg = LaunchConfig {
        grid_dim: (N as u32 / 64, SPLIT_K, M_TILES as u32),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 5760,
    };

    let launch = |stream: &cudarc::driver::CudaStream, d_out: &mut cudarc::driver::CudaSlice<f32>| -> Result<()> {
        // SAFETY: the argument list matches k1_gather_nvfp4's signature
        // (w4, w_scale, slot_map, a4, a_scale, out, K, N, split_k).
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&d_w4)
                .arg(&d_sfb)
                .arg(&d_slots)
                .arg(&d_a4)
                .arg(&d_asf)
                .arg(d_out)
                .arg(&k_i32)
                .arg(&n_i32)
                .arg(&sk_i32)
                .launch(cfg)
        }?;
        Ok(())
    };

    launch(&stream, &mut d_out)?;
    stream.synchronize()?;
    let mut out = vec![0f32; out_len];
    stream.memcpy_dtoh(&d_out, &mut out)?;

    let mut max_rel = 0f32;
    let mut worst = String::new();
    let mut checked = 0usize;
    for t in 0..M_TILES.min(6) {
        let e = slot_map[t] as usize;
        let plane = &planes[e];
        let woff = e * N * K / 2;
        for r in 0..16usize {
            let xr = &xq[t][r];
            for c in (0..N).step_by(13) {
                let mut refv = 0f32;
                for g in 0..K / 16 {
                    let sb = plane[c * (K / 16) + g];
                    let mut grp = [0f32; 16];
                    nvfp4_decode_group(
                        &w4[woff + c * (K / 2) + g * 8..woff + c * (K / 2) + g * 8 + 8],
                        sb,
                        &mut grp,
                    );
                    for j in 0..16 {
                        refv += xr[g * 16 + j] * grp[j];
                    }
                }
                let mut got = 0f32;
                for kt in 0..SPLIT_K as usize {
                    got += out[(t * 16 + r) * N * SPLIT_K as usize + kt * N + c];
                }
                let rel = (got - refv).abs() / refv.abs().max(1.0);
                if rel > max_rel {
                    max_rel = rel;
                    worst = format!("t{t} r{r} c{c} got {got} ref {refv}");
                }
                checked += 1;
            }
        }
    }
    println!(
        "PARITY: {checked} outputs, max_rel = {max_rel:.5} {}",
        if max_rel < 0.02 { "PASS" } else { "FAIL" }
    );
    if max_rel >= 0.02 {
        println!("  worst: {worst}");
    }
    ensure!(max_rel < 0.02, "parity failed: {worst}");

    // Bandwidth: one grid pass reads all EXPERTS experts' codes+scales (weights
    // tier only; activations negligible), from the DRAM working set.
    let bytes_per_sweep = (EXPERTS * (N * K / 2 + N * K / 16)) as f64;
    let iters = 100;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        launch(&stream, &mut d_out)?;
    }
    stream.synchronize()?;
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let gbs = bytes_per_sweep / dt / 1e9;
    println!(
        "BANDWIDTH: {bytes_per_sweep:.0} B/sweep in {:.4} ms -> {gbs:.1} GB/s = {:.1}% of peak, {:.1}% of ceiling (G1 gate: 90% of ceiling)",
        dt * 1e3,
        100.0 * gbs / PEAK_GBS,
        100.0 * gbs / CEILING_GBS
    );
    Ok(())
}