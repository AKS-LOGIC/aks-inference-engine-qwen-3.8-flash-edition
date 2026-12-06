// Correctness probe for the MXFP4 block-scale tile kernel.
//
// Builds a random E2M1 matrix with UE8M0 per-32 scales in the tiled layout the
// kernel consumes, quantises an activation to MXFP4 the same way quant_a4_mx
// does, runs k1_dense_mx_probe on the GPU, and diffs every output column against
// a CPU dequant reference that reads the SAME bytes.
//
//   cargo run --release -p aks-kernels --example mx_probe [-- N K KS]
//
// This exists because the trunk is OCP MXFP4 (UE8M0 per 32), not NVFP4, and the
// first native build produced garbage; a layout/instruction error must be
// isolated from engine wiring before any more performance work.

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn e2m1_val(b: u8) -> f32 {
    let m = E2M1[(b & 7) as usize];
    if b & 8 != 0 { -m } else { m }
}

fn ue8m0_to_f32(b: u8) -> f32 {
    f32::from_bits((b as u32) << 23)
}

fn q_e2m1(v: f32) -> u8 {
    let a = v.abs();
    let mut bi = 0usize;
    let mut bd = f32::INFINITY;
    for (i, &t) in E2M1.iter().enumerate() {
        let d = (a - t).abs();
        if d < bd { bd = d; bi = i; }
    }
    let mut n = bi as u8;
    if v < 0.0 { n |= 8; }
    n
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(256);
    let k: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(256);
    let ks: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    ensure!(n.is_multiple_of(64) && k.is_multiple_of(64), "n and k must be multiples of 64");
    ensure!(k.is_multiple_of(64 * ks), "ks must divide k/64");

    // ---- random MXFP4 weights, row-major then tiled -----------------------
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut codes = vec![0u8; n * k / 2];
    for b in codes.iter_mut() {
        let lo = (lcg(&mut seed) & 0xF) as u8;
        let hi = (lcg(&mut seed) & 0xF) as u8;
        *b = lo | (hi << 4);
    }
    // Scales in a realistic range: 2^-4 .. 2^-1.
    let mut scales = vec![0u8; n * k / 32];
    for s in scales.iter_mut() {
        *s = 123 + (lcg(&mut seed) % 4) as u8;
    }

    let tiles = (n / 64) * (k / 64);
    let mut w_tiled = vec![0u8; tiles * 2048];
    let mut ws_tiled = vec![0u8; tiles * 128];
    for cb in 0..n / 64 {
        for ki in 0..k / 64 {
            let t = cb * (k / 64) + ki;
            for row in 0..64usize {
                let src = (cb * 64 + row) * (k / 2) + ki * 32;
                let dst = t * 2048 + row * 32;
                w_tiled[dst..dst + 32].copy_from_slice(&codes[src..src + 32]);
                let ss = (cb * 64 + row) * (k / 32) + ki * 2;
                let ds = t * 128 + row * 2;
                ws_tiled[ds] = scales[ss];
                ws_tiled[ds + 1] = scales[ss + 1];
            }
        }
    }

    // ---- activation: f32 -> MXFP4, replicated into 16 A rows --------------
    let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32) * 0.11 - 0.8).collect();
    let mut xq = vec![0f32; k];
    let mut a4 = vec![0u8; (k / 64) * 512];
    let mut asc = vec![0u8; (k / 64) * 32];
    for ck in 0..k / 64 {
        for g in 0..2usize {
            let mut amax = 0f32;
            for j in 0..32 {
                let v = x[ck * 64 + g * 32 + j];
                if v.abs() > amax { amax = v.abs(); }
            }
            let sd = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            let mut e = 0i32;
            let mut v = sd;
            while v >= 1.0 { v *= 0.5; e += 1; }
            while v < 0.5 { v *= 2.0; e -= 1; }
            let sb = ((e + 127).clamp(1, 254)) as u8;
            let sf = ue8m0_to_f32(sb);
            let mut bytes = [0u8; 16];
            for j in 0..16 {
                let lo = q_e2m1(x[ck * 64 + g * 32 + 2 * j] / sf);
                let hi = q_e2m1(x[ck * 64 + g * 32 + 2 * j + 1] / sf);
                bytes[j] = lo | (hi << 4);
            }
            for row in 0..16usize {
                let dst = ck * 512 + row * 32 + g * 16;
                a4[dst..dst + 16].copy_from_slice(&bytes);
                asc[ck * 32 + row * 2 + g] = sb;
            }
        }
    }
    for (i, dst) in xq.iter_mut().enumerate().take(k) {
        let ck = i / 64;
        let g = (i % 64) / 32;
        let j = i % 32;
        let byte = a4[ck * 512 + g * 16 + j / 2];
        let nib = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
        *dst = e2m1_val(nib) * ue8m0_to_f32(asc[ck * 32 + g]);
    }

    // ---- GPU ---------------------------------------------------------------
    let ctx = CudaContext::new(0).context("CudaContext::new(0)")?;
    let module = ctx
        .load_module(Ptx::from_src(aks_kernels::rustgpu_ptx().to_string()))
        .context("load_module(rustgpu ptx)")?;
    let ver: usize = std::env::args().nth(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let name = if ver == 2 { "k1_dense_mx_probe2" } else { "k1_dense_mx_probe" };
    let func = module.load_function(name).context("load_function")?;
    let stream = ctx.default_stream();

    let mut d_w = stream.alloc_zeros::<u8>(w_tiled.len())?;
    stream.memcpy_htod(&w_tiled, &mut d_w)?;
    let mut d_ws = stream.alloc_zeros::<u8>(ws_tiled.len())?;
    stream.memcpy_htod(&ws_tiled, &mut d_ws)?;
    let mut d_a4 = stream.alloc_zeros::<u8>(a4.len())?;
    stream.memcpy_htod(&a4, &mut d_a4)?;
    let mut d_asc = stream.alloc_zeros::<u8>(asc.len())?;
    stream.memcpy_htod(&asc, &mut d_asc)?;
    let d_out = stream.alloc_zeros::<f32>(n * ks)?;

    let n_i = n as i32;
    let k_i = k as i32;
    let ks_u = ks as u32;
    let mut outs = vec![0f32; n * ks];
    for slice in 0..ks {
        let ks_arg = slice as u32;
        let cfg = LaunchConfig {
            grid_dim: ((n / 64) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&d_w)
                .arg(&d_ws)
                .arg(&d_a4)
                .arg(&d_asc)
                .arg(&d_out)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&ks_u)
                .arg(&ks_arg)
                .launch(cfg)?;
        }
    }
    stream.synchronize()?;
    stream.memcpy_dtoh(&d_out, &mut outs)?;

    // ---- CPU reference on the same bytes ----------------------------------
    let mut bad = 0usize;
    let mut worst_rel = 0f32;
    let mut worst_col = 0usize;
    for c in 0..n {
        let mut want = 0f32;
        for i in 0..k {
            let byte = codes[c * (k / 2) + i / 2];
            let nib = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
            let w = e2m1_val(nib) * ue8m0_to_f32(scales[c * (k / 32) + i / 32]);
            want += w * xq[i];
        }
        let mut got = 0f32;
        for slice in 0..ks {
            got += outs[c * ks + slice];
        }
        let denom = want.abs().max(1e-3);
        let rel = (got - want).abs() / denom;
        if rel > worst_rel { worst_rel = rel; worst_col = c; }
        if rel > 2e-3 { bad += 1; }
    }
    println!(
        "mx_probe n={n} k={k} ks={ks}: {} / {n} columns mismatch (worst rel {worst_rel:.3e} at col {worst_col})",
        bad
    );
    for c in [0usize, 1, 7, 63] {
        if c >= n { break; }
        let mut want = 0f32;
        for i in 0..k {
            let byte = codes[c * (k / 2) + i / 2];
            let nib = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
            let w = e2m1_val(nib) * ue8m0_to_f32(scales[c * (k / 32) + i / 32]);
            want += w * xq[i];
        }
        let mut got = 0f32;
        for slice in 0..ks { got += outs[c * ks + slice]; }
        println!("  col {c:>3}: got {got:+.6}  want {want:+.6}");
    }
    if bad > 0 {
        println!("MXFP4 TILE KERNEL FAILED (v{ver})");
        std::process::exit(1);
    }
    // Throughput of one full pass over the matrix (the launch shape decode uses).
    let bytes = (n * k / 2 + n * k / 32) as u64;
    let iters = 50usize;
    let cfg_b = LaunchConfig {
        grid_dim: ((n / 64) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for slice in 0..ks {
            let ks_arg = slice as u32;
            unsafe {
                stream.launch_builder(&func)
                    .arg(&d_w).arg(&d_ws).arg(&d_a4).arg(&d_asc).arg(&d_out)
                    .arg(&n_i).arg(&k_i).arg(&ks_u).arg(&ks_arg)
                    .launch(cfg_b)?;
            }
        }
    }
    stream.synchronize()?;
    let secs = t0.elapsed().as_secs_f64() / iters as f64;
    println!(
        "  v{ver} n={n} k={k} ks={ks}: {:.1} us/pass  {:.0} GB/s",
        secs * 1e6,
        bytes as f64 / secs / 1e9
    );
    println!("MXFP4 TILE KERNEL OK (v{ver})");
    Ok(())
}
