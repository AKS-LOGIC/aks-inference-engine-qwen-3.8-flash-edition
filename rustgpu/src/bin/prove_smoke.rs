//! Host driver & GPU numeric oracle for Phase 0 `verified::smoke` kernels.

#[path = "../verified/smoke.rs"]
pub mod smoke;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { smoke::kernels::load(&ctx) }?;

    // 1. Test `smoke_vec_scale_add` (`&mut [f32]` + launch contract).
    let n = 1000usize; // deliberately non-multiple of 256 to exercise tail guard
    let scale = 2.25f32;
    let host_a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 10.0).collect();
    let host_b: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.25).collect();

    let d_a = DeviceBuffer::from_host(&stream, &host_a)?;
    let d_b = DeviceBuffer::from_host(&stream, &host_b)?;
    let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; n])?;

    let grid_x = (n as u32).div_ceil(smoke::BLOCK_SIZE);
    let cfg = LaunchConfig1D::new(grid_x, smoke::BLOCK_SIZE, 0);
    let prep = module.prepare_smoke_vec_scale_add(cfg)?;
    module.smoke_vec_scale_add(&stream, &prep, &d_a, &d_b, scale, &mut d_out)?;
    stream.synchronize()?;

    let got = d_out.to_host_vec(&stream)?;
    for i in 0..n {
        let exp = host_a[i] * scale + host_b[i];
        assert!(
            (got[i] - exp).abs() < 1e-4,
            "smoke_vec_scale_add mismatch at {i}: got {}, expected {exp}",
            got[i]
        );
    }

    // Negative launch-contract check: wrong block size must be rejected before launch.
    let bad_cfg = LaunchConfig1D::new(grid_x, 128, 0);
    assert!(
        module.prepare_smoke_vec_scale_add(bad_cfg).is_err(),
        "launch contract failed to reject block size 128 != 256"
    );

    // 2. Test `smoke_block_reduce` (2-phase warp + SharedArray reduction).
    let blocks = 4u32;
    let total = (blocks * smoke::BLOCK_SIZE) as usize;
    let host_in: Vec<f32> = (0..total).map(|i| ((i % 256) + 1) as f32).collect();
    let d_in = DeviceBuffer::from_host(&stream, &host_in)?;
    let mut d_red = DeviceBuffer::from_host(&stream, &vec![0.0f32; total])?;

    let red_cfg = LaunchConfig1D::new(blocks, smoke::BLOCK_SIZE, 0);
    let prep_red = module.prepare_smoke_block_reduce(red_cfg)?;
    module.smoke_block_reduce(&stream, &prep_red, &d_in, &mut d_red)?;
    stream.synchronize()?;

    let got_red = d_red.to_host_vec(&stream)?;
    let expected_sum: f32 = (1..=256).sum::<u32>() as f32; // 32896.0
    for (i, &v) in got_red.iter().enumerate() {
        assert!(
            (v - expected_sum).abs() < 1e-3,
            "smoke_block_reduce mismatch at {i}: got {v}, expected {expected_sum}"
        );
    }

    println!(
        "PASS prove_smoke: smoke_vec_scale_add ({n} elems, negative contract rejected) + smoke_block_reduce ({total} threads, sum={expected_sum})"
    );
    Ok(())
}
