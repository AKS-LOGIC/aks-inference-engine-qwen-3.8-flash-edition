//! Host driver & RTX PRO 6000 GPU numeric oracle for Track P2 (`verified::moe_tma_ring`).
//!
//! **Anti-Circularity Oracle (`#153`):**
//! Every reference value is computed in `f64` straight from the independent `Qwen3.8-Flash-Next`
//! (`FLASH_NEXT`: `D=2560, I_MOE=640, E=512, K_TOPK=10, VERIFY_W=8`, `d_dense_part=2<<20`)
//! mathematical layer equations — textbook `sigmoid(z) = 1 / (1 + exp(-z))`, textbook
//! `SwiGLU(g, u) = (g * w_g) * sigmoid(g * w_g) * (u * w_u)`, textbook NVFP4 block scale
//! `amax / 6.0` (0.5 zero fallback), and textbook MoE routed+shared residual — across
//! full `FLASH_NEXT` shapes, `M=5` (`B5`) / `ng=60` worst-case scratch boundaries,
//! non-256-aligned tails, zero inputs, and large-magnitude inputs, plus negative launch-contract checks.

#[path = "../verified/moe_tma_ring.rs"]
pub mod moe_tma_ring;

use std::mem::MaybeUninit;

use cuda_core::{
    CudaContext, DeviceBuffer, LaunchConfig1D,
    sys::{
        self as cuda_sys, CUtensorMap, CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE, cuTensorMapEncodeTiled,
    },
};
use cuda_device::tma::TmaDescriptor;

/// Independent `f64` textbook sigmoid `1 / (1 + exp(-x))` (never copied from device code).
fn textbook_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Independent `f64` textbook `Qwen3.8-Flash-Next` SwiGLU `(g * wg) * sigmoid(g * wg) * (u * wu)`.
fn textbook_swiglu_f64(g: f64, u: f64, wg: f64, wu: f64) -> f64 {
    let gv = g * wg;
    let uv = u * wu;
    gv * textbook_sigmoid_f64(gv) * uv
}

fn create_tma_descriptor(
    global_address: *mut std::ffi::c_void,
    width: u64,
    height: u64,
    tile_width: u32,
    tile_height: u32,
) -> Result<TmaDescriptor, Box<dyn std::error::Error>> {
    let mut tensor_map = MaybeUninit::<CUtensorMap>::uninit();
    let global_dim: [u64; 2] = [width, height];
    let global_strides: [u64; 1] = [width * std::mem::size_of::<f32>() as u64];
    let box_dim: [u32; 2] = [tile_width, tile_height];
    let element_strides: [u32; 2] = [1, 1];

    let result = unsafe {
        cuTensorMapEncodeTiled(
            tensor_map.as_mut_ptr(),
            CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            2,
            global_address,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            element_strides.as_ptr(),
            CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
            CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE,
            CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if result != cuda_sys::cudaError_enum_CUDA_SUCCESS {
        return Err(format!("cuTensorMapEncodeTiled failed: {result:?}").into());
    }
    Ok(unsafe { tensor_map.as_ptr().cast::<TmaDescriptor>().read() })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Independent `FLASH_NEXT` + host `native_engine.rs` capacity sanity check (never circular).
    assert_eq!(moe_tma_ring::D_MODEL, 2_560);
    assert_eq!(moe_tma_ring::I_MOE, 640);
    assert_eq!(moe_tma_ring::N_EXPERTS, 512);
    assert_eq!(moe_tma_ring::K_TOPK, 10);
    assert_eq!(moe_tma_ring::LIVE_ROWS_MAX, 8);
    // Worst-case `ng=60` (`600` pairs) scratch end must stay strictly below `shdown` persistent counters.
    let max_spk2_end = moe_tma_ring::moe_gu_dense_part_off(
        moe_tma_ring::SPK2_MAX_PAIRS - 1,
        1,
        moe_tma_ring::LIVE_ROWS_MAX - 1,
        moe_tma_ring::COLBLK_COLS - 1,
    ) + 512
        + 1;
    assert_eq!(max_spk2_end, 1_300_800);
    assert!(max_spk2_end < moe_tma_ring::SHDOWN_CTR_OFF);

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { moe_tma_ring::kernels::load(&ctx) }?;

    // ---- 1. `moe_gu_tma_ring3_stage` (3-stage 9,216 B/stage Gate+Up TMA ring, 10 stages) ----
    {
        let total_h = moe_tma_ring::GU_TILE_HEIGHT * moe_tma_ring::GU_SPK2_STAGES;
        let total_elems = (moe_tma_ring::GU_TILE_WIDTH * total_h) as usize;
        let host_src: Vec<f32> = (0..total_elems)
            .map(|i| {
                let st = i / moe_tma_ring::GU_STAGE_ELEMS;
                let rem = i % moe_tma_ring::GU_STAGE_ELEMS;
                let tid = rem % moe_tma_ring::RING_CONSUMER_THREADS;
                (((st as i32) - 4) as f32) * 0.03 + (((tid % 13) as f32) - 6.0) * 0.01
            })
            .collect();
        let d_src = DeviceBuffer::from_host(&stream, &host_src)?;
        let mut d_out = DeviceBuffer::from_host(
            &stream,
            &vec![0.0f32; moe_tma_ring::RING_CONSUMER_THREADS],
        )?;
        let tmap = create_tma_descriptor(
            d_src.cu_deviceptr() as *mut std::ffi::c_void,
            u64::from(moe_tma_ring::GU_TILE_WIDTH),
            u64::from(total_h),
            moe_tma_ring::GU_TILE_WIDTH,
            moe_tma_ring::GU_TILE_HEIGHT,
        )?;
        let wg_s = 0.75f32;
        let wu_s = 1.25f32;
        let cfg = LaunchConfig1D::new(1, moe_tma_ring::RING_BLOCK_SIZE, 0);
        let prep = module.prepare_moe_gu_tma_ring3_stage(cfg)?;
        unsafe {
            module.moe_gu_tma_ring3_stage(&stream, &prep, tmap, wg_s, wu_s, &mut d_out)?;
        }
        stream.synchronize()?;

        assert!(
            module
                .prepare_moe_gu_tma_ring3_stage(LaunchConfig1D::new(1, 256, 0))
                .is_err(),
            "moe_gu_tma_ring3_stage contract failed to reject block=256 != 288"
        );

        let got = d_out.to_host_vec(&stream)?;
        for tid in 0..moe_tma_ring::RING_CONSUMER_THREADS {
            let mut g_acc = 0.0f64;
            let mut u_acc = 0.0f64;
            for st in 0..(moe_tma_ring::GU_SPK2_STAGES as usize) {
                let mut ssum = 0.0f64;
                for k in 0..moe_tma_ring::GU_ITERS_PER_STAGE {
                    ssum += f64::from(
                        host_src[st * moe_tma_ring::GU_STAGE_ELEMS
                            + k * moe_tma_ring::RING_CONSUMER_THREADS
                            + tid],
                    );
                }
                if st < (moe_tma_ring::GU_SPK2_HALF_STAGES as usize) {
                    g_acc += ssum;
                } else {
                    u_acc += ssum;
                }
            }
            let exp = textbook_swiglu_f64(g_acc, u_acc, f64::from(wg_s), f64::from(wu_s));
            assert!(
                (f64::from(got[tid]) - exp).abs() < 1e-3,
                "moe_gu_tma_ring3_stage mismatch at tid={tid}: got={}, exp={exp}",
                got[tid]
            );
        }
    }

    // ---- 2. `moe_down_tma_ring3_stage` (3-stage 11,520 B/stage cross-vb Down TMA ring, 6 halves) ----
    {
        let total_h = moe_tma_ring::DN_TILE_HEIGHT * moe_tma_ring::DN_RING_HALVES;
        let total_elems = (moe_tma_ring::DN_TILE_WIDTH * total_h) as usize;
        let host_src: Vec<f32> = (0..total_elems)
            .map(|i| {
                let st = i / moe_tma_ring::DN_STAGE_ELEMS;
                let rem = i % moe_tma_ring::DN_STAGE_ELEMS;
                let lane = rem % 17;
                ((st + 1) as f32) * 0.1 + (lane as f32) * 0.02
            })
            .collect();
        let d_src = DeviceBuffer::from_host(&stream, &host_src)?;
        let mut d_out = DeviceBuffer::from_host(
            &stream,
            &vec![0.0f32; moe_tma_ring::RING_CONSUMER_THREADS],
        )?;
        let tmap = create_tma_descriptor(
            d_src.cu_deviceptr() as *mut std::ffi::c_void,
            u64::from(moe_tma_ring::DN_TILE_WIDTH),
            u64::from(total_h),
            moe_tma_ring::DN_TILE_WIDTH,
            moe_tma_ring::DN_TILE_HEIGHT,
        )?;
        let cfg = LaunchConfig1D::new(1, moe_tma_ring::RING_BLOCK_SIZE, 0);
        let prep = module.prepare_moe_down_tma_ring3_stage(cfg)?;
        unsafe {
            module.moe_down_tma_ring3_stage(&stream, &prep, tmap, &mut d_out)?;
        }
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        for tid in 0..moe_tma_ring::RING_CONSUMER_THREADS {
            let mut exp = 0.0f64;
            for h in 0..(moe_tma_ring::DN_RING_HALVES as usize) {
                let vb_scale = ((h / 2) + 1) as f64;
                let mut csum = 0.0f64;
                for k in 0..moe_tma_ring::DN_ITERS_PER_HALF {
                    csum += f64::from(
                        host_src[h * moe_tma_ring::DN_STAGE_ELEMS
                            + k * moe_tma_ring::RING_CONSUMER_THREADS
                            + tid],
                    );
                }
                exp += csum * vb_scale;
            }
            assert!(
                (f64::from(got[tid]) - exp).abs() < 1e-2,
                "moe_down_tma_ring3_stage mismatch at tid={tid}: got={}, exp={exp}",
                got[tid]
            );
        }
    }

    // ---- 3. `moe_gu_stage_a_sfa_ep` (Normal + all-zero NVFP4 fallback `0.5` edge case!) ----
    for &zero_case in &[false, true] {
        let host_a: Vec<f32> = if zero_case {
            vec![0.0f32; moe_tma_ring::GU_OFF_A_WORDS]
        } else {
            (0..moe_tma_ring::GU_OFF_A_WORDS)
                .map(|i| (((i % 29) as f32) - 14.0) * 0.125)
                .collect()
        };
        let host_sfa: Vec<f32> = (0..moe_tma_ring::GU_OFF_SFA_WORDS)
            .map(|i| 0.25 + ((i % 7) as f32) * 0.1)
            .collect();
        let d_a = DeviceBuffer::from_host(&stream, &host_a)?;
        let d_sfa = DeviceBuffer::from_host(&stream, &host_sfa)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; 256])?;

        let cfg = LaunchConfig1D::new(1, moe_tma_ring::BLOCK_256, 0);
        let prep = module.prepare_moe_gu_stage_a_sfa_ep(cfg)?;
        module.moe_gu_stage_a_sfa_ep(&stream, &prep, &d_a, &d_sfa, &mut d_out)?;
        stream.synchronize()?;

        // Negative contract test: under-sized `a_in` (< 2560) must be rejected at launch!
        if !zero_case {
            let short_a = DeviceBuffer::from_host(&stream, &vec![0.0f32; 2559])?;
            assert!(
                module
                    .moe_gu_stage_a_sfa_ep(&stream, &prep, &short_a, &d_sfa, &mut d_out)
                    .is_err(),
                "moe_gu_stage_a_sfa_ep contract failed to reject a_in.len() = 2559 < 2560"
            );
        }

        let got = d_out.to_host_vec(&stream)?;
        let mut ep = vec![0.0f64; moe_tma_ring::GU_OFF_EP_FLOATS];
        for tid in 0..256usize {
            let lane = tid & 31;
            let mut sum0 = 0.0f64;
            let mut sum1 = 0.0f64;
            for kt in 0..10 {
                let av0 = f64::from(host_a[kt * 256 + tid]);
                let sv0 = f64::from(host_sfa[kt * 32 + lane]);
                sum0 += av0 * sv0;
                sum1 += av0 * (sv0 * 0.5);
            }
            ep[tid * 2] = sum0 * textbook_sigmoid_f64(sum0);
            ep[tid * 2 + 1] = sum1 * textbook_sigmoid_f64(sum1);
        }
        for tid in 0..256usize {
            let hw = tid >> 4;
            let mut amax = 0.0f64;
            for sl in 0..16 {
                amax = amax.max(ep[hw * 16 + sl].abs());
                amax = amax.max(ep[(hw + 16) * 16 + sl].abs());
            }
            let exp = if amax == 0.0 { 0.5 } else { amax / 6.0 };
            assert!(
                (f64::from(got[tid]) - exp).abs() < 1e-4,
                "moe_gu_stage_a_sfa_ep (zero={zero_case}) mismatch at tid={tid}: got={}, exp={exp}",
                got[tid]
            );
        }
    }

    // ---- 4. `moe_gu_spk2_dense_fold_swiglu` (Full 600-pair + M=5 B5 + non-aligned tail + large vals) ----
    for &(label, n) in &[
        ("full_ng60_600pairs", moe_tma_ring::SPK2_MAX_PAIRS * moe_tma_ring::SPK2_HALF_FLOATS),
        ("b5_m5_50pairs", 50 * 5 * moe_tma_ring::COLBLK_COLS),
        ("non_aligned_tail", 5 * 512 + 13),
        ("single_elem", 1),
    ] {
        let g0: Vec<f32> = (0..n)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => 12.0,
                2 => -12.0,
                _ => (((i % 31) as f32) - 15.0) * 0.15,
            })
            .collect();
        let g1: Vec<f32> = (0..n).map(|i| (((i % 19) as f32) - 9.0) * 0.05).collect();
        let u0: Vec<f32> = (0..n).map(|i| (((i % 23) as f32) - 11.0) * 0.08).collect();
        let u1: Vec<f32> = (0..n).map(|i| (((i % 17) as f32) - 8.0) * 0.04).collect();
        let d_g0 = DeviceBuffer::from_host(&stream, &g0)?;
        let d_g1 = DeviceBuffer::from_host(&stream, &g1)?;
        let d_u0 = DeviceBuffer::from_host(&stream, &u0)?;
        let d_u1 = DeviceBuffer::from_host(&stream, &u1)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; n])?;

        let wg_s = 0.85f32;
        let wu_s = 1.15f32;
        let grid_x = (n as u32).div_ceil(moe_tma_ring::BLOCK_256);
        let cfg = LaunchConfig1D::new(grid_x, moe_tma_ring::BLOCK_256, 0);
        let prep = module.prepare_moe_gu_spk2_dense_fold_swiglu(cfg)?;
        module.moe_gu_spk2_dense_fold_swiglu(
            &stream, &prep, &d_g0, &d_g1, &d_u0, &d_u1, wg_s, wu_s, &mut d_out,
        )?;
        stream.synchronize()?;

        if label == "single_elem" {
            assert!(
                module
                    .prepare_moe_gu_spk2_dense_fold_swiglu(LaunchConfig1D::new(grid_x, 128, 0))
                    .is_err(),
                "moe_gu_spk2_dense_fold_swiglu contract failed to reject block=128 != 256"
            );
        }

        let got = d_out.to_host_vec(&stream)?;
        for i in 0..n {
            let exp = textbook_swiglu_f64(
                f64::from(g0[i]) + f64::from(g1[i]),
                f64::from(u0[i]) + f64::from(u1[i]),
                f64::from(wg_s),
                f64::from(wu_s),
            );
            assert!(
                got[i].is_finite() && (f64::from(got[i]) - exp).abs() < 1e-3,
                "moe_gu_spk2_dense_fold_swiglu[{label}] mismatch at {i}: got={}, exp={exp}",
                got[i]
            );
        }
    }

    // ---- 5. `moe_down_stage_ms_a_sfa` (Bank-0 OFF_MS/OFF_A/OFF_SFA staging) ----
    {
        let host_ms: Vec<u32> = (0..moe_tma_ring::DN_OFF_MS_WORDS as u32)
            .map(|r| r * 10 + (r % 5))
            .collect();
        let host_a: Vec<f32> = (0..moe_tma_ring::DN_OFF_A_WORDS)
            .map(|i| (((i % 23) as f32) - 11.0) * 0.1)
            .collect();
        let host_sfa: Vec<f32> = (0..moe_tma_ring::DN_OFF_SFA_WORDS)
            .map(|i| 0.5 + ((i % 9) as f32) * 0.05)
            .collect();
        let d_ms = DeviceBuffer::from_host(&stream, &host_ms)?;
        let d_a = DeviceBuffer::from_host(&stream, &host_a)?;
        let d_sfa = DeviceBuffer::from_host(&stream, &host_sfa)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; 256])?;

        let cfg = LaunchConfig1D::new(1, moe_tma_ring::BLOCK_256, 0);
        let prep = module.prepare_moe_down_stage_ms_a_sfa(cfg)?;
        module.moe_down_stage_ms_a_sfa(&stream, &prep, &d_ms, &d_a, &d_sfa, &mut d_out)?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        for tid in 0..256usize {
            let row = tid >> 5;
            let a_lane = tid >> 2;
            let ms_tag = f64::from(host_ms[row] + 1);
            let mut acc = 0.0f64;
            for ki in 0..moe_tma_ring::DN_K_TILES {
                acc += f64::from(host_a[ki * 64 + a_lane]) * f64::from(host_sfa[ki * 8 + row]);
            }
            let exp = acc * ms_tag;
            assert!(
                (f64::from(got[tid]) - exp).abs() < 1e-3,
                "moe_down_stage_ms_a_sfa mismatch at tid={tid}: got={}, exp={exp}",
                got[tid]
            );
        }
    }

    // ---- 6. `moe_down_finalize_colblk64` (10-expert routed reduction + shared gated residual) ----
    {
        let rw: Vec<f32> = (0..moe_tma_ring::FIN_W_EFF_ELEMS)
            .map(|i| 0.05 + ((i % 10) as f32) * 0.01)
            .collect();
        let wsd: Vec<f32> = (0..moe_tma_ring::FIN_W_EFF_ELEMS)
            .map(|i| 0.8 + ((i % 5) as f32) * 0.05)
            .collect();
        let gate: Vec<f32> = vec![-12.0, -2.5, -0.5, 0.0, 0.5, 2.5, 8.0, 12.0];
        let part: Vec<f32> = (0..(moe_tma_ring::FIN_W_EFF_ELEMS * moe_tma_ring::COLBLK_COLS))
            .map(|i| (((i % 37) as f32) - 18.0) * 0.05)
            .collect();
        let sh: Vec<f32> = (0..moe_tma_ring::FIN_COLBLK_ELEMS)
            .map(|i| (((i % 29) as f32) - 14.0) * 0.07)
            .collect();

        let d_rw = DeviceBuffer::from_host(&stream, &rw)?;
        let d_wsd = DeviceBuffer::from_host(&stream, &wsd)?;
        let d_gate = DeviceBuffer::from_host(&stream, &gate)?;
        let d_part = DeviceBuffer::from_host(&stream, &part)?;
        let d_sh = DeviceBuffer::from_host(&stream, &sh)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; 256])?;

        let cfg = LaunchConfig1D::new(1, moe_tma_ring::BLOCK_256, 0);
        let prep = module.prepare_moe_down_finalize_colblk64(cfg)?;
        module.moe_down_finalize_colblk64(
            &stream, &prep, &d_rw, &d_wsd, &d_gate, &d_part, &d_sh, &mut d_out,
        )?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        for tid in 0..256usize {
            let row = tid >> 5;
            let col_pair = tid & 31;
            let mut acc0 = 0.0f64;
            let mut acc1 = 0.0f64;
            for e in 0..moe_tma_ring::K_TOPK {
                let w = f64::from(rw[row * moe_tma_ring::K_TOPK + e])
                    * f64::from(wsd[row * moe_tma_ring::K_TOPK + e]);
                let base = (row * moe_tma_ring::K_TOPK + e) * moe_tma_ring::COLBLK_COLS
                    + col_pair * 2;
                acc0 += w * f64::from(part[base]);
                acc1 += w * f64::from(part[base + 1]);
            }
            let sg = textbook_sigmoid_f64(f64::from(gate[row]));
            let sh_base = row * moe_tma_ring::COLBLK_COLS + col_pair * 2;
            let exp = (acc0 + f64::from(sh[sh_base]) * sg)
                + (acc1 + f64::from(sh[sh_base + 1]) * sg);
            assert!(
                (f64::from(got[tid]) - exp).abs() < 1e-4,
                "moe_down_finalize_colblk64 mismatch at tid={tid}: got={}, exp={exp}",
                got[tid]
            );
        }
    }

    println!(
        "PASS prove_moe_tma_ring: all 6 Lean-4 verified kernels passed independent FLASH_NEXT f64 textbook oracle \
         + edge cases (M=5 B5, ng=60 600-pair max=1_300_800 < 1_638_400, non-aligned tails, zero/large inputs) \
         + negative launch-contract rejections"
    );
    Ok(())
}
