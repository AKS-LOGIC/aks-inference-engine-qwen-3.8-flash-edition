//! Host driver & independent textbook-math RTX PRO 6000 GPU oracle for Track P10
//! (`verified::fused_core`).
//!
//! Anti-circularity contract (#153):
//! - All geometry & buffer sizes are independently anchored to `Qwen3.8-Flash-Next`
//!   (`crates/core/src/lib.rs` `FLASH_NEXT`: `hidden = 2560`, `hc_count = 4`, `188` SMs × `2`
//!   = `376` CTAs) and host engine allocations (`crates/engine/src/fused_args.rs`: `6,144` u64
//!   blob words, `16`-word cache-line stride, `188` group rows, `8` counter banks `0..=7`).
//! - Every CPU reference below is written from first-principles textbook definitions (OCP
//!   MXFP4 E2M1 value table, IEEE-754 power-of-two `2^(e - 127)` scales, dense matrix-vector
//!   dot product `sum_k w[r, k] * x[k]`, monotone odometer law `target(L, k) = (L*N + k)*47`)
//!   without calling any device helper functions from `fused_core.rs`.

#[path = "../verified/fused_core.rs"]
pub mod fused_core;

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

/// Independent OCP MXFP4 (E2M1) textbook value table (OCP Microscaling Formats Spec v1.0).
const OCP_E2M1_TABLE: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Independent textbook UE8M0 power-of-two scale (`2^(code - 127)`).
fn textbook_ue8m0(code: u8) -> f64 {
    2.0f64.powi(i32::from(code) - 127)
}

/// Build a 2D tiled `TmaDescriptor` (`CUtensorMap`) for `[height, width]` `f32` weights.
fn create_tma_descriptor_2d(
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
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { fused_core::kernels::load(&ctx) }?;

    // Independent `FLASH_NEXT` + `fused_args.rs` spec constants (NOT read from kernel body).
    const SPEC_HIDDEN: usize = 2560;
    const SPEC_SMS: usize = 188;
    const SPEC_CTAS_PER_SM: usize = 2;
    const SPEC_CTAS: usize = SPEC_SMS * SPEC_CTAS_PER_SM; // 376
    const SPEC_THREADS: u32 = 256;
    const SPEC_FOLD: usize = 8;
    const SPEC_INC: usize = SPEC_CTAS / SPEC_FOLD; // 47
    const SPEC_BLOB_WORDS: usize = 96 * 64; // 6144 u64 = 48 KiB
    const SPEC_STAGE_STRIDE: usize = 16;

    // =========================================================================
    // 1. `fused_desc_window_slot_map`: full 6,144-word blob across W=1..8 verify rows
    //    + non-aligned tail length (6,141) + negative launch-contract rejections
    // =========================================================================
    for &(n_slots, row_idx) in &[(SPEC_BLOB_WORDS, 0u32), (SPEC_BLOB_WORDS, 7u32), (6141usize, 5u32)] {
        let host_blob: Vec<u64> = (0..n_slots)
            .map(|i| 0x7000_0000_0000u64 + (i as u64) * 4096)
            .collect();
        let host_stride: Vec<u64> = (0..n_slots).map(|i| ((i % 13) as u64 + 1) * 128).collect();

        let d_blob = DeviceBuffer::from_host(&stream, &host_blob)?;
        let d_stride = DeviceBuffer::from_host(&stream, &host_stride)?;
        let mut d_addrs = DeviceBuffer::from_host(&stream, &vec![0u64; n_slots])?;
        let mut d_meta = DeviceBuffer::from_host(&stream, &vec![0u64; n_slots])?;

        let grid_x = (n_slots as u32).div_ceil(SPEC_THREADS);
        let cfg = LaunchConfig1D::new(grid_x, SPEC_THREADS, 0);
        let prep = module.prepare_fused_desc_window_slot_map(cfg)?;
        module.fused_desc_window_slot_map(
            &stream,
            &prep,
            &d_blob,
            &d_stride,
            row_idx,
            &mut d_addrs,
            &mut d_meta,
        )?;
        stream.synchronize()?;

        let got_addrs = d_addrs.to_host_vec(&stream)?;
        let got_meta = d_meta.to_host_vec(&stream)?;
        for slot in 0..n_slots {
            // Independent spec: stage window `sid = slot / 64`, intra-window offset `slot % 64`,
            // byte offset `slot * 8`, decode [0..37), prefill [37..64), drafter [64..96).
            let sid = slot / 64;
            let off = slot % 64;
            let exp_addr = host_blob[slot] + (row_idx as u64) * host_stride[slot];
            let band: u64 = if sid < 37 {
                0
            } else if sid < 64 {
                1
            } else {
                2
            };
            let exp_meta =
                (band << 48) | ((sid as u64) << 32) | ((off as u64) << 24) | ((slot as u64) * 8);
            assert_eq!(got_addrs[slot], exp_addr, "addr mismatch at n={n_slots} slot={slot}");
            assert_eq!(got_meta[slot], exp_meta, "meta mismatch at n={n_slots} slot={slot}");
        }

        if n_slots == SPEC_BLOB_WORDS && row_idx == 7 {
            // Negative launch-contract checks
            assert!(
                module
                    .prepare_fused_desc_window_slot_map(LaunchConfig1D::new(grid_x, 128, 0))
                    .is_err(),
                "launch contract failed to reject block size 128 != 256"
            );
            let short_blob = DeviceBuffer::from_host(&stream, &vec![0u64; n_slots - 1])?;
            assert!(
                module
                    .fused_desc_window_slot_map(
                        &stream,
                        &prep,
                        &short_blob,
                        &d_stride,
                        row_idx,
                        &mut d_addrs,
                        &mut d_meta,
                    )
                    .is_err(),
                "launch contract failed to reject arg_blob.len() < out_addrs.len()"
            );
        }
    }

    // =========================================================================
    // 2. `fused_cta_sm_pair_bank_map`: full 376 CTAs (`188` SMs x `2`) x 256 threads
    // =========================================================================
    {
        let total = SPEC_CTAS * (SPEC_THREADS as usize); // 96,256
        let mut d_sm = DeviceBuffer::from_host(&stream, &vec![0u64; total])?;
        let mut d_bank = DeviceBuffer::from_host(&stream, &vec![0u64; total])?;

        let cfg = LaunchConfig1D::new(SPEC_CTAS as u32, SPEC_THREADS, 0);
        let prep = module.prepare_fused_cta_sm_pair_bank_map(cfg)?;
        module.fused_cta_sm_pair_bank_map(&stream, &prep, &mut d_sm, &mut d_bank)?;
        stream.synchronize()?;

        let got_sm = d_sm.to_host_vec(&stream)?;
        let got_bank = d_bank.to_host_vec(&stream)?;
        for bx in 0..SPEC_CTAS {
            // Independent spec: 188 SMs × 2 CTAs/SM, 47 groups × 8 CTAs, 4 HC slabs × 94 CTAs.
            let sm_id = (bx / 2) as u64;
            let sm_slot = (bx % 2) as u64;
            let fold_grp = (bx / SPEC_FOLD) as u64;
            let fold_lane = (bx % SPEC_FOLD) as u64;
            let slab = (bx / 94) as u64;
            let slab_loc = (bx % 94) as u64;
            let slab_sm = slab_loc / 2;
            let slab_slot = slab_loc % 2;
            assert!(sm_id < SPEC_SMS as u64 && fold_grp < SPEC_INC as u64 && slab < 4);
            let exp_sm = (sm_id << 32)
                | (sm_slot << 24)
                | (fold_grp << 16)
                | (fold_lane << 12)
                | (slab << 8)
                | (slab_sm << 1)
                | slab_slot;
            for tid in 0..(SPEC_THREADS as usize) {
                let bank = (tid / 32) as u64;
                let done_word = bank * (SPEC_STAGE_STRIDE as u64);
                let grp_word = (bank * (SPEC_SMS as u64) + fold_grp) * (SPEC_STAGE_STRIDE as u64);
                let exp_bank = (bank << 48) | (grp_word << 16) | done_word;
                let gid = bx * (SPEC_THREADS as usize) + tid;
                assert_eq!(got_sm[gid], exp_sm, "SM-pair mismatch bx={bx} tid={tid}");
                assert_eq!(got_bank[gid], exp_bank, "bank-line mismatch bx={bx} tid={tid}");
            }
        }
    }

    // =========================================================================
    // 3. `prompt_tile_mbarrier_double_buf`: full `FLASH_NEXT.hidden = 2,560` GEMM
    //    across 20 K-chunks (10 full laps of the 2-stage 8,192 B TMA + mbarrier ring)
    // =========================================================================
    {
        let chunks = 20usize; // 20 * 128 = 2,560 = FLASH_NEXT.hidden
        let total_height = 32u32 * (chunks as u32); // 640 TMA rows
        let total_w = 32usize * (total_height as usize); // 20,480 f32 = 8 rows × 2,560 hidden
        // Build independent [8, 2560] logical weight matrix and pack into TMA [chunks, 4 steps, 8 rows, 32 lanes] tiles.
        let mut w_mat = vec![0.0f32; 8 * SPEC_HIDDEN];
        let mut host_w_tma = vec![0.0f32; total_w];
        for row in 0..8 {
            for k in 0..SPEC_HIDDEN {
                let v = ((((row * 17 + k * 7 + 5) % 29) as i32) - 14) as f32 * 0.0625;
                w_mat[row * SPEC_HIDDEN + k] = v;
                let chunk = k / 128;
                let k_in = k % 128;
                let step = k_in / 32;
                let lane = k_in % 32;
                host_w_tma[chunk * 1024 + step * 256 + row * 32 + lane] = v;
            }
        }
        let host_x: Vec<f32> = (0..SPEC_HIDDEN)
            .map(|k| (((k * 11 + 3) % 37) as f32 - 18.0) * 0.05)
            .collect();

        let d_w = DeviceBuffer::from_host(&stream, &host_w_tma)?;
        let d_x = DeviceBuffer::from_host(&stream, &host_x)?;
        let mut d_out = DeviceBuffer::from_host(&stream, &vec![0.0f32; 256])?;

        let w_tmap = create_tma_descriptor_2d(
            d_w.cu_deviceptr() as *mut std::ffi::c_void,
            32,
            u64::from(total_height),
            32,
            32,
        )?;
        // Activation tensor viewed as `[20 * 4 = 80, 32]` (`4` rows × `32` = `128` f32s per K-chunk).
        let x_tmap = create_tma_descriptor_2d(
            d_x.cu_deviceptr() as *mut std::ffi::c_void,
            32,
            u64::from(4u32 * (chunks as u32)),
            32,
            4,
        )?;

        let cfg = LaunchConfig1D::new(1, 288, 0);
        let prep = module.prepare_prompt_tile_mbarrier_double_buf(cfg)?;
        unsafe {
            module.prompt_tile_mbarrier_double_buf(&stream, &prep, w_tmap, x_tmap, &mut d_out)?;
        }
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        // Independent textbook matvec: `y[r] = sum_{k=0..2560} (W[r, k] * 2^(exp(k/128) - 127)) * x[k]`.
        for row in 0..8 {
            let mut ref_dot = 0.0f64;
            for k in 0..SPEC_HIDDEN {
                let chunk = k / 128;
                let scl = textbook_ue8m0((125 + (chunk % 4)) as u8);
                ref_dot += (w_mat[row * SPEC_HIDDEN + k] as f64 * scl) * (host_x[k] as f64);
            }
            let exp = ref_dot as f32;
            for lane in 0..32 {
                let g = got[row * 32 + lane];
                assert!(
                    (g - exp).abs() < 2e-3,
                    "prompt_tile_mbarrier_double_buf mismatch row={row} lane={lane}: got={g} exp={exp}"
                );
            }
        }
    }

    // =========================================================================
    // 4. `gemm_ntk_lut_double_buf_tile`: full `FLASH_NEXT.hidden = 2,560` NVFP4 E2M1
    //    across `PT_BN_LARGE = 32` output rows (4 CTAs × 8 rows), including code 8 (-0.0)
    // =========================================================================
    {
        let ctas = 4usize; // 4 CTAs × 8 rows = 32 output rows (`PT_BN_LARGE`)
        let n_chunks = 10usize; // 10 × 256 = 2,560 = FLASH_NEXT.hidden
        let out_len = ctas * 256;
        let src_len = ctas * n_chunks * 256;

        let host_w: Vec<u32> = (0..src_len)
            .map(|i| {
                if i % 64 == 0 {
                    // Explicit edge case: all nibbles = 8 (negative-zero E2M1 code -> exact 0.0)
                    0x8888_8888u32
                } else {
                    let mut word = 0u32;
                    for nib in 0..8 {
                        let code = ((i * 7 + nib * 5 + 3) & 15) as u32;
                        word |= code << (nib * 4);
                    }
                    word
                }
            })
            .collect();
        let host_sc: Vec<u8> = (0..src_len).map(|i| (124 + (i % 6)) as u8).collect();
        let host_x: Vec<f32> = (0..src_len)
            .map(|i| (((i * 13 + 1) % 31) as f32 - 15.0) * 0.05)
            .collect();

        let d_w = DeviceBuffer::from_host(&stream, &host_w)?;
        let d_sc = DeviceBuffer::from_host(&stream, &host_sc)?;
        let d_x = DeviceBuffer::from_host(&stream, &host_x)?;
        let mut d_part = DeviceBuffer::from_host(&stream, &vec![0.0f32; out_len])?;

        let cfg = LaunchConfig1D::new(ctas as u32, SPEC_THREADS, 0);
        let prep = module.prepare_gemm_ntk_lut_double_buf_tile(cfg)?;
        module.gemm_ntk_lut_double_buf_tile(&stream, &prep, &d_w, &d_sc, &d_x, &mut d_part)?;
        stream.synchronize()?;

        let got = d_part.to_host_vec(&stream)?;
        // Independent textbook OCP MXFP4 f64 dot product over `K = 2,560` per row.
        for bx in 0..ctas {
            for row in 0..8 {
                let mut ref_dot = 0.0f64;
                for chunk in 0..n_chunks {
                    let base = (bx * n_chunks + chunk) * 256;
                    for lane in 0..32 {
                        let word = host_w[base + row * 32 + lane];
                        let scl = textbook_ue8m0(host_sc[base + row * 32 + lane]);
                        for nib in 0..8 {
                            let code = ((word >> (nib * 4)) & 15) as usize;
                            let w_f64 = OCP_E2M1_TABLE[code] * scl;
                            let x_f64 = host_x[base + lane * 8 + nib] as f64;
                            ref_dot += w_f64 * x_f64;
                        }
                    }
                }
                let exp = ref_dot as f32;
                for lane in 0..32 {
                    let g = got[bx * 256 + row * 32 + lane];
                    assert!(
                        (g - exp).abs() < 2e-2,
                        "gemm_ntk_lut_double_buf_tile mismatch bx={bx} row={row} lane={lane}: got={g} exp={exp}"
                    );
                }
            }
        }
    }

    // =========================================================================
    // 5. `v10_barrier_odometer_phase_step`: ALL real aks-inference boundary rungs
    //    (973 decode, 198 spec-round, 196 verify, 253 consolidated)
    // =========================================================================
    for &(bank_id, init_epoch, n_bound, n_steps) in &[
        (0u64, 3u64, 973u32, 973u32 + 17),       // COMPOSED_BANK decode + wraparound
        (5u64, 11u64, 196u32, 196u32 * 2),       // VERIFY_BANK exact 2 launches
        (7u64, 7u64, 198u32, 198u32 * 2 + 5),    // SPEC_ROUND_BANK 2 launches + 5
        (2u64, 0u64, 253u32, 253u32 * 3 + 1),    // Consolidated 253-bar rung from epoch 0
    ] {
        let mut d_odo = DeviceBuffer::from_host(&stream, &vec![0u64; 256])?;
        let mut d_phase = DeviceBuffer::from_host(&stream, &vec![0u32; 256])?;
        let mut d_grp = DeviceBuffer::from_host(&stream, &vec![0u64; 256])?;

        let cfg = LaunchConfig1D::new(1, SPEC_THREADS, 0);
        let prep = module.prepare_v10_barrier_odometer_phase_step(cfg)?;
        module.v10_barrier_odometer_phase_step(
            &stream,
            &prep,
            init_epoch,
            bank_id,
            n_bound,
            n_steps,
            &mut d_odo,
            &mut d_phase,
            &mut d_grp,
        )?;
        stream.synchronize()?;

        let got_odo = d_odo.to_host_vec(&stream)?;
        let got_phase = d_phase.to_host_vec(&stream)?;
        let got_grp = d_grp.to_host_vec(&stream)?;

        // Independent monotone odometer laws (`tools/validate_monotone_odometer.py`):
        let exp_epoch = init_epoch + u64::from(n_steps / n_bound);
        let exp_done0 = (init_epoch * u64::from(n_bound) + u64::from(n_steps)) * (SPEC_INC as u64);
        let exp_phase = u64::from(n_steps & 1);
        assert_eq!(got_odo[0], u64::from(n_bound));
        assert_eq!(got_odo[1], SPEC_INC as u64);
        assert_eq!(got_odo[2], bank_id);
        assert_eq!(got_odo[3], exp_epoch);
        assert_eq!(got_odo[4], exp_done0);
        assert_eq!(got_odo[5], exp_phase);
        assert_eq!(got_odo[6], exp_done0);
        assert_eq!(got_odo[7], 1, "monotone check failed for bank={bank_id} nb={n_bound}");
        assert_eq!(got_odo[8], u64::from(n_steps));

        for g in 0..SPEC_INC {
            assert_eq!(
                got_grp[g],
                u64::from(n_steps) * (SPEC_FOLD as u64),
                "8:1 fold counter[{g}] mismatch for bank={bank_id}"
            );
        }

        let mut exp_hist = 0u32;
        let mut p = 0u32;
        for _ in 0..n_steps {
            p ^= 1;
            exp_hist = (exp_hist << 1) | p;
        }
        for (tid, &h) in got_phase.iter().enumerate() {
            assert_eq!(h, exp_hist, "PHASE_HIST[{tid}] mismatch for bank={bank_id}");
        }
    }

    println!(
        "PASS prove_fused_core: 5 Lean-verified FLASH_NEXT kernels \
         (fused_desc_window_slot_map [6144+6141 tail, W=0/5/7, neg-contract], \
         fused_cta_sm_pair_bank_map [376 CTAs=188x2, 8 banks, 4 slabs], \
         prompt_tile_mbarrier_double_buf [K=2560 hidden, 2-stage 8192B TMA+mbarrier, 10 laps], \
         gemm_ntk_lut_double_buf_tile [K=2560 hidden, BN=32, OCP E2M1 LUT+2-stage], \
         v10_barrier_odometer_phase_step [rungs 973/196/198/253, inc=47, mono=1])"
    );
    Ok(())
}
