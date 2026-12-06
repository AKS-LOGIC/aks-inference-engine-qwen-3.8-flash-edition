//! Phase 0 Lean 4 verification smoke kernels for `aks-inference` on `sm_120a`.
//!
//! Exercises both major `oxide-proofs-preview` proof families with ZERO `unsafe`:
//! 1. `smoke_vec_scale_add`: 1D `&mut [f32]` global-memory safety (`no_oob_idx`,
//!    `disjoint_writes`, `writes_all_elems`).
//! 2. `smoke_block_reduce`: 256-thread 2-phase warp+shared reduction (`SharedArray<f32, 8>`,
//!    `no_oob_idx(WARP_SUMS)`, `no_data_race(WARP_SUMS)`, `uniform_barriers`).

use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread,
    verify, warp,
};

pub const BLOCK_SIZE: u32 = 256;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// 1D global `&mut [f32]` fused multiply-add: `out[i] = a[i] * scale + b[i]`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= out.len(), b.len() >= out.len()),
    )]
    #[verify(no_oob_idx(a, b, out), disjoint_writes(out), writes_all_elems(out))]
    #[kernel]
    pub fn smoke_vec_scale_add(a: &[f32], b: &[f32], scale: f32, out: &mut [f32]) {
        let idx = thread::index_1d().get();
        if idx < out.len() {
            out[idx] = a[idx] * scale + b[idx];
        }
    }

    /// 256-thread 2-phase block sum reduction via warp shuffles + `SharedArray<f32, 8>`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (input.len() >= out.len()),
    )]
    #[verify(
        no_oob_idx(WARP_SUMS),
        no_data_race(WARP_SUMS),
        uniform_barriers
    )]
    pub fn smoke_block_reduce(input: &[f32], mut out: DisjointSlice<f32>) {
        static mut WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let gid = idx.get();
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let warp_id = tid / 32;

        let mut val = if gid < input.len() { input[gid] } else { 0.0 };
        val += warp::shuffle_down_f32(val, 16);
        val += warp::shuffle_down_f32(val, 8);
        val += warp::shuffle_down_f32(val, 4);
        val += warp::shuffle_down_f32(val, 2);
        val += warp::shuffle_down_f32(val, 1);

        if lane == 0 {
            WARP_SUMS[warp_id] = val;
        }
        thread::sync_threads();

        let mut block_sum = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            block_sum += WARP_SUMS[w];
            w += 1;
        }

        if let Some(slot) = out.get_mut(idx) {
            *slot = block_sum;
        }
    }
}
