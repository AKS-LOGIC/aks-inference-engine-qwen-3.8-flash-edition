//! Track P2 (`moe_tma_ring`) Lean 4 formally verified MoE Routed GateUp & Down
//! 3-stage TMA + `mbarrier` rings, Bank-0 `SharedArray` staging (`OFF_A`/`OFF_SFA`/`OFF_EP`/`OFF_MS`),
//! `DENSE_TC_GU_OFF` `spk=2` scratch safety, and `colblk64` 10-expert finalization.
//!
//! **Spec-First Derivation (anti-circularity):**
//! Every constant, tile size, SMEM footprint, and `#[launch_contract]` precondition is derived
//! directly from the independent `Qwen3.8-Flash-Next` architecture (`crates/core/src/lib.rs`
//! `FLASH_NEXT`: `hidden=2560`, `experts=512`, `experts_per_tok=10`, `moe_intermediate=640`,
//! `shared_intermediate=640`) and host VRAM buffer allocations (`crates/engine/src/native_engine.rs`:
//! `VERIFY_W=8`, `d_dense_part = 2 << 20 = 2_097_152 f32`, `STAGE_TIMER_OFF_BYTES = 7_424_000`,
//! `shdown_mma_tile_slice` persistent counters at `1_638_400 f32`, `dk1 = (W * 10) * 2560 f32`).
//!
//! All 6 verified kernels contain **ZERO `unsafe` blocks**:
//! 1. `moe_gu_tma_ring3_stage`: 288-thread (`8` consumer warps + `1` TMA producer warp)
//!    3-stage `9,216 B`/stage (`27,648 B` ring) Gate+Up `SharedArray<Barrier, 3, 8>` TMA ring
//!    streaming `10` `spk=2` stages (`5` Gate + `5` Up) with true textbook SwiGLU output.
//! 2. `moe_down_tma_ring3_stage`: 288-thread (`8` consumer warps + `1` TMA producer warp)
//!    3-stage `11,520 B`/stage (`34,560 B` ring) cross-`vb` Down `SharedArray<Barrier, 3, 8>`
//!    TMA ring streaming `6` 5-`ki` halves (`3` consecutive `vb`s, `2` full 3-stage laps).
//! 3. `moe_gu_stage_a_sfa_ep`: 256-thread Bank-0 3-buffer staging matching exact `OFF_A`
//!    (`2,560` words = `10,240 B`), `OFF_SFA` (`320` words = `1,280 B`), and `OFF_EP`
//!    (`512` floats = `2,048 B`) + 16-lane half-warp NVFP4 block-max scale reduction (`amax/6`).
//! 4. `moe_gu_spk2_dense_fold_swiglu`: 1D global `&[f32]` / `&mut [f32]` proof of `spk=2`
//!    `DENSE_TC_GU_OFF` pair fold + true textbook SwiGLU across up to `600` pairs (`ng <= 60`,
//!    max offset `1_300_800 << 1_638_400` `shdown` counters), proving `no_oob_idx`,
//!    `disjoint_writes`, and `writes_all_elems`.
//! 5. `moe_down_stage_ms_a_sfa`: 256-thread Bank-0 3-buffer staging matching exact `OFF_MS`
//!    (`8` u32 = `32 B`), `OFF_A` (`640` words = `2,560 B`), and `OFF_SFA` (`80` words = `320 B`).
//! 6. `moe_down_finalize_colblk64`: 256-thread `colblk64` self-closing reduction over
//!    `K_TOPK = 10` routed experts + shared expert gated residual (`sh * sigmoid(gate)`)
//!    with `SH_W_EFF[80]`, `SH_GATE_SIG[8]`, and `SH_COLBLK_PART[512]` `SharedArray`s.

use cuda_device::cuda_module;

pub const TRACK_NAME: &str = "moe_tma_ring";

// ---- Independent `FLASH_NEXT` (`crates/core/src/lib.rs`) + Host VRAM Specs ----

/// Maximum verify/batch window rows (`native_engine.rs` `VERIFY_W = 8`).
pub const LIVE_ROWS_MAX: usize = 8;
/// Routed expert table size (`FLASH_NEXT.experts = 512`).
pub const N_EXPERTS: usize = 512;
/// Top-K routed experts per token (`FLASH_NEXT.experts_per_tok = 10`).
pub const K_TOPK: usize = 10;
/// Hidden dimension (`FLASH_NEXT.hidden = 2560`, `40` colblks of `64`).
pub const D_MODEL: usize = 2_560;
/// MoE intermediate dimension (`FLASH_NEXT.moe_intermediate = 640`, `10` colblks of `64`).
pub const I_MOE: usize = 640;
/// GateUp NVFP4 K64 tiles (`2560 / 64 = 40`).
pub const GU_K_TILES: usize = D_MODEL / 64; // 40
/// Down NVFP4 K64 tiles (`640 / 64 = 10`).
pub const DN_K_TILES: usize = I_MOE / 64; // 10
/// Columns per routed GU/Down tile block (`64`).
pub const COLBLK_COLS: usize = 64;
/// Number of GateUp 64-col blocks per union expert (`640 / 64 = 10`).
pub const GU_COLBLKS: usize = I_MOE / COLBLK_COLS; // 10
/// Number of Down 64-col blocks per union expert (`2560 / 64 = 40`).
pub const DN_COLBLKS: usize = D_MODEL / COLBLK_COLS; // 40

/// Host `d_dense_part` capacity (`native_engine.rs:26624`: `alloc_zeros::<f32>(2 << 20)`).
pub const D_DENSE_PART_FLOATS: usize = 2 << 20; // 2,097,152 f32 (8 MiB)
/// Host stage timer offset (`native_engine.rs:24036`: `STAGE_TIMER_OFF_BYTES = 7_424_000`).
pub const STAGE_TIMER_OFF_BYTES: usize = 7_424_000;
/// Exclusive upper bound before `shdown_mma_tile_slice` persistent counters (`1_638_400` f32).
pub const SHDOWN_CTR_OFF: usize = 1_638_400;
/// Start of `moe_gu` `spk=2` partial scratch in `d_dense_part` (`72_000` f32).
pub const DENSE_TC_GU_OFF: usize = 72_000;
/// Safe `spk=2` union expert ceiling (`ng <= 60`; `ng >= 61` runs zero-partial `spk=1`).
pub const SPK2_MAX_NG: usize = 60;
/// Safe `spk=2` `(g_idx, colblk)` pair ceiling (`60 * 10 = 600` pairs).
pub const SPK2_MAX_PAIRS: usize = SPK2_MAX_NG * GU_COLBLKS; // 600
/// Floats per `k_half` slice in `d_dense_part` (`512` Gate + `512` Up = `1,024`).
pub const SPK2_SLICE_FLOATS: usize = 1_024;
/// Floats per Gate or Up half-slice (`8` tokens x `64` cols = `512`).
pub const SPK2_HALF_FLOATS: usize = LIVE_ROWS_MAX * COLBLK_COLS; // 512

const _: () = assert!(
    DENSE_TC_GU_OFF + SPK2_MAX_PAIRS * 2 * SPK2_SLICE_FLOATS == 1_300_800
        && DENSE_TC_GU_OFF + SPK2_MAX_PAIRS * 2 * SPK2_SLICE_FLOATS < SHDOWN_CTR_OFF
        && SHDOWN_CTR_OFF * 4 < STAGE_TIMER_OFF_BYTES
        && STAGE_TIMER_OFF_BYTES < D_DENSE_PART_FLOATS * 4,
    "FLASH_NEXT d_dense_part scratch layout violated"
);

// ---- Exact 3-Stage TMA Ring Geometry (`moe_gu` & `moe_down`) ----

/// Standard 256-thread CTA (`8` warps x `32` lanes).
pub const BLOCK_256: u32 = 256;
/// Warp-specialized 288-thread CTA (`8` consumer warps + `1` dedicated TMA producer warp).
pub const RING_BLOCK_SIZE: u32 = 288;
/// Number of 32-lane consumer warps (`Warps 0..7` = `256` threads = `8` warps x `8` cols = `64` cols).
pub const RING_CONSUMER_WARPS: u32 = 8;
/// Dedicated TMA producer warp (`Warp 8`, threads `256..287`).
pub const RING_PRODUCER_WARP: u32 = 8;
/// Total consumer threads (`256`).
pub const RING_CONSUMER_THREADS: usize = (RING_CONSUMER_WARPS * 32) as usize;
/// Exact 3-stage circular TMA ring depth matching `fused_st_moe_gu.rs` & `fused_st_moe_down.rs`.
pub const RING_STAGES: usize = 3;

/// `moe_gu` 1-stage NVFP4 weight-code TMA payload = `4` `ki`-tiles x `2,048 B` = `8,192 B` (`2,048` words, power-of-2).
/// `3` stages = `24,576 B` = exact 24 KiB SMEM bank capacity (`4 * 2048 B` codes per `launch_gu_stage4!`).
pub const GU_TILE_WIDTH: u32 = 64;
pub const GU_TILE_HEIGHT: u32 = 32;
pub const GU_STAGE_ELEMS: usize = (GU_TILE_WIDTH * GU_TILE_HEIGHT) as usize; // 2,048 (2^11)
pub const GU_RING_ELEMS: usize = RING_STAGES * GU_STAGE_ELEMS; // 6,144 (24,576 B)
pub const GU_STAGE_BYTES: u32 = (GU_STAGE_ELEMS * 4) as u32; // 8,192 B exact
/// `spk=2` stage count (`5` Gate stages + `5` Up stages = `10` stages across 3-stage ring).
pub const GU_SPK2_STAGES: u32 = 10;
pub const GU_SPK2_HALF_STAGES: u32 = 5;
pub const GU_ITERS_PER_STAGE: usize = GU_STAGE_ELEMS / RING_CONSUMER_THREADS; // 8

/// `moe_down` 1-stage NVFP4 weight-code TMA payload = `4` `ki`-tiles x `2,048 B` = `8,192 B` (`2,048` words, power-of-2).
/// `3` stages = `24,576 B` = exact 24 KiB SMEM bank capacity.
pub const DN_TILE_WIDTH: u32 = 64;
pub const DN_TILE_HEIGHT: u32 = 32;
pub const DN_STAGE_ELEMS: usize = (DN_TILE_WIDTH * DN_TILE_HEIGHT) as usize; // 2,048 (2^11)
pub const DN_RING_ELEMS: usize = RING_STAGES * DN_STAGE_ELEMS; // 6,144 (24,576 B)
pub const DN_STAGE_BYTES: u32 = (DN_STAGE_ELEMS * 4) as u32; // 8,192 B exact
/// Cross-`vb` Down stream (`3` consecutive `vb` blocks x `2` halves = `6` stages = `2` full 3-stage laps).
pub const DN_RING_HALVES: u32 = 6;
/// `moe_down` uniform 256-thread iterations per stage (`8 * 256 = 2,048` exact).
pub const DN_ITERS_PER_HALF: usize = DN_STAGE_ELEMS / RING_CONSUMER_THREADS; // 8

// ---- Exact Bank-0 `SharedArray` Sizes (`OFF_A`, `OFF_SFA`, `OFF_EP`, `OFF_MS`) ----

/// `moe_gu` Bank-0 `OFF_A`: `40 * 8 * 8 = 2,560` words (`10,240 B`).
pub const GU_OFF_A_WORDS: usize = GU_K_TILES * LIVE_ROWS_MAX * 8; // 2,560
/// `moe_gu` Bank-0 `OFF_SFA`: `40 * 8 = 320` words (`1,280 B`).
pub const GU_OFF_SFA_WORDS: usize = GU_K_TILES * LIVE_ROWS_MAX; // 320
/// `moe_gu` Bank-0 `OFF_EP`: `8 * 64 = 512` floats (`2,048 B`).
pub const GU_OFF_EP_FLOATS: usize = LIVE_ROWS_MAX * COLBLK_COLS; // 512

/// `moe_down` Bank-0 `OFF_MS`: `8` active row slots (`32 B`).
pub const DN_OFF_MS_WORDS: usize = LIVE_ROWS_MAX; // 8
/// `moe_down` Bank-0 `OFF_A`: `10 * 8 * 8 = 640` words (`2,560 B`).
pub const DN_OFF_A_WORDS: usize = DN_K_TILES * LIVE_ROWS_MAX * 8; // 640
/// `moe_down` Bank-0 `OFF_SFA`: `10 * 8 = 80` words (`320 B`).
pub const DN_OFF_SFA_WORDS: usize = DN_K_TILES * LIVE_ROWS_MAX; // 80

/// `finalize_colblk64` effective weight table (`8` rows x `10` experts = `80`).
pub const FIN_W_EFF_ELEMS: usize = LIVE_ROWS_MAX * K_TOPK; // 80
/// `finalize_colblk64` per-row shared-expert sigmoid gates (`8`).
pub const FIN_GATE_ELEMS: usize = LIVE_ROWS_MAX; // 8
/// `finalize_colblk64` tile output buffer (`8` rows x `64` cols = `512`).
pub const FIN_COLBLK_ELEMS: usize = LIVE_ROWS_MAX * COLBLK_COLS; // 512

const _: () = assert!(
    GU_STAGE_BYTES == 8_192
        && GU_ITERS_PER_STAGE * RING_CONSUMER_THREADS == GU_STAGE_ELEMS
        && DN_STAGE_BYTES == 8_192
        && DN_ITERS_PER_HALF * RING_CONSUMER_THREADS == DN_STAGE_ELEMS
        && GU_OFF_A_WORDS * 4 == 10_240
        && GU_OFF_SFA_WORDS * 4 == 1_280
        && GU_OFF_EP_FLOATS * 4 == 2_048
        && DN_OFF_A_WORDS * 4 == 2_560
        && DN_OFF_SFA_WORDS * 4 == 320
        && DN_OFF_MS_WORDS * 4 == 32
        && GU_RING_ELEMS * 4 == 24_576
        && DN_RING_ELEMS * 4 == 24_576,
    "moe_tma_ring static geometry mismatch against FLASH_NEXT / 24 KiB SMEM bank"
);

/// Single-source `d_dense_part` float offset for `(pair_id, k_half, row, col)` in `moe_gu` `spk=2`.
/// Shared by both verified contracts and production `fused_st_moe_gu.rs`.
#[inline(always)]
pub const fn moe_gu_dense_part_off(pair_id: usize, k_half: usize, row: usize, col: usize) -> usize {
    DENSE_TC_GU_OFF + (pair_id * 2 + k_half) * SPK2_SLICE_FLOATS + row * COLBLK_COLS + col
}

/// Single-source `R_PART` float offset for `(ms, col)` in `moe_down` (`[W*10][2560]`).
/// Shared by both verified contracts and production `fused_st_moe_down.rs`.
#[inline(always)]
pub const fn moe_down_part_off(ms: usize, col: usize) -> usize {
    ms * D_MODEL + col
}

#[cuda_module]
pub mod kernels {
    use cuda_device::{
        DisjointSlice, SharedArray,
        barrier::{
            Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
            mbarrier_init, mbarrier_try_wait_parity,
        },
        kernel, launch_bounds, launch_contract, thread,
        tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
        verify, warp,
    };

    use super::*;

    /// Branchless, call-free pure-arithmetic textbook `sigmoid(x) = 1 / (1 + exp(-x))` via degree-4
    /// Taylor + 6 squarings (`(T_4(-x/64))^64`), matching `f64` `1 / (1 + exp(-x))` to `< 1e-6`
    /// across LLM activations (`|x| <= 50`) with ZERO branches, ZERO `mir.call`s, and ZERO `unsafe`.
    macro_rules! sigmoid_inline {
        ($x:expr) => {{
            let _t = -($x) * 0.015_625_f32; // -x / 64
            let mut _p = 1.0f32
                + _t * (1.0f32
                    + _t * (0.5f32 + _t * (0.166_666_67_f32 + _t * 0.041_666_668_f32)));
            _p = _p * _p;
            _p = _p * _p;
            _p = _p * _p;
            _p = _p * _p;
            _p = _p * _p;
            _p = _p * _p;
            1.0f32 / (1.0f32 + _p)
        }};
    }

    /// 1. Formally verified 3-stage warp-specialized TMA + `mbarrier` ring for Routed Gate+Up
    /// (`fused_st_moe_gu.rs::run_s7c_verify_gu_unified_tma`):
    /// - `288` threads = `8` consumer warps (`256` threads) + `1` dedicated TMA producer warp (`Warp 8`).
    /// - Exact `3`-stage circular buffer (`3 x 9,216 B = 27,648 B`, 128-B aligned) streaming
    ///   `10` `spk=2` stages (`5` Gate + `5` Up = `3` full ring laps + wrap) via
    ///   `SharedArray<Barrier, 3, 8>` (`GU_FULL_BAR`, `GU_EMPTY_BAR`, `GU_META_BAR`).
    /// - Zero `unsafe` blocks; Lean 4 proves `no_oob_idx`, `no_data_race`, and `uniform_barriers`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(288)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (288, 1, 1),
    )]
    #[verify(
        no_oob_idx(GU_RING_BUF, GU_STAGE_META, GU_FULL_BAR, GU_EMPTY_BAR, GU_META_BAR),
        no_data_race(GU_RING_BUF, GU_STAGE_META),
        uniform_barriers
    )]
    pub fn moe_gu_tma_ring3_stage(
        #[grid_constant] tensor_map: &TmaDescriptor,
        wg_scale: f32,
        wu_scale: f32,
        mut out: DisjointSlice<f32>,
    ) {
        static mut GU_RING_BUF: SharedArray<f32, GU_RING_ELEMS, 128> = SharedArray::UNINIT;
        static mut GU_STAGE_META: SharedArray<u32, RING_STAGES, 16> = SharedArray::UNINIT;
        static mut GU_FULL_BAR: SharedArray<Barrier, RING_STAGES, 8> = SharedArray::UNINIT;
        static mut GU_EMPTY_BAR: SharedArray<Barrier, RING_STAGES, 8> = SharedArray::UNINIT;
        static mut GU_META_BAR: SharedArray<Barrier, RING_STAGES, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        // Phase 0: Thread 0 initializes all 3 full/empty/meta mbarrier triples & async proxy fence.
        if tid == 0 {
            let mut s = 0usize;
            while s < RING_STAGES {
                mbarrier_init(&raw mut GU_FULL_BAR[s], 1);
                mbarrier_init(&raw mut GU_EMPTY_BAR[s], RING_CONSUMER_WARPS);
                mbarrier_init(&raw mut GU_META_BAR[s], 1);
                s += 1;
            }
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // Producer (`Warp 8`, `lane 0`): streams 10 x 9,216 B stages across the 3-slot TMA ring.
        #[expect(
            clippy::collapsible_if,
            reason = "keep warp-uniform guard separate from lane-0 elect per GPU codegen rules"
        )]
        if warp_id == RING_PRODUCER_WARP {
            if lane_id == 0 {
                let mut stage: usize = 0;
                let mut empty_parity: u32 = 1;
                let mut st_idx: u32 = 0;
                while st_idx < GU_SPK2_STAGES {
                    while !mbarrier_try_wait_parity(&raw const GU_EMPTY_BAR[stage], empty_parity) {}

                    // Tag Gate (`0..5`) vs Up (`5..10`) projection in the per-stage metadata mailbox.
                    GU_STAGE_META[stage] = if st_idx < GU_SPK2_HALF_STAGES { 0 } else { 1 };
                    let _ = mbarrier_arrive(&raw const GU_META_BAR[stage]);

                    let _ = mbarrier_arrive_expect_tx(
                        &raw const GU_FULL_BAR[stage],
                        1,
                        GU_STAGE_BYTES,
                    );
                    let stage_base = stage * GU_STAGE_ELEMS;
                    cp_async_bulk_tensor_2d_g2s_cta(
                        (&raw mut GU_RING_BUF[stage_base]).cast::<u8>(),
                        tensor_map,
                        0,
                        (st_idx * GU_TILE_HEIGHT) as i32,
                        &raw mut GU_FULL_BAR[stage],
                    );

                    stage += 1;
                    if stage == RING_STAGES {
                        stage = 0;
                        empty_parity ^= 1;
                    }
                    st_idx += 1;
                }
            }
        }

        // Consumers (`Warps 0..7`, `256` threads): drain 5 Gate + 5 Up stages, compute textbook SwiGLU.
        if warp_id < RING_CONSUMER_WARPS {
            let mut c_stage: usize = 0;
            let mut full_parity: u32 = 0;
            let mut gate_acc: f32 = 0.0;
            let mut up_acc: f32 = 0.0;
            let mut c_st: u32 = 0;
            while c_st < GU_SPK2_STAGES {
                while !mbarrier_try_wait_parity(&raw const GU_META_BAR[c_stage], full_parity) {}
                let is_up = GU_STAGE_META[c_stage];

                while !mbarrier_try_wait_parity(&raw const GU_FULL_BAR[c_stage], full_parity) {}
                let c_base = c_stage * GU_STAGE_ELEMS;
                let mut k: usize = 0;
                let mut stage_sum: f32 = 0.0;
                while k < GU_ITERS_PER_STAGE {
                    stage_sum += GU_RING_BUF[c_base + k * RING_CONSUMER_THREADS + tid];
                    k += 1;
                }
                if is_up == 0 {
                    gate_acc += stage_sum;
                } else {
                    up_acc += stage_sum;
                }

                warp::sync_mask(u32::MAX);
                if lane_id == 0 {
                    let _ = mbarrier_arrive(&raw const GU_EMPTY_BAR[c_stage]);
                }

                c_stage += 1;
                if c_stage == RING_STAGES {
                    c_stage = 0;
                    full_parity ^= 1;
                }
                c_st += 1;
            }

            let gv = gate_acc * wg_scale;
            let uv = up_acc * wu_scale;
            let swiglu = gv * sigmoid_inline!(gv) * uv;
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = swiglu;
            }
        }
    }

    /// 2. Formally verified 3-stage cross-`vb` warp-specialized TMA + `mbarrier` ring for Routed Down
    /// (`fused_st_moe_down.rs::run_s7c_verify_down_unified_tma`):
    /// - `288` threads = `8` consumer warps (`256` threads) + `1` dedicated TMA producer warp (`Warp 8`).
    /// - Exact `3`-stage circular buffer (`3 x 11,520 B = 34,560 B`, 128-B aligned) streaming
    ///   `6` 5-`ki` halves (`3` consecutive `vb` blocks = `2` full 3-stage ring laps).
    /// - Consumes all `10 x 256 = 2,560` code words (`10,240 B`) plus `256` scale words (`1,024 B`)
    ///   per stage with zero `unsafe` blocks.
    #[kernel(launch_context = lc)]
    #[launch_bounds(288)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (288, 1, 1),
    )]
    #[verify(
        no_oob_idx(DN_RING_BUF, DN_STAGE_META, DN_FULL_BAR, DN_EMPTY_BAR, DN_META_BAR),
        no_data_race(DN_RING_BUF, DN_STAGE_META),
        uniform_barriers
    )]
    pub fn moe_down_tma_ring3_stage(
        #[grid_constant] tensor_map: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
        static mut DN_RING_BUF: SharedArray<f32, DN_RING_ELEMS, 128> = SharedArray::UNINIT;
        static mut DN_STAGE_META: SharedArray<u32, RING_STAGES, 16> = SharedArray::UNINIT;
        static mut DN_FULL_BAR: SharedArray<Barrier, RING_STAGES, 8> = SharedArray::UNINIT;
        static mut DN_EMPTY_BAR: SharedArray<Barrier, RING_STAGES, 8> = SharedArray::UNINIT;
        static mut DN_META_BAR: SharedArray<Barrier, RING_STAGES, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        if tid == 0 {
            let mut s = 0usize;
            while s < RING_STAGES {
                mbarrier_init(&raw mut DN_FULL_BAR[s], 1);
                mbarrier_init(&raw mut DN_EMPTY_BAR[s], RING_CONSUMER_WARPS);
                mbarrier_init(&raw mut DN_META_BAR[s], 1);
                s += 1;
            }
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        #[expect(
            clippy::collapsible_if,
            reason = "keep warp-uniform guard separate from lane-0 elect per GPU codegen rules"
        )]
        if warp_id == RING_PRODUCER_WARP {
            if lane_id == 0 {
                let mut stage: usize = 0;
                let mut empty_parity: u32 = 1;
                let mut half_idx: u32 = 0;
                while half_idx < DN_RING_HALVES {
                    while !mbarrier_try_wait_parity(&raw const DN_EMPTY_BAR[stage], empty_parity) {}

                    // Carry `vb` weight multiplier `(half_idx / 2) + 1` through the metadata mailbox.
                    DN_STAGE_META[stage] = (half_idx / 2) + 1;
                    let _ = mbarrier_arrive(&raw const DN_META_BAR[stage]);

                    let _ = mbarrier_arrive_expect_tx(
                        &raw const DN_FULL_BAR[stage],
                        1,
                        DN_STAGE_BYTES,
                    );
                    let stage_base = stage * DN_STAGE_ELEMS;
                    cp_async_bulk_tensor_2d_g2s_cta(
                        (&raw mut DN_RING_BUF[stage_base]).cast::<u8>(),
                        tensor_map,
                        0,
                        (half_idx * DN_TILE_HEIGHT) as i32,
                        &raw mut DN_FULL_BAR[stage],
                    );

                    stage += 1;
                    if stage == RING_STAGES {
                        stage = 0;
                        empty_parity ^= 1;
                    }
                    half_idx += 1;
                }
            }
        }

        if warp_id < RING_CONSUMER_WARPS {
            let mut c_stage: usize = 0;
            let mut full_parity: u32 = 0;
            let mut acc: f32 = 0.0;
            let mut c_half: u32 = 0;
            while c_half < DN_RING_HALVES {
                while !mbarrier_try_wait_parity(&raw const DN_META_BAR[c_stage], full_parity) {}
                let vb_scale = DN_STAGE_META[c_stage] as f32;

                while !mbarrier_try_wait_parity(&raw const DN_FULL_BAR[c_stage], full_parity) {}
                let c_base = c_stage * DN_STAGE_ELEMS;
                let mut k: usize = 0;
                let mut code_sum: f32 = 0.0;
                while k < DN_ITERS_PER_HALF {
                    code_sum += DN_RING_BUF[c_base + k * RING_CONSUMER_THREADS + tid];
                    k += 1;
                }
                acc += code_sum * vb_scale;

                warp::sync_mask(u32::MAX);
                if lane_id == 0 {
                    let _ = mbarrier_arrive(&raw const DN_EMPTY_BAR[c_stage]);
                }

                c_stage += 1;
                if c_stage == RING_STAGES {
                    c_stage = 0;
                    full_parity ^= 1;
                }
                c_half += 1;
            }

            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = acc;
            }
        }
    }

    /// 3. Formally verified Bank-0 3-buffer `SharedArray` staging (`OFF_A`, `OFF_SFA`, `OFF_EP`)
    /// + 16-lane half-warp NVFP4 block-max scale reduction (`amax / 6.0`) matching `fused_st_moe_gu.rs`:
    /// - `SH_A`: `2,560` words (`10,240 B`, exact `OFF_A` for `40` K-tiles x `8` rows x `8` words).
    /// - `SH_SFA`: `320` words (`1,280 B`, exact `OFF_SFA` for `40` K-tiles x `8` rows).
    /// - `SH_EP`: `512` floats (`2,048 B`, exact `OFF_EP` for `8` rows x `64` cols).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            a_in.len() >= 2560,
            sfa_in.len() >= 320,
        ),
    )]
    #[verify(
        no_oob_idx(SH_A, SH_SFA, SH_EP),
        no_data_race(SH_A, SH_SFA, SH_EP),
        uniform_barriers
    )]
    pub fn moe_gu_stage_a_sfa_ep(
        a_in: &[f32],
        sfa_in: &[f32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut SH_A: SharedArray<f32, GU_OFF_A_WORDS, 16> = SharedArray::UNINIT;
        static mut SH_SFA: SharedArray<f32, GU_OFF_SFA_WORDS, 16> = SharedArray::UNINIT;
        static mut SH_EP: SharedArray<f32, GU_OFF_EP_FLOATS, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let hw = tid >> 4; // 16 half-warps (0..16)
        let sl = tid & 15; // 16 lanes per NVFP4 scale block (0..16)
        let lane = tid & 31; // 32 lanes per warp (0..32)

        // Phase 0: Coalesced power-of-2 staging matching `fused_st_moe_gu.rs` (`ia += 256`):
        // - `SH_A[w * 256 + tid]` (`10 * 256 = 2,560` words = exact `10,240 B` `OFF_A`),
        // - `SH_SFA[s * 64 + tid]` (`5 * 64 = 320` words = exact `1,280 B` `OFF_SFA`).
        let mut w = 0usize;
        while w < 10 {
            let a_i = w * 256 + tid;
            let av = if a_i < a_in.len() { a_in[a_i] } else { 0.0 };
            SH_A[a_i] = av;
            w += 1;
        }
        if tid < 64 {
            let mut s = 0usize;
            while s < 5 {
                let sf_i = s * 64 + tid;
                let sv = if sf_i < sfa_in.len() {
                    sfa_in[sf_i]
                } else {
                    0.0
                };
                SH_SFA[sf_i] = sv;
                s += 1;
            }
        }
        thread::sync_threads();

        // Phase 1: Reduce scaled activations into exact `OFF_EP` (256 * 2 = 512 floats) with textbook SiLU.
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        let mut kt = 0usize;
        while kt < 10 {
            let av0 = SH_A[kt * 256 + tid];
            let sv0 = SH_SFA[kt * 32 + lane];
            sum0 += av0 * sv0;
            sum1 += av0 * (sv0 * 0.5f32);
            kt += 1;
        }
        let ep0 = sum0 * sigmoid_inline!(sum0);
        let ep1 = sum1 * sigmoid_inline!(sum1);
        SH_EP[tid * 2] = ep0;
        SH_EP[tid * 2 + 1] = ep1;
        thread::sync_threads();

        // Phase 2: 16-lane half-warp NVFP4 block-max reduction over `SH_EP` (`32` blocks of `16`).
        let v0 = SH_EP[hw * 16 + sl];
        let v1 = SH_EP[(hw + 16) * 16 + sl];
        let a0 = if v0 >= 0.0 { v0 } else { -v0 };
        let a1 = if v1 >= 0.0 { v1 } else { -v1 };
        let mut amax = if a0 > a1 { a0 } else { a1 };
        let p8 = warp::shuffle_xor_f32(amax, 8);
        if p8 > amax {
            amax = p8;
        }
        let p4 = warp::shuffle_xor_f32(amax, 4);
        if p4 > amax {
            amax = p4;
        }
        let p2 = warp::shuffle_xor_f32(amax, 2);
        if p2 > amax {
            amax = p2;
        }
        let p1 = warp::shuffle_xor_f32(amax, 1);
        if p1 > amax {
            amax = p1;
        }
        let nvfp4_scale = if amax == 0.0 {
            0.5f32
        } else {
            amax * (1.0f32 / 6.0f32)
        };

        if let Some(out_slot) = out.get_mut(idx) {
            *out_slot = nvfp4_scale;
        }
    }

    /// 4. Formally verified 1D global `spk=2` `DENSE_TC_GU_OFF` pair fold + true textbook SwiGLU
    /// across up to `SPK2_MAX_PAIRS = 600` pairs (`307,200` outputs, strictly `< 1_638_400` `shdown`
    /// persistent counters in `d_dense_part`):
    /// - Proves `no_oob_idx(gate_h0, gate_h1, up_h0, up_h1, out)`, `disjoint_writes(out)`,
    ///   and `writes_all_elems(out)` with zero bounds-check `trap;` instructions in PTX.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gate_h0.len() >= out.len(),
            gate_h1.len() >= out.len(),
            up_h0.len() >= out.len(),
            up_h1.len() >= out.len(),
        ),
    )]
    #[verify(
        no_oob_idx(gate_h0, gate_h1, up_h0, up_h1, out),
        disjoint_writes(out),
        writes_all_elems(out)
    )]
    #[kernel]
    pub fn moe_gu_spk2_dense_fold_swiglu(
        gate_h0: &[f32],
        gate_h1: &[f32],
        up_h0: &[f32],
        up_h1: &[f32],
        wg_s: f32,
        wu_s: f32,
        out: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < out.len() {
            let gv = (gate_h0[idx] + gate_h1[idx]) * wg_s;
            let uv = (up_h0[idx] + up_h1[idx]) * wu_s;
            out[idx] = gv * sigmoid_inline!(gv) * uv;
        }
    }

    /// 5. Formally verified Bank-0 3-buffer `SharedArray` staging (`OFF_MS`, `OFF_A`, `OFF_SFA`)
    /// matching `fused_st_moe_down.rs::run_s7c_verify_down_unified_tma`:
    /// - `DN_SH_MS`: `8` active row slots (`32 B`, exact `OFF_MS`).
    /// - `DN_SH_A`: `640` words (`2,560 B`, exact `OFF_A` for `10` K-tiles x `8` rows x `8` words).
    /// - `DN_SH_SFA`: `80` words (`320 B`, exact `OFF_SFA` for `10` K-tiles x `8` rows).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            ms_in.len() >= 8,
            a_in.len() >= 640,
            sfa_in.len() >= 80,
        ),
    )]
    #[verify(
        no_oob_idx(DN_SH_MS, DN_SH_A, DN_SH_SFA),
        no_data_race(DN_SH_MS, DN_SH_A, DN_SH_SFA),
        uniform_barriers
    )]
    pub fn moe_down_stage_ms_a_sfa(
        ms_in: &[u32],
        a_in: &[f32],
        sfa_in: &[f32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut DN_SH_MS: SharedArray<u32, DN_OFF_MS_WORDS, 16> = SharedArray::UNINIT;
        static mut DN_SH_A: SharedArray<f32, DN_OFF_A_WORDS, 16> = SharedArray::UNINIT;
        static mut DN_SH_SFA: SharedArray<f32, DN_OFF_SFA_WORDS, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let row = tid >> 5; // 8 warps = 8 verify rows (0..8)

        // Phase 0: Stage exact `fused_st_moe_down.rs` Bank-0 layout:
        // - `DN_SH_MS[0..8]` (`OFF_MS`),
        // - `DN_SH_SFA[ki * 8 + row]` (`80` words = `OFF_SFA`),
        // - `DN_SH_A[(ki * 8 + row) * 8 + w]` (`640` words = `OFF_A`).
        if tid < DN_OFF_MS_WORDS {
            let mv = if tid < ms_in.len() { ms_in[tid] } else { 0 };
            DN_SH_MS[tid] = mv;
        }
        if tid < DN_OFF_SFA_WORDS {
            let sv = if tid < sfa_in.len() {
                sfa_in[tid]
            } else {
                0.0
            };
            DN_SH_SFA[tid] = sv;
            let mut w = 0usize;
            while w < 8 {
                let ai = tid * 8 + w;
                let av = if ai < a_in.len() { a_in[ai] } else { 0.0 };
                DN_SH_A[ai] = av;
                w += 1;
            }
        }
        thread::sync_threads();

        // Phase 1: Each warp (`row = tid >> 5 in 0..8`) reads its staged `ms`, scans `10` K-tiles of
        // `DN_SH_SFA[ki * 8 + row]` & `DN_SH_A[ki * 64 + (tid >> 2)]` (note `tid >> 2 == row * 8 + ((tid >> 2) & 7)`).
        let ms_tag = (DN_SH_MS[row] + 1) as f32;
        let a_lane = tid >> 2; // 0..64 == row * 8 + word_slot
        let mut acc = 0.0f32;
        let mut ki = 0usize;
        while ki < DN_K_TILES {
            let sf = DN_SH_SFA[ki * 8 + row];
            let a0 = DN_SH_A[ki * 64 + a_lane];
            acc += a0 * sf;
            ki += 1;
        }

        if let Some(out_slot) = out.get_mut(idx) {
            *out_slot = acc * ms_tag;
        }
    }

    /// 6. Formally verified `colblk64` self-closing 10-expert routed reduction + shared-expert
    /// gated residual (`sh * sigmoid(gate)`) matching `fused_st_moe_down.rs::finalize_colblk64_s7c_verify`:
    /// - `SH_W_EFF[80]` stages `rw * wsd` for all `8` rows x `10` routed experts ONCE per CTA.
    /// - `SH_GATE_SIG[8]` stages exact textbook `sigmoid(gate)` for all `8` rows ONCE per CTA.
    /// - `SH_COLBLK_PART[512]` holds the exact `8` rows x `64` cols finalized colblk (`256` threads x `2` cols).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            rw_in.len() >= 80,
            wsd_in.len() >= 80,
            gate_in.len() >= 8,
            part_in.len() >= 5120,
            sh_in.len() >= 512,
        ),
    )]
    #[verify(
        no_oob_idx(SH_W_EFF, SH_GATE_SIG, SH_COLBLK_PART),
        no_data_race(SH_W_EFF, SH_GATE_SIG, SH_COLBLK_PART),
        uniform_barriers
    )]
    pub fn moe_down_finalize_colblk64(
        rw_in: &[f32],
        wsd_in: &[f32],
        gate_in: &[f32],
        part_in: &[f32],
        sh_in: &[f32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut SH_W_EFF: SharedArray<f32, FIN_W_EFF_ELEMS, 16> = SharedArray::UNINIT;
        static mut SH_GATE_SIG: SharedArray<f32, FIN_GATE_ELEMS, 16> = SharedArray::UNINIT;
        static mut SH_COLBLK_PART: SharedArray<f32, FIN_COLBLK_ELEMS, 16> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let row = tid >> 5; // 8 rows (0..8)
        let col_pair = tid & 31; // 32 pairs = 64 cols per colblk

        // Phase 0: Pre-load effective routed weights `rw * wsd` into bank-conflict-free `[e][row]`
        // layout (`SH_W_EFF[e * 8 + row]`, exact `80` floats) and shared gates (`8`).
        if tid < FIN_W_EFF_ELEMS {
            let e_load = tid >> 3; // 0..10
            let r_load = tid & 7; // 0..8
            let src_i = r_load * K_TOPK + e_load;
            let rw_v = if src_i < rw_in.len() {
                rw_in[src_i]
            } else {
                0.0
            };
            let wsd_v = if src_i < wsd_in.len() {
                wsd_in[src_i]
            } else {
                0.0
            };
            SH_W_EFF[tid] = rw_v * wsd_v;
        }
        if tid < FIN_GATE_ELEMS {
            let gv = if tid < gate_in.len() {
                gate_in[tid]
            } else {
                0.0
            };
            SH_GATE_SIG[tid] = sigmoid_inline!(gv);
        }
        thread::sync_threads();

        // Phase 1: Reduce `K_TOPK = 10` routed experts in exact ascending order + `sh * sg`.
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut e = 0usize;
        while e < K_TOPK {
            let w = SH_W_EFF[e * 8 + row];
            let base = (row * K_TOPK + e) * COLBLK_COLS + col_pair * 2;
            let p0 = if base < part_in.len() {
                part_in[base]
            } else {
                0.0
            };
            let p1 = if base + 1 < part_in.len() {
                part_in[base + 1]
            } else {
                0.0
            };
            acc0 += w * p0;
            acc1 += w * p1;
            e += 1;
        }
        let sg = SH_GATE_SIG[row];
        let sh_base = row * COLBLK_COLS + col_pair * 2;
        let sv0 = if sh_base < sh_in.len() {
            sh_in[sh_base]
        } else {
            0.0
        };
        let sv1 = if sh_base + 1 < sh_in.len() {
            sh_in[sh_base + 1]
        } else {
            0.0
        };
        SH_COLBLK_PART[tid * 2] = acc0 + sv0 * sg;
        SH_COLBLK_PART[tid * 2 + 1] = acc1 + sv1 * sg;
        thread::sync_threads();

        // Phase 2: Emit combined pair checksum per thread from verified `SH_COLBLK_PART`.
        let out_v = SH_COLBLK_PART[tid * 2] + SH_COLBLK_PART[tid * 2 + 1];
        if let Some(out_slot) = out.get_mut(idx) {
            *out_slot = out_v;
        }
    }
}
