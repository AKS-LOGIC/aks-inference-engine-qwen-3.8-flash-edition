//! Track P10 (`fused_core`): Lean 4 formally verified fused ABI, prompt-tile GEMM,
//! and persistent v10 barrier odometer kernels for `aks-inference` on Blackwell `sm_120a`.
//!
//! Every `#[verify(...)]` kernel body in this module contains **ZERO `unsafe` blocks**
//! and discharges all Lean 4 (`v4.33.1`, `0 sorryAx`) safety proofs at `PostMem2Reg`,
//! erasing bounds-check `mir.assert` traps before LLVM/PTX lowering:
//!
//! 1. `fused_desc_window_slot_map`:
//!    Models `fused.rs` + `fused_args.rs` (`D_MAX = 96` stage windows × `ARG_STRIDE = 64`
//!    u64 slots = `6,144` words = `48 KiB`, `Ctx::ap_row` / `Ctx::a64_row` row-strided
//!    addressing across decode `[0..37)`, prefill `[37..64)`, and drafter `[64..96)` bands).
//!    Proves `no_oob_idx(arg_blob, slot_stride, out_addrs, out_meta)`,
//!    `disjoint_writes(out_addrs, out_meta)`, `writes_all_elems(out_addrs)`.
//!
//! 2. `fused_cta_sm_pair_bank_map`:
//!    Models `fused.rs` + `main.rs` resident launch grid (`FUSED_CTAS = 376` = `188` SMs × `2`),
//!    `8:1` arrival fold (`FOLD = 8`, `FUSED_INC = 47`), 4-slab HC partition (`94` CTAs/slab),
//!    and all 8 counter banks (`COMPOSED_BANK = 0` .. `SPEC_ROUND_BANK = 7`, `STAGE_STRIDE = 16`,
//!    `STAGE_GROUPS = 188`) via `SharedArray` staging (`BANK_DONE_OFF`, `BANK_GRP_BASE`, `SM_STAGE`).
//!    Proves `no_oob_idx`, `no_data_race`, `disjoint_writes`, `uniform_barriers`.
//!
//! 3. `prompt_tile_mbarrier_double_buf`:
//!    Models `prompt_tile.rs` 2-stage (`PT_STAGES = 2`, `8,192 B` = `2 * 1,024` f32s = exact
//!    `PT_SMEM`) double-buffered weight + activation TMA staging (`W_RING`, `X_RING`) over full
//!    `FLASH_NEXT.hidden = 2,560` (`20` K-chunks = `10` double-buffer laps), synchronized with
//!    `SharedArray<Barrier, 2, 8>` hardware `mbarrier`s (`FULL_BAR`, `X_BAR`, `EMPTY_BAR`,
//!    `META_BAR`), parity phase-toggle (`empty_parity ^= 1` / `full_parity ^= 1`), and 8-warp
//!    (1 warp per output row) × 4-step × `warp::reduce_sum_f32` tiled GEMM dot product.
//!    Proves `no_oob_idx(W_RING, X_RING, SCALE_META, FULL_BAR, X_BAR, EMPTY_BAR, META_BAR)`,
//!    `no_data_race(W_RING, X_RING, SCALE_META)`, `uniform_barriers` (with `DisjointSlice` `out`).
//!
//! 4. `gemm_ntk_lut_double_buf_tile`:
//!    Models `gemm_ntk.rs` + `prompt_tile.rs` 16-entry `SharedArray<f32, 16>` NVFP4 E2M1 LUT
//!    decode + 2-stage double-buffered packed weight/activation staging (`W_STAGE`, `X_STAGE`)
//!    over full `FLASH_NEXT.hidden = 2,560` (`10` chunks × `256`) + UE8M0 power-of-two scale +
//!    sequential per-term dot accumulation + warp reduction.
//!    Proves `no_oob_idx(E2M1_LUT, W_STAGE, X_STAGE, ROW_SUMS, out_part)`,
//!    `no_data_race(E2M1_LUT, W_STAGE, X_STAGE, ROW_SUMS)`, `disjoint_writes(out_part)`,
//!    `uniform_barriers`.
//!
//! 5. `v10_barrier_odometer_phase_step`:
//!    Models `fused.rs` + `main.rs` + `validate_monotone_odometer.py` deterministic persistent
//!    barrier odometer (`FUSED_CTAS = 376`, `FOLD = 8`, `FUSED_INC = 47`, `ODO_SHADOW_WORDS = 16`,
//!    monotone `target(L, k) = (L * n_bound + k) * 47`, single epoch advance at `k == n_bound`,
//!    8:1 group-fold residue invariance, and alternating `phase ^= 1` transitions).
//!    Proves `no_oob_idx(GRP_FOLD, ODO_SHADOW, PHASE_HIST, out_odo, out_phase)`,
//!    `no_data_race(GRP_FOLD, ODO_SHADOW, PHASE_HIST)`, `disjoint_writes(out_odo, out_phase)`,
//!    `uniform_barriers`.

use cuda_device::{
    DisjointSlice, SharedArray,
    barrier::{
        Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
        mbarrier_init, mbarrier_try_wait_parity,
    },
    cuda_module, kernel, launch_bounds, launch_contract, thread,
    tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s_cta},
    verify, warp,
};

pub const TRACK_NAME: &str = "fused_core";

// ---- Canonical `FLASH_NEXT` (`crates/core/src/lib.rs`) + `fused.rs` / `main.rs` constants ----

/// `FLASH_NEXT.hidden` model dimension (`crates/core/src/lib.rs:45`).
pub const FLASH_HIDDEN: usize = 2560;
/// Physical SMs on RTX PRO 6000 Blackwell (`sm_120a`, `fused.rs:343`).
pub const FUSED_SMS: usize = 188;
/// Resident CTAs per SM (`#[launch_bounds(256, 2)]`, `fused.rs:350`).
pub const FUSED_CTAS_PER_SM: usize = 2;
/// Resident fused grid CTA count (`188 * 2 = 376`, `fused.rs:359`).
pub const FUSED_CTAS: usize = FUSED_SMS * FUSED_CTAS_PER_SM;
/// Fused CTA thread count (`32 * 8 = 256`, `fused.rs:353`).
pub const FUSED_THREADS: u32 = 256;
/// Arrival fold factor (`8:1`, `fused.rs:362`).
pub const FOLD: usize = 8;
/// Monotone `done[0]` bumps per grid boundary (`376 / 8 = 47`, `fused.rs:365`).
pub const FUSED_INC: usize = FUSED_CTAS / FOLD;
/// CTAs per K-slab in the 4-slab HC partition (`376 / 4 = 94`, `FLASH_NEXT.hc_count = 4`).
pub const HC_SLAB_CTAS: usize = FUSED_CTAS / 4;

/// u64 argument slots per stage descriptor window (`fused.rs:995`, `fused_args.rs:20`).
pub const ARG_STRIDE: usize = 64;
/// Stage descriptor band boundaries (`fused.rs:2196-2260`).
pub const S_MAX: usize = 37;
pub const P_FIRST: usize = 37;
pub const P_LAST: usize = 63;
pub const D_BASE: usize = 64;
pub const D_MAX: usize = 96;
/// Total u64 words in the host-built fused argument blob (`96 * 64 = 6,144`, `fused_args.rs:172`).
pub const BLOB_WORDS: usize = D_MAX * ARG_STRIDE;

/// Counter bank cache-line stride in u64 words (`16` u64 = `128 B`, `main.rs:2789`).
pub const STAGE_STRIDE: usize = 16;
/// Reserved group rows per barrier bank (`188`, `main.rs:2786`).
pub const STAGE_GROUPS: usize = FUSED_SMS;
/// Distinct counter banks (`COMPOSED_BANK=0` .. `SPEC_ROUND_BANK=7`).
pub const NUM_BANKS: usize = 8;

/// Host-mapped odometer carrier words (`ODO_SHADOW_WORDS = 16`, `fused.rs:446`).
pub const ODO_SHADOW_WORDS: usize = 16;
pub const ODO_N_BOUND: usize = 0;
pub const ODO_INC: usize = 1;
pub const ODO_SELF: usize = 2;
pub const ODO_LAUNCHES: usize = 3;
pub const ODO_DONE0: usize = 4;
pub const ODO_PHASE: usize = 5;
pub const ODO_LAST_TARGET: usize = 6;
pub const ODO_MONO_OK: usize = 7;
pub const ODO_VISITS: usize = 8;

// ---- Canonical `prompt_tile.rs` / `gemm_ntk.rs` double-buffer geometry ------

/// Number of double-buffer staging slots (`PT_STAGES = 2`, `prompt_tile.rs:194`).
pub const PT_STAGES: usize = 2;
/// Output rows per warp group (`8` warps = `8` rows/group, `prompt_tile.rs:191`).
pub const PT_GROUP_ROWS: usize = 8;
/// Compute warps in `prompt_tile_mbarrier_double_buf` (`8` warps = `256` threads).
pub const PT_CONSUMER_WARPS: u32 = 8;
/// Dedicated TMA producer warp (`Warp 8`, threads `256..287`).
pub const PT_PRODUCER_WARP: u32 = 8;
/// Total block size for warp-specialized prompt-tile TMA kernel (`288` = `9` warps).
pub const PT_WS_BLOCK: u32 = (PT_CONSUMER_WARPS + 1) * 32;
/// Consumer threads (`256`).
pub const PT_CONSUMER_THREADS: usize = (PT_CONSUMER_WARPS * 32) as usize;
/// 2D TMA tile width (`32` floats = `128 B`, one warp step).
pub const PT_TMA_W: u32 = 32;
/// 2D TMA weight tile height (`32` rows = `8` output rows × `4` warp steps).
pub const PT_TMA_H: u32 = 32;
/// 2D TMA activation tile height (`4` rows × `32` floats = `128` elements per K-chunk).
pub const PT_X_TMA_H: u32 = 4;
/// Elements per staged weight chunk (`32 * 32 = 1,024` floats = `4,096 B` = exact `prompt_tile.rs` stage).
pub const PT_STAGE_ELEMS: usize = (PT_TMA_W * PT_TMA_H) as usize;
/// Elements per staged activation chunk (`32 * 4 = 128` floats = `512 B`).
pub const PT_X_STAGE_ELEMS: usize = (PT_TMA_W * PT_X_TMA_H) as usize;
/// Total double-buffer weight ring elements (`2 * 1,024 = 2,048` floats = `8,192 B` = exact `PT_SMEM`).
pub const PT_RING_ELEMS: usize = PT_STAGES * PT_STAGE_ELEMS;
/// Total double-buffer activation ring elements (`2 * 128 = 256` floats = `1,024 B`).
pub const PT_X_RING_ELEMS: usize = PT_STAGES * PT_X_STAGE_ELEMS;
/// Weight TMA bytes per stage (`1,024 * 4 = 4,096 B` = exact `prompt_tile.rs` stage).
pub const PT_W_STAGE_BYTES: u32 = (PT_STAGE_ELEMS * 4) as u32;
/// Activation TMA bytes per stage (`128 * 4 = 512 B`).
pub const PT_X_STAGE_BYTES: u32 = (PT_X_STAGE_ELEMS * 4) as u32;
/// Combined TMA bytes per stage (`4,096 B` weights + `512 B` activations = `4,608 B`).
pub const PT_STAGE_TOTAL_BYTES: u32 = PT_W_STAGE_BYTES + PT_X_STAGE_BYTES;
/// Number of 128-element K-chunks streamed across the 2-stage ring (`20` chunks = `10` full laps,
/// `K = 20 * 128 = 2,560` = exact `FLASH_NEXT.hidden`).
pub const PT_NUM_CHUNKS: u32 = 20;

/// NVFP4 E2M1 LUT size (`16` entries, `gemm_ntk.rs:190`).
pub const NTK_LUT_LEN: usize = 16;
/// Double-buffered packed weight/activation stage width (`256` words/stage × `2` stages = `512`).
pub const NTK_STAGE_WORDS: usize = 256;
pub const NTK_RING_WORDS: usize = PT_STAGES * NTK_STAGE_WORDS;
/// Number of double-buffered K-chunks processed by `gemm_ntk_lut_double_buf_tile`
/// (`10` chunks × `256` = `2,560` = exact `FLASH_NEXT.hidden`).
pub const NTK_CHUNKS: usize = 10;

// Compile-time pins matching `FLASH_NEXT` (`crates/core/src/lib.rs`), `fused_args.rs`,
// `fused.rs`, `main.rs`, and `prompt_tile.rs`.
const _: () = assert!(FUSED_CTAS == 376 && FUSED_INC == 47 && HC_SLAB_CTAS == 94);
const _: () = assert!(BLOB_WORDS == 6144 && P_LAST + 1 == D_BASE && S_MAX == P_FIRST);
const _: () = assert!(PT_RING_ELEMS * 4 == 8192 && PT_STAGE_TOTAL_BYTES == 4608);
const _: () = assert!((PT_NUM_CHUNKS as usize) * PT_X_STAGE_ELEMS == FLASH_HIDDEN);
const _: () = assert!(NTK_CHUNKS * NTK_STAGE_WORDS == FLASH_HIDDEN);

/// Branchless NVFP4 E2M1 LUT decode matching `gemm_ntk.rs:195-196` (`code == 8` -> `+0.0`).
#[inline(always)]
pub fn e2m1_lut_value(code: usize) -> f32 {
    let c = (code & 15) as u32;
    let e = (c >> 1) & 3;
    let m = (c & 1) as f32;
    let pow = f32::from_bits((e + 126) << 23);
    let is_sub = (e == 0) as u32 as f32;
    let mag = is_sub * (0.5 * m) + (1.0 - is_sub) * ((1.0 + 0.5 * m) * pow);
    let neg_bit = ((c >> 3) & 1) as f32;
    let sign = 1.0 - 2.0 * neg_bit;
    let nz = ((c & 7) != 0) as u32 as f32;
    nz * sign * mag
}

/// Exact UE8M0 power-of-two scale decode (`prompt_tile.rs:383`).
#[inline(always)]
pub fn ue8m0_scale_f32(code: u8) -> f32 {
    f32::from_bits((code as u32) << 23)
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// **Kernel 1 (Pillar 1a):** Fused descriptor-window / slot / row-stride address mapper.
    ///
    /// Covers all `BLOB_WORDS = 6,144` (`D_MAX = 96` stage windows × `ARG_STRIDE = 64` u64 slots)
    /// across decode (`0..37`), prefill (`37..64`), and drafter (`64..96`) bands, computing
    /// `Ctx::ap_row` (`base + row_idx * stride_bytes`) and packing `(band, sid, off, byte_off)`
    /// metadata branchlessly via the bit-split bijection `slot = (idx >> 6) * 64 + (idx & 63)`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            arg_blob.len() >= out_addrs.len(),
            slot_stride.len() >= out_addrs.len(),
            out_meta.len() >= out_addrs.len(),
            out_addrs.len() >= out_meta.len(),
        ),
    )]
    #[verify(
        no_oob_idx(arg_blob, slot_stride, out_addrs, out_meta),
        disjoint_writes(out_addrs, out_meta),
        writes_all_elems(out_addrs)
    )]
    #[kernel]
    pub fn fused_desc_window_slot_map(
        arg_blob: &[u64],
        slot_stride: &[u64],
        row_idx: u32,
        out_addrs: &mut [u64],
        out_meta: &mut [u64],
    ) {
        let idx = thread::index_1d().get();
        if idx < out_addrs.len() {
            // Bit-split descriptor coordinates: `sid = idx / 64`, `off = idx % 64`.
            let sid = idx >> 6;
            let off = idx & 63;
            let slot = sid * ARG_STRIDE + off;

            let base_ptr = arg_blob[slot];
            let stride = slot_stride[slot];
            let resolved = base_ptr.wrapping_add((row_idx as u64).wrapping_mul(stride));

            // Branchless band classification matching `fused.rs:2196-2260`:
            //   0 = decode (`0..S_MAX=37`), 1 = prefill (`37..64`), 2 = drafter (`64..96`), 3 = OOB
            let band: u64 =
                (sid >= S_MAX) as u64 + (sid >= D_BASE) as u64 + (sid >= D_MAX) as u64;
            let byte_off = (slot as u64) << 3;
            let packed_meta = (band << 48)
                | (((sid as u64) & 0xFFFF) << 32)
                | (((off as u64) & 0xFF) << 24)
                | (byte_off & 0x00FF_FFFF);

            out_addrs[slot] = resolved;
            out_meta[slot] = packed_meta;
        }
    }

    /// **Kernel 2 (Pillar 1b):** CTA-to-SM-pair (`376` CTAs = `188` SMs × `2`) + 4-slab
    /// + 8-bank counter-line address mapper staged through three `SharedArray`s.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            out_bank_lines.len() >= out_sm_pair.len(),
            out_sm_pair.len() >= out_bank_lines.len(),
        ),
    )]
    #[verify(
        no_oob_idx(BANK_DONE_OFF, BANK_GRP_BASE, SM_STAGE, out_sm_pair, out_bank_lines),
        no_data_race(BANK_DONE_OFF, BANK_GRP_BASE, SM_STAGE),
        disjoint_writes(out_sm_pair, out_bank_lines),
        uniform_barriers
    )]
    pub fn fused_cta_sm_pair_bank_map(out_sm_pair: &mut [u64], out_bank_lines: &mut [u64]) {
        static mut BANK_DONE_OFF: SharedArray<u64, NUM_BANKS> = SharedArray::UNINIT;
        static mut BANK_GRP_BASE: SharedArray<u64, NUM_BANKS> = SharedArray::UNINIT;
        static mut SM_STAGE: SharedArray<u64, 256> = SharedArray::UNINIT;

        let _ = lc;
        let gid = thread::index_1d().get();
        let bx = thread::blockIdx_x() as u64;
        let tid = thread::threadIdx_x() as usize;
        let wid = tid >> 5;
        let lane = tid & 31;

        let sm_id = bx >> 1;
        let sm_slot = bx & 1;
        let fold_grp = bx >> 3;
        let fold_lane = bx & 7;
        let slab = bx / (HC_SLAB_CTAS as u64);
        let slab_loc = bx % (HC_SLAB_CTAS as u64);
        let slab_sm = slab_loc >> 1;
        let slab_slot = slab_loc & 1;

        if tid < NUM_BANKS {
            let b = tid as u64;
            BANK_DONE_OFF[tid] = b * (STAGE_STRIDE as u64);
            BANK_GRP_BASE[tid] = (b * (STAGE_GROUPS as u64) + fold_grp) * (STAGE_STRIDE as u64);
        }
        let packed_sm = (sm_id << 32)
            | (sm_slot << 24)
            | (fold_grp << 16)
            | (fold_lane << 12)
            | (slab << 8)
            | (slab_sm << 1)
            | slab_slot;
        SM_STAGE[wid * 32 + lane] = packed_sm;

        thread::sync_threads();

        let done_word = BANK_DONE_OFF[wid];
        let grp_word = BANK_GRP_BASE[wid];
        let sm_desc = SM_STAGE[tid];
        let packed_bank =
            ((wid as u64) << 48) | ((grp_word & 0xFFFF_FFFF) << 16) | (done_word & 0xFFFF);

        if gid < out_sm_pair.len() {
            out_sm_pair[gid] = sm_desc;
            out_bank_lines[gid] = packed_bank;
        }
    }

    /// **Kernel 3 (Pillar 2a):** Prompt-prefill 2-stage (`PT_STAGES = 2`, `8,192 B` `W_RING`
    /// + `1,024 B` `X_RING`) double-buffered TMA + `SharedArray<Barrier, 2, 8>` `mbarrier` GEMM
    /// over full `FLASH_NEXT.hidden = 2,560` (`20` K-chunks = `10` double-buffer parity laps).
    ///
    /// Mirrors `prompt_tile.rs` (`8` output rows per warp group, `2` staging buffers × `4,096 B`
    /// = `8,192 B` `PT_SMEM`, `4` steps of `32` lanes = `128` elements per chunk, per-row
    /// `warp::reduce_sum_f32` epilogue) with warp-specialized TMA producer (`Warp 8`) and
    /// `8` compute warps (`Warps 0..7` = `256` threads) synchronized via `FULL_BAR[2]`
    /// (`4,096 B` weight TMA), `X_BAR[2]` (`512 B` activation TMA), `EMPTY_BAR[2]` (count `8`),
    /// and `META_BAR[2]`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(288)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (288, 1, 1),
    )]
    #[verify(
        no_oob_idx(W_RING, X_RING, SCALE_META, FULL_BAR, X_BAR, EMPTY_BAR, META_BAR),
        no_data_race(W_RING, X_RING, SCALE_META),
        uniform_barriers
    )]
    pub fn prompt_tile_mbarrier_double_buf(
        #[grid_constant] weight_tmap: &TmaDescriptor,
        #[grid_constant] act_tmap: &TmaDescriptor,
        mut out: DisjointSlice<f32>,
    ) {
        /// 128-byte aligned 2-stage weight double buffer (`2 * 1,024 = 2,048` f32s = `8,192 B` = `PT_SMEM`).
        static mut W_RING: SharedArray<f32, PT_RING_ELEMS, 128> = SharedArray::UNINIT;
        /// 128-byte aligned 2-stage activation double buffer (`2 * 128 = 256` f32s = `1,024 B`).
        static mut X_RING: SharedArray<f32, PT_X_RING_ELEMS, 128> = SharedArray::UNINIT;
        /// 2-stage per-chunk UE8M0 scale mailbox (`Warp 8` -> `Warps 0..7`).
        static mut SCALE_META: SharedArray<f32, PT_STAGES, 16> = SharedArray::UNINIT;
        /// Per-stage weight TMA completion `mbarrier` array (`count = 1`, `4,096 B` per stage).
        static mut FULL_BAR: SharedArray<Barrier, PT_STAGES, 8> = SharedArray::UNINIT;
        /// Per-stage activation TMA completion `mbarrier` array (`count = 1`, `512 B` per stage).
        static mut X_BAR: SharedArray<Barrier, PT_STAGES, 8> = SharedArray::UNINIT;
        /// Per-stage consumer release `mbarrier` array (`count = 8` compute warps).
        static mut EMPTY_BAR: SharedArray<Barrier, PT_STAGES, 8> = SharedArray::UNINIT;
        /// Per-stage scale mailbox `mbarrier` array (`count = 1`).
        static mut META_BAR: SharedArray<Barrier, PT_STAGES, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid_u32 = thread::threadIdx_x();
        let tid = tid_u32 as usize;
        let warp_id = warp::warp_id();
        let lane_id = tid_u32 % 32;

        // Phase 0: Thread 0 initializes all 4 double-buffer mbarrier arrays and flushes async proxy.
        if tid == 0 {
            let mut s = 0usize;
            while s < PT_STAGES {
                mbarrier_init(&raw mut FULL_BAR[s], 1);
                mbarrier_init(&raw mut X_BAR[s], 1);
                mbarrier_init(&raw mut EMPTY_BAR[s], PT_CONSUMER_WARPS);
                mbarrier_init(&raw mut META_BAR[s], 1);
                s += 1;
            }
            fence_proxy_async_shared_cta();
        }
        thread::sync_threads();

        // Producer (`Warp 8`, `lane 0`): double-buffers `PT_NUM_CHUNKS = 20` tiles (`10` laps, `K = 2,560`).
        #[expect(
            clippy::collapsible_if,
            reason = "keep warp-uniform guard separate from lane-0 elect per GPU codegen rules"
        )]
        if warp_id == PT_PRODUCER_WARP {
            if lane_id == 0 {
                let mut stage: usize = 0;
                let mut empty_parity: u32 = 1;
                let mut chunk: u32 = 0;
                while chunk < PT_NUM_CHUNKS {
                    while !mbarrier_try_wait_parity(&raw const EMPTY_BAR[stage], empty_parity) {}

                    // Publish per-chunk UE8M0 power-of-two scale (`exp = 125..128` -> `0.25, 0.5, 1.0, 2.0`).
                    let exp_code = (125u32 + (chunk & 3)) << 23;
                    SCALE_META[stage] = f32::from_bits(exp_code);
                    let _ = mbarrier_arrive(&raw const META_BAR[stage]);

                    let _ = mbarrier_arrive_expect_tx(
                        &raw const FULL_BAR[stage],
                        1,
                        PT_W_STAGE_BYTES,
                    );
                    let _ = mbarrier_arrive_expect_tx(
                        &raw const X_BAR[stage],
                        1,
                        PT_X_STAGE_BYTES,
                    );
                    let w_base = stage * PT_STAGE_ELEMS;
                    let x_base = stage * PT_X_STAGE_ELEMS;
                    cp_async_bulk_tensor_2d_g2s_cta(
                        (&raw mut W_RING[w_base]).cast::<u8>(),
                        weight_tmap,
                        0,
                        (chunk * PT_TMA_H) as i32,
                        &raw mut FULL_BAR[stage],
                    );
                    cp_async_bulk_tensor_2d_g2s_cta(
                        (&raw mut X_RING[x_base]).cast::<u8>(),
                        act_tmap,
                        0,
                        (chunk * PT_X_TMA_H) as i32,
                        &raw mut X_BAR[stage],
                    );

                    stage += 1;
                    if stage == PT_STAGES {
                        stage = 0;
                        empty_parity ^= 1;
                    }
                    chunk += 1;
                }
            }
        }

        // Consumers (`Warps 0..7` = `256` threads): 1 warp per output row, ZERO inner `if` branches.
        if warp_id < PT_CONSUMER_WARPS {
            let lane = lane_id as usize;
            let mut c_stage: usize = 0;
            let mut full_parity: u32 = 0;
            let mut acc: f32 = 0.0;
            let mut c_chunk: u32 = 0;
            while c_chunk < PT_NUM_CHUNKS {
                while !mbarrier_try_wait_parity(&raw const META_BAR[c_stage], full_parity) {}
                let scl = SCALE_META[c_stage];

                while !mbarrier_try_wait_parity(&raw const FULL_BAR[c_stage], full_parity) {}
                while !mbarrier_try_wait_parity(&raw const X_BAR[c_stage], full_parity) {}
                let w_cbase = c_stage * PT_STAGE_ELEMS;
                let x_cbase = c_stage * PT_X_STAGE_ELEMS;
                let mut step: usize = 0;
                while step < 4 {
                    let w_val = W_RING[w_cbase + step * PT_CONSUMER_THREADS + tid];
                    let x_val = X_RING[x_cbase + step * 32 + lane];
                    acc += (w_val * scl) * x_val;
                    step += 1;
                }

                warp::sync_mask(u32::MAX);
                if lane_id == 0 {
                    let _ = mbarrier_arrive(&raw const EMPTY_BAR[c_stage]);
                }

                c_stage += 1;
                if c_stage == PT_STAGES {
                    c_stage = 0;
                    full_parity ^= 1;
                }
                c_chunk += 1;
            }

            let row_sum = warp::reduce_sum_f32(acc);
            if let Some(out_slot) = out.get_mut(idx) {
                *out_slot = row_sum;
            }
        }
    }

    /// **Kernel 4 (Pillar 2b):** `gemm_ntk.rs` + `prompt_tile.rs` NVFP4 E2M1 LUT + double-buffered
    /// staging + UE8M0 scale decode + 8-warp row dot reduction over full `FLASH_NEXT.hidden = 2,560`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            w_packed.len() >= out_part.len(),
            w_scales.len() >= out_part.len(),
            x_act.len() >= out_part.len(),
        ),
    )]
    #[verify(
        no_oob_idx(E2M1_LUT, W_STAGE, X_STAGE, ROW_SUMS, out_part),
        no_data_race(E2M1_LUT, W_STAGE, X_STAGE, ROW_SUMS),
        disjoint_writes(out_part),
        uniform_barriers
    )]
    pub fn gemm_ntk_lut_double_buf_tile(
        w_packed: &[u32],
        w_scales: &[u8],
        x_act: &[f32],
        out_part: &mut [f32],
    ) {
        /// Exact 16-entry NVFP4 E2M1 shared-memory LUT (`gemm_ntk.rs:190`).
        static mut E2M1_LUT: SharedArray<f32, NTK_LUT_LEN> = SharedArray::UNINIT;
        /// Double-buffered packed `u32` weight words (`2` stages × `256` words = `2,048 B`).
        static mut W_STAGE: SharedArray<u32, NTK_RING_WORDS, 16> = SharedArray::UNINIT;
        /// Double-buffered `f32` activation tile (`2` stages × `256` floats = `2,048 B`).
        static mut X_STAGE: SharedArray<f32, NTK_RING_WORDS, 16> = SharedArray::UNINIT;
        /// Per-warp reduced row partial sums (`8` warps = `8` output rows/group).
        static mut ROW_SUMS: SharedArray<f32, PT_GROUP_ROWS> = SharedArray::UNINIT;

        let _ = lc;
        let gid = thread::index_1d().get();
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let wid = tid >> 5;
        let lane = tid & 31;

        // Phase 0: inline branchless seed of `E2M1_LUT[0..16]` (`code == 8` -> `+0.0`).
        if tid < NTK_LUT_LEN {
            let c = (tid & 15) as u32;
            let e = (c >> 1) & 3;
            let m = (c & 1) as f32;
            let pow = f32::from_bits((e + 126) << 23);
            let is_sub = (e == 0) as u32 as f32;
            let mag = is_sub * (0.5 * m) + (1.0 - is_sub) * ((1.0 + 0.5 * m) * pow);
            let sign = 1.0 - 2.0 * (((c >> 3) & 1) as f32);
            let nz = ((c & 7) != 0) as u32 as f32;
            E2M1_LUT[tid] = nz * sign * mag;
        }
        thread::sync_threads();

        // Phase 1: 2-stage double-buffered weight/activation staging + NVFP4 LUT decode.
        let mut acc = 0.0f32;
        let mut chunk = 0usize;
        while chunk < NTK_CHUNKS {
            let stage = chunk & 1;
            let stage_base = stage * NTK_STAGE_WORDS;
            let src_idx = (bx * NTK_CHUNKS + chunk) * NTK_STAGE_WORDS + tid;

            W_STAGE[stage_base + tid] = if src_idx < w_packed.len() {
                w_packed[src_idx]
            } else {
                0u32
            };
            X_STAGE[stage_base + tid] = if src_idx < x_act.len() {
                x_act[src_idx]
            } else {
                0.0f32
            };

            thread::sync_threads();

            let four = W_STAGE[stage_base + wid * 32 + lane];
            let sc_byte = if src_idx < w_scales.len() {
                w_scales[src_idx]
            } else {
                127u8
            };
            let scl = f32::from_bits((sc_byte as u32) << 23);

            let w0 = E2M1_LUT[(four & 15) as usize] * scl;
            let w1 = E2M1_LUT[((four >> 4) & 15) as usize] * scl;
            let w2 = E2M1_LUT[((four >> 8) & 15) as usize] * scl;
            let w3 = E2M1_LUT[((four >> 12) & 15) as usize] * scl;
            let w4 = E2M1_LUT[((four >> 16) & 15) as usize] * scl;
            let w5 = E2M1_LUT[((four >> 20) & 15) as usize] * scl;
            let w6 = E2M1_LUT[((four >> 24) & 15) as usize] * scl;
            let w7 = E2M1_LUT[((four >> 28) & 15) as usize] * scl;

            let x_base = lane * 8;
            acc += w0 * X_STAGE[stage_base + x_base];
            acc += w1 * X_STAGE[stage_base + x_base + 1];
            acc += w2 * X_STAGE[stage_base + x_base + 2];
            acc += w3 * X_STAGE[stage_base + x_base + 3];
            acc += w4 * X_STAGE[stage_base + x_base + 4];
            acc += w5 * X_STAGE[stage_base + x_base + 5];
            acc += w6 * X_STAGE[stage_base + x_base + 6];
            acc += w7 * X_STAGE[stage_base + x_base + 7];

            thread::sync_threads();
            chunk += 1;
        }

        // Phase 2: per-row warp reduction -> `ROW_SUMS[wid]` -> disjoint partial write.
        let row_sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            ROW_SUMS[wid] = row_sum;
        }
        thread::sync_threads();

        let final_row = ROW_SUMS[wid];
        if gid < out_part.len() {
            out_part[gid] = final_row;
        }
    }

    /// **Kernel 5 (Pillar 3):** Deterministic `v10`-style persistent barrier odometer &
    /// phase-toggle state transition machine (`uniform_barriers`, `no_oob_idx`, `no_data_race`,
    /// `disjoint_writes`) with flattened branchless transition arithmetic.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            out_phase.len() >= out_odo.len(),
            out_odo.len() >= out_phase.len(),
            out_grp.len() >= out_odo.len(),
        ),
    )]
    #[verify(
        no_oob_idx(GRP_FOLD, ODO_SHADOW, PHASE_HIST, out_odo, out_phase, out_grp),
        no_data_race(GRP_FOLD, ODO_SHADOW, PHASE_HIST),
        disjoint_writes(out_odo, out_phase, out_grp),
        uniform_barriers
    )]
    pub fn v10_barrier_odometer_phase_step(
        init_epoch: u64,
        bank_id: u64,
        n_bound: u32,
        n_steps: u32,
        out_odo: &mut [u64],
        out_phase: &mut [u32],
        out_grp: &mut [u64],
    ) {
        /// 47 active 8:1 fold-group counters (padded to 64 for power-of-two masking).
        static mut GRP_FOLD: SharedArray<u64, 64> = SharedArray::UNINIT;
        /// 16-word host-mapped odometer carrier (`ODO_SHADOW_WORDS = 16`, `fused.rs:446`).
        static mut ODO_SHADOW: SharedArray<u64, ODO_SHADOW_WORDS> = SharedArray::UNINIT;
        /// Per-thread deterministic phase-toggle + residue-invariant trace.
        static mut PHASE_HIST: SharedArray<u32, 256> = SharedArray::UNINIT;

        let _ = lc;
        let gid = thread::index_1d().get();
        let tid = thread::threadIdx_x() as usize;
        let nb_u64 = n_bound as u64;
        let inc_u64 = FUSED_INC as u64;

        // Phase 0: clean initialization of all 3 shared state arrays.
        if tid < 64 {
            GRP_FOLD[tid] = 0;
        }
        if tid < ODO_SHADOW_WORDS {
            ODO_SHADOW[tid] = 0;
        }
        PHASE_HIST[tid] = 0;
        thread::sync_threads();

        // Phase 1: Thread 0 seeds the initial odometer state for `init_epoch`.
        if tid == 0 {
            let init_done = init_epoch.wrapping_mul(nb_u64).wrapping_mul(inc_u64);
            ODO_SHADOW[ODO_N_BOUND] = nb_u64;
            ODO_SHADOW[ODO_INC] = inc_u64;
            ODO_SHADOW[ODO_SELF] = bank_id;
            ODO_SHADOW[ODO_LAUNCHES] = init_epoch;
            ODO_SHADOW[ODO_DONE0] = init_done;
            ODO_SHADOW[ODO_PHASE] = 0;
            ODO_SHADOW[ODO_LAST_TARGET] = init_done;
            ODO_SHADOW[ODO_MONO_OK] = 1;
            ODO_SHADOW[ODO_VISITS] = 0;
        }
        thread::sync_threads();

        // Phase 2: Persistent CTA-uniform odometer & phase-toggle state transitions (branchless).
        let mut step: u32 = 0;
        let mut k_in_launch: u32 = 0;
        let mut cur_phase: u32 = 0;
        while step < n_steps {
            let next_k = k_in_launch + 1;
            let hit_end = (next_k == n_bound) as u32;

            // Sub-phase 2A: 47 groups fold 8 CTA arrivals each; Thread 0 advances odometer.
            if tid < FUSED_INC {
                GRP_FOLD[tid] = GRP_FOLD[tid] + (FOLD as u64);
            }
            if tid == 0 {
                let cur_ep = ODO_SHADOW[ODO_LAUNCHES];
                let prev_tgt = ODO_SHADOW[ODO_LAST_TARGET];
                let target = (cur_ep * nb_u64 + (next_k as u64)) * inc_u64;
                let new_done = ODO_SHADOW[ODO_DONE0] + inc_u64;
                let step_ok = ((target > prev_tgt) & (new_done == target)) as u64;
                let next_phase = cur_phase ^ 1;

                ODO_SHADOW[ODO_DONE0] = new_done;
                ODO_SHADOW[ODO_LAST_TARGET] = target;
                ODO_SHADOW[ODO_PHASE] = next_phase as u64;
                ODO_SHADOW[ODO_MONO_OK] = ODO_SHADOW[ODO_MONO_OK] & step_ok;
                ODO_SHADOW[ODO_VISITS] = ODO_SHADOW[ODO_VISITS] + 1;
                ODO_SHADOW[ODO_LAUNCHES] = cur_ep + (hit_end as u64);
            }

            thread::sync_threads();

            // Sub-phase 2B: all 256 threads observe updated phase & verify 8:1 fold residue (0 branches).
            let obs_phase = (ODO_SHADOW[ODO_PHASE] as u32) & 1;
            let grp_val = GRP_FOLD[tid % FUSED_INC];
            let residue_bad = ((grp_val & 7) != 0) as u32;
            PHASE_HIST[tid] = (PHASE_HIST[tid] << 1) | (obs_phase ^ residue_bad);

            // Advance CTA-uniform loop counters branchlessly before the back-edge barrier.
            k_in_launch = next_k * (1 - hit_end);
            cur_phase ^= 1;
            step += 1;

            thread::sync_threads();
        }
        // Barrier separating loop-head writes (Sub-phase 2A) from post-loop publish (Phase 3).
        thread::sync_threads();

        // Phase 3: Branchless publish of odometer words, group-fold counts, and phase history.
        let odo_word = ODO_SHADOW[tid & 15];
        let grp_out = GRP_FOLD[tid % FUSED_INC];
        let hist_word = PHASE_HIST[tid];

        if gid < out_odo.len() {
            out_odo[gid] = odo_word;
            out_phase[gid] = hist_word;
            out_grp[gid] = grp_out;
        }
    }
}
