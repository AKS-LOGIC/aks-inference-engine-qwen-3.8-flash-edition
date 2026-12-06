//! Track P1 (`hc_trunk`): Lean 4 formally verified Hyper-Connection & Trunk kernels
//! for `aks-inference` (`sm_120a`, ZERO `unsafe` inside every `#[verify]` kernel).
//!
//! Model shapes verified from `FLASH_NEXT` (`crates/core/src/lib.rs:44-58`) and engine
//! host allocations (`crates/engine/src/native_engine.rs:5478-5874`):
//! - `HIDDEN = 2560`, `HC = 4`, `HC_DIM = 4 * 2560 = 10240`, `HC_RANK = 320`
//! - `VERIFY_W = 8` multi-row verify window, `BLOCK_SIZE = 256` (`8` warps x `32` lanes)
//! - `1`: `hc_embed_broadcast` — BF16 row widen into `out_cur[2560]` + 4-stream `out_res[10240]`
//!        (`no_oob_idx(out_res)`, `disjoint_writes(out_res)`, `writes_all_elems(out_res)`)
//! - `2`: `hc_combine_4stream` — 4-stream residual mix `res + bo * 2*sigmoid(inj[c]*0.25)`
//!        (`no_oob_idx(residual, out)`, `disjoint_writes(out)`, `writes_all_elems(out)`)
//! - `3`: `hc_norm_4stream_2560` — 4-stream `2560`-dim fused combine + RMSNorm via
//!        `STREAM_BUF[2560]` + `WARP_SUMS[8]` + `DisjointSlice<f32, LinearTiles<10>>`
//!        (`no_oob_idx`, `no_data_race`, `uniform_barriers`)
//! - `4`: `hc_down_slab4_stage_e4m3` — 4-slab / SM-pair Bank-1 MXFP8 activation staging
//!        `SH_X_E4M3[1280]` (`20` groups x `64` u32) + `SH_XS_UE8M0[256]` (`[8][32]` u8)
//!        (`no_oob_idx`, `no_data_race`, `uniform_barriers`)
//! - `5`: `hc_down_warp0_partial_reduce` — 5-chunk `SH_RED[640]` MMA scatter + Warp-0
//!        partial reduction + SiLU activation + `SH_LO_OUT[128]`
//!        (`no_oob_idx`, `no_data_race`, `uniform_barriers`)
//! - `6`: `hc_up_stage_lo_and_collapse` — `SH_LO[320]` staging + 1-wave `wy < 6`
//!        `SH_UP_RED[96]` + 3-way SMEM sum + 4-stream collapse (`no_oob_idx`, `no_data_race`,
//!        `uniform_barriers`)
//! - `7`: `hc_collapse_4stream` — exact `2560`-elem 4-stream gated collapse
//!        `cur[i] = 0.25 * sum_{c=0..4} xn[c*2560+i] * sigmoid(gate[c*2560+i])`
//!        (`no_oob_idx(out_cur)`, `disjoint_writes(out_cur)`, `writes_all_elems(out_cur)`)
//! - `8`: `hc_inject_8slice_fold` — `[4, 10240]` x `xn[10240]` 8-slice dot product into
//!        `INJ_PART[8]` + exact `inj_part_fold8` (`no_oob_idx`, `no_data_race`, `uniform_barriers`)
//! - `9`: `hc_max_m16_half_tile_norm_down` (Wave 6) — `m_rows in 1..=16` split into
//!        `[0..min(m_rows, 8))` and `[8..m_rows)` across bounded 8-row SMEM staging
//!        `SH_XN_HALF[5120]` + `SH_WARP_OUT[128]` (`20,992 B <= 24 KiB`) + 8-accumulator BF16
//!        `hc_down` projection & SiLU into `out_lo[m_rows * 320]` + `out_row_tag[m_rows * 320]`
//!        (`no_oob_idx`, `disjoint_writes`, `no_data_race`, `uniform_barriers`)

use cuda_device::cuda_module;

pub const TRACK_NAME: &str = "hc_trunk";

/// `FLASH_NEXT` hyper-connection geometry (`crates/core/src/lib.rs:44-58`).
pub const HIDDEN: usize = 2560;
pub const HC: usize = 4;
pub const HC_DIM: usize = HC * HIDDEN; // 10,240
pub const HC_RANK: usize = 320;
pub const VERIFY_W: usize = 8;
pub const HALF_TILE_ROWS: usize = 8;
pub const BATCH_MAX_M: usize = 16; // 2 x 8 half-tiles
pub const HC_DOWN_SLAB_K: usize = 640; // 5 k128 chunks = 20 x 32 elems
pub const BLOCK_SIZE: u32 = 256;
pub const WARPS_PER_BLOCK: usize = 8;
pub const NORM_PACK: usize = HIDDEN / (BLOCK_SIZE as usize); // 10 elems/thread x 256 = 2560
pub const SLAB4_CHUNKS: usize = 5; // max k128 chunks per CTA in 4-slab hc_down
pub const SLAB4_GROUPS: usize = SLAB4_CHUNKS * 4; // 20 groups of 32 elems
pub const HC_UP_ACTIVE_WARPS: usize = 6; // 2 m16 tiles x 3 K-chunks (0..128, 128..256, 256..320)
pub const INJ_SLICES: usize = 8; // 8 x 1280 = 10,240
pub const INJ_SLICE_ELEMS: usize = HC_DIM / INJ_SLICES; // 1280

/// 100% branchless pure-IEEE `exp(x)` (`< 1 ULP` over `[-80, 80]`, ZERO `if` diamonds,
/// ZERO `mir.call`, ZERO `nvvm.scalar_math`) so Lean 4 never experiences CFG path explosion.
macro_rules! exp_f32_m {
    ($x:expr) => {{
        let __x: f32 = $x;
        let __scaled = __x * 1.4426950408889634f32;
        let __kb = (__scaled + 128.5f32) as u32;
        let __k = (__kb as i32) - 128;
        let __kf = __k as f32;
        let __r = (__x - __kf * 0.693145751953125f32) - __kf * 1.428606765330187e-6f32;
        let __p = 1.0f32
            + __r
                * (1.0f32
                    + __r
                        * (0.5f32
                            + __r
                                * (0.16666667f32
                                    + __r
                                        * (0.041666668f32
                                            + __r
                                                * (0.008333334f32 + __r * 0.0013888889f32)))));
        let __pow2k = f32::from_bits((__kb.wrapping_sub(1)) << 23);
        __p * __pow2k
    }};
}

macro_rules! sigmoid_f32_m {
    ($x:expr) => {{
        1.0f32 / (1.0f32 + exp_f32_m!(-($x)))
    }};
}

macro_rules! rsqrt_f32_m {
    ($x:expr) => {{
        let __rx: f32 = $x;
        let mut __y = f32::from_bits(0x5F37_5A86u32.wrapping_sub(__rx.to_bits() >> 1));
        let __hx = 0.5f32 * __rx;
        __y = __y * (1.5f32 - __hx * __y * __y);
        __y = __y * (1.5f32 - __hx * __y * __y);
        __y = __y * (1.5f32 - __hx * __y * __y);
        __y
    }};
}

macro_rules! bf16_to_f32_m {
    ($bits:expr) => {{
        f32::from_bits((($bits) as u32) << 16)
    }};
}

macro_rules! finite_abs_max_m {
    ($cur:expr, $v:expr) => {{
        let __a = f32::from_bits(($v).to_bits() & 0x7FFF_FFFF);
        if __a > $cur { __a } else { $cur }
    }};
}

macro_rules! ue8m0_for_e4m3_m {
    ($amax:expr) => {{
        let __am: f32 = $amax;
        if __am <= 0.0f32 {
            127u8
        } else {
            let __bits = (__am * (1.0f32 / 448.0f32)).to_bits();
            let __exp = (__bits.wrapping_add(0x007F_FFFF)) >> 23;
            if __exp < 1 {
                1u8
            } else if __exp > 254 {
                254u8
            } else {
                __exp as u8
            }
        }
    }};
}

macro_rules! f32_to_e4m3_byte_m {
    ($v:expr) => {{
        let __v: f32 = $v;
        let __clamped = if __v > 448.0f32 {
            448.0f32
        } else if __v < -448.0f32 {
            -448.0f32
        } else if __v != __v {
            0.0f32
        } else {
            __v
        };
        let __bits = __clamped.to_bits();
        let __sign = ((__bits >> 24) & 0x80) as u8;
        let __abs_bits = __bits & 0x7FFF_FFFF;
        if __abs_bits == 0 {
            __sign
        } else {
            let __exp_f32 = (__abs_bits >> 23) as i32;
            let __mant_f32 = __abs_bits & 0x007F_FFFF;
            let __exp_e4 = __exp_f32 - 127 + 7;
            if __exp_e4 >= 15 {
                let __lsb = (__mant_f32 >> 20) & 1;
                let __qr = (__mant_f32 + 0x0007_FFFFu32 + __lsb) >> 20;
                let __q = if __qr > 6 { 6 } else { __qr };
                __sign | (15u8 << 3) | (__q as u8)
            } else if __exp_e4 > 0 {
                let __lsb = (__mant_f32 >> 20) & 1;
                let __rounded = __mant_f32 + 0x0007_FFFFu32 + __lsb;
                let __carry = __rounded >> 23;
                let __m3 = (__rounded >> 20) & 7;
                let __e = (__exp_e4 as u32) + __carry;
                if __e >= 15 && __m3 >= 7 {
                    __sign | 0x7E
                } else {
                    __sign | ((__e as u8) << 3) | (__m3 as u8)
                }
            } else {
                let __shift = (1 - __exp_e4) as u32;
                if __shift >= 24 {
                    __sign
                } else {
                    let __full_m = 0x0080_0000u32 | __mant_f32;
                    let __ts = 20 + __shift;
                    if __ts >= 31 {
                        __sign
                    } else {
                        let __lsb = (__full_m >> __ts) & 1;
                        let __half = 1u32 << (__ts - 1);
                        let __qr = (__full_m + (__half - 1) + __lsb) >> __ts;
                        let __q = if __qr > 8 { 8 } else { __qr };
                        __sign | (__q as u8)
                    }
                }
            }
        }
    }};
}

macro_rules! e4m3_byte_to_f32_m {
    ($b:expr) => {{
        let __b: u8 = $b;
        let __sign = if (__b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let __exp = (__b >> 3) & 0x0F;
        let __mant = __b & 0x07;
        if __exp == 0 {
            __sign * (__mant as f32) * (1.0f32 / 512.0f32)
        } else if __exp == 15 && __mant == 7 {
            0.0f32
        } else {
            let __fe = ((__exp as u32) + 127 - 7) << 23;
            let __fm = (__mant as u32) << 20;
            __sign * f32::from_bits(__fe | __fm)
        }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;
    use cuda_device::{
        DisjointSlice, LinearTiles, LocalIndex32, SharedArray, kernel, launch_bounds,
        launch_contract, thread, verify, warp,
    };

    /// 1. `hc_embed_broadcast` (`fused_st_embed.rs`):
    /// Widens BF16 embedding row (`2560` elems) across `40 x 256 = 10,240` threads into
    /// all `4` HC residual streams `out_res[0..10240]` (proved `no_oob_idx`, `disjoint_writes`,
    /// `writes_all_elems`) and `out_cur[0..2560]` (`DisjointSlice`).
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (embed_row.len() >= 2560, out_res.len() == 10240, out_cur.len() == 2560),
    )]
    #[verify(no_oob_idx(out_res), disjoint_writes(out_res), writes_all_elems(out_res))]
    #[kernel]
    pub fn hc_embed_broadcast(
        embed_row: &[u16],
        mut out_cur: DisjointSlice<f32>,
        out_res: &mut [f32],
    ) {
        let tidx = thread::index_1d();
        let idx = tidx.get();
        if idx < out_res.len() {
            let rem = idx % HIDDEN;
            let v = if rem < embed_row.len() {
                bf16_to_f32_m!(embed_row[rem])
            } else {
                0.0f32
            };
            out_res[idx] = v;
            if let Some(slot) = out_cur.get_mut(tidx) {
                *slot = v;
            }
        }
    }

    /// 2. `hc_combine_4stream` (`fused_st_combine_mega.rs`):
    /// Exact 4-stream hyper-connection residual combine across `4 * 2560 = 10,240` elements:
    /// `out[i] = residual[i] + block_out[i % 2560] * (2.0 * sigmoid(inject[i / 2560] * 0.25))`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            residual.len() >= out.len(),
            block_out.len() >= 2560,
            inject.len() >= 4,
            out.len() <= 10240,
        ),
    )]
    #[verify(no_oob_idx(residual, out), disjoint_writes(out), writes_all_elems(out))]
    #[kernel]
    pub fn hc_combine_4stream(
        residual: &[f32],
        block_out: &[f32],
        inject: &[f32],
        out: &mut [f32],
    ) {
        let idx = thread::index_1d().get();
        if idx < out.len() {
            let c = idx / HIDDEN;
            let rem = idx - c * HIDDEN;
            let inj_val = if c < inject.len() { inject[c] } else { 0.0f32 };
            let bo_val = if rem < block_out.len() {
                block_out[rem]
            } else {
                0.0f32
            };
            let w = 2.0f32 * sigmoid_f32_m!(inj_val * 0.25f32);
            out[idx] = residual[idx] + bo_val * w;
        }
    }

    /// 3. `hc_norm_4stream_2560` (`fused_st_hc_norm.rs`):
    /// Exact 4-CTA x 256-thread (`GRID = (4, 1, 1)`, 1 CTA per HC stream `c in 0..4`)
    /// fused `combine + 2560-dim RMSNorm` staging all `2560` combined values in
    /// `STREAM_BUF[2560]` (`256` threads x `10` packed slots = `10 KiB`) + 8-warp reduction
    /// in `WARP_SUMS[8]`, writing all `10,240` normalized outputs via `LinearTiles<10>`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            residual.len() >= 10240,
            block_out.len() >= 2560,
            inject.len() >= 4,
            norm_w.len() >= 10240,
            out_xn.len() >= 10240,
        ),
    )]
    #[verify(
        no_oob_idx(STREAM_BUF, WARP_SUMS),
        no_data_race(STREAM_BUF, WARP_SUMS),
        uniform_barriers
    )]
    pub fn hc_norm_4stream_2560(
        residual: &[f32],
        block_out: &[f32],
        inject: &[f32],
        norm_w: &[f32],
        eps: f32,
        fold_combine: u32,
        mut out_xn: DisjointSlice<f32, LinearTiles<10>>,
    ) {
        static mut STREAM_BUF: SharedArray<f32, 2560> = SharedArray::UNINIT;
        static mut WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;

        let idx32 = thread::index_1d_u32(lc);
        let stream_c = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let warp_id = tid / 32;

        let cw = if fold_combine != 0 && stream_c < inject.len() {
            2.0f32 * sigmoid_f32_m!(inject[stream_c] * 0.25f32)
        } else {
            0.0f32
        };

        // Phase 0: bank-conflict-free stride-256 staging `STREAM_BUF[k * 256 + tid]` + 8-warp sum_sq.
        let mut local_sq = 0.0f32;
        let mut k = 0usize;
        while k < NORM_PACK {
            let slot = tid * NORM_PACK + k;
            let g_idx = stream_c * HIDDEN + slot;
            let r_val = if g_idx < residual.len() {
                residual[g_idx]
            } else {
                0.0f32
            };
            let m_val = if fold_combine != 0 {
                let b_val = if slot < block_out.len() {
                    block_out[slot]
                } else {
                    0.0f32
                };
                r_val + b_val * cw
            } else {
                r_val
            };
            STREAM_BUF[k * 256 + tid] = m_val;
            local_sq += m_val * m_val;
            k += 1;
        }

        let warp_sq = warp::reduce_sum_f32(local_sq);
        if lane == 0 {
            WARP_SUMS[warp_id] = warp_sq;
        }

        thread::sync_threads();

        // Phase 1: sum `WARP_SUMS[0..8]`, read `STREAM_BUF[k2 * 256 + tid]`, write `LinearTiles<10>`.
        let mut tot = 0.0f32;
        let mut w = 0usize;
        while w < WARPS_PER_BLOCK {
            tot += WARP_SUMS[w];
            w += 1;
        }
        let scale = rsqrt_f32_m!(tot / 2560.0f32 + eps);

        if let Some(mut tile) = out_xn.tile_thread32(idx32) {
            let mut k2 = 0usize;
            while k2 < NORM_PACK {
                let slot = tid * NORM_PACK + k2;
                let g_idx = stream_c * HIDDEN + slot;
                let m_val = STREAM_BUF[k2 * 256 + tid];
                let nw = if g_idx < norm_w.len() {
                    norm_w[g_idx]
                } else {
                    0.0f32
                };
                let y_val = m_val * scale * (nw + 1.0f32);
                if let Some(li) = LocalIndex32::<10>::new(k2 as u32) {
                    tile.at(li).write(y_val);
                }
                k2 += 1;
            }
        }
    }

    /// 4. `hc_down_slab4_stage_e4m3` (`fused_st_hc_down.rs` / `fused_st_hc_norm.rs`):
    /// Exact 4-slab / SM-pair Bank-1 MXFP8 activation staging (`5` `k128` chunks = `20`
    /// groups of `32` elements x `8` verify rows = `5,120 B` E4M3 + `256 B` UE8M0).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (x_in.len() >= 5120, out.len() >= 256),
    )]
    #[verify(
        no_oob_idx(SH_X_E4M3, SH_XS_UE8M0),
        no_data_race(SH_X_E4M3, SH_XS_UE8M0),
        uniform_barriers
    )]
    pub fn hc_down_slab4_stage_e4m3(x_in: &[f32], mut out: DisjointSlice<f32>) {
        static mut SH_X_E4M3: SharedArray<u8, 5120> = SharedArray::UNINIT;
        static mut SH_XS_UE8M0: SharedArray<u8, 256> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let tid = thread::threadIdx_x() as usize;
        let wy = tid / 32; // 0..8
        let lane = tid % 32; // 0..32
        let tok = lane / 4; // 0..8
        let q = lane % 4; // 0..4

        // Phase 0: 3-pass cooperative 256-thread quantization covering all 20 groups (`5` k128 chunks).
        // `SH_X_E4M3` stores half-0 bytes at `[0..2560]` and half-1 bytes at `[2560..5120]`
        // (`(g * 32 + lane) * 4 + e == (step * 256 + tid) * 4 + e`).
        // `SH_XS_UE8M0` stores group scales at `g * 8 + tok == step * 64 + (tid / 4)`.
        let mut step = 0usize;
        while step < 3 {
            if step < 2 || tid < 128 {
                let g = step * 8 + wy;
                let base_el = tok * 640 + g * 32 + q * 4;
                let mut amax = 0.0f32;
                let mut k8 = 0usize;
                while k8 < 8 {
                    let off = if k8 < 4 { k8 } else { 12 + k8 };
                    let p = base_el + off;
                    if p < x_in.len() {
                        amax = finite_abs_max_m!(amax, x_in[p]);
                    }
                    k8 += 1;
                }
                let s1 = warp::shuffle_xor_f32(amax, 1);
                if s1 > amax {
                    amax = s1;
                }
                let s2 = warp::shuffle_xor_f32(amax, 2);
                if s2 > amax {
                    amax = s2;
                }
                let sb = ue8m0_for_e4m3_m!(amax);
                let qsc = f32::from_bits(((254u32).wrapping_sub(sb as u32)) << 23);

                let x_byte_base = (step * 256 + tid) * 4;
                let mut e = 0usize;
                while e < 4 {
                    let p0 = base_el + e;
                    let xv0 = if p0 < x_in.len() { x_in[p0] } else { 0.0f32 };
                    SH_X_E4M3[x_byte_base + e] = f32_to_e4m3_byte_m!(xv0 * qsc);
                    let p1 = base_el + 16 + e;
                    let xv1 = if p1 < x_in.len() { x_in[p1] } else { 0.0f32 };
                    SH_X_E4M3[2560 + x_byte_base + e] = f32_to_e4m3_byte_m!(xv1 * qsc);
                    e += 1;
                }
                if tid % 4 == 0 {
                    SH_XS_UE8M0[step * 64 + (tid / 4)] = sb;
                }
            }
            step += 1;
        }

        thread::sync_threads();

        // Phase 1: `wy < 5` consumer warps (`tid < 160`) read exact `k128` (4-group) B-fragments & scales.
        let mut deq_sum = 0.0f32;
        if wy < SLAB4_CHUNKS {
            let chunk_u32 = if wy == 0 {
                0usize
            } else if wy == 1 {
                128usize
            } else if wy == 2 {
                256usize
            } else if wy == 3 {
                384usize
            } else {
                512usize
            };
            let chunk_sc = if wy == 0 {
                0usize
            } else if wy == 1 {
                32usize
            } else if wy == 2 {
                64usize
            } else if wy == 3 {
                96usize
            } else {
                128usize
            };
            let mut j = 0usize;
            while j < 4 {
                let sc = f32::from_bits((SH_XS_UE8M0[chunk_sc + j * 8 + tok] as u32) << 23);
                let byte_base = (chunk_u32 + j * 32 + lane) * 4;
                let mut e = 0usize;
                while e < 4 {
                    let b0 = SH_X_E4M3[byte_base + e];
                    let b1 = SH_X_E4M3[2560 + byte_base + e];
                    deq_sum += e4m3_byte_to_f32_m!(b0) * sc + e4m3_byte_to_f32_m!(b1) * sc;
                    e += 1;
                }
                j += 1;
            }
        }

        if let Some(slot) = out.get_mut(idx) {
            *slot = deq_sum;
        }
    }

    /// 5. `hc_down_warp0_partial_reduce` (`fused_st_hc_down.rs`):
    /// 3-phase verified `hc_down` partial scatter (`SH_RED[5 * 128 = 640]`), Warp-0 5-chunk
    /// reduction + SiLU into `SH_LO_OUT[128]`, and coalesced 128-thread write-out.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (chunk_partials.len() >= 640, out_lo.len() >= 256),
    )]
    #[verify(
        no_oob_idx(SH_RED, SH_LO_OUT),
        no_data_race(SH_RED, SH_LO_OUT),
        uniform_barriers
    )]
    pub fn hc_down_warp0_partial_reduce(
        chunk_partials: &[f32],
        scale: f32,
        mut out_lo: DisjointSlice<f32>,
    ) {
        static mut SH_RED: SharedArray<f32, 640> = SharedArray::UNINIT;
        static mut SH_LO_OUT: SharedArray<f32, 128> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let bx = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;

        // Phase 0: 5 active warps (`tid < 160`) scatter their 4 MMA accumulators `(d0, d2, d1, d3)`
        // into packed `SH_RED[tid * 4 + e]` (`e in 0..4`, 160 * 4 = 640).
        if tid < 160 {
            let wy = tid / 32; // 0..5
            let lane = tid % 32; // 0..32
            let rr = lane / 4; // 0..8
            let q = lane % 4; // 0..4
            let g_chunk = bx * 640 + wy * 128;
            let mut e = 0usize;
            while e < 4 {
                let tok = q * 2 + (e / 2);
                let r_loc = rr + (e % 2) * 8;
                let g_idx = g_chunk + tok * 16 + r_loc;
                let v = if g_idx < chunk_partials.len() {
                    chunk_partials[g_idx]
                } else {
                    0.0f32
                };
                SH_RED[tid * 4 + e] = v;
                e += 1;
            }
        }

        thread::sync_threads();

        // Phase 1: Warp 0 (`tid < 32`) sums all 5 chunks for its MMA lane `tid` across `e in 0..4`,
        // applies `scale` + SiLU, and scatters to `(tok, r_loc)` = `q*32 + e*8 + rr` in `SH_LO_OUT`.
        if tid < 32 {
            let rr = tid / 4; // 0..8
            let q = tid % 4; // 0..4
            let lo_base = if q == 0 {
                0usize
            } else if q == 1 {
                32usize
            } else if q == 2 {
                64usize
            } else {
                96usize
            };
            let mut e = 0usize;
            while e < 4 {
                let mut sum = 0.0f32;
                let mut c = 0usize;
                while c < SLAB4_CHUNKS {
                    sum += SH_RED[c * 128 + tid * 4 + e];
                    c += 1;
                }
                let v = sum * scale;
                SH_LO_OUT[lo_base + e * 8 + rr] = v * sigmoid_f32_m!(v);
                e += 1;
            }
        }

        thread::sync_threads();

        let out_val = if tid < 128 { SH_LO_OUT[tid] } else { 0.0f32 };
        if let Some(slot) = out_lo.get_mut(idx) {
            *slot = out_val;
        }
    }

    /// 6. `hc_up_stage_lo_and_collapse` (`fused_st_hc_up.rs`):
    /// Exact 1-wave `wy < 6` (`2` stream-pair tiles x `3` K-chunks `0..128, 128..256, 256..320`)
    /// `hc_up` + 3-way SMEM sum + 4-stream collapse (`cur[i] = 0.25 * sum_{sub=0..4} xn * sigmoid(gate)`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            lo_in.len() >= 320,
            up_w.len() >= 327680,
            xn_in.len() >= 10240,
            out_cur.len() >= 256,
        ),
    )]
    #[verify(
        no_oob_idx(SH_LO, SH_UP_RED),
        no_data_race(SH_LO, SH_UP_RED),
        uniform_barriers
    )]
    pub fn hc_up_stage_lo_and_collapse(
        lo_in: &[f32],
        up_w: &[f32],
        xn_in: &[f32],
        mut out_cur: DisjointSlice<f32>,
    ) {
        static mut SH_LO: SharedArray<f32, 320> = SharedArray::UNINIT;
        static mut SH_UP_RED: SharedArray<f32, 96> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let bx = thread::blockIdx_x() as usize; // 0..320 (each CTA owns 8 cols -> 320 * 8 = 2560)
        let tid = thread::threadIdx_x() as usize;
        let wy = tid / 32; // 0..8
        let lane = tid % 32; // 0..32

        SH_LO[tid] = if tid < lo_in.len() { lo_in[tid] } else { 0.0f32 };
        if tid < 64 {
            let hi = 256 + tid;
            SH_LO[hi] = if hi < lo_in.len() { lo_in[hi] } else { 0.0f32 };
        }

        thread::sync_threads();

        if wy < HC_UP_ACTIVE_WARPS {
            let tile = wy / 3; // 0 or 1
            let c_k = wy % 3; // 0, 1, or 2
            let r = lane / 2; // 0..16
            let h = tid % 2; // 0 or 1 (identically `lane % 2`)
            let sub = tile * 2 + (r / 8);
            let col = bx * 8 + (r % 8);
            let w_row = (sub * HIDDEN + col) * HC_RANK;
            let mut acc = 0.0f32;
            if c_k == 0 {
                let k_base = h * 64;
                let mut j = 0usize;
                while j < 64 {
                    let kk = k_base + j;
                    let lv = SH_LO[kk];
                    let wv = if w_row + kk < up_w.len() {
                        up_w[w_row + kk]
                    } else {
                        0.0f32
                    };
                    acc += wv * lv;
                    j += 1;
                }
            } else if c_k == 1 {
                let k_base = 128 + h * 64;
                let mut j = 0usize;
                while j < 64 {
                    let kk = k_base + j;
                    let lv = SH_LO[kk];
                    let wv = if w_row + kk < up_w.len() {
                        up_w[w_row + kk]
                    } else {
                        0.0f32
                    };
                    acc += wv * lv;
                    j += 1;
                }
            } else {
                let k_base = 256 + h * 32;
                let mut j = 0usize;
                while j < 32 {
                    let kk = k_base + j;
                    let lv = SH_LO[kk];
                    let wv = if w_row + kk < up_w.len() {
                        up_w[w_row + kk]
                    } else {
                        0.0f32
                    };
                    acc += wv * lv;
                    j += 1;
                }
            }
            acc += warp::shuffle_xor_f32(acc, 1);
            if h == 0 {
                SH_UP_RED[wy * 16 + r] = acc;
            }
        }

        thread::sync_threads();

        let mut collapsed = 0.0f32;
        if tid < 32 {
            let sub = tid / 8; // 0..4
            let item = tid % 8; // 0..8
            let base_r = if tid < 16 { tid } else { tid + 32 }; // tile_e * 48 + r_in_t
            let row_sum = SH_UP_RED[base_r] + SH_UP_RED[base_r + 16] + SH_UP_RED[base_r + 32];
            let col = bx * 8 + item;
            let xn_idx = sub * HIDDEN + col;
            let xn_val = if xn_idx < xn_in.len() {
                xn_in[xn_idx]
            } else {
                0.0f32
            };
            let mut p = xn_val * sigmoid_f32_m!(row_sum);
            p += warp::shuffle_xor_f32(p, 16);
            p += warp::shuffle_xor_f32(p, 8);
            collapsed = p * 0.25f32;
        }
        if tid < 8 {
            if let Some(slot) = out_cur.get_mut(idx) {
                *slot = collapsed;
            }
        }
    }

    /// 7. `hc_collapse_4stream` (`fused_st_hc_up.rs` / `fused_st_collapse.rs`):
    /// Exact `2,560`-element 4-stream gated collapse across `10 x 256 = 2,560` threads:
    /// `out_cur[i] = 0.25 * sum_{c=0..4} xn[c * 2560 + i] * sigmoid(gate[c * 2560 + i])`.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (xn.len() >= 10240, gate.len() >= 10240, out_cur.len() == 2560),
    )]
    #[verify(no_oob_idx(out_cur), disjoint_writes(out_cur), writes_all_elems(out_cur))]
    #[kernel]
    pub fn hc_collapse_4stream(xn: &[f32], gate: &[f32], out_cur: &mut [f32]) {
        let idx = thread::index_1d().get();
        if idx < out_cur.len() {
            let val = if idx < HIDDEN && 3 * HIDDEN + idx < xn.len() && 3 * HIDDEN + idx < gate.len() {
                let s0 = xn[idx] * sigmoid_f32_m!(gate[idx]);
                let s1 = xn[HIDDEN + idx] * sigmoid_f32_m!(gate[HIDDEN + idx]);
                let s2 = xn[2 * HIDDEN + idx] * sigmoid_f32_m!(gate[2 * HIDDEN + idx]);
                let s3 = xn[3 * HIDDEN + idx] * sigmoid_f32_m!(gate[3 * HIDDEN + idx]);
                (s0 + s1 + s2 + s3) * 0.25f32
            } else {
                0.0f32
            };
            out_cur[idx] = val;
        }
    }

    /// 8. `hc_inject_8slice_fold` (`fused_st_hc_up.rs`):
    /// Exact 4-CTA (`GRID = (4, 1, 1)`, 1 CTA per inject row `r in 0..4`) x 8-warp
    /// (`8` slices of `1,280 = 40 * 32` floats covering all `10,240` elements) dot product
    /// into `INJ_PART[8]` + exact `inj_part_fold8` sequential sum -> `out_inject`.
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (inject_w.len() >= 40960, xn.len() >= 10240, out_inject.len() >= 1024),
    )]
    #[verify(no_oob_idx(INJ_PART), no_data_race(INJ_PART), uniform_barriers)]
    pub fn hc_inject_8slice_fold(
        inject_w: &[u16],
        xn: &[f32],
        mut out_inject: DisjointSlice<f32>,
    ) {
        static mut INJ_PART: SharedArray<f32, 8> = SharedArray::UNINIT;

        let _ = lc;
        let idx = thread::index_1d();
        let r = thread::blockIdx_x() as usize; // 0..4
        let tid = thread::threadIdx_x() as usize;
        let sl = tid / 32; // 0..8
        let lane = tid % 32; // 0..32

        let slice_base = sl * INJ_SLICE_ELEMS;
        let row_base = r * HC_DIM;
        let mut acc = 0.0f32;
        let mut step = 0usize;
        while step < 40 {
            let k = slice_base + step * 32 + lane;
            let wv = if row_base + k < inject_w.len() {
                bf16_to_f32_m!(inject_w[row_base + k])
            } else {
                0.0f32
            };
            let xv = if k < xn.len() { xn[k] } else { 0.0f32 };
            acc += wv * xv;
            step += 1;
        }
        let slice_sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            INJ_PART[sl] = slice_sum;
        }

        thread::sync_threads();

        let mut total = 0.0f32;
        let mut s = 0usize;
        while s < INJ_SLICES {
            total += INJ_PART[s];
            s += 1;
        }
        if let Some(slot) = out_inject.get_mut(idx) {
            *slot = total;
        }
    }

    /// 9. `hc_max_m16_half_tile_norm_down` (Wave 6 — `fused_st_hc_norm.rs` + `fused_st_hc_down.rs`):
    /// Proves that splitting `m_rows in 1..=16` into two strictly disjoint 8-row half-tiles
    /// `[0..min(m_rows, 8))` (Half-Tile 0) and `[8..m_rows)` (Half-Tile 1) across a SINGLE bounded
    /// 8-row shared SMEM staging arena (`SH_XN_HALF[8 * 640 = 5120]` + `SH_WARP_OUT[8 * 16 = 128]` =
    /// `20,992 B <= 24 KiB`) and at most 8 live scalar accumulators per pass gives bijective,
    /// race-free, trap-free RMSNorm + BF16 `hc_down` + SiLU coverage of all `m_rows` across all
    /// `HC_RANK = 320` (`40` CTAs x `8` warps) output rank rows (`out[r_out * 16 + tok]`).
    #[kernel(launch_context = lc)]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (256, 1, 1),
        requires = (
            x_in.len() >= 10240,
            norm_w.len() >= 640,
            down_w.len() >= 204800,
            out_lo.len() >= 5120,
            out_row_tag.len() >= 5120,
        ),
    )]
    #[verify(
        no_oob_idx(x_in, norm_w, down_w, out_lo, out_row_tag, SH_XN_HALF, SH_WARP_OUT),
        disjoint_writes(out_lo, out_row_tag),
        no_data_race(SH_XN_HALF, SH_WARP_OUT),
        uniform_barriers
    )]
    pub fn hc_max_m16_half_tile_norm_down(
        x_in: &[f32],
        norm_w: &[f32],
        down_w: &[u16],
        eps: f32,
        down_scale: f32,
        m_rows: u32,
        out_lo: &mut [f32],
        out_row_tag: &mut [u32],
    ) {
        static mut SH_XN_HALF: SharedArray<f32, 5120> = SharedArray::UNINIT;
        static mut SH_WARP_OUT: SharedArray<f32, 128> = SharedArray::UNINIT;

        let _ = lc;
        let bx = thread::blockIdx_x() as usize; // 0..40 -> r_out = bx * 8 + warp_i in 0..320
        let tid = thread::threadIdx_x() as usize;
        let warp_i = tid / 32; // 0..8
        let lane = tid % 32; // 0..32
        let r_out = bx * 8 + warp_i;
        let w_base = r_out * HC_DOWN_SLAB_K;
        let m_lim = m_rows as usize;

        // ---- Interval 0: Stage Half-Tile 0 (`[0..min(m, 8))`) into `SH_XN_HALF[5120]` ----
        let mut k0 = 0usize;
        while k0 < 20 {
            let q = tid + k0 * 256;
            let t = q / 640;
            SH_XN_HALF[q] = if t < m_lim && q < x_in.len() {
                x_in[q]
            } else {
                0.0f32
            };
            k0 += 1;
        }
        thread::sync_threads();

        // ---- Interval 1: Fused Half-Tile 0 RMSNorm + BF16 `hc_down` (`8` accs) -> `SH_WARP_OUT[w*16 + 0..8]` ----
        let mut sq0 = 0.0f32;
        let mut sq1 = 0.0f32;
        let mut sq2 = 0.0f32;
        let mut sq3 = 0.0f32;
        let mut sq4 = 0.0f32;
        let mut sq5 = 0.0f32;
        let mut sq6 = 0.0f32;
        let mut sq7 = 0.0f32;
        let mut kr0 = 0usize;
        while kr0 < 20 {
            let col = kr0 * 32 + lane;
            let v0 = SH_XN_HALF[col];
            let v1 = SH_XN_HALF[640 + col];
            let v2 = SH_XN_HALF[1280 + col];
            let v3 = SH_XN_HALF[1920 + col];
            let v4 = SH_XN_HALF[2560 + col];
            let v5 = SH_XN_HALF[3200 + col];
            let v6 = SH_XN_HALF[3840 + col];
            let v7 = SH_XN_HALF[4480 + col];
            sq0 += v0 * v0;
            sq1 += v1 * v1;
            sq2 += v2 * v2;
            sq3 += v3 * v3;
            sq4 += v4 * v4;
            sq5 += v5 * v5;
            sq6 += v6 * v6;
            sq7 += v7 * v7;
            kr0 += 1;
        }
        let sc0 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq0) / 640.0f32 + eps), 0);
        let sc1 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq1) / 640.0f32 + eps), 0);
        let sc2 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq2) / 640.0f32 + eps), 0);
        let sc3 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq3) / 640.0f32 + eps), 0);
        let sc4 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq4) / 640.0f32 + eps), 0);
        let sc5 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq5) / 640.0f32 + eps), 0);
        let sc6 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq6) / 640.0f32 + eps), 0);
        let sc7 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(sq7) / 640.0f32 + eps), 0);

        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;
        let mut kd0 = 0usize;
        while kd0 < 20 {
            let col = kd0 * 32 + lane;
            let wi = w_base + col;
            let wv = if wi < down_w.len() {
                bf16_to_f32_m!(down_w[wi])
            } else {
                0.0f32
            };
            let nw = if col < norm_w.len() {
                norm_w[col] + 1.0f32
            } else {
                0.0f32
            };
            let wn = wv * nw;
            a0 += wn * SH_XN_HALF[col];
            a1 += wn * SH_XN_HALF[640 + col];
            a2 += wn * SH_XN_HALF[1280 + col];
            a3 += wn * SH_XN_HALF[1920 + col];
            a4 += wn * SH_XN_HALF[2560 + col];
            a5 += wn * SH_XN_HALF[3200 + col];
            a6 += wn * SH_XN_HALF[3840 + col];
            a7 += wn * SH_XN_HALF[4480 + col];
            kd0 += 1;
        }
        let s0 = warp::reduce_sum_f32(a0) * sc0 * down_scale;
        let s1 = warp::reduce_sum_f32(a1) * sc1 * down_scale;
        let s2 = warp::reduce_sum_f32(a2) * sc2 * down_scale;
        let s3 = warp::reduce_sum_f32(a3) * sc3 * down_scale;
        let s4 = warp::reduce_sum_f32(a4) * sc4 * down_scale;
        let s5 = warp::reduce_sum_f32(a5) * sc5 * down_scale;
        let s6 = warp::reduce_sum_f32(a6) * sc6 * down_scale;
        let s7 = warp::reduce_sum_f32(a7) * sc7 * down_scale;
        if lane == 0 {
            let ob = warp_i * 16;
            SH_WARP_OUT[ob] = s0;
            SH_WARP_OUT[ob + 1] = s1;
            SH_WARP_OUT[ob + 2] = s2;
            SH_WARP_OUT[ob + 3] = s3;
            SH_WARP_OUT[ob + 4] = s4;
            SH_WARP_OUT[ob + 5] = s5;
            SH_WARP_OUT[ob + 6] = s6;
            SH_WARP_OUT[ob + 7] = s7;
        }
        thread::sync_threads();

        // ---- Interval 2: Stage Half-Tile 1 (`[8..min(m, 16))`) into the SAME `SH_XN_HALF[5120]` ----
        let mut k1 = 0usize;
        while k1 < 20 {
            let q = tid + k1 * 256;
            let t = q / 640;
            let xi = 5120 + q;
            SH_XN_HALF[q] = if 8 + t < m_lim && xi < x_in.len() {
                x_in[xi]
            } else {
                0.0f32
            };
            k1 += 1;
        }
        thread::sync_threads();

        // ---- Interval 3: Fused Half-Tile 1 RMSNorm + BF16 `hc_down` (`8` fresh accs) -> `SH_WARP_OUT[w*16 + 8..16]` ----
        let mut hq0 = 0.0f32;
        let mut hq1 = 0.0f32;
        let mut hq2 = 0.0f32;
        let mut hq3 = 0.0f32;
        let mut hq4 = 0.0f32;
        let mut hq5 = 0.0f32;
        let mut hq6 = 0.0f32;
        let mut hq7 = 0.0f32;
        let mut kr1 = 0usize;
        while kr1 < 20 {
            let col = kr1 * 32 + lane;
            let v0 = SH_XN_HALF[col];
            let v1 = SH_XN_HALF[640 + col];
            let v2 = SH_XN_HALF[1280 + col];
            let v3 = SH_XN_HALF[1920 + col];
            let v4 = SH_XN_HALF[2560 + col];
            let v5 = SH_XN_HALF[3200 + col];
            let v6 = SH_XN_HALF[3840 + col];
            let v7 = SH_XN_HALF[4480 + col];
            hq0 += v0 * v0;
            hq1 += v1 * v1;
            hq2 += v2 * v2;
            hq3 += v3 * v3;
            hq4 += v4 * v4;
            hq5 += v5 * v5;
            hq6 += v6 * v6;
            hq7 += v7 * v7;
            kr1 += 1;
        }
        let hc0 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq0) / 640.0f32 + eps), 0);
        let hc1 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq1) / 640.0f32 + eps), 0);
        let hc2 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq2) / 640.0f32 + eps), 0);
        let hc3 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq3) / 640.0f32 + eps), 0);
        let hc4 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq4) / 640.0f32 + eps), 0);
        let hc5 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq5) / 640.0f32 + eps), 0);
        let hc6 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq6) / 640.0f32 + eps), 0);
        let hc7 = warp::shuffle_f32(rsqrt_f32_m!(warp::reduce_sum_f32(hq7) / 640.0f32 + eps), 0);

        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        let mut b4 = 0.0f32;
        let mut b5 = 0.0f32;
        let mut b6 = 0.0f32;
        let mut b7 = 0.0f32;
        let mut kd1 = 0usize;
        while kd1 < 20 {
            let col = kd1 * 32 + lane;
            let wi = w_base + col;
            let wv = if wi < down_w.len() {
                bf16_to_f32_m!(down_w[wi])
            } else {
                0.0f32
            };
            let nw = if col < norm_w.len() {
                norm_w[col] + 1.0f32
            } else {
                0.0f32
            };
            let wn = wv * nw;
            b0 += wn * SH_XN_HALF[col];
            b1 += wn * SH_XN_HALF[640 + col];
            b2 += wn * SH_XN_HALF[1280 + col];
            b3 += wn * SH_XN_HALF[1920 + col];
            b4 += wn * SH_XN_HALF[2560 + col];
            b5 += wn * SH_XN_HALF[3200 + col];
            b6 += wn * SH_XN_HALF[3840 + col];
            b7 += wn * SH_XN_HALF[4480 + col];
            kd1 += 1;
        }
        let h0 = warp::reduce_sum_f32(b0) * hc0 * down_scale;
        let h1 = warp::reduce_sum_f32(b1) * hc1 * down_scale;
        let h2 = warp::reduce_sum_f32(b2) * hc2 * down_scale;
        let h3 = warp::reduce_sum_f32(b3) * hc3 * down_scale;
        let h4 = warp::reduce_sum_f32(b4) * hc4 * down_scale;
        let h5 = warp::reduce_sum_f32(b5) * hc5 * down_scale;
        let h6 = warp::reduce_sum_f32(b6) * hc6 * down_scale;
        let h7 = warp::reduce_sum_f32(b7) * hc7 * down_scale;
        if lane == 0 {
            let ob = warp_i * 16;
            SH_WARP_OUT[ob + 8] = h0;
            SH_WARP_OUT[ob + 9] = h1;
            SH_WARP_OUT[ob + 10] = h2;
            SH_WARP_OUT[ob + 11] = h3;
            SH_WARP_OUT[ob + 12] = h4;
            SH_WARP_OUT[ob + 13] = h5;
            SH_WARP_OUT[ob + 14] = h6;
            SH_WARP_OUT[ob + 15] = h7;
        }
        thread::sync_threads();

        // ---- Interval 4: Bijective per-rank SiLU write-out `out[r_out * 16 + t]` (tag 1=lo8, 2=hi8) ----
        if lane == 0 && bx < 40 {
            let base_o = r_out * 16;
            let ob = warp_i * 16;
            let mut t = 0usize;
            while t < 16 {
                let dst = base_o + t;
                if t < m_lim && dst < out_lo.len() && dst < out_row_tag.len() {
                    let v = SH_WARP_OUT[ob + t];
                    out_lo[dst] = v * sigmoid_f32_m!(v);
                    out_row_tag[dst] = 1u32 + ((t >= 8) as u32);
                }
                t += 1;
            }
        }
    }
}
