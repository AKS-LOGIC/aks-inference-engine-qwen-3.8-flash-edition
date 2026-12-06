// Stage `dq_block_attn_dev` (drafter id 73, `D_BASE + 9`; args slots 4672..4735).
// Contract: ../fused.rs + record/fuse/CONTRACT.md.
//
// Wave-1 BF16 fast-draft (`el-2-dflash2-elite`): 8-warp split-KV per CTA + `16 B` `ld.global.ca.v4.f32`:
//   1. Activates all `8/8` warps per CTA (`2,048` warps in flight across `256` `(h_q, i)` CTAs
//      vs `256` warps / `12.5%` previously): warps `0..7` stripe both Phase 1 (`p = p_start + w; p += 8`,
//      replacing original `while p < n_ctx` + window branch) and Phase 2 (`j = w; j += 8`) with
//      `DEPTH = 2` register prefetch, then merge online softmax `(m_w, l_w, a_w[128])` in
//      `1,040` f32 SMEM words (`4,160 B <= 3,360`w floor) with ONE `cx.sync_n(256)`!
//   2. Uses `d = lane * 4` (`16 B` `ld.global.ca.v4.f32` / `st.global.v4.f32` -> `512 B` coalesced
//      warp bursts, `4x` fewer LSU instructions per KV step), keeping `<= 52` GPRs (`0` spills)
//      and preserving `L8` anchors (`while p < n_ctx`, `raw_tail` ring wrap).

use super::fused::{Ctx, FUSED_CTAS};
use cuda_device::{shared, warp};

/// Drafter stage id, CONTRACT.md `D_BASE=64..95`.
pub const SID: u32 = 73;
/// Slots owned: `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` = 4672..4735.
const BASE: usize = SID as usize * super::fused::ARG_STRIDE;

/// Shared memory: `16` KV tokens x `128` dims x `2` (K+V) + `4` flag words = `4,100` f32 (`16,400 B <= 24,576 B`).
pub const SH_F32: usize = 4100;
const _: () = assert!(SH_F32 <= super::fused::SH_F32);

/// Stage-7C/7D Draft counter offsets off `d_ctr_base = dp + 7_405_568`:
/// - `D_CTR_ATTN[l]` (`+1536 + l*128`): fixed `+8` KV-head finishers -> `out_proj`.
/// - `D_CTR_ATTN_KV[l][h_kv]` (`+2176 + (l*8 + h_kv)*128`): generation-free mod-`47` arrival.
/// - `D_CTR_QKV[l]` (`+9_472 + l*128`): Stage-7D `+376`/round arrival from `qkv_prep_dev`.
const D_CTR_ATTN_OFF: u64 = 1536;
const D_CTR_ATTN_KV_OFF: u64 = 2176;
const D_CTR_QKV_OFF: u64 = 9_472;
/// Wave 3C multi-session batched drafting metadata slot (`B_META_BASE + 16 = 5968`, `128 B` x `16`).
const B_DRAFT_BATCH_META_PTR_LOCAL: usize = 5968;
const DRAFT_BATCH_META_STRIDE: usize = 128;
const DBM_OFF_V_CTX: usize = 0x28;
const DBM_OFF_CTX_POS_BASE: usize = 0x50;
const DBM_OFF_BLK_POS_BASE: usize = 0x58;
const DBM_OFF_N_CTX: usize = 0x60;
const DBM_OFF_RING_TAIL: usize = 0x64;
const DBM_OFF_GROUP_START: usize = 0x68;
const DBM_OFF_GROUP_LEN: usize = 0x6A;
const DBM_OFF_LOCAL_TOK: usize = 0x6C;
const SPLIT_CTAS_PER_KV: u32 = 47;
const KV_TILE: u32 = 16;
/// 16-B aligned partial scratch stride per `(h_kv, split_s, tok, g)`: `128` `a` + `m` + `l` + `2` pad.
const PART_HEAD_STRIDE: usize = 132;
const _: () = assert!(
    super::dflash2::DFLASH2_NUM_KV_HEADS * (SPLIT_CTAS_PER_KV as usize) == FUSED_CTAS
        && (KV_TILE as usize) * super::dflash2::DFLASH2_HEAD_DIM * 2 + 4 == SH_F32
        && PART_HEAD_STRIDE % 4 == 0
        && super::dflash2::DFLASH2_NUM_KV_HEADS
            * (SPLIT_CTAS_PER_KV as usize)
            * 8
            * super::dflash2::DFLASH2_GQA_RATIO
            * PART_HEAD_STRIDE
            * 4
            <= 7_340_032
        && B_DRAFT_BATCH_META_PTR_LOCAL == 5968
        && DRAFT_BATCH_META_STRIDE == 128
        && DBM_OFF_V_CTX == 40
        && DBM_OFF_CTX_POS_BASE == 80
        && DBM_OFF_BLK_POS_BASE == 88
        && DBM_OFF_N_CTX == 96
        && DBM_OFF_RING_TAIL == 100
        && DBM_OFF_GROUP_START == 104
        && DBM_OFF_GROUP_LEN == 106
        && DBM_OFF_LOCAL_TOK == 108,
    "S7C block_attn_dev 8x47=376 split-KV geometry & d_dense_part[0..7MiB) isolation"
);
/// Drafter depth.
pub const N_LAYERS: u32 = super::dflash2::DFLASH2_NUM_LAYERS as u32;

/// Context K ring per drafter layer (4672 + l).
const A_KCTX: usize = BASE + 0;
/// Context V ring per drafter layer (4680 + l).
const A_VCTX: usize = BASE + 8;
const A_Q: usize = BASE + 16;
const A_KBLK: usize = BASE + 17;
const A_VBLK: usize = BASE + 18;
const A_OUT: usize = BASE + 19;
/// Device `[n_ctx, ctx_pos_base, blk_pos_base, ring_tail]` i64 quad.
const A_META: usize = BASE + 20;
const A_BSIZE: usize = BASE + 21;
/// Doubles as `ring_cap` (`ring_cap = sliding_window`).
const A_WINDOW: usize = BASE + 22;

#[inline(always)]
fn ring_phys(tail: u32, p: u32, ring_cap: u32) -> u32 {
    if ring_cap > 0 {
        let s = tail + p;
        if s >= ring_cap {
            s - ring_cap
        } else {
            s
        }
    } else {
        p
    }
}

/// Fast power-of-2 `& 2047` ring wraparound for the `2048`-token context ring with exact fallback.
#[inline(always)]
fn ring_phys_fast(tail: u32, p: u32, ring_cap: u32) -> u32 {
    if ring_cap == 2048 {
        tail.wrapping_add(p) & 2047
    } else {
        ring_phys(tail, p, ring_cap)
    }
}

#[inline(always)]
fn clamp_ctx_range(b_pos: i64, ctx_pos_base: i64, n_ctx: u32, ring_cap: u32) -> (u32, u32) {
    let min_pos = b_pos - (ring_cap as i64) + 1;
    let lo_i64 = min_pos.saturating_sub(ctx_pos_base);
    let p_start = if lo_i64 <= 0 {
        0u32
    } else if lo_i64 >= (n_ctx as i64) {
        n_ctx
    } else {
        lo_i64 as u32
    };
    let hi_excl_i64 = b_pos.saturating_sub(ctx_pos_base).saturating_add(1);
    let p_end_raw = if hi_excl_i64 <= 0 {
        0u32
    } else if hi_excl_i64 >= (n_ctx as i64) {
        n_ctx
    } else {
        hi_excl_i64 as u32
    };
    let p_end = if p_end_raw < p_start {
        p_start
    } else {
        p_end_raw
    };
    (p_start, p_end)
}

#[inline(always)]
unsafe fn ba_ld_relaxed_gpu_u32(p: *const u32) -> u32 {
    let v: u32;
    cuda_device::ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") v, in("l") p as u64);
    v
}

#[inline(always)]
unsafe fn ba_ex2_approx(x: f32) -> f32 {
    let out: f32;
    cuda_device::ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") out, in("f") x);
    out
}

#[inline(always)]
unsafe fn ba_prefetch_l2(p: *const f32) {
    cuda_device::ptx_asm!("prefetch.global.L2 [%0];", in("l") p as u64);
}

/// Wave 3C multi-session helper: walk `DraftBatchRowMeta[0..b_u32]` to count contiguous groups
/// (`1..=16`) and map `split_s in 0..47` to its owning group `(g_start, g_len, cta_lo, cta_hi)`.
#[inline(always)]
unsafe fn dbm_locate_group_for_split(bm: u64, b_u32: u32, split_s: u32) -> (u32, u32, u32, u32) {
    let mut n_groups = 0u32;
    let mut r = 0u32;
    while r < b_u32 {
        let row_m = (bm as *const u8).add((r as usize) * DRAFT_BATCH_META_STRIDE);
        let gs = *(row_m.add(DBM_OFF_GROUP_START) as *const u16) as u32;
        let gl = *(row_m.add(DBM_OFF_GROUP_LEN) as *const u16) as u32;
        let step = if gl > 0 && gs == r && r + gl <= b_u32 { gl } else { 1u32 };
        n_groups += 1;
        r += step;
    }
    if n_groups == 0 {
        return (0, b_u32, 0, SPLIT_CTAS_PER_KV);
    }
    let mut g = 0u32;
    let mut cur_r = 0u32;
    while g < n_groups {
        let row_m = (bm as *const u8).add((cur_r as usize) * DRAFT_BATCH_META_STRIDE);
        let gs = *(row_m.add(DBM_OFF_GROUP_START) as *const u16) as u32;
        let gl = *(row_m.add(DBM_OFF_GROUP_LEN) as *const u16) as u32;
        let step = if gl > 0 && gs == cur_r && cur_r + gl <= b_u32 { gl } else { 1u32 };
        let cta_lo = (g * SPLIT_CTAS_PER_KV) / n_groups;
        let cta_hi = ((g + 1) * SPLIT_CTAS_PER_KV) / n_groups;
        if split_s >= cta_lo && split_s < cta_hi {
            return (cur_r, step, cta_lo, cta_hi);
        }
        cur_r += step;
        g += 1;
    }
    (0, b_u32, 0, SPLIT_CTAS_PER_KV)
}

/// Wave 3C multi-session helper: deterministic active split-KV count for group `[g_start..g_start+g_len)`
/// within its assigned `[0..max_splits_g)` CTA slice.
#[inline(always)]
unsafe fn dbm_group_n_splits(
    bm: u64,
    g_start: u32,
    g_len: u32,
    max_splits_g: u32,
    ring_cap: u32,
    has_dp_and_ctr: bool,
) -> u32 {
    if !has_dp_and_ctr || g_len == 0 || g_len > 8 || max_splits_g <= 1 {
        return 1u32;
    }
    let row0 = (bm as *const u8).add((g_start as usize) * DRAFT_BATCH_META_STRIDE);
    let raw_nc = *(row0.add(DBM_OFF_N_CTX) as *const u32);
    let nc = if raw_nc > ring_cap { ring_cap } else { raw_nc };
    let cpb = *(row0.add(DBM_OFF_CTX_POS_BASE) as *const i64);
    let bpb0 = *(row0.add(DBM_OFF_BLK_POS_BASE) as *const i64);
    let lt0 = *(row0.add(DBM_OFF_LOCAL_TOK) as *const u16) as i64;
    let row_last =
        (bm as *const u8).add(((g_start + g_len - 1) as usize) * DRAFT_BATCH_META_STRIDE);
    let bpb_last = *(row_last.add(DBM_OFF_BLK_POS_BASE) as *const i64);
    let lt_last = *(row_last.add(DBM_OFF_LOCAL_TOK) as *const u16) as i64;
    let (p_lo0, _) = clamp_ctx_range(bpb0 + lt0, cpb, nc, ring_cap);
    let (_, p_hi_raw) = clamp_ctx_range(bpb_last + lt_last, cpb, nc, ring_cap);
    let p_hi0 = if p_hi_raw < p_lo0 { p_lo0 } else { p_hi_raw };
    if p_hi0 > p_lo0 {
        let span = p_hi0 - p_lo0;
        if span <= 32 {
            1u32
        } else {
            let raw_s = span.div_ceil(16);
            if raw_s > max_splits_g { max_splits_g } else { raw_s }
        }
    } else {
        1u32
    }
}

/// Phase 3 online-softmax merge across `ns` splits starting at `cta_lo` for rows `[row_base..row_base+row_len)`.
/// Uses fast hardware `ex2.approx.f32` (matching base-2 `m` from `s7c_block_attn_split_body`) and
/// activates ALL `8` warps even at `W <= 4` (`2` warps/token for `row_len <= 4`, `4` warps/token for `row_len <= 2`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn s7c_merge_group_partials(
    dp_f32: *const f32,
    out: *mut f32,
    h_kv: u32,
    cta_lo: u32,
    ns: u32,
    row_base: u32,
    row_len: u32,
    m_warp: u32,
    d: usize,
) {
    use super::dflash2::{DFLASH2_GQA_RATIO, DFLASH2_HEAD_DIM, DFLASH2_NUM_Q_HEADS};
    let (tok_loc, g_lo, g_hi) = if row_len <= 2 {
        (m_warp >> 2, (m_warp & 3) as usize, ((m_warp & 3) as usize) + 1)
    } else if row_len <= 4 {
        let g0 = ((m_warp & 1) as usize) * 2;
        (m_warp >> 1, g0, g0 + 2)
    } else {
        (m_warp, 0usize, DFLASH2_GQA_RATIO)
    };
    if tok_loc >= row_len {
        return;
    }
    let h_q0 = (h_kv as usize) * DFLASH2_GQA_RATIO;
    let o_row = ((row_base + tok_loc) as usize * DFLASH2_NUM_Q_HEADS + h_q0) * DFLASH2_HEAD_DIM + d;
    let kv_base = (h_kv as usize) * (SPLIT_CTAS_PER_KV as usize) + (cta_lo as usize);
    let mut g = g_lo;
    while g < g_hi {
        let mut m_max = -1.0e30f32;
        let mut s = 0u32;
        while s < ns {
            let p = dp_f32.add(
                (((kv_base + s as usize) * 8 + tok_loc as usize) * DFLASH2_GQA_RATIO + g)
                    * PART_HEAD_STRIDE,
            );
            if *p.add(129) > 0.0 {
                let ms = *p.add(128);
                if ms > m_max {
                    m_max = ms;
                }
            }
            s += 1;
        }
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut l_tot = 0.0f32;
        let mut s = 0u32;
        while s < ns {
            let p = dp_f32.add(
                (((kv_base + s as usize) * 8 + tok_loc as usize) * DFLASH2_GQA_RATIO + g)
                    * PART_HEAD_STRIDE,
            );
            if (d & 31) == 0 && s + 2 < ns {
                let p_pf = dp_f32.add(
                    (((kv_base + (s + 2) as usize) * 8 + tok_loc as usize) * DFLASH2_GQA_RATIO + g)
                        * PART_HEAD_STRIDE
                        + d,
                );
                ba_prefetch_l2(p_pf);
            }
            let ls = *p.add(129);
            if ls > 0.0 {
                let corr = ba_ex2_approx(*p.add(128) - m_max);
                l_tot += ls * corr;
                let (v0, v1, v2, v3) = super::ld_v4_f32(p.add(d));
                acc0 += v0 * corr;
                acc1 += v1 * corr;
                acc2 += v2 * corr;
                acc3 += v3 * corr;
            }
            s += 1;
        }
        if l_tot <= 0.0 {
            super::refuse_trap();
        }
        let inv_l = 1.0f32 / l_tot;
        super::st_v4_f32(
            out.add(o_row + g * DFLASH2_HEAD_DIM),
            acc0 * inv_l,
            acc1 * inv_l,
            acc2 * inv_l,
            acc3 * inv_l,
        );
        g += 1;
    }
}

/// Phase 1+2 body for one `(h_kv, loc_s)` CTA across up to `8` block tokens (`warp_id = tok - tok_base`)
/// and all `4` GQA Q-heads simultaneously against cooperative `T = 16` KV SMEM tiles (`16,384 B`).
/// Supports BOTH single-session (`blk_start = 0, blk_len = b_total, part_slot_s = loc_s`) and
/// Wave 3C multi-session batched drafting (`B_DRAFT_BATCH_META_PTR != 0`, per-group session KV ring
/// and intra-group block KV `[blk_start..blk_start+blk_len)`).
/// Writes directly to `out` when `n_splits == 1`, else writes partials to `dp_f32` (`< 6.06 MiB`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn s7c_block_attn_split_body(
    args: u64,
    dt: u64,
    li: u32,
    sh0: *mut f32,
    h_kv: u32,
    loc_s: u32,
    part_slot_s: u32,
    n_splits: u32,
    tok_base: u32,
    cur_b: u32,
    blk_start: u32,
    blk_len: u32,
    ring_cap: u32,
    tail: u32,
    p_lo: u32,
    p_hi: u32,
    p_start_i: u32,
    p_end_i: u32,
    warp_id: u32,
    lane: u32,
) {
    use super::dflash2::{
        DFLASH2_GQA_RATIO, DFLASH2_HEAD_DIM, DFLASH2_NUM_KV_HEADS, DFLASH2_NUM_Q_HEADS,
    };
    let span = p_hi - p_lo;
    let sp_lo = p_lo + (loc_s * span) / n_splits;
    let sp_hi = p_lo + ((loc_s + 1) * span) / n_splits;

    let d = (lane as usize) * 4;
    let h_q0 = (h_kv as usize) * DFLASH2_GQA_RATIO;
    // `1.0 / sqrt(128.0) * log2(e)` so online softmax uses single-instruction `ex2.approx.f32`.
    let scale_log2 = 0.08838834764831845f32 * 1.4426950408889634f32;
    let sh_k_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let lane_b = lane << 4; // lane * 16 B

    // Zero-GPR L2 pre-warm of Tile-0 context K/V (`sp_lo + 0..16`, clean `& 2047` wraparound)
    // overlapping the `Q` global vector loads right below (`+0` live GPRs across attention loops).
    if sp_lo < sp_hi && (lane & 6) == 0 {
        let mut pf_args = args;
        let mut pf_li = li;
        cuda_device::ptx_asm!("", inout("+l") pf_args, inout("+r") pf_li, clobber("memory"));
        let bm = super::arg_u64(pf_args, B_DRAFT_BATCH_META_PTR_LOCAL);
        let (k_ctx, v_ctx) = if bm != 0 {
            let row_m = (bm as *const u8).add((blk_start as usize) * DRAFT_BATCH_META_STRIDE);
            (
                *(row_m.add((pf_li as usize) * 8) as *const u64) as *const f32,
                *(row_m.add(DBM_OFF_V_CTX + (pf_li as usize) * 8) as *const u64) as *const f32,
            )
        } else {
            (
                super::arg_u64(pf_args, A_KCTX + pf_li as usize) as *const f32,
                super::arg_u64(pf_args, A_VCTX + pf_li as usize) as *const f32,
            )
        };
        let p0 = sp_lo + warp_id + ((lane & 1) << 3);
        if p0 < sp_hi {
            let phys0 = ring_phys_fast(tail, p0, ring_cap);
            let off0 =
                (phys0 as usize * DFLASH2_NUM_KV_HEADS + h_kv as usize) * DFLASH2_HEAD_DIM + d;
            ba_prefetch_l2(k_ctx.add(off0));
            ba_prefetch_l2(v_ctx.add(off0));
        }
    }

    // Fast 8/8-warp `cur_b <= 4` specialization (`W <= 4` steady-state 47K hot path):
    // assigns 2 warps/token x 2 GQA heads/warp -> 100% warp utilization (`2x` throughput, `-20` GPRs).
    if cur_b <= 4 {
        let tok_loc = warp_id >> 1;
        let g_off = ((warp_id & 1) as usize) * 2;
        let tok = tok_base + tok_loc;
        let active_w = tok_loc < cur_b;

        let (mut q00, mut q01, mut q02, mut q03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut q10, mut q11, mut q12, mut q13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if active_w {
            let mut q_args = args;
            cuda_device::ptx_asm!("", inout("+l") q_args, clobber("memory"));
            let q = super::arg_u64(q_args, A_Q) as *const f32;
            let q_row = (tok as usize * DFLASH2_NUM_Q_HEADS + h_q0 + g_off) * DFLASH2_HEAD_DIM + d;
            (q00, q01, q02, q03) = super::ld_v4_f32(q.add(q_row));
            (q10, q11, q12, q13) = super::ld_v4_f32(q.add(q_row + DFLASH2_HEAD_DIM));
        }

        let (mut a00, mut a01, mut a02, mut a03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a10, mut a11, mut a12, mut a13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut m0, mut m1) = (-1.0e30f32, -1.0e30f32);
        let (mut l0, mut l1) = (0.0f32, 0.0f32);

        macro_rules! gqa2_step_s {
            ($row_b:expr) => {{
                let (k0, k1, k2, k3) = super::lds_v4_f32_s(sh_k_s + $row_b);
                macro_rules! qk_score2 {
                    ($q0:expr, $q1:expr, $q2:expr, $q3:expr) => {{
                        let mut dot = $q0 * k0 + $q1 * k1 + $q2 * k2 + $q3 * k3;
                        let mut off = 16u32;
                        while off > 0 {
                            dot += warp::shuffle_xor_f32(dot, off);
                            off /= 2;
                        }
                        dot * scale_log2
                    }};
                }
                let sc0 = qk_score2!(q00, q01, q02, q03);
                let sc1 = qk_score2!(q10, q11, q12, q13);
                let (v0, v1, v2, v3) = super::lds_v4_f32_s(sh_k_s + $row_b + 8192u32);
                macro_rules! sv_upd2 {
                    ($score:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $m:ident, $l:ident) => {{
                        let mn = if $score > $m { $score } else { $m };
                        let corr = ba_ex2_approx($m - mn);
                        let wgt = ba_ex2_approx($score - mn);
                        $a0 = $a0 * corr + wgt * v0;
                        $a1 = $a1 * corr + wgt * v1;
                        $a2 = $a2 * corr + wgt * v2;
                        $a3 = $a3 * corr + wgt * v3;
                        $l = $l * corr + wgt;
                        $m = mn;
                    }};
                }
                sv_upd2!(sc0, a00, a01, a02, a03, m0, l0);
                sv_upd2!(sc1, a10, a11, a12, a13, m1, l1);
            }};
        }

        if sp_lo < sp_hi {
            let mut p1_args = args;
            let mut p1_li = li;
            cuda_device::ptx_asm!("", inout("+l") p1_args, inout("+r") p1_li, clobber("memory"));
            let bm = super::arg_u64(p1_args, B_DRAFT_BATCH_META_PTR_LOCAL);
            let (k_ctx, v_ctx) = if bm != 0 {
                let row_m = (bm as *const u8).add((blk_start as usize) * DRAFT_BATCH_META_STRIDE);
                (
                    *(row_m.add((p1_li as usize) * 8) as *const u64) as *const f32,
                    *(row_m.add(DBM_OFF_V_CTX + (p1_li as usize) * 8) as *const u64) as *const f32,
                )
            } else {
                (
                    super::arg_u64(p1_args, A_KCTX + p1_li as usize) as *const f32,
                    super::arg_u64(p1_args, A_VCTX + p1_li as usize) as *const f32,
                )
            };
            let mut p_tile = sp_lo;
            while p_tile < sp_hi {
                let tlen = (sp_hi - p_tile).min(KV_TILE);
                let mut sub = warp_id;
                while sub < tlen {
                    let phys = ring_phys_fast(tail, p_tile + sub, ring_cap);
                    let kv_off = (phys as usize * DFLASH2_NUM_KV_HEADS + h_kv as usize)
                        * DFLASH2_HEAD_DIM
                        + d;
                    let (k0, k1, k2, k3) = super::ld_v4_f32(k_ctx.add(kv_off));
                    let (v0, v1, v2, v3) = super::ld_v4_f32(v_ctx.add(kv_off));
                    if (lane & 6) == 0 {
                        // Lookahead `+1` chunk (`lane & 1 == 0`) and `+2` chunks (`lane & 1 == 1`)
                        // across all 4 128 B cache lines (`lane = 0,8,16,24` & `1,9,17,25`),
                        // wrapping cleanly via `& 2047` on the 2048-token context ring.
                        let next_p = p_tile + (1u32 + (lane & 1)) * KV_TILE + sub;
                        if next_p < sp_hi {
                            let nphys = ring_phys_fast(tail, next_p, ring_cap);
                            let nkv_off = (nphys as usize * DFLASH2_NUM_KV_HEADS + h_kv as usize)
                                * DFLASH2_HEAD_DIM
                                + d;
                            ba_prefetch_l2(k_ctx.add(nkv_off));
                            ba_prefetch_l2(v_ctx.add(nkv_off));
                        }
                    }
                    let row_b = (sub << 9) + lane_b;
                    super::sts_v4_f32_s(sh_k_s + row_b, k0, k1, k2, k3);
                    super::sts_v4_f32_s(sh_k_s + row_b + 8192u32, v0, v1, v2, v3);
                    sub += 8;
                }
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if active_w {
                    let t_lo = if p_start_i > p_tile {
                        (p_start_i - p_tile).min(tlen)
                    } else {
                        0u32
                    };
                    let t_hi = if p_end_i > p_tile {
                        (p_end_i - p_tile).min(tlen)
                    } else {
                        0u32
                    };
                    let mut t = t_lo;
                    while t < t_hi {
                        let row_b = (t << 9) + lane_b;
                        gqa2_step_s!(row_b);
                        t += 1;
                    }
                }
                p_tile += KV_TILE;
                if p_tile < sp_hi {
                    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
            }
        }

        if loc_s == 0 {
            if sp_lo < sp_hi {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            let mut p2_args = args;
            cuda_device::ptx_asm!("", inout("+l") p2_args, clobber("memory"));
            let k_blk = super::arg_u64(p2_args, A_KBLK) as *const f32;
            let v_blk = super::arg_u64(p2_args, A_VBLK) as *const f32;
            let mut j_tile = 0u32;
            while j_tile < blk_len {
                let tlen = (blk_len - j_tile).min(KV_TILE);
                let mut sub = warp_id;
                while sub < tlen {
                    let kv_off = (((blk_start + j_tile + sub) as usize) * DFLASH2_NUM_KV_HEADS
                        + h_kv as usize)
                        * DFLASH2_HEAD_DIM
                        + d;
                    let (k0, k1, k2, k3) = super::ld_v4_f32(k_blk.add(kv_off));
                    let (v0, v1, v2, v3) = super::ld_v4_f32(v_blk.add(kv_off));
                    let row_b = (sub << 9) + lane_b;
                    super::sts_v4_f32_s(sh_k_s + row_b, k0, k1, k2, k3);
                    super::sts_v4_f32_s(sh_k_s + row_b + 8192u32, v0, v1, v2, v3);
                    sub += 8;
                }
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if active_w {
                    let mut t = 0u32;
                    while t < tlen {
                        let row_b = (t << 9) + lane_b;
                        gqa2_step_s!(row_b);
                        t += 1;
                    }
                }
                j_tile += KV_TILE;
                if j_tile < blk_len {
                    cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
            }
        }

        if active_w {
            if n_splits == 1 {
                let mut o_args = args;
                cuda_device::ptx_asm!("", inout("+l") o_args, clobber("memory"));
                let out = super::arg_u64(o_args, A_OUT) as *mut f32;
                let o_row =
                    (tok as usize * DFLASH2_NUM_Q_HEADS + h_q0 + g_off) * DFLASH2_HEAD_DIM + d;
                macro_rules! store_direct2 {
                    ($g:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $l:expr) => {{
                        if $l <= 0.0 {
                            super::refuse_trap();
                        }
                        let inv_l = 1.0f32 / $l;
                        super::st_v4_f32(
                            out.add(o_row + $g * DFLASH2_HEAD_DIM),
                            $a0 * inv_l,
                            $a1 * inv_l,
                            $a2 * inv_l,
                            $a3 * inv_l,
                        );
                    }};
                }
                store_direct2!(0, a00, a01, a02, a03, l0);
                store_direct2!(1, a10, a11, a12, a13, l1);
            } else {
                let mut d_dt = dt;
                cuda_device::ptx_asm!("", inout("+l") d_dt, clobber("memory"));
                let dp_f32 = *(d_dt as *const u64).add(super::MG_D_DENSE_PART) as *mut f32;
                let slot_base = ((((h_kv as usize) * (SPLIT_CTAS_PER_KV as usize)
                    + part_slot_s as usize)
                    * 8
                    + tok_loc as usize)
                    * DFLASH2_GQA_RATIO
                    + g_off)
                    * PART_HEAD_STRIDE;
                macro_rules! store_part2 {
                    ($g:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $m:expr, $l:expr) => {{
                        let p = dp_f32.add(slot_base + $g * PART_HEAD_STRIDE);
                        super::st_v4_f32(p.add(d), $a0, $a1, $a2, $a3);
                        if lane == 0 {
                            *p.add(128) = $m;
                            *p.add(129) = $l;
                        }
                    }};
                }
                store_part2!(0, a00, a01, a02, a03, m0, l0);
                store_part2!(1, a10, a11, a12, a13, m1, l1);
            }
        }
        return;
    }

    let tok = tok_base + warp_id;
    let active_w = warp_id < cur_b;

    // Load all 4 GQA Q-heads for this warp's block token `tok` (`16` f32 GPRs).
    let (mut q00, mut q01, mut q02, mut q03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut q10, mut q11, mut q12, mut q13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut q20, mut q21, mut q22, mut q23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut q30, mut q31, mut q32, mut q33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    if active_w {
        let mut q_args = args;
        cuda_device::ptx_asm!("", inout("+l") q_args, clobber("memory"));
        let q = super::arg_u64(q_args, A_Q) as *const f32;
        let q_row = (tok as usize * DFLASH2_NUM_Q_HEADS + h_q0) * DFLASH2_HEAD_DIM + d;
        (q00, q01, q02, q03) = super::ld_v4_f32(q.add(q_row));
        (q10, q11, q12, q13) = super::ld_v4_f32(q.add(q_row + DFLASH2_HEAD_DIM));
        (q20, q21, q22, q23) = super::ld_v4_f32(q.add(q_row + 2 * DFLASH2_HEAD_DIM));
        (q30, q31, q32, q33) = super::ld_v4_f32(q.add(q_row + 3 * DFLASH2_HEAD_DIM));
    }

    let (mut a00, mut a01, mut a02, mut a03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a10, mut a11, mut a12, mut a13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a20, mut a21, mut a22, mut a23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a30, mut a31, mut a32, mut a33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut m0, mut m1, mut m2, mut m3) = (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32);
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    macro_rules! gqa4_step_s {
        ($row_b:expr) => {{
            let (k0, k1, k2, k3) = super::lds_v4_f32_s(sh_k_s + $row_b);
            macro_rules! qk_score {
                ($q0:expr, $q1:expr, $q2:expr, $q3:expr) => {{
                    let mut dot = $q0 * k0 + $q1 * k1 + $q2 * k2 + $q3 * k3;
                    let mut off = 16u32;
                    while off > 0 {
                        dot += warp::shuffle_xor_f32(dot, off);
                        off /= 2;
                    }
                    dot * scale_log2
                }};
            }
            let sc0 = qk_score!(q00, q01, q02, q03);
            let sc1 = qk_score!(q10, q11, q12, q13);
            let sc2 = qk_score!(q20, q21, q22, q23);
            let sc3 = qk_score!(q30, q31, q32, q33);
            let (v0, v1, v2, v3) = super::lds_v4_f32_s(sh_k_s + $row_b + 8192u32);
            macro_rules! sv_upd {
                ($score:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $m:ident, $l:ident) => {{
                    let mn = if $score > $m { $score } else { $m };
                    let corr = ba_ex2_approx($m - mn);
                    let wgt = ba_ex2_approx($score - mn);
                    $a0 = $a0 * corr + wgt * v0;
                    $a1 = $a1 * corr + wgt * v1;
                    $a2 = $a2 * corr + wgt * v2;
                    $a3 = $a3 * corr + wgt * v3;
                    $l = $l * corr + wgt;
                    $m = mn;
                }};
            }
            sv_upd!(sc0, a00, a01, a02, a03, m0, l0);
            sv_upd!(sc1, a10, a11, a12, a13, m1, l1);
            sv_upd!(sc2, a20, a21, a22, a23, m2, l2);
            sv_upd!(sc3, a30, a31, a32, a33, m3, l3);
        }};
    }

    // Phase 1: Cooperative T=16 context KV tiles across `[sp_lo, sp_hi)` (1.00x KV read + L2 prefetch!).
    if sp_lo < sp_hi {
        let mut p1_args = args;
        let mut p1_li = li;
        cuda_device::ptx_asm!("", inout("+l") p1_args, inout("+r") p1_li, clobber("memory"));
        let bm = super::arg_u64(p1_args, B_DRAFT_BATCH_META_PTR_LOCAL);
        let (k_ctx, v_ctx) = if bm != 0 {
            let row_m = (bm as *const u8).add((blk_start as usize) * DRAFT_BATCH_META_STRIDE);
            (
                *(row_m.add((p1_li as usize) * 8) as *const u64) as *const f32,
                *(row_m.add(DBM_OFF_V_CTX + (p1_li as usize) * 8) as *const u64) as *const f32,
            )
        } else {
            (
                super::arg_u64(p1_args, A_KCTX + p1_li as usize) as *const f32,
                super::arg_u64(p1_args, A_VCTX + p1_li as usize) as *const f32,
            )
        };
        let mut p_tile = sp_lo;
        while p_tile < sp_hi {
            let tlen = (sp_hi - p_tile).min(KV_TILE);
            // 8 warps cooperatively load up to 16 K and 16 V vectors (`2` positions/warp)
            // + dual-depth (`+1` and `+2` chunks) L2 prefetch with `& 2047` ring wraparound.
            let mut sub = warp_id;
            while sub < tlen {
                let phys = ring_phys_fast(tail, p_tile + sub, ring_cap);
                let kv_off =
                    (phys as usize * DFLASH2_NUM_KV_HEADS + h_kv as usize) * DFLASH2_HEAD_DIM + d;
                let (k0, k1, k2, k3) = super::ld_v4_f32(k_ctx.add(kv_off));
                let (v0, v1, v2, v3) = super::ld_v4_f32(v_ctx.add(kv_off));
                if (lane & 6) == 0 {
                    let next_p = p_tile + (1u32 + (lane & 1)) * KV_TILE + sub;
                    if next_p < sp_hi {
                        let nphys = ring_phys_fast(tail, next_p, ring_cap);
                        let nkv_off = (nphys as usize * DFLASH2_NUM_KV_HEADS + h_kv as usize)
                            * DFLASH2_HEAD_DIM
                            + d;
                        ba_prefetch_l2(k_ctx.add(nkv_off));
                        ba_prefetch_l2(v_ctx.add(nkv_off));
                    }
                }
                let row_b = (sub << 9) + lane_b; // sub * 512 B + lane * 16 B
                super::sts_v4_f32_s(sh_k_s + row_b, k0, k1, k2, k3);
                super::sts_v4_f32_s(sh_k_s + row_b + 8192u32, v0, v1, v2, v3);
                sub += 8;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if active_w {
                let t_lo = if p_start_i > p_tile {
                    (p_start_i - p_tile).min(tlen)
                } else {
                    0u32
                };
                let t_hi = if p_end_i > p_tile {
                    (p_end_i - p_tile).min(tlen)
                } else {
                    0u32
                };
                let mut t = t_lo;
                while t < t_hi {
                    let row_b = (t << 9) + lane_b;
                    gqa4_step_s!(row_b);
                    t += 1;
                }
            }
            p_tile += KV_TILE;
            if p_tile < sp_hi {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
    }

    // Phase 2: Bidirectional intra-group block KV (`blk_start..blk_start+blk_len`), handled by `loc_s == 0`.
    if loc_s == 0 {
        if sp_lo < sp_hi {
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
        let mut p2_args = args;
        cuda_device::ptx_asm!("", inout("+l") p2_args, clobber("memory"));
        let k_blk = super::arg_u64(p2_args, A_KBLK) as *const f32;
        let v_blk = super::arg_u64(p2_args, A_VBLK) as *const f32;
        let mut j_tile = 0u32;
        while j_tile < blk_len {
            let tlen = (blk_len - j_tile).min(KV_TILE);
            let mut sub = warp_id;
            while sub < tlen {
                let kv_off = (((blk_start + j_tile + sub) as usize) * DFLASH2_NUM_KV_HEADS
                    + h_kv as usize)
                    * DFLASH2_HEAD_DIM
                    + d;
                let (k0, k1, k2, k3) = super::ld_v4_f32(k_blk.add(kv_off));
                let (v0, v1, v2, v3) = super::ld_v4_f32(v_blk.add(kv_off));
                let row_b = (sub << 9) + lane_b;
                super::sts_v4_f32_s(sh_k_s + row_b, k0, k1, k2, k3);
                super::sts_v4_f32_s(sh_k_s + row_b + 8192u32, v0, v1, v2, v3);
                sub += 8;
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if active_w {
                let mut t = 0u32;
                while t < tlen {
                    let row_b = (t << 9) + lane_b;
                    gqa4_step_s!(row_b);
                    t += 1;
                }
            }
            j_tile += KV_TILE;
            if j_tile < blk_len {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
    }

    // Store directly to `out` (`n_splits == 1`) or partial scratch `dp_f32` (`n_splits > 1`).
    if active_w {
        if n_splits == 1 {
            let mut o_args = args;
            cuda_device::ptx_asm!("", inout("+l") o_args, clobber("memory"));
            let out = super::arg_u64(o_args, A_OUT) as *mut f32;
            let o_row = (tok as usize * DFLASH2_NUM_Q_HEADS + h_q0) * DFLASH2_HEAD_DIM + d;
            macro_rules! store_direct {
                ($g:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $l:expr) => {{
                    if $l <= 0.0 {
                        super::refuse_trap();
                    }
                    let inv_l = 1.0f32 / $l;
                    super::st_v4_f32(
                        out.add(o_row + $g * DFLASH2_HEAD_DIM),
                        $a0 * inv_l,
                        $a1 * inv_l,
                        $a2 * inv_l,
                        $a3 * inv_l,
                    );
                }};
            }
            store_direct!(0, a00, a01, a02, a03, l0);
            store_direct!(1, a10, a11, a12, a13, l1);
            store_direct!(2, a20, a21, a22, a23, l2);
            store_direct!(3, a30, a31, a32, a33, l3);
        } else {
            let mut d_dt = dt;
            cuda_device::ptx_asm!("", inout("+l") d_dt, clobber("memory"));
            let dp_f32 = *(d_dt as *const u64).add(super::MG_D_DENSE_PART) as *mut f32;
            let slot_base = ((((h_kv as usize) * (SPLIT_CTAS_PER_KV as usize)
                + part_slot_s as usize)
                * 8
                + warp_id as usize)
                * DFLASH2_GQA_RATIO)
                * PART_HEAD_STRIDE;
            macro_rules! store_part {
                ($g:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $m:expr, $l:expr) => {{
                    let p = dp_f32.add(slot_base + $g * PART_HEAD_STRIDE);
                    super::st_v4_f32(p.add(d), $a0, $a1, $a2, $a3);
                    if lane == 0 {
                        *p.add(128) = $m;
                        *p.add(129) = $l;
                    }
                }};
            }
            store_part!(0, a00, a01, a02, a03, m0, l0);
            store_part!(1, a10, a11, a12, a13, m1, l1);
            store_part!(2, a20, a21, a22, a23, m2, l2);
            store_part!(3, a30, a31, a32, a33, m3, l3);
        }
    }
}

/// Stage-7D GQA-grouped `8 x 47 = 376`-CTA Split-KV `dq_block_attn_dev`:
/// - Waits `D_CTR_QKV[l] >= d_gen * 376` (`d_ctr_base + 9_472 + l*128`) +
///   ALL-256-thread `bar.sync 0, 256; fence.acquire.gpu;` before reading `A_Q`/`A_K*`/`A_V*`.
/// - `1.00x` KV ring read (`4` GQA Q-heads x `8` tokens share cooperative `T = 16` KV SMEM tiles,
///   `16,400 B <= 24,576 B`), adaptive `n_splits`, fixed `+8` finisher release on `D_CTR_ATTN[l]`.
/// - When `B_DRAFT_BATCH_META_PTR (5968) != 0` (Wave 3C multi-session batched drafting, `1..=5` groups,
///   `B <= 16` rows), partitions the `47` CTAs/`h_kv` across contiguous groups so each row attends
///   EXCLUSIVELY to its own session's ring (`k_ctx_ptrs[li]`/`v_ctx_ptrs[li]`) + intra-group block rows,
///   then merges all multi-split groups on the 47th CTA and emits exact `+8` to `D_CTR_ATTN[l]`.
#[inline(always)]
pub(crate) unsafe fn run_s7c_signal_wait(
    cx: &Ctx,
    l: u32,
    d_ctr_base: u64,
    d_gen: u32,
) {
    let sliding_window = cx.a64(A_WINDOW) as i32;
    if sliding_window <= 0 {
        if !cx.is_barrier_walk() {
            super::refuse_trap();
        }
        return;
    }
    let li = if l < N_LAYERS { l } else { 0 };
    {
        let mut v_args = cx.args;
        let mut v_li = li;
        cuda_device::ptx_asm!("", inout("+l") v_args, inout("+r") v_li, clobber("memory"));
        let block_size = super::arg_u64(v_args, A_BSIZE) as i32;
        let batch_meta_u = super::arg_u64(v_args, B_DRAFT_BATCH_META_PTR_LOCAL);
        let q_u = super::arg_u64(v_args, A_Q);
        let kctx_u = super::arg_u64(v_args, A_KCTX + v_li as usize);
        let vctx_u = super::arg_u64(v_args, A_VCTX + v_li as usize);
        let kblk_u = super::arg_u64(v_args, A_KBLK);
        let vblk_u = super::arg_u64(v_args, A_VBLK);
        let out_u = super::arg_u64(v_args, A_OUT);
        let meta_u = super::arg_u64(v_args, A_META);
        let single_ctx_bad = batch_meta_u == 0
            && (kctx_u == 0 || vctx_u == 0 || meta_u == 0 || ((kctx_u | vctx_u) & 15) != 0);
        if l >= N_LAYERS
            || q_u == 0
            || kblk_u == 0
            || vblk_u == 0
            || out_u == 0
            || single_ctx_bad
            || ((q_u | kblk_u | vblk_u | out_u) & 15) != 0
            || block_size <= 0
            || (batch_meta_u != 0 && block_size > 16)
        {
            if !cx.is_barrier_walk() {
                super::refuse_trap();
            }
            return;
        }
    }

    let bx: u32;
    let tid: u32;
    let mut s_args = cx.args;
    let mut s_dt = cx.dt;
    let mut s_li = li;
    let mut ctr_u = d_ctr_base;
    let mut ring_cap = sliding_window as u32;
    let mut gen_u = d_gen;
    cuda_device::ptx_asm!(
        "{ .reg .u32 %%tx, %%ty; mov.u32 %6, %%ctaid.x; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %7, %%ty, 32, %%tx; }",
        inout("+l") s_args,
        inout("+l") s_dt,
        inout("+r") s_li,
        inout("+l") ctr_u,
        inout("+r") ring_cap,
        inout("+r") gen_u,
        out("=r") bx,
        out("=r") tid,
        clobber("memory"),
    );
    if bx >= FUSED_CTAS as u32 {
        return;
    }

    if ctr_u != 0 {
        if tid == 0 {
            let qkv_ctr = (ctr_u + D_CTR_QKV_OFF + (s_li as u64) * 128) as *const u32;
            let wait_tgt = gen_u.wrapping_mul(FUSED_CTAS as u32);
            while (ba_ld_relaxed_gpu_u32(qkv_ctr).wrapping_sub(wait_tgt) as i32) < 0 {}
        }
        cuda_device::ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
    }

    let b_u32 = super::arg_u64(s_args, A_BSIZE) as u32;
    let h_kv = bx / SPLIT_CTAS_PER_KV; // 0..8
    let split_s = bx - h_kv * SPLIT_CTAS_PER_KV; // 0..47
    let warp_id = tid >> 5;
    let lane = tid & 31;

    let (g_start, g_len, loc_s, n_splits_g, phase3_ns) = {
        let mut m_args = s_args;
        let mut m_dt = s_dt;
        cuda_device::ptx_asm!("", inout("+l") m_args, inout("+l") m_dt, clobber("memory"));
        let dp_u = if m_dt != 0 {
            *(m_dt as *const u64).add(super::MG_D_DENSE_PART)
        } else {
            0u64
        };
        let bm = super::arg_u64(m_args, B_DRAFT_BATCH_META_PTR_LOCAL);
        if bm != 0 {
            let (gs, gl, cta_lo, cta_hi) = dbm_locate_group_for_split(bm, b_u32, split_s);
            let max_sg = cta_hi - cta_lo;
            let ns_g = dbm_group_n_splits(bm, gs, gl, max_sg, ring_cap, dp_u != 0 && ctr_u != 0);
            let p3_ns = if ctr_u != 0 { SPLIT_CTAS_PER_KV } else { 1u32 };
            (gs, gl, split_s - cta_lo, ns_g, p3_ns)
        } else {
            let draft_meta = super::arg_u64(m_args, A_META) as *const i64;
            let raw_n_ctx = *draft_meta.add(0);
            let nc = if raw_n_ctx <= 0 {
                0u32
            } else if raw_n_ctx > (ring_cap as i64) {
                ring_cap
            } else {
                raw_n_ctx as u32
            };
            let cpb = *draft_meta.add(1);
            let bpb = *draft_meta.add(2);
            let (p_lo0, _) = clamp_ctx_range(bpb, cpb, nc, ring_cap);
            let (_, p_hi_raw) = clamp_ctx_range(
                bpb + (b_u32.saturating_sub(1) as i64),
                cpb,
                nc,
                ring_cap,
            );
            let p_hi0 = if p_hi_raw < p_lo0 { p_lo0 } else { p_hi_raw };
            let ns = if dp_u != 0 && ctr_u != 0 && b_u32 <= 8 && p_hi0 > p_lo0 {
                let span = p_hi0 - p_lo0;
                if span <= 32 {
                    1u32
                } else {
                    // Use all 47 splits/KV head (376/376 CTAs = 100% of 188 SMs, 0 idle SMs;
                    // cuts bottleneck-SM KV load from 128 -> 87 tokens/SM at span=2048).
                    let raw_s = span.div_ceil(32);
                    if raw_s > SPLIT_CTAS_PER_KV {
                        SPLIT_CTAS_PER_KV
                    } else {
                        raw_s
                    }
                }
            } else {
                1u32
            };
            (0u32, b_u32, split_s, ns, ns)
        }
    };

    let sh0 = cx.sh_f32(0);
    if loc_s < n_splits_g {
        let mut chunk_off = 0u32;
        while chunk_off < g_len {
            let cur_b = (g_len - chunk_off).min(8);
            let tok_base = g_start + chunk_off;
            let tok_w = if cur_b <= 4 { warp_id >> 1 } else { warp_id };
            let (tail, p_lo_c, p_hi_c, p_start_i, p_end_i) = {
                let mut m_args = s_args;
                cuda_device::ptx_asm!("", inout("+l") m_args, clobber("memory"));
                let bm = super::arg_u64(m_args, B_DRAFT_BATCH_META_PTR_LOCAL);
                if bm != 0 {
                    let row0 = (bm as *const u8).add((tok_base as usize) * DRAFT_BATCH_META_STRIDE);
                    let raw_nc0 = *(row0.add(DBM_OFF_N_CTX) as *const u32);
                    let nc0 = if raw_nc0 > ring_cap { ring_cap } else { raw_nc0 };
                    let cpb0 = *(row0.add(DBM_OFF_CTX_POS_BASE) as *const i64);
                    let bpb0 = *(row0.add(DBM_OFF_BLK_POS_BASE) as *const i64);
                    let lt0 = *(row0.add(DBM_OFF_LOCAL_TOK) as *const u16) as i64;
                    let raw_tail = *(row0.add(DBM_OFF_RING_TAIL) as *const u32);
                    let tl = raw_tail % ring_cap;
                    let row_hi = (bm as *const u8)
                        .add(((tok_base + cur_b - 1) as usize) * DRAFT_BATCH_META_STRIDE);
                    let bpb_hi = *(row_hi.add(DBM_OFF_BLK_POS_BASE) as *const i64);
                    let lt_hi = *(row_hi.add(DBM_OFF_LOCAL_TOK) as *const u16) as i64;
                    let (plo, _) = clamp_ctx_range(bpb0 + lt0, cpb0, nc0, ring_cap);
                    let (_, phi_r) = clamp_ctx_range(bpb_hi + lt_hi, cpb0, nc0, ring_cap);
                    let phi = if phi_r < plo { plo } else { phi_r };
                    let (ps, pe) = if tok_w < cur_b {
                        let row_i = (bm as *const u8)
                            .add(((tok_base + tok_w) as usize) * DRAFT_BATCH_META_STRIDE);
                        let raw_nci = *(row_i.add(DBM_OFF_N_CTX) as *const u32);
                        let nci = if raw_nci > ring_cap { ring_cap } else { raw_nci };
                        let cpbi = *(row_i.add(DBM_OFF_CTX_POS_BASE) as *const i64);
                        let bpbi = *(row_i.add(DBM_OFF_BLK_POS_BASE) as *const i64);
                        let lti = *(row_i.add(DBM_OFF_LOCAL_TOK) as *const u16) as i64;
                        clamp_ctx_range(bpbi + lti, cpbi, nci, ring_cap)
                    } else {
                        (0u32, 0u32)
                    };
                    (tl, plo, phi, ps, pe)
                } else {
                    let draft_meta = super::arg_u64(m_args, A_META) as *const i64;
                    let raw_n_ctx = *draft_meta.add(0);
                    let nc = if raw_n_ctx <= 0 {
                        0u32
                    } else if raw_n_ctx > (ring_cap as i64) {
                        ring_cap
                    } else {
                        raw_n_ctx as u32
                    };
                    let cpb = *draft_meta.add(1);
                    let bpb = *draft_meta.add(2);
                    let raw_tail = *draft_meta.add(3);
                    let tl = if raw_tail <= 0 {
                        0u32
                    } else {
                        ((raw_tail as u64 % ring_cap as u64) as u32) % ring_cap
                    };
                    let (plo, _) = clamp_ctx_range(bpb + (tok_base as i64), cpb, nc, ring_cap);
                    let (_, phi_r) =
                        clamp_ctx_range(bpb + ((tok_base + cur_b - 1) as i64), cpb, nc, ring_cap);
                    let phi = if phi_r < plo { plo } else { phi_r };
                    let (ps, pe) = if tok_w < cur_b {
                        clamp_ctx_range(bpb + ((tok_base + tok_w) as i64), cpb, nc, ring_cap)
                    } else {
                        (0u32, 0u32)
                    };
                    (tl, plo, phi, ps, pe)
                }
            };
            s7c_block_attn_split_body(
                s_args,
                s_dt,
                s_li,
                sh0,
                h_kv,
                loc_s,
                split_s,
                n_splits_g,
                tok_base,
                cur_b,
                g_start,
                g_len,
                ring_cap,
                tail,
                p_lo_c,
                p_hi_c,
                p_start_i,
                p_end_i,
                warp_id,
                lane,
            );
            chunk_off += cur_b;
            if chunk_off < g_len {
                cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }
    }

    // Opaque lifetime fence Phase 1+2 -> Phase 3 (kills all 40 Q/A/M/L GPRs -> 0 spills).
    let mut m_args = s_args;
    let mut m_dt = s_dt;
    let mut m_ctr = ctr_u;
    let mut m_li = s_li;
    let mut m_hkv = h_kv;
    let mut m_sp = split_s;
    let mut m_ns = phase3_ns;
    let mut m_b = b_u32;
    let mut m_tid = tid;
    cuda_device::ptx_asm!(
        "",
        inout("+l") m_args,
        inout("+l") m_dt,
        inout("+l") m_ctr,
        inout("+r") m_li,
        inout("+r") m_hkv,
        inout("+r") m_sp,
        inout("+r") m_ns,
        inout("+r") m_b,
        inout("+r") m_tid,
        clobber("memory"),
    );

    if m_ns == 1 {
        if m_sp == 0 {
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if m_tid == 0 && m_ctr != 0 {
                let attn_ctr = (m_ctr + D_CTR_ATTN_OFF + (m_li as u64) * 128) as *mut u32;
                cuda_device::ptx_asm!(
                    "red.release.gpu.global.add.u32 [%0], 1;",
                    in("l") attn_ctr,
                    clobber("memory"),
                );
            }
        }
    } else {
        let sh_flag = (cx.sh_f32(4096)) as *mut u32;
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if m_tid == 0 {
            let kv_ctr =
                (m_ctr + D_CTR_ATTN_KV_OFF + ((m_li * 8 + m_hkv) as u64) * 128) as *mut u32;
            let old: u32;
            cuda_device::ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") kv_ctr,
                clobber("memory"),
            );
            *sh_flag = if (old % SPLIT_CTAS_PER_KV) == (SPLIT_CTAS_PER_KV - 1) {
                1
            } else {
                0
            };
        }
        cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if *sh_flag != 0 {
            cuda_device::ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let m_warp = m_tid >> 5;
            let m_lane = m_tid & 31;
            let d = (m_lane as usize) * 4;
            let dp_u = if m_dt != 0 {
                *(m_dt as *const u64).add(super::MG_D_DENSE_PART)
            } else {
                0u64
            };
            let dp_f32 = dp_u as *const f32;
            let out = super::arg_u64(m_args, A_OUT) as *mut f32;
            let bm = super::arg_u64(m_args, B_DRAFT_BATCH_META_PTR_LOCAL);
            if bm != 0 {
                let m_ring_cap = super::arg_u64(m_args, A_WINDOW) as u32;
                let has_dp_ctr = dp_u != 0 && m_ctr != 0;
                let mut n_groups = 0u32;
                let mut r = 0u32;
                while r < m_b {
                    let row_m = (bm as *const u8).add((r as usize) * DRAFT_BATCH_META_STRIDE);
                    let gs = *(row_m.add(DBM_OFF_GROUP_START) as *const u16) as u32;
                    let gl = *(row_m.add(DBM_OFF_GROUP_LEN) as *const u16) as u32;
                    let step = if gl > 0 && gs == r && r + gl <= m_b { gl } else { 1u32 };
                    n_groups += 1;
                    r += step;
                }
                let mut g_idx = 0u32;
                let mut cur_r = 0u32;
                while g_idx < n_groups {
                    let row_m = (bm as *const u8).add((cur_r as usize) * DRAFT_BATCH_META_STRIDE);
                    let gs = *(row_m.add(DBM_OFF_GROUP_START) as *const u16) as u32;
                    let gl = *(row_m.add(DBM_OFF_GROUP_LEN) as *const u16) as u32;
                    let step = if gl > 0 && gs == cur_r && cur_r + gl <= m_b { gl } else { 1u32 };
                    let cta_lo = (g_idx * SPLIT_CTAS_PER_KV) / n_groups;
                    let cta_hi = ((g_idx + 1) * SPLIT_CTAS_PER_KV) / n_groups;
                    let ns_g = dbm_group_n_splits(
                        bm,
                        cur_r,
                        step,
                        cta_hi - cta_lo,
                        m_ring_cap,
                        has_dp_ctr,
                    );
                    if ns_g > 1 {
                        s7c_merge_group_partials(
                            dp_f32, out, m_hkv, cta_lo, ns_g, cur_r, step, m_warp, d,
                        );
                    }
                    cur_r += step;
                    g_idx += 1;
                }
            } else {
                s7c_merge_group_partials(dp_f32, out, m_hkv, 0, m_ns, 0, m_b, m_warp, d);
            }
            cuda_device::ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if m_tid == 0 {
                let attn_ctr = (m_ctr + D_CTR_ATTN_OFF + (m_li as u64) * 128) as *mut u32;
                cuda_device::ptx_asm!(
                    "red.release.gpu.global.add.u32 [%0], 1;",
                    in("l") attn_ctr,
                    clobber("memory"),
                );
            }
        }
    }
    cuda_device::ptx_asm!("", clobber("memory"));
}
