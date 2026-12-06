// Stage `attn_merge` (id S_ATTN_MERGE = 14). Contract: ../fused.rs.
// Phase 3 (`p3_02`):
//   - Replaces `DeviceAtomicU64::fetch_add` in `refuse_triggered` &
//     `refuse_triggered_pre` with `ptx_asm!("red.release.gpu.add.u64 ...")`
//     (eliminates `12` `isspacep.local` / `ld.local` / `st.local` sequences).
//   - Extends `SH_F32` to `512` (`ARENA_W_ATTN_MERGE = (0, 512)` in `fused.rs`):
//     decode coalesces `partm`/`partl` into `sh[256..512]` with parallel `exp()`
//     and `4x`-unrolled `ld.global.v4.u32` on `part` (exact ascending `c`).
//   - Packs `2` `(r, h)` pairs per CTA in `run_pre` (`nv = (width * 24) / 2 = 192`
//     for `PRE_W = 16`, `96` for `VERIFY_W = 8` -> 1 SM120 wave instead of 2) with
//     concurrent `hadamard256` on warps `0` & `1` and `ap_row` (`ROW_ACCESS`).
//   - Pins `PART_VISIT_WORDS = 1056` (`PART_OFF_REFUSE == 1184` with `n_bound_composed == 872`).
// Phase 4 (`p4_stage_03` / `R-4`):
//   - Expands `PART_SLOTS = 24 * 1024` (`P406-F3` / `CR-2`).
//   - Adds `run_batched` for continuous-batched `M > 1` decode/verify (`p4_02` §5).
use super::fused::{Ctx, FUSED_CTAS, FUSED_INC};
use super::*;
use cuda_device::warp;

pub const GRID: (u32, u32) = (24, 1);
/// Widened to `1,024` f32 words (`4,096 B == ARENA_W_ATTN_MERGE.1`) so
/// `run_batched_meta` supports `chunks_r <= 384` (`acc[256] + w_sh[384] + l_sh[384]`).
/// `M=1` `run()`, `run_pre()`, `run_verify()`, and legacy `run_batched()` keep using `[0..512)`.
pub const SH_F32: usize = 1024;

const _: () = assert!(
    SH_F32 <= super::fused::SH_F32
        && super::fused::ARENA_W_ATTN_MERGE.0 + super::fused::ARENA_W_ATTN_MERGE.1 >= SH_F32
);

const BANK: usize = super::fused::S_MOE_ROUTER as usize * super::fused::ARG_STRIDE;
const A_DONE: usize = BANK + 0;
const A_NBOUND: usize = BANK + 3;

const PART_BANK_LINES: usize = 2 * 16;
const PART_VISIT_WORDS: usize = 1056;
const PART_PORT_SLOTS: usize = super::fused::D_MAX as usize / 16 * 16;
const PART_OFF_REFUSE: usize = PART_BANK_LINES + PART_VISIT_WORDS + PART_PORT_SLOTS;

const _: () = assert!(
    PART_OFF_REFUSE == 1184
        && PART_PORT_SLOTS == 96
        && PART_VISIT_WORDS
            >= (super::fused::n_bound_composed(48, super::fused_draft::DRAFT_LAYERS) as usize + 15)
                / 16
                * 16
        && (super::fused::P_ATTN_MERGE as usize) < super::fused::D_MAX as usize,
    "H3 moved the refuse region out from under the ports that stamp it"
);

#[inline(always)]
unsafe fn a64_row(args: u64, slot: usize, row: u32, stride_bytes: u64) -> u64 {
    arg_u64(args, slot) + row as u64 * stride_bytes
}

#[inline(always)]
unsafe fn ap_row<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    a64_row(args, slot, row, stride_bytes) as *mut T
}

#[inline(always)]
unsafe fn refuse_triggered_u(args_u: u64, bx_u: u32, tid_u: u32, is_bw: bool) {
    let done = arg_u64(args_u, A_DONE) as *mut u64;
    if done.is_null() {
        if !is_bw {
            super::refuse_trap();
        }
        return;
    }
    if bx_u != 0 || tid_u != 0 {
        return;
    }
    *done.add(PART_OFF_REFUSE + super::fused::S_ATTN_MERGE as usize) = 1;
    let n_bound = arg_u64(args_u, A_NBOUND);
    if n_bound == 0 {
        return;
    }
    ptx_asm!("red.release.gpu.add.u64 [%0], %1;", in("l") done, in("l") FUSED_INC);
}

#[inline(always)]
unsafe fn refuse_triggered_pre_u(args_u: u64, bx_u: u32, tid_u: u32, is_bw: bool) {
    let done = arg_u64(args_u, A_DONE) as *mut u64;
    if done.is_null() {
        if !is_bw {
            super::refuse_trap();
        }
        return;
    }
    if bx_u != 0 || tid_u != 0 {
        return;
    }
    *done.add(PART_OFF_REFUSE + super::fused::P_ATTN_MERGE as usize) = 1;
    let n_bound = arg_u64(args_u, A_NBOUND);
    if n_bound == 0 {
        return;
    }
    ptx_asm!("red.release.gpu.add.u64 [%0], %1;", in("l") done, in("l") FUSED_INC);
}

/// Scalar, zero-array normalized Sylvester H256 over 8 lane-owned elements
/// (`d = lane + 32 * r`, `r = 0..8`) from `src` to `dst`. Bit-identical to
/// `hadamard256(&mut [f32; 8], lane)` with zero `.local` stack array materialization.
#[inline(always)]
pub(crate) unsafe fn hadamard256_sh(src: *const f32, dst: *mut f32, lane: usize) {
    let lane_u = lane as u32;
    let mut v0 = *src.add(lane);
    let mut v1 = *src.add(lane + 32);
    let mut v2 = *src.add(lane + 64);
    let mut v3 = *src.add(lane + 96);
    let mut v4 = *src.add(lane + 128);
    let mut v5 = *src.add(lane + 160);
    let mut v6 = *src.add(lane + 192);
    let mut v7 = *src.add(lane + 224);

    let mut stride = 1u32;
    while stride <= 16 {
        let pos = (lane_u & stride) == 0;
        let p0 = warp::shuffle_xor_f32(v0, stride);
        v0 = if pos { v0 + p0 } else { p0 - v0 };
        let p1 = warp::shuffle_xor_f32(v1, stride);
        v1 = if pos { v1 + p1 } else { p1 - v1 };
        let p2 = warp::shuffle_xor_f32(v2, stride);
        v2 = if pos { v2 + p2 } else { p2 - v2 };
        let p3 = warp::shuffle_xor_f32(v3, stride);
        v3 = if pos { v3 + p3 } else { p3 - v3 };
        let p4 = warp::shuffle_xor_f32(v4, stride);
        v4 = if pos { v4 + p4 } else { p4 - v4 };
        let p5 = warp::shuffle_xor_f32(v5, stride);
        v5 = if pos { v5 + p5 } else { p5 - v5 };
        let p6 = warp::shuffle_xor_f32(v6, stride);
        v6 = if pos { v6 + p6 } else { p6 - v6 };
        let p7 = warp::shuffle_xor_f32(v7, stride);
        v7 = if pos { v7 + p7 } else { p7 - v7 };
        stride <<= 1;
    }

    let (a0, a1) = (v0 + v1, v0 - v1);
    let (a2, a3) = (v2 + v3, v2 - v3);
    let (a4, a5) = (v4 + v5, v4 - v5);
    let (a6, a7) = (v6 + v7, v6 - v7);

    let (b0, b2) = (a0 + a2, a0 - a2);
    let (b1, b3) = (a1 + a3, a1 - a3);
    let (b4, b6) = (a4 + a6, a4 - a6);
    let (b5, b7) = (a5 + a7, a5 - a7);

    *dst.add(lane) = (b0 + b4) * 0.0625;
    *dst.add(lane + 32) = (b1 + b5) * 0.0625;
    *dst.add(lane + 64) = (b2 + b6) * 0.0625;
    *dst.add(lane + 96) = (b3 + b7) * 0.0625;
    *dst.add(lane + 128) = (b0 - b4) * 0.0625;
    *dst.add(lane + 160) = (b1 - b5) * 0.0625;
    *dst.add(lane + 192) = (b2 - b6) * 0.0625;
    *dst.add(lane + 224) = (b3 - b7) * 0.0625;
}

/// Shared flash-merge + H256 back-rotation + output gate for pointer-addressed
/// `(qfull_row, out_row)` at partial head index `hbase = row * 24 + h` (`chunks <= 128`).
/// Uses `sh[0..256]` for merged outputs, `sh[256..384]` for precomputed weights
/// `w[c]`, and `sh[384..512]` for `partl[c]`. Preserves exact ascending `c`
/// float accumulation order while isolating per-phase pointers behind `ptx_asm!`.
#[inline(always)]
unsafe fn merge_ptr_head<const BATCHED: bool>(
    cx: &Ctx,
    dt_u: u64,
    tid_u: u32,
    row_u: u32,
    h_u: u32,
    chunks_u: u32,
) {
    let mut dt_s = dt_u;
    let mut tid_s = tid_u;
    let mut row_s = if BATCHED { row_u } else { 0 };
    let mut h_s = h_u;
    let mut chunks_s = chunks_u;
    if BATCHED {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") row_s,
            inout("+r") h_s,
            inout("+r") chunks_s,
            clobber("memory"),
        );
    } else {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") h_s,
            inout("+r") chunks_s,
            clobber("memory"),
        );
    }

    // Phase 1: Coalesced max pass + parallel weight/l staging (`chunks <= 128`):
    // warps 0..3 (`tid < 128`) all reduce `m`, then `tid < chunks` computes `w`
    // and copies `partl` in parallel.
    if tid_s < 128 {
        let dt = dt_s as *const u64;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
        let w_sh = cx.sh_f32(256);
        let l_sh = cx.sh_f32(384);
        let tid = tid_s as usize;
        let lane_u = tid_s & 31;
        let hbase_u = if BATCHED { row_s * 24 + h_s } else { h_s };
        let mut m = -1e30f32;
        let mut c = lane_u;
        while c < chunks_s {
            let mv = *partm.add((hbase_u * chunks_s + c) as usize);
            if mv > m {
                m = mv;
            }
            c += 32;
        }
        let mut off = 16u32;
        while off > 0 {
            let ov = warp::shuffle_xor_f32(m, off);
            if ov > m {
                m = ov;
            }
            off /= 2;
        }
        let mut my_act = if tid_s < chunks_s {
            let idx = (hbase_u * chunks_s + tid_s) as usize;
            let lv = *partl.add(idx);
            *l_sh.add(tid) = lv;
            if lv != 0.0f32 {
                *w_sh.add(tid) = (*partm.add(idx) - m).exp();
                tid_s + 1
            } else {
                *w_sh.add(tid) = 0.0f32;
                0u32
            }
        } else {
            0u32
        };
        let mut ao = 16u32;
        while ao > 0 {
            let ov = warp::shuffle_xor(my_act, ao);
            if ov > my_act {
                my_act = ov;
            }
            ao >>= 1;
        }
        if lane_u == 0 {
            *(cx.sh_f32(0) as *mut u32).add((tid_s >> 5) as usize) = my_act;
        }
    }
    thread::sync_threads();

    if BATCHED {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") row_s,
            inout("+r") h_s,
            inout("+r") chunks_s,
            clobber("memory"),
        );
    } else {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") h_s,
            inout("+r") chunks_s,
            clobber("memory"),
        );
    }

    // Phase 2: 4x-unrolled ascending chunk accumulation (`tid < 64`), skipping trailing empty chunks.
    if tid_s < 64 {
        let dt = dt_s as *const u64;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
        let acc_sh = cx.sh_f32(0);
        let act_p = acc_sh as *const u32;
        let active_c = (*act_p.add(0))
            .max(*act_p.add(1))
            .max((*act_p.add(2)).max(*act_p.add(3)));
        let hbase_u = if BATCHED { row_s * 24 + h_s } else { h_s };
        let t4 = (tid_s * 4) as usize;

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut l = 0.0f32;

        let mut c = 0u32;
        while c + 3 < active_c {
            let idx0 = (hbase_u * chunks_s + c) as usize;
            let idx1 = idx0 + 1;
            let idx2 = idx0 + 2;
            let idx3 = idx0 + 3;

            let (a0, a1, a2, a3): (u32, u32, u32, u32);
            let (b0, b1, b2, b3): (u32, u32, u32, u32);
            let (c0, c1, c2, c3): (u32, u32, u32, u32);
            let (d0, d1, d2, d3): (u32, u32, u32, u32);
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("l") part.add(idx0 * 256 + t4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") b0,
                out("=r") b1,
                out("=r") b2,
                out("=r") b3,
                in("l") part.add(idx1 * 256 + t4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") c0,
                out("=r") c1,
                out("=r") c2,
                out("=r") c3,
                in("l") part.add(idx2 * 256 + t4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") d0,
                out("=r") d1,
                out("=r") d2,
                out("=r") d3,
                in("l") part.add(idx3 * 256 + t4)
            );

            // Accumulate in exact ascending chunk order (c, c+1, c+2, c+3).
            let cu = c as usize;
            let w0 = *acc_sh.add(256 + cu);
            let lv0 = *acc_sh.add(384 + cu);
            acc0 += f32::from_bits(a0) * w0;
            acc1 += f32::from_bits(a1) * w0;
            acc2 += f32::from_bits(a2) * w0;
            acc3 += f32::from_bits(a3) * w0;
            l += lv0 * w0;

            let w1 = *acc_sh.add(257 + cu);
            let lv1 = *acc_sh.add(385 + cu);
            acc0 += f32::from_bits(b0) * w1;
            acc1 += f32::from_bits(b1) * w1;
            acc2 += f32::from_bits(b2) * w1;
            acc3 += f32::from_bits(b3) * w1;
            l += lv1 * w1;

            let w2 = *acc_sh.add(258 + cu);
            let lv2 = *acc_sh.add(386 + cu);
            acc0 += f32::from_bits(c0) * w2;
            acc1 += f32::from_bits(c1) * w2;
            acc2 += f32::from_bits(c2) * w2;
            acc3 += f32::from_bits(c3) * w2;
            l += lv2 * w2;

            let w3 = *acc_sh.add(259 + cu);
            let lv3 = *acc_sh.add(387 + cu);
            acc0 += f32::from_bits(d0) * w3;
            acc1 += f32::from_bits(d1) * w3;
            acc2 += f32::from_bits(d2) * w3;
            acc3 += f32::from_bits(d3) * w3;
            l += lv3 * w3;

            c += 4;
        }
        while c < active_c {
            let idx = (hbase_u * chunks_s + c) as usize;
            let cu = c as usize;
            let w = *acc_sh.add(256 + cu);
            let p0: u32;
            let p1: u32;
            let p2: u32;
            let p3: u32;
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") p0,
                out("=r") p1,
                out("=r") p2,
                out("=r") p3,
                in("l") part.add(idx * 256 + t4)
            );
            acc0 += f32::from_bits(p0) * w;
            acc1 += f32::from_bits(p1) * w;
            acc2 += f32::from_bits(p2) * w;
            acc3 += f32::from_bits(p3) * w;
            l += *acc_sh.add(384 + cu) * w;
            c += 1;
        }
        *acc_sh.add(t4) = if l > 0.0f32 { acc0 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 1) = if l > 0.0f32 { acc1 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 2) = if l > 0.0f32 { acc2 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 3) = if l > 0.0f32 { acc3 / l } else { 0.0f32 };
    }
    thread::sync_threads();

    // Phase 3: H256 back-rotation (`chunks_s` is dead).
    if BATCHED {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") row_s,
            inout("+r") h_s,
            clobber("memory"),
        );
    } else {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") h_s,
            clobber("memory"),
        );
    }
    if (tid_s >> 5) == 0 {
        let acc_sh = cx.sh_f32(0);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();

    // Phase 4: Gate & output store (`qfull`/`out` loaded ONLY here).
    if BATCHED {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") row_s,
            inout("+r") h_s,
            clobber("memory"),
        );
    } else {
        ptx_asm!(
            "",
            inout("+l") dt_s,
            inout("+r") tid_s,
            inout("+r") h_s,
            clobber("memory"),
        );
    }
    let dt = dt_s as *const u64;
    let qfull_base = mg_ptr(dt, MG_D_QFULL) as *const f32;
    let out_base = mg_ptr(dt, MG_D_QSA_ATTN) as *mut f32;
    let (qfull_row, out_row) = if BATCHED {
        (
            qfull_base.add(row_s as usize * 24 * 512),
            out_base.add(row_s as usize * 24 * 256),
        )
    } else {
        (qfull_base, out_base)
    };
    let h = h_s as usize;
    let tid = tid_s as usize;
    let gate = *qfull_row.add(h * 512 + 256 + tid);
    *out_row.add(h * 256 + tid) = *cx.sh_f32(0).add(tid) * sigmoid(gate);
}

/// Stage-3 F4: Concurrent 2-head (`h0`, `h0 + 1`) H256 back-rotation + output gate
/// from `sh[0..256]` (`h0`) and `sh[512..768]` (`h0 + 1`) into `MG_D_QSA_ATTN`.
/// Bit-identical (`0`-ULP) to `merge_ptr_head::<false>` Phases 3 & 4 for both heads.
#[inline(always)]
pub(crate) unsafe fn finalize_pair2_decode(cx: &Ctx, dt_u: u64, tid_u: u32, h0_u: u32) {
    let mut dt_s = dt_u;
    let mut tid_s = tid_u;
    let mut h0_s = h0_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+r") tid_s,
        inout("+r") h0_s,
        clobber("memory"),
    );

    let warp_id = tid_s >> 5;
    if warp_id < 2 {
        let acc_sh = cx.sh_f32((warp_id as usize) * 512);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+r") tid_s,
        inout("+r") h0_s,
        clobber("memory"),
    );

    let dt = dt_s as *const u64;
    let qfull = mg_ptr(dt, MG_D_QFULL) as *const f32;
    let out = mg_ptr(dt, MG_D_QSA_ATTN) as *mut f32;
    let h0 = h0_s as usize;
    let tid = tid_s as usize;
    let gate0 = *qfull.add(h0 * 512 + 256 + tid);
    *out.add(h0 * 256 + tid) = *cx.sh_f32(0).add(tid) * sigmoid(gate0);
    let gate1 = *qfull.add((h0 + 1) * 512 + 256 + tid);
    *out.add((h0 + 1) * 256 + tid) = *cx.sh_f32(512).add(tid) * sigmoid(gate1);
}

/// Stage-5 F4: Single-head (`HB = 1`, `chunks_u == 1`) H256 back-rotation + output gate
/// from `sh[0..256]` into `MG_D_QSA_ATTN` for head `h_u in 0..24`.
/// Bit-identical (`0`-ULP) to `merge_ptr_head::<false>` Phases 3 & 4 and `verify_merge_pair`.
#[inline(always)]
pub(crate) unsafe fn finalize_head1_decode(cx: &Ctx, dt_u: u64, tid_u: u32, h_u: u32) {
    let mut dt_s = dt_u;
    let mut tid_s = tid_u;
    let mut h_s = h_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        clobber("memory"),
    );

    if (tid_s >> 5) == 0 {
        let acc_sh = cx.sh_f32(0);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        clobber("memory"),
    );

    let dt = dt_s as *const u64;
    let qfull = mg_ptr(dt, MG_D_QFULL) as *const f32;
    let out = mg_ptr(dt, MG_D_QSA_ATTN) as *mut f32;
    let h = h_s as usize;
    let tid = tid_s as usize;
    let gate = *qfull.add(h * 512 + 256 + tid);
    *out.add(h * 256 + tid) = *cx.sh_f32(0).add(tid) * sigmoid(gate);
}

/// Stage-3 F4: Concurrent 2-head (`h0`, `h0 + 1`) decode flash-merge + H256
/// back-rotation + output gate (`chunks_u <= 128`), called by the last-chunk-wins
/// CTA inside `fused_st_attn_part::run_fused_prep_attn`.
///
/// Uses `sh[0..512]` for `h0` (`acc[0..256]`, `w[256..384]`, `l[384..512]`) and
/// `sh[512..1024]` for `h0 + 1` (`acc[512..768]`, `w[768..896]`, `l[896..1024]`).
/// Exact `0`-ULP ascending `0..chunks_u` parity with `merge_ptr_head::<false>`.
#[inline(always)]
pub(crate) unsafe fn merge_pair2_decode(cx: &Ctx, dt_u: u64, tid_u: u32, h0_u: u32, chunks_u: u32) {
    let mut dt_s = dt_u;
    let mut tid_s = tid_u;
    let mut h0_s = h0_u;
    let mut chunks_s = chunks_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+r") tid_s,
        inout("+r") h0_s,
        inout("+r") chunks_s,
        clobber("memory"),
    );

    // Phase 1: warps 0..3 (`p = 0`) stage `h0`, warps 4..7 (`p = 1`) stage `h0 + 1`.
    {
        let dt = dt_s as *const u64;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
        let p = tid_s >> 7;
        let ltid = tid_s & 127;
        let lane_u = ltid & 31;
        let h_cur = h0_s + p;
        let w_sh = cx.sh_f32((p as usize) * 512 + 256);
        let l_sh = cx.sh_f32((p as usize) * 512 + 384);
        let mut m = -1e30f32;
        let mut c = lane_u;
        while c < chunks_s {
            let mv = *partm.add((h_cur * chunks_s + c) as usize);
            if mv > m {
                m = mv;
            }
            c += 32;
        }
        let mut off = 16u32;
        while off > 0 {
            let ov = warp::shuffle_xor_f32(m, off);
            if ov > m {
                m = ov;
            }
            off /= 2;
        }
        let mut my_act = if ltid < chunks_s {
            let idx = (h_cur * chunks_s + ltid) as usize;
            let lv = *partl.add(idx);
            *l_sh.add(ltid as usize) = lv;
            if lv != 0.0f32 {
                *w_sh.add(ltid as usize) = (*partm.add(idx) - m).exp();
                ltid + 1
            } else {
                *w_sh.add(ltid as usize) = 0.0f32;
                0u32
            }
        } else {
            0u32
        };
        let mut ao = 16u32;
        while ao > 0 {
            let ov = warp::shuffle_xor(my_act, ao);
            if ov > my_act {
                my_act = ov;
            }
            ao >>= 1;
        }
        if lane_u == 0 {
            *(cx.sh_f32((p as usize) * 512) as *mut u32).add((ltid >> 5) as usize) = my_act;
        }
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+r") tid_s,
        inout("+r") h0_s,
        inout("+r") chunks_s,
        clobber("memory"),
    );

    // Phase 2: warps 0..1 (`p = 0`) accumulate `h0`, warps 2..3 (`p = 1`) accumulate `h0 + 1`,
    // skipping trailing inactive/empty chunks (`c >= active_c`).
    if tid_s < 128 {
        let dt = dt_s as *const u64;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
        let p = tid_s >> 6;
        let h_cur = h0_s + p;
        let acc_sh = cx.sh_f32((p as usize) * 512);
        let act_p = acc_sh as *const u32;
        let active_c = (*act_p.add(0))
            .max(*act_p.add(1))
            .max((*act_p.add(2)).max(*act_p.add(3)));
        let t4 = ((tid_s & 63) * 4) as usize;

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut l = 0.0f32;

        let mut c = 0u32;
        while c + 3 < active_c {
            let idx0 = (h_cur * chunks_s + c) as usize;
            let idx1 = idx0 + 1;
            let idx2 = idx0 + 2;
            let idx3 = idx0 + 3;

            let (a0, a1, a2, a3): (u32, u32, u32, u32);
            let (b0, b1, b2, b3): (u32, u32, u32, u32);
            let (c0, c1, c2, c3): (u32, u32, u32, u32);
            let (d0, d1, d2, d3): (u32, u32, u32, u32);
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("l") part.add(idx0 * 256 + t4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") b0,
                out("=r") b1,
                out("=r") b2,
                out("=r") b3,
                in("l") part.add(idx1 * 256 + t4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") c0,
                out("=r") c1,
                out("=r") c2,
                out("=r") c3,
                in("l") part.add(idx2 * 256 + t4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") d0,
                out("=r") d1,
                out("=r") d2,
                out("=r") d3,
                in("l") part.add(idx3 * 256 + t4)
            );

            // Accumulate in exact ascending chunk order (c, c+1, c+2, c+3).
            let cu = c as usize;
            let w0 = *acc_sh.add(256 + cu);
            let lv0 = *acc_sh.add(384 + cu);
            acc0 += f32::from_bits(a0) * w0;
            acc1 += f32::from_bits(a1) * w0;
            acc2 += f32::from_bits(a2) * w0;
            acc3 += f32::from_bits(a3) * w0;
            l += lv0 * w0;

            let w1 = *acc_sh.add(257 + cu);
            let lv1 = *acc_sh.add(385 + cu);
            acc0 += f32::from_bits(b0) * w1;
            acc1 += f32::from_bits(b1) * w1;
            acc2 += f32::from_bits(b2) * w1;
            acc3 += f32::from_bits(b3) * w1;
            l += lv1 * w1;

            let w2 = *acc_sh.add(258 + cu);
            let lv2 = *acc_sh.add(386 + cu);
            acc0 += f32::from_bits(c0) * w2;
            acc1 += f32::from_bits(c1) * w2;
            acc2 += f32::from_bits(c2) * w2;
            acc3 += f32::from_bits(c3) * w2;
            l += lv2 * w2;

            let w3 = *acc_sh.add(259 + cu);
            let lv3 = *acc_sh.add(387 + cu);
            acc0 += f32::from_bits(d0) * w3;
            acc1 += f32::from_bits(d1) * w3;
            acc2 += f32::from_bits(d2) * w3;
            acc3 += f32::from_bits(d3) * w3;
            l += lv3 * w3;

            c += 4;
        }
        while c < active_c {
            let idx = (h_cur * chunks_s + c) as usize;
            let cu = c as usize;
            let w = *acc_sh.add(256 + cu);
            let p0: u32;
            let p1: u32;
            let p2: u32;
            let p3: u32;
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") p0,
                out("=r") p1,
                out("=r") p2,
                out("=r") p3,
                in("l") part.add(idx * 256 + t4)
            );
            acc0 += f32::from_bits(p0) * w;
            acc1 += f32::from_bits(p1) * w;
            acc2 += f32::from_bits(p2) * w;
            acc3 += f32::from_bits(p3) * w;
            l += *acc_sh.add(384 + cu) * w;
            c += 1;
        }
        *acc_sh.add(t4) = if l > 0.0f32 { acc0 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 1) = if l > 0.0f32 { acc1 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 2) = if l > 0.0f32 { acc2 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 3) = if l > 0.0f32 { acc3 / l } else { 0.0f32 };
    }
    thread::sync_threads();

    finalize_pair2_decode(cx, dt_s, tid_s, h0_s);
}

/// One head's flash merge + H256 back-rotation + output gate (decode path).
#[inline(always)]
unsafe fn s_qsa_attn_merge_head(cx: &Ctx, dt_u: u64, args_u: u64, bx_u: u32, tid_u: u32, h_u: u32) {
    let dt = dt_u as *const u64;
    if dt.is_null() {
        refuse_triggered_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let tk = mg_ptr(dt, MG_D_TOKPOS) as *const i32;
    if tk.is_null() {
        refuse_triggered_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let n_pos = (*tk.add(2)).max(0) as usize;
    let chunks_u = super::fused_st_attn_part::decode_attn_chunks(n_pos) as u32;
    if h_u >= 24 {
        return;
    }
    if mg_ptr(dt, MG_D_QSA_ATTN) == 0 {
        refuse_triggered_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    if n_pos == 0 {
        let out = mg_ptr(dt, MG_D_QSA_ATTN) as *mut f32;
        *out.add(h_u as usize * 256 + tid_u as usize) = 0.0f32;
        refuse_triggered_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    if mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
        || mg_ptr(dt, MG_D_QFULL) == 0
    {
        refuse_triggered_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    merge_ptr_head::<false>(cx, dt_u, tid_u, 0, h_u, chunks_u);
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    if (l_u + 1) % 4 != 0 {
        refuse_triggered_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let nv = GRID.0 * GRID.1;
    let mut vb = bx_u;
    while vb < nv {
        let ox = vb % GRID.0;
        s_qsa_attn_merge_head(cx, dt_u, args_u, bx_u, tid_u, ox);
        vb += FUSED_CTAS as u32;
    }
}

// ===========================================================================
// PF13 — the w-row PREFILL / VERIFY twin: `run_pre`
// ===========================================================================
const PRE_W_MAX: usize = super::fused::PRE_W_MAX as usize;
const VERIFY_W: usize = super::fused::VERIFY_W as usize;
const PART_SLOTS: usize = 24 * 1024;
const BATCH_MAX_CHUNKS: u32 = 384;

const BANK_PRE: usize = super::fused::P_ATTN_MERGE as usize * super::fused::ARG_STRIDE;
const PM_QROWS: usize = BANK_PRE + 0;
const PM_QSTRIDE: usize = BANK_PRE + 1;
const PM_OUT: usize = BANK_PRE + 2;
const PM_OUTSTRIDE: usize = BANK_PRE + 3;
const PM_ROWS: usize = BANK_PRE + 4;
const PM_WIDTH: usize = BANK_PRE + 5;
const PM_CHUNKS: usize = BANK_PRE + 6;
/// Wide-`W` extension (`WIDE_W_ABI_CONTRACT.md` §2.2):
/// bit 0 (`skip_when_part_fused`): mirrors `P_ATTN_PART` `PP_FLAGS` bit 1 (`fused_epilogue_split1`);
/// returns immediately so `P_ATTN_MERGE` preserves its `bp!()` slot & `N_BOUND_PREFILL_48 = 785`.
const PM_FLAGS: usize = BANK_PRE + 7;

const _: () = assert!(
    256 + (BATCH_MAX_CHUNKS as usize) * 2 <= SH_F32,
    "run_batched_meta w_sh/l_sh/acc_sh layout must fit SH_F32"
);

/// Paired 2-output prefill/verify merge: merges TWO `(r, h)` pairs per CTA
/// (`nv = (width * 24) / 2 = 192 <= 376` -> 1 wave instead of 2):
///   - `warps 0..1` merge pair `0` into `sh[0..256]`
///   - `warps 2..3` merge pair `1` into `sh[256..512]`
///   - `warp 0` and `warp 1` run `hadamard256` concurrently on `sh[0..256]`
///     and `sh[256..512]`
///   - all `256` threads write `out` for both pairs via `ap_row` (`ROW_ACCESS`)
///     reloading `PM_QSTRIDE` / `PM_OUTSTRIDE` only after `hadamard256_sh`.
#[inline(always)]
unsafe fn pre_merge_pair2(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    vb_u: u32,
    rows_u: u32,
    chunks_u: u32,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut vb_s = vb_u;
    let mut rows_s = rows_u;
    let mut chunks_s = chunks_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") vb_s,
        inout("+r") rows_s,
        inout("+r") chunks_s,
        clobber("memory"),
    );

    const _: () = assert!(514 <= SH_F32, "pre_merge_pair2 active_c scratch must fit SH_F32");
    // Since `24` is even, both pairs `(2*vb_s)` and `(2*vb_s + 1)` belong to the SAME row `vb_s / 12`.
    // Skip inactive padded rows (`r >= rows_s`) immediately without reading `d_attn_part` or H256.
    let r_pair = vb_s / 12;
    if r_pair >= rows_s {
        let h0 = ((2u32 * vb_s) % 24) as usize;
        let tid = tid_s as usize;
        let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
        let out_ptr = ap_row::<f32>(args_s, PM_OUT, r_pair, ostride_bytes);
        *out_ptr.add(h0 * 256 + tid) = 0.0f32;
        *out_ptr.add((h0 + 1) * 256 + tid) = 0.0f32;
        return;
    }

    let warp_id = tid_s >> 5;

    // Stage 1: warps 0..1 handle pair 0 (`hbase = 2 * vb_s`, `sh0`),
    // warps 2..3 handle pair 1 (`hbase = 2 * vb_s + 1`, `sh1`).
    // Even sub-warps (0, 2) preload w[0..chunks] into my_sh[0..chunks];
    // odd sub-warps (1, 3) preload partl[0..chunks] into my_sh[128..128+chunks] & record `active_c`.
    if warp_id < 4 {
        let dt = dt_s as *const u64;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
        let pair_local = warp_id >> 1;
        let hbase = 2u32 * vb_s + pair_local;
        let my_sh = cx.sh_f32((pair_local as usize) * 256);
        let lane_u = tid_s & 31;
        let mut m = -1e30f32;
        let mut c = lane_u;
        while c < chunks_s {
            let mv = *partm.add((hbase * chunks_s + c) as usize);
            if mv > m {
                m = mv;
            }
            c += 32;
        }
        let mut off = 16u32;
        while off > 0 {
            let ov = warp::shuffle_xor_f32(m, off);
            if ov > m {
                m = ov;
            }
            off /= 2;
        }
        if (warp_id & 1) == 0 {
            let mut c = lane_u;
            while c < chunks_s {
                let idx = (hbase * chunks_s + c) as usize;
                let lv = *partl.add(idx);
                *my_sh.add(c as usize) = if lv != 0.0f32 {
                    (*partm.add(idx) - m).exp()
                } else {
                    0.0f32
                };
                c += 32;
            }
        } else {
            let mut my_act = 0u32;
            let mut c = lane_u;
            while c < chunks_s {
                let lv = *partl.add((hbase * chunks_s + c) as usize);
                *my_sh.add(128 + c as usize) = lv;
                if lv != 0.0f32 {
                    my_act = c + 1;
                }
                c += 32;
            }
            let mut ao = 16u32;
            while ao > 0 {
                let ov = warp::shuffle_xor(my_act, ao);
                if ov > my_act {
                    my_act = ov;
                }
                ao >>= 1;
            }
            if lane_u == 0 {
                *(cx.sh_f32(512) as *mut u32).add(pair_local as usize) = my_act;
            }
        }
    }
    thread::sync_threads();

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut l = 0.0f32;
    if warp_id < 4 {
        let dt = dt_s as *const u64;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
        let pair_local = warp_id >> 1;
        let hbase = 2u32 * vb_s + pair_local;
        let my_sh = cx.sh_f32((pair_local as usize) * 256);
        let active_c = *(cx.sh_f32(512) as *const u32).add(pair_local as usize);
        let t64_4 = ((tid_s & 63) * 4) as usize;

        let mut c = 0u32;
        while c + 3 < active_c {
            let idx0 = (hbase * chunks_s + c) as usize;
            let idx1 = idx0 + 1;
            let idx2 = idx0 + 2;
            let idx3 = idx0 + 3;

            let (a0, a1, a2, a3): (u32, u32, u32, u32);
            let (b0, b1, b2, b3): (u32, u32, u32, u32);
            let (c0, c1, c2, c3): (u32, u32, u32, u32);
            let (d0, d1, d2, d3): (u32, u32, u32, u32);
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("l") part.add(idx0 * 256 + t64_4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") b0,
                out("=r") b1,
                out("=r") b2,
                out("=r") b3,
                in("l") part.add(idx1 * 256 + t64_4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") c0,
                out("=r") c1,
                out("=r") c2,
                out("=r") c3,
                in("l") part.add(idx2 * 256 + t64_4)
            );
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") d0,
                out("=r") d1,
                out("=r") d2,
                out("=r") d3,
                in("l") part.add(idx3 * 256 + t64_4)
            );

            let cu = c as usize;
            let w0 = *my_sh.add(cu);
            let lv0 = *my_sh.add(128 + cu);
            acc0 += f32::from_bits(a0) * w0;
            acc1 += f32::from_bits(a1) * w0;
            acc2 += f32::from_bits(a2) * w0;
            acc3 += f32::from_bits(a3) * w0;
            l += lv0 * w0;

            let w1 = *my_sh.add(cu + 1);
            let lv1 = *my_sh.add(129 + cu);
            acc0 += f32::from_bits(b0) * w1;
            acc1 += f32::from_bits(b1) * w1;
            acc2 += f32::from_bits(b2) * w1;
            acc3 += f32::from_bits(b3) * w1;
            l += lv1 * w1;

            let w2 = *my_sh.add(cu + 2);
            let lv2 = *my_sh.add(130 + cu);
            acc0 += f32::from_bits(c0) * w2;
            acc1 += f32::from_bits(c1) * w2;
            acc2 += f32::from_bits(c2) * w2;
            acc3 += f32::from_bits(c3) * w2;
            l += lv2 * w2;

            let w3 = *my_sh.add(cu + 3);
            let lv3 = *my_sh.add(131 + cu);
            acc0 += f32::from_bits(d0) * w3;
            acc1 += f32::from_bits(d1) * w3;
            acc2 += f32::from_bits(d2) * w3;
            acc3 += f32::from_bits(d3) * w3;
            l += lv3 * w3;

            c += 4;
        }
        while c < active_c {
            let idx = (hbase * chunks_s + c) as usize;
            let cu = c as usize;
            let w = *my_sh.add(cu);
            let p0: u32;
            let p1: u32;
            let p2: u32;
            let p3: u32;
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") p0,
                out("=r") p1,
                out("=r") p2,
                out("=r") p3,
                in("l") part.add(idx * 256 + t64_4)
            );
            acc0 += f32::from_bits(p0) * w;
            acc1 += f32::from_bits(p1) * w;
            acc2 += f32::from_bits(p2) * w;
            acc3 += f32::from_bits(p3) * w;
            l += *my_sh.add(128 + cu) * w;
            c += 1;
        }
    }
    // Wait until all w_sh / l_sh reads complete before overwriting sh0/sh1 with acc/l.
    thread::sync_threads();

    if warp_id < 4 {
        let pair_local = warp_id >> 1;
        let my_sh = cx.sh_f32((pair_local as usize) * 256);
        let o = ((tid_s & 63) * 4) as usize;
        *my_sh.add(o) = if l > 0.0f32 { acc0 / l } else { 0.0f32 };
        *my_sh.add(o + 1) = if l > 0.0f32 { acc1 / l } else { 0.0f32 };
        *my_sh.add(o + 2) = if l > 0.0f32 { acc2 / l } else { 0.0f32 };
        *my_sh.add(o + 3) = if l > 0.0f32 { acc3 / l } else { 0.0f32 };
    }
    thread::sync_threads();

    // `dt_s` and `chunks_s` are dead across `hadamard256_sh` and storeback.
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") vb_s,
        inout("+r") rows_s,
        clobber("memory"),
    );

    let warp_id = tid_s >> 5;
    let lane = (tid_s & 31) as usize;
    if warp_id == 0 {
        let sh0 = cx.sh_f32(0);
        hadamard256_sh(sh0, sh0, lane);
    } else if warp_id == 1 {
        let sh1 = cx.sh_f32(256);
        hadamard256_sh(sh1, sh1, lane);
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") vb_s,
        inout("+r") rows_s,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let qstride_bytes = arg_u64(args_s, PM_QSTRIDE) * 4;
    let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;

    let vb0 = 2u32 * vb_s;
    let r0 = vb0 / 24;
    let h0 = (vb0 % 24) as usize;
    let store0 = r0 < rows_s;
    let qrow0 = if store0 { r0 } else { 0 };
    let qrow0_ptr = ap_row::<f32>(args_s, PM_QROWS, qrow0, qstride_bytes) as *const f32;
    let out0_ptr = ap_row::<f32>(args_s, PM_OUT, r0, ostride_bytes);
    let gate0 = *qrow0_ptr.add(h0 * 512 + 256 + tid);
    *out0_ptr.add(h0 * 256 + tid) = if store0 {
        *cx.sh_f32(0).add(tid) * sigmoid(gate0)
    } else {
        0.0f32
    };

    let vb1 = vb0 + 1;
    let r1 = vb1 / 24;
    let h1 = (vb1 % 24) as usize;
    let store1 = r1 < rows_s;
    let qrow1 = if store1 { r1 } else { 0 };
    let qrow1_ptr = ap_row::<f32>(args_s, PM_QROWS, qrow1, qstride_bytes) as *const f32;
    let out1_ptr = ap_row::<f32>(args_s, PM_OUT, r1, ostride_bytes);
    let gate1 = *qrow1_ptr.add(h1 * 512 + 256 + tid);
    *out1_ptr.add(h1 * 256 + tid) = if store1 {
        *cx.sh_f32(256).add(tid) * sigmoid(gate1)
    } else {
        0.0f32
    };
}

/// w-row prefill/verify twin of `run`: packs `2` `(row, head)` pairs per CTA
/// (`nv = (width * 24) / 2`: `192` CTAs for `PRE_W = 16`, `96` CTAs for
/// `VERIFY_W = 8` -> 1 wave instead of 2).
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    const _: () = assert!(
        PM_QROWS == BANK_PRE
            && PM_CHUNKS == BANK_PRE + 6
            && PM_FLAGS == BANK_PRE + 7
            && PM_CHUNKS - BANK_PRE + 1 == 7
            && (super::fused::P_ATTN_MERGE as usize + 1) * super::fused::ARG_STRIDE == 3392,
        "P_ATTN_MERGE read-list drifted from the host's PM_DEVICE_READS"
    );
    if cx.is_barrier_walk() {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    if (l_u + 1) % 4 != 0 {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    if (arg_u64(args_u, PM_FLAGS) & 1) != 0 {
        // `P_ATTN_PART` already executed the fused split_k=1 H256 + sigmoid(gate) + optional
        // E4M3 quantization epilogue directly into `b.qsa` / `b.qsa_e4m3`. Return cleanly before
        // the `bp!()` barrier so `BPL_QSA_PRE = 17` and `N_BOUND_PREFILL_48 = 785` stay invariant.
        return;
    }
    let qbase = arg_u64(args_u, PM_QROWS);
    let qstride = arg_u64(args_u, PM_QSTRIDE) as usize;
    let obase = arg_u64(args_u, PM_OUT);
    let ostride = arg_u64(args_u, PM_OUTSTRIDE) as usize;
    let rows = arg_u64(args_u, PM_ROWS) as usize;
    let width = arg_u64(args_u, PM_WIDTH) as usize;
    let chunks = arg_u64(args_u, PM_CHUNKS) as usize;
    if qbase == 0
        || obase == 0
        || qstride < 24 * 512
        || ostride < 24 * 256
        || width == 0
        || width > PRE_W_MAX
        || rows > width
        || chunks == 0
        || chunks > 128
        || width * 24 * chunks > PART_SLOTS
    {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let dt = dt_u as *const u64;
    if dt.is_null()
        || mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
    {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let mut nv = ((width * 24) / 2) as u32;
    let mut rows_u = rows as u32;
    let mut chunks_u = chunks as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") rows_u,
        inout("+r") chunks_u,
        inout("+r") nv,
        clobber("memory"),
    );
    let mut vb = bx_u;
    while vb < nv {
        pre_merge_pair2(cx, dt_u, args_u, tid_u, vb, rows_u, chunks_u);
        thread::sync_threads();
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn verify_merge_pair(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    vb_u: u32,
    n_rows_u: u32,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut vb_s = vb_u;
    let mut n_rows_s = n_rows_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") vb_s,
        inout("+r") n_rows_s,
        clobber("memory"),
    );

    let r = vb_s / 24;
    let h = vb_s % 24;
    if r >= n_rows_s {
        let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
        let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r, ostride_bytes);
        *out_row_ptr.add((h * 256 + tid_s) as usize) = 0.0f32;
        return;
    }

    if tid_s < 64 {
        let dt = dt_s as *const u64;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
        let acc_sh = cx.sh_f32(0);
        let idx = vb_s as usize;
        let tid = tid_s as usize;
        let l = *partl.add(idx);
        let p0: u32;
        let p1: u32;
        let p2: u32;
        let p3: u32;
        ptx_asm!(
            "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
            out("=r") p0,
            out("=r") p1,
            out("=r") p2,
            out("=r") p3,
            in("l") part.add(idx * 256 + tid * 4)
        );
        let o = tid * 4;
        *acc_sh.add(o) = if l > 0.0f32 {
            f32::from_bits(p0) / l
        } else {
            0.0f32
        };
        *acc_sh.add(o + 1) = if l > 0.0f32 {
            f32::from_bits(p1) / l
        } else {
            0.0f32
        };
        *acc_sh.add(o + 2) = if l > 0.0f32 {
            f32::from_bits(p2) / l
        } else {
            0.0f32
        };
        *acc_sh.add(o + 3) = if l > 0.0f32 {
            f32::from_bits(p3) / l
        } else {
            0.0f32
        };
    }
    thread::sync_threads();

    let mut r_s = r;
    let mut h_s = h;
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") r_s,
        inout("+r") h_s,
        clobber("memory"),
    );
    if (tid_s >> 5) == 0 {
        let acc_sh = cx.sh_f32(0);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") r_s,
        inout("+r") h_s,
        clobber("memory"),
    );
    let tid = tid_s as usize;
    let h = h_s as usize;
    let qstride_bytes = arg_u64(args_s, PM_QSTRIDE) * 4;
    let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
    let q_row_ptr = ap_row::<f32>(args_s, PM_QROWS, r_s, qstride_bytes) as *const f32;
    let gate = *q_row_ptr.add(h * 512 + 256 + tid);
    let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r_s, ostride_bytes);
    *out_row_ptr.add(h * 256 + tid) = *cx.sh_f32(0).add(tid) * sigmoid(gate);
}

/// Stage-7C `S7C-F4` single-chunk (`chunks == 1`) 4-row parallel H256 back-rotation + output gate
/// + padded-tail zero for `(head h_u, rows r0_u..r0_u+4)` in `verify_round`:
/// - Input: normalized `acc / l` in `sh[j * 256 .. +256]` for live rows `r0_u + j < live_rows_u`.
/// - Warps `0..4` run `hadamard256_sh` concurrently across all 4 rows (`4x` warp utilization).
/// - Exact `0`-ULP parity with Decode `finalize_head1_decode` & `verify_merge_pair`.
#[inline(always)]
pub(crate) unsafe fn finalize_quad4_verify(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    h_u: u32,
    r0_u: u32,
    live_rows_u: u32,
) {
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut h_s = h_u;
    let mut r0_s = r0_u;
    let mut live_s = live_rows_u;
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r0_s,
        inout("+r") live_s,
        clobber("memory"),
    );

    if r0_s >= live_s {
        let tid = tid_s as usize;
        let h = h_s as usize;
        let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
        let mut j = 0u32;
        while j < 4 {
            let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r0_s + j, ostride_bytes);
            *out_row_ptr.add(h * 256 + tid) = 0.0f32;
            j += 1;
        }
        return;
    }

    let warp_id = tid_s >> 5;
    if warp_id < 4 && r0_s + warp_id < live_s {
        let acc_sh = cx.sh_f32((warp_id as usize) * 256);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r0_s,
        inout("+r") live_s,
        clobber("memory"),
    );

    let tid = tid_s as usize;
    let h = h_s as usize;
    let qstride_bytes = arg_u64(args_s, PM_QSTRIDE) * 4;
    let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
    let mut j = 0u32;
    while j < 4 {
        let r = r0_s + j;
        let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r, ostride_bytes);
        if r < live_s {
            let q_row_ptr = ap_row::<f32>(args_s, PM_QROWS, r, qstride_bytes) as *const f32;
            let gate = *q_row_ptr.add(h * 512 + 256 + tid);
            *out_row_ptr.add(h * 256 + tid) =
                *cx.sh_f32((j as usize) * 256).add(tid) * sigmoid(gate);
        } else {
            *out_row_ptr.add(h * 256 + tid) = 0.0f32;
        }
        j += 1;
    }
}

/// Stage-7C `S7C-F4` multi-chunk (`chunks_u in 2..=125`) 4-row parallel flash-merge + H256
/// back-rotation + output gate + padded-tail zero for `(head h_u, rows r0_u..r0_u+4)`:
/// - Uses `sh[j * 512 .. +512]` (`8,192 B` total) with `acc[0..256]`, `w[256..384]`, `l[384..512]`.
/// - All `8/8` warps (`2` warps = `64` threads per row `j`) accumulate `4x`-unrolled `v4.u32`
///   partials in exact ascending `c = 0..chunks_u` order (`0`-ULP identical to `merge_pair2_decode`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn merge_quad4_verify(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    h_u: u32,
    r0_u: u32,
    live_rows_u: u32,
    chunks_u: u32,
) {
    merge_quad4_verify_cap::<4>(cx, dt_u, args_u, tid_u, h_u, r0_u, live_rows_u, chunks_u);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn merge_quad4_verify_cap<const MAX_J: u32>(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    h_u: u32,
    r0_u: u32,
    live_rows_u: u32,
    chunks_u: u32,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut h_s = h_u;
    let mut r0_s = r0_u;
    let mut live_s = live_rows_u;
    let mut chunks_s = chunks_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r0_s,
        inout("+r") live_s,
        inout("+r") chunks_s,
        clobber("memory"),
    );

    // Per-row Bank-0 SMEM stride = 768 f32 (`acc[0..256)`, `w[256..512)`, `l[512..768)` ->
    // supports up to 256 chunks incl. dynamic 100%-CTA sparse verify `n_chunks in {47, 94, 188}`
    // within `4 * 768 = 3,072 f32 = 12,288 B <= 24,576 B`).
    const MERGE4_ROW_STRIDE: usize = 768;
    const _: () = assert!(4 * MERGE4_ROW_STRIDE <= super::fused::SH_F32);

    // CTA-uniform fast path when all 4 rows `r0_s..r0_s+4` are inactive (`r >= live_s`):
    // zero padded tail rows immediately with 0 barriers, 0 `d_attn_part` reads, and 0 H256.
    if r0_s >= live_s {
        let tid = tid_s as usize;
        let h = h_s as usize;
        let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
        let mut j = 0u32;
        while j < MAX_J {
            let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r0_s + j, ostride_bytes);
            *out_row_ptr.add(h * 256 + tid) = 0.0f32;
            j += 1;
        }
        return;
    }

    // Phase 1: 2 warps (`64` threads) per active row `j in 0..MAX_J` (`r < live_s`) compute `m_glob`,
    // stage `w[c], l[c]` (skipping `exp()` on empty chunks), and record `active_c` in `acc_sh[0..2]`.
    {
        let j = tid_s >> 6;
        let r = r0_s + j;
        if j < MAX_J && r < live_s {
            let dt = dt_s as *const u64;
            let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
            let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
            let ltid = tid_s & 63;
            let lane_u = ltid & 31;
            let idx_base = (r * 24 + h_s) * chunks_s;
            let w_sh = cx.sh_f32((j as usize) * MERGE4_ROW_STRIDE + 256);
            let l_sh = cx.sh_f32((j as usize) * MERGE4_ROW_STRIDE + 512);
            let mut m = -1e30f32;
            let mut c = lane_u;
            while c < chunks_s {
                let mv = *partm.add((idx_base + c) as usize);
                if mv > m {
                    m = mv;
                }
                c += 32;
            }
            let mut off = 16u32;
            while off > 0 {
                let ov = warp::shuffle_xor_f32(m, off);
                if ov > m {
                    m = ov;
                }
                off >>= 1;
            }
            let mut my_act = 0u32;
            let mut cs = ltid;
            while cs < chunks_s {
                let idx = (idx_base + cs) as usize;
                let lv = *partl.add(idx);
                *l_sh.add(cs as usize) = lv;
                if lv != 0.0f32 {
                    *w_sh.add(cs as usize) = (*partm.add(idx) - m).exp();
                    my_act = cs + 1;
                } else {
                    *w_sh.add(cs as usize) = 0.0f32;
                }
                cs += 64;
            }
            let mut ao = 16u32;
            while ao > 0 {
                let ov = warp::shuffle_xor(my_act, ao);
                if ov > my_act {
                    my_act = ov;
                }
                ao >>= 1;
            }
            if lane_u == 0 {
                *(cx.sh_f32((j as usize) * MERGE4_ROW_STRIDE) as *mut u32)
                    .add((ltid >> 5) as usize) = my_act;
            }
        }
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r0_s,
        inout("+r") live_s,
        inout("+r") chunks_s,
        clobber("memory"),
    );

    // Phase 2: active rows (`r < live_s`) accumulate ascending `c = 0..active_c`, skipping
    // inactive/empty trailing chunks (`c >= active_c`, e.g. `c >= n_chunks_active`).
    {
        let j = tid_s >> 6;
        let r = r0_s + j;
        if j < MAX_J && r < live_s {
            let dt = dt_s as *const u64;
            let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
            let idx_base = (r * 24 + h_s) * chunks_s;
            let acc_sh = cx.sh_f32((j as usize) * MERGE4_ROW_STRIDE);
            let act_p = acc_sh as *const u32;
            let active_c = (*act_p.add(0)).max(*act_p.add(1));
            let t4 = ((tid_s & 63) * 4) as usize;

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut l = 0.0f32;

            let mut c = 0u32;
            while c + 3 < active_c {
                let idx0 = (idx_base + c) as usize;
                let idx1 = idx0 + 1;
                let idx2 = idx0 + 2;
                let idx3 = idx0 + 3;

                let (a0, a1, a2, a3): (u32, u32, u32, u32);
                let (b0, b1, b2, b3): (u32, u32, u32, u32);
                let (c0, c1, c2, c3): (u32, u32, u32, u32);
                let (d0, d1, d2, d3): (u32, u32, u32, u32);
                ptx_asm!(
                    "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0,
                    out("=r") a1,
                    out("=r") a2,
                    out("=r") a3,
                    in("l") part.add(idx0 * 256 + t4)
                );
                ptx_asm!(
                    "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                    out("=r") b0,
                    out("=r") b1,
                    out("=r") b2,
                    out("=r") b3,
                    in("l") part.add(idx1 * 256 + t4)
                );
                ptx_asm!(
                    "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                    out("=r") c0,
                    out("=r") c1,
                    out("=r") c2,
                    out("=r") c3,
                    in("l") part.add(idx2 * 256 + t4)
                );
                ptx_asm!(
                    "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                    out("=r") d0,
                    out("=r") d1,
                    out("=r") d2,
                    out("=r") d3,
                    in("l") part.add(idx3 * 256 + t4)
                );

                let cu = c as usize;
                let w0 = *acc_sh.add(256 + cu);
                let lv0 = *acc_sh.add(512 + cu);
                acc0 += f32::from_bits(a0) * w0;
                acc1 += f32::from_bits(a1) * w0;
                acc2 += f32::from_bits(a2) * w0;
                acc3 += f32::from_bits(a3) * w0;
                l += lv0 * w0;

                let w1 = *acc_sh.add(257 + cu);
                let lv1 = *acc_sh.add(513 + cu);
                acc0 += f32::from_bits(b0) * w1;
                acc1 += f32::from_bits(b1) * w1;
                acc2 += f32::from_bits(b2) * w1;
                acc3 += f32::from_bits(b3) * w1;
                l += lv1 * w1;

                let w2 = *acc_sh.add(258 + cu);
                let lv2 = *acc_sh.add(514 + cu);
                acc0 += f32::from_bits(c0) * w2;
                acc1 += f32::from_bits(c1) * w2;
                acc2 += f32::from_bits(c2) * w2;
                acc3 += f32::from_bits(c3) * w2;
                l += lv2 * w2;

                let w3 = *acc_sh.add(259 + cu);
                let lv3 = *acc_sh.add(515 + cu);
                acc0 += f32::from_bits(d0) * w3;
                acc1 += f32::from_bits(d1) * w3;
                acc2 += f32::from_bits(d2) * w3;
                acc3 += f32::from_bits(d3) * w3;
                l += lv3 * w3;

                c += 4;
            }
            while c < active_c {
                let idx = (idx_base + c) as usize;
                let cu = c as usize;
                let w = *acc_sh.add(256 + cu);
                let p0: u32;
                let p1: u32;
                let p2: u32;
                let p3: u32;
                ptx_asm!(
                    "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                    out("=r") p0,
                    out("=r") p1,
                    out("=r") p2,
                    out("=r") p3,
                    in("l") part.add(idx * 256 + t4)
                );
                acc0 += f32::from_bits(p0) * w;
                acc1 += f32::from_bits(p1) * w;
                acc2 += f32::from_bits(p2) * w;
                acc3 += f32::from_bits(p3) * w;
                l += *acc_sh.add(512 + cu) * w;
                c += 1;
            }
            *acc_sh.add(t4) = if l > 0.0f32 { acc0 / l } else { 0.0f32 };
            *acc_sh.add(t4 + 1) = if l > 0.0f32 { acc1 / l } else { 0.0f32 };
            *acc_sh.add(t4 + 2) = if l > 0.0f32 { acc2 / l } else { 0.0f32 };
            *acc_sh.add(t4 + 3) = if l > 0.0f32 { acc3 / l } else { 0.0f32 };
        }
    }
    thread::sync_threads();

    // Phase 3: warps `0..4` run H256 back-rotation concurrently on `sh[j * 768 .. +256]`.
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r0_s,
        inout("+r") live_s,
        clobber("memory"),
    );
    let warp_id = tid_s >> 5;
    if warp_id < MAX_J && r0_s + warp_id < live_s {
        let acc_sh = cx.sh_f32((warp_id as usize) * MERGE4_ROW_STRIDE);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();

    // Phase 4: output gate + padded-tail zero -> `PM_OUT[r][h*256 + tid]`.
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r0_s,
        inout("+r") live_s,
        clobber("memory"),
    );
    let tid = tid_s as usize;
    let h = h_s as usize;
    let qstride_bytes = arg_u64(args_s, PM_QSTRIDE) * 4;
    let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
    let mut j = 0u32;
    while j < MAX_J {
        let r = r0_s + j;
        let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r, ostride_bytes);
        if r < live_s {
            let q_row_ptr = ap_row::<f32>(args_s, PM_QROWS, r, qstride_bytes) as *const f32;
            let gate = *q_row_ptr.add(h * 512 + 256 + tid);
            *out_row_ptr.add(h * 256 + tid) =
                *cx.sh_f32((j as usize) * MERGE4_ROW_STRIDE).add(tid) * sigmoid(gate);
        } else {
            *out_row_ptr.add(h * 256 + tid) = 0.0f32;
        }
        j += 1;
    }
}

/// Stage-7C `S7C-F4` boundary-step (`!uniform_chunks`) single-row H256 + gate finalize from
/// `sh[0..256]` into `PM_OUT[r_u][h_u*256 + tid_u]`.
#[inline(always)]
pub(crate) unsafe fn finalize_row1_verify(
    cx: &Ctx,
    args_u: u64,
    tid_u: u32,
    h_u: u32,
    r_u: u32,
) {
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut h_s = h_u;
    let mut r_s = r_u;
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r_s,
        clobber("memory"),
    );
    if (tid_s >> 5) == 0 {
        let acc_sh = cx.sh_f32(0);
        hadamard256_sh(acc_sh, acc_sh, (tid_s & 31) as usize);
    }
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r_s,
        clobber("memory"),
    );
    let tid = tid_s as usize;
    let h = h_s as usize;
    let qstride_bytes = arg_u64(args_s, PM_QSTRIDE) * 4;
    let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
    let q_row_ptr = ap_row::<f32>(args_s, PM_QROWS, r_s, qstride_bytes) as *const f32;
    let gate = *q_row_ptr.add(h * 512 + 256 + tid);
    let out_row_ptr = ap_row::<f32>(args_s, PM_OUT, r_s, ostride_bytes);
    *out_row_ptr.add(h * 256 + tid) = *cx.sh_f32(0).add(tid) * sigmoid(gate);
}

/// Stage-7C `S7C-F4` boundary-step (`!uniform_chunks`) single-row flash-merge + H256 + gate
/// for `(r_u, h_u)` with fixed per-head partial stride `slot_stride_u` (`125`), `0`-ULP exact.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn merge_row1_verify(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    h_u: u32,
    r_u: u32,
    chunks_u: u32,
    slot_stride_u: u32,
) {
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut h_s = h_u;
    let mut r_s = r_u;
    let mut chunks_s = chunks_u;
    let mut stride_s = slot_stride_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r_s,
        inout("+r") chunks_s,
        inout("+r") stride_s,
        clobber("memory"),
    );

    if tid_s < 128 {
        let dt = dt_s as *const u64;
        let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
        let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
        let idx_base = (r_s * 24 + h_s) * stride_s;
        let lane_u = tid_s & 31;
        let mut m = -1e30f32;
        let mut c = lane_u;
        while c < chunks_s {
            let mv = *partm.add((idx_base + c) as usize);
            if mv > m {
                m = mv;
            }
            c += 32;
        }
        let mut off = 16u32;
        while off > 0 {
            let ov = warp::shuffle_xor_f32(m, off);
            if ov > m {
                m = ov;
            }
            off >>= 1;
        }
        let mut my_act = if tid_s < chunks_s {
            let idx = (idx_base + tid_s) as usize;
            let lv = *partl.add(idx);
            *cx.sh_f32(384).add(tid_s as usize) = lv;
            if lv != 0.0f32 {
                *cx.sh_f32(256).add(tid_s as usize) = (*partm.add(idx) - m).exp();
                tid_s + 1
            } else {
                *cx.sh_f32(256).add(tid_s as usize) = 0.0f32;
                0u32
            }
        } else {
            0u32
        };
        let mut ao = 16u32;
        while ao > 0 {
            let ov = warp::shuffle_xor(my_act, ao);
            if ov > my_act {
                my_act = ov;
            }
            ao >>= 1;
        }
        if lane_u == 0 {
            *(cx.sh_f32(0) as *mut u32).add((tid_s >> 5) as usize) = my_act;
        }
    }
    thread::sync_threads();

    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") h_s,
        inout("+r") r_s,
        inout("+r") chunks_s,
        inout("+r") stride_s,
        clobber("memory"),
    );

    if tid_s < 64 {
        let dt = dt_s as *const u64;
        let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
        let idx_base = (r_s * 24 + h_s) * stride_s;
        let acc_sh = cx.sh_f32(0);
        let act_p = acc_sh as *const u32;
        let active_c = (*act_p.add(0))
            .max(*act_p.add(1))
            .max((*act_p.add(2)).max(*act_p.add(3)));
        let t4 = (tid_s * 4) as usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut l = 0.0f32;
        let mut c = 0u32;
        while c < active_c {
            let idx = (idx_base + c) as usize;
            let cu = c as usize;
            let w = *acc_sh.add(256 + cu);
            let (p0, p1, p2, p3): (u32, u32, u32, u32);
            ptx_asm!(
                "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                out("=r") p0,
                out("=r") p1,
                out("=r") p2,
                out("=r") p3,
                in("l") part.add(idx * 256 + t4)
            );
            acc0 += f32::from_bits(p0) * w;
            acc1 += f32::from_bits(p1) * w;
            acc2 += f32::from_bits(p2) * w;
            acc3 += f32::from_bits(p3) * w;
            l += *acc_sh.add(384 + cu) * w;
            c += 1;
        }
        *acc_sh.add(t4) = if l > 0.0f32 { acc0 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 1) = if l > 0.0f32 { acc1 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 2) = if l > 0.0f32 { acc2 / l } else { 0.0f32 };
        *acc_sh.add(t4 + 3) = if l > 0.0f32 { acc3 / l } else { 0.0f32 };
    }
    thread::sync_threads();
    finalize_row1_verify(cx, args_s, tid_s, h_s, r_s);
}

/// Phase 2 `VERIFY_W = 8` entry: consumes `fused_st_attn_part::run_verify`'s pre-merged
/// partial slot `r * 24 + h` (`d_attn_part{,l}`), runs `hadamard256` and the output gate,
/// and zeros padded tail rows `live_rows..VERIFY_W`. Runs in `1` wave (`192 <= 376` CTAs).
#[inline(always)]
pub unsafe fn run_verify(cx: &Ctx, l: u32, live_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut live_u = live_rows;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") live_u,
        clobber("memory"),
    );
    if (l_u + 1) % 4 != 0 {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let qbase = arg_u64(args_u, PM_QROWS);
    let qstride = arg_u64(args_u, PM_QSTRIDE) as usize;
    let obase = arg_u64(args_u, PM_OUT);
    let ostride = arg_u64(args_u, PM_OUTSTRIDE) as usize;
    let rows = arg_u64(args_u, PM_ROWS) as usize;
    let width = arg_u64(args_u, PM_WIDTH) as usize;
    let chunks_pre = arg_u64(args_u, PM_CHUNKS) as usize;
    let n_rows = if (live_u as usize) < rows {
        live_u as usize
    } else {
        rows
    };
    if qbase == 0
        || obase == 0
        || qstride < 24 * 512
        || ostride < 24 * 256
        || width != VERIFY_W
        || rows == 0
        || rows > width
        || n_rows == 0
        || chunks_pre == 0
    {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let dt = dt_u as *const u64;
    if dt.is_null()
        || mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
    {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let mut n_rows_u = n_rows as u32;
    let mut nv = (width * 24) as u32;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") n_rows_u,
        inout("+r") nv,
        clobber("memory"),
    );
    let mut vb = bx_u;
    while vb < nv {
        verify_merge_pair(cx, dt_u, args_u, tid_u, vb, n_rows_u);
        thread::sync_threads();
        vb += FUSED_CTAS as u32;
    }
}

/// L2-B7a: Paired 2-head-per-CTA merge for `run_batched_meta` (`chunks_r in 1..=384`):
/// merges BOTH `(r, h0)` and `(r, h0 + 1)` of the SAME row `r` in one CTA
/// (`nv = m_rows * 12 <= 192 <= 376` -> eliminates `12x` 8-CTA Wave-2 tails at `M=16`).
/// Consumes partials at `idx = (part_off + c) * 24 + h` in exact ascending `c` order
/// (`4x`-unrolled `ld.global.v4.u32`), runs concurrent `hadamard256_sh` on warps `0` & `1`,
/// applies `sigmoid(gate)`, and writes both heads to `out_row`.
/// Shared-memory layout (`1,024` f32 words = `4,096 B == ARENA_W_ATTN_MERGE.1`):
///   - Phase 2 (strips of `<= 252` chunks; single trip for all `chunks_r <= 252`):
///     * pair 0 (`warps 0..1`): `w_sh[0..252)` at `sh[0..252)`, `active_strip_n` at `sh[252]`,
///       `l_sh[0..252)` at `sh[256..508)`
///     * pair 1 (`warps 2..3`): `w_sh[0..252)` at `sh[512..764)`, `active_strip_n` at `sh[764]`,
///       `l_sh[0..252)` at `sh[768..1020)`
///   - Phases 3–4 (after Phase 2 sync):
///     * pair 0 `acc_sh[0..256)` at `sh[0..256)`, pair 1 `acc_sh[0..256)` at `sh[256..512)`
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn merge_batched_meta_pair2(
    cx: &Ctx,
    dt_u: u64,
    args_u: u64,
    tid_u: u32,
    r_u: u32,
    h0_u: u32,
    part_off_u: u32,
    chunks_u: u32,
) {
    const _: () = assert!(
        2 * 512 <= SH_F32,
        "merge_batched_meta_pair2 2x(w[252]+meta+l[252]) must fit SH_F32"
    );
    let mut dt_s = dt_u;
    let mut args_s = args_u;
    let mut tid_s = tid_u;
    let mut r_s = r_u;
    let mut h0_s = h0_u;
    let mut off_s = part_off_u;
    let mut chunks_s = chunks_u;
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") r_s,
        inout("+r") h0_s,
        inout("+r") off_s,
        inout("+r") chunks_s,
        clobber("memory"),
    );

    let warp_id = tid_s >> 5;

    if chunks_s == 1 {
        // W4 single-chunk fast path: skip `partm`, `exp()`, and `w_sh`/`l_sh` staging;
        // directly normalize `part / partl` into `acc_sh` (skipping `part` read on `lv <= 0`).
        if warp_id < 4 {
            let dt = dt_s as *const u64;
            let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
            let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
            let pair_local = warp_id >> 1;
            let h_cur = h0_s + pair_local;
            let idx = (off_s * 24 + h_cur) as usize;
            let my_sh = cx.sh_f32((pair_local as usize) * 256);
            let o = ((tid_s & 63) * 4) as usize;
            let lv = *partl.add(idx);
            if lv > 0.0f32 {
                let (p0, p1, p2, p3): (u32, u32, u32, u32);
                ptx_asm!(
                    "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                    out("=r") p0,
                    out("=r") p1,
                    out("=r") p2,
                    out("=r") p3,
                    in("l") part.add(idx * 256 + o)
                );
                *my_sh.add(o) = f32::from_bits(p0) / lv;
                *my_sh.add(o + 1) = f32::from_bits(p1) / lv;
                *my_sh.add(o + 2) = f32::from_bits(p2) / lv;
                *my_sh.add(o + 3) = f32::from_bits(p3) / lv;
            } else {
                *my_sh.add(o) = 0.0f32;
                *my_sh.add(o + 1) = 0.0f32;
                *my_sh.add(o + 2) = 0.0f32;
                *my_sh.add(o + 3) = 0.0f32;
            }
        }
        thread::sync_threads();
    } else {
        // Phase 1: warps `0..1` reduce max `m` for `h0_s`; warps `2..3` reduce max `m` for `h0_s + 1`.
        let mut m = -1e30f32;
        if warp_id < 4 {
            let dt = dt_s as *const u64;
            let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
            let pair_local = warp_id >> 1;
            let h_cur = h0_s + pair_local;
            let lane_u = tid_s & 31;
            let mut c = lane_u;
            while c < chunks_s {
                let mv = *partm.add(((off_s + c) * 24 + h_cur) as usize);
                if mv > m {
                    m = mv;
                }
                c += 32;
            }
            let mut off = 16u32;
            while off > 0 {
                let ov = warp::shuffle_xor_f32(m, off);
                if ov > m {
                    m = ov;
                }
                off >>= 1;
            }
        }

        // Phase 2: 252-chunk stripped staging + empty-chunk skip (`lv == 0.0` skips `exp()`
        // and trailing empty chunks skip `d_attn_part` reads) + 4x-unrolled ascending `c`
        // accumulation (1 single strip for all `chunks_s <= 252`, exact `0`-ULP up to `384`).
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut l = 0.0f32;
        let mut c_base = 0u32;
        while c_base < chunks_s {
            let strip_n = (chunks_s - c_base).min(252);
            if warp_id < 4 {
                let dt = dt_s as *const u64;
                let partm = mg_ptr(dt, MG_D_ATTN_PARTM) as *const f32;
                let partl = mg_ptr(dt, MG_D_ATTN_PARTL) as *const f32;
                let pair_local = warp_id >> 1;
                let h_cur = h0_s + pair_local;
                let my_sh = cx.sh_f32((pair_local as usize) * 512);
                let lane_u = tid_s & 31;
                if (warp_id & 1) == 0 {
                    let mut k = lane_u;
                    while k < strip_n {
                        let idx = ((off_s + c_base + k) * 24 + h_cur) as usize;
                        let lv = *partl.add(idx);
                        *my_sh.add(k as usize) = if lv != 0.0f32 {
                            (*partm.add(idx) - m).exp()
                        } else {
                            0.0f32
                        };
                        k += 32;
                    }
                } else {
                    let mut my_act = 0u32;
                    let mut k = lane_u;
                    while k < strip_n {
                        let idx = ((off_s + c_base + k) * 24 + h_cur) as usize;
                        let lv = *partl.add(idx);
                        *my_sh.add(256 + k as usize) = lv;
                        if lv != 0.0f32 {
                            my_act = k + 1;
                        }
                        k += 32;
                    }
                    let mut ao = 16u32;
                    while ao > 0 {
                        let ov = warp::shuffle_xor(my_act, ao);
                        if ov > my_act {
                            my_act = ov;
                        }
                        ao >>= 1;
                    }
                    if lane_u == 0 {
                        *(my_sh.add(252) as *mut u32) = my_act;
                    }
                }
            }
            thread::sync_threads();

            if warp_id < 4 {
                let dt = dt_s as *const u64;
                let part = mg_ptr(dt, MG_D_ATTN_PART) as *const f32;
                let pair_local = warp_id >> 1;
                let h_cur = h0_s + pair_local;
                let my_sh = cx.sh_f32((pair_local as usize) * 512);
                let active_n = *(my_sh.add(252) as *const u32);
                let t64_4 = ((tid_s & 63) * 4) as usize;

                let mut k = 0u32;
                while k + 3 < active_n {
                    let idx0 = ((off_s + c_base + k) * 24 + h_cur) as usize;
                    let idx1 = idx0 + 24;
                    let idx2 = idx0 + 48;
                    let idx3 = idx0 + 72;

                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    let (b0, b1, b2, b3): (u32, u32, u32, u32);
                    let (c0, c1, c2, c3): (u32, u32, u32, u32);
                    let (d0, d1, d2, d3): (u32, u32, u32, u32);
                    ptx_asm!(
                        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                        out("=r") a0,
                        out("=r") a1,
                        out("=r") a2,
                        out("=r") a3,
                        in("l") part.add(idx0 * 256 + t64_4)
                    );
                    ptx_asm!(
                        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                        out("=r") b0,
                        out("=r") b1,
                        out("=r") b2,
                        out("=r") b3,
                        in("l") part.add(idx1 * 256 + t64_4)
                    );
                    ptx_asm!(
                        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                        out("=r") c0,
                        out("=r") c1,
                        out("=r") c2,
                        out("=r") c3,
                        in("l") part.add(idx2 * 256 + t64_4)
                    );
                    ptx_asm!(
                        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                        out("=r") d0,
                        out("=r") d1,
                        out("=r") d2,
                        out("=r") d3,
                        in("l") part.add(idx3 * 256 + t64_4)
                    );

                    let ku = k as usize;
                    let w0 = *my_sh.add(ku);
                    let lv0 = *my_sh.add(256 + ku);
                    acc0 += f32::from_bits(a0) * w0;
                    acc1 += f32::from_bits(a1) * w0;
                    acc2 += f32::from_bits(a2) * w0;
                    acc3 += f32::from_bits(a3) * w0;
                    l += lv0 * w0;

                    let w1 = *my_sh.add(ku + 1);
                    let lv1 = *my_sh.add(257 + ku);
                    acc0 += f32::from_bits(b0) * w1;
                    acc1 += f32::from_bits(b1) * w1;
                    acc2 += f32::from_bits(b2) * w1;
                    acc3 += f32::from_bits(b3) * w1;
                    l += lv1 * w1;

                    let w2 = *my_sh.add(ku + 2);
                    let lv2 = *my_sh.add(258 + ku);
                    acc0 += f32::from_bits(c0) * w2;
                    acc1 += f32::from_bits(c1) * w2;
                    acc2 += f32::from_bits(c2) * w2;
                    acc3 += f32::from_bits(c3) * w2;
                    l += lv2 * w2;

                    let w3 = *my_sh.add(ku + 3);
                    let lv3 = *my_sh.add(259 + ku);
                    acc0 += f32::from_bits(d0) * w3;
                    acc1 += f32::from_bits(d1) * w3;
                    acc2 += f32::from_bits(d2) * w3;
                    acc3 += f32::from_bits(d3) * w3;
                    l += lv3 * w3;

                    k += 4;
                }
                while k < active_n {
                    let idx = ((off_s + c_base + k) * 24 + h_cur) as usize;
                    let ku = k as usize;
                    let w = *my_sh.add(ku);
                    let p0: u32;
                    let p1: u32;
                    let p2: u32;
                    let p3: u32;
                    ptx_asm!(
                        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
                        out("=r") p0,
                        out("=r") p1,
                        out("=r") p2,
                        out("=r") p3,
                        in("l") part.add(idx * 256 + t64_4)
                    );
                    acc0 += f32::from_bits(p0) * w;
                    acc1 += f32::from_bits(p1) * w;
                    acc2 += f32::from_bits(p2) * w;
                    acc3 += f32::from_bits(p3) * w;
                    l += *my_sh.add(256 + ku) * w;
                    k += 1;
                }
            }
            thread::sync_threads();
            c_base += 252;
        }

        if warp_id < 4 {
            let pair_local = warp_id >> 1;
            let my_sh = cx.sh_f32((pair_local as usize) * 256);
            let o = ((tid_s & 63) * 4) as usize;
            *my_sh.add(o) = if l > 0.0f32 { acc0 / l } else { 0.0f32 };
            *my_sh.add(o + 1) = if l > 0.0f32 { acc1 / l } else { 0.0f32 };
            *my_sh.add(o + 2) = if l > 0.0f32 { acc2 / l } else { 0.0f32 };
            *my_sh.add(o + 3) = if l > 0.0f32 { acc3 / l } else { 0.0f32 };
        }
        thread::sync_threads();
    }

    // Phase 3: Concurrent normalized H256 back-rotation on warps 0 & 1 (`off_s`/`chunks_s` dead).
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") r_s,
        inout("+r") h0_s,
        clobber("memory"),
    );
    let warp_h = tid_s >> 5;
    let lane_h = (tid_s & 31) as usize;
    if warp_h == 0 {
        let sh0 = cx.sh_f32(0);
        hadamard256_sh(sh0, sh0, lane_h);
    } else if warp_h == 1 {
        let sh1 = cx.sh_f32(256);
        hadamard256_sh(sh1, sh1, lane_h);
    }
    thread::sync_threads();

    // Phase 4: Sigmoid gate & storeback for BOTH heads `(r_s, h0)` and `(r_s, h0 + 1)`.
    ptx_asm!(
        "",
        inout("+l") dt_s,
        inout("+l") args_s,
        inout("+r") tid_s,
        inout("+r") r_s,
        inout("+r") h0_s,
        clobber("memory"),
    );
    let tid = tid_s as usize;
    let h0 = h0_s as usize;
    let h1 = h0 + 1;
    let qbase = arg_u64(args_s, PM_QROWS);
    let obase = arg_u64(args_s, PM_OUT);
    let dt = dt_s as *const u64;
    let q_row_ptr = if qbase != 0 {
        let qstride_bytes = arg_u64(args_s, PM_QSTRIDE) * 4;
        ap_row::<f32>(args_s, PM_QROWS, r_s, qstride_bytes) as *const f32
    } else {
        (mg_ptr(dt, MG_D_QFULL) as *const f32).add((r_s as usize) * 24 * 512)
    };
    let out_row_ptr = if obase != 0 {
        let ostride_bytes = arg_u64(args_s, PM_OUTSTRIDE) * 4;
        ap_row::<f32>(args_s, PM_OUT, r_s, ostride_bytes)
    } else {
        (mg_ptr(dt, MG_D_QSA_ATTN) as *mut f32).add((r_s as usize) * 24 * 256)
    };
    let gate0 = *q_row_ptr.add(h0 * 512 + 256 + tid);
    *out_row_ptr.add(h0 * 256 + tid) = *cx.sh_f32(0).add(tid) * sigmoid(gate0);
    let gate1 = *q_row_ptr.add(h1 * 512 + 256 + tid);
    *out_row_ptr.add(h1 * 256 + tid) = *cx.sh_f32(256).add(tid) * sigmoid(gate1);
}

/// Multi-Agent Batched Decode (`fused_batch_decode`, `M = 1..=16`,
/// `MULTISESS_BATCH_ABI_CONTRACT.md` §1.1 & §2.2): reads per-row `BatchRowMeta[r]`
/// (`attn_chunks <= 384`, `attn_part_off`), packs `2` heads/CTA (`nv = m_rows * 12 <= 192 <= 376`
/// -> 1 single wave at `M=16`, zero Wave-2 tail), merges heterogeneous partial banks at
/// `idx = (attn_part_off + c) * 24 + h`, and writes H256 + gated output to `b.qsa[r]`.
#[inline(always)]
pub unsafe fn run_batched_meta(cx: &Ctx, l: u32, m_rows: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    let mut m_rows_u = m_rows;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") m_rows_u,
        clobber("memory"),
    );
    if (l_u + 1) % 4 != 0 {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    let meta_ptr =
        arg_u64(args_u, super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
    let dt = dt_u as *const u64;
    let qbase = arg_u64(args_u, PM_QROWS);
    let qstride = arg_u64(args_u, PM_QSTRIDE) as usize;
    let obase = arg_u64(args_u, PM_OUT);
    let ostride = arg_u64(args_u, PM_OUTSTRIDE) as usize;
    let q_ok =
        (qbase != 0 && qstride >= 24 * 512) || (!dt.is_null() && mg_ptr(dt, MG_D_QFULL) != 0);
    let o_ok =
        (obase != 0 && ostride >= 24 * 256) || (!dt.is_null() && mg_ptr(dt, MG_D_QSA_ATTN) != 0);
    if meta_ptr.is_null()
        || m_rows_u == 0
        || m_rows_u > super::fused::BATCH_MAX_ROWS
        || dt.is_null()
        || !q_ok
        || !o_ok
        || mg_ptr(dt, MG_D_ATTN_PART) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTM) == 0
        || mg_ptr(dt, MG_D_ATTN_PARTL) == 0
    {
        refuse_triggered_pre_u(args_u, bx_u, tid_u, cx.is_barrier_walk());
        return;
    }
    // L2-B7a: 2 heads/CTA (`nv = m_rows * 12 <= 192 <= 376`) eliminates Wave-2 tail at `M=16`.
    let mut nv = m_rows_u * 12;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") nv,
        clobber("memory"),
    );
    let mut vb = bx_u;
    while vb < nv {
        let r = vb / 12;
        let h0 = (vb % 12) * 2;
        let meta_ptr =
            arg_u64(args_u, super::fused::B_ROW_META_PTR) as *const super::fused::BatchRowMeta;
        let meta = *meta_ptr.add(r as usize);
        let chunks_r = meta.attn_chunks as u32;
        let part_off = meta.attn_part_off as u32;
        let live = (meta.flags & super::fused::BATCH_ROW_LIVE) != 0;
        if !live || chunks_r == 0 {
            let obase_cur = arg_u64(args_u, PM_OUT);
            let out_row_ptr = if obase_cur != 0 {
                let ostride_bytes = arg_u64(args_u, PM_OUTSTRIDE) * 4;
                ap_row::<f32>(args_u, PM_OUT, r, ostride_bytes)
            } else {
                (mg_ptr(dt_u as *const u64, MG_D_QSA_ATTN) as *mut f32).add((r as usize) * 24 * 256)
            };
            *out_row_ptr.add((h0 * 256 + tid_u) as usize) = 0.0f32;
            *out_row_ptr.add(((h0 + 1) * 256 + tid_u) as usize) = 0.0f32;
        } else {
            if chunks_r > BATCH_MAX_CHUNKS || part_off + chunks_r > 1024 {
                ptx_asm!("trap;");
            }
            merge_batched_meta_pair2(cx, dt_u, args_u, tid_u, r, h0, part_off, chunks_r);
        }
        thread::sync_threads();
        vb += FUSED_CTAS as u32;
    }
}
