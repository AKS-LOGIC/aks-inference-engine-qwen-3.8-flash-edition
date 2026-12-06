// Stage moe_down_reduce_finalize (id S_MOE_DOWN = 18) & P_MOE_DOWN = 60.
// Phase 3 Saturation Cut:
//   - P3-MD-1: Gate decode partial stores on `if ar == 0` (-294.912 MB/pass @ spk=4,
//              -265.421 MB/pass @ spk=10) and vectorize partial stores as 8 B `st_v2_md`.
//   - P3-MD-2: Upgrade `NS = 2 -> NS = 4` (`cp_wait(2)`) inside the existing `SM_BYTES = 11648`
//              (`SH_F32 = 2917`) arena with a unified `(vb, ki)` cross-replay ring.
//   - P3-MD-3: Replace `ph3_dec` `[u8; 24]` stack buffer with register-only `u32` pow10
//              formatting (0 `.local` ops / 0 B stack); narrow replay `div`/`rem` to `u32`
//              and constant magic-multiply/bitmask modulo on arrival gates.
//   - P3-MD-4: Parallelize `run` (`tid < 10` pre-broadcast `w` via `bar.warp.sync`, 4-wide
//              unrolled `ld_v4_md` MLP) and `run_pre` (`tid < 16` parallel `a_scale` fan-out,
//              `sync_n_id::<1>(128)` + `thread::sync_threads()` 256-thread `ld_v2_md`/`st_v2_md`
//              finalize, halving live GPRs).
//   - P3-MD-5: Re-tile `S_MOE_DOWN` (`run`) to `(16 cols, spk=10)` (`gx=160, nv=16,000`, `98.96%`
//              wave eff) and `P_MOE_DOWN` (`run_pre`) to `(32 cols, spk=2)` (`gx=80, nv=25,600`,
//              `99.87%` wave eff, `5` K-iters/vCTA), using compact `1`-row-per-`(m_block, k_tile)`
//              `d_down_k1` indexing (`0` new VRAM).
//   - P3-MD-6: Consume compact `32 B` `a4d` + `4 B` `ascd` activation layout in `run` (matching
//              `run_pre` & `S_MOE_GU` `COMPACT_A4D = true`, `-16x` L2 footprint).
//   - Phase-2 Verify + #604 Compatible: `run_pre` accepts `rows in {PRE_W, VERIFY_W}`, reads
//              optional `R_LIVE_ROWS` (`QB + 14`), uses `cx.ap_row` (`ROW_ACCESS` clean), and
//              routes `R_LIVE_ROWS != 0` verify arrivals to disjoint self-resetting buckets
//              (`400 + ox`, while prefill uses `300 + ox` and decode uses `100 + ox`, `100..259`).
use super::fused::{ARG_STRIDE, Ctx, FUSED_CTAS};
use super::*;

/// Stage id: never a literal, so the slot window cannot drift from `fused.rs`.
const SID: usize = super::fused::S_MOE_DOWN as usize;
const ARG_BASE: usize = SID * ARG_STRIDE; // 18 * 64 = 1152

const A_SLOT_MAP: usize = ARG_BASE + 2;
const A_A4: usize = ARG_BASE + 3;
const A_A_SCALE: usize = ARG_BASE + 4;
const A_RW: usize = ARG_BASE + 5;
const A_SH_OUT: usize = ARG_BASE + 7;
const A_GATE_SCALAR: usize = ARG_BASE + 8;
const A_DOWN16: usize = ARG_BASE + 9;
const A_FINAL_OUT: usize = ARG_BASE + 10;
const A_NCTR: usize = ARG_BASE + 11;
const A_K: usize = ARG_BASE + 12;
const A_N: usize = ARG_BASE + 13;
const A_SPLIT_K: usize = ARG_BASE + 14;

/// Decode column tile width (`16` cols = `2` `m16n8k64` N-tiles, `160` tiles over `2560`).
const COL_TILE_DEC: usize = 16;
/// Decode grid x/z; y is runtime `split_k` (`10` at Phase 3 profile -> `nv = 16,000`, `98.96%` wave eff).
pub const GRID: (usize, usize, usize) = (2560 / COL_TILE_DEC, 0, 10);
/// Phase 3 decode DOWN split: `10` K-slices (`1` K-iter/vCTA, balanced).
pub const SPK: i32 = 10;
/// Arrivals per counter bucket: `SPK` k-slices x `GRID.2` selections = `100`.
pub const ARRIVALS: u64 = (GRID.2 * SPK as usize) as u64;
const _: () = assert!(ARRIVALS == 100);

/// Pipeline ring depth (`NS = 4`, `cp_wait(2)`).
const NS: usize = 4;

/// Decode stage geometry (`16` cols): `A(512) + B(512) + SFA(64) + SFB(64) = 1152 B`.
const A_BYTES_DEC: usize = 512;
const B_BYTES_DEC: usize = 512;
const SFA_BYTES_DEC: usize = 64;
const SFB_BYTES_DEC: usize = 64;
const STAGE_BYTES_DEC: usize = A_BYTES_DEC + B_BYTES_DEC + SFA_BYTES_DEC + SFB_BYTES_DEC; // 1152
/// Epilogue precomputed `w[0..10]` (`40 B`) placed past the 4-stage decode ring (`[4608..4648)`).
const W_BUF_OFF_DEC: usize = NS * STAGE_BYTES_DEC; // 4608

/// Bytes of the original 16-byte-aligned `SMEM`, then the 4-byte `FLAG`.
const SM_BYTES: usize = 11648;
const _: () = assert!(W_BUF_OFF_DEC + 40 <= SM_BYTES);

/// 16 B `ld.global.v4.f32` of `down16`/`sh_out` (coherent L2 read).
#[inline(always)]
unsafe fn ld_v4_md(p: *const f32) -> [f32; 4] {
    let (a, b, c, d) = super::ld_v4_f32(p);
    [a, b, c, d]
}

/// 8 B `st.global.v2.f32` for coalesced `ar == 0` partial stores & 256-thread finalize.
#[inline(always)]
unsafe fn st_v2_md(p: *mut f32, a: f32, b: f32) {
    unsafe {
        ptx_asm!(
            "st.global.v2.f32 [%0], {%1,%2};",
            in("l") p,
            in("f") a, in("f") b,
        );
    }
}

#[inline(always)]
unsafe fn atom_release_u64_dn(p: *mut u64, v: u64) -> u64 {
    let old: u64;
    unsafe {
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], %2;",
            out("=l") old,
            in("l") p,
            in("l") v,
            clobber("memory"),
        );
    }
    old
}

#[inline(always)]
unsafe fn ld_cg_v4_f32_dn(p: *const f32) -> (f32, f32, f32, f32) {
    let a: f32;
    let b: f32;
    let c: f32;
    let d: f32;
    unsafe {
        ptx_asm!(
            "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("l") p,
        );
    }
    (a, b, c, d)
}

#[inline(always)]
unsafe fn st_v2_u32_dn(p: *mut u32, a: u32, b: u32) {
    unsafe {
        ptx_asm!(
            "st.global.v2.u32 [%0], {%1,%2};",
            in("l") p,
            in("r") a,
            in("r") b,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn l2_policy_evict_first_dn() -> u64 {
    let pol: u64;
    unsafe {
        ptx_asm!(
            "createpolicy.fractional.L2::evict_first.b64 %0, %1;",
            out("=l") pol,
            in("f") 1.0f32,
        );
    }
    pol
}

#[inline(always)]
unsafe fn l2_policy_evict_last_dn() -> u64 {
    let pol: u64;
    unsafe {
        ptx_asm!(
            "createpolicy.fractional.L2::evict_last.b64 %0, %1;",
            out("=l") pol,
            in("f") 1.0f32,
        );
    }
    pol
}

#[inline(always)]
unsafe fn w_ldg_v4_u64_l2hint_dn(ptr: *const u32, l2_pol: u64) -> (u64, u64, u64, u64) {
    let (q0, q1, q2, q3): (u64, u64, u64, u64);
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b64 {%0,%1,%2,%3}, [%4], %5;",
            out("=l") q0,
            out("=l") q1,
            out("=l") q2,
            out("=l") q3,
            in("l") ptr as u64,
            in("l") l2_pol,
        );
    }
    (q0, q1, q2, q3)
}

#[inline(always)]
unsafe fn w_ldg_b128_l2hint_dn(ptr: *const u32, l2_pol: u64) -> (u64, u64) {
    let (lo, hi): (u64, u64);
    unsafe {
        ptx_asm!(
            "{ .reg .b128 %%v; ld.global.nc.L1::no_allocate.L2::cache_hint.b128 %%v, [%2], %3; mov.b128 {%0, %1}, %%v; }",
            out("=l") lo,
            out("=l") hi,
            in("l") ptr as u64,
            in("l") l2_pol,
        );
    }
    (lo, hi)
}

#[inline(always)]
unsafe fn ld_nc_u32_l2hint_dn(p: *const u32, l2_pol: u64) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;",
            out("=r") v,
            in("l") p,
            in("l") l2_pol,
        );
    }
    v
}

#[inline(always)]
unsafe fn cp_async4_ca_dn(dst: *mut u8, src: *const u8) {
    let d = shared::cvta_generic_to_shared_u32(dst as *const u8);
    unsafe {
        ptx_asm!(
            "cp.async.ca.shared.global [%0], [%1], 4;",
            in("r") d,
            in("l") src,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn ap_at<T>(args: u64, slot: usize) -> *mut T {
    super::arg_u64(args, slot) as *mut T
}

#[inline(always)]
unsafe fn ap_row<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    (super::arg_u64(args, slot) + row as u64 * stride_bytes) as *mut T
}

/// Advance `(vb, ki)` prefetch cursor across `k_iters` and virtual-CTA replay stride.
#[inline(always)]
fn step_cursor(
    vb: usize,
    ki: i32,
    nv: usize,
    gx: u32,
    gy: u32,
    split_k: i32,
    k_iters: i32,
) -> (usize, i32) {
    let nk = ki + split_k;
    if nk < k_iters {
        (vb, nk)
    } else {
        let nvb = vb + FUSED_CTAS;
        if nvb < nv {
            let r1 = (nvb as u32) / gx;
            let nk_tile = (if gy == 10 {
                r1 % 10
            } else if gy == 2 {
                r1 & 1
            } else if gy == 4 {
                r1 & 3
            } else {
                r1 % gy
            }) as i32;
            (nvb, nk_tile)
        } else {
            (nv, 0)
        }
    }
}

/// 8 B `ld.global.v2.u32` for coalesced BF16x2 `dk1_bf16` finalize loads.
#[inline(always)]
unsafe fn ld_v2_u32_dn(p: *const u32) -> (u32, u32) {
    let a: u32;
    let b: u32;
    unsafe {
        ptx_asm!(
            "ld.global.v2.u32 {%0,%1}, [%2];",
            out("=r") a, out("=r") b,
            in("l") p,
        );
    }
    (a, b)
}

/// Full-warp `shfl.sync.idx.b32` broadcast of an `f32` from `src_lane`.
#[inline(always)]
unsafe fn shfl_idx_f32_dn(v: f32, src_lane: u32) -> f32 {
    let in_u = v.to_bits();
    let out_u: u32;
    unsafe {
        ptx_asm!(
            "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
            out("=r") out_u,
            in("r") in_u,
            in("r") src_lane,
        );
    }
    f32::from_bits(out_u)
}

// MMA lane offsets recomputed at use (0 live GPRs across loop).
#[inline(always)]
const fn a_row_offset_of(lane: i32) -> i32 {
    (lane & 7) + (((lane >> 3) & 1) << 3)
}
#[inline(always)]
const fn a_column_byte_of(lane: i32) -> i32 {
    ((lane >> 3) >> 1) * 16
}
/// L3-A5: zero-SMEM `[BM/2, 64 B]` XOR swizzle for 32 B-row A tiles (`ldmatrix.m8n8.x4.b16`).
/// Flips the 16 B half-row chunk on rows `(r & 4) != 0`, mapping each 8-lane `ldmatrix` phase
/// onto all 8 distinct 4-bank groups (`{0,2,4,6,1,3,5,7}` = 32 banks, 0 bank conflicts).
#[inline(always)]
const fn ld_off_a_swz(lane: i32) -> i32 {
    let r = lane & 15;
    let c16 = (lane >> 4) ^ ((r >> 2) & 1);
    (r << 5) | (c16 << 4)
}
#[inline(always)]
const fn b_row_offset_of(lane: i32) -> i32 {
    lane & 7
}
#[inline(always)]
const fn b_column_byte_of(lane: i32) -> i32 {
    ((lane >> 3) & 1) * 16
}
#[inline(always)]
const fn sfa_row_of(lane: i32) -> i32 {
    ((lane & 1) << 3) | (lane >> 2)
}
#[inline(always)]
const fn sfb_row_of(lane: i32) -> i32 {
    lane >> 2
}

/// Register-only decimal formatter for `ph3_emit` (`whole <= 9999`, `frac < 1000`):
/// zero `[u8; N]` stack buffers, zero `.local` ops.
#[inline(always)]
unsafe fn ph3_dec(v: u32, min_w: usize, dst: *mut u8) -> usize {
    let mut len = 1usize;
    let mut div = 1u32;
    let mut x = v / 10;
    while x > 0 {
        len += 1;
        div *= 10;
        x /= 10;
    }
    let mut out_len = 0usize;
    while len + out_len < min_w {
        unsafe {
            core::ptr::write_volatile(dst.add(out_len), b'0');
        }
        out_len += 1;
    }
    let mut rem = v;
    let mut d = div;
    while d > 0 {
        let digit = (rem / d) as u8;
        rem %= d;
        d /= 10;
        unsafe {
            core::ptr::write_volatile(dst.add(out_len), b'0' + digit);
        }
        out_len += 1;
    }
    out_len
}

#[inline(always)]
unsafe fn ph3_put_bytes4(dst: *mut u8, b0: u8, b1: u8, b2: u8, b3: u8) {
    unsafe {
        core::ptr::write_volatile(dst, b0);
        core::ptr::write_volatile(dst.add(1), b1);
        core::ptr::write_volatile(dst.add(2), b2);
        core::ptr::write_volatile(dst.add(3), b3);
    }
}

#[inline(always)]
unsafe fn ph3_emit(dst: *mut u8, name: u64, delta_ns: u64) {
    // AKS_PH3_ARM default "off": an un-armed name word emits the literal name `off`,
    // so BOOT.md's baseline grep `ph3 adj=gu2down arm=off ms=` matches by default.
    const AKS_PH3_ARM_OFF: u64 = 0x0000_0000_0066_666F;
    // Write `"ph3 adj=gu2down arm="` without a `[u8; 20]` stack buffer (0 `.local` ops).
    unsafe {
        ph3_put_bytes4(dst, b'p', b'h', b'3', b' ');
        ph3_put_bytes4(dst.add(4), b'a', b'd', b'j', b'=');
        ph3_put_bytes4(dst.add(8), b'g', b'u', b'2', b'd');
        ph3_put_bytes4(dst.add(12), b'o', b'w', b'n', b' ');
        ph3_put_bytes4(dst.add(16), b'a', b'r', b'm', b'=');
    }
    let mut i = 20usize;
    let mut nm = name;
    if nm == 0 {
        nm = AKS_PH3_ARM_OFF;
    }
    let mut n = 0usize;
    while n < 8 {
        let c = ((nm >> (n * 8)) & 0xff) as u8;
        if c == 0 {
            break;
        }
        unsafe {
            core::ptr::write_volatile(dst.add(i), c);
        }
        i += 1;
        n += 1;
    }
    unsafe {
        ph3_put_bytes4(dst.add(i), b' ', b'm', b's', b'=');
    }
    i += 4;
    let mut whole = (delta_ns / 1_000_000) as u32;
    if whole > 9_999 {
        whole = 9_999;
    }
    let frac = ((delta_ns % 1_000_000) / 1_000) as u32;
    unsafe {
        i += ph3_dec(whole, 1, dst.add(i));
        core::ptr::write_volatile(dst.add(i), b'.');
        i += 1;
        i += ph3_dec(frac, 3, dst.add(i));
        core::ptr::write_volatile(dst.add(i), b'\n');
        i += 1;
        core::ptr::write_volatile(dst.add(i), 0u8);
    }
}

#[inline(always)]
unsafe fn load_stage_md_dec(
    sm: *mut u8,
    wt_u: u64,
    args_u: u64,
    l_u: u32,
    n: i32,
    k_iters: i32,
    tid: u32,
    st: usize,
    ox_s: u32,
    m_s: u32,
    ki_s: i32,
) {
    let base = st * STAGE_BYTES_DEC;
    let d_a = sm.add(base);
    let d_b = d_a.add(A_BYTES_DEC);
    let d_fa = d_b.add(B_BYTES_DEC);
    let d_fb = d_fa.add(SFA_BYTES_DEC);
    let slot_map = ap_at::<i32>(args_u, A_SLOT_MAP);
    let exp_s = (*slot_map.add(m_s as usize)) % 512;
    let colblk_s = (ox_s as usize) >> 2;
    let sub_s = (ox_s as usize) & 3;
    let tile_s = colblk_s * (k_iters as usize) + ki_s as usize;

    if tid < 32 {
        let wt = wt_u as *const u64;
        let wb = l_u as usize * super::MG_W_STRIDE;
        let w4 = *wt.add(wb + super::MG_W_T2C) as *const u8;
        let expert_w_stride = (n as usize) * (k_iters as usize * 32);
        let w_off = exp_s as usize * expert_w_stride + tile_s * 2048 + sub_s * 512;
        cp_async16(
            d_b.add(tid as usize * 16),
            w4.add(w_off + tid as usize * 16),
        );
    } else {
        let ltid = (tid - 32) as usize;
        let a4 = ap_at::<u8>(args_u, A_A4);
        // Compact 32 B a4d row replicated into 16x32 B A-tile in SMEM.
        cp_async16(
            d_a.add(ltid * 16),
            a4.add((m_s as usize * k_iters as usize + ki_s as usize) * 32 + (ltid & 1) * 16),
        );
        if ltid < 4 {
            let wt = wt_u as *const u64;
            let wb = l_u as usize * super::MG_W_STRIDE;
            let w_scale = *wt.add(wb + super::MG_W_T2S) as *const u8;
            let expert_s_stride = (n as usize) * (k_iters as usize * 4);
            let s_off = exp_s as usize * expert_s_stride + tile_s * 256 + sub_s * 64;
            cp_async16(d_fb.add(ltid * 16), w_scale.add(s_off + ltid * 16));
        }
        if ltid < 16 {
            let a_scale = ap_at::<u8>(args_u, A_A_SCALE);
            // Compact 4 B ascd scale word fanned out across 16 rows in parallel.
            let w = core::ptr::read_unaligned(
                a_scale.add((m_s as usize * k_iters as usize + ki_s as usize) * 4) as *const u32,
            );
            *(d_fa as *mut u32).add(ltid) = w;
        }
    }
}

#[inline(always)]
unsafe fn ld_shared_u32(saddr: u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.shared.b32 %0, [%1];", out("=r") v, in("r") saddr);
    }
    v
}

#[inline(always)]
unsafe fn st_shared_u32(saddr: u32, v: u32) {
    unsafe {
        ptx_asm!(
            "st.shared.b32 [%0], %1;",
            in("r") saddr,
            in("r") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn ld_shared_f32(saddr: u32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    }
    v
}

#[inline(always)]
unsafe fn st_shared_f32(saddr: u32, v: f32) {
    unsafe {
        ptx_asm!(
            "st.shared.f32 [%0], %1;",
            in("r") saddr,
            in("f") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn ld_global_u32_md(p: *const u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.global.u32 %0, [%1];", out("=r") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn ld_nc_u32_md(p: *const u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.u32 %0, [%1];",
            out("=r") v,
            in("l") p,
        );
    }
    v
}

/// Full-warp `shfl.sync.idx.b32` broadcast of a `u32` from `src_lane`.
#[inline(always)]
unsafe fn shfl_idx_u32_md(v: u32, src_lane: u32) -> u32 {
    let out_u: u32;
    unsafe {
        ptx_asm!(
            "shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;",
            out("=r") out_u,
            in("r") v,
            in("r") src_lane,
        );
    }
    out_u
}

/// Exact single-rounded FP32 FMA (`fma.rn.f32`), matching `run_verify_union64` epilogue PTX
/// (`t0 += w * a0` and `t0 + sv0 * sg`) bit-for-bit across all 10 experts.
#[inline(always)]
unsafe fn fma_rn_f32_md(a: f32, b: f32, c: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!(
            "fma.rn.f32 %0, %1, %2, %3;",
            out("=f") out,
            in("f") a,
            in("f") b,
            in("f") c,
        );
    }
    out
}

/// Dump 4 `(e, ki)` B-tiles (`32 lanes x 32 B = 1,024 B`) from `w_ldg_v8` registers into
/// per-warp SMEM `warp_b_s` using a 1-bit XOR swizzle (`swz = (lane & 4) << 2`, flipping the
/// 16 B half-row on rows `ri in 4..8`) for 0 bank conflicts on both `STS.128` and
/// `ldmatrix.sync.aligned.m8n8.x2.shared.b16`.
#[inline(always)]
unsafe fn store_md_wave4_b(warp_b_s: u32, lane: u32, cw: (u32, u32, u32, u32, u32, u32, u32, u32)) {
    let swz = (lane & 4) << 2;
    let dst_b = warp_b_s + (lane << 5);
    unsafe {
        super::sts_v4_u32_s(dst_b + swz, cw.0, cw.1, cw.2, cw.3);
        super::sts_v4_u32_s(dst_b + (swz ^ 16), cw.4, cw.5, cw.6, cw.7);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Dump 1 `(e, ki)` B-tile (`lanes 0..8 x 32 B = 256 B`, 1-bit XOR-swizzled) into `warp_b_s`.
#[inline(always)]
unsafe fn store_md_wave1_b(warp_b_s: u32, lane: u32, cw: (u32, u32, u32, u32, u32, u32, u32, u32)) {
    if lane < 8 {
        let swz = (lane & 4) << 2;
        let dst_b = warp_b_s + (lane << 5);
        unsafe {
            super::sts_v4_u32_s(dst_b + swz, cw.0, cw.1, cw.2, cw.3);
            super::sts_v4_u32_s(dst_b + (swz ^ 16), cw.4, cw.5, cw.6, cw.7);
        }
    }
    unsafe {
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Execute one Blackwell TC `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
/// with fresh `d = 0.0` against pre-staged `3.6 KB` SMEM `y_q[ek]` and XOR-swizzled `tile_b_s`
/// (`8 x 32 B`), matching `run_verify_union64` bit-for-bit (`0-ULP`), and store `d0, d1` for
/// M-row 0 (`lanes 0..3`, covering all `8` padded N-rows `0..8`) into `sh_part_s[ri][ek]`.
#[inline(always)]
unsafe fn mma_md_tile_tc(
    sh_a_s: u32,
    sh_sfa_s: u32,
    sh_part_s: u32,
    tile_b_s: u32,
    b_ld_off: u32,
    a_c_off: u32,
    lane: u32,
    ek: u32,
    sfb: u32,
) {
    let a_s = sh_a_s + (ek << 5) + a_c_off;
    let a0 = unsafe { ld_shared_u32(a_s) };
    let a2 = unsafe { ld_shared_u32(a_s + 16) };
    let a1 = a0;
    let a3 = a2;
    let sfa = unsafe { ld_shared_u32(sh_sfa_s + (ek << 2)) };

    let b_addr = tile_b_s + b_ld_off;
    let b0: u32;
    let b1: u32;
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
            out("=r") b0,
            out("=r") b1,
            in("r") b_addr,
        );
    }

    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
            inout("+f") d0,
            inout("+f") d1,
            inout("+f") d2,
            inout("+f") d3,
            in("r") a0,
            in("r") a1,
            in("r") a2,
            in("r") a3,
            in("r") b0,
            in("r") b1,
            in("r") sfa,
            in("h") 0u16,
            in("h") 0u16,
            in("r") sfb,
            in("h") 0u16,
            in("h") 0u16,
        );
    }

    if lane < 4 {
        let ri0 = lane << 1;
        unsafe {
            st_shared_f32(sh_part_s + ((ri0 * 100 + ek) << 2), d0);
            st_shared_f32(sh_part_s + (((ri0 + 1) * 100 + ek) << 2), d1);
        }
    }
}

/// Evaluate 4 pre-staged `(e, ki)` B-tiles (`ek_base..ek_base+4`) from `warp_b_s` via Blackwell TC
/// `mma.m16n8k64`, broadcasting per-row UE4M3 `sfb` scales from `sfb_raw` via `shfl.sync.idx.b32`.
#[inline(always)]
unsafe fn mma_md_wave4_tc(
    sh_a_s: u32,
    sh_sfa_s: u32,
    sh_part_s: u32,
    warp_b_s: u32,
    b_ld_off: u32,
    a_c_off: u32,
    lane: u32,
    ek_base: u32,
    sfb_raw: u32,
) {
    let sfb_row = lane >> 2;
    let mut t = 0u32;
    while t < 4 {
        let sfb = unsafe { shfl_idx_u32_md(sfb_raw, (t << 3) | sfb_row) };
        unsafe {
            mma_md_tile_tc(
                sh_a_s,
                sh_sfa_s,
                sh_part_s,
                warp_b_s + (t << 8),
                b_ld_off,
                a_c_off,
                lane,
                ek_base + t,
                sfb,
            );
        }
        t += 1;
    }
    unsafe {
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Stage-4 Row-Owned Blackwell TC `moe_down` (`256T`, `3.6 KB` SMEM `y_q[10][640]` + `32 B`
/// `w_ldg_v8` `LDG.256` + `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`):
/// - Every CTA (`bx in 0..376`) owns `6..7` complete output rows (`r_start..r_end` of `2,560`,
///   `97.26%` CTA balance, padded to one `N = 8` TC tile -> `0` idle CTAs, `0` global atomics,
///   `0` `d_down_k1` partial traffic).
/// - Stages all `100` `(e, ki)` compact `32 B` `A` rows (`3,200 B`) + `4 B` `SFA` scales (`400 B`)
///   = `3.6 KB` once, then partitions the `100` `(e, ki)` tiles cleanly across `8` warps (`12..13`
///   tiles/warp, `4` consecutive `(e, ki)` tiles per `w_ldg_v8` `LDG.256` wave with `0`-conflict
///   1-bit XOR-swizzled `warp_b_s` + `ldmatrix.m8n8.x2` + fresh `mma(0.0)`).
/// - Reduces `ki = 0..10` (`add.f32`) and `e = 0..10` (`fma.rn.f32`) in exact ascending order
///   matching `run_verify_union64` bit-for-bit (`0-ULP` parity), adds `sh_out[row] * sigmoid(gate)`
///   via `fma.rn.f32`, and writes `d_mlp_out[row]` once.
#[inline(always)]
unsafe fn moe_down_streamk_dec_256t(
    mut sm_s: u32,
    mut wt_u: u64,
    mut args_u: u64,
    mut l_u: u32,
    mut bx: u32,
    mut tid: u32,
) {
    const OFF_A: u32 = 0; // 3,200 B: [100][32 B] y_q codes
    const OFF_SFA: u32 = 3200; // 400 B: [100] u32 y_q scales (3.6 KB total y_q)
    const OFF_WEFF: u32 = 3680; // 40 B: [10] f32 (rw[e] * wsd[exp])
    const OFF_PART: u32 = 3720; // 3,200 B: [8][100] f32 (padded N=8 rows x 100 (e,ki))
    const OFF_B: u32 = 6928; // 8,192 B: [8 warps][1,024 B] XOR-swizzled B scratch (16 B aligned)
    const _: () = assert!(
        OFF_PART >= OFF_WEFF + 40
            && OFF_B >= OFF_PART + 8 * 100 * 4
            && OFF_B % 16 == 0
            && 15 + (OFF_B as usize) + 8 * 1024 <= super::fused::ARENA_W_MOE_DOWN.1 * 4,
        "moe_down row-owned TC SMEM exceeded ARENA_W_MOE_DOWN"
    );

    unsafe {
        ptx_asm!(
            "",
            inout("+r") sm_s,
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") l_u,
            inout("+r") bx,
            inout("+r") tid,
            clobber("memory"),
        );
    }

    let r_start = (bx * 2560) / (FUSED_CTAS as u32);
    let r_end = ((bx + 1) * 2560) / (FUSED_CTAS as u32);
    let n_rows = r_end - r_start; // 6 or 7 (<= 8 -> fits one N=8 mma.m16n8k64 tile)

    let sh_a_s = sm_s + OFF_A;
    let sh_sfa_s = sm_s + OFF_SFA;
    let sh_weff_s = sm_s + OFF_WEFF;
    let sh_part_s = sm_s + OFF_PART;

    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w4 = unsafe { *wt.add(wb + super::MG_W_T2C) as *const u8 };
    let w_scale = unsafe { *wt.add(wb + super::MG_W_T2S) as *const u8 };

    // 1. Pre-issue Waves 0..2 `w_ldg_v8` (`LDG.256`, `96%` of CTA weights = `48.4 KB/SM` in flight)
    //    BEFORE `y_q` SMEM staging + `sync_threads()` using per-warp `slot_map[0..10]` in registers
    //    so opening weight DRAM RTT overlaps activation staging and barrier latency.
    let warp = tid >> 5;
    let lane = tid & 31;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let row_active = ri < n_rows;

    let slot_map = unsafe { ap_at::<i32>(args_u, A_SLOT_MAP) };
    let exp_lane: u32 = if lane < 10 {
        unsafe { (*slot_map.add(lane as usize)).clamp(0, 511) as u32 }
    } else {
        0u32
    };

    let (w4_lane, ws_lane) = if row_active {
        let r_lane = r_start + ri;
        let colblk_k0 = (r_lane >> 6) * 10;
        let r_in_blk = r_lane & 63;
        let row_w = colblk_k0 * 2048 + (r_in_blk << 5);
        let row_s = colblk_k0 * 256 + (r_in_blk << 2);
        unsafe { (w4.add(row_w as usize), w_scale.add(row_s as usize)) }
    } else {
        (w4, w_scale)
    };
    let w32_ok = ((w4 as usize) & 31) == 0;

    macro_rules! load_md_lane {
        ($active:expr, $ek:expr) => {{
            let ek_u: u32 = $ek;
            let e = (ek_u * 6_554) >> 16;
            let ki = ek_u - e * 10;
            // Convergent warp-wide broadcast of `exp_id` before `$active` branch.
            let exp_id = unsafe { shfl_idx_u32_md(exp_lane, e) };
            if $active {
                let w_off = exp_id * 819_200 + (ki << 11);
                let s_off = exp_id * 102_400 + (ki << 8);
                let wp = unsafe { w4_lane.add(w_off as usize) };
                let cw = if w32_ok {
                    unsafe { super::w_ldg_v8(wp as *const u32) }
                } else {
                    let (u0, u1, u2, u3) = unsafe { super::w_ldg_v4(wp as *const u32) };
                    let (u4, u5, u6, u7) = unsafe { super::w_ldg_v4(wp.add(16) as *const u32) };
                    (u0, u1, u2, u3, u4, u5, u6, u7)
                };
                let sfb = unsafe { ld_nc_u32_md(ws_lane.add(s_off as usize) as *const u32) };
                (cw, sfb)
            } else {
                ((0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32), 0u32)
            }
        }};
    }

    let ek0_base = warp << 2;
    let ek1_base = 32 + ek0_base;
    let ek2_base = 64 + ek0_base;

    let (cw0, sfb0) = load_md_lane!(row_active, ek0_base + sub_t);
    let (cw1, sfb1) = load_md_lane!(row_active, ek1_base + sub_t);
    let (cw2, sfb2) = load_md_lane!(row_active, ek2_base + sub_t);

    // 2. Stage 3.6 KB `y_q[10][640]` (3,200 B A_A4 + 400 B A_A_SCALE) + `w_eff[10]` under Waves 0..2 RTT.
    if tid < 200 {
        let a4 = unsafe { ap_at::<u8>(args_u, A_A4) };
        let (v0, v1, v2, v3) =
            unsafe { super::ld_v4_u32(a4.add((tid as usize) * 16) as *const u32) };
        unsafe {
            super::sts_v4_u32_s(sh_a_s + (tid << 4), v0, v1, v2, v3);
        }
    }
    if tid < 100 {
        let a_scale = unsafe { ap_at::<u8>(args_u, A_A_SCALE) };
        let sfa_w = unsafe { ld_global_u32_md(a_scale.add((tid as usize) * 4) as *const u32) };
        unsafe {
            st_shared_u32(sh_sfa_s + (tid << 2), sfa_w);
        }
    }
    if tid < 10 {
        unsafe {
            let rw = ap_at::<f32>(args_u, A_RW);
            let wsd = *wt.add(wb + super::MG_W_WS2) as *const f32;
            let raw_exp = *slot_map.add(tid as usize);
            let w_eff = if raw_exp >= 0 && raw_exp < 512 {
                *rw.add(tid as usize) * *wsd.add(raw_exp as usize)
            } else {
                0.0f32
            };
            st_shared_f32(sh_weff_s + (tid << 2), w_eff);
        }
    }
    thread::sync_threads();

    let warp_b_s = sm_s + OFF_B + (warp << 10);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_c_off = (lane & 3) << 2;

    // 3. Stage Wave 0 into `warp_b_s` (freeing `cw0`), issue Wave 3 (`ek = 96..100` on warps 0..3),
    //    then execute all 12..13 Blackwell TC `mma.m16n8k64` tiles per warp.
    unsafe {
        store_md_wave4_b(warp_b_s, lane, cw0);
    }
    let (cw3, sfb3) = if warp < 4 {
        load_md_lane!(lane < n_rows, 96 + warp)
    } else {
        ((0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32), 0u32)
    };

    unsafe {
        mma_md_wave4_tc(
            sh_a_s, sh_sfa_s, sh_part_s, warp_b_s, b_ld_off, a_c_off, lane, ek0_base, sfb0,
        );
        store_md_wave4_b(warp_b_s, lane, cw1);
        mma_md_wave4_tc(
            sh_a_s, sh_sfa_s, sh_part_s, warp_b_s, b_ld_off, a_c_off, lane, ek1_base, sfb1,
        );
        store_md_wave4_b(warp_b_s, lane, cw2);
        mma_md_wave4_tc(
            sh_a_s, sh_sfa_s, sh_part_s, warp_b_s, b_ld_off, a_c_off, lane, ek2_base, sfb2,
        );
        if warp < 4 {
            store_md_wave1_b(warp_b_s, lane, cw3);
            let sfb3_b = shfl_idx_u32_md(sfb3, lane >> 2);
            mma_md_tile_tc(
                sh_a_s,
                sh_sfa_s,
                sh_part_s,
                warp_b_s,
                b_ld_off,
                a_c_off,
                lane,
                96 + warp,
                sfb3_b,
            );
        }
        thread::sync_threads();
    }

    // 4. Fixed-order `ki = 0..10` (`add.f32`) and `e = 0..10` (`fma.rn.f32`) reduction per owned
    //    row (1 warp per row, 0-ULP verify parity) + single write to `final_out[row]`
    //    (`0` atomics, `0` `d_down_k1` partial traffic).
    if warp < n_rows {
        let mut e_sum = 0.0f32;
        let mut w_lane = 0.0f32;
        if lane < 10 {
            // Partial layout: `[ri][ek = e * 10 + ki]` -> lane `e` owns 10 contiguous `ki` floats
            // (lanes 0..9 hit distinct banks `0,10,20,30,8,18,28,6,16,26`, 0 bank conflicts).
            let e_base_s = sh_part_s + ((warp * 100 + lane * 10) << 2);
            let mut ki = 0u32;
            while ki < 10 {
                e_sum += unsafe { ld_shared_f32(e_base_s + (ki << 2)) };
                ki += 1;
            }
            w_lane = unsafe { ld_shared_f32(sh_weff_s + (lane << 2)) };
        }
        let mut total = 0.0f32;
        let mut e = 0u32;
        while e < 10 {
            let a_e = unsafe { shfl_idx_f32_dn(e_sum, e) };
            let w_e = unsafe { shfl_idx_f32_dn(w_lane, e) };
            total = unsafe { fma_rn_f32_md(w_e, a_e, total) };
            e += 1;
        }
        if lane == 0 {
            let row = (r_start + warp) as usize;
            let sh_out = unsafe { ap_at::<f32>(args_u, A_SH_OUT) };
            let gate_scalar = unsafe { ap_at::<f32>(args_u, A_GATE_SCALAR) };
            let final_out = unsafe { ap_at::<f32>(args_u, A_FINAL_OUT) };
            let sg = sigmoid(unsafe { *gate_scalar });
            let sh = unsafe { *sh_out.add(row) };
            unsafe {
                *final_out.add(row) = fma_rn_f32_md(sh, sg, total);
            }
        }
    }
}

/// Stage-7 `S7-F5` disjoint `d_moe_nctr` key slots (`keys 512..605`, strictly above `0..480`
/// legacy/prefill/verify keys and well below `d_moe_nctr` capacity `17,920` keys).
const S7_F5_CTR_BASE_DN: usize = 512;
const S7_F5_KEY_EXP_GEN_DN: usize = S7_F5_CTR_BASE_DN + 14; // 526..536 (10 expert ready gens)
const S7_F5_KEY_TILE_ARR_DN: usize = S7_F5_CTR_BASE_DN + 24; // 536..600 (64 tile counters, target 51)
const S7_F5_KEY_GEN_DN: usize = S7_F5_CTR_BASE_DN + 92; // 604 (monotonic per-call S7-F5 gen)

const _: () = assert!(
    S7_F5_KEY_EXP_GEN_DN == 526
        && S7_F5_KEY_TILE_ARR_DN == 536
        && S7_F5_KEY_GEN_DN == 604
        && (S7_F5_KEY_GEN_DN + 1) * 16 <= 286_720,
    "S7-F5 moe_down counter key map mismatch or overflow"
);

#[inline(always)]
unsafe fn ld_cg_f32_dn(p: *const f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn st_cg_f32_dn(p: *mut f32, v: f32) {
    unsafe {
        ptx_asm!("st.global.cg.f32 [%0], %1;", in("l") p, in("f") v, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ld_cg_u32_dn(p: *const u32) -> u32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.global.cg.u32 %0, [%1];", out("=r") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn ld_cg_i32_dn(p: *const i32) -> i32 {
    let v: i32;
    unsafe {
        ptx_asm!("ld.global.cg.s32 %0, [%1];", out("=r") v, in("l") p);
    }
    v
}

#[inline(always)]
unsafe fn ld_cg_v4_u32_dn(p: *const u32) -> (u32, u32, u32, u32) {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    unsafe {
        ptx_asm!(
            "ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") p,
        );
    }
    (a, b, c, d)
}

#[inline(always)]
unsafe fn st_relaxed_gpu_u64_dn(p: *mut u64, v: u64) {
    unsafe {
        ptx_asm!(
            "st.relaxed.gpu.global.u64 [%0], %1;",
            in("l") p,
            in("l") v,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn sts_v2_u64_s_dn(saddr: u32, a: u64, b: u64) {
    unsafe {
        ptx_asm!(
            "st.shared.v2.b64 [%0], {%1,%2};",
            in("r") saddr,
            in("l") a,
            in("l") b,
            clobber("memory"),
        );
    }
}

/// Dump 2 B-tiles (`16 lanes x 32 B = 512 B`, either `sub_t in 0..2` or `sub_t in 2..4`) from
/// `w_ldg_v4_u64` registers into per-warp `512 B` XOR-swizzled scratch `warp_b_s`.
#[inline(always)]
unsafe fn store_md_wave2_b_s7(
    warp_b_s: u32,
    lane: u32,
    cw: (u64, u64, u64, u64),
    hi_half: bool,
) {
    if !hi_half {
        if lane < 16 {
            let swz = (lane & 4) << 2;
            let dst_b = warp_b_s + (lane << 5);
            unsafe {
                sts_v2_u64_s_dn(dst_b + swz, cw.0, cw.1);
                sts_v2_u64_s_dn(dst_b + (swz ^ 16), cw.2, cw.3);
            }
        }
    } else if lane >= 16 {
        let ll = lane & 15;
        let swz = (ll & 4) << 2;
        let dst_b = warp_b_s + (ll << 5);
        unsafe {
            sts_v2_u64_s_dn(dst_b + swz, cw.0, cw.1);
            sts_v2_u64_s_dn(dst_b + (swz ^ 16), cw.2, cw.3);
        }
    }
    unsafe {
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Evaluate one single-expert `(n8_loc, ki)` Blackwell TC `mma.m16n8k64` tile against staged
/// `320 B` `y_q[e]` and XOR-swizzled `tile_b_s`, storing M-row-0 outputs `d0, d1` into
/// `sh_part_s[(n8_loc * 8 + ri) * 10 + ki]`.
#[inline(always)]
unsafe fn mma_md_tile_tc_s7(
    sh_a_s: u32,
    sh_sfa_s: u32,
    sh_part_s: u32,
    tile_b_s: u32,
    b_ld_off: u32,
    a_c_off: u32,
    lane: u32,
    n8_loc: u32,
    ki: u32,
    sfb: u32,
) {
    let a_s = sh_a_s + (ki << 5) + a_c_off;
    let a0 = unsafe { ld_shared_u32(a_s) };
    let a2 = unsafe { ld_shared_u32(a_s + 16) };
    let a1 = a0;
    let a3 = a2;
    let sfa = unsafe { ld_shared_u32(sh_sfa_s + (ki << 2)) };

    let b_addr = tile_b_s + b_ld_off;
    let b0: u32;
    let b1: u32;
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
            out("=r") b0,
            out("=r") b1,
            in("r") b_addr,
        );
    }

    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
            inout("+f") d0,
            inout("+f") d1,
            inout("+f") d2,
            inout("+f") d3,
            in("r") a0,
            in("r") a1,
            in("r") a2,
            in("r") a3,
            in("r") b0,
            in("r") b1,
            in("r") sfa,
            in("h") 0u16,
            in("h") 0u16,
            in("r") sfb,
            in("h") 0u16,
            in("h") 0u16,
        );
    }

    if lane < 4 {
        let ri0 = lane << 1;
        let r0 = (n8_loc << 3) + ri0;
        unsafe {
            st_shared_f32(sh_part_s + ((r0 * 10 + ki) << 2), d0);
            st_shared_f32(sh_part_s + (((r0 + 1) * 10 + ki) << 2), d1);
        }
    }
}

/// Evaluate up to 4 `(n8_loc, ki)` tasks of one pre-loaded wave (`wave_base..wave_base+4`) using
/// two `512 B` half-passes (`t = 0..2`, then `t = 2..4`), keeping `run_s7_f5_down_expert` SMEM
/// at `7,424 B <= 10,240 B`.
#[inline(always)]
unsafe fn mma_md_wave4_half2_s7(
    sh_a_s: u32,
    sh_sfa_s: u32,
    sh_part_s: u32,
    warp_b_s: u32,
    b_ld_off: u32,
    a_c_off: u32,
    lane: u32,
    wave_base: u32,
    n_tasks: u32,
    cw: (u64, u64, u64, u64),
    sfb_raw: u32,
) {
    if wave_base >= n_tasks {
        return;
    }
    let sfb_row = lane >> 2;
    unsafe {
        store_md_wave2_b_s7(warp_b_s, lane, cw, false);
    }
    let mut t = 0u32;
    while t < 2 {
        let task = wave_base + t;
        if task < n_tasks {
            let n8_loc = (task * 6_554) >> 16;
            let ki = task - n8_loc * 10;
            let sfb = unsafe { shfl_idx_u32_md(sfb_raw, (t << 3) | sfb_row) };
            unsafe {
                mma_md_tile_tc_s7(
                    sh_a_s,
                    sh_sfa_s,
                    sh_part_s,
                    warp_b_s + (t << 8),
                    b_ld_off,
                    a_c_off,
                    lane,
                    n8_loc,
                    ki,
                    sfb,
                );
            }
        }
        t += 1;
    }
    unsafe {
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
    if wave_base + 2 < n_tasks {
        unsafe {
            store_md_wave2_b_s7(warp_b_s, lane, cw, true);
        }
        let mut t2 = 0u32;
        while t2 < 2 {
            let task = wave_base + 2 + t2;
            if task < n_tasks {
                let n8_loc = (task * 6_554) >> 16;
                let ki = task - n8_loc * 10;
                let sfb = unsafe { shfl_idx_u32_md(sfb_raw, ((2 + t2) << 3) | sfb_row) };
                unsafe {
                    mma_md_tile_tc_s7(
                        sh_a_s,
                        sh_sfa_s,
                        sh_part_s,
                        warp_b_s + (t2 << 8),
                        b_ld_off,
                        a_c_off,
                        lane,
                        n8_loc,
                        ki,
                        sfb,
                    );
                }
            }
            t2 += 1;
        }
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
    }
}

/// Stage-7 `S7-F5` self-closing 40-row tile finalizer (`tile_t in 0..64`, called by whichever CTA
/// delivers the 51st arrival = `10*5` `moe_down` + `1` `moe_shdown` on `KEY_TILE_ARR + tile_t`).
/// Reduces `e = 0..10` in exact ascending `fma.rn.f32` order (`0`-ULP bit-exact vs
/// `moe_down_streamk_dec_256t` & `run_verify_union64`) and adds `sh_out[r] * sigmoid(gate_scalar)`.
/// When `tile_t == 0`, `tid == 0` advances `KEY_S7_F5_GEN` by `+1` (strictly after all 376 CTAs
/// have already read `KEY_S7_F5_GEN` in Phase 1).
#[inline(always)]
pub(crate) unsafe fn finalize_tile40_s7_f5(
    mut args_u: u64,
    mut wt_u: u64,
    mut l_u: u32,
    mut tid: u32,
    mut sh_weff_s: u32,
    mut tile_t: u32,
) {
    unsafe {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+r") l_u,
            inout("+r") tid,
            inout("+r") sh_weff_s,
            inout("+r") tile_t,
            clobber("memory"),
        );
    }
    if tid < 10 {
        unsafe {
            let wt = wt_u as *const u64;
            let wb = (l_u as usize) * super::MG_W_STRIDE;
            let slot_map = ap_at::<i32>(args_u, A_SLOT_MAP);
            let rw = ap_at::<f32>(args_u, A_RW);
            let wsd = *wt.add(wb + super::MG_W_WS2) as *const f32;
            let raw_exp = ld_cg_i32_dn(slot_map.add(tid as usize));
            let w_eff = if raw_exp >= 0 && raw_exp < 512 {
                ld_cg_f32_dn(rw.add(tid as usize)) * *wsd.add(raw_exp as usize)
            } else {
                0.0f32
            };
            st_shared_f32(sh_weff_s + (tid << 2), w_eff);
        }
    }
    if tile_t == 0 && tid == 0 {
        unsafe {
            let nctr = ap_at::<u64>(args_u, A_NCTR);
            atom_release_u64_dn(nctr.add(S7_F5_KEY_GEN_DN * 16), 1);
        }
    }
    thread::sync_threads();
    if tid < 40 {
        let r = (tile_t * 40 + tid) as usize;
        let exp_part = unsafe { ap_at::<f32>(args_u, A_DOWN16) };
        let mut total = 0.0f32;
        let mut e = 0u32;
        while e < 10 {
            let a_e = unsafe { ld_cg_f32_dn(exp_part.add((e as usize) * 2560 + r)) };
            let w_e = unsafe { ld_shared_f32(sh_weff_s + (e << 2)) };
            total = unsafe { fma_rn_f32_md(w_e, a_e, total) };
            e += 1;
        }
        let sh = unsafe { ld_cg_f32_dn(ap_at::<f32>(args_u, A_SH_OUT).add(r)) };
        let sg = sigmoid(unsafe { ld_cg_f32_dn(ap_at::<f32>(args_u, A_GATE_SCALAR)) });
        unsafe {
            *ap_at::<f32>(args_u, A_FINAL_OUT).add(r) = fma_rn_f32_md(sh, sg, total);
        }
    }
    thread::sync_threads();
}

#[inline(always)]
unsafe fn prefetch_l2_dn(p: *const u8) {
    unsafe {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p);
    }
}

#[inline(always)]
unsafe fn prefetch_l2_evict_last_dn(p: *const u8) {
    unsafe {
        ptx_asm!("prefetch.global.L2::evict_last [%0];", in("l") p);
    }
}

/// Stage-7E `S7-F5` per-expert `moe_down` worker (`35` CTAs `lcta in 0..35` per expert `e in 0..10`):
/// - Paired Heavy-GU / Light-Down partition (`5 x 8 + 10 x 10 + 20 x 9 = 320` `N=8` tiles = `2,560`
///   rows -> `77.8–80.6 KB/CTA` combined GU+Down, matching `26` `shdown` CTAs `79.2 KB` at `96.76%`!).
/// - Pre-issues Waves `0..2` (`<= 96` tiles via `w_ldg_v4_u64`) BEFORE polling `KEY_EXP_GEN + e`,
///   and on `10`-`n8` CTAs (`100` tasks) issues the `4`-task Wave `3` on `warp == 0` right after Wave 0
///   compute reusing `(cw0, sfb0)` GPRs (`+0` peak GPRs, `7,759 B <= 10,240 B` SMEM).
#[inline(always)]
pub(crate) unsafe fn run_s7_f5_down_expert(cx: &Ctx, l: u32, e: u32, lcta: u32, my_gen: u64) {
    const OFF_A: u32 = 0; // 320 B: [10][32 B] y_q[e] codes
    const OFF_SFA: u32 = 320; // 40 B: [10] u32 y_q[e] scales
    const OFF_WEFF: u32 = 368; // 40 B: [10] f32 w_eff for finalize_tile40_s7_f5
    const OFF_FLAG: u32 = 408; // 4 B: win_mask broadcast
    const OFF_PART: u32 = 416; // 3,200 B: [10 * 8][10] f32 partials
    const OFF_B: u32 = 3648; // 4,096 B: [8 warps][512 B] XOR-swizzled B scratch (16 B aligned)
    const _: () = assert!(
        OFF_WEFF >= OFF_SFA + 40
            && OFF_FLAG >= OFF_WEFF + 40
            && OFF_PART >= OFF_FLAG + 4
            && OFF_B >= OFF_PART + 10 * 8 * 10 * 4
            && OFF_B % 16 == 0
            && 15 + (OFF_B as usize) + 8 * 512 <= 10_240
            && 15 + (OFF_B as usize) + 8 * 512 <= super::fused::ARENA_W_MOE_DOWN.1 * 4,
        "S7E S7-F5 moe_down SMEM exceeded 10,240 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(unsafe { cx.sh_f32(0) } as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut l_u = l;
    let mut e_u = e;
    let mut lcta_u = lcta;
    let mut tid = cx.tid as u32;
    let mut gen_u = my_gen;
    unsafe {
        ptx_asm!(
            "",
            inout("+r") sm_s,
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+r") l_u,
            inout("+r") e_u,
            inout("+r") lcta_u,
            inout("+r") tid,
            inout("+l") gen_u,
            clobber("memory"),
        );
    }

    let (n8_s, n_n8) = if lcta_u < 5 {
        (lcta_u << 3, 8u32)
    } else if lcta_u < 15 {
        (40 + (lcta_u - 5) * 10, 10u32)
    } else {
        (140 + (lcta_u - 15) * 9, 9u32)
    };
    let n_tasks = n_n8 * 10; // 80, 90, or 100

    let warp = tid >> 5;
    let lane = tid & 31;
    let sub_t = lane >> 3;
    let ri = lane & 7;

    let raw_exp = unsafe { ld_cg_i32_dn(ap_at::<i32>(args_u, A_SLOT_MAP).add(e_u as usize)) };
    let exp_id = raw_exp.clamp(0, 511) as u32;

    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w4_raw = unsafe { *wt.add(wb + super::MG_W_T2C) as *const u8 };
    let ws_raw = unsafe { *wt.add(wb + super::MG_W_T2S) as *const u8 };
    let w32_ok = ((w4_raw as usize) & 31) == 0;
    let w4_exp = unsafe { w4_raw.add((exp_id as usize) * 819_200) };
    let ws_exp = unsafe { ws_raw.add((exp_id as usize) * 102_400) };

    macro_rules! load_s7_md_wave {
        ($w_idx:expr) => {{
            let task = ($w_idx) * 32 + (warp << 2) + sub_t;
            if task < n_tasks {
                let n8_loc = (task * 6_554) >> 16;
                let ki = task - n8_loc * 10;
                let r_lane = ((n8_s + n8_loc) << 3) + ri;
                let colblk_k0 = (r_lane >> 6) * 10;
                let r_in_blk = r_lane & 63;
                let w_off = (colblk_k0 + ki) * 2048 + (r_in_blk << 5);
                let s_off = (colblk_k0 + ki) * 256 + (r_in_blk << 2);
                let wp = unsafe { w4_exp.add(w_off as usize) };
                let l2_ef = unsafe { l2_policy_evict_first_dn() };
                let cw = if w32_ok {
                    unsafe { w_ldg_v4_u64_l2hint_dn(wp as *const u32, l2_ef) }
                } else {
                    let (q0, q1) = unsafe { w_ldg_b128_l2hint_dn(wp as *const u32, l2_ef) };
                    let (q2, q3) = unsafe { w_ldg_b128_l2hint_dn(wp.add(16) as *const u32, l2_ef) };
                    (q0, q1, q2, q3)
                };
                let sfb = unsafe {
                    ld_nc_u32_l2hint_dn(ws_exp.add(s_off as usize) as *const u32, l2_ef)
                };
                (cw, sfb)
            } else {
                ((0u64, 0u64, 0u64, 0u64), 0u32)
            }
        }};
    }

    // 1. Pre-issue Waves 0..2 (`96` tasks) + zero-GPR L2 prefetch of Wave 3 (`tasks 96..100` on
    //    `warp == 0`) BEFORE polling `KEY_EXP_GEN + e` (100% of CTA weights = `57.6 KB/SM` in flight).
    let (cw0, sfb0) = load_s7_md_wave!(0u32);
    let (cw1, sfb1) = load_s7_md_wave!(1u32);
    let (cw2, sfb2) = load_s7_md_wave!(2u32);
    if n_tasks > 96 && warp == 0 && (ri & 3) == 0 {
        let task = 96u32 + sub_t;
        if task < n_tasks {
            let n8_loc = (task * 6_554) >> 16;
            let ki = task - n8_loc * 10;
            let r_lane = ((n8_s + n8_loc) << 3) + ri;
            let colblk_k0 = (r_lane >> 6) * 10;
            let r_in_blk = r_lane & 63;
            prefetch_l2_dn(unsafe {
                w4_exp.add(((colblk_k0 + ki) * 2048 + (r_in_blk << 5)) as usize)
            });
            if ri == 0 {
                prefetch_l2_dn(unsafe {
                    ws_exp.add(((colblk_k0 + ki) * 256 + (r_in_blk << 2)) as usize)
                });
            }
        }
    }

    // 2. Wait for all 10 `moe_gu` buckets of expert `e` to finish writing `y_q[e, 0..10]`.
    if tid == 0 {
        let nctr = unsafe { ap_at::<u64>(args_u, A_NCTR) };
        let exp_gen_p = unsafe { nctr.add((S7_F5_KEY_EXP_GEN_DN + e_u as usize) * 16) };
        while unsafe { super::ld_relaxed_gpu_u64(exp_gen_p as *const u64) } != gen_u {}
    }
    unsafe {
        thread::sync_threads();
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
    }

    // 3. Stage `360 B` `y_q[e, 0..10]` (`320 B` codes + `40 B` scales) into SMEM.
    let sh_a_s = sm_s + OFF_A;
    let sh_sfa_s = sm_s + OFF_SFA;
    let sh_weff_s = sm_s + OFF_WEFF;
    let sh_flag_s = sm_s + OFF_FLAG;
    let sh_part_s = sm_s + OFF_PART;
    if tid < 20 {
        let a4 = unsafe { ap_at::<u8>(args_u, A_A4).add((e_u as usize) * 320 + (tid as usize) * 16) };
        let (v0, v1, v2, v3) = unsafe { ld_cg_v4_u32_dn(a4 as *const u32) };
        unsafe {
            super::sts_v4_u32_s(sh_a_s + (tid << 4), v0, v1, v2, v3);
        }
    }
    if tid < 10 {
        let asc =
            unsafe { ap_at::<u8>(args_u, A_A_SCALE).add((e_u as usize) * 40 + (tid as usize) * 4) };
        let sfa_w = unsafe { ld_cg_u32_dn(asc as *const u32) };
        unsafe {
            st_shared_u32(sh_sfa_s + (tid << 2), sfa_w);
        }
    }
    thread::sync_threads();

    // 4. Execute Waves 0..2 (+ Wave 3 `tasks 96..100` on `warp == 0` reusing `cw0/sfb0` regs) via TC.
    let warp_b_s = sm_s + OFF_B + (warp << 9);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_c_off = (lane & 3) << 2;
    let w_off = warp << 2;
    unsafe {
        mma_md_wave4_half2_s7(
            sh_a_s, sh_sfa_s, sh_part_s, warp_b_s, b_ld_off, a_c_off, lane, w_off, n_tasks, cw0,
            sfb0,
        );
    }
    let (cw3, sfb3) = if n_tasks > 96 && warp == 0 {
        load_s7_md_wave!(3u32)
    } else {
        ((0u64, 0u64, 0u64, 0u64), 0u32)
    };
    unsafe {
        mma_md_wave4_half2_s7(
            sh_a_s,
            sh_sfa_s,
            sh_part_s,
            warp_b_s,
            b_ld_off,
            a_c_off,
            lane,
            32 + w_off,
            n_tasks,
            cw1,
            sfb1,
        );
        mma_md_wave4_half2_s7(
            sh_a_s,
            sh_sfa_s,
            sh_part_s,
            warp_b_s,
            b_ld_off,
            a_c_off,
            lane,
            64 + w_off,
            n_tasks,
            cw2,
            sfb2,
        );
        if n_tasks > 96 && warp == 0 {
            mma_md_wave4_half2_s7(
                sh_a_s,
                sh_sfa_s,
                sh_part_s,
                warp_b_s,
                b_ld_off,
                a_c_off,
                lane,
                96u32,
                n_tasks,
                cw3,
                sfb3,
            );
        }
        thread::sync_threads();
    }

    // 5. Exact ascending `ki = 0..10` reduction per owned row -> L2-hot `d_down_k1[e * 2560 + r]`.
    let n_rows = n_n8 << 3;
    if tid < n_rows {
        let base_s = sh_part_s + ((tid * 10) << 2);
        let mut acc = 0.0f32;
        let mut ki = 0u32;
        while ki < 10 {
            acc += unsafe { ld_shared_f32(base_s + (ki << 2)) };
            ki += 1;
        }
        let exp_part = unsafe { ap_at::<f32>(args_u, A_DOWN16) };
        let r = ((n8_s << 3) + tid) as usize;
        unsafe {
            st_cg_f32_dn(exp_part.add((e_u as usize) * 2560 + r), acc);
        }
    }
    thread::sync_threads();

    // 6. Self-closing 64-tile arrival (`50` moe_down + `1` moe_shdown = `51` per 40-row tile).
    let n8_e = n8_s + n_n8;
    let t_lo = (n8_s * 13_108) >> 16; // n8_s / 5, exact for 0..320
    let t_hi = ((n8_e - 1) * 13_108) >> 16; // (n8_e - 1) / 5
    if tid == 0 {
        let nctr = unsafe { ap_at::<u64>(args_u, A_NCTR) };
        let mut win_mask = 0u32;
        let mut t = t_lo;
        while t <= t_hi {
            let t5 = t * 5;
            let lo = if t5 > n8_s { t5 } else { n8_s };
            let t5_hi = t5 + 5;
            let hi = if t5_hi < n8_e { t5_hi } else { n8_e };
            let k_t = (hi - lo) as u64;
            let slot = unsafe { nctr.add((S7_F5_KEY_TILE_ARR_DN + t as usize) * 16) };
            let old = unsafe { atom_release_u64_dn(slot, k_t) };
            if old + k_t == 51 {
                unsafe {
                    st_relaxed_gpu_u64_dn(slot, 0);
                }
                win_mask |= 1u32 << (t - t_lo);
            }
            t += 1;
        }
        unsafe {
            st_shared_u32(sh_flag_s, win_mask);
        }
    }
    thread::sync_threads();
    let win_mask = unsafe { ld_shared_u32(sh_flag_s) };
    if win_mask != 0 {
        unsafe {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        }
        let mut j = 0u32;
        while j < 3 {
            if ((win_mask >> j) & 1) != 0 {
                unsafe {
                    finalize_tile40_s7_f5(args_u, wt_u, l_u, tid, sh_weff_s, t_lo + j);
                }
            }
            j += 1;
        }
    }
}

#[inline(always)]
pub unsafe fn run(cx: &Ctx, l: u32) {
    let n = unsafe { cx.a64(A_N) as i32 };
    let split_k = unsafe { cx.a64(A_SPLIT_K) as i32 };
    let k_iters = unsafe { (cx.a64(A_K) as i32) / 64 };

    if !cx.is_barrier_walk()
        && (split_k <= 0
            || k_iters <= 0
            || split_k > k_iters
            || n <= 0
            || (n as usize) != GRID.0 * COL_TILE_DEC
            || unsafe { cx.a64(A_SLOT_MAP) } == 0
            || unsafe { cx.a64(A_DOWN16) } == 0
            || unsafe { cx.a64(A_FINAL_OUT) } == 0
            || unsafe { cx.a64(A_NCTR) } == 0)
    {
        unsafe {
            ptx_asm!("trap;");
        }
    }

    let sm0 = unsafe { cx.sh_f32(0) as usize };
    let sm = ((sm0 + 15) & !15) as *mut u8;

    let gx = GRID.0 as u32;
    let gy = split_k as u32;
    let gz = GRID.2;
    let nv = (gx as usize) * (gy as usize) * gz;

    // PH3-N04 consumer drain + optional timer stamp (noopt_guard compliant).
    unsafe {
        cp_wait(0);
    }
    {
        const AKS_PH3_TIMER_MAGIC: u64 = 0x0000_0000_5048_3301;
        const A_AKS_PH3_ARM: usize = ARG_BASE + 40;
        const A_AKS_PH3_ARM_NAME: usize = ARG_BASE + 41;
        const A_AKS_PH3_TIMER_LINE: usize = ARG_BASE + 42;
        if unsafe { cx.a64(A_AKS_PH3_ARM) } == AKS_PH3_TIMER_MAGIC {
            let line = unsafe { cx.a64(A_AKS_PH3_TIMER_LINE) as *mut u8 };
            if !line.is_null() && cx.bx == 0 && cx.tid == 0 {
                unsafe {
                    let slot = line.add(((l as usize) & 63) * 64);
                    let stamp = slot.add(56) as *mut u64;
                    let prod = core::ptr::read_volatile(stamp);
                    core::ptr::write_volatile(stamp, 0u64);
                    if prod != 0 {
                        let t: u64;
                        ptx_asm!("mov.u64 %0, %%globaltimer;", out("=l") t);
                        ph3_emit(slot, cx.a64(A_AKS_PH3_ARM_NAME), t.wrapping_sub(prod));
                    }
                }
            }
        }
    }

    if !cx.is_barrier_walk() && n == 2560 && k_iters == 10 && split_k == 10 {
        unsafe {
            moe_down_streamk_dec_256t(
                shared::cvta_generic_to_shared_u32(sm as *const u8),
                cx.wt,
                cx.args,
                l,
                cx.bx as u32,
                cx.tid as u32,
            );
        }
        return;
    }

    if cx.tid < 64 && cx.bx < nv {
        let mut tid = cx.tid as u32;
        let mut vb = cx.bx as u32;
        let mut sm_u = sm as u64;
        let mut wt_u = cx.wt;
        let mut args_u = cx.args;
        let mut l_u = l;
        let mut n_u = n;
        let mut k_iters_u = k_iters;
        let mut split_k_u = split_k;
        let mut gx_u = gx;
        let mut gy_u = gy;
        let mut nv_u = nv as u32;
        unsafe {
            ptx_asm!(
                "",
                inout("+r") tid,
                inout("+r") vb,
                inout("+l") sm_u,
                inout("+l") wt_u,
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") n_u,
                inout("+r") k_iters_u,
                inout("+r") split_k_u,
                inout("+r") gx_u,
                inout("+r") gy_u,
                inout("+r") nv_u,
                clobber("memory"),
            );
        }
        let sm = sm_u as *mut u8;
        let n = n_u;
        let k_iters = k_iters_u;
        let split_k = split_k_u;
        let gx = gx_u;
        let gy = gy_u;
        let warp = (tid >> 5) as i32; // 0 or 1 (8 cols each)
        let lane = (tid & 31) as i32;
        let r0 = vb / gx;
        let mut ki = (if gy == 10 {
            r0 % 10
        } else if gy == 4 {
            r0 & 3
        } else {
            r0 % gy
        }) as i32;

        // NS = 4 cross-replay prologue (`pf = 0..3`).
        let mut pf_vb = vb;
        let mut pf_ki = ki;
        let mut pf = 0usize;
        while pf < NS - 1 {
            if pf_vb < nv_u {
                let ox_p = pf_vb % gx;
                let rp = pf_vb / gx;
                let m_p = if gy == 10 {
                    rp / 10
                } else if gy == 4 {
                    rp >> 2
                } else {
                    rp / gy
                };
                unsafe {
                    load_stage_md_dec(sm, wt_u, args_u, l_u, n, k_iters, tid, pf, ox_p, m_p, pf_ki);
                }
                let (nvb, nki) = step_cursor(
                    pf_vb as usize,
                    pf_ki,
                    nv_u as usize,
                    gx,
                    gy,
                    split_k,
                    k_iters,
                );
                pf_vb = nvb as u32;
                pf_ki = nki;
            }
            unsafe {
                cp_commit();
            }
            pf += 1;
        }

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut idx = 0usize;

        while vb < nv_u {
            unsafe {
                ptx_asm!(
                    "",
                    inout("+l") wt_u,
                    inout("+l") args_u,
                    inout("+r") l_u,
                    inout("+r") vb,
                    inout("+r") tid,
                    clobber("memory"),
                );
                cp_wait((NS - 2) as u32);
                cx.sync_n(64);
            }

            if pf_vb < nv_u {
                let ox_p = pf_vb % gx;
                let rp = pf_vb / gx;
                let m_p = if gy == 10 {
                    rp / 10
                } else if gy == 4 {
                    rp >> 2
                } else {
                    rp / gy
                };
                unsafe {
                    load_stage_md_dec(
                        sm,
                        wt_u,
                        args_u,
                        l_u,
                        n,
                        k_iters,
                        tid,
                        (idx + NS - 1) & 3,
                        ox_p,
                        m_p,
                        pf_ki,
                    );
                }
                let (nvb, nki) = step_cursor(
                    pf_vb as usize,
                    pf_ki,
                    nv_u as usize,
                    gx,
                    gy,
                    split_k,
                    k_iters,
                );
                pf_vb = nvb as u32;
                pf_ki = nki;
            }
            unsafe {
                cp_commit();
            }

            let cur = idx * STAGE_BYTES_DEC;
            let c_a = unsafe { sm.add(cur) };
            let c_b = unsafe { c_a.add(A_BYTES_DEC) };
            let c_fa = unsafe { c_b.add(B_BYTES_DEC) };
            let c_fb = unsafe { c_fa.add(SFA_BYTES_DEC) };

            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(unsafe {
                c_a.add((a_row_offset_of(lane) * 32 + a_column_byte_of(lane)) as usize) as *const u8
            });
            unsafe {
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                    out("=r") a0,
                    out("=r") a1,
                    out("=r") a2,
                    out("=r") a3,
                    in("r") a_addr,
                );
            }
            let sfa = unsafe {
                ld_shared_u32(shared::cvta_generic_to_shared_u32(
                    c_fa.add((sfa_row_of(lane) * 4) as usize) as *const u8,
                ))
            };

            let warp_sb = unsafe { c_b.add((warp * 256) as usize) };
            let b_addr = shared::cvta_generic_to_shared_u32(unsafe {
                warp_sb.add((b_row_offset_of(lane) * 32 + b_column_byte_of(lane)) as usize)
                    as *const u8
            });
            let b0: u32;
            let b1: u32;
            unsafe {
                ptx_asm!(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                    out("=r") b0,
                    out("=r") b1,
                    in("r") b_addr,
                );
            }
            let sfb = unsafe {
                ld_shared_u32(shared::cvta_generic_to_shared_u32(
                    c_fb.add((warp * 32 + sfb_row_of(lane) * 4) as usize) as *const u8,
                ))
            };
            unsafe {
                ptx_asm!(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                    inout("+f") acc0,
                    inout("+f") acc1,
                    inout("+f") acc2,
                    inout("+f") acc3,
                    in("r") a0,
                    in("r") a1,
                    in("r") a2,
                    in("r") a3,
                    in("r") b0,
                    in("r") b1,
                    in("r") sfa,
                    in("h") 0u16,
                    in("h") 0u16,
                    in("r") sfb,
                    in("h") 0u16,
                    in("h") 0u16,
                );
            }

            if ki + split_k >= k_iters {
                unsafe {
                    ptx_asm!(
                        "",
                        inout("+l") args_u,
                        inout("+r") vb,
                        inout("+r") tid,
                        clobber("memory"),
                    );
                }
                let ox = (vb % gx) as i32;
                let r1 = vb / gx;
                let (k_tile, m_block) = if gy == 10 {
                    ((r1 % 10) as i32, (r1 / 10) as i32)
                } else if gy == 4 {
                    ((r1 & 3) as i32, (r1 >> 2) as i32)
                } else {
                    ((r1 % gy) as i32, (r1 / gy) as i32)
                };

                let cta_col = ox * (COL_TILE_DEC as i32);
                let n_tile = cta_col + warp * 8;
                let ar = lane >> 2;
                let ac = (lane & 3) * 2;
                // Compact 1-row-per-(m_block, k_tile) storage: fits split_k <= 16 inside d_down_k1.
                let base0 = (m_block as usize * split_k as usize + k_tile as usize) * (n as usize);
                if ar == 0 && n_tile + ac + 1 < n {
                    unsafe {
                        let out = ap_at::<f32>(args_u, A_DOWN16);
                        st_v2_md(out.add(base0 + (n_tile + ac) as usize), acc0, acc1);
                    }
                }

                let flag = unsafe { sm.add(SM_BYTES) as *mut u32 };
                unsafe {
                    cx.sync_n(64);
                }
                if tid == 0 {
                    // Decode owns keys `100..259` (`(100 + ox) * 16`), disjoint from `S_MOE_GU`
                    // (`0..99`) and `P_MOE_DOWN` (`300..379` prefill / `400..479` verify).
                    let nctr = unsafe { ap_at::<u64>(args_u, A_NCTR) };
                    let bucket = unsafe { nctr.add((100 + ox as usize) * 16) };
                    let o = unsafe { cx.blob_add_acq_rel(bucket, 1) };
                    unsafe {
                        *flag = if split_k == 10 {
                            if o % 100 == 99 { 1 } else { 0 }
                        } else if split_k == 4 {
                            if o % 40 == 39 { 1 } else { 0 }
                        } else {
                            let arrivals = (GRID.2 * split_k as usize) as u64;
                            if o % arrivals == arrivals - 1 { 1 } else { 0 }
                        };
                    }
                }
                unsafe {
                    cx.sync_n(64);
                }
                if unsafe { *flag } != 0 {
                    unsafe {
                        ptx_asm!(
                            "",
                            inout("+l") wt_u,
                            inout("+l") args_u,
                            inout("+r") l_u,
                            inout("+r") vb,
                            inout("+r") tid,
                            clobber("memory"),
                        );
                    }
                    let ox_f = (vb % gx) as usize;
                    let nn = n as usize;
                    let spk = split_k as usize;
                    let w_buf = unsafe { sm.add(W_BUF_OFF_DEC) as *mut f32 };
                    if tid < 10 {
                        unsafe {
                            let slot_map = ap_at::<i32>(args_u, A_SLOT_MAP);
                            let rw = ap_at::<f32>(args_u, A_RW);
                            let wt = wt_u as *const u64;
                            let wb = l_u as usize * super::MG_W_STRIDE;
                            let wsd = *wt.add(wb + super::MG_W_WS2) as *const f32;
                            let exp = (*slot_map.add(tid as usize)).clamp(0, 511) as usize;
                            *w_buf.add(tid as usize) = *rw.add(tid as usize) * *wsd.add(exp);
                        }
                    }
                    if tid < 32 {
                        unsafe {
                            ptx_asm!("bar.warp.sync 0xffffffff;");
                        }
                    }
                    if tid < 4 {
                        let out = unsafe { ap_at::<f32>(args_u, A_DOWN16) };
                        let col = ox_f * COL_TILE_DEC + (tid as usize) * 4;
                        let mut t0 = 0.0f32;
                        let mut t1 = 0.0f32;
                        let mut t2 = 0.0f32;
                        let mut t3 = 0.0f32;
                        let mut e = 0usize;
                        while e < 10 {
                            let mut a0 = 0.0f32;
                            let mut a1 = 0.0f32;
                            let mut a2 = 0.0f32;
                            let mut a3 = 0.0f32;
                            let e_base = e * spk * nn + col;
                            let mut sp = 0usize;
                            while sp + 4 <= spk {
                                let v0 = unsafe { ld_v4_md(out.add(e_base + sp * nn)) };
                                let v1 = unsafe { ld_v4_md(out.add(e_base + (sp + 1) * nn)) };
                                let v2 = unsafe { ld_v4_md(out.add(e_base + (sp + 2) * nn)) };
                                let v3 = unsafe { ld_v4_md(out.add(e_base + (sp + 3) * nn)) };
                                a0 = (((a0 + v0[0]) + v1[0]) + v2[0]) + v3[0];
                                a1 = (((a1 + v0[1]) + v1[1]) + v2[1]) + v3[1];
                                a2 = (((a2 + v0[2]) + v1[2]) + v2[2]) + v3[2];
                                a3 = (((a3 + v0[3]) + v1[3]) + v2[3]) + v3[3];
                                sp += 4;
                            }
                            while sp < spk {
                                let v = unsafe { ld_v4_md(out.add(e_base + sp * nn)) };
                                a0 += v[0];
                                a1 += v[1];
                                a2 += v[2];
                                a3 += v[3];
                                sp += 1;
                            }
                            let w = unsafe { *w_buf.add(e) };
                            t0 += w * a0;
                            t1 += w * a1;
                            t2 += w * a2;
                            t3 += w * a3;
                            e += 1;
                        }
                        unsafe {
                            ptx_asm!(
                                "",
                                inout("+l") args_u,
                                inout("+f") t0,
                                inout("+f") t1,
                                inout("+f") t2,
                                inout("+f") t3,
                                clobber("memory"),
                            );
                        }
                        let sh_out = unsafe { ap_at::<f32>(args_u, A_SH_OUT) };
                        let gate_scalar = unsafe { ap_at::<f32>(args_u, A_GATE_SCALAR) };
                        let final_out = unsafe { ap_at::<f32>(args_u, A_FINAL_OUT) };
                        let sg = sigmoid(unsafe { *gate_scalar });
                        let sh = unsafe { ld_v4_md(sh_out.add(col)) };
                        unsafe {
                            super::st_v4_f32(
                                final_out.add(col),
                                t0 + sh[0] * sg,
                                t1 + sh[1] * sg,
                                t2 + sh[2] * sg,
                                t3 + sh[3] * sg,
                            );
                        }
                    }
                }

                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
                vb += FUSED_CTAS as u32;
                if vb < nv_u {
                    let r_next = vb / gx;
                    ki = (if gy == 10 {
                        r_next % 10
                    } else if gy == 4 {
                        r_next & 3
                    } else {
                        r_next % gy
                    }) as i32;
                }
            } else {
                ki += split_k;
            }
            idx = (idx + 1) & 3;
        }
    }

    unsafe {
        cp_wait(0);
    }
}

// ===========================================================================
// P_MOE_DOWN = 60: (32 cols, spk=2) prefill & verify twin.
// ===========================================================================
const QB: usize = super::fused::P_MOE_DOWN as usize * ARG_STRIDE;
const R_SLOT: usize = QB + 0;
const R_A4: usize = QB + 1;
const R_ASC: usize = QB + 2;
const R_RW: usize = QB + 3;
const R_PART: usize = QB + 4;
const R_OUT: usize = QB + 5;
const R_RES: usize = QB + 6;
const R_SH: usize = QB + 7;
const R_GATE: usize = QB + 8;
const R_NCTR: usize = QB + 9;
const R_K: usize = QB + 10;
const R_N: usize = QB + 11;
const R_SPK: usize = QB + 12;
const R_ROWS: usize = QB + 13;
/// Phase 2 `verify_block` optional active row count (`0` -> `rows`).
const R_LIVE_ROWS: usize = QB + 14;
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2, SID 60 `+15`):
/// bit 0 = `wide_bm64`, bit 1 = `wide_bm128`, bit 2 = `grouped_a4d_transposed`,
/// bit 3 = `tma_1d_enable`, bit 4 = `dk1_bf16`.
const R_WIDE_FLAGS: usize = QB + 15;

const PRE_NSEL: usize = GRID.2; // 10
const COL_TILE_PRE: usize = 32;
const GRID_PRE_X: usize = 2560 / COL_TILE_PRE; // 80
const COL_TILE_UNION: usize = 64;
const GRID_PRE_UNION_X: usize = 2560 / COL_TILE_UNION; // 40 (64-col union tiles)
pub const SPK_PRE: i32 = 2;
const R_CTR_KEY_WORDS: usize = 16;

const P_ROUTER_BASE: usize = super::fused::P_MOE_ROUTER as usize * ARG_STRIDE;
const P_ROUTER_MS: usize = P_ROUTER_BASE + 17;
const P_ROUTER_GC: usize = P_ROUTER_BASE + 20;
const P_ROUTER_GS: usize = P_ROUTER_BASE + 21;
const P_ROUTER_NG: usize = P_ROUTER_BASE + 22;
const P_ROUTER_TILE_BM: usize = P_ROUTER_BASE + 23;
const P_ROUTER_MODE_FLAGS: usize = P_ROUTER_BASE + 24;
/// Shared `PRE_SUB_BAR` (`d_pre_sub_done`, `d_pre_sub_grp`) stamped unconditionally by
/// `stamp_prefill_band_common` in window `P_GDN_STEP` (`47*64+18..=19 = 3026..=3027`).
const P_PRE_SUB_DONE: usize = super::fused::P_GDN_STEP as usize * ARG_STRIDE + 18;
const P_PRE_SUB_GRP: usize = super::fused::P_GDN_STEP as usize * ARG_STRIDE + 19;
const _: () = assert!(P_PRE_SUB_DONE == 3026 && P_PRE_SUB_GRP == 3027);
/// Team 2 Window `93` `B_ROW_META_PTR` (`5952`) & `B_NUM_ROWS` (`5953`; valid ONLY while `5952 != 0`).
const B_ROW_META_PTR_WORD: usize = 93 * ARG_STRIDE;
const B_NUM_ROWS_WORD: usize = 93 * ARG_STRIDE + 1;
const _: () = assert!(B_ROW_META_PTR_WORD == 5952 && B_NUM_ROWS_WORD == 5953);
const WIDE_W_MAX: usize = 2048;

const A_BYTES_PRE: usize = 512;
const B_BYTES_PRE: usize = 1024;
const SFA_BYTES_PRE: usize = 64;
const SFB_BYTES_PRE: usize = 128;
const STAGE_BYTES_PRE: usize = A_BYTES_PRE + B_BYTES_PRE + SFA_BYTES_PRE + SFB_BYTES_PRE; // 1728

const B_BYTES_UNION: usize = 2048;
const SFB_BYTES_UNION: usize = 256;
const STAGE_BYTES_UNION: usize = A_BYTES_PRE + B_BYTES_UNION + SFA_BYTES_PRE + SFB_BYTES_UNION; // 2880

const _: () = assert!(
    PRE_NSEL == 10
        && GRID_PRE_X == 80
        && GRID_PRE_UNION_X == 40
        && R_CTR_KEY_WORDS == 16
        && NS * STAGE_BYTES_PRE <= SM_BYTES
        && NS * STAGE_BYTES_UNION <= SM_BYTES
);

#[inline(always)]
unsafe fn find_active_vb(
    start_vb: usize,
    nv: usize,
    gx: u32,
    gy: u32,
    grp_slot: *const i32,
    live_planes: usize,
    total_planes: usize,
) -> usize {
    let mut v = start_vb;
    while v < nv {
        if live_planes >= total_planes {
            return v;
        }
        let g_idx = ((v as u32) / gx / gy) as usize;
        if (*grp_slot.add(g_idx * 16) as usize) < live_planes {
            return v;
        }
        v += FUSED_CTAS;
    }
    nv
}

#[inline(always)]
unsafe fn step_cursor_union(
    args_u: u64,
    vb: usize,
    ki: i32,
    nv: usize,
    gx: u32,
    gy: u32,
    split_k: i32,
    k_iters: i32,
    live_planes: usize,
    total_planes: usize,
) -> (usize, i32) {
    let nk = ki + split_k;
    if nk < k_iters {
        (vb, nk)
    } else {
        let grp_slot = ap_at::<i32>(args_u, P_ROUTER_GS);
        let nvb = find_active_vb(
            vb + FUSED_CTAS,
            nv,
            gx,
            gy,
            grp_slot,
            live_planes,
            total_planes,
        );
        if nvb < nv {
            let r1 = (nvb as u32) / gx;
            let nk_tile = (if gy == 2 {
                r1 & 1
            } else if gy == 4 {
                r1 & 3
            } else {
                r1 % gy
            }) as i32;
            (nvb, nk_tile)
        } else {
            (nv, 0)
        }
    }
}

#[inline(always)]
unsafe fn count_live_cnt(
    grp_slot: *const i32,
    g_idx: usize,
    cnt: usize,
    live_planes: usize,
    total_planes: usize,
) -> usize {
    if live_planes >= total_planes {
        return cnt;
    }
    let mut lc = 0usize;
    while lc < cnt {
        if (*grp_slot.add(g_idx * 16 + lc) as usize) >= live_planes {
            break;
        }
        lc += 1;
    }
    lc
}

#[inline(always)]
unsafe fn stage_union_md_pre(
    wt_u: u64,
    args_u: u64,
    l_u: u32,
    n_u: u32,
    gx: u32,
    gy: u32,
    k_iters_u: u32,
    tid: usize,
    base: *mut u8,
    vb_p: u32,
    ki_p: i32,
) {
    let k_iters = k_iters_u as usize;
    let grp_cnt = ap_at::<i32>(args_u, P_ROUTER_GC);
    let grp_slot = ap_at::<i32>(args_u, P_ROUTER_GS);
    let colblk_p = (vb_p % gx) as usize;
    let g_idx_p = ((vb_p / gx) / gy) as usize;
    let cnt_p = *grp_cnt.add(g_idx_p) as usize;
    let slot0_p = *grp_slot.add(g_idx_p * 16) as usize;
    let exp_p = (*ap_row::<i32>(
        args_u,
        R_SLOT,
        (slot0_p / PRE_NSEL) as u32,
        (PRE_NSEL * 4) as u64,
    )
    .add(slot0_p % PRE_NSEL))
        % 512;
    let d_a = base;
    let d_b = d_a.add(A_BYTES_PRE);
    let d_fa = d_b.add(B_BYTES_UNION);
    let d_fb = d_fa.add(SFA_BYTES_PRE);
    let tile_p = colblk_p * k_iters + ki_p as usize;
    if tid < 128 {
        let wt = wt_u as *const u64;
        let wb = l_u as usize * super::MG_W_STRIDE;
        let w4 = *wt.add(wb + super::MG_W_T2C) as *const u8;
        let expert_w_stride = (n_u as usize) * (k_iters * 32);
        let w_off = exp_p as usize * expert_w_stride + tile_p * 2048;
        cp_async16(d_b.add(tid * 16), w4.add(w_off + tid * 16));
    } else if tid < 144 {
        let wt = wt_u as *const u64;
        let wb = l_u as usize * super::MG_W_STRIDE;
        let w_scale = *wt.add(wb + super::MG_W_T2S) as *const u8;
        let expert_s_stride = (n_u as usize) * (k_iters * 4);
        let ls = tid - 128;
        let s_off = exp_p as usize * expert_s_stride + tile_p * 256;
        cp_async16(d_fb.add(ls * 16), w_scale.add(s_off + ls * 16));
    } else if tid >= 160 && tid < 192 {
        let a4_row_bytes = (PRE_NSEL * k_iters * 32) as u64;
        let la = tid - 160;
        let row_m = la >> 1;
        let half = la & 1;
        let idx_m = if row_m < cnt_p { row_m } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let a_ptr = ap_row::<u8>(args_u, R_A4, (ms / PRE_NSEL) as u32, a4_row_bytes);
        cp_async16(
            d_a.add(la * 16),
            a_ptr.add(((ms % PRE_NSEL) * k_iters + ki_p as usize) * 32 + half * 16),
        );
    } else if tid >= 192 && tid < 208 {
        let asc_row_bytes = (PRE_NSEL * k_iters * 4) as u64;
        let lfa = tid - 192;
        let idx_m = if lfa < cnt_p { lfa } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let asc_ptr = ap_row::<u8>(args_u, R_ASC, (ms / PRE_NSEL) as u32, asc_row_bytes);
        let w = core::ptr::read_unaligned(
            asc_ptr.add(((ms % PRE_NSEL) * k_iters + ki_p as usize) * 4) as *const u32,
        );
        *(d_fa as *mut u32).add(lfa) = w;
    }
}

/// Union-major `256T` `64`-col (`gx = 40`, `spk = 2` -> `nv = ng * 80`, `98.9%` wave eff)
/// prefill `moe_down` (`PRE_W = 16`, `raw_live == 0`) with `(pf_vb, pf_ki)` cross-replay `NS = 4`
/// `cp.async` ring, `cnt`-weighted `300 + colblk` `nctr` arrival, and `256T` `ld_v4_md_tuple`/`st_v4_md`
/// deterministic finalize.
#[inline(always)]
unsafe fn run_pre_union64(
    cx: &Ctx,
    wt_u: u64,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    rows_u: u32,
    live_u: u32,
) {
    let mut wt_u = wt_u;
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    let mut rows_u = rows_u;
    let mut live_u = live_u;
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        inout("+r") live_u,
        clobber("memory"),
    );
    let _ = live_u;

    let ng = *ap_at::<i32>(args_u, P_ROUTER_NG) as u32;
    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 15) & !15) as *mut u8;

    let n_u = super::arg_u64(args_u, R_N) as u32;
    let split_k = super::arg_u64(args_u, R_SPK) as i32;
    let k_iters = (super::arg_u64(args_u, R_K) as u32) / 64;

    let gx = GRID_PRE_UNION_X as u32;
    let gy = split_k as u32;
    let nv_u = ng * gx * gy;
    let warp = (tid_u >> 5) as i32;
    let lane = (tid_u & 31) as i32;

    cp_wait(0);

    if bx_u < nv_u {
        let mut vb = bx_u;
        let r0 = vb / gx;
        let mut ki = (r0 & 1) as i32;
        let mut pf_vb = vb;
        let mut pf_ki = ki;
        let mut pf = 0u32;
        while pf < (NS as u32) - 1 {
            if pf_vb < nv_u {
                stage_union_md_pre(
                    wt_u,
                    args_u,
                    l_u,
                    n_u,
                    gx,
                    gy,
                    k_iters,
                    tid_u as usize,
                    sm.add((pf as usize) * STAGE_BYTES_UNION),
                    pf_vb,
                    pf_ki,
                );
                let (nvb, nki) = step_cursor(
                    pf_vb as usize,
                    pf_ki,
                    nv_u as usize,
                    gx,
                    gy,
                    split_k,
                    k_iters as i32,
                );
                pf_vb = nvb as u32;
                pf_ki = nki;
            }
            cp_commit();
            pf += 1;
        }

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut idx = 0u32;

        while vb < nv_u {
            ptx_asm!(
                "",
                inout("+l") wt_u,
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                clobber("memory"),
            );
            let last_k = ki + split_k >= k_iters as i32;
            cp_wait((NS - 2) as u32);
            thread::sync_threads();

            if pf_vb < nv_u {
                let st = ((idx + NS as u32 - 1) & 3) as usize;
                stage_union_md_pre(
                    wt_u,
                    args_u,
                    l_u,
                    n_u,
                    gx,
                    gy,
                    k_iters,
                    tid_u as usize,
                    sm.add(st * STAGE_BYTES_UNION),
                    pf_vb,
                    pf_ki,
                );
                let (nvb, nki) = step_cursor(
                    pf_vb as usize,
                    pf_ki,
                    nv_u as usize,
                    gx,
                    gy,
                    split_k,
                    k_iters as i32,
                );
                pf_vb = nvb as u32;
                pf_ki = nki;
            }
            cp_commit();

            let cur = (idx as usize) * STAGE_BYTES_UNION;
            let c_a = sm.add(cur);
            let c_b = c_a.add(A_BYTES_PRE);
            let c_fa = c_b.add(B_BYTES_UNION);
            let c_fb = c_fa.add(SFA_BYTES_PRE);

            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(
                c_a.add((a_row_offset_of(lane) * 32 + a_column_byte_of(lane)) as usize)
                    as *const u8,
            );
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("r") a_addr,
            );
            let sfa =
                core::ptr::read_unaligned(c_fa.add((sfa_row_of(lane) * 4) as usize) as *const u32);
            let b_addr = shared::cvta_generic_to_shared_u32(
                c_b.add((warp * 256) as usize)
                    .add((b_row_offset_of(lane) * 32 + b_column_byte_of(lane)) as usize)
                    as *const u8,
            );
            let b0: u32;
            let b1: u32;
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                out("=r") b0,
                out("=r") b1,
                in("r") b_addr,
            );
            let sfb = core::ptr::read_unaligned(
                c_fb.add((warp * 32 + sfb_row_of(lane) * 4) as usize) as *const u32,
            );
            ptx_asm!(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                inout("+f") acc0,
                inout("+f") acc1,
                inout("+f") acc2,
                inout("+f") acc3,
                in("r") a0,
                in("r") a1,
                in("r") a2,
                in("r") a3,
                in("r") b0,
                in("r") b1,
                in("r") sfa,
                in("h") 0u16,
                in("h") 0u16,
                in("r") sfb,
                in("h") 0u16,
                in("h") 0u16,
            );

            if last_k {
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") vb,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                let colblk = (vb % gx) as usize;
                let r1 = vb / gx;
                let k_tile = (r1 & 1) as usize;
                let g_idx = (r1 >> 1) as usize;
                let nn = n_u as usize;
                let spk = split_k as usize;
                let cnt = {
                    let grp_cnt = ap_at::<i32>(args_u, P_ROUTER_GC);
                    let grp_slot = ap_at::<i32>(args_u, P_ROUTER_GS);
                    let cnt = *grp_cnt.add(g_idx) as usize;
                    let ar = lane >> 2;
                    let ac = (lane & 3) * 2;
                    let col = colblk * COL_TILE_UNION + (warp as usize) * 8 + (ac as usize);
                    let part = ap_at::<f32>(args_u, R_PART);
                    if (ar as usize) < cnt {
                        let ms0 = *grp_slot.add(g_idx * 16 + ar as usize) as usize;
                        st_v2_md(part.add((ms0 * spk + k_tile) * nn + col), acc0, acc1);
                    }
                    if (ar as usize) + 8 < cnt {
                        let ms1 = *grp_slot.add(g_idx * 16 + (ar as usize) + 8) as usize;
                        st_v2_md(part.add((ms1 * spk + k_tile) * nn + col), acc2, acc3);
                    }
                    cnt
                };
                let flag = sm.add(SM_BYTES) as *mut u32;
                thread::sync_threads();
                if tid_u == 0 {
                    let nctr = ap_at::<u64>(args_u, R_NCTR);
                    let slot = nctr.add((300 + colblk) * R_CTR_KEY_WORDS);
                    let o = cx.blob_add_acq_rel(slot, cnt as u64);
                    let arrivals = (rows_u as usize * PRE_NSEL * spk) as u64;
                    let last = (o % arrivals) + (cnt as u64) == arrivals;
                    *flag = if last { 1 } else { 0 };
                }
                thread::sync_threads();
                if *flag != 0 {
                    ptx_asm!(
                        "",
                        inout("+l") wt_u,
                        inout("+l") args_u,
                        inout("+r") l_u,
                        inout("+r") vb,
                        inout("+r") tid_u,
                        clobber("memory"),
                    );
                    let colblk = (vb % gx) as usize;
                    let nn = n_u as usize;
                    let spk = split_k as usize;
                    let r = tid_u >> 4;
                    let q = (tid_u & 15) as usize;
                    let fcol = colblk * COL_TILE_UNION + q * 4;
                    if r < rows_u && fcol + 4 <= nn {
                        let part = ap_at::<f32>(args_u, R_PART);
                        let slot_r = ap_row::<i32>(args_u, R_SLOT, r, (PRE_NSEL * 4) as u64);
                        let rw_r = ap_row::<f32>(args_u, R_RW, r, (PRE_NSEL * 4) as u64);
                        let wt_fin = wt_u as *const u64;
                        let wb_fin = l_u as usize * super::MG_W_STRIDE;
                        let wsd = *wt_fin.add(wb_fin + super::MG_W_WS2) as *const f32;

                        let mut t0 = 0.0f32;
                        let mut t1 = 0.0f32;
                        let mut t2 = 0.0f32;
                        let mut t3 = 0.0f32;
                        let mut e = 0u32;
                        while e < PRE_NSEL as u32 {
                            let raw_exp = *slot_r.add(e as usize);
                            let exp = raw_exp.clamp(0, 511) as usize;
                            let pe_base = ((r as usize) * PRE_NSEL + e as usize) * nn * spk + fcol;
                            let (v0_0, v0_1, v0_2, v0_3) = super::ld_v4_f32(part.add(pe_base));
                            let (v1_0, v1_1, v1_2, v1_3) = super::ld_v4_f32(part.add(pe_base + nn));
                            let w = if raw_exp >= 0 && raw_exp < 512 {
                                *rw_r.add(e as usize) * *wsd.add(exp)
                            } else {
                                0.0f32
                            };
                            t0 += w * ((0.0f32 + v0_0) + v1_0);
                            t1 += w * ((0.0f32 + v0_1) + v1_1);
                            t2 += w * ((0.0f32 + v0_2) + v1_2);
                            t3 += w * ((0.0f32 + v0_3) + v1_3);
                            e += 1;
                        }
                        ptx_asm!(
                            "",
                            inout("+l") args_u,
                            inout("+f") t0,
                            inout("+f") t1,
                            inout("+f") t2,
                            inout("+f") t3,
                            clobber("memory"),
                        );
                        let gate_ptr = ap_row::<f32>(args_u, R_GATE, r, 4);
                        let sh_r = ap_row::<f32>(args_u, R_SH, r, (nn * 4) as u64);
                        let out_r = ap_row::<f32>(args_u, R_OUT, r, (nn * 4) as u64);
                        let sg_t: f32;
                ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") sg_t, in("f") (*gate_ptr) * 0.5f32);
                let sg = sg_t.mul_add(0.5f32, 0.5f32);
                        let (sv0, sv1, sv2, sv3) = super::ld_v4_f32(sh_r.add(fcol));
                        super::st_v4_f32(
                            out_r.add(fcol),
                            t0 + sv0 * sg,
                            t1 + sv1 * sg,
                            t2 + sv2 * sg,
                            t3 + sv3 * sg,
                        );
                    }
                }
                thread::sync_threads();
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
                vb += FUSED_CTAS as u32;
                if vb < nv_u {
                    let r_next = vb / gx;
                    ki = (r_next & 1) as i32;
                }
            } else {
                ki += split_k;
            }
            idx = (idx + 1) & 3;
        }
    }

    cp_wait(0);
}

#[inline(always)]
unsafe fn stage_union_md_ver(
    wt_u: u64,
    args_u: u64,
    l_u: u32,
    n_u: u32,
    gx: u32,
    k_iters_u: u32,
    live_u: u32,
    rows_u: u32,
    tid: usize,
    base: *mut u8,
    pf_vb: u32,
    ki_p: usize,
) {
    let k_iters = k_iters_u as usize;
    let colblk_p = (pf_vb % gx) as usize;
    let g_idx_p = (pf_vb / gx) as usize;
    let grp_cnt = ap_at::<i32>(args_u, P_ROUTER_GC);
    let grp_slot = ap_at::<i32>(args_u, P_ROUTER_GS);
    let cnt_p = *grp_cnt.add(g_idx_p) as usize;
    let lc_p = count_live_cnt(
        grp_slot,
        g_idx_p,
        cnt_p,
        (live_u as usize) * PRE_NSEL,
        (rows_u as usize) * PRE_NSEL,
    );
    let slot0_p = *grp_slot.add(g_idx_p * 16) as usize;
    let slot_row_bytes = (PRE_NSEL * 4) as u64;
    let exp_p = (*ap_row::<i32>(args_u, R_SLOT, (slot0_p / PRE_NSEL) as u32, slot_row_bytes)
        .add(slot0_p % PRE_NSEL))
        % 512;
    let d_a = base;
    let d_b = d_a.add(A_BYTES_PRE);
    let d_fa = d_b.add(B_BYTES_UNION);
    let d_fb = d_fa.add(SFA_BYTES_PRE);
    let tile_p = colblk_p * k_iters + ki_p;
    if tid < 128 {
        let wt = wt_u as *const u64;
        let wb = l_u as usize * super::MG_W_STRIDE;
        let w4 = *wt.add(wb + super::MG_W_T2C) as *const u8;
        let expert_w_stride = (n_u as usize) * (k_iters * 32);
        let w_off = exp_p as usize * expert_w_stride + tile_p * 2048;
        cp_async16(d_b.add(tid * 16), w4.add(w_off + tid * 16));
    } else if tid < 144 {
        let wt = wt_u as *const u64;
        let wb = l_u as usize * super::MG_W_STRIDE;
        let w_scale = *wt.add(wb + super::MG_W_T2S) as *const u8;
        let expert_s_stride = (n_u as usize) * (k_iters * 4);
        let ls = tid - 128;
        let s_off = exp_p as usize * expert_s_stride + tile_p * 256;
        cp_async16(d_fb.add(ls * 16), w_scale.add(s_off + ls * 16));
    } else if tid >= 160 && tid < 192 {
        let a4_row_bytes = (PRE_NSEL * k_iters * 32) as u64;
        let la = tid - 160;
        let row_m = la >> 1;
        let half = la & 1;
        let idx_m = if row_m < lc_p { row_m } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let a_ptr = ap_row::<u8>(args_u, R_A4, (ms / PRE_NSEL) as u32, a4_row_bytes);
        cp_async16(
            d_a.add(la * 16),
            a_ptr.add(((ms % PRE_NSEL) * k_iters + ki_p) * 32 + half * 16),
        );
    } else if tid >= 192 && tid < 208 {
        let asc_row_bytes = (PRE_NSEL * k_iters * 4) as u64;
        let lfa = tid - 192;
        let idx_m = if lfa < lc_p { lfa } else { 0 };
        let ms = *grp_slot.add(g_idx_p * 16 + idx_m) as usize;
        let asc_ptr = ap_row::<u8>(args_u, R_ASC, (ms / PRE_NSEL) as u32, asc_row_bytes);
        let w = core::ptr::read_unaligned(
            asc_ptr.add(((ms % PRE_NSEL) * k_iters + ki_p) * 4) as *const u32
        );
        *(d_fa as *mut u32).add(lfa) = w;
    }
}

/// Stage-7E narrow `M <= 8` (`batch_decode_round` `M = 2..8` + `verify_round` fallback)
/// Depth=3 `LDG.256` (`w_ldg_v4_u64`) + zero-GPR L2 prefetch `moe_down` (`k_iters == 10`,
/// `live_u <= 8`, `n_u == 2560`): replaces `6 KB/CTA` `cp.async` + `13` CTA bars/vb in
/// `run_verify_union64` with `46.08 KB/SM` flight depth (`3.8x` deeper), `0` CTA bars inside
/// `ki = 0..10`, `OFF_MS` warp-cached `grp_slot`, exact left-to-right `acc += d` `0`-ULP order,
/// and the exact `400 + colblk` self-resetting finalizer (`11,123 B <= 24,576 B` SMEM).
#[inline(always)]
unsafe fn run_verify_union64_fast8(
    cx: &Ctx,
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid: u32,
    mut l_u: u32,
    mut rows_u: u32,
    mut live_u: u32,
) {
    const OFF_MS: u32 = 0; // 8 * 4 B = 32 B
    const OFF_A: u32 = 32; // 10 * 8 * 32 B = 2,560 B
    const OFF_SFA: u32 = 2_592; // 10 * 8 * 4 B = 320 B
    const OFF_B: u32 = 2_912; // 8 warps * 1,024 B = 8,192 B
    const OFF_FLAG: u32 = 11_104; // 4 B winner flag
    const _: () = assert!(
        OFF_A == 32
            && OFF_SFA == 2_592
            && OFF_B == 2_912
            && OFF_B % 16 == 0
            && OFF_FLAG == 11_104
            && 15 + (OFF_FLAG as usize) + 4 <= 24_576
            && 15 + (OFF_FLAG as usize) + 4 <= super::fused::ARENA_W_MOE_DOWN.1 * 4,
        "S7E batch_decode fast8 moe_down SMEM exceeded 24,576 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(unsafe { cx.sh_f32(0) } as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    unsafe {
        ptx_asm!(
            "",
            inout("+r") sm_s,
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+r") bx_u,
            inout("+r") tid,
            inout("+r") l_u,
            inout("+r") rows_u,
            inout("+r") live_u,
            clobber("memory"),
        );
    }

    let ng = unsafe { *ap_at::<i32>(args_u, P_ROUTER_NG) as u32 };
    let gx = GRID_PRE_UNION_X as u32;
    let nv_u = ng * gx;
    let warp = tid >> 5;
    let lane = tid & 31;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let simt_0ulp = (unsafe {
        super::arg_u64(args_u, super::fused_st_moe_gateup::P_GU_FLAGS)
    } & super::fused_st_moe_gateup::P_GU_FLAG_VERIFY_SIMT_0ULP)
        != 0;
    let ext_s = shared::cvta_generic_to_shared_u32(unsafe { cx.sh_ext_u8(0) } as *const u8);
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_ld_off = ((lane & 7) << 5) | ((lane >> 4) << 4);
    let sfa_off_u = (lane >> 2) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;
    let arrivals = (live_u as usize * PRE_NSEL) as u64;

    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w4_raw = unsafe { *wt.add(wb + super::MG_W_T2C) as *const u8 };
    let ws_raw = unsafe { *wt.add(wb + super::MG_W_T2S) as *const u8 };
    let w32_ok = ((w4_raw as usize) & 31) == 0;

    let mut vb = unsafe {
        find_active_vb(
            bx_u as usize,
            nv_u as usize,
            gx,
            1,
            ap_at::<i32>(args_u, P_ROUTER_GS),
            (live_u as usize) * PRE_NSEL,
            (rows_u as usize) * PRE_NSEL,
        ) as u32
    };

    while vb < nv_u {
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..3200
        let colblk = vb - g_idx * 40;

        let grp_cnt = unsafe { ap_at::<i32>(args_u, P_ROUTER_GC) };
        let grp_slot = unsafe { ap_at::<i32>(args_u, P_ROUTER_GS) };
        let cnt = unsafe { *grp_cnt.add(g_idx as usize) as usize };
        let lc = unsafe {
            count_live_cnt(
                grp_slot,
                g_idx as usize,
                cnt,
                (live_u as usize) * PRE_NSEL,
                (rows_u as usize) * PRE_NSEL,
            ) as u32
        };
        if lc == 0 || lc > 8 {
            unsafe {
                ptx_asm!("trap;");
            }
        }

        let ms_lane = if lane < lc {
            unsafe { *grp_slot.add((g_idx as usize) * 16 + lane as usize) as u32 }
        } else {
            0u32
        };
        let tok_lane = (ms_lane * 6_554) >> 16;
        let sel_lane = ms_lane - tok_lane * 10;
        if tid < lc {
            unsafe {
                st_shared_u32(sm_s + OFF_MS + (tid << 2), ms_lane);
            }
        }
        let ms0 = unsafe { shfl_idx_u32_md(ms_lane, 0) };
        let tok0 = (ms0 * 6_554) >> 16;
        let sel0 = (ms0 - tok0 * 10) as usize;
        let exp_id = unsafe {
            (*ap_row::<i32>(args_u, R_SLOT, tok0, (PRE_NSEL * 4) as u64).add(sel0) as u32) & 511
        };

        let w4_tile = unsafe {
            w4_raw.add(
                (exp_id as usize) * 819_200
                    + (colblk as usize) * (10 * 2048)
                    + (warp as usize) * 256
                    + (ri as usize) * 32,
            )
        };
        let ws_tile = unsafe {
            ws_raw.add(
                (exp_id as usize) * 102_400
                    + (colblk as usize) * (10 * 256)
                    + (warp as usize) * 32
                    + (ri as usize) * 4,
            )
        };

        macro_rules! load_bddn_wave4 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                if my_ki < 10 {
                    let wp = unsafe { w4_tile.add((my_ki as usize) << 11) };
                    let l2_pol = unsafe {
                        if lc >= 2 {
                            l2_policy_evict_last_dn()
                        } else {
                            l2_policy_evict_first_dn()
                        }
                    };
                    let cw = if w32_ok {
                        unsafe { w_ldg_v4_u64_l2hint_dn(wp as *const u32, l2_pol) }
                    } else {
                        let (q0, q1) = unsafe { w_ldg_b128_l2hint_dn(wp as *const u32, l2_pol) };
                        let (q2, q3) =
                            unsafe { w_ldg_b128_l2hint_dn(wp.add(16) as *const u32, l2_pol) };
                        (q0, q1, q2, q3)
                    };
                    let sfb = unsafe {
                        ld_nc_u32_l2hint_dn(ws_tile.add((my_ki as usize) << 8) as *const u32, l2_pol)
                    };
                    (cw, sfb)
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u32)
                }
            }};
        }

        // Pre-issue Waves 0..1 (`LDG.256`) + zero-GPR L2 prefetch of Wave 2 (`46.08 KB/SM`)
        // overlapped directly with `A`/`SFA` SMEM staging.
        let (cw0, sfb0) = load_bddn_wave4!(0u32);
        let (cw1, sfb1) = load_bddn_wave4!(4u32);
        if sub_t < 2 && (ri & 3) == 0 {
            let my_ki = 8u32 + sub_t;
            let pw = unsafe { w4_tile.add((my_ki as usize) << 11) };
            if lc >= 2 {
                unsafe {
                    prefetch_l2_evict_last_dn(pw);
                    if ri == 0 {
                        prefetch_l2_evict_last_dn(ws_tile.add((my_ki as usize) << 8));
                    }
                }
            } else {
                unsafe {
                    prefetch_l2_dn(pw);
                    if ri == 0 {
                        prefetch_l2_dn(ws_tile.add((my_ki as usize) << 8));
                    }
                }
            }
        }

        let n_a = lc * 20;
        let warp_base = tid & !31;
        if warp_base < n_a {
            let active = tid < n_a;
            let m = if active { (tid * 3_277) >> 16 } else { 0 };
            let tok_m = unsafe { shfl_idx_u32_md(tok_lane, m) };
            let sel_m = unsafe { shfl_idx_u32_md(sel_lane, m) } as usize;
            if active {
                let rem = tid - m * 20;
                let ki_s = rem >> 1;
                let half_s = rem & 1;
                let a_ptr =
                    unsafe { ap_row::<u8>(args_u, R_A4, tok_m, (PRE_NSEL * 10 * 32) as u64) };
                unsafe {
                    cp_async16_s_dn(
                        sm_s + OFF_A + (ki_s << 8) + (m << 5) + (half_s << 4),
                        a_ptr.add((sel_m * 10 + ki_s as usize) * 32 + (half_s as usize) * 16),
                    );
                }
            }
        }
        let n_sf = lc * 10;
        if warp_base < n_sf {
            let active = tid < n_sf;
            let m = if active { (tid * 6_554) >> 16 } else { 0 };
            let tok_m = unsafe { shfl_idx_u32_md(tok_lane, m) };
            let sel_m = unsafe { shfl_idx_u32_md(sel_lane, m) } as usize;
            if active {
                let ki_s = tid - m * 10;
                let asc_ptr =
                    unsafe { ap_row::<u8>(args_u, R_ASC, tok_m, (PRE_NSEL * 10 * 4) as u64) };
                let w = unsafe {
                    core::ptr::read_unaligned(
                        asc_ptr.add((sel_m * 10 + ki_s as usize) * 4) as *const u32,
                    )
                };
                unsafe {
                    st_shared_u32(sm_s + OFF_SFA + (ki_s << 5) + (m << 2), w);
                }
            }
        }
        unsafe {
            cp_commit();
            cp_wait(0);
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;

        if !simt_0ulp {
            let warp_b_tc0 = ext_s + (warp << 10);
            let warp_b_tc1 = warp_b_tc0 + 8_192;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            macro_rules! eval_bddn_tc_wave {
                ($wave_ki:expr, $n_tiles:expr, $wb_s:expr, $sfb_raw:expr) => {{
                    let mut t = 0u32;
                    while t < $n_tiles {
                        let cur_ki = ($wave_ki) + t;
                        let a_addr = sm_s + OFF_A + (cur_ki << 8) + a_ld_off;
                        let (a0, a1, a2, a3): (u32, u32, u32, u32);
                        unsafe {
                            ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                                out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                                in("r") a_addr,
                            );
                        }
                        let sfa = unsafe { ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 5) + sfa_off_u) };
                        let b_addr = ($wb_s) + (t << 8) + b_ld_off;
                        let (b0, b1): (u32, u32);
                        unsafe {
                            ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                                out("=r") b0, out("=r") b1, in("r") b_addr,
                            );
                        }
                        let sfb = unsafe { shfl_idx_u32_md($sfb_raw, (t << 3) | sfb_row) };
                        unsafe {
                            ptx_asm!(
                                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                                inout("+f") acc0, inout("+f") acc1, inout("+f") acc2, inout("+f") acc3,
                                in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                                in("r") b0, in("r") b1,
                                in("r") sfa, in("h") 0u16, in("h") 0u16,
                                in("r") sfb, in("h") 0u16, in("h") 0u16,
                            );
                        }
                        t += 1;
                    }
                }};
            }
            unsafe {
                store_vdn_wave4_b(warp_b_tc0, lane, cw0);
            }
            let (cw2, sfb2) = load_bddn_wave4!(8u32);
            eval_bddn_tc_wave!(0u32, 4u32, warp_b_tc0, sfb0);
            unsafe {
                store_vdn_wave4_b(warp_b_tc1, lane, cw1);
            }
            eval_bddn_tc_wave!(4u32, 4u32, warp_b_tc1, sfb1);
            unsafe {
                store_vdn_wave4_b(warp_b_tc0, lane, cw2);
            }
            eval_bddn_tc_wave!(8u32, 2u32, warp_b_tc0, sfb2);
        } else {
            let warp_b_s = sm_s + OFF_B + (warp << 10);
            macro_rules! eval_bddn_wave {
                ($wave_ki:expr, $n_tiles:expr, $sfb_raw:expr) => {{
                    let mut t = 0u32;
                    while t < $n_tiles {
                        let cur_ki = ($wave_ki) + t;
                        let a_addr = sm_s + OFF_A + (cur_ki << 8) + a_ld_off;
                        let a0: u32;
                        let a1: u32;
                        let a2: u32;
                        let a3: u32;
                        unsafe {
                            ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                                out("=r") a0,
                                out("=r") a1,
                                out("=r") a2,
                                out("=r") a3,
                                in("r") a_addr,
                            );
                        }
                        let sfa = unsafe { ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 5) + sfa_off_u) };
                        let b_addr = warp_b_s + (t << 8) + b_ld_off;
                        let b0: u32;
                        let b1: u32;
                        unsafe {
                            ptx_asm!(
                                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                                out("=r") b0,
                                out("=r") b1,
                                in("r") b_addr,
                            );
                        }
                        let sfb = unsafe { shfl_idx_u32_md($sfb_raw, (t << 3) | sfb_row) };
                        let mut d0 = 0.0f32;
                        let mut d1 = 0.0f32;
                        let mut d2 = 0.0f32;
                        let mut d3 = 0.0f32;
                        unsafe {
                            ptx_asm!(
                                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                                inout("+f") d0,
                                inout("+f") d1,
                                inout("+f") d2,
                                inout("+f") d3,
                                in("r") a0,
                                in("r") a1,
                                in("r") a2,
                                in("r") a3,
                                in("r") b0,
                                in("r") b1,
                                in("r") sfa,
                                in("h") 0u16,
                                in("h") 0u16,
                                in("r") sfb,
                                in("h") 0u16,
                                in("h") 0u16,
                            );
                        }
                        acc0 += d0;
                        acc1 += d1;
                        t += 1;
                    }
                    unsafe {
                        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                    }
                }};
            }

            unsafe {
                store_vdn_wave4_b(warp_b_s, lane, cw0);
            }
            let (cw2, sfb2) = load_bddn_wave4!(8u32);
            eval_bddn_wave!(0u32, 4u32, sfb0);
            unsafe {
                store_vdn_wave4_b(warp_b_s, lane, cw1);
            }
            eval_bddn_wave!(4u32, 4u32, sfb1);
            unsafe {
                store_vdn_wave4_b(warp_b_s, lane, cw2);
            }
            eval_bddn_wave!(8u32, 2u32, sfb2);
        }

        if ar < lc {
            let ms_w = unsafe { ld_shared_u32(sm_s + OFF_MS + (ar << 2)) as usize };
            let col = (colblk as usize) * 64 + (warp as usize) * 8 + (ac as usize);
            let part = unsafe { ap_at::<f32>(args_u, R_PART) };
            unsafe {
                st_cg_v2_f32_dn(part.add(ms_w * 2560 + col), acc0, acc1);
            }
        }
        thread::sync_threads();

        if tid == 0 {
            let nctr = unsafe { ap_at::<u64>(args_u, R_NCTR) };
            let slot = unsafe { nctr.add((400 + colblk as usize) * R_CTR_KEY_WORDS) };
            let o = unsafe { atom_release_u64_dn(slot, lc as u64) };
            let win = if o + (lc as u64) == arrivals {
                unsafe {
                    st_relaxed_gpu_u64_dn(slot, 0);
                }
                1u32
            } else {
                0u32
            };
            unsafe {
                st_shared_u32(sm_s + OFF_FLAG, win);
            }
        }
        thread::sync_threads();
        if unsafe { ld_shared_u32(sm_s + OFF_FLAG) } != 0 {
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            let r = tid >> 4;
            let q = (tid & 15) as usize;
            let fcol = (colblk as usize) * COL_TILE_UNION + q * 4;
            if r < live_u && fcol + 4 <= 2560 {
                let part = unsafe { ap_at::<f32>(args_u, R_PART) };
                let slot_r = unsafe { ap_row::<i32>(args_u, R_SLOT, r, (PRE_NSEL * 4) as u64) };
                let rw_r = unsafe { ap_row::<f32>(args_u, R_RW, r, (PRE_NSEL * 4) as u64) };
                let wsd = unsafe { *wt.add(wb + super::MG_W_WS2) as *const f32 };

                let mut t0 = 0.0f32;
                let mut t1 = 0.0f32;
                let mut t2 = 0.0f32;
                let mut t3 = 0.0f32;
                let mut e = 0u32;
                while e < PRE_NSEL as u32 {
                    let raw_exp = unsafe { *slot_r.add(e as usize) };
                    let exp = raw_exp.clamp(0, 511) as usize;
                    let pe_base = ((r as usize) * PRE_NSEL + e as usize) * 2560 + fcol;
                    let (a0, a1, a2, a3) = unsafe { ld_cg_v4_f32_dn(part.add(pe_base)) };
                    let w = if raw_exp >= 0 && raw_exp < 512 {
                        unsafe { *rw_r.add(e as usize) * *wsd.add(exp) }
                    } else {
                        0.0f32
                    };
                    t0 += w * a0;
                    t1 += w * a1;
                    t2 += w * a2;
                    t3 += w * a3;
                    e += 1;
                }
                let gate_ptr = unsafe { ap_row::<f32>(args_u, R_GATE, r, 4) };
                let sh_r = unsafe { ap_row::<f32>(args_u, R_SH, r, (2560 * 4) as u64) };
                let out_r = unsafe { ap_row::<f32>(args_u, R_OUT, r, (2560 * 4) as u64) };
                let sg = sigmoid(unsafe { *gate_ptr });
                let (sv0, sv1, sv2, sv3) = unsafe { super::ld_v4_f32(sh_r.add(fcol)) };
                unsafe {
                    super::st_v4_f32(
                        out_r.add(fcol),
                        t0 + sv0 * sg,
                        t1 + sv1 * sg,
                        t2 + sv2 * sg,
                        t3 + sv3 * sg,
                    );
                }
            }
        }
        thread::sync_threads();

        vb = unsafe {
            find_active_vb(
                vb as usize + FUSED_CTAS,
                nv_u as usize,
                gx,
                1,
                ap_at::<i32>(args_u, P_ROUTER_GS),
                (live_u as usize) * PRE_NSEL,
                (rows_u as usize) * PRE_NSEL,
            ) as u32
        };
    }
}

/// Union-major `256T` `64`-col (`gx = 40`, `spk_v = 1`) verify `moe_down` (`VERIFY_W = 8`,
/// `1 <= live_rows <= rows`), executing `ki = 0..k_iters` sequentially with fresh `mma(0)`
/// and left-to-right FP32 `acc += d` accumulation for **100% `0`-ULP bit-exact parity**
/// with `M = 1` `moe_down::run` (`SPK = 10`), using self-resetting `400 + colblk` `nctr` buckets.
#[inline(always)]
unsafe fn run_verify_union64(
    cx: &Ctx,
    wt_u: u64,
    args_u: u64,
    bx_u: u32,
    tid_u: u32,
    l_u: u32,
    rows_u: u32,
    live_u: u32,
) {
    let n_fast = super::arg_u64(args_u, R_N) as u32;
    let k_fast = (super::arg_u64(args_u, R_K) as u32) / 64;
    if k_fast == 10 && live_u <= 8 && n_fast == 2560 {
        run_verify_union64_fast8(cx, wt_u, args_u, bx_u, tid_u, l_u, rows_u, live_u);
        return;
    }
    let mut wt_u = wt_u;
    let mut args_u = args_u;
    let mut bx_u = bx_u;
    let mut tid_u = tid_u;
    let mut l_u = l_u;
    let mut rows_u = rows_u;
    let mut live_u = live_u;
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        inout("+r") live_u,
        clobber("memory"),
    );

    let ng = *ap_at::<i32>(args_u, P_ROUTER_NG) as u32;
    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 15) & !15) as *mut u8;

    let n_u = super::arg_u64(args_u, R_N) as u32;
    let k_iters = (super::arg_u64(args_u, R_K) as u32) / 64;

    let gx = GRID_PRE_UNION_X as u32;
    let nv_u = ng * gx;
    let warp = (tid_u >> 5) as i32;
    let lane = (tid_u & 31) as i32;

    cp_wait(0);
    let mut vb = find_active_vb(
        bx_u as usize,
        nv_u as usize,
        gx,
        1,
        ap_at::<i32>(args_u, P_ROUTER_GS),
        (live_u as usize) * PRE_NSEL,
        (rows_u as usize) * PRE_NSEL,
    ) as u32;
    if vb < nv_u {
        let mut ki = 0i32;
        let mut pf_vb = vb;
        let mut pf_ki = 0i32;
        let mut pf = 0u32;
        while pf < (NS as u32) - 1 {
            if pf_vb < nv_u {
                stage_union_md_ver(
                    wt_u,
                    args_u,
                    l_u,
                    n_u,
                    gx,
                    k_iters,
                    live_u,
                    rows_u,
                    tid_u as usize,
                    sm.add((pf as usize) * STAGE_BYTES_UNION),
                    pf_vb,
                    pf_ki as usize,
                );
                let (nvb, nki) = step_cursor_union(
                    args_u,
                    pf_vb as usize,
                    pf_ki,
                    nv_u as usize,
                    gx,
                    1,
                    1,
                    k_iters as i32,
                    (live_u as usize) * PRE_NSEL,
                    (rows_u as usize) * PRE_NSEL,
                );
                pf_vb = nvb as u32;
                pf_ki = nki;
            }
            cp_commit();
            pf += 1;
        }

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut idx = 0u32;

        while vb < nv_u {
            ptx_asm!(
                "",
                inout("+l") wt_u,
                inout("+l") args_u,
                inout("+r") l_u,
                inout("+r") vb,
                inout("+r") tid_u,
                clobber("memory"),
            );
            let last_k = ki + 1 >= k_iters as i32;
            cp_wait((NS - 2) as u32);
            thread::sync_threads();

            if pf_vb < nv_u {
                let st = ((idx + NS as u32 - 1) & 3) as usize;
                stage_union_md_ver(
                    wt_u,
                    args_u,
                    l_u,
                    n_u,
                    gx,
                    k_iters,
                    live_u,
                    rows_u,
                    tid_u as usize,
                    sm.add(st * STAGE_BYTES_UNION),
                    pf_vb,
                    pf_ki as usize,
                );
                let (nvb, nki) = step_cursor_union(
                    args_u,
                    pf_vb as usize,
                    pf_ki,
                    nv_u as usize,
                    gx,
                    1,
                    1,
                    k_iters as i32,
                    (live_u as usize) * PRE_NSEL,
                    (rows_u as usize) * PRE_NSEL,
                );
                pf_vb = nvb as u32;
                pf_ki = nki;
            }
            cp_commit();

            let cur = (idx as usize) * STAGE_BYTES_UNION;
            let c_a = sm.add(cur);
            let c_b = c_a.add(A_BYTES_PRE);
            let c_fa = c_b.add(B_BYTES_UNION);
            let c_fb = c_fa.add(SFA_BYTES_PRE);

            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(
                c_a.add((a_row_offset_of(lane) * 32 + a_column_byte_of(lane)) as usize)
                    as *const u8,
            );
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0,
                out("=r") a1,
                out("=r") a2,
                out("=r") a3,
                in("r") a_addr,
            );
            let sfa =
                core::ptr::read_unaligned(c_fa.add((sfa_row_of(lane) * 4) as usize) as *const u32);
            let b_addr = shared::cvta_generic_to_shared_u32(
                c_b.add((warp * 256) as usize)
                    .add((b_row_offset_of(lane) * 32 + b_column_byte_of(lane)) as usize)
                    as *const u8,
            );
            let b0: u32;
            let b1: u32;
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                out("=r") b0,
                out("=r") b1,
                in("r") b_addr,
            );
            let sfb = core::ptr::read_unaligned(
                c_fb.add((warp * 32 + sfb_row_of(lane) * 4) as usize) as *const u32,
            );
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            ptx_asm!(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                inout("+f") d0,
                inout("+f") d1,
                inout("+f") d2,
                inout("+f") d3,
                in("r") a0,
                in("r") a1,
                in("r") a2,
                in("r") a3,
                in("r") b0,
                in("r") b1,
                in("r") sfa,
                in("h") 0u16,
                in("h") 0u16,
                in("r") sfb,
                in("h") 0u16,
                in("h") 0u16,
            );
            acc0 += d0;
            acc1 += d1;
            acc2 += d2;
            acc3 += d3;

            if last_k {
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") vb,
                    inout("+r") tid_u,
                    clobber("memory"),
                );
                let colblk = (vb % gx) as usize;
                let g_idx = (vb / gx) as usize;
                let nn = n_u as usize;
                let live_cnt = {
                    let grp_cnt = ap_at::<i32>(args_u, P_ROUTER_GC);
                    let grp_slot = ap_at::<i32>(args_u, P_ROUTER_GS);
                    let cnt = *grp_cnt.add(g_idx) as usize;
                    let live_cnt = count_live_cnt(
                        grp_slot,
                        g_idx,
                        cnt,
                        (live_u as usize) * PRE_NSEL,
                        (rows_u as usize) * PRE_NSEL,
                    );
                    let ar = lane >> 2;
                    let ac = (lane & 3) * 2;
                    let col = colblk * COL_TILE_UNION + (warp as usize) * 8 + (ac as usize);
                    let part = ap_at::<f32>(args_u, R_PART);
                    if (ar as usize) < live_cnt {
                        let ms0 = *grp_slot.add(g_idx * 16 + ar as usize) as usize;
                        st_v2_md(part.add(ms0 * nn + col), acc0, acc1);
                    }
                    if (ar as usize) + 8 < live_cnt {
                        let ms1 = *grp_slot.add(g_idx * 16 + (ar as usize) + 8) as usize;
                        st_v2_md(part.add(ms1 * nn + col), acc2, acc3);
                    }
                    live_cnt
                };
                let flag = sm.add(SM_BYTES) as *mut u32;
                thread::sync_threads();
                if tid_u == 0 {
                    let nctr = ap_at::<u64>(args_u, R_NCTR);
                    let slot = nctr.add((400 + colblk) * R_CTR_KEY_WORDS);
                    let o = atom_release_u64_dn(slot, live_cnt as u64);
                    let arrivals = (live_u as usize * PRE_NSEL) as u64;
                    let last = o + (live_cnt as u64) == arrivals;
                    *flag = if last { 1 } else { 0 };
                    if last {
                        ptx_asm!("st.global.b64 [%0], 0;", in("l") slot);
                    }
                }
                thread::sync_threads();
                if *flag != 0 {
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    ptx_asm!(
                        "",
                        inout("+l") wt_u,
                        inout("+l") args_u,
                        inout("+r") l_u,
                        inout("+r") vb,
                        inout("+r") tid_u,
                        clobber("memory"),
                    );
                    let colblk = (vb % gx) as usize;
                    let nn = n_u as usize;
                    let r = tid_u >> 4;
                    let q = (tid_u & 15) as usize;
                    let fcol = colblk * COL_TILE_UNION + q * 4;
                    if r < live_u && fcol + 4 <= nn {
                        let part = ap_at::<f32>(args_u, R_PART);
                        let slot_r = ap_row::<i32>(args_u, R_SLOT, r, (PRE_NSEL * 4) as u64);
                        let rw_r = ap_row::<f32>(args_u, R_RW, r, (PRE_NSEL * 4) as u64);
                        let wt_fin = wt_u as *const u64;
                        let wb_fin = l_u as usize * super::MG_W_STRIDE;
                        let wsd = *wt_fin.add(wb_fin + super::MG_W_WS2) as *const f32;

                        let mut t0 = 0.0f32;
                        let mut t1 = 0.0f32;
                        let mut t2 = 0.0f32;
                        let mut t3 = 0.0f32;
                        let mut e = 0u32;
                        while e < PRE_NSEL as u32 {
                            let raw_exp = *slot_r.add(e as usize);
                            let exp = raw_exp.clamp(0, 511) as usize;
                            let pe_base = ((r as usize) * PRE_NSEL + e as usize) * nn + fcol;
                            let (a0, a1, a2, a3) = ld_cg_v4_f32_dn(part.add(pe_base));
                            let w = if raw_exp >= 0 && raw_exp < 512 {
                                *rw_r.add(e as usize) * *wsd.add(exp)
                            } else {
                                0.0f32
                            };
                            t0 += w * a0;
                            t1 += w * a1;
                            t2 += w * a2;
                            t3 += w * a3;
                            e += 1;
                        }
                        ptx_asm!(
                            "",
                            inout("+l") args_u,
                            inout("+f") t0,
                            inout("+f") t1,
                            inout("+f") t2,
                            inout("+f") t3,
                            clobber("memory"),
                        );
                        let gate_ptr = ap_row::<f32>(args_u, R_GATE, r, 4);
                        let sh_r = ap_row::<f32>(args_u, R_SH, r, (nn * 4) as u64);
                        let out_r = ap_row::<f32>(args_u, R_OUT, r, (nn * 4) as u64);
                        let sg_t: f32;
                ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") sg_t, in("f") (*gate_ptr) * 0.5f32);
                let sg = sg_t.mul_add(0.5f32, 0.5f32);
                        let (sv0, sv1, sv2, sv3) = super::ld_v4_f32(sh_r.add(fcol));
                        super::st_v4_f32(
                            out_r.add(fcol),
                            t0 + sv0 * sg,
                            t1 + sv1 * sg,
                            t2 + sv2 * sg,
                            t3 + sv3 * sg,
                        );
                    }
                }
                thread::sync_threads();
                acc0 = 0.0f32;
                acc1 = 0.0f32;
                acc2 = 0.0f32;
                acc3 = 0.0f32;
                vb = find_active_vb(
                    vb as usize + FUSED_CTAS,
                    nv_u as usize,
                    gx,
                    1,
                    ap_at::<i32>(args_u, P_ROUTER_GS),
                    (live_u as usize) * PRE_NSEL,
                    (rows_u as usize) * PRE_NSEL,
                ) as u32;
                ki = 0;
            } else {
                ki += 1;
            }
            idx = (idx + 1) & 3;
        }
    }

    cp_wait(0);
}

/// Stage-7C Verify MoE `d_moe_nctr` key map (disjoint from `512..605`, `750..755`, `840..1240`):
/// - `642`: `V_KEY_GEN` (monotonic per-call gen, bumped `+1` once on `colblk == 0 && tid == 0`)
/// - `643`: `V_KEY_GU_ALL` (`+0: arr` of `ng` experts, `+1: all-GU gen == v_gen`)
/// - `644..684`: `40` colblk arrival counters (`target = live_rows * 10 + 2`, self-resetting)
/// - `1240..1320`: `160` per-expert `(exp_arr, exp_gen)` pairs (2 per 128 B cache line, 64 B sectors)
const S7C_V_KEY_GEN_DN: usize = 642;
const S7C_V_KEY_GU_ALL_DN: usize = 643;
const S7C_V_KEY_TILE_ARR_DN: usize = 644;
const S7C_V_KEY_EXP_BASE_DN: usize = super::fused_st_moe_gateup::S7C_V_KEY_EXP_BASE;

const _: () = assert!(
    S7C_V_KEY_GEN_DN == 642
        && S7C_V_KEY_GU_ALL_DN == 643
        && S7C_V_KEY_TILE_ARR_DN == 644
        && S7C_V_KEY_EXP_BASE_DN == 1_240
        && (S7C_V_KEY_EXP_BASE_DN + 80) * R_CTR_KEY_WORDS <= 286_720,
    "S7C Verify moe_down counter key map mismatch"
);

#[inline(always)]
unsafe fn cp_async16_s_dn(dst_s: u32, src: *const u8) {
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global [%0], [%1], 16;",
            in("r") dst_s,
            in("l") src,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn cp_async16_ca_s_dn(dst_s: u32, src: *const u8) {
    unsafe {
        ptx_asm!(
            "cp.async.ca.shared.global [%0], [%1], 16;",
            in("r") dst_s,
            in("l") src,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn atom_relaxed_u64_dn(p: *mut u64, v: u64) -> u64 {
    let old: u64;
    unsafe {
        ptx_asm!(
            "atom.relaxed.gpu.global.add.u64 %0, [%1], %2;",
            out("=l") old,
            in("l") p as u64,
            in("l") v,
            clobber("memory"),
        );
    }
    old
}

#[inline(always)]
unsafe fn mbar_init_s_dn(bar_s: u32, count: u32) {
    unsafe {
        ptx_asm!(
            "mbarrier.init.shared::cta.b64 [%0], %1;",
            in("r") bar_s,
            in("r") count,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_arrive_s_dn(bar_s: u32) {
    let _state: u64;
    unsafe {
        ptx_asm!(
            "mbarrier.arrive.shared::cta.b64 %0, [%1];",
            out("=l") _state,
            in("r") bar_s,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_inval_s_dn(bar_s: u32) {
    unsafe {
        ptx_asm!(
            "mbarrier.inval.shared::cta.b64 [%0];",
            in("r") bar_s,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_expect_tx_s_dn(bar_s: u32, tx: u32) {
    let _state: u64;
    unsafe {
        ptx_asm!(
            "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;",
            out("=l") _state,
            in("r") bar_s,
            in("r") tx,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn mbar_wait_parity_s_dn(bar_s: u32, parity: u32) {
    loop {
        let done: u32;
        unsafe {
            ptx_asm!(
                "{ .reg .pred %%p0; mbarrier.try_wait.parity.shared::cta.b64 %%p0, [%1], %2, %3; selp.b32 %0, 1, 0, %%p0; }",
                out("=r") done,
                in("r") bar_s,
                in("r") parity,
                in("r") 10_000_000u32,
                clobber("memory"),
            );
        }
        if done != 0 {
            break;
        }
    }
}

#[inline(always)]
unsafe fn bulk_copy_1d_s_dn(dst_s: u32, src: *const u8, bar_s: u32, bytes: u32, l2_pol: u64) {
    unsafe {
        ptx_asm!(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;",
            in("r") dst_s,
            in("l") src as u64,
            in("r") bytes,
            in("r") bar_s,
            in("l") l2_pol,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn st_cg_v2_f32_dn(p: *mut f32, a: f32, b: f32) {
    unsafe {
        ptx_asm!(
            "st.global.cg.v2.f32 [%0], {%1,%2};",
            in("l") p,
            in("f") a,
            in("f") b,
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn store_vdn_wave4_b(warp_b_s: u32, lane: u32, cw: (u64, u64, u64, u64)) {
    let swz = (lane & 4) << 2;
    let dst_b = warp_b_s + (lane << 5);
    unsafe {
        sts_v2_u64_s_dn(dst_b + swz, cw.0, cw.1);
        sts_v2_u64_s_dn(dst_b + (swz ^ 16), cw.2, cw.3);
        ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
    }
}

/// Stage-7C Verify self-closing `64`-col colblk finalizer (`colblk in 0..40`, called by whichever
/// CTA — `moe_down` or `moe_shdown` — delivers the `(live_rows * 10 + 1)`-th arrival after
/// CTA-wide `bar.sync 0, 256; fence.acquire.gpu;`). Pre-loads `w_eff = rw * wsd` ONCE per half-warp
/// (`16x` fewer `R_SLOT`/`R_RW`/`MG_W_WS2` loads via converged `shfl_idx`), reduces `e = 0..10` in
/// exact ascending `fma.rn.f32` order (`0`-ULP bit-exact vs `M = 1` Decode `S7-F5`), and adds
/// `sh * sigmoid(gate)`. When `colblk == 0 && tid == 0`, advances `S7C_V_KEY_GEN_DN` by `+1`.
#[inline(always)]
pub(crate) unsafe fn finalize_colblk64_s7c_verify<const MAX_M: u32>(
    mut args_u: u64,
    mut wt_u: u64,
    mut dt_u: u64,
    mut l_u: u32,
    mut tid: u32,
    mut live_rows: u32,
    mut colblk: u32,
) {
    unsafe {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+l") dt_u,
            inout("+r") l_u,
            inout("+r") tid,
            inout("+r") live_rows,
            inout("+r") colblk,
            clobber("memory"),
        );
    }
    if colblk == 0 && tid == 0 {
        unsafe {
            let nctr = ap_at::<u64>(args_u, R_NCTR);
            atom_release_u64_dn(nctr.add(S7C_V_KEY_GEN_DN * R_CTR_KEY_WORDS), 1);
        }
    }
    let warp = tid >> 5;
    if (warp << 1) < live_rows {
        let r = tid >> 4;
        let q = (tid & 15) as usize;
        let fcol = (colblk as usize) * 64 + q * 4;
        let base_lane = tid & 16;
        let row_live = r < live_rows;
        unsafe {
            let my_w = if row_live && q < PRE_NSEL {
                let slot_r = ap_row::<i32>(args_u, R_SLOT, r, (PRE_NSEL * 4) as u64);
                let rw_r = ap_row::<f32>(args_u, R_RW, r, (PRE_NSEL * 4) as u64);
                let wt_fin = wt_u as *const u64;
                let wb_fin = l_u as usize * super::MG_W_STRIDE;
                let wsd = *wt_fin.add(wb_fin + super::MG_W_WS2) as *const f32;
                let raw_exp = *slot_r.add(q);
                if raw_exp >= 0 && raw_exp < 512 {
                    *rw_r.add(q) * *wsd.add(raw_exp as usize)
                } else {
                    0.0f32
                }
            } else {
                0.0f32
            };
            let my_w_bits = my_w.to_bits();
            let part = ap_at::<f32>(args_u, R_PART);

            let mut t0 = 0.0f32;
            let mut t1 = 0.0f32;
            let mut t2 = 0.0f32;
            let mut t3 = 0.0f32;
            let mut e = 0u32;
            while e < PRE_NSEL as u32 {
                let w = f32::from_bits(shfl_idx_u32_md(my_w_bits, base_lane + e));
                if row_live {
                    let pe_base = ((r as usize) * PRE_NSEL + e as usize) * 2560 + fcol;
                    let (a0, a1, a2, a3) = ld_cg_v4_f32_dn(part.add(pe_base));
                    t0 = fma_rn_f32_md(w, a0, t0);
                    t1 = fma_rn_f32_md(w, a1, t1);
                    t2 = fma_rn_f32_md(w, a2, t2);
                    t3 = fma_rn_f32_md(w, a3, t3);
                }
                e += 1;
            }
            let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            if row_live {
                let gate_ptr = ap_row::<f32>(args_u, R_GATE, r, 4);
                let sh_r = ap_row::<f32>(args_u, R_SH, r, (2560 * 4) as u64);
                let out_r = ap_row::<f32>(args_u, R_OUT, r, (2560 * 4) as u64);
                let sg_t: f32;
                ptx_asm!("tanh.approx.f32 %0, %1;", out("=f") sg_t, in("f") (*gate_ptr) * 0.5f32);
                let sg = sg_t.mul_add(0.5f32, 0.5f32);
                let (sv0, sv1, sv2, sv3) = ld_cg_v4_f32_dn(sh_r.add(fcol));
                o0 = fma_rn_f32_md(sv0, sg, t0);
                o1 = fma_rn_f32_md(sv1, sg, t1);
                o2 = fma_rn_f32_md(sv2, sg, t2);
                o3 = fma_rn_f32_md(sv3, sg, t3);
                super::st_v4_f32(out_r.add(fcol), o0, o1, o2, o3);
            }
            if MAX_M == 8
                && l_u >= 1
                && l_u < 47
                && dt_u != 0
                && super::fused_st_hc_down::hc_pre_norm_fused_ok(args_u, live_rows)
                && arg_u64(args_u, super::fused_st_hc_norm::PRE_COMBINE_ATTN)
                    == arg_u64(args_u, R_OUT)
            {
                let inj_row = arg_u64(args_u, super::fused_st_hc_norm::PRE_COMBINE_INJ_ROW) as usize;
                let inj_base =
                    arg_u64(args_u, super::fused_st_hc_norm::PRE_COMBINE_INJECT) as *const f32;
                let res_base =
                    arg_u64(args_u, super::fused_st_hc_down::HC_NORM_RES_SLOT) as *mut f32;
                let res_stride =
                    arg_u64(args_u, super::fused_st_hc_down::HC_NORM_RES_STRIDE_SLOT) as usize;
                let dp_u = *((dt_u + (super::MG_D_DENSE_PART as u64) * 8) as *const u64);
                let sumsq_base = (dp_u
                    + super::fused_st_hc_down::S7C_V_BASE_FALLBACK_OFF
                    + super::fused_st_hc_down::S7C_V_HC_SUMSQ_OFF)
                    as *mut f32;
                let (mut sq0, mut sq1, mut sq2, mut sq3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                if row_live {
                    let inj_r = inj_base.add((r as usize) * inj_row);
                    let cw0 = super::fused_st_hc_norm::hc_combine_weight(*inj_r);
                    let cw1 = super::fused_st_hc_norm::hc_combine_weight(*inj_r.add(1));
                    let cw2 = super::fused_st_hc_norm::hc_combine_weight(*inj_r.add(2));
                    let cw3 = super::fused_st_hc_norm::hc_combine_weight(*inj_r.add(3));
                    let res_r = res_base.add((r as usize) * res_stride + fcol);
                    let rp0 = res_r;
                    let rp1 = res_r.add(2560);
                    let rp2 = res_r.add(5120);
                    let rp3 = res_r.add(7680);
                    let (r00, r01, r02, r03) = super::tc_ld_l1el_v4_f32(rp0);
                    let (r10, r11, r12, r13) = super::tc_ld_l1el_v4_f32(rp1);
                    let (r20, r21, r22, r23) = super::tc_ld_l1el_v4_f32(rp2);
                    let (r30, r31, r32, r33) = super::tc_ld_l1el_v4_f32(rp3);
                    let (m00, m01, m02, m03) = (
                        r00 + o0 * cw0,
                        r01 + o1 * cw0,
                        r02 + o2 * cw0,
                        r03 + o3 * cw0,
                    );
                    let (m10, m11, m12, m13) = (
                        r10 + o0 * cw1,
                        r11 + o1 * cw1,
                        r12 + o2 * cw1,
                        r13 + o3 * cw1,
                    );
                    let (m20, m21, m22, m23) = (
                        r20 + o0 * cw2,
                        r21 + o1 * cw2,
                        r22 + o2 * cw2,
                        r23 + o3 * cw2,
                    );
                    let (m30, m31, m32, m33) = (
                        r30 + o0 * cw3,
                        r31 + o1 * cw3,
                        r32 + o2 * cw3,
                        r33 + o3 * cw3,
                    );
                    super::st_v4_f32(rp0, m00, m01, m02, m03);
                    super::st_v4_f32(rp1, m10, m11, m12, m13);
                    super::st_v4_f32(rp2, m20, m21, m22, m23);
                    super::st_v4_f32(rp3, m30, m31, m32, m33);
                    sq0 = m00 * m00 + m01 * m01 + m02 * m02 + m03 * m03;
                    sq1 = m10 * m10 + m11 * m11 + m12 * m12 + m13 * m13;
                    sq2 = m20 * m20 + m21 * m21 + m22 * m22 + m23 * m23;
                    sq3 = m30 * m30 + m31 * m31 + m32 * m32 + m33 * m33;
                }
                let mut off = 8u32;
                while off > 0 {
                    let (k0, k1, k2, k3): (f32, f32, f32, f32);
                    ptx_asm!(
                        "shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",
                        out("=f") k0,
                        in("f") sq0,
                        in("r") off,
                    );
                    ptx_asm!(
                        "shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",
                        out("=f") k1,
                        in("f") sq1,
                        in("r") off,
                    );
                    ptx_asm!(
                        "shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",
                        out("=f") k2,
                        in("f") sq2,
                        in("r") off,
                    );
                    ptx_asm!(
                        "shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;",
                        out("=f") k3,
                        in("f") sq3,
                        in("r") off,
                    );
                    sq0 += k0;
                    sq1 += k1;
                    sq2 += k2;
                    sq3 += k3;
                    off >>= 1;
                }
                if row_live && q < 4 {
                    let sq_lane = if q == 0 {
                        sq0
                    } else if q == 1 {
                        sq1
                    } else if q == 2 {
                        sq2
                    } else {
                        sq3
                    };
                    ptx_asm!(
                        "red.relaxed.gpu.global.add.f32 [%0], %1;",
                        in("l") sumsq_base.add((r as usize) * 4 + q),
                        in("f") sq_lane,
                        clobber("memory"),
                    );
                }
            }
        }
    }
    thread::sync_threads();
}

/// Opt-Round-3 + Wave-4 (`M in 1..=16`) 3-stage Bank-0+1 1D TMA cross-`vb` dynamic-queue unified
/// Verify `moe_down` (default ON when `P_GU_FLAGS & P_GU_FLAG_VERIFY_SIMT_0ULP == 0` and 16-B
/// aligned `MG_W_T2S`, multi-row verify/batch ONLY):
/// - Bank 0 (`17,423 B <= 24,576 B`): `OFF_MS` (`64 B`), `OFF_A` (`5,120 B`), `OFF_SFA` (`640 B`),
///   `3` mbarriers (`24 B`), `OFF_FLAG`, `OFF_GU_ALL`, `OFF_VB0`, `OFF_NEXT_VB`, and 128-B-aligned
///   TMA **Slot 2** (`11,520 B` = `5`-`ki` codes + scales).
/// - Bank 1 (`cx.sh_ext_u8(0)`, `23,040 B <= 24,576 B`): TMA **Slots 0 & 1** (`2 x 11,520 B`).
/// - Single `m16n8k64` MMA natively handles `cnt in 1..=16` (`acc0,acc1` = rows `0..8`, `acc2,acc3`
///   = rows `8..16`; weights loaded ONCE, `0` extra MMAs/GPRs).
/// - Dynamic self-resetting work queue (`S7C_V_KEY_Q_DN = 833`, exact `nv_dn + 376` pulls) smoothly
///   absorbs `shdown` + GU wave tails across all `376` CTAs for any `ng in 1..=160`.
#[inline(always)]
unsafe fn run_s7c_verify_down_unified_tma<const MAX_M: u32>(
    cx: &Ctx,
    args_u: u64,
    wt_u: u64,
    l_u: u32,
    tid: u32,
    live_u: u32,
    gen_u: u64,
    sm_s: u32,
) {
    const OFF_MS: u32 = 0; // 16 * 4 B = 64 B
    const OFF_A: u32 = 64; // 10 * 16 * 32 B = 5,120 B (stride 512 B per ki)
    const OFF_SFA: u32 = 5_184; // 10 * 16 * 4 B = 640 B (stride 64 B per ki)
    const OFF_MBAR: u32 = 5_824; // 3 * 8 B = 24 B (16 B aligned)
    const OFF_FLAG: u32 = 5_848; // 4 B
    const OFF_GU_ALL: u32 = 5_852; // 4 B
    const OFF_VB0: u32 = 5_856; // 4 B
    const OFF_NEXT_VB: u32 = 5_860; // 4 B
    const OFF_EMPTY_MBAR: u32 = 5_864; // 3 * 8 B = 24 B (8 B aligned, 8-warp empty-slot mbarriers)
    const OFF_SLOT2: u32 = 5_888; // 128 B aligned; 5 * 2,048 B codes + 5 * 256 B scales = 11,520 B
    const STAGE_BYTES: u32 = 11_520;
    const _: () = assert!(
        OFF_A == 64
            && OFF_SFA == 5_184
            && OFF_MBAR == 5_824
            && OFF_MBAR % 16 == 0
            && OFF_EMPTY_MBAR == 5_864
            && OFF_EMPTY_MBAR % 8 == 0
            && OFF_SLOT2 % 128 == 0
            && OFF_SLOT2 >= OFF_EMPTY_MBAR + 24
            && 15 + (OFF_SLOT2 as usize) + (STAGE_BYTES as usize) <= 24_576
            && (2 * STAGE_BYTES as usize) <= 24_576,
        "S7C Verify TMA moe_down 3-stage SMEM exceeded 24,576 B per-bank budget"
    );

    let ext_s = shared::cvta_generic_to_shared_u32(unsafe { cx.sh_ext_u8(0) } as *const u8);
    let ng = unsafe { *ap_at::<i32>(args_u, P_ROUTER_NG) as u32 };
    let nv_dn = ng * 40;
    let tail_singles = if nv_dn < 512u32 { nv_dn } else { 512u32 };
    let pair_cnt = (nv_dn - tail_singles) >> 1;
    let bulk_end = pair_cnt << 1;
    let total_tickets = pair_cnt + (nv_dn - bulk_end);
    let warp = tid >> 5;
    let lane = tid & 31;
    let a_ld_off = ((lane & 15) << 5) | ((lane >> 4) << 4);
    let b_ld_off_raw = ((lane & 7) << 5) | (((lane >> 3) & 1) << 4);
    let sfa_off_u = (((lane & 1) << 3) | (lane >> 2)) << 2;
    let sfb_off_u = (lane >> 2) << 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w4_raw = unsafe { *wt.add(wb + super::MG_W_T2C) as *const u8 };
    let ws_raw = unsafe { *wt.add(wb + super::MG_W_T2S) as *const u8 };

    macro_rules! slot_addr_dn {
        ($sl:expr) => {{
            let sl_a: u32 = $sl;
            if sl_a == 0 {
                ext_s
            } else if sl_a == 1 {
                ext_s + STAGE_BYTES
            } else {
                sm_s + OFF_SLOT2
            }
        }};
    }

    macro_rules! pull_ticket_dn {
        () => {{
            let nctr = unsafe { ap_at::<u64>(args_u, R_NCTR) };
            let q_p = unsafe {
                nctr.add(super::fused_st_moe_gateup::S7C_V_KEY_Q_DN * R_CTR_KEY_WORDS)
            };
            let v = unsafe { atom_relaxed_u64_dn(q_p, 1) as u32 };
            if (v as u64) + 1 == (total_tickets as u64) + (FUSED_CTAS as u64) {
                unsafe {
                    st_relaxed_gpu_u64_dn(q_p, 0);
                }
            }
            v
        }};
    }

    macro_rules! launch_dn_half {
        ($slot:expr, $vb_t:expr, $half_idx:expr) => {{
            let vb_v: u32 = $vb_t;
            let sl_v: u32 = $slot;
            let hi_v: u32 = $half_idx;
            let g_t = (vb_v * 13_108) >> 19; // vb_v / 40, exact for 0..3200
            let cb_t = vb_v - g_t * 40;
            let m_cnt_t = unsafe { *ap_at::<i32>(args_u, P_ROUTER_GC).add(g_t as usize) as u32 };
            let ms0_t = unsafe { *ap_at::<i32>(args_u, P_ROUTER_GS).add((g_t as usize) * 16) as u32 };
            let exp_t = unsafe {
                (*ap_at::<i32>(args_u, R_SLOT).add(ms0_t as usize)).clamp(0, 511) as u32
            };
            let ki_off = hi_v * 5;
            let w4_p = unsafe {
                w4_raw.add(
                    (exp_t as usize) * 819_200
                        + (cb_t as usize) * (10 * 2_048)
                        + (ki_off as usize) * 2_048,
                )
            };
            let ws_p = unsafe {
                ws_raw.add(
                    (exp_t as usize) * 102_400
                        + (cb_t as usize) * (10 * 256)
                        + (ki_off as usize) * 256,
                )
            };
            let dst_s = slot_addr_dn!(sl_v);
            let bar_s = sm_s + OFF_MBAR + (sl_v << 3);
            // Wave-8 P0: Verify MoE down weights are read once per CTA; always stream `evict_first`.
            let l2_pol = unsafe { l2_policy_evict_first_dn() };
            unsafe {
                mbar_expect_tx_s_dn(bar_s, STAGE_BYTES);
                bulk_copy_1d_s_dn(dst_s, w4_p, bar_s, 10_240, l2_pol);
                bulk_copy_1d_s_dn(dst_s + 10_240, ws_p, bar_s, 1_280, l2_pol);
            }
            if hi_v == 0 {
                unsafe {
                    let wsd_p = (*wt.add(wb + super::MG_W_WS2) as *const u8)
                        .add((exp_t as usize) * 4);
                    prefetch_l2_evict_last_dn(wsd_p);
                    if g_t + 1 < ng {
                        prefetch_l2_dn(
                            ap_at::<i32>(args_u, P_ROUTER_GC).add((g_t + 1) as usize) as *const u8,
                        );
                        prefetch_l2_dn(
                            ap_at::<i32>(args_u, P_ROUTER_GS).add(((g_t + 1) as usize) * 16)
                                as *const u8,
                        );
                    }
                    if m_cnt_t >= 2 {
                        prefetch_l2_dn(ws_p.add(1_280));
                        prefetch_l2_dn(ws_p.add(1_280 + 512));
                        if cb_t + 1 < 40 {
                            prefetch_l2_dn(ws_p.add(10 * 256));
                        }
                    }
                }
            }
        }};
    }

    // 1. Prologue: init 3 mbarriers & launch `vb0` (Slots 0, 1) + `vb1` half 0 (Slot 2)
    //    (using paired bulk tickets for low atomic/expert-reload overhead and single-colblk tail).
    if tid == 0 {
        unsafe {
            mbar_init_s_dn(sm_s + OFF_MBAR, 1);
            mbar_init_s_dn(sm_s + OFF_MBAR + 8, 1);
            mbar_init_s_dn(sm_s + OFF_MBAR + 16, 1);
            mbar_init_s_dn(sm_s + OFF_EMPTY_MBAR, 8);
            mbar_init_s_dn(sm_s + OFF_EMPTY_MBAR + 8, 8);
            mbar_init_s_dn(sm_s + OFF_EMPTY_MBAR + 16, 8);
            fence_proxy_async_dn();
        }
        let t0 = pull_ticket_dn!();
        if t0 < pair_cnt {
            let vb0 = t0 << 1;
            let vb1 = vb0 + 1;
            unsafe {
                st_shared_u32(sm_s + OFF_VB0, vb0);
                st_shared_u32(sm_s + OFF_NEXT_VB, vb1);
            }
            launch_dn_half!(0u32, vb0, 0u32);
            launch_dn_half!(1u32, vb0, 1u32);
            launch_dn_half!(2u32, vb1, 0u32);
        } else if t0 < total_tickets {
            let vb0 = bulk_end + (t0 - pair_cnt);
            let t1 = pull_ticket_dn!();
            let vb1 = if t1 < total_tickets {
                bulk_end + (t1 - pair_cnt)
            } else {
                nv_dn
            };
            unsafe {
                st_shared_u32(sm_s + OFF_VB0, vb0);
                st_shared_u32(sm_s + OFF_NEXT_VB, vb1);
            }
            launch_dn_half!(0u32, vb0, 0u32);
            launch_dn_half!(1u32, vb0, 1u32);
            if vb1 < nv_dn {
                launch_dn_half!(2u32, vb1, 0u32);
            }
        } else {
            unsafe {
                st_shared_u32(sm_s + OFF_VB0, nv_dn);
                st_shared_u32(sm_s + OFF_NEXT_VB, nv_dn);
            }
        }
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }

    let mut vb = unsafe { ld_shared_u32(sm_s + OFF_VB0) };
    let mut s0 = 0u32;
    let mut phase_mask = 0u32;
    let mut empty_phase_mask = 0u32;
    let mut gu_all_acq = 0u32;
    let mut acq_g_idx = u32::MAX;

    while vb < nv_dn {
        let s1 = if s0 == 2 { 0 } else { s0 + 1 };
        let s2 = if s1 == 2 { 0 } else { s1 + 1 };
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..3200
        let colblk = vb - g_idx * 40;

        let grp_cnt = unsafe { ap_at::<i32>(args_u, P_ROUTER_GC) };
        let cnt = unsafe { *grp_cnt.add(g_idx as usize) as u32 };
        if cnt == 0 || cnt > 16 {
            unsafe {
                ptx_asm!("trap;");
            }
        }

        // 2 & 3. Acquire `V_KEY_GU_ALL` once (or `exp_gen[g_idx]` once per distinct `g_idx` with tight
        //        poll, avoiding repeated `CCTL.IVALL` + `OFF_A`/`OFF_SFA`/`OFF_MS` re-staging across
        //        consecutive `colblk`s of the same already-acquired expert!).
        if g_idx != acq_g_idx {
            let grp_slot = unsafe { ap_at::<i32>(args_u, P_ROUTER_GS) };
            let ms_lane = if lane < cnt {
                unsafe { *grp_slot.add((g_idx as usize) * 16 + lane as usize) as u32 }
            } else {
                0u32
            };
            let tok_lane = (ms_lane * 6_554) >> 16;
            let sel_lane = ms_lane - tok_lane * 10;
            if tid < cnt {
                unsafe {
                    st_shared_u32(sm_s + OFF_MS + (tid << 2), ms_lane);
                }
            }

            if gu_all_acq == 0 {
                if tid == 0 {
                    let nctr = unsafe { ap_at::<u64>(args_u, R_NCTR) };
                    let all_gen_p = unsafe { nctr.add(S7C_V_KEY_GU_ALL_DN * R_CTR_KEY_WORDS + 1) };
                    let all_ready =
                        if unsafe { super::ld_relaxed_gpu_u64(all_gen_p as *const u64) } == gen_u {
                            1u32
                        } else {
                            let exp_gen_off = (S7C_V_KEY_EXP_BASE_DN + (g_idx as usize >> 1))
                                * R_CTR_KEY_WORDS
                                + ((g_idx as usize & 1) << 3)
                                + 1;
                            let exp_gen_p = unsafe { nctr.add(exp_gen_off) };
                            while unsafe { super::ld_relaxed_gpu_u64(exp_gen_p as *const u64) }
                                != gen_u
                            {}
                            if unsafe { super::ld_relaxed_gpu_u64(all_gen_p as *const u64) } == gen_u
                            {
                                1u32
                            } else {
                                0u32
                            }
                        };
                    unsafe {
                        st_shared_u32(sm_s + OFF_GU_ALL, all_ready);
                    }
                }
                unsafe {
                    ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
                }
                gu_all_acq = unsafe { ld_shared_u32(sm_s + OFF_GU_ALL) };
            }

            // Stage L1-cached `y_q[0..cnt][0..10]` into Bank 0 (`cp.async.ca` + L1 `u32` scales).
            let n_a = cnt * 20;
            let mut base_a = 0u32;
            while base_a < n_a {
                let ia = base_a + tid;
                if (ia & !31) < n_a {
                    let active = ia < n_a;
                    let m = if active { (ia * 3_277) >> 16 } else { 0 };
                    let tok_m = unsafe { shfl_idx_u32_md(tok_lane, m) };
                    let sel_m = unsafe { shfl_idx_u32_md(sel_lane, m) } as usize;
                    if active {
                        let rem = ia - m * 20;
                        let ki_s = rem >> 1;
                        let half_s = rem & 1;
                        let a_ptr = unsafe {
                            ap_row::<u8>(args_u, R_A4, tok_m, (PRE_NSEL * 10 * 32) as u64)
                        };
                        unsafe {
                            cp_async16_ca_s_dn(
                                sm_s + OFF_A + (ki_s << 9) + (m << 5) + (half_s << 4),
                                a_ptr.add(
                                    (sel_m * 10 + ki_s as usize) * 32 + (half_s as usize) * 16,
                                ),
                            );
                        }
                    }
                }
                base_a += 256;
            }
            let n_sf = cnt * 10;
            let warp_base = tid & !31;
            if warp_base < n_sf {
                let active = tid < n_sf;
                let m = if active { (tid * 6_554) >> 16 } else { 0 };
                let tok_m = unsafe { shfl_idx_u32_md(tok_lane, m) };
                let sel_m = unsafe { shfl_idx_u32_md(sel_lane, m) } as usize;
                if active {
                    let ki_s = tid - m * 10;
                    let asc_ptr = unsafe {
                        ap_row::<u8>(args_u, R_ASC, tok_m, (PRE_NSEL * 10 * 4) as u64)
                    };
                    let w = unsafe {
                        *(asc_ptr.add((sel_m * 10 + ki_s as usize) * 4) as *const u32)
                    };
                    unsafe {
                        st_shared_u32(sm_s + OFF_SFA + (ki_s << 6) + (m << 2), w);
                    }
                }
            }
            unsafe {
                cp_commit();
                cp_wait(0);
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
            acq_g_idx = g_idx;
        }

        // 4. Execute Half 0 (`s0`) & Half 1 (`s1`) direct-accum TC `mma` with 2 full stages (`46.1 KB/SM`)
        //    permanently in flight across `s0`, `s1`, `s2`.
        let nvb_cur = unsafe { ld_shared_u32(sm_s + OFF_NEXT_VB) };
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        macro_rules! eval_dn_tma_5 {
            ($ki_base:expr, $st_s:expr) => {{
                let st_addr: u32 = $st_s;
                let mut t = 0u32;
                while t < 5 {
                    let cur_ki = ($ki_base) + t;
                    let a_addr = sm_s + OFF_A + (cur_ki << 9) + a_ld_off;
                    let (a0, a1, a2, a3): (u32, u32, u32, u32);
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                            out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3,
                            in("r") a_addr,
                        );
                    }
                    let sfa = unsafe { ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 6) + sfa_off_u) };
                    let b_addr = st_addr + (t << 11) + (warp << 8) + b_ld_off_raw;
                    let (b0, b1): (u32, u32);
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b0, out("=r") b1, in("r") b_addr,
                        );
                    }
                    let sfb = unsafe {
                        ld_shared_u32(st_addr + 10_240 + (t << 8) + (warp << 5) + sfb_off_u)
                    };
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") acc0, inout("+f") acc1, inout("+f") acc2, inout("+f") acc3,
                            in("r") a0, in("r") a1, in("r") a2, in("r") a3,
                            in("r") b0, in("r") b1,
                            in("r") sfa, in("h") 0u16, in("h") 0u16,
                            in("r") sfb, in("h") 0u16, in("h") 0u16,
                        );
                    }
                    t += 1;
                }
            }};
        }

        unsafe {
            mbar_wait_parity_s_dn(sm_s + OFF_MBAR + (s0 << 3), (phase_mask >> s0) & 1);
        }
        eval_dn_tma_5!(0u32, slot_addr_dn!(s0));
        phase_mask ^= 1u32 << s0;
        unsafe {
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
        }
        let empty_bar_s = sm_s + OFF_EMPTY_MBAR + (s0 << 3);
        if lane == 0 {
            unsafe {
                mbar_arrive_s_dn(empty_bar_s);
            }
        }
        if tid == 0 && nvb_cur < nv_dn {
            unsafe {
                mbar_wait_parity_s_dn(empty_bar_s, (empty_phase_mask >> s0) & 1);
            }
            launch_dn_half!(s0, nvb_cur, 1u32);
        }
        empty_phase_mask ^= 1u32 << s0;

        unsafe {
            mbar_wait_parity_s_dn(sm_s + OFF_MBAR + (s1 << 3), (phase_mask >> s1) & 1);
        }
        eval_dn_tma_5!(5u32, slot_addr_dn!(s1));
        phase_mask ^= 1u32 << s1;

        // 5. Store L2-hot `R_PART`, pull `vb2` & launch `(vb2, half 0)` into freed `s1`, bump `colblk`.
        if ar < cnt {
            let ms_w = unsafe { ld_shared_u32(sm_s + OFF_MS + (ar << 2)) as usize };
            let col = (colblk as usize) * 64 + (warp as usize) * 8 + (ac as usize);
            let part = unsafe { ap_at::<f32>(args_u, R_PART) };
            unsafe {
                st_cg_v2_f32_dn(part.add(ms_w * 2560 + col), acc0, acc1);
            }
            if MAX_M > 8 && ar + 8 < cnt {
                let ms_w1 = unsafe { ld_shared_u32(sm_s + OFF_MS + ((ar + 8) << 2)) as usize };
                unsafe {
                    st_cg_v2_f32_dn(part.add(ms_w1 * 2560 + col), acc2, acc3);
                }
            }
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        if tid == 0 {
            let nctr = unsafe { ap_at::<u64>(args_u, R_NCTR) };
            let slot =
                unsafe { nctr.add((S7C_V_KEY_TILE_ARR_DN + colblk as usize) * R_CTR_KEY_WORDS) };
            let old = unsafe { atom_release_u64_dn(slot, cnt as u64) };
            let mut live_t = live_u;
            unsafe {
                ptx_asm!("", inout("+r") live_t);
            }
            let target_arr = (live_t as u64) * 10 + 2;
            let win = if old + (cnt as u64) == target_arr {
                unsafe {
                    st_relaxed_gpu_u64_dn(slot, 0);
                }
                1u32
            } else {
                0u32
            };
            unsafe {
                st_shared_u32(sm_s + OFF_FLAG, win);
            }
            if win == 0 && nvb_cur < nv_dn {
                let vb2 = if nvb_cur < bulk_end && (nvb_cur & 1) == 0 {
                    nvb_cur + 1
                } else {
                    let t2 = pull_ticket_dn!();
                    if t2 < pair_cnt {
                        t2 << 1
                    } else if t2 < total_tickets {
                        bulk_end + (t2 - pair_cnt)
                    } else {
                        nv_dn
                    }
                };
                unsafe {
                    st_shared_u32(sm_s + OFF_NEXT_VB, vb2);
                }
                if vb2 < nv_dn {
                    launch_dn_half!(s1, vb2, 0u32);
                }
            }
        }
        unsafe {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
        if unsafe { ld_shared_u32(sm_s + OFF_FLAG) } != 0 {
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                finalize_colblk64_s7c_verify::<MAX_M>(
                    args_u, wt_u, cx.dt, l_u, tid, live_u, colblk,
                );
            }
            if tid == 0 && nvb_cur < nv_dn {
                let vb2 = if nvb_cur < bulk_end && (nvb_cur & 1) == 0 {
                    nvb_cur + 1
                } else {
                    let t2 = pull_ticket_dn!();
                    if t2 < pair_cnt {
                        t2 << 1
                    } else if t2 < total_tickets {
                        bulk_end + (t2 - pair_cnt)
                    } else {
                        nv_dn
                    }
                };
                unsafe {
                    st_shared_u32(sm_s + OFF_NEXT_VB, vb2);
                }
                if vb2 < nv_dn {
                    launch_dn_half!(s1, vb2, 0u32);
                }
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            }
        }

        vb = nvb_cur;
        s0 = s2;
    }

    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
    if tid == 0 {
        unsafe {
            mbar_inval_s_dn(sm_s + OFF_MBAR);
            mbar_inval_s_dn(sm_s + OFF_MBAR + 8);
            mbar_inval_s_dn(sm_s + OFF_MBAR + 16);
            mbar_inval_s_dn(sm_s + OFF_EMPTY_MBAR);
            mbar_inval_s_dn(sm_s + OFF_EMPTY_MBAR + 8);
            mbar_inval_s_dn(sm_s + OFF_EMPTY_MBAR + 16);
        }
    }
    unsafe {
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    }
}

#[inline(always)]
pub(crate) unsafe fn run_s7c_verify_down_unified_cap<const MAX_M: u32>(
    cx: &Ctx,
    l: u32,
    r_cta: u32,
    live_rows: u32,
    v_gen: u64,
    gu_gx: u32,
) {
    const OFF_MS: u32 = 0; // 16 * 4 B = 64 B (`ms[0..cnt]` cached once per vb)
    const OFF_A: u32 = 64; // 10 * 16 * 32 B = 5,120 B (`[ki][m:0..16][32 B]`, stride 512 B)
    const OFF_SFA: u32 = 5_184; // 10 * 16 * 4 B = 640 B (`[ki][m:0..16][4 B]`, stride 64 B)
    const OFF_B: u32 = 5_824; // 8 warps * 1,024 B = 8,192 B (16 B aligned)
    const OFF_FLAG: u32 = 14_016; // 4 B colblk-finalize winner flag
    const OFF_GU_ALL: u32 = 14_020; // 4 B disjoint all-GU acquire flag (never aliases OFF_FLAG)
    const _: () = assert!(
        OFF_A == 64
            && OFF_SFA == 5_184
            && OFF_B == 5_824
            && OFF_B % 16 == 0
            && OFF_FLAG == 14_016
            && OFF_GU_ALL == 14_020
            && 15 + (OFF_GU_ALL as usize) + 4 <= 24_576
            && 15 + (OFF_GU_ALL as usize) + 4 <= super::fused::SH_F32 * 4,
        "S7E Verify moe_down SMEM exceeded 24,576 B budget"
    );

    let sm0_s = shared::cvta_generic_to_shared_u32(unsafe { cx.sh_f32(0) } as *const u8);
    let mut sm_s = (sm0_s + 15) & !15;
    let mut args_u = cx.args;
    let mut wt_u = cx.wt;
    let mut l_u = l;
    let mut r_cta_u = r_cta;
    let mut tid = cx.tid as u32;
    let mut live_u = live_rows;
    let mut gen_u = v_gen;
    let mut gu_gx_u = gu_gx;
    unsafe {
        ptx_asm!(
            "",
            inout("+r") sm_s,
            inout("+l") args_u,
            inout("+l") wt_u,
            inout("+r") l_u,
            inout("+r") r_cta_u,
            inout("+r") tid,
            inout("+r") live_u,
            inout("+l") gen_u,
            inout("+r") gu_gx_u,
            clobber("memory"),
        );
    }

    let wt = wt_u as *const u64;
    let wb = (l_u as usize) * super::MG_W_STRIDE;
    let w4_raw = unsafe { *wt.add(wb + super::MG_W_T2C) as *const u8 };
    let ws_raw = unsafe { *wt.add(wb + super::MG_W_T2S) as *const u8 };
    let simt_0ulp = (unsafe {
        super::arg_u64(args_u, super::fused_st_moe_gateup::P_GU_FLAGS)
    } & super::fused_st_moe_gateup::P_GU_FLAG_VERIFY_SIMT_0ULP)
        != 0;
    if !simt_0ulp && (((ws_raw as usize) & 15) == 0) {
        run_s7c_verify_down_unified_tma::<MAX_M>(cx, args_u, wt_u, l_u, tid, live_u, gen_u, sm_s);
        return;
    }

    let ng = unsafe { *ap_at::<i32>(args_u, P_ROUTER_NG) as u32 };
    let nv_dn = ng * 40;
    let rem_gu = (ng * gu_gx_u) % 376;
    let r_dn = if r_cta_u >= rem_gu {
        r_cta_u - rem_gu
    } else {
        r_cta_u + 376 - rem_gu
    };
    let warp = tid >> 5;
    let lane = tid & 31;
    let sub_t = lane >> 3;
    let ri = lane & 7;
    let c16 = ((lane >> 3) & 1) ^ ((ri >> 2) & 1);
    let b_ld_off = (ri << 5) | (c16 << 4);
    let a_ld_off = ((lane & 15) << 5) | ((lane >> 4) << 4);
    let sfa_off_u = (((lane & 1) << 3) | (lane >> 2)) << 2;
    let sfb_row = lane >> 2;
    let ar = lane >> 2;
    let ac = (lane & 3) << 1;

    let mut gu_all_acq = 0u32;
    let mut vb = r_dn;
    while vb < nv_dn {
        let g_idx = (vb * 13_108) >> 19; // vb / 40, exact for 0..16359
        let colblk = vb - g_idx * 40;

        let grp_cnt = unsafe { ap_at::<i32>(args_u, P_ROUTER_GC) };
        let grp_slot = unsafe { ap_at::<i32>(args_u, P_ROUTER_GS) };
        let cnt = unsafe { *grp_cnt.add(g_idx as usize) as u32 };
        if cnt == 0 || cnt > 16 {
            unsafe {
                ptx_asm!("trap;");
            }
        }
        // Cache `ms[0..cnt]` ONCE per warp (L1-cached Phase-1 read-only) + store `OFF_MS` for Step 5.
        let ms_lane = if lane < cnt {
            unsafe { *grp_slot.add((g_idx as usize) * 16 + lane as usize) as u32 }
        } else {
            0u32
        };
        let tok_lane = (ms_lane * 6_554) >> 16;
        let sel_lane = ms_lane - tok_lane * 10;
        if tid < cnt {
            unsafe {
                st_shared_u32(sm_s + OFF_MS + (tid << 2), ms_lane);
            }
        }
        let ms0 = unsafe { shfl_idx_u32_md(ms_lane, 0) };
        let exp_id = unsafe {
            (*ap_at::<i32>(args_u, R_SLOT).add(ms0 as usize)).clamp(0, 511) as u32
        };

        let w4_tile = unsafe {
            w4_raw.add(
                (exp_id as usize) * 819_200
                    + (colblk as usize) * (10 * 2048)
                    + (warp as usize) * 256
                    + (ri as usize) * 32,
            )
        };
        let ws_tile = unsafe {
            ws_raw.add(
                (exp_id as usize) * 102_400
                    + (colblk as usize) * (10 * 256)
                    + (warp as usize) * 32
                    + (ri as usize) * 4,
            )
        };

        macro_rules! load_vdn_wave4 {
            ($wave_ki:expr) => {{
                let my_ki: u32 = ($wave_ki) + sub_t;
                if my_ki < 10 {
                    let wp = unsafe { w4_tile.add((my_ki as usize) << 11) };
                    let l2_pol = unsafe { l2_policy_evict_first_dn() };
                    let cw = unsafe { w_ldg_v4_u64_l2hint_dn(wp as *const u32, l2_pol) };
                    let sfb = unsafe {
                        ld_nc_u32_l2hint_dn(ws_tile.add((my_ki as usize) << 8) as *const u32, l2_pol)
                    };
                    (cw, sfb)
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u32)
                }
            }};
        }

        // 1. Pre-issue Waves 0..1 (`ki = 0..8`) + opening Wave 2 L2 prefetch BEFORE poll/staging.
        let (cw0, sfb0) = load_vdn_wave4!(0u32);
        let (cw1, sfb1) = load_vdn_wave4!(4u32);
        if vb == r_dn && sub_t < 2 && (ri & 3) == 0 {
            let my_ki = 8u32 + sub_t;
            let pw = unsafe { w4_tile.add((my_ki as usize) << 11) };
            if cnt >= 2 {
                unsafe {
                    prefetch_l2_evict_last_dn(pw);
                    if ri == 0 {
                        prefetch_l2_evict_last_dn(ws_tile.add((my_ki as usize) << 8));
                    }
                }
            } else {
                unsafe {
                    prefetch_l2_dn(pw);
                    if ri == 0 {
                        prefetch_l2_dn(ws_tile.add((my_ki as usize) << 8));
                    }
                }
            }
        }

        // 2. Acquire all-GU completion (`V_KEY_GU_ALL`, key `643`) ONCE per CTA; once acquired,
        //    skip per-`vb` `exp_gen` poll, `bar.sync 0, 256`, and `CCTL.IVALL` L1 cache flush!
        if gu_all_acq == 0 {
            if tid == 0 {
                let nctr = unsafe { ap_at::<u64>(args_u, R_NCTR) };
                let all_gen_p = unsafe { nctr.add(S7C_V_KEY_GU_ALL_DN * R_CTR_KEY_WORDS + 1) };
                let all_ready = if unsafe { super::ld_relaxed_gpu_u64(all_gen_p as *const u64) } == gen_u {
                    1u32
                } else {
                    let exp_gen_off = (S7C_V_KEY_EXP_BASE_DN + (g_idx as usize >> 1)) * R_CTR_KEY_WORDS
                        + ((g_idx as usize & 1) << 3)
                        + 1;
                    let exp_gen_p = unsafe { nctr.add(exp_gen_off) };
                    while unsafe { super::ld_relaxed_gpu_u64(exp_gen_p as *const u64) } != gen_u {}
                    if unsafe { super::ld_relaxed_gpu_u64(all_gen_p as *const u64) } == gen_u {
                        1u32
                    } else {
                        0u32
                    }
                };
                unsafe {
                    st_shared_u32(sm_s + OFF_GU_ALL, all_ready);
                }
            }
            unsafe {
                ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));
            }
            gu_all_acq = unsafe { ld_shared_u32(sm_s + OFF_GU_ALL) };
        }

        // 3. Stage `y_q[0..cnt][0..10]` (`<= 5,120 B` codes + `<= 640 B` scales) using converged
        //    warp-shuffle `tok_lane`/`sel_lane` (`0` redundant global `grp_slot` loads).
        let n_a = cnt * 20;
        let mut base_a = 0u32;
        while base_a < n_a {
            let ia = base_a + tid;
            if (ia & !31) < n_a {
                let active = ia < n_a;
                let m = if active { (ia * 3_277) >> 16 } else { 0 };
                let tok_m = unsafe { shfl_idx_u32_md(tok_lane, m) };
                let sel_m = unsafe { shfl_idx_u32_md(sel_lane, m) } as usize;
                if active {
                    let rem = ia - m * 20;
                    let ki_s = rem >> 1;
                    let half_s = rem & 1;
                    let a_ptr =
                        unsafe { ap_row::<u8>(args_u, R_A4, tok_m, (PRE_NSEL * 10 * 32) as u64) };
                    unsafe {
                        cp_async16_s_dn(
                            sm_s + OFF_A + (ki_s << 9) + (m << 5) + (half_s << 4),
                            a_ptr.add((sel_m * 10 + ki_s as usize) * 32 + (half_s as usize) * 16),
                        );
                    }
                }
            }
            base_a += 256;
        }
        let n_sf = cnt * 10;
        let warp_base = tid & !31;
        if warp_base < n_sf {
            let active = tid < n_sf;
            let m = if active { (tid * 6_554) >> 16 } else { 0 };
            let tok_m = unsafe { shfl_idx_u32_md(tok_lane, m) };
            let sel_m = unsafe { shfl_idx_u32_md(sel_lane, m) } as usize;
            if active {
                let ki_s = tid - m * 10;
                let asc_ptr =
                    unsafe { ap_row::<u8>(args_u, R_ASC, tok_m, (PRE_NSEL * 10 * 4) as u64) };
                let w = unsafe {
                    ld_cg_u32_dn(asc_ptr.add((sel_m * 10 + ki_s as usize) * 4) as *const u32)
                };
                unsafe {
                    st_shared_u32(sm_s + OFF_SFA + (ki_s << 6) + (m << 2), w);
                }
            }
        }
        unsafe {
            cp_commit();
            cp_wait(0);
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }

        // 4. Execute Waves 0..2 (`ki = 0..10`): fresh `mma(0.0)` + exact `acc += d` `0-ULP` order.
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let warp_b_s = sm_s + OFF_B + (warp << 10);
        macro_rules! eval_vdn_wave {
            ($wave_ki:expr, $n_tiles:expr, $sfb_raw:expr) => {{
                let mut t = 0u32;
                while t < $n_tiles {
                    let cur_ki = ($wave_ki) + t;
                    let a_addr = sm_s + OFF_A + (cur_ki << 9) + a_ld_off;
                    let a0: u32;
                    let a1: u32;
                    let a2: u32;
                    let a3: u32;
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                            out("=r") a0,
                            out("=r") a1,
                            out("=r") a2,
                            out("=r") a3,
                            in("r") a_addr,
                        );
                    }
                    let sfa = unsafe { ld_shared_u32(sm_s + OFF_SFA + (cur_ki << 6) + sfa_off_u) };
                    let b_addr = warp_b_s + (t << 8) + b_ld_off;
                    let b0: u32;
                    let b1: u32;
                    unsafe {
                        ptx_asm!(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                            out("=r") b0,
                            out("=r") b1,
                            in("r") b_addr,
                        );
                    }
                    let sfb = unsafe { shfl_idx_u32_md($sfb_raw, (t << 3) | sfb_row) };
                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
                            inout("+f") d0,
                            inout("+f") d1,
                            inout("+f") d2,
                            inout("+f") d3,
                            in("r") a0,
                            in("r") a1,
                            in("r") a2,
                            in("r") a3,
                            in("r") b0,
                            in("r") b1,
                            in("r") sfa,
                            in("h") 0u16,
                            in("h") 0u16,
                            in("r") sfb,
                            in("h") 0u16,
                            in("h") 0u16,
                        );
                    }
                    acc0 += d0;
                    acc1 += d1;
                    acc2 += d2;
                    acc3 += d3;
                    t += 1;
                }
                unsafe {
                    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
                }
            }};
        }

        unsafe {
            store_vdn_wave4_b(warp_b_s, lane, cw0);
        }
        let (cw2, sfb2) = load_vdn_wave4!(8u32);
        eval_vdn_wave!(0u32, 4u32, sfb0);
        unsafe {
            store_vdn_wave4_b(warp_b_s, lane, cw1);
        }
        eval_vdn_wave!(4u32, 4u32, sfb1);
        unsafe {
            store_vdn_wave4_b(warp_b_s, lane, cw2);
        }
        eval_vdn_wave!(8u32, 2u32, sfb2);

        // Zero-GPR cross-`vb` (`vb + 376`) full-tile (`Waves 0..2 = 46.08 KB/SM`) L2 prefetch
        // BEFORE Step 5 (`R_PART` store + `2` `bar.sync`s + `colblk` atomic + optional finalizer).
        let next_vb = vb + 376;
        if next_vb < nv_dn && (ri & 3) == 0 {
            let ng_idx = (next_vb * 13_108) >> 19;
            let ncolblk = next_vb - ng_idx * 40;
            let ncnt = unsafe { *grp_cnt.add(ng_idx as usize) as u32 };
            let nms0 = unsafe { *grp_slot.add((ng_idx as usize) * 16) as u32 };
            let nexp = unsafe {
                (*ap_at::<i32>(args_u, R_SLOT).add(nms0 as usize)).clamp(0, 511) as u32
            };
            let nw4 = unsafe {
                w4_raw.add(
                    (nexp as usize) * 819_200
                        + (ncolblk as usize) * (10 * 2048)
                        + (warp as usize) * 256
                        + (ri as usize) * 32
                        + (sub_t as usize) * 2048,
                )
            };
            if ncnt >= 2 {
                unsafe {
                    prefetch_l2_evict_last_dn(nw4);
                    prefetch_l2_evict_last_dn(nw4.add(4 << 11));
                    if sub_t < 2 {
                        prefetch_l2_evict_last_dn(nw4.add(8 << 11));
                    }
                }
            } else {
                unsafe {
                    prefetch_l2_dn(nw4);
                    prefetch_l2_dn(nw4.add(4 << 11));
                    if sub_t < 2 {
                        prefetch_l2_dn(nw4.add(8 << 11));
                    }
                }
            }
            if ri == 0 {
                let nws = unsafe {
                    ws_raw.add(
                        (nexp as usize) * 102_400
                            + (ncolblk as usize) * (10 * 256)
                            + (warp as usize) * 32
                            + (sub_t as usize) * 256,
                    )
                };
                if ncnt >= 2 {
                    unsafe {
                        prefetch_l2_evict_last_dn(nws);
                        prefetch_l2_evict_last_dn(nws.add(4 << 8));
                        if sub_t < 2 {
                            prefetch_l2_evict_last_dn(nws.add(8 << 8));
                        }
                    }
                } else {
                    unsafe {
                        prefetch_l2_dn(nws);
                        prefetch_l2_dn(nws.add(4 << 8));
                        if sub_t < 2 {
                            prefetch_l2_dn(nws.add(8 << 8));
                        }
                    }
                }
            }
        }

        // 5. Write L2-hot partials `R_PART[ms * 2560 + col]` + self-closing colblk arrival.
        if ar < cnt {
            let ms_w = unsafe { ld_shared_u32(sm_s + OFF_MS + (ar << 2)) as usize };
            let col = (colblk as usize) * 64 + (warp as usize) * 8 + (ac as usize);
            let part = unsafe { ap_at::<f32>(args_u, R_PART) };
            unsafe {
                st_cg_v2_f32_dn(part.add(ms_w * 2560 + col), acc0, acc1);
            }
            if MAX_M > 8 && ar + 8 < cnt {
                let ms_w1 = unsafe { ld_shared_u32(sm_s + OFF_MS + ((ar + 8) << 2)) as usize };
                unsafe {
                    st_cg_v2_f32_dn(part.add(ms_w1 * 2560 + col), acc2, acc3);
                }
            }
        }
        thread::sync_threads();

        if tid == 0 {
            let nctr = unsafe { ap_at::<u64>(args_u, R_NCTR) };
            let slot = unsafe { nctr.add((S7C_V_KEY_TILE_ARR_DN + colblk as usize) * R_CTR_KEY_WORDS) };
            let old = unsafe { atom_release_u64_dn(slot, cnt as u64) };
            let mut live_t = live_u;
            unsafe {
                ptx_asm!("", inout("+r") live_t);
            }
            let target_arr = (live_t as u64) * 10 + 2;
            let win = if old + (cnt as u64) == target_arr {
                unsafe {
                    st_relaxed_gpu_u64_dn(slot, 0);
                }
                1u32
            } else {
                0u32
            };
            unsafe {
                st_shared_u32(sm_s + OFF_FLAG, win);
            }
        }
        thread::sync_threads();
        if unsafe { ld_shared_u32(sm_s + OFF_FLAG) } != 0 {
            unsafe {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                finalize_colblk64_s7c_verify::<MAX_M>(
                    args_u, wt_u, cx.dt, l_u, tid, live_u, colblk,
                );
            }
        }

        vb += 376;
    }
}

// ===========================================================================
// Wide-`W` (`W = 1..=1024`) Grouped NVFP4 MoE DOWN Tensor Core (`T1-DN-64x64` &
// `T1-DN-128x64`): `spk = 1`, pure 1D TMA (`UBLKCP.S.G`) for `B`, `SFB`, and
// contiguous `a4d_grp`, 8-colblk L2-striped scheduling, self-resetting `nctr`
// (`460 + colblk`), and full `r in 0..rows` deterministic `e = 0..10` finalize.
// ===========================================================================

#[inline(always)]
unsafe fn mbar_init_dn(bar: *mut u8, count: u32) {
    let a = shared::cvta_generic_to_shared_u32(bar as *const u8);
    ptx_asm!(
        "mbarrier.init.shared::cta.b64 [%0], %1;",
        in("r") a,
        in("r") count,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn mbar_inval_dn(bar: *mut u8) {
    let a = shared::cvta_generic_to_shared_u32(bar as *const u8);
    ptx_asm!(
        "mbarrier.inval.shared::cta.b64 [%0];",
        in("r") a,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn fence_proxy_async_dn() {
    ptx_asm!("fence.proxy.async.shared::cta;", clobber("memory"));
}

#[inline(always)]
unsafe fn mbar_expect_tx_dn(bar: *mut u8, tx: u32) {
    let a = shared::cvta_generic_to_shared_u32(bar as *const u8);
    let _state: u64;
    ptx_asm!(
        "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;",
        out("=l") _state,
        in("r") a,
        in("r") tx,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn mbar_wait_parity_dn(bar: *const u8, parity: u32) {
    let a = shared::cvta_generic_to_shared_u32(bar);
    loop {
        let done: u32;
        ptx_asm!(
            "{ .reg .pred %%p0; mbarrier.try_wait.parity.shared::cta.b64 %%p0, [%1], %2; selp.b32 %0, 1, 0, %%p0; }",
            out("=r") done,
            in("r") a,
            in("r") parity,
            clobber("memory"),
        );
        if done != 0 {
            break;
        }
    }
}

#[inline(always)]
unsafe fn bulk_copy_1d_dn(
    dst: *mut u8,
    src: *const u8,
    mbar: *mut u8,
    bytes: u32,
    l2_pol: u64,
) {
    let d = shared::cvta_generic_to_shared_u32(dst as *const u8);
    let b = shared::cvta_generic_to_shared_u32(mbar as *const u8);
    ptx_asm!(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;",
        in("r") d,
        in("l") src,
        in("r") bytes,
        in("r") b,
        in("l") l2_pol,
        clobber("memory"),
    );
}

#[inline(always)]
fn decode_striped_dn_vb(vb: u32, ng: u32) -> (usize, usize) {
    // GRID_PRE_UNION_X == 40 = 5 stripes x 8 colblks -> vb < 5 * (ng * 8), so stripe in 0..5.
    // Branchless subtraction eliminates u32 div (`I2F`/`MUFU.RCP` ~10 scratch GPRs) inside MMA loops.
    const _: () = assert!(GRID_PRE_UNION_X == 40);
    let stripe_tiles = ng << 3;
    let mut stripe = 0u32;
    let mut rem = vb;
    if rem >= stripe_tiles {
        rem -= stripe_tiles;
        stripe += 1;
    }
    if rem >= stripe_tiles {
        rem -= stripe_tiles;
        stripe += 1;
    }
    if rem >= stripe_tiles {
        rem -= stripe_tiles;
        stripe += 1;
    }
    if rem >= stripe_tiles {
        rem -= stripe_tiles;
        stripe += 1;
    }
    let g_idx = (rem >> 3) as usize;
    let colblk = ((stripe << 3) + (rem & 7)) as usize;
    (g_idx, colblk)
}

#[inline(always)]
unsafe fn mma_dn_loaded_a(
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    sfa: u32,
    c_b: *const u8,
    c_fb: *const u8,
    lane: i32,
    acc0: &mut f32,
    acc1: &mut f32,
    acc2: &mut f32,
    acc3: &mut f32,
) {
    let b_addr = shared::cvta_generic_to_shared_u32(
        c_b.add((b_row_offset_of(lane) * 32 + b_column_byte_of(lane)) as usize),
    );
    let b0: u32;
    let b1: u32;
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
        out("=r") b0,
        out("=r") b1,
        in("r") b_addr,
    );
    let sfb = core::ptr::read_unaligned(c_fb.add((sfb_row_of(lane) * 4) as usize) as *const u32);
    ptx_asm!(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
        inout("+f") *acc0,
        inout("+f") *acc1,
        inout("+f") *acc2,
        inout("+f") *acc3,
        in("r") a0,
        in("r") a1,
        in("r") a2,
        in("r") a3,
        in("r") b0,
        in("r") b1,
        in("r") sfa,
        in("h") 0u16,
        in("h") 0u16,
        in("r") sfb,
        in("h") 0u16,
        in("h") 0u16,
    );
}

/// L3-A5: all-`376`-CTA cooperative finalize replacing the serial `8`-CTA `finalize_colblk_wide`
/// (`nctr` tail stall). Partitioned into `4` rows x `64` contiguous quads (`256` cols = `10`
/// col-tiles across `nn = 2560`, `2,560` tiles at `W = 1024`), with warp-parallel `slot`/`rw`/
/// `wsd`/`sigmoid` broadcast via `shfl.sync.idx.b32` (`1x` metadata read per 32 threads),
/// coalesced `ld.global.v2.u32` (BF16) / `ld.global.v4.f32` (FP32), and `0`-ULP exact `e=0..10`
/// accumulation order.
#[inline(always)]
unsafe fn finalize_all_wide(
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        clobber("memory"),
    );
    let nn_u = super::arg_u64(args_u, R_N) as u32;
    let nn = nn_u as usize;
    let r_wf = super::arg_u64(args_u, R_WIDE_FLAGS);
    let dk1_bf16 = r_wf != 0 && ((r_wf >> 2) & 4) != 0;
    let n_col_tiles = (nn_u + 255) >> 8;
    let n_row_tiles = (rows_u + 3) >> 2;
    let nv_fin = n_row_tiles * n_col_tiles;

    let part = ap_at::<f32>(args_u, R_PART);
    let part_u32 = part as *const u32;
    let wt_fin = wt_u as *const u64;
    let wb_fin = (l_u as usize) * super::MG_W_STRIDE;
    let wsd = *wt_fin.add(wb_fin + super::MG_W_WS2) as *const f32;

    let r_loc = tid_u >> 6; // 0..4 (warp-uniform: 2 warps per row)
    let q = tid_u & 63; // 0..64 contiguous quads (256 floats)
    let lane = tid_u & 31;

    let mut vb = bx_u;
    while vb < nv_fin {
        let rt = if n_col_tiles == 10 {
            (vb * 52_429) >> 19 // vb / 10, exact for 0..81920 (W <= 2048 -> nv_fin <= 5120)
        } else {
            vb / n_col_tiles
        };
        let ct = vb - rt * n_col_tiles;
        let r = (rt << 2) + r_loc;
        if r < rows_u {
            // `r` is warp-uniform (`r_loc = tid >> 6 = wid >> 1`), so all 32 lanes converge
            // across `shfl.sync.idx.b32` below.
            let slot_r = ap_row::<i32>(args_u, R_SLOT, r, (PRE_NSEL * 4) as u64);
            let rw_r = ap_row::<f32>(args_u, R_RW, r, (PRE_NSEL * 4) as u64);
            let w_lane = if lane < PRE_NSEL as u32 {
                let raw_exp = *slot_r.add(lane as usize);
                if raw_exp >= 0 && raw_exp < 512 {
                    *rw_r.add(lane as usize) * *wsd.add(raw_exp as usize)
                } else {
                    0.0f32
                }
            } else {
                0.0f32
            };
            let sg_lane = if lane == 0 {
                let gate_ptr = ap_row::<f32>(args_u, R_GATE, r, 4);
                sigmoid(*gate_ptr)
            } else {
                0.0f32
            };
            let sg = shfl_idx_f32_dn(sg_lane, 0);

            let fcol = ((ct << 8) + (q << 2)) as usize;
            let valid_col = fcol + 4 <= nn;
            let mut t0 = 0.0f32;
            let mut t1 = 0.0f32;
            let mut t2 = 0.0f32;
            let mut t3 = 0.0f32;
            let row_part_base = (r as usize) * PRE_NSEL * nn + fcol;
            let mut e = 0u32;
            while e < PRE_NSEL as u32 {
                let w = shfl_idx_f32_dn(w_lane, e);
                if valid_col {
                    let pe_base = row_part_base + (e as usize) * nn;
                    let (a0, a1, a2, a3) = if dk1_bf16 {
                        let (p0, p1) = ld_v2_u32_dn(part_u32.add(pe_base >> 1));
                        (
                            f32::from_bits((p0 & 0xFFFF) << 16),
                            f32::from_bits(p0 & 0xFFFF_0000),
                            f32::from_bits((p1 & 0xFFFF) << 16),
                            f32::from_bits(p1 & 0xFFFF_0000),
                        )
                    } else {
                        super::ld_v4_f32(part.add(pe_base))
                    };
                    t0 += w * a0;
                    t1 += w * a1;
                    t2 += w * a2;
                    t3 += w * a3;
                }
                e += 1;
            }
            if valid_col {
                let sh_r = ap_row::<f32>(args_u, R_SH, r, (nn * 4) as u64);
                let out_r = ap_row::<f32>(args_u, R_OUT, r, (nn * 4) as u64);
                let (sv0, sv1, sv2, sv3) = super::ld_v4_f32(sh_r.add(fcol));
                super::st_v4_f32(
                    out_r.add(fcol),
                    t0 + sv0 * sg,
                    t1 + sv1 * sg,
                    t2 + sv2 * sg,
                    t3 + sv3 * sg,
                );
            }
        }
        vb += FUSED_CTAS as u32;
    }
}

#[inline(always)]
unsafe fn store_wide_dn_half_coalesced(
    w_ep: *mut u8,
    part: *mut f32,
    nn: usize,
    col_w: usize,
    dk1_bf16: bool,
    lane_e: u32,
    ms_val: u32,
    v00: f32,
    v01: f32,
    v10: f32,
    v11: f32,
    v20: f32,
    v21: f32,
    v30: f32,
    v31: f32,
) {
    let ar = lane_e >> 2;
    let q = (lane_e & 3) as usize;
    if dk1_bf16 {
        let w_ep_u32 = w_ep as *mut u32;
        let part_u32 = part as *mut u32;
        let row_sub = lane_e >> 3;
        let col_v2 = (lane_e & 7) as usize;
        let mut pass = 0u32;
        while pass < 2 {
            let base_ar = pass << 2;
            if ar >= base_ar && ar < base_ar + 4 {
                let r_i = ((ar - base_ar) << 4) as usize;
                *w_ep_u32.add(r_i + q) = super::cvt_rn_bf16x2(v00, v01);
                *w_ep_u32.add(r_i + 4 + q) = super::cvt_rn_bf16x2(v10, v11);
                *w_ep_u32.add(r_i + 8 + q) = super::cvt_rn_bf16x2(v20, v21);
                *w_ep_u32.add(r_i + 12 + q) = super::cvt_rn_bf16x2(v30, v31);
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let ms_r = shfl_idx_u32_md(ms_val, (base_ar + row_sub) << 2);
            if ms_r != 0xFFFF_FFFFu32 {
                let s_i = ((row_sub << 4) as usize) + col_v2 * 2;
                let p0 = *w_ep_u32.add(s_i);
                let p1 = *w_ep_u32.add(s_i + 1);
                let dst_off = (((ms_r as usize) * nn + col_w) >> 1) + col_v2 * 2;
                st_v2_u32_dn(part_u32.add(dst_off), p0, p1);
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            pass += 1;
        }
    } else {
        let w_ep_f32 = w_ep as *mut f32;
        let row_sub = (lane_e >> 3) & 1;
        let col_v4 = (lane_e & 7) as usize;
        let mut pass = 0u32;
        while pass < 4 {
            let base_ar = pass << 1;
            if ar >= base_ar && ar < base_ar + 2 {
                let r_i = ((ar - base_ar) << 5) as usize;
                let c_i = q << 1;
                *w_ep_f32.add(r_i + c_i) = v00;
                *w_ep_f32.add(r_i + c_i + 1) = v01;
                *w_ep_f32.add(r_i + 8 + c_i) = v10;
                *w_ep_f32.add(r_i + 8 + c_i + 1) = v11;
                *w_ep_f32.add(r_i + 16 + c_i) = v20;
                *w_ep_f32.add(r_i + 16 + c_i + 1) = v21;
                *w_ep_f32.add(r_i + 24 + c_i) = v30;
                *w_ep_f32.add(r_i + 24 + c_i + 1) = v31;
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            let ms_r = shfl_idx_u32_md(ms_val, (base_ar + row_sub) << 2);
            if lane_e < 16 && ms_r != 0xFFFF_FFFFu32 {
                let s_i = ((row_sub << 5) as usize) + col_v4 * 4;
                let e0 = *w_ep_f32.add(s_i);
                let e1 = *w_ep_f32.add(s_i + 1);
                let e2 = *w_ep_f32.add(s_i + 2);
                let e3 = *w_ep_f32.add(s_i + 3);
                super::st_v4_f32(
                    part.add((ms_r as usize) * nn + col_w + col_v4 * 4),
                    e0,
                    e1,
                    e2,
                    e3,
                );
            }
            ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
            pass += 1;
        }
    }
}

#[inline(always)]
unsafe fn stage_wide_dn<const BM: usize>(
    args_u: u64,
    n_u: u32,
    ng: u32,
    k_iters: usize,
    rows_u: u32,
    flags_u: u32,
    tid: usize,
    st_ptr: *mut u8,
    mbar_s: *mut u8,
    meta_ptr: *mut u8,
    vb_p: u32,
    ki_p: usize,
) {
    let grouped_a4d = (flags_u & 1) != 0;
    let tma_en = (flags_u & 2) != 0;
    let nsel_tot = (rows_u as usize) * PRE_NSEL;
    let ptr_cache = meta_ptr.add(32) as *const u64;
    let pf_tma = meta_ptr.add(80) as *mut u64;
    let pf_idx = meta_ptr.add(96) as *mut u32;

    let a_bytes_max = BM * 32;
    let sfa_bytes_max = BM * 4;
    let d_a = st_ptr;
    let d_fa = d_a.add(a_bytes_max);
    let d_b = d_fa.add(sfa_bytes_max);
    let d_fb = d_b.add(B_BYTES_UNION);

    let w4 = *ptr_cache.add(0) as *const u8;
    let w_scale = *ptr_cache.add(1) as *const u8;

    // B & SFB: 1D TMA (`UBLKCP.S.G` + adaptive `evict_last` on hot `cnt >= 8` / `evict_first` on cold)
    // + idle-warp `+2`-K-group L2 weight+scale prefetch when `tma_en`, else `cp.async.cg`.
    let pf_pol = meta_ptr.add(96 + BM * 4) as *mut u64;
    if tma_en {
        if tid == 0 {
            let (w_base, s_base, l2_pol, is_hot) = if ki_p == 0 {
                let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS);
                let (g_idx, colblk) = decode_striped_dn_vb(vb_p, ng);
                let td = *tiles.add(g_idx);
                let exp = td.expert as usize;
                // Wave-8 P0: only tag `evict_last` when a subsequent M-tile of the SAME expert
                // will reuse these weights (`td.expert == tiles[g_idx + 1].expert`).
                let hot = g_idx + 1 < (ng as usize) && (*tiles.add(g_idx + 1)).expert == td.expert;
                let pol = if hot {
                    *pf_pol.add(0)
                } else {
                    *ptr_cache.add(4)
                };
                let wb = exp * ((n_u as usize) * (k_iters * 32)) + colblk * k_iters * 2048;
                let sb = exp * ((n_u as usize) * (k_iters * 4)) + colblk * k_iters * 256;
                *pf_tma.add(0) = wb as u64;
                *pf_tma.add(1) = sb as u64;
                *pf_pol.add(1) = pol;
                *pf_pol.add(2) = if hot { 1u64 } else { 0u64 };
                (wb, sb, pol, hot)
            } else {
                (
                    *pf_tma.add(0) as usize,
                    *pf_tma.add(1) as usize,
                    *pf_pol.add(1),
                    *pf_pol.add(2) != 0,
                )
            };
            let w_off = w_base + ki_p * 2048;
            let s_off = s_base + ki_p * 256;
            mbar_expect_tx_dn(mbar_s, 2048 + 256);
            bulk_copy_1d_dn(d_b, w4.add(w_off), mbar_s, 2048, l2_pol);
            bulk_copy_1d_dn(d_fb, w_scale.add(s_off), mbar_s, 256, l2_pol);
            if ki_p == 0 && k_iters > 2 {
                let s_pf = s_base + 512;
                if is_hot {
                    prefetch_l2_evict_last_dn(w_scale.add(s_pf));
                    prefetch_l2_evict_last_dn(w_scale.add(s_pf + 128));
                } else {
                    prefetch_l2_dn(w_scale.add(s_pf));
                    prefetch_l2_dn(w_scale.add(s_pf + 128));
                }
            }
        } else if ki_p >= 3 && ki_p + 2 < k_iters && tid >= 128 && tid < 146 {
            let w_pf = *pf_tma.add(0) as usize + (ki_p + 2) * 2048;
            let s_pf = *pf_tma.add(1) as usize + (ki_p + 2) * 256;
            let is_hot = *pf_pol.add(2) != 0;
            let t2 = tid - 128;
            let p = if t2 < 16 {
                w4.add(w_pf + t2 * 128)
            } else {
                w_scale.add(s_pf + (t2 - 16) * 128)
            };
            if is_hot {
                prefetch_l2_evict_last_dn(p);
            } else {
                prefetch_l2_dn(p);
            }
        }
    } else if tid < 128 {
        let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS);
        let (g_idx, colblk) = decode_striped_dn_vb(vb_p, ng);
        let exp = (*tiles.add(g_idx)).expert as usize;
        let tile_p = colblk * k_iters + ki_p;
        let w_off = exp * ((n_u as usize) * (k_iters * 32)) + tile_p * 2048;
        let s_off = exp * ((n_u as usize) * (k_iters * 4)) + tile_p * 256;
        cp_async16(d_b.add(tid * 16), w4.add(w_off + tid * 16));
        if tid < 16 {
            cp_async16(d_fb.add(tid * 16), w_scale.add(s_off + tid * 16));
        }
    }

    // L3-A5 + Stage-6: hoisted per-tile token index + async `cp.async.ca` SFA (0 sync LDG stall).
    if tid < BM {
        let idx_v = if ki_p == 0 {
            let tiles = ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS);
            let (g_idx, _) = decode_striped_dn_vb(vb_p, ng);
            let td = *tiles.add(g_idx);
            let v = if tid < td.cnt as usize {
                let s_idx = td.ms_off as usize + tid;
                if grouped_a4d {
                    s_idx as u32
                } else {
                    let mu_ms = *ptr_cache.add(5) as *const i32;
                    let ms = *mu_ms.add(s_idx) as u32;
                    let tok = (ms * 52_429) >> 19;
                    (tok << 4) | (ms - tok * 10)
                }
            } else {
                0xFFFF_FFFFu32
            };
            *pf_idx.add(tid) = v;
            v
        } else {
            *pf_idx.add(tid)
        };
        if idx_v != 0xFFFF_FFFFu32 {
            let swz = ((tid >> 2) & 1) << 4;
            if grouped_a4d {
                let a4d_grp = *ptr_cache.add(2) as *const u8;
                let ascd_grp = *ptr_cache.add(3) as *const u8;
                let key = ki_p * nsel_tot + idx_v as usize;
                let src_a = a4d_grp.add(key * 32);
                cp_async16(d_a.add(tid * 32 + swz), src_a);
                cp_async16(d_a.add(tid * 32 + (swz ^ 16)), src_a.add(16));
                cp_async4_ca_dn(d_fa.add(tid * 4), ascd_grp.add(key * 4));
            } else {
                let tok = idx_v >> 4;
                let sel = (idx_v & 15) as usize;
                let a4_row_bytes = (PRE_NSEL * k_iters * 32) as u64;
                let asc_row_bytes = (PRE_NSEL * k_iters * 4) as u64;
                let a_ptr = ap_row::<u8>(args_u, R_A4, tok, a4_row_bytes);
                let asc_ptr = ap_row::<u8>(args_u, R_ASC, tok, asc_row_bytes);
                let off_k = sel * k_iters + ki_p;
                cp_async16(d_a.add(tid * 32 + swz), a_ptr.add(off_k * 32));
                cp_async16(d_a.add(tid * 32 + (swz ^ 16)), a_ptr.add(off_k * 32 + 16));
                cp_async4_ca_dn(d_fa.add(tid * 4), asc_ptr.add(off_k * 4));
            }
        } else {
            *(d_fa as *mut u32).add(tid) = 0;
        }
    }
}

struct WideDnCfg<const BM: usize>;

impl<const BM: usize> WideDnCfg<BM> {
    const STAGE_W: usize = BM * 32 + BM * 4 + B_BYTES_UNION + SFB_BYTES_UNION;
    const MBAR_OFF_W: usize = 4 * Self::STAGE_W;
    const EP_OFF_W: usize = (Self::MBAR_OFF_W + 96 + BM * 4 + 24 + 127) & !127;
    const OK: () = assert!(
        Self::EP_OFF_W + 2048 + 128 <= super::fused::ARENA_WIRED_MAX * 4
            && Self::STAGE_W % 128 == 0
            && Self::MBAR_OFF_W % 128 == 0
    );
}

const _: () = {
    let () = WideDnCfg::<32>::OK;
    let () = WideDnCfg::<64>::OK;
};

/// `T1-DN-{32,64}x64` (`BM in {32, 64}, BN = 64, BK = 64, NS = 4`, `<= 20,992 B <= 24,576 B`,
/// `WM = 4, WN = 2`, `16` acc regs, `0` spills, `spk = 1`): pure 1D TMA (`UBLKCP.S.G` + `L2::evict_first`)
/// + hoisted tile/token metadata + async `cp.async.ca` SFA + warp-private coalesced SMEM epilogue.
#[inline(always)]
unsafe fn run_pre_wide_dn_bm<const BM: usize>(
    cx: &Ctx,
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        clobber("memory"),
    );
    const NS_W: usize = 4;

    // Pack (grouped_a4d, tma_en, dk1_bf16) into 1 GPR: bit0=grouped_a4d, bit1=tma_en, bit2=dk1_bf16.
    let r_wf = super::arg_u64(args_u, R_WIDE_FLAGS);
    let mut flags_u: u32 = if r_wf != 0 {
        ((r_wf >> 2) & 7) as u32
    } else {
        0b011u32
    };

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 127) & !127) as *mut u8;
    let meta_ptr = sm.add(WideDnCfg::<BM>::MBAR_OFF_W);
    if tid_u == 0 {
        if (flags_u & 2) != 0 {
            let mut s = 0usize;
            while s < NS_W {
                mbar_init_dn(meta_ptr.add(s * 8), 1);
                s += 1;
            }
            fence_proxy_async_dn();
        }
        let ptr_cache = meta_ptr.add(32) as *mut u64;
        let wt = wt_u as *const u64;
        let wb = (l_u as usize) * super::MG_W_STRIDE;
        *ptr_cache.add(0) = *wt.add(wb + super::MG_W_T2C);
        *ptr_cache.add(1) = *wt.add(wb + super::MG_W_T2S);
        *ptr_cache.add(2) = super::arg_u64(args_u, R_A4);
        *ptr_cache.add(3) = super::arg_u64(args_u, R_ASC);
        *ptr_cache.add(4) = l2_policy_evict_first_dn();
        *ptr_cache.add(5) = super::arg_u64(args_u, P_ROUTER_MS);
        *(meta_ptr.add(96 + BM * 4) as *mut u64) = l2_policy_evict_last_dn();
    }
    thread::sync_threads();

    let mut ng = *ap_at::<i32>(args_u, P_ROUTER_NG) as u32;
    let mut n_u = super::arg_u64(args_u, R_N) as u32;
    let k_iters = (super::arg_u64(args_u, R_K) as usize) / 64;
    let k_iters_u = k_iters as u32;
    let gx = GRID_PRE_UNION_X as u32;
    let nv_u = ng * gx;

    let mut vb = bx_u;
    let mut step = 0u32;
    let mut pf_vb = vb;
    let mut pf_step = 0u32;
    let mut wr_slot = 0usize;
    let mut rd_slot = 0usize;
    let mut rd_phase = 0u32;
    let mut cnt_cur = 0usize;

    let mut pf = 0usize;
    while pf < NS_W - 1 {
        if pf_vb < nv_u {
            stage_wide_dn::<BM>(
                args_u,
                n_u,
                ng,
                k_iters,
                rows_u,
                flags_u,
                tid_u as usize,
                sm.add(wr_slot * WideDnCfg::<BM>::STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += FUSED_CTAS as u32;
            }
        }
        cp_commit();
        wr_slot = (wr_slot + 1) & 3;
        pf += 1;
    }

    let mut d00 = 0.0f32;
    let mut d01 = 0.0f32;
    let mut d02 = 0.0f32;
    let mut d03 = 0.0f32;
    let mut d10 = 0.0f32;
    let mut d11 = 0.0f32;
    let mut d12 = 0.0f32;
    let mut d13 = 0.0f32;
    let mut d20 = 0.0f32;
    let mut d21 = 0.0f32;
    let mut d22 = 0.0f32;
    let mut d23 = 0.0f32;
    let mut d30 = 0.0f32;
    let mut d31 = 0.0f32;
    let mut d32 = 0.0f32;
    let mut d33 = 0.0f32;

    while vb < nv_u {
        let last_step = step + 1 >= k_iters_u;
        cp_wait((NS_W - 2) as u32);
        if (flags_u & 2) != 0 {
            mbar_wait_parity_dn(sm.add(WideDnCfg::<BM>::MBAR_OFF_W + rd_slot * 8), rd_phase);
        }
        thread::sync_threads();

        if pf_vb < nv_u {
            stage_wide_dn::<BM>(
                args_u,
                n_u,
                ng,
                k_iters,
                rows_u,
                flags_u,
                tid_u as usize,
                sm.add(wr_slot * WideDnCfg::<BM>::STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += FUSED_CTAS as u32;
            }
        }
        cp_commit();
        wr_slot = (wr_slot + 1) & 3;

        if step == 0 {
            let (g_idx, _) = decode_striped_dn_vb(vb, ng);
            let td = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS).add(g_idx);
            cnt_cur = td.cnt as usize;
        }
        let mut tid_m = tid_u;
        ptx_asm!("", inout("+r") tid_m);
        let wid = (tid_m >> 5) as usize;
        let lane = (tid_m & 31) as i32;
        let m0 = (wid >> 1) * 16;
        let n8_base = (wid & 1) * 4;
        if m0 < cnt_cur {
            let st = sm.add(rd_slot * WideDnCfg::<BM>::STAGE_W);
            let c_a = st.add(m0 * 32);
            let c_fa = st.add(BM * 32 + m0 * 4);
            let c_b = st.add(BM * 36);
            let c_fb = c_b.add(B_BYTES_UNION);

            let a0: u32;
            let a1: u32;
            let a2: u32;
            let a3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0, out("=r") a1, out("=r") a2, out("=r") a3, in("r") a_addr,
            );
            let sfa =
                core::ptr::read_unaligned(c_fa.add((sfa_row_of(lane) * 4) as usize) as *const u32);

            mma_dn_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_b.add(n8_base * 256),
                c_fb.add(n8_base * 32),
                lane,
                &mut d00,
                &mut d01,
                &mut d02,
                &mut d03,
            );
            mma_dn_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_b.add((n8_base + 1) * 256),
                c_fb.add((n8_base + 1) * 32),
                lane,
                &mut d10,
                &mut d11,
                &mut d12,
                &mut d13,
            );
            mma_dn_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_b.add((n8_base + 2) * 256),
                c_fb.add((n8_base + 2) * 32),
                lane,
                &mut d20,
                &mut d21,
                &mut d22,
                &mut d23,
            );
            mma_dn_loaded_a(
                a0,
                a1,
                a2,
                a3,
                sfa,
                c_b.add((n8_base + 3) * 256),
                c_fb.add((n8_base + 3) * 32),
                lane,
                &mut d30,
                &mut d31,
                &mut d32,
                &mut d33,
            );
        }

        if last_step {
            // R2 zero-spill + L3-A5: hoist 1x `ms0`/`ms1` loads & fence before `part` stores;
            // serial per-colblk finalize moved out of loop to 376-CTA `sub_bar_sync` + `finalize_all_wide`.
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") vb,
                inout("+r") tid_u,
                inout("+r") flags_u,
                inout("+r") ng,
                inout("+r") n_u,
                inout("+f") d00, inout("+f") d01, inout("+f") d02, inout("+f") d03,
                inout("+f") d10, inout("+f") d11, inout("+f") d12, inout("+f") d13,
                inout("+f") d20, inout("+f") d21, inout("+f") d22, inout("+f") d23,
                inout("+f") d30, inout("+f") d31, inout("+f") d32, inout("+f") d33,
                clobber("memory"),
            );
            let (g_idx_e, colblk) = decode_striped_dn_vb(vb, ng);
            let td_e =
                *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS).add(g_idx_e);
            let cnt_e = td_e.cnt as u32;
            let wid_e = tid_u >> 5;
            let m0_e = (wid_e >> 1) << 4;
            if m0_e < cnt_e {
                let lane_e = tid_u & 31;
                let ar = lane_e >> 2;
                let q_e = lane_e & 3;
                let r_lo = m0_e + ar;
                let r_hi = r_lo + 8;
                let ms_off = td_e.ms_off as u32;
                let mu_ms = ap_at::<i32>(args_u, P_ROUTER_MS);
                let mut ms0 = if q_e == 0 && r_lo < cnt_e {
                    *mu_ms.add((ms_off + r_lo) as usize) as u32
                } else {
                    0xFFFF_FFFFu32
                };
                let mut ms1 = if q_e == 0 && r_hi < cnt_e {
                    *mu_ms.add((ms_off + r_hi) as usize) as u32
                } else {
                    0xFFFF_FFFFu32
                };
                let mut col_w_u =
                    (colblk as u32) * (COL_TILE_UNION as u32) + ((wid_e & 1) << 5);
                let mut lane_ep = lane_e;
                let mut wid_ep = wid_e;
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") ms0,
                    inout("+r") ms1,
                    inout("+r") col_w_u,
                    inout("+r") n_u,
                    inout("+r") flags_u,
                    inout("+r") lane_ep,
                    inout("+r") wid_ep,
                    clobber("memory"),
                );
                let part = ap_at::<f32>(args_u, R_PART);
                let dk1_bf16 = (flags_u & 4) != 0;
                let nn = n_u as usize;
                let w_ep = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8)
                    .add(WideDnCfg::<BM>::EP_OFF_W + (wid_ep as usize) * 256);
                store_wide_dn_half_coalesced(
                    w_ep,
                    part,
                    nn,
                    col_w_u as usize,
                    dk1_bf16,
                    lane_ep,
                    ms0,
                    d00,
                    d01,
                    d10,
                    d11,
                    d20,
                    d21,
                    d30,
                    d31,
                );
                store_wide_dn_half_coalesced(
                    w_ep,
                    part,
                    nn,
                    col_w_u as usize,
                    dk1_bf16,
                    lane_ep,
                    ms1,
                    d02,
                    d03,
                    d12,
                    d13,
                    d22,
                    d23,
                    d32,
                    d33,
                );
            }

            d00 = 0.0;
            d01 = 0.0;
            d02 = 0.0;
            d03 = 0.0;
            d10 = 0.0;
            d11 = 0.0;
            d12 = 0.0;
            d13 = 0.0;
            d20 = 0.0;
            d21 = 0.0;
            d22 = 0.0;
            d23 = 0.0;
            d30 = 0.0;
            d31 = 0.0;
            d32 = 0.0;
            d33 = 0.0;
            step = 0;
            vb += FUSED_CTAS as u32;
        } else {
            step += 1;
        }
        rd_slot = (rd_slot + 1) & 3;
        if rd_slot == 0 {
            rd_phase ^= 1;
        }
    }

    cp_wait(0);
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+r") tid_u,
        inout("+r") flags_u,
        clobber("memory"),
    );
    if (flags_u & 2) != 0 {
        if tid_u == 0 {
            let mbar_end = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8)
                .add(WideDnCfg::<BM>::MBAR_OFF_W);
            let mut s = 0usize;
            while s < NS_W {
                mbar_inval_dn(mbar_end.add(s * 8));
                s += 1;
            }
        }
        thread::sync_threads();
    }
}

/// `T1-DN-128x64` (`BM = 128, BN = 64, BK = 64, NS = 3`, `20,800 B <= 24,576 B`, `WM = 4, WN = 2`,
/// `32` acc regs / `~88` GPRs, `0` spills, `spk = 1`): recommended for `W > 512` (`W = 1024`).
#[inline(always)]
unsafe fn run_pre_wide_dn_bm128(
    cx: &Ctx,
    mut wt_u: u64,
    mut args_u: u64,
    mut bx_u: u32,
    mut tid_u: u32,
    mut l_u: u32,
    mut rows_u: u32,
) {
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        inout("+r") rows_u,
        clobber("memory"),
    );
    const BM: usize = 128;
    const NS_W: usize = 3;
    const STAGE_W: usize = BM * 32 + BM * 4 + B_BYTES_UNION + SFB_BYTES_UNION; // 6,912 B
    const MBAR_OFF_W: usize = NS_W * STAGE_W; // 20,736 B
    const EP_OFF_W: usize = (MBAR_OFF_W + 96 + BM * 4 + 127) & !127; // 21,376 B (+ 2,048 B = 23,424 B)
    const _: () = assert!(
        EP_OFF_W + 2048 + 128 <= super::fused::ARENA_WIRED_MAX * 4
            && STAGE_W % 128 == 0
            && MBAR_OFF_W % 128 == 0
    );

    // Pack (grouped_a4d, tma_en, dk1_bf16) into 1 GPR: bit0=grouped_a4d, bit1=tma_en, bit2=dk1_bf16.
    let r_wf = super::arg_u64(args_u, R_WIDE_FLAGS);
    let mut flags_u: u32 = if r_wf != 0 {
        ((r_wf >> 2) & 7) as u32
    } else {
        0b011u32
    };

    let sm0 = cx.sh_f32(0) as usize;
    let sm = ((sm0 + 127) & !127) as *mut u8;
    let meta_ptr = sm.add(MBAR_OFF_W);
    if tid_u == 0 {
        if (flags_u & 2) != 0 {
            let mut s = 0usize;
            while s < NS_W {
                mbar_init_dn(meta_ptr.add(s * 8), 1);
                s += 1;
            }
            fence_proxy_async_dn();
        }
        let ptr_cache = meta_ptr.add(32) as *mut u64;
        let wt = wt_u as *const u64;
        let wb = (l_u as usize) * super::MG_W_STRIDE;
        *ptr_cache.add(0) = *wt.add(wb + super::MG_W_T2C);
        *ptr_cache.add(1) = *wt.add(wb + super::MG_W_T2S);
        *ptr_cache.add(2) = super::arg_u64(args_u, R_A4);
        *ptr_cache.add(3) = super::arg_u64(args_u, R_ASC);
        *ptr_cache.add(4) = l2_policy_evict_first_dn();
        *ptr_cache.add(5) = super::arg_u64(args_u, P_ROUTER_MS);
        *(meta_ptr.add(96 + BM * 4) as *mut u64) = l2_policy_evict_last_dn();
    }
    thread::sync_threads();

    let mut ng = *ap_at::<i32>(args_u, P_ROUTER_NG) as u32;
    let mut n_u = super::arg_u64(args_u, R_N) as u32;
    let k_iters = (super::arg_u64(args_u, R_K) as usize) / 64;
    let k_iters_u = k_iters as u32;
    let gx = GRID_PRE_UNION_X as u32;
    let nv_u = ng * gx;

    let mut vb = bx_u;
    let mut step = 0u32;
    let mut pf_vb = vb;
    let mut pf_step = 0u32;
    let mut wr_slot = 0usize;
    let mut rd_slot = 0usize;
    let mut rd_phase = 0u32;
    let mut cnt_cur = 0usize;

    let mut pf = 0usize;
    while pf < NS_W - 1 {
        if pf_vb < nv_u {
            stage_wide_dn::<BM>(
                args_u,
                n_u,
                ng,
                k_iters,
                rows_u,
                flags_u,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += FUSED_CTAS as u32;
            }
        }
        cp_commit();
        wr_slot += 1;
        if wr_slot == NS_W {
            wr_slot = 0;
        }
        pf += 1;
    }

    let mut a00 = 0.0f32;
    let mut a01 = 0.0f32;
    let mut a02 = 0.0f32;
    let mut a03 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    let mut a20 = 0.0f32;
    let mut a21 = 0.0f32;
    let mut a22 = 0.0f32;
    let mut a23 = 0.0f32;
    let mut a30 = 0.0f32;
    let mut a31 = 0.0f32;
    let mut a32 = 0.0f32;
    let mut a33 = 0.0f32;
    let mut b00 = 0.0f32;
    let mut b01 = 0.0f32;
    let mut b02 = 0.0f32;
    let mut b03 = 0.0f32;
    let mut b10 = 0.0f32;
    let mut b11 = 0.0f32;
    let mut b12 = 0.0f32;
    let mut b13 = 0.0f32;
    let mut b20 = 0.0f32;
    let mut b21 = 0.0f32;
    let mut b22 = 0.0f32;
    let mut b23 = 0.0f32;
    let mut b30 = 0.0f32;
    let mut b31 = 0.0f32;
    let mut b32 = 0.0f32;
    let mut b33 = 0.0f32;

    while vb < nv_u {
        let last_step = step + 1 >= k_iters_u;
        cp_wait((NS_W - 2) as u32);
        if (flags_u & 2) != 0 {
            mbar_wait_parity_dn(sm.add(MBAR_OFF_W + rd_slot * 8), rd_phase);
        }
        thread::sync_threads();

        if pf_vb < nv_u {
            stage_wide_dn::<BM>(
                args_u,
                n_u,
                ng,
                k_iters,
                rows_u,
                flags_u,
                tid_u as usize,
                sm.add(wr_slot * STAGE_W),
                meta_ptr.add(wr_slot * 8),
                meta_ptr,
                pf_vb,
                pf_step as usize,
            );
            pf_step += 1;
            if pf_step >= k_iters_u {
                pf_step = 0;
                pf_vb += FUSED_CTAS as u32;
            }
        }
        cp_commit();
        wr_slot += 1;
        if wr_slot == NS_W {
            wr_slot = 0;
        }

        if step == 0 {
            let (g_idx, _) = decode_striped_dn_vb(vb, ng);
            let td = *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS).add(g_idx);
            cnt_cur = td.cnt as usize;
        }
        let st = sm.add(rd_slot * STAGE_W);
        let c_b = st.add(BM * 36);
        let c_fb = c_b.add(B_BYTES_UNION);
        let mut tid_m = tid_u;
        ptx_asm!("", inout("+r") tid_m);
        let wid = (tid_m >> 5) as usize;
        let lane = (tid_m & 31) as i32;
        let m0_a = (wid >> 1) * 32;
        let m0_b = m0_a + 16;
        let n8_base = (wid & 1) * 4;

        if m0_a < cnt_cur {
            let c_a = st.add(m0_a * 32);
            let c_fa = st.add(BM * 32 + m0_a * 4);
            let r0: u32;
            let r1: u32;
            let r2: u32;
            let r3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") r0, out("=r") r1, out("=r") r2, out("=r") r3, in("r") a_addr,
            );
            let sfa =
                core::ptr::read_unaligned(c_fa.add((sfa_row_of(lane) * 4) as usize) as *const u32);
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add(n8_base * 256),
                c_fb.add(n8_base * 32),
                lane,
                &mut a00,
                &mut a01,
                &mut a02,
                &mut a03,
            );
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add((n8_base + 1) * 256),
                c_fb.add((n8_base + 1) * 32),
                lane,
                &mut a10,
                &mut a11,
                &mut a12,
                &mut a13,
            );
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add((n8_base + 2) * 256),
                c_fb.add((n8_base + 2) * 32),
                lane,
                &mut a20,
                &mut a21,
                &mut a22,
                &mut a23,
            );
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add((n8_base + 3) * 256),
                c_fb.add((n8_base + 3) * 32),
                lane,
                &mut a30,
                &mut a31,
                &mut a32,
                &mut a33,
            );
        }
        if m0_b < cnt_cur {
            let c_a = st.add(m0_b * 32);
            let c_fa = st.add(BM * 32 + m0_b * 4);
            let r0: u32;
            let r1: u32;
            let r2: u32;
            let r3: u32;
            let a_addr = shared::cvta_generic_to_shared_u32(c_a.add(ld_off_a_swz(lane) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") r0, out("=r") r1, out("=r") r2, out("=r") r3, in("r") a_addr,
            );
            let sfa =
                core::ptr::read_unaligned(c_fa.add((sfa_row_of(lane) * 4) as usize) as *const u32);
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add(n8_base * 256),
                c_fb.add(n8_base * 32),
                lane,
                &mut b00,
                &mut b01,
                &mut b02,
                &mut b03,
            );
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add((n8_base + 1) * 256),
                c_fb.add((n8_base + 1) * 32),
                lane,
                &mut b10,
                &mut b11,
                &mut b12,
                &mut b13,
            );
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add((n8_base + 2) * 256),
                c_fb.add((n8_base + 2) * 32),
                lane,
                &mut b20,
                &mut b21,
                &mut b22,
                &mut b23,
            );
            mma_dn_loaded_a(
                r0,
                r1,
                r2,
                r3,
                sfa,
                c_b.add((n8_base + 3) * 256),
                c_fb.add((n8_base + 3) * 32),
                lane,
                &mut b30,
                &mut b31,
                &mut b32,
                &mut b33,
            );
        }

        if last_step {
            // R2 zero-spill + L3-A5: store & zero `m0_ae` (`a00..a33`), then `m0_be` (`b00..b33`),
            // with 1x `ms0`/`ms1` loads & lifetime fences so `mu_ms` never overlaps `part`.
            // Serial per-colblk finalize moved out of loop to 376-CTA `sub_bar_sync` + `finalize_all_wide`.
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") vb,
                inout("+r") tid_u,
                inout("+r") flags_u,
                inout("+r") ng,
                inout("+r") n_u,
                inout("+f") a00, inout("+f") a01, inout("+f") a02, inout("+f") a03,
                inout("+f") a10, inout("+f") a11, inout("+f") a12, inout("+f") a13,
                inout("+f") a20, inout("+f") a21, inout("+f") a22, inout("+f") a23,
                inout("+f") a30, inout("+f") a31, inout("+f") a32, inout("+f") a33,
                clobber("memory"),
            );
            let (g_idx_e, colblk) = decode_striped_dn_vb(vb, ng);
            let td_e =
                *ap_at::<super::fused_st_moe_router::TileDesc>(args_u, P_ROUTER_GS).add(g_idx_e);
            let mut cnt_e = td_e.cnt as u32;
            let mut ms_off = td_e.ms_off as u32;
            let wid_e = tid_u >> 5;
            let lane_e = tid_u & 31;
            let mut m0_ae = (wid_e >> 1) << 5;
            let mut ar_u = lane_e >> 2;
            let mut col_w_u = (colblk as u32) * (COL_TILE_UNION as u32) + ((wid_e & 1) << 5);
            if m0_ae < cnt_e {
                let q_e = lane_e & 3;
                let r_lo = m0_ae + ar_u;
                let r_hi = r_lo + 8;
                let mu_ms = ap_at::<i32>(args_u, P_ROUTER_MS);
                let mut ms0 = if q_e == 0 && r_lo < cnt_e {
                    *mu_ms.add((ms_off + r_lo) as usize) as u32
                } else {
                    0xFFFF_FFFFu32
                };
                let mut ms1 = if q_e == 0 && r_hi < cnt_e {
                    *mu_ms.add((ms_off + r_hi) as usize) as u32
                } else {
                    0xFFFF_FFFFu32
                };
                let mut lane_ep = lane_e;
                let mut wid_ep = wid_e;
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") ms0,
                    inout("+r") ms1,
                    inout("+r") col_w_u,
                    inout("+r") n_u,
                    inout("+r") flags_u,
                    inout("+r") lane_ep,
                    inout("+r") wid_ep,
                    clobber("memory"),
                );
                let part = ap_at::<f32>(args_u, R_PART);
                let dk1_bf16 = (flags_u & 4) != 0;
                let nn = n_u as usize;
                let w_ep = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8)
                    .add(EP_OFF_W + (wid_ep as usize) * 256);
                store_wide_dn_half_coalesced(
                    w_ep,
                    part,
                    nn,
                    col_w_u as usize,
                    dk1_bf16,
                    lane_ep,
                    ms0,
                    a00,
                    a01,
                    a10,
                    a11,
                    a20,
                    a21,
                    a30,
                    a31,
                );
                store_wide_dn_half_coalesced(
                    w_ep,
                    part,
                    nn,
                    col_w_u as usize,
                    dk1_bf16,
                    lane_ep,
                    ms1,
                    a02,
                    a03,
                    a12,
                    a13,
                    a22,
                    a23,
                    a32,
                    a33,
                );
            }
            a00 = 0.0;
            a01 = 0.0;
            a02 = 0.0;
            a03 = 0.0;
            a10 = 0.0;
            a11 = 0.0;
            a12 = 0.0;
            a13 = 0.0;
            a20 = 0.0;
            a21 = 0.0;
            a22 = 0.0;
            a23 = 0.0;
            a30 = 0.0;
            a31 = 0.0;
            a32 = 0.0;
            a33 = 0.0;
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+r") cnt_e,
                inout("+r") ms_off,
                inout("+r") m0_ae,
                inout("+r") ar_u,
                inout("+r") col_w_u,
                inout("+r") n_u,
                inout("+r") flags_u,
                inout("+r") tid_u,
                inout("+f") b00, inout("+f") b01, inout("+f") b02, inout("+f") b03,
                inout("+f") b10, inout("+f") b11, inout("+f") b12, inout("+f") b13,
                inout("+f") b20, inout("+f") b21, inout("+f") b22, inout("+f") b23,
                inout("+f") b30, inout("+f") b31, inout("+f") b32, inout("+f") b33,
                clobber("memory"),
            );
            let m0_be = m0_ae + 16;
            if m0_be < cnt_e {
                let wid_b = tid_u >> 5;
                let lane_b = tid_u & 31;
                let q_b = lane_b & 3;
                let r_lo = m0_be + ar_u;
                let r_hi = r_lo + 8;
                let mu_ms = ap_at::<i32>(args_u, P_ROUTER_MS);
                let mut ms0 = if q_b == 0 && r_lo < cnt_e {
                    *mu_ms.add((ms_off + r_lo) as usize) as u32
                } else {
                    0xFFFF_FFFFu32
                };
                let mut ms1 = if q_b == 0 && r_hi < cnt_e {
                    *mu_ms.add((ms_off + r_hi) as usize) as u32
                } else {
                    0xFFFF_FFFFu32
                };
                let mut lane_ep = lane_b;
                let mut wid_ep = wid_b;
                ptx_asm!(
                    "",
                    inout("+l") args_u,
                    inout("+r") ms0,
                    inout("+r") ms1,
                    inout("+r") col_w_u,
                    inout("+r") n_u,
                    inout("+r") flags_u,
                    inout("+r") lane_ep,
                    inout("+r") wid_ep,
                    clobber("memory"),
                );
                let part = ap_at::<f32>(args_u, R_PART);
                let dk1_bf16 = (flags_u & 4) != 0;
                let nn = n_u as usize;
                let w_ep = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8)
                    .add(EP_OFF_W + (wid_ep as usize) * 256);
                store_wide_dn_half_coalesced(
                    w_ep,
                    part,
                    nn,
                    col_w_u as usize,
                    dk1_bf16,
                    lane_ep,
                    ms0,
                    b00,
                    b01,
                    b10,
                    b11,
                    b20,
                    b21,
                    b30,
                    b31,
                );
                store_wide_dn_half_coalesced(
                    w_ep,
                    part,
                    nn,
                    col_w_u as usize,
                    dk1_bf16,
                    lane_ep,
                    ms1,
                    b02,
                    b03,
                    b12,
                    b13,
                    b22,
                    b23,
                    b32,
                    b33,
                );
            }
            b00 = 0.0;
            b01 = 0.0;
            b02 = 0.0;
            b03 = 0.0;
            b10 = 0.0;
            b11 = 0.0;
            b12 = 0.0;
            b13 = 0.0;
            b20 = 0.0;
            b21 = 0.0;
            b22 = 0.0;
            b23 = 0.0;
            b30 = 0.0;
            b31 = 0.0;
            b32 = 0.0;
            b33 = 0.0;
            step = 0;
            vb += FUSED_CTAS as u32;
        } else {
            step += 1;
        }
        rd_slot += 1;
        if rd_slot == NS_W {
            rd_slot = 0;
            rd_phase ^= 1;
        }
    }

    cp_wait(0);
    thread::sync_threads();
    ptx_asm!(
        "",
        inout("+r") tid_u,
        inout("+r") flags_u,
        clobber("memory"),
    );
    if (flags_u & 2) != 0 {
        if tid_u == 0 {
            let mbar_end = (((cx.sh_f32(0) as usize + 127) & !127) as *mut u8).add(MBAR_OFF_W);
            let mut s = 0usize;
            while s < NS_W {
                mbar_inval_dn(mbar_end.add(s * 8));
                s += 1;
            }
        }
        thread::sync_threads();
    }
}

#[inline(always)]
unsafe fn run_pre_impl<const ALLOW_WIDE: bool>(cx: &Ctx, l: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let n = unsafe { cx.a64(R_N) as i32 };
    let split_k = unsafe { cx.a64(R_SPK) as i32 };
    let rows = unsafe { cx.a64(R_ROWS) as usize };
    let raw_live = {
        let r_live = unsafe { cx.a64(R_LIVE_ROWS) as usize };
        if r_live != 0 {
            r_live
        } else if unsafe { cx.a64(B_ROW_META_PTR_WORD) } != 0 {
            let b_rows = unsafe { cx.a64(B_NUM_ROWS_WORD) as usize };
            if b_rows > 0 && b_rows <= rows {
                b_rows
            } else {
                0
            }
        } else {
            0
        }
    };
    let live_rows = if raw_live == 0 { rows } else { raw_live };
    let k_iters = unsafe { (cx.a64(R_K) as i32 / 64) as usize };

    if rows == 0
        || rows > WIDE_W_MAX
        || live_rows == 0
        || live_rows > rows
        || (split_k != 1 && split_k != SPK_PRE && split_k != 4)
        || k_iters == 0
        || k_iters > 64
        || split_k > k_iters as i32
        || n <= 0
        || (n as usize) != GRID_PRE_X * COL_TILE_PRE
        || unsafe { cx.a64(R_SLOT) } == 0
        || unsafe { cx.a64(R_A4) } == 0
        || unsafe { cx.a64(R_ASC) } == 0
        || unsafe { cx.a64(R_RW) } == 0
        || unsafe { cx.a64(R_PART) } == 0
        || unsafe { cx.a64(R_OUT) } == 0
        || unsafe { cx.a64(R_RES) } == 0
        || unsafe { cx.a64(R_SH) } == 0
        || unsafe { cx.a64(R_GATE) } == 0
        || unsafe { cx.a64(R_NCTR) } == 0
    {
        unsafe {
            ptx_asm!("trap;");
        }
    }

    unsafe {
        cp_wait(0);
    }

    let has_union = unsafe {
        super::ld_relaxed_gpu_u64((cx.args + (P_ROUTER_GC as u64) * 8) as *const u64) != 0
            && super::ld_relaxed_gpu_u64((cx.args + (P_ROUTER_GS as u64) * 8) as *const u64) != 0
            && super::ld_relaxed_gpu_u64((cx.args + (P_ROUTER_NG as u64) * 8) as *const u64) != 0
    };

    if !has_union {
        if !cx.is_barrier_walk() {
            unsafe {
                super::refuse_trap();
            }
        }
        return;
    }

    let ng = unsafe {
        *(super::ld_relaxed_gpu_u64((cx.args + (P_ROUTER_NG as u64) * 8) as *const u64)
            as *const i32) as usize
    };
    if ng == 0 || ng > rows * PRE_NSEL {
        if !cx.is_barrier_walk() {
            unsafe {
                super::refuse_trap();
            }
        }
        return;
    }
    let r_wide_flags = unsafe { cx.a64(R_WIDE_FLAGS) };
    let r_mode = unsafe { cx.a64(P_ROUTER_MODE_FLAGS) };
    let wide_mode = ALLOW_WIDE
        && raw_live == 0
        && ((r_wide_flags & 3) != 0 || (r_mode & 1) != 0 || rows > 16 || split_k == 1);
    if wide_mode {
        if unsafe { cx.a64(P_ROUTER_MS) } == 0
            || unsafe { cx.a64(P_PRE_SUB_DONE) } == 0
            || unsafe { cx.a64(P_PRE_SUB_GRP) } == 0
        {
            if !cx.is_barrier_walk() {
                unsafe {
                    super::refuse_trap();
                }
            }
            return;
        }
        let r_tile_bm = unsafe { cx.a64(P_ROUTER_TILE_BM) };
        let bm_sel: u32 = if r_tile_bm == 128 {
            128
        } else if r_tile_bm == 32 && rows <= 512 {
            32
        } else if (r_wide_flags & 2) != 0 {
            128
        } else if rows > 512 {
            if r_tile_bm == 64 || (r_wide_flags & 1) != 0 { 64 } else { 128 }
        } else if rows >= 64 {
            32
        } else {
            64
        };
        let mut wt_u = cx.wt;
        let mut args_u = cx.args;
        let mut bx_u = cx.bx as u32;
        let mut tid_u = cx.tid as u32;
        let mut l_u = l;
        let mut rows_u = rows as u32;
        if bm_sel == 128 {
            unsafe {
                run_pre_wide_dn_bm128(cx, wt_u, args_u, bx_u, tid_u, l_u, rows_u);
            }
        } else if bm_sel == 32 {
            unsafe {
                run_pre_wide_dn_bm::<32>(cx, wt_u, args_u, bx_u, tid_u, l_u, rows_u);
            }
        } else {
            unsafe {
                run_pre_wide_dn_bm::<64>(cx, wt_u, args_u, bx_u, tid_u, l_u, rows_u);
            }
        }
        // L3-A5: lifetime fence kills all MMA accumulators/ring cursors before `sub_bar_sync`
        // + all-376-CTA cooperative `finalize_all_wide` (`0` spills, `0` `nctr` tail stall).
        unsafe {
            ptx_asm!(
                "",
                inout("+l") wt_u,
                inout("+l") args_u,
                inout("+r") bx_u,
                inout("+r") tid_u,
                inout("+r") l_u,
                inout("+r") rows_u,
                clobber("memory"),
            );
            let sub_done = ap_at::<u64>(args_u, P_PRE_SUB_DONE);
            let sub_grp = ap_at::<u64>(args_u, P_PRE_SUB_GRP);
            let mut sub_target = (super::ld_relaxed_gpu_u64(sub_done) / super::fused::FUSED_INC)
                * super::fused::FUSED_INC;
            super::sub_bar_sync(
                bx_u as usize,
                tid_u as usize,
                sub_done,
                sub_grp,
                &mut sub_target,
            );
            finalize_all_wide(wt_u, args_u, bx_u, tid_u, l_u, rows_u);
        }
        return;
    }
    if raw_live == 0 && rows > super::fused::VERIFY_W as usize && split_k == SPK_PRE {
        unsafe {
            run_pre_union64(
                cx,
                cx.wt,
                cx.args,
                cx.bx as u32,
                cx.tid as u32,
                l,
                rows as u32,
                live_rows as u32,
            );
        }
        return;
    }
    if raw_live != 0 || rows <= super::fused::VERIFY_W as usize {
        unsafe {
            run_verify_union64(
                cx,
                cx.wt,
                cx.args,
                cx.bx as u32,
                cx.tid as u32,
                l,
                rows as u32,
                live_rows as u32,
            );
        }
        return;
    }
    if !cx.is_barrier_walk() {
        unsafe {
            super::refuse_trap();
        }
    }
}

#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_impl::<true>(cx, l);
}

/// Narrow (`W <= 16`) prefill/verify/batch-decode twin: statically DCEs wide-`W` BM64/BM128 TMA TC paths.
#[inline(always)]
pub unsafe fn run_pre_narrow(cx: &Ctx, l: u32) {
    run_pre_impl::<false>(cx, l);
}
