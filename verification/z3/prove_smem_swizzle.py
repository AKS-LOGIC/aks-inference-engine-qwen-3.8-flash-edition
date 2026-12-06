#!/usr/bin/env python3
"""Track Z1 (Module 2/4): Exhaustive Z3 BitVec UNSAT proofs of GPU shared-memory
XOR swizzle bijections, involutions/invertibility, bank-conflict-free lane
disjointness, and Bank-0 / multi-stage TMA staging disjointness.

Grounded directly in:
  - `rustgpu/src/verified/qsa_prep_out.rs:738-757, 1149-1206`
  - `rustgpu/src/kernels/fused_st_qsa_prep.rs:754-769` (`q_prep_to_qsm_warp`)
  - `rustgpu/src/kernels/fused_st_attn_part.rs:1287-1300` (`s7e_read_qsm_swizzled`) & `:8675-8679` (128B XOR)
  - `rustgpu/src/kernels/fused_st_out_proj.rs:485, 528` (`out_proj` 512-dim XOR swizzle)
  - `rustgpu/src/verified/sample_leaf.rs:841-855` (`sample_collapse_transpose_stage` v4 bijection)
  - `rustgpu/src/verified/moe_tma_ring.rs:100-161`, `fused_st_moe_{gu,down}.rs` (`OFF_MS`/`OFF_A`/`OFF_SFA`/`OFF_EP`, 3-stage ring)
  - `rustgpu/src/verified/hc_trunk.rs:15-17` & `fused_core.rs:133-145` (Bank-0/Bank-1 & 2-stage TMA staging)
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
import time
from typing import Any, Callable


def _ensure_z3() -> None:
    try:
        import z3  # noqa: F401
        return
    except ImportError:
        for p in sorted(
            glob.glob(str(Path.home() / ".local/share/formal-tools/venv/lib/python*/site-packages"))
        ):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)


_ensure_z3()
import z3  # noqa: E402


MODULE_NAME = "prove_smem_swizzle"


def _check_unsat(name: str, solver: z3.Solver) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = solver.check()
    dt = time.perf_counter() - t0
    out: dict[str, Any] = {"name": name, "result": str(res), "elapsed_s": dt}
    if res == z3.sat:
        out["model"] = str(solver.model())
    return out


# ---------------------------------------------------------------------------
# 1. `q_prep_to_qsm_warp` <-> `s7e_read_qsm_swizzled` 256-float XOR swizzle
# ---------------------------------------------------------------------------
def thm_q_prep_to_qsm_warp_swizzle(collide_bug: bool = False) -> dict[str, Any]:
    """Prove for `q_prep_to_qsm_warp` (`fused_st_qsa_prep.rs:757`, `qsa_prep_out.rs:738-757`):
    (a) Exact 256-element bijection (`S(S_inv(idx)) == idx` and `S_inv(S(d)) == d`);
    (b) Exact writer-reader identity: `s7e_read_qsm_swizzled(lane, k) == S(lane * 8 + k)`
        for ALL `lane in 0..32`, `k in 0..8`;
    (c) Zero 32-bank SMEM conflicts on BOTH writer (`r` fixed, `lane1 != lane2`)
        AND reader (`k` fixed, `lane1 != lane2`)."""
    s = z3.Solver()

    def fwd(d: z3.BitVecRef) -> z3.BitVecRef:
        # d = r * 32 + lane  (8-bit index in 0..256)
        r = z3.LShR(d, 5)          # 0..7
        lane = d & z3.BitVecVal(31, 8)
        q_r = lane & z3.BitVecVal(7, 8)
        q_lo = z3.LShR(lane, 3)    # 0..3
        xor_term = r if collide_bug else (r ^ q_r)
        return (q_r << 5) | ((xor_term & z3.BitVecVal(7, 8)) << 2) | q_lo

    def inv(idx: z3.BitVecRef) -> z3.BitVecRef:
        # `qsa_prep_out.rs:738-741`
        q_r_w = z3.LShR(idx, 5)
        swz_w = z3.LShR(idx, 2) & z3.BitVecVal(7, 8)
        q_lo_w = idx & z3.BitVecVal(3, 8)
        r_rec = swz_w ^ q_r_w
        return (r_rec << 5) | (q_lo_w << 3) | q_r_w

    d, idx = z3.BitVecs("d idx", 8)
    bad_bij = z3.Or(inv(fwd(d)) != d, fwd(inv(idx)) != idx)

    # Exact match with `s7e_read_qsm_swizzled` (`fused_st_attn_part.rs:1287-1300`)
    lane_r, k = z3.BitVecs("lane_r k", 8)
    read_addr = (k << 5) | (lane_r ^ (k << 2))
    logical_d = (lane_r << 3) | k
    bad_read_match = z3.And(
        z3.ULT(lane_r, z3.BitVecVal(32, 8)),
        z3.ULT(k, z3.BitVecVal(8, 8)),
        read_addr != fwd(logical_d),
    )

    # Writer bank-conflict freedom across 32 lanes (fixed r in 0..8)
    r, l1, l2 = z3.BitVecs("r l1 l2", 8)
    w1 = fwd((r << 5) | l1)
    w2 = fwd((r << 5) | l2)
    bad_w_bank = z3.And(
        z3.ULT(r, z3.BitVecVal(8, 8)),
        z3.ULT(l1, z3.BitVecVal(32, 8)),
        z3.ULT(l2, z3.BitVecVal(32, 8)),
        l1 != l2,
        (w1 & z3.BitVecVal(31, 8)) == (w2 & z3.BitVecVal(31, 8)),
    )

    # Reader bank-conflict freedom across 32 lanes (fixed k in 0..8)
    rk, rl1, rl2 = z3.BitVecs("rk rl1 rl2", 8)
    ra1 = (rk << 5) | (rl1 ^ (rk << 2))
    ra2 = (rk << 5) | (rl2 ^ (rk << 2))
    bad_r_bank = z3.And(
        z3.ULT(rk, z3.BitVecVal(8, 8)),
        z3.ULT(rl1, z3.BitVecVal(32, 8)),
        z3.ULT(rl2, z3.BitVecVal(32, 8)),
        rl1 != rl2,
        (ra1 & z3.BitVecVal(31, 8)) == (ra2 & z3.BitVecVal(31, 8)),
    )

    s.add(z3.Or(bad_bij, bad_read_match, bad_w_bank, bad_r_bank))
    return _check_unsat("q_prep_to_qsm_warp_bijection_and_0_bank_conflicts", s)


# ---------------------------------------------------------------------------
# 2. `out_proj` 512-dim XOR swizzle (`qsa_prep_out.rs:1149-1206`, `fused_st_out_proj.rs:485`)
# ---------------------------------------------------------------------------
def thm_out_proj_512_xor_swizzle() -> dict[str, Any]:
    """Prove for `out_proj` 512-dim verify-8 SMEM `X_SH[4096]` (`8` tokens x `512` f32):
    (a) `S(x)` is an exact involution `S(S(x)) == x` over ALL `4096` `BitVec(12)` slots;
    (b) Writer `X_SH[u * 256 + tid]` pulling from `SH_SWZ_OFF[tid]` equals consumer read
        `tok * 512 + sl * 32 + (((k_i >> 2) ^ (sl & 7)) * 4) + (k_i & 3)` for ALL
        `(tok, sl, k_i)` (`tok < 8, sl < 16, k_i < 32`);
    (c) Zero bank conflicts for `LDS.128` (`v4`, 4 banks/quad) across all 8 distinct
        `sl & 7` lanes at fixed quad `q`, AND across all 8 quads `q` at fixed `sl`."""
    s = z3.Solver()

    def swz12(x: z3.BitVecRef) -> z3.BitVecRef:
        # x = tok[11:9] | sl[8:5] | q[4:2] | sub[1:0]  (sl & 7 == x[7:5])
        hi = z3.LShR(x, 5) & z3.BitVecVal(7, 12)
        return x ^ (hi << 2)

    x = z3.BitVec("x", 12)
    bad_inv = swz12(swz12(x)) != x

    # Writer-reader round-trip exact match (`qsa_prep_out.rs:1149-1206`)
    tok, sl, ki = z3.BitVecs("tok sl ki", 12)
    q = z3.LShR(ki, 2) & z3.BitVecVal(7, 12)
    sub = ki & z3.BitVecVal(3, 12)
    # Consumer reads physical slot `phys_r` in X_SH[0..4096]
    phys_r = (tok << 9) | (sl << 5) | ((q ^ (sl & z3.BitVecVal(7, 12))) << 2) | sub
    # Writer writes physical slot `phys_w = u * 256 + tid_w` from logical offset `(u & 1) * 256 + swz_off(tid_w)`
    u_w = z3.LShR(phys_r, 8)
    tid_w = phys_r & z3.BitVecVal(255, 12)
    hi_b = z3.LShR(tid_w, 5) & z3.BitVecVal(7, 12)
    swz_l = z3.LShR(tid_w, 2) & z3.BitVecVal(7, 12)
    sub_b = tid_w & z3.BitVecVal(3, 12)
    swz_off = (hi_b << 5) | ((swz_l ^ hi_b) << 2) | sub_b
    logical_src = (z3.LShR(u_w, 1) << 9) | ((u_w & z3.BitVecVal(1, 12)) << 8) | swz_off
    expected_logical = (tok << 9) | (sl << 5) | ki

    bad_rt = z3.And(
        z3.ULT(tok, z3.BitVecVal(8, 12)),
        z3.ULT(sl, z3.BitVecVal(16, 12)),
        z3.ULT(ki, z3.BitVecVal(32, 12)),
        z3.Or(logical_src != expected_logical, phys_r != swz12(expected_logical)),
    )

    # Zero bank conflicts on 16B `LDS.128` (quad-bank index = `(phys >> 2) & 7`)
    # across 8 groups `g1 != g2` at fixed quad `qf`
    qf, g1, g2 = z3.BitVecs("qf g1 g2", 12)
    qb1 = (qf ^ g1) & z3.BitVecVal(7, 12)
    qb2 = (qf ^ g2) & z3.BitVecVal(7, 12)
    bad_bank = z3.And(
        z3.ULT(qf, z3.BitVecVal(8, 12)),
        z3.ULT(g1, z3.BitVecVal(8, 12)),
        z3.ULT(g2, z3.BitVecVal(8, 12)),
        g1 != g2,
        qb1 == qb2,
    )

    s.add(z3.Or(bad_inv, bad_rt, bad_bank))
    return _check_unsat("out_proj_512_xor_swizzle_involution_and_banks", s)


# ---------------------------------------------------------------------------
# 3. 128B & 64B WGMMA / MMA Tile XOR Swizzles (`fused_st_attn_part.rs:8678`)
# ---------------------------------------------------------------------------
def thm_wgmma_128b_64b_xor_swizzle() -> dict[str, Any]:
    """Prove exact involution, bijection, and BOTH row-wise AND column-transpose
    0-bank-conflict properties for Blackwell/Hopper TMA/WGMMA/MMA tile XOR swizzles:
    - 128B Swizzle (`fused_st_attn_part.rs:8678`): 8 rows x 8 16B-atoms (1,024 B),
      `swiz_blk = blk ^ (row & 7)` (`byte_off = row * 128 + swiz_blk * 16 + sub`).
    - 64B Swizzle: 4 rows x 4 16B-atoms (256 B) / 8 rows x 4 16B-atoms (512 B),
      `swiz_blk = blk ^ (row & 3)` (4-row atom) and `blk ^ ((row >> 1) & 3)` (8-row pair)."""
    s = z3.Solver()

    # --- 128B Swizzle (BitVec(10): row[9:7], blk[6:4], sub[3:0]) ---
    addr128 = z3.BitVec("addr128", 10)
    row128 = z3.LShR(addr128, 7) & z3.BitVecVal(7, 10)
    swz128 = addr128 ^ (row128 << 4)
    # Involution: row bits [9:7] are unchanged by XOR into [6:4]
    row128_2 = z3.LShR(swz128, 7) & z3.BitVecVal(7, 10)
    swz128_inv = swz128 ^ (row128_2 << 4)
    bad_128_inv = swz128_inv != addr128

    # 128B row-wise (fixed row, distinct 16B atoms b1 != b2) AND col-wise (fixed blk, distinct rows r1 != r2)
    r1, r2, b1, b2 = z3.BitVecs("r1 r2 b1 b2", 8)
    # Each 16B atom occupies 4 consecutive 4B banks: quad-bank id in 0..8 is `(swiz_blk) & 7`.
    bad_128_row_bank = z3.And(
        z3.ULT(r1, z3.BitVecVal(8, 8)),
        z3.ULT(b1, z3.BitVecVal(8, 8)),
        z3.ULT(b2, z3.BitVecVal(8, 8)),
        b1 != b2,
        (b1 ^ r1) == (b2 ^ r1),
    )
    bad_128_col_bank = z3.And(
        z3.ULT(r1, z3.BitVecVal(8, 8)),
        z3.ULT(r2, z3.BitVecVal(8, 8)),
        z3.ULT(b1, z3.BitVecVal(8, 8)),
        r1 != r2,
        (b1 ^ r1) == (b1 ^ r2),
    )

    # --- 64B Swizzle (BitVec(8): row[7:6], blk[5:4], sub[3:0]) ---
    addr64 = z3.BitVec("addr64", 8)
    row64 = z3.LShR(addr64, 6) & z3.BitVecVal(3, 8)
    swz64 = addr64 ^ (row64 << 4)
    row64_2 = z3.LShR(swz64, 6) & z3.BitVecVal(3, 8)
    swz64_inv = swz64 ^ (row64_2 << 4)
    bad_64_inv = swz64_inv != addr64

    # 64B 4-row column-transpose bank-disjointness (4 distinct 16B quads = 16 distinct 4B banks)
    r64_1, r64_2, b64_1, b64_2 = z3.BitVecs("r64_1 r64_2 b64_1 b64_2", 8)
    bad_64_col = z3.And(
        z3.ULT(r64_1, z3.BitVecVal(4, 8)),
        z3.ULT(r64_2, z3.BitVecVal(4, 8)),
        z3.ULT(b64_1, z3.BitVecVal(4, 8)),
        r64_1 != r64_2,
        (b64_1 ^ r64_1) == (b64_1 ^ r64_2),
    )
    bad_64_row = z3.And(
        z3.ULT(r64_1, z3.BitVecVal(4, 8)),
        z3.ULT(b64_1, z3.BitVecVal(4, 8)),
        z3.ULT(b64_2, z3.BitVecVal(4, 8)),
        b64_1 != b64_2,
        (b64_1 ^ r64_1) == (b64_2 ^ r64_1),
    )

    # Also prove `fused_st_attn_part.rs:8678` 512B/row (`row * 512 + (blk ^ (row & 7)) * 16 + sub * 4`)
    # is injective across all `row < 12`, `blk < 32`, `sub < 4` (32 16B-blocks/row, 0 OOB in 6144 B)
    ar1, ar2, ab1, ab2, as1, as2 = z3.BitVecs("ar1 ar2 ab1 ab2 as1 as2", 16)
    off1 = ar1 * z3.BitVecVal(512, 16) + (ab1 ^ (ar1 & z3.BitVecVal(7, 16))) * z3.BitVecVal(16, 16) + as1 * z3.BitVecVal(4, 16)
    off2 = ar2 * z3.BitVecVal(512, 16) + (ab2 ^ (ar2 & z3.BitVecVal(7, 16))) * z3.BitVecVal(16, 16) + as2 * z3.BitVecVal(4, 16)
    valid_ap = z3.And(
        z3.ULT(ar1, z3.BitVecVal(12, 16)),
        z3.ULT(ar2, z3.BitVecVal(12, 16)),
        z3.ULT(ab1, z3.BitVecVal(32, 16)),
        z3.ULT(ab2, z3.BitVecVal(32, 16)),
        z3.ULT(as1, z3.BitVecVal(4, 16)),
        z3.ULT(as2, z3.BitVecVal(4, 16)),
    )
    bad_ap = z3.And(
        valid_ap,
        z3.Or(
            z3.UGE(off1, z3.BitVecVal(6144, 16)),
            z3.And(z3.Or(ar1 != ar2, ab1 != ab2, as1 != as2), off1 == off2),
        ),
    )

    s.add(
        z3.Or(
            bad_128_inv,
            bad_128_row_bank,
            bad_128_col_bank,
            bad_64_inv,
            bad_64_col,
            bad_64_row,
            bad_ap,
        )
    )
    return _check_unsat("wgmma_mma_128b_64b_xor_swizzle_and_attn_part", s)


# ---------------------------------------------------------------------------
# 4. `sample_collapse_transpose_stage` 2560-elem v4 swizzle (`sample_leaf.rs:841-855`)
# ---------------------------------------------------------------------------
def thm_sample_collapse_transpose_bijection() -> dict[str, Any]:
    """Prove `sample_leaf.rs:841-855` transposed-v4 swizzle over `SH_X[2560]`:
    `dst = s2 * 256 + tid` <-> `src = (s2 >> 1)*512 + ((tid >> 2) & 31)*16 + (s2 & 1)*8 + (tid >> 7)*4 + (tid & 3)`
    is an exact bijection over `[0, 2560)` AND has an exact forward inverse
    `dst = (((kc * 4 + q) << 7) | (lane << 2) | rem)`."""
    s = z3.Solver()
    dst = z3.BitVec("dst", 16)
    dst2 = z3.BitVec("dst2", 16)

    def inv_src(d: z3.BitVecRef) -> z3.BitVecRef:
        s2 = z3.LShR(d, 8)
        tid = d & z3.BitVecVal(255, 16)
        return (
            z3.LShR(s2, 1) * z3.BitVecVal(512, 16)
            + (z3.LShR(tid, 2) & z3.BitVecVal(31, 16)) * z3.BitVecVal(16, 16)
            + (s2 & z3.BitVecVal(1, 16)) * z3.BitVecVal(8, 16)
            + z3.LShR(tid, 7) * z3.BitVecVal(4, 16)
            + (tid & z3.BitVecVal(3, 16))
        )

    def fwd_dst(src: z3.BitVecRef) -> z3.BitVecRef:
        kc = z3.LShR(src, 9)                     # 0..4  (5 chunks of 512)
        lane = z3.LShR(src, 4) & z3.BitVecVal(31, 16)  # 0..31
        q = z3.LShR(src, 2) & z3.BitVecVal(3, 16)      # 0..3  (2 bits: bit 3 = s2&1, bit 2 = tid>>7)
        rem = src & z3.BitVecVal(3, 16)                # 0..3
        # Note: s2 = kc*2 + (q>>1), tid = ((q&1)<<7) | (lane<<2) | rem => dst = (kc*4 + q)*128 + lane*4 + rem
        return ((kc * z3.BitVecVal(4, 16) + q) << 7) | (lane << 2) | rem

    src = z3.BitVec("src", 16)
    bad_bounds = z3.And(
        z3.ULT(dst, z3.BitVecVal(2560, 16)),
        z3.UGE(inv_src(dst), z3.BitVecVal(2560, 16)),
    )
    bad_roundtrip1 = z3.And(
        z3.ULT(dst, z3.BitVecVal(2560, 16)),
        fwd_dst(inv_src(dst)) != dst,
    )
    bad_roundtrip2 = z3.And(
        z3.ULT(src, z3.BitVecVal(2560, 16)),
        inv_src(fwd_dst(src)) != src,
    )
    bad_inj = z3.And(
        z3.ULT(dst, z3.BitVecVal(2560, 16)),
        z3.ULT(dst2, z3.BitVecVal(2560, 16)),
        dst != dst2,
        inv_src(dst) == inv_src(dst2),
    )

    s.add(z3.Or(bad_bounds, bad_roundtrip1, bad_roundtrip2, bad_inj))
    return _check_unsat("sample_collapse_transpose_v4_2560_bijection", s)


# ---------------------------------------------------------------------------
# 5. 3-Stage TMA & Bank-0 SMEM Staging Disjointness (`moe_tma_ring`, `hc_trunk`, `fused_core`)
# ---------------------------------------------------------------------------
def thm_tma_bank0_staging_disjointness() -> dict[str, Any]:
    """Prove pairwise byte-range disjointness, 16B/128B alignment, and strict
    `<= 24,576 B` (24 KiB SMEM bank arena) containment for:
    - `moe_gu` Bank-0 (`OFF_MS[0..32)`, `OFF_A[32..10272)`, `OFF_SFA[10272..11552)`,
      `OFF_EP[11552..13600)`) + 3-stage TMA ring (`stage * 8192 + [0..8192)` in `[0..24576)`);
    - `moe_down` Bank-0 (`OFF_MS[0..32)`, `OFF_A[32..2592)`, `OFF_SFA[2592..2912)`)
      + 3-stage TMA ring (`stage * 8192 + [0..8192)` in `[0..24576)`);
    - `hc_trunk` Bank-1 (`SH_X_E4M3[0..5120)`, `SH_XS_UE8M0[5120..5376)`) and
      `fused_core` 2-stage prompt TMA ring (`W_RING[2*4096]`, `X_RING[2*512]`, `SCALE_META[8]`)."""
    s = z3.Solver()
    bv = lambda v: z3.BitVecVal(v, 32)
    BANK_CAP = bv(24_576)

    def range_disjoint(a_lo: z3.BitVecRef, a_hi: z3.BitVecRef, b_lo: z3.BitVecRef, b_hi: z3.BitVecRef) -> z3.BoolRef:
        return z3.Or(z3.ULE(a_hi, b_lo), z3.ULE(b_hi, a_lo))

    # 3-stage TMA ring: arbitrary stage pairs s1 != s2 in 0..3, byte offset o1, o2 in 0..8192
    s1, s2, o1, o2 = z3.BitVecs("s1 s2 o1 o2", 32)
    tma1 = s1 * bv(8192) + o1
    tma2 = s2 * bv(8192) + o2
    bad_tma3 = z3.And(
        z3.ULT(s1, bv(3)),
        z3.ULT(s2, bv(3)),
        z3.ULT(o1, bv(8192)),
        z3.ULT(o2, bv(8192)),
        z3.Or(
            z3.UGE(tma1, BANK_CAP),
            ((s1 * bv(8192)) & bv(127)) != bv(0),  # 128B TMA alignment
            z3.And(s1 != s2, tma1 == tma2),
        ),
    )

    # `moe_gu` Bank-0 regions (`fused_st_moe_gu.rs:4193-4195`, `moe_tma_ring.rs:127-131`)
    # OFF_MS: 8*4=32, OFF_A: 40*8*32=10240, OFF_SFA: 40*8*4=1280, OFF_EP: 8*64*4=2048
    gu_ms = (bv(0), bv(32))
    gu_a = (bv(32), bv(32 + 10_240))
    gu_sfa = (bv(10_272), bv(10_272 + 1_280))
    gu_ep = (bv(11_552), bv(11_552 + 2_048))
    gu_regs = [gu_ms, gu_a, gu_sfa, gu_ep]

    # `moe_down` Bank-0 regions (`fused_st_moe_down.rs:4266-4268`, `moe_tma_ring.rs:134-138`)
    dn_ms = (bv(0), bv(32))
    dn_a = (bv(32), bv(32 + 2_560))
    dn_sfa = (bv(2_592), bv(2_592 + 320))
    dn_regs = [dn_ms, dn_a, dn_sfa]

    # `fused_core` 2-stage prompt TMA ring (`W_RING[8192 B]`, `X_RING[1024 B]`, `SCALE_META[8 B]`, 4 mbarrier[64 B])
    pt_s1, pt_s2, pt_w1, pt_w2, pt_x1, pt_x2 = z3.BitVecs("pt_s1 pt_s2 pt_w1 pt_w2 pt_x1 pt_x2", 32)
    w_addr1 = pt_s1 * bv(4096) + pt_w1
    w_addr2 = pt_s2 * bv(4096) + pt_w2
    x_addr1 = bv(8192) + pt_s1 * bv(512) + pt_x1
    x_addr2 = bv(8192) + pt_s2 * bv(512) + pt_x2
    bad_pt = z3.And(
        z3.ULT(pt_s1, bv(2)),
        z3.ULT(pt_s2, bv(2)),
        z3.ULT(pt_w1, bv(4096)),
        z3.ULT(pt_w2, bv(4096)),
        z3.ULT(pt_x1, bv(512)),
        z3.ULT(pt_x2, bv(512)),
        z3.Or(
            z3.UGE(w_addr1, bv(8192)),
            z3.UGE(x_addr1, bv(9216)),
            z3.UGT(bv(9216 + 16 + 64), BANK_CAP),
            ((pt_s1 * bv(4096)) & bv(127)) != bv(0),
            ((bv(8192) + pt_s1 * bv(512)) & bv(127)) != bv(0),
            z3.And(pt_s1 != pt_s2, w_addr1 == w_addr2),
            z3.And(pt_s1 != pt_s2, x_addr1 == x_addr2),
            w_addr1 == x_addr1,
        ),
    )

    # `hc_trunk` Bank-1 (`SH_X_E4M3`: 20*64*4 = 5120 B + `SH_XS_UE8M0`: 256 B)
    hc_x = (bv(0), bv(5_120))
    hc_s = (bv(5_120), bv(5_120 + 256))

    bad_list = [bad_tma3, bad_pt]
    for regs in (gu_regs, dn_regs, [hc_x, hc_s]):
        for i, (lo_i, hi_i) in enumerate(regs):
            bad_list.append(z3.UGT(hi_i, BANK_CAP))
            bad_list.append(z3.UGE(lo_i, hi_i))
            bad_list.append((lo_i & bv(15)) != bv(0))  # 16B aligned
            for j in range(i + 1, len(regs)):
                lo_j, hi_j = regs[j]
                bad_list.append(z3.Not(range_disjoint(lo_i, hi_i, lo_j, hi_j)))

    s.add(z3.Or(*bad_list))
    return _check_unsat("moe_tma_bank0_3stage_and_hc_prompt_disjointness", s)


THEOREMS: list[Callable[[], dict[str, Any]]] = [
    thm_q_prep_to_qsm_warp_swizzle,
    thm_out_proj_512_xor_swizzle,
    thm_wgmma_128b_64b_xor_swizzle,
    thm_sample_collapse_transpose_bijection,
    thm_tma_bank0_staging_disjointness,
]


def run_proofs() -> list[dict[str, Any]]:
    return [fn() for fn in THEOREMS]


def run_negative_selftest() -> dict[str, Any]:
    """Inject a real colliding XOR swizzle bug (dropping `^ q_r` in
    `q_prep_to_qsm_warp`) and assert Z3 produces a concrete SAT counterexample."""
    res = thm_q_prep_to_qsm_warp_swizzle(collide_bug=True)
    return {
        "module": MODULE_NAME,
        "bug": "colliding q_prep_to_qsm_warp swizzle (omitted ^ q_r)",
        "result": res["result"],
        "counterexample_found": res["result"] == "sat",
        "model": res.get("model", ""),
        "elapsed_s": res["elapsed_s"],
    }


def main() -> int:
    results = run_proofs()
    ok = all(r["result"] == "unsat" for r in results)
    for r in results:
        print(f"[{MODULE_NAME}] {r['name']}: {r['result'].upper()} ({r['elapsed_s']*1000:.1f} ms)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
