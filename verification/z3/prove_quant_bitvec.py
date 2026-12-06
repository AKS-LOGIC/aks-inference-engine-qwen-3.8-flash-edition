#!/usr/bin/env python3
"""Track Z1 (Module 3/4): Exhaustive Z3 BitVec UNSAT proofs over ALL bit patterns
for `aks-inference` low-precision quantization formats:
  1. OCP FP8 E4M3FN (`0x7F`/`0xFF` clamping, finiteness across all 256 codes,
     `exp_e4 == 15` RNE tie-break `-272.0 -> -256.0`, round-trip over all 254 finite codes)
  2. OCP NVFP4 E2M1 (`0x8 -> +0.0` sign rule, exact decode equivalence across all 16 codes,
     4-bit nibble pair byte & 8-nibble u32 pack/unpack bijection across all bit patterns)
  3. UE8M0 power-of-two scale exponents (`1..=254` exact `2^(sb-127)`, `0 -> 2^-127`,
     reciprocal `ue8m0_inv`, scale-encoder `[1, 254]` clamping)
  4. BF16 RNE rounding (`(bits + 0x7FFF + ((bits >> 16) & 1)) >> 16`): monotonicity across
     all 2^31 non-negative inputs, exact ties-to-even, 65,536-value round-trip, and
     `pack_bf16x4` 64-bit bijection.

Grounded directly in:
  - `rustgpu/src/verified/hc_trunk.rs:106-200` (`f32_to_e4m3_byte_m!`, `e4m3_byte_to_f32_m!`, `ue8m0_for_e4m3_m!`)
  - `rustgpu/src/verified/ple_stage.rs:76-109` (`e2m1_val_inline!`, `cvt_e4m3_f32_inline!`)
  - `rustgpu/src/verified/qsa_prep_out.rs:148-241` (`e4m3_to_f32!`, `e8m0_to_f32!`, `ue8m0_inv!`)
  - `rustgpu/src/verified/qsa_sparse.rs:71-85` (`decode_e4m3_byte_inline!`)
  - `rustgpu/src/verified/fused_core.rs:165-182` (`e2m1_lut_value`, `ue8m0_scale_f32`)
  - `rustgpu/src/main.rs:37-43` & `rustgpu/src/kernels/qsa_sparse.rs:296-310` (`f32_to_bf16`, `pack_bf16x4`)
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


MODULE_NAME = "prove_quant_bitvec"


def _bv8(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 8)


def _bv16(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 16)


def _bv32(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 32)


def _bv64(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 64)


def _check_unsat(name: str, solver: z3.Solver) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = solver.check()
    dt = time.perf_counter() - t0
    out: dict[str, Any] = {"name": name, "result": str(res), "elapsed_s": dt}
    if res == z3.sat:
        out["model"] = str(solver.model())
    return out


# ---------------------------------------------------------------------------
# Bit-exact IEEE-754 f32 models of the `aks-inference` E4M3FN decoders & encoder
# ---------------------------------------------------------------------------
def _e4m3_sub_mag_f32_bits(man3: z3.BitVecRef) -> z3.BitVecRef:
    """Exact IEEE-754 f32 bit representation of `man3 * 2^-9` for `man3 in 0..=7`:
    0 -> 0x00000000 (0.0)
    1 -> 0x3B000000 (2^-9)
    2 -> 0x3B800000 (2^-8)
    3 -> 0x3BC00000 (3 * 2^-9)
    4 -> 0x3C000000 (2^-7)
    5 -> 0x3C200000 (5 * 2^-9)
    6 -> 0x3C400000 (3 * 2^-8)
    7 -> 0x3C600000 (7 * 2^-9)"""
    table = [
        0x00000000,
        0x3B000000,
        0x3B800000,
        0x3BC00000,
        0x3C000000,
        0x3C200000,
        0x3C400000,
        0x3C600000,
    ]
    expr = _bv32(table[0])
    for i in range(1, 8):
        expr = z3.If(man3 == _bv32(i), _bv32(table[i]), expr)
    return expr


def _ple_cvt_e4m3_f32_bits(b8: z3.BitVecRef) -> z3.BitVecRef:
    """Exact BitVec(32) model of `ple_stage::cvt_e4m3_f32_inline!` (`0x7F`/`0xFF -> ±448.0`)."""
    b = z3.ZeroExt(24, b8)
    x = b & _bv32(0x7F)
    is_nan = (
        x
        & z3.LShR(x, 1)
        & z3.LShR(x, 2)
        & z3.LShR(x, 3)
        & z3.LShR(x, 4)
        & z3.LShR(x, 5)
        & z3.LShR(x, 6)
        & _bv32(1)
    )
    bs = b - is_nan
    exp = z3.LShR(bs, 3) & _bv32(0xF)
    man = bs & _bv32(7)
    nz_e = (exp | z3.LShR(exp, 1) | z3.LShR(exp, 2) | z3.LShR(exp, 3)) & _bv32(1)
    norm_bits = ((exp + _bv32(120)) << 23) | (man << 20)
    sub_bits = _e4m3_sub_mag_f32_bits(man)
    mask = _bv32(0) - nz_e
    mag_bits = (norm_bits & mask) | (sub_bits & ~mask)
    sgn_bits = (bs & _bv32(0x80)) << 24
    return mag_bits | sgn_bits


def _qsa_decode_e4m3_f32_bits(b8: z3.BitVecRef) -> z3.BitVecRef:
    """Exact BitVec(32) model of `qsa_sparse::decode_e4m3_byte_inline!` (`0x7F`/`0xFF -> +0.0`)."""
    b = z3.ZeroExt(24, b8)
    sgn = (b & _bv32(0x80)) << 24
    exp = z3.LShR(b, 3) & _bv32(0x0F)
    man = b & _bv32(0x07)
    is_sub = z3.If(exp == _bv32(0), _bv32(1), _bv32(0))
    is_nan = z3.If((b & _bv32(0x7F)) == _bv32(0x7F), _bv32(1), _bv32(0))
    norm_bits = sgn | ((exp + _bv32(120)) << 23) | (man << 20)
    sub_bits = sgn | _e4m3_sub_mag_f32_bits(man)
    sub_mask = _bv32(0) - is_sub
    keep_mask = _bv32(0) - (_bv32(1) - is_nan)
    return ((sub_bits & sub_mask) | (norm_bits & ~sub_mask)) & keep_mask


def _hc_f32_to_e4m3_byte(bits: z3.BitVecRef, buggy_exp15_tie: bool = False) -> z3.BitVecRef:
    """Exact BitVec(8) model of `hc_trunk::f32_to_e4m3_byte_m!` (`hc_trunk.rs:125-182`)."""
    abs_in = bits & _bv32(0x7FFF_FFFF)
    sgn_in = bits & _bv32(0x8000_0000)
    is_nan = z3.UGT(abs_in, _bv32(0x7F80_0000))
    # Clamp `|v| > 448.0` (`0x43E0_0000`) to `±448.0`; NaN -> `+0.0`
    clamped = z3.If(
        is_nan,
        _bv32(0),
        z3.If(z3.UGT(abs_in, _bv32(0x43E0_0000)), sgn_in | _bv32(0x43E0_0000), bits),
    )

    sign8 = z3.Extract(7, 0, z3.LShR(clamped, 24) & _bv32(0x80))
    abs_b = clamped & _bv32(0x7FFF_FFFF)
    exp_f32 = z3.LShR(abs_b, 23)  # unsigned in 0..=135 after clamp
    mant_f32 = abs_b & _bv32(0x007F_FFFF)

    # Branch 1: `exp_e4 >= 15` <=> `exp_f32 >= 135` (for clamped values, `exp_f32 == 135`)
    lsb15 = z3.LShR(mant_f32, 20) & _bv32(1)
    if buggy_exp15_tie:
        # Deliberate bug: round-half-away-from-zero instead of RNE tie-to-even!
        qr15 = z3.LShR(mant_f32 + _bv32(0x0008_0000), 20)
    else:
        qr15 = z3.LShR(mant_f32 + _bv32(0x0007_FFFF) + lsb15, 20)
    q15 = z3.If(z3.UGT(qr15, _bv32(6)), _bv32(6), qr15)
    out_exp15 = sign8 | _bv8(15 << 3) | z3.Extract(7, 0, q15)

    # Branch 2: `0 < exp_e4 < 15` <=> `121 <= exp_f32 <= 134`
    lsb_n = z3.LShR(mant_f32, 20) & _bv32(1)
    rounded_n = mant_f32 + _bv32(0x0007_FFFF) + lsb_n
    carry_n = z3.LShR(rounded_n, 23)
    m3_n = z3.LShR(rounded_n, 20) & _bv32(7)
    e_n = (exp_f32 - _bv32(120)) + carry_n
    out_norm = z3.If(
        z3.And(z3.UGE(e_n, _bv32(15)), z3.UGE(m3_n, _bv32(7))),
        sign8 | _bv8(0x7E),
        sign8 | z3.Extract(7, 0, (e_n << 3) | m3_n),
    )

    # Branch 3: `exp_e4 <= 0` <=> `exp_f32 <= 120` (subnormal range; only `exp_f32 in 111..=120`
    # has `ts = 20 + (121 - exp_f32) < 31`, i.e., `shift = 121 - exp_f32 in 1..=10`)
    full_m = _bv32(0x0080_0000) | mant_f32
    out_sub = sign8
    for exp_val in range(111, 121):
        ts = 20 + (121 - exp_val)  # 21..=30
        lsb_s = z3.LShR(full_m, ts) & _bv32(1)
        half_m1 = (1 << (ts - 1)) - 1
        qr_s = z3.LShR(full_m + _bv32(half_m1) + lsb_s, ts)
        q_s = z3.If(z3.UGT(qr_s, _bv32(8)), _bv32(8), qr_s)
        out_sub = z3.If(exp_f32 == _bv32(exp_val), sign8 | z3.Extract(7, 0, q_s), out_sub)

    return z3.If(
        abs_b == _bv32(0),
        sign8,
        z3.If(
            z3.UGE(exp_f32, _bv32(135)),
            out_exp15,
            z3.If(z3.UGE(exp_f32, _bv32(121)), out_norm, out_sub),
        ),
    )


# ---------------------------------------------------------------------------
# 1. OCP E4M3FN all-256 finiteness, `0x7F`/`0xFF` clamping & decoder parity
# ---------------------------------------------------------------------------
def thm_e4m3fn_all256_finiteness_and_clamping() -> dict[str, Any]:
    """Exhaustive BitVec(8) proof over ALL 256 FP8 E4M3FN codes:
    - Both `ple_stage::cvt_e4m3_f32_inline!` and `qsa_sparse::decode_e4m3_byte_inline!`
      ALWAYS emit finite f32 (`exp < 255`, 0 NaN/Inf across all 256 codes);
    - `0x7F -> +448.0 (0x43E00000)`, `0xFF -> -448.0 (0xC3E00000)` in `ple_stage`;
    - `0x7F -> +0.0`, `0xFF -> +0.0` in `qsa_sparse`;
    - Exact bit-for-bit parity across all 254 finite codes (`(b & 0x7F) != 0x7F`);
    - Exact magnitude monotonicity on `0x00..=0x7E` and sign symmetry."""
    s = z3.Solver()
    b = z3.BitVec("b", 8)
    b2 = z3.BitVec("b2", 8)

    ple_f = _ple_cvt_e4m3_f32_bits(b)
    qsa_f = _qsa_decode_e4m3_f32_bits(b)

    ple_exp = z3.LShR(ple_f, 23) & _bv32(0xFF)
    qsa_exp = z3.LShR(qsa_f, 23) & _bv32(0xFF)

    # Not finite (exp == 255)
    bad_fin = z3.Or(ple_exp == _bv32(255), qsa_exp == _bv32(255))
    # Special clamping checks
    bad_nan_clamp = z3.Or(
        z3.And(b == _bv8(0x7F), z3.Or(ple_f != _bv32(0x43E0_0000), qsa_f != _bv32(0))),
        z3.And(b == _bv8(0xFF), z3.Or(ple_f != _bv32(0xC3E0_0000), qsa_f != _bv32(0))),
        z3.And(b == _bv8(0x00), z3.Or(ple_f != _bv32(0), qsa_f != _bv32(0))),
        z3.And(b == _bv8(0x80), z3.Or(ple_f != _bv32(0x8000_0000), qsa_f != _bv32(0x8000_0000))),
    )
    # Exact parity on all 254 finite codes
    bad_parity = z3.And((b & _bv8(0x7F)) != _bv8(0x7F), ple_f != qsa_f)
    # Sign symmetry on `ple_stage` across all 256 codes
    ple_neg = _ple_cvt_e4m3_f32_bits(b ^ _bv8(0x80))
    bad_sym = ple_neg != (ple_f ^ _bv32(0x8000_0000))
    # Strict magnitude monotonicity on `0x00 <= b < b2 <= 0x7E`
    ple_f2 = _ple_cvt_e4m3_f32_bits(b2)
    bad_mono = z3.And(
        z3.ULE(b2, _bv8(0x7E)),
        z3.ULT(b, b2),
        z3.UGE(ple_f, ple_f2),
    )

    s.add(z3.Or(bad_fin, bad_nan_clamp, bad_parity, bad_sym, bad_mono))
    return _check_unsat("e4m3fn_all256_finiteness_clamping_monotonicity", s)


# ---------------------------------------------------------------------------
# 2. OCP E4M3FN encoder `exp_e4 == 15` RNE tie-break (`-272.0 -> -256.0`) & all-f32 safety
# ---------------------------------------------------------------------------
def thm_e4m3fn_encoder_exp15_rne(buggy_exp15_tie: bool = False) -> dict[str, Any]:
    """Exhaustive BitVec(32) proof of `hc_trunk::f32_to_e4m3_byte_m!` across ALL 2^32 f32 patterns:
    (a) NEVER outputs NaN (`0x7F` or `0xFF`) for ANY 32-bit pattern;
    (b) Clamps all `|x| > 448.0` (incl. ±Inf) to `±0x7E`, and NaN to `0x00`;
    (c) Exact `exp_e4 == 15` (`[256.0, 448.0]`, step `32.0`) RNE tie-break for ALL
        mantissas `0..=0x600000`, explicitly including `-272.0 (0xC3880000) -> 0xF8 (-256.0)`
        and `-304.0 (0xC3980000) -> 0xFA (-320.0)`;
    (d) Exact round-trip `encode(decode(b)) == b` across all 254 finite E4M3FN codes."""
    s = z3.Solver()
    bits = z3.BitVec("bits", 32)
    enc = _hc_f32_to_e4m3_byte(bits, buggy_exp15_tie=buggy_exp15_tie)

    abs_b = bits & _bv32(0x7FFF_FFFF)
    sgn8 = z3.Extract(7, 0, z3.LShR(bits, 24) & _bv32(0x80))
    is_nan = z3.UGT(abs_b, _bv32(0x7F80_0000))

    # (a) Never emits 0x7F or 0xFF
    bad_nan_out = (enc & _bv8(0x7F)) == _bv8(0x7F)
    # (b) NaN -> 0x00, |x| > 448.0 (incl. Inf) -> sign | 0x7E
    bad_clamp = z3.Or(
        z3.And(is_nan, enc != _bv8(0x00)),
        z3.And(z3.Not(is_nan), z3.UGT(abs_b, _bv32(0x43E0_0000)), enc != (sgn8 | _bv8(0x7E))),
    )

    # (c) Exhaustive independent RNE specification on `exp_f32 == 135` (`[256.0, 448.0]`,
    # where `mant_f32` represents `mant_f32 / 2^20` in units of 32.0, exact step = 0x100000):
    #   q_floor = mant >> 20 (in 0..=6), rem = mant & 0xFFFFF (in 0..2^20)
    #   round up iff `rem > 0x80000` OR (`rem == 0x80000` AND `(q_floor & 1) == 1`)!
    mant = bits & _bv32(0x007F_FFFF)
    q_floor = z3.LShR(mant, 20)
    rem = mant & _bv32(0x000F_FFFF)
    round_up = z3.Or(
        z3.UGT(rem, _bv32(0x0008_0000)),
        z3.And(rem == _bv32(0x0008_0000), (q_floor & _bv32(1)) == _bv32(1)),
    )
    spec_q = q_floor + z3.If(round_up, _bv32(1), _bv32(0))
    spec_exp15 = sgn8 | _bv8(15 << 3) | z3.Extract(7, 0, spec_q)
    in_exp15 = z3.And(z3.LShR(abs_b, 23) == _bv32(135), z3.ULE(mant, _bv32(0x0060_0000)))
    bad_exp15 = z3.And(in_exp15, enc != spec_exp15)

    # Explicit symbolic pin on `-272.0 (0xC3880000) -> -256.0 (0xF8)` and `-304.0 (0xC3980000) -> -320.0 (0xFA)`
    bad_ties = z3.Or(
        z3.And(bits == _bv32(0xC388_0000), enc != _bv8(0xF8)),
        z3.And(bits == _bv32(0xC398_0000), enc != _bv8(0xFA)),
    )

    # (d) Round-trip `encode(decode(b8)) == b8` for all 254 finite E4M3FN bytes
    b8 = z3.BitVec("b8", 8)
    dec_b8 = _ple_cvt_e4m3_f32_bits(b8)
    rt_b8 = _hc_f32_to_e4m3_byte(dec_b8, buggy_exp15_tie=buggy_exp15_tie)
    bad_rt = z3.And((b8 & _bv8(0x7F)) != _bv8(0x7F), rt_b8 != b8)

    s.add(z3.Or(bad_nan_out, bad_clamp, bad_exp15, bad_ties, bad_rt))
    return _check_unsat("e4m3fn_encoder_exp15_rne_and_all_f32_clamp", s)


# ---------------------------------------------------------------------------
# 3. NVFP4 E2M1 (`0x8 -> +0.0`, exact 16-code decode, nibble pack/unpack bijection)
# ---------------------------------------------------------------------------
def thm_nvfp4_e2m1_decode_and_nibble_bijection() -> dict[str, Any]:
    """Prove across ALL 16 E2M1 nibbles, ALL 256 packed byte pairs, and ALL 32-bit
    8-nibble words (`fused_core.rs:165-176`, `ple_stage.rs:76-90`, `qsa_prep_out.rs:1046`):
    (a) Exact `0x8 -> +0.0 (0x00000000)` (no `-0.0` on code 8);
    (b) Exact bit-for-bit match of `ple_stage::e2m1_val_inline!` with the OCP E2M1 table;
    (c) Exact 2-nibble/byte and 8-nibble/u32 pack/unpack bijections."""
    s = z3.Solver()

    # Exact OCP NVFP4 E2M1 f32 bit patterns (with S01/OCP `0x8 -> +0.0`)
    ocp_e2m1_f32 = [
        0x00000000,  # 0: +0.0
        0x3F000000,  # 1: +0.5
        0x3F800000,  # 2: +1.0
        0x3FC00000,  # 3: +1.5
        0x40000000,  # 4: +2.0
        0x40400000,  # 5: +3.0
        0x40800000,  # 6: +4.0
        0x40C00000,  # 7: +6.0
        0x00000000,  # 8: +0.0  (S01 / OCP zero-sign rule)
        0xBF000000,  # 9: -0.5
        0xBF800000,  # A: -1.0
        0xBFC00000,  # B: -1.5
        0xC0000000,  # C: -2.0
        0xC0400000,  # D: -3.0
        0xC0800000,  # E: -4.0
        0xC0C00000,  # F: -6.0
    ]

    nib4 = z3.BitVec("nib4", 4)
    b = z3.ZeroExt(28, nib4)
    e = z3.LShR(b, 1) & _bv32(3)
    m = b & _bv32(1)
    nz_e = (e | z3.LShR(e, 1)) & _bv32(1)
    # Exact IEEE-754 f32 bit construction of `(nz_e + 0.5*m) * 2^(e - 1 + (1 - nz_e))`:
    # - e == 0, m == 0 -> 0x00000000 (+0.0)
    # - e == 0, m == 1 -> 0x3F000000 (+0.5 = 2^-1)
    # - e >= 1         -> ((e + 126) << 23) | (m << 22)
    mag_bits = z3.If(
        nz_e == _bv32(0),
        z3.If(m == _bv32(1), _bv32(0x3F000000), _bv32(0x00000000)),
        ((e + _bv32(126)) << 23) | (m << 22),
    )
    low3 = b & _bv32(7)
    nz_mag = (low3 | z3.LShR(low3, 1) | z3.LShR(low3, 2)) & _bv32(1)
    sgn_mask = ((z3.LShR(b, 3) & _bv32(1)) & nz_mag) << 31
    dec_bits = mag_bits | sgn_mask

    ref_bits = _bv32(ocp_e2m1_f32[0])
    for i in range(1, 16):
        ref_bits = z3.If(nib4 == z3.BitVecVal(i, 4), _bv32(ocp_e2m1_f32[i]), ref_bits)

    bad_dec = z3.Or(
        dec_bits != ref_bits,
        z3.And(nib4 == z3.BitVecVal(8, 4), dec_bits != _bv32(0)),
    )

    # 2-nibble byte pack/unpack bijection across all 256 byte patterns
    byte = z3.BitVec("byte", 8)
    n0, n1 = z3.BitVecs("n0 n1", 4)
    lo = z3.Extract(3, 0, byte & _bv8(0x0F))
    hi = z3.Extract(3, 0, z3.LShR(byte, 4) & _bv8(0x0F))
    repacked = z3.ZeroExt(4, lo) | (z3.ZeroExt(4, hi) << 4)
    packed = z3.ZeroExt(4, n0) | (z3.ZeroExt(4, n1) << 4)
    bad_byte_bij = z3.Or(
        repacked != byte,
        z3.Extract(3, 0, packed) != n0,
        z3.Extract(3, 0, z3.LShR(packed, 4)) != n1,
    )

    # 8-nibble u32 pack/unpack bijection (`gemm_ntk_lut_double_buf_tile`)
    w32 = z3.BitVec("w32", 32)
    repacked32 = _bv32(0)
    for k in range(8):
        nk = z3.LShR(w32, 4 * k) & _bv32(0xF)
        repacked32 = repacked32 | (nk << (4 * k))
    bad_u32_bij = repacked32 != w32

    s.add(z3.Or(bad_dec, bad_byte_bij, bad_u32_bij))
    return _check_unsat("nvfp4_e2m1_decode_0x8_and_nibble_bijection", s)


# ---------------------------------------------------------------------------
# 4. UE8M0 power-of-two scale exponents & exact reciprocal (`qsa_prep_out.rs:164-241`)
# ---------------------------------------------------------------------------
def thm_ue8m0_scale_exponents() -> dict[str, Any]:
    """Prove across ALL 256 UE8M0 byte codes (`qsa_prep_out.rs:164-172, 233-241`):
    (a) `sb in 1..=254` decodes to an exact normal positive power-of-two `2^(sb - 127)`
        (sign=0, mant=0, exp=sb); `sb == 0` decodes to exact subnormal `2^-127 (1<<22)`;
    (b) `ue8m0_inv(sb)` is exact `2^(-(sb - 127))` for ALL `sb in 1..=254`
        (exponents sum to `254` for `1..=253`, and `sb == 254` yields subnormal `2^-127`);
    (c) `ue8m0_for_e4m3` scale clamp always outputs `sb in 1..=254` (never 0 or 255)."""
    s = z3.Solver()
    sb8 = z3.BitVec("sb8", 8)
    sb = z3.ZeroExt(24, sb8)

    # `e8m0_to_f32!` (`qsa_prep_out.rs:164-172`)
    nz = z3.If(sb != _bv32(0), _bv32(1), _bv32(0))
    m_nz = _bv32(0) - nz
    dec_bits = ((sb << 23) & m_nz) | ((_bv32(1) << 22) & ~m_nz)

    # `ue8m0_inv!` (`qsa_prep_out.rs:233-241`)
    is_254 = z3.If(sb == _bv32(254), _bv32(1), _bv32(0))
    m_254 = _bv32(0) - is_254
    inv_bits = ((_bv32(1) << 22) & m_254) | (((_bv32(254) - sb) << 23) & ~m_254)

    bad_dec = z3.Or(
        # sb in 1..=254: exact positive normal power of 2
        z3.And(
            z3.UGE(sb, _bv32(1)),
            z3.ULE(sb, _bv32(254)),
            z3.Or(
                (dec_bits & _bv32(0x8000_0000)) != _bv32(0),
                (dec_bits & _bv32(0x007F_FFFF)) != _bv32(0),
                z3.LShR(dec_bits, 23) != sb,
            ),
        ),
        # sb == 0: exact subnormal 2^-127
        z3.And(sb == _bv32(0), dec_bits != _bv32(1 << 22)),
    )

    bad_inv = z3.Or(
        # sb in 1..=253: product exponent = (sb - 127) + (254 - sb - 127) = 0 (exact 1.0)
        z3.And(
            z3.UGE(sb, _bv32(1)),
            z3.ULE(sb, _bv32(253)),
            z3.Or(
                (inv_bits & _bv32(0x807F_FFFF)) != _bv32(0),
                z3.LShR(dec_bits, 23) + z3.LShR(inv_bits, 23) != _bv32(254),
            ),
        ),
        # sb == 254 (2^+127): reciprocal is exact subnormal 2^-127 (1 << 22)
        z3.And(sb == _bv32(254), inv_bits != _bv32(1 << 22)),
    )

    # `ue8m0_for_e4m3!` clamping logic over arbitrary `d_bits` (`qsa_prep_out.rs:222-229`)
    d_bits = z3.BitVec("d_bits", 32)
    is_zero = z3.Bool("is_zero")
    is_tiny = z3.Bool("is_tiny")
    exp_raw = z3.LShR(d_bits + _bv32(0x007F_FFFF), 23)
    exp_c1 = z3.If(z3.ULT(exp_raw, _bv32(1)), _bv32(1), exp_raw)
    exp_c2 = z3.If(z3.UGT(exp_c1, _bv32(254)), _bv32(254), exp_c1)
    nz_val = z3.If(is_tiny, _bv32(1), exp_c2)
    out_sb = z3.If(is_zero, _bv32(127), nz_val)
    bad_clamp = z3.Or(z3.ULT(out_sb, _bv32(1)), z3.UGT(out_sb, _bv32(254)))

    s.add(z3.Or(bad_dec, bad_inv, bad_clamp))
    return _check_unsat("ue8m0_scale_exponents_and_reciprocal_all256", s)


# ---------------------------------------------------------------------------
# 5. BF16 RNE rounding, monotonicity, round-trip & `pack_bf16x4` bijection
# ---------------------------------------------------------------------------
def thm_bf16_rne_monotonicity_and_pack() -> dict[str, Any]:
    """Prove for `f32_to_bf16(bits) = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16`
    (`rustgpu/src/main.rs:37-43`, `dflash2.rs:2481`, `qsa_sparse.rs:296-310`):
    (a) Exact monotonicity across ALL 2^31 non-negative finite & +Inf f32 values
        (`0 <= a <= b <= 0x7F800000 => bf16(a) <= bf16(b)`);
    (b) Exact round-to-nearest-even (RNE) on ALL finite midpoint ties (`lo16 == 0x8000`):
        result LSB is ALWAYS even (`(bf16(a) & 1) == 0`);
    (c) Exact 65,536-value round-trip `f32_to_bf16(bf16_to_f32(h)) == h` for ALL `u16`;
    (d) Exact `pack_bf16x4` 64-bit pack/unpack bijection across ALL `(h0, h1, h2, h3)`."""
    s = z3.Solver()

    def f32_to_bf16(x: z3.BitVecRef) -> z3.BitVecRef:
        rounded = x + _bv32(0x7FFF) + (z3.LShR(x, 16) & _bv32(1))
        return z3.Extract(31, 16, rounded)

    # (a) Monotonicity on all non-negative non-NaN f32 (`0 <= a <= b <= 0x7F80_0000`)
    a, b = z3.BitVecs("a b", 32)
    bad_mono = z3.And(
        z3.ULE(a, b),
        z3.ULE(b, _bv32(0x7F80_0000)),
        z3.UGT(f32_to_bf16(a), f32_to_bf16(b)),
    )

    # (b) Exact RNE on ALL finite midpoint ties (`abs < 0x7F80_0000` & `(x & 0xFFFF) == 0x8000`)
    x = z3.BitVec("x", 32)
    abs_x = x & _bv32(0x7FFF_FFFF)
    hi_x = z3.Extract(31, 16, x)
    bf_x = f32_to_bf16(x)
    # Independent RNE spec for midpoint tie: add 1 iff hi_x is odd
    spec_tie = hi_x + z3.If((hi_x & _bv16(1)) == _bv16(1), _bv16(1), _bv16(0))
    bad_tie = z3.And(
        z3.ULT(abs_x, _bv32(0x7F80_0000)),
        (x & _bv32(0xFFFF)) == _bv32(0x8000),
        z3.Or(bf_x != spec_tie, (bf_x & _bv16(1)) != _bv16(0)),
    )
    # Non-tie rounding accuracy: `< 0x8000` truncates to `hi_x`; `> 0x8000` rounds to `hi_x + 1`
    bad_nontie = z3.And(
        z3.ULT(abs_x, _bv32(0x7F80_0000)),
        z3.Or(
            z3.And(z3.ULT(x & _bv32(0xFFFF), _bv32(0x8000)), bf_x != hi_x),
            z3.And(z3.UGT(x & _bv32(0xFFFF), _bv32(0x8000)), bf_x != hi_x + _bv16(1)),
        ),
    )

    # (c) Exact round-trip across all 65,536 u16 BF16 patterns
    h = z3.BitVec("h", 16)
    widened = z3.ZeroExt(16, h) << 16
    bad_rt = f32_to_bf16(widened) != h

    # (d) `pack_bf16x4` 64-bit bijection (`qsa_sparse.rs:304-310`)
    h0, h1, h2, h3 = z3.BitVecs("h0 h1 h2 h3", 16)
    p64 = (
        z3.ZeroExt(48, h0)
        | (z3.ZeroExt(48, h1) << 16)
        | (z3.ZeroExt(48, h2) << 32)
        | (z3.ZeroExt(48, h3) << 48)
    )
    w64 = z3.BitVec("w64", 64)
    rw64 = (
        z3.ZeroExt(48, z3.Extract(15, 0, w64))
        | (z3.ZeroExt(48, z3.Extract(31, 16, w64)) << 16)
        | (z3.ZeroExt(48, z3.Extract(47, 32, w64)) << 32)
        | (z3.ZeroExt(48, z3.Extract(63, 48, w64)) << 48)
    )
    bad_pack = z3.Or(
        z3.Extract(15, 0, p64) != h0,
        z3.Extract(31, 16, p64) != h1,
        z3.Extract(47, 32, p64) != h2,
        z3.Extract(63, 48, p64) != h3,
        rw64 != w64,
    )

    s.add(z3.Or(bad_mono, bad_tie, bad_nontie, bad_rt, bad_pack))
    return _check_unsat("bf16_rne_monotonicity_roundtrip_and_pack4", s)


THEOREMS: list[Callable[[], dict[str, Any]]] = [
    thm_e4m3fn_all256_finiteness_and_clamping,
    thm_e4m3fn_encoder_exp15_rne,
    thm_nvfp4_e2m1_decode_and_nibble_bijection,
    thm_ue8m0_scale_exponents,
    thm_bf16_rne_monotonicity_and_pack,
]


def run_proofs() -> list[dict[str, Any]]:
    return [fn() for fn in THEOREMS]


def run_negative_selftest() -> dict[str, Any]:
    """Inject the real `exp_e4 == 15` round-half-away-from-zero bug (caught on
    `-272.0 -> -288.0` vs RNE `-256.0`) and assert Z3 produces a concrete SAT counterexample."""
    res = thm_e4m3fn_encoder_exp15_rne(buggy_exp15_tie=True)
    return {
        "module": MODULE_NAME,
        "bug": "broken exp_e4==15 tie-break (round-half-away instead of RNE on -272.0)",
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
