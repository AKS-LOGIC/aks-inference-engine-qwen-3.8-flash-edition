#!/usr/bin/env python3
"""Track Z1 (Module 1/4): Exhaustive Z3 BitVec + exact Euclidean LIA UNSAT proofs
of GPU integer divmod strength-reductions and indexing algebra grounded in `aks-inference`.

Every theorem below proves universal equivalence/bounds over ALL valid inputs
(UNSAT of the negated property = exhaustive formal proof, 0 sampling):
  - For non-power-of-two magic reciprocals (`/160`, `/60`, `/10`, `/9`, `/47`, `/94`, `/188`),
    we prove BOTH:
      (a) BitVec(64) bit-semantics lemma: `ZeroExt(32, x) * M` never overflows `u64` and
          `LShR(Extract(63, 32, prod), sh) == Extract(31, 0, LShR(prod, 32 + sh))` across
          ALL 2^32 `BitVec(32)` inputs;
      (b) Exact Euclidean division uniqueness over ALL `x in [0, 2^32)`:
          `q = floor((x * M) / 2^(32 + sh))` satisfies `0 <= x - q * d < d`, hence
          `q == x / d` and `x - q * d == x % d` universally for ALL `2^32` `u32` inputs!
  - For power-of-two divmods (`/32`, `/512`, `/128`, `% 2048`), ring wraps, dynamic
    verify chunk bounds (`188/94/47`), `376`-CTA decomposition, and MoE `spk=2` partial
    capacity (`1,300,800 < 1,638,400`), we prove pure `BitVec(32)`/`BitVec(64)` UNSAT directly.

Grounded sources:
  - `crates/core/src/lib.rs` (`FLASH_NEXT`: hidden=2560, ple_cols=160, qsa_layers=12, ...)
  - `rustgpu/src/verified/ple_stage.rs` (`PLE_HEAD_DIM=160`, `PLE_HIST_ROWS=9`, dilated-3)
  - `rustgpu/src/verified/moe_tma_ring.rs` (`SPK2_MAX_NG=60`, `DENSE_TC_GU_OFF=72_000`,
    `SHDOWN_CTR_OFF=1_638_400`, `STAGE_TIMER_OFF_BYTES=7_424_000`, `D_DENSE_PART_FLOATS=2<<20`)
  - `rustgpu/src/verified/qsa_prep_out.rs` (`KV_PAGE_SIZE=512`, `QSA_K_GROUPS=80`, `OUT_K_GROUPS=192`)
  - `rustgpu/src/verified/qsa_sparse.rs` (`FUSED_CTAS=376`, `HALF_CTAS=188`, `PART_SLOTS=24_576`,
    `VERIFY_PART_USED=9_024`, `dyn_verify_chunks in {188, 94, 47}`, `KV_PAGE_BLOCKS=128`)
  - `rustgpu/src/verified/dflash2_draft.rs` (`DFLASH2_SLIDING_WINDOW=2048`, `CONV_NUM_GROUPS=160`)
  - `rustgpu/src/verified/fused_core.rs` (`FUSED_CTAS=376`, `FUSED_SMS=188`, `HC_SLAB_CTAS=94`,
    `FUSED_INC=47`, `FOLD=8`)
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


MODULE_NAME = "prove_divmod_strength"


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


def _prove_magic_divmod_u32(
    name: str,
    specs: list[tuple[int, int, int]],
    extra_bv_bad: Callable[[], z3.BoolRef] | None = None,
    extra_int_bad: Callable[[list[z3.ArithRef]], z3.BoolRef] | None = None,
) -> dict[str, Any]:
    """Exhaustively prove `(d, magic, shift)` unsigned magic division over ALL 2^32 `u32` inputs:
    1. BitVec(64) bit-semantics: `ZeroExt(32, x) * magic` never overflows `u64` and
       `LShR(Extract(63, 32, prod), sh) == Extract(31, 0, LShR(prod, 32 + sh))`.
    2. Exact Euclidean uniqueness on `Int` over `0 <= x < 2^32`:
       `q = (x * magic) / 2^(32 + sh)` satisfies `0 <= x - q * d < d` (and `q <= x`),
       proving `q == floor(x / d)` and `r = x - q * d == x mod d` for ALL `2^32` inputs."""
    t0 = time.perf_counter()

    # Step 1: BitVec(64) no-overflow + shift extraction bit-equivalence
    s_bv = z3.Solver()
    bv_bads: list[z3.BoolRef] = []
    for i, (_d, magic, sh) in enumerate(specs):
        x = z3.BitVec(f"x_bv_{i}", 32)
        x64 = z3.ZeroExt(32, x)
        m64 = _bv64(magic)
        prod = x64 * m64
        hi_sh = z3.LShR(z3.Extract(63, 32, prod), sh)
        full_sh = z3.Extract(31, 0, z3.LShR(prod, 32 + sh))
        bv_bads.append(z3.Not(z3.BVMulNoOverflow(x64, m64, False)))
        bv_bads.append(hi_sh != full_sh)
    if extra_bv_bad is not None:
        bv_bads.append(extra_bv_bad())
    s_bv.add(z3.Or(*bv_bads))
    res_bv = s_bv.check()
    if res_bv != z3.unsat:
        dt = time.perf_counter() - t0
        out: dict[str, Any] = {"name": name, "result": str(res_bv), "elapsed_s": dt}
        if res_bv == z3.sat:
            out["model"] = str(s_bv.model())
        return out

    # Step 2: Exact Euclidean division uniqueness across ALL 0 <= x < 2^32
    s_int = z3.Solver()
    int_bads: list[z3.BoolRef] = []
    xis: list[z3.ArithRef] = []
    for i, (d, magic, sh) in enumerate(specs):
        xi = z3.Int(f"idx_{i}")
        xis.append(xi)
        s_int.add(xi >= 0, xi < (1 << 32))
        q = (xi * magic) / (1 << (32 + sh))
        r = xi - q * d
        int_bads.append(z3.Or(q < 0, r < 0, r >= d, q * d + r != xi))
    if extra_int_bad is not None:
        int_bads.append(extra_int_bad(xis))
    s_int.add(z3.Or(*int_bads))
    res_int = s_int.check()
    dt = time.perf_counter() - t0
    out = {"name": name, "result": str(res_int), "elapsed_s": dt}
    if res_int == z3.sat:
        out["model"] = str(s_int.model())
    return out


# ---------------------------------------------------------------------------
# 1. PLE head/col `idx / 160` & `idx % 160` (`ple_stage.rs`, `dflash2_draft.rs`)
# ---------------------------------------------------------------------------
def thm_ple_divmod_160_strength(magic: int = 0xCCCCCCCD) -> dict[str, Any]:
    """Prove `umulhi32(idx, 0xCCCCCCCD) >> 7 == idx / 160` and
    `idx - q * 160 == idx % 160` exhaustively across ALL 2^32 `u32` inputs,
    plus exact 16-head bijection on `idx < 2560` (`FLASH_NEXT.hidden`)."""

    def extra_int(xis: list[z3.ArithRef]) -> z3.BoolRef:
        x_h = xis[0]
        q_h = (x_h * magic) / (1 << 39)
        return z3.And(x_h < 2560, z3.Or(q_h < 0, q_h >= 16))

    return _prove_magic_divmod_u32(
        "ple_divmod_160_strength_all_u32",
        [(160, magic, 7)],
        extra_int_bad=extra_int,
    )


# ---------------------------------------------------------------------------
# 2. MoE `ng <= 60`: `idx / 60` & `idx % 60` + `pair / 10` (`moe_tma_ring.rs:69-71`)
# ---------------------------------------------------------------------------
def thm_moe_divmod_60_strength() -> dict[str, Any]:
    """Prove `umulhi32(idx, 0x88888889) >> 5 == idx / 60` and
    `umulhi32(pair, 0xCCCCCCCD) >> 3 == pair / 10` exhaustively across ALL 2^32 `u32`,
    plus exact `(g_idx, colblk)` pair bijection over `SPK2_MAX_PAIRS = 600`."""

    def extra_int(xis: list[z3.ArithRef]) -> z3.BoolRef:
        p = xis[1]
        g = (p * 0xCCCCCCCD) / (1 << 35)
        cb = p - g * 10
        return z3.And(
            p < 600,
            z3.Or(g < 0, g >= 60, cb < 0, cb >= 10, g * 10 + cb != p),
        )

    return _prove_magic_divmod_u32(
        "moe_divmod_60_and_pair600_strength_all_u32",
        [(60, 0x88888889, 5), (10, 0xCCCCCCCD, 3)],
        extra_int_bad=extra_int,
    )


# ---------------------------------------------------------------------------
# 3. MXFP8 block-32 `idx / 32` & `idx % 32` (`qsa_prep_out.rs`, `hc_trunk.rs`)
# ---------------------------------------------------------------------------
def thm_mxfp8_divmod_32_shift() -> dict[str, Any]:
    """Prove `idx >> 5 == idx / 32` and `idx & 31 == idx % 32` across ALL `u32`
    and `u64`, and exact 80-group (`2560`) and 192-group (`6144`) coverage."""
    s = z3.Solver()
    x32 = z3.BitVec("x32", 32)
    x64 = z3.BitVec("x64", 64)
    q32, r32 = z3.LShR(x32, 5), x32 & _bv32(31)
    q64, r64 = z3.LShR(x64, 5), x64 & _bv64(31)

    bad32 = z3.Or(q32 != z3.UDiv(x32, _bv32(32)), r32 != z3.URem(x32, _bv32(32)))
    bad64 = z3.Or(q64 != z3.UDiv(x64, _bv64(32)), r64 != z3.URem(x64, _bv64(32)))
    bad_g80 = z3.And(z3.ULT(x32, _bv32(2560)), z3.UGE(q32, _bv32(80)))
    bad_g192 = z3.And(z3.ULT(x32, _bv32(6144)), z3.UGE(q32, _bv32(192)))
    s.add(z3.Or(bad32, bad64, bad_g80, bad_g192))
    return _check_unsat("mxfp8_divmod_32_shift_all_u32_u64", s)


# ---------------------------------------------------------------------------
# 4. Paged KV `pos / 512` & `pos % 512` + `g / 128` (`qsa_prep_out.rs`, `qsa_sparse.rs`)
# ---------------------------------------------------------------------------
def thm_paged_kv_divmod_512_shift() -> dict[str, Any]:
    """Prove `pos >> 9 == pos / 512`, `pos & 511 == pos % 512`, pooled block
    `g >> 7 == g / 128`, `g & 127 == g % 128` across ALL `u32`, AND physical
    paged-KV slot injectivity `pp * 512 + off` for `pp < 4096` (up to 2M tokens)."""
    s = z3.Solver()
    pos = z3.BitVec("pos", 32)
    g = z3.BitVec("g", 32)

    bad_512 = z3.Or(
        z3.LShR(pos, 9) != z3.UDiv(pos, _bv32(512)),
        (pos & _bv32(511)) != z3.URem(pos, _bv32(512)),
        (z3.LShR(pos, 9) << 9) + (pos & _bv32(511)) != pos,
    )
    bad_128 = z3.Or(
        z3.LShR(g, 7) != z3.UDiv(g, _bv32(128)),
        (g & _bv32(127)) != z3.URem(g, _bv32(128)),
    )

    pp1, pp2 = z3.BitVecs("pp1 pp2", 32)
    o1, o2 = z3.BitVecs("o1 o2", 32)
    slot1 = pp1 * _bv32(512) + o1
    slot2 = pp2 * _bv32(512) + o2
    bad_inj = z3.And(
        z3.ULT(pp1, _bv32(4096)),
        z3.ULT(pp2, _bv32(4096)),
        z3.ULT(o1, _bv32(512)),
        z3.ULT(o2, _bv32(512)),
        z3.Or(pp1 != pp2, o1 != o2),
        slot1 == slot2,
    )
    s.add(z3.Or(bad_512, bad_128, bad_inj))
    return _check_unsat("paged_kv_divmod_512_and_128_all_u32", s)


# ---------------------------------------------------------------------------
# 5. DFlash2 2048-slot sliding-window ring wrap (`dflash2_draft.rs:66,528`)
# ---------------------------------------------------------------------------
def thm_dflash2_ring_2048_wrap() -> dict[str, Any]:
    """Prove `(ring_pos + s) % 2048 == (ring_pos + s) & 2047` for ALL `u32`
    pairs `(ring_pos, s)` (including modular `u32` wraparound, since `2048 | 2^32`),
    and exact bijective window shift across `s in 0..2048`."""
    s = z3.Solver()
    pos, step, step2 = z3.BitVecs("pos step step2", 32)
    sum32 = pos + step
    sum64 = z3.ZeroExt(32, pos) + z3.ZeroExt(32, step)

    fast = sum32 & _bv32(2047)
    ref32 = z3.URem(sum32, _bv32(2048))
    ref64 = z3.Extract(31, 0, z3.URem(sum64, _bv64(2048)))

    bad_coll = z3.And(
        z3.ULT(step, _bv32(2048)),
        z3.ULT(step2, _bv32(2048)),
        step != step2,
        ((pos + step) & _bv32(2047)) == ((pos + step2) & _bv32(2047)),
    )
    s.add(z3.Or(fast != ref32, fast != ref64, z3.UGE(fast, _bv32(2048)), bad_coll))
    return _check_unsat("dflash2_ring_2048_wrap_all_u32", s)


# ---------------------------------------------------------------------------
# 6. PLE 9-row dilated-3 conv ring (`ple_stage.rs:64-73,532,637`)
# ---------------------------------------------------------------------------
def thm_ple_conv_9row_dilated3_ring() -> dict[str, Any]:
    """Prove:
    (a) Exact magic divmod for `/ 9` (`umulhi32(x, 0x38E38E39) >> 1`) over ALL `u32`;
    (b) Cyclic 9-row ring `(head + j) % 9` is bijective for `j in 0..9`;
    (c) Dilated-3 4-tap causal window indices `t + k * 3` for `t in 0..W` (`W <= 8`),
        `k in 0..4` stay strictly `< 9 + W <= 17` (`SH_WIN8`), and post-step state
        shift `hist'[j] = win[j + W]` strictly stays in `[W, 9 + W) <= 17`."""

    def extra_bv() -> z3.BoolRef:
        head, j1, j2 = z3.BitVecs("head j1 j2", 32)
        bad_ring9 = z3.And(
            z3.ULT(head, _bv32(9)),
            z3.ULT(j1, _bv32(9)),
            z3.ULT(j2, _bv32(9)),
            j1 != j2,
            z3.URem(head + j1, _bv32(9)) == z3.URem(head + j2, _bv32(9)),
        )
        w, t, k, j = z3.BitVecs("w t k j", 32)
        tap_idx = t + k * _bv32(3)
        shift_idx = j + w
        bad_dilated = z3.And(
            z3.UGE(w, _bv32(1)),
            z3.ULE(w, _bv32(8)),
            z3.ULT(t, w),
            z3.ULT(k, _bv32(4)),
            z3.ULT(j, _bv32(9)),
            z3.Or(
                z3.UGE(tap_idx, _bv32(9) + w),
                z3.UGE(tap_idx, _bv32(17)),
                z3.UGE(shift_idx, _bv32(9) + w),
                z3.UGE(shift_idx, _bv32(17)),
                z3.And(
                    w == _bv32(1),
                    z3.Or(z3.UGE(tap_idx, _bv32(10)), z3.UGE(shift_idx, _bv32(10))),
                ),
            ),
        )
        return z3.Or(bad_ring9, bad_dilated)

    return _prove_magic_divmod_u32(
        "ple_conv_9row_dilated3_ring_all_u32",
        [(9, 0x38E38E39, 1)],
        extra_bv_bad=extra_bv,
    )


# ---------------------------------------------------------------------------
# 7. Sparse QSA `188 / 94 / 47` dynamic chunks <= 9,024 (`qsa_sparse.rs:47-68`)
# ---------------------------------------------------------------------------
def thm_qsa_sparse_188_94_47_chunks() -> dict[str, Any]:
    """Prove:
    (a) Exact magic reciprocals for `/ 47` (`>> 5`), `/ 94` (`>> 6`), `/ 188` (`>> 7`)
        using shared Granlund-Montgomery constant `0xAE4C415D` over ALL 2^32 `u32`;
    (b) `376 = 188*2 = 94*4 = 47*8` CTA-to-SM-pair/slab/fold decomposition;
    (c) For ALL `live_rows in 1..=8`, `chunks = dyn_verify_chunks(live_rows)` satisfies
        `live_rows * 24 * chunks <= 9_024 <= 24_576`, and slot `(r * 24 + h) * chunks + c`
        is strictly `< 9_024` and injective across all distinct `(r, h, c)`."""

    def extra_bv() -> z3.BoolRef:
        live_rows = z3.BitVec("live_rows", 32)
        chunks = z3.If(
            z3.ULE(live_rows, _bv32(2)),
            _bv32(188),
            z3.If(z3.ULE(live_rows, _bv32(4)), _bv32(94), _bv32(47)),
        )
        r1, r2 = z3.BitVecs("r1 r2", 32)
        h1, h2 = z3.BitVecs("h1 h2", 32)
        c1, c2 = z3.BitVecs("c1 c2", 32)
        slot1 = (r1 * _bv32(24) + h1) * chunks + c1
        slot2 = (r2 * _bv32(24) + h2) * chunks + c2
        total_used = live_rows * _bv32(24) * chunks

        valid_dyn = z3.And(
            z3.UGE(live_rows, _bv32(1)),
            z3.ULE(live_rows, _bv32(8)),
            z3.ULT(r1, live_rows),
            z3.ULT(r2, live_rows),
            z3.ULT(h1, _bv32(24)),
            z3.ULT(h2, _bv32(24)),
            z3.ULT(c1, chunks),
            z3.ULT(c2, chunks),
        )
        bad_dyn = z3.And(
            valid_dyn,
            z3.Or(
                z3.UGT(total_used, _bv32(9_024)),
                z3.UGT(total_used, _bv32(24_576)),
                z3.UGE(slot1, total_used),
                z3.UGE(slot1, _bv32(9_024)),
                z3.And(z3.Or(r1 != r2, h1 != h2, c1 != c2), slot1 == slot2),
            ),
        )

        # 376-CTA resident grid decomposition (`fused_core.rs:72-80`)
        bx = z3.BitVec("bx", 32)
        slab = z3.UDiv(bx, _bv32(94))
        slab_loc = z3.URem(bx, _bv32(94))
        bad_376 = z3.And(
            z3.ULT(bx, _bv32(376)),
            z3.Or(
                z3.UGE(z3.LShR(bx, 1), _bv32(188)),
                z3.UGE(z3.LShR(bx, 3), _bv32(47)),
                z3.UGE(slab, _bv32(4)),
                slab * _bv32(94) + slab_loc != bx,
            ),
        )
        return z3.Or(bad_dyn, bad_376)

    return _prove_magic_divmod_u32(
        "qsa_sparse_188_94_47_chunks_and_376_grid",
        [
            (47, 0xAE4C415D, 5),
            (94, 0xAE4C415D, 6),
            (188, 0xAE4C415D, 7),
        ],
        extra_bv_bad=extra_bv,
    )


# ---------------------------------------------------------------------------
# 8. MoE `spk=2 ng <= 60` partial capacity (`1,300,800 < 1,638,400`)
# ---------------------------------------------------------------------------
def thm_moe_spk2_partial_capacity() -> dict[str, Any]:
    """Prove for ALL `ng in 1..=60`, `g_idx < ng`, `colblk < 10`, `k_half < 2`,
    `row < 8`, `col < 64`: `moe_gu_dense_part_off(pair_id, k_half, row, col)`
    stays strictly within `[72_000, 1_300_800)` `< 1_638_400` (`SHDOWN_CTR_OFF`)
    `< 1_856_000` (`STAGE_TIMER_OFF_BYTES / 4`) `< 2_097_152` (`d_dense_part`),
    and is strictly injective across distinct 5-tuples `(g, cb, kh, row, col)`."""
    s = z3.Solver()
    ng = z3.BitVec("ng", 64)
    g1, g2 = z3.BitVecs("g1 g2", 64)
    cb1, cb2 = z3.BitVecs("cb1 cb2", 64)
    kh1, kh2 = z3.BitVecs("kh1 kh2", 64)
    r1, r2 = z3.BitVecs("r1 r2", 64)
    c1, c2 = z3.BitVecs("c1 c2", 64)

    def _off(
        g: z3.BitVecRef,
        cb: z3.BitVecRef,
        kh: z3.BitVecRef,
        r: z3.BitVecRef,
        c: z3.BitVecRef,
    ) -> z3.BitVecRef:
        pair = g * _bv64(10) + cb
        return _bv64(72_000) + (pair * _bv64(2) + kh) * _bv64(1024) + r * _bv64(64) + c

    off1 = _off(g1, cb1, kh1, r1, c1)
    off2 = _off(g2, cb2, kh2, r2, c2)

    valid = z3.And(
        z3.UGE(ng, _bv64(1)),
        z3.ULE(ng, _bv64(60)),
        z3.ULT(g1, ng),
        z3.ULT(g2, ng),
        z3.ULT(cb1, _bv64(10)),
        z3.ULT(cb2, _bv64(10)),
        z3.ULT(kh1, _bv64(2)),
        z3.ULT(kh2, _bv64(2)),
        z3.ULT(r1, _bv64(8)),
        z3.ULT(r2, _bv64(8)),
        z3.ULT(c1, _bv64(64)),
        z3.ULT(c2, _bv64(64)),
    )
    bad = z3.Or(
        z3.ULT(off1, _bv64(72_000)),
        z3.UGE(off1, _bv64(1_300_800)),
        z3.UGE(off1, _bv64(1_638_400)),
        z3.UGE(off1 * _bv64(4), _bv64(7_424_000)),
        z3.UGE(off1, _bv64(2 << 20)),
        z3.And(z3.Or(g1 != g2, cb1 != cb2, kh1 != kh2, r1 != r2, c1 != c2), off1 == off2),
    )
    s.add(valid, bad)
    return _check_unsat("moe_spk2_partial_capacity_1300800_lt_1638400", s)


THEOREMS: list[Callable[[], dict[str, Any]]] = [
    thm_ple_divmod_160_strength,
    thm_moe_divmod_60_strength,
    thm_mxfp8_divmod_32_shift,
    thm_paged_kv_divmod_512_shift,
    thm_dflash2_ring_2048_wrap,
    thm_ple_conv_9row_dilated3_ring,
    thm_qsa_sparse_188_94_47_chunks,
    thm_moe_spk2_partial_capacity,
]


def run_proofs() -> list[dict[str, Any]]:
    return [fn() for fn in THEOREMS]


def run_negative_selftest() -> dict[str, Any]:
    """Inject a real off-by-one magic multiplier (`0xCCCCCCCE` instead of
    `0xCCCCCCCD` for `idx / 160`) and assert Z3 produces a concrete SAT counterexample."""
    res = thm_ple_divmod_160_strength(magic=0xCCCCCCCE)
    return {
        "module": MODULE_NAME,
        "bug": "off-by-one magic multiplier 0xCCCCCCCE for idx/160",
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
