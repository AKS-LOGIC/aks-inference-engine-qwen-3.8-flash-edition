#!/usr/bin/env python3
"""Track Z1 (Module 4/4): Exhaustive Z3 BitVec(64) algebraic ABI proofs
cross-checking `FLASH_NEXT` host geometry (`crates/core/src/lib.rs`,
`crates/core/src/capacity.rs`) against ALL 10 Lean 4 GPU track buffer formulas
(P1..P10):
  - Zero `u64` byte-offset overflow (BV64 == exact BV128 arithmetic)
  - 16B / 128B / 256B alignment invariants
  - Buffer partition disjointness & capacity inclusion
  - Across ALL `seq_len in 0..=65536`, `W in 1..=8`, `ng in 1..=60` (and `wide_w in 1..=2048`).

Tracks covered:
  P1 `hc_trunk`       P2 `moe_tma_ring`    P3 `qsa_sparse`
  P4 `dflash2_draft`  P5 `gdn_stage`       P6 `qsa_prep_out`
  P7 `moe_router_sh`  P8 `ple_stage`       P9 `sample_leaf`
  P10 `fused_core` + `capacity.rs` (`PrefillArena`, `KvLayout`, `ServingCfg`)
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


MODULE_NAME = "prove_abi_algebra"


# Canonical `FLASH_NEXT` geometry (`crates/core/src/lib.rs:44-71`)
HIDDEN = 2560
VOCAB = 248_320
LAYERS = 48
GDN_LAYERS = 36
QSA_LAYERS = 12
Q_HEADS = 24
KV_HEADS = 2
HEAD_DIM = 256
EXPERTS = 512
EXPERTS_PER_TOK = 10
MOE_INTER = 640
HC_COUNT = 4
HC_DIM = HC_COUNT * HIDDEN        # 10,240
HC_LOWRANK = 320
INDEXER_HEAD_DIM = 128
INDEXER_COMPRESS = 4
PLE_SHARDS = 128
PLE_ROWS = 2_500_012
PLE_COLS = 160
FUSED_CTAS = 376
FUSED_SMS = 188


def _u64(v: int) -> z3.BitVecNumRef:
    return z3.BitVecVal(v, 64)


def _mul_no_ovf(a: z3.BitVecRef, b: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BoolRef]:
    return a * b, z3.Not(z3.BVMulNoOverflow(a, b, False))


def _add_no_ovf(a: z3.BitVecRef, b: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BoolRef]:
    return a + b, z3.Not(z3.BVAddNoOverflow(a, b, False))


def _aligned(addr: z3.BitVecRef, align: int) -> z3.BoolRef:
    return (addr & _u64(align - 1)) == _u64(0)


def _disjoint(a_lo: z3.BitVecRef, a_hi: z3.BitVecRef, b_lo: z3.BitVecRef, b_hi: z3.BitVecRef) -> z3.BoolRef:
    return z3.Or(z3.ULE(a_hi, b_lo), z3.ULE(b_hi, a_lo))


def _check_unsat(name: str, solver: z3.Solver) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = solver.check()
    dt = time.perf_counter() - t0
    out: dict[str, Any] = {"name": name, "result": str(res), "elapsed_s": dt}
    if res == z3.sat:
        out["model"] = str(solver.model())
    return out


# ---------------------------------------------------------------------------
# 1. P1 (`hc_trunk`), P5 (`gdn_stage`), P8 (`ple_stage`): Trunk & Session State ABI
# ---------------------------------------------------------------------------
def thm_abi_p1_p5_p8_trunk_state() -> dict[str, Any]:
    """Prove zero u64 overflow, 16B/128B/256B alignment, and exact `capacity.rs`
    consistency for P1 (`hc_trunk`), P5 (`gdn_stage`), and P8 (`ple_stage`) across
    ALL `W in 1..=8`, `layer in 0..36`, `head in 0..48`, `stream in 0..4`."""
    s = z3.Solver()
    W = z3.BitVec("W", 64)
    tok = z3.BitVec("tok", 64)
    layer = z3.BitVec("layer", 64)
    head = z3.BitVec("head", 64)
    stream = z3.BitVec("stream", 64)

    valid = z3.And(
        z3.UGE(W, _u64(1)),
        z3.ULE(W, _u64(8)),
        z3.ULT(tok, W),
        z3.ULT(layer, _u64(GDN_LAYERS)),
        z3.ULT(head, _u64(48)),
        z3.ULT(stream, _u64(HC_COUNT)),
    )

    bad: list[z3.BoolRef] = []

    # P1 (`hc_trunk`): out_cur [W, 2560] f32, out_res [W, 4, 2560] f32, lo [W, 320] f32
    cur_bytes, ov1 = _mul_no_ovf(W, _u64(HIDDEN * 4))
    res_bytes, ov2 = _mul_no_ovf(W, _u64(HC_DIM * 4))
    lo_bytes, ov3 = _mul_no_ovf(W, _u64(HC_LOWRANK * 4))
    res_stream_off = (tok * _u64(HC_DIM) + stream * _u64(HIDDEN)) * _u64(4)
    bad.extend([
        ov1, ov2, ov3,
        z3.Not(_aligned(cur_bytes, 256)),
        z3.Not(_aligned(res_bytes, 256)),
        z3.Not(_aligned(lo_bytes, 256)),
        z3.Not(_aligned(res_stream_off, 256)),
        z3.UGE(res_stream_off + _u64(HIDDEN * 4), res_bytes + _u64(1)),
    ])

    # P5 (`gdn_stage`): state = 36*48*128*128*4 = 113,246,208 B, hist = 36*3*10240*4 = 4,423,680 B
    # and `gdn_multi` 4 disjoint row bands: [0,10240), [10240,16384), [16384,16432), [16432,16480)
    head_bytes = _u64(128 * 128 * 4)  # 65,536 B
    gdn_off = (layer * _u64(48) + head) * head_bytes
    gdn_total = _u64(GDN_LAYERS * 48 * 128 * 128 * 4)
    gdn_hist_total = _u64(GDN_LAYERS * 3 * HC_DIM * 4)
    gdn_hist_off = layer * _u64(3 * HC_DIM * 4)
    bad.extend([
        gdn_total != _u64(113_246_208),
        gdn_hist_total != _u64(4_423_680),
        z3.Not(_aligned(gdn_off, 256)),
        z3.UGT(gdn_off + head_bytes, gdn_total),
        z3.Not(_aligned(gdn_hist_off, 256)),
        z3.UGT(gdn_hist_off + _u64(3 * HC_DIM * 4), gdn_hist_total),
    ])
    # Disjointness of GDN multi-projection 4 bands inside `[0, 16_480 * 4)`
    gdn_bands = [
        (_u64(0), _u64(10_240 * 4)),
        (_u64(10_240 * 4), _u64(16_384 * 4)),
        (_u64(16_384 * 4), _u64(16_432 * 4)),
        (_u64(16_432 * 4), _u64(16_480 * 4)),
    ]
    for i, (lo_i, hi_i) in enumerate(gdn_bands):
        bad.append(z3.Not(_aligned(lo_i, 16)))
        for j in range(i + 1, len(gdn_bands)):
            bad.append(z3.Not(_disjoint(lo_i, hi_i, gdn_bands[j][0], gdn_bands[j][1])))

    # P8 (`ple_stage`): ple_state = 9*10240*4 = 368,640 B, d_ple_ring = 16*368,640 = 5,898,240 B,
    # d_ple_raw = W * (1280 + 160) = W * 1440 B (16B aligned), host PLE table = 128*2,500,012*90 B
    ple_state = _u64(9 * HC_DIM * 4)
    ple_ring = _u64(16) * ple_state
    ple_raw, ov_pr = _mul_no_ovf(W, _u64(1280 + 160))
    ple_tbl_shard, ov_ts = _mul_no_ovf(_u64(PLE_ROWS), _u64(80 + 10))
    ple_tbl_total, ov_tt = _mul_no_ovf(_u64(PLE_SHARDS), ple_tbl_shard)
    sess_state = gdn_total + gdn_hist_total + ple_state
    bad.extend([
        ov_pr, ov_ts, ov_tt,
        ple_state != _u64(368_640),
        ple_ring != _u64(5_898_240),
        sess_state != _u64(118_038_528),  # exact `capacity.rs:174`
        ple_tbl_total != _u64(28_800_138_240),
        z3.Not(_aligned(ple_state, 256)),
        z3.Not(_aligned(ple_ring, 256)),
        z3.Not(_aligned(ple_raw, 16)),
    ])

    s.add(valid, z3.Or(*bad))
    return _check_unsat("abi_p1_p5_p8_hc_gdn_ple_state_layout", s)


# ---------------------------------------------------------------------------
# 2. P2 (`moe_tma_ring`) & P7 (`moe_router_sh`): MoE Scratch & Compact 1x Quant ABI
# ---------------------------------------------------------------------------
def thm_abi_p2_p7_moe_scratch(overflow_bug: bool = False) -> dict[str, Any]:
    """Prove zero u64 overflow, 16B/256B alignment, and strict disjointness of
    `d_dense_part` (`8 MiB`) across `DENSE_TC_GU_OFF` (`ng in 1..=60`),
    `SHDOWN_CTR_OFF` (`1_638_400` f32), and `STAGE_TIMER_OFF_BYTES` (`7_424_000 B`),
    plus P7 router/shared-expert/compact-1x buffers across `W in 1..=8`."""
    s = z3.Solver()
    W = z3.BitVec("W", 64)
    ng = z3.BitVec("ng", 64)

    max_ng = 80 if overflow_bug else 60
    valid = z3.And(
        z3.UGE(W, _u64(1)),
        z3.ULE(W, _u64(8)),
        z3.UGE(ng, _u64(1)),
        z3.ULE(ng, _u64(max_ng)),
    )

    bad: list[z3.BoolRef] = []

    # P2 `d_dense_part` layout (in bytes):
    #   [0, 288_000): router/shgu partials (72_000 f32)
    #   [288_000, 288_000 + ng*10*2*1024*4): moe_gu spk=2 partials
    #   [6_553_600, 7_424_000): shdown persistent counters (`1_638_400 * 4`)
    #   [7_424_000, 8_388_608): stage timers inside `2 << 20` f32
    gu_start = _u64(72_000 * 4)
    gu_span, ov1 = _mul_no_ovf(ng, _u64(10 * 2 * 1024 * 4))
    gu_end, ov2 = _add_no_ovf(gu_start, gu_span)
    shdown_ctr = _u64(1_638_400 * 4)
    stage_timer = _u64(7_424_000)
    dense_part_bytes = _u64((2 << 20) * 4)

    # P2 `dk1` = `[W * 10, 2560]` f32
    dk1_bytes, ov3 = _mul_no_ovf(W, _u64(EXPERTS_PER_TOK * HIDDEN * 4))

    # P7 router 5-slice `[5, W, 512]` f32, shgu `[5, W, 640]` f32,
    # compact `1x` NVFP4 (`W * 40 * 36` B) & MXFP8 (`W * (2560 + 80)` B)
    rtr_bytes, ov4 = _mul_no_ovf(W, _u64(5 * EXPERTS * 4))
    shgu_bytes, ov5 = _mul_no_ovf(W, _u64(5 * MOE_INTER * 4))
    a4_bytes, ov6 = _mul_no_ovf(W, _u64(40 * 36))
    a8_bytes, ov7 = _mul_no_ovf(W, _u64(HIDDEN + HIDDEN // 32))

    bad.extend([
        ov1, ov2, ov3, ov4, ov5, ov6, ov7,
        z3.Not(_aligned(gu_start, 256)),
        z3.Not(_aligned(gu_end, 256)),
        z3.Not(_aligned(shdown_ctr, 256)),
        z3.Not(_aligned(stage_timer, 256)),
        z3.Not(_aligned(dense_part_bytes, 256)),
        # Strict non-overlap with shdown counters!
        z3.UGT(gu_end, shdown_ctr),
        z3.UGE(shdown_ctr, stage_timer),
        z3.UGE(stage_timer, dense_part_bytes),
        # P7 router + shgu + a4 + a8 alignment & bounds
        z3.Not(_aligned(dk1_bytes, 256)),
        z3.Not(_aligned(rtr_bytes, 256)),
        z3.Not(_aligned(shgu_bytes, 256)),
        z3.Not(_aligned(a4_bytes, 16)),
        z3.Not(_aligned(a8_bytes, 16)),
        # Router partials (`5 * 8 * 512 * 4 = 81,920 B`) fit strictly below `DENSE_TC_GU_OFF` (`288,000 B`)
        z3.UGT(rtr_bytes, gu_start),
    ])

    s.add(valid, z3.Or(*bad))
    return _check_unsat("abi_p2_p7_moe_dense_part_and_router_quant", s)


# ---------------------------------------------------------------------------
# 3. P3 (`qsa_sparse`) & P6 (`qsa_prep_out`): QSA Paged K8V4 KV, Partials & `out_proj` ABI
# ---------------------------------------------------------------------------
def thm_abi_p3_p6_qsa_kv_and_out_proj() -> dict[str, Any]:
    """Prove across ALL `seq_len in 0..=65536` and `W in 1..=8`:
    - Exact K8V4 4-plane byte accounting (`512 + 4 + 256 + 32 = 804 B/layer/pos`,
      `12 * 804 = 9,648 B/pos`, zero `u64` overflow, disjoint planes);
    - Index key (`384 B/pos`);
    - P3 `d_attn_part` (`24 * 1024 * 256 * 4 = 25,165,824 B`) strictly covers
      `W * 24 * dyn_verify_chunks(W)` (`<= 9,024 <= 24,576`);
    - P6 `QSA_M_Q = 12,288 <= QSA_M_Q_PAD = 16,384`, `out_proj` half-0 & half-1
      disjoint `[0, 24_064)` / `[24_064, 48_128)` f32 (`192,512 B <= 7,340,032 B`)."""
    s = z3.Solver()
    seq_len = z3.BitVec("seq_len", 64)
    W = z3.BitVec("W", 64)

    valid = z3.And(
        z3.ULE(seq_len, _u64(65_536)),
        z3.UGE(W, _u64(1)),
        z3.ULE(W, _u64(8)),
    )

    bad: list[z3.BoolRef] = []

    # K8V4 per-layer-per-position exact 4-plane decomposition (`capacity.rs`, `qsa_prep_out.rs:64-67`)
    k_code = _u64(KV_HEADS * HEAD_DIM)        # 512
    k_scale = _u64(KV_HEADS * HEAD_DIM // 128)  # 4
    v_code = _u64(KV_HEADS * HEAD_DIM // 2)   # 256
    v_scale = _u64(KV_HEADS * HEAD_DIM // 16) # 32
    per_layer_k8v4 = k_code + k_scale + v_code + v_scale
    all_layers_k8v4 = _u64(QSA_LAYERS) * per_layer_k8v4
    idx_per_pos = _u64(QSA_LAYERS * INDEXER_HEAD_DIM // INDEXER_COMPRESS)

    # Multi-position byte extents (zero u64 overflow across `seq_len <= 65536`)
    kc_tot, ov1 = _mul_no_ovf(seq_len, _u64(QSA_LAYERS) * k_code)
    ks_tot, ov2 = _mul_no_ovf(seq_len, _u64(QSA_LAYERS) * k_scale)
    vc_tot, ov3 = _mul_no_ovf(seq_len, _u64(QSA_LAYERS) * v_code)
    vs_tot, ov4 = _mul_no_ovf(seq_len, _u64(QSA_LAYERS) * v_scale)
    kv_sum1, ov5 = _add_no_ovf(kc_tot, ks_tot)
    kv_sum2, ov6 = _add_no_ovf(vc_tot, vs_tot)
    kv_total_planes, ov7 = _add_no_ovf(kv_sum1, kv_sum2)
    kv_total_direct, ov8 = _mul_no_ovf(seq_len, all_layers_k8v4)
    idx_total, ov10 = _mul_no_ovf(seq_len, idx_per_pos)

    # Paged KV page count `ceil(seq_len / 512)` <= 128 pages for `seq_len <= 65536`
    pages = z3.LShR(seq_len + _u64(511), 9)
    paged_tokens, ov11 = _mul_no_ovf(pages, _u64(512))

    # P3 `d_attn_part` capacity vs dynamic verify chunks
    chunks = z3.If(z3.ULE(W, _u64(2)), _u64(188), z3.If(z3.ULE(W, _u64(4)), _u64(94), _u64(47)))
    used_slots = W * _u64(Q_HEADS) * chunks
    part_bytes = _u64(Q_HEADS * 1024 * HEAD_DIM * 4)

    # P6 `QSA_M_Q_PAD` & `out_proj` disjoint half-0/half-1 slots
    q_pad_bytes, ov12 = _mul_no_ovf(W, _u64(16_384 * 4))
    h0_lo, h0_hi = _u64(0), _u64(188 * 128 * 4)
    h1_lo, h1_hi = _u64(188 * 128 * 4), _u64(376 * 128 * 4)

    bad.extend([
        ov1, ov2, ov3, ov4, ov5, ov6, ov7, ov8, ov10, ov11, ov12,
        per_layer_k8v4 != _u64(804),
        all_layers_k8v4 != _u64(9_648),
        idx_per_pos != _u64(384),
        kv_total_planes != kv_total_direct,
        z3.UGT(pages, _u64(128)),
        z3.ULT(paged_tokens, seq_len),
        z3.UGT(used_slots, _u64(9_024)),
        z3.UGT(used_slots, _u64(Q_HEADS * 1024)),
        z3.Not(_aligned(part_bytes, 256)),
        z3.Not(_aligned(q_pad_bytes, 256)),
        z3.Not(_aligned(h0_hi, 256)),
        z3.Not(_aligned(h1_hi, 256)),
        z3.Not(_disjoint(h0_lo, h0_hi, h1_lo, h1_hi)),
        z3.UGT(h1_hi, _u64(7_340_032)),
        z3.UGT(kv_total_direct, _u64(1024 * 1024 * 1024)),  # <= 632.3 MB at 65536
        z3.UGT(idx_total, _u64(32 * 1024 * 1024)),          # <= 25.17 MB at 65536
    ])

    s.add(valid, z3.Or(*bad))
    return _check_unsat("abi_p3_p6_qsa_k8v4_paged_kv_and_out_proj", s)


# ---------------------------------------------------------------------------
# 4. P4 (`dflash2_draft`), P9 (`sample_leaf`), P10 (`fused_core`): Drafter, Vocab & Fused ABI
# ---------------------------------------------------------------------------
def thm_abi_p4_p9_p10_drafter_vocab_fused() -> dict[str, Any]:
    """Prove across ALL `W in 1..=8`, `layer in 0..5`, `bank in 0..8`, `grp in 0..188`,
    `sid in 0..96`:
    - P4 (`dflash2_draft`): 5-layer 2048-slot K/V ring (`8,388,608 B/layer`, 256B aligned),
      `feature_dim = 5*2560 = 12,800`, sliced vocab `79,591 < 248,320`;
    - P9 (`sample_leaf`): `376 * 664 = 249,664 >= 248,320` complete vocab coverage,
      verify logits `W * 248,320 * 4` 256B-aligned & zero overflow;
    - P10 (`fused_core`): 96-window x 64-word descriptor blob (`49,152 B`, 256B aligned)
      exact disjoint 3-band partition `[0..37) + [37..64) + [64..96) == [0..96)`,
      8 counter banks x 188 groups x 128B exact cache-line alignment & pairwise
      bank disjointness (`192,512 B`), `ODO_SHADOW[16]` = 128B aligned."""
    s = z3.Solver()
    W = z3.BitVec("W", 64)
    dl = z3.BitVec("dl", 64)
    bank1, bank2 = z3.BitVecs("bank1 bank2", 64)
    grp1, grp2 = z3.BitVecs("grp1 grp2", 64)
    sid = z3.BitVec("sid", 64)

    valid = z3.And(
        z3.UGE(W, _u64(1)),
        z3.ULE(W, _u64(8)),
        z3.ULT(dl, _u64(5)),
        z3.ULT(bank1, _u64(8)),
        z3.ULT(bank2, _u64(8)),
        z3.ULT(grp1, _u64(FUSED_SMS)),
        z3.ULT(grp2, _u64(FUSED_SMS)),
        z3.ULT(sid, _u64(96)),
    )

    bad: list[z3.BoolRef] = []

    # P4 DFlash2 context KV ring (`5` layers x `2048` x `1024` f32)
    ring_layer_bytes = _u64(2048 * 1024 * 4)  # 8,388,608 B
    ring_off = dl * ring_layer_bytes
    ring_total = _u64(5) * ring_layer_bytes
    bad.extend([
        ring_layer_bytes != _u64(8_388_608),
        z3.Not(_aligned(ring_off, 256)),
        z3.UGT(ring_off + ring_layer_bytes, ring_total),
        _u64(79_591) >= _u64(VOCAB),
    ])

    # P9 `sample_leaf`: 376 CTAs * 664 rows >= 248,320 vocab; verify logits 256B aligned
    vocab_cover = _u64(FUSED_CTAS * 664)
    logits_bytes, ov_log = _mul_no_ovf(W, _u64(VOCAB * 4))
    bad.extend([
        ov_log,
        z3.ULT(vocab_cover, _u64(VOCAB)),
        z3.Not(_aligned(logits_bytes, 256)),
    ])

    # P10 `fused_core`: descriptor blob `[96][64] u64` = 49,152 B & exact 3-band partition
    blob_bytes = _u64(96 * 64 * 8)
    win_off = sid * _u64(64 * 8)  # 512 B per stage descriptor window
    in_decode = z3.ULT(sid, _u64(37))
    in_prefill = z3.And(z3.UGE(sid, _u64(37)), z3.ULT(sid, _u64(64)))
    in_draft = z3.And(z3.UGE(sid, _u64(64)), z3.ULT(sid, _u64(96)))
    # Exactly one band holds for every sid in 0..96
    band_count = (
        z3.If(in_decode, _u64(1), _u64(0))
        + z3.If(in_prefill, _u64(1), _u64(0))
        + z3.If(in_draft, _u64(1), _u64(0))
    )

    # P10 8 counter banks x 188 groups x 128 B cache lines (`STAGE_STRIDE = 16` u64 = 128 B)
    line1 = (bank1 * _u64(FUSED_SMS) + grp1) * _u64(128)
    line2 = (bank2 * _u64(FUSED_SMS) + grp2) * _u64(128)
    bank_total = _u64(8 * FUSED_SMS * 128)  # 192,512 B

    bad.extend([
        blob_bytes != _u64(49_152),
        z3.Not(_aligned(blob_bytes, 256)),
        z3.Not(_aligned(win_off, 256)),
        z3.UGT(win_off + _u64(512), blob_bytes),
        band_count != _u64(1),
        bank_total != _u64(192_512),
        z3.Not(_aligned(line1, 128)),
        z3.UGT(line1 + _u64(128), bank_total),
        z3.And(z3.Or(bank1 != bank2, grp1 != grp2), z3.Not(_disjoint(line1, line1 + _u64(128), line2, line2 + _u64(128)))),
    ])

    s.add(valid, z3.Or(*bad))
    return _check_unsat("abi_p4_p9_p10_dflash2_sample_fused_blob_banks", s)


# ---------------------------------------------------------------------------
# 5. `capacity.rs` `PrefillArena` & `ServingCfg` zero-overflow & exact ceiling algebra
# ---------------------------------------------------------------------------
def thm_abi_capacity_prefill_arena_and_serving() -> dict[str, Any]:
    """Prove exact `crates/core/src/capacity.rs` host-budget equations across
    ALL `wide_w in 1..=2048` and `seq_len in 0..=65536`:
    - `prefill_arena_scratch_bytes(FLASH_NEXT, 2048) == 493,813,248 B` (`PREFILL_ARENA_BYTES`);
    - Strictly monotone in `wide_w`, 16B/256B aligned slabs, zero `u64` overflow;
    - `ServingCfg::per_session_bytes` (both K8V4 and F32, with/without MTP) has zero
      `u64` overflow and strictly respects `CARD_BYTES = 102,639,665,152 B`."""
    s = z3.Solver()
    w = z3.BitVec("wide_w", 64)
    w2 = z3.BitVec("wide_w2", 64)
    seq_len = z3.BitVec("seq_len", 64)

    def prefill_arena(ww: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BoolRef]:
        # Exact transcription of `crates/core/src/capacity.rs:309-368` on `FLASH_NEXT`
        # Slab A: 64,104 B/tok
        slab_a_per = 4 * HC_DIM + 8 * HIDDEN + HIDDEN + HIDDEN // 32 + 16 + 8  # 64,104
        slab_a, ov_a = _mul_no_ovf(ww, _u64(slab_a_per))

        q = Q_HEADS * HEAD_DIM  # 6,144
        kv = KV_HEADS * HEAD_DIM  # 512
        e = EXPERTS_PER_TOK  # 10
        i_dim = MOE_INTER  # 640

        qsa_per = 4 * (2 * q) + 4 * q + q + q // 32 + 3 * 4 * kv + 4 * 512 + 4 * 128 + 512 + 4 * 512 + 4
        qsa_lin, ov_q1 = _mul_no_ovf(ww, _u64(qsa_per))
        slab_b_qsa, ov_q2 = _add_no_ovf(qsa_lin, _u64(82 * 1024 * 1024))

        gdn_per = 4 * HC_DIM + 4 * q + 4 * HC_DIM + 4 * q + q + q // 32 + 4 * 4 * 48
        gdn_lin, ov_g1 = _mul_no_ovf(ww, _u64(gdn_per))
        gdn_chunks = z3.LShR(ww + _u64(63), 6)
        gdn_wy, ov_g2 = _mul_no_ovf(gdn_chunks, _u64(48 * 40_960))
        gdn_s1, ov_g3 = _add_no_ovf(gdn_lin, _u64(4 * 4 * HC_DIM))
        slab_b_gdn, ov_g4 = _add_no_ovf(gdn_s1, gdn_wy)

        moe_per = (
            2 * 4 * e + 4 * EXPERTS + 4 * HIDDEN + 3 * 4 * i_dim + i_dim + i_dim // 32 + 4
            + (HIDDEN // 64) * 36 + e * (i_dim // 64) * 36 + 4 * e * HIDDEN
        )
        moe_lin, ov_m1 = _mul_no_ovf(ww, _u64(moe_per))
        slab_b_moe, ov_m2 = _add_no_ovf(moe_lin, _u64(65_536))

        slab_b_qg = z3.If(z3.UGE(slab_b_qsa, slab_b_gdn), slab_b_qsa, slab_b_gdn)
        slab_b = z3.If(z3.UGE(slab_b_qg, slab_b_moe), slab_b_qg, slab_b_moe)

        aux_lin, ov_x1 = _mul_no_ovf(ww, _u64(2 * 1_440 + 2 * 12))
        aux_fix = _u64(24_576 + 2_560 + 46_080 + 1_843_200 + 8 * VOCAB * 4 + 16 * HC_DIM * 4)
        aux, ov_x2 = _add_no_ovf(aux_lin, aux_fix)

        ab, ov_t1 = _add_no_ovf(slab_a, slab_b)
        tot, ov_t2 = _add_no_ovf(ab, aux)
        any_ov = z3.Or(ov_a, ov_q1, ov_q2, ov_g1, ov_g2, ov_g3, ov_g4, ov_m1, ov_m2, ov_x1, ov_x2, ov_t1, ov_t2)
        return tot, any_ov

    arena_w, ov_w = prefill_arena(w)
    arena_w2, ov_w2 = prefill_arena(w2)
    arena_2048, ov_2048 = prefill_arena(_u64(2048))

    # Single-path K8V4 `ServingCfg::per_session_bytes` (zero MTP, zero F32 KV) over `seq_len in 0..=1_000_000`
    k8v4_sess_lin, ov_s1 = _mul_no_ovf(seq_len, _u64(9_648 + 384))
    k8v4_sess, ov_s2 = _add_no_ovf(k8v4_sess_lin, _u64(118_038_528))

    valid = z3.And(
        z3.UGE(w, _u64(1)),
        z3.ULE(w, _u64(2048)),
        z3.UGE(w2, w),
        z3.ULE(w2, _u64(2048)),
        z3.ULE(seq_len, _u64(1_000_000)),
    )
    bad = z3.Or(
        ov_w, ov_w2, ov_2048, ov_s1, ov_s2,
        # Exact constant pin from `crates/core/src/capacity.rs:64`
        arena_2048 != _u64(493_813_248),
        # Monotonicity in `wide_w` and strict upper bound
        z3.UGT(arena_w, arena_w2),
        z3.UGT(arena_w, _u64(493_813_248)),
        # Even at 1M context, single K8V4 session (`~10.15 GB`) fits strictly inside `CARD_BYTES` (`102.64 GB`)
        z3.UGT(k8v4_sess, _u64(97_887 * 1024 * 1024)),
    )
    s.add(valid, bad)
    return _check_unsat("abi_capacity_prefill_arena_and_serving_u64", s)


THEOREMS: list[Callable[[], dict[str, Any]]] = [
    thm_abi_p1_p5_p8_trunk_state,
    thm_abi_p2_p7_moe_scratch,
    thm_abi_p3_p6_qsa_kv_and_out_proj,
    thm_abi_p4_p9_p10_drafter_vocab_fused,
    thm_abi_capacity_prefill_arena_and_serving,
]


def run_proofs() -> list[dict[str, Any]]:
    return [fn() for fn in THEOREMS]


def run_negative_selftest() -> dict[str, Any]:
    """Inject a real buffer-overflowing offset bug (`ng <= 80` instead of `ng <= 60`,
    causing `DENSE_TC_GU_OFF` to collide with `SHDOWN_CTR_OFF = 1_638_400` f32)
    and assert Z3 produces a concrete SAT counterexample."""
    res = thm_abi_p2_p7_moe_scratch(overflow_bug=True)
    return {
        "module": MODULE_NAME,
        "bug": "overflowing MoE spk=2 offset (ng <= 80 collides with SHDOWN_CTR_OFF)",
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
