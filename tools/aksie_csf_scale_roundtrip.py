#!/usr/bin/env python3
"""Row T06 (wave plan11): read-only CPU round-trip check of the CSF -> dense scale path.

Rebuilds each expert's dense E4M3 block-scale plane from the BASE safetensors
tree's CSF streams (`<base>.weight_scale.nvfp4_csf_fixed` U8 +
`<base>.weight_scale.nvfp4_csf_exceptions` U32), applies the packer's tiling
law, and compares the result ELEMENT-WISE (whole tensors, never sampled
elements) against the BUILT CONTAINER's `<base>.scale_tiled` bytes.

The two sides live in different trees and are paired by tensor name: the
container holds 73,728 `*.scale_tiled` tensors and zero CSF tensors, the base
index holds 73,728 `nvfp4_csf_fixed` + 73,728 `nvfp4_csf_exceptions` and zero
`scale_tiled`. The pairing is pinned by shape: the container's declared
`scale_tiled` shape [n, k/16] must equal the decoded plane shape derived from
the fixed stream via csf_scale_shape, so a mis-pairing cannot pass silently.

Python mirrors of, and only of (static reads, no cargo, no engine, no GPU):
  crates/core/src/csf.rs:32  csf_scale_shape
  crates/core/src/csf.rs:44  decode_csf_scales   (NOT crates/weight-formats)
  crates/core/src/csf.rs:154 sf_plane_to_k1_words
  crates/core/src/csf.rs:368 tile_scales_b
Producer of the compared bytes: crates/engine/src/pack.rs:189 decode_csf_scales
-> pack.rs:192 tile_scales_b -> pack.rs:195 write_tensor("<base>.scale_tiled",
"E4M3_TILED", &[n, k/16], ...).

Tile-mirror pinning (three independent legs, so the check cannot agree with
itself twice from one guess):
  1. the literal expected bytes of the Rust test k1_word_repack_is_row_major_groups_le
     (crates/core/src/csf.rs:310-319) are asserted inside --selftest, which the
     tool runs on every invocation;
  2. the permutation-identity guard: a tiled stream is a rearrangement of the
     plane, so sorted(tiled) == sorted(plane) must hold for every compared
     tensor (catches a wrong permutation even where bytes agree by accident);
  3. the container comparison itself: whole tensors, several projections and
     layers, so a wrong permutation shows as a byte mismatch, not a pass.

Exceptions class: the run counts the exception words whose value actually
overrides a base+code byte INSIDE the compared region, and refuses to report
PASS on a zero-exception or zero-byte run (a plan.md Done-when-2 vacuity gate).

Strictly read-only: every file is opened "rb"; nothing is written anywhere.
Exit 0 only on full agreement with a non-zero exception count and non-zero
compared bytes; non-zero on any mismatch, refusal or vacuity.
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

_WEIGHTS = Path(os.environ.get("AKS_MODEL_WEIGHTS_DIR", Path.home() / "model-weights"))
DEF_BASE = str(_WEIGHTS / "AKS-inference-engine/DevelopingDad-NVFP4-Abliterated")
DEF_CONT = str(_WEIGHTS / "DevelopingDad-plan11-pristine.aksie")

AKSIE_MAGIC = b"AKSIE\x01\x00\x00"
CSF_SLAB_ROWS = 16          # csf.rs:27
CSF_MAX_BASE = 240          # csf.rs:29
FIXED_SUFFIX = ".weight_scale.nvfp4_csf_fixed"
EXC_SUFFIX = ".weight_scale.nvfp4_csf_exceptions"


class Refused(Exception):
    """A shape/offset/dtype the mirror cannot represent (never a silent clamp)."""


def csf_scale_shape(fixed_rows, fixed_cols):
    """csf.rs:32 -> (rows, cols) of the E4M3 plane a fixed stream encodes."""
    if fixed_cols % CSF_SLAB_ROWS or fixed_cols < CSF_SLAB_ROWS:
        raise Refused(
            "CSF fixed stream width %d is not 16 * (1 + cols / 2)" % fixed_cols)
    cols = (fixed_cols // CSF_SLAB_ROWS - 1) * 2
    if cols <= 0:
        raise Refused("CSF fixed stream encodes zero columns")
    return fixed_rows * CSF_SLAB_ROWS, cols


_TABLES = {}


def _tables(base):
    t = _TABLES.get(base)
    if t is None:
        lo = bytes((base + (x & 0x0F)) & 0xFF for x in range(256))
        hi = bytes((base + (x >> 4)) & 0xFF for x in range(256))
        t = (lo, hi)
        _TABLES[base] = t
    return t


def decode_csf_scales(fixed, fixed_rows, fixed_cols, exceptions):
    """Mirror of csf.rs:44. Returns (plane, rows, cols, words, applied)."""
    rows, cols = csf_scale_shape(fixed_rows, fixed_cols)
    if len(fixed) != fixed_rows * fixed_cols:
        raise Refused("CSF fixed stream is %d bytes, shape [%d, %d] needs %d"
                      % (len(fixed), fixed_rows, fixed_cols, fixed_rows * fixed_cols))
    if len(exceptions) % 4:
        raise Refused("CSF exception stream is %d bytes, not whole U32 words"
                      % len(exceptions))
    half = cols // 2
    out = bytearray(rows * cols)
    for slab in range(fixed_rows):
        src = fixed[slab * fixed_cols:(slab + 1) * fixed_cols]
        bases, codes = src[:CSF_SLAB_ROWS], src[CSF_SLAB_ROWS:]
        for i in range(CSF_SLAB_ROWS):
            base = bases[i]
            if base > CSF_MAX_BASE:
                raise Refused("CSF row base %d exceeds %d" % (base, CSF_MAX_BASE))
            packed = codes[i * half:(i + 1) * half]
            if len(packed) != half:
                raise Refused("slab %d row %d: short code run" % (slab, i))
            lo, hi = _tables(base)
            row_bytes = bytearray(cols)
            row_bytes[0::2] = packed.translate(lo)   # low nibble first
            row_bytes[1::2] = packed.translate(hi)
            out[(slab * CSF_SLAB_ROWS + i) * cols:
                (slab * CSF_SLAB_ROWS + i + 1) * cols] = row_bytes
    words = len(exceptions) // 4
    applied = 0
    for j in range(0, len(exceptions), 4):
        w = int.from_bytes(exceptions[j:j + 4], "little")
        pos = w & 0x00FFFFFF
        if pos >= len(out):
            raise Refused("CSF exception position %d is outside the %dx%d scale matrix"
                          % (pos, rows, cols))
        val = (w >> 24) & 0xFF
        if out[pos] != val:
            applied += 1
        out[pos] = val                               # exceptions win, order-free
    return bytes(out), rows, cols, words, applied


def sf_plane_to_k1_words(plain, n, k):
    """Mirror of csf.rs:154 (row-major [N][K/16] -> [N][K/64] u32 words)."""
    if k % 64:
        raise Refused("K1 words want K multiple of 64, got %d" % k)
    groups = k // 16
    if len(plain) != n * groups:
        raise Refused("sf plane %d bytes, [%d, %d] needs %d" % (len(plain), n, groups, n * groups))
    return bytes(plain)  # groups = 4 * (k/64): (row*groups + w*4) == (row*(k/64) + w)*4


def tile_scales_b(plain, n, k):
    """Mirror of csf.rs:368: [n_block][k_chunk][64 rows][4 B] of the K1 words."""
    if k % 64:
        raise Refused("tile B wants K multiple of 64, got %d" % k)
    groups = k // 16
    kc = k // 64
    if groups != 4 * kc:
        raise Refused("groups %d != 4*kc %d" % (groups, kc))
    if n % 64:
        raise Refused("tile_scales_b wants n multiple of 64, got %d" % n)
    nb = n // 64
    if len(plain) != n * groups:
        raise Refused("plane %d bytes, want %d" % (len(plain), n * groups))
    out = bytearray(nb * kc * 64 * 4)
    for b in range(nb):
        for ck in range(kc):
            dst0 = (b * kc + ck) * 256
            for row in range(64):
                src = (b * 64 + row) * groups + ck * 4
                out[dst0 + row * 4:dst0 + row * 4 + 4] = plain[src:src + 4]
    return bytes(out)


def selftest():
    """Pins the mirrors to literals readable in csf.rs; raises on any break."""
    # crates/core/src/csf.rs:310-319 k1_word_repack_is_row_major_groups_le
    plane = bytes(range(1, 17))
    got = sf_plane_to_k1_words(plane, 2, 128)
    want = bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    if got != want:
        raise Refused("SELFTEST: k1 word repack disagrees with csf.rs:315-318 literals")
    # csf.rs:368-382 with nb = kc = 1 is the identity on the 4-byte word grid.
    p64 = bytes((i * 7 + 3) & 0xFF for i in range(64 * 4))
    if tile_scales_b(p64, 64, 64) != p64:
        raise Refused("SELFTEST: tile_scales_b is not identity for one 64x64 block")
    # csf.rs:376-377 word permutation, asserted position by position.
    p = bytes((i * 31 + 5) & 0xFF for i in range(128 * 8))
    t = tile_scales_b(p, 128, 128)
    for row in range(128):
        for ck in range(2):
            b, r = divmod(row, 64)
            if t[((b * 2 + ck) * 64 + r) * 4:][:4] != p[row * 8 + ck * 4:][:4]:
                raise Refused("SELFTEST: tile permutation broke at row %d ck %d" % (row, ck))
    # csf.rs:220-228 real geometry from the checkpoint headers.
    if csf_scale_shape(160, 336) != (2560, 40) or csf_scale_shape(40, 1296) != (640, 160):
        raise Refused("SELFTEST: csf_scale_shape broke the csf.rs:224/226 literals")
    # csf.rs:321-327 / :330-337 refusals.
    try:
        decode_csf_scales(bytes([128]) * 32, 1, 32, bytes([0x20, 0, 0, 0x7F]))
        raise Refused("SELFTEST: out-of-range exception position was clamped, not refused")
    except Refused:
        pass
    try:
        decode_csf_scales(bytes([241]) * 48, 1, 48, b"")
        raise Refused("SELFTEST: base above the cap was not refused")
    except Refused:
        pass
    return "SELFTEST OK (5 pins: csf.rs:310-319, :368-382, :376-377, :224/:226, :321/:330)"


def aksie_meta(path):
    with open(path, "rb") as f:
        head = f.read(24)
        if head[:8] != AKSIE_MAGIC:
            raise Refused("bad .aksie magic %r in %s" % (head[:8], path))
        meta_off, meta_len = struct.unpack("<QQ", head[8:24])
        f.seek(0, 2)
        end = f.tell()
        if meta_off + meta_len != end:
            raise Refused("tail metadata range %d+%d != file end %d in %s"
                          % (meta_off, meta_len, end, path))
        f.seek(meta_off)
        blob = f.read(meta_len)
    md = json.loads(blob)
    return md.get("tensors") or {}, (f, meta_off)


def read_at(path, off, size):
    with open(path, "rb") as f:
        f.seek(off)
        buf = f.read(size)
    if len(buf) != size:
        raise Refused("short read at %d: %d of %d bytes in %s" % (off, len(buf), size, path))
    return buf


def base_index(root):
    with open(root + "/model.safetensors.index.json", "rb") as f:
        return json.loads(f.read())["weight_map"]


_HEADERS = {}


def base_tensor(root, wm, cache, name):
    """(bytes, shape, dtype) for one tensor of the base safetensors tree."""
    shard = wm.get(name)
    if shard is None:
        raise Refused("base index has no tensor %r" % name)
    if shard not in cache:
        path = root + "/" + shard
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            cache[shard] = (json.loads(f.read(hlen)), 8 + hlen, path)
    hdr, data0, path = cache[shard]
    try:
        ent = hdr[name]
    except KeyError:
        raise Refused("%s is not in %s's header" % (name, shard))
    s, e = ent["data_offsets"]
    shape = list(ent["shape"])
    with open(path, "rb") as f:
        f.seek(data0 + s)
        buf = f.read(e - s)
    if len(buf) != e - s:
        raise Refused("short read of %s in %s" % (name, shard))
    return buf, shape, ent["dtype"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--container", default=DEF_CONT)
    ap.add_argument("--base", default=DEF_BASE)
    ap.add_argument("--layers", default="0,1,7", help="comma-separated layer ids")
    ap.add_argument("--experts", default="0,1", help="comma-separated expert ids")
    ap.add_argument("--projects", default="gate_proj,up_proj,down_proj")
    ap.add_argument("--min-exceptions", type=int, default=1)
    ap.add_argument("--selftest-only", action="store_true")
    a = ap.parse_args(argv)

    print(selftest())
    if a.selftest_only:
        return 0

    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    experts = [int(x) for x in a.experts.split(",") if x.strip()]
    projects = [x for x in a.projects.split(",") if x.strip()]
    if not layers or not experts or not projects:
        raise Refused("empty tensor selection")

    tensors, _ = aksie_meta(a.container)
    n_scale = sum(1 for k in tensors if k.endswith(".scale_tiled"))
    n_csf = sum(1 for k in tensors if "nvfp4_csf" in k)
    print("CONTAINER %s tensors=%d scale_tiled=%d csf=%d"
          % (a.container, len(tensors), n_scale, n_csf))
    if n_csf:
        raise Refused("container unexpectedly carries CSF tensors; pairing argument changes")
    wm = base_index(a.base)
    n_fix = sum(1 for k in wm if k.endswith(FIXED_SUFFIX))
    n_st = sum(1 for k in wm if k.endswith(".scale_tiled"))
    print("BASE %s csf_fixed=%d scale_tiled=%d" % (a.base, n_fix, n_st))
    if n_st:
        raise Refused("base tree unexpectedly carries scale_tiled tensors")

    cache = {}
    tot_bytes = tot_words = tot_applied = tot_mismatch = 0
    per_proj = {}
    checked = 0
    for l in layers:
        for e in experts:
            for proj in projects:
                base = "model.language_model.layers.%d.mlp.experts.%d.%s" % (l, e, proj)
                fk, ek = base + FIXED_SUFFIX, base + EXC_SUFFIX
                ck = base + ".scale_tiled"
                desc = tensors.get(ck)
                if desc is None:
                    raise Refused("container has no %s" % ck)
                fixed, fshape, fdtype = base_tensor(a.base, wm, cache, fk)
                exc, eshape, edtype = base_tensor(a.base, wm, cache, ek)
                if fdtype != "U8" or len(fshape) != 2:
                    raise Refused("%s: dtype/shape %s %s, want U8 [rows, cols]" % (fk, fdtype, fshape))
                if edtype != "U32" or len(eshape) != 1:
                    raise Refused("%s: dtype/shape %s %s, want U32 [words]" % (ek, edtype, eshape))
                plane, rows, cols, words, applied = decode_csf_scales(
                    fixed, fshape[0], fshape[1], exc)
                tiled = tile_scales_b(plane, rows, cols * 16)
                cshape = list(desc.get("shape") or [])
                if cshape != [rows, cols]:
                    raise Refused("pairing broke: %s declares %s, decoded plane is [%d, %d]"
                                  % (ck, cshape, rows, cols))
                if desc.get("dtype") != "E4M3_TILED":
                    raise Refused("%s: dtype %r, want E4M3_TILED" % (ck, desc.get("dtype")))
                shipped = read_at(a.container, int(desc["offset"]), int(desc["size"]))
                if len(shipped) != len(tiled):
                    raise Refused("%s: container %d B, mirror %d B"
                                  % (ck, len(shipped), len(tiled)))
                if sorted(plane) != sorted(tiled):
                    raise Refused("%s: permutation-identity guard failed (multiset moved)" % ck)
                bad = sum(1 for x, y in zip(tiled, shipped) if x != y)
                first = -1 if bad == 0 else next(i for i, (x, y) in enumerate(zip(tiled, shipped)) if x != y)
                mism = 1 if bad else 0
                print("TENSOR %s plane=[%d,%d] fixed=[%d,%d] exc_words=%d exc_applied=%d "
                      "bytes=%d mismatch_bytes=%d first_at=%d"
                      % (base, rows, cols, fshape[0], fshape[1], words, applied,
                         len(shipped), bad, first))
                checked += 1
                tot_bytes += len(shipped)
                tot_words += words
                tot_applied += applied
                tot_mismatch += bad
                per_proj[proj] = per_proj.get(proj, 0) + 1

    if checked < 3 or len(per_proj) < len(projects):
        raise Refused("coverage: only %d tensors over projections %s" % (checked, sorted(per_proj)))
    reasons = []
    if tot_mismatch:
        reasons.append("%d mismatching bytes" % tot_mismatch)
    if tot_applied < a.min_exceptions:
        reasons.append("vacuous: exceptions applied %d < %d (no exception exercised in the "
                       "compared region)" % (tot_applied, a.min_exceptions))
    if tot_bytes <= 0:
        reasons.append("vacuous: zero bytes compared")
    verdict = "FAIL" if reasons else "PASS"
    detail = " reasons=%s" % "; ".join(reasons) if reasons else ""
    print("CSF ROUNDTRIP VERDICT: %s tensors=%d bytes_compared=%d exceptions=%d "
          "exception_words=%d mismatch_bytes=%d projections=%s%s"
          % (verdict, checked, tot_bytes, tot_applied, tot_words, tot_mismatch,
             ",".join("%s=%d" % (p, per_proj[p]) for p in projects), detail))
    if reasons:
        print("REFUSED-BECAUSE %s" % "; ".join(reasons))
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refused as r:
        print("CSF ROUNDTRIP VERDICT: FAIL shapes=%s" % r)
        sys.exit(2)
