#!/usr/bin/env python3
"""Read-only constraint-1 audit: base safetensors vs served .aksie, per tensor.

Base is opened header-only (no tensor bodies). Container metadata is the JSON at
the tail. Nothing here writes to either tree.
"""
import argparse
import json
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

_WEIGHTS = Path(os.environ.get("AKS_MODEL_WEIGHTS_DIR", Path.home() / "model-weights"))
DEFAULT_BASE = str(_WEIGHTS / "AKS-inference-engine/DevelopingDad-NVFP4-Abliterated")
DEFAULT_CONT = str(_WEIGHTS / "DevelopingDad-plan11-pristine.aksie")
DEFAULT_DRAFTER_BASE = str(_WEIGHTS / "AKS-inference-engine/Qwen3.8-Flash-Next-DFlash2")
MAGIC = b"AKSIE\x01\x00\x00"
SCALE_RX = re.compile(r"scale|weight_scale_2|exceptions|A_log|dt_bias|_bias$|_inv_freq")
# The container stores the routed experts pre-tiled under renamed keys, so a plain
# name join silently skips 147,651 tensors. These aliases close that blind spot.
ALIASES = ((".weight", ".weight_tiled"), (".weight_scale", ".scale_tiled"))


def prod(xs):
    n = 1
    for x in xs:
        n *= int(x)
    return n


def read_safetensors_headers(path: Path):
    inv = {}
    if path.is_file():
        shards = [path]
    else:
        shards = sorted(path.rglob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found under {path}")
    for sp in shards:
        with open(sp, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        for name, m in hdr.items():
            if name == "__metadata__":
                continue
            dtype = m["dtype"]
            shape = m.get("shape", [])
            lo, hi = m["data_offsets"]
            inv[name] = (dtype, tuple(shape), int(hi - lo), sp.name)
    return inv, len(shards)


def read_aksie_headers(path: Path):
    with open(path, "rb") as f:
        head = f.read(24)
        assert head[:8] == MAGIC, f"Invalid AKSIE magic in {path}"
        off, ln = struct.unpack("<QQ", head[8:24])
        f.seek(off)
        md = json.loads(f.read(ln))
    return {n: (str(d["dtype"]), tuple(d["shape"]), int(d["size"])) for n, d in md["tensors"].items()}


def read_drafter_served(path: Path):
    if path.is_dir():
        st = path / "model.safetensors"
        inv, _ = read_safetensors_headers(st if st.is_file() else path)
        return {n: (d, s, b) for n, (d, s, b, _) in inv.items()}
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic == MAGIC:
        return read_aksie_headers(path)
    inv, _ = read_safetensors_headers(path)
    return {n: (d, s, b) for n, (d, s, b, _) in inv.items()}


def role(name):
    r = re.sub(r"\.\d+\.", ".N.", name)
    return re.sub(r"^model\.language_model\.layers\.N\.", "L.", r)


def audit_drafter(drafter_base_path: Path, drafter_served_path: Path):
    dbase, _ = read_safetensors_headers(
        drafter_base_path / "model.safetensors"
        if drafter_base_path.is_dir() and (drafter_base_path / "model.safetensors").is_file()
        else drafter_base_path
    )
    dserved = read_drafter_served(drafter_served_path)

    n_viol = 0
    tot_b = 0
    tot_c = 0
    bf16_ok = 0
    ok_bytes = 0
    deeper = defaultdict(lambda: [0, 0, 0, []])

    for name in sorted(dbase):
        bd, bs, bb, _ = dbase[name]
        if name not in dserved:
            n_viol += 1
            tot_b += bb
            e = deeper[f"{bd} -> MISSING"]
            e[0] += 1
            e[1] += bb
            if len(e[3]) < 4:
                e[3].append(name)
            continue
        sd, ss, sb = dserved[name]
        if sd != "BF16" or sd != bd or sb < bb or ss != bs:
            n_viol += 1
            tot_b += bb
            tot_c += sb
            key = f"{bd}[{','.join(map(str, bs))}] -> {sd}[{','.join(map(str, ss))}] ({bb}->{sb} B)"
            e = deeper[key]
            e[0] += 1
            e[1] += bb
            e[2] += sb
            if len(e[3]) < 4:
                e[3].append(name)
        else:
            bf16_ok += 1
            ok_bytes += bb

    print("\n=== DRAFTER CONSTRAINT-1 AUDIT (header-only BF16 check) ===")
    print(f"drafter_base={drafter_base_path} ({len(dbase):,} tensors)  "
          f"drafter_served={drafter_served_path} ({len(dserved):,} tensors)")
    if n_viol:
        for key, (nn, bb, cb, samples) in sorted(deeper.items(), key=lambda kv: -(kv[1][1] - kv[1][2])):
            print(f"n={nn:<6} {bb/1e9:8.3f} -> {cb/1e9:8.3f} GB  {key}")
            for s in samples:
                print(f"      e.g. {s}")
        print(f"DRAFTER_CONSTRAINT1 VERDICT: FAIL {n_viol} tensors quantized beyond base, "
              f"{max(0, tot_b - tot_c)/1e6:.3f} MB below base bytes")
    else:
        print(f"DRAFTER_CONSTRAINT1 VERDICT: PASS {len(dbase)} tensors compared, "
              f"{bf16_ok} BF16, {ok_bytes} B, none below base bytes")
    return len(dbase), n_viol, tot_b, tot_c


def main():
    parser = argparse.ArgumentParser(description="Read-only constraint-1 audit: base safetensors vs served .aksie / drafter.")
    parser.add_argument("base", nargs="?", default=DEFAULT_BASE, help="Base safetensors directory")
    parser.add_argument("cont", nargs="?", default=DEFAULT_CONT, help="Served base .aksie container")
    parser.add_argument("--drafter-base", default=DEFAULT_DRAFTER_BASE, help="Upstream native BF16 drafter checkpoint")
    parser.add_argument("--drafter-served", default=None, help="Served drafter checkpoint (.safetensors or .aksie)")
    args = parser.parse_args()

    base_path = Path(args.base)
    cont_path = Path(args.cont)
    base, nshards = read_safetensors_headers(base_path)
    cont = read_aksie_headers(cont_path)
    print(f"base shards={nshards} tensors={len(base):,}   container tensors={len(cont):,}")
    common = sorted(set(base) & set(cont))
    only_base = sorted(set(base) - set(cont))
    only_cont = sorted(set(cont) - set(base))
    pairs = [(n, n) for n in common]
    aliased_base = set()
    alias_cont = set()
    for bn in only_base:
        for bsuffix, csuffix in ALIASES:
            if not bn.endswith(bsuffix):
                continue
            cn = bn[: -len(bsuffix)] + csuffix
            if cn in cont and cn not in alias_cont:
                aliased_base.add(bn)
                alias_cont.add(cn)
                pairs.append((bn, cn))
            break
    only_base = [n for n in only_base if n not in aliased_base]
    only_cont = [n for n in only_cont if n not in alias_cont]
    print(f"matched={len(common):,}  aliased={len(pairs) - len(common):,}  "
          f"only_base={len(only_base):,}  only_cont={len(only_cont):,}")

    deeper = defaultdict(lambda: [0, 0, 0, []])
    expanded = defaultdict(lambda: [0, 0, 0])
    same = [0, 0]
    retiled = [0, 0]
    for n, cn in pairs:
        bd, bs, bb, _ = base[n]
        cd, cs, cb = cont[cn]
        if cb == bb and bd == cd and bs == cs:
            same[0] += 1
            same[1] += bb
            continue
        if cb == bb:
            retiled[0] += 1
            retiled[1] += bb
            continue
        if cn != n:
            key = f"[retile] {bd} -> {cd}"
        else:
            key = f"{bd}[{','.join(map(str, bs))}] -> {cd}[{','.join(map(str, cs))}]" if bd != cd or bs != cs else f"{bd} bytes {bb}->{cb}"
        if cb < bb:
            e = deeper[key]
            e[0] += 1
            e[1] += bb
            e[2] += cb
            if len(e[3]) < 4:
                e[3].append(n)
        else:
            e = expanded[key]
            e[0] += 1
            e[1] += bb
            e[2] += cb

    def gb(x):
        return x / 1e9

    print("\n=== IDENTICAL dtype+shape+bytes (compliant) ===")
    print(f"n={same[0]:,}  bytes={gb(same[1]):.3f} GB")
    print(f"n={retiled[0]:,}  bytes={gb(retiled[1]):.3f} GB  RETILED/RELABELLED, byte count preserved")

    print("\n=== DEEPER THAN BASE (constraint-1 violations) ===")
    tot_b = tot_c = 0
    n_viol = 0
    for key, (nn, bb, cb, samples) in sorted(deeper.items(), key=lambda kv: -(kv[1][1] - kv[1][2])):
        tot_b += bb
        tot_c += cb
        n_viol += nn
        print(f"n={nn:<6} {gb(bb):8.3f} -> {gb(cb):8.3f} GB  ({100.0*cb/max(bb,1):5.1f}% of base)  {key}")
        for s in samples:
            print(f"      e.g. {s}")
    print(f"TOTAL deeper: {gb(tot_b):.3f} -> {gb(tot_c):.3f} GB  ({'-'}{gb(tot_b-tot_c):.3f} GB)")

    print("\n=== LARGER THAN BASE (padding / re-tiling / unroll) ===")
    for key, (nn, bb, cb) in sorted(expanded.items(), key=lambda kv: -(kv[1][2] - kv[1][1]))[:14]:
        print(f"n={nn:<6} {gb(bb):8.3f} -> {gb(cb):8.3f} GB  ({100.0*cb/max(bb,1):6.1f}% of base)  {key}")

    print("\n=== role histogram of the violating tensors ===")
    rh = defaultdict(int)
    for n, cn in pairs:
        bd, bs, bb, _ = base[n]
        cd, cs, cb = cont[cn]
        if cb < bb:
            rh[role(n)] += 1
    for r, c in sorted(rh.items(), key=lambda kv: -kv[1])[:20]:
        print(f"{c:>7,}  {r}")

    csf = [n for n in only_base if "csf_" in n]
    if csf:
        print(f"\nNOTE: {len(csf):,} base CSF scale-record tensors have no container counterpart "
              f"(the container carries dense scale_tiled instead): {gb(sum(base[n][2] for n in csf)):.3f} GB "
              f"of records vs {gb(sum(cont[n][2] for n in only_cont if n.endswith('scale_tiled'))):.3f} GB "
              f"of tiled scales. Byte expansion is NOT value equality: the round trip needs an "
              f"element-wise check.")

    print("\n=== sample unmatched names ===")
    for label, lst in (("only_base", only_base), ("only_cont", only_cont)):
        print(f"-- {label} ({len(lst):,}) --")
        for n in lst[:12]:
            print("   ", n)

    drafter_compared = 0
    if args.drafter_served:
        d_cnt, d_viol, d_tot_b, d_tot_c = audit_drafter(
            Path(args.drafter_base), Path(args.drafter_served)
        )
        drafter_compared += d_cnt
        n_viol += d_viol
        tot_b += d_tot_b
        tot_c += d_tot_c

    print()
    if n_viol:
        print(f"CONSTRAINT1 VERDICT: FAIL {n_viol} tensors quantized beyond base, "
              f"{gb(max(0, tot_b - tot_c)):.3f} GB below base bytes")
        return 1
    print(f"CONSTRAINT1 VERDICT: PASS {len(pairs) + drafter_compared:,} tensors compared, none below base bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
