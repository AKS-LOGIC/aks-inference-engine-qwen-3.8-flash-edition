#!/usr/bin/env python3
"""Read-only .aksie tensor-inventory census. Parses the JSON metadata at the tail."""
import json
import re
import struct
import sys
from collections import defaultdict

MAGIC = b"AKSIE\x01\x00\x00"

CLASSES = [
    ("experts", re.compile(r"experts|ffn_w[123]|w[123]_expert|moe")),
    ("embed_ple", re.compile(r"embed|ple|ngram|shared_embedding")),
    ("gdn", re.compile(r"linear_attn|gdn|conv1d|dt_proj|A_log|out_proj|in_proj|norm_weight.*ssm|ssm")),
    ("attention", re.compile(r"q_proj|k_proj|v_proj|o_proj|qkv|attn|q_a_proj|kv_a_proj")),
    ("mlp_dense", re.compile(r"mlp\.(gate|up|down)|shared_expert")),
    ("lm_head", re.compile(r"lm_head")),
    ("mtp", re.compile(r"^mtp[._]|mtp\.|draft")),
    ("norm", re.compile(r"norm|ln_")),
]


def classify(name):
    for label, rx in CLASSES:
        if rx.search(name):
            return label
    return "other"


def main(path):
    with open(path, "rb") as f:
        head = f.read(24)
        assert head[:8] == MAGIC, f"bad magic {head[:8]!r}"
        meta_off, meta_len = struct.unpack("<QQ", head[8:24])
        f.seek(0, 2)
        end = f.tell()
        print(f"== {path}")
        print(f"file {end:,} B  meta_offset {meta_off:,}  meta_len {meta_len:,}  "
              f"tail_ok {meta_off + meta_len == end}")
        f.seek(meta_off)
        blob = f.read(meta_len)
    md = json.loads(blob)
    print(f"model_name={md.get('model_name')} arch={md.get('arch')}")
    for k in ("hidden_size", "num_layers", "num_experts", "num_experts_per_tok", "vocab_size"):
        print(f"  {k}={md.get(k)}")
    tensors = md.get("tensors") or {}
    print(f"tensors={len(tensors):,}")

    by_dtype = defaultdict(lambda: [0, 0])
    by_class = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for name, desc in tensors.items():
        dt = str(desc.get("dtype"))
        sz = int(desc.get("size", 0))
        by_dtype[dt][0] += 1
        by_dtype[dt][1] += sz
        c = classify(name)
        by_class[c][dt][0] += 1
        by_class[c][dt][1] += sz

    print("\n-- dtype census --")
    for dt, (n, b) in sorted(by_dtype.items(), key=lambda kv: -kv[1][1]):
        print(f"{dt:<24} n={n:<8,} bytes={b:>18,}  {b/1e9:8.3f} GB")

    print("\n-- class x dtype --")
    order = [c for c, _ in CLASSES] + ["other"]
    for c in sorted(by_class, key=lambda x: order.index(x) if x in order else 99):
        tot = sum(v[1] for v in by_class[c].values())
        parts = " ".join(
            f"{dt}={by_class[c][dt][1]/1e9:.3f}GB/{by_class[c][dt][0]}t"
            for dt in sorted(by_class[c], key=lambda d: -by_class[c][d][1])
        )
        print(f"{c:<11} {tot/1e9:8.3f} GB  {parts}")

    print("\n-- head/embed/ple detail --")
    for pat in ("lm_head", "embed_tokens", "ngram", "ple"):
        rx = re.compile(pat)
        rows = [(n, d) for n, d in tensors.items() if rx.search(n)]
        rows = sorted(rows, key=lambda kv: -int(kv[1].get("size", 0)))[:6]
        for n, d in rows:
            print(f"  {n} dtype={d.get('dtype')} shape={d.get('shape')} size={int(d.get('size',0)):,}")
        if not rows:
            print(f"  (no tensor matching {pat!r})")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print()
