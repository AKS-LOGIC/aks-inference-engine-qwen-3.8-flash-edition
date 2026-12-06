#!/usr/bin/env python3
"""Verify 1:1 symbol parity for the lean fused-only Blackwell sm_120a PTX.

Enforces the single-path Wave-8 invariant:
  1. `crates/kernels/ptx/rustgpu_sm120a.ptx` exports EXACTLY the 10 canonical
     fused megakernel entries (`CANONICAL_FUSED_ENTRIES`) — zero retired eager,
     DSPINE, MTP, PDL, MoE-union, or `*_barrier` entries.
  2. Every `load_function(...)` across the active serving crates
     (`crates/{core,kernels,engine,cli}/src`) resolves to a symbol in
     `CANONICAL_FUSED_ENTRIES` present in the PTX, with zero `.ok()` fallback
     kernel loads under `--strict`.
  3. Zero `.maxnreg` directives and zero `.local` / `st.local` / `ld.local`
     spill traffic in the PTX.
  4. Zero exemptions (`EXEMPT_CEILING = 0`) and zero unreachable PTX entries
     under `--dead` / `--strict`.
"""
import os
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
ptx = Path(os.environ.get("AKS_PTX_PATH") or (root / "crates/kernels/ptx/rustgpu_sm120a.ptx"))
if not ptx.exists():
    sys.exit(f"missing PTX: {ptx}")

strict = "--strict" in sys.argv
check_dead = "--dead" in sys.argv or strict
text = ptx.read_text(errors="ignore")

# ---------------------------------------------------------------------------
# Canonical lean fused-only PTX entry set (Wave-8 single-path lock).
# Zero exemptions and zero retired-dead entries are permitted.
# ---------------------------------------------------------------------------
CANONICAL_FUSED_ENTRIES = {
    "fused_decode",
    "fused_compose",
    "fused_prefill",
    "fused_mixed",
    "fused_verify",
    "fused_spec_round",
    "fused_batch_decode",
    "fused_draft",
    "fused_draft_ctx",
    "fused_step_advance",
}

EXEMPT_CEILING = 0
EXEMPTIONS = []
RETIRED_DEAD_CEILING = 0
RETIRED_DEAD = []

ACTIVE_CRATE_SRC_DIRS = [
    root / "crates" / "core" / "src",
    root / "crates" / "kernels" / "src",
    root / "crates" / "engine" / "src",
    root / "crates" / "cli" / "src",
]


def strip_line_comments(body: str) -> str:
    """Drop whole-line // comments so doc comments are not counted as live calls."""
    return "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("//"))


CONST_STR_RE = re.compile(
    r'\b(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*&(?:\'static\s+)?str\s*=\s*"([A-Za-z0-9_]+)"'
)

crate_files = []
crate_consts = {}
for src_dir in ACTIVE_CRATE_SRC_DIRS:
    if not src_dir.is_dir():
        continue
    for src in sorted(src_dir.rglob("*.rs")):
        if "target" in src.parts:
            continue
        try:
            body = src.read_text(errors="ignore")
        except OSError:
            continue
        crate_files.append((src, body))
        for cname, cval in CONST_STR_RE.findall(strip_line_comments(body)):
            crate_consts[cname] = cval

names = set()
optional_names = set()
words = set()
tested = set()
oracled = set()

for src in sorted((root / "rustgpu").rglob("*.rs")):
    if "target" in src.parts:
        continue
    try:
        body = src.read_text(errors="ignore")
    except OSError:
        continue
    code = strip_line_comments(body)
    tested |= set(re.findall(r"module\s*\.\s*([A-Za-z0-9_]+)\s*\(\s*&?stream", code))
    so_hits = set(re.findall(r'stage_oracle\(\s*&?[A-Za-z0-9_]+\s*,\s*"([A-Za-z0-9_]+)"', code))
    rf_hits = set(re.findall(r'raw_fn\(\s*&?[A-Za-z0-9_]+\s*,\s*"([A-Za-z0-9_]+)"', code))
    oracled |= so_hits | rf_hits

for src, body in crate_files:
    code = strip_line_comments(body)
    local_consts = dict(crate_consts)
    for cname, cval in CONST_STR_RE.findall(code):
        local_consts[cname] = cval

    for m in re.finditer(r'load_function\(\s*"([A-Za-z0-9_]+)"\s*\)(\s*\.ok\(\))?', code):
        if m.group(2):
            optional_names.add(m.group(1))
        else:
            names.add(m.group(1))
    for m in re.finditer(r'load_function\(\s*(?:[A-Za-z0-9_]+::)*([A-Z][A-Z0-9_]*)\s*\)(\s*\.ok\(\))?', code):
        sym = local_consts.get(m.group(1))
        if sym:
            if m.group(2):
                optional_names.add(sym)
            else:
                names.add(sym)
    for lit in re.findall(r'"((?:[^"\\\n]|\\.)*)"', code):
        words |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lit))

if not names:
    sys.exit("no load_function names found in active crates; the scan is broken, not the PTX")

entries = set(re.findall(r"^\s*\.visible\s+\.entry\s+([A-Za-z0-9_]+)", text, re.M))
errors = []

# 1. Exact PTX canonical entry-set verification.
missing_canonical = sorted(CANONICAL_FUSED_ENTRIES - entries)
extra_entries = sorted(entries - CANONICAL_FUSED_ENTRIES)
if missing_canonical:
    errors.append("MISSING CANONICAL PTX ENTRIES: " + ", ".join(missing_canonical))
if extra_entries:
    errors.append(
        f"NON-CANONICAL / RETIRED PTX ENTRIES ({len(extra_entries)}): "
        + ", ".join(extra_entries[:15])
    )

# 2. PTX hygiene: 0 .maxnreg and 0 .local / st.local / ld.local.
maxnreg_hits = len(re.findall(r"^\s*\.maxnreg\b", text, re.M))
local_decl_hits = len(re.findall(r"^\s*\.local\b", text, re.M))
local_mem_hits = len(re.findall(r"^\s*(?:@!?%[\w$]+\s+)?(?:st|ld)\.local\b", text, re.M))
if maxnreg_hits:
    errors.append(f"PTX carries {maxnreg_hits} forbidden .maxnreg directive(s)")
if local_decl_hits or local_mem_hits:
    errors.append(
        f"PTX carries forbidden local memory traffic: {local_decl_hits} .local decl(s), "
        f"{local_mem_hits} st.local/ld.local op(s)"
    )

# 3. Engine load_function parity & zero retired/optional fallback loads.
missing_loads = sorted(n for n in names if n not in entries)
retired_loads = sorted((names | optional_names) - CANONICAL_FUSED_ENTRIES)
print(
    f"ptx symbols: {len(entries)}/{len(CANONICAL_FUSED_ENTRIES)} canonical entries exported, "
    f"{len(names)} engine load_function(s) ({len(optional_names)} optional)"
)
if missing_loads:
    errors.append("MISSING FROM PTX: " + ", ".join(missing_loads))
if retired_loads:
    errors.append("RETIRED / NON-CANONICAL load_function CALLS: " + ", ".join(retired_loads))
if strict and optional_names:
    errors.append("OPTIONAL (.ok()) FALLBACK load_function CALLS FORBIDDEN: " + ", ".join(sorted(optional_names)))

# 4. Zero-exemption and zero-dead-entry ratchets.
if len(EXEMPTIONS) > EXEMPT_CEILING:
    errors.append(f"exemption list non-empty ({len(EXEMPTIONS)} > {EXEMPT_CEILING})")
if len(RETIRED_DEAD) > RETIRED_DEAD_CEILING:
    errors.append(f"retired-dead list non-empty ({len(RETIRED_DEAD)} > {RETIRED_DEAD_CEILING})")

if check_dead:
    unreached = sorted(entries - words - tested - oracled)
    print(f"ptx reachability: {len(entries)} exported, {len(unreached)} unreachable")
    for n in unreached:
        print(f"  DEAD {n}")
    if unreached and strict:
        errors.append("UNREACHABLE PTX ENTRIES: " + ", ".join(unreached))

if errors:
    for err in errors:
        print(f"VERIFY-PTX-SYMBOLS FAIL: {err}", file=sys.stderr)
    sys.exit(1)

print("all canonical fused PTX symbols verified (0 retired, 0 missing, 0 .maxnreg, 0 .local, 0 exemptions)")
