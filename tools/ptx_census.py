#!/usr/bin/env python3
"""ptx_census.py — per-kernel regs / spills / frame / SMEM census from the BUILT PTX.

READ-ONLY over artefacts that already exist:

  * PTX authority : crates/kernels/ptx/rustgpu_sm120a.ptx
                    (the single authority published by tools/build-rustgpu.sh;
                    a freshly compiled cuda-oxide PTX carries NO `.maxnreg`,
                    NO `.local` depots, and ONLY the 10 canonical fused entries)
  * ptxas -v logs : .cache/ptxas/*.ptxas.log  (already on disk)

It NEVER invokes ptxas, cargo, rustc or tools/build-rustgpu.sh.
Everything here is text parsing.

VERDICT GRAMMAR: one record per line, `TAG RESULT free-form detail`,
RESULT exactly PASS / FAIL / MISS, no colon, no brackets. A tag that is owed
but unanswerable is emitted as MISS and exits non-zero.

Exit codes: 0 all PASS, 1 any FAIL/MISS, 2 usage / unreadable artefact.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

DEFAULT_PTX = os.path.join("crates", "kernels", "ptx", "rustgpu_sm120a.ptx")
DEFAULT_LOGS = os.path.join(".cache", "ptxas")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CANONICAL_FUSED_ENTRIES = frozenset({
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
})
WIDE_SMEM_ENTRIES = frozenset({
    "fused_verify",
    "fused_spec_round",
    "fused_batch_decode",
    "fused_prefill",
    "fused_mixed",
})

# ---------------------------------------------------------------- PTX parsing

RE_SHARED_DECL = re.compile(
    r"^\s*(?:\.visible\s+|\.extern\s+)?\.shared\s+\.align\s+(\d+)\s+\.b8\s+"
    r"([A-Za-z0-9_$]+)\s*\[\s*(\d+)\s*\]\s*;"
)
RE_LOCAL_DECL = re.compile(
    r"^\s*\.local\s+\.align\s+(\d+)\s+\.b8\s+([A-Za-z0-9_$]+)\s*\[\s*(\d+)\s*\]\s*;"
)
RE_ENTRY = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_$]+)\s*\(")
RE_FUNC = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.func\s+([A-Za-z0-9_$]+)\s*\(")
RE_REGDECL = re.compile(r"^\s*\.reg\s+\.(\w+)\s+%[A-Za-z]*<(\d+)>;")
RE_SHARED_REF = re.compile(r"\b(__shared_mem[A-Za-z0-9_$]*)")
RE_MAXNTID = re.compile(r"^\.maxntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?")
RE_REQNTID = re.compile(r"^\.reqntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?")
RE_MAXNREG = re.compile(r"^\.maxnreg\s+(\d+)")
RE_PARAM = re.compile(r"^\s*\.param\s+\.(\w+)")
RE_BEGIN = re.compile(r"//\s*--\s*Begin function\s+([A-Za-z0-9_$]+)")
RE_TARGET = re.compile(r"^\s*\.target\s+(\S+)")
RE_VERSION = re.compile(r"^\s*\.version\s+(\S+)")

# ------------------------------------------------- memory-access widths (#71)
# The selector grammar parsed here is the one cuda-oxide + ptxas actually emit in
# this repo; it was surveyed off the installed artefact read-only, and the widest
# rung in it today is 16 B (`ld.global.v4.f32`, 72 sites).  The forms:
#
#   ld.global.b32 / .b64 / .b16 / .b8 / .s32              scalar rungs 8/4/2/1 B
#   ld.global.v4.f32 / .v4.u32 / .v4.b32 / .v2.u32        16 / 8 B
#   ld.global.nc.b32 / .nc.v4.u32                         `.nc` = non-coherent
#   ld.global.L1::no_allocate.v4.u32                      cache hint BETWEEN op and vec
#   ld.b32 / ld.v2.b64                                    generic space == DRAM class
#   st.global.v4.f32 / st.global.b8 ...
#   ld.local.b64 / st.local.b32                           spill, NOT DRAM
#   ld.shared.* / ld.param.* / ldmatrix.*                 not DRAM, never counted here
#   cp.async.cg.shared.global [%r], [%rd], 16;            size is an IMMEDIATE
#   atom.relaxed.gpu.global.add.u32 / red.global.add.f64
#   ld.global.v8.b32 / st.global.v8.b32                   THE RUNG THAT MOTIVATED THIS
#
# Memory-access width table: every global/generic ld/st/atom/red/cp.async site
# is sized from its PTX type selector so widest-rung regressions (e.g. losing
# 32 B/lane `ld.global.v8.b32`) fail loudly; an unparsable selector is FAIL.
RE_MEMOP = re.compile(
    r"^(?:@!?%[\w$]+\s+)?((?:ld|st|atom|red|cp\.async|multimem)"
    r"(?:[.:][A-Za-z0-9_:]+)*)\b\s*(.*)$")
RE_VSELECT = re.compile(r"^v(\d+)$")
RE_BSELECT = re.compile(r"^[busf](\d+)$")
# selectors that are NOT of the <sign><bits> shape
WIDTH_NAMED_BYTES = {"bf16": 2, "tf32": 4, "e8m0": 1, "e4m3": 1, "e5m2": 1,
                     "f16x2": 4, "u8x4": 4, "s8x4": 4, "b256": 32}
NON_DRAM_SPACES = ("shared", "param", "const")
DRAIN_OPS = ("cp.async.commit_group", "cp.async.wait_group", "bar", "membar")


def selector_bytes(tok):
    """Bytes in one PTX scalar type selector, or None when it is not a type."""
    if tok in WIDTH_NAMED_BYTES:
        return WIDTH_NAMED_BYTES[tok]
    m = RE_BSELECT.match(tok)
    if m:
        bits = int(m.group(1))
        if bits and bits % 8 == 0:
            return bits // 8
    return None


def mem_class(op):
    """DRAM class of one memory instruction.

    A `ld`/`st` with NO state space is generic addressing, which ptxas lowers to
    the same LD.E/ST.E the DRAM counters see, so generic counts as DRAM; `.local`
    is spill, and shared/param/const traffic never leaves the SM.
    """
    parts = op.split(".")[1:]
    if any(op == d or op.startswith(d + ".") for d in DRAIN_OPS):
        return "drain"
    if op.startswith("cp.async") or op.startswith("multimem"):
        return "async"
    if "local" in parts:
        return "spill"
    if any(p in NON_DRAM_SPACES for p in parts):
        return "other_mem"
    if op.startswith("st"):
        return "store"
    if op.startswith(("red", "atom")):
        return "atomic"
    if op.startswith("ld"):
        return "load"
    return "other"


def mem_width(op, rest):
    """(bytes_per_lane, why).  bytes is None ONLY when the selector is unparsable.

    Returning None instead of 0 is the whole point of the tag below: an
    unclassified site is not a zero-byte access, it is a census that stopped
    looking (I06: unparsable is not zero, absence is FAIL).
    """
    parts = op.split(".")[1:]
    vec = 1
    saw_vec = False
    for p in parts:
        m = RE_VSELECT.match(p)
        if m:
            vec = int(m.group(1))
            saw_vec = True
    typ = None
    for p in reversed(parts):
        b = selector_bytes(p)
        if b is not None:
            typ = b
            break
    if typ is None:
        if op.startswith("cp.async"):
            m = re.search(r",\s*(\d+)\s*[,;\]]", rest)
            if m:
                return int(m.group(1)), "async-immediate"
            return (16 if "cg" in parts else 8), "async-default"
        if saw_vec:
            return None, "vector-selector-with-untyped-element"
        return None, "no-type-selector"
    return vec * typ, ("vector" if saw_vec else "scalar")


def bump(counter, key, n=1):
    counter[key] = counter.get(key, 0) + n


def hist_text(hist):
    """`B_PER_LANE:COUNT` rendered widest-first; empty -> `-` so a blank is visible."""
    if not hist:
        return "-"
    return ",".join("%d:%d" % (b, c) for b, c in
                    sorted(hist.items(), key=lambda kv: (-kv[0], kv[1])))


def hist_sum(*hists):
    out = {}
    for h in hists:
        for k, v in h.items():
            out[k] = out.get(k, 0) + v
    return out


def _scan_width(kern, module, stripped):
    """Size one memory instruction and file it into the kernel + module histograms."""
    m = RE_MEMOP.match(stripped)
    if not m:
        return
    op, rest = m.group(1), m.group(2)
    if op in ("ld", "st", "atom", "red", "cp"):       # bare mnemonic, not an op
        return
    cls = mem_class(op)
    if cls == "drain":
        return                       # a group commit moves no bytes itself
    width, why = mem_width(op, rest)
    bump(module, "mem_sites")
    bump(kern, "mem_sites")
    if width is None:
        bump(module["width_unparsed"], op)
        bump(kern["width_unparsed"], op)
        return
    if width == 0:
        bump(module, "zero_width")
        bump(kern, "zero_width")
        return
    bucket = {"load": "load_hist", "store": "store_hist", "async": "async_hist",
              "atomic": "atomic_hist", "spill": "spill_hist",
              "other_mem": "other_mem_hist"}.get(cls)
    if bucket:
        bump(kern[bucket], width)
        bump(module[bucket], width)


def hist_delta(hist, bytes_floor):
    """(sites, bytes) at or above a width floor -- the widest-rung evidence."""
    sites = sum(c for b, c in hist.items() if b >= bytes_floor)
    return sites, sum(b * c for b, c in hist.items() if b >= bytes_floor)


def _shape(m):
    if not m:
        return None
    return tuple(int(x) if x else 1 for x in m.groups())


def parse_ptx(path):
    """Stream-parse one PTX file.  Returns (kernels dict, module dict)."""
    kernels = {}
    module = {
        "path": path,
        "bytes": os.path.getsize(path),
        "lines": 0,
        "version": None,
        "target": None,
        "maxnreg_sites": 0,
        "maxnreg_values": [],
        "shared_objects": {},      # name -> bytes (module-level declarations)
        "local_objects": {},       # name -> bytes declared outside any entry
        "begin_function_comments": 0,
        # module-wide memory-access census (#71): the same counters the per-kernel
        # rows carry, folded, so a verdict exists even where attribution is odd.
        "load_hist": {}, "store_hist": {}, "async_hist": {}, "atomic_hist": {},
        "spill_hist": {}, "other_mem_hist": {},
        "width_unparsed": {}, "zero_width": 0, "mem_sites": 0,
    }
    cur = None            # the entry whose body we are inside
    stats = {}            # shared-name -> total bytes

    def new_kernel(name):
        return {
            "name": name,
            "vregs_by_type": {},
            "vregs": 0,
            "smem_objects": {},     # referenced shared name -> bytes
            "smem_bytes": 0,
            "local_objects": {},    # PTX local depots inside this entry
            "local_frame_bytes": 0,
            "local_stores": 0,
            "local_loads": 0,
            "load_hist": {},        # bytes/lane -> site count, DRAM loads (#71)
            "store_hist": {},
            "async_hist": {},
            "atomic_hist": {},
            "spill_hist": {},
            "other_mem_hist": {},
            "width_unparsed": {},   # op mnemonic -> count for UNPARSABLE selectors
            "zero_width": 0,
            "mem_sites": 0,
            "params": 0,
            "maxntid": None,
            "reqntid": None,
            "maxnreg": None,
            "instructions": 0,
            "ptxas": None,
        }

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            module["lines"] += 1
            if line.lstrip().startswith("//"):
                if RE_BEGIN.search(line):
                    module["begin_function_comments"] += 1
                continue

            m = RE_TARGET.match(line)
            if m:
                module["target"] = m.group(1)
                continue
            m = RE_VERSION.match(line)
            if m:
                module["version"] = m.group(1)
                continue

            m = RE_MAXNREG.match(line)
            if m:
                module["maxnreg_sites"] += 1
                module["maxnreg_values"].append(int(m.group(1)))
                if cur is not None:
                    kernels[cur]["maxnreg"] = int(m.group(1))
                continue
            m = RE_MAXNTID.match(line)
            if m and cur is not None:
                kernels[cur]["maxntid"] = _shape(m)
                continue
            m = RE_REQNTID.match(line)
            if m and cur is not None:
                kernels[cur]["reqntid"] = _shape(m)
                continue

            m = RE_SHARED_DECL.match(line)
            if m:
                # module-scope: recorded, never attributed to the entry whose text
                # happens to precede it — SMEM per kernel comes from the body's
                # REFERENCES below, which is what ptxas charges to the kernel.
                stats[m.group(2)] = int(m.group(3))
                module["shared_objects"][m.group(2)] = int(m.group(3))
                continue

            m = RE_LOCAL_DECL.match(line)
            if m:
                module["local_objects"].setdefault(m.group(2), int(m.group(3)))
                if cur is not None:
                    kernels[cur]["local_objects"].setdefault(m.group(2), int(m.group(3)))
                continue

            m = RE_ENTRY.match(line)
            if m:
                name = m.group(1)
                cur = name
                if name not in kernels:
                    kernels[name] = new_kernel(name)
                continue

            if cur is None:
                continue

            m = RE_REGDECL.match(line)
            if m:
                k = kernels[cur]
                k["vregs_by_type"][m.group(1)] = int(m.group(2))
                k["vregs"] += int(m.group(2))
                continue

            if RE_PARAM.match(line):
                kernels[cur]["params"] += 1

            if line.startswith("\t") or line.startswith("    "):
                stripped = line.strip()
                if stripped:
                    kernels[cur]["instructions"] += 1
                    if stripped.startswith("st.local"):
                        kernels[cur]["local_stores"] += 1
                    elif stripped.startswith("ld.local"):
                        kernels[cur]["local_loads"] += 1
                    _scan_width(kernels[cur], module, stripped)

            for name in RE_SHARED_REF.findall(line):
                kernels[cur]["smem_objects"].setdefault(name, stats.get(name, 0))

    for k in kernels.values():
        k["smem_bytes"] = sum(k["smem_objects"].values())
        k["local_frame_bytes"] = sum(k["local_objects"].values())
    return kernels, module


# ------------------------------------------------------------ ptxas log join

RE_PTXAS_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
RE_PTXAS_SPILL = re.compile(
    r"^\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
)
RE_PTXAS_USED = re.compile(
    r"Used (\d+) registers, used (\d+) barriers"
    r"(?:, (\d+) bytes cumulative stack size)?"
    r"(?:, (\d+) bytes smem)?"
)


def parse_ptxas_logs(log_dir):
    """Join .cache/ptxas/*.ptxas.log by kernel name, newest mtime wins."""
    records = {}
    logs = []
    if os.path.isdir(log_dir):
        for fn in sorted(os.listdir(log_dir)):
            if fn.endswith(".ptxas.log"):
                p = os.path.join(log_dir, fn)
                logs.append((os.path.getmtime(p), p))
    logs.sort()
    newest_log_mtime = logs[-1][0] if logs else None
    for mtime, path in logs:
        cur = None
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                m = RE_PTXAS_ENTRY.search(line)
                if m:
                    cur = m.group(1)
                    records[cur] = {
                        "name": cur,
                        "arch": m.group(2),
                        "regs": None,
                        "barriers": None,
                        "frame_bytes": None,
                        "spill_store_bytes": None,
                        "spill_load_bytes": None,
                        "callee_frame_bytes": 0,
                        "callee_spill_store_bytes": 0,
                        "callee_spill_load_bytes": 0,
                        "props_blocks": 0,
                        "cumulative_stack_bytes": None,
                        "smem_bytes": None,
                        "log": os.path.basename(path),
                        "log_mtime": mtime,
                    }
                    continue
                if cur is None:
                    continue
                m = RE_PTXAS_SPILL.match(line)
                if m:
                    r = records[cur]
                    fb, ss, sl = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    if r["props_blocks"] == 0:
                        r["frame_bytes"] = fb
                        r["spill_store_bytes"] = ss
                        r["spill_load_bytes"] = sl
                    else:
                        r["callee_frame_bytes"] += fb
                        r["callee_spill_store_bytes"] += ss
                        r["callee_spill_load_bytes"] += sl
                    r["props_blocks"] += 1
                    continue
                m = RE_PTXAS_USED.search(line)
                if m:
                    r = records[cur]
                    r["regs"] = int(m.group(1))
                    r["barriers"] = int(m.group(2))
                    r["cumulative_stack_bytes"] = (
                        int(m.group(3)) if m.group(3) else 0
                    )
                    r["smem_bytes"] = int(m.group(4)) if m.group(4) else 0
                    continue
    return records, newest_log_mtime, len(logs)


def join(kernels, records, ptx_mtime, log_mtime):
    """Attach ptxas records to PTX kernels; mark provenance stale or fresh."""
    if log_mtime is None:
        state, detail = "absent", "no .ptxas.log files under the log directory"
    elif log_mtime < ptx_mtime:
        state = "stale"
        detail = (
            "newest ptxas log mtime %d predates the PTX mtime %d" % (log_mtime, ptx_mtime)
        )
    else:
        state, detail = "fresh", ""
    covered = []
    for name, k in kernels.items():
        r = records.get(name)
        if r is not None:
            r = dict(r)
            r["provenance"] = state
            k["ptxas"] = r
            covered.append(name)
    missing = sorted(set(kernels) - set(covered))
    extra = sorted(set(records) - set(kernels))
    return state, detail, missing, extra


# ------------------------------------------------- PTX-vs-SOURCE provenance M05


def _stamp(epoch):
    """Render an epoch the way a human reads it, so both mtimes are comparable."""
    if epoch is None:
        return "unreadable"
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def sources_provenance(ptx_path, src_dirs, extra_newer=(".rs",)):
    """Does the installed PTX describe the program that is in the tree?  (M05)

    Returns a dict with BOTH mtimes and the state, so the verdict line can print
    them and a reader never has to re-derive the skew:
      fresh   -- no source is newer than the artefact
      stale   -- a source is newer AND that source is uncommitted: the artefact
                 describes a program that no longer exists, its numbers are
                 inadmissible, and the honest width census is a REFUSAL not 0
      suspect -- the artefact is older than every source but the tree is clean
                 (a checkout/merge re-touches the whole tree at once, so the
                 ordering alone does not prove a ghost); still never a PASS
      unreadable -- the source tree could not be walked at all
    `git status` is consulted read-only and its failure is treated as dirty.
    """
    out = {"ptx_mtime": None, "ptx_stamp": "unreadable", "src_mtime": None,
           "src_stamp": "unreadable", "newest_src": None, "skew_s": None,
           "newer_sources": 0, "state": "unreadable", "detail": "",
           "dirty": None, "src_files": 0, "dirs": [str(d) for d in src_dirs]}
    try:
        out["ptx_mtime"] = os.path.getmtime(ptx_path)
        out["ptx_stamp"] = _stamp(out["ptx_mtime"])
    except OSError as exc:
        out["detail"] = "artefact mtime unreadable: %s" % exc
        return out
    newest, newest_path, count, newer = 0.0, None, 0, 0
    walked = 0
    for base in src_dirs:
        if not os.path.isdir(base):
            out["detail"] = "source tree absent: %s" % base
            continue
        walked += 1
        for root, _dirs, files in os.walk(base):
            for fn in files:
                if not fn.endswith(extra_newer):
                    continue
                p = os.path.join(root, fn)
                try:
                    mt = os.path.getmtime(p)
                except OSError:
                    continue
                count += 1
                newer += 1 if mt > out["ptx_mtime"] else 0
                if mt > newest:
                    newest, newest_path = mt, p
    if not walked or count == 0:
        out["state"] = "unreadable"
        out["detail"] = out["detail"] or "no kernel sources found under %s" % out["dirs"]
        return out
    out["src_files"] = count
    out["src_mtime"] = newest
    out["src_stamp"] = _stamp(newest)
    out["newest_src"] = newest_path
    out["skew_s"] = int(newest - out["ptx_mtime"])
    out["newer_sources"] = newer
    if newest <= out["ptx_mtime"]:
        out["state"] = "fresh"
        return out
    dirty = None
    probe = src_dirs[0] if src_dirs else REPO_ROOT
    try:
        res = subprocess.run(["git", "-C", str(probe), "status", "--porcelain", "--"]
                             + [str(d) for d in src_dirs],
                             capture_output=True, text=True, timeout=30)
        if res.returncode == 0:
            dirty = len([l for l in res.stdout.splitlines() if l.strip()])
            out["state"] = "stale" if dirty else "suspect"
            out["detail"] = ("%d uncommitted source file(s) postdate the artefact"
                             % dirty if dirty else
                             "tree reports CLEAN while the artefact is older: a "
                             "checkout/merge re-touches every file at once, so the "
                             "ordering alone does not prove a ghost -- and does not "
                             "disprove one either, so this is not a PASS")
        else:
            out["state"] = "stale"
            out["detail"] = "git status failed (rc=%d, %r); a tree that cannot vouch " \
                            "for its own artefact is graded dirty, so a skew refuses " \
                            "the width claims it would otherwise print" % (
                                res.returncode, res.stderr.strip()[:60])
    except Exception as exc:                                # noqa: BLE001
        out["state"] = "stale"
        out["detail"] = "git status unavailable (%s); graded dirty by the same rule" % (
            type(exc).__name__)
    out["dirty"] = dirty
    return out


# --------------------------------------------------------------- verdicts


class Ledger:
    def __init__(self):
        self.lines = []
        self.results = []

    def add(self, tag, result, detail):
        assert result in ("PASS", "FAIL", "MISS"), tag
        self.results.append(result)
        self.lines.append("%s %s %s" % (tag, result, " ".join(str(detail).split())))

    def emit(self, stream=sys.stdout):
        for line in self.lines:
            stream.write(line + "\n")

    def dirty(self):
        return any(r != "PASS" for r in self.results)


def verdicts(led, kernels, module, join_state, join_detail, missing, extra,
             args, ptx_mtime, log_count):
    names = sorted(kernels)
    led.add("PTX_CENSUS_ARTIFACT",
            "PASS" if module["bytes"] > 0 else "FAIL",
            "%s %d bytes %d lines target=%s version=%s"
            % (module["path"], module["bytes"], module["lines"],
               module["target"], module["version"]))

    n = len(names)
    ok = n > 0 and (args.expect_entries is None or n == args.expect_entries)
    led.add("PTX_CENSUS_ENTRIES", "PASS" if ok else "FAIL",
            "%d .entry kernels%s" % (n, "" if args.expect_entries is None
                                     else " expected %d" % args.expect_entries))

    if not args.allow_non_canonical:
        name_set = set(names)
        missing_canon = sorted(CANONICAL_FUSED_ENTRIES - name_set)
        extra_canon = sorted(name_set - CANONICAL_FUSED_ENTRIES)
        led.add(
            "PTX_CENSUS_CANONICAL_ENTRIES",
            "PASS" if not missing_canon and not extra_canon else "FAIL",
            "%d/%d canonical fused entries (missing=%s extra=%s)"
            % (
                len(name_set & CANONICAL_FUSED_ENTRIES),
                len(CANONICAL_FUSED_ENTRIES),
                ",".join(missing_canon) or "-",
                ",".join(extra_canon[:10]) or "-",
            ),
        )

    dupes = module["begin_function_comments"] - n
    led.add("PTX_CENSUS_UNIQUE_NAMES",
            "PASS" if len(set(names)) == n else "FAIL",
            "%d .entry names, %d distinct, %d Begin-function section markers "
            "(helper .func sections add markers, never entries)"
            % (n, len(set(names)), module["begin_function_comments"]))

    # W55-38: the single PTX authority carries NO post-hoc .maxnreg surgery.
    led.add("PTX_CENSUS_MAXNREG_CLEAN",
            "PASS" if module["maxnreg_sites"] == 0 else "FAIL",
            "%d .maxnreg sites%s" % (module["maxnreg_sites"],
                                     "" if not module["maxnreg_values"]
                                     else " values %s" % sorted(set(module["maxnreg_values"]))))

    with_smem = [k for k in names if kernels[k]["smem_bytes"] > 0]
    tot_smem = sum(kernels[k]["smem_bytes"] for k in names)
    max_smem = max([kernels[k]["smem_bytes"] for k in names], default=0)
    led.add("PTX_CENSUS_SMEM_COVERED",
            "PASS" if with_smem else "FAIL",
            "%d/%d kernels reference static SMEM, sum %d B, max %d B%s"
            % (len(with_smem), n, tot_smem, max_smem,
               "" if max_smem <= args.max_smem_bytes
               else " OVER %d B budget" % args.max_smem_bytes))
    if max_smem > args.max_smem_bytes:
        led.add("PTX_CENSUS_SMEM_BUDGET", "FAIL",
                "%d B exceeds the %d B per-CTA static SMEM budget (%s)"
                % (max_smem, args.max_smem_bytes,
                   max(with_smem, key=lambda k: kernels[k]["smem_bytes"])))
    else:
        led.add("PTX_CENSUS_SMEM_BUDGET", "PASS",
                "max %d B within %d B" % (max_smem, args.max_smem_bytes))

    wide_smem_entries = WIDE_SMEM_ENTRIES
    fused_names = [k for k in names if k.startswith("fused_")]
    fused_over = [
        (k, kernels[k]["smem_bytes"])
        for k in fused_names
        if kernels[k]["smem_bytes"]
        > (args.max_fused_wide_smem_bytes if k in wide_smem_entries else args.max_fused_smem_bytes)
    ]
    if fused_names:
        max_fused_smem = max(kernels[k]["smem_bytes"] for k in fused_names)
        led.add("PTX_CENSUS_FUSED_SMEM_BUDGET",
                "PASS" if not fused_over else "FAIL",
                "fused max %d B within %d B (wide %d B) across %d fused_* entries%s"
                % (max_fused_smem, args.max_fused_smem_bytes,
                   args.max_fused_wide_smem_bytes, len(fused_names),
                   "" if not fused_over else " OVER: " + ",".join("%s=%d" % kv for kv in fused_over)))

    tot_vregs = sum(kernels[k]["vregs"] for k in names)
    zero_vreg = [k for k in names if kernels[k]["vregs"] == 0]
    led.add("PTX_CENSUS_VREGS_TOTAL",
            "PASS" if tot_vregs > 0 and not zero_vreg else "FAIL",
            "%d virtual registers declared across %d kernels; %d kernels with none%s"
            % (tot_vregs, n, len(zero_vreg),
               "" if not zero_vreg else " e.g. %s" % ",".join(zero_vreg[:5])))

    tot_local = sum(kernels[k]["local_frame_bytes"] for k in names)
    local_k = [k for k in names if kernels[k]["local_frame_bytes"] > 0]
    st_local = sum(kernels[k]["local_stores"] for k in names)
    ld_local = sum(kernels[k]["local_loads"] for k in names)
    local_clean = (
        tot_local == 0
        and len(module["local_objects"]) == 0
        and st_local == 0
        and ld_local == 0
    )
    led.add("PTX_CENSUS_LOCAL_FRAME",
            "PASS" if local_clean else "FAIL",
            "PTX-level local depots: %d kernels %d B, module-scope .local decls %d; "
            "%d st.local + %d ld.local sites (must be 0 across lean fused PTX)"
            % (len(local_k), tot_local, len(module["local_objects"]), st_local, ld_local))

    shaped = [k for k in names if kernels[k]["maxntid"] or kernels[k]["reqntid"]]
    led.add("PTX_CENSUS_THREAD_SHAPE",
            "PASS" if shaped else "MISS",
            "%d/%d kernels carry .maxntid/.reqntid" % (len(shaped), n))

    # ---- the ptxas-joined class (allocated regs / frame / spills)
    led.add("PTX_CENSUS_PTXAS_LOGS",
            "PASS" if log_count else "MISS",
            "%d .ptxas.log parsed from %s" % (log_count, args.logs))
    if join_state == "absent":
        led.add("PTX_CENSUS_PTXAS_FRESH", "MISS", join_detail)
        for tag, why in (("PTX_CENSUS_PTXAS_REG_CAP", "no ptxas source"),
                         ("PTX_CENSUS_PTXAS_SPILL", "no ptxas source"),
                         ("PTX_CENSUS_PTXAS_FRAME", "no ptxas source"),
                         ("PTX_CENSUS_PTXAS_COVERAGE", "no ptxas source")):
            led.add(tag, "MISS", why + " — absence is never a zero (§0.8)")
        return

    led.add("PTX_CENSUS_PTXAS_FRESH",
            "PASS" if join_state == "fresh" else "FAIL",
            "%s (state=%s)" % (join_detail or "log mtime matches the PTX", join_state))

    cov = n - len(missing)
    if join_state == "stale":
        led.add("PTX_CENSUS_PTXAS_COVERAGE", "MISS",
                "%d/%d kernels matched but provenance is stale; %d PTX names absent "
                "from the logs e.g. %s; %d log names not in this PTX e.g. %s"
                % (cov, n, len(missing), ",".join(missing[:5]) or "-",
                   len(extra), ",".join(extra[:5]) or "-"))
        for tag in ("PTX_CENSUS_PTXAS_REG_CAP", "PTX_CENSUS_PTXAS_SPILL",
                    "PTX_CENSUS_PTXAS_FRAME"):
            led.add(tag, "MISS", "ptxas numbers predate the PTX — refused as evidence")
        return

    over = [(k, kernels[k]["ptxas"]["regs"]) for k in names
            if kernels[k]["ptxas"] and (kernels[k]["ptxas"]["regs"] or 0) > args.max_regs]
    led.add("PTX_CENSUS_PTXAS_REG_CAP",
            "PASS" if not over else "FAIL",
            "%d kernels over %d regs%s" % (len(over), args.max_regs,
                                            "" if not over else " e.g. "
                                            + ",".join("%s=%s" % kv for kv in over[:5])))

    spill_scope = names
    spilled = [(k, kernels[k]["ptxas"]) for k in spill_scope
               if kernels[k]["ptxas"]
               and ((kernels[k]["ptxas"]["spill_store_bytes"] or 0) > 0
                    or (kernels[k]["ptxas"]["spill_load_bytes"] or 0) > 0
                    or (kernels[k]["ptxas"]["frame_bytes"] or 0) > 0
                    or (kernels[k]["ptxas"].get("cumulative_stack_bytes") or 0) > 0
                    or (kernels[k]["ptxas"].get("callee_spill_store_bytes") or 0) > 0
                    or (kernels[k]["ptxas"].get("callee_spill_load_bytes") or 0) > 0
                    or (kernels[k]["ptxas"].get("callee_frame_bytes") or 0) > 0)]
    spill_bytes = sum((p["spill_store_bytes"] or 0) + (p.get("callee_spill_store_bytes") or 0)
                      for _, p in spilled)
    frame_total = sum((p["frame_bytes"] or 0) + (p.get("callee_frame_bytes") or 0)
                      + (p.get("cumulative_stack_bytes") or 0)
                      for _, p in spilled)
    spill_ld_total = sum((p["spill_load_bytes"] or 0) + (p.get("callee_spill_load_bytes") or 0)
                         for _, p in spilled)
    led.add("PTX_CENSUS_PTXAS_SPILL",
            "PASS" if (spill_bytes + (frame_total + spill_ld_total if args.max_spill_bytes == 0 else 0)) <= args.max_spill_bytes else "FAIL",
            "%d kernels spill/frame, %d B frame/cstack, %d B spill stores, %d B spill loads, cap %d B"
            % (len(spilled), frame_total, spill_bytes, spill_ld_total, args.max_spill_bytes))

    frames = [(k, max(kernels[k]["ptxas"]["frame_bytes"] or 0, kernels[k]["ptxas"].get("cumulative_stack_bytes") or 0))
              for k in names if kernels[k]["ptxas"]]
    worst_frame = max(frames, key=lambda kv: kv[1], default=("-", 0))
    frame_res = "MISS" if not frames else ("PASS" if (args.max_spill_bytes > 0 or worst_frame[1] == 0) else "FAIL")
    led.add("PTX_CENSUS_PTXAS_FRAME",
            frame_res,
            "%d joined, worst frame %s B on %s" % (len(frames), worst_frame[1], worst_frame[0]))

    led.add("PTX_CENSUS_PTXAS_COVERAGE",
            "PASS" if not missing and not extra else "FAIL",
            "%d/%d joined, %d PTX-only e.g. %s, %d log-only e.g. %s"
            % (cov, n, len(missing), ",".join(missing[:5]) or "-",
               len(extra), ",".join(extra[:5]) or "-"))


WIDTH_TAGS = ("PTX_CENSUS_STALE_PTX", "PTX_CENSUS_LOAD_WIDTH",
              "PTX_CENSUS_LOAD_WIDTH_WIDEST", "PTX_CENSUS_LOAD_WIDTH_UNPARSED")


def _kmax(k):
    """The widest DRAM load rung one kernel contains (0 when it contains none)."""
    return max(hist_sum(k["load_hist"], k["async_hist"]), default=0)


def width_verdicts(led, kernels, module, args, prov):
    """The two classes this row exists to add: M05 staleness and #71 widths.

    The grammar of the refusal matters as much as the number.  A stale artefact
    must NEVER be allowed to produce `widest=16` -- that is exactly the silently
    small number that hid a 2x regression, so the widest-rung leg degrades to
    MISS and says why, while the histogram itself stays visible as the artefact
    it is.
    """
    names = sorted(kernels)
    n = len(names)
    inadmissible = prov["state"] in ("stale", "suspect", "unreadable")
    admitted = inadmissible and args.allow_stale_ptx
    kv = ("stale=%d state=%s ptx_mtime=%s ptx_mtime_utc=%s newest_src_mtime=%s "
          "newest_src_mtime_utc=%s skew_s=%s newer_sources=%s src_files=%s "
          "newest_src=%s%s" % (
              1 if prov["state"] == "stale" else 0, prov["state"],
              "-" if prov["ptx_mtime"] is None else int(prov["ptx_mtime"]),
              prov["ptx_stamp"],
              "-" if prov["src_mtime"] is None else int(prov["src_mtime"]),
              prov["src_stamp"], prov["skew_s"], prov["newer_sources"],
              prov["src_files"], prov["newest_src"] or "-",
              "" if not prov["detail"] else " | " + prov["detail"]))

    tag = "PTX_CENSUS_STALE_PTX"
    if prov["state"] == "fresh":
        led.add(tag, "PASS", "%s | artefact is not older than any kernel source" % kv)
    elif prov["state"] == "stale":
        led.add(tag, "FAIL", "%s | STALE PTX: the installed artefact predates "
                             "UNCOMMITTED kernel sources, so it describes a program that "
                             "is no longer in the tree; every number below is context, "
                             "not evidence%s" % (
                                 kv, " (graded anyway by --allow-stale-ptx)"
                                 if admitted else ""))
    else:
        led.add(tag, "MISS", "%s | provenance undecidable; the artefact is not "
                             "owed a verdict it cannot support" % kv)

    ld, st = module["load_hist"], module["store_hist"]
    cp, at = module["async_hist"], module["atomic_hist"]
    wide = hist_sum(ld, cp)
    sites = sum(ld.values()) + sum(cp.values())
    unp = sum(module["width_unparsed"].values()) + module["zero_width"]
    with_ld = [k for k in names if _kmax(kernels[k]) > 0]
    widest_k = max(with_ld, key=lambda k: _kmax(kernels[k]), default="-")
    if sites == 0:
        led.add("PTX_CENSUS_LOAD_WIDTH", "FAIL",
                "0 DRAM load sites in %d entries / %d lines -- clause ABSENT, "
                "never zero (I06); stores=%d atomics=%d unparsable=%d stale=%d"
                % (n, module["lines"], sum(st.values()), sum(at.values()), unp,
                   1 if inadmissible else 0))
    else:
        modal = max(wide, key=lambda b: wide[b])
        narrow = sum(c for b, c in wide.items() if b <= 8)
        led.add("PTX_CENSUS_LOAD_WIDTH", "PASS",
                "%d B/lane:count for ld+cp.async: %s | ld-only: %s | sites=%d max=%d "
                "modal=%d narrow(<=8B)=%d | st %s | atomics %s | spill %s | non-DRAM %s "
                "| %d/%d kernels carry >=1 load rung (widest %s)%s" % (
                    len(wide), hist_text(wide), hist_text(ld), sites, max(wide),
                    modal, narrow, hist_text(st), hist_text(at),
                    hist_text(module["spill_hist"]),
                    hist_text(module["other_mem_hist"]), len(with_ld), n, widest_k,
                    " [STALE ARTEFACT]" if inadmissible else ""))

    tag = "PTX_CENSUS_LOAD_WIDTH_WIDEST"
    floor = args.expect_load_width_bytes
    at_floor, _bytes = hist_delta(wide, floor)
    if inadmissible and not admitted:
        led.add(tag, "MISS",
                "REFUSED: a widest-rung claim needs an artefact that matches the "
                "sources. The %d B/lane ceiling printed by this stale PTX is exactly "
                "the silently small number that hid the v8 rung (task #71): it is a "
                "true statement about the artefact and a false statement about the "
                "program | %s"
                % (max(wide, default=0), kv))
    elif at_floor:
        led.add(tag, "PASS",
                "%d site(s) at or above %d B/lane (target rung ld.global.v8.b32 = 32 B); "
                "seen %s; widest kernel %s%s" % (
                    at_floor, floor, hist_text(wide), widest_k,
                    " [STALE ARTEFACT, admitted]" if admitted else ""))
    else:
        led.add(tag, "FAIL",
                "no site reaches %d B/lane: widest rung seen is %d B in %s (%d ld/cp "
                "sites); %d/%d LOADED kernels stop at 8 B or narrower -- the narrow "
                "tail is the regression surface. Either the widening did not land or "
                "this artefact is stale -- see PTX_CENSUS_STALE_PTX%s" % (
                    floor, max(wide, default=0), hist_text(wide), sites,
                    len([k for k in with_ld if _kmax(kernels[k]) <= 8]), len(with_ld),
                    " [admitted stale]" if admitted else ""))

    tag = "PTX_CENSUS_LOAD_WIDTH_UNPARSED"
    if module["mem_sites"] == 0 and n:
        led.add(tag, "FAIL",
                "0 memory instructions recognised across %d entries / %d lines: the "
                "selector grammar matched nothing, which is a parser failure, not a "
                "quiet kernel" % (n, module["lines"]))
    elif unp:
        worst = sorted(module["width_unparsed"].items(), key=lambda kv_: -kv_[1])
        led.add(tag, "FAIL",
                "%d site(s) the width parser refused to size (v0/negative/unknown "
                "selector): %s; zero-width selectors=%d; kernels affected: %s | "
                "unparsable is NOT zero (I06)" % (
                    unp, ",".join("%s=%d" % t for t in worst[:5]),
                    module["zero_width"],
                    ",".join(sorted({k for k in names
                                     if kernels[k]["width_unparsed"]
                                     or kernels[k]["zero_width"]})[:5]) or "-"))
    else:
        led.add(tag, "PASS",
                "%d/%d memory sites classified by class and width, 0 unparsable, 0 "
                "zero-width selectors" % (module["mem_sites"], module["mem_sites"]))


def owe_kernels(led, kernels, args):
    """§0.8: every --require tag the row owes gets a line, MISS when absent."""
    for name in args.require:
        k = kernels.get(name)
        if k is None:
            led.add("KERNEL_%s" % name.upper(), "MISS", "not defined in the PTX")
            continue
        bits = ["vregs=%d" % k["vregs"], "smem=%d" % k["smem_bytes"],
                "local_frame=%d" % k["local_frame_bytes"]]
        led.add("KERNEL_%s" % name.upper(), "PASS", " ".join(bits))
        led.add("KERNEL_%s_WIDTH" % name.upper(),
                "PASS" if _kmax(k) >= args.expect_load_width_bytes else
                ("MISS" if (k["width_unparsed"] or k["zero_width"]) else "FAIL"),
                "ld+cp.async %s B/lane widest=%d (floor %d) | st %s | atomics %s | "
                "spill %s | non-DRAM %s | unparsable=%d zero-width=%d"
                % (hist_text(hist_sum(k["load_hist"], k["async_hist"])), _kmax(k),
                   args.expect_load_width_bytes, hist_text(k["store_hist"]),
                   hist_text(k["atomic_hist"]), hist_text(k["spill_hist"]),
                   hist_text(k["other_mem_hist"]), sum(k["width_unparsed"].values()),
                   k["zero_width"]))
        if k["ptxas"]:
            q = k["ptxas"]
            led.add("KERNEL_%s_ALLOC" % name.upper(),
                    "PASS" if q["provenance"] == "fresh" else "MISS",
                    "regs=%s frame=%s spill_stores=%s spill_loads=%s smem=%s "
                    "barriers=%s prov=%s log=%s%s"
                    % (q["regs"], q["frame_bytes"], q["spill_store_bytes"],
                       q["spill_load_bytes"], q["smem_bytes"], q["barriers"],
                       q["provenance"], q["log"],
                       "" if q["provenance"] == "fresh"
                       else " — stale join is never a verdict (§0.8)"))
        else:
            led.add("KERNEL_%s_ALLOC" % name.upper(), "MISS",
                    "no ptxas -v record defines this kernel; allocated regs/frame/"
                    "spill are unknown, never zero")


# -------------------------------------------------------------------- tables

SORTS = {"smem": lambda k: -k["smem_bytes"],
         "vregs": lambda k: -k["vregs"],
         "frame": lambda k: -k["local_frame_bytes"],
         "name": lambda k: k["name"],
         "width": lambda k: -_kmax(k),
         "regs": lambda k: -(k["ptxas"]["regs"] or 0) if k["ptxas"] else 1,
         "spill": lambda k: -(k["ptxas"]["spill_store_bytes"] or 0) if k["ptxas"] else 1}


def row_of(k):
    p = k["ptxas"] or {}
    return {
        "kernel": k["name"],
        "vregs": k["vregs"],
        "vregs_by_type": k["vregs_by_type"],
        "ptx_smem_bytes": k["smem_bytes"],
        "ptx_smem_objects": sorted(k["smem_objects"]),
        "ptx_local_frame_bytes": k["local_frame_bytes"],
        "ptx_local_stores": k["local_stores"],
        "ptx_local_loads": k["local_loads"],
        "params": k["params"],
        "instructions": k["instructions"],
        "ld_width_hist": dict(sorted(hist_sum(k["load_hist"], k["async_hist"]).items(),
                                      key=lambda kv: -kv[0])),
        "ld_max_bytes_per_lane": _kmax(k),
        "st_width_hist": dict(sorted(k["store_hist"].items(), key=lambda kv: -kv[0])),
        "atomic_hist": dict(k["atomic_hist"]),
        "spill_width_hist": dict(k["spill_hist"]),
        "non_dram_width_hist": dict(k["other_mem_hist"]),
        "width_unparsed": dict(k["width_unparsed"]),
        "unparsed_sites": sum(k["width_unparsed"].values()),
        "zero_width_sites": k["zero_width"],
        "mem_sites": k["mem_sites"],
        "maxntid": k["maxntid"],
        "reqntid": k["reqntid"],
        "maxnreg": k["maxnreg"],
        "ptxas_regs": p.get("regs"),
        "ptxas_frame_bytes": p.get("frame_bytes"),
        "ptxas_spill_store_bytes": p.get("spill_store_bytes"),
        "ptxas_spill_load_bytes": p.get("spill_load_bytes"),
        "ptxas_smem_bytes": p.get("smem_bytes"),
        "ptxas_barriers": p.get("barriers"),
        "ptxas_provenance": p.get("provenance"),
        "ptxas_log": p.get("log"),
    }


def print_table(rows, args, out):
    if args.format == "tsv":
        cols = ["kernel", "vregs", "ptx_smem_bytes", "ptx_local_frame_bytes",
                "ld_max_bytes_per_lane", "ld_width_hist", "st_width_hist",
                "unparsed_sites", "zero_width_sites",
                "ptxas_regs", "ptxas_frame_bytes", "ptxas_spill_store_bytes",
                "ptxas_spill_load_bytes", "ptxas_smem_bytes", "ptxas_provenance"]
        out.write("\t".join(cols) + "\n")
        for r in rows:
            out.write("\t".join(
                "" if r[c] is None else
                (hist_text(r[c]) if isinstance(r[c], dict) else str(r[c]))
                for c in cols) + "\n")
        return
    hdr = ("%-46s %7s %9s %8s %5s %26s %6s %7s %7s %7s %6s %s"
           % ("kernel", "vregs", "smem", "frame", "ldB", "ld width B/lane:count",
              "regs", "sframe", "sst", "sld", "bsmem", "prov"))
    out.write(hdr + "\n" + "-" * len(hdr) + "\n")
    for r in rows:
        out.write("%-46s %7d %9d %8d %5s %26s %6s %7s %7s %7s %6s %s\n" % (
            r["kernel"][:46], r["vregs"], r["ptx_smem_bytes"],
            r["ptx_local_frame_bytes"],
            r["ld_max_bytes_per_lane"] or "-",
            hist_text(r["ld_width_hist"])[:26],
            "-" if r["ptxas_regs"] is None else r["ptxas_regs"],
            "-" if r["ptxas_frame_bytes"] is None else r["ptxas_frame_bytes"],
            "-" if r["ptxas_spill_store_bytes"] is None else r["ptxas_spill_store_bytes"],
            "-" if r["ptxas_spill_load_bytes"] is None else r["ptxas_spill_load_bytes"],
            "-" if r["ptxas_smem_bytes"] is None else r["ptxas_smem_bytes"],
            r["ptxas_provenance"] or "none"))


# ------------------------------------------------------------------ selftest

FIXTURE_PTX = """
.version 8.7
.target sm_120a
.address_size 64

	// .globl\talpha // -- Begin function alpha
.visible .shared .align 4 .b8 __shared_mem_ffeb9873ef17ebb6_1[49152];
.visible .shared .align 16 .b8 __shared_mem_ffeb9873ef17ebb6_2[1024];
.visible .shared .align 4 .b8 __shared_mem_ffeb9873ef17ebb6_3[64];
.visible .shared .align 4 .b8 __shared_mem_ffeb9873ef17ebb6_9[7];

.visible .entry alpha(
	.param .u64 .ptr .align 1 alpha_param_0,
	.param .u32 alpha_param_1
)
.maxntid 256, 1, 1
{
	.reg .pred \t%p<3>;
	.reg .b32 \t%r<204>;
	.reg .b64 \t%rd<10>;
	.local .align 4 .b8 \t__local_depot7[64];
	mov.b32 \t%r1, __shared_mem_ffeb9873ef17ebb6_1;
	ld.global.v8.b32 \t{%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9}, [%rd1];
	ld.global.nc.v4.u32 \t{%r10, %r11, %r12, %r13}, [%rd2];
	ld.global.L1::no_allocate.v4.f32 \t{%f1, %f2, %f3, %f4}, [%rd3];
	ld.global.b64 \t%rd4, [%rd5];
	ld.v2.b64 \t{%rd6, %rd7}, [%rd5];
	st.global.v8.b32 \t[%rd8], {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9};
	cp.async.cg.shared.global \t[%r14], [%rd9], 16;
	cp.async.commit_group;
	atom.relaxed.gpu.global.add.u32 \t%r15, [%rd9], 1;
	red.global.add.f64 \t[%rd9], %fd1;
	ld.shared.b32 \t%r16, [%r1];
	ld.param.b64 \t%rd10, [param_0];
	st.local.b32 \t[%r1], 0;
	st.local.b32 \t[%r1+4], 0;
	ld.local.b32 \t%r2, [%r1];
	ret;
}
	// -- End function

	// .globl\tbeta // -- Begin function beta
.visible .entry beta(
	.param .u64 .ptr .align 1 beta_param_0
)
.reqntid 32, 1, 1
{
	.reg .b32 \t%r<8>;
	mov.b32 \t%r1, __shared_mem_ffeb9873ef17ebb6_3;
	ld.global.b32 \t%r2, [%rd1];
	ld.global.b32 \t%r3, [%rd2];
	ld.shared.b32 \t%r2, [__shared_mem_ffeb9873ef17ebb6_3+8];
	ld.shared.b32 \t%r3, [__shared_mem_ffeb9873ef17ebb6_2];
	st.global.b8 \t[%rd3], %r1;
	ret;
}
	// -- End function

	// .globl\tgamma // -- Begin function gamma
.visible .entry gamma(
	.param .u64 .ptr .align 1 gamma_param_0
)
{
	.reg .b64 \t%rd<4>;
	ret;
}
	// -- End function
"""

# The three synthetic records the row owes (I06's lesson: unparsable is not zero,
# absence is FAIL).  Each is a complete PTX module; the census must grade them
# differently, and a fourth one proves the provenance refusal.
FIXTURE_WIDE = FIXTURE_PTX                      # clause PRESENT (alpha has v8)
FIXTURE_NO_GLOBAL = """
.version 8.7
.target sm_120a
.address_size 64

	// .globl\tnog // -- Begin function nog
.visible .entry nog(
	.param .u64 .ptr .align 1 nog_param_0
)
.maxntid 256, 1, 1
{
	.reg .b32 \t%r<8>;
	ld.shared.b32 \t%r1, [%r2];
	st.shared.b32 \t[%r2], %r1;
	bar.sync \t0, 256;
	ret;
}
	// -- End function
"""
FIXTURE_NARROW_ONLY = """
.version 8.7
.target sm_120a
.address_size 64

	// .globl\tnarrow // -- Begin function narrow
.visible .entry narrow(
	.param .u64 .ptr .align 1 narrow_param_0
)
.maxntid 256, 1, 1
{
	.reg .b32 \t%r<8>;
	.reg .b64 \t%rd<8>;
	ld.global.b32 \t%r1, [%rd1];
	ld.global.b64 \t%rd2, [%rd3];
	st.global.b32 \t[%rd4], %r1;
	ret;
}
	// -- End function
"""
FIXTURE_ZERO_WIDTH = """
.version 8.7
.target sm_120a
.address_size 64

	// .globl\tbroken // -- Begin function broken
.visible .entry broken(
	.param .u64 .ptr .align 1 broken_param_0
)
.maxntid 256, 1, 1
{
	.reg .b32 \t%r<8>;
	.reg .b64 \t%rd<8>;
	ld.global.v0.b32 \t%r1, [%rd1];
	ld.global.v8.b33 \t{%r2, %r3}, [%rd2];
	ld.global.xyz \t%r4, [%rd3];
	ret;
}
	// -- End function
"""

FIXTURE_PTXAS_LOG = """ptxas info    : 380 bytes gmem
ptxas info    : Compiling entry function 'alpha' for 'sm_120a'
ptxas info    : Function properties for alpha
    80 bytes stack frame, 12 bytes spill stores, 12 bytes spill loads
ptxas info    : Used 128 registers, used 1 barriers, 49152 bytes smem
ptxas info    : Compiling entry function 'beta' for 'sm_120a'
ptxas info    : Function properties for beta
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 10 registers, used 0 barriers, 1088 bytes smem
"""


def width_selftest(led, td):
    """The three synthetic records the row owes, plus the provenance refusal.

    Each fixture is graded end-to-end through width_verdicts() and the RESULT of
    every owed tag is compared: a census that prints a number for all four and
    calls them equal has not distinguished anything, which is defect #71.
    """
    base = build_parser().parse_args([])
    cases = [
        # (name, ptx text, source mtime relative to the PTX, expected results)
        ("wide-present", FIXTURE_WIDE, "old",
         {"PTX_CENSUS_STALE_PTX": "PASS", "PTX_CENSUS_LOAD_WIDTH": "PASS",
          "PTX_CENSUS_LOAD_WIDTH_WIDEST": "PASS",
          "PTX_CENSUS_LOAD_WIDTH_UNPARSED": "PASS"}),
        ("global-clause-absent", FIXTURE_NO_GLOBAL, "old",
         {"PTX_CENSUS_STALE_PTX": "PASS", "PTX_CENSUS_LOAD_WIDTH": "FAIL",
          "PTX_CENSUS_LOAD_WIDTH_WIDEST": "FAIL",
          # the parser DID recognise the shared traffic here: absence of the
          # DRAM clause is graded by the clause's own tag, not by the grammar tag
          "PTX_CENSUS_LOAD_WIDTH_UNPARSED": "PASS"}),
        ("narrow-only-real-zeros", FIXTURE_NARROW_ONLY, "old",
         {"PTX_CENSUS_LOAD_WIDTH": "PASS",
          "PTX_CENSUS_LOAD_WIDTH_WIDEST": "FAIL",
          "PTX_CENSUS_LOAD_WIDTH_UNPARSED": "PASS"}),
        ("zero-width-unparsable", FIXTURE_ZERO_WIDTH, "old",
         {"PTX_CENSUS_LOAD_WIDTH": "FAIL",
          "PTX_CENSUS_LOAD_WIDTH_WIDEST": "FAIL",
          "PTX_CENSUS_LOAD_WIDTH_UNPARSED": "FAIL"}),
        ("wide-present-stale-artefact", FIXTURE_WIDE, "new",
         {"PTX_CENSUS_STALE_PTX": "FAIL", "PTX_CENSUS_LOAD_WIDTH": "PASS",
          "PTX_CENSUS_LOAD_WIDTH_WIDEST": "MISS",
          "PTX_CENSUS_LOAD_WIDTH_UNPARSED": "PASS"}),
    ]
    all_ok = True
    for name, text, srcwhen, expect in cases:
        d = os.path.join(td, "fx-" + name.replace("_", "-"))
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "m.ptx")
        with open(p, "w") as fh:
            fh.write(text)
        src = os.path.join(d, "rustgpu", "src")
        os.makedirs(src, exist_ok=True)
        s = os.path.join(src, "k.rs")
        with open(s, "w") as fh:
            fh.write("pub const FUSED_CTAS: u32 = 376;\n")
        now = time.time()
        os.utime(p, (now - 100, now - 100))
        os.utime(s, (now + 100, now + 100) if srcwhen == "new"
                 else (now - 200, now - 200))
        ks, mod = parse_ptx(p)
        prov = sources_provenance(p, [src], (".rs",))
        args = base
        l2 = Ledger()
        width_verdicts(l2, ks, mod, args, prov)
        got = {}
        for line in l2.lines:
            parts = line.split(" ", 2)
            got[parts[0]] = parts[1]
        want = {t: r for t, r in got.items() if t in expect}
        ok = want == expect and (prov["state"] == ("stale" if srcwhen == "new"
                                                   else "fresh"))
        all_ok = all_ok and ok
        led.add("SELFTEST_WIDTH_" + name.upper().replace("_", "-")[:28],
                "PASS" if ok else "FAIL",
                "state=%s skew=%s expected %s got %s :: %s" % (
                    prov["state"], prov["skew_s"], expect, got,
                    " | ".join(l2.lines[:1])[:150]))
    # the selector table itself, asserted rather than assumed
    sel = {
        "ld.global.v8.b32": 32, "ld.global.v4.f32": 16, "ld.global.nc.v4.u32": 16,
        "ld.global.L1::no_allocate.v4.u32": 16, "ld.global.b32": 4,
        "ld.global.b64": 8, "st.global.b8": 1, "ld.v2.b64": 16,
        "atom.relaxed.gpu.global.add.u32": 4, "red.global.add.f64": 8,
    }
    bad = {op: (mem_width(op, "[]"), want)
           for op, want in sel.items() if mem_width(op, "[%r1], [%rd1], 16;")[0] != want}
    led.add("SELFTEST_WIDTH_SELECTOR", "PASS" if not bad else "FAIL",
            "%d/%d selectors sized by hand; classes %s" % (
                len(sel) - len(bad), len(sel),
                ",".join("%s=%s" % (op, mem_class(op)) for op in
                         ("ld.global.v8.b32", "ld.shared.b32", "ld.local.b32",
                          "cp.async.cg.shared.global", "st.global.v8.b32"))))
    cls_bad = [op for op, want in (("ld.shared.b32", "other_mem"),
                                   ("ld.local.b32", "spill"),
                                   ("cp.async.cg.shared.global", "async"),
                                   ("ld.global.b32", "load"),
                                   ("st.global.v4.f32", "store"),
                                   ("ld.b32", "load"))
               if mem_class(op) != want]
    led.add("SELFTEST_WIDTH_CLASSES", "PASS" if not cls_bad else "FAIL",
            "DRAM vs shared vs spill split %s" % (cls_bad or "agrees"))
    return all_ok


def selftest(led):
    """Parse synthetic artefacts and assert every metric on BOTH sides."""
    import time
    checks = []

    def expect(tag, cond, detail):
        checks.append(cond)
        led.add("SELFTEST_" + tag, "PASS" if cond else "FAIL", detail)

    with tempfile.TemporaryDirectory(prefix="ptx_census_selftest-") as td:
        ptx = os.path.join(td, "fixture.ptx")
        with open(ptx, "w") as fh:
            fh.write(FIXTURE_PTX)
        logs = os.path.join(td, "ptxas")
        os.makedirs(logs)
        with open(os.path.join(logs, "aaaa.ptxas.log"), "w") as fh:
            fh.write(FIXTURE_PTXAS_LOG)
        os.utime(os.path.join(logs, "aaaa.ptxas.log"), (time.time() + 5,) * 2)

        ks, mod = parse_ptx(ptx)
        expect("ENTRIES", sorted(ks) == ["alpha", "beta", "gamma"],
               "fixture entries %s" % sorted(ks))
        expect("TARGET", mod["target"] == "sm_120a" and mod["version"] == "8.7",
               "target=%s version=%s" % (mod["target"], mod["version"]))
        a = ks["alpha"]
        expect("VREGS", a["vregs"] == 217 and a["vregs_by_type"] == {"pred": 3, "b32": 204, "b64": 10},
               "alpha vregs %d %s" % (a["vregs"], a["vregs_by_type"]))
        expect("SMEM_ALPHA", a["smem_bytes"] == 49152, "alpha smem %d" % a["smem_bytes"])
        b = ks["beta"]
        expect("SMEM_BETA_DEDUPE", b["smem_bytes"] == 1088 and len(b["smem_objects"]) == 2,
               "beta smem %d objects %d (referenced twice, counted once)"
               % (b["smem_bytes"], len(b["smem_objects"])))
        expect("SMEM_UNREFERENCED", "__shared_mem_ffeb9873ef17ebb6_9" in mod["shared_objects"]
               and ks["gamma"]["smem_bytes"] == 0,
               "module declares 4 objects, gamma references none -> 0 not missing")
        expect("LOCAL_FRAME", a["local_frame_bytes"] == 64 and a["local_stores"] == 2
               and a["local_loads"] == 1 and ks["beta"]["local_frame_bytes"] == 0,
               "alpha depot 64 B, 2 st.local, 1 ld.local")
        expect("SHAPES", a["maxntid"] == (256, 1, 1) and b["reqntid"] == (32, 1, 1)
               and ks["gamma"]["maxntid"] is None,
               "alpha .maxntid / beta .reqntid / gamma unstamped")
        expect("PARAMS", a["params"] == 2 and b["params"] == 1,
               "alpha %d beta %d params" % (a["params"], b["params"]))
        expect("MAXNREG_CLEAN", mod["maxnreg_sites"] == 0, "fixture has no .maxnreg")

        recs, newest, nlogs = parse_ptxas_logs(logs)
        expect("PTXAS_LOG_COUNT", nlogs == 1 and newest is not None, "%d log parsed" % nlogs)
        expect("PTXAS_ALPHA", recs["alpha"]["regs"] == 128 and recs["alpha"]["frame_bytes"] == 80
               and recs["alpha"]["spill_store_bytes"] == 12
               and recs["alpha"]["spill_load_bytes"] == 12
               and recs["alpha"]["smem_bytes"] == 49152,
               "alpha regs/frame/spill/smem from the verbose log")
        expect("PTXAS_BETA_ZERO", recs["beta"]["regs"] == 10 and recs["beta"]["frame_bytes"] == 0
               and recs["beta"]["spill_store_bytes"] == 0,
               "beta is a real zero, not an absence")
        callee_logs = os.path.join(td, "callee_ptxas")
        os.makedirs(callee_logs)
        callee_log = FIXTURE_PTXAS_LOG.replace(
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            "    1152 bytes stack frame, 1408 bytes spill stores, 3884 bytes spill loads\n"
            "ptxas info    : Function properties for callee_draft\n"
            "    0 bytes stack frame, 240 bytes spill stores, 1272 bytes spill loads",
        )
        with open(os.path.join(callee_logs, "callee.ptxas.log"), "w") as fh:
            fh.write(callee_log)
        crecs, _, _ = parse_ptxas_logs(callee_logs)
        expect("PTXAS_CALLEE_SPILL",
               crecs["beta"]["frame_bytes"] == 1152
               and crecs["beta"]["spill_store_bytes"] == 1408
               and crecs["beta"]["spill_load_bytes"] == 3884
               and crecs["beta"]["callee_spill_store_bytes"] == 240
               and crecs["beta"]["callee_spill_load_bytes"] == 1272,
               "callee spills preserved alongside entry frame")

        # Verify --max-fused-smem-bytes 24576 and --max-spill-bytes 0 entry+callee checks
        fused_ptx = os.path.join(td, "fused_gate.ptx")
        fused_ptx_src = """
.version 8.7
.target sm_120a
.address_size 64
.visible .shared .align 4 .b8 __shared_mem_fused_ok[24576];
.visible .shared .align 4 .b8 __shared_mem_fused_over[24580];
.visible .shared .align 4 .b8 __shared_mem_fused_wide[49152];
.visible .entry fused_ok() .maxntid 256, 1, 1 {
\t.reg .b32 %r<4>;
\tmov.b32 %r1, __shared_mem_fused_ok;
\tld.global.v8.b32 {%r1,%r2,%r3,%r4,%r1,%r2,%r3,%r4}, [%r1];
\tret;
}
.visible .entry fused_verify() .maxntid 256, 1, 1 {
\t.reg .b32 %r<4>;
\tmov.b32 %r1, __shared_mem_fused_wide;
\tld.global.v8.b32 {%r1,%r2,%r3,%r4,%r1,%r2,%r3,%r4}, [%r1];
\tret;
}
.visible .entry fused_over() .maxntid 256, 1, 1 {
\t.reg .b32 %r<4>;
\tmov.b32 %r1, __shared_mem_fused_over;
\tld.global.v8.b32 {%r1,%r2,%r3,%r4,%r1,%r2,%r3,%r4}, [%r1];
\tret;
}
"""
        with open(fused_ptx, "w") as fh:
            fh.write(fused_ptx_src)
        fused_logs = os.path.join(td, "fused_ptxas")
        os.makedirs(fused_logs)
        fused_log_src = """ptxas info    : Compiling entry function 'fused_ok' for 'sm_120a'
ptxas info    : Function properties for fused_ok
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, used 3 barriers, 24576 bytes smem
ptxas info    : Compiling entry function 'fused_verify' for 'sm_120a'
ptxas info    : Function properties for fused_verify
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, used 3 barriers, 49152 bytes smem
ptxas info    : Compiling entry function 'fused_over' for 'sm_120a'
ptxas info    : Function properties for fused_over
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Function properties for callee_draft_round
    0 bytes stack frame, 240 bytes spill stores, 1272 bytes spill loads
ptxas info    : Used 128 registers, used 3 barriers, 24580 bytes smem
"""
        fused_log_path = os.path.join(fused_logs, "fused.ptxas.log")
        with open(fused_log_path, "w") as fh:
            fh.write(fused_log_src)
        os.utime(fused_log_path, (time.time() + 10,) * 2)
        fks, fmod = parse_ptx(fused_ptx)
        frecs, fnewest, fnlogs = parse_ptxas_logs(fused_logs)
        fst, fdt, fmiss, fext = join(fks, frecs, os.path.getmtime(fused_ptx), fnewest)
        fargs = build_parser().parse_args([
            "--allow-non-canonical", "--max-spill-bytes", "0", "--max-fused-smem-bytes", "24576",
        ])
        fled = Ledger()
        verdicts(fled, fks, fmod, fst, fdt, fmiss, fext, fargs, os.path.getmtime(fused_ptx), fnlogs)
        fver = {line.split(" ", 2)[0]: line.split(" ", 2)[1] for line in fled.lines}
        expect("FUSED_SMEM_OVER_FAIL",
               fver.get("PTX_CENSUS_SMEM_BUDGET") == "PASS"
               and fver.get("PTX_CENSUS_FUSED_SMEM_BUDGET") == "FAIL",
               "24580 B fused_* fails 24576 B fused cap even under 49152 B legacy cap")
        expect("CALLEE_SPILL_ZERO_FAIL",
               fver.get("PTX_CENSUS_PTXAS_SPILL") == "FAIL",
               "--max-spill-bytes 0 catches callee-only spill stores/loads")
        # Clean entry+callee (0/0/0) within 24576 B passes both
        del fks["fused_over"]
        del frecs["fused_over"]
        fmod["shared_objects"].pop("__shared_mem_fused_over", None)
        fargs_ok = build_parser().parse_args([
            "--allow-non-canonical", "--max-spill-bytes", "0", "--max-fused-smem-bytes", "24576",
        ])
        fled_ok = Ledger()
        verdicts(fled_ok, fks, fmod, fst, fdt, [], [], fargs_ok, os.path.getmtime(fused_ptx), fnlogs)
        fver_ok = {line.split(" ", 2)[0]: line.split(" ", 2)[1] for line in fled_ok.lines}
        expect("FUSED_ZERO_SPILL_PASS",
               fver_ok.get("PTX_CENSUS_FUSED_SMEM_BUDGET") == "PASS"
               and fver_ok.get("PTX_CENSUS_LOCAL_FRAME") == "PASS"
               and fver_ok.get("PTX_CENSUS_PTXAS_SPILL") == "PASS"
               and fver_ok.get("PTX_CENSUS_PTXAS_FRAME") == "PASS",
               "24576 B fused_* with 0/0/0 entry+callee and 0 .local passes default zero-spill gate")
        # Canonical 10-entry gate rejects synthetic non-canonical fixtures by default
        fargs_canon = build_parser().parse_args([])
        fled_canon = Ledger()
        verdicts(fled_canon, fks, fmod, fst, fdt, [], [], fargs_canon, os.path.getmtime(fused_ptx), fnlogs)
        fver_canon = {line.split(" ", 2)[0]: line.split(" ", 2)[1] for line in fled_canon.lines}
        expect("CANONICAL_SET_GATE",
               fver_canon.get("PTX_CENSUS_CANONICAL_ENTRIES") == "FAIL"
               and fargs_canon.max_spill_bytes == 0,
               "default census enforces 0 B spill cap and rejects non-canonical PTX entry sets")
        state, detail, missing, extra = join(ks, recs, os.path.getmtime(ptx), newest)
        expect("JOIN_FRESH", state == "fresh" and missing == ["gamma"] and extra == [],
               "state=%s missing=%s extra=%s" % (state, missing, extra))

        # the negative half: a surgery-bearing PTX must NOT read as clean
        bad = os.path.join(td, "surgery.ptx")
        with open(bad, "w") as fh:
            fh.write(FIXTURE_PTX.replace(".maxntid 256, 1, 1",
                                         ".maxntid 256, 1, 1\n.maxnreg 80"))
        ks2, mod2 = parse_ptx(bad)
        expect("MAXNREG_DETECTED", mod2["maxnreg_sites"] == 1
               and mod2["maxnreg_values"] == [80] and ks2["alpha"]["maxnreg"] == 80,
               "injected .maxnreg 80 detected: %d sites %s"
               % (mod2["maxnreg_sites"], mod2["maxnreg_values"]))

        # and a stale log must degrade to MISS, never to a current number
        old = os.path.join(td, "stale_logs")
        os.makedirs(old)
        with open(os.path.join(old, "bbbb.ptxas.log"), "w") as fh:
            fh.write(FIXTURE_PTXAS_LOG)
        os.utime(ptx, (time.time() + 60,) * 2)
        st, dt, miss2, extra2 = join(ks, recs, os.path.getmtime(ptx), os.path.getmtime(
            os.path.join(old, "bbbb.ptxas.log")))
        expect("JOIN_STALE", st == "stale" and "predates" in dt, "state=%s %s" % (st, dt))

        # ---- the width census (#71) on the same fixture
        expect("WIDTH_ALPHA_HIST", a["load_hist"] == {32: 1, 16: 3, 8: 1}
               and _kmax(a) == 32,
               "alpha ld histogram %s max %d (the v8 rung must read as 32 B/lane)"
               % (hist_text(a["load_hist"]), _kmax(a)))
        expect("WIDTH_BETA_NARROW", ks["beta"]["load_hist"] == {4: 2}
               and _kmax(ks["beta"]) == 4,
               "beta ld %s max %d (8 B and narrower is a REAL small number, "
               "not an absence)" % (hist_text(ks["beta"]["load_hist"]),
                                   _kmax(ks["beta"])))
        expect("WIDTH_GAMMA_ABSENT", ks["gamma"]["load_hist"] == {}
               and _kmax(ks["gamma"]) == 0 and ks["gamma"]["mem_sites"] == 0,
               "gamma has no memory site at all: hist empty, not a zero-width rung")
        expect("WIDTH_CLASSES", a["store_hist"] == {32: 1}
               and a["async_hist"] == {16: 1}
               and a["atomic_hist"] == {4: 1, 8: 1}
               and a["spill_hist"] == {4: 3}
               and a["other_mem_hist"] == {4: 1, 8: 1},
               "store %s async %s atomic %s spill %s non-DRAM %s -- spill and shared "
               "must never leak into the DRAM histogram"
               % (hist_text(a["store_hist"]), hist_text(a["async_hist"]),
                  hist_text(a["atomic_hist"]), hist_text(a["spill_hist"]),
                  hist_text(a["other_mem_hist"])))
        expect("WIDTH_DRAIN_NOT_A_SITE", a["async_hist"] == {16: 1}
               and mem_class("cp.async.commit_group") == "drain",
               "cp.async.commit_group is a drain, not a second 16 B transfer "
               "(async hist %s)" % hist_text(a["async_hist"]))
        expect("WIDTH_MODULE_TOTALS", mod["mem_sites"] == 19
               and sum(mod["load_hist"].values()) == 7
               and mod["zero_width"] == 0 and mod["width_unparsed"] == {},
               "module: %d memory sites, %d DRAM loads, 0 unparsable, 0 zero-width "
               % (mod["mem_sites"], sum(mod["load_hist"].values())))
        all_ok = width_selftest(led, td)
        checks.append(all_ok)

    expect("ALL", all(checks), "%d/%d fixture checks" % (sum(checks), len(checks)))
    return all(checks)


# --------------------------------------------------------------------- main


def build_parser():
    ap = argparse.ArgumentParser(
        description="per-kernel regs/spills/frame/SMEM census from the BUILT PTX "
                    "(read-only: never invokes ptxas, cargo, rustc or build-rustgpu.sh)")
    ap.add_argument("--ptx", default=None, help="PTX path (default %s)" % DEFAULT_PTX)
    ap.add_argument("--logs", default=None, help="ptxas -v log dir (default %s)" % DEFAULT_LOGS)
    ap.add_argument("--format", choices=("text", "tsv", "json"), default="text")
    ap.add_argument("--sort", choices=tuple(SORTS), default="smem")
    ap.add_argument("--top", type=int, default=0, help="limit rows (0 = all)")
    ap.add_argument("--kernel", action="append", default=[], help="filter to these kernels")
    ap.add_argument("--require", action="append", default=[],
                    help="kernel tags this run OWES (MISS if absent from the PTX)")
    ap.add_argument("--expect-entries", type=int, default=None)
    ap.add_argument("--max-regs", type=int, default=128,
                    help="register cap for the joined ptxas census (device shape: 128)")
    ap.add_argument("--max-spill-bytes", type=int, default=0,
                    help="strict zero-spill/zero-frame cap (0 B across all surviving fused entries)")
    ap.add_argument("--allow-non-canonical", action="store_true",
                    help="skip the canonical 10-entry fused PTX set check (synthetic fixtures only)")
    ap.add_argument("--max-smem-bytes", type=int, default=49152,
                    help="per-CTA static SMEM budget (FANOUT-STACK-109 §1: 49 152 B)")
    ap.add_argument("--max-fused-smem-bytes", type=int, default=24576,
                    help="per-CTA static SMEM budget for single-row fused_* entries (SH_F32=6144 -> 24576 B)")
    ap.add_argument("--max-fused-wide-smem-bytes", type=int, default=49152,
                    help="per-CTA static SMEM budget for multi-row fused_* entries (SH+SH_VERIFY_EXT -> 49152 B)")
    ap.add_argument("--expect-load-width-bytes", type=int, default=32,
                    help="the load rung the widest-rung verdict demands (task #71: "
                         "32 B/lane is one ld.global.v8.b32)")
    ap.add_argument("--sources", action="append", default=[],
                    help="source tree(s) the PTX is provenance-checked against "
                         "(default rustgpu/src and rustgpu/kernel_ptx under the repo)")
    ap.add_argument("--allow-stale-ptx", action="store_true",
                    help="grade a stale artefact anyway; PTX_CENSUS_STALE_PTX still "
                         "FAILs and the widest-rung leg says it was admitted")
    ap.add_argument("--no-verdict", action="store_true", help="suppress TAG RESULT lines")
    ap.add_argument("--output", default="-", help="table destination")
    ap.add_argument("--selftest", action="store_true",
                    help="parse synthetic fixture artefacts and assert the census")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.selftest:
        led = Ledger()
        ok = selftest(led)
        led.add("SELFTEST", "PASS" if ok else "FAIL", "fixture census assertions")
        if not args.no_verdict:
            led.emit()
        return 0 if ok else 1

    root = REPO_ROOT
    ptx = args.ptx or os.path.join(root, DEFAULT_PTX)
    logs = args.logs or os.path.join(root, DEFAULT_LOGS)
    if not os.path.isfile(ptx):
        sys.stderr.write("ptx_census: PTX not found: %s\n" % ptx)
        return 2
    if not os.path.getsize(ptx):
        sys.stderr.write("ptx_census: PTX is empty: %s\n" % ptx)
        return 2

    kernels, module = parse_ptx(ptx)
    records, newest_log_mtime, log_count = parse_ptxas_logs(logs)
    state, detail, missing, extra = join(kernels, records, os.path.getmtime(ptx),
                                         newest_log_mtime)
    src_dirs = args.sources or [os.path.join(root, "rustgpu", "src")]
    src_dirs = [d for d in src_dirs if os.path.isdir(d)] or \
        [os.path.join(root, "rustgpu", "src")]
    prov = sources_provenance(ptx, src_dirs, (".rs",))

    out = sys.stdout if args.output == "-" else open(args.output, "w")
    names = sorted(kernels)
    if args.kernel:
        names = [n for n in names if n in set(args.kernel)]
    rows = [row_of(kernels[n]) for n in names]
    rows.sort(key=lambda r: (SORTS[args.sort](kernels[r["kernel"]]), r["kernel"]))
    if args.top:
        rows = rows[:args.top]

    if args.format == "json":
        json.dump({"ptx": {k: v for k, v in module.items()},
                   "ptxas_state": state, "ptxas_detail": detail,
                   "ptxas_logs": log_count,
                   "provenance_vs_sources": prov,
                   "load_width": {"hist": {str(b): c for b, c in
                                           sorted(hist_sum(module["load_hist"],
                                                            module["async_hist"]
                                                            ).items(), reverse=True)},
                                  "unparsable": module["width_unparsed"],
                                  "zero_width_sites": module["zero_width"],
                                  "floor_bytes": args.expect_load_width_bytes},
                   "ptx_only_kernels": missing, "log_only_kernels": extra,
                   "kernels": [row_of(kernels[n]) for n in sorted(kernels)]},
                  out, indent=1, sort_keys=True)
        out.write("\n")
    else:
        wide = hist_sum(module["load_hist"], module["async_hist"])
        out.write("# PTX census %s (%d B, %d kernels) target=%s | ptxas join=%s "
                  "(%d logs) | ld width %s | provenance vs sources=%s "
                  "(ptx %s, newest src %s)\n"
                  % (module["path"], module["bytes"], len(kernels), module["target"],
                     state, log_count, hist_text(wide), prov["state"],
                     prov["ptx_stamp"], prov["src_stamp"]))
        print_table(rows, args, out)
    if out is not sys.stdout:
        out.close()

    led = Ledger()
    verdicts(led, kernels, module, state, detail, missing, extra, args,
             os.path.getmtime(ptx), log_count)
    width_verdicts(led, kernels, module, args, prov)
    owe_kernels(led, kernels, args)
    if not args.no_verdict:
        # a JSON table on stdout must stay parseable: verdicts go to stderr there
        led.emit(sys.stderr if (args.format == "json" and args.output == "-") else sys.stdout)
    return 1 if led.dirty() else 0


if __name__ == "__main__":
    sys.exit(main())
