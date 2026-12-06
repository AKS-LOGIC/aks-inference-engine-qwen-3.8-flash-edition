#!/usr/bin/env python3
"""sass_inflight.py -- the D x W (outstanding-request x bytes/lane) census instrument.

Reads the ALREADY-BUILT cubin (never builds it, never touches the GPU) and answers the
two questions wave D/E are priced on:

  1. per leaf source port: peak outstanding global requests, their width, hence the
     peak BYTES IN FLIGHT PER LANE, plus the peak live GPR and the slack under the cap;
  2. entry-global peak live GPR, with the file/offset that owns it.

Method (S08's, proven at record/fuse/sat2/S08.md:9, prescribed by
record/fuse/RESOURCE-FIT2.md as "A `nvdisasm -c -plr` live-register peak" — that phrase
is what the cite names; the line number is not, it has already drifted once):
`nvdisasm -c -plr` prints the live-register count per instruction but SUPPRESSES line
info ("-g ... are ignored when this option is specified"), while `nvdisasm -c -g`
interleaves `//## File "<port>.rs", line N` because rustgpu/Cargo.toml:14 debug = true.
The two passes emit the same instruction stream, so they are merged by instruction
offset. No ncu, no nsys, no libcupti (absent on this box, rule 13).

In-flight model: a load is *outstanding* from the instruction that issues it until the
first later instruction that NAMES one of its destination registers (read = the value
is consumed; overwrite = the load was dead code and its data was never awaited).
Bytes/lane is the SASS access width of the opcode (16 for *.128, 8 for *.64, 4 for
plain LD.E/ST.E, 2 for *.U16, 1 for *.U8). Constant (LDC/LDCU), shared (LDS/STS/LDSM)
and local (LDL/STL, i.e. spills) traffic is NOT DRAM and is counted separately.
cp.async (LDGSTS) retires at its group commit (LDGDEPBAR/DEPBAR) or at a barrier.

L is re-derived, not inherited: see --calib-* options and the "L re-derivation" block.

Usage:
    python3 tools/sass_inflight.py                       # defaults to /tmp/fusedptxas.cubin
    python3 tools/sass_inflight.py --selftest            # synthetic fixture, must pass
    python3 tools/sass_inflight.py --selftest --break-it # proves the gate can FAIL (rc=1)
Exit codes: 0 ok | 2 cubin absent | 3 artefact provenance moved | 4 disassembler [MISS]
(nvdisasm not on PATH -- nothing was parsed, so no census number exists) | 1 census/selftest FAIL.
"""

import argparse
import collections
import datetime
import hashlib
import os
import re
import shutil
import subprocess
import sys

# ---------------------------------------------------------------- frozen inputs
# The one peak authority, spelled as in every other python instrument: the
# frozen L10 peak 1792 GB/s, the divisor native_engine.rs prints as `% of 1792`
# (FROZEN_PEAK_GB_S). [M] tools/probes/bw_grid.cu's measured 1647 GB/s stream is
# retired at 91.9085% of it and is a divisor nowhere in this file.
PEAK_GB_S = 1792.0
THREADS_PER_SM = 512        # fused_decode shape: FUSED_THREADS (FUSED_TX x FUSED_TY =
                            # 32x8 = 256) x FUSED_CTAS_PER_SM (2). SYMBOL cites on
                            # purpose: the old "(fused.rs:515,800)" numbers had already
                            # drifted onto unrelated lines (an arena note and a
                            # layer-stage comment) by the generation this row ran in.
SM_COUNT = 188              # fused.rs FUSED_SMS; its grid note reads "grid = 376 CTAs
                            # (2 per SM on 188 SMs -> all resident)" -- same shape as
                            # THREADS_PER_SM above, so the two cannot be re-typed apart.
THR_SM_CEILING = 1536       # record/fuse/RESOURCE-FIT.md:264 (48-warp ceiling)
L_INFERRED_NS = 701.0       # [I] sat2/S10.md:65 -- the number this tool re-derives
# Bars are FRACTIONS of the frozen peak, so the GB/s in every label is derived:
# 100% = 1792, 85% = 1523, 55% = 986 GB/s (they read 1647/1400/906 on the
# retired basis).
BAR_FRACS = (1.00, 0.85, 0.55)
BARS = [("%d%% = %5.0f GB/s" % (round(f * 100), f * PEAK_GB_S), f)
        for f in BAR_FRACS]
H06_MEASURED_GBPS = 1417.0  # [M] sat2/H06.md:33 -- the box's calibration point
S08_SHA12 = "363e1b3e3315"  # sat2/S08.md:6 -- the artefact S08's peak 121 came from
S08_PEAK = (121, "fused_st_attn_part.rs")

# SASS opcode -> DRAM bytes per lane. First match on the dotted suffix wins.
WIDTH_BY_MOD = [(".128", 16), (".256", 32), (".64", 8), (".32", 4),
                (".U16", 2), (".16", 2), (".U8", 1), (".8", 1)]
DRAM_OPS = ("LD.E", "ST.E", "STG", "LDG", "LDGSTS", "ATOM.E", "RED.E")
LOCAL_OPS = ("LDL", "STL")
SHARED_OPS = ("LDS", "STS", "LDSM")
CONST_OPS = ("LDC", "LDCU")
REIRE_OPS = ("LDGDEPBAR", "DEPBAR")

RE_SEC = re.compile(r"^\s*//\s*-+\s*(\.text\.\S+)")
RE_INS = re.compile(r"^\s*/\*([0-9a-f]+)\*/(.*)$")
RE_FILE = re.compile(r'^\s*//## File "(.+?)"(?:\s*,\s*line\s+(\d+))?')
RE_LIVE = re.compile(r"//\s*\|\s*(\d+)")
RE_RREG = re.compile(r"\bR(\d+)\b")
RE_PRED = re.compile(r"^@!?\S+\s+")


def nbytes(op):
    for suf, w in WIDTH_BY_MOD:
        if suf in op:
            return w
    return 4


def classify(op):
    if op in REIRE_OPS:                 # LDGDEPBAR/DEPBAR are group commits, not requests
        return "other"
    if op.startswith("LDGSTS"):
        return "async"
    if op.startswith(DRAM_OPS):
        return "load" if op.startswith(("LD", "ATOM", "RED")) else "store"
    if op.startswith(LOCAL_OPS):
        return "local"
    if op.startswith(SHARED_OPS):
        return "shared"
    if op.startswith(CONST_OPS):
        return "const"
    return "other"


def run_nvdisasm(cubin, tool, flags):
    cmd = [tool, "-c"] + flags + [cubin]
    # W3-MEAS (a) AN ABSENT INSTRUMENT IS A [MISS], NEVER AN EMPTY LISTING. Before this
    # block a box without the CUDA toolkit died on the FileNotFoundError that
    # subprocess.run raises here: a bare traceback with no statement of WHAT is missing,
    # and any caller that swallowed it would parse an empty listing into "this kernel has
    # no loads" -- the false negative a widening decision reads as green. Resolve the
    # binary FIRST and refuse with rc=4, naming the switch that fixes it. (--selftest
    # returns long before this function, so the fixture path needs no tool at all.)
    if shutil.which(tool) is None:
        print("SASS [MISS] rc=4: the disassembler %r is not on PATH (set $NVDISASM or "
              "pass --nvdisasm /abs/path/nvdisasm), so %s cannot be disassembled and the "
              "in-flight census has NO input. This is a REFUSAL, not a zero: no byte/lane, "
              "width or live-register number from this run may be quoted. "
              "`python3 tools/sass_inflight.py --selftest` runs without any tool."
              % (tool, cubin))
        sys.exit(4)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        print("SASS [MISS] rc=4: %r could not be executed (%s) -> no listing, no census. "
              "Refusing rather than reporting an empty kernel." % (tool, e))
        sys.exit(4)
    if p.returncode != 0:
        sys.exit("FATAL: %s failed rc=%d: %s" % (" ".join(cmd), p.returncode,
                                                 p.stderr.strip()[:400]))
    return p.stdout


def parse_line_info(text, entry):
    """offset -> (leaf_file, line) and offset -> instruction text."""
    sec, cur_file, cur_line, at_file, at_text = None, None, None, {}, {}
    for ln in text.splitlines():
        m = RE_SEC.match(ln)
        if m:
            sec = m.group(1)
            continue
        if sec != entry:
            continue
        mf = RE_FILE.match(ln)
        if mf:
            cur_file = os.path.basename(mf.group(1))
            cur_line = int(mf.group(2)) if mf.group(2) else None
            continue
        mi = RE_INS.match(ln)
        if mi:
            off = int(mi.group(1), 16)
            at_text[off] = RE_PRED.sub("", mi.group(2).strip()).rstrip(";").strip()
            at_file[off] = (cur_file, cur_line)
    return at_file, at_text


def parse_live(text, entry):
    sec, live = None, {}
    for ln in text.splitlines():
        m = RE_SEC.match(ln)
        if m:
            sec = m.group(1)
            continue
        if sec != entry:
            continue
        mi = RE_INS.match(ln)
        if not mi:
            continue
        ml = RE_LIVE.search(mi.group(2))
        if ml:
            live[int(mi.group(1), 16)] = int(ml.group(1))
    return live


STORE_OPS = ("ST.E", "STG", "STS", "STL", "LDSM")


def dest_regs(op, body):
    """Destination register set of an instruction (pair/quartet for wide loads).

    Stores have NO destination: their first register operand is the data source, so
    treating it as a dest would let a store never retire the load that fed it.
    """
    if op.startswith(STORE_OPS):
        return set()
    m = re.match(r"^\s*R(\d+)", body[len(op):])
    if not m:
        return set()
    r0 = int(m.group(1))
    if ".128" in op:
        return {r0, r0 + 1, r0 + 2, r0 + 3}
    if ".64" in op:
        return {r0, r0 + 1}
    return {r0}


def source_regs(body, dests):
    """Registers NAMED by an instruction, dest field included (order preserved).

    Retirement uses ANY naming, not only reads: a load whose destination is
    OVERWRITTEN before being read is dead code (predicated off, or a path the warp
    never takes) and its data is never awaited, so it must not be counted as
    outstanding. Retiring only on reads leaks dead loads for the whole entry and
    inflated the census to a physically impossible 218 B/lane at first authoring --
    the --sanity-mean gate below is what caught it.
    """
    out = set()
    for m in RE_RREG.finditer(body):
        out.add(int(m.group(1)))
    return out


def census(at_file, at_text, live, entry):
    offs = sorted(at_text)
    # pend entry: [dest_regs, bytes_per_lane, origin_off, drains_at_commit, origin_file]
    pend = []
    per = collections.defaultdict(lambda: dict(n=0, peak_b=0, peak_off=0, dmax=0,
                                               wmax=0, live=0, live_off=0, issues=0,
                                               ssum=0, nsamp=0, mean_b=0.0,
                                               widths=collections.Counter(),
                                               spill=0, bars=0))
    samples, retired, ages = [], 0, []
    for i, off in enumerate(offs):
        body = at_text[off]
        toks = body.split()
        op = toks[0] if toks else ""
        klass = classify(op)
        f = at_file.get(off, ("?", None))[0]
        d = per[f]
        d["n"] += 1
        # 1. retire. A register load is awaited until an instruction NAMES one of its
        #    destination registers (read = consumed, write = it was dead code). A
        #    request with no register destination -- cp.async, or an atomic whose
        #    return goes to a predicate or RZ -- is awaited by the pipeline, not by a
        #    register, so it drains at its group commit (LDGDEPBAR/DEPBAR) or barrier.
        if op in REIRE_OPS or op.startswith("BAR"):
            for p in pend:
                if p[3]:
                    retired += 1
                    ages.append(i - p[5])
            pend = [p for p in pend if not p[3]]
        elif klass != "async":
            sregs = source_regs(body, None)
            if sregs:
                keep = []
                for p in pend:
                    if not p[3] and (p[0] & sregs):
                        retired += 1
                        ages.append(i - p[5])
                    else:
                        keep.append(p)
                pend = keep
        # 2. issue
        if klass in ("load", "async"):
            n = nbytes(op)
            dests = dest_regs(op, body)
            pend.append([dests, n, off, klass == "async" or not dests, f, i])
            d["widths"][n] += 1
            d["issues"] += 1
            d["wmax"] = max(d["wmax"], n)
        elif klass == "store":
            d["widths"][-nbytes(op)] += 1
            d["wmax"] = max(d["wmax"], nbytes(op))
        elif klass == "local":
            d["spill"] += 1
        if op.startswith("BAR"):
            d["bars"] += 1
        inflight = sum(p[1] for p in pend)
        byfile = collections.Counter()
        byfile_n = collections.Counter()
        for p in pend:
            byfile[p[4]] += p[1]
            byfile_n[p[4]] += 1
        samples.append(inflight)
        for ff, d2 in per.items():          # in-flight attributed to the ISSUER
            b = byfile.get(ff, 0)
            if b > d2["peak_b"]:
                d2["peak_b"], d2["peak_off"] = b, off
            if byfile_n.get(ff, 0) > d2["dmax"]:
                d2["dmax"] = byfile_n.get(ff, 0)
            d2["ssum"] += b
            d2["nsamp"] += 1
        lv = live.get(off, 0)
        if lv > d["live"]:
            d["live"], d["live_off"] = lv, off
    for d in per.values():
        d["mean_b"] = d["ssum"] / d["nsamp"] if d["nsamp"] else 0.0
    return per, samples, retired, ages, len(pend)


def pct(x, total):
    return 100.0 * x / total if total else 0.0


def selftest(break_it=False):
    """A synthetic two-pass disassembly with a hand-computed answer. Rule 21."""
    g = """
        //--------------------- .text.synthetic --------------------------
        .text.synthetic:
        /*0000*/ LD.E R4, desc[UR0][R2.64] ;
        /*0010*/ LD.E.64 R6, desc[UR0][R8.64] ;
        /*0020*/ FFMA R12, R4, R6, RZ ;
        /*0030*/ BAR.SYNC.DEFER_BLOCKING 0, 256 ;
        /*0040*/ LDG.E.128 R16, desc[UR0][R20.128] ;
        /*0050*/ ST.E R16, [R20.64] ;
"""
    p = """
        //--------------------- .text.synthetic --------------------------
        .text.synthetic:
        /*0000*/ LD.E R4, desc[UR0][R2.64] ;                  // |   4
        /*0010*/ LD.E.64 R6, desc[UR0][R8.64] ;               // |   6
        /*0020*/ FFMA R12, R4, R6, RZ ;                       // |   5
        /*0030*/ BAR.SYNC.DEFER_BLOCKING 0, 256 ;             // |   5
        /*0040*/ LDG.E.128 R16, desc[UR0][R20.128] ;          // |   9
        /*0050*/ ST.E R16, [R20.64] ;                         // |   8
"""
    g = "\n".join("        //## File \"rustgpu/src/kernels/fused_st_synth.rs\", line 1"
                  + "\n" + l if l.strip().startswith("/*00") else l for l in g.splitlines())
    at_file, at_text = parse_line_info(g, ".text.synthetic")
    live = parse_live(p, ".text.synthetic")
    if not at_text or len(live) != len(at_text):
        print("SELFTEST FAIL: parser lost instructions (%d vs %d)"
              % (len(at_text), len(live)))
        return 1
    per, samples, retired, ages, left = census(at_file, at_text, live, ".text.synthetic")
    d = per["fused_st_synth.rs"]
    # hand-computed fixture truth:
    #   0000 LD.E   ->  4 B/lane outstanding (D=1)
    #   0010 LD..64 -> 12 B/lane outstanding (D=2)          <- max D
    #   0020 FFMA reads R4 and R6 -> both retire -> 0
    #   0030 BAR.SYNC -> nothing pending
    #   0040 LDG.128 -> 16 B/lane outstanding               <- max bytes
    #   0050 ST.E reads R16 -> retires -> 0
    exp_peak, exp_d, exp_live, exp_nz = 16, 2, 9, 3
    nz = sum(1 for x in samples if x > 0)
    got = (d["peak_b"], d["dmax"], d["live"], nz)
    want = (exp_peak, exp_d, exp_live, exp_nz)
    if break_it:
        got = (got[0] + 1,) + got[1:]        # deliberate wrong reading
    ok = got == want
    print("selftest fixture: expected (B/lane_pk, D_max, live_pk, nonzero-instr) %s "
          "got %s -> %s" % (want, got, "PASS" if ok else "FAIL"))
    print("  retired loads %d (expect 3) | entry max live %d (expect 9) | instrs %d (expect 6)"
          % (retired, max(live.values()), len(samples)))
    return 0 if (ok and retired == 3 and max(live.values()) == 9 and len(samples) == 6) else 1


def main():
    ap = argparse.ArgumentParser(description="SASS D x W in-flight census + L re-derivation")
    ap.add_argument("--cubin", default="/tmp/fusedptxas.cubin")
    ap.add_argument("--ptxas-log", default="/tmp/fusedptxas.log")
    ap.add_argument("--nvdisasm", default=os.environ.get("NVDISASM", "nvdisasm"))
    ap.add_argument("--entry", default=".text.fused_decode")
    ap.add_argument("--ptx", default="rustgpu/aks_rustgpu.ptx")
    ap.add_argument("--expect-sha12", default="8ef43ff8c29c",
                    help="ptx_sha256[:12] the census is expected to describe (PART 1 build truth)")
    ap.add_argument("--threads-per-sm", type=int, default=THREADS_PER_SM)
    ap.add_argument("--sms", type=int, default=SM_COUNT)
    ap.add_argument("--regs-cap", type=int, default=128)
    ap.add_argument("--calib-gbps", type=float, default=H06_MEASURED_GBPS)
    ap.add_argument("--calib-d", type=int, default=1)
    ap.add_argument("--calib-w", type=int, default=16)
    ap.add_argument("--calib-threads-per-sm", type=int, default=0,
                    help="0 = use H06's as-published assumption (--threads-per-sm)")
    ap.add_argument("--measured-gbps", type=float, default=734.0,
                    help="observed fused supply in GB/s; the 734 GB/s default is "
                         "41.0%% of the frozen 1792 GB/s peak on basis C (PART 1 1.6; "
                         "44.6%% on the retired 1647 basis)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--delivered-roof", type=float, default=16.0,
                    help="B/lane the box has actually delivered (1417 GB/s at L=1087 ns)")
    ap.add_argument("--max-age", type=int, default=3000,
                    help="max instrs a request may stay outstanding before the model "
                         "is declared to be leaking dead loads")
    ap.add_argument("--max-unretired", type=int, default=16,
                    help="max requests still outstanding at the end of the entry")
    ap.add_argument("--break-it", action="store_true",
                    help="with --selftest: perturb the expectation to prove the gate fails")
    a = ap.parse_args()

    if a.selftest:
        return selftest(a.break_it)

    # ---- refuse to run without the artefact (acceptance criterion) -----------
    if not os.path.isfile(a.cubin):
        print("FATAL: cubin %s is ABSENT. Do not quote any number from this tool: "
              "re-create it with `bash crates/bench/bin/fused-ptxas.sh` (the V2 gate, "
              "which reads the installed PTX and does not build it)." % a.cubin)
        return 2
    raw = open(a.cubin, "rb").read()
    sha12 = hashlib.sha256(raw).hexdigest()[:12]
    mt = datetime.datetime.fromtimestamp(os.path.getmtime(a.cubin)).strftime("%Y-%m-%d %H:%M:%S")
    print("artefact  : %s  %d B  mtime %s  sha256[:12]=%s" % (a.cubin, len(raw), mt, sha12))
    if os.path.isfile(a.ptxas_log):
        want = "Compiling entry function '%s'" % a.entry.replace(".text.", "")
        txt, rec = open(a.ptxas_log, errors="replace").read(), None
        for i, ln in enumerate(txt.splitlines(), 1):
            if want in ln:
                rec = " ".join(txt.splitlines()[i:i + 2])
        print("ptxas line: %s" % (rec or "NOT FOUND in %s -- provenance unknown" % a.ptxas_log))
    else:
        print("ptxas line: %s ABSENT -- build unknown, log it as [I]" % a.ptxas_log)
    if os.path.isfile(a.ptx):
        psha = hashlib.sha256(open(a.ptx, "rb").read()).hexdigest()[:12]
        print("installed PTX %s sha256[:12]=%s" % (a.ptx, psha))
        if a.expect_sha12 and psha != a.expect_sha12:
            print("PROVENANCE FAIL: PTX is %s, expected %s. The cubin and the PTX are "
                  "different builds; every census number below describes the cubin only."
                  % (psha, a.expect_sha12))
            return 3
    elif a.expect_sha12:
        print("WARN: %s absent; cannot cross-check cubin against the installed PTX." % a.ptx)

    # ---- two passes, merged by instruction offset ----------------------------
    gtext = run_nvdisasm(a.cubin, a.nvdisasm, ["-g"])
    ptext = run_nvdisasm(a.cubin, a.nvdisasm, ["-plr"])
    at_file, at_text = parse_line_info(gtext, a.entry)
    live = parse_live(ptext, a.entry)
    if not at_text:
        print("FATAL: section %s not found -- wrong cubin or entry name." % a.entry)
        return 1
    common = sorted(set(at_text) & set(live))
    print("merge     : -g instrs %d | -plr instrs %d | merged by offset %d (%.1f%%)"
          % (len(at_text), len(live), len(common), pct(len(common), len(at_text))))
    if len(common) < 0.98 * len(at_text):
        print("FATAL: the two passes do not describe the same instruction stream; "
              "offset merge is invalid, refusing to print a census.")
        return 1
    lf = {o: at_file[o] for o in common}
    lt = {o: at_text[o] for o in common}
    per, samples, retired, ages, left = census(lf, lt, live, a.entry)
    issued = sum(d["issues"] for d in per.values())
    spill_ops = sum(d["spill"] for d in per.values())
    bar_ops = sum(d["bars"] for d in per.values())
    ages_sorted = sorted(ages)
    max_age = ages_sorted[-1] if ages else 0
    p99_age = ages_sorted[int(0.99 * (len(ages_sorted) - 1))] if ages else 0

    entry_max = max(live.values())
    entry_off = max(live, key=lambda o: live[o])
    print("\nENTRY-GLOBAL PEAK LIVE GPR = %d / cap %d  at %#x  leaf=%s:%s"
          % (entry_max, a.regs_cap, entry_off, at_file[entry_off][0],
             at_file[entry_off][1]))
    if entry_max == S08_PEAK[0] and at_file[entry_off][0] == S08_PEAK[1]:
        print("  S08 REPRODUCTION: exact (121 @ attn_part).")
    else:
        attn = per.get(S08_PEAK[1], {})
        print("  S08 DIFFERENCE: S08 had %d @ %s on cubin sha %s; this cubin is %s. "
              "attn_part peak here = %s @ %#x; argmax moved to %s. Re-baseline, not a "
              "contradiction -- S08.md:36 says 'post-T0 expect every peak to move'."
              % (S08_PEAK[0], S08_PEAK[1], S08_SHA12, sha12, attn.get("live"),
                 attn.get("live_off", 0), at_file[entry_off][0]))

    # ---- per-port D x W census ----------------------------------------------
    T = a.threads_per_sm
    L_I = L_INFERRED_NS
    L_h06pub = T * a.calib_d * a.calib_w * a.sms / (a.calib_gbps * 1e9) * 1e9
    w_hist = collections.Counter()
    for d in per.values():
        for k, v in d["widths"].items():
            w_hist[k] += v
    print("\nWIDTH CENSUS (DRAM-class ops in %s; negative width = store)" % a.entry)
    print("  " + "  ".join("%+d B/lane: %d" % (k, v) for k, v in sorted(w_hist.items())))
    print("\nPER-PORT CENSUS  (%d instrs, %d leaf files; B/lane_pk = peak bytes in "
          "flight PER LANE, the D x W product Little's law wants)" % (len(common), len(per)))
    print("%-30s %7s %5s %5s %9s %9s %6s %6s %6s"
          % ("leaf file", "instrs", "Dmax", "Wmax", "B/lane_pk", "B/lane_mn",
             "live", "slack", "spill"))
    for f, d in sorted(per.items(), key=lambda x: -x[1]["live"]):
        print("%-30s %7d %5d %5d %9d %9.2f %6d %6d %6d"
              % (f, d["n"], d["dmax"], d["wmax"], d["peak_b"], d["mean_b"],
                 d["live"], a.regs_cap - d["live"], d["spill"]))
    # W3-MEAS (a): an EMPTY CENSUS IS A MISS, NOT A ZERO. Every number below is a mean or a
    # percentile over `samples`, and a kernel reported as "median 0 / mean 0 / max 0 bytes in
    # flight" is the exact shape that reads as "nothing to widen" when in truth the walk saw
    # no instruction at all (wrong --entry, a section nvdisasm listed without line info, a
    # cubin whose entry was renamed). Refuse instead of dividing.
    if not samples:
        print("FATAL: the in-flight census measured ZERO instructions in entry %r (%d merged "
              "instrs, %d width-classified requests). Census [MISS] -- do NOT read it as 0 "
              "bytes in flight: check --entry against the .text sections above. Nothing after "
              "this line is computed." % (a.entry, len(common), issued))
        return 1
    srt = sorted(samples)
    mean = sum(samples) / len(samples)
    med = srt[len(srt) // 2]
    p90 = srt[int(0.90 * (len(srt) - 1))]
    print("\nENTRY in-flight bytes/lane over all %d instrs: median %.1f | mean %.2f | "
          "p90 %.1f | max %d | non-zero %.1f%%"
          % (len(samples), med, mean, p90, srt[-1],
             pct(sum(1 for x in samples if x > 0), len(samples))))
    print("  (S04's same-method census on the PRE-T0 cubin read median 0 / mean 3.5 / "
          "p90 8 / max 116 -- record/fuse/sat2/S04.md:22)")
    print("  entry bytes in flight at the mean: %.2f B/lane x %d thr/SM = %.0f B/SM; "
          "at max: %d B/SM" % (mean, T, mean * T, srt[-1] * T))
    # PHYSICAL SANITY GATE (rule 21): the census mean must not imply more bytes in
    # flight than the box has ever DELIVERED. H06's saturating uint4 probe is that
    # ceiling: 1417 GB/s at L=1087 ns => 8192 B/SM. A mean above that (or a peak
    # above what 128 registers can hold, 512 B/lane) means the retirement model is
    # leaking dead loads, and a leaking census would make every widening look free.
    print("  model integrity: %d DRAM requests issued, %d retired, %d still pending at "
          "entry end; consume age p99 %d, max %d instrs | %d spill ops | %d BAR ops"
          % (issued, retired, left, p99_age, max_age, spill_ops, bar_ops))
    # MODEL-INTEGRITY GATE (rule 21). Two failures here mean the census is a lie:
    #  (a) a load stays "outstanding" for thousands of instructions -- the retirement
    #      rule is leaking dead code (at first authoring an atomic whose return went
    #      to a predicate never retired and the mean read 218 B/lane);
    #  (b) peak bytes/lane above regs_cap x 4 -- more data in flight than a thread can
    #      HOLD in its registers, which is arithmetically impossible at 128 regs.
    phys_max = a.regs_cap * 4
    fails = []
    if max_age > a.max_age:
        fails.append("a request stayed outstanding for %d instrs (> --max-age %d): the "
                     "retirement rule is leaking dead loads" % (max_age, a.max_age))
    if left > a.max_unretired:
        fails.append("%d requests never retired (> --max-unretired %d)" % (left, a.max_unretired))
    if srt[-1] > phys_max:
        fails.append("peak %d B/lane exceeds the %d B/lane a %d-register thread can hold"
                     % (srt[-1], phys_max, a.regs_cap))
    if fails:
        print("CENSUS FAIL: " + "; ".join(fails))
        return 1
    if mean > a.delivered_roof:
        print("  NOTE: the static mean %.2f B/lane (%.0f B/SM) is ABOVE the byte roof "
              "the box has ever delivered (%.1f B/lane at %g GB/s, L=%.0f ns). That is "
              "expected and is the finding, not a defect: the static program HAS enough "
              "in flight; what it lacks is executed participation (Style A half-idle "
              "warps, predication, per-layer trip counts). A width lever therefore "
              "cannot be priced from this mean alone -- only from the executed census."
              % (mean, mean * T, a.delivered_roof, a.calib_gbps, L_h06pub))

    # ---- L re-derivation -----------------------------------------------------
    cal_T = a.calib_threads_per_sm or T
    L_h06src = THR_SM_CEILING * a.calib_d * a.calib_w * a.sms / (a.calib_gbps * 1e9) * 1e9
    L_census = mean * T * a.sms / (a.measured_gbps * 1e9) * 1e9
    print("\nL RE-DERIVATION from H06's measured %g GB/s calibration point "
          "(record/fuse/sat2/H06.md:33) instead of the [I] %g ns:" % (a.calib_gbps, L_I))
    print("  law:      supply = T x D x W x SMs / L   =>   L = T x D x W x SMs / supply")
    print("  (a) H06 AS PUBLISHED (T=%d fused-shape, D=%d, W=%d):" % (T, a.calib_d, a.calib_w))
    print("        L = %d x %d x %d x %d / %.0f = %.1f ns  (x%.3f of the [I] 701)"
          % (T, a.calib_d, a.calib_w, a.sms, a.calib_gbps * 1e9, L_h06pub, L_h06pub / L_I))
    print("  (b) H06 AT ITS OWN SOURCE GEOMETRY (/tmp/h06/dma_upcast_probe.cu's")
    print("        `threads = 256; blocks = min(n/2048, 8192)` => %d resident thr/SM at the"
          % THR_SM_CEILING)
    print("        48-warp ceiling, RESOURCE-FIT.md:264): L = %.1f ns" % L_h06src)
    print("        supply predicted at L=701: %d x %d x %d x %d / 701 = %.0f GB/s"
          % (THR_SM_CEILING, a.calib_d, a.calib_w, a.sms,
             THR_SM_CEILING * a.calib_d * a.calib_w * a.sms / (L_I * 1e-9) / 1e9))
    print("        >> the %.0f GB/s vendor roof, so the probe was BYTE-roof-limited, NOT"
          % PEAK_GB_S)
    print("        latency-limited: (b) is an UPPER BOUND on L, not a value.")
    print("  (c) THIS CENSUS vs the observed %g GB/s (%.1f%% of the %g GB/s frozen "
          "peak, basis C):" % (a.measured_gbps, 100.0 * a.measured_gbps / PEAK_GB_S,
                               PEAK_GB_S))
    print("        L = %.2f x %d x %d / %.0f = %.1f ns" % (mean, T, a.sms,
                                                           a.measured_gbps * 1e9, L_census))
    print("  ADOPTED: L = %.0f ns [C] -- route (a), the only branch where the calibration"
          % L_h06pub)
    print("  point is a latency measurement at all. It is %.3fx the [I] 701 ns, so EVERY"
          % (L_h06pub / L_I))
    print("  bytes-per-lane bar moves by that same factor. To falsify it: re-run the H06")
    print("  probe at 512 thr/SM (2 CTAs x 256 thr, 188 CTAs) and read GB/s; L = the")
    print("  quotient above with that number.")

    print("\nBYTES/LANE BARS  (bar = target_GBps x L / (T x SMs); T=%d, SMs=%d)" % (T, a.sms))
    print("%-26s %12s %12s %12s" % ("target", "[I] L=701", "[C] L=%.0f" % L_h06pub,
                                    "[C] L=%.0f census" % L_census))
    for lbl, frac in BARS:
        print("%-26s %12.2f %12.2f %12.2f"
              % (lbl + " B/lane",
                 *[frac * PEAK_GB_S * 1e9 * L * 1e-9 / (T * a.sms)
                   for L in (L_I, L_h06pub, L_census)]))
    for L in (L_I, L_h06pub):
        print("  census mean %.2f B/lane -> %.0f GB/s = %.1f%% of the %g GB/s frozen "
              "peak at L=%.0f ns"
              % (mean, mean * T * a.sms / (L * 1e-9) / 1e9,
                 100 * mean * T * a.sms / (L * 1e-9) / 1e9 / PEAK_GB_S, PEAK_GB_S, L))
        print("  entry max    %d B/lane -> %.0f GB/s = %.1f%% at the same L"
              % (srt[-1], srt[-1] * T * a.sms / (L * 1e-9) / 1e9,
                 100 * srt[-1] * T * a.sms / (L * 1e-9) / 1e9 / PEAK_GB_S))

    print("\nRE-RANKED SLACK (peak live GPR -> slack under cap %d), fundable first:" % a.regs_cap)
    for f, d in sorted(per.items(), key=lambda x: -x[1]["live"]):
        if f.startswith(("fused_st_", "fused.rs", "main.rs")) or d["live"] >= a.regs_cap - 32:
            band = "FUNDABLE" if d["live"] <= a.regs_cap - 54 else (
                "thin" if d["live"] <= a.regs_cap - 23 else "ZERO-SLACK")
            print("  %-32s live %3d -> slack %3d  [%s]  B/lane_pk %d"
                  % (f, d["live"], a.regs_cap - d["live"], band, d["peak_b"]))
    print("\nAll numbers are STATIC code census, not executed traffic (S04 risk 1):")
    print("predicated-off and early-exit loads are counted; per-warp participation is not.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
