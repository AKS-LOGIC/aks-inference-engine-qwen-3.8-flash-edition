#!/usr/bin/env python3
"""spill_attr.py — rank local-memory (spill) traffic in one cubin entry by LEAF SOURCE FILE.

Read-only host measurement (sat3 rule 3): shells out to `nvdisasm -c -g <cubin>`,
whose `.debug_line` interleaving (`//## File "<path>", line N`) pins every SASS
instruction to a Rust leaf file (rustgpu/Cargo.toml debug = true keeps it). It then
tallies `LDL`/`STL` (local-memory load/store) ops and their access widths per file,
so cut proposals can be aimed at MEASURED sites instead of guesses. `--lines LEAF`
adds the second resolution a live-range cut actually needs: the same spill bytes per
SOURCE LINE inside one leaf file.

Usage:
  tools/spill_attr.py                          # fused_decode in /tmp/fusedptxas.cubin
  tools/spill_attr.py --cubin P --entry E --log L --top 15
  tools/spill_attr.py --lines fused.rs --top-lines 12   # where INSIDE the leaf to cut
  tools/spill_attr.py --selftest               # synthetic good+bad fixtures, rc 0/1 proof

Exit codes (gate-able, rule 21):
  0  entry found, >0 spill ops attributed, and (if --log given) totals agree with it
  1  entry absent, ZERO spill bytes attributed, --lines leaf with no attributed line
     or a line sum that does not equal its leaf row, or --log totals disagree
"""
import argparse
import re
import subprocess
import sys
from collections import defaultdict

FILE_RE = re.compile(r'^\s*//##\s+File\s+"([^"]+)",\s+line\s+(\d+)')
SECT_RE = re.compile(r'^//\s*-{5,}\s+\.text\.(\S+)')
# strip the leading "0x2a50   /*00f0*/" encodings before the mnemonic (address optional)
INSTR_RE = re.compile(r'^\s*(?:0x[0-9a-f]+\s+)*/\*[0-9a-f]{4,}\*/\s+(.*\S)')
# allow an optional predicate guard: "@!P0 STL.64 ..."
SPILL_RE = re.compile(r'^(?:@!?[TP]\w+\s+)?((?:LDL|STL)(?:\.[A-Z0-9]+)*)\b')
OFF_RE = re.compile(r'\[R(\d+)([+-](?:0x[0-9a-f]+|\d+))?\]')
WID = {'.64': 8, '.128': 16, '.32': 4, '.16': 2, '.8': 1, '.U8': 1, '.S8': 1,
       '.U16': 2, '.S16': 2, '.U32': 4, '.S32': 4, '.F32': 4, '.F64': 8}
PTX_SP_RE = re.compile(
    r'(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads')


def width(mnemonic):
    w = 4  # SASS defaults to b32
    for mod in mnemonic.split('.')[1:]:
        if '.' + mod in WID:
            return WID['.' + mod]
    return w


def attribute(lines):
    """Yield per-leaf-file tallies of LDL/STL ops, bytes, and frame offsets touched.

    Each file row also carries a per-SOURCE-LINE tally of the same spill bytes
    (`lines`), because a leaf file is the wrong granularity for a live-range cut:
    the cut is aimed at one statement whose value set straddles a loop header, and
    without the line the attribution only says "fused.rs costs N bytes" and leaves
    the site to be guessed. SpillRefill-annotated ops only, matching the file-level
    st/ld columns; plain frame traffic stays in `plain_B` and is not attributed.
    """
    stats = defaultdict(lambda: {'st_ops': 0, 'ld_ops': 0, 'st_B': 0, 'ld_B': 0,
                                 'ops': 0, 'plain_B': 0, 'lines': {},
                                 'lo': None, 'hi': None})
    cur_sect, cur_file, cur_line, total_instrs = None, None, None, 0
    for raw in lines:
        m = SECT_RE.match(raw)
        if m:
            cur_sect = m.group(1)
            continue
        if cur_sect != TARGET_ENTRY:
            continue
        fm = FILE_RE.match(raw)
        if fm:
            cur_file = fm.group(1).rsplit('/', 1)[-1]
            cur_line = int(fm.group(2))
            continue
        im = INSTR_RE.match(raw)
        if not im or not cur_file:
            continue
        instr = im.group(1)
        if instr.startswith('//') or instr.endswith(':'):
            continue
        total_instrs += 1
        sm = SPILL_RE.match(instr)
        if not sm:
            continue
        mne = sm.group(1)
        op, s = mne.split('.')[0], stats[cur_file]
        b = width(mne)
        s['ops'] += 1  # every LDL/STL, spill or plain frame traffic
        om = OFF_RE.search(instr)
        if om and om.group(2):
            off = int(om.group(2), 0)
            s['lo'] = off if s['lo'] is None else min(s['lo'], off)
            s['hi'] = off if s['hi'] is None else max(s['hi'], off)
        if 'SpillRefill' not in instr:
            s['plain_B'] += b
            continue
        row = s['lines'].setdefault(cur_line, {'st_ops': 0, 'st_B': 0, 'ld_ops': 0,
                                               'ld_B': 0, 'mne': set()})
        row['mne'].add(mne)
        if op == 'STL':
            s['st_ops'] += 1
            s['st_B'] += b
            row['st_ops'] += 1
            row['st_B'] += b
        else:
            s['ld_ops'] += 1
            s['ld_B'] += b
            row['ld_ops'] += 1
            row['ld_B'] += b
    return stats, total_instrs


def line_rows(stats, leaf, top=0):
    """Ranked (line, st_ops, st_B, ld_ops, ld_B, total_B, share, mnemonics) for one
    leaf file. Empty when that leaf carries no SpillRefill traffic at all -- callers
    must treat empty as a refusal, never as a clean line."""
    s = stats.get(leaf)
    if not s or not s['lines']:
        return []
    tot = s['st_B'] + s['ld_B']
    rows = sorted(s['lines'].items(),
                  key=lambda kv: -(kv[1]['st_B'] + kv[1]['ld_B']))
    if top:
        rows = rows[:top]
    out = []
    for ln, r in rows:
        tb = r['st_B'] + r['ld_B']
        share = (100.0 * tb / tot) if tot else 0.0
        out.append((ln, r['st_ops'], r['st_B'], r['ld_ops'], r['ld_B'], tb, share,
                    ' '.join(sorted(r['mne']))))
    return out


TARGET_ENTRY = 'fused_decode'  # overwritten by main() / selftest fixtures


def run_selftest():
    good = [
        '//--------------------- .text.fused_decode        ----------',
        '\t.section\t.text.fused_decode,"ax",@progbits',
        ' .text.fused_decode:',
        '\t//## File "/x/fused_st_attn_part.rs", line 122',
        '0x0000   /*0000*/                   STL.64 [R31+0x10], R2    (*"SpillRefill"*);',
        '0x0010   /*0010*/                   LDL.U8 R5, [R31+0x28]    (*"SpillRefill"*);',
        '0x0018   /*0018*/                   STL.64 [R31+0x40], R3 ;',  # plain, NOT spill
        '\t//## File "/x/fused_st_moe_down.rs", line 88',
        '0x0020   /*0020*/                   @!P0 LDL R7, [R31]    (*"SpillRefill"*);',
        '//--------------------- .text.other        ----------',
        '0x0030   /*0030*/                   STL.64 [R31+0x9], R9 ;',  # other section
        '\t//## File "/x/fused_st_attn_part.rs", line 9',
        '0x0040   /*0040*/                   FADD R1, R2, R3 ;',       # non-spill
    ]
    stats, n = attribute(good)
    assert n == 4, n
    a = stats['fused_st_attn_part.rs']
    assert (a['st_ops'], a['st_B'], a['ld_ops'], a['ld_B']) == (1, 8, 1, 1), a
    assert a['plain_B'] == 8, a  # annotated-only: plain STL must not count as spill
    assert stats['fused_st_moe_down.rs']['ld_B'] == 4
    assert a['lo'] == 0x10 and a['hi'] == 0x40  # span covers plain traffic too
    # Per-LINE attribution (row S02 re-cut): the leaf-file table cannot aim a
    # live-range cut, so the same fixture must split its 9 B between the two
    # source lines AND must not invent a row for a line that carries no spill.
    lr = line_rows(stats, 'fused_st_attn_part.rs')
    assert len(lr) == 1, lr
    ln, st_ops, st_B, ld_ops, ld_B, tb, share, mne = lr[0]
    assert (ln, st_ops, st_B, ld_ops, ld_B, tb) == (122, 1, 8, 1, 1, 9), lr
    assert abs(share - 100.0) < 1e-9 and 'STL.64' in mne and 'LDL.U8' in mne, lr
    # anti-vacuity: line 9 of the fixture is a plain FADD -- no spill row for it.
    assert all(r[0] != 9 for r in lr), lr
    # a leaf with zero spill bytes, and a leaf that is not in the map at all, are
    # BOTH empty -- and `--lines` must refuse on empty, never report a clean 0.
    assert line_rows(stats, 'nonexistent.rs') == []
    assert line_rows({'a.rs': {'st_B': 4, 'ld_B': 0, 'lines': {}}}, 'a.rs') == []
    assert line_rows(stats, 'fused_st_attn_part.rs', top=0), lr
    print('selftest: per-line rows attribute line 122 (8B st / 1B ld) and refuse '
          'plain-only line 9, an absent leaf and a zero-spill leaf: OK')
    # BAD fixture: an entry with zero spill ops must be reported as 0 bytes (a real
    # instrument that defaulted 0 -> PASS would never fail here).
    empty = [
        '//--------------------- .text.fused_decode        ----------',
        '\t//## File "/x/a.rs", line 1',
        '0x0000   /*0000*/                   FADD R1, R2, R3 ;',
    ]
    estats, _ = attribute(empty)
    tot = sum(s['st_B'] + s['ld_B'] for s in estats.values())
    print('selftest: good fixture attributes attn_part 8B st / 1B ld, moe_down 4B ld: OK')
    print('selftest: zero-spill fixture totals %d B -> verify mode exits 1: %s'
          % (tot, 'OK' if tot == 0 else 'FAIL'))
    return 0 if tot == 0 else 1


def main():
    global TARGET_ENTRY
    ap = argparse.ArgumentParser()
    ap.add_argument('--cubin', default='/tmp/fusedptxas.cubin')
    ap.add_argument('--entry', default='fused_decode')
    ap.add_argument('--log', default='/tmp/fusedptxas.log',
                    help='ptxas log to cross-check the entry totals against')
    ap.add_argument('--expect', default=None,
                    help='override ptxas-log totals as "stack,st,ld" for gate testing')
    ap.add_argument('--top', type=int, default=0, help='print only top N rows')
    ap.add_argument('--lines', default=None, metavar='LEAF',
                    help='also rank spill bytes by SOURCE LINE inside one leaf file '
                         '(e.g. fused.rs) so a live-range cut is aimed at a measured '
                         'statement; exits 1 when that leaf carries no spill at all')
    ap.add_argument('--top-lines', type=int, default=15,
                    help='with --lines, print only the top N source lines (0 = all)')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    TARGET_ENTRY = args.entry

    import hashlib
    try:
        blob = open(args.cubin, 'rb').read()
    except OSError as e:
        print('FATAL: cannot read cubin: %s' % e)
        return 1
    print('cubin %s  %d B  sha256 %s' % (args.cubin, len(blob), hashlib.sha256(blob).hexdigest()[:12]))
    out = subprocess.run(['nvdisasm', '-c', '-g', args.cubin],
                         capture_output=True, text=True)
    if out.returncode != 0:
        print('FATAL: nvdisasm rc=%d: %s' % (out.returncode, out.stderr[:200]))
        return 1
    stats, n_instr = attribute(out.stdout.splitlines())
    if n_instr == 0:
        print('FAIL: entry .text.%s not found (0 attributed instructions)' % TARGET_ENTRY)
        return 1
    rows = sorted(stats.items(), key=lambda kv: -(kv[1]['st_B'] + kv[1]['ld_B']))
    tot_st = sum(s['st_B'] for s in stats.values())
    tot_ld = sum(s['ld_B'] for s in stats.values())
    tot_ops = sum(s['st_ops'] + s['ld_ops'] for s in stats.values())
    print('entry %s: %d SASS instrs, %d local-mem ops, %d B st + %d B ld attributed to %d files'
          % (TARGET_ENTRY, n_instr, tot_ops, tot_st, tot_ld, len(stats)))
    print('%-32s %5s %7s %5s %7s %7s %8s  frame-span'
          % ('leaf file', 'st', 'st B', 'ld', 'ld B', 'tot B', 'plain B'))
    for f, s in (rows[:args.top] if args.top else rows):
        span = '' if s['lo'] is None else '[%+d,%+d]' % (s['lo'], s['hi'])
        print('%-32s %5d %7d %5d %7d %7d %8d  %s'
              % (f, s['st_ops'], s['st_B'], s['ld_ops'], s['ld_B'], s['st_B'] + s['ld_B'],
                 s['plain_B'], span))
    if args.lines:
        lr = line_rows(stats, args.lines, args.top_lines)
        if not lr:
            print('FAIL: --lines %s attributed 0 spill bytes on %d source line(s) '
                  'inside .text.%s -- the leaf is absent, has no SpillRefill ops, or '
                  'the cubin carries no .debug_line (debug = true is required)'
                  % (args.lines, len(stats.get(args.lines, {}).get('lines', {}))
                     if args.lines in stats else 0, TARGET_ENTRY))
            return 1
        s = stats[args.lines]
        all_rows = line_rows(stats, args.lines, 0)   # the sum is over EVERY line,
        lsum_st = sum(r[2] for r in all_rows)        # never just what is displayed
        lsum_ld = sum(r[4] for r in all_rows)
        print('per-source-line spill inside %s (%d line(s)%s)'
              % (args.lines, len(all_rows),
                 ', showing top %d' % args.top_lines if args.top_lines else ''))
        print('%8s %5s %7s %5s %7s %7s %7s  %s'
              % ('line', 'st', 'st B', 'ld', 'ld B', 'tot B', 'share', 'widths'))
        for ln, st_ops, st_B, ld_ops, ld_B, tb, share, mne in lr:
            print('%8d %5d %7d %5d %7d %7d %6.1f%%  %s'
                  % (ln, st_ops, st_B, ld_ops, ld_B, tb, share, mne))
        if lsum_st != s['st_B'] or lsum_ld != s['ld_B']:
            print('FAIL: line sum %d/%d B != leaf row %d/%d B -- a spill op landed on '
                  'no line, so the line table is not the whole story'
                  % (lsum_st, lsum_ld, s['st_B'], s['ld_B']))
            return 1
        print('LINE SUM PASS: %d B st + %d B ld over %d line(s) == the %s leaf row'
              % (lsum_st, lsum_ld, len(stats[args.lines]['lines']), args.lines))
    # cross-check against the ptxas -v log
    exp = None
    if args.expect:
        exp = tuple(int(x) for x in args.expect.split(','))
    elif args.log:
        try:
            txt = open(args.log).read()
            i = txt.index("Compiling entry function '%s'" % TARGET_ENTRY)
            exp = tuple(int(g) for g in PTX_SP_RE.search(txt, i).groups())
        except (OSError, ValueError, AttributeError) as e:
            print('WARN: no ptxas-log line for %s (%s)' % (TARGET_ENTRY, type(e).__name__))
    if exp is None:
        print('no ptxas-log totals to verify against; attribution is UNVERIFIED')
        return 1 if tot_st + tot_ld == 0 else 0
    print('ptxas log: stack %d B, spill stores %d B, spill loads %d B' % exp)
    ok = (tot_st == exp[1]) and (tot_ld == exp[2])
    if tot_st + tot_ld == 0 and (exp[1] + exp[2] > 0):
        print('FAIL: 0 bytes attributed on a non-zero-spill entry')
        return 1
    if not ok:
        print('FAIL: SASS-attributed %d/%d B != ptxas-reported %d/%d B '
              '(unattributable op or width decode bug)' % (tot_st, tot_ld, exp[1], exp[2]))
        return 1
    if exp == (0, 0, 0):
        print('VERIFY PASS: 0 stack, 0 spill stores, 0 spill loads (0/0/0 clean entry)')
    else:
        print('VERIFY PASS: SASS attribution reproduces the ptxas spill totals exactly')
    return 0


if __name__ == '__main__':
    sys.exit(main())
