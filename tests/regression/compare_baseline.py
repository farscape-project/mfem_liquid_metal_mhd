#!/usr/bin/env python3
"""
Compare one log file from a new lmmhd run against a baseline run.

    python3 scripts/compare_baseline.py BASELINE_DIR [NEW_DIR] [options]

NEW_DIR defaults to the current directory.  By default console.log is
compared; use --log simulation.log for MOOSE runs (MOOSE's console output
differs from the standalone driver's, but simulation.log is written by the
library in both).

Each line is split into its text (numbers replaced by '#') and its numbers.
The text must match exactly; the numbers must agree within --rtol / --atol.
Wall-clock values are ignored, and reading stops at the ScalingTimer table.

Exit status: 0 = match, 1 = differences, 2 = missing files.
"""

import argparse
import math
import re
import sys
from pathlib import Path

NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)\b",
                 re.IGNORECASE)

# Wall-clock values that change between runs.
IGNORE_VALUES = [
    re.compile(r"time elapsed\s*=\s*\S+"),
    re.compile(r"Total simulation time:\s*\S+"),
]

# ScalingTimer::report() prints a timing table at the end; stop reading there.
TIMINGS_START = re.compile(r"^=== Timings:")

# Per-iteration Krylov residuals (skipped with --results-only).
ITERATION_LINES = [re.compile(r"FGMRES iteration\s*:"), re.compile(r"^\s*Pass\s*:")]


def load(path, skip):
    lines = []
    for lineno, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if TIMINGS_START.search(raw):
            break
        if not raw.strip() or any(p.search(raw) for p in skip):
            continue
        line = raw
        for p in IGNORE_VALUES:
            line = p.sub("<ignored>", line)
        nums = [float(x) for x in NUM.findall(line)]
        lines.append((lineno, raw.rstrip(), NUM.sub("#", line).strip(), nums))
    return lines


def rel_diff(a, b, atol):
    if math.isnan(a) or math.isnan(b):
        return 0.0 if math.isnan(a) and math.isnan(b) else math.inf
    d = abs(a - b)
    return 0.0 if d <= atol else d / max(abs(a), abs(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("new", type=Path, nargs="?", default=Path("."))
    ap.add_argument("--log", default="console.log", help="log file to compare (default console.log)")
    ap.add_argument("--rtol", type=float, default=1e-8, help="relative tolerance (default 1e-8)")
    ap.add_argument("--atol", type=float, default=1e-12,
                    help="differences below this are ignored (default 1e-12)")
    ap.add_argument("--results-only", action="store_true",
                    help="skip per-iteration FGMRES residuals (e.g. across rank counts)")
    ap.add_argument("--ignore", action="append", default=[], metavar="REGEX",
                    help="also skip lines matching REGEX (repeatable)")
    ap.add_argument("--max-report", type=int, default=5)
    args = ap.parse_args()

    bpath, npath = args.baseline / args.log, args.new / args.log
    for p in (bpath, npath):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 2

    skip = [re.compile(r) for r in args.ignore]
    if args.results_only:
        skip += ITERATION_LINES

    base, new = load(bpath, skip), load(npath, skip)
    print(f"== {args.log}: {len(base)} vs {len(new)} comparable lines")

    n_bad, worst = 0, (0.0, None)
    for (bl, braw, btext, bnums), (nl, nraw, ntext, nnums) in zip(base, new):
        if btext != ntext or len(bnums) != len(nnums):
            print(f"  STRUCTURE DIVERGES (baseline line {bl}, new line {nl})")
            print(f"    baseline: {braw}")
            print(f"    new     : {nraw}")
            print("\nRESULT: DIFFERENT")
            return 1
        for a, b in zip(bnums, nnums):
            r = rel_diff(a, b, args.atol)
            if r > worst[0]:
                worst = (r, braw)
            if r > args.rtol:
                n_bad += 1
                if n_bad <= args.max_report:
                    print(f"  line {bl}: {a!r} vs {b!r}  (rel diff {r:.3e})")
                    print(f"    baseline: {braw}")
                    print(f"    new     : {nraw}")
                break

    if n_bad > args.max_report:
        print(f"  ... {n_bad - args.max_report} more mismatching lines")
    if len(base) != len(new):
        print(f"  LENGTH DIFFERS by {abs(len(base) - len(new))} lines")
    print(f"  max relative difference: {worst[0]:.3e}")
    if worst[0] > 0:
        print(f"    at: {worst[1].strip()}")

    ok = n_bad == 0 and len(base) == len(new)
    print("\nRESULT:", "MATCH" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())