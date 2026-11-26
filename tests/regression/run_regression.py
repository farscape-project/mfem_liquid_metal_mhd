#!/usr/bin/env python3
"""
Run several lmmhd regression tests (the test_*.py files in this folder).

    python3 tests/regression/run_regression.py               # small tests
    python3 tests/regression/run_regression.py --size large  # large tests
    python3 tests/regression/run_regression.py --size all    # everything
    python3 tests/regression/run_regression.py hunt_small lid_np1
    python3 tests/regression/run_regression.py --list
    python3 tests/regression/run_regression.py --update-gold [tests]

One test on its own: python3 tests/regression/test_<name>.py
Every run is submitted to Slurm (run.slurm); see regression.py.
Exit status: 0 if every selected test passes, 1 otherwise.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import regression  # noqa: E402


def discover():
    """{name: CASE} for every test_*.py in this folder, sorted by name."""
    tests = {}
    for path in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)            # only defines CASE; runs nothing
        tests[regression.case_name(path)] = module.CASE
    return tests


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="*", help="tests to run, e.g. hunt_small (default: all of --size)")
    ap.add_argument("--size", choices=["small", "large", "all"], default="small",
                    help="which tests to run when none are named (default: small)")
    ap.add_argument("--update-gold", action="store_true",
                    help="run the gold tests and store their output as the new gold")
    ap.add_argument("--list", action="store_true", help="list the tests and exit")
    ap.add_argument("--keep", action="store_true", help="keep the run directories")
    args = ap.parse_args()

    tests = discover()

    if args.list:
        for name, case in tests.items():
            gold = ""
            if case["check"] == "gold" and not (regression.GOLD / name / "simulation.log").exists():
                gold = "  (no gold yet)"
            print(f"{name:16s} {regression.describe(case)}{gold}")
        return 0

    if args.tests:
        unknown = [n for n in args.tests if n not in tests]
        if unknown:
            print(f"unknown test(s): {', '.join(unknown)} (use --list)", file=sys.stderr)
            return 1
        names = args.tests
    else:
        names = [n for n, c in tests.items() if args.size in ("all", c["size"])]

    problems = regression.preflight([tests[n] for n in names])
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1

    results, base = regression.run_tests({n: tests[n] for n in names}, args.update_gold)
    n_fail = regression.report(results)
    regression.clean_up(results, base, args.keep)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
