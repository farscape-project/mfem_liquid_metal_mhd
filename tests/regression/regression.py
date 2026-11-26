"""
Shared machinery for the lmmhd regression tests.

Each test lives in its own file, tests/regression/test_<name>.py, which defines
a CASE dictionary and can be run on its own:

    python tests/regression/test_hunt_small.py
    python tests/regression/test_lid_np1.py --update-gold

run_regression.py runs several test files together.

CASE keys
    input      file in inputs/ copied into the run directory as params.in
    np         MPI ranks
    params     params.in values to set for this case {key: value}; every key
               must already be in the input file
    size       "small" (run by default) or "large" (only on request)
    check      "gold" or "analytic"
    compare    (gold) options for compare_baseline.py
    dB         (analytic) Hartmann-wall conduction ratio: 0 Shercliff, inf Hunt
    max_error  (analytic) largest allowed relative L2 error along either centreline
    u_avg      (analytic, optional) bulk velocity, default 1
    time       (optional) Slurm time limit, default "1:00:00"

Every run is a Slurm job: run.slurm is filled in for the test and submitted with 
`sbatch --wait` from the test's run directory, under tests/regression/runs/.
All selected tests are submitted together, then checked when their jobs finish.
"""

import argparse
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUTS = HERE / "inputs"
GOLD = HERE / "gold"
SOLVER = ROOT / "lmmhd_solver"
COMPARE = HERE / "compare_baseline.py"
SLURM_TEMPLATE = HERE / "run.slurm"
RUNS = HERE / "runs"          # run directories (shared filesystem; git-ignored)

sys.path.insert(0, str(HERE))
import duct_analytic

# Same code, same partition -> round-off only.
TIGHT = ["--rtol", "1e-10", "--atol", "1e-13"]

# Small lid-driven cavity: 4x4x4 box, 3 time steps.
SMALL_LID = {"nx": "4", "ny": "4", "nz": "4", "t_final": "0.03", "dt": "0.01"}


def case_name(test_file):
    """test_hunt_small.py -> hunt_small"""
    return Path(test_file).stem[len("test_"):]


# ---------------------------------------------------------------------------
# params.in handling
# ---------------------------------------------------------------------------

def read_params(path):
    """Read a params.in-style file: 'key value  // comment' per line."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("//")[0].split("#")[0].strip()
        if line:
            parts = line.split()
            if len(parts) >= 2:
                values[parts[0]] = parts[1]
    return values


def write_params(src, dst, changes):
    """Copy a params.in-style file, setting the values in `changes`.

    Each key must already be in the file (so a typo cannot silently add an
    unused key); the rest of the line, including comments, is kept.
    """
    lines = Path(src).read_text().splitlines(keepends=True)
    todo = dict(changes)
    for i, line in enumerate(lines):
        parts = line.split()
        if parts and parts[0] in todo:
            key = parts[0]
            value = str(todo.pop(key))
            if len(parts) > 2:
                rest = line.split(None, 2)[2]
                lines[i] = f"{key:<14s}{value:<10s}{rest}"
            else:
                lines[i] = f"{key:<14s}{value}\n"
    if todo:
        raise KeyError(f"{Path(src).name} has no entry for: {', '.join(todo)}")
    Path(dst).write_text("".join(lines))


# ---------------------------------------------------------------------------
# Running and checking
# ---------------------------------------------------------------------------

def prepare(name, case, workdir):
    """Write params.in and run.slurm into workdir. Returns an error message or None."""
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        write_params(INPUTS / case["input"], workdir / "params.in", case.get("params", {}))
    except KeyError as e:
        return str(e)
    script = (SLURM_TEMPLATE.read_text()
              .replace("@JOB_NAME@", f"lmmhd_{name}")
              .replace("@NTASKS@", str(case["np"]))
              .replace("@TIME@", case.get("time", "1:00:00"))
              .replace("@SOLVER@", str(SOLVER)))
    (workdir / "run.slurm").write_text(script)
    return None


def submit(workdir):
    """Submit run.slurm with sbatch --wait; returns the running sbatch process."""
    return subprocess.Popen(["sbatch", "--wait", "run.slurm"], cwd=workdir,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def finish(proc, workdir):
    """Wait for a submitted job. Returns (ok, message)."""
    out, _ = proc.communicate()
    (workdir / "sbatch.log").write_text(out)
    if proc.returncode != 0:
        return False, (f"job failed (sbatch exit {proc.returncode}); see stdout.*/stderr.* "
                       f"and sbatch.log in {workdir}")
    if not (workdir / "simulation.log").exists():
        return False, f"solver produced no simulation.log (see stdout.*/stderr.* in {workdir})"
    return True, ""


def check_gold(name, case, workdir):
    """simulation.log against gold/<name>/simulation.log. Returns (ok, message)."""
    cmp = subprocess.run(
        [sys.executable, str(COMPARE), str(GOLD / name), str(workdir),
         "--log", "simulation.log"] + case["compare"],
        capture_output=True, text=True)
    (workdir / "compare.txt").write_text(cmp.stdout + cmp.stderr)
    if cmp.returncode == 0:
        return True, ""
    first = [l for l in cmp.stdout.splitlines() if l.strip()][:8]
    return False, "\n      ".join(first)


def last_relative_change(log):
    """Largest 'Relative L2 Norm' value of the last time step in simulation.log, or None."""
    if not log.exists():
        return None
    values, current = [], []
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("Time step"):
            if current:
                values = current
            current = []
        m = re.search(r"Relative L2 Norm[^:]*:\s*([-+0-9.eE]+)", line)
        if m:
            current.append(float(m.group(1)))
    values = current or values
    return max(values) if values else None


def check_analytic(name, case, workdir, plot_dir=None):
    """centreline.csv against the Hunt/Shercliff solution. Returns (ok, message).

    If plot_dir is given, also saves the comparison plot there as <name>.png.
    """
    csv = workdir / "centreline.csv"
    if not csv.exists():
        return False, "no centreline.csv (is centreline_x set, and does lmmhd_solver read it?)"

    p = read_params(workdir / "params.in")   # exactly what the solver ran with
    try:
        Re, kappa = float(p["Re"]), float(p["kappa"])
        Ly, Lz = float(p["Ly"]), float(p["Lz"])
        By, Bz = float(p.get("By", 0)), float(p.get("Bz", 0))
    except KeyError as e:
        return False, f"{case['input']} has no {e} entry"
    field = "z" if abs(Bz) >= abs(By) else "y"
    Ha = math.sqrt(kappa * Re)
    u_avg = case.get("u_avg", 1.0)

    errors = duct_analytic.centreline_errors(
        str(csv), Ha=Ha, Re=Re, dB=case["dB"], Ly=Ly, Lz=Lz, field=field, u_avg=u_avg)
    change = last_relative_change(workdir / "simulation.log")
    msg = (f"relative L2 error: along y {errors['y']:.3e}, along z {errors['z']:.3e} "
           f"(max_error {case['max_error']:.1e}; Ha {Ha:g}, Re {Re:g}, B along {field})")
    if change is not None:
        msg += f"\n      last step: largest relative change {change:.2e}"

    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        out = plot_dir / f"{name}.png"
        mesh = " x ".join(p.get(k, "?") for k in ("nx", "ny", "nz"))
        try:
            duct_analytic.plot_centrelines(
                [str(csv)], Ha, Re, case["dB"], str(out), Ly=Ly, Lz=Lz, field=field,
                u_avg=u_avg, labels=[name],
                title_extra=f"{name}: mesh {mesh}, x = {p.get('centreline_x', '?')}")
            msg += f"\n      plot: {out}"
        except Exception as e:   # a plotting problem must not hide the test result
            msg += f"\n      (plot failed: {e})"

    return max(errors.values()) <= case["max_error"], msg


def run_tests(cases, update_gold=False):
    """Run {name: CASE} as Slurm jobs and check them.

    Returns ({name: (ok, message)}, run directory of this invocation).
    """
    base = RUNS / time.strftime("%Y%m%d-%H%M%S")
    results, jobs = {}, {}

    # Submit everything first, so the jobs queue and run side by side.
    for name, case in cases.items():
        workdir = base / name
        if case["check"] == "analytic" and update_gold:
            results[name] = (True, "analytic check: no gold needed")
            continue
        if (case["check"] == "gold" and not update_gold
                and not (GOLD / name / "simulation.log").exists()):
            results[name] = (False, "no gold yet: run with --update-gold")
            continue
        error = prepare(name, case, workdir)
        if error:
            results[name] = (False, error)
            continue
        print(f"submitting {name} (ntasks={case['np']})", flush=True)
        jobs[name] = (submit(workdir), workdir)

    if jobs:
        print(f"waiting for {len(jobs)} job(s); runs in {base}", flush=True)

    # Then wait for each and check it.
    for name, (proc, workdir) in jobs.items():
        case = cases[name]
        ok, msg = finish(proc, workdir)
        if not ok:
            results[name] = (False, msg)
        elif case["check"] == "analytic":
            results[name] = check_analytic(name, case, workdir, plot_dir=base / "plots")
        elif update_gold:
            gold_dir = GOLD / name
            gold_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(workdir / "simulation.log", gold_dir / "simulation.log")
            results[name] = (True, f"gold written to {gold_dir.relative_to(ROOT)}")
        else:
            results[name] = check_gold(name, case, workdir)
        print(f"  {name}: {'done' if results[name][0] else 'FAILED'}", flush=True)

    return {n: results[n] for n in cases}, base


def clean_up(results, base, keep):
    """Delete run directories of passing tests unless keep; report what is left."""
    if not base.exists():
        return
    for name, (ok, _) in results.items():
        if ok and not keep:
            shutil.rmtree(base / name, ignore_errors=True)
    if not any(base.iterdir()):
        base.rmdir()
        return
    kept = [d.name for d in base.iterdir() if d.is_dir() and d.name != "plots"]
    if kept:
        print(f"run directories kept in {base}: {', '.join(sorted(kept))}")
    if (base / "plots").exists():
        print(f"plots in {base / 'plots'}")


def describe(case):
    """One-line summary of a case for listings."""
    changes = " ".join(f"{k}={v}" for k, v in case.get("params", {}).items())
    if case["check"] == "gold":
        check = "gold"
    else:
        check = f"analytic<={case['max_error']:g}"
    return f"{case['size']:5s} np={case['np']:<2d} {case['input']:22s} {check:16s} {changes}"


def preflight(cases):
    """Problems that stop any case from running (missing solver or inputs)."""
    problems = []
    if shutil.which("sbatch") is None:
        problems.append("sbatch not found: run the tests on a machine with Slurm")
    if not SLURM_TEMPLATE.exists():
        problems.append(f"{SLURM_TEMPLATE} not found")
    if not SOLVER.exists():
        problems.append(f"{SOLVER} not found: build it first (make)")
    missing = sorted({c["input"] for c in cases if not (INPUTS / c["input"]).exists()})
    if missing:
        problems.append(f"missing input file(s) in {INPUTS}: {', '.join(missing)}")
    return problems


def report(results):
    """Print PASS/FAIL lines; return the number of failures."""
    print()
    for name, (ok, msg) in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"\n      {msg}" if msg else ""))
    n_fail = sum(1 for ok, _ in results.values() if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return n_fail


def standalone_main(test_file, case):
    """Entry point for running one test file directly."""
    name = case_name(test_file)
    ap = argparse.ArgumentParser(description=f"lmmhd regression test: {name}")
    ap.add_argument("--update-gold", action="store_true",
                    help="run and store the output as the new gold (gold tests only)")
    ap.add_argument("--keep", action="store_true", help="keep the run directory")
    args = ap.parse_args()

    problems = preflight([case])
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1

    print(f"{name}: {describe(case)}", flush=True)
    results, base = run_tests({name: case}, args.update_gold)
    n_fail = report(results)
    clean_up(results, base, args.keep)
    return 0 if n_fail == 0 else 1