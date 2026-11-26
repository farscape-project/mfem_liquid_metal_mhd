# Regression tests

One file per test: `test_<name>.py` defines that test's CASE and can be run on
its own. `run_regression.py` runs several together.

    python3 tests/regression/test_hunt_small.py              # one test
    python3 tests/regression/test_lid_np1.py --update-gold   # (re)create its gold

    python3 tests/regression/run_regression.py               # all small tests
    python3 tests/regression/run_regression.py --size all    # incl. large ones
    python3 tests/regression/run_regression.py hunt_small lid_np1
    python3 tests/regression/run_regression.py --list

| File                  | Contents                                                    |
|-----------------------|-------------------------------------------------------------|
| `test_*.py`           | one test each (the CASE dictionary)                         |
| `regression.py`       | shared code: params.in handling, running, checking          |
| `run_regression.py`   | finds the test_*.py files and runs a selection              |
| `compare_baseline.py` | log comparison used by gold tests                           |
| `duct_analytic.py`    | Hunt/Shercliff analytic solution (importable plotting script)|
| `run.slurm`           | Slurm job script template used for every run                |
| `inputs/*.in`         | params.in for each problem                                  |
| `gold/<name>/`        | simulation.log for each gold test                           |

Each test copies its input file from inputs/ into a run directory as
params.in, sets the values in its `params` entry (mesh size, run length, ...),
and runs ./lmmhd_solver there. Every key a test changes must already be in the
input file; a missing key is reported as an error.

## Adding a test

Copy the closest test_*.py to test_<new name>.py and edit CASE. The file name
(without test_) is the test name; run_regression.py picks it up automatically.
For a gold test, create its gold once with `python3 tests/regression/test_<new name>.py --update-gold`.

## Two kinds of check

* gold (lid-driven cavity): simulation.log must match gold/<name>/simulation.log
  to round-off.
* analytic (Hunt, Shercliff): with centreline_x >= 0 the solver writes
  centreline.csv at the end of the run, and duct_analytic.py computes the
  relative L2 error of the streamwise velocity along both centrelines against
  the Hunt / Shercliff solution. The test passes if both errors are <= max_error.
  Re, kappa, Ly, Lz and By/Bz are read from the params.in the test ran with
  (Ha = sqrt(kappa*Re)).

## Setting up the duct tests

1. inputs/hunt.in and inputs/shercliff.in: copies of your params.in for each
   problem. The files in the package are examples only.
2. In each duct test file choose nx/ny/nz, centreline_x (a cross-section where
   the flow is fully developed) and t_final (long enough to reach steady state).
3. Run each once, look at the printed errors (and the plot:
   python3 tests/regression/duct_analytic.py <run dir>/centreline.csv Ha Re dB),
   and set max_error a little above the error you get, e.g. 1.2x.

## Slurm

Every test runs as a Slurm job. run.slurm in this folder is the job script
template: for each test regression.py fills in the job name, --ntasks (the
test's np), --time (the test's `time`, default 1:00:00) and the solver path,
writes it into the test's run directory and submits it with `sbatch --wait`.
All selected tests are submitted together; the runner waits for them and then
checks the results. Edit run.slurm if the partition or modules change.

Run directories are created under tests/regression/runs/<date-time>/<test>/
(on the shared filesystem, so the compute nodes can see them). Directories of
passing tests are deleted afterwards unless --keep is given; failing ones are
kept with their stdout.*, stderr.*, params.in and logs. Add to .gitignore:

    tests/regression/runs/