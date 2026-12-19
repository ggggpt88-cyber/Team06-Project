# Team 06 · Neural Integral Learning for Variational Optimization

This repository contains the one-turn Poisson benchmark, the minimum-surface benchmark and the two-turn Poisson experiment. The three Python experiments write CSV results when run.

## Setup

From the repository root, with Python 3.11 or newer:

```text
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then install the dependencies.

```text
python -m pip install -r requirements.txt
```

All experiments use CPU and double precision. The minimum-surface solver uses NumPy/SciPy with one BLAS thread per run. The two-turn solver uses PyTorch with one thread by default.

## Reproduce the experiments

Run the commands below from the repository root. Each output directory must be new. All three experiments include DNO, DRM-GL, DRM-MC and PINNtegrate. The third also includes Fast-I and Analytical-I.

### exp1

One-turn Poisson problem. The CLI names `NN-Quad` and `NN-MC` correspond to DRM-GL and DRM-MC.

```text
python exp1/train.py --train-n 32 --reference-backend scipy --out results/exp1
```

This runs the four methods with seed 0, 50,000 Adam updates, learning rate 0.001,
1,024 independent evaluation midpoints, and a PINN residual weight of 10.
The neural models have three 64-unit Tanh layers. The DNO reference solves the
same discrete quadratic objective with SciPy's banded solver. To use the
original optional CVXPY/OSQP reference, install `cvxpy` and `osqp` and pass
`--reference-backend cvxpy`. The reference backend does not change the
training loss or the optimizer updates. With no `--train-n` flag, the runner
uses N=16, 32 and 64. Pass `--max-steps 12` for a short check in a fresh directory.

Each method writes `config.csv`, `history.csv`, `solution_best.csv`,
`solution_final.csv`, `solutions.csv` (periodic and first-target profiles)
and `summary.csv`. The run records optimizer-only time separately from
evaluation and CSV I/O. The summary table uses the minimum observed
evaluation gap to select each solution profile. Binary model and optimizer
checkpoints are omitted, so extending the update budget requires a fresh run.


### exp2

Minimum-surface problem.

```text
python exp2/benchmark.py --n 32 --out results/exp2
```

This runs seed 0, 50,000 Adam updates per method, learning rate 0.001, PINN residual weight 10 and a separate 512-point weighted evaluation rule. The exact reference is the catenoid with unit endpoint radii and area approximately 5.991797. Use `--n 16 32 64` for all training resolutions in a single run. The CLI names `Quad`, `MC` and `PINN` correspond to DRM-GL, DRM-MC and PINNtegrate.

The run directory contains one subdirectory per method and resolution. Each has `history.csv`, `checkpoints.csv`, `best_gap_profile.csv`, `final_profile.csv`, `run.csv` and any threshold profiles actually reached. The checkpoints include the first nonnegative gap at or below 1%, the smallest nonnegative evaluation gap and the final update.

### exp3

Two-turn Poisson problem.

```text
python exp3/run_experiments.py --out results/exp3
```

The `Config` class in `exp3/models.py` sets seed 0, N=32, 512 independent evaluation midpoints, 30,000 Adam updates, network width 64 with three Tanh hidden layers and a base learning rate of 0.001. PINNtegrate, Fast-I and Analytical-I all use a residual weight of 1. Fast-I uses 0.01 for the integral scalar. Analytical-I updates that scalar towards its conditional minimizer on the current batch using a relaxation factor of 0.2.

Each method writes `history.csv`, `best_gap_profile.csv`, `final_profile.csv` and `summary.csv`. The run root also has a combined `summary.csv` and `run_info.csv`. The training history starts at step zero. The relative gap is half the mean squared derivative error divided by the absolute analytical objective. Threshold time includes optimizer updates and excludes evaluation and file output.

For a quick run, add `--steps 10` and use a fresh output directory. Optimizer times depend on the runtime and hardware.
