"""Aggregate run summaries and discrete reference solutions as CSV tables."""

import argparse
import csv
from pathlib import Path

from benchmark import EPS, STAR, dno_loss
from csv_results import CHECKPOINTS, METHOD_LABELS, write_rows
import numpy as np
from scipy.optimize import minimize

METRICS = (
    "J_eval",
    "gap_rel",
    "gap_abs_units",
    "u_rel",
    "du_rel",
    "mse_u",
    "mse_du",
    "opt_cpu_s",
    "opt_wall_s",
    "elapsed_s",
    "J_fine",
)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(folder):
    (config,) = read_rows(folder / "run.csv")
    history = np.genfromtxt(folder / "history.csv", delimiter=",", names=True, ndmin=1)
    tail = history["gap_rel"][-min(5000, int(config["updates"])) :]
    row = {
        "N": int(config["n"]),
        "method": config["method"],
        "label": config["label"],
        "tail_updates": len(tail),
        "tail_rel_gap_mean": tail.mean(),
        "tail_rel_gap_std": tail.std(),
        "final_integral_error_rel": config["final_integration_rel_error"],
        "cpu_s_total": history["opt_cpu_s"][-1],
        "negative_gap_count": np.count_nonzero(history["gap_rel"] < 0),
    }
    checkpoints = {r["checkpoint"]: r for r in read_rows(folder / "checkpoints.csv")}
    for name in CHECKPOINTS:
        point = checkpoints.get(name, {})
        step = point.get("step")
        row[f"{name}_step"] = int(float(step)) if step is not None else None
        row.update({f"{name}_{key}": point.get(key) for key in METRICS})
    return row


def discrete_reference(n):
    def objective(interior):
        return dno_loss(np.r_[1, interior, 1], n)

    result = minimize(
        objective,
        np.ones(n - 1),
        jac=True,
        method="L-BFGS-B",
        bounds=[(EPS, None)] * (n - 1),
        options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 5000},
    )
    return dict(
        N=n,
        success=result.success,
        J_piecewise_linear=result.fun,
        normalized_gap=(result.fun - STAR) / STAR,
        iterations=result.nit,
    )


def run(root):
    runs = [summarize(path.parent) for path in root.glob("N*_*/run.csv")]
    if not runs:
        raise ValueError(f"No completed CSV runs in {root}")
    order = list(METHOD_LABELS)
    runs.sort(key=lambda row: (row["N"], order.index(row["method"])))
    reference = [discrete_reference(n) for n in sorted({run["N"] for run in runs})]
    write_rows(root / "summary.csv", tuple(runs[0]), runs)
    write_rows(root / "discrete_reference.csv", tuple(reference[0]), reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/exp2"))
    run(parser.parse_args().out)
