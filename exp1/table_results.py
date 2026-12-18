"""Export the benchmark table from CSV results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import J_STAR, METHODS, eval_grid, exact


def collect(root, seed):
    summaries = pd.read_csv(root / "summary_per_run.csv", float_precision="round_trip")
    summaries = summaries[summaries.seed == seed]
    if summaries.empty:
        raise ValueError(f"No runs for seed {seed} in {root}")
    rows = []
    for n in sorted(summaries.train_n.unique()):
        nd = root / f"N{n}"
        ref = pd.read_csv(
            nd / "reference_summary.csv", float_precision="round_trip"
        ).iloc[0]
        rows.append(
            dict(
                train_n=int(n),
                method="QP reference",
                selected_gap=ref.relative_energy_gap,
                selected_mse=ref.mse,
                selected_derivative_mse=ref.derivative_mse,
                selected_step=np.nan,
                final_gap=ref.relative_energy_gap,
                tail_gap_mean=np.nan,
                tail_gap_std=np.nan,
                integral_error=ref.integral_error,
                optimizer_time_s=np.nan,
                computation_time_s=ref.computation_time_s,
                common_compute_budget_s=np.nan,
                common_compute_gap=np.nan,
                target_1e2_s=np.nan,
                target_1e3_s=np.nan,
            )
        )
        for method in METHODS:
            subset = summaries[(summaries.train_n == n) & (summaries.method == method)]
            if subset.empty:
                continue
            if len(subset) != 1:
                raise ValueError(f"Duplicate run for N{n}/{method}/seed{seed}")
            s = subset.iloc[0]
            d = nd / method / f"seed{seed}"
            best = pd.read_csv(d / "solution_best.csv", float_precision="round_trip")
            ue, due = exact(best.x.to_numpy())
            dm = float(np.mean((best.du_pred.to_numpy() - due) ** 2))
            gap = 0.5 * dm / abs(J_STAR)
            mse = float(np.mean((best.u_pred.to_numpy() - ue) ** 2))
            if not np.allclose(best.x, eval_grid(len(best)), rtol=0, atol=1e-15):
                raise ValueError("Unexpected evaluation grid")
            if not np.isclose(gap, s.best_gap, rtol=1e-9, atol=1e-14):
                raise ValueError("Best solution metric mismatch")
            rows.append(
                dict(
                    train_n=int(n),
                    method=method,
                    selected_gap=gap,
                    selected_mse=mse,
                    selected_derivative_mse=dm,
                    selected_step=int(s.best_step),
                    final_gap=s.last_gap,
                    tail_gap_mean=s.tail_gap_mean,
                    tail_gap_std=s.tail_gap_std,
                    integral_error=s.integral_error,
                    optimizer_time_s=s.optimizer_time_s,
                    computation_time_s=s.computation_time_s,
                    common_compute_budget_s=s.common_compute_budget_s,
                    common_compute_gap=s.common_compute_gap,
                    target_1e2_s=s["time_to_1e-02_s"],
                    target_1e3_s=s["time_to_1e-03_s"],
                )
            )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    root = a.results
    data = collect(root, a.seed)
    data.to_csv(root / "table_metrics.csv", index=False)


if __name__ == "__main__":
    main()
