"""CSV-only post-processing. Never extrapolate a curve past its observed horizon."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import METHODS, REFERENCE

TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)


def load_runs(root):
    for path in sorted(root.glob("N*/*/seed*/history.csv")):
        d = path.parent
        if not (d / "summary.csv").is_file():
            continue
        s = pd.read_csv(d / "summary.csv", float_precision="round_trip").iloc[0]
        h = pd.read_csv(path, float_precision="round_trip")
        yield d, s, h


def common_budgets(root):
    """Observed common horizons within each N, across methods and seeds."""
    limits = {}
    for d, s, h in load_runs(root):
        n = int(s.train_n)
        for axis in ["step", "optimizer_time_s", "computation_time_s"]:
            key = (n, axis)
            limits[key] = min(limits.get(key, np.inf), h.iloc[-1][axis])
    rows = []
    for d, s, h in load_runs(root):
        for axis in ["step", "optimizer_time_s", "computation_time_s"]:
            cutoff = limits[int(s.train_n), axis]
            r = h[h[axis] <= cutoff].iloc[-1]
            rows.append(
                dict(
                    train_n=int(s.train_n),
                    method=s.method,
                    seed=int(s.seed),
                    budget_axis=axis,
                    budget=cutoff,
                    observed_axis_value=r[axis],
                    step=int(r.step),
                    relative_energy_gap=r.relative_energy_gap,
                    mse=r.mse,
                    derivative_mse=r.derivative_mse,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(root / "common_budget_comparison.csv", index=False)
    return result


def analyze(root, step=None, time_s=None, time_column="optimizer_time_s", tail=5000):
    rows = []
    selected = []
    targets = []
    for d, s, h in load_runs(root):
        base = dict(
            method=s.method, train_n=int(s.train_n), seed=int(s.seed), status=s.status
        )
        updates = h[h.step > 0]
        tail_values = updates.relative_energy_gap.tail(tail)
        previous = updates.relative_energy_gap.iloc[
            max(0, len(updates) - 2 * tail) : max(0, len(updates) - tail)
        ]
        row = dict(
            **base,
            target_time_column=time_column,
            iterations=int(s.step),
            computation_time_s=s.computation_time_s,
            optimizer_time_s=s.optimizer_time_s,
            wall_time_s=s.wall_time_s,
            last_gap=s.relative_energy_gap,
            mse=s.mse,
            derivative_mse=s.derivative_mse,
            integral_error=s.get("integral_error", np.nan),
            best_gap=s.best_gap,
            best_step=s.best_step,
            tail_gap_mean=tail_values.mean(),
            tail_gap_std=tail_values.std(),
            tail_n=len(tail_values),
            previous_tail_gap_mean=previous.mean(),
            tail_gap_min=tail_values.min(),
            tail_gap_max=tail_values.max(),
        )
        for g in TARGETS:
            key = f"{g:.0e}"
            hit = h[np.isfinite(h.relative_energy_gap) & (h.relative_energy_gap <= g)]
            reached = not hit.empty
            r = hit.iloc[0] if reached else None
            row[f"time_to_{key}_s"] = r[time_column] if reached else np.nan
            targets.append(
                dict(
                    **base,
                    target=g,
                    reached=reached,
                    step=r.step if reached else np.nan,
                    time_s=r[time_column] if reached else np.nan,
                    time_column=time_column,
                )
            )
        rows.append(row)
        if step is not None or time_s is not None:
            axis = "step" if step is not None else time_column
            cutoff = step if step is not None else time_s
            avail = h[h[axis] <= cutoff]
            covered = h[axis].max() >= cutoff
            if step is not None:
                avail = avail[avail.step == step]
            r = avail.iloc[-1] if covered and not avail.empty else None
            selected.append(
                dict(
                    **base,
                    budget_axis=axis,
                    budget=cutoff,
                    covered=covered and r is not None,
                    **{
                        k: (r[k] if r is not None else np.nan)
                        for k in [
                            "step",
                            "optimizer_time_s",
                            "computation_time_s",
                            "relative_energy_gap",
                            "mse",
                            "derivative_mse",
                            "energy_eval",
                        ]
                    },
                )
            )
    if not rows:
        raise ValueError("No completed runs found.")
    data = pd.DataFrame(rows)
    common = common_budgets(root)
    for axis, prefix in [
        ("optimizer_time_s", "common_optimizer"),
        ("computation_time_s", "common_compute"),
    ]:
        selected_common = common[common.budget_axis == axis][
            ["train_n", "method", "seed", "budget", "step", "relative_energy_gap"]
        ]
        data = data.merge(
            selected_common.rename(
                columns={
                    "budget": prefix + "_budget_s",
                    "step": prefix + "_step",
                    "relative_energy_gap": prefix + "_gap",
                }
            ),
            on=["train_n", "method", "seed"],
            validate="one_to_one",
        )
    data.to_csv(root / "summary_per_run.csv", index=False)
    pd.DataFrame(targets).to_csv(root / "target_hits.csv", index=False)
    if selected:
        pd.DataFrame(selected).to_csv(root / "budget_comparison.csv", index=False)
    # Single final table, numeric mean/std plus counts. No average over different N.
    table = []
    keys = [
        "iterations",
        "computation_time_s",
        "optimizer_time_s",
        "last_gap",
        "mse",
        "derivative_mse",
        "integral_error",
        "best_gap",
        "tail_gap_mean",
        "tail_gap_std",
        "common_optimizer_budget_s",
        "common_optimizer_step",
        "common_optimizer_gap",
        "common_compute_budget_s",
        "common_compute_step",
        "common_compute_gap",
    ] + [f"time_to_{g:.0e}_s" for g in TARGETS]
    for (n, m), g in data.groupby(["train_n", "method"], sort=False):
        r = dict(
            train_n=n,
            method=m,
            runs=len(g),
            budget_completed=int((g.status == "budget_complete").sum()),
            target_time_column=time_column,
            time_scope="training plus evaluation; excludes I/O",
        )
        for k in keys:
            v = g[k].dropna()
            r[k + "_mean"] = v.mean()
            r[k + "_std"] = v.std(ddof=1)
            r[k + "_count"] = len(v)
        table.append(r)
    for p in sorted(root.glob("N*/reference_summary.csv")):
        s = pd.read_csv(p).iloc[0]
        r = dict(
            train_n=int(s.train_n),
            method=REFERENCE,
            runs=1,
            budget_completed=np.nan,
            computation_time_s_mean=s.computation_time_s,
            last_gap_mean=s.relative_energy_gap,
            mse_mean=s.mse,
            derivative_mse_mean=s.derivative_mse,
            integral_error_mean=s.integral_error,
            reference_backend=s.reference_backend,
            time_scope="reference setup and solve; includes first backend import",
        )
        for k in list(r):
            if k.endswith("_mean"):
                r[k[:-5] + "_count"] = 1
                r[k[:-5] + "_std"] = np.nan
        table.append(r)
    t = pd.DataFrame(table)
    t["order"] = t.method.map({m: i for i, m in enumerate((REFERENCE,) + METHODS)})
    t = t.sort_values(["train_n", "order"]).drop(columns="order")
    t.to_csv(root / "comparison_table.csv", index=False)
    # Readable console table; full numeric table retains other diagnostics.
    print(
        t[
            [
                "train_n",
                "method",
                "runs",
                "iterations_mean",
                "optimizer_time_s_mean",
                "last_gap_mean",
                "mse_mean",
                "integral_error_mean",
                "time_to_1e-02_s_mean",
                "time_to_1e-03_s_mean",
            ]
        ].to_string(index=False)
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    b = p.add_mutually_exclusive_group()
    b.add_argument("--step", type=int)
    b.add_argument("--time-s", type=float)
    p.add_argument(
        "--time-column",
        choices=["optimizer_time_s", "computation_time_s", "wall_time_s"],
        default="optimizer_time_s",
    )
    p.add_argument("--tail", type=int, default=5000)
    a = p.parse_args()
    if (
        a.tail <= 0
        or (a.step is not None and a.step < 0)
        or (a.time_s is not None and a.time_s < 0)
    ):
        p.error("Invalid budget or tail.")
    analyze(a.results, a.step, a.time_s, a.time_column, a.tail)


if __name__ == "__main__":
    main()
