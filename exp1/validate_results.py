import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import J_STAR, eval_grid, exact
from analyze_results import load_runs, TARGETS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    count = 0
    truth = pd.read_csv(a.results / "ground_truth.csv")
    for d, s, h in load_runs(a.results):
        x = eval_grid(int(s.eval_n))
        ue, due = exact(x)
        final = pd.read_csv(d / "solution_final.csv")
        best = pd.read_csv(d / "solution_best.csv")
        cfg = pd.read_csv(d / "config.csv").iloc[0]
        assert np.array_equal(h.step.to_numpy(), np.arange(len(h))), d
        assert all(
            (h[c].diff().dropna() >= 0).all()
            for c in [
                "optimizer_time_s",
                "evaluation_time_s",
                "computation_time_s",
                "io_time_s",
                "wall_time_s",
            ]
        ), d
        assert np.allclose(
            h.computation_time_s, h.optimizer_time_s + h.evaluation_time_s
        ), d
        assert np.allclose(
            h.relative_energy_gap, 0.5 * h.derivative_mse / abs(J_STAR), equal_nan=True
        ), d
        assert np.allclose(
            h.relative_h1_seminorm**2, h.relative_energy_gap, equal_nan=True
        ), d
        assert np.allclose(truth.x, x, rtol=0, atol=1e-15), d
        assert np.allclose(truth.u_exact, ue) and np.allclose(truth.du_exact, due), d
        assert h.loc[h.diagnostic_observed == 0, "integral_error"].isna().all(), d
        assert h.loc[h.diagnostic_observed == 1, "integral_error"].notna().all(), d
        if s.status == "budget_complete":
            assert s.step == cfg.max_steps and h.iloc[-1].step == cfg.max_steps, d
            assert np.isfinite(
                h[
                    ["relative_energy_gap", "mse", "derivative_mse", "energy_eval"]
                ].to_numpy()
            ).all(), d
            assert np.isfinite(
                h.iloc[1:][
                    ["training_loss_before_update", "gradient_norm_before_update"]
                ].to_numpy()
            ).all(), d
        for df, k in [(final, int(s.step)), (best, int(s.best_step))]:
            assert len(df) == len(x) and np.allclose(df.x, x, rtol=0, atol=1e-15), d
            r = h.iloc[k]
            assert np.allclose(
                np.mean((df.u_pred - ue) ** 2),
                r.mse,
                equal_nan=True,
                rtol=1e-9,
                atol=1e-14,
            ), d
            assert np.allclose(
                0.5 * np.mean((df.du_pred - due) ** 2) / abs(J_STAR),
                r.relative_energy_gap,
                equal_nan=True,
                rtol=1e-9,
                atol=1e-14,
            ), d
        assert np.isclose(
            s.best_gap, h.relative_energy_gap.min(), rtol=1e-10, atol=1e-15
        ), d
        assert int(s.best_step) == int(h.loc[h.relative_energy_gap.idxmin(), "step"]), d
        snaps = pd.read_csv(d / "solutions.csv")
        for k, g in snaps.groupby("step"):
            assert len(g) == len(x) and np.allclose(g.x, x, rtol=0, atol=1e-15), d
            r = h.iloc[int(k)]
            assert np.isclose(
                np.mean((g.u_pred - ue) ** 2), r.mse, rtol=1e-9, atol=1e-14
            ), d
            assert np.isclose(
                0.5 * np.mean((g.du_pred - due) ** 2) / abs(J_STAR),
                r.relative_energy_gap,
                rtol=1e-9,
                atol=1e-14,
            ), d
        for target in TARGETS:
            hits = h[h.relative_energy_gap <= target]
            if not hits.empty:
                assert int(hits.iloc[0].step) in set(snaps.step), d
        count += 1
    assert count > 0, "No runs"
    print(
        f"PASS: {count} runs; grid, full history, timing, final/best profiles, snapshots and target crossings"
    )


if __name__ == "__main__":
    main()
