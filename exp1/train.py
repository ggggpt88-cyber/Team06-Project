"""Long-run Poisson benchmark; no gap-based stopping. CPU/float64."""

import argparse
import csv
import hashlib
import platform
import time
from importlib.metadata import version
from importlib.util import find_spec
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import (
    Config,
    DTYPE,
    METHODS,
    REFERENCE,
    J_STAR,
    eval_grid,
    exact,
    metrics,
    discrete_values,
    discrete_energy,
    tensor,
    density,
)
from methods import BUILDERS
from reference import solve_reference

TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)
FIELDS = [
    "step",
    "optimizer_time_s",
    "evaluation_time_s",
    "computation_time_s",
    "io_time_s",
    "wall_time_s",
    "training_loss_before_update",
    "gradient_norm_before_update",
    "learning_rate",
    "energy_eval",
    "energy_gap",
    "relative_energy_gap",
    "energy_gap_direct",
    "mse",
    "derivative_mse",
    "relative_l2",
    "relative_h1_seminorm",
    "diagnostic_observed",
    "integral_estimate",
    "integral_error",
    "integral_error_single_batch",
    "integral_signed_error",
    "mc_integral_mean",
    "mc_integral_std",
    "mc_integral_rmse",
    "mc_integral_mae",
    "ode_residual_rms",
    "ode_residual_mean",
    "discrete_optimization_gap",
]


def runtime_info(threads):
    source = Path(__file__).resolve().parent
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        platform=platform.platform(),
        processor=platform.processor(),
        threads=threads,
        dtype="float64",
        device="cpu",
        packages={
            k: version(k)
            for k in ["numpy", "scipy", "pandas", "torch", "cvxpy", "osqp"]
            if find_spec(k) is not None
        },
        source_sha256={
            k: hashlib.sha256((source / k).read_bytes()).hexdigest()
            for k in ["common.py", "methods.py", "train.py", "reference.py"]
        },
    )


def append_csv(path, fields, rows):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def save_solution(path, x, u, du):
    ue, due = exact(x)
    pd.DataFrame(dict(x=x, u_pred=u, du_pred=du, u_exact=ue, du_exact=due)).to_csv(
        path, index=False
    )


def core_metrics(x, u, du, ue, due):
    mse = float(np.mean((u - ue) ** 2))
    dm = float(np.mean((du - due) ** 2))
    j = float(np.mean(0.5 * du**2 - np.pi**2 * np.sin(np.pi * x) * u))
    return dict(
        mse=mse,
        derivative_mse=dm,
        relative_l2=np.sqrt(mse / np.mean(ue**2)),
        relative_h1_seminorm=np.sqrt(dm / np.mean(due**2)),
        energy_eval=j,
        energy_gap=0.5 * dm,
        relative_energy_gap=0.5 * dm / abs(J_STAR),
        energy_gap_direct=j - J_STAR,
    )


def diagnostics(model, method, x, u, du, j, ref):
    if method == "DNO":
        estimate = discrete_energy(model.full().detach().numpy())
        extra = {"discrete_optimization_gap": estimate - discrete_energy(ref)}
    elif method == "NN-Quad":
        estimate = float(model.integral(False).detach())
        extra = {}
    elif method == "NN-MC":
        from common import neural_values

        t = model.diagnostic_points.reshape(-1, 1).clone().requires_grad_(True)
        v, dv = neural_values(model.net, t)
        estimates = density(t, v, dv).detach().reshape(32, model.n).mean(dim=1).numpy()
        errors = (estimates - j) / abs(J_STAR)
        estimate = float(estimates[0])
        extra = dict(
            mc_integral_mean=float(estimates.mean()),
            mc_integral_std=float(estimates.std(ddof=1)),
            mc_integral_mae=float(np.mean(abs(errors))),
            mc_integral_rmse=float(np.sqrt(np.mean(errors**2))),
        )
    else:
        t = tensor(x).requires_grad_(True)
        from common import diff

        dz = diff(model.z(t), t).detach().numpy().ravel()
        r = dz - (0.5 * du**2 - np.pi**2 * np.sin(np.pi * x) * u)
        estimate = float(model.I.detach())
        extra = dict(
            ode_residual_rms=float(np.sqrt(np.mean(r**2))),
            ode_residual_mean=float(np.mean(r)),
        )
    signed = (estimate - j) / abs(J_STAR)
    return dict(
        integral_estimate=estimate,
        integral_signed_error=signed,
        integral_error_single_batch=abs(signed),
        integral_error=extra.get("mc_integral_mae", abs(signed)),
        **extra,
    )


def run_method(method, cfg, x, ref, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg.seed)
    model = BUILDERS[method](cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    ue, due = exact(x)
    step = 0
    opt_time = eval_time = io_time = 0.0
    hits = {}
    best_gap = float("inf")
    best_step = None
    best_u = None
    best_du = None
    pending = []
    last_loss = grad_norm = float("nan")
    status = "budget_complete"
    start = time.perf_counter()
    config = dict(
        **asdict(cfg),
        method=method,
        targets=",".join(map(str, TARGETS)),
        stop_policy="fixed update count; targets logged only",
    )
    append_csv(out / "config.csv", tuple(config), [config])

    def observe():
        nonlocal eval_time, io_time, best_gap, best_step, best_u, best_du
        t = time.perf_counter()
        u, du = model.values(x)
        row = core_metrics(x, u, du, ue, due)
        gap = row["relative_energy_gap"]
        finite = bool(
            np.isfinite(u).all() and np.isfinite(du).all() and np.isfinite(gap)
        )
        newly = [str(g) for g in TARGETS if finite and gap <= g and str(g) not in hits]
        periodic = step % cfg.checkpoint_every == 0 or step == cfg.max_steps
        diag = finite and (step % cfg.diagnostic_every == 0 or periodic or bool(newly))
        row["diagnostic_observed"] = int(diag)
        if diag:
            row.update(diagnostics(model, method, x, u, du, row["energy_eval"], ref))
        eval_time += time.perf_counter() - t
        row.update(
            step=step,
            optimizer_time_s=opt_time,
            evaluation_time_s=eval_time,
            computation_time_s=opt_time + eval_time,
            io_time_s=io_time,
            wall_time_s=time.perf_counter() - start,
            training_loss_before_update=last_loss,
            gradient_norm_before_update=grad_norm,
            learning_rate=opt.param_groups[0]["lr"],
        )
        pending.append(row)
        for g in newly:
            hits[g] = step
        t = time.perf_counter()
        if finite and gap < best_gap:
            best_gap = gap
            best_step = step
            best_u = u.copy()
            best_du = du.copy()
        if periodic or newly or not finite:
            append_csv(out / "history.csv", FIELDS, pending)
            pending.clear()
            if finite:
                why = ";".join(
                    (["periodic"] if periodic else []) + ["target_" + g for g in newly]
                )
                append_csv(
                    out / "solutions.csv",
                    ["step", "reason", "x", "u_pred", "du_pred"],
                    (
                        dict(step=step, reason=why, x=a, u_pred=b, du_pred=c)
                        for a, b, c in zip(x, u, du)
                    ),
                )
        io_time += time.perf_counter() - t
        return row, u, du, finite

    row, u, du, finite = observe()
    while step < cfg.max_steps and finite:
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = model.loss()
        if not torch.isfinite(loss).item():
            opt_time += time.perf_counter() - t
            status = "nonfinite_loss"
            break
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        grad_norm = float(torch.sqrt(sum(g.detach().square().sum() for g in grads)))
        if not np.isfinite(grad_norm):
            opt_time += time.perf_counter() - t
            status = "nonfinite_gradient"
            break
        opt.step()
        last_loss = float(loss.detach())
        step += 1
        opt_time += time.perf_counter() - t
        row, u, du, finite = observe()
        if step % 5000 == 0:
            print(
                f"{out}: {step}/{cfg.max_steps}, gap={row['relative_energy_gap']:.4g}",
                flush=True,
            )
    if not finite:
        status = "nonfinite_solution"
    # Failure before update: last evaluated iterate remains available; do not label it as convergence.
    if finite and not row.get("diagnostic_observed", 0):
        # Failure termination only; regular terminal step always has diagnostics.
        t = time.perf_counter()
        row.update(diagnostics(model, method, x, u, du, row["energy_eval"], ref))
        eval_time += time.perf_counter() - t
        row.update(
            diagnostic_observed=1,
            evaluation_time_s=eval_time,
            computation_time_s=opt_time + eval_time,
        )
    if pending:
        t = time.perf_counter()
        append_csv(out / "history.csv", FIELDS, pending)
        pending.clear()
        io_time += time.perf_counter() - t
    t = time.perf_counter()
    save_solution(out / "solution_final.csv", x, u, du)
    if best_step is not None:
        save_solution(out / "solution_best.csv", x, best_u, best_du)
    io_time += time.perf_counter() - t
    final = dict(**row)
    final.update(
        method=method,
        seed=cfg.seed,
        train_n=cfg.train_n,
        eval_n=cfg.eval_n,
        status=status,
        best_gap=best_gap,
        best_step=best_step,
        optimizer_time_s=opt_time,
        evaluation_time_s=eval_time,
        computation_time_s=opt_time + eval_time,
        io_time_s=io_time,
        wall_time_s=time.perf_counter() - start,
    )
    pd.DataFrame([final]).to_csv(out / "summary.csv", index=False)
    print(
        f"{out}: {status}, step={step}, gap={row['relative_energy_gap']:.6g}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-n", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--eval-n", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=50000)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--diagnostic-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--ode-weight", type=float, default=10)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--reference-backend", choices=["auto", "scipy", "cvxpy"], default="auto"
    )
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--out", type=Path, default=Path("results/exp1"))
    a = p.parse_args()
    if any(n < 2 or n >= a.eval_n or a.eval_n % n for n in a.train_n) or any(
        not np.isfinite(v) or v <= 0
        for v in [
            a.max_steps,
            a.checkpoint_every,
            a.diagnostic_every,
            a.lr,
            a.ode_weight,
            a.width,
            a.depth,
            a.threads,
        ]
    ):
        p.error("Invalid settings; eval-n must be a multiple of each train-n.")
    if any(len(set(v)) != len(v) for v in [a.train_n, a.seeds, a.methods]):
        p.error("Duplicate settings.")
    if any(seed < 0 for seed in a.seeds):
        p.error("Seeds must be nonnegative.")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(DTYPE)
    x = eval_grid(a.eval_n)
    ue, due = exact(x)
    runtime = runtime_info(a.threads)
    for key in ("packages", "source_sha256"):
        runtime.update(
            {f"{key}.{name}": value for name, value in runtime.pop(key).items()}
        )
    append_csv(a.out / "runtime.csv", tuple(runtime), [runtime])
    save_solution(a.out / "ground_truth.csv", x, ue, due)
    for n in a.train_n:
        d = a.out / f"N{n}"
        d.mkdir(exist_ok=True)
        ref, backend, elapsed = solve_reference(n, a.reference_backend)
        ur, dur = discrete_values(ref, x)
        save_solution(d / "solution_reference.csv", x, ur, dur)
        pd.DataFrame(dict(x=np.linspace(0, 1, n + 1), u=ref)).to_csv(
            d / "reference_nodes.csv", index=False
        )
        reference = dict(
            method=REFERENCE,
            train_n=n,
            seed=-1,
            status="reference_solved",
            computation_time_s=elapsed,
            reference_backend=backend,
            **metrics(x, ur, dur, discrete_energy(ref)),
        )
        pd.DataFrame([reference]).to_csv(d / "reference_summary.csv", index=False)
        for seed in a.seeds:
            cfg = Config(
                train_n=n,
                eval_n=a.eval_n,
                width=a.width,
                depth=a.depth,
                lr=a.lr,
                ode_weight=a.ode_weight,
                max_steps=a.max_steps,
                checkpoint_every=a.checkpoint_every,
                diagnostic_every=a.diagnostic_every,
                seed=seed,
            )
            for method in a.methods:
                run_method(method, cfg, x, ref, d / method / f"seed{seed}")


if __name__ == "__main__":
    main()
