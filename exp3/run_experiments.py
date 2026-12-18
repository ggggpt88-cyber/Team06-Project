"""Run all six final experiments and export CSV data. No graphs or checkpoints."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from models import Config, DTYPE, J_STAR, METHODS, Trainer, build, exact, observe

HERE = Path(__file__).resolve().parent
HISTORY_FIELDS = [
    "method",
    "seed",
    "step",
    "relative_gap",
    "mse_u",
    "mse_du",
    "optimizer_time_s",
    "evaluation_time_s",
    "computation_time_s",
    "training_loss_before_update",
]
SUMMARY_FIELDS = [
    "method",
    "seed",
    "status",
    "steps_completed",
    "best_gap_step",
    "minimum_gap",
    "final_gap",
    "mse_u_at_best_gap",
    "mse_du_at_best_gap",
    "step_to_1pct",
    "time_to_1pct_s",
    "optimizer_time_s",
    "evaluation_time_s",
]


def write_profile(path, x, ue, due, u, du):
    np.savetxt(
        path,
        np.column_stack((x, ue, due, u, du)),
        delimiter=",",
        header="x,u_exact,du_exact,u_pred,du_pred",
        comments="",
    )


def run_method(method, c, root, log_every=1000):
    folder = root / method
    folder.mkdir()  # Refuse to overwrite any earlier run.
    model = build(method, c)
    trainer = Trainer(model, method, c)
    x = (np.arange(c.eval_n, dtype=np.float64) + 0.5) / c.eval_n
    ue, due = exact(x)
    opt_time = eval_time = 0.0
    loss = None
    best = first = None
    status = "budget_complete"
    with (folder / "history.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for step in range(c.steps + 1):
            start = time.perf_counter()
            u, du, mu, md, gap = observe(model, x, ue, due)
            eval_time += time.perf_counter() - start
            writer.writerow(
                dict(
                    method=method,
                    seed=c.seed,
                    step=step,
                    relative_gap=gap,
                    mse_u=mu,
                    mse_du=md,
                    optimizer_time_s=opt_time,
                    evaluation_time_s=eval_time,
                    computation_time_s=opt_time + eval_time,
                    training_loss_before_update=loss,
                )
            )
            if not all(math.isfinite(v) for v in (mu, md, gap)):
                status = "nonfinite_evaluation"
                break
            if best is None or gap < best["gap"]:
                best = dict(
                    gap=gap, step=step, u=u.copy(), du=du.copy(), mse_u=mu, mse_du=md
                )
            if first is None and gap <= 0.01:
                first = dict(step=step, seconds=opt_time)
            if step % 500 == 0 or step == c.steps:
                f.flush()
            if step % log_every == 0 or step == c.steps:
                print(f"{method:13s} {step:5d}/{c.steps}  gap={gap:.9g}", flush=True)
            if step == c.steps:
                break
            start = time.perf_counter()
            try:
                loss = trainer.step()
            except FloatingPointError as exc:
                status = "nonfinite_training"
                print(f"{method}: {exc}", flush=True)
                opt_time += time.perf_counter() - start
                break
            opt_time += time.perf_counter() - start
    if best is None:
        raise RuntimeError(f"{method}: no finite evaluation state.")
    write_profile(folder / "best_gap_profile.csv", x, ue, due, best["u"], best["du"])
    write_profile(folder / "final_profile.csv", x, ue, due, u, du)
    result = dict(
        method=method,
        seed=c.seed,
        status=status,
        steps_completed=step,
        best_gap_step=best["step"],
        minimum_gap=best["gap"],
        final_gap=gap,
        mse_u_at_best_gap=best["mse_u"],
        mse_du_at_best_gap=best["mse_du"],
        step_to_1pct=None if first is None else first["step"],
        time_to_1pct_s=None if first is None else first["seconds"],
        optimizer_time_s=opt_time,
        evaluation_time_s=eval_time,
    )
    with (folder / "summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerow(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument(
        "--out",
        type=Path,
        help="Fresh output directory; existing directories are refused.",
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument(
        "--steps", type=int, help="Explicit budget override, e.g. for a smoke check."
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--log-every", type=int, default=1000)
    args = parser.parse_args()
    raw = json.loads(args.config.read_text(encoding="utf8"))
    defaults = raw.pop("methods")
    c = Config(**raw)
    if args.steps is not None:
        c = replace(c, steps=args.steps)
    if args.seed is not None:
        c = replace(c, seed=args.seed)
    c.validate()
    methods = args.methods or defaults
    if (
        not methods
        or any(m not in METHODS for m in methods)
        or len(set(methods)) != len(methods)
    ):
        parser.error("Select unique methods from the six final methods.")
    if args.log_every < 1:
        parser.error("--log-every must be positive.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = (args.out or HERE / "results" / stamp).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(c.threads)
    torch.set_default_dtype(DTYPE)
    info = dict(
        settings=asdict(c),
        methods=methods,
        device="cpu",
        dtype="float64",
        J_star=J_STAR,
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        platform=platform.platform(),
        created_utc=stamp,
        status="running",
        problem_definition="-u''=4*pi^2*sin(2*pi*x), u(0)=u(1)=0, exact u=sin(2*pi*x)",
        relative_gap="0.5*mean((u_pred_prime-u_exact_prime)^2)/abs(J_star)",
        profile_checkpoint="minimum evaluation relative gap for each method",
        optimizer_time="training update only; excludes evaluation, CSV writing and checkpoint selection",
    )
    settings = info.pop("settings")
    info["methods"] = ",".join(methods)
    metadata = {**settings, **info}

    def write_run_info():
        with (out / "run_info.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(metadata))
            writer.writeheader()
            writer.writerow(metadata)

    write_run_info()
    summaries = []
    try:
        for method in methods:
            summaries.append(run_method(method, c, out, args.log_every))
        with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            w.writeheader()
            w.writerows(summaries)
        metadata["status"] = (
            "complete"
            if all(s["status"] == "budget_complete" for s in summaries)
            else "incomplete"
        )
    except Exception:
        metadata["status"] = "failed"
        raise
    finally:
        write_run_info()
    print(f"CSV output: {out}", flush=True)
    if metadata["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
