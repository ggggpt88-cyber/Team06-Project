"""Train the minimum-surface models and save CSV results."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import (
    EPS, FIELDS, METHOD_LABELS, STAR, Net, adam, dno_loss, eval_grid,
    reference, reverse_u, save_run, score, solution,
)
import numpy as np
from numpy.polynomial.legendre import leggauss


def run_job(arg):
    n, method, steps, seed, eval_n, lr, penalty, out = arg
    folder = Path(out) / f"N{n}_{method}"
    folder.mkdir()
    init = np.random.default_rng(seed)
    batches = np.random.default_rng(seed + 100003)
    net = Net(init)
    aux = Net(init)
    I = np.array([2 * np.pi])
    nodes = np.ones(n + 1)
    params = [nodes[1:-1]] if method == "DNO" else net.params.copy()
    if method == "PINN":
        params += aux.params + [I]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    gl, gw = leggauss(n)
    fixed_x = (gl[:, None] + 1) / 2
    fixed_w = gw[:, None] / 2
    x, w = eval_grid(eval_n)
    ref = reference(x)
    best = np.inf
    records = {}
    history = np.empty((steps + 1, len(FIELDS)))
    curves = {}
    states = {}

    def predict(grid):
        if method == "DNO":
            location = grid * n
            idx = np.minimum(location.astype(int), n - 1)
            frac = location - idx
            return nodes[idx] * (1 - frac) + nodes[idx + 1] * frac, (
                nodes[idx + 1] - nodes[idx]
            ) * n
        u, du, _ = solution(net, grid)
        return u, du

    def save(key, k):
        records[key] = k
        curves[key] = np.column_stack((x, u, du))
        states[key] = [p.copy() for p in params]

    cpu = wall = 0.0
    start = time.perf_counter()
    loss = np.nan
    for k in range(steps + 1):
        if k:
            t = time.perf_counter()
            ct = time.process_time()
            if method == "DNO":
                loss, grad = dno_loss(nodes, n)
                grads = [grad]
            else:
                pt = fixed_x if method == "Quad" else batches.random((n, 1))
                u, du, rec = solution(net, pt, True)
                norm = np.hypot(1, du)
                dens = 2 * np.pi * u * norm
                if method == "PINN":
                    av, ad, st = aux.forward(pt, True)
                    g = pt * (1 - pt)
                    dg = 1 - 2 * pt
                    res = I[0] + dg * av + g * ad - dens
                    loss = I[0] + penalty * np.mean(res**2)
                    grad_z = 2 * penalty / n * res
                    weight = -grad_z
                    aux_grad = aux.backward(st, dg * grad_z, g * grad_z) + [
                        np.array([1 + grad_z.sum()])
                    ]
                else:
                    weight = fixed_w if method == "Quad" else 1 / n
                    loss = np.sum(weight * dens)
                grads = reverse_u(
                    net,
                    rec,
                    weight * (2 * np.pi) * norm,
                    weight * (2 * np.pi) * u * du / norm,
                )
                if method == "PINN":
                    grads += aux_grad
            adam(params, grads, m, v, k, lr)
            if method == "DNO":
                np.maximum(params[0], EPS, out=params[0])
            cpu += time.process_time() - ct
            wall += time.perf_counter() - t
        u, du = predict(x)
        vals = score(x, w, u, du, ref)
        J, delta, gap, err = vals[:4]
        if not np.all(np.isfinite(vals)) or not np.isfinite(loss) and k:
            raise FloatingPointError(f"{folder} step {k}")
        history[k] = [
            k,
            cpu,
            wall,
            time.perf_counter() - start,
            loss,
            *vals,
            I[0] if method == "PINN" else np.nan,
        ]
        for name, qualified in [
            ("abs01", 0 <= delta <= 0.01),
            ("rel01", 0 <= gap <= 0.01),
            ("rel001", 0 <= gap <= 0.001),
            ("u01", err <= 0.01),
        ]:
            if qualified and name not in records:
                save(name, k)
        if 0 <= gap < best:
            best = gap
            save("best", k)
        if k == steps:
            save("final", k)
        if k and k % 5000 == 0:
            print(f"N={n} {method} {k}/{steps} gap={gap:.3g}", flush=True)
    # Audit stored checkpoints using a denser independent rule without altering checkpoint selection.
    xf, wf = eval_grid(eval_n * 8)
    audits = {}
    final_copy = states["final"]
    for key, ps in states.items():
        for dest, src in zip(params, ps):
            dest[:] = src
        uf, df = predict(xf)
        audits[key] = score(xf, wf, uf, df, reference(xf))[0]
    for dest, src in zip(params, final_copy):
        dest[:] = src
    if method == "DNO":
        integration_err = abs(dno_loss(nodes, n)[0] - J) / STAR
    elif method == "PINN":
        integration_err = abs(I[0] - J) / STAR
    elif method == "Quad":
        u, du = predict(fixed_x)
        integration_err = (
            abs(np.sum(fixed_w * 2 * np.pi * u * np.hypot(1, du)) - J) / STAR
        )
    else:
        fresh = np.random.default_rng(seed + 200003).random((32 * n, 1))
        u, du = predict(fresh)
        ests = (2 * np.pi * u * np.hypot(1, du)).reshape(32, n).mean(axis=1)
        integration_err = np.mean(abs(ests - J)) / STAR
    settings = dict(
        n=n,
        method=method,
        updates=steps,
        seed=seed,
        eval_n=eval_n,
        lr=lr,
        penalty=penalty,
        J_star=STAR,
        final_integration_rel_error=integration_err,
    )
    save_run(folder, FIELDS, history, curves, ref, settings, records, audits)
    return str(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument(
        "--methods", nargs="+", choices=METHOD_LABELS, default=list(METHOD_LABELS)
    )
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--penalty", type=float, default=10.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/exp2"))
    args = parser.parse_args()
    if min(args.n) < 2 or len(set(args.n)) != len(args.n):
        parser.error("--n must contain unique mesh sizes of at least 2")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must be unique")
    if args.eval < 4 or args.eval % 4:
        parser.error("--eval must be a positive multiple of four")
    if args.steps < 1 or args.seed < 0 or args.jobs < 1:
        parser.error("steps and jobs must be positive and seed must be nonnegative")
    if not all(np.isfinite(v) and v > 0 for v in (args.lr, args.penalty)):
        parser.error("learning rate and penalty must be positive and finite")
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [
        (n, method, args.steps, args.seed, args.eval, args.lr, args.penalty, args.out)
        for method in reversed(args.methods)
        for n in reversed(args.n)
    ]
    if args.jobs == 1:
        for job in jobs:
            run_job(job)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(run_job, jobs))


if __name__ == "__main__":
    main()
