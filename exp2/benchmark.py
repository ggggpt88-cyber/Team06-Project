"""P2 minimal surface: 50,000 Adam updates, no early stopping. See README.md."""

import os

for env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[env] = "1"
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

CHECKPOINTS = ("rel01", "rel001", "abs01", "u01", "best", "final")
METHOD_LABELS = {"DNO": "DNO", "Quad": "DRM-GL", "MC": "DRM-MC", "PINN": "PINNtegrate"}


def write_rows(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_run(folder, fields, history, curves, reference, settings, records, audits):
    metadata = {**settings, "label": METHOD_LABELS[settings["method"]]}
    np.savetxt(
        folder / "history.csv",
        history,
        delimiter=",",
        header=",".join(fields),
        comments="",
    )
    rows = []
    for label in CHECKPOINTS:
        if label not in records:
            continue
        step = records[label]
        rows.append(
            {
                "checkpoint": label,
                **dict(zip(fields, history[step])),
                "J_fine": audits[label],
            }
        )
        filename = {"best": "best_gap_profile", "final": "final_profile"}.get(
            label, label
        )
        np.savetxt(
            folder / f"{filename}.csv",
            np.column_stack((curves[label][:, 0], *reference, curves[label][:, 1:])),
            delimiter=",",
            header="x,u_exact,du_exact,u_pred,du_pred",
            comments="",
        )
    write_rows(folder / "checkpoints.csv", ("checkpoint", *fields, "J_fine"), rows)
    write_rows(folder / "run.csv", tuple(metadata), [metadata])


A = brentq(lambda a: a * np.cosh(0.5 / a) - 1, 0.5, 1.5)
STAR = np.pi * A * (1 + A * np.sinh(1 / A))
EPS = 1e-6
FIELDS = "step opt_cpu_s opt_wall_s elapsed_s train_loss_pre J_eval gap_abs_units gap_rel u_rel du_rel mse_u mse_du I".split()


def reference(x):
    return A * np.cosh((x - 0.5) / A), np.sinh((x - 0.5) / A)


def eval_grid(n):
    # Same independent weighted nodes as the 512-point early-stop benchmark.
    if n % 4:
        raise ValueError("evaluation size must be divisible by four")
    t, w = leggauss(4)
    t = (1 + t) / 2
    panels = n // 4
    x = ((np.arange(panels)[:, None] + t + 0.125 * t * (1 - t)) / panels).ravel()[
        :, None
    ]
    w = np.tile(w * (1 + 0.125 * (1 - 2 * t)) / (2 * panels), panels)[:, None]
    return x, w


class Net:
    """Value and input derivative propagated through three tanh layers."""

    def __init__(self, rng):
        self.params = []
        for a, b in [(1, 64), (64, 64), (64, 64), (64, 1)]:
            scale = 1 / np.sqrt(a)
            self.params.extend(
                [rng.uniform(-scale, scale, (a, b)), rng.uniform(-scale, scale, (1, b))]
            )
        self.params[-2].fill(0)
        self.params[-1].fill(0)

    def forward(self, x, cache=False):
        h = x
        d = np.ones_like(x)
        tape = []
        for W, b in zip(self.params[::2][:-1], self.params[1::2][:-1]):
            v = np.tanh(h @ W + b)
            prime = 1 - v * v
            slope = d @ W
            vd = prime * slope
            if cache:
                tape.append((h, d, v, prime, vd))
            h, d = v, vd
        W, b = self.params[-2:]
        return h @ W + b, d @ W, (tape, h, d)

    def backward(self, state, gv, gd):
        tape, h, d = state
        W = self.params[-2]
        grads = [None] * len(self.params)
        grads[-2:] = [h.T @ gv + d.T @ gd, gv.sum(0, keepdims=True)]
        gh = gv @ W.T
        gdx = gd @ W.T
        for i in reversed(range(len(tape))):
            hp, dp, h, prime, vd = tape[i]
            W = self.params[2 * i]
            pre = gh * prime - 2 * h * vd * gdx
            pd = gdx * prime
            grads[2 * i : 2 * i + 2] = [
                hp.T @ pre + dp.T @ pd,
                pre.sum(0, keepdims=True),
            ]
            if i:
                gh, gdx = pre @ W.T, pd @ W.T
        return grads


def solution(net, x, cache=False):
    v, d, state = net.forward(x, cache)
    g = x * (1 - x)
    dg = 1 - 2 * x
    scale = (1 - EPS) * np.exp(g * v)
    slope = scale * (dg * v + g * d)
    return EPS + scale, slope, (state, scale, slope, g, dg)


def reverse_u(net, rec, gu, gd):
    state, scale, slope, g, dg = rec
    return net.backward(
        state, gu * scale * g + gd * (g * slope + scale * dg), gd * scale * g
    )


def adam(params, grads, m, v, k, lr):
    scale = lr / (1 - 0.9**k)
    root = np.sqrt(1 - 0.999**k)
    for p, grad, mu, nu in zip(params, grads, m, v):
        mu *= 0.9
        mu += 0.1 * grad
        nu *= 0.999
        nu += 0.001 * grad * grad
        p -= scale * mu / (np.sqrt(nu) / root + 1e-8)


def dno_loss(nodes, n):
    slope = np.diff(nodes) * n
    rad = (nodes[:-1] + nodes[1:]) * 0.5
    norm = np.hypot(1, slope)
    J = (2 * np.pi / n) * np.dot(rad, norm)
    base = np.pi / n * norm
    flux = 2 * np.pi * rad * slope / norm
    return J, (base + flux)[:-1] + (base - flux)[1:]


def score(x, w, u, du, ref):
    ur, dr = ref
    J = float(np.sum(w * (2 * np.pi * u * np.hypot(1, du))))
    mse = float(np.sum(w * (u - ur) ** 2))
    md = float(np.sum(w * (du - dr) ** 2))
    return (
        J,
        J - STAR,
        (J - STAR) / STAR,
        np.sqrt(mse / np.sum(w * ur**2)),
        np.sqrt(md / np.sum(w * dr**2)),
        mse,
        md,
    )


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
