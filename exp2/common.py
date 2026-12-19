"""P2 minimal surface: 50,000 Adam updates, no early stopping. See README.md."""

import os

for env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[env] = "1"
import csv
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
