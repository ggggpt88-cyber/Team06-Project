"""Mathematical and CSV export checks; these are not benchmark evidence."""

import contextlib
import io
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from common import Config, DTYPE, J_STAR, METHODS, eval_grid, exact, tensor
from methods import BUILDERS
from reference import solve_reference
from train import run_method


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_default_dtype(DTYPE)
        torch.set_num_threads(1)

    def test_discrete_objective_and_reference(self):
        for n in [16, 32, 64]:
            v, _, _ = solve_reference(n, "scipy")
            if find_spec("cvxpy") is not None and find_spec("osqp") is not None:
                cv, _, _ = solve_reference(n, "cvxpy")
                np.testing.assert_allclose(v, cv, rtol=1e-9, atol=1e-10)
            # Closed-form solution of the tridiagonal sine eigenmode.
            amplitude = np.pi**2 / (4 * n * n * np.sin(np.pi / (2 * n)) ** 2)
            np.testing.assert_allclose(
                v, amplitude * np.sin(np.pi * np.arange(n + 1) / n), atol=1e-13
            )
            model = BUILDERS["DNO"](Config(train_n=n))
            with torch.no_grad():
                model.grid_values.copy_(tensor(v[1:-1]).flatten())
            model.loss().backward()
            self.assertLess(float(model.grid_values.grad.abs().max()), 1e-12)

    def test_shared_initialization_boundaries_and_sampling(self):
        cfg = Config()
        models = {}
        for method in METHODS:
            torch.manual_seed(0)
            models[method] = BUILDERS[method](cfg)
            u, du = models[method].values(eval_grid(1024))
            np.testing.assert_array_equal(u, 0)
            np.testing.assert_array_equal(du, 0)
        for name, value in models["NN-MC"].net.state_dict().items():
            self.assertTrue(
                torch.equal(value, models["NN-Quad"].net.state_dict()[name])
            )
            self.assertTrue(
                torch.equal(value, models["PINNtegrate"].net.state_dict()[name])
            )
        for _ in range(4):
            self.assertTrue(
                torch.equal(models["NN-MC"].sample(), models["PINNtegrate"].sample())
            )
        for m in ["NN-Quad", "NN-MC", "PINNtegrate"]:
            with torch.no_grad():
                models[m].net.net[-1].bias.fill_(1)
            np.testing.assert_array_equal(models[m].values(np.array([0.0, 1.0]))[0], 0)
        self.assertAlmostEqual(float(models["NN-Quad"].weights.sum()), 1.0)
        z = models["PINNtegrate"].z(tensor([0.0, 1.0])).detach().numpy().ravel()
        np.testing.assert_array_equal(z, [0.0, 0.0])

    def test_loss_parameter_gradients(self):
        # Finite differences include input-derivative terms and the auxiliary I.
        for method in METHODS:
            torch.manual_seed(3)
            model = BUILDERS[method](Config(train_n=16))
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.01 * torch.randn_like(p))
            params = list(model.parameters())
            direction = [torch.randn_like(p) for p in params]
            rng = model.rng.get_state() if hasattr(model, "rng") else None
            loss = model.loss()
            grads = torch.autograd.grad(loss, params)
            analytic = sum(float((g * d).sum()) for g, d in zip(grads, direction))
            values = []
            eps = 1e-6
            original = [p.detach().clone() for p in params]
            for sign in [1, -1]:
                with torch.no_grad():
                    for p, v, d in zip(params, original, direction):
                        p.copy_(v + sign * eps * d)
                if rng is not None:
                    model.rng.set_state(rng)
                values.append(float(model.loss().detach()))
            self.assertAlmostEqual(
                analytic,
                (values[0] - values[1]) / (2 * eps),
                delta=2e-6 * max(1, abs(analytic)),
            )

    def test_energy_identity(self):
        # Smooth admissible function with two Fourier modes: analytic identity.
        x = eval_grid(1024)
        u = 0.8 * np.sin(np.pi * x) + 0.13 * np.sin(2 * np.pi * x)
        du = 0.8 * np.pi * np.cos(np.pi * x) + 0.26 * np.pi * np.cos(2 * np.pi * x)
        j = np.mean(0.5 * du**2 - np.pi**2 * np.sin(np.pi * x) * u)
        self.assertAlmostEqual(
            j - J_STAR, 0.5 * np.mean((du - exact(x)[1]) ** 2), places=13
        )

    def test_csv_export_all_methods(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            x = eval_grid(1024)
            cfg = Config(
                train_n=16, max_steps=12, checkpoint_every=5, diagnostic_every=3
            )
            ref, _, _ = solve_reference(16, "scipy")
            for method in METHODS:
                out = root / method
                run_method(method, cfg, x, ref, out)
                self.assertEqual(
                    {p.name for p in out.iterdir()},
                    {
                        "config.csv",
                        "history.csv",
                        "solutions.csv",
                        "solution_final.csv",
                        "solution_best.csv",
                        "summary.csv",
                    },
                )
                history = pd.read_csv(out / "history.csv")
                summary = pd.read_csv(out / "summary.csv").iloc[0]
                np.testing.assert_array_equal(
                    history.step, np.arange(cfg.max_steps + 1)
                )
                self.assertEqual(
                    summary.best_step, int(history.relative_energy_gap.idxmin())
                )
                self.assertEqual(summary.status, "budget_complete")
                with self.assertRaises(FileExistsError):
                    run_method(method, cfg, x, ref, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
