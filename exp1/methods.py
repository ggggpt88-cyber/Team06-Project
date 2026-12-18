"""Four optimization methods. All use Adam; reference solver is separate."""

import numpy as np
import torch
from torch import nn
from common import (
    DTYPE,
    MLP,
    tensor,
    density,
    forcing,
    diff,
    neural_values,
    discrete_values,
    discrete_energy,
)


class DNO(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n = cfg.train_n
        self.grid_values = nn.Parameter(torch.zeros(self.n - 1, dtype=DTYPE))
        self.register_buffer(
            "f", forcing(tensor(np.arange(1, self.n) / self.n)).flatten()
        )

    def full(self):
        z = self.grid_values.new_zeros(1)
        return torch.cat((z, self.grid_values, z))

    def loss(self):
        v = self.full()
        return (
            self.n / 2 * torch.diff(v).square().sum()
            - (self.f * self.grid_values).sum() / self.n
        )

    def values(self, x):
        return discrete_values(self.full().detach().numpy(), x)

    def evaluate(self, x):
        u, du = self.values(x)
        return u, du, discrete_energy(self.full().detach().numpy()), {}


class NeuralBase(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n = cfg.train_n
        self.net = MLP(cfg.width, cfg.depth)
        # Independent RNG stream; paired sampling between MC and PINN.
        self.rng = torch.Generator().manual_seed(cfg.seed + 10000)
        self.diagnostic_rng = torch.Generator().manual_seed(cfg.seed + 20000)

    def sample(self):
        return torch.rand((self.n, 1), generator=self.rng, dtype=DTYPE).requires_grad_(
            True
        )

    def values(self, x):
        t = tensor(x).requires_grad_(True)
        u, du = neural_values(self.net, t)
        return u.detach().numpy().ravel(), du.detach().numpy().ravel()


class NNQuad(NeuralBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        nodes, weights = np.polynomial.legendre.leggauss(self.n)
        self.register_buffer("nodes", tensor((nodes + 1) / 2))
        self.register_buffer("weights", tensor(weights / 2))

    def integral(self, training):
        x = self.nodes.detach().clone().requires_grad_(True)
        u, du = neural_values(self.net, x, training)
        return (self.weights * density(x, u, du)).sum()

    def loss(self):
        return self.integral(True)

    def evaluate(self, x):
        u, du = self.values(x)
        return u, du, float(self.integral(False).detach()), {}


class NNMC(NeuralBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        # 32 fixed independent batches for reproducible diagnostics, not training.
        self.diagnostic_points = torch.rand(
            (32, self.n, 1), generator=self.diagnostic_rng, dtype=DTYPE
        )

    def loss(self):
        x = self.sample()
        u, du = neural_values(self.net, x, True)
        return density(x, u, du).mean()

    def evaluate(self, x):
        u, du = self.values(x)
        t = self.diagnostic_points.reshape(-1, 1).clone().requires_grad_(True)
        v, dv = neural_values(self.net, t)
        estimates = density(t, v, dv).detach().reshape(32, self.n).mean(dim=1).numpy()
        # First fresh independent N-point batch is the common estimator column;
        # mean/std/RMSE/MAE over 32 N-point batches quantify Monte Carlo noise.
        j_eval = np.mean(0.5 * du**2 - np.pi**2 * np.sin(np.pi * x) * u)
        from common import J_STAR

        errors = (estimates - j_eval) / abs(J_STAR)
        return (
            u,
            du,
            float(estimates[0]),
            dict(
                mc_integral_mean=float(estimates.mean()),
                mc_integral_std=float(estimates.std(ddof=1)),
                mc_integral_rmse=float(np.sqrt(np.mean(errors**2))),
                mc_integral_mae=float(np.mean(abs(errors))),
            ),
        )


class PINNtegrate(NeuralBase):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.aux = MLP(cfg.width, cfg.depth)
        self.I = nn.Parameter(torch.zeros((), dtype=DTYPE))
        self.weight = cfg.ode_weight

    def z(self, x):
        return x * self.I + x * (1 - x) * self.aux(x)

    def residual(self, x, training):
        u, du = neural_values(self.net, x, training)
        # A separate forward graph for z; input derivative must retain graph in training.
        dz = diff(self.z(x), x, training)
        return dz - density(x, u, du)

    def loss(self):
        r = self.residual(self.sample(), True)
        return self.I + self.weight * r.square().mean()

    def evaluate(self, x):
        u, du = self.values(x)
        t = tensor(x).requires_grad_(True)
        r = self.residual(t, False).detach().numpy().ravel()
        return (
            u,
            du,
            float(self.I.detach()),
            dict(
                ode_residual_rms=float(np.sqrt(np.mean(r**2))),
                ode_residual_mean=float(np.mean(r)),
            ),
        )


BUILDERS = {"DNO": DNO, "NN-Quad": NNQuad, "NN-MC": NNMC, "PINNtegrate": PINNtegrate}
