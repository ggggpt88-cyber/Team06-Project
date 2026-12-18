"""The six methods used on slides 19-21. CPU float64, no plotting dependencies."""

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn

METHODS = ("DNO", "DRM-GL", "DRM-MC", "PINNtegrate", "Fast-I", "Analytical-I")
INTEGRAL_METHODS = METHODS[3:]
DTYPE = torch.float64
J_STAR = -float(np.pi**2)


@dataclass(frozen=True)
class Config:
    problem: str = "two-turn"
    train_n: int = 32
    eval_n: int = 512
    steps: int = 30000
    seed: int = 0
    lr: float = 0.001
    width: int = 64
    depth: int = 3
    ode_weight: float = 1.0
    threads: int = 1
    i_lr: float = 0.01
    analytic_rho: float = 0.2

    def validate(self):
        if self.problem != "two-turn":
            raise ValueError("This package contains only the sin(2*pi*x) experiment.")
        if (
            self.train_n < 2
            or self.eval_n <= self.train_n
            or self.eval_n % self.train_n
        ):
            raise ValueError("eval_n must be a larger multiple of train_n.")
        if min(self.steps, self.width, self.depth, self.threads) < 1 or self.seed < 0:
            raise ValueError("Invalid positive integer setting or seed.")
        if not all(
            math.isfinite(v) and v > 0 for v in (self.lr, self.i_lr, self.ode_weight)
        ):
            raise ValueError("Learning rates and residual weight must be positive.")
        if not 0 < self.analytic_rho <= 1:
            raise ValueError("analytic_rho must lie in (0, 1].")


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE).reshape(-1, 1)


def exact(x):
    # Preserve the original evaluation operation order, including float64 rounding.
    freq, amp = np.array([2.0]), np.array([1.0])
    phase = np.pi * np.asarray(x).reshape(-1, 1) * freq
    return np.sin(phase) @ amp, np.cos(phase) @ (np.pi * freq * amp)


def forcing(x):
    return sum(
        float(a) * (torch.pi * float(k)) ** 2 * torch.sin(torch.pi * float(k) * x)
        for k, a in zip(np.array([2.0]), np.array([1.0]))
    )


def diff(y, x, training=False):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=training)[0]


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        layers = []
        for i in range(c.depth):
            layers.extend(
                (nn.Linear(1 if i == 0 else c.width, c.width, dtype=DTYPE), nn.Tanh())
            )
        layers.append(nn.Linear(c.width, 1, dtype=DTYPE))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class DNO(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = c.train_n
        self.v = nn.Parameter(torch.zeros(self.n - 1, dtype=DTYPE))
        self.register_buffer(
            "f", forcing(tensor(np.arange(1, self.n) / self.n)).flatten()
        )

    def full(self):
        return torch.cat((self.v.new_zeros(1), self.v, self.v.new_zeros(1)))

    def loss(self):
        return (
            self.n / 2 * torch.diff(self.full()).square().sum()
            - (self.f * self.v).sum() / self.n
        )

    def values(self, x):
        v = self.full().detach().numpy()
        i = np.minimum(np.floor(x * self.n).astype(int), self.n - 1)
        du = self.n * (v[i + 1] - v[i])
        return v[i] + du * (x - i / self.n), du


class Neural(nn.Module):
    def __init__(self, c, method):
        super().__init__()
        self.n, self.method, self.weight = c.train_n, method, c.ode_weight
        self.net = MLP(c)
        self.rng = torch.Generator().manual_seed(c.seed + 10000)
        if method == "DRM-GL":
            x, w = np.polynomial.legendre.leggauss(self.n)
            self.register_buffer("nodes", tensor((x + 1) / 2))
            self.register_buffer("weights", tensor(w / 2))
        if method in INTEGRAL_METHODS:
            self.aux = MLP(c)
            self.I = nn.Parameter(torch.zeros((), dtype=DTYPE))

    def u(self, x):
        return x * (1 - x) * self.net(x)

    def z(self, x):
        return x * self.I + x * (1 - x) * self.aux(x)

    def sample(self):
        return torch.rand((self.n, 1), generator=self.rng, dtype=DTYPE).requires_grad_(
            True
        )

    def integrand(self, x):
        u = self.u(x)
        return 0.5 * diff(u, x, True).square() - forcing(x) * u

    def quadrature_loss(self):
        x = self.nodes.detach().clone().requires_grad_(True)
        return (self.weights * self.integrand(x)).sum()

    def mc_loss(self):
        return self.integrand(self.sample()).mean()

    def residual_loss(self):
        x = self.sample()
        f = self.integrand(x)
        return (diff(self.z(x), x, True) - f).square().mean()

    def values(self, x):
        t = tensor(x).requires_grad_(True)
        u = self.u(t)
        du = diff(u, t)
        return u.detach().numpy().ravel(), du.detach().numpy().ravel()


def build(method, c):
    torch.manual_seed(c.seed)
    return DNO(c) if method == "DNO" else Neural(c, method)


def conditional_integral_target(f, dg, weight):
    return (f.detach() - dg.detach()).mean() - 1 / (2 * weight)


class Trainer:
    def __init__(self, model, method, c):
        self.model, self.method, self.c = model, method, c
        if method == "Fast-I":
            groups = [
                {
                    "params": list(model.net.parameters())
                    + list(model.aux.parameters()),
                    "lr": c.lr,
                },
                {"params": [model.I], "lr": c.i_lr},
            ]
        elif method == "Analytical-I":
            model.I.requires_grad_(False)
            groups = list(model.net.parameters()) + list(model.aux.parameters())
        else:
            groups = model.parameters()
        self.optimizer = torch.optim.Adam(
            groups, lr=c.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0
        )

    def step(self):
        m = self.model
        self.optimizer.zero_grad(set_to_none=True)
        if self.method == "DNO":
            loss = m.loss()
        elif self.method == "DRM-GL":
            loss = m.quadrature_loss()
        elif self.method == "DRM-MC":
            loss = m.mc_loss()
        elif self.method == "Analytical-I":
            x = m.sample()
            f = m.integrand(x)
            dg = diff(x * (1 - x) * m.aux(x), x, True)
            target = conditional_integral_target(f, dg, m.weight)
            if not bool(torch.isfinite(target)):
                raise FloatingPointError("Non-finite conditional scalar target.")
            with torch.no_grad():
                m.I.lerp_(target, self.c.analytic_rho)
            loss = m.I + m.weight * (m.I + dg - f).square().mean()
        else:
            loss = m.I + m.weight * m.residual_loss()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite training loss.")
        loss_value = float(loss.detach())
        loss.backward()
        for group in self.optimizer.param_groups:
            if any(
                p.grad is None or not bool(torch.isfinite(p.grad).all())
                for p in group["params"]
            ):
                raise FloatingPointError("Non-finite or missing gradient.")
        self.optimizer.step()
        return loss_value


def observe(model, x, u_exact, du_exact):
    u, du = model.values(x)
    mse_u = float(np.mean((u - u_exact) ** 2))
    mse_du = float(np.mean((du - du_exact) ** 2))
    return u, du, mse_u, mse_du, 0.5 * mse_du / abs(J_STAR)
