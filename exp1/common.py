from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

METHODS = ("DNO", "NN-Quad", "NN-MC", "PINNtegrate")
REFERENCE = "Discrete reference"
J_STAR = -(np.pi**2) / 4
DTYPE = torch.float64


@dataclass(frozen=True)
class Config:
    train_n: int = 64
    eval_n: int = 1024
    width: int = 64
    depth: int = 3
    lr: float = 1e-3
    ode_weight: float = 10.0
    max_steps: int = 50000
    checkpoint_every: int = 500
    diagnostic_every: int = 100
    seed: int = 0


def forcing(x):
    return torch.pi**2 * torch.sin(torch.pi * x)


def density(x, u, du):
    return 0.5 * du.square() - forcing(x) * u


def diff(y, x, create_graph=False):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=create_graph)[0]


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE).reshape(-1, 1)


def eval_grid(n):
    # Midpoints avoid derivative jumps at DNO grid nodes (64 divides 1024).
    return (np.arange(n, dtype=np.float64) + 0.5) / n


def exact(x):
    return np.sin(np.pi * x), np.pi * np.cos(np.pi * x)


class MLP(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        layers = []
        for i in range(depth):
            layers += [nn.Linear(1 if i == 0 else width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
        # Exact initial solution u=0; hidden layers remain randomly initialized.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def solution(net, x):
    return x * (1 - x) * net(x)


def neural_values(net, x, create_graph=False):
    u = solution(net, x)
    return u, diff(u, x, create_graph)


def discrete_values(values, x):
    n = len(values) - 1
    i = np.minimum(np.floor(x * n).astype(int), n - 1)
    slopes = n * (values[i + 1] - values[i])
    u = values[i] + slopes * (x - i / n)
    return u, slopes


def discrete_energy(values):
    n = len(values) - 1
    x = np.arange(1, n) / n
    return float(
        n / 2 * np.sum(np.diff(values) ** 2)
        - np.sum(np.pi**2 * np.sin(np.pi * x) * values[1:-1]) / n
    )


def metrics(x, u, du, estimate):
    ue, due = exact(x)
    j = np.mean(0.5 * du**2 - np.pi**2 * np.sin(np.pi * x) * u)
    # Exact energy identity, integrated by the same midpoint grid. More stable
    # than subtracting two nearly equal energies; nonnegative by construction.
    gap = 0.5 * np.mean((du - due) ** 2)
    return dict(
        mse=float(np.mean((u - ue) ** 2)),
        derivative_mse=float(np.mean((du - due) ** 2)),
        relative_l2=float(np.sqrt(np.mean((u - ue) ** 2) / np.mean(ue**2))),
        relative_h1_seminorm=float(np.sqrt(np.mean((du - due) ** 2) / np.mean(due**2))),
        energy_eval=float(j),
        energy_gap=float(gap),
        relative_energy_gap=float(gap / abs(J_STAR)),
        energy_gap_direct=float(j - J_STAR),
        integral_estimate=float(estimate),
        integral_error=float(abs(estimate - j) / abs(J_STAR)),
        integral_signed_error=float((estimate - j) / abs(J_STAR)),
    )
