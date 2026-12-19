import time
from dataclasses import dataclass
from scipy.linalg import solve_banded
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


def solve_reference(n, backend="auto"):
    start = time.perf_counter()
    f = np.pi**2 * np.sin(np.pi * np.arange(1, n) / n)
    used = "scipy.solve_banded"
    if backend in ("auto", "cvxpy"):
        try:
            import cvxpy as cp
        except ImportError:
            if backend == "cvxpy":
                raise RuntimeError("Install cvxpy or use --reference-backend scipy.")
        else:
            u = cp.Variable(n - 1)
            v = cp.hstack([0.0, u, 0.0])
            obj = n / 2 * cp.sum_squares(v[1:] - v[:-1]) - f @ u / n
            problem = cp.Problem(cp.Minimize(obj))
            problem.solve(solver=cp.OSQP, eps_abs=1e-10, eps_rel=1e-10, max_iter=100000)
            if problem.status != cp.OPTIMAL or u.value is None:
                raise RuntimeError(f"CVXPY status: {problem.status}")
            return np.r_[0.0, u.value, 0.0], "CVXPY/OSQP", time.perf_counter() - start
    # A = n * tridiag(-1,2,-1), b=f/n.
    ab = np.zeros((3, n - 1))
    ab[1, :] = 2 * n
    ab[0, 1:] = -n
    ab[2, :-1] = -n
    u = solve_banded((1, 1), ab, f / n)
    return np.r_[0.0, u, 0.0], used, time.perf_counter() - start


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
