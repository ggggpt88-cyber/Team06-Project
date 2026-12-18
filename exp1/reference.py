"""Solve exactly the same discrete quadratic objective as DNO."""

import time
import numpy as np
from scipy.linalg import solve_banded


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
