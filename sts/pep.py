"""Worst cases over convex functions with 1-Lipschitz gradient.

The unknowns are the Gram matrix of (x - x*, g_0, ..., g_s) and the values f_0, ..., f_s,
the constraints are the interpolation inequalities of Taylor, Hendrickx and Glineur (2017).
"""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class WorstCase:
    value: float
    status: str
    gap: float = np.nan         # relative primal-dual gap, recomputed from the dual solution
    correction: float = np.nan  # effect of the dual residuals on the computed solution
    multiplier: float = 0.0     # multiplier of the bound on the distance (energy only)

    @property
    def reliable(self):
        return bool(np.isfinite(self.value) and self.gap + self.correction < 1e-4
                    and self.multiplier < 1e-5 * self.value)


def _sym(a, b):
    return (np.outer(a, b) + np.outer(b, a)) / 2


def _interpolation(X, G, F):
    """Rows A, B with A vec(Gram) + B f <= 0 for all ordered pairs of points."""
    A, B = [], []
    for i in range(len(X)):
        for j in range(len(X)):
            if i != j:
                dg = G[i] - G[j]
                A.append((_sym(G[j], X[i] - X[j]) + np.outer(dg, dg) / 2).ravel())
                B.append(F[j] - F[i])
    return np.array(A), np.array(B)


def worst_case(C, measure, bound=100.0):
    """Largest value of a measure after one step of the method C.

    "distance"  |x+ - x*|^2 with |x - x*| <= 1
    "value"     f(x+) - f*  with |x - x*| <= 1
    "energy"    f(x+) - f*  with f(x) - f* <= 1

    For the energy the distance is not bounded. The bound |x - x*|^2 <= 100 is added for
    conditioning, and dropped if it turns out to be active.
    """
    C = np.asarray(C, dtype=float)
    n = len(C)
    d = n + 1
    energy = measure == "energy"
    unit = np.sqrt(bound) if energy and bound else 1.0
    X = np.zeros((n + 1, d))
    X[:n, 0] = unit
    X[:n, 1:] = -C
    G = np.zeros((n + 1, d))
    G[:n, 1:] = np.eye(n)
    F = np.vstack([np.eye(n), np.zeros(n)])
    A, B = _interpolation(X, G, F)

    gram, f = cp.Variable((d, d), PSD=True), cp.Variable(n)
    constraints = [A @ cp.vec(gram, order="F") + B @ f <= 0]
    if energy:
        constraints.append(f[0] <= 1)
    if not energy or bound:
        constraints.append(gram[0, 0] <= 1)
    last = X[n - 1]
    objective = last @ gram @ last if measure == "distance" else f[n - 1]
    problem = cp.Problem(cp.Maximize(objective), constraints)
    try:
        problem.solve(solver="CLARABEL")
    except cp.error.SolverError:
        return WorstCase(np.nan, "error")
    if problem.status not in ("optimal", "optimal_inaccurate"):
        unbounded = problem.status.startswith("unbounded")
        return WorstCase(np.inf if unbounded else np.nan, problem.status)
    value = float(problem.value)

    lam = np.maximum(constraints[0].dual_value, 0)
    y = [float(np.ravel(c.dual_value)[0]) for c in constraints[1:]]
    multiplier = y[1] if len(y) == 2 else 0.0
    if multiplier > 1e-5 * abs(value):
        return worst_case(C, measure, bound=None)
    S = (lam @ A).reshape(d, d)
    if not energy or bound:
        S[0, 0] += y[-1]
    r = lam @ B
    if energy:
        r[0] += y[0]
    if measure == "distance":
        S -= np.outer(last, last)
    else:
        r[n - 1] -= 1
    smallest = np.linalg.eigvalsh((S + S.T) / 2)[0]
    correction = max(0.0, -smallest) * np.trace(gram.value) + np.abs(r).max() * np.abs(f.value).sum()
    return WorstCase(value, problem.status, abs(sum(y) - value) / max(1.0, abs(value)),
                     correction / value, multiplier)


def lipschitz_constant(C):
    """Squared Lipschitz constant K of one step: two trajectories of the same function."""
    C = np.asarray(C, dtype=float)
    n = len(C)
    d = 1 + 2 * n
    X, G = np.zeros((2 * n, d)), np.zeros((2 * n, d))
    X[n:, 0] = 1
    X[:n, 1:1 + n] = X[n:, 1 + n:] = -C
    G[:, 1:] = np.eye(2 * n)
    A, B = _interpolation(X, G, np.eye(2 * n))
    gram, f = cp.Variable((d, d), PSD=True), cp.Variable(2 * n)
    diff = X[-1] - X[n - 1]
    problem = cp.Problem(cp.Maximize(diff @ gram @ diff),
                         [A @ cp.vec(gram, order="F") + B @ f <= 0, gram[0, 0] <= 1])
    problem.solve(solver="CLARABEL")
    return float(problem.value)
