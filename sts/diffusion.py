"""Three nonlinear diffusion problems, as gradient flows u' = -grad F(u) on an n x n grid.

The grid spacing is one and the boundary conditions are homogeneous Neumann conditions.
Each problem has an initial value u0 and a proved upper bound L for the Lipschitz constant.
"""

import numpy as np


def _dx(u):
    d = np.zeros_like(u)
    d[:-1] = u[1:] - u[:-1]
    return d


def _dy(u):
    return _dx(u.T).T


def _dx_adjoint(p):
    r = np.zeros_like(p)
    r[:-1] -= p[:-1]
    r[1:] += p[:-1]
    return r


def _dy_adjoint(p):
    return _dx_adjoint(p.T).T


def noisy_image(n, seed=0, noise=0.1):
    """Piecewise constant image (square, disc, ramp) with Gaussian noise."""
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    u = 0.2 + 0.6 * ((x > 0.15) & (x < 0.5) & (y > 0.2) & (y < 0.55))
    u = u + 0.4 * ((x - 0.68) ** 2 + (y - 0.65) ** 2 < 0.04) + 0.2 * x * (y > 0.8)
    return u + noise * np.random.default_rng(seed).standard_normal((n, n))


class TotalVariation:
    """F(u) = lam sum sqrt(|Du|^2 + eps^2) + |u - u0|^2 / 2."""

    def __init__(self, n=64, eps=0.01, lam=0.1, seed=0):
        self.u0, self.eps, self.lam = noisy_image(n, seed), eps, lam
        self.L = 8 * lam / eps + 1

    def value(self, u):
        a = np.sqrt(_dx(u) ** 2 + _dy(u) ** 2 + self.eps**2)
        return self.lam * (a - self.eps).sum() + ((u - self.u0) ** 2).sum() / 2

    def grad(self, u):
        px, py = _dx(u), _dy(u)
        a = self.lam / np.sqrt(px**2 + py**2 + self.eps**2)
        return _dx_adjoint(a * px) + _dy_adjoint(a * py) + (u - self.u0)


class PLaplacian:
    """F(u) = sum phi(|Du|), phi(r) = r^p / p, continued quadratically beyond r = M.

    M is the largest initial gradient, so the extension is not reached by the flow.
    """

    def __init__(self, n=64, p=4, seed=0):
        self.u0, self.p = noisy_image(n, seed), p
        self.M = np.sqrt(_dx(self.u0) ** 2 + _dy(self.u0) ** 2).max()
        self.L = 8 * (p - 1) * self.M ** (p - 2)

    def value(self, u):
        r, M, p = np.sqrt(_dx(u) ** 2 + _dy(u) ** 2), self.M, self.p
        inner, excess = np.minimum(r, M), np.maximum(r - M, 0)
        return (inner**p / p + M ** (p - 1) * excess + (p - 1) * M ** (p - 2) * excess**2 / 2).sum()

    def grad(self, u):
        px, py = _dx(u), _dy(u)
        r, M, p = np.sqrt(px**2 + py**2), self.M, self.p
        a = np.minimum(r, M) ** (p - 2)
        out = r > M
        a[out] = (M ** (p - 1) + (p - 1) * M ** (p - 2) * (r[out] - M)) / r[out]
        return _dx_adjoint(a * px) + _dy_adjoint(a * py)


class SaturatedConduction:
    """Heat conduction along circular field lines, with flux q / (1 + |q| / q_sat)."""

    def __init__(self, n=64, q_sat=0.1, seed=0):
        x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
        r, angle = np.hypot(x, y), np.arctan2(y, x)
        self.u0 = 0.1 + 1.0 * ((r > 0.4) & (r < 0.75) & (np.abs(angle) < 0.4))
        if seed:
            self.u0 += 0.05 * np.random.default_rng(seed).standard_normal((n, n))
        xc, yc = (x[1:, 1:] + x[:-1, :-1]) / 2, (y[1:, 1:] + y[:-1, :-1]) / 2
        rc = np.hypot(xc, yc) + 1e-12
        self.b1, self.b2, self.q_sat = -yc / rc, xc / rc, q_sat
        self.L = 4.0

    def _derivative(self, u):
        a, b, c, d = u[1:, 1:], u[:-1, 1:], u[1:, :-1], u[:-1, :-1]
        return (self.b1 * (a - b + c - d) + self.b2 * (a - c + b - d)) / 2

    def value(self, u):
        z = np.abs(self._derivative(u)) / self.q_sat
        return self.q_sat**2 * (z - np.log1p(z)).sum()

    def grad(self, u):
        q = self._derivative(u)
        q = q / (1 + np.abs(q) / self.q_sat) / 2
        p1, p2 = self.b1 * q, self.b2 * q
        g = np.zeros_like(u)
        g[1:, 1:] += p1 + p2
        g[:-1, 1:] += p2 - p1
        g[1:, :-1] += p1 - p2
        g[:-1, :-1] -= p1 + p2
        return g


def step(problem, C, u):
    """One step of the method C from u."""
    s = len(C) - 1
    g = np.empty((s,) + u.shape)
    y = u
    for j in range(s):
        g[j] = problem.grad(y)
        y = u - np.tensordot(C[j + 1, : j + 1], g[: j + 1], axes=1) / problem.L
    return y
