"""Explicit methods in Butcher-like form.

A method with s stages and step tau (in units of 1/L) is a strictly lower triangular
matrix C of size s + 1, with stages y_j = y_0 - sum_k C[j, k] grad f(y_k) and output y_s.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import eval_legendre

RHO = 1 + np.sqrt(2)


def _chebyshev(n, w):
    """T_n(w), T_n'(w) and T_n''(w) for w > 1 (n may be an array)."""
    xi = np.arccosh(w)
    T = np.cosh(n * xi)
    dT = n * np.sinh(n * xi) / np.sinh(xi)
    d2T = (n**2 * T - w * dT) / np.sinh(xi) ** 2
    return T, dT, d2T


def rkl1(s, tau=None):
    """First-order Runge-Kutta-Legendre method; the default step is s(s + 1)."""
    tau = float(s * (s + 1)) if tau is None else tau
    w1 = 2 / (s * (s + 1))
    C = np.zeros((s + 1, s + 1))
    C[1, 0] = w1 * tau
    for j in range(2, s + 1):
        C[j] = (2 * j - 1) / j * C[j - 1] - (j - 1) / j * C[j - 2]
        C[j, j - 1] += (2 * j - 1) / j * w1 * tau
    return C, tau


def rkc1(s, tau=None, eps=0.05):
    """First-order Runge-Kutta-Chebyshev method; the default is the usual step (1 + w)/w1."""
    w = 1 + eps / s**2
    T, dT, _ = _chebyshev(np.arange(s + 1), w)
    w1 = T[s] / dT[s]
    tau = (1 + w) / w1 if tau is None else tau
    C = np.zeros((s + 1, s + 1))
    C[1, 0] = w1 * tau / T[1]
    for j in range(2, s + 1):
        C[j] = 2 * w * T[j - 1] / T[j] * C[j - 1] - T[j - 2] / T[j] * C[j - 2]
        C[j, j - 1] += 2 * w1 * T[j - 1] / T[j] * tau
    return C, tau


def rkl2(s, tau=None):
    """Second-order Runge-Kutta-Legendre method; the default step is (s^2 + s - 2)/2."""
    w1 = 4 / (s**2 + s - 2)
    tau = 2 / w1 if tau is None else tau
    j = np.arange(2, s + 1)
    b = np.full(s + 1, 1 / 3)
    b[2:] = (j**2 + j - 2) / (2 * j * (j + 1))
    C = np.zeros((s + 1, s + 1))
    C[1, 0] = b[1] * w1 * tau
    for j in range(2, s + 1):
        mu = (2 * j - 1) / j * b[j] / b[j - 1]
        C[j] = mu * C[j - 1] - (j - 1) / j * b[j] / b[j - 2] * C[j - 2]
        C[j, j - 1] += mu * w1 * tau
        C[j, 0] -= (1 - b[j - 1]) * mu * w1 * tau
    return C, tau


def rkc2(s, tau=None, eps=2 / 13):
    """Second-order Runge-Kutta-Chebyshev method; the default is the usual step (1 + w)/w1."""
    w = 1 + eps / s**2
    T, dT, d2T = _chebyshev(np.arange(s + 1), w)
    w1 = dT[s] / d2T[s]
    tau = (1 + w) / w1 if tau is None else tau
    b = np.empty(s + 1)
    b[2:] = d2T[2:] / dT[2:] ** 2
    b[:2] = b[2]
    C = np.zeros((s + 1, s + 1))
    C[1, 0] = b[1] * w1 * tau
    for j in range(2, s + 1):
        mu = 2 * b[j] / b[j - 1]
        C[j] = mu * w * C[j - 1] - b[j] / b[j - 2] * C[j - 2]
        C[j, j - 1] += mu * w1 * tau
        C[j, 0] -= (1 - b[j - 1] * T[j - 1]) * mu * w1 * tau
    return C, tau


def max_linear_step(method, s, eps=None):
    """Longest step for which the stability polynomial stays in [-1, 1] on [0, tau]."""
    if method == "RKL1":
        return float(s * (s + 1))
    if method == "RKC1":
        w = 1 + (0.05 if eps is None else eps) / s**2
        T, dT, _ = _chebyshev(s, w)
        return 2 * w * dT / T
    # Second order: the polynomial is 1 - b p(w) + b p(w - w1 z). On the far side it reaches
    # 1 for even s, at -w, and -1 for odd s, further away.
    if method == "RKL2":
        w1, b = 4 / (s**2 + s - 2), (s**2 + s - 2) / (2 * s * (s + 1))
        far = 1.0
        if s % 2:
            far = brentq(lambda x: b * eval_legendre(s, x) - (2 - b), 1, 3, xtol=1e-14)
        return (1 + far) / w1
    if method == "RKC2":
        w = 1 + (2 / 13 if eps is None else eps) / s**2
        T, dT, d2T = _chebyshev(s, w)
        b, w1 = d2T / dT**2, dT / d2T
        far = np.cosh(np.arccosh(2 / b - T) / s) if s % 2 else w
        return float((w + far) / w1)
    raise ValueError(method)


def euler(h):
    """Gradient steps of lengths h."""
    h = np.asarray(h, dtype=float)
    return np.tril(np.tile(np.append(h, 0), (len(h) + 1, 1)), -1)


def silver(n):
    """The first n silver steps 1 + rho^(nu(t) - 1), nu(t) the 2-adic valuation of t."""
    valuation = [(t & -t).bit_length() - 1 for t in range(1, n + 1)]
    return 1 + RHO ** (np.array(valuation) - 1.0)


def ogm(s):
    """Optimized gradient method of Kim and Fessler with s gradients."""
    theta = [1.0]
    for i in range(1, s + 1):
        theta.append((1 + np.sqrt(1 + (4 if i < s else 8) * theta[-1] ** 2)) / 2)
    C = np.zeros((s + 1, s + 1))
    z = np.zeros(s + 1)
    for i in range(s):
        v = C[i].copy()
        v[i] += 1
        z[i] += 2 * theta[i]
        C[i + 1] = (1 - 1 / theta[i + 1]) * v + z / theta[i + 1]
    return C


def stability_polynomials(C, lam):
    """Values p_j(lam) such that y_j = p_j(lam) y_0 for f(x) = lam x^2 / 2."""
    p = np.ones((len(C),) + np.shape(lam))
    for j in range(1, len(C)):
        p[j] = 1 - lam * np.tensordot(C[j, :j], p[:j], axes=1)
    return p
