"""Closed formulas and explicit constructions from the theoretical part of the paper."""

from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.special import j1, jn_zeros, jv, yv


# Two trajectories

def lipschitz_rkl1(s):
    """|P_s(i)|^2, the exact constant K of RKL1 at the maximal linear step."""
    a, b = Fraction(1), Fraction(1)
    for j in range(2, s + 1):
        a, b = b, ((2 * j - 1) * b + (j - 1) * a) / j
    return float(b * b)


def lipschitz_rkc1(s, eps=0):
    """|T_s(iw)|^2 / T_s(w)^2 with w = 1 + eps/s^2, the same constant for RKC1."""
    w = 1 + eps / s**2
    a, b, T0, T1 = 1, w, 1, w
    for _ in range(2, s + 1):
        a, b, T0, T1 = b, 2 * w * b + a, T1, 2 * w * T1 - T0
    return (b / T1) ** 2


def vertex_bound(C):
    """Lower bound of K: maximum of delta_s(q)^2 over curvatures q in {0, 1}^s."""
    s = len(C) - 1
    q = (np.arange(1 << s)[:, None] >> np.arange(s)) & 1
    qd = np.zeros((1 << s, s))
    for j in range(s + 1):
        delta = 1 - qd[:, :j] @ C[j, :j]
        if j < s:
            qd[:, j] = q[:, j] * delta
    return float(np.max(delta**2))


# One trajectory: the convex function on which the distance doubles every three stages

def chebyshev_values(w, s):
    T = [Fraction(1), w]
    while len(T) <= s:
        T.append(2 * w * T[-1] - T[-2])
    return T[: s + 1]


def growth_nodes(method, s, eps=Fraction(0)):
    """Points (xi_k, -f'(-xi_k)); f' is linear between them and f'(x) = x for x >= 0."""
    if s % 3 == 2:
        raise ValueError("s must be 3m + 1 or 3m + 3")
    half, nodes = Fraction(1, 2), []
    if method == "RKC1":
        w = 1 + eps / s**2
        T = chebyshev_values(w, s)
        for k in range((s - 1) // 3 + 1):
            xi = w * (2 * w) ** k / T[3 * k + 1]
            nodes.append((xi, (half + 1 / ((8 if k else 4) * w**2)) * xi))
    else:
        xi = Fraction(1)
        for k in range((s - 1) // 3 + 1):
            gamma = half + Fraction((3 * k + 1) ** 2, 2 * (6 * k + 3) * (6 * k + 1)) if k else Fraction(2, 3)
            nodes.append((xi, gamma * xi))
            xi *= Fraction((6 * k + 7) * (3 * k + 2), (3 * k + 4) * (3 * k + 3))
    return nodes


def slopes(nodes):
    points = [(0, 0)] + nodes
    return [(q[1] - p[1]) / (q[0] - p[0]) for p, q in zip(points, points[1:])]


def growth_gradient(nodes, x):
    """f'(x); the last slope is continued to the left of the last node."""
    if x >= 0:
        return x
    left = (0, 0)
    for node, slope in zip(nodes, slopes(nodes)):
        if -x <= node[0] or node is nodes[-1]:
            return -(left[1] + slope * (-x - left[0]))
        left = node


def growth_value(nodes, x):
    """f(x) with f(0) = 0, for x not to the left of the last node."""
    if x >= 0:
        return x * x / 2
    knots = [0] + [xi for xi, _ in nodes if xi < -x] + [-x]
    return sum((b - a) * -(growth_gradient(nodes, -a) + growth_gradient(nodes, -b)) / 2
               for a, b in zip(knots, knots[1:]))


def exact_stages(method, s, gradient, eps=Fraction(0)):
    """Stages of one step of maximal linear length from y_0 = 1, in rational arithmetic."""
    y = [Fraction(1)]
    y.append(y[0] - 2 * gradient(y[0]))
    if method == "RKC1":
        w = 1 + eps / s**2
        T = chebyshev_values(w, s)
        for j in range(2, s + 1):
            y.append((2 * w * T[j - 1] * (y[-1] - 2 * gradient(y[-1])) - T[j - 2] * y[-2]) / T[j])
    else:
        for j in range(2, s + 1):
            y.append(((2 * j - 1) * (y[-1] - 2 * gradient(y[-1])) - (j - 1) * y[-2]) / j)
    return y[: s + 1]


# Limits of the safe step

def safe_limit_rkc1(eps=0.0):
    """Limit of tau_D(s) for RKC1 with fixed damping."""
    if eps == 0:
        return (1 + np.pi / 2) ** 2 / 2
    a = np.sqrt(2 * eps)
    b = brentq(lambda b: b * np.sinh(a * (1 - np.pi / (2 * b))) - a * np.cosh(a), np.pi / 2, 10)
    return (a**2 + b**2) * np.tanh(a) / (2 * a)


def legendre_arc(B):
    """G, R, M = -R G'(R), U(R) and N = -R U'(R) for the shooting problem of RKL1."""
    def solution(slope):
        basis = np.array([[jv(0, B), yv(0, B)], [-jv(1, B), -yv(1, B)]])
        p, q = np.linalg.solve(basis, [1, slope])
        return lambda r: p * jv(0, r) + q * yv(0, r), lambda r: -p * jv(1, r) - q * yv(1, r)

    G, dG = solution(-B / 2)
    U, dU = solution(0)
    R = brentq(G, B, 3.5, xtol=1e-15)
    return G, R, -R * dG(R), U(R), -R * dU(R)


def huber_threshold(B):
    """T(B)^2/4: the step at which the one-sided Huber function reaches the reflected point."""
    _, R, M, _, _ = legendre_arc(B)
    return (R * np.exp((1 + B**2 / 4) / M)) ** 2 / 4


def quadratic_threshold():
    """The same threshold for the one-sided quadratic, 7.1752..."""
    z = jn_zeros(0, 1)[0]
    return z**2 / 4 * np.exp(2 / (z * j1(z)))


def stationary_point():
    """B* = 1.09119..., the stationary point of T(B)."""
    def psi(B):
        _, _, M, U, N = legendre_arc(B)
        return 1 + U - (1 + B**2 / 4) * N / M
    return brentq(psi, 0.8, 1.4, xtol=1e-14)


def safe_limit_rkl1():
    """Limit of tau_D(s) for RKL1, 6.98545709..."""
    return huber_threshold(stationary_point())


# Weights and step lengths

def first_weight_rkl2(s):
    """First weight of RKL2 up to a positive factor."""
    H = [sum(Fraction(1, k) for k in range(1, j + 1)) for j in range(s + 1)]
    inverse = [3 if j < 2 else Fraction(2 * j * (j + 1), j**2 + j - 2) for j in range(s)]
    return H[s] - sum((2 * j + 1) * (inverse[j] - 1) * (H[s] - H[j]) for j in range(1, s))


def first_weight_rkc2(s, eps):
    """First weight of RKC2 up to a positive factor."""
    w = 1 + Fraction(eps) / s**2
    T, dT, d2T, U = [1, w], [0, 1], [0, 0], [1, 2 * w]
    for _ in range(2, s + 1):
        d2T.append(4 * dT[-1] + 2 * w * d2T[-1] - d2T[-2])
        dT.append(2 * T[-1] + 2 * w * dT[-1] - dT[-2])
        T.append(2 * w * T[-1] - T[-2])
        U.append(2 * w * U[-1] - U[-2])
    inverse = [dT[max(j, 2)] ** 2 / d2T[max(j, 2)] for j in range(s)]
    return U[s - 1] - 2 * sum(U[s - 1 - j] * (inverse[j] - T[j]) for j in range(1, s))


def ogm_length(s):
    """Step length (theta_s^2 - 1)/2 of the optimized gradient method."""
    theta = 1.0
    for i in range(1, s + 1):
        theta = (1 + np.sqrt(1 + (4 if i < s else 8) * theta**2)) / 2
    return (theta**2 - 1) / 2
