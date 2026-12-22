"""Checks of the statements of the paper, apart from their proofs."""

from fractions import Fraction
from math import cosh, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from experiments.enclosures import verify_chebyshev, verify_legendre
from sts import theory
from sts.methods import max_linear_step, rkc1, rkc2, rkl1, rkl2
from sts.pep import worst_case


def huber_end_point(C, cap=1.0):
    """Last stage from y_0 = 1 for f'(y) = min(cap, max(y, 0))."""
    y, g = 1.0, []
    for j in range(1, len(C)):
        g.append(min(cap, max(y, 0.0)))
        y = 1 - C[j, :j] @ np.array(g)
    return y


# Two trajectories

@pytest.mark.parametrize("s", range(2, 11))
def test_lipschitz_constant_is_attained(s):
    assert theory.vertex_bound(rkl1(s)[0]) == pytest.approx(theory.lipschitz_rkl1(s), rel=1e-9)
    for eps in (1e-12, 0.05, 2 / 13, 3.0):
        C, _ = rkc1(s, max_linear_step("RKC1", s, eps), eps)
        assert theory.vertex_bound(C) == pytest.approx(theory.lipschitz_rkc1(s, eps), rel=1e-6)


# One trajectory

@pytest.mark.parametrize("method, eps", [("RKC1", Fraction(0)), ("RKC1", Fraction(1, 20)),
                                         ("RKC1", Fraction(2, 13)), ("RKC1", Fraction(3, 5)),
                                         ("RKL1", Fraction(0))])
def test_growth_on_a_scalar_function(method, eps):
    """Exact rational verification for all admissible s up to 61."""
    for s in (s for s in range(1, 62) if s % 3 != 2):
        m = (s - 1) // 3
        nodes = theory.growth_nodes(method, s, eps)
        assert all(0 <= slope <= 1 for slope in theory.slopes(nodes))
        y = theory.exact_stages(method, s, lambda x: theory.growth_gradient(nodes, x), eps)[-1]
        if method == "RKC1":
            w = 1 + eps / s**2
            T = theory.chebyshev_values(w, s)[-1]
            assert abs(y) == w * (2 * w) ** m / T
            assert float(T) <= cosh(sqrt(2 * eps)) + 1e-12
        else:
            assert y**2 >= Fraction(4**m, 3 * m + 1) * (1 if s % 3 == 1 else Fraction(4, 9))
        assert theory.growth_value(nodes, y) / theory.growth_value(nodes, 1) >= y**2 / 2


@pytest.mark.parametrize("method, C, eps", [
    ("RKL1", rkl1(10)[0], Fraction(0)),
    ("RKC1", rkc1(10, max_linear_step("RKC1", 10))[0], Fraction(1, 20)),
])
def test_growth_in_floating_point(method, C, eps):
    nodes = theory.growth_nodes(method, 10, eps)
    exact = theory.exact_stages(method, 10, lambda x: theory.growth_gradient(nodes, x), eps)
    nodes = [(float(x), float(g)) for x, g in nodes]
    y, g = 1.0, []
    for j in range(1, 11):
        g.append(theory.growth_gradient(nodes, y))
        y = 1 - C[j, :j] @ np.array(g)
    assert y == pytest.approx(float(exact[-1]), rel=1e-9)


# Limits of the safe step

def test_limits_are_approached_by_huber_functions():
    s, B = 1500, theory.stationary_point()
    cases = [(rkl1(s, 1.0)[0], theory.safe_limit_rkl1(), 1 / (1 + B**2 / 4)),
             (rkl1(s, 1.0)[0], theory.quadratic_threshold(), 1.0),
             (rkc1(s, 1.0, 0.05)[0], theory.safe_limit_rkc1(0.05), 1.0),
             (rkc1(s, 1.0, 1e-9)[0], theory.safe_limit_rkc1(), 1.0)]
    for C, limit, cap in cases:
        assert huber_end_point(0.997 * limit * C, cap) > -1 > huber_end_point(1.003 * limit * C, cap)
    assert theory.safe_limit_rkc1(1e-7) == pytest.approx(theory.safe_limit_rkc1(), rel=1e-5)


def test_stationary_point_is_a_minimum():
    B, limit = theory.stationary_point(), theory.safe_limit_rkl1()
    assert all(theory.huber_threshold(b) > limit for b in np.linspace(0.05, 2.2, 60) if abs(b - B) > 1e-3)


def test_enclosures():
    legendre, chebyshev = verify_legendre(), verify_chebyshev()
    assert legendre.lo < theory.safe_limit_rkl1() < legendre.hi
    assert chebyshev.lo < theory.safe_limit_rkc1(0.05) < chebyshev.hi


def test_multiplier_rkl1():
    """Signs and cancellation used in the proof for RKL1."""
    B = theory.stationary_point()
    G, R, M, _, _ = theory.legendre_arc(B)
    mu = 2 * sqrt(theory.safe_limit_rkl1())
    t0, t1, l1 = B / mu, R / mu, np.log(mu / R)
    assert l1 == pytest.approx((1 + B**2 / 4) / M, rel=1e-10)
    assert np.log(mu / B) > 1 and B**2 * np.log(mu / B) < 2

    def integral(f, a, b):
        return quad(f, a, b, points=[t0] if a < t0 < b else None, epsabs=1e-12)[0]

    def omega(t):
        return -4 * t * np.log(t)

    def Omega(t):
        return t**2 * (1 - 2 * np.log(t))

    def g(t):
        return 1.0 if t <= t0 else G(mu * t)

    def v(t):
        return mu / t * integral(lambda u: u * g(u), 0, t)

    def I(t):
        return integral(lambda u: omega(u) * g(u) ** 2 + (2 * Omega(u) / u - 3 * omega(u)) * v(u) ** 2, 0, t)

    def chi(t):
        return omega(t) * g(t) / v(t) - mu * I(t) / v(t) ** 2

    jump = t1**2 * (1 + 2 * l1 - 4 * l1**2)
    assert jump > 0 and I(t1) == pytest.approx(-jump * v(t1) ** 2, rel=1e-7)
    values = np.array([chi(t) for t in np.linspace(t0, t1, 60)])
    assert values[0] < 0 < values[-1] and np.sum(np.diff(np.sign(values)) != 0) == 1
    assert abs(quad(lambda t: chi(t) / t, t0, t1, epsabs=1e-10)[0]) < 1e-7
    t = t0 / 2
    assert chi(t) == pytest.approx(2 / mu * (-(mu**2) * t**2 * np.log(t) - 2), rel=1e-7)


@pytest.mark.parametrize("eps", [0.001, 0.05, 2 / 13, 2.0])
def test_multiplier_rkc1(eps):
    """Signs and the formula for J(0) used in the proof for RKC1."""
    a = sqrt(2 * eps)
    nu = 2 * a / np.tanh(a)
    mu = sqrt(nu * theory.safe_limit_rkc1(eps))
    b = sqrt(mu**2 - a**2)
    t1 = np.pi / (2 * b)

    def omega(t):
        return nu * np.cosh(a * t) ** 2 * (np.tanh(a) - np.tanh(a * t)) / a

    def Omega(t):
        return quad(omega, 0, t)[0]

    def p(t):
        return 2 * a * np.tanh(a * t)

    def g(t):
        return np.cos(b * t) / np.cosh(a * t)

    def v(t):
        return (b * np.sin(b * t) + a * np.tanh(a * t) * np.cos(b * t)) / (mu * np.cosh(a * t))

    def I(t):
        return quad(lambda u: omega(u) * g(u) ** 2 + (2 * p(u) * Omega(u) - 3 * omega(u)) * v(u) ** 2, 0, t)[0]

    def chi(t):
        return omega(t) * g(t) / v(t) - mu * I(t) / v(t) ** 2

    jump = Omega(t1) - omega(t1) ** 2 / nu
    assert jump > 0 and I(t1) == pytest.approx(-jump * v(t1) ** 2, rel=1e-6)
    values = np.array([chi(t) for t in np.linspace(0.02 * t1, t1, 50)])
    assert values[0] < 0 < values[-1] and np.sum(np.diff(np.sign(values)) != 0) == 1
    J0 = quad(lambda t: 2 * chi(t) / np.cosh(a * t) ** 2, 1e-5 * t1, t1, epsabs=1e-9)[0]
    formula = 2 * omega(t1) * v(t1) / (b * np.cosh(a * t1)) * (1 - p(t1) * omega(t1) / (2 * nu))
    assert formula > 0 and J0 == pytest.approx(formula, rel=1e-3)


@pytest.mark.parametrize("C, tau", [(rkl1(300, 1.0)[0], theory.safe_limit_rkl1()),
                                    (rkc1(300, 1.0, 0.05)[0], theory.safe_limit_rkc1(0.05))])
def test_functional_on_random_functions(C, tau):
    """The functional is nonnegative at the limit step, up to O(1/s), for sums of ridge functions."""
    rng, s = np.random.default_rng(1), len(C) - 1
    for _ in range(25):
        n = rng.integers(1, 7)
        V = rng.standard_normal((n, 3))
        V /= np.linalg.norm(V, axis=1)[:, None]
        c = rng.random(n)
        c /= np.linalg.eigvalsh((V.T * c) @ V)[-1]
        lo = rng.uniform(-0.7, 0.3, n)
        hi = lo + rng.uniform(0.05, 1.5, n)

        def value(z):
            slope = np.clip(V @ z, lo, hi)
            return c @ (slope * (V @ z) - slope**2 / 2)

        def grad(z):
            return V.T @ (c * np.clip(V @ z, lo, hi))

        z, g = [np.zeros(3)], [grad(np.zeros(3))]
        for j in range(1, s):
            z.append(-tau * C[j, :j] @ np.array(g))
            g.append(grad(z[-1]))
        z, g, F = np.array(z), np.array(g), np.array([value(x) for x in z])
        weights = C[s, :s]
        functional = weights @ (2 * F + (g**2).sum(1) - 2 * (g * z).sum(1)) - tau * np.sum((weights @ g) ** 2)
        assert functional >= 2 * minimum(value, grad) - 0.05 * g[0] @ g[0]


def minimum(value, grad):
    """Minimal value, or -inf if the function is unbounded below."""
    x = y = np.zeros(3)
    for k in range(4000):
        previous, x = x, y - grad(y)
        y = x + k / (k + 3) * (x - previous)
    return value(x) if np.linalg.norm(grad(x)) < 1e-4 else -np.inf


# Damping and the comparison with Euler steps

@pytest.mark.parametrize("s", [1, 2, 3, 5, 10, 40, 150])
def test_damping_trade_off(s):
    for eps in (1e-10, 0.05, 1.0, float(s), 10.0 * s**2):
        xi = np.arccosh(1 + eps / s**2)
        zeta = s * np.tanh(xi) / np.tanh(s * xi)
        assert 2 * s**2 / zeta == pytest.approx(max_linear_step("RKC1", s, eps), rel=1e-6)
        C, _ = rkc1(s, 1.0, eps)
        assert huber_end_point(C * min(2 * s, 4 * zeta) * (1 + 1e-9)) < -1
        j = np.arange(s)  # logarithms of tanh(s xi) - tanh(j xi), up to a constant
        r = -2 * xi * j + np.log(-np.expm1(-2 * xi * (s - j))) - np.log1p(np.exp(-2 * xi * j))
        K = np.exp(-np.abs(np.subtract.outer(r, r)))
        assert max(2, zeta) * np.max(K @ C[s, :s]) <= 2 + 1e-6


def test_rkl1_is_not_safer_than_euler():
    for s in [*range(1, 60), 200, 700]:
        cap = 2 / 3 if 3 <= s <= 6 else 1.0
        assert huber_end_point(rkl1(s, 2 * s * (1 + 1e-9))[0], cap) < -1


# Negative weights

def counterexample(C, k, rng):
    """Stages, gradients and values in the plane for which a negative weight k moves the point away."""
    s = len(C) - 1
    u, p = np.zeros(s), np.zeros(s)
    for j in range(s):
        u[j] = 1 - C[j, :j] @ p[:j]
        points = [(0.0, 0.0), *zip(u[:j], p[:j])]
        lower = max([q for x, q in points if x < u[j]] + [q - (x - u[j]) for x, q in points if x > u[j]])
        upper = min([q + (u[j] - x) for x, q in points if x < u[j]] + [q for x, q in points if x > u[j]])
        p[j] = lower + (upper - lower) * rng.uniform(0.3, 0.7)
    nodes = np.array(sorted([(0.0, 0.0), *zip(u, p)]))
    F = np.append(0, np.cumsum(np.diff(nodes[:, 0]) * (nodes[1:, 1] + nodes[:-1, 1]) / 2))
    F = np.interp(u, nodes[:, 0], F) - np.interp(0, nodes[:, 0], F)

    def slack(X, G):
        V = np.append(F, 0.0)
        d = X[:, None] - X[None]
        S = V[:, None] - V[None] - np.einsum("jk,ijk->ij", G, d) - ((G[:, None] - G[None]) ** 2).sum(-1) / 2
        return (S + np.eye(s + 1)).min()

    eta = 1.0
    while True:
        eta /= 2
        X = np.vstack([np.column_stack([u, -C[:s, k] * eta]), [0, 0]])
        G = np.vstack([np.column_stack([p, eta * (np.arange(s) == k)]), [0, 0]])
        if slack(X, G) > 0:
            break
    X[-1] = 0, -4 / (abs(C[-1, k]) * eta)
    assert slack(X, G) > 0
    return X, G


@pytest.mark.parametrize("method, s, tau", [(rkl2, 3, 0.5), (rkl2, 5, 1.0), (rkc2, 4, 0.5), (rkc2, 6, 1.0)])
def test_negative_weight_increases_the_distance(method, s, tau):
    C, _ = method(s, tau)
    assert C[-1, 0] < 0
    X, G = counterexample(C, 0, np.random.default_rng(0))
    start, minimiser = X[0], X[-1]
    end = start - C[-1, :s] @ G[:-1]
    assert np.linalg.norm(end - minimiser) > np.linalg.norm(start - minimiser)


def test_first_weight_of_second_order_methods_is_negative():
    assert all(theory.first_weight_rkl2(s) < 0 for s in range(2, 80))
    for eps in (0, Fraction(2, 13), 7, 1000):
        assert all(theory.first_weight_rkc2(s, eps) < 0 for s in range(2, 30))
    for s in (3, 4, 9):
        scale = 2 / (s * (s + 1))
        assert rkl2(s, 1.0)[0][s, 0] == pytest.approx(scale * float(theory.first_weight_rkl2(s)), rel=1e-9)
        w = 1 + 2 / 13 / s**2
        xi = np.arccosh(w)
        scale = np.sinh(xi) / (s * np.sinh(s * xi))
        assert rkc2(s, 1.0)[0][s, 0] == pytest.approx(
            scale * float(theory.first_weight_rkc2(s, Fraction(2, 13))), rel=1e-6)


@pytest.mark.parametrize("method", [rkl2, rkc2])
def test_second_order_methods_are_not_safe_at_step_one(method):
    assert worst_case(method(4, 1.0)[0], "distance").value > 1.004
