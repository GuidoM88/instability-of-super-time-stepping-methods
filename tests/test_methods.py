import numpy as np
import pytest
from scipy.special import eval_chebyt, eval_legendre

from sts.methods import euler, max_linear_step, ogm, rkc1, rkc2, rkl1, rkl2, silver, stability_polynomials
from sts.theory import ogm_length

METHODS = {"RKL1": rkl1, "RKC1": rkc1, "RKL2": rkl2, "RKC2": rkc2}


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("s", [3, 6, 11])
def test_consistency(name, s):
    C, tau = METHODS[name](s)
    assert C[-1].sum() == pytest.approx(tau)
    if name.endswith("2"):
        assert C[-1] @ C.sum(axis=1) == pytest.approx(tau**2 / 2)


def test_stability_polynomials():
    lam, s = np.linspace(0, 1, 101), 6
    C, tau = rkl1(s)
    assert np.allclose(stability_polynomials(C, lam)[-1], eval_legendre(s, 1 - 2 * lam))
    C, tau = rkc1(s, eps=0.05)
    w = 1 + 0.05 / s**2
    w1 = (1 + w) / tau
    assert np.allclose(stability_polynomials(C, lam)[-1], eval_chebyt(s, w - w1 * tau * lam) / eval_chebyt(s, w))


@pytest.mark.parametrize("name", METHODS)
def test_max_linear_step(name):
    lam = np.linspace(0, 1, 20001)
    for s in range(3, 21):
        C, _ = METHODS[name](s, tau=max_linear_step(name, s))
        assert np.abs(stability_polynomials(C, lam)[-1]).max() <= 1 + 1e-8
        assert np.abs(stability_polynomials(1.001 * C, lam)[-1]).max() > 1 + 1e-6


def test_euler_and_silver():
    assert np.array_equal(euler([1, 2, 3]), [[0, 0, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0], [1, 2, 3, 0]])
    for k in range(1, 6):
        assert silver(2**k - 1).sum() == pytest.approx((1 + 2**0.5) ** k - 1)


@pytest.mark.parametrize("s", [1, 2, 3, 6, 40])
def test_ogm(s):
    C = ogm(s)
    assert C[-1].sum() == pytest.approx(ogm_length(s), rel=1e-12)
    assert ogm_length(s) >= ((s + 1) ** 2 - 2) / 4 - 1e-9
    assert np.abs(stability_polynomials(C, np.linspace(0, 1, 501))[-1]).max() <= 1 + 1e-9
