import numpy as np
import pytest

from sts.diffusion import PLaplacian, SaturatedConduction, TotalVariation


@pytest.mark.parametrize("cls", [TotalVariation, PLaplacian, SaturatedConduction])
@pytest.mark.parametrize("scale", [0.05, 3.0])
def test_gradient_and_cocoercivity(cls, scale):
    problem, rng = cls(n=16), np.random.default_rng(0)
    u, v, d = rng.standard_normal((3, 16, 16))
    u = problem.u0 + scale * u
    difference = (problem.value(u + 1e-5 * d) - problem.value(u - 1e-5 * d)) / 2e-5
    assert difference == pytest.approx((problem.grad(u) * d).sum(), rel=1e-5)
    dg = problem.grad(u + scale * v) - problem.grad(u)
    assert (dg**2).sum() <= problem.L * scale * (dg * v).sum() * (1 + 1e-12)
