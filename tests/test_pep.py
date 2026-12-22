import pytest

from sts.methods import euler, max_linear_step, ogm, rkc1, rkc2, rkl1, silver
from sts.pep import lipschitz_constant, worst_case
from sts.theory import lipschitz_rkc1, lipschitz_rkl1, ogm_length


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("h", [0.5, 1.0, 1.5])
def test_constant_steps(n, h):
    # exact rate of gradient descent, Drori and Teboulle (2014)
    expected = max(1 / (2 * n * h + 1), (1 - h) ** (2 * n)) / 2
    assert worst_case(euler([h] * n), "value").value == pytest.approx(expected, abs=1e-5)


def test_euler_steps_up_to_two_are_safe():
    assert worst_case(euler([1.9, 0.7, 2.0]), "distance").value == pytest.approx(1, abs=1e-5)


def test_energy_does_not_depend_on_the_distance_bound():
    C, _ = rkc2(6)
    bounded, free = worst_case(C, "energy"), worst_case(C, "energy", bound=None)
    assert bounded.reliable
    assert bounded.value == pytest.approx(free.value, abs=1e-3)


def test_lipschitz_constant():
    assert lipschitz_constant(rkl1(4)[0]) == pytest.approx(lipschitz_rkl1(4), rel=1e-4)
    C, _ = rkc1(4, tau=max_linear_step("RKC1", 4))
    assert lipschitz_constant(C) == pytest.approx(lipschitz_rkc1(4, 0.05), rel=1e-4)


def test_ogm_step_is_safe_and_matches_the_flow():
    C = ogm(6)
    assert worst_case(C, "distance").value == pytest.approx(1, abs=1e-5)
    assert worst_case(C, "value").value * (4 * ogm_length(6) + 2) == pytest.approx(1, abs=1e-4)


def test_one_long_step_after_the_silver_steps():
    h = silver(7)
    longest = h.sum() + 2
    assert worst_case(euler([*h, longest]), "distance").value == pytest.approx(1, abs=1e-5)
    assert worst_case(euler([*h, longest + 0.2]), "distance").value > 1.01
