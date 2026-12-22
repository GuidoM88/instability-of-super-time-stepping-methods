"""Rational enclosures of the limits of the safe step.

    python -m experiments.enclosures

Intervals with rational end points, rounded outwards to multiples of 1e-44. The tails of the
series are bounded in Online Resource 1 of the paper.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, isqrt

SCALE = 10**44


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


@dataclass(frozen=True)
class Interval:
    """Closed rational intervals, rounded outwards on a fixed decimal grid."""

    lo: Fraction
    hi: Fraction

    def __init__(self, lo, hi=None):
        low = Fraction(lo)
        high = low if hi is None else Fraction(hi)
        require(low <= high, "reversed endpoints")
        object.__setattr__(self, "lo", Fraction(floor(low * SCALE), SCALE))
        object.__setattr__(self, "hi", Fraction(ceil(high * SCALE), SCALE))

    @staticmethod
    def box(value):
        return value if isinstance(value, Interval) else Interval(value)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        other = self.box(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self.box(other))

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self.box(other)
        ends = [x * y for x in (self.lo, self.hi) for y in (other.lo, other.hi)]
        return Interval(min(ends), max(ends))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.box(other)
        require(other.lo * other.hi > 0, "division by an interval containing zero")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def __rtruediv__(self, other):
        return self.box(other) / self

    def inside(self, left, right):
        return Fraction(left) < self.lo and self.hi < Fraction(right)


TAIL = Interval("-1e-39", "1e-39")


def log_box(x):
    require(1 <= x.lo and x.hi <= 5, "log argument outside the certified range")
    z = (x - 1) / (x + 1)
    z2 = z * z
    series = Interval(0)
    for k in reversed(range(130)):
        series = Fraction(1, 2 * k + 1) + z2 * series
    return 2 * z * series + TAIL


def exp_box(x):
    require(-1 <= x.lo and x.hi <= 1, "exp argument outside the certified range")
    series = Interval(1)
    for k in reversed(range(1, 41)):
        series = 1 + x * series / k
    return series + TAIL


def sqrt_box(x):
    require(x.lo >= 0, "negative argument to sqrt")
    low = isqrt(floor(x.lo * SCALE**2))
    high = isqrt(floor(x.hi * SCALE**2)) + 1
    return Interval(Fraction(low, SCALE), Fraction(high, SCALE))


def bessel_series(x):
    """J_0, x J_0', the regular part S of the log solution, and x S'."""
    require(1 <= x.lo and x.hi <= 3, "Bessel argument outside the certified range")
    factor = -x * x / 4
    term = Interval(1)
    harmonic = Fraction(0)
    j, dj, s, ds = term, Interval(0), Interval(0), Interval(0)
    for k in range(1, 31):
        term = factor * term / (k * k)
        harmonic += Fraction(1, k)
        j += term
        dj += 2 * k * term
        s -= harmonic * term
        ds -= 2 * k * harmonic * term
    return j + TAIL, dj + TAIL, s + TAIL, ds + TAIL


def legendre_arc(B, x):
    """Return G, -x G', U and -x U' in the notation of the note."""
    j0, dj0, s0, ds0 = bessel_series(B)
    j, dj, s, ds = bessel_series(x)
    log_ratio = log_box(x / B)
    y0, dy0 = s0, j0 + ds0
    y, dy = j * log_ratio + s, dj * log_ratio + j + ds
    U = dy0 * j - dj0 * y
    N = dj0 * dy - dy0 * dj
    G = U - B * B / 2 * (j0 * y - y0 * j)
    M = N + B * B / 2 * (j0 * dy - y0 * dj)
    return G, M, U, N


def shooting_data(B, D):
    require(legendre_arc(B, Interval(D.lo))[0].lo > 0, "G at the lower endpoint")
    require(legendre_arc(B, Interval(D.hi))[0].hi < 0, "G at the upper endpoint")
    _, M, U, N = legendre_arc(B, D)
    require(M.lo > 0, "nonpositive exit momentum")
    L = (1 + B * B / 4) / M
    T = D * exp_box(L)
    return 1 + U - L * N, T, L


def verify_legendre():
    left, right = "1.09119160252869019", "1.09119160252869020"
    d_left = Interval("2.49589728653460623903", "2.49589728653460623905")
    d_right = Interval("2.49589728653460624174", "2.49589728653460624176")
    minus, _, _ = shooting_data(Interval(left), d_left)
    plus, _, _ = shooting_data(Interval(right), d_right)
    require(minus.hi < 0 < plus.lo, "stationarity is not bracketed")
    B = Interval(left, right)
    D = Interval("2.495897286534605", "2.495897286534608")
    _, T, L = shooting_data(B, D)
    require(L.inside("0.7504", "0.7505"), "exit time outside the proof bounds")
    log_ratio = log_box(T / B)
    require(log_ratio.lo > 1 and (B * B * log_ratio).hi < 2, "wrong initial arc sign")
    require((1 + 2 * L - 4 * L * L).lo > 0, "negative jump in the wrong direction")
    threshold = T * T / 4
    require(threshold.inside("6.98545709103", "6.98545709105"), "RKL1 enclosure")
    return threshold


def pi_box():
    def atan_reciprocal(n):
        partial = sum(Fraction((-1)**k, (2*k + 1) * n**(2*k + 1)) for k in range(35))
        return Interval(partial) + TAIL

    return 16 * atan_reciprocal(5) - 4 * atan_reciprocal(239)


def verify_chebyshev():
    r = sqrt_box(Interval("0.1"))
    sinh = (exp_box(r) - exp_box(-r)) / 2
    cosh = (exp_box(r) + exp_box(-r)) / 2
    K = 2 * r * cosh / sinh
    pi = pi_box()
    left, right = "3.36657602303", "3.36657602305"
    for endpoint, sign in ((left, -1), (right, 1)):
        frequency = sqrt_box(K * Interval(endpoint) - r * r)
        a = pi / (2 * frequency)
        u = r * (1 - a)
        residual = frequency * (exp_box(u) - exp_box(-u)) / (2 * r * cosh) - 1
        require((residual * sign).lo > 0, "RKC1 root not bracketed")
    return Interval(left, right)


if __name__ == "__main__":
    verify_legendre()
    print("RKL1           6.98545709103 < theta < 6.98545709105")
    verify_chebyshev()
    print("RKC1 eps=1/20  3.36657602303 < theta < 3.36657602305")
