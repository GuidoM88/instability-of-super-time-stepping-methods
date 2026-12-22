"""Worst cases of one step and longest safe steps.

    python -m experiments.worst_cases

Writes results/worst_cases.json. All methods run at their maximal linear step. A value is
marked as reliable if the duality gap, recomputed from the dual solution, and the effect of
the dual residuals are together below 1e-4.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import warnings
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

from sts import theory
from sts.methods import euler, max_linear_step, ogm, rkc1, rkc2, rkl1, rkl2, silver
from sts.pep import lipschitz_constant, worst_case

warnings.filterwarnings("ignore", message="Solution may be inaccurate")

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = {"RKL1": rkl1, "RKC1": rkc1, "RKL2": rkl2, "RKC2": rkc2}
# measure and tolerance of the three kinds of safe step
SAFE = {"D": ("distance", 1e-4), "D1%": ("distance", 1e-2), "W": ("energy", 1e-4)}


def full_step(name, s):
    return METHODS[name](s, tau=max_linear_step(name, s))


def solve(C, measure):
    r = worst_case(C, measure)
    return {**asdict(r), "reliable": r.reliable}


def growth(name, s):
    C, tau = full_step(name, s)
    r = {"method": name, "s": s, "tau": tau, "D": solve(C, "distance"), "W": solve(C, "energy"),
         "K_lower": theory.vertex_bound(C)}
    if s <= 5:
        r["K"] = lipschitz_constant(C)
    return r


def safe_step(name, s, kind):
    """Bisection for the longest step with worst case at most 1 + tolerance."""
    measure, tolerance = SAFE[kind]
    C, tau = full_step(name, s)

    def safe(t):
        return worst_case(C * (t / tau), measure).value <= 1 + tolerance

    if safe(tau):
        return {"method": name, "s": s, "kind": kind, "tau": tau}
    lo, hi = 0.0, min(tau, 12.0)
    while safe(hi):
        lo, hi = hi, min(2 * hi, tau)
    while hi - lo > 2e-3 * hi:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if safe(mid) else (lo, mid)
    return {"method": name, "s": s, "kind": kind, "tau": lo}


def certified(name, n):
    C = ogm(n) if name == "OGM" else euler(silver(n))
    tau = float(C[-1].sum())
    return {"method": name, "s": n, "tau": tau, "D": solve(C, "distance"), "W": solve(C, "energy"),
            "E": (4 * tau + 2) * worst_case(C, "value").value, "K_lower": theory.vertex_bound(C)}


def pepit_check(name, s, measure):
    """The same worst case, formulated and solved with PEPit."""
    from PEPit import PEP
    from PEPit.functions import SmoothConvexFunction

    C, _ = full_step(name, s)
    problem = PEP()
    f = problem.declare_function(SmoothConvexFunction, L=1.0)
    minimiser, x0 = f.stationary_point(), problem.set_initial_point()
    distance = measure == "distance"
    problem.set_initial_condition((x0 - minimiser) ** 2 <= 1 if distance else f(x0) - f(minimiser) <= 1)
    x, g = x0, []
    for j in range(1, s + 1):
        g.append(f.gradient(x))
        x = x0 - sum((C[j, k] * g[k] for k in range(j)), 0 * x0)
    problem.set_performance_metric((x - minimiser) ** 2 if distance else f(x) - f(minimiser))
    ours = worst_case(C, measure).value
    value = float(problem.solve(verbose=0))
    return {"method": name, "s": s, "measure": measure, "value": value, "difference": abs(value / ours - 1)}


def run(job):
    return job[0](*job[1:])


def main():
    jobs = [(growth, m, s) for m in METHODS for s in range(3, 11)]
    jobs += [(safe_step, m, s, kind) for m in METHODS for s in (3, 4, 5, 6, 7, 8, 10, 12, 15)
             for kind in SAFE if kind != "D" or m in ("RKL1", "RKC1")]
    jobs += [(certified, m, n) for m in ("OGM", "silver") for n in (3, 7, 15)]
    jobs += [(pepit_check, m, s, k) for m in METHODS for s in (4, 6) for k in ("distance", "energy")]
    jobs.sort(key=lambda job: -job[2])
    with Pool() as pool:
        out = pool.map(run, jobs, chunksize=1)
    results = {f.__name__: sorted((r for job, r in zip(jobs, out) if job[0] is f),
                                  key=lambda r: (r["method"], r["s"]))
               for f in (growth, safe_step, certified, pepit_check)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "worst_cases.json").write_text(json.dumps(results, indent=1))

    print("method   s     tau          D          W    K_lower")
    for r in results["growth"] + results["certified"]:
        note = "" if r["D"]["reliable"] and r["W"]["reliable"] else "  not reliable"
        print(f"{r['method']:6} {r['s']:3d} {r['tau']:7.2f} {r['D']['value']:10.5g} "
              f"{r['W']['value']:10.5g} {r['K_lower']:10.5g}{note}")
    print("\nlongest safe steps")
    for m in METHODS:
        for kind in SAFE:
            taus = [f"{r['tau']:.2f}" for r in results["safe_step"] if (r["method"], r["kind"]) == (m, kind)]
            if taus:
                print(f"{m} {kind:4}", *taus)
    print("\nlargest relative difference from PEPit: %.1e" % max(r["difference"] for r in results["pepit_check"]))


if __name__ == "__main__":
    main()
