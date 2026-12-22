"""Cost at a fixed time and long-time behaviour on three nonlinear diffusion problems.

    python -m experiments.nonlinear_diffusion

Writes results/nonlinear_diffusion.json.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sts.diffusion import PLaplacian, SaturatedConduction, TotalVariation, step
from sts.methods import euler, ogm, rkc1, rkc2, rkl1, rkl2, silver

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = (0, 1, 2)
PROBLEMS = {"tv": (TotalVariation, 1.0), "plap": (PLaplacian, 20.0), "sat": (SaturatedConduction, 200.0)}
STABILIZED = {"RKL1": (rkl1, 2), "RKC1": (rkc1, 2), "RKL2": (rkl2, 3), "RKC2": (rkc2, 3)}
METHODS = (*STABILIZED, "OGM", "silver", "Euler")
TV_EPS = (0.05, 0.01, 0.002)
BUDGET = 1920
TRIALS = 4


@lru_cache(None)
def longest_step(name, s):
    if name in STABILIZED:
        return STABILIZED[name][0](s)[1]
    return {"OGM": lambda: ogm(s)[-1].sum(), "silver": lambda: silver(s).sum(), "Euler": lambda: 2.0 * s}[name]()


def method(name, tau):
    """The method with the smallest number of stages that allows the step tau."""
    s = STABILIZED[name][1] if name in STABILIZED else 1
    while longest_step(name, s) < tau * (1 - 1e-12):
        s += 1
    if name in STABILIZED:
        return STABILIZED[name][0](s, tau=tau)[0]
    if name == "Euler":
        return euler(np.full(s, tau / s))
    return (ogm(s) if name == "OGM" else euler(silver(s))) * (tau / longest_step(name, s))


def integrate(problem, C, steps):
    u = problem.u0
    for _ in range(steps):
        u = step(problem, C, u)
    return u


def reference(name, seed):
    """RKL2 with step 1/(2L), and the difference from the solution with twice the step."""
    cls, t = PROBLEMS[name]
    problem = cls(seed=seed)
    tau = t * problem.L
    n = int(np.ceil(2 * tau))
    fine = integrate(problem, rkl2(3, tau=tau / n)[0], n)
    coarse = integrate(problem, rkl2(3, tau=tau / (n // 2))[0], n // 2)
    error = np.linalg.norm(fine - coarse) / np.linalg.norm(fine - problem.u0)
    return {"problem": name, "seed": seed, "time": tau, "error": error, "solution": fine}


def cost_curve(name, seed, scheme, solution):
    """Error at the final time for 1, ..., 64 equal steps."""
    cls, t = PROBLEMS[name]
    problem = cls(seed=seed)
    scale = np.linalg.norm(solution - problem.u0)
    points = []
    for m in range(1, 5 if scheme == "Euler" else 65):
        C = method(scheme, t * problem.L / m)
        u, energy, increases = problem.u0, problem.value(problem.u0), 0
        tolerance = 1e-9 * energy
        for _ in range(m):
            u = step(problem, C, u)
            previous, energy = energy, problem.value(u)
            increases += energy > previous + tolerance
        points.append({"steps": m, "stages": len(C) - 1, "gradients": m * (len(C) - 1),
                       "error": np.linalg.norm(u - solution) / scale, "increases": int(increases)})
    return {"problem": name, "seed": seed, "method": scheme, "points": points}


def tv_minimum(eps, seed):
    """Minimal energy, by Nesterov's method for strongly convex functions."""
    problem = TotalVariation(eps=eps, seed=seed)
    q = 1 / np.sqrt(problem.L)
    x = y = problem.u0
    for _ in range(10000):
        previous, x = x, y - problem.grad(y) / problem.L
        y = x + (1 - q) / (1 + q) * (x - previous)
    return {"eps": eps, "seed": seed, "energy": problem.value(x), "gradient": np.linalg.norm(problem.grad(x))}


def long_run(eps, seed, scheme, s, minimum, trial):
    """Repeated steps of the longest admissible length.

    Unstable runs amplify rounding errors. Trials after the first start from an initial value
    perturbed by a relative amount of 1e-15, to see how much the result depends on them.
    """
    problem = TotalVariation(eps=eps, seed=seed)
    if scheme == "RKC1, eps=2/13":
        C = rkc1(s, eps=2 / 13)[0]
    else:
        C = method(scheme, longest_step(scheme, s))
    u = problem.u0
    if trial:
        u = u * (1 + 1e-15 * np.random.default_rng(trial).standard_normal(u.shape))
    e = [problem.value(u) - minimum]
    for _ in range(BUDGET // s):
        u = step(problem, C, u)
        e.append(problem.value(u) - minimum)
    e = np.array(e) / e[0]
    r = {"eps": eps, "seed": seed, "method": scheme, "s": s, "trial": trial,
         "increases": int(np.sum(e[1:] > e[:-1] + 1e-9)), "final_gap": e[-1]}
    if trial == 0:
        r["gap"] = e.tolist()
    return r


def run(job):
    return job[0](*job[1:])


def main():
    with Pool() as pool:
        references = pool.map(run, [(reference, p, seed) for p in PROBLEMS for seed in SEEDS], chunksize=1)
        minima = pool.map(run, [(tv_minimum, eps, seed) for eps in TV_EPS for seed in SEEDS], chunksize=1)
        curves = pool.map(run, [(cost_curve, r["problem"], r["seed"], m, r["solution"])
                                for r in references for m in METHODS], chunksize=1)
        runs = pool.map(run, [(long_run, r["eps"], r["seed"], m, s, r["energy"], trial) for r in minima
                              for m in (*METHODS, "RKC1, eps=2/13") for s in (8, 16, 32)
                              for trial in range(TRIALS)], chunksize=4)
    for r in references:
        del r["solution"]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "nonlinear_diffusion.json").write_text(
        json.dumps({"references": references, "minima": minima, "curves": curves, "long_runs": runs}))

    print("largest error of the reference solutions: %.1e" % max(r["error"] for r in references))
    print("largest gradient norm at the minima: %.1e" % max(r["gradient"] for r in minima))
    print("steps with energy increase at fixed time:",
          sum(q["increases"] for r in curves for q in r["points"]))
    print("\nlong runs with an energy increase, smallest and largest final gap over the trials")
    for m in (*METHODS, "RKC1, eps=2/13"):
        for eps in TV_EPS:
            trials = [[r for r in runs if (r["method"], r["eps"], r["trial"]) == (m, eps, k)]
                      for k in range(TRIALS)]
            counts = [sum(r["increases"] > 0 for r in rows) for rows in trials]
            gaps = [max(r["final_gap"] for r in rows) for rows in trials]
            print(f"{m:15} {eps:<6} {max(counts)}/{len(trials[0])}  {min(gaps):.0e}  {max(gaps):.0e}")


if __name__ == "__main__":
    main()
