# Instability of super-time-stepping methods

Code for the paper

> G. Morgante, *Nonlinear instability of super-time-stepping methods: sharp bounds for
> convex gradient flows*, 2026.

It computes the worst cases of the stabilized methods RKC and RKL over convex gradient
flows, the longest steps that never move away from a minimiser, and the comparison on three
nonlinear diffusion problems.

## Installation

Tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

Run from the root of the repository:

```bash
python -m experiments.worst_cases
python -m experiments.nonlinear_diffusion
python -m experiments.figures
```

The first two scripts write their data to `results/` and take about two minutes together on
four cores. The third writes the figures to `figures/` and the tables to `tables/`.

| Paper | Script | Output |
|---|---|---|
| Figure 1, Table 1 | `worst_cases` | `growth.pdf`, `worst.tex` |
| Figure 2 | `worst_cases` | `safe.pdf` |
| Figure 3, Table 2 | `nonlinear_diffusion` | `pde.pdf`, `cost.tex` |
| Figure 4, Table 3 | `nonlinear_diffusion` | `stall.pdf`, `stall.tex` |
| Online Resource 1 | `enclosures` | printed |

Some runs in Table 3 are unstable and amplify rounding errors, so the final gaps of RKC1 can
differ slightly between machines.

## Tests

```bash
python -m pytest
```

The tests check the statements of the paper numerically. The growth on a scalar function is
verified in exact rational arithmetic, and the limits of the safe step with rational
intervals.

## Contents

- `sts/methods.py`: RKC, RKL, the optimized gradient method and the silver steps as
  Runge-Kutta matrices
- `sts/pep.py`: worst cases as semidefinite programs
- `sts/theory.py`: formulas and constructions from the theorems
- `sts/diffusion.py`: the three diffusion problems
- `experiments/`: scripts for the figures and tables
- `tests/`

## License

MIT
