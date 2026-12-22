"""Figures and tables of the paper, from the files in results/.

    python -m experiments.figures

Writes figures/*.pdf and tables/*.tex.
"""

import json
import logging
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sts import theory

for name in ("fontTools", "matplotlib.font_manager"):
    logging.getLogger(name).setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
INK, GREY, LIGHT = "#191919", "#666666", "#b8b8b8"
STYLES = {  # colour, line, marker, label
    "RKL1": ("#257de0", "-", "o", "RKL1"),
    "RKC1": ("#f47230", "-", "s", "RKC1"),
    "RKL2": ("#00b894", "--", "^", "RKL2"),
    "RKC2": ("#f2a600", "--", "D", "RKC2"),
    "OGM": ("#6a4ce2", "-", "v", "OGM step"),
    "silver": ("#ee7fac", "-.", "P", "Silver steps"),
    "Euler": (GREY, ":", "x", "Euler"),
}

plt.rcParams.update({
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": "#e7e7e7",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False, "legend.fontsize": 8,
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def line(ax, x, y, method, **kwargs):
    colour, dash, marker, label = STYLES[method]
    cross = marker == "x"
    ax.plot(x, y, color=colour, ls=dash, marker=marker, ms=3.4, lw=1.2, label=label,
            mec=colour if cross else "white", mew=1.1 if cross else 0.5, **kwargs)


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def growth_figure(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.6), gridspec_kw={"wspace": 0.32})
    for m in ("RKC1", "RKC2", "RKL1", "RKL2"):
        rows = [r for r in data["growth"] if r["method"] == m]
        line(a, [r["s"] for r in rows], [r["D"]["value"] for r in rows], m)
    s = np.arange(3, 11)
    a.plot(s, [theory.lipschitz_rkc1(k, 0.05) for k in s], color=LIGHT, lw=1.1)
    s = s[s % 3 != 2]
    w = 1 + 0.05 / s**2
    lower = w * (2 * w) ** ((s - 1) // 3) / np.cosh(s * np.arccosh(w))
    a.plot(s, lower**2, color=LIGHT, lw=1.1)
    a.text(6.5, 1.8e5, "exact $K$", color=GREY, fontsize=8, ha="right")
    a.text(10.15, 1.6, "scalar example", color=GREY, fontsize=8, ha="right")
    a.set(yscale="log", xlabel="stages $s$", ylim=(0.7, 3e7), xticks=range(3, 11),
          ylabel="$D$", title="(a)")
    a.legend(loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.8, handletextpad=0.5)

    nodes = theory.growth_nodes("RKC1", 16)
    stages = theory.exact_stages("RKC1", 16, lambda x: theory.growth_gradient(nodes, x))
    linear = theory.exact_stages("RKC1", 16, lambda x: Fraction(9, 10) * x)
    b.plot([float(y) for y in linear], color=LIGHT, marker="o", ms=3, lw=1.1)
    line(b, range(17), [float(y) for y in stages], "RKC1")
    b.text(0.2, 9, "quadratic $f$: $|y_j|\\leq 1$", color=GREY, fontsize=8)
    b.text(11.6, -26, "convex $f$:\n$y_{16}=-2^{5}$", fontsize=8, ha="right", linespacing=1.5)
    b.set(xlabel="stage $j$", ylabel="$y_j$", xticks=range(0, 17, 4),
          title="(b)")
    save(fig, "growth")


def safe_figure(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.6), gridspec_kw={"wspace": 0.25})

    def draw(ax, method, kind):
        rows = [r for r in data["safe_step"] if (r["method"], r["kind"]) == (method, kind)]
        line(ax, [r["s"] for r in rows], [r["tau"] for r in rows], method)

    for m, kind in (("RKL1", "D"), ("RKC1", "D"), ("RKL2", "D1%"), ("RKC2", "D1%")):
        draw(a, m, kind)
    for m in ("RKL1", "RKC1", "RKL2", "RKC2"):
        draw(b, m, "W")
    for m, limit in (("RKL1", theory.safe_limit_rkl1()), ("RKC1", theory.safe_limit_rkc1(0.05))):
        a.axhline(limit, color=STYLES[m][0], lw=0.8, ls=(0, (2, 2)))
        a.text(15.2, limit + 0.2, f"{limit:.2f}", fontsize=8, color=GREY, ha="right")
    s = np.arange(1, 17)
    for ax in (a, b):
        ax.plot(s, 2 * s, color=GREY, ls=":", lw=1.4, label="Euler, $2s$")
        ax.plot(s, [theory.ogm_length(k) for k in s], color=STYLES["OGM"][0], lw=1.4, label="OGM step")
        ax.set(xlim=(1.5, 15.5), xlabel="stages $s$")
    a.set(ylim=(0, 12), ylabel="step length ($1/L$)", title="(a)")
    b.set(ylim=(0, 82), title="(b)")
    b.legend(loc="upper left", handlelength=2.2)
    save(fig, "safe")


def cost_figure(data):
    titles = {"tv": "(a)", "plap": "(b)", "sat": "(c)"}
    fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (problem, title) in zip(axes, titles.items()):
        for m in STYLES:
            points = next(r["points"] for r in data["curves"]
                          if (r["problem"], r["method"], r["seed"]) == (problem, m, 0))
            front, best = [], np.inf
            for cost, error in sorted((q["gradients"], q["error"]) for q in points):
                if error < best:
                    front.append((cost, error))
                    best = error
            line(ax, *zip(*front), m)
        ax.set(xscale="log", yscale="log", xlabel="gradient evaluations", title=title, ylim=(2e-4, 2))
        ax.set_xticks([v for v in (10, 30, 100, 300) if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.minorticks_off()
    axes[0].set_ylabel("relative error at fixed time")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, -0.03), columnspacing=1.6, handlelength=2.2)
    save(fig, "pde")


def stall_figure(data):
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for m in ("Euler", "silver", "OGM", "RKC2", "RKL2", "RKL1", "RKC1"):
        gap = next(np.array(r["gap"]) for r in data["long_runs"]
                   if (r["eps"], r["seed"], r["method"], r["s"], r["trial"]) == (0.01, 0, m, 8, 0))
        if (gap < 1e-11).any():
            gap = gap[: np.argmax(gap < 1e-11)]
        every = max(1, len(gap[:126]) // 6)
        line(ax, 8 * np.arange(len(gap)), gap, m, markevery=every)
    ax.set(yscale="log", ylim=(1e-11, 2), xlim=(0, 1000), xlabel="gradient evaluations",
           ylabel="$(F-F^\\star)/(F_0-F^\\star)$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.4)
    save(fig, "stall")


def number(v):
    if v < 1e4:
        return f"{v:.3g}" if v < 1000 else f"{v:.0f}"
    exponent = int(np.log10(v))
    return r"$%.2f\times10^{%d}$" % (v / 10**exponent, exponent)


def write_table(name, rows):
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / f"{name}.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")


def tables(worst, diffusion):
    growth = {(r["method"], r["s"]): r for r in worst["growth"]}
    rows = []
    for m in ("RKC1", "RKL1", "RKC2", "RKL2"):
        if rows:
            rows.append(r"\addlinespace")
        for s in (4, 6, 8):
            r = growth[m, s]
            bound = "" if m in ("RKC1", "RKL1") else r"$\geq$\,"
            cells = [m if s == 4 else "", str(s), f"{r['tau']:.1f}", number(r["D"]["value"]),
                     number(r["W"]["value"]), bound + number(r["K_lower"])]
            rows.append(" & ".join(cells) + r" \\")
    write_table("worst", rows)

    rows = []
    for m in STYLES:
        cells = [STYLES[m][3]]
        for problem in ("tv", "plap", "sat"):
            for tolerance in (0.05, 0.01):
                cost = [min(q["gradients"] for q in r["points"] if q["error"] <= tolerance)
                        for r in diffusion["curves"] if (r["problem"], r["method"]) == (problem, m)]
                cells.append(str(min(cost)) if min(cost) == max(cost) else f"{min(cost)}--{max(cost)}")
        rows.append(" & ".join(cells) + r" \\")
    write_table("cost", rows)

    rows = []
    labels = {"RKC1": r"RKC1, $\varepsilon=0.05$", "RKC1, eps=2/13": r"RKC1, $\varepsilon=2/13$"}
    for m in ("RKC1", "RKC1, eps=2/13", "RKC2", "RKL1", "RKL2", "OGM", "silver", "Euler"):
        runs = [r for r in diffusion["long_runs"] if r["method"] == m]
        failed = {(r["eps"], r["seed"], r["s"]) for r in runs if r["increases"]}
        cells = [labels.get(m) or STYLES[m][3], f"{len(failed)} of 27"]
        for eps in (0.05, 0.01, 0.002):
            gap = max(r["final_gap"] for r in runs if r["eps"] == eps)
            exponent = int(np.floor(np.log10(max(gap, 1e-300))))
            cells.append(r"$<10^{-12}$" if gap < 1e-12 else
                         r"$%.0f\times10^{%d}$" % (gap / 10.0**exponent, exponent))
        rows.append(" & ".join(cells) + r" \\")
    write_table("stall", rows)


if __name__ == "__main__":
    worst = json.loads((ROOT / "results" / "worst_cases.json").read_text())
    diffusion = json.loads((ROOT / "results" / "nonlinear_diffusion.json").read_text())
    growth_figure(worst)
    safe_figure(worst)
    cost_figure(diffusion)
    stall_figure(diffusion)
    tables(worst, diffusion)
