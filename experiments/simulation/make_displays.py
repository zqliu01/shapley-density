"""Figures and table of the simulation study, from the tables written by summarize.py.

  output/figures/sim_density.pdf        the exact Shapley density of the two-dimensional PRM game with one sample;
  output/figures/sim_error_runtime.pdf  for the two games, against the sample size: (a, b) relative RMSE of SHAPE, of
                                        the high-budget estimate of the finite-sample Shapley values and of the
                                        most accurate of the five Monte Carlo estimators at each budget; (c, d)
                                        wall-clock time of SHAPE, of the high-budget estimate and of the fastest
                                        of the five Monte Carlo estimators at each budget; markers are medians
                                        over the samples and vertical bars span their 10% and 90% quantiles;
  output/tables/sim_inference.tex       bias, standard deviation, average standard error and coverage at the fixed
                                        points.

Usage, from the repository root:
    python -m experiments.simulation.make_displays
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, LogLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .. import plotting as P
from ..plotting import plt
from . import config as C
from .common import OUTPUT_DIR, RESULTS_DIR

DENSITY = r"\varphi^U"
DIVERGING = LinearSegmentedColormap.from_list("value", ["#b2302f", "#e98a89", "#f0efec", "#86b6ef", "#1c5cab"])
SHAPE_STYLE = dict(color=P.INK, marker="D", linestyle="-")
REFERENCE_STYLE = dict(color=P.GOLD, marker="o", linestyle="-", linewidth=0.9, markersize=5.5,
                       markerfacecolor="none", markeredgecolor=P.GOLD, markeredgewidth=1.0)


def read_csv(path: Path) -> list[dict]:
    def convert(v: str):
        if v == "":
            return None
        try:
            return float(v)
        except ValueError:
            return v

    with open(path, newline="") as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def cell(rows, game, n, method, mult=None):
    for r in rows:
        if (r["game"], r["n"], r["method"], r["budget_mult"]) == (game, n, method, mult):
            return r
    raise KeyError((game, n, method, mult))


# ---------------------------------------------------------------- density map
def density_panel(fig, ax, ill: dict) -> None:
    c0, K, Q, X = ill["c0"], np.array(ill["K"]), np.array(ill["Q"]), np.array(ill["sample"])
    q1, q2 = Q[:, 0], Q[:, 1] * np.sign(Q[1, 1])
    g = np.linspace(-3, 3, 301)
    Z = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    V = (c0 + np.einsum("ni,ij,nj->n", Z, K, Z)).reshape(len(g), len(g))
    im = ax.pcolormesh(g, g, V, cmap=DIVERGING, norm=TwoSlopeNorm(0.0, c0, 5.0), shading="auto", rasterized=True)
    ax.contour(g, g, V, levels=[0.0], colors=P.INK2, linewidths=0.6)
    ax.scatter(X[:, 0], X[:, 1], s=3, facecolor=P.INK, edgecolor="white", linewidth=0.2, zorder=3)
    for q, ls in ((q1, "-"), (q2, (0, (3, 2)))):
        ax.plot([-3 * q[0], 3 * q[0]], [-3 * q[1], 3 * q[1]], color=P.INK2, lw=0.7, ls=ls, zorder=2)
    ax.annotate("signal", 2.4 * q1, xytext=(-1, 3), textcoords="offset points", fontsize=7, color=P.INK,
                ha="right", va="bottom")
    ax.annotate("noise", 2.5 * q2, xytext=(4, 0), textcoords="offset points", fontsize=7, color=P.INK,
                ha="left", va="center")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[-2, 0, 2], yticks=[-2, 0, 2])
    ax.set_xlabel("$x_1$", labelpad=1)
    ax.set_ylabel("$x_2$", labelpad=0)
    ax.set_title(rf"${DENSITY}$, $d = 2$, PRM")
    cax = make_axes_locatable(ax).append_axes("right", size="6%", pad=0.06)
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_ticks([c0, 0, 2.5, 5])
    cb.ax.set_yticklabels([f"${c0:.2f}$", "0", "2.5", "5"])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, length=2)


def density_figure(ill: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(2.9, 2.45))
    density_panel(fig, ax, ill)
    P.save(fig, out / "figures", "sim_density")


# ---------------------------------------------------------------- error and runtime figure
def budget_label(mult: int) -> str:
    return rf"MC, $M = {mult}n$"


def quantile_bars(ax, rows, game: str, column: str, monte_carlo: str) -> None:
    """A vertical bar at every point of a panel, between the quantiles C.BAR_QUANTILES of the per-sample values of
    `column`. The bars of the reference nearly coincide with those of SHAPE, since both are computed on the same
    samples, and are drawn as a wider band behind them."""
    ns = list(C.SAMPLE_SIZES)
    thin = dict(elinewidth=0.8, capsize=1.6, capthick=0.6)
    series = [(monte_carlo, float(mult), dict(ecolor=color, zorder=3, **thin))
              for mult, color in zip(C.BUDGETS, P.BUDGET_RAMP)]
    series.append(("reference", None, dict(ecolor=P.GOLD, zorder=4, elinewidth=2.6, capsize=0, alpha=0.55)))
    series.append(("shape", None, dict(ecolor=P.INK, zorder=4.5, **thin)))
    for method, mult, style in series:
        low, high = (np.array([cell(rows, game, n, method, mult)[f"{column}_q{round(100 * q)}"] for n in ns])
                     for q in C.BAR_QUANTILES)
        ax.errorbar(ns, (low + high) / 2, yerr=(high - low) / 2, fmt="none", **style)


def error_panel(ax, rows, game: str) -> None:
    """Median over the samples of the relative RMSE against n: at each budget, the Monte Carlo estimator with the
    smallest median."""
    ns = list(C.SAMPLE_SIZES)
    shape = np.array([cell(rows, game, n, "shape")["rrmse_median"] for n in ns])
    c = np.exp(np.mean(np.log(shape) + 0.5 * np.log(ns)))
    ax.plot(ns, c / np.sqrt(ns), color=P.MUTED, lw=0.8, ls=(0, (4, 3)), label=r"$\propto n^{-1/2}$")
    for mult, color in zip(C.BUDGETS, P.BUDGET_RAMP):
        ax.plot(ns, [cell(rows, game, n, "best_mc", float(mult))["rrmse_median"] for n in ns], color=color,
                marker="s", linestyle="-", label=budget_label(mult))
    ax.plot(ns, shape, **SHAPE_STYLE, label="SHAPE", zorder=5)
    ax.plot(ns, [cell(rows, game, n, "reference")["rrmse_median"] for n in ns], **REFERENCE_STYLE,
            label="High-budget reference", zorder=6)
    quantile_bars(ax, rows, game, "rrmse", "best_mc")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def runtime_panel(ax, rows, game: str) -> None:
    """Wall-clock time against n: at each budget, the fastest of the Monte Carlo estimators."""
    ns = list(C.SAMPLE_SIZES)
    for mult, color in zip(C.BUDGETS, P.BUDGET_RAMP):
        ax.plot(ns, [cell(rows, game, n, "fastest_mc", float(mult))["seconds"] for n in ns], color=color, marker="s",
                linestyle="-", label=budget_label(mult))
    ax.plot(ns, [cell(rows, game, n, "shape")["seconds"] for n in ns], **SHAPE_STYLE, label="SHAPE", zorder=5)
    ax.plot(ns, [cell(rows, game, n, "reference")["seconds"] for n in ns], **REFERENCE_STYLE,
            label="High-budget reference", zorder=6)
    quantile_bars(ax, rows, game, "seconds", "fastest_mc")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))


def error_runtime_figure(rows, out: Path) -> None:
    """One row of four panels: the error for the two games (a, b), on one vertical axis, and the time for the two
    games (c, d), on another."""
    ns = list(C.SAMPLE_SIZES)
    fig, axes = plt.subplots(1, 4, figsize=(P.WIDTH, 2.25), layout="constrained")
    axes[1].sharey(axes[0])
    axes[3].sharey(axes[2])
    for k, (game, name) in enumerate(C.GAME_LABELS.items()):
        error_panel(axes[k], rows, game)
        runtime_panel(axes[2 + k], rows, game)
        axes[k].set_title(f"({'ab'[k]}) {name}: error", fontsize=7.5)
        axes[2 + k].set_title(f"({'cd'[k]}) {name}: time", fontsize=7.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], fontsize=7)
        ax.set_xlabel("sample size $n$", labelpad=1)
    for ax in (axes[1], axes[3]):
        ax.tick_params(labelleft=False)
    times = np.concatenate([line.get_ydata() for ax in axes[2:] for line in ax.lines])
    axes[2].set_ylim(10.0 ** np.floor(np.log10(times.min())), 2.5 * times.max())   # from the decade below SHAPE
    axes[0].set_ylabel("relative RMSE", labelpad=1)
    axes[2].set_ylabel("seconds, one core", labelpad=1)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index("SHAPE"), l.index("High-budget reference"), 0] + list(range(1, 1 + len(C.BUDGETS)))
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside upper center", ncol=4, fontsize=7,
               handlelength=1.6, columnspacing=0.9, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.2)
    P.save(fig, out / "figures", "sim_error_runtime")


# ---------------------------------------------------------------- inference table
def fmt(x: float, digits: int = 3) -> str:
    s = f"{x:.{digits}f}"
    if float(s) == 0:
        s = f"{0:.{digits}f}"
    return f"${s}$" if s.startswith("-") else s


def inference_table(inf, out: Path) -> None:
    games = list(C.GAMES)
    lines = [r"\begin{tabular}{ccccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{PRM} & \multicolumn{4}{c}{Gradient flow} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"$n$ & Bias & SD & Avg.\ SE & CP & Bias & SD & Avg.\ SE & CP \\"]
    for k, (name, _, _) in enumerate(C.FIXED_POINTS):
        row = {(r["game"], r["n"]): r for r in inf if r["point"] == name}
        truth = [next(r["truth"] for r in inf if r["point"] == name and r["game"] == g) for g in games]
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{1}}{{l}}{{$\vz_{k + 1}$}} & "
                     + " & ".join(rf"\multicolumn{{4}}{{c}}{{$\shd^U(\vz_{k + 1})={t:.2f}$}}" for t in truth) + r" \\")
        for n in C.SAMPLE_SIZES:
            cells = [fmt(row[(g, n)][c]) for g in games for c in ("bias", "sd", "avg_se", "coverage")]
            lines.append(f"{int(n)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables" / "sim_inference.tex").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()
    rows = read_csv(args.results / "accuracy_summary.csv")
    with open(args.results / "illustration.json") as f:
        ill = json.load(f)
    density_figure(ill, args.out)
    error_runtime_figure(rows, args.out)
    inference_table(read_csv(args.results / "inference.csv"), args.out)
    print(f"wrote sim_density, sim_error_runtime and sim_inference under {args.out}")


if __name__ == "__main__":
    main()
