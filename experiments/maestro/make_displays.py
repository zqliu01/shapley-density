"""Figure and table of the MAESTRO application, from the tables written by analyze.py.

  output/figures/maestro_values.pdf      relative values of the six composer groups for each held-out set, with 95%
                                         confidence intervals (one cell at a time, not adjusted for multiplicity);
  output/tables/maestro_similarity.tex   Jensen-Shannon divergence between the event frequencies of each group and
                                         of each held-out set, with its rank correlation with the relative values.

Usage, from the repository root:
    python -m experiments.maestro.make_displays
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from matplotlib.lines import Line2D

from .. import plotting as P
from ..plotting import plt
from .common import ROOT

RESULTS_DIR = ROOT / "results" / "maestro"
OUTPUT_DIR = ROOT / "output"


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def values_figure(rows: list[dict], out: Path) -> None:
    heldout = list(dict.fromkeys(r["heldout"] for r in rows))
    groups = list(dict.fromkeys(r["group"] for r in rows))
    fig, axes = plt.subplots(1, len(heldout), figsize=(P.WIDTH, 0.55 + 0.27 * len(groups)), sharey=True)
    for k, (ax, u) in enumerate(zip(axes, heldout)):
        for y, g in enumerate(groups):
            r = next(r for r in rows if r["heldout"] == u and r["group"] == g)
            own = r["own_composer"] == "1"
            color = P.ORANGE if own else P.BLUE
            x = float(r["relative_value"])
            ax.plot([float(r["ci_low"]), float(r["ci_high"])], [y, y], color=color, lw=2.4,
                    solid_capstyle="round", zorder=3)
            ax.plot(x, y, marker="D" if own else "o", ms=4.6 if own else 4.2, color=color, mec="white", mew=0.8,
                    lw=0, zorder=4)
        ax.axvline(1.0, color=P.MUTED, lw=0.7, ls=(0, (3, 2.5)), zorder=1)
        ax.set_title(f"Held-out {u}")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_yticks(range(len(groups)))
        ax.tick_params(axis="y", length=0)
        if k == 0:
            n_of = {r["group"]: r["excerpts"] for r in rows}
            ax.set_yticklabels([f"{g} ({n_of[g]})" for g in groups])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    handles = [Line2D([], [], color=P.BLUE, marker="o", ms=4.2, lw=0, mec="white", label="composer group"),
               Line2D([], [], color=P.ORANGE, marker="D", ms=4.6, lw=0, mec="white", label="own composer"),
               Line2D([], [], color=P.INK2, lw=2.4,
                      label=r"95\% confidence interval" if P.USE_TEX else "95% confidence interval")]
    fig.tight_layout(w_pad=1.2, rect=(0, 0.15, 1, 1))
    fig.supxlabel("relative value", fontsize=8.5, y=0.10)
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    P.save(fig, out / "figures", "maestro_values")


def similarity_table(sim: list[dict], out: Path) -> None:
    cols = [c for c in sim[0] if c.startswith("jsd_")]
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             rf" & \multicolumn{{{len(cols)}}}{{c}}{{Held-out set}} \\ \cmidrule(lr){{2-{len(cols) + 1}}}",
             "Group & " + " & ".join(c[len("jsd_"):] for c in cols) + r" \\", r"\midrule"]
    for r in sim:
        if r["group"] == "spearman_with_relative_value":
            lines += [r"\midrule",
                      "Spearman correlation & " + " & ".join(f"${float(r[c]):.2f}$" for c in cols) + r" \\"]
        else:
            lines.append(f"{r['group']} & " + " & ".join(f"${1000 * float(r[c]):.1f}$" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables" / "maestro_similarity.tex").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()
    values_figure(read_csv(args.results / "relative_values.csv"), args.out)
    similarity_table(read_csv(args.results / "similarity.csv"), args.out)
    print(f"wrote maestro_values and maestro_similarity under {args.out}")


if __name__ == "__main__":
    main()
