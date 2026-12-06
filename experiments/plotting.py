"""Figure style shared by the display scripts.

Text is typeset by LaTeX in the font of the paper when a LaTeX installation is found, and by matplotlib's own math
renderer otherwise. Colors: an ordinal blue ramp for the budgets of the Monte Carlo estimators, ink for SHAPE and a
gold ring for the high-budget reference.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDTH = 6.4                                              # text width of the paper, inches
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GOLD = "#2a78d6", "#eb6834", "#eda100"
BUDGET_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # light to dark with the budget
USE_TEX = shutil.which("latex") is not None

plt.rcParams.update({
    "text.usetex": USE_TEX, "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.1, "lines.markersize": 3.5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.5,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def save(fig, out_dir: Path, name: str) -> None:
    """Writes <name>.pdf and a <name>.png preview."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
