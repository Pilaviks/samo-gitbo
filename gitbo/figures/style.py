"""Shared figure style: one fixed colour and line style per method, never reassigned.

Colours are the validated reference categorical palette, light mode, in fixed slot order
(dataviz skill; adjacent-pair CVD dE >= 9.1, normal-vision dE >= 19.6). Three slots sit below 3:1
contrast on white, so every method also gets its own line style, a legend and a direct label,
and every figure writes its plotted numbers to a CSV next to it (the table view).
A method keeps its colour whether or not the others are present.

The ablations and variant of SAMO-GIT-BO (AB1, AB2, V1) are shades of its blue, each with its own
line style, so they read as variants of the method rather than as further baselines.

The candidate-scale variants ``<method>-s1`` (s = 1.0, Amendment 7) keep their base method's colour
and share one dash-dot-dot line style, labelled "(s = 1)".
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "figures"

# slot order: blue, orange, aqua, yellow, magenta
METHODS = {
    "samo-gitbo":       dict(label="SAMO-GIT-BO (ours)", color="#2a78d6", ls="-"),
    "gitbo-scalarized": dict(label="GIT-BO-scalarized", color="#eb6834", ls=(0, (6, 2))),
    "qnehvi":           dict(label="qNEHVI", color="#1baf7a", ls=(0, (3, 1.5))),
    "qparego":          dict(label="qParEGO", color="#eda100", ls=(0, (1, 1.5))),
    "sobol":            dict(label="Sobol", color="#e87ba4", ls=(0, (5, 1.5, 1, 1.5))),
    # SAMO-GIT-BO ablations and variant: shades of its blue, distinct line styles
    "samo-gitbo-ab1-gp":       dict(label="AB1: GP surrogate", color="#123f75", ls=(0, (4, 1.5))),
    "samo-gitbo-ab2-nofilter": dict(label="AB2: filter off", color="#7fb3ec", ls=(0, (1, 1))),
    "samo-gitbo-v1-perobj":    dict(label="V1: per-objective subspace", color="#4f6f96", ls=(0, (8, 2, 1, 2))),
}
_GITBO_FAMILY = ("samo-gitbo", "gitbo-scalarized", "samo-gitbo-ab1-gp", "samo-gitbo-ab2-nofilter",
                 "samo-gitbo-v1-perobj")
METHODS |= {f"{m}-s1": dict(METHODS[m], label=f"{METHODS[m]['label']} (s = 1)", ls=(0, (6, 1.5, 1, 1.5, 1, 1.5)))
            for m in _GITBO_FAMILY}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def setup() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
        "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def ordered(methods) -> list[str]:
    """Methods present, in the fixed order (so legends never reshuffle)."""
    return [m for m in METHODS if m in set(methods)]


def save(fig, name: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"{name}.pdf", OUT / f"{name}.png"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def direct_labels(ax, ends: dict[str, float], min_gap: float = 0.07) -> None:
    """Label each line at its right end, in text ink with a colour swatch line beside it,
    nudging labels apart (``min_gap`` as a fraction of the y-range) so none collide."""
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    items = sorted(ends.items(), key=lambda kv: kv[1])
    ys = []
    for _, y in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    shift = max(0.0, ys[-1] - (hi - gap / 2)) if ys else 0.0
    x = ax.get_xlim()[1]
    for (m, y_true), y in zip(items, ys):
        y -= shift
        st = METHODS[m]
        ax.annotate("", xy=(x, y_true), xytext=(x * 1.015, y), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.8))
        ax.text(x * 1.02, y, st["label"], va="center", ha="left", fontsize=7, color=INK, clip_on=False)
