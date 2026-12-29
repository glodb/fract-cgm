"""Shared matplotlib style for the paper figures (matplotlib only, no image tools). Palette: reference categorical palette of the dataviz skill, light surface,
slots validated with scripts/validate_palette.js (slots 1-3 pass all-pairs CVD and normal-vision checks; orange and aqua are below 3:1 on white, so every
series is also marked by shape and direct label). Text always wears the ink colours, never the series colour."""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA, MAGENTA = "#257de0", "#f47230", "#00b894", "#ee7fac"
NEUTRALS = ["#4d4d4d", "#808080", "#a6a6a6", "#bfbfbf"]          # baselines: recede behind the two highlighted methods
W_FULL, W_COL = 7.2, 3.5                                            # inches (about 183 mm and 89 mm)
VIOLET, GREEN = "#6a4ce2", "#008a17"                                # simulator controllers (PID, basal-bolus); validated pair, distinct from blue/orange


def apply(col: bool = False) -> None:
    """col=True: single-column sizes (3.5 in wide, fonts 6.5-7.5 pt so that nothing is below 6 pt when printed at 8.5-9 cm)."""
    f = (7.0, 7.8, 7.0, 6.5, 6.5, 6.5) if col else (8.5, 9.5, 8.5, 8.0, 8.0, 8.0)
    mpl.rcParams.update({
        "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": f[0], "axes.titlesize": f[1], "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": f[2], "xtick.labelsize": f[3], "ytick.labelsize": f[4], "legend.fontsize": f[5], "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "lines.linewidth": 1.3 if col else 1.6, "lines.markersize": 5.5 if col else 6.5, "savefig.dpi": 300, "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 130, "axes.unicode_minus": True})


def panel_label(ax, text: str) -> None:
    ax.text(-0.02, 1.07, text, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="right", color=INK)


def min_font(fig) -> float:
    from matplotlib.text import Text
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return min(sizes) if sizes else float("nan")


def save(fig, stem: str) -> float:
    mf = min_font(fig)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return mf
