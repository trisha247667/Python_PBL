"""One consistent, colour-blind-safe look for every figure in the project."""
import matplotlib.pyplot as plt

COLORS = {
    "surface": "#ffffff",
    "text1": "#191919",
    "text2": "#666666",
    "grid": "#e6e6e6",
    # categorical series, always used in this order (checked for colour-blind separation)
    "series1": "#257de0",   # blue
    "series2": "#f47230",   # orange
    "series3": "#00b894",   # aqua
    "series4": "#f2a600",   # yellow
    # two poles for "points towards ham" vs "points towards spam"
    "ham": "#257de0",
    "spam": "#ec4647",
}
SERIES = [COLORS["series1"], COLORS["series2"], COLORS["series3"], COLORS["series4"]]


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": COLORS["surface"],
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text2"],
        "axes.titlecolor": COLORS["text1"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": COLORS["text2"],
        "ytick.color": COLORS["text2"],
        "text.color": COLORS["text1"],
        "font.size": 9,
        "lines.linewidth": 2,
        "legend.frameon": False,
    })
