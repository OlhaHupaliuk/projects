"""Спільний стиль графіків: сталі кольори для типів квартир і стримана сітка."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOM_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
ROOM_LABELS = {1: "1-кімнатні", 2: "2-кімнатні", 3: "3-кімнатні"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ACCENT = "#2a78d6"
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.7, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "legend.frameon": False, "legend.labelcolor": INK2, "lines.linewidth": 2,
        "figure.dpi": 100, "savefig.dpi": 180, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def thousands(value, _pos=None):
    return f"{value / 1000:.0f}"
