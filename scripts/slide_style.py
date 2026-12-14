"""Shared look of the presentation figures: palette, font, sizes and the save helper.

Colours: coral marks a problem or failure, teal a result that holds, amber a partial result.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#123B3A"
TEAL = "#2A9D8F"
CORAL = "#E4572E"
AMBER = "#E9A23B"
LIGHT = "#D9E2E1"
MID = "#8A9799"

FULL = (11, 5.2)
HALF = (5.6, 5.2)

# Verdict colours of stage 05; not computable cells are white with a hatch.
VERDICT = {"distinguishable": TEAL, "not_distinguishable": AMBER, "constrained": LIGHT, "not_computable": "white"}
VERDICT_LABEL = {"distinguishable": "distinguishable", "not_distinguishable": "not distinguishable",
                 "constrained": "constrained", "not_computable": "not computable"}

# Node classes of the contact networks (decorative, not a verdict).
CLASS = [INK, TEAL, MID, AMBER, CORAL]


def setup():
    """Set the matplotlib defaults: Liberation Sans (Helvetica-like), 14 pt labels, 12 pt ticks,
    no top or right spines, white background."""
    plt.rcParams.update({
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans",
        "mathtext.sf": "Liberation Sans",
        "mathtext.tt": "Liberation Sans",
        "mathtext.default": "it",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": False,
        "grid.color": LIGHT,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def hgrid(ax):
    """Light horizontal grid behind the data."""
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def save(fig, out, name):
    """Write <name>.png at 300 dpi and <name>.pdf into out."""
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
