"""Shared look of the paper figures (ACM sigconf double column).

Import before creating figures: sets matplotlib's rcParams.  Sizes in inches at the
printed size.  COLUMN_WIDTH / TEXT_WIDTH, PROTOCOL (colour, marker per family),
line_style(), boxed_legend(), save() (PDF with embedded fonts + PNG preview).
Palette validated for colour-vision deficiency; every family also has its own marker.
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUMN_WIDTH = 3.33   # in (241 pt)
TEXT_WIDTH = 7.0      # in (506 pt)

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
RANGE = "#c3c2b7"     # thin connectors behind dots

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#3b3a37"
PROTOCOL = {          # family folder -> (colour, marker)
    "surface_code_memory": (BLUE, "o"),
    "color_code_memory": (ORANGE, "^"),
    "bb_code_memory": (AQUA, "s"),
    "magic_state_cultivation": (GREY, "D"),
}
# ordinal ramps (light -> dark)
BLUE_RAMP3 = ["#86b6ef", "#2a78d6", "#104281"]
GREY_RAMP3 = ["#a3a29c", "#62615c", "#0b0b0b"]
# over-grow budgets eta in one panel (purple to gold, no blue / aqua); the darkest
# pair is weak under CVD, so always pair with ETA_MARKERS
ETA_COLORS = ["#0d0887", "#6a00a8", "#b12a90", "#e16462", "#f0a020"]
ETA_MARKERS = ["s", "^", "D", "v", "p"]
REFERENCE_GREY = "#77766f"   # a reference curve (e.g. the gap alone) beside ETA_COLORS

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Linux Libertine O"],
    "mathtext.fontset": "custom", "mathtext.rm": "Linux Libertine O",
    "mathtext.it": "Linux Libertine O:italic", "mathtext.bf": "Linux Libertine O:bold",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.edgecolor": INK_SECONDARY, "axes.labelcolor": INK,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "lines.linewidth": 1.1, "lines.markersize": 3.6,
})


def line_style(family: str, dashed: str | None = None, filled: bool = True,
               scale: float = 1.0) -> dict:
    """Keyword arguments for ax.plot of one circuit: the family's colour and marker,
    `dashed` = None (solid) | "--" | ":", hollow markers when not `filled`."""
    col, marker = PROTOCOL[family]
    return dict(color=col, marker=marker, ls=dashed or "-", mfc=col if filled else "white",
                mec=col, mew=0.8 * scale, lw=1.1 * scale, ms=3.6 * scale)


def boxed_legend(target, *args, **kw):
    """ax.legend / fig.legend with the paper's frame (thin, square, opaque)."""
    kw.setdefault("frameon", True)
    kw.setdefault("framealpha", 1)
    kw.setdefault("edgecolor", INK_SECONDARY)
    kw.setdefault("fancybox", False)
    leg = target.legend(*args, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def save(fig, path: pathlib.Path, png_dpi: int = 300) -> pathlib.Path:
    """Write <path>.pdf (for the paper) and <path>.png (preview, `png_dpi`); returns the PDF."""
    path = pathlib.Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=png_dpi)
    plt.close(fig)
    return path
