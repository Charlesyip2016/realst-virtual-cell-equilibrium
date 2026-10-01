"""One size ladder and one panel-letter rule for every shipped figure.

The delivery gate requires the smallest text to stay >= 4.5 pt once the journal
scales a figure down to a 190 mm column. Figures wider than 190 mm therefore have
to be drawn with proportionally larger text, which is what the uplift does; each
figure declares the width it expects to export at, and save() fails if it comes
out wider than that.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

LETTER_PT = 8.5
TITLE_PT = 7.5
AXIS_PT = 6.5
NOTE_PT = 6.5
TICK_PT = 5.8
LEGEND_PT = 6.5
BASE_PT = 6.5
# Only for a title above a whole multi-panel figure, which has to outrank the panel
# titles beneath it. One shipped figure uses it.
SUPTITLE_PT = 9.5

MAX_WIDTH_MM = 190.0
MIN_EFFECTIVE_PT = 4.7
WIDTH_TOLERANCE_MM = 0.6

LETTER_HANG_PT = 9.0
TITLE_PAD_PT = 3.0
# 2.3 mm above the axes rather than on the title baseline: a panel's top y tick label
# sits at the axes edge, and a letter lifted only to the title's baseline shares a row
# with it, which reads as part of the label. This clears it while staying on the
# "up and left of the title" side the journal asks for.
LETTER_LIFT_PT = 6.5

_RUNGS = {"letter": LETTER_PT, "title": TITLE_PT, "axis": AXIS_PT, "note": NOTE_PT, "tick": TICK_PT,
          "legend": LEGEND_PT, "base": BASE_PT, "suptitle": SUPTITLE_PT}

_uplift = 1.0
_declared_width_mm = MAX_WIDTH_MM
_applied_for: float | None = None


def _require_applied() -> None:
    """Fail loudly if a figure was drawn without going through the ladder.

    A forgotten apply() is invisible: the panel letters would still be drawn, but at
    the previous figure's sizes and against the previous figure's width budget.
    """
    if _applied_for is None:
        raise RuntimeError("call figure_style.apply(width_mm) before drawing a shipped figure")


def size(rung: str) -> float:
    """A ladder rung already scaled for the figure currently being drawn.

    Any fontsize written as a literal would not follow the uplift, so on a wide
    supplementary figure it would silently fall under the 190 mm floor.
    """
    return _RUNGS[rung] * _uplift


def uplift(width_mm: float) -> float:
    """Multiplier that keeps the smallest rung above the floor after a 190 mm downscale.

    Rounded up to two decimals so the guarantee is strict rather than exact-but-
    a-float-short, which is what a bare division gives at the widest figure.
    """
    scale = min(1.0, MAX_WIDTH_MM / float(width_mm))
    needed = MIN_EFFECTIVE_PT / (TICK_PT * scale)
    return max(1.0, math.ceil(needed * 100) / 100)


def scaled_sizes(width_mm: float) -> dict[str, float]:
    factor = uplift(width_mm)
    return {name: round(size * factor, 2) for name, size in _RUNGS.items()}


def apply(width_mm: float) -> dict[str, float]:
    """Set rcParams for a figure that will export about `width_mm` wide, and return the sizes used.

    Every shipped figure must call this first. Titles need no wrapper because
    ``Axes.set_title`` reads ``axes.titlelocation``/``titleweight``/``titlesize``/
    ``titlepad`` itself, so the ladder reaches ``ax.set(..., title=...)`` as well as
    explicit ``set_title`` calls.
    """
    global _uplift, _declared_width_mm, _applied_for
    factor = uplift(width_mm)
    _uplift = factor
    _declared_width_mm = float(width_mm)
    _applied_for = float(width_mm)
    sizes = scaled_sizes(width_mm)
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": sizes["base"],
        "axes.titlesize": sizes["title"],
        "axes.titlelocation": "left",
        "axes.titleweight": "semibold",
        "axes.titlepad": TITLE_PAD_PT * factor,
        "axes.labelsize": sizes["axis"],
        "axes.labelweight": "normal",
        "xtick.labelsize": sizes["tick"],
        "ytick.labelsize": sizes["tick"],
        "legend.fontsize": sizes["legend"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return sizes


def panel(ax, label: str) -> None:
    """Bold lowercase letter outside the panel, hanging left of and above the axes.

    The offset is in points rather than axes fraction, so the letter lands the same
    physical distance from the plot on a tall panel and on a wide one, which is what
    makes the letters line up across a grid of differently shaped panels.
    """
    _require_applied()
    ax.annotate(
        label,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(-LETTER_HANG_PT * _uplift, LETTER_LIFT_PT * _uplift),
        textcoords="offset points",
        fontsize=size("letter"),
        fontweight="bold",
        ha="left",
        va="baseline",
        clip_on=False,
    )
    ax.spines[["top", "right"]].set_visible(False)


def export_width_mm(fig) -> float:
    """Width the saved PDF/PNG will have under bbox_inches="tight".

    ``Figure.get_tightbbox`` already returns inches, so the delivery gate's
    MediaBox width in mm is this number times 25.4 plus the savefig pad that
    bbox_inches="tight" adds on both sides; dividing by dpi instead would
    understate it by two orders of magnitude and silence the floor check.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.get_tightbbox(renderer)
    pad_mm = 2 * float(plt.rcParams["savefig.pad_inches"]) * 25.4
    return float(box.width) * 25.4 + pad_mm


def save(fig, directory: Path | str, stem: str, dpi: int = 600) -> None:
    """Write the PNG and PDF pair, refusing a figure that outgrew its declared width."""
    _require_applied()
    directory = Path(directory)
    width = export_width_mm(fig)
    if width > _declared_width_mm + WIDTH_TOLERANCE_MM:
        raise ValueError(
            f"{stem}: exports at {width:.1f} mm but declared {_declared_width_mm:.1f} mm. "
            "Widen the declaration and call figure_style.apply() again, or the 190 mm text floor is not guaranteed."
        )
    smallest = size("tick") * min(1.0, MAX_WIDTH_MM / width)
    if smallest < MIN_EFFECTIVE_PT:
        raise ValueError(f"{stem}: smallest text would render at {smallest:.2f} pt at 190 mm, below {MIN_EFFECTIVE_PT}")
    directory.mkdir(parents=True, exist_ok=True)
    png = directory / f"{stem}.png"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(png) as im:
        if "A" in im.getbands():
            flat = Image.new("RGB", im.size, "white")
            flat.paste(im, mask=im.getchannel("A"))
            flat.save(png, dpi=(dpi, dpi))
