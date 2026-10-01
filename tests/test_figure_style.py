"""Tests for the shared figure style: the size ladder, the width uplift and panel letters.

These exist because the shipped figures used four different panel-letter conventions
across two generators, and because a journal-bound figure is downscaled to 190 mm,
which silently drags small text below the floor the delivery gate enforces.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import figure_style  # noqa: E402


def test_ladder_is_strictly_ordered():
    order = [figure_style.LETTER_PT, figure_style.TITLE_PT, figure_style.AXIS_PT, figure_style.TICK_PT]
    assert order == sorted(order, reverse=True), "letter > title > axis > tick"
    assert figure_style.LETTER_PT - figure_style.TITLE_PT >= 0.5, "title and axis labels must not read as one size"


def test_uplift_is_identity_for_column_widths():
    assert figure_style.uplift(181.7) == 1.0
    assert figure_style.uplift(190.0) == 1.0
    assert figure_style.uplift(193.1) == 1.0


def test_uplift_keeps_the_smallest_rung_above_the_floor_after_downscaling():
    for width in (211.2, 221.6, 240.8, 268.3, 280.4):
        scale = 190.0 / width
        effective = figure_style.TICK_PT * figure_style.uplift(width) * scale
        assert effective >= figure_style.MIN_EFFECTIVE_PT, f"{width} mm renders ticks at {effective:.2f} pt"


def test_uplift_scales_every_rung_by_the_same_factor():
    factor = figure_style.uplift(280.4)
    assert factor > 1.0
    assert figure_style.scaled_sizes(280.4)["letter"] == round(figure_style.LETTER_PT * factor, 2)


def test_apply_reaches_rc_params():
    figure_style.apply(190.0)
    assert "Arial" in plt.rcParams["font.family"]
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["xtick.labelsize"] == figure_style.TICK_PT
    assert plt.rcParams["axes.titlesize"] == figure_style.TITLE_PT
    assert plt.rcParams["axes.titlelocation"] == "left"


def test_panel_letter_sits_outside_the_axes_in_physical_units():
    """An axes-fraction offset moves with the panel's aspect ratio; a point offset does not."""
    figure_style.apply(190.0)
    fig, (tall, wide) = plt.subplots(1, 2, figsize=(6.0, 4.0), gridspec_kw={"width_ratios": [1, 3]})
    figure_style.panel(tall, "a")
    figure_style.panel(wide, "b")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, want in ((tall, "a"), (wide, "b")):
        text = next(t for t in ax.texts if t.get_text() == want)
        box = text.get_window_extent(renderer)
        axes_box = ax.get_window_extent()
        assert box.y0 >= axes_box.y1 - 1e-6, "letter must sit above the plot area, not inside it"
        assert box.x1 <= axes_box.x0 + 1e-6, "letter must hang left of the axes"
    plt.close(fig)


def test_panel_letter_offset_is_identical_across_panel_shapes():
    figure_style.apply(190.0)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 4.0), gridspec_kw={"width_ratios": [1, 3]})
    for ax, letter in zip(axes, "ab"):
        figure_style.panel(ax, letter)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    deltas = []
    for ax, letter in zip(axes, "ab"):
        text = next(t for t in ax.texts if t.get_text() == letter)
        box = text.get_window_extent(renderer)
        axes_box = ax.get_window_extent()
        deltas.append((round(box.x0 - axes_box.x0, 2), round(box.y0 - axes_box.y1, 2)))
    plt.close(fig)
    assert deltas[0] == deltas[1], f"letter offset drifted with panel shape: {deltas}"
