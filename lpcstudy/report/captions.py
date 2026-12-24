"""Write the captions of the figures."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass

from lpcstudy.config import StudyConfig
from lpcstudy.report.interval_labels import level_text

# Figure captions.


@dataclass(frozen=True)
class FigureCaption:
    """Hold the caption of one figure file.

    Attributes
    ----------
    text : str
        What the figure plots, and what each band is.
    interval_level : float or None
        Level of a confidence interval in the figure (dimensionless), or None
        if the figure has no interval. No current figure has one, and each
        caption says so.
    """

    text: str
    interval_level: float | None = None


# One caption for each file that ``figures.make_figures`` writes, by file
# name.
FIGURE_CAPTIONS: dict[str, FigureCaption] = {
    "separation_weight_vs_horizon.png": FigureCaption(
        "Median of the oracle weight w* on CP against the horizon, per system; "
        "the shaded band is the inter-quartile range of w* across test states, "
        "not a confidence interval. The dotted line is 1 Lyapunov time (30 "
        "steps). No confidence interval is shown."
    ),
    "kaplan_meier_by_rule.png": FigureCaption(
        "Kaplan–Meier curves of Pr(T > H), the realized horizon at the primary "
        "tolerance, for each allocation rule A0 to A5 and A*, per system. "
        "Point curves only; no interval is shown."
    ),
    "regret_vs_regimes.png": FigureCaption(
        "Abstraction regret (percent of the best-single MSE) against the "
        "number of regimes K, per system; the dotted line is the 5% criterion. "
        "Point values only; no interval is shown."
    ),
    "knob_response_library.png": FigureCaption(
        "Median oracle weight w* at the reference horizon against the library "
        "size n_lib, one curve per noise level ρ (percent of σ_x), per system. "
        "Medians only; the stored intervals of the medians are in results.json "
        "and are not drawn. No interval is shown."
    ),
}


def figure_caption(
    name: str,
    config: StudyConfig,
    captions: dict[str, FigureCaption] | None = None,
) -> str:
    """Return the caption text of a figure file.

    If the figure has an interval, the caption also tells how it was made.

    Parameters
    ----------
    name : str
        File name, a key of ``captions``.
    config : StudyConfig
        Source of the bootstrap settings of an interval in the figure.
    captions : dict[str, FigureCaption], optional
        Caption table. The default is ``FIGURE_CAPTIONS``. A test gives a
        synthetic table.

    Raises
    ------
    KeyError
        If the file has no caption. Each figure file must have one.
    """
    entry = (FIGURE_CAPTIONS if captions is None else captions)[name]
    if entry.interval_level is None:
        return entry.text
    return (
        f"{entry.text} Intervals: moving-block bootstrap, blocks of "
        f"{config.bootstrap_block} consecutive test states in time order, B = "
        f"{config.bootstrap_resamples}, level "
        f"{level_text(entry.interval_level)}."
    )


def figure_caption_lines(config: StudyConfig) -> list[str]:
    """Return the ``## Figures`` section of RESULTS.md.

    The section has one caption for each file that ``make_figures`` writes.
    """
    lines = [
        "## Figures",
        "",
        "Written to `figures/` next to this file; each PNG carries the same "
        "caption.",
        "",
    ]
    lines += [
        f"- `{name}`: {figure_caption(name, config)}"
        for name in FIGURE_CAPTIONS
    ]
    return lines


def caption_figure(
    fig,
    name: str,
    config: StudyConfig,
    captions: dict[str, FigureCaption] | None = None,
) -> None:
    """Write the caption of ``name`` at the bottom of ``fig``.

    The figure becomes taller by the height of the wrapped caption. The
    layout is then done again with a strip kept free for the caption, so the
    caption does not overlap an axis. Call this function after
    ``fig.tight_layout()`` and before ``fig.savefig``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to caption. The function changes it in place.
    name : str
        File name of the saved figure, a key of ``captions``.
    config : StudyConfig
        Configuration, for a caption that names an interval.
    captions : dict[str, FigureCaption], optional
        Caption table. The default is ``FIGURE_CAPTIONS``.
    """
    # Font size of the caption (points).
    size = 6.5
    # Characters per line: 72 points per inch, and a mean character width of
    # about 0.55 of the font size. The line height is 1.4 times the font
    # size, plus a margin of 0.12 inch.
    width, height = fig.get_size_inches()
    per_line = max(20, int(width * 72 / (0.55 * size)))
    wrapped = textwrap.fill(
        figure_caption(name, config, captions), width=per_line
    )
    extra = (wrapped.count("\n") + 1) * size * 1.4 / 72 + 0.12
    fig.set_size_inches(width, height + extra)
    fig.tight_layout(rect=(0, extra / (height + extra), 1, 1))
    fig.text(
        0.01,
        0.01,
        wrapped,
        ha="left",
        va="bottom",
        fontsize=size,
        color="#52514e",
    )
