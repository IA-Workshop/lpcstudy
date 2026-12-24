"""Draw the four figures of a report."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from lpcstudy.config import StudyConfig
from lpcstudy.report.captions import caption_figure

matplotlib.use("Agg")

# Line colors of the figure series, in plot order (hex RGB).
SERIES = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
]
# Colors of the main text, the secondary text and the grid (hex RGB).
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Allocation rules in the Kaplan-Meier figure, in legend order.
PLOTTED_RULES = ["A0", "A1", "A2", "A3", "A4", "A5", "A*"]


def _style(ax: plt.Axes) -> None:
    """Give an axes the study style: a light grid, gray spines and ticks."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _new_figure(count: int) -> tuple[plt.Figure, list[plt.Axes]]:
    """Return a figure with ``count`` axes side by side, one for each system."""
    fig, axes = plt.subplots(
        1, count, figsize=(4.2 * count, 3.4), squeeze=False
    )
    return fig, list(axes[0])


def _save_figure(
    fig: plt.Figure, name: str, config: StudyConfig, out_dir: Path
) -> Path:
    """Caption, save and close a figure, and return the path of the file.

    The function first applies the tight layout. The resolution is 150 dpi.
    """
    fig.tight_layout()
    caption_figure(fig, name, config)
    path = out_dir / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _weight_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the median and quartiles of the oracle weight."""
    lt = config.steps_per_lyapunov
    prof = result["weight_profile"]
    h = np.array(prof["horizons"]) / lt
    ax.fill_between(
        h,
        prof["q25"],
        prof["q75"],
        color=SERIES[0],
        alpha=0.18,
        linewidth=0,
    )
    ax.plot(h, prof["median"], color=SERIES[0], linewidth=2)
    ax.axvline(1.0, color=INK_2, linewidth=1, linestyle=":")
    ax.set(
        xlabel="Horizon (Lyapunov times)",
        ylabel="Oracle weight on CP, w*",
        title=f"{system}: median and IQR of w*(s, H)",
        ylim=(0, 1),
    )


def _survival_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the Kaplan-Meier curves of the plotted rules."""
    lt = config.steps_per_lyapunov
    curves = result["km_curves"]
    for color, rule in zip(SERIES, PLOTTED_RULES):
        if rule in curves:
            ax.step(
                np.arange(1, len(curves[rule]) + 1) / lt,
                curves[rule],
                where="post",
                color=color,
                linewidth=1.6,
                label=rule,
            )
    ax.set(
        xlabel="Horizon (Lyapunov times)",
        ylabel="Pr(T > H)",
        title=f"{system}: realized horizons, theta={config.primary_threshold:g}",
    )
    ax.legend(frameon=False, fontsize=7, ncol=2, labelcolor=INK_2)


def _regret_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the regret against the number of regimes."""
    curve = result["regime_curve"]["regret_ratio_by_K"]
    ks = np.array(sorted(map(int, curve)))
    ax.semilogx(
        ks,
        [100 * curve[str(k)] for k in ks],
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=5,
    )
    ax.axhline(5.0, color=INK_2, linewidth=1, linestyle=":")
    ax.set_xticks(ks)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set(
        xlabel="Number of regimes K",
        ylabel="Regret (% of best-single MSE)",
        title=f"{system}: abstraction regret (dotted: 5% criterion)",
    )


def _library_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the weight against the library size per noise level."""
    lib = result["H2b"]["library_curves"]
    for color, (rho, curve) in zip(SERIES, lib.items()):
        sizes = np.array([int(n) for n in curve])
        ax.semilogx(
            sizes,
            [v["median"] for v in curve.values()],
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            label=f"rho = {float(rho) * 100:g}% sigma_x",
        )
    ax.set(
        xlabel="Library size n_lib",
        ylabel="Median w*(H_ref)",
        ylim=(0, 1),
        title=f"{system}: weight vs library size",
    )
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_2)


_FIGURES: dict[str, Callable[..., None]] = {
    "separation_weight_vs_horizon.png": _weight_panel,
    "kaplan_meier_by_rule.png": _survival_panel,
    "regret_vs_regimes.png": _regret_panel,
    "knob_response_library.png": _library_panel,
}
"""The panel function of each standard figure, by file name."""


def make_figures(
    results: dict, config: StudyConfig, out_dir: Path
) -> list[Path]:
    """Write the four standard figures (PNG), one panel for each system.

    The figures show the oracle weight against the horizon, the
    Kaplan-Meier curves of each allocation rule, the regret against the
    number K of regimes, and the weight against the library size. Each PNG
    has its caption from ``captions.FIGURE_CAPTIONS``.

    Parameters
    ----------
    results : dict
        Study results.
    config : StudyConfig
        Configuration.
    out_dir : Path
        Directory of the figures.

    Returns
    -------
    list[Path]
        The files that the function wrote.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    systems = [s for s in config.core_systems if s in results["systems"]]
    written = []
    for name, draw_panel in _FIGURES.items():
        fig, axes = _new_figure(len(systems))
        for ax, system in zip(axes, systems):
            draw_panel(ax, system, results["systems"][system], config)
            _style(ax)
        written.append(_save_figure(fig, name, config, out_dir))
    return written
