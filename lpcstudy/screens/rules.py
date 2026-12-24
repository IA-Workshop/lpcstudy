"""Read a screen with rules that were fixed before the run."""

from __future__ import annotations

SHARE_BAR: float = 0.05
"""Smallest share of the variance for which a condition counts as useful.

The exploratory test of 2026-12-24 fixed this value and the R^2 rule of
``alignment_rule`` before its runs."""


def alignment_rule(cell: dict) -> bool:
    """Apply the fixed rule for one system and seed at one Lyapunov time.

    Alignment is useful if it raises the R^2 with no fitted coefficient for
    both forecasters, and if its Shapley share of the variation of the log
    error of PLP is at least ``SHARE_BAR``.
    """
    return bool(
        cell["physics"]["with_alignment"] > cell["physics"]["without"]
        and cell["analog"]["with_alignment"] > cell["analog"]["without"]
        and cell["physics"]["shares"]["alignment"] >= SHARE_BAR
    )


def gain_rule(cell: dict) -> bool:
    """Apply the fixed rule for the gain at the horizon.

    The study describes growth by one number for each state: the mean rate
    ``L`` over one Lyapunov time. The gain that it implies at ``H`` steps is
    ``exp(L H)``. The gain at the horizon ``g_H`` is useful if it gives a
    higher R^2 than ``exp(L H)`` for both forecasters, with no fitted
    coefficient, and if its Shapley share of the variation of the log error
    of PLP is at least ``SHARE_BAR``.
    """
    return bool(
        cell["physics"]["without"] > cell["physics"]["with_rate"]
        and cell["analog"]["without"] > cell["analog"]["with_rate"]
        and cell["physics"]["shares"]["gain"] >= SHARE_BAR
    )


def curvature_rule(cell: dict) -> bool:
    """Apply the fixed rule for the curvature.

    The curvature ``c`` is the second-order part of the PLP error over the
    first-order part. The two parts add in squares, so the predicted error
    grows by ``sqrt(1 + c^2)``. The curvature is useful if this factor raises
    the R^2 of PLP over the prediction with alignment, and if its Shapley
    share is at least ``SHARE_BAR``. The rule does not use CP, because ``c``
    is computed at the error size of PLP.
    """
    return bool(
        cell["physics"]["with_curvature"] > cell["physics"]["with_alignment"]
        and cell["physics"]["shares"]["curvature"] >= SHARE_BAR
    )
