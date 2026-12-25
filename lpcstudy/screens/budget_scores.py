"""Score the predicted error budget against the measured errors."""

from __future__ import annotations

import numpy as np

from lpc.alignment.shares import explained_share
from lpcstudy.screens.rules import CLEAR_RATIO, blame_rule, size_rule
from lpcstudy.screens.tables import usable_states


def score_exact(values: dict[str, np.ndarray]) -> dict:
    """Score the start size alone, for the exact equations.

    ``values`` holds the arrays of ``screen_budget`` at one horizon.
    """
    start, error = values["start"], values["error_exact"]
    keep = usable_states([start, error])
    share = explained_share(np.log(start[keep]), np.log(error[keep]))
    return {"dropped": int(np.sum(~keep)), "shares": {"start": share}}


def score_case(values: dict[str, np.ndarray], case: str) -> dict:
    """Score the budget for one case of wrong equations.

    ``values`` holds the arrays of ``screen_budget`` at one horizon.
    """
    names = ("start", f"model_{case}", f"error_{case}", f"bias_{case}")
    columns = [values[k] for k in (*names, "error_exact")]
    keep = usable_states(columns)
    start, model, error, bias, noise_only = (c[keep] for c in columns)
    both = np.hypot(start, model)
    target = np.log(error)
    shares = {
        name: explained_share(np.log(size), target)
        for name, size in (("start", start), ("model", model), ("both", both))
    }
    blame = read_blame((noise_only, bias), (start, model))
    return {
        "dropped": int(np.sum(~keep)),
        "shares": shares,
        "median_ratio": float(np.median(both / error)),
        "blame": blame,
        "visible_median": float(np.median(values[f"visible_{case}"][keep])),
        "size_passed": size_rule(shares),
        "blame_passed": blame_rule(blame),
    }


def read_blame(
    measured: tuple[np.ndarray, np.ndarray],
    predicted: tuple[np.ndarray, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compare the blame of the geometry with the measured cause.

    Parameters
    ----------
    measured, predicted : tuple of np.ndarray
        The start part and the model part of each state, all positive.

    Returns
    -------
    dict
        For ``start`` and ``model``: the number of clear states of that cause
        and the share that the geometry blames correctly (NaN if none).
    """
    start, model = measured
    blames_model = predicted[1] > predicted[0]
    out = {}
    for name, clear, right in (
        ("start", start >= CLEAR_RATIO * model, ~blames_model),
        ("model", model >= CLEAR_RATIO * start, blames_model),
    ):
        count = int(clear.sum())
        share = float(right[clear].mean()) if count else float("nan")
        out[name] = {"clear": count, "right": share}
    return out


def mimic_share(target: np.ndarray, basis: np.ndarray) -> float:
    """Return the part of ``target`` that the columns of ``basis`` reproduce.

    Parameters
    ----------
    target : np.ndarray
        Model part of the wrong term in units of the start size, ``(n,)``.
    basis : np.ndarray
        The same for each parameter, ``(n, p)``.

    Returns
    -------
    float
        One minus the squared residual of the least-squares fit, over the
        squared target. There is no constant in the fit.
    """
    residual = target - basis @ np.linalg.lstsq(basis, target)[0]
    return float(1.0 - np.sum(residual**2) / np.sum(target**2))
