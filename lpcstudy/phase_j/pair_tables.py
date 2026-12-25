"""Make the tables of the condition pairs (experiment B)."""

from __future__ import annotations

import numpy as np

from lpcstudy.acceptance import SECONDARY_LEVEL
from lpcstudy.phase_j.estimates import (
    add_holm,
    difference_row,
    masked_mean,
    ratio_row,
)
from lpcstudy.phase_j.jobs import PairPart
from lpcstudy.phase_j.learner import FitResult, PAIRS, state_loss
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS

NO_GAIN: str = "no interaction gain; the pair model fits worse"
"""Reading of a B row with an upper bound below 0 (math spec, addendum
R1).
"""
PRIMARY_PAIRS: tuple[str, str] = ("RI", "OI")
"""Pairs named primary in advance: R x I and O x I (phase J plan,
section 3.4).
"""


def interaction_record(
    part: PairPart, fits: dict[str, FitResult], index: np.ndarray
) -> dict:
    """Return the B results of one part of the allocation.

    ``fits`` holds the variants of ``jobs.pair_jobs``. A part with a failed
    fit reads "undetermined", with the reason "single-class training set".
    """
    if any(fit.failed for fit in fits.values()):
        return {
            "reading": "undetermined",
            "reason": "single-class training set",
        }
    losses = {
        name: state_loss(part.job.loss, fit.pred, part.aux)
        for name, fit in fits.items()
    }
    record = pair_rows(losses, index, mask=part.mask)
    record["scale"] = part.scale
    record["settings"] = {name: fit.setting for name, fit in fits.items()}
    if "full" in fits:
        record["friedman_h2_full"] = fits["full"].h2
    return record


def pair_rows(
    losses: dict[str, np.ndarray],
    index: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Return the statistics of B from the test losses of each state.

    ``losses`` has ``add``, the six pairs and, optionally, ``full``. For each
    pair, ``Delta = L(add) - L(pair)`` has its interval at ``1 - 0.05/6`` and
    its bootstrap p-value, with Holm over the six pairs. The loss ratio
    ``L(add) / L(pair)`` is read by the 1.05 table at the same level (math
    spec, section M-3). ``ceiling`` is ``L(add) - L(full)``, if ``full`` is
    given.
    """
    level = 1.0 - 0.05 / len(PAIRS)
    additive = losses["add"]
    rows = {}
    for name in (CONDITIONS[j] + CONDITIONS[k] for j, k in PAIRS):
        rows[name] = {
            **difference_row(additive, losses[name], index, level, mask=mask),
            "loss_ratio": ratio_row(
                additive, losses[name], index, level, mask=mask
            ),
            "primary": name in PRIMARY_PAIRS,
        }
    add_holm(rows)
    for row in rows.values():
        _add_pair_reading(row)
    out = {"pairs": rows, "level": level}
    if "full" in losses:
        out["ceiling"] = difference_row(
            additive, losses["full"], index, SECONDARY_LEVEL, mask=mask
        )
    out["loss_add"] = masked_mean(additive, mask)
    return out


def _add_pair_reading(row: dict) -> None:
    """Add the reading of one pair to its row, in place (addendum R1).

    * "interaction gain detected", if the Holm p-value is at most 0.05.
    * ``NO_GAIN``, if the upper bound of ``Delta`` is below 0. The overfit of
      the pair model is larger than any gain. This is not a negative
      interaction. A loss-ratio reading "lowers" gets the same words.
    * "no interaction gain detected", in all other cases.
    """
    upper = row["ci"][1]
    if row["detected"]:
        row["reading"] = "interaction gain detected"
    elif upper is not None and upper < 0.0:
        row["reading"] = NO_GAIN
        if row["loss_ratio"].get("reading") == "lowers":
            row["loss_ratio"]["reading"] = NO_GAIN
    else:
        row["reading"] = "no interaction gain detected"
