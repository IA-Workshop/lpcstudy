"""Make the tables of the condition pairs (experiment B)."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j.allocation_scores import Allocation
from lpcstudy.phase_j.context import Context
from lpcstudy.phase_j.estimates import (
    SHAPLEY_LEVEL,
    add_holm,
    difference_row,
    masked_mean,
    ratio_row,
)
from lpcstudy.phase_j.jobs import INTERIOR_LIMIT, logit_where, loss_arrays
from lpcstudy.phase_j.learner import PAIRS, state_loss
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS

NO_GAIN: str = "no interaction gain; the pair model fits worse"
"""Reading of a B row with an upper bound below 0 (math spec, addendum
R1).
"""
PRIMARY_PAIRS: tuple[str, str] = ("RI", "OI")
"""Pairs named primary in advance: R x I and O x I (phase J plan,
section 3.4).
"""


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

    The reading of each pair is one of these (addendum R1):

    * "interaction gain detected", if the Holm p-value is at most 0.05.
    * ``NO_GAIN``, if the upper bound of ``Delta`` is below 0. The overfit of
      the pair model is larger than any gain. This is not a negative
      interaction. A loss-ratio reading "lowers" gets the same words.
    * "no interaction gain detected", in all other cases.
    """
    level = 1.0 - 0.05 / len(PAIRS)
    rows = {}
    for j, k in PAIRS:
        name = CONDITIONS[j] + CONDITIONS[k]
        row = difference_row(
            losses["add"], losses[name], index, level, mask=mask
        )
        row["loss_ratio"] = ratio_row(
            losses["add"], losses[name], index, level, mask=mask
        )
        row["primary"] = name in PRIMARY_PAIRS
        rows[name] = row
    add_holm(rows)
    for row in rows.values():
        upper = row["ci"][1]
        if row["detected"]:
            row["reading"] = "interaction gain detected"
        elif upper is not None and upper < 0.0:
            row["reading"] = NO_GAIN
            if row["loss_ratio"].get("reading") == "lowers":
                row["loss_ratio"]["reading"] = NO_GAIN
        else:
            row["reading"] = "no interaction gain detected"
    out = {"pairs": rows, "level": level}
    if "full" in losses:
        out["ceiling"] = difference_row(
            losses["add"], losses["full"], index, SHAPLEY_LEVEL, mask=mask
        )
    out["loss_add"] = masked_mean(losses["add"], mask)
    return out


def interaction_record(
    ctx: Context,
    results: dict,
    column: int,
    kind: str,
    parts_meta: dict,
    test: Allocation,
) -> dict:
    """Return the B results for allocation at one horizon and profile, by part.

    A part with a failed fit reads "undetermined", with the reason
    "single-class training set".
    """
    out = {}
    for (col, k, part), (mask, loss) in parts_meta.items():
        if col != column or k != kind:
            continue
        found = {
            key[4]: res
            for key, res in results.items()
            if key[:4] == ("pair", column, kind, part)
        }
        if any(res.failed for res in found.values()):
            out[part] = {
                "reading": "undetermined",
                "reason": "single-class training set",
            }
            continue
        aux = (
            {"y": logit_where(test.u, mask)}
            if part == "logit"
            else (
                {"y": (test.u <= 0.0).astype(float)}
                if part == "zero"
                else (
                    {"y": (test.u >= INTERIOR_LIMIT).astype(float)}
                    if part == "one"
                    else loss_arrays(test)
                )
            )
        )
        losses = {
            name: state_loss(loss, res.pred, aux) for name, res in found.items()
        }
        record = pair_rows(
            losses, ctx.index, mask=mask if part == "logit" else None
        )
        record["scale"] = {
            "logit": "logit u, interior states (primary)",
            "zero": "log-odds of 1{w* = 0}",
            "one": "log-odds of 1{w* = 1}",
            "decision": (
                "u scale, kappa-weighted (decision loss); R x O is expected "
                "here through the link, not a mechanism"
            ),
        }[part]
        record["settings"] = {n: r.setting for n, r in found.items()}
        if "full" in found:
            record["friedman_h2_full"] = found["full"].h2
        out[part] = record
    return out
