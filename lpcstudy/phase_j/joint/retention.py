"""Test if the output of one decision is enough for the other (C2)."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j import estimates
from lpcstudy.phase_j.allocation_scores import (
    AllocScore,
    kappa_baseline,
    score_allocation,
)
from lpcstudy.phase_j.horizon_scores import harrell_c, pinball
from lpcstudy.phase_j.jobs import TAUS
from lpcstudy.phase_j.joint.inputs import JointFits, JointInputs
from lpcstudy.phase_j.joint.policies import quantile_triplet
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import HorizonTargets, MOMENTS
from lpcstudy.statistics.intervals import percentile_interval

RETAIN_LEVEL: float = 0.5
"""Retained skill between "keeps most" and "loses most" (dimensionless)."""

Losses = tuple[np.ndarray, np.ndarray, np.ndarray]
"""Loss of each test state for the constant, the bottleneck and the full model."""


def c2_record(fits: JointFits) -> dict:
    """Return C2 of both profiles, then oracle against deployable."""
    c2: dict = {"counts": fits.one.quantile_counts}
    parts: dict[str, dict] = {}
    for kind in fits.inputs.profiles:
        c2[kind], parts[kind] = c2_profile(fits, kind)
    c2["oracle_vs_deployable"] = retention_comparison(
        parts["oracle"],
        parts["deployable"],
        c2["oracle"],
        c2["deployable"],
        fits.index,
    )
    return c2


def c2_profile(fits: JointFits, kind: str) -> tuple[dict, dict]:
    """Compute C2 on one profile: forward and reverse bottlenecks.

    Oracle allocation rows use the moment form. Deployable rows use the
    realized per-draw score.

    Returns
    -------
    tuple[dict, dict]
        The record, and for each retained-skill row its :data:`Losses` with
        the guard sizes of the row, for :func:`retention_comparison`.
    """
    forward, parts = _forward_bottleneck(fits, kind)
    reverse: dict = {}
    for cell in fits.inputs.targets:
        label = str(int(fits.inputs.data.horizons[cell.column]))
        reverse[label], losses = _reverse_row(fits, kind, cell)
        parts[f"reverse/{label}"] = losses["L_A"]
        parts[f"reverse_w/{label}"] = losses["L_w"]
    record = {
        "profile": kind,
        "forward": forward,
        "reverse": reverse,
        "prediction_check": c2_prediction(forward, reverse),
    }
    return record, parts


def _forward_bottleneck(fits: JointFits, kind: str) -> tuple[dict, dict]:
    """Return the horizon skill that the allocation outputs retain.

    The outputs are ``g``, and ``g_w`` for the ``L_w`` companion.
    """
    y = fits.inputs.test_cross.y
    outputs = {
        "g": _bottleneck_quantiles(fits, "fwd", kind),
        "g_w": _bottleneck_quantiles(fits, "fwdw", kind),
    }
    medians = {"F": fits.one.quantiles[kind, "test"][..., 1]}
    medians |= {label: q[..., 1] for label, (q, _, _) in outputs.items()}
    pin = {"constant": _constant_loss(fits.inputs)}
    pin |= {label: pinball(y, q, 0.5) for label, q in medians.items()}
    record: dict = {
        "target": "Y = ln min(T_c, H_max), oracle hybrid (the WU-0048 "
        "horizon target)",
        "inputs": "g: clipped allocation outputs at the five evaluation "
        "horizons (g_w: the L_w fits)",
        "pinball": {label: float(loss.mean()) for label, loss in pin.items()},
        "c_index": {
            label: _concordance(fits.inputs, q) for label, q in medians.items()
        },
        "single_horizon": _single_horizon_rows(
            fits, kind, (pin["constant"], pin["F"])
        ),
    }
    parts: dict = {}
    for (label, (_, crossed, capped)), key in zip(outputs.items(), ("", "_w")):
        losses = (pin["constant"], pin[label], pin["F"])
        rows = retained_rows(*losses, fits.index)
        record |= {
            f"retained{key}": rows["retained"],
            "full_skill": rows["full_skill"],
            f"pinball_ratio_bottleneck_over_F{key}": estimates.ratio_row(
                *losses[1:], fits.index, estimates.SHAPLEY_LEVEL
            ),
            f"n_crossed{key}": crossed,
            f"n_capped{key}": capped,
        }
        parts[f"forward{key}"] = (losses, ())
    return record, parts


def _bottleneck_quantiles(
    fits: JointFits, name: str, kind: str
) -> tuple[np.ndarray, int, int]:
    """Return the ordered, capped quantiles of a forward model, with counts."""
    preds = [fits.two[name, kind, tau].pred for tau in TAUS]
    return quantile_triplet(preds, fits.inputs.data.log_h_max)


def _constant_loss(inputs: JointInputs) -> np.ndarray:
    """Return the pinball loss of the training median, for each test state."""
    y = inputs.test_cross.y
    median = np.quantile(inputs.train_cross.y, TAUS)[1]
    return pinball(y, np.full((len(y), 1), median), 0.5)


def _concordance(inputs: JointInputs, score: np.ndarray) -> float:
    """Return Harrell's C of a predicted horizon on the test states."""
    cross = inputs.test_cross
    time = np.minimum(cross.T_c, inputs.data.h_max)
    return harrell_c(time, cross.event, score)[0]


def _single_horizon_rows(
    fits: JointFits, kind: str, references: tuple[np.ndarray, np.ndarray]
) -> dict[str, dict]:
    """Return the skill that the output ``g`` of each single horizon retains.

    ``references`` has the losses of the constant and of the full model.
    """
    data = fits.inputs.data
    constant, full = references
    rows = {}
    for c, h in enumerate(data.horizons):
        raw = fits.two["fwd1", kind, c].pred
        capped = np.minimum(raw, data.log_h_max)
        loss = pinball(fits.inputs.test_cross.y, capped, 0.5)
        rows[str(int(h))] = {
            "horizon": data.horizon_label(int(h)),
            "pinball": float(loss.mean()),
            "retained": retained_rows(constant, loss, full, fits.index)[
                "retained"
            ],
            "n_capped": int(np.sum(raw > data.log_h_max)),
        }
    return rows


def _reverse_row(
    fits: JointFits, kind: str, cell: HorizonTargets
) -> tuple[dict, dict]:
    """Return the allocation skill that the horizon outputs retain.

    The row is for one evaluation horizon. The second item has the losses of
    the ``L_A`` and ``L_w`` rows, with their guard sizes.
    """
    data, index = fits.inputs.data, fits.index
    const, bott, full = _reverse_scores(fits, kind, cell, unit=False)
    unit = _reverse_scores(fits, kind, cell, unit=True)
    n_eff = estimates.guard_sizes(
        cell.test.kappa, _reference_excess(full, cell, kind)
    )
    losses = (const.mse, bott.mse, full.mse)
    losses_w = tuple(score.excess_w for score in unit)
    rows_w = retained_rows(*losses_w, index)
    row = {
        "horizon": data.horizon_label(int(data.horizons[cell.column])),
        "inputs": "h: the three horizon quantile outputs (log steps)",
        "scoring": (
            "realized per draw" if kind == "deployable" else "moment form"
        ),
        "mse": _mean_losses(losses),
        "L_w": _mean_losses(losses_w),
        "n_eff": list(n_eff),
        "mse_ratio_bottleneck_over_F": estimates.ratio_row(
            bott.mse, full.mse, index, estimates.SHAPLEY_LEVEL, n_eff=n_eff
        ),
        **retained_rows(*losses, index, n_eff),
        "retained_w": rows_w["retained"],
        "full_skill_w": rows_w["full_skill"],
        "n_pred_clipped": bott.n_clipped,
        "n_pred_clipped_w": unit[1].n_clipped,
        "setting": fits.two["rev", kind, cell.column].setting,
        "setting_w": fits.two["revw", kind, cell.column].setting,
    }
    return row, {"L_A": (losses, n_eff), "L_w": (losses_w, ())}


def _reverse_scores(
    fits: JointFits, kind: str, cell: HorizonTargets, *, unit: bool
) -> tuple[AllocScore, AllocScore, AllocScore]:
    """Score the constant, the bottleneck and the full model at one horizon.

    With ``unit``, the models are the fits with unit weights (``L_w``).
    """
    data, train = fits.inputs.data, cell.train
    realized = kind == "deployable"
    full, bottleneck = ("gw", "revw") if unit else ("g", "rev")
    constant = (
        float(train.u.mean()) if unit else kappa_baseline(train.kappa, train.u)
    )
    shape = (len(cell.test.u), data.n_draws if realized else 1)
    preds = (
        np.full(shape, constant),
        fits.two[bottleneck, kind, cell.column].pred,
        fits.one.results[full, kind, cell.column, "full"].pred,
    )
    return tuple(
        horizon_score(data, cell, pred, realized=realized) for pred in preds
    )


def horizon_score(
    data: SystemData, cell: HorizonTargets, pred: np.ndarray, *, realized: bool
) -> AllocScore:
    """Score a weight at one evaluation horizon on the test states.

    The score is the realized one per draw, or the moment form.
    """
    t, c = data.test, cell.column
    step = int(data.horizons[c]) - 1
    return score_allocation(
        pred,
        cell.test,
        tuple(t[k][:, step] for k in MOMENTS),
        (t["cp_err"][:, :, c], t["plp_err"][:, :, c]) if realized else None,
    )


def _reference_excess(
    full: AllocScore, cell: HorizonTargets, kind: str
) -> np.ndarray:
    """Return the excess of the full model for the guard, in moment form.

    A deployable row uses the substituted score (math spec, addendum R2).
    """
    if kind == "deployable":
        return full.subst - cell.test.v_star
    return full.excess


def _mean_losses(losses: Losses) -> dict[str, float]:
    """Return the mean losses of the constant, of ``F`` and of ``h``."""
    constant, bottleneck, full = (float(loss.mean()) for loss in losses)
    return {"constant": constant, "F": full, "h": bottleneck}


def retained_rows(
    const: np.ndarray,
    bottleneck: np.ndarray,
    full: np.ndarray,
    index: np.ndarray,
    n_eff: tuple[float, ...] = (),
) -> dict:
    """Return the retained skill of a bottleneck, the full skill and a reading.

    ``retained = mean(const - bottleneck) / mean(const - full)``. It is 1 for
    a bottleneck equal to the full model, and 0 for one equal to the
    constant. Tests check both identities.

    Parameters
    ----------
    const, bottleneck, full : np.ndarray
        Loss of each test state for the constant, the bottleneck and the
        full model.
    index : np.ndarray
        Shared moving-block index sets ``(B, n_test)``.
    n_eff : tuple[float, ...], optional
        Effective sizes of the guard.
    """
    row = estimates.ratio_row(
        const - bottleneck,
        const - full,
        index,
        estimates.SHAPLEY_LEVEL,
        read=False,
    )
    skill = estimates.difference_row(
        const, full, index, estimates.SHAPLEY_LEVEL
    )
    row["reading"] = retained_reading(row, skill, n_eff)
    return {"retained": row, "full_skill": skill}


def retained_reading(
    row: dict, skill: dict, n_eff: tuple[float, ...] = ()
) -> str:
    """Return the C2 reading of a retained-skill row.

    ``docs/phase_j.md`` gives the reading table. The guards apply in this
    order: the full-model skill, the effective sizes, failed resamples.

    Parameters
    ----------
    row : dict
        Retained-skill row, with ``ci``.
    skill : dict
        Full-model skill row, with ``ci``.
    n_eff : tuple[float, ...], optional
        Effective sizes of the guard. Empty means no guard.
    """
    lower_skill = skill["ci"][0]
    if lower_skill is None or lower_skill <= 0:
        return "not determined (full-profile skill not established)"
    if any(not np.isfinite(v) or v < estimates.MIN_EFFECTIVE for v in n_eff):
        return f"not determined (n_eff < {estimates.MIN_EFFECTIVE})"
    lower, upper = row["ci"]
    if lower is None or upper is None:
        return "not determined (failed resamples)"
    if lower > RETAIN_LEVEL:
        return "keeps most"
    if upper < RETAIN_LEVEL:
        return "loses most"
    return "not determined (interval spans 0.5)"


def retention_comparison(
    oracle_parts: dict,
    deployable_parts: dict,
    oracle_record: dict,
    deployable_record: dict,
    index: np.ndarray,
) -> dict:
    """Return the retained skill, deployable minus oracle, for each C2 row.

    The statistic is the difference of the two ratios of means, with the
    paired 95 % interval from the shared index sets. A resample fails if
    either ratio fails in it.

    Parameters
    ----------
    oracle_parts, deployable_parts : dict
        Losses of each row, from :func:`c2_profile`.
    oracle_record, deployable_record : dict
        C2 records, from :func:`c2_profile`.
    index : np.ndarray
        Shared index sets ``(B, n_test)``.
    """
    out = {}
    for key, (losses, _) in oracle_parts.items():
        oracle, oracle_boot = _retained_share(losses, index)
        deployable, boot = _retained_share(deployable_parts[key][0], index)
        lower, upper, n_failed = percentile_interval(
            boot - oracle_boot, estimates.SHAPLEY_LEVEL
        )
        interval = [
            estimates.finite_or_none(lower),
            estimates.finite_or_none(upper),
        ]
        readings = [
            _row_reading(record, key)
            for record in (oracle_record, deployable_record)
        ]
        out[key] = {
            "oracle": oracle,
            "deployable": deployable,
            "difference": deployable - oracle,
            "ci": interval,
            "n_failed_resamples": n_failed,
            "reading": _comparison_reading(interval, readings),
        }
    return out


def _retained_share(
    losses: Losses, index: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return the retained skill of a row, and its value on each resample."""
    constant, bottleneck, full = losses
    kept, skill = constant - bottleneck, constant - full
    point = estimates.safe_ratio(np.array(kept.mean()), np.array(skill.mean()))
    boot = estimates.safe_ratio(
        estimates.resampled_mean(kept, index),
        estimates.resampled_mean(skill, index),
    )
    return float(point), boot


def _row_reading(record: dict, key: str) -> str:
    """Return the retained-skill reading of row ``key`` in a C2 record.

    The keys are ``forward``, ``forward_w``, ``reverse/<H>`` and
    ``reverse_w/<H>``.
    """
    part, _, horizon = key.partition("/")
    direction, _, unit = part.partition("_")
    rows = record[direction][horizon] if horizon else record[direction]
    return rows["retained_w" if unit else "retained"]["reading"]


def _comparison_reading(
    interval: list[float | None], readings: list[str]
) -> str:
    """Return the words for a difference of retained skill, fixed in advance.

    ``readings`` are the retained-skill readings of the two profiles. If one
    is "not determined" for its full-profile skill or its effective size, so
    is the comparison.
    """
    lower, upper = interval
    for reading in readings:
        if reading.startswith(
            ("not determined (full-profile", "not determined (n_eff")
        ):
            return reading
    if upper is not None and upper < 0:
        return "deployable retains less"
    if lower is not None and lower > 0:
        return "deployable retains more"
    return "no difference detected"


def c2_prediction(forward: dict, reverse: dict) -> dict:
    """Compare the C2 prediction of the specification with the readings.

    The result is descriptive. The prediction is that both bottlenecks lose
    most of their skill. The reading is:

    * "not consistent" if any reading is "keeps most".
    * Else "consistent" if the forward reading is "loses most", so that at
      least one reading is determined.
    * Else "not determined".

    ``forward`` and ``reverse`` are the records of :func:`c2_profile`. The
    result also has the retained skill of each single-horizon forward model,
    and the horizon with the largest one.
    """
    readings = [forward["retained"]["reading"]] + [
        r["retained"]["reading"] for r in reverse.values()
    ]
    determined = [r for r in readings if r in ("keeps most", "loses most")]
    if "keeps most" in determined:
        text = "not consistent"
    elif determined and forward["retained"]["reading"] == "loses most":
        text = "consistent"
    else:
        text = "not determined"
    single = {
        h: r["retained"]["ratio"] for h, r in forward["single_horizon"].items()
    }
    return {
        "reading": text,
        "forward_single_horizon_retained": single,
        "forward_single_largest_at": (
            max(
                (h for h in single if single[h] is not None),
                key=lambda h: single[h],
                default=None,
            )
        ),
    }
