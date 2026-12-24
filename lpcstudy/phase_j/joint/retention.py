"""Test if the output of one decision is enough for the other (C2)."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j import allocation_scores
from lpcstudy.phase_j import estimates
from lpcstudy.phase_j import horizon_scores
from lpcstudy.phase_j import jobs
from lpcstudy.phase_j.joint.inputs import JointInputs, MOMENTS, StageOne
from lpcstudy.phase_j.joint.policies import quantile_triplet
from lpcstudy.statistics.intervals import percentile_interval

RETAIN_LEVEL: float = 0.5
"""Retained skill between "keeps most" and "loses most" (dimensionless)."""


def retained_reading(
    row: dict, skill: dict, n_eff: tuple[float, ...] = ()
) -> str:
    """Return the C2 reading of a retained-skill row.

    The module docstring gives the reading table. The guards apply in this
    order: the full-model skill, the effective sizes, failed resamples.

    Parameters
    ----------
    row : dict
        Retained-skill row, with ``ci``.
    skill : dict
        Full-model skill row, with ``ci``.
    n_eff : tuple[float, ...], optional
        Effective sizes of the guard. Empty means no guard.

    Returns
    -------
    str
        The reading.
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

    Returns
    -------
    dict
        ``retained`` (with its ``reading``) and ``full_skill``.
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


def c2_record(
    inputs: JointInputs, one: StageOne, two: dict, index: np.ndarray
) -> dict:
    """Return C2 of both profiles, then oracle against deployable."""
    c2: dict = {"counts": one.quantile_counts}
    parts: dict[str, dict] = {}
    for kind in inputs.profiles:
        c2[kind], parts[kind] = c2_profile(inputs, kind, one, two, index)
    c2["oracle_vs_deployable"] = retention_comparison(
        parts["oracle"],
        parts["deployable"],
        c2["oracle"],
        c2["deployable"],
        index,
    )
    return c2


def horizon_score(
    inputs: JointInputs, pred: np.ndarray, c: int, realized: bool
) -> allocation_scores.AllocScore:
    """Score a weight at evaluation-horizon column ``c`` on the test states.

    The score is the realized one per draw, or the moment form.
    """
    data, t = inputs.data, inputs.data.test
    h = int(data.horizons[c])
    return allocation_scores.score_allocation(
        pred,
        inputs.targets[c][1],
        tuple(t[k][:, h - 1] for k in MOMENTS),
        (t["cp_err"][:, :, c], t["plp_err"][:, :, c]) if realized else None,
    )


def c2_profile(
    inputs: JointInputs,
    kind: str,
    one: StageOne,
    two: dict,
    index: np.ndarray,
) -> tuple[dict, dict]:
    """Compute C2 on one profile: forward and reverse bottlenecks.

    Oracle allocation rows use the moment form. Deployable rows use the
    realized per-draw score, with the guard of addendum R2 (the Kish size of
    the substituted excess of the full model). ``L_w`` rows use the
    unit-weight fits and have no effective-size guard. The forward ``L_w``
    companion feeds the horizon model with the ``L_w`` outputs ``g_w``.

    Parameters
    ----------
    data, kind, targets
        Dump of the system, profile name, and allocation targets by horizon.
    tr_cross, te_cross
        Crossing times of the oracle hybrid on the training and test states.
    res1, res2
        Fit results of stages 1 and 2 of :func:`analyze_joint`.
    h_test, index, cap
        Test quantile outputs, shared index sets, and ``ln H_max``.

    Returns
    -------
    tuple
        The record, and for each retained-skill row the losses per state
        ``(constant, bottleneck, F)`` with the guard sizes of the row, for
        :func:`retention_comparison`.
    """
    h_test = one.quantiles[(kind, "test")]
    forward, parts = _forward_bottleneck(inputs, kind, two, h_test, index)
    reverse: dict = {}
    for c, h in enumerate(inputs.data.horizons):
        row, losses = _reverse_row(inputs, kind, c, one.results, two, index)
        reverse[str(int(h))] = row
        parts[f"reverse/{int(h)}"] = losses["L_A"]
        parts[f"reverse_w/{int(h)}"] = losses["L_w"]
    record = {
        "profile": kind,
        "forward": forward,
        "reverse": reverse,
        "prediction_check": c2_prediction(forward, reverse),
    }
    return record, parts


def _forward_bottleneck(
    inputs: JointInputs,
    kind: str,
    two: dict,
    h_test: np.ndarray,
    index: np.ndarray,
) -> tuple[dict, dict]:
    """Return the horizon skill that the allocation outputs retain."""
    data, cross, cap = inputs.data, inputs.test_cross, inputs.cap
    median = np.quantile(inputs.train_cross.y, jobs.TAUS)[1]
    pin_const = horizon_scores.pinball(
        cross.y, np.full((len(cross.y), 1), median), 0.5
    )
    pin_full = horizon_scores.pinball(cross.y, h_test[..., 1], 0.5)
    time = np.minimum(cross.T_c, data.h_max)
    forward: dict = {
        "target": "Y = ln min(T_c, H_max), oracle hybrid (the WU-0048 "
        "horizon target)",
        "inputs": "g: clipped allocation outputs at the five evaluation "
        "horizons (g_w: the L_w fits)",
        "pinball": {
            "constant": float(pin_const.mean()),
            "F": float(pin_full.mean()),
        },
        "c_index": {
            "F": horizon_scores.harrell_c(time, cross.event, h_test[..., 1])[0]
        },
        "single_horizon": {},
    }
    parts: dict = {}
    for name, label, key in (("fwd", "g", ""), ("fwdw", "g_w", "_w")):
        q, crossed, capped = quantile_triplet(
            [two[(name, kind, tau)].pred for tau in jobs.TAUS], cap
        )
        pin = horizon_scores.pinball(cross.y, q[..., 1], 0.5)
        rows = retained_rows(pin_const, pin, pin_full, index)
        forward["pinball"][label] = float(pin.mean())
        forward["c_index"][label] = horizon_scores.harrell_c(
            time, cross.event, q[..., 1]
        )[0]
        forward[f"retained{key}"] = rows["retained"]
        forward["full_skill"] = rows["full_skill"]
        forward[f"pinball_ratio_bottleneck_over_F{key}"] = estimates.ratio_row(
            pin, pin_full, index, estimates.SHAPLEY_LEVEL
        )
        forward[f"n_crossed{key}"], forward[f"n_capped{key}"] = crossed, capped
        parts[f"forward{key}"] = ((pin_const, pin, pin_full), ())
    for c, h in enumerate(data.horizons):
        raw = two[("fwd1", kind, c)].pred
        pin = horizon_scores.pinball(cross.y, np.minimum(raw, cap), 0.5)
        rows = retained_rows(pin_const, pin, pin_full, index)
        forward["single_horizon"][str(int(h))] = {
            "horizon": data.horizon_label(int(h)),
            "pinball": float(pin.mean()),
            "retained": rows["retained"],
            "n_capped": int(np.sum(raw > cap)),
        }
    return forward, parts


def _reverse_row(
    inputs: JointInputs,
    kind: str,
    c: int,
    res1: dict,
    res2: dict,
    index: np.ndarray,
) -> tuple[dict, dict]:
    """Return the allocation skill that the horizon outputs retain.

    The per-state losses of the ``L_A`` and ``L_w`` rows come with the row of
    evaluation-horizon column ``c``.
    """
    data = inputs.data
    realized = kind == "deployable"
    tr, te = inputs.targets[c]
    shape = (len(te.u), data.n_draws if realized else 1)

    def score(pred: np.ndarray) -> allocation_scores.AllocScore:
        """Score the allocation ``pred`` at this horizon."""
        return horizon_score(inputs, pred, c, realized)

    const = score(
        np.full(shape, allocation_scores.kappa_baseline(tr.kappa, tr.u))
    )
    full = score(res1[("g", kind, c, "full")].pred)
    bott = score(res2[("rev", kind, c)].pred)
    const_w = score(np.full(shape, float(tr.u.mean())))
    full_w = score(res1[("gw", kind, c, "full")].pred)
    bott_w = score(res2[("revw", kind, c)].pred)
    n_eff = estimates.guard_sizes(
        te.kappa, full.subst - te.v_star if realized else full.excess
    )
    losses = (const.mse, bott.mse, full.mse)
    losses_w = (const_w.excess_w, bott_w.excess_w, full_w.excess_w)
    rows_w = retained_rows(*losses_w, index)
    row = {
        "horizon": data.horizon_label(int(data.horizons[c])),
        "inputs": "h: the three horizon quantile outputs (log steps)",
        "scoring": "realized per draw" if realized else "moment form",
        "mse": {
            "constant": float(const.mse.mean()),
            "F": float(full.mse.mean()),
            "h": float(bott.mse.mean()),
        },
        "L_w": {
            "constant": float(const_w.excess_w.mean()),
            "F": float(full_w.excess_w.mean()),
            "h": float(bott_w.excess_w.mean()),
        },
        "n_eff": list(n_eff),
        "mse_ratio_bottleneck_over_F": estimates.ratio_row(
            bott.mse, full.mse, index, estimates.SHAPLEY_LEVEL, n_eff=n_eff
        ),
        **retained_rows(*losses, index, n_eff),
        "retained_w": rows_w["retained"],
        "full_skill_w": rows_w["full_skill"],
        "n_pred_clipped": bott.n_clipped,
        "n_pred_clipped_w": bott_w.n_clipped,
        "setting": res2[("rev", kind, c)].setting,
        "setting_w": res2[("revw", kind, c)].setting,
    }
    return row, {"L_A": (losses, n_eff), "L_w": (losses_w, ())}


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
    either ratio fails in it. The reading, fixed in advance, is:

    * "not determined" if the row of either profile reads "not determined"
      for its full-profile skill or its effective size.
    * Else "deployable retains less" if the interval is below 0.
    * Else "deployable retains more" if the interval is above 0.
    * Else "no difference detected".

    Parameters
    ----------
    oracle_parts, deployable_parts : dict
        Losses of each row, from :func:`c2_profile`.
    oracle_record, deployable_record : dict
        C2 records, from :func:`c2_profile`.
    index : np.ndarray
        Shared index sets ``(B, n_test)``.

    Returns
    -------
    dict
        For each row: ``oracle``, ``deployable``, ``difference``, ``ci``,
        ``n_failed_resamples`` and ``reading``.
    """

    def values(triple: tuple) -> tuple[float, np.ndarray]:
        """Return the point and resampled retained skill of a row."""
        const, bott, full = triple
        point = float(
            estimates.safe_ratio(
                np.array(np.mean(const - bott)), np.array(np.mean(const - full))
            )
        )
        boot = estimates.safe_ratio(
            estimates.resampled_mean(const - bott, index),
            estimates.resampled_mean(const - full, index),
        )
        return point, boot

    def reading_of(record: dict, key: str) -> str:
        """Return the retained-skill reading of row ``key`` in ``record``."""
        if key.startswith("forward"):
            return record["forward"]["retained" + key[len("forward") :]][
                "reading"
            ]
        part, hkey = key.split("/")
        row = "retained_w" if part.endswith("_w") else "retained"
        return record["reverse"][hkey][row]["reading"]

    out = {}
    for key, (triple_o, _) in oracle_parts.items():
        triple_d, _ = deployable_parts[key]
        p_o, v_o = values(triple_o)
        p_d, v_d = values(triple_d)
        lower, upper, n_failed = percentile_interval(
            v_d - v_o, estimates.SHAPLEY_LEVEL
        )
        row = {
            "oracle": p_o,
            "deployable": p_d,
            "difference": p_d - p_o,
            "ci": [
                float(lower) if np.isfinite(lower) else None,
                float(upper) if np.isfinite(upper) else None,
            ],
            "n_failed_resamples": n_failed,
        }
        readings = (
            reading_of(oracle_record, key),
            reading_of(deployable_record, key),
        )
        blocked = [
            x
            for x in readings
            if x.startswith("not determined (full-profile")
            or x.startswith("not determined (n_eff")
        ]
        if blocked:
            row["reading"] = "not determined (" + blocked[0][16:-1] + ")"
        elif row["ci"][1] is not None and row["ci"][1] < 0:
            row["reading"] = "deployable retains less"
        elif row["ci"][0] is not None and row["ci"][0] > 0:
            row["reading"] = "deployable retains more"
        else:
            row["reading"] = "no difference detected"
        out[key] = row
    return out


def c2_prediction(forward: dict, reverse: dict) -> dict:
    """Compare the C2 prediction of the specification with the readings.

    The result is descriptive. The prediction is that both bottlenecks lose
    most of their skill. The reading is:

    * "not consistent" if any reading is "keeps most".
    * Else "consistent" if the forward reading is "loses most", so that at
      least one reading is determined.
    * Else "not determined".

    Parameters
    ----------
    forward, reverse : dict
        Forward and reverse records of :func:`c2_profile`.

    Returns
    -------
    dict
        ``reading``, the retained skill of each single-horizon forward model,
        and the horizon key with the largest one.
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
