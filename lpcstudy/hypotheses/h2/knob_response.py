"""Test H2b: more noise and more past data raise the analog weight.

H2b is "w* rises with noise level, and with library size below saturation"
(v3, section 2). It is a primary endpoint with two parts, at the level ``1 -
0.05/3``. Both must pass (v3, section 7):

* (i) ``noise``: the correlation of ``w*(H_ref)`` with the noise ``rho``,
* (ii) ``library_change``: the change of ``w*(H_ref)`` from 10^3 to 10^4
  library points at the core noise (1 %).

The other library results are only reported, at 95 % (v3, section 7; Methods
v2, section M12). The library Spearman of each ``rho`` and the old saturation
rule (median ``w*`` at the largest size below 0.95) are removed (Methods v2,
section M14).
"""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.acceptance import PRIMARY_LEVEL, SECONDARY_LEVEL
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    combined_decision,
    criterion_decision,
)
from lpcstudy.hypotheses.h2.paired_changes import (
    missing_cells,
    paired_change,
    per_state_spearman_counted,
    split_weights,
    unavailable,
)
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.verdicts import criterion_verdict

H2B_LIBRARY_SIZES = (1_000, 10_000)
"""Library sizes of H2b (ii), in points: paired change in w*, 10^3 to 10^4."""


def h2b_knob_response(
    noise_cells: dict[float, Cell],
    library_cells: dict[tuple[float, int], Cell],
    config: StudyConfig,
) -> dict:
    """Test H2b (primary): ``w*`` rises with the noise level and library size.

    ``library_curves`` gives ``w*`` for each library size.
    ``library_change_reported`` is part (ii) at each other noise level.
    ``library_change_largest`` shows if ``w*`` still moves at the end of the
    sweep.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Noise sweep at the core library size, keyed by noise level.
    library_cells : dict[tuple[float, int], Cell]
        Library sweep, keyed ``(rho, n_lib)``.
    config : StudyConfig
        Study configuration.
    """
    system = noise_cells[min(noise_cells)].system
    noise = _noise_part(noise_cells, config, system)
    rho = config.core_noise
    fields, (verdict, reason), _ = _library_change(
        library_cells, rho, PRIMARY_LEVEL, config, system
    )
    levels = sorted({k[0] for k in library_cells})
    return {
        "noise": noise,
        "library_change": {
            **fields,
            "rho": rho,
            "n_lib": list(H2B_LIBRARY_SIZES),
            **criterion_decision(verdict, reason),
        },
        "library_curves": {
            f"{level:g}": _library_curve(library_cells, level, config, system)
            for level in levels
        },
        "library_change_reported": {
            f"{level:g}": _reported_change(library_cells, level, config, system)
            for level in levels
            if level != rho
        },
        "library_change_largest": {
            f"{level:g}": _largest_change(library_cells, level, config, system)
            for level in levels
        },
        "threshold": (
            "(i) per-state Spearman of w* with rho: CI lower bound > 0; (ii) "
            "mean paired change in w*(H_ref) from n_lib 10^3 to 10^4 at rho = "
            "1%: CI lower bound > 0 (both at level 1 - 0.05/3)"
        ),
        **combined_decision(
            {
                "noise": (noise["verdict"], noise["reason"]),
                "library_change": (verdict, reason),
            }
        ),
    }


def _noise_part(
    noise_cells: dict[float, Cell], config: StudyConfig, system: str
) -> dict:
    """Return part (i) of H2b: the correlation of ``w*`` with the noise.

    The statistic is the mean over states of the Spearman correlation of each
    state. Its lower bound must be above 0 (strict). ``n_constant_states``
    counts the states that score 0 because their weight is the same at each
    level: 20 % to 40 % of the states at pilot size. ``n_dropped_resamples`` is
    a published alias of ``n_failed_resamples``, and no resample is dropped.
    """
    rho_levels = np.array(sorted(noise_cells))
    w_rho = np.column_stack(
        [split_weights(noise_cells[r], config) for r in rho_levels]
    )
    rho_corr, n_constant = per_state_spearman_counted(rho_levels, w_rho)
    # The body of block_bootstrap_counted, to keep the resample values for
    # ci_mc_se.
    point, values = bootstrap_values(
        lambda idx: float(np.mean(rho_corr[idx])),
        len(rho_corr),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2b-noise"),
    )
    lo, hi, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    medians = np.median(w_rho, axis=0)
    return {
        "median_w_by_noise": dict(zip(map(str, rho_levels), medians.tolist())),
        "mean_state_spearman": float(point),
        "ci": [lo, hi],
        "ci_mc_se": list(endpoint_mc_error(values, PRIMARY_LEVEL)),
        "monotone_medians": bool(np.all(np.diff(medians) > 0)),
        "n_constant_states": n_constant,
        "n_failed_resamples": int(n_failed),
        "n_dropped_resamples": int(n_failed),
        **criterion_decision(
            *criterion_verdict(
                float(point),
                lo,
                hi,
                (0.0, np.inf),
                (False, True),
                n_states=len(rho_corr),
            )
        ),
    }


def _library_change(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    level: float,
    config: StudyConfig,
    system: str,
) -> tuple[dict, tuple[str, str | None], list[str]]:
    """Return the 10^3 to 10^4 change of ``w*`` at one noise level.

    The verdict with its reason and the missing cells follow the fields. The
    Monte Carlo error of the interval is given at the primary level only.
    """
    wanted = [(rho, n) for n in H2B_LIBRARY_SIZES]
    missing = missing_cells(library_cells, wanted)
    fields, verdict, reason = (
        unavailable(level, missing, "mean_change")
        if missing
        else paired_change(
            *(split_weights(library_cells[key], config) for key in wanted),
            config,
            level,
            (system, "h2b-library-change", f"{rho:g}"),
            "mean_change",
            mc_error=level == PRIMARY_LEVEL,
        )
    )
    return fields, (verdict, reason), missing


def _reported_change(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    config: StudyConfig,
    system: str,
) -> dict:
    """Return the library change at a noise level that has no verdict."""
    fields, _, missing = _library_change(
        library_cells, rho, 0.95, config, system
    )
    return {
        **fields,
        "role": "reported",
        "unavailable_reason": (
            ("missing cell(s): " + ", ".join(missing)) if missing else None
        ),
    }


def _largest_change(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    config: StudyConfig,
    system: str,
) -> dict:
    """Return the change of ``w*`` between the two largest library sizes (95%).

    The mean and the median of the paired per-state changes each have an
    interval, from the same resamples. With fewer than two sizes at ``rho``
    the entries are None and ``unavailable_reason`` says so.
    """
    sizes = sorted(n for r, n in library_cells if r == rho)[-2:]
    if len(sizes) < 2:
        return {
            "n_lib": sizes,
            "mean": None,
            "median": None,
            "role": "reported",
            "unavailable_reason": f"fewer than two library sizes at rho={rho:g}",
        }
    low, high = (split_weights(library_cells[(rho, n)], config) for n in sizes)
    labels = (system, "h2b-library-largest", f"{rho:g}")
    changes = {
        statistic: paired_change(
            low, high, config, 0.95, labels, "change", statistic
        )[0]
        for statistic in ("mean", "median")
    }
    return {
        "n_lib": sizes,
        **changes,
        "role": "reported",
        "unavailable_reason": None,
    }


def _library_curve(
    library_cells: dict[tuple[float, int], Cell],
    rho: float,
    config: StudyConfig,
    system: str,
) -> dict[str, dict]:
    """Return the mean and median of ``w*`` per library size (95%)."""
    sizes = sorted(n for r, n in library_cells if r == rho)
    weights = np.column_stack(
        [split_weights(library_cells[(rho, n)], config) for n in sizes]
    )
    _, values = bootstrap_values(
        lambda idx: np.concatenate(
            [weights[idx].mean(axis=0), np.median(weights[idx], axis=0)]
        ),
        len(weights),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "h2b-curves", f"{rho:g}"),
    )
    curve = {}
    for j, n in enumerate(sizes):
        mean_lo, mean_hi, mean_failed = percentile_interval(values[:, j], 0.95)
        med_lo, med_hi, med_failed = percentile_interval(
            values[:, len(sizes) + j], SECONDARY_LEVEL
        )
        curve[str(n)] = {
            "mean": float(weights[:, j].mean()),
            "mean_ci": [mean_lo, mean_hi],
            "median": float(np.median(weights[:, j])),
            "median_ci": [med_lo, med_hi],
            "level": 0.95,
            "n_states": int(len(weights)),
            "n_failed_resamples": {"mean": mean_failed, "median": med_failed},
        }
    return curve
