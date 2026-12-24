"""Compute each hypothesis again under the doubled clip."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import H1_LEVEL, PRIMARY_LEVEL
from lpcstudy.hypotheses.h1.seed_amplifier import H1B_BAND
from lpcstudy.hypotheses.h2.knob_response import H2B_LIBRARY_SIZES
from lpcstudy.hypotheses.h2.learned_comparison import h2d_empirical_comparison
from lpcstudy.hypotheses.h2.noise_matching import H2E_LIBRARY_SIZES, H2E_NOISES
from lpcstudy.hypotheses.h2.paired_changes import (
    paired_change,
    per_state_spearman_counted,
)
from lpcstudy.hypotheses.h2.separation import h2a_part_ii
from lpcstudy.hypotheses.h2.state_dependence import h2c_state_dependence
from lpcstudy.hypotheses.h3.regime_cost import h3c_ratio
from lpcstudy.sensitivity.error_clip.entries import (
    bound_entry,
    hypothesis_entry,
    median_bound,
    not_computed,
    part_entry,
    with_counts,
)
from lpcstudy.sensitivity.error_clip.perturb import (
    clipped_draws,
    perturb_moments,
)
from lpcstudy.statistics.bootstrap import (
    block_bootstrap_counted,
    bootstrap_values,
)
from lpcstudy.statistics.correlation import ols_slope
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import criterion_verdict


def h3c_part(
    original: dict,
    a5_2: np.ndarray,
    a4_2: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H3c under the doubled clip, from ``regime_cost.h3c_ratio``.

    The inputs are the new MSEs of A5 and A4 for each state. The bootstrap
    generator has the same labels as the original verdict.
    """
    out = h3c_ratio(a5_2, a4_2, config, system)
    return with_counts(
        part_entry(
            original["A5_over_A4_mse"],
            original["ci"],
            original["verdict"],
            out["A5_over_A4_mse"],
            out["ci"],
            out["verdict"],
            n_clipped,
        ),
        out["n_failed_resamples"],
    )


def h2d_part(
    original: dict,
    a3_2: np.ndarray,
    a4_2: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2d under the doubled clip, from ``learned_comparison.h2d_empirical_comparison``.

    The inputs are the new MSEs of A3 and A4 for each state. The generator
    labels are the same as in the original verdict.
    """
    out = h2d_empirical_comparison(
        {
            "A3": SimpleNamespace(state_mse_ref=a3_2),
            "A4": SimpleNamespace(state_mse_ref=a4_2),
        },
        config,
        system,
    )
    return with_counts(
        part_entry(
            original["in_distribution_excess"],
            original["ci"],
            original["verdict"],
            out["in_distribution_excess"],
            out["ci"],
            out["verdict"],
            n_clipped,
        ),
        out["n_failed_resamples"],
    )


def h2c_parts(
    original: dict,
    mse_2: dict[str, np.ndarray],
    calibration_2: SimpleNamespace,
    config: StudyConfig,
    system: str,
    n_clipped: dict[str, int],
) -> dict:
    """Return H2c under the doubled clip, from ``state_dependence.h2c_state_dependence``.

    The better single forecaster on the calibration split can change
    (``best_single_2L``). Then the second part no longer compares the same
    rules. It gets ``delta = None``, ``flag = True`` and ``reason = "best
    single changes at 2L"``, and the flag of the criterion fires.

    Parameters
    ----------
    original : dict
        The ``H2c`` result.
    mse_2 : dict[str, np.ndarray]
        New MSE at ``H_ref`` for each state, for A2, A4, A4o and both single
        forecasters at least (squared error units).
    calibration_2 : SimpleNamespace
        ``.evals`` with ``horizons``, ``cp_err`` and the new ``plp_err`` of
        the calibration split.
    config : StudyConfig
        Configuration.
    system : str
        System name, a label of the bootstrap generator of the verdict.
    n_clipped : dict[str, int]
        Number of clipped ``H_ref`` draws in the inputs, by part name.

    Returns
    -------
    dict
        ``parts``, ``best_single_2L`` and ``flag``.
    """
    out = h2c_state_dependence(
        {k: SimpleNamespace(state_mse_ref=v) for k, v in mse_2.items()},
        calibration_2,
        config,
        system,
    )
    best, best_2 = original["best_single"], out["best_single"]
    parts = {}
    for name in ("A4_minus_A2", f"A4_minus_{best}"):
        old = original[name]
        if name == "A4_minus_A2" or best_2 == best:
            new = out[name]
            parts[name] = with_counts(
                part_entry(
                    old["mean"],
                    old["ci"],
                    old["verdict"],
                    new["mean"],
                    new["ci"],
                    new["verdict"],
                    n_clipped[name],
                ),
                new["n_failed_resamples"],
            )
        else:
            parts[name] = {
                "status": "computed",
                "reason": "best single changes at 2L",
                "delta": None,
                "ratio": None,
                "flag": True,
                "verdict_2L": None,
                "n_clipped_inputs": int(n_clipped[name]),
            }
    return hypothesis_entry(
        parts, best_single_2L=best_2, extra_flag=best_2 != best
    )


def h1b_part(
    original: dict,
    sq_plp: np.ndarray,
    sq_plp_2: np.ndarray,
    gain: np.ndarray,
    seed_err: np.ndarray,
    dim: int,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H1b (PLP) under the doubled clip.

    The statistic is the ordinary least squares (OLS) slope of
    ``y = 0.5 ln max(E e_P^2, 1e-12)`` on ``x = ln(g d / sqrt(m))``. The
    statistic, the generator and the verdict are those of the PLP regression
    in ``seed_amplifier.h1b_seed_amplifier``. The generator is a fresh
    ``make_rng(config.seed, system, "bootstrap", "H1b")``. The regressor
    ``x`` does not depend on the errors. If the set of regression states
    with finite values changes, or is empty, the part is not computed.

    Parameters
    ----------
    sq_plp, sq_plp_2 : np.ndarray
        ``E e_P^2`` at ``H_ref``, original and under the doubled clip
        (squared error units).
    gain, seed_err, dim
        The amplifier gain ``g`` (dimensionless), the PLP seed size ``d``
        (v3 writes delta, units of sigma_x) and the dimension ``m``.

    Returns
    -------
    dict
        A ``part_entry`` or ``not_computed`` entry, plus ``n_floored`` and
        ``n_floored_2L``. These count the regression states with
        ``E e_P^2 < 1e-12``, original and under the doubled clip. The entry
        has them also if the part is not computed.
    """
    # Why the floor counts are sufficient. n_floored has the same expression
    # and inputs as H1b.PLP.n_floored, so the two are equal.
    # (i) Under the doubled clip, sq_plp_2 = sq_plp + 3 L^2 q / M with q >= 0
    # (perturb_moments). The sum of a float and a non-negative float is not
    # below the float. So sq_plp_2 >= sq_plp and n_floored_2L <= n_floored:
    # the floor binds under the doubled clip only where it binds already.
    # (ii) A state with q >= 1 has sq_plp_2 >= 3 L^2 / M, above 1e-12 for
    # each M <= 3e14. So under the doubled clip the floor binds only on
    # states with no clipped draw. Where the floor does not bind,
    # np.maximum returns its first argument unchanged. The code does not
    # prove that the floor never binds: n_floored is a sentinel (expected
    # value 0), and the entry reports it.
    x_all = np.log(gain * seed_err / np.sqrt(dim))
    keep = np.isfinite(x_all) & np.isfinite(
        0.5 * np.log(np.maximum(sq_plp, 1e-12))
    )
    y_2 = 0.5 * np.log(np.maximum(sq_plp_2, 1e-12))
    floored = {
        "n_floored": int(
            (sq_plp < 1e-12)[keep].sum()
        ),  # the floor binds at the original clip level
        "n_floored_2L": int((sq_plp_2 < 1e-12)[keep].sum()),
    }  # ... and under the doubled clip
    if not np.array_equal(keep, np.isfinite(x_all) & np.isfinite(y_2)):
        return {
            **not_computed("regression states change at 20 sigma_x", n_clipped),
            **floored,
        }
    x, y = x_all[keep], y_2[keep]
    if len(x) == 0:
        return {**not_computed("no regression state", n_clipped), **floored}
    boot = block_bootstrap_counted(
        lambda idx: ols_slope(x[idx], y[idx]),
        len(x),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H1b"),
        H1_LEVEL,
    )
    verdict_2, _ = criterion_verdict(
        boot.estimate, boot.lower, boot.upper, H1B_BAND, n_states=len(x)
    )
    plp = original["PLP"]
    return {
        **with_counts(
            part_entry(
                plp["slope"],
                plp["ci"],
                original["verdict"],
                boot.estimate,
                [boot.lower, boot.upper],
                verdict_2,
                n_clipped,
            ),
            boot.n_failed,
        ),
        **floored,
    }


def h2a_parts(
    original: dict,
    w_ref_2: np.ndarray,
    growth_scaled: np.ndarray,
    seeds: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2a(ii) under the doubled clip, from ``separation.h2a_part_ii``.

    The input is the new best weight ``w*(H_ref)``. The generator labels are
    those of the original verdict. The ``w* = 1`` part exists only if
    ``w* = 1`` holds for more than 5% of the states. So a part can exist at
    one clip level and not at the other. A part of the original that is
    absent under the doubled clip is not computed. A part that only the
    doubled clip has gets no entry, but it fires the flag of the criterion.
    ``parts_2L`` lists the parts under the doubled clip.
    """
    out = h2a_part_ii(
        w_ref_2,
        growth_scaled,
        seeds,
        n_resamples=config.bootstrap_resamples,
        block=config.bootstrap_block,
        seed=make_rng(config.seed, system, "h2a-two-part"),
        level=PRIMARY_LEVEL,
    )
    parts = {}
    for name, old in original["part_ii"].items():
        new = out["part_ii"].get(name)
        parts[name] = (
            not_computed("part absent at 20 sigma_x", n_clipped)
            if new is None
            else with_counts(
                part_entry(
                    old["partial_corr"],
                    old["ci"],
                    old["verdict"],
                    new["partial_corr"],
                    new["ci"],
                    new["verdict"],
                    n_clipped,
                ),
                new["n_failed_resamples"],
            )
        )
    return hypothesis_entry(
        parts,
        parts_2L=list(out["part_ii"]),
        extra_flag=set(out["part_ii"]) != set(original["part_ii"]),
    )


def h2b_noise_part(
    original: dict,
    w_by_noise_2: np.ndarray,
    levels: np.ndarray,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2b(i) under the doubled clip.

    The statistic is the mean over the states of the Spearman correlation of
    ``w*(H_ref)`` with the noise level ``rho``. The statistic, the generator
    ``make_rng(config.seed, system, "bootstrap", "H2b-noise")``, the level
    ``1 - 0.05/3`` and the verdict rule are those of
    ``knob_response.h2b_knob_response``.
    """
    rho_corr, n_constant = per_state_spearman_counted(levels, w_by_noise_2)
    point, values = bootstrap_values(
        lambda idx: float(np.mean(rho_corr[idx])),
        len(rho_corr),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, system, "bootstrap", "H2b-noise"),
    )
    lower, upper, n_failed = percentile_interval(values, PRIMARY_LEVEL)
    verdict_2, _ = criterion_verdict(
        float(point),
        lower,
        upper,
        (0.0, np.inf),
        (False, True),
        n_states=len(rho_corr),
    )
    return with_counts(
        part_entry(
            original["mean_state_spearman"],
            original["ci"],
            original["verdict"],
            float(point),
            [lower, upper],
            verdict_2,
            n_clipped,
        ),
        n_failed,
        n_constant_states=int(n_constant),
    )


def h2b_library_part(
    original: dict,
    low_2: np.ndarray,
    high_2: np.ndarray,
    rho: float,
    config: StudyConfig,
    system: str,
    n_clipped: int,
) -> dict:
    """Return H2b(ii) under the doubled clip, from ``paired_changes.paired_change``.

    The inputs are the new weights. The labels and the level are the same as
    in the original verdict.
    """
    fields, verdict_2, _ = paired_change(
        low_2,
        high_2,
        config,
        PRIMARY_LEVEL,
        (system, "h2b-library-change", f"{rho:g}"),
        "mean_change",
        mc_error=True,
    )
    return with_counts(
        part_entry(
            original["mean_change"],
            original["ci"],
            original["verdict"],
            fields["mean_change"],
            fields["ci"],
            verdict_2,
            n_clipped,
        ),
        fields["n_failed_resamples"],
    )


# Orchestration.
def part_names(results: dict) -> dict[str, list[str]]:
    """Return the parts of each tier-A or tier-B criterion in ``results``.

    The parts are in the order of the report.
    """
    names: dict[str, list[str]] = {}
    if "H1b" in results:
        names["H1b"] = ["PLP"]
    if "H2a" in results:
        names["H2a"] = list(results["H2a"]["part_ii"])
    if "H2b" in results:
        names["H2b"] = ["noise", "library_change"]
    if "H2c" in results:
        names["H2c"] = [
            "A4_minus_A2",
            f"A4_minus_{results['H2c']['best_single']}",
        ]
    if "H2d" in results:
        names["H2d"] = ["A4_over_A3"]
    if "H2e" in results:
        names["H2e"] = list(results["H2e"]["by_noise"])
    if "H3c" in results:
        names["H3c"] = ["A5_over_A4"]
    return names


def _weights_at_ref(
    cell, config: StudyConfig, m_draws: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``w*(H_ref)`` of the test states of a sweep cell, doubled clip.

    The function also returns the number of clipped draws for each state,
    and the column of ``H_ref``.
    """
    m = cell.splits["test"].moments
    col = m.at(config.reference_horizon)
    return (
        oracle_weight(perturb_moments(m, col, m_draws))[:, col],
        clipped_draws(m.handled),
        col,
    )


def h2b_parts(
    original: dict,
    noise_cells: dict,
    library_cells: dict,
    config: StudyConfig,
    m_draws: int,
) -> dict:
    """Return H2b(i) and H2b(ii) under the doubled clip.

    The sweep cells have their own clip arrays.
    """
    levels = np.array(sorted(noise_cells))
    pieces = [_weights_at_ref(noise_cells[r], config, m_draws) for r in levels]
    system = noise_cells[min(noise_cells)].system
    noise = h2b_noise_part(
        original["noise"],
        np.column_stack([p[0] for p in pieces]),
        levels,
        config,
        system,
        int(sum(p[1].sum() for p in pieces)),
    )
    rho = config.core_noise
    wanted = [(rho, n) for n in H2B_LIBRARY_SIZES]
    old = original["library_change"]
    if old["mean_change"] is None:
        library = not_computed(
            f"the verdict itself is not computed ({old['reason']})"
        )
    else:
        low, high = (
            _weights_at_ref(library_cells[key], config, m_draws)
            for key in wanted
        )
        library = h2b_library_part(
            old,
            low[0],
            high[0],
            rho,
            config,
            system,
            int(low[1].sum() + high[1].sum()),
        )
    return hypothesis_entry({"noise": noise, "library_change": library})


def h2e_parts(original: dict, library_cells: dict, config: StudyConfig) -> dict:
    """Return H2e under the doubled clip: a bound on the median change.

    The bound comes from the counts of clipped states. This is tier B, so
    the code does not recompute a verdict.
    """
    ref = config.reference_horizon
    parts = {}
    for rho in H2E_NOISES:
        entry = original["by_noise"][f"{rho:g}"]
        wanted = [(rho, n) for n in H2E_LIBRARY_SIZES]
        if entry["median_change"] is None:
            parts[f"{rho:g}"] = not_computed(
                f"the verdict itself is not computed ({entry['reason']})",
                bound=True,
            )
            continue
        moments = [library_cells[key].splits["test"].moments for key in wanted]
        corr = [m.err_corr[:, m.at(ref)] for m in moments]
        counts = [clipped_draws(m.handled) for m in moments]
        diff = corr[1] - corr[0]
        if not np.all(np.isfinite(diff)):
            parts[f"{rho:g}"] = not_computed(
                "a per-state correlation is not finite", bound=True
            )
            continue
        n_changed = int(((counts[0] > 0) | (counts[1] > 0)).sum())
        parts[f"{rho:g}"] = bound_entry(
            entry["ci"],
            median_bound(diff, n_changed),
            int(counts[0].sum() + counts[1].sum()),
        )
    return hypothesis_entry(parts)
