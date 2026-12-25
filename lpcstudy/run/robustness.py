"""Repeat the main measurements with one setting changed at a time."""

from __future__ import annotations

import logging

import jax.numpy as jnp
import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import regime_regret
from lpc.blend.weight import oracle_weight
from lpc.conditions.instability import make_finite_growth
from lpc.randomness import make_rng
from lpcstudy.acceptance import PRIMARY_LEVEL
from lpcstudy.cells.rules import fit_rules
from lpcstudy.cells.study import Study
from lpcstudy.config import StudyConfig

from lpcstudy.hypotheses.h1.seed_amplifier import h1b_seed_amplifier
from lpcstudy.hypotheses.h2.separation import h2a_part_ii, h2a_separation
from lpcstudy.hypotheses.h2.state_dependence import h2c_state_dependence
from lpcstudy.hypotheses.identifiers import check_keys
from lpcstudy.records import Cell, FittedRules
from lpcstudy.run.system import evaluate_split

LOG = logging.getLogger("lpcstudy")


def _variant_summary(
    cell: Cell, rules: FittedRules, config: StudyConfig
) -> dict:
    """Return the main statistics of a robustness variant."""
    _, scores = evaluate_split(cell, rules, config)
    h2a = h2a_separation(cell, config)
    h2c = h2c_state_dependence(
        scores, cell.splits["calibration"], config, cell.system
    )
    profile = deployable_profile(
        cell.splits["test"].evals,
        rules.proxies,
        cell.noise,
        config.steps_per_lyapunov,
    )
    regret = regime_regret(
        rules.regimes[rules.chosen_regimes],
        profile,
        cell.splits["test"].moments,
        config.reference_horizon - 1,
    )[1]
    ref = config.reference_horizon - 1
    out = {
        "H1b": h1b_seed_amplifier(cell, config),
        "H2a_median_range": h2a["median_range"],
        "H2a_partial_corr_zero": h2a["part_ii"]["zero"]["partial_corr"],
        "H2a_partial_corr_interior": h2a["part_ii"]["interior"]["partial_corr"],
        "A4_vs_A2_relative": h2c["A4_minus_A2"]["relative"],
        "A4_over_A3": float(scores["A4"].mse[ref] / scores["A3"].mse[ref]),
        "A5_regret_ratio": regret,
        "chosen_K": rules.chosen_regimes,
        "mse_href": {k: float(v.mse[ref]) for k, v in scores.items()},
    }
    check_keys(out)
    return out


def _perturbation_scale_variant(
    study: Study, cell: Cell, rules: FittedRules, scale: float
) -> dict:
    """Do the growth-rate part of H2a again with a finite-size growth rate.

    The usual growth rate ``Lambda`` is for infinitesimal perturbations.
    Here ``Lambda_fin`` replaces it. ``Lambda_fin`` uses perturbations of
    size ``scale * rho``. The variant shows if the result of H2a,
    "Separation: once the seeds are fixed, w* does not depend on horizon or
    instability" (v3, section 2), depends on this choice.

    The function computes only H2a(ii) again. H2a(i), the range of ``w*``
    over the horizons, uses no growth rate, so it cannot change. The rule A5
    also reads a growth rate, but the function does not fit A5 again with
    ``Lambda_fin``. Methods v2, section E7, says that each variant runs the
    core cell again. This variant does not.

    Parameters
    ----------
    study : Study
        The study.
    cell, rules : Cell, FittedRules
        The core cell and its fitted rules. The function does not use
        ``rules``.
    scale : float
        Perturbation size, as a multiple of ``rho`` (dimensionless).

    Returns
    -------
    dict
        The partial correlations of H2a(ii) with ``Lambda_fin``, their
        intervals, and the correlation of ``Lambda_fin`` with the linear
        growth rate of the oracle.
    """
    cfg = study.config
    ctx = cell.ctx
    window = cfg.steps_per_lyapunov
    eps = scale * cell.noise
    # A new generator for each call, with no scale in the label. So each
    # scale uses the same directions (common random numbers across scales).
    fin = make_finite_growth(
        cell.setup.model_step,
        ctx.spec.observed_index,
        ctx.obs_scale,
        ctx.unwhiten,
        window,
        cfg.perturbation_dirs,
        make_rng(cfg.seed, cell.system, "finite-growth"),
    )
    test = cell.splits["test"]
    true_states = ctx.eval_states[ctx.split_indices["test"]]
    oracle_growth = np.concatenate(
        [
            np.asarray(fin(jnp.asarray(true_states[i : i + 200]), eps))
            for i in range(0, len(true_states), 200)
        ]
    )
    m = test.moments
    w_ref = oracle_weight(m)[:, m.at(cfg.reference_horizon)]
    seeds = np.column_stack(
        [np.log(m.analog_seed / cell.noise), np.log(m.est_seed / cell.noise)]
    )
    # The same two-part statistic and index sets as H2a(ii), with Lambda_fin
    # for Lambda_tilde: the generator labels are those of
    # h2.h2a_separation, so the resamples are shared.
    two = h2a_part_ii(
        w_ref,
        oracle_growth * window,
        seeds,
        n_resamples=cfg.bootstrap_resamples,
        block=cfg.bootstrap_block,
        seed=make_rng(cfg.seed, cell.system, "h2a-two-part"),
        level=PRIMARY_LEVEL,
    )
    agreement = float(
        np.corrcoef(oracle_growth, cell.oracles["test"].growth)[0, 1]
    )
    return {
        "scale_times_rho": scale,
        "H2a_partial_corr_zero_fin": two["part_ii"]["zero"]["partial_corr"],
        "H2a_partial_corr_interior_fin": two["part_ii"]["interior"][
            "partial_corr"
        ],
        "ci_zero": two["part_ii"]["zero"]["ci"],
        "ci_interior": two["part_ii"]["interior"]["ci"],
        "corr_fin_vs_linear": agreement,
    }


def robustness_dimensions(
    cfg: StudyConfig, state_dim: int
) -> tuple[list[int], list[int]]:
    """Split the robustness dimensions into the dimensions to run and to skip.

    A variant needs a positive number ``d - state_dim`` of chi-square
    degrees of freedom. At ``d == state_dim``, the goodness-of-fit threshold
    has none. So the kept dimensions are those with ``d > state_dim``. The
    base dimension ``cfg.embedding_dim`` is the base cell. It is not a
    variant and not a skip.

    Parameters
    ----------
    cfg : StudyConfig
        Configuration: ``robustness_dims`` and ``embedding_dim``.
    state_dim : int
        Dimension of the system state (``spec.dim``).

    Returns
    -------
    tuple of list of int
        ``(kept, skipped)``, each in configured order. ``skipped`` holds the
        dimensions with ``d <= state_dim``.
    """
    candidates = [d for d in cfg.robustness_dims if d != cfg.embedding_dim]
    return [d for d in candidates if d > state_dim], [
        d for d in candidates if d <= state_dim
    ]


def run_robustness(study: Study, system: str) -> dict:
    """Run stage (v): the robustness variants at the core cell of one system.

    Each variant changes one setting and computes the main statistics
    again. The setting is the embedding dimension, the number of analogs,
    the model error, or the size of the growth perturbation. A variant that
    fails, or that is skipped, is counted and reported.

    Parameters
    ----------
    study : Study
        Study.
    system : str
        System name.

    Returns
    -------
    dict
        Maps each variant label to its summary statistics.
    """
    cfg = study.config
    out: dict = {
        "base": _variant_summary(
            study.core_cells[system], study.fitted[system], cfg
        )
    }
    variants: list[tuple[str, dict]] = []
    kept, skipped = robustness_dimensions(cfg, study.context(system).spec.dim)
    variants += [(f"D={d}", {"embed_dim": d}) for d in kept]
    for d in skipped:  # Counted and reported, never dropped.
        study.handling.record_skipped_variant(system, f"D={d}")
    if skipped:
        LOG.warning(
            "robustness %s: skipped_variants = %d (%s): dimension not above "
            "the state dimension, zero chi-square degrees of freedom",
            system,
            len(skipped),
            ", ".join(f"D={d}" for d in skipped),
        )
    variants += [
        (f"k={k}", {"n_analogs": k}) for k in cfg.analog_counts if k != 1
    ]
    variants += [(f"misspec={p:g}", {"misspec": p}) for p in cfg.misspec_levels]
    for label, kwargs in variants:
        try:
            cell = study.run_cell(
                system,
                cfg.core_noise,
                cfg.core_library,
                core=True,
                with_evals=True,
                label=label,
                **kwargs,
            )
            rules = fit_rules([cell], cfg)
            study.handling.record_rules(system, cell, rules)
            out[label] = _variant_summary(cell, rules, cfg)
        except Exception as exc:  # noqa: BLE001 - a failed variant is reported.
            LOG.exception("variant %s failed", label)
            # Counted in handling.failed_variants.
            study.handling.record_failed_variant(system, label)
            out[label] = {"error": repr(exc)}
    for scale in cfg.perturbation_scales:
        out[f"Lambda_fin(eps={scale:g}rho)"] = _perturbation_scale_variant(
            study, study.core_cells[system], study.fitted[system], scale
        )
    return out
