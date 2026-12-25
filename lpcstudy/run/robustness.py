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
    ref = config.reference_horizon - 1
    part_ii = h2a["part_ii"]
    out = {
        "H1b": h1b_seed_amplifier(cell, config),
        "H2a_median_range": h2a["median_range"],
        "H2a_partial_corr_zero": part_ii["zero"]["partial_corr"],
        "H2a_partial_corr_interior": part_ii["interior"]["partial_corr"],
        "A4_vs_A2_relative": h2c["A4_minus_A2"]["relative"],
        "A4_over_A3": float(scores["A4"].mse[ref] / scores["A3"].mse[ref]),
        "A5_regret_ratio": _regime_regret_ratio(cell, rules, config),
        "chosen_K": rules.chosen_regimes,
        "mse_href": {k: float(v.mse[ref]) for k, v in scores.items()},
    }
    check_keys(out)
    return out


def _regime_regret_ratio(
    cell: Cell, rules: FittedRules, config: StudyConfig
) -> float:
    """Return the regret ratio of rule A5 at the reference horizon."""
    test = cell.splits["test"]
    profile = deployable_profile(
        test.evals, rules.proxies, cell.noise, config.steps_per_lyapunov
    )
    return regime_regret(
        rules.regimes[rules.chosen_regimes],
        profile,
        test.moments,
        config.reference_horizon - 1,
    )[1]


def _finite_growth_rates(study: Study, cell: Cell, size: float) -> np.ndarray:
    """Return the growth rate of perturbations of a finite size.

    ``size`` is the size of the perturbations (units of ``sigma_x``). The
    result has one rate for each test state (per step).
    """
    cfg, ctx = study.config, cell.ctx
    # A new generator for each call, with no scale in the label. So each
    # scale uses the same directions (common random numbers across scales).
    growth = make_finite_growth(
        cell.setup.model_step,
        ctx.spec.observed_index,
        ctx.obs_scale,
        ctx.unwhiten,
        cfg.steps_per_lyapunov,
        cfg.perturbation_dirs,
        make_rng(cfg.seed, cell.system, "finite-growth"),
    )
    states = ctx.eval_states[ctx.split_indices["test"]]
    return np.concatenate(
        [
            np.asarray(growth(jnp.asarray(states[i : i + 200]), size))
            for i in range(0, len(states), 200)
        ]
    )


def _perturbation_scale_variant(study: Study, cell: Cell, scale: float) -> dict:
    """Do the growth-rate part of H2a again with a finite-size growth rate.

    The usual growth rate ``Lambda`` is for infinitesimal perturbations.
    ``Lambda_fin`` uses perturbations of size ``scale * rho``. The variant
    shows if the result of H2a (v3, section 2) depends on this choice.

    The function computes only H2a(ii) again, from the core cell. H2a(i),
    the range of ``w*`` over the horizons, uses no growth rate. The rule A5
    also reads a growth rate, but the function does not fit A5 again.
    Methods v2, section E7, says that each variant runs the core cell again.
    This variant does not.

    The result has the partial correlations with their intervals, and the
    correlation of ``Lambda_fin`` with the linear growth rate of the oracle.
    """
    growth = _finite_growth_rates(study, cell, scale * cell.noise)
    linear_growth = cell.oracles["test"].growth
    parts = _separation_part_ii(study.config, cell, growth)
    return {
        "scale_times_rho": scale,
        "H2a_partial_corr_zero_fin": parts["zero"]["partial_corr"],
        "H2a_partial_corr_interior_fin": parts["interior"]["partial_corr"],
        "ci_zero": parts["zero"]["ci"],
        "ci_interior": parts["interior"]["ci"],
        "corr_fin_vs_linear": float(np.corrcoef(growth, linear_growth)[0, 1]),
    }


def _separation_part_ii(
    cfg: StudyConfig, cell: Cell, growth: np.ndarray
) -> dict[str, dict]:
    """Return the two parts of H2a(ii) with a different growth rate.

    The statistic and the index sets are those of H2a(ii). The generator
    labels are those of ``h2a_separation``, so the resamples are shared.
    """
    m = cell.splits["test"].moments
    seeds = np.column_stack(
        [np.log(m.analog_seed / cell.noise), np.log(m.est_seed / cell.noise)]
    )
    return h2a_part_ii(
        oracle_weight(m)[:, m.at(cfg.reference_horizon)],
        growth * cfg.steps_per_lyapunov,
        seeds,
        n_resamples=cfg.bootstrap_resamples,
        block=cfg.bootstrap_block,
        seed=make_rng(cfg.seed, cell.system, "h2a-two-part"),
        level=PRIMARY_LEVEL,
    )["part_ii"]


def robustness_dimensions(
    cfg: StudyConfig, state_dim: int
) -> tuple[list[int], list[int]]:
    """Split the robustness dimensions into those to run and those to skip.

    A variant needs a positive number ``d - state_dim`` of chi-square degrees
    of freedom, for the goodness-of-fit threshold. So a dimension ``d`` is
    kept if ``d > state_dim``. The base dimension ``cfg.embedding_dim`` is
    the base cell. It is not a variant and not a skip.

    Returns ``(kept, skipped)``, each in the configured order.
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

    The result maps each variant label to its summary statistics.
    """
    cfg = study.config
    core, rules = study.core_cells[system], study.fitted[system]
    out: dict = {"base": _variant_summary(core, rules, cfg)}
    for label, change in _list_variants(study, system).items():
        out[label] = _run_variant(study, system, label, change)
    for scale in cfg.perturbation_scales:
        out[f"Lambda_fin(eps={scale:g}rho)"] = _perturbation_scale_variant(
            study, core, scale
        )
    return out


def _list_variants(study: Study, system: str) -> dict[str, dict]:
    """Return the changed setting of each variant that computes a new cell.

    The function counts and reports each dimension that it skips.
    """
    cfg = study.config
    kept, skipped = robustness_dimensions(cfg, study.context(system).spec.dim)
    for d in skipped:
        study.handling.record_skipped_variant(system, f"D={d}")
    if skipped:
        LOG.warning(
            "robustness %s: skipped_variants = %d (%s): dimension not above "
            "the state dimension, zero chi-square degrees of freedom",
            system,
            len(skipped),
            ", ".join(f"D={d}" for d in skipped),
        )
    return {
        **{f"D={d}": {"embed_dim": d} for d in kept},
        **{f"k={k}": {"n_analogs": k} for k in cfg.analog_counts if k != 1},
        **{f"misspec={p:g}": {"misspec": p} for p in cfg.misspec_levels},
    }


def _run_variant(study: Study, system: str, label: str, change: dict) -> dict:
    """Compute the core cell with one changed setting, and return its summary.

    If the variant fails, the function counts the failure and returns the
    error text.
    """
    cfg = study.config
    try:
        cell = study.run_cell(
            system,
            cfg.core_noise,
            cfg.core_library,
            core=True,
            with_evals=True,
            label=label,
            **change,
        )
        rules = fit_rules([cell], cfg)
        study.handling.record_rules(system, cell, rules)
        return _variant_summary(cell, rules, cfg)
    except Exception as exc:  # noqa: BLE001 - a failed variant is reported.
        LOG.exception("variant %s failed", label)
        # Counted in handling.failed_variants.
        study.handling.record_failed_variant(system, label)
        return {"error": repr(exc)}
