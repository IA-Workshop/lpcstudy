"""Run every stage of the study for one system."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from lpcstudy.cells.handling_blocks import system_handling
from lpcstudy.cells.rules import fit_rules
from lpcstudy.cells.scoring import rule_weights, score_rules
from lpcstudy.cells.study import Study
from lpcstudy.cells.summaries import (
    km_curves,
    oracle_recovery,
    summarize_scores,
    weight_profiles,
)
from lpcstudy.config import StudyConfig
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.evaluation.library import build_library
from lpcstudy.hypotheses.gain_bound import gain_horizon_bound
from lpcstudy.hypotheses.h1.estimated_conditions import h1d_proxies
from lpcstudy.hypotheses.h1.horizon_law import h1c_horizon_law
from lpcstudy.hypotheses.h1.library_scaling import h1a_library_scaling
from lpcstudy.hypotheses.h1.seed_amplifier import h1b_seed_amplifier
from lpcstudy.hypotheses.h2.knob_response import h2b_knob_response
from lpcstudy.hypotheses.h2.learned_comparison import h2d_empirical_comparison
from lpcstudy.hypotheses.h2.noise_matching import h2e_noise_matching
from lpcstudy.hypotheses.h2.separation import h2a_separation
from lpcstudy.hypotheses.h2.state_dependence import h2c_state_dependence
from lpcstudy.hypotheses.h3.regimes import h3_regimes
from lpcstudy.hypotheses.identifiers import check_keys
from lpcstudy.hypotheses.noise_redundancy import qn_noise_redundancy
from lpcstudy.records import Cell, FittedRules, RuleScores
from lpcstudy.run.fingerprints import context_record, fitted_record
from lpcstudy.run.result_counts import collect_result_counts
from lpcstudy.run.sweeps import sweep_cells
from lpcstudy.run.totals import log_handling
from lpcstudy.sensitivity.ablation.block import ablation_block
from lpcstudy.sensitivity.error_clip import block
from lpcstudy.sensitivity.error_clip import flags
from lpcstudy.sensitivity.error_clip.inputs import ClipInputs
from lpcstudy.validation.convergence import convergence_check
from lpcstudy.validation.estimator_efficiency import (
    check_cramer_rao,
    v7_noise_scaling,
)
from lpcstudy.validation.gate import gate_status
from lpcstudy.validation.numerics import (
    check_integrator,
    check_jacobians,
    check_kaplan_meier,
)
from lpcstudy.validation.theorems import (
    cp_horizon_check,
    p1d_prime_verification,
    p2c_verification,
    v7_replacements,
)

LOG = logging.getLogger("lpcstudy")


def evaluate_split(
    cell: Cell, rules: FittedRules, config: StudyConfig, split: str = "test"
):
    """Return the weights and scores of the rules on one split of a cell."""
    data = cell.splits[split]
    weights = rule_weights(rules, data, cell.noise, config, cell.horizons)
    return weights, score_rules(
        weights, data, cell.horizons, config, config.primary_threshold
    )


@dataclass(frozen=True)
class SystemCells:
    """Hold the cells, the rules and the scores of one system."""

    core: Cell
    """The core cell: all splits and horizons, with evaluation draws."""
    rules: FittedRules
    """The rules fitted on the core cell."""
    weights: dict[str, np.ndarray]
    """Weight of each rule on the test split (dimensionless)."""
    scores: dict[str, RuleScores]
    """Score of each rule on the test split."""
    noise_cells: dict[float, Cell]
    """The noise sweep, by noise level ``rho``."""
    library_cells: dict[tuple[float, int], Cell]
    """The library sweep, by noise level and library size."""


def run_system(study: Study, system: str) -> dict:
    """Run stages (ii) to (iv) for one core system.

    The *validation gate* is the pass or fail summary of the mechanism
    checks. It is computed after the noise sweep, because V7 needs that
    sweep. If the gate fails, nothing is skipped. The results are marked
    provisional.

    The function returns results that JSON can serialize. The study also
    keeps the core cell and the fitted rules for the robustness stage.
    """
    cfg = study.config
    start = time.time()
    res: dict = {"context": context_record(study.context(system))}
    core = study.run_cell(
        system, cfg.core_noise, cfg.core_library, core=True, with_evals=True
    )
    res.update(_mechanism_checks(study, core))
    cells = _fit_and_sweep(study, core)
    res.update(_rule_results(cells, cfg))
    res["V7"] = v7_noise_scaling(cells.noise_cells, cfg)
    res["V7"]["invariant_mean_replacements"] = v7_replacements(
        cells.noise_cells
    )
    _set_gate(system, res)
    res.update(_hypothesis_results(study, cells))
    check_keys(res)
    res["clip_sensitivity"] = _clip_sensitivity(cells, res, cfg)
    res["handling"] = system_handling(study, system, collect_result_counts(res))
    log_handling(system, res["handling"])
    if study.dump is not None:
        _write_dump(study, cells)
    res["seconds"] = time.time() - start
    study.core_cells[system] = core
    study.fitted[system] = cells.rules
    LOG.info("%s finished in %.0fs", system, res["seconds"])
    return res


def _fit_and_sweep(study: Study, core: Cell) -> SystemCells:
    """Fit and score the rules on the core cell, then compute the sweeps."""
    rules = fit_rules([core], study.config)
    study.handling.record_rules(core.system, core, rules)
    weights, scores = evaluate_split(core, rules, study.config)
    return SystemCells(core, rules, weights, scores, *sweep_cells(study, core))


def _rule_results(cells: SystemCells, cfg: StudyConfig) -> dict[str, dict]:
    """Return the fitted rules, their scores and their weights by horizon."""
    core, scores = cells.core, cells.scores
    return {
        "fitted": fitted_record(core, cells.rules, cfg),
        "scores": summarize_scores(scores, core.horizons, cfg),
        "km_curves": km_curves(scores, cfg.horizon_max),
        "weight_profile": weight_profiles(core, cfg),
    }


def _clip_sensitivity(cells: SystemCells, res: dict, cfg: StudyConfig) -> dict:
    """Return and log how far each verdict moves if the clip level doubles.

    The block is reported next to the verdicts. It changes none of them and
    draws no random number.
    """
    result = block.clip_sensitivity_block(
        ClipInputs(
            cells.core,
            cells.rules,
            cells.weights,
            cells.scores,
            cells.noise_cells,
            cells.library_cells,
            res,
            cfg,
        )
    )
    flags.log_flags(cells.core.system, result)
    return result


def _mechanism_checks(study: Study, core: Cell) -> dict[str, dict]:
    """Return the checks V1-V6 and the P2(c) and P1(d') verifications."""
    cfg, ctx, system = study.config, core.ctx, core.system
    library = build_library(
        ctx, cfg.core_noise, cfg.core_library, cfg.horizon_max
    )
    eval_noise = study.unit_noise(ctx, "test", "eval", 1, ctx.embed_dim)
    verify_noise = study.unit_noise(ctx, "test", "verify", 1, cfg.horizon_max)
    checks = {
        **check_jacobians(ctx),
        **check_cramer_rao(ctx),
        **check_kaplan_meier(),
        **check_integrator(ctx),
        **cp_horizon_check(study, core, library, eval_noise, verify_noise),
        "convergence": convergence_check(study, core),
        "estimators": _estimator_entries(study, system),
    }
    LOG.info(
        "%s validation (V1-V6; the gate is set after V7): %s", system, checks
    )
    # Verification, not validation: it is reported only and is not in the gate.
    verification = {
        "P2c": p2c_verification(study, core, library),
        "P1d_prime": p1d_prime_verification(study, core),
    }
    return {"validation": checks, "verification": verification}


def _estimator_entries(study: Study, system: str) -> dict:
    """Return the entries of the estimator log that belong to a system."""
    log = study.estimator_log
    return {k: v for k, v in log.items() if k.startswith(f"({system!r},")}


def _set_gate(system: str, res: dict) -> None:
    """Set the validation gate in ``res`` in place (V7 needs E1)."""
    gate = gate_status(res["validation"], res["V7"])
    res["validation"]["gate"] = gate
    if not gate["gate_pass"]:
        LOG.warning(
            "%s: VALIDATION GATE FAILED %s; results are flagged as provisional",
            system,
            gate,
        )
    LOG.info("%s validation gate: %s", system, gate)


def _hypothesis_results(study: Study, cells: SystemCells) -> dict[str, dict]:
    """Return every hypothesis result and the reported estimates."""
    cfg = study.config
    core, rules, scores = cells.core, cells.rules, cells.scores
    return {
        **_h1_results(study, cells),
        "H1d": h1d_proxies(core, rules, cfg),
        "Q-N": qn_noise_redundancy(core, rules, cfg, dump=study.dump),
        **_h2_results(cells, cfg),
        "gain_bound": gain_horizon_bound(core, cfg),
        **h3_regimes(core, rules, scores, cfg),
        "oracle_recovery": oracle_recovery(scores, cfg),
        "ablation": _ablation_results(cells, cfg),
    }


def _h1_results(study: Study, cells: SystemCells) -> dict[str, dict]:
    """Return H1a to H1c, and give their arrays to the state dump."""
    cfg, core, dump = study.config, cells.core, study.dump
    h1a_arrays: dict | None = None if dump is None else {}
    h1c_arrays: dict | None = None if dump is None else {}
    results = {
        "H1a": h1a_library_scaling(
            cells.library_cells, cfg, capture=h1a_arrays
        ),
        "H1b": h1b_seed_amplifier(core, cfg),
        "H1c": h1c_horizon_law(core, cfg, capture=h1c_arrays),
    }
    if dump is not None:  # Copies, for the dump only (WU-0003.7c).
        dump.record_extra(
            core.system,
            {
                **{f"h1a/{k}": v for k, v in h1a_arrays.items()},
                **{f"h1c/{k}": v for k, v in h1c_arrays.items()},
            },
        )
    return results


def _h2_results(cells: SystemCells, cfg: StudyConfig) -> dict[str, dict]:
    """Return H2a to H2e."""
    core, scores, system = cells.core, cells.scores, cells.core.system
    calibration = core.splits["calibration"]
    return {
        "H2a": h2a_separation(core, cfg),
        "H2b": h2b_knob_response(cells.noise_cells, cells.library_cells, cfg),
        "H2c": h2c_state_dependence(scores, calibration, cfg, system),
        "H2d": h2d_empirical_comparison(scores, cfg, system),
        "H2e": h2e_noise_matching(cells.library_cells, cfg),
    }


def _ablation_results(cells: SystemCells, cfg: StudyConfig) -> dict:
    """Return and log the ablation estimates, which have no verdict.

    They read the fitted rules and the test scores. They draw only from their
    own bootstrap labels and from new Q-N generators, so no other result
    changes.
    """
    result = ablation_block(cells.core, cells.rules, cells.scores, cfg)
    seconds = sum(
        part["seconds"]
        for part in result.values()
        if isinstance(part, dict) and "seconds" in part
    )
    LOG.info("%s ablation rows in %.1fs", cells.core.system, seconds)
    return result


def _write_dump(study: Study, cells: SystemCells) -> None:
    """Write the state dump of one system (opt-in, WU-0003.7b).

    Nothing in the run reads the file.
    """
    system = cells.core.system
    arrays = study.dump.collect(
        system,
        cells.core,
        cells.rules,
        cells.weights,
        cells.scores,
        cells.noise_cells,
        cells.library_cells,
        study.config,
    )
    path = study.out_dir / "states" / f"{system}.npz"
    size = StateDump.write(path, arrays)
    LOG.info(
        "%s state dump: %d arrays, %d bytes, %s",
        system,
        len(arrays),
        size,
        path,
    )
