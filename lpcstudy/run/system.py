"""Run every stage of the study for one system."""

from __future__ import annotations

import logging
import time

import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.digests import array_digest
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
from lpcstudy.data.context import SystemContext
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.evaluation.library import build_library
from lpcstudy.evaluation.moments import CORRELATION_FIELDS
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
from lpcstudy.records import Cell, FittedRules, RuleScores, SplitData
from lpcstudy.run.totals import collect_result_counts, log_handling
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


def _sweep_subset(cell: Cell, config: StudyConfig) -> Cell:
    """Return the core cell on the test-sweep states and evaluation horizons.

    The noise and library sweeps use the test split of the core cell again.
    They use only its first ``n_test_sweep`` states and only the evaluation
    horizons, so all sweep cells have the same shape.
    """
    rows = np.arange(config.n_test_sweep)
    cols = np.array(config.eval_horizons) - 1
    test = cell.splits["test"]
    m = test.moments.subset(rows)
    for attr in (
        "mean_cp",
        "mean_plp",
        "sq_cp",
        "sq_plp",
        "cross",
        *CORRELATION_FIELDS,
    ):
        if getattr(m, attr) is not None:  # The correlation fields are optional.
            setattr(m, attr, getattr(m, attr)[:, cols])
    m.horizons = np.array(config.eval_horizons)
    ev = test.evals.subset(rows)
    for attr in ("cp_err", "plp_err", "verify_noise", "gain_proxy"):
        setattr(ev, attr, getattr(ev, attr)[:, :, cols])
    ev.horizons = np.array(config.eval_horizons)
    return Cell(
        system=cell.system,
        noise=cell.noise,
        library_size=cell.library_size,
        label=cell.label,
        setup=cell.setup,
        splits={"test": SplitData(m, ev)},
        oracles={"test": cell.oracles["test"].subset(rows)},
        horizons=np.array(config.eval_horizons),
    )


def evaluate_split(
    cell: Cell, rules: FittedRules, config: StudyConfig, split: str = "test"
):
    """Return the weights and scores of the rules on one split of a cell."""
    data = cell.splits[split]
    weights = rule_weights(rules, data, cell.noise, config, cell.horizons)
    return weights, score_rules(
        weights, data, cell.horizons, config, config.primary_threshold
    )


def context_record(ctx: SystemContext) -> dict:
    """Return ``ctx.meta`` plus the digests of the whitening chain.

    A *digest* is a short fingerprint of the exact bytes of an array. The
    whitening matrices depend on the BLAS kernel (the linear-algebra
    library) of the host. The four digests help find where two computers
    differ:

    * ``state_mean_digest`` differs before BLAS: in the trajectory or in the
      NumPy reduction.
    * ``cov_digest`` differs in the covariance product (the BLAS kernel).
    * ``whiten_digest`` or ``unwhiten_digest`` alone differs in ``eigh``
      (the eigenvalue solver) or in the 3 x 3 products.

    ``ctx.meta`` does not change, because the log and the cached context
    share it.

    Parameters
    ----------
    ctx : SystemContext
        The system context (``state_mean``, ``state_cov``, ``whiten`` and
        ``unwhiten`` are float64 arrays).

    Returns
    -------
    dict
        A new dict: the meta entries, then ``state_mean_digest``,
        ``cov_digest``, ``whiten_digest`` and ``unwhiten_digest`` (see
        ``digests.array_digest``).
    """
    return {
        **ctx.meta,
        "state_mean_digest": array_digest(ctx.state_mean),
        "cov_digest": array_digest(ctx.state_cov),
        "whiten_digest": array_digest(ctx.whiten),
        "unwhiten_digest": array_digest(ctx.unwhiten),
    }


def fitted_record(core: Cell, rules: FittedRules, cfg: StudyConfig) -> dict:
    """Build the ``fitted`` block of a system: its fitted rules and their fits.

    The rules A3 (learned allocator) and A5 (regime lookup) are those of
    v3, section 5. The first six entries are the original entries. Four more
    leaves, with no random draw, let a reader compare two runs and find a
    difference:

    * ``nfev`` and ``status`` in each proxy entry: the result of
      ``least_squares``, which shows where a fit stopped at a tolerance.
    * ``a5_leaf_digest``: the SHA-256 of the C-order bytes of the A5 tree
      leaf ID (int64) of each (state, draw) of the calibration split, then
      the test split. The IDs come from the profiles that production gives.
    * ``allocator_digest``: the SHA-256 of the weights of the A3 allocator
      network (``TrainedNetwork.weights_digest``).

    Parameters
    ----------
    core : Cell
        The core cell: its calibration and test evaluation draws and its
        noise level.
    rules : FittedRules
        The rules fitted on it.
    cfg : StudyConfig
        Configuration: ``reference_horizon`` and ``steps_per_lyapunov``.

    Returns
    -------
    dict
        The ``fitted`` block, which JSON can serialize.
    """
    profiles = [
        deployable_profile(
            core.splits[split].evals,
            rules.proxies,
            core.noise,
            cfg.steps_per_lyapunov,
        )
        for split in ("calibration", "test")
    ]
    return {
        "analog_proxy": vars(rules.proxies.analog),
        "estimation_proxy": vars(rules.proxies.estimation),
        "nu_cap": rules.proxies.nu_cap,
        "chosen_K": rules.chosen_regimes,
        "regime_weights_href": {
            str(k): r.weights[:, cfg.reference_horizon - 1].tolist()
            for k, r in rules.regimes.items()
        },
        "regime_horizons_km_lyapunov": {
            str(k): (r.horizons_km / cfg.steps_per_lyapunov).tolist()
            for k, r in rules.regimes.items()
        },
        "a5_leaf_digest": rules.regimes[rules.chosen_regimes].leaf_digest(
            *profiles
        ),
        "allocator_digest": rules.predictor.network.weights_digest(),
    }


def run_system(study: Study, system: str) -> dict:
    """Run stages (ii) to (iv) for one core system.

    The *validation gate* is the pass or fail summary of the mechanism
    checks. It is computed after the noise sweep, because V7 needs that
    sweep. It is set before ``check_keys`` and before a result is written.
    If the gate fails, nothing is skipped. The results are marked
    provisional.

    Parameters
    ----------
    study : Study
        Study object.
    system : str
        System name.

    Returns
    -------
    dict
        Results that JSON can serialize. The study also keeps the core cell
        and the fitted rules for the robustness stage.
    """
    cfg = study.config
    t0 = time.time()
    ctx = study.context(system)
    res: dict = {"context": context_record(ctx)}
    core = study.run_cell(
        system, cfg.core_noise, cfg.core_library, core=True, with_evals=True
    )
    res.update(_mechanism_checks(study, core))
    rules = fit_rules([core], cfg)
    study.handling.record_rules(system, core, rules)
    weights, scores = evaluate_split(core, rules, cfg)
    res["fitted"] = fitted_record(core, rules, cfg)
    res["scores"] = summarize_scores(scores, core.horizons, cfg)
    res["km_curves"] = km_curves(scores, cfg.horizon_max)
    res["weight_profile"] = weight_profiles(core, cfg)
    noise_cells, library_cells = _sweep_cells(study, core)
    res["V7"] = v7_noise_scaling(noise_cells, cfg)
    res["V7"]["invariant_mean_replacements"] = v7_replacements(noise_cells)
    _set_gate(system, res)
    res.update(
        _hypothesis_results(
            study, core, rules, scores, noise_cells, library_cells
        )
    )
    check_keys(res)
    # How far each verdict would move if the clip level doubled. It is
    # reported next to the verdicts, changes none of them and draws no random
    # number.
    res["clip_sensitivity"] = block.clip_sensitivity_block(
        ClipInputs(
            core, rules, weights, scores, noise_cells, library_cells, res, cfg
        )
    )
    flags.log_flags(system, res["clip_sensitivity"])
    res["handling"] = system_handling(study, system, collect_result_counts(res))
    log_handling(system, res["handling"])
    if study.dump is not None:
        _write_dump(
            study, core, rules, weights, scores, noise_cells, library_cells
        )
    res["seconds"] = time.time() - t0
    study.core_cells[system] = core
    study.fitted[system] = rules
    LOG.info("%s finished in %.0fs", system, res["seconds"])
    return res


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
        "estimators": {
            k: v
            for k, v in study.estimator_log.items()
            if k.startswith(f"({system!r},")
        },
    }
    LOG.info(
        "%s validation (V1-V6; the gate is set after V7): %s", system, checks
    )
    # Verification, not validation: it is reported only and is not in the gate.
    return {
        "validation": checks,
        "verification": {
            "P2c": p2c_verification(study, core, library),
            "P1d_prime": p1d_prime_verification(study, core),
        },
    }


def _sweep_cells(
    study: Study, core: Cell
) -> tuple[dict[float, Cell], dict[tuple[float, int], Cell]]:
    """Return the noise sweep and the library sweep.

    The levels share random numbers: the same noise draws are reused at every
    level, so that differences come from the knob, not luck. A cell that both
    sweeps contain is computed once.
    """
    cfg = study.config

    def sweep_cell(rho: float, size: int) -> Cell:
        """Run one cell of the sweeps, with no evaluation draws."""
        return study.run_cell(
            core.system, rho, size, core=False, with_evals=False
        )

    noise_cells = {cfg.core_noise: _sweep_subset(core, cfg)}
    for rho in cfg.noise_levels:
        if rho != cfg.core_noise:
            noise_cells[rho] = sweep_cell(rho, cfg.core_library)
    library_cells = {}
    for rho in cfg.library_sweep_noises:
        for size in cfg.library_sizes:
            shared = size == cfg.core_library and rho in noise_cells
            library_cells[(rho, size)] = (
                noise_cells[rho] if shared else sweep_cell(rho, size)
            )
    return noise_cells, library_cells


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


def _hypothesis_results(
    study: Study,
    core: Cell,
    rules: FittedRules,
    scores: dict[str, RuleScores],
    noise_cells: dict[float, Cell],
    library_cells: dict[tuple[float, int], Cell],
) -> dict[str, dict]:
    """Return every hypothesis result and the reported estimates."""
    cfg, system = study.config, core.system
    res: dict[str, dict] = {}
    h1a_capture: dict | None = None if study.dump is None else {}
    res["H1a"] = h1a_library_scaling(library_cells, cfg, capture=h1a_capture)
    res["H1b"] = h1b_seed_amplifier(core, cfg)
    h1c_capture: dict | None = None if study.dump is None else {}
    res["H1c"] = h1c_horizon_law(core, cfg, capture=h1c_capture)
    if study.dump is not None:  # Copies, for the dump only (WU-0003.7c).
        study.dump.record_extra(
            system,
            {
                **{f"h1a/{k}": v for k, v in h1a_capture.items()},
                **{f"h1c/{k}": v for k, v in h1c_capture.items()},
            },
        )
    res["H1d"] = h1d_proxies(core, rules, cfg)
    res["Q-N"] = qn_noise_redundancy(core, rules, cfg, dump=study.dump)
    res["H2a"] = h2a_separation(core, cfg)
    res["H2b"] = h2b_knob_response(noise_cells, library_cells, cfg)
    res["H2c"] = h2c_state_dependence(
        scores, core.splits["calibration"], cfg, system
    )
    res["H2d"] = h2d_empirical_comparison(scores, cfg, system)
    res["H2e"] = h2e_noise_matching(library_cells, cfg)
    res["gain_bound"] = gain_horizon_bound(core, cfg)
    res.update(h3_regimes(core, rules, scores, cfg))
    res["oracle_recovery"] = oracle_recovery(scores, cfg)
    # The ablation estimate rows, with no verdict. They read the fitted rules
    # and the test scores. They draw only from their own bootstrap labels and
    # from new Q-N generators, so no result above changes.
    res["ablation"] = ablation_block(core, rules, scores, cfg)
    LOG.info(
        "%s ablation rows in %.1fs",
        system,
        sum(
            part["seconds"]
            for part in res["ablation"].values()
            if isinstance(part, dict) and "seconds" in part
        ),
    )
    return res


def _write_dump(
    study: Study,
    core: Cell,
    rules: FittedRules,
    weights: dict[str, np.ndarray],
    scores: dict[str, RuleScores],
    noise_cells: dict[float, Cell],
    library_cells: dict[tuple[float, int], Cell],
) -> None:
    """Write the state dump of one system (opt-in, WU-0003.7b).

    Nothing in the run reads the file.
    """
    arrays = study.dump.collect(
        core.system,
        core,
        rules,
        weights,
        scores,
        noise_cells,
        library_cells,
        study.config,
    )
    path = study.out_dir / "states" / f"{core.system}.npz"
    size = StateDump.write(path, arrays)
    LOG.info(
        "%s state dump: %d arrays, %d bytes, %s",
        core.system,
        len(arrays),
        size,
        path,
    )
