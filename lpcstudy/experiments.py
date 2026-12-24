"""Run the five stages of the study for each system and collect the results.

The study design is docs/study/proposal_and_methods_v3.md (v3). The module
runs one chaotic system at a time. It puts each result into one nested
dictionary, the content of ``results.json``. The validation checks V1 to V7
and the experiments E1 to E6 are those of v3, section 6. The stages are:

* Stage (i), generation of the dynamical system: ``Study.context``.
* Stage (ii), validation of the mechanism: :func:`run_system`, with V1 to
  V6, E1 and E2. The validation gate is not final before V7 (needs E1).
* Stage (iii), allocation and horizon tests: :func:`run_system` (E3, E4).
* Stage (iv), state abstraction and benchmarks: :func:`run_system` (E5).
* Stage (v), robustness: :func:`run_robustness`.

``pipeline`` builds the cells and fits the rules. ``h1`` to ``h3`` test
the hypotheses, ``validation`` does the mechanism checks, and ``__main__`` calls
this module. Each count of a clipped, replaced or dropped case goes into the
``handling`` block of the results and into WARNING lines of the run log.
Read ``pipeline`` first: ``Study``, ``Cell`` and ``FittedRules`` come from it.
"""

from __future__ import annotations

import logging
import time

import jax.numpy as jnp
import numpy as np

from .criteria import PRIMARY_LEVEL
from .gain_bound import gain_horizon_bound, p1d_prime_check
from .h1 import (
    h1a_library_scaling,
    h1b_seed_amplifier,
    h1c_horizon_law,
    h1d_proxies,
)
from .h2 import (
    h2a_part_ii,
    h2a_separation,
    h2b_knob_response,
    h2c_state_dependence,
    h2d_empirical_comparison,
    h2e_noise_matching,
)
from .h3 import h3_regimes
from .qn import qn_noise_redundancy
from .summaries import (
    km_curves,
    oracle_recovery,
    summarize_scores,
    weight_profiles,
)
from .v7 import v7_noise_scaling
from . import clip_sensitivity
from .ablation import ablation_block
from .allocation import deployable_profile, regime_regret
from .config import StudyConfig
from .data import SPLITS, SystemContext, make_rng
from .dynamics import make_finite_growth
from .dump import StateDump, entry_names, v4_arrays
from .embedding import delay_vectors
from .ensemble import (
    CORRELATION_FIELDS,
    DRAW_COLUMN,
    DRAW_COUNTERS,
    ENTRY_COUNTERS,
    AnalogLibrary,
    forecast_draws,
)
from .identifiers import check_keys
from .oracle import oracle_weight
from .handling import (
    ALL_COUNTERS,
    COUNTER_DENOMINATOR,
    HANDLING_SCHEMA,
    check_record,
)
from .pipeline import Study
from .records import Cell, FittedRules, RuleScores, SplitData
from .rules import fit_rules
from .scoring import rule_weights, score_rules
from .provenance import array_digest
from .validation import (
    check_cp_horizon,
    check_cramer_rao,
    check_integrator,
    check_jacobians,
    check_kaplan_meier,
    check_p2_bound,
    gate_status,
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


def convergence_check(study: Study, cell: Cell) -> dict:
    """Do check V4: the convergence of the oracle weight in the draw count M.

    For each draw count ``M``, a bootstrap resamples the draws with
    replacement and recomputes the best weight ``w*(H_ref)``. The check
    reports the half-width of its 95% interval. The check passes if the
    median half-width is at most 0.05 at the ``M`` of the study.

    Parameters
    ----------
    study : Study
        Study: the configuration and the noise generators.
    cell : Cell
        Core cell.

    Returns
    -------
    dict
        For each ``M``, the median half-width and the mean deviation from
        the estimate at the largest ``M`` (dimensionless). Also ``used_M``
        and ``pass``. The handling counts of the forecasts go to the study
        under the ID ``V4-convergence``, not to this dict. Both errors at
        ``H_ref`` count there.
    """
    cfg = study.config
    cp, plp, extra = _v4_forecasts(study, cell)
    # The production errors, then those at 2 and 4 LT for the dump only.
    curves = [(cp, plp)]
    if extra is not None:
        curves += list(zip(extra["cp"], extra["plp"]))
    references = [_v4_weight(c, p) for c, p in curves]
    # One random stream for the whole loop over M.
    rng = make_rng(cfg.seed, cell.system, "V4-convergence")
    out: dict = {}
    dumped: dict[str, list] = {"w_hat": [], "half_width": [], "signed_dev": []}
    for m_draws in cfg.convergence_draws:
        resamples = rng.integers(0, m_draws, (200, m_draws))
        weights = [
            _v4_weight(c[:, :m_draws], p[:, :m_draws]) for c, p in curves
        ]
        halves = [_v4_half_width(c, p, resamples) for c, p in curves]
        deviations = [w - ref for w, ref in zip(weights, references)]
        out[str(m_draws)] = {
            "median_half_width": float(np.median(halves[0])),
            "mean_abs_dev_from_max": float(np.mean(np.abs(deviations[0]))),
        }
        dumped["w_hat"].append(np.column_stack(weights))
        dumped["half_width"].append(np.column_stack(halves))
        dumped["signed_dev"].append(np.column_stack(deviations))
    if extra is not None:
        study.dump.record_v4(
            cell.system,
            {
                "M": np.array(cfg.convergence_draws),
                "horizons": extra["horizons"],
                **{k: np.stack(v) for k, v in dumped.items()},
                "w_ref": np.column_stack(references),
                "extra_href_equal": extra["href_equal"],
                "extra_href_diff": extra["href_diff"],
                "extra_handled": extra["handled"],
                "extra_clip_entries": extra["clip_entries"],
                "extra_clip_entry_names": entry_names(),
            },
        )
    used = out.get(str(cfg.n_oracle_draws))
    out["used_M"] = cfg.n_oracle_draws
    out["pass"] = bool(used is not None and used["median_half_width"] <= 0.05)
    return out


def _v4_weight(cp: np.ndarray, plp: np.ndarray) -> np.ndarray:
    """Return the best weight per state from per-draw errors ``(n, M)``.

    The clip to [0, 1] is the definition of the admissible weight (P1), and
    1e-300 is the floor of ``oracle_weight``. Neither is counted here
    (DEF-0001, J). The errors come from ``forecast_draws``, whose clips are
    counted in the V4-convergence block.
    """
    num = np.mean(plp * (plp - cp), axis=-1)
    den = np.mean((cp - plp) ** 2, axis=-1)
    return np.clip(num / np.maximum(den, 1e-300), 0, 1)


def _v4_half_width(
    cp: np.ndarray, plp: np.ndarray, resamples: np.ndarray
) -> np.ndarray:
    """Return the half-width of the 95% bootstrap interval per state."""
    boots = np.stack([_v4_weight(cp[:, idx], plp[:, idx]) for idx in resamples])
    return 0.5 * (
        np.percentile(boots, 97.5, axis=0) - np.percentile(boots, 2.5, axis=0)
    )


def _v4_forecasts(
    study: Study, cell: Cell
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Forecast the V4 draws at ``H_ref`` and record their handling counts.

    Returns
    -------
    tuple
        The CP and PLP errors ``(n, M)``, and the second forecast at ``H_ref``,
        2 and 4 Lyapunov times that only the state dump uses (None without a
        dump).
    """
    cfg, ctx = study.config, cell.ctx
    n = min(cfg.convergence_states, cfg.n_test)
    noise = study.unit_noise(
        ctx, "test", "convergence", max(cfg.convergence_draws), ctx.embed_dim
    )[:n]
    library = AnalogLibrary.build(
        ctx, cell.noise, cell.library_size, cfg.horizon_max
    )
    horizons = np.array([cfg.reference_horizon])
    batches = []
    for start in range(0, n, 5):
        rows = np.arange(start, min(n, start + 5))
        batches.append(
            forecast_draws(
                cell.setup,
                library,
                "test",
                rows,
                noise[rows],
                horizons,
                cfg.reference_horizon,
            )
        )
    cp = np.concatenate([b.cp_err[:, :, 0] for b in batches])
    plp = np.concatenate([b.plp_err[:, :, 0] for b in batches])
    extra = None
    if study.dump is not None:
        extra = _v4_extra_forecasts(cell, library, noise, n, cp, plp, cfg)
        _log_extra_forecasts(cell.system, extra, cp.size)
    study.record_cell(
        cell.system,
        cell.label,
        "V4-convergence",
        check_record(
            {
                name: sum(
                    int(b.handled[:, DRAW_COLUMN[name]].sum()) for b in batches
                )
                for name in DRAW_COUNTERS
            },
            {
                name: sum(b.clip_entries[name] for b in batches)
                for name in ENTRY_COUNTERS
            },
            n,
            noise.shape[1],
            1,
            cell.noise,
            ctx.embed_dim - ctx.spec.dim,
            tuple(
                np.concatenate([getattr(b, name).ravel() for b in batches])
                for name in ("lm_residual", "lm_accepted", "lm_late")
            ),
        ),
    )
    return cp, plp, extra


def _log_extra_forecasts(system: str, extra: dict, n_entries: int) -> None:
    """Warn if the dump's second V4 forecast was clipped or differs.

    ``n_entries`` is the number of errors per forecaster and horizon.
    """
    if extra["clip_entries"].any():
        # The dump counts these clips, and the log shows them. The second call
        # covers three horizons (H_ref, 2 and 4 LT), so its totals and the
        # denominator cover all three. The production handling also counts an
        # H_ref clip.
        LOG.warning(
            "%s V4 dump forecasts (H_ref, 2 and 4 LT): clipped entries %s of "
            "%d; counted in states/%s.npz only, not in handling",
            system,
            dict(zip(ENTRY_COUNTERS, extra["clip_entries"].tolist())),
            n_entries * len(extra["horizons"]),
            system,
        )
    if extra["href_diff"]:
        # Then the 2 and 4 LT columns of the dump are not reliable.
        LOG.warning(
            "%s V4 dump: the H_ref errors of the second forecast differ from "
            "production in %d of %d entries (bit patterns; a NaN counts as "
            "different); the 2 and 4 LT arrays come from that second forecast",
            system,
            extra["href_diff"],
            n_entries * 2,
        )


def _v4_extra_forecasts(
    cell: Cell,
    library: AnalogLibrary,
    noise: np.ndarray,
    n: int,
    cp_ref: np.ndarray,
    plp_ref: np.ndarray,
    cfg: StudyConfig,
) -> dict:
    """Make the V4 forecasts at ``H_ref``, 2 and 4 LT, for the state dump only.

    LT is a Lyapunov time, 30 steps. The forecasts use the states, noise and
    estimator of ``convergence_check``, in one more ``forecast_draws`` call
    for each batch of five states. The noise array is an input, so no random
    number is drawn. The results of ``H_ref`` use the production column, not
    this one. The function compares the two ``H_ref`` columns on their bit
    patterns (``href_equal``). So ``+0.0`` and ``-0.0`` differ, and a NaN
    counts as different also if both calls give the same NaN. It returns
    the sums of the clipped entries and handling counts of the call. The
    caller writes them to the dump, and a nonzero clip count to the run log.
    They do not go into ``handling``, because the run does not use these
    forecasts.

    Parameters
    ----------
    cell : Cell
        The core cell.
    library : AnalogLibrary
        The core library.
    noise : np.ndarray
        The convergence noise, shape ``(>= n, M, D)``.
    n : int
        Number of states.
    cp_ref, plp_ref : np.ndarray
        The production errors at ``H_ref``, shape ``(n, M)`` (sigma_x).
    cfg : StudyConfig
        Configuration.

    Returns
    -------
    dict
        The keys are:

        * ``cp``, ``plp``: the errors at 2 and 4 LT, shape ``(2, n, M)``.
        * ``horizons``: all three horizons (steps).
        * ``href_equal``: True if no ``H_ref`` entry differs.
        * ``href_diff``: the number of entries of the two ``H_ref`` arrays,
          CP and PLP, that differ in their bit patterns or are NaN.
        * ``handled``: int64, shape ``(n, 8)``.
        * ``clip_entries``: int64, shape ``(3,)``, the totals over all three
          horizons, ``H_ref`` included.
    """
    horizons, _ = v4_arrays(cfg)
    cp, plp, href_cp, href_plp = [], [], [], []
    handled = np.zeros((n, len(DRAW_COUNTERS)), dtype=np.int64)
    entries = dict.fromkeys(ENTRY_COUNTERS, 0)
    for start in range(0, n, 5):
        rows = np.arange(start, min(n, start + 5))
        batch = forecast_draws(
            cell.setup,
            library,
            "test",
            rows,
            noise[rows],
            horizons,
            cfg.reference_horizon,
        )
        href_cp.append(batch.cp_err[:, :, 0])
        href_plp.append(batch.plp_err[:, :, 0])
        cp.append(np.moveaxis(batch.cp_err[:, :, 1:], -1, 0))
        plp.append(np.moveaxis(batch.plp_err[:, :, 1:], -1, 0))
        handled[rows] = batch.handled
        for name in ENTRY_COUNTERS:
            entries[name] += batch.clip_entries[name]

    def bits(values: np.ndarray) -> np.ndarray:
        """Return the float64 bit patterns of ``values`` as uint64."""
        return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)

    # A strict comparison of bit patterns: +0.0 and -0.0 differ, and a NaN
    # always differs.
    differ = 0
    for second, first in (
        (np.concatenate(href_cp), cp_ref),
        (np.concatenate(href_plp), plp_ref),
    ):
        differ += int(
            np.count_nonzero(
                (bits(second) != bits(first))
                | np.isnan(second)
                | np.isnan(first)
            )
        )
    return {
        "cp": np.concatenate(cp, axis=1),
        "plp": np.concatenate(plp, axis=1),
        "horizons": horizons,
        "href_equal": differ == 0,
        "href_diff": differ,
        "handled": handled,
        "clip_entries": np.array([entries[k] for k in ENTRY_COUNTERS]),
    }


def _evaluate(
    cell: Cell, rules: FittedRules, config: StudyConfig, split: str = "test"
):
    """Return the weights and scores of the rules on one split of a cell."""
    data = cell.splits[split]
    weights = rule_weights(rules, data, cell.noise, config, cell.horizons)
    return weights, score_rules(
        weights, data, cell.horizons, config, config.primary_threshold
    )


def _cp_horizon_check(
    study: Study,
    core: Cell,
    library: AnalogLibrary,
    vt: np.ndarray,
    vv: np.ndarray,
) -> dict:
    """Do check V3 (``check_cp_horizon``) and record its handling counts.

    V3 reports the valid prediction time of CP (v3, section 6). The counts
    go to the study under the ID ``V3-cp-horizon``. Only the CP clip count
    can change V3. PLP is computed but not used, so the PLP counters of that
    block are *inert*, and ``log_handling`` marks them so.
    """
    cfg = study.config
    out = check_cp_horizon(
        core.setup,
        library,
        vt,
        vv,
        cfg.horizon_max,
        0.4,
        cfg.steps_per_lyapunov,
        cfg.reference_horizon,
    )
    study.record_cell(
        core.system,
        core.label,
        "V3-cp-horizon",
        check_record(**out.pop("handling")),
    )
    return out


def p2c_verification(study: Study, core: Cell, library: AnalogLibrary) -> dict:
    """Check Theorem P2(c), proposal_and_methods_v3.md, for each core state.

    Theorem P2(c) bounds the noise sensitivity ``N`` of the analog retrieval.
    The result goes to ``verification.P2c``. It is a numerical check of a
    theorem hypothesis, not a hypothesis test. It has no verdict and is not
    in the validation gate. The check uses the library of the core cell and
    its oracle noise draws on all three splits. It recomputes ``N`` with them
    and compares it bit for bit with ``noise_sens`` of the cell
    (``same_draws_identical``). The checks and their slack are those of
    :func:`lpcstudy.validation.p2_bound_terms`. The oracle noise comes again
    from the same ``make_rng`` labels, so no new random number is drawn and
    no other result changes.

    A violation, or a mismatch with ``noise_sens``, is a defect. The run log
    gets one WARNING line for it. It is never a reason to widen a tolerance.

    Parameters
    ----------
    study : Study
        The study (configuration and the noise generators).
    core : Cell
        The core cell, with ``k = 1`` analog.
    library : AnalogLibrary
        The core library, built as ``run_cell`` builds it.

    Returns
    -------
    dict
        The result of :func:`lpcstudy.validation.check_p2_bound`, plus
        ``cell``: the noise, library size, analogs, draws and splits.

    Raises
    ------
    ValueError
        If the core cell does not use exactly one analog.
    """
    cfg = study.config
    ctx = core.ctx
    if core.setup.n_analogs != 1:
        raise ValueError(
            f"P2(c) is stated for the single nearest analog, got "
            f"k = {core.setup.n_analogs}"
        )
    cleans = {
        s: delay_vectors(
            ctx.eval_clean, ctx.split_indices[s], ctx.delay, ctx.embed_dim
        )
        for s in SPLITS
    }
    noises = {
        s: study.unit_noise(ctx, s, "oracle", cfg.n_oracle_draws, ctx.embed_dim)
        for s in SPLITS
    }
    sensitivity = {s: core.splits[s].moments.noise_sens for s in SPLITS}
    out = check_p2_bound(library, cleans, noises, core.noise, sensitivity)
    out["cell"] = {
        "noise": core.noise,
        "n_lib": core.library_size,
        "n_analogs": 1,
        "draws": cfg.n_oracle_draws,
        "splits": list(SPLITS),
    }
    if out["n_violations"] or not out["same_draws_identical"]:
        LOG.warning(
            "%s P2(c) verification FAILED (a defect, not a tolerance): %d of "
            "%d states violate (chain %s, headline %d), "
            "same_draws_identical = %s",
            core.system,
            out["n_violations"],
            out["n_states"],
            out["n_chain_violations"],
            out["n_headline_violations"],
            out["same_draws_identical"],
        )
    LOG.info(
        "%s P2(c) verification: %d of %d states violate, %d switching states",
        core.system,
        out["n_violations"],
        out["n_states"],
        out["n_switching_states"],
    )
    return out


def p1d_prime_verification(study: Study, core: Cell) -> dict:
    """Check Theorem P1(d') on the core cell, and log a violation.

    The result goes to ``verification.P1d_prime``. It has no verdict and is
    not in the validation gate.

    Parameters
    ----------
    study : Study
        The study (configuration).
    core : Cell
        The core cell.

    Returns
    -------
    dict
        The result of :func:`lpcstudy.gain_bound.p1d_prime_check`.
    """
    out = p1d_prime_check(core, study.config)
    if out["n_violations"]:
        LOG.warning(
            "%s P1(d') verification FAILED (a defect, not a tolerance)",
            core.system,
        )
    LOG.info(
        "%s P1(d') verification: %d of %d checked states violate",
        core.system,
        out["n_violations"],
        out["n_checked"],
    )
    return out


def v7_replacements(noise_cells: dict[float, Cell]) -> dict[str, int]:
    """Count the replaced estimates at each noise level, on the V7 states.

    V7 checks that the state estimator is efficient (v3, section 6). The
    counts are a leaf of the ``V7`` results. The non-finite rule of V7 never
    acts, because ``StateEstimator`` already replaces a non-finite state by
    the invariant mean. This count, from the oracle draws of the test-sweep
    states of each noise cell, shows those replacements next to the V7
    result. It is reported only, and V7 does not change.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        The cells of the noise sweep, as given to ``v7_noise_scaling``.

    Returns
    -------
    dict[str, int]
        Maps ``f"{rho:g}"`` to the count of replaced (state, draw)
        estimates.

    Raises
    ------
    ValueError
        If a noise cell has no ``handled`` counts.
    """
    column = DRAW_COLUMN["invariant_mean_replacements"]
    out = {}
    for rho in sorted(noise_cells):
        handled = noise_cells[rho].splits["test"].moments.handled
        if handled is None:
            raise ValueError(
                f"the noise cell at rho={rho:g} carries no handled counts"
            )
        out[f"{rho:g}"] = int(handled[:, column].sum())
    return out


RESULT_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "degenerate_fits",
        "n_caught_exceptions",
        "n_covariance_warnings",
        "n_constant_states",
        "n_degenerate_pairs",
        "n_dropped_resamples",
        "n_empty_regimes",
        "n_excluded_nonfinite",
        "n_excluded_states",
        "n_exponent_at_bound",
        "n_failed_resamples",
        "n_floored",
        "n_floored_2L",
        "n_ineligible_states",
        "n_km_not_reached",
        "n_nonfinite",
        "n_screened_out",
        "n_zero_difference",
        "nan_resamples",
        "range_n_failed_resamples",
        "zero_variance_corr",
    }
)
"""Result keys that count excluded, failed, replaced, dropped or constant cases.

The walker :func:`collect_result_counts` copies each integer below such a
key into ``handling.result_counts``. The result key stays the reference.
Some keys need a note:

* ``n_zero_difference``: the states with a paired change of exactly 0. In
  H2e this follows from the zero-variance convention: a state with zero
  variance in both cells has a difference of 0.
* ``n_floored_2L``: the H1b floor under the clip perturbation.
* ``n_caught_exceptions``: the exceptions that the clip-sensitivity block
  catches and records.

The set leaves out ``n_states`` (a size) and ``n_noncontiguous_states`` (a
property of the H2a(i) statistic).
"""


UNCOUNTED_LEAF_KEYS: frozenset[str] = frozenset({"n_states"})
"""Integer leaves below a counted key that are sizes, not handled cases.

The walker skips them. For example,
``H2e.zero_variance_corr.<rho>.<n_lib>.n_states`` is a denominator, and it
is always nonzero.
"""


def collect_result_counts(result: object, path: str = "") -> dict[str, int]:
    """Copy the integer counts below each key of ``RESULT_COUNT_KEYS``.

    The walk reads the result and does not change it. It goes down through
    dicts and lists. Below a counted key, it records each ``int`` leaf that
    is not a ``bool`` under its path. The path joins the keys with ``/``,
    because keys such as ``0.01`` contain dots. The walk skips other leaves
    (floats, strings, None) and each leaf with a key in
    ``UNCOUNTED_LEAF_KEYS`` (``n_states``: a size).

    Parameters
    ----------
    result : object
        A nested result (dicts, lists, scalars).
    path : str, optional
        Path prefix (used by the recursion).

    Returns
    -------
    dict[str, int]
        Maps each path to its count.
    """
    out: dict[str, int] = {}

    def leaves(node: object, where: str) -> None:
        """Record each integer leaf below a counted key."""
        if isinstance(node, bool):
            return
        if isinstance(node, (int, np.integer)):
            out[where] = int(node)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key not in UNCOUNTED_LEAF_KEYS:
                    leaves(value, f"{where}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                leaves(value, f"{where}/{i}")

    def walk(node: object, where: str) -> None:
        """Find the counted keys and give their values to ``leaves``."""
        if isinstance(node, dict):
            for key, value in node.items():
                child = f"{where}/{key}" if where else str(key)
                if key in RESULT_COUNT_KEYS:
                    leaves(value, child)
                else:
                    walk(value, child)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{where}/{i}" if where else str(i))

    walk(result, path)
    return out


# Counters of the V3 block that cannot change V3, because V3 uses only CP.
_V3_INERT: frozenset[str] = frozenset(
    {
        "invariant_mean_replacements",
        "nu_replacements",
        "error_clips_plp",
        "error_clips_nonfinite",
        "error_clips_plp_href",
        "error_clips_nonfinite_href",
        "lm_nonfinite_cost",
        "lm_nonfinite_jacobian",
    }
)


def _log_block(
    system: str, block_id: str, counts: dict, denominators: dict
) -> int:
    """Write a WARNING for each nonzero counter, and return the line count."""
    lines = 0
    for name, value in counts.items():
        if not value:
            continue
        key = COUNTER_DENOMINATOR.get(name)
        of = (
            f"{denominators.get(key)} {key}"
            if key
            else "no denominator (total)"
        )
        inert = (
            " [inert: V3 uses CP only]"
            if block_id.startswith("V3-") and name in _V3_INERT
            else ""
        )
        LOG.warning(
            "handling %s %s: %s = %d of %s%s",
            system,
            block_id,
            name,
            value,
            of,
            inert,
        )
        lines += 1
    return lines


def log_handling(system: str, handling: dict) -> None:
    """Write the ``handling`` block of a system to the run log.

    A handled case is never silent. The log gets one WARNING line for each
    nonzero counter of each block, in the form ``handling <system>
    <block>: <counter> = <k> of <denominator>``, and one INFO summary line.
    A zero counter writes nothing. The blocks are each cell, with its
    ``evaluation`` and ``fitting`` sub-blocks, each oracle split, and the
    fit.

    Parameters
    ----------
    system : str
        System name, for the text of the lines.
    handling : dict
        A ``handling`` block of a system or of its robustness variants.
    """
    lines = blocks = 0
    for block_id, record in handling.get("cells", {}).items():
        for suffix, part in (
            ("", record),
            ("/evaluation", record.get("evaluation")),
            ("/fitting", record.get("fitting")),
        ):
            if part:
                blocks += 1
                lines += _log_block(
                    system,
                    block_id + suffix,
                    part["counts"],
                    part["denominators"],
                )
    for split, record in handling.get("oracles", {}).items():
        blocks += 1
        lines += _log_block(
            system, f"oracles/{split}", record["counts"], record["denominators"]
        )
    if handling.get("fitting"):
        blocks += 1
        lines += _log_block(
            system,
            "fitting",
            handling["fitting"]["counts"],
            handling["fitting"]["denominators"],
        )
    LOG.info(
        "handling %s: %d nonzero counters in %d blocks", system, lines, blocks
    )


def run_handling(study: Study, results: dict) -> dict:
    """Build the ``handling`` block of the run, after the robustness sweep.

    Parameters
    ----------
    study : Study
        The study, with its robustness records and failed variants.
    results : dict
        The results so far: ``systems``, each with its ``handling``, and
        ``robustness`` if it ran.

    Returns
    -------
    dict
        The keys are:

        * ``schema``.
        * ``totals``: each counter, summed over the main systems.
        * ``by_system``: the totals of each system.
        * ``robustness``: for each system, ``cells``, ``oracles``,
          ``result_counts`` and ``totals``, apart from the main totals.
        * ``failed_variants``: the number of robustness variants that
          raised. Their result entries read ``{"error": ...}``.
        * ``skipped_variants``: the number of robustness variants that did
          not run, because the configured dimension is not above the state
          dimension. It is one ``int`` for all systems.
    """
    by_system = {
        s: dict(r["handling"]["totals"]) for s, r in results["systems"].items()
    }
    totals = {
        name: sum(t[name] for t in by_system.values()) for name in ALL_COUNTERS
    }
    robustness = {}
    n_variants = 0
    for system, variants in results.get("robustness", {}).items():
        robustness[system] = study.robustness_handling(
            system, collect_result_counts(variants)
        )
        log_handling(f"{system} robustness", robustness[system])
        n_variants += sum(
            1
            for k in variants
            if k != "base" and not k.startswith("Lambda_fin")
        )
    failed = sum(len(labels) for labels in study.failed_variants.values())
    if failed:
        LOG.warning(
            "handling run: failed_variants = %d of %d variants (%s)",
            failed,
            n_variants,
            "; ".join(
                f"{s}: {', '.join(v)}" for s, v in study.failed_variants.items()
            ),
        )
    skipped = sum(len(labels) for labels in study.skipped_variants.values())
    if skipped:  # The results block also has this count.
        LOG.warning(
            "handling run: skipped_variants = %d (%s)",
            skipped,
            "; ".join(
                f"{s}: {', '.join(v)}"
                for s, v in study.skipped_variants.items()
            ),
        )
    return {
        "schema": HANDLING_SCHEMA,
        "totals": totals,
        "by_system": by_system,
        "robustness": robustness,
        "failed_variants": failed,
        "skipped_variants": skipped,
    }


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
        ``provenance.array_digest``).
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
    study.record_rules(system, core, rules)
    weights, scores = _evaluate(core, rules, cfg)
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
    res["clip_sensitivity"] = clip_sensitivity.clip_sensitivity_block(
        core, rules, weights, scores, noise_cells, library_cells, res, cfg
    )
    clip_sensitivity.log_flags(system, res["clip_sensitivity"])
    res["handling"] = study.system_handling(system, collect_result_counts(res))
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
    library = AnalogLibrary.build(
        ctx, cfg.core_noise, cfg.core_library, cfg.horizon_max
    )
    eval_noise = study.unit_noise(ctx, "test", "eval", 1, ctx.embed_dim)
    verify_noise = study.unit_noise(ctx, "test", "verify", 1, cfg.horizon_max)
    checks = {
        **check_jacobians(ctx),
        **check_cramer_rao(ctx),
        **check_kaplan_meier(),
        **check_integrator(ctx),
        **_cp_horizon_check(study, core, library, eval_noise, verify_noise),
        "convergence": convergence_check(study, core),
        "estimators": {
            k: v for k, v in study.estimator_log.items() if k.startswith(f"({system!r},")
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


def _variant_summary(
    cell: Cell, rules: FittedRules, config: StudyConfig
) -> dict:
    """Return the main statistics of a robustness variant."""
    _, scores = _evaluate(cell, rules, config)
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
    for (
        d
    ) in skipped:  # Counted and reported, never dropped.
        study.record_skipped_variant(system, f"D={d}")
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
            study.record_rules(system, cell, rules)
            out[label] = _variant_summary(cell, rules, cfg)
        except Exception as exc:  # noqa: BLE001 - a failed variant is reported.
            LOG.exception("variant %s failed", label)
            # Counted in handling.failed_variants.
            study.record_failed_variant(system, label)
            out[label] = {"error": repr(exc)}
    for scale in cfg.perturbation_scales:
        out[f"Lambda_fin(eps={scale:g}rho)"] = _perturbation_scale_variant(
            study, study.core_cells[system], study.fitted[system], scale
        )
    return out
