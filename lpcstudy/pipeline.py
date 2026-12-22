"""Run the study cells, fit the allocation rules, score them and count events.

The study blends an analog forecaster and a physics-based forecaster as
``w e_C + (1 - w) e_P``. The *CP* forecaster (context parroting) copies the
future of the nearest past delay vector. The *PLP* forecaster (latent-state
propagation) estimates the hidden state, then integrates the known
equations. ``e_C`` and ``e_P`` are their errors against the noise-free
truth. The design is docs/study/proposal_and_methods_v3.md (v3).

A *state* is a start point of a forecast on the trajectory. A *cell* is one
combination (system, noise level, library size, variant). A cell holds, for
each state, the *oracle moments* ``E[e_C^2]``, ``E[e_P^2]`` and
``E[e_C e_P]`` over the noise draws. These moments fix the best weight
``w*`` (Theorem P1, proposal_and_methods_v3.md). A cell can also hold the
*evaluation draws*: noisy forecasts that score the deployable rules. An
*allocation rule* is a method that chooses ``w`` for each state and horizon.
The rules have the v3 labels A0 to A5, A4o and A* (v3, section 5).

The main parts are these:

* ``Study`` builds and caches the system contexts and the trained state
  estimators. ``Study.run_cell`` computes one cell.
* ``fit_rules`` fits the allocation rules on the construction and
  calibration splits. ``rule_weights`` and ``score_rules`` apply the rules
  to the test split, and measure their errors and horizons.
* Each clip, replacement and fallback in the code adds to a counter.
  ``cell_handling``, ``fit_block`` and the related functions collect these
  counts in the ``handling`` block of ``results.json``. Thus no special case
  is silent.

``experiments`` calls this module. ``analysis``, ``clip_sensitivity``,
``report`` and ``dump`` read its results. Read ``Study.run_cell`` first,
then ``fit_rules`` and ``score_rules``.

Vocabulary
----------
core cell
    The cell with ``rho = 1% sigma_x`` and ``n_lib = 10^4``. It has all
    splits and all horizons ``1..H_max``.
sweep cell
    A cell at another (rho, n_lib). It has only the test-sweep states and
    only the evaluation horizons.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .allocation import (
    ErrorPredictor,
    ProfileProxies,
    RegimeMap,
    calibrate_regimes,
    closed_form_floor_count,
    closed_form_weight,
    constant_target_count,
    deployable_profile,
    fit_regime_tree,
    global_weight,
    nu_cap_clip_count,
    pooled_floor_count,
    regime_regret,
    state_horizon_target,
)
from .config import StudyConfig
from .data import SPLITS, SystemContext, build_context, make_rng
from .dump import StateDump
from .ensemble import (
    CORRELATION_FIELDS,
    DRAW_COUNTERS,
    DRAW_COLUMN,
    ENTRY_COUNTERS,
    LM_FIELDS,
    AnalogLibrary,
    EnsembleMoments,
    EvaluationDraws,
    ForecastSetup,
    ensemble_moments,
    evaluation_draws,
    stack_optional,
)
from .estimation import StateEstimator, lm_summary
from .networks import train_estimator
from .oracle import (
    ORACLE_COUNTERS,
    StateOracles,
    curvature,
    excess_mse,
    oracle_weight,
    realized_horizon,
    state_oracles,
)
from .statistics import kaplan_meier
from .systems import make_flow_step

LOG = logging.getLogger("lpcstudy")


@dataclass
class SplitData:
    """Hold the oracle moments and evaluation draws of one split of a cell.

    Attributes
    ----------
    moments : EnsembleMoments
        Oracle moments of the states of the split.
    evals : EvaluationDraws or None
        Evaluation draws, or None if the cell has no evaluation draws.
    """

    moments: EnsembleMoments
    evals: EvaluationDraws | None


@dataclass
class Cell:
    """Hold the results of one cell.

    Attributes
    ----------
    system : str
        System name.
    noise : float
        Noise level rho, as a fraction of sigma_x (dimensionless).
    library_size : int
        Number of points in the analog library.
    label : str
        Variant label. It is ``"base"`` for a cell that is not a robustness
        variant.
    setup : ForecastSetup
        The two forecasters.
    splits : dict[str, SplitData]
        Data for each split. A core cell has all three splits. A sweep cell
        has only ``"test"``, with only the test-sweep states.
    oracles : dict[str, StateOracles]
        Oracle quantities of the states for each split, with the same
        restriction.
    horizons : np.ndarray
        Horizons of the stored moments and evaluations (steps).
    """

    system: str
    noise: float
    library_size: int
    label: str
    setup: ForecastSetup
    splits: dict[str, SplitData]
    oracles: dict[str, StateOracles]
    horizons: np.ndarray

    @property
    def ctx(self) -> SystemContext:
        """Return the system context (trajectory, embedding and splits)."""
        return self.setup.ctx


@dataclass
class FittedRules:
    """Hold the allocation rules fitted on construction and calibration data.

    Attributes
    ----------
    proxies : ProfileProxies
        Fitted deployable proxies of the seeds and of the observability.
    global_weights : np.ndarray
        Rule A2 weight for each horizon 1..H_max, shape ``(H_max,)``
        (dimensionless).
    predictor : ErrorPredictor
        Rule A3 error predictor.
    regimes : dict[int, RegimeMap]
        Calibrated rule A5 regime maps, by the number of regimes ``K``.
    chosen_regimes : int
        The chosen ``K``.
    handled : dict[str, object]
        Counters of the fit (``fit_counters``). Empty if the rules do not
        come from ``fit_rules``.
    """

    proxies: ProfileProxies
    global_weights: np.ndarray
    predictor: ErrorPredictor
    regimes: dict[int, RegimeMap]
    chosen_regimes: int
    handled: dict[str, object] = field(default_factory=dict)


def allocator_grid(config: StudyConfig) -> np.ndarray:
    """Return the horizons at which rule A3 is trained (steps).

    The grid is 1, ``H_max``, the evaluation horizons, and each multiple of
    one Lyapunov time up to ``H_max``, sorted and without duplicates.
    """
    lt = config.steps_per_lyapunov
    grid = {
        1,
        config.horizon_max,
        *config.eval_horizons,
        *range(lt, config.horizon_max + 1, lt),
    }
    return np.array(sorted(grid))


class Study:
    """Cache the contexts and forecasters, and run the cells.

    A system context and a trained state estimator take much time to make.
    Thus the study makes each one once, and each cell that needs it uses
    the same copy. The study also keeps the *handling records*: the counts
    of clips, replacements and fallbacks that the cells make.

    Parameters
    ----------
    config : StudyConfig
        Study configuration.
    out_dir : Path
        Output directory. The caches are in ``out_dir / "cache"``.
    """

    def __init__(self, config: StudyConfig, out_dir: Path) -> None:
        """Make the cache directory and the empty caches and records."""
        self.config = config
        self.out_dir = out_dir
        self.cache_dir = out_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._contexts: dict[tuple, SystemContext] = {}
        self._setups: dict[tuple, ForecastSetup] = {}
        self._networks: dict[tuple, object] = {}
        self._oracles: dict[tuple, StateOracles] = {}
        self._records: dict[tuple[str, str], dict[str, dict]] = {}
        self._fit_records: dict[str, dict] = {}
        self.failed_variants: dict[str, list[str]] = {}
        self.skipped_variants: dict[str, list[str]] = {}
        self.estimator_log: dict[str, dict] = {}
        self.core_cells: dict[str, Cell] = {}
        self.fitted: dict[str, FittedRules] = {}
        # Optional dump of the per-state data. It only collects data. It
        # changes no result.
        self.dump: StateDump | None = None

    # Contexts, forecasters and shared noise.
    def context(
        self, system: str, embed_dim: int | None = None
    ) -> SystemContext:
        """Return the system context. Build it at the first call.

        Parameters
        ----------
        system : str
            System name.
        embed_dim : int, optional
            Embedding dimension. None selects ``config.embedding_dim``.
        """
        key = (system, embed_dim or self.config.embedding_dim)
        if key not in self._contexts:
            start = time.time()
            self._contexts[key] = build_context(
                system, self.config, self.cache_dir, embed_dim
            )
            LOG.info(
                "context %s built in %.1fs: %s",
                key,
                time.time() - start,
                self._contexts[key].meta,
            )
        return self._contexts[key]

    def setup(
        self,
        ctx: SystemContext,
        noise: float,
        misspec: float = 0.0,
        n_analogs: int = 1,
    ) -> ForecastSetup:
        """Return the forecasters at one noise level.

        The state estimator is a small neural network. The study trains it
        once for each noise level, and all setups at that level share it.

        Parameters
        ----------
        ctx : SystemContext
            System context.
        noise : float
            Noise level ``rho``, as a fraction of sigma_x (dimensionless).
        misspec : float, optional
            Relative change of each PLP model parameter (dimensionless).
            Each parameter is multiplied by ``1 + misspec`` or
            ``1 - misspec``, with a random sign. This gives an intentionally
            wrong physics model for the robustness checks.
        n_analogs : int, optional
            Number of analogs that CP averages.

        Returns
        -------
        ForecastSetup
            The forecasters.
        """
        base_key = (ctx.spec.name, ctx.embed_dim, ctx.delay, noise)
        key = (*base_key, misspec, n_analogs)
        if key in self._setups:
            return self._setups[key]
        network = self._networks.get(base_key)
        if network is None:
            start = time.time()
            # Each candidate network width gets its own random stream.
            network, losses = train_estimator(
                ctx.estimator_inputs,
                ctx.estimator_targets,
                noise,
                self.config.estimator_widths,
                self.config.estimator_epochs,
                lambda width: make_rng(
                    self.config.seed,
                    ctx.spec.name,
                    ctx.embed_dim,
                    ctx.delay,
                    "estimator",
                    f"{noise:g}",
                    width,
                ),
            )
            self._networks[base_key] = network
            self.estimator_log[str(base_key)] = {
                "val_loss_by_width": losses,
                "chosen_width": network.width,
                "seconds": time.time() - start,
                "weights_digest": network.weights_digest(),
            }
            LOG.info(
                "estimator %s trained: %s",
                base_key,
                self.estimator_log[str(base_key)],
            )
        params = dict(ctx.spec.params)
        if misspec > 0:
            signs = make_rng(self.config.seed, ctx.spec.name, "misspec").choice(
                [-1.0, 1.0], size=len(params)
            )
            params = {
                k: v * (1.0 + misspec * s)
                for (k, v), s in zip(params.items(), signs)
            }
        model_step = make_flow_step(ctx.spec, params, ctx.interval)
        estimator = StateEstimator(
            ctx=ctx,
            network=network,
            model_step=model_step,
            refine_steps=self.config.estimator_refine_steps,
            starts=ctx.spec.estimator_starts,
        )
        self._setups[key] = ForecastSetup(
            ctx=ctx,
            noise=noise,
            estimator=estimator,
            model_step=model_step,
            n_analogs=n_analogs,
        )
        return self._setups[key]

    def unit_noise(
        self,
        ctx: SystemContext,
        split: str,
        purpose: str,
        n_draws: int,
        width: int,
    ) -> np.ndarray:
        """Return standard-normal noise that all noise levels and sizes share.

        Each noise level multiplies the same unit noise by ``rho``. Thus two
        cells that differ only in ``rho`` or library size use the same random
        numbers, and their comparison is fair.

        Parameters
        ----------
        ctx : SystemContext
            System context.
        split : str
            Split name.
        purpose : str
            Stream label, for example ``"oracle"``, ``"eval"``, ``"verify"``,
            ``"noise-sensitivity"`` or ``"convergence"``.
        n_draws : int
            Number of draws for each state.
        width : int
            Last dimension: ``D`` for the noise of the query, ``H_max`` for
            the verification noise.

        Returns
        -------
        np.ndarray
            Unit noise (dimensionless), shape ``(n_split, n_draws, width)``.
            Here ``n_split`` is the number of states of the split.
        """
        rng = make_rng(
            self.config.seed, ctx.spec.name, ctx.embed_dim, split, purpose
        )
        n_split = len(ctx.split_indices[split])
        return rng.standard_normal((n_split, n_draws, width))

    def state_oracles(self, ctx: SystemContext, split: str) -> StateOracles:
        """Return the oracle quantities of the states of a split.

        The quantities do not depend on the noise level or the library, so
        the study computes them once and caches them.
        """
        key = (ctx.spec.name, ctx.embed_dim, ctx.delay, split)
        if key not in self._oracles:
            self._oracles[key] = state_oracles(
                ctx, split, self.config.steps_per_lyapunov, self.config.seed
            )
        return self._oracles[key]

    # Handling records.
    def record_cell(
        self, system: str, label: str, block_id: str, record: dict
    ) -> None:
        """Store the handling record of a cell or of a validation check.

        The study keeps one record for each block id. A second record with
        the same id replaces the first.

        Parameters
        ----------
        system : str
            System name.
        label : str
            Variant label. The label ``"base"`` goes to the handling of the
            system. Each other label goes to its robustness handling.
        block_id : str
            Cell id (:func:`cell_id`), or the id of a validation check:
            ``V3-cp-horizon`` (CP horizon check) or ``V4-convergence``
            (convergence of the oracle weight in the number of draws).
        record : dict
            Output of :func:`cell_handling` or :func:`check_record`.
        """
        scope = "main" if label == "base" else "robustness"
        self._records.setdefault((system, scope), {})[block_id] = record

    def record_rules(self, system: str, cell: Cell, rules: FittedRules) -> None:
        """Store the evaluation block and the fit counters of fitted rules.

        Some counters use the fitted proxies (``evaluation_block``). They
        exist only after ``fit_rules``, so this method adds them to the
        record of the cell. The fit of the main system goes to its
        ``fitting`` block. The fit of a robustness variant goes in the record
        of its cell.

        Parameters
        ----------
        system : str
            System name.
        cell : Cell
            Core cell that ``run_cell`` has recorded.
        rules : FittedRules
            Rules fitted on that cell.

        Raises
        ------
        ValueError
            If ``run_cell`` did not record the cell, or the rules have no
            counters.
        """
        if not rules.handled:
            raise ValueError(
                "record_rules needs rules from fit_rules "
                "(they carry the counters)"
            )
        scope = "main" if cell.label == "base" else "robustness"
        block_id = cell_id(
            cell.label,
            cell.noise,
            cell.library_size,
            "construction" in cell.splits,
        )
        record = self._records.get((system, scope), {}).get(block_id)
        if record is None:
            raise ValueError(
                f"cell {block_id!r} of {system} has no handling record; "
                "it must come from Study.run_cell"
            )
        record["evaluation"] = evaluation_block(cell, rules)
        fit = fit_block(rules, len(cell.horizons))
        if scope == "main":
            self._fit_records[system] = fit
        else:
            record["fitting"] = fit

    def record_skipped_variant(self, system: str, label: str) -> None:
        """Count a robustness variant that the study did not run.

        ``experiments.run_handling`` writes the count of
        ``skipped_variants`` to the results and to the run log.
        """
        self.skipped_variants.setdefault(system, []).append(label)

    def record_failed_variant(self, system: str, label: str) -> None:
        """Count a robustness variant that raised an error.

        The result of the variant keeps its error message.
        """
        self.failed_variants.setdefault(system, []).append(label)

    def _oracle_blocks(self, system: str, main: bool) -> dict[str, dict]:
        """Return the oracle counters of the cached state oracles of a system.

        ``main`` True selects the main embedding dimension. False selects
        each other dimension, with the key ``"<split>|D=<dim>"``.
        """
        out = {}
        for (name, embed_dim, _delay, split), oracles in self._oracles.items():
            default = embed_dim == self.config.embedding_dim
            if name == system and default == main:
                key = split if main else f"{split}|D={embed_dim}"
                out[key] = oracle_block(oracles)
        return out

    def system_handling(
        self, system: str, result_counts: dict[str, int]
    ) -> dict:
        """Return the ``handling`` block of one system.

        The schema is ``lpcstudy.handling/2``.

        Parameters
        ----------
        system : str
            System name.
        result_counts : dict[str, int]
            Copy of the counts that the hypothesis results already hold
            (``collect_result_counts``).

        Returns
        -------
        dict
            Keys ``schema``, ``cells``, ``oracles``, ``fitting``,
            ``result_counts`` and ``totals``. ``totals`` has each counter of
            ``ALL_COUNTERS`` as an int: the sum over the cells, their
            evaluation sub-blocks, the oracles and the fit. A system with
            more than one estimator start also has ``lm_starts``
            (``start_blocks``). A system with one start has no such key.
        """
        cells = dict(self._records.get((system, "main"), {}))
        oracles = self._oracle_blocks(system, main=True)
        fitting = self._fit_records.get(system) or empty_fit_block()
        totals = sum_totals([*cells.values(), *oracles.values(), fitting])
        block = {
            "schema": HANDLING_SCHEMA,
            "cells": cells,
            "oracles": oracles,
            "fitting": fitting,
            "result_counts": dict(result_counts),
            "totals": totals,
        }
        starts = self.start_blocks(system, main=True)
        if starts:
            block["lm_starts"] = starts
        return block

    def start_blocks(self, system: str, main: bool) -> dict[str, dict]:
        """Return the start-selection counts of the estimators of a system.

        An *estimator start* is one initial guess of the Levenberg-Marquardt
        state fit. The result has one entry for each forecast setup whose
        estimator has more than one start. The key is the setup key
        ``(system, D, delay, rho, misspec, n_analogs)`` as text. The value is
        ``StateEstimator.start_record``, over all estimates of the setup in
        the run (all cells and kinds at that noise level). The counts are
        only reported. No verdict reads them, and they are not in ``totals``.

        Parameters
        ----------
        system : str
            System name.
        main : bool
            True selects the setups of the main analysis: the main embedding
            dimension, no misspecification and one analog. False selects the
            robustness variants (all other setups). A robustness variant
            never calls the estimator of a main setup. Thus each count is
            complete when the study writes its block.

        Returns
        -------
        dict[str, dict]
            The counts. The dict is empty for a system with one start.
        """
        out: dict[str, dict] = {}
        for key, setup in self._setups.items():
            estimator = setup.estimator
            if key[0] != system or len(estimator.starts) < 2:
                continue
            _, dim, _, _, misspec, n_analogs = key
            base = (
                dim == self.config.embedding_dim
                and misspec == 0.0
                and n_analogs == 1
            )
            if base != main:
                continue
            out[str(key)] = estimator.start_record()
            LOG.info("lm starts %s %s: %s", system, key, out[str(key)])
        return out

    def robustness_handling(
        self, system: str, result_counts: dict[str, int]
    ) -> dict:
        """Return the handling block of the robustness variants of a system.

        This block is not part of the totals of the system.

        Parameters
        ----------
        system : str
            System name.
        result_counts : dict[str, int]
            Copy of the counts that the variant results already hold.

        Returns
        -------
        dict
            Keys ``cells`` (variant cells, each with its ``evaluation`` and
            ``fitting``), ``oracles`` (the variant embedding dimensions),
            ``result_counts`` and ``totals``. A system with more than one
            estimator start also has ``lm_starts`` (``start_blocks``).
        """
        cells = dict(self._records.get((system, "robustness"), {}))
        oracles = self._oracle_blocks(system, main=False)
        block = {
            "cells": cells,
            "oracles": oracles,
            "result_counts": dict(result_counts),
            "totals": sum_totals([*cells.values(), *oracles.values()]),
        }
        starts = self.start_blocks(system, main=False)
        if starts:
            block["lm_starts"] = starts
        return block

    # Cells.
    def run_cell(
        self,
        system: str,
        noise: float,
        library_size: int,
        core: bool,
        with_evals: bool,
        label: str = "base",
        embed_dim: int | None = None,
        misspec: float = 0.0,
        n_analogs: int = 1,
    ) -> Cell:
        """Compute the oracle moments of a cell, and the evaluation draws.

        The method also stores the handling record of the cell.

        Parameters
        ----------
        system : str
            System name.
        noise : float
            Noise level rho, as a fraction of sigma_x (dimensionless).
        library_size : int
            Number of points in the analog library.
        core : bool
            True for a core cell (all splits, horizons ``1..H_max``). False
            for a sweep cell (test-sweep states, evaluation horizons).
        with_evals : bool
            If True, also compute the evaluation draws. The scores of the
            rules need them.
        label : str, optional
            Variant label.
        embed_dim : int, optional
            Embedding dimension. None selects ``config.embedding_dim``.
        misspec : float, optional
            Relative change of the PLP model parameters (``setup``)
            (dimensionless).
        n_analogs : int, optional
            Number of analogs that CP averages.

        Returns
        -------
        Cell
            The computed cell.
        """
        cfg = self.config
        start = time.time()
        ctx = self.context(system, embed_dim)
        setup = self.setup(ctx, noise, misspec, n_analogs)
        library = AnalogLibrary.build(ctx, noise, library_size, cfg.horizon_max)
        horizons = (
            np.arange(1, cfg.horizon_max + 1)
            if core
            else np.array(cfg.eval_horizons)
        )
        split_names = SPLITS if core else ("test",)
        splits: dict[str, SplitData] = {}
        oracles: dict[str, StateOracles] = {}
        for split in split_names:
            rows = slice(None) if core else slice(0, cfg.n_test_sweep)
            oracle_noise = self.unit_noise(
                ctx, split, "oracle", cfg.n_oracle_draws, ctx.embed_dim
            )[rows]
            keep = (
                allocator_grid(cfg)
                if (core and split == "construction")
                else None
            )
            halves = (
                {}
                if (
                    self.dump is not None
                    and split == "test"
                    and label == "base"
                )
                else None
            )
            moments = ensemble_moments(
                setup,
                library,
                split,
                oracle_noise,
                horizons,
                keep_horizons=keep,
                keep_draws=cfg.allocator_draws,
                reference_horizon=cfg.reference_horizon,
                half_out=halves,
            )
            # The halves are a copy of sums of the same draws.
            if halves is not None:
                self.dump.record_halves(
                    system, noise, library_size, core, horizons, halves
                )
            evals = None
            if with_evals:
                eval_noise = self.unit_noise(
                    ctx, split, "eval", cfg.n_eval_draws, ctx.embed_dim
                )[rows]
                verify = self.unit_noise(
                    ctx, split, "verify", cfg.n_eval_draws, cfg.horizon_max
                )[rows]
                synth = self.unit_noise(
                    ctx,
                    split,
                    "noise-sensitivity",
                    cfg.n_eval_draws * cfg.noise_sensitivity_draws,
                    ctx.embed_dim,
                )[rows]
                synth = synth.reshape(
                    synth.shape[0],
                    cfg.n_eval_draws,
                    cfg.noise_sensitivity_draws,
                    ctx.embed_dim,
                )
                evals = evaluation_draws(
                    setup,
                    library,
                    split,
                    eval_noise,
                    verify,
                    horizons,
                    cfg.steps_per_lyapunov,
                    synth,
                    reference_horizon=cfg.reference_horizon,
                )
            splits[split] = SplitData(moments=moments, evals=evals)
            full_oracles = self.state_oracles(ctx, split)
            oracles[split] = (
                full_oracles
                if core
                else full_oracles.subset(np.arange(cfg.n_test_sweep))
            )
        self.record_cell(
            system,
            label,
            cell_id(label, noise, library_size, core),
            cell_handling(
                splits,
                cfg.n_oracle_draws,
                cfg.reference_horizon,
                noise,
                ctx.embed_dim - ctx.spec.dim,
            ),
        )
        LOG.info(
            "cell %s rho=%.3f n_lib=%d core=%s label=%s done in %.1fs",
            system,
            noise,
            library_size,
            core,
            label,
            time.time() - start,
        )
        return Cell(
            system=system,
            noise=noise,
            library_size=library_size,
            label=label,
            setup=setup,
            splits=splits,
            oracles=oracles,
            horizons=horizons,
        )


# Handling counters.
def moment_counters(
    moments: EnsembleMoments, reference_horizon: int
) -> dict[str, int]:
    """Count the special cases in the stored moment arrays.

    The counts come from the stored arrays, so the moment code needs no
    extra counters. A *sentinel* is a counter that is expected to stay 0.

    * ``zero_variance_corr``: moment entries (state, horizon) where the CP
      error or the PLP error is constant over the oracle draws. The code
      sets the correlation of such an entry to 0. ``_cp`` and ``_plp`` are
      the two parts, so ``zero_variance_corr == _cp + _plp - both``. The
      count is over all horizons. H2e, "noise matching" (v3, section 2),
      reports the ``H_ref`` slice.
    * ``curvature_floor``: entries with ``kappa = E[(e_C - e_P)^2] < 1e-300``,
      by the expression of ``oracle.curvature``. Thus negative values from
      cancellation also count. Theorem P1(a) gives ``kappa >= rho^2 / k``,
      with ``k`` the number of analogs that CP averages. Thus this counter
      is a sentinel.
    * ``decisive_floor``: states with ``E[e_P^2] < 1e-300`` at ``H_ref``.
      This is the floor of the decisive ratio in ``score_rules``. It is
      also a sentinel.

    Parameters
    ----------
    moments : EnsembleMoments
        Oracle moments of a split of a cell, from ``ensemble_moments``,
        with the constancy masks.
    reference_horizon : int
        Reference horizon ``H_ref`` (steps).

    Returns
    -------
    dict[str, int]
        The five counters.

    Raises
    ------
    ValueError
        If the moments have no ``cp_constant`` or no ``plp_constant``, or if
        ``H_ref`` is not one of the horizons.
    """
    if moments.cp_constant is None or moments.plp_constant is None:
        raise ValueError(
            "moment_counters needs moments from ensemble_moments "
            "(constancy masks)"
        )
    where = np.nonzero(moments.horizons == reference_horizon)[0]
    if where.size == 0:
        raise ValueError(
            f"reference horizon {reference_horizon} is not among the horizons"
        )
    cp, plp = moments.cp_constant, moments.plp_constant
    return {
        "zero_variance_corr": int((cp | plp).sum()),
        "zero_variance_corr_cp": int(cp.sum()),
        "zero_variance_corr_plp": int(plp.sum()),
        "curvature_floor": int((curvature(moments) < 1e-300).sum()),
        "decisive_floor": int((moments.sq_plp[:, where[0]] < 1e-300).sum()),
    }


# Fitting.
def fit_rules(cells: list[Cell], config: StudyConfig) -> FittedRules:
    """Fit the seed proxies and rules A2, A3 and A5 on the pooled core cells.

    Rule A2 is one global weight for each horizon. Rule A3 is a neural
    network that predicts the two errors. Rule A5 is a regression tree that
    puts the states into regimes, with one weight for each regime. The fit
    uses the construction split. Rule A5 also uses the calibration split.

    Parameters
    ----------
    cells : list[Cell]
        Core cells. A fit in one system uses one cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    FittedRules
        The fitted rules, with the counters of the fit.
    """
    href_col = config.reference_horizon - 1
    noise = cells[0].noise
    con = [c.splits["construction"] for c in cells]
    cal = [c.splits["calibration"] for c in cells]
    proxies = ProfileProxies.fit(
        np.concatenate([s.evals.distance for s in con]),
        np.concatenate([s.evals.est_nu for s in con]),
        np.concatenate([s.moments.analog_seed for s in con]),
        np.concatenate([s.moments.est_seed for s in con]),
        noise,
    )

    con_moments = _concat_moments([s.moments for s in con])
    cal_moments = _concat_moments([s.moments for s in cal])
    a2 = global_weight(con_moments)
    predictor = ErrorPredictor.fit(
        con_moments.kept["inputs"],
        con_moments.kept["cp_err"],
        con_moments.kept["plp_err"],
        allocator_grid(config),
        noise,
        width=64,
        epochs=config.allocator_epochs,
        rng=make_rng(
            config.seed, cells[0].system, cells[0].ctx.embed_dim, "allocator"
        ),
    )

    con_profile = np.concatenate(
        [
            deployable_profile(
                s.evals, proxies, noise, config.steps_per_lyapunov
            )
            for s in con
        ]
    )
    cal_profile = np.concatenate(
        [
            deployable_profile(
                s.evals, proxies, noise, config.steps_per_lyapunov
            )
            for s in cal
        ]
    )
    cal_evals = _concat_evals([s.evals for s in cal])
    w_target = oracle_weight(con_moments)[:, href_col]
    t_target = np.log(
        state_horizon_target(con_moments, noise, config.primary_threshold)
    )
    regimes, chosen = fit_regime_maps(
        con_profile,
        cal_profile,
        w_target,
        t_target,
        cal_moments,
        cal_evals,
        a2,
        config,
    )
    return FittedRules(
        proxies=proxies,
        global_weights=a2,
        predictor=predictor,
        regimes=regimes,
        chosen_regimes=chosen,
        handled=fit_counters(
            regimes,
            chosen,
            pooled_floor_count(con_moments),
            constant_target_count(w_target, t_target),
        ),
    )


def fit_regime_maps(
    con_profile: np.ndarray,
    cal_profile: np.ndarray,
    w_target: np.ndarray,
    t_target: np.ndarray,
    cal_moments: EnsembleMoments,
    cal_evals: EvaluationDraws,
    fallback: np.ndarray,
    config: StudyConfig,
) -> tuple[dict[int, RegimeMap], int]:
    """Fit and calibrate the rule A5 regime maps for each ``K``, choose ``K``.

    For each ``K`` of ``config.regime_counts``, the function fits one tree
    on the construction profiles (:func:`fit_regime_tree`). It sets the leaf
    weights on calibration (:func:`calibrate_regimes`). The v3 rule chooses
    ``K`` (:func:`_choose_regimes`). :func:`fit_rules` gives all four
    deployable coordinates. ``ablation.a5_ablation_block`` gives three.

    Parameters
    ----------
    con_profile, cal_profile : np.ndarray
        Deployable profiles of the construction and calibration splits,
        shape ``(n, E, p)``: ``n`` states, ``E`` draws, ``p`` coordinates.
    w_target, t_target : np.ndarray
        Tree targets of each construction state: ``w*(H_ref)``
        (dimensionless) and the log of the characteristic horizon.
    cal_moments, cal_evals : EnsembleMoments, EvaluationDraws
        Oracle moments and evaluation draws of the calibration split.
    fallback : np.ndarray
        Weights of an empty regime (rule A2), shape ``(nH,)`` for ``nH``
        horizons (dimensionless).
    config : StudyConfig
        Study configuration.

    Returns
    -------
    tuple[dict[int, RegimeMap], int]
        The calibrated maps by ``K``, and the chosen ``K``.
    """
    regimes: dict[int, RegimeMap] = {}
    for n_reg in config.regime_counts:
        tree = fit_regime_tree(
            con_profile, w_target, t_target, n_reg, config.seed
        )
        regimes[n_reg] = calibrate_regimes(
            tree,
            cal_profile,
            cal_moments,
            cal_evals,
            config.primary_threshold,
            fallback,
        )
    chosen = _choose_regimes(regimes, cal_profile, cal_moments, config)
    return regimes, chosen


FIT_COUNTERS: tuple[str, ...] = (
    "empty_regime_fallback",
    "empty_regime_fallback_chosen",
    "pooled_curvature_floor",
    "regime_target_constant",
)
"""Scalar counters of one ``fit_rules`` call.

``FittedRules.handled`` also holds ``empty_regime_fallback_by_K``, a dict
with the string of ``K`` as key."""


def fit_counters(
    regimes: dict[int, RegimeMap],
    chosen: int,
    a2_floor: int,
    target_constant: int,
) -> dict[str, object]:
    """Count the special cases of one rule fit.

    * ``empty_regime_fallback``: (K, regime) pairs with no calibration
      (state, draw), summed over all fitted ``K``. The count for each ``K``
      is in ``empty_regime_fallback_by_K``. The count at the chosen ``K`` is
      ``empty_regime_fallback_chosen``. Only the chosen ``K`` goes into rule
      A5 and the H3 hypotheses.
    * ``pooled_curvature_floor``: (pool, horizon) pairs where the summed
      curvature of the pool is below ``1e-300``. The pools are the A2 pool
      and each regime pool of each ``K``.
    * ``regime_target_constant``: constant tree targets, counted once for
      each fit.

    Parameters
    ----------
    regimes : dict[int, RegimeMap]
        Calibrated maps by ``K`` (built by ``calibrate_regimes``).
    chosen : int
        The chosen ``K``.
    a2_floor : int
        :func:`pooled_floor_count` of the rule A2 pool.
    target_constant : int
        :func:`constant_target_count` of the tree targets.

    Returns
    -------
    dict[str, object]
        The counters of ``FIT_COUNTERS`` and ``empty_regime_fallback_by_K``.
    """
    by_k = {str(k): int(regimes[k].empty.sum()) for k in sorted(regimes)}
    return {
        "empty_regime_fallback": sum(by_k.values()),
        "empty_regime_fallback_by_K": by_k,
        "empty_regime_fallback_chosen": by_k[str(chosen)],
        "pooled_curvature_floor": int(
            a2_floor + sum(r.pooled_curvature_floor for r in regimes.values())
        ),
        "regime_target_constant": int(target_constant),
    }


# The handling block.
HANDLING_SCHEMA: str = "lpcstudy.handling/2"
"""Schema id of the handling block.

Version 2 adds the ``lm`` block of each cell and the counters
``lm_nonfinite_cost`` and ``lm_nonfinite_jacobian`` to version 1. It does not
remove or change a part of version 1."""

CELL_COUNTERS: tuple[str, ...] = (
    "invariant_mean_replacements",
    "nu_replacements",
    "error_clips",
    "error_clips_cp",
    "error_clips_plp",
    "error_clips_nonfinite",
    "error_clips_plp_href",
    "error_clips_nonfinite_href",
    "gain_replacements",
    "gain_floor",
    "zero_variance_corr",
    "zero_variance_corr_cp",
    "zero_variance_corr_plp",
    "curvature_floor",
    "decisive_floor",
    "lm_nonfinite_cost",
    "lm_nonfinite_jacobian",
)
"""Counters of a cell record, for each kind and in total.

They are ``DRAW_COUNTERS`` and ``ENTRY_COUNTERS`` (from ``ensemble``), the
sum ``error_clips`` of the entry counters, and the ``moment_counters``."""

EVALUATION_COUNTERS: tuple[str, ...] = (
    "nu_cap_clips",
    "closed_form_floor_a4",
    "closed_form_floor_a4o",
)
"""Counters of the ``evaluation`` block of a core cell.

They depend on the fitted proxies (``evaluation_block``)."""

ALL_COUNTERS: tuple[str, ...] = (
    *CELL_COUNTERS,
    *ORACLE_COUNTERS,
    *EVALUATION_COUNTERS,
    *FIT_COUNTERS,
)
"""All counter names. The ``totals`` of a block have exactly these keys."""

KINDS: tuple[str, ...] = ("oracle", "eval", "check")
"""Sources of the counts of a cell record.

The sources are the oracle draws, the evaluation draws, and a validation
check (V3 or V4) that makes its own forecasts."""

# Denominators of a cell record. Each is the number of units that a counter
# counts over, for example states or estimates.
CELL_DENOMINATORS: tuple[str, ...] = (
    "estimates",
    "error_entries",
    "href_draws",
    "eval_draws",
    "moment_entries",
    "states",
)

COUNTER_DENOMINATOR: dict[str, str | None] = {
    "invariant_mean_replacements": "estimates",
    "nu_replacements": "estimates",
    "error_clips": None,
    "error_clips_cp": "error_entries",
    "error_clips_plp": "error_entries",
    "error_clips_nonfinite": "error_entries",
    "error_clips_plp_href": "href_draws",
    "error_clips_nonfinite_href": "href_draws",
    "gain_replacements": "eval_draws",
    "gain_floor": "eval_draws",
    "zero_variance_corr": "moment_entries",
    "zero_variance_corr_cp": "moment_entries",
    "zero_variance_corr_plp": "moment_entries",
    "curvature_floor": "moment_entries",
    "decisive_floor": "states",
    "lm_nonfinite_cost": "estimates",
    "lm_nonfinite_jacobian": "estimates",
    "local_dim_zero_distance": "states",
    "oracle_gain_floor": "states",
    "oracle_nonfinite": "states",
    "nu_cap_clips": "nu_cap_estimates",
    "closed_form_floor_a4": "test_eval_draws",
    "closed_form_floor_a4o": "test_states",
    "empty_regime_fallback": "regimes",
    "empty_regime_fallback_chosen": "chosen_regimes",
    "pooled_curvature_floor": "pools",
    "regime_target_constant": "targets",
}
"""Denominator of each counter, as a key of ``denominators`` of the block.

None marks a total that mixes CP and PLP entries. Such a total has no
denominator."""


def cell_id(label: str, noise: float, library_size: int, core: bool) -> str:
    """Return the id of a cell in ``handling.cells``.

    The form is ``<label>|rho=<g>|n_lib=<n>|core``, or ``sweep`` in place of
    ``core``.
    """
    kind = "core" if core else "sweep"
    return f"{label}|rho={noise:g}|n_lib={library_size}|{kind}"


def _new_kind() -> dict:
    """Return an empty record of one kind, with all counts and denominators 0.

    The record has the keys ``counts`` and ``denominators``.
    """
    return {
        "counts": dict.fromkeys(CELL_COUNTERS, 0),
        "denominators": dict.fromkeys(CELL_DENOMINATORS, 0),
    }


def _add_to_kind(
    kind: dict,
    handled: np.ndarray,
    clip_entries: dict[str, int],
    moment: dict[str, int] | None,
    denominators: dict[str, int],
) -> None:
    """Add the per-state columns, entry totals and moment counters to a kind.

    The function changes ``kind`` in place.

    Parameters
    ----------
    kind : dict
        Record of one kind (``_new_kind``). The function adds to it.
    handled : np.ndarray
        Per-state counts, one column for each name of ``DRAW_COUNTERS``.
    clip_entries : dict[str, int]
        Totals of ``ENTRY_COUNTERS``.
    moment : dict[str, int] or None
        Output of ``moment_counters``, or None.
    denominators : dict[str, int]
        Values to add to the denominators.
    """
    counts = kind["counts"]
    for name in DRAW_COUNTERS:
        counts[name] += int(handled[:, DRAW_COLUMN[name]].sum())
    for name in ENTRY_COUNTERS:
        counts[name] += int(clip_entries[name])
        counts["error_clips"] += int(clip_entries[name])
    for name, value in (moment or {}).items():
        counts[name] += int(value)
    for name, value in denominators.items():
        kind["denominators"][name] += int(value)


LMParts = dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
"""For each kind, the ``(residual, accepted, late_progress)`` arrays of each
computation of the cell."""


def _lm_arrays(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten and join the arrays of a number of computations.

    If there are no computations, the three arrays are empty.
    """
    if not parts:
        return (
            np.zeros(0),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )
    return tuple(
        np.concatenate([part[i].ravel() for part in parts]) for i in range(3)
    )


def lm_block(parts: LMParts, noise: float, dof: int) -> dict:
    """Return the ``lm`` block of a cell record.

    The block gives a summary of the Levenberg-Marquardt fits. Each fit is
    the iterative search that estimates one start state from noisy data.

    Parameters
    ----------
    parts : dict
        Map from a ``KINDS`` name to the list of ``(residual, accepted,
        late_progress)`` arrays of each computation of that kind. A missing
        kind has no computations.
    noise : float
        Noise level ``rho`` of the cell (dimensionless).
    dof : int
        Degrees of freedom ``D - m`` of the goodness-of-fit reference,
        stored as ``gof_dof``. It is the embedding dimension minus the state
        dimension, 4 for the main systems.

    Returns
    -------
    dict
        ``lm_summary`` of all estimates of the cell, and ``by_kind``: the
        summary of each kind of ``KINDS``. A kind without estimates has
        ``n_estimates`` 0 and None values. ``sum_totals`` reads only
        ``counts``, so this block is not in ``totals``. The block is only
        reported. No verdict reads it.
    """
    by_kind = {
        kind: lm_summary(*_lm_arrays(parts.get(kind, [])), noise, dof)
        for kind in KINDS
    }
    pooled = [part for kind in KINDS for part in parts.get(kind, [])]
    return {**lm_summary(*_lm_arrays(pooled), noise, dof), "by_kind": by_kind}


def cell_record(kinds: dict[str, dict], lm: dict | None = None) -> dict:
    """Assemble a cell record from its kinds. A missing kind counts as 0.

    The counts and denominators are the sums over ``KINDS``. ``by_kind``
    keeps the parts. If ``lm`` (the ``lm_block``) is given, the record has
    it under the key ``lm``.
    """
    full = {kind: kinds.get(kind) or _new_kind() for kind in KINDS}
    record = {
        "counts": {
            name: sum(full[k]["counts"][name] for k in KINDS)
            for name in CELL_COUNTERS
        },
        "by_kind": full,
        "denominators": {
            name: sum(full[k]["denominators"][name] for k in KINDS)
            for name in CELL_DENOMINATORS
        },
    }
    if lm is not None:
        record["lm"] = lm
    return record


def _lm_part(
    source: EnsembleMoments | EvaluationDraws, name: str, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the Levenberg-Marquardt arrays of a computation.

    Raises
    ------
    ValueError
        If an array is missing, or an array does not have the shape
        ``shape``.
    """
    arrays = tuple(getattr(source, field_name) for field_name in LM_FIELDS)
    if any(a is None for a in arrays):
        raise ValueError(
            f"{name}: carries no Levenberg-Marquardt arrays "
            "(built by hand or a view)"
        )
    if any(a.shape != shape for a in arrays):
        raise ValueError(
            f"{name}: Levenberg-Marquardt arrays have shapes "
            f"{[a.shape for a in arrays]}, expected {shape} each"
        )
    return arrays


def cell_handling(
    splits: dict[str, SplitData],
    n_oracle_draws: int,
    reference_horizon: int,
    noise: float,
    dof: int,
) -> dict:
    """Return the handling record of one cell, from the counts it stored.

    The record sums over the splits. The oracle kind comes from the moments:
    the per-state ``handled``, the entry totals and the moment counters. The
    eval kind comes from the evaluation draws. The function computes no
    forecast again and makes no random draw.

    Parameters
    ----------
    splits : dict[str, SplitData]
        The splits of the cell, from ``Study.run_cell``.
    n_oracle_draws : int
        Number ``M`` of oracle draws for each state. The moments do not
        store it.
    reference_horizon : int
        Reference horizon ``H_ref`` (steps).
    noise : float
        Noise level ``rho`` of the cell (dimensionless). It scales the
        goodness-of-fit reading of the ``lm`` block.
    dof : int
        ``D - m`` of the cell: the embedding dimension minus the state
        dimension. It is the number of degrees of freedom of the chi-square
        reference of ``c / rho^2``.

    Returns
    -------
    dict
        ``{counts, by_kind, denominators, lm}``, with each counter of
        ``CELL_COUNTERS``, each denominator of ``CELL_DENOMINATORS``, and
        the ``lm_block`` of the cell.

    Raises
    ------
    ValueError
        If the moments or draws of a split have no counts or no
        Levenberg-Marquardt arrays (made by hand, or after a subset). Also
        if the arrays do not have the shape of the draws.
    """
    oracle, evaluation = _new_kind(), _new_kind()
    lm_parts: LMParts = {"oracle": [], "eval": []}
    for name, data in splits.items():
        moments, evals = data.moments, data.evals
        if moments.handled is None or moments.clip_entries is None:
            raise ValueError(
                f"split {name!r}: moments carry no counts "
                "(built by hand or a view)"
            )
        n, n_hor = len(moments.handled), len(moments.horizons)
        lm_parts["oracle"].append(
            _lm_part(moments, f"split {name!r} moments", (n, n_oracle_draws))
        )
        _add_to_kind(
            oracle,
            moments.handled,
            moments.clip_entries,
            moment_counters(moments, reference_horizon),
            {
                "states": n,
                "estimates": n * n_oracle_draws,
                "error_entries": n * n_oracle_draws * n_hor,
                "href_draws": n * n_oracle_draws,
                "moment_entries": n * n_hor,
            },
        )
        if evals is not None:
            if evals.handled is None or evals.clip_entries is None:
                raise ValueError(
                    f"split {name!r}: evaluation draws carry no counts"
                )
            draws, n_hor_ev = evals.cp_err.shape[1], evals.cp_err.shape[2]
            lm_parts["eval"].append(
                _lm_part(evals, f"split {name!r} evaluation draws", (n, draws))
            )
            _add_to_kind(
                evaluation,
                evals.handled,
                evals.clip_entries,
                None,
                {
                    "estimates": n * draws,
                    "error_entries": n * draws * n_hor_ev,
                    "href_draws": n * draws,
                    "eval_draws": n * draws,
                },
            )
    return cell_record(
        {"oracle": oracle, "eval": evaluation}, lm_block(lm_parts, noise, dof)
    )


def check_record(
    handled: dict[str, int],
    clip_entries: dict[str, int],
    n_states: int,
    n_draws: int,
    n_horizons: int,
    noise: float,
    dof: int,
    lm: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    """Return the handling record of a validation check (V3 or V4).

    These checks make their own forecasts, so they are not cells.

    Parameters
    ----------
    handled : dict[str, int]
        Column sums of ``DrawBatch.handled``, by ``DRAW_COUNTERS`` name.
    clip_entries : dict[str, int]
        Totals of ``ENTRY_COUNTERS``.
    n_states, n_draws, n_horizons : int
        Size of the check: states, draws for each state, horizons.
    noise : float
        Noise level ``rho`` of the check (dimensionless).
    dof : int
        ``D - m`` of the system of the check (see ``cell_handling``).
    lm : tuple of np.ndarray
        ``(residual, accepted, late_progress)`` of the estimates of the
        check, ``n_states * n_draws`` values each. The record keeps only
        their summary.

    Returns
    -------
    dict
        A cell record with only the ``check`` kind filled, and its ``lm``
        block.

    Raises
    ------
    ValueError
        If an array does not have ``n_states * n_draws`` values.
    """
    if any(np.size(a) != n_states * n_draws for a in lm):
        raise ValueError(
            f"check_record: expected {n_states * n_draws} estimates per array, "
            f"got {[np.size(a) for a in lm]}"
        )
    kind = _new_kind()
    matrix = np.array(
        [[handled[name] for name in DRAW_COUNTERS]], dtype=np.int64
    )
    _add_to_kind(
        kind,
        matrix,
        clip_entries,
        None,
        {
            "states": n_states,
            "estimates": n_states * n_draws,
            "error_entries": n_states * n_draws * n_horizons,
            "href_draws": n_states * n_draws,
        },
    )
    return cell_record({"check": kind}, lm_block({"check": [lm]}, noise, dof))


def oracle_block(oracles: StateOracles) -> dict:
    """Return the counts of the state oracles of one split.

    The form is ``{counts: ORACLE_COUNTERS, denominators: {states}}``.

    Raises
    ------
    ValueError
        If the state oracles have no counts (made by hand, or a view).
    """
    if oracles.handled is None:
        raise ValueError(
            "the state oracles carry no counts (built by hand or a view)"
        )
    return {
        "counts": {
            name: int(oracles.handled[:, i].sum())
            for i, name in enumerate(ORACLE_COUNTERS)
        },
        "denominators": {"states": int(len(oracles.handled))},
    }


def evaluation_block(cell: Cell, rules: FittedRules) -> dict:
    """Return the counters of a core cell that need the fitted proxies.

    Call it after ``fit_rules``. The *observability* ``nu`` is the local
    sensitivity of the state estimate to the observations (v3, section 5).
    ``nu_hat`` is its deployable estimate, capped at ``nu_cap``.

    * ``nu_cap_clips``: estimates with ``nu_hat > nu_cap``, for each split
      and in total. The cap is the 99th percentile on construction, so about
      1% of the construction estimates exceed it. On the other splits the
      count is a diagnostic.
    * ``closed_form_floor_a4``: test evaluation draws where the floor of the
      rule A4 weight applies (``eps_hat^2 + delta_hat^2 < 1e-300``).
    * ``closed_form_floor_a4o``: test states where the same floor applies
      with the oracle seeds (rule A4o).

    The two floor counters are sentinels. The counts come from the arrays.
    ``ProfileProxies.features`` has no counter, because it runs many times.
    """
    cap = rules.proxies.nu_cap
    by_split = {
        name: nu_cap_clip_count(data.evals.est_nu, cap)
        for name, data in cell.splits.items()
        if data.evals is not None
    }
    test = cell.splits["test"]
    eps_hat, delta_hat = rules.proxies.seeds(test.evals, cell.noise)
    moments = test.moments
    return {
        "counts": {
            "nu_cap_clips": sum(by_split.values()),
            "closed_form_floor_a4": closed_form_floor_count(
                eps_hat**2, delta_hat**2
            ),
            "closed_form_floor_a4o": closed_form_floor_count(
                moments.analog_seed**2, moments.est_seed**2
            ),
        },
        "by_split": {"nu_cap_clips": by_split},
        "denominators": {
            "nu_cap_estimates": int(
                sum(
                    data.evals.est_nu.size
                    for data in cell.splits.values()
                    if data.evals is not None
                )
            ),
            "test_eval_draws": int(test.evals.est_nu.size),
            "test_states": int(len(moments.analog_seed)),
        },
    }


def fit_block(rules: FittedRules, n_horizons: int) -> dict:
    """Return the ``fitting`` block of rules fitted on a core cell.

    ``n_horizons`` is the number of horizons of the cell. The ``pools``
    denominator is ``n_horizons * (1 + total number of regimes)``.
    """
    counts = {name: int(rules.handled[name]) for name in FIT_COUNTERS}
    n_regimes = sum(rules.regimes)
    return {
        "counts": counts,
        "empty_regime_fallback_by_K": dict(
            rules.handled["empty_regime_fallback_by_K"]
        ),
        "denominators": {
            "regimes": int(n_regimes),
            "chosen_regimes": int(rules.chosen_regimes),
            "pools": int(n_horizons * (1 + n_regimes)),
            "targets": 2,
        },
    }


def empty_fit_block() -> dict:
    """Return a ``fitting`` block of zeros, for a system with no rule fit."""
    return {
        "counts": dict.fromkeys(FIT_COUNTERS, 0),
        "empty_regime_fallback_by_K": {},
        "denominators": {
            "regimes": 0,
            "chosen_regimes": 0,
            "pools": 0,
            "targets": 0,
        },
    }


def sum_totals(blocks: list[dict]) -> dict[str, int]:
    """Sum each counter of ``ALL_COUNTERS`` over the blocks.

    Each block adds its ``counts``, and the counts of its ``evaluation`` and
    ``fitting`` sub-blocks if it has them. A counter that no block has is 0,
    so each key is present.
    """
    totals = dict.fromkeys(ALL_COUNTERS, 0)
    for block in blocks:
        for part in (block, block.get("evaluation"), block.get("fitting")):
            for name, value in (part or {}).get("counts", {}).items():
                totals[name] += int(value)
    return totals


def choose_regime_count(
    excess_by_count: Mapping[int, float], margin: float = 0.05
) -> int:
    """Choose the smallest ``K`` within ``margin`` of the best (v3, section 5).

    ``K`` is the number of regimes. A larger ``K`` always fits the
    calibration data a little better. Thus the rule takes the smallest ``K``
    whose calibration excess mean squared error (MSE) is near the minimum.
    The excess is the absolute ``V(w_K) - V(w*)`` (Theorem P1(a)), not a
    ratio to the better single forecaster.

    Parameters
    ----------
    excess_by_count : Mapping[int, float]
        Mean calibration excess MSE for each candidate ``K`` (squared error
        units).
    margin : float, optional
        Relative margin (dimensionless).

    Returns
    -------
    int
        The chosen ``K``.

    Raises
    ------
    ValueError
        If the mapping is empty, ``margin`` is negative, or a value is not
        finite or is negative.
    """
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if not excess_by_count:
        raise ValueError("choose_regime_count needs at least one candidate K")
    values = {k: float(excess_by_count[k]) for k in sorted(excess_by_count)}
    for count, value in values.items():
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(
                f"excess MSE for K={count} must be finite and >= 0, got {value}"
            )
    # The rule is excess_K <= (1 + margin) * min_K excess_K, on the unrounded
    # float64 values, with K in increasing order. A value at the edge counts
    # as inside. The test uses this expression, because with min = 1.0 it
    # gives 1.0 + 0.05 == 1.05 in float64. The other form,
    # excess - min <= margin * min, puts 1.05 against 1.0 outside. See
    # DEC-0008 A1 (boundary convention) in docs/agent/records/decisions.md.
    # The exact excess is not negative. A negative value is a defect, and
    # it would invert the margin, so the check above refuses it.
    minimum = min(values.values())
    return next(
        count
        for count, value in values.items()
        if value <= (1.0 + margin) * minimum
    )


def _choose_regimes(
    regimes: dict[int, RegimeMap],
    profile: np.ndarray,
    moments: EnsembleMoments,
    config: StudyConfig,
) -> int:
    """Choose ``K`` by the v3 rule on the calibration excess MSE at ``H_ref``.

    The candidates are the ``K`` of ``regimes`` up to
    ``config.regime_max_primary``. The function finds the horizon column by
    its value (``horizons == reference_horizon``). See ``choose_regime_count``
    for the rule.
    """
    column = int(np.nonzero(moments.horizons == config.reference_horizon)[0][0])
    excess = {
        k: regime_regret(regimes[k], profile, moments, column)[0]
        for k in sorted(regimes)
        if k <= config.regime_max_primary
    }
    return choose_regime_count(excess)


def _concat_moments(parts: list[EnsembleMoments]) -> EnsembleMoments:
    """Stack the moments of a number of cells with the same horizons.

    Raises
    ------
    ValueError
        If only some parts have a correlation field or a ``handled`` array.
    """
    if len(parts) == 1:
        return parts[0]
    keys = (
        "mean_cp",
        "mean_plp",
        "sq_cp",
        "sq_plp",
        "cross",
        "analog_seed",
        "est_seed",
        "noise_sens",
    )
    kept_keys = set.intersection(*(set(p.kept) for p in parts))
    correlation = {}
    # All parts must have the field, or no part.
    for key in CORRELATION_FIELDS:
        present = [getattr(p, key) is not None for p in parts]
        if any(present) and not all(present):
            raise ValueError(f"cannot stack moments: only some carry {key!r}")
        correlation[key] = (
            np.concatenate([getattr(p, key) for p in parts])
            if all(present)
            else None
        )
    return EnsembleMoments(
        horizons=parts[0].horizons,
        kept={k: np.concatenate([p.kept[k] for p in parts]) for k in kept_keys},
        handled=_stack_handled(parts),
        clip_entries=_sum_entries(parts),
        clip_cross_ref=stack_optional([p.clip_cross_ref for p in parts]),
        **{
            k: stack_optional([getattr(p, k) for p in parts]) for k in LM_FIELDS
        },
        **correlation,
        **{k: np.concatenate([getattr(p, k) for p in parts]) for k in keys},
    )


def _concat_evals(parts: list[EvaluationDraws]) -> EvaluationDraws:
    """Stack the evaluation draws of a number of cells with the same horizons.

    Raises
    ------
    ValueError
        If only some parts have a ``handled`` array.
    """
    if len(parts) == 1:
        return parts[0]
    stacked = {
        k: np.concatenate([getattr(p, k) for p in parts])
        for k in parts[0].__dict__
        if k
        not in (
            "horizons",
            "handled",
            "clip_entries",
            "clip_sign_ref",
            *LM_FIELDS,
        )
    }
    return EvaluationDraws(
        horizons=parts[0].horizons,
        handled=_stack_handled(parts),
        clip_entries=_sum_entries(parts),
        clip_sign_ref=stack_optional([p.clip_sign_ref for p in parts]),
        **{
            k: stack_optional([getattr(p, k) for p in parts]) for k in LM_FIELDS
        },
        **stacked,
    )


def _stack_handled(parts: list) -> np.ndarray | None:
    """Stack the per-state ``handled`` arrays of a number of cells.

    Return None if no part has one.

    Raises
    ------
    ValueError
        If only some parts have a ``handled`` array.
    """
    present = [p.handled is not None for p in parts]
    if any(present) and not all(present):
        raise ValueError("cannot stack: only some parts carry 'handled'")
    return np.concatenate([p.handled for p in parts]) if all(present) else None


def _sum_entries(parts: list) -> dict[str, int] | None:
    """Add the ``clip_entries`` totals of a number of cells.

    Return None if a part does not have them.
    """
    if any(p.clip_entries is None for p in parts):
        return None
    return {
        k: sum(p.clip_entries[k] for p in parts) for k in parts[0].clip_entries
    }


# Evaluation.
def rule_weights(
    rules: FittedRules,
    split: SplitData,
    noise: float,
    config: StudyConfig,
    horizons: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return the weights of each rule on the evaluation draws of one split.

    A weight of 1 uses only CP, and a weight of 0 uses only PLP. The rules
    are A0 (always CP), A1 (always PLP), A2 (one global weight), A3 (error
    predictor), A4 (closed form from the estimated seeds), A5 (regimes),
    A4o (closed form from the oracle seeds) and A* (the oracle best weight).

    Parameters
    ----------
    rules : FittedRules
        Fitted rules.
    split : SplitData
        Split with evaluation draws and oracle moments.
    noise : float
        Noise level of the split (dimensionless). A deployed rule knows it.
    config : StudyConfig
        Study configuration.
    horizons : np.ndarray
        Horizons of the arrays of the split (steps).

    Returns
    -------
    dict[str, np.ndarray]
        Map from the rule label to the weights (dimensionless), shape
        ``(n, E, nH)``: ``n`` states, ``E`` draws, ``nH`` horizons.
    """
    ev = split.evals
    shape = ev.cp_err.shape
    eps_hat, delta_hat = rules.proxies.seeds(ev, noise)
    profile = deployable_profile(
        ev, rules.proxies, noise, config.steps_per_lyapunov
    )
    regime_map = rules.regimes[rules.chosen_regimes]
    regime = regime_map.assign(profile)
    moments = split.moments
    oracle_cf = closed_form_weight(moments.analog_seed**2, moments.est_seed**2)
    return {
        "A0": np.ones(shape),
        "A1": np.zeros(shape),
        "A2": np.broadcast_to(rules.global_weights[horizons - 1], shape).copy(),
        "A3": rules.predictor.weights(ev.inputs, horizons),
        "A4": np.broadcast_to(
            closed_form_weight(eps_hat**2, delta_hat**2)[..., None], shape
        ).copy(),
        "A5": regime_map.weights[regime][..., horizons - 1],
        "A4o": np.broadcast_to(oracle_cf[:, None, None], shape).copy(),
        "A*": np.broadcast_to(oracle_weight(moments)[:, None, :], shape).copy(),
    }


@dataclass
class RuleScores:
    """Hold the scores of one rule on one split.

    Shapes use ``n`` states, ``E`` draws and ``nH`` horizons.

    Attributes
    ----------
    mse : np.ndarray
        Realized mean squared error against the noise-free truth for each
        horizon, shape ``(nH,)`` (squared error units).
    state_mse_ref : np.ndarray
        Realized squared error of each state at ``H_ref``, averaged over the
        draws, shape ``(n,)`` (squared error units).
    regret : np.ndarray
        Mean exact excess error ``V(w) - V(w*)`` for each horizon, shape
        ``(nH,)`` (Theorem P1(a)) (squared error units).
    agreement : float
        Fraction of the decisive states at ``H_ref`` where the rule gives
        more weight to the better forecaster. It is NaN if no state is
        decisive. The NaN stays visible and is not replaced.
    km_median, rmst : float
        Kaplan-Meier median and restricted mean of the realized horizons
        (Lyapunov times). NaN if the horizons are not contiguous.
    durations, events : np.ndarray
        Realized horizons and event flags, shape ``(n, E)``. Empty if the
        horizons are not contiguous.
    """

    mse: np.ndarray
    state_mse_ref: np.ndarray
    regret: np.ndarray
    agreement: float
    km_median: float
    rmst: float
    durations: np.ndarray = field(default_factory=lambda: np.empty(0))
    events: np.ndarray = field(default_factory=lambda: np.empty(0))


def score_rules(
    weights: dict[str, np.ndarray],
    split: SplitData,
    horizons: np.ndarray,
    config: StudyConfig,
    theta: float,
) -> dict[str, RuleScores]:
    """Score each rule on a split.

    For each rule the blended error is ``w e_C + (1 - w) e_P``. The scores
    are its mean squared error, and its *regret*: the excess over the best
    weight. They are also its agreement with the better forecaster, and the
    Kaplan-Meier summary of its realized horizons. A state is *decisive* if
    the root-mean-square (RMS) errors of CP and PLP at ``H_ref`` differ by a
    factor of at least 1.1.

    Parameters
    ----------
    weights : dict[str, np.ndarray]
        Rule weights, shape ``(n, E, nH)`` (dimensionless).
    split : SplitData
        Split data.
    horizons : np.ndarray
        Horizons (steps).
    config : StudyConfig
        Study configuration.
    theta : float
        Error tolerance of the realized horizons (units of the errors).

    Returns
    -------
    dict[str, RuleScores]
        Scores of each rule.
    """
    ev, moments = split.evals, split.moments
    ref = int(np.nonzero(horizons == config.reference_horizon)[0][0])
    decisive_ratio = np.sqrt(
        moments.sq_cp[:, ref] / np.maximum(moments.sq_plp[:, ref], 1e-300)
    )
    decisive = np.abs(np.log(decisive_ratio)) >= np.log(1.1)
    cp_better = decisive_ratio < 1.0
    contiguous = np.array_equal(horizons, np.arange(1, len(horizons) + 1))
    lt = config.steps_per_lyapunov
    scores: dict[str, RuleScores] = {}
    for name, w in weights.items():
        err = w * ev.cp_err + (1 - w) * ev.plp_err
        sq = err**2
        regret = np.mean(excess_mse(moments, w), axis=(0, 1))
        favors_cp = w[:, :, ref].mean(axis=1) > 0.5
        agreement = (
            float(np.mean(favors_cp[decisive] == cp_better[decisive]))
            if decisive.any()
            else float("nan")
        )
        km_median = rmst = float("nan")
        durations = events = np.empty(0)
        if contiguous:
            durations, events = realized_horizon(
                err - ev.verify_noise, horizons, theta
            )
            curve = kaplan_meier(durations, events, len(horizons))
            km_median, rmst = curve.median() / lt, curve.restricted_mean() / lt
        scores[name] = RuleScores(
            mse=sq.mean(axis=(0, 1)),
            state_mse_ref=sq[:, :, ref].mean(axis=1),
            regret=regret,
            agreement=agreement,
            km_median=km_median,
            rmst=rmst,
            durations=durations,
            events=events,
        )
    return scores
