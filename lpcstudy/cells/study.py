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
* ``rules`` fits the allocation rules on the construction and calibration
  splits.
* ``scoring`` applies the rules to the test split, and measures their
  errors and horizons.
* ``lpcstudy.counts`` counts each clip, replacement and fallback, and puts the
  counts in the ``handling`` block of ``results.json``. Thus no special
  case is silent.

``lpcstudy.run`` calls this module. The folders ``hypotheses``,
``sensitivity``, ``report`` and ``dump`` read its results. Read
``Study.run_cell`` first, then ``rules.fit_rules`` and ``scoring.score_rules``.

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
from pathlib import Path

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.randomness import make_rng
from lpc.state.estimator import StateEstimator
from lpc.state.network import train_estimator
from lpc.systems.orbits import make_flow_step
from lpcstudy.cells.rules import allocator_grid
from lpcstudy.config import StudyConfig
from lpcstudy.counts.cells import cell_handling, cell_id
from lpcstudy.counts.counters import HANDLING_SCHEMA
from lpcstudy.counts.fits import (
    empty_fit_block,
    evaluation_block,
    fit_block,
    oracle_block,
    sum_totals,
)
from lpcstudy.data.build import SPLITS, build_context
from lpcstudy.data.context import SystemContext
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.evaluation.exact import StateOracles, state_oracles
from lpcstudy.evaluation.library import build_library
from lpcstudy.evaluation.moments import ensemble_moments
from lpcstudy.evaluation.scoring import EvaluationDraws, evaluation_draws
from lpcstudy.evaluation.setup import (
    ScoringSetup,
)
from lpcstudy.records import Cell, FittedRules, SplitData

LOG = logging.getLogger("lpcstudy")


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
        self._setups: dict[tuple, ScoringSetup] = {}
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
    ) -> ScoringSetup:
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
        ScoringSetup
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
        self._setups[key] = ScoringSetup(
            ctx=ctx,
            noise=noise,
            estimator=estimator,
            model_step=model_step,
            n_analogs=n_analogs,
            error_clip=self.config.error_clip,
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

        ``totals.run_handling`` writes the count of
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
        library = build_library(ctx, noise, library_size, cfg.horizon_max)
        horizons = (
            np.arange(1, cfg.horizon_max + 1)
            if core
            else np.array(cfg.eval_horizons)
        )
        rows = slice(None) if core else slice(0, cfg.n_test_sweep)
        splits: dict[str, SplitData] = {}
        oracles: dict[str, StateOracles] = {}
        for split in SPLITS if core else ("test",):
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
                self.unit_noise(
                    ctx, split, "oracle", cfg.n_oracle_draws, ctx.embed_dim
                )[rows],
                horizons,
                keep_horizons=(
                    allocator_grid(cfg)
                    if (core and split == "construction")
                    else None
                ),
                keep_draws=cfg.allocator_draws,
                reference_horizon=cfg.reference_horizon,
                half_out=halves,
            )
            # The halves are a copy of sums of the same draws.
            if halves is not None:
                self.dump.record_halves(
                    system, noise, library_size, core, horizons, halves
                )
            evals = (
                self._evaluation_draws(setup, library, split, rows, horizons)
                if with_evals
                else None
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

    def _evaluation_draws(
        self,
        setup: ScoringSetup,
        library: AnalogLibrary,
        split: str,
        rows: slice,
        horizons: np.ndarray,
    ) -> EvaluationDraws:
        """Forecast the evaluation draws of the states ``rows`` of a split.

        They use their own noise streams for the query, the verification and
        the noise-sensitivity draws.
        """
        cfg, ctx = self.config, setup.ctx
        n_draws, n_synth = cfg.n_eval_draws, cfg.noise_sensitivity_draws
        synth = self.unit_noise(
            ctx, split, "noise-sensitivity", n_draws * n_synth, ctx.embed_dim
        )[rows]
        return evaluation_draws(
            setup,
            library,
            split,
            self.unit_noise(ctx, split, "eval", n_draws, ctx.embed_dim)[rows],
            self.unit_noise(ctx, split, "verify", n_draws, cfg.horizon_max)[
                rows
            ],
            horizons,
            cfg.steps_per_lyapunov,
            synth.reshape(len(synth), n_draws, n_synth, ctx.embed_dim),
            reference_horizon=cfg.reference_horizon,
        )
