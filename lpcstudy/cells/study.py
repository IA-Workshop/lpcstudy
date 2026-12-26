"""Make the forecasters of a run, and compute its cells.

A *state* is a start point of a forecast on the trajectory. A *cell* is one
combination (system, noise level, library size, variant). ``Study`` builds and
caches the systems and the trained state estimators, and ``Study.run_cell``
computes one cell. For each state, a cell holds:

* the *oracle moments* ``E[e_C^2]``, ``E[e_P^2]`` and ``E[e_C e_P]`` over the
  noise draws, which fix the best weight (Theorem P1);
* if requested, the *evaluation draws*: noisy forecasts that score the rules.

There are two sizes of cell:

* The *core cell* has ``rho = 1% sigma_x`` and ``n_lib = 10^4``. It has all
  splits and all horizons ``1..H_max``.
* A *sweep cell* has another noise level or library size. It has only the
  test-sweep states and the evaluation horizons.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.randomness import make_rng
from lpc.state.estimator import StateEstimator
from lpc.state.network import TrainedNetwork, train_estimator
from lpc.systems.orbits import make_flow_step
from lpc.systems.spec import SystemSpec
from lpcstudy.cells.handling import HandlingLog
from lpcstudy.cells.rules import allocator_grid
from lpcstudy.config import StudyConfig
from lpcstudy.counts.cells import cell_handling, cell_id
from lpcstudy.data.build import SPLITS, build_context
from lpcstudy.data.context import SystemContext
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.evaluation.exact import StateOracles, state_oracles
from lpcstudy.evaluation.library import build_library
from lpcstudy.evaluation.moments import EnsembleMoments, ensemble_moments
from lpcstudy.evaluation.scoring import EvaluationDraws, evaluation_draws
from lpcstudy.evaluation.setup import ScoringSetup
from lpcstudy.records import Cell, FittedRules, SplitData

LOG = logging.getLogger("lpcstudy")


class Study:
    """Cache the contexts and forecasters, and run the cells.

    A system context and a trained state estimator take much time to make.
    Thus the study makes each one once, and each cell that needs it uses
    the same copy. ``handling`` keeps the counts of clips, replacements and
    fallbacks that the cells make.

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
        self.setup_cache: dict[tuple, ScoringSetup] = {}
        self._networks: dict[tuple, TrainedNetwork] = {}
        self.oracle_cache: dict[tuple, StateOracles] = {}
        self.handling = HandlingLog()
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

        Parameters
        ----------
        ctx : SystemContext
            System context.
        noise : float
            Noise level ``rho``, as a fraction of sigma_x (dimensionless).
        misspec : float, optional
            Relative change of each PLP model parameter, with a random sign
            (``_believed_parameters``).
        n_analogs : int, optional
            Number of analogs that CP averages.
        """
        key = (
            ctx.spec.name,
            ctx.embed_dim,
            ctx.delay,
            noise,
            misspec,
            n_analogs,
        )
        if key in self.setup_cache:
            return self.setup_cache[key]
        network = self._network(ctx, noise)
        params = self.believed_parameters(ctx.spec, misspec)
        model_step = make_flow_step(ctx.spec, params, ctx.interval)
        estimator = StateEstimator(
            ctx=ctx,
            network=network,
            model_step=model_step,
            refine_steps=self.config.estimator_refine_steps,
            starts=ctx.spec.estimator_starts,
        )
        self.setup_cache[key] = ScoringSetup(
            ctx=ctx,
            noise=noise,
            estimator=estimator,
            model_step=model_step,
            n_analogs=n_analogs,
            error_clip=self.config.error_clip,
        )
        return self.setup_cache[key]

    def believed_parameters(
        self, spec: SystemSpec, misspec: float
    ) -> dict[str, float]:
        """Return the parameters that PLP uses at one relative error."""
        rng = make_rng(self.config.seed, spec.name, "misspec")
        return _believed_parameters(spec, misspec, rng)

    def _network(self, ctx: SystemContext, noise: float) -> TrainedNetwork:
        """Return the state estimator of one noise level.

        It is a small neural network. The study trains it once for each noise
        level, and all setups at that level share it.
        """
        key = (ctx.spec.name, ctx.embed_dim, ctx.delay, noise)
        if key in self._networks:
            return self._networks[key]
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
        self._networks[key] = network
        entry = {
            "val_loss_by_width": losses,
            "chosen_width": network.width,
            "seconds": time.time() - start,
            "weights_digest": network.weights_digest(),
        }
        self.estimator_log[str(key)] = entry
        LOG.info("estimator %s trained: %s", key, entry)
        return network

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

        ``purpose`` is the label of the stream, for example ``"oracle"`` or
        ``"eval"``. ``width`` is the last dimension: ``D`` for the noise of
        the query, ``H_max`` for the verification noise.

        Returns
        -------
        np.ndarray
            Unit noise, ``(n_split, n_draws, width)``, for the ``n_split``
            states of the split.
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
        if key not in self.oracle_cache:
            self.oracle_cache[key] = state_oracles(
                ctx, split, self.config.steps_per_lyapunov, self.config.seed
            )
        return self.oracle_cache[key]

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
        system, noise, library_size
            The system name, the noise level ``rho`` (fraction of sigma_x) and
            the number of points in the analog library.
        core : bool
            True for a core cell, False for a sweep cell.
        with_evals : bool
            If True, also compute the evaluation draws.
        label : str, optional
            Variant label.
        embed_dim, misspec, n_analogs : optional
            What the variant changes (``context`` and ``setup``).
        """
        cfg, start = self.config, time.time()
        ctx = self.context(system, embed_dim)
        setup = self.setup(ctx, noise, misspec, n_analogs)
        library = build_library(ctx, noise, library_size, cfg.horizon_max)
        cell = Cell(
            system=system,
            noise=noise,
            library_size=library_size,
            label=label,
            setup=setup,
            splits={},
            oracles={},
            horizons=(
                np.arange(1, cfg.horizon_max + 1)
                if core
                else np.array(cfg.eval_horizons)
            ),
        )
        rows = slice(None) if core else slice(0, cfg.n_test_sweep)
        for split in SPLITS if core else ("test",):
            moments = self._moments(ctx, cell, library, split, core)
            evals = None
            if with_evals:
                evals = self._evaluation_draws(
                    setup, library, split, rows, cell.horizons
                )
            cell.splits[split] = SplitData(moments=moments, evals=evals)
            oracles = self.state_oracles(ctx, split)
            cell.oracles[split] = (
                oracles if core else oracles.subset(np.arange(cfg.n_test_sweep))
            )
        self.handling.record_cell(
            system,
            label,
            cell_id(label, noise, library_size, core),
            cell_handling(
                cell.splits,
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
        return cell

    def _moments(
        self,
        ctx: SystemContext,
        cell: Cell,
        library: AnalogLibrary,
        split: str,
        core: bool,
    ) -> EnsembleMoments:
        """Return the oracle moments of one split of ``cell``.

        If the study dumps the states, the sums over the two halves of the
        draws of a base test split go to the dump. They change no result.
        """
        cfg = self.config
        noise = self.unit_noise(
            ctx, split, "oracle", cfg.n_oracle_draws, ctx.embed_dim
        )
        dumped = (
            self.dump is not None and split == "test" and cell.label == "base"
        )
        halves = {} if dumped else None
        keeps = core and split == "construction"
        moments = ensemble_moments(
            cell.setup,
            library,
            split,
            noise if core else noise[: cfg.n_test_sweep],
            cell.horizons,
            keep_horizons=allocator_grid(cfg) if keeps else None,
            keep_draws=cfg.allocator_draws,
            reference_horizon=cfg.reference_horizon,
            half_out=halves,
        )
        if dumped:
            self.dump.record_halves(
                cell.system,
                cell.noise,
                cell.library_size,
                core,
                cell.horizons,
                halves,
            )
        return moments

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
        query = self.unit_noise(ctx, split, "eval", n_draws, ctx.embed_dim)
        verify = self.unit_noise(ctx, split, "verify", n_draws, cfg.horizon_max)
        synth = self.unit_noise(
            ctx, split, "noise-sensitivity", n_draws * n_synth, ctx.embed_dim
        )[rows]
        return evaluation_draws(
            setup,
            library,
            split,
            query[rows],
            verify[rows],
            horizons,
            cfg.steps_per_lyapunov,
            synth.reshape(len(synth), n_draws, n_synth, ctx.embed_dim),
            reference_horizon=cfg.reference_horizon,
        )


def _believed_parameters(
    spec: SystemSpec, misspec: float, rng: np.random.Generator
) -> dict[str, float]:
    """Return the parameters of the PLP model.

    Each one is multiplied by ``1 + misspec`` or ``1 - misspec``, with a random
    sign. This gives an intentionally wrong model for the robustness checks.
    """
    params = dict(spec.params)
    if misspec <= 0:
        return params
    signs = rng.choice([-1.0, 1.0], size=len(params))
    return {
        k: v * (1.0 + misspec * s)
        for (k, v), s in zip(params.items(), signs, strict=True)
    }
