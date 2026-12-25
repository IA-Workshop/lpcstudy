"""Hold and write the state dump: one value for each state of a run."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lpcstudy.config import StudyConfig
from lpcstudy.dump.arrays import (
    clean,
    core_arrays,
    meta_arrays,
    record_arrays,
    rule_arrays,
    sweep_arrays,
)
from lpcstudy.dump.split_arrays import split_arrays

EXTRA_GROUPS: tuple[str, ...] = ("h1a/", "h1c/")
"""Key prefixes that ``StateDump.record_extra`` accepts.

These are the groups that schema /2 adds.
"""


class StateDump:
    """Hold the per-state arrays of one run until the run writes them.

    docs/states_file.md gives the schema. The run gives arrays to the
    collector from four places:

    * ``Study.run_cell`` calls ``record_halves``.
    * ``convergence_check`` calls ``record_v4``.
    * ``qn_noise_redundancy`` calls ``record_qn``.
    * ``run_system`` calls ``record_extra`` for the H1a and H1c arrays of
      schema /2, then ``collect`` and ``write``.

    The collector never gives a value back to the study.
    """

    def __init__(self) -> None:
        """Start with no records."""
        self._halves: dict[tuple, dict[str, np.ndarray]] = {}
        self._v4: dict[str, dict[str, np.ndarray]] = {}
        self._qn: dict[str, dict[str, np.ndarray]] = {}
        self._extra: dict[str, dict[str, np.ndarray]] = {}

    def record_halves(
        self,
        system: str,
        noise: float,
        library_size: int,
        core: bool,
        horizons: np.ndarray,
        halves: dict[str, np.ndarray],
    ) -> None:
        """Store copies of the half-draw moments of the test split of a cell.

        ``core`` is True for the core cell (all horizons, all test states),
        and False for a sweep cell. ``horizons`` holds the horizon of each
        column (steps). ``halves`` is the ``half_out`` of
        ``ensemble_moments``.

        Raises
        ------
        TypeError
            If an array has a dtype that ``clean`` refuses.
        """
        self._halves[(system, float(noise), int(library_size), bool(core))] = {
            "horizons": clean("horizons", horizons),
            **{k: clean(k, v) for k, v in halves.items()},
        }

    def record_v4(self, system: str, arrays: dict[str, np.ndarray]) -> None:
        """Store the arrays of the convergence check V4 for a system.

        The keys are those of the ``v4/`` group, without the prefix.

        Raises
        ------
        TypeError
            If an array has a dtype that ``clean`` refuses.
        """
        self._v4[system] = {k: clean(f"v4/{k}", v) for k, v in arrays.items()}

    def record_extra(self, system: str, arrays: dict[str, np.ndarray]) -> None:
        """Store arrays under their full keys (``h1a/`` and ``h1c/``).

        Only these two groups of schema /2 can come in this way. The method
        records each key one time only. Thus it never silently replaces a
        key of schema ``/1`` or of another group.

        Raises
        ------
        ValueError
            If a key is outside ``h1a/`` and ``h1c/``, or if the system
            already has the key.
        TypeError
            If an array has a dtype that ``clean`` refuses.
        """
        recorded = self._extra.get(system, {})
        for key in arrays:
            if not key.startswith(EXTRA_GROUPS):
                raise ValueError(
                    f"record_extra takes keys under {EXTRA_GROUPS}, got {key!r}"
                )
            if key in recorded:
                raise ValueError(
                    f"record_extra: {key!r} is already recorded for {system}"
                )
        self._extra.setdefault(system, {}).update(
            {k: clean(k, v) for k, v in arrays.items()}
        )

    def record_qn(
        self, system: str, kind: str, arrays: dict[str, np.ndarray]
    ) -> None:
        """Store the Q-N arrays of one profile kind.

        The keys are those of ``qn/<kind>/``, without that prefix.

        Raises
        ------
        TypeError
            If an array has a dtype that ``clean`` refuses.
        """
        self._qn.setdefault(system, {}).update(
            {
                f"{kind}/{k}": clean(f"qn/{kind}/{k}", v)
                for k, v in arrays.items()
            }
        )

    def _cell_halves(
        self, system: str, noise: float, library_size: int, rows: int | None
    ) -> dict[str, np.ndarray]:
        """Return the half-draw moments of a sweep cell.

        If the sweep cell has its own record, the method returns it. If not,
        it returns the first ``rows`` states of the core cell with the same
        noise and library size. If ``rows`` is None, it returns all states.

        Raises
        ------
        KeyError
            If no record has this noise level and library size.
        """
        key = (system, float(noise), int(library_size))
        if (*key, False) in self._halves:
            return self._halves[(*key, False)]
        if (*key, True) in self._halves:
            core = self._halves[(*key, True)]
            if rows is None:
                return core
            return {
                k: v if k in ("horizons", "n_draws") else v[:rows]
                for k, v in core.items()
            }
        raise KeyError(
            f"no half-draw moments were recorded for {system} rho={noise:g} "
            f"n_lib={library_size}: Study.run_cell did not see it with the "
            "dump on"
        )

    def collect(
        self,
        system: str,
        core,
        rules,
        weights: dict[str, np.ndarray],
        scores: dict,
        noise_cells: dict,
        library_cells: dict,
        cfg: StudyConfig,
    ) -> dict[str, np.ndarray]:
        """Build each array of the file of a system and drop its records.

        ``weights`` and ``scores`` belong to the test split of the core cell.
        docs/states_file.md describes the keys of the result.

        Raises
        ------
        KeyError
            If the system has no half-draw record, V4 arrays, Q-N arrays
            or extra (``h1a/`` and ``h1c/``) arrays.
        ValueError
            If the core horizons are not 1..H_max, or if ``rule_arrays`` or
            ``split_arrays`` raises.
        TypeError
            If an array is not float64, int, bool or str (``clean``).
        """
        _check_horizons(core, cfg)
        size = (float(core.noise), int(core.library_size))
        halves = self._halves[(system, *size, True)]
        sweep_cells = (*noise_cells.values(), *library_cells.values())
        groups = [
            meta_arrays(core, rules, cfg),
            core_arrays(core, rules, halves, cfg),
            rule_arrays(core, weights, scores, cfg),
            record_arrays(core),
            split_arrays(core, rules, weights, cfg, halves),
            *self._sweep_groups(system, sweep_cells, cfg.reference_horizon),
            {f"v4/{k}": v for k, v in self._v4.pop(system).items()},
            {f"qn/{k}": v for k, v in self._qn.pop(system).items()},
            self._extra.pop(system),
        ]
        out = {k: clean(k, v) for group in groups for k, v in group.items()}
        for key in [k for k in self._halves if k[0] == system]:
            del self._halves[key]
        return out

    def _sweep_groups(
        self, system: str, sweep_cells: tuple, reference_horizon: int
    ) -> list[dict[str, object]]:
        """Return the ``sweep/`` arrays of each distinct cell."""
        cells: dict[tuple[float, int], object] = {}
        for cell in sweep_cells:
            cells.setdefault((float(cell.noise), int(cell.library_size)), cell)
        groups = []
        for key, cell in cells.items():
            rows = len(cell.splits["test"].moments.sq_cp)
            half = self._cell_halves(system, *key, rows=rows)
            groups.append(sweep_arrays(cell, half, reference_horizon))
        return groups

    @staticmethod
    def write(path: Path, arrays: dict[str, np.ndarray]) -> int:
        """Write the archive, uncompressed, and return its size (bytes).

        ``path`` is ``<out>/states/<system>.npz``. The method makes the
        folder if it does not exist. ``arrays`` is the output of
        :meth:`collect`.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        return path.stat().st_size


def _check_horizons(core, cfg: StudyConfig) -> None:
    """Make sure that column ``h - 1`` of the core cell holds horizon ``h``.

    Raises
    ------
    ValueError
        If it does not, for an evaluation horizon.
    """
    wanted = np.array(cfg.eval_horizons)
    if not np.array_equal(np.asarray(core.horizons)[wanted - 1], wanted):
        raise ValueError(
            "the core horizons are not 1..H_max, so the evaluation columns "
            "are not at h - 1"
        )
