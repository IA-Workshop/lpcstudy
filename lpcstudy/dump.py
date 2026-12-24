"""Collect the per-state arrays of a run and write ``states/<system>.npz``.

The study design is docs/study/proposal_and_methods_v3.md (v3). A normal
run keeps only summary numbers in ``results.json``. The rehearsal
diagnostics in ``tools/rehearsal_diagnostics.py`` need the numbers behind
them, state by state. They also need the Levenberg-Marquardt (LM) data of
each estimate, which the reproducibility checks use. LM is the iterative
search that estimates each start state. This module collects those arrays
and writes one file for each core system. Only the command-line flag
``--states-dump`` turns it on. A sealed (confirmatory) run can carry the
flag (ledger seq 51 in docs/agent/governance/ledger.jsonl). The ``meta/``
group holds the seed ID, never the seed value.

``pipeline.Study.run_cell``, ``experiments`` and ``qn`` give arrays
to ``StateDump``. ``__main__`` writes the file, and
``tools/rehearsal_diagnostics.py`` reads it.

Terms
    A *state* is a start point of a forecast on the trajectory. *CP* is the
    analog forecaster (context parroting). It copies the future of the
    nearest past delay vector. *PLP* is the physics-based forecaster
    (latent-state propagation). It estimates the hidden state, then
    integrates the known equations. ``e_C`` and ``e_P`` are the CP and PLP
    forecast errors against the noise-free truth. *Oracle* values use the
    true state. *Deployable* values use only the observations. The
    *deployable profile* holds the deployable estimates of the four local
    predictability conditions: recurrence, observability, instability and
    noise sensitivity. The *rules* A0 to A5, A4o and A* are the allocation
    rules of v3, section 5. Each rule gives a weight on CP.

Bitwise neutrality
    The dump only reads. Each array is a copy of a value that the run
    computes for its own use, or a pure function of such arrays. No value
    goes back into the study. The dump adds only two computations:

    * the second moments of the two halves of the oracle draws, with the
      same draws summed in the same chunks
      (``ensemble_moments(half_out=...)``).
    * the forecasts of the draw-count convergence check V4 (v3, section 6)
      at 2 and 4 Lyapunov times (``experiments.convergence_check``). They
      use the same noise and the same bootstrap index sets, so they draw
      no random number.

    With the flag off, ``Study.dump`` is None and no line of this module
    runs. With the flag on, ``results.json`` is bitwise the same, except
    for one provenance leaf, ``provenance.states_dump``.

    The ``split/`` group of schema /3 adds only pure functions of stored
    arrays. The module evaluates them after the run has used those arrays.
    They are the clean delay vectors (``delay_vectors`` of the stored
    trajectory), the oracle and deployable profiles, and the characteristic
    horizons. The per-draw evaluation errors, verification noise, rule
    weights and full-grid half-draw moments of the group are copies of
    arrays that the run already holds.

Schema version
    Version ``/2`` adds the ``h1c/`` and ``h1a/`` groups. Each key of
    ``/1`` keeps its name and meaning. Version ``/3`` adds the ``split/``
    group and six ``meta/`` keys. Each key of ``/2`` keeps its name and
    meaning. More keys went into ``split/test/`` and
    ``split/calibration/`` before any ``/3`` dump was used for results, so
    the version string stayed ``/3``. These keys are the per-draw
    evaluation errors and verification noise, the A2 and A4 weights, and
    the full-grid half-draw moments.

File format
    The file is a NumPy ``.npz`` archive. It is uncompressed and never
    needs ``allow_pickle``. Keys are ``/``-separated. The dtypes are
    float64, int64, bool and unicode string. The shapes below use these
    letters:

    * ``n``: the test states of the system in time order (``n_test``).
    * ``E``: the evaluation draws.
    * ``M``: the oracle draws.
    * ``k``: the evaluation horizons.
    * ``nS``: the test-sweep states (``n_test_sweep``).
    * ``R``: the rules.

``meta/``
    * ``schema`` (str, ``SCHEMA``), ``system``, ``seed_id`` and ``preset``
      (str).
    * ``n_oracle_draws``, ``n_eval_draws``, ``steps_per_lyapunov`` and
      ``reference_horizon`` (int64 scalars).
    * ``draw_counters`` (str ``(8,)``): the column names of each
      ``*_handled`` array.

    Schema /3 adds these keys:

    * ``horizons_full`` (int64 ``(H_max,)``): ``1..H_max``, the columns of
      the full-grid moments of ``split/``.
    * ``allocator_grid`` (int64 ``(nG,)``): the horizons of the outputs of
      the A3 network, ``ErrorPredictor.grid``.
    * ``allocator_draws`` (int64): ``K``, the number of oracle draws for
      each construction state that A3 trains on.
    * ``core_noise`` (float64): the noise level ``rho`` of the core cell.
    * ``horizon_threshold`` (float64): the primary threshold ``theta`` of
      ``split/<s>/T``.
    * ``n_test_sweep`` (int64): ``nS``.

``core/``
    The test split of the core cell. State ``i`` is the ``i``-th test state
    in time order.

    * ``horizons`` (int64 ``(k,)``, steps) and ``ref_index`` (int64
      scalar): the position of ``H_ref`` in ``horizons``.
    * ``E_C``, ``E_P``, ``C`` (``(n, k)``): ``E[e_C^2]``, ``E[e_P^2]``
      and ``E[e_C e_P]`` over the ``M`` oracle draws. These are the
      ``sq_cp``, ``sq_plp`` and ``cross`` fields of the moments.
    * ``w_star`` (``(n, k)``): the clipped oracle weight,
      ``oracle_weight`` of these moments.
    * The same four arrays for the two halves of the draws: ``E_C_A``,
      ``E_P_A``, ``C_A``, ``w_star_A`` (draws ``[0, M/2)``) and
      ``E_C_B``, ``E_P_B``, ``C_B``, ``w_star_B`` (draws ``[M/2, M)``).
      ``half_n_draws`` (int64 ``(2,)``) holds the sizes of the halves.
      For even ``M``, ``(E_C_A + E_C_B) / 2`` is ``E_C`` up to round-off.
    * ``abs_C`` (``(n, k)``): the mean absolute cross term
      ``mean |e_C e_P|`` over all the draws. It is the exact scale of the
      round-off bound for ``C``. The squares are positive, so ``E_C`` and
      ``E_P`` are their own scale.
    * ``eps_s`` (``analog_seed``), ``delta`` (``est_seed``), ``N`` (the
      oracle noise sensitivity), ``nu``, ``Lambda_bar``, ``d`` (the local
      dimension) and ``g_H_ref`` (the oracle gain at ``H_ref``): each
      ``(n,)``.
    * ``R`` (``(n, E)``): the recurrence distance of the evaluation draws.
    * ``profile`` (``(n, E, 4)``): the deployable profile.
    * ``a5_leaf`` (int64 ``(n, E)``) and ``a5_leaf_calibration`` (int64
      ``(n_cal, E)``): the leaf ID (``tree.apply``) of the A5 tree with the
      chosen number of leaves K, for each (state, draw). The leaf
      ``fitted/a5_leaf_digest`` is the digest of ``a5_leaf_calibration``
      followed by ``a5_leaf``, each in C order.
    * ``weight_href/<A2|A3|A4|A5>`` (``(n, E)``): the rule weight at
      ``H_ref`` for each evaluation draw.
    * ``state_mse/<rule>`` (``(n, k)``, ``rule`` in A0 to A5, A4o, A*):
      the realized squared error of the rule, as the mean over the ``E``
      draws at each horizon. The ``H_ref`` column is the per-state score
      that the verdicts use (``RuleScores.state_mse_ref``).
    * ``oracle_state`` (int64 ``(n, 3)``): the sentinel flags of the state
      oracles.

``handling/<construction|calibration|test>/``
    The clip and replacement counts of the core cell. The group covers all
    three splits, because the cell record of the run pools them.

    * ``oracle_handled`` and ``eval_handled`` (int64 ``(n_s, 8)``): the
      ``handled`` counts of each state. ``meta/draw_counters`` names the
      columns. One column is the clipped draws at ``H_ref``.
    * ``oracle_clip_entries`` and ``eval_clip_entries`` (int64 ``(3,)``):
      the totals over (state, draw, horizon) of the clipped CP, clipped PLP
      and non-finite error entries. The names are ``clip_entry_names``, a
      str ``(3,)`` array in the ``meta/`` group. The sums over the splits
      are the counts with the same names in the cell record.

``lm/<construction|calibration|test>/``
    The LM data of each estimate of the core cell. The group covers all
    three splits, because the LM summaries of the run pool them. ``n_s`` is
    the number of states of the split.

    * ``oracle_residual`` (float64), ``oracle_accepted`` (int64) and
      ``oracle_late`` (bool or int64, as the run stored it), each
      ``(n_s, M)``. Also ``eval_residual``, ``eval_accepted`` and
      ``eval_late``, each ``(n_s, E)``.
    * For each estimate, the arrays hold the final cost
      ``c = ||X_t - G'(u_hat)||^2`` (``lm_residual``, the ``c`` of
      ``c / rho^2``), the number of accepted iterations and the
      late-progress flag.

``sweep/rho=<g>|n_lib=<n>/``
    One group for each distinct cell of the noise and library sweeps. The
    states are the first ``nS`` test states. The core cell appears as its
    own sweep view.

    * ``w_star_href`` and ``err_corr_href`` (``(nS,)``): ``w*(H_ref)`` and
      the correlation of the CP and PLP errors over the oracle draws.
    * ``E_C``, ``E_P``, ``C`` (``(nS,)``): the full second moments at
      ``H_ref``. ``abs_C`` is the mean absolute cross term, the exact scale
      of the round-off bound for ``C``.
    * ``E_C_A``, ``E_P_A``, ``C_A``, ``E_C_B``, ``E_P_B``, ``C_B``
      (``(nS,)``): the half-draw second moments at ``H_ref``, with
      ``half_n_draws`` (int64 ``(2,)``).

``v4/``
    The arrays of the convergence check V4, for the first
    ``convergence_states`` test states. ``nM`` is the number of draw counts
    and ``nV`` the number of states.

    * ``M`` (int64 ``(nM,)``) and ``horizons`` (int64 ``(3,)``): ``H_ref``,
      2 Lyapunov times and 4 Lyapunov times.
    * ``w_hat`` (``(nM, nV, 3)``): the weight estimated from the first
      ``M`` draws, for each state and horizon.
    * ``half_width`` (same shape): half the width of its 95% bootstrap
      interval, from 200 resamples with the production indices.
    * ``signed_dev`` (same shape): ``w_hat`` minus the estimate from all
      the draws, with its sign.
    * ``w_ref`` (``(nV, 3)``): the estimate from all the draws.
    * The ``H_ref`` column comes from the production forecast. The other
      two come from a second forecast of the same states and draws. The
      module compares the ``H_ref`` column of the second forecast bitwise
      with the production column. ``extra_href_equal`` (bool) holds the
      result. ``extra_href_diff`` is the number of entries whose bit
      patterns differ or that are NaN, because the comparison is strict.
      ``extra_handled`` (int64 ``(nV, 8)``) counts the handling of the
      second forecast. ``extra_clip_entries`` (int64 ``(3,)``) gives its
      totals over all three horizons, with the names
      ``extra_clip_entry_names``.
    * The median over states of ``half_width[m, :, 0]`` is the leaf
      ``validation/convergence/<M>/median_half_width``. The mean of
      ``abs(signed_dev[m, :, 0])`` is ``mean_abs_dev_from_max``.

``h1c/``
    Schema /2. The arrays of H1c, "horizon law: horizon grows with log
    tolerance at rate 1/Lambda" (v3, section 2). The states are the test
    states in time order. ``nT`` is the number of admissible thresholds.

    * ``thresholds`` (``(nT,)``).
    * For ``PLP`` and ``CP``: ``<name>/ratio`` (``(n,)``) is the per-state
      ratio ``Lambda_bar x slope``. It is NaN where the state is not
      eligible. ``<name>/eligible`` is bool ``(n,)``.
    * The ratios of the eligible states, in order, are the array that
      ``h1.h1c_ratio_block`` receives. Its median and interval are
      the H1c leaves.

``h1a/``
    Schema /2. The arrays of H1a, "the analog seed shrinks with library
    size as nearest-neighbor theory predicts" (v3, section 2). The states
    are the ``nS`` test-sweep states. ``nL`` is the number of library
    sizes, and ``nR`` the number of noise levels.

    * ``noise_levels`` (float64 ``(nR,)``) and ``n_lib`` (float64
      ``(nL,)``): the sorted levels and sizes.
    * ``local_dim`` and ``inverse_dim`` (``(nS,)``): the Levina-Bickel
      local dimension and its inverse (``S / (k - 1)``), before the finite
      filter.
    * ``rho=<g>/seed_sq`` (``(nS, nL)``, one for each level): the squared
      analog seed errors of the library cells, before the filter.
    * The production keeps the states where each ``seed_sq`` and
      ``inverse_dim`` is finite. The medians, the reference
      ``mean(inverse_dim)`` and the fit statistics of the H1a leaves come
      from these arrays.

``qn/<oracle|deployable>/``
    The arrays of the estimate Q-N, "how much does N add to the other
    three?" (v3, section 2). The states are the test states in time order.

    * ``x_test`` (``(n, 4)``): the profile of the kind. For the deployable
      kind, it is the profile of the first evaluation draw.
    * ``w_star`` and ``log_t`` (``(n,)``, ``log_t`` is the log state
      horizon): the inputs of the targets.
    * For each target (``logit_w_interior``, ``w_zero_indicator``,
      ``log_horizon``): ``<target>/pred3`` and ``<target>/pred4``
      (``(n,)``) are the predictions of the models with three and with four
      profile coordinates, for each test state. ``<target>/y`` (``(n,)``)
      is the target, with the placeholder ``0.0`` outside the domain.
      Nothing reads the placeholder. ``<target>/domain`` is bool ``(n,)``.

``split/<construction|calibration|test>/``
    Schema /3: the core cell, each split, with ``n_s`` states in time
    order. Row ``i`` of each array of a split is the same state.

    * ``state_index`` (int64 ``(n_s,)``): the time index ``t`` (steps) of
      the state on the evaluation trajectory (``ctx.split_indices``). The
      test-sweep states of the ``sweep/`` and ``h1a/`` groups are the
      first ``nS`` rows of ``split/test/``.
    * ``delay_clean`` (``(n_s, D)``): the noise-free delay vector
      ``X_t = (x_t, x_{t-tau}, ..., x_{t-(D-1) tau})``. It is
      ``delay_vectors`` of the normalized observable
      ``(x - mean) / sigma_x`` of the run. The units are ``sigma_x``, the
      units of each error and of ``rho``.
    * ``delay_eval`` (``(n_s, E, D)``): the noisy delay vectors
      ``X_t + rho z`` that CP, PLP and A3 received on each evaluation draw
      (``EvaluationDraws.inputs``, same units).
    * ``E_C``, ``E_P``, ``C`` (``(n_s, H_max)``): the oracle moments over
      all ``M`` draws on the full grid ``meta/horizons_full``, as in
      ``core/``. The core cell computes each split on ``1..H_max``, so the
      module computes nothing again. For the construction split, these are
      the moments that A2 and the A5 targets were fitted on.
    * ``eps_s``, ``delta``, ``N``, ``Lambda_bar`` (``(n_s,)``): as in
      ``core/``.
    * ``profile_oracle`` (``(n_s, 4)``): the oracle profile as Q-N builds
      it, ``(ln(eps_s/rho), ln(delta/rho), Lambda_bar x
      steps_per_lyapunov, ln(N + 0.01))`` (``records.oracle_profile``).
    * ``profile_deployable`` (``(n_s, E, 4)``): the deployable profile of
      each evaluation draw (``deployable_profile``). For the test split, it
      is ``core/profile``.
    * ``T`` (int64 ``(n_s,)``, steps) and ``T_censored`` (bool
      ``(n_s,)``): the characteristic horizon of the oracle hybrid at
      ``meta/horizon_threshold`` (``state_horizon_target``). Where the
      error never exceeds the threshold, ``T = H_max`` and ``T_censored``
      is True.
    * ``a3_weight`` (``(n, E, k)``, test split only): the A3 weight of each
      evaluation draw at the evaluation horizons ``core/horizons``.
    * ``a3_train/inputs`` (``(n_c, K, D)``), ``a3_train/cp_err`` and
      ``a3_train/plp_err`` (``(n_c, K, nG)``), construction split only:
      the noisy delay vectors and the per-draw CP and PLP errors at
      ``meta/allocator_grid`` that A3 was trained on. They come from
      ``EnsembleMoments.kept``, the first ``K`` oracle draws of each state.
      A3 trains on these per-draw errors, not on moments.
    * ``cp_err`` and ``plp_err`` (``(n_s, E, k)``, test and calibration
      splits): the CP and PLP error of each evaluation draw against the
      noise-free truth, at ``core/horizons``. They come from
      ``EvaluationDraws.cp_err`` and ``plp_err``, after the clipping of
      the run, in units of ``sigma_x``. ``score_rules`` blends these
      errors.
    * ``cp_err_full`` and ``plp_err_full`` (``(n, E, H_max)``, test split
      only): the same errors on the full grid ``meta/horizons_full``. The
      columns ``core/horizons - 1`` are ``cp_err`` and ``plp_err``.
    * ``verify_noise`` (``(n, E, H_max)``, test split only): the
      verification noise ``rho z`` on the observed truth of each
      evaluation draw (``EvaluationDraws.verify_noise``). ``score_rules``
      takes the realized horizon of a rule (``oracle.realized_horizon``,
      threshold ``meta/horizon_threshold``) from ``blend - verify_noise``.
      This difference is the error of the blend against the noisy truth.
    * ``a2_weight`` and ``a4_weight`` (``(n, E, k)``, test split only):
      the A2 and A4 weight of each evaluation draw at ``core/horizons``,
      as ``a3_weight``. A0 is the weight 1 and A1 the weight 0 on each
      draw. Thus ``core/state_mse/<rule>`` of A0 to A4 is
      ``mean_j (w e_C + (1 - w) e_P)^2`` over the draws ``j`` of these
      arrays, at each evaluation horizon. That of A5 at ``H_ref`` uses
      ``core/weight_href/A5`` and the ``core/ref_index`` column.
    * ``E_C_A``, ``E_P_A``, ``C_A``, ``E_C_B``, ``E_P_B``, ``C_B``
      (``(n, H_max)``, test split only): the half-draw moments of
      ``core/E_C_A`` and the others, on the full grid
      ``meta/horizons_full``. ``core/half_n_draws`` gives the sizes of the
      halves.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .allocation import deployable_profile, state_horizon_target
from .config import StudyConfig
from .data import SPLITS
from .embedding import delay_vectors
from .ensemble import DRAW_COUNTERS, ENTRY_COUNTERS
from .oracle import characteristic_horizon, hybrid_mse, oracle_weight
from .records import oracle_profile

SCHEMA = "lpcstudy.states/3"
"""Schema version key (``meta/schema``).

A change of a key or a shape in the module docstring changes the version.
"""

EXTRA_GROUPS: tuple[str, ...] = ("h1a/", "h1c/")
"""Key prefixes that ``StateDump.record_extra`` accepts.

These are the groups that schema /2 adds.
"""

V4_MULTIPLES: tuple[int, ...] = (2, 4)
"""Horizons of the V4 arrays after ``H_ref``, in Lyapunov times.

``H_ref`` itself is the first column.
"""

HALF_NAMES: tuple[tuple[str, str], ...] = (
    ("sq_cp", "E_C"),
    ("sq_plp", "E_P"),
    ("cross", "C"),
)
"""Pairs of a key stem of ``ensemble_moments(half_out=...)`` and a dump name.
"""


def clean(name: str, value: object) -> np.ndarray:
    """Return a copy of ``value`` as a dump array.

    The result is float64, int64, bool or a unicode string. A signed integer
    becomes int64. The function refuses all other dtypes and does not
    convert them, so no value changes silently.

    Parameters
    ----------
    name : str
        Key, for the error message.
    value : object
        Array-like value.

    Returns
    -------
    np.ndarray
        An independent copy. A write to it never changes the study array.

    Raises
    ------
    TypeError
        If the dtype is not float64, a signed integer, bool or unicode
        string. For example, a float32 or an object array.
    """
    array = np.array(value, copy=True)
    kind = array.dtype.kind
    if kind == "f" and array.dtype.itemsize == 8 or kind in "bU":
        return array
    if kind == "i":
        return array.astype(np.int64)
    raise TypeError(
        f"dump array {name!r} has dtype {array.dtype}; "
        "need float64, int, bool or str"
    )


class StateDump:
    """Hold the per-state arrays of one run until the run writes them.

    The module docstring gives the schema. The run gives arrays to the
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

        Parameters
        ----------
        system : str
            System name.
        noise, library_size : float, int
            The cell: noise level (fraction of sigma_x) and library size
            (points).
        core : bool
            True for the core cell (all horizons, all test states), False
            for a sweep cell.
        horizons : np.ndarray
            Horizons of the columns (steps).
        halves : dict[str, np.ndarray]
            The ``half_out`` of ``ensemble_moments``.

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

        Parameters
        ----------
        system : str
            System name.
        core : Cell
            The core cell (all splits and horizons, with evaluation draws).
        rules : FittedRules
            The rules fitted on the core cell.
        weights : dict[str, np.ndarray]
            Rule weights of the test split, shape ``(n, E, nH)`` for ``nH``
            horizons (``experiments._evaluate``, dimensionless).
        scores : dict
            The rule scores of the test split.
        noise_cells, library_cells : dict
            The sweep cells, with the keys ``rho`` and ``(rho, n_lib)``.
        cfg : StudyConfig
            Configuration.

        Returns
        -------
        dict[str, np.ndarray]
            The arrays, keyed as in the module docstring.

        Raises
        ------
        KeyError
            If the system has no half-draw record, V4 arrays, Q-N arrays
            or extra (``h1a/`` and ``h1c/``) arrays.
        ValueError
            If the core horizons are not 1..H_max, if the per-state mean
            squared error (MSE) of a rule at ``H_ref`` differs from the
            score that the verdicts use, or if ``split_arrays`` raises.
        TypeError
            If an array is not float64, int, bool or str (``clean``).
        """
        if not np.array_equal(
            np.asarray(core.horizons)[np.array(cfg.eval_horizons) - 1],
            np.array(cfg.eval_horizons),
        ):
            raise ValueError(
                "the core horizons are not 1..H_max, so the evaluation columns "
                "are not at h - 1"
            )
        halves = self._halves[
            (system, float(core.noise), int(core.library_size), True)
        ]
        groups = [
            _meta_arrays(core, rules, cfg),
            _core_arrays(core, rules, halves, cfg),
            _rule_arrays(core, weights, scores, cfg),
            _record_arrays(core),
            split_arrays(core, rules, weights, cfg, halves),
        ]
        cells: dict[tuple[float, int], object] = {}
        for cell in (*noise_cells.values(), *library_cells.values()):
            cells.setdefault((float(cell.noise), int(cell.library_size)), cell)
        for key, cell in cells.items():
            rows = len(cell.splits["test"].moments.sq_cp)
            half = self._cell_halves(system, *key, rows=rows)
            groups.append(_sweep_arrays(cell, half, cfg.reference_horizon))
        groups += [
            {f"v4/{k}": v for k, v in self._v4.pop(system).items()},
            {f"qn/{k}": v for k, v in self._qn.pop(system).items()},
            self._extra.pop(system),
        ]
        out = {
            name: clean(name, value)
            for group in groups
            for name, value in group.items()
        }
        for key in [k for k in self._halves if k[0] == system]:
            del self._halves[key]
        return out

    @staticmethod
    def write(path: Path, arrays: dict[str, np.ndarray]) -> int:
        """Write the archive, uncompressed, and return its size.

        Parameters
        ----------
        path : Path
            ``<out>/states/<system>.npz``. The method makes the folder if
            it does not exist.
        arrays : dict[str, np.ndarray]
            The output of :meth:`collect`.

        Returns
        -------
        int
            File size in bytes.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        return path.stat().st_size


def _meta_arrays(core, rules, cfg: StudyConfig) -> dict[str, object]:
    """Return the ``meta/`` group: the settings that a reader needs."""
    return {
        "meta/schema": SCHEMA,
        "meta/system": core.system,
        "meta/seed_id": cfg.seed_id,
        "meta/preset": cfg.name,
        "meta/n_oracle_draws": cfg.n_oracle_draws,
        "meta/n_eval_draws": cfg.n_eval_draws,
        "meta/steps_per_lyapunov": cfg.steps_per_lyapunov,
        "meta/reference_horizon": cfg.reference_horizon,
        "meta/draw_counters": np.array(DRAW_COUNTERS),
        "meta/clip_entry_names": np.array(ENTRY_COUNTERS),
        "meta/horizons_full": np.asarray(core.horizons),
        "meta/allocator_grid": rules.predictor.grid,
        "meta/allocator_draws": cfg.allocator_draws,
        "meta/core_noise": float(core.noise),
        "meta/horizon_threshold": float(cfg.primary_threshold),
        "meta/n_test_sweep": cfg.n_test_sweep,
    }


def _core_arrays(
    core, rules, halves: dict[str, np.ndarray], cfg: StudyConfig
) -> dict[str, object]:
    """Return the ``core/`` arrays that no rule weight enters."""
    test = core.splits["test"]
    m, ev, oracles = test.moments, test.evals, core.oracles["test"]
    ref = cfg.reference_horizon
    cols = np.array(cfg.eval_horizons) - 1
    out: dict[str, object] = {
        "core/horizons": np.array(cfg.eval_horizons),
        "core/ref_index": cfg.eval_horizons.index(ref),
    }
    for stem, name in HALF_NAMES:
        out[f"core/{name}"] = getattr(m, stem)[:, cols]
        for tag in ("A", "B"):
            out[f"core/{name}_{tag}"] = halves[f"{stem}_{tag}"][:, cols]
    out["core/abs_C"] = halves["abs_cross"][:, cols]
    out["core/w_star"] = oracle_weight(m)[:, cols]
    for tag in ("A", "B"):
        half = dataclasses.replace(
            m, **{stem: halves[f"{stem}_{tag}"] for stem, _ in HALF_NAMES}
        )
        out[f"core/w_star_{tag}"] = oracle_weight(half)[:, cols]
    profile, cal_profile = (
        deployable_profile(
            evals, rules.proxies, core.noise, cfg.steps_per_lyapunov
        )
        for evals in (ev, core.splits["calibration"].evals)
    )
    tree = rules.regimes[rules.chosen_regimes].tree
    out.update(
        {
            "core/half_n_draws": halves["n_draws"],
            "core/eps_s": m.analog_seed,
            "core/delta": m.est_seed,
            "core/N": m.noise_sens,
            "core/nu": oracles.nu,
            "core/Lambda_bar": oracles.growth,
            "core/d": oracles.local_dim,
            "core/g_H_ref": oracles.gains[:, ref - 1],
            "core/oracle_state": oracles.handled,
            "core/R": ev.distance,
            "core/profile": profile,
            "core/a5_leaf": _leaf_ids(tree, profile),
            "core/a5_leaf_calibration": _leaf_ids(tree, cal_profile),
        }
    )
    return out


def _leaf_ids(tree, profile: np.ndarray) -> np.ndarray:
    """Return the A5 tree leaf of every (state, draw) pair of a profile."""
    flat = profile.reshape(-1, profile.shape[-1])
    return tree.apply(flat).reshape(profile.shape[:2])


def _rule_arrays(
    core, weights: dict[str, np.ndarray], scores: dict, cfg: StudyConfig
) -> dict[str, np.ndarray]:
    """Return the rule weights at ``H_ref`` and the per-state MSE per rule.

    Raises
    ------
    ValueError
        If the MSE of a rule at ``H_ref`` differs from the score that the
        verdicts use.
    """
    ev = core.splits["test"].evals
    cols = np.array(cfg.eval_horizons) - 1
    ref_index = cfg.eval_horizons.index(cfg.reference_horizon)
    out = {
        f"core/weight_href/{rule}": weights[rule][
            :, :, cfg.reference_horizon - 1
        ]
        for rule in ("A2", "A3", "A4", "A5")
    }
    for rule, w in weights.items():
        err = w * ev.cp_err + (1 - w) * ev.plp_err  # as in score_rules
        sq = err**2
        mse = np.stack([sq[:, :, c].mean(axis=1) for c in cols], axis=1)
        if not np.array_equal(
            mse[:, ref_index], scores[rule].state_mse_ref, equal_nan=True
        ):
            raise ValueError(
                f"state_mse of {rule} at H_ref differs from the score the "
                "verdicts use: a defect of the dump, not a tolerance"
            )
        out[f"core/state_mse/{rule}"] = mse
    return out


def _record_arrays(core) -> dict[str, object]:
    """Return the ``handling/`` and ``lm/`` groups of the core cell.

    All three splits are present, because the cell record of the run pools
    them.
    """
    out: dict[str, object] = {}
    for split in SPLITS:
        part = core.splits[split]
        for kind, source in (("oracle", part.moments), ("eval", part.evals)):
            out[f"handling/{split}/{kind}_handled"] = source.handled
            out[f"handling/{split}/{kind}_clip_entries"] = [
                source.clip_entries[name] for name in ENTRY_COUNTERS
            ]
            for name in ("residual", "accepted", "late"):
                out[f"lm/{split}/{kind}_{name}"] = getattr(source, f"lm_{name}")
    return out


def _sweep_arrays(
    cell, halves: dict[str, np.ndarray], ref: int
) -> dict[str, object]:
    """Return the ``sweep/`` arrays of one cell at the reference horizon."""
    m = cell.splits["test"].moments
    n_rows, col = len(m.sq_cp), m.at(ref)
    half_col = int(np.nonzero(np.asarray(halves["horizons"]) == ref)[0][0])
    group = f"sweep/rho={float(cell.noise):g}|n_lib={int(cell.library_size)}"
    out: dict[str, object] = {
        f"{group}/w_star_href": oracle_weight(m)[:, col],
        f"{group}/err_corr_href": m.err_corr[:, col],
        f"{group}/abs_C": halves["abs_cross"][:n_rows, half_col],
        f"{group}/half_n_draws": halves["n_draws"],
    }
    for stem, name in HALF_NAMES:
        out[f"{group}/{name}"] = getattr(m, stem)[:, col]
        for tag in ("A", "B"):
            out[f"{group}/{name}_{tag}"] = halves[f"{stem}_{tag}"][
                :n_rows, half_col
            ]
    return out


def split_arrays(
    core,
    rules,
    weights: dict[str, np.ndarray],
    cfg: StudyConfig,
    halves: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return the ``split/`` group of schema /3.

    Each array is a copy of a value that the run computed, or a pure
    function of such arrays. The function draws no random number and
    writes nothing back.

    Parameters
    ----------
    core : Cell
        The core cell (all three splits on ``1..H_max``, with evaluation
        draws).
    rules : FittedRules
        The rules fitted on the core cell. Their seed proxies give the
        deployable profile.
    weights : dict[str, np.ndarray]
        Rule weights of the test split, shape ``(n, E, H_max)``
        (dimensionless).
    cfg : StudyConfig
        Configuration.
    halves : dict[str, np.ndarray]
        The half-draw moments of the test split of the core cell, as
        ``record_halves`` stored them.

    Returns
    -------
    dict[str, np.ndarray]
        The arrays, with the keys ``split/<split>/<name>`` of the module
        docstring. They have not yet gone through ``clean``.

    Raises
    ------
    ValueError
        If the core horizons or the horizons of ``halves`` are not
        ``1..H_max``, or if the construction split kept no per-draw arrays
        for A3. Also if the horizon of ``characteristic_horizon`` differs
        from ``state_horizon_target``: a defect of the dump, not a
        tolerance.
    """
    horizons = np.asarray(core.horizons)
    if not np.array_equal(horizons, np.arange(1, cfg.horizon_max + 1)):
        raise ValueError("the core horizons are not 1..H_max")
    ctx = core.ctx
    lt = cfg.steps_per_lyapunov
    theta = cfg.primary_threshold
    out: dict[str, np.ndarray] = {}
    for split in SPLITS:
        part = core.splits[split]
        m, ev, oracles = part.moments, part.evals, core.oracles[split]
        group = f"split/{split}"
        times = np.asarray(ctx.split_indices[split])
        out[f"{group}/state_index"] = times
        out[f"{group}/delay_clean"] = delay_vectors(
            ctx.eval_clean, times, ctx.delay, ctx.embed_dim
        )
        out[f"{group}/delay_eval"] = ev.inputs
        out[f"{group}/E_C"] = m.sq_cp
        out[f"{group}/E_P"] = m.sq_plp
        out[f"{group}/C"] = m.cross
        out[f"{group}/eps_s"] = m.analog_seed
        out[f"{group}/delta"] = m.est_seed
        out[f"{group}/N"] = m.noise_sens
        out[f"{group}/Lambda_bar"] = oracles.growth
        out[f"{group}/profile_oracle"] = oracle_profile(core, split, cfg)
        out[f"{group}/profile_deployable"] = deployable_profile(
            ev, rules.proxies, core.noise, lt
        )
        target = state_horizon_target(m, core.noise, theta)
        first, event = characteristic_horizon(
            hybrid_mse(m, oracle_weight(m)), m.horizons, core.noise, theta
        )
        if not np.array_equal(first, target):
            raise ValueError(
                f"split {split}: characteristic_horizon differs from "
                "state_horizon_target, a defect of the dump"
            )
        out[f"{group}/T"] = target
        out[f"{group}/T_censored"] = ~event
    cols = np.array(cfg.eval_horizons) - 1
    for split in ("test", "calibration"):
        ev = core.splits[split].evals
        out[f"split/{split}/cp_err"] = ev.cp_err[:, :, cols]
        out[f"split/{split}/plp_err"] = ev.plp_err[:, :, cols]
    test = core.splits["test"].evals
    out["split/test/cp_err_full"] = test.cp_err
    out["split/test/plp_err_full"] = test.plp_err
    out["split/test/verify_noise"] = test.verify_noise
    for rule in ("A2", "A3", "A4"):
        out[f"split/test/{rule.lower()}_weight"] = weights[rule][:, :, cols]
    if not np.array_equal(np.asarray(halves["horizons"]), horizons):
        raise ValueError("the half-draw moments are not on 1..H_max")
    for stem, name in HALF_NAMES:
        for tag in ("A", "B"):
            out[f"split/test/{name}_{tag}"] = halves[f"{stem}_{tag}"]
    kept = core.splits["construction"].moments.kept
    if not all(k in kept for k in ("inputs", "cp_err", "plp_err")):
        raise ValueError(
            "the construction split kept no per-draw arrays for A3"
        )
    for name in ("inputs", "cp_err", "plp_err"):
        out[f"split/construction/a3_train/{name}"] = kept[name]
    return out


def v4_arrays(cfg: StudyConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return the horizons of the V4 arrays and of their extra forecast.

    The V4 horizons are ``H_ref``, 2 Lyapunov times and 4 Lyapunov times.
    The extra forecast covers the last two.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        All three horizons, then the extra two (steps).
    """
    extra = np.array(
        [int(round(k * cfg.steps_per_lyapunov)) for k in V4_MULTIPLES]
    )
    return np.concatenate([[cfg.reference_horizon], extra]), extra


def entry_names() -> np.ndarray:
    """Return the names of the clip-entry totals as a string array.

    The names are those of ``ENTRY_COUNTERS``.
    """
    return np.array(ENTRY_COUNTERS)
