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

The modules:

* ``arrays``: select the arrays of a run that the state dump keeps.
* ``split_arrays``: select the arrays of one data split that the state dump
  keeps.
* ``state_dump``: hold and write the state dump: one value for each state of a
  run.

``Study.run_cell``, the stages in ``lpcstudy.run`` and the noise-redundancy
estimate give arrays to ``StateDump``.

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
      at 2 and 4 Lyapunov times (``convergence.convergence_check``). They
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
      ``horizon_law.h1c_ratio_block`` receives. Its median and interval are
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
      takes the realized horizon of a rule (``crossing.realized_horizon``,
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
