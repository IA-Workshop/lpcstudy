"""Measure what each local predictability condition adds to two decisions.

This folder computes experiments A, B and D of the phase J LPC contribution
study. Experiment A drops one condition at a time and gives Shapley shares.
Experiment B tests the interaction of each pair of conditions. Experiment D
compares the profile with simpler and richer predictors. The study design is
docs/study/proposal_and_methods_v3.md (v3). The plan is
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md (the phase J
plan). The mathematics specification
docs/archive/notes/2026-10-26-phase-j-math-spec.md (the math spec) governs
where the two differ. Its sections M-1 to M-8 and its addenda R1 to R3 give
the rules below. Section 5 of the phase J plan lists the acceptance tests
(a) to (g). Section 9 adds the choices made after a first look at the data:
inner cross-validation of the complexity of the learner, the Kish effective
size of the curvature, readings on the MSE ratio, the separation formula as
a reference column, the logit scale for B, and horizon labels in steps and
Lyapunov times.

The modules (``joint`` is experiment C, ``mechanisms`` is experiment E):

* ``learner``: fit the learned models of phase J, and choose their complexity.
* ``allocation_scores``: score a weight against the best weight of each state.
* ``dependence``: estimate the bias from a weight that depends on the noise.
* ``horizon_scores``: score a predicted horizon against the horizon that
  occurred.
* ``estimates``: give each estimate of phase J an interval and a reading.
* ``system_data``: read the arrays of one system from a state dump, and check
  them.
* ``jobs``: list the models that phase J fits for one system.
* ``context``: hold what the tables of one system share.
* ``pair_tables``: make the tables of the condition pairs (experiment B).
* ``allocation_tables``: make the tables of the weight decision (experiments A
  and D).
* ``horizon_tables``: make the tables of the horizon decision (experiments A
  and D).
* ``analysis``: run experiments A, B and D of phase J on one system.

Every number is a *development estimate*: a number on a DEV seed, labeled
``LABEL``. A table gives each number a *reading*, the fixed words for its
interval. No number passes or fails. The module runs offline on the
optional state dump of schema /3 (``lpcstudy.dump``, the ``split/`` group).
It never runs a forecast.

Terms
    *CP* is the analog forecaster (context parroting). It copies the future
    of the nearest past delay vector. *PLP* is the physics-based forecaster
    (latent-state propagation). It estimates the hidden state, then
    integrates the known equations. ``e_C`` and ``e_P`` are their forecast
    errors against the noise-free truth, in units of sigma_x. ``E_C``,
    ``E_P`` and ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and ``E[e_C e_P]``, the
    means over the noise draws of a *state*, the start point of a forecast
    (squared error units). The *LPC profile* has the four local
    predictability conditions recurrence (R), observability (O),
    instability (I) and noise sensitivity (N). The *oracle* profile uses the
    true state. The *deployable* profile uses only the observations, with
    one row for each of the ``E`` evaluation draws of a state.

The two decisions
    *Allocation* sets the weight ``w`` on CP at each evaluation horizon
    ``H``, with one fit for each horizon (math spec, section M-1). The
    *curvature* is ``kappa = E_C + E_P - 2C``, and ``u = (E_P - C) / kappa``
    is the unclipped minimizer. The expected squared error of weight ``w``
    is ``V(w) = kappa (w - u)^2 + V(u)``. Thus the excess over the best
    weight ``w* = clip(u, 0, 1)`` is ``kappa [(w - u)^2 - (w* - u)^2]``
    (Theorem P1 in docs/study/proposal_and_methods_v3.md,
    :func:`excess_kappa`). The mean excess is the decision loss ``L_A``. A
    learned rule fits ``u`` with the sample weight ``kappa /
    mean_train(kappa)`` (section M-2). Its predictions are clipped to
    ``[0, 1]``, and the clips are counted. The second loss ``L_w`` has
    ``kappa = 1`` and a fit with unit weights. It is reported beside
    ``L_A``. The moment form scores the rows of the oracle profile. The
    *realized score* ``S_i = mean_j (g_ij e_C + (1 - g_ij) e_P)^2`` scores
    the rows of the deployable profile, with ``g_ij`` the weight of the rule
    on draw ``j`` of state ``i`` (section M-8, :func:`realized_score`).
    Beside it are the value with ``V`` in place of ``S`` and its
    *dependence bias*, ``mean (t1 + t2)`` of :func:`dependence_terms`, with
    an interval (addendum R3). The bias is reported and does not gate a
    result. The ``z`` value of the earlier V(w) substitution check is a
    secondary column.

    *Horizon* is the crossing time ``T_c`` of the *oracle hybrid*, the blend
    with weight ``w*`` at each horizon, at the tolerance ``theta``. ``T_c``
    comes from a log-linear interpolation, with ``ceil(T_c) = T`` (section
    M-4). Quantile boosting at the levels 0.1, 0.5 and 0.9 predicts
    ``Y = ln min(T_c, H_max)``. The scores are the pinball loss, Harrell's C
    with the tie rules of section M-4, and the coverage below the cap with
    the bracket over all states. A *censored* state is a state that is still
    accurate at the cutoff ``H_max``.

The learner
    The learner is scikit-learn ``HistGradientBoosting``. The
    hyperparameters of Q-N, "how much does N add to the other three?" (v3,
    section 2), are one setting of a small grid fixed in advance
    (``GRID``). Inner blocked cross-validation on the training states only
    chooses the setting of each model. It uses five contiguous blocks in
    time order and the decision loss of the model. A tie goes to the more
    regularized setting. ``min_samples_leaf`` counts states. A deployable
    model trains on one row for each (state, draw) pair, so it has ``E``
    times as many rows, and each row carries ``1/E`` of the weight of its
    state. The empty subset of conditions is the closed-form constant: rule
    A2 (one global weight per horizon) refitted on the training rows.

Uncertainty and readings
    Each system has one paired *moving-block bootstrap*: it resamples
    blocks of 5 consecutive test states in time order with replacement, so
    their serial dependence stays. It draws ``B`` resamples. Every model is
    held fixed, and one index set is shared by every row, decision, profile
    and horizon of the system. A resample *fails* if its value is not
    finite. Each failure is counted (section M-7). The allocation rows are
    read on the MSE ratio ``MSE(simpler) / MSE(richer)`` by
    ``readings.ratio_reading``, with the margin 1.05. The excess-loss ratio
    and the gain share ``G`` are estimates without a reading. The *Kish
    effective size* of values ``x`` is ``(sum x)^2 / sum x^2``. A ratio
    reads "undetermined (n_eff < 50)" if either of two effective sizes is
    below 50. The first is that of ``kappa`` on the test states. The second
    is that of the excess of the reference rule for each state, in moment
    form. Deployable rows use the excess with ``V`` substituted (addendum
    R2). Holm's step-down method adjusts the bootstrap p-values within each
    family, and the intervals are at the level ``1 - 0.05/m`` for a family
    of ``m`` rows. The families are the four drop-one rows of A, the six
    pairs of B, and the rungs of D against the full profile. A pair of B
    with an upper bound below 0 reads "no interaction gain; the pair model
    fits worse" (addendum R1). Shapley shares and the reference columns are
    estimates at 95%. The theory gap is an upper bound (section M-2,
    rule 3).

Randomness: the bootstrap indices come from ``make_rng(seed, system,
"bootstrap", "phase-J-contrib")``. The scikit-learn seed is
``sklearn_seed(seed, "phase-j-learner")``. The module draws no other random
number. The folds and the interaction sample are deterministic.

Each handled case is counted, never silent: a curvature below the
``1e-300`` floor, a prediction clipped to ``[0, 1]``, a quantile crossing
or cap, ``T = 1`` and ``e_{T-1} = theta`` in ``T_c``, a training set with a
single class, a failed cross-validation fold, an undefined Lyapunov form,
and a failed resample.
"""
