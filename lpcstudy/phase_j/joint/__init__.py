"""Run experiment C of the LPC contribution study: one profile, two decisions.

The experiment asks if one profile of the four local predictability
conditions (LPC) informs both decisions of the study: the *allocation* (the
weight ``w`` on the analog forecaster) and the *horizon* (how far ahead to
trust the forecast). The plan is section 4 C of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md (the plan).
The mathematics specification,
docs/archive/notes/2026-10-26-phase-j-math-spec.md (the specification),
replaces its C2 design and governs where they differ.

The modules:

* ``policies``: compute the horizon and the trust of a policy.
* ``cross_fit``: fit models so that no state is predicted by a model that saw
  it.
* ``inputs``: prepare the first-stage fits that experiment C shares.
* ``rankings``: compare which conditions matter for the two decisions (C1).
* ``retention``: test if the output of one decision is enough for the other
  (C2).
* ``joint_policies``: compare policies that make both decisions together (C3).
* ``analysis``: run experiment C of phase J on one system.

Every number is a *development estimate*: a number on a DEV seed, labeled
``analysis.LABEL``. Tables fixed before any result of C was seen read
the numbers. No number is passed or failed. The module reuses the parts of
``lpcstudy.phase_j``: the learner with inner blocked cross-validation,
the losses, the realized per-draw score, the guards and the shared
moving-block index sets. It runs offline on the state dump of schema /3.

Terms (see also ``lpcstudy.phase_j``):

* *CP* is the analog forecaster (context parroting). It copies the future of
  the nearest past delay vector. *PLP* is the physics-based forecaster
  (latent-state propagation). It estimates the hidden state, then
  integrates the known equations.
* ``E_C``, ``E_P``, ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and
  ``E[e_C e_P]``, the means over the noise draws of a state (squared error
  units). The curvature is ``kappa = E[(e_C - e_P)^2]``. The unclipped
  minimizer is ``u = E[e_P (e_P - e_C)] / kappa`` (dimensionless).
* ``L_A`` is the excess MSE over ``w* = clip(u, 0, 1)`` (squared error
  units). ``L_w = mean[(g - u)^2 - (w* - u)^2]`` is the excess in weight
  units, where each state counts once.
* The *crossing time* ``T_c`` is the time (steps) at which the RMS error of
  a hybrid first exceeds ``theta``, by log-linear interpolation.
* The *Kish effective size* of ``x`` is ``(sum x)^2 / sum x^2``.
* The *trusted horizon* ``q_0.1`` is the predicted 10 % quantile of the
  horizon. The *false-trust rate* is ``P(T <= q_0.1)``, with target 10 %.

C1, separate performance (:func:`c1_rows`)
    A table read from the records of experiments A and D of
    ``tools/lpc_contrib.py``, with no refit.

C2, shared information, on the oracle and the deployable profiles
(:func:`analyze_joint`, :func:`c2_profile`)
    *Forward bottleneck*: the horizon quantile models, fitted on the five
    allocation outputs ``g`` instead of the profile. Their target is
    ``Y = ln min(T_c, H_max)`` of the oracle hybrid, as in
    ``lpcstudy.phase_j``. The
    outputs ``g`` are the clipped weights at the five evaluation horizons,
    per draw on the deployable profile. A median model is also fitted on
    the output of each single horizon. *Reverse bottleneck*: the
    allocation model at each horizon (``u`` with sample weight
    ``kappa / mean kappa``), fitted on the three horizon quantile outputs
    ``h`` instead of the profile.

    The bottleneck inputs of the training states are cross-fitted. Each of
    five contiguous time blocks is predicted by the model fitted on the
    other four, with its own inner cross-validation. Thus no training state
    sees its own target through them. The test inputs come from the models
    fitted on all training states.

    Scoring: oracle allocation rows use the moment form. Deployable rows
    use the realized per-draw score. Their guard is the Kish effective size
    of the substituted excess of the full model (addendum R2 of the
    specification). The ``L_w`` companions are the reverse rows refitted
    with unit weights and scored by ``L_w``, and the forward rows fed with
    the outputs ``g_w`` of the ``L_w`` fits.

    The *retained skill* is ``[L(constant) - L(bottleneck)] / [L(constant)
    - L(F)]``, with its paired 95 % interval from the shared index sets.
    ``L`` is the pinball loss at 0.5 for the horizon, the MSE for the
    ``L_A`` rows, and ``L_w`` for their companions. The reading, fixed in
    advance, is:

    * "keeps most" if the interval is above 0.5.
    * "loses most" if the interval is below 0.5.
    * "not determined" if the interval spans 0.5, or the 95 % lower bound
      of the full-model skill ``L(constant) - L(F)`` is ``<= 0``
      ("full-profile skill not established"), or failed resamples make a
      bound infinite. For ``L_A`` rows, also if
      ``min(Kish(kappa), Kish(excess of F)) < 50``.

    The 1.05 table also reads the MSE ratio ``MSE(bottleneck) / MSE(F)``.
    :func:`retention_comparison` gives the difference of the retained
    shares, deployable minus oracle, with its paired interval.

    :func:`shapley_rank_rows` gives the rank correlation of the Shapley
    shares of the two decisions on the oracle profile: the allocation
    ``L_A`` at each horizon against the horizon pinball loss. It is
    descriptive: four items, no interval, no test.

C3, the deployable chain (:func:`analyze_joint`)
    Each policy has a weight per (state, draw) on ``1..H_max`` and a
    trusted horizon ``q_0.1`` per (state, draw):

    * ``A2 + constant``: the stored weight of rule A2 (one global weight per
      horizon), the pooled minimizer on the construction moments. It is
      rebuilt on ``1..H_max`` and checked bit for bit against the dumped A2
      at the five horizons. The horizon is the training 10 % quantile of its
      crossing time.
    * ``A2 + h(F-hat)``: the same weight. Quantile models on the deployable
      profile predict its crossing time (C3 step 1).
    * ``A4 + KM leaf``: the stored weight of rule A4 (the closed form). The
      horizon ``q_0.1`` is set for each leaf of rule A5 (the regime lookup,
      ``core/a5_leaf``). It is the Kaplan-Meier 10 % quantile (the smallest
      ``H`` with ``S(H) <= 0.9``) of the characteristic horizon of the A4
      hybrid over the calibration (state, draw) pairs of the leaf
      (``a5_leaf_calibration``). The run uses realized horizons for A5. The
      dump has no per-draw calibration errors on the full grid, so the
      characteristic horizon replaces them, and each table says so. A test
      leaf with no calibration pair takes the pooled quantile, and the
      module counts it.
    * ``g(F-hat) + h(F-hat)`` (the full system, C3 step 2): the learned
      deployable allocation (the ``A/ROIN`` model of
      ``lpcstudy.phase_j`` at each horizon). Its five outputs per
      draw are extended to ``1..H_max`` by linear interpolation in
      ``ln H``, and are constant before 8 and after 120 steps
      (:func:`full_grid_weight`). Quantile models on the
      deployable profile predict its horizon. They train on the crossing
      time of that hybrid per training (state, draw), with cross-fitted
      training weights.

    The training states are construction plus calibration, as in
    ``lpcstudy.phase_j``. The plan says "trained on construction", and
    this module reads that as the training rows of ``lpcstudy.phase_j``.

    Joint metrics on the test states, with 95 % intervals from the shared
    index sets:

    * the realized hybrid MSE at each evaluation horizon
      (``allocation_scores.realized_score``). The 1.05 table reads its ratio to
      A2, with the guard of addendum R2.
    * the false-trust rate. ``T`` is the realized first passage per draw
      (``crossing.realized_horizon`` of ``blend - verify_noise``, the
      definition of the run). The crossing time is given beside it.
    * the mean trusted horizon ``q_0.1`` (Lyapunov times).

    The trusted horizon is capped at ``H_max``. Then a censored path
    (``T > H_max``) is never a false trust, so the rate is exact.

Randomness: the caller gives the shared index sets of
``estimates.bootstrap_generator`` and the learner of
``lpcstudy.phase_j``, with its scikit-learn seed. The module draws no
new random number.

The module counts each handled case: clipped weights, quantile crossings
and caps, empty leaves, ``T = 1`` and ``e_{T-1} = theta`` in ``T_c``, and
failed fits.
"""
