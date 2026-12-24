"""Compute the ablation estimates of the follow-on study, with no verdicts.

The study design is docs/study/proposal_and_methods_v3.md (v3). The
ablations follow sections 6 and 7 of the Phase I pre-registration draft,
docs/archive/notes/2026-10-25-phase-i-preregistration-draft.md (the draft).
Each result is an estimate with a *reading*: the fixed words for an
interval. It is not a pass or fail verdict.

The modules:

* ``readings``: compare a rule with one part removed to the full rule.
* ``coefficients``: remove each coefficient of the closed-form weight.
* ``conditions``: remove each condition from the profile, and share the skill
  between them.
* ``regimes``: remove each condition from the regime tree.
* ``block``: run the three ablations of one system, and time each one.

*CP* is the analog forecaster (context parroting). It copies the future of
the nearest past delay vector. *PLP* is the physics-based forecaster
(latent-state propagation). It estimates the hidden state, then integrates
the known equations. A rule gives the weight ``w`` on CP.

Each core system gets two ablations, at the core cell (noise 1 % of
sigma_x, library size 10^4) and the reference horizon ``H_ref`` (steps):

* (a) The coefficients of rule A4, the closed-form weight
  ``w = delta_hat^2 / (eps_hat^2 + delta_hat^2)`` (v3, section 5). The
  seeds are ``eps_hat^2 = a (R nu)^2 + b (rho nu)^2`` and
  ``delta_hat^2 = a' (rho nu)^2 + b' rho^2`` (``profile.ProfileProxies``).
  Here ``R`` is the recurrence distance, ``nu`` the deployable
  observability and ``rho`` the noise level. Mode "zero" sets one
  coefficient to 0 and keeps the other three at their fit. Mode "refit"
  removes the term and refits its partner by the same robust log-scale
  least squares (``profile.log_scale_fit``). Each variant is scored as
  A4 is (``scoring.score_rules`` on the test evaluation draws). The
  statistic ``r = MSE(variant) / MSE(A4)`` at ``H_ref`` gets a paired
  *moving-block bootstrap* interval, as for H3c, "a few regimes cost almost
  nothing against the closed form" (v3, section 2).
* (b) The four profile conditions R, O, I, N (the profile coordinates),
  by the procedure of the estimate Q-N, "how much does N add to the other
  three?" (v3, section 2), in ``noise_redundancy.qn_profile_block``. The
  regressor, hyperparameters and splits are those of Q-N. The models stay fixed
  in the resamples. Targets and rows share the resample index sets with Q-N.
  Row (b1) is the leave-one-out gain ``Delta R^2_X``, row (b2) the Shapley
  share over the 16 subsets, and row (b3) rule A5 (the regime lookup) refitted
  without ``X``.

A moving-block bootstrap resamples blocks of consecutive states with
replacement, so their serial dependence stays. The levels are module
constants. Then the open points of draft section 12.1 on the levels (M-3)
and on failed resamples (M-4) can change them in one place.

Random streams: ablation (a) and row (b3) use the new ``make_rng`` labels
``(seed, system, "bootstrap", "ablation-A4")`` and ``"ablation-A5"``. Rows
(b1) and (b2) intentionally make a new generator with the label of Q-N,
``(seed, system, "bootstrap", "Q-N")``, so they draw the resamples of Q-N.
The regressors use ``qn_regressor(seed)``, and the trees use the seed of
``fit_regime_tree``, as in the study runs. No existing stream is consumed
or moved.

The counts of handled cases go to the results, and
``totals.collect_result_counts`` copies them to
``handling.result_counts``:

* ``n_floored``: weights with ``eps_hat^2 + delta_hat^2`` below the
  ``1e-300`` floor of ``closed_form_weight``. The weight there is 0 (PLP).
* ``n_failed_resamples``: resamples with a value that is not finite.
* ``n_empty_regimes``: regimes with no state.
"""
