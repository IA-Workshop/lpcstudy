"""Report how much each verdict depends on the level of the error clip.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
measures forecast errors against the noise-free truth, and clips each error
at ``ERROR_CLIP`` = 10 sigma_x (v3, section 4). Here sigma_x is the standard
deviation of the x-coordinate. The clip is part of the estimated quantity,
so no verdict depends on the clip level. This folder only reports how
sensitive each verdict is to that level: it recomputes the verdict
statistics with the clip level doubled to 20 sigma_x. It reads the arrays
that the forecast code stores, and it works on copies. It never changes a
verdict, never marks a result provisional (v3, section 4), and draws no new
random numbers.

Each bootstrap gets a fresh ``make_rng`` generator with the same labels,
system included, as the verdict that it reads again. Thus the resample
indices are the same, and no shared generator advances. Otherwise a flag
would measure the resampling noise, not the clip. See DEC-0012 (shared
bootstrap and verdict helpers) in docs/agent/records/decisions.md.

The modules:

* ``perturb``: double the error clip, and compute the errors again.
* ``entries``: record how far the doubled clip moves one number.
* ``criteria``: compute each hypothesis again under the doubled clip.
* ``invariance``: state which results the error clip cannot change.
* ``flags``: write the warnings about the error clip to the run log.
* ``block``: compute the sensitivity of the verdicts of one system to the
  error clip.

The result goes to ``results["clip_sensitivity"]``, and the report prints it
as the ``clip`` column. Read ``block`` first. Each
``*_part`` function reads one verdict again. The derivations are in
docs/archive/records/work/WU-0002.11e-clip-sensitivity.md.

Terms
-----

The hypotheses (v3, section 2) that this module reads are:

* H1b, "PLP error = seed x amplifier".
* H1c, "Horizon law: horizon grows with log tolerance at rate 1/Lambda".
* Q-N, "How much does N add to the other three?". N is the noise
  sensitivity of the local predictability conditions.
* H2a, "Separation: once the seeds are fixed, w* does not depend on
  horizon or instability".
* H2b, "w* rises with noise level, and with library size below
  saturation".
* H2c, "The closed-form allocator beats a global weight and the better
  single forecaster".
* H2d, "The closed form is within 10% of a learned allocator".
* H2e, "Noise matching: CP and PLP errors become correlated as the library
  grows".
* H3a, "Regimes separate forecast horizons".
* H3b, "Instability sets the horizon, not the weight".
* H3c, "A few regimes cost almost nothing against the closed form".

The allocation rules (v3, section 5) give a weight on CP for each state and
horizon. A0 is CP alone, A1 is PLP alone, and A2 is one global weight for
each horizon. A3 is a learned allocator (a neural network), A4 is the closed
form, and A4o is A4 with the exact seeds (a reference). A5 is a regime
lookup: a regression tree with ``K`` leaves, with one weight for each leaf.

The doubled clip
----------------

Let ``L`` be the clip level and ``H_ref`` the primary horizon (steps). The
code stores a clipped PLP error at ``H_ref`` as ``sigma * L``, with ``sigma
= +-1`` its sign. The *doubled clip* (called P2 in the derivations) moves
each such error to ``sigma * 2 L``. All else stays fixed: the states, the
draws, the unclipped entries, the proxies, the A3 network, the regime tree,
its assignment of draws to regimes, the chosen ``K``, and the bootstrap
resample indices. On the stored arrays, the update is exact:

* An evaluation draw: ``e_P -> e_P + sigma L``.
* The oracle moments of a state with ``q`` clipped draws out of ``M``, and
  ``chi = (1/M) sum sigma e_C`` over the clipped draws:
  ``E e_P^2 -> E e_P^2 + 3 L^2 q / M`` and
  ``E e_C e_P -> E e_C e_P + L chi``. ``E e_C^2`` does not change, because
  CP never clips. This is the *CP hypothesis*, which ``_block`` checks.

For a raw value that is not finite or has ``|raw| >= 2 L``, the update is
what the same code gives at clip level ``2 L``. For a finite raw value in
``(L, 2 L)``, the update is the extreme case, because the code does not
store the raw value. So the flag can fire more often than necessary, never
less often.

The flag
--------

Let ``T`` be the estimate that decides a verdict ``v``, with the interval
``[lo, hi]``. Let ``T2`` and ``v2`` be the same quantities under the
doubled clip. With ``delta = T2 - T`` and the half-width
``hw = (hi - lo) / 2``, the flag is ``(10 |delta| > hw) or (v2 != v)``. The
code multiplies the inequality out, so that the edge is exact in floating
point.

Each verdict is in one of four *tiers*:

* A, exact recomputation: H1b (PLP), H2a(ii), H2b(i), H2b(ii), H2c, H2d
  and H3c.
* B, a bound from counts: H2e, the median of the differences per state.
* C, a count of the affected states: Q-N and H3b.
* D, invariant under the doubled clip by an argument that the code checks
  at run time: H1c and H2a(i) through
  ``L^2 / M > max(theta_max, r_lin)^2``, and H3a through the absence of
  clipped inputs (see ``invariance``). H2a(i) is tier D, and H2a(ii) is
  tier A.

A quantity that the code cannot compute has ``status = "not_computed"`` and
a ``reason``. It never has a False flag.

The code counts each special case. The part entry of H1b counts the 1e-12
floor of its regression (``n_floored``, ``n_floored_2L``). ``h1b_part``
gives what is proved about these counts. The block counts each exception
that it catches in ``n_caught_exceptions``. ``handling.result_counts``
also holds both counts.
"""
