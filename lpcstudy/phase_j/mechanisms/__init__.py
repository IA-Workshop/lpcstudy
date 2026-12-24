"""Describe three mechanisms behind the hypothesis results (experiment E).

This is experiment E of phase J, "mechanisms and cross-system differences".
See docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md, section
4.E. The design of the study is docs/study/proposal_and_methods_v3.md (v3).
The mathematics specification
docs/archive/notes/2026-10-26-phase-j-math-spec.md takes precedence. It sets
the reference horizon ``H_0 = H_ref = 1`` Lyapunov time (30 steps). It also
keeps only the horizons where both root-mean-square (RMS) errors are at most
``0.5 sigma_x``, as in part (i) of H2a.

The modules:

* ``descriptions``: describe the shape of a sample.
* ``separation``: ask why the separation of H2a holds or fails.
* ``noise_matching``: ask why the library size changes the correlation of the
  errors (H2e).
* ``regimes``: ask why a few regimes lose skill on some systems (H3c).

All numbers are development estimates, exploratory, from one development
realization. Each result has a *reading* ("consistent", "not consistent" or
"not determined"): fixed words, written before any phase J result of
experiment E was seen. The module makes no causal claim, and no result goes
beside a confirmatory result. The module runs offline on the state dump of
schema ``lpcstudy.states/3`` (``lpcstudy.dump``) and on ``results.json``.

Terms:

* *CP* and *PLP* are the analog and the physics-based forecasters.
  ``E_C``, ``E_P`` and ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and
  ``E[e_C e_P]``, the means over the noise draws of a state (squared error
  units). ``w*`` is the best weight on CP (Theorem P1, v3 section 3).
* The *profile* has four coordinates, the local predictability conditions:
  recurrence R, observability O, instability I and noise sensitivity N.
  The *oracle* profile uses the true state, the *deployable* profile only
  the observations.
* A *tercile* group is one of three equal-count groups (0 low, 2 high).
* Spearman's rho is the correlation of the ranks.
* A *moving-block bootstrap* resamples blocks of consecutive states with
  replacement, so their serial dependence stays.
* *failure rule*: a resample *fails* if its value is not finite. Each
  failure goes to the unfavorable tail: ``-inf`` for the lower bound,
  ``+inf`` for the upper bound.

E-H2a, directional amplification (:func:`h2a_block`)
    H2a is "separation: once the seeds are fixed, w* does not depend on
    horizon or instability" (v3 section 2). For each test state, the
    *mismatch* is ``m(H) = ln[E_C(H) / E_C(H_0)] - ln[E_P(H) / E_P(H_0)]``.
    An entry is kept only if ``sqrt(E_C)`` and ``sqrt(E_P)`` are at most
    0.5 at ``H`` and at ``H_0``. The other entries are excluded and
    counted. For each tercile of ``I`` (the oracle growth rate), the block
    gives the median ``m``, the median *drift* ``w*(H) - w*(H_0)`` (same
    entries), and the uncentered error correlation ``C / sqrt(E_C E_P)``.
    The correlation uses every state, because it needs no restriction. The
    association of ``m`` with ``I`` is Spearman's rho, with a 95 %
    moving-block interval. The interval uses the shared index sets, and
    each resample keeps only its kept states.

    Reading, fixed in advance. The usable horizons are the horizons after
    ``H_0`` with at least 50 kept states.

    * "consistent" if at one usable horizon both statements are true. This
      agrees with the reading of the student that instability enters
      ``w*(H)`` through uneven growth.

      - The interval of Spearman(m, I) is past the margin ``NEAR_ZERO`` on
        one side: lower bound > 0.1 or upper bound < -0.1.
      - The median ``|drift|`` of the high-``I`` tercile is more than that
        of the low tercile.
    * "not consistent" if at each usable horizon the interval is in
      ``(-0.1, 0.1)``.
    * "not determined (fewer than 50 kept states)" if no horizon is usable.
    * "not determined" in all other cases.

    The margin is the same on the two sides. Thus the two determined words
    make claims about the true Spearman that contradict. See addendum S2
    (E-H2a words contradict) in the mathematics specification.

E-H2e, library size and correlation (:func:`h2e_block`)
    H2e is "noise matching: CP and PLP errors become correlated as the
    library grows" (v3 section 2). The block uses the *sweep states*, the
    first ``n_test_sweep`` test states. For each noise level of the library
    sweep, it compares the smallest and the largest library of the sweep
    (``10^3`` and ``10^5`` in the full preset):

    * ``Delta corr = corr(10^5) - corr(10^3)`` of the H2e error correlation
      (``sweep/.../err_corr_href``). This correlation is centered over the
      oracle draws. It is 0 by convention where an error is constant over
      the draws, and these states are counted.
    * ``Delta R = (ln seed_sq(10^5) - ln seed_sq(10^3)) / 2``, from
      ``h1a/rho=<g>/seed_sq``. This is the change of ``R = ln(eps / rho)``.
      A seed that is not finite or not positive is excluded and counted.

    The block gives the results for each tercile of R, O, I and N (the
    oracle profile of the core cell) and of ``Delta R``. The plan stated
    the candidate mechanism before the data were seen: the correlation
    increases most where R decreases most. Thus ``median Delta corr > 0``
    and Spearman(Delta corr, Delta R) ``< 0``.

    Reading, fixed in advance. It has two parts. The primary part uses all
    valid states (the H2e convention). The sensitivity part uses the states
    whose correlation is not 0 at the two sizes.

    * "consistent" if the interval of the median ``Delta corr`` is above 0
      and the interval of Spearman is below 0.
    * "not consistent" if the Spearman interval is above 0, or the interval
      of the median is below 0.
    * "not determined" in all other cases.

    The final reading is the primary reading if the two parts agree. If
    not, it is "not determined (depends on the zero-variance convention)".

E-H3c, A5 against A4 for each system (:func:`h3c_block`, :func:`h3c_reading`)
    H3c is "a few regimes cost almost nothing against the closed form" (v3
    section 2). A4 is the closed-form allocation rule, and A5 is the regime
    lookup. The block gives the H3c ratio and interval of the run, with no
    verdict word. Then, for each system, it gives these descriptions:

    * the share of the top 1 % of states in the loss of A5 and of A4 for
      each state (``core/state_mse`` at ``H_ref``), and in ``|A5 - A4|``;
    * the lag autocorrelations of the difference for each state, in time
      order, and of its block means (the bootstrap block of the run);
    * the chosen number of regimes K and the leaf occupancy
      (``core/a5_leaf``, ``a5_leaf_calibration``);
    * the variance of ``w*(H_ref)`` in and between the leaves, over
      (state, draw) pairs;
    * the marginals of the oracle and the deployable profile (quantiles,
      skewness, excess kurtosis, and the Sarle bimodality coefficient
      ``BC``), and the Spearman correlation of each pair of coordinates;
    * where the top 1 % of the ``|A5 - A4|`` states are in the profile (the
      mean percentile of each coordinate, and the share in the high-I
      tercile);
    * two geometric proxies of the switch between the two lobes of
      Lorenz-63: the percentile of ``|x_t|``, and a sign change of ``x`` in
      the delay window.

    The plan stated the candidate explanation before the data were seen.
    The wide interval of Lorenz-63 comes from a heavy-tailed loss in the
    high-I states. The narrow interval of Rossler comes from a profile with
    almost one mode.

    Reading for each seed, fixed in advance:

    * "not determined (an H3c interval is missing)" if a system has no H3c
      interval.
    * "not determined (pattern not reproduced)" unless Lorenz-63 has the
      widest and Rossler the narrowest H3c interval.
    * Lorenz-63 part: "consistent" if the top 1 % of states have at least
      10 % of ``sum |A5 - A4|`` and their median I percentile is at least
      2/3. "Not consistent" if that share is below 5 % or the percentile is
      below 1/2.
    * Rossler part: "consistent" if each coordinate of the deployable
      profile (pooled over the draws, which is the input of the A5 tree)
      has ``BC < 5/9`` (the Sarle rule for one mode). "Not consistent" if
      two or more coordinates have ``BC > 5/9``.
    * Overall: "consistent" if both parts are "consistent", "not
      consistent" if one part is "not consistent", and "not determined" in
      all other cases.

Random numbers: the interval indices of E-H2e come from ``make_rng(seed,
system, "bootstrap", "phase-J-H2e")``. E-H2a uses the shared index sets of
``estimates.bootstrap_generator``. Nothing else is random.
"""
