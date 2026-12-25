"""Remove one part of the method at a time, and measure what is lost.

Each result is an estimate with a *reading*: the fixed words for an
interval. It is not a pass or fail verdict. Each core system gets the
ablations at the core cell (noise 1 % of sigma_x, library size 10^4) and the
reference horizon ``H_ref`` (steps).

* ``block``: run the three ablations of one system. Read it first.
* ``coefficients``: ablation (a), without each coefficient of the
  closed-form weight.
* ``conditions``: rows (b1) and (b2), without each condition of the profile.
* ``regimes``: row (b3), without each condition of the regime tree.
* ``readings``: compare a rule with one part removed to the full rule.

The design is sections 6 and 7 of the Phase I pre-registration draft,
docs/archive/notes/2026-10-25-phase-i-preregistration-draft.md (the draft).
The hypotheses are in docs/study/proposal_and_methods_v3.md (v3).
"""
