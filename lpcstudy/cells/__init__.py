"""Compute one cell of the study, then fit and score the rules on it.

A *cell* is one combination of system, noise level, library size and variant.

* ``study``: run the study cells, fit the allocation rules, score them and
  count events.
* ``rules``: fit the allocation rules, which choose the blending weight ``w``.
* ``scoring``: apply the fitted allocation rules and measure their errors.
* ``summaries``: reported summaries of the rule scores, with no hypothesis
  attached.
"""
