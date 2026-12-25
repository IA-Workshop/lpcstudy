"""Compute one cell of the study, then fit and score the rules on it.

A *cell* is one combination of system, noise level, library size and variant.

* ``study``: make the forecasters of a run, and compute its cells.
* ``handling``: keep the counts of clips, replacements and fallbacks.
* ``handling_blocks``: make the ``handling`` blocks of ``results.json``.
* ``rules``: fit the allocation rules, which choose the blending weight ``w``.
* ``pooling``: stack the states of several cells for one fit.
* ``scoring``: apply the fitted allocation rules and measure their errors.
* ``summaries``: reported summaries of the rule scores, with no hypothesis
  attached.
"""
