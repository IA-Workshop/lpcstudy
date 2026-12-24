"""Test the hypotheses H3a to H3c: regimes of predictability.

* ``regime_horizons``: test H3a: the regimes have different forecast horizons.
* ``importances``: test H3b: instability sets the horizon, and not the weight.
* ``regime_cost``: test H3c: a few regimes cost little compared with the
  formula.
* ``regimes``: run the three regime tests together.

H3c is a primary endpoint. H3a has no equivalence margin, so its verdict is
only ``pass`` or ``inconclusive`` (DEC-0008 A3). See
``lpcstudy.hypotheses.criteria`` for the format of a result.
"""
