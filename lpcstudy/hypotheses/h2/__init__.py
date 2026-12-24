"""Test the hypotheses H2a to H2e: what decides the best weight.

* ``separation``: test H2a: the starting errors set the weight, and
  instability does not.
* ``paired_changes``: compare the same states in two cells of the study.
* ``knob_response``: test H2b: more noise and more past data raise the analog
  weight.
* ``state_dependence``: test H2c: a weight for each state beats one weight for
  all states.
* ``learned_comparison``: test H2d: the formula is as good as a learned rule.
* ``noise_matching``: test H2e: the library size changes how the two forecast
  errors correlate.

H2a and H2b are primary endpoints. See ``lpcstudy.hypotheses.criteria`` for
the format of a result.
"""
