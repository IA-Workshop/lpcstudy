"""Test the hypotheses H1a to H1d: how the errors scale.

* ``library_scaling``: test H1a: a larger library gives a closer past example.
* ``seed_amplifier``: test H1b: the physics error is the starting error times
  the gain.
* ``horizon_law``: test H1c: the horizon grows with the logarithm of the
  tolerance.
* ``estimated_conditions``: test H1d: the estimated conditions follow their
  exact values.

See ``lpcstudy.hypotheses.criteria`` for the format of a result.
"""
