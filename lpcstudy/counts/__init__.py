"""Count every clipped, replaced or failed value (PRIME.4).

The stages gather these counts into the ``handling`` block of
``results.json``, so that no replacement is silent.

* ``counters``: name each special case that the study counts.
* ``cells``: count the special cases of one cell of the study.
* ``fits``: count the special cases of the exact conditions and of the fitted
  rules.
"""
