"""Compute intervals, tests and verdicts, with no dynamics.

A *state* is a start point of a forecast on the trajectory. The *moving-block
bootstrap* resamples blocks of consecutive states, which keeps the serial
dependence of neighboring states. A *verdict* compares an interval with a
target band. It is "pass", "fail" or "inconclusive".

* ``survival``: compare the horizons of two groups with the log-rank test.
* ``multiple_tests``: correct p-values when several hypotheses are tested
  together.
* ``intervals``: turn bootstrap values into an interval, and give its
  numerical error.
* ``bootstrap``: resample a time series in blocks, to find how certain a
  statistic is.
* ``verdicts``: turn an interval and a fixed bound into a verdict.
* ``correlation``: measure how two series vary together.

Each bootstrap function except ``block_bootstrap`` returns the count of failed
resamples (NaN only, for ``block_bootstrap_dropped``).
"""
