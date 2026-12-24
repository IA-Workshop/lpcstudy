"""Measure how much of the possible error growth occurs.

The error of a forecast splits, to first order, into three factors::

    error(H) = eps * g_H * a_H

* ``eps`` is the size of the error of the start state (whitened units).
* ``g_H`` is the *gain*: the largest factor by which a small error of the
  start state grows in the observation after ``H`` steps.
* ``a_H`` is the *alignment*, from 0 to 1: the part of the gain that occurs,
  because the error does not lie along the most sensitive direction.

* ``arithmetic``: integrate many states at once in the chosen arithmetic.
* ``kernels``: compute the gain and the alignment of a starting error.
* ``shares``: measure how much of the variation of an error a prediction
  explains.
"""
