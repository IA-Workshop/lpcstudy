"""Test the error law of methods version 4.

The law predicts the root-mean-square forecast error of each forecaster at each
state from the local geometry, with no fitted coefficient::

    E_P = rho nu g_H a_P
    E_C = sqrt((eps g_H a_C)^2 + rho^2)
    eps^2 = eps_0^2 + (rho nu N)^2

The modules:

* ``measure``: measure the conditions and the errors that the error law
  relates.
* ``judge``: judge the hypotheses G1 to G6 from the measured arrays.
* ``run``: run the test of the error law on one system.

``rho`` is the noise level, as a fraction of ``sigma_x``. The conditions are

* *recurrence* ``eps_0``: the whitened distance from the state to the analog
  that a noise-free query retrieves;
* *observability* ``nu``: the whitened error of the estimated state for unit
  reading noise;
* *gain* ``g_H``: the largest growth of a small state error in the observation
  after ``H`` steps;
* *alignment* ``a_P``, ``a_C``: the part of the gain that the starting error of
  each forecaster receives, from 0 to 1;
* *noise sensitivity* ``N``: how far the noise moves the retrieved analog
  (``lpc.forecast.analog.retrieval_spread``).

The *growth rate* is the comparison: it implies the gain ``exp(growth H)``. The
*curvature* is a warning: above 1, the second-order part of the error of PLP is
larger than the first-order part.

``measure_law`` makes the arrays for each state with the forecasters of the
study, in float64. ``judge_law`` reads the hypotheses G1 to G6. The statistic
of most of them is the explained share ``S`` of the log error
(``lpc.alignment.shares.explained_share``), which has slope 1 and a free offset.

The hypotheses and bounds are those of the draft of version 4. They are
not frozen. Until the owner freezes them, each result is exploratory.
"""
