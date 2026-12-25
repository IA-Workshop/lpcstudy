"""Estimate the hidden state from a noisy delay vector.

A small neural network gives a first guess. A least-squares fit of the
equations to the delay vector then improves the guess.

* ``network``: train the small neural networks of the state estimator and the
  allocator.
* ``settings``: the tuning numbers of the fit.
* ``fit_quality``: describe how well the fit of the hidden state went.
* ``window_fit``: fit the state at the start of the window to the readings.
* ``estimator``: estimate the PLP state ``psi``: a learned guess plus a
  model-based fit.
"""
