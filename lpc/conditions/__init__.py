"""Measure the four local predictability conditions of a state.

* *Recurrence*: how near is the most similar past? ``lpc.forecast.analog``
  finds it, because the analog forecast uses the same search.
* *Observability*: how well does the signal show the hidden state?
* *Instability*: how fast do small errors grow?
* *Noise sensitivity*: how far does noise move the match? See
  ``lpc.forecast.analog.retrieval_spread``.

The modules of this folder:

* ``instability``: compute instability: how much a small error of the state
  grows.
* ``observability``: compute observability: how well the recent signal fixes
  the hidden state.
* ``local_dimension``: estimate the local dimension of the attractor around a
  state.
* ``exact``: compute the exact conditions of a state, from the true state.

``lpc.blend.profile`` estimates the same four conditions from the signal alone.

Conventions: the functions take states in *physical* coordinates, unless a
docstring says otherwise. The gain and the observability factor use *whitened*
states (scaled so that the state has unit covariance) and *normalized*
observations (``x / sigma_x``). Thus they are dimensionless, and they are
comparable between systems. Time is in steps (30 steps = 1 Lyapunov time).
"""
