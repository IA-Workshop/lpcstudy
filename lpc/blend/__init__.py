"""Choose the weight between the analog forecast and the physics forecast.

A blend is ``w * CP + (1 - w) * PLP``. An *allocation rule* gives the weight
``w`` on CP for each state and each horizon. The weights have the shape
``(n, E, nH)``, with ``n`` states, ``E`` evaluation draws and ``nH`` horizons.

* ``weight``: compute the best weight between two forecasts, and the cost of
  another.
* ``profile``: estimate the four conditions from the signal alone, as one
  profile.
* ``closed_form``: compute the weight from the four conditions with a formula.
* ``constant``: compute one weight for all states (the simplest rule to beat).
* ``error_predictor``: learn the size of each forecast error, and weight the
  forecasts by it.
* ``regimes``: group states into a few regimes with a decision tree, one
  weight for each.
* ``labels``: name the rules that choose a weight.

The rules are A0 (CP alone), A1 (PLP alone), A2 (``constant``), A3
(``error_predictor``), A4 (``closed_form``) and A5 (``regimes``). *Oracle*
values use the true state. *Deployable* values use only the observations. The
rules A4o and A* use oracle values, so they are references only.

Leakage rule (Methods v2, section M8): oracle values are training targets
only, on the construction and calibration splits. At evaluation, A0 to A5 use
only deployable values.
"""
