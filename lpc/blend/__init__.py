"""Choose the weight between the analog forecast and the physics forecast.

A blend is ``w * CP + (1 - w) * PLP``. An *allocation rule* gives the weight
``w`` on CP for each state and each horizon. The weights have the shape
``(n, E, nH)``, with ``n`` states, ``E`` evaluation draws and ``nH`` horizons.

* ``weight``: the best weight of a state, and the cost of another weight.
* ``profile``: the four conditions, estimated from the signal alone.
* ``constant``, ``error_predictor``, ``closed_form``, ``regimes``: the rules.
* ``labels``: the names of the rules.

The rules are A0 (CP alone), A1 (PLP alone), A2 (``constant``), A3
(``error_predictor``), A4 (``closed_form``) and A5 (``regimes``). *Oracle*
values use the true state. *Deployable* values use only the observations. The
rules A4o and A* use oracle values, so they are references only.

Leakage rule (Methods v2, section M8): oracle values are training targets
only, on the construction and calibration splits. At evaluation, A0 to A5 use
only deployable values.
"""
