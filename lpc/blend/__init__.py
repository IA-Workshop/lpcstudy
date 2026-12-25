"""Choose the weight between the analog forecast and the physics forecast.

A blend is ``w * CP + (1 - w) * PLP``. An *allocation rule* gives the weight
``w`` on CP for each state and each horizon. The weights have the shape
``(n, E, nH)``, with ``n`` states, ``E`` evaluation draws and ``nH`` horizons.

* ``weight``: the best weight of a state, and the cost of another weight.
* ``profile``: the four conditions, estimated from the signal alone.
* ``closed_form``: the weight from the conditions, with a formula.
* ``regimes``: one weight for each group of similar conditions.
* ``constant``: one weight for all states, the simplest reference.

*Oracle* values use the true state, which only a simulation knows. They are
training targets and references. *Deployable* values use only the
observations, and a rule in use sees nothing else.
"""
