"""Score both forecasts against the true state, which only a simulation knows.

The study makes many noisy copies (*draws*) of each state. The *oracle* draws
give the exact error moments of a state, and thus its best weight. The
*evaluation* draws are independent of them. They copy what a real forecaster
sees, and they score the rules.

* ``setup``: what the scored forecasts need, with the clip of their errors.
* ``library``: the analog library of a system at one noise level.
* ``draws``: both forecasts of each state, for many draws of the noise.
* ``clipping``: the limit on very large errors, and the count of each change.
* ``moments``: the mean errors over the oracle draws.
* ``scoring``: the evaluation draws, with the estimated conditions.
* ``exact``: the conditions from the true state, as a reference.
"""
