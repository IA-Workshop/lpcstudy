"""Tell when a forecast of a chaotic system can be trusted.

The page docs/method.md explains the ideas: two forecasts from a noisy record,
and four *local predictability conditions* (LPC) that tell how good each one is
at this moment. The folders follow the steps of the method:

* ``systems``: the description of a system, its orbits and error growth.
* ``signal``: the delay vectors of one signal, with its units and equations.
* ``state``: the fit of the hidden state to the recent signal.
* ``conditions``: recurrence, observability, instability, noise sensitivity.
* ``forecast``: the two forecasts, and the conditions of a moment.
* ``blend``: the weight between the two forecasts, from the conditions.
* ``horizon``: how long a forecast stays good.
* ``alignment``: the part of the error growth that a starting error receives.
* ``diagnosis``: a separate long-window method, which tests the equations.

``floors`` holds the smallest denominator, ``randomness`` makes the random
numbers, and ``digests`` and ``threads`` are small helpers. The tuning numbers
of a part are fields of its settings class or default arguments.

The package holds only the method. The caller supplies the signal and the
equations, so no particular system is named here. All numbers are float64.
"""

import jax

jax.config.update("jax_enable_x64", True)
