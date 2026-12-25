"""Tell when a forecast of a chaotic system can be trusted.

The page docs/method.md explains the ideas: two forecasts from a noisy record,
and four *local predictability conditions* (LPC) that tell how good each one is
at this moment. The folders follow the steps of the method:

* ``systems``: the equations of the chaotic systems, and their orbits.
* ``signal``: the record of one signal, and its delay vectors.
* ``state``: the fit of the hidden state to the recent signal.
* ``conditions``: recurrence, observability, instability, noise sensitivity.
* ``forecast``: the two forecasts, and their errors over many noise draws.
* ``blend``: the weight between the two forecasts, from the conditions.
* ``horizon``: how long a forecast stays good.
* ``alignment``: the part of the error growth that a starting error receives.
* ``diagnosis``: a separate long-window method, which tests the equations.

The package holds nothing about the study that tests the method, and it never
imports ``lpcstudy``. All numbers are float64.
"""

import jax

jax.config.update("jax_enable_x64", True)
