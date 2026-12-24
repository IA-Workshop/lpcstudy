"""Tell when a forecast of a chaotic system can be trusted.

The package holds the method, and nothing about the study that tests it. The
page docs/method.md explains the ideas. Two forecasts are possible from a
noisy record of one signal. The *analog* forecast finds the most similar past
and copies what came next. The *physics* forecast estimates the hidden state,
then solves the equations. Four *local predictability conditions* (LPC) tell
how good each one is at this moment.

The folders follow the steps of the method:

* ``systems``: the equations of the chaotic systems, and their orbits.
* ``signal``: the record of one signal, and the delay vectors made from it.
* ``state``: the fit of the hidden state to the recent signal.
* ``conditions``: the four conditions: recurrence, observability, instability
  and noise sensitivity.
* ``forecast``: the two forecasts, and their errors over many draws of the
  noise.
* ``blend``: the weight between the two forecasts, from the conditions.
* ``horizon``: how long a forecast stays good.
* ``alignment``: the part of the error growth that a starting error receives.
* ``diagnosis``: a separate long-window method, which tests the equations.

``randomness``, ``digests`` and ``threads`` are small tools that the folders
share. The package never imports ``lpcstudy``. All numbers are float64.
"""

import jax

jax.config.update("jax_enable_x64", True)
