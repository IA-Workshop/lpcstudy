"""Research code for a study of two forecasters of chaotic systems.

The study compares two ways to forecast a chaotic system from noisy
measurements of one variable:

* *CP*: the analog forecaster (context parroting). It copies the future of
  the nearest past delay vector.
* *PLP*: the physics-based forecaster (latent-state propagation). It
  estimates the hidden state, then integrates the known equations.

The study asks if four local predictability conditions (recurrence,
observability, instability and noise sensitivity) decide how to blend the
two forecasts with a weight ``w*``. The test uses three systems (Lorenz-63,
Rossler and Chua). The verdict is "supported" only if all three systems
pass. The design is docs/study/proposal_and_methods_v3.md (v3).

The modules of the package:

* Settings and randomness: ``config`` (every design constant), ``seeds``
  (which master seed a run can use), ``data.make_rng`` (the only source of
  random numbers).
* Data: ``systems`` (the equations), ``embedding`` (delay vectors), ``data``
  (trajectories, units and splits).
* Forecasts and experiments: ``ensemble``, ``oracle``, ``estimation``,
  ``allocation``, ``dynamics``, ``networks``, ``pipeline``, ``experiments``,
  ``h1``, ``h2``, ``h3``, ``qn``, ``validation``, ``statistics``.
* Records and reports: ``identifiers`` (hypothesis names), ``provenance``
  (what made a result), ``report`` and ``budget`` (verdicts, tables and
  figures), ``dump`` (arrays with one value for each state).
* Entry point: ``__main__`` (``python -m lpcstudy``).

Development work uses only development seeds. The code never uses the
sealed confirmatory seed in development (see ``seeds``).
"""
