"""Test the method of ``lpc`` on three chaotic systems.

The study asks if four local predictability conditions (recurrence,
observability, instability and noise sensitivity) decide how to blend two
forecasts with a weight ``w*``. *CP* (context parroting) copies the future of
the nearest past. *PLP* (latent-state propagation) estimates the hidden state,
then solves the equations. The systems are Lorenz-63, Rossler and Chua. The
verdict is "supported" only if all three systems pass. The design is
docs/study/proposal_and_methods_v3.md (v3).

The command ``python -m lpcstudy`` runs the study. The folders follow the run:

* ``run``: the order of the stages, and the command line.
* ``systems``: the equations and parameters of each chaotic system.
* ``baselines``: a rule for the weight that does not use the conditions.
* ``data``: the trajectories, units and splits of each system.
* ``evaluation``: both forecasts scored against the true state, over many noise
  draws.
* ``cells``: the forecasts, rules and scores for one noise level and library
  size.
* ``validation``: the checks that must pass before a result counts.
* ``hypotheses``: the statistics of each hypothesis.
* ``sensitivity``: how the results change without one part, or with another
  error clip.
* ``statistics``: intervals, tests and verdicts, with no dynamics.
* ``counts``: the count of each clipped, replaced or failed value.
* ``dump``: the optional file with one value for each state.
* ``report``: the verdict table, the uncertainty budget and the figures.
* ``provenance``: what made a result: code, seed, settings and machine.

Later studies have their own folders: ``phase_j``, ``screens``, ``error_law``
and ``rq5``. Three modules serve all folders: ``config`` (each design
constant), ``seeds`` (which master seed a run can use) and ``records`` (the
types that the stages pass to one another).

Development work uses only development seeds. The code never uses the sealed
confirmatory seed in development (see ``seeds``).
"""
