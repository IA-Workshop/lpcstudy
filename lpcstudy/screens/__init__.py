"""Try an idea quickly, before it earns a study run.

A *screen* is a small exploratory run. It uses development seeds only, and its
numbers are never study results. ``docs/screens.md`` explains both screens.

* ``conditions``: screen how much of the forecast error the conditions
  explain. ``condition_scores`` computes its scores.
* ``error_budget``: split the forecast error of PLP between its start state
  and its equations. ``wrong_equations`` makes the test cases,
  ``budget_geometry`` predicts the parts, and ``budget_scores`` scores them.
* ``trial``: give both screens the same states, readings and fits.
* ``tables``: select horizons and usable states.
* ``rules``: read a screen with rules that were fixed before the run.
* ``fission_loop``: define an exploratory system, a coolant loop that fission
  heats (``docs/fission_loop.md``). No screen uses it yet.
"""
