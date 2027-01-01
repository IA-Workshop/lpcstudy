"""Test the method on filmed motion of a real double pendulum.

The launches are those of the IBM double pendulum. ``tools/pendulum_test.py``
runs the approved test, and ``tools/pendulum_causes.py`` names causes.

* ``pendulum``: the equations, and the reader of the films.
* ``pendulum_split``: which launches are reserved for the test.
* ``pendulum_fit``: the constants of the equations.
* ``pendulum_forecast``: both forecasts and the predicted error.
* ``pendulum_rules``: the approved rules P1 to P4.
* ``pendulum_repairs``: the errors after each repair of a cause.
* ``pendulum_names``: the named causes, and how often they are right.
"""
