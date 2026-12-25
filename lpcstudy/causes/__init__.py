"""Test if the method names the cause of a forecast failure correctly.

The program names the repair that is predicted to lower the error of each
forecast most, from one noisy record and the equations. Then it applies every
repair and measures the errors. A name is correct if the named repair gives the
smallest measured error.

* ``measure``: predict the error after each repair, and measure it.
* ``judge``: judge the claims and the controls from these arrays.
* ``run``: do both for one system, and write the names first.

The physics forecast (PLP) has three repairs: a *window* of twice the length, a
second *sensor*, and a *quiet* sensor with half the noise. The first two point
to observability. The data forecast (CP) has two: a record with ten times
*more* moments, which points to recurrence, and a *quiet* sensor.

The rules are those of stage 1 of the plan of 2026-12-25. They are not frozen.
Until the owner freezes them, each result is exploratory.
"""
