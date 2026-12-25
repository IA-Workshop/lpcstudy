"""Simulate a dynamical system and measure how fast its errors grow.

The caller gives the system as an ordinary differential equation
``ds/dt = f(s)``. The *flow map* moves a state forward by one observation
interval, with fixed steps of the classical fourth-order Runge-Kutta method
(RK4).

* ``spec``: the description of a system that the caller writes.
* ``starts``: the starting guesses that the state fit can try.
* ``orbits``: integrate the equations, and refuse an orbit that diverges.
* ``lyapunov``: compute how fast a small error grows.

The *orbit guard* refuses a run if a simulated orbit becomes non-finite or
leaves the attractor bound.
"""
