"""Define the chaotic systems, their orbits and their Lyapunov exponents.

Each system is an ordinary differential equation ``ds/dt = f(s)``. The *flow
map* moves a state forward by one observation interval, with fixed steps of
the classical fourth-order Runge-Kutta method (RK4).

* ``fields``: the equations of each chaotic system, as ``ds/dt = f(s)``.
* ``starts``: the starting guesses that the state fit tries for a system.
* ``catalog``: the systems that the package knows, with their parameters.
* ``orbits``: integrate the equations, and refuse an orbit that diverges.
* ``lyapunov``: compute how fast a small error grows.

The *orbit guard* refuses a run if a simulated orbit becomes non-finite or
leaves the attractor bound. The study uses three core systems: Lorenz-63,
Rossler and Chua. The six *extension systems* S1 to S6 (phase H of ROADMAP.md)
are exploratory. They are outside ``V3_SYSTEMS`` and every preset.
"""
