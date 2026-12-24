"""Define the chaotic systems, their orbits and their Lyapunov exponents.

Each system is an ordinary differential equation ``ds/dt = f(s)``. The *flow
map* moves a state forward by one observation interval, with fixed steps of
the classical fourth-order Runge-Kutta method (RK4).

* ``fields``: write the equations of each chaotic system as a function ds/dt =
  f(s).
* ``starts``: name the starting guesses that the state fit tries for a system.
* ``catalog``: list the systems that the package knows, with their parameters.
* ``orbits``: integrate the equations in time, and refuse an orbit that
  diverges.
* ``lyapunov``: compute how fast a small error grows: the Lyapunov exponents
  of a system.

The *Lyapunov time* ``1 / lambda_max`` is the time in which small errors grow
by a factor of e. The observation interval of each system makes one Lyapunov
time equal to ``steps_per_lyapunov`` steps. The value 30 is the ``dysts``
convention of the Methods document.

The *orbit guard* refuses a run if a simulated orbit becomes non-finite or
leaves the attractor bound. The study uses three core systems: Lorenz-63,
Rossler and Chua. The six *extension systems* S1 to S6 (phase H of ROADMAP.md)
are exploratory. They are outside ``V3_SYSTEMS`` and every preset.
"""
