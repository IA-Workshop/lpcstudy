"""Define the chaotic systems that the study uses.

* ``equations``: the equations of each system, as ``ds/dt = f(s)``.
* ``starts``: the sets of starting guesses that the study compares.
* ``catalog``: the systems, with their parameters.
* ``fission_loop``: an exploratory system, a coolant loop that fission heats
  (``docs/fission_loop.md``). It is not in the catalog.

The study uses three core systems: Lorenz-63, Rossler and Chua. The six
*extension systems* S1 to S6 (phase H of ROADMAP.md) are exploratory. They are
outside ``V3_SYSTEMS`` and every preset. ``lpc.systems`` integrates the
equations.
"""
