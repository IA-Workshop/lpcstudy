"""Try an idea quickly, before it earns a study run.

A *screen* is a small exploratory run. It uses development seeds only, and its
numbers are never study results. Finalists are run again in double precision.

* ``rules``: read a screen with rules that were fixed before the run.
* ``conditions``: screen how much of the forecast error the conditions
  explain.
* ``error_budget``: split the forecast error of PLP between its start state
  and its equations.

``screen_system`` measures how much of the state-to-state variation of the log
error each product of conditions explains, with no fitted coefficient except
one constant offset. The *starting error* ``eps`` of the physics forecast is
``rho * nu``, with ``rho`` the noise level and ``nu`` the observability factor.
For the analog forecast it is the mismatch of the analog.

Precision
---------
The study computes in float64. A consumer GPU does float64 arithmetic at
1/64 of its float32 rate, so a screen can choose its arithmetic:

* ``double``: float64 throughout.
* ``single``: float32 throughout.
* ``paired``: each state is the unevaluated sum of two float32 numbers. The
  second number keeps what the addition of the RK4 increment rounds off
  (error-free ``two_sum``). The vector field stays in float32, and there is
  no float64 arithmetic on the device. This is the two-float state of Barad
  (2026), arXiv:2611.05365. RK4 adds an increment to the state, so the pair
  removes the part of the round-off that accumulates.

In all three modes the reference orbit is float64 on the CPU. Thus the modes
use the same states and noise, and their results can be compared state by
state. The least-squares fits use an orthogonal factorization of the Jacobian
``A``, not ``A^T A``, because the product squares the condition number. In
float32 that is the difference between a usable and an unusable ``nu`` at the
worst-observed states.
"""
