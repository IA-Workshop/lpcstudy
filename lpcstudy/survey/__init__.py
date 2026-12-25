"""Prepare the ``dysts`` collection of chaotic systems for the error law.

``dysts`` is a public collection of chaotic systems with their parameters. The
survey asks how generally the error law of methods version 4 holds. This
folder does the first part only. It loads the equations, and it checks that the
study can integrate each system.

No module here computes a condition of predictability or a forecast error. The
plan needs that: the systems of the later test must stay unseen.

* ``collection``: which systems fit the method, from the labels of ``dysts``.
* ``equations``: the equations as JAX functions.
* ``numerics``: the time step, the orbit and the Lyapunov exponents.

The folder needs ``dysts``: ``uv pip install -r requirements-survey.txt``.
"""
