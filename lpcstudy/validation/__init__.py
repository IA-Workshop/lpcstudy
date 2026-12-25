"""Check that the code works before a result counts.

The *validation gate* is the set of checks V1 to V7 of v3, section 6. V7 runs
after experiment E1 (the noise sweep), and the others run before it.

* ``numerics``: V1, V5 and V6: check the derivatives, the survival estimate
  and the integrator.
* ``estimator_efficiency``: V2 and V7: check that the state fit reaches the
  smallest error that theory allows.
* ``analog_horizon``: V3: report how long the analog forecast stays good.
* ``convergence``: V4: check that more noise draws do not change the weight.
* ``gate``: decide if the checks permit the hypothesis tests.
* ``error_bound``: compute the bound of Theorem P2(c) on the physics error.
* ``theorems``: check the theorems of the study on the states of a run.

The theorem checks are reported only. They are not hypothesis tests and not
part of the gate.
"""
