"""Check that the code works before a result counts.

The *validation gate* is the set of checks V1 to V7 of v3, section 6. Checks V1
to V6 run before the experiments, and V7 runs after experiment E1 (the noise
sweep).

* ``numerics``: check the derivatives, the integrator and the survival
  estimate.
* ``estimator_efficiency``: check that the state fit reaches the smallest
  error that theory allows.
* ``analog_horizon``: report how long the analog forecast stays good, as a
  reference.
* ``gate``: decide if the checks permit the hypothesis tests.
* ``error_bound``: compute the bound of Theorem P2(c) on the physics error.
* ``convergence``: check that more noise draws do not change the best weight.
* ``theorems``: check the theorems of the study on the states of a run.

* V1 compares the Jacobians from automatic differentiation with finite
  differences.
* V2 checks that the state estimator reaches the Cramer-Rao floor at
  small noise. This floor is the smallest error that an unbiased
  estimator can reach.
* V3 reports the *valid-prediction time* of the analog forecaster (CP): the
  time that its forecast stays within the tolerance. It is a reference
  against published values.
* V4 checks that the number of noise draws is large enough.
* V5 checks the Kaplan-Meier survival estimator on data with a known
  answer.
* V6 checks the fourth-order Runge-Kutta (RK4) flow map: it halves the
  step.
* V7 checks the efficiency of the state estimator over the noise sweep.

The bound of Theorem P2(c) (v3, section 3) limits how much noise moves the
retrieved analog. Its check is for reports only. It is not a hypothesis test
and not part of the gate.
"""
