"""Run experiment C of phase J: does one profile serve both decisions?

``docs/phase_j.md`` explains the design, the terms and the readings.

* ``analysis``: run experiment C of phase J on one system.
* ``policies``: compute the horizon and the trust of a policy.
* ``cross_fit``: fit models so that no state is predicted by a model that saw
  it.
* ``inputs``: prepare the first-stage fits that experiment C shares.
* ``rankings``: compare which conditions matter for the two decisions (C1).
* ``retention``: test if the output of one decision is enough for the other
  (C2).
* ``joint_policies``: compare policies that make both decisions together (C3).
"""
