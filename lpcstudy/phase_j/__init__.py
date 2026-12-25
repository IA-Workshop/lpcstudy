"""Measure what each local predictability condition adds to two decisions.

``docs/phase_j.md`` explains the design, the terms and the readings. The modules
run experiments A, B and D. ``joint`` is experiment C, and ``mechanisms`` is E.

* ``analysis``: run experiments A, B and D of phase J on one system.
* ``system_data``: read the arrays of one system from a state dump.
* ``targets``: compute the targets of the two decisions.
* ``jobs``: list the models that phase J fits for one system.
* ``learner``: fit the learned models, and choose their complexity.
* ``allocation_scores``: score a weight against the best weight of each state.
* ``dependence``: estimate the bias from a weight that depends on the noise.
* ``horizon_scores``: score a predicted horizon against the one that occurred.
* ``estimates``: give each estimate of phase J an interval and a reading.
* ``context``: hold what the tables of one system share.
* ``allocation_tables``, ``horizon_tables``: make the tables of A and D.
* ``pair_tables``: make the tables of the condition pairs (experiment B).
"""
