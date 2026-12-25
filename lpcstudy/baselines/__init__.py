"""Hold the rules that the study compares with the conditions.

A *baseline* is a rule for the weight that does not use the four conditions.
The study asks if the conditions do better.

* ``error_predictor``: a network learns the size of each forecast error (A3).

The simplest baselines need no module: one forecast alone (A0, A1), and one
weight for all states (A2, ``lpc.blend.constant.pooled_weight``).
"""
