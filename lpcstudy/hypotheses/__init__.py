"""Test each hypothesis of the study.

``h1`` asks how the errors scale, ``h2`` what decides the best weight, and
``h3`` if a few regimes are enough. Each hypothesis has its own module.

* ``identifiers``: hold the identifier table: names, roles and pass rules of
  the hypotheses.
* ``criteria``: levels and result helpers that the hypothesis modules share.
* ``gain_bound``: gain bound: the horizon gain of the oracle blend against
  Theorem P1.
* ``noise_redundancy``: secondary question Q-N: does the noise sensitivity add
  information?.
"""
