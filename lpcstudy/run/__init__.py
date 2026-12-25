"""Run the stages of the study in order, and collect the results.

* ``options``: read the command line, and refuse a setting that is not allowed.
* ``system``: run stages (ii) to (iv) for one system.
* ``sweeps``: compute the cells of the noise sweep and of the library sweep.
* ``robustness``: run stage (v), with one setting changed at a time.
* ``fingerprints``: record what a run fitted, so that two runs can be compared.
* ``result_counts``: copy the counts that the hypothesis results already hold.
* ``totals``: sum the counts of a run, and write them to its log.

The stages, the checks V1 to V7 and the experiments E1 to E6 are those of v3,
section 6. Stage (i) makes the trajectories (``Study.context``). Stage (ii)
validates the mechanism (V1 to V6, E1 and E2). Stage (iii) tests the weight
and the horizons (E3, E4). Stage (iv) tests the regimes (E5).
"""
