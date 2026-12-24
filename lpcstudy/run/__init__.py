"""Run the stages of the study in order, and collect the results.

* ``options``: read the command line of a run, and refuse a setting that is
  not allowed.
* ``system``: run every stage of the study for one system.
* ``robustness``: repeat the main measurements with one setting changed at a
  time.
* ``totals``: sum the counts of a run, and write them to its log.

The validation checks V1 to V7 and the experiments E1 to E6 are those of v3,
section 6. The stages are:

* Stage (i), generation of the dynamical system: ``Study.context``.
* Stage (ii), validation of the mechanism: ``run_system``, with V1 to V6, E1
  and E2. The validation gate is not final before V7 (needs E1).
* Stage (iii), allocation and horizon tests: ``run_system`` (E3, E4).
* Stage (iv), state abstraction and benchmarks: ``run_system`` (E5).
* Stage (v), robustness: ``run_robustness``.

Each count of a clipped, replaced or dropped case goes into the ``handling``
block of the results and into WARNING lines of the run log.
"""
