"""Collect the arrays of each state, and write ``states/<system>.npz``.

A normal run keeps only summary numbers in ``results.json``. The option
``--states-dump`` also keeps the numbers behind them, state by state. The
diagnostics in ``tools/rehearsal_diagnostics.py`` and the later study
``phase_j`` read this file. A sealed run can use the option. The file holds
the seed ID, never the seed value.

docs/states_file.md describes each array: its name, shape, unit and source.

* ``arrays``: select the arrays of a run that the state dump keeps.
* ``split_arrays``: select the arrays of one data split that the state dump
  keeps.
* ``state_dump``: hold and write the state dump: one value for each state of a
  run.

The dump only reads, so ``results.json`` is bitwise the same with it, except
for the leaf ``provenance.states_dump``.
"""
