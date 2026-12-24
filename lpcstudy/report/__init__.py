"""Turn the study results into verdicts, tables and figures.

This is the last stage of a run. It only formats the stored numbers of the
``results`` dictionary, and changes no number and no verdict. ``document``
puts the parts together, so read it first.

* ``verdict_table``: combine the verdicts of the systems, and print the
  verdict table.
* ``extension``: adapt the text of a report on the additional systems.
* ``formatting``: format numbers and intervals for a table.
* ``key_numbers``: write the main numbers of each hypothesis on one line.
* ``header``: print what made the results: commit, seed and platform.
* ``count_tables``: print the counts of the special cases and of the state
  fits.
* ``check_tables``: print the tables of the validation checks.
* ``clip_tables``: print how the error clip affects each verdict.
* ``result_tables``: print the tables of the regimes, the rules and the
  robustness runs.
* ``ablation_tables``: print what each condition and each coefficient adds.
* ``figures``: draw the four figures of a report.
* ``document``: write the report ``RESULTS.md`` and the file ``results.json``.
* ``interval_labels``: state the level and the method of each interval in a
  report.
* ``captions``: write the captions of the figures.
* ``quantities``: list the quantities of interest that a report must give.
* ``coverage``: hold the simulated coverage of the bootstrap intervals.
* ``uncertainty_budget``: print the uncertainty budget: each source of error
  and its size.
"""
