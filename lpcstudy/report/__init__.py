"""Turn the study results into verdicts, tables and figures.

This is the last stage of a run. It only formats the stored numbers of the
``results`` dictionary, and changes no number and no verdict. ``document``
puts the parts together, so read it first.

* ``document``, ``header``, ``extension``: the report as a whole.
* ``verdict_table``, ``key_numbers``, ``interval_labels``: the verdicts.
* ``result_tables``, ``ablation_tables``: the other results.
* ``check_tables``, ``count_tables``, ``clip_tables``: the validation checks
  and the special cases.
* ``quantities``, ``budget``, ``coverage``: what each number means, and how
  far to trust it.
* ``figures``, ``captions``: the four figures.
* ``formatting``: numbers and intervals as text.
"""
