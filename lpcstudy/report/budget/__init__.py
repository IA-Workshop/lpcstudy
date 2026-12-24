"""Print the uncertainty budget: each source of error and its size.

A statistic without its uncertainty is not a result. The *uncertainty
budget* has one table for each primary quantity of interest (QoI), with one
row for each source of error. The primary hypotheses are H2a, H2b and H3c
(docs/study/proposal_and_methods_v3.md, section 2).

* ``table``: put the rows of each table together. Read it first.
* ``cells``: write the size of each source of error, with its flag.
* ``methods``: tell how each size was estimated.
* ``parts``: read the stored intervals of a QoI from the results.
* ``formulas``: compute the indicative sizes and the 10% flag.
* ``wording``: hold the fixed texts, titles and row names.

The functions read the ``results`` dictionary and change no number. The
design is DEC-0024 (the uncertainty budget design, M1 to M9) in
docs/agent/records/decisions.md. The rules are NVVUQ.3, 15, 16 and 22 in
docs/agent/governance/LVL1-profile-NVVUQ.md.
"""
