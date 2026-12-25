"""Report how much each verdict depends on the level of the error clip.

The study clips each forecast error at ``error_clip`` = 10 sigma_x (v3,
section 4). This folder computes the verdict statistics again with a limit
of 20 sigma_x. It is only a report: it works on copies, changes no verdict,
marks no result provisional and draws no new random numbers.

* ``block``: put the result of one system together. Read it first.
* ``inputs``: hold what the block reads, and check it.
* ``perturb``: double the error clip, and compute the errors again.
* ``refit``: fit and score the rules again under the doubled clip.
* ``criteria``: compute each hypothesis again under the doubled clip.
* ``entries``: record how far the doubled clip moves one number.
* ``invariance``: state which results the error clip cannot change.
* ``flags``: write the warnings about the error clip to the run log.

The derivations are in
docs/archive/records/work/WU-0002.11e-clip-sensitivity.md.
"""
