"""Shared infrastructure of the RQ5 Central Fair experiments.

* ``guard``: the one seed-refusal helper (development seeds only).
* ``origins``: evaluation origins with noisy histories that both methods share.
* ``store``: per-cell records, with the oracle quantities in their own file.
* ``spec``: the experiment spec, the ``run()`` protocol and the manifest schema.
"""
