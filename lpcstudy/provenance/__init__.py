"""Record what each result came from.

Two runs that give the same number are comparable only if the code version,
the settings, the seed identifier, the library versions and the machine of
each are known.

* ``git``: read the commit and the state of the working tree.
* ``hardware``: describe the processor and the libraries that made the
  numbers.
* ``record``: collect what made a result: commit, seed, settings, versions and
  platform.

The record holds the seed identifier, never the value of the confirmatory
seed. No failure is silent: ``git_error`` records a git failure, and a package
that is not installed gets ``null``. The caller logs both. See LPC.PC.18
(provenance and determinism) in docs/agent/governance/project-constitution.md.
"""
