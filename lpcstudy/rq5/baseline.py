"""Run the deployable LPC-guided hybrid through the existing pipeline.

The *hybrid* blends the analog forecaster (CP) and the physics-based
forecaster (PLP) with a weight from a rule on the deployable profile of
the four local predictability conditions (LPC). ``run_hybrid`` calls
``Study.run_cell``, ``fit_rules`` and ``rule_weights`` in that order and
changes nothing in them. So its arrays are those of a normal study run.
The module adds the blended error of each rule, as ``score_rules`` forms
it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.cells.rules import fit_rules
from lpcstudy.cells.scoring import rule_weights
from lpcstudy.cells.study import Study
from lpcstudy.records import Cell, FittedRules


@dataclass
class HybridResult:
    """Hold a core cell, its fitted rules and its rule weights on the test set.

    The shapes use ``n`` states, ``E`` draws and ``nH`` horizons.

    Attributes
    ----------
    cell : Cell
        The core cell, with evaluation draws on every split.
    rules : FittedRules
        Rules fitted on the construction and calibration splits.
    weights : dict[str, np.ndarray]
        Weight of each rule label on the test split, ``(n, E, nH)``
        (dimensionless). A weight of 1 is all CP.
    """

    cell: Cell
    rules: FittedRules
    weights: dict[str, np.ndarray]

    def errors(self, rule: str) -> np.ndarray:
        """Return the blended test error of a rule, ``(n, E, nH)``.

        The error is ``w e_C + (1 - w) e_P`` against the noise-free truth,
        in units of ``sigma_x``. Here ``e_C`` and ``e_P`` are the CP and PLP
        errors.

        Raises
        ------
        KeyError
            If ``rule`` is not one of ``weights``.
        """
        if rule not in self.weights:
            raise KeyError(f"unknown rule {rule!r}; have {sorted(self.weights)}")
        w = self.weights[rule]
        evals = self.cell.splits["test"].evals
        return w * evals.cp_err + (1 - w) * evals.plp_err


def run_hybrid(
    study: Study, system: str, noise: float, size: int
) -> HybridResult:
    """Run one core cell, fit the rules and compute the test-split weights.

    Parameters
    ----------
    study : Study
        A study on the configuration of one development seed
        (``seeds.with_seed``). Use a new study for each seed.
    system : str
        System name.
    noise : float
        Noise level as a fraction of ``sigma_x``.
    size : int
        Library size (points).

    Returns
    -------
    HybridResult
        The cell, the fitted rules and the test weights of each rule.
    """
    cell = study.run_cell(system, noise, size, core=True, with_evals=True)
    rules = fit_rules([cell], study.config)
    weights = rule_weights(
        rules, cell.splits["test"], noise, study.config, cell.horizons
    )
    return HybridResult(cell=cell, rules=rules, weights=weights)
