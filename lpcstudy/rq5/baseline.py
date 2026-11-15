"""The deployable LPC-guided hybrid, run through the existing pipeline (R5).

``run_hybrid`` calls ``Study.run_cell``, ``fit_rules`` and ``rule_weights`` in
that order and changes nothing in them, so its arrays are those of a normal
study run. It adds the blended error of any rule, which is the one
``score_rules`` forms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.pipeline import (
    Cell,
    FittedRules,
    Study,
    fit_rules,
    rule_weights,
)


@dataclass
class HybridResult:
    """A core cell, its fitted rules and the test-split rule weights.

    Attributes
    ----------
    cell : Cell
        The core cell, with evaluation draws on every split.
    rules : FittedRules
        Rules fitted on the construction and calibration splits.
    weights : dict[str, np.ndarray]
        Rule label to weight ``(n, E, nH)`` on the test split (1 is CP).
    """

    cell: Cell
    rules: FittedRules
    weights: dict[str, np.ndarray]

    def errors(self, rule: str) -> np.ndarray:
        """Return the blended test error of a rule, ``(n, E, nH)``.

        The error is ``w e_CP + (1 - w) e_PLP`` against the noise-free truth,
        in units of ``sigma_x``.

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
    """Run one core cell, fit the rules and weigh the test split.

    Parameters
    ----------
    study : Study
        A study built on the config of one development seed
        (``seeds.with_seed``); a fresh study per seed.
    system : str
        System name.
    noise : float
        Noise level as a fraction of ``sigma_x``.
    size : int
        Library size.

    Returns
    -------
    HybridResult
        The cell, the fitted rules and every rule's test weights.
    """
    cell = study.run_cell(system, noise, size, core=True, with_evals=True)
    rules = fit_rules([cell], study.config)
    weights = rule_weights(
        rules, cell.splits["test"], noise, study.config, cell.horizons
    )
    return HybridResult(cell=cell, rules=rules, weights=weights)
