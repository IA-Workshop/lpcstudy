"""Run the three ablations of one system, and time each one."""

from __future__ import annotations

import time

from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, FittedRules, RuleScores
from lpcstudy.sensitivity.ablation.coefficients import a4_coefficient_block
from lpcstudy.sensitivity.ablation.conditions import profile_ablation
from lpcstudy.sensitivity.ablation.regimes import a5_ablation_block


def ablation_block(
    core: Cell,
    rules: FittedRules,
    scores: dict[str, RuleScores],
    config: StudyConfig,
) -> dict:
    """Return the ``ablation`` block of one system, with no verdict.

    ``core`` is the core cell, and ``rules`` are fitted on it. ``scores`` are
    the test scores of the rules. A4 and A5 are the bases of the ratios.

    No existing random stream is consumed or moved. Ablation (a) and row (b3)
    have their own ``make_rng`` labels. Rows (b1) and (b2) intentionally draw
    the resamples of Q-N again.

    Returns
    -------
    dict
        ``role``, ``cell`` (noise, library size, ``H_ref`` in steps),
        ``A4_coefficients``, ``profile_conditions`` and
        ``A5_without_condition``. Each part has its wall time in the key
        ``seconds`` (s), which ``tools/leafdiff.py`` skips.
    """
    out: dict = {
        "role": "estimate",
        "cell": {
            "noise": core.noise,
            "library_size": core.library_size,
            "reference_horizon": config.reference_horizon,
        },
    }
    parts = (
        (
            "A4_coefficients",
            lambda: a4_coefficient_block(
                core, rules, scores["A4"].state_mse_ref, config
            ),
        ),
        ("profile_conditions", lambda: profile_ablation(core, rules, config)),
        (
            "A5_without_condition",
            lambda: a5_ablation_block(
                core, rules, scores["A5"].state_mse_ref, config
            ),
        ),
    )
    for key, build in parts:
        start = time.time()
        out[key] = build()
        out[key]["seconds"] = time.time() - start
    return out
