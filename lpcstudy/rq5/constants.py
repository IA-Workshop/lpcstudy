"""Hold the names and values that several RQ5 modules and tools share.

The modules that had a copy import the value here under the old name. The
old names stay, because ``tools/rq5_freeze_check.spec_from_code`` reads the
constants by attribute name. The random-stream label tuples are not here:
each stays in its module, with its own text and order.
"""

from __future__ import annotations

from collections.abc import Sequence

from lpcstudy.vocabulary import CORE_SYSTEMS, DEVELOPMENT_LABEL

__all__ = [
    "BASE_NOISE",
    "BASE_SIZE",
    "CORE_SYSTEMS",
    "HELD_OUT_SEEDS",
    "REFERENCE_STEPS",
    "T5B_CATEGORIES_FILE",
    "T5B_MODELS_FILE",
    "T5D_MODELS_FILE",
    "T5E_MODELS_FILE",
    "TRAIN_SEEDS",
    "label_text",
]

# Design and tuning seeds DEV-1 to DEV-4.
TRAIN_SEEDS: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(1, 5))
# Held-out development seeds DEV-10 to DEV-14.
HELD_OUT_SEEDS: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(10, 15))

# Base noise level, as a fraction of sigma_x (dimensionless).
BASE_NOISE = 0.01
# Base library size of CP (points).
BASE_SIZE = 10_000

# Primary horizon H_ref, in steps (30 steps = 1 Lyapunov time).
REFERENCE_STEPS = 30

# Names of the files of the fitted models of T5b, T5d and T5e, and of the
# categories of each trained system of T5b.
T5B_MODELS_FILE = "t5b_models.joblib"
T5B_CATEGORIES_FILE = "t5b_categories.json"
T5D_MODELS_FILE = "t5d_models.joblib"
T5E_MODELS_FILE = "t5e_models.joblib"


def label_text(seed_id: str | Sequence[str]) -> str:
    """Return the development label of each record of an RQ5 test.

    A pooled record gives the sequence of its seeds. Then the label names
    all of them, joined by "/".
    """
    seeds = seed_id if isinstance(seed_id, str) else "/".join(seed_id)
    return f"{DEVELOPMENT_LABEL.format(seed_id=seeds)}; provisional thresholds"
