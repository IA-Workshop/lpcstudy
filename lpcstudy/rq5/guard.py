"""Seed refusal for RQ5 code (development seeds only, LPC.PC.7, AM-1).

Every RQ5 entry point takes its seed through ``resolve_seed``. It refuses a
sealed ``CONF-n`` id, any argument that names the confirmatory path, and the
phase J replication seeds DEV-5 to DEV-9, which RQ5 never reads. The held-out
ids DEV-10 to DEV-14 are refused until the freeze marker exists (AM-2 P1).
Anything else
goes to ``lpcstudy.seeds.resolve_dev_seed``, which accepts only ids in the
development registry. Refusal messages never contain a seed value.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

from lpcstudy import seeds

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_FILE = REPO_ROOT / "docs" / "agent" / "notes" / "rq5" / "rq5-frozen.json"
FREEZE_TAG = "rq5-freeze"
FROZEN_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(10, 15))
"""Held-out ids, readable only after the joint freeze (AM-2)."""

REFUSED_DEV_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(5, 10))
"""Phase J replication seeds, consumed by that study (AM-1)."""

REFUSED_ARGUMENT = "confirmatory"
EXIT_REFUSED = 64
"""Exit code of a refusal, as in ``tools/lpc_contrib.py``."""


class RQ5Refusal(seeds.SeedRefusal):
    """A seed or argument request that RQ5 code refuses."""


def freeze_exists() -> bool:
    """Return whether the frozen spec file and the freeze tag both exist."""
    if not FROZEN_FILE.is_file():
        return False
    done = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG}"],
        cwd=REPO_ROOT, capture_output=True, check=False,
    )
    return done.returncode == 0


def refuse_arguments(arguments: Iterable[str]) -> None:
    """Refuse any command-line argument that names the confirmatory path.

    Parameters
    ----------
    arguments : iterable of str
        The raw command-line arguments.

    Raises
    ------
    RQ5Refusal
        If an argument contains ``confirmatory`` (case-insensitive).
    """
    if any(REFUSED_ARGUMENT in str(item).lower() for item in arguments):
        raise RQ5Refusal("the confirmatory path is not available to RQ5 code")


def resolve_seed(
    seed_id: str,
    arguments: Iterable[str] = (),
    registry: Mapping[str, int] | None = None,
    frozen: bool | None = None,
) -> int:
    """Return the master seed of an RQ5-eligible development id.

    Parameters
    ----------
    seed_id : str
        An id of the form ``DEV-n``.
    arguments : iterable of str, optional
        The raw command-line arguments, checked by ``refuse_arguments``.
    registry : mapping, optional
        Maps id to master seed. Defaults to the registry file.
    frozen : bool, optional
        Whether the freeze marker exists. Defaults to ``freeze_exists()``.

    Returns
    -------
    int
        The master seed.

    Raises
    ------
    RQ5Refusal
        For a CONF id, a confirmatory argument, DEV-5 to DEV-9, or DEV-10 to
        DEV-14 before the freeze.
    lpcstudy.seeds.SeedRefusal
        If the id is malformed or unregistered.
    """
    refuse_arguments(arguments)
    if seeds.SEALED_ID_PATTERN.fullmatch(seed_id):
        raise RQ5Refusal(f"sealed id {seed_id} is not available to RQ5 code")
    if seed_id in REFUSED_DEV_IDS:
        raise RQ5Refusal(
            f"{seed_id} was consumed by phase J and is never read by RQ5"
        )
    if seed_id in FROZEN_IDS and not (freeze_exists() if frozen is None else frozen):
        raise RQ5Refusal(f"{seed_id} is held out until the {FREEZE_TAG} marker exists")
    if registry is None:
        registry = seeds.load_registry(seeds.REGISTRY_PATH)
    return seeds.resolve_dev_seed(seed_id, registry)
