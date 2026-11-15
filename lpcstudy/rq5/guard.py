"""Seed refusal for RQ5 code (development seeds only, LPC.PC.7, AM-1).

Every RQ5 entry point takes its seed through ``resolve_seed``. It refuses a
sealed ``CONF-n`` id, any argument that names the confirmatory path, and the
phase J replication seeds DEV-5 to DEV-9, which RQ5 never reads. Anything else
goes to ``lpcstudy.seeds.resolve_dev_seed``, which accepts only ids in the
development registry. Refusal messages never contain a seed value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from lpcstudy import seeds

REFUSED_DEV_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(5, 10))
"""Phase J replication seeds, consumed by that study (AM-1)."""

REFUSED_ARGUMENT = "confirmatory"
EXIT_REFUSED = 64
"""Exit code of a refusal, as in ``tools/lpc_contrib.py``."""


class RQ5Refusal(seeds.SeedRefusal):
    """A seed or argument request that RQ5 code refuses."""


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

    Returns
    -------
    int
        The master seed.

    Raises
    ------
    RQ5Refusal
        For a CONF id, a confirmatory argument, or DEV-5 to DEV-9.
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
    if registry is None:
        registry = seeds.load_registry(seeds.REGISTRY_PATH)
    return seeds.resolve_dev_seed(seed_id, registry)
