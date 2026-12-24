"""Seed registry and guard for the confirmatory seed (LPC.PC.7, NVVUQ.18).

Every random number in the study comes from a "master seed", an integer that
makes a run repeatable. This module decides which master seed a run may use.

* A development run names a registered seed by id (``DEV-0``, ``DEV-1``, ...).
  The ids and their values live in ``seeds/development_seeds.json``. A raw
  integer is never accepted from the command line.
* A confirmatory run (a final test of the hypotheses) names a sealed id
  (``CONF-1``, ``CONF-2``, ...) and takes its seed and a secret "salt" from
  environment variables. The seed is accepted only if its SHA-256 hash (a
  one-way fingerprint) matches the latest commitment for that id that was
  recorded in the governance ledger before any data were seen. This proves the
  seed was fixed in advance without revealing it.

Every refusal is a ``SeedRefusal`` whose message names LPC.PC.7 and never
contains a seed or salt value. ``__main__`` calls this module before anything
else is run; ``with_seed`` then stamps the chosen seed on a ``StudyConfig``
from ``config``, and ``data.make_rng`` turns it into random streams.
"""

from __future__ import annotations

import dataclasses
import hmac
import json
import re
from collections.abc import Mapping
from pathlib import Path

from .config import StudyConfig

# File layout: the schema name that the registry file must carry, and where the
# registry and the ledger live in the repository.
REGISTRY_SCHEMA = "lpcstudy.seed-registry/1"
REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO_ROOT / "seeds" / "development_seeds.json"
LEDGER_PATH = REPO_ROOT / "docs" / "agent" / "governance" / "ledger.jsonl"
# Seeds are unsigned 64-bit integers; the environment variable names below
# carry the confirmatory seed and its salt.
SEED_LIMIT = 2**64
SEED_ID_PATTERN = re.compile(r"DEV-(0|[1-9][0-9]*)")
SEALED_ID_PATTERN = re.compile(r"CONF-[1-9][0-9]*")
HELD_OUT_IDS = frozenset(f"DEV-{n}" for n in range(10, 15))
"""RQ5 held-out ids. Only RQ5 code, at its freeze tag, may read them."""
SEED_VARIABLE = "LPC_CONF_SEED"
SALT_VARIABLE = "LPC_CONF_SALT"


class SeedRefusal(Exception):
    """A seed request that LPC.PC.7 forbids.

    The message never holds a seed or salt value, so printing it is safe.

    Parameters
    ----------
    reason : str
        Why the request was refused (also kept as ``self.reason``).
    """

    def __init__(self, reason: str) -> None:
        super().__init__(f"(LPC.PC.7) {reason}")
        self.reason = reason


def load_registry(path: Path) -> dict[str, int]:
    """Read the development-seed registry and check that it is well formed.

    Parameters
    ----------
    path : Path
        The registry file (``seeds/development_seeds.json``).

    Returns
    -------
    dict[str, int]
        Maps each seed id (``DEV-n``) to its master seed.

    Raises
    ------
    SeedRefusal
        If the file cannot be read, has another ``schema``, has an id that is
        not ``DEV-n``, repeats an id or a value, or holds a value that is not
        an ``int`` (a ``bool`` is not) in ``[0, 2**64)``.
    """
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SeedRefusal(
            f"seed registry {path} is unreadable ({type(exc).__name__})"
        ) from exc
    if (
        not isinstance(document, dict)
        or document.get("schema") != REGISTRY_SCHEMA
    ):
        raise SeedRefusal(
            f"seed registry {path} does not have schema '{REGISTRY_SCHEMA}'"
        )
    entries = document.get("seeds")
    if not isinstance(entries, list):
        raise SeedRefusal(f"seed registry {path} has no 'seeds' list")
    registry: dict[str, int] = {}
    owner: dict[int, str] = {}
    for entry in entries:
        seed_id = entry.get("id") if isinstance(entry, dict) else None
        value = entry.get("value") if isinstance(entry, dict) else None
        if not isinstance(seed_id, str) or not SEED_ID_PATTERN.fullmatch(
            seed_id
        ):
            raise SeedRefusal(
                "seed registry holds an id that is not of the form DEV-n"
            )
        if seed_id in registry:
            raise SeedRefusal(f"seed registry repeats the id {seed_id}")
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < SEED_LIMIT
        ):
            raise SeedRefusal(
                f"seed registry value of {seed_id} is not an integer in [0, "
                f"2**64)"
            )
        if value in owner:
            raise SeedRefusal(
                f"seed registry gives {seed_id} the same value as "
                f"{owner[value]}"
            )
        registry[seed_id] = value
        owner[value] = seed_id
    return registry


def _shown_id(seed_id: str) -> str:
    """Return ``seed_id`` if it is safe to echo, else ``"<value>"``.

    Only a short ``letters-digits`` token is echoed, so a raw integer seed
    passed as an id never appears in a refusal.
    """
    if re.fullmatch(r"[A-Za-z]{1,8}-[0-9]{1,4}", seed_id):
        return seed_id
    return "<value>"


def resolve_dev_seed(seed_id: str, registry: Mapping[str, int]) -> int:
    """Look up the master seed registered for a development id.

    Parameters
    ----------
    seed_id : str
        An id of the form ``DEV-n``.
    registry : Mapping[str, int]
        The output of ``load_registry``.

    Returns
    -------
    int
        The master seed.

    Raises
    ------
    SeedRefusal
        If ``seed_id`` is not of the form ``DEV-n`` or is not in the registry.
    """
    if not SEED_ID_PATTERN.fullmatch(seed_id):
        shown = _shown_id(seed_id)
        raise SeedRefusal(
            f"seed id {shown} is not of the form DEV-n; a raw integer seed is "
            f"never accepted "
            "(a confirmatory run takes its seed from the environment, never "
            "from an argument)"
        )
    if seed_id not in registry:
        raise SeedRefusal(
            f"seed id {seed_id} is not in the development registry"
        )
    return registry[seed_id]


def check_commitment(
    seed: int,
    salt_hex: str,
    ledger_path: Path,
    seed_id: str = "CONF-1",
) -> None:
    """Check a seed and salt against the commitment in the ledger.

    The ledger is a hash-chained, append-only log. Its chain is verified
    first, so a tampered ledger is refused. Then the latest ``commitment``
    entry whose ``data.seed_id`` equals ``seed_id`` is compared, in constant
    time (so timing reveals nothing), with ``make_commitment(seed,
    salt_hex)``.

    Parameters
    ----------
    seed : int
        The master seed to check.
    salt_hex : str
        The salt as a hexadecimal string.
    ledger_path : Path
        The ledger file (``LEDGER_PATH`` in production, a temporary file in
        tests).
    seed_id : str
        The commitment identifier in ``data.seed_id``.

    Raises
    ------
    SeedRefusal
        If the ledger is missing or its chain is broken, holds no commitment
        for ``seed_id``, or the digest differs.
    """
    try:
        from tools.ledger import verify_chain
        from tools.seal_confirmatory_seed import make_commitment
    except ImportError as exc:
        raise SeedRefusal(
            "the commitment tools (tools/ledger.py) are not importable; run "
            "from "
            "the repository root"
        ) from exc
    try:
        text = Path(ledger_path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SeedRefusal(
            f"ledger {ledger_path} is unreadable ({type(exc).__name__})"
        ) from exc
    lines = [line for line in text.splitlines() if line.strip()]
    errors = verify_chain(lines)
    if errors:
        raise SeedRefusal(
            f"ledger chain is broken ({len(errors)} error(s)); the commitment "
            "cannot be trusted"
        )
    committed = None
    for line in lines:
        entry = json.loads(line)
        data = entry.get("data")
        if (
            entry.get("type") == "commitment"
            and isinstance(data, dict)
            and data.get("seed_id") == seed_id
        ):
            committed = data.get("sha256")
    if not isinstance(committed, str):
        raise SeedRefusal(f"the ledger has no commitment entry for {seed_id}")
    if not hmac.compare_digest(
        committed.encode("utf-8"),
        make_commitment(seed, salt_hex).encode("utf-8"),
    ):
        raise SeedRefusal(
            f"the seed and salt do not match the ledger commitment for "
            f"{seed_id}"
        )


def confirmatory_seed(
    environ: Mapping[str, str],
    ledger_path: Path,
    seed_id: str = "CONF-1",
) -> int:
    """Read the confirmatory seed and salt from the environment and verify them.

    The id is checked first, before the environment is read: it must be of
    the form ``CONF-n`` (n >= 1, no leading zero). The pair is then checked
    against the latest ledger commitment for that id (``check_commitment``),
    never against another id's.

    Parameters
    ----------
    environ : Mapping[str, str]
        The environment, holding ``LPC_CONF_SEED`` and ``LPC_CONF_SALT``.
    ledger_path : Path
        The ledger file holding the commitment for ``seed_id``.
    seed_id : str
        The sealed id, ``CONF-n`` (default ``CONF-1``, the first sealed
        seed).

    Returns
    -------
    int
        The verified master seed.

    Raises
    ------
    SeedRefusal
        If the id is not ``CONF-n``, a variable is missing or malformed, or
        the commitment check fails.
    """
    if not SEALED_ID_PATTERN.fullmatch(seed_id):
        raise SeedRefusal(
            f"seed id {_shown_id(seed_id)} is not a sealed id of the form "
            "CONF-n; the confirmatory flag accepts only CONF-n"
        )
    missing = [
        name for name in (SEED_VARIABLE, SALT_VARIABLE) if not environ.get(name)
    ]
    if missing:
        raise SeedRefusal(
            "a confirmatory run needs the environment variables "
            f"{SEED_VARIABLE} and {SALT_VARIABLE}; missing: "
            f"{', '.join(missing)}"
        )
    seed_text, salt_hex = environ[SEED_VARIABLE], environ[SALT_VARIABLE]
    if not re.fullmatch(r"[0-9]+", seed_text) or int(seed_text) >= SEED_LIMIT:
        raise SeedRefusal(
            f"{SEED_VARIABLE} must be a decimal integer below 2**64"
        )
    if not re.fullmatch(r"[0-9a-f]+", salt_hex):
        raise SeedRefusal(
            f"{SALT_VARIABLE} must be a non-empty lowercase hexadecimal string"
        )
    seed = int(seed_text)
    check_commitment(seed, salt_hex, ledger_path, seed_id)
    return seed


def with_seed(config: StudyConfig, seed_id: str, seed: int) -> StudyConfig:
    """Return a copy of ``config`` with its seed id and master seed replaced.

    Parameters
    ----------
    config : StudyConfig
        The preset to copy.
    seed_id : str
        The seed id to record (``DEV-n`` or ``CONF-n``).
    seed : int
        The master seed.

    Returns
    -------
    StudyConfig
        The new configuration; ``config`` itself is unchanged.
    """
    return dataclasses.replace(config, seed_id=seed_id, seed=seed)
