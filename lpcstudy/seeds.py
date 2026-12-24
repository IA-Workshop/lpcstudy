"""Choose the master seed of a run, and refuse every seed that is not allowed.

Every random number in the study comes from a *master seed*: an integer
that makes a run repeatable. This module decides which master seed a run
can use. It implements the seed separation rule: development runs use only
registered development seeds, and the confirmatory seed is used only if it
matches its sealed commitment. See LPC.PC.7 (seed separation) in
docs/agent/governance/project-constitution.md.

* A *development* run names a registered seed by its ID (``DEV-0``,
  ``DEV-1``, ...). The IDs and their values are in
  ``seeds/development_seeds.json``. A raw integer is never accepted from the
  command line.
* A *confirmatory* run is a final test of the hypotheses. It names a sealed
  ID (``CONF-1``, ``CONF-2``, ...) and reads its seed and a secret *salt*
  from environment variables. The salt is a random hexadecimal string that
  goes into the hash together with the seed.
* The confirmatory seed is accepted only if its salted SHA-256 hash (a
  one-way fingerprint) agrees with the latest *commitment* for that ID in
  the governance ledger. The owner records the commitment before any data
  are seen. Thus the hash shows that the seed was fixed in advance, and it
  does not show the seed.

Every refusal is a ``SeedRefusal``. Its message names LPC.PC.7, and it never
contains a seed value or a salt value. ``__main__`` calls this module before
it runs anything else. Then ``with_seed`` writes the chosen seed into a
``StudyConfig`` from ``config``, and ``randomness.make_rng`` makes the random
streams from it.
"""

from __future__ import annotations

import dataclasses
import hmac
import json
import re
from collections.abc import Mapping
from pathlib import Path

from lpcstudy.config import StudyConfig

# Schema name that the registry file must have.
REGISTRY_SCHEMA = "lpcstudy.seed-registry/1"
# Root folder of the repository.
REPO_ROOT = Path(__file__).resolve().parents[1]
# Registry file of the development seeds.
REGISTRY_PATH = REPO_ROOT / "seeds" / "development_seeds.json"
# Governance ledger, which holds the commitments of the confirmatory seeds.
LEDGER_PATH = REPO_ROOT / "docs" / "agent" / "governance" / "ledger.jsonl"
# Upper limit (not included) of a seed. Seeds are unsigned 64-bit integers.
SEED_LIMIT = 2**64
# Form of a development seed ID: DEV-n, with n >= 0 and no leading zero.
SEED_ID_PATTERN = re.compile(r"DEV-(0|[1-9][0-9]*)")
# Form of a sealed seed ID: CONF-n, with n >= 1 and no leading zero.
SEALED_ID_PATTERN = re.compile(r"CONF-[1-9][0-9]*")
HELD_OUT_IDS = frozenset(f"DEV-{n}" for n in range(10, 15))
"""RQ5 held-out ids. Only RQ5 code, at its freeze tag, may read them."""
# Environment variable that holds the confirmatory seed.
SEED_VARIABLE = "LPC_CONF_SEED"
# Environment variable that holds the salt of the confirmatory seed.
SALT_VARIABLE = "LPC_CONF_SALT"


class SeedRefusal(Exception):
    """Signal a seed request that the seed separation rule forbids.

    The message starts with "(LPC.PC.7)". It never holds a seed value or a
    salt value, so it is safe to print.

    Parameters
    ----------
    reason : str
        Why the request is refused. It is also kept as ``self.reason``.
    """

    def __init__(self, reason: str) -> None:
        """Make the refusal with the message "(LPC.PC.7) <reason>"."""
        super().__init__(f"(LPC.PC.7) {reason}")
        self.reason = reason


def load_registry(path: Path) -> dict[str, int]:
    """Read the registry of development seeds and check its form.

    Parameters
    ----------
    path : Path
        The registry file (``seeds/development_seeds.json``).

    Returns
    -------
    dict[str, int]
        The master seed of each seed ID (``DEV-n``).

    Raises
    ------
    SeedRefusal
        If one of these conditions is true:

        * the file cannot be read, or it is not valid JSON;
        * the top level is not an object, or its ``schema`` is not
          ``REGISTRY_SCHEMA``;
        * ``seeds`` is not a list;
        * an entry is not an object, or its ``id`` is not of the form
          ``DEV-n``;
        * two entries have the same ID, or the same value;
        * a value is not an ``int`` in ``[0, 2**64)``. A ``bool`` is not
          accepted as an ``int``.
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
    """Return ``seed_id`` if it is safe to show, else ``"<value>"``.

    The ID is shown only if it is 1 to 8 letters, a hyphen, and 1 to 4
    digits. Thus a raw integer seed given as an ID never shows in a refusal.
    """
    if re.fullmatch(r"[A-Za-z]{1,8}-[0-9]{1,4}", seed_id):
        return seed_id
    return "<value>"


def resolve_dev_seed(seed_id: str, registry: Mapping[str, int]) -> int:
    """Return the registered master seed of a development seed ID.

    Parameters
    ----------
    seed_id : str
        An ID of the form ``DEV-n``.
    registry : Mapping[str, int]
        The output of ``load_registry``.

    Returns
    -------
    int
        The master seed.

    Raises
    ------
    SeedRefusal
        If ``seed_id`` is not of the form ``DEV-n``, or if it is not in the
        registry.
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
    """Make sure that a seed and a salt agree with the ledger commitment.

    The ledger is an append-only log. Each entry holds the hash of the entry
    before it (a hash chain). The function checks the chain first, so it
    refuses a changed ledger. Then it compares ``make_commitment(seed,
    salt_hex)`` with the latest ``commitment`` entry whose ``data.seed_id``
    is ``seed_id``. The comparison takes constant time, so the time does not
    show the digest.

    Parameters
    ----------
    seed : int
        The master seed to check.
    salt_hex : str
        The salt, as a hexadecimal string.
    ledger_path : Path
        The ledger file: ``LEDGER_PATH`` in a real run, a temporary file in
        the tests.
    seed_id : str
        The commitment ID in ``data.seed_id``.

    Raises
    ------
    SeedRefusal
        If the commitment tools cannot be imported, the ledger cannot be
        read, its chain is broken, it has no commitment for ``seed_id``, or
        the digest is different.
    """
    # Import here: the tools are not part of the package. They can be
    # imported only when the run starts from the repository root.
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
    """Read the confirmatory seed and salt from the environment, and check them.

    The function checks the ID first, before it reads the environment. The ID
    must be of the form ``CONF-n``, with n >= 1 and no leading zero. Then it
    checks the seed and the salt against the latest ledger commitment of that
    ID (``check_commitment``). It never uses the commitment of a different ID.

    Parameters
    ----------
    environ : Mapping[str, str]
        The environment, which holds ``LPC_CONF_SEED`` and ``LPC_CONF_SALT``.
    ledger_path : Path
        The ledger file that holds the commitment of ``seed_id``.
    seed_id : str
        The sealed ID ``CONF-n``. The default ``CONF-1`` is the first sealed
        seed.

    Returns
    -------
    int
        The master seed, after the check.

    Raises
    ------
    SeedRefusal
        If one of these conditions is true:

        * the ID is not of the form ``CONF-n``;
        * a variable is missing or empty;
        * the seed is not only decimal digits, or it is not below 2**64;
        * the salt is not only lowercase hexadecimal digits (or is empty);
        * the commitment check fails.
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
    """Return a copy of ``config`` with a new seed ID and master seed.

    Parameters
    ----------
    config : StudyConfig
        The preset to copy.
    seed_id : str
        The seed ID to record (``DEV-n`` or ``CONF-n``).
    seed : int
        The master seed.

    Returns
    -------
    StudyConfig
        The new configuration. The function does not change ``config``.
    """
    return dataclasses.replace(config, seed_id=seed_id, seed=seed)
