"""Manage the append-only, hash-chained governance ledger.

The study keeps a written record of every rule change and every decision of
the owner. See GOV.36 (ledger) in docs/agent/governance/LVL0-constitution.md.
The record is ``docs/agent/governance/ledger.jsonl``, with one JSON object
for each line. Each *entry* stores the SHA-256 hash of the previous line. A
*hash* is a short fingerprint of a text. A change of one character changes
the fingerprint. Thus an edit, a new order or a removal of an earlier entry
breaks the *chain*, and ``verify`` reports it. The tool only appends entries.

Nothing in ``lpcstudy/`` imports this module. A person or the session
start-up check runs it from the command line. People and scripts read its
output, so the output format shall stay exactly as it is.

Commands:

* ``append``: add a *transaction*, that is, an entry of one type in
  ``TYPES``.
* ``verify``: check the hash chain.
* ``status``: compare the current SHA-256 of each governed file with the
  hash at its latest adoption or amendment, and list the pending proposals.

Exit codes: 0 on success. ``verify`` gives 1 if the chain is broken.
``append`` gives 1 with a message if the chain is broken or a file is
missing.

The tool has no authority of its own. The project constitution, not this
code, sets who can append each transaction type. Adoption, authorization,
waiver, ruling, promotion, classification and commitment entries are acts
of the human owner.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

# Root folder of the repository.
ROOT = Path(__file__).resolve().parents[1]
# The ledger file.
LEDGER = ROOT / "docs" / "agent" / "governance" / "ledger.jsonl"
# Transaction types that ``append`` accepts.
TYPES = (
    "adoption",
    "authorization",
    "waiver",
    "ruling",
    "promotion",
    "classification",
    "commitment",
    "amendment",
    "proposal",
    "revocation",
    "note",
)
# Previous-line hash of entry 1: sixty-four zeros.
GENESIS = "0" * 64


def sha256_text(text: str) -> str:
    """Return the SHA-256 fingerprint of a string, as hexadecimal text.

    A hash function works on bytes, so the function first encodes the string
    as UTF-8.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 fingerprint of the bytes of a file, as hex text."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines() -> list[str]:
    """Return the lines of the ledger that are not empty, oldest first.

    If the ledger file is missing, the result is an empty list.
    """
    if not LEDGER.exists():
        return []
    return [
        ln
        for ln in LEDGER.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def verify_chain(lines: list[str]) -> list[str]:
    """Check that every entry points at the hash of the line before it.

    Entry 1 shall point at ``GENESIS``. Each later entry shall store the
    hash of the previous line. The ``seq`` field of each entry shall equal
    its position in the file. The check reports a line that is not valid
    JSON, and then continues with the next line.

    Parameters
    ----------
    lines : list[str]
        Ledger lines, oldest first.

    Returns
    -------
    list[str]
        One message for each broken link or malformed entry.
    """
    errors, previous = [], GENESIS
    for number, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"entry {number}: not valid JSON ({exc})")
            previous = sha256_text(line)
            continue
        if entry.get("prev_sha256") != previous:
            errors.append(
                f"entry {number}: prev_sha256 does not match entry {number - 1}"
            )
        if entry.get("seq") != number:
            errors.append(
                f"entry {number}: seq is {entry.get('seq')}, expected {number}"
            )
        previous = sha256_text(line)
    return errors


def append_entry(args: argparse.Namespace) -> None:
    """Append one transaction, but only if the existing chain is intact.

    The new entry stores the hash of the last line, the UTC time, the actor
    and the authority, and the hash of each governed file on the command
    line. An entry after a broken chain would hide the damage. Thus the
    function stops with an error message.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options of the ``append`` command.

    Raises
    ------
    SystemExit
        If the chain is broken, or if a file in ``--files`` is missing.
    json.JSONDecodeError
        If ``--data`` is not valid JSON.
    """
    lines = read_lines()
    errors = verify_chain(lines)
    if errors:
        sys.exit(
            "ledger chain is broken; refusing to append:\n  "
            + "\n  ".join(errors)
        )
    files = {}
    for name in args.files or []:
        path = (ROOT / name).resolve()
        if not path.is_file():
            sys.exit(f"governed file not found: {name}")
        files[name] = sha256_file(path)
    entry = {
        "seq": len(lines) + 1,
        "prev_sha256": sha256_text(lines[-1]) if lines else GENESIS,
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "type": args.type,
        "actor": args.actor,
        "role": args.role,
        "authority": args.authority,
        "summary": args.summary,
        "files": files,
        "data": json.loads(args.data) if args.data else {},
    }
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
        )
    print(f"appended entry {entry['seq']} ({args.type})")


def show_status() -> None:
    """Print one line for each governed file: unchanged, changed or proposed.

    A *governed file* is a file in an ``adoption``, ``amendment`` or
    ``proposal`` entry. For an adopted file, the function compares the
    current SHA-256 with the hash in its latest adoption or amendment. A
    difference means that the file changed after the last approval of the
    owner. A ``revocation`` entry that names a file stops its tracking.
    After that, the git history records its changes.

    Raises
    ------
    json.JSONDecodeError
        If a ledger line is not valid JSON.
    """
    latest: dict[str, tuple[int, str]] = {}
    proposed: dict[str, int] = {}
    for line in read_lines():
        entry = json.loads(line)
        for name, digest in entry.get("files", {}).items():
            if entry["type"] in ("adoption", "amendment"):
                latest[name] = (entry["seq"], digest)
            elif entry["type"] == "proposal":
                proposed[name] = entry["seq"]
            elif entry["type"] == "revocation":
                latest.pop(name, None)
                proposed.pop(name, None)
    for name in sorted(set(latest) | set(proposed)):
        path = ROOT / name
        current = sha256_file(path) if path.is_file() else "missing"
        if name in latest:
            seq, digest = latest[name]
            state = (
                "adopted, unchanged"
                if current == digest
                else "CHANGED since adoption"
            )
            print(f"{name}: {state} (entry {seq})")
        else:
            print(f"{name}: proposed (entry {proposed[name]}), NOT ADOPTED")


def main() -> None:
    """Parse the command line and run ``append``, ``verify`` or ``status``.

    ``verify`` exits with status 1 if the chain is broken, so a script can
    test the result.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("append", help="append a transaction")
    add.add_argument("--type", required=True, choices=TYPES)
    add.add_argument(
        "--actor", required=True, help="person or agent (with model id)"
    )
    add.add_argument("--role", required=True, help="e.g. human owner, agent")
    add.add_argument(
        "--authority", default="", help="provision or ruling relied on"
    )
    add.add_argument("--summary", required=True)
    add.add_argument(
        "--files",
        nargs="*",
        help="governed files to hash, relative to repo root",
    )
    add.add_argument(
        "--data", default="", help="JSON object with transaction details"
    )
    sub.add_parser("verify", help="check the hash chain")
    sub.add_parser(
        "status", help="report adoption state and drift of governed files"
    )
    args = parser.parse_args()
    if args.command == "append":
        append_entry(args)
    elif args.command == "verify":
        errors = verify_chain(read_lines())
        print("ledger chain intact" if not errors else "\n".join(errors))
        sys.exit(1 if errors else 0)
    else:
        show_status()


if __name__ == "__main__":
    main()
