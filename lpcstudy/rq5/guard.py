"""Seed refusal for RQ5 code (development seeds only, LPC.PC.7, AM-1).

Every RQ5 entry point takes its seed through ``resolve_seed``. It refuses a
sealed ``CONF-n`` id, any argument that names the confirmatory path, and the
phase J replication seeds DEV-5 to DEV-9, which RQ5 never reads. The held-out
ids DEV-10 to DEV-14 are refused until the freeze holds (AM-2 P1 and P2): the
tag exists, its commit holds the frozen spec, and no file of ``CODE_PATHS``
differs from it. Anything else
goes to ``lpcstudy.seeds.resolve_dev_seed``, which accepts only ids in the
development registry. Refusal messages never contain a seed value.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

from lpcstudy import seeds

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_RELATIVE = "docs/agent/notes/rq5/rq5-frozen.json"
DRAFT_RELATIVE = "docs/agent/notes/rq5/rq5-10-ngrc-frozen-draft.json"
FROZEN_FILE = REPO_ROOT / FROZEN_RELATIVE
FREEZE_TAG = "rq5-freeze"
CODE_PATHS = ("lpcstudy", ":(glob)tools/rq5_*", FROZEN_RELATIVE, DRAFT_RELATIVE)
"""Paths that must equal the tag at every held-out run and analysis (AM-2 P2)."""
FROZEN_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(10, 15))
"""Held-out ids, readable only after the joint freeze (AM-2)."""

REFUSED_DEV_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(5, 10))
"""Phase J replication seeds, consumed by that study (AM-1)."""

REFUSED_ARGUMENT = "confirmatory"
EXIT_REFUSED = 64
"""Exit code of a refusal, as in ``tools/lpc_contrib.py``."""


class RQ5Refusal(seeds.SeedRefusal):
    """A seed or argument request that RQ5 code refuses."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False
    )


def changed_paths(repo: Path = REPO_ROOT, tag: str | None = None) -> list[str]:
    """Return the files of ``CODE_PATHS`` that differ from the tag (P2).

    Lists tracked files that differ from the tag commit (working tree and
    index) and untracked files that are not ignored.

    Raises
    ------
    RuntimeError
        If git cannot compare with the tag.
    """
    tag = tag or FREEZE_TAG
    diff = _git(repo, "diff", "--name-only", tag, "--", *CODE_PATHS)
    if diff.returncode != 0:
        raise RuntimeError(f"git diff against {tag} failed")
    new = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    return [n for n in (diff.stdout + new.stdout).splitlines() if n]


def code_commit_problem(repo: Path, tag_commit: str) -> str:
    """Check the ``code_commit`` field of the frozen spec at the tag (AM-43).

    The field names the commit whose code the spec was built from. It must be
    filled in, be an ancestor of the tag commit, and the tag must add no
    change to the code paths beyond it. A file cannot name its own commit, so
    the field is the code commit the spec file was committed on top of.
    """
    shown = _git(repo, "show", f"{tag_commit}:{FROZEN_RELATIVE}")
    try:
        named = str(json.loads(shown.stdout).get("code_commit", ""))
    except (json.JSONDecodeError, AttributeError):
        return "the frozen spec at the tag is not valid JSON"
    if not named:
        return "code_commit of the frozen spec is empty"
    if _git(repo, "merge-base", "--is-ancestor", named, tag_commit).returncode != 0:
        return "code_commit is not an ancestor of the tag"
    code = [p for p in CODE_PATHS if p != FROZEN_RELATIVE]
    if _git(repo, "diff", "--quiet", named, tag_commit, "--", *code).returncode != 0:
        return "the tag changes code after code_commit"
    return ""


def freeze_problem(repo: Path = REPO_ROOT) -> str:
    """Return why the freeze does not hold, or an empty string if it does.

    The freeze holds (AM-2 P1 and P2) if the frozen file exists in the working
    tree and in the tag commit, the tag resolves, and no file of
    ``CODE_PATHS`` differs from the tag.
    """
    if not (repo / FROZEN_RELATIVE).is_file():
        return "the frozen spec file is missing"
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG}^{{commit}}")
    if tag.returncode != 0:
        return f"the {FREEZE_TAG} tag does not exist"
    commit = tag.stdout.strip()
    if _git(repo, "cat-file", "-e", f"{commit}:{FROZEN_RELATIVE}").returncode != 0:
        return "the tag commit does not hold the frozen spec file"
    commit_problem = code_commit_problem(repo, commit)
    if commit_problem:
        return commit_problem
    try:
        changed = changed_paths(repo)
    except RuntimeError as err:
        return str(err)
    if changed:
        return f"code or frozen spec differs from the tag: {changed[:5]}"
    return ""


def freeze_exists(repo: Path | None = None) -> bool:
    """Return whether the freeze holds (see ``freeze_problem``)."""
    return not freeze_problem(repo or REPO_ROOT)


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
    if seed_id in FROZEN_IDS and not freeze_exists():
        raise RQ5Refusal(f"{seed_id} is held out: {freeze_problem()}")
    if registry is None:
        registry = seeds.load_registry(seeds.REGISTRY_PATH)
    return seeds.resolve_dev_seed(seed_id, registry)
