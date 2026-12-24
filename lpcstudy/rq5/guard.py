"""Refuse the seeds that the RQ5 experiments must not read.

RQ5 is the fifth research question of the Central Fair protocol, "Central
Fair Experiments.pdf". RQ5 code reads development seeds only. Every RQ5
entry point gets its master seed from ``resolve_seed``. That function
refuses these requests:

* a sealed ``CONF-n`` id;
* a command-line argument that contains "confirmatory";
* the phase J replication seeds DEV-5 to DEV-9, which RQ5 never reads;
* the held-out seeds DEV-10 to DEV-14, until the freeze holds.

The *freeze* is the fixed state of the RQ5 code and specification before
any held-out run. It holds when the tag ``rq5-freeze`` exists, its commit
holds the frozen specification file, and no file of ``CODE_PATHS`` differs
from the tag. ``freeze_problem`` lists the full conditions. See AM-2 (joint
freeze) in docs/agent/notes/rq5/plan-master.md.

``lpcstudy.seeds.resolve_dev_seed`` resolves all other ids. It accepts only
ids in the development registry. A refusal message never contains a seed
value.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

from lpcstudy import seeds

REPO_ROOT = Path(__file__).resolve().parents[2]
"""Root directory of the repository."""
FROZEN_RELATIVE = "docs/agent/notes/rq5/rq5-frozen.json"
"""Path of the frozen specification file, relative to the repository root."""
DRAFT_RELATIVE = "docs/agent/notes/rq5/rq5-10-ngrc-frozen-draft.json"
"""Path of the frozen draft of the NGRC structures, relative to the root.

NGRC is the next-generation reservoir computer, the benchmark forecaster.
"""
FROZEN_FILE = REPO_ROOT / FROZEN_RELATIVE
"""Absolute path of the frozen specification file."""
FROZEN_2_RELATIVE = "docs/agent/notes/rq5/rq5-frozen-2.json"
"""Path of the second frozen specification file, relative to the root."""
FREEZE_TAG = "rq5-freeze"
"""Git tag of the first freeze."""
FREEZE_TAG_2 = "rq5-freeze-2"
"""Git tag of the second freeze, the code reference for new work only.

The stages that finished before the second freeze keep ``rq5-freeze`` as
their reference. See AM-44 (second code reference) in
docs/agent/notes/rq5/plan-master.md.
"""
CODE_PATHS = (
    "lpcstudy", ":(glob)tools/rq5_*", FROZEN_RELATIVE, DRAFT_RELATIVE,
    FROZEN_2_RELATIVE,
)
"""Git paths that must equal the tag at every held-out run and analysis."""
REPORT_TOOLS = ":(exclude,glob)tools/rq5_report_*"
"""Git pathspec that excludes the two report tools.

The report tools are not analysis code. The comparison with the second tag
leaves them out. See D17 (report tools added after the tag) in
docs/agent/notes/rq5/report.md.
"""
ALLOWED_2: frozenset[str] = frozenset({
    "lpcstudy/rq5/diagnosis.py", "lpcstudy/rq5/guard.py",
    "tools/rq5_freeze_check.py", "tools/rq5_heldout.py", FROZEN_2_RELATIVE,
})
"""The only files of ``CODE_PATHS`` that can differ between the two tags."""
FROZEN_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(10, 15))
"""Held-out seed ids. RQ5 code can read them only when the freeze holds."""

REFUSED_DEV_IDS: frozenset[str] = frozenset(f"DEV-{n}" for n in range(5, 10))
"""Phase J replication seed ids. Phase J used them, so RQ5 never reads them."""

REFUSED_ARGUMENT = "confirmatory"
"""Text that makes ``refuse_arguments`` refuse an argument (any case)."""
EXIT_REFUSED = 64
"""Exit code of a refusal, as in ``tools/lpc_contrib.py``."""


class RQ5Refusal(seeds.SeedRefusal):
    """Signal a seed or argument request that RQ5 code refuses."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    """Run one git command in ``repo`` and return its result, unchecked."""
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False
    )


def changed_paths(repo: Path = REPO_ROOT, tag: str | None = None) -> list[str]:
    """Return the files of ``CODE_PATHS`` that differ from a tag.

    The list has the tracked files that differ from the tag commit, in the
    working tree or the index. It also has the untracked files that git
    does not ignore. The default tag is ``FREEZE_TAG``. For
    ``FREEZE_TAG_2``, the comparison leaves out the report tools.

    Raises
    ------
    RuntimeError
        If git cannot compare with the tag.
    """
    tag = tag or FREEZE_TAG
    paths = CODE_PATHS + ((REPORT_TOOLS,) if tag == FREEZE_TAG_2 else ())
    diff = _git(repo, "diff", "--name-only", tag, "--", *paths)
    if diff.returncode != 0:
        raise RuntimeError(f"git diff against {tag} failed")
    new = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *paths)
    return [n for n in (diff.stdout + new.stdout).splitlines() if n]


def code_commit_problem(
    repo: Path, tag_commit: str, frozen_relative: str = FROZEN_RELATIVE
) -> str:
    """Return why ``code_commit`` of a frozen file at a tag is wrong, or "".

    The field ``code_commit`` names the commit of the code that the frozen
    file comes from. A file cannot name its own commit. Thus the field names
    the code commit that is the parent of the commit of the file. The field
    is correct if and only if all of these conditions are true:

    * The frozen file at ``tag_commit`` is valid JSON.
    * The field is not empty.
    * The named commit is an ancestor of ``tag_commit``.
    * The code paths do not change from the named commit to ``tag_commit``.
      The code paths are ``CODE_PATHS`` without the two frozen files. For
      the second frozen file, the report tools are also left out.

    Returns
    -------
    str
        The first problem found, or an empty string.
    """
    shown = _git(repo, "show", f"{tag_commit}:{frozen_relative}")
    try:
        named = str(json.loads(shown.stdout).get("code_commit", ""))
    except (json.JSONDecodeError, AttributeError):
        return "the frozen spec at the tag is not valid JSON"
    if not named:
        return "code_commit of the frozen spec is empty"
    if _git(repo, "merge-base", "--is-ancestor", named, tag_commit).returncode != 0:
        return "code_commit is not an ancestor of the tag"
    code = [p for p in CODE_PATHS if p not in (FROZEN_RELATIVE, FROZEN_2_RELATIVE)]
    if frozen_relative == FROZEN_2_RELATIVE:
        code.append(REPORT_TOOLS)
    if _git(repo, "diff", "--quiet", named, tag_commit, "--", *code).returncode != 0:
        return "the tag changes code after code_commit"
    return ""


def tag_2_problem(repo: Path = REPO_ROOT) -> str:
    """Return why the tag ``rq5-freeze-2`` is not acceptable, or "".

    The tag is acceptable if and only if all of these conditions are true:

    * ``rq5-frozen-2.json`` exists in the working tree.
    * The tag resolves to a commit, and that commit holds the file.
    * ``code_commit_problem`` finds no problem in the file at that commit.
    * ``git diff rq5-freeze rq5-freeze-2`` over ``CODE_PATHS``, with the
      report tools left out, succeeds and lists only files of
      ``ALLOWED_2``.

    Returns
    -------
    str
        The first problem found, or an empty string.
    """
    if not (repo / FROZEN_2_RELATIVE).is_file():
        return "the second frozen file is missing"
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG_2}^{{commit}}")
    if tag.returncode != 0:
        return f"the {FREEZE_TAG_2} tag does not exist"
    commit = tag.stdout.strip()
    if _git(repo, "cat-file", "-e", f"{commit}:{FROZEN_2_RELATIVE}").returncode != 0:
        return "the second tag commit does not hold the second frozen file"
    problem = code_commit_problem(repo, commit, FROZEN_2_RELATIVE)
    if problem:
        return f"second tag: {problem}"
    diff = _git(
        repo, "diff", "--name-only", FREEZE_TAG, FREEZE_TAG_2, "--",
        *CODE_PATHS, REPORT_TOOLS,
    )
    if diff.returncode != 0:
        return "git diff between the two tags failed"
    extra = sorted(set(diff.stdout.split()) - ALLOWED_2)
    if extra:
        return f"the tags differ outside the allowed files: {extra[:5]}"
    return ""


def freeze_problem(repo: Path = REPO_ROOT) -> str:
    """Return why the freeze does not hold, or an empty string if it holds.

    The freeze holds if and only if all of these conditions are true:

    * The frozen file exists in the working tree.
    * The tag ``rq5-freeze`` resolves to a commit, and that commit holds
      the frozen file.
    * ``code_commit_problem`` finds no problem in the file at that commit.
    * If the tag ``rq5-freeze-2`` exists, ``tag_2_problem`` finds no
      problem. Then ``rq5-freeze-2`` is the reference tag. If not, the
      reference tag is ``rq5-freeze``.
    * No file of ``CODE_PATHS`` differs from the reference tag, and git can
      make the comparison.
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
    reference = FREEZE_TAG
    if _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG_2}").returncode == 0:
        problem = tag_2_problem(repo)
        if problem:
            return problem
        reference = FREEZE_TAG_2
    try:
        changed = changed_paths(repo, reference)
    except RuntimeError as err:
        return str(err)
    if changed:
        return f"code or frozen spec differs from {reference}: {changed[:5]}"
    return ""


def freeze_exists(repo: Path | None = None) -> bool:
    """Return True if and only if the freeze holds (see ``freeze_problem``).

    The default ``repo`` is ``REPO_ROOT``.
    """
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
        If an argument contains ``confirmatory``, in any case.
    """
    if any(REFUSED_ARGUMENT in str(item).lower() for item in arguments):
        raise RQ5Refusal("the confirmatory path is not available to RQ5 code")


def resolve_seed(
    seed_id: str,
    arguments: Iterable[str] = (),
    registry: Mapping[str, int] | None = None,
) -> int:
    """Return the master seed of a development id that RQ5 can read.

    Parameters
    ----------
    seed_id : str
        An id of the form ``DEV-n``.
    arguments : iterable of str, optional
        The raw command-line arguments, checked by ``refuse_arguments``.
    registry : mapping, optional
        Maps each id to its master seed. The default is the registry file.

    Returns
    -------
    int
        The master seed.

    Raises
    ------
    RQ5Refusal
        For a sealed ``CONF-n`` id, an argument that contains
        "confirmatory", an id from DEV-5 to DEV-9, or an id from DEV-10 to
        DEV-14 when the freeze does not hold.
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
