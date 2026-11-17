"""Tests of ``lpcstudy/rq5/guard.py``, the RQ5 seed refusal (LPC.PC.7, AM-1).

Reference: the refusal rules written in the RQ5-01 row of the master plan and
AM-1, applied by hand: CONF ids, any argument naming the sealed path and
DEV-5 to DEV-9 are refused; registered development ids resolve to the value in
``seeds/development_seeds.json``, read here with ``json.load``. The refusal
text must not hold a seed value. Tolerance: none (exceptions and exact ints).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lpcstudy.rq5 import guard
from lpcstudy.rq5.guard import RQ5Refusal, resolve_seed
from lpcstudy.seeds import REGISTRY_PATH, SeedRefusal

FLAG = "--" + "confirm" + "atory"


def registry_values() -> dict[str, int]:
    """Read the registry file directly."""
    entries = json.loads(REGISTRY_PATH.read_text())["seeds"]
    return {e["id"]: e["value"] for e in entries}


@pytest.mark.parametrize("seed_id", ["DEV-1", "DEV-2"])
def test_eligible_ids_resolve_to_registry_value(seed_id: str) -> None:
    """An eligible id returns the registered master seed, exactly."""
    assert resolve_seed(seed_id) == registry_values()[seed_id]


@pytest.mark.parametrize("n", [10, 11, 12, 13, 14])
def test_held_out_ids_need_the_freeze(n: int, monkeypatch) -> None:
    """DEV-10 to DEV-14 are refused while the freeze fails and resolve once it holds (AM-2 P1, P2).

    Reference: the registry file read with ``json.load``; the freeze state is
    set by patching ``freeze_problem`` (its own logic is tested on a real git
    repository below). No tolerance: exact ints and exceptions.
    """
    seed_id = f"DEV-{n}"
    monkeypatch.setattr(guard, "freeze_exists", lambda repo=None: False)
    monkeypatch.setattr(guard, "freeze_problem", lambda repo=None: "tree differs")
    with pytest.raises(RQ5Refusal, match="tree differs"):
        resolve_seed(seed_id)
    monkeypatch.setattr(guard, "freeze_exists", lambda repo=None: True)
    assert resolve_seed(seed_id) == registry_values()[seed_id]


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def frozen_repo(tmp_path: Path) -> Path:
    """A repository with code, a frozen file naming its code commit, and the tag."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "lpcstudy").mkdir()
    (tmp_path / "lpcstudy" / "a.py").write_text("x = 1\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "rq5_x.py").write_text("y = 1\n")
    frozen = tmp_path / guard.FROZEN_RELATIVE
    frozen.parent.mkdir(parents=True)
    (tmp_path / guard.DRAFT_RELATIVE).write_text("{}")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "code")
    code = _git(tmp_path, "rev-parse", "HEAD")
    frozen.write_text(json.dumps({"code_commit": code}))
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "spec")
    _git(tmp_path, "tag", guard.FREEZE_TAG)
    return tmp_path


def test_freeze_holds_for_the_tagged_tree(frozen_repo: Path) -> None:
    """A clean tree at the tag passes; reference: git's own state of the fixture."""
    assert guard.freeze_problem(frozen_repo) == ""
    assert guard.freeze_exists(frozen_repo)


def test_freeze_p2_sees_every_changed_or_new_path(frozen_repo: Path) -> None:
    """P2: an edited code file, a new rq5 tool, an edited frozen file or structure draft fails.

    Reference: the fixture is changed with plain file writes and the verdict
    must name the change; an unrelated tool file does not count.
    """
    (frozen_repo / "tools" / "other.py").write_text("z = 1\n")
    assert guard.freeze_problem(frozen_repo) == ""
    (frozen_repo / "lpcstudy" / "a.py").write_text("x = 2\n")
    assert "lpcstudy/a.py" in guard.freeze_problem(frozen_repo)
    _git(frozen_repo, "checkout", "lpcstudy/a.py")
    (frozen_repo / "tools" / "rq5_new.py").write_text("z = 1\n")
    assert "rq5_new.py" in guard.freeze_problem(frozen_repo)
    (frozen_repo / "tools" / "rq5_new.py").unlink()
    (frozen_repo / guard.DRAFT_RELATIVE).write_text('{"a": 1}')
    assert guard.DRAFT_RELATIVE in guard.freeze_problem(frozen_repo)


def test_freeze_needs_tag_file_and_code_commit(tmp_path: Path, frozen_repo: Path) -> None:
    """No tag, no frozen file in the tag, an empty or unrelated code_commit each fail."""
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "missing" in guard.freeze_problem(empty)
    _git(frozen_repo, "tag", "-d", guard.FREEZE_TAG)
    assert "tag does not exist" in guard.freeze_problem(frozen_repo)
    frozen = frozen_repo / guard.FROZEN_RELATIVE
    frozen.write_text(json.dumps({"code_commit": ""}))
    _git(frozen_repo, "commit", "-qam", "empty commit field")
    _git(frozen_repo, "tag", guard.FREEZE_TAG)
    assert "empty" in guard.freeze_problem(frozen_repo)
    _git(frozen_repo, "tag", "-d", guard.FREEZE_TAG)
    frozen.write_text(json.dumps({"code_commit": "0" * 40}))
    _git(frozen_repo, "commit", "-qam", "bad commit")
    _git(frozen_repo, "tag", guard.FREEZE_TAG)
    assert "ancestor" in guard.freeze_problem(frozen_repo)


def test_freeze_refuses_code_changed_after_code_commit(frozen_repo: Path) -> None:
    """A tag whose tree holds code newer than ``code_commit`` fails."""
    (frozen_repo / "lpcstudy" / "a.py").write_text("x = 3\n")
    _git(frozen_repo, "commit", "-qam", "later code")
    _git(frozen_repo, "tag", "-f", guard.FREEZE_TAG)
    assert "after code_commit" in guard.freeze_problem(frozen_repo)


@pytest.mark.parametrize("seed_id", ["CONF-1", "CONF-2", "CONF-17"])
def test_sealed_ids_are_refused(seed_id: str) -> None:
    """Every CONF-n id is refused before the registry is read."""
    with pytest.raises(RQ5Refusal):
        resolve_seed(seed_id, registry={})


@pytest.mark.parametrize("n", [5, 6, 7, 8, 9])
def test_phase_j_seeds_are_refused(n: int) -> None:
    """DEV-5 to DEV-9 are refused although they are registered."""
    assert f"DEV-{n}" in registry_values()
    with pytest.raises(RQ5Refusal):
        resolve_seed(f"DEV-{n}")


@pytest.mark.parametrize(
    "arguments",
    [[FLAG], ["--seed-id", "DEV-1", FLAG.upper()], ["x" + FLAG[2:]]],
)
def test_sealed_path_argument_is_refused(arguments: list[str]) -> None:
    """An argument naming the sealed path is refused, whatever the id."""
    with pytest.raises(RQ5Refusal):
        resolve_seed("DEV-1", arguments)


@pytest.mark.parametrize("seed_id", ["DEV-99", "dev-1", "DEV-01", "12345", ""])
def test_unregistered_or_malformed_ids_are_refused(seed_id: str) -> None:
    """Unregistered or malformed ids raise a seed refusal."""
    with pytest.raises(SeedRefusal):
        resolve_seed(seed_id)


def test_refusal_never_shows_a_seed_value() -> None:
    """A raw integer passed as an id is not echoed in the message."""
    value = str(registry_values()["DEV-1"])
    with pytest.raises(SeedRefusal) as caught:
        resolve_seed(value)
    assert value not in str(caught.value)
