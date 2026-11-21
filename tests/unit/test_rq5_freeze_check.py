"""Tests for ``tools/rq5_freeze_check.py`` (RQ5-16): P1 to P3 against real git.

Reference: a throwaway git repository whose state is set up with git itself, so
the tool's verdicts are checked against what git reports for known states.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "tools" / "rq5_freeze_check.py"
SPEC = importlib.util.spec_from_file_location("rq5_freeze_check", PATH)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    (tmp_path / "lpcstudy").mkdir()
    (tmp_path / "lpcstudy" / "a.py").write_text("x = 1\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "rq5_x.py").write_text("y = 1\n")
    frozen = tmp_path / tool.FROZEN_RELATIVE
    frozen.parent.mkdir(parents=True)
    (tmp_path / tool.DRAFT_RELATIVE).write_text("{}")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "code")
    code = git(tmp_path, "rev-parse", "HEAD")
    manifest = {"cells": [{"system": "lorenz63", "noise": 0.01, "size": 10000, "variant": ""}]}
    frozen.write_text(json.dumps(
        {"code_commit": code, "manifests": {s: manifest for s in tool.HELD_OUT}}
    ))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "freeze")
    return tmp_path


def test_p1_needs_the_tag_and_p2_sees_every_change(repo: Path) -> None:
    """No tag fails P1; with the tag P2 passes until a frozen path changes."""
    root = repo / "runs"
    assert not tool.check_p1(repo, root)["pass"]
    git(repo, "tag", tool.TAG)
    assert tool.check_p1(repo, root)["pass"]
    assert tool.check_p2(repo)["pass"]
    (repo / "lpcstudy" / "a.py").write_text("x = 2\n")
    assert tool.check_p2(repo)["detail"]["changed"] == ["lpcstudy/a.py"]
    git(repo, "checkout", "lpcstudy/a.py")
    (repo / "tools" / "rq5_new.py").write_text("z = 1\n")
    assert tool.check_p2(repo)["detail"]["changed"] == ["tools/rq5_new.py"]
    (repo / "tools" / "rq5_new.py").unlink()
    (repo / "tools" / "other.py").write_text("z = 1\n")
    assert tool.check_p2(repo)["pass"]


def test_p1_fails_for_output_older_than_the_tag(repo: Path) -> None:
    """A held-out file older than the tag commit fails P1."""
    root = repo / "runs"
    (root / "DEV-10").mkdir(parents=True)
    old = root / "DEV-10" / "f.txt"
    old.write_text("x")
    past = time.time() - 10_000
    import os
    os.utime(old, (past, past))
    git(repo, "tag", tool.TAG)
    result = tool.check_p1(repo, root)
    assert not result["pass"] and result["detail"]["outputs_before_tag"] == 1


def test_p3_flags_extra_cells_and_repeated_stages(repo: Path) -> None:
    """A cell outside the manifest and a stage started twice fail P3; five per-seed files pass.

    Reference: the stage log written by hand in the format of
    ``tools/rq5_heldout.py``. The old check counted ``*_analysis.json`` by file
    name and failed the five legitimate per-seed T5c files (R3); here those
    pass, and the repeat is read from the log.
    """
    root = repo / "runs"
    frozen = json.loads((repo / tool.FROZEN_RELATIVE).read_text())
    cell = root / "DEV-10" / "lorenz63" / "rho0.01_n10000"
    cell.mkdir(parents=True)
    (cell / "meta.json").write_text(json.dumps({"commit": ""}))
    for seed in tool.HELD_OUT:
        (root / seed).mkdir(exist_ok=True)
        (root / seed / "t5c_analysis.json").write_text("{}")
    assert tool.check_p3(repo, root, frozen)["pass"]
    log = root / "heldout" / "stages.jsonl"
    log.parent.mkdir()
    rows = [{"stage": "t5a", "event": "start"}, {"stage": "t5a", "event": "end"}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert tool.check_p3(repo, root, frozen)["pass"]
    log.write_text(log.read_text() + json.dumps({"stage": "t5a", "event": "start"}) + "\n")
    result = tool.check_p3(repo, root, frozen)
    assert not result["pass"] and any("t5a" in p for p in result["detail"]["problems"])
    log.unlink()
    extra = root / "DEV-10" / "chua" / "rho0.01_n10000"
    extra.mkdir(parents=True)
    (extra / "meta.json").write_text(json.dumps({"commit": ""}))
    assert not tool.check_p3(repo, root, frozen)["pass"]


def test_p1_needs_the_code_commit(repo: Path) -> None:
    """P1 fails when the frozen file in the tag has an empty ``code_commit``."""
    path = repo / tool.FROZEN_RELATIVE
    record = json.loads(path.read_text())
    record["code_commit"] = ""
    path.write_text(json.dumps(record))
    git(repo, "commit", "-qam", "empty code commit")
    git(repo, "tag", tool.TAG)
    result = tool.check_p1(repo, repo / "runs")
    assert not result["pass"] and "empty" in result["detail"]["code_commit_problem"]


def test_spec_file_equals_the_code_constants() -> None:
    """The committed frozen spec equals the spec rebuilt from the code.

    Reference: the file itself, generated once by ``--write``; this guards
    drift between code constants and the frozen record (a regression guard).
    """
    result = tool.check_spec()
    assert result["pass"], result


def _second_tag(repo: Path, change: str = "lpcstudy/rq5/guard.py") -> None:
    """Commit one change after tag 1, then the second frozen file, and tag it."""
    from lpcstudy.rq5 import guard

    git(repo, "tag", tool.TAG)
    target = repo / change
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("g = 2\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "fix")
    code = git(repo, "rev-parse", "HEAD")
    (repo / guard.FROZEN_2_RELATIVE).write_text(json.dumps({"code_commit": code}))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "freeze 2")
    git(repo, "tag", guard.FREEZE_TAG_2)


def test_p2_accepts_tag_two_for_allowed_files_only(repo: Path) -> None:
    """P2 compares with rq5-freeze-2 when it exists; the tags may differ only in allowed files.

    Reference: a throwaway git repository; verdicts are what ``git diff`` lists
    (AM-44). Report tools are excluded; a changed file outside the allowed list
    fails; a change after the second tag fails.
    """
    _second_tag(repo)
    result = tool.check_p2(repo)
    assert result["pass"] and result["detail"]["reference"] == "rq5-freeze-2"
    (repo / "tools" / "rq5_report_x.py").write_text("r = 1\n")
    assert tool.check_p2(repo)["pass"]
    (repo / "lpcstudy" / "rq5" / "guard.py").write_text("g = 3\n")
    assert tool.check_p2(repo)["detail"]["changed"] == ["lpcstudy/rq5/guard.py"]
    git(repo, "checkout", "lpcstudy/rq5/guard.py")


def test_p2_refuses_tags_differing_outside_the_allowed_files(repo: Path) -> None:
    """A second tag whose diff from the first touches a non-allowed file fails P2 (AM-44)."""
    _second_tag(repo, change="lpcstudy/a.py")
    result = tool.check_p2(repo)
    assert not result["pass"] and "allowed" in result["detail"]["error"]


def test_p3_accepts_one_authorized_t5f_restart(repo: Path) -> None:
    """An aborted t5f passes P3 only with the authorization file, and only one restart is allowed.

    Reference: stage logs written by hand in the tool's format (AM-44 rule:
    one authorized restart, a second failure closes the stage).
    """
    root = repo / "runs"
    frozen = json.loads((repo / tool.FROZEN_RELATIVE).read_text())
    log = root / "heldout" / "stages.jsonl"
    log.parent.mkdir(parents=True)

    def write(*events: str) -> None:
        log.write_text("".join(json.dumps({"stage": "t5f", "event": e}) + "\n" for e in events))

    write("start", "error")
    assert not tool.check_p3(repo, root, frozen)["pass"]
    auth = root / "heldout" / "restart-authorization-t5f.json"
    auth.write_text(json.dumps({"stage": "t5f", "restarts": 1, "ledger_note": "after seq 72"}))
    assert tool.check_p3(repo, root, frozen)["pass"]
    write("start", "error", "start", "end")
    assert tool.check_p3(repo, root, frozen)["pass"]
    write("start", "error", "start", "error")
    assert not tool.check_p3(repo, root, frozen)["pass"]
    write("start", "error", "start", "error", "start")
    assert any("3 times" in p for p in tool.check_p3(repo, root, frozen)["detail"]["problems"])
    auth.write_text(json.dumps({"stage": "t5f", "restarts": 2, "ledger_note": "x"}))
    write("start", "error")
    assert not tool.check_p3(repo, root, frozen)["pass"]
