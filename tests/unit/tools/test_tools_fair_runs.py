"""Test ``tools/fair_runs.py`` and ``tools/fair_results.py`` without a study."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

import fair_results as results  # noqa: E402
import fair_runs as runs  # noqa: E402

UNUSED = {"DEV-21", "DEV-22", *runs.SEEDS}


def make_stage(folder: Path, name: str, **options) -> runs.Stage:
    """Return a stage whose result is a file in a folder."""
    return runs.Stage(name, name, ("tool",), folder / name, 1, **options)


def test_smoke_touches_no_unused_seed(tmp_path) -> None:
    """A smoke run must not spend a seed of the real runs, or the GPU."""
    words = {
        w for s in runs.plan_stages(tmp_path, True, "cpu") for w in s.command
    }
    assert not words & UNUSED
    assert not words & {"gpu", "full"}


def test_full_set_uses_each_new_seed(tmp_path) -> None:
    """No stage uses a seed held out for RQ5 or the reserved launches."""
    stages = runs.plan_stages(tmp_path, False, "gpu")
    words = {word for stage in stages for word in stage.command}
    assert {w for w in words if w.startswith("DEV-")} == UNUSED
    assert "--reserved" not in words
    assert not any("confirm" in word.lower() for word in words)
    names = [stage.name for stage in stages]
    assert len(set(names)) == len(names)
    for k, stage in enumerate(stages):
        assert set(stage.needs) <= set(names[:k])


def test_finished_stages_are_kept_and_a_failure_is_local(tmp_path) -> None:
    """Only the stage that needs the failed one is left out."""
    stages = [
        make_stage(tmp_path, "old"),
        make_stage(tmp_path, "broken"),
        make_stage(tmp_path, "child", needs=("broken",)),
        make_stage(tmp_path, "free"),
    ]
    stages[0].result.touch()
    started = []

    def run(stage: runs.Stage, log: Path) -> int:
        started.append(stage.name)
        return int(stage.name == "broken")

    assert runs.run_all(stages, tmp_path, "abc", run) == 1
    assert started == ["broken", "free"]
    lines = (tmp_path / "stages.jsonl").read_text().splitlines()
    assert [json.loads(line)["exit_code"] for line in lines] == [1, 0]


def test_busy_gpu_stops_the_set(tmp_path) -> None:
    """Exit code 75 goes to the caller, and no later stage starts."""
    started = []

    def run(stage: runs.Stage, log: Path) -> int:
        started.append(stage.name)
        return runs.EXIT_BUSY

    stages = [make_stage(tmp_path, "a"), make_stage(tmp_path, "b")]
    assert runs.run_all(stages, tmp_path, "abc", run) == runs.EXIT_BUSY
    assert started == ["a"]


def test_half_written_names_are_renamed(tmp_path) -> None:
    """A system without its arrays starts again. A finished one stays."""
    for name in (
        "chua_DEV-0_names.npz",
        "chua_DEV-0.npz",
        "rossler_DEV-0_names.npz",
    ):
        (tmp_path / name).write_text(name)
    stage = runs.Stage(
        "n", "n", ("tools/name_causes.py",), tmp_path / "causes.json", 1
    )
    runs.set_aside(stage)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "chua_DEV-0.npz",
        "chua_DEV-0_names.npz",
        "rossler_DEV-0_names.npz.stopped-1",
    ]


@pytest.mark.parametrize(
    "code, finished", [(0, True), (1, False), (None, False)]
)
def test_a_preset_is_finished_with_exit_code_zero(
    tmp_path, code, finished
) -> None:
    """The record of a preset exists from its start."""
    stage = make_stage(tmp_path, "run.meta.json", preset=True)
    stage.result.write_text(json.dumps({"exit_code": code}))
    assert runs.is_finished(stage) is finished


def test_a_dead_preset_has_failed(tmp_path) -> None:
    """A record without an exit code, from a process that ended, gives 1."""
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    stage = make_stage(tmp_path, "run.meta.json", preset=True)
    stage.result.write_text(json.dumps({"exit_code": None, "pid": child.pid}))
    assert not runs.is_alive(child.pid) and runs.is_alive(os.getpid())
    assert runs.wait_for_preset(stage) == 1


def test_five_seeds_give_one_verdict() -> None:
    """Four of five pass. One failure makes it inconclusive, not a pass."""

    def cells(*words: str) -> list[dict]:
        return [{"verdict": word, "estimate": 1.0} for word in words]

    four = cells("pass", "pass", "pass", "pass", "inconclusive")
    mixed = cells("pass", "pass", "pass", "pass", "fail")
    table = {"lorenz63": mixed, "rossler": four, "chua": four}
    found = results.combine_claim("two_step_names", table)
    words = [cell["verdict"] for cell in found["by_system"].values()]
    assert words == ["inconclusive", "pass", "pass"]
    assert found["holds"]
    assert not results.combine_claim("never_worse", table)["holds"]


def test_missing_runs_are_named(tmp_path, capsys) -> None:
    """An empty folder gives a report that lists every part as missing."""
    rule = tmp_path / "no.json"
    assert results.main([str(tmp_path), "--rule", str(rule)]) == 0
    found = json.loads((tmp_path / "fair.json").read_text())
    assert set(found["missing"]) == {
        *("names", "names-wrong", "names-long", "names-wrong-long"),
        *("law", "study", "pendulum", "rule"),
    }
    assert "Missing" in capsys.readouterr().out


def test_a_background_run_is_followed_to_its_end(
    tmp_path, monkeypatch, capsys
) -> None:
    """The tool shows the log of the run and returns its exit code."""
    stage = make_stage(tmp_path, "run.meta.json", preset=True)
    record = {"exit_code": None, "pid": os.getpid()}
    stage.result.write_text(json.dumps(record))
    console = tmp_path / "console.log"
    console.write_text("first\n")

    def end_run(seconds: float) -> None:
        console.write_text("first\nsecond\n")
        stage.result.write_text(json.dumps(record | {"exit_code": 3}))

    monkeypatch.setattr(runs.time, "sleep", end_run)
    assert runs.wait_for_preset(stage) == 3
    assert capsys.readouterr().out == "first\nsecond\n"
