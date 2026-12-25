"""Test the sealed mode of ``tools/error_law.py`` and its owner script.

No test reads or draws a sealed seed. The seeds, the salts and the ledgers are
synthetic, and the ledgers are under ``tmp_path``. The end-to-end run replaces
the systems, so it never computes the conditions of the two systems that are
kept for the sealed run. The references are digests from ``hashlib`` and
verdicts counted by hand. All checks are exact, so no tolerance applies.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "run_sealed_v4.sh"
SEED, SALT = 123456789012345, "0f" * 16
IDS = [f"CONF-{n}" for n in range(10, 15)]
# The systems of the confirmatory run in the draft of methods version 4.
SYSTEMS = ["lorenz63", "rossler", "chua"]
SYSTEMS += ["rossler_hyper", "lorenz63_r166", "rossler_z"]
SYSTEMS += ["hindmarsh_rose", "hyper_jha", "lorenz96_4"]
SYSTEMS += ["lorenz84", "thomas"]
HYPOTHESES = [f"G{k}" for k in range(1, 7)]

# Runs the tool with a synthetic ledger, a small size and one known system.
DRIVER = """
import sys
sys.path[:0] = [{tools!r}, {root!r}]
import error_law
from pathlib import Path
from lpcstudy import seeds
from lpcstudy.provenance import git, record
seeds.LEDGER_PATH = Path({ledger!r})
git.git_state = record.git_state = lambda root: ("a" * 40, {dirty}, None)
error_law.SEALED_SYSTEMS = ("rossler",)
error_law.PLANNED_SIZE = {{"states": 60, "draws": 4, "pairs": 2000}}
sys.exit(error_law.main(["--sealed", "CONF-10", "--out", {out!r}]))
"""


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch):
    """Return the tool as a module, without running it."""
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import error_law

    return error_law


def write_ledger(path: Path) -> None:
    """Write a ledger with one commitment, for CONF-10."""
    digest = hashlib.sha256(f"{SEED}:{SALT}".encode()).hexdigest()
    entry = {
        "seq": 1,
        "prev_sha256": "0" * 64,
        "utc": "2026-01-01T00:00:00+00:00",
        "actor": "test",
        "role": "test",
        "authority": "",
        "summary": "synthetic",
        "files": {},
        "type": "commitment",
        "data": {"seed_id": "CONF-10", "sha256": digest},
    }
    path.write_text(json.dumps(entry, sort_keys=True) + "\n")


def run_driver(
    tmp_path: Path, seed: int = SEED, dirty: bool = False
) -> subprocess.CompletedProcess:
    """Run the sealed mode on the synthetic seed in a new process."""
    ledger = tmp_path / "ledger.jsonl"
    write_ledger(ledger)
    code = DRIVER.format(
        tools=str(ROOT / "tools"),
        root=str(ROOT),
        ledger=str(ledger),
        dirty=dirty,
        out=str(tmp_path / "out"),
    )
    environment = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    environment |= {"LPC_CONF_SEED": str(seed), "LPC_CONF_SALT": SALT}
    return subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_sealed_run_records_commit_and_hides_seed(tmp_path) -> None:
    """The report names the commit; no text output holds the seed or salt."""
    done = run_driver(tmp_path)
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "out" / "law.json").read_text())
    assert report["kind"].startswith("sealed run")
    assert report["commit"] == "a" * 40
    assert [r["seed_id"] for r in report["results"]] == ["CONF-10"]
    texts = [done.stdout, done.stderr]
    texts += [
        p.read_bytes().decode("latin-1")
        for p in (tmp_path / "out").rglob("*")
        if p.is_file()
    ]
    assert not any(str(SEED) in t or SALT in t for t in texts)


@pytest.mark.parametrize(
    "change", [{"seed": SEED + 1}, {"dirty": True}, {"exists": True}]
)
def test_sealed_run_refuses_and_writes_nothing(tmp_path, change) -> None:
    """A wrong seed, a changed tree or an old output folder is refused."""
    if change.pop("exists", False):
        (tmp_path / "out").mkdir()
    done = run_driver(tmp_path, **change)
    assert done.returncode == 2, done.stderr
    assert "refused" in done.stdout
    assert not list(tmp_path.glob("out/*"))


def test_sealed_plan_is_fixed(tool) -> None:
    """The plan has eleven systems at full size, and no option changes it."""
    from lpcstudy.systems.catalog import UNSCREENED_SYSTEMS

    args = tool.parse_arguments(["--sealed", "CONF-14", "--out", "x"])
    assert args.systems == SYSTEMS
    assert tuple(SYSTEMS[9:]) == UNSCREENED_SYSTEMS
    assert (args.states, args.draws, args.pairs) == (1000, 200, 100_000)
    for extra in (["--states", "10"], ["--systems", "chua"], ["--repeat", "2"]):
        with pytest.raises(SystemExit):
            tool.parse_arguments(["--sealed", "CONF-10", "--out", "x", *extra])
    for other in ("CONF-9", "CONF-15", "DEV-0"):
        with pytest.raises(SystemExit):
            tool.parse_arguments(["--sealed", other, "--out", "x"])


def write_run(folder: Path, seed_id: str, verdict: str, commit: str) -> None:
    """Write a small report and array with one verdict everywhere."""
    folder.mkdir()
    cell = {"hypotheses": {name: {"verdict": verdict} for name in HYPOTHESES}}
    report = {
        "kind": "sealed run of methods version 4",
        "commit": commit,
        "device": "x",
        "jax": "x",
        "states": 1000,
        "draws": 200,
        "pairs": 100_000,
        "window": 30,
        "results": [
            {"system": s, "seed_id": seed_id, "horizons": {"30": cell}}
            for s in SYSTEMS
        ],
    }
    (folder / "law.json").write_text(json.dumps(report))
    np.savez(folder / f"chua_{seed_id}.npz", error=np.arange(3.0))


def test_combined_verdicts_and_missing_seed(tool, tmp_path) -> None:
    """Four passes decide a system; the fifth seed is listed as missing."""
    for seed_id in IDS[:3]:
        write_run(tmp_path / seed_id, seed_id, "pass", "a")
    assert tool.combine_sealed(tmp_path)["combined"]["thomas"]["G1"] == (
        "inconclusive"
    )
    write_run(tmp_path / IDS[3], IDS[3], "pass", "a")
    write_run(tmp_path / f"{IDS[3]}-regen", IDS[3], "pass", "a")
    changed = tmp_path / f"{IDS[3]}-regen" / f"chua_{IDS[3]}.npz"
    np.savez(changed, error=np.array([0.0, 1.0, 2.5]))
    report = tool.combine_sealed(tmp_path)
    assert set(report["combined"]) == set(SYSTEMS)
    assert set(report["combined"]["thomas"].values()) == {"pass"}
    assert report["missing"] == [IDS[4]]
    assert report["repeats"][IDS[3]]["differing"] == 1
    write_run(tmp_path / IDS[4], IDS[4], "fail", "a")
    report = tool.combine_sealed(tmp_path)
    assert set(report["combined"]["thomas"].values()) == {"inconclusive"}


def test_joint_verdict_needs_the_three_core_systems(tool) -> None:
    """All three must pass; one failure is enough for "not supported"."""
    words = {
        "lorenz63": {"G1": "pass", "G2": "pass", "G3": "pass"},
        "rossler": {"G1": "pass", "G2": "inconclusive", "G3": "inconclusive"},
        "chua": {"G1": "pass", "G2": "pass", "G3": "fail"},
        "thomas": {"G1": "fail", "G2": "fail", "G3": "pass"},
    }
    assert tool.judge_hypotheses(words) == {
        "G1": "supported",
        "G2": "inconclusive",
        "G3": "not supported",
    }


def test_mixed_commits_are_not_combined(tool, tmp_path) -> None:
    """Runs of two commits are two methods, so they are refused."""
    write_run(tmp_path / IDS[0], IDS[0], "pass", "a")
    write_run(tmp_path / IDS[1], IDS[1], "pass", "b")
    with pytest.raises(ValueError, match="differ in commit"):
        tool.combine_sealed(tmp_path)


@pytest.fixture
def stub_repository(tmp_path) -> Path:
    """Make a repository with the owner script and stubs for all else."""
    root = tmp_path / "stub"
    (root / "lpcstudy").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "lpcstudy" / "__init__.py").touch()
    (root / "lpcstudy" / "seeds.py").write_text(
        "LEDGER_PATH = None\n"
        "class SeedRefusal(Exception): pass\n"
        "def confirmatory_seed(env, ledger, name):\n"
        "    if env['LPC_CONF_SEED'] != name[5:]:\n"
        "        raise SeedRefusal('no match')\n"
    )
    (root / "tools" / "error_law.py").write_text(
        "import os, sys\n"
        "print(sys.argv[1:], os.environ.get('LPC_CONF_SEED'))\n"
        "sys.exit('CONF-12' in sys.argv)\n"
    )
    (root / "tools" / SCRIPT.name).write_text(SCRIPT.read_text())
    (root / ".gitignore").write_text("runs/\n__pycache__/\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    git += ["-c", "commit.gpgsign=false"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "stub"]):
        subprocess.run([*git, *command], cwd=root, check=True)
    return root


def run_script(root: Path, lines: list[str], *options: str):
    """Run the owner script in the stub repository."""
    environment = os.environ | {
        "LPC_PYTHON": sys.executable,
        "LPC_GPU_LOCK": str(root.parent / "gpu.lock"),
    }
    return subprocess.run(
        ["bash", f"tools/{SCRIPT.name}", *options],
        cwd=root,
        env=environment,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )


def test_owner_script_runs_each_seed_twice(stub_repository) -> None:
    """Ten runs start in order; a crashed run does not stop the next one."""
    root = stub_repository
    lines = [f"{name} {name[5:]} salt" for name in reversed(IDS)]
    assert "not tag" in run_script(root, lines).stderr
    subprocess.run(["git", "tag", "freeze-v4"], cwd=root, check=True)
    done = run_script(root, lines)
    assert done.returncode == 0, done.stderr
    log = root / "runs" / "confirmatory" / "v4-runs.log"
    # The stub runs take well under a second each.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if log.exists() and "session end" in log.read_text():
            break
        time.sleep(0.2)
    text = log.read_text()
    assert "session end: 10 runs, 2 steps with a nonzero exit" in text
    for name in IDS:
        for suffix in ("", "-regen"):
            out = f"runs/confirmatory/v4/{name}{suffix}"
            written = (root / f"{out}.log").read_text()
            assert f"'--sealed', '{name}', '--out', '{out}'" in written
            assert written.split()[-1] == name[5:]
    assert "['--combine', 'runs/confirmatory/v4'] None" in text
    assert "never overwritten" in run_script(root, lines).stderr


def test_owner_script_check_starts_nothing(stub_repository) -> None:
    """``--check`` accepts five matching pairs and refuses a wrong one."""
    root = stub_repository
    lines = [f"{name} {name[5:]} salt" for name in IDS]
    done = run_script(root, lines, "--check")
    assert done.returncode == 0, done.stderr
    assert "Nothing was started" in done.stdout
    lines[2] = "CONF-12 99 salt"
    assert run_script(root, lines, "--check").returncode == 64
    assert not (root / "runs").exists()
