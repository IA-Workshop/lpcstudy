"""Test ``tools/lpc_contrib.py``, the tool of phase J experiments A, B and D.

Phase J asks which of the four local predictability conditions carry
information. Experiment A drops one condition at a time, B measures the
pairwise interactions, and D measures the value beyond simpler predictors.
See sections A, B and D of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md.

The tool must give exit 64, before it writes anything, for:

- a confirmatory request;
- a run that is not a development run;
- a held-out replication seed (DEV-5 to DEV-9) without ``--replication``;
- a run whose ``run.meta.json`` has a non-zero exit code.

The tests also cover two helpers: the leaf comparison, which checks
recomputed rows against the stored ones, and the JSON-safe copy (no NaN or
infinity in ``contrib.json``). References: hand-written fixtures.
Tolerance: none (exit codes, counts and exact values). The end-to-end run
on a smoke dump is in ``tests/integration/test_contribution_dump.py``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "lpc_contrib.py"
_SPEC = importlib.util.spec_from_file_location("lpc_contrib", TOOL)
assert _SPEC is not None and _SPEC.loader is not None
lpc_contrib = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lpc_contrib)


def fake_run(
    path: Path,
    seed_id: str,
    kind: str = "development",
    exit_code: int | None = 0,
) -> Path:
    """Write a run folder with a minimal ``results.json`` and meta file."""
    path.mkdir(parents=True)
    (path / "results.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "seed_id": seed_id,
                    "seed_kind": kind,
                    "complete": True,
                },
                "config": {
                    "seed": 1,
                    "bootstrap_resamples": 10,
                    "bootstrap_block": 5,
                },
                "systems": {"lorenz63": {}},
            }
        )
    )
    if exit_code is not None:
        (path / "run.meta.json").write_text(
            json.dumps({"exit_code": exit_code})
        )
    return path


def call(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), *argv],
        capture_output=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("seed_id", "kind", "exit_code"),
    [
        ("DEV-6", "development", 0),  # held out
        ("DEV-9", "development", 0),
        ("CONF-1", "confirmatory", 0),
        ("DEV-1", "confirmatory", 0),
        ("DEV-1", "development", 1),  # failed run
        ("DEV-1", "development", None),
    ],
)
def test_refusals_exit_64_and_write_nothing(
    tmp_path: Path, seed_id: str, kind: str, exit_code: int | None
) -> None:
    """Check exit 64 and no output folder for every refused run."""
    # Without a meta file the run passes the checks and is refused for its
    # missing dump: still 64 and nothing written.
    run = fake_run(tmp_path / "run", seed_id, kind, exit_code)
    done = call(str(run), "--out", str(tmp_path / "out"))
    assert done.returncode == 64, done.stderr
    assert not (tmp_path / "out").exists()


def test_confirmatory_word_is_refused_anywhere_in_the_arguments(
    tmp_path: Path,
) -> None:
    """Check that an argument with "confirmatory" in any case is refused."""
    run = fake_run(tmp_path / "run", "DEV-1")
    done = call(str(run), "--out", str(tmp_path / "Confirmatory-out"))
    assert done.returncode == 64
    assert b"confirmatory" in done.stderr
    assert not (tmp_path / "Confirmatory-out").exists()


def test_replication_flag_admits_a_held_out_seed_past_the_seed_check(
    tmp_path: Path,
) -> None:
    """Check that ``--replication`` lets a held-out seed pass the seed check.

    The run then fails on its missing dump, still with 64 and nothing
    written.
    """
    run = fake_run(tmp_path / "run", "DEV-7")
    assert (
        lpc_contrib.check_run(run, replication=True)["provenance"]["seed_id"]
        == "DEV-7"
    )
    with pytest.raises(lpc_contrib.Refusal):
        lpc_contrib.check_run(run, replication=False)
    done = call(str(run), "--out", str(tmp_path / "out"), "--replication")
    assert done.returncode == 64 and b"lorenz63.npz" in done.stderr


def test_compare_leaves_counts_equal_and_different_numbers() -> None:
    """Check that ``compare_leaves`` counts equal and different numbers.

    It compares only shared keys. Numbers are equal if they are bitwise
    equal or both NaN. Strings must be equal.
    """
    mine = {
        "a": 1.0,
        "b": [1.0, 2.0],
        "c": {"d": "x", "e": float("nan")},
        "only": 3.0,
    }
    theirs = {"a": 1.0, "b": [1.0, 2.5], "c": {"d": "x", "e": float("nan")}}
    same, diff, worst = lpc_contrib.compare_leaves(mine, theirs)
    assert (same, diff, worst) == (4, 1, 0.5)


def test_json_copy_has_no_non_finite_numbers() -> None:
    """Check that inf and NaN become ``null``, and NumPy scalars Python ones."""
    value = {
        "a": np.float64(np.inf),
        "b": [np.nan, 1.5],
        "c": np.int64(3),
        "d": np.bool_(True),
        "e": (1, 2),
        "f": np.array([0.5, np.inf]),
    }
    text = json.dumps(lpc_contrib.to_json(value), allow_nan=False)
    assert json.loads(text) == {
        "a": None,
        "b": [None, 1.5],
        "c": 3,
        "d": True,
        "e": [1, 2],
        "f": [0.5, None],
    }


# The --sealed mode, for the confirmatory round of phase J. Reference: the
# contract of the mode, and the pinned cache of the pre-registration
# (docs/study/preregistration_phase_j/lyapunov.json, its sha256 written below
# by hand). The tests use a synthetic seed and salt with a throwaway ledger
# only, as in tests/unit/test___main__.py. No sealed seed is read. The
# end-to-end sealed run on a relabelled smoke copy is in
# tests/integration/test_contribution_dump.py. Tolerance: none (exact).
PINNED = REPO / "docs" / "study" / "preregistration_phase_j" / "lyapunov.json"
PINNED_SHA = "852ce1f67cdcc55275f388c72817348b1b83e2146b4751c8c8aedc7a85453417"
FAKE_SEED = 123456789012345
FAKE_SALT = "0f" * 16


def sealed_run(
    path: Path, seed_id: str = "CONF-5", cache: bytes | None = None
) -> Path:
    """Write a sealed run folder with no seed value and a Lyapunov cache.

    The cache is the pinned one, or ``cache`` if it is given.
    """
    run = fake_run(path, seed_id, "confirmatory")
    results = json.loads((run / "results.json").read_text())
    results["config"]["seed"] = None
    (run / "results.json").write_text(json.dumps(results))
    (run / "cache").mkdir()
    (run / "cache" / "lyapunov.json").write_bytes(
        PINNED.read_bytes() if cache is None else cache
    )
    return run


def ledger_with(path: Path, seed: int, seed_id: str) -> Path:
    """Write a ledger of one entry, the commitment of ``seed`` for an id."""
    digest = hashlib.sha256(f"{seed}:{FAKE_SALT}".encode()).hexdigest()
    record = {
        "seq": 1,
        "prev_sha256": "0" * 64,
        "utc": "2026-01-01T00:00:00+00:00",
        "type": "commitment",
        "actor": "test",
        "role": "test",
        "authority": "",
        "summary": "synthetic",
        "files": {},
        "data": {"seed_id": seed_id, "sha256": digest},
    }
    path.write_text(json.dumps(record, sort_keys=True) + "\n")
    return path


def test_pinned_hash_is_the_pre_registered_file() -> None:
    """Check that the constant is the hash of the pinned file (copied above)."""
    assert lpc_contrib.PINNED_LYAPUNOV_SHA256 == PINNED_SHA
    assert hashlib.sha256(PINNED.read_bytes()).hexdigest() == PINNED_SHA


def test_sealed_mode_accepts_a_sealed_run_and_refuses_the_rest(
    tmp_path: Path,
) -> None:
    """Check that ``check_run(sealed=True)`` accepts only a correct sealed run.

    A sealed run with the pinned cache passes. A development run, a sealed
    run with a different cache or no cache, and a sealed id of the wrong
    form are refused. Without ``sealed``, a sealed run is still refused, so
    the development behavior is unchanged.
    """
    run = sealed_run(tmp_path / "ok")
    checked = lpc_contrib.check_run(run, False, sealed=True)
    assert checked["provenance"]["seed_id"] == "CONF-5"
    with pytest.raises(lpc_contrib.Refusal):
        lpc_contrib.check_run(run, False)
    dev = fake_run(tmp_path / "dev", "DEV-1")
    (dev / "cache").mkdir()
    (dev / "cache" / "lyapunov.json").write_bytes(PINNED.read_bytes())
    with pytest.raises(lpc_contrib.Refusal, match="not a sealed run"):
        lpc_contrib.check_run(dev, False, sealed=True)
    other = sealed_run(tmp_path / "other", cache=PINNED.read_bytes() + b"\n")
    with pytest.raises(lpc_contrib.Refusal, match="pinned"):
        lpc_contrib.check_run(other, False, sealed=True)
    none = sealed_run(tmp_path / "none")
    (none / "cache" / "lyapunov.json").unlink()
    with pytest.raises(lpc_contrib.Refusal, match="lyapunov.json"):
        lpc_contrib.check_run(none, False, sealed=True)
    bad_id = sealed_run(tmp_path / "bad", seed_id="CONF-x")
    with pytest.raises(lpc_contrib.Refusal, match="not a sealed run"):
        lpc_contrib.check_run(bad_id, False, sealed=True)


def test_master_seed_of_a_sealed_run_comes_from_the_verified_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check where the master seed of a run comes from.

    A development run uses ``config.seed``. A sealed run uses the synthetic
    seed, checked against the commitment for the id of the run in the
    throwaway ledger. The sealed run is refused without the variables, with
    a commitment for a different id only, or when the sealed
    ``results.json`` holds a seed value.
    """
    monkeypatch.delenv("LPC_CONF_SEED", raising=False)
    monkeypatch.delenv("LPC_CONF_SALT", raising=False)
    dev_run = fake_run(tmp_path / "dev", "DEV-1")
    dev = json.loads((dev_run / "results.json").read_text())
    assert lpc_contrib.master_seed(dev, sealed=False) == 1
    sealed = json.loads(
        (sealed_run(tmp_path / "s") / "results.json").read_text()
    )
    monkeypatch.setattr(
        lpc_contrib,
        "LEDGER_PATH",
        ledger_with(tmp_path / "l.jsonl", FAKE_SEED, "CONF-5"),
    )
    with pytest.raises(lpc_contrib.Refusal, match="LPC_CONF_SEED"):
        lpc_contrib.master_seed(sealed, sealed=True)
    monkeypatch.setenv("LPC_CONF_SEED", str(FAKE_SEED))
    monkeypatch.setenv("LPC_CONF_SALT", FAKE_SALT)
    assert lpc_contrib.master_seed(sealed, sealed=True) == FAKE_SEED
    monkeypatch.setattr(
        lpc_contrib,
        "LEDGER_PATH",
        ledger_with(tmp_path / "m.jsonl", FAKE_SEED, "CONF-6"),
    )
    with pytest.raises(lpc_contrib.Refusal) as err:
        lpc_contrib.master_seed(sealed, sealed=True)
    assert str(FAKE_SEED) not in str(err.value)
    leaked = {**sealed, "config": {**sealed["config"], "seed": 7}}
    with pytest.raises(lpc_contrib.Refusal, match="seed value"):
        lpc_contrib.master_seed(leaked, sealed=True)


def test_relabel_replaces_every_development_label() -> None:
    """Check that every string equal to the old label becomes the new one.

    The change is at any depth. Other strings stay, and the input does not
    change.
    """
    old = "DEVELOPMENT (CONF-5): exploratory, not a hypothesis test"
    new = lpc_contrib.SEALED_LABEL.format(seed_id="CONF-5")
    record = {
        "label": old,
        "systems": {"a": {"label": old, "x": [old, "y"]}},
        "n": 1,
    }
    out = lpc_contrib.relabel(record, old, new)
    assert out == {
        "label": new,
        "systems": {"a": {"label": new, "x": [new, "y"]}},
        "n": 1,
    }
    assert record["label"] == old
    assert new == (
        "PHASE J CONFIRMATORY (CONF-5): pre-registered analysis, UNPROMOTED"
    )


def test_sealed_flag_refusals_write_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that bad ``--sealed`` requests give 64 and write nothing.

    The bad requests are ``--sealed`` on a development run, with
    ``--replication``, or without the seed variables. With the synthetic
    seed and ledger, the seed check passes and the run stops at its missing
    dump, still with 64 and nothing written.
    """
    monkeypatch.delenv("LPC_CONF_SEED", raising=False)
    monkeypatch.delenv("LPC_CONF_SALT", raising=False)
    out = tmp_path / "out"
    dev = fake_run(tmp_path / "dev", "DEV-1")
    run = sealed_run(tmp_path / "run")
    for argv in (
        [str(dev), "--sealed"],
        [str(run), "--sealed", "--replication"],
        [str(run), "--sealed"],
    ):
        assert lpc_contrib.main([*argv, "--out", str(out)]) == 64
        assert not out.exists()
    err = capsys.readouterr().err
    assert "LPC_CONF_SEED" in err and str(FAKE_SEED) not in err
    monkeypatch.setattr(
        lpc_contrib,
        "LEDGER_PATH",
        ledger_with(tmp_path / "l.jsonl", FAKE_SEED, "CONF-5"),
    )
    monkeypatch.setenv("LPC_CONF_SEED", str(FAKE_SEED))
    monkeypatch.setenv("LPC_CONF_SALT", FAKE_SALT)
    assert lpc_contrib.main([str(run), "--sealed", "--out", str(out)]) == 64
    err = capsys.readouterr().err
    assert "lorenz63.npz" in err and str(FAKE_SEED) not in err
    assert not out.exists()
