"""Test the command line of ``python -m lpcstudy``.

The command line is the entry point of the study. The *seed guard* acts
there: the rule that only development seeds run, and that the sealed
confirmatory seed is never drawn or read outside a sealed run (LPC.PC.7 in
docs/agent/governance/). The command line must refuse a raw integer seed, a
mistyped flag, or a confirmatory request on uncommitted code before it
computes or writes anything.

Every check is exact (exit codes, strings). The tests never run the study.
They test only refusals, seed resolution and runs with a fake study. They
never use the confirmatory seed. The *sealed flag* is the command-line flag
that requests a confirmatory run. The tests give it only synthetic seeds and
a throwaway ledger.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path

import pytest

from lpcstudy import __main__ as cli
from lpcstudy import seeds
from lpcstudy.__main__ import main
from lpcstudy.config import PRESETS
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.provenance import git as provenance_git
from lpcstudy.provenance import record as provenance_record
from lpcstudy.run import options as run_options
from lpcstudy.run.options import (
    build_parser,
    check_tree_unchanged,
    choose_clean_tree,
    choose_refine_steps,
    choose_seed,
    choose_states_dump,
)
from lpcstudy.seeds import REGISTRY_PATH, SeedRefusal

PREFIX = "lpcstudy: refused (LPC.PC.7): "
CLEAN_COMMIT = "a" * 40
REAL_GIT_STATE = (
    provenance_git.git_state
)  # the production reader, kept before any test patches it


def own_git_env() -> dict[str, str]:
    """Return the environment for the git calls of the tests.

    The function removes the variables that redirect git. A suite started
    from a git hook has ``GIT_DIR`` or ``GIT_INDEX_FILE`` set. Without this
    step, the ``add`` and ``commit`` of a throwaway repository would act on
    the real repository.
    """
    return {
        k: v
        for k, v in os.environ.items()
        if k not in provenance_git.GIT_REDIRECT_VARIABLES
    }


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep each test away from a confirmatory seed or salt."""
    monkeypatch.delenv("LPC_CONF_SEED", raising=False)
    monkeypatch.delenv("LPC_CONF_SALT", raising=False)


@pytest.fixture(autouse=True)
def _clean_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Show every test a clean tree at a known commit, unless it sets its own.

    The guard of the sealed flag reads the repository state. Without this
    fixture, the tests that pass the sealed flag would depend on whether the
    checkout of the suite is clean. These tests use only synthetic seeds and
    a throwaway ledger. Tests of the guard itself replace this state.
    """
    monkeypatch.setattr(
        provenance_record, "git_state", lambda root: (CLEAN_COMMIT, False, None)
    )
    monkeypatch.setattr(
        provenance_git, "git_state", lambda root: (CLEAN_COMMIT, False, None)
    )


def resolve(argv: list[str]) -> tuple[str, int]:
    """Parse ``argv`` and resolve the seed in the real development registry."""
    args, extras = build_parser().parse_known_args(argv)
    return choose_seed(args, extras, REGISTRY_PATH)


def test_default_and_explicit_ids_resolve() -> None:
    """Check that no flag gives DEV-0 and ``--seed-id DEV-1`` its value.

    DEV-0 is 20261005. DEV-1 gives the value in the registry.

    Reference: the literal 20261005 and ``json.load`` of the registry.
    Tolerance: none (exact).
    """
    with REGISTRY_PATH.open() as handle:
        expected = next(
            e["value"] for e in json.load(handle)["seeds"] if e["id"] == "DEV-1"
        )
    assert resolve([]) == ("DEV-0", 20261005)
    assert resolve(["--seed-id", "DEV-0"]) == ("DEV-0", 20261005)
    assert resolve(["--seed-id=DEV-1"]) == ("DEV-1", expected)


def test_abbreviations_are_off() -> None:
    """Check that ``--conf`` cannot stand for a longer flag.

    Reference: the parser is built with ``allow_abbrev=False``. Tolerance:
    none (exact).
    """
    assert build_parser().allow_abbrev is False


@pytest.mark.parametrize(
    "argv",
    [
        ["--seed", "5"],
        ["--seed", "20261005"],
        ["--seed=5"],
        ["--seed"],
        ["--seed-id", "5"],
        ["--seed-id=20261005"],
        ["--seed-id", "dev-1"],
        ["--seed-id", "DEV-99"],
        ["--seed-id", "CONF-1"],
        ["--conf"],
        ["--conf=123"],
        ["--seed-i", "DEV-0"],
        ["5"],
        ["--preset", "smoke", "--seed", "5", "--seed-id", "DEV-0"],
    ],
)
def test_refusal_is_one_line_exit_64_and_creates_nothing(
    argv: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that each refused request gives 64, one line, and no file.

    The stderr line names the seed guard, LPC.PC.7.

    Reference: the *refusal contract*: exit 64, exactly one stderr line
    ``lpcstudy: refused (LPC.PC.7): <reason>``, and nothing created before it.
    The seed values in ``argv`` (5, 20261005, 123) must not be echoed.
    Tolerance: none (exact string and integer checks).
    """
    out = tmp_path / "out"
    code = main([*argv, "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 64
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1 and lines[0].startswith(PREFIX)
    assert not out.exists() and not list(tmp_path.rglob("results.json"))
    for value in ("20261005", "=5", " 5", "=123"):
        assert value not in lines[0]


@pytest.mark.parametrize(
    "token",
    ["-424242424242", "--424242424242", "--conf", "--conf=424242", "--seed-i"],
)
def test_unrecognized_token_is_never_echoed(
    token: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Make sure that an unrecognized dash token is not echoed.

    The token is a number like a seed, or an abbreviation.

    Reference: the refusal contract (values never echoed), with the probe
    ``-424242424242``. The stderr line must contain no part of the token:
    neither the token, nor its text after the dashes, nor its value after ``=``.
    Tolerance: none (exact substring checks).
    """
    assert main([token, "--out", str(tmp_path / "out")]) == 64
    err = capsys.readouterr().err
    lines = err.splitlines()
    assert len(lines) == 1 and lines[0].startswith(PREFIX)
    name, _, value = token.partition("=")
    for part in (token, name.lstrip("-"), value):
        if part:
            assert part not in lines[0], (part, lines[0])


def test_removed_skip_transfer_option_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that the removed ``--skip-transfer`` is refused as unknown.

    The result is exit 64 and one stderr line, and nothing is created.

    Reference: the refusal contract of ``choose_seed`` (an unrecognized option
    is refused). Tolerance: none (exact integer and string checks).
    """
    out = tmp_path / "out"
    assert main(["--skip-transfer", "--out", str(out)]) == 64
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert (
        captured.out == "" and len(lines) == 1 and lines[0].startswith(PREFIX)
    )
    assert (
        "unrecognized option" in lines[0] and "skip-transfer" not in lines[0]
    )  # never echoed
    assert not out.exists()


def test_refusal_does_not_set_up_logging(tmp_path: Path) -> None:
    """Check that a refusal adds no logging handler.

    Reference: the order of ``main``. The refusal comes before
    ``out_dir.mkdir``, the logging setup and ``Study``.
    """
    before = list(logging.getLogger().handlers)
    assert main(["--seed", "5", "--out", str(tmp_path / "o")]) == 64
    assert list(logging.getLogger().handlers) == before


def test_registry_path_is_a_python_parameter_only() -> None:
    """Check that no flag redirects the registry or the ledger.

    Reference: the parser's option strings. Tolerance: none (exact).
    """
    options = {
        s for action in build_parser()._actions for s in action.option_strings
    }
    assert not {o for o in options if "ledger" in o or "registry" in o}


# The confirmatory (sealed) flag. These tests run in the process only, with a
# throwaway ledger in tmp_path and synthetic seeds.

SEED = 123456789012345
SALT = "0f" * 16
FLAG = "--confirmatory"


def ledger_with(path: Path, seed: int) -> Path:
    """Write a ledger of one hash-chained entry: the ``CONF-1`` seed commitment.

    The commitment is that of ``seed``.
    """
    digest = hashlib.sha256(f"{seed}:{SALT}".encode()).hexdigest()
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
        "data": {"seed_id": "CONF-1", "sha256": digest},
    }
    path.write_text(json.dumps(record, sort_keys=True) + "\n")
    return path


def test_confirmatory_flag_returns_the_verified_seed_under_conf_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the flag resolves to ``("CONF-1", seed)``.

    The synthetic variables match the commitment.

    Reference: the synthetic seed literal; the ledger is built in the test with
    ``hashlib``. Tolerance: none (exact). The study is not run.
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    args, extras = build_parser().parse_known_args([FLAG])
    assert choose_seed(
        args,
        extras,
        REGISTRY_PATH,
        ledger_with(tmp_path / "l.jsonl", SEED),
    ) == ("CONF-1", SEED)


@pytest.mark.parametrize(
    "argv, set_env",
    [
        (
            [FLAG, "--seed-id", "DEV-0"],
            True,
        ),  # mutually exclusive, even with valid variables
        ([FLAG], False),  # no variables
        ([FLAG, "--seed", "5"], True),  # raw integer beside the flag
    ],
)
def test_confirmatory_refusals_in_process(
    argv: list[str],
    set_env: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that the flag is refused (64) in three cases.

    The cases are: with ``--seed-id``, with a raw seed, or without the
    variables.

    Reference: the refusal contract. One stderr line, nothing created, no seed
    or salt echoed.
    """
    if set_env:
        monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
        monkeypatch.setenv("LPC_CONF_SALT", SALT)
    out = tmp_path / "out"
    code = main(
        [*argv, "--out", str(out)],
        ledger_path=ledger_with(tmp_path / "l.jsonl", SEED),
    )
    err = capsys.readouterr().err
    assert code == 64 and len(err.splitlines()) == 1 and err.startswith(PREFIX)
    assert not out.exists()
    assert str(SEED) not in err and SALT not in err


class _FakeStudy:
    """Stand in for ``Study``: it does no computation."""

    core_cells: dict = {}
    estimator_log: list = []

    def __init__(self, config: object, out_dir: Path) -> None:
        self.config = config


def run_with_fakes(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: Path,
) -> list[dict]:
    """Run ``main`` with a fake study, and return a deep copy of every save."""
    saves: list[dict] = []
    monkeypatch.setattr(cli, "Study", _FakeStudy)
    monkeypatch.setattr(
        cli,
        "run_system",
        lambda study, system: {"seed_seen": study.config.seed},
    )
    monkeypatch.setattr(
        cli, "run_handling", lambda study, results: {"schema": "fake"}
    )
    monkeypatch.setattr(cli, "verdicts", lambda results, config: {})
    monkeypatch.setattr(
        cli,
        "save_json",
        lambda obj, path: saves.append(copy.deepcopy(obj))
        or path.write_text(json.dumps(obj)),
    )
    monkeypatch.setattr(cli, "write_markdown", lambda *a: None)
    monkeypatch.setattr(cli, "make_figures", lambda *a: None)
    assert (
        main(
            [*argv, "--out", str(tmp_path / "out"), "--skip-robustness"],
            **kwargs,
        )
        == 0
    )
    return saves


def test_provenance_is_saved_incomplete_first_and_complete_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the provenance block in the first and the last save.

    The first incremental save holds the block with ``complete`` False, and
    the last save with True.

    Reference: the block is written from the first incremental
    ``save_json``, and finished before the final save. The study is a fake.
    The seed that the study gets is the DEV-0 literal 20261005.
    """
    saves = run_with_fakes(["--preset", "smoke"], tmp_path, monkeypatch)
    first, last = saves[0]["provenance"], saves[-1]["provenance"]
    assert first["complete"] is False and first["end_utc"] is None
    assert (
        last["complete"] is True
        and last["wall_seconds"] > 0
        and last["peak_rss_bytes"] > 0
    )
    assert (
        last["seed_id"] == "DEV-0" and saves[-1]["config"]["seed_id"] == "DEV-0"
    )
    assert (
        saves[-1]["systems"]["lorenz63"]["seed_seen"]
        == 20261005
        == saves[-1]["config"]["seed"]
    )
    assert last["argv"][:2] == ["--preset", "smoke"]
    assert saves[-1]["handling"] == {
        "schema": "fake"
    }  # the run-level handling counts are saved
    assert "handling" not in saves[0]


def test_failed_platform_probe_is_logged_as_one_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check that a failed platform probe is recorded and logged with a count.

    Reference: the caller counts and logs a failed probe as one WARNING.
    ``blas_record`` is replaced by a failure, and the fake study runs. The
    saved block keeps the error text, and the log has exactly one warning
    that names 1 probe. Tolerance: none (exact).
    """
    monkeypatch.setattr(
        provenance_record,
        "blas_record",
        lambda: {"libraries": [], "error": "OSError: no maps"},
    )
    with caplog.at_level("WARNING", logger="lpcstudy"):
        saves = run_with_fakes(["--preset", "smoke"], tmp_path, monkeypatch)
    assert saves[-1]["provenance"]["blas"]["error"] == "OSError: no maps"
    warnings = [
        r.getMessage()
        for r in caplog.records
        if "platform probe" in r.getMessage()
    ]
    assert warnings == [
        "1 platform probe failure(s) or fallback(s), recorded in the "
        "provenance block: blas: OSError: no maps"
    ]


def test_confirmatory_run_writes_no_seed_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a fake confirmatory run uses the seed and saves it nowhere.

    Reference: the synthetic literal. The fake study records the seed that it
    gets, so the run did use it. The ``results.json`` text and every save
    omit it. Tolerance: none (exact).
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    saves = run_with_fakes(
        ["--preset", "smoke", FLAG],
        tmp_path,
        monkeypatch,
        ledger_path=ledger_with(tmp_path / "l.jsonl", SEED),
    )
    assert (
        saves[-1]["config"]["seed"] is None
        and saves[-1]["config"]["seed_id"] == "CONF-1"
    )
    assert saves[-1]["provenance"]["label"] == "CONFIRMATORY: UNPROMOTED"
    assert (
        saves[-1]["systems"]["lorenz63"]["seed_seen"] == SEED
    )  # the fake received it
    text = (tmp_path / "out" / "smoke" / "results.json").read_text()
    assert text.count(str(SEED)) == 1  # only the fake's own 'seed_seen' echo
    del saves[-1]["systems"]
    assert str(SEED) not in json.dumps(saves[-1]) and SALT not in text


def test_mismatched_commitment_in_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a seed that differs from the commitment is refused (64)."""
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED + 1))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    out = tmp_path / "out"
    code = main(
        [FLAG, "--out", str(out)],
        ledger_path=ledger_with(tmp_path / "l.jsonl", SEED),
    )
    err = capsys.readouterr().err
    assert code == 64 and len(err.splitlines()) == 1 and err.startswith(PREFIX)
    assert not out.exists() and str(SEED + 1) not in err and SALT not in err


BASELINE_SMOKE = Path(
    "/home/brianm/projects/physics/chaos/lpcstudy/"
    "runs/baseline/smoke/results.json"
)


def _stale_results(tmp_path: Path) -> Path:
    """Write a synthetic results file with the old v1 keys.

    The file is at ``tmp_path/out/smoke``.
    """
    path = tmp_path / "out" / "smoke" / "results.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "config": {},
                "systems": {
                    "lorenz63": {
                        "H1a": {"pass": True},
                        "H1e": {"pass": True},
                        "H1f": {"pass": False},
                        "H3b": {"pass": True},
                        "H3d": {"pass": True},
                    }
                },
            }
        )
    )
    return path


def _assert_stale_refused(
    path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that ``--report-only`` on ``path`` is refused and changes nothing.

    It must return 64 with one line and leave every file untouched.
    """
    before = path.read_bytes()
    assert (
        main(
            [
                "--preset",
                "smoke",
                "--out",
                str(tmp_path / "out"),
                "--report-only",
            ]
        )
        == 64
    )
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert captured.out == "" and len(lines) == 1
    assert lines[0].startswith("lpcstudy: refused (stale results schema): ")
    assert "older than WU-0002.2" in lines[0]
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["results.json"]


def test_report_only_refuses_a_pre_v3_results_file_and_writes_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a results file with v1 keys is refused and stays identical.

    Reference: the correction table of the decision log in docs/study/. The
    v1 keys H1e, H1f and H3d no longer exist, and the keys H1a to H1d, H3b and
    H3c changed meaning. Also the refusal contract of the command line (exit
    64, one stderr line, nothing created). The file is a synthetic stale
    dict. The test compares the bytes before and after, and the directory
    listing. Tolerance: none (exact).
    """
    _assert_stale_refused(_stale_results(tmp_path), tmp_path, capsys)


@pytest.mark.skipif(
    not BASELINE_SMOKE.exists(),
    reason="the v1 baseline smoke file is absent",
)
def test_report_only_refuses_the_v1_baseline_smoke_copy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a copy of the v1 baseline smoke results is refused.

    The copy stays identical. Reference: as above. The baseline is a real v1
    file with the keys H1e, H1f and H3d. The test copies it and never writes
    it. Tolerance: none (exact bytes).
    """
    path = tmp_path / "out" / "smoke" / "results.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(BASELINE_SMOKE.read_bytes())
    _assert_stale_refused(path, tmp_path, capsys)


def test_report_only_refuses_a_results_file_with_pass_flags_and_no_verdict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a file with a boolean ``pass`` and no ``verdict`` is refused.

    Nothing is written. Reference: the refusal contract of the command line
    (exit 64, one stderr line, no file created or changed), and v3 section 7
    of docs/study/proposal_and_methods_v3.md. A boolean cannot say
    inconclusive, so it is not given a new label. The file has v3 keys, so it
    passes the identifier check, with only ``pass``. Tolerance: none (exact
    bytes).
    """
    path = tmp_path / "out" / "smoke" / "results.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "config": {},
                "systems": {
                    "lorenz63": {"H1a": {"pass": True}, "H2a": {"pass": False}}
                },
            }
        )
    )
    before = path.read_bytes()
    assert (
        main(
            [
                "--preset",
                "smoke",
                "--out",
                str(tmp_path / "out"),
                "--report-only",
            ]
        )
        == 64
    )
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert captured.out == "" and len(lines) == 1
    assert lines[0].startswith("lpcstudy: refused (stale results schema): ")
    assert "no verdict" in lines[0] and "WU-0002.9" in lines[0]
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["results.json"]


def test_report_only_accepts_a_current_results_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a current results file gets new verdicts and a report.

    Reference: the identifier table (H1a and H2a are v3 keys) and v3 section
    7. Recorders replace the report writers, so the test runs only the check
    and the verdict step. The file carries ``verdict`` keys. The smoke
    configuration runs one system. So a pass reads "inconclusive", because
    the other two v3 systems are missing, and a fail reads "not supported".
    Tolerance: none (exact).
    """
    path = tmp_path / "out" / "smoke" / "results.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "config": {},
                "systems": {
                    "lorenz63": {
                        "H1a": {"verdict": "pass", "pass": True},
                        "H2a": {"verdict": "fail", "pass": False},
                    }
                },
            }
        )
    )
    built: list[str] = []
    monkeypatch.setattr(cli, "write_markdown", lambda *a: built.append("md"))
    monkeypatch.setattr(cli, "make_figures", lambda *a: built.append("fig"))
    assert (
        main(
            [
                "--preset",
                "smoke",
                "--out",
                str(tmp_path / "out"),
                "--report-only",
            ]
        )
        == 0
    )
    saved = json.loads(path.read_text())
    assert saved["verdicts"]["H1a"] == {
        "by_system": {"lorenz63": "pass"},
        "verdict": "inconclusive",
        "missing_systems": ["rossler", "chua"],
    }
    assert saved["verdicts"]["H2a"]["by_system"] == {"lorenz63": "fail"}
    assert saved["verdicts"]["H2a"]["verdict"] == "not supported"
    assert built == ["md", "fig"]


# The flag --estimator-refine-steps, the number of LM refinement steps of the
# estimator (the *knob*; test names "k1_*"). The reference for every test
# below is the contract written before the code:
# - the flag is an integer of at least 1, in canonical decimal form;
# - absent means the value of the preset (15, the design);
# - the sealed flag refuses it before the sealed seed is read;
# - --report-only refuses a value that differs from the stored one.
# Every check is exact: exit codes, strings, dict equality. The study is a
# fake (``run_with_fakes``) and never runs.
STEPS_FLAG = "--estimator-refine-steps"


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "-1",
        "1.5",
        "x",
        "",
        " 15",
        "15 ",
        "015",
        "+15",
        "1e1",
        "٣",
        "1000",
        "999999999",
        "9" * 5000,
    ],
)
def test_k1_bad_refine_value_is_refused_without_echo(
    value: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a bad refine value is refused without an echo.

    0, -1, 1.5, x, "" and the other non-canonical forms give 64, one line,
    and nothing created.

    The value is not echoed (a refusal line names the flag, never the value).
    Both the separate and the ``=`` form are covered.
    """
    for argv in ([STEPS_FLAG, value], [f"{STEPS_FLAG}={value}"]):
        out = tmp_path / "out"
        code = main([*argv, "--preset", "smoke", "--out", str(out)])
        captured = capsys.readouterr()
        lines = captured.err.splitlines()
        assert code == 64 and captured.out == ""
        assert (
            len(lines) == 1
            and lines[0].startswith(PREFIX)
            and STEPS_FLAG in lines[0]
        )
        if value.strip():
            assert value not in lines[0].replace(STEPS_FLAG, "")
        assert not out.exists()


@pytest.mark.parametrize("order", ["flag-first", "flag-last"])
def test_k1_refine_with_the_sealed_flag_is_refused_before_the_sealed_seed(
    order: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that the sealed flag with the knob gives 64 in either order.

    The ledger is never read. Reference: the contract ("refused together
    with the sealed flag"). The ledger
    path does not exist and valid-looking variables are set: if the sealed seed
    were read, the refusal would be about the ledger and not about the knob (the
    line must name the knob), and the seed and the salt must not appear in the
    line.
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    argv = (
        [FLAG, STEPS_FLAG, "30"]
        if order == "flag-first"
        else [STEPS_FLAG, "30", FLAG]
    )
    out = tmp_path / "out"
    code = main(
        [*argv, "--out", str(out)],
        ledger_path=tmp_path / "missing_ledger.jsonl",
    )
    err = capsys.readouterr().err
    assert code == 64 and len(err.splitlines()) == 1 and err.startswith(PREFIX)
    assert STEPS_FLAG in err and "confirmatory flag" in err
    assert str(SEED) not in err and SALT not in err and not out.exists()


def test_k1_choose_refine_steps_values() -> None:
    """Check ``choose_refine_steps`` on absent, 1, 15, 30 and 60.

    Absent gives None. 15, 30 and 60 give the integers. 1 is allowed.
    """
    parse = lambda argv: choose_refine_steps(build_parser().parse_args(argv))
    assert parse([]) is None
    assert [
        parse([STEPS_FLAG, text])
        for text in ("1", "15", "30", "60", "120", "240", "999")
    ] == [1, 15, 30, 60, 120, 240, 999]
    assert parse([f"{STEPS_FLAG}=30"]) == 30


def _fake_config(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """Return the ``config`` record of the last save of a faked run."""
    return run_with_fakes(argv, tmp_path, monkeypatch)[-1]["config"]


def test_k1_flag_sets_only_the_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the knob changes only the refine budget of the configuration.

    Absent gives the preset value 15, ``15`` changes nothing, and ``30``
    changes that one key only. Reference: the preset (``PRESETS["smoke"]``,
    15 by the design of v3 section 4) and the ``dataclasses.asdict`` of the
    configuration. Dict equality is exact. The provenance argv carries the
    flag, so the run describes itself.
    """
    absent = _fake_config(["--preset", "smoke"], tmp_path / "a", monkeypatch)
    assert (
        absent["estimator_refine_steps"]
        == PRESETS["smoke"].estimator_refine_steps
        == 15
    )
    same = _fake_config(
        ["--preset", "smoke", STEPS_FLAG, "15"],
        tmp_path / "b",
        monkeypatch,
    )
    assert same == absent
    thirty = _fake_config(
        ["--preset", "smoke", STEPS_FLAG, "30"],
        tmp_path / "c",
        monkeypatch,
    )
    assert thirty["estimator_refine_steps"] == 30
    assert {
        k: v for k, v in thirty.items() if k != "estimator_refine_steps"
    } == {k: v for k, v in absent.items() if k != "estimator_refine_steps"}
    saves = run_with_fakes(
        ["--preset", "smoke", STEPS_FLAG, "60"],
        tmp_path / "d",
        monkeypatch,
    )
    assert saves[-1]["provenance"]["argv"][:4] == [
        "--preset",
        "smoke",
        STEPS_FLAG,
        "60",
    ]


def test_k1_flag_reaches_the_study_and_keeps_the_systems_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that ``Study`` gets the new configuration in any flag order.

    The order of the knob and ``--systems`` does not matter.
    """
    seen: list = []

    class Recorder(_FakeStudy):
        def __init__(self, config: object, out_dir: Path) -> None:
            super().__init__(config, out_dir)
            seen.append(config)

    run_with_fakes(
        ["--preset", "smoke", "--systems", "lorenz63", STEPS_FLAG, "30"],
        tmp_path,
        monkeypatch,
    )
    monkeypatch.setattr(cli, "Study", Recorder)
    assert (
        main(
            [
                "--preset",
                "smoke",
                STEPS_FLAG,
                "30",
                "--systems",
                "lorenz63",
                "--out",
                str(tmp_path / "e"),
                "--skip-robustness",
            ]
        )
        == 0
    )
    assert seen[-1].estimator_refine_steps == 30 and seen[-1].core_systems == (
        "lorenz63",
    )


def _stored_results(tmp_path: Path, steps: int | None) -> Path:
    """Write a current results file whose configuration stores ``steps``.

    If ``steps`` is None, the file has no such key.
    """
    path = tmp_path / "out" / "smoke" / "results.json"
    path.parent.mkdir(parents=True)
    config = {} if steps is None else {"estimator_refine_steps": steps}
    path.write_text(
        json.dumps(
            {
                "config": config,
                "systems": {
                    "lorenz63": {"H1a": {"verdict": "pass", "pass": True}}
                },
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("stored", "argv_steps", "accepted"),
    [
        (30, "30", True),
        (15, "15", True),
        (15, None, True),
        (None, None, True),
        (30, "15", False),
        (15, "30", False),
        (None, "30", False),
        (30, None, False),
    ],
)
def test_k1_report_only_needs_the_stored_budget(
    stored: int | None,
    argv_steps: str | None,
    accepted: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that ``--report-only`` accepts only the stored budget.

    A different budget gives exit 64. Reference: the contract ("must equal
    results[config][estimator_refine_steps], a mismatch is refused"). For the
    rows with the flag absent and a stored 30, the reference is the label of
    the report. The report prints the budget from the configuration
    (``iterative_label``), so a stored 30 under the preset value 15 would get
    a wrong label. So it is refused too. An older file with no stored budget
    and no flag passes. A refusal gives one line, leaves the bytes of the
    file unchanged, and writes no other file.
    """
    path = _stored_results(tmp_path, stored)
    built: list[str] = []
    monkeypatch.setattr(cli, "write_markdown", lambda *a: built.append("md"))
    monkeypatch.setattr(cli, "make_figures", lambda *a: built.append("fig"))
    before = path.read_bytes()
    argv = [
        "--preset",
        "smoke",
        "--out",
        str(tmp_path / "out"),
        "--report-only",
    ]
    if argv_steps is not None:
        argv += [STEPS_FLAG, argv_steps]
    code = main(argv)
    captured = capsys.readouterr()
    if accepted:
        assert code == 0 and built == ["md", "fig"]
    else:
        lines = captured.err.splitlines()
        assert (
            code == 64
            and built == []
            and len(lines) == 1
            and lines[0].startswith(PREFIX)
        )
        assert path.read_bytes() == before
        assert sorted(p.name for p in path.parent.iterdir()) == ["results.json"]


# The flag --states-dump writes the per-state arrays. Reference: the contract
# and the owner ruling recorded in the ledger (seq 51). The dump is opt-in,
# accepted with the sealed flag and refused with --report-only. When it is
# on, it adds one provenance leaf and nothing else. Every check is exact
# (exit codes, strings, dict equality). The study is a fake.
DUMP_FLAG = "--states-dump"


@pytest.mark.parametrize("order", ["flag-first", "flag-last"])
def test_states_dump_with_the_sealed_flag_is_accepted_and_writes_no_seed(
    order: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the sealed flag with the dump runs, in either order.

    Reference: the owner ruling (a sealed run is permitted to write the dump),
    and the synthetic seed literal with a throwaway ledger from
    ``ledger_with``. The fake run completes (``run_with_fakes`` asserts exit
    0), and the study gets a ``StateDump``. The one provenance leaf
    ``states_dump`` is set, and git is read before the seed. The seed and
    salt appear in no save, except the own ``seed_seen`` echo of the fake.
    Tolerance: none (exact).
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    created: list[_FakeStudy] = []
    original = _FakeStudy.__init__
    monkeypatch.setattr(_FakeStudy, "dump", None, raising=False)
    monkeypatch.setattr(
        _FakeStudy,
        "__init__",
        lambda self, config, out_dir: (
            original(self, config, out_dir),
            created.append(self),
        )[0],
    )
    calls = spy_calls(monkeypatch)
    argv = [FLAG, DUMP_FLAG] if order == "flag-first" else [DUMP_FLAG, FLAG]
    saves = run_with_fakes(
        ["--preset", "smoke", *argv],
        tmp_path,
        monkeypatch,
        ledger_path=ledger_with(tmp_path / "l.jsonl", SEED),
    )
    root = provenance_record.ROOT
    assert calls == [("git", root), "seed", "collect", ("git", root)]
    assert isinstance(created[0].dump, StateDump)
    last = saves[-1]
    assert last["provenance"]["states_dump"] is True
    assert last["provenance"]["seed_kind"] == "confirmatory"
    assert (
        last["config"]["seed"] is None and last["config"]["seed_id"] == "CONF-1"
    )
    text = (tmp_path / "out" / "smoke" / "results.json").read_text()
    assert text.count(str(SEED)) == 1  # only the fake's own 'seed_seen' echo
    del last["systems"]
    assert str(SEED) not in json.dumps(last) and SALT not in text


def test_states_dump_with_the_sealed_flag_on_a_dirty_tree_meets_the_tree_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that the clean-tree guard refuses a sealed dump on a dirty tree.

    The result is exit 64 with the exact line, and the seed is never read.
    Reference: the hand-written ``DIRTY_LINE`` of the clean-tree tests below.
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    calls = spy_calls(monkeypatch)
    monkeypatch.setattr(
        provenance_record,
        "git_state",
        lambda root: (calls.append(("git", root)), (CLEAN_COMMIT, True, None))[
            1
        ],
    )
    monkeypatch.setattr(
        provenance_git,
        "git_state",
        lambda root: (calls.append(("git", root)), (CLEAN_COMMIT, True, None))[
            1
        ],
    )
    out = tmp_path / "out"
    code = main(
        [FLAG, DUMP_FLAG, "--out", str(out)],
        ledger_path=ledger_with(tmp_path / "l.jsonl", SEED),
    )
    err = capsys.readouterr().err
    assert code == 64 and err == DIRTY_LINE + "\n"
    assert calls == [("git", provenance_record.ROOT)] and not out.exists()


def test_states_dump_with_report_only_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that ``--report-only`` refuses the dump flag.

    It recomputes nothing, so the flag is refused, not silently ignored.
    """
    out = tmp_path / "out"
    code = main(
        [DUMP_FLAG, "--report-only", "--preset", "smoke", "--out", str(out)]
    )
    err = capsys.readouterr().err
    assert (
        code == 64
        and len(err.splitlines()) == 1
        and DUMP_FLAG in err
        and "--report-only" in err
    )
    assert not out.exists()


def test_choose_states_dump_values() -> None:
    """Check that absent gives False and present gives True, with no value."""
    parse = lambda argv: choose_states_dump(build_parser().parse_args(argv))
    assert parse([]) is False and parse([DUMP_FLAG]) is True
    with pytest.raises(SystemExit):
        build_parser().parse_args([f"{DUMP_FLAG}=1"])


def test_states_dump_on_adds_one_provenance_leaf_and_hands_the_study_a_dump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the one provenance leaf and the dump object of the dump flag.

    With the dump on, ``provenance.states_dump`` is True and ``study.dump``
    is a ``StateDump``. With the dump off, neither is. The study is a fake,
    and the test reads its ``dump`` attribute after the run. The saved
    results of the two runs are equal except for that one provenance leaf.
    With the dump off, no leaf is added.
    """
    created: list[_FakeStudy] = []
    original = _FakeStudy.__init__
    monkeypatch.setattr(_FakeStudy, "dump", None, raising=False)
    monkeypatch.setattr(
        _FakeStudy,
        "__init__",
        lambda self, config, out_dir: (
            original(self, config, out_dir),
            created.append(self),
        )[0],
    )
    off = run_with_fakes(["--preset", "smoke"], tmp_path / "off", monkeypatch)
    on = run_with_fakes(
        ["--preset", "smoke", DUMP_FLAG],
        tmp_path / "on",
        monkeypatch,
    )
    assert created[0].dump is None and isinstance(created[1].dump, StateDump)
    assert (
        "states_dump" not in off[-1]["provenance"]
        and on[-1]["provenance"]["states_dump"] is True
    )
    drop = lambda block: {
        k: v
        for k, v in block.items()
        if k
        not in (
            "states_dump",
            "argv",
            "start_utc",
            "end_utc",
            "wall_seconds",
            "peak_rss_bytes",
        )
    }
    assert (
        drop(on[-1]["provenance"]).keys() == drop(off[-1]["provenance"]).keys()
    )
    # The wall-clock "seconds" differs between any two runs. Everything else
    # outside provenance is equal.
    assert {
        k: v for k, v in on[-1].items() if k not in ("provenance", "seconds")
    } == {
        k: v for k, v in off[-1].items() if k not in ("provenance", "seconds")
    }


# The *clean-tree guard*: no sealed run on a dirty tree or an unknown commit.
# See DEC-0032 B8 (sealed run on a clean tree) in
# docs/agent/records/decisions.md. The tests run in the process with a
# synthetic seed and a throwaway ledger only. The sealed seed is never drawn or
# read, and the tests show that the guard acts before the seed function is
# called. The references are the hand-written messages and call orders below,
# independent of the code under test.

DIRTY_LINE = (
    PREFIX
    + "the confirmatory flag needs a clean working tree (modified or untracked "
    "files, or a tracked file hidden by skip-worktree or "
    "assume-unchanged); "
    "commit or remove the changes first"
)
UNKNOWN_LINE = (
    PREFIX
    + "the confirmatory flag needs a known commit and a readable git state "
    "(commit unknown or git unavailable)"
)
REFUSED_STATES = [
    pytest.param((CLEAN_COMMIT, True, None), DIRTY_LINE, id="dirty"),
    pytest.param(
        (None, None, "RuntimeError: boom\nsecond line"),
        UNKNOWN_LINE,
        id="git-failed",
    ),
    pytest.param((None, False, None), UNKNOWN_LINE, id="commit-none"),
    pytest.param(("", False, None), UNKNOWN_LINE, id="commit-empty"),
    pytest.param(("unknown", False, None), UNKNOWN_LINE, id="commit-word"),
    pytest.param(
        ("abc1234", False, None),
        UNKNOWN_LINE,
        id="commit-abbreviated",
    ),
    pytest.param(
        (CLEAN_COMMIT, None, None),
        UNKNOWN_LINE,
        id="dirty-flag-unknown",
    ),
]


def spy_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record the git reads, sealed-seed reads and provenance collections.

    The record keeps the order of the calls.

    Each wrapper records the call and then makes it, so an unexpected call is
    visible in the list and also done. The tests use only synthetic seeds and
    a throwaway ledger.
    """
    calls: list = []
    real_git, real_seed, real_collect = (
        provenance_git.git_state,
        seeds.confirmatory_seed,
        provenance_record.collect,
    )

    def git_state(root: Path) -> tuple:
        calls.append(("git", root))
        return real_git(root)

    def seed(*args: object, **kwargs: object) -> int:
        calls.append("seed")
        return real_seed(*args, **kwargs)

    def collect(*args: object, **kwargs: object) -> dict:
        calls.append("collect")
        return real_collect(*args, **kwargs)

    monkeypatch.setattr(provenance_record, "git_state", git_state)
    monkeypatch.setattr(provenance_git, "git_state", git_state)
    monkeypatch.setattr(run_options, "confirmatory_seed", seed)
    monkeypatch.setattr(provenance_record, "collect", collect)
    return calls


@pytest.mark.parametrize(
    "extra",
    [[], ["--report-only"]],
    ids=["run", "report-only"],
)
@pytest.mark.parametrize(("state", "line"), REFUSED_STATES)
def test_sealed_flag_refused_on_dirty_tree_or_unknown_commit(
    state: tuple,
    line: str,
    extra: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check the refusal for seven repository states and two argument shapes.

    Each case gives exit 64 and one exact line, and reads nothing.

    Reference: the ruling (refuse unless the tree is clean and the commit known)
    with hand-written expected strings. Valid-looking synthetic variables and a
    valid synthetic ledger are given, so that if the guard let the request
    through, the seed would be read (recorded in ``calls``) and the run would
    start. Expected ``calls`` is exactly one git read of ``record.ROOT``: no
    sealed-seed read and no ``collect``. The abbreviated hash, the word
    ``unknown`` and the empty string are not object names; a failed git read
    must not echo its text (a newline in it would break the one-line contract).
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    ledger = ledger_with(tmp_path / "l.jsonl", SEED)
    calls = spy_calls(monkeypatch)
    monkeypatch.setattr(
        provenance_record,
        "git_state",
        lambda root: (calls.append(("git", root)), state)[1],
    )
    monkeypatch.setattr(
        provenance_git,
        "git_state",
        lambda root: (calls.append(("git", root)), state)[1],
    )
    out = tmp_path / "out"
    code = main([FLAG, *extra, "--out", str(out)], ledger_path=ledger)
    err = capsys.readouterr().err
    assert code == 64
    assert err == line + "\n"
    assert calls == [("git", provenance_record.ROOT)]
    assert not out.exists()
    for secret in (str(SEED), SALT, "boom", "second line"):
        assert secret not in err


def test_sealed_flag_on_a_clean_known_commit_reads_git_first_then_the_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a clean tree at a known commit runs, with git read first.

    The fake run completes, and git is read before the seed.

    Reference: the call order by construction of ``main``: the guard (git read),
    the seed read inside ``choose_seed``, then ``collect`` (which reads git
    again for the provenance block). The block holds the pinned commit and
    ``dirty`` false. Tolerance: none (exact).
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    calls = spy_calls(monkeypatch)
    saves = run_with_fakes(
        ["--preset", "smoke", FLAG],
        tmp_path,
        monkeypatch,
        ledger_path=ledger_with(tmp_path / "l.jsonl", SEED),
    )
    root = provenance_record.ROOT
    assert calls == [("git", root), "seed", "collect", ("git", root)]
    assert saves[-1]["provenance"]["commit"] == CLEAN_COMMIT
    assert saves[-1]["provenance"]["dirty"] is False


def test_development_run_on_a_dirty_tree_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a development run on a dirty tree runs and records ``dirty``.

    The block records ``dirty`` True. Reference: the ruling is about the
    sealed run only. Expected ``calls``: only the git read of the provenance
    block, because the guard does not read git for a development seed. The
    seed is the DEV-0 literal 20261005.
    """
    dirty = (CLEAN_COMMIT, True, None)
    calls = spy_calls(monkeypatch)
    monkeypatch.setattr(
        provenance_record,
        "git_state",
        lambda root: (calls.append(("git", root)), dirty)[1],
    )
    monkeypatch.setattr(
        provenance_git,
        "git_state",
        lambda root: (calls.append(("git", root)), dirty)[1],
    )
    saves = run_with_fakes(["--preset", "smoke"], tmp_path, monkeypatch)
    assert calls == ["collect", ("git", provenance_record.ROOT)]
    assert saves[-1]["provenance"]["dirty"] is True
    assert saves[-1]["config"]["seed"] == 20261005


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (["--estimator-refine-steps", "30"], "--estimator-refine-steps"),
        # The --states-dump case is not in this list: the owner ruling
        # accepts the dump with the sealed flag, and a test above covers its
        # dirty-tree case.
    ],
)
def test_existing_sealed_guards_still_come_first_on_a_dirty_tree(
    flags: list[str],
    named: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that the knob refusal keeps its own line, and git is not read.

    Reference: the earlier contract (those guards run before the seed guard).
    On a dirty tree the line must still name the flag and say "confirmatory
    flag", not the dirty-tree line.
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    calls = spy_calls(monkeypatch)
    monkeypatch.setattr(
        provenance_record,
        "git_state",
        lambda root: (calls.append(("git", root)), (CLEAN_COMMIT, True, None))[
            1
        ],
    )
    monkeypatch.setattr(
        provenance_git,
        "git_state",
        lambda root: (calls.append(("git", root)), (CLEAN_COMMIT, True, None))[
            1
        ],
    )
    out = tmp_path / "out"
    code = main(
        [FLAG, *flags, "--out", str(out)],
        ledger_path=tmp_path / "missing_ledger.jsonl",
    )
    err = capsys.readouterr().err
    assert code == 64 and len(err.splitlines()) == 1 and err.startswith(PREFIX)
    assert (
        named in err
        and "confirmatory flag" in err
        and "clean working tree" not in err
    )
    assert calls == [] and not out.exists()


def test_choose_clean_tree_function_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that ``choose_clean_tree`` returns the checked commit when clean.

    It ignores a development run. Reference: the contract. With the flag
    absent, git must not be read at all (the spy raises). With the flag and
    a clean state, it returns the checked commit. With a dirty state, it
    raises ``SeedRefusal`` whose reason is the hand-written text after the
    shared prefix.
    """

    def parse(argv: list[str]):
        return build_parser().parse_known_args(argv)[0]

    def forbidden(root: Path) -> tuple:
        raise AssertionError("git read for a development run")

    monkeypatch.setattr(provenance_record, "git_state", forbidden)
    monkeypatch.setattr(provenance_git, "git_state", forbidden)
    assert choose_clean_tree(parse([])) is None
    assert choose_clean_tree(parse(["--seed-id", "DEV-1"])) is None
    monkeypatch.setattr(
        provenance_record, "git_state", lambda root: (CLEAN_COMMIT, False, None)
    )
    monkeypatch.setattr(
        provenance_git, "git_state", lambda root: (CLEAN_COMMIT, False, None)
    )
    assert (
        choose_clean_tree(parse([FLAG])) == CLEAN_COMMIT
    )  # returns the commit that it checked
    monkeypatch.setattr(
        provenance_record, "git_state", lambda root: (CLEAN_COMMIT, True, None)
    )
    monkeypatch.setattr(
        provenance_git, "git_state", lambda root: (CLEAN_COMMIT, True, None)
    )
    with pytest.raises(SeedRefusal) as caught:
        choose_clean_tree(parse([FLAG]))
    assert PREFIX + caught.value.reason == DIRTY_LINE


@pytest.mark.parametrize(
    ("setup", "line"),
    [
        ("clean", None),
        ("untracked", DIRTY_LINE),
        ("modified", DIRTY_LINE),
        ("no-commit", UNKNOWN_LINE),
        ("not-a-repository", UNKNOWN_LINE),
    ],
)
def test_guard_with_the_real_git_reader_on_a_throwaway_repository(
    setup: str,
    line: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the guard with the real ``git_state`` on throwaway repositories.

    The reader is not a stub, and the test builds the repositories.

    Reference: the repository state is constructed by the test with the git
    command line, so the expected state is known by construction. A committed
    file and nothing else is clean; a new untracked file or an edited tracked
    file is dirty (``git status --porcelain`` lists both); a repository with no
    commit has no ``HEAD``; a directory outside any repository fails
    ``rev-parse``. ``GIT_CEILING_DIRECTORIES`` keeps git from finding a
    repository above ``tmp_path``. Only the guard is called; no seed function
    and no study run.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))

    def git(*args: str) -> None:
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.org",
                "-C",
                str(repo),
                *args,
            ],
            check=True,
            capture_output=True,
            env=own_git_env(),
        )

    if setup != "not-a-repository":
        git("init", "-q")
    if setup in ("clean", "untracked", "modified"):
        (repo / "tracked.txt").write_text("one\n")
        git("add", "tracked.txt")
        git("commit", "-q", "-m", "first")
    if setup == "untracked":
        (repo / "new.txt").write_text("x\n")
    if setup == "modified":
        (repo / "tracked.txt").write_text("two\n")
    monkeypatch.setattr(provenance_record, "git_state", REAL_GIT_STATE)
    monkeypatch.setattr(provenance_git, "git_state", REAL_GIT_STATE)
    monkeypatch.setattr(provenance_record, "ROOT", repo)
    args = build_parser().parse_known_args([FLAG])[0]
    if line is None:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            env=own_git_env(),
        ).stdout.strip()
        assert choose_clean_tree(args) == head
    else:
        with pytest.raises(SeedRefusal) as caught:
            choose_clean_tree(args)
        assert PREFIX + caught.value.reason == line


# The second git read, which ``record.collect`` does for the block, must
# equal the read of the guard. The sealed seed has been read by then, and the
# one-time draw cannot be undone. That is the reason for the first guard. The
# second check refuses a run whose own block would give a different commit
# or ``dirty: true``.

CHANGED_LINE = (
    PREFIX
    + "the git state changed after the check (the commit moved, the tree "
    "became dirty or git became unreadable); no sealed run on a changed "
    "tree"
)


@pytest.mark.parametrize(
    "extra",
    [[], ["--report-only"]],
    ids=["run", "report-only"],
)
@pytest.mark.parametrize(
    "second",
    [
        pytest.param((CLEAN_COMMIT, True, None), id="dirty-second"),
        pytest.param(("b" * 40, False, None), id="head-moved-second"),
        pytest.param(
            (None, None, "RuntimeError: gone"),
            id="unreadable-second",
        ),
        pytest.param((CLEAN_COMMIT, None, None), id="dirty-unknown-second"),
    ],
)
def test_sealed_run_is_refused_when_the_second_git_read_differs(
    second: tuple,
    extra: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check the refusal when the second git read differs from the first.

    The first read is clean. The result is exit 64 and one exact line, and
    nothing is created.

    Reference: the rule that the commit and ``dirty`` of the block must
    equal the checked commit, after ``collect`` and before ``mkdir``, with
    hand-written expectations. The stub returns a clean state at
    ``CLEAN_COMMIT`` on its first call and ``second`` on every later one.

    Expected call order by construction of ``main``: guard read, seed read, then
    for a run ``collect`` and its read (``[git, seed, collect, git]``), and for
    ``--report-only`` (no ``collect``) a direct read (``[git, seed, git]``). The
    seed was already read, so the test asserts what remains true: the output
    never holds the seed or salt, and no directory exists.
    """
    monkeypatch.setenv("LPC_CONF_SEED", str(SEED))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    ledger = ledger_with(tmp_path / "l.jsonl", SEED)
    calls = spy_calls(monkeypatch)
    reads: list = []

    def stub(root: Path) -> tuple:
        calls.append(("git", root))
        reads.append(root)
        return (CLEAN_COMMIT, False, None) if len(reads) == 1 else second

    monkeypatch.setattr(provenance_record, "git_state", stub)
    monkeypatch.setattr(provenance_git, "git_state", stub)
    out = tmp_path / "out"
    code = main(
        [FLAG, "--preset", "smoke", *extra, "--out", str(out)],
        ledger_path=ledger,
    )
    captured = capsys.readouterr()
    root = provenance_record.ROOT
    assert code == 64
    assert captured.err == CHANGED_LINE + "\n" and captured.out == ""
    assert calls == (
        [("git", root), "seed", ("git", root)]
        if extra
        else [("git", root), "seed", "collect", ("git", root)]
    )
    assert not out.exists() and not list(tmp_path.glob("out*"))
    for secret in (str(SEED), SALT, "gone"):
        assert secret not in captured.err


def test_check_tree_unchanged_function_level() -> None:
    """Check that ``check_tree_unchanged`` accepts only the same, clean commit.

    The commit must be the same, and ``dirty`` must be exactly False.

    Reference: the definition (hand-worked truth table). A development run
    (``checked`` None) is never refused, whatever the second read says.
    """
    check_tree_unchanged(CLEAN_COMMIT, CLEAN_COMMIT, False)
    check_tree_unchanged(None, "b" * 40, True)
    check_tree_unchanged(None, None, None)
    for commit, dirty in [
        (CLEAN_COMMIT, True),
        ("b" * 40, False),
        (None, None),
        (CLEAN_COMMIT, None),
        (None, False),
    ]:
        with pytest.raises(SeedRefusal) as caught:
            check_tree_unchanged(CLEAN_COMMIT, commit, dirty)
        assert PREFIX + caught.value.reason == CHANGED_LINE


def test_rq5hd_preset_is_selectable_and_sets_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that ``--preset rq5hd`` runs rossler_hyper alone at D = 10.

    The preset is the hyperchaotic Rossler run of the RQ5 campaign.
    Reference: the plan of the preset, written out here: embedding_dim 10, core
    systems ``["rossler_hyper"]``, name ``rq5hd``. Exact equality of the
    ``config`` record of the run.
    """
    config = _fake_config(["--preset", "rq5hd"], tmp_path, monkeypatch)
    assert config["name"] == "rq5hd"
    assert config["embedding_dim"] == 10
    assert list(config["core_systems"]) == ["rossler_hyper"]


@pytest.mark.parametrize("number", range(10, 15))
def test_the_study_command_refuses_the_rq5_held_out_ids(number: int) -> None:
    """DEV-10 to DEV-14 are refused before the registry is read.

    Reference: the held-out ids of the RQ5 plan, written literally here, and
    the decision of 2026-12-24 that they run only from their freeze tag.
    """
    argv = ["--seed-id", f"DEV-{number}"]
    args, extras = build_parser().parse_known_args(argv)
    with pytest.raises(SeedRefusal, match="held out for RQ5"):
        choose_seed(args, extras, Path("does-not-exist.json"))
