"""Run the study from the command line (``python -m lpcstudy``).

The study design is docs/study/proposal_and_methods_v3.md (v3). ``main``
does these steps in this sequence:

1. It checks the request before it computes anything. The seed guard
   (``seeds``, rule LPC.PC.7) refuses each raw integer seed, and each sealed
   request whose seed does not agree with the commitment in the ledger. The
   clean-tree guard refuses a sealed run on code that is not committed.
2. It puts the seed in a preset (``config``), and collects the provenance
   (``provenance``): the code version, settings and machine of the run.
3. It runs the stages for each system (``run``). Then it computes the
   verdicts, and writes ``results.json``, ``RESULTS.md`` and the figures.

With ``--report-only``, it makes the report again from an existing
``results.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

from lpcstudy.cells.study import Study
from lpcstudy.config import PRESETS, StudyConfig
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.provenance import git
from lpcstudy.provenance import hardware
from lpcstudy.provenance import record
from lpcstudy.report.document import save_json, write_markdown
from lpcstudy.report.figures import make_figures
from lpcstudy.report.verdict_table import verdicts
from lpcstudy.run.options import (
    DEFAULT_SEED_ID,
    REFUSAL_EXIT,
    build_parser,
    check_tree_unchanged,
    choose_clean_tree,
    choose_refine_steps,
    choose_seed,
    choose_states_dump,
    refuse,
)
from lpcstudy.run.robustness import run_robustness
from lpcstudy.run.system import run_system
from lpcstudy.run.totals import run_handling
from lpcstudy.seeds import LEDGER_PATH, REGISTRY_PATH, SeedRefusal, with_seed


@dataclasses.dataclass(frozen=True)
class RunRequest:
    """Hold a request that passed every check."""

    args: argparse.Namespace
    """The options of the command line."""
    config: StudyConfig
    """The preset, with the seed and the changed settings in it."""
    seed_id: str
    """``DEV-n`` or ``CONF-n``."""
    refine_steps: int | None
    """The requested estimator iterations. None if the option is absent."""
    states_dump: bool
    """True if the run also writes the arrays of each state."""
    checked_commit: str | None
    """The commit that a sealed run was checked against. None for others."""

    @property
    def out_dir(self) -> Path:
        """Return the folder of the results of the preset."""
        return self.args.out / self.config.name


def main(
    argv: list[str] | None = None,
    *,
    ledger_path: Path = LEDGER_PATH,
    registry_path: Path = REGISTRY_PATH,
) -> int:
    """Run the study for a preset and write the results, report and figures.

    ``argv`` holds the arguments. None selects ``sys.argv[1:]``. Only Python
    code can set ``ledger_path`` and ``registry_path``, the ledger and the
    seed registry. Thus the command line cannot change the commitment.

    Returns
    -------
    int
        0 for success. 64 after a refusal, with exactly one stderr line. A
        seed refusal prints ``lpcstudy: refused (LPC.PC.7): <reason>``,
        before the code makes any output. With ``--report-only``, a stale
        results schema prints ``lpcstudy: refused (stale results schema):
        <reason>`` and writes nothing.
    """
    argv = sys.argv[1:] if argv is None else argv
    args, extras = build_parser().parse_known_args(argv)
    try:
        request = _accept_request(args, extras, registry_path, ledger_path)
        if args.report_only:
            return _rewrite_report(request)
        return _run_study(request, argv)
    except SeedRefusal as refusal:
        return refuse(refusal.reason)


def _accept_request(
    args: argparse.Namespace,
    extras: list[str],
    registry_path: Path,
    ledger_path: Path,
) -> RunRequest:
    """Check a request, and choose its seed and settings.

    The first three checks run before the seed is chosen. Thus a refused
    sealed request stops before it reads the sealed seed.

    Raises
    ------
    SeedRefusal
        If a check refuses the request.
    """
    refine_steps = choose_refine_steps(args)
    states_dump = choose_states_dump(args)
    # Clean tree and known commit (owner ruling B8).
    checked_commit = choose_clean_tree(args)
    seed_id, seed = choose_seed(args, extras, registry_path, ledger_path)
    config = with_seed(PRESETS[args.preset], seed_id, seed)
    return RunRequest(
        args=args,
        config=_change_settings(config, args.systems, refine_steps),
        seed_id=seed_id,
        refine_steps=refine_steps,
        states_dump=states_dump,
        checked_commit=checked_commit,
    )


def _change_settings(
    config: StudyConfig, systems: list[str] | None, refine_steps: int | None
) -> StudyConfig:
    """Put the requested systems and estimator iterations in a preset.

    The iterations are the only setting that a flag can change. The value of
    the preset (15) is the study design.
    """
    changes: dict[str, object] = {}
    if systems:
        changes["core_systems"] = tuple(systems)
    if refine_steps is not None:
        changes["estimator_refine_steps"] = refine_steps
    return dataclasses.replace(config, **changes)


def _run_study(request: RunRequest, argv: list[str]) -> int:
    """Compute the study, and write its results, report and figures.

    Raises
    ------
    SeedRefusal
        If the git state changed after the check of a sealed run.
    """
    clock = record.RunClock()
    # Read the provenance once, before any output exists (LPC.PC.18,
    # provenance and determinism).
    block = record.collect(request.config, request.seed_id, argv, clock)
    # The one leaf that a dump run adds. A run without the dump does not
    # have it.
    if request.states_dump:
        block["states_dump"] = True
    # The second git read must agree with the first, before any output
    # (owner ruling B8).
    check_tree_unchanged(
        request.checked_commit, block["commit"], block["dirty"]
    )
    log = _open_log(request)
    _log_provenance(log, block)
    start = time.time()
    results = _compute_results(request, block)
    results["seconds"] = time.time() - start
    results["provenance"] = record.finish(block, clock)
    _write_outputs(results, request)
    log.info("study finished in %.0fs", results["seconds"])
    return 0


def _open_log(request: RunRequest) -> logging.Logger:
    """Make the output folder, and start the log of the run in it."""
    request.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(request.out_dir / "run.log"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("lpcstudy")
    if request.args.seed_id is None and not request.args.confirmatory:
        log.info("seed id defaulted to %s", DEFAULT_SEED_ID)
    return log


def _compute_results(request: RunRequest, block: dict) -> dict:
    """Run every stage, and return the results with their verdicts.

    The function saves ``results.json`` after each system.
    """
    config = request.config
    study = Study(config, request.out_dir)
    if request.states_dump:
        study.dump = StateDump()
    results: dict = {
        "config": record.config_record(config),
        "systems": {},
        "provenance": block,
    }
    for system in config.core_systems:
        results["systems"][system] = run_system(study, system)
        save_json(results, request.out_dir / "results.json")
    if not request.args.skip_robustness:
        results["robustness"] = {
            s: run_robustness(study, s)
            for s in config.robustness_systems
            if s in study.core_cells
        }
    # Counts of each clip, replacement and fallback, so none is silent.
    results["handling"] = run_handling(study, results)
    results["verdicts"] = verdicts(results, config)
    results["estimators"] = study.estimator_log
    return results


def _write_outputs(results: dict, request: RunRequest) -> None:
    """Write ``results.json``, the report and the figures."""
    save_json(results, request.out_dir / "results.json")
    write_markdown(results, request.config, request.out_dir / "RESULTS.md")
    make_figures(results, request.config, request.out_dir / "figures")


def _rewrite_report(request: RunRequest) -> int:
    """Rewrite the verdicts, the report and the figures of a stored run.

    Returns 0, or 64 if ``results.json`` has an older schema.

    Raises
    ------
    SeedRefusal
        If the git state changed after the check of a sealed request, or the
        stored run used a different number of estimator iterations.
    """
    if request.checked_commit is not None:
        now = git.git_state(record.ROOT)[:2]
        check_tree_unchanged(request.checked_commit, *now)
    request.out_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads((request.out_dir / "results.json").read_text())
    _require_stored_steps(results, request)
    try:
        # This call refuses a file from before v3, and writes nothing.
        results["verdicts"] = verdicts(results, request.config)
    except ValueError as stale:
        print(
            f"lpcstudy: refused (stale results schema): {stale}",
            file=sys.stderr,
        )
        return REFUSAL_EXIT
    _write_outputs(results, request)
    return 0


def _require_stored_steps(results: dict, request: RunRequest) -> None:
    """Refuse a report with a different number of estimator iterations.

    The report prints the number from the configuration (``iterative_label``).
    A mismatch would label the results with the wrong number.

    Raises
    ------
    SeedRefusal
        If the stored number differs from the number of the request.
    """
    stored = results.get("config", {}).get("estimator_refine_steps")
    # A file without the number is accepted, unless the option asks for one.
    if stored is None and request.refine_steps is None:
        return
    if stored != request.config.estimator_refine_steps:
        raise SeedRefusal(
            "--estimator-refine-steps does not match the budget stored in "
            "results.json (pass the stored value)"
        )


def _log_provenance(log: logging.Logger, block: dict) -> None:
    """Log the seed id and the commit, and warn about each unknown field."""
    log.info(
        "provenance: seed id %s, commit %s, dirty %s",
        block["seed_id"],
        block["commit"],
        block["dirty"],
    )
    if block["git_error"]:
        log.warning(
            "git state unavailable, recorded as null: %s",
            block["git_error"],
        )
    versions = block["packages"].items()
    missing = [name for name, version in versions if version is None]
    if missing:
        log.warning(
            "%d package(s) not installed, recorded as null: %s",
            len(missing),
            ", ".join(missing),
        )
    probe_issues = hardware.probe_errors(block)
    if probe_issues:
        log.warning(
            "%d platform probe failure(s) or fallback(s), recorded in the "
            "provenance block: %s",
            len(probe_issues),
            "; ".join(probe_issues),
        )


if __name__ == "__main__":
    sys.exit(main())
