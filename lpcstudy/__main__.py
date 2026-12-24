"""Run the study from the command line (``python -m lpcstudy``).

The study design is docs/study/proposal_and_methods_v3.md (v3). The
*confirmatory* (sealed) seed is the seed of the final hypothesis tests. Its
value is secret until the sealed run, and the ledger holds a commitment to
it. The seed rule (LPC.PC.7, seed separation, in
docs/agent/governance/project-constitution.md) keeps it apart from the
development seeds. ``main`` does these steps in this sequence:

1. It checks the request before it computes anything. The seed guard
   (``seeds``) refuses each raw integer seed, and each confirmatory request
   whose seed does not agree with the ledger commitment. The clean-tree
   guard refuses a confirmatory run on code that is not committed. A
   refusal prints one line and exits with code 64 before any output exists.
2. It selects a preset (``config``), puts the seed in it, and collects the
   provenance block (``provenance``): the code version, settings and
   machine of the run.
3. It runs the experiments (``cells`` and ``run``) for each
   system, and saves ``results.json`` after each system. Then it computes
   the verdicts and writes ``RESULTS.md`` and the figures (``report``).

With ``--report-only``, it does not compute step 3. It makes the report
again from an existing ``results.json``.
"""

from __future__ import annotations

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


def main(
    argv: list[str] | None = None,
    *,
    ledger_path: Path = LEDGER_PATH,
    registry_path: Path = REGISTRY_PATH,
) -> int:
    """Run the study for a preset and write the results, report and figures.

    Parameters
    ----------
    argv : list[str], optional
        The arguments. None selects ``sys.argv[1:]``.
    ledger_path, registry_path : Path
        The ledger and the seed registry. Only Python code can set them. No
        flag or environment variable can change them, so the command line
        cannot change the commitment.

    Returns
    -------
    int
        0 for success. 64 after a refusal, with exactly one stderr line.
        A seed refusal (a confirmatory request on a dirty tree or with an
        unknown commit included) prints ``lpcstudy: refused (LPC.PC.7):
        <reason>``, before the code makes any output. With
        ``--report-only``, a stale results schema prints ``lpcstudy:
        refused (stale results schema): <reason>`` and writes nothing.
    """
    parser = build_parser()
    args, extras = parser.parse_known_args(argv)
    # The first three checks run before the seed is chosen. Thus a refused
    # sealed request stops before it reads the sealed seed.
    try:
        refine_steps = choose_refine_steps(args)
        states_dump = choose_states_dump(args)
        # Clean tree and known commit (owner ruling B8).
        checked_commit = choose_clean_tree(args)
        seed_id, seed = choose_seed(args, extras, registry_path, ledger_path)
    except SeedRefusal as refusal:
        return refuse(refusal.reason)

    config = with_seed(PRESETS[args.preset], seed_id, seed)
    if args.systems:
        config = dataclasses.replace(config, core_systems=tuple(args.systems))
    # The iteration budget is the only setting that a flag can change. The
    # value of the preset (15) is the study design.
    if refine_steps is not None:
        config = dataclasses.replace(
            config,
            estimator_refine_steps=refine_steps,
        )
    out_dir = args.out / config.name
    # Read the provenance once, before any output exists (LPC.PC.18,
    # provenance and determinism).
    if not args.report_only:
        clock = record.RunClock()
        block = record.collect(
            config,
            seed_id,
            sys.argv[1:] if argv is None else argv,
            clock,
        )
        # The one leaf that a dump run adds. A run without the dump does not
        # have it.
        if states_dump:
            block["states_dump"] = True
    # The second git read must agree with the first, before any output
    # (owner ruling B8).
    if checked_commit is not None:
        now = (
            (block["commit"], block["dirty"])
            if not args.report_only
            else git.git_state(record.ROOT)[:2]
        )
        try:
            check_tree_unchanged(checked_commit, *now)
        except SeedRefusal as refusal:
            return refuse(refusal.reason)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        return _rewrite_report(config, refine_steps, out_dir)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(out_dir / "run.log"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("lpcstudy")
    if args.seed_id is None and not args.confirmatory:
        log.info("seed id defaulted to %s", DEFAULT_SEED_ID)
    _log_provenance(log, block)
    start = time.time()
    study = Study(config, out_dir)
    if states_dump:
        study.dump = StateDump()
    results: dict = {
        "config": record.config_record(config),
        "systems": {},
        "provenance": block,
    }
    for system in config.core_systems:
        results["systems"][system] = run_system(study, system)
        save_json(results, out_dir / "results.json")
    if not args.skip_robustness:
        results["robustness"] = {
            s: run_robustness(study, s)
            for s in config.robustness_systems
            if s in study.core_cells
        }
    # Counts of each clip, replacement and fallback, so none is silent.
    results["handling"] = run_handling(
        study,
        results,
    )
    results["verdicts"] = verdicts(results, config)
    results["estimators"] = study.estimator_log
    results["seconds"] = time.time() - start
    results["provenance"] = record.finish(block, clock)
    save_json(results, out_dir / "results.json")
    write_markdown(results, config, out_dir / "RESULTS.md")
    make_figures(results, config, out_dir / "figures")
    log.info("study finished in %.0fs", results["seconds"])
    return 0


def _rewrite_report(
    config: StudyConfig, refine_steps: int | None, out_dir: Path
) -> int:
    """Rewrite the verdicts, the report and the figures of a stored run.

    ``refine_steps`` is the requested number of estimator iterations (None if
    the option is absent). Returns 0, or 64 after a refusal.
    """
    results = json.loads((out_dir / "results.json").read_text())
    stored = results.get("config", {}).get("estimator_refine_steps")
    if (refine_steps is not None and stored != refine_steps) or (
        refine_steps is None
        and stored is not None
        and stored != config.estimator_refine_steps
    ):
        # The report prints the budget from ``config`` (iterative_label). A
        # mismatch would label the results with the wrong number of iterations,
        # so refuse and give the reason.
        return refuse(
            "--estimator-refine-steps does not match the budget stored in "
            "results.json (pass the stored value)"
        )
    try:
        results["verdicts"] = verdicts(
            results,
            config,
        )  # refuses a pre-v3 file, writes nothing
    except ValueError as stale:
        print(
            f"lpcstudy: refused (stale results schema): {stale}",
            file=sys.stderr,
        )
        return REFUSAL_EXIT
    save_json(results, out_dir / "results.json")
    write_markdown(results, config, out_dir / "RESULTS.md")
    make_figures(results, config, out_dir / "figures")
    return 0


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
    missing = [
        name for name, version in block["packages"].items() if version is None
    ]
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
            "provenance "
            "block: %s",
            len(probe_issues),
            "; ".join(probe_issues),
        )


if __name__ == "__main__":
    sys.exit(main())
