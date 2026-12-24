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
3. It runs the experiments (``pipeline`` and ``experiments``) for each
   system, and saves ``results.json`` after each system. Then it computes
   the verdicts and writes ``RESULTS.md`` and the figures (``report``).

With ``--report-only``, it does not compute step 3. It makes the report
again from an existing ``results.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from . import provenance
from .config import PRESETS, StudyConfig
from .dump import StateDump
from .experiments import run_handling, run_robustness, run_system
from .pipeline import Study
from .report import make_figures, save_json, verdicts, write_markdown
from .seeds import (
    HELD_OUT_IDS,
    LEDGER_PATH,
    REGISTRY_PATH,
    SeedRefusal,
    confirmatory_seed,
    load_registry,
    resolve_dev_seed,
    with_seed,
)

# Exit code of a refused request.
REFUSAL_EXIT = 64
# Seed id of a development run without ``--seed-id``.
DEFAULT_SEED_ID = "DEV-0"
# Seed id of a confirmatory run without ``--seed-id``. The confirmatory flag
# also accepts ``--seed-id CONF-n``.
CONFIRMATORY_SEED_ID = "CONF-1"


def _refuse(reason: str) -> int:
    """Print the one-line refusal message to stderr, return the exit code."""
    print(f"lpcstudy: refused (LPC.PC.7): {reason}", file=sys.stderr)
    return REFUSAL_EXIT


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    The parser does not accept abbreviations (``allow_abbrev=False``). Thus
    it cannot silently read a mistyped or shortened flag as a different
    flag. This is part of the seed rule.

    Returns
    -------
    argparse.ArgumentParser
        The parser. The ``help`` text of each flag documents it.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Command-line entry point: "
            "``python -m lpcstudy --preset pilot --out results/``."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--seed-id",
        default=None,
        metavar="DEV-n|CONF-n",
        help=f"Registered development seed (default {DEFAULT_SEED_ID}); with "
        "the confirmatory flag, the sealed id CONF-n whose ledger commitment "
        f"the seed and salt must match (default {CONFIRMATORY_SEED_ID}).",
    )
    parser.add_argument(
        "--confirmatory",
        action="store_true",
        help="Owner-only (LPC.AUTH.6): seed and salt from LPC_CONF_SEED and "
        "LPC_CONF_SALT, verified against the ledger commitment.",
    )
    parser.add_argument(
        "--seed",
        nargs="*",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--preset", default="pilot", choices=sorted(PRESETS))
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument(
        "--systems",
        nargs="*",
        default=None,
        help="Subset of core systems (default: all in the preset).",
    )
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild RESULTS.md and figures from an existing results.json.",
    )
    parser.add_argument(
        "--estimator-refine-steps",
        default=None,
        metavar="N",
        help="Levenberg-Marquardt iterations of the PLP estimator, an integer "
        "of from 1 to 999 (WU-0005.6: iteration-doubling study; default: the "
        "preset's value, 15). Not accepted with the confirmatory flag.",
    )
    parser.add_argument(
        "--states-dump",
        action="store_true",
        help="Also write the per-state arrays of each core system to "
        "<out>/<preset>/states/<system>.npz (WU-0003.7b; the schema is in "
        "the docstring of lpcstudy/dump.py). Accepted with the confirmatory "
        "flag (owner ruling O6, DC-3); not accepted with --report-only. "
        "Results are bitwise the same except one provenance leaf.",
    )
    return parser


def choose_states_dump(args: argparse.Namespace) -> bool:
    """Return True if the request asks for the state dump, or refuse it.

    The state dump writes the per-state arrays of each core system to disk.
    A sealed run can write it, so the flag is accepted with the
    confirmatory flag. See owner ruling O6 (ledger seq 51, phase J decision
    DC-3). The dump holds the seed id, never the seed value (``dump``
    module, ``meta/``). The flag is refused with ``--report-only``, which
    computes nothing that the dump could hold. A flag that the code ignored
    silently would let a caller think that a dump exists. This check runs
    before the seed is chosen, so a refused request has not read the sealed
    seed. The check is next to the seed guard, so a change to it needs owner
    review before the freeze (LPC.PC.11, review).

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    bool
        True if the request asks for a dump and the dump is allowed.

    Raises
    ------
    SeedRefusal
        If the flag is given with ``--report-only``.
    """
    if not args.states_dump:
        return False
    if args.report_only:
        raise SeedRefusal(
            "--states-dump is not accepted with --report-only (nothing is "
            "recomputed, so there is no dump to write)"
        )
    return True


def choose_refine_steps(args: argparse.Namespace) -> int | None:
    """Read the requested Levenberg-Marquardt iteration budget.

    The value must be a canonical decimal integer from 1 to 999: no sign,
    no leading zero and no space. The study needs at most 240. A longer
    string would reach the digit limit of Python. Each other value is
    refused. Each use of the flag with the confirmatory flag is also
    refused, because the sealed run uses the value of the preset (seed
    rule). The value is never printed. This check runs before the seed is
    chosen, so a refused request has not read the sealed seed. The check is
    next to the seed guard, so a change to it needs owner review before the
    freeze (LPC.PC.11, review).

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int or None
        The budget (iterations), or None if the flag is absent.

    Raises
    ------
    SeedRefusal
        If the flag is given with the confirmatory flag, or its value is not
        an integer from 1 to 999.
    """
    text = args.estimator_refine_steps
    if text is None:
        return None
    if args.confirmatory:
        raise SeedRefusal(
            "--estimator-refine-steps is not accepted with the confirmatory "
            "flag "
            "(the sealed run uses the preset's value)"
        )
    if re.fullmatch(r"[1-9][0-9]{0,2}", text) is None:
        raise SeedRefusal(
            "--estimator-refine-steps needs an integer from 1 to 999"
        )
    return int(text)


def choose_clean_tree(args: argparse.Namespace) -> str | None:
    """Refuse a sealed run if the tree is not clean or the commit is unknown.

    It must be possible to reproduce a sealed (confirmatory) run from a
    named commit, so its code must be exactly that commit. This check acts
    only with the confirmatory flag. For a development run it checks
    nothing and returns None. Owner ruling B8 of 2026-10-18 (refusal of a
    sealed run on a dirty tree) sets this check. See
    docs/agent/records/decisions.md.

    The function reads the state with ``provenance.git_state``, the reader
    that fills ``commit`` and ``dirty`` in the provenance block. The block
    of an accepted run comes from a second read, after the sealed seed is
    read. ``main`` compares that read with the commit that this function
    returns, and refuses if they differ (``check_tree_unchanged``). Thus the
    block of an accepted run records the checked state.

    ``provenance.git_state`` defines ``dirty`` and lists the ways to hide a
    change. Modified, staged and untracked files count. An untracked file
    counts for all values of ``status.showUntrackedFiles``,
    ``core.excludesFile`` and the ``GIT_CONFIG*`` environment. A tracked
    file with the skip-worktree or assume-unchanged bit also counts. Two
    ways stay open, as accepted limitations for the pre-run checks: a file
    excluded by a ``.gitignore`` in the tree, and a line in
    ``.git/info/exclude``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    str or None
        The checked commit (a full object name) for a sealed request.
        None for a development request.

    Raises
    ------
    SeedRefusal
        If the confirmatory flag is given and one of these is true:

        * The commit is not a full object name of 40 or 64 lowercase
          hexadecimal digits (None, empty, ``"unknown"`` or abbreviated).
        * ``dirty`` is unknown: git failed, so it cannot tell if the tree
          is clean.
        * ``dirty`` is True.

    Notes
    -----
    The refusal does not print the error text of git, because it can hold
    newlines and paths. The provenance block of a development run keeps
    it. The check runs before the seed is chosen, so a refused request has
    not read the sealed seed. It also runs before ``provenance.collect``,
    so nothing is written yet. The check is next to the seed guard, so a
    change to it needs owner review before the freeze (LPC.PC.11, review).
    """
    if not args.confirmatory:
        return None
    commit, dirty, _git_error = provenance.git_state(provenance.ROOT)
    if (
        commit is None
        or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) is None
        or dirty is None
    ):
        raise SeedRefusal(
            "the confirmatory flag needs a known commit and a readable git "
            "state "
            "(commit unknown or git unavailable)"
        )
    if dirty:
        raise SeedRefusal(
            "the confirmatory flag needs a clean working tree (modified or "
            "untracked "
            "files, or a tracked file hidden by skip-worktree or "
            "assume-unchanged); "
            "commit or remove the changes first"
        )
    return commit


def check_tree_unchanged(
    checked: str | None,
    commit: str | None,
    dirty: bool | None,
) -> None:
    """Refuse a sealed run if its second git read differs from the first.

    The first read is the one that ``choose_clean_tree`` accepted. When this
    check runs, the code has already read the sealed seed. That one-time
    read cannot be undone, and for this reason the first guard runs before
    it. This check stops output from a run whose own provenance block would
    say ``dirty: true`` or name a different commit. ``main`` calls it after
    ``provenance.collect`` (or after a direct read for ``--report-only``),
    and before it makes the output directory. A development run (``checked``
    is None) is not checked.

    Parameters
    ----------
    checked : str or None
        The commit returned by ``choose_clean_tree``.
    commit, dirty : str or None, bool or None
        The second git read.

    Raises
    ------
    SeedRefusal
        If ``checked`` is a commit, and the second read has a different
        commit or is not clean. Not clean means a ``dirty`` that is not
        exactly False, an unreadable state included.
    """
    if checked is None:
        return
    if commit != checked or dirty is not False:
        raise SeedRefusal(
            "the git state changed after the check (the commit moved, the tree "
            "became dirty or git became unreadable); no sealed run on a "
            "changed tree"
        )


def choose_seed(
    args: argparse.Namespace,
    extras: list[str],
    registry_path: Path,
    ledger_path: Path = LEDGER_PATH,
) -> tuple[str, int]:
    """Choose the seed id and the master seed, or refuse the request.

    With the confirmatory flag and no ``--seed-id``, the id is ``CONF-1``.
    The id only names the commitment that the seed from the environment
    must agree with. Thus a seed and salt sealed under a different id are
    refused, and never run under the wrong id. The function never prints a
    seed value.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.
    extras : list[str]
        The tokens the parser did not recognize.
    registry_path, ledger_path : Path
        The seed registry and the ledger.

    Returns
    -------
    tuple[str, int]
        ``(seed_id, seed)``.

    Raises
    ------
    SeedRefusal
        For each of these requests:

        * a raw ``--seed``;
        * an unrecognized option, an abbreviation of a real option included
          (the refusal never prints the token);
        * an unexpected positional argument;
        * a development seed id that is not in the registry;
        * a development seed id that RQ5 holds out, if the RQ5 freeze does
          not exist;
        * the confirmatory flag with a ``--seed-id`` that is not ``CONF-n``;
        * a confirmatory request without the environment variables, or with
          a seed and salt that do not agree with the latest ledger
          commitment for the id.
    """
    if args.seed is not None:
        raise SeedRefusal(
            "a raw integer seed (--seed) is never accepted; use --seed-id DEV-n"
        )
    if extras:
        known = {
            name
            for action in build_parser()._actions
            for name in action.option_strings
        }
        names = sorted(
            {
                e.split("=", 1)[0] if e.split("=", 1)[0] in known else "<value>"
                for e in extras
                if e.startswith("-")
            }
        )
        what = (
            f"unrecognized option(s) {', '.join(names)} (abbreviations are "
            f"disabled)"
            if names
            else "unexpected positional argument(s)"
        )
        raise SeedRefusal(what)
    if args.confirmatory:
        sealed_id = (
            args.seed_id if args.seed_id is not None else CONFIRMATORY_SEED_ID
        )
        return sealed_id, confirmatory_seed(os.environ, ledger_path, sealed_id)
    seed_id = args.seed_id if args.seed_id is not None else DEFAULT_SEED_ID
    if seed_id in HELD_OUT_IDS:
        raise SeedRefusal(
            f"{seed_id} is held out for RQ5; run it from the tag rq5-freeze-2"
        )
    return seed_id, resolve_dev_seed(seed_id, load_registry(registry_path))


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
        refine_steps = choose_refine_steps(
            args
        )
        states_dump = choose_states_dump(
            args
        )
        # Clean tree and known commit (owner ruling B8).
        checked_commit = choose_clean_tree(
            args
        )
        seed_id, seed = choose_seed(args, extras, registry_path, ledger_path)
    except SeedRefusal as refusal:
        return _refuse(refusal.reason)

    config = with_seed(PRESETS[args.preset], seed_id, seed)
    if args.systems:
        config = dataclasses.replace(config, core_systems=tuple(args.systems))
    # The iteration budget is the only setting that a flag can change. The
    # value of the preset (15) is the study design.
    if (
        refine_steps is not None
    ):
        config = dataclasses.replace(
            config,
            estimator_refine_steps=refine_steps,
        )
    out_dir = args.out / config.name
    # Read the provenance once, before any output exists (LPC.PC.18,
    # provenance and determinism).
    if not args.report_only:
        clock = provenance.RunClock()
        block = provenance.collect(
            config,
            seed_id,
            sys.argv[1:] if argv is None else argv,
            clock,
        )
        # The one leaf that a dump run adds. A run without the dump does not
        # have it.
        if (
            states_dump
        ):
            block["states_dump"] = True
    # The second git read must agree with the first, before any output
    # (owner ruling B8).
    if (
        checked_commit is not None
    ):
        now = (
            (block["commit"], block["dirty"])
            if not args.report_only
            else provenance.git_state(provenance.ROOT)[:2]
        )
        try:
            check_tree_unchanged(checked_commit, *now)
        except SeedRefusal as refusal:
            return _refuse(refusal.reason)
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
        "config": provenance.config_record(config),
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
    results["provenance"] = provenance.finish(block, clock)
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
        return _refuse(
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
    probe_issues = provenance.probe_errors(block)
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
