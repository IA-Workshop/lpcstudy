"""Hold the code that the two rehearsal tools share (development use only).

The tools are ``tools/rehearsal_report.py`` and
``tools/rehearsal_diagnostics.py``. A *rehearsal* is a development run that
rehearses the full study. The tools read its saved results and print reports
that help the owner choose the sample sizes and block lengths of the full
study. A *development seed* has an ID of the form ``DEV-n``. The tools never
read a run of the sealed confirmatory seed.

This module holds the parts that the two tools must not change apart:

* the three exception classes, the ``Report`` collector and ``attempt``,
* the dump reader ``Dump``, and ``dig`` and ``fmt`` for the results tree,
* the seed and file helpers ``is_dev_id``, ``run_seed_id``, ``make_label``,
  ``find_results`` and ``load_results``,
* the JSON converter ``json_ready``, and the exit-code and schema constants.

A number that the tools cannot compute is reported as "not computable". It is
never replaced by a guess. The module draws no random numbers and imports
nothing from ``lpcstudy``. The reports of both tools match the golden files
in ``tests/unit/fixtures/golden_rehearsal/`` byte for byte.

Each tool keeps its own ``block_variance`` (a variance estimate for resampling
in blocks) and its own builders of the influence series, because the two
versions differ in substance. For example, the version in the report tool
refuses a non-finite entry and has a default block length. The version in the
diagnostics tool does neither. No decision yet fixes which behavior governs.

Exit codes of both tools: 0 if everything was computed and reproduced, 1 for
a MISMATCH (1 wins over 2), and 2 if anything was not computable.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Exit code for a MISMATCH: a recomputed value that does not reproduce its
# saved value.
EXIT_MISMATCH = 1
# Exit code if a quantity is not computable.
EXIT_INCOMPLETE = 2
# Accepted schema names of the per-state dump (see lpcstudy/dump.py).
SCHEMAS = ("lpcstudy.states/1", "lpcstudy.states/2", "lpcstudy.states/3")
# Interval level of the three primary hypotheses: 0.05 split over three
# (Bonferroni), v3, section 7 of docs/study/proposal_and_methods_v3.md
# (dimensionless).
PRIMARY_LEVEL = 1.0 - 0.05 / 3.0


class NotComputable(Exception):
    """Signal that a quantity cannot be formed from the given data.

    The tools never replace such a quantity by a number.
    """


class Missing(NotComputable):
    """Signal that a value or array for the computation is not in the file."""


class Refused(NotComputable):
    """Signal that the run is refused.

    Its seed ID is not a development ID, or its seed IDs disagree.
    """


@dataclass
class Report:
    """Hold the report lines, the problems found, and the numbers of a report.

    Attributes
    ----------
    lines : list of str
        The text of the report, in order.
    incomplete : list of str
        One entry per quantity that could not be computed (counts toward exit
        2).
    defects : list of str
        One entry per mismatch or other defect (counts toward exit 1).
    data : dict
        The numbers, for the ``--json`` output.
    """

    lines: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def say(self, text: str = "") -> None:
        """Add a line to the report."""
        self.lines.append(text)

    def nc(self, where: str, why: str) -> None:
        """Record and print a quantity that is not computable (exit 2)."""
        line = f"not computable: {where}: {why}"
        self.incomplete.append(line)
        self.lines.append("  " + line)

    def internal(self, where: str, exc: Exception) -> None:
        """Record and print an unexpected exception.

        The exception counts toward exit 2. It is never lost, and it never
        counts as a MISMATCH.
        """
        # Import here: only this error path needs the module.
        import traceback

        frame = traceback.extract_tb(exc.__traceback__)[-1]
        line = (
            f"INTERNAL ERROR: {where}: {type(exc).__name__}: {exc} "
            f"(at {Path(frame.filename).name}:{frame.lineno} in {frame.name})"
        )
        self.incomplete.append(line)
        self.lines.append("  " + line)

    def defect(self, text: str, label: str = "MISMATCH") -> None:
        """Record and print a mismatch, or another defect named by ``label``."""
        self.defects.append(text)
        self.lines.append(f"  {label}: " + text)

    def exit_code(self) -> int:
        """Return 1 for a mismatch, else 2 if a quantity is not computable.

        Returns
        -------
        int
            The exit code: 1, 2, or 0 if neither applies.
        """
        return (
            EXIT_MISMATCH
            if self.defects
            else (EXIT_INCOMPLETE if self.incomplete else 0)
        )


def attempt(rep: Report, where: str, fn: Callable, *args, **kwargs):
    """Call ``fn``, and if it fails, record the cause and return None.

    A ``NotComputable`` is recorded under ``where`` as "not computable". Any
    other exception is recorded as an INTERNAL ERROR (exit 2). In both cases
    the function returns None, so the rest of the report is still computed.

    Parameters
    ----------
    rep : Report
        The report that records the problems.
    where : str
        A short name of the step, printed with the problem.
    fn : callable
        The function to call, with ``*args`` and ``**kwargs``.

    Raises
    ------
    Refused
        If ``fn`` raises it. A refused run must stop.
    """
    try:
        return fn(*args, **kwargs)
    except Refused:
        raise
    except NotComputable as exc:
        rep.nc(where, str(exc))
        return None
    except Exception as exc:  # noqa: BLE001  (unexpected: reported, exit 2)
        rep.internal(where, exc)
        return None


class Dump:
    """Hold the per-state arrays of one system, from ``states/<system>.npz``.

    A run can dump per-state arrays, for example the errors of each
    forecaster at each test state. This class reads them by key. A dict with
    the same keys also works, so tests can build small dumps by hand.

    Attributes
    ----------
    source : str
        The file name or other origin, for error messages.
    """

    def __init__(self, arrays, source: str) -> None:
        """Store the archive or dict ``arrays`` and its ``source`` name."""
        self._arrays = arrays
        self.source = source

    @classmethod
    def load(cls, path: Path) -> Dump:
        """Open an archive from disk, with pickled Python objects refused."""
        return cls(np.load(path, allow_pickle=False), str(path))

    def close(self) -> None:
        """Close the archive (a plain dict has nothing to close)."""
        if hasattr(self._arrays, "close"):
            self._arrays.close()

    def has(self, key: str) -> bool:
        """Return True if the key is present."""
        return key in self._arrays

    def __getitem__(self, key: str) -> np.ndarray:
        """Return the array of ``key``.

        Raises
        ------
        Missing
            If the key is absent.
        """
        if key not in self._arrays:
            raise Missing(f"array {key!r} is not in {self.source}")
        return np.asarray(self._arrays[key])

    def scalar(self, key: str):
        """Return a 0-dimensional array as a plain Python number or string.

        Raises
        ------
        Missing
            If the key is absent.
        """
        return self[key].item()


def dig(tree: dict, *path: str):
    """Return the leaf at ``path`` in the results tree.

    Raises
    ------
    Missing
        If a key on the path is absent, a step is not a dict, or the leaf
        is None (a number that was not computed).
    """
    node = tree
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise Missing(f"results leaf {'/'.join(path)} is absent")
        node = node[key]
    if node is None:
        raise Missing(f"results leaf {'/'.join(path)} is null")
    return node


def fmt(x: float | None, digits: int = 4) -> str:
    """Format a number for a report line with ``digits`` significant digits.

    None prints as ``n/a``.
    """
    if x is None:
        return "n/a"
    return f"{x:.{digits}g}"


def is_dev_id(seed_id: object) -> bool:
    """Return True if a recorded seed ID has the development form ``DEV-n``."""
    return (
        isinstance(seed_id, str)
        and seed_id.startswith("DEV-")
        and seed_id[4:].isdigit()
    )


def run_seed_id(results: dict) -> str:
    """Return the seed ID of a run, or refuse the run.

    This check makes sure that the tools never read a run of the sealed
    confirmatory seed. The run is accepted if and only if:

    * ``config.seed_id`` and ``provenance.seed_id`` are both present,
    * they agree and have the form ``DEV-n``,
    * ``provenance.seed_kind`` is ``development``.

    Raises
    ------
    Refused
        In every other case.
    """
    cfg, prov = results.get("config"), results.get("provenance")
    if not isinstance(cfg, dict) or not isinstance(prov, dict):
        raise Refused(
            "refused: results.json has no config block or no provenance block"
        )
    ids = {
        "config.seed_id": cfg.get("seed_id"),
        "provenance.seed_id": prov.get("seed_id"),
    }
    for where, value in ids.items():
        if not is_dev_id(value):
            raise Refused(
                f"refused: {where} is {value!r}, "
                "not a development seed id DEV-n"
            )
    if ids["config.seed_id"] != ids["provenance.seed_id"]:
        raise Refused(f"refused: the recorded seed ids disagree: {ids}")
    if prov.get("seed_kind") != "development":
        raise Refused(
            f"refused: provenance.seed_kind is {prov.get('seed_kind')!r}, not "
            "'development'"
        )
    return str(ids["config.seed_id"])


def make_label(seed_id: str | None) -> str:
    """Return the DEVELOPMENT label line, with the seed ID of the run."""
    return (
        f"DEVELOPMENT ({seed_id}): conditional on one realization; "
        "not a hypothesis test"
    )


def find_results(path: Path) -> Path:
    """Return the ``results.json`` of a run, given the file or the directory.

    Raises
    ------
    NotComputable
        If the file does not exist.
    """
    target = path / "results.json" if path.is_dir() else path
    if not target.is_file():
        raise NotComputable(f"no results.json at {path}")
    return target


def load_results(path: Path) -> tuple[Path, dict, str]:
    """Read a run and return the file, the tree and its checked seed ID.

    Raises
    ------
    NotComputable
        If the file is absent, unreadable, or not a JSON object.
    Refused
        If the seed IDs fail the check of ``run_seed_id``.
    """
    target = find_results(path)
    try:
        results = json.loads(target.read_text())
    except (OSError, ValueError) as exc:
        raise NotComputable(f"{target} is unreadable: {exc}") from exc
    if not isinstance(results, dict):
        raise NotComputable(f"{target} does not hold a JSON object")
    return target, results, run_seed_id(results)


def json_ready(obj):
    """Return ``obj`` with NumPy values and non-finite floats made JSON-safe.

    NaN and infinity become None (JSON null). NumPy arrays become lists, and
    NumPy numbers become Python numbers.
    """
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
