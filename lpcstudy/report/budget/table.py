"""Put the rows of each uncertainty budget table together."""

from __future__ import annotations

from dataclasses import dataclass

from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE, Hypothesis
from lpcstudy.report.budget.cells import ROW_CELLS, BudgetCase
from lpcstudy.report.budget.methods import method_texts
from lpcstudy.report.budget.parts import interval_parts
from lpcstudy.report.budget.wording import (
    BUDGET_HEADING,
    CONDITIONAL_SENTENCE,
    H2A_ONE_NOTE,
    H3C_SENTENCE,
    INCLUDED,
    ITERATIVE_SENTENCE,
    LM_DEVELOPMENT_NOTE,
    LM_PROJECTION,
    NOT_ESTIMATED,
    ORACLE_INCLUDED,
    QOI_IDS,
    QOI_KEYS,
    QOI_TITLES,
    ROW_NAMES,
    WIDENING_SENTENCE,
)
from lpcstudy.report.coverage import COVERAGE_SEEDS_TEXT
from lpcstudy.report.interval_labels import (
    interval_label,
    role_level,
    row_level,
)

# The cases of one system: one for each interval part, or None if the
# system has no result for the quantity of interest.
SystemCases = list[BudgetCase] | None


@dataclass(frozen=True)
class _Interval:
    """Hold the interval settings of one hypothesis.

    Attributes
    ----------
    config : StudyConfig
        Configuration of the study.
    level : float
        Level of the interval (dimensionless).
    label : str
        The interval label, printed under the table.
    """

    config: StudyConfig
    level: float
    label: str


def seed_text(results: dict) -> str:
    """Return the kind and ID of the seed that produced the results.

    The seed ID comes from the provenance block. An ID that starts with
    ``DEV-`` gives ``DEVELOPMENT (DEV-n)``. Each other ID gives
    ``CONFIRMATORY (<id>)``. Without a seed ID, the text says that the seed
    is not recorded.
    """
    block = results.get("provenance")
    seed_id = block.get("seed_id") if isinstance(block, dict) else None
    if not isinstance(seed_id, str):
        return "seed not recorded (no provenance block)"
    kind = "DEVELOPMENT" if seed_id.startswith("DEV-") else "CONFIRMATORY"
    return f"{kind} ({seed_id})"


def _system_cases(qoi: str, system: dict, interval: _Interval) -> SystemCases:
    """Return the cases of a QoI in one system, or None without a result."""
    parts = interval_parts(qoi, system)
    if parts is None:
        return None
    return [
        BudgetCase(qoi, part, system, interval.config, interval.level)
        for part in parts
    ]


def _join_parts(labels: list[str], texts: list[str]) -> str:
    """Return one cell from the texts of the parts.

    If there is more than one part, each text has the label of its part.
    """
    if len(texts) == 1 and not labels[0]:
        return texts[0]
    return "; ".join(
        f"{label or 'all'}: {text}" for label, text in zip(labels, texts)
    )


def _system_cell(qoi: str, row: int, cases: SystemCases) -> tuple[str, str]:
    """Return the size text and the flag of one row for one system."""
    if cases is None:
        missing = f"no {QOI_KEYS[qoi]} result in these results"
        return NOT_ESTIMATED + missing, "not estimated"
    pairs = [ROW_CELLS[row](case) for case in cases]
    labels = [case.part.label for case in cases]
    return (
        _join_parts(labels, [size for size, _ in pairs]),
        _join_parts(labels, [flag for _, flag in pairs]),
    )


def _joined_flags(flags: dict[str, str]) -> str:
    """Return the flag of all systems, or one flag for each if they differ."""
    if len(set(flags.values())) == 1:
        return next(iter(flags.values()))
    return "; ".join(f"{system}: {flag}" for system, flag in flags.items())


def _table_row(qoi: str, row: int, cases: dict[str, SystemCases]) -> list[str]:
    """Return the cells of one row, without the "How estimated" cell.

    They are the source, its type, its size in each system, if the reported
    interval includes it, and its flag.
    """
    found = {s: _system_cell(qoi, row, case) for s, case in cases.items()}
    return [
        *ROW_NAMES[row],
        *(size.replace("|", "\\|") for size, _ in found.values()),
        ORACLE_INCLUDED[qoi] if row == 0 else INCLUDED[row],
        _joined_flags({s: flag for s, (_, flag) in found.items()}),
    ]


def _table(
    qoi: str, cases: dict[str, SystemCases], interval: _Interval
) -> list[str]:
    """Return the budget table of one QoI part: nine rows of error sources.

    ``cases`` gives the cases of each system, in report order.
    """
    lines = [
        f"### {QOI_TITLES[qoi]}",
        "",
        "| Source | Type | How estimated | "
        + " | ".join(f"Size: {s}" for s in cases)
        + " | Included in the reported interval? | "
        "Below 10% of the sampling half-width? |",
        "|" + "---|" * (3 + len(cases) + 2),
    ]
    methods = method_texts(qoi, interval.config, interval.level)
    for row, method in enumerate(methods):
        source, kind, *others = _table_row(qoi, row, cases)
        cells = [source, kind, method.replace("|", "\\|"), *others]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _table_notes(qoi: str, label: str, results: dict) -> list[str]:
    """Return the notes under the table of one QoI part.

    They are the interval label, the seed, the 10% rule, the conditions of
    the result, and the statements about the iterative error.
    """
    notes = [
        f"Interval label — {label}",
        f"Seed: {seed_text(results)}; the interval-procedure row: {COVERAGE_SEEDS_TEXT}.",
        WIDENING_SENTENCE,
        CONDITIONAL_SENTENCE,
    ]
    if qoi == "H2a(ii)":
        notes.append(H2A_ONE_NOTE)
    if qoi == "H3c":
        notes.append(H3C_SENTENCE)
    factor, sizes, own = LM_PROJECTION[qoi]
    notes += [
        ITERATIVE_SENTENCE,
        LM_DEVELOPMENT_NOTE.format(factor=factor, sizes=sizes, own=own),
    ]
    return [line for note in notes for line in ("", note)]


def _hypothesis_interval(
    row: Hypothesis, results: dict, config: StudyConfig
) -> _Interval:
    """Return the interval settings of one hypothesis.

    ``results`` gives the results of the listed systems, under ``systems``.
    The level is the stored one, which must be equal to the level of the
    role.
    """
    present = [s for s, r in results["systems"].items() if row.key in r]
    level = row_level(row, results, present) if present else role_level(row)
    return _Interval(config, level, interval_label(row, level, config))


def budget_lines(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the ``## Uncertainty budget`` section.

    Each primary QoI part has one table with nine rows. Under each table are
    its notes. Old results without a key do not cause an exception: the cell
    then gives the reason.
    """
    listed = {s: results["systems"][s] for s in systems}
    rows = {row.key: row for row in HYPOTHESIS_TABLE}
    lines = [
        BUDGET_HEADING,
        "",
        "One table per primary quantity of interest (H2a, H2b and H3c; the "
        "secondaries have no table yet). Each size is in the units of the QoI. "
        "Sampling is the half-width of the reported interval; the numerical "
        "rows are flagged against it.",
    ]
    for qoi in QOI_IDS:
        interval = _hypothesis_interval(
            rows[QOI_KEYS[qoi]], {"systems": listed}, config
        )
        cases = {s: _system_cases(qoi, r, interval) for s, r in listed.items()}
        lines += ["", *_table(qoi, cases, interval)]
        lines += _table_notes(qoi, interval.label, results)
    return lines
