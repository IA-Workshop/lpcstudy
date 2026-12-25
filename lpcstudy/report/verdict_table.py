"""Combine the verdicts of the systems, and print the verdict table."""

from __future__ import annotations

from collections.abc import Callable

from lpcstudy.acceptance import V3_SYSTEMS
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.identifiers import (
    HYPOTHESIS_TABLE,
    Hypothesis,
    check_keys,
)
from lpcstudy.report.clip_tables import clip_cells
from lpcstudy.report.extension import EXTENSION_SYSTEMS, PER_SYSTEM_VERDICT
from lpcstudy.report.key_numbers import (
    gain_bound_numbers,
    h1a_numbers,
    h1b_numbers,
    h1c_numbers,
    h1d_numbers,
    h2a_numbers,
    h2b_numbers,
    h2c_numbers,
    h2d_numbers,
    h2e_numbers,
    h3a_numbers,
    h3b_numbers,
    h3c_numbers,
    qn_numbers,
)
from lpcstudy.statistics.verdicts import overall_verdict


def _hypothesis_text(row: Hypothesis, computed: bool = True) -> str:
    """Return the report text of one row of the hypothesis table.

    The text is a role mark for a primary hypothesis, then the v3
    criterion. A pending row also gets a note.

    Parameters
    ----------
    row : Hypothesis
        The row of ``identifiers.HYPOTHESIS_TABLE``.
    computed : bool, optional
        False for a row with no result. Its note then says "not computed",
        not "computed with the v1 statistic".

    Returns
    -------
    str
        The text of the "Hypothesis" column.
    """
    text = ("[primary] " if row.role == "primary" else "") + row.criterion
    if row.pending:
        until = ", ".join(row.pending)
        text += (
            f" [computed with the v1 statistic until {until}]"
            if computed
            else f" [not computed until {until}]"
        )
    return text


# Text of the "Hypothesis" column for each row key of the table.
HYPOTHESES: dict[str, str] = {
    row.key: _hypothesis_text(row) for row in HYPOTHESIS_TABLE
}

# Flag of the verdict of one system in the verdict table.
FLAGS = {"pass": "PASS", "fail": "FAIL", "inconclusive": "INCONCLUSIVE"}
# Overall word of a row with no pass or fail bar (the gain bound).
REPORTED_VERDICT = "reported (no pass/fail)"


def _require_current_keys(system: str, result: dict) -> None:
    """Raise if the results of a system use the keys of an older schema.

    The check comes before the code reads a flag. Thus a results file from
    before v3 is never relabeled.

    Raises
    ------
    ValueError
        If a key has the form of a hypothesis key, but is not in the
        identifier table (v1 keys).
    """
    try:
        check_keys(result)
    except ValueError as stale:
        raise ValueError(
            f"results of system {system} use identifiers of a schema older "
            f"than WU-0002.2 (v1 keys); regenerate them with a new "
            f"run: {stale}"
        ) from None


def _estimate_entry(found: dict[str, dict]) -> dict:
    """Return the entry of an estimate (Q-N): a reading, not a verdict.

    ``found`` gives the result of the row for each system. See v3, section
    7.
    """
    readings = {
        s: result[result["primary"]]["logit_w_interior"]["reading"]
        for s, result in found.items()
    }
    return {"by_system": readings, "verdict": "estimate (read, no pass/fail)"}


def _reported_entry(found: dict[str, dict]) -> dict:
    """Return the entry of the gain bound, which has no bar (v3 section 2)."""
    return {
        "by_system": {s: "reported" for s in found},
        "verdict": REPORTED_VERDICT,
    }


def _decided_entry(key: str, found: dict[str, dict], extension: bool) -> dict:
    """Return the entry of a row that each system passes, fails or neither.

    ``overall_verdict`` combines the three v3 systems. An extension run has
    other systems, so its entry has ``PER_SYSTEM_VERDICT`` instead, and no
    ``missing_systems``.

    Raises
    ------
    ValueError
        If a system has no valid ``verdict`` (an older schema that stored a
        boolean ``pass``). Nothing is relabeled.
    """
    by_system = {s: result.get("verdict") for s, result in found.items()}
    stale = [s for s, verdict in by_system.items() if verdict not in FLAGS]
    if stale:
        raise ValueError(
            f"result {key} of system(s) {stale} has no verdict "
            "(pass, fail or inconclusive): written before WU-0002.9; "
            "regenerate it with a new run"
        )
    if extension:
        return {"by_system": by_system, "verdict": PER_SYSTEM_VERDICT}
    overall, missing = overall_verdict(by_system)
    return {
        "by_system": by_system,
        "verdict": overall,
        "missing_systems": missing,
    }


def _is_extension_run(systems: list[str]) -> bool:
    """Return True for a run of known systems with an extension system.

    Any other system name goes to ``overall_verdict``, which raises.
    """
    return any(s in EXTENSION_SYSTEMS for s in systems) and all(
        s in V3_SYSTEMS or s in EXTENSION_SYSTEMS for s in systems
    )


def verdicts(results: dict, config: StudyConfig) -> dict:
    """Combine the system verdicts into one verdict for each table row.

    A row is supported only if all three v3 systems pass, and not supported
    if a system fails. Otherwise it is inconclusive. Thus a run of one
    system never reads "supported". See DEC-0016 O1 (overall verdict) in
    docs/agent/records/decisions.md. The validation gate changes no verdict.

    Returns
    -------
    dict
        For each row with a result: ``by_system``, ``verdict``, and
        ``missing_systems`` for a decided row.

    Raises
    ------
    KeyError
        If a row has a result in some systems but not in all of them.
    ValueError
        If the results have an older schema, or an unknown system.
    """
    systems = [s for s in config.core_systems if s in results["systems"]]
    for s in systems:
        _require_current_keys(s, results["systems"][s])
    out = {}
    for row in HYPOTHESIS_TABLE:
        if not any(row.key in results["systems"][s] for s in systems):
            # No result in any system. write_markdown lists the row.
            continue
        found = {s: results["systems"][s][row.key] for s in systems}
        if row.role == "estimate":
            out[row.key] = _estimate_entry(found)
        elif row.role == "reported":
            out[row.key] = _reported_entry(found)
        else:
            out[row.key] = _decided_entry(
                row.key, found, extension=_is_extension_run(systems)
            )
    return out


_KEY_NUMBERS: dict[str, Callable[[dict], str]] = {
    "H1a": h1a_numbers,
    "H1b": h1b_numbers,
    "H1c": h1c_numbers,
    "H1d": h1d_numbers,
    "Q-N": qn_numbers,
    "H2a": h2a_numbers,
    "H2b": h2b_numbers,
    "H2c": h2c_numbers,
    "H2d": h2d_numbers,
    "gain_bound": gain_bound_numbers,
    "H2e": h2e_numbers,
    "H3a": h3a_numbers,
    "H3b": h3b_numbers,
    "H3c": h3c_numbers,
}
"""The formatter of each hypothesis-table key: it only formats stored numbers."""


def _key_number(key: str, res: dict) -> str:
    """Return a one-line summary of the numbers of one result of one system.

    Each hypothesis reports different numbers, so the function has one
    branch for each table key. Each branch only formats stored numbers.

    Parameters
    ----------
    key : str
        The hypothesis-table key, for example ``"H1b"`` or ``"Q-N"``.
    res : dict
        The results of one system. It holds the result at ``key``.

    Returns
    -------
    str
        The text of one cell of the verdict table, or "" for an unknown
        key.
    """
    result = res[key]
    formatter = _KEY_NUMBERS.get(key)
    return "" if formatter is None else formatter(result)


def verdict_rows(
    results: dict, systems: list[str], with_clip: bool
) -> list[str]:
    """Return the rows of the verdict table, one for each hypothesis row.

    A row without a result shows "n/a: no result". It is never dropped.
    """
    rows = []
    ver = results["verdicts"]
    for row in HYPOTHESIS_TABLE:
        if row.key not in ver:
            cells = ["n/a: no result" for _ in systems]
            rows.append(
                f"| {row.v3_id} | {_hypothesis_text(row, computed=False)} | "
                + " | ".join(cells)
                + " | no result |"
                + (" n/a |" if with_clip else "")
            )
            continue
        cells = []
        for s in systems:
            numbers = _key_number(row.key, results["systems"][s])
            if row.role == "estimate":
                cells.append(f"{ver[row.key]['by_system'][s]}: {numbers}")
            elif row.role == "reported":  # no bar, so no flag
                cells.append(numbers)
            else:
                flag = FLAGS[ver[row.key]["by_system"][s]]
                cells.append(f"{flag}: {numbers}")
        missing = ver[row.key].get("missing_systems")
        overall = ver[row.key]["verdict"] + (
            f" (missing: {', '.join(missing)})" if missing else ""
        )
        rows.append(
            f"| {row.v3_id} | {HYPOTHESES[row.key]} | "
            + " | ".join(cells)
            + f" | {overall} |"
            + (
                f" {clip_cells(results, systems, row.key)} |"
                if with_clip
                else ""
            )
        )
    return rows
