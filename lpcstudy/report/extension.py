"""Adapt the text of a report on the additional systems."""

from __future__ import annotations

# Systems outside the three v3 systems. See DEC-0037 (extension program)
# in docs/agent/records/decisions.md. A run with one of them reports only
# the verdict of each system. It does not apply the overall word of the v3
# decision rule (statistics.overall_verdict, an intersection-union test
# over the three v3 systems). Systems added after the freeze would change
# the error rates of that test (specification note 2026-10-20, section 5).
EXTENSION_SYSTEMS: tuple[str, ...] = (
    "rossler_hyper",
    "lorenz63_r166",
    "rossler_z",
    "hindmarsh_rose",
    "hyper_jha",
    "lorenz96_4",
    "lorenz84",
    "thomas",
)
# Overall word of a decided row in an extension run. It cannot be read as
# "supported" or "not supported".
PER_SYSTEM_VERDICT = "per-system only"
# Note under the introduction of the report of an extension run.
EXTENSION_NOTE = (
    "Extension run (DEC-0037, DEVELOPMENT: not a hypothesis test): this run "
    "includes system(s) outside the three v3 systems, so it reports "
    "per-system verdicts only and no overall verdict. The sentence above on "
    "*supported* and *not supported* does not apply, and nothing here bears "
    "on the overall verdicts of the sealed study."
)


# Report text that is wrong or misleading for systems outside the three v3
# systems, as (old, new) pairs. Each old text must occur in the report. A
# missing pattern raises, so a change of the report text cannot pass
# unseen. Only an extension run gets these changes, so the report of a v3
# run does not change.
EXTENSION_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "(18.47 for dof 4)",
        "(18.47 for dof 4, 16.27 for dof 3: the dof of a system is D − m, "
        "listed in the table)",
    ),
    (
        "the three systems are mathematical models",
        "the systems of this run are mathematical models",
    ),
    (
        "exact model, three systems, scalar observable",
        "exact model, the systems of this run, scalar observable",
    ),
    (
        "(DEVELOPMENT (DEV-0) against the v1 pilot, M5);",
        "(DEVELOPMENT (DEV-0) against the v1 pilot, M5; calibrated on the "
        "three v3 systems, not established for the extension systems);",
    ),
    (
        "and three systems (this QoI:",
        "and the three v3 systems, not the extension systems (this QoI, on "
        "the v3 systems:",
    ),
)
# Starts of the lines about Chua. An extension run without Chua drops them.
CHUA_ONLY_PREFIXES = (
    "Chua at the study's own parameters",
    "| chua, memo parameter set",
)


def extension_text(lines: list[str], systems: list[str]) -> list[str]:
    """Return the lines of an extension report, with the v3-only text fixed.

    The function applies ``EXTENSION_REPLACEMENTS``. If Chua is not in the
    run, it also drops the Chua paragraph and the Chua memo row of the
    Lyapunov section.

    Parameters
    ----------
    lines : list[str]
        The report lines.
    systems : list[str]
        The systems of the run.

    Returns
    -------
    list[str]
        A new list of the fixed lines.

    Raises
    ------
    ValueError
        If an old text does not occur, because the report text changed.
    """
    out = list(lines)
    for old, new in EXTENSION_REPLACEMENTS:
        hits = sum(line.count(old) for line in out)
        if hits == 0:
            raise ValueError(
                f"extension text pattern not found in the report: {old!r}"
            )
        out = [line.replace(old, new) for line in out]
    if "chua" not in systems:
        out = [ln for ln in out if not ln.startswith(CHUA_ONLY_PREFIXES)]
    return out


def extension_note_lines(results: dict) -> list[str]:
    """Return a blank line and the note of an extension run, or ``[]``.

    The note is added if a stored verdict is ``PER_SYSTEM_VERDICT``. Thus
    the report of a run of the three v3 systems does not change.
    """
    stored = results.get("verdicts", {})
    if any(v.get("verdict") == PER_SYSTEM_VERDICT for v in stored.values()):
        return ["", EXTENSION_NOTE]
    return []
