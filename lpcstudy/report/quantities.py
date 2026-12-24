"""List the quantities of interest that a report must give."""

from __future__ import annotations

from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE, QOI_DECLARATIONS
from lpcstudy.report.interval_labels import (
    PRIMARY_LEVEL,
    SECONDARY_LEVEL,
    level_text,
)

# Declaration table of the quantities of interest.

# Columns of the declaration table: the five items that NVVUQ.3 (QoI
# declaration) requires, and the status that NVVUQ.22 (reported QoIs)
# requires.
QOI_COLUMNS = (
    "ID",
    "Definition",
    "Units and conventions",
    "Criterion",
    "Decision-relevant error",
    "Decision informed",
    "Confirmatory or exploratory",
)


def general_label(config: StudyConfig) -> str:
    """Return one label for the intervals in the criteria column.

    The criteria of the QoI table name intervals. This label tells, one
    time, how all of them were made. The rules are in v3, section 7.
    """
    block, resamples = config.bootstrap_block, config.bootstrap_resamples
    return (
        "Intervals named in the criteria column — procedure: moving-block "
        f"bootstrap percentile interval, blocks of {block} consecutive states "
        f"in time order, B = {resamples}; level: {level_text(PRIMARY_LEVEL)} "
        f"for H2a, H2b and H3c, {level_text(SECONDARY_LEVEL)} for every other "
        f"row; dependence: kept within a block of {block}, none assumed beyond "
        "it; multiplicity: Bonferroni over the three primaries, "
        "intersection–union across systems, Holm within H3a, none for the "
        "secondaries. The labels of each row are under the verdict table."
    )


def _escape(text: str) -> str:
    """Escape pipes and replace newlines, so that text fits in one cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def qoi_declaration_lines(config: StudyConfig) -> list[str]:
    """Return the ``## Quantities of interest`` section.

    The section has one row for each row of the hypothesis table. The
    criterion column is ``row.criterion`` word for word. The other cells come
    from ``identifiers.QOI_DECLARATIONS[row.key]``.

    Parameters
    ----------
    config : StudyConfig
        Source of the bootstrap settings in the label at the end.

    Returns
    -------
    list[str]
        Markdown lines: the heading, one sentence, the table, and the label.

    Raises
    ------
    KeyError
        If a table row has no declaration. A QoI is never reported without
        a declaration.
    """
    lines = [
        "## Quantities of interest (NVVUQ.3)",
        "",
        "Every row of the identifier table is declared with its definition, "
        "units, criterion, the error that would change the decision, and the "
        "decision it informs (NVVUQ.3), and with its status (NVVUQ.22). Time "
        "is in observation steps (1 Lyapunov time = 30 steps), noise ρ is a "
        "fraction of σ_x, latent states are whitened, and errors are measured "
        "against the noise-free truth.",
        "",
        "| " + " | ".join(QOI_COLUMNS) + " |",
        "|" + "---|" * len(QOI_COLUMNS),
    ]
    for row in HYPOTHESIS_TABLE:
        declared = QOI_DECLARATIONS[row.key]
        cells = [
            row.v3_id,
            declared["definition"],
            declared["units"],
            row.criterion,
            declared["decision_error"],
            declared["decision"],
            declared["status"],
        ]
        lines.append("| " + " | ".join(_escape(cell) for cell in cells) + " |")
    lines += ["", general_label(config)]
    return lines
