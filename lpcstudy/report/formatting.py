"""Format numbers and intervals for a table."""

from __future__ import annotations

import json

import numpy as np


def format_number(value: float | None, digits: int = 3) -> str:
    """Format a number to ``digits`` significant digits.

    Return "n/a" for None or NaN.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}g}"


def format_interval(ci: list | None, digits: int = 3) -> str:
    """Format a stored interval as ``[lo, hi]``, or "n/a" for None."""
    if ci is None:
        return "n/a"
    return f"[{format_number(ci[0], digits)}, {format_number(ci[1], digits)}]"


def verdict_text(res: dict) -> str:
    """Return the verdict of a result, with its stored reason if it has one."""
    reason = f" ({res['reason']})" if res.get("reason") else ""
    return f"{res['verdict']}{reason}"


def table_cell(value: object) -> str:
    """Return one provenance value as the text of a Markdown table cell.

    None becomes "null", and a value that is not a string becomes JSON.
    Pipes are escaped, and newlines become spaces.
    """
    if value is None:
        return "null"
    text = value if isinstance(value, str) else json.dumps(value)
    return text.replace("|", "\\|").replace("\n", " ")


def yes_or_no(flag: bool) -> str:
    """Return "yes" or "NO". The capitals make a failed self-check stand out."""
    return "yes" if flag else "NO"
