"""Tests that the method package names no system and no study.

Reference: the rule of the owner (2026-12-25), "the lpc code itself should
contain no study or model-specific constructs". The patterns below state it
for the text of each file: code, comments and docstrings. Tolerance: none.

The patterns find names, not structure. A function that fits only one study
can pass, so a review of a change to ``lpc`` still has to ask that question.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

SYSTEM_NAMES = re.compile(
    r"lorenz|r[oö]ssler|chua|thomas|hindmarsh|hyper_?jha", re.IGNORECASE
)
STUDY_TERMS = re.compile(
    r"\bstudy\b|lpcstudy|preregist|confirmatory|docs/(agent|study|archive)"
    r"|\b(DEC|DEF|WU|NVVUQ|DEV|CONF)[-.]\d"  # records and seeds
    r"|\bH[1-6][a-e]\b|\bA[0-5]o?\b|\bV[1-7]\b"  # hypotheses, rules, checks
    r"|\bv[234]\b|Methods v\d",  # versions of the design documents
    re.IGNORECASE,
)


def found_terms(text: str) -> list[str]:
    """Return the system names and study terms in a text."""
    return [
        match.group()
        for pattern in (SYSTEM_NAMES, STUDY_TERMS)
        for match in pattern.finditer(text)
    ]


@pytest.mark.parametrize(
    "text",
    ["a Rössler orbit", "see DEC-0017", "the input of H2e", "Methods v2"],
)
def test_the_patterns_find_known_terms(text: str) -> None:
    """Each kind of term is found, so the next test can fail."""
    assert found_terms(text)


def test_the_method_names_no_system_and_no_study() -> None:
    """No module of ``lpc`` holds a system name or a study term."""
    terms = {
        str(path.relative_to(ROOT)): found_terms(path.read_text("utf-8"))
        for path in sorted((ROOT / "lpc").rglob("*.py"))
    }
    dirty = {name: words for name, words in terms.items() if words}
    assert dirty == {}
