"""Test ``lpcstudy.identifiers``: the identifier table and the v1 key map.

A *hypothesis id* (such as H2a or Q-N) names one hypothesis of the study
design, docs/study/proposal_and_methods_v3.md (v3). Earlier versions of the
design (v1, v2) used other ids for some hypotheses. ``identifiers`` holds the
one table of hypothesis ids, roles and pass rules that the rest of the code
reads. These tests make sure that the table says what the study documents
say. Every check is an exact comparison of strings, tuples or sets;
there is no tolerance. The references are the study documents, parsed here by
code that shares nothing with the module: ``docs/study/decision_log_lpc.md``
(the "v3 ID | v2 ID | Role" map and the correction table) and
``docs/study/proposal_and_methods_v3.md`` (section 2 tables, section 7
primaries).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from lpcstudy.identifiers import (
    HYPOTHESIS_TABLE,
    QOI_DECLARATIONS,
    QOI_FIELDS,
    V1_KEY_MAP,
    check_keys,
)

ROOT = Path(__file__).resolve().parents[2]
DECISION_LOG = ROOT / "docs" / "study" / "decision_log_lpc.md"
PROPOSAL = ROOT / "docs" / "study" / "proposal_and_methods_v3.md"
PACKAGE = ROOT / "lpcstudy"

# The v1 and v2 ids that left the code, matched as whole tokens. An id inside
# a longer alphanumeric token (a timestamp such as 20261011T165447Z) is not an
# id. See DEC-0026 item 7 (owner ratification of the stale-id rule) in
# docs/agent/records/decisions.md. The two lowercase prefixes keep their
# substring matching. Underscore is a separator, so ``H3d_median`` and
# ``kaplan_meier_T1`` are flagged.
STALE_ID = re.compile(
    r"(?<![A-Za-z0-9])(?:H1e|H1f|H2f|H3d|T1)(?![A-Za-z0-9])|h1e_|h1f_"
)
# The earlier regex without token anchors. The tests keep it to show that the
# whole-token rule loses no real match.
OLD_STALE_ID = re.compile(r"H1e|H1f|H2f|H3d|T1|h1e_|h1f_")


def unescape(text: str) -> str:
    """Remove Markdown escapes and bold markers from a table cell."""
    return (
        re.sub(r"\\([\\`*_{}\[\]()#+\-.!|<>])", r"\1", text)
        .replace("**", "")
        .strip()
    )


def table_rows(path: Path, header: str) -> list[list[str]]:
    """Return the cells of the Markdown table that starts with ``header``.

    The separator line is skipped.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split(" | ")])
    return rows


def test_rows_equal_the_decision_log_map() -> None:
    """The 14 rows ``(v3_id, v2_id, role)`` equal the decision-log map in order.

    The map is the "v3 ID | v2 ID | Role" block.

    Reference: the table in the decision log, parsed from the file. The log's
    role text for the gain bound is "gain bound, no pass/fail"; the table's role
    word for it is ``reported`` (the role list of the identifier table in
    ROADMAP.md). The test writes this one mapping out below.
    """
    parsed = [
        (v3, v2, "reported" if role.startswith("gain bound") else role)
        for v3, v2, role in table_rows(DECISION_LOG, "| v3 ID | v2 ID | Role |")
    ]
    assert len(parsed) == 14
    assert [(h.v3_id, h.v2_id, h.role) for h in HYPOTHESIS_TABLE] == parsed
    assert len({h.key for h in HYPOTHESIS_TABLE}) == 14
    assert [h.key for h in HYPOTHESIS_TABLE if h.key != h.v3_id] == [
        "gain_bound"
    ]


def test_v1_key_map_equals_the_correction_table() -> None:
    """``V1_KEY_MAP`` equals a hand copy of the correction table of the log.

    Reference: the "v1 / code | v3" table of the log's 10 October correction
    (lines 78 to 94), transcribed here by hand:

    * H1a became V7;
    * H1b to H1f shift down by one (H1f is Q-N);
    * H2a to H2d are kept;
    * the v1 gain bound H2e is "reported" (key ``gain_bound``);
    * H3b and T1 are dropped;
    * v1 H3c becomes H3b and v1 H3d becomes H3c.

    The row "-- | H2e (noise matching)" has no v1 key. The check also reads the
    log to make sure the transcribed v1 column is its v1 column.
    """
    transcription = {
        "H1a": "V7",
        "H1b": "H1a",
        "H1c": "H1b",
        "H1d": "H1c",
        "H1e": "H1d",
        "H1f": "Q-N",
        "H2a": "H2a",
        "H2b": "H2b",
        "H2c": "H2c",
        "H2d": "H2d",
        "H2e": "gain_bound",
        "H3a": "H3a",
        "H3b": None,
        "H3c": "H3b",
        "H3d": "H3c",
        "T1": None,
    }
    assert V1_KEY_MAP == transcription
    log_rows = table_rows(DECISION_LOG, "| v1 / code | v3 |")
    v1_ids = [
        i
        for row in log_rows
        if not row[0].startswith("—")
        for i in re.findall(r"\b(?:H\d[a-f]|T1)\b", row[0])
    ]
    assert sorted(v1_ids) == sorted(transcription)
    assert len(v1_ids) == len(set(v1_ids)) == 16


def test_criterion_text_is_the_v3_section_2_row() -> None:
    """Each ``criterion`` is ``"<statistic>; pass if <rule>"`` of its v3 row.

    The rows are in v3, section 2.

    Reference: the hypothesis tables of section 2 of the proposal and methods
    v3, parsed from the file (columns ID, Hypothesis, Statistic, Pass if; the
    markers ``**`` and the Markdown escapes removed; ``Q-N (estimate)`` is the
    id ``Q-N``). For the gain bound the reference is the sentence after the RQ3
    table. Tolerance: none (exact strings). The code follows the documents, so
    when the documents change, the table text changes with them.
    """
    text = PROPOSAL.read_text(encoding="utf-8")
    section = text[
        text.index("## 2. Research questions") : text.index(
            "## 3. Mathematical"
        )
    ]
    expected = {}
    for line in section.splitlines():
        if line.startswith("|") and not line.startswith(("| ID", "| ---")):
            ident, _, statistic, rule = [
                unescape(c) for c in line.strip().strip("|").split(" | ")
            ]
            expected[ident.replace(" (estimate)", "")] = (
                f"{statistic}; pass if {rule}"
            )
    (sentence,) = [
        line for line in section.splitlines() if line.startswith("The hybrid's")
    ]
    expected["(reported)"] = unescape(sentence)
    assert len(expected) == 14
    assert {h.v3_id: h.criterion for h in HYPOTHESIS_TABLE} == expected


def test_primaries_and_roles() -> None:
    """The primaries are H2a, H2b and H3c; the roles are the four allowed words.

    Reference: v3 section 7 (the three primary endpoints are H2a, H2b and H3c,
    at level 1 - 0.05/3) and the role list of the identifier table in
    ROADMAP.md (roles primary, secondary, estimate, reported), written out
    here.
    """
    assert {h.v3_id for h in HYPOTHESIS_TABLE if h.role == "primary"} == {
        "H2a",
        "H2b",
        "H3c",
    }
    assert {h.role for h in HYPOTHESIS_TABLE} <= {
        "primary",
        "secondary",
        "estimate",
        "reported",
    }
    assert [
        h.v3_id for h in HYPOTHESIS_TABLE if h.role in ("estimate", "reported")
    ] == ["Q-N", "(reported)"]


def test_pending_names_the_roadmap_rows() -> None:
    """``pending`` marks only the gain bound as an incomplete statistic.

    Reference: the ROADMAP.md rows of the hypothesis statistics, read by hand,
    and DEC-0016 O2 (the gain-bound row) in docs/agent/records/decisions.md.
    The code implements those statistics, and it decides H2d by its interval.
    See DEC-0011 O4 (H2d by its interval) in the same file. Thus H2d is not
    pending.

    The gain bound is reported with no bar. Two items of the concordance,
    D-21(b) and (c) (the covariance screen at every horizon and the P1
    subset), have no ROADMAP row. The gain bound stays pending on that gap,
    named in words (amendments note, section 11). The owner opens the row.
    Thus the report still marks it "computed with the v1 statistic". The
    test expects exactly one row with one marker.
    """
    pending = {h.v3_id: h.pending for h in HYPOTHESIS_TABLE if h.pending}
    assert list(pending) == ["(reported)"] and len(pending["(reported)"]) == 1
    assert "gain-bound screen row" in pending["(reported)"][0]
    assert "amendments note section 11" in pending["(reported)"][0]


def test_no_stale_identifier_in_the_package() -> None:
    """Only ``identifiers`` holds a v1 or v2 id as a name or a string constant.

    Why: an old identifier left in the code would silently label a result with a
    retired hypothesis name.

    Reference: the ROADMAP.md search pattern of the identifier table
    (``H1e|H1f|H2f|H3d|T1``, ``h1e_|h1f_``), applied to the syntax tree (names,
    attributes, function and argument names, string constants including
    docstrings). Every string constant that is exactly an identifier (``H1a``
    ... ``Q-N``, ``T1``) must be a ``key`` of the table. Stale ids match as
    whole tokens (``STALE_ID``; the cases below pin what it flags), so a
    timestamp such as ``20261011T165447Z`` is not a stale ``T1``.
    """
    keys = {h.key for h in HYPOTHESIS_TABLE}
    stale = STALE_ID
    exact = re.compile(r"^(H\d[a-f]|Q-N|T1)$")
    found = []
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name == "identifiers.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.append(node.name)
            elif isinstance(node, ast.arg):
                names.append(node.arg)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.append(node.value)
                if exact.match(node.value) and node.value not in keys:
                    found.append((path.name, "not a table key", node.value))
            found += [
                (path.name, "stale", n[:60]) for n in names if stale.search(n)
            ]
    assert found == []


def test_check_keys_accepts_table_keys_and_refuses_stale_ids() -> None:
    """``check_keys`` accepts table and ordinary keys, and refuses v1 or v2 ids.

    It accepts the 14 table keys, ``V7`` and ordinary keys.

    Reference: the decision-log map. The ids that left the code are the v1/v2
    ids that are not v3 keys: H1e, H1f, H2f, H3d, T1 (and a made-up H9f of the
    same shape). Tolerance: none (exact): ``ValueError`` naming the keys.
    """
    fine = {h.key: 1 for h in HYPOTHESIS_TABLE} | {
        "V7": 1,
        "scores": 2,
        "H2a_median_range": 3,
    }
    check_keys(fine)
    for stale in ("H1e", "H1f", "H2f", "H3d", "T1", "H9f"):
        with pytest.raises(ValueError, match=stale):
            check_keys({"H1a": 1, stale: 2})


def test_declarations_cover_the_table_keys_with_nonempty_fields() -> None:
    """``QOI_DECLARATIONS`` has the table keys, each with five non-empty fields.

    A quantity of interest (QOI) declaration states what each result means.

    The fields are the ones listed in ``QOI_FIELDS``.

    Reference: ``HYPOTHESIS_TABLE`` (the keys) and the five QOI fields of the
    VVUQ profile, docs/agent/governance/LVL1-profile-NVVUQ.md: definition,
    units and conventions, error that would change a decision, decision
    informed, and status. The criterion is the text of the table. Tolerance:
    none (exact set and string checks).
    """
    assert set(QOI_DECLARATIONS) == {row.key for row in HYPOTHESIS_TABLE}
    assert len(QOI_DECLARATIONS) == 14
    assert QOI_FIELDS == (
        "definition",
        "units",
        "decision_error",
        "decision",
        "status",
    )
    for key, declared in QOI_DECLARATIONS.items():
        assert set(declared) == set(QOI_FIELDS), key
        assert all(text.strip() for text in declared.values()), key


# (text, is_flagged). Hand-written: a standalone token IS flagged; the same
# letters inside a longer alphanumeric token (a timestamp, a longer word) are
# not.
STALE_CASES = [
    ("T1", True),
    (" T1 ", True),
    ("T1,", True),
    ("(T1)", True),
    ("inventory row T1", True),
    ("kaplan_meier T1", True),
    ("kaplan_meier_T1", True),
    ("H1e", True),
    ("H1f", True),
    ("H2f", True),
    ("H3d", True),
    ("H3d_median", True),
    ("use H2f.", True),
    ("h1e_x", True),
    ("h1f_y", True),
    ("key=H1e;", True),
    ("20261011T165447Z", False),
    ("slow-20261011T165447Z.log", False),
    ("xT1", False),
    ("T10", False),
    ("kaplan_meierT1", False),
    ("H1ex", False),
    ("ABH3d", False),
    ("H2a", False),
    ("H1a", False),
    ("kaplan_meier", False),
    ("", False),
]


def token_reference(text: str) -> bool:
    """Return True if a text holds a stale id, by an independent rule.

    The rule shares no code with ``STALE_ID``.

    The rule splits the text into alphanumeric tokens and looks for a stale id
    among them, or for one of the two lowercase prefixes.
    """
    stale_ids = {"H1e", "H1f", "H2f", "H3d", "T1"}
    return (
        any(token in stale_ids for token in re.findall(r"[A-Za-z0-9]+", text))
        or "h1e_" in text
        or "h1f_" in text
    )


def test_stale_id_regex_matches_whole_tokens_only() -> None:
    """``STALE_ID`` flags a standalone stale id, not one in a longer token.

    Reference: the hand-written ``STALE_CASES`` (a timestamp
    ``20261011T165447Z`` is not ``T1``; a standalone ``T1`` is, including
    ``kaplan_meier T1``), and ``token_reference``, a token split on
    non-alphanumerics that shares no code with the regex. Tolerance: none (exact
    booleans). The whole-token rule removes a false positive. It does not
    loosen the purpose of the test.
    """
    for text, flagged in STALE_CASES:
        assert bool(STALE_ID.search(text)) is flagged, text
        assert token_reference(text) is flagged, text


def test_stale_id_regex_loses_nothing_real() -> None:
    """Each real stale id that the earlier regex flagged is still flagged.

    Reference: the v1/v2 ids of the decision-log correction (H1e, H1f, H2f, H3d,
    T1) and the two lowercase prefixes, each in the contexts the package can
    hold (a bare string, a docstring phrase, a dict key, a function-name stem, a
    trailing punctuation mark). The two regexes can differ only on a string
    whose old match lay inside a longer alphanumeric token: on the case table
    the difference is exactly the strings below. Tolerance: none (exact sets).
    """
    real = []
    for ident in ("H1e", "H1f", "H2f", "H3d", "T1"):
        real += [
            ident,
            f" {ident} ",
            f"{ident}.",
            f"({ident})",
            f"row {ident}, per v1",
            f"{ident}_median",
            f"'{ident}'",
            f"{ident}\n",
        ]
    real += ["h1e_ratio", "h1f_slope", "def h1e_check", "x.h1f_"]
    for text in real:
        assert OLD_STALE_ID.search(text) and STALE_ID.search(text), text
    texts = [text for text, _ in STALE_CASES] + real
    differing = {
        t
        for t in texts
        if bool(OLD_STALE_ID.search(t)) != bool(STALE_ID.search(t))
    }
    assert differing == {
        "20261011T165447Z",
        "slow-20261011T165447Z.log",
        "xT1",
        "T10",
        "kaplan_meierT1",
        "H1ex",
        "ABH3d",
    }
    assert all(
        not STALE_ID.search(t) and OLD_STALE_ID.search(t) for t in differing
    )


def test_stale_id_regex_mutants_are_caught() -> None:
    """A weaker or stricter ``STALE_ID`` gives a wrong verdict on a case.

    Reference: ``STALE_CASES``. Each mutant is built from ``STALE_ID.pattern``
    by one edit: drop the lookbehind, drop the lookahead, drop the ``T1`` or the
    ``H3d`` alternative, drop the ``h1f_`` prefix, or require whitespace
    boundaries. Expected: the mutant text differs from the pattern (the edit
    applied) and at least one case gets a verdict other than the hand-written
    one, so the table fails if the regex is changed in any of these ways.
    Tolerance: none (exact).
    """
    pattern = STALE_ID.pattern
    mutants = {
        "no lookbehind": pattern.replace("(?<![A-Za-z0-9])", ""),
        "no lookahead": pattern.replace("(?![A-Za-z0-9])", ""),
        "no T1": pattern.replace("|T1", ""),
        "no H3d": pattern.replace("|H3d", ""),
        "no h1f_ prefix": pattern.replace("|h1f_", ""),
        "whitespace boundaries": pattern.replace(
            "(?<![A-Za-z0-9])",
            r"(?<!\S)",
        ).replace("(?![A-Za-z0-9])", r"(?!\S)"),
    }
    for name, text in mutants.items():
        assert text != pattern, name
        regex = re.compile(text)
        wrong = [
            case
            for case, flagged in STALE_CASES
            if bool(regex.search(case)) is not flagged
        ]
        assert wrong, f"mutant '{name}' passes the case table"
