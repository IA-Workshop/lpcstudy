#!/usr/bin/env python3
"""Build and check the preliminary findings document (WU-0020).

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
asks whether four local predictability conditions decide how to blend an
analog forecaster (CP) with a physics-based forecaster (PLP). When the
sealed confirmatory run finishes, the owner and the student need one short,
honest document that says what came out. This tool writes that document
from the stored results. Then it proves that the document says nothing
else.

Terms. The *official run* is the CPU run of the sealed seed. The
*cross-check* is a GPU run of the same seed. A *leaf* is one value of a
results file, found by its ``/``-separated path in the JSON tree. The
*trace* file has one row for each value that the document quotes, with its
source, leaf path and position. The ``compare_runs`` text compares the two
runs. Its *TD report* gives, for each primary part, a z value from the
difference of the two estimates. A *verdict word* is a stored string such
as "pass", "supported" or a reading. The *validation gate* is the set of
validation checks of a system. Its stored result is ``gate_pass``.

The tool has four commands:

* ``render`` reads the official ``results.json`` (with the ``RESULTS.md``
  next to it), the cross-check ``results.json`` and the ``compare_runs``
  text. It fills the template ``tools/findings/preliminary.template.md``.
  It writes the document, the trace file, a ``sources.json`` file and three
  figures. ``sources.json`` holds the paths, the SHA-256 hashes, the
  manifest hashes and the release reference. The figures are F1 (forest
  plot of the primary parts), F2 (forest plot of the secondary parts) and
  F3 (cross-check).
* ``check`` reads the sources again, checks their hashes, and renders the
  document again from the start. Rendering is deterministic, so the new
  text must equal the document byte for byte. Any other edit fails, also
  an edited sentence or a swapped figure. The exceptions are the two *free
  slots*: the body of section 11 (the words of the student), and dated
  lines appended to section 9 (``- YYYY-MM-DD: text``, a real date not
  before the end of the run).
* ``appendix`` writes the development appendix as its own document.
* ``promote`` writes a copy of the document without the pre-promotion
  labels.

Free-slot rules. The threat model is an accidental misstatement by a
student, not a hostile author. The owner reads every claim in the free
slots, and so does the reviewer of the sealed-run document (WU-0020.8 in
ROADMAP.md). The tool normalizes each line once before the checks. It
applies NFKC. It cuts ``*``, ``_`` and the backtick before it matches
words, stems and brackets, so it finds ``__CONFIRMATORY__``,
``PRO*MOTED*`` and ``un_promoted``. It cuts a leading ``>`` and list marks
before the heading tests. It refuses a line that holds one of these:

* an invisible format character (Unicode category Cf), an HTML entity
  ``&...;``, or an HTML tag or comment.
* a letter outside the Latin script ("Rössler" passes, a Cyrillic
  look-alike does not).
* a numeric character of any kind. Write numbers as words. Only the 14
  hypothesis names such as H2a are allowed.
* a heading: a ``#`` line, or a line underlined by a line of only ``=`` or
  ``-``, also inside a quote or a list item.
* a bracketed capitalized token ``[...]`` with any inner text, fullwidth
  brackets included.
* a dated line later than the day ``check`` runs (``date.today()``), or
  earlier than the end of the official run.
* a word of ``banned_phrases`` or ``free_slot_refused`` (whole words, case
  ignored: promoted, pre-registered, provisional, verified, gate and
  others).
* a word that begins with a stem of ``free_slot_stems`` in
  ``design_constants.json``: prove, provin, confirm, signific, demonstrat,
  breakthrough, gate, gating, provision, promot, unpromot, verif, unverif,
  pre-regist, preregist, developm, preliminar. Thus the tool refuses
  proved, confirmed, significantly, gates, provisionally and promotion.

Limits of the free-slot rules. Number words ("forty-two"), words split by
a hyphen or a space ("pro-moted"), mid-word forms ("unconfirmed",
"disproved") and claims in other words cannot be detected. A real date is
a small channel for a number. A student will hit these false positives,
and each refusal message names its rule:

* the words "provenance", "province", "proverb", "proven", "gateway",
  "gated", "development", "verify", "verification", "confirm",
  "demonstrates", "preliminary", "promote" and "significant".
* a Markdown link with a capitalized label, such as
  ``[Lorenz attractor](...)``.
* a checked task box ``[X]``.
* a line followed by a line of a single ``-``.
* a letter that is not Latin (Greek mu).

Reword the line, or ask the owner.

The tool only reads and formats. It computes no statistic and no verdict.
A verdict word in the document is the string stored in the results file,
and the tool compares no interval with a band. The figures draw the stored
estimates and interval endpoints as they are. Constants of the v3 design
(bands, levels, bars) come from ``tools/findings/design_constants.json``,
each with its v3 section. The tool imports and changes nothing in
``lpcstudy/``.

Release guard (an owner checkpoint). A results file is a development run
(``seed_kind`` development, ``seed_id`` starting ``DEV-``, no CONFIRMATORY
in the label) or a confirmatory run (``seed_kind`` confirmatory,
``seed_id`` starting ``CONF-``). The tool refuses any other mix. A
confirmatory build needs these:

* ``--release-ref`` of the form ``ledger-seq-<n>``.
* the SHA-256 manifest hashes of the three files.
* a commit equal to ``git rev-parse freeze-1^{commit}``.

A ``--development`` file must be a development run. The cross-check must
be a different file from the official one. Only a confirmatory build
checks the run conditions, and a development run is built whatever it
recorded. The official run must be complete, clean, and a CPU run with
``LPC_THREADS`` 8. The cross-check must be complete, clean and a GPU run.
The commit of the cross-check can differ from the official commit. The
document prints it with "same as official: yes/no". The ``compare_runs``
text must name the official run as REF and the cross-check as NEW. Each
differing leaf that it lists must exist in both files with the printed
values. The tool does not compute the z values again, so it does not
detect an altered z in a text with the correct paths. A ``compare_runs``
text whose leaf list is empty or deleted is bound to the two results files
only by its REF and NEW paths. Thus the owner must rerun ``compare_runs``
on the released directories and diff the result with the committed text.
This is a step of the review of the sealed-run document (WU-0020.8).

Working directory. In a confirmatory build, ``--official``,
``--crosscheck`` and ``--td`` must be absolute paths, and the tool refuses
relative ones. It resolves them with realpath. The REF and NEW lines must
be absolute paths too, and are bound by realpath only. ``sources.json``
stores the resolved absolute paths, so ``check`` gives the same answer
from any directory. In a development build, a REF or NEW path can be
relative. The tool reads it against the working directory of the build,
which ``sources.json`` stores as ``cwd``. Such a path can also be bound by
its last two path components, and the document then says "(development
mode only)".

Cross-check commit. The commit of the cross-check can differ from the
official commit. In a confirmatory build the tool then runs the read-only
command ``git diff --name-only <official>..<cross-check>``. It refuses the
build unless each changed path is under ``docs/agent/records/`` or is
``docs/agent/governance/ledger.jsonl``. It also refuses the build when git
cannot answer. The command uses ``--no-renames``, so a move out of
``lpcstudy/`` into the records lists both paths and is refused. A path
that is not valid UTF-8 or has a ``..`` component is refused. Beyond that
check the tool does not verify the commit difference. It does not look at
what the changed records say, and it needs both commits in the repository
that holds the tool.

What the tool cannot verify. It does not read the ledger, so it cannot
tell that the release reference exists. It does not read the manifest, so
it only checks that the hashes typed on the command line equal the hashes
of the files. An operator who types hashes taken from the wrong file
passes. The owner or the main session must compare both with the
committed manifest row and the ledger entry.

Appendix A from several development runs. ``--development`` can be given
once: the appendix of the sealed build, source ``dev``. It can also be
given several times for the *ensemble*: each file lists the three systems
of v3 and has its own seed id. ``--extension`` can be given any number of
times, for development runs of systems outside v3 (none of them a v3
system). With more than one ``--development``, or any ``--extension``, the
sources are ``dev:<seed id>`` and ``ext:<system names joined by +>``. They
are valid in the [DEVELOPMENT] section only, and the tool orders them by
name, not by the command line. Appendix A.1 shows the ensemble side by
side by seed. A.2 shows the extension systems, system by system. The
appendix shows stored leaves only:

* run provenance and completeness.
* the stored gate flags (a system whose stored ``gate_pass`` is not true is
  marked PROVISIONAL on every line).
* reported values and the stored verdict words of each system.
* in A.1, the estimates of the primary parts.

The appendix never quotes an overall verdict (``verdicts/<id>/verdict``).
It forms no aggregate across runs and compares nothing with the official
run. Each table has a heading line with "Development context: not a
hypothesis test", the seed ids and "development seeds, exploratory, not
confirmatory". A.2 adds "per-system only, no overall verdict". The tool
refuses a file in these cases:

* it is not a complete development run.
* it is named twice (by realpath or SHA-256, also against the official and
  cross-check files).
* two ensemble runs share a seed id.
* an ensemble run does not list the three v3 systems.
* an extension run is empty, holds a v3 system, or shares a system with
  another extension run.

Without these arguments, the appendix text is that of the sealed build,
the same byte for byte.

Standalone appendix. ``appendix --development ... --extension ... --out
DIR --stem NAME`` writes the development appendix as its own document. It
has its own trace and ``sources.json`` (``"kind": "appendix"``). It holds
the banner and title "Development appendix: not a hypothesis test", one
[DEVELOPMENT] section and the trace section. It has no host document, no
official or cross-check file, no decision rule and no figure. ``check``
finds the kind in ``sources.json``. It renders the appendix again from the
hashed files and requires byte equality. It applies the appendix rules and
the banned wording to every line. It refuses each source other than
``dev:``, ``ext:``, constants and meta.

Verdict words of the cross-check. The cross-check section also lists the
stored verdict words that differ between the two results files
(``differing_words``). This is a string comparison of stored leaves, and
the tool computes nothing again. The section needs the official word
beside the GPU word. Thus the official file is also available as the
source ``official_words``, which only a [CROSS-CHECK] section can quote.
The source ``official`` stays refused in that section.

Placeholders in the template look like
``{{official:systems/chua/H3c/ci|ci:.3g}}``: a source name, a leaf path
and an optional format. The tool uses the standard library and matplotlib
(already pinned).

Exit codes: 0 success, 1 a failed check, 2 a usage or input error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from datetime import date
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Directory of this tool.
HERE = Path(__file__).resolve().parent
# Template of the preliminary findings document.
TEMPLATE_PATH = HERE / "findings" / "preliminary.template.md"
# Constants of the v3 design, each with its v3 section.
CONSTANTS_PATH = HERE / "findings" / "design_constants.json"
# Line 2 of the document and the second line of each figure title.
PRELIMINARY_LINE = (
    "PRELIMINARY: internal to the owner and the student until promotion "
    "(QA.11, LPC.PC.13)."
)
# Trace value of a leaf that is not in its source.
MISSING = "<missing>"
# Document text for a leaf that is not in its source.
NOT_RECORDED = "not recorded"
# Document text for a leaf that is null.
NOT_COMPUTED = "not computed"
# Document text when a TD report has no count of differing leaves.
NONE_LISTED = (
    "none listed (compare_runs prints this line only when the count is "
    "nonzero)"
)
# Document text when the compare_runs text is not a TD report.
NOT_AVAILABLE = "not available (the compare_runs text is not a TD report)"
# A template placeholder: {{kind:argument|format}}.
PLACEHOLDER = re.compile(r"\{\{(\w+)(?::([^}|]*))?(?:\|([^}]*))?\}\}")
# Marker of a quoted value during assembly: \x00 index \x01 text \x02.
MARK = re.compile("\x00(\\d+)\x01(.*?)\x02", re.S)
# A digit can stay in untraced text only inside an identifier of the
# study: a hypothesis, a check, a decision, a work unit or a section mark.
# Each other digit is a number that the trace does not explain.
IDENTIFIER = re.compile(
    r"§\s*M?\d+(?:\.\d+)?(?![\d%])"
    r"|^#{1,6} \d+\."
    r"|^### A\.\d(?=\s)"
    r"|\bitem \d+\b(?![.\d%])"
    r"|\b(?:DEC|DEF)-\d{4}\b"
    r"|\bWU-\d{4}(?:\.\d)?\b"
    r"|\b(?:CONF|DEV)-\d\b"
    r"|\b(?:PRIME|QA|NVVUQ)\.\d+\b"
    r"|\bLPC\.PC\.\d+\b"
    r"|\bH\d[a-e]\b"
    r"|\bV[1-7]\b"
    r"|\bE[0-6]\b"
    r"|\bP[1-3]\b"
    r"|\bA[0-5]o?\b"
    r"|\bD\d{1,2}\b"
    r"|\bM[23]\b"
    r"|\bF[1-4]\b"
    r"|\bv[1-3]\b"
    r"|\br\d+\b"
    r"|\b(?:Lorenz-63|lorenz63)\b"
    r"|\bSHA-256\b"
    r"|\bfreeze-1\b"
    r"|\brho-(?:0\.5|1|2|5)%"
    r"|\bclosed_form_floor_a4o?\b"
)
# A dated line of section 9: ``- YYYY-MM-DD: text``.
DATED_LINE = re.compile(r"^- (\d{4}-\d{2}-\d{2}): ")
# A hypothesis name such as H2a.
HYPOTHESIS_ID = re.compile(r"\bH[1-3][a-e]\b")
# A bracketed token that starts with a capital letter.
BRACKET_CAPITAL = re.compile(r"\[\s*[A-Z][^\]]*\]")
# A line of only ``=`` or only ``-``, which makes the line above a heading.
SETEXT_UNDERLINE = re.compile(r"(?:=+|-+)\s*")
# Leading quote marks ``>`` and list marks of a line.
LEADING_MARKS = re.compile(r"(?:\s*>|\s*[-*+]\s)*\s*")
# Markdown emphasis and code marks, cut before words are matched.
MARKDOWN_NOISE = re.compile(r"[*_`]")
# An HTML entity such as ``&amp;``.
HTML_ENTITY = re.compile(r"&[#A-Za-z0-9]+;")
# The start of an HTML tag or comment.
HTML_TAG = re.compile(r"<[!/?A-Za-z]")
# A full git commit hash (40 hex digits).
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
# Paths that a later cross-check commit can change: the records directory
# and the ledger.
RECORDS_PREFIX = "docs/agent/records/"
LEDGER_PATH = "docs/agent/governance/ledger.jsonl"
# A section heading of level 2 or 3.
HEADING = re.compile(r"^(#{2,3}) ")
# The source tag at the end of a heading, such as ``[CROSS-CHECK]``.
TAG = re.compile(r"\[([A-Z][A-Z-]+)(?::[^\]]*)?\]\s*$")
# Form of the release reference of a confirmatory build.
RELEASE_REF = re.compile(r"^ledger-seq-\d+$")
# A SHA-256 hash as 64 hex digits.
SHA_HEX = re.compile(r"^[0-9a-f]{64}$")
# Source names that a placeholder can quote directly.
SOURCES = (
    "official",
    "official_words",
    "official_md",
    "crosscheck",
    "td",
    "dev",
    "const",
    "meta",
)
# Sources that each section tag can quote. An untagged section can quote
# the official run, the cross-check file and the constants (provenance).
# ``official_words`` is the official results file under a second name, and
# only a [CROSS-CHECK] section can quote it. It is for the verdict words,
# the readings and the H3a regime count: the official value beside the GPU
# value. The restriction is by section, not by leaf. The source name
# ``official`` stays refused in that section.
ALLOWED = {
    "PRE-REGISTERED": {"official", "official_md", "const", "meta"},
    "DIAGNOSTIC": {"official", "const", "meta"},
    "CROSS-CHECK": {"crosscheck", "official_words", "td", "const", "meta"},
    "DEVELOPMENT": {"dev", "const", "meta"},
    "STUDENT": set(),
    "": {"official", "official_md", "crosscheck", "const", "meta"},
}
# Kinds of appendix source. ``dev:<seed id>`` is a development run of the
# ensemble, ``ext:<system names joined by +>`` an extension run. Both are
# valid in a [DEVELOPMENT] section only.
APPENDIX_KINDS = ("dev", "ext")
# Words that head each appendix table.
APPENDIX_LABEL = "Development context: not a hypothesis test."
# Words that each appendix table heading must hold.
APPENDIX_WORDS = "development seeds, exploratory, not confirmatory"
# More words for the heading of an extension table.
APPENDIX_EXT_WORDS = (
    "systems outside the v3 design; exploratory readings pre-specified in "
    "WU-0021.2"
)
# Last words for the heading of an extension table.
APPENDIX_PER_SYSTEM = "per-system only, no overall verdict"
# Path of an overall verdict, which the appendix never quotes.
APPENDIX_OVERALL = re.compile(r"verdicts/[^/]+/verdict")
# Leaf paths that name a system: per-system leaves and verdicts.
APPENDIX_SYSTEM = re.compile(
    r"systems/([^/]+)/|verdicts/[^/]+/by_system/([^/]+)$"
)
# Reported values of each run and system: (column, leaf under
# systems/<s>/, format).
APPENDIX_REPORTED = [
    ("lambda_max (stored)", "context/lambda_max", ".4g"),
    (
        "CP median VPT (V3, reported, no bar)",
        "validation/cp_median_vpt_lyapunov",
        ".3g",
    ),
    ("V7 median slope", "V7/median_slope", ".4f"),
]
# Patterns of the TD report of compare_runs: a row for each part, the
# totals line, the count of differing leaves, the result, the tier, the REF
# and NEW paths, and one listed leaf (path: old value -> new value).
TD_ROW = re.compile(
    r"^\s+(\w+)\s+(H\d[a-z]\S*(?: (?:zero|interior))?)"
    r"\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$"
)
TD_TOTALS = re.compile(
    r"parts computed (\S+) of (\S+) expected .*?sum z\^2 away (\S+), "
    r"symmetric \(information\) (\S+); max z away (\S+), symmetric "
    r"\(information\) (\S+); failing parts \(z_away > (\S+)\) (\S+)"
)
TD_DIFFERS = re.compile(r"^TD: (\d+) verdict-type leaves differ")
TD_RESULT = re.compile(r"^RESULT: (.*)$")
TD_TIER = re.compile(r"^tier: (\S+)")
TD_REF = re.compile(r"^REF: (.+)$")
TD_NEW = re.compile(r"^NEW: (.+)$")
TD_LEAF = re.compile(r"^      (\S+): (.+) -> (.+)$")


class ToolError(Exception):
    """Signal an unreadable input or a usage error (exit code 2)."""


class FigureLabelError(Exception):
    """Signal a pre-promotion label word in a promoted figure (exit code 1)."""


class Missing(KeyError):
    """Signal a leaf path that is not in a source."""


@dataclass
class Row:
    """Hold one quoted value: its source and the text written for it.

    Attributes
    ----------
    source, path, spec : str
        The source name, the leaf path and the format.
    raw, rendered : str
        ``repr`` of the leaf, and the string written into the document.
    tag : str
        The source tag of the section that holds the value.
    line, col : int
        Position of the rendered string in the document. Lines count from
        1, columns from 0.
    """

    source: str
    path: str
    spec: str
    raw: str
    rendered: str
    tag: str = ""
    line: int = 0
    col: int = 0


# Read leaves and format them.
def is_appendix_source(name: str) -> bool:
    """Return True for the names ``dev:<seed id>`` and ``ext:<systems>``."""
    kind, colon, rest = name.partition(":")
    return bool(colon and rest and kind in APPENDIX_KINDS)


def source_allowed(tag: str, source: str) -> bool:
    """Return True if a section with this tag can quote this source."""
    if source in ALLOWED.get(tag, set()):
        return True
    return tag == "DEVELOPMENT" and is_appendix_source(source)


def walk(tree: object, path: str) -> object:
    """Return the leaf at a ``/``-separated path.

    A path part selects a list item by its index, also a negative index.

    Raises
    ------
    Missing
        If the path is not in the tree.
    """
    node = tree
    for part in path.split("/"):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif (
            isinstance(node, list)
            and part.lstrip("-").isdigit()
            and -len(node) <= int(part) < len(node)
        ):
            node = node[int(part)]
        else:
            raise Missing(path)
    return node


def number_text(value: object, spec: str) -> str:
    """Format one number with a Python format spec.

    Raises
    ------
    ToolError
        If ``value`` is not a number (a boolean is not a number), or if
        the format cannot write it.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"format {spec!r} needs a number, got {value!r}")
    try:
        return format(value, spec)
    except ValueError as exc:
        raise ToolError(f"format {spec!r} cannot write {value!r}") from exc


def fmt(value: object, spec: str) -> str:
    """Write a leaf as text, deterministically.

    The format ``spec`` is one of these:

    * ``""`` copies a string or an integer.
    * ``yn`` writes a boolean as yes or no.
    * ``verdict`` copies a verdict word. It adds the required
      "(preliminary, unpromoted)" to "supported".
    * ``ci:<spec>`` writes an interval of two numbers.
    * Any other spec is a Python number format, such as ``.3g``.

    A null leaf is written "not computed".

    Raises
    ------
    ToolError
        If the leaf does not have the type that the format needs.
    """
    if value is None:
        return NOT_COMPUTED
    if spec == "yn":
        if not isinstance(value, bool):
            raise ToolError(f"format yn needs a boolean, got {value!r}")
        return "yes" if value else "no"
    if spec in ("", "verdict"):
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ToolError(f"format {spec!r} needs text, got {value!r}")
        if spec == "verdict" and value == "supported":
            return "supported (preliminary, unpromoted)"
        return str(value)
    if spec.startswith("ci:"):
        if not isinstance(value, list) or len(value) != 2:
            raise ToolError(f"format {spec!r} needs a pair, got {value!r}")
        lo, hi = (number_text(v, spec[3:]) for v in value)
        return f"[{lo}, {hi}]"
    return number_text(value, spec)


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file as hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    """Read a JSON file.

    Raises
    ------
    ToolError
        If the file cannot be read or is not valid JSON.
    """
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ToolError(f"cannot read {path}: {exc}") from None


def split_cells(line: str) -> list[str]:
    """Split a Markdown table row on pipes that are not escaped."""
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def parse_results_md(path: Path) -> dict:
    """Read the banner, interval labels and clip cells of ``RESULTS.md``.

    The document copies these three verbatim, so the tool never builds
    them again. ``banner`` is the label line of ``report.header_lines``.
    ``label[id]`` is the line of the interval-label list. ``clip[id]`` is
    the last cell of the row of the verdict table.
    """
    out: dict = {"banner": None, "label": {}, "clip": {}}
    lines = path.read_text().splitlines()
    out["banner"] = next((x for x in lines[1:6] if x.startswith("**")), None)
    in_labels = in_verdicts = False
    for line in lines:
        if line.startswith("Interval labels, one per row"):
            in_labels = True
        elif in_labels and line.startswith("## "):
            in_labels = False
        elif in_labels and line.startswith("- ") and " — " in line:
            key = line[2:].split(" — ")[0].split(" (")[0]
            key = "gain_bound" if key == "(reported)" else key
            out["label"][key] = line[2:]
        if line.startswith("| ID | Hypothesis |"):
            in_verdicts = True
        elif in_verdicts and not line.startswith("|"):
            in_verdicts = False
        elif in_verdicts and "---" not in line:
            cells = split_cells(line)
            key = "gain_bound" if cells[0] == "(reported)" else cells[0]
            out["clip"][key] = cells[-1]
    return out


def parse_td(path: Path) -> dict:
    """Read the TD table of a ``compare_runs`` text as printed strings.

    Each number stays the string that ``compare_runs`` printed, so the
    document copies it exactly. ``compare_runs`` prints the count of
    differing verdict-type leaves only when it is nonzero. Thus an absent
    line is written as text, never as a number: "none listed" for a TD
    report and "not available" for any other text.

    Raises
    ------
    ToolError
        If the text has no TD totals line, or no REF and NEW lines.
    """
    out: dict = {"parts": {}, "total": {}, "leaves": []}
    tier = None
    listing = False
    for line in path.read_text().splitlines():
        leaf = TD_LEAF.match(line) if listing else None
        if leaf:
            out["leaves"].append(leaf.groups())
            continue
        listing = bool(TD_DIFFERS.match(line))
        for key, regex in (("ref", TD_REF), ("new", TD_NEW)):
            found = regex.match(line)
            if found:
                out["total"][key] = found.group(1).strip()
        row = TD_ROW.match(line)
        if row:
            names = ("d", "z_sym", "z_away", "hw", "status")
            system, part = row.group(1), row.group(2)
            out["parts"].setdefault(system, {})[part] = dict(
                zip(names, row.groups()[2:])
            )
        found = TD_TIER.match(line)
        tier = found.group(1) if found else tier
        for regex, names in (
            (
                TD_TOTALS,
                (
                    "computed",
                    "expected",
                    "sum_away",
                    "sum_sym",
                    "max_away",
                    "max_sym",
                    "bound",
                    "failing",
                ),
            ),
            (TD_DIFFERS, ("differing",)),
            (TD_RESULT, ("result",)),
        ):
            hit = regex.search(line)
            if hit:
                out["total"].update(zip(names, hit.groups()))
    if "failing" not in out["total"]:
        raise ToolError(f"{path} has no TD totals line (not a TD report)")
    if "ref" not in out["total"] or "new" not in out["total"]:
        raise ToolError(f"{path} has no REF and NEW lines: refused")
    out["total"].setdefault(
        "differing", NONE_LISTED if tier == "TD" else NOT_AVAILABLE
    )
    out["total"]["listed"] = str(len(out["leaves"]))
    return out


def const_citation(tree: dict, path: str) -> str | None:
    """Return the ``v3`` citation of the deepest entry on a constant path.

    Raises
    ------
    Missing
        If the path is not in the constants.
    """
    node, found = tree, None
    for part in path.split("/"):
        node = walk(node, part)
        if isinstance(node, dict) and "v3" in node:
            found = node["v3"]
    return found


def is_word_key(key: str) -> bool:
    """Return True if a string leaf with this key holds a verdict word.

    This is the rule of ``tools/compare_runs.py`` for a verdict-type string
    leaf, typed again here. A test compares the two. Examples are
    ``verdict``, ``verdict_2L``, ``part_i_verdict``, ``reading`` and
    ``status``.
    """
    return (
        key.startswith("verdict")
        or key.endswith("_verdict")
        or key in ("reading", "status")
    )


def string_leaves(tree: object, prefix: tuple = ()) -> list[tuple]:
    """Return ``(path, text)`` for each string leaf of a nested dict or list."""
    if isinstance(tree, dict):
        return [
            leaf
            for k, v in tree.items()
            for leaf in string_leaves(v, prefix + (k,))
        ]
    if isinstance(tree, list):
        return [
            leaf
            for i, v in enumerate(tree)
            for leaf in string_leaves(v, prefix + (str(i),))
        ]
    return [(prefix, tree)] if isinstance(tree, str) else []


def differing_words(
    official: dict, cross: dict, constants: dict
) -> tuple[list[tuple], list[tuple]]:
    """List the stored verdict words that differ between two results files.

    This is a string comparison of stored leaves and nothing else. The
    words are those under ``verdicts``, and the string leaves of
    ``systems`` whose key passes ``is_word_key``. A word that exists in one
    file only counts as different.

    Returns
    -------
    overall, per_system : list of tuple
        Leaf paths as tuples. ``overall`` holds the paths under
        ``verdicts``, the primary hypotheses first. ``per_system`` is in
        the order of the systems. In a system, the primary parts (the
        blocks of the primary rows) come first, then the order is by path.
    """
    seen: dict[tuple, list] = {}
    for side, tree in enumerate((official, cross)):
        part = {k: tree[k] for k in ("verdicts", "systems") if k in tree}
        for path, word in string_leaves(part):
            if path[0] == "verdicts" or is_word_key(path[-1]):
                seen.setdefault(path, [None, None])[side] = word
    differ = [path for path, (a, b) in seen.items() if a != b]
    keys = [i["key"] for i in constants["identifiers"]]
    primary = {
        i["key"] for i in constants["identifiers"] if i["role"] == "primary"
    }
    rows = {p["row"] for p in constants["primary_parts"]}
    systems = list(constants["systems"])

    def overall_rank(path: tuple) -> tuple:
        """Return the sort key of an overall path: primary first."""
        key = path[1] if len(path) > 1 else ""
        return (
            0 if key in primary else 1,
            keys.index(key) if key in keys else len(keys),
            path,
        )

    def system_rank(path: tuple) -> tuple:
        """Return the sort key of a per-system path: system, then part."""
        system = path[1] if len(path) > 1 else ""
        block = path[2] if len(path) > 2 else ""
        return (
            systems.index(system) if system in systems else len(systems),
            system,
            0 if block in rows else 1,
            path,
        )

    overall = sorted(
        (p for p in differ if p[0] == "verdicts"), key=overall_rank
    )
    per_system = sorted(
        (p for p in differ if p[0] != "verdicts"), key=system_rank
    )
    return overall, per_system


# The document builder.
class Builder:
    """Fill the template and keep the trace of each quoted value.

    During assembly, a quoted value is a marker
    (``\\x00id\\x01text\\x02``). ``finalize`` removes the markers and
    records the position of each value, so the trace gives the exact place
    of each number. The systems are the three of v3, a constant. A system
    that is absent from the results reads "not recorded" everywhere and
    counts as a failed gate, so no table becomes smaller without notice.
    """

    def __init__(
        self,
        sources: dict,
        constants: dict,
        directory: Path,
        stem: str,
        title: str | None = None,
        figures_dir: Path | None = None,
    ):
        """Store the sources and constants of one document.

        Parameters
        ----------
        sources : dict
            The source trees by source name, with the ``meta`` values.
        constants : dict
            The constants of the v3 design.
        directory : Path
            Output directory. The figures go under it, unless
            ``figures_dir`` is given.
        stem : str
            Stem of the output file names.
        title : str or None
            Title of the promoted figures, or None for the preliminary
            title.
        figures_dir : Path or None
            Directory of the figures, or None for ``<stem>.figures``.
        """
        self.title = title
        self.figures_dir = figures_dir
        self.sources = sources
        self.meta = sources["meta"]
        self.constants = constants
        self.directory = directory
        self.stem = stem
        self.rows: list[Row] = []
        self.missing: list[str] = []
        self.nulls: list[str] = []
        self.counter = 0
        self.systems = list(constants["systems"])
        self.provisional = {
            s: self.gate_state("official", s) is not True for s in self.systems
        }

    def gate_state(self, source: str, system: str) -> object:
        """Return the stored ``gate_pass`` of a system, or None if absent."""
        try:
            return walk(
                self.sources[source],
                f"systems/{system}/validation/gate/gate_pass",
            )
        except Missing:
            return None

    def ref(self, source: str, path: str, spec: str = "") -> str:
        """Quote one leaf and record it in the trace.

        A missing leaf is written "not recorded".
        """
        try:
            value = walk(self.sources[source], path)
            raw, text = repr(value), fmt(value, spec)
            if value is None:
                self.nulls.append(f"{source}:{path}")
        except Missing:
            raw, text = MISSING, NOT_RECORDED
            self.missing.append(f"{source}:{path}")
        self.rows.append(Row(source, path, spec, raw, text))
        return f"\x00{len(self.rows) - 1}\x01{text}\x02"

    def meta_ref(self, key: str, value: object) -> str:
        """Store a value computed by the builder and quote it."""
        self.meta[key] = value
        return self.ref("meta", key)

    def const(self, path: str) -> str:
        """Quote a design constant.

        A bare name means ``constants/<name>/text``.
        """
        if "/" not in path:
            path = f"constants/{path}/text"
        return self.ref("const", path)

    def official(self, system: str, leaf: str, spec: str = "") -> str:
        """Quote a leaf of one system of the official run."""
        return self.ref("official", f"systems/{system}/{leaf}", spec)

    def mark(self, system: str) -> str:
        """Return the PROVISIONAL mark of a system whose gate did not pass."""
        return " PROVISIONAL" if self.provisional[system] else ""

    # Tables.
    def table(self, name: str) -> str:
        """Return the generated block called ``name``.

        Raises
        ------
        ToolError
            If the template names an unknown table.
        """
        maker = getattr(self, f"table_{name}", None)
        if maker is None:
            raise ToolError(f"unknown table {name!r} in the template")
        return "\n".join(maker())

    def table_provenance(self) -> list[str]:
        """Return the provenance table of both runs, from the stored blocks."""
        rows = [
            ("Seed id", "official", "provenance/seed_id", ""),
            ("Seed kind", "official", "provenance/seed_kind", ""),
            ("Label", "official", "provenance/label", ""),
            ("Preset", "official", "provenance/preset", ""),
            ("Commit", "official", "provenance/commit", ""),
            ("Freeze check", "meta", "freeze_check", ""),
            ("Backend", "official", "provenance/device/backend", ""),
            ("LPC_THREADS", "official", "provenance/env/LPC_THREADS", ""),
            ("Dirty", "official", "provenance/dirty", "yn"),
            ("Complete", "official", "provenance/complete", "yn"),
            ("Wall seconds", "official", "provenance/wall_seconds", ".0f"),
            ("Start (UTC)", "official", "provenance/start_utc", ""),
            ("End (UTC)", "official", "provenance/end_utc", ""),
            ("SHA-256 of results.json", "meta", "official_sha", ""),
            ("SHA-256 of RESULTS.md", "meta", "official_md_sha", ""),
            ("Manifest hashes", "meta", "manifest_check", ""),
            ("Release reference", "meta", "release_ref", ""),
            ("Cross-check seed id", "crosscheck", "provenance/seed_id", ""),
            (
                "Cross-check backend",
                "crosscheck",
                "provenance/device/backend",
                "",
            ),
            ("Cross-check SHA-256", "meta", "crosscheck_sha", ""),
            ("compare_runs text", "meta", "td_binding", ""),
        ]
        out = ["| Item | Value |", "|---|---|"] + [
            f"| {name} | {self.ref(src, path, spec)} |"
            for name, src, path, spec in rows
        ]
        out.append(
            f"| Cross-check commit | "
            f"{self.ref('crosscheck', 'provenance/commit')} (same as "
            f"official: {self.ref('meta', 'cross_commit_same')}) |"
        )
        differs = self.ref("meta", "cross_commit_differs")
        return out + [
            "",
            "Cross-check commits that differ from the official commit: "
            f"{differs} (a later commit is allowed only if "
            "`git diff --name-only` shows paths under docs/agent/records/ or "
            f"the ledger alone; check: {self.ref('meta', 'cross_commit_check')}"
            "; both commits are shown above).",
        ]

    def table_gate(self) -> list[str]:
        """Return the gate checks V1 to V7 of each system.

        Each row has a statistic, its bar and the stored pass flag.
        """
        out = [
            "| System | Check | Statistic | Value | Bar | Pass |",
            "|---|---|---|---|---|---|",
        ]
        for s in self.systems:
            for gate in self.constants["gate_rows"]:
                flag = (
                    "n/a"
                    if gate["pass"] is None
                    else self.official(s, gate["pass"], "yn")
                )
                for k, (label, leaf, spec) in enumerate(gate["stats"]):
                    first = k == 0
                    out.append(
                        f"| {s}{self.mark(s)} | {gate['check']} | {label} | "
                        f"{self.official(s, leaf, spec)} | "
                        f"{self.const(gate['bar']) if first else ''} | "
                        f"{flag if first else ''} |"
                    )
            overall = self.official(s, "validation/gate/gate_pass", "yn")
            out.append(
                f"| {s}{self.mark(s)} | gate | gate_pass | | | {overall} |"
            )
        return out

    def table_verdicts(self) -> list[str]:
        """Return the 14 identifier rows: words by system, overall, clip."""
        out = [
            "| ID | Role | " + " | ".join(self.systems) + " | Overall | clip |",
            "|---|---|" + "---|" * (len(self.systems) + 2),
        ]
        for item in self.constants["identifiers"]:
            key = item["key"]
            overall = self.ref("official", f"verdicts/{key}/verdict", "verdict")
            if key == "Q-N":
                # v3, sections 2 and 7, read the two parts separately. The
                # stored overall word comes from the logit part alone.
                cells = [self.qn_cell(s) + self.mark(s) for s in self.systems]
                overall += (
                    "; the stored per-system words are the logit part only"
                )
            else:
                cells = [
                    self.ref(
                        "official", f"verdicts/{key}/by_system/{s}", "verdict"
                    )
                    + self.mark(s)
                    for s in self.systems
                ]
            out.append(
                f"| {key} | {item['role']} | {' | '.join(cells)} | "
                f"{overall} | {self.ref('official_md', f'clip/{key}')} |"
            )
        return out

    def qn_cell(self, system: str) -> str:
        """Return both stored Q-N readings of a system: logit and indicator."""
        logit, indicator = self.constants["qn_parts"][:2]
        return (
            f"logit: {self.official(system, logit['verdict'])}; "
            f"indicator: {self.official(system, indicator['verdict'])}"
        )

    def parts_rows(
        self, parts_key: str, default_level: str, notes: bool
    ) -> list[str]:
        """Return a parts table: estimate, interval, level, band, verdict.

        The level is the stored leaf where the results have one. Otherwise
        it is the design level of v3, section 7, with the words "design
        value, not stored". A line under the table gives the count of
        these cells.

        Parameters
        ----------
        parts_key : str
            Key of the list of parts in the constants.
        default_level : str
            Name of the design level constant.
        notes : bool
            True to add the notes column and the note on iterative error.
        """
        head = ["System", "Part", "Estimate", "Interval", "Level", "Band"]
        head += ["Verdict"] + (["Notes"] if notes else [])
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        designed = 0
        for s in self.systems:
            for i, part in enumerate(self.constants[parts_key]):
                level = part["level"]
                if level and self.has_leaf(s, level):
                    level_cell = self.official(s, level, ".4f")
                else:
                    designed += 1
                    level_cell = (
                        f"{self.const(default_level)} "
                        f"({self.const('level_design_note')})"
                    )
                spec = (
                    ""
                    if part["verdict"].endswith(("reading", "role"))
                    else "verdict"
                )
                cells = [
                    f"{s}{self.mark(s)}",
                    part["name"],
                    self.official(s, part["estimate"], ".4g"),
                    self.official(s, part["interval"], "ci:.4g"),
                    level_cell,
                    self.const(f"{parts_key}/{i}/band_text"),
                    self.official(s, part["verdict"], spec),
                ]
                if notes:
                    cells.append(
                        f"{self.const('lm_note')}; {self.const('block_note')}"
                    )
                out.append("| " + " | ".join(cells) + " |")
        self.counter += 1
        count = self.meta_ref(f"design_levels_{self.counter}", str(designed))
        out += ["", f"Level cells that show a design value: {count}."]
        if notes:
            out += [
                "",
                "Iterative error of the PLP estimator: not estimated for this "
                "run. Development evidence is in "
                f"{self.const('lm_report_pointer')} and in the limitation on "
                "iterative error (DEF-0027) in §10.",
            ]
        return out

    def has_leaf(self, system: str, leaf: str) -> bool:
        """Return True if a leaf of the official run exists."""
        try:
            walk(self.sources["official"], f"systems/{system}/{leaf}")
            return True
        except Missing:
            return False

    def table_primary(self) -> list[str]:
        """Return the 18 primary parts (6 parts times 3 systems)."""
        return self.parts_rows("primary_parts", "primary_level", True)

    def table_secondary(self) -> list[str]:
        """Return the secondary parts with their intervals."""
        return self.parts_rows("secondary_parts", "standard_level", False)

    def table_qn(self) -> list[str]:
        """Return the Q-N parts: the interval of the gain in R^2, reading."""
        return self.parts_rows("qn_parts", "standard_level", False)

    def table_h3a(self) -> list[str]:
        """Return the H3a counts of each regime, and the pair p-values.

        The counts are states, events and censored states. The p-values
        are those of the log-rank test, raw and Holm-adjusted.
        """
        out = [
            "| System | Regime | States | Events | Censored |",
            "|---|---|---|---|---|",
        ]
        pairs = [
            "",
            "| System | Pair (a, b) | Raw p | Holm p |",
            "|---|---|---|---|",
        ]
        for s in self.systems:
            base = f"systems/{s}/H3a"
            for k in range(self.length(f"{base}/n_per_regime")):
                cells = [
                    self.ref("official", f"{base}/{leaf}/{k}", "d")
                    for leaf in (
                        "n_per_regime",
                        "n_events_per_regime",
                        "n_censored_per_regime",
                    )
                ]
                out.append(
                    f"| {s}{self.mark(s)} | r{k} | {' | '.join(cells)} |"
                )
            for k in range(self.length(f"{base}/pairs")):
                pair = ", ".join(
                    self.ref("official", f"{base}/pairs/{k}/{j}", "d")
                    for j in (0, 1)
                )
                raw = self.ref("official", f"{base}/logrank_p_raw/{k}", ".3g")
                holm = self.ref("official", f"{base}/logrank_p_holm/{k}", ".3g")
                pairs.append(f"| {s}{self.mark(s)} | {pair} | {raw} | {holm} |")
        return out + pairs

    def length(self, path: str) -> int:
        """Return the length of a stored list.

        An absent list has length 0 and goes in the list of missing leaves.
        """
        try:
            return len(walk(self.sources["official"], path))
        except Missing:
            self.missing.append(f"official:{path}")
            return 0

    def table_counts(self) -> list[str]:
        """Return the count of "not recorded" and "not computed" cells."""
        self.counter += 1
        missing = self.meta_ref(
            f"missing_{self.counter}", str(len(self.missing))
        )
        nulls = self.meta_ref(f"nulls_{self.counter}", str(len(self.nulls)))
        return [
            f'Cells written "{NOT_RECORDED}" so far: {missing}. '
            f'Null leaves written "{NOT_COMPUTED}" so far: {nulls}. '
            "The full list is in Appendix C."
        ]

    def table_gain(self) -> list[str]:
        """Return the reported horizon gain of the blend against its bound.

        The bound is that of Theorem P1, proposal_and_methods_v3.md.
        """
        leaves = (
            ("fraction_within_bound", ".3f"),
            ("n_states", "d"),
            ("n_total_states", "d"),
            ("median_gain_lyapunov", ".3g"),
            ("max_gain_lyapunov", ".3g"),
        )
        out = [
            "| System | " + " | ".join(n for n, _ in leaves) + " |",
            "|---|" + "---|" * len(leaves),
        ]
        for s in self.systems:
            cells = " | ".join(
                self.official(s, f"gain_bound/{n}", spec) for n, spec in leaves
            )
            out.append(f"| {s}{self.mark(s)} | {cells} |")
        return out

    def table_handling(self) -> list[str]:
        """Return each handling counter: the run total and each system."""
        totals = walk(self.sources["official"], "handling/totals")
        out = [
            "| Counter | Total | " + " | ".join(self.systems) + " |",
            "|---|---|" + "---|" * len(self.systems),
        ]
        for name in totals:
            cells = " | ".join(
                self.ref("official", f"handling/by_system/{s}/{name}", "d")
                for s in self.systems
            )
            out.append(
                f"| {name} | "
                f"{self.ref('official', f'handling/totals/{name}', 'd')} | "
                f"{cells} |"
            )
        failed = self.ref("official", "handling/failed_variants", "d")
        skipped = self.ref("official", "handling/skipped_variants", "d")
        return out + [
            "",
            f"Failed robustness variants: {failed}. Robustness variants not "
            f"run (skipped_variants): {skipped}.",
        ]

    def table_resultcounts(self) -> list[str]:
        """Return the counts of floors, exclusions and screen-outs."""
        out = [
            "| Result count (leaf of each system) | "
            + " | ".join(self.systems)
            + " |",
            "|---|" + "---|" * len(self.systems),
        ]
        for i, item in enumerate(self.constants["result_counts"]):
            cells = " | ".join(
                self.official(s, item["leaf"], "d") for s in self.systems
            )
            out.append(f"| {self.const(f'result_counts/{i}/leaf')} | {cells} |")
        return out

    def table_reported(self) -> list[str]:
        """Return the reported quantities, which have no verdict."""
        out = [
            "| System | Quantity | Value | Interval |",
            "|---|---|---|---|",
        ]
        for s in self.systems:
            for i, item in enumerate(self.constants["reported_quantities"]):
                value = self.official(s, item["leaf"], item["fmt"])
                interval = (
                    self.official(s, item["ci"], "ci:" + item["fmt"])
                    if "ci" in item
                    else ""
                )
                label = self.const(f"reported_quantities/{i}/label")
                out.append(
                    f"| {s}{self.mark(s)} | {label} | {value} | {interval} |"
                )
        return out

    def table_crosscheck(self) -> list[str]:
        """Return the TD table of the cross-check and its totals."""
        out = [
            "| System | Part | d | z_sym (information) | z_away (governs) | "
            "hw ratio | Status |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in self.systems:
            for part in self.constants["primary_parts"]:
                cells = " | ".join(
                    self.ref("td", f"parts/{s}/{part['name']}/{f}")
                    for f in ("d", "z_sym", "z_away", "hw", "status")
                )
                out.append(f"| {s}{self.mark(s)} | {part['name']} | {cells} |")
        total = lambda name: self.ref("td", f"total/{name}")  # noqa: E731
        out += [
            "",
            f"Parts computed {total('computed')} of {total('expected')}; "
            f"sum of z squared (away) {total('sum_away')}; "
            f"largest z (away) {total('max_away')}; "
            f"failing parts {total('failing')} (bound {self.const('td_bound')}).",
        ]
        return out

    def table_crossverdicts(self) -> list[str]:
        """Return the stored verdict words that differ between the runs.

        This is a string comparison of the stored words of the two results
        files (``differing_words``). No verdict is computed again. The
        overall words come first. Then come the words of each system, with
        the primary parts first. The H3a regime count of each system comes
        last. With a different number of regimes, some H3a leaves exist in
        one run only.
        """
        overall, per_system = differing_words(
            self.sources["official"],
            self.sources["crosscheck"],
            self.constants,
        )
        total = lambda name: self.ref("td", f"total/{name}")  # noqa: E731
        n_overall = self.meta_ref("cross_words_overall", str(len(overall)))
        n_system = self.meta_ref("cross_words_system", str(len(per_system)))
        out = [
            "Stored verdict words that differ between the official (CPU) and "
            "the cross-check (GPU) results files, read from the two files as "
            "a string comparison of the stored words (nothing is "
            f"recomputed). Overall rows: {n_overall}. Rows per system: "
            f"{n_system}. The compare_runs text prints a limited number of "
            f"leaf lines ({total('listed')} lines against {total('differing')} "
            "verdict-type leaves counted, which also include boolean flags of "
            "the verdict rows); the tables below are read from the results "
            "files and list every string verdict word that differs.",
            "",
        ]
        words = lambda path: (  # noqa: E731
            f"{self.ref('official_words', '/'.join(path), 'verdict')} | "
            f"{self.ref('crosscheck', '/'.join(path), 'verdict')}"
        )
        if overall:
            out += [
                "| Overall leaf | Official (CPU) | Cross-check (GPU) |",
                "|---|---|---|",
            ]
        else:
            out += ["No overall stored verdict word differs.", ""]
        for k, path in enumerate(overall):
            label = self.meta_ref(f"cross_label_o{k}", "/".join(path[1:]))
            system = path[3] if len(path) > 3 and path[2] == "by_system" else ""
            mark = self.mark(system) if system in self.provisional else ""
            out.append(f"| {label}{mark} | {words(path)} |")
        out.append("")
        if per_system:
            out += [
                "| System | Leaf | Official (CPU) | Cross-check (GPU) |",
                "|---|---|---|---|",
            ]
        else:
            out += ["No stored verdict word of a system differs.", ""]
        for k, path in enumerate(per_system):
            label = self.meta_ref(f"cross_label_s{k}", "/".join(path[2:]))
            mark = self.mark(path[1]) if path[1] in self.provisional else ""
            out.append(f"| {path[1]}{mark} | {label} | {words(path)} |")
        out += [
            "",
            "H3a regimes per system (the stored chosen_K of each run). When "
            "the numbers differ, the regime-indexed H3a leaves of the longer "
            "list have no counterpart in the other run; compare_runs lists "
            "them with no per-leaf rule.",
            "",
            "| System | Regimes, official (CPU) | Regimes, cross-check (GPU) |",
            "|---|---|---|",
        ]
        for s in self.systems:
            first = self.ref("official_words", f"systems/{s}/H3a/chosen_K", "d")
            second = self.ref("crosscheck", f"systems/{s}/H3a/chosen_K", "d")
            out.append(f"| {s}{self.mark(s)} | {first} | {second} |")
        return out

    def table_labels(self) -> list[str]:
        """Return the interval labels of RESULTS.md, one per identifier."""
        return [
            "- " + self.ref("official_md", f"label/{item['key']}")
            for item in self.constants["identifiers"]
        ]

    # Text blocks.
    def stored_word(self, source: str, path: str) -> object:
        """Return the stored leaf, or None if it is absent or null."""
        try:
            return walk(self.sources[source], path)
        except Missing:
            return None

    def overall_bullet(self, key: str, label: str) -> str:
        """Return one bullet: the stored overall word and its sentence.

        The sentence comes from a table of sentences, by the stored word.
        Nothing is compared with a band.
        """
        wording = self.constants["wording"]
        path = f"verdicts/{key}/verdict"
        word = self.stored_word("official", path)
        text = wording.get(word, NOT_RECORDED) if word else NOT_RECORDED
        if word == "not supported" and f"reading:{key}" in wording:
            text += " " + wording[f"reading:{key}"]
        if key == "H2a":
            text += (
                f" Parts whose stored word is fail: {self.failed_parts(key)}. "
                f"Precision (v3 §7, DEF-0022): {self.const('precision_h2a')}"
            )
        return f"- **{label}**: {self.ref('official', path, 'verdict')}. {text}"

    def failed_parts(self, row: str) -> str:
        """Name, per system, the parts of a row whose stored word is fail.

        The list also names a part whose leaf is absent or null, with the
        words "not recorded" or "not computed", because its word is not
        known.
        """
        out = []
        for s in self.systems:
            names = []
            for part in self.constants["primary_parts"]:
                if part["row"] != row:
                    continue
                word = self.stored_word(
                    "official", f"systems/{s}/{part['verdict']}"
                )
                if word is None or word == "fail":
                    cell = self.official(s, part["verdict"], "verdict")
                    names.append(f"{part['name']} ({cell})")
            out.append(f"{s}{self.mark(s)}: {', '.join(names) or 'none'}")
        return "; ".join(out)

    def wording_primary(self) -> str:
        """Return the bullets of the three primary rows."""
        lines = ["Primary hypotheses, stored overall words:"]
        lines += [
            self.overall_bullet(key, key) for key in ("H2a", "H2b", "H3c")
        ]
        return "\n".join(lines)

    def wording_secondary(self) -> str:
        """Return the bullets of the secondary rows that the poster shows."""
        intro = self.constants["wording"]["secondary_intro"].format(
            level=self.const("standard_level_pct")
        )
        lines = [intro]
        lines += [
            self.overall_bullet(key, f"{key} (secondary)")
            for key in ("H2c", "H2e", "H3a")
        ]
        return "\n".join(lines)

    def wording_qn(self) -> str:
        """Return the Q-N sentence: two parts, and the stored overall word."""
        words = ", ".join(
            f"{s} {self.ref('official', f'verdicts/Q-N/by_system/{s}')}"
            f"{self.mark(s)}"
            for s in self.systems
        )
        return (
            "Q-N is read by the table of v3 §7, separately for each of its two "
            "parts (logit w* on the interior states, and the indicator of w* "
            "at zero), and is never pass or fail; the Q-N row shows both "
            "stored readings. v3 §2 and §7 read the two parts separately, but "
            "the stored overall word `verdicts.Q-N` collapses them to the "
            f"logit part: its per-system words are {words}."
        )

    def wording_h2c_label(self) -> str:
        """Return the text that explains the H2c label "A4 - A1".

        The text names the stored ``best_single`` of each system.
        """
        best = ", ".join(
            f"{s}{self.mark(s)} {self.official(s, 'H2c/best_single')}"
            for s in self.systems
        )
        return (
            "The H2c part labelled A4 - A1 is A4 minus the better single "
            "forecaster, chosen on the calibration split (v3 §2 H2c). The "
            f"stored best_single is {best}; {self.const('a1_is_plp')}."
        )

    def wording_gpu(self) -> str:
        """Return one sentence for each cross-check condition, as stored.

        The conditions are the largest z against the bound, the number of
        differing verdict-type leaves and the GPU gate of each system. A
        string comparison of the stored token selects the sentence of a
        condition: failing parts "0" or not, and gate_pass true or not. An
        unavailable count is printed as such, so it cannot read as
        agreement.
        """
        wording = self.constants["wording"]
        total = self.sources["td"]["total"]
        token = lambda name: self.ref("td", f"total/{name}")  # noqa: E731
        bound_key = (
            "gpu_bound_ok" if total["failing"] == "0" else "gpu_bound_exceeded"
        )
        bound = wording[bound_key].format(
            failing=token("failing"),
            max_away=token("max_away"),
            bound=self.const("td_bound"),
        )
        differing = wording["gpu_diff_count"].format(
            differing=token("differing")
        )
        gates = {s: self.gate_state("crosscheck", s) for s in self.systems}
        listing = ", ".join(
            f"{s} "
            + self.ref(
                "crosscheck", f"systems/{s}/validation/gate/gate_pass", "yn"
            )
            for s in self.systems
        )
        failed = [s for s, g in gates.items() if g is not True]
        gate = (
            wording["gpu_gate_failed"].format(systems=", ".join(failed))
            if failed
            else wording["gpu_gate_ok"]
        )
        result = wording["gpu_result"].format(
            result=token("result"), dec28=self.const("dec28_item4")
        )
        return "\n\n".join(
            [
                bound,
                differing,
                f"GPU validation gate, stored gate_pass: {listing}. {gate}",
                f"{result} {wording['gpu_info_only']}",
            ]
        )

    def gate_box(self) -> str:
        """Return the boxed gate sentence: the failure or the all-clear."""
        wording = self.constants["wording"]
        failed = any(self.provisional.values())
        return "> " + wording["gate_failure" if failed else "gate_ok"]

    def dev_appendix(self) -> str:
        """Return the development appendix.

        With ``dev:`` or ``ext:`` sources (several development runs, or
        extension runs), it is the appendix A of ``app_text``. With the
        single source ``dev``, it is a table of the verdict words of that
        run. With no development source, it is a sentence that says so.
        """
        if any(is_appendix_source(name) for name in self.sources):
            return self.app_text()
        if "dev" not in self.sources:
            return (
                "No development appendix in this build. Development-seed "
                "numbers appear only here, labeled, and never beside the "
                "official result (owner ruling D4). A development ensemble "
                "may be appended later."
            )
        keys = [i["key"] for i in self.constants["identifiers"]]
        out = [
            "Development seed numbers are not a hypothesis test and say "
            "nothing about the official result. Stored verdict words of the "
            "development run:",
            "",
            "| ID | " + " | ".join(self.systems) + " |",
            "|---|" + "---|" * len(self.systems),
        ]
        for key in keys:
            cells = " | ".join(
                self.ref("dev", f"verdicts/{key}/by_system/{s}", "verdict")
                for s in self.systems
            )
            out.append(f"| {key} | {cells} |")
        return "\n".join(out)

    # Appendix A from several runs. Each method below copies stored leaves.
    # It makes no aggregate across runs and no verdict, and it imports
    # nothing that computes one.
    def app_sources(self, kind: str) -> list[str]:
        """Return the sources of a kind, sorted by name."""
        return sorted(n for n in self.sources if n.startswith(f"{kind}:"))

    def app_systems(self, source: str) -> list[str]:
        """Return the stored ``config.core_systems`` of a run."""
        return list(walk(self.sources[source], "config/core_systems"))

    def app_mark(self, source: str, system: str) -> str:
        """Return the PROVISIONAL mark if the stored gate did not pass."""
        return (
            " PROVISIONAL" if self.gate_state(source, system) is not True else ""
        )

    def app_system(self, source: str, index: int, system: str) -> str:
        """Quote the system name, a traced leaf, and add its mark."""
        return self.ref(source, f"config/core_systems/{index}") + self.app_mark(
            source, system
        )

    def app_pairs(self, kind: str) -> list[tuple[str, int, str]]:
        """Return the ``(source, index, system)`` rows of a kind.

        For the ensemble, the rows go system by system, then seed by seed.
        For the extension, they go run by run.
        """
        sources = self.app_sources(kind)
        if kind == "dev":
            return [
                (src, k, s)
                for k, s in enumerate(self.systems)
                for src in sources
            ]
        return [
            (src, k, s)
            for src in sources
            for k, s in enumerate(self.app_systems(src))
        ]

    def app_seeds(self, kind: str) -> str:
        """Quote the sorted seed ids of a kind, saved as a meta value."""
        seen: list[str] = []
        for src in self.app_sources(kind):
            seed = str(walk(self.sources[src], "provenance/seed_id"))
            if seed not in seen:
                seen.append(seed)
        return self.meta_ref(f"seeds_{kind}", ", ".join(sorted(seen)))

    def app_lead(self, kind: str, title: str) -> str:
        """Return the line that heads a table: label, seeds, words."""
        line = (
            f"{APPENDIX_LABEL} Seeds: {self.app_seeds(kind)}; "
            f"{APPENDIX_WORDS}"
        )
        if kind == "ext":
            line += f"; {APPENDIX_EXT_WORDS}; {APPENDIX_PER_SYSTEM}"
        return f"{line}. {title}"

    def app_table(
        self, kind: str, title: str, head: list[str], cells
    ) -> list[str]:
        """Return a table with a heading line and a row per run and system.

        Parameters
        ----------
        kind : str
            Kind of appendix source, ``dev`` or ``ext``.
        title : str
            Title at the end of the heading line.
        head : list of str
            Column names after the system and the seed.
        cells : callable
            ``cells(source, system)`` returns the other cells of a row.
        """
        out = [
            self.app_lead(kind, title),
            "",
            "| System | Seed | " + " | ".join(head) + " |",
            "|" + "---|" * (len(head) + 2),
        ]
        for src, k, s in self.app_pairs(kind):
            row = [
                self.app_system(src, k, s),
                self.ref(src, "provenance/seed_id"),
            ] + cells(src, s)
            out.append("| " + " | ".join(row) + " |")
        return out

    def app_runs(self, kind: str) -> list[str]:
        """Return the run table: provenance and completeness of each run."""
        head = [
            "Seed", "Systems", "Label", "Preset", "Commit", "Backend",
            "Complete", "Dirty", "Wall seconds", "Start (UTC)", "End (UTC)",
            "SHA-256 of results.json",
        ]
        out = [
            self.app_lead(kind, "Runs: provenance and completeness."),
            "",
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
        ]
        for src in self.app_sources(kind):
            names = ", ".join(
                self.app_system(src, k, s)
                for k, s in enumerate(self.app_systems(src))
            )
            sha = self.meta_ref(f"sha_{src}", self.meta[f"sha_{src}"])
            cells = [
                self.ref(src, "provenance/seed_id"),
                names,
                self.ref(src, "provenance/label"),
                self.ref(src, "provenance/preset"),
                self.ref(src, "provenance/commit"),
                self.ref(src, "provenance/device/backend"),
                self.ref(src, "provenance/complete", "yn"),
                self.ref(src, "provenance/dirty", "yn"),
                self.ref(src, "provenance/wall_seconds", ".0f"),
                self.ref(src, "provenance/start_utc"),
                self.ref(src, "provenance/end_utc"),
                sha,
            ]
            out.append("| " + " | ".join(cells) + " |")
        return out

    def app_flags(self) -> dict[str, str]:
        """Return the gate checks that have a stored pass flag, by leaf."""
        return {
            g["check"]: g["pass"]
            for g in self.constants["gate_rows"]
            if g["pass"]
        }

    def app_failing(self, kind: str) -> str:
        """List, from the stored flags, the systems marked PROVISIONAL."""
        flags = self.app_flags()
        items = []
        for src, _, s in self.app_pairs(kind):
            if self.gate_state(src, s) is True:
                continue
            bad = []
            for check, leaf in flags.items():
                try:
                    value = walk(self.sources[src], f"systems/{s}/{leaf}")
                except Missing:
                    value = None
                if value is False:
                    bad.append(check)
                elif value is not True:
                    bad.append(f"{check} not recorded")
            seed = walk(self.sources[src], "provenance/seed_id")
            items.append(
                f"{s} (seed {seed}: "
                f"{', '.join(bad) if bad else 'gate_pass not true'})"
            )
        return self.meta_ref(f"provisional_{kind}", "; ".join(items) or "none")

    def app_gate(self, kind: str) -> list[str]:
        """Return the gate flags, reported values and PROVISIONAL list."""
        flags = self.app_flags()
        head = list(flags) + ["gate_pass"]

        def gate_cells(src: str, s: str) -> list[str]:
            """Return the stored pass flags and ``gate_pass`` of a row."""
            leaves = [
                self.ref(src, f"systems/{s}/{leaf}", "yn")
                for leaf in flags.values()
            ]
            return leaves + [
                self.ref(src, f"systems/{s}/validation/gate/gate_pass", "yn")
            ]

        def reported_cells(src: str, s: str) -> list[str]:
            """Return the reported values of a row."""
            return [
                self.ref(src, f"systems/{s}/{leaf}", spec)
                for _, leaf, spec in APPENDIX_REPORTED
            ]

        out = self.app_table(
            kind, "Validation gate: stored flags (V3 is reported, no bar).",
            head, gate_cells,
        )
        out += [
            "",
            "A system whose stored gate_pass is not true is marked PROVISIONAL "
            "on every line below that belongs to it. Its words are shown as "
            "stored and the failure is reported, never repaired (v3 §6, E0, "
            "DEC-0027, DEC-0031). Marked in this part: "
            f"{self.app_failing(kind)}.",
            "",
        ]
        out += self.app_table(
            kind, "Reported values (no bar).",
            [name for name, _, _ in APPENDIX_REPORTED], reported_cells,
        )
        return out

    def app_words(self, kind: str) -> list[str]:
        """Return the stored verdict words of each system, and Q-N readings."""
        ids = self.constants["identifiers"]
        groups = (
            ("Stored per-system verdict words, primary hypotheses.", "primary"),
            (
                "Stored per-system verdict words, secondary hypotheses.",
                "secondary",
            ),
        )
        out: list[str] = []
        for title, role in groups:
            keys = [i["key"] for i in ids if i["role"] == role]
            out += self.app_table(
                kind, title, keys,
                lambda src, s, keys=keys: [
                    self.ref(src, f"verdicts/{k}/by_system/{s}", "verdict")
                    for k in keys
                ],
            )
            out.append("")
        logit, indicator = self.constants["qn_parts"][:2]
        out += self.app_table(
            kind,
            "Q-N readings and the reported gain bound (read, no pass or fail).",
            ["Q-N logit", "Q-N indicator", "gain_bound"],
            lambda src, s: [
                self.ref(src, f"systems/{s}/{logit['verdict']}"),
                self.ref(src, f"systems/{s}/{indicator['verdict']}"),
                self.ref(src, f"verdicts/gain_bound/by_system/{s}", "verdict"),
            ],
        )
        return out

    def app_parts(self) -> list[str]:
        """Return the primary-part estimates of the ensemble, seed by seed."""
        head = ["System", "Seed", "Part", "Estimate", "Interval", "Level"]
        head += ["Band", "Verdict"]
        out = [
            self.app_lead(
                "dev",
                "Primary parts: stored estimate, interval and verdict.",
            ),
            "",
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
        ]
        designed = 0
        sources = self.app_sources("dev")
        for k, s in enumerate(self.systems):
            for src in sources:
                for i, part in enumerate(self.constants["primary_parts"]):
                    level = part["level"]
                    stored = False
                    if level:
                        try:
                            walk(self.sources[src], f"systems/{s}/{level}")
                            stored = True
                        except Missing:
                            pass
                    if stored:
                        level_cell = self.ref(
                            src, f"systems/{s}/{level}", ".4f"
                        )
                    else:
                        designed += 1
                        level_cell = (
                            f"{self.const('primary_level')} "
                            f"({self.const('level_design_note')})"
                        )
                    cells = [
                        self.app_system(src, k, s),
                        self.ref(src, "provenance/seed_id"),
                        part["name"],
                        self.ref(src, f"systems/{s}/{part['estimate']}", ".4g"),
                        self.ref(
                            src, f"systems/{s}/{part['interval']}", "ci:.4g"
                        ),
                        level_cell,
                        self.const(f"primary_parts/{i}/band_text"),
                        self.ref(
                            src, f"systems/{s}/{part['verdict']}", "verdict"
                        ),
                    ]
                    out.append("| " + " | ".join(cells) + " |")
        count = self.meta_ref("design_levels_dev", str(designed))
        return out + ["", f"Level cells that show a design value: {count}."]

    def app_text(self) -> str:
        """Return appendix A: A.1 the ensemble, A.2 the extension systems."""
        out = [
            f"{APPENDIX_LABEL} This appendix holds {APPENDIX_WORDS}. Every "
            "value in it is a stored leaf of a development "
            "run, copied as stored and listed in the trace. No mean, spread, "
            "range, count of passes, pooled or overall verdict is made. The "
            "values of these runs appear only in this appendix, and none is "
            "compared with the result of any other section of this document "
            "(owner ruling D4)."
        ]
        dev, ext = self.app_sources("dev"), self.app_sources("ext")
        out += ["", "### A.1 Ensemble by seed (the three systems of v3)", ""]
        if dev:
            out += [
                "Runs of the full preset on development seeds, shown side by "
                "side by seed, one system after another. The rows of a system "
                "are the seeds; nothing is combined across them.",
                "",
            ]
            for block in (
                self.app_runs("dev"),
                self.app_gate("dev"),
                self.app_words("dev"),
                self.app_parts(),
            ):
                out += block + [""]
        else:
            out += ["No ensemble run was given in this build.", ""]
        out += [
            "### A.2 Extension systems (outside the v3 design)",
            "",
        ]
        if ext:
            names = self.meta_ref(
                "systems_ext",
                ", ".join(
                    s for src in ext for s in self.app_systems(src)
                ),
            )
            out += [
                f"{APPENDIX_EXT_WORDS[0].upper()}{APPENDIX_EXT_WORDS[1:]}. "
                f"{APPENDIX_PER_SYSTEM[0].upper()}{APPENDIX_PER_SYSTEM[1:]}: "
                "the stored per-system words are shown, no word is formed "
                "across systems and the decision rule of v3 §7 is not "
                f"applied. Systems: {names}.",
                "",
            ]
            for block in (
                self.app_runs("ext"),
                self.app_gate("ext"),
                self.app_words("ext"),
            ):
                out += block + [""]
        else:
            out += ["No extension run was given in this build.", ""]
        return "\n".join(out).rstrip("\n")

    def figure(self, name: str) -> str:
        """Draw figure ``name`` (F1 to F3) and return its Markdown block.

        Raises
        ------
        FigureLabelError
            If a promoted figure holds a pre-promotion label word.
        """
        figures = self.figures_dir or self.directory / f"{self.stem}.figures"
        figures.mkdir(parents=True, exist_ok=True)
        label = walk(self.sources["official"], "provenance/label")
        files = {
            "F1": "F1_primary",
            "F2": "F2_secondary",
            "F3": "F3_crosscheck",
        }
        marks = dict(self.provisional)
        if name == "F3":
            gates = {s: self.gate_state("crosscheck", s) for s in self.systems}
            fig = draw_crosscheck(
                self.sources["td"],
                self.constants,
                label,
                marks,
                gates,
                self.title,
            )
        else:
            key = "primary_parts" if name == "F1" else "secondary_parts"
            parts = self.constants[key]
            parts = parts + (self.constants["qn_parts"] if name == "F2" else [])
            panels = panel_data(
                self.sources["official"], parts, self.systems, self.constants
            )
            fig = draw_panels(
                panels, 3 if name == "F1" else 5, label, marks, self.title
            )
        if self.title is not None:
            banned = banned_figure_text(fig)
            if banned:
                plt.close(fig)
                raise FigureLabelError(
                    f"figure {name} text has a pre-promotion label: {banned}"
                )
        save_figure(fig, figures / f"{files[name]}.png")
        link = self.meta_ref(
            f"figure_{name}", f"{self.stem}.figures/{files[name]}.png"
        )
        return f"![{name}]({link})\n\n*{self.const('caption_' + name)}*"

    def missing_note(self) -> str:
        """Return the count and the list of leaves that were not found.

        The rules forbid silent handling, so each missing leaf is listed.
        """
        unique = sorted(set(self.missing))
        self.meta["missing_paths"] = unique
        count = self.meta_ref("missing_total", str(len(unique)))
        nulls = self.meta_ref("nulls_total", str(len(set(self.nulls))))
        text = [
            f'Leaves not found in the sources, written "{NOT_RECORDED}": '
            f'{count}. Null leaves written "{NOT_COMPUTED}": {nulls}.'
        ]
        text += [
            f"- {self.ref('meta', f'missing_paths/{k}')}"
            for k in range(len(unique))
        ]
        return "\n".join(text)

    def expand(self, template: str) -> str:
        """Replace each placeholder of the template, in order.

        Raises
        ------
        ToolError
            If the template has an unknown placeholder.
        """
        simple = {
            "gate_box": self.gate_box,
            "dev_appendix": self.dev_appendix,
        }

        def replace(match: re.Match) -> str:
            """Return the text of one placeholder."""
            kind, arg, spec = match.group(1), match.group(2), match.group(3)
            if kind == "const":
                return self.const(arg)
            if kind in SOURCES:
                return self.ref(kind, arg, spec or "")
            if kind == "table":
                if arg == "missing":
                    return self.missing_note()
                return self.table(arg)
            if kind == "fig":
                return self.figure(arg)
            if kind == "wording":
                return getattr(self, f"wording_{arg}")()
            if kind == "banner":
                return self.ref("official_md", "banner")
            if kind == "mode_notice":
                return self.meta["mode_notice"]
            if kind in simple:
                return simple[kind]()
            raise ToolError(f"unknown placeholder {match.group(0)!r}")

        return PLACEHOLDER.sub(replace, template)

    def finalize(self, text: str) -> str:
        """Remove the markers, and record the positions and section tags."""
        out, pos, line, col = [], 0, 1, 0
        for match in MARK.finditer(text):
            piece = text[pos : match.start()]
            out.append(piece)
            line += piece.count("\n")
            col = (
                len(piece) - piece.rfind("\n") - 1
                if "\n" in piece
                else col + len(piece)
            )
            row = self.rows[int(match.group(1))]
            row.line, row.col = line, col
            out.append(match.group(2))
            col += len(match.group(2))
            pos = match.end()
        out.append(text[pos:])
        final = "".join(out)
        tags = section_tags(final)
        for row in self.rows:
            row.tag = tags[row.line - 1]
        return final


def section_tags(text: str) -> list[str]:
    """Return the source tag of each line, from the heading above it.

    A level-2 heading without a tag sets the empty tag. A level-3 heading
    without a tag keeps the tag of its section.
    """
    tags, current = [], ""
    for line in text.split("\n"):
        head = HEADING.match(line)
        if head:
            tag = TAG.search(line)
            if tag:
                current = tag.group(1)
            elif head.group(1) == "##":
                current = ""
        tags.append(current)
    return tags


# Figures.
# Okabe-Ito colors of the verdict words, and the color for any other word.
# Marker shape and text also show the verdict.
OKABE = {"pass": "#009E73", "fail": "#D55E00", "inconclusive": "#0072B2"}
OKABE_OTHER = "#CC79A7"
# Color of the target band.
BAND_COLOR = "#56B4E9"
# Marker of each verdict word.
MARKERS = {"pass": "o", "fail": "X", "inconclusive": "D"}


def panel_data(
    official: dict, parts: list[dict], systems: list[str], constants: dict
) -> list[dict]:
    """Collect the stored estimate, interval and verdict of each panel.

    A part marked ``own_axis`` gets one panel for each system, because the
    scales of the systems differ too much for one axis. The numbers are the
    leaves as stored, and nothing is computed again.

    Returns
    -------
    list of dict
        One dict for each panel, with the keys ``name``, ``experiment``,
        ``band``, ``lines`` (reference lines, drawn instead of a band),
        ``level`` (text), ``systems`` and ``points``. ``points`` has one
        entry for each system: ``(est, lo, hi, label)``, or the text "not
        recorded" or "not computed".
    """
    panels = []
    for part in parts:
        default = (
            "primary_level"
            if part in constants["primary_parts"]
            else "standard_level"
        )
        groups = [[s] for s in systems] if part.get("own_axis") else [systems]
        for group in groups:
            points, levels = [], []
            for s in group:
                base = f"systems/{s}/"
                try:
                    est = float(walk(official, base + part["estimate"]))
                    lo, hi = (
                        float(v)
                        for v in walk(official, base + part["interval"])
                    )
                    label = str(walk(official, base + part["verdict"]))
                    points.append((est, lo, hi, label))
                except Missing:
                    points.append(NOT_RECORDED)
                except TypeError:
                    points.append(NOT_COMPUTED)
                try:
                    levels.append(
                        float(walk(official, base + str(part["level"])))
                    )
                except (Missing, TypeError, ValueError):
                    pass
            level = (
                f"{levels[0]:.4f}"
                if levels
                else constants["constants"][default]["text"] + " (design value)"
            )
            name = part["name"] + (f" {group[0]}" if len(group) == 1 else "")
            panels.append(
                {
                    "name": name,
                    "experiment": part["experiment"],
                    "band": part["band"],
                    "lines": part.get("lines", []),
                    "level": level,
                    "systems": group,
                    "points": points,
                }
            )
    return panels


def status_title(label: str) -> str:
    """Return the figure title: the provenance label and the status line."""
    return f"{label}\n{PRELIMINARY_LINE}"


def draw_panels(
    panels: list[dict],
    columns: int,
    label: str,
    provisional: dict,
    title: str | None = None,
) -> plt.Figure:
    """Draw one small panel per part: markers, interval bars and band.

    Marker shape and text show the verdict, so color is never the only
    cue. A system that failed the validation gate is named PROVISIONAL on
    its row of each panel. A part with reference lines (Q-N) gets dashed
    lines at the reading edges and no shaded band, because a reading is
    not a pass.
    """
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.2 * columns, 2.3 * rows + 1.0), squeeze=False
    )
    for ax in axes.flat[len(panels) :]:
        ax.axis("off")
    for ax, panel in zip(axes.flat, panels):
        names = panel["systems"]
        ends = [
            v for p in panel["points"] if isinstance(p, tuple) for v in p[1:3]
        ]
        ends += [b for b in panel["band"] if b is not None] + panel["lines"]
        low, high = (min(ends), max(ends)) if ends else (0.0, 1.0)
        pad = 0.08 * (high - low or 1.0)
        low, high = low - pad, high + pad
        if any(b is not None for b in panel["band"]):
            lo_edge = low if panel["band"][0] is None else panel["band"][0]
            hi_edge = high if panel["band"][1] is None else panel["band"][1]
            ax.axvspan(lo_edge, hi_edge, color=BAND_COLOR, alpha=0.2, lw=0)
        for edge in panel["lines"]:
            ax.axvline(edge, color="#555555", ls="--", lw=0.8)
        for y, point in enumerate(panel["points"]):
            if not isinstance(point, tuple):
                ax.text(low, y, f" {point}", va="center", fontsize=7)
                continue
            est, lo, hi, word = point
            color = OKABE.get(word, OKABE_OTHER)
            ax.plot([lo, hi], [y, y], color=color, lw=1.5)
            ax.plot(
                [est],
                [y],
                marker=MARKERS.get(word, "s"),
                color=color,
                markerfacecolor="none" if word == "inconclusive" else color,
                ms=6,
                ls="",
            )
            ax.annotate(
                word,
                (est, y),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=6,
            )
        ax.set_xlim(low, high)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(
            [n + (" PROVISIONAL" if provisional[n] else "") for n in names],
            fontsize=7,
        )
        # Few ticks and a shared power of ten. Without them, a panel with
        # a very small range (differences of 1e-5) has overlapping labels.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(
            axis="x", style="sci", scilimits=(-2, 3), useOffset=False
        )
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(
            f"{panel['name']} ({panel['experiment']})\nlevel {panel['level']}",
            fontsize=7,
        )
    fig.suptitle(status_title(label) if title is None else title, fontsize=8)
    fig.tight_layout()
    return fig


def crosscheck_points(
    td: dict, constants: dict
) -> list[tuple[str, str, float]]:
    """Return ``(system, part, z_away)`` for every parsed TD row."""
    points = []
    for system in constants["systems"]:
        for part in constants["primary_parts"]:
            row = td["parts"].get(system, {}).get(part["name"])
            if row:
                points.append((system, part["name"], float(row["z_away"])))
    return points


def draw_crosscheck(
    td: dict,
    constants: dict,
    label: str,
    provisional: dict,
    gpu_gate: dict,
    title: str | None = None,
) -> plt.Figure:
    """Draw the cross-check z values, in gray, with the bound line.

    Each row names the PROVISIONAL status of its system. A system whose
    GPU validation gate failed, or is not recorded, is named in the row and
    in the footer.
    """
    points = crosscheck_points(td, constants)
    fig, ax = plt.subplots(figsize=(7.0, 0.3 * len(points) + 2.0))
    ys = list(range(len(points)))
    ax.plot([z for _, _, z in points], ys, "o", color="#555555")
    bound = float(constants["constants"]["td_bound"]["text"])
    ax.axvline(bound, color="#555555", ls="--")
    names = []
    for system, part, _ in points:
        extra = " PROVISIONAL" if provisional[system] else ""
        extra += (
            " [GPU gate not passed]" if gpu_gate[system] is not True else ""
        )
        names.append(f"{system} {part}{extra}")
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("z (away arm)")
    ax.set_title("Cross-check, information only", fontsize=9)
    gate_text = ", ".join(
        f"{s} {'passed' if gpu_gate[s] is True else 'NOT passed'}"
        for s in constants["systems"]
    )
    fig.suptitle(status_title(label) if title is None else title, fontsize=8)
    fig.text(0.01, 0.01, f"GPU validation gate: {gate_text}", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a PNG with no software tag, so a rerun gives the same bytes."""
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)


# Pre-promotion label words that a promoted figure must not hold.
BANNED_FIGURE_WORDS = re.compile(r"unpromoted|preliminary|confirmatory", re.I)


def promoted_title(seed_id: str) -> str:
    """Return the two-line figure title of the promoted copy.

    The title has no pre-promotion label. It has the same number of lines
    and font size as the preliminary title, so the layout of the figure
    does not change. Line 1 is in capitals because the preliminary line 1
    has no descender. Matplotlib sets the height of a text line from its
    glyphs, and a descender (a "g") makes the title 0.56 px taller. That
    moves each panel.
    """
    return (
        f"FINDINGS FOR SEED {seed_id}\n"
        "Result promoted by the owner (QA.11, LPC.PC.13)"
    )


def banned_figure_text(fig: plt.Figure) -> list[str]:
    """Return the texts of a figure that hold a pre-promotion label word."""
    # Import here: only the check of a promoted figure uses this class.
    from matplotlib.text import Text

    found = [
        t.get_text()
        for t in fig.findobj(Text)
        if BANNED_FIGURE_WORDS.search(t.get_text())
    ]
    return found


# Sources, release guard and render.
def banner_rule(provenance: dict) -> str:
    """Return the label line as ``report.header_lines`` writes it."""
    label = provenance["label"]
    return (
        f"**{label}**"
        if "UNPROMOTED" in label
        else f"**{label}** · **UNPROMOTED**"
    )


def git_freeze_commit(root: Path) -> str:
    """Return the output of ``git rev-parse freeze-1^{commit}``.

    Raises
    ------
    ToolError
        If git cannot resolve ``freeze-1``.
    """
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "freeze-1^{commit}"],
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise ToolError("cannot resolve freeze-1: " + done.stderr.strip())
    return done.stdout.strip()


def git_changed_paths(root: Path, old: str, new: str) -> list[str]:
    """Return the paths changed from ``old`` to ``new`` (read-only git).

    The command is ``git diff --no-renames --no-ext-diff --no-textconv
    --name-only -z old..new``. ``--no-renames`` is necessary. By default
    git detects renames, and then ``--name-only`` lists only the
    destination of a moved file. A move out of ``lpcstudy/`` into the
    records would then look like a change of the records only.

    Raises
    ------
    ToolError
        If git cannot answer (a missing commit, no repository, no git), or
        if it prints a path that is not valid UTF-8.
    """
    try:
        done = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "diff",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "--name-only",
                "-z",
                f"{old}..{new}",
            ],
            capture_output=True,
        )
    except OSError as exc:
        raise ToolError(f"cannot run git: {exc}") from None
    if done.returncode:
        raise ToolError(
            f"git cannot list the paths changed between {old} and {new}: "
            + done.stderr.decode("utf-8", "replace").strip()
        )
    paths = []
    for raw in done.stdout.split(b"\0"):
        try:
            paths.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            raise ToolError(
                f"git lists a path that is not valid UTF-8 ({raw!r}): refused"
            ) from None
    return [x for x in paths if x]


def check_later_commit(root: Path, official: object, cross: object) -> str:
    """Refuse a cross-check commit that changes more than the records.

    Both commits must be 40 hex digits. Each path that ``git diff
    --no-renames --name-only <official>..<cross-check>`` lists must be
    under ``docs/agent/records/`` or be
    ``docs/agent/governance/ledger.jsonl``. For a move, the list has the
    old and the new path. No path can have a ``..`` component.

    Returns
    -------
    str
        The sentence for the document.

    Raises
    ------
    ToolError
        If a commit is not 40 hex digits, or a path breaks a rule.
    """
    for commit in (official, cross):
        if not FULL_COMMIT.fullmatch(str(commit)):
            raise ToolError(
                f"commit {commit!r} is not 40 hex digits: the difference "
                "between the official and cross-check commits cannot be checked"
            )
    changed = git_changed_paths(root, str(official), str(cross))
    for path in changed:
        if ".." in PurePosixPath(path).parts:
            raise ToolError(
                f"git lists the path {path!r} with a '..' component: refused"
            )
    outside = [
        p
        for p in changed
        if not (p.startswith(RECORDS_PREFIX) or p == LEDGER_PATH)
    ]
    if outside:
        raise ToolError(
            "the cross-check commit differs from the official commit and "
            f"changes {len(outside)} path(s) outside {RECORDS_PREFIX} and the "
            f"ledger, first {outside[0]!r}: refused"
        )
    return (
        f"git diff --name-only lists {len(changed)} path(s), all under "
        f"{RECORDS_PREFIX} or the ledger"
    )


def classify(provenance: dict, what: str) -> str:
    """Return "development" or "confirmatory" for the provenance of a run.

    A development run has ``seed_kind`` development, a ``seed_id`` that
    starts with ``DEV-`` and a label without CONFIRMATORY. A confirmatory
    run has ``seed_kind`` confirmatory and a ``seed_id`` that starts with
    ``CONF-``.

    Raises
    ------
    ToolError
        If the run is neither, for example seed id CONF-1 with kind
        development. Such a run is never treated as development.
    """
    kind = provenance.get("seed_kind")
    seed = str(provenance.get("seed_id"))
    label = str(provenance.get("label"))
    if (
        kind == "development"
        and seed.startswith("DEV-")
        and "CONFIRMATORY" not in label.upper()
    ):
        return "development"
    if kind == "confirmatory" and seed.startswith("CONF-"):
        return "confirmatory"
    raise ToolError(
        f"{what}: seed_kind {kind!r}, seed_id {seed!r} and label {label!r} "
        "do not describe a development or a confirmatory run: refused"
    )


def check_appendix_sources(
    sources: dict, paths: dict[str, Path], constants: dict
) -> None:
    """Refuse an appendix run that does not fit its role.

    The rules apply to the sources ``dev:<seed>`` and ``ext:<systems>``
    only. Each must be a complete development run. An ensemble run lists
    exactly the three systems of v3. An extension run lists at least one
    system and no v3 system, and no two extension runs share a system. No
    file can be named twice, or be the official or the cross-check file
    (by realpath).

    Raises
    ------
    ToolError
        If a run breaks one of these rules.
    """
    names = [n for n in sources if is_appendix_source(n)]
    seen: dict[Path, str] = {}
    for name in [*(n for n in ("official", "crosscheck") if n in paths), *sorted(names)]:
        real = paths[name].resolve()
        if real in seen:
            raise ToolError(
                f"duplicate file: {name} and {seen[real]} are the same file "
                "(realpath): refused"
            )
        seen[real] = name
    shared: dict[str, str] = {}
    for name in sorted(names):
        kind = name.split(":")[0]
        flag = "--development" if kind == "dev" else "--extension"
        prov = sources[name].get("provenance") or {}
        if classify(prov, f"{flag} file {name}") != "development":
            raise ToolError(f"{flag} file {name} must be a development run: refused")
        if prov.get("complete") is not True:
            raise ToolError(
                f"{flag} file {name} is not complete (provenance.complete "
                f"is {prov.get('complete')!r}): refused, an incomplete run "
                "is not used in the appendix"
            )
        listed = (sources[name].get("config") or {}).get("core_systems")
        if kind == "dev":
            if listed != constants["systems"]:
                raise ToolError(
                    f"{flag} file {name}: config.core_systems is {listed!r}, "
                    f"not the three systems of v3 {constants['systems']!r}: "
                    "refused"
                )
            continue
        if not isinstance(listed, list) or not listed:
            raise ToolError(
                f"{flag} file {name} has no core_systems: refused"
            )
        for system in listed:
            if system in constants["systems"]:
                raise ToolError(
                    f"{flag} file {name} holds {system}, a system of v3: "
                    "refused (extension runs are for systems outside v3)"
                )
            if system in shared:
                raise ToolError(
                    f"system {system} is shared by two --extension runs "
                    f"({shared[system]} and {name}): refused"
                )
            shared[system] = name


def read_sources(
    paths: dict[str, Path], constants: dict, base: Path | None = None
) -> dict:
    """Load each source file and apply the source guards.

    ``paths`` holds ``official``, ``official_md``, ``crosscheck``, ``td``
    and, as an option, ``dev`` or the appendix sources. ``base`` is the
    directory for a relative REF or NEW path of the ``compare_runs`` text
    in a development build. The default is the working directory. A
    confirmatory build needs absolute ``official``, ``crosscheck`` and
    ``td`` paths and absolute REF and NEW paths. It binds them by realpath
    only.

    Raises
    ------
    ToolError
        If the official results do not list exactly the three systems of
        v3 in ``config.core_systems``, or if another guard fails.
    """
    sources = {
        "official": read_json(paths["official"]),
        "crosscheck": read_json(paths["crosscheck"]),
        "official_md": parse_results_md(paths["official_md"]),
        "td": parse_td(paths["td"]),
        "const": constants,
    }
    if "dev" in paths:
        sources["dev"] = read_json(paths["dev"])
    appendix_names = [n for n in paths if is_appendix_source(n)]
    for name in appendix_names:
        sources[name] = read_json(paths[name])
    sources["official_words"] = sources["official"]
    listed = sources["official"].get("config", {}).get("core_systems")
    if listed != constants["systems"]:
        raise ToolError(
            f"config.core_systems is {listed!r}, not the three systems of v3 "
            f"{constants['systems']!r}: refused"
        )
    if sources["official_md"]["banner"] is None:
        raise ToolError("RESULTS.md has no label line")
    check_appendix_sources(sources, paths, constants)
    if paths["official"].resolve() == paths["crosscheck"].resolve():
        raise ToolError("the cross-check file is the official file: refused")
    strict = (
        classify(
            sources["official"].get("provenance") or {}, "official results"
        )
        == "confirmatory"
    )
    if strict:
        for name in ("official", "crosscheck", "td"):
            if not paths[name].is_absolute():
                raise ToolError(
                    f"a confirmatory build needs an absolute path for "
                    f"{name}, got {str(paths[name])!r}: refused"
                )
        paths = {name: path.resolve() for name, path in paths.items()}
    sources["td_binding"] = bind_td(
        sources, paths, Path.cwd() if base is None else base, strict
    )
    return sources


def same_run(
    text_path: str, results: Path, base: Path, strict: bool = False
) -> str | None:
    """Return how a path printed by ``compare_runs`` matches a results file.

    The answer is "realpath" if both name the same directory. In a
    development build (``strict`` False), a relative printed path is read
    against ``base``. If only the last two path components agree, the
    answer is "trailing two path components (development mode only)". It
    is possible that the text was made with another prefix. In a
    confirmatory build (``strict`` True), only realpath binds. Otherwise
    the answer is None.

    Raises
    ------
    ToolError
        In a confirmatory build, if the printed path is relative or is not
        its own realpath.
    """
    printed = Path(text_path)
    if not printed.is_absolute():
        if strict:
            raise ToolError(
                f"the compare_runs text prints the relative path "
                f"{text_path!r}: a confirmatory build needs absolute REF and "
                "NEW paths (rerun compare_runs with absolute paths)"
            )
        printed = base / printed
    elif strict and Path(os.path.realpath(printed)) != printed:
        raise ToolError(
            f"the compare_runs text prints {text_path!r}, which is not its "
            "own realpath (a link or a '..' component): a confirmatory build "
            "needs REF and NEW paths that are real paths"
        )
    printed = printed.parent if printed.name == "results.json" else printed
    ours = results.parent
    if printed.resolve() == ours.resolve():
        return "realpath"
    if not strict and printed.parts[-2:] == ours.parts[-2:]:
        return "trailing two path components (development mode only)"
    return None


def bind_td(
    sources: dict, paths: dict[str, Path], base: Path, strict: bool = False
) -> str:
    """Bind the ``compare_runs`` text to the two results files.

    The REF line must name the official run, and the NEW line the
    cross-check. They bind by realpath. In a development build only, the
    last two path components can bind them if realpath does not, because
    the tool cannot know the prefix of the text. A relative path is read
    against ``base``. Each differing verdict-type leaf that the text lists
    must exist in both results files with the printed values. No z value
    or verdict is computed again. Thus the tool does not detect altered z
    values in a text with the correct paths and leaves. The owner compares
    the text with a rerun of ``compare_runs``. Returns the sentence for the
    document.

    Raises
    ------
    ToolError
        If the paths or a listed leaf do not match.
    """
    total = sources["td"]["total"]
    ref = same_run(total["ref"], paths["official"], base, strict)
    new = same_run(total["new"], paths["crosscheck"], base, strict)
    if ref is None or new is None:
        swapped = (
            same_run(total["ref"], paths["crosscheck"], base, strict)
            is not None
        )
        raise ToolError(
            "the compare_runs text was made in the other order (REF is the "
            "cross-check): rerun it with the official run first"
            if swapped
            else "the REF and NEW lines of the compare_runs text do not name "
            f"the official and cross-check runs ({total['ref']!r}, "
            f"{total['new']!r}): refused"
        )
    for path, was, now in sources["td"]["leaves"]:
        keys = "/".join(
            re.sub(r"^\[(\d+)\]$", r"\1", k) for k in path.split("/")
        )
        for name, text in (("official", was), ("crosscheck", now)):
            try:
                value = repr(walk(sources[name], keys))
            except Missing:
                raise ToolError(
                    f"compare_runs lists {path}, which is not in the {name} "
                    "results: refused"
                ) from None
            if value != text:
                raise ToolError(
                    f"compare_runs lists {path} as {text} for the {name} "
                    f"run, the results store {value}: refused"
                )
    return (
        f"REF is the official run and NEW the cross-check (by {ref} and {new})"
    )


def manifest_text(name: str, sha: str, given: str | None, needed: bool) -> str:
    """Compare a file hash with the hash given for the manifest row.

    Returns
    -------
    str
        "given" if a hash was given and is equal, else "none given".

    Raises
    ------
    ToolError
        If a needed hash is absent, is not 64 hex digits, or differs.
    """
    if given is None:
        if needed:
            raise ToolError(
                f"a confirmatory run needs the manifest hash of {name}"
            )
        return "none given"
    if not SHA_HEX.match(given.lower()):
        raise ToolError(f"manifest hash of {name} is not 64 hex digits")
    if given.lower() != sha:
        raise ToolError(f"{name} SHA-256 {sha} differs from the manifest hash")
    return "given"


def require_frozen_run(prov: dict, what: str, backend: str) -> None:
    """Refuse a confirmatory run that is not of the frozen kind.

    Both runs must be complete and clean. The official run must be a CPU
    run with ``LPC_THREADS`` 8 (v3, section 9, items 2 and 3). The
    cross-check must be a GPU run. The caller applies this to
    confirmatory builds only. Development runs, such as the DEV-2 pair,
    are built whatever they recorded. The commit of the cross-check can
    differ from the official commit. The document prints it, and the tool
    does not refuse it.

    Raises
    ------
    ToolError
        If a recorded condition differs from the required one.
    """
    wanted = {"complete": True, "dirty": False}
    if what == "official":
        wanted["LPC_THREADS"] = "8"
    for key, required in wanted.items():
        found = (
            (prov.get("env") or {}).get(key)
            if key == "LPC_THREADS"
            else prov.get(key)
        )
        if found != required:
            raise ToolError(
                f"{what} run: {key} is {found!r}, required {required!r}: "
                "refused"
            )
    found = (prov.get("device") or {}).get("backend")
    if found != backend:
        raise ToolError(
            f"{what} run: device backend is {found!r}, required {backend!r}: "
            "refused"
        )


def make_meta(
    sources: dict,
    shas: dict,
    manifest: dict,
    release_ref: str | None,
    stem: str,
    root: Path,
) -> dict:
    """Apply the release guard and return the builder's ``meta`` values.

    The module docstring lists the checks and what they cannot verify.

    Raises
    ------
    ToolError
        If a check fails.
    """
    official = sources["official"].get("provenance") or {}
    cross = sources["crosscheck"].get("provenance") or {}
    mode = classify(official, "official results")
    if classify(cross, "cross-check results") != mode:
        raise ToolError("official and cross-check runs are of different kinds")
    if official.get("seed_id") != cross.get("seed_id"):
        raise ToolError("official and cross-check runs have different seeds")
    if "dev" in sources:
        dev = sources["dev"].get("provenance") or {}
        if classify(dev, "--development file") != "development":
            raise ToolError("--development must be a development run: refused")
    appendix = sorted(n for n in sources if is_appendix_source(n))
    # A later check refuses an official file equal to the cross-check file,
    # with its own message.
    hashed: dict[str, str] = {
        shas["official"]: "official",
        shas["crosscheck"]: "crosscheck",
    }
    for name in appendix:
        if shas[name] in hashed:
            raise ToolError(
                f"duplicate file: {name} and {hashed[shas[name]]} have the "
                "same SHA-256: refused"
            )
        hashed[shas[name]] = name
    if sources["official_md"]["banner"] != banner_rule(official):
        raise ToolError("RESULTS.md label line differs from provenance.label")
    confirmatory = mode == "confirmatory"
    if confirmatory:
        require_frozen_run(official, "official", "cpu")
        require_frozen_run(cross, "cross-check", "gpu")
    if shas["official"] == shas["crosscheck"]:
        raise ToolError("official and cross-check results are the same file")
    if confirmatory and not (release_ref and RELEASE_REF.match(release_ref)):
        raise ToolError(
            "a confirmatory build needs --release-ref ledger-seq-<n> "
            "(the release record of WU-0015.4): refused"
        )
    checks = [
        manifest_text(n, shas[n], manifest.get(n), confirmatory)
        for n in ("official", "official_md", "crosscheck")
    ]
    if confirmatory:
        frozen = git_freeze_commit(root)
        if official.get("commit") != frozen:
            raise ToolError(
                f"official commit {official.get('commit')} is not "
                f"freeze-1 {frozen}"
            )
        freeze = "equals freeze-1"
    else:
        freeze = "not applicable (development run)"
    if official.get("commit") == cross.get("commit"):
        later = "not needed (the same commit)"
    elif confirmatory:
        later = check_later_commit(
            root, official.get("commit"), cross.get("commit")
        )
    else:
        later = "not checked (development run)"
    appendix_meta = {f"sha_{name}": shas[name] for name in appendix}
    return {
        **appendix_meta,
        "mode": mode,
        "freeze_check": freeze,
        "official_sha": shas["official"],
        "official_md_sha": shas["official_md"],
        "crosscheck_sha": shas["crosscheck"],
        "manifest_check": (
            "hashes of the three files given at build and equal to them "
            "(the tool cannot read the manifest)"
            if all(c == "given" for c in checks)
            else "none given (development)"
        ),
        "release_ref": (
            f"{release_ref} (format checked only; not verified against the "
            "ledger by this tool)"
            if confirmatory
            else "none (development dry run)"
        ),
        "td_binding": sources["td_binding"],
        "cross_commit_same": (
            "yes" if official.get("commit") == cross.get("commit") else "no"
        ),
        "cross_commit_check": later,
        "cross_commit_differs": (
            "0" if official.get("commit") == cross.get("commit") else "1"
        ),
        "trace_name": f"{stem}.trace.csv",
        "mode_notice": (
            "**DEVELOPMENT DRY RUN (WU-0020.3).** Every number below comes "
            "from a development seed. It rehearses the build and is not a "
            "result of the study."
            if not confirmatory
            else "Source: the official CPU run of the sealed confirmatory "
            "seed. Verdicts are read from the file and not recomputed."
        ),
    }


def build_document(
    sources: dict, constants: dict, directory: Path, stem: str
) -> tuple[str, Builder]:
    """Fill the template, and write the figures under ``directory``."""
    builder = Builder(sources, constants, directory, stem)
    text = builder.finalize(builder.expand(TEMPLATE_PATH.read_text()))
    return text, builder


def write_trace(rows: list[Row], path: Path) -> None:
    """Write the trace file: one row for each quoted value."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(TRACE_COLUMNS)
        for k, r in enumerate(rows):
            writer.writerow(
                [
                    k,
                    r.tag,
                    r.source,
                    r.path,
                    r.spec,
                    r.raw,
                    r.rendered,
                    r.line,
                    r.col,
                ]
            )


# Columns of the trace file.
TRACE_COLUMNS = [
    "id",
    "tag",
    "source",
    "path",
    "spec",
    "raw",
    "rendered",
    "line",
    "col",
]


def appendix_paths(development: list, extension: list) -> dict[str, Path]:
    """Name the appendix files: ``dev:<seed id>`` and ``ext:<systems>``.

    The name comes from the file: its ``provenance.seed_id`` or its
    ``config.core_systems``.

    Raises
    ------
    ToolError
        For a missing file, a file with no name, the same file twice, or
        two files with one name.
    """
    paths: dict[str, Path] = {}
    for flag, given in (("development", development), ("extension", extension)):
        for text in given:
            path = Path(text)
            path = path / "results.json" if path.is_dir() else path
            if not path.is_file():
                raise ToolError(f"--{flag} file not found: {path}")
            data = read_json(path)
            if flag == "development":
                seed = (data.get("provenance") or {}).get("seed_id")
                key = f"dev:{seed}"
                what = f"seed id {seed}"
            else:
                listed = (data.get("config") or {}).get("core_systems")
                if not isinstance(listed, list) or not listed:
                    raise ToolError(
                        f"--extension file {path} has no core_systems: refused"
                    )
                key = "ext:" + "+".join(str(x) for x in listed)
                what = f"systems {', '.join(map(str, listed))}"
            if not is_appendix_source(key) or key.endswith(":None"):
                raise ToolError(f"--{flag} file {path} has no usable name: refused")
            if key in paths and paths[key].resolve() == path.resolve():
                raise ToolError(
                    f"duplicate file: --{flag} names {path} twice: refused"
                )
            if key in paths:
                raise ToolError(
                    f"two --{flag} runs have the same {what} ({paths[key]} "
                    f"and {path}): refused"
                )
            paths[key] = path
    return paths


def paths_of(args: argparse.Namespace) -> dict[str, Path]:
    """Return the source files named on the command line.

    Raises
    ------
    ToolError
        If a file is not found.
    """
    official = Path(args.official)
    official = official / "results.json" if official.is_dir() else official
    cross = Path(args.crosscheck)
    cross = cross / "results.json" if cross.is_dir() else cross
    paths = {
        "official": official,
        "official_md": official.parent / "RESULTS.md",
        "crosscheck": cross,
        "td": Path(args.td),
    }
    development = getattr(args, "development", None) or []
    if isinstance(development, str):
        development = [development]
    extension = getattr(args, "extension", None) or []
    if isinstance(extension, str):
        extension = [extension]
    if len(development) == 1 and not extension:
        # The appendix of the sealed build: one run, source name ``dev``.
        dev = Path(development[0])
        paths["dev"] = dev / "results.json" if dev.is_dir() else dev
    else:
        paths.update(appendix_paths(development, extension))
    for name, path in paths.items():
        if not path.is_file():
            raise ToolError(f"{name} file not found: {path}")
    return paths


def render(args: argparse.Namespace) -> int:
    """Write the document, trace, sources file and figures, then check them.

    Returns
    -------
    int
        The exit code of ``run_check``.
    """
    constants = read_json(CONSTANTS_PATH)
    paths = paths_of(args)
    sources = read_sources(paths, constants)
    shas = {n: sha256_of(p) for n, p in paths.items()}
    manifest = {
        "official": args.manifest_official,
        "official_md": args.manifest_official_md,
        "crosscheck": args.manifest_crosscheck,
    }
    sources["meta"] = make_meta(
        sources, shas, manifest, args.release_ref, args.stem, HERE.parent
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text, builder = build_document(sources, constants, out, args.stem)
    (out / f"{args.stem}.md").write_text(text)
    write_trace(builder.rows, out / f"{args.stem}.trace.csv")
    record = {
        "files": {n: str(p.resolve()) for n, p in paths.items()},
        "sha256": shas,
        "manifest": manifest,
        "release_ref": args.release_ref,
        "cwd": str(Path.cwd()),
        "meta": builder.meta,
    }
    (out / f"{args.stem}.sources.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"rendered {args.stem}: {len(builder.rows)} traced values, "
        f"{len(set(builder.missing))} leaves not recorded, "
        f"{len(set(builder.nulls))} null leaves"
    )
    return run_check(out, args.stem, {})


# Standalone development appendix.
# Line 1 and line 3 of a standalone appendix.
STANDALONE_BANNER = "**DEVELOPMENT APPENDIX: not a hypothesis test**"
STANDALONE_TITLE = "# Development appendix: not a hypothesis test"
# Words of the host document that a standalone appendix must not hold.
STANDALONE_FORBIDDEN = ("Preliminary findings", "PRE-REGISTERED", "until promotion")
# Template of the standalone development appendix.
STANDALONE_TEMPLATE = (
    STANDALONE_BANNER
    + """

"""
    + STANDALONE_TITLE
    + """

This document is built by `tools/findings_build.py appendix` from the development run files listed in its sources file. It holds the development appendix only: no host document, no result of the sealed run and no decision rule. `check` re-renders it from those files and accepts no other text.

## A. Development context [DEVELOPMENT]

{{dev_appendix}}

## B. Trace

Every number quoted above is listed with its source and leaf path in `{{meta:trace_name}}`. Run the `check` command of `tools/findings_build.py` on this directory to verify the document against the development files.

{{table:missing}}
"""
)


class AppendixBuilder(Builder):
    """Fill the standalone appendix from development sources only."""

    def __init__(self, sources: dict, constants: dict, stem: str):
        """Store the sources, constants and file stem of the appendix."""
        self.title = None
        self.figures_dir = None
        self.sources = sources
        self.meta = sources["meta"]
        self.constants = constants
        self.directory = Path(".")
        self.stem = stem
        self.rows: list[Row] = []
        self.missing: list[str] = []
        self.nulls: list[str] = []
        self.counter = 0
        self.systems = list(constants["systems"])
        self.provisional = {}


def read_appendix_sources(paths: dict[str, Path], constants: dict) -> dict:
    """Load the files of a standalone appendix and apply the guards.

    Raises
    ------
    ToolError
        If no run is given, or a guard of ``check_appendix_sources`` fails.
    """
    if not paths:
        raise ToolError(
            "no --development or --extension run given: refused"
        )
    sources = {name: read_json(path) for name, path in paths.items()}
    sources["const"] = constants
    check_appendix_sources(sources, paths, constants)
    return sources


def make_appendix_meta(sources: dict, shas: dict, stem: str) -> dict:
    """Return the ``meta`` values of a standalone appendix.

    The values are the hashes and the name of the trace file.

    Raises
    ------
    ToolError
        If two files have the same SHA-256.
    """
    names = sorted(n for n in sources if is_appendix_source(n))
    seen: dict[str, str] = {}
    for name in names:
        if shas[name] in seen:
            raise ToolError(
                f"duplicate file: {name} and {seen[shas[name]]} have the "
                "same SHA-256: refused"
            )
        seen[shas[name]] = name
    return {
        **{f"sha_{n}": shas[n] for n in names},
        "trace_name": f"{stem}.trace.csv",
    }


def build_appendix(sources: dict, constants: dict, stem: str) -> tuple[str, Builder]:
    """Fill the standalone template."""
    builder = AppendixBuilder(sources, constants, stem)
    return builder.finalize(builder.expand(STANDALONE_TEMPLATE)), builder


def appendix(args: argparse.Namespace) -> int:
    """Write the standalone appendix, trace and sources file, then check.

    Returns
    -------
    int
        The exit code of ``run_check``.
    """
    constants = read_json(CONSTANTS_PATH)
    development = getattr(args, "development", None) or []
    extension = getattr(args, "extension", None) or []
    paths = appendix_paths(development, extension)
    sources = read_appendix_sources(paths, constants)
    shas = {n: sha256_of(p) for n, p in paths.items()}
    sources["meta"] = make_appendix_meta(sources, shas, args.stem)
    text, builder = build_appendix(sources, constants, args.stem)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.stem}.md").write_text(text)
    write_trace(builder.rows, out / f"{args.stem}.trace.csv")
    record = {
        "kind": "appendix",
        "files": {n: str(p.resolve()) for n, p in paths.items()},
        "sha256": shas,
        "meta": builder.meta,
    }
    (out / f"{args.stem}.sources.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"rendered {args.stem} (standalone appendix): {len(builder.rows)} "
        f"traced values, {len(set(builder.missing))} leaves not recorded, "
        f"{len(set(builder.nulls))} null leaves"
    )
    return run_check(out, args.stem, {})


def load_appendix_sources(
    directory: Path, stem: str, override: dict
) -> tuple[dict, dict]:
    """Read the sources of a standalone appendix again, after a hash check.

    Raises
    ------
    ToolError
        If a file changed since the build, or a guard fails.
    """
    record = read_json(directory / f"{stem}.sources.json")
    constants = read_json(CONSTANTS_PATH)
    paths = {
        name: Path(override.get(name) or path)
        for name, path in record["files"].items()
    }
    for name, path in paths.items():
        if not path.is_file() or sha256_of(path) != record["sha256"][name]:
            raise ToolError(f"{name} changed since the build: {path}")
    sources = read_appendix_sources(paths, constants)
    sources["meta"] = make_appendix_meta(sources, record["sha256"], stem)
    return sources, record


def check_appendix_document(
    lines: list[str], sources: dict, rows: list[dict]
) -> list[str]:
    """Return the problems of a standalone appendix, from text and rows.

    The checks are independent of the render. They are: no host wording,
    only development, constant and meta sources, the banner and the title,
    the banned wording on each line, and ``check_appendix``.
    """
    problems = []
    if not lines or lines[0] != STANDALONE_BANNER:
        problems.append("line 1 is not the development appendix banner")
    if len(lines) < 3 or lines[2] != STANDALONE_TITLE:
        problems.append("line 3 is not the development appendix title")
    text = "\n".join(lines)
    for phrase in STANDALONE_FORBIDDEN:
        if phrase in text:
            problems.append(f"host-document wording {phrase!r} is in the appendix")
    for k, line in enumerate(lines):
        for phrase in sources["const"]["banned_phrases"]:
            if phrase.lower() in line.lower():
                problems.append(f"line {k + 1}: banned phrase {phrase!r}")
    for r in rows:
        if not (is_appendix_source(r["source"]) or r["source"] in ("const", "meta")):
            problems.append(
                f"row {r.get('id')}: source {r['source']!r} is not allowed in "
                "a standalone appendix"
            )
    return problems + check_appendix(lines, sources, rows)


def run_appendix_check(directory: Path, stem: str, override: dict) -> int:
    """Check a standalone appendix, print the problems, and return 0 or 1."""
    sources, _ = load_appendix_sources(directory, stem, override)
    record = read_json(directory / f"{stem}.sources.json")
    actual = (directory / f"{stem}.md").read_text()
    with (directory / f"{stem}.trace.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    problems = []
    fresh, builder = build_appendix(sources, sources["const"], stem)
    if fresh != actual:
        first = next(
            (k for k, (x, y) in enumerate(zip(fresh.split("\n"), actual.split("\n"))) if x != y),
            min(fresh.count("\n"), actual.count("\n")),
        )
        problems.append(f"the document differs from a fresh render at its line {first + 1}")
    if builder.meta != record["meta"]:
        problems.append("meta values differ from a fresh render")
    expected = [
        [str(k), r.tag, r.source, r.path, r.spec, r.raw, r.rendered, str(r.line), str(r.col)]
        for k, r in enumerate(builder.rows)
    ]
    if expected != [[r.get(c, "") for c in TRACE_COLUMNS] for r in rows]:
        problems.append("the trace file differs from a fresh render")
    lines = actual.split("\n")
    problems += check_rows(rows, lines, sources)
    problems += untraced_numbers(lines, rows)
    problems += check_appendix_document(lines, sources, rows)
    for p in problems[:50]:
        print(f"CHECK FAIL: {p}")
    print(
        f"check {'FAILED' if problems else 'passed'}: {len(rows)} traced "
        f"values, {len(problems)} problems"
    )
    return 1 if problems else 0


# Check.
def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """Split a document at its ``## `` headings.

    The first part has the empty heading.
    """
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.split("\n"):
        if line.startswith("## "):
            sections.append((line, []))
        else:
            sections[-1][1].append(line)
    return sections


def merge_free_slots(
    expected: str, actual: str
) -> tuple[str, list[tuple[int, str, bool]], list[str]]:
    """Put a fresh render's text into the two free slots of the document.

    The body of section 11 can differ, and section 9 can have extra lines
    after the rendered ones.

    Returns
    -------
    text : str
        The document with the fresh text in those slots, so that the line
        positions agree with the trace again.
    free : list of tuple
        The lines taken out of the slots, as ``(document line, text,
        dated)``. ``dated`` is True for section 9. ``check_free_slots``
        checks them.
    problems : list of str
        A problem if the headings differ.
    """
    want, have = split_sections(expected), split_sections(actual)
    if [h for h, _ in want] != [h for h, _ in have]:
        return actual, [], ["the section headings differ from a fresh render"]
    lines: list[str] = []
    free: list[tuple[int, str, bool]] = []
    start = 0  # index of the first line of the section in the document
    for (heading, fresh), (_, found) in zip(want, have):
        body = found
        first = start + (1 if heading else 0)
        if heading.startswith("## 11."):
            free += [(first + k + 1, x, False) for k, x in enumerate(found)]
            body = fresh
        elif heading.startswith("## 9."):
            fresh_trim, found_trim = list(fresh), list(found)
            while fresh_trim and not fresh_trim[-1]:
                fresh_trim.pop()
            while found_trim and not found_trim[-1]:
                found_trim.pop()
            if found_trim[: len(fresh_trim)] == fresh_trim:
                k0 = len(fresh_trim)
                free += [
                    (first + k0 + k + 1, x, True)
                    for k, x in enumerate(found_trim[k0:])
                ]
                body = fresh
        lines += ([heading] if heading else []) + body
        start += (1 if heading else 0) + len(found)
    return "\n".join(lines), free, []


def hidden_text(text: str) -> list[str]:
    """Name each feature of a free-slot line that can hide a word.

    The features are an invisible format character (Unicode category Cf),
    an HTML entity ``&...;``, an HTML tag or comment ``<...``, and, after
    NFKC, a letter outside the Latin script. Thus a Cyrillic look-alike is
    refused, and "Rössler" is not.
    """
    norm = unicodedata.normalize("NFKC", text)
    out = []
    if any(unicodedata.category(ch) == "Cf" for ch in text):
        out.append("an invisible format character")
    if HTML_ENTITY.search(norm):
        out.append("an HTML entity (&...;)")
    if HTML_TAG.search(norm):
        out.append("an HTML tag or comment")
    if any(
        ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in norm
    ):
        out.append("a letter outside the Latin script")
    return out


def line_core(text: str) -> str:
    """Return a line with NFKC applied and leading ``>`` and list marks cut.

    The heading tests use it, so they find a heading inside a quote or a
    list item.
    """
    norm = unicodedata.normalize("NFKC", text)
    return norm[LEADING_MARKS.match(norm).end() :]


def check_free_slots(
    free: list[tuple[int, str, bool]],
    constants: dict,
    floor: date | None,
    today: date | None = None,
) -> list[str]:
    """Return the problems of the text of the two free slots.

    Free text can say what the student thinks, but nothing that looks like
    a number, a status or a section. The module docstring gives the threat
    model and the limits. The slots are section 11 and
    the dated lines of section 9. A date must be a real calendar date, not
    before ``floor`` (the end of the official run) and not after
    ``today`` (default ``date.today()``). NFKC makes fullwidth and
    mathematical letters plain. Each line must pass these:

    * ``hidden_text`` finds nothing.
    * With ``*``, ``_`` and the backtick cut, the line has no numeric
      character (Unicode categories Nd, Nl and No, or any numeric value).
      The 14 hypothesis names such as H2a are allowed.
    * After NFKC and the cut of leading ``>`` and list marks, it is not a
      heading: a ``#`` line, or a line underlined by ``=`` or ``-``.
    * After NFKC and the cut of ``*``, ``_`` and the backtick, it has no
      bracketed capitalized token ``[...]``. It has no word of
      ``banned_phrases`` or ``free_slot_refused`` (whole words, case
      ignored), and no word that begins with a stem of ``free_slot_stems``.

    Each problem names its document line.
    """
    ids = {
        i["key"]
        for i in constants["identifiers"]
        if re.match(r"H\d[a-e]$", i["key"])
    }
    words = constants["banned_phrases"] + constants["free_slot_refused"]
    today = date.today() if today is None else today
    by_number = {number: text for number, text, _ in free}
    problems = []
    for number, text, dated in free:
        if not text.strip():
            continue
        where = f"line {number}"
        for reason in hidden_text(text):
            problems.append(f"{where}: {reason} in a free slot")
        if dated:
            found = DATED_LINE.match(text)
            try:
                when = date.fromisoformat(found.group(1)) if found else None
            except ValueError:
                when = None
            if found is None or when is None:
                problems.append(
                    f"{where}: extra section 9 line is not '- <real date>: "
                    f"text': {text!r}"
                )
                continue
            if floor is not None and when < floor:
                problems.append(f"{where}: date {when} is before the run ended")
            if when > today:
                problems.append(
                    f"{where}: date {when} is after today ({today})"
                )
            text = text[found.end() :]
        core = line_core(text)
        if core.startswith("#"):
            problems.append(f"{where}: heading inside a free slot")
        under = by_number.get(number + 1)
        if (
            not dated
            and under is not None
            and core.strip()
            and not SETEXT_UNDERLINE.fullmatch(core)
            and SETEXT_UNDERLINE.fullmatch(line_core(under))
        ):
            problems.append(
                f"{where}: setext heading (underlined by line {number + 1}) "
                "inside a free slot"
            )
        bare = MARKDOWN_NOISE.sub("", text)
        clean = HYPOTHESIS_ID.sub(
            lambda m: " " if m.group(0) in ids else m.group(0), bare
        )
        for ch in clean:
            if unicodedata.category(ch) in ("Nd", "Nl", "No") or (
                unicodedata.numeric(ch, None) is not None
            ):
                problems.append(
                    f"{where}: numeric character {ch!r} in a free slot "
                    "(write numbers as words)"
                )
                break
        plain = MARKDOWN_NOISE.sub("", unicodedata.normalize("NFKC", text))
        if BRACKET_CAPITAL.search(plain):
            problems.append(
                f"{where}: a bracketed capitalized token [..] inside a free slot"
            )
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", plain, re.I):
                problems.append(
                    f"{where}: refused word {word!r} in a free slot"
                )
        for stem in constants["free_slot_stems"]:
            if re.search(rf"\b{re.escape(stem)}", plain, re.I):
                problems.append(
                    f"{where}: word beginning with refused stem {stem!r} in a "
                    "free slot"
                )
    return problems


def run_end_date(official: dict) -> date | None:
    """Return the date the official run ended, or None if not stored."""
    try:
        return date.fromisoformat(official["provenance"]["end_utc"][:10])
    except (KeyError, TypeError, ValueError):
        return None


def diff_sections(expected: str, actual: str) -> list[str]:
    """Name the first section in which two documents differ."""
    problems = []
    want, have = split_sections(expected), split_sections(actual)
    if [h for h, _ in want] != [h for h, _ in have]:
        return ["the section headings differ from a fresh render"]
    for (heading, a), (_, b) in zip(want, have):
        if a != b:
            first = next(
                (k for k, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)),
            )
            problems.append(
                f"{heading or 'the preamble'!r} differs from a fresh render "
                f"at its line {first + 1}"
            )
    return problems


def check_rows(rows: list[dict], lines: list[str], sources: dict) -> list[str]:
    """Resolve each trace row again, and compare it with the document.

    Each row must name a known source that its section can quote. Its leaf
    must give the traced text, at the traced position. A constant must
    have a v3 citation. Returns the problems.
    """
    problems = []
    constants = sources["const"]
    for r in rows:
        try:
            where = f"row {r['id']} ({r['source']}:{r['path']})"
            if r["source"] not in sources:
                problems.append(f"{where}: unknown source")
                continue
            if not source_allowed(r["tag"], r["source"]):
                problems.append(
                    f"{where}: source not allowed in a "
                    f"{r['tag'] or 'plain'} section"
                )
            try:
                value = walk(sources[r["source"]], r["path"])
                raw, text = repr(value), fmt(value, r["spec"])
            except Missing:
                raw, text = MISSING, NOT_RECORDED
            if raw != r["raw"] or text != r["rendered"]:
                problems.append(
                    f"{where}: leaf gives {text!r}, trace says {r['rendered']!r}"
                )
            line, col = int(r["line"]), int(r["col"])
            found = (
                lines[line - 1][col : col + len(r["rendered"])]
                if 1 <= line <= len(lines)
                else ""
            )
            if found != r["rendered"]:
                problems.append(
                    f"{where}: document has {found!r} at line {line}"
                )
            if r["source"] == "const" and not const_citation(
                constants, r["path"]
            ):
                problems.append(f"{where}: constant without a v3 citation")
        except (KeyError, ValueError, TypeError, ToolError, Missing) as exc:
            problems.append(f"row {r.get('id')}: malformed ({exc!r})")
    return problems


def untraced_numbers(lines: list[str], rows: list[dict]) -> list[str]:
    """Return the lines with a digit that is not traced or an identifier.

    The function blanks the traced spans, then the identifier shapes of
    the study (``IDENTIFIER``). Each digit that remains is a number that
    the trace does not explain. The dated lines of section 9 are not in
    ``lines``, because ``merge_free_slots`` replaced them first. Number
    words ("forty-two") cannot be detected.
    """
    masked = list(lines)
    for r in rows:
        try:
            k, col, n = int(r["line"]) - 1, int(r["col"]), len(r["rendered"])
        except (KeyError, ValueError, TypeError):
            continue  # a malformed row is reported by ``check_rows``
        if 0 <= k < len(masked):
            masked[k] = masked[k][:col] + " " * n + masked[k][col + n :]
    bad = []
    for k, line in enumerate(masked):
        clean = IDENTIFIER.sub(" ", line)
        hit = re.search(r"\d", clean)
        if hit:
            bad.append(
                f"line {k + 1}: untraced number near {clean[hit.start() : hit.start() + 12]!r}"
            )
    return bad


def check_text(lines: list[str], sources: dict, rows: list[dict]) -> list[str]:
    """Return the problems of the document text, apart from the render.

    The checks are the banner, the banned and required phrases, the
    limitation words, the completeness of the tables, the PROVISIONAL
    marks and ``check_appendix``.
    """
    problems = []
    constants = sources["const"]
    official = sources["official"]
    expected = banner_rule(official["provenance"])
    if not lines or lines[0] != expected:
        problems.append(f"line 1 is not the provenance banner {expected!r}")
    if len(lines) < 2 or lines[1] != PRELIMINARY_LINE:
        problems.append("line 2 is not the PRELIMINARY line")
    tags = section_tags("\n".join(lines))
    for k, (line, tag) in enumerate(zip(lines, tags)):
        if tag in ("PRE-REGISTERED", "DEVELOPMENT"):
            for phrase in constants["banned_phrases"]:
                if phrase.lower() in line.lower():
                    problems.append(f"line {k + 1}: banned phrase {phrase!r}")
    text = "\n".join(lines)
    for phrase in constants["required_phrases"]:
        if phrase not in text:
            problems.append(f"missing required phrase {phrase!r}")
    start = text.find("## 10.")
    limits = text[start : text.find("## 11.")] if start >= 0 else ""
    for word in constants["limitation_keywords"]:
        if word.lower() not in limits.lower():
            problems.append(f"limitations lack {word!r}")
    paths = {(r["source"], r["path"]) for r in rows}
    systems = constants["systems"]
    for item in constants["identifiers"]:
        for s in systems:
            if (
                "official",
                f"verdicts/{item['key']}/by_system/{s}",
            ) not in paths:
                problems.append(
                    f"{item['key']} of {s} missing from the verdict table"
                )
        if ("official", f"verdicts/{item['key']}/verdict") not in paths:
            problems.append(f"identifier {item['key']} missing")
    for s in systems:
        block = (official.get("systems") or {}).get(s) or {}
        for part in constants["primary_parts"]:
            if ("official", f"systems/{s}/{part['estimate']}") not in paths:
                problems.append(f"primary part {s} {part['name']} missing")
        for gate in constants["gate_rows"]:
            for _, leaf, _ in gate["stats"]:
                if ("official", f"systems/{s}/{leaf}") not in paths:
                    problems.append(f"{gate['check']} of {s} missing")
        gate_pass = block.get("validation", {}).get("gate", {}).get("gate_pass")
        if gate_pass is not True:
            rows_s = [x for x in lines if x.startswith(f"| {s}")]
            if not rows_s or any("PROVISIONAL" not in x for x in rows_s):
                problems.append(
                    f"{s} failed the gate but a row lacks PROVISIONAL"
                )
            for r in rows:
                if r["source"] == "official" and r["path"].endswith(
                    f"/by_system/{s}"
                ):
                    line, col = int(r["line"]), int(r["col"]) + len(
                        r["rendered"]
                    )
                    if not lines[line - 1][col:].startswith(" PROVISIONAL"):
                        problems.append(
                            f"verdict cell {r['path']} lacks PROVISIONAL"
                        )
    for name in walk(official, "handling/totals"):
        if ("official", f"handling/totals/{name}") not in paths:
            problems.append(f"handling counter {name} missing")
    if ("official", "handling/failed_variants") not in paths:
        problems.append("failed_variants missing")
    problems += check_appendix(lines, sources, rows)
    return problems


def check_appendix(lines: list[str], sources: dict, rows: list[dict]) -> list[str]:
    """Return the problems of appendix A, apart from the render.

    Each rule reads the text, the trace rows and the stored flags, not the
    builder. With no ``dev:`` or ``ext:`` source, there are no problems.

    * Each table has a heading line with the development label and
      ``development seeds, exploratory, not confirmatory``. The trace rows
      in the table give its kind, ``dev:`` or ``ext:``, and there is
      exactly one. The seed ids after ``Seeds: `` are the sorted seed ids
      of the sources of that kind. An extension table also needs the
      extension words and ``per-system only, no overall verdict``.
    * No row quotes an overall verdict (``verdicts/<id>/verdict``).
    * A line that quotes a system with a stored ``gate_pass`` that is not
      true has PROVISIONAL. A system name from ``config/core_systems`` has
      the mark right after it if and only if its gate did not pass.
    * Each row of a ``dev:`` or ``ext:`` source is in a [DEVELOPMENT]
      section.
    """
    names = [n for n in sources if is_appendix_source(n)]
    if not names:
        return []
    problems = []
    tags = section_tags("\n".join(lines))
    by_line: dict[int, list[dict]] = {}
    for r in rows:
        try:
            by_line.setdefault(int(r["line"]), []).append(r)
        except (KeyError, ValueError, TypeError):
            continue  # a malformed row is reported by ``check_rows``
    for k, line in enumerate(lines):
        if tags[k] != "DEVELOPMENT":
            continue
        if not (line.startswith("|") and not lines[k - 1].startswith("|")):
            continue
        end = k
        while end + 1 < len(lines) and lines[end + 1].startswith("|"):
            end += 1
        kinds = {
            r["source"].split(":")[0]
            for n in range(k + 1, end + 2)
            for r in by_line.get(n, [])
            if is_appendix_source(r["source"])
        }
        lead = next((x for x in reversed(lines[:k]) if x.strip()), "")
        if len(kinds) != 1:
            problems.append(
                f"line {k + 1}: an appendix table must quote exactly one kind "
                f"of appendix source, found {sorted(kinds)}"
            )
            continue
        kind = kinds.pop()
        wanted = [APPENDIX_LABEL, APPENDIX_WORDS]
        if kind == "ext":
            wanted += [APPENDIX_EXT_WORDS, APPENDIX_PER_SYSTEM]
        if not lead.startswith(APPENDIX_LABEL) or any(w not in lead for w in wanted):
            problems.append(
                f"line {k + 1}: an appendix table lacks its development "
                f"label (needs {wanted})"
            )
        seeds = sorted(
            {
                str(walk(sources[n], "provenance/seed_id"))
                for n in names
                if n.startswith(f"{kind}:")
                and (sources[n].get("provenance") or {}).get("seed_id") is not None
            }
        )
        named = re.search(r"Seeds: ([^;]*);", lead)
        if not named or named.group(1) != ", ".join(seeds):
            problems.append(
                f"line {k + 1}: the seed ids of the label are "
                f"{named.group(1) if named else None!r}, the sources of this "
                f"table have {', '.join(seeds)!r}"
            )
    for r in rows:
        source = r["source"]
        if not is_appendix_source(source):
            continue
        where = f"row {r.get('id')} ({source}:{r['path']})"
        if r["tag"] != "DEVELOPMENT":
            problems.append(f"{where}: outside a [DEVELOPMENT] section")
        if APPENDIX_OVERALL.fullmatch(r["path"]):
            problems.append(f"{where}: an overall verdict is quoted")
        if source not in sources:
            continue
        listed = re.fullmatch(r"config/core_systems/(\d+)", r["path"])
        found = APPENDIX_SYSTEM.match(r["path"])
        try:
            system = (
                walk(sources[source], r["path"])
                if listed
                else (found.group(1) or found.group(2)) if found else None
            )
            if system is None:
                continue
            state = walk(
                sources[source], f"systems/{system}/validation/gate/gate_pass"
            )
        except Missing:
            state = None
        try:
            line = lines[int(r["line"]) - 1]
            after = line[int(r["col"]) + len(r["rendered"]) :]
        except (ValueError, IndexError, KeyError):
            continue  # a malformed row is reported by ``check_rows``
        marked = after.startswith(" PROVISIONAL") if listed else "PROVISIONAL" in line
        if state is not True and not marked:
            problems.append(
                f"{where}: the gate of {system} did not pass but the line "
                "lacks PROVISIONAL"
            )
        if listed and state is True and marked:
            problems.append(
                f"{where}: {system} passed its gate but is marked PROVISIONAL"
            )
    return problems

def load_sources(
    directory: Path, stem: str, override: dict
) -> tuple[dict, dict, dict]:
    """Read ``sources.json``, check the hashes, and read the sources again.

    Returns
    -------
    record, constants, sources : dict
        As ``run_check`` and the promoted figures need them.

    Raises
    ------
    ToolError
        If a file changed since the build, ``sources.json`` has no
        ``cwd``, or a guard fails.
    """
    record = read_json(directory / f"{stem}.sources.json")
    constants = read_json(CONSTANTS_PATH)
    paths = {
        name: Path(override.get(name) or path)
        for name, path in record["files"].items()
    }
    for name, path in paths.items():
        if not path.is_file() or sha256_of(path) != record["sha256"][name]:
            raise ToolError(f"{name} changed since the build: {path}")
    if not isinstance(record.get("cwd"), str):
        raise ToolError("sources.json has no cwd: rebuild the document")
    sources = read_sources(paths, constants, Path(record["cwd"]))
    sources["meta"] = make_meta(
        sources,
        record["sha256"],
        record["manifest"],
        record["release_ref"],
        stem,
        HERE.parent,
    )
    return record, constants, sources


def run_check(directory: Path, stem: str, override: dict) -> int:
    """Check the document in ``directory``, print problems, return 0 or 1.

    The steps are these:

    1. Check the hash of each source and apply the release guard again.
    2. Render a fresh copy with figures in a temporary directory.
    3. Compare it with the document, the trace and the three PNG files.
    4. Run the independent checks on the document text.
    """
    if read_json(directory / f"{stem}.sources.json").get("kind") == "appendix":
        return run_appendix_check(directory, stem, override)
    record, constants, sources = load_sources(directory, stem, override)
    actual = (directory / f"{stem}.md").read_text()
    with (directory / f"{stem}.trace.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh, builder = build_document(sources, constants, Path(tmp), stem)
        merged, free, extra = merge_free_slots(fresh, actual)
        problems += extra + diff_sections(fresh, merged)
        problems += check_free_slots(
            free, constants, run_end_date(sources["official"])
        )
        lines = merged.split("\n")
        if builder.meta != record["meta"]:
            problems.append("meta values differ from a fresh render")
        expected_rows = [
            [
                str(k),
                r.tag,
                r.source,
                r.path,
                r.spec,
                r.raw,
                r.rendered,
                str(r.line),
                str(r.col),
            ]
            for k, r in enumerate(builder.rows)
        ]
        got_rows = [[r.get(c, "") for c in TRACE_COLUMNS] for r in rows]
        if expected_rows != got_rows:
            problems.append("the trace file differs from a fresh render")
        for name in ("F1_primary", "F2_secondary", "F3_crosscheck"):
            old = directory / f"{stem}.figures" / f"{name}.png"
            new = Path(tmp) / f"{stem}.figures" / f"{name}.png"
            if not old.is_file() or old.read_bytes() != new.read_bytes():
                problems.append(f"figure {name} differs from a fresh render")
    problems += check_rows(rows, lines, sources)
    problems += untraced_numbers(lines, rows)
    problems += check_text(lines, sources, rows)
    for p in problems[:50]:
        print(f"CHECK FAIL: {p}")
    print(
        f"check {'FAILED' if problems else 'passed'}: {len(rows)} traced "
        f"values, {len(problems)} problems"
    )
    return 1 if problems else 0


# Promoted copy. The constants below are the exact list of pre-promotion
# labels and pointers. The plans are WU-0033-promoted-copy.md and
# WU-0034-promoted-figures.md in docs/archive/records/work/. This mode only
# writes a copy for the owner to place after the promotion entry. It
# removes nothing automatically.
# Line 1 of the preliminary document of the sealed run.
BANNER_LINE = "**CONFIRMATORY: UNPROMOTED**"
# Header lines that the promoted copy deletes.
HEADER_LINES = [BANNER_LINE, PRELIMINARY_LINE, ""]
# Substitutions of the promoted copy: (rule name, old text, new text).
LABEL_RULES = [
    ("R-TITLE", "# Preliminary findings for seed ", "# Findings for seed "),
    (
        "R-RULE",
        ' A "supported" verdict is always written '
        '"supported (preliminary, unpromoted)".',
        "",
    ),
    ("R-WORD", "supported (preliminary, unpromoted)", "supported"),
    ("R-RUN", " in this preliminary, unpromoted run", " in this run"),
]
# Appendix C sentence of the promoted copy.
TRACE_SENTENCE_NEW = (
    "Every number quoted above is listed with its source and leaf path in "
    "the trace file of the source document (the version before promotion), "
    "which stays beside that document and not in this directory. The "
    "`check` command of `tools/findings_build.py` verifies the source "
    "document against the sources; it does not apply to this promoted "
    "copy, whose only differences from it are the removed labels, the "
    "three figure links and this sentence."
)
# The provenance row that keeps its label in the promoted copy.
KEPT_LABEL_ROW = "| Label | CONFIRMATORY: UNPROMOTED |"
# A label word that must not remain in the promoted copy.
RESIDUAL_LABEL = re.compile(r"preliminary|unpromoted", re.I)


def trace_sentence_old(stem: str) -> str:
    """Return the appendix C sentence of the preliminary document."""
    return (
        "Every number quoted above is listed with its source and leaf path "
        f"in `{stem}.trace.csv`. Run the `check` command of "
        "`tools/findings_build.py` on this directory to verify the document "
        "against the sources."
    )


def promote_rules(src_stem: str | None, dst_stem: str | None) -> list:
    """Return the substitutions ``(name, old, new)`` of the promoted copy.

    The two pointer substitutions need both stems.
    """
    rules = list(LABEL_RULES)
    if src_stem is not None and dst_stem is not None:
        rules.append(
            (
                "E-FIG",
                f"({src_stem}.figures/",
                f"({dst_stem}.figures/",
            )
        )
        rules.append(
            ("E-TRACE", trace_sentence_old(src_stem), TRACE_SENTENCE_NEW)
        )
    return rules


def promote_lines(
    text: str, src_stem: str | None = None, dst_stem: str | None = None
) -> tuple[list[str], dict[str, int]]:
    """Return the promoted lines and the lines changed by each rule.

    Raises
    ------
    ToolError
        If the header lines are missing, or a rule matches nowhere. Also
        if a label that the list does not know remains, or, with stems, a
        pointer to the preliminary figures or trace.
    """
    lines = text.split("\n")
    if lines[: len(HEADER_LINES)] != HEADER_LINES:
        raise ToolError(
            "the document does not start with the three header lines "
            "(banner, PRELIMINARY line, blank line)"
        )
    body = lines[len(HEADER_LINES) :]
    rules = promote_rules(src_stem, dst_stem)
    counts = {name: 0 for name, _, _ in rules}
    out = []
    for line in body:
        for name, old, new in rules:
            if old in line:
                line = line.replace(old, new)
                counts[name] += 1
        out.append(line)
    unmatched = [n for n, c in counts.items() if c == 0]
    required = [n for n in unmatched if n not in ("E-FIG", "E-TRACE")]
    if required:
        raise ToolError(f"rule(s) {required} matched nowhere")
    residual = [
        k + 1 + len(HEADER_LINES)
        for k, line in enumerate(out)
        if RESIDUAL_LABEL.search(line) and line != KEPT_LABEL_ROW
    ]
    if residual:
        raise ToolError(
            f"residual label(s) not in the list at promoted lines {residual}"
        )
    if src_stem is not None and src_stem != dst_stem:
        left = [
            k + 1 + len(HEADER_LINES)
            for k, line in enumerate(out)
            if f"{src_stem}.figures/" in line or f"{src_stem}.trace.csv" in line
        ]
        if left:
            raise ToolError(
                f"pointer(s) to the preliminary figures or trace remain at "
                f"promoted lines {left}"
            )
    return out, counts


def promote_text(
    text: str, src_stem: str | None = None, dst_stem: str | None = None
) -> str:
    """Return the promoted copy of a preliminary document."""
    return "\n".join(promote_lines(text, src_stem, dst_stem)[0])


# The independent check of the promoted copy has two parts: a table of
# allowed character-level edits, written apart from LABEL_RULES, and a line
# alignment by difflib. It does not call promote_lines or promote_text.
ALLOWED_EDITS = [
    (' A "supported" verdict is always written "supported (preliminary, '
     'unpromoted)".', ""),
    ("Preliminary findings for", "Findings for"),
    (" (preliminary, unpromoted)", ""),
    ("preliminary, unpromoted ", ""),
]  # fmt: skip


def allowed_edits(src_stem: str | None, dst_stem: str | None) -> list:
    """Return the allowed edits, with the pointer edits when stems are given.

    The two pointer edits are written here as their own literals. They do
    not come from the constants of the substitution, so the check stays
    independent.
    """
    edits = list(ALLOWED_EDITS)
    if src_stem is not None and dst_stem is not None:
        edits.append((f"({src_stem}.figures/", f"({dst_stem}.figures/"))
        edits.append(
            (
                "Every number quoted above is listed with its source and "
                f"leaf path in `{src_stem}.trace.csv`. Run the `check` "
                "command of `tools/findings_build.py` on this directory to "
                "verify the document against the sources.",
                "Every number quoted above is listed with its source and "
                "leaf path in the trace file of the source document (the "
                "version before promotion), which stays beside that document "
                "and not in this directory. The `check` command of "
                "`tools/findings_build.py` verifies the source document "
                "against the sources; it does not apply to this promoted "
                "copy, whose only differences from it are the removed "
                "labels, the three figure links and this sentence.",
            )
        )
    return edits


def verify_label_diff(
    preliminary: str,
    promoted: str,
    src_stem: str | None = None,
    dst_stem: str | None = None,
) -> list[str]:
    """Return the problems of a promoted text against its preliminary one.

    The line alignment of the two texts (difflib) can hold only these:

    * the deletion of the three header lines.
    * equal lines.
    * replaced runs of equal length, in which each new line is the old
      line with edits of ``allowed_edits`` only.

    A label outside the kept provenance row must be gone. With stems, no
    pointer to the preliminary figures or trace can remain. Each other
    change is a problem: a digit, a verdict word, an inserted or deleted
    line, or a label left or put back elsewhere.
    """
    # Import here: only this check uses difflib.
    import difflib

    old = preliminary.split("\n")
    new = promoted.split("\n")
    if old[: len(HEADER_LINES)] != HEADER_LINES:
        return ["the preliminary document lacks the three header lines"]
    old = old[len(HEADER_LINES) :]
    edits = allowed_edits(src_stem, dst_stem)
    problems = []
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace" or i2 - i1 != j2 - j1:
            problems.append(
                f"{tag} hunk, preliminary lines {i1 + 4} to {i2 + 3}, "
                f"promoted lines {j1 + 1} to {j2}: not a label edit"
            )
            continue
        for k in range(i2 - i1):
            line = old[i1 + k]
            for found, repl in edits:
                line = line.replace(found, repl)
            if line != new[j1 + k]:
                problems.append(
                    f"promoted line {j1 + k + 1} differs from preliminary "
                    f"line {i1 + k + 4} by more than the allowed edits"
                )
    for k, line in enumerate(new):
        if RESIDUAL_LABEL.search(line) and line != KEPT_LABEL_ROW:
            problems.append(f"promoted line {k + 1}: a label remains")
        if (
            src_stem is not None
            and src_stem != dst_stem
            and (f"{src_stem}.figures/" in line or f"{src_stem}.trace.csv" in line)
        ):
            problems.append(f"promoted line {k + 1}: a pointer remains")
    return problems


# Number of lines of a figure title. Each line is one run of rows with ink.
TITLE_LINES = 2


def title_band_end(image) -> int:
    """Return the number of top rows that hold the title of a figure image.

    The band goes from row 0 to the end of the second run of rows with ink
    (a pixel that is not white). These runs are the two lines of the
    title. On the committed figures, the bands are F1 rows 16 to 47, F2 34
    to 65 and F3 21 to 52.

    Returns
    -------
    int
        The row after the band, or 0 if the image has no title band.
    """
    ink = ~(image[..., :3] == 1.0).all(axis=-1).all(axis=-1)
    runs = 0
    for i in range(len(ink)):
        if ink[i] and (i == 0 or not ink[i - 1]):
            runs += 1
        if runs == TITLE_LINES and ink[i] and (
            i + 1 == len(ink) or not ink[i + 1]
        ):
            return i + 1
    return 0


def verify_title_only(original_png: Path, promoted_png: Path) -> list[str]:
    """Return problems unless two figure PNGs differ only in the title band.

    The function reads both files as arrays (matplotlib ``imread``). The
    band covers the title of both images (``title_band_end``). Outside the
    band, the pixel arrays must be exactly equal (tolerance zero). Inside
    the band, they must differ.
    """
    # Import here: only the check of the promoted figures uses these.
    import numpy as np
    from matplotlib import image as mpimg

    a, b = mpimg.imread(original_png), mpimg.imread(promoted_png)
    if a.shape != b.shape:
        return [f"{promoted_png.name}: shape {b.shape} differs from {a.shape}"]
    # The two titles have different letters, so the soft edge of one can end a
    # row below the other. The band covers both titles.
    bands = title_band_end(a), title_band_end(b)
    band = max(bands) if all(bands) else 0
    problems = []
    if band == 0:
        problems.append(f"{original_png.name}: no title band found")
    elif not np.array_equal(a[band:], b[band:]):
        problems.append(
            f"{promoted_png.name}: pixels differ outside the title band "
            f"(rows 0 to {band})"
        )
    if band and np.array_equal(a[:band], b[:band]):
        problems.append(f"{promoted_png.name}: the title did not change")
    return problems


# File names of the figures F1 to F3, without the extension.
FIGURE_FILES = ["F1_primary", "F2_secondary", "F3_crosscheck"]


def render_promoted_figures(
    directory: Path, stem: str, override: dict, out_dir: Path
) -> list[Path]:
    """Render F1 to F3 with the promoted title into ``out_dir``.

    The sources are those of the preliminary build, with the hashes of its
    ``sources.json`` checked. Only the title differs.

    Raises
    ------
    ToolError
        If a source check fails.
    FigureLabelError
        If a figure text holds a pre-promotion word.
    """
    record, constants, sources = load_sources(directory, stem, override)
    seed_id = walk(sources["official"], "provenance/seed_id")
    with tempfile.TemporaryDirectory() as tmp:
        builder = Builder(
            sources,
            constants,
            Path(tmp),
            stem,
            title=promoted_title(str(seed_id)),
            figures_dir=out_dir,
        )
        for name in ("F1", "F2", "F3"):
            builder.figure(name)
    return [out_dir / f"{n}.png" for n in FIGURE_FILES]


def promote(args: argparse.Namespace) -> int:
    """Write the promoted copy of a document and check the difference.

    With figures (the default when the document has image links), the
    tool renders the three findings figures again with the promoted title,
    into ``<out stem>.figures`` next to ``--out``.

    Returns
    -------
    int
        0 for success, or 1 if a machine check failed (nothing is left
        behind).

    Raises
    ------
    ToolError
        For an input or usage error (exit code 2, nothing written).
    """
    # Import here: only this command moves and deletes directories.
    import shutil

    src, dst = Path(args.document), Path(args.out)
    if not src.is_file():
        raise ToolError(f"{src} is not a file")
    if not dst.parent.is_dir():
        raise ToolError(f"the folder of --out does not exist: {dst.parent}")
    figures_dst = dst.with_name(f"{dst.stem}.figures")
    for target in (dst, figures_dst):
        if target.exists() or target.is_symlink():
            raise ToolError(
                f"{target} exists: the preliminary files are never "
                "overwritten and nothing is replaced"
            )
    if src.resolve() == dst.resolve():
        raise ToolError("--out is the input document")
    pre = src.read_text()
    with_figures = (
        not args.no_figures and f"({src.stem}.figures/" in pre
    )
    src_stem = src.stem if not args.no_figures else None
    dst_stem = dst.stem if not args.no_figures else None
    if with_figures and not src.with_name(f"{src.stem}.sources.json").is_file():
        raise ToolError(
            "the document has image links but no sources file beside it to "
            "re-render them (use --no-figures for a text-only copy)"
        )
    lines, counts = promote_lines(pre, src_stem, dst_stem)
    figures_src = src.with_name(f"{src.stem}.figures")
    before = {
        p: p.read_bytes()
        for p in [src, *figures_src.glob("*.png")]
        if p.is_file()
    }
    created: list[Path] = []
    try:
        # The temporary directory is beside the output, so the final move
        # is a rename on one filesystem.
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            problems: list[str] = []
            if with_figures:
                new_dir = Path(tmp) / "figures"
                try:
                    made = render_promoted_figures(
                        src.parent, src.stem, {}, new_dir
                    )
                except FigureLabelError as exc:
                    made = []
                    problems.append(str(exc))
                for png in made:
                    original = figures_src / png.name
                    if not original.is_file():
                        problems.append(f"{original} is missing")
                    else:
                        problems += verify_title_only(original, png)
            if not problems:
                # Mode "x" opens with O_EXCL, which never follows a link.
                with dst.open("x") as handle:
                    handle.write("\n".join(lines))
                created.append(dst)
                problems += verify_label_diff(
                    pre, dst.read_text(), src_stem, dst_stem
                )
            if not problems and with_figures:
                # Added before the move, so the cleanup removes it if the
                # move fails.
                created.append(figures_dst)
                shutil.move(str(new_dir), str(figures_dst))
    except BaseException:
        for path in created:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        raise
    if problems:
        for path in created:
            path.unlink(missing_ok=True)
        print(
            "check failed, nothing was left behind:\n" + "\n".join(problems),
            file=sys.stderr,
        )
        return 1
    after = {p: p.read_bytes() for p in before}
    # This cannot occur, because nothing here writes to these files.
    if after != before:
        raise ToolError("a preliminary file changed")
    kept = sum(1 for line in lines if RESIDUAL_LABEL.search(line))
    print(
        f"promoted copy written to {dst}\n"
        + (f"promoted figures written to {figures_dst}\n" if with_figures else "")
        + f"lines: preliminary {len(pre.split(chr(10)))}, "
        f"promoted {len(lines)}\n"
        f"header lines deleted: {len(HEADER_LINES)}\n"
        + "\n".join(f"{n}: {c} lines" for n, c in counts.items())
        + f"\nresidual labels: {kept} (kept: provenance label row)"
        + "\nchecked on the bytes read back, by a line alignment and a "
        "separate table of allowed edits: only the header deletion, the "
        "label edits and the pointer edits differ"
        + (
            "; figures: pixels equal outside the title band, tolerance zero"
            if with_figures
            else ""
        )
        + "; the preliminary document, trace, sources and figures are not "
        "touched"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ren = sub.add_parser("render", help="write the document, trace and figures")
    ren.add_argument(
        "--official", required=True, help="run dir or results.json"
    )
    ren.add_argument(
        "--crosscheck", required=True, help="run dir or results.json"
    )
    ren.add_argument("--td", required=True, help="compare_runs text file")
    ren.add_argument(
        "--development",
        action="append",
        help="development run dir (appendix A); repeat it for an ensemble "
        "(the three systems of v3, one seed each)",
    )
    ren.add_argument(
        "--extension",
        action="append",
        help="development run dir of systems outside v3 (appendix A.2); "
        "repeat it for several runs",
    )
    ren.add_argument("--out", required=True)
    ren.add_argument("--stem", default="preliminary_findings")
    ren.add_argument("--release-ref", help="ledger-seq-<n>; confirmatory only")
    ren.add_argument(
        "--manifest-official", help="manifest SHA-256, results.json"
    )
    ren.add_argument(
        "--manifest-official-md", help="manifest SHA-256, RESULTS.md"
    )
    ren.add_argument(
        "--manifest-crosscheck", help="manifest SHA-256, cross-check"
    )
    app = sub.add_parser(
        "appendix",
        help="write the development appendix alone (no host document)",
    )
    app.add_argument("--development", action="append", help="development run dir; repeat")
    app.add_argument("--extension", action="append", help="extension run dir; repeat")
    app.add_argument("--out", required=True)
    app.add_argument("--stem", default="development_appendix")
    chk = sub.add_parser("check", help="verify a rendered document")
    chk.add_argument("directory")
    chk.add_argument("--stem", default="preliminary_findings")
    for name in ("official", "official_md", "crosscheck", "td", "dev"):
        chk.add_argument(
            f"--{name}", help=f"use this {name} file (hash is checked)"
        )
    pro = sub.add_parser(
        "promote",
        help="write a copy of the document without the pre-promotion labels",
    )
    pro.add_argument("--document", required=True, help="preliminary .md")
    pro.add_argument("--out", required=True, help="new file, never replaced")
    pro.add_argument(
        "--no-figures",
        action="store_true",
        help="text only: no figures, image links and trace sentence kept",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "render":
            return render(args)
        if args.command == "promote":
            return promote(args)
        if args.command == "appendix":
            return appendix(args)
        override = {
            n: getattr(args, n)
            for n in ("official", "official_md", "crosscheck", "td", "dev")
            if getattr(args, n)
        }
        return run_check(Path(args.directory), args.stem, override)
    except ToolError as exc:
        print(f"findings_build: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
