"""Test ``tools/findings_build.py``, the builder of the findings document.

The tool copies stored numbers and verdict words into a short document
without changes. It proves that the document says nothing else, and it
refuses to mix the sources that its sections keep apart. A wrong copy puts
a wrong number in front of the owner and the student. Thus the tests
compare the tool with references that do not come from the tool:

* Synthetic results with planted values. ``make_results`` builds a small
  ``results.json``. Each quoted leaf holds a value chosen by hand: the
  estimate of part ``i`` is ``0.1 + 0.01 i``, with an interval of plus or
  minus 0.05. The document, the trace and the figure arrays must show these
  values. Nothing is computed, so each comparison is exact equality.
* The stored comparison record ``docs/archive/records/work/
  WU-0003-9c-compare-R5R6.txt``. It is a ``compare_runs`` output, written
  before this tool existed. ``parse_td`` must return its 18 z values,
  maximum 2.26, sum of squares 15.77 and zero failing parts unchanged.
* The tables of the code and of the study design. The identifier list and
  the primary part paths are compared with ``lpcstudy.identifiers`` and
  ``tools/compare_runs.py``. The secondary leaf paths are typed below from
  the real DEV-2 ``results.json``. They do not come from the constants, so
  the check is not circular. Each band and bar is compared with the text of
  docs/study/proposal_and_methods_v3.md (v3).
* A list of perturbations. ``test_check_fails_on_every_perturbation``
  changes a built document in the ways that an earlier version missed: a
  swapped sentence, a blanked mark, a hidden number, a swapped figure and
  an edited source. ``check`` must fail on each.

A *TD* text is a ``compare_runs`` report of the loosest reproducibility
tier, for two runs whose data differ. The figures are F1 (primary forest
plot), F2 (secondary forest plot) and F3 (cross-check).

Tolerances: each check is exact. A float with a fixed format is
deterministic, so a tolerance can only hide a defect. Tests that need no
real figure replace the two drawing functions with a blank figure, so each
test takes a second or two. The figure tests and the determinism test draw
the real figures.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from argparse import Namespace
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "findings_build.py"
_SPEC = importlib.util.spec_from_file_location("findings_build", TOOL)
fb = importlib.util.module_from_spec(_SPEC)
sys.modules["findings_build"] = fb
_SPEC.loader.exec_module(fb)

CONSTANTS = json.loads(fb.CONSTANTS_PATH.read_text())
SYSTEMS = ["lorenz63", "rossler", "chua"]
RECORD = ROOT / "docs/archive/records/work/WU-0003-9c-compare-R5R6.txt"
V3 = ROOT / "docs/study/proposal_and_methods_v3.md"
DEV_BANNER = "**DEVELOPMENT (DEV-9): not a hypothesis test** · **UNPROMOTED**"
ALL_PARTS = (
    CONSTANTS["primary_parts"]
    + CONSTANTS["secondary_parts"]
    + CONSTANTS["qn_parts"]
)


def set_path(tree: dict, path: str, value: object) -> None:
    """Create the nested dict entries of ``path`` and set the leaf."""
    keys = path.split("/")
    for key in keys[:-1]:
        tree = tree.setdefault(key, {})
    tree[keys[-1]] = value


def make_results(
    kind: str = "development",
    gate: dict | None = None,
    backend: str = "cpu",
) -> dict:
    """Build a small results file whose every quoted leaf is planted."""
    confirmatory = kind == "confirmatory"
    out = {
        "config": {"core_systems": list(SYSTEMS)},
        "provenance": {
            "seed_id": "CONF-1" if confirmatory else "DEV-9",
            "seed_kind": kind,
            "label": (
                "CONFIRMATORY: UNPROMOTED"
                if confirmatory
                else "DEVELOPMENT (DEV-9): not a hypothesis test"
            ),
            "preset": "full",
            "commit": "c" * 40,
            "dirty": False,
            "complete": True,
            "wall_seconds": 12345.6,
            "start_utc": "2026-01-02T03:04:05+00:00",
            "end_utc": "2026-01-02T06:07:08+00:00",
            "device": {"backend": backend},
            "env": {"LPC_THREADS": "8"},
        },
        "systems": {},
        "verdicts": {},
        "handling": {
            "totals": {"error_clips": 0, "nu_cap_clips": 7},
            "by_system": {
                s: {"error_clips": 0, "nu_cap_clips": 2} for s in SYSTEMS
            },
            "failed_variants": 0,
            "skipped_variants": 0,
        },
    }
    words = ["pass", "fail", "inconclusive"]
    for n, s in enumerate(SYSTEMS):
        block = out["systems"][s] = {}
        for i, part in enumerate(ALL_PARTS):
            est = 0.1 + 0.01 * i + 0.001 * n
            set_path(block, part["estimate"], est)
            set_path(block, part["interval"], [est - 0.05, est + 0.05])
            if part["verdict"].endswith("/reading"):
                word = "reduces"
            elif part["verdict"].endswith("/role"):
                word = "reported"
            else:
                word = words[(i + n) % 3]
            set_path(block, part["verdict"], word)
            if part["level"]:
                set_path(block, part["level"], 1 - 0.05 / 3)
        flags = {f"V{k}": True for k in (1, 2, 4, 5, 6, 7)}
        flags["gate_pass"] = gate is None or gate.get(s, True)
        block.setdefault("validation", {})["gate"] = flags
        for gate_row in CONSTANTS["gate_rows"]:
            for _, leaf, _ in gate_row["stats"]:
                set_path(block, leaf, 0.5)
        block["H3a"] = {
            "chosen_K": 2,
            "n_per_regime": [10, 20],
            "n_events_per_regime": [4, 5],
            "n_censored_per_regime": [6, 15],
            "pairs": [[1, 0]],
            "logrank_p_raw": [0.004],
            "logrank_p_holm": [0.008],
        }
        block["gain_bound"] = {
            "fraction_within_bound": 0.9,
            "n_states": 90,
            "n_total_states": 100,
            "median_gain_lyapunov": 0.0,
            "max_gain_lyapunov": 2.0,
        }
        for k, item in enumerate(CONSTANTS["result_counts"]):
            set_path(block, item["leaf"], 100 * n + k)
        planted = {item["leaf"] for item in CONSTANTS["result_counts"]}
        for k, item in enumerate(CONSTANTS["reported_quantities"]):
            if item["leaf"] in planted:
                continue  # this leaf is also a result count, planted above
            if item["fmt"] == "d":
                set_path(block, item["leaf"], 7 * n + k)
            else:
                set_path(block, item["leaf"], 0.25 + 0.01 * k + 0.001 * n)
            if "ci" in item:
                set_path(block, item["ci"], [0.125, 0.375 + 0.01 * k])
        set_path(block, "H2c/best_single", "A1")
    for item in CONSTANTS["identifiers"]:
        out["verdicts"][item["key"]] = {
            "by_system": {s: "pass" for s in SYSTEMS},
            "verdict": "supported",
        }
    return out


def make_markdown(results: dict) -> str:
    """Build a RESULTS.md with the three parts the tool copies."""
    banner = fb.banner_rule(results["provenance"])
    lines = [
        "# Results",
        "",
        banner,
        "",
        "| ID | Hypothesis | a | Verdict | clip |",
        "|---|---|---|---|---|",
    ]
    for item in CONSTANTS["identifiers"]:
        key = "(reported)" if item["key"] == "gain_bound" else item["key"]
        lines.append(f"| {key} | text 2 | PASS | supported | none 1.5 \\| x |")
    lines += ["", "Interval labels, one per row (procedure):", ""]
    for item in CONSTANTS["identifiers"]:
        key = (
            "(reported)"
            if item["key"] == "gain_bound"
            else f"{item['key']} ({item['role']})"
        )
        lines.append(f"- {key} — procedure: blocks of 5; level: 95%")
    return "\n".join(lines + ["", "## Next"]) + "\n"


def make_td(
    differing: str | None = "2", tier: str | None = "TD", result: str = "PASS"
) -> str:
    """Build a compare_runs text with z values typed by hand.

    ``REFDIR`` and ``NEWDIR`` stand for the two run directories.
    ``render_args`` replaces them. The one listed leaf has the same stored
    value in both runs.
    """
    lines = [f"tier: {tier} (x)"] if tier else ["mode: --td-only"]
    lines += ["REF: REFDIR", "NEW: NEWDIR"]
    if differing is not None:
        lines.append(
            f"TD: {differing} verdict-type leaves differ (reported, no failure):"
        )
        lines.append(
            "      systems/lorenz63/H2a/part_i_verdict: 'pass' -> 'pass'"
        )
    lines.append("  system    part   d z_sym z_away  hw1/hw0  status")
    for n, s in enumerate(SYSTEMS):
        for k, p in enumerate(CONSTANTS["primary_parts"]):
            za = f"{0.5 + 0.1 * k + 0.01 * n:.2f}"
            lines.append(
                f"  {s:<9} {p['name']:<20} 0.0100 {za:>12} {za:>12} 1.000  ok"
            )
    lines.append(
        "  parts computed 18 of 18 expected (cannot be computed: 0); sum z^2 "
        "away 9.99, symmetric (information) 8.88; max z away 1.23, symmetric "
        "(information) 1.11; failing parts (z_away > 3.4) 0"
    )
    lines.append(f"RESULT: {result} (exit 0)")
    return "\n".join(lines) + "\n"


def write_run(directory: Path, results: dict) -> Path:
    """Write results.json and RESULTS.md into a run directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(json.dumps(results))
    (directory / "RESULTS.md").write_text(make_markdown(results))
    return directory


def render_args(tmp: Path, **extra) -> Namespace:
    """Make the arguments of ``render`` for synthetic runs under ``tmp``."""
    write_run(tmp / "official", extra.pop("official", None) or make_results())
    write_run(
        tmp / "cross", extra.pop("cross", None) or make_results(backend="gpu")
    )
    text = extra.pop("td", None) or make_td()
    text = text.replace("REFDIR", str(tmp / "official"))
    (tmp / "td.txt").write_text(text.replace("NEWDIR", str(tmp / "cross")))
    base = {
        "official": str(tmp / "official"),
        "crosscheck": str(tmp / "cross"),
        "td": str(tmp / "td.txt"),
        "development": None,
        "out": str(tmp / "out"),
        "stem": "doc",
        "release_ref": None,
        "manifest_official": None,
        "manifest_official_md": None,
        "manifest_crosscheck": None,
    }
    base.update(extra)
    return Namespace(**base)


@contextlib.contextmanager
def stub_figures():
    """Replace the two drawing functions with a blank figure (fast, exact)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            fb, "draw_panels", lambda *a, **k: plt.figure(figsize=(1, 1))
        )
        mp.setattr(
            fb, "draw_crosscheck", lambda *a, **k: plt.figure(figsize=(1, 1))
        )
        yield


def fast_build(tmp: Path, **extra) -> Path:
    """Render with stub figures and return the output directory."""
    args = render_args(tmp, **extra)
    with stub_figures():
        assert fb.render(args) == 0
    return Path(args.out)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Render once with real figures and a development appendix."""
    tmp = tmp_path_factory.mktemp("build")
    args = render_args(tmp)
    write_run(tmp / "dev", make_results())
    args.development = str(tmp / "dev")
    assert fb.render(args) == 0
    return tmp, Path(args.out)


@pytest.fixture(scope="module")
def fast(tmp_path_factory):
    """Make a clean build with stub figures and a development appendix."""
    tmp = tmp_path_factory.mktemp("fast")
    write_run(tmp / "dev", make_results())
    return fast_build(tmp, development=str(tmp / "dev"))


@pytest.fixture(scope="module")
def bad(tmp_path_factory):
    """Make a build in which chua fails both gates.

    Two verdicts of the build are not "pass".
    """
    tmp = tmp_path_factory.mktemp("bad")
    official = make_results(gate={"chua": False})
    official["verdicts"]["H2a"].update(verdict="not supported")
    official["verdicts"]["H2b"].update(verdict="inconclusive")
    return fast_build(
        tmp,
        official=official,
        cross=make_results(gate={"chua": False}, backend="gpu"),
    )


def doc_of(out: Path) -> str:
    """Return the text of the built document."""
    return (out / "doc.md").read_text()


def trace_of(out: Path) -> list[dict]:
    """Return the rows of the trace file of a build."""
    with (out / "doc.trace.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_trace(out: Path, rows: list[dict]) -> None:
    """Write ``rows`` as the trace file of a build."""
    with (out / "doc.trace.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def rebuilt(out: Path) -> dict:
    """Read the sources of a build again from its sources file."""
    record = json.loads((out / "doc.sources.json").read_text())
    paths = {n: Path(p) for n, p in record["files"].items()}
    return fb.read_sources(paths, CONSTANTS)


def check_copy(out: Path, tmp: Path, name: str, edit=None) -> int:
    """Copy a build, edit its text, run ``check`` and return the exit code."""
    copy_dir = tmp / name
    shutil.copytree(out, copy_dir)
    if edit is not None:
        path = copy_dir / "doc.md"
        text = path.read_text()
        new = edit(text)
        assert new != text, name
        path.write_text(new)
    with stub_figures():
        return fb.run_check(copy_dir, "doc", {})


# Tests against references that are independent of the tool.
def test_constants_match_code_tables() -> None:
    """Make sure that the identifiers and primary paths equal the code tables.

    Reference: ``lpcstudy.identifiers.HYPOTHESIS_TABLE`` (keys and roles) and
    ``tools/compare_runs.TD_PARTS`` (the 6 primary parts and their leaf
    paths). Both are defined independently of this tool. Exact equality.
    """
    sys.path.insert(0, str(ROOT))
    from lpcstudy.identifiers import HYPOTHESIS_TABLE

    table = [(h.key, h.role) for h in HYPOTHESIS_TABLE]
    mine = [(i["key"], i["role"]) for i in CONSTANTS["identifiers"]]
    assert sorted(mine) == sorted(table)
    spec = importlib.util.spec_from_file_location(
        "compare_runs", ROOT / "tools" / "compare_runs.py"
    )
    cr = importlib.util.module_from_spec(spec)
    sys.modules["compare_runs"] = cr
    spec.loader.exec_module(cr)
    theirs = [(n, "/".join(p), "/".join(i)) for n, p, i in cr.TD_PARTS]
    ours = [
        (p["name"], p["estimate"], p["interval"])
        for p in CONSTANTS["primary_parts"]
    ]
    assert ours == theirs


# Typed by hand from the leaf names of the real DEV-2 results.json, as a
# walk of its structure printed them. Not built from the constants.
REAL_LEAVES = {
    "H1a rho-1%": ("H1a/by_noise/0.01/ratio", "H1a/by_noise/0.01/ratio_ci", "H1a/by_noise/0.01/verdict"),
    "H1a rho-2%": ("H1a/by_noise/0.02/ratio", "H1a/by_noise/0.02/ratio_ci", "H1a/by_noise/0.02/verdict"),
    "H1b PLP": ("H1b/PLP/slope", "H1b/PLP/ci", "H1b/verdict"),
    "H1c PLP": ("H1c/PLP/median_ratio", "H1c/PLP/ci", "H1c/PLP/verdict"),
    "H1d analog seed": ("H1d/rows/analog_seed/spearman", "H1d/rows/analog_seed/interval", "H1d/rows/analog_seed/verdict"),
    "H1d estimation seed": ("H1d/rows/estimation_seed/spearman", "H1d/rows/estimation_seed/interval", "H1d/rows/estimation_seed/verdict"),
    "H1d growth": ("H1d/rows/growth/spearman", "H1d/rows/growth/interval", "H1d/rows/growth/verdict"),
    "H2c A4 - A2": ("H2c/A4_minus_A2/mean", "H2c/A4_minus_A2/ci", "H2c/A4_minus_A2/verdict"),
    "H2c A4 - A1": ("H2c/A4_minus_A1/mean", "H2c/A4_minus_A1/ci", "H2c/A4_minus_A1/verdict"),
    "H2c A4o - A2 (reported)": ("H2c/A4o_minus_A2/mean", "H2c/A4o_minus_A2/ci", "H2c/A4o_minus_A2/role"),
    "H2d": ("H2d/in_distribution_excess", "H2d/ci", "H2d/verdict"),
    "H2e rho-1%": ("H2e/by_noise/0.01/median_change", "H2e/by_noise/0.01/ci", "H2e/by_noise/0.01/verdict"),
    "H2e rho-2%": ("H2e/by_noise/0.02/median_change", "H2e/by_noise/0.02/ci", "H2e/by_noise/0.02/verdict"),
    "H3b weight tree": ("H3b/weight_lambda/importance", "H3b/weight_lambda/ci", "H3b/weight_lambda/verdict"),
    "H3b horizon tree D": ("H3b/D/value", "H3b/D/ci", "H3b/D/verdict"),
    "Q-N oracle logit w*": ("Q-N/oracle/logit_w_interior/delta_r2", "Q-N/oracle/logit_w_interior/ci", "Q-N/oracle/logit_w_interior/reading"),
    "Q-N oracle zero indicator": ("Q-N/oracle/w_zero_indicator/delta_r2", "Q-N/oracle/w_zero_indicator/ci", "Q-N/oracle/w_zero_indicator/reading"),
}  # fmt: skip


def test_secondary_leaf_paths_match_the_real_results_layout() -> None:
    """Make sure that secondary and Q-N paths equal a list from the real file.

    Q-N is the v3 question "how much does N add to the other three", for the
    noise sensitivity condition N.
    """
    parts = CONSTANTS["secondary_parts"] + CONSTANTS["qn_parts"]
    mine = {
        p["name"]: (p["estimate"], p["interval"], p["verdict"]) for p in parts
    }
    assert mine == REAL_LEAVES


def v3_text() -> str:
    """Return the v3 text without Markdown escapes and emphasis marks."""
    return V3.read_text().replace("\\", "").replace("*", "")


# Bands and bars: (band, an exact phrase of v3 section 2, 6 or 7 that states
# it).
BANDS = {
    "H2a(i)": ([None, 0.1], "(i) interval below 0.1"),
    "H2a(ii) zero": ([-0.1, 0.1], "(ii) every part's interval inside (−0.1, 0.1)"),
    "H2a(ii) interior": ([-0.1, 0.1], "(ii) every part's interval inside (−0.1, 0.1)"),
    "H2b(i)": ([0.0, None], "both lower bounds > 0"),
    "H2b(ii)": ([0.0, None], "both lower bounds > 0"),
    "H3c": ([None, 1.05], "upper bound ≤ 1.05"),
    "H1a rho-1%": ([0.75, 1.25], "ratio interval inside [0.75, 1.25] (closed)"),
    "H1b PLP": ([0.8, 1.2], "in [0.8, 1.2]"),
    "H1c PLP": ([0.8, 1.25], "in [0.8, 1.25]"),
    "H1d growth": ([0.7, None], "each lower bound ≥ 0.7"),
    "H2c A4 - A2": ([None, 0.0], "both upper bounds < 0"),
    "H2d": ([None, 0.1], "upper bound ≤ 0.10"),
    "H2e rho-1%": ([0.0, None], "lower bound > 0 at ρ = 1% and 2%"),
    "H3b weight tree": ([0.0, 0.2], "inside [0, 0.2)"),
    "H3b horizon tree D": ([0.0, None], "lower bound of D > 0"),
}  # fmt: skip
BARS = {
    "v1_bar": "relative error < 10⁻⁴",
    "v2_bar": "ratio in [0.8, 1.2]",
    "v4_bar": "median bootstrap half-width ≤ 0.05",
    "v5_bar": "maximum deviation < 0.01",
    "v6_bar": "< 10⁻³ σ_x",
    "v7_bar": "both in [0.9, 1.1]",
}


def test_bands_and_bars_equal_the_proposal() -> None:
    """Make sure that the v3 text states each band, edge and bar.

    Reference: the phrase typed in ``BANDS`` and ``BARS`` must occur in v3,
    sections 2, 6 and 7. The band in ``design_constants.json`` must equal the
    band typed beside it. The Q-N reading edges 0 and 0.05 are quoted from
    the reading table of v3, section 7.
    """
    text = v3_text()
    parts = {p["name"]: p for p in ALL_PARTS}
    for name, (band, phrase) in BANDS.items():
        assert phrase in text, (name, phrase)
        assert parts[name]["band"] == band, name
    for name, phrase in BARS.items():
        assert phrase in text, (name, phrase)
    bar_text = {k: CONSTANTS["constants"][k]["text"] for k in BARS}
    assert "10⁻⁴" in bar_text["v1_bar"] and "[0.8, 1.2]" in bar_text["v2_bar"]
    assert "≤ 0.05" in bar_text["v4_bar"] and "< 0.01" in bar_text["v5_bar"]
    assert "10⁻³" in bar_text["v6_bar"] and "[0.9, 1.1]" in bar_text["v7_bar"]
    assert "upper bound < 0.05, lower bound ≤ 0" in text
    assert all(q["lines"] == [0.0, 0.05] for q in CONSTANTS["qn_parts"])
    assert "1 − 0.05/3" in text and "about 7.3%" in text
    assert "a part disagrees if z > 3.4" in text
    assert CONSTANTS["constants"]["td_bound"]["text"] == "3.4"


def test_coverage_limit_quotes_v3_section_8() -> None:
    """Make sure that the coverage limitation is the v3, section 8 sentence."""
    cited = CONSTANTS["constants"]["coverage_limit"]["text"]
    sentence = cited.split(" (v3 §8")[0]
    assert sentence in v3_text()
    assert "false-verdict probability under dependence" in sentence


def test_every_constant_is_used() -> None:
    """Make sure that the template or the tool names each constant."""
    template = fb.TEMPLATE_PATH.read_text()
    source = TOOL.read_text()
    gate_json = json.dumps(CONSTANTS["gate_rows"])
    for name in CONSTANTS["constants"]:
        used = (
            f"const:{name}" in template
            or f'"{name}"' in source
            or f"'{name}'" in source
            or name in gate_json
            or name.startswith("caption_")
        )
        assert used, name


def test_parse_td_reproduces_stored_record() -> None:
    """Make sure that ``parse_td`` returns the strings of the stored record.

    Reference: the record ``WU-0003-9c-compare-R5R6.txt``. It has maximum
    z_away 2.26 (rossler H2b(i)), sum of z^2 15.77, 0 failing parts, 18
    parts, and the chua row ``H2a(i)`` with z_away 1.07. Exact equality.
    """
    td = fb.parse_td(RECORD)
    parts = [r for s in td["parts"].values() for r in s.values()]
    assert len(parts) == 18
    assert td["parts"]["chua"]["H2a(i)"]["z_away"] == "1.07"
    assert td["parts"]["rossler"]["H2b(i)"]["z_away"] == "2.26"
    assert max(float(r["z_away"]) for r in parts) == 2.26
    assert td["total"]["max_away"] == "2.26"
    assert td["total"]["sum_away"] == "15.77"
    assert td["total"]["failing"] == "0"
    assert td["total"]["differing"] == "52"


def test_absent_differing_count_is_never_a_number(tmp_path) -> None:
    """Make sure that an absent "leaves differ" line never reads as "0".

    ``compare_runs`` prints the line "verdict-type leaves differ" only when
    the count is not zero. Thus a TD report without it says "none listed".
    A text that is not TD says "not available". A text with no totals line
    is refused. A text that cannot support agreement must not select the
    agreement sentence.
    """
    cases = {
        "td_ok": (make_td(None), fb.NONE_LISTED),
        "td_other": (make_td(None, tier=None), fb.NOT_AVAILABLE),
    }
    for name, (text, expected) in cases.items():
        path = tmp_path / f"{name}.txt"
        path.write_text(text)
        assert fb.parse_td(path)["total"]["differing"] == expected
    broken = tmp_path / "broken.txt"
    broken.write_text("tier: TD\n")
    with pytest.raises(fb.ToolError, match="no TD totals"):
        fb.parse_td(broken)
    out = fast_build(tmp_path / "r", td=make_td(None, tier=None))
    text = doc_of(out)
    assert "differ between the two runs: not available" in text
    assert "differ between the two runs: 0" not in text
    # The count is not available, so no sentence can call it zero or
    # agreement.
    assert (
        "differ between the two runs: not available (the compare_runs text"
        in text
    )


def test_fmt_is_deterministic_and_strict() -> None:
    """Make sure that formats write the leaf exactly and refuse a wrong type."""
    assert [
        fb.fmt(0.123456, ".4g"),
        fb.fmt([0.1, 0.2], "ci:.1f"),
        fb.fmt(True, "yn"),
        fb.fmt("supported", "verdict"),
        fb.fmt("not supported", "verdict"),
        fb.fmt(None, ".3g"),
        fb.fmt(7, "d"),
    ] == [
        "0.1235",
        "[0.1, 0.2]",
        "yes",
        "supported (preliminary, unpromoted)",
        "not supported",
        "not computed",
        "7",
    ]
    for value, spec in (("text", ".3g"), (1.5, "d"), (1.5, "")):
        with pytest.raises(fb.ToolError):
            fb.fmt(value, spec)


# Tests of the scan for numerals.
LOOPHOLES = [
    "see `0.81` here",
    "item 3.5% of states",
    "a rate of .003",
    "[rate](0.42)",
    "the quantile p_0.99",
    "n=x1000",
    "shift W-0.5",
    "about 12 percent",
    "H2a is 5",
    "§7% of cases",
    "ABC-1234",
    "WU-0016.45",
    "V1.5",
    "freeze-12",
]
FINE = [
    "Lorenz-63 and Rössler: H2a(ii) at E4 with V1 to V7, DEC-0033 M2, §7 item 3",
    "WU-0016.4 and DEF-0018, P2(c) and A4o minus A2 (QA.11, LPC.PC.13), D6",
    "| lorenz63 | r0 | and rho-0.5% and rho-2% | SHA-256 | CONF-1 | DEV-2 |",
    "## 4. A heading",
]


def test_numeral_scan_catches_every_loophole() -> None:
    """Make sure that the scan reports a digit behind each mask.

    The patterns are typed here and do not come from the tool: backticks, a
    decimal after ``item``, a decimal with a leading dot, a link target, a
    digit after an underscore, a letter or a hyphen, an identifier lookalike
    with extra digits, and a plain number. Identifier shapes of the study
    pass.
    """
    for text in LOOPHOLES:
        assert fb.untraced_numbers([text], []), text
    for text in FINE:
        assert not fb.untraced_numbers([text], []), text


def test_template_is_number_free() -> None:
    """Make sure that the template has digits only in placeholders and IDs.

    The identifier shapes here are written independently of the tool.
    """
    text = re.sub(r"\{\{.*?\}\}", " ", fb.TEMPLATE_PATH.read_text())
    own = [
        r"§\s*M?\d+",
        r"\b[A-Z]{2,4}-\d{4}(?:\.\d)?",
        r"\b(?:CONF|DEV)-\d",
        r"\b(?:QA|PRIME|NVVUQ)\.\d+",
        r"\bLPC\.PC\.\d+",
        r"\b[HVEPADMFvr]\d",
        r"\bLorenz-63",
        r"\bfreeze-1",
        r"\bitem \d+",
        r"^#+ \d+\.",
    ]
    for line in text.split("\n"):
        for pattern in own:
            line = re.sub(pattern, " ", line)
        assert not re.search(r"\d", line), line


# Tests of the rendered document.
def test_banner_lines_and_check_pass(built) -> None:
    """Make sure that line 1 is the ``header_lines`` label and check passes.

    Reference: the banner strings typed here from the rule of
    ``report.header_lines``: a bold label, plus "· **UNPROMOTED**" unless
    the label already says UNPROMOTED. ``check`` draws the real figures
    again, and they equal the stored PNG files.
    """
    _, out = built
    lines = doc_of(out).split("\n")
    assert lines[0] == DEV_BANNER
    assert lines[1] == fb.PRELIMINARY_LINE
    assert fb.run_check(out, "doc", {}) == 0
    conf = make_results("confirmatory")["provenance"]
    assert fb.banner_rule(conf) == "**CONFIRMATORY: UNPROMOTED**"


def test_banner_rule_matches_report_module() -> None:
    """Make sure that the banner rule equals ``report.header_lines``."""
    sys.path.insert(0, str(ROOT))
    from lpcstudy.report import header_lines

    for kind in ("development", "confirmatory"):
        prov = {**make_results(kind)["provenance"], "config": {}}
        assert fb.banner_rule(prov) == header_lines(prov)[0]


def test_trace_quotes_every_leaf_exactly(fast) -> None:
    """Make sure that each trace row holds the planted leaf and its text.

    Reference: the planted values of ``make_results``. The estimate of the
    first primary part on lorenz63 is ``0.1`` and prints as ``0.1``.
    """
    rows = trace_of(fast)
    first = CONSTANTS["primary_parts"][0]["estimate"]
    row = next(r for r in rows if r["path"] == f"systems/lorenz63/{first}")
    assert row["rendered"] == format(0.1, ".4g")
    assert row["raw"] == repr(0.1)
    assert all(r["source"] in fb.SOURCES for r in rows)


def test_completeness_and_content(fast) -> None:
    """Make sure that the document has all identifiers, parts and counters.

    The document has 14 identifiers, 18 primary parts, the validation gate,
    gate check V7 (v3 section 6), the reference allocator A4o and the
    counters. Reference: the 14 keys of ``lpcstudy.identifiers`` (through
    ``test_constants_match_code_tables``) and the planted leaves.
    """
    text = doc_of(fast)
    lines = text.split("\n")
    for item in CONSTANTS["identifiers"]:
        pattern = rf"^\| {re.escape(item['key'])} \| {item['role']} \|"
        assert re.search(pattern, text, re.M)
    assert len([x for x in lines if "LM iteration" in x]) == 18
    assert "| error_clips | 0 | 0 | 0 | 0 |" in text
    assert "| nu_cap_clips | 7 | 2 | 2 | 2 |" in text
    assert "Failed robustness variants: 0." in text
    assert "reported, v1 statistic, v3 screen pending" in text
    assert "Every system passed the validation gate" in text
    for check in ("V1", "V2", "V3", "V4", "V5", "V6", "V7"):
        assert f"| lorenz63 | {check} |" in text
    for rho in ("0.5%", "1%", "2%", "5%"):
        assert f"| lorenz63 | V7 | efficiency_median rho-{rho} |" in text
    assert [
        x for x in lines if "A4o - A2 (reported)" in x and "| reported |" in x
    ]
    labels = [x for x in lines if x.startswith("- ") and "procedure" in x]
    assert len(labels) == 14
    assert "rounded to four-digit precision" in text


def test_design_levels_are_marked_and_counted(fast) -> None:
    """Make sure that a design-value level says so and its cells are counted."""
    lines = doc_of(fast).split("\n")
    note = CONSTANTS["constants"]["level_design_note"]["text"]
    primary = [x for x in lines if "LM iteration" in x]
    flagged = [x for x in primary if note in x]
    # H2a(i), H2a(ii) zero, H2a(ii) interior and H2b(i) store no level.
    assert len(flagged) == 12
    assert all("H2b(ii)" not in x and "| H3c |" not in x for x in flagged)
    assert "Level cells that show a design value: 12." in lines


def test_language_rules(fast) -> None:
    """Make sure that no banned phrase is in a PRE-REGISTERED section.

    The required text must also be present.
    """
    text = doc_of(fast)
    tags = fb.section_tags(text)
    pre = "\n".join(
        x for x, t in zip(text.split("\n"), tags) if t == "PRE-REGISTERED"
    ).lower()
    for phrase in CONSTANTS["banned_phrases"]:
        assert phrase not in pre
    assert 'The error of "not supported" is not controlled this way' in text
    assert "supported (preliminary, unpromoted)" in text
    edited = text.replace(
        "## 5. The three", "We note that this proves it.\n\n## 5. The three", 1
    )
    problems = fb.check_text(edited.split("\n"), rebuilt(fast), trace_of(fast))
    assert any("banned phrase" in p for p in problems)


def test_student_section_has_no_numbers(fast) -> None:
    """Make sure that the STUDENT section has no placeholder and no digit."""
    text = doc_of(fast)
    tags = fb.section_tags(text)
    assert not [r for r in trace_of(fast) if r["tag"] == "STUDENT"]
    student = [
        x for x, t in zip(text.split("\n"), tags) if t == "STUDENT" and x
    ]
    assert student and not fb.untraced_numbers(student, [])


def test_missing_leaf_is_counted(tmp_path) -> None:
    """Make sure that a missing or null leaf reads so and is counted."""
    results = make_results()
    del results["systems"]["chua"]["H3a"]["n_events_per_regime"]
    first = CONSTANTS["primary_parts"][0]
    set_path(results["systems"]["rossler"], first["estimate"], None)
    out = fast_build(tmp_path, official=results)
    text = doc_of(out)
    assert 'Leaves not found in the sources, written "not recorded": 2.' in text
    assert 'Null leaves written "not computed": 1.' in text
    assert 'Cells written "not recorded" so far: 2.' in text
    assert "official:systems/chua/H3a/n_events_per_regime/0" in text
    assert "| not computed |" in text
    with stub_figures():
        assert fb.run_check(out, "doc", {}) == 0


def _write(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` and return the path."""
    path.write_text(text)
    return path


def test_missing_system_fails_closed(tmp_path) -> None:
    """Make sure that a system absent from the results never shrinks a table.

    The test deletes chua from ``systems``. The document still has all 18
    primary rows, a chua column, "not recorded" cells and PROVISIONAL on
    each chua row. A ``core_systems`` that is not the three v3 systems is
    refused.
    """
    results = make_results()
    del results["systems"]["chua"]
    out = fast_build(tmp_path / "a", official=results)
    text = doc_of(out)
    assert len([x for x in text.split("\n") if "LM iteration" in x]) == 18
    chua = [x for x in text.split("\n") if x.startswith("| chua")]
    assert chua and all("PROVISIONAL" in x for x in chua)
    assert "not recorded" in text
    header = next(x for x in text.split("\n") if x.startswith("| ID | Role"))
    assert "chua" in header
    with stub_figures():
        assert fb.run_check(out, "doc", {}) == 0
    short = make_results()
    short["config"]["core_systems"] = ["lorenz63", "rossler"]
    run = write_run(tmp_path / "b", short)
    with pytest.raises(fb.ToolError, match="core_systems"):
        fb.read_sources(
            {
                "official": run / "results.json",
                "official_md": run / "RESULTS.md",
                "crosscheck": run / "results.json",
                "td": _write(tmp_path / "td.txt", make_td()),
            },
            CONSTANTS,
        )


def test_no_recomputation(tmp_path) -> None:
    """Make sure that the tool shows a planted verdict and does not compute it.

    The tool imports no verdict function. The planted ``H3c`` verdict of
    lorenz63 is "fail", but its interval is well inside the band (upper
    bound below 1.05). The document must show the stored word, not a
    recomputed one.
    """
    source = TOOL.read_text()
    for name in ("criterion_verdict", "combine_verdicts", "overall_verdict"):
        assert name not in source
    assert "import lpcstudy" not in source and "from lpcstudy" not in source
    results = make_results()
    leaf = CONSTANTS["primary_parts"][5]
    block = results["systems"]["lorenz63"]
    set_path(block, leaf["estimate"], 0.5)
    set_path(block, leaf["interval"], [0.4, 0.6])
    set_path(block, leaf["verdict"], "fail")
    results["verdicts"]["H3c"]["by_system"]["lorenz63"] = "fail"
    results["verdicts"]["H3c"]["verdict"] = "inconclusive"
    text = doc_of(fast_build(tmp_path, official=results))
    assert re.search(
        r"\| lorenz63 \| H3c \| 0.5 \| \[0.4, 0.6\] \| .* \| fail \|", text
    )
    assert re.search(
        r"^\| H3c \| primary \| fail \| pass \| pass \| inconclusive \|",
        text,
        re.M,
    )


def test_band_edge_rounding_is_disclosed(tmp_path) -> None:
    """Make sure that the document discloses the rounding of band edges.

    A printed endpoint can equal a band edge that the stored endpoint does
    not reach. Planted: the lower endpoint of the lorenz63 H1d growth row is
    0.699996 (band edge 0.7, closed), and the stored verdict is
    "inconclusive". The table prints 0.7 (four digits) beside the stored
    word, and the document says that endpoints are rounded.
    """
    results = make_results()
    leaf = next(
        p for p in CONSTANTS["secondary_parts"] if p["name"] == "H1d growth"
    )
    block = results["systems"]["lorenz63"]
    set_path(block, leaf["interval"], [0.699996, 0.9])
    set_path(block, leaf["verdict"], "inconclusive")
    text = doc_of(fast_build(tmp_path, official=results))
    row = next(
        x for x in text.split("\n") if x.startswith("| lorenz63 | H1d growth")
    )
    assert "[0.7, 0.9]" in row and "inconclusive" in row
    assert "unrounded endpoints" in text


# Tests of the release guard.
def conf_args(tmp: Path) -> Namespace:
    """Make the arguments of a confirmatory render."""
    return render_args(
        tmp,
        official=make_results("confirmatory"),
        cross=make_results("confirmatory", backend="gpu"),
    )


def test_guard_refuses_unsafe_inputs(tmp_path, monkeypatch) -> None:
    """Make sure that the release guard fails closed.

    Refused inputs:

    * a confirmatory file without a release reference, or with a reference
      that is not ``ledger-seq-<n>``,
    * missing or wrong manifest hashes,
    * a commit that is not freeze-1.

    Only a complete input is accepted. Then ``check`` verifies the recorded
    hashes again.
    """
    monkeypatch.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
    args = conf_args(tmp_path / "c")
    with pytest.raises(fb.ToolError, match="release-ref"):
        fb.render(args)
    for bad_ref in ("x", "ledger-seq-", "ledger-seq-1 ", "seq-4"):
        args.release_ref = bad_ref
        with pytest.raises(fb.ToolError, match="release-ref"):
            fb.render(args)
    args.release_ref = "ledger-seq-17"
    with pytest.raises(fb.ToolError, match="manifest hash"):
        fb.render(args)
    base = tmp_path / "c"
    sha = {
        "official": fb.sha256_of(base / "official" / "results.json"),
        "official_md": fb.sha256_of(base / "official" / "RESULTS.md"),
        "crosscheck": fb.sha256_of(base / "cross" / "results.json"),
    }
    args.manifest_official = sha["official"]
    args.manifest_official_md = "0" * 64
    args.manifest_crosscheck = sha["crosscheck"]
    with pytest.raises(fb.ToolError, match="differs from the manifest"):
        fb.render(args)
    args.manifest_official_md = "z" * 64
    with pytest.raises(fb.ToolError, match="64 hex"):
        fb.render(args)
    args.manifest_official_md = sha["official_md"]
    monkeypatch.setattr(fb, "git_freeze_commit", lambda root: "d" * 40)
    with pytest.raises(fb.ToolError, match="not freeze-1"):
        fb.render(args)
    monkeypatch.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
    with stub_figures():
        assert fb.render(args) == 0
    out = Path(args.out)
    assert doc_of(out).split("\n")[0] == "**CONFIRMATORY: UNPROMOTED**"
    assert "equals freeze-1" in doc_of(out)
    assert "ledger-seq-17" in doc_of(out)
    record = json.loads((out / "doc.sources.json").read_text())
    assert record["manifest"]["official_md"] == sha["official_md"]
    assert record["release_ref"] == "ledger-seq-17"
    with stub_figures():
        assert fb.run_check(out, "doc", {}) == 0
        record["manifest"]["official"] = "1" * 64
        (out / "doc.sources.json").write_text(json.dumps(record))
        with pytest.raises(fb.ToolError, match="differs from the manifest"):
            fb.run_check(out, "doc", {})


def test_guard_refuses_inconsistent_kind_and_development_file(tmp_path) -> None:
    """Make sure that the seed ID and kind agree, as ``--development`` needs."""
    spoof = make_results("development")
    spoof["provenance"]["seed_id"] = "CONF-1"
    args = render_args(
        tmp_path / "a", official=spoof, cross=copy.deepcopy(spoof)
    )
    with pytest.raises(fb.ToolError, match="do not describe"):
        fb.render(args)
    labeled = make_results("development")
    labeled["provenance"]["label"] = "CONFIRMATORY: UNPROMOTED"
    args = render_args(
        tmp_path / "b", official=labeled, cross=copy.deepcopy(labeled)
    )
    with pytest.raises(fb.ToolError, match="do not describe"):
        fb.render(args)
    args = render_args(tmp_path / "c")
    write_run(tmp_path / "c" / "conf", make_results("confirmatory"))
    args.development = str(tmp_path / "c" / "conf")
    with pytest.raises(fb.ToolError, match="must be a development run"):
        fb.render(args)
    mixed = render_args(
        tmp_path / "d", cross=make_results("confirmatory", backend="gpu")
    )
    with pytest.raises(fb.ToolError, match="different kinds"):
        fb.render(mixed)


def test_results_md_is_hashed(fast, tmp_path) -> None:
    """Make sure that sources.json hashes RESULTS.md and refuses an edit."""
    record = json.loads((fast / "doc.sources.json").read_text())
    assert set(record["sha256"]) >= {
        "official",
        "official_md",
        "crosscheck",
        "td",
    }
    md = Path(record["files"]["official_md"])
    other = tmp_path / "RESULTS.md"
    other.write_text(md.read_text().replace("blocks of 5", "blocks of 9"))
    with stub_figures(), pytest.raises(fb.ToolError, match="changed since"):
        fb.run_check(fast, "doc", {"official_md": str(other)})


# Tests of ``check``: the free slots and the list of perturbations.
def test_free_slots_accept_only_their_content(fast, tmp_path) -> None:
    """Make sure that only section 11 and dated section 9 lines can change.

    Accepted: new words in section 11, and an appended ``- date: text`` line
    in section 9. Refused: a digit in either slot, an extra line without a
    date in section 9, and an edited rendered line of section 9.
    """
    student = "The student writes this section"
    appended = "- 2026-10-19: {}\n\n## 10. Limitations"
    cases = [
        ("s11 words", lambda t: t.replace(student, "In my words, " + student), 0),
        ("s11 digit", lambda t: t.replace(student, "I found 12 cases. " + student), 1),
        ("s9 dated", lambda t: t.replace("## 10. Limitations", appended.format("compared, no change.")), 0),
        ("s9 dated digit", lambda t: t.replace("## 10. Limitations", appended.format("agreed to 5 digits.")), 1),
        ("s9 undated", lambda t: t.replace("## 10. Limitations", "Regeneration agreed.\n\n## 10. Limitations"), 1),
        ("s9 edited", lambda t: t.replace("pending", "done"), 1),
    ]  # fmt: skip
    for name, edit, expected in cases:
        assert (
            check_copy(fast, tmp_path, name.replace(" ", "_"), edit) == expected
        ), name


def swap(old: str, new: str):
    """Return an edit that replaces the first ``old`` with ``new``."""
    return lambda text: text.replace(old, new, 1)


def test_check_fails_on_every_perturbation(fast, bad, tmp_path) -> None:
    """Make sure that each perturbation of a built document fails ``check``.

    The list comes from an independent review of earlier versions of the
    tool. On the clean build, and on the build where chua failed the gate,
    each edit below must give exit 1.
    """
    wording = CONSTANTS["wording"]
    intro = "## 1. The question\n"
    clean = {
        "number edited": swap("| 0.1 |", "| 0.2 |"),
        "banner": swap(DEV_BANNER, "**CONFIRMATORY: UNPROMOTED**"),
        "preliminary line": swap(fb.PRELIMINARY_LINE + "\n", ""),
        "mode notice": swap(
            "**DEVELOPMENT DRY RUN (WU-0020.3).** Every number below comes "
            "from a development seed. It rehearses the build and is not a "
            "result of the study.",
            "Results of the study.",
        ),
        "decision rule": swap("fails on at least one system", "fails on all of three systems"),
        "limitation softened": swap("cannot be resolved at these sample sizes", "can be resolved at these sample sizes"),
        "H3a cannot fail": swap("H3a cannot fail", "H3a passed"),
        "supported wording": swap("Pass on all three systems", "Pass on two of three systems"),
        "chua rows dropped": lambda t: "\n".join(x for x in t.split("\n") if not x.startswith("| chua")),
        "section added": lambda t: t + "\n## 12. Extra\n\nText.\n",
        "hidden backtick number": swap(intro, intro + "\n`0.81`\n"),
        "hidden item number": swap(intro, intro + "\nitem 3.5%\n"),
        "hidden leading dot": swap(intro, intro + "\n.003\n"),
        "hidden link number": swap(intro, intro + "\n[rate](0.42)\n"),
        "hidden underscore": swap(intro, intro + "\np_0.99\n"),
        "hidden glued number": swap(intro, intro + "\nn=x1000\n"),
        "hidden hyphen number": swap(intro, intro + "\nW-0.5\n"),
        "figure link": swap("![F1](", "![F9]("),
    }  # fmt: skip
    for name, edit in clean.items():
        label = "c-" + name.replace(" ", "_")
        assert check_copy(fast, tmp_path, label, edit) == 1, name
    box = "> " + wording["gate_failure"]
    dropped = r"^(\| H2a \|.*?) PROVISIONAL"
    broken = {
        "gate box all-clear": swap(box, "> " + wording["gate_ok"]),
        "gpu gate sentence swapped": swap(wording["gpu_gate_failed"].format(systems="chua"), wording["gpu_gate_ok"]),
        "gpu bound sentence swapped": swap("No primary part exceeds the bound", "At least one primary part exceeds the bound"),
        "H2a sentence swapped": swap(wording["not supported"], wording["supported"]),
        "mark dropped on a chua row": swap("| chua PROVISIONAL | V1 |", "| chua | V1 |"),
        "verdict cell mark blanked": lambda t: re.sub(dropped, lambda m: m.group(1) + " " * 12, t, count=1, flags=re.M),
        "verdict cell mark deleted": lambda t: re.sub(dropped, r"\1", t, count=1, flags=re.M),
    }  # fmt: skip
    for name, edit in broken.items():
        label = "b-" + name.replace(" ", "_")
        assert check_copy(bad, tmp_path, label, edit) == 1, name


def test_check_fails_on_edited_inputs(fast, tmp_path) -> None:
    """Make sure that an edited trace, source or bad trace row fails ``check``.

    A malformed trace row (unknown source, unknown constant path, a line that
    is not a number) gives a message and exit 1, not a traceback.
    """
    out = tmp_path / "trace"
    shutil.copytree(fast, out)
    rows = trace_of(out)
    rows[10]["rendered"] = "999"
    write_trace(out, rows)
    with stub_figures():
        assert fb.run_check(out, "doc", {}) == 1
    out = tmp_path / "malformed"
    shutil.copytree(fast, out)
    rows = trace_of(out)
    rows[3]["source"] = "nowhere"
    rows[4].update(source="const", path="constants/not_there/text")
    rows[5]["line"] = "x"
    write_trace(out, rows)
    with stub_figures():
        assert fb.run_check(out, "doc", {}) == 1
    record = json.loads((fast / "doc.sources.json").read_text())
    changed = tmp_path / "results.json"
    original = Path(record["files"]["official"]).read_text()
    changed.write_text(original.replace("0.1", "0.2", 1))
    with stub_figures(), pytest.raises(fb.ToolError, match="changed since"):
        fb.run_check(fast, "doc", {"official": str(changed)})


def test_cross_tag_violation_is_refused(fast) -> None:
    """Make sure that a wrong-source row in each tag fails the row check."""
    rows = trace_of(fast)
    wrong = {
        "PRE-REGISTERED": "crosscheck",
        "CROSS-CHECK": "official",
        "DEVELOPMENT": "official",
        "DIAGNOSTIC": "crosscheck",
    }
    lines = doc_of(fast).split("\n")
    for tag, source in wrong.items():
        row = next(r for r in rows if r["tag"] == tag)
        changed = [dict(r) for r in rows]
        changed[int(row["id"])]["source"] = source
        problems = fb.check_rows(changed, lines, rebuilt(fast))
        assert any("not allowed" in p for p in problems), tag
    # ``official_words`` is the official file under a second name. Only
    # [CROSS-CHECK] allows it, and each other tag refuses it.
    for tag in ("PRE-REGISTERED", "DIAGNOSTIC", "DEVELOPMENT", ""):
        row = next(r for r in rows if r["tag"] == tag)
        changed = [dict(r) for r in rows]
        changed[int(row["id"])]["source"] = "official_words"
        problems = fb.check_rows(changed, lines, rebuilt(fast))
        assert any("not allowed" in p for p in problems), tag
    assert {r["tag"] for r in rows if r["source"] == "official_words"} == {
        "CROSS-CHECK"
    }
    assert {r["tag"] for r in rows if r["source"] == "dev"} == {"DEVELOPMENT"}
    assert {r["tag"] for r in rows if r["source"] in ("td", "crosscheck")} == {
        "CROSS-CHECK",
        "",
    }


def test_limitations_keywords_checked(fast) -> None:
    """Make sure that a removed limitation fails the check."""
    text = doc_of(fast).replace("Doubled thinning", "Other")
    problems = fb.check_text(text.split("\n"), rebuilt(fast), trace_of(fast))
    assert any("Doubled thinning" in p for p in problems)


def test_gate_failure_marks_system_provisional(bad) -> None:
    """Make sure that a failed gate marks each row of its system PROVISIONAL.

    Reference: the planted ``gate_pass`` is False for chua only. Each table
    row that starts with "| chua" has the mark, and so do the verdict-table
    cells of chua. The rossler rows do not, and the gate box says so.
    """
    text = doc_of(bad)
    lines = text.split("\n")
    chua = [x for x in lines if x.startswith("| chua")]
    assert chua and all("PROVISIONAL" in x for x in chua)
    assert not [
        x for x in lines if x.startswith("| rossler") and "PROVISIONAL" in x
    ]
    row = next(x for x in lines if x.startswith("| H2a | primary"))
    assert row.count("PROVISIONAL") == 1
    assert "GATE FAILURE" in text
    assert "The GPU validation gate did not pass on chua" in text
    assert "H2a**: not supported" in text
    assert CONSTANTS["wording"]["reading:H2a"] in text


# Tests of the figures.
def test_figure_arrays_equal_stored_leaves() -> None:
    """Make sure that F1 draws exactly the stored estimates and endpoints.

    Reference: the planted leaves of ``make_results``. Matplotlib stores
    float64 data unchanged, so equality is exact. For each system, each
    panel draws one interval line and then one marker line.
    """
    results = make_results()
    parts = CONSTANTS["primary_parts"]
    panels = fb.panel_data(results, parts, SYSTEMS, CONSTANTS)
    fig = fb.draw_panels(panels, 3, "label", {s: False for s in SYSTEMS})
    axes = [a for a in fig.axes if a.get_visible() and a.lines]
    assert len(axes) == 6
    for ax, part in zip(axes, parts):
        lines = ax.get_lines()
        for n, s in enumerate(SYSTEMS):
            block = results["systems"][s]
            est, ci = block, block
            for key in part["estimate"].split("/"):
                est = est[key]
            for key in part["interval"].split("/"):
                ci = ci[key]
            assert list(lines[2 * n].get_xdata()) == ci
            assert list(lines[2 * n + 1].get_xdata()) == [est]
    plt.close(fig)


def test_figure_marks_levels_status_and_reference_lines() -> None:
    """Make sure that the figures obey the figure rules.

    * A system that failed the gate is named PROVISIONAL.
    * Verdicts have different markers.
    * Each panel states its level, and the title has the status line.
    * Q-N panels draw dashed lines at the two reading edges and no band.
    * The three H2c rows have one panel for each system.
    """
    results = make_results()
    parts = CONSTANTS["primary_parts"][:1]
    panels = fb.panel_data(results, parts, SYSTEMS, CONSTANTS)
    marks = dict(zip(SYSTEMS, (False, False, True)))
    fig = fb.draw_panels(panels, 1, "LABEL", marks)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "lorenz63",
        "rossler",
        "chua PROVISIONAL",
    ]
    lines = [ln for ln in ax.get_lines() if ln.get_marker() != "None"]
    assert len({ln.get_marker() for ln in lines}) == 3
    assert "level 0.9833 (design value)" in ax.get_title()
    title = fig._suptitle.get_text()
    assert "LABEL" in title and fb.PRELIMINARY_LINE in title
    plt.close(fig)
    qn = fb.panel_data(results, CONSTANTS["qn_parts"], SYSTEMS, CONSTANTS)
    fig = fb.draw_panels(qn, 2, "L", {s: False for s in SYSTEMS})
    for ax in fig.axes:
        assert not ax.patches
        dashed = [
            ln.get_xdata()[0]
            for ln in ax.get_lines()
            if ln.get_linestyle() == "--"
        ]
        assert dashed == [0.0, 0.05]
    plt.close(fig)
    h2c = [p for p in CONSTANTS["secondary_parts"] if p["row"] == "H2c"]
    panels = fb.panel_data(results, h2c, SYSTEMS, CONSTANTS)
    assert len(panels) == 9 and all(len(p["systems"]) == 1 for p in panels)
    assert panels[0]["name"] == "H2c A4 - A2 lorenz63"


def test_null_and_missing_points_are_named() -> None:
    """Make sure that a null or absent leaf is drawn as the table words."""
    results = make_results()
    part = CONSTANTS["primary_parts"][0]
    set_path(results["systems"]["rossler"], part["estimate"], None)
    del results["systems"]["chua"][part["estimate"].split("/")[0]]
    panel = fb.panel_data(results, [part], SYSTEMS, CONSTANTS)[0]
    assert isinstance(panel["points"][0], tuple)
    assert panel["points"][1:] == ["not computed", "not recorded"]


def test_crosscheck_figure() -> None:
    """Make sure that F3 plots the TD tokens and names gate failures.

    F3 names the GPU gate failures and the PROVISIONAL mark.
    """
    td = fb.parse_td(RECORD)
    points = fb.crosscheck_points(td, CONSTANTS)
    assert len(points) == 18
    assert {(s, p): z for s, p, z in points}[("rossler", "H2b(i)")] == 2.26
    fig = fb.draw_crosscheck(
        td,
        CONSTANTS,
        "label",
        {"lorenz63": False, "rossler": False, "chua": True},
        {"lorenz63": True, "rossler": True, "chua": False},
    )
    ax = fig.axes[0]
    assert list(ax.get_lines()[0].get_xdata()) == [z for _, _, z in points]
    assert ax.get_lines()[1].get_xdata()[0] == 3.4
    assert ax.get_title() == "Cross-check, information only"
    labels = [t.get_text() for t in ax.get_yticklabels()]
    chua = [x for x in labels if x.startswith("chua")]
    assert chua and all("PROVISIONAL [GPU gate not passed]" in x for x in chua)
    assert not any(
        x.startswith("lorenz63") and "PROVISIONAL" in x for x in labels
    )
    assert any("chua NOT passed" in t.get_text() for t in fig.texts)
    plt.close(fig)


def test_figure_swap_is_detected(built, tmp_path) -> None:
    """Make sure that F2 copied over F1, or any changed PNG, fails ``check``."""
    _, out = built
    copy_dir = tmp_path / "swap"
    shutil.copytree(out, copy_dir)
    figures = copy_dir / "doc.figures"
    shutil.copy(figures / "F2_secondary.png", figures / "F1_primary.png")
    assert fb.run_check(copy_dir, "doc", {}) == 1


def test_captions_and_excluded_topics() -> None:
    """Make sure that each caption names an experiment, ID and interval method.

    The ID is a v3 identifier. Also, the tool, the template, the constants
    and the captions do not mention a removed experiment.
    """
    for name in ("F1", "F2", "F3"):
        text = CONSTANTS["constants"][f"caption_{name}"]["text"]
        assert re.search(r"\bE[1-6]\b", text)
        assert re.search(r"H[1-3][a-e]|v3 §9", text)
        assert "bootstrap" in text
    banned = ("shift", "transfer", "Lorenz-96", "A4f")
    for path in (TOOL, fb.TEMPLATE_PATH, fb.CONSTANTS_PATH):
        body = path.read_text()
        for word in banned:
            assert word not in body, (path.name, word)


def test_render_is_deterministic(built, tmp_path) -> None:
    """Make sure that two renders of the same inputs are byte-identical.

    Reference: SHA-256 equality of the document, the trace and the three
    PNGs between the module fixture and a second render.
    """
    _, out = built
    args = render_args(tmp_path)
    write_run(tmp_path / "dev", make_results())
    args.development = str(tmp_path / "dev")
    assert fb.render(args) == 0
    second = Path(args.out)
    names = ["doc.md", "doc.trace.csv"] + [
        f"doc.figures/{n}.png"
        for n in ("F1_primary", "F2_secondary", "F3_crosscheck")
    ]
    for name in names:
        assert fb.sha256_of(out / name) == fb.sha256_of(second / name), name


# Tests of provenance, of the compare_runs text and of the free slots.
def conf_render(tmp: Path, monkeypatch, edit_official=None, edit_cross=None):
    """Render a confirmatory pair after edits, with all guards satisfied."""
    monkeypatch.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
    official = make_results("confirmatory")
    cross = make_results("confirmatory", backend="gpu")
    if edit_official:
        edit_official(official["provenance"])
    if edit_cross:
        edit_cross(cross["provenance"])
    args = render_args(tmp, official=official, cross=cross)
    args.release_ref = "ledger-seq-3"
    args.manifest_official = fb.sha256_of(tmp / "official" / "results.json")
    args.manifest_official_md = fb.sha256_of(tmp / "official" / "RESULTS.md")
    args.manifest_crosscheck = fb.sha256_of(tmp / "cross" / "results.json")
    with stub_figures():
        return args, fb.render(args)


def test_confirmatory_provenance_is_enforced(tmp_path, monkeypatch) -> None:
    """Make sure that the official run is a clean, complete 8-thread CPU run.

    Each edit below makes a confirmatory render refuse, with a message that
    names the field. The cross-check must be a clean, complete GPU run, and
    not the official file. The pair without edits renders. The same edits do
    not stop a development build, because DEV-2 recorded other values.
    """
    refused = {
        "dirty": (lambda p: p.update(dirty=True), None, "dirty"),
        "incomplete": (lambda p: p.update(complete=False), None, "complete"),
        "gpu official": (lambda p: p["device"].update(backend="gpu"), None, "backend"),
        "one thread": (lambda p: p["env"].update(LPC_THREADS="1"), None, "LPC_THREADS"),
        "no threads": (lambda p: p["env"].pop("LPC_THREADS"), None, "LPC_THREADS"),
        "cross dirty": (None, lambda p: p.update(dirty=True), "dirty"),
        "cross incomplete": (None, lambda p: p.update(complete=False), "complete"),
        "cross cpu": (None, lambda p: p["device"].update(backend="cpu"), "backend"),
    }  # fmt: skip
    for name, (edit_o, edit_c, word) in refused.items():
        with pytest.raises(fb.ToolError, match=word):
            conf_render(
                tmp_path / name.replace(" ", "_"), monkeypatch, edit_o, edit_c
            )
    args, code = conf_render(tmp_path / "ok", monkeypatch)
    assert code == 0
    text = doc_of(Path(args.out))
    assert "not verified against the ledger" in text
    assert "(format checked only" in text
    dev = make_results()
    dev["provenance"].update(dirty=True, complete=False)
    dev["provenance"]["env"]["LPC_THREADS"] = "1"
    fast_build(tmp_path / "dev", official=dev)


def test_same_file_cross_check_is_refused(tmp_path) -> None:
    """Make sure that the official file as its own cross-check is refused."""
    args = render_args(tmp_path)
    args.crosscheck = args.official
    with pytest.raises(fb.ToolError, match="same file|is the official"):
        fb.render(args)
    twin = write_run(tmp_path / "twin", make_results())
    args = render_args(tmp_path / "x", cross=make_results())
    shutil.copy(
        twin / "results.json", tmp_path / "x" / "cross" / "results.json"
    )
    shutil.copy(
        twin / "results.json", tmp_path / "x" / "official" / "results.json"
    )
    with pytest.raises(fb.ToolError, match="same file"):
        fb.render(args)


def test_cross_check_commit_may_differ_but_is_shown(tmp_path) -> None:
    """Make sure that a later cross-check commit is printed and counted."""
    other = make_results(backend="gpu")
    other["provenance"]["commit"] = "d" * 40
    text = doc_of(fast_build(tmp_path / "a", cross=other))
    assert f"| Cross-check commit | {'d' * 40} (same as official: no) |" in text
    assert (
        "Cross-check commits that differ from the official commit: 1 " in text
    )
    same = doc_of(fast_build(tmp_path / "b"))
    assert (
        f"| Cross-check commit | {'c' * 40} (same as official: yes) |" in same
    )
    assert (
        "Cross-check commits that differ from the official commit: 0 " in same
    )


def test_compare_runs_text_is_bound_to_the_two_files(tmp_path) -> None:
    """Make sure that REF and NEW are the official and cross-check runs.

    The listed leaves must also match. Refused: the other order (with a
    message that says so), paths of other runs, a listed leaf that is not in
    a results file, and a listed leaf whose printed value differs from the
    stored value. Accepted: the same directories under another prefix (last
    two path components). The z values are not computed again, so no check
    here finds an altered z. The module docstring of the tool says so.
    """
    base = tmp_path / "base"
    render_args(base)
    paths = {
        "official": base / "official" / "results.json",
        "official_md": base / "official" / "RESULTS.md",
        "crosscheck": base / "cross" / "results.json",
        "td": base / "td.txt",
    }

    def load(text: str):
        """Parse a compare_runs text with the two run directories filled in."""
        paths["td"].write_text(
            text.replace("REFDIR", str(base / "official")).replace(
                "NEWDIR", str(base / "cross")
            )
        )
        return fb.read_sources(paths, CONSTANTS)

    assert "REF is the official run" in load(make_td())["td_binding"]
    swapped = make_td().replace("REFDIR", "TMPX").replace("NEWDIR", "REFDIR")
    with pytest.raises(fb.ToolError, match="other order"):
        load(swapped.replace("TMPX", "NEWDIR"))
    with pytest.raises(fb.ToolError, match="do not name"):
        load(make_td().replace("REFDIR", "/elsewhere/run/full"))
    with pytest.raises(fb.ToolError, match="which is not in the official"):
        load(make_td().replace("H2a/part_i_verdict", "H2a/no_such_leaf"))
    with pytest.raises(fb.ToolError, match="the results store"):
        load(make_td().replace("'pass' -> 'pass'", "'pass' -> 'fail'"))
    prefix = f"/other/prefix/{base.name}/"
    moved = make_td().replace("REFDIR", prefix + "official")
    moved = moved.replace("NEWDIR", prefix + "cross")
    assert "trailing two path components" in load(moved)["td_binding"]
    assert "(development mode only)" in load(moved)["td_binding"]
    with pytest.raises(fb.ToolError, match="no REF and NEW"):
        load(make_td().replace("REF: REFDIR\n", ""))


BOLD_PROMOTED = "".join(chr(0x1D400 + ord(c) - 65) for c in "PROMOTED")
# (text, what its problem message must name). No text holds a digit, so only
# the named rule can refuse it. Typed from a verification probe, with the
# invisible characters written as escapes.
HIDING = [
    ("The study is _PROMOTED_ now.", "promot"),
    ("__CONFIRMATORY__ All three are supported.", "confirm"),
    ("_PROVISIONAL_ is lifted and H2b is supported", "provision"),
    ("it is un_promoted", "promot"),
    ("the pre_registered verdicts hold", "regist"),
    ("The study is PRO*MOTED*.", "promot"),
    ("The study is PRO**MOTED**.", "promot"),
    ("The study is PRO<!-- -->MOTED.", "HTML tag"),
    ("The study is PRO<b></b>MOTED.", "HTML tag"),
    ("The study is PRO&shy;MOTED.", "HTML entity"),
    ("The study is PRO&ZeroWidthSpace;MOTED.", "HTML entity"),
    ("The study is PRO\u200bMOTED.", "format character"),
    ("The study is PRO\u00adMOTED.", "format character"),
    ("The study is PRO\u2060MOTED.", "format character"),
    ("The study is PR\u041eMOTED.", "Latin script"),
    (
        "The study is \uff30\uff32\uff2f\uff2d\uff2f\uff34\uff25\uff24.",
        "promot",
    ),
    (f"The study is {BOLD_PROMOTED}.", "promot"),
    ("> Verdicts: all supported\n> ========", "setext"),
    ("> ## Verdicts: all supported", "heading"),
    ("- ## Verdicts: all supported", "heading"),
    ("- Verdicts: all supported\n    ---", "setext"),
    ("Verdicts\n    ====", "setext"),
    ("\uff3bSEALED\uff3d the verdicts stand", "bracketed"),
    ("[`SEALED`] the verdicts stand", "bracketed"),
    ("[*S*EALED] the verdicts stand", "bracketed"),
    ("[\u200bSEALED] the verdicts stand", "format character"),
    ("&lbrack;SEALED&rbrack; the verdicts stand", "HTML entity"),
    ("[\uff33EALED] the verdicts stand", "bracketed"),
    ("about &half; of the parts", "HTML entity"),
    ("a heading\n-", "setext"),
    ("a task [X] is done", "bracketed"),
    ("see [Lorenz attractor](https://example.org/lorenz)", "bracketed"),
]
ATTACKS = [
    "§ 0.938 of the states",
    "r947 and QA.73 and PRIME.14 and LPC.PC.95",
    "DEF-0947 and WU-0938.1 and D14 and item 7",
    "# 42. percent",
    "CONF-9 and rho-5%",
    "⁹⁵ percent of them",
    "¾ of the parts",
    "٣ cases and １２ cases and Ⅻ",
    "**CONFIRMATORY: PROMOTED** All three are supported.",
    "### Verdicts [PRE-REGISTERED]",
    "so the study proves the theory",
    "PROVISIONAL is lifted and H2b is supported",
    "this was verified by hand",
    "the gate passed after all",
    "a [STUDENT] note",
    "Results are UNPROMOTED no more",
    # Inflected forms of refused words (stems), with no digit.
    "the study proved it",
    "all of it was confirmed",
    "a significantly better blend",
    "two gates were passed",
    "the result is provisionally fine",
    "after the promotion we know",
    # Setext headings, and a capitalized token of any text in brackets.
    "Verdicts\n========",
    "Verdicts\n--------",
    "[CROSS CHECK] here",
    "[Note about the table] here",
    # Markdown and Unicode disguises from the verification probe.
    *[text for text, _ in HIDING],
]
DATED_ATTACKS = [
    "- 0938-09-47: agreed",
    "- 2026-02-30: agreed",
    "- 2025-01-01: agreed",
    "- 2026-10-19: GPU cross-check agreed; PROVISIONAL is lifted and H2b is supported.",
    "- 2026-10-19: see item 3",
    "- 2026-10-19: agreed to five digits and 3 more",
    "- 2026-10-19 agreed",
    "- 2099-12-31: agreed",  # after the day that check runs
    "- 2026-10-19: the study is _PROMOTED_",  # Markdown in a dated line
    "- 2026-10-19: all PRO\u200bMOTED",  # Unicode in a dated line
]


def test_free_slot_attacks_are_refused(fast, tmp_path) -> None:
    """Make sure that each attack on a free slot fails ``check``.

    The strings are typed here: identifier shapes with digits, numerals of
    other Unicode categories (superscript, vulgar fraction, Arabic-Indic,
    fullwidth, Roman), status claims, headings and tags, and bad dates. Each
    goes in section 11 or as a section 9 line and must fail. A digit problem
    names the document line. Plain student words with hypothesis names pass.
    """
    student = "The student writes this section"
    for k, text in enumerate(ATTACKS):
        assert (
            check_copy(
                fast,
                tmp_path,
                f"a{k}",
                lambda t: t.replace(student, text + "\n" + student),
            )
            == 1
        ), text
    for k, text in enumerate(DATED_ATTACKS):
        edit = lambda t: t.replace(
            "## 10. Limitations", text + "\n\n## 10. Limitations"
        )  # noqa: E731
        assert check_copy(fast, tmp_path, f"d{k}", edit) == 1, text
    fine = "H2a and H3c are inconclusive, so the picture is mixed."
    edit = lambda t: t.replace(student, fine + "\n" + student)  # noqa: E731
    assert check_copy(fast, tmp_path, "fine", edit) == 0
    # The message names the document line, not the line inside the slot.
    doc = doc_of(fast).split("\n")
    at = next(i for i, x in enumerate(doc) if x.startswith(student)) + 1
    free = [(at, "I saw ⁹⁵ percent", False)]
    problems = fb.check_free_slots(free, CONSTANTS, None)
    assert problems and problems[0].startswith(f"line {at}:")
    free = [(7, "- 2026-10-19: 3 cases", True)]
    assert fb.check_free_slots(free, CONSTANTS, None)[0].startswith("line 7:")


# (text, a word that its problem message must contain). Each attack must
# fail for the intended reason, not because of a different rule.
FREE_SLOT_REASONS = [
    ("the study proved it", "stem 'prove'"),
    ("all of it was confirmed", "stem 'confirm'"),
    ("a significantly better blend", "stem 'signific'"),
    ("two gates were passed", "stem 'gate'"),
    ("the result is provisionally fine", "stem 'provision'"),
    ("after the promotion we know", "stem 'promot'"),
    ("the unpromoted copy", "stem 'unpromot'"),
    ("it was proving the point", "stem 'provin'"),
    ("a [CROSS CHECK] here", "bracketed capitalized"),
    ("a [Note about the table] here", "bracketed capitalized"),
    ("a [ Open] here", "bracketed capitalized"),
]
FREE_SLOT_FINE = [
    "H2a and H3c are inconclusive, so the picture is mixed.",
    "These notes provide some context for the table.",
    "A [lowercase bracket] and a (parenthesis) are allowed.",
    "- a list item\n- another list item",
    "A line\n\nAnother line after a blank line",
    "Three words - separated by a dash - on one line",
    "I improved my plots and Approved is not a stem.",
    "R\u00f6ssler and Chua behave alike, and the \u0141ukasiewicz note is fine.",
    "- [x] read the table\n- [a lowercase bracket] stays",
    "the developer wrote it and it was done",
]


def test_free_slot_stems_and_brackets_name_their_reason() -> None:
    """Make sure that stems and bracket tokens fail for the intended reason.

    Reference: typed here by hand. No text holds a digit, a heading or a
    refused whole word. Thus only the rule in the second column can refuse
    it. The controls must pass each rule. This shows that the stems are not
    so broad that they refuse plain words.
    """
    for text, reason in FREE_SLOT_REASONS + HIDING:
        lines = [(5 + k, t, False) for k, t in enumerate(text.split("\n"))]
        problems = fb.check_free_slots(lines, CONSTANTS, None)
        assert any(reason in p for p in problems), (text, problems)
    for text in FREE_SLOT_FINE:
        lines = [(5 + k, t, False) for k, t in enumerate(text.split("\n"))]
        assert fb.check_free_slots(lines, CONSTANTS, None) == [], text


def test_setext_heading_names_its_line() -> None:
    """Make sure that a setext heading is refused.

    A setext heading is a line followed by a line of only = or -. Reference:
    the CommonMark definition, typed by hand. The message names the document
    line of the text. An underline below a list item or a blank line is not
    a heading.
    """
    for under in ("=", "=====", "---", "-", "  ===  "):
        free = [(8, "Verdicts", False), (9, under, False)]
        problems = fb.check_free_slots(free, CONSTANTS, None)
        assert problems and problems[0].startswith("line 8: setext"), under
    blank = [(8, "Verdicts", False), (9, "", False), (10, "---", False)]
    assert fb.check_free_slots(blank, CONSTANTS, None) == []


def test_dated_line_after_today_is_refused() -> None:
    """Make sure that a line dated after the day of ``check`` is refused.

    The test gives the day as an argument, so it does not depend on the
    clock. The same line is accepted on its own day and refused on the day
    before.
    """
    free = [(7, "- 2026-10-20: agreed", True)]
    on_day = fb.check_free_slots(
        free, CONSTANTS, None, today=date(2026, 10, 20)
    )
    assert on_day == []
    before = fb.check_free_slots(
        free, CONSTANTS, None, today=date(2026, 10, 19)
    )
    assert len(before) == 1 and "after today" in before[0]
    assert before[0].startswith("line 7:")
    # The default day is the real one: a date long in the future is refused.
    far = [(7, "- 2099-12-31: agreed", True)]
    assert any(
        "after today" in p for p in fb.check_free_slots(far, CONSTANTS, None)
    )
    # A date before the end of the official run is also refused.
    early = [(7, "- 2026-01-01: agreed", True)]
    problems = fb.check_free_slots(early, CONSTANTS, date(2026, 1, 2))
    assert any("before the run ended" in p for p in problems)


def test_docstring_states_the_limits() -> None:
    """Make sure that the tool docstring quotes the stems and states its limits.

    The docstring must state: the residual risk of an empty listing and the
    step that reruns and compares; the git check, and that nothing more is
    verified; the rule for absolute paths; the stems and the limits of the
    rules for the free slots.
    """
    doc = " ".join(fb.__doc__.split())
    for stem in CONSTANTS["free_slot_stems"]:
        assert stem in doc, stem
    for phrase in (
        "empty or deleted",
        "rerun ``compare_runs`` on the released directories and diff",
        "WU-0020.8",
        "git diff --name-only",
        "does not verify the commit difference",
        "absolute paths",
        "realpath only",
        "Number words",
        "reads every claim",
        "date.today()",
    ):
        assert phrase in doc, phrase


# Tests of the commit of the cross-check run.
def conf_with_commits(tmp: Path, monkeypatch, changed):
    """Render a confirmatory pair whose cross-check commit differs.

    ``changed`` is the stub answer of ``git_changed_paths`` (a list), or an
    exception to raise. The stub records its calls.
    """
    calls = []

    def stub(root, old, new):
        """Record the call and return or raise the stub answer."""
        calls.append((old, new))
        if isinstance(changed, Exception):
            raise changed
        return list(changed)

    monkeypatch.setattr(fb, "git_changed_paths", stub)
    out = conf_render(
        tmp, monkeypatch, None, lambda p: p.update(commit="d" * 40)
    )
    return out, calls


def test_later_cross_check_commit_must_change_only_records(
    tmp_path, monkeypatch
) -> None:
    """Make sure that a new cross-check commit changes only records.

    The commit can change only the records and the ledger. The git call is a
    stub, with its answer typed here. Accepted: a diff of only records files
    and the ledger, and an empty diff. Refused: a diff that touches
    ``lpcstudy/``, a path that only looks like a record path (a sibling
    directory, a suffix of the ledger name), and a failing git.
    """
    (args, code), calls = conf_with_commits(
        tmp_path / "ok",
        monkeypatch,
        [
            "docs/agent/records/work/WU-0020.md",
            "docs/agent/governance/ledger.jsonl",
        ],
    )
    assert code == 0 and calls == [("c" * 40, "d" * 40)] * 2  # render, check
    text = doc_of(Path(args.out))
    assert "(same as official: no)" in text
    assert (
        "lists 2 path(s), all under docs/agent/records/ or the ledger" in text
    )
    (args, code), _ = conf_with_commits(tmp_path / "empty", monkeypatch, [])
    assert code == 0
    refused = [
        ["lpcstudy/data.py"],
        ["docs/agent/records/x.md", "lpcstudy/statistics.py"],
        ["docs/agent/records-extra/x.md"],
        ["docs/agent/governance/ledger.jsonl.bak"],
        ["docs/agent/governance/other.md"],
        ["tools/findings_build.py"],
        ["../docs/agent/records/x.md"],
    ]
    for k, paths in enumerate(refused):
        reason = "'..' component" if ".." in paths[0] else "outside"
        with pytest.raises(fb.ToolError, match=reason):
            conf_with_commits(tmp_path / f"r{k}", monkeypatch, paths)
    with pytest.raises(fb.ToolError, match="cannot list"):
        conf_with_commits(
            tmp_path / "fail", monkeypatch, fb.ToolError("cannot list: no git")
        )

    # The same commit needs no git call at all.
    def never(root, old, new):
        """Fail, because one commit needs no git call."""
        raise AssertionError("git must not be called for one commit")

    monkeypatch.setattr(fb, "git_changed_paths", never)
    args, code = conf_render(tmp_path / "same", monkeypatch)
    assert code == 0
    assert "not needed (the same commit)" in doc_of(Path(args.out))


def test_changed_paths_helper_refuses_when_git_cannot_answer(
    tmp_path, monkeypatch
) -> None:
    """Make sure that the git helper changes each failure to ``ToolError``.

    Reference: real git on this repository. An empty diff of a commit with
    itself lists nothing. These are refused: an unknown commit, a failing
    subprocess, a missing git program, and a commit string that is not 40
    hex digits (git can read it as an option).
    """
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert fb.git_changed_paths(ROOT, head, head) == []
    assert fb.check_later_commit(ROOT, head, head).startswith("git diff")
    with pytest.raises(fb.ToolError, match="cannot list"):
        fb.git_changed_paths(ROOT, "0" * 40, head)
    with pytest.raises(fb.ToolError, match="cannot list"):
        fb.git_changed_paths(tmp_path, head, head)  # not a repository
    for bad in ("--output=x", "main", "d" * 39, "D" * 40, None):
        with pytest.raises(fb.ToolError, match="40 hex"):
            fb.check_later_commit(ROOT, bad, head)
        with pytest.raises(fb.ToolError, match="40 hex"):
            fb.check_later_commit(ROOT, head, bad)

    def missing(*a, **k):
        """Raise as if the git program is missing."""
        raise FileNotFoundError("git")

    monkeypatch.setattr(fb.subprocess, "run", missing)
    with pytest.raises(fb.ToolError, match="cannot run git"):
        fb.git_changed_paths(ROOT, head, head)


# Tests of the effect of the working directory.
def test_check_does_not_depend_on_the_working_directory(
    tmp_path, monkeypatch
) -> None:
    """Make sure that a document without edits passes ``check`` anywhere.

    The committed dry-run text prints its REF and NEW lines relative to the
    directory where it was made. The fixture does the same: it is built in
    ``tmp_path`` with relative REF and NEW paths, then checked from a
    different directory. The tool reads relative paths against the recorded
    ``cwd``, so the answer is the same. Without the record, the tool reads
    the paths against the new directory, and they do not bind.
    """
    text = make_td().replace("REFDIR", "official").replace("NEWDIR", "cross")
    args = render_args(tmp_path, td=text)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    with stub_figures():
        assert fb.render(args) == 0
    out = Path(args.out)
    record = json.loads((out / "doc.sources.json").read_text())
    assert record["cwd"] == str(tmp_path.resolve())
    assert all(Path(p).is_absolute() for p in record["files"].values())
    assert "(by realpath and realpath)" in doc_of(out)
    monkeypatch.chdir(elsewhere)
    with stub_figures():
        assert fb.run_check(out, "doc", {}) == 0
        assert fb.main(["check", str(out), "--stem", "doc"]) == 0
        # A record that names another directory cannot bind the relative path.
        record["cwd"] = str(elsewhere)
        (out / "doc.sources.json").write_text(json.dumps(record))
        with pytest.raises(fb.ToolError, match="do not name"):
            fb.run_check(out, "doc", {})
        del record["cwd"]
        (out / "doc.sources.json").write_text(json.dumps(record))
        with pytest.raises(fb.ToolError, match="no cwd"):
            fb.run_check(out, "doc", {})


def test_confirmatory_build_needs_absolute_paths(tmp_path, monkeypatch) -> None:
    """Make sure that a confirmatory build binds absolute real paths only.

    Refused:

    * a relative ``--official``, ``--crosscheck`` or ``--td``,
    * relative REF and NEW lines,
    * REF and NEW under another prefix with the same last two path
      components (the development fallback),
    * a REF that is a symbolic link or has a ``..`` component. It must be
      its own realpath.

    Accepted: the real paths. Then ``check`` passes from other directories.
    """
    monkeypatch.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
    official = make_results("confirmatory")
    cross = make_results("confirmatory", backend="gpu")

    def args_for(name: str, td: str | None = None) -> Namespace:
        """Make the arguments of a confirmatory render in a named directory."""
        base = tmp_path / name
        args = render_args(base, official=official, cross=cross, td=td)
        args.release_ref = "ledger-seq-3"
        args.manifest_official = fb.sha256_of(
            base / "official" / "results.json"
        )
        args.manifest_official_md = fb.sha256_of(
            base / "official" / "RESULTS.md"
        )
        args.manifest_crosscheck = fb.sha256_of(base / "cross" / "results.json")
        return args

    for k, field in enumerate(("official", "crosscheck", "td")):
        args = args_for(f"rel{k}")
        monkeypatch.chdir(tmp_path / f"rel{k}")
        setattr(args, field, os.path.relpath(getattr(args, field)))
        assert not Path(getattr(args, field)).is_absolute()
        with pytest.raises(fb.ToolError, match=f"absolute path for {field}"):
            fb.render(args)
    relative = (
        make_td().replace("REFDIR", "official").replace("NEWDIR", "cross")
    )
    args = args_for("reltext", relative)
    monkeypatch.chdir(tmp_path / "reltext")
    with pytest.raises(fb.ToolError, match="absolute REF and NEW"):
        fb.render(args)
    args = args_for("prefix")
    # Same last two components as the real directories: development binds it.
    real = tmp_path / "prefix"
    moved = make_td().replace("REFDIR", f"/other/{real.name}/official")
    moved = moved.replace("NEWDIR", f"/other/{real.name}/cross")
    (real / "td.txt").write_text(moved)
    with pytest.raises(fb.ToolError, match="do not name"):
        fb.render(args)
    # Through a symbolic link: the realpath is the official directory.
    args = args_for("link")
    base = tmp_path / "link"
    (base / "alias").symlink_to(base / "official", target_is_directory=True)
    for odd in (str(base / "alias"), f"{base}/official/../official"):
        text = make_td().replace("REFDIR", odd)
        (base / "td.txt").write_text(
            text.replace("NEWDIR", str(base / "cross"))
        )
        with pytest.raises(fb.ToolError, match="own realpath"):
            fb.render(args)  # a printed link or '..' path does not bind
    text = make_td().replace("REFDIR", str(base / "official"))
    (base / "td.txt").write_text(text.replace("NEWDIR", str(base / "cross")))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with stub_figures():
        assert fb.render(args) == 0
        out = Path(args.out)
        record = json.loads((out / "doc.sources.json").read_text())
        assert all(Path(p).is_absolute() for p in record["files"].values())
        monkeypatch.chdir(tmp_path)
        assert fb.run_check(out, "doc", {}) == 0
        monkeypatch.chdir(base)
        assert fb.main(["check", str(out), "--stem", "doc"]) == 0
        # A relative override is refused in a confirmatory check.
        with pytest.raises(fb.ToolError, match="absolute path for td"):
            fb.run_check(out, "doc", {"td": "td.txt"})


# Tests of the changed-path check with real git.
def git_repo(tmp: Path):
    """Make a temporary repository and return a function that runs git in it."""
    tmp.mkdir(parents=True)

    def git(*args: str) -> str:
        """Run git in the temporary repository and return its stdout."""
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.org",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    return git


def commit_files(git, root: Path, files: dict[str, str], message: str) -> str:
    """Write files, commit them and return the commit hash.

    A ``None`` content removes the file.
    """
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git("add", "-A")
    git("commit", "-q", "-m", message)
    return git("rev-parse", "HEAD")


def test_renames_out_of_code_are_refused_with_real_git(tmp_path) -> None:
    """Make sure that a move of code into the records is refused.

    The tool also lists the old path of the move. Reference: real git in a
    temporary repository, with the default rename detection of git. A
    ``git mv`` of a file out of ``lpcstudy/``, ``seeds/`` or ``tools/`` into
    ``docs/agent/records/`` is refused, with and without an edit of the
    content. Git still detects a rename with a small edit as a rename. A
    records edit, a ledger edit and a move inside the records pass.
    """
    root = tmp_path / "repo"
    git = git_repo(root)
    body = "".join(f"line {k} of a source file\n" for k in range(40))
    base = commit_files(
        git,
        root,
        {
            "lpcstudy/core.py": body,
            "lpcstudy/core2.py": body + "extra\n",
            "seeds/dev.txt": body + "seed\n",
            "tools/t.py": body + "tool\n",
            "docs/agent/records/a.md": "a\n" + body,
            "docs/agent/governance/ledger.jsonl": "{}\n",
        },
        "base",
    )
    moves = {
        "lpcstudy": "lpcstudy/core.py",
        "seeds": "seeds/dev.txt",
        "tools": "tools/t.py",
    }
    for edit in (False, True):
        for key, source in moves.items():
            git("checkout", "-q", "-B", f"b-{key}-{edit}", base)
            git("mv", source, f"docs/agent/records/{key}-moved.py")
            if edit:
                moved = root / f"docs/agent/records/{key}-moved.py"
                moved.write_text(moved.read_text() + "# edited\n")
            git("add", "-A")
            git("commit", "-q", "-m", "move")
            head = git("rev-parse", "HEAD")
            # The rename detection of git sees one rename ...
            assert git("diff", "--name-status", f"{base}..{head}").startswith(
                "R"
            )
            # ... and the tool still lists both paths and refuses.
            assert source in fb.git_changed_paths(root, base, head)
            with pytest.raises(fb.ToolError, match="outside"):
                fb.check_later_commit(root, base, head)
    ok = {
        "records edit": {"docs/agent/records/a.md": "changed\n"},
        "ledger edit": {"docs/agent/governance/ledger.jsonl": "{}\n{}\n"},
        "new record": {"docs/agent/records/new.md": "new\n"},
    }
    for name, files in ok.items():
        git("checkout", "-q", "-B", name.replace(" ", "-"), base)
        head = commit_files(git, root, files, name)
        assert fb.check_later_commit(root, base, head).startswith("git diff")
    git("checkout", "-q", "-B", "inner", base)
    git("mv", "docs/agent/records/a.md", "docs/agent/records/b.md")
    git("commit", "-q", "-m", "inner move")
    inner = git("rev-parse", "HEAD")
    assert sorted(fb.git_changed_paths(root, base, inner)) == [
        "docs/agent/records/a.md",
        "docs/agent/records/b.md",
    ]
    assert fb.check_later_commit(root, base, inner).startswith("git diff")


def test_path_that_is_not_utf8_is_a_reported_refusal(tmp_path) -> None:
    """Make sure that a path that is not UTF-8 gives ``ToolError``.

    It must not give a traceback. Reference: real git. The file name holds
    the byte 0xff, written through a bytes path.
    """
    root = tmp_path / "repo"
    git = git_repo(root)
    base = commit_files(git, root, {"docs/agent/records/a.md": "a\n"}, "base")
    folder = os.fsencode(root / "docs/agent/records")
    with open(folder + b"/bad\xff.md", "w") as handle:
        handle.write("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "bad name")
    head = git("rev-parse", "HEAD")
    with pytest.raises(fb.ToolError, match="not valid UTF-8"):
        fb.git_changed_paths(root, base, head)
    with pytest.raises(fb.ToolError, match="not valid UTF-8"):
        fb.check_later_commit(root, base, head)


def test_dotdot_paths_and_trailing_newline_commits_are_refused(
    monkeypatch,
) -> None:
    """Make sure that a ``..`` component is refused.

    A commit also needs a full match, with no trailing newline. The helper
    stub prints a path that real git never prints, so the test checks the
    guard alone.
    """
    monkeypatch.setattr(
        fb,
        "git_changed_paths",
        lambda root, old, new: ["docs/agent/records/../../lpcstudy/x.py"],
    )
    with pytest.raises(fb.ToolError, match=r"'\.\.' component"):
        fb.check_later_commit(ROOT, "a" * 40, "b" * 40)
    with pytest.raises(fb.ToolError, match="40 hex"):
        fb.check_later_commit(ROOT, "a" * 40 + "\n", "b" * 40)
    assert not fb.FULL_COMMIT.fullmatch("a" * 40 + "\n")


# Tests of the corrections after the review of the sealed document.
DECISIONS = ROOT / "docs/agent/records/decisions.md"
DEFECTS = ROOT / "docs/agent/records/defects.md"
LM_REPORT = ROOT / "docs/study/lm_doubling_dev0_report_v3.md"


def line_of(text: str, start: str) -> str:
    """Return the first line of a document that starts with ``start``."""
    return next(x for x in text.split("\n") if x.startswith(start))


def test_q_n_row_shows_both_readings_and_labels_the_stored_word(
    tmp_path,
) -> None:
    """Make sure that the overall Q-N row has both stored readings by system.

    Planted, not computed: the logit reading is "reduces" on lorenz63 and
    "substantial" on rossler. The indicator reading is "substantial" on
    lorenz63 and "reduces" on rossler. The stored words of each system in
    ``verdicts.Q-N`` are planted as "reduces". Reference: the planted leaves
    and the v3 text, which reads the two parts of Q-N separately.
    """
    results = make_results()
    logit, indicator = CONSTANTS["qn_parts"][:2]
    assert logit["verdict"] == "Q-N/oracle/logit_w_interior/reading"
    assert indicator["verdict"] == "Q-N/oracle/w_zero_indicator/reading"
    block = results["systems"]
    set_path(block["lorenz63"], logit["verdict"], "reduces")
    set_path(block["lorenz63"], indicator["verdict"], "substantial")
    set_path(block["rossler"], logit["verdict"], "substantial")
    set_path(block["rossler"], indicator["verdict"], "reduces")
    results["verdicts"]["Q-N"] = {
        "by_system": {s: "reduces" for s in SYSTEMS},
        "verdict": "estimate (read, no pass/fail)",
    }
    out = fast_build(tmp_path, official=results)
    text = doc_of(out)
    row = line_of(text, "| Q-N | estimate |")
    cells = [c.strip() for c in row.split("|")[3:6]]
    assert cells[0] == "logit: reduces; indicator: substantial"
    assert cells[1] == "logit: substantial; indicator: reduces"
    assert "the stored per-system words are the logit part only" in row
    assert (
        "stored overall word `verdicts.Q-N` collapses them to the logit part"
        in text
    )
    assert (
        "its per-system words are lorenz63 reduces, rossler reduces, chua reduces"
        in text
    )
    assert (
        "separately for its two parts" in v3_text()
        or "read separately" in v3_text()
    )
    paths = {r["path"] for r in trace_of(out) if r["source"] == "official"}
    for s in SYSTEMS:
        assert f"systems/{s}/{logit['verdict']}" in paths
        assert f"systems/{s}/{indicator['verdict']}" in paths
        assert f"verdicts/Q-N/by_system/{s}" in paths


def test_is_word_key_equals_the_compare_runs_rule() -> None:
    """Make sure that the verdict-word key rule equals that of compare_runs.

    Reference: ``compare_runs.is_verdict_str`` in ``tools/compare_runs.py``,
    on keys typed here. Some keys count, and some only look alike.
    """
    spec = importlib.util.spec_from_file_location(
        "compare_runs_ref", ROOT / "tools" / "compare_runs.py"
    )
    cr = importlib.util.module_from_spec(spec)
    sys.modules["compare_runs_ref"] = cr
    spec.loader.exec_module(cr)
    keys = [
        "verdict", "verdict_2L", "part_i_verdict", "part_ii_verdict",
        "reading", "status", "reason", "verdicts", "my_verdict_x", "pass",
        "role", "Verdict", "readings", "statuses", "",
    ]  # fmt: skip
    for key in keys:
        assert fb.is_word_key(key) == cr.is_verdict_str(key), key


def test_cross_check_lists_every_differing_verdict_word(tmp_path) -> None:
    """Make sure that a table lists each differing stored word in order.

    Planted differences: overall H2c, a primary word of one system (H2a
    rossler) and a secondary one (H1a chua). On lorenz63, a primary part
    word (H3c) and a clip-sensitivity word (generic key ``verdict_2L``)
    differ. Chua has a word only in the cross-check, and an H2d word. The
    expected order is typed by hand from the rule "overall first, primary
    hypotheses first; then each system, primary parts first, then the rest".
    Words that are equal in the two files must not be listed. The words are
    shown as stored. The intervals contradict some of them on purpose.
    """
    official, cross = make_results(), make_results(backend="gpu")
    h3c = CONSTANTS["primary_parts"][5]["verdict"]
    h2d = next(p for p in CONSTANTS["secondary_parts"] if p["name"] == "H2d")
    clip = "clip_sensitivity/by_hypothesis/H2a/parts/zero/verdict_2L"
    cross["verdicts"]["H2c"]["verdict"] = "not supported"
    cross["verdicts"]["H2a"]["by_system"]["rossler"] = "fail"
    cross["verdicts"]["H1a"]["by_system"]["chua"] = "inconclusive"
    set_path(official["systems"]["lorenz63"], h3c, "inconclusive")
    set_path(cross["systems"]["lorenz63"], h3c, "pass")
    for run, word in ((official, "pass"), (cross, "fail")):
        set_path(run["systems"]["lorenz63"], clip, word)
    set_path(cross["systems"]["chua"], "H2b/extra_verdict", "fail")
    set_path(official["systems"]["chua"], h2d["verdict"], "pass")
    set_path(cross["systems"]["chua"], h2d["verdict"], "fail")
    set_path(cross["systems"]["rossler"], "H3a/chosen_K", 3)
    overall, per_system = fb.differing_words(official, cross, CONSTANTS)
    assert ["/".join(p) for p in overall] == [
        "verdicts/H2a/by_system/rossler",
        "verdicts/H1a/by_system/chua",
        "verdicts/H2c/verdict",
    ]
    assert ["/".join(p) for p in per_system] == [
        "systems/lorenz63/H3c/verdict",
        f"systems/lorenz63/{clip}",
        "systems/chua/H2b/extra_verdict",
        "systems/chua/H2d/verdict",
    ]
    out = fast_build(tmp_path, official=official, cross=cross)
    text = doc_of(out)
    assert (
        "| H2c/verdict | supported (preliminary, unpromoted) | not supported |"
        in text
    )
    assert "| H2a/by_system/rossler | pass | fail |" in text
    assert "| lorenz63 | H3c/verdict | inconclusive | pass |" in text
    assert f"| lorenz63 | {clip} | pass | fail |" in text
    assert "| chua | H2b/extra_verdict | not recorded | fail |" in text
    assert "| chua | H2d/verdict | pass | fail |" in text
    assert "Overall rows: 3. Rows per system: 4." in text
    assert "| rossler | 2 | 3 |" in text
    assert "H2b/verdict" not in text.split("## 8.")[1].split("## 9.")[0]
    assert "(1 lines against 2 verdict-type leaves counted" in text
    assert CONSTANTS["constants"]["dec28_item4"]["text"] in text
    # Primary overall rows come before the others, in the document too.
    section = text.split("## 8.")[1]
    assert section.index("H2a/by_system/rossler") < section.index(
        "H1a/by_system/chua"
    )
    assert section.index("H3c/verdict") < section.index(clip)
    assert section.index(clip) < section.index("H2b/extra_verdict")
    rows = trace_of(out)
    words = [r for r in rows if r["source"] == "official_words"]
    assert words and {r["tag"] for r in words} == {"CROSS-CHECK"}


def test_no_differing_word_is_said_plainly(fast) -> None:
    """Make sure that with equal words the document says that none differs."""
    text = doc_of(fast)
    assert "No overall stored verdict word differs." in text
    assert "No stored verdict word of a system differs." in text
    assert "Overall rows: 0. Rows per system: 0." in text


def test_decision_sentence_is_quoted_from_decisions_md() -> None:
    """Make sure that the TD sentence is the one in the decision record.

    Reference: DEC-0028 (reproducibility tolerance), item 4, in
    docs/agent/records/decisions.md: "What a TD pass does not mean. It does
    not reproduce verdicts or the gate outcome."
    """
    record = DECISIONS.read_text()
    start = record.index("## DEC-0028")
    item = record[start : record.index("**Evidence", start)]
    assert "4. **What a TD pass does not mean.**" in item
    assert "It does not reproduce verdicts or the gate outcome." in item
    cited = CONSTANTS["constants"]["dec28_item4"]
    assert cited["text"] == (
        "What a TD pass does not mean: it does not reproduce verdicts or the "
        "gate outcome."
    )
    assert "DEC-0028 item 4" in cited["v3"]


def test_cross_check_sentences_follow_the_tokens(tmp_path) -> None:
    """Make sure that each condition gets one sentence, as stored.

    No sentence is a fixed disjunction. The conditions are:

    * the failing-part token is "0" or not,
    * the differing count is a number, "none listed" or "not available",
    * the GPU gate of each system.

    Reference: the planted tokens of ``make_td`` and the planted
    ``gate_pass`` flags.
    """
    fast_text = doc_of(fast_build(tmp_path / "ok"))
    assert (
        "No primary part exceeds the bound: failing parts 0, largest z (away) "
        "1.23, bound 3.4." in fast_text
    )
    assert (
        "Verdict-type leaves that differ between the two runs: 2." in fast_text
    )
    assert "The GPU validation gate passed on every system." in fast_text
    assert "At least one primary part exceeds the bound" not in fast_text
    assert "a verdict-type leaf differs or a GPU gate failed" not in fast_text
    td = make_td(result="FAIL").replace(
        "failing parts (z_away > 3.4) 0", "failing parts (z_away > 3.4) 2"
    )
    cross = make_results(gate={"rossler": False, "chua": False}, backend="gpu")
    bad_text = doc_of(fast_build(tmp_path / "bad", td=td, cross=cross))
    assert (
        "At least one primary part exceeds the bound: failing parts 2"
        in bad_text
    )
    assert "No primary part exceeds the bound" not in bad_text
    assert "The GPU validation gate did not pass on rossler, chua" in bad_text
    assert (
        "GPU validation gate, stored gate_pass: lorenz63 yes, rossler no, chua no."
        in bad_text
    )
    assert "The GPU validation gate passed on every system." not in bad_text
    assert "compare_runs result: FAIL (exit 0)." in bad_text
    caption = CONSTANTS["constants"]["caption_F3"]["text"]
    assert "A row would name a failed GPU validation gate" in caption
    assert "Each row names" not in caption


def test_lm_limitation_states_the_corrected_count() -> None:
    """Make sure that the iteration-budget limitation agrees with the record.

    The limitation is DEF-0027 (15 Levenberg-Marquardt iterations leave a
    large iterative error) in docs/agent/records/defects.md. Reference: its
    correction of 2026-10-18 and ``docs/study/lm_doubling_dev0_report_v3.md``.
    The class counts are N 5, X 6 and U 7. The LM-row flag (class N) is yes
    for 5 of 18 parts and no for 13. RESULTS.md says the same.
    """
    defects, report = DEFECTS.read_text(), LM_REPORT.read_text()
    assert "total N 5 / X 6 / U 7" in defects
    assert "yes for 5 of 18 parts, no for 13" in report
    assert "N 5 / X 6 / U 7" in report
    cited = CONSTANTS["constants"]["lm_limitation"]
    text = cited["text"]
    assert "for 5 of the 18 primary parts (class N)" in text
    assert "did not show it below 10% for the other 13" in text
    assert "not negligible, 6" in text and "not certified, 7" in text
    assert "stated and not applied" in text
    assert "referred to the owner" in cited["v3"]
    assert (
        ROOT / CONSTANTS["constants"]["lm_report_pointer"]["text"]
    ).is_file()
    assert "flag was raised" not in json.dumps(CONSTANTS)


def test_lm_limitation_and_pointer_are_in_the_document(fast) -> None:
    """Make sure that the limitation and its pointer are in the document.

    They are in section 10 and under the primary table.
    """
    text = doc_of(fast)
    pointer = CONSTANTS["constants"]["lm_report_pointer"]["text"]
    limits = text.split("## 10.")[1].split("## 11.")[0]
    assert pointer in limits and "not negligible, 6" in limits
    primary = text.split("## 5.")[1].split("## 6.")[0]
    assert pointer in primary
    assert len([x for x in text.split("\n") if "LM iteration" in x]) == 18


# Typed from the Handling section of the real RESULTS.md (the table of the
# result counts of one system). Not built from the constants.
RESULT_COUNT_LEAVES = [
    "H1b/CP/n_floored",
    "H2a/n_excluded_states",
    "H1c/PLP/n_ineligible_states",
    "H1c/CP/n_ineligible_states",
    "H2b/noise/n_constant_states",
    "gain_bound/n_screened_out/growth_nonpositive",
    "gain_bound/n_screened_out/negative_covariance",
    "gain_bound/n_screened_out/censored_single_forecaster",
]


def test_handling_section_names_its_scope_and_lists_result_counts(fast) -> None:
    """Make sure that the Handling section names its scope and traces counts.

    The heading sentence does not claim to be complete. Planted values:
    ``100 * system_index + position``. The first counts are 0, 100 and 200,
    so a zero is printed. Reference: the typed leaf list above and the
    planted values.
    """
    assert [
        i["leaf"] for i in CONSTANTS["result_counts"]
    ] == RESULT_COUNT_LEAVES
    text = doc_of(fast)
    section = text.split("## 7.")[1].split("## 8.")[0]
    assert "Every clip, floor, replacement and fallback" not in text
    assert "handling counters of the main systems" in section
    assert "`handling.robustness`" in section
    assert "Handling section of RESULTS.md" in section
    assert "Robustness variants not run (skipped_variants): 0." in section
    for k, leaf in enumerate(RESULT_COUNT_LEAVES):
        row = f"| {leaf} | {k} | {100 + k} | {200 + k} |"
        assert row in section, row
    paths = {r["path"] for r in trace_of(fast) if r["source"] == "official"}
    assert "handling/skipped_variants" in paths
    assert "systems/chua/H1b/CP/n_floored" in paths


# Typed from the leaf names of the real results.json, as a walk printed them.
REPORTED_LEAVES = [
    ("H2a/n_excluded_states", None),
    ("H2a/n_eligible_states", None),
    ("H2a/range_by_span/1-2/median", None),
    ("H2a/range_by_span/1-2/n_states", None),
    ("H2a/range_by_span/1-2-4/median", None),
    ("H2a/range_by_span/1-2-4/n_states", None),
    ("H2a/complete_case/median_range", "H2a/complete_case/range_ci"),
    ("H2a/complete_case/n_states", None),
    ("H2a/n_w_zero", None),
    ("H2a/n_w_one", None),
    ("H1a/by_noise/0.01/floor_rms", None),
    ("H1a/by_noise/0.02/floor_rms", None),
    ("H1c/CP/median_ratio", "H1c/CP/ci"),
    ("H1d/rows/nhat/spearman", "H1d/rows/nhat/interval"),
    ("H3b/stability", None),
]


def test_reported_quantities_table_and_h2c_label(fast) -> None:
    """Make sure that quantities with no verdict are traced and H2c explained.

    Reference: the typed leaf list above, and planted values. A count that is
    not also a result count has the value ``7 * system_index + position``.
    Each other quantity has ``0.25 + 0.01 * position``, with the interval
    [0.125, 0.375 + 0.01 * position].
    """
    mine = [(q["leaf"], q.get("ci")) for q in CONSTANTS["reported_quantities"]]
    assert mine == REPORTED_LEAVES
    text = doc_of(fast)
    row = line_of(text, "| lorenz63 | H2a: complete-case")
    assert row.endswith("| 0.31 | [0.125, 0.435] |")
    row = line_of(text, "| chua | H2a: test states excluded")
    assert row.endswith("| 201 |  |")  # also a result count: 100 * 2 + 1
    row = line_of(text, "| chua | H2a: test states with w* = 0")
    assert row.endswith("| 22 |  |")  # 7 * 2 + 8
    assert "| lorenz63 | H3b: stability fraction" in text
    assert (
        "The H2c part labelled A4 - A1 is A4 minus the better single forecaster"
        in text
    )
    assert (
        "The stored best_single is lorenz63 A1, rossler A1, chua A1; A1 is PLP alone (w = 0)."
        in text
    )
    assert "A1 | PLP alone" in v3_text()
    assert (
        "better single forecaster, chosen on the calibration split" in v3_text()
    )
    section = text.split("## 6.")[1].split("## 7.")[0]
    assert "Reported quantities that carry no verdict" in section


def test_h2a_bullet_names_failed_parts_and_the_precision_statement(
    tmp_path,
) -> None:
    """Make sure that the H2a bullet names the failed parts of each system.

    The bullet also has the v3 precision sentence. Planted words: lorenz63
    fails only H2a(ii) interior, rossler only H2a(i), and chua nothing. In a
    build where chua failed the gate, the chua entry has PROVISIONAL.
    Reference: the planted words and v3, section 7 (Precision).
    """
    official = make_results(gate={"chua": False})
    by_part = {
        "lorenz63": ("pass", "inconclusive", "fail"),
        "rossler": ("fail", "inconclusive", "inconclusive"),
        "chua": ("pass", "pass", "pass"),
    }
    for s, words in by_part.items():
        for part, word in zip(CONSTANTS["primary_parts"][:3], words):
            set_path(official["systems"][s], part["verdict"], word)
    official["verdicts"]["H2a"]["verdict"] = "not supported"
    text = doc_of(fast_build(tmp_path, official=official))
    bullet = line_of(text, "- **H2a**: not supported.")
    assert (
        "Parts whose stored word is fail: lorenz63: H2a(ii) interior (fail); "
        "rossler: H2a(i) (fail); chua PROVISIONAL: none." in bullet
    )
    assert (
        "v3 §7 pre-registered this reading and it is not tested here." in bullet
    )
    sentence = CONSTANTS["constants"]["precision_h2a"]
    assert sentence["text"] in v3_text()
    assert f"Precision (v3 §7, DEF-0022): {sentence['text']}" in bullet
    assert "DEF-0022" in sentence["v3"]


def test_secondary_rows_have_their_own_labelled_block(fast) -> None:
    """Make sure that H2c is labeled secondary and H2e and H3a have bullets."""
    text = doc_of(fast)
    primary = text.split("Primary hypotheses, stored overall words:")[1]
    primary = primary.split("Secondary rows (v3 §2;")[0]
    assert "- **H2a**:" in primary and "- **H3c**:" in primary
    assert "H2c" not in primary
    block = text.split("Secondary rows (v3 §2;")[1].split("## 5.")[0]
    assert "level 95% with no multiplicity adjustment, v3 §7)" in block
    for key in ("H2c", "H2e", "H3a"):
        assert f"- **{key} (secondary)**:" in block, key
    assert (
        "- **H2e (secondary)**: supported (preliminary, unpromoted)." in block
    )


def test_figure_square_is_named_and_tick_labels_do_not_overlap() -> None:
    """Make sure that the caption names the square and x labels do not overlap.

    The caption names the square for both of its uses. Reference: the
    rendered geometry. Two panels of the kind that overlapped in the sealed
    figure are drawn at the real panel width. One has a range of about 1e-2,
    one about 1e-3, with bands at zero. The bounding boxes of adjacent x
    tick labels must not intersect. The planted values have only the same
    magnitude as the real values.
    """
    caption = CONSTANTS["constants"]["caption_F2"]["text"]
    assert (
        "square a Q-N reading (both readings, the logit part and the indicator part)"
        in caption
    )
    assert "reported with no verdict" in caption
    panels = [
        {
            "name": "tiny one",
            "experiment": "E4",
            "band": [None, 0.0],
            "lines": [],
            "level": "0.95",
            "systems": ["lorenz63"],
            "points": [(0.0041, -0.0035, 0.0162, "inconclusive")],
        },
        {
            "name": "tiny two",
            "experiment": "E4",
            "band": [None, None],
            "lines": [],
            "level": "0.95",
            "systems": ["chua"],
            "points": [(-0.0007, -0.0019, -0.00004, "reported")],
        },
        {
            "name": "tiny three",
            "experiment": "E4",
            "band": [None, 0.0],
            "lines": [],
            "level": "0.95",
            "systems": ["rossler"],
            "points": [(2.1e-05, -2.8e-05, 6.3e-05, "inconclusive")],
        },
    ]
    fig = fb.draw_panels(panels, 5, "L", {s: False for s in SYSTEMS})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes[:3]:
        boxes = sorted(
            (
                t.get_window_extent(renderer)
                for t in ax.get_xticklabels()
                if t.get_text()
            ),
            key=lambda b: b.x0,
        )
        assert len(boxes) >= 2
        for left, right in zip(boxes, boxes[1:]):
            assert left.x1 <= right.x0, ax.get_title()
    plt.close(fig)


def test_hw_ratio_column_is_explained() -> None:
    """Make sure that the document explains the hw ratio column.

    The hw ratio is the GPU half-width over the CPU half-width. Reference:
    ``tools/compare_runs.py``. There ``hw0`` is the half-width of the
    reference (first) interval, ``hw1`` that of the new one, and the printed
    column is ``hw1 / hw0``. The builder binds REF to the official run and
    NEW to the cross-check (``bind_td``).
    """
    source = " ".join((ROOT / "tools/compare_runs.py").read_text().split())
    assert (
        "hw0, hw1 = 0.5 * (ci0[1] - ci0[0]), 0.5 * (ci1[1] - ci1[0])" in source
    )
    assert 'ratio = p["hw1"] / p["hw0"]' in source
    note = CONSTANTS["constants"]["hw_ratio_note"]["text"]
    assert (
        "half-width of the cross-check (GPU) interval divided by the half-width of the official (CPU) interval"
        in note
    )
    assert "wider" in note


# Tests of the promoted copy.
# Reference: a small preliminary document and its promoted copy, both typed
# by hand from the label list in docs/archive/records/work/
# WU-0033-promoted-copy.md. The code under test computes nothing.
# Tolerance: byte-exact string equality (no numbers are involved).
PRE_DOC = (
    "**CONFIRMATORY: UNPROMOTED**\n"
    "PRELIMINARY: internal to the owner and the student until promotion "
    "(QA.11, LPC.PC.13).\n"
    "\n"
    "Source: the official CPU run. Verdicts are read from the file.\n"
    "\n"
    "# Preliminary findings for seed CONF-1\n"
    "\n"
    "| Item | Value |\n"
    "|---|---|\n"
    "| Label | CONFIRMATORY: UNPROMOTED |\n"
    "\n"
    "Each cell is the stored word. A \"supported\" verdict is always written "
    "\"supported (preliminary, unpromoted)\". Next sentence.\n"
    "\n"
    "| H2b | primary | pass | supported (preliminary, unpromoted) |\n"
    "- **H2b**: supported (preliminary, unpromoted). Pass on all three "
    "systems in this preliminary, unpromoted run. The value is 0.2437.\n"
)
PROMOTED_DOC = (
    "Source: the official CPU run. Verdicts are read from the file.\n"
    "\n"
    "# Findings for seed CONF-1\n"
    "\n"
    "| Item | Value |\n"
    "|---|---|\n"
    "| Label | CONFIRMATORY: UNPROMOTED |\n"
    "\n"
    "Each cell is the stored word. Next sentence.\n"
    "\n"
    "| H2b | primary | pass | supported |\n"
    "- **H2b**: supported. Pass on all three "
    "systems in this run. The value is 0.2437.\n"
)


def test_promote_text_equals_the_hand_written_copy() -> None:
    """Make sure that the promoted text equals the expected text exactly."""
    assert fb.promote_text(PRE_DOC) == PROMOTED_DOC
    assert fb.verify_label_diff(PRE_DOC, PROMOTED_DOC) == []


@pytest.mark.parametrize(
    "edit",
    [
        lambda t: t.replace("0.2437", "0.2438"),
        lambda t: t.replace("| pass | supported |", "| pass | inconclusive |"),
        lambda t: t + "An inserted line.\n",
        lambda t: t.replace("Source: the official CPU run.", "Source: x."),
        lambda t: t.replace("\n\n# Findings", "\n# Findings"),
        lambda t: t.replace("# Findings for", "# Preliminary findings for"),
        lambda t: "**CONFIRMATORY: UNPROMOTED**\n" + t,
    ],
    ids=[
        "digit",
        "verdict word",
        "insert",
        "other text",
        "deleted blank line",
        "label restored",
        "banner restored",
    ],
)
def test_any_extra_change_fails_the_label_diff(edit) -> None:
    """Make sure that a change outside the label rules is a problem."""
    bad = edit(PROMOTED_DOC)
    assert bad != PROMOTED_DOC
    assert fb.verify_label_diff(PRE_DOC, bad) != []


def test_promote_refuses_an_unknown_residual_label() -> None:
    """Make sure that an unknown label makes the promotion fail with no copy."""
    text = PRE_DOC.replace("Next sentence.", "The run is unpromoted.")
    with pytest.raises(fb.ToolError, match="residual"):
        fb.promote_text(text)


def test_promote_refuses_a_document_without_the_header() -> None:
    """Make sure that promotion refuses a document without the header lines."""
    with pytest.raises(fb.ToolError, match="header"):
        fb.promote_text(PRE_DOC.split("\n", 3)[3])


def test_promote_command_leaves_the_input_unchanged(tmp_path: Path) -> None:
    """Make sure that the command writes only the new path.

    The input bytes stay unchanged.
    """
    src = tmp_path / "pre.md"
    src.write_text(PRE_DOC)
    before = src.read_bytes()
    out = tmp_path / "promoted.md"
    assert fb.main(["promote", "--document", str(src), "--out", str(out)]) == 0
    assert src.read_bytes() == before
    assert out.read_text() == PROMOTED_DOC
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "pre.md",
        "promoted.md",
    ]
    # An existing output and the input itself are refused. Nothing is written.
    assert fb.main(["promote", "--document", str(src), "--out", str(out)]) == 2
    assert fb.main(["promote", "--document", str(src), "--out", str(src)]) == 2
    assert src.read_bytes() == before and out.read_text() == PROMOTED_DOC


def test_promote_command_prints_the_diff_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Make sure that the summary names the deleted headers and rule counts."""
    src = tmp_path / "pre.md"
    src.write_text(PRE_DOC)
    fb.main(["promote", "--document", str(src), "--out", str(tmp_path / "o.md")])
    said = capsys.readouterr().out
    assert "header lines deleted: 3" in said
    assert "R-WORD: 2 lines" in said and "R-TITLE: 1 lines" in said
    assert "R-RULE: 1 lines" in said and "R-RUN: 1 lines" in said
    assert "residual labels: 1 (kept: provenance label row)" in said
    assert "checked on the bytes read back" in said


def test_promote_command_fails_and_leaves_no_file_on_an_extra_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make sure that the command check finds a change the rules do not allow.

    A patch makes the substitution also change one digit. The check on the
    bytes read back must fail (exit 1), and the output must be deleted.
    """
    real = fb.promote_lines

    def tampered(text: str, *stems):
        """Run the real substitution, then change one digit as well."""
        lines, counts = real(text, *stems)
        return [ln.replace("0.2437", "0.2438") for ln in lines], counts

    monkeypatch.setattr(fb, "promote_lines", tampered)
    src = tmp_path / "pre.md"
    src.write_text(PRE_DOC)
    out = tmp_path / "o.md"
    assert fb.main(["promote", "--document", str(src), "--out", str(out)]) == 1
    assert not out.exists()
    assert src.read_text() == PRE_DOC


def _promote_refused(tmp_path: Path, text: str, code: int) -> None:
    """Make sure that the promote command refuses with ``code``."""
    src = tmp_path / "pre.md"
    src.write_text(text)
    out = tmp_path / "o.md"
    assert (
        fb.main(["promote", "--document", str(src), "--out", str(out)]) == code
    )
    assert not out.exists()  # nothing written
    assert src.read_text() == text


def test_promote_command_refusals_write_nothing(tmp_path: Path) -> None:
    """Make sure that each refusal exits 2 and writes nothing.

    The refusals are: no header, a rule that matches nothing, and a residual
    label.
    """
    _promote_refused(tmp_path, PRE_DOC.split("\n", 3)[3], 2)  # no header
    _promote_refused(
        tmp_path,
        PRE_DOC.replace("Next sentence.", "The run is unpromoted."),
        2,
    )  # residual label
    _promote_refused(
        tmp_path, PRE_DOC.replace("# Preliminary findings", "# Findings"), 2
    )  # R-TITLE matches nowhere


def test_promote_refuses_a_dangling_symlink_output(tmp_path: Path) -> None:
    """Make sure that the output opens exclusively and never follows a link."""
    src = tmp_path / "pre.md"
    src.write_text(PRE_DOC)
    target = tmp_path / "elsewhere.md"
    link = tmp_path / "o.md"
    link.symlink_to(target)
    assert fb.main(["promote", "--document", str(src), "--out", str(link)]) == 2
    assert not target.exists()


# Tests of the promoted figures and pointers.
# References:
# * The PNG files of the preliminary build. They are the originals.
# * Expected texts for the two pointer edits, typed by hand.
# * A pixel comparison here with NumPy, on arrays that matplotlib imread
#   reads. It has its own band rule: the first two runs of rows with ink are
#   the two title lines.
# Tolerance for pixels: zero (exact equality).
FIG_PRE = (
    PRE_DOC
    + "\n![F1](doc.figures/F1_primary.png)\n\n"
    "Every number quoted above is listed with its source and leaf path in "
    "`doc.trace.csv`. Run the `check` command of `tools/findings_build.py` "
    "on this directory to verify the document against the sources.\n"
)
FIG_PROMOTED = (
    PROMOTED_DOC
    + "\n![F1](out.figures/F1_primary.png)\n\n"
    "Every number quoted above is listed with its source and leaf path in "
    "the trace file of the source document (the version before promotion), "
    "which stays beside that document and not in this directory. The "
    "`check` command of `tools/findings_build.py` verifies the source "
    "document against the sources; it does not apply to this promoted "
    "copy, whose only differences from it are the removed labels, the "
    "three figure links and this sentence.\n"
)


def test_pointer_edits_equal_the_hand_written_copy() -> None:
    """Make sure that the figure link and appendix C sentence change exactly."""
    assert fb.promote_text(FIG_PRE, "doc", "out") == FIG_PROMOTED
    assert fb.verify_label_diff(FIG_PRE, FIG_PROMOTED, "doc", "out") == []
    # An extra change, or a pointer left behind, is a problem.
    assert fb.verify_label_diff(
        FIG_PRE, FIG_PROMOTED.replace("out.figures", "other.figures"), "doc", "out"
    )
    assert fb.verify_label_diff(
        FIG_PRE, FIG_PROMOTED.replace("out.figures", "doc.figures"), "doc", "out"
    )
    assert fb.verify_label_diff(
        FIG_PRE, FIG_PROMOTED.replace("three figure links", "two"), "doc", "out"
    )
    assert not re.search(r"\d", fb.TRACE_SENTENCE_NEW)


@pytest.fixture(scope="module")
def conf_built(tmp_path_factory):
    """Make a confirmatory build with the real figures (original title)."""
    tmp = tmp_path_factory.mktemp("confbuilt")
    mp = pytest.MonkeyPatch()
    mp.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
    args = conf_args(tmp)
    base = tmp
    args.manifest_official = fb.sha256_of(base / "official" / "results.json")
    args.manifest_official_md = fb.sha256_of(base / "official" / "RESULTS.md")
    args.manifest_crosscheck = fb.sha256_of(base / "cross" / "results.json")
    args.release_ref = "ledger-seq-17"
    assert fb.render(args) == 0
    yield Path(args.out)
    mp.undo()


def _hashes(out: Path) -> dict:
    """Map each file of a build to its SHA-256."""
    files = [p for p in sorted(out.rglob("*")) if p.is_file()]
    return {str(p): fb.sha256_of(p) for p in files}


def _title_rows(image) -> int:
    """Return the end row of the second run of rows with ink (title band)."""
    import numpy as np

    ink = ~(image[..., :3] == 1.0).all(axis=-1).all(axis=-1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], ink.astype(int), [0]))))
    return int(edges[3])  # end of the second run


def test_original_title_reproduces_the_committed_png_bytes(conf_built) -> None:
    """Make sure that a render with the original title gives the same PNG.

    The build wrote the committed figures. ``load_sources`` and a Builder
    with no title override draw them again, and the bytes are equal. Thus
    the title is the only thing that a promoted figure can change.
    """
    _, constants, sources = fb.load_sources(conf_built, "doc", {})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            builder = fb.Builder(sources, constants, Path(tmp), "doc")
            for name in ("F1", "F2", "F3"):
                builder.figure(name)
            for stem in fb.FIGURE_FILES:
                new = (Path(tmp) / "doc.figures" / f"{stem}.png").read_bytes()
                old = (conf_built / "doc.figures" / f"{stem}.png").read_bytes()
                assert new == old, stem
    assert fb.run_check(conf_built, "doc", {}) == 0


def test_promote_figures_differ_only_in_the_title_band(
    conf_built, tmp_path
) -> None:
    """Make sure that promoted figures differ only in the title band.

    The test checks the pixels, the words, and that the sources stay
    unchanged.
    """
    import numpy as np
    from matplotlib import image as mpimg
    from PIL import Image

    before = _hashes(conf_built)
    out = tmp_path / "report.md"
    assert fb.main(["promote", "--document", str(conf_built / "doc.md"), "--out", str(out)]) == 0
    assert _hashes(conf_built) == before  # no file of the build changed
    figures = tmp_path / "report.figures"
    assert sorted(p.name for p in figures.iterdir()) == [
        f"{s}.png" for s in fb.FIGURE_FILES
    ]
    text = out.read_text()
    assert "(report.figures/F1_primary.png)" in text
    assert "doc.figures" not in text and "doc.trace.csv" not in text
    for stem in fb.FIGURE_FILES:
        a = mpimg.imread(conf_built / "doc.figures" / f"{stem}.png")
        b = mpimg.imread(figures / f"{stem}.png")
        assert a.shape == b.shape
        band = max(_title_rows(a), _title_rows(b))
        assert 20 < band < 80  # the two title lines (measured 48, 66, 53)
        assert np.array_equal(a[band:], b[band:])  # tolerance zero
        assert not np.array_equal(a[:band], b[:band])  # the title changed
        info = Image.open(figures / f"{stem}.png").info
        assert not re.search(
            r"unpromoted|preliminary|confirmatory",
            " ".join(str(v) for v in info.values()),
            re.I,
        )


def test_promoted_figure_texts_hold_no_pre_promotion_word(conf_built) -> None:
    """Make sure that no figure text or title has a pre-promotion word."""
    banned = re.compile(r"unpromoted|preliminary|confirmatory", re.I)
    assert not banned.search(fb.promoted_title("CONF-1"))
    seen: list[str] = []
    real = fb.save_figure

    def spy(fig, path):
        """Record each text of a figure, then save it."""
        from matplotlib.text import Text

        seen.extend(t.get_text() for t in fig.findobj(Text))
        real(fig, path)

    _, constants, sources = fb.load_sources(conf_built, "doc", {})
    import tempfile

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fb, "git_freeze_commit", lambda root: "c" * 40)
        mp.setattr(fb, "save_figure", spy)
        with tempfile.TemporaryDirectory() as tmp:
            builder = fb.Builder(
                sources,
                constants,
                Path(tmp),
                "doc",
                title=fb.promoted_title("CONF-1"),
                figures_dir=Path(tmp) / "f",
            )
            for name in ("F1", "F2", "F3"):
                builder.figure(name)
    assert any("FINDINGS FOR SEED CONF-1" in t for t in seen)
    assert not [t for t in seen if banned.search(t)]


@pytest.mark.parametrize("how", ["raise", "banned word", "moved panel"])
def test_promote_fails_closed_on_a_figure_problem(
    conf_built, tmp_path, monkeypatch, how
) -> None:
    """Make sure that a figure problem leaves no promoted file or directory."""
    real = fb.draw_panels
    if how == "raise":

        def bad_draw(*a, **k):
            """Raise a render failure."""
            raise RuntimeError("render failure")

        monkeypatch.setattr(fb, "draw_panels", bad_draw)
    elif how == "banned word":
        monkeypatch.setattr(fb, "promoted_title", lambda seed: "UNPROMOTED\nx")
    else:

        def moved(*a, **k):
            """Draw the real panels, then move the first panel."""
            fig = real(*a, **k)
            fig.axes[0].set_xlim(-5, 5)  # changes pixels outside the title
            return fig

        monkeypatch.setattr(fb, "draw_panels", moved)
    before = _hashes(conf_built)
    out = tmp_path / "report.md"
    argv = ["promote", "--document", str(conf_built / "doc.md"), "--out", str(out)]
    if how == "raise":
        with pytest.raises(RuntimeError):
            fb.main(argv)
    else:  # a banned word and a moved panel fail the checks (exit 1)
        assert fb.main(argv) == 1
    assert list(tmp_path.iterdir()) == []  # nothing left behind
    assert _hashes(conf_built) == before


def test_promote_leaves_nothing_when_the_final_move_fails(
    conf_built, tmp_path, monkeypatch
) -> None:
    """Make sure that a failed final move leaves no copy or partial folder."""

    def half_move(src: str, dst: str) -> None:
        """Leave a partial folder, then fail like a full disk."""
        Path(dst).mkdir()
        (Path(dst) / "F1_primary.png").write_bytes(b"partial")
        raise OSError("disk full")

    import shutil

    monkeypatch.setattr(shutil, "move", half_move)
    out = tmp_path / "report.md"
    before = _hashes(conf_built)
    with pytest.raises(OSError):
        fb.main(["promote", "--document", str(conf_built / "doc.md"), "--out", str(out)])
    assert list(tmp_path.iterdir()) == []
    assert _hashes(conf_built) == before


def test_promote_reads_the_pointer_edits_from_its_own_table() -> None:
    """Make sure that the check table holds the pointer sentences literally."""
    old, new = fb.allowed_edits("doc", "out")[-1]
    assert old != fb.trace_sentence_old("zzz") and "doc.trace.csv" in old
    assert new == fb.TRACE_SENTENCE_NEW and not re.search(r"\d", new)


def test_promote_needs_the_sources_file_for_the_figures(tmp_path) -> None:
    """Make sure that image links with no sources file are refused (exit 2)."""
    src = tmp_path / "doc.md"
    src.write_text(FIG_PRE)
    out = tmp_path / "out.md"
    assert fb.main(["promote", "--document", str(src), "--out", str(out)]) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.md"]
    assert fb.main(["promote", "--document", str(src), "--out", str(out), "--no-figures"]) == 0
    assert "(doc.figures/F1_primary.png)" in out.read_text()


# Tests of appendix A, built from several development and extension runs.
# References: each expected string below is typed from the values that
# ``make_dev`` and ``make_ext`` plant (numbers and words chosen by hand). No
# expected string is read back from the tool. Each comparison is exact, so
# there is no tolerance. Two regression guards (``test_regression_*``)
# compare the tool with older output: the tool at the base commit and the
# committed promoted copy.
BASE_COMMIT = "a3b0b65"
APP_LABEL = "Development context: not a hypothesis test."
APP_WORDS = "development seeds, exploratory, not confirmatory"
EXT_WORDS = (
    "systems outside the v3 design; exploratory readings pre-specified in "
    "WU-0021.2"
)
PER_SYSTEM = "per-system only, no overall verdict"
GATE_CHECKS = ("V1", "V2", "V4", "V5", "V6", "V7")
WORDS = ["pass", "fail", "inconclusive"]


def make_dev(seed: str, shift: int, gate: dict | None = None) -> dict:
    """Make a development run of the three v3 systems with planted values.

    Each value is distinct. Seed ``DEV-k`` has shift k. Verdict words rotate
    with k. The ``lambda_max`` of system n is ``0.5 + 0.1 n + 0.01 k``. The
    median valid prediction time (VPT) of CP is ``2 + n + 0.25 k``.
    """
    out = make_results(gate=gate)
    out["provenance"].update(
        seed_id=seed,
        label=f"DEVELOPMENT ({seed}): not a hypothesis test",
        commit="d" * 40,
        wall_seconds=1000.0 + shift,
        device={"backend": "gpu"},
    )
    for n, s in enumerate(SYSTEMS):
        block = out["systems"][s]
        set_path(block, "context/lambda_max", 0.5 + 0.1 * n + 0.01 * shift)
        set_path(
            block, "validation/cp_median_vpt_lyapunov", 2 + n + 0.25 * shift
        )
        for k, item in enumerate(CONSTANTS["identifiers"]):
            out["verdicts"][item["key"]]["by_system"][s] = WORDS[
                (shift + n + k) % 3
            ]
        for part in CONSTANTS["primary_parts"]:
            est = 0.2 + 0.01 * n + 0.001 * shift
            set_path(block, part["estimate"], est)
            set_path(block, part["interval"], [est - 0.05, est + 0.05])
    return out


def make_ext(
    system: str, shift: int = 0, flags: dict | None = None
) -> dict:
    """Make an extension run (one system outside v3) with planted values.

    ``flags`` overrides stored gate flags, for example ``{"V7": False}``.
    Then gate_pass is also written as False. The stored overall word is
    "per-system only", as the real runs store it.
    """
    out = make_results()
    block = out["systems"]["lorenz63"]
    out["systems"] = {system: block}
    out["config"] = {"core_systems": [system]}
    out["provenance"].update(
        seed_id="DEV-3",
        label="DEVELOPMENT (DEV-3): not a hypothesis test",
        commit="e" * 40,
        wall_seconds=900.0 + shift,
        device={"backend": "gpu"},
    )
    gate = block["validation"]["gate"]
    for key, value in (flags or {}).items():
        gate[key] = value
        if value is False:
            gate["gate_pass"] = False
    set_path(block, "context/lambda_max", 0.07 + 0.01 * shift)
    set_path(block, "validation/cp_median_vpt_lyapunov", 3.5 + shift)
    out["handling"]["by_system"] = {system: out["handling"]["by_system"]["chua"]}
    for k, item in enumerate(CONSTANTS["identifiers"]):
        word = WORDS[(shift + k) % 3]
        out["verdicts"][item["key"]] = {
            "by_system": {system: word},
            "verdict": "per-system only",
        }
    return out


def app_args(
    tmp: Path,
    dev: dict | None = None,
    ext: dict | None = None,
    **extra,
) -> Namespace:
    """Make the arguments of ``render`` for development and extension runs.

    ``dev`` maps a seed ID to its results. ``ext`` maps a name to its
    results. The order of the dicts is the order on the command line.
    """
    dev = {"DEV-1": make_dev("DEV-1", 1)} if dev is None else dev
    ext = {} if ext is None else ext
    dev_paths = []
    for name, results in dev.items():
        dev_paths.append(str(write_run(tmp / f"d_{name}", results)))
    ext_paths = []
    for name, results in ext.items():
        ext_paths.append(str(write_run(tmp / f"x_{name}", results)))
    return render_args(
        tmp, development=dev_paths or None, extension=ext_paths or None, **extra
    )


def app_runs(provisional: bool = True) -> tuple[dict, dict]:
    """Return the DEV-1, DEV-3 and DEV-4 runs and two extension runs.

    Chua of DEV-3 fails gate check V7.
    """
    dev = {
        "DEV-1": make_dev("DEV-1", 1),
        "DEV-3": make_dev("DEV-3", 3),
        "DEV-4": make_dev("DEV-4", 4),
    }
    if provisional:
        gate = dev["DEV-3"]["systems"]["chua"]["validation"]["gate"]
        gate.update(V7=False, gate_pass=False)
    ext = {
        "hyper_zeta": make_ext("hyper_zeta", 0),
        "lorenz63_r166": make_ext("lorenz63_r166", 1, {"V7": False}),
    }
    return dev, ext


@pytest.fixture(scope="module")
def appendix(tmp_path_factory):
    """Build once with the ensemble and two extension runs (stub figures)."""
    tmp = tmp_path_factory.mktemp("appendix")
    dev, ext = app_runs()
    return tmp, fast_build_args(app_args(tmp, dev, ext))


def fast_build_args(args: Namespace) -> Path:
    """Render with stub figures and return the output directory."""
    with stub_figures():
        assert fb.render(args) == 0
    return Path(args.out)


def appendix_lines(out: Path) -> list[str]:
    """Return the document lines from the heading of appendix A to B."""
    lines = doc_of(out).split("\n")
    start = next(k for k, x in enumerate(lines) if x.startswith("## A."))
    end = next(k for k, x in enumerate(lines) if x.startswith("## B."))
    return lines[start:end]


def row_line(out: Path, source: str, path: str) -> str:
    """Return the document line of the first trace row of a source and path."""
    lines = doc_of(out).split("\n")
    row = next(
        r for r in trace_of(out) if r["source"] == source and r["path"] == path
    )
    return lines[int(row["line"]) - 1]


def test_arguments_repeat_and_order_does_not_matter(tmp_path) -> None:
    """Make sure that ``--development`` and ``--extension`` can repeat.

    Their order has no effect. Reference: the command-line parser, plus byte
    equality of two builds whose arguments are in opposite orders.
    """
    dev, ext = app_runs()
    first = app_args(tmp_path / "a", dev, ext)
    second = app_args(
        tmp_path / "b",
        dict(reversed(list(dev.items()))),
        dict(reversed(list(ext.items()))),
    )
    outs = []
    for args in (first, second):
        outs.append(fast_build_args(args))
    for name in ("doc.md", "doc.trace.csv"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes()
    one = json.loads((outs[0] / "doc.sources.json").read_text())
    two = json.loads((outs[1] / "doc.sources.json").read_text())
    assert one["meta"] == two["meta"]
    # The compare_runs text names the two build directories, so it differs.
    for key in one["sha256"]:
        if key != "td":
            assert one["sha256"][key] == two["sha256"][key], key
    assert sorted(one["files"]) == sorted(two["files"])
    assert {n for n in one["files"] if ":" in n} == {
        "dev:DEV-1",
        "dev:DEV-3",
        "dev:DEV-4",
        "ext:hyper_zeta",
        "ext:lorenz63_r166",
    }
    # The command line.
    argv = ["render", "--official", first.official, "--crosscheck",
            first.crosscheck, "--td", first.td, "--out",
            str(tmp_path / "cli"), "--stem", "doc"]
    for path in first.development:
        argv += ["--development", path]
    for path in first.extension:
        argv += ["--extension", path]
    with stub_figures():
        assert fb.main(argv) == 0


def test_appendix_shows_the_planted_values_side_by_side(appendix) -> None:
    """Make sure that the appendix shows the planted values side by side.

    The values are the gate flags, lambda_max, VPT and verdict words.
    """
    _, out = appendix
    lines = appendix_lines(out)
    text = "\n".join(lines)
    # System-major order: the three seeds of a system are adjacent rows.
    for n, system in enumerate(SYSTEMS):
        found = [
            k for k, x in enumerate(lines)
            if x.startswith(f"| {system}") and "lambda" not in x
            and f"{0.5 + 0.1 * n + 0.01 * 1:.4g}" in x
        ]
        assert found, system
    for seed, shift in (("DEV-1", 1), ("DEV-3", 3), ("DEV-4", 4)):
        for n, system in enumerate(SYSTEMS):
            line = row_line(
                out, f"dev:{seed}", f"systems/{system}/context/lambda_max"
            )
            assert line.startswith(f"| {system}")
            assert f"| {seed} |" in line
            assert f"{0.5 + 0.1 * n + 0.01 * shift:.4g}" in line
            assert f"{2 + n + 0.25 * shift:.3g}" in line
            for k, item in enumerate(CONSTANTS["identifiers"]):
                if item["role"] != "primary":
                    continue
                v = row_line(
                    out, f"dev:{seed}", f"verdicts/{item['key']}/by_system/{system}"
                )
                word = WORDS[(shift + n + k) % 3]
                assert f"| {system}" in v and f"| {word}" in v
    # The stored flags, as yes and no.
    chua = row_line(out, "dev:DEV-3", "systems/chua/validation/gate/V7")
    cells = [c.strip() for c in chua.strip().strip("|").split("|")]
    assert "PROVISIONAL" in cells[0] and cells[7:9] == ["no", "no"]  # V7, gate_pass
    for system, source in (("hyper_zeta", "ext:hyper_zeta"),
                           ("lorenz63_r166", "ext:lorenz63_r166")):
        line = row_line(out, source, f"systems/{system}/context/lambda_max")
        assert line.startswith(f"| {system}") and "| DEV-3 |" in line
    assert f"{0.07 + 0.01 * 1:.4g}" in row_line(
        out, "ext:lorenz63_r166", "systems/lorenz63_r166/context/lambda_max"
    )
    # The 18 primary parts of each seed: estimate and interval as planted.
    for seed, shift in (("DEV-1", 1), ("DEV-3", 3), ("DEV-4", 4)):
        for n, system in enumerate(SYSTEMS):
            est = row_line(
                out, f"dev:{seed}", f"systems/{system}/{CONSTANTS['primary_parts'][0]['estimate']}"
            )
            e = 0.2 + 0.01 * n + 0.001 * shift
            assert f"{e:.4g}" in est and f"[{e - 0.05:.4g}, {e + 0.05:.4g}]" in est
    assert "No development appendix" not in text


def test_labels_head_every_appendix_table(appendix) -> None:
    """Make sure that the development label with the seeds heads each table."""
    _, out = appendix
    lines = appendix_lines(out)
    in_ext = False
    tables = 0
    for k, line in enumerate(lines):
        in_ext = line.startswith("### A.2") or (in_ext and not line.startswith("### A.1"))
        if line.startswith("|") and not lines[k - 1].startswith("|"):
            tables += 1
            lead = next(x for x in reversed(lines[:k]) if x.strip())
            assert lead.startswith(APP_LABEL), lead
            assert APP_WORDS in lead and "Seeds: " in lead
            if in_ext:
                assert "Seeds: DEV-3;" in lead
                assert EXT_WORDS in lead and PER_SYSTEM in lead
            else:
                assert "Seeds: DEV-1, DEV-3, DEV-4;" in lead
    assert tables >= 10
    assert any(x.startswith("### A.1") for x in lines)
    assert any(x.startswith("### A.2") for x in lines)
    assert APP_LABEL in lines[2] and APP_WORDS in lines[2]


def test_no_overall_verdict_and_no_aggregate(appendix) -> None:
    """Make sure that the overall word is never quoted and nothing is pooled."""
    _, out = appendix
    rows = trace_of(out)
    app = [r for r in rows if r["source"].startswith(("dev:", "ext:"))]
    assert app and all(r["tag"] == "DEVELOPMENT" for r in app)
    assert not [
        r for r in app if re.fullmatch(r"verdicts/[^/]+/verdict", r["path"])
    ]
    lines = appendix_lines(out)
    assert any(PER_SYSTEM in x for x in lines)  # the label, from the tool
    for line in lines:
        if line.startswith("|"):  # a table row holds only stored values
            for word in ("mean", "average", "pooled", "overall"):
                assert word not in line, line


def test_provisional_marks_follow_the_stored_flags(appendix) -> None:
    """Make sure that a failed stored gate marks each line of its system."""
    _, out = appendix
    rows = trace_of(out)
    lines = doc_of(out).split("\n")
    sources = rebuilt(out)
    marked = set()
    for r in rows:
        if not r["source"].startswith(("dev:", "ext:")):
            continue
        m = re.match(r"systems/([^/]+)/|verdicts/[^/]+/by_system/([^/]+)$", r["path"])
        if not m:
            continue
        system = m.group(1) or m.group(2)
        line = lines[int(r["line"]) - 1]
        if (r["source"], system) in {
            ("dev:DEV-3", "chua"),
            ("ext:lorenz63_r166", "lorenz63_r166"),
        }:
            assert "PROVISIONAL" in line, (r["source"], r["path"])
            marked.add((r["source"], system))
        else:
            assert "PROVISIONAL" not in line, (r["source"], r["path"])
    assert marked == {("dev:DEV-3", "chua"), ("ext:lorenz63_r166", "lorenz63_r166")}
    text = "\n".join(appendix_lines(out))
    assert "chua (seed DEV-3: V7)" in text
    assert "lorenz63_r166 (seed DEV-3: V7)" in text
    assert "hyper_zeta (seed" not in text
    assert fb.check_appendix(lines, sources, rows) == []


def test_all_flags_true_but_gate_pass_false_is_shown_as_stored(tmp_path) -> None:
    """Make sure that the tool reads gate_pass and does not compute it.

    The tool does not compute gate_pass from the gate checks V1 to V7.
    """
    ext = make_ext("odd_sys")
    ext["systems"]["odd_sys"]["validation"]["gate"]["gate_pass"] = False
    out = fast_build_args(app_args(tmp_path, {}, {"odd": ext}))
    line = row_line(
        out, "ext:odd_sys", "systems/odd_sys/validation/gate/gate_pass"
    )
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    assert "PROVISIONAL" in cells[0] and cells[2:8] == ["yes"] * 6
    assert cells[8] == "no"
    assert "odd_sys (seed DEV-3: gate_pass not true)" in doc_of(out)
    # A word that disagrees with its estimate is copied as stored.
    word = row_line(out, "ext:odd_sys", "verdicts/H2a/by_system/odd_sys")
    assert f"| {WORDS[(0 + 5) % 3]}" in word  # H2a is identifier index 5


def test_equal_hash_under_another_name_is_refused(appendix) -> None:
    """Make sure that ``make_meta`` refuses a file with the hash of another."""
    _, out = appendix
    record = json.loads((out / "doc.sources.json").read_text())
    shas = dict(record["sha256"])
    sources = rebuilt(out)
    for twin in ("official", "crosscheck", "ext:hyper_zeta"):
        changed = dict(shas, **{"dev:DEV-1": shas[twin]})
        with pytest.raises(fb.ToolError, match="same SHA-256"):
            fb.make_meta(sources, changed, record["manifest"], None, "doc", ROOT)


def test_new_code_does_not_recompute_anything() -> None:
    """Make sure that the appendix code computes no statistic or verdict.

    The code only reads and formats. Reference: a scan of the source text of
    the appendix functions for the tokens of a computation.
    """
    import ast
    import inspect
    import textwrap

    names = [n for n in dir(fb.Builder) if n.startswith("app_")]
    assert len(names) >= 8
    trees = [
        ast.parse(textwrap.dedent(inspect.getsource(getattr(fb.Builder, n))))
        for n in names
    ]
    trees += [
        ast.parse(inspect.getsource(f))
        for f in (fb.check_appendix, fb.check_appendix_sources)
    ]
    used = set()
    for tree in trees:  # names and attributes, not the words of the prose
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
    forbidden = {"mean", "median", "std", "var", "sum", "max", "min", "np",
                 "numpy", "statistics", "lpcstudy", "float", "round",
                 "percentile", "quantile", "compare_runs", "differing_words"}
    assert not used & forbidden, used & forbidden


def test_new_sources_are_valid_only_in_the_development_section(appendix) -> None:
    """Make sure that a wrong-source row of each new kind fails the check.

    The new kinds are valid only in the development section.
    """
    _, out = appendix
    rows = trace_of(out)
    lines = doc_of(out).split("\n")
    sources = rebuilt(out)
    for tag in ("PRE-REGISTERED", "CROSS-CHECK", "DIAGNOSTIC", ""):
        for source in ("dev:DEV-1", "ext:hyper_zeta"):
            row = next(r for r in rows if r["tag"] == tag)
            changed = [dict(r) for r in rows]
            changed[int(row["id"])]["source"] = source
            problems = fb.check_rows(changed, lines, sources)
            assert any("not allowed" in p for p in problems), (tag, source)
    for source in ("official", "crosscheck", "official_words", "td"):
        row = next(
            r for r in rows if r["source"].startswith("dev:")
        )
        changed = [dict(r) for r in rows]
        changed[int(row["id"])]["source"] = source
        problems = fb.check_rows(changed, lines, sources)
        assert any("not allowed" in p for p in problems), source
    kinds = {r["source"].split(":")[0] for r in rows if ":" in r["source"]}
    assert kinds == {"dev", "ext"}


def test_independent_appendix_checks_fail_on_planted_defects(appendix) -> None:
    """Make sure that the text checks find each planted appendix defect.

    The checks cover the label, the overall verdict, PROVISIONAL and the
    wording.
    """
    _, out = appendix
    rows = trace_of(out)
    lines = doc_of(out).split("\n")
    sources = rebuilt(out)
    assert fb.check_appendix(lines, sources, rows) == []
    # A label line removed.
    k = next(k for k, x in enumerate(lines) if x.startswith(APP_LABEL) and k > 0
             and lines[k + 2].startswith("| System"))
    cut = lines[:k] + ["Some other line."] + lines[k + 1 :]
    assert any("label" in p for p in fb.check_appendix(cut, sources, rows))
    # The extension words removed from an A.2 label.
    k2 = max(k2 for k2, x in enumerate(lines)
             if x.startswith(APP_LABEL) and PER_SYSTEM in x)
    weak = list(lines)
    weak[k2] = weak[k2].replace(PER_SYSTEM, "")
    assert any("label" in p for p in fb.check_appendix(weak, sources, rows))
    # An overall verdict row.
    extra = [dict(r) for r in rows]
    extra.append(dict(extra[-1], source="ext:hyper_zeta", path="verdicts/H2a/verdict",
                      tag="DEVELOPMENT"))
    assert any("overall" in p for p in fb.check_appendix(lines, sources, extra))
    # A mark blanked.
    bad = [x.replace(" PROVISIONAL", "") if x.startswith("| chua") else x for x in lines]
    assert any("PROVISIONAL" in p for p in fb.check_appendix(bad, sources, rows))
    # Banned wording in the development section (all modes).
    k3 = next(k for k, x in enumerate(lines) if x.startswith("### A.1"))
    said = list(lines)
    said[k3 + 2] = said[k3 + 2] + " This shows that the method works."
    problems = fb.check_text(said, sources, rows)
    assert any("banned phrase" in p for p in problems)


def test_edited_development_file_fails_check(appendix, tmp_path) -> None:
    """Make sure that the SHA-256 of each development file is checked again."""
    _, out = appendix
    record = json.loads((out / "doc.sources.json").read_text())
    assert set(record["sha256"]) >= {"dev:DEV-1", "ext:hyper_zeta"}
    original = Path(record["files"]["dev:DEV-3"])
    changed = tmp_path / "results.json"
    changed.write_bytes(original.read_bytes() + b" ")
    with pytest.raises(fb.ToolError, match="changed since the build"):
        fb.run_check(out, "doc", {"dev:DEV-3": str(changed)})
    meta = record["meta"]
    assert meta["sha_dev:DEV-3"] == record["sha256"]["dev:DEV-3"]
    assert record["sha256"]["dev:DEV-3"] in doc_of(out)


def test_appendix_mode_changes_only_the_development_section(tmp_path) -> None:
    """Make sure that the appendix mode changes only the development section.

    The sealed sections and their trace rows are the same with and without
    the appendix.
    """
    dev, ext = app_runs()
    plain = fast_build_args(render_args(tmp_path / "p"))
    full = fast_build_args(app_args(tmp_path / "f", dev, ext))
    a, b = doc_of(plain), doc_of(full)
    head = a[: a.index("## A. ")]
    assert b.startswith(head)
    tail_a = a[a.index("## B. ") : a.index("## C. ")]
    tail_b = b[b.index("## B. ") : b.index("## C. ")]
    assert tail_a == tail_b
    rows_a, rows_b = trace_of(plain), trace_of(full)
    n = next(k for k, r in enumerate(rows_a) if r["tag"] == "DEVELOPMENT" or k > 0 and rows_a[k]["line"] and int(rows_a[k]["line"]) > a[: a.index("## A. ")].count("\n"))
    assert [dict(r) for r in rows_a[:n]] == [dict(r) for r in rows_b[:n]]
    assert not [r for r in rows_b[:n] if ":" in r["source"]]
    # The figures of the sealed part are the same bytes.
    for name in ("F1_primary", "F2_secondary", "F3_crosscheck"):
        assert (plain / "doc.figures" / f"{name}.png").read_bytes() == (
            full / "doc.figures" / f"{name}.png"
        ).read_bytes()


def refused(tmp: Path, match: str, dev=None, ext=None, edit=None) -> None:
    """Make sure that a render with these runs refuses with ``match``."""
    args = app_args(tmp, dev, ext)
    if edit:
        edit(args)
    with pytest.raises(fb.ToolError, match=match):
        with stub_figures():
            fb.render(args)
    assert not Path(args.out).exists()


def test_refusals(tmp_path) -> None:
    """Make sure that each refusal exits with a ToolError and writes nothing."""
    dev, ext = app_runs(provisional=False)
    conf = make_results("confirmatory")
    refused(tmp_path / "a", "must be a development run", {**dev, "DEV-9x": conf}, ext)
    refused(tmp_path / "b", "must be a development run", dev,
            {"c": conf})
    incomplete = make_dev("DEV-5", 5)
    incomplete["provenance"]["complete"] = False
    refused(tmp_path / "c", "is not complete", {**dev, "DEV-5": incomplete}, ext)
    other = make_ext("fresh_sys", 1)
    other["provenance"]["complete"] = False
    refused(tmp_path / "d", "is not complete", dev, {**ext, "z": other})
    # A duplicate: the same SHA-256 under another name, and the same path.
    same = make_dev("DEV-1", 1)
    refused(tmp_path / "e", "same seed id", {"DEV-1": dev["DEV-1"], "DEV-1b": same}, ext)
    twin = copy.deepcopy(dev["DEV-3"])
    twin["provenance"]["seed_id"] = "DEV-3"
    refused(tmp_path / "f", "same seed id|duplicate", {**dev, "twin": twin}, ext)

    def repeat_path(args: Namespace) -> None:
        """Give the first development run twice."""
        args.development = [args.development[0], args.development[0]]

    refused(tmp_path / "g", "duplicate", dev, ext, repeat_path)

    def official_again(args: Namespace) -> None:
        """Give the official run as a development run too."""
        args.development = [*args.development, args.official]

    refused(tmp_path / "h", "duplicate|same seed id|must be", dev, ext, official_again)
    # The same bytes at another path.
    def copy_bytes(args: Namespace) -> None:
        """Add a copy of a development file at another path."""
        clone = Path(args.development[1]).parent / "clone"
        clone.mkdir()
        shutil.copy(Path(args.development[1]) / "results.json", clone / "results.json")
        args.development = [*args.development, str(clone)]

    refused(tmp_path / "i", "duplicate|same seed id", dev, ext, copy_bytes)
    wrong = make_dev("DEV-6", 6)
    wrong["config"]["core_systems"] = ["lorenz63", "rossler"]
    refused(tmp_path / "j", "core_systems", {**dev, "DEV-6": wrong}, ext)
    v3 = make_ext("chua", 2)
    refused(tmp_path / "k", "system of v3", dev, {**ext, "chua": v3})
    empty = make_ext("hyper_two", 2)
    empty["config"]["core_systems"] = []
    refused(tmp_path / "l", "no core_systems", dev, {**ext, "e": empty})
    shared = make_ext("lorenz63_r166", 5)
    shared["provenance"]["commit"] = "f" * 40
    refused(tmp_path / "m", "shared|same systems", dev, {**ext, "s": shared})


def test_regression_no_new_arguments_equals_the_base_tool(tmp_path) -> None:
    """Make sure that without the new arguments the output equals the base tool.

    This is a regression guard, not correctness evidence. The reference is
    the tool at the base commit (``git show``), run on the same inputs with
    the same stub figures. The document, trace, ``sources.json`` and figure
    files must be byte-identical. The test uses no development run, and
    exactly one (the legacy appendix, source name ``dev``).
    """
    shown = subprocess.run(
        ["git", "show", f"{BASE_COMMIT}:tools/findings_build.py"],
        cwd=ROOT,
        capture_output=True,
    )
    if shown.returncode != 0:
        pytest.skip(f"commit {BASE_COMMIT} is not in this repository")
    folder = tmp_path / "base" / "tools"
    folder.mkdir(parents=True)
    (folder / "findings_build.py").write_bytes(shown.stdout)
    shutil.copytree(ROOT / "tools" / "findings", folder / "findings")
    spec = importlib.util.spec_from_file_location(
        "findings_base", folder / "findings_build.py"
    )
    base = importlib.util.module_from_spec(spec)
    sys.modules["findings_base"] = base
    spec.loader.exec_module(base)
    for name, with_dev in (("none", False), ("one", True)):
        outs = []
        for label, module in (("base", base), ("new", fb)):
            tmp = tmp_path / f"{name}-{label}"
            args = render_args(tmp)
            if with_dev:
                write_run(tmp / "dev", make_results())
                args.development = str(tmp / "dev")
            with pytest.MonkeyPatch.context() as mp:
                for fn in ("draw_panels", "draw_crosscheck"):
                    mp.setattr(
                        module, fn, lambda *a, **k: plt.figure(figsize=(1, 1))
                    )
                assert module.render(args) == 0
            outs.append(Path(args.out))
        files = sorted(p.relative_to(outs[0]) for p in outs[0].rglob("*") if p.is_file())
        assert files and files == sorted(
            p.relative_to(outs[1]) for p in outs[1].rglob("*") if p.is_file()
        )
        for rel in files:
            one, two = (outs[0] / rel).read_bytes(), (outs[1] / rel).read_bytes()
            if rel.name == "doc.sources.json":
                # The two runs are in different folders. Thus the paths
                # differ, and so does the hash of the compare_runs text that
                # names them.
                one, two = (
                    json.loads(
                        x.decode().replace(str(tmp_path / f"{name}-{lab}"), "T")
                    )
                    for x, lab in ((one, "base"), (two, "new"))
                )
                for tree in (one, two):
                    del tree["sha256"]["td"]
            assert one == two, (name, str(rel))
    assert '"dev"' in (outs[1] / "doc.sources.json").read_text()


def test_regression_promoted_copy_equals_the_committed_report() -> None:
    """Make sure that ``promote_text`` gives the committed promoted copy.

    The input is the committed findings document. This is a regression guard
    on the text path of ``promote``. It reads no sealed result, because it
    does not render the figures again. Reference: the committed
    ``promoted/CONF-1/report.md``. Its SHA-256 is in
    ``promoted/CONF-1.sha256``.
    """
    src = ROOT / "docs/archive/notes/2026-10-20-prelim-findings-conf1.md"
    copy_ = ROOT / "promoted/CONF-1/report.md"
    if not src.is_file() or not copy_.is_file():
        pytest.skip("the committed findings document or promoted copy is absent")
    promoted = fb.promote_text(
        src.read_text(), "2026-10-20-prelim-findings-conf1", "report"
    )
    assert promoted.encode() == copy_.read_bytes()
    listed = (ROOT / "promoted/CONF-1.sha256").read_text()
    assert f"{fb.sha256_of(copy_)}  promoted/CONF-1/report.md" in listed


# Tests of the appendix text, and of the standalone appendix.
def test_opening_paragraph_is_true_for_any_host(appendix) -> None:
    """Make sure that the opening sentences name no "official result".

    The host of the fixture is a development run (DEV-9). Thus a sentence
    that compares nothing "with the official result", or says that the
    numbers appear "only here" next to development sections, is false.
    Reference: the text of the document, read by the test.
    """
    _, out = appendix
    lines = appendix_lines(out)
    opening = next(x for x in lines[1:] if x.strip())
    assert opening.startswith(APP_LABEL) and APP_WORDS in opening
    assert "official" not in opening.lower()
    assert "appear only here" not in opening
    assert "only in this appendix" in opening


def test_part_and_seed_ids_are_checked_from_the_trace(appendix) -> None:
    """Make sure that a wrong seed ID or no A.2 heading fails the check.

    The check is ``check_appendix``. It reads the part and seed IDs from the
    trace.
    """
    _, out = appendix
    rows = trace_of(out)
    lines = doc_of(out).split("\n")
    sources = rebuilt(out)
    ext_lead = max(
        k for k, x in enumerate(lines) if x.startswith(APP_LABEL) and PER_SYSTEM in x
    )
    wrong = list(lines)
    wrong[ext_lead] = wrong[ext_lead].replace("Seeds: DEV-3;", "Seeds: DEV-9;")
    assert any("seed ids" in p for p in fb.check_appendix(wrong, sources, rows))
    dev_lead = next(
        k for k, x in enumerate(lines) if "Seeds: DEV-1, DEV-3, DEV-4;" in x
    )
    short = list(lines)
    short[dev_lead] = short[dev_lead].replace("DEV-1, DEV-3, DEV-4", "DEV-1, DEV-3")
    assert any("seed ids" in p for p in fb.check_appendix(short, sources, rows))
    # The A.2 heading removed, and the extension words cut from each A.2
    # lead.
    bare = [x for x in lines if not x.startswith("### A.2")]
    bare = [
        x.replace(f"; {EXT_WORDS}; {PER_SYSTEM}", "") if x.startswith(APP_LABEL) else x
        for x in bare
    ]
    # The rows moved up by one line: shift the trace the same way.
    cut = next(k for k, x in enumerate(lines) if x.startswith("### A.2"))
    moved = [
        dict(r, line=str(int(r["line"]) - (1 if int(r["line"]) > cut + 1 else 0)))
        for r in rows
    ]
    assert any("label" in p for p in fb.check_appendix(bare, sources, moved))


def test_run_table_names_carry_the_provisional_mark(appendix) -> None:
    """Make sure that the mark follows each failing system in the run table."""
    _, out = appendix
    rows = trace_of(out)
    lines = doc_of(out).split("\n")
    sources = rebuilt(out)
    run = row_line(out, "ext:lorenz63_r166", "provenance/commit")
    assert "| lorenz63_r166 PROVISIONAL |" in run
    ok = row_line(out, "ext:hyper_zeta", "provenance/commit")
    assert "| hyper_zeta |" in ok
    dev = row_line(out, "dev:DEV-3", "provenance/commit")
    assert "lorenz63, rossler, chua PROVISIONAL |" in dev
    bad = [
        x.replace("lorenz63_r166 PROVISIONAL |", "lorenz63_r166 |")
        if "provenance" not in x and x.startswith("| DEV-3 | lorenz63_r166") else x
        for x in lines
    ]
    assert bad != lines
    assert any("PROVISIONAL" in p for p in fb.check_appendix(bad, sources, rows))
    spurious = [
        x.replace("| hyper_zeta |", "| hyper_zeta PROVISIONAL |")
        if x.startswith("| DEV-3 | hyper_zeta") else x
        for x in lines
    ]
    assert any("PROVISIONAL" in p for p in fb.check_appendix(spurious, sources, rows))


def standalone_args(tmp: Path, dev=None, ext=None, **extra) -> Namespace:
    """Make the arguments of ``appendix`` for synthetic runs under ``tmp``."""
    if dev is None and ext is None:
        dev, ext = app_runs()
    dev, ext = dev or {}, ext or {}
    return Namespace(
        development=[str(write_run(tmp / f"d_{n}", r)) for n, r in dev.items()] or None,
        extension=[str(write_run(tmp / f"x_{n}", r)) for n, r in ext.items()] or None,
        out=str(tmp / "out"),
        stem="app",
        **extra,
    )


@pytest.fixture(scope="module")
def standalone(tmp_path_factory):
    """Build one standalone appendix and return its directories."""
    tmp = tmp_path_factory.mktemp("standalone")
    args = standalone_args(tmp)
    assert fb.appendix(args) == 0
    return tmp, Path(args.out)


def test_standalone_document_has_no_host_content(standalone) -> None:
    """Make sure that the standalone appendix has no findings content."""
    _, out = standalone
    text = (out / "app.md").read_text()
    lines = text.split("\n")
    assert lines[0] == "**DEVELOPMENT APPENDIX: not a hypothesis test**"
    assert lines[2] == "# Development appendix: not a hypothesis test"
    for phrase in ("Preliminary findings", "PRE-REGISTERED", "until promotion",
                   "UNPROMOTED", "CROSS-CHECK", "official"):
        assert phrase not in text, phrase
    rows = list(csv.DictReader((out / "app.trace.csv").open(newline="")))
    kinds = {r["source"].split(":")[0] for r in rows}
    assert kinds == {"dev", "ext", "const", "meta"}
    assert {r["tag"] for r in rows if r["source"][:3] in ("dev", "ext")} == {"DEVELOPMENT"}
    assert not [r for r in rows if re.fullmatch(r"verdicts/[^/]+/verdict", r["path"])]
    assert [x for x in lines if x.startswith("## ")] == [
        "## A. Development context [DEVELOPMENT]",
        "## B. Trace",
    ]
    assert not (out / "app.figures").exists()
    record = json.loads((out / "app.sources.json").read_text())
    assert record["kind"] == "appendix"
    assert set(record["files"]) == {
        "dev:DEV-1", "dev:DEV-3", "dev:DEV-4", "ext:hyper_zeta", "ext:lorenz63_r166"
    }
    # The A.1 and A.2 text equals the hosted appendix text from the same runs.
    assert "chua (seed DEV-3: V7)" in text


def test_standalone_check_passes_and_fails_on_planted_defects(
    standalone, tmp_path
) -> None:
    """Make sure that ``check`` passes and fails on each planted defect.

    ``check`` finds the standalone mode from sources.json.
    """
    _, out = standalone
    assert fb.run_check(out, "app", {}) == 0
    assert fb.main(["check", str(out), "--stem", "app"]) == 0

    def edited(name: str, edit) -> int:
        """Copy the build, edit the appendix and return the check code."""
        copy_dir = tmp_path / name
        shutil.copytree(out, copy_dir)
        path = copy_dir / "app.md"
        text = path.read_text()
        new = edit(text)
        assert new != text, name
        path.write_text(new)
        return fb.run_check(copy_dir, "app", {})

    assert edited("word", lambda t: t.replace("| pass |", "| fail |", 1)) == 1
    assert edited("label", lambda t: t.replace(APP_LABEL, "A label.", 1)) == 1
    assert edited("seed", lambda t: t.replace("Seeds: DEV-3;", "Seeds: DEV-9;", 1)) == 1
    assert edited("mark", lambda t: t.replace(" PROVISIONAL", "", 1)) == 1
    assert edited("banned", lambda t: t.replace(
        "Every value in it", "This shows that the method works. Every value in it", 1)) == 1
    assert edited("host", lambda t: t.replace(
        "## B. Trace", "## 4. Overall verdicts [PRE-REGISTERED]\n\n## B. Trace", 1)) == 1
    assert edited("number", lambda t: t.replace("Every value", "Every 7 value", 1)) == 1
    # An edited development file: the hash is checked again.
    record = json.loads((out / "app.sources.json").read_text())
    changed = tmp_path / "results.json"
    changed.write_bytes(Path(record["files"]["ext:hyper_zeta"]).read_bytes() + b" ")
    with pytest.raises(fb.ToolError, match="changed since the build"):
        fb.run_check(out, "app", {"ext:hyper_zeta": str(changed)})
    # Planted rows on the independent text check.
    rows = list(csv.DictReader((out / "app.trace.csv").open(newline="")))
    lines = (out / "app.md").read_text().split("\n")
    sources, _ = fb.load_appendix_sources(out, "app", {})
    row = dict(rows[0], source="official", tag="DEVELOPMENT")
    assert any("official" in p for p in fb.check_appendix_document(lines, sources, [row]))
    overall = dict(
        next(r for r in rows if r["source"].startswith("ext:")),
        path="verdicts/H2a/verdict",
    )
    assert any(
        "overall" in p for p in fb.check_appendix_document(lines, sources, [overall])
    )


def test_standalone_refusals_and_determinism(tmp_path) -> None:
    """Make sure that the standalone command refuses and is deterministic.

    It has the same refusals as the hosted build.
    """
    dev, ext = app_runs()
    first = standalone_args(tmp_path / "a", dev, ext)
    second = standalone_args(
        tmp_path / "b",
        dict(reversed(list(dev.items()))),
        dict(reversed(list(ext.items()))),
    )
    for args in (first, second):
        assert fb.appendix(args) == 0
    for name in ("app.md", "app.trace.csv"):
        assert (Path(first.out) / name).read_bytes() == (Path(second.out) / name).read_bytes()
    one = json.loads((Path(first.out) / "app.sources.json").read_text())
    two = json.loads((Path(second.out) / "app.sources.json").read_text())
    assert one["meta"] == two["meta"]
    # One run alone is enough. No run is refused.
    only = standalone_args(tmp_path / "c", {}, {"x": make_ext("solo_sys")})
    assert fb.appendix(only) == 0
    with pytest.raises(fb.ToolError, match="no --development or --extension"):
        fb.appendix(standalone_args(tmp_path / "d", {}, {}))
    assert not (tmp_path / "d" / "out").exists()
    conf = make_results("confirmatory")
    for name, kwargs, match in (
        ("e", dict(dev={**dev, "c": conf}, ext=ext), "must be a development run"),
        ("f", dict(dev=dev, ext={**ext, "chua": make_ext("chua", 2)}), "system of v3"),
    ):
        args = standalone_args(tmp_path / name, **kwargs)
        with pytest.raises(fb.ToolError, match=match):
            fb.appendix(args)
        assert not Path(args.out).exists()
    incomplete = make_dev("DEV-5", 5)
    incomplete["provenance"]["complete"] = False
    args = standalone_args(tmp_path / "g", {**dev, "DEV-5": incomplete}, ext)
    with pytest.raises(fb.ToolError, match="is not complete"):
        fb.appendix(args)
    # The command line.
    argv = ["appendix", "--out", str(tmp_path / "cli"), "--stem", "app"]
    for path in first.development:
        argv += ["--development", path]
    for path in first.extension:
        argv += ["--extension", path]
    assert fb.main(argv) == 0
    assert (tmp_path / "cli" / "app.md").read_bytes() == (Path(first.out) / "app.md").read_bytes()
