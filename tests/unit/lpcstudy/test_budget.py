"""Test the interval labels, figure captions and QoI tables of budget.py.

``lpcstudy/report/uncertainty_budget.py`` writes the fixed texts that tell a
reader how far to trust each reported number: the label of each confidence
interval, the caption of each figure, the table that declares each quantity of
interest (QoI), and the *uncertainty budget*. The budget has one table for each
primary QoI, with nine rows of error sources. The tests build small fake
results and check these texts.

The references do not come from the code under test. They are strings
typed by hand from docs/study/proposal_and_methods_v3.md (v3), section 7
(levels, block length, number of resamples, multiplicity), and documents
parsed as independent sources. These are the coverage logs of the
simulation study and the decisions file. Matplotlib text extents are the
reference for the caption layout. The simulation cases C1 to C8 (and C4h)
are those of docs/archive/records/work/WU-0006-simstudies.md. The budget
design items M1 to M9 are in DEC-0024 (budget design) in
docs/agent/records/decisions.md, with their derivations in
docs/archive/records/work/WU-0008-report-budget.md. Each check is exact
(strings, counts, an inequality of two bounding boxes), except the formula
checks, which state their tolerance.
"""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import pytest
from test_report import fake_results, fake_system

from lpcstudy.config import SMOKE
from lpcstudy.hypotheses import identifiers
from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE
from lpcstudy.report import captions as report_captions
from lpcstudy.report import coverage
from lpcstudy.report import figures
from lpcstudy.report import interval_labels
from lpcstudy.report import quantities
from lpcstudy.report import uncertainty_budget
from lpcstudy.report.document import write_markdown
from lpcstudy.report.figures import make_figures
from lpcstudy.report.verdict_table import verdicts

TAGS = ("procedure:", "level:", "dependence:", "multiplicity:")
NUMERIC_INTERVAL = re.compile(r"\[-?\d[\d.e+-]*, -?\d[\d.e+-]*\]")
ROOT = Path(__file__).resolve().parents[3]
DECISIONS = ROOT / "docs" / "agent" / "records" / "decisions.md"
M2_COVERAGE_LOG = (
    ROOT
    / "docs"
    / "archive"
    / "notes"
    / "2026-10-11-math-wu0006-scripts"
    / "m2_coverage.log"
)
PROPOSAL = ROOT / "docs" / "study" / "proposal_and_methods_v3.md"


def markdown(tmp_path: Path, mutate=None) -> list[str]:  # noqa: ANN001
    """Return the RESULTS.md lines of the one-system fake results.

    ``mutate`` edits the system first.
    """
    results, config = fake_results("DEV-0")
    system = fake_system(config)
    if mutate is not None:
        mutate(system)
    results["systems"] = {"lorenz63": system}
    results["verdicts"] = verdicts(results, config)
    write_markdown(results, config, tmp_path / "RESULTS.md")
    return (tmp_path / "RESULTS.md").read_text().splitlines()


def test_constants_equal_their_sources() -> None:
    """Make sure that the level and V4 constants equal their sources.

    The level literal equals ``criteria.PRIMARY_LEVEL``. The 200 of gate
    check V4 is the literal in the source. Reference: v3, section 7 (level
    1 - 0.05/3, the Bonferroni split of 0.05 over three primary hypotheses)
    and the text of ``validation/convergence.py`` (``(200, m_draws)`` in the V4
    bootstrap). The budget module keeps copies of these numbers, so that it
    does not import ``criteria``. This test keeps the copies correct.
    """
    from lpcstudy.hypotheses.criteria import H1_LEVEL, PRIMARY_LEVEL

    assert interval_labels.PRIMARY_LEVEL == PRIMARY_LEVEL == 1.0 - 0.05 / 3.0
    assert interval_labels.SECONDARY_LEVEL == H1_LEVEL == 0.95
    source = (ROOT / "lpcstudy" / "validation" / "convergence.py").read_text()
    assert (
        f"({interval_labels.V4_RESAMPLES}, m_draws)" in source
        and "(200, m_draws)" in source
    )


def test_level_text_is_exact() -> None:
    """Make sure that ``level_text`` prints 1 - 0.05/3 as 98.33%.

    Other levels print as a percent. The value is 100 * 0.98333..., rounded
    to 2 decimals.
    """
    assert interval_labels.level_text(1.0 - 0.05 / 3.0) == "1 − 0.05/3 (98.33%)"
    assert interval_labels.level_text(0.95) == "95%"
    assert interval_labels.level_text(0.9) == "90%"


def test_every_label_has_the_four_elements_and_reads_its_config() -> None:
    """Make sure that each label has the four elements and reads its config.

    The elements are procedure, level, dependence and multiplicity.
    Reference: the wording of v3, section 7. The test changes the
    configuration to block length 7 and B = 123 resamples. These numbers
    must be in the labels of the bootstrap rows, and the preset values 5 and
    2000 must not be. Thus the label reads ``config``, not literals. Primary
    rows say 98.33% and Bonferroni, and the others say 95%. H3a and the gain
    bound have their own wording.
    """
    config = dataclasses.replace(
        SMOKE, bootstrap_block=7, bootstrap_resamples=123
    )
    for row in HYPOTHESIS_TABLE:
        level = 0.9833333333333333 if row.role == "primary" else 0.95
        label = interval_labels.interval_label(row, level, config)
        positions = [label.index(tag) for tag in TAGS]
        assert positions == sorted(positions), row.key
        if row.key in ("gain_bound", "H3a"):
            assert "blocks of" not in label
            continue
        assert "blocks of 7" in label and "B = 123" in label, row.key
        assert "blocks of 5" not in label and "2000" not in label, row.key
        if row.role == "primary":
            assert "98.33%" in label and "Bonferroni" in label, row.key
            # The label of each primary says that the iterative error is
            # unverified. See DEC-0024 (budget design) in
            # docs/agent/records/decisions.md.
            assert label.endswith(
                "iterative error: the fixed 15-iteration Levenberg–Marquardt "
                "error of the PLP estimator is not estimated and is unverified "
                "(DEC-0024)"
            ), row.key
        else:
            assert "level: 95%" in label and "Bonferroni" not in label, row.key
            assert "iterative error" not in label, row.key
    rows = {r.key: r for r in HYPOTHESIS_TABLE}
    assert "over construction states" in interval_labels.interval_label(
        rows["H3b"], 0.95, config
    )
    h2a = interval_labels.interval_label(rows["H2a"], 0.9833333333333333, config)
    # The bootstrap resamples all test states. It evaluates the eligibility
    # of part (i) and the domain of part (ii) again in each resample. It
    # does not resample only the eligible states. See DEC-0008 A4
    # (definitions) in docs/agent/records/decisions.md.
    assert (
        "all of them, not only the eligible ones" in h2a
        and "re-evaluated inside each" in h2a
    )
    assert (
        "consecutive eligible" not in h2a
        and "small-error) test states" not in h2a
    )
    h3b = interval_labels.interval_label(rows["H3b"], 0.95, config)
    # The coverage of these intervals is not measured (DEC-0008 A4
    # (definitions), and the docstring of h3b in h3.py).
    assert "coverage not measured" in h3b and "not guaranteed to cover" in h3b
    assert all(
        "coverage not measured" not in interval_labels.interval_label(r, 0.95, config)
        for r in HYPOTHESIS_TABLE
        if r.key != "H3b"
    )
    h3a = interval_labels.interval_label(rows["H3a"], 0.95, config)
    assert "Holm" in h3a and "p-values with no interval" in h3a


def test_markdown_labels_every_interval_table_before_the_next_heading(
    tmp_path: Path,
) -> None:
    """Make sure that each interval table has a four-element label line.

    A table with a numeric ``[x, y]`` must have the label line after it. The
    test finds the tables in the generated RESULTS.md by their text, after
    the provenance header. The verdict table gets one label line for each
    row, and the validation table gets the V4 line. No table is excluded by
    name.
    """
    lines = markdown(tmp_path)
    first = next(i for i, ln in enumerate(lines) if ln.startswith("## "))
    tables, i = [], first
    while i < len(lines):
        if lines[i].startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            tables.append((i, j))
            i = j
        else:
            i += 1
    labeled = 0
    for start, end in tables:
        if not any(NUMERIC_INTERVAL.search(ln) for ln in lines[start:end]):
            continue
        nxt = next(
            (k for k in range(end, len(lines)) if lines[k].startswith("#")),
            len(lines),
        )
        found = [ln for ln in lines[end:nxt] if all(tag in ln for tag in TAGS)]
        assert found, lines[start]
        labeled += 1
    # The verdict table, the declaration table (its criteria name bands
    # such as [0.8, 1.2]) and the validation table.
    assert labeled == 3
    verdict_lines = [
        ln for ln in lines if ln.startswith("- ") and "— procedure:" in ln
    ]
    assert [ln.split(" ")[1] for ln in verdict_lines] == [
        r.v3_id for r in HYPOTHESIS_TABLE
    ]
    assert any(
        ln.startswith("- (reported) — procedure: none, a fraction")
        for ln in lines
    )
    v4 = [ln for ln in lines if ln.startswith("V4 half-width — procedure:")]
    assert (
        len(v4) == 1
        and "ordinary percentile bootstrap" in v4[0]
        and "200 resamples" in v4[0]
    )
    assert all(tag in v4[0] for tag in TAGS)


def test_a_row_without_a_result_has_no_label_line(tmp_path: Path) -> None:
    """Make sure that a table row with no result has no label line."""
    results, config = fake_results("DEV-0")
    results["systems"] = {"lorenz63": fake_system(config, skip=("H2d",))}
    results["verdicts"] = verdicts(results, config)
    write_markdown(results, config, tmp_path / "RESULTS.md")
    ids = [
        ln.split(" ")[1]
        for ln in (tmp_path / "RESULTS.md").read_text().splitlines()
        if ln.startswith("- ") and "— procedure:" in ln
    ]
    assert ids == [r.v3_id for r in HYPOTHESIS_TABLE if r.key != "H2d"]


def test_label_level_equals_the_stored_level_and_a_mismatch_raises(
    tmp_path: Path,
) -> None:
    """Make sure that the label shows the stored level, and a mismatch raises.

    A stored level that differs from the level of the role is a defect.
    Reference: hand values. H3c and H2b(ii) are primary: a stored
    1 - 0.05/3 gives "98.33%". H1a is secondary: a stored 0.95 gives "95%".
    A primary row that stores 0.95, or a secondary row that stores the
    primary level, is a defect. Then ``ValueError`` names the key, and no
    label changes.
    """

    def store(system: dict) -> None:
        """Store the role levels in the system results."""
        system["H3b"]["D"]["level"] = 0.95
        system["H2e"]["by_noise"]["0.01"]["level"] = 0.95
        system["H2e"]["by_noise"]["0.02"]["level"] = 0.95
        system["H3c"]["level"] = 1.0 - 0.05 / 3.0
        system["H2b"]["library_change"]["level"] = 1.0 - 0.05 / 3.0
        system["H1a"]["level"] = 0.95

    lines = markdown(tmp_path, mutate=store)
    by_id = {
        ln.split(" ")[1]: ln
        for ln in lines
        if ln.startswith("- ") and "— procedure:" in ln
    }
    assert "level: 1 − 0.05/3 (98.33%);" in by_id["H3c"]
    assert "level: 1 − 0.05/3 (98.33%);" in by_id["H2b"]
    assert "level: 95%;" in by_id["H1a"]
    assert "level: 95%;" in by_id["H3b"] and "level: 95%;" in by_id["H2e"]
    for key, wrong, path in (
        ("H3c", 0.95, ("level",)),
        ("H1a", 1.0 - 0.05 / 3.0, ("level",)),
        ("H2b", 0.95, ("library_change", "level")),
        ("H3b", 1.0 - 0.05 / 3.0, ("D", "level")),
        ("H3b", 0.9, ("weight_lambda", "level")),
        ("H2e", 1.0 - 0.05 / 3.0, ("by_noise", "0.01", "level")),
        ("H2e", 0.9, ("by_noise", "0.02", "level")),
    ):
        results, config = fake_results("DEV-0")
        system = fake_system(config)
        node = system[key]
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = wrong
        results["systems"] = {"lorenz63": system}
        results["verdicts"] = verdicts(results, config)
        with pytest.raises(
            ValueError, match=f"result {key} .*defect, not relabeled"
        ):
            write_markdown(results, config, tmp_path / "bad.md")


def test_results_without_stored_levels_use_the_role_level() -> None:
    """Make sure that old results with no stored level get the role level."""
    results, config = fake_results("DEV-0")
    system = fake_system(config)
    results["systems"] = {"lorenz63": system}
    row = next(r for r in HYPOTHESIS_TABLE if r.key == "H3c")
    assert interval_labels.stored_levels(row, system["H3c"]) == []
    assert interval_labels.row_level(row, results, ["lorenz63"]) == 1.0 - 0.05 / 3.0
    assert interval_labels.row_level(HYPOTHESIS_TABLE[0], results, ["lorenz63"]) == 0.95


@pytest.fixture
def saved_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, matplotlib.figure.Figure]:
    """Capture each figure at ``savefig`` time by file name.

    Nothing is written or closed.
    """
    saved: dict[str, matplotlib.figure.Figure] = {}

    def stub(
        self: matplotlib.figure.Figure, fname, **kwargs
    ) -> None:  # noqa: ANN001
        """Keep the figure under its file name and do not write it."""
        saved[Path(fname).name] = self

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", stub)
    monkeypatch.setattr(figures.plt, "close", lambda fig=None: None)
    return saved


def test_every_figure_file_has_one_caption_in_the_markdown_and_the_png(
    tmp_path: Path, saved_texts: dict
) -> None:
    """Make sure that each figure has one caption, in RESULTS.md and the PNG.

    Reference: the file list of ``make_figures``, with the four names typed
    here. The PNG text, with the line breaks removed, is the caption. The
    ``## Figures`` section has the same caption for the same file. No
    current figure draws an interval, so each caption says "no interval" or
    "not a confidence interval".
    """
    try:
        results, config = fake_results("DEV-0")
        results["systems"] = {"lorenz63": fake_system(config)}
        written = make_figures(results, config, tmp_path)
        (tmp_path / "md").mkdir()
        lines = markdown(tmp_path / "md")
    finally:
        plt.close("all")
    names = [
        "separation_weight_vs_horizon.png",
        "kaplan_meier_by_rule.png",
        "regret_vs_regimes.png",
        "knob_response_library.png",
    ]
    assert [p.name for p in written] == names == list(report_captions.FIGURE_CAPTIONS)
    start = lines.index("## Figures")
    section = lines[
        start : next(
            k for k in range(start + 1, len(lines)) if lines[k].startswith("#")
        )
    ]
    for name in names:
        caption = report_captions.figure_caption(name, config)
        texts = [t.get_text() for t in saved_texts[name].texts]
        assert [" ".join(t.split()) for t in texts] == [caption]
        assert f"- `{name}`: {caption}" in section
        assert (
            "no interval" in caption.lower()
            or "not a confidence interval" in caption
        )
    assert sum(ln.startswith("- `") for ln in section) == 4


def test_caption_does_not_overlap_the_axes(
    tmp_path: Path, saved_texts: dict
) -> None:
    """Make sure that the caption is below each axis in a larger figure.

    Reference: the matplotlib extents (``Text.get_window_extent`` and
    ``Axes.get_tightbbox``) on the figure of the knob-response plot, with a
    renderer from the Agg canvas. The check is an exact comparison of two
    pixel coordinates.
    """
    try:
        results, config = fake_results("DEV-0")
        results["systems"] = {"lorenz63": fake_system(config)}
        make_figures(results, config, tmp_path)
        for name in report_captions.FIGURE_CAPTIONS:
            fig = saved_texts[name]
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            caption_top = fig.texts[0].get_window_extent(renderer).y1
            axes_bottom = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes)
            assert caption_top <= axes_bottom + 1e-6, name
            assert (
                fig.get_size_inches()[1] > 3.4
            ), name  # grew beyond the original 3.4 in
    finally:
        plt.close("all")


def test_an_interval_caption_states_level_and_procedure() -> None:
    """Make sure that an interval caption states the level and procedure.

    The caption has ``interval_level``. No current figure draws an interval,
    so the test uses a synthetic entry. At the primary level and the smoke
    preset (block length 5, B = 50), it reads "moving-block bootstrap,
    blocks of 5" and "98.33%". A file with no caption raises ``KeyError``,
    because each figure has a caption.
    """
    captions = {
        "x.png": report_captions.FigureCaption("Medians with bands.", 1.0 - 0.05 / 3.0)
    }
    text = report_captions.figure_caption("x.png", SMOKE, captions)
    assert text == (
        "Medians with bands. Intervals: moving-block bootstrap, blocks of 5 "
        "consecutive test states in time order, B = 50, level 1 − 0.05/3 "
        "(98.33%)."
    )
    with pytest.raises(KeyError):
        report_captions.figure_caption("missing.png", SMOKE, captions)


def proposal_ids() -> list[str]:
    """Return the hypothesis IDs of v3, section 2, then the gain bound.

    The IDs come from the three tables, in order. Reference: the v3 file,
    parsed by a regular expression on the table rows (``| H1a |``,
    ``| **H2a** |``, ``| Q-N (estimate) |``). The gain bound is the sentence
    after the RQ3 table ("The hybrid's horizon gain over the better
    forecaster is reported against the P1 bound"). The decision log maps it
    to the ID ``(reported)``.
    """
    text = PROPOSAL.read_text(encoding="utf-8")
    section = text[
        text.index("## 2. Research questions") : text.index(
            "## 3. Mathematical"
        )
    ]
    ids = re.findall(
        r"^\| (?:\*\*)?(H\d[a-e]|Q-N)(?:\*\*)?(?: \(estimate\))? \|",
        section,
        re.M,
    )
    assert "reported against the P1 bound" in section
    return ids[:10] + ["(reported)"] + ids[10:]


def test_declaration_table_has_a_complete_row_per_table_row() -> None:
    """Make sure that the declaration section has 14 complete rows.

    No cell is empty, and the criterion is word for word. Reference: the IDs
    parsed from v3, section 2 (13 hypotheses and the estimate, plus the
    reported gain bound: 14), and ``HYPOTHESIS_TABLE`` for the criterion
    text. The heading and the seven columns come from the plan. The closing
    label has the four elements.
    """
    lines = quantities.qoi_declaration_lines(SMOKE)
    assert lines[0] == "## Quantities of interest (NVVUQ.3)"
    header = next(i for i, ln in enumerate(lines) if ln.startswith("| ID |"))
    rows = [ln for ln in lines[header + 2 :] if ln.startswith("|")]
    assert lines[header + 1] == "|" + "---|" * 7
    assert [c.strip() for c in lines[header].strip("|").split(" | ")] == [
        "ID",
        "Definition",
        "Units and conventions",
        "Criterion",
        "Decision-relevant error",
        "Decision informed",
        "Confirmatory or exploratory",
    ]
    assert len(rows) == len(HYPOTHESIS_TABLE) == 14
    cells = [ln[2:-2].split(" | ") for ln in rows]
    assert all(len(row) == 7 and all(c.strip() for c in row) for row in cells)
    assert [row[0] for row in cells] == proposal_ids()
    assert [row[3] for row in cells] == [
        h.criterion.replace("|", "\\|") for h in HYPOTHESIS_TABLE
    ]
    assert all(tag in lines[-1] for tag in TAGS) and "B = 50" in lines[-1]
    assert "blocks of 5" in lines[-1] and "98.33%" in lines[-1]


def test_a_table_row_without_a_declaration_raises() -> None:
    """Make sure that a missing declaration raises ``KeyError``.

    Thus no QoI is undeclared.
    """
    declared = dict(identifiers.QOI_DECLARATIONS)
    del declared["H3c"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(quantities, "QOI_DECLARATIONS", declared)
        with pytest.raises(KeyError, match="H3c"):
            quantities.qoi_declaration_lines(SMOKE)


def test_markdown_has_the_declaration_section_between_labels_and_allocation(
    tmp_path: Path,
) -> None:
    """Make sure that the declarations come after labels and before allocation.

    RESULTS.md has the section once, after the verdict labels and before the
    allocation rules.
    """
    lines = markdown(tmp_path)
    heads = [ln for ln in lines if ln.startswith("## ")]
    assert heads.count("## Quantities of interest (NVVUQ.3)") == 1
    i = heads.index("## Quantities of interest (NVVUQ.3)")
    assert heads[i - 1] == "## Hypothesis verdicts"
    assert heads[i + 1] == "## Allocation rules at the core cell (test split)"


def test_declaration_texts_state_the_statistics_of_the_decision_log() -> None:
    """Make sure that the H2a, H3a, H3b and H3c declarations match the log.

    They say what DEC-0008 A3 (verdict guards) and A4 (definitions) in
    docs/agent/records/decisions.md, and v3, section 7, say. Reference:
    phrases typed from A4(a), A4(a2) and A4(b) for H2a, and from A3. A3 says
    that H3a cannot fail, and that the lower bound of D decides H3b, with
    the stability index reported. The v3 sentence "H3c holds while excess
    error is flat in K. This is the P3 floor." is read from the v3 file.
    Exact substring checks.
    """
    declared = identifiers.QOI_DECLARATIONS
    h2a = declared["H2a"]
    assert (
        "indicator 1{w* = 0}" in h2a["definition"]
        and "1{w* = 1}" in h2a["definition"]
    )
    assert (
        "quadratic controls" in h2a["definition"]
        and "initial segment" in h2a["definition"]
    )
    assert (
        "at most 0.5" in h2a["definition"]
        and "below 0.5" not in h2a["definition"]
    )
    assert "the edge is the bound 0.1" in h2a["decision_error"]
    assert "cannot fail" in declared["H3a"]["decision_error"]
    h3b = declared["H3b"]
    assert "lower bound of D" in h3b["decision_error"]
    assert (
        "reported, not decided" in h3b["decision_error"]
        and "reported only" in h3b["definition"]
    )
    text = PROPOSAL.read_text(encoding="utf-8")
    assert (
        "H3c holds while excess error is flat in K" in text
        and "This is the P3 floor" in text
    )
    assert (
        'reads "H3c holds while excess error is flat in K" as "the P3 floor"'
        in declared["H3c"]["decision_error"]
    )
    assert "not as a failure" not in declared["H3c"]["decision_error"]


# Tests of the budget tables.

NOTE_WU0006 = (
    ROOT / "docs" / "archive" / "notes" / "2026-10-11-math-wu0006.md"
)
NOTE_WU0008_M7B = (
    ROOT
    / "docs"
    / "archive"
    / "notes"
    / "2026-10-11-math-wu0008-scripts"
    / "m7b.log"
)
WU0006_UNIT = (
    ROOT / "docs" / "archive" / "records" / "work" / "WU-0006-simstudies.md"
)
SOURCES = [name for name, _ in uncertainty_budget.ROW_NAMES]
PART_LABEL = re.compile(r"(?:^|; )(zero|interior|one|all): ")


def full_system(config=SMOKE) -> dict:  # noqa: ANN001
    """Return ``fake_system`` plus the budget keys and the V4 M values.

    The added keys are ``ci_mc_se``, the used M of V4 and its larger M.
    """
    system = fake_system(config)
    system["H2a"]["ci_mc_se"] = [0.001, 0.002]
    system["H2a"]["range_n_failed_resamples"] = 0
    for part in system["H2a"]["part_ii"].values():
        part["ci_mc_se"] = [0.003, 0.004]
        part["n_failed_resamples"] = 0
    system["H2b"]["noise"].update(
        ci=[0.1, 0.3],
        ci_mc_se=[0.002, 0.002],
        n_failed_resamples=0,
        n_states=300,
    )
    system["H2b"]["library_change"].update(
        ci_mc_se=[0.001, 0.002], n_states=300, n_failed_resamples=0
    )
    system["H3c"]["ci_mc_se"] = [0.0005, 0.0006]
    system["H3c"]["n_failed_resamples"] = 0
    system["H1d"]["rows"]["analog_seed"]["spearman"] = 0.8
    convergence = system["validation"]["convergence"]
    convergence["used_M"] = config.n_oracle_draws
    convergence[str(config.n_oracle_draws)]["mean_abs_dev_from_max"] = 0.02
    convergence[str(4 * config.n_oracle_draws)] = {
        "median_half_width": 0.005,
        "mean_abs_dev_from_max": 0.0,
    }
    return system


def budget_results(
    *systems: dict, names=("lorenz63", "rossler", "chua")
) -> tuple[dict, list]:
    """Return results with the given systems and the matching system list.

    The systems are in ``names`` order.
    """
    results, _ = fake_results("DEV-0")
    results["systems"] = dict(zip(names, systems))
    return results, list(results["systems"])


def tables_of(lines: list[str]) -> dict[str, list[list[str]]]:
    """Map each heading to the cells of its table rows.

    The header and separator rows are dropped.
    """
    out: dict[str, list[list[str]]] = {}
    heading = ""
    for ln in lines:
        if ln.startswith("### "):
            heading = ln[4:]
            out[heading] = []
        elif ln.startswith("| ") and not ln.startswith("| Source") and heading:
            out[heading].append(ln[2:-2].split(" | "))
    return out


def part_values(cell: str) -> list[str]:
    """Return the values of a size or flag cell.

    There is one value per part when the cell is labeled by part.
    """
    marks = list(PART_LABEL.finditer(cell))
    if not marks:
        return [cell]
    return [
        cell[
            m.end() : (
                marks[i + 1].start() if i + 1 < len(marks) else len(cell)
            )
        ]
        for i, m in enumerate(marks)
    ]


def test_every_table_has_nine_rows_and_no_empty_cell() -> None:
    """Make sure that there are five tables of nine rows with no empty cell.

    The rows follow the order of the skill. Each size is a number or "not
    estimated: why". Reference: the ``uq-budget`` skill (eight rows) and
    DEC-0021 (defaults for the planner questions) item O2 for the ninth row,
    in docs/agent/records/decisions.md. The rows are typed in ``ROW_NAMES``
    order. The results are ``fake_system`` with the full keys. A size cell,
    or each part of a part-labeled cell, starts with a digit (a number,
    ``0 (...)``, ``0: ...``), or with "not estimated: " and a reason. No
    cell is blank. Exact.
    """
    results, systems = budget_results(full_system(), full_system())
    lines = uncertainty_budget.budget_lines(results, systems, SMOKE)
    tables = tables_of(lines)
    assert list(tables) == list(uncertainty_budget.QOI_TITLES.values())
    skill_rows = [
        "Oracle Monte Carlo (M draws per state)",
        "Sampling of test states",
        "Bootstrap Monte Carlo error",
        "Discretization (RK4)",
        "Iterative (Levenberg–Marquardt)",
        "Round-off",
        "Proxy error (deployable against oracle)",
        "Model form: exact model, three systems, scalar observable",
        "Interval procedure (coverage of the block-5 percentile interval)",
    ]
    for title, rows in tables.items():
        assert [r[0] for r in rows] == skill_rows, title
        for cells in rows:
            assert len(cells) == 3 + 2 + 2, (title, cells[0])  # two systems
            assert all(c.strip() for c in cells), (title, cells[0])
            for cell in cells[3:5]:
                for value in part_values(cell):
                    assert re.match(r"\d", value) or (
                        value.startswith("not estimated: ")
                        and value[15:].strip()
                    ), (title, cells[0], value)
    assert [ln for ln in lines if ln.startswith("### ")] == [
        f"### {t}" for t in uncertainty_budget.QOI_TITLES.values()
    ]


def test_old_schema_or_missing_result_gives_not_estimated_cells() -> None:
    """Make sure that old or incomplete results still give the nine rows.

    The results have no ``ci_mc_se``, LM keys or used M of V4, or a system
    has no H3c. The tables have the same nine rows, nothing raises, and the
    affected cells read "not estimated: why". The old system is
    ``fake_system`` before the budget existed (no ``ci_mc_se``, no
    ``used_M``). The second system has no H3c result and no V4. Exact string
    checks.
    """
    old = fake_system(SMOKE)
    short = full_system()
    del short["H3c"], short["validation"]
    results, systems = budget_results(old, short, names=("lorenz63", "rossler"))
    tables = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))
    assert all(len(rows) == 9 for rows in tables.values())
    h3c = tables[uncertainty_budget.QOI_TITLES["H3c"]]
    assert all(r[4].startswith("not estimated: no H3c result") for r in h3c)
    bootstrap = tables[uncertainty_budget.QOI_TITLES["H2b(ii)"]][2]
    assert bootstrap[3].startswith(
        "not estimated: no ci_mc_se in these results"
    )
    assert (
        bootstrap[4] == "0.002 (lower 0.001, upper 0.002)"
    )  # the second system has the keys
    assert tables[uncertainty_budget.QOI_TITLES["H2a(i)"]][4][3] == uncertainty_budget.LM_ABSENT
    # The old fake V4 has convergence entries but no used_M. This gives a
    # separate reason.
    assert tables[uncertainty_budget.QOI_TITLES["H2a(i)"]][0][3].endswith(
        "F1 not computable: V4 present but used_M missing"
    )
    discretization = tables[uncertainty_budget.QOI_TITLES["H2a(i)"]][3][4]
    assert (
        discretization.startswith("0 (LPC.NV.1")
        and "V6 not in these results" in discretization
    )


def test_the_ten_percent_flag_is_strict() -> None:
    """Make sure that the 10% flag uses a strict inequality.

    Sizes 0.09, 0.10 and 0.11 of a half-width 1 read yes, no and no. The
    rule is the strict "<" of budget design item M9 (the 10% rule). In
    float64, 0.1 * 1.0 == 0.1 exactly, so a size of 0.1 is not below it. An
    unbounded half-width and a missing size are "not estimated". Exact.
    """
    assert [uncertainty_budget.below_tenth(s, 1.0) for s in (0.09, 0.10, 0.11)] == [
        "yes",
        "no",
        "no",
    ]
    assert uncertainty_budget.below_tenth(0.0, 1.0) == "yes"
    assert (
        uncertainty_budget.below_tenth(0.5, float("inf"))
        == "not estimated: interval unbounded"
    )
    assert uncertainty_budget.below_tenth(0.5, None) == "not estimated: interval unbounded"
    assert uncertainty_budget.below_tenth(None, 1.0) == "not estimated"


def test_coverage_constants_equal_the_wu0006_documents() -> None:
    """Make sure that each coverage constant equals its source document.

    This covers each run-2 count, reference rate and standard error (SE).
    The references are parsed from files that share nothing with the module:

    * the Log table of ``WU-0006-simstudies.md``, with rows like
      "| C1, 0 | 945 (918-969) | 983 (963-994) | ...". Its third column is
      the count out of 1000 at level 1 - 0.05/3.
    * the reference table of the mathematics note of the simulation study,
      with rows like "| C8 | 300 | 0.3 | 0 | 0.9444 (0.0011) | ... |
      0.9806 (0.0007) | ...", for the rate and SE at 98.3%.
    * ``m7b.log`` for the C4h rows.

    The check is exact, because the documents hold the same four-digit
    decimals. The n_states of each case equals the n of the note.
    """
    counts = {}
    for ln in WU0006_UNIT.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| (C\d), (0|0\.3) \| \**(\d+)\**.*? \| \**(\d+)\**", ln)
        if m:
            counts[(m.group(1), float(m.group(2)))] = int(m.group(4))
    reference = {}
    for ln in NOTE_WU0006.read_text(encoding="utf-8").splitlines():
        m = re.match(
            r"\| (C\d) \| (\d+) \| [<=\d.]+ \| (0|0\.3) \| [\d.]+ \([\d.]+\) "
            r"\| [\d.]+ "
            r"\| \[[\d, ]+\] \| ([\d.]+) \(([\d.]+)\) \|",
            ln,
        )
        if m:
            reference[(m.group(1), float(m.group(3)))] = (
                float(m.group(4)),
                float(m.group(5)),
                int(m.group(2)),
            )
    log = {}
    for ln in NOTE_WU0008_M7B.read_text(encoding="utf-8").splitlines():
        m = re.match(r"C4h s(1\.5|2) phi0\s+p_ref ([\d.]+) \(([\d.]+)\)", ln)
        if m:
            log[("C4h" + m.group(1), 0.0)] = (
                float(m.group(2)),
                float(m.group(3)),
            )
    c4h = re.search(
        r"C4h sigma 1\.5: \d+ / (\d+).*?sigma 2: \d+ / (\d+)",
        WU0006_UNIT.read_text(encoding="utf-8"),
    )
    assert len(counts) >= 16 and len(reference) == 18 and len(log) == 2 and c4h
    for key, case in coverage.COVERAGE_WU0006.items():
        if key[0].startswith("C4h"):
            assert (case.rate, case.rate_se) == log[key], key
            assert case.count == int(
                c4h.group(1 if key[0] == "C4h1.5" else 2)
            ), key
            continue
        assert case.count == counts[key], key
        assert (case.rate, case.rate_se, case.n_states) == reference[key], key


def test_oracle_row_formulas_equal_the_hand_expressions() -> None:
    """Make sure that the oracle formulas F1 and F2 equal hand expressions.

    F1 and F2 are the oracle Monte Carlo conversions of budget design item
    M3. Reference: F1 = (3/sqrt(pi)) h / z_0.975, with z_0.975 from
    ``scipy.stats.norm.ppf``. This quantile code is different from
    ``statistics.NormalDist`` of the module. F2 = z_L sqrt(2) s / sqrt(n),
    with s = a / (sqrt(2/pi) sqrt(1 - M/M_max)) and z_L = ppf((1 + level)/2).
    The hand values are h = 0.02, a = 0.03, M = 200, M_max = 800, n = 300
    and level 1 - 0.05/3.

    Tolerance: each formula is one expression of about ten operations, plus
    two quantile values that agree to a few units in the last place (ulp).
    Thus 1e-15 relative, fixed by the plan, is a few ulp of round-off.
    """
    from scipy.stats import norm

    level = 1.0 - 0.05 / 3.0
    f1 = 3.0 / math.sqrt(math.pi) * 0.02 / norm.ppf(0.975)
    assert uncertainty_budget.oracle_range_bound(0.02) == pytest.approx(f1, rel=1e-15)
    s_mean = 0.03 / (math.sqrt(2.0 / math.pi) * math.sqrt(1.0 - 200 / 800))
    f2 = (
        norm.ppf((1.0 + level) / 2.0) * math.sqrt(2.0) * s_mean / math.sqrt(300)
    )
    assert uncertainty_budget.oracle_change_share(
        0.03, 200, 800, 300, level
    ) == pytest.approx(f2, rel=1e-15)
    assert uncertainty_budget.oracle_range_bound(0.02, horizons=2) == pytest.approx(
        2.0 / math.sqrt(math.pi) * 0.02 / norm.ppf(0.975), rel=1e-15
    )
    with pytest.raises(ValueError):
        uncertainty_budget.oracle_change_share(0.03, 800, 800, 300, level)
    with pytest.raises(ValueError):
        uncertainty_budget.oracle_range_bound(0.02, horizons=4)


def test_oracle_cell_shows_f1_and_f2_with_three_digits() -> None:
    """Make sure that the oracle row prints F1 and F2 to 3 significant digits.

    F1 belongs to H2a(i) and F2 to H2b(ii). Both come from the stored V4.
    Reference: the functions that
    ``test_oracle_row_formulas_equal_the_hand_expressions`` checks,
    formatted with ``f"{x:.3g}"``. V4 of the full fake system has half-width
    0.01 and mean deviation 0.02 at M = 30, with larger M = 120. H2b(ii) has
    n = 300.
    """
    results, systems = budget_results(full_system(), names=("lorenz63",))
    tables = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))
    level = 1.0 - 0.05 / 3.0
    f1 = uncertainty_budget.oracle_range_bound(0.01)
    f2 = uncertainty_budget.oracle_change_share(0.02, 30, 120, 300, level)
    assert f"F1 = {f1:.3g}" in tables[uncertainty_budget.QOI_TITLES["H2a(i)"]][0][3]
    assert f"F2 = {f2:.3g}" in tables[uncertainty_budget.QOI_TITLES["H2b(ii)"]][0][3]
    assert tables[uncertainty_budget.QOI_TITLES["H2b(ii)"]][0][5] == "not estimated"


def test_coverage_shortfall_matches_the_applied_mathematician_table() -> None:
    """Make sure that the coverage shortfall f reproduces the M7 table.

    The formula is f = z_nom/z_obs - 1, and f = 10% at p = 0.9705.
    Reference: the table of budget design item M7 (interval-procedure row)
    in ``WU-0008-report-budget.md``. C8 at phi 0.3, with reference rate
    0.9682 (SE 0.0009), gives f = +0.115 +- 0.006. C3 at phi 0 gives
    +0.023 +- 0.009. The test also checks the statement "f = 10% <=>
    p = 0.9705". The flag of the whole table (M7 'Flag') is H2a(i) yes,
    H2a(ii) interior yes, H2b no, H3c no.

    Tolerance: the table rounds its inputs to four digits and its results to
    three, so abs 2e-3 on f and 1e-3 on its SE. For the 10% statement, the
    rate has four digits and df/dp is about 7, so abs 2e-3 on f.
    """
    level = 1.0 - 0.05 / 3.0
    f, se = coverage.coverage_shortfall(0.9682, 0.0009, level)
    assert f == pytest.approx(0.115, abs=2e-3) and se == pytest.approx(
        0.006, abs=1e-3
    )
    f, se = coverage.coverage_shortfall(0.9807, 0.0010, level)
    assert f == pytest.approx(0.023, abs=2e-3) and se == pytest.approx(
        0.009, abs=1e-3
    )
    assert coverage.coverage_shortfall(0.9705, 0.001, level)[0] == pytest.approx(
        0.10, abs=2e-3
    )
    assert (
        coverage.coverage_shortfall(0.99, 0.001, level)[0] < 0.0
    )  # above nominal: no shortfall
    flags = {
        q: coverage.coverage_f(q, label, level)
        for q, label in (
            ("H2a(i)", ""),
            ("H2a(ii)", "interior"),
            ("H2b(i)", ""),
            ("H2b(ii)", ""),
            ("H3c", ""),
        )
    }
    assert [f < 0.1 for f in flags.values()] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert coverage.coverage_f("H2a(ii)", "zero", level) is None


def test_table_cells_for_each_numerical_row() -> None:
    """Make sure that the numerical rows and their flags equal hand values.

    The rows are bootstrap error, round-off, discretization and coverage.
    Reference: the full fake system. The H3c interval is [0.99, 1.04]
    (half-width 0.025), and ``ci_mc_se`` is [0.0005, 0.0006]. Round-off is
    1e-4 * max(|0.99|, |1.04|) = 1.04e-4. The bootstrap size is the larger
    endpoint, 0.0006, against 10% of 0.025 = 0.0025: yes. Round-off
    1.04e-4 < 0.0025: yes. The coverage size is f_max * 0.025, with
    f_max = 0.1235 (C4h sigma 2, item M7, from the scipy quantiles in the
    test): 0.0031 > 0.0025: no. V6 of the fake system, 1e-5, is printed with
    the zero discretization size. Exact strings, 3 significant digits.
    """
    results, systems = budget_results(full_system(), names=("lorenz63",))
    rows = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))[
        uncertainty_budget.QOI_TITLES["H3c"]
    ]
    assert rows[1][3] == "0.025" and rows[1][5] == "—"
    assert (
        rows[2][3] == "0.0006 (lower 0.0005, upper 0.0006)"
        and rows[2][5] == "yes"
    )
    assert (
        rows[3][3].startswith(
            "0 (LPC.NV.1: truth and model share the discrete map); V6 = 1e-05 "
            "σ_x"
        )
        and rows[3][5] == "yes"
    )
    assert rows[5][3] == "0.000104" and rows[5][5] == "yes"
    from scipy.stats import norm

    level = (
        1.0 - 0.05 / 3.0
    )  # f of C4h sigma 2 (reference rate 0.9669) from the scipy quantiles
    f_c4h2 = (
        norm.ppf((1.0 + level) / 2.0) / norm.ppf((1.0 + 0.9669) / 2.0) - 1.0
    )
    assert rows[8][3] == f"{f_c4h2 * 0.025:.3g}" and rows[8][5] == "no"
    assert (
        rows[7][3].startswith("not estimated: v3 section 8")
        and rows[7][5] == "—"
    )
    assert rows[6][3].startswith(
        "not estimated: the QoI compares two deployable rules"
    )
    assert "H1d Spearman" in rows[6][3] and "analog seed 0.8" in rows[6][3]


def test_failed_resamples_tie_and_unbounded_interval_cells() -> None:
    """Make sure that a missing error, a tie and an infinite bound read right.

    A missing endpoint error gets the reason of budget design item M2
    (endpoint Monte Carlo error). A tie reads 0. An unbounded interval says
    so. Hand cases at B = 50 (smoke) and level 1 - 0.05/3:

    * The window leaves (0, 1): "B = 50 too small for the binomial window".
    * An infinite bound: "bound infinite (A3)".
    * A finite interval with failures: "failed resamples (F = 3) within one
      binomial SE of the endpoint". B = 2000 with 13 failed resamples and a
      finite interval gives the same text.
    * A tie (``ci_mc_se`` [0, 0]): "0 (tie at the endpoint)", flag yes.
    * An interval [-inf, inf]: a half-width cell "not estimated: interval
      unbounded ...", flag "not estimated", and round-off and coverage cells
      "not estimated: interval unbounded".
    """
    level = 1.0 - 0.05 / 3.0
    assert (
        uncertainty_budget.mc_error_reason([0.0, 1.0], 0, 50, level)
        == "B = 50 too small for the binomial window"
    )
    assert (
        uncertainty_budget.mc_error_reason([-math.inf, 1.0], 20, 2000, level)
        == "bound infinite (A3)"
    )
    assert (
        uncertainty_budget.mc_error_reason([0.0, 1.0], 13, 2000, level)
        == "failed resamples (F = 13) within one binomial SE of the endpoint"
    )
    system = full_system()
    system["H3c"]["ci_mc_se"] = [None, None]
    system["H3c"]["ci"] = [0.9, 1.1]
    system["H3c"]["n_failed_resamples"] = 3
    system["H2b"]["library_change"]["ci_mc_se"] = [0.0, 0.0]
    system["H2a"]["range_ci"] = [-math.inf, math.inf]
    system["H2a"]["ci_mc_se"] = [None, None]
    results, systems = budget_results(system, names=("lorenz63",))
    tables = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))
    h3c = tables[uncertainty_budget.QOI_TITLES["H3c"]][2]
    assert h3c[3] == "not estimated: B = 50 too small for the binomial window"
    assert h3c[5] == "not estimated"
    tie = tables[uncertainty_budget.QOI_TITLES["H2b(ii)"]][2]
    assert tie[3] == "0 (tie at the endpoint)" and tie[5] == "yes"
    unbounded = tables[uncertainty_budget.QOI_TITLES["H2a(i)"]]
    assert unbounded[1][3].startswith("not estimated: interval unbounded")
    assert unbounded[2][3] == "not estimated: bound infinite (A3)"
    assert (
        unbounded[5][3] == "not estimated: interval unbounded"
        and unbounded[8][3] == "not estimated: interval unbounded"
    )
    assert unbounded[8][5] == "not estimated"


def test_h2a_ii_cells_are_labeled_by_part_zero_part_has_no_case() -> None:
    """Make sure that H2a(ii) shows each part and the zero part has no case.

    The coverage cell of the zero part reads "not estimated". Reference:
    budget design items M1 (rows per QoI) and M7 (interval-procedure row).
    The parts are zero and interior, and "one" when stored. Case C7 maps
    only to the interior part. Thus the zero part reads "not estimated: no
    WU-0006 case has a binary target". The interior part has a size and the
    flag "yes" (f_max 0.059 < 0.1). Exact.
    """
    system = full_system()
    system["H2a"]["part_ii"]["one"] = dict(system["H2a"]["part_ii"]["zero"])
    results, systems = budget_results(system, names=("lorenz63",))
    rows = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))[
        uncertainty_budget.QOI_TITLES["H2a(ii)"]
    ]
    assert [m.group(1) for m in PART_LABEL.finditer(rows[1][3])] == [
        "zero",
        "interior",
        "one",
    ]
    values = part_values(rows[8][3])
    assert values[0].startswith(
        "not estimated: no WU-0006 case has a binary target"
    )
    assert re.match(r"[\d.e-]+$", values[1])
    assert part_values(rows[8][5]) == ["not estimated", "yes", "not estimated"]


# A Levenberg-Marquardt (LM) diagnostics summary typed by hand:
# ``handling.cells[<id>].lm`` with one populated kind.
LM_BLOCK = {
    "by_kind": {
        "estimate": {
            "n_estimates": 5,
            "median_residual": 6.72e-4,
            "fraction_no_decrease": 0.25,
        },
        "refit": {"n_estimates": 0},
    }
}


def test_lm_row_is_not_estimated_with_and_without_the_summary() -> None:
    """Make sure that the LM row reads "not estimated" in both summary cases.

    Budget design item M4 (LM row) gives no conversion to the QoI scale.
    Reference: results dicts typed by hand. In the present case,
    ``handling.cells.<any id>.lm`` has a kind with ``n_estimates`` > 0. Cell
    IDs depend on the configuration, so the test uses two IDs. The cell says
    "not estimated: the residual bounds the error in the observation metric
    only". It points to the "Levenberg–Marquardt diagnostics" subsection of
    the report, and prints the iteration refinement "15 → 30" from the
    configuration. It prints no number of the summary (no 6.72e-4, no 0.25,
    no 2).

    In the absent case (no handling, no cells, a cell without ``lm``, or an
    ``lm`` whose parts all have n = 0), the absent text is printed. The flag
    is "not estimated" in each case. Exact.
    """
    present = full_system()
    present["handling"] = {
        "cells": {
            "lorenz63/rho=0.01/n=1000": {"counts": {}},
            "lorenz63/rho=0.01/n=10000": {"lm": LM_BLOCK},
        }
    }
    absent_cases = [
        full_system(),
        {**full_system(), "handling": {"cells": {}}},
        {**full_system(), "handling": {"cells": {"c": {"counts": {}}}}},
        {
            **full_system(),
            "handling": {
                "cells": {
                    "c": {"lm": {"by_kind": {"estimate": {"n_estimates": 0}}}}
                }
            },
        },
    ]
    results, systems = budget_results(
        present, *absent_cases, names=("a", "b", "c", "d", "e")
    )
    row = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))[
        uncertainty_budget.QOI_TITLES["H3c"]
    ][4]
    assert row[3] == (
        "not estimated: the residual bounds the error in the observation "
        "metric only (cond(JᵀJ) ≈ 1e7), so it does not convert to the QoI "
        "scale; needs a 15 → 30 iteration refinement of the QoI; the residual "
        "diagnostics are in the report's 'Levenberg–Marquardt diagnostics' "
        "subsection (a diagnostic, not an estimate of this error)"
    )
    assert all(v not in row[3] for v in ("6.72e-4", "0.25", "= 2"))
    assert row[4:8] == [uncertainty_budget.LM_ABSENT] * 4
    assert uncertainty_budget.LM_ABSENT == (
        "not estimated: no Levenberg–Marquardt summary (handling.cells[*].lm "
        "with estimates) in these results"
    )
    assert row[9] == "not estimated"
    assert uncertainty_budget.lm_summary_present(present) and not any(
        uncertainty_budget.lm_summary_present(s) for s in absent_cases
    )


def test_text_under_every_table() -> None:
    """Make sure that each table has its label, seed line and rule sentences.

    The sentences are the 10% rule and those of budget design item M1 (rows
    per QoI). The label has the four elements. The seed line reads
    "DEVELOPMENT (DEV-0)" from the provenance block. Only the H3c table has
    the extra sentence "Conditional on the fitted A4 and A5". The
    iterative-error statement is under all five tables. A results dict
    without provenance says that the seed is not recorded.
    """
    results, systems = budget_results(full_system(), names=("lorenz63",))
    text = "\n".join(uncertainty_budget.budget_lines(results, systems, SMOKE))
    assert text.count("Interval label — procedure:") == 5
    assert (
        text.count(
            "Seed: DEVELOPMENT (DEV-0); the interval-procedure row: reference "
            "rates from scratch seed 20261011 (m2_coverage.py), run-2 counts "
            "from seed 6006 "
            '(make_rng(6006, "wu0006", ...)); neither is a registered seed.'
        )
        == 5
    )
    assert (
        text.count(uncertainty_budget.WIDENING_SENTENCE)
        == 5
        == text.count(uncertainty_budget.CONDITIONAL_SENTENCE)
    )
    assert (
        text.count(uncertainty_budget.H3C_SENTENCE)
        == 1
        == text.count("Conditional on the fitted A4")
    )
    assert text.count(uncertainty_budget.ITERATIVE_SENTENCE) == 5
    del results["provenance"]
    assert "seed not recorded" in "\n".join(
        uncertainty_budget.budget_lines(results, systems, SMOKE)
    )
    assert all(
        tag in ln
        for ln in text.splitlines()
        if ln.startswith("Interval label — ")
        for tag in TAGS
    )


def test_lm_development_note_under_every_table() -> None:
    """Make sure that each table cites the DEV-0 doubling study once.

    The note is development evidence. It comes after the iterative-error
    sentence and gives the sqrt(n_full/n_pilot) projection factor of its QoI.
    References, typed by hand: the owner ruling in section 35 of the
    amendments note, the record of the doubling study (line 359: the full-n
    projection), and the table in section 3 of
    ``docs/study/lm_doubling_dev0_report_v3.md``. The LM-row flag of the
    report is "yes" (class N: the iterative change is below 10% of the
    sampling half-width) for 5 of the 18 parts, and "no" for 13. The note
    calls the 13 "not shown negligible": X (not negligible) 6 and U (not
    certified) 7. It must not say that the 13 are above 10%.

    For each QoI, the class N parts are H2a(i) 0 of 3, H2a(ii) 3 of 6,
    H2b(i) 0 of 3, H2b(ii) 2 of 3 and H3c 0 of 3 (sum 5). The factor is
    sqrt(1000/500) = 1.41 for H2a(i), H2a(ii) and H3c, and
    sqrt(1000/300) = 1.83 for H2b(i) and H2b(ii), to the 3 printed digits.
    The quoted sizes are compared with ``config.PILOT`` and ``config.FULL``
    (n_test, n_test_sweep), so a preset change cannot make the text out of
    date. Exact sentences and counts, no tolerance.
    """
    from lpcstudy.config import FULL, PILOT

    results, systems = budget_results(full_system(), names=("lorenz63",))
    lines = uncertainty_budget.budget_lines(results, systems, SMOKE)
    heads = [i for i, ln in enumerate(lines) if ln.startswith("### ")]
    assert len(heads) == 5
    sizes = {
        "H2a(i)": ("n_test", "test"),
        "H2a(ii)": ("n_test", "test"),
        "H3c": ("n_test", "test"),
        "H2b(i)": ("n_test_sweep", "sweep"),
        "H2b(ii)": ("n_test_sweep", "sweep"),
    }
    own_counts = {
        "H2a(i)": (0, 3),
        "H2a(ii)": (3, 6),
        "H2b(i)": (0, 3),
        "H2b(ii)": (2, 3),
        "H3c": (0, 3),
    }
    assert sum(n for n, _ in own_counts.values()) == 5
    assert sum(m for _, m in own_counts.values()) == 18 == 3 * 6
    count_sentence = (
        "finds the iterative change below 10% of the sampling half-width "
        "(class N) for 5 of the 18 parts of the five QoIs and three systems "
        "(this QoI: class N in {n} of {m} parts), and does not show it below "
        "10% for the other 13 (X, not negligible, 6; U, not certified, 7)."
    )
    factors = []
    for q in uncertainty_budget.QOI_TITLES:
        size_field = sizes[q][0]
        ratio = getattr(FULL, size_field) / getattr(PILOT, size_field)
        factors.append(f"{math.sqrt(ratio):.3g}")
    assert factors == ["1.41", "1.41", "1.83", "1.83", "1.41"]
    for qoi, start, stop in zip(
        uncertainty_budget.QOI_TITLES, heads, [*heads[1:], len(lines)]
    ):
        block = lines[start:stop]
        notes = [ln for ln in block if "lm_doubling_dev0_report_v3.md" in ln]
        assert len(notes) == 1, qoi
        note = notes[0]
        assert (
            block.index(note) == block.index(uncertainty_budget.ITERATIVE_SENTENCE) + 2
        ), qoi
        attribute, word = sizes[qoi]
        small, big = getattr(PILOT, attribute), getattr(FULL, attribute)
        factor = f"{math.sqrt(big / small):.3g}"
        assert note.startswith(
            "Development evidence on the iterative error, not a sealed result: "
        ), qoi
        assert "docs/study/lm_doubling_dev0_report_v3.md" in note, qoi
        assert (
            count_sentence.format(n=own_counts[qoi][0], m=own_counts[qoi][1])
            in note
        ), qoi
        assert "not below it" not in note, qoi
        assert (
            "from the pilot preset to the full preset by about "
            f"√(n_full/n_pilot), ×{factor} for this QoI ({small} → {big} "
            f"{word} states in the two presets)."
        ) in note, qoi
        other = {"×1.41", "×1.83"} - {f"×{factor}"}
        assert not any(o in note for o in other), qoi
        assert (
            "a 30/60-iteration twin of the full-size run would remove it."
            in note
        ), qoi
        assert note.endswith(
            "The iterative row of this report stays not estimated."
        ), qoi
    table = tables_of(lines)[uncertainty_budget.QOI_TITLES["H3c"]]
    assert (
        table[4][3].startswith("not estimated: ")
        and table[4][5] == "not estimated"
    )


def test_markdown_has_the_budget_section_between_validation_and_robustness(
    tmp_path: Path,
) -> None:
    """Make sure that the budget is once between validation and Handling."""
    lines = markdown(tmp_path)
    heads = [ln for ln in lines if ln.startswith("## ")]
    assert heads.count(uncertainty_budget.BUDGET_HEADING) == 1
    i = heads.index(uncertainty_budget.BUDGET_HEADING)
    assert heads[i - 1] == "## Validation gate" and heads[i + 1] == "## Figures"


def test_coverage_r_ref_and_rates_equal_the_reference_run_log() -> None:
    """Make sure that R_ref, rate and SE of each case equal the reference log.

    Reference: ``m2_coverage.log`` of the mathematics scripts of the
    simulation study (the scratch run, seed 20261011). It has one line for
    each case and phi, for example "C8 phi=0.3 R=40000 ... L0.9833:
    cov=0.9682(se 0.0009)". The C4h rows are its ``C4_sigma1.5c0.8`` and
    ``C4_sigma2.0c0.8`` lines. The test parses the log, so it reads R_ref of
    each case and does not type it. The values also equal DEC-0024 addendum
    A1 (budget wording amendments) in docs/agent/records/decisions.md:
    R_ref 40000 for C1, C4, C8, and 20000 for C3, C7 and C4h. The pooled
    60000 of C7 is only for its verdict counts. The constants below, typed
    from the addendum, check this. Exact.
    """
    parsed = {}
    for ln in M2_COVERAGE_LOG.read_text(encoding="utf-8").splitlines():
        m = re.match(
            r"(C\d(?:_sigma[\d.]+c0\.8)?) phi=([\d.]+) R=(\d+) .*?L0\.9833: "
            r"cov=([\d.]+)\(se ([\d.]+)\)",
            ln,
        )
        if m:
            name = {"C4_sigma1.5c0.8": "C4h1.5", "C4_sigma2.0c0.8": "C4h2"}.get(
                m.group(1), m.group(1)
            )
            parsed[(name, float(m.group(2)))] = (
                int(m.group(3)),
                float(m.group(4)),
                float(m.group(5)),
            )
    assert len(parsed) >= 14
    for key, case in coverage.COVERAGE_WU0006.items():
        assert (case.r_ref, case.rate, case.rate_se) == parsed[key], key
    addendum = {
        "C1": 40000,
        "C4": 40000,
        "C8": 40000,
        "C3": 20000,
        "C7": 20000,
        "C4h1.5": 20000,
        "C4h2": 20000,
    }
    assert {k: v.r_ref for k, v in coverage.COVERAGE_WU0006.items()} == {
        (case, phi): r
        for case, r in addendum.items()
        for phi in (0.0, 0.3)
        if (case, phi) in coverage.COVERAGE_WU0006
    }


def addendum_a1() -> str:
    """Return the text of DEC-0024 addendum A1 from the decisions file.

    It is the reference for the budget wording.
    """
    text = DECISIONS.read_text(encoding="utf-8")
    start = text.index("## DEC-0024 addendum A1")
    end = text.find("\n## ", start + 5)
    return text[start : end if end != -1 else len(text)]


def addendum_a2() -> str:
    """Return the text of DEC-0024 addendum A2 from the decisions file.

    It holds row 9 under Option C.
    """
    text = DECISIONS.read_text(encoding="utf-8")
    start = text.index("## DEC-0024 addendum A2")
    end = text.find("\n## ", start + 5)
    return text[start : end if end != -1 else len(text)]


def test_interval_procedure_cell_names_seeds_and_def0020() -> None:
    """Make sure that the interval-procedure cell names the seeds and DEF-0020.

    DEF-0020 (bootstrap intervals undercover at pilot sizes) is in
    docs/agent/records/defects.md. The cell names the reference seed, the
    run-2 seed and DEF-0020. Reference: DEC-0024 addendum A1 (seeds, R_ref)
    and addendum A2 (row 9 under Option C). A2 replaces the A1 sentence,
    after the owner ratified Option C in DEC-0026 item 2. The test parses
    both from the decisions file (row 9 text between backticks). The
    reference rates come from the scratch seed 20261011, the run-2 counts
    from make_rng(6006, ...).

    Row 9 says that Option C is in force (ratified by the owner on
    2026-10-12, DEC-0026). It says that the rows bound by ROADMAP.md are
    recorded, not asserted, with the consistency ranges as the defect test.
    It says that a wider interval or another procedure is a separate, open
    design question. A1 stays unchanged (records are append-only), and A2
    says that it amends row 9 of A1. The sentence about wider intervals
    cites the uq-budget rule, not DEF-0020 or DEC-0018. Exact substrings.
    """
    results, systems = budget_results(full_system(), names=("lorenz63",))
    tables = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))
    h2b = tables[uncertainty_budget.QOI_TITLES["H2b(ii)"]][8][2]
    assert (
        "R_ref 40000" in h2b
        and "scratch seed 20261011" in h2b
        and "seed 6006" in h2b
    )
    assert "R_ref 20000" in tables[uncertainty_budget.QOI_TITLES["H3c"]][8][2]
    assert (
        "Option C in force (owner-ratified 2026-10-12, DEC-0026; "
        "ASSERT_ROADMAP_BOUNDS = "
        "False)" in h2b
    )
    assert (
        "recorded characterization rows (outcome reported, not asserted) and "
        "the "
        "consistency ranges are the defect test" in h2b
    )
    assert (
        "separate, undecided design question for the owner and the "
        "applied-mathematician" in h2b
    )
    assert "pending" not in coverage.DEF0020_TEXT and "K in force" not in h2b
    assert (
        "Option C or K" not in h2b
        and "widening or another procedure (Option C or K)" not in h2b
    )
    assert "registered seed" in h2b and "synthetic, seed 6006" not in h2b
    row9 = re.search(
        r"\*\*Row 9 \(DEF-0020\), replacing the A1 text\.\*\* `([^`]+)`",
        addendum_a2(),
    ).group(1)
    assert row9.rstrip(".") == coverage.DEF0020_TEXT and row9.rstrip(".") in h2b
    assert "amends the row-9 text of addendum a1" in addendum_a2().lower()
    a1_row9 = re.search(
        r"\*\*Row 9 \(DEF-0020\)\.\*\* `([^`]+)`", addendum_a1()
    ).group(1)
    assert (
        a1_row9 != row9 and a1_row9.rstrip(".") != coverage.DEF0020_TEXT
    )  # A1 is history
    assert (
        "scratch seed 20261011" in addendum_a1()
        and "make_rng(6006" in addendum_a1()
    )
    assert (
        "DEF-0020" not in uncertainty_budget.WIDENING_SENTENCE
        and "DEC-0018" not in uncertainty_budget.WIDENING_SENTENCE
    )
    assert (
        "uq-budget skill is to widen the interval or refine"
        in uncertainty_budget.WIDENING_SENTENCE
    )


def test_coverage_provenance_names_the_exact_log_file() -> None:
    """Make sure that the run-2 log is cited by its exact file name.

    The name is in the constant and in the cell text. Reference: the file
    that the slow run wrote, ``runs/tests/slow-20261011T165447Z.log`` (a UTC
    stamp with ``T`` between date and time), typed here by hand. The
    shortened form ``slow-20261011...165447Z`` and its explanatory sentence
    must be gone. They were a workaround for a stale-identifier search that
    did not match whole tokens. Exact string checks, no tolerance.
    """
    log_name = "runs/tests/slow-20261011T165447Z.log"
    assert log_name in coverage.COVERAGE_PROVENANCE
    assert (
        "elided" not in coverage.COVERAGE_PROVENANCE
        and "\u2026" not in coverage.COVERAGE_PROVENANCE
    )
    results, systems = budget_results(full_system(), names=("lorenz63",))
    tables = tables_of(uncertainty_budget.budget_lines(results, systems, SMOKE))
    assert log_name in tables[uncertainty_budget.QOI_TITLES["H2b(ii)"]][8][2]


def test_included_cell_of_the_oracle_row_is_per_qoi() -> None:
    """Make sure that the Included cell of row 1 has the A1 wording per QoI.

    Reference: the five bullets of DEC-0024 addendum A1, parsed from the
    decisions file. The literals below are the same text, as a second copy.
    Each is at most 140 characters. The H3c text says that the M draws of
    the test states do not enter, and that the noise of the fit stage is
    conditioned on. No table says that the variance is inside "every"
    primary interval. The H2a(ii) table has the note that the w* = 1 part is
    decided once on the full sample. Exact.
    """
    results, systems = budget_results(full_system(), names=("lorenz63",))
    lines = uncertainty_budget.budget_lines(results, systems, SMOKE)
    tables = tables_of(lines)
    expected = {
        "H2a(i)": "variance: yes (states resampled with their M-draw w*; "
        "eligibility redone in each resample; asymptotic for a median); "
        "finite-M bias: no",
        "H2a(ii)": "variance: yes in every part (target, domain and seed "
        "controls resampled with the states; asymptotic); finite-M bias: no",
        "H2b(i)": "variance: yes (mean of per-state Spearman values, each from "
        "that state's own draws); finite-M bias: no",
        "H2b(ii)": "variance: yes (mean of per-state paired changes; same unit "
        "draws at both N_lib); finite-M clip-boundary bias: no",
        "H3c": "no: test-state M draws do not enter the QoI; fit-stage M-draw "
        "noise (A4 proxies; A5 tree, leaf weights, K) is conditioned on",
    }
    parsed = dict(
        re.findall(
            r"^- (H2a\(i\)|H2a\(ii\), all parts|H2b\(i\)|H2b\(ii\)|H3c): "
            r"`([^`]+)`",
            addendum_a1(),
            re.M,
        )
    )
    parsed["H2a(ii)"] = parsed.pop("H2a(ii), all parts")
    assert parsed == expected  # the literals equal the addendum
    for qoi, text in parsed.items():
        cell = tables[uncertainty_budget.QOI_TITLES[qoi]][0][4]
        assert cell == text and len(cell) <= 140, qoi
    text = "\n".join(lines)
    assert (
        "inside every primary" not in text
        and "propagates through the state resampling" not in text
    )
    assert text.count(uncertainty_budget.H2A_ONE_NOTE) == 1
    assert uncertainty_budget.H2A_ONE_NOTE == (
        "Whether the w* = 1 part is added at all is decided once on the full "
        "sample and is not resampled."
    )


def test_not_estimated_reasons_are_true_in_each_reachable_case() -> None:
    """Make sure that each "not estimated" reason names its own cause.

    The expected texts are typed by hand from the code paths:

    * An unavailable H2b(ii) (``ci`` None, no ``ci_mc_se``, as
      ``_unavailable`` writes it) reads "no interval in these results", not
      "written before WU-0008.2a".
    * F2 gets a separate reason when the used M of V4 equals its largest M,
      when there are no states, and when the deviation is not finite.
    * V4 absent, V4 without used_M, and V4 without the entry of the used M
      each get a separate reason.
    * Smoke has two noise levels: "across the 2 ρ cells". The four of the
      pilot give "across the 4 ρ cells".
    * A5_vs_Astar None reads "not computable (A2 ≤ A*)", A4_vs_A4o
      "(A2 ≤ A4o)", and a missing key "not available".

    Exact substring checks.
    """

    def table(system: dict, config=SMOKE) -> dict:  # noqa: ANN001
        """Return the budget tables of one system."""
        results, systems = budget_results(system, names=("lorenz63",))
        return tables_of(uncertainty_budget.budget_lines(results, systems, config))

    unavailable = full_system()
    unavailable["H2b"]["library_change"] = {
        "mean_change": None,
        "ci": None,
        "level": 1.0 - 0.05 / 3.0,
        "n_states": None,
        "n_failed_resamples": None,
    }
    rows = table(unavailable)[uncertainty_budget.QOI_TITLES["H2b(ii)"]]
    assert rows[2][3] == "not estimated: no interval in these results"
    assert "written before WU-0008.2a" not in rows[2][3]

    def f2_text(mutate) -> str:  # noqa: ANN001
        """Return the F2 cell of the H2b(ii) table after ``mutate``."""
        system = full_system()
        mutate(system)
        return table(system)[uncertainty_budget.QOI_TITLES["H2b(ii)"]][0][3]

    same_m = f2_text(
        lambda s: s["validation"]["convergence"].pop(
            str(4 * SMOKE.n_oracle_draws)
        )
    )
    assert same_m.endswith(
        "share not computable: V4 has no larger M than the one used (M = 30)"
    )
    no_states = f2_text(lambda s: s["H2b"]["library_change"].update(n_states=0))
    assert no_states.endswith(
        "share not computable: the number of states of the change is " "missing"
    )
    no_dev = f2_text(
        lambda s: s["validation"]["convergence"][str(SMOKE.n_oracle_draws)].pop(
            "mean_abs_dev_from_max"
        )
    )
    assert no_dev.endswith(
        "share not computable: V4's mean_abs_dev_from_max is missing or not "
        "finite"
    )
    absent = f2_text(lambda s: s["validation"].pop("convergence"))
    assert absent.endswith("share not computable: V4 absent from these results")
    no_used = f2_text(lambda s: s["validation"]["convergence"].pop("used_M"))
    assert no_used.endswith(
        "share not computable: V4 present but used_M missing"
    )
    no_entry = f2_text(
        lambda s: s["validation"]["convergence"].pop(str(SMOKE.n_oracle_draws))
    )
    assert no_entry.endswith(
        "share not computable: V4 present but its entry for the used M = 30 "
        "(or its median_half_width) is missing"
    )
    f1_absent = table({**full_system(), "validation": {}})[
        uncertainty_budget.QOI_TITLES["H2a(i)"]
    ][0][3]
    assert f1_absent.endswith(
        "; F1 not computable: V4 absent from these results"
    )

    assert (
        "across the 2 ρ cells"
        in table(full_system())[uncertainty_budget.QOI_TITLES["H2b(i)"]][0][3]
    )
    four = dataclasses.replace(SMOKE, noise_levels=(0.005, 0.01, 0.02, 0.05))
    assert (
        "across the 4 ρ cells"
        in table(full_system(), four)[uncertainty_budget.QOI_TITLES["H2b(i)"]][0][3]
    )

    proxy = full_system()
    proxy["oracle_recovery"] = {"A4_vs_A4o": None, "A5_vs_Astar": float("nan")}
    text = table(proxy)[uncertainty_budget.QOI_TITLES["H3c"]][6][3]
    assert "A4 recovers not computable (A2 ≤ A4o) gain over A2" in text
    assert "A5 recovers not computable (A2 ≤ A*) gain" in text
    proxy["oracle_recovery"] = {"A4_vs_A4o": 0.5}
    assert (
        "A5 recovers not available (no A5_vs_Astar in these results) gain"
        in table(proxy)[uncertainty_budget.QOI_TITLES["H3c"]][6][3]
    )


def test_f1_uses_the_number_of_long_horizons_of_the_configuration() -> None:
    """Make sure that the horizon count k of F1 comes from the configuration.

    The count k is the number of ``eval_horizons_lyapunov`` of at least 1
    Lyapunov time (LT). Reference: budget design item M3 (oracle Monte Carlo
    row). F1 = (k/sqrt(pi)) h/z for k = 2 or 3, with h = 0.01 here. The
    default configuration has horizons 1, 2 and 4 LT (k = 3). The horizons
    (0.5, 1, 2) have k = 2: F1 = 2/sqrt(pi) * 0.01 / 1.959963984540054. Four
    long horizons are not tabulated: "F1 not computable: tabulated for 2 or
    3 horizons, this configuration has 4". The text is exact. The numbers
    are checked to 3 significant digits.
    """
    from scipy.stats import norm

    def cell(config) -> str:  # noqa: ANN001
        """Return the oracle cell of the H2a(i) table for ``config``."""
        results, systems = budget_results(full_system(), names=("lorenz63",))
        return tables_of(uncertainty_budget.budget_lines(results, systems, config))[
            uncertainty_budget.QOI_TITLES["H2a(i)"]
        ][0][3]

    z = norm.ppf(0.975)
    # F1 is an indicative value, not a worst case for the median (DEC-0024
    # addendum A3). Its wording "indicative worst case <= F1 = x
    # (independent draw noise across 3 horizons" is superseded by
    # "indicative F1 = x (bias of a zero-range state, independent draw
    # noise across 3 horizons; not a bound on the median; ...".
    assert (
        f"indicative F1 = {3 / math.sqrt(math.pi) * 0.01 / z:.3g} (bias of a "
        "zero-range state, independent draw noise across 3 horizons; not a "
        "bound on the median; V4 at "
        "H_ref only)" in cell(SMOKE)
    )
    assert "worst case" not in cell(SMOKE) and "≤ F1" not in cell(SMOKE)
    two = dataclasses.replace(SMOKE, eval_horizons_lyapunov=(0.5, 1.0, 2.0))
    assert (
        f"indicative F1 = {2 / math.sqrt(math.pi) * 0.01 / z:.3g} (bias of a "
        "zero-range state, independent draw noise across 2 horizons; not a "
        "bound on the median; V4 at "
        "H_ref only)" in cell(two)
    )
    four = dataclasses.replace(
        SMOKE, eval_horizons_lyapunov=(1.0, 2.0, 4.0, 8.0)
    )
    assert cell(four).endswith(
        "F1 not computable: tabulated for 2 or 3 horizons, this configuration "
        "has 4"
    )


def test_iterative_label_reads_the_configured_iteration_budget() -> None:
    """Make sure that the label reads its iteration count from the config.

    The count is ``config.estimator_refine_steps``, not a literal.
    Reference: the config field (15 in each preset, and 30 in a changed
    configuration that the test sets). Then the label of a primary row reads
    "fixed 30-iteration", and the LM diagnostic sentence reads "30 → 60".
    Also, the how-text of row 1 names the Included column. Exact substrings.
    """
    config = dataclasses.replace(SMOKE, estimator_refine_steps=30)
    row = next(r for r in HYPOTHESIS_TABLE if r.key == "H3c")
    label = interval_labels.interval_label(row, 1.0 - 0.05 / 3.0, config)
    assert (
        "the fixed 30-iteration Levenberg–Marquardt error" in label
        and "15-iteration" not in label
    )
    assert (
        "the fixed 15-iteration Levenberg–Marquardt error"
        in interval_labels.interval_label(row, 1.0 - 0.05 / 3.0, SMOKE)
    )
    results, systems = budget_results(full_system(), names=("lorenz63",))
    rows = tables_of(uncertainty_budget.budget_lines(results, systems, config))[
        uncertainty_budget.QOI_TITLES["H3c"]
    ]
    assert "'Included in the reported interval?' column" in rows[0][2]
    assert "is in the next column" not in rows[0][2]
    system = full_system()
    system["handling"] = {"cells": {"c": {"lm": LM_BLOCK}}}
    results, systems = budget_results(system, names=("lorenz63",))
    lm = tables_of(uncertainty_budget.budget_lines(results, systems, config))[
        uncertainty_budget.QOI_TITLES["H3c"]
    ][4][3]
    assert "needs a 30 → 60 iteration refinement of the QoI" in lm


def test_report_order_p2c_then_lm_then_budget(tmp_path: Path) -> None:
    """Make sure that the LM subsection is between P2(c) and the budget.

    Reference: heading texts typed by hand, in the order of the merge rule.
    The LM subsection is a "###" under "## Validation gate", so it must come
    before the next "##" heading, the budget. The positions of the three
    headings in RESULTS.md satisfy P2(c) < LM < budget. The budget is the
    next "##" heading after the validation gate. Exact.
    """
    lines = markdown(tmp_path)
    p2c = lines.index(
        "### Theorem P2(c) bound (verification check, not a hypothesis)"
    )
    lm = lines.index(
        "### Levenberg–Marquardt diagnostics (verification, NVVUQ.10; not a "
        "hypothesis)"
    )
    budget_at = lines.index("## Uncertainty budget (NVVUQ.15)")
    assert p2c < lm < budget_at
    gate = lines.index("## Validation gate")
    assert (
        next(
            i for i in range(gate + 1, len(lines)) if lines[i].startswith("## ")
        )
        == budget_at
    )
