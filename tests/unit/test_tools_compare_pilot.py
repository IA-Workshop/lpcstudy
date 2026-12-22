"""Tests of ``tools/compare_pilot.py``, which compares a pilot run with v1.

The tool compares a new run of the code with the first (v1) pilot run. It
sorts every *leaf* (one value of the results tree, addressed by its path of
keys) into "unchanged", "changed by design", "new", "removed" or "timing".
Each leaf has a *chain* tag: the computation that makes it (dynamics,
fixture, cp, oracle or network). The tool then selects a *branch*, the set
of checks that applies. Branch B: every unchanged leaf is bitwise equal.
Branch N: a leaf differs, but the ``context`` is equal. Branch D: a
``context`` leaf differs. The tool names its checks N1 to N5, D1 to D3, I1,
R-f and the gate rows R4 and R5, and the tests use the same names. See
DEC-0019 (pilot-regression fallback criterion) in
docs/agent/records/decisions.md.

The tests feed the tool small trees built by hand, so the right answer is
known without the tool. No reference is the output of the tool:

* The correction table ("v1 / code" to "v3") of
  ``docs/study/decision_log_lpc.md``, typed here. Also
  ``lpcstudy.identifiers.V1_KEY_MAP``, as a consistency guard. The tool does
  not import it.
* v3 paths written by hand for a hand-built v1 tree.
* Small synthetic trees with outcomes decided by hand: IEEE byte equality,
  the switch rule of ROADMAP.md with 1e-12 relative, the closed bound of the
  fallback criterion, and the exit codes in the docstring of the tool.
* ``git show v1-baseline:lpcstudy/analysis.py``. ``PRIMARY_LEVEL = 1 -
  0.05/3`` is at the ``_boot`` calls of lines 369/370 (H2a ``range_ci``),
  378 (H2a ``partial_ci``), 435/436 (H2b ``noise.ci``) and 448/449 (H2b
  ``library.<rho>.ci``, which the plan list omits). Every other interval is
  at the default 0.95, and ``ex.block_bootstrap`` gives ``Lambda_fin``
  (0.95).
* The file ``docs/study/pilot_results_v1.json`` (11 540 leaves, counted by
  the plan).
* The syntax tree of the tool.

Tolerance: none. The logic is discrete (paths, classes, byte equality, exit
codes), so every comparison is exact. The one exception is a relative
difference in the report, justified where it is used. Each test runs in
well under 5 s. The full pilot file takes about 0.6 s.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "compare_pilot.py"
PILOT = ROOT / "docs" / "study" / "pilot_results_v1.json"

_SPEC = importlib.util.spec_from_file_location("compare_pilot", TOOL)
assert _SPEC is not None and _SPEC.loader is not None
cp = importlib.util.module_from_spec(_SPEC)
sys.modules["compare_pilot"] = cp
_SPEC.loader.exec_module(cp)

PRIMARY = 1.0 - 0.05 / 3.0


def p(text: str) -> tuple[str, ...]:
    """Return a path (a tuple of keys) from its ``/``-joined text."""
    return tuple(text.split("/"))


def sides(old: dict, new: dict):
    """Flatten and compare two small trees with the real rule table."""
    old_leaves, new_leaves, _ = cp.load_sides(old, new)
    return old_leaves, new_leaves, cp.compare_leaves(old_leaves, new_leaves)


def by_path(results: list) -> dict:
    """Return the results keyed by the ``/``-joined path."""
    return {cp.show(r.path): r for r in results}


# The correction table of decision_log_lpc.md, section "Correction
# (2026-10-10, later; Claude)", typed by hand.
EXPECTED_V1_TO_V3 = {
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


def test_t1_correction_table_is_the_decision_log_table() -> None:
    """Make sure that ``V1_TO_V3`` is the hand-typed table and the key map.

    The key map is ``identifiers.V1_KEY_MAP``.
    """
    assert cp.V1_TO_V3 == EXPECTED_V1_TO_V3
    from lpcstudy.identifiers import V1_KEY_MAP

    assert cp.V1_TO_V3 == V1_KEY_MAP


# A hand-built v1 tree with one leaf of each kind of path transform.
V1_TREE = {
    "systems": {
        "lorenz63": {
            "H1a": {"median_slope": 1.0},
            "H1b": {"by_noise": {"0.01": {"mean_seed_by_N": {"1000": 0.5}}}},
            "H1c": {"CP": {"slope": 1.0}},
            "H1d": {"pass": True},
            "H1e": {
                "spearman": {
                    "noise_sensitivity": 0.8,
                    "growth": 0.9,
                    "estimation_seed_vs_cramer_rao": 0.7,
                }
            },
            "H1f": {"margin": 0.01},
            "H2e": {"max_gain_lyapunov": 2.0},
            "H3a": {
                "logrank_holm_p": [0.1],
                "mean_iqr_lyapunov": 1.0,
                "chosen_K": 5,
            },
            "H3b": {
                "p_eff": 2.0,
                "realized_K": {"2": 2},
                "regret_ratio_by_K": {"2": 1.5},
                "loglog_slope": 0.3,
            },
            "H3c": {"pass": True},
            "H3d": {"A5_over_A4_mse": 0.2},
            "H2b": {
                "library": {
                    "0.01": {
                        "median_w_by_N": {"1000": 0.1},
                        "median_at_largest_N": 0.9,
                    }
                }
            },
            "shift": {"core_ratio": {"A2": 1.0}},
            "scores": {"A4f": {"mse_href": 1.0}},
            "seconds": 3.0,
        }
    },
    "robustness": {
        "lorenz63": {
            "base": {"H1c": {"CP": {"slope": 1.0}}, "mse_href": {"A4f": 1.0}},
            "delay/2": {"chosen_K": 5},
        }
    },
    "verdicts": {
        "H1a": {"verdict": "x"},
        "H3b": {"verdict": "y"},
        "H3c": {"verdict": "z"},
        "T1": {"verdict": "w"},
    },
    "transfer": {"pass": True},
    "estimators": {"('lorenz63', 7, 5, 0.01)": {"seconds": 1.0}},
    "seconds": 5.0,
}
# Every v1 leaf of V1_TREE, mapped by hand: the decision-log table, the
# v3 renames, and the leaves that moved in the earlier smoke comparisons.
# Removed features keep their path. Dropped v1 results get the prefix
# ``v1:``.
EXPECTED_V3_PATHS = {
    "systems/lorenz63/V7/median_slope",
    "systems/lorenz63/H1a/by_noise/0.01/mean_seed_by_n_lib/1000",
    "systems/lorenz63/H1b/CP/slope",
    "systems/lorenz63/H1c/pass",
    "systems/lorenz63/H1d/rows/nhat/spearman",
    "systems/lorenz63/H1d/rows/growth/spearman",
    "systems/lorenz63/H1d/estimation_seed_vs_cramer_rao",
    "systems/lorenz63/Q-N/margin",
    "systems/lorenz63/gain_bound/max_gain_lyapunov",
    "systems/lorenz63/H3a/logrank_p_holm/[0]",
    "systems/lorenz63/H3a/iqr_lt_mean",
    "systems/lorenz63/H3a/chosen_K",
    "systems/lorenz63/v1:H3b/p_eff",
    "systems/lorenz63/regime_curve/realized_K/2",
    "systems/lorenz63/regime_curve/regret_ratio_by_K/2",
    "systems/lorenz63/v1:H3b/loglog_slope",
    "systems/lorenz63/H3b/pass",
    "systems/lorenz63/H3c/A5_over_A4_mse",
    "systems/lorenz63/H2b/library/0.01/median_w_by_n_lib/1000",
    "systems/lorenz63/H2b/library/0.01/median_at_largest_n_lib",
    "systems/lorenz63/shift/core_ratio/A2",
    "systems/lorenz63/scores/A4f/mse_href",
    "systems/lorenz63/seconds",
    "robustness/lorenz63/base/H1b/CP/slope",
    "robustness/lorenz63/base/mse_href/A4f",
    "robustness/lorenz63/delay%2F2/chosen_K",
    "verdicts/V7/verdict",
    "verdicts/v1:H3b/verdict",
    "verdicts/H3b/verdict",
    "verdicts/v1:T1/verdict",
    "transfer/pass",
    "estimators/('lorenz63', 7, 5, 0.01)/seconds",
    "seconds",
}


def test_t2_path_transform_of_every_kind() -> None:
    """Make sure that one v1 leaf of each transform gets the hand-typed path."""
    leaves = cp.flatten(V1_TREE)
    assert len(leaves) == len(EXPECTED_V3_PATHS)
    moved = {"/".join(cp.transform_v1(path)) for path in leaves}
    assert moved == EXPECTED_V3_PATHS


def test_t2_key_with_slash_is_escaped_and_values_survive() -> None:
    """The v1 key ``delay/2`` is one path segment ``delay%2F2``, and the value
    moves with its leaf.
    """
    leaves = cp.flatten(
        {"robustness": {"lorenz63": {"delay/2": {"chosen_K": 5}}}}
    )
    assert leaves == {p("robustness/lorenz63/delay%2F2/chosen_K"): 5}
    assert cp.transform_v1(
        p("systems/rossler/H1e/spearman/noise_sensitivity")
    ) == p("systems/rossler/H1d/rows/nhat/spearman")


def test_flatten_makes_empty_containers_visible_leaves() -> None:
    """An empty list is the leaf ``x/[]`` and an empty dictionary is the leaf
    ``x/<empty>``, so nothing vanishes.
    """
    leaves = cp.flatten({"a": [], "b": {}, "c": [1, [2]], "d": {"e": None}})
    assert leaves == {
        p("a/[]"): [],
        p("b/<empty>"): {},
        p("c/[0]"): 1,
        p("c/[1]/[0]"): 2,
        p("d/e"): None,
    }


# Rule-table errors.
def test_t3_unmatched_leaf_names_the_path() -> None:
    """Make sure that a leaf with no rule raises ``Unclassified``.

    The error names the path of the leaf.
    """
    old = {"systems": {"lorenz63": {"mystery": 1.0}}}
    with pytest.raises(cp.Unclassified) as info:
        sides(old, {})
    assert "no rule matches systems/lorenz63/mystery" in str(info.value)


def test_t3_two_matching_rules_are_an_error() -> None:
    """Make sure that a leaf under two rules is an error that names both."""
    table = cp.Table([cp.Rule("a/b", "new"), cp.Rule("a/*", "new")])
    assert sorted(r.pattern for r in table.matches(p("a/b"))) == ["a/*", "a/b"]
    with pytest.raises(cp.Unclassified) as info:
        cp.compare_leaves({}, {p("a/b"): 1}, table)
    assert "2 rules match a/b" in str(info.value)
    assert "a/*" in str(info.value) and "a/b" in str(info.value)


@pytest.mark.parametrize(
    "rule, message",
    [
        (cp.Rule("x/y", "bogus"), "unknown class"),
        (cp.Rule("*/y", "new"), "first segment must be literal"),
        (cp.Rule("x/y", "unchanged", rel_tol=1e-12), "rel_tol"),
        (cp.Rule("x/y", "changed", reason="r"), "needs a sub-task"),
        (cp.Rule("x/y", "unchanged", direction="zero"), "bad direction"),
        (cp.Rule("x/y", "new", when=(("a",), 1)), "'when'"),
    ],
)
def test_t3_bad_rules_are_load_errors(rule, message) -> None:
    """A malformed rule raises ``ToolError`` when the table is built."""
    with pytest.raises(cp.ToolError, match=re.escape(message)):
        cp.Table([rule])


def test_t3_duplicate_pattern_is_a_load_error() -> None:
    """The same pattern listed twice is a load error."""
    with pytest.raises(cp.ToolError, match="listed twice"):
        cp.Table([cp.Rule("x/y", "new"), cp.Rule("x/y", "removed")])


def test_rel_tol_needs_a_cited_summation_order() -> None:
    """Make sure that a positive ``rel_tol`` needs a citation.

    With a citation, the rule loads and compares within the tolerance. The
    plan section "Scope" sets this condition.
    """
    table = cp.Table(
        [cp.Rule("x/y", "unchanged", rel_tol=1e-12, rel_tol_ref="WU-0000 log")]
    )
    res = cp.compare_leaves({p("x/y"): 1.0}, {p("x/y"): 1.0 + 5e-13}, table)
    assert res[0].status == "within_tol"


def test_glob_semantics() -> None:
    """Pattern segments work as documented: literal, ``*``, an escaped star,
    ``[]`` (a list index or an empty list), ``re:`` and ``**``.
    """
    table = cp.Table(
        [
            cp.Rule("g/A\\*", "new"),
            cp.Rule("g/x*y", "new"),
            cp.Rule("l/[]", "new"),
            cp.Rule("r/re:(a|b)+", "new"),
            cp.Rule("t/**", "new"),
        ]
    )
    ok = {
        "g/A*": 1,
        "g/xzzy": 1,
        "g/xy": 1,
        "l/[3]": 1,
        "l/[]": 1,
        "r/abba": 1,
        "t/u": 1,
        "t/u/v": 1,
    }
    for text in ok:
        assert len(table.matches(p(text))) == 1, text
    for text in ("g/A0", "g/x", "l/3", "l/[x]", "r/abc", "t", "q/u"):
        assert table.matches(p(text)) == [], text


# Value comparison.
@pytest.mark.parametrize(
    "old, new, rel_tol, outcome",
    [
        (0.0, -0.0, 0.0, "differs"),  # IEEE bytes differ
        (math.nan, math.nan, 0.0, "equal_nan"),  # NaN equals NaN (counted)
        (
            1.0,
            math.nextafter(1.0, 2.0),
            0.0,
            "differs",
        ),  # one ulp, relative 2.2e-16
        (1.0, math.nextafter(1.0, 2.0), 1e-12, "within_tol"),
        (1.0, 1.0 + 5e-13, 1e-12, "within_tol"),
        (1.0, 1.0 + 2e-12, 1e-12, "differs"),
        (1, 1.0, 0.0, "type"),
        (True, 1, 0.0, "type"),
        (1.0, 1.0, 0.0, "equal"),
        (0.1 + 0.2, 0.30000000000000004, 0.0, "equal"),  # same bytes
        (math.inf, math.inf, 0.0, "equal"),
        (
            math.inf,
            -math.inf,
            1e-12,
            "differs",
        ),  # no tolerance for non-finite values
        (0.0, 1e-300, 1e-12, "differs"),  # relative to the larger magnitude
        ("a", "a", 0.0, "equal"),
        ("a", "b", 0.0, "differs"),
        (None, None, 0.0, "equal"),
        (True, False, 0.0, "differs"),
        (5, 6, 0.0, "differs"),
    ],
)
def test_t4_values_equal(old, new, rel_tol, outcome) -> None:
    """Make sure that floats compare by bytes, with types and rule tolerance.

    The types must match, and the tool applies the relative tolerance of
    the rule.
    """
    assert cp.values_equal(old, new, rel_tol) == outcome


def test_t4_statuses_of_equal_nan_and_timing() -> None:
    """NaN against NaN has a status of its own (``equal_nan``), so that the
    report can count it.
    """
    res = cp.compare_leaves(
        {p("seconds"): 1.0, p("config/name"): "pilot"},
        {p("seconds"): 2.0, p("config/name"): "pilot"},
    )
    assert {r.status for r in res} == {"timing", "equal"}
    nan = cp.compare_leaves(
        {p("systems/lorenz63/V7/median_slope"): math.nan},
        {p("systems/lorenz63/V7/median_slope"): math.nan},
    )
    assert [r.status for r in nan] == ["equal_nan"]


# Fixture trees and command-line helpers.
GATE = {
    "V1": True,
    "V2": True,
    "V4": True,
    "V5": True,
    "V6": True,
    "gate_pass": True,
}
CONTEXT = {
    "delay": 5,
    "lambda_max": 0.9056,
    "interval": 0.0333,
    "obs_scale": 2.0,
}
V7_LEVELS = {"0.01": 1.0, "0.02": 1.01}


def old_tree() -> dict:
    """Build a small v1-named tree: one system, one leaf of each group."""
    return {
        "config": {"name": "pilot", "regime_max_primary": 5},
        "systems": {
            "lorenz63": {
                "context": dict(CONTEXT),
                "validation": {"gate": dict(GATE)},
                "scores": {
                    "A0": {"regret": {"1LT": 0.0354}, "mse": {"1LT": 0.25}},
                    "A*": {"regret": {"1LT": 0.01}},
                },
                "H1a": {
                    "median_slope": 1.0,
                    "efficiency_median_by_noise": dict(V7_LEVELS),
                },
                "H1c": {
                    "CP": {"slope": 1.0, "ci": [0.5, 1.5], "pass": True},
                    "pass": True,
                },
                "H3b": {"p_eff": 2.0, "realized_K": {"2": 2}},
                "shift": {"core_ratio": {"A2": 1.0, "A3": 2.0}},
                "seconds": 10.0,
            }
        },
        "verdicts": {"T1": {"verdict": "x", "by_system": {"lorenz63": True}}},
        "seconds": 20.0,
    }


def new_tree() -> dict:
    """Build the matching v3-named tree of a clean run.

    The gate passes, and the check of Theorem P2(c) has no violation.
    """
    gate = {**GATE, "V7": True}
    return {
        "config": {
            "name": "pilot",
            "regime_max_primary": 8,
            "seed_id": "DEV-0",
        },
        "systems": {
            "lorenz63": {
                "context": dict(CONTEXT),
                "validation": {"gate": gate},
                "scores": {
                    "A0": {"regret": {"1LT": 0.0364}, "mse": {"1LT": 0.25}},
                    "A*": {"regret": {"1LT": 0.0}},
                },
                "V7": {
                    "median_slope": 1.0,
                    "efficiency_median_by_noise": dict(V7_LEVELS),
                    "n_nonfinite": 0,
                },
                "H1b": {
                    "CP": {"slope": 1.0, "ci": [0.5, 1.5]},
                    "pass": False,
                    "verdict": "fail",
                },
                "regime_curve": {"realized_K": {"2": 2}},
                "verification": {
                    "P2c": {
                        "n_violations": 0,
                        "n_chain_violations": {
                            "A_le_B": 0,
                            "N_le_A": 0,
                            "consistency": 0,
                            "p2a": 0,
                            "triangle": 0,
                        },
                    }
                },
                "handling": {"schema": 1},
                "seconds": 25.0,
            }
        },
        "provenance": {
            "commit": "abc1234",
            "dirty": False,
            "env": {"LPC_THREADS": "8", "NPROC": "8"},
        },
        "seconds": 30.0,
    }


def write_pair(tmp_path: Path, old: dict, new: dict) -> tuple[Path, Path]:
    """Write the two trees as JSON files."""
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(old))
    new_path.write_text(json.dumps(new))
    return old_path, new_path


def run_cli(
    tmp_path: Path, old: dict, new: dict
) -> tuple[subprocess.CompletedProcess, Path, Path]:
    """Run the tool as a subprocess (``python -I``).

    Returns
    -------
    tuple
        The finished process, the report path and the leaves path.
    """
    old_path, new_path = write_pair(tmp_path, old, new)
    report, leaves = tmp_path / "report.md", tmp_path / "leaves.json"
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(TOOL),
            str(new_path),
            "--old",
            str(old_path),
            "--report",
            str(report),
            "--leaves-json",
            str(leaves),
            "--run-dir",
            "RUN-DIR",
            "--manifest-row",
            "Pilot v1 (test row)",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done, report, leaves


# Exit codes of the command line.
def test_cli_clean_run_exits_zero(tmp_path) -> None:
    """Make sure that a clean run exits 0.

    Every leaf is classified, the gate and the P2(c) check pass, and the
    changes are by design.
    """
    done, report, leaves = run_cli(tmp_path, old_tree(), new_tree())
    assert done.returncode == 0, done.stderr + done.stdout
    assert (
        report.read_text().splitlines()[0]
        == "DEVELOPMENT (DEV-0): not a hypothesis test"
    )
    rows = json.loads(leaves.read_text())
    assert {r["status"] for r in rows} >= {
        "equal",
        "changed",
        "new",
        "removed",
        "timing",
    }


def test_cli_unclassified_leaf_exits_two_and_names_it(tmp_path) -> None:
    """Make sure that an unclassified leaf gives exit 2 and no report.

    The path of the leaf is on stderr.
    """
    new = new_tree()
    new["systems"]["lorenz63"]["mystery"] = 1.0
    done, report, _ = run_cli(tmp_path, old_tree(), new)
    assert done.returncode == 2
    assert "no rule matches systems/lorenz63/mystery" in done.stderr
    assert not report.exists()


def test_cli_unreadable_input_exits_two(tmp_path) -> None:
    """A missing input file gives exit 2."""
    done = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(tmp_path / "nope.json")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 2
    assert "cannot read input" in done.stderr


def test_cli_unchanged_difference_in_a_network_independent_chain_exits_one(
    tmp_path,
) -> None:
    """Make sure that a last-bit change on the CP chain exits 1.

    The MSE of A0 is on the CP chain, which has no trained network. With the
    context equal (branch N), a last-bit difference there violates N1. The
    1e-6 allowance of the network chain does not apply.
    """
    new = new_tree()
    new["systems"]["lorenz63"]["scores"]["A0"]["mse"]["1LT"] = math.nextafter(
        0.25, 1.0
    )
    done, report, _ = run_cli(tmp_path, old_tree(), new)
    assert done.returncode == 1
    text = report.read_text()
    assert "- branch: N (" in text
    assert (
        "| FAIL-differs | systems/lorenz63/scores/A0/mse/1LT | 0.25 | "
        "0.25000000000000006 |" in text
    )
    assert "N1: systems/lorenz63/scores/A0/mse/1LT (cp chain) differs" in text


def test_cli_network_chain_difference_within_1e6_passes(tmp_path) -> None:
    """Make sure that branch N passes for a small network-chain change.

    Only one network-chain leaf differs, by less than 1e-6 relative.
    """
    old, new = old_tree(), new_tree()
    old["systems"]["lorenz63"]["scores"]["A3"] = {"mse": {"1LT": 0.25}}
    new["systems"]["lorenz63"]["scores"]["A3"] = {
        "mse": {"1LT": math.nextafter(0.25, 1.0)}
    }
    done, report, _ = run_cli(tmp_path, old, new)
    assert done.returncode == 0, done.stdout + done.stderr
    text = report.read_text()
    assert "- branch: N (" in text
    assert (
        "| systems/lorenz63/scores/A3/mse/1LT | 0.25 | 0.25000000000000006 |"
        in text
    )


def branch_d_trees(**context):
    """Build old and new trees with a context unlike the pilot (branch D)."""
    new = new_tree()
    new["systems"]["lorenz63"]["context"].update(
        context or {"lambda_max": 0.9060}
    )
    return old_tree(), new


def test_cli_branch_d_without_reference_exits_three(tmp_path) -> None:
    """Make sure that branch D without a reference choice exits 3.

    Branch D needs the local v1 run (D1) or ``--no-reference`` (D3). The
    report states this.
    """
    old, new = branch_d_trees()
    done, report, _ = run_cli(tmp_path, old, new)
    assert done.returncode == 3
    assert "--reference" in done.stderr and "--no-reference" in done.stderr
    text = report.read_text()
    assert "- branch: D (" in text and "mode: missing" in text


def run_cli_with(
    tmp_path: Path,
    old: dict,
    new: dict,
    *flags: str,
    reference: dict | None = None,
):
    """Run ``run_cli`` with extra flags.

    The helper writes a reference tree and passes it with ``--reference``.
    """
    old_path, new_path = write_pair(tmp_path, old, new)
    extra = list(flags)
    if reference is not None:
        ref_path = tmp_path / "ref.json"
        ref_path.write_text(json.dumps(reference))
        extra += ["--reference", str(ref_path)]
    report, leaves = tmp_path / "report.md", tmp_path / "leaves.json"
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(TOOL),
            str(new_path),
            "--old",
            str(old_path),
            "--report",
            str(report),
            "--leaves-json",
            str(leaves),
            "--run-dir",
            "RUN-DIR",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done, report


def test_cli_branch_d3_inside_the_lambda_band_passes(tmp_path) -> None:
    """Make sure that D3 passes for lambda inside the closed band.

    Lambda is 0.0030 above the pilot value, and k SE = 5 * 0.0012 = 0.0060.
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0030)
    done, report = run_cli_with(tmp_path, old, new, "--no-reference")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "mode: D3" in report.read_text()


def test_cli_branch_d3_outside_the_lambda_band_fails(tmp_path) -> None:
    """Make sure that D3 fails for lambda outside the band.

    Lambda is 0.0100 above the pilot value, beyond k SE = 0.0060.
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0100)
    done, report = run_cli_with(tmp_path, old, new, "--no-reference")
    assert done.returncode == 1
    assert "D2: lambda of lorenz63" in report.read_text()


def test_cli_branch_d1_with_a_reference_run(tmp_path) -> None:
    """Make sure that D1 passes with a matching local reference run.

    The new run has the context of the local v1 run, so B or N applies
    against it. The lambda of the local run is inside the 5 SE band of the
    pilot (D2).
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0030)
    reference = old_tree()
    reference["systems"]["lorenz63"]["context"]["lambda_max"] = 0.9056 + 0.0030
    done, report = run_cli_with(tmp_path, old, new, reference=reference)
    assert done.returncode == 0, done.stdout + done.stderr
    text = report.read_text()
    assert (
        "mode: D1" in text and "against the local v1 run is in branch B" in text
    )
    assert (tmp_path / "leaves.d1.json").exists()


def test_cli_branch_d1_fails_if_the_reference_is_far_from_the_pilot(
    tmp_path,
) -> None:
    """Make sure that D2 fails when the local run is far from the pilot.

    The lambda of the local run is 0.0100 from the pilot value, beyond 5 SE.
    B holds in D1.
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0100)
    reference = old_tree()
    reference["systems"]["lorenz63"]["context"]["lambda_max"] = 0.9056 + 0.0100
    done, report = run_cli_with(tmp_path, old, new, reference=reference)
    assert done.returncode == 1
    assert "D2: lambda of lorenz63: local" in report.read_text()


def test_cli_branch_d1_fails_if_the_reference_context_differs_from_the_new_run(
    tmp_path,
) -> None:
    """Make sure that a reference with another context stays in branch D.

    D1 needs B or N against the local run.
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0030)
    reference = (
        old_tree()
    )  # the pilot's own context, which differs from the new run's
    done, report = run_cli_with(tmp_path, old, new, reference=reference)
    assert done.returncode == 1
    assert (
        "D1: the new run is still in branch D against the local v1 run"
        in report.read_text()
    )


def test_cli_reference_and_no_reference_exclude_each_other(tmp_path) -> None:
    """Giving both flags is a usage error (exit 2)."""
    old, new = branch_d_trees()
    done, _ = run_cli_with(
        tmp_path, old, new, "--no-reference", reference=old_tree()
    )
    assert done.returncode == 2


def test_cli_cache_flag_yes_is_a_finding(tmp_path) -> None:
    """Make sure that a cache file from before the run is a finding.

    The launch record says that ``lyapunov.json`` existed before the run.
    Then the run must be repeated.
    """
    done, report = run_cli_with(
        tmp_path, old_tree(), new_tree(), "--cache-preexisted", "yes"
    )
    assert done.returncode == 1
    assert (
        "lyapunov.json: launch record: lyapunov.json pre-existed in the cache "
        "directory (FINDING)" in report.read_text()
    )


def test_cache_status_cases() -> None:
    """Make sure that the cache statement is correct in each of four cases.

    The cases are: flag yes, a file older than the start of the run, flag
    no, and no information.
    """
    status = cp.cache_status
    assert (
        status({"flag": "yes", "cache_mtime": None, "start": None})[1] is True
    )
    assert (
        status({"flag": None, "cache_mtime": 100.0, "start": 200.0})[1] is True
    )  # older than start
    assert (
        status({"flag": None, "cache_mtime": 300.0, "start": 200.0})[1] is False
    )  # written in the run
    assert (
        status({"flag": "no", "cache_mtime": 300.0, "start": 200.0})[1] is False
    )
    assert (
        status({"flag": None, "cache_mtime": None, "start": None})[1] is False
    )


def test_cli_gate_failure_exits_one(tmp_path) -> None:
    """Make sure that a false gate flag (row R4) is a finding in each branch."""
    new = new_tree()
    new["systems"]["lorenz63"]["validation"]["gate"]["V7"] = False
    new["systems"]["lorenz63"]["validation"]["gate"]["gate_pass"] = False
    done, report, _ = run_cli(tmp_path, old_tree(), new)
    assert done.returncode == 1
    assert (
        "| R4 | systems/lorenz63/validation/gate/V7 | False | NO |"
        in report.read_text()
    )


def test_cli_alert_for_a_failed_variant(tmp_path) -> None:
    """A robustness variant that failed (an ``error`` leaf) is a finding."""
    new = new_tree()
    new["robustness"] = {"lorenz63": {"D=5": {"error": "RuntimeError('x')"}}}
    done, report, _ = run_cli(tmp_path, old_tree(), new)
    assert done.returncode == 1
    assert "| ALERT | robustness/lorenz63/D=5/error |" in report.read_text()


# Report text.
def test_t5_report_strings(tmp_path) -> None:
    """Make sure that the report has each of its parts, as exact strings.

    The parts are the label, a changed row, a removed group, the new
    verdicts and the provenance fields.
    """
    done, report, _ = run_cli(tmp_path, old_tree(), new_tree())
    assert done.returncode == 0
    lines = report.read_text().splitlines()
    assert lines[0] == "DEVELOPMENT (DEV-0): not a hypothesis test"
    # One changed row: old, new, sub-task and reason, with the direction
    # check.
    row = next(
        x
        for x in lines
        if x.startswith("| systems/lorenz63/scores/A0/regret/1LT |")
    )
    cells = [c.strip() for c in row.strip("|").split(" | ")]
    assert cells[:4] == [
        "systems/lorenz63/scores/A0/regret/1LT",
        "0.0354",
        "0.0364",
        "WU-0002.3",
    ]
    assert "excess" in cells[5] and cells[6] == "new>=old: ok"
    star = next(
        x
        for x in lines
        if x.startswith("| systems/lorenz63/scores/A*/regret/1LT |")
    )
    assert star.startswith(
        "| systems/lorenz63/scores/A*/regret/1LT | 0.01 | 0.0 | WU-0002.3 |"
    )
    assert star.endswith("| zero: ok |")
    # A removed group, counted: two leaves of the shift experiment, one rule.
    removed = next(x for x in lines if x.startswith("| systems/*/shift/** |"))
    assert removed.startswith("| systems/*/shift/** | 2 | WU-0002.1 | D-17 |")
    # Provenance: the fields are present. The sha256 is from hashlib, not
    # from the tool.
    text = "\n".join(lines)
    assert "- commit: abc1234" in text
    assert "- run dir: RUN-DIR" in text
    assert (
        "- sha256 old: "
        f"{hashlib.sha256((tmp_path / 'old.json').read_bytes()).hexdigest()}"
        in text
    )
    assert (
        "- sha256 new: "
        f"{hashlib.sha256((tmp_path / 'new.json').read_bytes()).hexdigest()}"
        in text
    )
    assert "- manifest row: Pilot v1 (test row)" in text
    assert "- lpc threads: 8 (run); nproc 8 (run env)" in text
    assert (
        "- provenance leaves excluded from the new run: 4" in text
    )  # commit, dirty, 2 env


def test_t5_counts_table(tmp_path) -> None:
    """Make sure that the group counts add up to the leaves of both sides.

    The table also lists the outcomes of each group.
    """
    _, report, leaves = run_cli(tmp_path, old_tree(), new_tree())
    rows = json.loads(leaves.read_text())
    groups: dict[str, int] = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + 1
    text = report.read_text()
    for group, n in groups.items():
        assert any(
            line.startswith(f"| {group} | {n} |") for line in text.splitlines()
        ), group
    assert len(rows) == sum(groups.values())


def test_bulk_changed_rows_are_summarized_and_look_at_lists_counters(
    tmp_path,
) -> None:
    """Make sure that the arrays of a changed rule get one summary row.

    The rule is ``km_curves/A5``. The row has the number of leaves, the
    number of equal leaves and the largest absolute difference. The table
    counts non-finite pairs separately. The "things to look at" section
    lists the new counters.
    """
    old, new = old_tree(), new_tree()
    old["systems"]["lorenz63"]["km_curves"] = {"A5": [1.0, 0.5, 0.25]}
    new["systems"]["lorenz63"]["km_curves"] = {"A5": [1.0, 0.25, math.inf]}
    new["handling"] = {"by_system": {"lorenz63": {"nu_cap_clips": 11}}}
    done, report, _ = run_cli(tmp_path, old, new)
    assert done.returncode == 0, done.stderr
    lines = report.read_text().splitlines()
    assert (
        "| systems/*/km_curves/A5/[] | 3 | 1 | 0.25 (1 non-finite pairs not in "
        "the maximum) "
        "| WU-0002.3 | D-13 |"
    ) in lines
    assert "| handling/by_system/lorenz63/nu_cap_clips | 11 |" in lines


# Findings from presence, direction and conditions.
def test_presence_contradicting_the_class_is_a_finding() -> None:
    """Make sure that a presence against the class of the rule is a finding.

    The cases are a ``new`` rule with its leaf in v1, a ``removed`` rule
    with its leaf in the new run, and an ``unchanged`` leaf absent from one
    side. Each is a finding in each branch.
    """
    table = cp.Table(
        [
            cp.Rule("n/x", "new"),
            cp.Rule("r/x", "removed"),
            cp.Rule("u/x", "unchanged"),
            cp.Rule("c/x", "changed", "WU-0", "i", "why"),
        ]
    )
    res = {
        cp.show(r.path): r.status
        for r in cp.compare_leaves(
            {p("n/x"): 1, p("r/x"): 1, p("u/x"): 1, p("c/x"): 1},
            {p("n/x"): 1, p("r/x"): 1},
            table,
        )
    }
    assert res == {
        "n/x": "FAIL-new-rule-old-present",
        "r/x": "FAIL-removed-rule-new-present",
        "u/x": "FAIL-missing-new",
        "c/x": "changed-old-only",
    }
    only_new = {
        cp.show(r.path): r.status
        for r in cp.compare_leaves(
            {}, {p("u/x"): 1, p("c/x"): 2, p("n/x"): 3}, table
        )
    }
    assert only_new == {
        "u/x": "FAIL-new-only",
        "c/x": "changed-new-only",
        "n/x": "new",
    }


def test_changed_leaf_with_equal_value_is_marked() -> None:
    """Make sure that the report marks a changed leaf with an equal value.

    A leaf that changed by design can keep its value.
    """
    old = {"systems": {"lorenz63": {"H1c": {"pass": True}}}}
    new = {"systems": {"lorenz63": {"H1b": {"pass": True}}}}
    _, _, res = sides(old, new)
    assert [(r.status, r.same) for r in res] == [("changed", True)]


def test_direction_of_regret_and_of_the_oracle() -> None:
    """Make sure that the regret direction rule of branch B is applied.

    The rule is regret(new) >= regret(v1) to 1e-12 relative, and the regret
    of A* is exactly 0.0.
    """

    def check(a_old, a_new, star_old=0.5, star_new=0.0):
        """Return the direction verdict of each regret leaf."""
        old = {
            "systems": {
                "lorenz63": {
                    "scores": {
                        "A0": {"regret": {"1LT": a_old}},
                        "A*": {"regret": {"1LT": star_old}},
                    }
                }
            }
        }
        new = {
            "systems": {
                "lorenz63": {
                    "scores": {
                        "A0": {"regret": {"1LT": a_new}},
                        "A*": {"regret": {"1LT": star_new}},
                    }
                }
            }
        }
        return {cp.show(r.path): r.direction_ok for r in sides(old, new)[2]}

    ok = check(1.0, 1.5)
    assert set(ok.values()) == {True}
    assert set(check(1.0, 1.0).values()) == {True}  # equal is allowed
    assert set(check(1.0, 1.0 * (1 - 5e-13)).values()) == {
        True
    }  # inside 1e-12 relative
    bad = check(1.0, 1.0 * (1 - 2e-12))  # outside
    assert bad["systems/lorenz63/scores/A0/regret/1LT"] is False
    assert (
        check(1.0, 1.5, star_new=1e-300)[
            "systems/lorenz63/scores/A*/regret/1LT"
        ]
        is False
    )
    assert (
        check(1.0, 1.5, star_new=-0.0)["systems/lorenz63/scores/A*/regret/1LT"]
        is False
    )


def test_direction_violation_is_a_value_finding() -> None:
    """Make sure that a violated direction fails branch B only."""
    old = {
        "systems": {"lorenz63": {"scores": {"A0": {"regret": {"1LT": 1.0}}}}}
    }
    new = {
        "systems": {"lorenz63": {"scores": {"A0": {"regret": {"1LT": 0.5}}}}}
    }
    res = sides(old, new)[2][0]
    assert res.is_value_finding and not res.is_finding


def test_when_condition_of_the_calibration_choice() -> None:
    """Make sure that ``A4_minus_A1`` is expected only for best single A1.

    A1 is the best single forecaster of the pilot.
    """
    old = {
        "systems": {
            "lorenz63": {
                "H2c": {"best_single": "A1", "A4_minus_A1": {"mean": 0.5}}
            }
        }
    }

    def status(new_best: str, with_leaf: bool) -> dict:
        """Return the status of each leaf for a best single."""
        h2c: dict = {"best_single": new_best}
        if with_leaf:
            h2c["A4_minus_A1"] = {"mean": 0.5}
        return {
            cp.show(r.path): r.status
            for r in sides(old, {"systems": {"lorenz63": {"H2c": h2c}}})[2]
        }

    assert status("A0", False) == {
        "systems/lorenz63/H2c/best_single": "changed",
        "systems/lorenz63/H2c/A4_minus_A1/mean": "skipped",
    }
    assert (
        status("A1", False)["systems/lorenz63/H2c/A4_minus_A1/mean"]
        == "FAIL-missing-new"
    )
    assert (
        status("A1", True)["systems/lorenz63/H2c/A4_minus_A1/mean"] == "equal"
    )


def test_r3_when_condition_also_skips_a_present_leaf() -> None:
    """Make sure that the condition on the best single skips a present leaf.

    The leaf ``H2c/pass`` is always present. If the new best single is not
    A1, the leaf is a different quantity (A4 minus A2 and A4 minus A0). Then
    the tool skips it and does not compare it with the v1 value.
    """
    old = {
        "systems": {"lorenz63": {"H2c": {"best_single": "A1", "pass": True}}}
    }
    new = {
        "systems": {"lorenz63": {"H2c": {"best_single": "A0", "pass": False}}}
    }
    status = {cp.show(r.path): r.status for r in sides(old, new)[2]}
    assert status["systems/lorenz63/H2c/pass"] == "skipped"
    new["systems"]["lorenz63"]["H2c"]["best_single"] = "A1"
    status = {cp.show(r.path): r.status for r in sides(old, new)[2]}
    assert status["systems/lorenz63/H2c/pass"] == "FAIL-differs"


def test_r4_relative_has_no_interval_of_its_own() -> None:
    """Make sure that the ``ci`` of an H2c comparison applies to ``mean``.

    The interval is in MSE units. It does not apply to ``relative``.
    """

    def rule(text: str):
        """Return the rule that classifies a path."""
        return cp.TABLE.classify(p(text))

    for other in ("A2", "A1"):
        assert (
            rule(f"systems/lorenz63/H2c/A4_minus_{other}/mean").interval == "ci"
        )
        assert (
            rule(f"systems/lorenz63/H2c/A4_minus_{other}/relative").interval
            == ""
        )


def test_timing_is_not_compared() -> None:
    """Make sure that ``seconds`` leaves (wall-clock time) are not compared.

    Any two values, or a value on one side only, are accepted.
    """
    res = cp.compare_leaves(
        {p("seconds"): 1.0, p("systems/lorenz63/seconds"): 5.0},
        {p("seconds"): 99.0},
    )
    assert [r.status for r in res] == ["timing", "timing"]


# Branch selection, by the fallback criterion (DEC-0019).
def context_pair(**changes):
    """Build old and new context trees for the branch selection.

    Parameters
    ----------
    **changes
        Values that replace values of the new tree.
    """
    old = {"systems": {"lorenz63": {"context": dict(CONTEXT)}}}
    new = {"systems": {"lorenz63": {"context": {**CONTEXT, **changes}}}}
    old_l, new_l, res = sides(old, new)
    return res, old_l, new_l


def test_t6_identical_context_and_leaves_select_b() -> None:
    """Make sure that equal trees select branch B."""
    assert cp.select_branch(*context_pair()) == ("B", [], False)


@pytest.mark.parametrize(
    "change",
    [
        {
            "lambda_max": math.nextafter(0.9056, 1.0)
        },  # one ulp: lambda and interval are bitwise
        {"interval": math.nextafter(0.0333, 1.0)},
        {"obs_scale": 2.0 * (1.0 + 2e-12)},  # beyond 1e-12 relative
        {"delay": 6},  # an integer
    ],
)
def test_t6_any_other_context_difference_selects_d(change) -> None:
    """Make sure that each other context difference selects branch D.

    By the approved text, only ``obs_scale`` can differ outside branch D,
    and only within 1e-12 relative.
    """
    branch, reasons, _ = cp.select_branch(*context_pair(**change))
    assert branch == "D" and len(reasons) == 1
    assert next(iter(change)) in reasons[0]


def test_t6_obs_scale_within_1e12_is_n_and_flagged() -> None:
    """Make sure that ``obs_scale`` at 5e-13 relative selects N, with a flag.

    The change is not a branch-D change. An unchanged leaf differs, so the
    branch is N.
    """
    branch, reasons, obs_differs = cp.select_branch(
        *context_pair(obs_scale=2.0 * (1.0 + 5e-13))
    )
    assert (branch, obs_differs) == ("N", True)
    assert reasons == ["1 unchanged leaves differ from the pilot"]


def test_t6_missing_context_leaf_selects_d() -> None:
    """Make sure that a context leaf absent from the new run selects D."""
    old = {"systems": {"lorenz63": {"context": dict(CONTEXT)}}}
    new = {
        "systems": {
            "lorenz63": {
                "context": {k: v for k, v in CONTEXT.items() if k != "delay"}
            }
        }
    }
    old_l, new_l, res = sides(old, new)
    branch, reasons, _ = cp.select_branch(res, old_l, new_l)
    assert (
        branch == "D" and "context/delay missing from the new run" in reasons[0]
    )


def test_t6_context_equal_and_another_unchanged_leaf_differs_selects_n() -> (
    None
):
    """Make sure that an equal context and a network-chain change select N."""
    old = {
        "systems": {
            "lorenz63": {
                "context": dict(CONTEXT),
                "scores": {"A3": {"mse_href": 0.25}},
            }
        }
    }
    new = {
        "systems": {
            "lorenz63": {
                "context": dict(CONTEXT),
                "scores": {"A3": {"mse_href": math.nextafter(0.25, 1.0)}},
            }
        }
    }
    old_l, new_l, res = sides(old, new)
    assert cp.select_branch(res, old_l, new_l)[0] == "N"


def test_approved_constants_are_the_text_of_dec_0019() -> None:
    """Make sure that the constants are the approved ones of DEC-0019.

    The constants are 1e-6, 0.2 SE_arm, z of 1.960 and 2.394, k = 5, and the
    SE for each system.
    """
    c = cp.FALLBACK_CONSTANTS
    assert c["dec"] == "DEC-0019"
    assert (c["n2_rel"], c["n3_fraction"], c["k"]) == (1e-6, 0.2, 5.0)
    assert c["z"] == {0.95: 1.960, PRIMARY: 2.394}
    assert c["se"] == {"lorenz63": 0.0012, "rossler": 0.00055, "chua": 0.0048}


# Checks N1 to N5 of branch N. SE_arm is the standard error from one arm of
# an interval, (hi - est) / z or (est - lo) / z. A *license* is an upstream
# event in the same system and chain that permits a leaf to move past the N2
# bound. The test constants have exactly representable arithmetic: the bound
# |delta| <= 0.25 |old| for N2, 0.25 SE_arm for N3, and z = 2 at 95 %, so
# that SE_arm = arm / 2.
NC = {
    "dec": "TEST",
    "n2_rel": 0.25,
    "n3_fraction": 0.25,
    "z": {0.95: 2.0, PRIMARY: 4.0},
    "k": 5.0,
    "se": {"lorenz63": 0.5},
}
NC3 = {
    **NC,
    "n2_rel": 0.01,
}  # small N2 bound so that the N3 leaves are beyond it
LAM = {"lambda_max": 1.0}


def n_report(
    old_extra: dict, new_extra: dict, constants: dict = NC, obs: bool = False
):
    """Evaluate N1 to N5 on small trees of one system with an equal context."""
    old = {"systems": {"lorenz63": {"context": dict(LAM), **old_extra}}}
    new = {"systems": {"lorenz63": {"context": dict(LAM), **new_extra}}}
    old_l, new_l, res = sides(old, new)
    return cp.evaluate_n(res, old_l, new_l, cp.TABLE, constants, obs)


@pytest.mark.parametrize(
    "new_value, row_outcome",
    [(4.5, "within"), (5.0, "within"), (5.5, None)],  # 0.125, 0.25 on
)  # 0.375 beyond
def test_t7_n2_bound_is_closed(new_value, row_outcome) -> None:
    """Make sure that the N2 bound |new - old| <= bound |old| is closed.

    With old 4.0 and bound 0.25, 5.0 is on the bound and 5.5 is beyond it.
    """
    rep = n_report(
        {"scores": {"A3": {"mse_href": 4.0}}},
        {"scores": {"A3": {"mse_href": new_value}}},
    )
    path = "systems/lorenz63/scores/A3/mse_href"
    if row_outcome:
        assert [r[4] for r in rep.n2 if r[0] == path] == [
            "within"
        ] and rep.passed
    else:
        assert [r[4] for r in rep.n2 if r[0] == path] == ["NO EVENT"]
        assert (
            "no chain-head event upstream in the network chain"
            in rep.findings[0]
        )


def test_t7_n1_network_independent_chains_must_be_bitwise() -> None:
    """Make sure that any change of a cp-chain leaf is an N1 finding.

    If ``obs_scale`` differs too, the leaf comes under N2.
    """
    old, new = {"scores": {"A0": {"mse_href": 4.0}}}, {
        "scores": {"A0": {"mse_href": 4.0000000000000009}}
    }
    rep = n_report(old, new)
    assert [r[0] for r in rep.n1] == [
        "systems/lorenz63/scores/A0/mse_href"
    ] and not rep.passed
    rep = n_report(old, new, obs=True)
    assert rep.n1 == [] and rep.passed
    assert [r[4] for r in rep.n2] == ["within"]


@pytest.mark.parametrize(
    "new_value, ok",
    [
        (
            1.0625,
            True,
        ),  # delta +0.0625 = 0.25 * SE_arm (arm 0.5, z 2): on the bound
        (1.0625000000000002, False),
        (1.03125, True),
    ],
)
def test_t7_n3_upper_arm(new_value, ok) -> None:
    """Make sure that N3 uses the upper arm and the closed bound.

    SE_arm = (hi - est) / z on the side of delta, and |delta| <= 0.25 SE_arm.
    The license is an event at the head of the system: a ``fitted``
    coefficient beyond the N2 bound. A count licenses only its own result
    block, so the test uses a system head.
    """
    old = {
        "H1c": {"PLP": {"slope": 1.0, "ci": [0.5, 1.5]}},
        "fitted": {"estimation_proxy": {"slope": 4.0}},
    }
    new = {
        "H1b": {"PLP": {"slope": new_value, "ci": [0.5, 1.5]}},
        "fitted": {"estimation_proxy": {"slope": 6.0}},
    }
    rep = n_report(old, new, NC3)
    (row,) = rep.n3
    assert row[0] == "systems/lorenz63/H1b/PLP/slope"
    assert (
        row[4] == "systems/lorenz63/fitted/estimation_proxy/slope"
    )  # the licensing event
    assert (row[5], row[6], row[7], row[8], row[9]) == (
        0.5,
        1.5,
        0.95,
        0.25,
        0.0625,
    )
    assert row[10] is ok and rep.passed is ok
    assert [e[1] for e in rep.events] == ["fitted coefficient"]


def test_t7_n3_lower_arm_and_primary_level() -> None:
    """Make sure that N3 uses the lower arm and the z of the primary level.

    For delta < 0, the arm is est - lo. The primary level has its own z (4
    here). By hand: lower arm 1.0 - 0.25 = 0.75, SE_arm 0.1875, bound
    0.046875. Delta -0.09375 is beyond the bound.
    """
    old = {
        "H2b": {"noise": {"mean_state_spearman": 1.0, "ci": [0.25, 2.0]}},
        "fitted": {"estimation_proxy": {"slope": 4.0}},
    }
    new = {
        "H2b": {"noise": {"mean_state_spearman": 0.90625, "ci": [0.25, 2.0]}},
        "fitted": {"estimation_proxy": {"slope": 6.0}},
    }
    rep = n_report(old, new, NC3)
    (row,) = rep.n3
    assert (row[8], row[9], row[7]) == (0.1875, 0.046875, PRIMARY)
    assert row[10] is False and not rep.passed
    assert (
        "N3: systems/lorenz63/H2b/noise/mean_state_spearman moves -0.09375"
        in rep.findings[0]
    )


def test_r1_a_count_licenses_only_its_own_block() -> None:
    """Make sure that a count licenses only the leaves of its own block.

    An integer count in another block of the system does not license a
    ``scores`` leaf. A count in the block of the leaf does. A
    ``val_loss_by_width`` head licenses the whole system.
    """
    scores_old, scores_new = {"scores": {"A3": {"mse_href": 4.0}}}, {
        "scores": {"A3": {"mse_href": 6.0}}
    }
    # H1c/PLP/n_states (v1 H1d) is a count of the H1c block, not of scores.
    rep = n_report(
        {**scores_old, "H1d": {"PLP": {"n_states": 1}}},
        {**scores_new, "H1c": {"PLP": {"n_states": 2}}},
    )
    assert [e[6] for e in rep.events] == [
        "systems/lorenz63/H1c"
    ] and not rep.passed
    assert "no chain-head event upstream" in rep.findings[0]
    # The same count licenses a leaf of its own block (the PLP median ratio, no
    # interval here).
    rep = n_report(
        {"H1d": {"PLP": {"n_states": 1, "median_ratio": 4.0}}},
        {"H1c": {"PLP": {"n_states": 2, "median_ratio": 6.0}}},
    )
    assert rep.passed and rep.n3[0][4] == "systems/lorenz63/H1c/PLP/n_states"
    # A val_loss_by_width leaf beyond the bound is a system head (key of the
    # estimators block).
    key = "('lorenz63', 7, 5, 0.01)"
    old_l, new_l, res = sides(
        {
            "systems": {"lorenz63": {"context": dict(LAM), **scores_old}},
            "estimators": {key: {"val_loss_by_width": {"64": 2.0}}},
        },
        {
            "systems": {"lorenz63": {"context": dict(LAM), **scores_new}},
            "estimators": {key: {"val_loss_by_width": {"64": 3.0}}},
        },
    )
    rep = cp.evaluate_n(res, old_l, new_l, cp.TABLE, NC)
    assert [(e[1], e[6]) for e in rep.events] == [
        ("val_loss beyond bound", "system")
    ] and rep.passed


def test_t7_event_kinds_and_scope() -> None:
    """Make sure that each kind of event licenses only its system and chain.

    The kinds are integer counts, discrete leaves (``chosen_width``) and
    fitted coefficients beyond the bound.
    """
    old = {
        "scores": {"A3": {"mse_href": 4.0}},
        "fitted": {"estimation_proxy": {"slope": 4.0}},
    }
    new = {
        "scores": {"A3": {"mse_href": 6.0}},
        "fitted": {"estimation_proxy": {"slope": 6.0}},
    }
    rep = n_report(old, new)
    assert [(e[1], e[4], e[5]) for e in rep.events] == [
        ("fitted coefficient", "lorenz63", "network")
    ]
    assert rep.passed  # the fitted slope is itself the head
    # An event in another system does not license the leaf.
    both_old = {
        "systems": {
            "lorenz63": {
                "context": dict(LAM),
                "scores": {"A3": {"mse_href": 4.0}},
            },
            "rossler": {"context": dict(LAM), "H1d": {"PLP": {"n_states": 1}}},
        }
    }
    both_new = {
        "systems": {
            "lorenz63": {
                "context": dict(LAM),
                "scores": {"A3": {"mse_href": 6.0}},
            },
            "rossler": {"context": dict(LAM), "H1c": {"PLP": {"n_states": 2}}},
        }
    }
    old_l, new_l, res = sides(both_old, both_new)
    rep = cp.evaluate_n(res, old_l, new_l, cp.TABLE, NC)
    assert [e[4] for e in rep.events] == ["rossler"] and not rep.passed
    # chosen_width of the estimators block is a discrete event of its system.
    key = "('lorenz63', 7, 5, 0.01)"
    old3 = {"scores": {"A3": {"mse_href": 4.0}}}
    new3 = {"scores": {"A3": {"mse_href": 6.0}}}
    old_l, new_l, res = sides(
        {
            "systems": {"lorenz63": {"context": dict(LAM), **old3}},
            "estimators": {key: {"chosen_width": 64}},
        },
        {
            "systems": {"lorenz63": {"context": dict(LAM), **new3}},
            "estimators": {key: {"chosen_width": 128}},
        },
    )
    rep = cp.evaluate_n(res, old_l, new_l, cp.TABLE, NC)
    assert [(e[1], e[4], e[6]) for e in rep.events] == [
        ("chosen width", "lorenz63", "system")
    ]
    assert rep.passed


def test_t7_n5_regret_allowance_and_the_sentinel() -> None:
    """Make sure that N5 allows 1e-6 on the regret and none on A*.

    N5 is regret(v3) >= regret(v1) (1 - 1e-6). Branch B allows only 1e-12.
    The regret of A* is exactly 0.0. A violation in a system with a nonzero
    ``curvature_floor`` goes to that sentinel.
    """

    def run(a_new: float, star_new: float = 0.0, floor: int | None = None):
        """Return the N-branch report for one new A0 regret and A* regret."""
        old = {
            "systems": {
                "lorenz63": {
                    "context": dict(LAM),
                    "scores": {
                        "A0": {"regret": {"1LT": 1.0}},
                        "A*": {"regret": {"1LT": 0.5}},
                    },
                }
            }
        }
        new = {
            "systems": {
                "lorenz63": {
                    "context": dict(LAM),
                    "scores": {
                        "A0": {"regret": {"1LT": a_new}},
                        "A*": {"regret": {"1LT": star_new}},
                    },
                }
            }
        }
        if (
            floor is not None
        ):  # the counter of the core cell, not the system total
            new["systems"]["lorenz63"]["handling"] = {
                "cells": {
                    "base|rho=0.01|n_lib=10000|core": {
                        "counts": {"curvature_floor": floor}
                    }
                }
            }
        old_l, new_l, res = sides(old, new)
        return (
            cp.evaluate_n(res, old_l, new_l, cp.TABLE, cp.FALLBACK_CONSTANTS),
            res,
        )

    rep, res = run(1.0 * (1 - 5e-7))
    assert rep.passed and len(rep.n5) == 2
    assert [r.direction_ok for r in res if r.rule.direction == "new>=old"] == [
        False
    ]  # the branch-B rule, 1e-12
    rep, _ = run(1.0 * (1 - 2e-6))
    assert (
        not rep.passed
        and "N5: systems/lorenz63/scores/A0/regret/1LT" in rep.findings[0]
    )
    rep, _ = run(1.0 * (1 - 2e-6), floor=3)
    assert rep.passed and [r[4] for r in rep.n5 if r[3] is False] == [True]
    assert [r[5] for r in rep.n5 if r[3] is False] == [
        "systems/lorenz63/handling/cells/base|rho=0.01|n_lib=10000|core/counts/"
        "curvature_floor"
    ]
    rep, _ = run(
        1.0 * (1 - 2e-6), floor=0
    )  # a zero core-cell counter excuses nothing
    assert not rep.passed
    # A counter elsewhere (the system total, a sweep cell) does not excuse
    # a violation.
    old = {
        "systems": {
            "lorenz63": {
                "context": dict(LAM),
                "scores": {"A0": {"regret": {"1LT": 1.0}}},
            }
        }
    }
    new = {
        "systems": {
            "lorenz63": {
                "context": dict(LAM),
                "scores": {"A0": {"regret": {"1LT": 0.5}}},
                "handling": {
                    "cells": {
                        "base|rho=0.02|n_lib=10000|sweep": {
                            "counts": {"curvature_floor": 7}
                        }
                    }
                },
            }
        },
        "handling": {"by_system": {"lorenz63": {"curvature_floor": 7}}},
    }
    old_l, new_l, res = sides(old, new)
    assert not cp.evaluate_n(
        res, old_l, new_l, cp.TABLE, cp.FALLBACK_CONSTANTS
    ).passed
    rep, _ = run(1.5, star_new=1e-300)
    assert not rep.passed


def test_t7_locus_table_marks_the_first_differing_chain() -> None:
    """Make sure that the divergence table marks the first differing chain.

    For each system, the table lists the chains in the order fixture,
    dynamics, cp, oracle, network. It marks as FIRST the first chain with a
    differing unchanged leaf.
    """
    old = {
        "scores": {
            "A0": {"mse_href": 4.0},
            "A3": {"mse_href": 4.0, "rmst_lyapunov": 1.0},
        }
    }
    new = {
        "scores": {
            "A0": {"mse_href": 4.0000000000000009},
            "A3": {"mse_href": 4.5, "rmst_lyapunov": 1.0},
        }
    }
    rep = n_report(old, new)
    rows = {(r[0], r[1]): r for r in rep.locus}
    assert (
        rows[("lorenz63", "cp")][2:4] == (1, 1)
        and rows[("lorenz63", "cp")][5] is True
    )
    assert (
        rows[("lorenz63", "network")][2:4] == (2, 1)
        and rows[("lorenz63", "network")][5] is False
    )
    assert rows[("lorenz63", "dynamics")][2:4] == (1, 0)
    assert rows[("lorenz63", "network")][4] == pytest.approx(
        0.125, rel=1e-12
    )  # 0.5 / 4.0, exact


# Checks D2 and D3 of branch D.
def test_t7_d2_lambda_band_is_closed() -> None:
    """Make sure that the D2 band on lambda is closed.

    D2 is |lambda_subject - lambda_pilot| <= k SE, here 5 * 0.5 = 2.5. The
    pilot lambda is 0.0, so the difference has no rounding.
    """
    constants = {**NC, "se": {"lorenz63": 0.5}}
    path = p("systems/lorenz63/context/lambda_max")
    for subject, ok in [
        (2.5, True),
        (math.nextafter(2.5, 3.0), False),
        (-2.5, True),
        (math.nextafter(-2.5, -3.0), False),
    ]:
        (row,) = cp.d2_rows({path: 0.0}, {path: subject}, constants)
        assert row == ("lorenz63", 0.0, subject, abs(subject), 2.5, ok)
    with pytest.raises(cp.ToolError, match="no SE for lorenz63"):
        cp.d2_rows({path: 0.0}, {path: 0.0}, {**NC, "se": {}})
    (row,) = cp.d2_rows(
        {path: 0.0}, {}, constants
    )  # lambda missing from the subject
    assert row[5] is False


def test_t7_d2_lists_integer_context_differences() -> None:
    """Make sure that D2 lists the differing integer context leaves.

    The list has no pass or fail.
    """
    old = {
        p("systems/lorenz63/context/delay"): 5,
        p("systems/lorenz63/context/spacing"): 9,
        p("systems/lorenz63/context/lambda_max"): 1.0,
    }
    other = {
        p("systems/lorenz63/context/delay"): 6,
        p("systems/lorenz63/context/spacing"): 9,
        p("systems/lorenz63/context/lambda_max"): 1.5,
    }
    assert cp.context_ints_differ(old, other) == [
        ("systems/lorenz63/context/delay", 5, 6)
    ]


def d3_for(
    pairs: dict[str, tuple[float, list, float, list]], constants: dict = NC
):
    """Run ``d3_rows`` on H1b slopes.

    The input is ``{key: (old_est, old_ci, new_est, new_ci)}`` for PLP and CP.
    """
    old = {
        "H1c": {k: {"slope": a, "ci": ca} for k, (a, ca, _, _) in pairs.items()}
    }
    new = {
        "H1b": {k: {"slope": b, "ci": cb} for k, (_, _, b, cb) in pairs.items()}
    }
    old_l, new_l, res = sides(
        {"systems": {"lorenz63": old}}, {"systems": {"lorenz63": new}}
    )
    return cp.d3_rows(res, old_l, new_l, cp.TABLE, constants)


def test_t7_d3_band_with_one_statistic() -> None:
    """Make sure that the D3 band is correct for m = 1 statistic.

    z_B = Phi^-1(1 - 0.05/2) = 1.959964. The SE is the arm on the side of
    delta, divided by z(level). By hand: old arm 0.5 / 1.96 = 0.255102, new
    arm 0.3 / 1.96 = 0.153061, hypot 0.297498, bound 1.959964 * 0.297498 =
    0.583087. Tolerance: relative 1e-5, because only six digits are typed.
    """
    consts = {**NC, "z": {0.95: 1.96, PRIMARY: 2.394}}
    rows, reported, z_b = d3_for(
        {"PLP": (1.0, [0.5, 1.5], 1.2, [0.9, 1.5])}, consts
    )
    assert z_b == pytest.approx(1.959964, rel=1e-5)
    (row,) = rows
    assert row[3] == pytest.approx(0.2, rel=1e-12)
    assert row[4] == pytest.approx(0.255102, rel=1e-5) and row[
        5
    ] == pytest.approx(0.153061, rel=1e-5)
    assert row[6] == pytest.approx(0.583087, rel=1e-5) and row[7] is True
    assert reported == []


def test_t7_d3_bonferroni_over_m_statistics_and_failure() -> None:
    """Make sure that D3 uses the Bonferroni z for m = 2 and fails far out.

    z_B = Phi^-1(1 - 0.05/4) = Phi^-1(0.9875) = 2.241403 (table value). A
    shift from 1.0 to 2.5 against arms of 0.5 and 0.1 (z 1.96) is far
    outside the band.
    """
    consts = {**NC, "z": {0.95: 1.96, PRIMARY: 2.394}}
    rows, _, z_b = d3_for(
        {
            "PLP": (1.0, [0.5, 1.5], 2.5, [2.4, 2.6]),
            "CP": (1.0, [0.5, 1.5], 1.0, [0.5, 1.5]),
        },
        consts,
    )
    assert z_b == pytest.approx(2.241403, rel=1e-5)
    assert sorted((r[0].rsplit("/", 2)[1], r[7]) for r in rows) == [
        ("CP", True),
        ("PLP", False),
    ]


def test_t7_d3_reports_leaves_without_intervals_and_discrete_flips() -> None:
    """Make sure that D3 only reports leaves that have no interval.

    These are differing unchanged leaves without an interval in both runs.
    The report gives no pass or fail for them.
    """
    old = {"systems": {"lorenz63": {"scores": {"A3": {"mse_href": 4.0}}}}}
    new = {"systems": {"lorenz63": {"scores": {"A3": {"mse_href": 5.0}}}}}
    old_l, new_l, res = sides(old, new)
    rows, reported, z_b = cp.d3_rows(res, old_l, new_l, cp.TABLE, NC)
    assert rows == [] and z_b is None
    assert reported == [("systems/lorenz63/scores/A3/mse_href", 4.0, 5.0, 0.25)]


# Gate rows (R4) and rows of the P2(c) check (R5).
def test_gate_rows_flag_each_false_or_missing_value() -> None:
    """Make sure that the gate and P2(c) rows flag each bad or absent value.

    Gate flags (rows R4) must be True. P2(c) counters (rows R5) must be the
    integer 0. An absent value is not ok.
    """
    new = {
        p("systems/lorenz63/validation/gate/V1"): True,
        p("systems/lorenz63/validation/gate/V7"): False,
        p("systems/lorenz63/verification/P2c/n_violations"): 1,
        p("systems/lorenz63/verification/P2c/n_chain_violations/p2a"): 0,
        p("systems/lorenz63/verification/P2c/n_chain_violations/triangle"): 0.0,
    }
    new[p("systems/lorenz63/V7/n_nonfinite")] = 0
    new[p("systems/lorenz63/V7/median_slope")] = 1.1
    new[p("systems/lorenz63/V7/efficiency_median_by_noise/0.01")] = 0.9
    new[p("systems/lorenz63/V7/efficiency_median_by_noise/0.05")] = (
        math.nextafter(1.1, 2.0)
    )
    ok = {
        (c, path.rsplit("/", 1)[1]): good
        for c, path, _, good in cp.gate_rows(new)
    }
    assert ok[("R4", "n_nonfinite")] is True
    assert ok[("R4", "median_slope")] is True  # 1.1 is inside the closed band
    assert ok[("R4", "0.01")] is True  # 0.9 is inside the closed band
    assert ok[("R4", "0.05")] is False  # one ulp above 1.1
    assert ok[("R4", "V1")] is True
    assert ok[("R4", "V7")] is False
    assert ok[("R4", "V2")] is False  # absent
    assert ok[("R5", "n_violations")] is False  # 1
    assert ok[("R5", "p2a")] is True
    assert ok[("R5", "triangle")] is False  # 0.0 is a float, not the integer 0
    assert ok[("R5", "A_le_B")] is False  # absent


# Robustness block.
def test_robustness_v3_keys_classify() -> None:
    """Make sure that each leaf of the v3 robustness block is classified.

    Its keys are read from ``experiments._variant_summary`` and
    ``_perturbation_scale_variant`` and typed here.
    """
    variant = {
        "H1b": {
            "CP": {"slope": 1.0, "ci": [0.5, 1.5], "n_floored": 0},
            "PLP": {
                "slope": 1.0,
                "ci": [0.5, 1.5],
                "n_floored": 0,
                "n_failed_resamples": 0,
            },
            "pass": True,
            "threshold": [0.8, 1.2],
            "n_states": 10,
            "verdict": "pass",
            "reason": None,
            "n_excluded_nonfinite": 0,
        },
        "H2a_median_range": 0.1,
        "H2a_partial_corr_zero": 0.1,
        "H2a_partial_corr_interior": 0.1,
        "A4_vs_A2_relative": -0.5,
        "A4_over_A3": 0.9,
        "A5_regret_ratio": 1.1,
        "chosen_K": 4,
        "mse_href": {
            "A*": 0.1,
            "A0": 0.2,
            "A1": 0.3,
            "A2": 0.4,
            "A3": 0.5,
            "A4": 0.6,
            "A4o": 0.7,
            "A5": 0.8,
        },
    }
    fin = {
        "scale_times_rho": 1.0,
        "H2a_partial_corr_zero_fin": 0.1,
        "H2a_partial_corr_interior_fin": 0.2,
        "ci_zero": [0.0, 1.0],
        "ci_interior": [0.0, 1.0],
        "corr_fin_vs_linear": 0.99,
    }
    new = {
        "robustness": {
            "lorenz63": {
                "base": variant,
                "D=5": variant,
                "k=5": variant,
                "misspec=0.05": variant,
                "misspec=0.1": variant,
                "Lambda_fin(eps=1rho)": fin,
                "D=10": {"error": "x"},
            }
        }
    }
    _, _, res = sides({}, new)
    status = {cp.show(r.path): r.status for r in res}
    assert (
        status["robustness/lorenz63/base/H1b/CP/slope"] == "FAIL-new-only"
    )  # v1 has it: unchanged
    assert status["robustness/lorenz63/D=10/error"] == "ALERT"
    assert (
        status["robustness/lorenz63/Lambda_fin(eps=1rho)/ci_zero/[0]"] == "new"
    )
    assert status["robustness/lorenz63/base/H2a_partial_corr_zero"] == "new"
    assert status["robustness/lorenz63/base/mse_href/A5"] == "changed-new-only"


def test_r7_a_missing_regret_or_oracle_leaf_is_a_finding() -> None:
    """Make sure that a regret or A* leaf absent on one side is a finding.

    The branch-B direction rule and N5 hold "at every horizon", so the
    absence is a structure finding. Changed rules without a direction stay
    informational.
    """
    old = {
        "systems": {
            "lorenz63": {
                "scores": {
                    "A0": {"regret": {"1LT": 1.0, "2LT": 2.0}},
                    "A*": {"regret": {"1LT": 0.5}},
                }
            }
        }
    }
    new = {
        "systems": {
            "lorenz63": {
                "scores": {
                    "A0": {"regret": {"1LT": 1.5}},
                    "A*": {"regret": {"1LT": 0.0, "2LT": 0.0}},
                }
            }
        }
    }
    status = {cp.show(r.path): r for r in sides(old, new)[2]}
    assert (
        status["systems/lorenz63/scores/A0/regret/2LT"].status
        == "FAIL-direction-missing"
    )
    assert (
        status["systems/lorenz63/scores/A*/regret/2LT"].status
        == "FAIL-direction-missing"
    )
    assert all(
        r.is_finding
        for k, r in status.items()
        if r.status == "FAIL-direction-missing"
    )
    assert status["systems/lorenz63/scores/A0/regret/1LT"].status == "changed"


def test_r8_d1_report_prints_the_reference_path_and_sha256(tmp_path) -> None:
    """Make sure that the D1 section names the reference file and its hash.

    The test computes the SHA-256 with ``hashlib``, not with the tool.
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0030)
    reference = old_tree()
    reference["systems"]["lorenz63"]["context"]["lambda_max"] = 0.9056 + 0.0030
    done, report = run_cli_with(tmp_path, old, new, reference=reference)
    assert done.returncode == 0, done.stdout + done.stderr
    ref = tmp_path / "ref.json"
    text = report.read_text()
    assert f"D1 reference run (the v1 code run locally): {ref}" in text
    assert f"- sha256: {hashlib.sha256(ref.read_bytes()).hexdigest()}" in text


def test_r10_delay_change_keeps_core_estimators_comparable() -> None:
    """Make sure that a delay change keeps the core estimators comparable.

    In branch D, the tool compares the core estimators of the two sides
    under a role name. The delay and embedding dimension of each side do not
    matter. The old delay is 3 and the new delay is 2, as for Rossler. The
    old run also has the key (7, 2) of the removed delay/2 variant.
    """
    old_tree = {
        "systems": {"rossler": {"context": {"delay": 3, "embed_dim": 7}}},
        "estimators": {
            "('rossler', 7, 3, 0.01)": {"chosen_width": 64, "seconds": 1.0},
            "('rossler', 7, 2, 0.01)": {"chosen_width": 32, "seconds": 1.0},
            "('rossler', 5, 3, 0.01)": {"chosen_width": 64, "seconds": 1.0},
        },
    }
    new_tree = {
        "systems": {"rossler": {"context": {"delay": 2, "embed_dim": 7}}},
        "estimators": {
            "('rossler', 7, 2, 0.01)": {"chosen_width": 64, "seconds": 2.0},
            "('rossler', 5, 3, 0.01)": {"chosen_width": 64, "seconds": 2.0},
        },
    }
    old, new, _ = cp.load_sides(old_tree, new_tree)
    status = {
        cp.show(r.path): r.status
        for r in cp.compare_leaves(old, new)
        if r.path[0] == "estimators"
    }
    assert status == {
        "estimators/('rossler', core, core, 0.01)/chosen_width": "equal",
        "estimators/('rossler', core, core, 0.01)/seconds": "timing",
        "estimators/delay2-variant:('rossler', 7, 2, 0.01)/chosen_width": (
            "removed"
        ),
        "estimators/delay2-variant:('rossler', 7, 2, 0.01)/seconds": "removed",
        "estimators/('rossler', 5, 3, 0.01)/chosen_width": "equal",
        "estimators/('rossler', 5, 3, 0.01)/seconds": "timing",
    }
    assert not any(s.startswith("FAIL") for s in status.values())


@pytest.mark.parametrize("single", ["A1", "A0"])
def test_h2c_verdict_keys_of_the_part_are_new_for_any_best_single(
    single,
) -> None:
    """Make sure that the H2c verdict keys are new for each best single.

    The best single of the pilot is A1, and that of the smoke run is A0. The
    verdict keys of the part are new in v3 for each chosen single. The A1
    pilot output failed with these three keys unclassified.
    """
    for key in ("n_failed_resamples", "reason", "verdict"):
        rule = cp.TABLE.classify(p(f"systems/chua/H2c/A4_minus_{single}/{key}"))
        assert (rule.cls, rule.sub) == ("new", "WU-0002.8, .9, .11"), (
            single,
            key,
        )
    # The v1 statistics of the A1 part stay unchanged (conditional). The A0
    # part is new throughout.
    mean = cp.TABLE.classify(p(f"systems/chua/H2c/A4_minus_{single}/mean"))
    assert mean.cls == ("unchanged" if single == "A1" else "new")
    assert (
        cp.TABLE.classify(p("systems/chua/H2c/A4_minus_A3/verdict")).cls
        == "new"
    )  # generic


def test_r9_a_system_delay_of_two_is_not_the_removed_variant() -> None:
    """Make sure that delay 2 is the removed variant only if not the own delay.

    An estimator key with delay 2 is the removed ``delay/2`` variant only if
    the context delay of the system is not 2. The average mutual
    information (AMI) delay of Rossler is 3 in the pilot, but it can become
    2 in branch D.
    """
    key = "('rossler', 7, 2, 0.01)"

    def classes(own_delay: int) -> dict:
        """Return the class and status of each leaf for an own delay."""
        tree = {
            "systems": {
                "rossler": {"context": {"delay": own_delay, "embed_dim": 7}}
            },
            "estimators": {key: {"chosen_width": 64, "seconds": 1.0}},
        }
        old, new, _ = cp.load_sides(tree, tree)
        return {
            cp.show(r.path): (r.rule.cls, r.status)
            for r in cp.compare_leaves(old, new)
        }

    # Delay 2 is not the system's own: the removed variant (also on the new
    # side).
    own3 = classes(3)
    assert own3[
        "estimators/delay2-variant:('rossler', 7, 2, 0.01)/chosen_width"
    ] == ("removed", "FAIL-removed-rule-new-present")
    own2 = classes(
        2
    )  # delay 2 is the system's own: a core estimator, unchanged
    assert own2["estimators/('rossler', core, core, 0.01)/chosen_width"] == (
        "unchanged",
        "equal",
    )
    assert own2["estimators/('rossler', core, core, 0.01)/seconds"] == (
        "timing",
        "timing",
    )
    old_only, _, _ = cp.load_sides(
        {
            "systems": {"rossler": {"context": {"delay": 3}}},
            "estimators": {key: {"chosen_width": 64}},
        },
        {},
    )
    res = cp.compare_leaves(old_only, {})
    assert [r.status for r in res if r.path[0] == "estimators"] == ["removed"]


# Interval levels. Each v1 interval leaf of the pilot (one for each kind)
# maps to its expected level.
V1_INTERVAL_PATHS = {
    "systems/lorenz63/H2a/range_ci/[0]": PRIMARY,  # analysis.py l. 369-370
    "systems/lorenz63/H2a/partial_ci/[1]": PRIMARY,  # l. 378
    "systems/lorenz63/H2b/noise/ci/[0]": PRIMARY,  # l. 435-436
    # l. 448-449 (not in the plan's list)
    "systems/lorenz63/H2b/library/0.01/ci/[1]": PRIMARY,
    "systems/lorenz63/H1a/ci/[0]": 0.95,  # l. 57 (V7)
    "systems/lorenz63/H1b/by_noise/0.01/ci_inverse_dim/[1]": 0.95,  # l. 109
    "systems/lorenz63/H1c/CP/ci/[0]": 0.95,  # l. 152
    "systems/lorenz63/H1c/PLP/ci/[1]": 0.95,
    "systems/lorenz63/H1d/CP/ci/[0]": 0.95,  # l. 193
    "systems/lorenz63/H1f/deployable/logit_w/ci/[0]": 0.95,  # l. 317
    "systems/lorenz63/H1f/oracle/log_horizon/ci/[1]": 0.95,
    "systems/lorenz63/H2c/A4_minus_A1/ci/[0]": 0.95,  # l. 485
    "systems/lorenz63/H2c/A4_minus_A2/ci/[1]": 0.95,
    "systems/lorenz63/H2d/ci/[0]": 0.95,  # l. 513
    "robustness/lorenz63/base/H1c/CP/ci/[0]": 0.95,  # via h1c_seed_amplifier
    # experiments.py l. 299 (default)
    "robustness/rossler/Lambda_fin(eps=3rho)/ci/[1]": 0.95,
}


def test_t8_interval_levels_of_the_v1_leaves() -> None:
    """Make sure that primary intervals have level 1 - 0.05/3, others 0.95.

    The levels are typed from the v1 code.
    """
    for text, level in V1_INTERVAL_PATHS.items():
        rule = cp.TABLE.classify(cp.transform_v1(p(text)))
        assert rule.level == level, text


def test_t8_every_pilot_interval_leaf_has_a_level_and_only_those() -> None:
    """Make sure that only the interval leaves of the pilot file have a level.

    A leaf is an interval leaf if and only if it is an item of a list under a
    key named ``ci``, ``range_ci``, ``partial_ci`` or ``ci_inverse_dim`` (the
    file's own naming, independent of the table). Its rule must carry a level:
    1
    - 0.05/3 for the H2a ``range_ci`` and ``partial_ci``, the H2b ``noise.ci``
      and the H2b ``library.<rho>.ci`` (v1 code, typed), else 0.95. No other
      leaf may carry a level. Excepted: intervals inside a wholly removed group
      (the shift experiment, transfer, Lorenz-96, the ``delay/2`` variant:
      rules ending in ``/**``), which are never compared, so no level is
      needed.
    """
    interval_keys = {"ci", "range_ci", "partial_ci", "ci_inverse_dim"}
    primary_keys = {
        ("H2a", "range_ci"),
        ("H2a", "partial_ci"),
        ("H2b", "noise", "ci"),
    }
    n_interval = n_primary = 0
    for path in cp.flatten(json.loads(PILOT.read_text())):
        rule = cp.TABLE.classify(cp.transform_v1(path))
        is_interval = (
            len(path) > 1
            and path[-1].startswith("[")
            and path[-2] in interval_keys
        )
        if rule.cls == "removed" and rule.pattern.endswith("/**"):
            assert rule.level is None
            continue
        if not is_interval:
            assert rule.level is None, cp.show(path)
            continue
        key = path[2:-1] if path[0] == "systems" else ()
        primary = key in primary_keys or (
            len(key) == 4 and key[:2] == ("H2b", "library") and key[3] == "ci"
        )
        assert rule.level == (PRIMARY if primary else 0.95), cp.show(path)
        n_interval += 1
        n_primary += primary
    # 3 systems x (2 + 2 + 2 + 2 x 2 library rho) primary leaves; the rest at
    # 0.95.
    assert n_primary == 3 * (2 + 2 + 2 + 4)
    assert n_interval > n_primary


# The full pilot file.
def test_t9_every_pilot_leaf_matches_exactly_one_rule() -> None:
    """Make sure that each leaf of ``pilot_results_v1.json`` has one rule.

    The file loads and transforms with no collision of two leaves. Each of
    its 11 540 leaves matches exactly one rule.
    """
    tree = json.loads(PILOT.read_text())
    leaves = cp.flatten(tree)
    assert len(leaves) == 11540  # counted by the plan (and by a separate walk)
    moved = {}
    for path in leaves:
        target = cp.transform_v1(path)
        assert target not in moved, cp.show(target)
        moved[target] = path
    assert len(moved) == 11540
    for path in moved:
        assert len(cp.TABLE.matches(path)) == 1, cp.show(path)
    old, new, n_prov = cp.load_sides(tree, {})
    assert len(old) == 11540 and new == {} and n_prov == 0


def test_t9_spot_classifications_from_the_sub_task_logs() -> None:
    """Make sure that hand-picked v1 leaves get the expected classes.

    The expected classes come from the logs of the sub-tasks and the plan
    table.
    """
    expect = (
        {  # v1 path (a ``/`` inside a key is written %2F) -> (group, sub-task)
            "systems/lorenz63/context/lambda_max": ("unchanged", ""),
            "systems/chua/scores/A0/mse/1LT": ("unchanged", ""),
            "systems/chua/scores/A0/regret/1LT": ("changed", "WU-0002.3"),
            "systems/chua/scores/A*/regret/4LT": ("changed", "WU-0002.3"),
            "systems/chua/km_curves/A5/[3]": ("changed", "WU-0002.3"),
            "systems/chua/km_curves/A4f/[3]": ("removed", "WU-0002.1"),
            "systems/rossler/shift/core_ratio/A2": ("removed", "WU-0002.1"),
            "systems/rossler/H1c/PLP/slope": ("unchanged", ""),
            "systems/rossler/H1b/by_noise/0.01/fitted_inverse_dim": (
                "changed",
                "WU-0002.4",
            ),
            "systems/rossler/H1e/spearman/noise_sensitivity": ("unchanged", ""),
            "systems/rossler/H1f/oracle/logit_w/delta_r2": (
                "removed",
                "WU-0002.6",
            ),
            "systems/rossler/H1f/oracle/log_horizon/delta_r2": (
                "unchanged",
                "",
            ),
            "systems/rossler/H2a/median_range_unrestricted": ("unchanged", ""),
            "systems/rossler/H2a/median_range": ("changed", "WU-0002.6"),
            "systems/rossler/H2b/noise/mean_state_spearman": ("unchanged", ""),
            "systems/rossler/H2b/library/0.01/pass": ("removed", "WU-0002.7"),
            "systems/rossler/H2c/best_single": ("changed", "WU-0002.8"),
            "systems/rossler/H2e/max_gain_lyapunov": ("unchanged", ""),
            "systems/rossler/H3c/horizon_tree_importance/lambda_tilde": (
                "changed",
                "WU-0002.8",
            ),
            "systems/rossler/H3b/p_eff": ("removed", "WU-0002.8"),
            "systems/rossler/H3b/realized_K/5": ("unchanged", ""),
            "systems/rossler/H3b/regret_ratio_by_K/5": ("changed", "WU-0002.3"),
            "systems/rossler/validation/gate/gate_pass": (
                "changed",
                "WU-0002.10",
            ),
            "config/regime_max_primary": ("changed", "WU-0002.3"),
            "config/transfer_targets/[0]": ("removed", "WU-0002.1"),
            "transfer/lorenz96/pass": ("removed", "WU-0002.1"),
            "verdicts/H3b/verdict": ("removed", "WU-0002.2, .9"),
            "verdicts/H3c/verdict": ("changed", "WU-0002.9"),
            "estimators/('lorenz96', 7, 5, 0.01)/chosen_width": (
                "removed",
                "WU-0002.1",
            ),
            "estimators/('lorenz63', 7, 5, 0.01)/chosen_width": (
                "unchanged",
                "",
            ),
            "estimators/('lorenz63', 7, 5, 0.01)/seconds": ("timing", ""),
            "robustness/lorenz63/delay%2F2/chosen_K": ("removed", "WU-0002.1"),
            "robustness/lorenz63/D=5/H1c/PLP/slope": ("unchanged", ""),
            "robustness/lorenz63/D=5/A5_regret_ratio": ("changed", "WU-0002.3"),
            "seconds": ("timing", ""),
        }
    )
    for text, (group, sub) in expect.items():
        rule = cp.TABLE.classify(cp.transform_v1(p(text)))
        assert (rule.cls, rule.sub) == (group, sub), text


def test_chain_tags_follow_the_plan_paragraph_on_bitwise_chains() -> None:
    """Make sure that the chain tags follow the plan paragraph on chains.

    The plan paragraph "Expected bitwise" names the chains:

    * the context is dynamics;
    * V1, V2, V5 and V6 are fixtures;
    * the A0 scores and km_curves, V3 and the analog proxy are the CP chain;
    * A1 to A5, V7, H2*, H3* and the weight profile follow the network chain
      (psi, A3, Levenberg-Marquardt).
    """

    def chain(text: str) -> str:
        """Return the chain tag of a v1 path."""
        return cp.TABLE.classify(cp.transform_v1(p(text))).chain

    assert chain("systems/lorenz63/context/delay") == "dynamics"
    assert chain("systems/lorenz63/context/lambda_max") == "dynamics"
    assert chain("systems/lorenz63/validation/km_max_abs_dev") == "fixture"
    assert chain("systems/lorenz63/validation/cp_median_vpt_lyapunov") == "cp"
    assert chain("systems/lorenz63/scores/A0/mse/1LT") == "cp"
    assert chain("systems/lorenz63/km_curves/A0/[7]") == "cp"
    # The plan calls the analog proxy a CP-chain leaf. But the proxy is fit
    # on the estimated nu (allocation.py:123), so it follows the network
    # chain.
    assert chain("systems/lorenz63/fitted/analog_proxy/slope") == "network"
    assert chain("systems/lorenz63/H1c/CP/slope") == "cp"
    assert chain("systems/lorenz63/H1d/CP/median_ratio") == "cp"
    assert chain("systems/lorenz63/H1d/CP/n_states") == "cp"
    assert chain("systems/lorenz63/H1c/PLP/slope") == "network"
    assert chain("robustness/lorenz63/base/H1c/CP/ci/[0]") == "cp"
    assert (
        chain("robustness/lorenz63/Lambda_fin(eps=1rho)/corr_fin_vs_linear")
        == "oracle"
    )
    assert chain("systems/lorenz63/scores/A3/mse/1LT") == "network"
    assert (
        chain("systems/lorenz63/scores/A0/agreement_href") == "network"
    )  # needs the PLP errors
    assert chain("systems/lorenz63/weight_profile/median/[0]") == "network"
    assert chain("systems/lorenz63/H1a/median_slope") == "network"  # V7
    assert (
        chain("estimators/('lorenz63', 7, 5, 0.01)/chosen_width") == "network"
    )


# Imports and side effects of the tool.
def test_t10_tool_imports_only_the_standard_library() -> None:
    """Make sure that the tool imports only the standard library.

    Each import is in ``sys.stdlib_module_names``. The one import from
    ``lpcstudy`` is ``from lpcstudy import leaves``, and ``leaves`` itself
    imports only the standard library.
    """
    tree = ast.parse(TOOL.read_text())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            if node.module == "lpcstudy":
                assert [a.name for a in node.names] == ["leaves"]
                continue
            modules.add((node.module or "").split(".")[0])
    assert modules, "no imports found"
    assert modules <= set(sys.stdlib_module_names), sorted(
        modules - set(sys.stdlib_module_names)
    )
    assert "lpcstudy" not in modules
    leaves_tree = ast.parse((ROOT / "lpcstudy" / "leaves.py").read_text())
    leaves_modules = {
        (node.module or "").split(".")[0]
        for node in ast.walk(leaves_tree)
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(leaves_tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert leaves_modules <= set(sys.stdlib_module_names), leaves_modules


def test_tool_is_executable_and_has_no_randomness() -> None:
    """Make sure that the script is executable and uses no random source.

    The tool only reads.
    """
    import os

    assert os.access(TOOL, os.X_OK)
    source = TOOL.read_text()
    assert not re.search(r"default_rng|random\.|PRNGKey|make_rng", source)


# Platform record and context digests.
DIGEST_KEYS = (
    "state_mean_digest",
    "cov_digest",
    "whiten_digest",
    "unwhiten_digest",
)


def digest_context(**changes) -> dict:
    """Return the fixture context and the four digests of ``context_record``.

    The digests are hand-typed strings.
    """
    digests = {
        key: hashlib.sha256(key.encode()).hexdigest() for key in DIGEST_KEYS
    }
    return {**CONTEXT, **digests, **changes}


GUARD_LEAVES = (
    "lyapunov_orbit_max_abs",
    "trajectory_max_abs/statistics",
    "trajectory_max_abs/main",
    "trajectory_max_abs/estimator",
)


def guard_context(**changes) -> dict:
    """Return the fixture context and the four orbit-guard leaves.

    The leaves are those of ``build_context``, hand-typed.
    """
    return {
        **CONTEXT,
        "lyapunov_orbit_max_abs": 19.27,
        "trajectory_max_abs": {
            "statistics": 19.5,
            "main": 19.4,
            "estimator": 18.9,
        },
        **changes,
    }


def test_v3_the_four_orbit_guard_leaves_are_new_and_everything_classifies() -> (
    None
):
    """Make sure that the four orbit-guard leaves are ``new`` (chain dynamics).

    The orbit guard detects orbits that diverge. Reference: the plan (rule
    ``new``, chain ``dynamics``), decided by hand. The old side never has
    the leaves. So each is ``new`` with that rule, no leaf is unclassified,
    and the other leaves keep the statuses of the trees without them. Exact.
    """
    new = new_tree()
    new["systems"]["lorenz63"]["context"] = guard_context()
    _, _, results = sides(old_tree(), new)
    found = by_path(results)
    for leaf in GUARD_LEAVES:
        row = found[f"systems/lorenz63/context/{leaf}"]
        assert (
            row.status == "new"
            and row.rule.cls == "new"
            and row.rule.chain == "dynamics"
        )
        assert row.rule.sub == "WU-0002.11c" and row.rule.item == "DEF-0015"
    plain = by_path(sides(old_tree(), new_tree())[2])
    assert {k: v.status for k, v in found.items() if "max_abs" not in k} == {
        k: v.status for k, v in plain.items()
    }


@pytest.mark.parametrize(
    "changes, branch",
    [
        ({}, "B"),  # identical context
        ({"obs_scale": 2.0 * (1.0 + 5e-13)}, "N"),  # within 1e-12 relative
        ({"lambda_max": math.nextafter(0.9056, 1.0)}, "D"),  # one ulp
    ],
)
def test_v3_branch_selection_is_unchanged_by_the_guard_leaves(
    changes, branch
) -> None:
    """Make sure that the orbit-guard leaves do not change the branch.

    Reference: the branch-selection fixtures for B, N and D, decided by hand
    in the branch-selection tests. The old side never has the leaves, and
    the rule reads only the context paths of the old side. Exact.
    """
    old = {"systems": {"lorenz63": {"context": dict(CONTEXT)}}}
    results = []
    for context in ({**CONTEXT, **changes}, guard_context(**changes)):
        new = {"systems": {"lorenz63": {"context": context}}}
        old_l, new_l, res = sides(old, new)
        results.append(cp.select_branch(res, old_l, new_l))
    assert results[0] == results[1] and results[0][0] == branch


def platform_block(
    model: str = "Test CPU",
    cores: tuple[str | None, ...] = ("Haswell", "Haswell"),
    coretype: str | None = None,
) -> dict:
    """Build a hand-made provenance block with the keys that the tool reads.

    The keys are those of ``provenance.collect``.
    """
    libs = [
        {
            "library": f"lib{i}.so",
            "corename": name,
            "config": "c",
            "error": None,
        }
        for i, name in enumerate(cores)
    ]
    return {
        "commit": "abc1234",
        "dirty": False,
        "env": {
            "LPC_THREADS": "8",
            "NPROC": "8",
            "OPENBLAS_CORETYPE": coretype,
        },
        "cpu": {
            "model": model,
            "source": "/proc/cpuinfo",
            "isa": [],
            "error": None,
        },
        "blas": {"libraries": libs, "error": None},
    }


def test_a10_the_four_digest_leaves_are_new_and_everything_classifies() -> None:
    """Make sure that the four context digests leave no leaf unclassified.

    Reference: the plan (rule ``new``), with the statuses decided by hand.
    The four digest leaves are ``new``, because the old side never has them.
    The other leaves keep the statuses of the same trees without the
    digests. Exact.
    """
    new = new_tree()
    new["systems"]["lorenz63"]["context"] = digest_context()
    _, _, results = sides(old_tree(), new)
    found = by_path(results)
    for key in DIGEST_KEYS:
        row = found[f"systems/lorenz63/context/{key}"]
        assert row.status == "new" and row.rule.cls == "new"
        assert row.rule.sub == "WU-0001.6" and row.rule.item == "DEF-0024"
    plain = by_path(sides(old_tree(), new_tree())[2])
    assert {
        k: v.status for k, v in found.items() if not k.endswith(DIGEST_KEYS)
    } == {k: v.status for k, v in plain.items()}


@pytest.mark.parametrize(
    "changes, branch",
    [
        ({}, "B"),  # identical context
        ({"obs_scale": 2.0 * (1.0 + 5e-13)}, "N"),  # within 1e-12 relative
        ({"lambda_max": math.nextafter(0.9056, 1.0)}, "D"),  # one ulp
    ],
)
def test_a10_branch_selection_is_unchanged_by_the_digests(
    changes, branch
) -> None:
    """Make sure that the digest leaves do not change the branch.

    Reference: the branch-selection fixtures for B, N and D, decided by hand
    in the branch-selection tests. The old side never has digests. The rule
    reads only the context paths of the old side (strings, never ``int``).
    Exact.
    """
    old = {"systems": {"lorenz63": {"context": dict(CONTEXT)}}}
    results = []
    for context in ({**CONTEXT, **changes}, digest_context(**changes)):
        new = {"systems": {"lorenz63": {"context": context}}}
        old_l, new_l, res = sides(old, new)
        results.append(cp.select_branch(res, old_l, new_l))
        assert type(new_l[p("systems/lorenz63/context/delay")]) is int
    assert results[0] == results[1] and results[0][0] == branch


def test_a10_platform_mismatch_needs_both_sides_and_a_difference() -> None:
    """Make sure that the platform line appears if and only if the hosts differ.

    The hosts differ when the CPU model or an OpenBLAS corename differs.
    Reference: hand-made records (the text of the plan). Equal platforms, a
    missing side, and a differing ``OPENBLAS_CORETYPE`` alone give ``None``.
    Exact string.
    """
    rec = cp.platform_record
    base = {"provenance": platform_block()}
    line = (
        "platform differs (DEF-0024): cross-host differences in the cp, oracle "
        "and fixture "
        "chains are expected"
    )
    assert (
        cp.platform_mismatch(rec(base), rec({"provenance": platform_block()}))
        is None
    )
    assert (
        cp.platform_mismatch(
            rec(base), rec({"provenance": platform_block(model="Other")})
        )
        == line
    )
    assert (
        cp.platform_mismatch(
            rec(base),
            rec(
                {"provenance": platform_block(cores=("Haswell", "Sandybridge"))}
            ),
        )
        == line
    )
    assert (
        cp.platform_mismatch(
            rec(base), rec({"provenance": platform_block(coretype="Haswell")})
        )
        is None
    )
    assert cp.platform_mismatch(rec(base), rec({"systems": {}})) is None
    assert (
        cp.platform_mismatch(rec({"systems": {}}), rec({"systems": {}})) is None
    )
    assert (
        cp.platform_mismatch(rec(base), rec({"provenance": {"commit": "x"}}))
        is None
    )


def test_a10_platform_section_shows_each_side_or_not_recorded(tmp_path) -> None:
    """Make sure that the Platform section has the new, old and reference rows.

    Reference: hand-made trees and the text of the plan. The new run is
    recorded, the old side has no provenance block (the v1 pilot), and the
    reference (a local v1 run) has none either. The mismatch line is absent
    because only one side is recorded. Exact strings.
    """
    new = new_tree()
    new["provenance"] = platform_block(
        model="Test CPU",
        cores=("Haswell", "Sandybridge"),
        coretype="Sandybridge",
    )
    done, report = run_cli_with(tmp_path, old_tree(), new, reference=old_tree())
    assert done.returncode == 0, done.stdout + done.stderr
    lines = report.read_text().splitlines()
    start = lines.index("## Platform")
    section = lines[start : lines.index("## Branch")]
    assert (
        "| new run | Test CPU | Haswell, Sandybridge | Sandybridge |" in section
    )
    assert (
        "| old (v1 pilot) | not recorded (no provenance block) |  |  |"
        in section
    )
    assert (
        "| reference (local v1 run) | not recorded (no provenance block) |  |  "
        "|" in section
    )
    assert not any("platform differs" in x for x in section)


def test_a10_platform_section_without_a_reference_omits_that_row(
    tmp_path,
) -> None:
    """Make sure that without ``--reference`` the section has two rows.

    The rows are the new and the old run. The section flags a block without
    cpu or blas keys.

    Reference: hand-made trees (the fixture new tree has a provenance block
    without the platform keys). Exact.
    """
    done, report = run_cli_with(tmp_path, old_tree(), new_tree())
    assert done.returncode == 0
    text = report.read_text()
    assert (
        "| new run | not recorded (no platform keys in the provenance block) | "
        " |  |" in text
    )
    assert (
        "| old (v1 pilot) | not recorded (no provenance block) |  |  |" in text
    )
    assert "reference (local v1 run)" not in text


def test_a10_a_recorded_old_side_with_another_platform_prints_the_line(
    tmp_path,
) -> None:
    """Make sure that two recorded, different platforms print the line.

    Reference: hand-made trees passed through ``platform_record`` and
    ``platform_rows``. The old side of the command line cannot carry a
    provenance block (``load_sides`` rejects it). So the test calls the pair
    function directly, not ``compare_files``. Exact.
    """
    new = {"provenance": platform_block(model="A")}
    old = {"provenance": platform_block(model="B")}
    rows, notes = cp.platform_rows(
        {"new": cp.platform_record(new), "old": cp.platform_record(old)}
    )
    assert rows[0][:2] == ("new run", "A") and rows[1][:2] == (
        "old (v1 pilot)",
        "B",
    )
    assert notes == [
        "new run against old (v1 pilot): platform differs (DEF-0024): "
        "cross-host "
        "differences in the cp, oracle and fixture chains are expected"
    ]


def test_a10_platform_provenance_changes_no_status_branch_or_exit_code(
    tmp_path,
) -> None:
    """Make sure that the platform record changes no status, branch or exit.

    Two runs that differ only in ``provenance.cpu`` and ``blas`` compare
    identically.

    Reference: two command-line runs on the same trees except the new side's
    provenance block (a Haswell host against a Sandybridge host). The per-leaf
    JSON files (path, group, status) are equal, the exit codes are equal, and
    the reports differ only in the Platform section. Exact.
    """
    outcomes = []
    for index, block in enumerate(
        (platform_block(), platform_block(model="Other", cores=("A", "B")))
    ):
        new = new_tree()
        new["provenance"] = block
        directory = tmp_path / str(index)
        directory.mkdir()
        done, report, leaves = run_cli(directory, old_tree(), new)
        rows = [
            {k: r[k] for k in ("path", "group", "status")}
            for r in json.loads(leaves.read_text())
        ]
        branch = next(
            x
            for x in report.read_text().splitlines()
            if x.startswith("- branch:")
        )
        outcomes.append((done.returncode, rows, branch))
    assert outcomes[0] == outcomes[1]
    texts = []
    for index in (0, 1):
        lines = (tmp_path / str(index) / "report.md").read_text().splitlines()
        start, end = lines.index("## Platform"), lines.index("## Branch")
        # The sha256 of new.json differs because the file differs. Nothing
        # else can differ.
        kept = [
            x
            for x in lines[:start] + lines[end:]
            if not x.startswith("- sha256 new:")
        ]
        texts.append(kept)
        assert lines[start:end] != []
    assert texts[0] == texts[1]


def test_r1_two_unknown_platforms_are_not_the_same_platform() -> None:
    """Make sure that two unknown platforms are not called the same platform.

    A side that is recorded but not determinate gets "platform not
    determinable", not silence.

    Reference: hand-written expected strings. Two sides with model "unknown"
    and corenames ``["unknown", "unknown"]`` (or no libraries) compare equal as
    values, but the rule must not call them the same platform. A failed BLAS
    probe, an unknown model with a read error, an empty library list, and a
    library without a corename each make a record indeterminate. A side that is
    not recorded does not (it has its own row). No status, branch or exit code
    is involved. Exact.
    """

    def unknown(**changes) -> dict:
        """Return a provenance block with an unknown CPU model."""
        block = platform_block(model="unknown", cores=(None, None))
        block["cpu"].update(source="none", error="FileNotFoundError: gone")
        block.update(changes)
        return {"provenance": block}

    first, second = cp.platform_record(unknown()), cp.platform_record(unknown())
    assert first["recorded"] and first["determinate"] is False
    assert (
        first["why"] == "CPU model unknown (FileNotFoundError: gone); "
        "lib0.so corename unknown; lib1.so corename unknown"
    )
    line = cp.platform_mismatch(first, second, ("new run", "old"))
    assert line == (
        "platform not determinable (new run: CPU model unknown "
        "(FileNotFoundError: gone); "
        "lib0.so corename unknown; lib1.so corename unknown; old: CPU model "
        "unknown "
        "(FileNotFoundError: gone); lib0.so corename unknown; lib1.so corename "
        "unknown)"
    )
    good = cp.platform_record({"provenance": platform_block()})
    assert good["determinate"] is True and good["why"] == ""
    # One indeterminate side is enough. The other side can be determinate
    # or not recorded.
    assert cp.platform_mismatch(good, first, ("a", "b")).startswith(
        "platform not determinable (b: "
    )
    assert cp.platform_mismatch(
        cp.platform_record({}), first, ("a", "b")
    ).startswith("platform not determinable (b: ")
    failed = cp.platform_record(
        unknown(blas={"libraries": [], "error": "OSError: no maps"})
    )
    assert "BLAS probe failed (OSError: no maps)" in failed["why"]
    empty = cp.platform_record(
        {
            "provenance": {
                **platform_block(),
                "blas": {"libraries": [], "error": None},
            }
        }
    )
    assert (
        empty["determinate"] is False
        and empty["why"] == "no OpenBLAS library mapped"
    )


def test_r1_the_not_determinable_line_reaches_the_report_and_changes_nothing(
    tmp_path,
) -> None:
    """Make sure that an indeterminate new side prints the line, and no more.

    The line is under the Platform section only.

    Reference: two command-line runs on the same trees, the new provenance
    block determinate in one and indeterminate (model "unknown") in the other.
    The exit code, per-leaf statuses and branch are the same; the indeterminate
    report has the line, the other does not. Exact.
    """
    outcomes = []
    for index, block in enumerate(
        (platform_block(), platform_block(model="unknown"))
    ):
        new = new_tree()
        new["provenance"] = block
        directory = tmp_path / str(index)
        directory.mkdir()
        done, report, leaves = run_cli(directory, old_tree(), new)
        statuses = [
            (r["path"], r["status"]) for r in json.loads(leaves.read_text())
        ]
        outcomes.append((done.returncode, statuses, report.read_text()))
    assert outcomes[0][:2] == outcomes[1][:2]
    assert "platform not determinable" not in outcomes[0][2]
    assert (
        "- new run against old (v1 pilot): platform not determinable (new run: "
        "CPU model unknown)" in outcomes[1][2].splitlines()
    )


def test_r5_a_failed_probe_is_not_a_value_in_the_platform_row() -> None:
    """Make sure that a failed probe shows as a failure in the platform row.

    The table cells of a recorded side show the failure, not "none mapped"
    or a bare unknown.

    Reference: hand-written expected rows. A failed BLAS probe gives ``probe
    failed (<error>)``. A library with an error gives ``unknown (<error>)``. An
    unknown model shows the read error (or the source when there is none). A
    working probe with no library says ``none mapped``. The comparison fields
    (``model``, ``corenames``) are unchanged. Exact.
    """
    block = platform_block(model="unknown", cores=("Haswell", None))
    block["cpu"].update(source="none", error="FileNotFoundError: gone")
    block["blas"]["libraries"][1]["error"] = "AttributeError: no symbol"
    rows, _ = cp.platform_rows(
        {"new": cp.platform_record({"provenance": block})}
    )
    assert rows == [
        (
            "new run",
            "unknown (FileNotFoundError: gone)",
            "Haswell, unknown (AttributeError: no symbol)",
            "unset",
        )
    ]
    block["blas"] = {"libraries": [], "error": "OSError: no maps"}
    rows, _ = cp.platform_rows(
        {"new": cp.platform_record({"provenance": block})}
    )
    assert rows[0][2] == "probe failed (OSError: no maps)"
    block["blas"] = {"libraries": [], "error": None}
    block["cpu"].update(error=None)
    rows, _ = cp.platform_rows(
        {"new": cp.platform_record({"provenance": block})}
    )
    assert rows == [
        ("new run", "unknown (source none)", "none mapped", "unset")
    ]


# Mode --redrawn-states: the run draws new start states from the seed.
START_LEAVES = {
    "start_index": {"main": 165362, "estimator": 199474},
    "start_state": {
        "main": [-13.1, -14.4, 31.9],
        "estimator": [-13.5, -13.1, 34.0],
    },
}


RF_COMMON = {
    "config": {"n_oracle_draws": 200, "n_test_sweep": 300},
    "scores_star": {"agreement_href": 1.0},
    "validation": {
        "convergence": {
            "50": {"mean_abs_dev_from_max": 0.01},
            "200": {"mean_abs_dev_from_max": 0.0},
            "used_M": 200,
            "pass": True,
        },
        "km_max_abs_dev": 0.005830472656782881,
    },
}
# The leaves that both runs carry for the R-f checks (exact invariants of any
# state sample). The values are the same on both sides, so the 'unchanged'
# rules hold. The new side also has ``V7/n_states``, a new leaf.


def redrawn_trees(**changes):
    """Build the pilot tree and a new tree for ``--redrawn-states``.

    The new tree has the same context, the start leaves, the R-f leaves (all
    invariants hold) and the given changes (``a__b__c=value`` sets
    ``new[a][b][c]``).
    """
    old, new = old_tree(), new_tree()
    for tree in (old, new):
        tree["config"].update(RF_COMMON["config"])
        system = tree["systems"]["lorenz63"]
        system["scores"]["A*"].update(RF_COMMON["scores_star"])
        system["validation"].update(copy.deepcopy(RF_COMMON["validation"]))
    new["systems"]["lorenz63"]["context"].update(START_LEAVES)
    new["systems"]["lorenz63"]["V7"]["n_states"] = 300
    for dotted, value in changes.items():
        node = new["systems"]["lorenz63"]
        *head, last = dotted.split("__")
        for part in head:
            node = node[part]
        node[last] = value
    return old, new


def test_the_eight_start_leaves_are_new_leaves_of_the_dynamics_chain() -> None:
    """Make sure that each start leaf matches exactly one rule.

    The start leaves are ``context/start_index/*`` and
    ``context/start_state/*/[i]``.

    Reference: hand-written paths (the 2 + 6 leaves per system of the plan) and
    the class ``new`` with chain ``dynamics``. A run without the start leaves
    needs no rule for them (no leaf, no finding). Exact.
    """
    old, new = old_tree(), redrawn_trees()[1]
    _, _, results = sides(old, new)
    found = {
        cp.show(r.path): r for r in results if "start_" in "/".join(r.path)
    }
    expected = {
        f"systems/lorenz63/context/start_index/{k}"
        for k in ("main", "estimator")
    } | {
        f"systems/lorenz63/context/start_state/{k}/[{i}]"
        for k in ("main", "estimator")
        for i in range(3)
    }
    assert set(found) == expected and len(found) == 8
    assert all(
        r.rule.cls == "new" and r.status == "new" and r.rule.chain == "dynamics"
        for r in found.values()
    )
    _, _, plain = sides(old_tree(), new_tree())
    assert not [r for r in plain if "start_" in "/".join(r.path)]


@pytest.mark.parametrize(
    ("arms", "expected"),
    [
        ("away", (0.1, 0.15)),
        ("delta-side", (0.25, 0.15)),
        ("half-width", (0.175, 0.1)),
    ],
)
def test_se_pair_arms_by_hand(arms, expected) -> None:
    """Make sure that the D3 standard errors of each arm choice are correct.

    Old = (1.0; [0.8, 1.5]) and new = (1.4; [1.3, 1.7]) at z = 2.

    Reference: hand arithmetic, with delta = +0.4 (new above old).

    * ``away``: the old lower arm (1.0 - 0.8) / 2 = 0.1 and the new upper arm
      (1.7 - 1.4) / 2 = 0.15.
    * ``delta-side`` (the DEC-0019 rule): both on the side of delta,
      (1.5 - 1.0) / 2 = 0.25 and 0.15.
    * ``half-width``: (1.5 - 0.8) / 4 = 0.175 and (1.7 - 1.3) / 4 = 0.1.

    Tolerance: absolute 1e-15 (a few operations on numbers of order 1).
    """
    got = cp.se_pair(
        (1.0, 0.8, 1.5, 2.0), (1.4, 1.3, 1.7, 2.0), 1.4 - 1.0, arms
    )
    assert got == pytest.approx(expected, abs=1e-15, rel=0)


def test_se_pair_away_is_symmetric_under_swapping_the_runs() -> None:
    """Make sure that the ``away`` arms are symmetric under a swap of runs.

    With both arms facing away, a swap of old and new (and of the sign of
    delta) swaps the two values.

    Reference: hand arithmetic on the numbers of the previous test, and the
    same for a negative delta. ``delta-side`` is not symmetric (the test
    asserts that it changes), which is why the redrawn mode does not use it.
    Tolerance: absolute 1e-15.
    """
    a, b = (1.0, 0.8, 1.5, 2.0), (1.4, 1.3, 1.7, 2.0)
    forward = cp.se_pair(a, b, 0.4, "away")
    backward = cp.se_pair(b, a, -0.4, "away")
    assert backward == pytest.approx(forward[::-1], abs=1e-15, rel=0)
    assert backward == pytest.approx((0.15, 0.1), abs=1e-15, rel=0)
    assert cp.se_pair(b, a, -0.4, "delta-side") != pytest.approx(
        cp.se_pair(a, b, 0.4, "delta-side")[::-1], abs=1e-15, rel=0
    )
    with pytest.raises(cp.ToolError, match="unknown D3 arms"):
        cp.se_pair(a, b, 0.4, "toward")


def test_cli_redrawn_states_with_equal_context_forces_branch_d_and_passes(
    tmp_path,
) -> None:
    """Make sure that the redrawn mode forces branch D and passes clean data.

    The context equals the pilot context and the statistics are inside the
    D3 bound, so the exit code is 0. Reference: the plan, item (c). The mode
    forces branch D with the reason "state sample redrawn by design
    (WU-0002.14)" and applies D2, N4, D3 and I1. Hand data: the CP slope of
    H1b is 1.0 with the interval [0.5, 1.5] in both runs (delta 0), so D3
    passes with m = 1 statistic. I1 lists the 4 context leaves of the pilot,
    all bitwise equal, and the start leaves are new. The report names the
    arms and says that they are a working default.
    """
    old, new = redrawn_trees()
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert done.returncode == 0, done.stdout + done.stderr
    text = report.read_text()
    assert "- branch: D (forced by --redrawn-states" in text
    assert "- state sample redrawn by design (WU-0002.14)" in text
    assert (
        "mode: D3" in text
        and "I1 (--redrawn-states): 4 context leaves of the pilot, "
        "4 bitwise equal" in text
    )
    assert (
        "D3 standard-error arms: away" in text and "WORKING DEFAULT" not in text
    )
    assert "owner ruling O4, DEC-0027" in text and "never retuned" in text
    assert "NOT checked by this tool" in text and "tools/leafdiff.py" in text
    for line in cp.REDRAWN_NOT_CHECKED:
        assert f"- {line}" in text
    # The wording of the R-a check, pinned: exactly 24 start leaves, and K
    # against K-1.
    r_a = cp.REDRAWN_NOT_CHECKED[0]
    for phrase in (
        "exactly the 24 start leaves",
        "iqr_lt and n_per_regime have length K",
        "pairs, logrank_p_raw and logrank_p_holm have length K-1",
        "implied by P1's H3a.chosen_K",
        "H2c A4_minus_<best_single> given P1's H2c.best_single",
        "every other added or removed leaf is a finding",
    ):
        assert phrase in r_a, phrase
    assert "exactly the 24 start leaves" in cp.__doc__
    assert "SE_old changes" in text
    assert "m = 1 statistics with intervals in both runs" in text


def test_cli_redrawn_states_flags_a_changed_context_leaf_as_i1(
    tmp_path,
) -> None:
    """Make sure that a pilot ``context`` leaf that changes fails I1 (exit 1).

    The leaf moves by one ulp or is absent.

    Reference: hand data. ``obs_scale`` 2.0 to nextafter(2.0, 3.0) is not
    bitwise equal. The mode forces branch D, but I1 still applies (the units
    are system constants).
    """
    old, new = redrawn_trees(context__obs_scale=math.nextafter(2.0, 3.0))
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert done.returncode == 1
    assert "I1: systems/lorenz63/context/obs_scale" in report.read_text()
    old, new = redrawn_trees()
    del new["systems"]["lorenz63"]["context"]["delay"]
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert (
        done.returncode == 1
        and "I1: systems/lorenz63/context/delay" in report.read_text()
    )


def test_cli_redrawn_states_applies_d3_with_the_away_arms(tmp_path) -> None:
    """Make sure that D3 in the redrawn mode uses the ``away`` arms.

    An excess is a finding.

    Reference: hand arithmetic for one statistic, the H1b CP slope. With
    m = 1, z_B = Phi^-1(1 - 0.025) = 1.959964, and z = 1.960 at 95 %. Old:
    1.0 with [0.5, 1.5]. New: 2.0 with [1.9, 2.1]. delta = +1.0. Away arms:
    old lower arm (1.0 - 0.5)/1.960 = 0.2551, new upper arm
    (2.1 - 2.0)/1.960 = 0.0510, bound = z_B hypot = 1.959964 * 0.2601 =
    0.5098. The bound is below 1.0, so this is an excess, exit 1. With the
    new interval [1.0, 3.0] (arms 0.510) the bound is 1.959964 * 0.5702 =
    1.1176, above 1.0, and D3 passes. The test asserts the verdict, not the
    SEs in the leaves JSON. Tolerance: none, because the outcomes are far
    from the bound.
    """
    old, new = redrawn_trees(H1b__CP__slope=2.0, H1b__CP__ci=[1.9, 2.1])
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert done.returncode == 1
    assert (
        "D3: systems/lorenz63/H1b/CP/slope moves 1.0, more than"
        in report.read_text()
    )
    old, new = redrawn_trees(H1b__CP__slope=2.0, H1b__CP__ci=[1.0, 3.0])
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_cli_redrawn_states_arms_option_changes_the_bound(tmp_path) -> None:
    """Make sure that ``--d3-arms delta-side`` gives the old DEC-0019 bound.

    The report records the choice.

    Reference: hand arithmetic, same data as the previous test with new [1.9,
    2.1]. The delta-side arms are the old upper arm (1.5 - 1.0)/1.960 = 0.2551
    and the new upper arm 0.0510, the same two numbers as ``away`` here (the
    old interval is symmetric), so the outcome (an excess) is the same and only
    the recorded arms differ. With the asymmetric old interval [0.9, 2.0], the
    delta-side old arm (2.0 - 1.0)/1.96 = 0.510 gives the bound 1.959964 *
    0.5127 = 1.0049, above 1.0 (pass), while the away arm (1.0 - 0.9)/1.96 =
    0.0510 gives 1.959964 * 0.0722 = 0.1415 (excess).
    """
    old, new = redrawn_trees(H1b__CP__slope=2.0, H1b__CP__ci=[1.9, 2.1])
    old["systems"]["lorenz63"]["H1c"]["CP"]["ci"] = [0.9, 2.0]
    done, report = run_cli_with(
        tmp_path,
        old,
        new,
        "--redrawn-states",
        "--no-reference",
        "--d3-arms",
        "delta-side",
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "D3 standard-error arms: delta-side" in report.read_text()
    done, report = run_cli_with(
        tmp_path,
        old,
        new,
        "--redrawn-states",
        "--no-reference",
        "--d3-arms",
        "away",
    )
    assert (
        done.returncode == 1
        and "D3: systems/lorenz63/H1b/CP/slope" in report.read_text()
    )


def test_cli_redrawn_states_usage_errors_exit_two(tmp_path) -> None:
    """Make sure that each of three usage errors exits 2.

    The cases are:

    * ``--redrawn-states`` with ``--reference``. The v1 code cannot draw the
      new states, so D1 cannot apply.
    * ``--redrawn-states`` without ``--no-reference``.
    * ``--d3-arms`` without the mode.
    """
    old, new = redrawn_trees()
    done, _ = run_cli_with(
        tmp_path, old, new, "--redrawn-states", reference=old_tree()
    )
    assert done.returncode == 2 and "--no-reference" in done.stderr
    done, _ = run_cli_with(tmp_path, old, new, "--redrawn-states")
    assert done.returncode == 2
    done, _ = run_cli_with(
        tmp_path, old, new, "--no-reference", "--d3-arms", "away"
    )
    assert done.returncode == 2
    with pytest.raises(cp.ToolError, match="redrawn-states requires"):
        cp.compare_files(
            tmp_path / "new.json",
            tmp_path / "old.json",
            "r",
            "m",
            redrawn_states=True,
        )


def test_d3_without_the_redrawn_mode_keeps_the_delta_side_arms(
    tmp_path,
) -> None:
    """Regression guard: plain D3 still uses the arm on the side of delta.

    Plain D3 is ``--no-reference`` without the redrawn mode.

    Reference: hand arithmetic as above (old [0.9, 2.0], new [1.9, 2.1], delta
    = 1). The delta-side arms 0.510 and 0.0510 give the bound 1.0049, above
    1.0, so the D3 row is ok. A context difference (lambda inside the 5 SE
    band) puts the run in branch D by the old rule. The option ``--d3-arms``
    must not change the plain D3.
    """
    old, new = branch_d_trees(lambda_max=0.9056 + 0.0030)
    new["systems"]["lorenz63"]["H1b"]["CP"].update(slope=2.0, ci=[1.9, 2.1])
    old["systems"]["lorenz63"]["H1c"]["CP"]["ci"] = [0.9, 2.0]
    done, report = run_cli_with(tmp_path, old, new, "--no-reference")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "D3 standard-error arms: delta-side" in report.read_text()


# The R-f exact invariants of the redrawn mode.
def rf_tree() -> dict:
    """Build a new-run tree on which every R-f invariant holds.

    The tree is hand-built from the invariants of the mathematics check.
    """
    return {
        "config": {"n_oracle_draws": 200, "n_test_sweep": 300},
        "systems": {
            "lorenz63": {
                "scores": {
                    "A*": {
                        "regret": {"1LT": 0.0, "2LT": 0.0},
                        "agreement_href": 1.0,
                    }
                },
                "validation": {
                    "convergence": {
                        "50": {"mean_abs_dev_from_max": 0.01},
                        "200": {"mean_abs_dev_from_max": 0.0},
                        "used_M": 200,
                        "pass": True,
                    },
                    "km_max_abs_dev": 0.005830472656782881,
                },
                "V7": {"n_states": 300},
            }
        },
    }


def test_rf_rows_hold_on_a_hand_built_tree_and_name_each_invariant() -> None:
    """Make sure that the R-f check has 7 rows, each named, and all hold.

    The rows are 2 A* regrets, the agreement, the V4 deviation and
    ``used_M``, V5 and V7 ``n_states``. Reference: the four invariants of
    the mathematics check, typed by hand. A* regret is 0.0 and agreement is
    1.0, because A* is the oracle rule. The largest-M weight is its own
    reference (deviation 0.0). The test does not assert the smaller M.
    ``used_M`` equals ``n_oracle_draws``. V5 is the fixed fixture
    0.005830472656782881. V7 ``n_states`` equals ``n_test_sweep``. Exact (IEEE
    bytes for floats).
    """
    rows = cp.rf_rows(cp.flatten(rf_tree()))
    assert [r[0] for r in rows] == [
        "A* regret",
        "A* regret",
        "A* agreement",
        "V4 largest-M deviation",
        "V4 used_M",
        "V5 km_max_abs_dev",
        "V7 n_states",
    ]
    assert all(r[4] for r in rows)
    assert (
        rows[3][1]
        == "systems/lorenz63/validation/convergence/200/mean_abs_dev_from_max"
    )


@pytest.mark.parametrize(
    ("edit", "name"),
    [
        (
            lambda t: t["systems"]["lorenz63"]["scores"]["A*"]["regret"].update(
                {"2LT": 1e-300}
            ),
            "A* regret",
        ),
        (
            lambda t: t["systems"]["lorenz63"]["scores"]["A*"]["regret"].update(
                {"1LT": -0.0}
            ),
            "A* regret",
        ),
        (
            lambda t: t["systems"]["lorenz63"]["scores"]["A*"].update(
                agreement_href=0.999
            ),
            "A* agreement",
        ),
        (
            lambda t: t["systems"]["lorenz63"]["validation"]["convergence"][
                "200"
            ].update(mean_abs_dev_from_max=1e-17),
            "V4 largest-M deviation",
        ),
        (
            lambda t: t["systems"]["lorenz63"]["validation"][
                "convergence"
            ].update(used_M=100),
            "V4 used_M",
        ),
        (
            lambda t: t["systems"]["lorenz63"]["validation"].update(
                km_max_abs_dev=math.nextafter(0.005830472656782881, 1.0)
            ),
            "V5 km_max_abs_dev",
        ),
        (
            lambda t: t["systems"]["lorenz63"]["V7"].update(n_states=299),
            "V7 n_states",
        ),
        (lambda t: t["systems"]["lorenz63"].pop("V7"), "V7 n_states"),
        (
            lambda t: t["systems"]["lorenz63"]["scores"]["A*"].pop("regret"),
            "A* regret",
        ),
        (lambda t: t["config"].pop("n_oracle_draws"), "V4 used_M"),
    ],
)
def test_rf_rows_flag_each_violation_exactly(edit, name) -> None:
    """Make sure that each R-f invariant fails alone on its own change.

    The change is one ulp, a sign change (-0.0) or an absence.

    Reference: hand edits of the passing tree. A regret of 1e-300 or -0.0, an
    agreement of 0.999, a deviation of 1e-17, a changed ``used_M``, the V5
    fixture one ulp away, V7 ``n_states`` 299 or absent, a missing regret
    block, and a missing ``n_oracle_draws``: each makes exactly the named row
    fail. Exact.
    """
    tree = rf_tree()
    edit(tree)
    failed = [r[0] for r in cp.rf_rows(cp.flatten(tree)) if not r[4]]
    assert failed == [name], failed


def test_cli_redrawn_states_applies_rf(tmp_path) -> None:
    """Make sure that a violated R-f invariant exits 1 and is named.

    Reference: the standard redrawn trees, in which the 7 invariants hold (A*
    regret 0.0 at one horizon, agreement 1.0, the V4 deviation of M = 200 is
    0.0, used_M = 200, V5 the fixture, V7 ``n_states`` = 300). A non-zero A*
    regret in the new run is a finding in this mode. Plain D3 does not judge
    the same leaf. Exact.
    """
    old, new = redrawn_trees()
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        "R-f (--redrawn-states): 6 exact invariants, 6 hold, 0 do not"
        in report.read_text()
    )
    old, new = redrawn_trees()
    new["systems"]["lorenz63"]["scores"]["A*"]["regret"]["1LT"] = 1e-9
    done, report = run_cli_with(
        tmp_path, old, new, "--redrawn-states", "--no-reference"
    )
    assert done.returncode == 1
    assert (
        "R-f: A* regret: systems/lorenz63/scores/A*/regret/1LT"
        in report.read_text()
    )


# The clip_sensitivity block.
CLIP_PATHS = (
    "systems/lorenz63/clip_sensitivity/status",
    "systems/lorenz63/clip_sensitivity/clip_level",
    "systems/rossler/clip_sensitivity/by_hypothesis/H2c/parts/A4_minus_A0/"
    "delta",
    "systems/rossler/clip_sensitivity/by_hypothesis/H2c/parts/A4_minus_A1/"
    "verdict_2L",
    "systems/chua/clip_sensitivity/by_hypothesis/H2e/parts/0.01/delta_bound",
    "systems/chua/clip_sensitivity/by_hypothesis/H2a/parts_2L/[0]",
    "systems/chua/clip_sensitivity/by_hypothesis/H2b/parts/library_change/flag",
    "systems/chua/clip_sensitivity/invariance/H3a",
    "systems/chua/clip_sensitivity/affected_states/Q-N",
    "systems/lorenz63/clip_sensitivity/share_test/A4",
    "systems/lorenz63/clip_sensitivity/href_clipped_draws/test_eval",
)


@pytest.mark.parametrize("path", CLIP_PATHS)
def test_clip_sensitivity_leaves_match_exactly_one_new_rule(path: str) -> None:
    """Make sure that each ``clip_sensitivity`` leaf has one ``new`` rule.

    Reference: the contract of the rule table. ``Table.classify`` raises on
    no match and on two matches, which is exit code 2 of the tool. The
    subtree is one tail-wildcard rule and sits
    outside every existing ``**`` rule (``H2e/**``, ``H2b/library_change/**``,
    ``H2a/part_ii/**``, ``H2c/A4_minus_<single>/**`` and ``handling/**`` would
    match a leaf below them a second time). Exact.
    """
    found = cp.TABLE.matches(p(path))
    assert len(found) == 1, [r.pattern for r in found]
    assert found[0].cls == "new" and found[0].sub == "WU-0002.11e"


def test_clip_sensitivity_block_is_new_and_changes_no_other_status() -> None:
    """Make sure that a ``clip_sensitivity`` block changes no other status.

    The leaves of the block are ``new``. Every other leaf keeps its status
    without the block, and nothing is a finding.

    Reference: the same trees without the block (``old_tree`` and ``new_tree``,
    decided by hand in the tests above). Exact.
    """
    block = {
        "status": "computed",
        "reason": None,
        "clip_level": 10.0,
        "by_hypothesis": {
            "H2d": {
                "parts": {"A4_over_A3": {"delta": 0.0, "flag": False}},
                "flag": False,
            }
        },
        "invariance": {"H3a": "exact"},
        "affected_states": {"Q-N": 0, "H3b": 0},
    }
    with_block = new_tree()
    with_block["systems"]["lorenz63"]["clip_sensitivity"] = block
    _, _, results = sides(old_tree(), with_block)
    found = by_path(results)
    leaves = [path for path in found if "/clip_sensitivity/" in path]
    assert leaves and all(found[path].status == "new" for path in leaves)
    plain = by_path(sides(old_tree(), new_tree())[2])
    assert {
        k: v.status for k, v in found.items() if "/clip_sensitivity/" not in k
    } == {k: v.status for k, v in plain.items()}


# Digests, function-evaluation counts (nfev) and fit status.
ESTIMATOR_KEY = "('lorenz63', 7, 5, 0.01)"
DIGEST_LEAF_PATHS = (
    "systems/lorenz63/context/main_digest",
    "systems/lorenz63/context/estimator_digest",
    "systems/lorenz63/fitted/analog_proxy/nfev",
    "systems/lorenz63/fitted/analog_proxy/status",
    "systems/lorenz63/fitted/estimation_proxy/nfev",
    "systems/lorenz63/fitted/estimation_proxy/status",
    "systems/lorenz63/fitted/a5_leaf_digest",
    "systems/lorenz63/fitted/allocator_digest",
    f"estimators/{ESTIMATOR_KEY}/weights_digest",
    f"systems/lorenz63/validation/estimators/{ESTIMATOR_KEY}/weights_digest",
)


@pytest.mark.parametrize("path", DIGEST_LEAF_PATHS)
def test_wu0003_7a_leaves_match_exactly_one_new_rule(path: str) -> None:
    """Make sure that each of ten digest and fit leaves has one ``new`` rule.

    Reference: the contract of the rule table. ``Table.classify`` raises on
    no match and on two matches, which is exit code 2 of the tool. The plan
    gives the leaves:

    * ``main_digest`` and ``estimator_digest`` in ``context``;
    * ``nfev`` and ``status`` of both proxy fits, and the A5 leaf digest and
      allocator digest, in ``fitted``;
    * the estimator weight digest in the ``estimators`` log, at the top
      level and in ``validation``.

    The ten paths are typed here from the plan. Exact.
    """
    found = cp.TABLE.matches(p(path))
    assert len(found) == 1, [r.pattern for r in found]
    assert found[0].cls == "new" and found[0].sub == "WU-0003.7a"


def test_wu0003_7a_leaves_are_new_and_the_tool_exits_zero(
    tmp_path: Path,
) -> None:
    """Make sure that ten new leaf kinds are ``new`` and the tool exits 0.

    The tip tree has the ten leaf kinds, and the old tree has v1 names. Every
    other leaf keeps its status, and the tool exits 0 (not 2). Reference:
    the same trees without the leaves (``old_tree`` and ``new_tree``,
    decided by hand in the tests above), and the exit codes in the docstring
    of the tool (0 pass, 2 an unclassified leaf). The existing ``fitted``
    leaves ``slope`` and ``floor``, present on both sides, stay ``equal``
    (their rule is ``unchanged``). Exact.
    """
    fitted = {
        "analog_proxy": {"slope": 1.0, "floor": 2.0},
        "estimation_proxy": {"slope": 0.5, "floor": 0.25},
    }
    log = {ESTIMATOR_KEY: {"chosen_width": 32, "seconds": 1.0}}
    old, base = old_tree(), new_tree()
    for tree in (old, base):
        tree["systems"]["lorenz63"]["fitted"] = copy.deepcopy(fitted)
        tree["systems"]["lorenz63"]["validation"]["estimators"] = copy.deepcopy(
            log
        )
        tree["estimators"] = copy.deepcopy(log)
    tip = copy.deepcopy(base)
    digest = "0" * 64
    system = tip["systems"]["lorenz63"]
    system["context"].update(main_digest=digest, estimator_digest=digest)
    for name in ("analog_proxy", "estimation_proxy"):
        system["fitted"][name].update(nfev=9, status=2)
    system["fitted"].update(a5_leaf_digest=digest, allocator_digest=digest)
    tip["estimators"][ESTIMATOR_KEY]["weights_digest"] = digest
    system["validation"]["estimators"][ESTIMATOR_KEY]["weights_digest"] = digest
    found = by_path(sides(old, tip)[2])
    plain = by_path(sides(old, base)[2])
    assert {k for k, v in found.items() if v.status == "new"} - {
        k for k, v in plain.items() if v.status == "new"
    } == set(DIGEST_LEAF_PATHS)
    assert {
        k: v.status for k, v in found.items() if k not in DIGEST_LEAF_PATHS
    } == {k: v.status for k, v in plain.items()}
    assert found["systems/lorenz63/fitted/analog_proxy/slope"].status == "equal"
    done, _, _ = run_cli(tmp_path, old, tip)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-600:]


# H3a counts of events and of censored runs, for each regime.
H3A_COUNT_PATHS = [
    f"systems/{system}/H3a/{key}/[{i}]"
    for system in ("chua", "lorenz63", "rossler")
    for key in ("n_events_per_regime", "n_censored_per_regime")
    for i in (0, 2, 7)
]


@pytest.mark.parametrize("path", H3A_COUNT_PATHS)
def test_wu0004d_h3a_count_leaves_match_exactly_one_new_rule(path: str) -> None:
    """Make sure that each leaf of the two H3a count lists has one ``new`` rule.

    Reference: the contract of the table (a leaf with no rule or two rules is
    exit 2 of the tool, "never classified silently") and the plan (the two
    lists are additive results leaves of the H3a block, one entry per regime,
    so ``.../[i]`` for any i). The paths are typed here from the plan, for the
    three systems and for regime indices 0, 2 and 7 (K runs to 8 at Lorenz-63).
    Exact.
    """
    found = cp.TABLE.matches(p(path))
    assert len(found) == 1, [r.pattern for r in found]
    assert found[0].cls == "new" and found[0].sub == "WU-0004d"


def test_wu0004d_h3a_count_leaves_are_new_and_the_tool_exits_zero(
    tmp_path: Path,
) -> None:
    """Make sure that the two H3a count lists are ``new`` and the exit is 0.

    The tip tree has the two lists, and the old tree has v1 names. Every
    other leaf keeps its status, and the tool exits 0 (not 2).

    Reference: the same trees without the lists (hand-decided in the tests
    above) and the exit codes of the tool's docstring (0 pass, 2 an
    unclassified leaf). A leaf of the existing ``n_per_regime`` list, present
    on both sides of the tip and base trees, keeps the status it has without
    the new lists. Exact.
    """
    old, base = old_tree(), new_tree()
    base["systems"]["lorenz63"]["H3a"] = {
        "chosen_K": 2,
        "n_per_regime": [30, 30],
    }
    tip = copy.deepcopy(base)
    tip["systems"]["lorenz63"]["H3a"].update(
        n_events_per_regime=[20, 25], n_censored_per_regime=[10, 5]
    )
    found = by_path(sides(old, tip)[2])
    plain = by_path(sides(old, base)[2])
    added = {
        "systems/lorenz63/H3a/n_events_per_regime/[0]",
        "systems/lorenz63/H3a/n_events_per_regime/[1]",
        "systems/lorenz63/H3a/n_censored_per_regime/[0]",
        "systems/lorenz63/H3a/n_censored_per_regime/[1]",
    }
    assert {k for k, v in found.items() if v.status == "new"} - {
        k for k, v in plain.items() if v.status == "new"
    } == added
    assert {k: v.status for k, v in found.items() if k not in added} == {
        k: v.status for k, v in plain.items()
    }
    done, _, _ = run_cli(tmp_path, old, tip)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-600:]


# Monte Carlo standard errors of interval endpoints (ci_mc_se) at pilot size.
CI_MC_SE_PATHS = [
    f"systems/{system}/{where}/ci_mc_se/[{i}]"
    for system in ("chua", "lorenz63", "rossler")
    for where in ("H2a", "H2b/noise", "H3c")
    for i in (0, 1)
]


def test_the_eighteen_ci_mc_se_leaves_have_exactly_one_new_rule() -> None:
    """Make sure that each top-level ``ci_mc_se`` leaf has one ``new`` rule.

    The leaves are those of H2a, H2b(i) and H3c. The pilot run P0 had 18
    such leaves with no rule (exit 2). Reference: the 18 paths listed by
    hand from the P0 error message (3 systems x {H2a, H2b/noise, H3c} x two
    endpoints). The ``part_ii`` and
    ``library_change`` ``ci_mc_se`` leaves keep their tail rules (checked on
    hand paths), and a path under another key stays unclassified. Exact.
    """
    assert len(CI_MC_SE_PATHS) == 18
    for path in CI_MC_SE_PATHS:
        found = cp.TABLE.matches(p(path))
        assert (
            len(found) == 1
            and found[0].cls == "new"
            and found[0].sub == "WU-0008.2a"
        ), path
    for path in (
        "systems/chua/H2a/part_ii/zero/ci_mc_se/[0]",
        "systems/rossler/H2b/library_change/ci_mc_se/[1]",
        "systems/lorenz63/H2b/library_change_reported/0.02/ci_mc_se/[0]",
    ):
        found = cp.TABLE.matches(p(path))
        assert len(found) == 1 and found[0].cls == "new", path
    assert cp.TABLE.matches(p("systems/chua/H1b/ci_mc_se/[0]")) == []


def test_ci_mc_se_leaves_compare_without_an_unclassified_leaf() -> None:
    """Make sure that the 18 ``ci_mc_se`` leaves compare as ``new``.

    The new tree has the leaves and the old tree does not. ``compare_leaves``
    raises no ``Unclassified``.

    Reference: a hand-built tree.
    """
    new = new_tree()
    system = new["systems"]["lorenz63"]
    system["H2a"] = {"ci_mc_se": [0.01, 0.02]}
    system["H2b"] = {"noise": {"ci_mc_se": [None, 0.03]}}
    system["H3c"] = {"ci_mc_se": [0.1, 0.2]}
    results = by_path(sides(old_tree(), new)[2])
    for path in [x for x in CI_MC_SE_PATHS if "lorenz63" in x]:
        assert results[path].status == "new", path


# Counters of silent handling of bad values (the last of these counters).
WU_0004F_PATHS = (
    "systems/lorenz63/clip_sensitivity/n_caught_exceptions",
    "systems/rossler/clip_sensitivity/by_hypothesis/H1b/parts/PLP/n_floored",
    "systems/chua/clip_sensitivity/by_hypothesis/H1b/parts/PLP/n_floored_2L",
    "systems/lorenz63/handling/result_counts/"
    "clip_sensitivity%2Fn_caught_exceptions",
    "systems/lorenz63/handling/result_counts/"
    "clip_sensitivity%2Fby_hypothesis%2FH1b%2Fparts"
    "%2FPLP%2Fn_floored",
    "handling/skipped_variants",
)


@pytest.mark.parametrize("path", WU_0004F_PATHS)
def test_wu_0004f_leaves_match_exactly_one_new_rule(path: str) -> None:
    """Make sure that each added handling-counter leaf has one ``new`` rule.

    The tool never exits 2 with "no rule" for them. Reference: the contract
    of the table (``Table.classify`` raises on no match and on two matches,
    exit code 2 of the tool). The paths are the new leaves of the plan,
    written out by hand. Exact.
    """
    found = cp.TABLE.matches(p(path))
    assert len(found) == 1, [r.pattern for r in found]
    assert found[0].cls == "new"


def test_look_at_lists_skipped_variants_next_to_failed_variants(
    tmp_path,
) -> None:
    """Make sure that "things to look at" lists the skipped variants.

    The section has a "Skipped robustness variants" table with the count.

    Reference: the report lines written out by hand (the precedent is the
    ``nu_cap_clips`` row of
    ``test_bulk_changed_rows_are_summarized_and_look_at_lists_counters``).
    Exact lines.
    """
    new = new_tree()
    new["handling"] = {"failed_variants": 0, "skipped_variants": 3}
    done, report, _ = run_cli(tmp_path, old_tree(), new)
    assert done.returncode == 0, done.stderr
    lines = report.read_text().splitlines()
    start = lines.index("### Skipped robustness variants")
    assert lines[start + 1 : start + 5] == [
        "",
        "| path | value |",
        "| --- | --- |",
        "| handling/skipped_variants | 3 |",
    ]
