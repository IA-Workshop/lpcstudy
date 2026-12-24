"""Tests of ``tools/compare_runs.py``, the comparison of two runs by tier.

``compare_runs`` decides if two study runs agree. Its tolerance depends on
how the runs differ. This difference is the reproducibility *tier*:

* T0: bitwise (same host, device and threads).
* T1: other device.
* T2: other linear algebra (a whitening digest W or unwhitening digest U).
* T3: other trained weights.
* TD: different data, so the runs are different realizations.

A *leaf* is one value at the bottom of the results tree, named by a path
of keys. A *selecting leaf* is a leaf that the tier selection reads. A
*digest* is a SHA-256 fingerprint of an array. A *chain* is the family of
computations that a leaf depends on (cp, oracle, dynamics, fixture or
network). The half-width of the reference interval is hw. LM is the
Levenberg-Marquardt refinement of the latent-state estimates.

A *discrete count* (K, best single, ``n_states``, clip, nu-cap and
replacement counts) that differs *licenses* ``|d| <= 0.1 hw`` in the blocks
that it can affect (its *scope*). The *QoI rule* (quantity of interest) is
``|d| <= 1e-4 max(|lo|, |hi|)`` of the reference interval. An *O3 finding*
is a declared tolerance above the 1e-4 ceiling of the ROADMAP rule. A *DEF
line* marks a verdict difference as a defect. The *O4 line* reports a TD
pair between two devices. The *away arms* are the interval arms of the two
runs that face away from the other estimate. See DEC-0027 (D3 criterion
with both arms facing away) in docs/agent/records/decisions.md.

A wrong tolerance can hide a real defect or give a false alarm. Thus the
tests compare the tool with numbers that do not come from the tool. The
rules come from the *rehearsal plan*,
docs/archive/records/work/WU-0003-dev-rehearsal.md: section A6
(reproducibility tiers) and items 1 to 5 of table B1 (amended items). The
scale classes come from section M2 (scale floors) of
docs/archive/notes/2026-10-14-math-wu0003.md, the *math note*. The LM bands
come from section M7 (reproducibility) of
docs/archive/records/work/WU-0005.4-lm-diagnostics.md. The owner rulings OF-5
(TD failing rule) and OF-7 (H1a fit re-tag) are in DEC-0030 (owner rulings
on the rehearsal tools) in docs/agent/records/decisions.md.

References (none of them is output of the tool):

* Tier truth table: the table of plan A6 (reproducibility tiers) and plan
  B1 item 1 (tier selection), typed here as hand cases on a synthetic
  results tree. Each case edits one leaf.
* Tolerances: the number of each rule is quoted from the plan (1e-12,
  1e-10, 1e-4, 1e-8, ``0.1 hw``, the two-proportion bound,
  ``eta (2 sqrt(c) + eta)``). Each case passes at 0.5 times its tolerance
  and fails at 2 times. The test computes the tolerance from the formula
  of the plan, with the class scale decided by hand.
* Scale classes (a) to (g): one hand case for each class, with a floor
  that binds.
* 10x rule: ``10^ceil(log10(10 x))``, evaluated by hand at the powers of
  ten and between them. The *kernel pair* is the DEV-0 smoke pair with the
  default OpenBLAS kernel against a forced Sandybridge kernel. It gave 1e-5
  for class (a) and 1e-4 for (b) to (g). The evidence is
  ``docs/archive/notes/2026-10-14-math-wu0003-scripts/m2_floors.log``. The
  pair (164 KB) is not copied here.
* TD statistic: the 18 primary parts of the DEV-0 pilots P0 and P1
  (``fixtures/td_p0p1_parts.json``, 5 KB, extracted from their
  ``results.json``). The values to match are in ``m1_td_p0p1.log``, from
  the independent script ``m1_td_p0p1.py``: sum z^2 12.65 and 11.99, max
  1.69, two decimals. Hand cases at the 3.4 bound are added.
* Real schema: ``fixtures/real_schema_extract.json`` (10 KB) is an extract
  of the real ``results.json`` of a kernel-pair smoke run. It holds the
  ``handling`` subtree of lorenz63 (one cell, with its LM kinds
  ``oracle``, ``eval``, ``check``, ``totals``, ``fitting``,
  ``result_counts``), the top-level ``handling`` block (``totals``,
  ``by_system``, ``robustness``, ``failed_variants``) and the
  ``clip_sensitivity`` block (``verdict_2L``, ``status``). The synthetic
  tree embeds it. Thus the scope, the LM kinds, the sum over systems and
  the verdict strings are tested on real leaf shapes.
* Accounting, read-only behavior and exit codes: counts decided by
  construction, and file contents hashed before and after.

Tolerances. Each comparison of a decision is exact (outcomes, tiers, exit
codes). The numeric cases use the tolerance of the plan at factors 0.5 and
2, so round-off (about 1e-16 relative) never decides a case. The printed
TD sums are compared to the two decimals of the log (absolute 0.005, the
rounding of the log). Each test runs in well under 5 s.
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

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "compare_runs.py"
FIXTURE = ROOT / "tests" / "unit" / "fixtures" / "td_p0p1_parts.json"
EXTRACT = json.loads(
    (
        ROOT / "tests" / "unit" / "fixtures" / "real_schema_extract.json"
    ).read_text()
)
_SPEC = importlib.util.spec_from_file_location("compare_runs", TOOL)
assert _SPEC is not None and _SPEC.loader is not None
cr = importlib.util.module_from_spec(_SPEC)
sys.modules["compare_runs"] = cr
_SPEC.loader.exec_module(cr)

DELETE = object()
# Quantile z_level = Phi^-1(1 - 0.05/6) = 2.3939798 of a primary interval
# (dimensionless). The log of m1_td_p0p1.py prints 2.3940.
Z_LEVEL = 2.39398


def dig(char: str) -> str:
    """Return a 64-character stand-in for a SHA-256 digest."""
    return char * 64


def system_block() -> dict:
    """Build one system of a synthetic results tree.

    The paths and leaf kinds are those of the real ``results.json``. The
    ``handling`` and ``clip_sensitivity`` subtrees are the real ones.
    """
    block = _system_block()
    lm = block["handling"]["cells"]["V3-cp-horizon"]["lm"]
    lm["n_estimates"] = 100  # the formulas of the tests use n = 100
    pooled = {k: v for k, v in lm.items() if k != "by_kind"}
    for kind in (
        "oracle",
        "eval",
        "check",
    ):  # every kind carries the same numbers (the real oracle and
        lm["by_kind"][kind] = copy.deepcopy(
            pooled
        )  # eval kinds are empty in this cell)
    return block


def _system_block() -> dict:
    """Return the leaves of one system, before the LM kinds are added."""
    return {
        "context": {
            "state_mean_digest": dig("1"),
            "cov_digest": dig("2"),
            "whiten_digest": dig("3"),
            "unwhiten_digest": dig("4"),
            "main_digest": dig("5"),
            "estimator_digest": dig("6"),
            "lambda_max": 0.9,
            "interval": 0.0333,
            "obs_scale": 1.5,
            "delay": 5,
            "start_state": {
                "main": [1.0, 2.0, 3.0],
                "estimator": [4.0, 5.0, 6.0],
            },
            "start_index": {"main": 10, "estimator": 20},
        },
        "validation": {
            "delay_jacobian_rel_err": 1e-9,
            "gain_rel_err": 2e-9,
            "crlb_ratio_min": 0.8,
            "crlb_ratio_median": 1.0,
            "crlb_ratio_max": 1.2,
            "integrator_max_dev_sigma": 1e-6,
            "cp_median_vpt_lyapunov": 3.0,
            "estimators": {
                "('lorenz63', 7, 5, 0.01)": {
                    "weights_digest": dig("e"),
                    "chosen_width": 32,
                    "val_loss_by_width": {"32": 2.0},
                }
            },
        },
        "fitted": {
            "allocator_digest": dig("a"),
            "a5_leaf_digest": dig("l"),
            "chosen_K": 3,
            "analog_proxy": {
                "floor": 0.01,
                "slope": 0.3,
                "nfev": 12,
                "status": 1,
            },
            "estimation_proxy": {
                "floor": 0.02,
                "slope": 0.4,
                "nfev": 9,
                "status": 1,
            },
        },
        "H1b": {
            "CP": {"slope": 2.0, "ci": [1.0, 3.0]},
            "PLP": {"slope": 1.0, "ci": [0.5, 1.5]},
            "n_states": 80,
            "verdict": "not supported",
            "pass": False,
        },
        "H2a": {
            "median_range": 0.12,
            "range_ci": [0.08, 0.16],
            "n_eligible_states": 70,
            "part_ii": {
                "zero": {"partial_corr": -0.05, "ci": [-0.25, 0.15]},
                "interior": {"partial_corr": 0.10, "ci": [-0.10, 0.30]},
            },
        },
        "H2b": {
            "noise": {"mean_state_spearman": 0.25, "ci": [0.10, 0.40]},
            "library_change": {"mean_change": 0.05, "ci": [0.01, 0.09]},
        },
        "H2c": {
            "best_single": "A1",
            "verdict": "supported",
            "A4_minus_A2": {
                "mean": 0.5,
                "ci": [0.2, 0.8],
                "relative": 0.1,
                "pass": True,
            },
        },
        "H3c": {
            "A5_over_A4_mse": 0.9,
            "ci": [0.6, 1.2],
            "n_states": 80,
            "verdict": "inconclusive",
            "reason": "interval spans 1",
        },
        "H3a": {
            "chosen_K": 3,
            "logrank_p_raw": [0.01, 0.2],
            "n_per_regime": [30, 30, 20],
        },
        "H2e": {"corr_curve": {"0.01": {"10000": 0.05}}},
        "Q-N": {
            "oracle": {
                "logit_w_interior": {
                    "r2_four": 0.4,
                    "r2_three": 0.39,
                    "delta_r2": 0.01,
                    "ci": [0.0, 0.02],
                }
            }
        },
        "scores": {
            "A0": {"mse": {"1LT": 0.1}},
            "A1": {"mse": {"1LT": 0.2}},
            "A*": {"regret": {"1LT": 0.0}},
        },
        "weight_profile": {"median": [0.5, 0.6]},
        "km_curves": {"A1": [1.0, 0.9, 0.5]},
        "regime_curve": {"realized_K": {"2": 2}},
        "handling": copy.deepcopy(EXTRACT["system_handling"]),
        "clip_sensitivity": copy.deepcopy(EXTRACT["clip_sensitivity"]),
    }


def make(systems: tuple[str, ...] = ("lorenz63",)) -> dict:
    """Build a fresh synthetic results tree for the given systems (same device,
    host and threads).
    """
    return {
        "config": {"name": "smoke", "seed": 7, "n_test": 80},
        "provenance": {
            "device": {"backend": "cpu", "kind": "cpu", "count": 1},
            "platform": "Linux-test",
            "cpu": {"model": "TestCPU"},
            "env": {"LPC_THREADS": "4"},
            "wall_seconds": 1.0,
        },
        "seconds": 5.0,
        "estimators": {
            "('lorenz63', 7, 5, 0.01)": {
                "chosen_width": 32,
                "val_loss_by_width": {"32": 2.0},
                "weights_digest": dig("e"),
                "seconds": 1.0,
            }
        },
        "verdicts": {
            "H3c": {
                "verdict": "inconclusive",
                "by_system": {s: "inconclusive" for s in systems},
            }
        },
        "robustness": {
            "lorenz63": {"Lambda_fin(eps=1rho)": {"corr_fin_vs_linear": 0.7}}
        },
        "handling": {
            **copy.deepcopy(EXTRACT["top_handling"]),
            "by_system": {
                s: copy.deepcopy(EXTRACT["by_system_lorenz63"]) for s in systems
            },
        },
        "systems": {s: system_block() for s in systems},
    }


def edit(tree: dict, path: str, value: object) -> dict:
    """Set the leaf at a ``/``-joined path (``[i]`` is a list index), or remove
    it if the value is ``DELETE``.
    """
    node = tree
    parts = path.split("/")
    for part in parts[:-1]:
        node = (
            node[int(part[1:-1])]
            if part.startswith("[")
            else node[part.replace("%2F", "/")]
        )
    last = parts[-1]
    key = int(last[1:-1]) if last.startswith("[") else last.replace("%2F", "/")
    if value is DELETE:
        del node[key]
    else:
        node[key] = value
    return tree


def get(tree: dict, path: str) -> object:
    """Return the value at a ``/``-joined path."""
    node = tree
    for part in path.split("/"):
        node = (
            node[int(part[1:-1])]
            if part.startswith("[")
            else node[part.replace("%2F", "/")]
        )
    return node


S = "systems/lorenz63"
PROV = "provenance/device"
CELL = f"{S}/handling/cells/V3-cp-horizon"


def tier_pair(tier: str, **edits: object) -> tuple[dict, dict]:
    """Build a ``(ref, new)`` pair of the requested tier T1, T2 or T3 (digests
    set by hand), with extra edits on ``new``.
    """
    ref, new = make(), make()
    if tier == "T1":
        edit(new, f"{PROV}/backend", "gpu")
        edit(new, f"{PROV}/kind", "gpu")
    elif tier == "T2":
        for name in ("cov_digest", "whiten_digest", "unwhiten_digest"):
            edit(new, f"{S}/context/{name}", dig("9"))
        edit(new, f"{S}/fitted/allocator_digest", dig("8"))
    elif tier == "T3":
        edit(new, f"{S}/fitted/allocator_digest", dig("8"))
    for path, value in edits.items():
        edit(new, path.replace("__", "/"), value)
    return ref, new


def run(ref: dict, new: dict, **kw: object) -> "cr.Comparison":
    """Run ``compare_trees`` with the LM checks that need the dump allowed (they
    have their own tests).
    """
    kw.setdefault("allow_not_computed", True)
    return cr.compare_trees(ref, new, **kw)


def row(res: "cr.Comparison", path: str) -> "cr.Row":
    """Return the decided row of a leaf path (different or one-sided)."""
    for r in (*res.rows, *res.one_sided):
        if "/".join(r.path) == path:
            return r
    raise AssertionError(f"no row for {path}")


def has_row(res: "cr.Comparison", path: str) -> bool:
    """Return whether a leaf path has a row (it differs or is one-sided)."""
    return any("/".join(r.path) == path for r in (*res.rows, *res.one_sided))


# Tier truth table of plan A6 (reproducibility tiers) and plan B1 item 1
# (tier selection).
TD_EDITS = {
    "state_mean_digest": (f"{S}/context/state_mean_digest", dig("9")),
    "lambda_max": (f"{S}/context/lambda_max", 0.9 + 1e-16),
    "interval": (f"{S}/context/interval", 0.0334),
    "start_state_main": (f"{S}/context/start_state/main/[2]", 3.5),
    "start_state_estimator": (f"{S}/context/start_state/estimator/[0]", 4.5),
    "main_digest": (f"{S}/context/main_digest", dig("9")),
    "estimator_digest": (f"{S}/context/estimator_digest", dig("9")),
}


@pytest.mark.parametrize("name", sorted(TD_EDITS))
def test_each_td_trigger_alone_selects_td(name: str) -> None:
    """Each of the six TD triggers alone selects tier TD.

    For ``start_state``, the trigger is the main or the estimator part.
    Reference: the truth table of plan B1 item 1 (tier selection), as hand
    cases. Tolerance: exact. ``lambda_max`` differs by one unit in the last
    place (0.9 + 1e-16 is the next double). This must still select TD,
    because the tool compares leaves by their IEEE bytes.
    """
    ref, new = make(), make()
    assert cr.select_tier(ref, new).name == "T0"
    path, value = TD_EDITS[name]
    edit(new, path, value)
    tier = cr.select_tier(ref, new)
    assert tier.name == "TD"
    assert tier.only_trajectory_digest == (
        name in ("main_digest", "estimator_digest")
    )
    assert any(name.split("_")[0] in reason for reason in tier.reasons)


@pytest.mark.parametrize("name", ["whiten_digest", "unwhiten_digest"])
def test_w_or_u_digest_alone_selects_t2(name: str) -> None:
    """A W or U digest alone, with the context otherwise equal, gives T2.

    Reference: plan A6 (reproducibility tiers).
    """
    ref, new = make(), make()
    edit(new, f"{S}/context/{name}", dig("9"))
    assert cr.select_tier(ref, new).name == "T2"


def test_cov_digest_alone_matches_no_tier_and_is_undetermined() -> None:
    """A differing ``cov_digest`` with equal W and U is in no tier row.

    No row of plan A6 (reproducibility tiers) covers it. T2 would apply
    looser LM bands, so the pair is undetermined (exit 2, an owner reading).
    If W or U also differs, the tier is T2.
    """
    ref, new = make(), make()
    edit(new, f"{S}/context/cov_digest", dig("9"))
    tier = cr.select_tier(ref, new)
    assert (
        tier.name == "undetermined" and "matches no A6 tier" in tier.missing[0]
    )
    assert cr.compare_trees(ref, new).exit_code == 2
    edit(new, f"{S}/context/whiten_digest", dig("9"))
    assert cr.select_tier(ref, new).name == "T2"


@pytest.mark.parametrize(
    "path",
    [
        f"{S}/validation/estimators/('lorenz63', 7, 5, 0.01)/weights_digest",
        f"{S}/fitted/allocator_digest",
        "estimators/('lorenz63', 7, 5, 0.01)/weights_digest",
    ],
)
def test_a_weight_digest_alone_selects_t3(path: str) -> None:
    """A weight digest alone gives T3.

    The digest is that of the validation estimator, the allocator or the
    top-level estimator. Reference: plan A6 (reproducibility tiers).
    """
    ref, new = make(), make()
    edit(new, path, dig("9"))
    assert cr.select_tier(ref, new).name == "T3"


def test_equal_digests_split_into_t0_and_t1_by_host_device_and_threads() -> (
    None
):
    """With all digests equal, the pair is T0 or T1.

    The pair is T0 if host, device and ``LPC_THREADS`` agree, else T1. This
    is the strict reading of plan A6 (reproducibility tiers). Each of the
    six facts differing alone gives T1, and ``cpu_device`` follows the
    backend.
    """
    ref = make()
    assert cr.select_tier(ref, make()).name == "T0"
    for path, value in (
        ("provenance/device/backend", "gpu"),
        ("provenance/device/kind", "gpu"),
        ("provenance/device/count", 2),
        ("provenance/platform", "Linux-other"),
        ("provenance/cpu/model", "OtherCPU"),
        ("provenance/env/LPC_THREADS", "8"),
    ):
        new = edit(make(), path, value)
        tier = cr.select_tier(ref, new)
        assert tier.name == "T1", path
        assert path.split("/", 1)[1].replace("/", ".") in tier.reasons[0]
    both_gpu = [
        edit(edit(make(), f"{PROV}/backend", "gpu"), f"{PROV}/kind", "gpu")
        for _ in range(2)
    ]
    assert (
        cr.select_tier(*both_gpu).name == "T0"
        and not cr.select_tier(*both_gpu).cpu_device
    )


def test_precedence_td_over_t2_over_t3_over_t1() -> None:
    """The pair gets the highest tier of any trigger and of any system."""
    ref = make(("lorenz63", "rossler"))
    new = copy.deepcopy(ref)
    edit(new, f"{PROV}/backend", "gpu")
    assert cr.select_tier(ref, new).name == "T1"
    edit(new, "systems/rossler/fitted/allocator_digest", dig("9"))
    assert cr.select_tier(ref, new).name == "T3"
    edit(new, "systems/lorenz63/context/whiten_digest", dig("9"))
    assert cr.select_tier(ref, new).name == "T2"
    edit(new, "systems/rossler/context/main_digest", dig("9"))
    assert cr.select_tier(ref, new).name == "TD"


SELECTING_LEAVES = [
    f"{S}/context/{n}"
    for n in (
        "state_mean_digest",
        "lambda_max",
        "interval",
        "main_digest",
        "estimator_digest",
        "cov_digest",
        "whiten_digest",
        "unwhiten_digest",
    )
] + [
    f"{S}/context/start_state/main",
    f"{S}/context/start_state/estimator",
    f"{S}/fitted/allocator_digest",
    f"{S}/validation/estimators",
    "estimators",
]


@pytest.mark.parametrize("path", SELECTING_LEAVES)
@pytest.mark.parametrize("side", ["ref", "new"])
def test_a_missing_selecting_leaf_is_undetermined_and_exits_2(
    path: str, side: str
) -> None:
    """A pair in which either run lacks a selecting leaf is undetermined.

    No tolerance applies. Reference: the text of plan B1 item 1 (tier
    selection). The test removes the leaf from one run only (for a group,
    its whole subtree).
    """
    ref, new = make(), make()
    edit(ref if side == "ref" else new, path, DELETE)
    res = cr.compare_trees(ref, new)
    assert (
        res.tier.name == "undetermined"
        and res.exit_code == 2
        and res.rows == []
    )
    assert res.tier.missing


@pytest.mark.parametrize("path", SELECTING_LEAVES)
def test_a_selecting_leaf_missing_from_both_runs_is_undetermined(
    path: str,
) -> None:
    """A selecting leaf that both runs lack also makes the pair undetermined.

    The plan text "either run lacks a selecting leaf" includes this case.
    Examples: ``start_state/estimator`` while ``start_state/main`` is
    present, ``allocator_digest`` while the validation digests are present,
    or the top-level estimator digests. Reference: the plan text. The test
    removes each leaf group from both runs.
    """
    ref, new = make(), make()
    edit(ref, path, DELETE)
    edit(new, path, DELETE)
    res = cr.compare_trees(ref, new)
    assert (
        res.tier.name == "undetermined"
        and res.exit_code == 2
        and res.tier.missing
    )


def test_selecting_leaf_set_that_differs_is_undetermined() -> None:
    """A start-state vector of another length is a different leaf set:
    undetermined, not TD.
    """
    ref, new = make(), make()
    edit(new, f"{S}/context/start_state/main", [1.0, 2.0])
    assert cr.select_tier(ref, new).name == "undetermined"


def test_missing_provenance_fact_matters_only_for_t0_against_t1() -> None:
    """Telling T0 from T1 needs the host and device facts, others do not."""
    ref, new = make(), make()
    edit(new, "provenance/env/LPC_THREADS", DELETE)
    tier = cr.select_tier(ref, new)
    assert (
        tier.name == "undetermined"
        and "provenance.env.LPC_THREADS" in tier.missing
    )
    edit(new, f"{S}/context/whiten_digest", dig("9"))
    assert cr.select_tier(ref, new).name == "T2"


def test_no_common_system_is_undetermined() -> None:
    """Runs with no system in common cannot be assigned a tier."""
    assert (
        cr.select_tier(make(("lorenz63",)), make(("rossler",))).name
        == "undetermined"
    )


# Tier T0 and tier TD
def test_t0_is_bitwise_and_ignores_timing_and_provenance() -> None:
    """In T0 on a CPU, equal trees pass, and timing and provenance differences
    are ignored.

    A difference of one unit in the last place, a ``-0.0`` against ``0.0``, and
    a type change each fail (leaves are compared by IEEE bytes, as ``leafdiff``
    does).
    """
    ref = make()
    new = edit(edit(make(), "seconds", 99.0), "provenance/wall_seconds", 7.0)
    res = run(ref, new)
    assert res.tier.name == "T0" and res.exit_code == 0 and res.rows == []
    for path, value in (
        (f"{S}/H3c/A5_over_A4_mse", 0.9 + 1.2e-16),
        (f"{S}/scores/A*/regret/1LT", -0.0),
        (f"{S}/H3c/n_states", 80.0),
    ):
        res = run(make(), edit(make(), path, value))
        assert res.exit_code == 1 and row(res, path).outcome == "FAIL"
        assert row(res, path).rule == "T0: bitwise"


def test_t0_verdict_flip_prints_a_def_line() -> None:
    """A flag that differs in T0 is labeled DEF.

    Plan A6 (reproducibility tiers) makes each verdict difference a DEF.
    """
    res = run(make(), edit(make(), f"{S}/H1b/pass", True))
    assert res.exit_code == 1 and row(res, f"{S}/H1b/pass").outcome == "DEF"
    assert any(line.startswith("DEF:") for line in cr.render(res, "a", "b"))


def test_t0_same_gpu_measures_float_differences_keeps_rest_exact() -> None:
    """GPU against GPU: a float difference feeds the 10x rule, not a failure.

    The pair is the rehearsal runs R1 against R2. An integer difference, a
    verdict difference, or a declared tolerance above 1e-4 (an O3 finding)
    is a failure. Reference: the ROADMAP rule, as plan A6 (reproducibility
    tiers) quotes it. A relative difference of 5e-6 on a class (g) leaf
    declares 1e-4 (10 x 5e-6 = 5e-5, rounded up to 1e-4), with no O3
    finding. A relative difference of 2e-3 declares 1e-1, an O3 finding.
    """
    gpu = lambda t: edit(
        edit(t, f"{PROV}/backend", "gpu"), f"{PROV}/kind", "gpu"
    )
    ref = gpu(make())
    res = run(
        ref, edit(gpu(make()), f"{S}/scores/A1/mse/1LT", 0.2 * (1 + 5e-6))
    )
    assert res.tier.name == "T0" and res.exit_code == 0
    assert row(res, f"{S}/scores/A1/mse/1LT").outcome == "measured"
    assert (
        res.declared["(b) to (g)"]["declared"] == 1e-4
        and not res.declared["(b) to (g)"]["o3"]
    )
    res = run(
        ref, edit(gpu(make()), f"{S}/scores/A1/mse/1LT", 0.2 * (1 + 2e-3))
    )
    assert res.exit_code == 1 and res.declared["(b) to (g)"]["o3"]
    assert run(ref, edit(gpu(make()), f"{S}/H3c/n_states", 79)).exit_code == 1
    res = run(ref, gpu(make()))
    assert res.exit_code == 0 and res.declared["(b) to (g)"]["declared"] is None
    assert any(
        "bitwise on the same device type" in ln
        for ln in cr.render(res, "a", "b")
    )


# Tolerances at 0.5 and 2 times their value
def at(
    tier: str,
    path: str,
    ref_value: float,
    tol_abs: float,
    factor: float,
    **extra: object,
) -> "cr.Comparison":
    """Compare a pair of tier ``tier`` in which ``path`` moves from
    ``ref_value`` by ``factor * tol_abs``.
    """
    ref, new = tier_pair(tier, **extra)
    edit(ref, path, ref_value)
    edit(new, path, ref_value + factor * tol_abs)
    return run(ref, new)


# (path, reference value, tolerance in absolute terms computed by hand from the
# plan's formula)
SHARED_RULES = {
    # Plan A6, tier T1: cp chain |d| <= 1e-12 |ref|. The chain tag comes
    # from the rule table of compare_pilot.
    "cp chain": (f"{S}/H1b/CP/slope", 2.0, 1e-12 * 2.0),
    "cp chain (mse)": (f"{S}/scores/A0/mse/1LT", 0.1, 1e-12 * 0.1),
    "oracle chain": (
        "robustness/lorenz63/Lambda_fin(eps=1rho)/corr_fin_vs_linear",
        0.7,
        1e-12 * 0.7,
    ),
    "fixture chain": (
        f"{S}/validation/integrator_max_dev_sigma",
        1e-6,
        1e-12 * 1e-6,
    ),
    "dynamics chain": (f"{S}/context/obs_scale", 1.5, 1e-12 * 1.5),
    # V1 (Jacobian check) |de| <= 1e-12 absolute, V2 (CRLB ratio) <= 1e-10
    # relative. CRLB is the Cramer-Rao lower bound.
    "V1 delay": (f"{S}/validation/delay_jacobian_rel_err", 1e-9, 1e-12),
    "V1 gain": (f"{S}/validation/gain_rel_err", 2e-9, 1e-12),
    "V2": (f"{S}/validation/crlb_ratio_median", 1.0, 1e-10),
    # class (a): 1e-4 max(|lo|, |hi|) of the reference interval [0.6, 1.2], for
    # the point and the endpoints
    "QoI point": (f"{S}/H3c/A5_over_A4_mse", 0.9, 1e-4 * 1.2),
    "QoI lo": (f"{S}/H3c/ci/[0]", 0.6, 1e-4 * 1.2),
    "QoI hi": (f"{S}/H3c/ci/[1]", 1.2, 1e-4 * 1.2),
    "QoI H2c": (f"{S}/H2c/A4_minus_A2/mean", 0.5, 1e-4 * 0.8),
    # classes (b) to (g): rel <= tol_other = 1e-4 with the class scale
    "class b": (f"{S}/weight_profile/median/[0]", 0.5, 1e-4 * 0.5),
    "class c": (f"{S}/km_curves/A1/[2]", 0.5, 1e-4 * 0.5),
    "class d": (f"{S}/H2e/corr_curve/0.01/10000", 0.5, 1e-4 * 0.5),
    "class e": (f"{S}/H3a/logrank_p_raw/[1]", 0.2, 1e-4 * 0.2),
    "class f": (f"{S}/Q-N/oracle/logit_w_interior/r2_four", 0.4, 1e-4 * 0.4),
    "class g": (f"{S}/scores/A1/mse/1LT", 0.2, 1e-4 * 0.2),
}


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
@pytest.mark.parametrize("name", sorted(SHARED_RULES))
def test_every_shared_rule_passes_at_half_its_tolerance_and_fails_at_double(
    tier: str, name: str
) -> None:
    """Each tolerance of T1 to T3 passes at 0.5 times and fails at 2 times.

    The rules are those of plan A6 (reproducibility tiers) and of plan B1
    items 4 (scale classes and the 10x rule) and 5 (TD statistic).
    Reference: the numbers of the plan, evaluated by hand in
    ``SHARED_RULES``. A tolerance is the number times the class scale. For
    classes (b) to (g) the scale is the size of the reference value, because
    each reference here is above its floor. Tolerance: the factors 0.5 and 2
    leave a factor-of-two margin around round-off (1e-16 relative).
    """
    path, value, tol = SHARED_RULES[name]
    low = at(tier, path, value, tol, 0.5)
    assert row(low, path).outcome == "pass", (name, row(low, path))
    assert low.exit_code == 0
    high = at(tier, path, value, tol, 2.0)
    assert (
        row(high, path).outcome in ("FAIL", "FINDING") and high.exit_code == 1
    )


def test_class_b_to_g_exceedance_is_a_finding_others_fail() -> None:
    """An exceedance in classes (b) to (g) is a FINDING, the others FAIL.

    A FINDING is listed, as plan B1 item 4 (scale classes and the 10x rule)
    says.
    """
    assert (
        row(
            at("T1", *SHARED_RULES["class g"], 2.0), SHARED_RULES["class g"][0]
        ).outcome
        == "FINDING"
    )
    assert (
        row(
            at("T1", *SHARED_RULES["QoI point"], 2.0),
            SHARED_RULES["QoI point"][0],
        ).outcome
        == "FAIL"
    )
    assert (
        row(
            at("T1", *SHARED_RULES["cp chain"], 2.0),
            SHARED_RULES["cp chain"][0],
        ).outcome
        == "FAIL"
    )


def test_tol_other_replaces_the_class_tolerance_of_b_to_g_only() -> None:
    """``--tol-other`` sets the tolerance of classes (b) to (g) only.

    It is the tolerance declared from the rehearsal runs R1 and R2. The
    numbers of plan A6 (reproducibility tiers) for the other rules stay.
    """
    path, value, _ = SHARED_RULES["class g"]
    ref, new = tier_pair("T1")
    edit(new, path, value * (1 + 5e-5))
    assert run(ref, new, tol_other=1e-4).exit_code == 0
    assert run(ref, new, tol_other=1e-5).exit_code == 1
    path, value, _ = SHARED_RULES["QoI point"]
    edit(new, f"{S}/scores/A1/mse/1LT", 0.2)
    edit(new, path, value + 2e-4 * 1.2)
    assert (
        run(ref, new, tol_other=1e-4).exit_code == 1
    )  # the QoI rule of plan A6 is not an option


def test_tol_other_above_the_o3_ceiling_is_refused() -> None:
    """A class tolerance above 1e-4 is an O3 finding, and is refused.

    Plan A6 (reproducibility tiers) does not let the tool adopt it.
    ``compare_trees`` raises, the command line exits 2 with a message, and
    nothing prints PASS. The ceiling itself (1e-4) is accepted.
    """
    ref, new = tier_pair("T1", **{f"{S}__scores__A1__mse__1LT": 0.3})
    for bad in (1.0, 1e-3, 1.0000001e-4):
        with pytest.raises(cr.ToolError):
            run(ref, new, tol_other=bad)
    assert run(ref, new, tol_other=1e-4).exit_code == 1
    for bad in (0.0, -1e-5, math.nan):
        with pytest.raises(cr.ToolError):
            run(ref, new, tol_other=bad)


# Scale classes of math note M2 (scale floors): the floor binds
FLOOR_CASES = {
    # path, ref value, class, scale s by hand
    "a": (
        f"{S}/H3c/A5_over_A4_mse",
        0.9,
        "a",
        1.2,
    ),  # max(|lo|, |hi|) of [0.6, 1.2]
    "b": (
        f"{S}/weight_profile/median/[0]",
        0.001,
        "b",
        0.01,
    ),  # max(|ref|, 0.01)
    "c": (
        f"{S}/km_curves/A1/[2]",
        0.001,
        "c",
        1 / 80,
    ),  # max(|ref|, 1/n), n = n_test = 80
    "d": (
        f"{S}/H2e/corr_curve/0.01/10000",
        0.05,
        "d",
        1 / math.sqrt(80),
    ),  # max(|ref|, 1/sqrt n)
    "e": (f"{S}/H3a/logrank_p_raw/[0]", 0.0001, "e", 1e-3),  # max(|ref|, 1e-3)
    "f": (
        f"{S}/Q-N/oracle/logit_w_interior/r2_four",
        0.004,
        "f",
        0.01,
    ),  # max(|ref|, 0.01)
    "g": (f"{S}/scores/A1/mse/1LT", 0.2, "g", 0.2),  # |ref|
}


@pytest.mark.parametrize("letter", sorted(FLOOR_CASES))
def test_scale_class_rel_is_delta_over_the_hand_scale(letter: str) -> None:
    """One hand case per class: ``rel = |d| / s``, the floor binding.

    The scale ``s`` is decided by hand. Reference: the class table of plan
    B1 item 4 (scale classes and the 10x rule). Tolerance: relative 1e-9 on
    the quotient. The difference of two doubles near 1 has an absolute error
    of one unit in the last place (1.1e-16). This is 4e-11 relative to a
    delta of 3e-6.
    """
    path, value, cls, scale = FLOOR_CASES[letter]
    ref, new = tier_pair("T3")
    edit(ref, path, value)
    delta = 3e-6
    edit(new, path, value + delta)
    r = row(run(ref, new), path)
    assert r.cls == cls
    assert r.rel == pytest.approx(delta / scale, rel=1e-9)


def test_class_a_endpoint_uses_interval_scale_zero_interval_exact() -> None:
    """Class (a) endpoints share the scale of their interval. If lo = hi = 0,
    any difference has infinite relative size.
    """
    ref, new = tier_pair("T3")
    edit(new, f"{S}/H3c/ci/[0]", 0.6 + 6e-5)
    r = row(run(ref, new), f"{S}/H3c/ci/[0]")
    assert r.cls == "a" and r.rel == pytest.approx(6e-5 / 1.2, rel=1e-9)
    edit(ref, f"{S}/H3c/ci", [0.0, 0.0])
    edit(ref, f"{S}/H3c/A5_over_A4_mse", 0.0)
    edit(new, f"{S}/H3c/ci", [0.0, 0.0])
    edit(new, f"{S}/H3c/A5_over_A4_mse", 1e-30)
    r = row(run(ref, new), f"{S}/H3c/A5_over_A4_mse")
    assert r.rel == math.inf and r.outcome == "FAIL"


def test_class_g_exact_zero_requires_equality() -> None:
    """Class (g): a leaf that is exactly 0 in the reference (such as an A*
    regret) must stay 0; 1e-30 fails (relative size infinite).
    """
    ref, new = tier_pair("T1", **{f"{S}__scores__A*__regret__1LT": 1e-30})
    r = row(run(ref, new), f"{S}/scores/A*/regret/1LT")
    assert r.rel == math.inf and r.outcome == "FINDING"


def test_every_float_leaf_without_a_rule_is_counted_in_the_default_class() -> (
    None
):
    """A float leaf that no class names lands in class (g) with the
    ``defaulted`` flag, and is counted.
    """
    ref, new = tier_pair("T3")
    edit(ref, f"{S}/novel_block", {"x": 1.0})
    edit(new, f"{S}/novel_block", {"x": 1.0000001})
    r = row(run(ref, new), f"{S}/novel_block/x")
    assert r.cls == "g" and r.defaulted
    assert run(ref, new).declared["(b) to (g)"]["defaulted"] >= 1


# Rules for the LM summaries
def lm_path(name: str, kind: str | None = None) -> str:
    """Return the LM summary leaf of the V3 cell: the pooled block, or one of
    the kinds ``oracle``, ``eval``, ``check``.
    """
    return f"{CELL}/lm/" + (f"by_kind/{kind}/" if kind else "") + name


def lm_at(
    tier: str,
    name: str,
    ref_value: float,
    new_value: float,
    kind: str | None = None,
) -> "cr.Comparison":
    """Move one LM summary (pooled or of a kind) from ``ref_value`` to
    ``new_value``.
    """
    ref, new = tier_pair(tier)
    edit(ref, lm_path(name, kind), ref_value)
    edit(new, lm_path(name, kind), new_value)
    return run(ref, new)


def test_t1_lm_summaries_follow_their_rules() -> None:
    """Under T1, the LM summaries follow their rules, on real leaf shapes.

    The rules are those of plan A6 (reproducibility tiers) and the LM bands,
    item (i). ``fraction_no_decrease`` must be exact. ``median_iterations``
    must be within 1 (a move of 0.5 passes, 2 fails). ``median_residual``
    must be within 1e-8 relative (0.5 times passes, 2 times fails).
    """
    p = lm_path
    assert (
        row(
            lm_at("T1", "fraction_no_decrease", 0.04, 0.04 + 1e-15),
            p("fraction_no_decrease"),
        ).outcome
        == "FAIL"
    )
    assert (
        row(
            lm_at("T1", "median_iterations", 8.0, 8.5), p("median_iterations")
        ).outcome
        == "pass"
    )
    assert (
        row(
            lm_at("T1", "median_iterations", 8.0, 10.0), p("median_iterations")
        ).outcome
        == "FAIL"
    )
    assert (
        row(
            lm_at("T1", "median_residual", 0.5, 0.5 * (1 + 0.5e-8)),
            p("median_residual"),
        ).outcome
        == "pass"
    )
    assert (
        row(
            lm_at("T1", "median_residual", 0.5, 0.5 * (1 + 2e-8)),
            p("median_residual"),
        ).outcome
        == "FAIL"
    )


def solve_move(p_ref: float, factor: float) -> float:
    """Return the move ``m`` with ``m = factor * bound(p_ref + m/2)``.

    The bound is ``3 sqrt(2 pbar (1 - pbar)/100) + 1/100`` at ``pbar = p_ref +
    m/2`` (the tool's ``pbar`` is the mean of the two fractions). It is solved
    by fixed-point iteration, which converges here because the map is a
    contraction (slope about 0.1 for factor 0.5 and 0.3 for factor 2).
    """
    bound = lambda pbar: 3 * math.sqrt(2 * pbar * (1 - pbar) / 100) + 1 / 100
    m = 0.1
    for _ in range(200):
        m = factor * bound(p_ref + m / 2)
    assert m == pytest.approx(factor * bound(p_ref + m / 2), rel=1e-14)
    return m


@pytest.mark.parametrize("tier", ["T2", "T3"])
def test_t2_rules_fraction_no_decrease_uses_the_two_proportion_bound(
    tier: str,
) -> None:
    """Under T2, ``fraction_no_decrease`` uses the two-proportion bound.

    The bound is ``|d| <= 3 sqrt(2 pbar (1 - pbar) / n) + 1/n``, with n =
    n_estimates = 100 (LM bands, item (ii)). It applies for T2 on every kind
    and for T3 on the ``eval`` kind. Reference: the formula by hand. The
    moves are solved for exactly 0.5 times and 2 times the bound from p_ref
    = 0.10: m = 0.5 bound(0.10 + m/2) gives m = 0.0784, and m = 2 bound(0.10
    + m/2) gives m = 0.4108. Tolerance: the tool's |b - a| has one unit in
    the last place (1e-16) on a move of 0.08 to 0.45. Thus the ratios are
    0.5 and 2 to within 1e-9.
    """
    p = lm_path("fraction_no_decrease", "eval")
    half, double = solve_move(0.10, 0.5), solve_move(0.10, 2.0)
    # hand check of the fixed points: m = 0.07843, pbar = 0.13922, bound = 3
    # sqrt(2 x 0.13922 x 0.86078 / 100) + 0.01 = 0.15687 = 2 m. Also m =
    # 0.41081, pbar = 0.30541, bound = 0.20541 = m / 2 (digits typed from that
    # hand calculation)
    assert half == pytest.approx(0.07843, abs=1e-5) and double == pytest.approx(
        0.41081, abs=1e-5
    )
    res = lm_at(tier, "fraction_no_decrease", 0.10, 0.10 + half, "eval")
    assert row(res, p).outcome == "pass" and row(res, p).metric / row(
        res, p
    ).tol == pytest.approx(0.5, rel=1e-9)
    res = lm_at(tier, "fraction_no_decrease", 0.10, 0.10 + double, "eval")
    assert row(res, p).outcome == "FAIL" and row(res, p).metric / row(
        res, p
    ).tol == pytest.approx(2.0, rel=1e-9)


def test_t3_keeps_t1_lm_rules_for_oracle_check_and_pooled() -> None:
    """T3 keeps the T1 LM rules for the oracle, check and pooled blocks.

    Plan A6 (reproducibility tiers) defines T3 as the network chain under
    the T2 rules and the other chains under the T1 rules. With only the
    weights differing, a one-ulp move of ``fraction_no_decrease`` fails (T1:
    exact) in the pooled block and the ``oracle`` and ``check`` kinds. It
    passes in the ``eval`` kind (T2 band) and in every kind under T2. In the
    same way, a 2e-8 relative move of ``median_residual`` fails under the T1
    rules. Under the T2 rules it is NOT COMPUTED (order-statistic band).
    """
    for kind, t3_outcome in (
        (None, "FAIL"),
        ("oracle", "FAIL"),
        ("check", "FAIL"),
        ("eval", "pass"),
    ):
        path = lm_path("fraction_no_decrease", kind)
        assert (
            row(
                lm_at("T3", "fraction_no_decrease", 0.04, 0.04 + 1e-15, kind),
                path,
            ).outcome
            == t3_outcome
        ), kind
        assert (
            row(
                lm_at("T2", "fraction_no_decrease", 0.04, 0.04 + 1e-15, kind),
                path,
            ).outcome
            == "pass"
        ), kind
    mr = lambda kind: lm_path("median_residual", kind)
    assert (
        row(
            lm_at("T3", "median_residual", 0.5, 0.5 * (1 + 2e-8), "oracle"),
            mr("oracle"),
        ).outcome
        == "FAIL"
    )
    assert (
        row(
            lm_at("T3", "median_residual", 0.5, 0.5 * (1 + 2e-8), "eval"),
            mr("eval"),
        ).outcome
        == "NOT COMPUTED"
    )
    assert (
        row(
            lm_at("T2", "median_residual", 0.5, 0.5 * (1 + 2e-8), "oracle"),
            mr("oracle"),
        ).outcome
        == "NOT COMPUTED"
    )


@pytest.mark.parametrize("tier", ["T2", "T3"])
def test_t2_rules_other_lm_fractions_keep_class_c_and_print_the_band(
    tier: str,
) -> None:
    """``fraction_above_chi2`` (eval kind) keeps class (c) under T2.

    Plan A6 (reproducibility tiers) gives it no T2 tolerance. Thus class (c)
    applies (strict), and the band is printed as information.
    """
    r = row(
        lm_at(tier, "fraction_above_chi2", 0.02, 0.03, "eval"),
        lm_path("fraction_above_chi2", "eval"),
    )
    assert (
        r.cls == "c"
        and r.outcome == "FINDING"
        and "two-proportion band" in r.note
    )


def test_median_iterations_is_excluded_from_the_10x_maximum() -> None:
    """Integer-valued ``median_iterations`` is not in the 10x maximum.

    Math note M2 (scale floors), item (h), excludes it.
    """
    res = lm_at("T1", "median_iterations", 8.0, 9.0)
    assert res.declared["(b) to (g)"]["n"] == 0


def test_dump_dependent_lm_checks_are_not_computed_exit_2() -> None:
    """LM checks that need the per-state dump are NOT COMPUTED.

    These are the T1 check per estimate and the T2/T3 order-statistic bands.
    The dump is ``states/<system>.npz``. The exit code is 2 by default, and
    0 with ``--allow-not-computed`` (for a pair without a failure).
    """
    for tier, text in (
        ("T1", "per-estimate"),
        ("T2", "order-statistic"),
        ("T3", "order-statistic"),
    ):
        ref, new = tier_pair(tier)
        res = cr.compare_trees(ref, new)
        assert res.exit_code == 2 and any(
            text in item for item in res.not_computed
        )
        assert run(ref, new).exit_code == 0
        assert "NOT COMPUTED:" in "\n".join(cr.render(res, "a", "b"))
    ref, new = tier_pair("T1", **{f"{S}__scores__A1__mse__1LT": 0.3})
    assert (
        cr.compare_trees(ref, new).exit_code == 1
    )  # a failure outranks "not computed"
    ref, new = make(), make()
    assert cr.compare_trees(ref, new).exit_code == 0  # T0 needs no dump


# Discrete counts
def scope_case(
    count_edits: dict,
    leaf: str = f"{S}/H3c/A5_over_A4_mse",
    ref_value: float = 0.9,
    factor: float = 0.5,
    tier: str = "T1",
) -> "cr.Comparison":
    """Move H3c's estimate by ``factor`` x 0.1 hw (hw = 0.3) while the given
    counts differ.
    """
    ref, new = tier_pair(tier, **count_edits)
    edit(ref, leaf, ref_value)
    edit(new, leaf, ref_value + factor * 0.1 * 0.3)
    return run(ref, new)


@pytest.mark.parametrize(
    "counts",
    [
        {f"{S}__H3c__n_states": 79},  # a state count of the block
        {f"{S}__fitted__chosen_K": 4},  # K reaches H3c
        {
            f"{CELL}__counts__error_clips": 3
        },  # a clip count reaches the whole system
        {
            f"{CELL}__by_kind__oracle__counts__error_clips_cp": 2
        },  # clip counters of any name starting error_clips
        {
            f"{CELL}__counts__invariant_mean_replacements": 1
        },  # a replacement count
    ],
)
def test_a_discrete_count_of_the_scope_licenses_0_1_hw_and_not_more(
    counts: dict,
) -> None:
    """A differing discrete count licenses ``|d| <= 0.1 hw``, and not more.

    Plan A6 (reproducibility tiers): in a block where a discrete count
    differs, ``|d| <= 0.1 hw`` replaces the tolerance. Reference: hw = (1.2
    - 0.6)/2 = 0.3 for the reference interval, so 0.1 hw = 0.03. A move of
    0.5 times passes and 2 times fails. The same move without a differing
    count fails (the QoI rule gives 1e-4 x 1.2 = 1.2e-4).
    """
    path = f"{S}/H3c/A5_over_A4_mse"
    assert row(scope_case(counts), path).outcome == "pass"
    assert row(scope_case(counts, factor=2.0), path).outcome == "FAIL"
    assert row(scope_case({}), path).outcome == "FAIL"


def test_scope_is_causal_not_global() -> None:
    """A count licenses only the blocks it can affect.

    A state count of H3c does not license H2c. K licenses H3c but not H2c.
    ``best_single`` licenses H2c only (and not H3c).
    """
    h2c = f"{S}/H2c/A4_minus_A2/mean"  # hw = 0.3
    assert (
        row(scope_case({f"{S}__H3c__n_states": 79}, h2c, 0.5), h2c).outcome
        == "FAIL"
    )
    assert (
        row(scope_case({f"{S}__fitted__chosen_K": 4}, h2c, 0.5), h2c).outcome
        == "FAIL"
    )
    assert (
        row(scope_case({f"{S}__H2c__best_single": "A2"}, h2c, 0.5), h2c).outcome
        == "pass"
    )
    assert (
        row(
            scope_case({f"{S}__H2c__best_single": "A2"}),
            f"{S}/H3c/A5_over_A4_mse",
        ).outcome
        == "FAIL"
    )


def two_system_pair(**edits: object) -> "cr.Comparison":
    """Build a pair with two systems whose device differs (tier T1).

    Both systems' H3c estimates move by 0.5 x 0.1 hw (= 0.015), and the given
    leaves (paths with ``__`` for ``/``) are edited on the new run.
    """
    ref, new = make(("lorenz63", "rossler")), make(("lorenz63", "rossler"))
    edit(new, f"{PROV}/backend", "gpu")
    for system in ("lorenz63", "rossler"):
        edit(new, f"systems/{system}/H3c/A5_over_A4_mse", 0.915)
    for path, value in edits.items():
        edit(new, path.replace("__", "/"), value)
    return run(ref, new)


def test_a_clip_count_licenses_its_own_system_only() -> None:
    """A clip count licenses its own system only, on real ``handling`` shapes.

    ``handling/totals`` and ``by_system`` are sums or mirrors of the counts
    of each system. If the clip count of rossler increases by 1, its cell,
    its totals, the top-level ``by_system/rossler`` and the top-level
    ``totals`` all differ. Then:

    * The H3c move of rossler (0.015 = 0.5 x 0.1 hw) passes, because its own
      cell count licenses it. The move of lorenz63, whose counts did not
      move, fails. A system of None must not match every system.
    * The mirrors are listed and open no scope. With only the mirrors moved,
      neither system is licensed.
    """
    h3c = lambda s: f"systems/{s}/H3c/A5_over_A4_mse"
    cell = "systems/rossler/handling/cells/V3-cp-horizon/counts/error_clips"
    full = two_system_pair(
        **{
            cell: 1,
            "systems__rossler__handling__totals__error_clips": 1,
            "handling__by_system__rossler__error_clips": 1,
            "handling__totals__error_clips": 1,
        }
    )
    assert (
        row(full, h3c("rossler")).outcome == "pass"
        and row(full, h3c("lorenz63")).outcome == "FAIL"
    )
    for mirror in (
        "handling/totals/error_clips",
        "handling/by_system/rossler/error_clips",
        "systems/rossler/handling/totals/error_clips",
    ):
        assert (
            row(full, mirror).outcome == "listed"
            and "opens no scope" in row(full, mirror).note
        )
    assert (
        row(full, cell).outcome == "listed"
        and "opens no scope" not in row(full, cell).note
    )
    only = two_system_pair(
        **{
            "handling__totals__error_clips": 1,
            "handling__by_system__rossler__error_clips": 1,
            "systems__rossler__handling__totals__error_clips": 1,
        }
    )
    assert (
        row(only, h3c("rossler")).outcome == "FAIL"
        and row(only, h3c("lorenz63")).outcome == "FAIL"
    )


@pytest.mark.parametrize(
    "path",
    [
        f"{CELL}/counts/zero_variance_corr",
        f"{CELL}/counts/lm_nonfinite_cost",
        f"{CELL}/counts/gain_floor",
        f"{CELL}/denominators/estimates",
        f"{CELL}/lm/n_estimates",
        f"{CELL}/lm/nonfinite_residuals",
        f"{CELL}/lm/gof_dof",
        f"{S}/handling/fitting/counts/empty_regime_fallback",
        f"{S}/handling/fitting/denominators/pools",
        f"{S}/handling/result_counts/H3c%2Fn_failed_resamples",
        f"{S}/handling/result_counts/"
        "gain_bound%2Fn_screened_out%2Fnegative_covariance",
        f"{S}/handling/result_counts/H1a%2Fn_excluded_nonfinite",
        "handling/failed_variants",
    ],
)
def test_other_integers_are_not_licensing_counts_and_fail(path: str) -> None:
    """A differing integer that is not a listed count is exact: it FAILS.

    It also licenses nothing. These integers are the other ``handling``
    counters, denominators other than the states, LM ``n_estimates``, and
    the non-finite, fallback, warning and failed-resample counts. H3c at 0.5
    x 0.1 hw still fails. Reference: the list of plan A6 (reproducibility
    tiers), as the plan quotes it.
    """
    ref, new = tier_pair("T1")
    edit(new, path, get(ref, path) + 1)
    edit(new, f"{S}/H3c/A5_over_A4_mse", 0.915)
    res = run(ref, new)
    assert (
        row(res, path).outcome == "FAIL"
        and row(res, f"{S}/H3c/A5_over_A4_mse").outcome == "FAIL"
    )


def test_state_denominator_and_top_level_counts_open_no_scope() -> None:
    """The state denominator and the top-level counts open no scope.

    The state denominator (``n_states``) is on the list of plan A6
    (reproducibility tiers). Like the top-level ``handling`` sums, it opens
    no scope. It is listed, not failed.
    """
    for path in (f"{CELL}/denominators/states", "handling/totals/nu_cap_clips"):
        ref, new = tier_pair("T1")
        edit(new, path, get(ref, path) + 1)
        edit(new, f"{S}/H3c/A5_over_A4_mse", 0.915)
        res = run(ref, new)
        assert (
            row(res, path).outcome == "listed"
            and row(res, f"{S}/H3c/A5_over_A4_mse").outcome == "FAIL"
        )


def test_only_k_reaches_the_k_shaped_leaves() -> None:
    """A differing integer of a K-shaped leaf is exact unless K differs.

    The leaves are of ``H3a`` (``n_per_regime``) or ``regime_curve``. If K
    differs in its system, the integer is listed as following K. It is
    never a licensing count itself.
    """
    path = f"{S}/H3a/n_per_regime/[0]"
    res = run(*tier_pair("T1", **{path.replace("/", "__"): 31}))
    assert row(res, path).outcome == "FAIL"
    res = run(
        *tier_pair(
            "T1", **{path.replace("/", "__"): 31, f"{S}__fitted__chosen_K": 4}
        )
    )
    assert (
        row(res, path).outcome == "listed"
        and row(res, path).rule == "follows a differing K"
    )
    other = f"{S}/regime_curve/realized_K/2"
    res = run(*tier_pair("T1", **{other.replace("/", "__"): 3}))
    assert row(res, other).outcome == "listed"  # realized_K is K itself


@pytest.mark.parametrize(
    "path",
    [
        f"{S}__fitted__analog_proxy__nfev",
        f"{S}__fitted__analog_proxy__status",
        f"{S}__fitted__a5_leaf_digest",
    ],
)
def test_new_integers_are_listed_and_license_nothing(path: str) -> None:
    """A differing ``nfev``, ``status`` or leaf-index digest is only listed.

    The leaf-index digest is that of the calibration and test states. Plan B1
    item 3 (discrete counts) prints these differences, not as failures. They
    do not license the 0.1 hw exception (H3c at 0.5 x 0.1 hw still fails).
    """
    value = dig("z") if path.endswith("digest") else 99
    res = scope_case({path: value})
    leaf = row(res, path.replace("__", "/"))
    assert leaf.outcome == "listed" and leaf.cls == "chain head"
    assert row(res, f"{S}/H3c/A5_over_A4_mse").outcome == "FAIL"


def test_integer_leaf_outside_the_exception_list_is_exact() -> None:
    """``chosen_width`` is not a listed count, so a difference FAILS (exact).

    The list is that of plan A6 (reproducibility tiers).
    """
    path = f"{S}/validation/estimators/('lorenz63', 7, 5, 0.01)/chosen_width"
    res = run(*tier_pair("T1", **{path.replace("/", "__"): 64}))
    assert row(res, path).outcome == "FAIL" and res.exit_code == 1


def test_fitted_proxy_coefficients_are_reported_with_no_tolerance() -> None:
    """The coefficients of the tolerance-stopped fit are only reported.

    They are chain heads (math note M2 (scale floors), item (h)), and the
    tool never fails them.
    """
    path = f"{S}/fitted/analog_proxy/floor"
    res = run(*tier_pair("T3", **{path.replace("/", "__"): 0.0100001}))
    assert row(res, path).outcome == "reported" and res.exit_code == 0
    assert res.declared["(b) to (g)"]["n"] == 0


# Verdicts, categorical leaves, structure and config
def test_verdict_difference_is_def_in_t1_to_t3_reported_in_td() -> None:
    """A verdict difference is a DEF in T1 to T3, and only reported in TD.

    Plan A6 (reproducibility tiers) requires identical verdicts in T1 to T3
    (a DEF line, exit 1).
    """
    for tier in ("T1", "T2", "T3"):
        for path, value in (
            (f"{S}/H3c/verdict", "supported"),
            (f"{S}/H1b/pass", True),
            ("verdicts/H3c/verdict", "supported"),
            ("verdicts/H3c/by_system/lorenz63", "supported"),
        ):
            res = run(*tier_pair(tier, **{path.replace("/", "__"): value}))
            assert row(res, path).outcome == "DEF" and res.exit_code == 1
            assert any(
                ln.startswith("DEF:") and path in ln
                for ln in cr.render(res, "a", "b")
            )
    ref, new = td_pair()
    edit(new, f"{S}/H3c/verdict", "supported")
    res = run(ref, new)
    assert res.tier.name == "TD" and res.exit_code == 0
    assert row(res, f"{S}/H3c/verdict").outcome == "reported"
    assert "verdict-type leaves differ" in "\n".join(cr.render(res, "a", "b"))


def test_non_verdict_text_and_a_type_change_fail_exactly() -> None:
    """A text leaf that is not a verdict, and a float that became an int, have
    no tolerance: both FAIL.
    """
    res = run(*tier_pair("T1", **{f"{S}__H3c__reason": "other"}))
    assert row(res, f"{S}/H3c/reason").outcome == "FAIL"
    res = run(*tier_pair("T1", **{f"{S}__scores__A1__mse__1LT": 1}))
    assert (
        row(res, f"{S}/scores/A1/mse/1LT").outcome == "FAIL"
        and row(res, f"{S}/scores/A1/mse/1LT").kind == "type"
    )


def test_one_sided_leaves_fail_unless_a_count_explains_the_shape() -> None:
    """A leaf on one run only is a FAIL, but the length of a K-shaped list that
    follows a differing K is only listed.
    """
    res = run(*tier_pair("T1", **{f"{S}__H3c__extra": 1.0}))
    assert row(res, f"{S}/H3c/extra").outcome == "FAIL" and res.exit_code == 1
    ref, new = tier_pair(
        "T1", **{f"{S}__fitted__chosen_K": 4, f"{S}__H3a__chosen_K": 4}
    )
    edit(new, f"{S}/H3a/logrank_p_raw", [0.01, 0.2, 0.3])
    res = run(ref, new)
    assert (
        row(res, f"{S}/H3a/logrank_p_raw/[2]").outcome == "listed"
        and res.exit_code == 0
    )


def test_config_must_be_identical_except_the_seed_in_td() -> None:
    """A changed config is a different experiment: FAIL in every tier. In TD,
    only ``seed`` and ``seed_id`` are listed instead (the realizations differ by
    design).
    """
    res = run(*tier_pair("T1", **{"config__n_test": 81}))
    assert row(res, "config/n_test").outcome == "FAIL" and res.exit_code == 1
    ref, new = td_pair()
    edit(new, "config/seed", 8)
    assert row(run(ref, new), "config/seed").outcome == "listed"
    edit(new, "config/n_test", 81)
    assert run(ref, new).exit_code == 1


# H1a fit outputs, the OF-7 pointer line, and the census of untagged leaves
H1A = f"{S}/H1a/by_noise/0.01"


def with_h1a(tree: dict, **leaves: object) -> dict:
    """Add an ``H1a`` block shaped like the real one (fit outputs, ``ratio`` and
    its interval, the seeds by n_lib).
    """
    block = {
        "by_noise": {
            "0.01": {
                "fitted_inverse_dim": 0.55,
                "ci_inverse_dim": [0.48, 0.65],
                "floor_rms": 0.03,
                "ratio": 1.09,
                "ratio_ci": [0.96, 1.3],
                "median_seed_by_n_lib": {"1000": 0.16, "10000": 0.14},
            }
        },
        "inverse_dim_reference": 0.6,
        "n_states": 80,
        "verdict": "inconclusive",
    }
    tree["systems"]["lorenz63"]["H1a"] = block
    for path, value in leaves.items():
        edit(tree, path.replace("__", "/"), value)
    return tree


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
@pytest.mark.parametrize(
    "path, value",
    [
        (f"{S}/H1a/inverse_dim_reference", 0.6),
        (f"{H1A}/median_seed_by_n_lib/1000", 0.16),
        (f"{H1A}/median_seed_by_n_lib/10000", 0.14),
    ],
)
def test_cp_rule_applies_to_the_untagged_h1a_leaves(
    tier: str, path: str, value: float
) -> None:
    """Untagged H1a leaves of the cp chain meet the cp rule.

    ``inverse_dim_reference`` and ``median_seed_by_n_lib/*`` are untagged in
    the table of compare_pilot, but they are cp-chain outputs of H1a. The
    strict 1e-12 relative rule applies: a move of 0.5 x 1e-12 |ref| passes
    and 2 x fails.
    """
    low = tier_pair(tier)
    for tree in low:
        with_h1a(tree)
    edit(low[1], path, value * (1 + 0.5e-12))
    r = row(run(*low), path)
    assert (
        r.outcome == "pass" and r.rule == "cp chain relative" and r.tol == 1e-12
    )
    high = tier_pair(tier)
    for tree in high:
        with_h1a(tree)
    edit(high[1], path, value * (1 + 2e-12))
    assert row(run(*high), path).outcome == "FAIL"


def test_h1a_ratio_failures_keep_cp_rule_and_print_of7_pointer() -> None:
    """The H1a ``ratio`` leaves keep the cp rule and print the OF-7 pointer.

    Ruling OF-7 (H1a fit re-tag) puts four H1a fit leaves under the QoI
    rule: ``fitted_inverse_dim``, ``ci_inverse_dim/[0|1]`` and
    ``floor_rms``. A relative move of 1e-7 (the size on the kernel pair)
    passes for them and has no pointer. The ruling names only those four.
    ``ratio`` and ``ratio_ci`` come from the same ``curve_fit``, but keep
    cp 1e-12 and the pointer. Thus a 1e-7 move of them still FAILS (exit 1,
    nothing else loosened). The pointer is on three leaves for each (system,
    rho). A failure outside ``H1a/by_noise`` has no pointer, and a pass has
    none.
    """
    ref, new = tier_pair("T2")
    for tree in (ref, new):
        with_h1a(tree)
    for leaf, value in (
        ("fitted_inverse_dim", 0.55),
        ("floor_rms", 0.03),
        ("ratio", 1.09),
    ):
        edit(new, f"{H1A}/{leaf}", value * (1 + 1e-7))
    edit(new, f"{H1A}/ci_inverse_dim/[0]", 0.48 * (1 + 1e-7))
    edit(new, f"{H1A}/ratio_ci/[0]", 0.96 * (1 + 1e-7))
    edit(new, f"{H1A}/ci_inverse_dim/[1]", 0.65 * (1 + 1e-7))
    edit(new, f"{H1A}/ratio_ci/[1]", 1.3 * (1 + 1e-7))
    res = run(ref, new)
    # three leaves per (system, rho) carry the pointer: 3 systems x 2 rho x 3 =
    # 18 per pilot T2 pair
    assert sum(cr.OF7_POINTER in r.note for r in res.rows) == 3
    for leaf in (
        "fitted_inverse_dim",
        "floor_rms",
        "ci_inverse_dim/[0]",
        "ci_inverse_dim/[1]",
    ):
        r = row(res, f"{H1A}/{leaf}")
        assert r.outcome == "pass" and cr.OF7_POINTER not in r.note, leaf
    for leaf in ("ratio", "ratio_ci/[0]", "ratio_ci/[1]"):
        r = row(res, f"{H1A}/{leaf}")
        assert (
            r.outcome == "FAIL"
            and cr.OF7_POINTER in r.note
            and "2026-10-14-math-wu0003-9-q1.md" in r.note
        )
    assert res.exit_code == 1
    text = "\n".join(cr.render(res, "a", "b"))
    assert text.count("pointer: " + cr.OF7_POINTER) == 1
    for leaf, value in (
        ("median_seed_by_n_lib/1000", 0.16),
    ):  # not an OF-7 leaf
        edit(new, f"{H1A}/{leaf}", value * (1 + 1e-3))
    res = run(ref, new)
    for leaf in ("median_seed_by_n_lib/1000",):
        r = row(res, f"{H1A}/{leaf}")
        assert r.outcome == "FAIL" and cr.OF7_POINTER not in r.note, leaf
    ref, new = tier_pair("T2", **{f"{S}__H1b__CP__slope": 2.0 * (1 + 1e-7)})
    res = run(ref, new)
    assert (
        row(res, f"{S}/H1b/CP/slope").outcome == "FAIL"
        and cr.OF7_POINTER not in row(res, f"{S}/H1b/CP/slope").note
    )
    assert "pointer:" not in "\n".join(cr.render(res, "a", "b"))


def test_untagged_census_counts_hand_known_leaves() -> None:
    """The census of untagged float leaves matches tags known by hand.

    The census counts float leaves without a chain tag, by block, and the
    report prints it. An untagged float leaf is NOT COMPUTABLE (exit 2).

    Reference: a tree of six floats with tags known by hand.
    ``H1b/CP/slope`` is cp and ``H3c/A5_over_A4_mse`` is network (the table
    of ``compare_pilot``). ``H2e/corr_curve/..`` and
    ``scores/A*/regret/1LT`` have an override tag. ``config`` also has an
    override. ``novel_block/x`` is in no table. The census does not count
    integers and strings.
    """
    flat = cr.flatten(
        {
            "config": {"n_test": 1.0},
            "systems": {
                "lorenz63": {
                    "H1b": {"CP": {"slope": 1.0}},
                    "H3c": {"A5_over_A4_mse": 0.9, "n_states": 80},
                    "H2e": {"corr_curve": {"0.01": {"10000": 0.05}}},
                    "scores": {"A*": {"regret": {"1LT": 0.0}}},
                    "novel_block": {"x": 1.0},
                }
            },
        }
    )
    assert cr.untagged_census(flat) == {"novel_block": 1}
    ref, new = tier_pair("T3")
    edit(ref, f"{S}/novel_block", {"x": 1.0})
    edit(new, f"{S}/novel_block", {"x": 1.0000001})
    res = run(ref, new)
    assert (
        res.untagged == 1
        and res.census == {"novel_block": 1}
        and res.exit_code == 2
    )
    assert row(res, f"{S}/novel_block/x").outcome == "NOT COMPUTED"
    text = "\n".join(cr.render(res, "a", "b"))
    assert (
        "untagged 1" in text
        and "novel_block 1" in text
        and "NOT COMPUTABLE" in text
    )


# The K scope of the robustness variants, and the cp rule against the clip
# scope of a whole system
def with_robustness(tree: dict) -> dict:
    """Add two robustness variants shaped like the real ones.

    The real path is ``robustness/<s>/<variant>/``. Each variant has its own
    ``chosen_K`` and an H1b PLP slope with its interval (estimate 0.9,
    interval [0.6, 1.2]). A real variant holds ``H1b``, the ``H2a_*``
    leaves, ``A4_*``, ``mse_href`` and ``chosen_K``. A float leaf of a path
    outside the schema is NOT COMPUTABLE, so the test uses a real path.
    """
    tree["robustness"]["lorenz63"].update(
        {
            v: {"chosen_K": 3, "H1b": {"PLP": {"slope": 0.9, "ci": [0.6, 1.2]}}}
            for v in ("base", "misspec=0.1")
        }
    )
    return tree


def robustness_case(tier: str, **edits: object) -> "cr.Comparison":
    """Give both trees the variants, and move the main H3c estimate.

    The move is 0.5 x 0.1 hw (= 0.015). ``edits`` apply to the new run.
    """
    ref, new = tier_pair(tier)
    for tree in (ref, new):
        with_robustness(tree)
    edit(new, f"{S}/H3c/A5_over_A4_mse", 0.915)
    for path, value in edits.items():
        edit(new, path.replace("__", "/"), value)
    return run(ref, new)


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_a_robustness_k_reaches_its_own_variant_only(tier: str) -> None:
    """A K difference of a robustness variant reaches that variant only.

    A K difference at ``robustness/<s>/<variant>/chosen_K`` must not open
    the K blocks of the main system. Reference: a probe on the real P1
    schema. Control: without any count, the main H3c move (0.5 x 0.1 hw)
    fails. With the main ``fitted/chosen_K`` changed it passes (K reaches
    H3c). With only the K of the variant changed it fails again, and a
    differing main ``H3a`` integer is exact, not listed. The own K of the
    variant licenses its interval leaf (0.1 hw), and not that of the other
    variant.
    """
    h3c = f"{S}/H3c/A5_over_A4_mse"
    variant_k = "robustness/lorenz63/misspec=0.1/chosen_K"
    assert row(robustness_case(tier), h3c).outcome == "FAIL"
    assert (
        row(robustness_case(tier, **{f"{S}__fitted__chosen_K": 4}), h3c).outcome
        == "pass"
    )
    res = robustness_case(tier, **{variant_k.replace("/", "__"): 4})
    assert (
        row(res, variant_k).outcome == "listed"
        and row(res, h3c).outcome == "FAIL"
        and res.exit_code == 1
    )
    res = robustness_case(
        tier,
        **{variant_k.replace("/", "__"): 4, f"{S}__H3a__n_per_regime__[0]": 31},
    )
    assert row(res, f"{S}/H3a/n_per_regime/[0]").outcome == "FAIL"
    own, other = (
        "robustness/lorenz63/misspec=0.1/H1b/PLP/slope",
        "robustness/lorenz63/base/H1b/PLP/slope",
    )
    res = robustness_case(
        tier,
        **{
            variant_k.replace("/", "__"): 4,
            own.replace("/", "__"): 0.915,
            other.replace("/", "__"): 0.915,
        },
    )
    assert row(res, own).outcome == "pass" and row(res, other).outcome == "FAIL"


def test_a_main_system_k_one_sided_shape_is_not_excused_by_a_robustness_k() -> (
    None
):
    """The one-sided rule uses the same scope: a longer main ``H3a`` list is
    excused by the main K, not by a variant's K.
    """
    path = f"{S}/H3a/logrank_p_raw/[2]"
    res = robustness_case(
        "T1",
        **{
            "robustness__lorenz63__misspec=0.1__chosen_K": 4,
            "systems__lorenz63__H3a__logrank_p_raw": [0.01, 0.2, 0.3],
        },
    )
    assert row(res, path).outcome == "FAIL"
    res = robustness_case(
        "T1",
        **{
            f"{S}__fitted__chosen_K": 4,
            "systems__lorenz63__H3a__logrank_p_raw": [0.01, 0.2, 0.3],
        },
    )
    assert row(res, path).outcome == "listed"


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_a_differing_clip_count_does_not_license_the_h1a_fit_leaves(
    tier: str,
) -> None:
    """A clip count of the whole system does not license the H1a fit leaves.

    A cp-dependent leaf must not pass at 0.1 hw. Under ruling OF-7 (H1a fit
    re-tag), a relative move of 1e-7 passes the QoI rule. Thus the test
    moves the leaves by 1e-3 absolute, which the clip scope of the whole
    system would wrongly license.

    Hand numbers: ``ci_inverse_dim`` [0.48, 0.65] has s = 0.65, so the QoI
    tolerance is 6.5e-5, while 0.1 hw = 0.1 x 0.085 = 8.5e-3. A move of
    1e-3 FAILS the QoI rule and would pass at 0.1 hw. ``floor_rms`` (class
    g, 1e-4 |ref| = 3e-6) moved by 1e-4 is a FINDING and has no interval to
    license. With the cell ``error_clips`` increased by 1, they must all
    stay outside, while the network-chain H3c estimate passes at 0.5 x 0.1
    hw. A state count of the H1a block itself (block-local) licenses the
    interval leaves, as plan A6 (reproducibility tiers) says.
    """
    ref, new = tier_pair(tier)
    for tree in (ref, new):
        with_h1a(tree)
    edit(new, f"{CELL}/counts/error_clips", 1)
    edit(new, f"{S}/H3c/A5_over_A4_mse", 0.915)
    edit(new, f"{H1A}/fitted_inverse_dim", 0.55 + 1e-3)
    edit(new, f"{H1A}/floor_rms", 0.03 + 1e-4)
    edit(new, f"{H1A}/ci_inverse_dim/[0]", 0.48 + 1e-3)
    res = run(ref, new)
    assert row(res, f"{S}/H3c/A5_over_A4_mse").outcome == "pass"
    assert row(res, f"{H1A}/fitted_inverse_dim").outcome == "FAIL"
    assert row(res, f"{H1A}/ci_inverse_dim/[0]").outcome == "FAIL"
    assert row(res, f"{H1A}/floor_rms").outcome == "FINDING"
    edit(new, f"{CELL}/counts/error_clips", 0)
    edit(
        new, f"{S}/H1a/n_states", 79
    )  # block-local count of H1a: licenses its interval leaves
    res = run(ref, new)
    assert row(res, f"{H1A}/ci_inverse_dim/[0]").outcome == "pass"
    assert (
        row(res, f"{H1A}/ci_inverse_dim/[0]").rule == "discrete scope: 0.1 hw"
    )


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_a_differing_clip_count_does_not_license_the_h1a_ratio_and_its_interval(
    tier: str,
) -> None:
    """A clip count of the whole system does not license ``ratio`` or its CI.

    ``ratio`` and ``ratio_ci`` depend on the cp chain, so a clip count of the
    whole system (a PLP count) must not let them pass at 0.1 hw. Reference:
    the numbers of the plan, by hand. ``ratio`` 1.09 to 1.10 and
    ``ratio_ci/[1]`` 1.30 to 1.31 are moves of 0.01. These are far above
    1e-12 |ref| and also above 1e-4 s = 1.3e-4. They FAIL with no count, and
    still FAIL with the cell ``error_clips`` increased by 1 (the scope of the
    whole system). The network-chain H3c estimate moved by 0.5 x 0.1 hw
    passes with that count. A count of the block itself (``H1a/n_states``)
    licenses them, as plan A6 (reproducibility tiers) says.
    """
    ref, new = tier_pair(tier)
    for tree in (ref, new):
        with_h1a(tree)
    edit(new, f"{H1A}/ratio", 1.10)
    edit(new, f"{H1A}/ratio_ci/[1]", 1.31)
    for counts in (0, 1):
        edit(new, f"{CELL}/counts/error_clips", counts)
        edit(new, f"{S}/H3c/A5_over_A4_mse", 0.915)
        res = run(ref, new)
        assert (
            row(res, f"{H1A}/ratio").outcome == "FAIL"
            and row(res, f"{H1A}/ratio_ci/[1]").outcome == "FAIL"
        ), counts
        assert row(res, f"{H1A}/ratio").rule == "cp chain relative"
        assert (row(res, f"{S}/H3c/A5_over_A4_mse").outcome == "pass") == bool(
            counts
        )
    edit(new, f"{CELL}/counts/error_clips", 0)
    edit(new, f"{S}/H1a/n_states", 79)
    res = run(ref, new)
    assert (
        row(res, f"{H1A}/ratio").outcome == "pass"
        and row(res, f"{H1A}/ratio_ci/[1]").outcome == "pass"
    )


# The 10x rule
@pytest.mark.parametrize(
    "max_rel, expected",
    [
        (0.0, None),
        (1e-16, 1e-15),
        (3.97e-7, 1e-5),
        (2.94e-7, 1e-5),
        (1e-5, 1e-4),
        (1.0000001e-5, 1e-3),
        (4.99e-6, 1e-4),
        (5e-5, 1e-3),
        (9.9e-5, 1e-3),
        (1e-4, 1e-3),
        (math.inf, math.inf),
    ],
)
def test_ten_times_rule_rounds_up_to_a_power_of_ten(
    max_rel: float, expected: float | None
) -> None:
    """The 10x rule rounds 10 times the largest difference up to a power of 10.

    The rule is that of the ROADMAP. An exact power of ten stays. Reference:
    the rule by hand. 10 x 1e-5 = 1e-4 is already a power, so the result is
    1e-4. 10 x 1.0000001e-5 is above it, so the result is 1e-3. Zero gives
    "bitwise" (None). Tolerance: exact (decimal powers compare equal as
    doubles).
    """
    got = cr.declared_tolerance(max_rel)
    assert (
        got == expected
        if expected in (None, math.inf)
        else got == pytest.approx(expected, rel=1e-12)
    )


def test_declaration_per_class_group_and_the_o3_finding() -> None:
    """The declaration for each class group, and the O3 finding.

    The pair is synthetic and shaped like the kernel pair. For class (a), a
    largest relative difference of 3e-7 declares 1e-5. For classes (b) to
    (g), 4.99e-6 declares 1e-4. Neither is above the O3 ceiling. A relative
    difference of 2e-4 in (b) to (g) declares 1e-2, and the leaf is above
    the class tolerance (FINDING, exit 1). On a T2 pair the O3 line is
    information. On the T0 calibration pair it is an O3 finding itself.
    """
    ref, new = tier_pair("T2")
    edit(new, f"{S}/H3c/ci/[1]", 1.2 * (1 + 3e-7))  # rel to s = 1.2: 3e-7
    edit(
        new, f"{S}/weight_profile/median/[0]", 0.5 * (1 + 4.99e-6)
    )  # class b, rel 4.99e-6
    res = run(ref, new)
    assert (
        res.declared["(a)"]["declared"] == pytest.approx(1e-5)
        and not res.declared["(a)"]["o3"]
    )
    assert res.declared["(a)"]["max_rel"] == pytest.approx(3e-7, rel=1e-6)
    assert res.declared["(b) to (g)"]["declared"] == pytest.approx(1e-4)
    assert res.declared["(b) to (g)"]["max_rel"] == pytest.approx(
        4.99e-6, rel=1e-6
    )
    assert not res.declared["(b) to (g)"]["o3"] and res.exit_code == 0
    edit(new, f"{S}/scores/A1/mse/1LT", 0.2 * (1 + 2e-4))
    res = run(ref, new)
    assert (
        res.declared["(b) to (g)"]["declared"] == pytest.approx(1e-2)
        and res.declared["(b) to (g)"]["o3"]
    )
    assert (
        res.exit_code == 1
        and row(res, f"{S}/scores/A1/mse/1LT").outcome == "FINDING"
    )  # 2e-4 > 1e-4
    assert any("information" in ln for ln in cr.render(res, "a", "b"))


def test_ten_times_maximum_excludes_the_leaves_the_note_excludes() -> None:
    """The leaves that the math note excludes do not enter the 10x maximum.

    Math note M2 (scale floors), item (h), excludes integers, V1, V2, fitted
    coefficients, ``median_iterations`` and the leaves in a block with a
    differing discrete count. All of them differ greatly here, and the pool
    stays empty.
    """
    ref, new = tier_pair(
        "T3",
        **{
            f"{S}__validation__delay_jacobian_rel_err": 5e-10,
            f"{S}__validation__crlb_ratio_median": 1.01,
            f"{S}__fitted__analog_proxy__floor": 0.02,
            f"{CELL}__lm__median_iterations": 9.0,
            f"{S}__H3c__n_states": 79,
            f"{S}__H3c__A5_over_A4_mse": 0.91,
        },
    )
    res = run(ref, new)
    assert (
        res.declared["(a)"]["n"] == 0 and res.declared["(b) to (g)"]["n"] == 0
    )
    assert res.declared["(a)"]["declared"] is None


# TD statistic
def fixture_parts() -> dict:
    """Return the 18 primary parts of P0 and P1 (DEV-0)."""
    return json.loads(FIXTURE.read_text())["systems"]


def trees_from_fixture() -> tuple[dict, dict]:
    """Build two results trees whose primary parts are those of P0 and P1."""
    paths = {
        "H2a(i)": ("H2a", "median_range", "range_ci"),
        "H2a(ii) zero": ("H2a/part_ii/zero", "partial_corr", "ci"),
        "H2a(ii) interior": ("H2a/part_ii/interior", "partial_corr", "ci"),
        "H2b(i)": ("H2b/noise", "mean_state_spearman", "ci"),
        "H2b(ii)": ("H2b/library_change", "mean_change", "ci"),
        "H3c": ("H3c", "A5_over_A4_mse", "ci"),
    }
    systems = tuple(fixture_parts())
    out = []
    for run_key in ("p0", "p1"):
        tree = make(systems)
        for system, parts in fixture_parts().items():
            for name, (block, point, interval) in paths.items():
                node = get(tree, f"systems/{system}/{block}")
                node[point] = parts[name][run_key]["estimate"]
                node[interval] = parts[name][run_key]["ci"]
        out.append(tree)
    return out[0], out[1]


def test_td_statistic_on_the_p0_p1_parts_matches_the_independent_script() -> (
    None
):
    """The TD statistic on the P0 and P1 parts matches the independent script.

    The TD sums of squares are 12.65 (symmetric) and 11.99 (away), the
    largest |z| is 1.69 on 18 parts, and no part fails. Reference:
    ``m1_td_p0p1.log``, printed by the independent script ``m1_td_p0p1.py``
    (z_level 2.3940). This includes the values of the two parts where the
    forms differ most (Chua H3c: 1.34 and 1.02). Tolerance: the log prints
    two decimals, so absolute 0.005 on the sums and the parts.
    """
    tree0, tree1 = trees_from_fixture()
    td = cr.td_statistic(tree0, tree1)
    assert td["k"] == 18 and td["n_error"] == 0 and td["n_fail"] == 0
    assert td["sum_sym"] == pytest.approx(12.65, abs=0.005)
    assert td["sum_away"] == pytest.approx(11.99, abs=0.005)
    assert td["max_z"] == pytest.approx(1.69, abs=0.005)
    chua_h3c = next(
        p for p in td["parts"] if p["system"] == "chua" and p["part"] == "H3c"
    )
    assert chua_h3c["z_sym"] == pytest.approx(1.34, abs=0.005) and chua_h3c[
        "z_away"
    ] == pytest.approx(1.02, abs=0.005)
    rossler = next(
        p
        for p in td["parts"]
        if p["system"] == "rossler" and p["part"] == "H2a(ii) zero"
    )
    assert rossler["z_sym"] == pytest.approx(1.69, abs=0.005) and rossler[
        "z_away"
    ] == pytest.approx(1.69, abs=0.005)


def test_td_z_is_symmetric_under_swapping_the_runs() -> None:
    """Swapping the two runs changes no z value (checked on all 18 parts).

    The sign of the difference selects the away arms. This is a property of
    the away-arm rule of DEC-0027.
    """
    a, b = trees_from_fixture()
    forward, backward = cr.td_statistic(a, b), cr.td_statistic(b, a)
    for f, g in zip(forward["parts"], backward["parts"]):
        assert f["z_sym"] == pytest.approx(g["z_sym"], rel=1e-12)
        assert f["z_away"] == pytest.approx(g["z_away"], rel=1e-12)


def test_z_level_is_the_primary_interval_quantile() -> None:
    """``z_level`` is Phi^-1(1 - 0.05/6) = 2.39398 (the log prints 2.3940).

    Tolerance: absolute 1e-5 (six digits typed).
    """
    assert cr.z_level() == pytest.approx(Z_LEVEL, abs=1e-5)


def hand_z(d: float, se0: float, se1: float) -> float:
    """Return ``|d| / sqrt(se0^2 + se1^2)``, computed by hand."""
    return abs(d) / math.sqrt(se0**2 + se1**2)


def test_td_part_hand_case_symmetric_intervals() -> None:
    """Estimates 0 and 3 with intervals [-1, 1] and [2, 4] have hw = 1 and se =
    1 / z_level.

    So z = 3 z_level / sqrt(2) = 5.078 in both forms. Tolerance: 1e-5 relative
    (z_level typed to six digits).
    """
    res = cr.td_part(0.0, [-1.0, 1.0], 3.0, [2.0, 4.0])
    expected = hand_z(3.0, 1 / Z_LEVEL, 1 / Z_LEVEL)
    assert expected == pytest.approx(5.078, abs=1e-3)
    assert res["z_sym"] == pytest.approx(expected, rel=1e-5) and res[
        "z_away"
    ] == pytest.approx(expected, rel=1e-5)
    assert res["d"] == 3.0 and res["hw0"] == 1.0 and res["hw1"] == 1.0


def test_td_part_uses_the_arms_facing_away_and_the_two_forms_differ() -> None:
    """The away arms by hand, and the two forms differ.

    Run 1 is above run 0, so the lower arm of run 0 and the upper arm of run
    1 enter.

    * Short away arms (0.2 each, hw 1): z_sym = 2 z_level / sqrt(2) = 3.386,
      below 3.4, but z_away = 2 z_level / 0.2828 = 16.9.
    * Long away arms (1.8 each, hw 1), d = 2.02: z_sym = 3.420, above 3.4,
      but z_away = 1.90.

    Tolerance: relative 1e-5. This test checks only the two z values of
    ``td_part``. Ruling OF-5 (TD failing rule) makes z_away alone decide a
    failure, and ``test_td_failing_rule_is_the_away_form_alone`` checks it.
    """
    short = cr.td_part(0.0, [-0.2, 1.8], 2.0, [0.2, 2.2])
    assert (
        short["z_sym"] == pytest.approx(2.0 * Z_LEVEL / math.sqrt(2), rel=1e-5)
        and short["z_sym"] < 3.4
    )
    assert (
        short["z_away"]
        == pytest.approx(2.0 * Z_LEVEL / math.hypot(0.2, 0.2), rel=1e-5)
        and short["z_away"] > 3.4
    )
    long = cr.td_part(0.0, [-1.8, 0.2], 2.02, [1.82, 3.82])
    assert (
        long["z_sym"] == pytest.approx(2.02 * Z_LEVEL / math.sqrt(2), rel=1e-5)
        and long["z_sym"] > 3.4
    )
    assert (
        long["z_away"]
        == pytest.approx(2.02 * Z_LEVEL / math.hypot(1.8, 1.8), rel=1e-5)
        and long["z_away"] < 3.4
    )


def test_td_part_edge_cases() -> None:
    """Edge cases of the TD z value.

    d = 0 gives 0 (also with zero width). A nonzero d over a zero standard error
    is infinite. A missing interval, a non-finite number, or an estimate outside
    its interval is an error (never a number).
    """
    assert cr.td_part(1.0, [1.0, 1.0], 1.0, [1.0, 1.0])["z_sym"] == 0.0
    assert cr.td_part(1.0, [1.0, 1.0], 2.0, [2.0, 2.0])["z_sym"] == math.inf
    assert "error" in cr.td_part(1.0, None, 2.0, [1.0, 3.0])
    assert "error" in cr.td_part(1.0, [0.0, 2.0], math.nan, [1.0, 3.0])
    assert "error" in cr.td_part(
        -1.0, [0.0, 2.0], 6.0, [5.0, 7.0]
    )  # estimate below its interval


def td_pair(**edits: object) -> tuple[dict, dict]:
    """Build a pair that is TD.

    The trajectory digest differs, and the devices also differ.
    """
    ref, new = make(), make()
    edit(new, f"{S}/context/main_digest", dig("9"))
    edit(new, f"{PROV}/backend", "gpu")
    for path, value in edits.items():
        edit(new, path.replace("__", "/"), value)
    return ref, new


def test_td_pair_passes_fails_or_is_undetermined_by_its_parts() -> None:
    """A TD pair exits 0, 1 or 2 by its parts.

    The exit is 0 if each part is within 3.4, 1 if one is above it, and 2
    if a part cannot be computed. Reference: the bound of plan B1 item 5 (TD
    statistic) on parts shifted by hand. The H3c estimate 0.9 with hw 0.3 on
    both runs has se = 0.3/z_level = 0.1253. A shift of 0.5 gives z =
    0.5/(0.1253 sqrt 2) = 2.82 (below 3.4, pass), and a shift of 0.7 gives
    3.95 (above 3.4, fail).
    """
    ref, new = td_pair()
    res = run(ref, new)
    assert res.tier.name == "TD" and res.exit_code == 0 and res.td["k"] == 6
    edit(new, f"{S}/H3c/A5_over_A4_mse", 0.9 + 0.5)
    edit(new, f"{S}/H3c/ci", [0.6 + 0.5, 1.2 + 0.5])
    z = 0.5 / (0.3 / Z_LEVEL * math.sqrt(2))
    assert z == pytest.approx(2.82, abs=0.01)
    assert run(ref, new).exit_code == 0
    edit(new, f"{S}/H3c/A5_over_A4_mse", 0.9 + 0.7)
    edit(new, f"{S}/H3c/ci", [0.6 + 0.7, 1.2 + 0.7])
    res = run(ref, new)
    assert res.td["n_fail"] == 1 and res.exit_code == 1
    assert any(p["fail"] and p["part"] == "H3c" for p in res.td["parts"])
    ref, new = td_pair()
    edit(new, f"{S}/H3c/ci", None)
    res = run(ref, new)
    assert res.td["n_error"] == 1 and res.exit_code == 2


def test_td_reports_both_forms_the_o4_line_and_the_trajectory_only_note() -> (
    None
):
    """A TD report prints both z forms, the O4 line and a trajectory note.

    A TD pair between two devices prints the O4 line. A TD that only a
    trajectory digest selects lists the differences of each leaf, as report
    only.
    """
    ref, new = td_pair()
    text = "\n".join(cr.render(run(ref, new), "a", "b"))
    assert "triggers O4" in text and "z_sym" in text and "z_away" in text
    assert "selected only by main_digest" in text and "(report only)" in text
    ref, new = make(), make()
    edit(new, f"{S}/context/lambda_max", 0.95)
    text = "\n".join(cr.render(run(ref, new), "a", "b"))
    assert (
        "selected only by main_digest" not in text and "triggers O4" not in text
    )


def test_td_only_mode_needs_no_selecting_leaves(tmp_path: Path) -> None:
    """``--td-only`` computes the statistic of two runs that predate the digests
    (P0, P1) and exits by it.
    """
    a, b = trees_from_fixture()
    pa, pb = tmp_path / "p0.json", tmp_path / "p1.json"
    for tree, path in ((a, pa), (b, pb)):
        for system in tree["systems"].values():
            for group in ("context", "validation", "fitted"):
                system.pop(group, None)
        path.write_text(json.dumps(tree))
    assert cr.main([str(pa), str(pb)]) == 2  # undetermined without the leaves
    assert cr.main([str(pa), str(pb), "--td-only"]) == 0


def test_a_system_missing_on_one_run_is_not_computable_in_both_modes() -> None:
    """A system missing from one run is NOT COMPUTABLE in both modes.

    Plan B1 item 5 (TD statistic) fixes 18 parts. A system absent from one
    run gives its 6 parts as NOT COMPUTABLE (exit 2), in ``td_statistic``,
    in ``--td-only`` and in a full TD comparison. The expected count (6 x
    systems) is printed. Reference: 3 systems x 6 parts = 18 by
    construction.
    """
    a, b = trees_from_fixture()
    del b["systems"]["chua"]
    td = cr.td_statistic(a, b)
    assert td["expected"] == 18 and td["k"] == 12 and td["n_error"] == 6
    assert (
        all("missing" in p["error"] for p in td["parts"] if "error" in p)
        and not td["n_fail"]
    )
    assert "12 of 18 expected" in "\n".join(cr.render_td(td))
    assert cr.td_statistic(b, a)["n_error"] == 6  # either side
    lines, code = cr.run_td_only(a, b, "a", "b")
    assert code == 2 and "UNDETERMINED" in lines[-1]
    ref, new = td_pair()
    ref2, new2 = make(("lorenz63", "rossler")), make(("lorenz63", "rossler"))
    edit(new2, f"{S}/context/main_digest", dig("9"))
    del new2["systems"]["rossler"]
    res = run(ref2, new2)
    assert (
        res.tier.name == "TD"
        and res.td["expected"] == 12
        and res.td["n_error"] == 6
        and res.exit_code == 2
    )


# Verdict-type strings of the real schema
@pytest.mark.parametrize("tier", ["T0", "T1", "T2", "T3"])
@pytest.mark.parametrize(
    "path, value",
    [
        (
            f"{S}/clip_sensitivity/by_hypothesis/H3c/parts/A5_over_A4/"
            "verdict_2L",
            "fail",
        ),
        (
            f"{S}/clip_sensitivity/by_hypothesis/H2c/parts/A4_minus_A2/status",
            "not_computed",
        ),
        (f"{S}/clip_sensitivity/status", "not_computed"),
    ],
)
def test_clip_sensitivity_verdict_and_status_strings_give_def_lines(
    tier: str, path: str, value: str
) -> None:
    """``verdict_2L`` and ``status`` of ``clip_sensitivity`` are verdicts.

    These leaves of the real ``clip_sensitivity`` block are verdict-type
    strings. A difference prints a DEF line, not a categorical failure.
    Reference: the real leaf paths of the kernel-pair smoke.
    """
    ref, new = (make(), make()) if tier == "T0" else tier_pair(tier)
    assert get(ref, path) != value
    edit(new, path, value)
    res = run(ref, new)
    assert row(res, path).outcome == "DEF" and res.exit_code == 1
    assert any(
        ln.startswith("DEF:") and path in ln for ln in cr.render(res, "a", "b")
    )


def test_best_single_2l_is_a_listed_discrete_count_not_a_failure() -> None:
    """``clip_sensitivity/.../best_single_2L`` is a listed discrete count.

    It is a best single, like ``H2c/best_single``, so it is listed, as plan
    A6 (reproducibility tiers) says.
    """
    path = f"{S}/clip_sensitivity/by_hypothesis/H2c/best_single_2L"
    res = run(*tier_pair("T1", **{path.replace("/", "__"): "A1"}))
    assert row(res, path).outcome == "listed" and res.exit_code == 0


# Accounting and listing
def test_leaf_accounting_union_one_sided_and_excluded_counts() -> None:
    """The union of leaves is counted, one-sided leaves are listed.

    Timing and provenance are excluded. Reference: counts by construction.
    The synthetic provenance block has 7 leaves (3 device, platform, CPU
    model, LPC_THREADS, wall_seconds). The tree has 2 ``seconds`` leaves
    (top level, one estimator).
    """
    ref, new = tier_pair("T1")
    edit(ref, f"{S}/H3c/only_ref", 1.0)
    edit(new, f"{S}/H3c/only_new_a", 1.0)
    edit(new, f"{S}/H3c/only_new_b", 2.0)
    res = run(ref, new)
    assert (res.n_ref, res.n_new) == (res.n_common + 1, res.n_common + 2)
    text = "\n".join(cr.render(res, "a", "b"))
    assert "provenance 7 leaves, timing 2 leaves" in text
    assert f"union {res.n_common + 3}" in text and "one-sided 3" in text
    assert {r.kind for r in res.one_sided} == {"only_ref", "only_new"} and len(
        res.one_sided
    ) == 3
    assert all(
        f"{S}/H3c/{n}" in text for n in ("only_ref", "only_new_a", "only_new_b")
    )


def test_all_option_lists_every_difference() -> None:
    """``--all`` lists every difference.

    By default, the report lists every failure and only the first ``show``
    leaves of a passing group.
    """
    ref, new = tier_pair("T3")
    edit(ref, f"{S}/weight_profile/median", [0.5 + 0.01 * j for j in range(25)])
    edit(
        new,
        f"{S}/weight_profile/median",
        [0.5 + 0.01 * j + 1e-9 for j in range(25)],
    )
    res = run(ref, new)
    default = "\n".join(cr.render(res, "a", "b", show=5))
    full = "\n".join(cr.render(res, "a", "b", show=5, every=True))
    listed = lambda text: sum(
        1
        for ln in text.splitlines()
        if ln.startswith("      ") and "weight_profile" in ln
    )
    assert listed(default) == 5 and listed(full) == 25
    line = next(
        ln for ln in full.splitlines() if "weight_profile/median/[3]" in ln
    )
    assert "rel " in line and "tol 0.0001" in line


# Pure LM functions
def test_lm_estimate_check_hand_cases() -> None:
    """The LM check per estimate on hand arrays.

    The rule is plan B1 item 2 (LM check per estimate), with rho = 0.1 and
    ||X||_inf = 3, so eta = 1e-12 max(1, 3) = 3e-12. Each bound is
    exercised at 0.5 times (passes) and 2 times (violates):

    * c = 0.5 (c/rho^2 = 50, above 18.47): only 1e-8 |c| = 5e-9 applies. d
      = 2.5e-9 passes, 1e-8 violates.
    * c = 1e-4 (c/rho^2 = 0.01): the bound is min(1e-12, eta (2 sqrt(c) +
      eta) = 6e-14) = 6e-14. d = 3e-14 passes, 1.2e-13 violates.
    * c = 1e-12: the bound is min(1e-20, eta (2 sqrt(c) + eta) = 6e-18) =
      1e-20. d = 5e-21 passes. d = 2e-20 violates, although it is below the
      eta bound.
    * c = 0.15 (c/rho^2 = 15, converged): the bound is min(1.5e-9, eta (2
      sqrt(0.15) + eta) = 2.3238e-12) = 2.3238e-12. d is 0.5 times and 2
      times that value (computed in the test).
    * c = 0.2 (c/rho^2 = 20, above 18.47, not converged): the 1e-8 bound
      alone applies, 2e-9. d = 1e-9 passes (it would violate the tight
      bound 2.7e-12, which must not apply).
    * A late-flagged estimate (either run) is counted and never checked,
      however large d is.

    Tolerance: the d values are 0.5 or 2 times the bound. The one-ulp error
    of c + d never decides a case. It is 2.8e-17 at c = 0.15, so the
    realized ratios are 0.5 and 2 to within 2.4e-5 there, and closer
    elsewhere.
    """
    eta = 3e-12
    assert eta * (2 * math.sqrt(1e-4) + eta) == pytest.approx(6e-14, rel=1e-9)
    assert eta * (2 * math.sqrt(0.15) + eta) == pytest.approx(
        2.3238e-12, rel=1e-4
    )
    tight = eta * (2 * math.sqrt(0.15) + eta)
    c_ref = [0.5, 0.5, 1e-4, 1e-4, 1e-12, 1e-12, 0.15, 0.15, 0.2, 5.0]
    d = [
        2.5e-9,
        1e-8,
        3e-14,
        1.2e-13,
        5e-21,
        2e-20,
        0.5 * tight,
        2 * tight,
        1e-9,
        100.0,
    ]
    c_new = [c + x for c, x in zip(c_ref, d)]
    late_ref, late_new = [0] * 10, [0] * 9 + [1]
    out = cr.lm_estimate_check(
        c_ref, c_new, late_ref, late_new, rho=0.1, x_inf=3.0
    )
    assert (
        out["n"] == 10
        and out["n_late"] == 1
        and out["late"] == [9]
        and out["n_checked"] == 9
    )
    assert out["violations"] == [1, 3, 5, 7]
    assert out["n_tight"] == 6  # indices 2 to 7
    assert out["max_ratio"] > 1.0


def test_lm_estimate_check_passing_set_and_validation() -> None:
    """A converged estimate that moves by 1e-13 against its bound 2.3e-12 passes
    (ratio about 0.04). A late flag in the reference run alone also excludes an
    estimate. Bad input raises.
    """
    ok = cr.lm_estimate_check(
        [0.15, 0.3], [0.15 + 1e-13, 9.0], [0, 1], [0, 0], rho=0.1, x_inf=3.0
    )
    assert (
        ok["violations"] == []
        and ok["n_checked"] == 1
        and ok["n_late"] == 1
        and ok["max_ratio"] < 0.1
    )
    with pytest.raises(ValueError):
        cr.lm_estimate_check([1.0], [1.0, 2.0], [0], [0], rho=0.1, x_inf=1.0)
    with pytest.raises(ValueError):
        cr.lm_estimate_check([1.0], [1.0], [0], [0], rho=0.0, x_inf=1.0)


def test_order_statistic_band_hand_values() -> None:
    """The order-statistic band of the LM bands, by hand.

    The ranks are n q -/+ 2.58 sqrt(n q (1 - q)), rounded outward and
    clipped to 1..n (LM bands, item (ii)). By hand: for n = 100 and q = 0.5,
    half = 2.58 x 5 = 12.9, so the ranks are 37 and 63. For q = 0.95, half
    = 2.58 x 2.17945 = 5.6230, so floor(95 - 5.623) = 89 and ceil(100.623) =
    101, clipped to 100. For n = 4 and q = 0.5, half = 2.58, so floor(-0.58)
    is clipped to 1 and ceil(4.58) is clipped to 4.
    """
    assert cr.order_statistic_band(100, 0.5) == (37, 63)
    assert cr.order_statistic_band(100, 0.95) == (89, 100)
    assert cr.order_statistic_band(4, 0.5) == (1, 4)
    for bad in ((0, 0.5), (10, 0.0), (10, 1.0)):
        with pytest.raises(ValueError):
            cr.order_statistic_band(*bad)


def test_two_proportion_bound_literal() -> None:
    """Check 3 sqrt(2 pbar (1 - pbar) / n) + 1/n at n = 100, pbar = 0.1: 3 x
    0.042426 + 0.01 = 0.13728 (absolute 1e-5).
    """
    assert cr.two_proportion_bound(0.1, 0.1, 100) == pytest.approx(
        0.13728, abs=1e-5
    )


# Command line, read-only behavior and hygiene
def write_run(dir_: Path, tree: dict) -> Path:
    """Write a run directory with a ``results.json`` and two sibling files."""
    dir_.mkdir()
    (dir_ / "results.json").write_text(json.dumps(tree))
    (dir_ / "run.log").write_text("log\n")
    (dir_ / "RESULTS.md").write_text("# r\n")
    return dir_


def snapshot(*dirs: Path) -> dict:
    """Return the names and SHA-256 hashes of every file in the directories."""
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for d in dirs
        for p in sorted(d.rglob("*"))
        if p.is_file()
    } | {
        str(p): "dir" for d in dirs for p in sorted(d.rglob("*")) if p.is_dir()
    }


def test_the_tool_is_read_only_on_run_directories_and_accepts_directories(
    tmp_path: Path, capsys
) -> None:
    """Both run directories are unchanged, file by file and byte for byte, after
    a comparison, whatever the outcome.

    A directory is read as its ``results.json``.
    """
    a = write_run(tmp_path / "a", make())
    b = write_run(tmp_path / "b", edit(make(), f"{S}/H3c/A5_over_A4_mse", 0.95))
    before = snapshot(a, b)
    assert cr.main([str(a), str(b)]) == 1
    assert cr.main([str(a), str(a)]) == 0
    assert cr.main([str(a), str(b), "--all"]) == 1
    assert snapshot(a, b) == before
    assert "RESULT: FAIL" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


def test_cli_usage_and_input_errors_exit_2(tmp_path: Path, capsys) -> None:
    """Unreadable files, a file that is not a results.json, a bad option value
    and unknown flags all exit 2.
    """
    good = tmp_path / "g.json"
    good.write_text(json.dumps(make()))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    other = tmp_path / "other.json"
    other.write_text("[1, 2]")
    assert cr.main([str(good), str(tmp_path / "missing.json")]) == 2
    assert cr.main([str(good), str(bad)]) == 2
    assert cr.main([str(good), str(other)]) == 2
    assert cr.main([str(good), str(good), "--tol-other", "0"]) == 2
    assert (
        cr.main([str(good), str(good), "--tol-other", "1"]) == 2
    )  # above the O3 ceiling
    assert cr.main([str(good), str(good), "--tol-other", "1e-4"]) == 0
    assert cr.main([str(good), str(good), "--tol-other", "nan"]) == 2
    assert cr.main([str(good), str(good), "--show", "-1"]) == 2
    assert cr.main([str(good), str(good), "--nonsense"]) == 2
    assert cr.main([str(good)]) == 2
    assert "compare_runs: error" in capsys.readouterr().err


def test_cli_isolated_subprocess_exit_codes_and_label(tmp_path: Path) -> None:
    """``python3 -I tools/compare_runs.py`` (the documented invocation) prints
    the DEVELOPMENT label and the review note.

    It exits 0 on a passing pair and 1 on a failing pair.
    """
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    a.write_text(json.dumps(make()))
    b.write_text(json.dumps(make()))
    c.write_text(json.dumps(edit(make(), f"{S}/H3c/A5_over_A4_mse", 0.95)))
    ok = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(a), str(b)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    bad = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(a), str(c)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert ok.returncode == 0 and bad.returncode == 1
    assert ok.stdout.startswith(
        "DEVELOPMENT: comparison of two runs, not a hypothesis test"
    )
    assert (
        "rules ratified by the owner" in ok.stdout
        and "needs owner review" not in ok.stdout
        and "RESULT: PASS" in ok.stdout
    )


def test_tool_source_hygiene() -> None:
    """The tool draws no random numbers, imports no numpy, scipy, jax or
    lpcstudy module, replaces nothing silently, and never opens a file for
    writing.

    Reference: the syntax tree and the text of the tool. The tool computes a
    comparison and counts what it cannot compute.
    """
    text = TOOL.read_text()
    for banned in (
        "default_rng",
        "random.",
        "PRNGKey",
        "nan_to_num",
        "np.clip",
        "np.where",
    ):
        assert banned not in text, banned
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(
                a.name.split(".")[0]
                not in ("numpy", "scipy", "jax", "lpcstudy", "random")
                for a in node.names
            )
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in (
                "numpy",
                "scipy",
                "jax",
                "lpcstudy",
                "random",
            )
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            assert name not in (
                "write_text",
                "write_bytes",
                "mkdir",
                "unlink",
                "rename",
                "touch",
                "dump",
            ), name
            if name == "open":
                assert all(
                    not (
                        isinstance(a, ast.Constant)
                        and isinstance(a.value, str)
                        and set(a.value) & set("wax+")
                    )
                    for a in node.args
                ), "open() for writing"


def test_chain_tags_of_the_imported_rule_table_are_the_known_set() -> None:
    """The tool relies on ``compare_pilot``'s chain tags (cp, oracle, dynamics,
    fixture, network).

    A new tag would be silently treated as network, so the set is pinned.
    """
    tags = {rule.chain for rule in cr.cp.TABLE.rules}
    assert tags <= {"", "network", "dynamics", "fixture", "cp", "oracle"}
    assert cr.cp.NETWORK_INDEPENDENT == {"fixture", "dynamics", "cp", "oracle"}


# Chain tags: every float leaf of the pilot schema has a chain tag.
#
# The tags decide tolerance classes. The chains that do not use the network
# meet 1e-12, and the network chain meets the class rules.
#
# References, all independent of the tag table under test:
#   * the paths of the real DEV-0 pilot P1 (5b3fd8f), of P0 (1b20db9) and of
#     the smoke preset, committed as shapes without values
#     (``fixtures/pilot_schema``, written by ``extract_paths.py``),
#   * the chain of each of those leaves before the table was completed
#     (column 2 of the fixtures). This is a regression guard, not
#     correctness evidence, so the test is named ``test_regression_*``,
#   * the numbers of the plan (1e-12 for the chains that do not use the
#     network, 1e-4 s for class (a)), typed in the tests.
# Tolerances: each comparison of a tag, a count or an exit code is exact.
# The numeric cases use the factors 0.5 and 2 around the tolerance of the
# plan, so round-off (1e-16 relative) never decides a case.
SCHEMA_DIR = ROOT / "tests" / "unit" / "fixtures" / "pilot_schema"
FIXTURE_FILES = ("p1_float_paths.txt", "p0_smoke_float_paths.txt")
OVERRIDE_CHAINS = {"fixture", "cp", "oracle", "dynamics", "network"}


def read_shapes(name: str) -> dict[str, str]:
    """Return ``{shape: earlier chain}`` from a fixture file.

    Comment lines start with ``#``.
    """
    out = {}
    for line in (SCHEMA_DIR / name).read_text().splitlines():
        if line and not line.startswith("#"):
            shape, chain = line.split("\t")
            out[shape] = chain
    return out


def concrete(shape: str) -> tuple[str, ...]:
    """Return the path that a shape stands for: every ``[]`` is ``[0]`` and
    ``<sys>`` is ``lorenz63``.
    """
    return tuple(
        "[0]" if s == "[]" else "lorenz63" if s == "<sys>" else s
        for s in shape.split("/")
    )


ALL_SHAPES = {name: read_shapes(name) for name in FIXTURE_FILES}
WU0039B_FIXTURE = "wu0039b_smoke_float_paths.txt"
"""Float-leaf shapes of two DEV-0 smoke runs: the frozen-system smoke
(lorenz63, rossler, chua) and the extension smoke (rossler_hyper). They
hold the ``ablation`` block and the ``val_loss_by_width`` leaves of the
extension estimators."""
WU0039B_SHAPES = read_shapes(WU0039B_FIXTURE)
GAIN_SHAPES = read_shapes("gain_bound_smoke_float_paths.txt")
"""The float leaves that a DEV-0 smoke run gained with the envelope gain
bound, the check of Theorem P1(d') and the largest-library change."""


def test_the_schema_fixtures_hold_paths_and_old_chains_only() -> None:
    """The fixtures are what their header says: shapes of float leaves, no
    values, and a chain column from the known set.

    They also hold the blocks that the census named (config, H1a, handling lm,
    km_curves, clip_sensitivity, verification). A reading of the real pilot gave
    970 shapes for P1 (``extract_paths.py``).
    """
    for name, shapes in ALL_SHAPES.items():
        assert len(shapes) > 900, name
        assert {c for c in shapes.values()} <= {
            "",
            "network",
            "dynamics",
            "fixture",
            "cp",
            "oracle",
        }
        blocks = {
            (
                shape.split("/")[2]
                if shape.startswith("systems/")
                else shape.split("/")[0]
            )
            for shape in shapes
        }
        assert {
            "config",
            "H1a",
            "handling",
            "km_curves",
            "clip_sensitivity",
            "verification",
            "robustness",
        } <= blocks
        assert all("\t" not in shape for shape in shapes)
    assert (
        "systems/<sys>/H1a/by_noise/0.01/ratio"
        in ALL_SHAPES["p1_float_paths.txt"]
    )
    assert any(
        s.startswith("systems/<sys>/context/start_state/")
        for s in ALL_SHAPES["p0_smoke_float_paths.txt"]
    )


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_no_float_leaf_of_the_pilot_schema_is_untagged(name: str) -> None:
    """The untagged set is EMPTY on the pilot schema.

    The paths are those of P1, and the union of the paths of P0 and the
    smoke preset (which holds the leaves of the newer smoke runs).
    """
    untagged = [
        shape for shape in ALL_SHAPES[name] if not cr.chain_of(concrete(shape))
    ]
    assert untagged == []


def test_each_new_gain_and_library_leaf_has_a_tag() -> None:
    """Each float leaf in ``GAIN_SHAPES`` has a chain tag.

    Reference: the shapes of a DEV-0 smoke run (paths only). An untagged
    float leaf would make the comparison of two such runs stop. Exact.
    """
    assert len(GAIN_SHAPES) == 10
    for shape in GAIN_SHAPES:
        want = "fixture" if shape.endswith("/level") else "network"
        assert cr.chain_of(concrete(shape)) == want, shape


def test_no_float_leaf_of_the_wu0039b_smokes_is_untagged() -> None:
    """The untagged set is EMPTY for the ablation and extension leaves.

    Reference: the shapes of each float leaf of two DEV-0 smoke runs at the
    commit that added them (``WU0039B_FIXTURE``, paths only). The
    frozen-system smoke holds the ``ablation`` block of each v3 system. The
    extension smoke (``--systems rossler_hyper``) holds the ``estimators``
    keys ``val_loss_by_width``, which were untagged before. An untagged
    float leaf is NOT COMPUTABLE (exit 2), so the comparison of two such
    runs needs this set empty. The fixture must hold both kinds of leaf. No
    shape matches two overrides or shadows a ``compare_pilot`` tag. Exact.
    """
    shapes = WU0039B_SHAPES
    assert any("/ablation/A4_coefficients/" in s for s in shapes)
    assert any("/ablation/profile_conditions/" in s for s in shapes)
    assert any("/ablation/A5_without_condition/" in s for s in shapes)
    assert any(s.startswith("systems/rossler_hyper/ablation/") for s in shapes)
    assert any(
        s.startswith("estimators/('rossler_hyper'")
        and "/val_loss_by_width/" in s
        for s in shapes
    )
    untagged = [s for s in shapes if not cr.chain_of(concrete(s))]
    assert untagged == []
    for shape in shapes:
        path = concrete(shape)
        found = cr.TAGS.matches(path)
        assert len(found) <= 1, (shape, [t.pattern for t in found])
        try:
            table_chain = cr.cp.TABLE.classify(path).chain
        except cr.cp.ToolError:
            table_chain = ""
        assert not (table_chain and found), (shape, found[0].pattern)


def test_ablation_leaves_take_the_network_chain_and_levels_are_fixture() -> (
    None
):
    """The chain of the new leaves follows the producing code.

    Reference: ``lpcstudy/sensitivity/ablation/`` by hand. Every ablation
    number reads the PLP errors, ``w*`` or the proxies fitted on the estimated
    ``nu`` (network). The levels and the echoed core noise are constants
    (fixture). The validation loss of the extension estimators is network, as
    the v3 rows of ``compare_pilot``. Exact strings.
    """
    for shape in WU0039B_SHAPES:
        if "/ablation/" not in shape:
            continue
        want = (
            "fixture"
            if shape.endswith(("/level", "/cell/noise"))
            else "network"
        )
        assert cr.chain_of(concrete(shape)) == want, shape
    leaf = (
        "estimators",
        "('rossler_hyper', 7, 5, 0.01)",
        "val_loss_by_width",
        "32",
    )
    assert cr.chain_source(leaf)[:2] == ("network", "override")


# the one documented change of an existing chain: a tightening, network to
# cp
DOCUMENTED_TIGHTENINGS = {
    "systems/<sys>/H1d/rows/nhat/spearman": ("network", "cp")
}


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_regression_previously_tagged_leaves_keep_their_chain(
    name: str,
) -> None:
    """Each earlier-tagged leaf keeps its chain (a regression guard).

    The test compares the tool with its own earlier tags. It is not
    evidence of correctness. The earlier chain of each leaf (column 2,
    written by ``extract_paths.py`` from the unchanged table of
    ``compare_pilot`` and the one H1a override) is its chain now. The one
    exception was resolved to the stricter chain: ``H1d/rows/nhat/spearman``
    is network in the table but cp by the code, and ``TIGHTENINGS``
    tightens it. The assertion message lists each difference. A change must
    be that documented tightening, to a chain that does not use the network.
    """
    changed = {
        shape: (before, cr.chain_of(concrete(shape)))
        for shape, before in ALL_SHAPES[name].items()
        if before and cr.chain_of(concrete(shape)) != before
    }
    assert changed == {
        s: v for s, v in DOCUMENTED_TIGHTENINGS.items() if s in ALL_SHAPES[name]
    }, changed
    assert all(
        new in cr.cp.NETWORK_INDEPENDENT and old == "network"
        for old, new in changed.values()
    )


def test_nhat_spearman_is_tightened_to_cp() -> None:
    """``H1d/rows/nhat/spearman`` is tightened to the cp chain.

    It is a point estimate with the interval ``interval``, and it is cp
    1e-12 relative, like its interval. The other H1d rows stay network.
    Reference: the 1e-12 of the plan, by hand. 0.5 times passes and 2 times
    fails, in T1, T2 and T3. The table of ``compare_pilot`` is unchanged (it
    still says network).
    """
    leaf = ("systems", "lorenz63", "H1d", "rows", "nhat", "spearman")
    assert cr.chain_source(leaf)[:2] == ("cp", "tightening")
    assert cr.cp.TABLE.classify(leaf).chain == "network"
    assert (
        cr.chain_of(
            ("systems", "lorenz63", "H1d", "rows", "growth", "spearman")
        )
        == "network"
    )
    for tier in ("T1", "T2", "T3"):
        for factor, outcome in ((0.5, "pass"), (2.0, "FAIL")):
            ref, new = tier_pair(tier)
            for tree in (ref, new):
                block_leaf(
                    tree,
                    "H1d",
                    {
                        "rows": {
                            "nhat": {"spearman": 0.5, "interval": [0.4, 0.6]}
                        }
                    },
                )
            edit(new, f"{S}/H1d/rows/nhat/spearman", 0.5 + factor * 1e-12 * 0.5)
            r = row(run(ref, new), f"{S}/H1d/rows/nhat/spearman")
            assert (
                r.outcome == outcome
                and r.rule == "cp chain relative"
                and r.tol == 1e-12
            ), (tier, factor)


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_overrides_never_shadow_a_compare_pilot_tag_and_never_overlap(
    name: str,
) -> None:
    """An override applies only where ``compare_pilot``'s table has no chain,
    and no leaf matches two overrides.

    The table decides first, so a shadowing override would be dead code that
    misleads a reader.
    """
    for shape in ALL_SHAPES[name]:
        path = concrete(shape)
        found = cr.TAGS.matches(path)
        assert len(found) <= 1, (shape, [t.pattern for t in found])
        table_chain = ""
        try:
            table_chain = cr.cp.TABLE.classify(path).chain
        except cr.cp.ToolError:
            pass
        assert not (table_chain and found), (
            shape,
            table_chain,
            found[0].pattern,
        )


def test_every_override_matches_a_fixture_leaf_with_wildcards() -> None:
    """No override pattern is dead, and the patterns use the wildcards that the
    fixtures' shapes assume.

    A typo would leave its leaves untagged and the pin red, but a pattern that
    matches nothing is also a defect. The patterns use ``[]`` and ``systems/*``:
    no literal list index and no literal system name.
    """
    used = set()
    for shapes in (*ALL_SHAPES.values(), WU0039B_SHAPES, GAIN_SHAPES):
        for shape in shapes:
            used.update(t.pattern for t in cr.TAGS.matches(concrete(shape)))
    assert (
        sorted(t.pattern for t in cr.TAGS.rules if t.pattern not in used) == []
    )
    for tag in cr.TAGS.rules:
        segs = tag.pattern.split("/")
        assert not any(
            re.fullmatch(r"\[\d+\]", seg) for seg in segs
        ), tag.pattern
        assert not any(
            seg in ("lorenz63", "rossler", "chua") for seg in segs
        ), tag.pattern


def test_every_override_has_a_known_chain_and_a_cited_reason() -> None:
    """Each override carries a printed reason and a chain from the known set.

    The reason cites the producing function (``file.py:function``) or says that
    the leaf is a run configuration or a constant. The tightening rows name a
    network-independent chain only (they may tighten a table chain, never loosen
    it).
    """
    assert len(cr.TAGS.rules) > 40
    for tag in cr.TAGS.rules:
        assert tag.chain in OVERRIDE_CHAINS, tag.pattern
        assert re.search(r"\w+\.py:\w+", tag.reason) or tag.reason.startswith(
            "run configuration"
        ), tag.pattern
        assert len(tag.reason) > 25, tag.pattern
    for tag in cr.TIGHTENINGS.rules:
        assert tag.chain in cr.cp.NETWORK_INDEPENDENT and re.search(
            r"\w+\.py:\w+", tag.reason
        ), tag.pattern


def test_the_chain_of_a_leaf_is_the_table_chain_then_the_override() -> None:
    """``chain_of`` and ``chain_source`` on hand-known paths.

    A table tag keeps its reason, an override says so, and a leaf in no table
    has none.
    """
    cases = [
        (("systems", "lorenz63", "H1b", "CP", "slope"), "cp", "table"),
        (
            ("systems", "lorenz63", "scores", "A1", "mse", "1LT"),
            "network",
            "table",
        ),
        (
            ("systems", "lorenz63", "H2e", "corr_curve", "0.01", "10000"),
            "network",
            "override",
        ),
        (
            (
                "systems",
                "lorenz63",
                "verification",
                "P2c",
                "fraction_violations",
            ),
            "cp",
            "override",
        ),
        (("systems", "lorenz63", "H3c", "level"), "fixture", "override"),
        (("config", "core_noise"), "fixture", "override"),
        (
            ("systems", "lorenz63", "H1d", "rows", "nhat", "spearman"),
            "cp",
            "tightening",
        ),
        (("systems", "lorenz63", "novel_block", "x"), "", ""),
    ]
    for path, chain, source in cases:
        got_chain, got_source, reason = cr.chain_source(path)
        assert (got_chain, got_source) == (chain, source), path
        assert cr.chain_of(path) == chain
        assert bool(reason) == bool(source)


def test_untagged_float_leaf_is_not_computable_in_every_tier() -> None:
    """An untagged float leaf of either run is NOT COMPUTABLE in each tier.

    The exit code is 2 in each tier, also when the leaf is equal in both
    runs, and also when it is on one side only. ``allow_not_computed`` does
    not waive it. A real failure elsewhere still gives exit 1 (the pair
    fails, whatever the untagged leaves say), and the untagged leaf is
    listed.
    """
    for tier in ("T1", "T2", "T3"):
        ref, new = tier_pair(tier)
        for tree in (ref, new):
            edit(tree, f"{S}/novel_block", {"x": 1.0})
        res = run(ref, new)
        assert (
            res.exit_code == 2 and res.untagged == 0
        ), tier  # equal: not decided, but not computable
        assert res.untagged_leaves == [
            ("systems", "lorenz63", "novel_block", "x")
        ]
        assert any("NOT COMPUTABLE" in reason for reason in res.reasons)
        edit(new, f"{S}/novel_block", {"x": 2.0})
        res = run(ref, new)
        assert (
            res.exit_code == 2
            and res.untagged == 1
            and row(res, f"{S}/novel_block/x").outcome == "NOT COMPUTED"
        )
    ref, new = make(), make()
    assert cr.compare_trees(ref, new).exit_code == 0
    edit(new, f"{S}/novel_extra", {"y": 1.0})  # one-sided and untagged, T0
    res = cr.compare_trees(ref, new, allow_not_computed=True)
    assert res.untagged_leaves == [("systems", "lorenz63", "novel_extra", "y")]
    assert res.exit_code == 1  # the one-sided leaf itself is a failure
    ref, new = tier_pair("T1", **{f"{S}__scores__A1__mse__1LT": 0.3})
    edit(new, f"{S}/novel_block", {"x": 1.0})
    assert run(ref, new).exit_code == 1  # a failure outranks the untagged leaf
    td_ref, td_new = make(), make()
    edit(td_new, f"{S}/context/state_mean_digest", dig("9"))
    for tree in (td_ref, td_new):
        edit(tree, f"{S}/novel_block", {"x": 1.0})
    res = run(td_ref, td_new)
    assert res.tier.name == "TD" and res.exit_code == 2 and res.untagged_leaves


def test_wu0004d_h3a_count_lists_need_no_tag_and_are_one_sided() -> None:
    """The H3a count lists need no tag, and are exactly the one-sided leaves.

    ``n_events_per_regime`` and ``n_censored_per_regime`` are integer lists,
    so they are never untagged (only float leaves are). Against a reference
    without them, they are exactly the one-sided leaves (T0: a structure
    FAIL by the rule of the tool, and nothing else differs). Reference: the
    rules of the tool, read in ``decide_one_sided`` and ``untagged_leaves``
    (a leaf is untagged only if it is a float without a chain tag), and the
    lists below, built by hand (three regimes: 6 leaves). Exact.
    """
    ref, new = make(), make()
    edit(new, f"{S}/H3a/n_events_per_regime", [20, 25, 3])
    edit(new, f"{S}/H3a/n_censored_per_regime", [10, 5, 17])
    assert cr.untagged_leaves(cr.flatten(new)) == []
    res = run(ref, new)
    assert res.untagged_leaves == [] and res.untagged == 0
    assert res.tier.name == "T0" and res.rows == []
    expected = sorted(
        f"{S}/H3a/{key}/[{i}]"
        for key in ("n_censored_per_regime", "n_events_per_regime")
        for i in range(3)
    )
    assert sorted("/".join(r.path) for r in res.one_sided) == expected
    assert all(
        r.kind == "only_new" and r.outcome == "FAIL" for r in res.one_sided
    )
    assert res.exit_code == 1


def test_a_config_float_is_tagged_and_still_compared_exactly() -> None:
    """The ``config`` floats get an override (so that the census is 0), but
    ``config`` stays compared for identity.

    A differing config float is a failure in T1, exactly as before.
    """
    ref, new = tier_pair("T1")
    for tree in (ref, new):
        edit(
            tree,
            "config",
            {"name": "smoke", "seed": 7, "n_test": 80, "core_noise": 0.01},
        )
    assert run(ref, new).exit_code == 0
    edit(new, "config/core_noise", 0.0100000001)
    res = run(ref, new)
    assert (
        res.exit_code == 1
        and row(res, "config/core_noise").outcome == "FAIL"
        and res.untagged == 0
    )


# The tolerance follows the chain of an override (hand cases at 0.5 x and
# 2 x the number of the plan)
def block_leaf(tree: dict, block: str, content: dict) -> dict:
    """Add a block to the system of a synthetic tree (``edit`` cannot create a
    missing parent).
    """
    tree["systems"]["lorenz63"][block] = content
    return tree


OVERRIDE_CASES = {
    # a cp-chain override: plan A6, tier T1, |d| <= 1e-12 |ref|
    "cp (P2c)": (
        "verification",
        {"P2c": {"fraction_violations": 0.2}},
        "verification/P2c/fraction_violations",
        0.2,
        1e-12 * 0.2,
        "cp chain relative",
    ),
    # a constant: fixture chain, the same 1e-12
    "fixture (level)": (
        "H3c",
        {"level": 0.9833333333333333},
        "H3c/level",
        0.9833333333333333,
        1e-12 * 0.9833333333333333,
        "fixture chain relative",
    ),
}


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
@pytest.mark.parametrize("name", sorted(OVERRIDE_CASES))
def test_an_override_chain_meets_the_chain_tolerance(
    tier: str, name: str
) -> None:
    """An override chain meets the chain tolerance.

    Plan A6 (reproducibility tiers), tiers T1 to T3: the chains that do not
    use the network meet ``|d| <= 1e-12 |ref|``. 0.5 times passes and 2
    times fails. Reference: the number of the plan, evaluated by hand in
    ``OVERRIDE_CASES``. Tolerance: the factors 0.5 and 2.
    """
    block, content, leaf, value, tol, rule = OVERRIDE_CASES[name]
    path = f"{S}/{leaf}"
    for factor, outcome in ((0.5, "pass"), (2.0, "FAIL")):
        ref, new = tier_pair(tier)
        for tree in (ref, new):
            block_leaf(tree, block, copy.deepcopy(content))
        edit(new, path, value + factor * tol)
        r = row(run(ref, new), path)
        assert r.outcome == outcome and r.rule == rule and r.tol == 1e-12, (
            name,
            factor,
        )


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_h1a_ratio_is_cp_and_meets_strict_tolerance_with_pointer(
    tier: str,
) -> None:
    """``ratio`` and ``ratio_ci`` are cp and meet cp 1e-12 relative.

    They depend on the cp chain only. Ruling OF-7 (H1a fit re-tag) re-tags
    the four sibling outputs of the same tolerance-stopped ``curve_fit``. It
    does not name ``ratio`` and ``ratio_ci``, so they keep cp 1e-12. The QoI
    rule (1e-4 s) is the alternative of the owner, and the tool does not
    apply it. Reference: the 1e-12 of the plan, by hand (``ratio`` 1.09,
    ``ratio_ci/[1]`` 1.3). 0.5 times passes and 2 times fails, and a failure
    has the OF-7 pointer.
    """
    assert (
        cr.chain_of(("systems", "lorenz63", "H1a", "by_noise", "0.01", "ratio"))
        == "cp"
    )
    for leaf, value in (("ratio", 1.09), ("ratio_ci/[1]", 1.3)):
        for factor, outcome in ((0.5, "pass"), (2.0, "FAIL")):
            pair = tier_pair(tier)
            for tree in pair:
                with_h1a(tree)
            edit(pair[1], f"{H1A}/{leaf}", value + factor * 1e-12 * value)
            r = row(run(*pair), f"{H1A}/{leaf}")
            assert (
                r.outcome == outcome
                and r.rule == "cp chain relative"
                and r.tol == 1e-12
            ), (leaf, factor)
            assert (cr.OF7_POINTER in r.note) == (outcome == "FAIL")


# The whole real schema, with made-up values
def tree_from_shapes(shapes: dict[str, str]) -> dict:
    """Build a results tree with a 1.0 at every float shape (index 0 of each
    list, system ``lorenz63``).

    It also holds the leaves that the tier selection reads (digests, host
    facts).
    """
    root: dict = {}
    for shape in shapes:
        node = root
        segs = concrete(shape)
        for seg in segs[:-1]:
            node = node.setdefault(seg, {})
        node[segs[-1]] = 1.0

    def finalize(node: object) -> object:
        """Turn each dict whose only key is ``[0]`` into a list."""
        if not isinstance(node, dict):
            return node
        if set(node) == {"[0]"}:
            return [finalize(node["[0]"])]
        return {k: finalize(v) for k, v in node.items()}

    tree = finalize(root)
    assert isinstance(tree, dict)
    tree["provenance"] = {
        "device": {"backend": "cpu", "kind": "cpu", "count": 1},
        "platform": "Linux-test",
        "cpu": {"model": "TestCPU"},
        "env": {"LPC_THREADS": "4"},
    }
    for block in tree["systems"].values():
        block["context"].update(
            {
                n: dig("1")
                for n in (
                    "state_mean_digest",
                    "cov_digest",
                    "whiten_digest",
                    "unwhiten_digest",
                    "main_digest",
                    "estimator_digest",
                )
            }
        )
        block.setdefault("fitted", {})["allocator_digest"] = dig("a")
        for entry in block.get("validation", {}).get("estimators", {}).values():
            entry["weights_digest"] = dig("e")
    for entry in tree.get("estimators", {}).values():
        entry["weights_digest"] = dig("e")
    return tree


def scaled(tree: object, factor: float, path: tuple[str, ...] = ()) -> object:
    """Return a copy with every float multiplied by ``factor``, except under
    ``config`` and ``context``.
    """
    if isinstance(tree, dict):
        return {
            k: (
                tree[k]
                if (not path and k in ("config", "provenance"))
                or k == "context"
                else scaled(tree[k], factor, (*path, k))
            )
            for k in tree
        }
    if isinstance(tree, list):
        return [scaled(v, factor, path) for v in tree]
    return tree * factor if type(tree) is float else tree


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_whole_pilot_schema_runs_with_no_untagged_leaf(
    name: str,
) -> None:
    """Every float shape of the real schema runs through the tolerance rules.

    The schema is that of P1, or of P0 plus the smoke. The test builds a
    results tree with each such shape and compares it with a copy on
    another device (tier T1). Each float of the copy moves by a relative
    5e-13 (0.5 times the chain tolerance 1e-12), and then by 2e-12 (2
    times). Reference: the 1e-12 and 1e-4 s of the plan, and the chain of
    each leaf from the old column of the fixture or the known set.

    Asserted: no leaf is untagged or NOT COMPUTED for lack of a tag. At 0.5
    times, nothing fails except the T1 LM rule ``fraction_no_decrease``
    (exact). At 2 times, each failure is a leaf of a chain that does not use
    the network, or a V1/V2 or LM rule. At least one failure is a leaf that
    an override tagged, so the tool reads the overrides.
    """
    tree = tree_from_shapes(ALL_SHAPES[name])
    new = copy.deepcopy(tree)
    edit(new, "provenance/device/backend", "gpu")
    edit(new, "provenance/device/kind", "gpu")
    for factor, label in ((1 + 5e-13, "low"), (1 + 2e-12, "high")):
        res = cr.compare_trees(
            tree, scaled(new, factor), allow_not_computed=True
        )
        assert res.tier.name == "T1", res.tier
        assert (
            res.untagged == 0 and res.untagged_leaves == [] and res.census == {}
        )
        assert not [
            r
            for r in res.rows
            if r.outcome == "NOT COMPUTED" and r.rule == cr.UNTAGGED_RULE
        ]
        failing = [r for r in res.rows if r.outcome in ("FAIL", "FINDING")]
        if label == "low":
            assert {r.rule for r in failing} <= {"T1: exact"}, {
                r.rule for r in failing
            }
        else:
            assert failing
            for r in failing:
                assert (
                    cr.chain_of(r.path) in cr.cp.NETWORK_INDEPENDENT
                    or r.rule.startswith(("V1", "V2", "T1:"))
                    or "LM summary" in r.rule
                ), (r.path, r.rule)
            assert any(
                cr.chain_source(r.path)[1] == "override"
                for r in failing
                if cr.chain_of(r.path) in cr.cp.NETWORK_INDEPENDENT
            )


# What the report prints
def test_report_prints_tag_summary_and_override_reasons() -> None:
    """The report prints the tag summary and the override reasons.

    It says how many float leaves each source tagged and that none is
    untagged. It prints the reason of each override pattern that tagged a
    DIFFERING leaf, and ``--tags`` prints the whole override table.
    """
    ref, new = tier_pair("T1")
    for tree in (ref, new):
        block_leaf(tree, "verification", {"P2c": {"fraction_violations": 0.2}})
    edit(new, f"{S}/verification/P2c/fraction_violations", 0.2 + 2e-12 * 0.2)
    res = run(ref, new)
    text = "\n".join(cr.render(res, "a", "b"))
    assert (
        "untagged 0" in text
        and "compare_pilot table" in text
        and "override" in text
    )
    assert (
        "systems/*/verification/P2c/fraction_violations" in text
        and "error_bound.py" in text
    )
    full = "\n".join(cr.render(res, "a", "b", tags=True))
    assert full.count("\n") > text.count("\n")
    for tag in cr.TAGS.rules:
        assert tag.pattern in full, tag.pattern


def test_the_command_line_prints_the_tag_table_with_tags(
    tmp_path: Path, capsys
) -> None:
    """``--tags`` is an option of the comparison (it needs the two files); it
    changes no exit code and prints the table.
    """
    a = tmp_path / "a.json"
    a.write_text(json.dumps(make()))
    assert cr.main([str(a), str(a), "--tags"]) == 0
    out = capsys.readouterr().out
    assert "chain tags assigned by override" in out and "RESULT: PASS" in out


# Owner rulings OF-7 (H1a fit re-tag) and OF-5 (TD failing rule). See
# DEC-0030 (owner rulings on the rehearsal tools) in
# docs/agent/records/decisions.md.
#
# References, independent of the tool: the ruling text, and section Q1.4 of
# the *Q1 note* docs/archive/notes/2026-10-14-math-wu0003-9-q1.md (the class
# of each leaf, typed here). Also the class (a) tolerance 1e-4 s and the (b)
# to (g) tolerance 1e-4 |ref| of the plan, evaluated by hand on the H1a
# block of the synthetic tree (``with_h1a``: ``ci_inverse_dim`` [0.48,
# 0.65], so s = 0.65), and the away arms of DEC-0027 by hand. Tolerances:
# decisions and counts are exact. The numeric cases use 0.5 x and 2 x the
# number of the plan, so round-off (1e-16 relative) never decides a case.
#
# Pattern -> class letter: the four leaves that the ruling names, and
# nothing else
OF7_RETAGS = {
    "systems/*/H1a/by_noise/*/fitted_inverse_dim": "a",
    "systems/*/H1a/by_noise/*/ci_inverse_dim/[]": "a",
    "systems/*/H1a/by_noise/*/floor_rms": "g",
}
# the shapes of the pilot schema (both fixtures) that the retag rows match
OF7_SHAPES = {
    f"systems/<sys>/H1a/by_noise/{rho}/{leaf}"
    for rho in ("0.01", "0.02")
    for leaf in ("ci_inverse_dim/[]", "fitted_inverse_dim", "floor_rms")
}
OF7_KEPT_CP = (
    "ratio",
    "ratio_ci/[0]",
    "ratio_ci/[1]",
    "median_seed_by_n_lib/1000",
)


def test_of7_retag_table_is_pinned_to_the_four_named_leaves() -> None:
    """Ruling OF-7 re-tags the four named leaves and nothing else.

    The ruling (H1a fit re-tag) names ``fitted_inverse_dim``,
    ``ci_inverse_dim[0..1]`` and ``floor_rms``. Pinned: the three patterns
    and their classes (a, a, g: Q1 note, section Q1.4). Each keeps the
    dependence chain ``cp`` (the note says not to edit that meaning) and
    cites the note. On both schema fixtures (P1, and P0 plus smoke) they
    match exactly the six shapes of the two noise levels. This is 4 leaves x
    2 rho x 3 systems = 24 per pilot (counted by hand: a ``[]`` shape stands
    for 2 endpoints). ``ratio``, ``ratio_ci``, ``median_seed_by_n_lib`` and
    ``inverse_dim_reference`` are not re-tagged, so the cp 1e-12 rule stays
    for each other leaf.
    """
    assert {r.pattern: r.scale for r in cr.RETAGS.rules} == OF7_RETAGS
    for r in cr.RETAGS.rules:
        assert (
            r.chain == "cp"
            and "2026-10-14-math-wu0003-9-q1" in r.reason
            and "OF-7" in r.reason
        ), r.pattern
    # Each row prints the basis of its own class (Q1 note, section Q1.3).
    # Class (a) rests on the a-priori bound 4.0e-5 s, factor 2.5. floor_rms
    # rests on the measured flip <= 6.3e-7 and stopping error <= 6.8e-7
    # relative, factor >= 70.
    for r in cr.RETAGS.rules:
        if r.scale == "a":
            assert (
                "4.0e-5 s" in r.reason and "factor 2.5" in r.reason
            ), r.pattern
        else:
            assert r.pattern.endswith("floor_rms")
            assert (
                "6.3e-7" in r.reason
                and "6.8e-7" in r.reason
                and "factor >= 70" in r.reason
            )
            assert "4.0e-5" not in r.reason and "factor 2.5" not in r.reason
    for name, shapes in ALL_SHAPES.items():
        hit = {s for s in shapes if cr.retag_of(concrete(s)) is not None}
        assert hit == OF7_SHAPES, name
        n_leaves = sum(2 if s.endswith("/[]") else 1 for s in hit) * 3
        assert n_leaves == 24
    base = ("systems", "lorenz63", "H1a")
    for leaf in OF7_KEPT_CP + ("inverse_dim_reference",):
        path = (
            (*base, "inverse_dim_reference")
            if leaf == "inverse_dim_reference"
            else (*base, "by_noise", "0.01", *leaf.split("/"))
        )
        assert cr.retag_of(path) is None and cr.chain_of(path) == "cp", leaf
    # a retag row is not a chain tag: a leaf of that shape outside H1a stays
    # untagged
    assert (
        cr.retag_of(
            ("systems", "lorenz63", "novel", "by_noise", "0.01", "floor_rms")
        )
        is None
    )
    assert (
        cr.chain_of(
            ("systems", "lorenz63", "novel", "by_noise", "0.01", "floor_rms")
        )
        == ""
    )


def test_of7_declared_class_is_the_class_the_tool_assigns_to_the_leaf() -> None:
    """A re-tag row declares the class it applies (a: the interval scale s =
    max(|lo|, |hi|); g: |ref|).

    The class the tool derives for each leaf of an H1a block
    (``classify_float``) must equal it, with the scale s = 0.65 of [0.48, 0.65]
    for the class-(a) leaves (hand value).
    """
    flat = cr.flatten(with_h1a(make()))
    for leaf, letter in (
        ("fitted_inverse_dim", "a"),
        ("ci_inverse_dim/[0]", "a"),
        ("ci_inverse_dim/[1]", "a"),
        ("floor_rms", "g"),
    ):
        path = tuple(f"{H1A}/{leaf}".split("/"))
        retag = cr.retag_of(path)
        assert retag is not None and retag.scale == letter, leaf
        cls, scale, defaulted = cr.classify_float(flat, path)
        assert cls == letter and not defaulted, leaf
        if letter == "a":
            assert scale == 0.65


# leaf -> (reference value, absolute tolerance by hand, outcome beyond it, rule)
OF7_CASES = {
    "fitted_inverse_dim": (
        0.55,
        1e-4 * 0.65,
        "FAIL",
        "QoI / interval endpoint (OF-7 re-tag)",
    ),
    "ci_inverse_dim/[0]": (
        0.48,
        1e-4 * 0.65,
        "FAIL",
        "QoI / interval endpoint (OF-7 re-tag)",
    ),
    "ci_inverse_dim/[1]": (
        0.65,
        1e-4 * 0.65,
        "FAIL",
        "QoI / interval endpoint (OF-7 re-tag)",
    ),
    "floor_rms": (
        0.03,
        1e-4 * 0.03,
        "FINDING",
        "class (b) to (g) (OF-7 re-tag)",
    ),
}


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
@pytest.mark.parametrize("leaf", sorted(OF7_CASES))
def test_of7_retagged_leaf_meets_the_a6_rule_at_half_and_fails_at_double(
    tier: str, leaf: str
) -> None:
    """A re-tagged leaf meets the QoI rule at 0.5 times and fails at 2 times.

    By hand: ``fitted_inverse_dim`` 0.55 with the reference interval [0.48,
    0.65] has s = 0.65. Thus the QoI tolerance is 1e-4 x 0.65 = 6.5e-5. A
    move of 0.5 times passes (relative 5e-5 of s), and 2 times FAILS
    (2e-4). The same holds for the endpoints. ``floor_rms`` 0.03 is class
    (g): 1e-4 x 0.03 = 3e-6, and 2 times is a FINDING (the (b) to (g)
    outcome). Under the cp 1e-12 rule, 0.5 times would FAIL (6.5e-5 / 0.55
    = 1.2e-4, far above 1e-12) and print the OF-7 pointer. Under the
    re-tag it passes, with no pointer, and the rule names the re-tag.
    """
    value, tol, beyond, rule = OF7_CASES[leaf]
    for factor, outcome in ((0.5, "pass"), (2.0, beyond)):
        ref, new = tier_pair(tier)
        for tree in (ref, new):
            with_h1a(tree)
        edit(new, f"{H1A}/{leaf}", value + factor * tol)
        r = row(run(ref, new), f"{H1A}/{leaf}")
        assert r.outcome == outcome and r.rule == rule, (leaf, factor)
        assert r.tol == 1e-4 and r.cls == ("g" if leaf == "floor_rms" else "a")
        assert cr.OF7_POINTER not in r.note


def test_of7_floor_rms_follows_tol_other() -> None:
    """``floor_rms`` is class (g), so ``--tol-other`` governs it.

    A move of 0.5 x 3e-6 = 1.5e-6 is 5e-5 relative: a pass at the default 1e-4
    and a FINDING at 1e-5 (by hand, 1e-5 x 0.03 = 3e-7, which is below 1.5e-6).
    """
    ref, new = tier_pair("T2")
    for tree in (ref, new):
        with_h1a(tree)
    edit(new, f"{H1A}/floor_rms", 0.03 + 1.5e-6)
    assert row(run(ref, new), f"{H1A}/floor_rms").outcome == "pass"
    r = row(run(ref, new, tol_other=1e-5), f"{H1A}/floor_rms")
    assert r.outcome == "FINDING" and r.tol == 1e-5


@pytest.mark.parametrize("tier", ["T1", "T2", "T3"])
def test_of7_effect_the_four_pass_ratio_leaves_still_fail(
    tier: str,
) -> None:
    """The effect of the ruling on a pair like the S3 kernel pair, in the
    synthetic tree.

    Every H1a fit leaf moves by 3e-7 relative (the largest measured on that pair
    is 2.94e-7 of s). The four named leaves pass. ``ratio`` and
    ``ratio_ci/[0|1]`` (same fit, not named) still FAIL cp 1e-12 with the
    pointer, so the exit is 1 and the pointer leaves per (system, rho) are 3 (18
    per pilot). With only the four moved, the pair passes (exit 0) and prints no
    pointer. Reference: 3e-7 against the plan's 1e-12 and 1e-4, by hand.
    """
    ref, new = tier_pair(tier)
    for tree in (ref, new):
        with_h1a(tree)
    four = (
        ("fitted_inverse_dim", 0.55),
        ("floor_rms", 0.03),
        ("ci_inverse_dim/[0]", 0.48),
        ("ci_inverse_dim/[1]", 0.65),
    )
    for leaf, value in four:
        edit(new, f"{H1A}/{leaf}", value * (1 + 3e-7))
    res = run(ref, new)
    assert res.exit_code == 0 and all(
        r.outcome == "pass"
        for r in res.rows
        if r.path[:4] == ("systems", "lorenz63", "H1a", "by_noise")
    )
    assert "pointer:" not in "\n".join(cr.render(res, "a", "b"))
    for leaf, value in (
        ("ratio", 1.09),
        ("ratio_ci/[0]", 0.96),
        ("ratio_ci/[1]", 1.3),
    ):
        edit(new, f"{H1A}/{leaf}", value * (1 + 3e-7))
    res = run(ref, new)
    assert res.exit_code == 1
    assert [r.outcome for r in res.rows if cr.OF7_POINTER in r.note] == [
        "FAIL"
    ] * 3
    assert {
        r.path[-1] if r.path[-1] == "ratio" else "/".join(r.path[-2:])
        for r in res.rows
        if r.outcome == "FAIL"
    } == {"ratio", "ratio_ci/[0]", "ratio_ci/[1]"}


def test_of7_retag_without_a_reference_interval_keeps_cp_and_says_so() -> None:
    """A class-(a) re-tag needs the reference interval (its scale s).

    If the reference has none, the class cannot be established. The tool does
    not guess a looser class: the strict cp 1e-12 rule stays and the row says
    why. By hand, ``fitted_inverse_dim`` moved by 1e-7 relative fails cp 1e-12.
    """
    ref, new = tier_pair("T2")
    for tree in (ref, new):
        with_h1a(tree)
        edit(tree, f"{H1A}/ci_inverse_dim", None)
    edit(new, f"{H1A}/fitted_inverse_dim", 0.55 * (1 + 1e-7))
    r = row(run(ref, new), f"{H1A}/fitted_inverse_dim")
    assert (
        r.outcome == "FAIL" and r.rule == "cp chain relative" and r.tol == 1e-12
    )
    assert (
        "OF-7 re-tag not applied" in r.note
        and "no reference interval" in r.note
    )


def test_of7_an_untagged_float_leaf_still_exits_2_beside_retagged_leaves() -> (
    None
):
    """The ruling re-tags a tolerance, not a schema.

    An untagged float leaf is still NOT COMPUTABLE (exit 2), also when it has
    the name of a re-tagged leaf under another block, and the re-tagged leaves
    beside it still pass.
    """
    ref, new = tier_pair("T2")
    for tree in (ref, new):
        with_h1a(tree)
        edit(tree, f"{S}/novel", {"by_noise": {"0.01": {"floor_rms": 0.03}}})
    edit(new, f"{H1A}/fitted_inverse_dim", 0.55 * (1 + 1e-7))
    res = run(ref, new)
    assert res.exit_code == 2
    assert res.untagged_leaves == [
        ("systems", "lorenz63", "novel", "by_noise", "0.01", "floor_rms")
    ]
    assert row(res, f"{H1A}/fitted_inverse_dim").outcome == "pass"
    edit(new, f"{S}/novel/by_noise/0.01/floor_rms", 0.04)
    res = run(ref, new)
    assert (
        res.exit_code == 2
        and row(res, f"{S}/novel/by_noise/0.01/floor_rms").outcome
        == "NOT COMPUTED"
    )


def test_of7_report_names_the_retag_and_the_tags_option_prints_the_table() -> (
    None
):
    """The report says which re-tag decided a differing leaf (pattern, class,
    reason), and ``--tags`` prints the whole re-tag table with the float-leaf
    counts per run.

    By hand, one noise level of the synthetic block gives 1 + 2 + 1 = 4 leaves.
    """
    ref, new = tier_pair("T2")
    for tree in (ref, new):
        with_h1a(tree)
    edit(new, f"{H1A}/fitted_inverse_dim", 0.55 * (1 + 1e-7))
    res = run(ref, new)
    text = "\n".join(cr.render(res, "a", "b"))
    assert (
        "OF-7 re-tag systems/*/H1a/by_noise/*/fitted_inverse_dim: class a, 1 "
        "differing leaves" in text
    )
    full = "\n".join(cr.render(res, "a", "b", tags=True))
    assert "tolerance re-tags (OF-7, owner ruling of 2026-10-18" in full
    for pattern in OF7_RETAGS:
        assert pattern in full
    assert (
        "systems/*/H1a/by_noise/*/ci_inverse_dim/[]: class a, float leaves 2 "
        "REF, 2 NEW" in full
    )
    assert (
        "systems/*/H1a/by_noise/*/fitted_inverse_dim: class a, float leaves 1 "
        "REF, 1 NEW" in full
    )
    assert (
        "systems/*/H1a/by_noise/*/floor_rms: class g, float leaves 1 REF, 1 NEW"
        in full
    )


# Ruling OF-5 (TD failing rule): the away-arm form alone decides
def h3c_td_pair(
    est0: float, ci0: list, est1: float, ci1: list
) -> tuple[dict, dict]:
    """Build a TD pair whose only differing primary part is H3c, with the given
    estimates and intervals.
    """
    ref, new = td_pair()
    edit(ref, f"{S}/H3c/A5_over_A4_mse", est0)
    edit(ref, f"{S}/H3c/ci", ci0)
    edit(new, f"{S}/H3c/A5_over_A4_mse", est1)
    edit(new, f"{S}/H3c/ci", ci1)
    return ref, new


def test_td_failing_rule_is_the_away_form_alone() -> None:
    """Ruling OF-5: a part fails if and only if z_away > 3.4.

    z_sym is information only. Hand cases of the away arms, with z_level =
    2.39398:

    * Short away arms (0.2, hw 1), d = 2: z_away = 2 z_level / hypot(0.2,
      0.2) = 16.9. This is above 3.4, so the part fails (z_sym = 3.386).
    * Long away arms (1.8, hw 1), d = 2.02: z_sym = 2.02 z_level / sqrt 2 =
      3.420, above 3.4, but z_away = 1.90. The part passes under the
      ruling, which a rule on max(z_sym, z_away) would fail. z_sym is
      printed.

    ``n_fail`` counts z_away only, ``max_z`` is the largest z_away, the
    governing field says ``z_away``, and the result is JSON-serializable
    with both z values.
    """
    ref, new = h3c_td_pair(0.0, [-0.2, 1.8], 2.0, [0.2, 2.2])
    res = run(ref, new)
    part = next(p for p in res.td["parts"] if p["part"] == "H3c")
    assert (
        part["z_sym"] < 3.4 < part["z_away"]
        and part["fail"]
        and part["z_governing"] == part["z_away"]
    )
    assert res.td["n_fail"] == 1 and res.exit_code == 1
    assert (
        res.td["governing"] == "z_away"
        and res.td["max_z"] == res.td["max_away"]
    )
    ref, new = h3c_td_pair(0.0, [-1.8, 0.2], 2.02, [1.82, 3.82])
    res = run(ref, new)
    part = next(p for p in res.td["parts"] if p["part"] == "H3c")
    assert (
        part["z_sym"] == pytest.approx(2.02 * Z_LEVEL / math.sqrt(2), rel=1e-5)
        and part["z_sym"] > 3.4
    )
    assert (
        part["z_away"]
        == pytest.approx(2.02 * Z_LEVEL / math.hypot(1.8, 1.8), rel=1e-5)
        and part["z_away"] < 3.4
    )
    assert not part["fail"] and res.td["n_fail"] == 0 and res.exit_code == 0
    assert res.td["max_z"] == res.td["max_away"] < 3.4 < res.td["max_sym"]
    back = json.loads(json.dumps(res.td))
    assert back["governing"] == "z_away" and back["parts"][0]["z_sym"] >= 0.0
    h3c = next(p for p in back["parts"] if p["part"] == "H3c")
    assert (
        h3c["z_sym"] == part["z_sym"]
        and h3c["z_away"] == part["z_away"]
        and h3c["z_governing"] == part["z_away"]
    )


def test_td_report_names_the_governing_form() -> None:
    """The printed header names the governing form and the bound.

    The symmetric column and sums are labeled information, and the failing-parts
    count is the away count. ``--td-only`` prints the same.
    """
    ref, new = h3c_td_pair(0.0, [-1.8, 0.2], 2.02, [1.82, 3.82])
    text = "\n".join(cr.render(run(ref, new), "a", "b"))
    assert (
        "bound 3.4 on z_away" in text
        and "OF-5" in text
        and "z_sym (information)" in text
    )
    assert "max(|z_sym|, |z_away|)" not in text
    lines, code = cr.run_td_only(ref, new, "a", "b")
    assert code == 0 and "bound 3.4 on z_away" in "\n".join(lines)
