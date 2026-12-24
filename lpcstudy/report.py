"""Turn the study results into verdicts, a Markdown report and figures.

The study design is docs/study/proposal_and_methods_v3.md (v3). It tests
if four local predictability conditions decide how to blend two
forecasters on Lorenz-63, Rossler and Chua. *CP* is the analog forecaster
(context parroting). It copies the future of the nearest past delay
vector. *PLP* is the physics-based forecaster (latent-state propagation).
It estimates the hidden state, then integrates the known equations. Each
hypothesis gets a *verdict* for each system: "pass", "fail" or
"inconclusive". A hypothesis is "supported" only if all three systems pass.

This module is the last stage of a run. It only formats the stored numbers
of the ``results`` dictionary, and changes no number and no verdict.
``verdicts`` combines the system verdicts into one verdict for each row of
``identifiers.HYPOTHESIS_TABLE``. ``write_markdown`` writes ``RESULTS.md``.
Read it first, because it calls the section helpers in report order.
``make_figures`` and ``save_json`` write four PNG figures and
``results.json``. The long fixed texts (interval labels, figure captions,
uncertainty budget) are in ``budget``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .allocation import RULE_LABELS  # noqa: E402
from .budget import (  # noqa: E402
    budget_lines,
    caption_figure,
    figure_caption_lines,
    interval_label_lines,
    level_text,
    qoi_declaration_lines,
    v4_label_line,
)
from .clip_sensitivity import (  # noqa: E402
    INVARIANCE_NOT_GUARANTEED,
    part_state,
)
from .config import StudyConfig  # noqa: E402
from .identifiers import (  # noqa: E402
    HYPOTHESIS_TABLE,
    Hypothesis,
    check_keys,
)
from .statistics import V3_SYSTEMS, overall_verdict  # noqa: E402

# Line colors of the figure series, in plot order (hex RGB).
SERIES = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
]
# Colors of the main text, the secondary text and the grid (hex RGB).
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Allocation rules in the Kaplan-Meier figure, in legend order.
PLOTTED_RULES = ["A0", "A1", "A2", "A3", "A4", "A5", "A*"]


def _hypothesis_text(row: Hypothesis, computed: bool = True) -> str:
    """Return the report text of one row of the hypothesis table.

    The text is a role mark for a primary hypothesis, then the v3
    criterion. A pending row also gets a note.

    Parameters
    ----------
    row : Hypothesis
        The row of ``identifiers.HYPOTHESIS_TABLE``.
    computed : bool, optional
        False for a row with no result. Its note then says "not computed",
        not "computed with the v1 statistic".

    Returns
    -------
    str
        The text of the "Hypothesis" column.
    """
    text = ("[primary] " if row.role == "primary" else "") + row.criterion
    if row.pending:
        until = ", ".join(row.pending)
        text += (
            f" [computed with the v1 statistic until {until}]"
            if computed
            else f" [not computed until {until}]"
        )
    return text


# Text of the "Hypothesis" column for each row key of the table.
HYPOTHESES: dict[str, str] = {
    row.key: _hypothesis_text(row) for row in HYPOTHESIS_TABLE
}

# Validation checks V1 to V6, by result key: (row label, criterion text,
# pass test). The pass test is None for a check that is only reported.
VALIDATION_CRITERIA = {
    "delay_jacobian_rel_err": (
        "V1 delay-map Jacobian vs finite differences",
        "< 1e-4",
        lambda v: v < 1e-4,
    ),
    "gain_rel_err": (
        "V1 amplifier g_H vs finite differences",
        "< 1e-4",
        lambda v: v < 1e-4,
    ),
    "crlb_ratio_median": (
        "V2 least squares / Cramer-Rao",
        "[0.8, 1.2]",
        lambda v: 0.8 <= v <= 1.2,
    ),
    "cp_median_vpt_lyapunov": (
        "V3 CP valid-prediction time (LT, theta=0.4)",
        "reported",
        None,
    ),
    "convergence": (
        "V4 w* bootstrap half-width at used M",
        "<= 0.05",
        lambda v: v <= 0.05,
    ),
    "km_max_abs_dev": (
        "V5 Kaplan-Meier vs exact",
        "< 0.01",
        lambda v: v < 0.01,
    ),
    "integrator_max_dev_sigma": (
        "V6 RK4 step halving (sigma_x)",
        "< 1e-3",
        lambda v: v < 1e-3,
    ),
}

# Flag of the verdict of one system in the verdict table.
FLAGS = {"pass": "PASS", "fail": "FAIL", "inconclusive": "INCONCLUSIVE"}
# Overall word of a row with no pass or fail bar (the gain bound).
REPORTED_VERDICT = "reported (no pass/fail)"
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
# Introduction of the report: how a verdict is decided and combined.
INTRO = (
    "Generated by `python -m lpcstudy`. Each criterion is decided per "
    "system by its interval against the pre-registered band of the "
    "proposal (v3 §2): pass, fail or inconclusive. A hypothesis is "
    "*supported* if it passes on all three systems, *not supported* if it "
    "fails on at least one, and *inconclusive* otherwise; a system that "
    "was not run counts as inconclusive (v3 §7). A validation-gate FAIL "
    "marks that system's results provisional (v3 §6 E0); it does not "
    "change the verdicts."
)
# Note under the gate line at the smoke preset. V7, the check of the noise
# estimate, is only a plumbing check there. See DEC-0015 (V7 at the smoke
# preset) in docs/agent/records/decisions.md.
SMOKE_GATE_NOTE = (
    "Note: at the smoke preset a gate FAIL is expected. V7 is a plumbing "
    "check there, judged at pilot size and above (DEC-0015)."
)
# Suffix of the names of the two V7 rows at the smoke preset.
V7_SMOKE_LABEL = (
    " (smoke: plumbing-size numbers, judged at pilot size; DEC-0015)"
)


def verdicts(results: dict, config: StudyConfig) -> dict:
    """Combine the system verdicts into one verdict for each table row.

    The verdict of one system for one criterion is the string "pass",
    "fail" or "inconclusive" at ``results["systems"][s][key]["verdict"]``.
    It is never a boolean, so an inconclusive result cannot look like a
    failure. ``statistics.overall_verdict`` gives the overall verdict over
    the three v3 systems. A row is supported only if all three pass, and
    not supported if a system fails. Otherwise it is inconclusive, with the
    missing systems listed. Thus a run of one system (the smoke preset)
    never reads "supported". See DEC-0016 O1 (overall verdict) in
    docs/agent/records/decisions.md.

    The validation gate changes no verdict. A gate failure only marks the
    results of that system provisional (v3 section 6, E0). The Markdown
    shows this next to the gate line. The Q-N row gets a reading, not a
    verdict. The gain-bound row has no pass or fail bar (v3 section 2).

    Parameters
    ----------
    results : dict
        Study results.
    config : StudyConfig
        Configuration. It names the core systems.

    Returns
    -------
    dict
        For each table row with a result: ``by_system`` (the verdict
        string of each system), ``verdict``, and ``missing_systems`` for a
        decided row. A row with no result in any system is absent.

    Raises
    ------
    KeyError
        If a row has a result in some systems but not in all of them.
    ValueError
        If the results of a system have a key with the form of a
        hypothesis key that is not in the identifier table (an older
        schema, v1 keys). Also if a decided row has no valid ``verdict``
        (an older schema that stored a boolean ``pass``). Nothing is
        relabeled. Also if a run that is not an extension run has a system
        that is not one of the three v3 systems.

    Notes
    -----
    A run with an extension system (``EXTENSION_SYSTEMS``) does not call
    ``overall_verdict``. Each decided row then stores ``by_system`` and the
    word ``PER_SYSTEM_VERDICT``, with no ``missing_systems``. A run of the
    v3 systems alone is unchanged.
    """
    out = {}
    systems = [s for s in config.core_systems if s in results["systems"]]
    # An extension run has a system of EXTENSION_SYSTEMS, and each of its
    # systems is a v3 or an extension system. It takes the per-system branch
    # below. Any other system name goes to ``overall_verdict``, which raises.
    extension_run = any(s in EXTENSION_SYSTEMS for s in systems) and all(
        s in V3_SYSTEMS or s in EXTENSION_SYSTEMS for s in systems
    )
    # Check the keys before the code reads a flag. Thus a results file from
    # before v3 is never relabeled.
    for s in systems:
        try:
            check_keys(results["systems"][s])
        except ValueError as stale:
            raise ValueError(
                f"results of system {s} use identifiers of a schema older "
                f"than WU-0002.2 (v1 keys); regenerate them with a new "
                f"run: {stale}"
            ) from None
    for row in HYPOTHESIS_TABLE:
        if not any(row.key in results["systems"][s] for s in systems):
            # No result in any system. write_markdown lists the row.
            continue
        if row.role == "estimate":
            # Q-N is an estimate. It gets a reading, not a verdict (v3,
            # section 7).
            readings = {}
            for s in systems:
                res = results["systems"][s][row.key]
                readings[s] = res[res["primary"]]["logit_w_interior"]["reading"]
            out[row.key] = {
                "by_system": readings,
                "verdict": "estimate (read, no pass/fail)",
            }
            continue
        if row.role == "reported":
            # The gain bound has no bar (v3, section 2). The index into
            # each system raises KeyError if one system has no result.
            for s in systems:
                results["systems"][s][row.key]
            out[row.key] = {
                "by_system": {s: "reported" for s in systems},
                "verdict": REPORTED_VERDICT,
            }
            continue
        found = {
            s: results["systems"][s][row.key].get("verdict") for s in systems
        }
        stale = [s for s, v in found.items() if v not in FLAGS]
        if stale:
            raise ValueError(
                f"result {row.key} of system(s) {stale} has no verdict "
                "(pass, fail or inconclusive): written before WU-0002.9; "
                "regenerate it with a new run"
            )
        if extension_run:
            out[row.key] = {"by_system": found, "verdict": PER_SYSTEM_VERDICT}
            continue
        overall, missing = overall_verdict(found)
        out[row.key] = {
            "by_system": found,
            "verdict": overall,
            "missing_systems": missing,
        }
    return out


def _fmt(value: float | None, digits: int = 3) -> str:
    """Format a number to ``digits`` significant digits.

    Return "n/a" for None or NaN.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}g}"


def _interval(ci: list | None, digits: int = 3) -> str:
    """Format a stored interval as ``[lo, hi]``, or "n/a" for None."""
    if ci is None:
        return "n/a"
    return f"[{_fmt(ci[0], digits)}, {_fmt(ci[1], digits)}]"


def _verdict_text(res: dict) -> str:
    """Return the verdict of a result, with its stored reason if it has one."""
    reason = f" ({res['reason']})" if res.get("reason") else ""
    return f"{res['verdict']}{reason}"


def _h1a_numbers(r: dict) -> str:
    """Format the fitted inverse dimensions and their ratios."""
    parts = [
        f"rho={k}: 1/d (n_lib fit)={_fmt(v['fitted_inverse_dim'])}, "
        f"ratio {_fmt(v['ratio'])} [{_fmt(v['ratio_ci'][0])}, "
        f"{_fmt(v['ratio_ci'][1])}] {_verdict_text(v)}"
        for k, v in r["by_noise"].items()
    ]
    reference = _fmt(r["inverse_dim_reference"])
    return "; ".join(parts) + f" (1/d_LB={reference})"


def _h1b_numbers(r: dict) -> str:
    """Format the seed-amplifier slopes."""
    plp = r["PLP"]
    return (
        f"CP {_fmt(r['CP']['slope'])}, PLP {_fmt(plp['slope'])} "
        f"[{_fmt(plp['ci'][0])}, {_fmt(plp['ci'][1])}]: "
        f"{_verdict_text(r)}"
    )


def _h1c_numbers(r: dict) -> str:
    """Format the median horizon ratios."""
    plp, cp = r["PLP"], r["CP"]
    return (
        f"PLP {_fmt(plp.get('median_ratio'))} "
        f"{_interval(plp.get('ci'))}: {_verdict_text(r)}; "
        f"CP {_fmt(cp.get('median_ratio'))} "
        f"{_interval(cp.get('ci'))} (reported, no verdict)"
    )


def _h1d_numbers(r: dict) -> str:
    """Format the proxy rank correlations."""
    s = {name: row["spearman"] for name, row in r["rows"].items()}
    return (
        f"eps {_fmt(s['analog_seed'], 2)}, "
        f"delta {_fmt(s['estimation_seed'], 2)}, "
        f"Lambda {_fmt(s['growth'], 2)}, N {_fmt(s['nhat'], 2)}: "
        f"{_verdict_text(r)}"
    )


def _qn_numbers(r: dict) -> str:
    """Format the noise-redundancy gains."""

    def block(profile: str, target: str) -> str:
        """Return the reading and delta R^2 of one target."""
        d = r[profile][target]
        interval = f"[{_fmt(d['ci'][0], 2)}, {_fmt(d['ci'][1], 2)}]"
        delta = f"dR2 {_fmt(d['delta_r2'], 2)} {interval}"
        if "reading" in d:
            return f"{d['reading']} ({delta})"
        return delta

    primary, deployable = r["primary"], r["deployable"]
    return (
        f"{primary}: interior {block(primary, 'logit_w_interior')}, "
        f"w*=0 {block(primary, 'w_zero_indicator')}, "
        f"log T {block(primary, 'log_horizon')}; "
        f"deployable interior "
        f"{deployable['logit_w_interior']['reading']}, "
        f"w*=0 {deployable['w_zero_indicator']['reading']} "
        f"(w*=0: {r['n_w_zero']}, w*=1: {r['n_w_one']})"
    )


def _h2a_numbers(r: dict) -> str:
    """Format both parts of the separation test."""
    two = r["part_ii"]
    zero, interior = two["zero"], two["interior"]
    return (
        f"(i) {r['part_i_verdict']}: "
        f"range {_fmt(r['median_range'])} "
        f"(CI hi {_fmt(r['range_ci'][1])}, "
        f"n={r['n_eligible_states']}); "
        f"(ii) {r['part_ii_verdict']}: partial r zero "
        f"{_fmt(zero['partial_corr'], 2)} "
        f"[{_fmt(zero['ci'][0], 2)}, {_fmt(zero['ci'][1], 2)}], "
        f"interior {_fmt(interior['partial_corr'], 2)} "
        f"[{_fmt(interior['ci'][0], 2)}, "
        f"{_fmt(interior['ci'][1], 2)}] "
        f"(w*=0: {r['n_w_zero']}, w*=1: {r['n_w_one']})"
    )


def _h2b_numbers(r: dict) -> str:
    """Format the noise and library responses of the weight."""
    change = r["library_change"]
    return (
        f"rho rank corr {_fmt(r['noise']['mean_state_spearman'], 2)};"
        f" n_lib 10^3->10^4 change {_fmt(change['mean_change'], 2)} "
        f"{_interval(change['ci'], 2)}: {_verdict_text(r)}"
    )


def _h2c_numbers(r: dict) -> str:
    """Format the gains of the state-dependent rule."""
    best = f"A4_minus_{r['best_single']}"

    def part(p: dict) -> str:
        """Return the mean, interval, gain and verdict of a part."""
        return (
            f"{_fmt(p['mean'], 3)} {_interval(p['ci'])} "
            f"({_fmt(100 * p['relative'], 3)}%) {_verdict_text(p)}"
        )

    oracle_gain = _fmt(100 * r["A4o_minus_A2"]["relative"], 3)
    return (
        f"A4-A2 {part(r['A4_minus_A2'])}; "
        f"A4-{r['best_single']} {part(r[best])}; "
        f"A4o-A2 {oracle_gain}% (reported): {_verdict_text(r)}"
    )


def _h2d_numbers(r: dict) -> str:
    """Format the excess of A4 over A3."""
    return (
        f"A4/A3-1 = {_fmt(100 * r['in_distribution_excess'], 3)}% "
        f"[{_fmt(100 * r['ci'][0], 3)}, "
        f"{_fmt(100 * r['ci'][1], 3)}]%: {_verdict_text(r)}"
    )


def _gain_bound_numbers(r: dict) -> str:
    """Format the share of states within the gain bound, with the screens."""
    # A result without the counts raises KeyError. No count is hidden.
    out = r["n_screened_out"]
    screens = (
        f" of {r['n_total_states']}; screened out: "
        f"growth<=0 {out['growth_nonpositive']}, "
        f"censored {out['censored_single_forecaster']}, "
        f"covariance<0 {out['negative_covariance']}"
    )
    return (
        f"within bound {_fmt(r['fraction_within_bound'], 3)} "
        f"(n={r['n_states']}{screens}, "
        f"max gain {_fmt(r['max_gain_lyapunov'], 2)} LT); "
        f"{_p1_subset_text(r)}"
    )


def _p1_subset_text(r: dict) -> str:
    """Format the gain bound on the states of Theorem P1(d).

    An older result has no such group, and the text says so.
    """
    if "p1_subset" not in r:
        return "raw covariance>=0 at every horizon: not computed in this run"
    subset = r["p1_subset"]
    return (
        "raw covariance>=0 at every horizon: "
        f"{_fmt(subset['fraction_within_bound'], 3)} (n={subset['n_states']}; "
        f"negative at some horizon {subset['n_raw_cross_negative']})"
    )


def _h2e_numbers(r: dict) -> str:
    """Format the change of the error correlation per noise level."""
    changes = "; ".join(
        f"rho={k}: median change {_fmt(v['median_change'], 2)} "
        f"{_interval(v['ci'], 2)}"
        for k, v in r["by_noise"].items()
    )
    return changes + f": {_verdict_text(r)}"


def _h3a_numbers(r: dict) -> str:
    """Format the log-rank result and the spread within regimes."""
    holm = r["logrank_p_holm"]
    return (
        f"K={r['chosen_K']}: largest Holm p "
        f"{_fmt(max(holm) if holm else None, 3)}, "
        f"IQR {_fmt(r['iqr_lt_mean'], 2)} LT: {_verdict_text(r)}"
    )


def _h3b_numbers(r: dict) -> str:
    """Format the importances of the growth rate."""
    w, d = r["weight_lambda"], r["D"]
    return (
        f"Lambda imp: weight {_fmt(w['importance'], 2)} "
        f"{_interval(w['ci'], 2)}, "
        f"D {_fmt(d['value'], 2)} {_interval(d['ci'], 2)}, "
        f"stability {_fmt(r['stability'], 2)}: {_verdict_text(r)}"
    )


def _h3c_numbers(r: dict) -> str:
    """Format the error ratio of A5 to A4."""
    return (
        f"A5/A4 {_fmt(r['A5_over_A4_mse'], 4)} "
        f"{_interval(r['ci'], 4)}: {_verdict_text(r)}"
    )


_KEY_NUMBERS: dict[str, Callable[[dict], str]] = {
    "H1a": _h1a_numbers,
    "H1b": _h1b_numbers,
    "H1c": _h1c_numbers,
    "H1d": _h1d_numbers,
    "Q-N": _qn_numbers,
    "H2a": _h2a_numbers,
    "H2b": _h2b_numbers,
    "H2c": _h2c_numbers,
    "H2d": _h2d_numbers,
    "gain_bound": _gain_bound_numbers,
    "H2e": _h2e_numbers,
    "H3a": _h3a_numbers,
    "H3b": _h3b_numbers,
    "H3c": _h3c_numbers,
}
"""The formatter of each hypothesis-table key: it only formats stored numbers."""


def _key_number(key: str, res: dict) -> str:
    """Return a one-line summary of the numbers of one result of one system.

    Each hypothesis reports different numbers, so the function has one
    branch for each table key. Each branch only formats stored numbers.

    Parameters
    ----------
    key : str
        The hypothesis-table key, for example ``"H1b"`` or ``"Q-N"``.
    res : dict
        The results of one system. It holds the result at ``key``.

    Returns
    -------
    str
        The text of one cell of the verdict table, or "" for an unknown
        key.
    """
    result = res[key]
    formatter = _KEY_NUMBERS.get(key)
    return "" if formatter is None else formatter(result)


def _cell(value: object) -> str:
    """Return one provenance value as the text of a Markdown table cell.

    None becomes "null", and a value that is not a string becomes JSON.
    Pipes are escaped, and newlines become spaces.
    """
    if value is None:
        return "null"
    text = value if isinstance(value, str) else json.dumps(value)
    return text.replace("|", "\\|").replace("\n", " ")


def platform_line(provenance: dict) -> str:
    """Return the ``Platform:`` line of the header.

    The line names the CPU model and the kernel that each OpenBLAS library
    chose at run time. The kernel can change the last digits of a
    floating-point sum. Thus a reader who compares runs needs it.

    A failed probe never shows as a value. An unknown model shows its
    source and the read error. A failed BLAS probe prints ``BLAS probe
    failed (<error>)``. A failed library prints ``<library> unknown
    (<error>)``.

    Parameters
    ----------
    provenance : dict
        The provenance block. A block with neither ``cpu`` nor ``blas``
        (schema ``/1``, older output) gives ``Platform: not recorded``.

    Returns
    -------
    str
        ``Platform: CPU <model> · BLAS <library> <corename>, ...``. It
        reads ``BLAS none mapped`` if the probe worked and found no
        OpenBLAS.
    """
    if "cpu" not in provenance and "blas" not in provenance:
        return "Platform: not recorded"
    cpu, blas = provenance.get("cpu", {}), provenance.get("blas", {})
    model = cpu.get("model", "unknown")
    if model == "unknown" or cpu.get("error"):
        detail = ", ".join(
            str(x)
            for x in (f"source {cpu.get('source', 'none')}", cpu.get("error"))
            if x
        )
        model = f"{model} ({detail})"
    elif cpu.get("source", "/proc/cpuinfo") != "/proc/cpuinfo":
        model = f"{model} (source {cpu['source']})"
    if blas.get("error"):
        text = f"BLAS probe failed ({blas['error']})"
    else:
        parts = [
            (
                f"{entry['library']} unknown ({entry['error']})"
                if entry.get("error")
                else f"{entry['library']} {entry['corename'] or 'unknown'}"
            )
            for entry in blas.get("libraries", [])
        ]
        text = "BLAS " + (", ".join(parts) or "none mapped")
    return f"Platform: CPU {model} · {text}"


def header_lines(provenance: dict | None) -> list[str]:
    """Return the Markdown lines of the provenance header of RESULTS.md.

    The header names the seed and the code that made the file. Thus no
    reader takes a development run for a confirmatory run. See the rules
    LPC.PC.13 (regeneration and promotion) and LPC.PC.18 (provenance and
    determinism) in docs/agent/governance/project-constitution.md.

    Parameters
    ----------
    provenance : dict or None
        The ``results["provenance"]`` block, used as stored. None for
        output from before the block existed.

    Returns
    -------
    list[str]
        The label line, the ``Platform:`` line, a table with two columns
        of each key except ``config``, and the full configuration as JSON
        in a ``<details>`` block.
    """
    if provenance is None:
        return [
            "**UNPROMOTED** · provenance absent "
            "(output written before WU-0001)"
        ]
    label = provenance["label"]
    lines = [
        (
            f"**{label}**"
            if "UNPROMOTED" in label
            else f"**{label}** · **UNPROMOTED**"
        ),
        "",
        platform_line(provenance),
        "",
        "| Provenance | Value |",
        "|---|---|",
    ]
    lines += [
        f"| {key} | {_cell(value)} |"
        for key, value in provenance.items()
        if key != "config"
    ]
    lines += [
        "",
        "<details><summary>Full configuration</summary>",
        "",
        "```json",
        json.dumps(provenance["config"], indent=2),
        "```",
        "",
        "</details>",
    ]
    return lines


# Counters that are 0 by a hypothesis of Theorem P1(a) or P3 (v3), or by
# construction. A nonzero counter is a finding. The Handling section gives
# these counters the label "sentinel", but marks no result provisional.
# See DEC-0017 Q6 (provisional marks) in docs/agent/records/decisions.md.
SENTINEL_COUNTERS: frozenset[str] = frozenset(
    {
        "error_clips_cp",
        "curvature_floor",
        "pooled_curvature_floor",
        "decisive_floor",
        "closed_form_floor_a4",
        "closed_form_floor_a4o",
        "local_dim_zero_distance",
        "oracle_nonfinite",
        "oracle_gain_floor",
    }
)

# Path of the clip-sensitivity result of the PLP part of H1b.
_CLIP_H1B = "clip_sensitivity/by_hypothesis/H1b/parts/PLP"

# Paths of result counts that are sentinels. The PLP regression of H1b has
# floor 0, so its squared error goes to the floor only below 1e-12. This
# cannot occur for rho >= 0.005. The clip-sensitivity copies of that count
# read 0 for the same reason. The clip-sensitivity block is only a report.
# An exception that it catches is a defect.
SENTINEL_RESULT_PATHS: frozenset[str] = frozenset(
    {
        "H1b/PLP/n_floored",
        f"{_CLIP_H1B}/n_floored",
        f"{_CLIP_H1B}/n_floored_2L",
        "clip_sensitivity/n_caught_exceptions",
    }
)


def _handling_blocks(handling: dict) -> list[tuple[str, dict]]:
    """Return the ``(block id, record)`` pairs of a ``handling`` block.

    The list has only records with ``counts``: each cell, its
    ``evaluation`` and ``fitting`` sub-blocks, each oracle split, and the
    fit.
    """
    blocks = []
    for block_id, record in handling.get("cells", {}).items():
        blocks.append((block_id, record))
        for suffix in ("evaluation", "fitting"):
            if record.get(suffix):
                blocks.append((f"{block_id}/{suffix}", record[suffix]))
    blocks += [
        (f"oracles/{split}", record)
        for split, record in handling.get("oracles", {}).items()
    ]
    if handling.get("fitting"):
        blocks.append(("fitting", handling["fitting"]))
    return blocks


def _counter_text(name: str, value: int) -> str:
    """Return ``name = value``, marked "(sentinel)" for a sentinel counter."""
    return f"{name} = {value}" + (
        " (sentinel)" if name in SENTINEL_COUNTERS else ""
    )


def handling_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the ``## Handling`` section of RESULTS.md.

    The study counts each clip, floor, replacement and fallback, and hides
    none. The section lists the counters that are not zero, so a reader
    sees at once where the code had to intervene. The full block, with the
    zeros, stays in ``results.json``.

    The function reads ``results["handling"]``: the run totals and the
    robustness variants that raised or did not run. It also reads the
    ``handling`` block of each system: the cells with their ``evaluation``
    and ``fitting`` sub-blocks, the oracle splits, the fit, and
    ``result_counts``. The counters in ``SENTINEL_COUNTERS`` and the paths
    in ``SENTINEL_RESULT_PATHS`` get the label "sentinel". The section is
    only a report. It changes no verdict and marks no result provisional.
    Results from before the ``handling`` block existed get one line that
    says so, never an exception.

    Parameters
    ----------
    results : dict
        Study results.
    systems : list[str]
        The systems to list, in report order.

    Returns
    -------
    list[str]
        The Markdown lines of the section.
    """
    head = ["## Handling (DEF-0001: nothing silent)", ""]
    run = results.get("handling")
    if run is None:
        return [
            *head,
            "No `handling` block in these results "
            "(written before WU-0002.11).",
        ]
    totals = [
        _counter_text(name, value)
        for name, value in run["totals"].items()
        if value
    ]
    if "skipped_variants" in run:
        skipped = f"{run['skipped_variants']}."
    else:
        skipped = "not recorded in these results (written before WU-0004f)."
    lines = [
        *head,
        f"Schema `{run['schema']}`. Counts only: no number in this report "
        "depends on them, and none marks a result provisional (rate "
        "counters are report-only; whether a nonzero sentinel, or a "
        "collapsed nu cap, should mark results provisional is the owner's "
        "ruling, DEC-0017 Q6). Only nonzero counters of the main systems "
        "are listed here; the full block, with the zeros and the "
        "denominators of every block, is `handling` in `results.json` (the "
        "counters of the robustness variants are there too, under "
        "`handling.robustness`, and are not listed here). `run.log` has "
        "one line per nonzero cell, oracle or fit counter; result counts "
        "have no log line. A counter marked *sentinel* should be 0 by a "
        "theorem hypothesis or by construction: a nonzero one is a "
        "finding.",
        "",
        "Run totals (main systems): "
        + ("; ".join(totals) + "." if totals else "no counter is nonzero."),
        "",
        "Robustness variants that raised (`failed_variants`): "
        f"{run['failed_variants']}.",
        "Robustness variants not run (`skipped_variants`): " + skipped,
    ]
    for system in systems:
        handling = results["systems"][system].get("handling")
        lines += ["", f"### {system}", ""]
        if handling is None:
            lines.append("No `handling` block for this system.")
            continue
        rows = []
        for block_id, record in _handling_blocks(handling):
            nonzero = [
                _counter_text(name, value)
                for name, value in record["counts"].items()
                if value
            ]
            if nonzero:
                denominators = "; ".join(
                    f"{name} {value}"
                    for name, value in record["denominators"].items()
                )
                rows.append(
                    f"| `{_cell(block_id)}` | {'; '.join(nonzero)} "
                    f"| {denominators} |"
                )
        if rows:
            lines += [
                "| Block | Nonzero counters | Denominators of the block |",
                "|---|---|---|",
                *rows,
            ]
        else:
            lines.append("No counter of any block is nonzero.")
        counts = [
            (path, value)
            for path, value in handling["result_counts"].items()
            if value
        ]
        lines.append("")
        if counts:
            lines += ["| Result count | Value |", "|---|---|"]
            for path, value in counts:
                sentinel = (
                    " (sentinel)" if path in SENTINEL_RESULT_PATHS else ""
                )
                lines.append(f"| `{_cell(path)}`{sentinel} | {value} |")
        else:
            lines.append("No result count is nonzero.")
    return lines


def _v7_rows(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the two V7 rows of the validation table.

    V7 checks the estimate ``delta`` of the noise level. The criterion is
    a ratio ``delta / (rho nu)`` in [0.9, 1.1] at each noise level ``rho``,
    and a slope of ``ln delta`` against ``ln rho`` in [0.9, 1.1].

    The efficiency cell shows the minimum to the maximum over ``rho`` of
    the median ratio. Its flag is PASS only if each level passes. The slope
    cell shows the median slope. A system without a V7 result shows "n/a",
    with no flag. At the smoke preset the row names have
    ``V7_SMOKE_LABEL``, because V7 is only a plumbing check there. It is
    judged at pilot size. The numbers and flags are the same at each preset.
    """
    label = V7_SMOKE_LABEL if config.name == "smoke" else ""
    eff_cells, slope_cells = [], []
    for s in systems:
        v7 = results["systems"][s].get("V7")
        if v7 is None:
            eff_cells.append("n/a")
            slope_cells.append("n/a")
            continue
        values = list(v7["efficiency_median_by_noise"].values())
        ok = all(v7["efficiency_pass_by_noise"].values())
        low, high = _fmt(float(np.min(values)), 3), _fmt(
            float(np.max(values)), 3
        )
        eff_cells.append(f"{low}–{high}" + (" PASS" if ok else " FAIL"))
        slope_cells.append(
            _fmt(v7["median_slope"], 3)
            + (" PASS" if v7["slope_pass"] else " FAIL")
        )
    return [
        f"| V7 median δ/(ρν), every ρ{label} | [0.9, 1.1] | "
        + " | ".join(eff_cells)
        + " |",
        f"| V7 median slope of ln δ on ln ρ{label} | [0.9, 1.1] | "
        + " | ".join(slope_cells)
        + " |",
    ]


# Published largest Lyapunov exponents of each system: (exponent per
# natural time unit, relative tolerance of the comparison (dimensionless),
# source). The tolerances come from tests/unit/test_data.py, and are not
# tuned. The Chua parameters of the study have no confirmed published
# value. This is a known limitation. See DEC-0010 (Chua reference) in
# docs/agent/records/decisions.md.
LYAPUNOV_REFERENCES: dict[str, list[tuple[float, float, str]]] = {
    "lorenz63": [
        (
            0.90563,
            0.01,
            "Sprott, sprott.physics.wisc.edu/chaos/lespec.htm (confirmed)",
        )
    ],
    "rossler": [
        (
            0.0714,
            0.03,
            "Sprott as cited by Bogdanov and Bogdanova, arXiv:1412.2242 "
            "(secondary)",
        ),
        (
            0.07062,
            0.03,
            "Bogdanov and Bogdanova, arXiv:1412.2242, own estimate "
            "0.07062 ± 0.00066 (primary)",
        ),
    ],
    "chua": [],
    # Extension systems: see DEC-0037 (extension program) and the
    # specification note of 2026-10-20, sections 1.1 and 7 R11. The value
    # for rossler_hyper is the largest exponent of the standard method in
    # Ramasubramanian and Sriram, arXiv:chao-dyn/9909029, Table 1. Their
    # other method gives 0.1128, and the value of the code is 0.1% away.
    # Thus the 3% tolerance of the secondary Rossler source is generous.
    "rossler_hyper": [
        (
            0.1121,
            0.03,
            "Ramasubramanian and Sriram, arXiv:chao-dyn/9909029, Table 1, "
            "standard method (primary)",
        )
    ],
    "lorenz63_r166": [],
    "rossler_z": [],
    # The next three systems have no confirmed published value. The
    # Lyapunov fields of the Dysts package are not references (researcher
    # notes 2026-10-20). lorenz96_4 is Lorenz-96 at N = 4, F = 20. The
    # published Lorenz-96 spectra are for other N and F, not this system.
    "hindmarsh_rose": [],
    "hyper_jha": [],
    "lorenz96_4": [],
    "lorenz84": [],
    "thomas": [],
}
# Reference for a different Chua parameter set (alpha 9, beta 100/7,
# m0 -8/7, m1 -5/7): (exponent per natural time unit, relative tolerance,
# source). The memo gives 0.23 per circuit time. The division by 0.7
# converts it, because tau = 0.7 t (derived). The tolerance is 10%.
LYAPUNOV_MEMO = (
    0.23 / 0.7,
    0.10,
    "Matsumoto, Chua and Komuro, UCB/ERL M84/73 (1984), "
    "μ1 = 0.23 per circuit time ÷ 0.7 (derived); Martins (2016) states 0.33",
)
# Test that compares the code with LYAPUNOV_MEMO.
LYAPUNOV_MEMO_TEST = (
    "tests/unit/test_data.py::"
    "test_lyapunov_cached_matches_published_reference[chua_memo]"
)


def _lyapunov_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the table that compares the λ_max of the code with references.

    λ_max is the largest Lyapunov exponent: the rate at which nearby states
    move apart. It sets the time unit of the study (one Lyapunov time), so
    a wrong value would give a wrong label to each horizon.

    The value of the code comes from ``systems.<s>.context.lambda_max``.
    The references and tolerances are ``LYAPUNOV_REFERENCES`` and
    ``LYAPUNOV_MEMO``. A system without that value shows "n/a", not a
    skip. The comparison is only a report. It is not part of the
    validation gate or of a verdict.

    Raises
    ------
    KeyError
        If a system has no entry in ``LYAPUNOV_REFERENCES``.
    """
    lines = [
        "| System | Code λ_max | Published | Source | Relative difference "
        "| Result |",
        "|---|---|---|---|---|---|",
    ]
    for s in systems:
        found = results["systems"][s].get("context", {}).get("lambda_max")
        code = "n/a" if found is None else _fmt(found, 6)
        # A system without an entry raises KeyError.
        references = LYAPUNOV_REFERENCES[s]
        if s in EXTENSION_SYSTEMS and not references:
            # DEC-0010 (Chua reference) does not cover the extension systems.
            other = (
                "; published Lorenz-96 spectra are for other N and F, not "
                "this system (N = 4, F = 20)"
                if s == "lorenz96_4"
                else ""
            )
            lines.append(
                f"| {s} | {code} | none | no confirmed published value | "
                "n/a | not validated: no confirmed published value at these "
                f"parameters (extension system, WU-0021{other}) |"
            )
            continue
        if not references:
            lines.append(
                f"| {s} | {code} | none | no confirmed published value | "
                "n/a | not validated: no published reference at these "
                "parameters (known limitation, NVVUQ.13, DEC-0010) |"
            )
        for value, tolerance, source in references:
            if found is None:
                gap, verdict = "n/a", "n/a: no λ_max in the results"
            else:
                relative = found / value - 1.0
                gap = f"{100 * relative:+.2f}%"
                if abs(relative) <= tolerance:
                    verdict = f"PASS: within {100 * tolerance:g}%"
                else:
                    verdict = (
                        f"FAIL: outside {100 * tolerance:g}%; step size "
                        "suspected (LPC.NV.1), reported, not tuned"
                    )
            lines.append(
                f"| {s} | {code} | {_fmt(value, 4)} | {source} | {gap} "
                f"| {verdict} |"
            )
    value, tolerance, source = LYAPUNOV_MEMO
    lines.append(
        "| chua, memo parameter set (α=9, β=100/7, m0=−8/7, m1=−5/7) | "
        f"not computed in this run | {_fmt(value, 4)} | {source} | n/a | "
        f"within {100 * tolerance:g}% is asserted by "
        f"`{LYAPUNOV_MEMO_TEST}`; a different parameter set from the "
        "study's: validates the routine and the field form, not the "
        "study's Chua parameters |"
    )
    lines += [
        "",
        "Every quantity is defined for the fixed-step RK4 flow map at the "
        "configured observation interval, not for the continuous ODE "
        "(LPC.NV.1). λ_max is estimated on that map by Benettin's method "
        "and compared in natural time units with published values for the "
        "continuous systems.",
        "",
        "Chua at the study's own parameters (α=15.6, β=28, m0=−1.143, "
        "m1=−0.714) has no confirmed published value (known limitation, "
        "NVVUQ.13, DEC-0010): its λ_max is reported but not validated.",
        "",
        "Validation against a real-world referent does not apply: the "
        "three systems are mathematical models (NVVUQ.13).",
        "",
        "This comparison is report-only: it does not enter the validation "
        "gate or any verdict.",
    ]
    return lines


def _p2c_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the table that checks the bound of Theorem P2(c).

    Theorem P2(c), proposal_and_methods_v3.md, says that each state on the
    same draws satisfies N² ≤ A ≤ B. The note under the table defines N, A
    and B. The table counts the states where the code breaks this bound.
    It has one row for each system, from ``systems.<s>.verification.P2c``.
    A system without the block shows "n/a", not a skip. The check is only
    a report. It has no verdict, and it is not part of the validation gate
    or of a verdict. A violation shows as a defect, never as a flag on the
    results.
    """
    lines = [
        "| System | States | Violations | Chain violations (N≤A, A≤B, "
        "P2(a), triangle, consistency) | Switching states | States with "
        "B = 0 | N/√B (median, p90, max) | Same draws as N |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in systems:
        block = results["systems"][s].get("verification", {}).get("P2c")
        if block is None:
            lines.append(f"| {s} | n/a: no P2(c) result | | | | | | |")
            continue
        chain = block["n_chain_violations"]
        spread = block["tightness"]["N_over_sqrt_B"]
        if spread["median"] is None:
            tight = "n/a"
        else:
            tight = (
                f"{_fmt(spread['median'], 3)}, {_fmt(spread['p90'], 3)}, "
                f"{_fmt(spread['max'], 3)}"
            )
        found = block["n_violations"]
        same = block["same_draws_identical"]
        if same is None:
            same_text = "not compared"
        else:
            same_text = "yes" if same else "**NO: DEFECT**"
        lines.append(
            f"| {s} | {block['n_states']} | "
            + (f"{found}" if not found else f"**{found}: DEFECT**")
            + f" | {chain['N_le_A']}, {chain['A_le_B']}, {chain['p2a']}, "
            f"{chain['triangle']}, {chain['consistency']} | "
            f"{block['n_switching_states']} | "
            f"{block['n_zero_bound_states']} | {tight} | {same_text} |"
        )
    lines += [
        "",
        "Verification check (NVVUQ.14, v3 Theorem P2(c)); not a hypothesis "
        "test; no verdict; not in the validation gate. At the core cell "
        "(k = 1) and on the same oracle draws as N, every state must "
        "satisfy N² ≤ A ≤ B, where A = mean ‖Y_r − X₁‖² / (ρ²D) is the "
        "spread of the retrieved analogs Y_r about the clean-query analog "
        "X₁ and B = 4 mean (r₁ + ‖η_r‖)² 1{‖η_r‖ ≥ Δ/2} / (ρ²D) is the "
        "bound, both over the M draws, in the units of N². This holds "
        "exactly, so a violation is a code defect, not sampling noise; the "
        "slack is the round-off bound of the check (κ = 1e-13, τ_N), not a "
        "tolerance fitted to results. N/√B near 0 means the bound is loose "
        "for that state.",
    ]
    return lines


def _p1d_prime_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the table that checks the exact gain bound P1(d').

    A system without the block shows "n/a", not a skip. The check has no
    verdict. A violation shows as a defect.
    """
    lines = [
        "| System | Checked states | Violations | Screened out (envelope "
        "censored, censored at twice the error, C < 0) | Gain in steps "
        "(median, max) | Bound in steps (median, max) |",
        "|---|---|---|---|---|---|",
    ]
    for s in systems:
        block = results["systems"][s].get("verification", {}).get("P1d_prime")
        if block is None:
            lines.append(f"| {s} | n/a: no P1(d') result | | | | |")
            continue
        found = block["n_violations"]
        out = block["n_screened_out"]
        gain, bound = block["gain_steps"], block["bound_steps"]
        lines.append(
            f"| {s} | {block['n_checked']} of {block['n_total_states']} | "
            + (f"{found}" if not found else f"**{found}: DEFECT**")
            + f" | {out['censored_envelope']}, "
            f"{out['censored_at_twice_the_error']}, "
            f"{out['negative_raw_cross']} | "
            f"{_fmt(gain['median'], 4)}, {_fmt(gain['max'], 4)} | "
            f"{_fmt(bound['median'], 4)}, {_fmt(bound['max'], 4)} |"
        )
    lines += [
        "",
        "Verification check, not a hypothesis test, with no verdict. The "
        "envelope is the smaller of the two expected squared errors. If "
        "C = E[e_C e_P] is not negative at the step where the envelope "
        "reaches twice the tolerated squared error, the oracle blend loses "
        "accuracy no later than that step. This holds exactly, so a "
        "violation is a code defect.",
    ]
    return lines


# The kinds of a cell's ``lm`` block, in report order (the keys of
# ``handling.KINDS``).
LM_KINDS: tuple[str, ...] = ("oracle", "eval", "check")


def _lm_lines(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the table of Levenberg-Marquardt (LM) diagnostics.

    PLP estimates its start state with the LM method, an iterative
    least-squares fit. The table shows how these fits ended. It has one
    row for each system, cell and kind with at least one estimate, from
    ``systems.<s>.handling.cells.<id>.lm``. ``c`` is the final cost, the
    squared misfit ``||X_t - G'(u_hat)||^2`` of the fit, in normalized
    observation units. The table prints it next to ``c / rho^2``.

    The table is only a report. No verdict reads it, and it is not part of
    the validation gate. The fraction of estimates with ``c / rho^2`` above
    the chi-square 0.999 quantile is a diagnostic with no role in a
    decision. See DEC-0025 D3 (chi-square fraction) in
    docs/agent/records/decisions.md. Results from before the block existed
    (handling schema ``/1``, or none) get one line, never an exception.
    """

    def ratio(value: float | None, noise: float) -> str:
        """Return ``value / noise**2`` as text, or "n/a" for None."""
        return _fmt(None if value is None else value / noise**2)

    rows = []
    for system in systems:
        handling = results["systems"][system].get("handling")
        cells = {} if handling is None else handling.get("cells", {})
        for cell_id, record in cells.items():
            block = record.get("lm")
            if block is None:
                continue
            for kind in LM_KINDS:
                part = block["by_kind"][kind]
                if not part["n_estimates"]:
                    continue
                rho = part["noise"]
                rows.append(
                    f"| {system} | `{_cell(cell_id)}` | {kind} | "
                    f"{part['n_estimates']} | {part['gof_dof']} | "
                    f"{_fmt(part['median_residual'])} | "
                    f"{_fmt(part['p95_residual'])} | "
                    f"{ratio(part['median_residual'], rho)} | "
                    f"{ratio(part['p95_residual'], rho)} | "
                    f"{_fmt(part['median_iterations'])} | "
                    f"{_fmt(part['fraction_no_decrease'])} | "
                    f"{_fmt(part['fraction_late_progress'])} | "
                    f"{_fmt(part['fraction_above_chi2'])} | "
                    f"{part['nonfinite_residuals']} |"
                )
    if not rows:
        return [
            "No Levenberg-Marquardt estimates in these results (no cell "
            "has an `lm` block with n > 0: written before WU-0005.4, or "
            "built by hand)."
        ]
    steps = config.estimator_refine_steps
    return [
        "| System | Cell | Kind | n | dof (D − m) | median c | p95 c | "
        "median c/ρ² | p95 c/ρ² | "
        f"median accepted steps (of {steps}) | fraction no decrease | "
        "fraction late progress | "
        "fraction c/ρ² > χ²(dof) 0.999 quantile | non-finite residuals |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "Verification of the estimator's iterative stage (NVVUQ.10); not a "
        "hypothesis test; no verdict; not in the validation gate. The "
        f"stopping criterion is a fixed {steps} Levenberg–Marquardt "
        "iterations with no tolerance stop. c is the final cost "
        "‖X_t − G′(û)‖², the sum of D squared terms in the units of σ_x "
        "(the noise standard deviation is ρ). The first-order reference "
        "for an estimate that converged in the correct basin is c/ρ² ~ "
        "χ²(dof) with dof = D − m delay coordinates beyond the state (4 at "
        "D = 7: median 3.36, p95 9.49). 'Accepted steps' counts every "
        "iteration whose candidate cost was strictly lower, round-off "
        "accepts after convergence included, so it is an upper bound on "
        "the productive steps and not the number of iterations to "
        "convergence. A fraction with no decrease above 0 indicates a "
        "failure (non-finite cost, corrupted Jacobian, or a stationary "
        "start), not slow convergence. 'Late progress' is the fraction of "
        "estimates with an accepted step in the last 3 iterations that "
        "lowered the cost by more than 1e-6 relative (or left an infinite "
        "cost): a screen for an estimate still moving at the budget. The "
        "fraction with c/ρ² above the 0.999 quantile of χ²(dof) (18.47 for "
        "dof 4) is 0.001 under the reference (a converged estimate in the "
        "correct basin with an exact model); it also counts wrong-basin "
        "estimates, estimates still unconverged at the budget, and model "
        "error (a misspecified model gives a non-central χ²: in a probe at "
        "5% misspecification 100% exceeded at ρ = 0.01 and 23% at "
        "ρ = 0.05). Infinite residuals count in this fraction and also in "
        "the non-finite residuals column, so the two overlap. It is "
        "printed as a diagnostic, with no gate or verdict role. Neither "
        "column estimates the iterative error of any reported quantity "
        "(NVVUQ.9).",
    ]


# The *clip* caps each forecast error at 10 sigma_x. The clip column of the
# verdict table shows how much each verdict would move with a cap of
# 20 sigma_x.
# Clip text of a verdict that no clipped entry at the reference horizon
# H_ref feeds.
CLIP_NONE = "—"
# Mark of a verdict that is sensitive to the clip.
CLIP_MARK = "CLIP-SENSITIVE"


def _invariance_text(label: str) -> str:
    """Return "invariant" for the label "exact", else the label itself."""
    return "invariant" if label == "exact" else label


def _parts_text(entry: dict) -> str:
    """Return the ``clip`` text of one criterion from its parts.

    A *part* is one decided piece of a criterion (see
    ``clip_sensitivity.part_state``). A part *fires* if it is sensitive to
    the clip. Δ is the change of the estimate, and hw the half-width of
    its interval. The text lists each fired part with its ratio and its
    verdict at 20 sigma_x. Otherwise the text is ``—`` if no computed part
    has a clipped input, or ``ok (|Δ|/hw = x)`` with the largest ratio. The
    text lists each part that was not computed, with its reason, and never
    reads such a part as ok.
    """
    fired, other, ratios, not_done = [], [], [], []
    for name, part in entry["parts"].items():
        state = part_state(part)
        ratio = part["ratio"]
        label = "|Δ|max/hw" if "delta_bound" in part else "|Δ|/hw"
        if state == "fired":
            what = part.get("verdict_2L") or part["reason"] or "bound"
            fired.append(
                f"{name} ({label} = {_fmt(ratio, 2)}; at 20 σ_x: {what})"
            )
        elif state == "not_computed":
            not_done.append(f"{name}: {part['reason']}")
        else:
            other.append(state)
            if ratio is not None:
                ratios.append(ratio)
    text = []
    if fired:
        text.append(f"**{CLIP_MARK}** " + "; ".join(fired))
    elif entry["flag"]:
        # An event of the whole criterion: the parts of H2a(ii) change at
        # 20 sigma_x.
        text.append(
            f"**{CLIP_MARK}** (the parts change at 20 σ_x: "
            f"{entry.get('parts_2L')})"
        )
    if not fired and other:
        if all(s == "none" for s in other):
            text.append(CLIP_NONE)
        else:
            largest = _fmt(max(ratios), 2) if ratios else "n/a"
            text.append(f"ok (|Δ|/hw = {largest})")
    if not_done:
        text.append("not computed (" + "; ".join(not_done) + ")")
    return "; ".join(text) if text else CLIP_NONE


def _clip_text(block: dict | None, key: str) -> str:
    """Return the ``clip`` text of table row ``key`` for one system.

    ``block`` is the ``clip_sensitivity`` block of the system, or None.
    """
    if block is None:
        return "n/a"
    if block["status"] != "computed":
        return f"not computed ({block['reason']})"
    if key in ("Q-N", "H3b"):
        n = block["affected_states"][key]
        if n == 0:
            return CLIP_NONE
        return f"{n} states with a clipped H_ref draw (count only)"
    if key in ("H1c", "H3a"):
        # For H3a, the label is the cause text: source, total and H_ref
        # count.
        return _invariance_text(block["invariance"][key])
    entry = block["by_hypothesis"].get(key)
    if entry is None:
        return "n/a"
    text = _parts_text(entry)
    if key == "H2a":
        inv = _invariance_text(block["invariance"]["H2a_i"])
        return f"(i) {inv}; (ii) {text}"
    return text


def clip_cells(results: dict, systems: list[str], key: str) -> str:
    """Return the ``clip`` cell of table row ``key``.

    The cell holds the text of each system, with the pipes escaped.
    """
    text = "; ".join(
        f"{s}: "
        f"{_clip_text(results['systems'][s].get('clip_sensitivity'), key)}"
        for s in systems
    )
    return text.replace("|", "\\|")


def clip_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the note about the ``clip`` column under the verdict table.

    The result is ``[]`` if no system has a ``clip_sensitivity`` block
    (older results). Otherwise one line tells what the column is, and that
    it is only a report: a fired flag marks nothing provisional. Then each
    system gets a line for a block that was not computed, and a line for
    the clipped inputs that stay fixed. The regime tree, A3 and
    Kaplan-Meier inputs are not computed again. The last line of a system
    is for an H3a invariance that is not guaranteed.
    """
    blocks = {s: results["systems"][s].get("clip_sensitivity") for s in systems}
    if not any(blocks.values()):
        return []
    lines = [
        "",
        "Clip sensitivity (the `clip` column; WU-0002.11e, DEC-0017 Q6): "
        "each verdict is recomputed with every clipped PLP error at H_ref "
        "moved from 10 σ_x to 20 σ_x (the same states, draws, proxies, A3 "
        "network, regime tree and bootstrap resamples). "
        f"`{CLIP_MARK}` means 10 |Δ| exceeds the half-width of the "
        "verdict's own interval, or the verdict at 20 σ_x differs (Δ is "
        "the change of the estimate); `—` means no clipped H_ref entry "
        "feeds the verdict; a quantity that cannot be computed says so. It "
        "is reported next to the verdicts and changes none of them; it "
        "marks no result provisional (the clip is part of the estimand, v3 "
        "§4).",
    ]
    for s, block in blocks.items():
        if block is None:
            lines += [
                "",
                f"{s}: no `clip_sensitivity` block "
                "(results written before WU-0002.11e).",
            ]
            continue
        if block["status"] != "computed":
            lines += [
                "",
                f"{s}: clip sensitivity not computed: {block['reason']}.",
            ]
            continue
        if block["held_fixed_entries"]:
            lines += [
                "",
                f"{s}: tree, A3 and KM inputs contain "
                f"{block['held_fixed_entries']} clipped entries; not "
                "recomputed.",
            ]
        if block["invariance"]["H3a"].startswith(INVARIANCE_NOT_GUARANTEED):
            lines += ["", f"{s}: H3a invariance {block['invariance']['H3a']}."]
    return lines


# First and last sentences of the exposure note of the H3a section. See
# DEF-0018 (H3a log-rank p-values for tiny regimes) in
# docs/agent/records/defects.md.
_H3A_EXPOSURE_HEAD = (
    "Exposure (DEF-0018; owner ruling B6b: keep as is, report the counts, "
    "state the exposure as a limitation): the H3a log-rank test sets no "
    "minimum number of states or events per regime (DEC-0011 O1; only the "
    "full sample needs 50 states), so a regime with few events can give an "
    "extreme log-rank p-value, for example one event among 99 censored "
    "states. "
)
_H3A_EXPOSURE_TAIL = (
    "This is a stated limitation of the H3a verdict; the verdict rule is "
    "unchanged."
)
# Exposure note of the H3a section. A test checks the exact text.
# H3A_EXPOSURE_NO_COUNTS replaces it if no listed system has the counts,
# because then the report has no counts to read next to the p-values.
H3A_EXPOSURE = (
    _H3A_EXPOSURE_HEAD
    + "Read each p-value of the pair table beside the events and censored "
    "counts of its two regimes. " + _H3A_EXPOSURE_TAIL
)
H3A_EXPOSURE_NO_COUNTS = (
    _H3A_EXPOSURE_HEAD
    + "The events and censored counts are not recorded in this results "
    "file, so the exposure cannot be read from it. " + _H3A_EXPOSURE_TAIL
)


def h3a_regime_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the ``H3a: events/censored per regime`` section, or ``[]``.

    H3a, "regimes separate forecast horizons" (v3 section 2), splits the
    states into regimes. It compares their survival curves with log-rank
    tests. A *censored* state is a state whose forecast is still accurate
    at the cutoff. A regime with few events can give an extreme p-value,
    so the section shows the counts next to each p-value.

    The section has two tables and the exposure note (``H3A_EXPOSURE``).
    The first table has one row for each (system, regime), with the regime
    index of ``H3a.pairs``. A row gives the states, events and censored
    states of the first evaluation draw, from ``n_per_regime``,
    ``n_events_per_regime`` and ``n_censored_per_regime``. The second table
    has one row for each tested pair, in test order. A row gives the events
    and censored states of its two regimes, next to its raw and
    Holm-adjusted p-values (``logrank_p_raw`` and ``logrank_p_holm`` as
    stored). It reads "not computed" where the raw p-value is None. The
    function computes nothing again.

    A system whose H3a block has neither new list (older results) gets a
    line that says so, never a silent gap. The section only reads stored
    numbers, and changes no verdict.

    Parameters
    ----------
    results : dict
        Study results.
    systems : list[str]
        The systems to show.

    Returns
    -------
    list[str]
        Markdown lines, from the ``##`` heading to the exposure note, with
        no blank line before or after. ``[]`` if no listed system has an
        H3a result.

    Raises
    ------
    ValueError
        If only one of the two new lists is present (a corrupt block, not
        an older file). Also if the lists differ in length, or if events
        plus censored states differ from the states of a regime. Also if
        the pair lists differ in length, or name a regime with no count.
    """
    shown = [s for s in systems if "H3a" in results["systems"][s]]
    if not shown:
        return []
    rows: list[str] = []
    pair_rows: list[str] = []
    missing: list[str] = []
    for s in shown:
        block = results["systems"][s]["H3a"]
        has = (
            "n_events_per_regime" in block,
            "n_censored_per_regime" in block,
        )
        if has == (False, False):
            missing.append(s)
            continue
        if has != (True, True):
            raise ValueError(
                f"{s}: H3a block has only one of n_events_per_regime and "
                "n_censored_per_regime (a corrupt block, not an older "
                "results file)"
            )
        states = block["n_per_regime"]
        events = block["n_events_per_regime"]
        censored = block["n_censored_per_regime"]
        if not len(states) == len(events) == len(censored) or any(
            e + c != n for n, e, c in zip(states, events, censored)
        ):
            raise ValueError(
                f"{s}: H3a counts are inconsistent: n_per_regime {states}, "
                f"n_events_per_regime {events}, "
                f"n_censored_per_regime {censored}"
            )
        rows += [
            f"| {s} | {k} | {n} | {e} | {c} |"
            for k, (n, e, c) in enumerate(zip(states, events, censored))
        ]
        pairs = block["pairs"]
        raw, holm = block["logrank_p_raw"], block["logrank_p_holm"]
        if not len(pairs) == len(raw) == len(holm) or any(
            not 0 <= k < len(states) for pair in pairs for k in pair
        ):
            raise ValueError(
                f"{s}: H3a pairs are inconsistent: pairs {pairs}, "
                f"logrank_p_raw {raw}, logrank_p_holm {holm}"
            )
        for (a, b), p_raw, p_holm in zip(pairs, raw, holm):
            raw_text = "not computed" if p_raw is None else _fmt(p_raw, 3)
            pair_rows.append(
                f"| {s} | {a}, {b} | {events[a]}/{censored[a]} | "
                f"{events[b]}/{censored[b]} | {raw_text} | "
                f"{_fmt(p_holm, 3)} |"
            )
    # A blank line comes before each paragraph.
    blocks: list[list[str]] = []
    if rows:
        blocks.append(
            [
                "| System | Regime | States | Events | Censored |",
                "|---|---|---|---|---|",
                *rows,
            ]
        )
        blocks.append(
            [
                "Tested pairs, in test order (regime indices as above; "
                "events/censored of each regime of the pair):",
                "",
                "| System | Pair (a, b) | Events/censored a | "
                "Events/censored b | Raw p | Holm p |",
                "|---|---|---|---|---|---|",
                *pair_rows,
            ]
        )
    blocks += [
        [
            f"{s}: events/censored per regime not recorded "
            "(results written before WU-0004d)."
        ]
        for s in missing
    ]
    lines = ["## H3a: events/censored per regime (DEF-0018)"]
    exposure = H3A_EXPOSURE if rows else H3A_EXPOSURE_NO_COUNTS
    for paragraph in [*blocks, [exposure]]:
        lines += ["", *paragraph]
    return lines


def _verdict_rows(
    results: dict, systems: list[str], with_clip: bool
) -> list[str]:
    """Return the rows of the verdict table, one for each hypothesis row.

    A row without a result shows "n/a: no result". It is never dropped.
    """
    rows = []
    ver = results["verdicts"]
    for row in HYPOTHESIS_TABLE:
        if row.key not in ver:
            cells = ["n/a: no result" for _ in systems]
            rows.append(
                f"| {row.v3_id} | {_hypothesis_text(row, computed=False)} | "
                + " | ".join(cells)
                + " | no result |"
                + (" n/a |" if with_clip else "")
            )
            continue
        cells = []
        for s in systems:
            numbers = _key_number(row.key, results["systems"][s])
            if row.role == "estimate":
                cells.append(f"{ver[row.key]['by_system'][s]}: {numbers}")
            elif row.role == "reported":  # no bar, so no flag
                cells.append(numbers)
            else:
                flag = FLAGS[ver[row.key]["by_system"][s]]
                cells.append(f"{flag}: {numbers}")
        missing = ver[row.key].get("missing_systems")
        overall = ver[row.key]["verdict"] + (
            f" (missing: {', '.join(missing)})" if missing else ""
        )
        rows.append(
            f"| {row.v3_id} | {HYPOTHESES[row.key]} | "
            + " | ".join(cells)
            + f" | {overall} |"
            + (
                f" {clip_cells(results, systems, row.key)} |"
                if with_clip
                else ""
            )
        )
    return rows


def _allocation_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the tables of the allocation rules, one for each system.

    An *allocation rule* (A0 to A5, A*) sets the weight w on CP for a
    forecast. Each table shows the mean squared error (MSE) of each rule at
    each horizon, its regret, and its survival summaries. Then it shows how
    much of the oracle gain the deployable rules recover. *Oracle* values
    use the true state. *Deployable* values use only the observations.
    """
    lines = ["", "## Allocation rules at the core cell (test split)", ""]
    for s in systems:
        sc = results["systems"][s]["scores"]
        horizons = list(next(iter(sc.values()))["mse"])
        lines += [
            f"### {s}",
            "",
            "| Rule | "
            + " | ".join(f"MSE {h}" for h in horizons)
            + " | regret H_ref | agreement | KM median (LT) | RMST (LT) |",
            "|---|" + "---|" * (len(horizons) + 4),
        ]
        for rule, v in sc.items():
            lines.append(
                f"| {rule} {RULE_LABELS[rule]} | "
                + " | ".join(_fmt(x, 3) for x in v["mse"].values())
                + f" | {_fmt(v['regret'][horizons[2]], 3)} | "
                f"{_fmt(v['agreement_href'], 3)} | "
                f"{_fmt(v['km_median_lyapunov'], 3)} | "
                f"{_fmt(v['rmst_lyapunov'], 3)} |"
            )
        rec = results["systems"][s]["oracle_recovery"]
        lines += [
            "",
            f"Oracle recovery: A4 recovers {_fmt(100 * rec['A4_vs_A4o'], 3)}% "
            "of the oracle-seed closed form's gain over A2; A5 recovers "
            f"{_fmt(100 * rec['A5_vs_Astar'], 3)}% of A*'s.",
            "",
        ]
    return lines


def _validation_lines(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the table of the validation gate (checks V1 to V7).

    The gate checks that the building blocks of the code (Jacobians,
    estimator, integrator, Kaplan-Meier estimate) agree with theory. A
    hypothesis result is trusted only after this check. A gate FAIL marks
    the results of that system provisional.
    """
    lines = [
        "## Validation gate",
        "",
        "| Check | Criterion | " + " | ".join(systems) + " |",
        "|---|---|" + "---|" * len(systems),
    ]
    for key, (label, criterion, ok) in VALIDATION_CRITERIA.items():
        cells = []
        for s in systems:
            val = results["systems"][s]["validation"]
            if key == "convergence":
                used = str(config.n_oracle_draws)
                value = val["convergence"][used]["median_half_width"]
            else:
                value = val[key]
            flag = "" if ok is None else (" PASS" if ok(value) else " FAIL")
            cells.append(_fmt(value, 3) + flag)
        lines.append(f"| {label} | {criterion} | " + " | ".join(cells) + " |")
    return lines + _v7_rows(results, systems, config)


def _robustness_lines(results: dict) -> list[str]:
    """Return the robustness tables at the core cell, one for each system.

    Each row repeats the main numbers for one variant of the setup. Thus a
    reader can see if a conclusion depends on one design choice.
    """
    lines = ["", "## Robustness (core cell)", ""]
    for s, variants in results["robustness"].items():
        lines += [
            f"### {s}",
            "",
            "| Variant | H2a range | H2a partial r (w*=0) | "
            "H2a partial r (interior) | A4 vs A2 | A4/A3 | A5 regret | "
            "H1b CP | H1b PLP |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for label, v in variants.items():
            if "error" in v:
                lines.append(f"| {label} | error: {v['error']} | | | | | | | |")
            elif "H2a_partial_corr_zero_fin" in v:
                lines.append(
                    f"| {label} | | "
                    f"{_fmt(v['H2a_partial_corr_zero_fin'], 2)} | "
                    f"{_fmt(v['H2a_partial_corr_interior_fin'], 2)} | | | | | "
                    f"corr(fin, lin) {_fmt(v['corr_fin_vs_linear'], 2)} |"
                )
            else:
                lines.append(
                    f"| {label} | {_fmt(v['H2a_median_range'], 3)} | "
                    f"{_fmt(v['H2a_partial_corr_zero'], 2)} | "
                    f"{_fmt(v['H2a_partial_corr_interior'], 2)} | "
                    f"{_fmt(100 * v['A4_vs_A2_relative'], 3)}% | "
                    f"{_fmt(v['A4_over_A3'], 3)} | "
                    f"{_fmt(100 * v['A5_regret_ratio'], 3)}% | "
                    f"{_fmt(v['H1b']['CP']['slope'], 3)} | "
                    f"{_fmt(v['H1b']['PLP']['slope'], 3)} |"
                )
    return lines


ABLATION_COEFFICIENTS: dict[str, str] = {
    "a": "a",
    "b": "b",
    "a_prime": "a′",
    "b_prime": "b′",
}
"""Report names of the A4 coefficients (keys of ``ablation.COEFFICIENTS``)."""
ABLATION_TARGETS: dict[str, str] = {
    "logit_w_interior": "logit w* (interior)",
    "w_zero_indicator": "1{w* = 0}",
    "log_horizon": "log horizon",
}
"""Report names of the three Q-N targets."""


def _yes(flag: bool) -> str:
    """Return "yes" or "NO". The capitals make a failed self-check stand out."""
    return "yes" if flag else "NO"


CENSORED_LABEL_SHARE = 0.25
"""Censored fraction above which a horizon row is "censoring-affected" (1).

See M-5 (horizon target censored at 8 LT) in
docs/archive/notes/2026-10-25-preregistration-math-points.md.
"""


def _censoring_text(entry: dict) -> str:
    """Return the censored count of a horizon entry, with its label.

    The text is empty for an entry with no ``n_censored`` (the weight
    targets). Above 25% censored test states, the text adds the label
    "censoring-affected". The label is only a report, and the reading does
    not change.
    """
    if "n_censored" not in entry:
        return ""
    label = (
        ", censoring-affected"
        if entry["n_censored"] > CENSORED_LABEL_SHARE * entry["n_test"]
        else ""
    )
    return (
        f" ({entry['n_censored']} censored, {entry['n_uncensored']} "
        f"uncensored{label})"
    )


def _ratio_cell(row: dict) -> str:
    """Return the text ``r [lo, hi] reading`` of a ratio row of an ablation."""
    reason = f" ({row['reason']})" if row.get("reason") else ""
    return (
        f"{_fmt(row['mse_ratio'], 4)} {_interval(row['ci'], 4)} "
        f"{row['reading']}{reason}"
    )


def _estimate_cell(row: dict, key: str) -> str:
    """Return ``value [lo, hi] reading`` of a leave-one-out or Shapley row."""
    reason = f" ({row['reason']})" if row.get("reason") else ""
    return (
        f"{_fmt(row[key], 3)} {_interval(row['ci'], 3)} "
        f"{row['reading']}{reason}"
    )


def ablation_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the section "Ablations (estimates, no verdict)".

    The section is empty if no system has an ``ablation`` block (older
    results), so their report does not change. It has three tables: the
    variants of the A4 coefficients, the leave-one-out (b1) and Shapley
    (b2) rows of the profile conditions, and A5 without each condition.
    """
    with_block = [s for s in systems if "ablation" in results["systems"][s]]
    if not with_block:
        return []
    blocks = {s: results["systems"][s]["ablation"] for s in with_block}
    first = blocks[with_block[0]]
    lines = [
        "",
        "## Ablations (estimates, no verdict)",
        "",
        "Estimate rows of the follow-on pre-registration draft (sections 6 "
        "and 7), at the core cell (ρ = "
        f"{100 * first['cell']['noise']:g}%, n_lib = "
        f"{first['cell']['library_size']}, H_ref = "
        f"{first['cell']['reference_horizon']} steps). No row is passed or "
        "failed. MSE ratios are read by the table of M-2 (WU-0041b: margin "
        "1.05, closed; \"substantial\" needs a lower bound above 1.05); ΔR² "
        "and Shapley shares by the Q-N table of v3 section 7.",
    ]
    return [
        *lines,
        *_coefficient_lines(blocks),
        *_condition_lines(blocks),
        *_regime_ablation_lines(blocks),
    ]


def _coefficient_lines(blocks: dict[str, dict]) -> list[str]:
    """Return table (a): the A4 coefficient variants, per system."""
    first = next(iter(blocks.values()))
    lines = [
        "",
        "### A4 coefficients: r = MSE(variant) / MSE(A4), paired block "
        f"bootstrap, level {level_text(first['A4_coefficients']['level'])}",
        "",
        "| System | Coefficient | Fitted | max abs Δw (zero) | "
        "zero: r [CI] reading | refit: r [CI] reading | refit partner | "
        "floored entries (zero, refit) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in blocks:
        a4 = blocks[s]["A4_coefficients"]
        for key, label in ABLATION_COEFFICIENTS.items():
            fit = a4["coefficients"][key]
            zero = a4["variants"]["zero"][key]
            refit = a4["variants"]["refit"][key]
            partner = ABLATION_COEFFICIENTS[refit["partner"]]
            lines.append(
                f"| {s} | {label} | {_fmt(fit['value'], 4)} | "
                f"{_fmt(fit['max_abs_weight_change'], 2)} | "
                f"{_ratio_cell(zero)} | "
                f"{_ratio_cell(refit)} | {partner} = "
                f"{_fmt(refit['partner_value'], 4)} | "
                f"{zero['n_floored']['entries']}, "
                f"{refit['n_floored']['entries']} |"
            )
    reproduced = ", ".join(
        f"{s} {_yes(blocks[s]['A4_coefficients']['full']['reproduces_A4'])}"
        for s in blocks
    )
    lines += [
        "",
        "max abs Δw: the largest change of a test weight when the "
        "coefficient is zeroed in the full A4. At most 1e-6, the coefficient "
        "is fitted at the boundary and both of its rows read \"not "
        "identifiable\" (M-2). A4 rescored with its fitted "
        f"coefficients reproduces the stored A4 bitwise: {reproduced}.",
    ]
    return lines


def _condition_lines(blocks: dict[str, dict]) -> list[str]:
    """Return tables (b1) and (b2): leave-one-out rows and Shapley shares."""
    lines: list[str] = []
    profile = next(iter(blocks.values()))["profile_conditions"]
    for title, rows, key in (
        ("(b1) leave-one-out ΔR²_X", "leave_one_out", "delta_r2"),
        ("(b2) Shapley share φ_X", "shapley", "share"),
    ):
        lines += [
            "",
            f"### Profile conditions {title}: Q-N procedure, level "
            f"{level_text(profile['level'])}",
            "",
            "| System | Profile | Target | R | O | I | N |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in blocks:
            block = blocks[s]["profile_conditions"]
            for kind in ("oracle", "deployable"):
                for target, label in ABLATION_TARGETS.items():
                    entry = block[kind][target][rows]
                    cells = " | ".join(
                        _estimate_cell(entry[x], key)
                        for x in ("R", "O", "I", "N")
                    )
                    label += _censoring_text(block[kind][target])
                    lines.append(f"| {s} | {kind} | {label} | {cells} |")
    gap = max(
        abs(t["shapley_sum"] - t["r2_full_minus_empty"])
        for s in blocks
        for kind in ("oracle", "deployable")
        for t in blocks[s]["profile_conditions"][kind].values()
    )
    lines += [
        "",
        "Shapley shares are over the 16 subsets, the empty one being the "
        "training-mean predictor; they sum to R²(F) − R²(∅) within "
        f"{_fmt(gap, 2)}. The drop-N leave-one-out row is Q-N. They describe "
        "predictive information under fitted models, not causes.",
    ]
    return lines


def _regime_ablation_lines(blocks: dict[str, dict]) -> list[str]:
    """Return table (b3): A5 without each condition."""
    first = next(iter(blocks.values()))
    a5_level = level_text(first["A5_without_condition"]["level"])
    lines = [
        "",
        "### A5 without X: r = MSE(A5 without X) / MSE(A5), paired block "
        f"bootstrap, level {a5_level}",
        "",
        "| System | X | r [CI] reading | K |",
        "|---|---|---|---|",
    ]
    for s in blocks:
        a5 = blocks[s]["A5_without_condition"]
        for x, row in a5["without"].items():
            lines.append(
                f"| {s} | {x} | {_ratio_cell(row)} | {row['chosen_K']} |"
            )
    reproduced = ", ".join(
        f"{s} "
        f"{_yes(blocks[s]['A5_without_condition']['full']['reproduces_A5'])}"
        for s in blocks
    )
    lines += [
        "",
        "A5 refitted on all four coordinates reproduces A5 bitwise: "
        f"{reproduced}.",
    ]
    return lines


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


def write_markdown(results: dict, config: StudyConfig, path: Path) -> None:
    """Write the results report ``RESULTS.md`` for a human reader.

    The sections are, in order: the provenance header, the verdict table
    with its clip column and interval labels, the quantities of interest,
    the allocation rules, the H3a counts and the validation gate. Then come
    the verification subsections, the uncertainty budget, the robustness
    tables, the ablations, the figure captions and the Handling section.
    An extension run also gets ``EXTENSION_NOTE`` and the text changes of
    ``extension_text``.

    Parameters
    ----------
    results : dict
        Study results.
    config : StudyConfig
        Configuration.
    path : Path
        Output file.
    """
    systems = [s for s in config.core_systems if s in results["systems"]]
    # The clip column appears only if a system has a clip_sensitivity
    # block.
    with_clip = any(
        "clip_sensitivity" in results["systems"][s] for s in systems
    )
    gate = {
        s: results["systems"][s]["validation"].get("gate", {}).get("gate_pass")
        for s in systems
    }
    gate_words = {
        True: "PASS",
        False: "FAIL (results provisional)",
        None: "n/a",
    }
    gate_text = ", ".join(
        f"{s} {gate_words[None if g is None else bool(g)]}"
        for s, g in gate.items()
    )
    gate_lines = ["", "Validation gate: " + gate_text]
    if config.name == "smoke":
        gate_lines += ["", SMOKE_GATE_NOTE]
    lines = [
        f"# Results — preset `{config.name}`",
        "",
        *header_lines(results.get("provenance")),
        "",
        INTRO,
        *extension_note_lines(results),
        "",
        "## Hypothesis verdicts",
        *gate_lines,
        "",
        "| ID | Hypothesis | "
        + " | ".join(systems)
        + " | Verdict |"
        + (" clip |" if with_clip else ""),
        "|---|---|"
        + "---|" * len(systems)
        + "---|"
        + ("---|" if with_clip else ""),
        *_verdict_rows(results, systems, with_clip),
        *clip_lines(results, systems),
        *interval_label_lines(results, systems, config),
        "",
        *qoi_declaration_lines(config),
        *_allocation_lines(results, systems),
    ]
    # The H3a section comes after the allocation rules. Thus the interval
    # label lines of the verdict table still come before the next heading.
    # tests/unit/test_budget.py checks this order.
    h3a_section = h3a_regime_lines(results, systems)
    lines += [*h3a_section, ""] if h3a_section else []
    lines += _validation_lines(results, systems, config)
    lines += [
        "",
        v4_label_line(config),
        "",
        "### Largest Lyapunov exponent against published values",
        "",
        *_lyapunov_lines(results, systems),
        "",
        "### Theorem P2(c) bound (verification check, not a hypothesis)",
        "",
        *_p2c_lines(results, systems),
        "",
        "### Theorem P1(d') bound (verification check, not a hypothesis)",
        "",
        *_p1d_prime_lines(results, systems),
        "",
        "### Levenberg–Marquardt diagnostics "
        "(verification, NVVUQ.10; not a hypothesis)",
        "",
        *_lm_lines(results, systems, config),
        "",
        *budget_lines(results, systems, config),
    ]
    if "robustness" in results:
        lines += _robustness_lines(results)
    lines += ablation_lines(results, systems)
    lines += [
        "",
        *figure_caption_lines(config),
        "",
        *handling_lines(results, systems),
    ]
    if extension_note_lines(results):
        lines = extension_text(lines, systems)
    path.write_text("\n".join(lines) + "\n")


def _style(ax: plt.Axes) -> None:
    """Give an axes the study style: a light grid, gray spines and ticks."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _new_figure(count: int) -> tuple[plt.Figure, list[plt.Axes]]:
    """Return a figure with ``count`` axes side by side, one for each system."""
    fig, axes = plt.subplots(
        1, count, figsize=(4.2 * count, 3.4), squeeze=False
    )
    return fig, list(axes[0])


def _save_figure(
    fig: plt.Figure, name: str, config: StudyConfig, out_dir: Path
) -> Path:
    """Caption, save and close a figure, and return the path of the file.

    The function first applies the tight layout. The resolution is 150 dpi.
    """
    fig.tight_layout()
    caption_figure(fig, name, config)
    path = out_dir / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _weight_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the median and quartiles of the oracle weight."""
    lt = config.steps_per_lyapunov
    prof = result["weight_profile"]
    h = np.array(prof["horizons"]) / lt
    ax.fill_between(
        h,
        prof["q25"],
        prof["q75"],
        color=SERIES[0],
        alpha=0.18,
        linewidth=0,
    )
    ax.plot(h, prof["median"], color=SERIES[0], linewidth=2)
    ax.axvline(1.0, color=INK_2, linewidth=1, linestyle=":")
    ax.set(
        xlabel="Horizon (Lyapunov times)",
        ylabel="Oracle weight on CP, w*",
        title=f"{system}: median and IQR of w*(s, H)",
        ylim=(0, 1),
    )


def _survival_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the Kaplan-Meier curves of the plotted rules."""
    lt = config.steps_per_lyapunov
    curves = result["km_curves"]
    for color, rule in zip(SERIES, PLOTTED_RULES):
        if rule in curves:
            ax.step(
                np.arange(1, len(curves[rule]) + 1) / lt,
                curves[rule],
                where="post",
                color=color,
                linewidth=1.6,
                label=rule,
            )
    ax.set(
        xlabel="Horizon (Lyapunov times)",
        ylabel="Pr(T > H)",
        title=f"{system}: realized horizons, theta={config.primary_threshold:g}",
    )
    ax.legend(frameon=False, fontsize=7, ncol=2, labelcolor=INK_2)


def _regret_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the regret against the number of regimes."""
    curve = result["regime_curve"]["regret_ratio_by_K"]
    ks = np.array(sorted(map(int, curve)))
    ax.semilogx(
        ks,
        [100 * curve[str(k)] for k in ks],
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=5,
    )
    ax.axhline(5.0, color=INK_2, linewidth=1, linestyle=":")
    ax.set_xticks(ks)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set(
        xlabel="Number of regimes K",
        ylabel="Regret (% of best-single MSE)",
        title=f"{system}: abstraction regret (dotted: 5% criterion)",
    )


def _library_panel(
    ax: plt.Axes, system: str, result: dict, config: StudyConfig
) -> None:
    """Draw the weight against the library size per noise level."""
    lib = result["H2b"]["library_curves"]
    for color, (rho, curve) in zip(SERIES, lib.items()):
        sizes = np.array([int(n) for n in curve])
        ax.semilogx(
            sizes,
            [v["median"] for v in curve.values()],
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            label=f"rho = {float(rho) * 100:g}% sigma_x",
        )
    ax.set(
        xlabel="Library size n_lib",
        ylabel="Median w*(H_ref)",
        ylim=(0, 1),
        title=f"{system}: weight vs library size",
    )
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_2)


_FIGURES: dict[str, Callable[..., None]] = {
    "separation_weight_vs_horizon.png": _weight_panel,
    "kaplan_meier_by_rule.png": _survival_panel,
    "regret_vs_regimes.png": _regret_panel,
    "knob_response_library.png": _library_panel,
}
"""The panel function of each standard figure, by file name."""


def make_figures(
    results: dict, config: StudyConfig, out_dir: Path
) -> list[Path]:
    """Write the four standard figures (PNG), one panel for each system.

    The figures show the oracle weight against the horizon, the
    Kaplan-Meier curves of each allocation rule, the regret against the
    number K of regimes, and the weight against the library size. Each PNG
    has its caption from ``budget.FIGURE_CAPTIONS``.

    Parameters
    ----------
    results : dict
        Study results.
    config : StudyConfig
        Configuration.
    out_dir : Path
        Directory of the figures.

    Returns
    -------
    list[Path]
        The files that the function wrote.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    systems = [s for s in config.core_systems if s in results["systems"]]
    written = []
    for name, draw_panel in _FIGURES.items():
        fig, axes = _new_figure(len(systems))
        for ax, system in zip(axes, systems):
            draw_panel(ax, system, results["systems"][system], config)
            _style(ax)
        written.append(_save_figure(fig, name, config, out_dir))
    return written


def save_json(obj: dict, path: Path) -> None:
    """Write ``obj`` as JSON, with NumPy values and non-finite floats converted.

    NumPy scalars, booleans and arrays become plain Python values. Each
    other unknown value becomes its string. NaN and infinity become the
    JSON extensions ``NaN`` and ``Infinity`` (``allow_nan`` is True). They
    are never dropped.
    """

    def default(value):
        """Return a form of ``value`` that the JSON encoder can write."""
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)

    path.write_text(json.dumps(obj, indent=2, default=default, allow_nan=True))
