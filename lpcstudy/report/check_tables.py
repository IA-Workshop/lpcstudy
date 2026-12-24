"""Print the tables of the validation checks."""

from __future__ import annotations

import numpy as np

from lpcstudy.config import StudyConfig
from lpcstudy.report.extension import EXTENSION_SYSTEMS
from lpcstudy.report.formatting import format_number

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
# Suffix of the names of the two V7 rows at the smoke preset.
V7_SMOKE_LABEL = (
    " (smoke: plumbing-size numbers, judged at pilot size; DEC-0015)"
)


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
        low, high = format_number(float(np.min(values)), 3), format_number(
            float(np.max(values)), 3
        )
        eff_cells.append(f"{low}–{high}" + (" PASS" if ok else " FAIL"))
        slope_cells.append(
            format_number(v7["median_slope"], 3)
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
# source). The tolerances come from tests/unit/lpcstudy/test_data.py, and are not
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
    "tests/unit/lpcstudy/test_data.py::"
    "test_lyapunov_cached_matches_published_reference[chua_memo]"
)


def _missing_reference_row(system: str, code: str) -> str:
    """Return the row of a system with no confirmed published exponent."""
    if system in EXTENSION_SYSTEMS:
        # DEC-0010 (Chua reference) does not cover the extension systems.
        other = (
            "; published Lorenz-96 spectra are for other N and F, not "
            "this system (N = 4, F = 20)"
            if system == "lorenz96_4"
            else ""
        )
        reason = (
            "no confirmed published value at these parameters "
            f"(extension system, WU-0021{other})"
        )
    else:
        reason = (
            "no published reference at these parameters (known limitation, "
            "NVVUQ.13, DEC-0010)"
        )
    return (
        f"| {system} | {code} | none | no confirmed published value | "
        f"n/a | not validated: {reason} |"
    )


def _exponent_comparison(
    found: float | None, value: float, tolerance: float
) -> tuple[str, str]:
    """Return the relative difference and the result, as two cell texts.

    ``found`` is the exponent of the code and ``value`` the published one,
    in the same units. ``tolerance`` is relative (dimensionless).
    """
    if found is None:
        return "n/a", "n/a: no λ_max in the results"
    relative = found / value - 1.0
    if abs(relative) <= tolerance:
        verdict = f"PASS: within {100 * tolerance:g}%"
    else:
        verdict = (
            f"FAIL: outside {100 * tolerance:g}%; step size "
            "suspected (LPC.NV.1), reported, not tuned"
        )
    return f"{100 * relative:+.2f}%", verdict


def _lyapunov_rows(system: str, found: float | None) -> list[str]:
    """Return one row for each published exponent of a system."""
    code = "n/a" if found is None else format_number(found, 6)
    # A system without an entry raises KeyError.
    references = LYAPUNOV_REFERENCES[system]
    if not references:
        return [_missing_reference_row(system, code)]
    rows = []
    for value, tolerance, source in references:
        gap, verdict = _exponent_comparison(found, value, tolerance)
        rows.append(
            f"| {system} | {code} | {format_number(value, 4)} | {source} "
            f"| {gap} | {verdict} |"
        )
    return rows


def _lyapunov_memo_row() -> str:
    """Return the row of the memo reference, for other Chua parameters."""
    value, tolerance, source = LYAPUNOV_MEMO
    return (
        "| chua, memo parameter set (α=9, β=100/7, m0=−8/7, m1=−5/7) | "
        f"not computed in this run | {format_number(value, 4)} | {source} | n/a | "
        f"within {100 * tolerance:g}% is asserted by "
        f"`{LYAPUNOV_MEMO_TEST}`; a different parameter set from the "
        "study's: validates the routine and the field form, not the "
        "study's Chua parameters |"
    )


# Notes under the Lyapunov table: what is compared, and the limits.
LYAPUNOV_NOTES = (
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
)


def lyapunov_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the table that compares the λ_max of the code with references.

    λ_max is the largest Lyapunov exponent: the rate at which nearby states
    move apart. It sets the time unit of the study (one Lyapunov time), so
    a wrong value would give a wrong label to each horizon.

    The value of the code comes from ``systems.<s>.context.lambda_max``. A
    system without that value shows "n/a", not a skip. The comparison is
    only a report. It is not part of the validation gate or of a verdict.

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
        lines += _lyapunov_rows(s, found)
    return [*lines, _lyapunov_memo_row(), "", *LYAPUNOV_NOTES]


def _violation_text(count: int) -> str:
    """Return the number of violations, marked as a defect if not zero."""
    return f"**{count}: DEFECT**" if count else f"{count}"


def _same_draws_text(same: bool | None) -> str:
    """Return the text for "the check used the same draws as N"."""
    if same is None:
        return "not compared"
    return "yes" if same else "**NO: DEFECT**"


def _p2c_row(system: str, block: dict | None) -> str:
    """Return the row of one system from its ``verification.P2c`` block."""
    if block is None:
        return f"| {system} | n/a: no P2(c) result | | | | | | |"
    chain = block["n_chain_violations"]
    spread = block["tightness"]["N_over_sqrt_B"]
    if spread["median"] is None:
        tight = "n/a"
    else:
        tight = ", ".join(
            format_number(spread[name], 3) for name in ("median", "p90", "max")
        )
    return (
        f"| {system} | {block['n_states']} | "
        f"{_violation_text(block['n_violations'])} | "
        f"{chain['N_le_A']}, {chain['A_le_B']}, {chain['p2a']}, "
        f"{chain['triangle']}, {chain['consistency']} | "
        f"{block['n_switching_states']} | "
        f"{block['n_zero_bound_states']} | {tight} | "
        f"{_same_draws_text(block['same_draws_identical'])} |"
    )


# Note under the P2(c) table. It defines N, A and B.
P2C_NOTE = (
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
    "for that state."
)


def p2c_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the table that checks the bound of Theorem P2(c).

    Theorem P2(c), proposal_and_methods_v3.md, says that each state on the
    same draws satisfies N² ≤ A ≤ B. ``P2C_NOTE`` defines N, A and B. The
    table counts the states where the code breaks this bound. It has one
    row for each system, from ``systems.<s>.verification.P2c``. A system
    without the block shows "n/a", not a skip.

    The check is only a report. It has no verdict, and it is not part of
    the validation gate or of a verdict. A violation shows as a defect,
    never as a flag on the results.
    """
    rows = [
        _p2c_row(s, results["systems"][s].get("verification", {}).get("P2c"))
        for s in systems
    ]
    return [
        "| System | States | Violations | Chain violations (N≤A, A≤B, "
        "P2(a), triangle, consistency) | Switching states | States with "
        "B = 0 | N/√B (median, p90, max) | Same draws as N |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        P2C_NOTE,
    ]


def p1d_prime_lines(results: dict, systems: list[str]) -> list[str]:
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
            f"{_violation_text(found)} | {out['censored_envelope']}, "
            f"{out['censored_at_twice_the_error']}, "
            f"{out['negative_raw_cross']} | "
            f"{format_number(gain['median'], 4)}, {format_number(gain['max'], 4)} | "
            f"{format_number(bound['median'], 4)}, {format_number(bound['max'], 4)} |"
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


def validation_lines(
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
            cells.append(format_number(value, 3) + flag)
        lines.append(f"| {label} | {criterion} | " + " | ".join(cells) + " |")
    return lines + _v7_rows(results, systems, config)
