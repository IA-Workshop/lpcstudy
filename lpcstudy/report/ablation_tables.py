"""Print what each condition and each coefficient adds."""

from __future__ import annotations

from lpcstudy.report.formatting import format_interval, format_number, yes_or_no
from lpcstudy.report.interval_labels import level_text

ABLATION_COEFFICIENTS: dict[str, str] = {
    "a": "a",
    "b": "b",
    "a_prime": "a′",
    "b_prime": "b′",
}
"""Report names of the A4 coefficients (keys of ``coefficients.COEFFICIENTS``)."""
ABLATION_TARGETS: dict[str, str] = {
    "logit_w_interior": "logit w* (interior)",
    "w_zero_indicator": "1{w* = 0}",
    "log_horizon": "log horizon",
}
"""Report names of the three Q-N targets."""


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
        f"{format_number(row['mse_ratio'], 4)} {format_interval(row['ci'], 4)} "
        f"{row['reading']}{reason}"
    )


def _estimate_cell(row: dict, key: str) -> str:
    """Return ``value [lo, hi] reading`` of a leave-one-out or Shapley row."""
    reason = f" ({row['reason']})" if row.get("reason") else ""
    return (
        f"{format_number(row[key], 3)} {format_interval(row['ci'], 3)} "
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
        '1.05, closed; "substantial" needs a lower bound above 1.05); ΔR² '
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
                f"| {s} | {label} | {format_number(fit['value'], 4)} | "
                f"{format_number(fit['max_abs_weight_change'], 2)} | "
                f"{_ratio_cell(zero)} | "
                f"{_ratio_cell(refit)} | {partner} = "
                f"{format_number(refit['partner_value'], 4)} | "
                f"{zero['n_floored']['entries']}, "
                f"{refit['n_floored']['entries']} |"
            )
    reproduced = ", ".join(
        f"{s} {yes_or_no(blocks[s]['A4_coefficients']['full']['reproduces_A4'])}"
        for s in blocks
    )
    lines += [
        "",
        "max abs Δw: the largest change of a test weight when the "
        "coefficient is zeroed in the full A4. At most 1e-6, the coefficient "
        'is fitted at the boundary and both of its rows read "not '
        'identifiable" (M-2). A4 rescored with its fitted '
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
        f"{format_number(gap, 2)}. The drop-N leave-one-out row is Q-N. They describe "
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
        f"{yes_or_no(blocks[s]['A5_without_condition']['full']['reproduces_A5'])}"
        for s in blocks
    )
    lines += [
        "",
        "A5 refitted on all four coordinates reproduces A5 bitwise: "
        f"{reproduced}.",
    ]
    return lines
