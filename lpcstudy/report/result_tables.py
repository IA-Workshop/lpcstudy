"""Print the tables of the regimes, the rules and the robustness runs."""

from __future__ import annotations

from lpcstudy.report.rule_labels import RULE_LABELS
from lpcstudy.report.formatting import format_number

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


def _has_counts(system: str, block: dict) -> bool:
    """Return True if an H3a block has the events and censored counts.

    Raises
    ------
    ValueError
        If only one of the two lists is present: a corrupt block, not an
        older file.
    """
    present = [
        name in block
        for name in ("n_events_per_regime", "n_censored_per_regime")
    ]
    if any(present) and not all(present):
        raise ValueError(
            f"{system}: H3a block has only one of n_events_per_regime and "
            "n_censored_per_regime (a corrupt block, not an older "
            "results file)"
        )
    return all(present)


def _regime_rows(system: str, block: dict) -> list[str]:
    """Return one row for each regime: states, events, censored states.

    Raises
    ------
    ValueError
        If the lists differ in length, or if events plus censored states
        differ from the states of a regime.
    """
    states = block["n_per_regime"]
    events = block["n_events_per_regime"]
    censored = block["n_censored_per_regime"]
    if not len(states) == len(events) == len(censored) or any(
        e + c != n for n, e, c in zip(states, events, censored)
    ):
        raise ValueError(
            f"{system}: H3a counts are inconsistent: n_per_regime {states}, "
            f"n_events_per_regime {events}, "
            f"n_censored_per_regime {censored}"
        )
    return [
        f"| {system} | {k} | {n} | {e} | {c} |"
        for k, (n, e, c) in enumerate(zip(states, events, censored))
    ]


def _pair_rows(system: str, block: dict) -> list[str]:
    """Return one row for each tested pair of regimes, in test order.

    A row gives the events and censored states of both regimes, next to the
    stored raw and Holm-adjusted p-values.

    Raises
    ------
    ValueError
        If the pair lists differ in length, or name a regime with no count.
    """
    pairs = block["pairs"]
    raw, holm = block["logrank_p_raw"], block["logrank_p_holm"]
    n_regimes = len(block["n_per_regime"])
    if not len(pairs) == len(raw) == len(holm) or any(
        not 0 <= k < n_regimes for pair in pairs for k in pair
    ):
        raise ValueError(
            f"{system}: H3a pairs are inconsistent: pairs {pairs}, "
            f"logrank_p_raw {raw}, logrank_p_holm {holm}"
        )
    counts = [
        f"{events}/{censored}"
        for events, censored in zip(
            block["n_events_per_regime"], block["n_censored_per_regime"]
        )
    ]
    rows = []
    for (a, b), p_raw, p_holm in zip(pairs, raw, holm):
        raw_text = "not computed" if p_raw is None else format_number(p_raw, 3)
        rows.append(
            f"| {system} | {a}, {b} | {counts[a]} | {counts[b]} | "
            f"{raw_text} | {format_number(p_holm, 3)} |"
        )
    return rows


def _count_tables(blocks: dict[str, dict]) -> list[str]:
    """Return the regime table and the pair table of the listed systems.

    ``blocks`` gives the H3a block of each system that has the counts.
    """
    regimes, pairs = [], []
    for system, block in blocks.items():
        regimes += _regime_rows(system, block)
        pairs += _pair_rows(system, block)
    if not regimes:
        return []
    return [
        "",
        "| System | Regime | States | Events | Censored |",
        "|---|---|---|---|---|",
        *regimes,
        "",
        "Tested pairs, in test order (regime indices as above; "
        "events/censored of each regime of the pair):",
        "",
        "| System | Pair (a, b) | Events/censored a | "
        "Events/censored b | Raw p | Holm p |",
        "|---|---|---|---|---|---|",
        *pairs,
    ]


def h3a_regime_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the ``H3a: events/censored per regime`` section, or ``[]``.

    H3a, "regimes separate forecast horizons" (v3 section 2), splits the
    states into regimes. It compares their survival curves with log-rank
    tests. A *censored* state is a state whose forecast is still accurate
    at the cutoff. A regime with few events can give an extreme p-value,
    so the section shows the counts next to each p-value.

    The section only reads stored numbers of the first evaluation draw, and
    changes no verdict. A system without the counts (older results) gets a
    line that says so, never a silent gap. The section has no blank line
    before or after it. It is ``[]`` if no system has an H3a result.
    """
    blocks = {
        s: results["systems"][s]["H3a"]
        for s in systems
        if "H3a" in results["systems"][s]
    }
    if not blocks:
        return []
    counted = {s: block for s, block in blocks.items() if _has_counts(s, block)}
    tables = _count_tables(counted)
    lines = ["## H3a: events/censored per regime (DEF-0018)", *tables]
    for s in blocks:
        if s not in counted:
            lines += [
                "",
                f"{s}: events/censored per regime not recorded "
                "(results written before WU-0004d).",
            ]
    return [*lines, "", H3A_EXPOSURE if tables else H3A_EXPOSURE_NO_COUNTS]


def allocation_lines(results: dict, systems: list[str]) -> list[str]:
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
                + " | ".join(format_number(x, 3) for x in v["mse"].values())
                + f" | {format_number(v['regret'][horizons[2]], 3)} | "
                f"{format_number(v['agreement_href'], 3)} | "
                f"{format_number(v['km_median_lyapunov'], 3)} | "
                f"{format_number(v['rmst_lyapunov'], 3)} |"
            )
        rec = results["systems"][s]["oracle_recovery"]
        lines += [
            "",
            f"Oracle recovery: A4 recovers {format_number(100 * rec['A4_vs_A4o'], 3)}% "
            "of the oracle-seed closed form's gain over A2; A5 recovers "
            f"{format_number(100 * rec['A5_vs_Astar'], 3)}% of A*'s.",
            "",
        ]
    return lines


def robustness_lines(results: dict) -> list[str]:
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
                    f"{format_number(v['H2a_partial_corr_zero_fin'], 2)} | "
                    f"{format_number(v['H2a_partial_corr_interior_fin'], 2)} | | | | | "
                    f"corr(fin, lin) {format_number(v['corr_fin_vs_linear'], 2)} |"
                )
            else:
                lines.append(
                    f"| {label} | {format_number(v['H2a_median_range'], 3)} | "
                    f"{format_number(v['H2a_partial_corr_zero'], 2)} | "
                    f"{format_number(v['H2a_partial_corr_interior'], 2)} | "
                    f"{format_number(100 * v['A4_vs_A2_relative'], 3)}% | "
                    f"{format_number(v['A4_over_A3'], 3)} | "
                    f"{format_number(100 * v['A5_regret_ratio'], 3)}% | "
                    f"{format_number(v['H1b']['CP']['slope'], 3)} | "
                    f"{format_number(v['H1b']['PLP']['slope'], 3)} |"
                )
    return lines
