"""Print the counts of the special cases and of the state fits."""

from __future__ import annotations

from lpcstudy.config import StudyConfig
from lpcstudy.report.formatting import format_number, table_cell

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
                    f"| `{table_cell(block_id)}` | {'; '.join(nonzero)} "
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
                lines.append(f"| `{table_cell(path)}`{sentinel} | {value} |")
        else:
            lines.append("No result count is nonzero.")
    return lines


# The kinds of a cell's ``lm`` block, in report order (the keys of
# ``counters.KINDS``).
LM_KINDS: tuple[str, ...] = ("oracle", "eval", "check")


def lm_lines(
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
        return format_number(None if value is None else value / noise**2)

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
                    f"| {system} | `{table_cell(cell_id)}` | {kind} | "
                    f"{part['n_estimates']} | {part['gof_dof']} | "
                    f"{format_number(part['median_residual'])} | "
                    f"{format_number(part['p95_residual'])} | "
                    f"{ratio(part['median_residual'], rho)} | "
                    f"{ratio(part['p95_residual'], rho)} | "
                    f"{format_number(part['median_iterations'])} | "
                    f"{format_number(part['fraction_no_decrease'])} | "
                    f"{format_number(part['fraction_late_progress'])} | "
                    f"{format_number(part['fraction_above_chi2'])} | "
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
