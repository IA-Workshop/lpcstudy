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


def _nonzero_counters(counts: dict[str, int]) -> list[str]:
    """Return the text of each counter that is not zero."""
    return [
        _counter_text(name, value) for name, value in counts.items() if value
    ]


def _run_lines(run: dict) -> list[str]:
    """Return the text about the whole run from ``results["handling"]``.

    It gives the run totals, and the robustness variants that raised an
    error or did not run.
    """
    totals = "; ".join(_nonzero_counters(run["totals"]))
    skipped = run.get(
        "skipped_variants",
        "not recorded in these results (written before WU-0004f)",
    )
    return [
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
        f"Run totals (main systems): {totals or 'no counter is nonzero'}.",
        "",
        "Robustness variants that raised (`failed_variants`): "
        f"{run['failed_variants']}.",
        f"Robustness variants not run (`skipped_variants`): {skipped}.",
    ]


def _block_lines(handling: dict) -> list[str]:
    """Return the table of the blocks of one system with a nonzero counter."""
    rows = []
    for block_id, record in _handling_blocks(handling):
        nonzero = _nonzero_counters(record["counts"])
        if nonzero:
            denominators = "; ".join(
                f"{name} {value}"
                for name, value in record["denominators"].items()
            )
            rows.append(
                f"| `{table_cell(block_id)}` | {'; '.join(nonzero)} "
                f"| {denominators} |"
            )
    if not rows:
        return ["No counter of any block is nonzero."]
    return [
        "| Block | Nonzero counters | Denominators of the block |",
        "|---|---|---|",
        *rows,
    ]


def _result_count_lines(counts: dict[str, int]) -> list[str]:
    """Return the table of the nonzero result counts of one system.

    The keys of ``counts`` are paths. A path in ``SENTINEL_RESULT_PATHS``
    gets the label "sentinel".
    """
    rows = []
    for path, value in counts.items():
        if value:
            sentinel = " (sentinel)" if path in SENTINEL_RESULT_PATHS else ""
            rows.append(f"| `{table_cell(path)}`{sentinel} | {value} |")
    if not rows:
        return ["No result count is nonzero."]
    return ["| Result count | Value |", "|---|---|", *rows]


def _system_lines(handling: dict | None) -> list[str]:
    """Return the text of one system from its ``handling`` block."""
    if handling is None:
        return ["No `handling` block for this system."]
    return [
        *_block_lines(handling),
        "",
        *_result_count_lines(handling["result_counts"]),
    ]


def handling_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the ``## Handling`` section of RESULTS.md.

    The study counts each clip, floor, replacement and fallback, and hides
    none. The section lists the counters that are not zero, so a reader
    sees at once where the code had to intervene. The full block, with the
    zeros, stays in ``results.json``.

    The section is only a report. It changes no verdict and marks no result
    provisional. Results from before the ``handling`` block existed get one
    line that says so, never an exception.
    """
    lines = ["## Handling (DEF-0001: nothing silent)", ""]
    run = results.get("handling")
    if run is None:
        return [
            *lines,
            "No `handling` block in these results "
            "(written before WU-0002.11).",
        ]
    lines += _run_lines(run)
    for system in systems:
        handling = results["systems"][system].get("handling")
        lines += ["", f"### {system}", "", *_system_lines(handling)]
    return lines


# The kinds of a cell's ``lm`` block, in report order (the keys of
# ``counters.KINDS``).
LM_KINDS: tuple[str, ...] = ("oracle", "eval", "check")


def _lm_cells(part: dict) -> list[str]:
    """Return the number cells of one kind of estimates in one cell.

    ``part`` is the entry of the kind in ``by_kind``. The scaled costs are
    ``c / rho^2``.
    """
    noise = part["noise"]

    def scaled(cost: float | None) -> str:
        """Return ``cost / noise**2`` as text, or "n/a" for None."""
        return format_number(None if cost is None else cost / noise**2)

    return [
        str(part["n_estimates"]),
        str(part["gof_dof"]),
        format_number(part["median_residual"]),
        format_number(part["p95_residual"]),
        scaled(part["median_residual"]),
        scaled(part["p95_residual"]),
        format_number(part["median_iterations"]),
        format_number(part["fraction_no_decrease"]),
        format_number(part["fraction_late_progress"]),
        format_number(part["fraction_above_chi2"]),
        str(part["nonfinite_residuals"]),
    ]


def _lm_rows(system: str, handling: dict | None) -> list[str]:
    """Return the rows of one system: one for each cell and kind in use."""
    rows = []
    for cell_id, record in (handling or {}).get("cells", {}).items():
        block = record.get("lm")
        if block is None:
            continue
        for kind in LM_KINDS:
            part = block["by_kind"][kind]
            if part["n_estimates"]:
                cells = " | ".join(_lm_cells(part))
                rows.append(
                    f"| {system} | `{table_cell(cell_id)}` | {kind} | {cells} |"
                )
    return rows


def _lm_note(steps: int) -> str:
    """Return the note that explains each column of the LM table.

    ``steps`` is the fixed number of iterations of the fit.
    """
    return (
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
        "(NVVUQ.9)."
    )


def lm_lines(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the table of Levenberg-Marquardt (LM) diagnostics.

    PLP estimates its start state with the LM method, an iterative
    least-squares fit. The table shows how these fits ended. ``c`` is the
    final cost, the squared misfit ``||X_t - G'(u_hat)||^2`` of the fit, in
    normalized observation units.

    The table is only a report. No verdict reads it, and it is not part of
    the validation gate. The fraction of estimates with ``c / rho^2`` above
    the chi-square 0.999 quantile has no role in a decision. See DEC-0025
    D3 (chi-square fraction) in docs/agent/records/decisions.md. Results
    from before the block existed get one line, never an exception.
    """
    rows = []
    for system in systems:
        rows += _lm_rows(system, results["systems"][system].get("handling"))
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
        _lm_note(steps),
    ]
