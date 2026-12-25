"""Keep the counts of clips, replacements and fallbacks of the cells.

A *handling record* holds the counts of one cell or of one validation check.
``handling_blocks`` puts the records in ``results.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lpcstudy.counts.cells import cell_id
from lpcstudy.counts.fits import evaluation_block, fit_block
from lpcstudy.records import Cell, FittedRules


@dataclass
class HandlingLog:
    """Hold the handling records of a run, and add to them."""

    records: dict[tuple[str, str], dict[str, dict]] = field(
        default_factory=dict
    )
    """Records by block id, for each system and scope.

    The scope is ``"main"`` or ``"robustness"``."""

    fits: dict[str, dict] = field(default_factory=dict)
    """Counters of the fit of the main cell of each system."""

    failed_variants: dict[str, list[str]] = field(default_factory=dict)
    """Labels of the robustness variants that raised, for each system."""

    skipped_variants: dict[str, list[str]] = field(default_factory=dict)
    """Labels of the robustness variants that did not run."""

    def record_cell(
        self, system: str, label: str, block_id: str, record: dict
    ) -> None:
        """Store the handling record of a cell or of a validation check.

        ``label`` is the variant label: ``"base"`` goes to the handling of the
        system, and any other to its robustness handling. ``block_id`` is a
        cell id (``cell_id``) or the id of a check: ``V3-cp-horizon`` or
        ``V4-convergence``. ``record`` comes from ``cell_handling`` or
        ``check_record``. A second record with the same id replaces the first.
        """
        scope = "main" if label == "base" else "robustness"
        self.records.setdefault((system, scope), {})[block_id] = record

    def record_rules(self, system: str, cell: Cell, rules: FittedRules) -> None:
        """Store the evaluation block and the fit counters of fitted rules.

        Some counters use the fitted proxies, which exist only after
        ``fit_rules``. Thus this method adds them to the record of ``cell``,
        the core cell of the fit. The fit of the main system goes to ``fits``,
        and that of a robustness variant to the record of its cell.

        Raises
        ------
        ValueError
            If ``run_cell`` did not record the cell, or the rules have no
            counters.
        """
        if not rules.handled:
            raise ValueError(
                "record_rules needs rules from fit_rules "
                "(they carry the counters)"
            )
        scope = "main" if cell.label == "base" else "robustness"
        block_id = cell_id(
            cell.label,
            cell.noise,
            cell.library_size,
            "construction" in cell.splits,
        )
        record = self.records.get((system, scope), {}).get(block_id)
        if record is None:
            raise ValueError(
                f"cell {block_id!r} of {system} has no handling record; "
                "it must come from Study.run_cell"
            )
        record["evaluation"] = evaluation_block(cell, rules)
        fit = fit_block(rules, len(cell.horizons))
        if scope == "main":
            self.fits[system] = fit
        else:
            record["fitting"] = fit

    def record_skipped_variant(self, system: str, label: str) -> None:
        """Count a robustness variant that the study did not run.

        ``totals.run_handling`` writes the count of
        ``skipped_variants`` to the results and to the run log.
        """
        self.skipped_variants.setdefault(system, []).append(label)

    def record_failed_variant(self, system: str, label: str) -> None:
        """Count a robustness variant that raised an error.

        The result of the variant keeps its error message.
        """
        self.failed_variants.setdefault(system, []).append(label)
