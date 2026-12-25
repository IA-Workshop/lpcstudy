"""Sum the counts of a run, and write them to its log."""

from __future__ import annotations

import logging

from lpcstudy.cells.handling_blocks import robustness_handling
from lpcstudy.cells.study import Study
from lpcstudy.counts.counters import (
    ALL_COUNTERS,
    COUNTER_DENOMINATOR,
    HANDLING_SCHEMA,
)
from lpcstudy.run.result_counts import collect_result_counts

LOG = logging.getLogger("lpcstudy")


# Counters of the V3 block that cannot change V3, because V3 uses only CP.
_V3_INERT: frozenset[str] = frozenset(
    {
        "invariant_mean_replacements",
        "nu_replacements",
        "error_clips_plp",
        "error_clips_nonfinite",
        "error_clips_plp_href",
        "error_clips_nonfinite_href",
        "lm_nonfinite_cost",
        "lm_nonfinite_jacobian",
    }
)


def _log_block(system: str, block_id: str, part: dict) -> int:
    """Write a WARNING for each nonzero counter, and return the line count.

    ``part`` has the ``counts`` and the ``denominators`` of the block.
    """
    nonzero = {name: value for name, value in part["counts"].items() if value}
    for name, value in nonzero.items():
        inert = block_id.startswith("V3-") and name in _V3_INERT
        LOG.warning(
            "handling %s %s: %s = %d of %s%s",
            system,
            block_id,
            name,
            value,
            _denominator_text(name, part["denominators"]),
            " [inert: V3 uses CP only]" if inert else "",
        )
    return len(nonzero)


def _denominator_text(name: str, denominators: dict) -> str:
    """Return the number of units that a counter counts over, as text."""
    key = COUNTER_DENOMINATOR.get(name)
    if key is None:
        return "no denominator (total)"
    return f"{denominators.get(key)} {key}"


def _list_blocks(handling: dict) -> list[tuple[str, dict]]:
    """Return the id and the record of each block of a ``handling`` block.

    The blocks are each cell with its ``evaluation`` and ``fitting``
    sub-blocks, each oracle split, and the fit.
    """
    blocks = []
    for block_id, record in handling.get("cells", {}).items():
        blocks += [
            (block_id, record),
            (f"{block_id}/evaluation", record.get("evaluation")),
            (f"{block_id}/fitting", record.get("fitting")),
        ]
    for split, record in handling.get("oracles", {}).items():
        blocks.append((f"oracles/{split}", record))
    blocks.append(("fitting", handling.get("fitting")))
    return [(block_id, part) for block_id, part in blocks if part]


def log_handling(system: str, handling: dict) -> None:
    """Write the ``handling`` block of a system to the run log.

    A handled case is never silent. The log gets one WARNING line for each
    nonzero counter of each block, in the form ``handling <system>
    <block>: <counter> = <k> of <denominator>``, and one INFO summary line.
    A zero counter writes nothing. ``system`` is the name in the text.
    """
    blocks = _list_blocks(handling)
    lines = sum(_log_block(system, name, part) for name, part in blocks)
    LOG.info(
        "handling %s: %d nonzero counters in %d blocks",
        system,
        lines,
        len(blocks),
    )


def run_handling(study: Study, results: dict) -> dict:
    """Build the ``handling`` block of the run, after the robustness sweep.

    ``results`` holds the results so far. The keys of the block are:

    * ``schema``.
    * ``totals``: each counter, summed over the main systems.
    * ``by_system``: the totals of each system.
    * ``robustness``: for each system, ``cells``, ``oracles``,
      ``result_counts`` and ``totals``, apart from the main totals.
    * ``failed_variants``: the number of robustness variants that raised.
      Their result entries read ``{"error": ...}``.
    * ``skipped_variants``: the number of robustness variants that did not
      run, because their dimension is not above the state dimension.
    """
    by_system = {
        s: dict(r["handling"]["totals"]) for s, r in results["systems"].items()
    }
    variants = results.get("robustness", {})
    return {
        "schema": HANDLING_SCHEMA,
        "totals": {
            name: sum(t[name] for t in by_system.values())
            for name in ALL_COUNTERS
        },
        "by_system": by_system,
        "robustness": {
            system: _variant_handling(study, system, entries)
            for system, entries in variants.items()
        },
        "failed_variants": _count_failed(study, variants),
        "skipped_variants": _count_skipped(study),
    }


def _variant_handling(study: Study, system: str, variants: dict) -> dict:
    """Return and log the handling of the robustness variants of a system."""
    block = robustness_handling(study, system, collect_result_counts(variants))
    log_handling(f"{system} robustness", block)
    return block


def _count_failed(study: Study, robustness: dict) -> int:
    """Return and log the number of robustness variants that raised."""
    labels = study.handling.failed_variants
    failed = sum(map(len, labels.values()))
    n_variants = sum(
        key != "base" and not key.startswith("Lambda_fin")
        for variants in robustness.values()
        for key in variants
    )
    if failed:
        LOG.warning(
            "handling run: failed_variants = %d of %d variants (%s)",
            failed,
            n_variants,
            _labels_text(labels),
        )
    return failed


def _count_skipped(study: Study) -> int:
    """Return and log the number of robustness variants that did not run."""
    labels = study.handling.skipped_variants
    skipped = sum(map(len, labels.values()))
    if skipped:
        LOG.warning(
            "handling run: skipped_variants = %d (%s)",
            skipped,
            _labels_text(labels),
        )
    return skipped


def _labels_text(by_system: dict[str, list[str]]) -> str:
    """Return the variant labels of each system as one line of text."""
    return "; ".join(f"{s}: {', '.join(v)}" for s, v in by_system.items())
