"""Sum the counts of a run, and write them to its log."""

from __future__ import annotations

import logging

import numpy as np

from lpcstudy.cells.handling_blocks import robustness_handling
from lpcstudy.cells.study import Study
from lpcstudy.counts.counters import (
    ALL_COUNTERS,
    COUNTER_DENOMINATOR,
    HANDLING_SCHEMA,
)

LOG = logging.getLogger("lpcstudy")


RESULT_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "degenerate_fits",
        "n_caught_exceptions",
        "n_covariance_warnings",
        "n_constant_states",
        "n_degenerate_pairs",
        "n_dropped_resamples",
        "n_empty_regimes",
        "n_excluded_nonfinite",
        "n_excluded_states",
        "n_exponent_at_bound",
        "n_failed_resamples",
        "n_floored",
        "n_floored_2L",
        "n_ineligible_states",
        "n_km_not_reached",
        "n_nonfinite",
        "n_screened_out",
        "n_zero_difference",
        "nan_resamples",
        "range_n_failed_resamples",
        "zero_variance_corr",
    }
)
"""Result keys that count excluded, failed, replaced, dropped or constant cases.

The walker :func:`collect_result_counts` copies each integer below such a
key into ``handling.result_counts``. The result key stays the reference.
Some keys need a note:

* ``n_zero_difference``: the states with a paired change of exactly 0. In
  H2e this follows from the zero-variance convention: a state with zero
  variance in both cells has a difference of 0.
* ``n_floored_2L``: the H1b floor under the clip perturbation.
* ``n_caught_exceptions``: the exceptions that the clip-sensitivity block
  catches and records.

The set leaves out ``n_states`` (a size) and ``n_noncontiguous_states`` (a
property of the H2a(i) statistic).
"""


UNCOUNTED_LEAF_KEYS: frozenset[str] = frozenset({"n_states"})
"""Integer leaves below a counted key that are sizes, not handled cases.

The walker skips them. For example,
``H2e.zero_variance_corr.<rho>.<n_lib>.n_states`` is a denominator, and it
is always nonzero.
"""


def collect_result_counts(result: object, path: str = "") -> dict[str, int]:
    """Copy the integer counts below each key of ``RESULT_COUNT_KEYS``.

    The walk reads the result and does not change it. It goes down through
    dicts and lists. Below a counted key, it records each ``int`` leaf that
    is not a ``bool`` under its path. The path joins the keys with ``/``,
    because keys such as ``0.01`` contain dots. The walk skips other leaves
    (floats, strings, None) and each leaf with a key in
    ``UNCOUNTED_LEAF_KEYS`` (``n_states``: a size).

    Parameters
    ----------
    result : object
        A nested result (dicts, lists, scalars).
    path : str, optional
        Path prefix (used by the recursion).

    Returns
    -------
    dict[str, int]
        Maps each path to its count.
    """
    out: dict[str, int] = {}

    def leaves(node: object, where: str) -> None:
        """Record each integer leaf below a counted key."""
        if isinstance(node, bool):
            return
        if isinstance(node, (int, np.integer)):
            out[where] = int(node)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key not in UNCOUNTED_LEAF_KEYS:
                    leaves(value, f"{where}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                leaves(value, f"{where}/{i}")

    def walk(node: object, where: str) -> None:
        """Find the counted keys and give their values to ``leaves``."""
        if isinstance(node, dict):
            for key, value in node.items():
                child = f"{where}/{key}" if where else str(key)
                if key in RESULT_COUNT_KEYS:
                    leaves(value, child)
                else:
                    walk(value, child)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{where}/{i}" if where else str(i))

    walk(result, path)
    return out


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


def _log_block(
    system: str, block_id: str, counts: dict, denominators: dict
) -> int:
    """Write a WARNING for each nonzero counter, and return the line count."""
    lines = 0
    for name, value in counts.items():
        if not value:
            continue
        key = COUNTER_DENOMINATOR.get(name)
        of = (
            f"{denominators.get(key)} {key}"
            if key
            else "no denominator (total)"
        )
        inert = (
            " [inert: V3 uses CP only]"
            if block_id.startswith("V3-") and name in _V3_INERT
            else ""
        )
        LOG.warning(
            "handling %s %s: %s = %d of %s%s",
            system,
            block_id,
            name,
            value,
            of,
            inert,
        )
        lines += 1
    return lines


def log_handling(system: str, handling: dict) -> None:
    """Write the ``handling`` block of a system to the run log.

    A handled case is never silent. The log gets one WARNING line for each
    nonzero counter of each block, in the form ``handling <system>
    <block>: <counter> = <k> of <denominator>``, and one INFO summary line.
    A zero counter writes nothing. The blocks are each cell, with its
    ``evaluation`` and ``fitting`` sub-blocks, each oracle split, and the
    fit.

    Parameters
    ----------
    system : str
        System name, for the text of the lines.
    handling : dict
        A ``handling`` block of a system or of its robustness variants.
    """
    lines = blocks = 0
    for block_id, record in handling.get("cells", {}).items():
        for suffix, part in (
            ("", record),
            ("/evaluation", record.get("evaluation")),
            ("/fitting", record.get("fitting")),
        ):
            if part:
                blocks += 1
                lines += _log_block(
                    system,
                    block_id + suffix,
                    part["counts"],
                    part["denominators"],
                )
    for split, record in handling.get("oracles", {}).items():
        blocks += 1
        lines += _log_block(
            system, f"oracles/{split}", record["counts"], record["denominators"]
        )
    if handling.get("fitting"):
        blocks += 1
        lines += _log_block(
            system,
            "fitting",
            handling["fitting"]["counts"],
            handling["fitting"]["denominators"],
        )
    LOG.info(
        "handling %s: %d nonzero counters in %d blocks", system, lines, blocks
    )


def run_handling(study: Study, results: dict) -> dict:
    """Build the ``handling`` block of the run, after the robustness sweep.

    Parameters
    ----------
    study : Study
        The study, with its robustness records and failed variants.
    results : dict
        The results so far: ``systems``, each with its ``handling``, and
        ``robustness`` if it ran.

    Returns
    -------
    dict
        The keys are:

        * ``schema``.
        * ``totals``: each counter, summed over the main systems.
        * ``by_system``: the totals of each system.
        * ``robustness``: for each system, ``cells``, ``oracles``,
          ``result_counts`` and ``totals``, apart from the main totals.
        * ``failed_variants``: the number of robustness variants that
          raised. Their result entries read ``{"error": ...}``.
        * ``skipped_variants``: the number of robustness variants that did
          not run, because the configured dimension is not above the state
          dimension. It is one ``int`` for all systems.
    """
    by_system = {
        s: dict(r["handling"]["totals"]) for s, r in results["systems"].items()
    }
    totals = {
        name: sum(t[name] for t in by_system.values()) for name in ALL_COUNTERS
    }
    robustness = {}
    n_variants = 0
    for system, variants in results.get("robustness", {}).items():
        robustness[system] = robustness_handling(
            study, system, collect_result_counts(variants)
        )
        log_handling(f"{system} robustness", robustness[system])
        n_variants += sum(
            1
            for k in variants
            if k != "base" and not k.startswith("Lambda_fin")
        )
    failed = sum(
        len(labels) for labels in study.handling.failed_variants.values()
    )
    if failed:
        LOG.warning(
            "handling run: failed_variants = %d of %d variants (%s)",
            failed,
            n_variants,
            "; ".join(
                f"{s}: {', '.join(v)}"
                for s, v in study.handling.failed_variants.items()
            ),
        )
    skipped = sum(
        len(labels) for labels in study.handling.skipped_variants.values()
    )
    if skipped:  # The results block also has this count.
        LOG.warning(
            "handling run: skipped_variants = %d (%s)",
            skipped,
            "; ".join(
                f"{s}: {', '.join(v)}"
                for s, v in study.handling.skipped_variants.items()
            ),
        )
    return {
        "schema": HANDLING_SCHEMA,
        "totals": totals,
        "by_system": by_system,
        "robustness": robustness,
        "failed_variants": failed,
        "skipped_variants": skipped,
    }
