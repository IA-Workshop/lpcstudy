"""Make the ``handling`` blocks of ``results.json``.

``system_handling`` gives the block of one system, and
``robustness_handling`` that of its robustness variants. Thus no special case
of the study is silent.
"""

from __future__ import annotations

import logging

from lpcstudy.cells.study import Study
from lpcstudy.counts.counters import HANDLING_SCHEMA
from lpcstudy.counts.fits import empty_fit_block, oracle_block, sum_totals

LOG = logging.getLogger("lpcstudy")


def system_handling(
    study: Study, system: str, result_counts: dict[str, int]
) -> dict:
    """Return the ``handling`` block of one system.

    ``result_counts`` is a copy of the counts that the hypothesis results
    already hold (``collect_result_counts``).

    ``totals`` has each counter of ``ALL_COUNTERS``: the sum over the cells,
    their evaluation blocks, the oracles and the fit. Only a system with more
    than one estimator start has the key ``lm_starts`` (``start_blocks``).
    """
    cells = dict(study.handling.records.get((system, "main"), {}))
    oracles = _oracle_blocks(study, system, main=True)
    fitting = study.handling.fits.get(system) or empty_fit_block()
    totals = sum_totals([*cells.values(), *oracles.values(), fitting])
    block = {
        "schema": HANDLING_SCHEMA,
        "cells": cells,
        "oracles": oracles,
        "fitting": fitting,
        "result_counts": dict(result_counts),
        "totals": totals,
    }
    starts = start_blocks(study, system, main=True)
    if starts:
        block["lm_starts"] = starts
    return block


def robustness_handling(
    study: Study, system: str, result_counts: dict[str, int]
) -> dict:
    """Return the handling block of the robustness variants of a system.

    Each variant cell holds its own ``evaluation`` and ``fitting``. This block
    is not part of the totals of the system. The other keys are those of
    ``system_handling``.
    """
    cells = dict(study.handling.records.get((system, "robustness"), {}))
    oracles = _oracle_blocks(study, system, main=False)
    block = {
        "cells": cells,
        "oracles": oracles,
        "result_counts": dict(result_counts),
        "totals": sum_totals([*cells.values(), *oracles.values()]),
    }
    starts = start_blocks(study, system, main=False)
    if starts:
        block["lm_starts"] = starts
    return block


def _oracle_blocks(study: Study, system: str, main: bool) -> dict[str, dict]:
    """Return the oracle counters of the cached state oracles of a system.

    ``main`` True selects the main embedding dimension. False selects
    each other dimension, with the key ``"<split>|D=<dim>"``.
    """
    out = {}
    for (name, embed_dim, _delay, split), oracles in study.oracle_cache.items():
        default = embed_dim == study.config.embedding_dim
        if name == system and default == main:
            key = split if main else f"{split}|D={embed_dim}"
            out[key] = oracle_block(oracles)
    return out


def start_blocks(study: Study, system: str, main: bool) -> dict[str, dict]:
    """Return the start-selection counts of the estimators of a system.

    An *estimator start* is one initial guess of the state fit. The result has
    one entry for each setup with more than one start: the setup key as text,
    and ``StateEstimator.start_record`` over all estimates of the run. The
    counts are only reported. No verdict reads them, and they are not in
    ``totals``.

    ``main`` True selects the setups of the main analysis: the main embedding
    dimension, exact parameters and one analog. False selects all others. A
    robustness variant never calls the estimator of a main setup, so each
    count is complete when the study writes its block.
    """
    out: dict[str, dict] = {}
    for key, setup in study.setup_cache.items():
        estimator = setup.estimator
        if key[0] != system or len(estimator.starts) < 2:
            continue
        _, dim, _, _, misspec, n_analogs = key
        base = (
            dim == study.config.embedding_dim
            and misspec == 0.0
            and n_analogs == 1
        )
        if base != main:
            continue
        out[str(key)] = estimator.start_record()
        LOG.info("lm starts %s %s: %s", system, key, out[str(key)])
    return out
