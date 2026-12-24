#!/usr/bin/env python3
"""Reproduce the DEV-1 deployable hybrid through ``lpcstudy.rq5``.

This is a development tool. Each number that it writes has the label
``DEVELOPMENT (DEV-n): not a hypothesis test``. It runs the three core
cells with ``rq5.baseline.run_hybrid`` and the moment cells with
``rq5.moments.grouped_moments``. Then it applies a tiered reproduction
rule against two stored references, each a ``states/<system>.npz`` and a
``results.json``:

* ``phasej``: the DEV-1 phase J run (4000 test states);
* ``full``: the DEV-1 full-preset run (the first 1000 test states).

The *CP side* is the analog forecaster (context parroting), which copies
the future of the nearest past delay vector. The *PLP side* is the
physics-based forecaster (latent-state propagation). The tiers:

* CP side, bitwise and mandatory: ``cp_err_full``, ``eps_s``,
  ``oracle_state``, and ``context.main_digest`` if the reference has the
  same number of test states. The digest is of a trajectory whose length
  depends on ``n_test``, so it cannot match a reference with a different
  ``n_test``. Then the leading rows of the leaves carry the check.
* CP side, regrouped moments ``E_C``, ``E_P``, ``C``: these must stay in
  the summation-error bound ``sum_bound``. A new grouping changes the
  order of the reduction, so bitwise equality is not required.
* PLP side, bitwise if the estimator ``weights_digest`` equals that of the
  reference. A difference with equal digests is a known GPU effect, and
  the tool lists it. See DEF-0033 (GPU state-estimate differences) in
  docs/agent/records/defects.md.
* PLP side, *tier T3* if the digests differ: report the maximum
  difference and each differing leaf. The test MSE of the deployable LPC
  regime hybrid (rung A5) at H_ref and the mean ``w_star`` at H_ref must
  be in the 95% block-bootstrap interval of the reference. A T3 failure
  stops the work.

See AM-6 and AM-6b (tiered reproduction rule) in
docs/agent/notes/rq5/plan-master.md.

Usage (GPU, under the lock, in the background)::

    flock -n /tmp/lpcstudy-gpu.lock env JAX_PLATFORMS=cuda \\
        XLA_PYTHON_CLIENT_PREALLOCATE=false \\
        python tools/rq5_reproduce.py --seed-id DEV-1 --preset phasej \\
        --reference-phasej DIR --reference-full DIR --out runs/dev/rq5/reproduce

Offline evaluation again of a stored ``reproduction.json`` (no GPU)::

    python tools/rq5_reproduce.py --reevaluate reproduction.json \\
        --reference-phasej DIR --reference-full DIR --out DIR

Exit codes:

* 0: all required checks pass.
* 1: a CP leaf differs, or T3 fails.
* 64: the tool refused a seed or an argument.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy.allocation import deployable_profile  # noqa: E402
from lpcstudy.config import PRESETS  # noqa: E402
from lpcstudy.data import make_rng  # noqa: E402
from lpcstudy.ensemble import AnalogLibrary  # noqa: E402
from lpcstudy.oracle import oracle_weight  # noqa: E402
from lpcstudy.pipeline import Study  # noqa: E402
from lpcstudy.rq5.baseline import HybridResult, run_hybrid  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, resolve_seed  # noqa: E402
from lpcstudy.rq5.moments import combine_groups, grouped_moments  # noqa: E402
from lpcstudy.seeds import SeedRefusal, with_seed  # noqa: E402
from lpcstudy.statistics import block_resample_indices  # noqa: E402

# Label of every number that the tool writes.
LABEL = "DEVELOPMENT (DEV-1): not a hypothesis test"
# Number of leading test states in the moment cells.
MOMENT_STATES = 1000
# Number of draw groups of the second moment cell. The first has 1 group.
MOMENT_GROUPS = 8
# Number of bootstrap resamples of the T3 interval.
BOOTSTRAP_DRAWS = 2000
# Confidence level of the T3 interval (dimensionless).
LEVEL = 0.95
# Unit roundoff u of float64 (dimensionless).
UNIT_ROUNDOFF = 2.0**-53
# Logger of this tool.
LOG = logging.getLogger("rq5_reproduce")


def reference_arrays(directory: Path, system: str) -> dict[str, np.ndarray]:
    """Return the stored states of one system as a dict of arrays."""
    with np.load(directory / "states" / f"{system}.npz") as archive:
        return {key: archive[key] for key in archive.files}


def digests_of(directory: Path, system: str) -> dict[str, object]:
    """Return the main digest and the estimator weight digests of a reference.
    """
    record = json.loads((directory / "results.json").read_text())["systems"]
    block = record[system]
    return {
        "main_digest": block["context"]["main_digest"],
        "weights": {
            key: value["weights_digest"]
            for key, value in block["validation"]["estimators"].items()
            if isinstance(value, dict) and "weights_digest" in value
        },
    }


def compare(new: np.ndarray, ref: np.ndarray) -> dict[str, object]:
    """Compare two arrays bitwise on their common leading rows.

    Returns
    -------
    dict
        ``rows``: the number of rows compared. ``comparable``: False if the
        shapes of those rows differ, and then no other key. ``differing``:
        the number of entries with different bytes. ``total``: the number
        of entries. ``max_abs``: the largest absolute difference of the
        differing entries.
    """
    rows = min(len(new), len(ref))
    a = np.ascontiguousarray(new[:rows])
    b = np.ascontiguousarray(ref[:rows])
    if a.shape != b.shape:
        return {"rows": rows, "comparable": False}
    if a.dtype.kind == "f":
        same = a.view(np.int64) == b.view(np.int64)
    else:
        same = a == b
    diff = ~same
    delta = np.abs(a.astype(float) - b.astype(float))
    return {
        "rows": rows,
        "comparable": True,
        "differing": int(diff.sum()),
        "total": int(diff.size),
        "max_abs": float(delta[diff].max()) if diff.any() else 0.0,
    }


def sum_bound(terms: int) -> float:
    """Return the relative bound on two float64 means of ``terms`` terms.

    A recursive sum of ``n`` terms has an error of at most
    ``gamma_{n-1} * sum|x_i|``, with ``gamma_k = k u / (1 - k u)`` and
    ``u = 2**-53``. The division by ``n`` adds one rounding. Thus two orders
    of the same terms differ by at most ``2 gamma_n`` times ``mean|x_i|``.
    This bound holds for any reduction order or blocking.

    Parameters
    ----------
    terms : int
        Number of terms in the reduction (the oracle draws).

    Returns
    -------
    float
        ``2 gamma_n``, a relative bound (dimensionless).
    """
    k = terms * UNIT_ROUNDOFF
    return 2.0 * k / (1.0 - k)


def bounded(
    new: np.ndarray, ref: np.ndarray, scale: np.ndarray, terms: int
) -> dict[str, object]:
    """Check ``|new - ref| <= sum_bound(terms) * scale`` state by state.

    Parameters
    ----------
    new, ref : np.ndarray
        The new and the reference moments, one per state (squared error
        units).
    scale : np.ndarray
        The scale of each state, floored at 1e-300 (squared error units).
    terms : int
        Number of terms in the reduction.

    Returns
    -------
    dict
        The bound, the largest ratio to the bound, the number of
        violations, and ``pass``.
    """
    bound = sum_bound(terms)
    ratio = np.abs(new - ref) / np.maximum(scale, 1e-300) / bound
    return {
        "terms": terms,
        "bound_rel": bound,
        "max_ratio_to_bound": float(ratio.max()),
        "violations": int((ratio > 1.0).sum()),
        "pass": bool((ratio <= 1.0).all()),
    }


def a5_leaf(study: Study, result: HybridResult) -> np.ndarray:
    """Return the regime-tree leaf of rung A5 for each test (state, draw)."""
    cfg = study.config
    cell = result.cell
    profile = deployable_profile(
        cell.splits["test"].evals,
        result.rules.proxies,
        cell.noise,
        cfg.steps_per_lyapunov,
    )
    tree = result.rules.regimes[result.rules.chosen_regimes].tree
    flat = tree.apply(profile.reshape(-1, profile.shape[-1]))
    return flat.reshape(profile.shape[:2])


def new_leaves(study: Study, result: HybridResult) -> dict[str, np.ndarray]:
    """Return the arrays of the new run under the leaf names of a reference.
    """
    cfg = study.config
    cell = result.cell
    test = cell.splits["test"]
    moments, evals = test.moments, test.evals
    ref = cfg.reference_horizon - 1
    a5_error = result.errors("A5")
    return {
        "cp_err_full": evals.cp_err,
        "plp_err_full": evals.plp_err,
        "E_C": moments.sq_cp,
        "E_P": moments.sq_plp,
        "C": moments.cross,
        "eps_s": moments.analog_seed,
        "oracle_state": cell.oracles["test"].handled,
        "a5_leaf": a5_leaf(study, result),
        "a5_mse_href": (a5_error[:, :, ref] ** 2).mean(axis=1),
        "w_star_href": oracle_weight(moments)[:, ref],
    }


def reference_leaves(
    states: dict[str, np.ndarray], href: int
) -> dict[str, np.ndarray]:
    """Return the arrays of a reference under the leaf names of the new run.

    The reference horizon column comes from ``core/ref_index`` in the
    stored states. The argument ``href`` does not change the result.
    """
    col = href - 1
    return {
        "cp_err_full": states["split/test/cp_err_full"],
        "plp_err_full": states["split/test/plp_err_full"],
        "E_C": states["split/test/E_C"],
        "E_P": states["split/test/E_P"],
        "C": states["split/test/C"],
        "eps_s": states["split/test/eps_s"],
        "oracle_state": states["core/oracle_state"],
        "a5_leaf": states["core/a5_leaf"],
        "a5_mse_href": states["core/state_mse/A5"][
            :, int(states["core/ref_index"])
        ],
        "w_star_href": states["split/test/E_C"][:, 0] * 0
        + _w_star(states, col),
    }


def _w_star(states: dict[str, np.ndarray], col: int) -> np.ndarray:
    """Return the stored oracle weight at the reference horizon column.

    The column is ``core/ref_index``. The argument ``col`` is not used.
    """
    return states["core/w_star"][:, int(states["core/ref_index"])]


def interval(
    values: np.ndarray, block: int, seed: int, system: str
) -> tuple[float, float]:
    """Return the block-bootstrap interval of the mean of ``values``.

    The level is ``LEVEL`` (95%). ``block`` is the block length in states.
    The random stream depends on ``seed`` and ``system``.
    """
    rng = make_rng(seed, "rq5", "reproduce", "boot", system)
    means = np.array(
        [
            values[index].mean()
            for index in block_resample_indices(
                len(values), BOOTSTRAP_DRAWS, block, rng
            )
        ]
    )
    tail = (1 - LEVEL) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def moment_cells(
    study: Study, result: HybridResult, states: dict[str, np.ndarray]
) -> dict[str, object]:
    """Run the moment cells with 1 and 8 draw groups, and compare them.

    The function compares the 1-group moments with the reference, and the
    8-group moments with the 1-group moments, under ``sum_bound``. The
    scale is ``E_C`` for ``E_C``, ``E_P`` for ``E_P`` and
    ``sqrt(E_C E_P)`` for ``C``. The ``eps_s`` comparison stays bitwise.
    """
    cfg = study.config
    cell = result.cell
    ctx = cell.ctx
    library = AnalogLibrary.build(
        ctx, cell.noise, cell.library_size, cfg.horizon_max
    )
    units = study.unit_noise(
        ctx, "test", "oracle", cfg.n_oracle_draws, ctx.embed_dim
    )[:MOMENT_STATES]
    horizons = np.array([cfg.reference_horizon])
    runs = {
        g: grouped_moments(
            cell.setup,
            library,
            "test",
            units,
            horizons,
            g,
            reference_horizon=cfg.reference_horizon,
        )
        for g in (1, MOMENT_GROUPS)
    }
    one = combine_groups(runs[1])
    eight = combine_groups(runs[MOMENT_GROUPS])
    col = cfg.reference_horizon - 1
    terms = cfg.n_oracle_draws
    names = {"sq_cp": "E_C", "sq_plp": "E_P", "cross": "C"}
    ref_c = states["split/test/E_C"][:MOMENT_STATES, col]
    ref_p = states["split/test/E_P"][:MOMENT_STATES, col]
    scales = {
        "sq_cp": ref_c,
        "sq_plp": ref_p,
        "cross": np.sqrt(ref_c * ref_p),
    }
    out: dict[str, object] = {"states": MOMENT_STATES, "terms": terms}
    for key, leaf in names.items():
        ref = states[f"split/test/{leaf}"][:MOMENT_STATES, col]
        out[f"groups1_vs_reference_{leaf}"] = compare(one[key][:, 0], ref) | {
            "bounded": bounded(one[key][:, 0], ref, scales[key], terms)
        }
        out[f"groups{MOMENT_GROUPS}_vs_groups1_{leaf}"] = bounded(
            eight[key][:, 0], one[key][:, 0], scales[key], terms
        )
    out["groups1_vs_reference_eps_s"] = compare(
        one["analog_seed"], states["split/test/eps_s"][:MOMENT_STATES]
    )
    out["pass"] = moment_pass(out)
    out["clip_entries"] = {
        str(g): run.clip_entries for g, run in runs.items()
    }
    return out


def moment_pass(cells: dict[str, object]) -> bool:
    """Return True if each moment comparison of ``cells`` passes.

    The ``eps_s`` comparison must also have no differing entry.
    """
    flags = []
    for key, value in cells.items():
        if isinstance(value, dict):
            entry = value.get("bounded", value)
            if "pass" in entry:
                flags.append(bool(entry["pass"]))
    flags.append(cells["groups1_vs_reference_eps_s"].get("differing", 1) == 0)
    return all(flags)


def check_system(
    study: Study,
    system: str,
    references: dict[str, Path],
    seed: int,
    moment_only: bool = False,
) -> dict[str, object]:
    """Run the core and moment cells of one system, and apply the tiers.

    With ``moment_only``, the tool skips the leaf and T3 comparisons. Then
    only the moment cells (``sum_bound``, state by state) decide ``cp_pass``.
    The output key ``a5_leaf_agreement_R4`` is the fraction of test
    (state, draw) pairs with the same A5 tree leaf as the reference.
    """
    cfg = study.config
    start = time.time()
    result = run_hybrid(study, system, cfg.core_noise, cfg.core_library)
    seconds_hybrid = time.time() - start
    ctx = result.cell.ctx
    leaves = new_leaves(study, result)
    new_digests = {
        key: value["weights_digest"]
        for key, value in study.estimator_log.items()
        if system in key
    }
    report: dict[str, object] = {
        "label": LABEL,
        "main_digest": ctx.meta["main_digest"],
        "weights_digest": new_digests,
        "seconds_run_hybrid": seconds_hybrid,
        "references": {},
    }
    cp_pass = True
    t3_pass = True
    for name, directory in {} if moment_only else references.items():
        states = reference_arrays(directory, system)
        ref_digests = digests_of(directory, system)
        ref_leaves = reference_leaves(states, cfg.reference_horizon)
        table = {
            leaf: compare(leaves[leaf], ref_leaves[leaf]) for leaf in leaves
        }
        main_comparable = len(ref_leaves["cp_err_full"]) == len(
            leaves["cp_err_full"]
        )
        main_equal = ctx.meta["main_digest"] == ref_digests["main_digest"]
        digest_equal = bool(new_digests) and all(
            value in ref_digests["weights"].values()
            for value in new_digests.values()
        )
        cp_leaves = ("cp_err_full", "eps_s", "oracle_state")
        moment_leaves = ("E_C", "E_P", "C")
        cp_pass &= (main_equal or not main_comparable) and all(
            table[leaf].get("differing", 1) == 0 for leaf in cp_leaves
        )
        plp_leaves = [
            leaf
            for leaf, entry in table.items()
            if leaf not in cp_leaves and entry.get("differing", 1) > 0
        ]
        block = {
            "main_digest_equal": main_equal,
            "main_digest_comparable": main_comparable,
            "weights_digest_equal": digest_equal,
            "leaves": table,
            "plp_side_differing_leaves": plp_leaves,
            "moment_leaves_bitwise": all(
                table[leaf].get("differing", 1) == 0 for leaf in moment_leaves
            ),
        }
        if not plp_leaves:
            block["plp_tier"] = "bitwise"
        elif digest_equal:
            block["plp_tier"] = "DEF-0033: equal digests, differing leaves"
        else:
            block["plp_tier"] = "T3"
            checks = {}
            for leaf in ("a5_mse_href", "w_star_href"):
                low, high = interval(
                    ref_leaves[leaf], cfg.bootstrap_block, seed, system
                )
                value = float(leaves[leaf].mean())
                checks[leaf] = {
                    "new_mean": value,
                    "reference_interval": [low, high],
                    "inside": bool(low <= value <= high),
                }
                t3_pass &= checks[leaf]["inside"]
            block["t3_checks"] = checks
            agree = float(np.mean(leaves["a5_leaf"] == ref_leaves["a5_leaf"][
                : len(leaves["a5_leaf"])
            ][: len(leaves["a5_leaf"])])) if table["a5_leaf"]["comparable"] else None
            block["a5_leaf_agreement_R4"] = agree
        report["references"][name] = block
    first = next(iter(references.values()))
    report["moment_cells"] = moment_cells(
        study, result, reference_arrays(first, system)
    )
    cp_pass &= bool(report["moment_cells"]["pass"])
    report["cp_pass"] = bool(cp_pass)
    report["t3_pass"] = bool(t3_pass)
    LOG.info(
        "%s: cp_pass=%s t3_pass=%s", system, cp_pass, t3_pass
    )
    return report


def aggregate_leaf(
    stored: dict[str, object], scale: np.ndarray, terms: int, relative: bool
) -> dict[str, object]:
    """Compare a stored maximum difference with the bound at the largest scale.

    This is the offline form of ``bounded``. The record holds only the
    maximum difference, so the function compares it with
    ``sum_bound(terms) * max(scale)``. This check is necessary, but it is
    weaker than the check state by state of a live run. With ``relative``,
    the stored value is a relative difference.
    """
    bound = sum_bound(terms)
    top = float(scale.max())
    worst = float(stored["value"]) * (top if relative else 1.0)
    ratio = worst / (bound * top)
    return {
        "terms": terms,
        "bound_rel": bound,
        "max_ratio_to_bound": ratio,
        "pass": bool(ratio <= 1.0),
        "form": "aggregate",
        "status": "within" if ratio <= 1.0 else "inconclusive",
    }


def reevaluate(
    record: dict[str, object],
    references: dict[str, Path],
    terms: int,
    n_test: int,
) -> dict[str, object]:
    """Calculate ``cp_pass`` of a stored reproduction again, offline.

    The function applies the summation-error bound to the stored maximum
    differences (``aggregate_leaf``). It applies the ``main_digest`` rule
    only if the reference has ``n_test`` test states. It keeps the old
    values as ``cp_pass_original`` and ``passed_original``.
    """
    for system, report in record["systems"].items():
        cells = report["moment_cells"]
        states = reference_arrays(next(iter(references.values())), system)
        col = PRESETS[record["preset"]].reference_horizon - 1
        ref_c = states["split/test/E_C"][:MOMENT_STATES, col]
        ref_p = states["split/test/E_P"][:MOMENT_STATES, col]
        scales = {
            "E_C": ref_c,
            "E_P": ref_p,
            "C": np.sqrt(ref_c * ref_p),
        }
        checks = {}
        for leaf, scale in scales.items():
            checks[f"groups1_vs_reference_{leaf}"] = aggregate_leaf(
                {"value": cells[f"groups1_vs_reference_{leaf}"]["max_abs"]},
                scale,
                terms,
                False,
            )
            key = f"groups{MOMENT_GROUPS}_vs_groups1_{leaf}_max_rel"
            top = float(
                np.abs(states[f"split/test/{leaf}"][:MOMENT_STATES, col]).max()
            )
            checks[f"groups{MOMENT_GROUPS}_vs_groups1_{leaf}"] = (
                aggregate_leaf(
                    {"value": cells[key] * top}, scale, terms, False
                )
            )
        eps_ok = cells["groups1_vs_reference_eps_s"]["differing"] == 0
        moment_ok = eps_ok and all(c["pass"] for c in checks.values())
        report["moment_cells_am6b"] = checks | {"eps_s_bitwise": eps_ok}
        cp_ok = moment_ok
        for name, directory in references.items():
            block = report["references"][name]
            ref_rows = len(
                reference_arrays(directory, system)["split/test/cp_err_full"]
            )
            comparable = ref_rows == n_test
            block["main_digest_comparable"] = comparable
            cp_leaves = ("cp_err_full", "eps_s", "oracle_state")
            cp_ok &= (block["main_digest_equal"] or not comparable) and all(
                block["leaves"][leaf]["differing"] == 0 for leaf in cp_leaves
            )
        report["cp_pass_original"] = report["cp_pass"]
        report["cp_pass"] = bool(cp_ok)
    record["passed_original"] = record["passed"]
    record["passed"] = all(
        r["cp_pass"] and r["t3_pass"] for r in record["systems"].values()
    )
    record["amendment"] = "AM-6b offline re-evaluation"
    return record


def main(argv: list[str] | None = None) -> int:
    """Run the reproduction, or evaluate a stored one again.

    Returns
    -------
    int
        0 if all checks pass, 1 if one fails, ``EXIT_REFUSED`` (64) for a
        refused seed.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], allow_abbrev=False
    )
    parser.add_argument("--seed-id")
    parser.add_argument("--reevaluate", type=Path)
    parser.add_argument("--preset", default="phasej", choices=sorted(PRESETS))
    parser.add_argument("--reference-phasej", type=Path, required=True)
    parser.add_argument("--reference-full", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--systems", nargs="*")
    parser.add_argument("--moment-only", action="store_true")
    options = parser.parse_args(args)
    if options.reevaluate is not None:
        record = json.loads(options.reevaluate.read_text())
        refs = {"phasej": options.reference_phasej}
        if options.reference_full is not None:
            refs["full"] = options.reference_full
        preset = PRESETS[record["preset"]]
        done = reevaluate(record, refs, preset.n_oracle_draws, preset.n_test)
        options.out.mkdir(parents=True, exist_ok=True)
        (options.out / "reproduction_am6b.json").write_text(
            json.dumps(done, indent=1, default=str)
        )
        print(json.dumps({"passed": done["passed"], "label": LABEL}))
        return 0 if done["passed"] else 1
    if options.seed_id is None:
        parser.error("--seed-id is required unless --reevaluate is given")
    try:
        seed = resolve_seed(options.seed_id, args)
    except (RQ5Refusal, SeedRefusal) as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    logging.basicConfig(level=logging.INFO)
    config = with_seed(PRESETS[options.preset], options.seed_id, seed)
    options.out.mkdir(parents=True, exist_ok=True)
    study = Study(config, options.out)
    references = {"phasej": options.reference_phasej}
    if options.reference_full is not None:
        references["full"] = options.reference_full
    systems = options.systems or list(config.core_systems)
    reports = {
        system: check_system(study, system, references, seed, options.moment_only)
        for system in systems
    }
    ok = all(r["cp_pass"] and r["t3_pass"] for r in reports.values())
    record = {
        "label": LABEL,
        "seed_id": options.seed_id,
        "preset": options.preset,
        "passed": ok,
        "systems": reports,
    }
    (options.out / "reproduction.json").write_text(
        json.dumps(record, indent=1, default=str)
    )
    print(json.dumps({"passed": ok, "label": LABEL}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
