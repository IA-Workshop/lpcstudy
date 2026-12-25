"""Test the phase J contribution library on a smoke state dump.

Phase J measures what the four local predictability conditions (LPC) add to
two decisions: the CP weight of a state and the forecast horizon. It has the
experiments A to E. See section 4 of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md. One smoke
preset with ``--states-dump`` runs on the development seed DEV-0 on the CPU,
in a fresh process (as in ``test_states_dump.py``). The test names carry the
check codes f1 and g of the plan. The tests then check:

* Stored scores (f1): ``system_data.check_stored_scores`` recomputes
  ``core/state_mse/<rule>`` from the dumped per-draw errors and weights (A0
  to A4 at each evaluation horizon, A5 at ``H_ref``). Reference: the scores
  of the run (``scoring.score_rules``, an independent code path). The bound
  is 1e-12 relative: a blend, a square and a mean of ``E`` terms give a few
  units in the last place (ulps) of round-off.
* Reproduction check (g, output key ``g_wu0039b``):
  ``system_data.qn_cross_check`` rebuilds the leave-one-out rows (b1) and
  the Shapley rows (b2) of the Q-N profile ablation from the split arrays of
  the dump (oracle profile, ``w*(H_ref)`` from the full-grid moments,
  ``ln T`` from ``split/T``). They equal the
  ``ablation/profile_conditions/oracle`` leaves of ``results.json``. The
  check is bitwise (same function, inputs and resamples), so drop-N
  reproduces the Q-N procedure exactly.
* For experiments C and E: the realized horizon of a blend reproduces the
  stored Kaplan-Meier aggregates exactly for the A0, A1, A2 and A4 weights.
  The crossing time of a policy obeys ``T - 1 <= T_c <= T``, and
  ``ceil(T_c)`` equals ``crossing.characteristic_horizon`` except where
  ``e_{T-1} = theta`` (counted).

The tools that ran these experiments, and their tests, are in tag ``freeze-j``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from lpcstudy.phase_j import system_data

SYSTEM = "lorenz63"


@pytest.fixture(scope="module")
def smoke(shared_smoke):
    """Return the folder, results and arrays of the smoke run with the dump."""
    run = shared_smoke("--states-dump")
    results = json.loads((run / "results.json").read_text())
    with np.load(run / "states" / f"{SYSTEM}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return {"run": run, "results": results, "arrays": arrays}


def test_f1_stored_scores_are_recomputed_from_the_per_draw_errors(
    smoke,
) -> None:
    """Each stored per-state MSE agrees with its recomputation to 1e-12."""
    data = system_data.SystemData.from_arrays(smoke["arrays"])
    record = system_data.check_stored_scores(data)
    assert record["within_1e-12"], record
    assert set(record["max_rel_diff"]) == {"A0", "A1", "A2", "A3", "A4", "A5"}


def test_g_wu0039b_profile_rows_are_reproduced_bitwise_from_the_dump(
    smoke,
) -> None:
    """The drop-one (b1) and Shapley (b2) rows equal the leaves of the run."""
    cfg = smoke["results"]["config"]
    data = system_data.SystemData.from_arrays(smoke["arrays"])
    mine = system_data.qn_cross_check(
        data,
        int(cfg["seed"]),
        int(cfg["bootstrap_resamples"]),
        int(cfg["bootstrap_block"]),
    )
    leaves = smoke["results"]["systems"][SYSTEM]["ablation"][
        "profile_conditions"
    ]["oracle"]
    for target, entry in mine.items():
        theirs = leaves[target]
        for x, row in entry["leave_one_out"].items():
            got = theirs["leave_one_out"][x]
            assert row["delta_r2"] == got["delta_r2"], (target, x)
            assert list(row["ci"]) == list(got["ci"]), (target, x)
            assert row["reading"] == got["reading"], (target, x)
            assert row["n_failed_resamples"] == got["n_failed_resamples"]
        for x, row in entry["shapley"].items():
            assert row["share"] == theirs["shapley"][x]["share"], (target, x)
            assert list(row["ci"]) == list(theirs["shapley"][x]["ci"])
        assert entry["r2_by_subset"] == theirs["r2_by_subset"], target


# Experiments C and E.
def _policy_weights(a: dict) -> dict[str, np.ndarray]:
    """Return the weights of A0, A1, A2 and A4 on the full grid.

    A2 is built again on the horizons 1..H_max.
    """
    from lpcstudy.phase_j.joint import policies

    e_c = a["split/test/cp_err_full"]
    con = "split/construction"
    a2 = policies.pooled_weight(a[f"{con}/E_C"], a[f"{con}/E_P"], a[f"{con}/C"])
    a4 = a["split/test/a4_weight"]
    assert np.all(a4 == a4[:, :, :1])
    return {
        "A0": np.ones_like(e_c),
        "A1": np.zeros_like(e_c),
        "A2": np.broadcast_to(a2, e_c.shape),
        "A4": np.broadcast_to(a4[:, :, :1], e_c.shape),
    }


def test_realized_policy_horizon_reproduces_the_stored_km_aggregates(
    smoke,
) -> None:
    """The realized horizon of a blend gives the stored Kaplan-Meier values.

    With the A0 to A4 weights, it gives the Kaplan-Meier median, restricted
    mean and curve of the run exactly.

    Reference: ``scores/<rule>/km_median_lyapunov``, ``rmst_lyapunov`` and
    ``km_curves/<rule>`` of ``results.json`` (``scoring.score_rules``, the
    run's own code path). The rebuilt A2 equals the dumped A2 bitwise at the
    evaluation horizons. Tolerance: exact (the same float64 operations on
    the same arrays, and the JSON floats read back exactly).
    """
    from lpcstudy.phase_j.joint import policies
    from lpc.horizon.survival import kaplan_meier

    a = smoke["arrays"]
    res = smoke["results"]["systems"][SYSTEM]
    theta = float(a["meta/horizon_threshold"])
    lt = int(a["meta/steps_per_lyapunov"])
    h_max = a["split/test/cp_err_full"].shape[-1]
    weights = _policy_weights(a)
    cols = a["core/horizons"] - 1
    a2 = weights["A2"][:, :, cols]
    assert np.array_equal(a2, a["split/test/a2_weight"])
    for rule, w in weights.items():
        durations, events = policies.realized_policy_horizon(
            w,
            a["split/test/cp_err_full"],
            a["split/test/plp_err_full"],
            a["split/test/verify_noise"],
            theta,
        )
        curve = kaplan_meier(durations, events, h_max)
        stored = res["scores"][rule]
        assert curve.median() / lt == stored["km_median_lyapunov"], rule
        assert curve.restricted_mean() / lt == stored["rmst_lyapunov"], rule
        assert curve.survival.tolist() == res["km_curves"][rule], rule


def test_policy_crossing_on_the_dumped_curves(smoke) -> None:
    """``T - 1 <= T_c <= T``; ``ceil(T_c)`` is ``characteristic_horizon``.

    Policies A0, A1, A2 and A4 on the test moments ``(n, H_max)``.
    Reference: ``crossing.characteristic_horizon`` of ``weight.hybrid_mse``
    with the same weights (the production code). ``T_c = T - 1`` occurs only
    where ``e_{T-1} = theta`` exactly, which is counted and is the only
    place where the ceiling can differ. Tolerance: exact.
    """
    from lpcstudy.phase_j.joint import policies
    from lpcstudy.evaluation.moments import EnsembleMoments
    from lpc.blend.weight import hybrid_mse
    from lpc.horizon.crossing import characteristic_horizon

    a = smoke["arrays"]
    noise = float(a["meta/core_noise"])
    theta = float(a["meta/horizon_threshold"])
    horizons = a["meta/horizons_full"]
    e_c, e_p, c = (a[f"split/test/{k}"] for k in ("E_C", "E_P", "C"))
    moments = EnsembleMoments(
        horizons=horizons,
        mean_cp=np.zeros_like(e_c),
        mean_plp=np.zeros_like(e_c),
        sq_cp=e_c,
        sq_plp=e_p,
        cross=c,
        analog_seed=np.ones(len(e_c)),
        est_seed=np.ones(len(e_c)),
        noise_sens=np.ones(len(e_c)),
    )
    for rule, w in _policy_weights(a).items():
        cross = policies.policy_crossing(e_c, e_p, c, w, noise, theta)
        for j in range(w.shape[1]):
            first, event = characteristic_horizon(
                hybrid_mse(moments, w[:, j, :]), horizons, noise, theta
            )
            np.testing.assert_array_equal(cross.T[:, j], first, err_msg=rule)
            np.testing.assert_array_equal(cross.event[:, j], event)
            fin = np.isfinite(cross.T_c[:, j])
            t_c, t = cross.T_c[fin, j], first[fin]
            assert np.all((t - 1 <= t_c) & (t_c <= t)), rule
            differs = np.ceil(t_c) != t
            np.testing.assert_array_equal(differs, cross.exact[fin, j])
        assert cross.n_exact_theta == int(cross.exact.sum())
