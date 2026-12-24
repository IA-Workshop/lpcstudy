"""Test the phase J contribution library and tools on a smoke state dump.

Phase J measures what the four local predictability conditions (LPC) add to
two decisions: the CP weight of a state and the forecast horizon. It has the
experiments A to E. See section 4 of
docs/agent/notes/2026-10-26-phase-j-lpc-contribution-plan.md. One smoke
preset with ``--states-dump`` runs on the development seed DEV-0 on the CPU,
in a fresh process (as in ``test_states_dump.py``). The test names carry the
check codes f1 and g of the plan. The tests then check:

* Stored scores (f1): ``contribution.check_stored_scores`` recomputes
  ``core/state_mse/<rule>`` from the dumped per-draw errors and weights (A0
  to A4 at each evaluation horizon, A5 at ``H_ref``). Reference: the scores
  of the run (``pipeline.score_rules``, an independent code path). The bound
  is 1e-12 relative: a blend, a square and a mean of ``E`` terms give a few
  units in the last place (ulps) of round-off.
* Reproduction check (g, output key ``g_wu0039b``):
  ``contribution.qn_cross_check`` rebuilds the leave-one-out rows (b1) and
  the Shapley rows (b2) of the Q-N profile ablation from the split arrays of
  the dump (oracle profile, ``w*(H_ref)`` from the full-grid moments,
  ``ln T`` from ``split/T``). They equal the
  ``ablation/profile_conditions/oracle`` leaves of ``results.json``. The
  check is bitwise (same function, inputs and resamples), so drop-N
  reproduces the Q-N procedure exactly.
* ``tools/lpc_contrib.py`` writes ``contrib.json`` and ``contrib.md`` with
  the DEVELOPMENT label before each table. Its refusals have unit tests in
  ``tests/unit/test_tools_lpc_contrib.py``.
* For experiments C and E: the realized horizon of a blend reproduces the
  stored Kaplan-Meier aggregates exactly for the A0, A1, A2 and A4 weights.
  The crossing time of a policy obeys ``T - 1 <= T_c <= T``, and
  ``ceil(T_c)`` equals ``oracle.characteristic_horizon`` except where
  ``e_{T-1} = theta`` (counted). ``tools/lpc_contrib_ce.py`` writes labeled
  tables and figures that ``--figures-from`` makes again byte for byte.
* ``tools/lpc_replicate.py --exploratory`` runs on three copies of the smoke
  records. Both tools write into one folder, one time for each module.
* Both tools run with ``--sealed`` on a copy of the smoke run that looks
  sealed (synthetic seed, temporary ledger). The records equal the
  development records, except labels, ids, paths and wall-clock times.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lpcstudy import contribution as cb

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_SECONDS = 600
SYSTEM = "lorenz63"


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """Run the smoke preset with the dump one time. Return the run folder."""
    out = tmp_path_factory.mktemp("contrib") / "run"
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "lpcstudy",
            "--preset",
            "smoke",
            "--seed-id",
            "DEV-0",
            "--out",
            str(out),
            "--states-dump",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        timeout=TIMEOUT_SECONDS,
    )
    tail = "\n".join(done.stderr.decode(errors="replace").splitlines()[-15:])
    assert done.returncode == 0, tail
    run = out / "smoke"
    results = json.loads((run / "results.json").read_text())
    with np.load(run / "states" / f"{SYSTEM}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return {"run": run, "results": results, "arrays": arrays}


def test_f1_stored_scores_are_recomputed_from_the_per_draw_errors(
    smoke,
) -> None:
    """Each stored per-state MSE agrees with its recomputation to 1e-12."""
    data = cb.SystemData.from_arrays(smoke["arrays"])
    record = cb.check_stored_scores(data)
    assert record["within_1e-12"], record
    assert set(record["max_rel_diff"]) == {"A0", "A1", "A2", "A3", "A4", "A5"}


def test_g_wu0039b_profile_rows_are_reproduced_bitwise_from_the_dump(
    smoke,
) -> None:
    """The drop-one (b1) and Shapley (b2) rows equal the leaves of the run."""
    cfg = smoke["results"]["config"]
    data = cb.SystemData.from_arrays(smoke["arrays"])
    mine = cb.qn_cross_check(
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


def test_tool_writes_labeled_tables_on_the_smoke_run(smoke, tmp_path) -> None:
    """On the smoke run, checks f1 and g pass, and each table has its label."""
    tool = REPO_ROOT / "tools" / "lpc_contrib.py"
    run = smoke["run"]
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    out = tmp_path / "out"
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(tool),
            str(run),
            "--out",
            str(out),
            "--jobs",
            "4",
        ],
        capture_output=True,
        env=env,
        timeout=TIMEOUT_SECONDS,
    )
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    record = json.loads((out / "contrib.json").read_text())
    label = "DEVELOPMENT (DEV-0): exploratory, not a hypothesis test"
    assert record["label"] == label
    system = record["systems"][SYSTEM]
    assert system["checks"]["f1_state_mse"]["within_1e-12"]
    assert system["checks"]["g_wu0039b"]["all_rows_reproduced"]
    text = (out / "contrib.md").read_text()
    blocks = text.split("\n\n")
    tables = [b for b in blocks if b.lstrip().startswith("|")]
    assert tables
    for i, block in enumerate(blocks):
        if block.lstrip().startswith("| horizon") or block.lstrip().startswith(
            "| profile"
        ):
            assert label in blocks[i - 1] or label in blocks[i - 2], block[:80]


# Experiments C and E.
def _policy_weights(a: dict) -> dict[str, np.ndarray]:
    """Return the weights of A0, A1, A2 and A4 on the full grid.

    A2 is built again on the horizons 1..H_max.
    """
    from lpcstudy import joint_decisions as jd

    e_c = a["split/test/cp_err_full"]
    con = "split/construction"
    a2 = jd.pooled_weight(a[f"{con}/E_C"], a[f"{con}/E_P"], a[f"{con}/C"])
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
    ``km_curves/<rule>`` of ``results.json`` (``pipeline.score_rules``, the
    run's own code path). The rebuilt A2 equals the dumped A2 bitwise at the
    evaluation horizons. Tolerance: exact (the same float64 operations on
    the same arrays, and the JSON floats read back exactly).
    """
    from lpcstudy import joint_decisions as jd
    from lpcstudy.statistics import kaplan_meier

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
        durations, events = jd.realized_policy_horizon(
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
    Reference: ``oracle.characteristic_horizon`` of ``oracle.hybrid_mse``
    with the same weights (the production code). ``T_c = T - 1`` occurs only
    where ``e_{T-1} = theta`` exactly, which is counted and is the only
    place where the ceiling can differ. Tolerance: exact.
    """
    from lpcstudy import joint_decisions as jd
    from lpcstudy.ensemble import EnsembleMoments
    from lpcstudy.oracle import characteristic_horizon, hybrid_mse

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
        cross = jd.policy_crossing(e_c, e_p, c, w, noise, theta)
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


def call_tool(*argv: str) -> subprocess.CompletedProcess:
    """Run a tool in a fresh isolated interpreter on the CPU."""
    return subprocess.run(
        [sys.executable, "-I", *argv],
        capture_output=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        timeout=TIMEOUT_SECONDS,
    )


@pytest.fixture(scope="module")
def smoke_records(smoke, tmp_path_factory) -> Path:
    """Run ``lpc_contrib.py``, then ``lpc_contrib_ce.py``, into one folder."""
    tools = REPO_ROOT / "tools"
    out = tmp_path_factory.mktemp("records") / "DEV-0"
    run = smoke["run"]
    done = call_tool(str(tools / "lpc_contrib.py"), str(run), "--out", str(out))
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    done = call_tool(
        str(tools / "lpc_contrib_ce.py"),
        str(run),
        "--out",
        str(out),
        "--abd",
        str(out / "contrib.json"),
        "--jobs",
        "4",
    )
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    return out


def test_ce_tool_writes_labeled_tables_and_reproducible_figures(
    smoke_records, tmp_path
) -> None:
    """``lpc_contrib.py`` then ``lpc_contrib_ce.py`` on the smoke run.

    Exit 0 (in the fixture); the DEVELOPMENT label before every table; the
    refit allocation reproduces the MSE of the A/B/D record exactly (the same
    job and seed); the figures regenerate byte for byte from ``ce.json``
    (``--figures-from``).
    """
    tools = REPO_ROOT / "tools"
    call = call_tool
    out = smoke_records
    record = json.loads((out / "ce.json").read_text())
    label = "DEVELOPMENT (DEV-0): exploratory, not a hypothesis test"
    assert record["label"] == label
    system = record["systems"][SYSTEM]
    assert system["checks"]["g_reproduces_abd_max_abs"] == {
        "oracle": 0.0,
        "deployable": 0.0,
        "oracle_L_w": 0.0,
        "deployable_L_w": 0.0,
    }
    for key in ("C1", "C2", "C3", "E_H2a", "E_H2e", "E_H3c"):
        assert key in system, key
    c2 = system["C2"]
    for kind in ("oracle", "deployable"):
        assert "retained_w" in c2[kind]["forward"]
        for row in c2[kind]["reverse"].values():
            assert "retained" in row and "retained_w" in row
    assert set(c2["oracle_vs_deployable"]) >= {"forward", "forward_w"}
    text = (out / "ce.md").read_text()
    blocks = text.split("\n\n")
    tables = [i for i, b in enumerate(blocks) if b.lstrip().startswith("|")]
    assert tables
    for i in tables:
        assert label in blocks[i - 1], blocks[i][:80]
    digests = json.loads((out / "figures.sha256.json").read_text())
    again = call(
        str(tools / "lpc_contrib_ce.py"),
        "--figures-from",
        str(out / "ce.json"),
        "--out",
        str(tmp_path / "again"),
    )
    assert again.returncode == 0, again.stderr.decode()[-2000:]
    assert json.loads(again.stdout) == digests
    for name in digests:
        assert (out / "figures" / name).read_bytes() == (
            tmp_path / "again" / "figures" / name
        ).read_bytes()


# Replication tool.
def test_replication_tool_on_three_copies_of_the_smoke_records(
    smoke_records, tmp_path
) -> None:
    """``lpc_replicate.py --exploratory`` on three copies of one seed.

    Reference: with identical copies no pair of seeds can contradict, so a
    row is replicated if and only if its word carries a claim. It is not
    replicated (with no fallback claim) if and only if it carries none. The
    row set equals the extraction of the tool from one copy, and it covers
    each reading leaf of both records (else the tool refuses). A row of point
    claims only reads "replicated (point readings)". The C1 rows must equal
    the "D vs full" rows, and the family counts leave them out. Without
    ``--exploratory`` N = 3 is refused (exit 64, nothing written).
    Tolerance: none (words, counts).
    """
    tools = REPO_ROOT / "tools"
    copies = []
    for k in range(3):
        d = tmp_path / f"copy{k}"
        d.mkdir()
        for name in ("contrib.json", "ce.json"):
            (d / name).write_bytes((smoke_records / name).read_bytes())
        copies.append(str(d))
    tool = str(tools / "lpc_replicate.py")
    refused = call_tool(tool, *copies, "--out", str(tmp_path / "rule"))
    assert refused.returncode == 64, refused.stderr.decode()[-2000:]
    assert not (tmp_path / "rule").exists()
    out = tmp_path / "out"
    done = call_tool(tool, *copies, "--out", str(out), "--exploratory")
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    record = json.loads((out / "replication.json").read_text())
    assert record["mode"] == "exploratory"
    assert record["n_seeds"] == 3 and record["minimum"] == 3
    assert record["n_repeated_seeds"] == 2
    assert record["seeds"] == ["DEV-0"] * 3
    assert "not the M-6 rule" in record["label"]
    rows = record["rows"]
    assert len(rows) > 100
    families = {row["family"] for row in rows}
    assert {"A drop-one", "B pair", "D vs full", "C1", "C2 retained",
            "C3 ratio", "E-H2a", "E-H2e"} <= families
    for row in rows:
        words = set(row["readings"])
        assert len(words) == 1 and None not in words, row
        assert row["contradicting_pairs"] == [], row
        if row["claims"][0]:
            expected = (
                "replicated (point readings)"
                if row["point_readings"]
                else "replicated"
            )
            assert row["class"] == expected, row
            assert row["replicated_reading"] == row["readings"][0]
        else:
            assert row["class"] == "not replicated", row
            assert row["replicated_claims"] == [], row
    # C1 repeats "D vs full": checked on each copy, not counted.
    assert all(n > 0 for n in record["c1_rows_checked"])
    assert "C1" not in record["summary"]
    assert any(row["family"] == "C1" for row in rows)
    blocks = (out / "replication.md").read_text().split("\n\n")
    tables = [i for i, b in enumerate(blocks) if b.lstrip().startswith("|")]
    assert tables
    for i in tables:
        assert record["label"] in blocks[i - 1], blocks[i][:80]


# Sealed mode on a copy of the smoke run.
SALT = "0f" * 16
PINNED = (
    REPO_ROOT / "docs" / "study" / "preregistration_phase_j" / "lyapunov.json"
)


def _without_seconds(value):
    """Return a copy without the wall-clock ``seconds`` leaves."""
    if isinstance(value, dict):
        return {k: _without_seconds(v) for k, v in value.items()
                if k != "seconds"}
    if isinstance(value, list):
        return [_without_seconds(v) for v in value]
    return value


def test_sealed_mode_on_a_relabelled_smoke_copy_equals_development_mode(
    smoke, smoke_records, tmp_path, monkeypatch
) -> None:
    """``--sealed`` on a sealed-looking copy equals the development mode.

    The copy has the id CONF-1, kind confirmatory, no seed value in
    ``results.json``, the pinned cache, and CONF-1 as ``meta/seed_id`` of the
    dump. The synthetic "sealed" seed is the DEV-0 value, committed in a
    temporary ledger.

    Reference: the development records of the same run (``smoke_records``).
    Both tools must give the same records except the label (the sealed one),
    the seed id, the run and A/D paths, the wall-clock ``seconds`` and the
    added ``sealed`` block. No written text can contain the word DEVELOPMENT
    or a seed value. Tolerance: none (the same code, the same seed and
    inputs, so equal JSON).
    """
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    contrib_tool = importlib.import_module("lpc_contrib")
    ce_tool = importlib.import_module("lpc_contrib_ce")
    seed = int(smoke["results"]["config"]["seed"])
    run = tmp_path / "sealed" / "smoke"
    (run / "states").mkdir(parents=True)
    (run / "cache").mkdir()
    (run / "cache" / "lyapunov.json").write_bytes(PINNED.read_bytes())
    results = json.loads((smoke["run"] / "results.json").read_text())
    results["provenance"].update(seed_id="CONF-1", seed_kind="confirmatory")
    results["provenance"]["config"]["seed"] = None
    results["config"]["seed"] = None
    (run / "results.json").write_text(json.dumps(results))
    arrays = dict(smoke["arrays"])
    arrays["meta/seed_id"] = np.array("CONF-1")
    np.savez(run / "states" / f"{SYSTEM}.npz", **arrays)
    digest = hashlib.sha256(f"{seed}:{SALT}".encode()).hexdigest()
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "seq": 1,
                "prev_sha256": "0" * 64,
                "utc": "2026-01-01T00:00:00+00:00",
                "type": "commitment",
                "actor": "test",
                "role": "test",
                "authority": "",
                "summary": "synthetic",
                "files": {},
                "data": {"seed_id": "CONF-1", "sha256": digest},
            },
            sort_keys=True,
        )
        + "\n"
    )
    monkeypatch.setattr(contrib_tool, "LEDGER_PATH", ledger)
    monkeypatch.setenv("LPC_CONF_SEED", str(seed))
    monkeypatch.setenv("LPC_CONF_SALT", SALT)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    out = tmp_path / "records"
    assert contrib_tool.main([str(run), "--out", str(out), "--sealed"]) == 0
    assert ce_tool.main(
        [str(run), "--out", str(out), "--abd", str(out / "contrib.json"),
         "--sealed", "--jobs", "4"]
    ) == 0
    dev_label = "DEVELOPMENT (DEV-0): exploratory, not a hypothesis test"
    label = contrib_tool.SEALED_LABEL.format(seed_id="CONF-1")
    for name in ("contrib.json", "ce.json"):
        sealed = json.loads((out / name).read_text())
        assert sealed.pop("sealed") == {
            "pinned_lyapunov_sha256": contrib_tool.PINNED_LYAPUNOV_SHA256,
            "development_words_left": 0,
        }
        text = (
            (smoke_records / name)
            .read_text()
            .replace(dev_label, label)
            .replace('"DEV-0"', '"CONF-1"')
            .replace(json.dumps(str(smoke["run"])), json.dumps(str(run)))
            .replace(
                json.dumps(str(smoke_records / "contrib.json")),
                json.dumps(str(out / "contrib.json")),
            )
        )
        expected = _without_seconds(json.loads(text))
        assert _without_seconds(sealed) == expected, name
    for name in ("contrib.json", "contrib.md", "ce.json", "ce.md"):
        written = (out / name).read_text()
        assert "DEVELOPMENT" not in written and str(seed) not in written, name
    blocks = (out / "ce.md").read_text().split("\n\n")
    tables = [i for i, b in enumerate(blocks) if b.lstrip().startswith("|")]
    assert tables
    for i in tables:
        assert label in blocks[i - 1], blocks[i][:80]
