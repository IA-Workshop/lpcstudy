"""Test the shared RQ5 driver on the smoke preset, lorenz63, on the CPU.

The driver runs every cell of a seed for the research question 5 (RQ5)
tests. See test T18 in docs/agent/notes/rq5/plan-master.md, row RQ5-08.
Reference: the store contract and the conservation counts. The checks are
exact:

- shapes and finiteness;
- *oracle* keys, which use the true state, only in ``oracle.npz``;
- ``errors_a5`` equal to the blend ``w e_CP + (1 - w) e_PLP`` (bitwise,
  the same arithmetic), with w the weight of rule A5 (regime lookup);
- a stored cell skipped on a second run;
- the refusal by the guard of an argument that names the sealed path.

No tolerance is used.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.rq5 import driver, store
from lpcstudy.rq5.guard import RQ5Refusal, refuse_arguments
from lpcstudy.rq5.spec import CellSpec, Manifest

SPEC = CellSpec("lorenz63", 0.01, 1000)


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """Run one smoke cell through the driver and return study, cell, root."""
    root = tmp_path_factory.mktemp("rq5driver")
    study = driver.build_study("DEV-1", "smoke", root / "scratch")
    settings = driver.DriverSettings(moment_draws=8, moment_groups=2, moment_states=20)
    driver.run_manifest(study, Manifest("DEV-1", (SPEC,)), root, settings)
    return study, store.cell_directory(root, "DEV-1", SPEC.system, SPEC.label), root


def test_shapes_and_finiteness(stored) -> None:  # noqa: ANN001
    """Check that the arrays have the documented shapes and finite entries."""
    study, directory, _ = stored
    dep, ora = store.read_deployable(directory), store.read_oracle(directory)
    n, draws = study.config.n_test, study.config.n_eval_draws
    assert dep["errors_a5"].shape == (n, draws, study.config.horizon_max)
    assert dep["cp_err1"].shape == (n, draws, 36)
    assert dep["profile_deployable"].shape[1:] == (draws, 4)
    rows = len(dep["state_index"])
    assert ora["oracle_sq_cp"].shape[:2] == (rows, 2)
    assert ora["profile_oracle"].shape == (rows, draws, 4)
    assert ora["oracle_handled"].shape == (rows, 8)
    for arrays in (dep, ora):
        for key, value in arrays.items():
            if value.dtype.kind == "f":
                assert np.isfinite(value).all(), key


def test_blend_and_oracle_separation(stored) -> None:  # noqa: ANN001
    """Check that ``errors_a5`` is the blend and oracle keys stay separate."""
    _, directory, _ = stored
    dep = store.read_deployable(directory)
    w = dep["weight_a5"]
    assert np.array_equal(w * dep["cp_err"] + (1 - w) * dep["plp_err"], dep["errors_a5"])
    assert not [k for k in dep if k.startswith(store.ORACLE_PREFIXES)]
    assert store.read_meta(directory)["digests"]["weights"]


def test_second_run_skips_and_refusal(stored) -> None:  # noqa: ANN001
    """Check that a stored cell is skipped and a sealed path is refused."""
    study, _, root = stored
    assert driver.run_manifest(study, Manifest("DEV-1", (SPEC,)), root) == []
    with pytest.raises(RQ5Refusal):
        refuse_arguments(["--confirmatory"])


def test_stored_a5_tree_reproduces_weights_and_costs(stored) -> None:  # noqa: ANN001
    """Check that the stored tree arrays give the A5 weights of the run.

    The costs and the background are also stored.

    Reference: ``weight_a5`` of the same cell, computed by ``rule_weights`` from
    the sklearn tree. The walk must pick the same leaf for every (state, draw),
    so the horizon-mean weights agree to round-off of a mean of at most 30
    values (rtol 1e-12).
    """
    from lpcstudy.rq5 import explain

    study, directory, _ = stored
    dep = store.read_deployable(directory)
    horizon = min(30, dep["weight_a5"].shape[-1])
    allocator = explain.stored_allocator(dep, horizon)
    n, draws = dep["weight_a5"].shape[:2]
    rebuilt = allocator(dep["profile_test"].reshape(-1, 4)).reshape(n, draws)
    np.testing.assert_allclose(
        rebuilt, dep["weight_a5"][..., :horizon].mean(axis=-1), rtol=1e-12, atol=0
    )
    assert dep["a5_background"].shape[1] == 4
    assert store.read_meta(directory)["plp_intervention"] == "G2, not validated"
    assert "plp_err2_g2" in dep and not any("f2" in k for k in dep)
    costs = store.read_meta(directory)["costs"]
    assert costs["cp"] > 0 and costs["plp_g2"] > 0 and costs["origins"] == n * draws
