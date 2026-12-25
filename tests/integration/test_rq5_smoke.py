"""Test the RQ5 reproduction path on the smoke preset (CPU, Lorenz only).

The module builds one study on the smoke configuration, with an arbitrary
master seed (not a registry seed). It runs the core cell once through
``run_hybrid``.

The pipeline test is a regression guard. The reference is the existing
path ``Study.run_cell`` + ``fit_rules`` + ``rule_weights``, run again in the
same process. Tolerance: zero (bitwise). The arithmetic is deterministic on
the CPU, and the same operations run in the same order.

The group test has two parts:

* Combination. ``combine_groups`` of 8 groups of 3 draws, against NumPy
  means of the same eight ``ensemble_moments`` outputs of the groups. The
  bound is 1e-13 relative to the mean absolute term (``mean |e_C e_P|``
  for the cross moment). The summation round-off is at most
  ``log2(8) * eps64 = 7e-16``, a margin of 140.
* One pass of ``ensemble_moments`` over the 24 draws. The batch shape
  differs (24 against 3 draws for each state). This changes the last bits
  of the Levenberg-Marquardt state estimates, and the flow amplifies them.
  The first run of this test, with the 1e-13 bound of the plan, failed at
  7e-13 relative (sq_plp, h = 30). Thus this part has the bound 1e-9
  relative: three orders above that measurement, and far below each
  statistical error of a 200-draw moment (about 1e-1).

With one group, the result is bitwise the one-pass moment.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.cells.rules import fit_rules
from lpcstudy.cells.scoring import rule_weights
from lpcstudy.cells.study import Study
from lpcstudy.config import SMOKE
from lpcstudy.evaluation.library import build_library
from lpcstudy.evaluation.moments import ensemble_moments
from lpcstudy.rq5.baseline import run_hybrid
from lpcstudy.rq5.moments import combine_groups, grouped_moments
from lpcstudy.seeds import with_seed

SEED = 987654321
SYSTEM = "lorenz63"
N_DRAWS, N_GROUPS, N_STATES = 24, 8, 8


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """Return the study and its ``run_hybrid`` result on the core cell."""
    config = with_seed(SMOKE, "DEV-1", SEED)
    study = Study(config, tmp_path_factory.mktemp("rq5smoke"))
    noise, size = config.core_noise, config.library_sizes[0]
    return study, run_hybrid(study, SYSTEM, noise, size), noise, size


def test_regression_run_hybrid_matches_pipeline_path(hybrid) -> None:  # noqa: ANN001
    """Make sure that ``run_hybrid`` equals the pipeline path bitwise.

    This is a regression guard, not correctness evidence.
    """
    study, result, noise, size = hybrid
    cfg = study.config
    cell = study.run_cell(SYSTEM, noise, size, core=True, with_evals=True)
    rules = fit_rules([cell], cfg)
    weights = rule_weights(
        rules, cell.splits["test"], noise, cfg, cell.horizons
    )
    assert set(weights) == set(result.weights)
    for name, expected in weights.items():
        assert np.array_equal(result.weights[name], expected), name
    for field in ("cp_err", "plp_err"):
        assert np.array_equal(
            getattr(result.cell.splits["test"].evals, field),
            getattr(cell.splits["test"].evals, field),
        )
    assert result.rules.chosen_regimes == rules.chosen_regimes
    blended = result.errors("A5")
    evals = cell.splits["test"].evals
    w = weights["A5"]
    assert np.array_equal(blended, w * evals.cp_err + (1 - w) * evals.plp_err)


def test_a2_groups_one_against_eight(hybrid) -> None:  # noqa: ANN001
    """Make sure that 8 groups of 3 draws give the one-pass moments of 24."""
    study, result, noise, size = hybrid
    cfg = study.config
    cell = result.cell
    ctx = cell.ctx
    library = build_library(ctx, noise, size, cfg.horizon_max)
    noise_units = study.unit_noise(ctx, "test", "oracle", N_DRAWS, ctx.embed_dim)
    noise_units = noise_units[:N_STATES]
    horizons = np.array([1, 15, cfg.reference_horizon])
    half: dict[str, np.ndarray] = {}
    one = ensemble_moments(
        cell.setup,
        library,
        "test",
        noise_units,
        horizons,
        reference_horizon=cfg.reference_horizon,
        half_out=half,
    )
    grouped = grouped_moments(
        cell.setup,
        library,
        "test",
        noise_units,
        horizons,
        N_GROUPS,
        reference_horizon=cfg.reference_horizon,
    )
    single = grouped_moments(
        cell.setup, library, "test", noise_units, horizons, 1,
        reference_horizon=cfg.reference_horizon,
    )
    combined = combine_groups(grouped)
    size = N_DRAWS // N_GROUPS
    parts = [
        ensemble_moments(
            cell.setup,
            library,
            "test",
            noise_units[:, g * size : (g + 1) * size],
            horizons,
            reference_horizon=cfg.reference_horizon,
            half_out={},
        )
        for g in range(N_GROUPS)
    ]
    for name in ("sq_cp", "sq_plp", "mean_cp", "mean_plp", "cross"):
        ref = np.mean([getattr(p, name) for p in parts], axis=0)
        scale = np.abs(ref) if name != "cross" else half["abs_cross"]
        assert np.all(np.abs(combined[name] - ref) <= 1e-13 * scale), name
    for name in ("sq_cp", "sq_plp", "mean_cp", "mean_plp"):
        ref = getattr(one, name)
        assert np.all(np.abs(combined[name] - ref) <= 1e-9 * np.abs(ref)), name
    assert np.all(
        np.abs(combined["cross"] - one.cross) <= 1e-9 * half["abs_cross"]
    )
    for name in ("sq_cp", "sq_plp", "cross"):
        assert np.array_equal(single.moments[name][:, 0], getattr(one, name))
    assert np.allclose(combined["analog_seed"], one.analog_seed, rtol=1e-13)
    assert np.allclose(combined["est_seed"], one.est_seed, rtol=1e-13)
    assert grouped.n_groups == N_GROUPS and grouped.group_size == 3
    assert grouped.handled.shape[0] == N_STATES
    assert sum(grouped.clip_entries.values()) == sum(one.clip_entries.values())


def test_groups_must_divide_draws(hybrid) -> None:  # noqa: ANN001
    """Make sure that a group count that does not divide the draws raises."""
    study, result, noise, size = hybrid
    ctx = result.cell.ctx
    library = build_library(ctx, noise, size, study.config.horizon_max)
    units = study.unit_noise(ctx, "test", "oracle", 5, ctx.embed_dim)[:2]
    with pytest.raises(ValueError, match="do not divide"):
        grouped_moments(
            result.cell.setup, library, "test", units, np.array([1]), 2
        )
