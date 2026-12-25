"""Check that Theorem P2(c) holds on real study data.

Theorem P2(c) of docs/study/proposal_and_methods_v3.md (v3) is an
inequality, N_M^2 <= A_M <= B_M, that the oracle draws (simulated noisy
copies of the start state) must satisfy in every state. The theorem is
exact, so one violation means a defect in the code. This module builds the
real study setup for each system with the development seed DEV-0. It runs
the production function ``check_p2_bound`` (from ``lpcstudy.validation``)
on the library of past states, the clean queries and the oracle draws,
without a forecast. It also reports the number of *switching* states, in
which the analog search can pick a different neighbor under noise. With no
switching state, the check would pass without a test of anything.

DEVELOPMENT (DEV-0): verification check, not a hypothesis test. Slow tier:
the cost is ``build_context`` (the Benettin method for the Lyapunov
exponent, over 10^5 steps, and the trajectories) once per system, about a
minute each. The check itself takes under 10 s per cell.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.cells.study import Study
from lpcstudy.config import PILOT
from lpcstudy.data.build import SPLITS
from lpcstudy.evaluation.library import build_library
from lpcstudy.seeds import (
    REGISTRY_PATH,
    load_registry,
    resolve_dev_seed,
    with_seed,
)
from lpcstudy.validation.error_bound import check_p2_bound

SYSTEMS = PILOT.core_systems
# Largest noise level of the noise sweep (experiment E1 of v3, section 6), as
# a fraction of sigma_x. Switching is common here (Delta/rho well below 1).
STRESS_NOISE = 0.05
# Fewest switching states for a check that tests something, fixed before any
# result.
MIN_SWITCHING = 100
SUMMARY_PATH = (
    Path(__file__).resolve().parents[2] / "runs" / "tests" / "p2_bound_s1.json"
)
CONFIG = with_seed(
    PILOT, "DEV-0", resolve_dev_seed("DEV-0", load_registry(REGISTRY_PATH))
)
RESULTS: dict[str, dict] = {}


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Study:
    """Return one study on the development seed DEV-0.

    The contexts are cached across the six tests.
    """
    return Study(CONFIG, tmp_path_factory.mktemp("p2_bound"))


def _check(
    study: Study, system: str, noise: float, splits: tuple[str, ...]
) -> dict:
    """Return the P2(c) result block for one cell.

    A cell is one system, noise level and set of splits. The check uses the
    analog library, the clean queries and the oracle draws only, with no
    forecasts. The time of the check is added as ``seconds_check`` (s).
    """
    cfg = study.config
    ctx = study.context(system)
    library = build_library(ctx, noise, cfg.core_library, cfg.horizon_max)
    cleans = {
        s: delay_vectors(
            ctx.eval_clean, ctx.split_indices[s], ctx.delay, ctx.embed_dim
        )
        for s in splits
    }
    noises = {
        s: study.unit_noise(ctx, s, "oracle", cfg.n_oracle_draws, ctx.embed_dim)
        for s in splits
    }
    start = time.time()
    out = check_p2_bound(library, cleans, noises, noise)
    out["seconds_check"] = time.time() - start
    return out


def _assert_clean(out: dict, label: str) -> None:
    """Assert the check is meaningful, then that it found no violation.

    "Non-vacuity" comes first: enough switching states must exist (a shortfall
    is a design finding). Then there must be zero violations (a violation is a
    defect, never something to cover with a tolerance).
    """
    assert out["n_switching_states"] >= MIN_SWITCHING, (
        f"{label}: only {out['n_switching_states']} switching states; the check is vacuous here "
        "(a design finding for /refer; the premise is not lowered)"
    )
    assert out["n_violations"] == 0, f"{label}: P2(c) violated: {out}"
    assert out["n_headline_violations"] == 0 and not any(
        out["n_chain_violations"].values()
    ), label


def _record(label: str, out: dict) -> None:
    """Store the result of one cell under ``label``, then write the summary."""
    RESULTS[label] = out
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(RESULTS, indent=1, sort_keys=True))


@pytest.mark.parametrize("system", SYSTEMS)
def test_p2c_holds_at_the_core_cell(study: Study, system: str) -> None:
    """Make sure that N_M^2 <= A_M <= B_M in every state at rho = 0.01.

    All three splits are checked (Theorem P2(c), v3).

    Reference: the theorem itself on the empirical law of the oracle draws,
    which holds exactly. A violation is a defect. The only slack is the
    round-off bound of the check. Cell: ``PILOT`` on DEV-0, core noise 0.01,
    ``n_lib = 10^4``, k = 1, M = 200, 600 + 300 + 500 states, the oracle noise
    of ``Study.unit_noise``. Premise: at least 100 switching states. Reported
    (``runs/tests/p2_bound_s1.json``): switching states, states with B = 0,
    ties, band draws, N/sqrt(B) quantiles, the switch-indicator decomposition,
    ``sum N^2 / sum B_inf``, ``z_B`` and the second moment of the noise. No
    tolerance beyond the derived slacks.
    """
    out = _check(study, system, CONFIG.core_noise, SPLITS)
    _record(f"{system}|core|rho={CONFIG.core_noise}", out)
    assert (
        out["n_states"]
        == CONFIG.n_construction + CONFIG.n_calibration + CONFIG.n_test
    )
    _assert_clean(out, f"{system} core cell")


@pytest.mark.parametrize("system", SYSTEMS)
def test_p2c_holds_at_the_stress_cell(study: Study, system: str) -> None:
    """Make sure that P2(c) holds at rho = 0.05 on the test split.

    At this noise level, Delta/rho is often below 1. The reference and premise
    are as for the core cell (500 states, library and oracle draws only, no
    forecasts). This exercises the regime in which most states switch.
    """
    out = _check(study, system, STRESS_NOISE, ("test",))
    _record(f"{system}|stress|rho={STRESS_NOISE}", out)
    assert out["n_states"] == CONFIG.n_test
    _assert_clean(out, f"{system} stress cell")
