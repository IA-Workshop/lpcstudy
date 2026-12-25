"""Test ``lpcstudy.error_law``: the measured parts, the law and the verdicts."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lpc.randomness import make_rng
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.cells.study import Study
from lpcstudy.config import SMOKE
from lpcstudy.error_law import judge as error_law_judge
from lpcstudy.error_law import measure
from lpcstudy.evaluation.library import build_library
from lpcstudy.systems.starts import F1_STARTS

NOISE = 0.01


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Return the small Lorenz-63 forecasters with both starts."""
    study = Study(SMOKE, tmp_path_factory.mktemp("law"))
    base = study.setup(study.context("lorenz63"), NOISE)
    return replace(base, estimator=replace(base.estimator, starts=F1_STARTS))


def test_window_starts_reach_the_estimate(setup) -> None:
    """The window-start state, integrated over the window, is the estimate.

    Reference: ``estimate_counted``, whose compiled function does the fit and
    the integration in one step. A different fusion can round differently. A
    relative error of 1e-15 grows by the refinement (contracting) and by the
    window (below 1e3), so 1e-9 leaves a wide margin. An orbit that ended in
    another minimum would differ by order 1.
    """
    ctx = setup.ctx
    times = ctx.split_indices["test"][:40]
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    noisy = clean + NOISE * make_rng(3, "law-test").normal(size=clean.shape)
    state = jnp.asarray(measure.window_starts(setup.estimator, noisy))
    for _ in range(ctx.history):
        state = jax.vmap(setup.model_step)(state)
    want = setup.estimator.estimate_counted(noisy)[0]
    assert np.max(np.abs(np.asarray(state) - want)) < 1e-9 * np.abs(want).max()


def test_analog_parts_match_brute_force(setup) -> None:
    """The parts of the analog error equal a direct search over the library.

    Reference: loops over states and draws, with an argmin over all distances.
    The sums have fewer than 100 terms of order 1, so 1e-12 covers rounding.
    """
    ctx = setup.ctx
    times = ctx.split_indices["test"][:5]
    library = build_library(ctx, NOISE, 1000, 30)
    rng = make_rng(4, "law-test")
    draws = tuple(rng.normal(size=(5, 6, ctx.embed_dim)) for _ in range(2))
    rows = rng.normal(size=(5, 2, 3))
    got = measure.analog_parts(ctx, library, times, NOISE, draws, rows)
    keys = delay_vectors(
        library.noisy_series, library.indices, ctx.delay, ctx.embed_dim
    )
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    for i, time in enumerate(times):
        truth = ctx.whiten_states(ctx.eval_states[time][None])[0]

        def find(query):
            """Return the offset and the delay vector of the nearest analog."""
            k = np.argmin(np.sum((keys - query) ** 2, axis=1))
            state = ctx.library_states[library.indices[k]]
            return ctx.whiten_states(state[None])[0] - truth, keys[k]

        first = [find(clean[i] + NOISE * z)[0] for z in draws[0][i]]
        second = [find(clean[i] + NOISE * z) for z in draws[1][i]]
        quiet = find(clean[i])[0]
        moved = np.array([o for o, _ in second])
        vectors = np.array([v for _, v in second])
        spread = moved - moved.mean(axis=0)
        want = {
            "start": np.sqrt(np.mean([o @ o for o in first])),
            "quiet_start": np.sqrt(quiet @ quiet),
            "noise_sensitivity": np.sqrt(np.mean(vectors.var(axis=0))) / NOISE,
            "analog_aligned": [
                np.sqrt(np.mean([(r @ o) ** 2 for o in first])) for r in rows[i]
            ],
            "quiet_aligned": np.abs(rows[i] @ quiet),
            "spread_aligned": [
                np.sqrt(np.mean((spread @ r) ** 2)) for r in rows[i]
            ],
        }
        for name, value in want.items():
            np.testing.assert_allclose(
                got[name][i], value, rtol=1e-12, atol=1e-13, err_msg=name
            )


def make_arrays(count: int = 400) -> dict[str, np.ndarray]:
    """Return states that follow the law, with a scatter of 5% in the errors.

    The conditions are independent and log-normal, and each error is the
    product that the law states.
    """
    rng = make_rng(5, "law-test")

    def draw(center: float, width: float) -> np.ndarray:
        """Return log-normal values."""
        return center * np.exp(width * rng.normal(size=count))

    seen, gain, spread = draw(1.0, 0.5), draw(4.0, 0.6), draw(1.0, 0.5)
    quiet, a_phys, a_quiet = draw(0.02, 0.5), draw(0.4, 0.4), draw(0.4, 0.4)
    moved = NOISE * seen * spread
    start = np.hypot(quiet, moved)
    parts = {
        "observability": seen,
        "gain": gain[:, None],
        "growth": np.log(gain) / 30 + 0.03 * rng.normal(size=count),
        "physics_law": (NOISE * seen * gain * a_phys)[:, None],
        "start": start,
        "quiet_start": quiet,
        "noise_sensitivity": spread,
        "quiet_aligned": (quiet * gain * a_quiet)[:, None],
        "spread_aligned": (moved * gain * a_quiet)[:, None],
        "analog_aligned": (start * gain * a_quiet)[:, None],
    }
    parts["physics_at_estimate"] = parts["physics_law"] * draw(1, 0.1)[:, None]
    scatter = draw(1.0, 0.05)[:, None]
    parts["physics_error"] = 1.1 * parts["physics_law"] * scatter
    parts["analog_error"] = np.hypot(parts["analog_aligned"], NOISE) / scatter
    return parts


def judge(arrays: dict[str, np.ndarray], curvature=None) -> dict:
    """Read the hypotheses at 30 steps."""
    predictions = error_law_judge.law_predictions(arrays, 0, 30, NOISE)
    if curvature is None:
        curvature = np.zeros(len(arrays["growth"]))
    return error_law_judge.judge_law(
        predictions, curvature, make_rng(6, "law-test"), 200, 5
    )


def verdicts(cell: dict) -> dict[str, str]:
    """Return the verdict of each hypothesis."""
    return {k: v["verdict"] for k, v in cell["hypotheses"].items()}


def test_states_that_follow_the_law_pass() -> None:
    """All hypotheses pass on made data, and the numbers are the known ones.

    The scatter of 0.05 against a spread of the log error of about 0.9 gives
    an explained share of 1 - 0.05^2 / 0.9^2 = 0.997 and a slope of 1 within
    0.05 / (0.9 sqrt(400)) = 0.003. The constant factor 1.1 must not matter.
    The bounds are six standard errors or more.
    """
    cell = judge(make_arrays())
    assert set(verdicts(cell).values()) == {"pass"}, verdicts(cell)
    numbers = {k: v["estimate"] for k, v in cell["statistics"].items()}
    assert numbers["share_physics_law"] > 0.99
    assert abs(numbers["slope"] - 1.0) < 0.02


@pytest.mark.parametrize(
    ("hypothesis", "change"),
    [
        ("G1", lambda a: a | {"growth": np.log(a["gain"][:, 0]) / 30}),
        ("G2", lambda a: a | {"physics_error": a["physics_law"] ** 0 * 1.0}),
        ("G3", lambda a: a | {"physics_error": a["physics_law"] ** 0.5}),
        ("G4", lambda a: a | {"analog_error": a["physics_error"]}),
        (
            "G5",
            lambda a: a
            | {"physics_at_estimate": a["physics_at_estimate"][::-1]},
        ),
        ("G6", lambda a: a | {"start": a["quiet_start"]}),
    ],
)
def test_each_hypothesis_can_be_refused(hypothesis: str, change) -> None:
    """A made violation of one hypothesis removes its pass.

    G1: the growth rate is as good as the gain. G2 and G4: the errors do not
    follow the predictions. G3: the error is the square root of the law. G5:
    the predictions at the estimate belong to other states. G6: the noise does
    not change the starting error. A constant error has no variance to explain,
    so its share is not finite and the verdict is inconclusive, not a pass.
    """
    found = verdicts(judge(change(make_arrays())))[hypothesis]
    if hypothesis in ("G3", "G5", "G6"):
        assert found == "fail"
    else:
        assert found != "pass"


def test_bad_states_are_dropped_and_counted() -> None:
    """A zero and a NaN remove two states, and both are counted."""
    arrays = make_arrays()
    arrays["physics_error"][3] = np.nan
    arrays["analog_error"][7] = 0.0
    cell = judge(arrays)
    assert (cell["states"], cell["dropped"]) == (398, 2)


def test_curvature_warning_flags_the_states_above_one() -> None:
    """The warning counts values above 1 and values that are not finite.

    The flagged states get an error 5 times too large, so their miss is
    close to log(5) = 1.61. The scatter of 0.05 keeps the others below 0.1.
    """
    arrays = make_arrays()
    curvature = np.full(400, 0.2)
    curvature[:10], curvature[10], curvature[11] = 1.5, np.nan, 1.0
    arrays["physics_error"][:11] *= 5.0
    found = judge(arrays, curvature)["curvature"]
    assert found["flagged"] == 11
    assert abs(found["miss_flagged"] - np.log(5.0)) < 0.1
    assert found["miss_other"] < 0.1


@pytest.mark.parametrize(
    ("words", "want"),
    [
        ("ppppp", "pass"),
        ("ppppi", "pass"),
        ("ppppf", "inconclusive"),
        ("pppii", "inconclusive"),
        ("ffffi", "fail"),
        ("ffffp", "inconclusive"),
        ("fffff", "fail"),
        ("pppp", "pass"),
        ("ppp", "inconclusive"),
    ],
)
def test_combine_seeds_follows_the_written_rule(words: str, want: str) -> None:
    """Four of five seeds must agree, and none may disagree."""
    names = {"p": "pass", "f": "fail", "i": "inconclusive"}
    assert error_law_judge.combine_seeds(names[w] for w in words) == want
