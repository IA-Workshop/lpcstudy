"""Test ``lpcstudy/causes/worth.py``: the gains and the claims.

The references are gains worked out by hand, simulated errors whose expected
gain is known, and made-up runs whose verdicts follow from the definitions.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpc.randomness import make_rng
from lpcstudy.causes.equations import EQUATION_REPAIRS
from lpcstudy.causes.worth import (
    WORTH,
    CaseGains,
    GainForecast,
    RunGains,
    compute_gains,
    fit_forecast,
    judge_worth,
    resample_gains,
    tabulate_cases,
)

PLAIN = GainForecast(
    offset=-1.0,
    slope=2.0,
    predicted_offset=0.0,
    predicted_slope=1.0,
    quiet=0.0,
    alarmed=0.0,
)
"""Forecast 2 s - 1 from the noise share s."""


def make_arrays(guess: np.ndarray, error: np.ndarray) -> dict:
    """Return stored arrays from log errors, ``(n, cases, repairs)``."""
    return {
        f"{label}_{name}": np.exp(logs[:, :, k])
        for label, logs in (("guess", guess), ("error", error))
        for k, name in enumerate(EQUATION_REPAIRS)
    }


def make_run(foretold, measured, spread=0.0, system="chua", seed="DEV-0"):
    """Return a run with these gains, and normal resamples of the measured.

    The noise share makes ``PLAIN`` foretell the first values. The predicted
    gains are equal to them.
    """
    predicted = foretold
    predicted, measured = np.array(predicted), np.array(measured)
    noise = make_rng(5, system, seed).normal(0, 1, (400, len(measured)))
    same = np.tile(predicted, (400, 1))
    moved = measured + spread * noise
    return RunGains(
        system=system,
        seed_id=seed,
        groups=("any",) * len(measured),
        moments=400,
        excess=2.0 / (predicted + 1.0) - 1.0,
        point=CaseGains(predicted, measured, measured, measured),
        draws=CaseGains(same, moved, moved, moved),
    )


def test_gains_match_a_hand_calculation() -> None:
    """Four moments: a switch that helps, one that hurts, and two without.

    The mean predicted log errors are 1.5, 1.05, 3 and 3, so the fixed answer
    is repair 1. The names are repair 0, repair 0, repair 1 and "cannot tell"
    (0.1 apart, below log 1.25 = 0.22). The predicted gain is (1 + 0.5) / 4.
    The measured gain is (2 - 0.5) / 4.
    """
    guess = np.array(
        [[0.0, 1.0, 3, 3], [1.0, 1.5, 3, 3], [4.0, 0.8, 3, 3], [1.0, 0.9, 3, 3]]
    )
    error = np.array(
        [[0.0, 2.0, 3, 3], [1.5, 1.0, 3, 3], [4.0, 1.0, 3, 3], [0.0, 1.0, 3, 3]]
    )
    table = tabulate_cases(make_arrays(guess[:, None], error[:, None]))
    gains = compute_gains(table)
    # Tolerance: round-off of a few additions of numbers near 1.
    close = {"abs": 1e-14}
    assert gains.predicted[0] == pytest.approx(1.5 / 4, **close)
    assert gains.measured[0] == pytest.approx(1.5 / 4, **close)
    # Fixed means are 1.375 and 1.25, and the names leave 0 + 1.5 + 1 + 1.
    assert gains.over_best[0] == pytest.approx(1.25 - 3.5 / 4, **close)
    # Perfect names leave 0 + 1 + 1 + 0.
    assert gains.possible[0] == pytest.approx(1.25 - 2.0 / 4, **close)


def test_missing_predictions_get_the_fixed_answer() -> None:
    """A moment without a prediction adds no gain, and an empty case is NaN."""
    guess = np.tile([0.0, 1.0, 2.0, 3.0], (4, 2, 1))
    guess[2:, 0] = [1.0, 0.5, 2.0, 3.0]
    guess[3, 0, 1] = np.nan
    guess[:, 1] = np.nan
    error = np.tile([1.0, 0.0, 2.0, 3.0], (4, 2, 1))
    gains = compute_gains(tabulate_cases(make_arrays(guess, error)))
    # The known rows favor repair 0 (mean 1/3 against 5/6). Row 2 switches to
    # repair 1: 0.5 predicted and 1.0 measured, over all four moments.
    assert gains.predicted[0] == pytest.approx(0.5 / 4, abs=1e-14)
    assert gains.measured[0] == pytest.approx(1.0 / 4, abs=1e-14)
    assert np.isnan(gains.predicted[1]) and np.isnan(gains.measured[1])


def test_calibrated_predictions_foretell_the_gain() -> None:
    """If the guess is the mean log error, both gains agree on average.

    This is the law of total expectation, the reason for the method.
    """
    rng = make_rng(7, "worth-calibrated")
    n, scatter = 20_000, 0.5
    guess = rng.normal(0.0, 0.6, (n, 3, 4))
    error = guess + rng.normal(0.0, scatter, guess.shape)
    gains = compute_gains(tabulate_cases(make_arrays(guess, error)))
    # A moment adds the difference of two errors, so the standard error is at
    # most sqrt(2) * scatter / sqrt(n). Five of them bound all three cases.
    limit = 5 * np.sqrt(2) * scatter / np.sqrt(n)
    assert np.abs(gains.predicted - gains.measured).max() < limit
    assert gains.predicted.min() > 10 * limit


def test_resamples_spread_like_the_standard_error() -> None:
    """With independent moments the spread is that of a mean."""
    rng = make_rng(8, "worth-resamples")
    guess = np.tile([0.0, 1.0, 2.0, 3.0], (400, 1, 1))
    guess[::2, 0, :2] = [1.2, 0.0]
    error = rng.normal(size=guess.shape)
    table = tabulate_cases(make_arrays(guess, error))
    draws = resample_gains(table, 1000, 1, rng)
    # Here the fixed answer is repair 1 (0.5 against 0.6), and the odd rows
    # switch to repair 0. A resample can choose repair 0 instead, which only
    # changes the rows that switch.
    change, odd = error[:, 0, 1] - error[:, 0, 0], np.arange(400) % 2 == 1
    gap, other = np.where(odd, change, 0), np.where(odd, 0, -change)
    means = [compute_gains(table).measured[0], gap.mean()]
    assert means[0] == pytest.approx(means[1], abs=1e-14)
    low = min(gap.mean(), other.mean()) - 5 * max(gap.std(), other.std()) / 20
    high = max(gap.mean(), other.mean()) + 5 * max(gap.std(), other.std()) / 20
    assert draws.measured.shape == (1000, 1)
    assert low < draws.measured.min() and draws.measured.max() < high


def test_fit_recovers_a_known_line() -> None:
    """Gains on a line of the noise share give back the line and both means.

    With P = 2 s - 1, the gain 0.8 P - 0.05 is 1.6 s - 0.85.
    """
    predicted = np.array([0.6, 0.0, 0.1, np.nan])
    run = make_run(predicted, 0.8 * predicted - 0.05)
    assert run.alarm.tolist()[:3] == [False, True, True]
    fit = fit_forecast([run])
    # Round-off of a small least-squares problem.
    close = {"abs": 1e-12}
    assert fit.slope == pytest.approx(1.6, **close)
    assert fit.offset == pytest.approx(-0.85, **close)
    assert fit.predicted_slope == pytest.approx(0.8, **close)
    assert fit.predicted_offset == pytest.approx(-0.05, **close)
    assert fit.quiet == pytest.approx(0.43, **close)
    assert fit.alarmed == pytest.approx(-0.01, **close)


def test_good_forecasts_pass_and_useless_ones_fail() -> None:
    """F1 is minus the variance of the gains if the forecast is exact."""
    gains = [0.10, 0.02, -0.04, -0.08]
    good = make_run(gains, gains, 1e-3)
    bad = make_run(gains[::-1], gains, 1e-3)
    for run, verdict in ((good, "pass"), (bad, "fail")):
        cell = judge_worth([run], PLAIN)["runs"]["chua DEV-0"]["foretold"]
        assert cell["verdict"] == verdict
    cells = judge_worth([good], PLAIN)["runs"]["chua DEV-0"]
    # Round-off of the noise share and its inverse, times gains below 1.
    close = {"abs": 1e-14}
    assert cells["foretold"]["estimate"] == pytest.approx(
        -np.var(gains), **close
    )
    # The two averages of PLAIN are 0, and its other forecast is as good.
    assert cells["over_alarm"]["estimate"] == pytest.approx(
        -np.mean(np.square(gains)), **close
    )
    assert cells["over_predicted"]["estimate"] == pytest.approx(0.0, **close)


def test_the_limit_splits_the_cases_of_a_system() -> None:
    """Both seeds count together, and a case without a forecast is counted."""
    first = make_run([0.10, 0.01, np.nan], [0.06, -0.02, 9.0], 1e-3)
    second = make_run([0.05, 0.00], [0.02, 0.01], 1e-3, seed="DEV-1")
    other = make_run([0.0, 0.0], [0.1, 0.1], 1e-3, system="rossler")
    found = judge_worth([first, second, other], PLAIN)
    chua, rossler = found["systems"]["chua"], found["systems"]["rossler"]
    assert found["left_out"] == 1
    assert chua["worth_it"]["cases"] == chua["not_worth_it"]["cases"] == 2
    assert chua["worth_it"]["estimate"] == pytest.approx(0.04, abs=1e-15)
    assert chua["not_worth_it"]["estimate"] == pytest.approx(-0.005, abs=1e-15)
    assert chua["worth_it"]["verdict"] == "pass"
    assert chua["not_worth_it"]["verdict"] == "pass"
    # The record saw no gain, but the names gain 0.1, above the limit.
    assert 0.1 > WORTH
    assert rossler["not_worth_it"]["verdict"] == "fail"
    assert rossler["worth_it"]["verdict"] == "inconclusive"
    assert rossler["worth_it"]["reason"] == "no cases"


def test_bad_input_raises() -> None:
    """No runs, two equal runs, or one kind of case only."""
    run = make_run([0.1, 0.0], [0.1, 0.0])
    with pytest.raises(ValueError, match="distinct"):
        judge_worth([], PLAIN)
    with pytest.raises(ValueError, match="distinct"):
        judge_worth([run, run], PLAIN)
    with pytest.raises(ValueError, match="alarm"):
        fit_forecast([make_run([0.1], [0.1])])
