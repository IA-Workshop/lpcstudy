"""Fit and score the rules again under the doubled clip.

The oracle moments change the fitted weights of A2, one global weight for
each horizon, and of A5, the regime lookup. This is the *fitting channel*. The
test errors change the score of each rule. This is the *evaluation channel*.
The proxies, the A3 network, the regime tree, its assignment of draws to
regimes and the chosen number of regimes stay fixed. Each function first
makes sure that the original clip level gives the stored numbers again.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.blend.constant import global_weight
from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import RegimeMap, regime_weight
from lpcstudy.evaluation.moments import EnsembleMoments
from lpcstudy.records import Cell
from lpcstudy.sensitivity.error_clip.inputs import ClipInputs
from lpcstudy.sensitivity.error_clip.perturb import (
    STATE_RULES,
    clipped_draws,
    perturb_errors,
    perturb_moments,
    rule_state_mse,
)


class BaselineMismatch(Exception):
    """Signal that the recomputation does not give the stored weights or MSEs.

    This is a defect, not a finding. The block then reports "not_computed"
    with the reason.
    """


@dataclass(frozen=True)
class ClipCounts:
    """What the P2 clip changed in the arrays of one main cell.

    ``per_state`` holds the clipped draws per state of each oracle ensemble,
    ``draws`` the clipped draws per ensemble at ``H_ref``, and ``entries`` the
    clipped array entries per ensemble over every horizon.
    """

    per_state: dict[str, np.ndarray]
    draws: dict[str, int]
    entries: dict[str, int]

    @property
    def held_fixed_entries(self) -> int:
        """Clipped entries that feed the tree, A3 and Kaplan-Meier inputs."""
        return (
            self.entries["construction_oracle"]
            + self.entries["calibration_oracle"]
            + self.entries["calibration_eval"]
        )


@dataclass(frozen=True)
class Refit:
    """A2 and A5 refitted from the perturbed oracle moments.

    ``a2`` and ``a5`` are ``(original, perturbed)`` weight pairs on the oracle
    horizons, ``col`` is the ``H_ref`` column, ``empty`` marks the regimes
    without a calibration member, and ``empty_used`` is true if a test draw
    falls in one of them. ``test_moments`` are the perturbed test moments.
    """

    a2: tuple[np.ndarray, np.ndarray]
    a5: tuple[np.ndarray, np.ndarray]
    col: int
    regime_test: np.ndarray
    empty: np.ndarray
    empty_used: bool
    test_moments: EnsembleMoments

    @property
    def a2_shift(self) -> float:
        """Change of the A2 weight at ``H_ref`` (dimensionless)."""
        original, perturbed = self.a2
        return float(perturbed[self.col] - original[self.col])

    @property
    def a5_shift(self) -> float:
        """Largest change of an A5 weight at ``H_ref`` (dimensionless)."""
        original, perturbed = self.a5
        change = perturbed[:, self.col] - original[:, self.col]
        return float(np.max(np.abs(change)))


def count_clips(cell: Cell) -> ClipCounts:
    """Count the clipped draws and entries of the main cell.

    Raises
    ------
    BaselineMismatch
        If ``clip_sign_ref`` disagrees with ``handled`` in an evaluation set.
    """
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    ensembles = {
        "construction_oracle": con.moments,
        "calibration_oracle": cal.moments,
        "calibration_eval": cal.evals,
        "test_oracle": test.moments,
        "test_eval": test.evals,
    }
    draws = {}
    for name, ensemble in ensembles.items():
        draws[name] = int(clipped_draws(ensemble.handled).sum())
        if name.endswith("_eval") and draws[name] != int(
            np.abs(ensemble.clip_sign_ref).sum()
        ):
            raise BaselineMismatch(
                f"clip_sign_ref disagrees with handled in the {name} draws"
            )
    return ClipCounts(
        per_state={
            name: clipped_draws(ensemble.handled)
            for name, ensemble in ensembles.items()
            if name.endswith("_oracle")
        },
        draws=draws,
        entries={
            name: int(
                ensemble.clip_entries["error_clips_plp"]
                + ensemble.clip_entries["error_clips_nonfinite"]
            )
            for name, ensemble in ensembles.items()
        },
    )


def _regime_table(
    moments: EnsembleMoments, regimes: np.ndarray, fallback: np.ndarray
) -> np.ndarray:
    """Return the weights of ``calibrate_regimes``, one row per regime.

    ``regimes`` has one row per regime, true for the calibration draws in
    it. An empty regime keeps ``fallback``. The others get ``regime_weight``.
    """
    table = np.tile(fallback, (len(regimes), 1)).astype(float)
    for k, members in enumerate(regimes):
        if members.any():
            table[k] = regime_weight(moments, np.nonzero(members)[0])
    return table


def _regime_draws(
    inputs: ClipInputs, rmap: RegimeMap, split: str
) -> np.ndarray:
    """Return the regime of each evaluation draw of a split."""
    return rmap.assign(
        deployable_profile(
            inputs.cell.splits[split].evals,
            inputs.rules.proxies,
            inputs.cell.noise,
            inputs.config.steps_per_lyapunov,
        )
    )


def refit_weights(inputs: ClipInputs) -> Refit:
    """Refit A2 and A5 from the perturbed moments (the fitting channel).

    The tree and the regime assignment are held fixed. A regime with no
    calibration member takes the fallback A2' (the construction oracle).

    Raises
    ------
    BaselineMismatch
        If the unperturbed refit differs from the stored weights, or the empty
        regimes differ from those of the map.
    """
    rules, config = inputs.rules, inputs.config
    moments = {name: s.moments for name, s in inputs.cell.splits.items()}
    col = moments["construction"].at(config.reference_horizon)
    moments_2 = {
        name: perturb_moments(
            moments[name], col, config.n_oracle_draws, config.error_clip
        )
        for name in ("construction", "calibration", "test")
    }
    rmap = rules.regimes[rules.chosen_regimes]
    regime_cal = _regime_draws(inputs, rmap, "calibration")
    regime_test = _regime_draws(inputs, rmap, "test")
    members = np.array([regime_cal == k for k in range(rmap.n_regimes)])
    empty = np.array([not row.any() for row in members])
    if rmap.empty is not None and not np.array_equal(rmap.empty, empty):
        raise BaselineMismatch(
            "the empty regimes of the map disagree with the calibration "
            "assignment"
        )
    a2 = tuple(global_weight(m["construction"]) for m in (moments, moments_2))
    a5 = tuple(
        _regime_table(m["calibration"], members, fallback)
        for m, fallback in zip((moments, moments_2), a2)
    )
    if not (
        np.array_equal(a2[0], rules.global_weights)
        and np.array_equal(a5[0], rmap.weights)
    ):
        raise BaselineMismatch("baseline A2 or A5 weights not reproduced")
    return Refit(
        a2=a2,
        a5=a5,
        col=col,
        regime_test=regime_test,
        empty=empty,
        empty_used=bool(empty[regime_test].any()),
        test_moments=moments_2["test"],
    )


@dataclass(frozen=True)
class _TestDraws:
    """Hold the test errors at ``H_ref``, shape ``(n, E)`` (units of sigma_x).

    ``plp_2`` are the PLP errors under the doubled clip. ``clipped`` marks
    the draws with a clipped PLP error. ``column`` is the column of
    ``H_ref`` in the evaluation arrays.
    """

    cp: np.ndarray
    plp: np.ndarray
    plp_2: np.ndarray
    clipped: np.ndarray
    column: int


def _test_draws(inputs: ClipInputs) -> _TestDraws:
    """Return the test errors of the core cell at ``H_ref``."""
    evals = inputs.cell.splits["test"].evals
    column = int(
        np.nonzero(evals.horizons == inputs.config.reference_horizon)[0][0]
    )
    plp = evals.plp_err[:, :, column]
    return _TestDraws(
        evals.cp_err[:, :, column],
        plp,
        perturb_errors(plp, evals.clip_sign_ref, inputs.config.error_clip),
        evals.clip_sign_ref != 0,
        column,
    )


def _require_baseline(
    inputs: ClipInputs, refit: Refit, draws: _TestDraws
) -> None:
    """Raise if the original clip level does not give the stored numbers.

    Raises
    ------
    BaselineMismatch
        If the original weights or MSE at ``H_ref`` are not reproduced.
    """
    weights = {r: inputs.weights[r][:, :, draws.column] for r in STATE_RULES}
    a2, a5 = refit.a2[0][refit.col], refit.a5[0][refit.regime_test, refit.col]
    if not (
        np.array_equal(weights["A5"], a5)
        and np.array_equal(weights["A2"], np.broadcast_to(a2, draws.plp.shape))
        and all(
            np.array_equal(
                rule_state_mse(weights[r], draws.cp, draws.plp),
                inputs.scores[r].state_mse_ref,
            )
            for r in STATE_RULES
        )
    ):
        raise BaselineMismatch(
            "baseline A2/A5 weights or per-state MSE at H_ref not reproduced"
        )


def _clipped_share(weight: np.ndarray, draws: _TestDraws) -> float | None:
    """Return the share of the squared error on draws with a clipped error.

    ``weight`` is the original weight of a rule. The share shows where the
    error is. For A0 it is the share of the CP squared error: only its
    change under the doubled clip is 0. The result is None for no error.
    """
    squared = (weight * draws.cp + (1 - weight) * draws.plp) ** 2
    if not squared.sum() > 0:
        return None
    return float(squared[draws.clipped].sum() / squared.sum())


def rescore_rules(
    inputs: ClipInputs, refit: Refit
) -> tuple[dict[str, np.ndarray], dict[str, float | None]]:
    """Return the perturbed MSE of each state and rule (evaluation channel).

    The second item is the share of the test squared error at ``H_ref`` that
    the clipped draws carry, per rule.

    Raises
    ------
    BaselineMismatch
        If the original weights or MSE at ``H_ref`` are not reproduced.
    """
    draws = _test_draws(inputs)
    _require_baseline(inputs, refit, draws)
    weights = {r: inputs.weights[r][:, :, draws.column] for r in STATE_RULES}
    shares = {
        r: _clipped_share(weights[r], draws)
        for r in ("A0", "A1", "A2", "A3", "A4", "A5")
    }
    weights["A2"] = np.broadcast_to(refit.a2[1][refit.col], draws.plp.shape)
    weights["A5"] = refit.a5[1][refit.regime_test, refit.col]
    mse_2 = {
        r: rule_state_mse(weights[r], draws.cp, draws.plp_2)
        for r in STATE_RULES
    }
    return mse_2, shares


def check_invariant_weights(refit: Refit) -> None:
    """Check P-c of Amendment 1 where H3a is reported as exactly invariant.

    With no clipped entry feeding A5 or the Kaplan-Meier order, the A5 weights
    at ``H_ref`` that H3a reads must be bitwise unchanged. The row of an empty
    regime matters only if a test draw falls in one. A failure is a defect, not
    a finding.
    """
    rows = ~refit.empty | refit.empty_used
    original, perturbed = (a5[rows, refit.col] for a5 in refit.a5)
    if not np.array_equal(perturbed, original):
        raise BaselineMismatch(
            "P-c failed: the A5 weights at H_ref changed although no "
            "clipped entry feeds H3a (defect)"
        )
