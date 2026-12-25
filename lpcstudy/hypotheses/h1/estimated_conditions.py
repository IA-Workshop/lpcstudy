"""Test H1d: the estimated conditions follow their exact values.

A *proxy* is a quantity that the deployed rule computes from the data. Its
*oracle* is the true value, which only the study knows. The Spearman
correlation is the correlation of the ranks, so it measures how well a proxy
orders the states.
"""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import (
    H1_LEVEL,
    combined_decision,
    counted_interval,
)
from lpcstudy.records import Cell, FittedRules
from lpcstudy.statistics.correlation import spearman
from lpcstudy.statistics.verdicts import criterion_verdict

# H1d band [0.7, inf) on each Spearman correlation, closed (dimensionless).
H1D_BAND = (0.7, float("inf"))


# H1d pairs with a verdict: the two seeds and the growth rate.
H1D_TESTED = ("analog_seed", "estimation_seed", "growth")


# H1d pairs that are only reported: noise sensitivity N-hat against N.
H1D_REPORTED = ("nhat",)


def h1d_proxies(cell: Cell, rules: FittedRules, config: StudyConfig) -> dict:
    """Test H1d: the deployable estimates track their exact values.

    H1d is "Deployable estimates of recurrence, observability and instability
    track their exact values" (v3, section 2). The tested pairs use the first
    evaluation draw: (eps-hat, eps_s), (delta-hat, delta) and (Lambda-hat,
    Lambda-bar).

    Returns
    -------
    dict
        The result of :func:`h1d_correlations`, plus
        ``estimation_seed_vs_cramer_rao``: the Spearman correlation of the PLP
        seed with ``rho nu``, a plain number that is only reported.
    """
    split = cell.splits["test"]
    ev, m, o = split.evals, split.moments, cell.oracles["test"]
    eps_hat, delta_hat = rules.proxies.seeds(ev, cell.noise)
    pairs = {
        "analog_seed": (eps_hat[:, 0], m.analog_seed),
        "estimation_seed": (delta_hat[:, 0], m.est_seed),
        "growth": (ev.growth_proxy[:, 0], o.growth),
        "nhat": (ev.noise_sens[:, 0], m.noise_sens),
    }
    out = h1d_correlations(pairs, cell.system, config)
    out["estimation_seed_vs_cramer_rao"] = spearman(
        m.est_seed, cell.noise * o.nu
    )
    return out


def h1d_correlations(
    pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    system: str,
    config: StudyConfig,
) -> dict:
    """Return the Spearman correlation of each proxy with its oracle (H1d).

    The lower bound of each tested pair must be in ``[0.7, inf)``, closed (v3,
    section 2). The pair ``nhat`` has no verdict (v3, sections 2 and 8). The
    top level gives the fewest states and the most exclusions of the tested
    pairs.

    Parameters
    ----------
    pairs : dict[str, tuple[np.ndarray, np.ndarray]]
        ``(proxy, oracle)`` for each name of ``H1D_TESTED`` and
        ``H1D_REPORTED``: 1-D arrays of equal length, in time order.

    Raises
    ------
    ValueError
        If the names are not those, or a pair is not two equal 1-D arrays.
    """
    if set(pairs) != {*H1D_TESTED, *H1D_REPORTED}:
        raise ValueError(
            f"pairs must be exactly {[*H1D_TESTED, *H1D_REPORTED]}; "
            f"got {sorted(pairs)}"
        )
    rows = {}
    for name in (*H1D_TESTED, *H1D_REPORTED):
        rng = make_rng(config.seed, system, "bootstrap", "H1d", name)
        rows[name] = _correlation_row(
            _as_vectors(name, pairs[name]), config, rng
        )
        if name in H1D_TESTED:
            rows[name].update(_row_verdict(rows[name]))
    tested = {name: rows[name] for name in H1D_TESTED}
    return {
        "rows": rows,
        "threshold": H1D_BAND[0],
        "level": H1_LEVEL,
        "n_states": min(row["n_states"] for row in tested.values()),
        "n_excluded_nonfinite": max(
            row["n_excluded_nonfinite"] for row in tested.values()
        ),
        **combined_decision(
            {
                name: (row["verdict"], row["reason"])
                for name, row in tested.items()
            }
        ),
    }


def _as_vectors(
    name: str, pair: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pair as two float arrays, and refuse unequal shapes."""
    proxy, oracle = (np.asarray(v, dtype=float) for v in pair)
    if proxy.ndim != 1 or proxy.shape != oracle.shape:
        raise ValueError(
            f"{name}: need two 1-D arrays of equal length; got "
            f"{proxy.shape} and {oracle.shape}"
        )
    return proxy, oracle


def _correlation_row(
    pair: tuple[np.ndarray, np.ndarray],
    config: StudyConfig,
    rng: np.random.Generator,
) -> dict:
    """Return the correlation of one pair, with its interval and counts.

    Each pair loses only its own non-finite states, which are counted. Thus
    missing values of a reported pair never remove states of a tested pair.
    Fewer than two states give NaN.
    """
    keep = np.isfinite(pair[0]) & np.isfinite(pair[1])
    proxy, oracle = pair[0][keep], pair[1][keep]
    estimate = lower = upper = float("nan")
    n_failed = 0
    if len(proxy) >= 2:
        boot = counted_interval(
            config,
            lambda idx: spearman(proxy[idx], oracle[idx]),
            len(proxy),
            rng,
        )
        estimate, lower, upper = boot.estimate, boot.lower, boot.upper
        n_failed = boot.n_failed
    return {
        "spearman": estimate,
        "interval": [lower, upper],
        "n_failed_resamples": int(n_failed),
        "n_states": int(len(proxy)),
        "n_excluded_nonfinite": int(len(keep) - len(proxy)),
    }


def _row_verdict(row: dict) -> dict:
    """Return the verdict and the reason of a tested pair."""
    verdict, reason = criterion_verdict(
        row["spearman"], *row["interval"], H1D_BAND, n_states=row["n_states"]
    )
    return {"verdict": verdict, "reason": reason}
