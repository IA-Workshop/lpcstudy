"""Test H1d: the estimated conditions follow their exact values."""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import H1_LEVEL
from lpcstudy.records import Cell, FittedRules
from lpcstudy.statistics.bootstrap import block_bootstrap_counted
from lpcstudy.statistics.correlation import spearman
from lpcstudy.statistics.verdicts import combine_verdicts, criterion_verdict

# H1d band [0.7, inf) on each Spearman correlation, closed (dimensionless).
H1D_BAND = (0.7, float("inf"))


# H1d pairs with a verdict: the two seeds and the growth rate.
H1D_TESTED = ("analog_seed", "estimation_seed", "growth")


# H1d pairs that are only reported: noise sensitivity N-hat against N.
H1D_REPORTED = ("nhat",)


def h1d_correlations(
    pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    system: str,
    config: StudyConfig,
) -> dict:
    """Return the Spearman correlation of each proxy with its oracle (H1d).

    A *proxy* is a quantity that the deployed rule computes from the data.
    Its *oracle* is the true value, which only the study knows. The Spearman
    correlation is the correlation of the ranks, so it measures how well the
    proxy orders the states. Each pair has a 95 % percentile interval from the
    moving-block bootstrap, with the resamples and block length of ``config``
    (2000 and 5 in the study). The generator is ``make_rng(config.seed,
    system, "bootstrap", "H1d", name)``.

    The lower bound of each tested pair (``analog_seed``,
    ``estimation_seed``, ``growth``) must be in ``[0.7, inf)``, closed (v3,
    section 2). The verdict is ``combine_verdicts`` of the three. The pair
    ``nhat`` (N-hat against N) has an interval and no verdict (v3, sections 2
    and 8). Each pair loses only its own non-finite states, which are counted.
    Thus missing values of a reported pair never remove states of a tested
    pair. A pair with fewer than ``verdicts.MIN_STATES`` (50) states, or with
    a correlation that cannot be computed, is inconclusive. The failure rule
    applies to the resamples.

    Parameters
    ----------
    pairs : dict[str, tuple[np.ndarray, np.ndarray]]
        ``(proxy, oracle)`` for each name. The names are exactly
        ``analog_seed``, ``estimation_seed``, ``growth`` and ``nhat``. The
        arrays are 1-D, of equal length, in time order.
    system : str
        System name, a label of the generator.
    config : StudyConfig
        Study configuration: bootstrap settings and master seed.

    Returns
    -------
    dict
        ``rows``: for each name, ``spearman``, ``interval``,
        ``n_failed_resamples``, ``n_states`` and ``n_excluded_nonfinite``, and
        for a tested pair also ``verdict`` and ``reason``. Also ``threshold``
        0.7, ``level``, ``n_states`` (the smallest of the tested pairs),
        ``n_excluded_nonfinite`` (the largest of the tested pairs),
        ``verdict``, ``reason`` and ``pass``.

    Raises
    ------
    ValueError
        If the names are not the four above, or a pair is not two 1-D arrays
        of equal length.
    """
    if set(pairs) != {*H1D_TESTED, *H1D_REPORTED}:
        raise ValueError(
            f"pairs must be exactly {[*H1D_TESTED, *H1D_REPORTED]}; "
            f"got {sorted(pairs)}"
        )
    rows: dict = {}
    for name in (*H1D_TESTED, *H1D_REPORTED):
        proxy, oracle = (np.asarray(v, dtype=float) for v in pairs[name])
        if proxy.ndim != 1 or proxy.shape != oracle.shape:
            raise ValueError(
                f"{name}: need two 1-D arrays of equal length; got "
                f"{proxy.shape} and {oracle.shape}"
            )
        keep = np.isfinite(proxy) & np.isfinite(oracle)
        a_values, b_values = proxy[keep], oracle[keep]
        n_states = len(a_values)
        if n_states >= 2:
            interval = block_bootstrap_counted(
                lambda idx: spearman(a_values[idx], b_values[idx]),
                n_states,
                config.bootstrap_resamples,
                config.bootstrap_block,
                make_rng(config.seed, system, "bootstrap", "H1d", name),
                H1_LEVEL,
            )
            est, lo, hi, n_failed = (
                interval.estimate,
                interval.lower,
                interval.upper,
                interval.n_failed,
            )
        else:
            est = lo = hi = float("nan")
            n_failed = 0
        rows[name] = {
            "spearman": est,
            "interval": [lo, hi],
            "n_failed_resamples": int(n_failed),
            "n_states": int(n_states),
            "n_excluded_nonfinite": int(len(proxy) - n_states),
        }
        if name in H1D_TESTED:
            rows[name]["verdict"], rows[name]["reason"] = criterion_verdict(
                est, lo, hi, H1D_BAND, n_states=n_states
            )
    tested = [rows[name] for name in H1D_TESTED]
    verdict = combine_verdicts(row["verdict"] for row in tested)
    reason = (
        "; ".join(
            f"{name}: {rows[name]['reason']}"
            for name in H1D_TESTED
            if rows[name]["verdict"] == "inconclusive"
        )
        if verdict == "inconclusive"
        else None
    )
    return {
        "rows": rows,
        "threshold": H1D_BAND[0],
        "level": H1_LEVEL,
        "n_states": min(row["n_states"] for row in tested),
        "n_excluded_nonfinite": max(
            row["n_excluded_nonfinite"] for row in tested
        ),
        "verdict": verdict,
        "reason": reason,
        "pass": bool(verdict == "pass"),
    }


def h1d_proxies(cell: Cell, rules: FittedRules, config: StudyConfig) -> dict:
    """Test H1d: the deployable estimates track their exact values.

    H1d is "Deployable estimates of recurrence, observability and
    instability track their exact values" (v3, section 2).

    The lower bound of each Spearman interval must reach 0.7. The tested pairs
    use the first evaluation draw: (eps-hat, eps_s), (delta-hat, delta) and
    (Lambda-hat, Lambda-bar). Two values are only reported. (N-hat, N) has an
    interval and no verdict. The Spearman correlation of the PLP seed with
    ``rho nu`` is a plain number. See :func:`h1d_correlations`.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the seed proxies.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The result of :func:`h1d_correlations` plus
        ``estimation_seed_vs_cramer_rao``.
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
