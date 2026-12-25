"""Compute the bound of Theorem P2(c) on the noise sensitivity, state by state.

``x`` is a clean query, and ``X_1`` its nearest library vector at distance
``r1``. The second distance is ``r2``, and ``Delta = r2 - r1``. A noisy draw
``q_r = x + eta_r`` retrieves the vector ``Y_r``. With the noise level ``rho``,
the dimension ``D`` and means over the ``M`` draws, the terms are:

* ``A_M = mean ||Y_r - X_1||^2 / (rho^2 D)``,
* ``B_M = 4 mean (r1 + ||eta_r||)^2 1{||eta_r|| >= Delta/2} / (rho^2 D)``.

In exact arithmetic, the noise sensitivity ``N_M`` obeys ``N_M^2 <= A_M <=
B_M`` for each state and each ``M``. This follows from the Huygens identity,
the triangle inequality of each draw and P2(a). See v3, section 3, and Methods
v2, section M5. A violation is a defect of the code, never a mark.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special

from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.threads import worker_count

P2C_KAPPA: float = 1e-13
"""Relative slack on the distance relations of the k-d tree (dimensionless).

It is about 450 unit round-offs. It is 22 times the first-order bound
``20 u (r2 + ||eta||)`` on the round-off of a computed ``Delta``.
It is not a tolerance to tune.
"""

UNIT_ROUNDOFF: float = 2.0**-53
"""Unit round-off ``u`` of IEEE float64, for the bound ``tau_N``."""

# Text of the "kind" field of the P2(c) block.
P2C_KIND: str = (
    "verification check (NVVUQ.14, v3 Theorem P2(c)); not a hypothesis test; "
    "no verdict; not in the validation gate"
)

# Text of the "form" field of the P2(c) block: the inequality chain that the
# check tests.
P2C_FORM: str = (
    "N_M^2 <= A_M <= B_M on the same M draws (the empirical law of the draws "
    "is a law of eta, so P2(c) holds for it exactly); the population form "
    "B_inf and z_B are report-only"
)


def check_p2_bound(
    library: AnalogLibrary,
    cleans: dict[str, np.ndarray],
    unit_noises: dict[str, np.ndarray],
    noise: float,
    noise_sens: dict[str, np.ndarray] | None = None,
) -> dict:
    """Build the P2(c) verification block for several splits of one cell.

    The result is :func:`p2_bound_summary` of the pooled splits, plus
    ``splits`` (states per split) and ``same_draws_identical``.

    Parameters
    ----------
    cleans, unit_noises : dict[str, np.ndarray]
        For each split, the clean query vectors ``(n, D)`` (units of sigma_x)
        and the standard-normal oracle noise ``(n, M, D)`` of the cell.
    noise : float
        Query noise level ``rho`` (fraction of sigma_x).
    noise_sens : dict[str, np.ndarray], optional
        The noise sensitivity of the cell for each split.
        ``same_draws_identical`` tells if ``N_M`` is bitwise equal to it, which
        shows that the draws are the same. It is None without this argument.
    """
    parts = {
        name: p2_bound_terms(library, cleans[name], unit_noises[name], noise)
        for name in cleans
    }
    first = next(iter(unit_noises.values()))
    identical = None
    if noise_sens is not None:
        identical = all(
            np.array_equal(part["n_m"], noise_sens[name])
            for name, part in parts.items()
        )
    return {
        **p2_bound_summary(
            pool_terms(list(parts.values())),
            noise,
            first.shape[1],
            first.shape[2],
        ),
        "splits": {name: int(len(part["r1"])) for name, part in parts.items()},
        "same_draws_identical": identical,
    }


def chi_tail_moment(
    order: int | float, threshold: float | np.ndarray, dim: int
) -> float | np.ndarray:
    """Return ``E[chi_D^j 1{chi_D >= t}]`` in closed form (dimensionless).

    ``chi_D`` is the length of a standard normal vector in ``D`` dimensions. The
    substitution ``s = c^2 / 2`` in its density gives ``2^(j/2) Gamma((D+j)/2) /
    Gamma(D/2) * Q((D+j)/2, t^2/2)``, where ``Q`` is the regularized upper
    incomplete gamma function.

    Parameters
    ----------
    order : int or float
        Moment order ``j``.
    threshold : float or np.ndarray
        Lower limit ``t >= 0`` of the chi variable (dimensionless).
    dim : int
        Degrees of freedom ``D``.
    """
    return (
        2.0 ** (order / 2)
        * special.poch(dim / 2, order / 2)
        * special.gammaincc((dim + order) / 2, np.asarray(threshold) ** 2 / 2)
    )


def p2_bound_population(
    r1: np.ndarray, delta: np.ndarray, noise: float, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the population bound ``B_inf`` of P2(c) and a term variance.

    ``B_inf`` is ``B_M`` for infinitely many draws, so ``||eta|| / rho`` has the
    chi distribution. The second array is the variance ``Var(b_r)`` of the term
    of one draw, so ``Var(B_M) = Var(b_r) / M``. It is a difference of two
    terms, and it loses digits if it is small. Only a sum over states uses it.

    Parameters
    ----------
    r1, delta : np.ndarray
        For each state, the distance ``r1`` and the gap ``Delta >= 0`` (units of
        sigma_x).
    noise : float
        Noise level ``rho`` (fraction of sigma_x).
    dim : int
        Delay dimension ``D``.
    """
    tail = delta / (2.0 * noise)
    moments = [chi_tail_moment(k, tail, dim) for k in range(5)]
    # The first and second moments of (r1 + ||eta||)^2 over the tail.
    first = (
        r1**2 * moments[0] + 2 * r1 * noise * moments[1] + noise**2 * moments[2]
    )
    second = sum(
        special.comb(4, k) * r1 ** (4 - k) * noise**k * moments[k]
        for k in range(5)
    )
    scale = 4.0 / (noise**2 * dim)
    return scale * first, scale**2 * (second - first**2)


def p2_bound_terms(
    library: AnalogLibrary,
    clean: np.ndarray,
    unit_noise: np.ndarray,
    noise: float,
) -> dict[str, np.ndarray]:
    """Compute the terms of Theorem P2(c) for a set of states.

    The arrays have one value per state: the distances ``r1``, ``r2`` and
    ``delta``, the bounds (:func:`_bounds`), the counts of draws
    (:func:`_draw_counts`) and the failures (:func:`_failures`).

    Parameters
    ----------
    library : AnalogLibrary
        The library, a fixed set of noisy vectors.
    clean, unit_noise : np.ndarray
        Clean query vectors ``(n, D)`` (units of sigma_x), and standard-normal
        query noise ``(n, M, D)``.
    noise : float
        Query noise level ``rho > 0`` (fraction of sigma_x).
    """
    _check_queries(library, clean, unit_noise, noise)
    draws = _retrieve(library, clean, noise * unit_noise)
    bounds = _bounds(draws, noise)
    counts = _draw_counts(draws)
    return {
        "r1": draws.r1,
        "r2": draws.r2,
        "delta": draws.delta,
        **bounds,
        **counts,
        **_failures(bounds, counts),
    }


def _check_queries(
    library: AnalogLibrary,
    clean: np.ndarray,
    unit_noise: np.ndarray,
    noise: float,
) -> None:
    """Refuse shapes that disagree, no noise, or fewer than two vectors."""
    data = library.tree.data
    if (
        unit_noise.ndim != 3
        or clean.ndim != 2
        or len(clean) != len(unit_noise)
        or unit_noise.shape[2] != clean.shape[1]
        or data.shape[1] != clean.shape[1]
    ):
        raise ValueError(
            f"shapes disagree: clean {clean.shape}, "
            f"unit_noise {unit_noise.shape}, library vectors {data.shape}"
        )
    if not noise > 0:
        raise ValueError(f"noise must be positive, got {noise}")
    if len(data) < 2:
        raise ValueError("P2(c) needs a library of at least two vectors")


@dataclass(frozen=True)
class _Retrieval:
    """Hold the distances of one set of queries (units of sigma_x).

    Attributes
    ----------
    r1, r2 : np.ndarray
        Two smallest distances of each clean query, shape ``(n,)``.
    r1_direct : np.ndarray
        Distance to ``X_1`` from the vectors, a check of ``r1``.
    eta, dist_nearest, dist_query, dist_tree : np.ndarray
        Lengths of ``q_r - x``, ``Y_r - X_1`` and ``q_r - Y_r``, and the last
        one as the tree gives it, shape ``(n, M)``.
    switched : np.ndarray
        True if ``Y_r`` is not ``X_1``, shape ``(n, M)``.
    nearest, retrieved : np.ndarray
        ``X_1``, shape ``(n, D)``, and ``Y_r``, shape ``(n, M, D)``.
    """

    r1: np.ndarray
    r2: np.ndarray
    r1_direct: np.ndarray
    eta: np.ndarray
    dist_nearest: np.ndarray
    dist_query: np.ndarray
    dist_tree: np.ndarray
    switched: np.ndarray
    nearest: np.ndarray
    retrieved: np.ndarray

    @property
    def delta(self) -> np.ndarray:
        """Return the gap ``Delta`` between the two smallest distances."""
        return self.r2 - self.r1

    @property
    def half_gap(self) -> np.ndarray:
        """Return ``Delta / 2``, the threshold of P2(a), shape ``(n, 1)``."""
        return self.delta[:, None] / 2

    @property
    def reach(self) -> np.ndarray:
        """Return ``r1 + ||eta_r||``, shape ``(n, M)``."""
        return self.r1[:, None] + self.eta

    @property
    def slack(self) -> np.ndarray:
        """Return the round-off margin of the threshold, shape ``(n, M)``."""
        return P2C_KAPPA * (self.r2[:, None] + self.eta)


def _retrieve(
    library: AnalogLibrary, clean: np.ndarray, shifts: np.ndarray
) -> _Retrieval:
    """Retrieve the analog of each noisy query, as ``forecast_draws`` does.

    ``X_1`` comes directly from the tree, not through ``analog_vectors``, and
    ``eta_r`` comes from the queried array. Thus the checks can detect an
    indexing defect. ``shifts`` is the noise in units of sigma_x.
    """
    dist, position = library.tree.query(clean, k=2, workers=worker_count())
    nearest = library.tree.data[position[:, 0]]
    queries = clean[:, None, :] + shifts
    index, dist_tree = library.query(queries.reshape(-1, clean.shape[1]), 1)
    retrieved = library.analog_vectors(index).reshape(queries.shape)
    per_draw = queries.shape[:2]
    first = library.indices[position[:, 0]]
    return _Retrieval(
        r1=dist[:, 0],
        r2=dist[:, 1],
        r1_direct=np.linalg.norm(clean - nearest, axis=-1),
        eta=np.linalg.norm(queries - clean[:, None, :], axis=-1),
        dist_nearest=np.linalg.norm(retrieved - nearest[:, None, :], axis=-1),
        dist_query=np.linalg.norm(queries - retrieved, axis=-1),
        dist_tree=dist_tree.reshape(per_draw),
        switched=index.reshape(per_draw) != first[:, None],
        nearest=nearest,
        retrieved=retrieved,
    )


def _bounds(draws: _Retrieval, noise: float) -> dict[str, np.ndarray]:
    """Return ``N_M`` and the terms that bound it (dimensionless).

    ``b_sw`` is ``B_M`` with the indicator "``Y_r`` is not ``X_1``", only
    reported. ``b_plus`` is ``B_M`` with a threshold that is lower by the
    slack, so it is safe against round-off, and the check uses it. ``tau`` is
    the round-off bound of ``N_M``, and ``center`` is ``||mean Y_r - X_1||^2 /
    (rho^2 D)``. ``max_ratio`` is the largest ``||Y_r - X_1|| / (2 (r1 +
    ||eta_r||))``. It raises ``FloatingPointError`` for a zero denominator, so
    there is no silent inf.
    """
    _, n_draws, dim = draws.retrieved.shape
    scale = 1.0 / (noise**2 * dim)
    squared = draws.reach**2
    bound = lambda chosen: 4 * scale * np.mean(squared * chosen, axis=-1)
    largest = np.abs(draws.retrieved).max(axis=(1, 2))
    offset = draws.retrieved.mean(axis=1) - draws.nearest
    with np.errstate(divide="raise", invalid="raise"):
        max_ratio = (draws.dist_nearest / (2 * draws.reach)).max(axis=1)
    return {
        "n_m": retrieval_spread(draws.retrieved, noise),
        "a_m": scale * np.mean(draws.dist_nearest**2, axis=-1),
        "b_m": bound(draws.eta >= draws.half_gap),
        "b_sw": bound(draws.switched),
        "b_plus": bound(draws.eta >= draws.half_gap - draws.slack),
        "tau": n_draws * UNIT_ROUNDOFF * largest / noise,
        "center": scale * np.sum(offset**2, axis=-1),
        "max_ratio": max_ratio,
        "eta_sq": np.sum(draws.eta**2, axis=1),
    }


def _draw_counts(draws: _Retrieval) -> dict[str, np.ndarray]:
    """Count the draws of each state that switch or fail a relation.

    ``n_switch`` counts the draws that retrieve another vector, and ``n_band``
    those within the slack of the threshold. The other three count failures:
    of P2(a), of the triangle inequality, and of the distances of the tree
    against the distances from the vectors.
    """
    larger = np.maximum(draws.dist_query, draws.dist_tree)
    tree_differs = np.abs(draws.dist_query - draws.dist_tree)
    clean_differs = np.abs(draws.r1_direct - draws.r1) > P2C_KAPPA * draws.r1
    too_far = draws.dist_nearest > 2 * draws.reach * (1 + P2C_KAPPA)
    below = draws.eta < draws.half_gap - draws.slack
    near = np.abs(draws.eta - draws.half_gap) <= draws.slack
    return {
        "n_switch": draws.switched.sum(axis=1),
        "n_p2a": (draws.switched & below).sum(axis=1),
        "n_triangle": too_far.sum(axis=1),
        "n_consistency": (tree_differs > P2C_KAPPA * larger).sum(axis=1)
        + clean_differs,
        "n_band": near.sum(axis=1),
    }


def _failures(
    bounds: dict[str, np.ndarray], counts: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Return which states fail the chain, the main inequality or a count."""
    n_squared, tau_squared = bounds["n_m"] ** 2, bounds["tau"] ** 2
    a_m, b_plus = bounds["a_m"], bounds["b_plus"]
    fails = {
        "fail_n_le_a": n_squared > a_m * (1 + P2C_KAPPA) + tau_squared,
        "fail_a_le_b": a_m > b_plus * (1 + 4 * P2C_KAPPA),
        "fail_headline": n_squared > b_plus * (1 + 5 * P2C_KAPPA) + tau_squared,
    }
    counted = [
        counts[name] > 0 for name in ("n_p2a", "n_triangle", "n_consistency")
    ]
    return {
        **fails,
        "violation": np.logical_or.reduce([*fails.values(), *counted]),
    }


def pool_terms(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join the arrays of several ``p2_bound_terms`` results, key by key."""
    return {
        key: np.concatenate([part[key] for part in parts]) for key in parts[0]
    }


def p2_bound_summary(
    terms: dict[str, np.ndarray], noise: float, n_draws: int, dim: int
) -> dict:
    """Summarize pooled ``p2_bound_terms`` as numbers ready for JSON.

    ``n_violations`` counts the states that fail the main inequality or an
    item of the chain. ``n_ties`` counts the states with a gap that the check
    cannot tell from a tie (the bound holds for ties). ``n_band_draws`` counts
    the draws within the slack of the threshold, about 1e-12 of all draws.
    ``noise_second_moment`` is the mean of ``||eta||^2 / (D rho^2)``.

    Parameters
    ----------
    noise : float
        Query noise level ``rho`` (fraction of sigma_x).
    n_draws, dim : int
        Draws ``M`` for each state, and delay dimension ``D``.
    """
    n_states = len(terms["r1"])
    n_values = n_states * n_draws * dim
    return {
        "kind": P2C_KIND,
        "form": P2C_FORM,
        "n_states": int(n_states),
        "n_violations": int(terms["violation"].sum()),
        "fraction_violations": float(terms["violation"].mean()),
        "n_headline_violations": int(terms["fail_headline"].sum()),
        "n_chain_violations": {
            "N_le_A": int(terms["fail_n_le_a"].sum()),
            "A_le_B": int(terms["fail_a_le_b"].sum()),
            "p2a": int((terms["n_p2a"] > 0).sum()),
            "triangle": int((terms["n_triangle"] > 0).sum()),
            "consistency": int((terms["n_consistency"] > 0).sum()),
        },
        "n_switching_states": int((terms["n_switch"] > 0).sum()),
        "fraction_switching_draws": float(
            terms["n_switch"].sum() / (n_states * n_draws)
        ),
        "n_zero_bound_states": int((~(terms["b_m"] > 0)).sum()),
        "n_ties": int((terms["delta"] <= P2C_KAPPA * terms["r2"]).sum()),
        "n_band_draws": int(terms["n_band"].sum()),
        "tightness": _tightness(terms),
        "population": _population(terms, noise, n_draws, dim),
        "noise_second_moment": {
            "value": float(terms["eta_sq"].sum() / (n_values * noise**2)),
            "se": float(np.sqrt(2.0 / n_values)),
        },
        "tolerances": {
            "kappa": P2C_KAPPA,
            "tau_N": "M u max|Y| / rho per state, u = 2**-53",
            "tau_N_max": float(terms["tau"].max()),
        },
    }


def _tightness(terms: dict[str, np.ndarray]) -> dict:
    """Return how close ``N`` is to the bound, and where it loses.

    ``N / sqrt(B_M)`` is over the states with ``B_M > 0``. The three medians
    are over the switching states with ``A > 0`` and ``B > 0``.
    """
    positive = terms["b_m"] > 0
    chosen = (terms["n_switch"] > 0) & positive & (terms["a_m"] > 0)
    n, a, b, b_sw = (terms[k][chosen] for k in ("n_m", "a_m", "b_m", "b_sw"))
    return {
        "N_over_sqrt_B": _spread(
            terms["n_m"][positive] / np.sqrt(terms["b_m"][positive])
        ),
        "median_N2_over_A": _spread(n**2 / a)["median"],
        "median_A_over_Bsw": _spread(a / b_sw)["median"],
        "median_Bsw_over_B": _spread(b_sw / b)["median"],
        "n_ratio_states": int(chosen.sum()),
    }


def _spread(values: np.ndarray) -> dict:
    """Return the median, 90th percentile, maximum and count of ``values``.

    The statistics are None if ``values`` is empty.
    """
    if len(values) == 0:
        return {"n_states": 0, "median": None, "p90": None, "max": None}
    return {
        "n_states": int(len(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(np.max(values)),
    }


def _population(
    terms: dict[str, np.ndarray], noise: float, n_draws: int, dim: int
) -> dict:
    """Compare the sums over states with the population bound ``B_inf``.

    ``z_B`` is the deviation of ``sum B_M`` in standard errors. A value is None
    if its denominator is not positive. No count per state is against
    ``B_inf``, because it has no pass or fail meaning.
    """
    b_inf, variance = p2_bound_population(
        terms["r1"], terms["delta"], noise, dim
    )
    total, total_var = float(b_inf.sum()), float(variance.sum())
    ratio = z_score = None
    if total > 0:
        ratio = float(np.sum(terms["n_m"] ** 2) / total)
    if total_var > 0:
        deviation = terms["b_m"].sum() - total
        z_score = float(deviation / np.sqrt(total_var / n_draws))
    return {"sum_ratio_inf": ratio, "z_B": z_score}
