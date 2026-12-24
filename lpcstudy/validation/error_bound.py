"""Compute the bound of Theorem P2(c) on the physics error."""

from __future__ import annotations

import numpy as np
from scipy import special

from lpc.forecast.analog import AnalogLibrary, retrieval_spread
from lpc.threads import worker_count

# Verification of Theorem P2(c): the noise sensitivity N against the bound,
# state by state. It is not a hypothesis test and not part of the gate. It
# is for reports only: a violation is a defect, never a mark.
P2C_KAPPA: float = 1e-13
"""Relative slack on the distance relations of the k-d tree (dimensionless).

It is about 450 unit round-offs. It is 22 times the first-order bound
``20 u (r2 + ||eta||)`` on the round-off of a computed ``Delta``.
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


def chi_tail_moment(
    order: int | float, threshold: float | np.ndarray, dim: int
) -> float | np.ndarray:
    """Return ``E[chi_D^j 1{chi_D >= t}]`` in closed form.

    ``chi_D`` is the length of a standard normal vector in ``D``
    dimensions. The substitution ``s = c^2 / 2`` in the chi density gives
    ``2^(j/2) Gamma((D+j)/2) / Gamma(D/2) * Q((D+j)/2, t^2/2)``. ``Q`` is
    the regularized upper incomplete gamma function.

    Parameters
    ----------
    order : int or float
        Moment order ``j``.
    threshold : float or np.ndarray
        Lower limit ``t >= 0`` of the chi variable (dimensionless).
    dim : int
        Degrees of freedom ``D``.

    Returns
    -------
    float or np.ndarray
        The moment (dimensionless). It is 1 for ``j = 0, t = 0`` and ``D``
        for ``j = 2, t = 0``.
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

    ``B_inf = 4 / (rho^2 D) * E[(r1 + ||eta||)^2 1{||eta|| >= Delta/2}]``
    for ``eta ~ N(0, rho^2 I_D)``, so ``||eta|| / rho ~ chi_D``. With
    ``G_j = chi_tail_moment(j, t, D)`` and ``t = Delta / (2 rho)``, it is
    ``4 / (rho^2 D) (r1^2 G0 + 2 r1 rho G1 + rho^2 G2)``. The per-draw term
    ``b_r`` has ``Var(b_r) = (4 / (rho^2 D))^2 (m2 - m1^2)``, with
    ``m1 = r1^2 G0 + 2 r1 rho G1 + rho^2 G2`` and
    ``m2 = sum_k C(4, k) r1^(4-k) rho^k G_k``. The Monte Carlo variance of
    ``B_M``, the mean of ``M`` terms, is ``Var(b_r) / M``. Both are for
    reports only (Theorem P2(c), proposal_and_methods_v3.md, and section M5
    of docs/study/methods_experimental_procedures_v2.md).

    Parameters
    ----------
    r1, delta : np.ndarray
        For each state, the distance to the nearest library vector, and the
        gap ``r2 - r1 >= 0`` to the second nearest (units of sigma_x).
    noise : float
        Noise level ``rho`` (fraction of sigma_x).
    dim : int
        Delay dimension ``D``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``B_inf`` and ``Var(b_r)`` for each state. The variance is a
        difference of two terms, and it loses digits if it is small
        relative to ``m2``. Only a sum over states uses it.
    """
    tail = delta / (2.0 * noise)
    moments = [chi_tail_moment(k, tail, dim) for k in range(5)]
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

    The terms are those of v3, section 3, and of Methods v2, section M5,
    on the production retrieval path. ``x`` is a clean query (a row of
    ``clean``). ``X_1`` is its nearest library vector, at distance ``r1``.
    ``r2`` is the second distance, ``Delta = r2 - r1``, and
    ``eta_r = ||q_r - x||``. The function forms the draws
    ``q_r = x + rho z_r`` as ``forecast_draws`` does. It retrieves ``Y_r``
    through ``AnalogLibrary.query`` and ``analog_vectors`` (k = 1). The
    Notes section lists the terms.

    Parameters
    ----------
    library : AnalogLibrary
        The library, a fixed set of noisy vectors.
    clean : np.ndarray
        Clean query delay vectors ``(n, D)`` (units of sigma_x).
    unit_noise : np.ndarray
        Standard-normal query noise ``(n, M, D)``.
    noise : float
        Query noise level ``rho > 0`` (fraction of sigma_x).

    Returns
    -------
    dict[str, np.ndarray]
        Arrays of length ``n``, one value for each state. The Notes section
        lists the keys.

    Raises
    ------
    ValueError
        If the shapes disagree, if ``noise <= 0``, or if the library holds
        fewer than two vectors.
    FloatingPointError
        If a ratio has a zero denominator (``r1 = 0`` and ``eta = 0``). The
        function raises and does not return a silent inf.

    Notes
    -----
    The terms:

    * ``N_M``: ``retrieval_spread`` of the ``Y_r``, the N of the code on
      the same draws.
    * ``A_M = mean ||Y_r - X_1||^2 / (rho^2 D)``.
    * ``B_M = 4 mean (r1 + eta_r)^2 1{eta_r >= Delta/2} / (rho^2 D)``, the
      bound of the theorem on the same draws. ``B_sw`` is the same with the
      indicator ``1{Y_r is not X_1}``, and is only reported.
    * ``B_plus``: ``B_M`` with the indicator widened by
      ``s_r = kappa (r2 + eta_r)``. The check uses this bound, because it
      is safe against round-off.

    In exact arithmetic, ``N_M^2 <= A_M <= B_M`` for each state and each
    ``M``. This follows from the Huygens identity, the per-draw triangle
    inequality and P2(a). The ``n_*`` and ``fail_*`` arrays count the
    per-state checks. ``P2C_KAPPA`` and ``tau_N`` are not tolerances to
    tune.

    ``X_1`` comes from ``library.tree.data`` at the tree position of the
    clean query, not through ``analog_vectors``. ``eta_r`` comes from the
    same array ``q`` that is queried. Thus the chain checks can detect an
    indexing defect.

    The keys of the result: ``r1``, ``r2``, ``delta``, ``n_m``, ``a_m``,
    ``b_m``, ``b_sw``, ``b_plus``, ``tau`` (``tau_N = M u max|Y| / rho``),
    ``center`` (``||Ybar - X_1||^2 / (rho^2 D)``), ``max_ratio`` (largest
    ``||Y_r - X_1|| / (2 (r1 + eta_r))``) and ``eta_sq``
    (``sum_r eta_r^2``). The draw counts are ``n_switch`` (draws whose
    ``Y_r`` is not the nearest vector), ``n_p2a``, ``n_triangle``,
    ``n_consistency`` and ``n_band``. The booleans are ``fail_n_le_a``,
    ``fail_a_le_b``, ``fail_headline`` and ``violation``.
    """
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
    n_states, n_draws, dim = unit_noise.shape
    kappa = P2C_KAPPA

    # The clean query: r1, r2 and X_1 directly from the tree.
    dist_clean, pos_clean = library.tree.query(
        clean, k=2, workers=worker_count()
    )
    r1, r2 = dist_clean[:, 0], dist_clean[:, 1]
    delta = r2 - r1
    nearest = data[pos_clean[:, 0]]

    # The noisy queries and their retrieval, as forecast_draws does it.
    queries = clean[:, None, :] + noise * unit_noise
    eta = np.linalg.norm(queries - clean[:, None, :], axis=-1)
    lib_idx, dist_tree = library.query(queries.reshape(-1, dim), 1)
    retrieved = library.analog_vectors(lib_idx).reshape(n_states, n_draws, dim)
    dist_tree = dist_tree.reshape(n_states, n_draws)
    switched = (
        lib_idx.reshape(n_states, n_draws)
        != library.indices[pos_clean[:, 0]][:, None]
    )

    dist_nearest = np.linalg.norm(retrieved - nearest[:, None, :], axis=-1)
    dist_query = np.linalg.norm(queries - retrieved, axis=-1)
    slack = kappa * (r2[:, None] + eta)
    half = delta[:, None] / 2
    scale = 1.0 / (noise**2 * dim)
    squared = (r1[:, None] + eta) ** 2
    a_m = scale * np.mean(dist_nearest**2, axis=-1)
    b_m = 4 * scale * np.mean(squared * (eta >= half), axis=-1)
    b_sw = 4 * scale * np.mean(squared * switched, axis=-1)
    b_plus = 4 * scale * np.mean(squared * (eta >= half - slack), axis=-1)
    n_m = retrieval_spread(retrieved, noise)
    tau = n_draws * UNIT_ROUNDOFF * np.abs(retrieved).max(axis=(1, 2)) / noise
    center = scale * np.sum((retrieved.mean(axis=1) - nearest) ** 2, axis=-1)
    with np.errstate(divide="raise", invalid="raise"):
        max_ratio = (dist_nearest / (2 * (r1[:, None] + eta))).max(axis=1)

    n_consistency = (
        np.abs(dist_query - dist_tree)
        > kappa * np.maximum(dist_query, dist_tree)
    ).sum(axis=1) + (
        np.abs(np.linalg.norm(clean - nearest, axis=-1) - r1) > kappa * r1
    )
    fail_n_le_a = n_m**2 > a_m * (1 + kappa) + tau**2
    fail_a_le_b = a_m > b_plus * (1 + 4 * kappa)
    fail_headline = n_m**2 > b_plus * (1 + 5 * kappa) + tau**2
    n_p2a = (switched & (eta < half - slack)).sum(axis=1)
    n_triangle = (dist_nearest > 2 * (r1[:, None] + eta) * (1 + kappa)).sum(
        axis=1
    )
    violation = (
        fail_n_le_a
        | fail_a_le_b
        | fail_headline
        | (n_p2a > 0)
        | (n_triangle > 0)
        | (n_consistency > 0)
    )
    return {
        "r1": r1,
        "r2": r2,
        "delta": delta,
        "n_m": n_m,
        "a_m": a_m,
        "b_m": b_m,
        "b_sw": b_sw,
        "b_plus": b_plus,
        "tau": tau,
        "center": center,
        "max_ratio": max_ratio,
        "eta_sq": np.sum(eta**2, axis=1),
        "n_switch": switched.sum(axis=1),
        "n_p2a": n_p2a,
        "n_triangle": n_triangle,
        "n_consistency": n_consistency,
        "n_band": (np.abs(eta - half) <= slack).sum(axis=1),
        "fail_n_le_a": fail_n_le_a,
        "fail_a_le_b": fail_a_le_b,
        "fail_headline": fail_headline,
        "violation": violation,
    }


def pool_terms(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join the per-state arrays of several ``p2_bound_terms`` results.

    For example, ``check_p2_bound`` uses it to pool the splits of one cell.

    Parameters
    ----------
    parts : list[dict[str, np.ndarray]]
        Results of ``p2_bound_terms``, at least one, with the same keys.

    Returns
    -------
    dict[str, np.ndarray]
        For each key, the arrays of all parts, in order.
    """
    return {
        key: np.concatenate([part[key] for part in parts]) for key in parts[0]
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


def p2_bound_summary(
    terms: dict[str, np.ndarray], noise: float, n_draws: int, dim: int
) -> dict:
    """Summarize pooled ``p2_bound_terms`` as numbers ready for JSON.

    The result holds the fields of ``verification.P2c``. The Notes section
    lists them.

    Parameters
    ----------
    terms : dict[str, np.ndarray]
        Pooled output of :func:`p2_bound_terms`.
    noise : float
        Query noise level ``rho`` (fraction of sigma_x).
    n_draws : int
        Number of draws ``M`` for each state.
    dim : int
        Delay dimension ``D``.

    Returns
    -------
    dict
        The summary, in plain Python types.

    Notes
    -----
    Counts of states:

    * ``n_violations``: states that fail the main inequality
      ``N^2 <= B_plus (1 + 5k) + tau_N^2`` or an item of the chain.
    * ``n_headline_violations``, and ``n_chain_violations`` for
      ``N_le_A``, ``A_le_B``, ``p2a``, ``triangle`` and ``consistency``:
      the states with at least one failure.
    * ``n_switching_states``: states where a draw retrieves another vector.
    * ``n_zero_bound_states``: states with ``B_M == 0``.
    * ``n_ties``: states with ``Delta <= kappa r2``, which the check cannot
      tell from a tie (the bound holds for ties).
    * ``n_band_draws``: draws within the slack of the threshold. The
      expected rate is about 1e-12 for each draw.

    ``tightness`` holds ``N / sqrt(B_M)`` over the states with ``B_M > 0``.
    It also holds the medians of ``N^2/A``, ``A/B_sw`` and ``B_sw/B`` over
    the switching states with ``A > 0`` and ``B > 0``, and their count.
    ``population`` holds ``sum N^2 / sum B_inf`` and
    ``z_B = (sum B_M - sum B_inf) / sqrt(sum Var(b) / M)``. Each is None if
    its denominator is not positive. There is no per-state count against
    ``B_inf``, because it has no pass or fail meaning.
    ``noise_second_moment`` is the mean of ``||eta||^2 / (D rho^2)`` over
    all draws, with its standard error ``sqrt(2 / (n M D))``.
    """
    n_states = len(terms["r1"])
    switching = terms["n_switch"] > 0
    positive = terms["b_m"] > 0
    ratio_states = switching & positive & (terms["a_m"] > 0)
    b_inf, variance = p2_bound_population(
        terms["r1"], terms["delta"], noise, dim
    )
    sum_b_inf, sum_var = float(b_inf.sum()), float(variance.sum())
    out_population = {
        "sum_ratio_inf": (
            float(np.sum(terms["n_m"] ** 2) / sum_b_inf)
            if sum_b_inf > 0
            else None
        ),
        "z_B": (
            float((terms["b_m"].sum() - sum_b_inf) / np.sqrt(sum_var / n_draws))
            if sum_var > 0
            else None
        ),
    }
    n, a, b, bsw = (
        terms[k][ratio_states] for k in ("n_m", "a_m", "b_m", "b_sw")
    )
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
        "n_switching_states": int(switching.sum()),
        "fraction_switching_draws": float(
            terms["n_switch"].sum() / (n_states * n_draws)
        ),
        "n_zero_bound_states": int((~positive).sum()),
        "n_ties": int((terms["delta"] <= P2C_KAPPA * terms["r2"]).sum()),
        "n_band_draws": int(terms["n_band"].sum()),
        "tightness": {
            "N_over_sqrt_B": _spread(
                terms["n_m"][positive] / np.sqrt(terms["b_m"][positive])
            ),
            "median_N2_over_A": _spread(n**2 / a)["median"],
            "median_A_over_Bsw": _spread(a / bsw)["median"],
            "median_Bsw_over_B": _spread(bsw / b)["median"],
            "n_ratio_states": int(ratio_states.sum()),
        },
        "population": out_population,
        "noise_second_moment": {
            "value": float(
                terms["eta_sq"].sum() / (n_states * n_draws * dim * noise**2)
            ),
            "se": float(np.sqrt(2.0 / (n_states * n_draws * dim))),
        },
        "tolerances": {
            "kappa": P2C_KAPPA,
            "tau_N": "M u max|Y| / rho per state, u = 2**-53",
            "tau_N_max": float(terms["tau"].max()),
        },
    }


def check_p2_bound(
    library: AnalogLibrary,
    cleans: dict[str, np.ndarray],
    unit_noises: dict[str, np.ndarray],
    noise: float,
    noise_sens: dict[str, np.ndarray] | None = None,
) -> dict:
    """Build the P2(c) verification block for several splits of one cell.

    The caller stores the block as ``verification.P2c``.

    Parameters
    ----------
    library : AnalogLibrary
        The library of the cell.
    cleans : dict[str, np.ndarray]
        Clean query delay vectors ``(n, D)`` for each split (units of
        sigma_x).
    unit_noises : dict[str, np.ndarray]
        Standard-normal oracle noise ``(n, M, D)`` for each split: the same
        arrays that the cell used.
    noise : float
        Query noise level ``rho`` (fraction of sigma_x).
    noise_sens : dict[str, np.ndarray], optional
        The ``moments.noise_sens`` of the cell for each split. If given,
        ``same_draws_identical`` is True if and only if the recomputed
        ``N_M`` is bitwise equal to it, which shows that the check uses the
        same draws. If not given, it is None (no comparison).

    Returns
    -------
    dict
        :func:`p2_bound_summary` of the pooled splits, plus ``splits`` (the
        number of states of each split) and ``same_draws_identical``.

    Raises
    ------
    ValueError, FloatingPointError
        As ``p2_bound_terms``.
    """
    parts = {
        name: p2_bound_terms(library, cleans[name], unit_noises[name], noise)
        for name in cleans
    }
    first = next(iter(unit_noises.values()))
    out = p2_bound_summary(
        pool_terms(list(parts.values())), noise, first.shape[1], first.shape[2]
    )
    out["splits"] = {name: int(len(part["r1"])) for name, part in parts.items()}
    out["same_draws_identical"] = (
        None
        if noise_sens is None
        else bool(
            all(
                np.array_equal(parts[name]["n_m"], noise_sens[name])
                for name in parts
            )
        )
    )
    return out
