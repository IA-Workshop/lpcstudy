"""Write the main numbers of each hypothesis on one line."""

from __future__ import annotations

from lpcstudy.report.formatting import (
    format_interval,
    format_number,
    verdict_text,
)


def h1a_numbers(r: dict) -> str:
    """Format the fitted inverse dimensions and their ratios."""
    parts = [
        f"rho={k}: 1/d (n_lib fit)={format_number(v['fitted_inverse_dim'])}, "
        f"ratio {format_number(v['ratio'])} [{format_number(v['ratio_ci'][0])}, "
        f"{format_number(v['ratio_ci'][1])}] {verdict_text(v)}"
        for k, v in r["by_noise"].items()
    ]
    reference = format_number(r["inverse_dim_reference"])
    return "; ".join(parts) + f" (1/d_LB={reference})"


def h1b_numbers(r: dict) -> str:
    """Format the seed-amplifier slopes."""
    plp = r["PLP"]
    return (
        f"CP {format_number(r['CP']['slope'])}, PLP {format_number(plp['slope'])} "
        f"[{format_number(plp['ci'][0])}, {format_number(plp['ci'][1])}]: "
        f"{verdict_text(r)}"
    )


def h1c_numbers(r: dict) -> str:
    """Format the median horizon ratios."""
    plp, cp = r["PLP"], r["CP"]
    return (
        f"PLP {format_number(plp.get('median_ratio'))} "
        f"{format_interval(plp.get('ci'))}: {verdict_text(r)}; "
        f"CP {format_number(cp.get('median_ratio'))} "
        f"{format_interval(cp.get('ci'))} (reported, no verdict)"
    )


def h1d_numbers(r: dict) -> str:
    """Format the proxy rank correlations."""
    s = {name: row["spearman"] for name, row in r["rows"].items()}
    return (
        f"eps {format_number(s['analog_seed'], 2)}, "
        f"delta {format_number(s['estimation_seed'], 2)}, "
        f"Lambda {format_number(s['growth'], 2)}, N {format_number(s['nhat'], 2)}: "
        f"{verdict_text(r)}"
    )


def qn_numbers(r: dict) -> str:
    """Format the noise-redundancy gains."""

    def block(profile: str, target: str) -> str:
        """Return the reading and delta R^2 of one target."""
        d = r[profile][target]
        interval = (
            f"[{format_number(d['ci'][0], 2)}, {format_number(d['ci'][1], 2)}]"
        )
        delta = f"dR2 {format_number(d['delta_r2'], 2)} {interval}"
        if "reading" in d:
            return f"{d['reading']} ({delta})"
        return delta

    primary, deployable = r["primary"], r["deployable"]
    return (
        f"{primary}: interior {block(primary, 'logit_w_interior')}, "
        f"w*=0 {block(primary, 'w_zero_indicator')}, "
        f"log T {block(primary, 'log_horizon')}; "
        f"deployable interior "
        f"{deployable['logit_w_interior']['reading']}, "
        f"w*=0 {deployable['w_zero_indicator']['reading']} "
        f"(w*=0: {r['n_w_zero']}, w*=1: {r['n_w_one']})"
    )


def h2a_numbers(r: dict) -> str:
    """Format both parts of the separation test."""
    two = r["part_ii"]
    zero, interior = two["zero"], two["interior"]
    return (
        f"(i) {r['part_i_verdict']}: "
        f"range {format_number(r['median_range'])} "
        f"(CI hi {format_number(r['range_ci'][1])}, "
        f"n={r['n_eligible_states']}); "
        f"(ii) {r['part_ii_verdict']}: partial r zero "
        f"{format_number(zero['partial_corr'], 2)} "
        f"[{format_number(zero['ci'][0], 2)}, {format_number(zero['ci'][1], 2)}], "
        f"interior {format_number(interior['partial_corr'], 2)} "
        f"[{format_number(interior['ci'][0], 2)}, "
        f"{format_number(interior['ci'][1], 2)}] "
        f"(w*=0: {r['n_w_zero']}, w*=1: {r['n_w_one']})"
    )


def h2b_numbers(r: dict) -> str:
    """Format the noise and library responses of the weight."""
    change = r["library_change"]
    return (
        f"rho rank corr {format_number(r['noise']['mean_state_spearman'], 2)};"
        f" n_lib 10^3->10^4 change {format_number(change['mean_change'], 2)} "
        f"{format_interval(change['ci'], 2)}: {verdict_text(r)}"
    )


def h2c_numbers(r: dict) -> str:
    """Format the gains of the state-dependent rule."""
    best = f"A4_minus_{r['best_single']}"

    def part(p: dict) -> str:
        """Return the mean, interval, gain and verdict of a part."""
        return (
            f"{format_number(p['mean'], 3)} {format_interval(p['ci'])} "
            f"({format_number(100 * p['relative'], 3)}%) {verdict_text(p)}"
        )

    oracle_gain = format_number(100 * r["A4o_minus_A2"]["relative"], 3)
    return (
        f"A4-A2 {part(r['A4_minus_A2'])}; "
        f"A4-{r['best_single']} {part(r[best])}; "
        f"A4o-A2 {oracle_gain}% (reported): {verdict_text(r)}"
    )


def h2d_numbers(r: dict) -> str:
    """Format the excess of A4 over A3."""
    return (
        f"A4/A3-1 = {format_number(100 * r['in_distribution_excess'], 3)}% "
        f"[{format_number(100 * r['ci'][0], 3)}, "
        f"{format_number(100 * r['ci'][1], 3)}]%: {verdict_text(r)}"
    )


def gain_bound_numbers(r: dict) -> str:
    """Format the share of states within the gain bound, with the screens."""
    # A result without the counts raises KeyError. No count is hidden.
    out = r["n_screened_out"]
    screens = (
        f" of {r['n_total_states']}; screened out: "
        f"growth<=0 {out['growth_nonpositive']}, "
        f"censored {out['censored_single_forecaster']}, "
        f"covariance<0 {out['negative_covariance']}"
    )
    return (
        f"within bound {format_number(r['fraction_within_bound'], 3)} "
        f"(n={r['n_states']}{screens}, "
        f"max gain {format_number(r['max_gain_lyapunov'], 2)} LT); "
        f"{_p1_subset_text(r)}"
    )


def _p1_subset_text(r: dict) -> str:
    """Format the gain bound on the states of Theorem P1(d).

    An older result has no such group, and the text says so.
    """
    if "p1_subset" not in r:
        return "raw covariance>=0 at every horizon: not computed in this run"
    subset = r["p1_subset"]
    return (
        "raw covariance>=0 at every horizon: "
        f"{format_number(subset['fraction_within_bound'], 3)} (n={subset['n_states']}; "
        f"negative at some horizon {subset['n_raw_cross_negative']})"
    )


def h2e_numbers(r: dict) -> str:
    """Format the change of the error correlation per noise level."""
    changes = "; ".join(
        f"rho={k}: median change {format_number(v['median_change'], 2)} "
        f"{format_interval(v['ci'], 2)}"
        for k, v in r["by_noise"].items()
    )
    return changes + f": {verdict_text(r)}"


def h3a_numbers(r: dict) -> str:
    """Format the log-rank result and the spread within regimes."""
    holm = r["logrank_p_holm"]
    return (
        f"K={r['chosen_K']}: largest Holm p "
        f"{format_number(max(holm) if holm else None, 3)}, "
        f"IQR {format_number(r['iqr_lt_mean'], 2)} LT: {verdict_text(r)}"
    )


def h3b_numbers(r: dict) -> str:
    """Format the importances of the growth rate."""
    w, d = r["weight_lambda"], r["D"]
    return (
        f"Lambda imp: weight {format_number(w['importance'], 2)} "
        f"{format_interval(w['ci'], 2)}, "
        f"D {format_number(d['value'], 2)} {format_interval(d['ci'], 2)}, "
        f"stability {format_number(r['stability'], 2)}: {verdict_text(r)}"
    )


def h3c_numbers(r: dict) -> str:
    """Format the error ratio of A5 to A4."""
    return (
        f"A5/A4 {format_number(r['A5_over_A4_mse'], 4)} "
        f"{format_interval(r['ci'], 4)}: {verdict_text(r)}"
    )
