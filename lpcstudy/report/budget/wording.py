"""Hold the fixed texts of the uncertainty budget."""

from __future__ import annotations

# Iterative-error cell when the results have no Levenberg-Marquardt summary.
LM_ABSENT = (
    "not estimated: no Levenberg–Marquardt summary (handling.cells[*].lm with "
    "estimates) in these results"
)
# Iterative-error cell when the results have a Levenberg-Marquardt summary.
# The placeholders are the iteration count and its double.
LM_PRESENT = (
    "not estimated: the residual bounds the error in the observation metric "
    "only (cond(JᵀJ) ≈ 1e7), so it does not convert to the QoI scale; needs a "
    "{steps} → {doubled} iteration refinement of the QoI; the residual "
    "diagnostics are in the report's 'Levenberg–Marquardt diagnostics' "
    "subsection (a diagnostic, not an estimate of this error)"
)
# Note under each budget table: the results are conditional on one
# realization of each system.
CONDITIONAL_SENTENCE = (
    "Conditional on one realization per system of the trajectory, the library "
    "noise and the trained networks. Between-realization variability is not "
    "estimated (v3 section 8, future work)."
)
# Note under the H3c table: the result is conditional on the fitted rules.
H3C_SENTENCE = (
    "Conditional on the fitted A4 and A5. Fit-stage variability is outside the "
    "interval and not estimated."
)
# Note under each budget table: the iterative error is not estimated.
ITERATIVE_SENTENCE = (
    "The iterative (Levenberg–Marquardt) error is not estimated, so the "
    "numerical error of this QoI is partly unverified (PRIME.3, NVVUQ.9; "
    "DEC-0024)."
)
# Note under each budget table: the development evidence of the
# Levenberg-Marquardt doubling study on DEV-0. The placeholders come from
# ``LM_PROJECTION``.
LM_DEVELOPMENT_NOTE = (
    "Development evidence on the iterative error, not a sealed result: the "
    "Levenberg–Marquardt doubling study on the development seed DEV-0 (15, 30 "
    "and 60 iterations; docs/study/lm_doubling_dev0_report_v3.md) finds the "
    "iterative change below 10% of the sampling half-width (class N) for 5 of "
    "the 18 parts of the five QoIs and three systems (this QoI: {own}), and "
    "does not show it below 10% for the other 13 (X, not negligible, 6; U, not "
    "certified, 7). A systematic iterative change does not shrink with n while "
    "the half-width does, so its size against the half-width grows from the "
    "pilot preset to the full preset by about √(n_full/n_pilot), ×{factor} for "
    "this QoI ({sizes} in the two presets). The projection is stated, not "
    "applied: a 30/60-iteration twin of the full-size run would remove it. The "
    "iterative row of this report stays not estimated."
)
# For each primary QoI: the projection factor sqrt(n_full / n_pilot), the
# sizes that it uses (pilot and full presets), and the count of the parts of
# the QoI in class N (iterative change below 10% of the half-width). All
# three are quoted as text and never computed here. The factors and sizes
# come from the full-size projection in
# ``docs/archive/records/work/WU-0005.6-lm-doubling.md``. The counts come from
# the table in section 3 of ``docs/study/lm_doubling_dev0_report_v3.md``.
LM_PROJECTION = {
    "H2a(i)": ("1.41", "500 → 1000 test states", "class N in 0 of 3 parts"),
    "H2a(ii)": ("1.41", "500 → 1000 test states", "class N in 3 of 6 parts"),
    "H2b(i)": ("1.83", "300 → 1000 sweep states", "class N in 0 of 3 parts"),
    "H2b(ii)": ("1.83", "300 → 1000 sweep states", "class N in 2 of 3 parts"),
    "H3c": ("1.41", "500 → 1000 test states", "class N in 0 of 3 parts"),
}
# Note under each budget table: a large numerical row is flagged, and the
# interval is not made wider.
WIDENING_SENTENCE = (
    "A numerical row at or above 10% of the sampling half-width is flagged, "
    "not widened: the rule of the uq-budget skill is to widen the interval or "
    "refine, and which of the two is the owner's choice; this report does not "
    "widen."
)

# The parts of the primary QoIs that have a budget table, in report order.
QOI_IDS = ("H2a(i)", "H2a(ii)", "H2b(i)", "H2b(ii)", "H3c")
# Heading of the budget table of each QoI part.
QOI_TITLES = {
    "H2a(i)": "H2a(i): median range of w* over the initial segments of the "
    "horizons 1, 2, 4 LT",
    "H2a(ii)": "H2a(ii): partial correlation of w* (indicator or logit) with "
    "Λ̃ given the seeds",
    "H2b(i)": "H2b(i): mean per-state rank correlation of w* with ρ",
    "H2b(ii)": "H2b(ii): mean paired change in w* from N_lib = 10³ to 10⁴ at ρ "
    "= 1%",
    "H3c": "H3c: MSE ratio, regimes (A5) over closed form (A4), at H_ref",
}
# Result key of each QoI part.
QOI_KEYS = {
    "H2a(i)": "H2a",
    "H2a(ii)": "H2a",
    "H2b(i)": "H2b",
    "H2b(ii)": "H2b",
    "H3c": "H3c",
}

# Name and type of each of the nine budget rows, in table order.
ROW_NAMES = (
    ("Oracle Monte Carlo (M draws per state)", "aleatory"),
    ("Sampling of test states", "aleatory"),
    ("Bootstrap Monte Carlo error", "numerical"),
    ("Discretization (RK4)", "numerical"),
    ("Iterative (Levenberg–Marquardt)", "numerical"),
    ("Round-off", "numerical"),
    ("Proxy error (deployable against oracle)", "estimator"),
    ("Model form: exact model, three systems, scalar observable", "epistemic"),
    (
        "Interval procedure (coverage of the block-5 percentile interval)",
        "statistical method",
    ),
)
# The "Included in the reported interval?" cell of each row. Row 0 depends
# on the QoI, and its cell is in ``ORACLE_INCLUDED``.
INCLUDED = (
    "",
    "yes",
    "no",
    "no",
    "no",
    "no",
    "reported separately",
    "no",
    "no",
)
# The first cell of the "Included" column, for each QoI, in the words of
# DEC-0024 addendum A1 (budget wording amendments). The variance from the M
# oracle draws is inside the intervals of H2a and H2b, but not inside the
# interval of H3c.
ORACLE_INCLUDED = {
    "H2a(i)": "variance: yes (states resampled with their M-draw w*; "
    "eligibility redone in each resample; asymptotic for a median); finite-M "
    "bias: no",
    "H2a(ii)": "variance: yes in every part (target, domain and seed controls "
    "resampled with the states; asymptotic); finite-M bias: no",
    "H2b(i)": "variance: yes (mean of per-state Spearman values, each from "
    "that state's own draws); finite-M bias: no",
    "H2b(ii)": "variance: yes (mean of per-state paired changes; same unit "
    "draws at both N_lib); finite-M clip-boundary bias: no",
    "H3c": "no: test-state M draws do not enter the QoI; fit-stage M-draw "
    "noise (A4 proxies; A5 tree, leaf weights, K) is conditioned on",
}
# Note under the H2a(ii) table about the w* = 1 part.
H2A_ONE_NOTE = (
    "Whether the w* = 1 part is added at all is decided once on the full "
    "sample and is not resampled."
)
# Heading of the budget section.
BUDGET_HEADING = "## Uncertainty budget (NVVUQ.15)"

# Start of each size cell without a number.
NOT_ESTIMATED = "not estimated: "
# Cell for a row whose interval has an infinite bound.
INTERVAL_UNBOUNDED = "not estimated: interval unbounded"
