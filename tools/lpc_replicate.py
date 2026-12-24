#!/usr/bin/env python3
"""Classify each reading row of phase J as replicated across seeds or not.

DEVELOPMENT: this is the phase J replication on held-out development seeds,
not a hypothesis test. Phase J measures what the four local predictability
conditions (LPC) add to two decisions: the *allocation* (the CP weight of a
state) and the *horizon*. The conditions are recurrence (R), observability
(O), instability (I) and noise sensitivity (N). The experiments are A (drop
one condition), B (pairwise interactions), C (one profile for both
decisions, parts C1 to C3), D (a ladder of simpler predictors) and E
(mechanisms). See section 4 of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md.

For each of N seeds, the tool reads two records of one analysis commit: the
A/B/D record ``contrib.json`` (``tools/lpc_contrib.py``) and the C/E record
``ce.json`` (``tools/lpc_contrib_ce.py``). A *reading row* is one reading
word of one quantity. Its key is (system, family, decision, profile,
horizon, item). The tool lines up each row across the seeds and classifies
it. See rule M-6 (replication over 5 held-out seeds) and its addendum S1 to
S4 (tool semantics) in docs/archive/notes/2026-10-26-phase-j-math-spec.md.

* **contradicted**: some pair of seeds has interval claims that cannot both
  hold (the plan calls this "seed-dependent").
* **replicated**: otherwise, if one claim-bearing reading occurs on at least
  4 of the 5 seeds.
* **replicated (point readings)**: the same, for a row whose claim-bearing
  readings carry only point claims. Such a row is never contradicted.
* **not replicated**: otherwise (typically because of imprecision).

*Claim-level fallback*: each atomic interval claim (for example
``ratio > 1``) that the claims of at least 4 seeds imply and that the claims
of no seed contradict. It is listed as "replicated claim" for a row that is
not replicated. Beneath a contradicted row it is listed as "replicated claim
within a contradicted row", and the class of the row stays "contradicted".

Claims
    Each reading word maps to a conjunction of *claims* ``quantity op
    value`` on the true value of the quantity of the row. The rule that
    produced the word gives the claims. Each claim has a *basis*:
    ``interval`` (a bound of the interval of the row), ``test`` (a
    Holm-adjusted one-sided test) or ``point`` (a point estimate against a
    threshold: all parts of E-H3c, and the drift of E-H2a). Two readings
    *contradict* if and only if the union of their non-point claims cannot
    be satisfied (:func:`contradict`). Point claims count only through the
    word. They never enter :func:`contradict` or the fallback. The
    *dependence-bias check* (family "check (f2)") compares the realized
    per-draw score of a deployable rule with its moment-substituted value.

    A non-detection can never be replicated. A word with no claim never
    contradicts and never counts toward the minimum. These words are
    "undetermined", "not identifiable", each "not determined (...)", and the
    non-detections "no interaction gain detected", "no difference detected",
    "no detectable dependence bias" and "realized-noise outlier, no
    detectable dependence bias". A null that can replicate needs an
    *equivalence claim*: an interval inside a margin fixed in advance. The
    vocabulary has three:

    * "negligible" on the ratio rows (ratio <= 1.05): the A rows, the B loss
      ratio, the D rows and the horizon ratios.
    * "not consistent" of E-H2a (-0.1 < Spearman(m, I) < 0.1 at every usable
      horizon H).
    * "loses most" of C2 (retained < 0.5).

    :data:`VOCABULARY` lists each word with its claims. The tool refuses a
    word that no claim table holds, and a ``reading`` leaf that no row
    covers. Thus a change of the analysis cannot drop a row silently.

C1 rows
    C1 copies the vs-full ladder rows of D (``joint_decisions.c1_rows``).
    On each seed, the tool makes sure that each C1 row equals its source in
    ``contrib.json``, and refuses otherwise. For allocation it compares the
    word, the ratio and the MSE of the rung (C1 stores no interval). For the
    horizon it compares the word and the pinball loss, and the Lyapunov-rank
    Harrell's C. The tool shows the C1 rows and leaves them out of the
    family counts.

Usage::

    python tools/lpc_replicate.py <dir> <dir> ... --out <dir> [--exploratory]

Each ``<dir>`` holds the ``contrib.json`` and ``ce.json`` of one seed. The
tool writes ``replication.json`` and ``replication.md``.

The tool refuses (exit 64, nothing written) if one of these holds:

* an argument contains "confirmatory" or "CONF-" (any case);
* the text of a record contains either;
* a seed id is not ``DEV-n``;
* the records are of different analysis commits (contrib and ce, every
  seed) or of different presets;
* a C/E record is of another seed or run, or has no A/D record;
* a reading word is unknown, or a reading leaf is not covered;
* a C1 row differs from its D source.

Without ``--exploratory``, the tool also refuses N other than 5, a seed set
other than the held-out DEV-5 to DEV-9, and a record made with uncommitted
analysis code.
With ``--exploratory``, any N >= 2 runs, the minimum is ``ceil(4 N / 5)``,
repeated seeds are allowed and counted, and the output is labeled as not
the rule.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import lpc_contrib as base  # noqa: E402
from lpcstudy.ablation import RATIO_MARGIN  # noqa: E402
from lpcstudy.contribution import NO_GAIN  # noqa: E402
from lpcstudy.joint_decisions import RETAIN_LEVEL  # noqa: E402
from lpcstudy.mechanisms import (  # noqa: E402
    HEAVY_TAIL,
    LIGHT_TAIL,
    NEAR_ZERO,
    UNIMODAL_BC,
)

# A reason to stop before anything is written (exit 64).
Refusal = base.Refusal
# Label of the record and of each table in rule mode.
LABEL = (
    "DEVELOPMENT: phase J replication (held-out development seeds), "
    "not a hypothesis test"
)
HELD_OUT = tuple(f"DEV-{k}" for k in range(5, 10))
"""The held-out replication seeds of phase J.

See DV-4 (five new development seeds) in section 1.1 of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md.
"""
# Number of seeds that the rule needs.
RULE_SEEDS = 5
# Fewest seeds with the same claim-bearing reading for "replicated".
RULE_MINIMUM = 4
SYSTEMS = ("lorenz63", "rossler", "chua")
PAIR_NAMES = ("RO", "RI", "RN", "OI", "ON", "IN")
"""The six condition pairs of experiment B, in ``contribution.PAIRS`` order."""
# Words that mark a confirmatory seed or run. Any match is a refusal.
FORBIDDEN = re.compile(r"confirmatory|conf-", re.IGNORECASE)


@dataclass(frozen=True)
class Claim:
    """Hold one claim ``quantity op value`` on the true value of a quantity.

    Attributes
    ----------
    quantity : str
        Name of the quantity of the row.
    op : str
        One of ``<``, ``<=``, ``>`` and ``>=``.
    value : float
        Threshold (units of the quantity).
    basis : str
        What gave the claim on the seed: ``interval`` (a bound of the
        interval of the row), ``test`` (a Holm-adjusted one-sided test) or
        ``point`` (a point estimate against a threshold).
    """

    quantity: str
    op: str
    value: float
    basis: str = "interval"

    def text(self) -> str:
        """Return the claim as the text ``quantity op value``."""
        return f"{self.quantity} {self.op} {self.value:g}"


# The negation of each comparison operator.
NEGATION = {"<": ">=", "<=": ">", ">": "<=", ">=": "<"}


def satisfiable(claims) -> bool:
    """Return True if each quantity has a value that meets all its claims.

    For each quantity, the claims give a lower and an upper bound, each open
    or closed. The claims can be satisfied if and only if the bounds leave
    a nonempty interval.
    """
    by_quantity: dict[str, list[Claim]] = defaultdict(list)
    for claim in claims:
        by_quantity[claim.quantity].append(claim)
    for group in by_quantity.values():
        low, low_open = -math.inf, True
        high, high_open = math.inf, True
        for c in group:
            strict = c.op in ("<", ">")
            if c.op in (">", ">="):
                if c.value > low or (c.value == low and strict):
                    low, low_open = c.value, strict
            elif c.value < high or (c.value == high and strict):
                high, high_open = c.value, strict
        if low > high or (low == high and (low_open or high_open)):
            return False
    return True


def interval_claims(claims) -> tuple[Claim, ...]:
    """Return the claims that can make a contradiction (basis not point)."""
    return tuple(c for c in claims if c.basis != "point")


def contradict(first, second) -> bool:
    """Return True if the non-point union of two claim sets is unsatisfiable.

    A point claim compares a point estimate with a threshold. It says
    nothing about the true value, so it never makes a contradiction.
    """
    return not satisfiable(interval_claims((*first, *second)))


def implies(claims, claim: Claim) -> bool:
    """Return True if ``claims`` imply ``claim``.

    The claims imply ``claim`` if and only if they cannot be satisfied
    together with its negation.
    """
    negation = Claim(claim.quantity, NEGATION[claim.op], claim.value)
    return not satisfiable((*claims, negation))


def _c(quantity: str, op: str, value: float, basis: str = "interval"):
    """Return a ``Claim`` with ``value`` as a float."""
    return Claim(quantity, op, float(value), basis)


RATIO = {
    "lowers": (_c("ratio", "<", 1),),
    "negligible": (_c("ratio", "<=", RATIO_MARGIN),),
    "small": (_c("ratio", ">", 1), _c("ratio", "<=", RATIO_MARGIN)),
    "substantial": (_c("ratio", ">", RATIO_MARGIN),),
    "needed, size not determined": (_c("ratio", ">", 1),),
    "undetermined": (),
    "not identifiable": (),
    NO_GAIN: (_c("ratio", "<", 1),),
}
"""Claims on the ratio for each word of the 1.05 table.

The 1.05 table is the reading of a ratio interval with the margin
``RATIO_MARGIN`` = 1.05 (``ablation.ratio_reading``). On a B loss-ratio
row, ``NO_GAIN`` replaces "lowers", with the same claim ``ratio < 1``.
"""
PAIR = {
    "interaction gain detected": (_c("delta", ">", 0, "test"),),
    "no interaction gain detected": (),
    NO_GAIN: (_c("delta", "<", 0),),
}
"""Claims of the B pair rows on ``Delta = L(additive) - L(additive + pair)``.

``L`` is the loss of the decision (units of that loss).
"""
RETAINED = {
    "keeps most": (_c("retained", ">", RETAIN_LEVEL),),
    "loses most": (_c("retained", "<", RETAIN_LEVEL),),
}
"""Claims of C2 on the retained skill (dimensionless).

Each "not determined (...)" word has no claim.
"""
RETAINED_DIFFERENCE = {
    "deployable retains less": (_c("difference", "<", 0),),
    "deployable retains more": (_c("difference", ">", 0),),
    "no difference detected": (),
}
"""Claims of C2 on ``retained(deployable) - retained(oracle)``.

The difference is dimensionless.
"""
# Words of the dependence-bias check (f2) with no claim.
BIAS_NONE = (
    "no detectable dependence bias",
    "realized-noise outlier, no detectable dependence bias",
)
# Word of the dependence-bias check (f2) for a detected bias.
BIAS_DETECTED = "dependence bias detectable (interval excludes 0)"
# The two claim-bearing words of an E mechanism.
E_WORDS = ("consistent", "not consistent")

VOCABULARY: dict[str, dict[str, str]] = {
    "ratio (1.05 table)": {
        w: " and ".join(c.text() for c in cs) or "none"
        for w, cs in RATIO.items()
    },
    "B pair (Delta, Holm)": {
        w: " and ".join(c.text() for c in cs) or "none"
        for w, cs in PAIR.items()
    },
    "C2 retained": {
        **{w: cs[0].text() for w, cs in RETAINED.items()},
        "not determined (...)": "none",
    },
    "C2 oracle vs deployable": {
        **{
            w: " and ".join(c.text() for c in cs) or "none"
            for w, cs in RETAINED_DIFFERENCE.items()
        },
        "not determined (...)": "none",
    },
    "C2 prediction (both lose most)": {
        "consistent": f"forward retained < {RETAIN_LEVEL:g}, and reverse@H "
        f"retained < {RETAIN_LEVEL:g} at every H whose reading is determined",
        "not consistent": f"retained > {RETAIN_LEVEL:g} on every component "
        "reading 'keeps most'",
        "not determined": "none",
    },
    "check (f2) dependence bias": {
        **{w: "none" for w in BIAS_NONE},
        BIAS_DETECTED: "bias > 0 or bias < 0, the side of the interval",
    },
    "E-H2a": {
        "consistent": f"at every supporting H: Spearman(m, I)@H > "
        f"{NEAR_ZERO:g} or < -{NEAR_ZERO:g} (the side of its interval), and "
        "drift(high I) - drift(low I)@H > 0 (point)",
        "not consistent": f"at every usable H: -{NEAR_ZERO:g} < Spearman(m, "
        f"I)@H < {NEAR_ZERO:g}",
        "not determined (...)": "none",
    },
    "E-H2e part": {
        "consistent": "median Delta corr > 0 and Spearman(Delta corr, Delta "
        "R) < 0",
        "not consistent": "Spearman > 0 and/or median < 0, whichever interval "
        "established it",
        "not determined": "none",
    },
    "E-H2e level (final)": {
        "consistent / not consistent": "the claims of both parts (all, "
        "both_defined), which agree",
        "not determined (...)": "none",
    },
    "E-H3c Lorenz-63 part (point)": {
        "consistent": f"top-1% share >= {HEAVY_TAIL:g} and median I "
        "percentile >= 2/3",
        "not consistent": f"top-1% share < {LIGHT_TAIL:g} and/or median I "
        "percentile < 1/2, whichever holds",
        "not determined": "none",
    },
    "E-H3c Rossler part (point)": {
        "consistent": f"BC < {UNIMODAL_BC:.4g} for R, O, I and N",
        "not consistent": f"BC > {UNIMODAL_BC:.4g} for each coordinate where "
        "it holds (two or more)",
        "not determined": "none",
    },
    "E-H3c overall (point)": {
        "consistent": "width ordering (Lorenz-63 widest, Rossler narrowest) "
        "and both parts' consistent claims",
        "not consistent": "width ordering and the claims of each part that "
        "reads not consistent",
        "not determined (...)": "none",
    },
}
"""Each reading word that the tools write, with its claims as text.

The record and the Markdown report show this table. The claim tables above
decide the claims.
"""


def ratio_claims(word: str, path: str) -> tuple[Claim, ...]:
    """Return the claims of a word of the 1.05 table.

    Raises
    ------
    Refusal
        If the word is not in ``RATIO``. ``path`` locates the word.
    """
    if word not in RATIO:
        raise Refusal(f"unknown ratio reading {word!r} at {path}")
    return RATIO[word]


def table_claims(table: dict, word: str, path: str) -> tuple[Claim, ...]:
    """Return the claims of a word of a C2 table, or of an E word.

    A "not determined" or "not determined (...)" word has no claim.

    Raises
    ------
    Refusal
        If the word is in neither group. ``path`` locates the word.
    """
    if word in table:
        return table[word]
    if word == "not determined" or word.startswith("not determined ("):
        return ()
    raise Refusal(f"unknown reading {word!r} at {path}")


def _side(ci: list, quantity: str, margin: float = 0.0) -> tuple:
    """Return the claim of an interval that lies beyond ``+-margin``.

    Parameters
    ----------
    ci : list
        Lower and upper bound. None marks a missing bound.
    quantity : str
        Name of the quantity.
    margin : float
        Margin around 0 (units of the quantity).

    Returns
    -------
    tuple
        One claim ``> margin`` or ``< -margin``, or ``()`` if the interval
        does not lie beyond the margin.
    """
    lower, upper = ci
    if lower is not None and lower > margin:
        return (_c(quantity, ">", margin),)
    if upper is not None and upper < -margin:
        return (_c(quantity, "<", -margin),)
    return ()


def bias_claims(row: dict, path: str) -> tuple[Claim, ...]:
    """Return the claims of a row of the dependence-bias check (f2).

    A detected bias gives the claim ``bias > 0`` or ``bias < 0``, the side
    of its interval.

    Raises
    ------
    Refusal
        If the word is unknown, or if the word is "detectable" and the
        interval contains 0.
    """
    word = row["reading"]
    if word in BIAS_NONE:
        return ()
    if word != BIAS_DETECTED:
        raise Refusal(f"unknown dependence-bias reading {word!r} at {path}")
    claims = _side(row["dependence"]["ci"], "bias")
    if not claims:
        raise Refusal(f"{path}: 'detectable' but the interval spans 0")
    return claims


def h2a_claims(block: dict, path: str) -> tuple[Claim, ...]:
    """Return the claims of E-H2a, "directional amplification".

    The reading is ``mechanisms.h2a_reading``. The *amplification mismatch*
    ``m(H) = ln[E_C(H)/E_C(1)] - ln[E_P(H)/E_P(1)]`` (dimensionless). The
    claims for each word are:

    * "consistent": at each supporting horizon H, Spearman(m, I) > 0.1 or
      < -0.1 (interval, the side that the interval gives), and the drift
      difference is more than 0 (point).
    * "not consistent": -0.1 < Spearman(m, I) < 0.1 at each usable H.

    Raises
    ------
    Refusal
        If a supporting H has an interval inside the margin, or if the
        word is unknown.
    """
    rec = block["reading"]
    word = rec["reading"]
    if word == "consistent":
        out = []
        for h in rec["horizons_supporting"]:
            row = block["by_horizon"][h]
            side = _side(
                row["spearman_m_I"]["ci"], f"Spearman(m, I)@{h}", NEAR_ZERO
            )
            if not side:
                raise Refusal(f"{path}: supporting H={h} within the margin")
            out += [*side, _c(f"drift high - low I@{h}", ">", 0, "point")]
        return tuple(out)
    if word == "not consistent":
        return tuple(
            c
            for h in rec["horizons_used"]
            for c in (
                _c(f"Spearman(m, I)@{h}", ">", -NEAR_ZERO),
                _c(f"Spearman(m, I)@{h}", "<", NEAR_ZERO),
            )
        )
    return table_claims({}, word, path)


def h2e_part_claims(part: dict, path: str) -> tuple[Claim, ...]:
    """Return the claims of one state set of E-H2e.

    E-H2e is "library size and correlation". The reading is
    ``mechanisms.h2e_part_reading``. ``Delta corr`` is the change of the
    CP-PLP error correlation between two library sizes, and ``Delta R`` is
    the change of R (both dimensionless).

    Raises
    ------
    Refusal
        If the word is "not consistent" and no interval bound gives it, or
        if the word is unknown.
    """
    word = part["reading"]
    median = part["median_delta_corr"]["ci"]
    spearman = part["spearman_delta_corr_delta_R"]["ci"]
    if word == "consistent":
        return (
            _c("median Delta corr", ">", 0),
            _c("Spearman(Delta corr, Delta R)", "<", 0),
        )
    if word == "not consistent":
        out = []
        if spearman[0] is not None and spearman[0] > 0:
            out.append(_c("Spearman(Delta corr, Delta R)", ">", 0))
        if median[1] is not None and median[1] < 0:
            out.append(_c("median Delta corr", "<", 0))
        if not out:
            raise Refusal(f"{path}: 'not consistent' without its bound")
        return tuple(out)
    return table_claims({}, word, path)


def h2e_level_claims(level: dict, path: str) -> tuple[Claim, ...]:
    """Return the claims of the final E-H2e reading of one noise level.

    For "consistent" or "not consistent", these are the claims of both
    parts, which agree. The part name prefixes each quantity.

    Raises
    ------
    Refusal
        If a word is unknown.
    """
    word = level["reading"]
    if word in E_WORDS:
        return tuple(
            Claim(f"{name}: {c.quantity}", c.op, c.value, c.basis)
            for name, part in level["parts"].items()
            for c in h2e_part_claims(part, f"{path}/parts/{name}")
        )
    return table_claims({}, word, path)


def h3c_lorenz_claims(rec: dict, word: str) -> tuple[Claim, ...]:
    """Return the point claims of the Lorenz-63 part of E-H3c.

    The quantities are the share of the per-state loss in the top 1 % of
    states, and the median I percentile of those states (dimensionless).
    For "not consistent", only the claims that hold are given.

    Raises
    ------
    Refusal
        If the word is unknown.
    """
    share = rec["lorenz63_tail_share"]
    pct = rec["lorenz63_top_median_I_percentile"]
    if word == "consistent":
        return (
            _c("Lorenz-63 top-1% share", ">=", HEAVY_TAIL, "point"),
            _c("Lorenz-63 top median I pct", ">=", 2.0 / 3.0, "point"),
        )
    if word == "not consistent":
        out = []
        if share < LIGHT_TAIL:
            out.append(_c("Lorenz-63 top-1% share", "<", LIGHT_TAIL, "point"))
        if pct < 0.5:
            out.append(_c("Lorenz-63 top median I pct", "<", 0.5, "point"))
        return tuple(out)
    return table_claims({}, word, "E_H3c_reading/lorenz63_part")


def h3c_rossler_claims(rec: dict, word: str) -> tuple[Claim, ...]:
    """Return the point claims of the Rossler part of E-H3c.

    The quantity is the bimodality coefficient BC of each condition
    (Sarle, dimensionless). For "not consistent", only the conditions with
    ``BC > UNIMODAL_BC`` give a claim.

    Raises
    ------
    Refusal
        If the word is unknown.
    """
    bc = rec["rossler_bimodality"]
    if word == "consistent":
        return tuple(
            _c(f"Rossler BC {x}", "<", UNIMODAL_BC, "point") for x in bc
        )
    if word == "not consistent":
        return tuple(
            _c(f"Rossler BC {x}", ">", UNIMODAL_BC, "point")
            for x, v in bc.items()
            if v > UNIMODAL_BC
        )
    return table_claims({}, word, "E_H3c_reading/rossler_part")


def h3c_claims(rec: dict) -> tuple[Claim, ...]:
    """Return the point claims of the overall E-H3c reading.

    E-H3c is "why A5 against A4 varies by system", and the reading is
    ``mechanisms.h3c_reading``. Both words claim the width ordering of the
    intervals: Lorenz-63 widest, Rossler narrowest. "consistent" adds the
    claims of both parts. "not consistent" adds the claims of each part
    that reads "not consistent".

    Raises
    ------
    Refusal
        If the word is unknown.
    """
    word = rec["reading"]
    if word not in E_WORDS:
        return table_claims({}, word, "E_H3c_reading")
    pattern = (
        _c("width lorenz63 - chua", ">=", 0, "point"),
        _c("width lorenz63 - rossler", ">=", 0, "point"),
        _c("width chua - rossler", ">=", 0, "point"),
    )
    parts = (
        (rec["lorenz63_part"], h3c_lorenz_claims),
        (rec["rossler_part"], h3c_rossler_claims),
    )
    if word == "consistent":
        return pattern + tuple(c for p, f in parts for c in f(rec, p))
    return pattern + tuple(
        c for p, f in parts if p == "not consistent" for c in f(rec, p)
    )


def prediction_claims(c2: dict, path: str) -> tuple[Claim, ...]:
    """Return the claims of the C2 prediction check "both lose most".

    The reading is ``joint_decisions.c2_prediction``. "consistent" claims
    retained < ``RETAIN_LEVEL`` for each determined component.
    "not consistent" claims retained > ``RETAIN_LEVEL`` for each component
    that reads "keeps most".

    Raises
    ------
    Refusal
        If the word is unknown.
    """
    word = c2["prediction_check"]["reading"]
    rows = {"forward": c2["forward"]["retained"]["reading"]} | {
        f"reverse@{h}": r["retained"]["reading"]
        for h, r in c2["reverse"].items()
    }
    if word == "consistent":
        return tuple(
            _c(f"{k} retained", "<", RETAIN_LEVEL)
            for k, w in rows.items()
            if w in RETAINED
        )
    if word == "not consistent":
        return tuple(
            _c(f"{k} retained", ">", RETAIN_LEVEL)
            for k, w in rows.items()
            if w == "keeps most"
        )
    return table_claims({}, word, path)


@dataclass(frozen=True)
class Reading:
    """Hold the reading of one row on one seed.

    Attributes
    ----------
    word : str
        The reading word.
    claims : tuple[Claim, ...]
        The claims of the word.
    path : str
        Location of the word in the records.
    """

    word: str
    claims: tuple[Claim, ...]
    path: str


# Names of the fields of a row key, in key order.
ROW_FIELDS = ("system", "family", "decision", "profile", "horizon", "item")


class Rows:
    """Hold the reading rows of one seed, keyed by their row key."""

    def __init__(self) -> None:
        """Start with no rows."""
        self.rows: dict[tuple, Reading] = {}

    def add(self, key: tuple, word: str, claims, path: str) -> None:
        """Add one row.

        Raises
        ------
        Refusal
            If the key is already present.
        """
        if key in self.rows:
            raise Refusal(f"row {key} appears twice ({path})")
        self.rows[key] = Reading(word, tuple(claims), path)

    def ratio(self, key: tuple, row: dict, path: str) -> None:
        """Add one row of the 1.05 table."""
        word = row["reading"]
        self.add(key, word, ratio_claims(word, path), path)


def contrib_rows(record: dict, rows: Rows) -> None:
    """Add each reading row of an A/B/D record (``contrib.json``)."""
    for system, res in record["systems"].items():
        root = f"contrib/systems/{system}"
        for hkey, blocks in res["allocation"].items():
            for kind, b in blocks.items():
                h, p = b["horizon"], f"{root}/allocation/{hkey}/{kind}"
                key = (system, "", "allocation", kind, h)
                for x, row in b["drop_one"].items():
                    rows.ratio(
                        _k(key, "A drop-one", f"drop {x}: MSE ratio"),
                        row["mse_ratio"],
                        f"{p}/drop_one/{x}/mse_ratio/reading",
                    )
                for name, sub in b["subsets"].items():
                    if "reading" in sub.get("mse_vs_separation", {}):
                        rows.ratio(
                            _k(key, "A vs separation",
                               f"{name}: MSE(F)/MSE(sep)"),
                            sub["mse_vs_separation"],
                            f"{p}/subsets/{name}/mse_vs_separation/reading",
                        )
                _ladder(rows, key, b["ladder"], "mse_ratio", f"{p}/ladder")
                for rule, d in b.get("dependence_bias", {}).items():
                    q = f"{p}/dependence_bias/{rule}/reading"
                    rows.add(
                        _k(key, "check (f2)", f"{rule}: dependence bias"),
                        d["reading"],
                        bias_claims(d, q),
                        q,
                    )
        for hkey, kinds in res["interactions"].items():
            for kind, parts in kinds.items():
                h = res["allocation"][hkey][kind]["horizon"]
                for part, rec in parts.items():
                    p = f"{root}/interactions/{hkey}/{kind}/{part}"
                    key = (system, "", "allocation", kind, h)
                    _pairs(rows, key, part, rec, p)
        for kind, b in res["horizon"].items():
            p = f"{root}/horizon/{kind}"
            key = (system, "", "horizon", kind, "T_c")
            for x, row in b["drop_one"].items():
                rows.ratio(
                    _k(key, "A drop-one", f"drop {x}: pinball ratio"),
                    row["pinball_ratio"],
                    f"{p}/drop_one/{x}/pinball_ratio/reading",
                )
            _ladder(rows, key, b["ladder"], "pinball_ratio", f"{p}/ladder")
            _pairs(rows, key, "log T", b["interactions"], f"{p}/interactions")


def _k(key: tuple, family: str, item: str) -> tuple:
    """Return the full row key from a base key, a family and an item.

    The row key is ``(system, family, decision, profile, horizon, item)``.
    ``key`` gives the system, the decision, the profile and the horizon.
    """
    return (key[0], family, *key[2:5], item)


def _ladder(rows: Rows, key: tuple, ladder: dict, stat: str, p: str) -> None:
    """Add the vs-full and vs-below ladder rows of D."""
    for rung, row in ladder["vs_full"].items():
        rows.ratio(
            _k(key, "D vs full", f"{rung}: {stat.replace('_', ' ')} vs F"),
            row[stat],
            f"{p}/vs_full/{rung}/{stat}/reading",
        )
    for step, row in ladder["vs_below"].items():
        rows.ratio(
            _k(key, "D vs below", f"{step}"),
            row,
            f"{p}/vs_below/{step}/reading",
        )


def _pairs(rows: Rows, key: tuple, part: str, rec: dict, p: str) -> None:
    """Add the six pair rows and six loss-ratio rows of B for one part.

    A part without pairs (a single-class training set) reads
    "undetermined". Its twelve rows get that word, which has no claim.

    Raises
    ------
    Refusal
        If the part-level word has claims, or if a pair word is unknown.
    """
    for name in PAIR_NAMES:
        k_pair = _k(key, "B pair", f"{part} {name}: Delta")
        k_ratio = _k(key, "B loss ratio", f"{part} {name}: L(add)/L(pair)")
        if "pairs" not in rec:
            word = rec["reading"]
            if ratio_claims(word, f"{p}/reading"):
                raise Refusal(f"{p}: part-level reading {word!r} has claims")
            rows.add(k_pair, word, (), f"{p}/reading")
            rows.add(k_ratio, word, (), f"{p}/reading")
            continue
        row = rec["pairs"][name]
        q = f"{p}/pairs/{name}"
        if row["reading"] not in PAIR:
            raise Refusal(f"unknown pair reading {row['reading']!r} at {q}")
        rows.add(k_pair, row["reading"], PAIR[row["reading"]], f"{q}/reading")
        rows.ratio(k_ratio, row["loss_ratio"], f"{q}/loss_ratio/reading")


def ce_rows(record: dict, rows: Rows) -> None:
    """Add each reading row of a C/E record (``ce.json``)."""
    for system, res in record["systems"].items():
        root = f"ce/systems/{system}"
        c1 = res.get("C1", {})
        for hkey, kinds in c1.get("allocation", {}).items():
            for kind, b in kinds.items():
                key = (system, "", "allocation", kind, b["horizon"])
                for rung, word in b["reading_vs_F"].items():
                    q = (f"{root}/C1/allocation/{hkey}/{kind}/"
                         f"reading_vs_F/{rung}")
                    rows.add(
                        _k(key, "C1", f"{rung}: MSE ratio vs F"),
                        word,
                        ratio_claims(word, q),
                        q,
                    )
        for kind, rungs in c1.get("horizon", {}).items():
            key = (system, "", "horizon", kind, "T_c")
            for rung, r in rungs.items():
                word = r.get("reading_vs_F") if isinstance(r, dict) else None
                if word is None:
                    continue
                q = f"{root}/C1/horizon/{kind}/{rung}/reading_vs_F"
                rows.add(
                    _k(key, "C1", f"{rung}: pinball ratio vs F"),
                    word,
                    ratio_claims(word, q),
                    q,
                )
        _c2_rows(rows, system, res["C2"], f"{root}/C2")
        _c3_rows(rows, system, res["C3"], f"{root}/C3")
        p = f"{root}/E_H2a/reading/reading"
        rows.add(
            (system, "E-H2a", "mechanism", "oracle", "all", "reading"),
            res["E_H2a"]["reading"]["reading"],
            h2a_claims(res["E_H2a"], p),
            p,
        )
        for rho, level in res["E_H2e"]["levels"].items():
            p = f"{root}/E_H2e/levels/{rho}"
            key = (system, "E-H2e", "mechanism", "oracle", f"rho {rho}")
            for name, part in level["parts"].items():
                q = f"{p}/parts/{name}/reading"
                rows.add(
                    (*key, f"part {name}"),
                    part["reading"],
                    h2e_part_claims(part, q),
                    q,
                )
            rows.add(
                (*key, "final"),
                level["reading"],
                h2e_level_claims(level, f"{p}/reading"),
                f"{p}/reading",
            )
    rec = record.get("E_H3c_reading")
    if rec is not None:
        key = ("all", "E-H3c", "mechanism", "deployable", "H_ref")
        rows.add(
            (*key, "overall"),
            rec["reading"],
            h3c_claims(rec),
            "ce/E_H3c_reading/reading",
        )
        for part, f in (
            ("lorenz63_part", h3c_lorenz_claims),
            ("rossler_part", h3c_rossler_claims),
        ):
            rows.add(
                (*key, part),
                rec[part],
                f(rec, rec[part]),
                f"ce/E_H3c_reading/{part}",
            )


def _c2_rows(rows: Rows, system: str, c2: dict, root: str) -> None:
    """Add the C2 rows of one system: retained skill, ratios, prediction."""
    for kind in ("oracle", "deployable"):
        if kind not in c2:
            continue
        b, p = c2[kind], f"{root}/{kind}"
        fwd = b["forward"]
        key = (system, "", "joint", kind, "all five")
        for stat in ("retained", "retained_w"):
            _retained(rows, _k(key, "C2 retained", f"forward {stat}"),
                      fwd[stat], f"{p}/forward/{stat}/reading")
        for stat in (
            "pinball_ratio_bottleneck_over_F",
            "pinball_ratio_bottleneck_over_F_w",
        ):
            if stat in fwd:
                rows.ratio(_k(key, "C2 ratio", f"forward {stat}"), fwd[stat],
                           f"{p}/forward/{stat}/reading")
        for h, r in fwd["single_horizon"].items():
            _retained(
                rows,
                _k((system, "", "joint", kind, r["horizon"]), "C2 retained",
                   "forward one weight retained"),
                r["retained"],
                f"{p}/forward/single_horizon/{h}/retained/reading",
            )
        for h, r in b["reverse"].items():
            key_h = (system, "", "joint", kind, r["horizon"])
            for stat in ("retained", "retained_w"):
                _retained(rows, _k(key_h, "C2 retained", f"reverse {stat}"),
                          r[stat], f"{p}/reverse/{h}/{stat}/reading")
            rows.ratio(
                _k(key_h, "C2 ratio", "reverse MSE(h)/MSE(F)"),
                r["mse_ratio_bottleneck_over_F"],
                f"{p}/reverse/{h}/mse_ratio_bottleneck_over_F/reading",
            )
        q = f"{p}/prediction_check/reading"
        rows.add(
            _k(key, "C2 prediction", "both lose most"),
            b["prediction_check"]["reading"],
            prediction_claims(b, q),
            q,
        )
    for name, r in c2.get("oracle_vs_deployable", {}).items():
        q = f"{root}/oracle_vs_deployable/{name}/reading"
        rows.add(
            (system, "C2 oracle vs deployable", "joint", "both", name,
             "retained difference"),
            r["reading"],
            table_claims(RETAINED_DIFFERENCE, r["reading"], q),
            q,
        )


def _retained(rows: Rows, key: tuple, row: dict, path: str) -> None:
    """Add one C2 retained-skill row."""
    rows.add(key, row["reading"],
             table_claims(RETAINED, row["reading"], path), path)


def _c3_rows(rows: Rows, system: str, c3: dict, root: str) -> None:
    """Add the C3 ratio rows of one system: policies and horizon models."""
    for name, pol in c3["policies"].items():
        for h, m in pol["mse"].items():
            if "reading" in m.get("ratio_to_A2", {}):
                rows.ratio(
                    (system, "C3 ratio", "joint", "deployable", m["horizon"],
                     f"{name}: MSE ratio to A2"),
                    m["ratio_to_A2"],
                    f"{root}/policies/{name}/mse/{h}/ratio_to_A2/reading",
                )
    for name, r in c3["horizon_models"].items():
        rows.ratio(
            (system, "C3 ratio", "joint", "deployable", "T_c",
             f"{name}: pinball constant/model"),
            r["pinball_ratio_constant_over_model"],
            f"{root}/horizon_models/{name}/"
            "pinball_ratio_constant_over_model/reading",
        )


def reading_leaves(value, path: str) -> set[str]:
    """Return the path of each string leaf with the key ``reading``.

    The caller compares these paths with the rows to find uncovered leaves.
    """
    found: set[str] = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "reading" and isinstance(v, str):
                found.add(f"{path}/{k}")
            found |= reading_leaves(v, f"{path}/{k}")
    elif isinstance(value, list):
        for v in value:
            found |= reading_leaves(v, path)
    return found


def seed_rows(contrib: dict, ce: dict) -> dict[tuple, Reading]:
    """Return each reading row of one seed.

    Raises
    ------
    Refusal
        If a ``reading`` leaf of the records is not a row.
    """
    rows = Rows()
    contrib_rows(contrib, rows)
    ce_rows(ce, rows)
    covered = {r.path for r in rows.rows.values()}
    leaves = reading_leaves(contrib, "contrib") | reading_leaves(ce, "ce")
    missing = sorted(leaves - covered)
    if missing:
        raise Refusal(
            f"{len(missing)} reading leaves not covered, e.g. {missing[0]}"
        )
    return rows.rows


def atomic(claims) -> list[Claim]:
    """Return the distinct single claims, which are the fallback candidates.

    Two claims are the same if quantity, operator and value agree. The
    basis is not compared.
    """
    seen = {}
    for c in claims:
        seen.setdefault((c.quantity, c.op, c.value), c)
    return list(seen.values())


POINT_CLASS = "replicated (point readings)"
"""Class of a replicated row whose claim-bearing readings are point claims."""
WITHIN = "replicated claim within a contradicted row"
"""Label of a fallback claim beneath a contradicted row."""


def fallback(present: list, minimum: int) -> list[str]:
    """Return the claim-level fallback of one row as text.

    A fallback claim is an atomic interval claim that the claims of at
    least ``minimum`` seeds imply and that no seed contradicts. Point claims
    are ignored. A claim that a stronger passing claim implies is dropped.
    ``present`` holds the pairs (seed index, reading) of the seeds.
    """
    own = [interval_claims(r.claims) for _, r in present]
    passing = []
    for claim in atomic(c for claims in own for c in claims):
        holds = sum(1 for claims in own if implies(claims, claim))
        clash = any(contradict(claims, (claim,)) for claims in own)
        if holds >= minimum and not clash:
            passing.append(claim)
    return [
        c.text()
        for c in passing
        if not any(
            o is not c and implies((o,), c) and not implies((c,), o)
            for o in passing
        )
    ]


def classify(readings: list[Reading | None], minimum: int) -> dict:
    """Return the class of one row from the readings of its seeds.

    A reading of None marks a seed without the row. The row is
    "contradicted" if a pair of present readings has interval claims that
    cannot both hold. Otherwise it is "replicated" if one claim-bearing
    word occurs at least ``minimum`` times, and "not replicated" if not. A
    row whose claim-bearing readings have only point claims reads
    "replicated (point readings)" or "not replicated", never
    "contradicted". The fallback is listed for a row that is not
    replicated, and beneath a contradicted row, whose class stays
    "contradicted".
    """
    present = [(i, r) for i, r in enumerate(readings) if r is not None]
    pairs = [
        [i, a.word, j, b.word]
        for n, (i, a) in enumerate(present)
        for j, b in present[n + 1 :]
        if contradict(a.claims, b.claims)
    ]
    bearing = Counter(r.word for _, r in present if r.claims)
    word, count = (bearing.most_common(1) or [(None, 0)])[0]
    point_only = bool(bearing) and not any(
        interval_claims(r.claims) for _, r in present
    )
    out = {
        "class": "not replicated",
        "replicated_reading": None,
        "point_readings": point_only,
        "modal_claim_word": word,
        "modal_count": count,
        "n_claim_free": sum(1 for _, r in present if not r.claims),
        "n_absent": len(readings) - len(present),
        "contradicting_pairs": pairs,
        "replicated_claims": [],
        "replicated_claims_within_contradicted_row": [],
    }
    if count >= minimum and not pairs:
        out["class"] = POINT_CLASS if point_only else "replicated"
        out["replicated_reading"] = word
        return out
    if point_only:
        return out
    if pairs:
        out["class"] = "contradicted"
        out["replicated_claims_within_contradicted_row"] = fallback(
            present, minimum
        )
    else:
        out["replicated_claims"] = fallback(present, minimum)
    return out


def check_c1(contrib: dict, ce: dict, where: str) -> int:
    """Make sure that each C1 row equals its source in ``contrib.json``.

    For allocation, the word, the ratio and the MSE of the rung must equal
    the D vs-full row. C1 stores no interval, so no interval can differ.
    For the horizon, the word and the pinball loss of the rung must equal
    D, and the Lyapunov-rank Harrell's C must equal its source.

    Returns
    -------
    int
        The number of C1 rows checked.

    Raises
    ------
    Refusal
        If a C1 row differs from its source. ``where`` names the seed.
    """
    checked = 0
    for system, res in ce["systems"].items():
        c1 = res.get("C1")
        if c1 is None:
            continue
        src = contrib["systems"][system]
        for hkey, kinds in c1["allocation"].items():
            for kind, b in kinds.items():
                lad = src["allocation"][hkey][kind]["ladder"]
                for rung, word in b["reading_vs_F"].items():
                    row = lad["vs_full"][rung]["mse_ratio"]
                    same = (
                        word == row.get("reading")
                        and b["ratio_vs_F"][rung] == row.get("ratio")
                        and b["mse"].get(rung) == lad["mse"].get(rung)
                    )
                    if not same:
                        raise Refusal(
                            f"{where}: C1 {system} H={hkey} {kind} {rung} "
                            "differs from D vs full"
                        )
                    checked += 1
        for kind, rungs in c1["horizon"].items():
            hb = src["horizon"][kind]
            for rung, r in rungs.items():
                if rung == "lyapunov_rank_c":
                    same = r == hb["lyapunov_rank"]["c_index"]
                else:
                    vs = hb["ladder"]["vs_full"].get(rung)
                    word = vs["pinball_ratio"].get("reading") if vs else None
                    same = r["reading_vs_F"] == word and (
                        r["pinball"] == hb["rows"][rung]["pinball_0.5"]
                    )
                if not same:
                    raise Refusal(
                        f"{where}: C1 {system} horizon {kind} {rung} differs "
                        "from D"
                    )
                checked += 1
    return checked


def check_records(records: list[dict], exploratory: bool) -> dict:
    """Make sure that the records meet the conditions of the rule or mode.

    The conditions are the refusals of the module docstring, except the
    reading words, the leaves and the C1 rows.

    Returns
    -------
    dict
        Metadata of the run: label, mode, seed count, minimum, seeds,
        repeated seeds, commits, preset and directories.

    Raises
    ------
    Refusal
        If a condition fails.
    """
    n = len(records)
    seeds = []
    for rec in records:
        contrib, ce = rec["contrib"], rec["ce"]
        seed = str(contrib["run"]["seed_id"])
        if not re.fullmatch(r"DEV-\d+", seed):
            raise Refusal(f"{rec['dir']}: not a development seed: {seed!r}")
        same = ce["run"]["dir"] == contrib["run"]["dir"]
        if ce["run"]["seed_id"] != seed or not same:
            raise Refusal(f"{rec['dir']}: ce.json of another run")
        if not ce.get("abd"):
            raise Refusal(f"{rec['dir']}: ce.json without its A/D record")
        if ce["abd"]["commit"] != contrib["analysis"]["commit"]:
            raise Refusal(f"{rec['dir']}: ce.json read another A/D commit")
        seeds.append(seed)
    commits = {
        r[k]["analysis"]["commit"] for r in records for k in ("contrib", "ce")
    }
    if len(commits) != 1:
        raise Refusal(f"different analysis commits: {sorted(commits)}")
    presets = {r["contrib"]["run"].get("preset") for r in records}
    if len(presets) != 1:
        raise Refusal(f"runs of different presets: {sorted(map(str, presets))}")
    dirty = any(
        r[k]["analysis"]["dirty"] for r in records for k in ("contrib", "ce")
    )
    repeated = n - len(set(seeds))
    if exploratory:
        if n < 2:
            raise Refusal("at least two seeds are needed")
        minimum = math.ceil(RULE_MINIMUM * n / RULE_SEEDS)
        label = (
            f"DEVELOPMENT ({', '.join(dict.fromkeys(seeds))}): EXPLORATORY "
            f"replication count (--exploratory: N = {n}, at least {minimum} "
            f"of {n}), not the M-6 rule, not a hypothesis test"
        )
    else:
        if n != RULE_SEEDS:
            raise Refusal(
                f"N = {n}: the M-6 rule needs {RULE_SEEDS} seeds "
                "(--exploratory for another N)"
            )
        if sorted(seeds) != sorted(HELD_OUT):
            raise Refusal(
                f"seeds {seeds}: the M-6 rule compares the held-out "
                f"{HELD_OUT[0]} to {HELD_OUT[-1]} only (--exploratory)"
            )
        if dirty:
            raise Refusal("a record was made with uncommitted analysis code")
        minimum = RULE_MINIMUM
        label = LABEL
    return {
        "label": label,
        "mode": "exploratory" if exploratory else "rule",
        "n_seeds": n,
        "minimum": minimum,
        "seeds": seeds,
        "n_repeated_seeds": repeated,
        "analysis_commit": commits.pop(),
        "analysis_dirty": dirty,
        "preset": presets.pop(),
        "run_commits": [r["contrib"]["run"].get("commit") for r in records],
        "dirs": [str(r["dir"]) for r in records],
    }


def load(directory: Path) -> dict:
    """Return the two records of one seed.

    Raises
    ------
    Refusal
        If the text of a record contains "confirmatory" or "conf-" (any
        case).
    """
    out = {"dir": directory}
    for key, name in (("contrib", "contrib.json"), ("ce", "ce.json")):
        text = (directory / name).read_text()
        hit = FORBIDDEN.search(text)
        if hit:
            raise Refusal(f"{directory / name} contains {hit.group(0)!r}")
        out[key] = json.loads(text)
    return out


def replicate(records: list[dict], exploratory: bool) -> dict:
    """Return the replication record: metadata, rows, classes and summary.

    Raises
    ------
    Refusal
        If the records fail a check.
    """
    meta = check_records(records, exploratory)
    meta["c1_rows_checked"] = [
        check_c1(r["contrib"], r["ce"], str(r["dir"])) for r in records
    ]
    per_seed = [seed_rows(r["contrib"], r["ce"]) for r in records]
    keys = sorted(set().union(*per_seed))
    rows = []
    for key in keys:
        readings = [s.get(key) for s in per_seed]
        rows.append(
            {
                **dict(zip(ROW_FIELDS, key)),
                "readings": [r.word if r else None for r in readings],
                "claims": [
                    [c.text() for c in r.claims] if r else None
                    for r in readings
                ],
                **classify(readings, meta["minimum"]),
            }
        )
    summary: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        if row["family"] == C1_FAMILY:
            continue  # copies of D vs full, checked by check_c1
        counts = summary[row["family"]]
        counts[row["class"]] += 1
        counts["rows"] += 1
        if row["replicated_claims"]:
            counts["with replicated claim"] += 1
        if row["replicated_claims_within_contradicted_row"]:
            counts[WITHIN] += 1
        if row["n_absent"]:
            counts["absent on some seed"] += 1
    return {
        **meta,
        "rule": (
            "replicated: one claim-bearing reading on at least "
            f"{meta['minimum']} of {meta['n_seeds']} seeds and no pair of "
            "seeds with jointly unsatisfiable interval claims; "
            "contradicted: some such pair; replicated (point readings): "
            "the same count on a row whose claims are all point claims, "
            "which never contradict; else not replicated. Fallback: atomic "
            f"interval claims implied on at least {meta['minimum']} seeds "
            "and contradicted by none, listed as 'replicated claim', or as "
            f"'{WITHIN}' beneath a contradicted row. C1 rows are checked "
            "equal to D vs full and left out of the family counts."
        ),
        "constants": {
            "ratio_margin": RATIO_MARGIN,
            "retain_level": RETAIN_LEVEL,
            "near_zero": NEAR_ZERO,
            "heavy_tail": HEAVY_TAIL,
            "light_tail": LIGHT_TAIL,
            "unimodal_bc": UNIMODAL_BC,
        },
        "vocabulary": VOCABULARY,
        "tool": base.git_state(),
        "summary": {f: dict(c) for f, c in sorted(summary.items())},
        "rows": rows,
    }


# The four row classes, in the column order of the summary table.
CLASSES = ("replicated", POINT_CLASS, "contradicted", "not replicated")
# Family name of the C1 rows, which the counts leave out.
C1_FAMILY = "C1"


def markdown(record: dict) -> str:
    """Return the Markdown report of a replication record.

    The report has the summary by family, the claims of each word, and one
    table of rows for each family.
    """
    label = record["label"]
    seeds = record["seeds"]
    lines = [
        "# Phase J replication (rule M-6)",
        "",
        f"**{label}.** Seeds {', '.join(seeds)}; analysis commit "
        f"`{record['analysis_commit']}` (dirty: {record['analysis_dirty']}); "
        f"preset {record['preset']}; mode {record['mode']}, at least "
        f"{record['minimum']} of {record['n_seeds']}"
        + (
            f"; {record['n_repeated_seeds']} repeated seed(s)"
            if record["n_repeated_seeds"]
            else ""
        )
        + ". No pooling across seeds. Readings and claims are estimates on "
        "development seeds; no pass or fail.",
        "",
        f"Rule: {record['rule']}",
        "",
        "## Summary by family",
        "",
        f"C1 rows are display only: on every seed they equal their D "
        f"vs-full source ({', '.join(map(str, record['c1_rows_checked']))} "
        "checked per seed) and are not counted here.",
        "",
        "| family | rows | " + " | ".join(CLASSES) + " | with replicated "
        f"claim | {WITHIN} | absent on some seed |",
        "|---|---|" + "---|" * (len(CLASSES) + 3),
    ]
    for family, c in record["summary"].items():
        lines.append(
            f"| {family} | {c.get('rows', 0)} | "
            + " | ".join(
                str(c.get(k, 0))
                for k in (*CLASSES, "with replicated claim", WITHIN,
                          "absent on some seed")
            )
            + " |"
        )
    lines += [
        "",
        "## Claims of every reading word",
        "",
        "A word with claims `none` never contradicts and never counts toward "
        "the minimum. Point claims (marked point) count through the word "
        "only and never establish a contradiction or a fallback claim.",
        "",
        "| row type | word | claims |",
        "|---|---|---|",
    ]
    for kind, words in record["vocabulary"].items():
        for word, claims in words.items():
            lines.append(f"| {kind} | {word} | {claims} |")
    by_family: dict[str, list] = defaultdict(list)
    for row in record["rows"]:
        by_family[row["family"]].append(row)
    head = (
        "| system | decision | profile | horizon | item | "
        + " | ".join(seeds)
        + " | class | replicated reading or claims |"
    )
    rule = "|---|---|---|---|---|" + "---|" * len(seeds) + "---|---|"
    for family, rows in sorted(by_family.items()):
        lines += [
            "",
            f"## {family}"
            + (" (display only, not counted)" if family == C1_FAMILY else ""),
            "",
            head,
            rule,
        ]
        for row in rows:
            what = row["replicated_reading"] or "; ".join(
                row["replicated_claims"]
            )
            if row["class"] == "contradicted":
                first = row["contradicting_pairs"][0]
                within = "; ".join(
                    row["replicated_claims_within_contradicted_row"]
                )
                what = (
                    f"{seeds[first[0]]} {first[1]} vs {seeds[first[2]]} "
                    f"{first[3]}"
                    + (f"; {WITHIN}: {within}" if within else "")
                )
            elif row["replicated_claims"]:
                what = "replicated claim: " + what
            lines.append(
                f"| {row['system']} | {row['decision']} | {row['profile']} | "
                f"{row['horizon']} | {row['item']} | "
                + " | ".join(w if w is not None else "(absent)"
                             for w in row["readings"])
                + f" | {row['class']} | {what} |"
            )
    return base.label_tables("\n".join(lines) + "\n", label)


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code: 0, or 64 on refusal."""
    argv = sys.argv[1:] if argv is None else argv
    if any(FORBIDDEN.search(a) for a in argv):
        print("lpc_replicate: refused: confirmatory", file=sys.stderr)
        return 64
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args(argv)
    try:
        records = [load(d) for d in args.dirs]
        record = replicate(records, args.exploratory)
    except (Refusal, KeyError, ValueError, FileNotFoundError) as err:
        print(f"lpc_replicate: refused: {err!r}", file=sys.stderr)
        return 64
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replication.json").write_text(
        json.dumps(base.to_json(record), indent=1, allow_nan=False) + "\n"
    )
    (args.out / "replication.md").write_text(markdown(record))
    print(f"wrote {args.out}/replication.json and replication.md",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
