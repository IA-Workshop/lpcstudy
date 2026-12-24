"""Compute the primary contrast of each RQ5 test under one variation.

The study design is docs/study/proposal_and_methods_v3.md (v3). The
robustness sweep repeats four tests of RQ5 at changed settings. See test
T5f in docs/agent/notes/rq5/plan-t5cf.md, section 5. A *variation run*
gives the *primary contrast* of one test, for one held-out seed, at one
condition. A primary contrast is an estimate with a two-sided interval and
a null value. The analog forecaster *CP* (context parroting) copies the
future of the nearest past delay vector. The physics-based forecaster
*PLP* (latent-state propagation) estimates the hidden state, then
integrates the known equations.

* T5a: ``Q``, the mean squared error of the deployable CP-PLP hybrid over
  that of next-generation reservoir computing (NGRC). The null is 1.
* T5b: ``dF1``, the macro F1 (the mean F1 score over the response
  categories) of the diagnosis model with the deployable profile of the
  local predictability conditions (LPC) as inputs, minus that of the model
  with the noisy delay vector (empirical) as inputs. The null is 0.
* T5c: ``MAE(empirical) / MAE(LPC)`` of the shift predictors. The null is 1.
* T5e: the error reduction of the LPC policy minus that of the empirical
  policy. The null is 0.

The file ``overrides.json`` beside the output sets the condition
(``read_condition``). An empty file sets the base condition. Each run
writes its primary contrasts to ``primary.json`` and their bootstrap
resamples to ``primary_stars.npz``. The persistence reading
(``persistence``) then pairs a variation with the base condition of the
same seed. The resamples use the same random streams in every condition,
so they are paired. T5b and T5e train their models again on the training
seeds at the condition of the variation.

An *origin* is a pair (test state, noise draw). A *guard* is a short text
that withholds or qualifies an estimate. Every record has the development
label and "provisional thresholds".
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import joblib
import numpy as np

from lpc.randomness import make_rng
from lpcstudy.phase_j import analysis
from lpcstudy.phase_j import learner as phase_j_learner
from lpcstudy.rq5 import policy, shift, store, t5a, t5b_train
from lpcstudy.rq5.diagnosis import EMPTY_CLASS_FLAG, NOT_PRIMARY, paired_f1_bootstrap
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import CATEGORIES
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.rq5.sweep import (
    BASE_NOISE,
    BASE_SIZE,
    ENHANCED_SIZE,
    HYPER_SYSTEM,
    Primary,
    labeled_subset,
)
from lpcstudy.statistics.intervals import percentile_interval

OVERRIDES_FILE = "overrides.json"
"""Name of the file that sets the condition of a variation run."""
PRIMARY_FILE = "primary.json"
"""Name of the file of the primary contrasts of a run."""
STARS_FILE = "primary_stars.npz"
"""Name of the file of the bootstrap resamples of the primary contrasts."""
SWEEP_DIR = "t5f"
"""Name of the directory of the robustness sweep, under the store root."""
CACHE_DIR = "cache"
"""Name of the model cache directory, under the sweep directory."""
STEPS_PER_LT = 30
"""Number of steps in one Lyapunov time."""
LEVEL = 0.95
"""Confidence level of the two-sided intervals (dimensionless)."""
RESAMPLES = 2000
"""Number of bootstrap resamples."""
STREAM = ("t5f",)
"""Extra label of the random streams of the robustness sweep."""
CHANGED_CELL = (0.02, 10_000)
"""The unseen condition of the changed-condition rows of T5b and T5e.

The values are the noise level (fraction of sigma_x) and the library size.
"""
NOISE_PAIRS: dict[float, tuple[CellSpec, CellSpec]] = {
    0.005: (CellSpec("", 0.005, 10_000), CellSpec("", 0.01, 10_000)),
    0.02: (CellSpec("", 0.02, 10_000), CellSpec("", 0.05, 10_000)),
}
"""The T5c pair of conditions of each noise row, keyed by noise level.

The pair starts at the noise level of the row. No pair starts at 5 %
noise, so T5c does not run the 5 % row.
"""
LIB_AT_2PCT = (CellSpec("", 0.02, 10_000), CellSpec("", 0.02, 100_000))
"""The library pair at 2 % noise. The 2 % noise row reads it as ``|lib``."""
LIBRARY_PAIRS: dict[int, tuple[CellSpec, CellSpec]] = {
    1_000: (CellSpec("", 0.01, 1_000), CellSpec("", 0.01, 3_162)),
    3_162: (CellSpec("", 0.01, 3_162), CellSpec("", 0.01, 10_000)),
    31_623: (CellSpec("", 0.01, 10_000), CellSpec("", 0.01, 31_623)),
    100_000: (CellSpec("", 0.01, 31_623), CellSpec("", 0.01, 100_000)),
}
"""The T5c pair of conditions of each library row, keyed by library size.

A row below the base size reads the adjacent pair that starts at its size.
A row above the base size reads the adjacent pair that ends at its size.
"""
TRANSFER_PAIRS: dict[str, tuple[CellSpec, CellSpec]] = {
    "C1": (CellSpec("", 0.02, 10_000), CellSpec("", 0.02, 100_000)),
    "C2": (CellSpec("", 0.02, 10_000), CellSpec("", 0.05, 10_000)),
}
"""The changed conditions of T5c (keys ``C1`` and ``C2``).

C1 is the library pair at 2 % noise. A model trained on the library pair at
1 % noise predicts it. C2 is the noise pair from 2 % to 5 %. A model trained
on the noise pair from 1 % to 2 % predicts it.
"""
TRANSFER_SOURCE = {"C1": "lib", "C2": "noise"}
"""The base modification that trains the model of each changed condition."""
CORE: tuple[str, ...] = ("lorenz63", "rossler", "chua")
"""The three core systems."""
D10 = "D10"
"""Variant name of the rossler_hyper cells with embedding dimension 10.

The driver runs these cells at the preset ``rq5hd``.
"""


@dataclass(frozen=True)
class Condition:
    """Hold the condition of one variation run. The defaults are the base.

    Attributes
    ----------
    noise : float
        Noise level, as a fraction of sigma_x (dimensionless).
    size : int
        Library size (points).
    horizon : int
        Horizon at which T5a and T5c read their contrasts (steps).
    fraction : float
        Fraction of the labeled training states to use, the earliest in
        time order (dimensionless).
    recalibration : int or None
        Number of recalibration states, or None if the condition does not
        change. These are the earliest test states of the evaluated seed at
        the changed condition. They join the training data.
    cross : str
        Cross-system mode: ``"none"``, ``"loso"`` (leave one system out) or
        ``"to_hyper"`` (train on the core systems, test on rossler_hyper).
    systems : tuple[str, ...]
        Systems of the row. Empty means the systems of the test.
    variant : str
        Cell variant: ``"D10"`` for the rossler_hyper row with embedding
        dimension 10, else empty.
    """

    noise: float = BASE_NOISE
    size: int = BASE_SIZE
    horizon: int = STEPS_PER_LT
    fraction: float = 1.0
    recalibration: int | None = None
    cross: str = "none"
    systems: tuple[str, ...] = ()
    variant: str = ""

    @property
    def theta(self) -> float:
        """Return the failure tolerance theta of T5b at this noise level.

        The tolerance is 0.3 at 5 % noise and above, else 0.2. See
        ``t5a.theta_primary``.
        """
        return t5a.theta_primary(self.noise)


def read_condition(directory: Path) -> Condition | None:
    """Return the condition in ``overrides.json``, or None with no such file.

    The keys are ``noise``, ``library_size``, ``horizons_lt`` (in Lyapunov
    times, rounded to steps), ``train_fraction``, ``recalibration``,
    ``cross_system`` and ``systems``. A ``systems`` value with the suffix
    ``_D10`` selects the variant D10. An absent key keeps the base value.

    Raises
    ------
    ValueError
        If the file has an unknown key.
    """
    path = directory / OVERRIDES_FILE
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    unknown = set(record) - {
        "noise", "library_size", "horizons_lt", "train_fraction",
        "recalibration", "cross_system", "systems",
    }
    if unknown:
        raise ValueError(f"unknown overrides {sorted(unknown)}")
    return Condition(
        noise=float(record.get("noise", BASE_NOISE)),
        size=int(record.get("library_size", BASE_SIZE)),
        horizon=round(STEPS_PER_LT * float(record.get("horizons_lt", 1.0))),
        fraction=float(record.get("train_fraction", 1.0)),
        recalibration=(
            int(record["recalibration"]) if "recalibration" in record else None
        ),
        cross=str(record.get("cross_system", "none")),
        systems=(
            (str(record["systems"]).removesuffix(f"_{D10}"),)
            if "systems" in record else ()
        ),
        variant=D10 if str(record.get("systems", "")).endswith(f"_{D10}") else "",
    )


def store_root(directory: Path) -> Path:
    """Return the store root of a variation directory ``<root>/t5f/...``.

    The root is the parent of the nearest directory named ``t5f``. The
    search starts at ``directory`` itself.

    Raises
    ------
    ValueError
        If no ancestor is named ``t5f``.
    """
    for parent in (directory, *directory.parents):
        if parent.name == SWEEP_DIR:
            return parent.parent
    raise ValueError(f"{directory} is not under a {SWEEP_DIR!r} directory")


def contrast(
    star: np.ndarray, estimate: float, null: float, guard: str = ""
) -> Primary:
    """Return a ``Primary`` with the two-sided percentile interval of ``star``.

    ``star`` holds the bootstrap resamples of the contrast. The interval
    applies the failure rule of ``intervals.percentile_interval``. If a
    resample fails and ``guard`` is empty, the guard is
    "<count> non-finite resamples".
    """
    lower, upper, failed = percentile_interval(star, LEVEL)
    if failed and not guard:
        guard = f"{failed} non-finite resamples"
    return Primary(float(estimate), float(lower), float(upper), null, guard)


def withheld(null: float, guard: str) -> Primary:
    """Return a ``Primary`` with NaN values, the null and the guard only."""
    return Primary(float("nan"), float("nan"), float("nan"), null, guard)


def write_summary(
    directory: Path,
    test: str,
    seed_id: str,
    primaries: Mapping[str, Primary],
    stars: Mapping[str, np.ndarray],
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Write ``primary.json`` and ``primary_stars.npz``, and return the summary.

    Parameters
    ----------
    directory : Path
        Output directory. The function makes it if it does not exist.
    test, seed_id : str
        Name of the test (``"t5a"``) and development seed ID.
    primaries, stars : Mapping
        Primary contrast and bootstrap resamples of each key. In the file
        ``primary_stars.npz``, each "/" of a key changes to "~".
    extra : Mapping or None
        Other summary keys.

    Returns
    -------
    dict
        Keys ``test``, ``label``, ``primaries``, ``primary`` (the
        ``average`` entry if there is one, else the first), the ``extra``
        keys and ``cache`` (a copy of ``CACHE_STATS``).

    Raises
    ------
    FileExistsError
        If ``primary.json`` exists. A run never writes over an earlier one.
    """
    first = "average" if "average" in primaries else next(iter(primaries))
    summary = {
        "test": test,
        "label": f"{analysis.LABEL.format(seed_id=seed_id)}; provisional thresholds",
        "primaries": {k: asdict(v) for k, v in primaries.items()},
        "primary": asdict(primaries[first]),
        **(extra or {}),
    }
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / PRIMARY_FILE).exists():
        raise FileExistsError(f"{directory / PRIMARY_FILE} already written")
    summary["cache"] = dict(CACHE_STATS)
    (directory / PRIMARY_FILE).write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float)
    )
    np.savez(directory / STARS_FILE, **{k.replace("/", "~"): v for k, v in stars.items()})
    return summary


def read_stars(directory: Path) -> dict[str, np.ndarray]:
    """Return the bootstrap resamples of the primary contrasts of a run.

    Each "~" of a file key changes back to "/".
    """
    with np.load(directory / STARS_FILE) as data:
        return {k.replace("~", "/"): data[k] for k in data.files}


CACHE_STATS = {"hits": 0, "built": 0}
"""Counts of the cached models that this process read (``hits``) and built.

Every summary records them.
"""


def _cached(root: Path, name: str, build: Callable[[], object]) -> object:
    """Return a cached value, or build it with ``build`` and write it.

    The cache file is ``<root>/t5f/cache/<name>.joblib``. The function adds
    one to the ``hits`` or the ``built`` count of ``CACHE_STATS``.
    """
    path = root / SWEEP_DIR / CACHE_DIR / f"{name}.joblib"
    if path.exists():
        CACHE_STATS["hits"] += 1
        return joblib.load(path)
    CACHE_STATS["built"] += 1
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(value, path)
    return value


def t5a_variation(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    condition: Condition,
    n_resamples: int = RESAMPLES,
) -> dict[str, object]:
    """Return the T5a summary of one seed at one condition, for each system.

    The contrast is ``Q`` at ``condition.horizon``, on the first
    ``t5a.PRIMARY_ORIGINS`` states. It has a two-sided 95 % percentile
    interval and the null 1. The function reads only the files
    ``deployable.npz`` and ``ngrc_errors.npz`` of each cell. A cell with no
    NGRC errors gets the guard "NGRC errors not fitted for this cell" and
    ``missing`` in its record. The summary counts it and does not drop it.

    Returns
    -------
    dict
        The summary of ``write_summary``, with the records of the systems
        under the key ``systems``.

    Raises
    ------
    ValueError
        If the horizon is outside the stored steps.
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    first, step = slice(0, t5a.PRIMARY_ORIGINS), condition.horizon
    primaries, stars, records = {}, {}, {}
    for system in condition.systems or spec.systems:
        label = CellSpec(
            system, condition.noise, condition.size, condition.variant
        ).label
        directory = store.cell_directory(root, seed_id, system, label)
        errors_a = store.read_deployable(directory)[t5a.ERRORS_A_KEY]
        if not (directory / store.NGRC_FILE).exists():
            primaries[system] = withheld(1.0, "NGRC errors not fitted for this cell")
            records[system] = {"cell": label, "missing": True}
            continue
        errors_b = store.read_ngrc(directory)[t5a.ERRORS_B_KEY]
        if not 0 < step <= errors_b.shape[-1]:
            raise ValueError(f"horizon {step} outside the stored steps")
        column = slice(step - 1, step)
        record, star = t5a.q_bootstrap(
            [t5a.origin_losses(errors_a[first, :, column])[:, 0]],
            [t5a.origin_losses(errors_b[first, :, column])[:, 0]],
            rng_seed, system, seed_id, n_resamples=n_resamples, stream_extra=STREAM,
        )
        primaries[system] = contrast(star, record.q_hat, 1.0)
        stars[system] = star
        records[system] = {"q": record.q_hat, "cell": label, "horizon_steps": step}
    return write_summary(out_dir, "t5a", seed_id, primaries, stars, {"systems": records})


def _earliest(table: t5b_train.OriginTable, states: int) -> t5b_train.OriginTable:
    """Return a copy of ``table`` in which only the first ``states`` count.

    The origins of the later states get the code ``NOT_PRIMARY``.
    """
    keep = np.arange(table.codes.shape[0])[:, None] < states
    return replace(table, codes=np.where(keep, table.codes, NOT_PRIMARY))


def _after(table: t5b_train.OriginTable, states: int) -> t5b_train.OriginTable:
    """Return a copy of ``table`` in which the first ``states`` do not count.

    The origins of those states get the code ``NOT_PRIMARY``.
    """
    keep = np.arange(table.codes.shape[0])[:, None] >= states
    return replace(table, codes=np.where(keep, table.codes, NOT_PRIMARY))


def _tables(
    root: Path, seeds: Sequence[str], system: str, noise: float, size: int,
    theta: float, fraction: float, prefix: str = "",
) -> dict[str, t5b_train.OriginTable]:
    """Return the T5b origin table of one cell for each training seed.

    Each table keeps only the earliest ``fraction`` of its states. The key
    is ``prefix`` followed by the seed ID. The tolerance ``theta`` sets the
    failed origins.
    """
    label = CellSpec(system, noise, size).label
    out = {}
    for seed in seeds:
        table = t5b_train.build_table(
            store.cell_directory(root, seed, system, label),
            theta=theta, noise=noise, size=size,
        )
        states = labeled_subset(table.codes.shape[0], fraction).stop
        out[f"{prefix}{seed}"] = _earliest(table, states)
    return out


def _score_t5b(
    fits: Sequence, categories: Sequence[str], table: t5b_train.OriginTable,
    seed_id: str, system: str, rng_seed: int, n_resamples: int,
) -> tuple[Primary, np.ndarray | None]:
    """Return the T5b contrast of two fitted models on one table.

    ``fits`` holds the LPC fit, then the empirical fit. The rows are the
    counted origins with a category in ``categories``. The result is
    withheld if there is no such row, or if the input width differs from
    that of a fit. The guard is "empty class resamples" if the share of
    resamples with an empty class is above ``EMPTY_CLASS_FLAG``.

    Returns
    -------
    tuple
        The contrast, and its bootstrap resamples or None.
    """
    rows = table.primary & np.isin(
        table.codes, np.searchsorted(np.asarray(CATEGORIES), list(categories))
    )
    if not rows.any():
        return withheld(0.0, "no failed origin in the evaluated states"), None
    lpc, emp = t5b_train.family_features(table, rows)
    matrix_lpc, matrix_emp = lpc[fits[0].name], emp[fits[1].name]
    if (
        matrix_lpc.shape[1] != fits[0].model.n_features_in_
        or matrix_emp.shape[1] != fits[1].model.n_features_in_
    ):
        return withheld(0.0, "input width differs from the training systems"), None
    state, _ = np.nonzero(rows)
    boot = paired_f1_bootstrap(
        np.asarray(CATEGORIES)[table.codes[rows]],
        fits[0].model.predict(matrix_lpc), fits[1].model.predict(matrix_emp),
        state, np.zeros(len(state), dtype=int), table.codes.shape[0], rng_seed,
        system, (seed_id,), n_resamples=n_resamples, labels=categories,
    )
    guard = "empty class resamples" if boot.empty_share > EMPTY_CLASS_FLAG else ""
    return contrast(boot.delta, boot.delta_hat, 0.0, guard), boot.delta


def _t5b_system(
    root: Path, seed_id: str, system: str, condition: Condition, theta: float,
    train_seeds: Sequence[str], recalibration: int, learner: phase_j_learner.Learner,
    n_resamples: int,
) -> tuple[Primary, np.ndarray | None]:
    """Return the T5b contrast of one system at one condition.

    The training pool depends on the condition:

    * cross-system: the other core systems at the base condition
    * changed condition: the system at the base condition, evaluated at
      ``CHANGED_CELL``
    * else: the system at the condition.

    If ``recalibration`` is above 0, the earliest ``recalibration`` states
    of the evaluated seed join the pool. If ``condition.recalibration`` is
    set, the R run and the R = 0 run both evaluate only the later states.
    The fitted models go into the cache. The result is withheld if the
    input widths differ or if the classes are too few.

    Returns
    -------
    tuple
        The contrast, and its bootstrap resamples or None.
    """
    if condition.cross != "none":
        sources = [s for s in CORE if s != system]
        train = {}
        for other in sources:
            train.update(_tables(
                root, train_seeds, other, BASE_NOISE, BASE_SIZE, theta,
                condition.fraction, f"{other}/",
            ))
        noise, size = BASE_NOISE, BASE_SIZE
        name = f"cross-{system}"
    else:
        changed = condition.recalibration is not None
        noise, size = CHANGED_CELL if changed else (condition.noise, condition.size)
        base = (BASE_NOISE, BASE_SIZE) if changed else (noise, size)
        train = _tables(
            root, train_seeds, system, *base, theta, condition.fraction
        )
        name = f"{system}-{base[0]:g}-{base[1]}"
    evaluated = t5b_train.build_table(
        store.cell_directory(
            root, seed_id, system, CellSpec(system, noise, size).label
        ),
        theta=theta, noise=noise, size=size,
    )
    widths = {t.history.shape[-1] for t in (*train.values(), evaluated)}
    if len(widths) > 1:
        return withheld(0.0, "input width differs from the training systems"), None
    if recalibration:
        train["recalibration"] = _earliest(evaluated, recalibration)
    if condition.recalibration:
        # The R = 0 run evaluates the same states as the R run.
        evaluated = _after(evaluated, condition.recalibration)
    tag = f"t5b-{name}-th{theta:g}-f{condition.fraction:g}"
    if recalibration:
        tag += f"-r{recalibration}-{seed_id}"

    def build() -> dict:
        """Return the keys estimable, fits and categories of the pool fit."""
        result = t5b_train.train_system(train, learner)
        return {k: result.get(k) for k in ("estimable", "fits", "categories")}

    fitted = _cached(root, tag, build)
    if not fitted["estimable"]:
        return withheld(0.0, "not estimable (class count)"), None
    return _score_t5b(
        fitted["fits"], fitted["categories"], evaluated, seed_id, system,
        learner.seed, n_resamples,
    )


def _average(
    parts: Mapping[str, tuple[Primary, np.ndarray | None]], null: float
) -> tuple[Primary, np.ndarray | None]:
    """Return the mean contrast over the systems with an estimate.

    Only systems with no guard and with resamples count. The resamples of
    those systems are averaged element by element. With no such system,
    the result is withheld with the guard "no estimable system".
    """
    ok = {k: v for k, v in parts.items() if not v[0].guard and v[1] is not None}
    if not ok:
        return withheld(null, "no estimable system"), None
    star = np.mean([v[1] for v in ok.values()], axis=0)
    estimate = float(np.mean([v[0].estimate for v in ok.values()]))
    return contrast(star, estimate, null), star


def _collect(
    primaries: dict[str, Primary], stars: dict[str, np.ndarray],
    parts: Mapping[str, tuple[Primary, np.ndarray | None]], suffix: str = "",
    null: float = 0.0, sets: dict[str, list[str]] | None = None,
) -> None:
    """Add the contrast of each system and of their average, in place.

    The keys are the system names and ``average``, each followed by
    ``suffix``. If ``sets`` is given, it gets the sorted systems of the
    average under the key ``average`` plus ``suffix``.
    """
    if sets is not None:
        sets["average" + suffix] = sorted(
            k for k, v in parts.items() if not v[0].guard and v[1] is not None
        )
    for system, (primary, star) in parts.items():
        primaries[system + suffix] = primary
        if star is not None:
            stars[system + suffix] = star
    primary, star = _average(parts, null)
    primaries["average" + suffix] = primary
    if star is not None:
        stars["average" + suffix] = star


def t5b_variation(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    condition: Condition,
    train_seeds: Sequence[str] = t5b_train.TRAIN_SEEDS,
    n_resamples: int = RESAMPLES,
) -> dict[str, object]:
    """Return the T5b summary of one seed at one condition: ``dF1``.

    The models train again on ``train_seeds`` at the condition, with its
    labeled fraction, cross-system pool and recalibration states. They are
    then read on the held-out seed. There is one contrast for each system
    and one for the average over the estimable systems. With recalibration,
    the R = 0 run has keys with the suffix ``|R0``. A guard replaces the
    estimate in two cases: a library size with no CP enhancement (a larger
    CP library, ``sweep.ENHANCED_SIZE``), and a model that cannot read the
    history of another system. At 5 % noise and above, with no
    recalibration, the 1 % base condition read at theta 0.3 is a comparator
    (key suffix ``|theta0.3-base``, summary key ``comparator``). The summary
    key ``average_systems`` gives the systems of each average.

    Raises
    ------
    guard.RQ5Refusal
        If a seed is not available to RQ5 code (``guard.resolve_seed``).
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    for seed in (*train_seeds, seed_id):
        resolve_seed(seed)
    learner = phase_j_learner.Learner(rng_seed)
    systems = (
        (HYPER_SYSTEM,) if condition.cross == "to_hyper"
        else condition.systems or spec.systems
    )
    primaries: dict[str, Primary] = {}
    stars: dict[str, np.ndarray] = {}
    if ENHANCED_SIZE[condition.size] is None:
        for system in (*systems, "average"):
            primaries[system] = withheld(0.0, "no CP enhancement (n/a)")
        return write_summary(out_dir, "t5b", seed_id, primaries, stars)
    runs = [(condition.recalibration or 0, "")]
    if condition.recalibration is not None:
        runs.append((0, "|R0"))
    sets: dict[str, list[str]] = {}
    for recalibration, suffix in runs:
        parts = {
            system: _t5b_system(
                root, seed_id, system, condition, condition.theta, train_seeds,
                recalibration, learner, n_resamples,
            )
            for system in systems
        }
        _collect(primaries, stars, parts, suffix, sets=sets)
    extra: dict[str, object] = {"average_systems": sets}
    if condition.noise >= 0.05 - 1e-12 and condition.recalibration is None:
        base = replace(condition, noise=BASE_NOISE)
        parts = {
            system: _t5b_system(
                root, seed_id, system, base, condition.theta, train_seeds, 0,
                learner, n_resamples,
            )
            for system in systems
        }
        comparator: dict[str, Primary] = {}
        _collect(comparator, stars, parts, "|theta0.3-base", sets=sets)
        extra["comparator"] = {k: asdict(v) for k, v in comparator.items()}
    return write_summary(out_dir, "t5b", seed_id, primaries, stars, extra)


def _slice_origins(
    origins: policy.SeedOrigins, start: int, stop: int
) -> policy.SeedOrigins:
    """Return the origins of the states ``start`` to ``stop - 1``.

    The rows are in state order, with ``origins.draws`` rows for each state.
    """
    rows = slice(start * origins.draws, stop * origins.draws)
    return replace(
        origins,
        features={k: v[rows] for k, v in origins.features.items()},
        base=origins.base[rows],
        loss_cp=origins.loss_cp[rows],
        loss_plp=origins.loss_plp[rows],
    )


def _count(origins: policy.SeedOrigins) -> int:
    """Return the number of states of ``origins``."""
    return len(origins.base) // origins.draws


def _t5e_system(
    root: Path, seed_id: str, system: str, condition: Condition,
    train_seeds: Sequence[str], recalibration: int, learner: phase_j_learner.Learner,
    n_resamples: int,
) -> tuple[Primary, np.ndarray | None]:
    """Return the T5e contrast of one system at one condition.

    The policy models train on the system at the base condition if the
    condition changes, and evaluate at ``CHANGED_CELL``. Else they train
    and evaluate at the condition. The recalibration states work as in
    ``_t5b_system``. The fitted models go into the cache.

    Returns
    -------
    tuple
        The contrast at the primary budget, and its bootstrap resamples.
    """
    changed = condition.recalibration is not None
    noise, size = CHANGED_CELL if changed else (condition.noise, condition.size)
    base = (BASE_NOISE, BASE_SIZE) if changed else (noise, size)

    def load(seed: str, cell: tuple[float, int]) -> policy.SeedOrigins:
        """Return the stored origins of one seed at one cell."""
        directory = store.cell_directory(
            root, seed, system, CellSpec(system, *cell).label
        )
        return policy.load_origins(directory)

    train = []
    for seed in train_seeds:
        origins = load(seed, base)
        stop = labeled_subset(_count(origins), condition.fraction).stop
        train.append(_slice_origins(origins, 0, stop))
    names = list(train_seeds)
    evaluated = load(seed_id, (noise, size))
    skip = condition.recalibration or 0
    if recalibration:
        train.append(_slice_origins(evaluated, 0, recalibration))
        names.append("recalibration")
    if skip:
        # The R run and the R = 0 run evaluate the same states, after the
        # recalibration states. The resampler draws over all states, so the
        # resamples align with those of the base condition.
        evaluated = _slice_origins(evaluated, skip, _count(evaluated))
    tag = f"t5e-{system}-{base[0]:g}-{base[1]}-f{condition.fraction:g}"
    if recalibration:
        tag += f"-r{recalibration}-{seed_id}"
    fitted = _cached(
        root, tag,
        lambda: policy.train_system(
            train, names, learner.seed, learner.grid, with_oof=False
        )["models"],
    )
    base_loss = evaluated.base[None]
    predictions = [
        policy.predict_gains(fitted[family], evaluated.features[key])[None]
        for family, key in (("lpc", "lpc"), ("emp", fitted["emp_name"]))
    ]
    result = policy.evaluate_system(
        base_loss, evaluated.loss_cp[None], evaluated.loss_plp[None],
        predictions[0], predictions[1], policy.COSTS[system], evaluated.draws,
        (seed_id,), system, learner.seed, n_resamples, skip_states=skip,
    )
    point = result["budgets"][str(policy.PRIMARY)]
    star = result["samples"]["lpc"] - result["samples"]["emp"]
    estimate = point["lpc"]["reduction"] - point["emp"]["reduction"]
    return contrast(star, estimate, 0.0), star


def t5e_variation(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    condition: Condition,
    train_seeds: Sequence[str] = policy.TRAIN_SEEDS,
    n_resamples: int = RESAMPLES,
) -> dict[str, object]:
    """Return the T5e summary of one seed at one condition.

    The contrast is the error reduction of the LPC policy minus that of the
    empirical policy, at the primary budget ``policy.PRIMARY``. The policy
    models train again on ``train_seeds`` at the condition. They are then
    applied to the held-out seed. There is one contrast for each system and
    one for the average over the systems. A library size with no CP
    enhancement gets the guard "no CP enhancement (n/a)".

    Raises
    ------
    guard.RQ5Refusal
        If a seed is not available to RQ5 code (``guard.resolve_seed``).
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    for seed in (*train_seeds, seed_id):
        resolve_seed(seed)
    learner = phase_j_learner.Learner(rng_seed)
    primaries: dict[str, Primary] = {}
    stars: dict[str, np.ndarray] = {}
    if ENHANCED_SIZE[condition.size] is None:
        for system in (*spec.systems, "average"):
            primaries[system] = withheld(0.0, "no CP enhancement (n/a)")
        return write_summary(out_dir, "t5e", seed_id, primaries, stars)
    runs = [(condition.recalibration or 0, "")]
    if condition.recalibration is not None:
        runs.append((0, "|R0"))
    sets: dict[str, list[str]] = {}
    for recalibration, suffix in runs:
        parts = {
            system: _t5e_system(
                root, seed_id, system, condition, train_seeds, recalibration,
                learner, n_resamples,
            )
            for system in spec.systems
        }
        _collect(primaries, stars, parts, suffix, sets=sets)
    return write_summary(
        out_dir, "t5e", seed_id, primaries, stars, {"average_systems": sets}
    )


def _pair_rows(
    root: Path, seed_id: str, system: str,
    pair: tuple[CellSpec, CellSpec], step: int, fraction: float,
) -> shift.ShiftData:
    """Return the T5c shift data of one pair of conditions at one horizon.

    ``step`` is the horizon (steps). ``fraction`` is the fraction of the
    training states to use.

    Raises
    ------
    ValueError
        If ``step`` is not one of the stored oracle horizons.
    """
    base_dep, base_ora = shift.load_condition(root, seed_id, system, pair[0])
    _, mod_ora = shift.load_condition(root, seed_id, system, pair[1])
    horizons = [int(h) for h in base_ora["oracle_horizons"]]
    if step not in horizons:
        raise ValueError(f"horizon {step} is not among the stored {horizons}")
    data, _ = shift.shift_data(
        base_dep, base_ora, mod_ora, horizons.index(step), seed_id,
        shift.condition_inputs(base_dep, base_ora), fraction,
    )
    return data


def _t5c_row(
    root: Path, seed_id: str, system: str, pair: tuple[CellSpec, CellSpec],
    condition: Condition, learner: phase_j_learner.Learner, n_resamples: int,
    sources: Sequence[tuple[str, tuple[CellSpec, CellSpec]]] = (),
    recalibration: int = 0,
) -> tuple[Primary, np.ndarray | None]:
    """Return the T5c contrast of one pair, and its bootstrap resamples.

    With ``sources``, the model trains on the pairs of the source systems,
    then on the earliest ``recalibration`` training states of the target
    (``shift.transfer_data``). It is withheld if the empirical input widths
    differ. The guard is "label noise (B1)" if the label-noise guard
    (output keys "b1_*") fires, and "thin meaningful states" if there are
    too few meaningful states.
    """
    data = _pair_rows(root, seed_id, system, pair, condition.horizon, condition.fraction)
    if sources:
        parts = [
            _pair_rows(root, seed_id, other, source, condition.horizon, condition.fraction)
            for other, source in sources
        ]
        if any(
            p.inputs["empirical"].shape[-1] != data.inputs["empirical"].shape[-1]
            for p in parts
        ):
            return withheld(1.0, "empirical input width differs from the source"), None
        data = shift.transfer_data(parts, data, recalibration)
    draws: dict[str, np.ndarray] = {}
    result = shift.analyze_shift(
        data, learner, lambda: make_rng(learner.seed, system, "bootstrap", "rq5-t5c"),
        resamples=n_resamples, draws_out=draws,
    )
    row = result["readings"]["mae_empirical_over_lpc"]
    guards = []
    if result["guards"]["b1_all"]["fires"]:
        guards.append("label noise (B1)")
    if result["guards"]["thin_meaningful"]:
        guards.append("thin meaningful states")
    return contrast(draws["primary"], row["value"], 1.0, "; ".join(guards)), draws["primary"]


def _t5c_plan(
    condition: Condition, system: str
) -> dict[str, tuple[tuple[CellSpec, CellSpec], list]]:
    """Return the T5c keys of one system, each with its target and sources.

    Each value is (target pair, list of (source system, source pair)). The
    keys depend on the row:

    * cross-system: ``|lib`` and ``|noise``, with the other core systems as
      sources
    * changed condition: ``|C1`` and ``|C2``, with the base modification of
      the same system as source
    * noise row: ``|noise`` from ``NOISE_PAIRS``, and ``|lib`` at 2 %
    * library row: ``|lib`` from ``LIBRARY_PAIRS``
    * base: ``|lib`` and ``|noise`` of ``shift.MODIFICATIONS``.

    Raises
    ------
    ValueError
        If a noise row has no pair in ``NOISE_PAIRS``.
    """
    lib, noise = shift.MODIFICATIONS["lib"], shift.MODIFICATIONS["noise"]
    if condition.cross != "none":
        others = [s for s in CORE if s != system]
        return {
            f"{system}|{key}": (pair, [(o, pair) for o in others])
            for key, pair in (("lib", lib), ("noise", noise))
        }
    if condition.recalibration is not None:
        return {
            f"{system}|{name}": (
                TRANSFER_PAIRS[name],
                [(system, shift.MODIFICATIONS[TRANSFER_SOURCE[name]])],
            )
            for name in TRANSFER_PAIRS
        }
    if condition.noise != BASE_NOISE:
        if condition.noise not in NOISE_PAIRS:
            raise ValueError(
                f"no T5c pair for the {condition.noise:g} noise row (AM-43)"
            )
        plan = {f"{system}|noise": (NOISE_PAIRS[condition.noise], [])}
        if condition.noise == 0.02:
            plan[f"{system}|lib"] = (LIB_AT_2PCT, [])
        return plan
    if condition.size != BASE_SIZE:
        return {f"{system}|lib": (LIBRARY_PAIRS[condition.size], [])}
    return {f"{system}|lib": (lib, []), f"{system}|noise": (noise, [])}


def t5c_variation(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    condition: Condition,
    n_resamples: int = RESAMPLES,
) -> dict[str, object]:
    """Return the T5c summary of one seed at one condition, for each pair.

    The contrast is ``R = MAE(empirical) / MAE(LPC)``. The keys are:

    * ``<system>|lib`` and ``<system>|noise`` for the base pairs
    * the pair that a noise or a library row names (``NOISE_PAIRS``,
      ``LIBRARY_PAIRS``)
    * ``<system>|C1`` and ``<system>|C2``, each also with ``|R0``, for the
      changed conditions
    * the base pairs with a pooled source, for the cross-system rows.

    A guard is set if the label-noise guard fires or if there are too few
    meaningful states.
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    learner = phase_j_learner.Learner(rng_seed)
    systems = (
        (HYPER_SYSTEM,) if condition.cross == "to_hyper"
        else condition.systems or spec.systems
    )
    primaries: dict[str, Primary] = {}
    stars: dict[str, np.ndarray] = {}
    runs = [(condition.recalibration or 0, "")]
    if condition.recalibration is not None:
        runs.append((0, "|R0"))
    for system in systems:
        for key, (pair, sources) in _t5c_plan(condition, system).items():
            pair = tuple(replace(c, variant=condition.variant) for c in pair)
            for recalibration, suffix in runs:
                primary, star = _t5c_row(
                    root, seed_id, system, pair, condition, learner, n_resamples,
                    sources, recalibration,
                )
                primaries[key + suffix] = primary
                if star is not None:
                    stars[key + suffix] = star
    return write_summary(out_dir, "t5c", seed_id, primaries, stars)
