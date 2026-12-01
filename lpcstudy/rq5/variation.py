"""Variation-aware analyses for the T5f sweep (AM-39, AM-40).

A variation run evaluates one held-out seed at one condition. It is selected by
an ``overrides.json`` beside the output (``read_condition``); an empty file is
the base condition. Each run writes its primary contrasts (``primary.json``)
and their resampled values (``primary_stars.npz``), so that the persistence
reading can pair a variation with the base of the same seed. Models of T5b and
T5e are retrained on the training seeds at the variation's condition. The
resamples use the same streams in every condition, which pairs them.

Every record carries the development label and "provisional thresholds".
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import joblib
import numpy as np

from lpcstudy import contribution as ctb
from lpcstudy.data import make_rng
from lpcstudy.rq5 import policy, shift, store, t5a, t5b_train
from lpcstudy.rq5.diagnosis import EMPTY_CLASS_FLAG, NOT_PRIMARY, paired_f1_bootstrap
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import CATEGORIES
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.statistics import percentile_interval
from lpcstudy.rq5.sweep import (
    BASE_NOISE,
    BASE_SIZE,
    ENHANCED_SIZE,
    HYPER_SYSTEM,
    Primary,
    labeled_subset,
)

OVERRIDES_FILE = "overrides.json"
PRIMARY_FILE = "primary.json"
STARS_FILE = "primary_stars.npz"
SWEEP_DIR = "t5f"
CACHE_DIR = "cache"
STEPS_PER_LT = 30
LEVEL = 0.95
RESAMPLES = 2000
STREAM = ("t5f",)
CHANGED_CELL = (0.02, 10_000)
"""The unseen condition of the changed-conditions rows of T5b and T5e."""
NOISE_PAIRS: dict[float, tuple[CellSpec, CellSpec]] = {
    0.005: (CellSpec("", 0.005, 10_000), CellSpec("", 0.01, 10_000)),
    0.02: (CellSpec("", 0.02, 10_000), CellSpec("", 0.05, 10_000)),
}
"""T5c noise pair of a noise row (AM-43): the pair that starts at the row's
noise. The 5 % row has no pair that starts there and is not run for T5c."""
LIB_AT_2PCT = (CellSpec("", 0.02, 10_000), CellSpec("", 0.02, 100_000))
"""The library pair at 2 %, read by the 2 % noise row as ``|lib`` (T5cf matrix)."""
LIBRARY_PAIRS: dict[int, tuple[CellSpec, CellSpec]] = {
    1_000: (CellSpec("", 0.01, 1_000), CellSpec("", 0.01, 3_162)),
    3_162: (CellSpec("", 0.01, 3_162), CellSpec("", 0.01, 10_000)),
    31_623: (CellSpec("", 0.01, 10_000), CellSpec("", 0.01, 31_623)),
    100_000: (CellSpec("", 0.01, 31_623), CellSpec("", 0.01, 100_000)),
}
"""T5c pair of a library row (AM-43): rows below the base read the pair that
starts at the row's size, rows above it the pair that ends there."""
TRANSFER_PAIRS: dict[str, tuple[CellSpec, CellSpec]] = {
    "C1": (CellSpec("", 0.02, 10_000), CellSpec("", 0.02, 100_000)),
    "C2": (CellSpec("", 0.02, 10_000), CellSpec("", 0.05, 10_000)),
}
"""Changed conditions of T5c: C1 the library pair at 2 %, C2 the 2 to 5 % pair.

C1 is read by a model trained on the 1 % library pair, C2 by one trained on the
1 to 2 % noise pair."""
TRANSFER_SOURCE = {"C1": "lib", "C2": "noise"}
CORE: tuple[str, ...] = ("lorenz63", "rossler", "chua")
D10 = "D10"
"""Variant name of the D = 10 rossler_hyper cells (preset ``rq5hd``)."""


@dataclass(frozen=True)
class Condition:
    """The condition of one variation run (the base by default).

    Attributes
    ----------
    noise : float
        Noise level, a fraction of the observable's standard deviation.
    size : int
        Library size.
    horizon : int
        Horizon in steps of T5a and T5c.
    fraction : float
        Share of the labeled training states, the earliest in time order.
    recalibration : int or None
        Recalibration states of the changed condition, ``None`` if unchanged.
    cross : str
        ``"none"``, ``"loso"`` or ``"to_hyper"``.
    systems : tuple[str, ...]
        Systems of the row, empty for the test's own.
    variant : str
        Cell variant of the system's cells: ``"D10"`` for the D = 10
        sensitivity row of rossler_hyper (AM-43), else empty.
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
        """Return the failure tolerance of T5b at this noise (AM-13)."""
        return t5a.theta_primary(self.noise)


def read_condition(directory: Path) -> Condition | None:
    """Return the condition of ``overrides.json`` or ``None`` without a file.

    Raises
    ------
    ValueError
        For an unknown key.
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
    """Return a ``Primary`` with the two-sided percentile interval of ``star``."""
    lower, upper, failed = percentile_interval(star, LEVEL)
    if failed and not guard:
        guard = f"{failed} non-finite resamples"
    return Primary(float(estimate), float(lower), float(upper), null, guard)


def withheld(null: float, guard: str) -> Primary:
    """Return a ``Primary`` that carries no estimate, only the guard."""
    return Primary(float("nan"), float("nan"), float("nan"), null, guard)


def write_summary(
    directory: Path,
    test: str,
    seed_id: str,
    primaries: Mapping[str, Primary],
    stars: Mapping[str, np.ndarray],
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Write ``primary.json`` and ``primary_stars.npz`` and return the summary."""
    first = "average" if "average" in primaries else next(iter(primaries))
    summary = {
        "test": test,
        "label": f"{ctb.LABEL.format(seed_id=seed_id)}; provisional thresholds",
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
    """Read the resampled primary values of a variation run."""
    with np.load(directory / STARS_FILE) as data:
        return {k.replace("~", "/"): data[k] for k in data.files}


CACHE_STATS = {"hits": 0, "built": 0}
"""Counts of cached models reused and built in this process (AM-43)."""


def _cached(root: Path, name: str, build: Callable[[], object]) -> object:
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
    """Return T5a's Q at one condition of one seed, per system.

    Reads the cell's ``deployable.npz`` and ``ngrc_errors.npz`` only. The
    contrast is Q at ``condition.horizon`` on the first ``PRIMARY_ORIGINS``
    states, with the two-sided 95 % percentile interval and null 1.

    A system whose cell has no NGRC errors carries the guard "NGRC errors not
    fitted for this cell" and ``missing`` in its record (counted, never
    dropped).

    Raises
    ------
    ValueError
        For a horizon beyond the stored steps.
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
    keep = np.arange(table.codes.shape[0])[:, None] < states
    return replace(table, codes=np.where(keep, table.codes, NOT_PRIMARY))


def _after(table: t5b_train.OriginTable, states: int) -> t5b_train.OriginTable:
    keep = np.arange(table.codes.shape[0])[:, None] >= states
    return replace(table, codes=np.where(keep, table.codes, NOT_PRIMARY))


def _tables(
    root: Path, seeds: Sequence[str], system: str, noise: float, size: int,
    theta: float, fraction: float, prefix: str = "",
) -> dict[str, t5b_train.OriginTable]:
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
    train_seeds: Sequence[str], recalibration: int, learner: ctb.Learner,
    n_resamples: int,
) -> tuple[Primary, np.ndarray | None]:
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
        # The R = 0 run evaluates the same states as the R run (AM-43).
        evaluated = _after(evaluated, condition.recalibration)
    tag = f"t5b-{name}-th{theta:g}-f{condition.fraction:g}"
    if recalibration:
        tag += f"-r{recalibration}-{seed_id}"

    def build() -> dict:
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
    """Return T5b's macro-F1 difference (LPC minus empirical) at one condition.

    The models are retrained on ``train_seeds`` at the condition (labeled
    fraction, cross-system pool and recalibration states included) and read
    on the held-out seed. Per system and as the average over the systems that
    are estimable. A library without a CP enhancement, or a model that cannot
    read another system's history, carries a guard instead of an estimate. At
    5 % noise the 1 % base re-read at theta 0.3 is stored as a comparator.
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    for seed in (*train_seeds, seed_id):
        resolve_seed(seed)
    learner = ctb.Learner(rng_seed)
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
    rows = slice(start * origins.draws, stop * origins.draws)
    return replace(
        origins,
        features={k: v[rows] for k, v in origins.features.items()},
        base=origins.base[rows],
        loss_cp=origins.loss_cp[rows],
        loss_plp=origins.loss_plp[rows],
    )


def _count(origins: policy.SeedOrigins) -> int:
    return len(origins.base) // origins.draws


def _t5e_system(
    root: Path, seed_id: str, system: str, condition: Condition,
    train_seeds: Sequence[str], recalibration: int, learner: ctb.Learner,
    n_resamples: int,
) -> tuple[Primary, np.ndarray | None]:
    changed = condition.recalibration is not None
    noise, size = CHANGED_CELL if changed else (condition.noise, condition.size)
    base = (BASE_NOISE, BASE_SIZE) if changed else (noise, size)

    def load(seed: str, cell: tuple[float, int]) -> policy.SeedOrigins:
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
        # Both the R and the R = 0 run evaluate the same states, after the
        # recalibration states, and resample over all of them (AM-43).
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
    """Return T5e's reduction difference (LPC minus empirical policy) at one condition.

    The reduction models are retrained on ``train_seeds`` at the condition and
    applied to the held-out seed at the primary budget. Per system and as the
    average over systems.
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    for seed in (*train_seeds, seed_id):
        resolve_seed(seed)
    learner = ctb.Learner(rng_seed)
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
    condition: Condition, learner: ctb.Learner, n_resamples: int,
    sources: Sequence[tuple[str, tuple[CellSpec, CellSpec]]] = (),
    recalibration: int = 0,
) -> tuple[Primary, np.ndarray | None]:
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
    """Return key -> (target pair, source pairs) for one system."""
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
    """Return T5c's R = MAE(empirical) / MAE(LPC) at one condition, per pair.

    Keys are ``<system>|lib`` and ``<system>|noise`` for the base pairs, or the
    pair a noise or library row names (``NOISE_PAIRS``, ``LIBRARY_PAIRS``),
    ``<system>|C1`` and ``|C2`` (with ``|R0``) for changed conditions, and the
    base pairs with a pooled source for cross-system rows. A guard is set
    when the label-noise guard B1 fires or the meaningful states are thin.
    """
    rng_seed = spec.check(seed_id, stage)
    root = store_root(out_dir)
    learner = ctb.Learner(rng_seed)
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
