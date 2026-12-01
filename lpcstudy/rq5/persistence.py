"""The T5f persistence analysis: variations read against the base (AM-40).

For each test, held-out seed and variation of the frozen table, the analysis
runs the test's ``run`` with an ``overrides.json`` (``rq5.variation``), reads
the primary contrasts, and compares each with the same seed's base by
``sweep.persistence_reading``. Readings are descriptive, show the paired
difference with its interval, and are counted per seed without pooling.
Rows whose stored inputs are missing are listed and read "undetermined"; none
is dropped silently.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from lpcstudy.contribution import LABEL
from lpcstudy.rq5 import diagnosis, policy, shift, sweep, t5a, variation
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.spec import RQ5Spec
from lpcstudy.statistics import percentile_interval

BASE_NAME = "base"
RUNNERS: dict[str, tuple[RQ5Spec, Callable[..., Mapping[str, object]]]] = {
    "t5a": (t5a.SPEC, t5a.run),
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5c": (RQ5Spec("t5c", ("analyze",), t5a.SPEC.systems), shift.run),
    "t5e": (policy.SPEC, policy.run),
}
STAGE = {"t5a": "analyze", "t5b": "heldout", "t5c": "analyze", "t5e": "heldout"}
TAG_BASE = {"C1": "lib", "C2": "noise"}
"""The base pair a changed-condition key is read against."""


def run_row(
    test: str,
    seed_id: str,
    row: sweep.Variation | None,
    out_dir: Path,
    spec: RQ5Spec | None = None,
) -> tuple[Path, Mapping[str, object]]:
    """Run one test at one variation (or the base) and return its directory."""
    default_spec, run = RUNNERS[test]
    directory = out_dir / variation.SWEEP_DIR / test / seed_id / (
        row.name if row else BASE_NAME
    )
    if (directory / variation.PRIMARY_FILE).exists():
        raise FileExistsError(f"{directory / variation.PRIMARY_FILE} already written")
    directory.mkdir(parents=True, exist_ok=True)
    overrides = {} if row is None else {sweep.OVERRIDE_KEYS[row.axis]: row.value}
    (directory / variation.OVERRIDES_FILE).write_text(json.dumps(overrides))
    return directory, run(spec or default_spec, seed_id, STAGE[test], directory)


def _pairs(key: str, base_keys: Sequence[str]) -> list[tuple[str, str]]:
    """Return the (variation key, base key) pairs a variation key is read against.

    A key of the base is read against itself, ``|R0`` and changed-condition
    keys against their base counterpart, and a system without a base (the
    hyperchaotic one) against every core system's base.
    """
    if key in base_keys:
        return [(key, key)]
    parts = key.split("|")
    tag = parts[1] if len(parts) > 1 and parts[1] != "R0" else ""
    base_tag = TAG_BASE.get(tag, tag)
    wanted = f"{parts[0]}|{base_tag}" if base_tag else parts[0]
    if wanted in base_keys:
        return [(key, wanted)]
    if base_tag:
        return [(key, b) for b in base_keys if b.endswith(f"|{base_tag}")]
    return [(key, b) for b in base_keys if "|" not in b and b != "average"]


def _entry(reading: sweep.Reading) -> dict[str, object]:
    return {
        "reading": reading.label,
        "difference": reading.difference,
        "lower": reading.lower,
        "upper": reading.upper,
    }


def read_pair(
    base_dir: Path, var_dir: Path, key: str, base_key: str
) -> sweep.Reading:
    """Return the reading of one key of a variation against one key of the base."""
    base_summary = json.loads((base_dir / variation.PRIMARY_FILE).read_text())
    var_summary = json.loads((var_dir / variation.PRIMARY_FILE).read_text())
    base = sweep.Primary(**base_summary["primaries"][base_key])
    var = sweep.Primary(**var_summary["primaries"][key])
    base_stars = variation.read_stars(base_dir)
    var_stars = variation.read_stars(var_dir)
    if base_key.startswith("average") and key.startswith("average"):
        a = base_summary.get("average_systems", {}).get(base_key)
        b = var_summary.get("average_systems", {}).get(key)
        if a is not None and b is not None and a != b:
            var = sweep.Primary(
                var.estimate, var.lower, var.upper, var.null,
                f"different system sets: base {a}, variation {b}",
            )
    nan3 = (float("nan"), float("nan"), float("nan"))
    if base.guard or var.guard or base_key not in base_stars or key not in var_stars:
        return sweep.persistence_reading(base, var, nan3)
    low, high, failed = percentile_interval(var_stars[key] - base_stars[base_key], 0.95)
    if failed or not (np.isfinite(low) and np.isfinite(high)):
        return sweep.persistence_reading(base, var, nan3)
    return sweep.persistence_reading(
        base, var, (var.estimate - base.estimate, float(low), float(high))
    )


def analyze(
    out_dir: Path,
    seeds: Sequence[str],
    tests: Sequence[str] = sweep.TESTS,
    spec_for: Mapping[str, RQ5Spec] | None = None,
) -> dict[str, object]:
    """Return the persistence readings of every applicable row, per seed.

    Parameters
    ----------
    out_dir : Path
        Store root; the rows go under ``<out_dir>/t5f/<test>/<seed>/<row>``.
    seeds : sequence of str
        Seeds read (each through ``guard.resolve_seed``).
    tests : sequence of str
        Tests to read.
    spec_for : mapping, optional
        Replacement spec of a test (to restrict systems).

    Returns
    -------
    dict
        ``rows``: per test, variation, key and base key, the reading of each
        seed with its paired difference; ``counts``: seeds per reading;
        ``missing``: rows that could not run, with the reason.
    """
    for seed in seeds:
        resolve_seed(seed)
    rows: dict[str, dict[str, dict[str, object]]] = {}
    missing: list[dict[str, str]] = []
    for test in tests:
        spec = (spec_for or {}).get(test)
        table = rows.setdefault(test, {})
        for seed in seeds:
            try:
                base_dir, base = run_row(test, seed, None, out_dir, spec)
            except FileNotFoundError as error:
                missing.append({"test": test, "seed": seed, "row": BASE_NAME, "reason": str(error)})
                continue
            base_keys = list(base["primaries"])  # type: ignore[call-overload]
            for row in sweep.VARIATIONS:
                if not sweep.applicable(row, test):
                    continue
                try:
                    var_dir, summary = run_row(test, seed, row, out_dir, spec)
                except FileNotFoundError as error:
                    missing.append({"test": test, "seed": seed, "row": row.name, "reason": str(error)})
                    continue
                for key in summary["primaries"]:  # type: ignore[attr-defined]
                    for var_key, base_key in _pairs(key, base_keys):
                        reading = read_pair(base_dir, var_dir, var_key, base_key)
                        slot = table.setdefault(row.name, {}).setdefault(
                            f"{var_key} vs {base_key}", {}
                        )
                        slot[seed] = _entry(reading)
                for key, record in summary.get("comparator", {}).items():  # type: ignore[attr-defined]
                    reading = _comparator_reading(var_dir, key, record)
                    slot = table.setdefault(row.name, {}).setdefault(f"{key}", {})
                    slot[seed] = _entry(reading)
    counts = {
        test: {
            row: {
                key: sweep.count_readings(
                    [sweep.Reading(v["reading"], 0.0, 0.0, 0.0) for v in by_seed.values()]
                )
                for key, by_seed in keys.items()
            }
            for row, keys in table.items()
        }
        for test, table in rows.items()
    }
    return {
        "label": f"{LABEL.format(seed_id='/'.join(seeds))}; provisional thresholds; readings are descriptive",
        "rows": rows,
        "counts": counts,
        "missing": missing,
    }


def _comparator_reading(
    var_dir: Path, key: str, record: Mapping[str, float]
) -> sweep.Reading:
    """Read the 5 % noise row against the 1 % base re-read at theta 0.3."""
    own = key.split("|", 1)[0]
    var = sweep.Primary(**json.loads((var_dir / variation.PRIMARY_FILE).read_text())["primaries"][own])
    comparator = sweep.Primary(**record)
    stars = variation.read_stars(var_dir)
    if comparator.guard or var.guard or key not in stars or own not in stars:
        return sweep.persistence_reading(comparator, var, (float("nan"),) * 3)
    low, high, failed = percentile_interval(stars[own] - stars[key], 0.95)
    if failed or not (np.isfinite(low) and np.isfinite(high)):
        return sweep.persistence_reading(comparator, var, (float("nan"),) * 3)
    return sweep.persistence_reading(
        comparator, var, (var.estimate - comparator.estimate, float(low), float(high))
    )
