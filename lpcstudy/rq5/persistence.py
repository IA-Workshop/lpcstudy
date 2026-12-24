"""Compare each variation of the robustness sweep with its base run.

The *robustness sweep* repeats the tests t5a, t5b, t5c and t5e with one
setting changed at a time. Each changed setting is a *variation*. The
*base run* of a test has no changed setting. The
*primary contrast* of a test is its main estimate, with an interval and a
null value. The *persistence reading* compares the primary contrast of a
variation with that of the base run on the same seed. See test T5f
in docs/agent/notes/rq5/plan-t5cf.md, section 5.

For each test, held-out seed and variation of the frozen table, the module
runs the ``run`` function of the test with an ``overrides.json`` file (see
``rq5.variation``). It then reads the primary contrasts and compares each
with the base of the same seed by ``sweep.persistence_reading``.

The readings are descriptive. Each reading shows the paired difference and
its interval. The counts are for each seed, with no pooling of seeds. A row
with missing stored inputs goes in the list ``missing`` with the reason.
No row is dropped silently.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.rq5 import diagnosis, policy, shift, sweep, t5a, variation
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.spec import RQ5Spec
from lpcstudy.statistics.intervals import percentile_interval

BASE_NAME = "base"
"""Directory name of the base run."""
RUNNERS: dict[str, tuple[RQ5Spec, Callable[..., Mapping[str, object]]]] = {
    "t5a": (t5a.SPEC, t5a.run),
    "t5b": (diagnosis.SPEC, diagnosis.run),
    "t5c": (RQ5Spec("t5c", ("analyze",), t5a.SPEC.systems), shift.run),
    "t5e": (policy.SPEC, policy.run),
}
"""Test specification and ``run`` function of each test of the sweep."""
STAGE = {"t5a": "analyze", "t5b": "heldout", "t5c": "analyze", "t5e": "heldout"}
"""Stage of each test that the sweep runs."""
TAG_BASE = {"C1": "lib", "C2": "noise"}
"""Base key suffix that each changed-condition key of t5c is compared with.

C1 is the library pair at 2 % noise, and C2 is the noise pair from 2 % to
5 % (see ``variation.TRANSFER_PAIRS``).
"""


def run_row(
    test: str,
    seed_id: str,
    row: sweep.Variation | None,
    out_dir: Path,
    spec: RQ5Spec | None = None,
) -> tuple[Path, Mapping[str, object]]:
    """Run one test at one variation, or at the base, once.

    Parameters
    ----------
    test : str
        A key of ``RUNNERS``.
    seed_id : str
        Development seed id.
    row : sweep.Variation or None
        The variation. None selects the base run.
    out_dir : Path
        Store root. The run goes in ``<out_dir>/t5f/<test>/<seed>/<row>``.
    spec : RQ5Spec, optional
        Replacement specification of the test.

    Returns
    -------
    tuple[Path, Mapping]
        The run directory and the summary record of the run.

    Raises
    ------
    FileExistsError
        If the run directory already has a primary contrasts file.
    """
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
    """Return the pairs (variation key, base key) to compare for one key.

    The suffix ``|R0`` marks the run with no recalibration. The rules, in
    order:

    * A key that the base also has is compared with itself.
    * Otherwise the target is the system part of the key plus its base
      suffix. The base suffix of ``|C1`` and ``|C2`` is in ``TAG_BASE``.
      Any other suffix is its own base suffix, and ``|R0`` has none. If
      the base has the target key, the key is compared with it.
    * If not, a key with a base suffix is compared with each base key
      that ends with that suffix.
    * Any other key, such as one of the hyperchaotic system, is compared
      with each base key that has no suffix, except "average".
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
    """Return the JSON record of one reading."""
    return {
        "reading": reading.label,
        "difference": reading.difference,
        "lower": reading.lower,
        "upper": reading.upper,
    }


def read_pair(
    base_dir: Path, var_dir: Path, key: str, base_key: str
) -> sweep.Reading:
    """Compare one key of a variation with one key of the base.

    The paired difference is the variation estimate minus the base
    estimate. Its interval is the 95 % percentile interval of the
    differences of the paired bootstrap resamples. The difference is NaN in
    these cases:

    * A guard fired in the variation or in the base.
    * A key has no stored resamples.
    * A resample failed, or a limit of the interval is not finite.

    Two averages over different sets of systems get a guard text, so their
    reading is "undetermined".
    """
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
    """Return the persistence readings of each row that applies, by seed.

    Parameters
    ----------
    out_dir : Path
        Store root. The rows go in ``<out_dir>/t5f/<test>/<seed>/<row>``.
    seeds : sequence of str
        Seeds to read. Each goes through ``guard.resolve_seed`` first.
    tests : sequence of str
        Tests to read.
    spec_for : mapping, optional
        Replacement specification of a test, for example with fewer
        systems.

    Returns
    -------
    dict
        * ``label``: the development label.
        * ``rows``: for each test, variation and key pair, the reading of
          each seed with its paired difference.
        * ``counts``: the number of seeds for each reading.
        * ``missing``: the rows that could not run, with the reason.

    Raises
    ------
    RQ5Refusal
        If ``guard.resolve_seed`` refuses a seed.
    FileExistsError
        If a run directory already has a primary contrasts file.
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
    """Compare a high-noise variation with its comparator.

    The comparator is the base at 1 % noise, read again at the
    tolerance theta = 0.3. The variation run stores
    it under the summary key ``comparator``. The rules for a NaN difference
    are those of ``read_pair``.
    """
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
