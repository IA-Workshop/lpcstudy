#!/usr/bin/env python3
"""Tune the NGRC benchmark forecaster on seed DEV-1, on the CPU only.

The next-generation reservoir computer (NGRC) is the benchmark forecaster
of test T5a (see docs/agent/notes/rq5/plan-t5a.md). An NGRC *structure* is
a tuple (k, s, m, basis, odd_only): ``k`` taps spaced ``s`` steps apart,
polynomial features up to degree ``m`` in a monomial or Chebyshev basis,
and optionally the odd features only. The ridge parameter alpha
(dimensionless) completes a *pair* (structure, alpha). A *cell* is a pair
(noise level as a fraction of sigma_x, library size). The core cell is
(1 %, 10^4). The selection loss and the grids are in ``lpcstudy.rq5.tuning``
and in docs/agent/notes/rq5/rq5-10-ngrc-tuning.md.

This is a development tool. Every record carries the label
``DEVELOPMENT (DEV-1)``. Each stage writes its files under
``--out/<tag>/`` and skips the work that is already there:

* ``data``: build and save the data of each cell. The contexts are built
  on the CPU.
* ``stage1``: search the structures and alphas on the core cell, extend
  the grid once at an edge (the *edge rule*), and run the benchmark checks
  B1 to B3 of plan-t5a.md, section 2.
* ``stage2``: search the seven sweep cells over the 10 best structures of
  stage 1.

The tags are ``lorenz63``, ``rossler``, ``chua``, ``hyper7`` and
``hyper10``. The tag ``b4`` runs only the check B4: a reproduction of the
reference mode of Gauthier et al. (2021) on noise-free Lorenz-63.
Exit codes: 0 on success, ``EXIT_REFUSED`` if the seed guard refuses.

Usage::

    LPC_THREADS=4 nohup python tools/rq5_tune.py --tag lorenz63 \\
        --stages data,stage1,stage2 --out runs/dev/rq5/tuning \\
        --cache DIR > log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lpcstudy import config as cfg_module  # noqa: E402
from lpcstudy.config import StudyConfig  # noqa: E402
from lpcstudy.pipeline import Study  # noqa: E402
from lpcstudy.rq5 import tuning  # noqa: E402
from lpcstudy.rq5.constants import BASE_NOISE, BASE_SIZE  # noqa: E402
from lpcstudy.rq5.guard import EXIT_REFUSED, RQ5Refusal, resolve_seed  # noqa: E402
from lpcstudy.seeds import SeedRefusal, with_seed  # noqa: E402

# Development label of every record.
LABEL = "DEVELOPMENT (DEV-1): exploratory, not a hypothesis test; provisional thresholds"
# The only seed of the tuning.
SEED_ID = "DEV-1"
LOG = logging.getLogger("rq5_tune")
# System, configuration preset and embedding dimension D of each tag. None
# gives the default dimension of Study.context.
TAGS = {
    "lorenz63": ("lorenz63", "phasej", None),
    "rossler": ("rossler", "phasej", None),
    "chua": ("chua", "phasej", None),
    "hyper7": ("rossler_hyper", "full", 7),
    "hyper10": ("rossler_hyper", "rq5hd", 10),
}
# Core cell: noise level (fraction of sigma_x) and library size.
CORE = (BASE_NOISE, BASE_SIZE)
# Value of alpha that the edge rule adds below or above the alpha grid
# (dimensionless).
EXT_ALPHA = {"low": 1e-13, "high": 10.0}


def cells(config: StudyConfig) -> dict[str, tuple[float, int]]:
    """Return the core cell and the seven sweep cells.

    The sweep cells change one coordinate of the core cell: the noise level
    (names ``rho*``) or the library size (names ``n*``).

    Returns
    -------
    dict[str, tuple[float, int]]
        The noise level (fraction of sigma_x) and the library size of each
        cell, by cell name.
    """
    out = {"core": CORE}
    for noise in config.noise_levels:
        if noise != CORE[0]:
            out[f"rho{noise:g}"] = (noise, CORE[1])
    for size in config.library_sizes:
        if size != CORE[1]:
            out[f"n{size}"] = (CORE[0], size)
    return out


def dump(path: Path, record: object) -> None:
    """Write a JSON record. Values that JSON cannot encode become floats."""
    path.write_text(json.dumps(record, indent=1, default=float))


def stage_data(
    study: Study, system: str, dim: int, out: Path, config: StudyConfig
) -> None:
    """Build and save the data of every cell that has no data file yet.

    Parameters
    ----------
    study : Study
        Study on the configuration of DEV-1.
    system : str
        System name.
    dim : int
        Embedding dimension ``D``, or None for the default dimension of
        ``Study.context``.
    out, config : Path, StudyConfig
        Output folder of the tag, and the configuration of the cells.
    """
    for name, (noise, size) in cells(config).items():
        target = out / f"data-{name}.npz"
        if target.exists():
            continue
        start = time.time()
        data = tuning.build_data(study, system, dim, noise, size, SEED_ID)
        data.save(target)
        LOG.info("data %s built in %.0fs: series %d windows %s", name,
                 time.time() - start, len(data.series), data.windows.shape)


def extend(
    data: tuning.TuneData, rows: list[dict], chosen: dict, system: str,
    workers: int, log: Path,
) -> tuple[list[dict], list[int], list[int], list[float], dict]:
    """Apply the edge rule once to the stage 1 selection.

    For each axis where ``chosen`` is at a grid edge, the rule adds one
    value: alpha 1e-13 or 10, k one lower or one higher, or m one lower or
    four higher. A k or m value below 1 is not added and is recorded as
    None. The rule then searches the new values.

    Returns
    -------
    tuple
        The rows with the new rows appended, the extended grids of k, m
        and alpha (sorted), and a record of the edges and the added values.
    """
    ks, ms, alphas = list(tuning.K_GRID), list(tuning.M_GRID), list(tuning.ALPHA_GRID)
    edges = tuning.edge_axes(chosen)
    record = {"edges_before": edges, "extended": {}}
    if not edges:
        return rows, ks, ms, alphas, record
    extra = []
    if "alpha" in edges:
        value = EXT_ALPHA["low"] if chosen["alpha"] == min(alphas) else EXT_ALPHA["high"]
        alphas.append(value)
        seen = {}
        for row in rows:
            if row.get("promoted"):
                seen[(row["k"], row["s"], row["m"], row["basis"], row["odd_only"])] = row
        structs = [tuning.config_of(r) for r in seen.values()]
        new = tuning.run_search(data, structs, promote=len(structs), workers=workers,
                                alphas=(value,))
        extra += new
        record["extended"]["alpha"] = value
    for axis, grid, values in (("k", ks, tuning.K_GRID), ("m", ms, tuning.M_GRID)):
        if axis not in edges:
            continue
        low = chosen[axis] == min(values)
        value = min(values) - 1 if low else max(values) + (1 if axis == "k" else 4)
        if value < 1:
            record["extended"][axis] = None
            continue
        grid.append(value)
        record["extended"][axis] = value
        kw = {"k_values": [value] if axis == "k" else tuning.K_GRID,
              "m_values": [value] if axis == "m" else tuning.M_GRID}
        slab = tuning.search_grid(system, data.history, **kw)
        extra += tuning.run_search(data, slab, promote=60, workers=workers)
    tuning.write_log(log, extra)
    return rows + extra, sorted(ks), sorted(ms), sorted(alphas), record


def stage1(tag: str, system: str, out: Path, workers: int, screen: int, promote: int) -> None:
    """Search the core cell, apply the edge rule, and run checks B1 to B3.

    The stage does nothing if ``stage1.json`` exists. Otherwise it writes
    the selection, the checks and the 10 best structures to that file.
    ``screen`` is the number of screen origins, and ``promote`` is the
    number of pairs that are scored in full.

    Raises
    ------
    ValueError
        If no pair is admissible (``tuning.select``).
    """
    done = out / "stage1.json"
    if done.exists():
        return
    data = tuning.TuneData.load(out / "data-core.npz")
    log = out / "stage1.jsonl"
    log.unlink(missing_ok=True)
    grid = tuning.search_grid(system, data.history)
    LOG.info("stage1 %s: %d structures x %d alphas", tag, len(grid), len(tuning.ALPHA_GRID))
    start = time.time()
    rows = tuning.run_search(data, grid, promote=promote, screen=screen, workers=workers)
    tuning.write_log(log, rows)
    first = tuning.select(rows)
    LOG.info("stage1 search %.0fs; first pick %s", time.time() - start, first)
    rows, ks, ms, alphas, record = extend(data, rows, first, system, workers, log)
    chosen = tuning.select(rows)
    edges_after = tuning.edge_axes(chosen, ks, ms, alphas)
    config = tuning.config_of(chosen)
    checks = tuning.check_b1_b3(chosen, data)
    ranked = {}
    for row in rows:
        if "full_loss" in row and not row["excluded"]:
            key = (row["k"], row["s"], row["m"], row["basis"], row["odd_only"])
            if key not in ranked or row["full_loss"] < ranked[key]["full_loss"]:
                ranked[key] = row
    top = sorted(ranked.values(), key=lambda r: (r["full_loss"], r["features"]))[:10]
    excluded = [r for r in rows if r.get("excluded")]
    nonfinite = [r for r in rows if r.get("screen_loss") is not None
                 and not np.isfinite(r["screen_loss"])]
    dump(done, {
        "label": LABEL, "tag": tag, "system": system, "history": data.history,
        "n_pairs": len(rows), "n_structures": len(grid),
        "screen_origins": screen, "promote": promote,
        "n_promoted": int(sum(bool(r.get("promoted")) for r in rows)),
        "n_excluded": len(excluded), "n_screen_nonfinite": len(nonfinite),
        "first_pick": first, "extension": record, "selected": chosen,
        "selected_edges_after": edges_after,
        "selected_s_at_edge": chosen["s"] in (min(tuning.S_GRID), max(tuning.S_GRID)),
        "b1_b3": checks, "b2": not edges_after,
        "top10": top, "config": config.__dict__,
        "wall_seconds": time.time() - start, "peak_rss_gb": tuning.peak_rss_gb(),
    })
    LOG.info("stage1 %s selected %s checks %s", tag, chosen, checks)


def stage2(
    tag: str, system: str, out: Path, workers: int, config: StudyConfig, promote: int
) -> None:
    """Search the sweep cells over the 10 best structures of stage 1.

    If no pair is admissible, the stage scores three times more pairs in
    full and tries again. If the selection is at an alpha edge, the stage
    adds one alpha value once. It skips a cell that has a result file.

    Raises
    ------
    ValueError
        If no pair is admissible after all pairs are scored in full.
    """
    top = json.loads((out / "stage1.json").read_text())["top10"]
    structs = [tuning.config_of(r) for r in top]
    for name in cells(config):
        done = out / f"stage2-{name}.json"
        if name == "core" or done.exists():
            continue
        data = tuning.TuneData.load(out / f"data-{name}.npz")
        wide = data.size >= 100_000
        log = out / f"stage2-{name}.jsonl"
        log.unlink(missing_ok=True)
        start = time.time()
        used = promote
        while True:
            rows = tuning.run_search(data, structs, promote=used,
                                     workers=2 if wide else workers)
            try:
                chosen = tuning.select(rows)
                break
            except ValueError:
                LOG.info("stage2 %s %s: no admissible pair among %d promoted", tag, name, used)
                if used >= len(structs) * len(tuning.ALPHA_GRID):
                    raise
                used *= 3
        record = {"alpha_extended": None}
        if chosen["alpha"] in (min(tuning.ALPHA_GRID), max(tuning.ALPHA_GRID)):
            value = EXT_ALPHA["low"] if chosen["alpha"] == min(tuning.ALPHA_GRID) else EXT_ALPHA["high"]
            rows += tuning.run_search(data, structs, promote=len(structs),
                                      workers=2 if wide else workers, alphas=(value,))
            chosen = tuning.select(rows)
            record["alpha_extended"] = value
        tuning.write_log(log, rows)
        dump(done, {"label": LABEL, "tag": tag, "cell": name, "promote": used, "noise": data.noise,
                    "size": data.size, "selected": chosen, "extension": record,
                    "n_pairs": len(rows),
                    "n_excluded": int(sum(bool(r.get("excluded")) for r in rows)),
                    "wall_seconds": time.time() - start,
                    "peak_rss_gb": tuning.peak_rss_gb()})
        LOG.info("stage2 %s %s: %s", tag, name, chosen)


def main() -> int:
    """Run the stages of one tag and return the exit code."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag", required=True, choices=sorted(TAGS) + ["b4"])
    parser.add_argument("--stages", default="data,stage1,stage2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="directory holding lyapunov.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--promote2", type=int, default=6, help="stage 2 pairs scored in full")
    parser.add_argument("--screen", type=int, default=500, help="screen origins")
    parser.add_argument("--promote", type=int, default=300, help="pairs scored in full")
    options, extra = parser.parse_known_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    out = options.out / options.tag
    out.mkdir(parents=True, exist_ok=True)
    if options.tag == "b4":
        dump(out / "b4.json", {"label": LABEL, "runs": tuning.check_b4()})
        return 0
    try:
        seed = resolve_seed(SEED_ID, sys.argv[1:])
    except (RQ5Refusal, SeedRefusal) as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    system, preset, dim = TAGS[options.tag]
    config = with_seed(getattr(cfg_module, preset.upper()), SEED_ID, seed)
    work = out / "study"
    (work / "cache").mkdir(parents=True, exist_ok=True)
    if options.cache and not (work / "cache" / "lyapunov.json").exists():
        shutil.copy(options.cache / "lyapunov.json", work / "cache" / "lyapunov.json")
    stages = options.stages.split(",")
    if "data" in stages:
        stage_data(Study(config, work), system, dim, out, config)
    if "stage1" in stages:
        stage1(options.tag, system, out, options.workers, options.screen, options.promote)
    if "stage2" in stages:
        stage2(options.tag, system, out, options.workers, config, options.promote2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
