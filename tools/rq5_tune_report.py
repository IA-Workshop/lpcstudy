#!/usr/bin/env python3
"""Assemble the NGRC tuning table and the draft frozen NGRC structure.

The next-generation reservoir computer (NGRC) is the benchmark forecaster
of test T5a (see docs/agent/notes/rq5/plan-t5a.md). Its tuning on seed DEV-1
has two stages. Stage 1 selects a structure and a ridge parameter alpha
for the core cell. Stage 2 selects them again for each other cell. The
tuning note is docs/agent/notes/rq5/rq5-10-ngrc-tuning.md.

Inputs: ``--tuning/<tag>/stage1.json`` and ``stage2-*.json`` for each tag
in ``TAGS``. The tool skips a tag that has no ``stage1.json``.

Outputs:

* ``--frozen``: a JSON draft of the NGRC structure, with the selection
  rules as text. The later freeze file starts from this draft.
* stdout: a Markdown table with one row for each tag. The row gives the
  stage 1 selection and the benchmark checks B1 to B3 of plan-t5a.md,
  section 2: B1 (error below half of persistence), B2 (selection not at a
  grid edge) and B3 (divergent rollouts at most 1 %).

Exit code: 0 on success.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Development label of the draft.
LABEL = "DEVELOPMENT (DEV-1): exploratory, not a hypothesis test; provisional thresholds"
# Tuning tags: the three main systems, and rossler_hyper at the embedding
# dimensions D = 7 and D = 10.
TAGS = ("lorenz63", "rossler", "chua", "hyper7", "hyper10")


def structure(row: dict) -> dict:
    """Return the structural fields of a selected row.

    Raises
    ------
    KeyError
        If the row does not have one of the structural fields.
    """
    keys = ("k", "s", "m", "basis", "odd_only", "alpha", "features")
    return {key: row[key] for key in keys}


def main() -> int:
    """Write the draft structure and print the table.

    Returns
    -------
    int
        Exit code 0.

    Raises
    ------
    KeyError
        If a stage file has no field that the table needs.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tuning", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    options = parser.parse_args()
    frozen = {"label": LABEL, "status": "draft, not frozen", "mode": "pipeline",
              "alpha_rule": ("per seed: refit on that seed's library and take the alpha of "
                             "the 13-value grid (1e-12..1e0, plus the one extension if used) "
                             "that minimizes the h = 30 clipped MSE over construction and "
                             "calibration, all 4 draws (AM-17)"),
              "loss": "mean squared error at h = 30 in sigma_x units, clip 10, non-finite "
                      "counted as the clip; exclusion when more than 1 % of rollouts leave "
                      "|y| <= 10 or are non-finite within 120 steps",
              "taps": "k taps spaced s steps on the observable; odd_only: symmetric rescaling "
                      "about c = -obs_mean / obs_scale, no centering, no intercept (AM-15); "
                      "otherwise rescale to [-1, 1] by training min and max",
              "systems": {}}
    lines = []
    for tag in TAGS:
        base = options.tuning / tag
        one = base / "stage1.json"
        if not one.exists():
            continue
        record = json.loads(one.read_text())
        entry = {"core": structure(record["selected"]), "cells": {}}
        for path in sorted(base.glob("stage2-*.json")):
            cell = json.loads(path.read_text())
            entry["cells"][cell["cell"]] = structure(cell["selected"])
        frozen["systems"][tag] = entry
        checks = record["b1_b3"]
        sel = record["selected"]
        lines.append(
            f"| {tag} | {sel['k']} | {sel['s']} | {sel['m']} | {sel['basis']} | "
            f"{sel['odd_only']} | {sel['alpha']:g} | {sel['features']} | "
            f"{sel['full_loss']:.4f} | {checks['nmse_h30']:.4f} | "
            f"{checks['persistence']:.3f} | {checks['b1']} | {record['b2']} | "
            f"{checks['b3_diverged']:.4f} | {record['extension']['extended']} |"
        )
    options.frozen.write_text(json.dumps(frozen, indent=1))
    print("| tag | k | s | m | basis | odd | alpha | F | select loss | cal NMSE30 | "
          "persistence | B1 | B2 | B3 div | extension |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
