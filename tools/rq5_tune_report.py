#!/usr/bin/env python3
"""Assemble the RQ5-10 search tables and the draft NGRC frozen structure.

Reads ``--tuning/<tag>/stage1.json``, ``stage2-*.json`` and ``b4.json``.
Writes ``--frozen`` (JSON draft for the later freeze file) and prints
markdown tables for the note to stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LABEL = "DEVELOPMENT (DEV-1): exploratory, not a hypothesis test; provisional thresholds"
TAGS = ("lorenz63", "rossler", "chua", "hyper7", "hyper10")


def structure(row: dict) -> dict:
    """Return the structural fields of a selected row."""
    keys = ("k", "s", "m", "basis", "odd_only", "alpha", "features")
    return {key: row[key] for key in keys}


def main() -> int:
    """Entry point."""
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
