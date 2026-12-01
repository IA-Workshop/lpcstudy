#!/usr/bin/env python3
"""Lyapunov spectrum and Kaplan-Yorke dimension of rossler_hyper (RQ5-09).

Usage: python3 tools/rq5_hd_spectrum.py OUT_JSON [N_STEPS]

Uses the study's own interval (20 max_dt), burn-in (5000) and step count
(``lyapunov_steps``), so the first exponent is the one that sets the time unit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lpcstudy.systems import SYSTEMS, kaplan_yorke, lyapunov_spectrum


def main(argv: list[str]) -> int:
    """Compute the spectrum and write it with its settings to a JSON file."""
    spec = SYSTEMS["rossler_hyper"]
    steps = int(argv[2]) if len(argv) > 2 else spec.lyapunov_steps
    interval = 20 * spec.max_dt
    spectrum = lyapunov_spectrum(spec, interval, steps, 5_000)
    record = {
        "system": spec.name,
        "interval": interval,
        "n_steps": steps,
        "burn_in": 5_000,
        "exponents": [float(x) for x in spectrum],
        "kaplan_yorke": kaplan_yorke(spectrum),
        "sum": float(spectrum.sum()),
    }
    Path(argv[1]).write_text(json.dumps(record, indent=2))
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
