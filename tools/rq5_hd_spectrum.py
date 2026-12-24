#!/usr/bin/env python3
"""Compute the Lyapunov spectrum and Kaplan-Yorke dimension of rossler_hyper.

The system ``rossler_hyper`` is the hyperchaotic Rossler (1979) system with
four state variables. The *Lyapunov spectrum* is the set of mean
exponential growth rates of small perturbations, one for each direction.
The *Kaplan-Yorke dimension* D_KY estimates the attractor dimension from
the spectrum (``systems.kaplan_yorke``). The exponents are per natural time
unit of the system.

The tool uses the settings of the study: a tangent interval of
20 ``max_dt``, a burn-in of 5000 steps and ``lyapunov_steps`` averaging
steps. Thus the first exponent is the one that sets the time unit of the
study.

Usage: python3 tools/rq5_hd_spectrum.py OUT_JSON [N_STEPS]

Inputs: OUT_JSON is the output file. N_STEPS replaces the number of
averaging steps. Output: one JSON record with the settings, the exponents,
D_KY and their sum. The tool also prints the record. Exit code: 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lpcstudy.systems import SYSTEMS, kaplan_yorke, lyapunov_spectrum


def main(argv: list[str]) -> int:
    """Compute the spectrum and write it with its settings to a JSON file.

    Parameters
    ----------
    argv : list[str]
        The full command line: the program name, OUT_JSON and, as an
        option, N_STEPS.

    Returns
    -------
    int
        Exit code 0.

    Raises
    ------
    OrbitDivergence
        If the orbit leaves its bound (``systems.lyapunov_spectrum``).
    """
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
