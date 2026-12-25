"""Sort the systems of ``dysts`` by the labels that the collection gives."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.metadata import version
from importlib.resources import files

VERSION = "1.0"
"""The version of ``dysts`` that the survey uses."""

STUDIED = {
    "Lorenz": "lorenz63",
    "Rossler": "rossler",
    "Chua": "chua",
    "HyperRossler": "rossler_hyper",
    "HindmarshRose": "hindmarsh_rose",
    "HyperJha": "hyper_jha",
    "Lorenz96": "lorenz96_4",
    "Lorenz84": "lorenz84",
    "Thomas": "thomas",
}
"""Systems with the equations of a study system. They are not new evidence."""

STATE_LIMIT = 5
"""Most state variables. Seven readings then leave two degrees of freedom."""

CONSERVATIVE = 0.01
"""Smallest contraction rate, as a fraction of the largest exponent."""


def load_labels() -> dict[str, dict]:
    """Return the labels of every continuous system, by name.

    Raises:
        RuntimeError: If another version of ``dysts`` is installed.
    """
    found = version("dysts")
    if found != VERSION:
        raise RuntimeError(f"the survey needs dysts {VERSION}, not {found}")
    path = files("dysts") / "data" / "chaotic_attractors.json"
    return json.loads(path.read_text())


def exclusion(name: str, label: Mapping) -> str | None:
    """Return the first reason to leave a system out, or None.

    The method assumes a bounded attractor that the state revisits. It
    estimates the state from seven readings.

    Args:
        name: Name of the system in ``dysts``.
        label: Labels of the system.
    """
    exponents = label["lyapunov_spectrum_estimated"]
    reasons = {
        "studied": name in STUDIED,
        "forced": label["nonautonomous"],
        "hamiltonian": label["hamiltonian"],
        "unbounded coordinate": bool(label["unbounded_indices"]),
        "too many states": label["embedding_dimension"] > STATE_LIMIT,
        "not chaotic": exponents[0] <= 0,
        "conserves volume": sum(exponents) > -CONSERVATIVE * exponents[0],
    }
    return next((reason for reason, holds in reasons.items() if holds), None)


def new_systems(labels: Mapping[str, Mapping]) -> list[str]:
    """Return the names of the systems that fit and are new to the study."""
    return [name for name in labels if exclusion(name, labels[name]) is None]
