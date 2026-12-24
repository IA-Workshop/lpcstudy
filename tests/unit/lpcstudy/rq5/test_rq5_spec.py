"""Test ``lpcstudy/rq5/spec.py``: the manifest schema and ``RQ5Spec``.

Reference: ``json`` round trip and hand-written invalid manifests. Tolerance:
none (equality and exceptions).
"""

from __future__ import annotations

import json

import pytest

from lpcstudy.rq5.guard import RQ5Refusal
from lpcstudy.rq5.spec import (
    CellSpec,
    Manifest,
    RQ5Spec,
    manifest_from_dict,
    manifest_to_dict,
)


def test_manifest_round_trip_and_validation() -> None:
    """Check the JSON round trip of a manifest, and its validation errors.

    Duplicates, bad cells and bad schemas raise.
    """
    cells = (
        CellSpec("lorenz63", 0.01, 10000),
        CellSpec("lorenz63", 0.01, 10000, "x"),
    )
    manifest = Manifest("DEV-1", cells)
    record = json.loads(json.dumps(manifest_to_dict(manifest)))
    assert manifest_from_dict(record) == manifest
    assert cells[1].label == "rho0.01_n10000_x"
    with pytest.raises(ValueError, match="duplicate"):
        Manifest("DEV-1", (cells[0], cells[0]))
    with pytest.raises(ValueError, match="invalid"):
        Manifest("DEV-1", (CellSpec("lorenz63", 0.0, 10),))
    with pytest.raises(ValueError, match="schema"):
        manifest_from_dict({**record, "schema": "other"})
    with pytest.raises(ValueError, match="lacks"):
        manifest_from_dict({"schema": record["schema"], "seed_id": "DEV-1"})


def test_spec_check_applies_the_guard() -> None:
    """Check that ``RQ5Spec.check`` refuses a bad stage and a refused seed."""
    spec = RQ5Spec("t5a", ("develop",), ("lorenz63",))
    assert isinstance(spec.check("DEV-1", "develop"), int)
    with pytest.raises(ValueError, match="stage"):
        spec.check("DEV-1", "other")
    with pytest.raises(RQ5Refusal, match="DEV-6"):
        spec.check("DEV-6", "develop")


def test_spec_check_forwards_arguments() -> None:
    """Check that ``RQ5Spec.check`` screens arguments for the sealed path."""
    spec = RQ5Spec("t5a", ("develop",), ("lorenz63",))
    with pytest.raises(RQ5Refusal):
        spec.check("DEV-1", "develop", ["--" + "confirm" + "atory"])
    assert isinstance(spec.check("DEV-1", "develop", ["--seed-id", "DEV-1"]), int)
