"""Tests of ``lpcstudy/rq5/guard.py``, the RQ5 seed refusal (LPC.PC.7, AM-1).

Reference: the refusal rules written in the RQ5-01 row of the master plan and
AM-1, applied by hand: CONF ids, any argument naming the sealed path and
DEV-5 to DEV-9 are refused; registered development ids resolve to the value in
``seeds/development_seeds.json``, read here with ``json.load``. The refusal
text must not hold a seed value. Tolerance: none (exceptions and exact ints).
"""

from __future__ import annotations

import json

import pytest

from lpcstudy.rq5 import guard
from lpcstudy.rq5.guard import RQ5Refusal, resolve_seed
from lpcstudy.seeds import REGISTRY_PATH, SeedRefusal

FLAG = "--" + "confirm" + "atory"


def registry_values() -> dict[str, int]:
    """Read the registry file directly."""
    entries = json.loads(REGISTRY_PATH.read_text())["seeds"]
    return {e["id"]: e["value"] for e in entries}


@pytest.mark.parametrize("seed_id", ["DEV-1", "DEV-2"])
def test_eligible_ids_resolve_to_registry_value(seed_id: str) -> None:
    """An eligible id returns the registered master seed, exactly."""
    assert resolve_seed(seed_id) == registry_values()[seed_id]


@pytest.mark.parametrize("n", [10, 11, 12, 13, 14])
def test_held_out_ids_need_the_freeze_marker(n: int) -> None:
    """DEV-10 to DEV-14 are refused before the freeze and resolve after it (AM-2 P1)."""
    seed_id = f"DEV-{n}"
    with pytest.raises(RQ5Refusal):
        resolve_seed(seed_id, frozen=False)
    assert resolve_seed(seed_id, frozen=True) == registry_values()[seed_id]


def test_freeze_marker_needs_file_and_tag(tmp_path, monkeypatch) -> None:
    """The marker holds only if the spec file exists and the tag resolves."""
    monkeypatch.setattr(guard, "FROZEN_FILE", tmp_path / "missing.json")
    assert not guard.freeze_exists()
    present = tmp_path / "rq5-frozen.json"
    present.write_text("{}")
    monkeypatch.setattr(guard, "FROZEN_FILE", present)
    monkeypatch.setattr(guard, "FREEZE_TAG", "rq5-no-such-tag-for-test")
    assert not guard.freeze_exists()
    with pytest.raises(RQ5Refusal):
        resolve_seed("DEV-10")


@pytest.mark.parametrize("seed_id", ["CONF-1", "CONF-2", "CONF-17"])
def test_sealed_ids_are_refused(seed_id: str) -> None:
    """Every CONF-n id is refused before the registry is read."""
    with pytest.raises(RQ5Refusal):
        resolve_seed(seed_id, registry={})


@pytest.mark.parametrize("n", [5, 6, 7, 8, 9])
def test_phase_j_seeds_are_refused(n: int) -> None:
    """DEV-5 to DEV-9 are refused although they are registered."""
    assert f"DEV-{n}" in registry_values()
    with pytest.raises(RQ5Refusal):
        resolve_seed(f"DEV-{n}")


@pytest.mark.parametrize(
    "arguments",
    [[FLAG], ["--seed-id", "DEV-1", FLAG.upper()], ["x" + FLAG[2:]]],
)
def test_sealed_path_argument_is_refused(arguments: list[str]) -> None:
    """An argument naming the sealed path is refused, whatever the id."""
    with pytest.raises(RQ5Refusal):
        resolve_seed("DEV-1", arguments)


@pytest.mark.parametrize("seed_id", ["DEV-99", "dev-1", "DEV-01", "12345", ""])
def test_unregistered_or_malformed_ids_are_refused(seed_id: str) -> None:
    """Unregistered or malformed ids raise a seed refusal."""
    with pytest.raises(SeedRefusal):
        resolve_seed(seed_id)


def test_refusal_never_shows_a_seed_value() -> None:
    """A raw integer passed as an id is not echoed in the message."""
    value = str(registry_values()["DEV-1"])
    with pytest.raises(SeedRefusal) as caught:
        resolve_seed(value)
    assert value not in str(caught.value)
