"""Tests of ``lpcstudy.config``: study constants and presets.

``config`` holds every design constant in one frozen object. These tests fix
the facts that other documents set (seed registry, field order, section sizes
of the Methods document), so that a stray edit to a constant is caught. The
design is docs/study/proposal_and_methods_v3.md (v3). Methods v2 is
docs/study/methods_experimental_procedures_v2.md.
"""

from __future__ import annotations

import dataclasses
import json

from lpcstudy.config import PRESETS, StudyConfig
from lpcstudy.seeds import REGISTRY_PATH


def test_every_preset_seed_pair_is_a_registry_entry() -> None:
    """The seed pair of each preset is the registry entry for its id.

    ``(seed_id, seed)`` must equal the entry of
    ``seeds/development_seeds.json``.

    Reference: the test reads ``seeds/development_seeds.json`` with
    ``json.load`` (not with ``load_registry``), so the check does not depend on
    the code under test. Tolerance: none (exact integer and string equality).
    The owner added the preset ``phasej`` by the ruling in ledger entry 49
    ("Proceed as recommended").
    """
    with REGISTRY_PATH.open() as handle:
        registry = {e["id"]: e["value"] for e in json.load(handle)["seeds"]}
    assert set(PRESETS) == {"full", "phasej", "pilot", "rq5hd", "smoke"}
    for name, preset in PRESETS.items():
        assert preset.seed_id == "DEV-0", name
        assert registry[preset.seed_id] == preset.seed == 20261005, name


def test_seed_id_is_the_last_field() -> None:
    """``seed_id`` follows ``seed`` as the last field of the configuration.

    This keeps the key order of ``asdict`` (and so of ``results.json``) the same
    as before ``seed_id`` was added. Reference: the specification fixes
    ``seed_id`` as the new last field. Tolerance: none (exact).
    """
    keys = list(dataclasses.asdict(StudyConfig()))
    assert keys[-2:] == ["seed", "seed_id"]


def test_config_has_no_transfer_fields() -> None:
    """No ``transfer*`` field and no Lorenz-96 preset remain.

    ``StudyConfig`` must have no ``transfer*`` field, and no preset names
    Lorenz-96.

    Reference: decision D3 in docs/study/decision_log_lpc.md (the transfer
    test and Lorenz-96 are not in v3), written out in the test. Tolerance: none
    (exact checks of field names and strings).
    """
    assert [
        f.name
        for f in dataclasses.fields(StudyConfig)
        if f.name.startswith("transfer")
    ] == []
    for preset in PRESETS.values():
        assert "lorenz96" not in preset.core_systems


def test_test_sweep_sizes_follow_the_methods_document() -> None:
    """The test-sweep sizes follow the Methods document.

    ``n_test_sweep`` is 1000 (full) and 300 (pilot), and never exceeds
    ``n_test``.

    Reference: v3 section 4 and Methods v2, section M8 (decision D-15), written
    out here. The full sweep uses 1000 test states and the pilot 300. The sweep
    takes the first ``n_test`` rows, so it cannot be larger than ``n_test`` for
    any preset. The smoke value 60 is unchanged. Tolerance: none (exact integer
    equality and ordering).
    """
    assert PRESETS["full"].n_test_sweep == 1000
    assert PRESETS["pilot"].n_test_sweep == 300
    assert PRESETS["smoke"].n_test_sweep == 60
    for name, preset in PRESETS.items():
        assert preset.n_test_sweep <= preset.n_test, name


def test_k_rule_candidates_cover_eight() -> None:
    """The candidate numbers of regimes are {2, 3, 4, 5, 6, 8} (v3 section 5).

    These are the candidates ``K`` of the rule in Methods v2, section M7.

    This holds for the full and pilot presets; the smoke preset keeps its short
    list {2, 3, 4}. Reference: the candidate set written out from the proposal
    (decision D-13): ``K`` up to 8, with 12 and 16 kept only for the abstraction
    curve. Tolerance: none (exact comparison of integer lists).
    """
    for preset in (PRESETS["full"], PRESETS["pilot"]):
        assert [
            k for k in preset.regime_counts if k <= preset.regime_max_primary
        ] == [2, 3, 4, 5, 6, 8]
    smoke = PRESETS["smoke"]
    assert [
        k for k in smoke.regime_counts if k <= smoke.regime_max_primary
    ] == [2, 3, 4]


def test_phasej_differs_from_full_only_in_n_test() -> None:
    """``phasej`` is ``full`` with ``n_test`` = 4000 and nothing else changed.

    Every field of ``StudyConfig`` is compared, so a later edit that changes
    another setting of ``phasej`` (or of ``full`` alone) fails here.

    Reference: the specification of the preset, written out here: name
    ``phasej``, ``n_test`` 4000, construction 2000, calibration 1000, test sweep
    1000, and seed and seed id as ``full``. ``FULL`` is the class defaults
    (``StudyConfig()``), built here without the preset table. Tolerance: none
    (exact equality of every field, floats and tuples included).
    """
    full, phasej = StudyConfig(), PRESETS["phasej"]
    differing = {
        f.name
        for f in dataclasses.fields(StudyConfig)
        if getattr(phasej, f.name) != getattr(full, f.name)
    }
    assert differing == {"name", "n_test"}
    assert (phasej.name, phasej.n_test) == ("phasej", 4000)
    assert (full.name, full.n_test) == ("full", 1000)
    assert (
        phasej.n_construction,
        phasej.n_calibration,
        phasej.n_test_sweep,
    ) == (2000, 1000, 1000)
    assert (phasej.seed, phasej.seed_id) == (20261005, "DEV-0")
    assert PRESETS["full"] == full


def test_rq5hd_differs_from_full_in_four_fields() -> None:
    """``rq5hd`` is ``full`` with D = 10 on rossler_hyper alone.

    D is the embedding dimension. Reference: the hyperchaos gate in
    docs/agent/notes/rq5/rq5-09-hyperchaos-gate.md, and section 5.1 of
    docs/agent/notes/rq5/plan-t5cf.md, written out here:
    name ``rq5hd``, ``embedding_dim`` 10, ``core_systems`` the one extension
    system, no robustness systems; every other field as ``full``, and the
    existing presets unchanged. Tolerance: none (exact equality of fields).
    """
    full, hd = StudyConfig(), PRESETS["rq5hd"]
    differing = {
        f.name
        for f in dataclasses.fields(StudyConfig)
        if getattr(hd, f.name) != getattr(full, f.name)
    }
    assert differing == {
        "name",
        "embedding_dim",
        "core_systems",
        "robustness_systems",
    }
    assert (hd.name, hd.embedding_dim) == ("rq5hd", 10)
    assert hd.core_systems == ("rossler_hyper",)
    assert hd.robustness_systems == ()
    assert PRESETS["full"] == full
    assert (hd.seed, hd.seed_id) == (20261005, "DEV-0")
