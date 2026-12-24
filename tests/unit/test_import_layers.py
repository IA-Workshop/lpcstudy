"""Tests of the import direction between the modules of ``lpcstudy``.

Reference: the layer table below, written by hand from the architecture
decision of 2026-12-24 (staged split of the package), not from the imports.
Tolerance: none. Every check compares discrete sets for exact equality.

A module may import from its own layer or from an earlier one. The follow-on
study ``lpcstudy.rq5`` may import the core, and the core may not import it.
``KNOWN_EXCEPTIONS`` lists the imports that break the rule today. A new one
fails the test, and so does a listed one that no longer exists.
"""

from __future__ import annotations

import ast
from graphlib import TopologicalSorter
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "lpcstudy"

LAYERS = (
    ("config", "seeds", "provenance", "identifiers", "statistics"),
    (
        "systems",
        "embedding",
        "data",
        "dynamics",
        "networks",
        "estimation",
        "ensemble",
        "oracle",
    ),
    (
        "allocation",
        "records",
        "dump",
        "handling",
        "rules",
        "scoring",
        "pipeline",
    ),
    (
        "criteria",
        "h1",
        "h2",
        "h3",
        "qn",
        "gain_bound",
        "v7",
        "summaries",
        "validation",
    ),
    (
        "experiments",
        "ablation",
        "clip_sensitivity",
        "budget",
        "report",
        "contribution",
        "joint_decisions",
        "mechanisms",
        "screening",
        "window_fit",
        "correction",
        "trust",
        "error_budget",
        "error_law",
    ),
    ("__main__",),
)
LAYER_OF = {name: i for i, layer in enumerate(LAYERS) for name in layer}

KNOWN_EXCEPTIONS = {
    ("seeds", "tools.ledger"),
    ("seeds", "tools.seal_confirmatory_seed"),
}


def imported_modules(path: Path) -> set[str]:
    """Return the ``lpcstudy`` and ``tools`` modules that a core file imports.

    Function-level imports count. Names are absolute, and a module of
    ``lpcstudy.rq5`` is reported as ``lpcstudy.rq5``.
    """
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = f"lpcstudy.{base}".rstrip(".")
            names = [base]
            if base in ("lpcstudy", "tools"):
                names = [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        found |= {
            ".".join(name.split(".")[:2])
            for name in names
            if name.split(".")[0] in ("lpcstudy", "tools")
        }
    return found


def core_imports() -> dict[str, set[str]]:
    """Return the imports of every module file directly in the package."""
    return {
        path.stem: imported_modules(path)
        for path in sorted(PACKAGE.glob("*.py"))
        if path.stem != "__init__"
    }


def test_every_core_module_has_a_layer() -> None:
    """The layer table names each core module once, and nothing else."""
    assert set(core_imports()) == set(LAYER_OF)
    assert len(LAYER_OF) == sum(len(layer) for layer in LAYERS)


def test_imports_point_to_the_same_or_an_earlier_layer() -> None:
    """The imports that break the rule are exactly the known exceptions."""
    broken = set()
    for module, targets in core_imports().items():
        for target in targets:
            target_layer = LAYER_OF.get(target.removeprefix("lpcstudy."))
            if target_layer is None or target_layer > LAYER_OF[module]:
                broken.add((module, target))
    assert broken == KNOWN_EXCEPTIONS


def test_no_import_cycle_within_a_layer() -> None:
    """Imports within a layer have an order (``CycleError`` otherwise)."""
    graph = {
        module: {
            name
            for name in (t.removeprefix("lpcstudy.") for t in targets)
            if LAYER_OF.get(name) == LAYER_OF[module]
        }
        for module, targets in core_imports().items()
    }
    assert set(TopologicalSorter(graph).static_order()) == set(LAYER_OF)
