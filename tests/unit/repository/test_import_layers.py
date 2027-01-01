"""Tests of the import direction between the folders of the code.

Reference: the two layer tables below, written by hand from the plan of the
file tree (2026-12-24), not from the imports. Tolerance: none. Every check
compares discrete sets for exact equality.

A folder may import from its own layer or from an earlier one. The method
package ``lpc`` never imports the study package ``lpcstudy``.
``KNOWN_EXCEPTIONS`` lists the imports of ``tools`` by the packages. A new one
fails the test, and so does a listed one that no longer exists.
"""

from __future__ import annotations

import ast
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

METHOD_LAYERS = (
    ("randomness", "digests", "threads", "floors"),
    ("systems", "horizon"),
    ("signal",),
    ("conditions", "alignment", "diagnosis"),
    ("state",),
    ("forecast",),
    ("blend", "causes"),
)
STUDY_LAYERS = (
    ("config", "acceptance", "progress"),
    ("statistics", "systems", "baselines"),
    ("seeds", "provenance", "records", "data", "evaluation"),
    ("counts", "dump"),
    ("cells", "hypotheses"),
    ("validation", "sensitivity"),
    ("run", "report"),
    ("screens", "error_law", "causes", "phase_j", "rq5", "survey"),
    ("__main__",),
)
KNOWN_EXCEPTIONS = {
    ("lpcstudy.seeds", "tools.ledger"),
    ("lpcstudy.seeds", "tools.seal_confirmatory_seed"),
}


def module_name(path: Path) -> str:
    """Return the dotted name of a file, and of a folder for ``__init__``."""
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imported_names(path: Path) -> set[str]:
    """Return the absolute names that a file imports, at any depth."""
    found = set()
    package = path.relative_to(ROOT).parent.parts
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = (
                package[: len(package) - node.level + 1] if node.level else ()
            )
            base = ".".join([*base, *([node.module] if node.module else [])])
            found |= {f"{base}.{alias.name}" for alias in node.names}
    return found


def module_imports() -> dict[str, set[str]]:
    """Return the modules that each module of the two packages imports.

    A name that a module defines counts as an import of the module.
    """
    files = {
        module_name(path): path
        for package in ("lpc", "lpcstudy", "tools")
        for path in sorted((ROOT / package).rglob("*.py"))
    }
    graph: dict[str, set[str]] = {}
    for module, path in files.items():
        if module.split(".")[0] == "tools":
            continue
        graph[module] = set()
        for name in imported_names(path):
            if name.split(".")[0] not in ("lpc", "lpcstudy", "tools"):
                continue
            home = name if name in files else name.rpartition(".")[0]
            graph[module].add(home)
        graph[module].discard(module)
    return graph


def folder(module: str) -> str:
    """Return the first part of a module name below its package."""
    return module.split(".")[1] if "." in module else ""


def broken_layers(package: str, layers: tuple[tuple[str, ...], ...]) -> set:
    """Return the imports in one package that point to a later layer."""
    layer = {name: i for i, names in enumerate(layers) for name in names}
    return {
        (module, target)
        for module, targets in module_imports().items()
        for target in targets
        if module.split(".")[0] == target.split(".")[0] == package
        and folder(module)
        and folder(target)
        and layer[folder(target)] > layer[folder(module)]
    }


def test_every_folder_has_a_layer() -> None:
    """The tables name each folder and top-level module once, and no other."""
    for package, layers in (("lpc", METHOD_LAYERS), ("lpcstudy", STUDY_LAYERS)):
        listed = [name for names in layers for name in names]
        found = {
            folder(m) for m in module_imports() if m.startswith(package + ".")
        }
        assert sorted(listed) == sorted(found)


def test_imports_point_to_the_same_or_an_earlier_layer() -> None:
    """No folder imports a folder of a later layer."""
    assert broken_layers("lpc", METHOD_LAYERS) == set()
    assert broken_layers("lpcstudy", STUDY_LAYERS) == set()


def test_the_method_does_not_import_the_study() -> None:
    """``lpc`` imports neither ``lpcstudy`` nor ``tools``."""
    outside = {
        (module, target)
        for module, targets in module_imports().items()
        for target in targets
        if module.split(".")[0] == "lpc" and target.split(".")[0] != "lpc"
    }
    assert outside == set()


def test_the_packages_import_only_the_known_tools() -> None:
    """The imports of ``tools`` are exactly the known exceptions."""
    found = {
        (module, target)
        for module, targets in module_imports().items()
        for target in targets
        if target.split(".")[0] == "tools"
    }
    assert found == KNOWN_EXCEPTIONS


def test_no_import_cycle_between_modules() -> None:
    """The modules have an import order (``CycleError`` otherwise).

    ``lpcstudy.rq5`` is outside the check. Four of its modules import one
    another, and their paths and contents belong to a frozen experiment.
    """
    graph = {
        module: targets
        for module, targets in module_imports().items()
        if folder(module) != "rq5"
    }
    assert set(graph) <= set(TopologicalSorter(graph).static_order())
