#!/usr/bin/env python3
"""Select the tests that a change can affect (DEVELOPMENT_WORKFLOW.md, "Tests").

After a change, the project runs only the tests that the change can affect,
never the whole suite. This set is the *blast radius*. The tool reads two
inputs:

* the *change set*: ``git diff --name-only <base>...HEAD`` plus the working
  tree;
* the *import graph* of ``lpcstudy/``: for each module, the modules of the
  package that it imports.

It applies the mapping table of DEVELOPMENT_WORKFLOW.md, "Tests". It
prints the selected tests and the exact command. With ``--run``, it runs
them one time for each CPU tier.

Safety rules:

* It selects ``slow`` or ``gpu`` tests only with ``--include-slow`` or
  ``--include-gpu``. It prints each excluded file.
* It never runs the ``gpu`` tier.
* It never builds a command that can run the whole suite.

No module in ``lpcstudy/`` imports the tool. Its tests are in
``tests/unit/test_tools_test_impact.py``. It uses the standard library only.

Exit codes:

* 0: the tool printed the selection, or the run passed.
* The exit code of pytest: a test failed with ``--run``.
* 2: a usage or environment error (not a git repository, a missing base,
  a module that does not parse).
"""

from __future__ import annotations

import argparse
import ast
import os
import shlex
import subprocess
import sys
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

# Name and directory of the package under test.
PACKAGE = "lpcstudy"
# Modules that most of the package imports. A change to one selects its
# transitive dependents and the integration tier.
CORE_MODULES = frozenset(
    {
        "config",
        "data",
        "systems",
        "dynamics",
        "statistics",
        "ensemble",
        "oracle",
    }
)
# Modules that run the study end to end. A change to one selects its direct
# dependents and the integration tier.
PIPELINE_MODULES = frozenset(
    {
        "pipeline",
        "handling",
        "rules",
        "scoring",
        "experiments",
        "report",
        "__main__",
    }
)
# Test tiers that run on the CPU, in run order.
CPU_TIERS = ("unit", "integration", "slow")
# All test tiers. The tool never runs the gpu tier.
ALL_TIERS = (*CPU_TIERS, "gpu")
# Files that no test reads.
NO_TEST_FILES = frozenset(
    {
        "README.md",
        "REPRODUCE.md",
        "ROADMAP.md",
        "DEVELOPMENT_WORKFLOW.md",
        "seeds/README.md",
        "tools/README.md",
    }
)
# Directories that no test reads.
NO_TEST_DIRS = ("docs/", ".claude/")
# Data files that a tool reads (its template and constants), mapped to the
# test file of that tool. A change to one selects that test only.
TOOL_DATA_TESTS = {
    "tools/findings/": "tests/unit/test_tools_findings_build.py",
}
# Paths that run the whole suite. A command never contains one.
WHOLE_SUITE = frozenset({"", ".", "./", "tests", "tests/"})
# Quiet pytest output: the summary line and the failures only.
PYTEST_FLAGS = ("-q", "--tb=short", "-rfE")
# The two tests that read the development seeds file.
SEEDS_TESTS = (
    "tests/unit/test_seeds.py",
    "tests/integration/test_cli_seeds.py",
)
# Scan-the-source rule: a test whose text holds one of these markers reads
# the package source. A change to any ``lpcstudy/*.py`` file can change what it reads, so the change selects
# it.
SCAN_MARKERS = ('glob("*.py")', "glob('*.py')")


class ToolError(Exception):
    """Signal a usage or environment error.

    ``main`` prints the error and exits with code 2.
    """


@dataclass
class Selection:
    """Hold the result of ``select``: the tests to run, and the reasons.

    Attributes
    ----------
    tiers : dict[str, list[str]]
        For each tier, the selected paths (files, or a tier directory),
        sorted and without duplicates.
    reasons : dict[str, list[str]]
        For each changed file, one ``rule -> paths`` text for each rule
        that applied.
    warnings : list[str]
        Warnings, without the ``warning:`` prefix.
    excluded : list[tuple[str, str]]
        ``(tier, path)`` of each slow or gpu file that the rules reach and
        the flags exclude.
    """

    tiers: dict[str, list[str]]
    reasons: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    excluded: list[tuple[str, str]] = field(default_factory=list)


# Import graph


def _edge_targets(node: ast.AST, package: Path) -> list[str]:
    """Return the ``lpcstudy`` modules that one import statement names.

    The docstring of ``build_graph`` gives the edge rules.
    """
    name = package.name
    targets: list[str] = []

    def from_names(names: list[ast.alias]) -> None:
        """Add each imported name, or ``__init__`` if it is not a module."""
        for alias in names:
            exists = (package / f"{alias.name}.py").is_file()
            targets.append(alias.name if exists else "__init__")

    if isinstance(node, ast.ImportFrom):
        parts = (node.module or "").split(".") if node.module else []
        if node.level == 1:
            if parts:
                targets.append(parts[0])
            else:
                from_names(node.names)
        elif node.level == 0 and parts and parts[0] == name:
            if len(parts) > 1:
                targets.append(parts[1])
            else:
                from_names(node.names)
    elif isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if parts[0] == name and len(parts) > 1:
                targets.append(parts[1])
    return [t for t in targets if not (package / t).is_dir()]


def build_graph(package_dir: str | Path) -> dict[str, list[str]]:
    """Build the import graph of a package from its source text.

    The function parses each ``<package_dir>/*.py`` with ``ast`` and walks
    the whole syntax tree. Thus imports in functions, classes, ``if`` and
    ``try`` blocks also count. The edge rules:

    * ``from .x import y``, ``from .x.y import z``, ``import lpcstudy.x``,
      ``from lpcstudy.x import y`` and ``from lpcstudy import x`` give ``x``.
    * ``from . import x`` gives ``x`` if ``x.py`` exists, else ``__init__``.
    * Two-dot, third-party and standard-library imports give no edge.
      A module gives no edge to itself.
    * A subpackage such as ``lpcstudy/rq5`` is not a node. Its modules have
      their own rule in ``_map_file``.
    * The implicit import of ``__init__`` by each submodule is not an edge.

    Parameters
    ----------
    package_dir : str or Path
        The package directory.

    Returns
    -------
    dict[str, list[str]]
        Each module stem, mapped to the sorted stems, without duplicates,
        that it imports directly.

    Raises
    ------
    ToolError
        If the directory is missing, or a module has a syntax error. The
        error names the module. The module is never skipped.
    """
    package = Path(package_dir)
    if not package.is_dir():
        raise ToolError(f"package directory not found: {package}")
    graph: dict[str, list[str]] = {}
    for path in sorted(package.glob("*.py")):
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError as error:
            raise ToolError(f"syntax error in {path}: {error}") from error
        found = {
            t for node in ast.walk(tree) for t in _edge_targets(node, package)
        }
        graph[path.stem] = sorted(found - {path.stem})
    return graph


# Change set


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run git in ``root`` and return the completed process.

    A nonzero exit code does not raise. The caller checks ``returncode``.
    """
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def default_base(root: str | Path) -> str:
    """Return the base revision for a run without ``--base``.

    Pull requests merge on GitHub, so the local ``main`` is often behind
    ``origin/main``. A stale base selects tests for changes that are already
    merged. If ``origin/main`` contains the local ``main``, it is the base.
    Otherwise the local ``main`` is.

    Parameters
    ----------
    root : str or Path
        The repository top-level directory.

    Returns
    -------
    str
        ``origin/main`` or ``main``.
    """
    contained = _git(root, "merge-base", "--is-ancestor", "main", "origin/main")
    return "origin/main" if contained.returncode == 0 else "main"


def changed_files(root: str | Path, base: str) -> list[str]:
    """Return the change set of the current branch.

    The set holds the files of the commits on the branch, and the staged,
    unstaged and untracked files. It is the union of
    ``git diff --name-only --no-renames <base>...HEAD``
    and ``git status --porcelain=v1 -z --untracked-files=all --no-renames``.
    A rename gives both paths. A deleted file stays in the set.

    Parameters
    ----------
    root : str or Path
        The repository top-level directory.
    base : str
        The base revision (``main``). It must exist. There is no fallback,
        because a guessed base can select too few tests.

    Returns
    -------
    list[str]
        POSIX paths relative to ``root``, sorted, without duplicates.

    Raises
    ------
    ToolError
        If ``root`` is not the top-level directory of a git repository,
        the base does not exist, or git fails.
    """
    root = Path(root).resolve()
    top = _git(root, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        raise ToolError(f"not a git repository: {root}")
    if Path(top.stdout.strip()).resolve() != root:
        raise ToolError(
            f"{root} is not the top-level directory of its git repository"
        )
    if (
        _git(
            root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"
        ).returncode
        != 0
    ):
        raise ToolError(f"base '{base}' not found")
    diff = _git(
        root, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"
    )
    status = _git(
        root,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--no-renames",
    )
    for done in (diff, status):
        if done.returncode != 0:
            raise ToolError(f"git failed: {done.stderr.strip()}")
    paths = {entry for entry in diff.stdout.split("\0") if entry}
    paths |= {
        entry[3:] for entry in status.stdout.split("\0") if len(entry) > 3
    }
    return sorted(paths)


# Selection


def _dependents(
    reverse: Mapping[str, Iterable[str]], module: str, transitive: bool
) -> list[str]:
    """Return the modules that import ``module``, directly or transitively.

    The search is breadth-first. An import cycle does not stop it.
    With ``transitive`` False, only the direct importers are returned.
    """
    seen, found, queue = {module}, [], deque([module])
    while queue:
        for dependent in reverse.get(queue.popleft(), ()):
            if dependent not in seen:
                seen.add(dependent)
                found.append(dependent)
                if transitive:
                    queue.append(dependent)
    return sorted(found)


def _exists(root: Path, relative: str) -> list[str]:
    """Return ``[relative]`` if the file exists under ``root``, else ``[]``."""
    return [relative] if (root / relative).is_file() else []


def _convention(root: Path, tier: str, module: str) -> list[str]:
    """Return the ``test_<m>.py`` and ``test_<m>_*.py`` files of a tier.

    The result holds only files that exist, as ``tests/<tier>/...`` paths.
    """
    folder = root / "tests" / tier
    names = {p.name for p in folder.glob(f"test_{module}.py")}
    names |= {p.name for p in folder.glob(f"test_{module}_*.py")}
    return [f"tests/{tier}/{name}" for name in sorted(names)]


def _test_files(root: Path) -> list[str]:
    """Return every ``tests/<tier>/**/test_*.py`` file, sorted.

    The paths are POSIX paths relative to ``root``.
    """
    found = []
    for tier in ALL_TIERS:
        folder = root / "tests" / tier
        found += [
            p.relative_to(root).as_posix() for p in folder.rglob("test_*.py")
        ]
    return sorted(found)


def scan_tests(
    root: Path, warnings: list[str]
) -> tuple[dict[str, set[str]], list[str]]:
    """Read each test file one time for the two extra rules.

    * Direct-import rule: a test that imports a changed module is selected,
      whatever its name.
    * Scan-the-source rule: a test that reads the package text is selected
      for any change to the package.

    The direct imports are the absolute ``lpcstudy`` edges of
    ``_edge_targets``, at any depth of the syntax tree. Strings, comments,
    ``importlib`` calls and relative imports do not count. A test file that
    does not parse gets a warning and no imports. It is never skipped
    silently.

    The owner accepted these rules as they are. They do not find a test
    that reads one package file by path, or that uses
    ``importlib.import_module`` or ``inspect.getsource``. Example:
    ``tests/unit/test_budget.py`` reads ``lpcstudy/experiments.py`` with
    ``read_text`` and looks for ``(200, m_draws)``. Add such a test by hand.
    A third marker would make the rules wider than the accepted rules.
    See DEF-0016 (missed direct importers) in docs/agent/records/defects.md.

    Returns
    -------
    tuple
        ``(imports, scanners)``. ``imports`` maps each test file to the
        package modules that it imports directly. ``scanners`` lists the
        test files whose text holds an entry of ``SCAN_MARKERS``.
    """
    package = root / PACKAGE
    imports: dict[str, set[str]] = {}
    scanners: list[str] = []
    for path in _test_files(root):
        text = (root / path).read_text(errors="replace")
        if any(marker in text for marker in SCAN_MARKERS):
            scanners.append(path)
        if PACKAGE not in text:
            continue
        try:
            tree = ast.parse(text, filename=path)
        except SyntaxError as error:
            warnings.append(
                f"syntax error in {path}: "
                f"its imports of {PACKAGE} cannot be read "
                f"({error.msg}, line {error.lineno})"
            )
            continue
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) or (
                isinstance(node, ast.ImportFrom) and node.level == 0
            ):
                found.update(_edge_targets(node, package))
        if found:
            imports[path] = found
    return imports, scanners


def _tier_of(path: str) -> str | None:
    """Return the tier of a ``tests/<tier>/...`` path, or None.

    The tier is the first directory under ``tests/``.
    """
    parts = Path(path).parts
    if len(parts) > 2 and parts[0] == "tests" and parts[1] in ALL_TIERS:
        return parts[1]
    return None


def _module_paths(
    module: str,
    graph: Mapping[str, list[str]],
    reverse: Mapping[str, list[str]],
    root: Path,
    core: frozenset[str],
    warnings: list[str],
) -> tuple[str, list[str]]:
    """Return the rule text and the test paths of a changed package module.

    Each module selects its own unit test. In addition:

    * a core module selects the tests of its transitive dependents and the
      integration tier;
    * a pipeline module selects the tests of its direct dependents and the
      integration tier;
    * any other module selects the tests of its direct dependents.
    """
    own = _exists(root, f"tests/unit/test_{module}.py")
    if not own:
        warnings.append(f"no test file for {PACKAGE}/{module}.py")
    if module == "__init__":
        warnings.append(
            "package __init__ changed: "
            "its implicit import by every module is not "
            "in the graph"
        )
    integration = (
        ["tests/integration"]
        if (root / "tests" / "integration").is_dir()
        else []
    )
    if module in core:
        rule, depth, extra = (
            "core module: own + transitive dependents + integration",
            True,
            True,
        )
    elif module in PIPELINE_MODULES:
        rule, depth, extra = (
            "pipeline module: own + direct dependents + integration",
            False,
            True,
        )
    else:
        rule, depth, extra = "module: own + direct dependents", False, False
    paths = list(own)
    for dependent in _dependents(reverse, module, depth):
        paths += _exists(root, f"tests/unit/test_{dependent}.py")
    if extra:
        if not integration:
            warnings.append("tests/integration does not exist")
        paths += integration
    return rule, paths


def _helper_paths(
    path: str, tier: str, root: Path, warnings: list[str]
) -> list[str]:
    """Return the test files of a tier whose text names a helper stem.

    A *helper* is a non-test file under ``tests/<tier>/``, such as a shared
    fixture module. The function adds a warning in both cases.
    """
    stem = Path(path).stem
    found = []
    for candidate in sorted((root / "tests" / tier).rglob("test_*.py")):
        if stem in candidate.read_text(errors="replace"):
            found.append(candidate.relative_to(root).as_posix())
    warnings.append(
        f"non-test file {path}: selected the {tier} tests that name '{stem}'"
        if found
        else f"non-test file {path}: no {tier} test names '{stem}'"
    )
    return found


def _map_file(
    path: str,
    graph: Mapping[str, list[str]],
    reverse: Mapping[str, list[str]],
    root: Path,
    core: frozenset[str],
    warnings: list[str],
) -> tuple[str, list[str]]:
    """Map one changed file to ``(rule text, test paths)``.

    The rules are those of DEVELOPMENT_WORKFLOW.md, "Tests". A file that
    no rule covers gets the default rule and a warning.
    """
    parts = Path(path).parts
    if path.startswith(".claude/hooks/") and path.endswith(".py"):
        test = f"tests/unit/test_{Path(path).stem}.py"
        return "agent hook: its test file", _exists(root, test)
    if path in NO_TEST_FILES or path.startswith(NO_TEST_DIRS):
        return "no tests (docs, .claude, readme)", []
    if path in {"pytest.ini", "tests/conftest.py"}:
        warnings.append(f"{path} changed: whole unit tier")
        return "test configuration: whole unit tier", ["tests/unit"]
    if path == "requirements.txt":
        warnings.append("requirements.txt changed: unit and integration tiers")
        return "requirements: unit tier + integration", [
            "tests/unit",
            "tests/integration",
        ]
    if path == "tests/integration/conftest.py":
        return "shared fixtures: whole integration tier", ["tests/integration"]
    if path == "seeds/development_seeds.json":
        missing = [name for name in SEEDS_TESTS if not (root / name).is_file()]
        warnings += [f"{name} does not exist ({path})" for name in missing]
        return "seeds file: the two seed tests", [
            n for n in SEEDS_TESTS if n not in missing
        ]
    if (
        len(parts) == 2
        and parts[0] == "tools"
        and path.endswith((".py", ".sh"))
    ):
        test = f"tests/unit/test_tools_{Path(path).stem}.py"
        if not (root / test).is_file():
            warnings.append(f"{path} has no test ({test})")
        return "tool: its test file", _exists(root, test)
    for prefix, test in TOOL_DATA_TESTS.items():
        if path.startswith(prefix):
            return "tool data file: its tool's test file", _exists(root, test)
    tier = _tier_of(path)
    if (
        tier is not None
        and Path(path).name.startswith("test_")
        and path.endswith(".py")
    ):
        return "test file: that file only", _exists(root, path)
    if tier is not None:
        return "test helper: tests naming it", _helper_paths(
            path, tier, root, warnings
        )
    if (
        len(parts) == 3
        and parts[:2] == (PACKAGE, "rq5")
        and path.endswith(".py")
    ):
        stem = Path(path).stem
        test = f"tests/unit/test_rq5_{stem}.py"
        if not (root / test).is_file():
            warnings.append(f"{path} has no test ({test})")
        return "rq5 module: its test file", _exists(root, test)
    if len(parts) == 2 and parts[0] == PACKAGE and path.endswith(".py"):
        return _module_paths(
            Path(path).stem, graph, reverse, root, core, warnings
        )
    warnings.append(f"unmapped file {path}: default rule used")
    stem = Path(path).stem
    paths = _exists(root, f"tests/unit/test_{stem}.py")
    for dependent in _dependents(reverse, stem, False):
        paths += _exists(root, f"tests/unit/test_{dependent}.py")
    return "default: own test + direct dependents", paths


def select(
    changed: Iterable[str],
    graph: Mapping[str, list[str]],
    root: str | Path,
    core: frozenset[str],
    include_slow: bool,
    include_gpu: bool,
) -> Selection:
    """Select the tests that a change set can affect.

    The base rules are the table of DEVELOPMENT_WORKFLOW.md, "Tests".
    For a changed ``lpcstudy/<m>.py``, two more rules apply (``scan_tests``):

    * a test file that imports ``<m>`` directly, whatever its name;
    * a test that reads the package source (``SCAN_MARKERS``), for any change to a ``lpcstudy/*.py`` file.

    The flags decide if the slow and gpu files that the rules reach are
    selected.

    Parameters
    ----------
    changed : iterable of str
        Changed paths relative to ``root`` (POSIX).
    graph : mapping
        Import graph from ``build_graph``.
    root : str or Path
        Repository root, where test files are looked up.
    core : frozenset of str
        Core module names.
    include_slow, include_gpu : bool
        If True, the slow or gpu tests that the rules reach are selected.
        If False, they are only listed as excluded.

    Returns
    -------
    Selection
        The paths of each tier, the reasons for each changed file, the
        warnings and the exclusions.
    """
    root = Path(root)
    reverse: dict[str, list[str]] = {}
    for module, imports in graph.items():
        for target in imports:
            reverse.setdefault(target, []).append(module)
    warnings: list[str] = []
    reasons: dict[str, list[str]] = {}
    wanted: set[str] = set()
    changed = sorted(set(changed))
    is_module = [
        len(Path(p).parts) == 2
        and p.startswith(f"{PACKAGE}/")
        and p.endswith(".py")
        for p in changed
    ]
    imports, scanners = (
        scan_tests(root, warnings) if any(is_module) else ({}, [])
    )

    def visible(paths: Iterable[str]) -> str:
        """Return the paths that the flags keep, as text for the reason."""
        kept = [
            p
            for p in paths
            if _tier_of(p) not in ("slow", "gpu")
            or (_tier_of(p) == "slow" and include_slow)
            or (_tier_of(p) == "gpu" and include_gpu)
        ]
        return " ".join(sorted(set(kept))) or "nothing"

    for path, module_file in zip(changed, is_module):
        rule, paths = _map_file(path, graph, reverse, root, core, warnings)
        if not (root / path).exists():
            warnings.append(f"{path} is deleted; mapped by name")
        extra: list[tuple[str, list[str]]] = []
        if module_file:
            module = Path(path).stem
            paths = [
                *paths,
                *_convention(root, "slow", module),
                *_convention(root, "gpu", module),
            ]
            extra = [
                (
                    "direct import: tests importing the module",
                    [t for t, found in imports.items() if module in found],
                ),
                (
                    "scan the source: tests reading the package text",
                    list(scanners),
                ),
            ]
        wanted.update(paths)
        reasons.setdefault(path, []).append(f"{rule} -> {visible(paths)}")
        for text, more in extra:
            wanted.update(more)
            reasons[path].append(f"{text} -> {visible(more)}")
    tiers: dict[str, list[str]] = {tier: [] for tier in ALL_TIERS}
    excluded: list[tuple[str, str]] = []
    for path in sorted(wanted):
        tier = path.split("/")[1]
        if (tier == "slow" and not include_slow) or (
            tier == "gpu" and not include_gpu
        ):
            excluded.append((tier, path))
        else:
            tiers[tier].append(path)
    # A selected tier directory includes the files in it, so it replaces them.
    for (
        tier,
        paths,
    ) in tiers.items():
        directories = [p for p in paths if p == f"tests/{tier}"]
        if directories:
            tiers[tier] = directories
    return Selection(tiers, reasons, list(dict.fromkeys(warnings)), excluded)


# Commands


def run_environment(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the environment of a test run.

    The environment sets the run on the CPU and stops JAX from a memory
    allocation in advance. It also sets a limit on the thread count.

    Parameters
    ----------
    base : mapping, optional
        The start environment (default ``os.environ``). An existing
        ``LPC_THREADS`` stays, else it is set to 4. Its value goes to the
        OMP, MKL and OpenBLAS thread variables.

    Returns
    -------
    dict[str, str]
        A new environment. ``base`` does not change.
    """
    env = dict(os.environ if base is None else base)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("LPC_THREADS", "4")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = env["LPC_THREADS"]
    return env


def pytest_commands(selection: Selection, root: str | Path) -> list[list[str]]:
    """Return one argument list for each CPU tier that has paths.

    The order is unit, integration, slow. The command is
    ``tools/run_tests.sh <tier> <paths>`` if the wrapper exists, else
    ``python -m pytest -q --tb=short -rfE <paths>``. This function never
    builds a command for the gpu tier.

    Raises
    ------
    ValueError
        If no CPU tier has a path, or a path can run the whole suite
        (``tests``, ``.``).
    """
    wrapper = Path(root) / "tools" / "run_tests.sh"
    commands = []
    for tier in CPU_TIERS:
        paths = selection.tiers.get(tier, [])
        if not paths:
            continue
        bad = [p for p in paths if p.rstrip("/") in WHOLE_SUITE]
        if bad:
            raise ValueError(
                f"refusing a whole-suite path in the {tier} tier: {bad}"
            )
        if wrapper.is_file():
            commands.append([str(wrapper), tier, *paths])
        else:
            commands.append(
                [sys.executable, "-m", "pytest", *PYTEST_FLAGS, *paths]
            )
    if not commands:
        raise ValueError("refusing to build a command with an empty path list")
    return commands


# Command line


def main(argv: list[str] | None = None) -> int:
    """Print the selection for the current change set.

    With ``--run``, also run the selection tier by tier. Stop at the first
    failure.

    Returns
    -------
    int
        The exit code: 0, the exit code of a failed tier, or 2 for a
        ``ToolError``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--base",
        help="base revision (default: origin/main if it contains main, "
        "else main)",
    )
    parser.add_argument(
        "--explain", action="store_true", help="print the rule for each file"
    )
    parser.add_argument(
        "--run", action="store_true", help="run the selection (CPU tiers)"
    )
    parser.add_argument("--include-slow", action="store_true")
    parser.add_argument("--include-gpu", action="store_true")
    parser.add_argument(
        "--root", default=str(Path(__file__).resolve().parents[1])
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        changed = changed_files(root, args.base or default_base(root))
        graph = build_graph(root / PACKAGE)
    except ToolError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    selection = select(
        changed, graph, root, CORE_MODULES, args.include_slow, args.include_gpu
    )
    if args.explain:
        for path, texts in selection.reasons.items():
            for text in texts:
                print(f"{path} -> {text}")
    for tier in ALL_TIERS:
        if selection.tiers[tier]:
            print(f"{tier}: {' '.join(selection.tiers[tier])}")
    for warning in selection.warnings:
        print(f"warning: {warning}")
    for tier, path in selection.excluded:
        print(f"excluded ({tier}): {path} (use --include-{tier})")
    if not any(selection.tiers.values()):
        print("no tests")
        return 0
    if not any(selection.tiers[tier] for tier in CPU_TIERS):
        print(
            "no CPU tests to run "
            "(gpu files are printed, never run by this tool)"
        )
        return 0
    commands = pytest_commands(selection, root)
    for command in commands:
        print("command: " + shlex.join(command))
    if args.run:
        env = run_environment()
        for command in commands:
            code = subprocess.run(
                command, cwd=root, env=env, check=False
            ).returncode
            if code != 0:
                return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
