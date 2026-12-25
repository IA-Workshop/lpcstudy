#!/usr/bin/env python3
"""Select the tests that a change can affect (DEVELOPMENT_WORKFLOW.md, "Tests").

After a change, the project runs only the tests that the change can affect,
never the whole suite. This set is the *blast radius*. The tool reads two
inputs:

* the *change set*: ``git diff --name-only <base>...HEAD`` plus the working
  tree;
* the *import graph* of ``lpc/`` and ``lpcstudy/``: for each module, the
  modules of the two packages that it imports.

It applies the mapping table of DEVELOPMENT_WORKFLOW.md, "Tests". It
prints the selected tests and the exact command. With ``--run``, it runs
them one time for each CPU tier.

Safety rules:

* It selects ``slow`` or ``gpu`` tests only with ``--include-slow`` or
  ``--include-gpu``. It prints each excluded file.
* It never runs the ``gpu`` tier.
* It never builds a command that can run the whole suite.

No module of the packages imports the tool. Its tests are in
``tests/unit/tools/test_tools_test_impact.py``. It uses the standard library only.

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

# The packages under test: the method and the study.
PACKAGES = ("lpc", "lpcstudy")
# Modules and folders that most of the code imports. A change to one selects
# its transitive dependents and the integration tier.
CORE_MODULES = frozenset(
    {
        "lpc.blend.weight",
        "lpc.conditions",
        "lpc.forecast",
        "lpc.randomness",
        "lpc.signal",
        "lpc.systems",
        "lpcstudy.config",
        "lpcstudy.data",
        "lpcstudy.evaluation",
        "lpcstudy.statistics",
        "lpcstudy.systems",
    }
)
# Modules and folders that run the study end to end. A change to one selects
# its direct dependents and the integration tier.
PIPELINE_MODULES = frozenset(
    {
        "lpcstudy.__main__",
        "lpcstudy.cells",
        "lpcstudy.counts",
        "lpcstudy.records",
        "lpcstudy.report",
        "lpcstudy.run",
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
# Paths that run the whole suite. A command never contains one.
WHOLE_SUITE = frozenset({"", ".", "./", "tests", "tests/"})
# Quiet pytest output: the summary line and the failures only.
PYTEST_FLAGS = ("-q", "--tb=short", "-rfE")
# The two tests that read the development seeds file.
SEEDS_TESTS = (
    "tests/unit/lpcstudy/test_seeds.py",
    "tests/integration/test_cli_seeds.py",
)
# Scan-the-source rule: a test whose text holds one of these markers reads
# the source of the packages. A change to any module can change what it reads,
# so the change selects it.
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


def module_name(path: str) -> str | None:
    """Return the dotted name of a package file, or None for another file.

    The name of ``lpc/forecast/__init__.py`` is ``lpc.forecast``.
    """
    parts = Path(path).parts
    if len(parts) < 2 or parts[0] not in PACKAGES or not path.endswith(".py"):
        return None
    names = [*parts[:-1], Path(path).stem]
    return ".".join(names[:-1] if names[-1] == "__init__" else names)


def _import_target(name: str, root: Path) -> str:
    """Return the module that a dotted name is in.

    If a part of the name is a module file, the rest names its contents. A
    name that does not exist stays, so that a deleted module keeps its edges.
    """
    parts = name.split(".")
    for end in range(2, len(parts)):
        if root.joinpath(*parts[:end]).with_suffix(".py").is_file():
            return ".".join(parts[:end])
    return name


def _is_module(name: str, root: Path) -> bool:
    """Return True if a dotted name is a module file or a package folder."""
    path = root.joinpath(*name.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def _edge_targets(node: ast.AST, folder: str, root: Path) -> list[str]:
    """Return the package modules that one import statement names.

    ``folder`` is the dotted name of the package that holds the file, or
    empty for a file outside the packages. The docstring of ``build_graph``
    gives the edge rules.
    """
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names if "." in alias.name]
    elif isinstance(node, ast.ImportFrom):
        parents = folder.split(".") if folder else []
        if node.level > len(parents):
            return []
        parents = parents[: len(parents) - node.level + 1] if node.level else []
        base = ".".join([*parents, *([node.module] if node.module else [])])
        names = [
            full if _is_module(full, root) else base
            for full in (f"{base}.{alias.name}" for alias in node.names)
        ]
    else:
        return []
    return [
        _import_target(name, root)
        for name in names
        if name.split(".")[0] in PACKAGES
    ]


def build_graph(root: str | Path) -> dict[str, list[str]]:
    """Build the import graph of the packages from their source text.

    The function parses each module with ``ast`` and walks the whole syntax
    tree. Thus imports in functions, classes, ``if`` and ``try`` blocks also
    count. The edge rules:

    * ``from p.x import y``, ``from .x import y`` and ``import p.x`` give the
      module ``p.x``, at any depth of folders.
    * ``from p import x`` gives ``p.x`` if it is a module, else ``p``, which
      is the ``__init__`` file of the folder.
    * Third-party and standard-library imports, and a bare ``import p``, give
      no edge. A module gives no edge to itself.
    * The implicit import of ``__init__`` by each submodule is not an edge.

    Parameters
    ----------
    root : str or Path
        The repository root, which holds the folders ``PACKAGES``.

    Returns
    -------
    dict[str, list[str]]
        Each module name (``lpc.forecast.draws``), mapped to the sorted names,
        without duplicates, that it imports directly.

    Raises
    ------
    ToolError
        If no package folder exists, or a module has a syntax error. The
        error names the module. The module is never skipped.
    """
    root = Path(root)
    folders = [root / name for name in PACKAGES if (root / name).is_dir()]
    if not folders:
        raise ToolError(f"package directory not found in {root}")
    graph: dict[str, list[str]] = {}
    for path in sorted(p for folder in folders for p in folder.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError as error:
            raise ToolError(f"syntax error in {path}: {error}") from error
        relative = path.relative_to(root)
        name = module_name(relative.as_posix())
        folder = ".".join(relative.parent.parts)
        found = {
            target
            for node in ast.walk(tree)
            for target in _edge_targets(node, folder, root)
        }
        graph[name] = sorted(found - {name})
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


def _named(root: Path, tier: str, pattern: str) -> list[str]:
    """Return the test files of a tier with a name pattern, in any folder."""
    return sorted(
        path.relative_to(root).as_posix()
        for path in (root / "tests" / tier).rglob(pattern)
    )


def _exists(root: Path, relative: str) -> list[str]:
    """Return ``[relative]`` if the file exists under ``root``, else ``[]``."""
    return [relative] if (root / relative).is_file() else []


def _belongs(module: str, group: Iterable[str]) -> bool:
    """Return True if a module is in a group, or in a folder of the group."""
    return any(module == g or module.startswith(f"{g}.") for g in group)


def _convention(root: Path, tier: str, module: str) -> list[str]:
    """Return the test files of a tier that have the name of a module.

    For ``lpcstudy.rq5.store``, the names are ``test_store*.py`` and
    ``test_rq5_store*.py``. The result holds only files that exist.
    """
    parts = module.split(".")
    found = set()
    for stem in (parts[-1], "_".join(parts[-2:])):
        found |= set(_named(root, tier, f"test_{stem}.py"))
        if tier != "unit":
            found |= set(_named(root, tier, f"test_{stem}_*.py"))
    return sorted(found)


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

    The direct imports are the absolute package edges of
    ``_edge_targets``, at any depth of the syntax tree. Strings, comments,
    ``importlib`` calls and relative imports do not count. A test file that
    does not parse gets a warning and no imports. It is never skipped
    silently.

    The owner accepted these rules as they are. They do not find a test
    that reads one package file by path, or that uses
    ``importlib.import_module`` or ``inspect.getsource``. Example:
    ``tests/unit/lpcstudy/test_budget.py`` reads
    ``lpcstudy/validation/convergence.py`` with ``read_text`` and looks for
    ``(200, m_draws)``. Add such a test by hand. A third marker would make the
    rules wider than the accepted rules. See DEF-0016 (missed direct importers)
    in docs/agent/records/defects.md.

    Returns
    -------
    tuple
        ``(imports, scanners)``. ``imports`` maps each test file to the
        package modules that it imports directly. ``scanners`` lists the
        test files whose text holds an entry of ``SCAN_MARKERS``.
    """
    imports: dict[str, set[str]] = {}
    scanners: list[str] = []
    for path in _test_files(root):
        text = (root / path).read_text(errors="replace")
        if any(marker in text for marker in SCAN_MARKERS):
            scanners.append(path)
        if not any(name in text for name in PACKAGES):
            continue
        try:
            tree = ast.parse(text, filename=path)
        except SyntaxError as error:
            warnings.append(
                f"syntax error in {path}: "
                "its imports of the packages cannot be read "
                f"({error.msg}, line {error.lineno})"
            )
            continue
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) or (
                isinstance(node, ast.ImportFrom) and node.level == 0
            ):
                found.update(_edge_targets(node, "", root))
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
    imports: Mapping[str, set[str]],
) -> tuple[str, list[str]]:
    """Return the rule text and the test paths of a changed package module.

    The tests of a module are the unit tests that have its name or import it.
    Each module selects its own tests. In addition:

    * a core module selects the tests of its transitive dependents and the
      integration tier;
    * a pipeline module selects the tests of its direct dependents and the
      integration tier;
    * any other module selects the tests of its direct dependents.
    """

    def tests_of(name: str) -> list[str]:
        """Return the unit tests of one module."""
        return _convention(root, "unit", name) + [
            test
            for test, found in imports.items()
            if name in found and _tier_of(test) == "unit"
        ]

    own = tests_of(module)
    if not own and not any(module in found for found in imports.values()):
        warnings.append(f"no test file for {module.replace('.', '/')}.py")
    if (root / module.replace(".", "/") / "__init__.py").is_file():
        warnings.append(
            f"package __init__ of {module} changed: "
            "its implicit import by every module is not "
            "in the graph"
        )
    integration = (
        ["tests/integration"]
        if (root / "tests" / "integration").is_dir()
        else []
    )
    if _belongs(module, core):
        rule, depth, extra = (
            "core module: own + transitive dependents + integration",
            True,
            True,
        )
    elif _belongs(module, PIPELINE_MODULES):
        rule, depth, extra = (
            "pipeline module: own + direct dependents + integration",
            False,
            True,
        )
    else:
        rule, depth, extra = "module: own + direct dependents", False, False
    paths = list(own)
    for dependent in _dependents(reverse, module, depth):
        paths += tests_of(dependent)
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
    imports: Mapping[str, set[str]],
) -> tuple[str, list[str]]:
    """Map one changed file to ``(rule text, test paths)``.

    The rules are those of DEVELOPMENT_WORKFLOW.md, "Tests". A file that
    no rule covers gets the default rule and a warning.
    """
    parts = Path(path).parts
    if path.startswith(".claude/hooks/") and path.endswith(".py"):
        found = _named(root, "unit", f"test_{Path(path).stem}.py")
        return "agent hook: its test file", found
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
        name = f"test_tools_{Path(path).stem}.py"
        found = _named(root, "unit", name)
        if not found:
            warnings.append(f"{path} has no test ({name})")
        return "tool: its test file", found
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
    module = module_name(path)
    if module is not None:
        return _module_paths(
            module, graph, reverse, root, core, warnings, imports
        )
    warnings.append(f"unmapped file {path}: default rule used")
    found = _named(root, "unit", f"test_{Path(path).stem}.py")
    return "default: the test with its name", found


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
    For a changed module of the packages, two more rules apply
    (``scan_tests``):

    * a test file that imports the module directly, whatever its name;
    * a test that reads the source of the packages (``SCAN_MARKERS``).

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
        Names of the core modules and folders.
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
    modules = [module_name(p) for p in changed]
    imports, scanners = scan_tests(root, warnings) if any(modules) else ({}, [])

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

    for path, module in zip(changed, modules):
        rule, paths = _map_file(
            path, graph, reverse, root, core, warnings, imports
        )
        if not (root / path).exists():
            warnings.append(f"{path} is deleted; mapped by name")
        extra: list[tuple[str, list[str]]] = []
        if module:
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
        graph = build_graph(root)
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
