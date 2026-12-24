"""Test ``tools/test_impact.py``, the tool that selects the affected tests.

The *blast radius* of a change is the set of tests that the change can
affect. The tool computes it, so that the whole suite does not run after
each change. It maps each changed file to tests with the table in
DEVELOPMENT_WORKFLOW.md, section 4.2, and with the import graph of
``lpcstudy/`` (which module imports which). A wrong choice hides a broken
test or wastes time, so the tests check the mapping closely.

Reference for each test: the mapping table and the dependency graph of
section 4.2, applied by hand to a small synthetic package in ``tmp_path``.
Each test writes its expected sets literally. For the real package, the
reference is the fixture ``tests/unit/fixtures/lpcstudy_graph.json``,
derived by hand. No expected value comes from the output of the tool.

Tolerance: none. Each output is a discrete set of paths or an exit code,
compared for exact equality. The one numeric check is the run time of the
selection on the real package. Its bound (1.0 s) is the acceptance
criterion. The expected time is about 0.1 s.

No test starts pytest. A recorder replaces the subprocess calls of the
tool, and git calls pass through. Thus the tests check what the tool runs.
"""

from __future__ import annotations

import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "unit" / "fixtures" / "lpcstudy_graph.json"

_SPEC = importlib.util.spec_from_file_location(
    "test_impact", ROOT / "tools" / "test_impact.py"
)
assert _SPEC is not None and _SPEC.loader is not None
tool = importlib.util.module_from_spec(_SPEC)
sys.modules["test_impact"] = tool
_SPEC.loader.exec_module(tool)

CORE = frozenset({"base", "cyc"})
FILES = {
    "lpcstudy/__init__.py": "",
    "lpcstudy/base.py": "from .cyc import g\n\n\ndef f():\n    return g()\n",
    "lpcstudy/cyc.py": "from .base import f\n\n\ndef g():\n    return 1\n",
    "lpcstudy/leaf.py": "def h():\n    return 2\n",
    "lpcstudy/mid.py": (
        "from .base import f\n\n\ndef m():\n    from .leaf import h\n"
        "    return h() + f()\n"
    ),
    "lpcstudy/top.py": "from . import mid as m\nfrom .new import y\n",
    "lpcstudy/pipeline.py": "from .top import t\n",
    "tests/conftest.py": "",
    "tests/unit/test_base.py": "def test_a():\n    pass\n",
    "tests/unit/test_leaf.py": "def test_a():\n    pass\n",
    "tests/unit/test_mid.py": "def test_a():\n    pass\n",
    "tests/unit/test_top.py": "def test_a():\n    pass\n",
    "tests/unit/unit_helpers.py": "VALUE = 1\n",
    "tests/unit/test_uses_helper.py": "from unit_helpers import VALUE\n",
    "tests/integration/test_smoke.py": "def test_a():\n    pass\n",
    "tests/slow/test_base_coverage.py": "def test_a():\n    pass\n",
    "tests/gpu/test_mid_repro.py": "def test_a():\n    pass\n",
    "tools/foo.py": "X = 1\n",
    "tools/bar.sh": "echo bar\n",
    "tests/unit/test_tools_foo.py": "def test_a():\n    pass\n",
    "pytest.ini": "[pytest]\n",
    "requirements.txt": "numpy\n",
    "docs/x.md": "docs\n",
    ".claude/y.md": "agent\n",
    "README.md": "readme\n",
}
# Written by hand from FILES, plus the untracked `new.py` that the tests write.
GRAPH = {
    "__init__": [],
    "base": ["cyc"],
    "cyc": ["base"],
    "leaf": [],
    "mid": ["base", "leaf"],
    "new": [],
    "pipeline": ["top"],
    "top": ["mid", "new"],
}
UNIT = "tests/unit/"


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` with a fixed identity and return its stdout."""
    base = [
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "-c",
        "commit.gpgsign=false",
    ]
    done = subprocess.run(
        [*base, "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout


def write(repo: Path, rel: str, text: str) -> None:
    """Write ``text`` to ``repo/rel``, and make directories as necessary."""
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a committed synthetic repository on ``main``.

    The file ``lpcstudy/new.py`` is not written, so that tests can add it as an
    untracked file.
    """
    for rel, text in FILES.items():
        write(tmp_path, rel, text)
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "initial")
    return tmp_path


class Recorder:
    """Replace ``subprocess.run`` in the tool.

    Git runs for real; any other command is recorded and not run.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, codes: list[int] | None = None
    ) -> None:
        """Install the fake ``subprocess.run`` in the tool.

        Parameters
        ----------
        codes
            Exit codes that the fake returns, in order (default 0).
        """
        self.calls: list[tuple[list[str], dict | None]] = []
        self.codes = list(codes or [])
        real = subprocess.run

        def fake(argv, *args, **kwargs):  # noqa: ANN001, ANN202
            """Run git for real and record each other command."""
            argv = list(argv)
            if argv[0] == "git":
                return real(argv, *args, **kwargs)
            self.calls.append((argv, kwargs.get("env")))
            return subprocess.CompletedProcess(
                argv, self.codes.pop(0) if self.codes else 0
            )

        monkeypatch.setattr(tool.subprocess, "run", fake)


def pick(repo: Path, changed: list[str], **kwargs: bool):  # noqa: ANN201
    """Build the graph of ``repo`` and select the tests for ``changed``.

    Uses the synthetic core-module set ``CORE``.
    """
    graph = tool.build_graph(repo / "lpcstudy")
    return tool.select(
        changed,
        graph,
        repo,
        CORE,
        kwargs.get("include_slow", False),
        kwargs.get("include_gpu", False),
    )


# Tests of the import graph.


def test_graph_of_synthetic_package_equals_hand_written(repo: Path) -> None:
    """Make sure that the graph has function-level, alias, cycle and new edges.

    The new edges are those of an untracked module. Reference: ``GRAPH``,
    read by hand from the FILES strings above. ``mid -> leaf`` is only in a
    ``def``. ``top -> mid`` is only through ``from . import mid as m``. No
    tolerance.
    """
    write(repo, "lpcstudy/new.py", "")
    assert tool.build_graph(repo / "lpcstudy") == GRAPH


def test_graph_edge_forms(tmp_path: Path) -> None:
    """Make sure that each import form gives the correct edge or no edge.

    Reference: the edge rules of the tool design, applied by hand to the
    source of module ``m`` below. Edges:

    * one-dot and submodule imports (``.a.sub`` gives a),
    * ``from . import b`` (b.py exists),
    * ``from . import ghost`` (no ghost.py, so ``__init__``),
    * the absolute forms ``import lpcstudy.c``, ``import lpcstudy.d.deep``
      and ``from lpcstudy import e``,
    * imports nested in ``try``, ``if``, ``def`` and ``class`` (here ``f``,
      ``g``, ``h``).

    No edge: two dots, third-party and standard library, a bare
    ``import lpcstudy``, and the self-import ``from .m import me``. No
    tolerance.
    """
    pkg = tmp_path / "lpcstudy"
    for name in ("__init__", "a", "b", "c", "d", "e", "f", "g", "h"):
        write(pkg, f"{name}.py", "")
    write(
        pkg,
        "m.py",
        (
            "import numpy\nimport os.path\nfrom json import dumps\nfrom ..a "
            "import z\n"
            "from .a.sub import q\nfrom . import b as bb, ghost\nimport "
            "lpcstudy.c\n"
            "import lpcstudy.d.deep\nfrom lpcstudy import e\nimport "
            "lpcstudy\nfrom .m import me\n"
            "try:\n    from .f import w\nexcept ImportError:\n    pass\n"
            "if True:\n    from .g import v\n"
            "class K:\n    def meth(self):\n        from .h import u\n"
        ),
    )
    graph = tool.build_graph(pkg)
    assert graph["m"] == ["__init__", "a", "b", "c", "d", "e", "f", "g", "h"]
    assert all(deps == [] for name, deps in graph.items() if name != "m")


def test_graph_syntax_error_is_named_not_skipped(tmp_path: Path) -> None:
    """Make sure that a module that does not parse raises a named error.

    The tool does not skip the module. ``main`` changes the error to exit
    code 2. Reference: the Python grammar, in which ``def (`` is not valid.
    No tolerance.
    """
    write(tmp_path, "lpcstudy/broken.py", "def (\n")
    with pytest.raises(tool.ToolError, match="broken.py"):
        tool.build_graph(tmp_path / "lpcstudy")


# Tests of the mapping rules for each kind of changed file.


def test_a_leaf_change_selects_own_and_direct_dependents(repo: Path) -> None:
    """Make sure that a change to ``leaf`` selects its tests and those of mid.

    The only edge is the function-level import. Reference: section 4.2, row
    1, on GRAPH: the dependents of leaf are {mid}. Exact set equality.
    """
    sel = pick(repo, ["lpcstudy/leaf.py"])
    assert sel.tiers["unit"] == [UNIT + "test_leaf.py", UNIT + "test_mid.py"]
    assert (
        sel.tiers["integration"] == []
        and sel.tiers["slow"] == []
        and sel.tiers["gpu"] == []
    )
    assert sel.warnings == []


def test_b_core_change_selects_transitive_dependents_and_integration(
    repo: Path,
) -> None:
    """Make sure that a core module selects all dependents and integration.

    The core module ``base`` selects its own tests, mid and top (transitive,
    through ``from . import mid``), and the integration tier. Reference:
    section 4.2, row 2, on GRAPH. The dependents of base are {cyc, mid, top,
    pipeline}, and the cycle base <-> cyc stops. Only base, mid and top have
    unit files. The slow file is excluded by default, and ``include_slow``
    adds it. Exact set equality.
    """
    sel = pick(repo, ["lpcstudy/base.py"])
    assert sel.tiers["unit"] == [
        UNIT + "test_base.py",
        UNIT + "test_mid.py",
        UNIT + "test_top.py",
    ]
    assert sel.tiers["integration"] == ["tests/integration"]
    assert sel.tiers["slow"] == []
    assert ("slow", "tests/slow/test_base_coverage.py") in sel.excluded
    with_slow = pick(repo, ["lpcstudy/base.py"], include_slow=True)
    assert with_slow.tiers["slow"] == ["tests/slow/test_base_coverage.py"]
    assert with_slow.excluded == []


def test_pipeline_module_selects_own_dependents_and_integration(
    repo: Path,
) -> None:
    """Make sure that a pipeline module selects its tests and integration.

    It selects its own file, the files of its direct dependents and the
    integration tier. This is section 4.2, row 3. Reference: GRAPH has no
    dependent of ``pipeline``, and there is no ``test_pipeline.py``. Thus
    the selection is only the integration tier, with the "no test file"
    warning. Exact equality.
    """
    sel = pick(repo, ["lpcstudy/pipeline.py"])
    assert sel.tiers["unit"] == []
    assert sel.tiers["integration"] == ["tests/integration"]
    assert "no test file for lpcstudy/pipeline.py" in sel.warnings


def test_c_docs_and_agent_changes_select_nothing(
    repo: Path, monkeypatch, capsys
) -> None:  # noqa: ANN001
    """Make sure that docs, ``.claude/`` and README changes select no tests.

    The tool prints ``no tests``, exits 0, and starts no pytest. Reference:
    section 4.2, last row ("no tests"). The change is real (unstaged edits
    to three tracked files), and ``--run`` is on. Thus a wrong mapping
    starts the recorded runner.
    """
    for rel in ("docs/x.md", ".claude/y.md", "README.md"):
        write(repo, rel, "edited\n")
    recorder = Recorder(monkeypatch)
    code = tool.main(["--root", str(repo), "--run", "--explain"])
    out = capsys.readouterr().out
    assert code == 0
    assert "no tests" in out
    assert recorder.calls == []


def test_d_test_file_change_selects_that_file_only(repo: Path) -> None:
    """Make sure that a change to ``tests/unit/test_mid.py`` selects only it.

    Reference: section 4.2, row 4. Exact equality.
    """
    sel = pick(repo, ["tests/unit/test_mid.py"])
    assert sel.tiers == {
        "unit": ["tests/unit/test_mid.py"],
        "integration": [],
        "slow": [],
        "gpu": [],
    }


@pytest.mark.parametrize(
    ("path", "unit", "integration"),
    [
        ("pytest.ini", ["tests/unit"], []),
        ("tests/conftest.py", ["tests/unit"], []),
        ("requirements.txt", ["tests/unit"], ["tests/integration"]),
    ],
)
def test_e_gate_files_select_the_unit_tier_with_a_warning(
    repo: Path, path: str, unit: list[str], integration: list[str]
) -> None:
    """Make sure that the gate files select a whole tier and warn.

    pytest.ini and conftest.py select the whole unit tier. requirements.txt
    also adds the integration tier. Reference: section 4.2, rows 5 and 9,
    and the recorded decision for requirements.txt. Exact equality. The
    warning must say ``gate-sized``.
    """
    sel = pick(repo, [path])
    assert sel.tiers["unit"] == unit and sel.tiers["integration"] == integration
    assert any("gate-sized" in warning for warning in sel.warnings)
    if path == "requirements.txt":
        assert any("LPC.PC.17" in warning for warning in sel.warnings)


def test_f_new_module_selects_dependents_and_warns(repo: Path) -> None:
    """Make sure that a new module selects the tests of dependents and warns.

    The module has no test file. The untracked ``new`` selects ``test_top``
    and warns. Reference: section 4.2, "Unknown mapping". The dependents of
    new in GRAPH are {top}, and top has a unit file. Exact equality, through
    the real git change set (``new.py`` is untracked).
    """
    write(repo, "lpcstudy/new.py", "")
    graph = tool.build_graph(repo / "lpcstudy")
    changed = tool.changed_files(repo, "main")
    assert changed == ["lpcstudy/new.py"]
    sel = tool.select(changed, graph, repo, CORE, False, False)
    assert sel.tiers["unit"] == [UNIT + "test_top.py"]
    assert sel.warnings == ["no test file for lpcstudy/new.py"]


def test_g_slow_and_gpu_need_their_flags(repo: Path) -> None:
    """Make sure that slow and gpu tests need their flags to be selected.

    The tool also does not drop them silently: it lists each as excluded.
    Reference: the tier rule of the tool design, on FILES.
    ``test_mid_repro.py`` belongs to ``mid``, and ``test_base_coverage.py``
    to ``base``. A changed slow test file is excluded, not selected.
    """
    sel = pick(repo, ["lpcstudy/mid.py"])
    assert sel.tiers["gpu"] == [] and sel.tiers["slow"] == []
    assert sel.excluded == [("gpu", "tests/gpu/test_mid_repro.py")]
    assert pick(repo, ["lpcstudy/mid.py"], include_gpu=True).tiers["gpu"] == [
        "tests/gpu/test_mid_repro.py"
    ]
    direct = pick(repo, ["tests/slow/test_base_coverage.py"])
    assert all(paths == [] for paths in direct.tiers.values())
    assert direct.excluded == [("slow", "tests/slow/test_base_coverage.py")]
    assert pick(
        repo, ["tests/slow/test_base_coverage.py"], include_slow=True
    ).tiers["slow"] == ["tests/slow/test_base_coverage.py"]


def test_excluded_lines_are_printed(repo: Path, capsys) -> None:  # noqa: ANN001
    """Make sure that the excluded slow file has an ``excluded (slow)`` line.

    Reference: the output format of the tool design, and section 4.2, row 1.
    ``main`` uses the real core list, in which the synthetic ``base`` is not
    core. Thus the selection is the own file and the files of the direct
    dependents (cyc has no file, mid has one). Substring check on stdout.
    """
    write(repo, "lpcstudy/base.py", FILES["lpcstudy/base.py"] + "# edit\n")
    assert tool.main(["--root", str(repo)]) == 0
    out = capsys.readouterr().out
    assert (
        "excluded (slow): tests/slow/test_base_coverage.py (use --include-slow)"
        in out
    )
    assert "unit: tests/unit/test_base.py tests/unit/test_mid.py\n" in out
    assert "integration:" not in out


def test_h_nothing_runs_without_run_flag(
    repo: Path, monkeypatch, capsys
) -> None:  # noqa: ANN001
    """Make sure that without ``--run`` no pytest or wrapper command starts.

    The tool only prints a command. The recorder keeps each subprocess call
    that is not git, and the list must be empty.
    """
    write(repo, "lpcstudy/leaf.py", "def h():\n    return 3\n")
    recorder = Recorder(monkeypatch)
    assert tool.main(["--root", str(repo)]) == 0
    out = capsys.readouterr().out
    assert recorder.calls == []
    assert "command: " in out and "tests/unit/test_leaf.py" in out


def test_h_run_issues_one_flagged_command_per_cpu_tier(
    repo: Path, monkeypatch
) -> None:  # noqa: ANN001
    """Make sure that ``--run`` gives one quiet command for each CPU tier.

    The environment is the CPU environment. Reference: DEVELOPMENT_WORKFLOW.md
    4.5 and 4.6 (``-q --tb=short -rfE``, no ``-n``, no ``-s``,
    ``JAX_PLATFORMS=cpu``, threads 4). Gpu files do not run. Exact equality
    on the arguments and the environment. ``main`` uses the real core list.
    Thus the synthetic ``base`` is a plain module (own file and that of
    ``mid``), and ``pipeline`` is a pipeline module (integration).
    """
    write(repo, "lpcstudy/base.py", FILES["lpcstudy/base.py"] + "# edit\n")
    write(
        repo, "lpcstudy/pipeline.py", FILES["lpcstudy/pipeline.py"] + "# edit\n"
    )
    recorder = Recorder(monkeypatch)
    assert (
        tool.main(
            ["--root", str(repo), "--run", "--include-slow", "--include-gpu"]
        )
        == 0
    )
    flags = ["-q", "--tb=short", "-rfE"]
    assert [argv for argv, _ in recorder.calls] == [
        [
            sys.executable,
            "-m",
            "pytest",
            *flags,
            "tests/unit/test_base.py",
            "tests/unit/test_mid.py",
        ],
        [sys.executable, "-m", "pytest", *flags, "tests/integration"],
        [
            sys.executable,
            "-m",
            "pytest",
            *flags,
            "tests/slow/test_base_coverage.py",
        ],
    ]
    for _, env in recorder.calls:
        assert env["JAX_PLATFORMS"] == "cpu"
        assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_run_stops_at_first_failing_tier_and_returns_its_code(
    repo: Path, monkeypatch
) -> None:  # noqa: ANN001
    """Make sure that ``--run`` stops at the first failing tier with its code.

    The workflow is: fix, then run again with ``--lf``. Reference:
    DEVELOPMENT_WORKFLOW.md 4.4. The recorder fails the unit run with code 1.
    """
    write(repo, "lpcstudy/base.py", FILES["lpcstudy/base.py"] + "# edit\n")
    recorder = Recorder(monkeypatch, codes=[1])
    assert tool.main(["--root", str(repo), "--run"]) == 1
    assert len(recorder.calls) == 1


def test_run_delegates_to_the_wrapper_when_it_exists(
    repo: Path, monkeypatch
) -> None:  # noqa: ANN001
    """Make sure that ``--run`` calls ``tools/run_tests.sh`` if it exists.

    The call gives the tier and the paths. Reference: step 4 of the
    test-impact skill. The test only names the wrapper and never runs it.
    """
    write(repo, "tools/run_tests.sh", "echo wrapper\n")
    write(repo, "lpcstudy/leaf.py", "def h():\n    return 4\n")
    recorder = Recorder(monkeypatch)
    assert tool.main(["--root", str(repo), "--run"]) == 0
    assert [argv for argv, _ in recorder.calls] == [
        [
            str(repo / "tools" / "run_tests.sh"),
            "unit",
            "tests/unit/test_leaf.py",
            "tests/unit/test_mid.py",
        ]
    ]


def test_thread_environment_defaults_and_keeps_lpc_threads() -> None:
    """Make sure that the run uses the CPU and at most ``LPC_THREADS`` threads.

    The default is 4. Reference: DEVELOPMENT_WORKFLOW.md 4.5. Exact equality.
    """
    env = tool.run_environment({"JAX_PLATFORMS": "cuda", "PATH": "/bin"})
    assert env["JAX_PLATFORMS"] == "cpu" and env["LPC_THREADS"] == "4"
    assert env["PATH"] == "/bin"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert env[name] == "4"
    kept = tool.run_environment({"LPC_THREADS": "2"})
    assert kept["LPC_THREADS"] == "2" and kept["OMP_NUM_THREADS"] == "2"


@pytest.mark.parametrize(
    "paths", [[], ["tests"], ["tests/"], ["."], ["./"], ["tests/unit", "."]]
)
def test_commands_refuse_empty_and_whole_suite_paths(paths: list[str]) -> None:
    """Make sure that ``pytest_commands`` raises on an empty or full-suite path.

    The tool is its own guard, because the hook cannot see the subprocess of
    the tool. A tier directory such as ``tests/unit`` is allowed (the tests
    above check this).
    """
    selection = tool.Selection(
        tiers={"unit": paths, "integration": [], "slow": [], "gpu": []}
    )
    with pytest.raises(ValueError):
        tool.pytest_commands(selection, ROOT)


def test_commands_for_a_tier_directory_are_allowed(tmp_path: Path) -> None:
    """Make sure that a tier directory is a correct argument.

    A tier directory is not the whole suite. Exact command equality. The
    test does not depend on the repository: the root is an empty
    ``tmp_path`` with no ``tools/run_tests.sh``. Thus the tool builds the
    direct ``python -m pytest`` form, whether the real repository has the
    wrapper or not. The next test checks the wrapper form.
    """
    selection = tool.Selection(
        tiers={"unit": ["tests/unit"], "integration": [], "slow": [], "gpu": []}
    )
    assert not (tmp_path / "tools" / "run_tests.sh").exists()
    assert tool.pytest_commands(selection, tmp_path) == [
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-rfE",
            "tests/unit",
        ]
    ]


def test_commands_for_a_tier_directory_use_the_wrapper_when_it_exists(
    tmp_path: Path,
) -> None:
    """Make sure that a tier directory goes through ``tools/run_tests.sh``.

    This applies when the wrapper exists. Exact command equality.
    Reference: DEVELOPMENT_WORKFLOW.md 4.5: ``run_tests.sh <tier> <paths>``.
    The test only names the wrapper and never runs it.
    """
    write(tmp_path, "tools/run_tests.sh", "echo wrapper\n")
    selection = tool.Selection(
        tiers={"unit": ["tests/unit"], "integration": [], "slow": [], "gpu": []}
    )
    assert tool.pytest_commands(selection, tmp_path) == [
        [str(tmp_path / "tools" / "run_tests.sh"), "unit", "tests/unit"]
    ]


# Tests of the other mapping rules.


def test_tools_seeds_and_unknown_files(repo: Path) -> None:
    """Make sure that tools, the seeds file and unknown files map correctly.

    Reference: the section 4.2 rows for ``tools/<t>``, the seeds file and
    unknown files. A tool with a test file selects it, and a tool without
    one warns. The seeds file names two test files, and warns for those that
    do not exist. A file that the table does not name uses the default rule,
    with a warning. Exact equality.
    """
    write(repo, "notes.txt", "n\n")
    write(repo, "seeds/development_seeds.json", "{}\n")
    sel = pick(
        repo,
        [
            "tools/foo.py",
            "tools/bar.sh",
            "seeds/development_seeds.json",
            "notes.txt",
        ],
    )
    assert sel.tiers["unit"] == ["tests/unit/test_tools_foo.py"]
    assert sel.tiers["integration"] == []
    assert sel.warnings == [  # changed files are processed in sorted order
        "unmapped file notes.txt: default rule used",
        "tests/unit/test_seeds.py does not exist "
        "(seeds/development_seeds.json)",
        "tests/integration/test_cli_seeds.py does not exist "
        "(seeds/development_seeds.json)",
        "tools/bar.sh has no test (tests/unit/test_tools_bar.py)",
    ]


def test_tool_data_files_select_their_tools_test(repo: Path) -> None:
    """Make sure that a file in ``tools/findings/`` selects the findings test.

    A band or wording edit alone must run ``test_tools_findings_build.py``,
    with no warning, also when ``tools/findings_build.py`` did not change.
    Exact equality.
    """
    write(
        repo,
        "tests/unit/test_tools_findings_build.py",
        "def test_a():\n    pass\n",
    )
    write(repo, "tools/findings/design_constants.json", "{}\n")
    write(repo, "tools/findings/preliminary.template.md", "x\n")
    sel = pick(
        repo,
        [
            "tools/findings/design_constants.json",
            "tools/findings/preliminary.template.md",
        ],
    )
    assert sel.tiers["unit"] == ["tests/unit/test_tools_findings_build.py"]
    assert sel.warnings == []


def test_test_helper_selects_tests_that_name_it(repo: Path) -> None:
    """Make sure that a helper file in a tier selects the tests that name it.

    Reference: the rule for test files in the tool design.
    ``test_uses_helper.py`` imports ``unit_helpers``, and ``test_base.py``
    does not. Exact equality, with a warning.
    """
    sel = pick(repo, ["tests/unit/unit_helpers.py"])
    assert sel.tiers["unit"] == ["tests/unit/test_uses_helper.py"]
    assert sel.warnings


def test_deleted_files_are_kept_and_warned(repo: Path) -> None:
    """Make sure that a deleted module keeps its test file and dependents.

    The tool also gives a warning. Reference: the tool design ("a deleted
    path is kept and mapped by name, with a warning"). ``leaf.py`` is
    removed. ``mid`` still names it, so the test file of mid stays selected.
    Exact equality.
    """
    (repo / "lpcstudy" / "leaf.py").unlink()
    sel = pick(repo, ["lpcstudy/leaf.py"])
    assert "lpcstudy/leaf.py is deleted; mapped by name" in sel.warnings
    assert sel.tiers["unit"] == [UNIT + "test_leaf.py", UNIT + "test_mid.py"]


def test_explain_lists_one_line_per_changed_file(
    repo: Path, capsys
) -> None:  # noqa: ANN001
    """Make sure that ``--explain`` prints one line for each changed file.

    The line is ``<file> -> <rule> -> <paths>``.
    """
    write(repo, "lpcstudy/leaf.py", "def h():\n    return 5\n")
    write(repo, "docs/x.md", "edited\n")
    assert tool.main(["--root", str(repo), "--explain"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(
        line.startswith("lpcstudy/leaf.py -> ")
        and line.endswith("tests/unit/test_leaf.py tests/unit/test_mid.py")
        for line in lines
    )
    assert any(
        line.startswith("docs/x.md -> ") and line.endswith("nothing")
        for line in lines
    )


# Tests of the change set from git.


def test_change_set_union_of_committed_staged_unstaged_untracked(
    repo: Path,
) -> None:
    """Make sure that the change set has all four kinds of changed files.

    The kinds are committed, staged, unstaged and untracked. Reference: the
    git definitions, set up by hand with one file in each state, and an
    untracked file in a new directory. Exact equality (sorted).
    """
    git(repo, "checkout", "-q", "-b", "feat")
    write(repo, "docs/x.md", "committed\n")
    git(repo, "commit", "-q", "-am", "branch commit")
    write(repo, "README.md", "staged\n")
    git(repo, "add", "README.md")
    write(repo, "lpcstudy/leaf.py", "def h():\n    return 9\n")
    write(repo, "tests/unit/fixtures/new.json", "{}\n")
    assert tool.changed_files(repo, "main") == [
        "README.md",
        "docs/x.md",
        "lpcstudy/leaf.py",
        "tests/unit/fixtures/new.json",
    ]


def test_change_set_rename_gives_both_paths_and_deletion_is_kept(
    repo: Path,
) -> None:
    """Make sure that a rename gives both paths and a deletion is kept.

    Reference: git semantics, set up by hand (``git mv`` and ``git rm``).
    Exact equality.
    """
    git(repo, "mv", "lpcstudy/leaf.py", "lpcstudy/leaf2.py")
    git(repo, "rm", "-q", "tests/unit/test_top.py")
    assert tool.changed_files(repo, "main") == [
        "lpcstudy/leaf.py",
        "lpcstudy/leaf2.py",
        "tests/unit/test_top.py",
    ]


def test_missing_base_is_an_error_not_a_fallback(
    repo: Path, capsys
) -> None:  # noqa: ANN001
    """Make sure that a base that does not exist exits 2 with a message.

    A fallback can select too few tests. Exact exit code, and the message
    names the base.
    """
    assert tool.main(["--root", str(repo), "--base", "nope"]) == 2
    assert "base 'nope' not found" in capsys.readouterr().err


def test_not_a_git_repository_is_an_error(
    tmp_path: Path, capsys
) -> None:  # noqa: ANN001
    """Make sure that outside a git repository the tool exits 2 and says so."""
    write(tmp_path, "lpcstudy/a.py", "")
    assert tool.main(["--root", str(tmp_path)]) == 2
    assert "not a git repository" in capsys.readouterr().err


def test_syntax_error_in_package_exits_two(
    repo: Path, capsys
) -> None:  # noqa: ANN001
    """Make sure that a package module that does not parse gives exit 2.

    The error message names the file.
    """
    write(repo, "lpcstudy/leaf.py", "def (\n")
    assert tool.main(["--root", str(repo)]) == 2
    assert "leaf.py" in capsys.readouterr().err


# Tests on the real package.


def test_graph_equals_hand_derived_fixture() -> None:
    """Make sure that the graph of ``lpcstudy/`` equals the hand-made fixture.

    Reference: ``tests/unit/fixtures/lpcstudy_graph.json``, the independent
    reference. It was derived from the ``from .x import`` statements of each
    module, with function-level imports, before the tool existed. The git
    history shows the fixture committed before the tool. Update the fixture
    by hand in the same change as each import edit, never from tool output.
    Until then, a change to the import graph fails this test. Tolerance:
    none, exact equality of a discrete mapping.
    """
    expected = json.loads(FIXTURE.read_text())["graph"]
    assert tool.build_graph(ROOT / "lpcstudy") == expected


def test_fixture_schema() -> None:
    """Make sure that the fixture maps the 32 modules to sorted lists of keys.

    Reference: the file listing of ``lpcstudy/`` (``*.py`` names) and the
    schema of the tool design.
    """
    data = json.loads(FIXTURE.read_text())
    assert set(data) == {"description", "source_commit", "graph"}
    graph = data["graph"]
    stems = sorted(path.stem for path in (ROOT / "lpcstudy").glob("*.py"))
    assert sorted(graph) == stems and len(stems) == 32
    for deps in graph.values():
        assert deps == sorted(set(deps)) and set(deps) <= set(stems)


def test_function_level_import_is_an_edge(tmp_path: Path) -> None:
    """Make sure that a nested import adds exactly one edge.

    This shows that the comparison is sensitive. Reference: the fixture. The
    test appends ``def _probe(): from .config import StudyConfig`` to
    ``embedding.py`` in a copy of the package. Then the graph must differ
    from the fixture by exactly ``embedding -> config``. Exact equality.
    """
    pkg = tmp_path / "lpcstudy"
    shutil.copytree(
        ROOT / "lpcstudy", pkg, ignore=shutil.ignore_patterns("__pycache__")
    )
    with (pkg / "embedding.py").open("a") as handle:
        handle.write(
            "\n\ndef _probe():\n    from .config import StudyConfig\n    "
            "return StudyConfig\n"
        )
    expected = json.loads(FIXTURE.read_text())["graph"]
    expected["embedding"] = ["config"]
    assert tool.build_graph(pkg) == expected


def test_subpackage_import_is_not_an_edge(tmp_path: Path) -> None:
    """Make sure that an import of a subpackage module gives no edge.

    Reference: the fixture, whose values are only module stems (schema
    test). The test appends ``def _probe(): from .rq5 import guard`` to
    ``embedding.py`` in a copy of the package. The graph must still equal
    the fixture. Exact equality.
    """
    pkg = tmp_path / "lpcstudy"
    shutil.copytree(
        ROOT / "lpcstudy", pkg, ignore=shutil.ignore_patterns("__pycache__")
    )
    with (pkg / "embedding.py").open("a") as handle:
        handle.write(
            "\n\ndef _probe():\n    from .rq5 import guard\n    return guard\n"
        )
    expected = json.loads(FIXTURE.read_text())["graph"]
    assert tool.build_graph(pkg) == expected


def test_selection_runtime_on_the_real_package_is_under_one_second() -> None:
    """Make sure that the graph and selection on the real package take < 1 s.

    The test treats each module as changed. Reference: the acceptance
    criterion (run time under 1 s on the real package). Tolerance: the
    expected time is about 0.1 s (18 files, about 5000 lines,
    ``ast.parse``). Thus the 1.0 s bound leaves a margin of about 10 on a
    loaded 2-core CPU. One measurement, never repeated.
    """
    changed = [
        f"lpcstudy/{path.name}"
        for path in sorted((ROOT / "lpcstudy").glob("*.py"))
    ]
    changed.append("tests/conftest.py")
    start = time.perf_counter()
    graph = tool.build_graph(ROOT / "lpcstudy")
    selection = tool.select(
        changed, graph, ROOT, tool.CORE_MODULES, False, False
    )
    elapsed = time.perf_counter() - start
    assert selection.tiers["unit"]
    assert elapsed < 1.0


def test_command_line_text_is_shell_quoted(
    repo: Path, capsys
) -> None:  # noqa: ANN001
    """Make sure that the printed command is the shell-quoted argument list."""
    write(repo, "lpcstudy/leaf.py", "def h():\n    return 6\n")
    tool.main(["--root", str(repo)])
    line = next(
        row
        for row in capsys.readouterr().out.splitlines()
        if row.startswith("command:")
    )
    argv = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-rfE",
        "tests/unit/test_leaf.py",
        "tests/unit/test_mid.py",
    ]
    assert line == "command: " + shlex.join(argv)


# Tests of deleted test files, gpu files and the module lists.


def test_deleted_and_renamed_test_files_are_not_selected(repo: Path) -> None:
    """Make sure that a deleted test file selects nothing.

    A renamed test file selects its new path. Reference: the tool design ("a
    deleted path is kept and mapped by name, own test file if present"), and
    the behavior of pytest (a path that does not exist is an error). The
    setup uses ``git mv`` and ``git rm`` on the synthetic repository. Exact
    equality.
    """
    graph = tool.build_graph(repo / "lpcstudy")
    git(repo, "mv", "tests/unit/test_top.py", "tests/unit/test_top2.py")
    changed = tool.changed_files(repo, "main")
    assert changed == ["tests/unit/test_top.py", "tests/unit/test_top2.py"]
    sel = tool.select(changed, graph, repo, CORE, False, False)
    assert sel.tiers["unit"] == ["tests/unit/test_top2.py"]
    assert "tests/unit/test_top.py is deleted; mapped by name" in sel.warnings
    git(repo, "rm", "-q", "-f", "tests/unit/test_top2.py")
    removed = tool.changed_files(repo, "main")
    assert removed == ["tests/unit/test_top.py"]
    sel = tool.select(removed, graph, repo, CORE, False, False)
    assert (
        all(paths == [] for paths in sel.tiers.values()) and sel.excluded == []
    )


def test_gpu_files_are_listed_but_never_run(
    repo: Path, monkeypatch, capsys
) -> None:  # noqa: ANN001
    """Make sure that ``--run --include-gpu`` prints a gpu file, never runs it.

    Reference: the ``--run`` rule of the tool design (the tool prints gpu
    files and never runs them). ``mid`` is a plain module in ``main`` (own
    file and that of ``top``), and ``test_mid_repro.py`` belongs to ``mid``.
    Exact equality on the recorded commands. A change of only gpu files runs
    nothing.
    """
    write(repo, "lpcstudy/mid.py", FILES["lpcstudy/mid.py"] + "# edit\n")
    recorder = Recorder(monkeypatch)
    assert tool.main(["--root", str(repo), "--run", "--include-gpu"]) == 0
    out = capsys.readouterr().out
    assert "gpu: tests/gpu/test_mid_repro.py" in out
    assert [argv for argv, _ in recorder.calls] == [
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-rfE",
            "tests/unit/test_mid.py",
            "tests/unit/test_top.py",
        ]
    ]
    git(repo, "checkout", "-q", "lpcstudy/mid.py")
    write(
        repo,
        "tests/gpu/test_mid_repro.py",
        FILES["tests/gpu/test_mid_repro.py"] + "# edit\n",
    )
    gpu_only = Recorder(monkeypatch)
    assert tool.main(["--root", str(repo), "--run", "--include-gpu"]) == 0
    assert gpu_only.calls == []
    assert "no CPU tests to run" in capsys.readouterr().out


def test_core_and_pipeline_constants_equal_the_workflow_lists() -> None:
    """Make sure that the core and pipeline lists equal those of section 4.2.

    The lists are ``CORE_MODULES`` and ``PIPELINE_MODULES``. Reference:
    section 4.2, mapping rules. Core modules: ``config``, ``data``,
    ``systems``, ``dynamics``, ``statistics``, ``ensemble``, ``oracle``. The
    pipeline row: ``pipeline``, ``experiments``, ``report``, ``__main__``.
    The lists are copied by hand from the text. Exact equality.
    """
    assert tool.CORE_MODULES == frozenset(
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
    assert tool.PIPELINE_MODULES == frozenset(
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


# Tests of the direct-import rule and the source-scan rule. See DEF-0016
# (missed direct importers) in docs/agent/records/defects.md.

WIDE = (
    "from lpcstudy.leaf import h\nfrom lpcstudy import cyc\n\n\n"
    "def test_a():\n    import lpcstudy.mid as m\n    assert m and h and cyc\n"
)
TEXT_ONLY = (
    "import numpy\n# lpcstudy.leaf is only named in this comment\n\n\n"
    "def test_a():\n    assert 'from lpcstudy.leaf import h' and numpy\n"
)


def test_direct_import_selects_a_test_whatever_its_name(repo: Path) -> None:
    """Make sure that a test that imports a changed module directly is selected.

    A test that does not import it is not selected. Reference:
    ``test_wide.py`` (WIDE above), read by hand. It imports ``leaf``
    (``from lpcstudy.leaf import``), ``cyc`` (``from lpcstudy import cyc``)
    and, in a function, ``mid`` (``import lpcstudy.mid as m``). There is no
    module ``wide``. The expected sets come literally from the rules: the
    name rules (own file, files of direct dependents) plus the direct
    importers. ``cyc`` and ``mid`` import ``base``, but the test does not.
    Thus a change to ``base`` must not select it, because the rule is not
    transitive. Exact equality.
    """
    write(repo, "tests/unit/test_wide.py", WIDE)
    assert pick(repo, ["lpcstudy/leaf.py"]).tiers["unit"] == [
        UNIT + "test_leaf.py",
        UNIT + "test_mid.py",
        UNIT + "test_wide.py",
    ]
    assert (
        UNIT + "test_wide.py" in pick(repo, ["lpcstudy/mid.py"]).tiers["unit"]
    )
    cyc = pick(repo, ["lpcstudy/cyc.py"])
    assert UNIT + "test_wide.py" in cyc.tiers["unit"]
    assert "test_wide.py" in " ".join(cyc.reasons["lpcstudy/cyc.py"])
    assert (
        UNIT + "test_wide.py"
        not in pick(repo, ["lpcstudy/base.py"]).tiers["unit"]
    )


def test_a_text_mention_is_not_an_import_and_a_broken_test_is_named(
    repo: Path,
) -> None:
    """Make sure that strings, comments and other packages select no test.

    A test that does not parse gives a warning. Reference: ``TEXT_ONLY``
    imports only numpy, and names ``lpcstudy.leaf`` in a comment and a
    string. ``def (`` is not valid Python. The broken file also names the
    package, so its imports matter. A broken file that never names the
    package cannot affect the selection, and the tool does not read it.
    Expected: neither file is selected, because no import of the broken file
    can be read. A warning names the broken file, so it is not skipped
    silently. Exact equality.
    """
    write(repo, "tests/unit/test_text.py", TEXT_ONLY)
    write(
        repo,
        "tests/unit/test_broken.py",
        "from lpcstudy.leaf import h\ndef (\n",
    )
    sel = pick(repo, ["lpcstudy/leaf.py"])
    assert sel.tiers["unit"] == [UNIT + "test_leaf.py", UNIT + "test_mid.py"]
    assert any("test_broken.py" in w and "syntax" in w for w in sel.warnings)
    assert not any("test_text.py" in w for w in sel.warnings)


def test_direct_import_respects_the_tiers(repo: Path) -> None:
    """Make sure that slow and gpu importers are excluded without the flags.

    Integration importers stay. Reference: the tool design. Slow and gpu
    files that a rule reaches follow the flags, as for each rule. The files
    are written by hand, and each imports ``lpcstudy.leaf``. Exact equality.
    """
    write(repo, "tests/slow/test_wide_slow.py", "from lpcstudy.leaf import h\n")
    write(repo, "tests/gpu/test_wide_gpu.py", "from lpcstudy.leaf import h\n")
    write(
        repo,
        "tests/integration/test_wide_int.py",
        "from lpcstudy.leaf import h\n",
    )
    plain = pick(repo, ["lpcstudy/leaf.py"])
    assert plain.tiers["integration"] == ["tests/integration/test_wide_int.py"]
    assert plain.tiers["slow"] == [] and plain.tiers["gpu"] == []
    assert ("slow", "tests/slow/test_wide_slow.py") in plain.excluded
    assert ("gpu", "tests/gpu/test_wide_gpu.py") in plain.excluded
    both = pick(repo, ["lpcstudy/leaf.py"], include_slow=True, include_gpu=True)
    assert "tests/slow/test_wide_slow.py" in both.tiers["slow"]
    assert "tests/gpu/test_wide_gpu.py" in both.tiers["gpu"]
    assert both.excluded == []


def test_scan_rule_selects_source_scanning_tests_for_any_package_change(
    repo: Path,
) -> None:
    """Make sure that tests that read the package source follow each change.

    The same applies to tests that read the graph fixture. Reference: the
    status line of DEF-0016 (missed direct importers). ``test_scan.py`` globs
    ``*.py``, and ``test_graphref.py`` names ``lpcstudy_graph.json``. Neither
    imports the package, and no module is named ``scan`` or ``graphref``.
    Expected: both are selected for ``leaf.py`` and for ``__init__.py`` (any
    module). They are not selected for a change to a test, a tool or a doc.
    Exact equality.
    """
    write(
        repo,
        "tests/unit/test_scan.py",
        'def test_a(p):\n    return sorted(p.glob("*.py"))\n',
    )
    write(repo, "tests/unit/test_graphref.py", "NAME = 'lpcstudy_graph.json'\n")
    both = [UNIT + "test_graphref.py", UNIT + "test_scan.py"]
    assert pick(repo, ["lpcstudy/leaf.py"]).tiers["unit"] == sorted(
        [UNIT + "test_leaf.py", UNIT + "test_mid.py", *both]
    )
    assert all(
        p in pick(repo, ["lpcstudy/__init__.py"]).tiers["unit"] for p in both
    )
    for other in ("tests/unit/test_leaf.py", "tools/foo.py", "docs/x.md"):
        assert not set(both) & set(pick(repo, [other]).tiers["unit"]), other


def test_fixture_graph_on_the_real_tree_selects_the_def_0016_cases() -> None:
    """Make sure that the fixture graph selects the two missed test cases.

    Reference: DEF-0016 (missed direct importers), entry and status line.
    ``test_identifiers.py`` scans the source text of each
    ``lpcstudy/*.py``, so it must follow each package change. A docstring
    change in ``statistics.py`` once broke develop. ``test_validation.py``
    imports ``lpcstudy.analysis`` (its line 22), and the tool missed it on a
    change to ``analysis``. ``test_tools_test_impact.py`` checks the
    fixture. The graph is the fixture, not the graph of the tool. These are
    membership checks on the real tree. The next test bounds the rest.
    """
    graph = json.loads(FIXTURE.read_text())["graph"]
    stats = tool.select(
        ["lpcstudy/statistics.py"], graph, ROOT, tool.CORE_MODULES, False, False
    )
    assert UNIT + "test_identifiers.py" in stats.tiers["unit"]
    assert UNIT + "test_tools_test_impact.py" in stats.tiers["unit"]
    analysis = tool.select(
        ["lpcstudy/analysis.py"], graph, ROOT, tool.CORE_MODULES, False, False
    )
    assert {
        UNIT + "test_validation.py",
        UNIT + "test_identifiers.py",
        UNIT + "test_tools_test_impact.py",
    } <= set(analysis.tiers["unit"])


def test_selection_is_no_larger_than_the_rules_a_change_to_embedding() -> None:
    """Make sure that each file selected for ``embedding.py`` has a reason.

    This applies to each selected unit or integration test file. Reference:
    an independent method. The allowed reasons are:

    * the name rules, read from the fixture graph: the own file
      ``test_embedding``, and the files of modules that import
      ``embedding`` directly (``data``, ``ensemble``). ``embedding`` is not
      a core module. Thus there is no transitive step, and no integration
      directory for a plain module.
    * a regular-expression match of ``lpcstudy.embedding`` or
      ``from lpcstudy import ... embedding`` in the test file (not the
      ``ast`` of the tool).
    * a scan marker (``glob("*.py")`` or ``lpcstudy_graph.json``) in the
      text.

    A selected file with none of these fails. Exact membership, no tolerance.
    """
    import re

    graph = json.loads(FIXTURE.read_text())["graph"]
    sel = tool.select(
        ["lpcstudy/embedding.py"], graph, ROOT, tool.CORE_MODULES, False, False
    )
    by_name = {
        f"tests/unit/test_{m}.py"
        for m in [
            "embedding",
            *[k for k, deps in graph.items() if "embedding" in deps],
        ]
    }
    pattern = re.compile(
        r"lpcstudy\.embedding\b|from lpcstudy import[^\n]*\bembedding\b"
    )
    for tier in ("unit", "integration"):
        for path in sel.tiers[tier]:
            text = (ROOT / path).read_text()
            explained = (
                path in by_name
                or pattern.search(text)
                or 'glob("*.py")' in text
                or "lpcstudy_graph.json" in text
            )
            assert explained, f"{path} selected with no rule that explains it"
    assert sel.tiers["integration"] == [] or all(
        pattern.search((ROOT / p).read_text()) for p in sel.tiers["integration"]
    )


def test_rq5_module_selects_only_its_own_test(repo: Path) -> None:
    """Make sure that ``lpcstudy/rq5/<m>.py`` selects its own test only.

    Its test is ``tests/unit/test_rq5_<m>.py``. Reference: the mapping in
    the row for the shared RQ5 code (RQ5-01) of
    docs/agent/notes/rq5/plan-master.md, applied by hand to a synthetic file
    pair. A module without a test file selects nothing and warns. Exact
    equality.
    """
    write(repo, "tests/unit/test_rq5_store.py", "def test_a():\n    pass\n")
    sel = pick(repo, ["lpcstudy/rq5/store.py", "lpcstudy/rq5/nothing.py"])
    assert sel.tiers["unit"] == [UNIT + "test_rq5_store.py"]
    assert any("rq5/nothing.py has no test" in w for w in sel.warnings)
