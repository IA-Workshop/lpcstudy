"""Golden tests of the leaf rules of four tools.

Four tools change a results tree into *leaves* (one value at the end of a
path of keys) and compare leaves by an *identity* (type, and value or float
bytes). The tools are ``tools/leafdiff.py``, ``tools/compare_pilot.py``,
``tools/compare_runs.py`` and ``tools/lm_doubling.py``. Their rules differ
for empty containers, for the ``provenance`` and ``seconds`` keys, for the
path form, and for the identity of float subclasses, int subclasses and
containers. Each test pins one rule on a small tree built by hand. The
expected values are typed by hand from the rule, not taken from a tool
output. The tolerance is zero: each comparison is exact.
"""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[2]


def load_tool(name: str):
    """Return the module of ``tools/<name>.py``, loaded by its path.

    A module that an earlier test file loaded under the same name is used
    again, because ``compare_runs`` also reuses ``compare_pilot``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "tools" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ld = load_tool("leafdiff")
cp = load_tool("compare_pilot")
cr = load_tool("compare_runs")
lm = load_tool("lm_doubling")

# A tree with each case: top-level provenance and seconds, a nested
# seconds, a key with "/", empty containers at depth 1 and 2, and a nested
# key named provenance (not excluded, because it is not at the top).
TREE = {
    "provenance": {"commit": "a"},
    "seconds": 1.0,
    "a/b": {"seconds": 2, "x": 1.5},
    "empty_d": {},
    "empty_l": [],
    "l": [1, [], {}],
    "n": {"provenance": 3},
}


def bytes_of(x: float) -> bytes:
    """Return the 8 little-endian IEEE-754 bytes of ``x``."""
    return struct.pack("<d", x)


class SubFloat(float):
    """A float subclass, as numpy.float64 is."""


class SubInt(int):
    """An int subclass that is not bool."""


class SubStr(str):
    """A str subclass."""


# tools/leafdiff.py
def test_leafdiff_flatten_rule() -> None:
    """Paths are text joined by "/". Each list gives "#len". An empty
    nested dict gives "<empty>" = "<empty dict>". Top-level provenance and
    each seconds are skipped. The order is the walk order.
    """
    out = ld.flatten(TREE)
    assert list(out.items()) == [
        ("a%2Fb/x", 1.5),
        ("empty_d/<empty>", "<empty dict>"),
        ("empty_l/#len", 0),
        ("l/#len", 3),
        ("l/[0]", 1),
        ("l/[1]/#len", 0),
        ("l/[2]/<empty>", "<empty dict>"),
        ("n/provenance", 3),
    ]


def test_leafdiff_flatten_roots_and_keys() -> None:
    """An empty root dict has no leaf. A root list gives "#len". A root
    scalar is the leaf "". A non-string key becomes its text. A dict that
    holds only seconds gives no leaf.
    """
    assert ld.flatten({}) == {}
    assert ld.flatten([]) == {"#len": 0}
    assert ld.flatten(5) == {"": 5}
    assert ld.flatten({1: "x"}) == {"1": "x"}
    assert ld.flatten({"k": {"seconds": {}}}) == {}
    assert list(ld.flatten([{"provenance": 1}]).items()) == [
        ("#len", 1),
        ("[0]/provenance", 1),
    ]


def test_leafdiff_leaf_key_rule() -> None:
    """A float (subclass too) is its bytes; other values are (type, value)."""
    assert ld.leaf_key(0.0) == ("float", bytes_of(0.0))
    assert ld.leaf_key(0.0) != ld.leaf_key(-0.0)
    assert ld.leaf_key(math.nan) == ld.leaf_key(math.nan)
    assert ld.leaf_key(1) == ("int", 1) != ld.leaf_key(1.0)
    assert ld.leaf_key(True) == ("bool", True)
    assert ld.leaf_key(None) == ("NoneType", None)
    assert ld.leaf_key("s") == ("str", "s")
    assert ld.leaf_key(SubFloat(1.5)) == ("float", bytes_of(1.5))
    key = ld.leaf_key(SubInt(2))
    assert key == ("SubInt", 2) and type(key[1]) is SubInt
    assert ld.leaf_key([]) == ("list", [])


# tools/compare_pilot.py
def test_compare_pilot_flatten_rule() -> None:
    """Paths are tuples of text. An empty list is "[]" = the list, and an
    empty nested dict is "<empty>" = the dict. Nothing is excluded.
    """
    out = cp.flatten(TREE)
    assert list(out.items()) == [
        (("provenance", "commit"), "a"),
        (("seconds",), 1.0),
        (("a%2Fb", "seconds"), 2),
        (("a%2Fb", "x"), 1.5),
        (("empty_d", "<empty>"), {}),
        (("empty_l", "[]"), []),
        (("l", "[0]"), 1),
        (("l", "[1]", "[]"), []),
        (("l", "[2]", "<empty>"), {}),
        (("n", "provenance"), 3),
    ]
    assert out[("empty_d", "<empty>")] is TREE["empty_d"]
    assert out[("empty_l", "[]")] is TREE["empty_l"]


def test_compare_pilot_flatten_roots() -> None:
    """An empty root dict has no leaf, an empty root list has the leaf "[]",
    and a root scalar has the path ().
    """
    assert cp.flatten({}) == {}
    assert cp.flatten([]) == {("[]",): []}
    assert cp.flatten(5) == {(): 5}
    assert cp.flatten({1: "x"}) == {("1",): "x"}


# tools/compare_runs.py
def test_compare_runs_flatten_rule() -> None:
    """The compare_pilot leaves, less those under a top-level provenance
    and those with a seconds key on the path.
    """
    assert list(cr.flatten(TREE).items()) == [
        (("a%2Fb", "x"), 1.5),
        (("empty_d", "<empty>"), {}),
        (("empty_l", "[]"), []),
        (("l", "[0]"), 1),
        (("l", "[1]", "[]"), []),
        (("l", "[2]", "<empty>"), {}),
        (("n", "provenance"), 3),
    ]
    assert cr.flatten({}) == {}
    assert cr.flatten([]) == {("[]",): []}
    assert cr.excluded_counts(TREE) == {"provenance": 1, "timing": 2}


def test_compare_runs_leaf_key_rule() -> None:
    """As leafdiff, but only an exact float is its bytes."""
    assert cr.leaf_key(0.0) == ("float", bytes_of(0.0))
    assert cr.leaf_key(0.0) != cr.leaf_key(-0.0)
    assert cr.leaf_key(math.nan) == cr.leaf_key(math.nan)
    assert cr.leaf_key(1) == ("int", 1) != cr.leaf_key(1.0)
    assert cr.leaf_key(True) == ("bool", True)
    assert cr.leaf_key(None) == ("NoneType", None)
    key = cr.leaf_key(SubFloat(1.5))
    assert key == ("SubFloat", 1.5) and type(key[1]) is SubFloat
    assert cr.leaf_key(SubInt(2)) == ("SubInt", 2)
    assert cr.leaf_key([]) == ("list", [])


# tools/lm_doubling.py
def test_lm_doubling_flatten_rule() -> None:
    """Paths are tuples of the raw keys and int indices. An empty container
    is a leaf at its own path. Nothing is excluded by flatten.
    """
    assert list(lm.flatten(TREE).items()) == [
        (("provenance", "commit"), "a"),
        (("seconds",), 1.0),
        (("a/b", "seconds"), 2),
        (("a/b", "x"), 1.5),
        (("empty_d",), {}),
        (("empty_l",), []),
        (("l", 0), 1),
        (("l", 1), []),
        (("l", 2), {}),
        (("n", "provenance"), 3),
    ]


def test_lm_doubling_flatten_roots_and_containers() -> None:
    """An empty root is a leaf at (). A tuple and any Mapping are walked.
    A key keeps its type.
    """
    assert lm.flatten({}) == {(): {}}
    assert lm.flatten([]) == {(): []}
    assert lm.flatten(5) == {(): 5}
    assert lm.flatten((7, (8,))) == {(0,): 7, (1, 0): 8}
    assert lm.flatten(MappingProxyType({"k": 1})) == {("k",): 1}
    assert lm.flatten({1: "x"}) == {(1,): "x"}
    assert lm.flatten({"t": ()}) == {("t",): ()}


def test_lm_doubling_excluded_rule() -> None:
    """A path is excluded if it starts with provenance or holds seconds."""
    assert lm.excluded(()) is False
    assert lm.excluded(("provenance",)) is True
    assert lm.excluded(("provenance", "commit")) is True
    assert lm.excluded(("a", 0, "seconds")) is True
    assert lm.excluded(("n", "provenance")) is False
    assert lm.excluded(("a", 0)) is False


def test_lm_doubling_leaf_key_rule() -> None:
    """A float (subclass too) is its bytes; an int subclass is "int"; a
    value of another type is (type, repr), so that it is hashable.
    """
    assert lm.leaf_key(0.0) == ("float", bytes_of(0.0))
    assert lm.leaf_key(0.0) != lm.leaf_key(-0.0)
    assert lm.leaf_key(math.nan) == lm.leaf_key(math.nan)
    assert lm.leaf_key(1) == ("int", 1) != lm.leaf_key(1.0)
    assert lm.leaf_key(True) == ("bool", True)
    assert lm.leaf_key(None) == ("NoneType", None)
    key = lm.leaf_key(SubStr("s"))
    assert key == ("SubStr", "s") and type(key[1]) is SubStr
    assert lm.leaf_key(SubFloat(1.5)) == ("float", bytes_of(1.5))
    key = lm.leaf_key(SubInt(2))
    assert key == ("int", 2) and type(key[1]) is SubInt
    assert lm.leaf_key([]) == ("list", "[]")
    assert lm.leaf_key({}) == ("dict", "{}")
    assert lm.leaf_key((1,)) == ("tuple", "(1,)")
    hash(lm.leaf_key([1]))


def test_lm_doubling_differing_leaves() -> None:
    """Differences ignore provenance and seconds, and see an empty dict."""
    a = {"provenance": 1, "x": {"seconds": 1, "y": 0.0}, "e": {}}
    b = {"provenance": 2, "x": {"seconds": 9, "y": -0.0}}
    assert lm.differing_leaves(a, b) == [("e",), ("x", "y")]
