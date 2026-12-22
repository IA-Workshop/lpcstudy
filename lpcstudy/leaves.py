"""Change a JSON results tree into leaves, and give the identity of a leaf.

A *leaf* is one value at the end of a path of keys. Four tools compare two
trees leaf by leaf: ``tools/leafdiff.py``, ``tools/compare_pilot.py``,
``tools/compare_runs.py`` and ``tools/lm_doubling.py``. Their rules differ
for empty containers and for the form of a path. A ``Shape`` holds one set
of rules, and ``LEAFDIFF``, ``MARKED`` and ``RAW`` are the three sets in
use. ``leaf_key`` gives the identity that a comparison uses: the type, and
the value or the 8 IEEE-754 bytes of a float.

The module uses the standard library only, because ``tools/leafdiff.py``
and the comparison tools run with ``python3 -I`` and no study dependencies.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

Path = tuple


@dataclass(frozen=True, slots=True)
class Shape:
    """The rules that change a tree into leaves.

    Attributes
    ----------
    text_segments : bool
        True: a key becomes ``str(key)`` with each ``/`` written ``%2F``,
        item ``i`` of a list becomes ``"[i]"``, and only ``dict`` and
        ``list`` are containers. False: keys and ``int`` indices stay as
        they are, and each ``Mapping``, ``list`` and ``tuple`` is a
        container.
    list_length : bool
        True: each list gives the leaf ``(*path, "#len")``, its length.
    empty_list : tuple or None
        Path suffix of the leaf of an empty list, with the list as value.
        None: an empty list gives no leaf.
    empty_dict : tuple or None
        Path suffix of the leaf of an empty dict. None: no leaf.
    empty_dict_text : str or None
        Value of the leaf of an empty dict. None: the dict itself.
    empty_root_dict : bool
        True: an empty dict at the root also gives a leaf.
    """

    text_segments: bool
    list_length: bool
    empty_list: tuple | None
    empty_dict: tuple | None
    empty_dict_text: str | None
    empty_root_dict: bool


# tools/leafdiff.py: each list has a length leaf.
LEAFDIFF = Shape(True, True, None, ("<empty>",), "<empty dict>", False)
# tools/compare_pilot.py and compare_runs.py: marker leaves for empties.
MARKED = Shape(True, False, ("[]",), ("<empty>",), None, False)
# tools/lm_doubling.py: raw keys, and an empty container is a leaf.
RAW = Shape(False, False, (), (), None, True)


def is_result(path: Path) -> bool:
    """Return False for a leaf of host data, else True.

    The top-level ``provenance`` block (host and commit) and each path with
    a key ``seconds`` (wall-clock time) change from run to run and are not
    results.
    """
    return not (bool(path) and (path[0] == "provenance" or "seconds" in path))


def flatten(
    tree: object,
    *,
    shape: Shape = LEAFDIFF,
    keep: Callable[[Path], bool] | None = None,
) -> dict[Path, object]:
    """Change a JSON tree into a flat ``{path: leaf}`` dictionary.

    Parameters
    ----------
    tree : object
        A parsed JSON value, or a nested dict and list.
    shape : Shape
        The rules for paths and empty containers.
    keep : callable or None
        A test of a leaf path. A leaf whose path fails it is left out.
        None keeps all leaves.

    Returns
    -------
    dict of tuple to object
        Each leaf path, mapped to its leaf value, in walk order. If two
        paths are equal, the position of the first and the value of the
        last are kept.
    """
    out = dict(_leaves(tree, (), shape))
    if keep is None:
        return out
    return {path: value for path, value in out.items() if keep(path)}


def _leaves(node: object, path: Path, shape: Shape) -> Iterator[tuple]:
    """Yield the ``(path, value)`` pairs of ``node`` in walk order."""
    if _is_mapping(node, shape):
        yield from _mapping_leaves(node, path, shape)
    elif _is_sequence(node, shape):
        yield from _sequence_leaves(node, path, shape)
    else:
        yield path, node


def _is_mapping(node: object, shape: Shape) -> bool:
    """Return True if ``node`` is a mapping that ``shape`` walks into."""
    if shape.text_segments:
        return isinstance(node, dict)
    return isinstance(node, Mapping)


def _is_sequence(node: object, shape: Shape) -> bool:
    """Return True if ``node`` is a sequence that ``shape`` walks into."""
    if shape.text_segments:
        return isinstance(node, list)
    return isinstance(node, (list, tuple))


def _mapping_leaves(node: Mapping, path: Path, shape: Shape) -> Iterator:
    """Yield the leaves of a mapping, or the leaf of an empty one."""
    for key, child in node.items():
        segment = str(key).replace("/", "%2F") if shape.text_segments else key
        yield from _leaves(child, (*path, segment), shape)
    if node or shape.empty_dict is None:
        return
    if path or shape.empty_root_dict:
        text = shape.empty_dict_text
        yield (*path, *shape.empty_dict), node if text is None else text


def _sequence_leaves(node: list, path: Path, shape: Shape) -> Iterator:
    """Yield the leaves of a list, its length leaf, or its empty leaf."""
    if shape.list_length:
        yield (*path, "#len"), len(node)
    if not node and shape.empty_list is not None:
        yield (*path, *shape.empty_list), node
    for i, child in enumerate(node):
        segment = f"[{i}]" if shape.text_segments else i
        yield from _leaves(child, (*path, segment), shape)


def leaf_key(
    value: object, *, exact_float: bool = False, hashable: bool = False
) -> tuple:
    """Return the identity of a leaf: its type, and its value or bytes.

    The identity of a float is its 8 IEEE-754 bytes. Thus ``0.0`` and
    ``-0.0`` differ, a NaN equals a NaN with the same bytes, and ``1``
    differs from ``1.0``.

    Parameters
    ----------
    value : object
        A leaf value.
    exact_float : bool
        True: only a value of type ``float`` gets the bytes identity, and a
        float subclass is ``(type name, value)``. False: a float subclass
        also gets the bytes identity.
    hashable : bool
        True: an ``int`` subclass other than ``bool`` has the type name
        ``"int"``, and a value that is not bool, None, str, int or float is
        ``(type name, repr(value))``, so that the identity is hashable.

    Returns
    -------
    tuple
        The identity of ``value``.
    """
    if isinstance(value, float) and (not exact_float or type(value) is float):
        return ("float", struct.pack("<d", value))
    if not hashable or isinstance(value, (bool, str)) or value is None:
        return (type(value).__name__, value)
    if isinstance(value, int):
        return ("int", value)
    return (type(value).__name__, repr(value))
