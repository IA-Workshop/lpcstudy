"""Test ``lpcstudy/rq5/store.py``, the store of RQ5 cells.

Reference: NumPy and ``json`` read the files back directly in the test, and
the expected counts are written by hand. Tolerance: none (the round trip
is bitwise, and the counts are exact integers). The oracle file must be
separate, so ``read_deployable`` must not expose an oracle key, and a
payload with an oracle-named key is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lpcstudy.rq5 import store

META = {"commit": "abc", "device": "cpu", "timings": {"fit": 1.5}, "digests": {}}


def test_round_trip_is_bitwise_and_files_are_separate(tmp_path: Path) -> None:
    """Make sure that written arrays read back equal.

    The oracle file holds only oracle keys.
    """
    rng = np.random.default_rng(7)
    errors = rng.standard_normal((5, 2, 3))
    w_star = rng.random(5)
    cell = store.cell_directory(tmp_path, "DEV-1", "lorenz63", "rho0.01_n10000")
    store.write_cell(cell, {"errors": errors}, {"w_star": w_star}, META)
    assert sorted(p.name for p in cell.iterdir()) == [
        "deployable.npz",
        "meta.json",
        "oracle.npz",
    ]
    deployable = store.read_deployable(cell)
    assert list(deployable) == ["errors"]
    assert np.array_equal(deployable["errors"], errors)
    assert np.array_equal(store.read_oracle(cell)["w_star"], w_star)
    assert json.loads((cell / "meta.json").read_text())["commit"] == "abc"


def test_nonfinite_values_are_counted_in_meta(tmp_path: Path) -> None:
    """One NaN and one infinity in an array are reported as 2 for that key."""
    cell = tmp_path / "c"
    errors = np.array([1.0, np.nan, np.inf, 2.0])
    store.write_cell(cell, {"errors": errors}, {}, META)
    assert store.read_meta(cell)["nonfinite"] == {
        "deployable": {"errors": 2},
        "oracle": {},
    }


def test_oracle_key_in_deployable_is_refused(tmp_path: Path) -> None:
    """Make sure that an oracle-named key in a deployable payload raises.

    Nothing is written.
    """
    with pytest.raises(ValueError, match="oracle"):
        store.write_cell(tmp_path / "c", {"w_star_x": np.zeros(2)}, {}, META)
    assert not (tmp_path / "c").exists()


def test_missing_meta_and_object_arrays_are_refused(tmp_path: Path) -> None:
    """Meta without a required key, or a string array, raises."""
    with pytest.raises(ValueError, match="meta lacks"):
        store.write_cell(tmp_path / "a", {}, {}, {"commit": "x"})
    with pytest.raises(ValueError, match="dtype"):
        store.write_cell(tmp_path / "b", {"k": np.array(["a"])}, {}, META)


def test_a_cell_is_written_once(tmp_path: Path) -> None:
    """A second write to the same cell raises and leaves the first intact."""
    cell = tmp_path / "c"
    store.write_cell(cell, {"a": np.ones(2)}, {}, META)
    with pytest.raises(FileExistsError):
        store.write_cell(cell, {"a": np.zeros(2)}, {}, META)
    assert np.array_equal(store.read_deployable(cell)["a"], np.ones(2))


@pytest.mark.parametrize("part", ["", ".", "..", "a/b", "a\\b"])
def test_path_components_must_be_plain(tmp_path: Path, part: str) -> None:
    """Empty, dot or separator-bearing components are refused."""
    with pytest.raises(ValueError):
        store.cell_directory(tmp_path, "DEV-1", part, "c")
