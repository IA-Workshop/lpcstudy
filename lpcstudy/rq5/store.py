"""Write and read the records of each cell of the RQ5 experiments.

A *cell* is one run of the driver: a system at one noise level and library
size. *Oracle* values use the true state. *Deployable* values use only the
observations. A cell is in ``<root>/<DEV-n>/<system>/<cell>/``, in three
files:

* ``deployable.npz``: the values that a deployed forecaster can compute.
* ``oracle.npz``: the values from the noise-free truth. Only
  ``read_oracle`` reads it, so analysis code uses it only where the code
  names it.
* ``meta.json``: the commit, device, timings, digests and the count of
  non-finite values of each array.

Each file is written once. A second write raises. Two later stages write
more files beside them, also once:

* The analysis stage of the failure diagnosis test (T5b) writes its labels
  and predictions in ``t5b_predictions.npz`` (``write_predictions``). The
  driver does not compute them.
* The NGRC stage of the hybrid comparison test (T5a) writes its errors and
  record in ``ngrc_errors.npz`` and ``ngrc_meta.json`` (``write_ngrc``).
  NGRC is the next-generation reservoir computing forecaster.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

# File names of the records of a cell.
DEPLOYABLE_FILE = "deployable.npz"
ORACLE_FILE = "oracle.npz"
META_FILE = "meta.json"
PREDICTIONS_FILE = "t5b_predictions.npz"
NGRC_FILE = "ngrc_errors.npz"
NGRC_META_FILE = "ngrc_meta.json"
# Keys that the metadata of each cell must have.
REQUIRED_META = ("commit", "device", "timings", "digests")
# Key prefixes of oracle arrays. A deployable key must not start with one.
ORACLE_PREFIXES = ("oracle", "w_star", "a_star", "a4o", "profile_oracle")


def cell_directory(
    root: Path, seed_id: str, system: str, cell: str
) -> Path:
    """Return the directory of one cell.

    Parameters
    ----------
    root : Path
        Store root, such as ``runs/dev/rq5``.
    seed_id, system, cell : str
        Path components. A component must not be empty, ``.`` or ``..``,
        and must not contain a separator.

    Returns
    -------
    Path
        ``root/seed_id/system/cell``.

    Raises
    ------
    ValueError
        If a component is not a plain name.
    """
    for part in (seed_id, system, cell):
        if part in ("", ".", "..") or "/" in part or "\\" in part:
            raise ValueError(f"not a plain path component: {part!r}")
    return root / seed_id / system / cell


def _arrays(
    payload: Mapping[str, np.ndarray], label: str
) -> dict[str, np.ndarray]:
    """Return the arrays of ``payload``, with float arrays as float64.

    Integer, unsigned and boolean arrays stay as they are. ``label`` names
    the payload in the error message.

    Raises
    ------
    ValueError
        For an array of any other type, such as an object array.
    """
    out = {}
    for key, value in payload.items():
        array = np.asarray(value)
        if array.dtype.kind not in "fiub":
            raise ValueError(f"{label}[{key!r}] has dtype {array.dtype}")
        out[key] = array.astype(np.float64) if array.dtype.kind == "f" else array
    return out


def _nonfinite(arrays: Mapping[str, np.ndarray]) -> dict[str, int]:
    """Count the non-finite entries of each float array that has any."""
    counts = {
        key: int(np.count_nonzero(~np.isfinite(array)))
        for key, array in arrays.items()
        if array.dtype.kind == "f"
    }
    return {key: count for key, count in counts.items() if count}


def write_cell(
    directory: Path,
    deployable: Mapping[str, np.ndarray],
    oracle: Mapping[str, np.ndarray],
    meta: Mapping[str, object],
) -> None:
    """Write one cell, once.

    Parameters
    ----------
    directory : Path
        From ``cell_directory``.
    deployable : mapping
        Arrays that a deployed forecaster can compute. A key that starts
        with a prefix of ``ORACLE_PREFIXES`` is refused.
    oracle : mapping
        Arrays from the noise-free truth.
    meta : mapping
        Metadata with the keys of ``REQUIRED_META``. The function adds the
        non-finite counts of both array files under ``"nonfinite"``.

    Raises
    ------
    ValueError
        For an oracle key in ``deployable``, a missing metadata key, or an
        array that is not float, integer or boolean.
    FileExistsError
        If the cell already has one of the three files.
    """
    leaked = [k for k in deployable if k.startswith(ORACLE_PREFIXES)]
    if leaked:
        raise ValueError(f"oracle keys in deployable payload: {leaked}")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"meta lacks {missing}")
    safe_deployable = _arrays(deployable, "deployable")
    safe_oracle = _arrays(oracle, "oracle")
    directory.mkdir(parents=True, exist_ok=True)
    targets = [directory / n for n in (DEPLOYABLE_FILE, ORACLE_FILE, META_FILE)]
    if any(t.exists() for t in targets):
        raise FileExistsError(f"cell already written: {directory}")
    record = dict(meta)
    record["nonfinite"] = {
        "deployable": _nonfinite(safe_deployable),
        "oracle": _nonfinite(safe_oracle),
    }
    np.savez(targets[0], **safe_deployable)
    np.savez(targets[1], **safe_oracle)
    partial = targets[2].with_suffix(".tmp")
    partial.write_text(json.dumps(record, indent=2, sort_keys=True))
    os.replace(partial, targets[2])


def _load(path: Path) -> dict[str, np.ndarray]:
    """Load each array of an ``.npz`` file, with pickles not allowed."""
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def read_deployable(directory: Path) -> dict[str, np.ndarray]:
    """Read ``deployable.npz`` of a cell."""
    return _load(directory / DEPLOYABLE_FILE)


def read_oracle(directory: Path) -> dict[str, np.ndarray]:
    """Read ``oracle.npz`` of a cell.

    Call this function only where the code uses the oracle on purpose.
    """
    return _load(directory / ORACLE_FILE)


def read_meta(directory: Path) -> dict[str, object]:
    """Read ``meta.json`` of a cell."""
    return json.loads((directory / META_FILE).read_text())


def write_predictions(directory: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write the labels and predictions of the failure diagnosis test, once.

    Raises
    ------
    FileExistsError
        If the cell already has a predictions file.
    ValueError
        For an array that is not float, integer or boolean.
    """
    target = directory / PREDICTIONS_FILE
    if target.exists():
        raise FileExistsError(f"predictions already written: {directory}")
    safe = _arrays(arrays, "predictions")
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(target, **safe)


def read_predictions(directory: Path) -> dict[str, np.ndarray]:
    """Read the labels and predictions of the failure diagnosis test."""
    return _load(directory / PREDICTIONS_FILE)


def write_ngrc(
    directory: Path, errors: np.ndarray, record: Mapping[str, object]
) -> None:
    """Write the NGRC errors and the stage record of one cell, once.

    Parameters
    ----------
    directory : Path
        The cell directory.
    errors : np.ndarray
        Errors against the noise-free truth after the clip, ``(n, E, H)``:
        ``n`` states, ``E`` draws and ``H`` steps (sigma_x).
    record : mapping
        JSON-ready selection and count record.

    Raises
    ------
    FileExistsError
        If the cell already has NGRC errors.
    ValueError
        For non-finite errors or a non-floating array.
    """
    target = directory / NGRC_FILE
    if target.exists():
        raise FileExistsError(f"NGRC errors already written: {directory}")
    array = np.asarray(errors)
    if array.dtype.kind != "f" or not np.all(np.isfinite(array)):
        raise ValueError("NGRC errors must be finite floats")
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(target, errors_ngrc=array.astype(np.float64))
    (directory / NGRC_META_FILE).write_text(
        json.dumps(record, indent=2, sort_keys=True, default=float)
    )


def read_ngrc(directory: Path) -> dict[str, np.ndarray]:
    """Read the NGRC errors of one cell (key ``errors_ngrc``)."""
    return _load(directory / NGRC_FILE)
