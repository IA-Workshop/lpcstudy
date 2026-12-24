"""Define the RQ5 test specification, the ``run()`` protocol and manifests.

A *cell* is one run of the shared driver: a system at one noise level and
library size. A *manifest* lists every cell that the driver runs for one
seed. It is plain JSON, and the load checks it. A duplicate cell, a noise
level or size that is not positive, or an unknown schema string raises.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from lpcstudy.rq5.guard import resolve_seed

MANIFEST_SCHEMA = "lpcstudy.rq5-manifest/1"
"""Schema string of a manifest file."""


@dataclass(frozen=True)
class CellSpec:
    """Hold one cell of the driver: a system, a noise level and a size.

    Attributes
    ----------
    system : str
        System name.
    noise : float
        Noise level as a fraction of ``sigma_x``.
    size : int
        Library size ``n_lib`` (points).
    variant : str
        Name of a variation row. It is empty for the base cell.
    """

    system: str
    noise: float
    size: int
    variant: str = ""

    @property
    def label(self) -> str:
        """Return the directory name of the cell."""
        stem = f"rho{self.noise:g}_n{self.size}"
        return f"{stem}_{self.variant}" if self.variant else stem


@dataclass(frozen=True)
class Manifest:
    """Hold every cell that the driver runs for one seed.

    Attributes
    ----------
    seed_id : str
        Development seed id.
    cells : tuple[CellSpec, ...]
        The cells, without duplicates.
    """

    seed_id: str
    cells: tuple[CellSpec, ...]

    def __post_init__(self) -> None:
        """Make sure that the cells are unique and valid.

        Raises
        ------
        ValueError
            For a duplicate cell, an empty system name, a noise level that
            is not positive, or a size below 1.
        """
        keys = [(c.system, c.label) for c in self.cells]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate cell in manifest")
        for cell in self.cells:
            if not cell.system or not cell.noise > 0 or cell.size < 1:
                raise ValueError(f"invalid cell {cell}")


def manifest_to_dict(manifest: Manifest) -> dict[str, object]:
    """Return the manifest as a dictionary that JSON can encode."""
    return {
        "schema": MANIFEST_SCHEMA,
        "seed_id": manifest.seed_id,
        "cells": [
            {
                "system": c.system,
                "noise": c.noise,
                "size": c.size,
                "variant": c.variant,
            }
            for c in manifest.cells
        ],
    }


def manifest_from_dict(record: Mapping[str, object]) -> Manifest:
    """Check and build a manifest from its JSON form.

    Raises
    ------
    ValueError
        For a wrong schema string, a missing key, or a cell that is not
        valid.
    """
    if record.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported manifest schema {record.get('schema')!r}")
    try:
        cells = tuple(
            CellSpec(
                system=str(c["system"]),
                noise=float(c["noise"]),
                size=int(c["size"]),
                variant=str(c.get("variant", "")),
            )
            for c in record["cells"]  # type: ignore[attr-defined]
        )
        return Manifest(str(record["seed_id"]), cells)
    except KeyError as err:
        raise ValueError(f"manifest lacks key {err}") from err


@dataclass(frozen=True)
class RQ5Spec:
    """Hold one RQ5 test: its name, stages and systems.

    Attributes
    ----------
    name : str
        Short name, such as ``"t5a"``.
    stages : tuple[str, ...]
        Stage names that ``run`` accepts.
    systems : tuple[str, ...]
        Systems of the test.
    """

    name: str
    stages: tuple[str, ...]
    systems: tuple[str, ...]

    def check(
        self, seed_id: str, stage: str, arguments: Iterable[str] = ()
    ) -> int:
        """Return the master seed after a check of the stage and the seed.

        ``guard.resolve_seed`` checks the seed and ``arguments``, the raw
        command-line arguments.

        Raises
        ------
        ValueError
            If ``stage`` is not one of ``stages``.
        RQ5Refusal
            If ``guard.resolve_seed`` refuses the seed or an argument.
        """
        if stage not in self.stages:
            raise ValueError(f"unknown stage {stage!r} for {self.name}")
        return resolve_seed(seed_id, arguments)


class RQ5Run(Protocol):
    """Define the ``run()`` protocol of each RQ5 test module."""

    def __call__(
        self, spec: RQ5Spec, seed_id: str, stage: str, out_dir: Path
    ) -> Mapping[str, object]:
        """Run one stage on one seed and return its summary record."""
        ...
