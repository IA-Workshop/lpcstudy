"""The RQ5 experiment spec, the ``run()`` protocol and the manifest schema.

A manifest lists every cell the shared driver runs for one seed (AM-3, AM-39).
It is plain JSON, validated on load: a duplicate cell, a non-positive noise or
size, or an unsupported schema string raises.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from lpcstudy.rq5.guard import resolve_seed

MANIFEST_SCHEMA = "lpcstudy.rq5-manifest/1"


@dataclass(frozen=True)
class CellSpec:
    """One cell of the driver: a system at one noise level and library size.

    Attributes
    ----------
    system : str
        System name.
    noise : float
        Noise level as a fraction of ``sigma_x``.
    size : int
        Library size ``n_lib``.
    variant : str
        Name of a variation row; empty for the base cell.
    """

    system: str
    noise: float
    size: int
    variant: str = ""

    @property
    def label(self) -> str:
        """Return the cell's directory name."""
        stem = f"rho{self.noise:g}_n{self.size}"
        return f"{stem}_{self.variant}" if self.variant else stem


@dataclass(frozen=True)
class Manifest:
    """Every cell the driver runs for one seed.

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
        keys = [(c.system, c.label) for c in self.cells]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate cell in manifest")
        for cell in self.cells:
            if not cell.system or not cell.noise > 0 or cell.size < 1:
                raise ValueError(f"invalid cell {cell}")


def manifest_to_dict(manifest: Manifest) -> dict[str, object]:
    """Return the JSON-ready form of a manifest."""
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
    """Validate and build a manifest from its JSON form.

    Raises
    ------
    ValueError
        For a wrong schema string, a missing key, or an invalid cell.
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
    """One RQ5 test: its name, stages, systems and seed roles.

    Attributes
    ----------
    name : str
        Short name, such as ``"t5a"``.
    stages : tuple[str, ...]
        Stage names accepted by ``run``.
    systems : tuple[str, ...]
        Systems the test covers.
    """

    name: str
    stages: tuple[str, ...]
    systems: tuple[str, ...]

    def check(
        self, seed_id: str, stage: str, arguments: Iterable[str] = ()
    ) -> int:
        """Return the master seed after the guard and a stage check.

        ``arguments`` are the raw command-line arguments screened by the guard.

        Raises
        ------
        ValueError
            If ``stage`` is not one of ``stages``.
        """
        if stage not in self.stages:
            raise ValueError(f"unknown stage {stage!r} for {self.name}")
        return resolve_seed(seed_id, arguments)


class RQ5Run(Protocol):
    """The ``run()`` protocol every RQ5 test module implements."""

    def __call__(
        self, spec: RQ5Spec, seed_id: str, stage: str, out_dir: Path
    ) -> Mapping[str, object]:
        """Run one stage on one seed and return its summary record."""
        ...
