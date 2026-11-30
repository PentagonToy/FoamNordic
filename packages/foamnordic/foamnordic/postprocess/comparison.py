"""Baseline-to-model OpenFOAM field comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ._field import MESH_FILES, digest, mesh_file, read_case_field
from .case import Case, field_names, reduced_values


def _require_same_file(reference: Path, candidate: Path, description: str) -> None:
    if not reference.is_file() or not candidate.is_file():
        raise ValueError(f"strict mesh comparison requires {description}")
    if digest(reference) != digest(candidate):
        raise ValueError(f"strict mesh comparison found different {description}")


def _strict_mesh(
    reference: tuple[Path, ...],
    candidate: tuple[Path, ...],
    reference_time: float,
    candidate_time: float,
    *,
    decomposed: bool,
) -> None:
    if len(reference) != len(candidate):
        raise ValueError("decomposed cases use different processor counts")
    mesh_names = (*MESH_FILES, "cellProcAddressing") if decomposed else MESH_FILES
    for reference_dir, candidate_dir in zip(reference, candidate, strict=True):
        description = f"{reference_dir.name}/polyMesh" if decomposed else "polyMesh"
        for name in mesh_names:
            _require_same_file(
                mesh_file(reference_dir, reference_time, name),
                mesh_file(candidate_dir, candidate_time, name),
                f"{description}/{name}",
            )


def _display(rows: list[list[str]], physical_time: float) -> None:
    import hedgehogs as hdg

    table = hdg.Table(
        title=f"OpenFOAM Case Comparison (t={physical_time:g})",
        columns=["Field", "MAE", "RMSE", "Max Abs", "Relative L2"],
        mode="static",
    )
    for row in rows:
        table.add_row(row)
    table.show()


def compare(
    reference: Any,
    candidate: Any,
    *,
    fields: str | tuple[str, ...] | list[str],
    time_idx: int | None = None,
    physical_time: float | None = None,
    mesh: str = "strict",
    verbose: bool = False,
) -> dict[str, dict[str, float]]:
    """Compare matching stored fields from a baseline and model result.

    ``reference`` and ``candidate`` accept paths, OpenFOAM case declarations,
    completed Results, or existing :class:`Case` readers. ``time_idx`` and
    ``physical_time`` are mutually exclusive. ``mesh='strict'`` verifies mesh
    identity for the selected field files; ``mesh='shape'`` explicitly checks
    field shapes only. ``verbose=True`` adds a Hedgehogs table.
    """

    if mesh not in {"strict", "shape"}:
        raise ValueError("mesh must be 'strict' or 'shape'")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean")
    reference_case = reference if isinstance(reference, Case) else Case(reference)
    candidate_case = candidate if isinstance(candidate, Case) else Case(candidate)
    reference_snapshot = reference_case._snapshot(
        time_idx=time_idx, physical_time=physical_time
    )
    candidate_snapshot = candidate_case._snapshot(
        time_idx=time_idx, physical_time=physical_time
    )
    reference_time = reference_snapshot.physical_time
    candidate_time = candidate_snapshot.physical_time
    if not np.isclose(reference_time, candidate_time, rtol=1.0e-12, atol=1.0e-14):
        raise ValueError(
            f"reference and candidate physical times differ: "
            f"{reference_time:g} != {candidate_time:g}"
        )
    result: dict[str, dict[str, float]] = {}
    rows: list[list[str]] = []
    compared_meshes: set[tuple[tuple[Path, ...], tuple[Path, ...]]] = set()
    for name in field_names(fields):
        reference_paths = reference_snapshot.field_paths(name)
        candidate_paths = candidate_snapshot.field_paths(name)
        if mesh == "strict":
            reference_direct = reference_paths[0].parent == reference_snapshot.reconstructed
            candidate_direct = candidate_paths[0].parent == candidate_snapshot.reconstructed
            if reference_direct != candidate_direct:
                raise ValueError("cannot strictly compare reconstructed and decomposed fields")
            mesh_pair = (
                tuple(path.parent.parent for path in reference_paths),
                tuple(path.parent.parent for path in candidate_paths),
            )
            if mesh_pair not in compared_meshes:
                _strict_mesh(
                    *mesh_pair,
                    reference_time,
                    candidate_time,
                    decomposed=not reference_direct,
                )
                compared_meshes.add(mesh_pair)

        reference_values = np.asarray(read_case_field(reference_paths), dtype=np.float64)
        candidate_values = np.asarray(read_case_field(candidate_paths), dtype=np.float64)
        if reference_values.shape != candidate_values.shape:
            raise ValueError(
                f"field {name!r} shapes differ: "
                f"{reference_values.shape} != {candidate_values.shape}"
            )
        difference = candidate_values - reference_values
        errors = reduced_values(difference)
        reference_norm = float(np.linalg.norm(reference_values.reshape(-1)))
        difference_norm = float(np.linalg.norm(difference.reshape(-1)))
        metrics = {
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "max_abs": float(np.max(np.abs(errors))),
            "relative_l2": (
                difference_norm / reference_norm
                if reference_norm
                else (0.0 if difference_norm == 0.0 else float("inf"))
            ),
        }
        result[name] = metrics
        if verbose:
            rows.append([name, *(f"{value:.6e}" for value in metrics.values())])

    if verbose:
        _display(rows, reference_time)

    return result
