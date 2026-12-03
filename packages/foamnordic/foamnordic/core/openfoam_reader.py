"""Lazy OpenFOAM field metadata reading with native directive expansion."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from bindnordic.openfoam import FoamField, OpenFOAMDecodeError, read_field_metadata
from bindnordic.openfoam import read_field as read_openfoam_field

from ..execution.shell import quote_command, toolchain_shell
from .paths import PathInput, path_from

if TYPE_CHECKING:
    from ..openfoam import _Toolchain


_NATIVE_DIRECTIVE = re.compile(
    rb"#(?:include|includeIfPresent|calc|eval|codeStream)\b|\$\{?[A-Za-z_]"
)


@dataclass(frozen=True, slots=True)
class Field:
    """Metadata read from one initial OpenFOAM field."""

    name: str
    field_class: str
    dimensions: object
    internal_value: object
    boundary_names: tuple[str, ...]
    path: Path


def _expanded(path: Path, toolchain: _Toolchain) -> bytes:
    command = quote_command(("foamDictionary", path, "-expand"))
    result = subprocess.run(
        toolchain_shell(toolchain, command),
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        message = (result.stderr.strip() or result.stdout.strip()).decode(errors="replace")
        raise RuntimeError(f"foamDictionary failed to expand {path}: {message}")
    return result.stdout


def read_field(
    path: PathInput,
    toolchain: _Toolchain,
    *,
    raw: bytes | None = None,
    metadata_only: bool = False,
) -> Field | None:
    """Read one OpenFOAM field, expanding native directives when necessary."""

    field_path = path_from(path).resolve()
    if not field_path.is_file():
        raise FileNotFoundError(f"OpenFOAM dictionary was not found: {field_path}")
    raw = field_path.read_bytes() if raw is None else raw
    if _NATIVE_DIRECTIVE.search(raw):
        raw = _expanded(field_path, toolchain)
    try:
        reader = read_field_metadata if metadata_only else read_openfoam_field
        value = reader(field_path, raw=raw)
    except OpenFOAMDecodeError:
        return None
    return Field(
        name=value.name,
        field_class=value.field_class,
        dimensions=value.dimensions,
        internal_value=value.values if isinstance(value, FoamField) else None,
        boundary_names=value.boundaries,
        path=field_path,
    )


def read_case_fields(
    time_directory: PathInput, toolchain: _Toolchain, *, metadata_only: bool = False
) -> tuple[dict[str, Field], tuple[str, ...]]:
    """Discover valid fields in an OpenFOAM time directory."""

    directory = path_from(time_directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"OpenFOAM time directory was not found: {directory}")
    fields: dict[str, Field] = {}
    boundaries: list[str] = []
    for field_path in sorted(directory.iterdir()):
        if not field_path.is_file():
            continue
        with field_path.open("rb") as stream:
            if b"FoamFile" not in stream.read(65536):
                continue
            stream.seek(0)
            raw = stream.read()
        field = read_field(field_path, toolchain, raw=raw, metadata_only=metadata_only)
        if field is None:
            continue
        fields[field.name] = field
        for boundary in field.boundary_names:
            if boundary not in boundaries:
                boundaries.append(boundary)
    return fields, tuple(sorted(boundaries))
