"""Focused OpenFOAM field-file I/O independent of solver orchestration."""

from .field import (
    FoamField,
    FoamFieldMetadata,
    OpenFOAMDecodeError,
    read_field,
    read_field_metadata,
)

__all__ = [
    "FoamField",
    "FoamFieldMetadata",
    "OpenFOAMDecodeError",
    "read_field",
    "read_field_metadata",
]
