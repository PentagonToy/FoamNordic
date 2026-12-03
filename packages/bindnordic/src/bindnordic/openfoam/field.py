"""Decode stored OpenFOAM volume fields and their metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class OpenFOAMDecodeError(ValueError):
    """Raised when a field does not use the supported OpenFOAM representation."""


@dataclass(frozen=True, slots=True)
class FoamFieldMetadata:
    path: Path
    name: str
    field_class: str
    dimensions: str | None
    boundaries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FoamField:
    path: Path
    name: str
    field_class: str
    dimensions: str | None
    values: np.ndarray
    uniform: bool
    boundaries: tuple[str, ...]


_COMMENTS = re.compile(rb"/\*.*?\*/|//[^\n]*", re.DOTALL)
_HEADER_TOKEN = re.compile(
    _COMMENTS.pattern + rb'|"[^"]*"|(?P<header>\bFoamFile\s*\{)|[{}]',
    re.DOTALL,
)
_COMPONENTS = {b"scalar": 1, b"vector": 3, b"symmTensor": 6, b"tensor": 9}
_LIST = rb"nonuniform\s+List<(?P<kind>scalar|vector|symmTensor|tensor)>\s+(?P<count>\d+)\s*\("
_INTERNAL_LIST = re.compile(rb"\binternalField\s+" + _LIST)
_BINARY_TOKEN = re.compile(
    _COMMENTS.pattern + rb"|\b(?P<internal>internalField\s+)?" + _LIST,
    re.DOTALL,
)
_BINARY_TERMINATOR = re.compile(rb"\s*\)\s*;")
_ASCII_TERMINATOR = re.compile(rb"\)\s*;")


def _field_header(payload: bytes) -> bytes:
    tokens = _HEADER_TOKEN.finditer(payload)
    for token in tokens:
        if token["header"] is not None:
            start = token.end()
            break
    else:
        raise OpenFOAMDecodeError("field is missing its FoamFile dictionary")

    depth = 1
    for token in tokens:
        if token[0] == b"{" or token["header"] is not None:
            depth += 1
        elif token[0] == b"}":
            depth -= 1
            if depth == 0:
                return _COMMENTS.sub(b" ", payload[start : token.start()])
    raise OpenFOAMDecodeError("unterminated FoamFile dictionary")


def _block(payload: bytes, name: bytes) -> bytes | None:
    match = re.search(rb"\b" + re.escape(name) + rb"\s*\{", payload)
    if match is None:
        return None
    start = match.end()
    depth = 1
    for index in range(start, len(payload)):
        if payload[index] == ord("{"):
            depth += 1
        elif payload[index] == ord("}"):
            depth -= 1
            if depth == 0:
                return payload[start:index]
    raise OpenFOAMDecodeError(f"unterminated {name.decode()} dictionary")


def _entry(block: bytes, name: bytes) -> str | None:
    match = re.search(
        rb"\b" + re.escape(name) + rb'\s+(?:"([^"]*)"|([^;]+));', block
    )
    if match is None:
        return None
    value = match.group(1) if match.group(1) is not None else match.group(2)
    return value.decode().strip()


def _boundary_names(payload: bytes) -> tuple[str, ...]:
    value = _block(payload, b"boundaryField")
    if value is None:
        return ()
    names = []
    depth = 0
    token = bytearray()
    index = 0
    while index < len(value):
        char = value[index]
        if char == ord("{"):
            if depth == 0:
                name = token.decode().strip().split()
                if name:
                    names.append(name[-1])
            depth += 1
            token.clear()
        elif char == ord("}"):
            depth -= 1
            token.clear()
        elif depth == 0:
            token.append(char)
        index += 1
    return tuple(names)


def _uniform_value(payload: bytes) -> np.ndarray | None:
    match = re.search(rb"\binternalField\s+uniform\s+([^;]+);", payload, re.DOTALL)
    if match is None:
        return None
    values = np.fromstring(match.group(1).replace(b"(", b" ").replace(b")", b" "), sep=" ")
    if values.size not in {1, 3, 6, 9}:
        raise OpenFOAMDecodeError("uniform internalField has an invalid component count")
    return values


def _binary_dtypes(arch: str | None) -> tuple[np.dtype, ...]:
    if arch is None:
        return (np.dtype("<f8"), np.dtype("<f4"))
    byte_order = "<" if arch.startswith("LSB;") else ">" if arch.startswith("MSB;") else "="
    match = re.search(r"(?:^|;)scalar=(32|64)(?:;|$)", arch)
    if match is None:
        return (np.dtype(f"{byte_order}f8"), np.dtype(f"{byte_order}f4"))
    return (np.dtype(f"{byte_order}f{int(match.group(1)) // 8}"),)


def _binary_region(
    payload: bytes,
    start: int,
    count: int,
    components: int,
    arch: str | None,
) -> tuple[int, int, np.dtype]:
    starts = (start, start + 1) if payload[start : start + 1] == b"\n" else (start,)
    if payload[start : start + 2] == b"\r\n":
        starts = (start, start + 2)
    expected = []
    for dtype in _binary_dtypes(arch):
        size = count * components * dtype.itemsize
        expected.append(size)
        for data_start in starts:
            data_end = data_start + size
            if _BINARY_TERMINATOR.match(payload, data_end) is not None:
                return data_start, data_end, dtype
    values = " or ".join(str(size) for size in expected)
    raise OpenFOAMDecodeError(
        f"binary field byte count is invalid: expected {values} bytes before its terminator"
    )


def _binary_structure(
    payload: bytes, arch: str | None, *, decode_values: bool
) -> tuple[bytes, np.ndarray | None]:
    """Extract the internal list while skipping binary lists and comments."""

    sections = []
    offset = 0
    values = None
    while (match := _BINARY_TOKEN.search(payload, offset)) is not None:
        kind = match["kind"]
        if kind is None:
            sections.append(payload[offset : match.start()])
            offset = match.end()
            continue

        count = int(match["count"])
        components = _COMPONENTS[kind]
        data_start, data_end, dtype = _binary_region(
            payload, match.end(), count, components, arch
        )
        sections.append(payload[offset:data_start])
        offset = data_end
        if decode_values and match["internal"] is not None and values is None:
            values = np.frombuffer(
                payload, dtype=dtype, count=count * components, offset=data_start
            ).astype(dtype.newbyteorder("="), copy=True)
            if components != 1:
                values = values.reshape(count, components)

    sections.append(payload[offset:])
    return b" ".join(sections), values


def _ascii_list(payload: bytes, *, decode_values: bool) -> np.ndarray | None:
    match = _INTERNAL_LIST.search(payload)
    if match is None:
        raise OpenFOAMDecodeError("could not locate a supported internalField")
    kind, raw_count = match.groups()
    count = int(raw_count)
    components = _COMPONENTS[kind]
    start = match.end()
    end = _ASCII_TERMINATOR.search(payload, start)
    if end is None:
        raise OpenFOAMDecodeError("ASCII internalField is unterminated")
    if not decode_values:
        return None
    raw = payload[start : end.start()]
    values = np.fromstring(raw.replace(b"(", b" ").replace(b")", b" "), sep=" ")
    if values.size != count * components:
        raise OpenFOAMDecodeError("ASCII internalField count does not match its declaration")

    return values if components == 1 else values.reshape(count, components)


def _decode(
    selected: Path, raw: bytes, *, decode_values: bool
) -> tuple[FoamFieldMetadata, np.ndarray | None, bool]:
    header = _field_header(raw)
    field_class = _entry(header, b"class")
    name = _entry(header, b"object") or selected.name
    if not field_class:
        raise OpenFOAMDecodeError("field is missing its OpenFOAM class")
    format_name = _entry(header, b"format") or "ascii"
    binary = format_name == "binary"
    if binary:
        clean, binary_values = _binary_structure(
            raw, _entry(header, b"arch"), decode_values=decode_values
        )
    else:
        clean = _COMMENTS.sub(b" ", raw)
    values = _uniform_value(clean)
    uniform = values is not None
    if values is None:
        values = binary_values if binary else _ascii_list(clean, decode_values=decode_values)
        if binary and values is None and (decode_values or not _INTERNAL_LIST.search(clean)):
            raise OpenFOAMDecodeError("could not locate a supported internalField")
    metadata = FoamFieldMetadata(
        selected, name, field_class, _entry(clean, b"dimensions"), _boundary_names(clean)
    )
    return metadata, values, uniform


def read_field_metadata(path: str | Path, *, raw: bytes | None = None) -> FoamFieldMetadata:
    """Read the field layout without decoding a non-uniform internal array."""

    selected = Path(path).expanduser().resolve()
    metadata, _, _ = _decode(
        selected, selected.read_bytes() if raw is None else raw, decode_values=False
    )
    return metadata


def read_field(
    path: str | Path, *, cell_count: int | None = None, raw: bytes | None = None
) -> FoamField:
    """Read one ASCII or native-endian float OpenFOAM volume field."""

    selected = Path(path).expanduser().resolve()
    metadata, values, uniform = _decode(
        selected, selected.read_bytes() if raw is None else raw, decode_values=True
    )
    assert values is not None
    if uniform and cell_count is not None:
        values = np.broadcast_to(values, (cell_count, values.size)).copy()
        if values.shape[1] == 1:
            values = values[:, 0]
    elif uniform and values.size == 1:
        values = values[0]
    return FoamField(
        selected,
        metadata.name,
        metadata.field_class,
        metadata.dimensions,
        np.asarray(values),
        uniform,
        metadata.boundaries,
    )
