"""Stable serialized representation of a compiled Longship declaration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .paths import PathInput, path_from


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class CompiledPlan:
    """An immutable, content-addressed run plan."""

    _canonical_json: str
    digest: str

    @classmethod
    def create(cls, value: Mapping[str, Any]) -> "CompiledPlan":
        """Serialize already assembled settings and compute their digest."""

        canonical = _canonical_bytes(value)
        digest = f"sha256:{hashlib.sha256(canonical).hexdigest()}"
        return cls(canonical.decode("utf-8"), digest)

    def as_dict(self) -> dict[str, Any]:
        """Return an independent decoded copy of the plan."""

        return json.loads(self._canonical_json)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Return plan JSON, using canonical compact form for indent=None."""

        if indent is None:
            return self._canonical_json
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=indent, sort_keys=True)

    def write(self, path: PathInput) -> Path:
        """Write formatted plan JSON, creating the parent directory if needed."""

        destination = path_from(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json() + "\n", encoding="utf-8")
        return destination
