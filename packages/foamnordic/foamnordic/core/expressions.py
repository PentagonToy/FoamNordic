"""Binding-neutral OpenFOAM field expressions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .validation import require_nonempty

_ARITIES = {
    "add": frozenset({2}),
    "subtract": frozenset({2}),
    "multiply": frozenset({2}),
    "divide": frozenset({2}),
    "maximum": frozenset({2}),
    "minimum": frozenset({2}),
    "greater": frozenset({2}),
    "where": frozenset({3}),
    "sqrt": frozenset({1}),
    "abs": frozenset({1}),
    "grad": frozenset({1}),
    "div": frozenset({1, 2}),
    "laplacian": frozenset({1, 2}),
    "curl": frozenset({1}),
    "dot": frozenset({2}),
    "ddot": frozenset({2}),
    "outer": frozenset({2}),
    "mag": frozenset({1}),
    "trace": frozenset({1}),
    "symm": frozenset({1}),
    "dev": frozenset({1}),
    "transport": frozenset({5}),
}
_FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:]*$")
_FIELD_PATTERN = re.compile(r"^[A-Za-z_*][A-Za-z0-9_.*:]*$")
_FIELD_KINDS = frozenset(
    {"scalar", "vector", "spherical_tensor", "symm_tensor", "tensor"}
)


def _field_name(value: str) -> str:
    name = require_nonempty(value, "field_name")
    if _FIELD_NAME.fullmatch(name) is None:
        raise ValueError(
            "field_name must be an OpenFOAM word containing letters, digits, "
            "underscore, dot, or colon"
        )
    return name


@dataclass(frozen=True, slots=True)
class FieldExpression:
    """An immutable OpenFOAM field or finite-volume operation tree.

    ``field_name`` preserves the original compact representation for direct
    unary expressions such as ``grad(U)``. Nested and binary expressions use
    ``arguments``. Both forms have one canonical OpenFOAM expression.
    """

    operation: str
    field_name: str | None = None
    arguments: tuple["FieldExpression", ...] = ()
    patch_name: str | None = None
    layout_kind: str | None = None

    def _binary(self, operation_name: str, other: object) -> "FieldExpression":
        return operation(operation_name, self, other)

    def __add__(self, other: object) -> "FieldExpression":
        return self._binary("add", other)

    def __radd__(self, other: object) -> "FieldExpression":
        return operation("add", other, self)

    def __sub__(self, other: object) -> "FieldExpression":
        return self._binary("subtract", other)

    def __rsub__(self, other: object) -> "FieldExpression":
        return operation("subtract", other, self)

    def __mul__(self, other: object) -> "FieldExpression":
        return self._binary("multiply", other)

    def __rmul__(self, other: object) -> "FieldExpression":
        return operation("multiply", other, self)

    def __truediv__(self, other: object) -> "FieldExpression":
        return self._binary("divide", other)

    def __rtruediv__(self, other: object) -> "FieldExpression":
        return operation("divide", other, self)

    def __neg__(self) -> "FieldExpression":
        return operation("multiply", -1.0, self)

    def __pow__(self, exponent: object) -> "FieldExpression":
        if not isinstance(exponent, (int, float)) or isinstance(exponent, bool):
            raise TypeError("symbolic field powers require a finite scalar exponent")
        value = float(exponent)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("symbolic field powers require a positive exponent")
        scaled = value
        roots = 0
        while not scaled.is_integer() and roots < 8:
            scaled *= 2.0
            roots += 1
        if not scaled.is_integer():
            raise ValueError("symbolic field powers require a dyadic exponent")
        base = self
        for _ in range(roots):
            base = operation("sqrt", base)
        result = base
        for _ in range(1, int(scaled)):
            result = operation("multiply", result, base)
        return result

    def __gt__(self, other: object) -> "FieldExpression":
        return operation("greater", self, other)

    def __bool__(self) -> bool:
        raise TypeError(
            "symbolic field expressions do not define truth values; "
            "use fno.Math.where(...)"
        )

    def __post_init__(self) -> None:
        operation = require_nonempty(self.operation, "operation")
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "arguments", tuple(self.arguments))

        if operation == "field":
            if self.field_name is None or self.arguments:
                raise ValueError("field requires one field name")
            object.__setattr__(
                self,
                "field_name",
                _field_name(self.field_name),
            )
            if self.patch_name is not None:
                object.__setattr__(
                    self,
                    "patch_name",
                    _field_name(self.patch_name),
                )
            if self.layout_kind is not None and self.layout_kind not in _FIELD_KINDS:
                raise ValueError(
                    "runtime field kind must be scalar, vector, spherical_tensor, "
                    "symm_tensor, or tensor"
                )
            return

        if operation == "constant":
            if self.field_name is None or self.arguments:
                raise ValueError("constant requires one finite scalar value")
            try:
                value = float(self.field_name)
            except ValueError:
                raise ValueError("constant requires one finite scalar value") from None
            if not math.isfinite(value):
                raise ValueError("constant requires one finite scalar value")
            object.__setattr__(self, "field_name", format(value, ".17g"))
            return

        if self.patch_name is not None:
            raise ValueError("patch selection is only valid for stored fields")
        if self.layout_kind is not None:
            raise ValueError("runtime layout is only valid for fields")

        if operation == "filter_width":
            if self.field_name is not None or self.arguments:
                raise ValueError("filter_width does not accept arguments")
            return

        if operation == "delta_time":
            if self.field_name is not None or self.arguments:
                raise ValueError("delta_time does not accept arguments")
            return

        if operation not in _ARITIES:
            raise ValueError(f"unsupported field operation: {operation}")
        if self.field_name is not None:
            if self.arguments or 1 not in _ARITIES[operation]:
                raise ValueError(
                    f"{operation} compact field form requires one argument"
                )
            object.__setattr__(
                self,
                "field_name",
                _field_name(self.field_name),
            )
            return
        if len(self.arguments) not in _ARITIES[operation]:
            expected = " or ".join(
                str(value) for value in sorted(_ARITIES[operation])
            )
            raise ValueError(
                f"{operation} requires {expected} argument(s), "
                f"got {len(self.arguments)}"
            )
        if not all(
            isinstance(value, FieldExpression) for value in self.arguments
        ):
            raise TypeError(
                "field expression arguments must be FieldExpression values"
            )

    @property
    def canonical(self) -> str:
        """Return the canonical expression consumed by OpenFOAM."""

        if self.operation == "field":
            assert self.field_name is not None
            return self.field_name
        if self.operation == "constant":
            assert self.field_name is not None
            return self.field_name
        if self.operation == "filter_width":
            return "delta"
        if self.operation == "delta_time":
            return "deltaTime"
        if self.field_name is not None:
            return f"{self.operation}({self.field_name})"
        return (
            f"{self.operation}("
            + ",".join(argument.canonical for argument in self.arguments)
            + ")"
        )

    @property
    def derived(self) -> bool:
        return self.operation not in {
            "field",
            "constant",
            "filter_width",
            "delta_time",
        }

    @property
    def contains_transport(self) -> bool:
        """Return whether this expression contains a solver transport barrier."""

        return self.operation == "transport" or any(
            argument.contains_transport for argument in self.arguments
        )

    def to_plan(self) -> dict[str, object]:
        value: dict[str, object] = {"operation": self.operation}
        if self.field_name is not None:
            value["field"] = self.field_name
        if self.arguments:
            value["arguments"] = [
                argument.to_plan() for argument in self.arguments
            ]
        if self.patch_name is not None:
            value["patch"] = self.patch_name
        return value


@dataclass(frozen=True, slots=True)
class FieldSelection:
    """Select a family of stored OpenFOAM fields by name pattern.

    A selection is metadata, not a finite-volume expression. It is intended
    for structured outputs such as a flamelet manifold's species family.
    Expansion occurs against the solver's object registry before launch; a
    wildcard that matches no fields is an error at that boundary.
    """

    pattern: str

    def __post_init__(self) -> None:
        pattern = require_nonempty(self.pattern, "field pattern")
        if _FIELD_PATTERN.fullmatch(pattern) is None:
            raise ValueError(
                "field pattern must contain only OpenFOAM word characters "
                "and '*' wildcards"
            )
        if "*" not in pattern:
            raise ValueError("fields() requires at least one '*' wildcard")
        object.__setattr__(self, "pattern", pattern)

    def to_plan(self) -> dict[str, object]:
        return {"selection": "fields", "pattern": self.pattern}


def field(name: str) -> FieldExpression:
    """Bind a logical tensor to an OpenFOAM field."""

    return FieldExpression("field", name)


def patch(name: str, patch_name: str) -> FieldExpression:
    """Bind a logical tensor to one OpenFOAM boundary patch."""

    return FieldExpression("field", name, patch_name=patch_name)


def fields(pattern: str) -> FieldSelection:
    """Select multiple stored OpenFOAM fields using one name wildcard."""

    return FieldSelection(pattern)


def _argument(value: str | float | int | FieldExpression) -> FieldExpression:
    if isinstance(value, FieldExpression):
        return value
    if isinstance(value, str):
        return field(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return FieldExpression("constant", format(float(value), ".17g"))
    raise TypeError(
        "OpenFOAM operation arguments must be field names or expressions"
    )


def operation(
    name: str, *arguments: str | float | int | FieldExpression
) -> FieldExpression:
    """Build one validated OpenFOAM operation expression."""

    operator = require_nonempty(name, "operation")
    normalized = tuple(_argument(value) for value in arguments)
    if len(normalized) == 1 and normalized[0].operation == "field":
        return FieldExpression(operator, normalized[0].field_name)
    return FieldExpression(operator, arguments=normalized)


def grad(value: str | FieldExpression) -> FieldExpression:
    """Request the native gradient of an OpenFOAM field or expression."""

    return operation("grad", value)


def filter_width() -> FieldExpression:
    """Request the LES filter-width expression."""

    return FieldExpression("filter_width")


def delta_time() -> FieldExpression:
    """Request the current solver timestep as a scalar runtime input."""

    return FieldExpression("delta_time")


class Context:
    """Grouped runtime values supplied by the active solver invocation."""

    delta_time = staticmethod(delta_time)


class Field:
    """Grouped OpenFOAM field and geometry expression vocabulary.

    Calling ``Field(name)`` binds a stored field. Derived expressions stay
    explicit: ``Field.grad("U")`` requests a native gradient and
    ``Field.delta()`` requests the active LES filter width rather than a
    stored field named ``delta``.
    """

    def __new__(cls, name: str) -> FieldExpression:
        return field(name)

    field = staticmethod(field)
    patch = staticmethod(patch)
    fields = staticmethod(fields)
    grad = staticmethod(grad)
    delta = staticmethod(filter_width)

    @staticmethod
    def runtime(name: str, *, kind: str) -> FieldExpression:
        """Bind a runtime field supplied by an external solver adapter."""

        return FieldExpression("field", name, layout_kind=kind)

    @staticmethod
    def coordinate(axis: str) -> FieldExpression:
        """Request one cell-centre coordinate synthesized by OpenFOAM."""

        name = require_nonempty(axis, "coordinate axis")
        if name not in {"x", "y", "z"}:
            raise ValueError("coordinate axis must be x, y, or z")
        return field(name)

    @staticmethod
    def div(*values: str | FieldExpression) -> FieldExpression:
        """Declare ``div(field)`` or the divergence of ``(flux, field)``."""

        return operation("div", *values)

    @staticmethod
    def laplacian(*values: str | FieldExpression) -> FieldExpression:
        """Declare ``laplacian(field)`` or ``laplacian(diffusivity, field)``."""

        return operation("laplacian", *values)

    @staticmethod
    def curl(value: str | FieldExpression) -> FieldExpression:
        """Declare the curl of a vector field."""

        return operation("curl", value)

    @staticmethod
    def transport(
        value: str | FieldExpression,
        *,
        diffusivity: str | FieldExpression,
        source: str | FieldExpression,
        implicit_sink: str | FieldExpression,
        lower_bound: float = 0.0,
    ) -> FieldExpression:
        """Request one adapter-owned implicit transport solve."""

        if isinstance(lower_bound, bool) or not isinstance(lower_bound, (int, float)):
            raise TypeError("transport lower_bound must be a finite scalar")
        if not math.isfinite(float(lower_bound)):
            raise ValueError("transport lower_bound must be a finite scalar")
        return operation(
            "transport",
            value,
            diffusivity,
            source,
            implicit_sink,
            float(lower_bound),
        )
