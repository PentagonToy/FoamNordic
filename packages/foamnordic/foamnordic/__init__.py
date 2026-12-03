"""Configure, run, and inspect OpenFOAM workloads.

Start with OpenFOAM.Case and Longship. Add Closure or Transform to bind an
operator, Observe to request live field summaries, and Scheduler for Slurm
resources or a local model CPU budget. Use Export and Models for FNOM
artifacts, Runtime for plans and run handles, and Postprocess for stored fields.
"""

# Compatibility names remain importable without cluttering interactive discovery.
# ruff: noqa: F401

__version__ = "1.0.14"

from . import export, math, models, openfoam, postprocess, random, runtime
from .core.expressions import (
    Context,
    Field,
    FieldExpression,
    FieldSelection,
    field,
    fields,
    filter_width,
    grad,
    patch,
)
from .core.plan import CompiledPlan
from .core.spec import (
    Closure,
    Longship,
    Observe,
    Operator,
    Scheduler,
    Transform,
)
from .execution.observe import (
    FieldSummary,
    ObservationRecord,
    ObservationStream,
    ObservationTiming,
)
from .execution.run import Result, ResultArtifacts, Run, RunStatus, RunSummary
from .export import Tensor
from .math import Math
from .random import Random

OpenFOAM = openfoam
Export = export
Models = models
Runtime = runtime
Postprocess = postprocess

__all__ = [
    "Closure",
    "Context",
    "Export",
    "Field",
    "Longship",
    "Math",
    "Models",
    "Observe",
    "OpenFOAM",
    "Operator",
    "Postprocess",
    "Random",
    "Runtime",
    "Scheduler",
    "Tensor",
    "Transform",
    "__version__",
]


def __dir__() -> list[str]:
    """Keep interactive discovery focused on the supported public API."""

    return sorted(__all__)
