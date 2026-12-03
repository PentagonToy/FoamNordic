"""OpenFOAM case declarations."""

from __future__ import annotations

import re
import shlex
import sys
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .core.openfoam_reader import Field, read_case_fields
from .core.paths import PathInput, path_from
from .core.validation import require_nonempty, require_positive

_DEFAULT_OF_CMD: str | None = None
_DEFAULT_SHELL = "bash"


@dataclass(frozen=True, slots=True)
class _Toolchain:
    """Shell command that prepares OpenFOAM before a native command runs.

    The command is evaluated by the selected login shell for each generated
    build or launch script. It does not attempt to mutate the notebook's
    current process environment.
    """

    command: str | None = None
    shell: str = "bash"
    wrapper: bool = False

    def __post_init__(self) -> None:
        if self.command is not None:
            object.__setattr__(
                self,
                "command",
                require_nonempty(self.command, "toolchain command"),
            )
        shell = require_nonempty(self.shell, "toolchain shell")
        if Path(shell).name not in {"bash", "zsh"}:
            raise ValueError("shell must resolve to bash or zsh")
        object.__setattr__(self, "shell", shell)

    @classmethod
    def module(cls, name: str, *, shell: str = "bash") -> "_Toolchain":
        """Create a toolchain that loads one environment module."""

        module_name = require_nonempty(name, "module name")
        return cls(command=f"module load {shlex.quote(module_name)}", shell=shell)

    @classmethod
    def openfoam_wrapper(
        cls, command: str = "openfoam", *, shell: str = "zsh"
    ) -> "_Toolchain":
        """Run commands through the OpenFOAM.app ``openfoam`` wrapper."""

        return cls(
            command=require_nonempty(command, "OpenFOAM wrapper command"),
            shell=shell,
            wrapper=True,
        )

    def to_plan(self) -> dict[str, str | bool | None]:
        return {
            "command": self.command,
            "shell": self.shell,
            "wrapper": self.wrapper,
        }


def _toolchain(of_cmd: str | None, shell: str) -> _Toolchain:
    command = None if of_cmd is None else require_nonempty(of_cmd, "of_cmd")
    words = () if command is None else tuple(shlex.split(command))
    if words:
        launcher = Path(words[0]).name
        if launcher == "openfoam" or (
            sys.platform == "darwin" and launcher == "openfoam-14"
        ):
            return _Toolchain.openfoam_wrapper(command, shell=shell)
    if len(words) == 1:
        alias = re.fullmatch(r"openfoam-v?([0-9]{1,2}|[0-9]{4})", words[0])
        if alias:
            version = alias[1]
            module_family = "openfoam" if len(version) == 4 else "openfoam-org"
            return _Toolchain.module(f"{module_family}/{version}", shell=shell)
    if command is not None and "/" in command and not any(
        character.isspace() for character in command
    ):
        return _Toolchain.module(command, shell=shell)
    return _Toolchain(command=command, shell=shell)


def setup(*, of_cmd: str | None = None, shell: str = "bash") -> None:
    """Set the default OpenFOAM shell environment for later declarations.

    ``of_cmd="openfoam/2512"`` is interpreted as ``module load
    openfoam/2512``. Cases snapshot these defaults when declared.
    """

    _toolchain(of_cmd, shell)
    global _DEFAULT_OF_CMD, _DEFAULT_SHELL
    _DEFAULT_OF_CMD = of_cmd
    _DEFAULT_SHELL = shell


@dataclass(frozen=True, slots=True)
class Template:
    """Custom OpenFOAM dictionary template for a closure integration.

    FoamNordic supplies transport and field-contract variables. Application-
    specific variables allow a solver plugin to render its dictionary. Pass
    the declaration as ``Case(template=...)``. Set ``destination`` to a path
    relative to the copied case. Template markers have the form ``@NAME@``.
    """

    source: PathInput
    destination: PathInput
    variables: Mapping[str, str] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        source = path_from(self.source)
        destination = path_from(self.destination, expand_user=False)
        if destination.is_absolute() or ".." in destination.parts:
            raise ValueError("dictionary destination must stay inside the case")
        if not destination.parts:
            raise ValueError("dictionary destination must not be empty")
        normalized = {
            require_nonempty(str(name), "template variable"): str(value)
            for name, value in dict(self.variables).items()
        }
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "destination", destination)
        object.__setattr__(self, "variables", MappingProxyType(normalized))

    def to_plan(self) -> dict[str, object]:
        """Return the source, destination, and template variables as a dict."""

        return {
            "source": str(self.source),
            "destination": str(self.destination),
            "variables": dict(self.variables),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """OpenFOAM case, output location, and shell environment declaration.

    A compact ``of_cmd`` value such as ``openfoam/2512`` names an environment
    module. Bare aliases such as ``openfoam-v2512`` and ``openfoam-v14`` use the
    OpenCFD and Foundation module families, respectively. On macOS,
    ``openfoam`` and ``openfoam-14`` invoke the corresponding app launchers.
    A full shell statement such as ``source /opt/OpenFOAM/bashrc`` is executed
    verbatim. ``None`` uses OpenFOAM commands already available on ``PATH``.
    """

    name: str | None = None
    case_dir: PathInput
    run_dir: PathInput
    of_cmd: str | None = None
    shell: str | None = None
    application: str = "pimpleFoam"
    ranks: int = 1
    template: Template | None = None
    _mesh: str | None = dataclass_field(
        default=None, init=False, repr=False, compare=False
    )
    _validate_mesh: bool = dataclass_field(
        default=False, init=False, repr=False, compare=False
    )
    _copy_postprocessing: bool = dataclass_field(
        default=True, init=False, repr=False, compare=False
    )
    _fields: dict[str, Field] = dataclass_field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _boundary_names: tuple[str, ...] = dataclass_field(
        default=(), init=False, repr=False, compare=False
    )
    _fields_loaded: bool = dataclass_field(
        default=False, init=False, repr=False, compare=False
    )
    _field_metadata: dict[str, Field] | None = dataclass_field(
        default=None, init=False, repr=False, compare=False
    )
    _toolchain: _Toolchain = dataclass_field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        case_dir = path_from(self.case_dir)
        run_dir = path_from(self.run_dir)
        if run_dir.resolve().is_relative_to(case_dir.resolve()):
            raise ValueError("run_dir must be outside case_dir")
        object.__setattr__(self, "case_dir", case_dir)
        object.__setattr__(self, "run_dir", run_dir)
        object.__setattr__(
            self,
            "name",
            require_nonempty(self.name or case_dir.name, "case name"),
        )
        object.__setattr__(
            self,
            "application",
            require_nonempty(self.application, "application"),
        )
        require_positive(self.ranks, "ranks")
        command = _DEFAULT_OF_CMD if self.of_cmd is None else self.of_cmd
        shell = _DEFAULT_SHELL if self.shell is None else self.shell
        toolchain = _toolchain(command, shell)
        object.__setattr__(self, "of_cmd", command)
        object.__setattr__(self, "shell", toolchain.shell)
        object.__setattr__(self, "_toolchain", toolchain)

    def _load_fields(self) -> None:
        if self._fields_loaded:
            return
        fields, boundaries = read_case_fields(self.initial_directory, self._toolchain)
        self._fields.update(fields)
        object.__setattr__(self, "_boundary_names", boundaries)
        object.__setattr__(self, "_fields_loaded", True)

    def _layout_fields(self) -> Mapping[str, Field]:
        if self._fields_loaded:
            return self.fields
        if self._field_metadata is None:
            fields, _ = read_case_fields(
                self.initial_directory, self._toolchain, metadata_only=True
            )
            object.__setattr__(self, "_field_metadata", fields)
        return self._field_metadata

    @property
    def initial_directory(self) -> Path:
        """Return ``0/`` when present, otherwise the conventional ``0.orig/``."""

        initial = self.case_dir / "0"
        if initial.is_dir():
            return initial
        original = self.case_dir / "0.orig"
        if original.is_dir():
            return original
        raise FileNotFoundError(
            f"OpenFOAM case has neither 0 nor 0.orig: {self.case_dir}"
        )

    @property
    def fields(self) -> Mapping[str, Field]:
        """Initial fields discovered from ``0/`` without mutating the case."""

        self._load_fields()
        return MappingProxyType(self._fields)

    @property
    def boundary_names(self) -> tuple[str, ...]:
        """Unique initial-field boundary names in deterministic order."""

        self._load_fields()
        return self._boundary_names

    def field(self, name: str) -> Field:
        """Return one initial field with an informative missing-field error."""

        return self._get_field(name)

    def _get_field(self, name: str, *, layout_only: bool = False) -> Field:
        field_name = require_nonempty(name, "field name")
        fields = self._layout_fields() if layout_only else self.fields
        try:
            return fields[field_name]
        except KeyError:
            available = ", ".join(fields) or "none"
            raise KeyError(
                f"OpenFOAM field {field_name!r} was not found; available: {available}"
            ) from None

    def initialize(
        self,
        *,
        ranks: int | None = None,
        mesh: str | None = None,
        validate_mesh: bool = False,
        copy_postprocessing: bool = True,
    ) -> None:
        """Configure in-place preparation of the isolated case at launch.

        ``mesh='blockMesh'`` generates a mesh in the copied run case. ``None``
        requires an existing ``constant/polyMesh``. The source case is unchanged.
        Set ``copy_postprocessing=False`` to omit the source case's root
        ``postProcessing/`` directory when it contains only prior results.
        """

        if not isinstance(copy_postprocessing, bool):
            raise TypeError("copy_postprocessing must be a boolean")
        if ranks is not None:
            object.__setattr__(self, "ranks", require_positive(ranks, "ranks"))
        if mesh not in {None, "blockMesh"}:
            raise ValueError("mesh must be None or 'blockMesh'")
        if not isinstance(validate_mesh, bool):
            raise TypeError("validate_mesh must be a boolean")
        object.__setattr__(self, "_mesh", mesh)
        object.__setattr__(self, "_validate_mesh", validate_mesh)
        object.__setattr__(self, "_copy_postprocessing", copy_postprocessing)

    def to_plan(self) -> dict[str, object]:
        """Return the case settings and pending preparation steps as a dict."""

        return {
            "name": self.name,
            "case_dir": str(self.case_dir),
            "run_dir": str(self.run_dir),
            "of_cmd": self.of_cmd,
            "shell": self.shell,
            "application": self.application,
            "ranks": self.ranks,
            "initialization": {
                "mesh": self._mesh,
                "validate_mesh": self._validate_mesh,
                **({"copy_postprocessing": False} if not self._copy_postprocessing else {}),
            },
            "template": None if self.template is None else self.template.to_plan(),
        }


DictionaryTemplate = Template

__all__ = ["Case", "Field", "Template", "setup"]


def __dir__() -> list[str]:
    return sorted(__all__)
