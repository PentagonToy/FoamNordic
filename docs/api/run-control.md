# Run control API

FoamNordic describes a workload with immutable declarations and returns a non-blocking Run. The source case is copied before any preparation command.

```mermaid
flowchart LR
    A[Case and programme declarations] --> B[Longship.compile]
    B --> C[Isolated case preparation]
    C --> D[Local or Slurm launch]
    D --> E[Runtime.Run]
    E --> F[Runtime.Result]
    F --> G[Postprocess.Case]
```

## API index

| API | Purpose | Returns |
| --- | --- | --- |
| [`fno.OpenFOAM.setup(...)`](#openfoamsetup) | Set the default OpenFOAM shell environment | `None` |
| [`fno.OpenFOAM.Case(...)`](#openfoamcase) | Declare a source case, run location and OpenFOAM environment | `OpenFOAM.Case` |
| [`case.initialize(...)`](#openfoamcase) | Declare mesh validation or generation for the isolated run | The same `Case` |
| [`fno.OpenFOAM.DictionaryTemplate(...)`](#custom-integration-dictionary) | Configure a custom solver adapter | `DictionaryTemplate` |
| [`fno.Closure(...)`](closures.md#closure) | Bind an operator to a solver call site | `Closure` |
| [`fno.Transform(...)`](closures.md#transform) | Bind an operator to a generic field-update stage | `Transform` |
| [`fno.Slurm(...)`](#slurm) | Request resources and run through Slurm | `Slurm` |
| [`fno.Runtime.Attached(...)`](#placement) | Select model placement and transport | `Runtime.Attached` |
| [`fno.Observe(...)`](#observations) | Request field summaries during the run | `Observe` |
| [`fno.Longship(...)`](#longship) | Assemble a workload | `Longship` |
| [`longship.compile()`](#longshipcompile) | Inspect the execution plan before launch | `Runtime.CompiledPlan` |
| [`longship.launch(...)`](#longshiplaunch) | Prepare and launch the workload | `Runtime.Run` |
| [`run.stop(...)`](#runtimerun) | Wait for or cancel a run and collect its result | `Runtime.Result` |

## Case

```python
from pathlib import Path
import foamnordic as fno

fno.OpenFOAM.setup(
    of_cmd="openfoam/2512",
    shell="bash",
)

case = fno.OpenFOAM.Case(
    name="lidDrivenCavity",
    case_dir=Path("cases/lidDrivenCavity"),
    run_dir=Path("output"),
    application="pimpleFoam",
)
case.initialize(ranks=1, mesh="blockMesh", validate_mesh=True)
```

`OpenFOAM.setup(of_cmd="openfoam/2512")` sets the default module for later cases. Use the same forms with `Case(of_cmd=...)` to override that default.

| `of_cmd` | Command |
| --- | --- |
| `openfoam/2512`, `openfoam-2512`, `openfoam-v2512` | `module load openfoam/2512` |
| `openfoam-org/14`, `openfoam-v14`, `openfoam-14` on Linux | `module load openfoam-org/14` |
| `module load openfoam/14` | Runs as written, for sites that provide that module name |
| `openfoam` | Uses the OpenFOAM.app wrapper |
| `openfoam-14` on macOS | Uses the OpenFOAM-MacOS Foundation launcher |

A bare `family/version` selects that module name. A full shell command is passed through unchanged. `mesh=None` uses an existing mesh. If `0/` is absent, `0.orig/` is copied into the isolated case.

### `OpenFOAM.setup`

```python
fno.OpenFOAM.setup(*, of_cmd=None, shell="bash")
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `of_cmd` | `str \| None` | `None` | Module shorthand, shell initialisation command, OpenFOAM.app wrapper, or `None` for commands already on `PATH` |
| `shell` | `str` | `"bash"` | Executable resolving to `bash` or `zsh` |

### `OpenFOAM.Case`

```python
fno.OpenFOAM.Case(*, name=None, case_dir, run_dir, of_cmd=None,
                  shell=None, application="pimpleFoam", ranks=1,
                  integration=None)
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `name` | `str \| None` | `None` | Non-empty run label; inferred from `case_dir` when omitted |
| `case_dir` | path | required | Existing source case; must differ from `run_dir` |
| `run_dir` | path | required | Parent output location for isolated runs |
| `of_cmd` | `str \| None` | configured default | Module name, shell initialisation command, OpenFOAM.app wrapper or commands already on `PATH` |
| `shell` | `str \| None` | configured default | Executable resolving to `bash` or `zsh` |
| `application` | `str` | `"pimpleFoam"` | Non-empty OpenFOAM executable name or path |
| `ranks` | `int` | `1` | Positive integer |
| `integration` | `OpenFOAM.DictionaryTemplate \| None` | `None` | Optional out-of-tree adapter dictionary template |

```python
case.initialize(*, ranks=None, mesh=None, validate_mesh=False)
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `ranks` | `int \| None` | `None` | Positive integer; retains the constructor value when omitted |
| `mesh` | `str \| None` | `None` | `None` or `"blockMesh"` |
| `validate_mesh` | `bool` | `False` | Runs `checkMesh` during isolated preparation when true |

Parallel runs use `scotch` when `decomposeParDict` is absent. Existing dictionaries are copied and `numberOfSubdomains` is set to `ranks`. `simple` or `hierarchical` survives only when its `n` factors multiply to `ranks`; otherwise FoamNordic reports the mismatch and uses `scotch`. The source case stays unchanged.

### Case inspection

| Member | Type or signature | Meaning |
| --- | --- | --- |
| `initial_directory` | `Path` | `0/` when present, otherwise `0.orig/` |
| `fields` | `Mapping[str, OpenFOAM.Field]` | Lazily decoded initial fields |
| `boundary_names` | `tuple[str, ...]` | Sorted unique initial-field patch names |
| `field(name)` | `OpenFOAM.Field` | Return one field or raise an error listing the available names |

Each `OpenFOAM.Field` record exposes `name`, `field_class`, `dimensions`, `internal_value`, `boundary_names` and `path`. Native OpenFOAM dictionary directives are expanded through the selected toolchain before decoding.

### Custom integration dictionary

```python
fno.OpenFOAM.DictionaryTemplate(source, destination, variables={})
```

| Parameter | Type | Default | Constraint |
| --- | --- | --- | --- |
| `source` | path | required | Existing template resolved by the case preparation stage |
| `destination` | path | required | Relative path that remains inside the isolated case |
| `variables` | `Mapping[str, str]` | `{}` | Non-empty variable names mapped to rendered string values |

Pass the declaration as `Case(integration=...)` for an out-of-tree solver adapter. FoamNordic renders `@NAME@` markers using its runtime variables and the supplied `variables` mapping. See [solver call sites](closures.md#solver-call-sites) for the primary and update markers. The solver adapter controls when each operator runs.

## Models and field programs

See [Closures and transforms](closures.md) to bind an operator to the case, [Couple reaction and state models](closures.md#couple-reaction-and-state-models) to map reaction and state models to separate solver call sites, and [Field.runtime](numerics.md#fieldruntime) to bind adapter-created fields.

### Operators and field programmes

Choose [`Operator.model()`, `Operator.table()` or `Operator.function()`](closures.md#operator) according to the artefact or callable you want to run.

## Local launch

```python
longship = fno.Longship(
    case=case,
    transforms=(transform,),
    numerics="strict",  # optional; default is convenient
)
run = longship.launch(start_timeout=900, profile_every=0)
result = run.stop(timeout=3600, progress=True)
result.summary(style="compact")
```

With no scheduler, rank one runs directly and multiple ranks use the MPI launcher associated with the case environment.

## Slurm launch

```python
scheduler = fno.Slurm(
    account="project_0000000",
    partition="small",
    time="00:30:00",
    openfoam=fno.Slurm.openfoam(
        nodes=1, ntasks=16, cpus_per_task=1, mem_per_cpu="2G"
    ),
    model=fno.Slurm.model(cpus_per_task=4, mem_per_cpu="2G"),
)

case.initialize(ranks=16, mesh=None, validate_mesh=True)
run = fno.Longship(
    case=case, scheduler=scheduler, closures=(closure,)
).launch(start_timeout=900)
```

Solver and model resources are separate. Coupled jobs place a resident model worker on every solver node and fail together inside one allocation.

### `Slurm`

```python
fno.Slurm(account=None, partition=None, time=None, *, openfoam, model=None)
fno.Slurm.openfoam(*, nodes, ntasks, cpus_per_task=1, mem_per_cpu=None)
fno.Slurm.model(
    *,
    cpus_per_task=1,
    mem_per_cpu=None,
    gres_model=None,
    gres_count=None,
)
```

| Parameter | Applies to | Default | Constraint |
| --- | --- | --- | --- |
| `account` | `Slurm` | `None` | Non-empty Slurm account without whitespace; omission uses the cluster default account |
| `partition` | `Slurm` | `None` | Non-empty Slurm partition without whitespace; omission delegates selection to the cluster |
| `time` | `Slurm` | required | Non-empty Slurm time limit without whitespace |
| `openfoam` | `Slurm` | required | Value returned by `Slurm.openfoam()` |
| `model` | `Slurm` | `None` | Value returned by `Slurm.model()`; one ModelHost task is placed on each OpenFOAM node |
| `nodes` | `Slurm.openfoam` | required | Positive integer |
| `ntasks` | `Slurm.openfoam` | required | Positive integer divisible by `nodes` |
| `cpus_per_task` | Both resource declarations | `1` | Positive integer |
| `mem_per_cpu` | Both resource declarations | `None` | Non-empty Slurm memory value without whitespace, such as `"2G"` |
| `gres_model` | Model resources | `None` | GPU model requested for each ModelHost node, such as `"gh200"` |
| `gres_count` | Model resources | `None` | Positive GPU count per ModelHost node; declared together with `gres_model` |

Declaring model memory requires `mem_per_cpu` on the OpenFOAM resources as well, because both steps share the allocation request. When `model` is omitted, a scheduled ModelHost uses the CPU count declared in `placement` or one CPU per resident programme by default.

Omitted `account` and `partition` produce no corresponding `#SBATCH` directives. Cluster defaults apply; supply these values when the cluster requires them.

Model GRES resources are reserved on every OpenFOAM node and assigned only to the ModelHost step. For example, `gres_model="gh200", gres_count=1` renders `--gres=gpu:gh200:1` for the allocation and ModelHost launch.

### Placement

```python
fno.Runtime.Attached(model_cpus_per_node=None, data_path="auto")
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `model_cpus_per_node` | `int \| None` | `None` | Positive integer, or automatic selection when omitted |
| `data_path` | `str` | `"auto"` | `auto`, `shm`, `uds`, `ucx` or `tcp` |

`fno.Attached(...)` is an alias used by older scripts. Use `fno.Runtime.Attached(...)` in new code.

Attached placement starts one ModelHost per solver node. Launch supports `auto`, `shm` and `uds`. `auto` selects a compatible available transport. The declaration also accepts `ucx` and `tcp` for planning.

For a local run, automatic placement subtracts the OpenFOAM MPI rank count from the CPUs visible to the process and assigns at least one CPU to ModelHost. An explicit `model_cpus_per_node` is capped at the visible CPU count. The calculation includes process affinity and any Slurm CPU limits.

## Observations

`Observe` requests bounded native summaries at a declared interval. Observation records are monitoring data and never gate solver progress. Stored fields and full scientific comparison belong to `Result.postprocess`.

```python
fno.Observe(summaries, interval=1)
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `summaries` | `Mapping[str, tuple[str, ...]]` | required | At least one field; reductions are `min`, `max`, `mean` and `l2` |
| `interval` | `int` | `1` | Positive number of completed field-programme exchanges |

### Observation records

```python
for record in run.observe(poll_interval=0.1, progress=False):
    print(record.exchange_index, record.time, record.summary["U"].l2)
```

| Type | Members |
| --- | --- |
| `Runtime.ObservationRecord` | `exchange_index`, `time`, `summary`, `timing` |
| `Runtime.FieldSummary` | `minimum`, `maximum`, `mean`, `l2`, `count`; unrequested values are `None` |
| `Runtime.ObservationTiming` | `model_wait`, `evaluate` in seconds |
| `Runtime.ObservationStream` | Iterable stream with `path`, `poll_interval`, `expected_sources` and `close()` |

Multi-rank records are merged by exchange index. `ObservationStream.close()` stops only local consumption; it neither cancels the workload nor deletes retained records.

## `Longship`

```python
fno.Longship(case, closures=(), transforms=(), observations=(),
             placement=fno.Runtime.Attached(), scheduler=None, name=None,
             verbose=False, numerics="convenient")
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `case` | `OpenFOAM.Case` | required | Case declaration owned by this workload |
| `closures` | `tuple[Closure, ...]` | `()` | One top-level solver closure with optional [update stages](closures.md#solver-call-sites) |
| `transforms` | `tuple[Transform, ...]` | `()` | Generic field programmes |
| `observations` | `tuple[Observe, ...]` | `()` | Read-only summaries |
| `placement` | `Runtime.Attached` | automatic | One ModelHost per solver node. See [supported transports](#placement). |
| `scheduler` | `Slurm \| None` | `None` | Local execution when omitted |
| `name` | `str \| None` | `None` | Inferred from `case.name` when omitted |
| `verbose` | `bool` | `False` | Display declaration and launch information |
| `numerics` | `str` | `"convenient"` | `convenient` may add missing derived-field schemes to the copied case; `strict` rejects them |

### `Longship.compile()`

Compile the declared workload and return an immutable `Runtime.CompiledPlan`. Use it to inspect resources, placement and bindings before OpenFOAM starts. Case preparation, including validation against the staged case, happens at launch. Compiling requires the native extension from the installed FoamNordic package.

```python
plan = longship.compile()
print(plan.digest)
plan.write("run-plan.json")
```

| Member | Returns | Meaning |
| --- | --- | --- |
| `plan.digest` | `str` | SHA-256 digest of the canonical plan |
| `plan.as_dict()` | `dict` | Decoded copy of the plan |
| `plan.to_json(*, indent=2)` | `str` | JSON representation. Use `indent=None` for compact canonical JSON. |
| `plan.write(path)` | `Path` | Write formatted JSON and return the destination path. The parent directory must exist. |

### `Longship.launch()`

```python
longship.launch(*, start_timeout=None, readiness_timeout=120.0,
                receive_memory_bytes=None, profile_every=0,
                termination_grace=30.0, orphan_timeout=30.0, verbose=None)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `start_timeout` | `float \| None` | `None` | Positive seconds to wait for scheduler start; unlimited when omitted |
| `readiness_timeout` | `float` | `120.0` | Positive seconds allowed for ModelHost readiness |
| `receive_memory_bytes` | `int \| None` | `None` | Positive shared pre-receive memory credit; automatically budgeted when omitted |
| `profile_every` | `int` | `0` | Profile every N exchanges; `0` disables profiling |
| `termination_grace` | `float` | `30.0` | Positive seconds allowed for coordinated child shutdown |
| `orphan_timeout` | `float` | `30.0` | Non-negative seconds before cancelling after owner loss; `0` requests immediate cancellation |
| `verbose` | `bool \| None` | `None` | Overrides `Longship.verbose`; `None` inherits it |

## Run ownership

- `run.status` reads current state.
- `run.stop()` waits for normal completion.
- `run.stop(force=True)` requests bounded cancellation.
- `run.detach()` allows the workload to outlive Python ownership.
- `result.artifacts` exposes the isolated case, logs, observations, and Slurm files.

Closing an owning Python process cancels its active workload after the orphan timeout. A detached run must be managed through its scheduler or supervisor.

### `Runtime.Run`

| Member | Signature or type | Behaviour |
| --- | --- | --- |
| `status` | `Runtime.RunStatus` | Non-blocking current state |
| `pid` | `int` | Operating-system PID of the Longship supervisor |
| `summary` | `summary(style="compact", *, display=True)` | Return current local or Slurm metadata; styles are `short`, `compact`, `long` and `expanded` |
| `observe` | `observe(*, poll_interval=0.1, progress=False)` | Return a streaming iterator of merged observation records |
| `stop` | `stop(*, force=False, timeout=None, progress=False)` | Wait for completion or request bounded cancellation; always returns the same terminal `Result` |
| `detach` | `detach()` | Release Python ownership and return the same `Run` |

`RunStatus` values are `running`, `succeeded`, `failed` and `cancelled`. A non-forced `stop()` does not cancel at `timeout`; it raises `TimeoutError` while the workload remains owned and running.

### `Runtime.Result`

| Member | Type or signature | Meaning |
| --- | --- | --- |
| `status` | `Runtime.RunStatus` | Terminal lifecycle state |
| `success` | `bool` | True only for `succeeded` |
| `exit_code` | `int` | Supervisor exit code |
| `elapsed_seconds` | `float` | Measured wall-clock duration |
| `work_dir` | `Path` | Generated run root |
| `case` | `Path` | Isolated OpenFOAM case |
| `logs` | `Path` | Run log directory |
| `artifacts` | [`Runtime.ResultArtifacts`](#runtimeresultartifacts) | Stable case, log, observation and Slurm paths |
| `postprocess` | `Postprocess.Case` | Durable field reader for this result |
| `job_id` | `str \| None` | Slurm job identifier, or `None` for a local run |
| `plan_digest` | `str \| None` | Digest of the compiled execution plan |
| `summary()` | `summary(style="compact", *, display=True)` | Return a `RunSummary`; styles are `short`, `compact`, `long` and `expanded` |

### `Runtime.ResultArtifacts`

Read `result.artifacts` to locate the run root (`root`), isolated case (`case`), run logs (`logs`), observation data (`observations`) and scheduler files (`slurm`). Each member is a `Path`. Use `result.artifacts.existing` to get a tuple containing the case, log, observation and scheduler paths that exist for that run.

## Reproducibility

The run marker stores the compiled plan and digest. It includes resources, placement, stages, bindings, random keys, and numerics policy. Convenient numerics records actual dictionary insertions in the run directory.
