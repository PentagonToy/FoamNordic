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
| [`case.initialize(...)`](#openfoamcase) | Declare mesh validation or generation for the isolated run | `None` |
| [`fno.OpenFOAM.Template(...)`](#custom-integration-dictionary) | Configure a custom solver adapter | `Template` |
| [`fno.Closure(...)`](closures.md#closure) | Bind an operator to a solver call site | `Closure` |
| [`fno.Transform(...)`](closures.md#transform) | Bind an operator to a generic field-update stage | `Transform` |
| [`fno.Scheduler(...)`](#scheduler) | Choose local execution or request Slurm resources | `Scheduler` |
| [`fno.Scheduler.OpenFOAM(...)`](#scheduler) | Set OpenFOAM ranks and per-task resources | OpenFOAM step resources |
| [`fno.Scheduler.Model(...)`](#scheduler) | Set resources shared by resident models per solver node | ModelHost step resources |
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
case.initialize(mesh="blockMesh", validate_mesh=True)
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
                  template=None)
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `name` | `str \| None` | `None` | Non-empty run label; inferred from `case_dir` when omitted |
| `case_dir` | path | required | Existing source case directory |
| `run_dir` | path | required | Parent output location outside the source case |
| `of_cmd` | `str \| None` | configured default | Module name, shell initialisation command, OpenFOAM.app wrapper or commands already on `PATH` |
| `shell` | `str \| None` | configured default | Executable resolving to `bash` or `zsh` |
| `application` | `str` | `"pimpleFoam"` | Non-empty OpenFOAM executable name or path |
| `ranks` | `int` | `1` | Positive integer |
| `template` | `OpenFOAM.Template \| None` | `None` | Optional out-of-tree adapter dictionary template |

```python
case.initialize(*, ranks=None, mesh=None, validate_mesh=False, copy_postprocessing=True)
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `ranks` | `int \| None` | `None` | Positive integer; retains the constructor value when omitted |
| `mesh` | `str \| None` | `None` | `None` or `"blockMesh"` |
| `validate_mesh` | `bool` | `False` | Runs `checkMesh` during isolated preparation when true |
| `copy_postprocessing` | `bool` | `True` | Copies the source case's root `postProcessing/` directory. Set false when it contains only prior results. |

Call `case.initialize(...)` after constructing the case. It updates that declaration in place and returns `None`, so it can be the last line of a notebook cell. Pass the original `case` to `Longship`.

Omitting `postProcessing/` leaves the original results in the source case and still stages meshes, time directories, processor files and custom includes outside that directory.

Parallel runs use `scotch` when `decomposeParDict` is absent. Existing dictionaries are copied and `numberOfSubdomains` is set to `ranks`. `simple` or `hierarchical` survives only when its `n` factors multiply to `ranks`; otherwise FoamNordic reports the mismatch and uses `scotch`. The source case stays unchanged.

### Case inspection

| Member | Type or signature | Meaning |
| --- | --- | --- |
| `initial_directory` | `Path` | `0/` when present, otherwise `0.orig/` |
| `fields` | `Mapping[str, OpenFOAM.Field]` | Lazily decoded initial fields |
| `boundary_names` | `tuple[str, ...]` | Sorted unique initial-field patch names |
| `field(name)` | `OpenFOAM.Field` | Return one field or raise an error listing the available names |
| `to_plan()` | `dict` | Case settings and pending preparation steps |

Each `OpenFOAM.Field` record exposes `name`, `field_class`, `dimensions`, `internal_value`, `boundary_names` and `path`. Native OpenFOAM dictionary directives are expanded through the selected toolchain before decoding.

### Custom integration dictionary

```python
fno.OpenFOAM.Template(source, destination, variables={})
```

| Parameter | Type | Default | Constraint |
| --- | --- | --- | --- |
| `source` | path | required | Existing template resolved by the case preparation stage |
| `destination` | path | required | Relative path that remains inside the isolated case |
| `variables` | `Mapping[str, str]` | `{}` | Non-empty variable names mapped to rendered string values |

Pass the declaration as `Case(template=...)` for an out-of-tree solver adapter. FoamNordic renders `@NAME@` markers using its runtime variables and the supplied `variables` mapping. See [solver call sites](closures.md#solver-call-sites) for the primary and update markers. The solver adapter controls when each operator runs. `template.to_plan()` returns the source, destination and variables as a dictionary.

Existing scripts can replace `Case(integration=...)` with `Case(template=...)`. The older `OpenFOAM.DictionaryTemplate` name remains available as an alias of `OpenFOAM.Template`.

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
run = longship.launch()
result = run.stop(timeout=3600, progress=True)
result.summary(style="compact")
```

Local execution is the default. One rank runs directly, and multiple ranks use the MPI launcher associated with the case environment. To set a shared ModelHost CPU budget on the local machine, declare a local scheduler:

```python
scheduler = fno.Scheduler(type="local", model_cpus=4)
longship = fno.Longship(case=case, closures=(closure,), scheduler=scheduler)
```

With `type="local"`, the scheduler ignores `account`, `partition`, `time`, `openfoam` and `model`. OpenFOAM takes its rank count from the case. The automatic model budget is the visible CPU count minus the OpenFOAM rank count, with a minimum of one. An explicit `model_cpus` is capped at the visible CPU count. These calculations consider process affinity and any inherited Slurm CPU limits.

## Slurm launch

```python
of_scheduler = fno.Scheduler.OpenFOAM(
    nodes=N_NODES,
    ntasks=N_TASKS,
    cpus_per_task=CPUS_PER_TASK,
    mem_per_cpu=MEM_PER_CPU,
)
model_scheduler = fno.Scheduler.Model(
    cpus_per_task=1,
    mem_per_cpu=MEM_PER_CPU,
)
scheduler = fno.Scheduler(
    type="slurm",
    account=ACCOUNT,
    partition=PARTITION,
    time=TIME,
    openfoam=of_scheduler,
    model=model_scheduler,
)

case.initialize(validate_mesh=True)
run = fno.Longship(
    case=case, scheduler=scheduler, closures=(closure,)
).launch(start_timeout=900)
```

Set `ranks=of_scheduler.ntasks` when declaring the case. The OpenFOAM and ModelHost resources describe separate Slurm steps. Coupled jobs place one ModelHost on each solver node and fail together inside one allocation. All resident models on a node share its ModelHost CPU budget.

### `Scheduler`

```python
fno.Scheduler(*, type, model_cpus=None, account=None, partition=None,
              time=None, openfoam=None, model=None)
fno.Scheduler.OpenFOAM(nodes, ntasks, cpus_per_task=1, mem_per_cpu=None)
fno.Scheduler.Model(
    cpus_per_task=1,
    mem_per_cpu=None,
    gres_model=None,
    gres_count=None,
    threads={},
)
```

| Parameter | Applies to | Default | Constraint |
| --- | --- | --- | --- |
| `type` | Scheduler | required | `"local"` or `"slurm"` |
| `model_cpus` | Local scheduler | automatic | Positive shared model CPU budget |
| `account` | Slurm scheduler | `None` | Non-empty Slurm account without whitespace |
| `partition` | Slurm scheduler | `None` | Non-empty Slurm partition without whitespace |
| `time` | Slurm scheduler | required | Non-empty Slurm time limit without whitespace |
| `openfoam` | Slurm scheduler | required | A `Scheduler.OpenFOAM` resource declaration |
| `model` | Slurm scheduler | `None` | A `Scheduler.Model` resource declaration |
| `nodes` | OpenFOAM resources | required | Positive integer |
| `ntasks` | OpenFOAM resources | required | Positive integer divisible by `nodes`; matches the case rank count |
| `cpus_per_task` | Both resource declarations | `1` | Positive integer. OpenFOAM sets CPUs per rank. Model sets the shared ModelHost budget per solver node. |
| `mem_per_cpu` | Both resource declarations | `None` | Non-empty Slurm memory value without whitespace, such as `"2G"` |
| `gres_model` | Model resources | `None` | GPU model requested for each ModelHost node, such as `"gh200"` |
| `gres_count` | Model resources | `None` | Positive GPU count per ModelHost node; declared together with `gres_model` |
| `threads` | Model resources | `{}` | Mapping from resident closure or transform names to positive thread limits, up to `cpus_per_task` each |

Declaring model memory requires `mem_per_cpu` on the OpenFOAM resources as well, because both steps share the allocation request. When `model` is omitted, the default is one CPU per resident programme. Omitted accounts and partitions use the cluster defaults. Model GRES is requested on each solver node and assigned to the ModelHost step.

To inspect a declaration, use `scheduler.to_plan()`. On a Slurm scheduler, `scheduler.openfoam_resources` returns the solver step and `scheduler.model_resources` returns the configured model step or its defaults. `has_model_resources` indicates whether a model step was declared explicitly. The convenience properties `nodes`, `ntasks`, `cpus_per_task` and `mem_per_cpu` refer to the OpenFOAM step.

### Sharing CPUs across models

```python
of_scheduler = fno.Scheduler.OpenFOAM(nodes=1, ntasks=4, cpus_per_task=1)
model_scheduler = fno.Scheduler.Model(cpus_per_task=12)
scheduler = fno.Scheduler(
    type="slurm",
    account=ACCOUNT,
    partition=PARTITION,
    time=TIME,
    openfoam=of_scheduler,
    model=model_scheduler,
)

case.initialize(ranks=of_scheduler.ntasks)
longship = fno.Longship(case=case, closures=(reaction, state), scheduler=scheduler)
runtime = longship.compile().as_dict()["runtime"]
```

This example assumes a case whose solver adapter calls both resident closures. The runtime plan reports `solver_tasks=4`, `host_tasks=1`, `host_cpus_per_task=12` and `allocation_cpus_per_node=16`. Each closure accepts four rank connections on that node. With more nodes, each ModelHost serves the ranks on its own node and receives its own copy of the declared CPU budget.

| Setting or quantity | Meaning in this example |
| --- | --- |
| `OpenFOAM.ntasks=4` | Four MPI ranks in the solver step |
| `OpenFOAM.cpus_per_task=1` | One allocated Slurm CPU per solver rank |
| `Model.cpus_per_task=12` | Twelve Slurm CPUs for the node's ModelHost task, shared by both closures |
| Four connections per closure | Each local solver rank can send a request to each closure |

With a budget of 12 CPUs, the two resident programmes each receive six threads. A budget of 11 CPUs gives the first programme six and the second five. FoamNordic gives the remainder to programmes in declaration order. If the remaining budget is smaller than the number of unspecified programmes, each receives one thread and evaluations wait for shared capacity as needed. Inspect the resolved limits in `runtime["model_threads"]`.

Set `threads` to override the limit for any resident closure or transform. FoamNordic divides the remaining capacity among unspecified programmes. Each explicit limit must fit within the node budget. Explicit limits may sum to more than the total, in which case calls wait for shared capacity.

```python
model_scheduler = fno.Scheduler.Model(
    cpus_per_task=12,
    threads={reaction.name: 8, state.name: 4},
)
```

A Joblib evaluation reserves its resolved limit while its backend runs. The loader applies that limit in memory to estimators that expose `n_jobs`, so the same FNOM files can be reused with different settings. Grouped Python models use the smallest resolved setting for process-wide library pools such as BLAS and XLA. Actual CPU use depends on the estimator and input size. A backend without its own compute threads, such as a native lookup table, consumes one capacity unit per evaluation. Solver hooks control when requests are made. Local workloads retain the full shared budget as the limit for each resident programme.

### Transport

FoamNordic places one ModelHost on each solver node for resident operators. Use `Longship(data_path="uds", ...)` to select Unix sockets or `data_path="shm"` to select shared memory. The default `"auto"` selects a compatible available transport. The planner also accepts `"ucx"` and `"tcp"`.

### Migrating scheduler declarations

Replace `Slurm.openfoam(...)` and `Slurm.model(...)` with `Scheduler.OpenFOAM(...)` and `Scheduler.Model(...)`. Pass those declarations to `Scheduler(type="slurm", ...)`. Replace `placement=Attached(...)` by moving explicit local model CPU budgets into `Scheduler(type="local", model_cpus=...)` and transport preferences into `Longship(data_path=...)`. For Slurm, specify the model CPU budget with `Scheduler.Model(cpus_per_task=...)`.

## Observations

`Observe` requests bounded native summaries at a declared interval. Put all requested summaries in one `Observe` declaration per workload. Observation records are for monitoring and stay off the solver execution path. Stored fields and full scientific comparison belong to `Result.postprocess`.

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
| `Runtime.ObservationRecord` | `exchange_index`, `time`, `summary`, `timing`. Use `from_dict(value)` to decode a saved record. |
| `Runtime.FieldSummary` | `minimum`, `maximum`, `mean`, `l2`, `count`; unrequested values are `None` |
| `Runtime.ObservationTiming` | `model_wait`, `evaluate` in seconds |
| `Runtime.ObservationStream` | Iterable stream with `path`, `poll_interval`, `expected_sources`, `dropped_exchanges` and `close()` |

Multi-rank observations report complete exchanges in increasing exchange order. `dropped_exchanges` counts incomplete groups discarded during collection. `ObservationStream.close()` stops local consumption while the workload and retained records remain available.

## `Longship`

```python
fno.Longship(case, closures=(), transforms=(), observations=(),
             scheduler=None, name=None, verbose=False,
             numerics="convenient", data_path="auto")
```

| Parameter | Type | Default | Allowed values or constraint |
| --- | --- | --- | --- |
| `case` | `OpenFOAM.Case` | required | Case declaration owned by this workload |
| `closures` | `tuple[Closure, ...]` | `()` | Solver closures in [template slot order](closures.md#solver-call-sites). Multiple closures require a custom integration. |
| `transforms` | `tuple[Transform, ...]` | `()` | Generic field programmes |
| `observations` | `tuple[Observe, ...]` | `()` | Read-only summaries |
| `scheduler` | `Scheduler \| None` | `None` | Local execution when omitted |
| `data_path` | `str` | `"auto"` | [Transport preference](#transport) |
| `name` | `str \| None` | `None` | Inferred from `case.name` when omitted |
| `verbose` | `bool` | `False` | Display declaration and launch information |
| `numerics` | `str` | `"convenient"` | `convenient` may add missing derived-field schemes to the copied case; `strict` rejects them |

`longship.closure_programs` returns the declared closures with any linked updates. `longship.field_programs` adds the transforms after those closure programmes.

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
| `plan.write(path)` | `Path` | Write formatted JSON, creating the parent directory if needed, and return the destination path. |

### `Longship.launch()`

```python
longship.launch(*, start_timeout=None, readiness_timeout=120.0,
                receive_memory_bytes=None, profile_every=0,
                termination_grace=30.0, orphan_timeout=30.0, verbose=None)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `start_timeout` | `float \| None` | `None` | Positive seconds to report startup in a verbose Slurm launch; unlimited when omitted |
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
| `summary` | `summary(style="compact", *, display=True)` | Display current local or Slurm metadata, or return it with `display=False` |
| `observe` | `observe(*, poll_interval=0.1, progress=False)` | Return a streaming iterator of merged observation records |
| `stop` | `stop(*, force=False, timeout=None, progress=False)` | Wait for completion or request bounded cancellation; always returns the same terminal `Result` |
| `detach` | `detach()` | Release Python ownership and return `None` |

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
| `name`, `partition`, `node` | `str` | Workload name and execution location |
| `solver_log`, `longship_log`, `host_log` | `Path` | Individual process logs |
| `plan_digest` | `str \| None` | Digest of the compiled execution plan |
| `summary()` | `summary(style="compact", *, display=True)` | Display the result summary, or return it with `display=False` |

### `Runtime.RunSummary`

`run.summary()` and `result.summary()` show a report once and return `None`. Use `display=False` to get a `RunSummary`, and call `summary.display()` when needed. Styles are `compact` and `expanded`, with `short` and `long` as aliases.

A `RunSummary` contains `job_id`, `name`, `status`, `partition`, `node`, `elapsed` and the selected `style`. The available details include `exit_code`, `work_dir`, `sailing_log`, `sailing_output`, `harbor_log` and `plan_digest`.

### `Runtime.ResultArtifacts`

Read `result.artifacts` to locate the run root (`root`), isolated case (`case`), run logs (`logs`), observation data (`observations`) and scheduler files (`slurm`). Each member is a `Path`. Use `result.artifacts.existing` to get a tuple containing the case, log, observation and scheduler paths that exist for that run.

## Reproducibility

The run marker stores the compiled plan and digest. It includes resources, placement, stages, bindings, random keys, and numerics policy. Convenient numerics records actual dictionary insertions in the run directory.
