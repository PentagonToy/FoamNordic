# Python API reference

FoamNordic's Python API declares a workload, compiles an immutable plan, launches an isolated OpenFOAM case, and consumes durable results. Python is a control plane; native code owns repeated solver execution, field access, scaling, inference, transport, and atomic publication.

## Find an API by task

| Task | Reference | Public API |
| --- | --- | --- |
| Configure a case, request resources, or launch | [Run control](run-control.md) | `OpenFOAM`, `Longship`, `Scheduler` |
| Check MPI ranks and CPU sharing across models | [ModelHost CPU budget](run-control.md#sharing-cpus-across-models) | `Scheduler.OpenFOAM`, `Scheduler.Model` |
| Inspect a plan before launch | [Compile a workload](run-control.md#longshipcompile) | `Longship.compile`, `Runtime.CompiledPlan` |
| Bind one or more closure models, tables, or functions | [Closures and transforms](closures.md) | `Closure`, `Operator`, `Transform` |
| Map stored or adapter-created fields | [Field and Context](numerics.md#field-and-context-reference) | `Field`, `Field.runtime`, `Context` |
| Write a numerical or stochastic closure | [Numerics](numerics.md) | `Math`, `Random`, `Field.transport` |
| Watch a run or inspect its outputs | [Observations](run-control.md#observations) and [run results](run-control.md#runtimeresult) | `Observe`, `Runtime.Run`, `Runtime.Result` |
| Export or inspect an FNOM model or table | [Models and FNOM](model-artifact.md) | `Tensor`, `Export`, `Models` |
| Read, summarise, or compare stored fields | [Postprocessing](postprocess.md) | `Postprocess` |
| Build, inspect, or maintain a runtime | [Command-line interface](command-line.md) | `foamnordic` |

Examples use `import foamnordic as fno`. Use `dir(fno)` to list the public API and `dir(fno.Runtime)` to find plans, run handles and results. `help(fno.Scheduler)` describes local and Slurm options, and `help(fno.Field.runtime)` shows the adapter field signature.

```python
import foamnordic as fno

dir(fno)
dir(fno.OpenFOAM)
help(fno.Scheduler)
help(fno.Scheduler.OpenFOAM)
help(fno.Field.runtime)
```

`Runtime` also provides aliases for `Closure`, `Longship`, `Observe` and `Scheduler`. `Export.Tensor` and `Models.Tensor` are aliases of `Tensor`.

## Reference conventions

Signatures show keyword-only options after `*`. Parameters follow the repository convention: subject, selection or configuration, destination, execution or reporting, then safety control. `None` either disables an optional behaviour or requests documented inference. Paths accept `str` and `os.PathLike`.

Declarations are immutable unless a method explicitly documents an in-place transition. Validation failures are raised during declaration or launch preparation whenever they can be detected before OpenFOAM starts. Architecture contracts are in [Architecture](../architecture/README.md), measured evidence is in [Benchmarks](../benchmarks/README.md), and publication maintenance is in [Release publishing](../../others/release/publishing.md).
