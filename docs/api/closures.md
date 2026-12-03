# Closures and transforms

Use `fno.Closure` for an operator called by a solver adapter. Use `fno.Transform` to update fields at a generic solver boundary. Examples assume `import foamnordic as fno`.

## API index

| API | Purpose | Returns |
| --- | --- | --- |
| [`fno.Closure(...)`](#closure) | Bind a solver-side operator to OpenFOAM fields | `Closure` |
| [`closure.update(...)`](#closureupdate) | Add an operator at another solver call site | New `Closure` |
| [`fno.Transform(...)`](#transform) | Run an operator at a generic solver boundary | `Transform` |
| [`fno.Operator.model(path)`](#operator) | Use an executable FNOM model | `Operator` |
| [`fno.Operator.table(path)`](#operator) | Use a regular-grid FNOM lookup table | `Operator` |
| [`fno.Operator.function(function)`](#operatorfunction) | Use a Python callable or a supported native field programme | `Operator` |
| [`fno.Field.runtime(name, kind=...)`](numerics.md#fieldruntime) | Bind a field supplied by the adapter | Field expression |

## `Closure`

Bind the logical input and output names of an operator to the case fields. Each output must bind to a mutable field. `name` identifies the solver adapter programme.

```python
fno.Closure(name, operator=None, inputs=None, outputs=None, key=None, *, artifact=None)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `name` | Required | Non-empty adapter name, unique within the workload |
| `operator` | `None` | An [`Operator`](#operator). Pass exactly one of `operator` and the compatibility argument `artifact`. |
| `inputs` | `None` | Non-empty mapping from logical input names to field expressions |
| `outputs` | `None` | Non-empty mapping from logical output names to mutable fields |
| `key` | `None` | `Random.Key`. The default is seed 42 with global scope. |

Function closures need explicit `inputs` and `outputs`. For model and table closures, FoamNordic can infer an omitted mapping when it recognises the built-in adapter contract and can match the FNOM ports. Supply explicit mappings for a custom adapter. Use [`Field.runtime()`](numerics.md#fieldruntime) for fields created by that adapter.

## Couple reaction and state models

Declare both closures in the run when a custom solver calls them at separate sites. This example uses a prepared OpenFOAM solver executable, a dictionary template and FNOM artefacts whose logical ports match the mappings. The adapter supplies the sensible and chemical enthalpy fields and creates the scalar diagnostics. Match the names to your adapter and case.

```python
from pathlib import Path

import foamnordic as fno

CASE_DIR = Path("cases/combustion")
MODEL_DIR = Path("models")

model_inputs = {
    "c_tilde": fno.Field("c"),
    "c_var": fno.Field("c_var"),
    "Z_tilde": fno.Field("Z"),
    "h_a_tilde": (
        fno.Field.runtime("h", kind="scalar")
        + fno.Field.runtime("hChemical", kind="scalar")
    ),
}

reaction_closure = fno.Closure(
    name="reactionRate",
    operator=fno.Operator.model(MODEL_DIR / "reaction-rate.fnom"),
    inputs=model_inputs,
    outputs={"omega_c_chem_tilde": fno.Field("omega_c")},
)
state_outputs = {
    **{name: fno.Field(name) for name in ("H2", "O2", "H2O", "N2")},
    "support": fno.Field.runtime("support", kind="scalar"),
    "D_c_mol": fno.Field.runtime("D_c_mol", kind="scalar"),
}
state_closure = fno.Closure(
    name="thermochemicalState",
    operator=fno.Operator.model(MODEL_DIR / "thermochemical-state.fnom"),
    inputs=model_inputs,
    outputs=state_outputs,
)

template = fno.OpenFOAM.Template(
    source=CASE_DIR / "constant/combustionProperties.in",
    destination="constant/combustionProperties",
)
case = fno.OpenFOAM.Case(
    case_dir=CASE_DIR,
    run_dir="output",
    application="myCombustionFoam",
    template=template,
)
longship = fno.Longship(case=case, closures=(reaction_closure, state_closure))
```

Use [`Operator.table()`](#operator) for the state stage if its FNOM artefact is a regular-grid table with the declared ports. A trained regressor that serves the same purpose uses `Operator.model()`. On Slurm, both resident closures use the [shared ModelHost CPU budget](run-control.md#sharing-cpus-across-models).

### Solver call sites

The custom template binds each declaration in tuple order. The solver adapter chooses when to call each hook and which equations it advances between them. For example, it can call the thermochemical-state hook during initialisation and the reaction-rate hook first in each correction step. The default OpenFOAM integration supports a single closure.

| Declaration | Template marker | Example |
| --- | --- | --- |
| Primary closure | `@FOAMNORDIC_MODEL_EXECUTION@` | Supply the progress-variable source |
| Second closure | `@FOAMNORDIC_UPDATE_0_BODY@` | Update the thermochemical state |
| Third and later closures | `@FOAMNORDIC_UPDATE_1_BODY@`, then increasing indices | Supply other solver-mediated updates |

Use a custom template with one update marker per stage. Place each marker inside the dictionary block read by the corresponding solver call site. A missing update marker causes case preparation to fail. Use a unique name per stage and a single writer per output field across the stages. The input mappings describe which fields each operator reads at its call site.

See [`OpenFOAM.Template`](run-control.md#custom-integration-dictionary) for template paths and substitution values.

### `closure.update()`

```python
closure.update(*, name, operator, inputs=None, outputs=None, key=None)
```

Return a new closure with one solver-mediated stage appended. Each stage has its own bindings and evaluation, while the adapter still controls the call site. The returned declaration exposes its appended stages as an immutable tuple in `closure.updates`. Pass the returned declaration in `Longship(closures=(closure,))`. The update declares a solver call site. If it reads another stage's output, include that field in its inputs.

## `Transform`

Apply an operator at a generic solver boundary. Bind logical ports using the same field expressions as for a closure, and pass the declaration in `Longship(transforms=(transform,))`.

```python
fno.Transform(name, operator, inputs=None, outputs=None,
              at="time_step_start", key=None)
```

Use `at="time_step_start"` or `at="time_step_end"` to launch a transform. The declaration also recognises `"outer_corrector"` and `"pressure_corrected"`, which require solver-native hooks that the launcher does not yet support. Use a unique OpenFOAM word as the name. For function operators, declare both mappings. For model or table operators, supported stored-field ports can be inferred from the FNOM contract. `key=None` selects seed 42 with global scope.

```python
transform = fno.Transform(
    name="predictVelocity",
    operator=fno.Operator.model("models/velocity.fnom"),
    inputs={"pressure": fno.Field("p")},
    outputs={"velocity": fno.Field("U")},
    at="time_step_start",
)
```

## `Operator`

| Constructor | Argument | Execution |
| --- | --- | --- |
| `fno.Operator.model(path)` | Executable `.fnom` artefact | FoamNordic selects the execution backend described by the artefact |
| `fno.Operator.table(path)` | Regular-grid table `.fnom` artefact | Native multilinear lookup |
| `fno.Operator.function(function)` | Python callable | Native OpenFOAM graph when supported by the adapter, otherwise resident Python |

See [Models and FNOM](model-artifact.md) for export and [Numerics](numerics.md#execution-lanes) for the supported native operations.

### `Operator.function()`

The callable takes the logical input names as keyword arguments and returns a mapping with the declared logical output names. A resident function can also request `key`, `exchange_index`, `physical_time` or `rank` as keyword parameters. The worker environment needs the dependencies used by the callable and any model it captures.

A state predictor may already return a mapping of mass fractions and diffusivity. Wrap it to supply an extra diagnostic if the adapter requires it. This example assumes the predictor returns the keys in `state_outputs` other than `support`, and the adapter uses `1.0` to denote full support for this evaluation.

```python
import numpy as np


def evaluate_state(*, c_tilde, c_var, Z_tilde, h_a_tilde):
    state_fields = predict_state(c_tilde, c_var, Z_tilde, h_a_tilde)

    return {**state_fields, "support": np.ones_like(c_tilde)}


reaction_with_state = reaction_closure.update(
    name="thermochemicalState",
    operator=fno.Operator.function(evaluate_state),
    inputs=model_inputs,
    outputs=state_outputs,
)
```

Pass the new declaration to `Longship(closures=(reaction_with_state,))`. The predictor and its inputs must follow the training contract, including feature order, units and any scaling.
