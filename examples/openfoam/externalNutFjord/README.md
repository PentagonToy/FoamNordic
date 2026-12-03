# Connect an external OpenFOAM solver

Build the FoamNordic SDK in the OpenFOAM environment you use for the solver. This example registers an algebraic LES model with OpenCFD v2512. The same `SolverHook` interface is available to solver applications and to other adapters built against the matching SDK.

## Build against the installed SDK

Activate OpenFOAM and the environment containing FoamNordic, then run `foamnordic build`. Include the SDK settings in the project's `Make/options` and add the two variables to the project's existing flags.

```makefile
FOAMNORDIC_SDK ?= $(shell foamnordic dir --runtime)
include $(FOAMNORDIC_SDK)/share/foamnordic/Sdk.mk

EXE_INC = $(FOAMNORDIC_INC) -I$(LIB_SRC)/finiteVolume/lnInclude
EXE_LIBS = $(FOAMNORDIC_LIBS) -lfiniteVolume
```

Use `LIB_LIBS` in a library's `Make/options`. An explicit `FOAMNORDIC_SDK` can select an isolated build for the active ABI. Rebuild the external adapter when switching the SDK generation. Keep the project's normal `FOAM_USER_APPBIN` or `FOAM_USER_LIBBIN` and select the executable by its project-local path if needed.

Copy this example directory into the solver project and build it with `wmake libso`. Add `"libexternalNutFjord"` to the `libs` list in `system/controlDict`, then select `externalNutFjord` as the LES model.

## Call a model from C++

Include the public hook header. Give each hook the dictionary that contains its named model block and call it from the solver at the appropriate correction point.

```cpp
#include "foamnordic/openfoam/solverHook.H"

Foam::foamNordic::SolverHook reaction(mesh, properties, "reaction");
Foam::foamNordic::SolverHook state(mesh, properties, "state");

// Call at the solver's reaction-source hook.
reaction.correct();
// Advance the equations before updating the state.
state.correct();
```

Each model block defines logical input ports, field expressions and output destinations. The launcher supplies the session configuration. Registry fields and derived expressions work directly from the dictionary. This example supplies the LES filter width as an alias using `fields.alias("delta", filterWidth)`.

Use `fields.input(port, field)` and `fields.output(port, field)` to bind a solver-owned volume field by reference during a call. These bindings override the registry mapping for that logical port and retain any configured patch selection. Use `fields.alias(name, field)` to name a solver-owned field used inside an input expression. Keep supplied fields alive until `correct()` returns.

## Validate a state before publishing it

Pass a check when the solver needs to inspect or adjust model outputs as a batch. The values for each port form a writable span of OpenFOAM scalars, with vector and tensor components contiguous per cell. Use the spans only during the check.

```cpp
state.correct(
    [&](auto& fields)
    {
        fields.output("massFraction", massFraction);
        fields.output("diffusivity", diffusivity);
    },
    [&](const auto& candidate)
    {
        validateState(candidate("massFraction"), candidate("diffusivity"));
    }
);
```

`validateState` is solver code. It may edit candidate values or throw to reject them. In parallel, all ranks must enter a checked hook in the same order. Candidate checks run before live field assignment. FoamNordic publishes the accepted internal and patch values, corrects whole-field boundaries and then emits observations. A subsequent boundary-condition failure is reported after assignment. Keep equation solves and thermodynamic updates at the solver's call sites.

For the minimal installed-SDK regression, see [the named-hook probe](../../../tools/openfoam/solverHookProbe/solverHookProbe.C) and its [test runner](../../../tools/openfoam/testSolverHook.sh).
