/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Provider: ESI-OpenCFD (www.openfoam.com)        |
|   \\  /    A nd           | Extension: FoamNordic                           |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

/*
 * This file is part of FoamNordic.
 * SPDX-License-Identifier: GPL-3.0-only
 */

#include "solverHook.H"

#include "closureHook.H"
#include "fieldBridge.H"
#include "foamCompatibility.H"
#include "operations/frame.H"

#include "Pstream.H"

#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace Foam
{
namespace foamNordic
{

class SolverHook::Fields::Bindings final
{
public:
    std::unordered_map<std::string, Input> inputs;
    std::unordered_map<std::string, Input> aliases;
    std::unordered_map<std::string, Output> outputs;
};

class SolverHook::State final
{
public:
    const fvMesh& mesh;
    const word name;
    ClosureHook hook;
    bool active{false};

    State(const fvMesh& mesh, const dictionary& hooks, const word& name)
    try :
        mesh(mesh),
        name(name),
        hook(hooks.subDict(name), name)
    {
    }
    catch (const std::exception& error)
    {
        throw std::runtime_error(
            "FoamNordic hook " + std::string(name.c_str())
            + " in " + hooks.name().c_str() + ": " + error.what()
        );
    }
};

void
SolverHook::Fields::bindInput(const word& port, Input field)
{
    if (!bindings_.inputs.emplace(port.c_str(), field).second)
    {
        throw std::invalid_argument("Duplicate model input: " + std::string(port.c_str()));
    }
}

void
SolverHook::Fields::bindAlias(const word& name, Input field)
{
    if (!bindings_.aliases.emplace(name.c_str(), field).second)
    {
        throw std::invalid_argument("Duplicate field alias: " + std::string(name.c_str()));
    }
}

void
SolverHook::Fields::bindOutput(const word& port, Output field)
{
    if (!bindings_.outputs.emplace(port.c_str(), field).second)
    {
        throw std::invalid_argument("Duplicate model output: " + std::string(port.c_str()));
    }
}

SolverHook::SolverHook(
    const fvMesh& mesh,
    const dictionary& hooks,
    const word& name
) :
    state_(std::make_unique<State>(mesh, hooks, name))
{
}

SolverHook::~SolverHook() noexcept = default;

void
SolverHook::correct(const Bind& bind, const Check& check)
{
    auto& state = *state_;
    if (state.active)
    {
        throw std::logic_error("A FoamNordic hook cannot invoke itself.");
    }
    struct ResetActive
    {
        bool& active;
        ~ResetActive() { active = false; }
    };
    state.active = true;
    const ResetActive reset{state.active};

    try
    {
        Fields::Bindings fields;
        ClosureHook::Bindings bindings;
        if (bind)
        {
            bindings.input = [&](const ClosureInput& input)
                -> std::optional<foamnordic::fjord::TensorView>
            {
                const auto found = fields.inputs.find(input.key);
                if (found == fields.inputs.end())
                {
                    return std::nullopt;
                }
                return std::visit([&](const auto* field)
                {
                    return inputFieldView(*field, input.patch);
                }, found->second);
            };
            bindings.output = [&](const ClosureOutput& output)
                -> std::optional<ClosureHook::OutputTarget>
            {
                const auto found = fields.outputs.find(output.key);
                if (found == fields.outputs.end())
                {
                    return std::nullopt;
                }
                return std::visit([&](auto* field)
                {
                    ClosureHook::OutputTarget target{
                        outputFieldView(*field, output.patch), {}
                    };
                    if (output.patch.empty())
                    {
                        target.correctBoundary = [field]
                        {
                            correctBoundaryConditions(*field);
                        };
                    }
                    return target;
                }, found->second);
            };
        }
        if (check)
        {
            bindings.check = [&](auto& staged)
            {
                check([&](const word& port) -> std::span<scalar>
                {
                    const auto found = staged.find(port.c_str());
                    if (found == staged.end())
                    {
                        throw std::invalid_argument(
                            "Unknown candidate output: " + std::string(port.c_str())
                        );
                    }
                    return found->second;
                });
            };
        }
        ClosureHook::InputBinder bindAliases;
        if (bind)
        {
            bindAliases = [&](operations::OperationFrame& frame)
            {
                Fields context(fields);
                bind(context);

                const auto checkMesh = [&](const auto& field, const std::string& port)
                {
                    std::visit([&](const auto* value)
                    {
                        if (&value->mesh() != &state.mesh)
                        {
                            throw std::invalid_argument(
                                "Bound field belongs to another mesh: " + port
                            );
                        }
                    }, field);
                };
                for (const auto& [port, field] : fields.inputs)
                {
                    if (!state.hook.hasInput(port))
                    {
                        throw std::invalid_argument("Unknown model input: " + port);
                    }
                    checkMesh(field, port);
                }
                for (const auto& [port, field] : fields.outputs)
                {
                    if (!state.hook.hasOutput(port))
                    {
                        throw std::invalid_argument("Unknown model output: " + port);
                    }
                    checkMesh(field, port);
                }
                for (const auto& [name, field] : fields.aliases)
                {
                    checkMesh(field, name);
                    std::visit([&](const auto* value)
                    {
                        frame.bind(name, *value);
                    }, field);
                }
            };
        }
        static_cast<void>(state.hook.invokeBound(
            state.mesh, state.mesh.time(), bindings, bindAliases
        ));
    }
    catch (const std::exception& error)
    {
        throw std::runtime_error(
            "FoamNordic hook " + std::string(state.name.c_str())
            + " at time " + currentTimeName(state.mesh.time()).c_str()
            + " on rank " + std::to_string(Pstream::myProcNo())
            + ": " + error.what()
        );
    }
}

} // End namespace foamNordic
} // End namespace Foam
