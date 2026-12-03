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
#include "closureHook.H"
#include "foamCompatibility.H"

#include "fieldBridge.H"
#include "PstreamReduceOps.H"
#include "operations/frame.H"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace Foam
{
namespace foamNordic
{

namespace
{

void rejectAcrossRanks(const std::exception_ptr& failure, const char* message)
{
    bool rejected = static_cast<bool>(failure);
    reduce(rejected, orOp<bool>());
    if (failure)
    {
        std::rethrow_exception(failure);
    }
    if (rejected)
    {
        throw std::runtime_error(message);
    }
}

} // End namespace

std::vector<ClosureInput>
ClosureHook::readInputs(
    const dictionary& dict
)
{
    const auto names = dictionaryValue<wordList>(dict, "inputs");
    const auto expressions = dictionaryValue<List<string>>(
        dict,
        "inputExpressions",
        List<string>()
    );
    const auto patches
        = dictionaryValue<wordList>(dict, "inputPatches", wordList());
    if (!expressions.empty() && expressions.size() != names.size())
    {
        throw std::invalid_argument(
            "FoamNordic inputExpressions must have the same length as inputs."
        );
    }
    if (!patches.empty() && patches.size() != names.size())
    {
        throw std::invalid_argument(
            "FoamNordic inputPatches must have the same length as inputs."
        );
    }

    std::vector<ClosureInput> result;
    result.reserve(names.size());
    std::unordered_set<std::string> unique;
    forAll(names, index)
    {
        const std::string key(names[index].c_str());
        const std::string expression(
            expressions.empty() ? names[index].c_str()
                                : expressions[index].c_str()
        );
        if (key.empty() || expression.empty() || !unique.insert(key).second)
        {
            throw std::invalid_argument(
                "FoamNordic closure input keys and expressions must be "
                "non-empty, with unique keys."
            );
        }
        const word patch = patches.empty() || patches[index] == "none"
            ? word()
            : patches[index];
        if (!patch.empty()
            && expression.find_first_of("(),") != std::string::npos)
        {
            throw std::invalid_argument(
                "FoamNordic patch inputs must name a stored field, not a "
                "derived expression."
            );
        }
        result.push_back({ key, expression, patch });
    }
    if (result.empty())
    {
        throw std::invalid_argument(
            "FoamNordic closure requires at least one input expression."
        );
    }
    return result;
}

std::vector<ClosureOutput>
ClosureHook::readOutputs(
    const dictionary& dict
)
{
    const auto fields = dictionaryValue<wordList>(dict, "outputs");
    const auto keys = dictionaryValue<wordList>(dict, "outputKeys", wordList());
    const auto patches
        = dictionaryValue<wordList>(dict, "outputPatches", wordList());
    if (fields.empty())
    {
        throw std::invalid_argument(
            "FoamNordic closure requires at least one output field."
        );
    }
    if (!keys.empty() && keys.size() != fields.size())
    {
        throw std::invalid_argument(
            "FoamNordic outputKeys must have the same length as outputs."
        );
    }
    if (!patches.empty() && patches.size() != fields.size())
    {
        throw std::invalid_argument(
            "FoamNordic outputPatches must have the same length as outputs."
        );
    }
    std::vector<ClosureOutput> result;
    result.reserve(fields.size());
    std::unordered_set<std::string> unique;
    forAll(fields, index)
    {
        const std::string key(
            keys.empty() ? fields[index].c_str() : keys[index].c_str()
        );
        if (key.empty() || !unique.insert(key).second)
        {
            throw std::invalid_argument(
                "FoamNordic closure output keys must be non-empty and unique."
            );
        }
        const word patch = patches.empty() || patches[index] == "none"
            ? word()
            : patches[index];
        result.push_back({ key, fields[index], patch });
    }
    return result;
}

foamnordic::adapter::ExchangeContract
ClosureHook::contract(
    const std::vector<ClosureInput>& inputs,
    const std::vector<ClosureOutput>& outputs
)
{
    foamnordic::adapter::ExchangeContract result;
    result.inputs.reserve(inputs.size());
    result.outputs.reserve(outputs.size());
    for (const auto& input : inputs)
    {
        result.inputs.push_back(input.key);
    }
    for (const auto& output : outputs)
    {
        result.outputs.push_back(output.key);
    }
    result.validate();
    return result;
}

ClosureHook::ClosureHook(const dictionary& dict)
:
    ClosureHook(dict, word())
{
}

ClosureHook::ClosureHook(
    const dictionary& dict,
    const word& name
) :
    inputs_(readInputs(dict)),
    outputs_(readOutputs(dict)),
    session_(dict, contract(inputs_, outputs_)),
    observation_(FieldProgramObservation::create(dict)),
    program_(name.empty()
        ? dictionaryValue<word>(dict, "profileProgram", "closure") : name)
{
}

bool
ClosureHook::hasInput(const std::string& port) const
{
    return std::ranges::any_of(inputs_, [&](const auto& input)
    {
        return input.key == port;
    });
}

bool
ClosureHook::hasOutput(const std::string& port) const
{
    return std::ranges::any_of(outputs_, [&](const auto& output)
    {
        return output.key == port;
    });
}

ClosureHook::~ClosureHook() noexcept
{
    try
    {
        shutdown();
    }
    catch (...)
    {
        // Destructors must not turn solver teardown into a failure path.
    }
}

std::uint64_t
ClosureHook::invoke(
    const fvMesh& mesh,
    const Time& time
)
{
    return invoke(
        mesh,
        time,
        [](operations::OperationFrame&)
        {
        }
    );
}

std::uint64_t
ClosureHook::invoke(
    const fvMesh& mesh,
    const Time& time,
    const InputBinder& bindInputs
)
{
    return invokeBound(mesh, time, {}, bindInputs);
}

std::uint64_t
ClosureHook::invokeBound(
    const fvMesh& mesh,
    const Time& time,
    const Bindings& bindings,
    const InputBinder& bindInputs
)
{
    if (active_)
    {
        throw std::logic_error("FoamNordic closure hook is already active.");
    }
    active_ = true;
    struct ResetActive
    {
        bool& active;
        ~ResetActive() { active = false; }
    } resetActive{active_};

    const auto prepare = [&](const auto& action)
    {
        if (!bindings.check)
        {
            action();
            return;
        }

        std::exception_ptr failure;
        try
        {
            action();
        }
        catch (...)
        {
            failure = std::current_exception();
        }
        rejectAcrossRanks(failure, "FoamNordic binding failed on another solver rank.");
    };

    operations::OperationFrame frame(mesh);
    auto invocation = session_.begin(mesh, time);
    std::vector<OutputTarget> targets;
    Candidates candidates;
    std::vector<const ClosureInput*> expressions;
    prepare([&]
    {
        if (bindInputs)
        {
            bindInputs(frame);
        }
        for (const auto& input : inputs_)
        {
            if (bindings.input)
            {
                if (auto view = bindings.input(input))
                {
                    view->name = input.key;
                    invocation.provide(std::move(*view));
                    continue;
                }
            }
            if (input.patch.empty())
            {
                if (bindings.check)
                {
                    expressions.push_back(&input);
                }
                else
                {
                    frame.provide(invocation, input.key, input.expression);
                }
            }
            else
            {
                auto view = inputPatchView(
                    mesh,
                    word(input.expression),
                    input.patch,
                    0,
                    0.0
                );
                view.name = input.key;
                invocation.provide(std::move(view));
            }
        }
        targets.reserve(outputs_.size());
        if (bindings.check)
        {
            candidateStorage_.resize(outputs_.size());
            candidates.reserve(outputs_.size());
        }
        for (const auto& output : outputs_)
        {
            auto target = bindings.output ? bindings.output(output) : std::nullopt;
            if (!target)
            {
                if (output.patch.empty())
                {
                    target.emplace(OutputTarget{
                        outputFieldView(mesh, output.field, 0, 0.0),
                        [&mesh, field = output.field]
                        {
                            correctFieldBoundary(mesh, field);
                        }
                    });
                }
                else
                {
                    target.emplace(OutputTarget{
                        outputPatchView(mesh, output.field, output.patch, 0, 0.0),
                        {}
                    });
                }
            }
            auto view = target->view;
            view.name = output.key;
            if (bindings.check)
            {
                view.validate();
                // The exchange checks the scratch buffers. Validate the live
                // destinations here because two ports can bind to the same field.
                const auto begin = reinterpret_cast<std::uintptr_t>(view.bytes.data());
                for (const auto& existing : targets)
                {
                    const auto other = existing.view.bytes;
                    const auto end = reinterpret_cast<std::uintptr_t>(other.data());
                    if (!view.bytes.empty() && !other.empty()
                        && begin < end + other.size()
                        && end < begin + view.bytes.size())
                    {
                        throw std::invalid_argument(
                            "FoamNordic output aliases live storage: " + output.key
                        );
                    }
                }
                auto& candidate = candidateStorage_[targets.size()];
                candidate.resize(view.bytes.size() / sizeof(scalar));
                candidates.emplace(output.key, std::span(candidate));
                view.bytes = std::as_writable_bytes(std::span(candidate));
            }
            invocation.receive(std::move(view));
            targets.push_back(std::move(*target));
        }
    });

    if (bindings.check)
    {
        // A field expression can communicate through processor patches.
        prepare([&]
        {
            for (const auto* input : expressions)
            {
                frame.provide(invocation, input->key, input->expression);
            }
        });
    }

    const auto closureStarted = std::chrono::steady_clock::now();
    std::uint64_t exchangeIndex = 0;
    double closureWait = 0;
    const auto exchange = [&]
    {
        exchangeIndex = invocation.commit();
        closureWait = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - closureStarted
        ).count();
    };
    if (bindings.check)
    {
        std::exception_ptr failure;
        try
        {
            exchange();
            bindings.check(candidates);
            for (const auto& output : outputs_)
            {
                if (!std::ranges::all_of(
                    candidates.at(output.key),
                    [](scalar value) { return std::isfinite(value); }
                ))
                {
                    throw std::invalid_argument(
                        "Non-finite FoamNordic candidate output: " + output.key
                    );
                }
            }
        }
        catch (...)
        {
            failure = std::current_exception();
        }

        // All solver ranks accept their candidates before any live field is
        // assigned or enters a potentially collective boundary correction.
        rejectAcrossRanks(
            failure, "FoamNordic candidate outputs rejected on another solver rank."
        );
        for (std::size_t i = 0; i < targets.size(); ++i)
        {
            const auto destination = targets[i].view.bytes;
            if (!destination.empty())
            {
                std::memcpy(
                    destination.data(),
                    candidates.at(outputs_[i].key).data(),
                    destination.size()
                );
            }
        }
    }
    else
    {
        exchange();
    }
    for (const auto& target : targets)
    {
        if (target.correctBoundary)
        {
            target.correctBoundary();
        }
    }
    if (observation_)
    {
        observation_->publish(
            mesh,
            time,
            exchangeIndex,
            session_.topologyGeneration(),
            closureWait
        );
    }
    return exchangeIndex;
}

void
ClosureHook::shutdown()
{
    if (observation_)
    {
        observation_->shutdown();
        observation_.reset();
    }
    writeSolverTelemetry(program_, session_.profileSnapshot());
    session_.shutdown();
}

} // End namespace foamNordic
} // End namespace Foam
