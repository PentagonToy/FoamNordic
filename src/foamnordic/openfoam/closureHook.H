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

/*
Class
    Foam::foamNordic::ClosureHook

Description
    Resolves declared inputs and invokes a field programme through its
    resident session.
*/
#ifndef Foam_foamNordic_closureHook_H
#define Foam_foamNordic_closureHook_H

#include "fieldProgramSession.H"
#include "fieldProgramObservation.H"

#include "fvMesh.H"
#include "wordList.H"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace Foam
{
namespace foamNordic
{

namespace operations
{
class OperationFrame;
}

struct ClosureInput final
{
    std::string key;
    std::string expression;
    word patch;
};

struct ClosureOutput final
{
    std::string key;
    word field;
    word patch;
};

class ClosureHook final
{
    std::vector<ClosureInput> inputs_;
    std::vector<ClosureOutput> outputs_;
    std::vector<std::vector<scalar>> candidateStorage_;
    FieldProgramSession session_;
    std::unique_ptr<FieldProgramObservation> observation_;
    word program_;
    bool active_{false};
    [[nodiscard]] static std::vector<ClosureInput>
    readInputs(const dictionary& dict);
    [[nodiscard]] static std::vector<ClosureOutput>
    readOutputs(const dictionary& dict);
    [[nodiscard]] static foamnordic::adapter::ExchangeContract contract(
        const std::vector<ClosureInput>& inputs,
        const std::vector<ClosureOutput>& outputs
    );

public:
    using InputBinder = std::function<void(operations::OperationFrame&)>;

    struct OutputTarget final
    {
        foamnordic::fjord::MutableTensorView view;
        std::function<void()> correctBoundary;
    };

    using Candidates = std::unordered_map<std::string, std::span<scalar>>;
    struct Bindings final
    {
        std::function<std::optional<foamnordic::fjord::TensorView>(
            const ClosureInput&
        )> input;
        std::function<std::optional<OutputTarget>(const ClosureOutput&)> output;
        std::function<void(const Candidates&)> check;
    };

    explicit ClosureHook(const dictionary& dict);
    ClosureHook(const dictionary& dict, const word& name);
    [[nodiscard]] bool hasInput(const std::string& port) const;
    [[nodiscard]] bool hasOutput(const std::string& port) const;

    //- Shut down the field programme
    ~ClosureHook() noexcept;

    ClosureHook(const ClosureHook&) = delete;
    ClosureHook& operator=(const ClosureHook&) = delete;

    [[nodiscard]] std::uint64_t invoke(const fvMesh& mesh, const Time& time);
    [[nodiscard]] std::uint64_t
    invoke(const fvMesh& mesh, const Time& time, const InputBinder& bindInputs);

    [[nodiscard]] std::uint64_t invokeBound(
        const fvMesh& mesh,
        const Time& time,
        const Bindings& bindings,
        const InputBinder& bindInputs = {}
    );

    void shutdown();
};

} // End namespace foamNordic
} // End namespace Foam

#endif
