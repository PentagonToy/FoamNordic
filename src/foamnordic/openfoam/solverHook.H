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

#ifndef Foam_foamNordic_solverHook_H
#define Foam_foamNordic_solverHook_H

#include "volFields.H"
#include "word.H"

#include <functional>
#include <memory>
#include <span>
#include <variant>

namespace Foam
{
namespace foamNordic
{

//- Invoke one named model at a solver-owned correction point.
class SolverHook final
{
    class State;

    std::unique_ptr<State> state_;

public:
    class Fields final
    {
        friend class SolverHook;

        using Input = std::variant
        <
            const volScalarField*,
            const volVectorField*,
            const volSphericalTensorField*,
            const volSymmTensorField*,
            const volTensorField*
        >;
        using Output = std::variant
        <
            volScalarField*,
            volVectorField*,
            volSphericalTensorField*,
            volSymmTensorField*,
            volTensorField*
        >;

        class Bindings;
        Bindings& bindings_;

        explicit Fields(Bindings& bindings) : bindings_(bindings) {}

        void bindInput(const word& port, Input field);
        void bindOutput(const word& port, Output field);
        void bindAlias(const word& name, Input field);

    public:
        Fields(const Fields&) = delete;
        Fields& operator=(const Fields&) = delete;

        //- Supply a volume field for a logical model input in this call
        template<class Field>
        void input(const word& port, const Field& field)
        {
            bindInput(port, &field);
        }

        template<class Field>
        void input(const word&, const Field&&) = delete;

        //- Supply a field name used inside a configured input expression
        template<class Field>
        void alias(const word& name, const Field& field)
        {
            bindAlias(name, &field);
        }

        template<class Field>
        void alias(const word&, const Field&&) = delete;

        //- Supply a writable volume field for a logical model output
        template<class Field>
        void output(const word& port, Field& field)
        {
            bindOutput(port, &field);
        }
    };

    //- Access staged values by logical port during a solver check.
    //  Components of vector and tensor fields are contiguous per cell.
    using Candidate = std::function<std::span<scalar>(const word&)>;
    using Bind = std::function<void(Fields&)>;
    using Check = std::function<void(const Candidate&)>;

    //- Read the model contract and runtime settings from the named subdictionary.
    SolverHook(const fvMesh& mesh, const dictionary& hooks, const word& name);
    ~SolverHook() noexcept;

    SolverHook(const SolverHook&) = delete;
    SolverHook& operator=(const SolverHook&) = delete;

    //- Use configured registry bindings, with optional per-call overrides.
    //  A check may edit candidate values or throw to reject the whole batch.
    //  Keep supplied fields and mesh storage alive and unchanged until return.
    void correct(const Bind& bind = {}, const Check& check = {});
};

} // End namespace foamNordic
} // End namespace Foam

#endif
