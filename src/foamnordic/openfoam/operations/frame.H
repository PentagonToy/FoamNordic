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
    Foam::foamNordic::operations::OperationFrame

Description
    Binds OpenFOAM fields to expressions and manages their evaluation
    and assignment within one invocation.
*/
#ifndef Foam_foamNordic_operations_frame_H
#define Foam_foamNordic_operations_frame_H

#include "expression.H"

#include "fvMesh.H"
#include "volFields.H"

#include "foamnordic/backend/adapter/port.hpp"

#include <functional>
#include <string>
#include <unordered_map>
#include <variant>

namespace Foam
{
namespace foamNordic
{
namespace operations
{

using FieldValue = std::variant<
    std::reference_wrapper<const volScalarField>,
    std::reference_wrapper<const volVectorField>,
    std::reference_wrapper<const volTensorField>,
    std::reference_wrapper<const volSymmTensorField>,
    std::reference_wrapper<const volSphericalTensorField>,
    tmp<volScalarField>,
    tmp<volVectorField>,
    tmp<volTensorField>,
    tmp<volSymmTensorField>,
    tmp<volSphericalTensorField>>;

class OperationFrame final
{
    const fvMesh& mesh_;
    std::unordered_map<std::string, FieldValue> fields_;

    [[nodiscard]] FieldValue lookup(const std::string& name) const;
    [[nodiscard]] FieldValue evaluateUnary(const Expression& expression);
    [[nodiscard]] FieldValue evaluateBinary(const Expression& expression);
    [[nodiscard]] FieldValue evaluateTernary(const Expression& expression);
    [[nodiscard]] FieldValue evaluateContraction(const Expression& expression);
    [[nodiscard]] FieldValue evaluateAlgebra(const Expression& expression);
    [[nodiscard]] FieldValue evaluateCoefficient(const Expression& expression);

public:
    explicit OperationFrame(const fvMesh& mesh);

    OperationFrame(const OperationFrame&) = delete;
    OperationFrame& operator=(const OperationFrame&) = delete;

    [[nodiscard]] const FieldValue& evaluate(const Expression& expression);
    [[nodiscard]] const FieldValue& evaluate(const std::string& expression);
    [[nodiscard]] const volScalarField& scalar(const Expression& expression);
    [[nodiscard]] const volScalarField& scalar(const std::string& expression);
    [[nodiscard]] std::string
    snapshot(const Expression& expression, std::size_t index);
    void validateAssignment(const word& name, const Expression& expression);
    void assign(const word& name, const Expression& expression);
    void correctBoundary(const word& name, const Expression& expression);

    void bind(const std::string& name, const volScalarField& value);
    void bind(const std::string& name, const volVectorField& value);
    void bind(const std::string& name, const volTensorField& value);
    void bind(const std::string& name, const volSymmTensorField& value);
    void bind(const std::string& name, const volSphericalTensorField& value);

    [[nodiscard]] foamnordic::fjord::TensorView
    view(const std::string& key, const std::string& expression);

    void provide(
        foamnordic::adapter::FieldInvocation& invocation,
        const std::string& key,
        const std::string& expression
    );
};

} // End namespace operations
} // End namespace foamNordic
} // End namespace Foam

#endif
