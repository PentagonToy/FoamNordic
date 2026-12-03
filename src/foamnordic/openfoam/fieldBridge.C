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
#include "fieldBridge.H"
#include "foamCompatibility.H"

#include "volFields.H"
#include "surfaceFields.H"

#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Foam
{
namespace foamNordic
{
namespace
{

foamnordic::fjord::Element
scalarElement()
{
    if constexpr (sizeof(scalar) == sizeof(double))
    {
        return foamnordic::fjord::Element::float64;
    }
    return foamnordic::fjord::Element::float32;
}

template<class Value>
std::vector<std::uint64_t>
fieldShape(
    std::size_t cells
)
{
    constexpr auto components
        = static_cast<std::uint64_t>(pTraits<Value>::nComponents);
    static_assert(sizeof(Value) == components * sizeof(scalar));
    std::vector<std::uint64_t> shape { static_cast<std::uint64_t>(cells) };
    if constexpr (components > 1)
    {
        shape.push_back(components);
    }
    return shape;
}

template<class Value>
foamnordic::fjord::TensorView
makeInputView(
    const word& name,
    const Field<Value>& field,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    return {
        name.c_str(),
        scalarElement(),
        fieldShape<Value>(field.size()),
        std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(field.cdata()),
            static_cast<std::size_t>(field.size()) * sizeof(Value)
        ),
        exchangeIndex,
        physicalTime,
    };
}

template<class Value>
foamnordic::fjord::MutableTensorView
makeOutputView(
    const word& name,
    Field<Value>& field,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    return {
        name.c_str(),
        scalarElement(),
        fieldShape<Value>(field.size()),
        std::span<std::byte>(
            reinterpret_cast<std::byte*>(field.data()),
            static_cast<std::size_t>(field.size()) * sizeof(Value)
        ),
        exchangeIndex,
        physicalTime,
    };
}

template<class FieldType>
bool
contains(
    const fvMesh& mesh,
    const word& name
)
{
    return mesh.foundObject<FieldType>(name);
}

template<class FieldType>
foamnordic::fjord::TensorView
input(
    const fvMesh& mesh,
    const word& name,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    return makeInputView<typename FieldType::value_type>(
        name,
        mesh.lookupObject<FieldType>(name).primitiveField(),
        exchangeIndex,
        physicalTime
    );
}

template<class FieldType>
foamnordic::fjord::MutableTensorView
output(
    const fvMesh& mesh,
    const word& name,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    return makeOutputView<typename FieldType::value_type>(
        name,
        mesh.lookupObjectRef<FieldType>(name).primitiveFieldRef(),
        exchangeIndex,
        physicalTime
    );
}

template<class FieldType>
void
correct(
    const fvMesh& mesh,
    const word& name
)
{
    correctBoundaryConditions(mesh.lookupObjectRef<FieldType>(name));
}

label
patchIndex(
    const fvMesh& mesh,
    const word& patch
)
{
#ifdef FOAMNORDIC_FOUNDATION
    const auto index = mesh.boundary().findIndex(patch);
#else
    const auto index = mesh.boundaryMesh().findPatchID(patch);
#endif
    if (index < 0)
    {
        throw std::invalid_argument(
            "OpenFOAM mesh has no boundary patch named "
            + std::string(patch.c_str()) + '.'
        );
    }
    return index;
}

template<class FieldType>
foamnordic::fjord::TensorView
patchInput(
    const fvMesh& mesh,
    const word& name,
    const word& patch,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    const auto index = patchIndex(mesh, patch);
    return makeInputView<typename FieldType::value_type>(
        name,
        mesh.lookupObject<FieldType>(name).boundaryField()[index],
        exchangeIndex,
        physicalTime
    );
}

template<class FieldType>
foamnordic::fjord::MutableTensorView
patchOutput(
    const fvMesh& mesh,
    const word& name,
    const word& patch,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    const auto index = patchIndex(mesh, patch);
    return makeOutputView<typename FieldType::value_type>(
        name,
        mesh.lookupObjectRef<FieldType>(name).boundaryFieldRef()[index],
        exchangeIndex,
        physicalTime
    );
}

[[noreturn]] void
unsupported(
    const word& name
)
{
    throw std::runtime_error(
        "FoamNordic field is missing or has an unsupported registered type: "
        + std::string(name.c_str())
    );
}

struct ComponentSelection final
{
    word field;
    direction component;
};

std::optional<ComponentSelection>
componentSelection(
    const word& name
)
{
    const std::string value(name.c_str());
    if (value.size() < 3 || value[value.size() - 2] != '.')
    {
        return std::nullopt;
    }
    const auto suffix = value.back();
    if (suffix != 'x' && suffix != 'y' && suffix != 'z')
    {
        return std::nullopt;
    }
    return ComponentSelection {
        word(value.substr(0, value.size() - 2)),
        static_cast<direction>(suffix == 'x' ? 0 : (suffix == 'y' ? 1 : 2)),
    };
}

template<class Operation>
decltype(auto)
withFieldType(
    const fvMesh& mesh,
    const word& name,
    const Operation& operation
)
{
    if (contains<volScalarField>(mesh, name))
    {
        return operation.template operator()<volScalarField>();
    }
    if (contains<volVectorField>(mesh, name))
    {
        return operation.template operator()<volVectorField>();
    }
    if (contains<volSphericalTensorField>(mesh, name))
    {
        return operation.template operator()<volSphericalTensorField>();
    }
    if (contains<volSymmTensorField>(mesh, name))
    {
        return operation.template operator()<volSymmTensorField>();
    }
    if (contains<volTensorField>(mesh, name))
    {
        return operation.template operator()<volTensorField>();
    }
    if (contains<surfaceScalarField>(mesh, name))
    {
        return operation.template operator()<surfaceScalarField>();
    }
    if (contains<surfaceVectorField>(mesh, name))
    {
        return operation.template operator()<surfaceVectorField>();
    }
    if (contains<surfaceSphericalTensorField>(mesh, name))
    {
        return operation.template operator()<surfaceSphericalTensorField>();
    }
    if (contains<surfaceSymmTensorField>(mesh, name))
    {
        return operation.template operator()<surfaceSymmTensorField>();
    }
    if (contains<surfaceTensorField>(mesh, name))
    {
        return operation.template operator()<surfaceTensorField>();
    }
    unsupported(name);
}

} // namespace

foamnordic::fjord::TensorView
inputFieldView(
    const fvMesh& mesh,
    const word& name,
    std::uint64_t exchangeIndex,
    double physicalTime,
    scalarField* scratch
)
{
    if (name == "x" || name == "y" || name == "z")
    {
        if (scratch == nullptr)
        {
            throw std::invalid_argument(
                "FoamNordic coordinate input requires exchange-owned storage"
            );
        }
        const direction component = name == "x" ? 0 : (name == "y" ? 1 : 2);
        const auto& coordinates = mesh.C().primitiveField();
        scratch->setSize(coordinates.size());
        Foam::component(*scratch, coordinates, component);
        return makeInputView(name, *scratch, exchangeIndex, physicalTime);
    }
    if (const auto selected = componentSelection(name))
    {
        if (scratch == nullptr)
        {
            throw std::invalid_argument(
                "FoamNordic component input requires exchange-owned storage"
            );
        }
        if (!contains<volVectorField>(mesh, selected->field))
        {
            unsupported(name);
        }
        const auto& values = mesh.lookupObject<volVectorField>(selected->field)
                                 .primitiveField();
        scratch->setSize(values.size());
        Foam::component(*scratch, values, selected->component);
        return makeInputView(name, *scratch, exchangeIndex, physicalTime);
    }
    return withFieldType(
        mesh,
        name,
        [&]<class FieldType>()
        {
            return input<FieldType>(mesh, name, exchangeIndex, physicalTime);
        }
    );
}

template<class FieldType>
foamnordic::fjord::TensorView
inputFieldView(const FieldType& field, const word& patch)
{
    using Value = typename FieldType::value_type;
    if (patch.empty())
    {
        return makeInputView<Value>(
            field.name(), field.primitiveField(), 0, 0.0
        );
    }
    const auto index = patchIndex(field.mesh(), patch);
    return makeInputView<Value>(
        field.name(), field.boundaryField()[index], 0, 0.0
    );
}

template<class FieldType>
foamnordic::fjord::MutableTensorView
outputFieldView(FieldType& field, const word& patch)
{
    using Value = typename FieldType::value_type;
    if (patch.empty())
    {
        return makeOutputView<Value>(
            field.name(), field.primitiveFieldRef(), 0, 0.0
        );
    }
    const auto index = patchIndex(field.mesh(), patch);
    return makeOutputView<Value>(
        field.name(), field.boundaryFieldRef()[index], 0, 0.0
    );
}

#define FOAMNORDIC_INSTANTIATE_VIEWS(FieldType)                                \
    template foamnordic::fjord::TensorView                                    \
    inputFieldView(const FieldType&, const word&);                            \
    template foamnordic::fjord::MutableTensorView                             \
    outputFieldView(FieldType&, const word&);

FOAMNORDIC_INSTANTIATE_VIEWS(volScalarField)
FOAMNORDIC_INSTANTIATE_VIEWS(volVectorField)
FOAMNORDIC_INSTANTIATE_VIEWS(volSphericalTensorField)
FOAMNORDIC_INSTANTIATE_VIEWS(volSymmTensorField)
FOAMNORDIC_INSTANTIATE_VIEWS(volTensorField)

#undef FOAMNORDIC_INSTANTIATE_VIEWS

foamnordic::fjord::MutableTensorView
outputFieldView(
    const fvMesh& mesh,
    const word& name,
    std::uint64_t exchangeIndex,
    double physicalTime,
    scalarField* scratch
)
{
    if (const auto selected = componentSelection(name))
    {
        if (scratch == nullptr)
        {
            throw std::invalid_argument(
                "FoamNordic component output requires exchange-owned storage"
            );
        }
        if (!contains<volVectorField>(mesh, selected->field))
        {
            unsupported(name);
        }
        // The validated response overwrites every component in this buffer.
        scratch->setSize(
            mesh.lookupObject<volVectorField>(selected->field).size()
        );
        return makeOutputView(name, *scratch, exchangeIndex, physicalTime);
    }
    return withFieldType(
        mesh,
        name,
        [&]<class FieldType>()
        {
            return output<FieldType>(mesh, name, exchangeIndex, physicalTime);
        }
    );
}

foamnordic::fjord::TensorView
inputPatchView(
    const fvMesh& mesh,
    const word& name,
    const word& patch,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    return withFieldType(
        mesh,
        name,
        [&]<class FieldType>()
        {
            return patchInput<FieldType>(
                mesh,
                name,
                patch,
                exchangeIndex,
                physicalTime
            );
        }
    );
}

foamnordic::fjord::MutableTensorView
outputPatchView(
    const fvMesh& mesh,
    const word& name,
    const word& patch,
    std::uint64_t exchangeIndex,
    double physicalTime
)
{
    return withFieldType(
        mesh,
        name,
        [&]<class FieldType>()
        {
            return patchOutput<FieldType>(
                mesh,
                name,
                patch,
                exchangeIndex,
                physicalTime
            );
        }
    );
}

void
correctFieldBoundary(
    const fvMesh& mesh,
    const word& name
)
{
    if (const auto selected = componentSelection(name))
    {
        correct<volVectorField>(mesh, selected->field);
        return;
    }
    withFieldType(
        mesh,
        name,
        [&]<class FieldType>()
        {
            correct<FieldType>(mesh, name);
        }
    );
}

void
commitOutputField(
    const fvMesh& mesh,
    const word& name,
    const scalarField* scratch
)
{
    const auto selected = componentSelection(name);
    if (!selected)
    {
        return;
    }
    if (scratch == nullptr || !contains<volVectorField>(mesh, selected->field))
    {
        unsupported(name);
    }
    mesh.lookupObjectRef<volVectorField>(selected->field)
        .primitiveFieldRef()
        .replace(selected->component, *scratch);
}

} // End namespace foamNordic
} // End namespace Foam
