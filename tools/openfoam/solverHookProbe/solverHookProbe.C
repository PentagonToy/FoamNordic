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

#include "foamnordic/openfoam/closureHook.H"
#include "foamnordic/openfoam/fieldBridge.H"
#include "foamnordic/openfoam/solverHook.H"

#include "IOdictionary.H"
#include "Pstream.H"
#include "Time.H"
#include "argList.H"
#include "fvMesh.H"
#include "polyTopoChange.H"

#if __has_include("polyTopoChangeMap.H")
#include "polyTopoChangeMap.H"
#else
#include "mapPolyMesh.H"
#endif

#if __has_include("columnFvMesh.H")
#include "columnFvMesh.H"
#endif

#include <algorithm>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

template<class Values>
bool equal(const Values& values, Foam::scalar expected)
{
    return std::ranges::all_of(values, [&](Foam::scalar value)
    {
        return value == expected;
    });
}

template<class Action>
void expectError(const Action& action, const std::string& text)
{
    try
    {
        action();
    }
    catch (const std::exception& error)
    {
        require(std::string(error.what()).find(text) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected failure: " + text);
}

} // End namespace

int main(int argc, char* argv[])
{
    using namespace Foam;

    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    IOdictionary hooks(IOobject(
        "solverHooks", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE
    ));

    volScalarField temperature(
        IOobject("temperature", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedScalar(dimless, 3.0),
        "zeroGradient"
    );
    temperature.correctBoundaryConditions();
    volScalarField reactionRate(
        IOobject("reactionRate", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedScalar(dimless, -1.0),
        "zeroGradient"
    );
    volScalarField massFraction(
        IOobject("massFraction", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedScalar(dimless, -1.0),
        "zeroGradient"
    );
    volScalarField support(
        IOobject("support", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedScalar(dimless, -1.0),
        "zeroGradient"
    );

    volVectorField wrongLayout(
        IOobject("wrongLayout", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedVector(dimless, Zero)
    );

    label wall = -1;
    forAll(mesh.boundary(), patchi)
    {
        if (mesh.boundary()[patchi].name() == "movingWall")
        {
            wall = patchi;
            break;
        }
    }
    require(wall >= 0, "Test mesh must contain the movingWall patch");

    foamNordic::SolverHook state(mesh, hooks, "state");
    foamNordic::SolverHook reaction(mesh, hooks, "reaction");
    const auto bindState = [&](auto& fields)
    {
        fields.alias("localTemperature", temperature);
        fields.input("wallSample", temperature);
        fields.output("fraction", massFraction);
        fields.output("support", support);
    };
    state.correct(bindState, [&](const auto& candidate)
    {
        require(equal(massFraction.primitiveField(), -1), "Live state was assigned too early");
        require(equal(candidate("fraction"), 6), "Derived input bound to the wrong field");
        require(equal(candidate("support"), 3), "Patch input bound to the wrong field");
        std::ranges::fill(candidate("fraction"), 0.5);
    });
    require(equal(massFraction.primitiveField(), 0.5), "State publication failed");
    require(equal(massFraction.boundaryField()[wall], 0.5), "Whole-field patch was not corrected");
    require(equal(support.primitiveField(), -1), "Patch output overwrote internal cells");
    require(equal(support.boundaryField()[wall], 3), "Support patch was not published");

    reaction.correct();
    require(equal(reactionRate.primitiveField(), 9), "Registry-bound reaction hook failed");

    temperature.primitiveFieldRef() = 4;
    temperature.correctBoundaryConditions();
    expectError([&]
    {
        reaction.correct([&](auto& fields)
        {
            if (Pstream::master())
            {
                fields.input("notAPort", temperature);
            }
        }, [](const auto&) {});
    }, Pstream::master() ? "Unknown model input: notAPort" : "another solver rank");
    require(equal(reactionRate.primitiveField(), 9), "Rank-local failure changed the field");
    require(equal(reactionRate.boundaryField()[wall], 9), "Rank-local failure changed the patch");
    expectError([&]
    {
        reaction.correct([&](auto& fields)
        {
            fields.input("notAPort", temperature);
        });
    }, "Unknown model input: notAPort");
    expectError([&]
    {
        reaction.correct([&](auto& fields)
        {
            fields.output("reactionRate", wrongLayout);
        }, [](const auto&) {});
    }, "committed output does not match its field");
    require(equal(reactionRate.primitiveField(), 9), "Invalid bindings changed the reaction field");

    reaction.correct({}, [](const auto&) {});
    require(equal(reactionRate.primitiveField(), 12), "Reaction hook did not resolve current values");
    reaction.correct([&](auto& fields)
    {
        fields.output("reactionRate", massFraction);
    });
    require(equal(massFraction.primitiveField(), 12), "Replacement output binding was ignored");
    require(equal(reactionRate.primitiveField(), 12), "Replacement wrote the old output");
    massFraction.primitiveFieldRef() = 0.5;
    expectError([&]
    {
        state.correct(bindState, [&](const auto&)
        {
            if (Pstream::master())
            {
                throw std::runtime_error("state outside physical support");
            }
        });
    }, Pstream::master() ? "state outside physical support" : "another solver rank");
    require(equal(massFraction.primitiveField(), 0.5), "Rejected batch changed the species field");
    require(equal(support.boundaryField()[wall], 3), "Rejected batch changed the support patch");

    expectError([&]
    {
        state.correct(bindState, [&](const auto& candidate)
        {
            std::ranges::fill(candidate("fraction"), std::numeric_limits<scalar>::quiet_NaN());
        });
    }, "Non-finite FoamNordic candidate output: fraction");
    require(equal(massFraction.primitiveField(), 0.5), "Non-finite batch changed the species field");

    ++runTime;
    polyTopoChange remap(mesh);
#if __has_include("polyTopoChangeMap.H")
    const auto map = remap.changeMesh(mesh, true, true);
    mesh.topoChange(map());
#else
    const auto map = remap.changeMesh(mesh, false, true, true);
    mesh.updateMesh(map());
#endif
    mesh.setInstance(runTime.name());
    scalarField mappedMassFraction(massFraction.primitiveField());
    const auto* oldStorage = massFraction.primitiveField().cdata();
    massFraction.primitiveFieldRef().transfer(mappedMassFraction);
    require(massFraction.primitiveField().cdata() != oldStorage, "Field storage did not change");
    state.correct(bindState, [](const auto& candidate)
    {
        std::ranges::fill(candidate("fraction"), 0.75);
    });
    require(equal(massFraction.primitiveField(), 0.75), "Valid retry did not publish");
    require(equal(massFraction.boundaryField()[wall], 0.75), "Retry did not correct the patch");
    require(equal(support.boundaryField()[wall], 4), "Valid retry did not publish support");

    foamNordic::ClosureHook boundary(hooks.subDict("boundary"));
    foamNordic::ClosureHook::Bindings boundaryBindings;
    bool invalidLayout = true;
    bool failCorrection = true;
    boundaryBindings.check = [](const auto&) {};
    boundaryBindings.output = [&](const auto&)
    {
        auto view = foamNordic::outputFieldView(reactionRate, word());
        if (invalidLayout && Pstream::master())
        {
            ++view.shape.front();
        }
        return foamNordic::ClosureHook::OutputTarget{
            std::move(view),
            [&]
            {
                if (failCorrection)
                {
                    throw std::runtime_error("injected patch failure");
                }
                reactionRate.correctBoundaryConditions();
            }
        };
    };
    reactionRate.primitiveFieldRef() = -1;
    expectError([&]
    {
        static_cast<void>(boundary.invokeBound(mesh, runTime, boundaryBindings));
    }, Pstream::master() ? "Tensor byte count" : "another solver rank");
    require(equal(reactionRate.primitiveField(), -1), "Rank-local layout failure changed the field");
    invalidLayout = false;
    expectError([&]
    {
        static_cast<void>(boundary.invokeBound(mesh, runTime, boundaryBindings));
    }, "injected patch failure");
    require(equal(reactionRate.primitiveField(), 12), "Patch failure rolled back assignment");
    failCorrection = false;
    static_cast<void>(boundary.invokeBound(mesh, runTime, boundaryBindings));
    require(equal(reactionRate.boundaryField()[wall], 12), "Patch retry did not correct the field");

    Info << "Named solver hooks and staged output: PASS" << endl;
    return 0;
}
