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
    Foam::functionObjects::fjordExchange

Description
    Executes a field programme at the configured solver stage and validates
    the complete response before assigning output fields.
*/
#ifndef Foam_functionObjects_fjordExchange_H
#define Foam_functionObjects_fjordExchange_H

#include "fvMeshFunctionObject.H"
#include "scalarField.H"
#include "wordList.H"
#include "fieldProgramSession.H"
#include "nativeAlgebraMonitor.H"
#include "operations/expression.H"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foamnordic::adapter
{
class AtomicFieldExchange;
class ExchangeSequence;
}

namespace foamnordic::fjord
{
class Harbor;
}

namespace Foam
{
namespace foamNordic
{
class FieldProgramObservation;
} // End namespace foamNordic
} // End namespace Foam

namespace Foam
{
namespace functionObjects
{

class fjordExchange final : public fvMeshFunctionObject
{
    wordList inputKeys_;
    wordList inputs_;
    wordList inputPatches_;
    wordList outputKeys_;
    wordList outputs_;
    wordList outputPatches_;
    string address_;
    bool sharedMemory_ { true };
    bool ucx_ { false };
    std::uint64_t sessionId_ { 1 };
    std::uint64_t profileEvery_ { 0 };
    bool nativeAlgebra_ { false };
    std::vector<foamNordic::operations::Expression> outputExpressions_;
    std::unique_ptr<foamnordic::fjord::Harbor> harbor_;
    std::unique_ptr<foamnordic::adapter::AtomicFieldExchange> exchange_;
    std::unique_ptr<foamnordic::adapter::ExchangeSequence> sequence_;
    std::unique_ptr<foamNordic::FieldProgramObservation> observation_;
    std::unique_ptr<foamNordic::NativeAlgebraMonitor> nativeMonitor_;
    std::vector<scalarField> inputScratch_;
    std::vector<scalarField> outputScratch_;
    foamNordic::MeshTopologySequence topology_;

    enum class Stage
    {
        timeStepStart,
        outerCorrector,
        pressureCorrected,
        timeStepEnd
    };
    Stage stage_ { Stage::timeStepStart };

    void connectPeer();
    bool exchange();

public:
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winconsistent-missing-override"
#endif
    TypeName("foamNordicExchange");
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

    fjordExchange(
        const word& name,
        const Time& runTime,
        const dictionary& dict
    );

    //- Release the exchange and observation connections
    ~fjordExchange() override;

    fjordExchange(const fjordExchange&) = delete;
    void operator=(const fjordExchange&) = delete;

    bool read(const dictionary& dict) override;
#ifdef FOAMNORDIC_FOUNDATION
    wordList fields() const override;
    bool
    executeAtStart() const override
    {
        return false;
    }
#endif
    bool execute() override;
    bool write() override;
#ifdef FOAMNORDIC_FOUNDATION
    void topoChange(const polyTopoChangeMap&) override;
    void mapMesh(const polyMeshMap&) override;
    void distribute(const polyDistributionMap&) override;
#else
    void updateMesh(const mapPolyMesh&) override;
#endif
};

} // End namespace functionObjects
} // End namespace Foam

#endif
