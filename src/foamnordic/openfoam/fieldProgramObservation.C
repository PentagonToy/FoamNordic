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
#include "fieldProgramObservation.H"
#include "foamCompatibility.H"

#include "fieldProgramSession.H"
#include "fieldBridge.H"

#include "IOstreams.H"

#include "foamnordic/fjord/endpoint.hpp"

#include <stdexcept>
#include <chrono>
#include <string>
#include <unordered_set>
#include <utility>

namespace Foam
{
namespace foamNordic
{
namespace
{

foamnordic::adapter::ObservationRetention
retention(
    const dictionary& dict
)
{
    const auto maxRecords = dictionaryValue<label>(dict, "maxRecords", 64);
    const auto maxBytes = dictionaryValue<label>(dict, "maxBytes", 256 * 1024);
    if (maxRecords <= 0 || maxBytes <= 0)
    {
        throw std::invalid_argument(
            "FoamNordic observation maxRecords and maxBytes must be positive."
        );
    }
    const auto overflow = dictionaryValue<word>(dict, "overflow", "dropOldest");
    foamnordic::adapter::ObservationOverflow policy;
    if (overflow == "dropOldest")
    {
        policy = foamnordic::adapter::ObservationOverflow::drop_oldest;
    }
    else if (overflow == "dropNewest")
    {
        policy = foamnordic::adapter::ObservationOverflow::drop_newest;
    }
    else
    {
        throw std::invalid_argument(
            "FoamNordic observation overflow must be "
            "dropOldest or dropNewest."
        );
    }
    return {
        static_cast<std::size_t>(maxRecords),
        static_cast<std::size_t>(maxBytes),
        policy,
    };
}

foamnordic::adapter::CompiledObservationPlan
compilePlan(
    const wordList& fields,
    const dictionary& dict
)
{
    const auto every = dictionaryValue<label>(dict, "every", 1);
    const auto offset = dictionaryValue<label>(dict, "offset", 0);
    if (every <= 0 || offset < 0)
    {
        throw std::invalid_argument(
            "FoamNordic observation every must be "
            "positive and offset non-negative."
        );
    }
    using namespace foamnordic::adapter;
    const dictionary* selections = dict.found("reductions")
        ? &dict.subDict("reductions") : nullptr;
    ObservationPlan declaration;
    std::unordered_set<std::string> unique;
    for (const auto& field : fields)
    {
        const std::string name(field.c_str());
        if (name.empty() || !unique.insert(name).second)
        {
            throw std::invalid_argument(
                "FoamNordic observation fields must be non-empty and unique."
            );
        }
        std::uint32_t reductions = reduce_all;
        if (selections)
        {
            reductions = 0;
            const auto requested = dictionaryValue<wordList>(*selections, field);
            for (const word& reduction : requested)
            {
                if (reduction == "min")
                {
                    reductions |= reduce_min;
                }
                else if (reduction == "max")
                {
                    reductions |= reduce_max;
                }
                else if (reduction == "mean")
                {
                    reductions |= reduce_mean;
                }
                else if (reduction == "l2")
                {
                    reductions |= reduce_l2;
                }
                else
                {
                    throw std::invalid_argument(
                        "Unknown FoamNordic observation reduction: "
                        + std::string(reduction.c_str())
                    );
                }
            }
        }
        declaration.observe(
            name,
            {
                static_cast<std::uint64_t>(every),
                static_cast<std::uint64_t>(offset),
            },
            reductions
        );
    }
    return declaration.compile();
}

} // namespace

FieldProgramObservation::FieldProgramObservation(
    const dictionary& dict
) :
    fields_(dictionaryValue<wordList>(dict, "fields")),
    plan_(compilePlan(fields_, dict))
{
    if (dict.found("path"))
    {
        writer_ = std::make_unique<foamnordic::adapter::ObservationJsonlWriter>(
            resolveRankAddress(dictionaryValue<string>(dict, "path")).c_str(),
            retention(dict)
        );
    }
    else
    {
        publisher_
            = std::make_unique<foamnordic::adapter::ObservationPublisher>(
                foamnordic::fjord::connect(
                    foamnordic::fjord::FjordAddress::parse(
                        resolveRankAddress(
                            dictionaryValue<string>(dict, "address")
                        )
                            .c_str()
                    )
                ),
                retention(dict)
            );
    }
}

std::unique_ptr<FieldProgramObservation>
FieldProgramObservation::create(
    const dictionary& closureDict
)
{
    if (!closureDict.found("observation"))
    {
        return nullptr;
    }
    return std::unique_ptr<FieldProgramObservation>(
        new FieldProgramObservation(closureDict.subDict("observation"))
    );
}

void
FieldProgramObservation::publish(
    const fvMesh& mesh,
    const Time& time,
    std::uint64_t exchangeIndex,
    std::uint64_t topologyGeneration,
    double closureWait
) noexcept
{
    if (!enabled_)
    {
        return;
    }
    try
    {
        const auto started = std::chrono::steady_clock::now();
        foamnordic::adapter::ReadOnlyFieldMap views;
        views.reserve(fields_.size());
        for (const auto& field : fields_)
        {
            auto view = inputFieldView(
                mesh,
                field,
                exchangeIndex,
                static_cast<double>(time.value())
            );
            view.topology_generation = topologyGeneration;
            views.emplace(field.c_str(), std::move(view));
        }
        auto record = plan_.execute(
            exchangeIndex,
            static_cast<double>(time.value()),
            views,
            topologyGeneration
        );
        if (record)
        {
            record->model_wait = closureWait;
            record->evaluate = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - started
            )
                                   .count();
            if (writer_)
            {
                static_cast<void>(writer_->try_publish(std::move(*record)));
            }
            else
            {
                static_cast<void>(publisher_->try_publish(std::move(*record)));
            }
        }
        if (writer_ && !writer_->healthy())
        {
            throw std::runtime_error(writer_->failure());
        }
        if (publisher_ && !publisher_->healthy())
        {
            throw std::runtime_error(publisher_->failure());
        }
    }
    catch (const std::exception& error)
    {
        enabled_ = false;
        Info << "[FoamNordic] Observation disabled: " << error.what() << nl;
        if (writer_)
        {
            writer_->stop();
        }
        if (publisher_)
        {
            publisher_->stop();
        }
    }
}

void
FieldProgramObservation::shutdown() noexcept
{
    enabled_ = false;
    if (publisher_)
    {
        publisher_->stop();
    }
    if (writer_)
    {
        writer_->stop();
    }
}

} // End namespace foamNordic
} // End namespace Foam
