// clang-format off
/*
 *  ___ __   __  __ __   __  _  __  ___ __  _  ___
 * | __/__\ /  \|  V  | |  \| |/__\| _ \ _\| |/ _/
 * | _| \/ | /\ | \_/ | | | ' | \/ | v / v | | \__
 * |_| \__/|_||_|_| |_| |_|\__|\__/|_|_\__/|_|\__/
 *
 * FoamNordic
 */
// clang-format on

#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "foamnordic/fjord/tensor.hpp"

namespace foamnordic::adapter {

struct FieldTransform {
    std::vector<double> scale{1.0};
    std::vector<double> bias{0.0};
    double lower{-std::numeric_limits<double>::infinity()};
    double upper{std::numeric_limits<double>::infinity()};

    void validate(std::uint64_t components) const;
    [[nodiscard]] bool is_identity(std::uint64_t components) const;
    void apply(fjord::TensorView source, fjord::MutableTensorView destination) const;
    void apply_in_place(fjord::MutableTensorView field) const;
};

enum Reduction : std::uint32_t {
    reduce_min = 1U,
    reduce_max = 2U,
    reduce_mean = 4U,
    reduce_l2 = 8U,
    reduce_all = reduce_min | reduce_max | reduce_mean | reduce_l2,
};

struct FieldStatistics {
    double minimum{0.0};
    double maximum{0.0};
    double mean{0.0};
    std::uint64_t count{0};
    double l2{0.0};
};

[[nodiscard]] std::uint64_t field_components(const fjord::TensorView& field);
[[nodiscard]] FieldStatistics statistics(
    const fjord::TensorView& field, std::uint32_t reductions = reduce_all);

}  // namespace foamnordic::adapter
