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

#include "foamnordic/fjord/rune.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <type_traits>

namespace foamnordic::fjord {
namespace {

template <class Integer>
void append_little(std::span<std::byte> target, std::size_t offset, Integer value) {
    static_assert(std::is_unsigned_v<Integer>);
    for (std::size_t index = 0; index < sizeof(Integer); ++index) {
        target[offset + index] = std::byte((value >> (index * 8U)) & 0xffU);
    }
}

template <class Integer>
[[nodiscard]] Integer read_little(std::span<const std::byte> source, std::size_t offset) {
    static_assert(std::is_unsigned_v<Integer>);
    Integer value = 0;
    for (std::size_t index = 0; index < sizeof(Integer); ++index) {
        value |= static_cast<Integer>(std::to_integer<unsigned char>(source[offset + index]))
                 << (index * 8U);
    }
    return value;
}

void validate_prefix(const RunePrefix& prefix) {
    if (prefix.version != rune_version) {
        throw std::runtime_error("Unsupported Rune protocol version.");
    }
    switch (prefix.kind) {
        case RuneKind::hello:
        case RuneKind::hello_accept:
        case RuneKind::hello_reject:
        case RuneKind::tensor:
        case RuneKind::complete:
        case RuneKind::shutdown:
        case RuneKind::error:
        case RuneKind::shm_offer:
        case RuneKind::shm_ready:
        case RuneKind::ucx_offer:
        case RuneKind::ucx_ready:
        case RuneKind::request:
            break;
        default:
            throw std::runtime_error("Unsupported Rune message kind.");
    }
    if (prefix.peers == 0 || prefix.rank >= prefix.peers) {
        throw std::runtime_error("Rune rank metadata is invalid.");
    }
    if (prefix.kind == RuneKind::tensor) {
        if (element_size(prefix.element) == 0) {
            throw std::runtime_error("Unsupported Rune tensor element type.");
        }
        if (prefix.dimensions == 0 || prefix.dimensions > 16) {
            throw std::runtime_error("Rune tensor dimensions must be between 1 and 16.");
        }
        if (prefix.name_bytes == 0 || prefix.name_bytes > 4096) {
            throw std::runtime_error("Rune tensor name has an invalid length.");
        }
        if (prefix.shape_bytes != static_cast<std::uint32_t>(prefix.dimensions) * 8U) {
            throw std::runtime_error("Rune tensor shape metadata has an invalid length.");
        }
    } else if (prefix.kind == RuneKind::request) {
        if (prefix.flags == 0
            || prefix.name_bytes != 0 || prefix.shape_bytes != 0
            || prefix.dimensions != 0) {
            throw std::runtime_error("Rune request metadata is invalid.");
        }
    } else if ((prefix.kind != RuneKind::shm_offer
                && prefix.kind != RuneKind::ucx_offer
                && prefix.name_bytes != 0)
               || prefix.shape_bytes != 0 || prefix.payload_bytes != 0
               || prefix.dimensions != 0
               || ((prefix.kind == RuneKind::shm_offer
                    || prefix.kind == RuneKind::ucx_offer)
                   && (prefix.name_bytes == 0 || prefix.name_bytes > 4096))) {
        throw std::runtime_error("Rune control messages must not contain tensor data.");
    }
}

}  // namespace

std::array<std::byte, rune_prefix_size> encode_prefix(const RunePrefix& prefix) {
    validate_prefix(prefix);
    std::array<std::byte, rune_prefix_size> bytes{};
    std::copy(rune_mark.begin(), rune_mark.end(), bytes.begin());
    append_little<std::uint16_t>(bytes, 4, prefix.version);
    bytes[6] = std::byte(static_cast<std::uint8_t>(prefix.kind));
    bytes[7] = std::byte(static_cast<std::uint8_t>(prefix.element));
    append_little<std::uint32_t>(bytes, 8, prefix.flags);
    append_little<std::uint16_t>(bytes, 12, prefix.dimensions);
    append_little<std::uint32_t>(bytes, 16, prefix.name_bytes);
    append_little<std::uint32_t>(bytes, 20, prefix.shape_bytes);
    append_little<std::uint64_t>(bytes, 24, prefix.payload_bytes);
    append_little<std::uint64_t>(bytes, 32, prefix.exchange_index);
    append_little<std::uint32_t>(bytes, 40, prefix.rank);
    append_little<std::uint32_t>(bytes, 44, prefix.peers);
    append_little<std::uint64_t>(
        bytes, 48, std::bit_cast<std::uint64_t>(prefix.physical_time));
    append_little<std::uint64_t>(bytes, 56, prefix.session_id);
    append_little<std::uint64_t>(bytes, 64, prefix.maximum_payload);
    append_little<std::uint64_t>(bytes, 72, prefix.solver_time_index);
    append_little<std::uint64_t>(bytes, 80, prefix.topology_generation);
    return bytes;
}

RunePrefix decode_prefix(std::span<const std::byte, rune_prefix_size> bytes) {
    if (!std::equal(rune_mark.begin(), rune_mark.end(), bytes.begin())) {
        throw std::runtime_error("Invalid Rune protocol marker.");
    }
    RunePrefix prefix;
    prefix.version = read_little<std::uint16_t>(bytes, 4);
    prefix.kind = static_cast<RuneKind>(std::to_integer<std::uint8_t>(bytes[6]));
    prefix.element = static_cast<Element>(std::to_integer<std::uint8_t>(bytes[7]));
    prefix.flags = read_little<std::uint32_t>(bytes, 8);
    prefix.dimensions = read_little<std::uint16_t>(bytes, 12);
    prefix.name_bytes = read_little<std::uint32_t>(bytes, 16);
    prefix.shape_bytes = read_little<std::uint32_t>(bytes, 20);
    prefix.payload_bytes = read_little<std::uint64_t>(bytes, 24);
    prefix.exchange_index = read_little<std::uint64_t>(bytes, 32);
    prefix.rank = read_little<std::uint32_t>(bytes, 40);
    prefix.peers = read_little<std::uint32_t>(bytes, 44);
    prefix.physical_time =
        std::bit_cast<double>(read_little<std::uint64_t>(bytes, 48));
    prefix.session_id = read_little<std::uint64_t>(bytes, 56);
    prefix.maximum_payload = read_little<std::uint64_t>(bytes, 64);
    prefix.solver_time_index = read_little<std::uint64_t>(bytes, 72);
    prefix.topology_generation = read_little<std::uint64_t>(bytes, 80);
    validate_prefix(prefix);
    return prefix;
}

std::vector<std::byte> encode_shape(std::span<const std::uint64_t> shape) {
    std::vector<std::byte> bytes(shape.size() * sizeof(std::uint64_t));
    for (std::size_t index = 0; index < shape.size(); ++index) {
        append_little<std::uint64_t>(bytes, index * 8, shape[index]);
    }
    return bytes;
}

std::vector<std::uint64_t> decode_shape(
    std::span<const std::byte> bytes,
    std::uint16_t dimensions) {
    if (bytes.size() != static_cast<std::size_t>(dimensions) * 8) {
        throw std::runtime_error("Rune shape byte count does not match its dimensions.");
    }
    std::vector<std::uint64_t> shape(dimensions);
    for (std::size_t index = 0; index < dimensions; ++index) {
        shape[index] = read_little<std::uint64_t>(bytes, index * 8);
    }
    return shape;
}

}  // namespace foamnordic::fjord
