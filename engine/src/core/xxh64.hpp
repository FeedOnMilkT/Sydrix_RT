#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace sydrix::core {

// XXH64 (Yann Collet's xxHash, 64-bit variant), one-shot. Used to verify .sdx tensor checksums
// (sdx-format.md §2.3); must match the xxhash-rust crate used by the converter.
uint64_t xxh64(const void* data, size_t len, uint64_t seed = 0);

// 16 lowercase hex chars, the .sdx header representation.
std::string xxh64_hex(uint64_t hash);

}  // namespace sydrix::core
