#pragma once

#include <cstdint>
#include <filesystem>

#include "core/status.hpp"

namespace sydrix::format {

// Fixed preamble of a .sdx file, see docs/specs/sdx-format.md.
inline constexpr char kSdxMagic[4] = {'S', 'Y', 'D', 'X'};
inline constexpr uint32_t kSdxFormatVersion = 1;
inline constexpr uint64_t kSdxPreambleBytes = 16;     // magic(4) + version(4) + header_len(8)
inline constexpr uint64_t kSdxDataAlignment = 65536;  // data blob starts on a 64 KiB boundary

struct SdxFileInfo {
  uint32_t format_version = 0;
  uint64_t header_bytes = 0;
  uint64_t data_offset = 0;
  uint64_t file_bytes = 0;
};

constexpr uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Validates the preamble and the size invariants. Does not parse the JSON header yet (P1).
Result<SdxFileInfo> inspect_sdx(const std::filesystem::path& path);

}  // namespace sydrix::format
