#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace sydrix::format {

// Fixed preamble of a .sdx file, see docs/specs/sdx-format.md.
inline constexpr char kSdxMagic[4] = {'S', 'Y', 'D', 'X'};
inline constexpr uint32_t kSdxFormatVersion = 1;
inline constexpr uint64_t kSdxPreambleBytes = 16;     // magic(4) + version(4) + header_len(8)
inline constexpr uint64_t kSdxDataAlignment = 65536;  // data blob starts on a 64 KiB boundary
inline constexpr uint64_t kSdxTensorAlignment = 256;  // tensor offsets and in-tensor planes

struct SdxFileInfo {
  uint32_t format_version = 0;
  uint64_t header_bytes = 0;
  uint64_t data_offset = 0;
  uint64_t file_bytes = 0;
};

constexpr uint64_t align_up(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Validates the preamble and the size invariants only (cheap; used by sdx_inspect_file).
Result<SdxFileInfo> inspect_sdx(const std::filesystem::path& path);

// sdx-format.md §2.4.
enum class SdxDtype : uint8_t { kF32, kF16, kQ8G128, kQ4G64 };
enum class SdxLayout : uint8_t { kRowMajor };

std::optional<SdxDtype> parse_dtype(std::string_view name);
std::optional<SdxLayout> parse_layout(std::string_view name);

// Byte size of a tensor stored as `dtype` / row_major with logical `shape` (sdx-format.md §2.4).
// Fails with kFormat when the rank or divisibility rules are violated or the size overflows.
Result<uint64_t> tensor_bytes(SdxDtype dtype, std::span<const uint64_t> shape);

struct SdxTensor {
  std::string name;
  SdxDtype dtype = SdxDtype::kF32;
  SdxLayout layout = SdxLayout::kRowMajor;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;  // relative to SdxFileInfo::data_offset
  uint64_t bytes = 0;
  std::string xxh64;  // 16 lowercase hex chars; verified only on request (not here)
};

struct SdxHeader {
  SdxFileInfo file;
  std::string model_id;
  nlohmann::json arch;             // object; validated later against arch-descriptor.md §6
  std::vector<SdxTensor> tensors;  // ascending offset, non-overlapping
};

// Preamble + JSON header, with the format-level checks of sdx-format.md §2.6 (1–3).
Result<SdxHeader> read_sdx_header(const std::filesystem::path& path);

}  // namespace sydrix::format
