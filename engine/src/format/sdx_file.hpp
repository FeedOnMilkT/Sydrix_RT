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
enum class SdxDtype : uint8_t { kF32, kF16, kQ8G128, kQ4G64, kQ8_0, kQ4K, kQ6K };

// Plane layout of a quantized dtype (sdx-format.md §2.4): every row is cut into groups of
// `group` weights and each group contributes `bytes[i]` bytes to plane i. Plane 0 starts at
// offset 0, plane i + 1 at the 256-aligned end of plane i. count == 0 for f32 / f16.
struct SdxPlanes {
  uint32_t group = 0;
  uint32_t count = 0;
  uint32_t bytes[4] = {};
};

constexpr SdxPlanes planes_of(SdxDtype d) {
  switch (d) {
    case SdxDtype::kQ8_0:
      return {32, 2, {32, 2}};  // qs, scales
    case SdxDtype::kQ4K:
      return {256, 3, {128, 12, 4}};  // qs, scales (6-bit packed), dm (d, dmin)
    case SdxDtype::kQ6K:
      return {256, 4, {128, 64, 16, 2}};  // ql, qh, scales (int8), d
    case SdxDtype::kQ8G128:
      return {128, 2, {128, 2}};  // qs, scales
    case SdxDtype::kQ4G64:
      return {64, 3, {32, 2, 2}};  // qs, scales, biases
    default:
      return {};
  }
}

// Byte offset of plane `plane` (< planes_of(d).count) inside a quantized tensor of `elements`
// weights (rows * cols; rows are whole groups). No overflow checks: use it on tensors that
// passed tensor_bytes().
constexpr uint64_t plane_offset(SdxDtype d, uint64_t elements, uint32_t plane) {
  const SdxPlanes p = planes_of(d);
  const uint64_t groups = elements / p.group;
  uint64_t off = 0;
  for (uint32_t i = 0; i < plane; ++i) {
    off = align_up(off + groups * p.bytes[i], kSdxTensorAlignment);
  }
  return off;
}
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
