#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace sydrix::format {

// Every per-dtype fact of the engine lives in kDtypes below (ADR-005 A): the .sdx name, element
// or plane layout (sdx-format.md §2.4) and whether GPU matrix kernels exist. Adding a dtype = one
// table row + its embed / matmul kernels (named k_embed_<name> / k_matmul_<name>) + its CPU
// reference dequantizer in engine/tests/reference. The Rust twin is sydrix_format::sdx::Dtype.
enum class SdxDtype : uint8_t { kF32, kF16, kQ8G128, kQ4G64, kQ8_0, kQ4K, kQ6K };
inline constexpr size_t kDtypeCount = 7;

// Plane layout of a quantized dtype: every row is cut into groups of `group` weights and each
// group contributes `bytes[i]` bytes to plane i. Plane 0 starts at offset 0, plane i + 1 at the
// 256-aligned end of plane i. count == 0 for f32 / f16.
struct SdxPlanes {
  uint32_t group = 0;
  uint32_t count = 0;
  uint32_t bytes[4] = {};
};

struct DtypeTraits {
  SdxDtype id;
  std::string_view name;  // as written in the .sdx header
  uint32_t elem_bytes;    // f32 / f16; 0 for quantized dtypes
  SdxPlanes planes;       // quantized dtypes only
  bool matrix_kernels;    // GPU k_embed_<name> / k_matmul_<name> exist (2-D weights allowed)
};

inline constexpr std::array<DtypeTraits, kDtypeCount> kDtypes = {{
    {SdxDtype::kF32, "f32", 4, {}, false},
    {SdxDtype::kF16, "f16", 2, {}, true},
    {SdxDtype::kQ8G128, "q8g128", 0, {128, 2, {128, 2}}, false},    // qs, scales
    {SdxDtype::kQ4G64, "q4g64", 0, {64, 3, {32, 2, 2}}, false},     // qs, scales, biases
    {SdxDtype::kQ8_0, "q8_0", 0, {32, 2, {32, 2}}, true},           // qs, scales
    {SdxDtype::kQ4K, "q4_k", 0, {256, 3, {128, 12, 4}}, true},      // qs, scales (6-bit), dm
    {SdxDtype::kQ6K, "q6_k", 0, {256, 4, {128, 64, 16, 2}}, true},  // ql, qh, scales, d
}};

constexpr bool table_matches_enum() {
  for (size_t i = 0; i < kDtypes.size(); ++i) {
    if (static_cast<size_t>(kDtypes[i].id) != i) {
      return false;
    }
  }
  return true;
}
static_assert(table_matches_enum(), "kDtypes rows must follow SdxDtype order");

constexpr const DtypeTraits& traits(SdxDtype d) { return kDtypes[static_cast<size_t>(d)]; }
constexpr size_t index_of(SdxDtype d) { return static_cast<size_t>(d); }
constexpr SdxPlanes planes_of(SdxDtype d) { return traits(d).planes; }

constexpr std::optional<SdxDtype> parse_dtype(std::string_view name) {
  for (const auto& t : kDtypes) {
    if (t.name == name) {
      return t.id;
    }
  }
  return std::nullopt;
}

}  // namespace sydrix::format
