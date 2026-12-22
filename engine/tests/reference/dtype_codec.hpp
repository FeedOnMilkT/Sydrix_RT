#pragma once
// Test-side codec per engine dtype (ADR-005 A′ ①): the CPU reference dequantizer and the test-model
// quantizer of a dtype sit in one row, reached as codec(dtype) like format::traits(dtype). The
// reference math is the GGML one over the .sdx planes (sdx-format.md §2.4).
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "format/dtype.hpp"

namespace sydrix::test {

// One tensor as stored in a .sdx file. Quantized planes start at
// format::plane_offset(dtype, n, plane); f32 / f16 take their element count from `bytes`.
struct StoredTensor {
  format::SdxDtype dtype;
  const uint8_t* data;  // first byte of the tensor (plane 0)
  uint64_t bytes;       // stored size, including plane padding
  size_t n;             // element count (quantized dtypes: whole groups)
};

struct DtypeCodec {
  format::SdxDtype id;  // the kDtypes row this codec belongs to (checked at compile time)
  std::vector<float> (*dequant_row)(const StoredTensor& t);
  // One byte vector per plane, in plane order. values.size() is a whole number of groups.
  std::vector<std::vector<uint8_t>> (*quantize_row)(std::span<const float> values);
};

const DtypeCodec& codec(format::SdxDtype d);

}  // namespace sydrix::test
