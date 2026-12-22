#include "blocks/ffn/dense_swiglu.hpp"

#include <limits>
#include <string>

namespace sydrix::blocks {

Result<DenseSwigluParams> parse_dense_swiglu(const core::SubBlockDesc& ffn) {
  const auto it = ffn.params.find("intermediate");
  if (it == ffn.params.end() || !it->is_number_integer() || it->get<int64_t>() <= 0 ||
      it->get<int64_t>() > std::numeric_limits<uint32_t>::max()) {
    return Status(Code::kFormat, "dense_swiglu: intermediate must be a positive integer");
  }
  const auto inter = static_cast<uint32_t>(it->get<int64_t>());
  // Limit of the current matmul kernels (down reads its rows in float4s).
  if (inter % 4 != 0) {
    return Status(Code::kUnsupported,
                  "dense_swiglu: intermediate must be a multiple of 4 for the matmul kernels");
  }
  return DenseSwigluParams{inter};
}

Result<std::unique_ptr<Block>> DenseSwigluBlock::create(const core::SubBlockDesc& desc,
                                                        const core::ArchDescriptor& arch) {
  auto p = parse_dense_swiglu(desc);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new DenseSwigluBlock(p.value(), arch.hidden));
}

BlockFootprint DenseSwigluBlock::footprint() const {
  // gate | up rows, then the activation rows.
  return {.scratch_bytes_per_row = 3ULL * p_.intermediate * sizeof(float)};
}

Status DenseSwigluBlock::bind(WeightBinder& binder, uint32_t layer) {
  const std::string prefix = "layers." + std::to_string(layer) + ".ffn.";
  if (auto st = binder.matrix(prefix + "gate_up", 2ULL * p_.intermediate, hidden_, w_.gate_up);
      !st.is_ok()) {
    return st;
  }
  return binder.matrix(prefix + "down", hidden_, p_.intermediate, w_.down);
}

void DenseSwigluBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  const uint32_t inter = p_.intermediate;
  const auto gate_up = io.scratch;
  const auto act = io.scratch.f32_at(2ULL * io.rows * inter);
  ops.matmul(io.in, w_.gate_up, gate_up, io.rows, 2 * inter, hidden_);
  ops.swiglu(gate_up, act, io.rows, inter);
  ops.matmul(act, w_.down, io.out, io.rows, hidden_, inter);
}

}  // namespace sydrix::blocks
