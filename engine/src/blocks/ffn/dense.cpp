#include "blocks/ffn/dense.hpp"

#include <algorithm>
#include <string>

#include "blocks/params.hpp"

namespace sydrix::blocks {

Result<DenseParams> parse_dense(const core::SubBlockDesc& ffn) {
  DenseParams p;
  if (auto st = check_keys(ffn.params, {"kind", "intermediate", "activation"}, "dense");
      !st.is_ok()) {
    return st;
  }
  if (!read_u32(ffn.params, "intermediate", p.intermediate)) {
    return Status(Code::kFormat, "dense: intermediate must be a positive integer");
  }
  const auto activation = ffn.params.find("activation");
  if (activation == ffn.params.end() || *activation != "relu2") {
    return Status(Code::kUnsupported, "dense: the only activation is \"relu2\"");
  }
  // Limit of the current matmul kernels (down reads its rows in float4s).
  if (p.intermediate % 4 != 0) {
    return Status(Code::kUnsupported,
                  "dense: intermediate must be a multiple of 4 for the matmul kernels");
  }
  return p;
}

Result<std::unique_ptr<Block>> DenseBlock::create(const core::SubBlockDesc& desc,
                                                  const core::ArchDescriptor& arch) {
  auto p = parse_dense(desc);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new DenseBlock(p.value(), arch.hidden));
}

struct DenseBlock::Layout {
  backends::metal::BufView up;   // [rows, intermediate]
  backends::metal::BufView act;  // the same; the same place, too, where that has the same format
};

DenseBlock::Layout DenseBlock::layout(uint32_t rows, Regions& scratch) const {
  const uint64_t values = uint64_t{rows} * p_.intermediate;
  Layout l;
  l.up = scratch.take_f32(values);
  l.act = rows > backends::metal::MetalOps::kHalfInputRows ? l.up : scratch.take_f32(values);
  return l;
}

uint64_t DenseBlock::scratch_bytes(uint32_t rows) const {
  uint64_t most = 0;
  for (const uint32_t r : {rows, std::min(rows, backends::metal::MetalOps::kHalfInputRows)}) {
    Regions counted;
    static_cast<void>(layout(r, counted));
    most = std::max(most, counted.bytes());
  }
  return most;
}

Status DenseBlock::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "ffn.";
  if (auto st = binder.matrix(prefix + "up", p_.intermediate, hidden_, w_.up); !st.is_ok()) {
    return st;
  }
  return binder.matrix(prefix + "down", hidden_, p_.intermediate, w_.down);
}

void DenseBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  Regions scratch(io.scratch);
  const auto [up, act] = layout(io.rows, scratch);
  product(ops, io, io.in, w_.up, up, p_.intermediate, hidden_);
  ops.relu2(up, act, io.rows, p_.intermediate);
  product(ops, io, act, w_.down, io.out, hidden_, p_.intermediate);
}

}  // namespace sydrix::blocks
