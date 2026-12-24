#include "blocks/ffn/dense_swiglu.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

#include "blocks/params.hpp"

namespace sydrix::blocks {

Result<DenseSwigluParams> parse_dense_swiglu(const core::SubBlockDesc& ffn) {
  if (auto st = check_keys(ffn.params, {"kind", "intermediate"}, "dense_swiglu"); !st.is_ok()) {
    return st;
  }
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

BlockFootprint DenseSwigluBlock::footprint() const { return {}; }

struct DenseSwigluBlock::Layout {
  backends::metal::BufView gate_up;  // [rows, 2 * intermediate], gate | up
  backends::metal::BufView act;      // [rows, intermediate]
};

DenseSwigluBlock::Layout DenseSwigluBlock::layout(uint32_t rows, Regions& scratch) const {
  Layout l;
  l.gate_up = scratch.take_f32(2ULL * rows * p_.intermediate);
  l.act = scratch.take_f32(uint64_t{rows} * p_.intermediate);
  return l;
}

uint64_t DenseSwigluBlock::scratch_bytes(uint32_t rows) const {
  Regions counted;
  static_cast<void>(layout(rows, counted));
  return counted.bytes();
}

Status DenseSwigluBlock::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "ffn.";
  if (auto st = binder.matrix(prefix + "gate_up", 2ULL * p_.intermediate, hidden_, w_.gate_up);
      !st.is_ok()) {
    return st;
  }
  return binder.matrix(prefix + "down", hidden_, p_.intermediate, w_.down);
}

void DenseSwigluBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  const uint32_t inter = p_.intermediate;
  Regions scratch(io.scratch);
  const auto [gate_up, act] = layout(io.rows, scratch);
  product(ops, io, io.in, w_.gate_up, gate_up, 2 * inter, hidden_);
  ops.swiglu(gate_up, act, io.rows, inter);
  product(ops, io, act, w_.down, io.out, hidden_, inter);
}

Result<std::unique_ptr<Block>> DenseSwigluBlock::without_last_units(uint32_t units,
                                                                    WeightBinder& binder) const {
  const uint32_t inter = p_.intermediate;
  if (units == inter) {
    return std::unique_ptr<Block>();
  }
  if (units == 0 || units > inter) {
    return Status(Code::kInvalidArgument, "dense_swiglu: cannot give away " +
                                              std::to_string(units) + " of " +
                                              std::to_string(inter) + " units");
  }
  const uint32_t keep = inter - units;
  // `down` is read up to column `keep`, which must end a quantization group (and a float4).
  for (const auto& part : w_.down.parts) {
    if (keep % std::max(4U, format::planes_of(part.w.dtype).group) != 0) {
      return Status(Code::kUnsupported, "dense_swiglu: a split at unit " + std::to_string(keep) +
                                            " cuts a quantization group");
    }
  }
  std::unique_ptr<DenseSwigluBlock> share(new DenseSwigluBlock({keep}, hidden_));
  auto& w = share->w_;
  format::append_rows(w_.gate_up, hidden_, 0, keep, 0, w.gate_up);
  format::append_rows(w_.gate_up, hidden_, inter, keep, keep, w.gate_up);
  binder.window(2ULL * keep, hidden_, w.gate_up);
  format::append_rows(w_.down, inter, 0, hidden_, 0, w.down);
  binder.window(hidden_, keep, w.down);
  return std::unique_ptr<Block>(std::move(share));
}

}  // namespace sydrix::blocks
