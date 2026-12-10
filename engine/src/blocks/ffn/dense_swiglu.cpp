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
  return DenseSwigluParams{static_cast<uint32_t>(it->get<int64_t>())};
}

void dense_swiglu_tensors(const DenseSwigluParams& p, uint32_t hidden, uint32_t layer,
                          std::vector<TensorRequirement>& out) {
  const std::string prefix = "layers." + std::to_string(layer) + ".ffn.";
  out.push_back({prefix + "gate_up", {2ULL * p.intermediate, hidden}});
  out.push_back({prefix + "down", {hidden, p.intermediate}});
}

}  // namespace sydrix::blocks
