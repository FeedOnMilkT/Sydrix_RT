#include "backends/metal/chip_profile.hpp"

#include <algorithm>

#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

// Adding a chip = one row with what `scripts/dev tune-gpu` prints there (docs/dev/extending.md).
constexpr std::array kTunedChips = {
    // docs/kb/decisions/bench-p2-gpu-m2pro.md
    TunedChip{"apple-m2-pro-16gc", ChipProfile{}},
};

// "apple-m2-pro-16gc" -> "apple-m2-pro"
std::string_view without_core_count(std::string_view id) { return id.substr(0, id.rfind('-')); }

}  // namespace

std::span<const TunedChip> tuned_chips() { return kTunedChips; }

ChipProfileMatch find_chip_profile(std::string_view chip_id) {
  const auto by_id = std::ranges::find(kTunedChips, chip_id, &TunedChip::id);
  if (by_id != kTunedChips.end()) {
    return {by_id->profile, by_id->id, true};
  }
  const auto sibling = std::ranges::find_if(kTunedChips, [&](const TunedChip& c) {
    return without_core_count(c.id) == without_core_count(chip_id);
  });
  const TunedChip& base = sibling != kTunedChips.end() ? *sibling : kTunedChips.front();
  return {base.profile, base.id, false};
}

Status validate(const ChipProfile& p) {
  const auto invalid = [](const std::string& what) {
    return Status(Code::kInvalidArgument, "ChipProfile: " + what);
  };
  for (const auto& t : format::kDtypes) {
    const auto& g = p.gemv[format::index_of(t.id)];
    if (g.rows_per_sg == 0 || g.rows_per_sg > SDX_GEMV_MAX_ROWS || g.sgs_per_tg == 0 ||
        g.narrow_rows_per_sg > SDX_GEMV_MAX_ROWS) {
      return invalid("gemv shape out of range for " + std::string(t.name));
    }
    if (p.gemm_min_rows[format::index_of(t.id)] == 0) {
      return invalid("gemm_min_rows is 0 for " + std::string(t.name));
    }
  }
  if (p.moe_sort_min_rows == 0) {
    return invalid("moe_sort_min_rows is 0");
  }
  if (p.elementwise_threads == 0) {
    return invalid("elementwise_threads is 0");
  }
  if (p.attention_decode_keys_per_sg == 0 || p.attention_decode_min_sgs == 0 ||
      p.attention_decode_min_sgs > p.attention_decode_max_sgs) {
    return invalid("attention_decode_* out of range");
  }
  if (p.attention_matrix_sgs == 0) {
    return invalid("attention_matrix_sgs is 0");
  }
  return Status::ok();
}

}  // namespace sydrix::backends::metal
