#include "support/compare.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sydrix::test {

namespace {
constexpr double kFail = -1.0;
}

double cosine(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size()) {
    return kFail;
  }
  double ab = 0.0;
  double aa = 0.0;
  double bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return kFail;
    }
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  if (aa == 0.0 && bb == 0.0) {
    return 1.0;
  }
  return ab / std::sqrt(aa * bb + 1e-300);
}

double min_row_cosine(std::span<const float> a, std::span<const float> b, size_t width) {
  if (a.size() != b.size() || width == 0 || a.size() % width != 0) {
    return kFail;
  }
  double worst = 1.0;
  for (size_t r = 0; r * width < a.size(); ++r) {
    // cosine() never returns NaN, so std::min cannot swallow a failing row.
    worst = std::min(worst, cosine(a.subspan(r * width, width), b.subspan(r * width, width)));
  }
  return worst;
}

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<float>::infinity();
  }
  float worst = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d)) {
      return std::numeric_limits<float>::infinity();
    }
    worst = std::max(worst, d);
  }
  return worst;
}

}  // namespace sydrix::test
