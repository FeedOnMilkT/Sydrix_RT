// CPU-only tests of the comparison helpers every oracle test relies on: they must fail closed on
// NaN, infinity and size mismatches instead of reporting a harmless-looking number.
#include <cmath>
#include <limits>
#include <vector>

#include "support/compare.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::test::cosine;
using sydrix::test::max_abs_diff;
using sydrix::test::min_row_cosine;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

}  // namespace

TEST_CASE("compare: cosine on normal, zero and mismatched vectors") {
  const std::vector<float> a = {1.0F, 2.0F, 3.0F};
  CHECK(std::fabs(cosine(a, a) - 1.0) < 1e-12);
  const std::vector<float> neg = {-1.0F, -2.0F, -3.0F};
  CHECK(std::fabs(cosine(a, neg) + 1.0) < 1e-12);
  const std::vector<float> x = {1.0F, 0.0F};
  const std::vector<float> y = {0.0F, 1.0F};
  CHECK(std::fabs(cosine(x, y)) < 1e-12);
  const std::vector<float> zero(3, 0.0F);
  CHECK(cosine(zero, zero) == 1.0);  // two zero vectors are identical
  CHECK(std::fabs(cosine(zero, a)) < 1e-12);
  CHECK(cosine(std::vector<float>{}, std::vector<float>{}) == 1.0);
  CHECK(cosine(a, std::vector<float>{1.0F, 2.0F}) < 0.0);  // size mismatch
}

TEST_CASE("compare: cosine fails on NaN and infinity") {
  const std::vector<float> a = {1.0F, 2.0F, 3.0F};
  CHECK(cosine(a, std::vector<float>{1.0F, kNan, 3.0F}) < 0.0);
  CHECK(cosine(std::vector<float>{kNan, 2.0F, 3.0F}, a) < 0.0);
  CHECK(cosine(std::vector<float>{kNan, kNan, kNan}, std::vector<float>{kNan, kNan, kNan}) < 0.0);
  CHECK(cosine(a, std::vector<float>{1.0F, kInf, 3.0F}) < 0.0);
  CHECK(cosine(std::vector<float>{kInf, kInf, kInf}, std::vector<float>{kInf, kInf, kInf}) < 0.0);
}

TEST_CASE("compare: min_row_cosine finds the worst row and never drops a NaN") {
  const std::vector<float> a = {1, 0, 0, 1, 1, 1};  // 3 rows of width 2
  CHECK(min_row_cosine(a, a, 2) > 0.999999);
  std::vector<float> b = a;
  b[2] = 1.0F;  // row 1 becomes (1, 1): cosine with (0, 1) is 1/sqrt(2)
  CHECK(std::fabs(min_row_cosine(a, b, 2) - std::sqrt(0.5)) < 1e-12);
  b = a;
  b[5] = kNan;  // last row only
  CHECK(min_row_cosine(a, b, 2) < 0.0);
  b = a;
  b[0] = kNan;  // first row only
  CHECK(min_row_cosine(a, b, 2) < 0.0);
  const std::vector<float> all_nan(a.size(), kNan);
  CHECK(min_row_cosine(all_nan, all_nan, 2) < 0.0);
}

TEST_CASE("compare: min_row_cosine rejects shapes that do not line up") {
  const std::vector<float> a(6, 1.0F);
  CHECK(min_row_cosine(a, std::vector<float>(4, 1.0F), 2) < 0.0);  // size mismatch
  CHECK(min_row_cosine(a, a, 4) < 0.0);                            // not a multiple of width
  CHECK(min_row_cosine(a, a, 0) < 0.0);
}

TEST_CASE("compare: max_abs_diff fails closed") {
  const std::vector<float> a = {1.0F, -2.0F, 3.0F};
  CHECK(max_abs_diff(a, a) == 0.0F);
  CHECK(max_abs_diff(a, std::vector<float>{1.5F, -2.0F, 2.0F}) == 1.0F);
  CHECK(max_abs_diff(std::vector<float>{}, std::vector<float>{}) == 0.0F);
  CHECK(max_abs_diff(a, std::vector<float>{1.0F, -2.0F}) == kInf);  // size mismatch
  CHECK(max_abs_diff(a, std::vector<float>{1.0F, kNan, 3.0F}) == kInf);
  CHECK(max_abs_diff(std::vector<float>{kNan, 0.0F, 0.0F}, a) == kInf);
  CHECK(max_abs_diff(a, std::vector<float>{1.0F, kInf, 3.0F}) == kInf);
  // inf - inf is NaN, which must not look like "no difference".
  CHECK(max_abs_diff(std::vector<float>{kInf}, std::vector<float>{kInf}) == kInf);
  CHECK(!(max_abs_diff(a, std::vector<float>{kNan, kNan, kNan}) < 1e30F));
}
