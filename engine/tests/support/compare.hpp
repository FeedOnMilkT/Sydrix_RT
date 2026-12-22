#pragma once
// Numeric comparison helpers for test oracles. Every helper fails closed: a NaN, an infinity or a
// size mismatch yields a value that no tolerance accepts. The hand-written loops these replace
// (`std::min(worst, x)`, `std::max(diff, std::fabs(d))`) silently keep the old value when x is
// NaN, so a kernel that produced all-NaN logits passed.
#include <cstddef>
#include <span>

namespace sydrix::test {

// Cosine similarity (double accumulation). Two all-zero vectors count as identical (1.0); one
// zero vector against a non-zero one gives 0. Returns -1.0, below any sane threshold, when the
// sizes differ or any element of either input is not finite.
double cosine(std::span<const float> a, std::span<const float> b);

// Smallest per-row cosine of two [rows, width] matrices. Returns -1.0 when the sizes differ,
// width is 0, or the size is not a multiple of width; a non-finite row yields -1.0 (never dropped).
double min_row_cosine(std::span<const float> a, std::span<const float> b, size_t width);

// Largest |a[i] - b[i]|, computed in float. Returns +infinity when the sizes differ or any
// difference is not finite (NaN or infinity in either input), so `max_abs_diff(...) < tol` fails.
float max_abs_diff(std::span<const float> a, std::span<const float> b);

}  // namespace sydrix::test
