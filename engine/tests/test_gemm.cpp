// k_gemm_<dtype> (simdgroup_matrix prefill GEMM, ADR-008 ②) on synthetic data: the kernel against
// the CPU dequantizer and against k_gemv, run once per row, on the same planes (edge tiles, K
// tails, strided and offset outputs, guard cells), then whole synthetic models against the CPU
// reference and the k_gemv path. Nothing here loads a real model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backends/metal/ops.hpp"
#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_forward.hpp"
#include "reference/ref_ops.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::backends::metal::AutoreleaseScope;
using sydrix::backends::metal::CommandStream;
using sydrix::backends::metal::Kernels;
using sydrix::backends::metal::MetalOps;
using sydrix::format::Schedule;
using sydrix::format::SdxDtype;
using sydrix::runtime::Model;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::make_runtime;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

constexpr uint32_t kNever = std::numeric_limits<uint32_t>::max();

// `few_rows`: from this many rows the tile of few tokens is used (up to SDX_GEMM_FEW_TOKENS).
Schedule gemm_from(uint32_t min_rows, uint32_t few_rows = kNever) {
  Schedule schedule;
  schedule.add("matmul", {{"gemm_min_rows", min_rows}, {"few_min_rows", few_rows}});
  return schedule;
}

// ---------------------------------------------------------------------------------------------
// Kernel level: one matrix, k_gemm and k_gemv vs the CPU dequantizer
// ---------------------------------------------------------------------------------------------

constexpr float kSentinel = -7777.0F;

struct KernelCase {
  SdxDtype dtype;
  uint32_t n;     // output rows of W (columns of Y written)
  uint32_t k;     // inner dimension
  uint32_t rows;  // tokens
  uint32_t row0;  // first output column of the matrix part inside Y
  float x_scale = 1.0F;
  uint32_t first_row = 0;   // rows of the stored tensor before the ones used
  uint32_t extra_cols = 0;  // stored columns after the first k
};

struct KernelRig {
  std::unique_ptr<Runtime> rt;
};

std::unique_ptr<KernelRig> make_rig() {
  auto rt = make_runtime();
  if (!rt || rt->gpu() == nullptr) {
    return nullptr;
  }
  return std::make_unique<KernelRig>(KernelRig{std::move(rt)});
}

struct KernelResult {
  std::vector<float> y;  // [rows][y_stride] including guard cells
  bool guard_ok = true;
};

constexpr uint32_t kYPad = 5;  // columns after the part inside every Y row
constexpr uint32_t kGuardRows = 2;

// `specialized` runs the pipelines compiled for exactly this shape (what a loaded model uses),
// otherwise the generic ones that read the geometry from the parameter buffer.
// `half`: the input format of one and two token passes (sdx_half_input.h).
KernelResult run_matmul(KernelRig& rig, const KernelCase& c, const std::vector<uint8_t>& stored,
                        const std::vector<float>& x, uint32_t gemm_min_rows, uint32_t few_min_rows,
                        bool specialized, bool half = false) {
  AutoreleaseScope pool;
  auto* gpu = rig.rt->gpu();
  constexpr uint64_t kWeightOffset = 256;  // weights do not start at buffer offset 0
  auto wbuf = gpu->new_buffer(kWeightOffset + stored.size()).value();
  std::memcpy(static_cast<uint8_t*>(wbuf->contents()) + kWeightOffset, stored.data(),
              stored.size());
  auto xbuf = gpu->new_buffer(x.size() * sizeof(float)).value();
  if (half) {
    std::ranges::transform(x, static_cast<__fp16*>(xbuf->contents()),
                           [](float v) { return static_cast<__fp16>(v / SDX_HALF_INPUT_SCALE); });
  } else {
    std::memcpy(xbuf->contents(), x.data(), x.size() * sizeof(float));
  }
  const uint32_t y_stride = c.row0 + c.n + kYPad;
  const size_t y_cells = static_cast<size_t>(c.rows + kGuardRows) * y_stride;
  auto ybuf = gpu->new_buffer(y_cells * sizeof(float)).value();
  std::fill_n(static_cast<float*>(ybuf->contents()), y_cells, kSentinel);

  sydrix::format::MatrixRef w;
  const uint32_t stored_cols = c.k + c.extra_cols;
  sydrix::format::MatrixPart part{{kWeightOffset, stored.size(), c.dtype, true}, c.row0, c.n};
  if (c.first_row != 0 || c.extra_cols != 0) {
    part.first_row = c.first_row;
    part.stored_rows = c.first_row + c.n;
    part.stored_cols = stored_cols;
  }
  w.parts.push_back(part);
  // The row threshold is resolved into the kernel set, so each path needs its own set.
  const auto schedule = gemm_from(gemm_min_rows, few_min_rows);
  const sydrix::format::MatrixShape shape{.dtype = c.dtype,
                                          .rows = c.n,
                                          .cols = c.k,
                                          .out_width = y_stride,
                                          .stored_cols = stored_cols,
                                          .in_width = c.k};
  auto loaded = specialized ? Kernels::load(*gpu, {.matrix_shapes = {shape}}, schedule)
                            : Kernels::load(*gpu, {.any_dtype = true}, schedule);
  CHECK(loaded.is_ok());
  if (!loaded.is_ok()) {
    std::fprintf(stderr, "  kernels: %s\n", loaded.status().message().c_str());
    return {};
  }
  if (specialized) {
    w.parts[0].shape = 0;
  }
  CommandStream stream(gpu->queue());
  MetalOps ops(stream, loaded.value(), wbuf.get(), half);
  ops.matmul({xbuf.get(), 0}, w, {ybuf.get(), 0}, c.rows, y_stride, c.k);
  CHECK(stream.sync().is_ok());

  KernelResult r;
  r.y.assign(static_cast<float*>(ybuf->contents()),
             static_cast<float*>(ybuf->contents()) + y_cells);
  // Everything outside [row0, row0 + n) of the token rows must still be the sentinel.
  for (uint32_t t = 0; t < c.rows + kGuardRows; ++t) {
    for (uint32_t j = 0; j < y_stride; ++j) {
      const bool inside = t < c.rows && j >= c.row0 && j < c.row0 + c.n;
      if (!inside && r.y[static_cast<size_t>(t) * y_stride + j] != kSentinel) {
        r.guard_ok = false;
      }
    }
  }
  return r;
}

struct Worst {
  double cos = 1.0;
  double rel = 0.0;  // max |gemm - cpu| / max |cpu|
};

void check_kernel_case(KernelRig& rig, const KernelCase& c, std::mt19937_64& rng, Worst& worst) {
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  const uint32_t stored_rows = c.first_row + c.n;
  const uint32_t stored_cols = c.k + c.extra_cols;
  std::vector<float> values(static_cast<size_t>(stored_rows) * stored_cols);
  for (auto& v : values) {
    v = dist(rng);
  }
  const auto& codec = sydrix::test::codec(c.dtype);
  const auto planes = codec.quantize_row(values);
  const std::vector<uint64_t> shape = {stored_rows, stored_cols};
  const uint64_t bytes = sydrix::format::tensor_bytes(c.dtype, shape).value();
  std::vector<uint8_t> stored(bytes, 0);
  for (uint32_t i = 0; i < planes.size(); ++i) {
    std::memcpy(stored.data() + sydrix::format::plane_offset(c.dtype, values.size(), i),
                planes[i].data(), planes[i].size());
  }
  const auto all = codec.dequant_row({c.dtype, stored.data(), bytes, values.size()});
  std::vector<float> weights;
  for (uint32_t r = c.first_row; r < stored_rows; ++r) {
    const auto row = all.begin() + static_cast<ptrdiff_t>(r) * stored_cols;
    weights.insert(weights.end(), row, row + c.k);
  }
  std::vector<float> x(static_cast<size_t>(c.rows) * c.k);
  for (auto& v : x) {
    v = dist(rng) * 2.0F * c.x_scale;
  }

  std::vector<float> ref(static_cast<size_t>(c.rows) * c.n);
  sydrix::test::ref::matmul_naive(x, weights, ref, c.rows, c.n, c.k, c.n);
  float ref_max = 0.0F;
  for (const float v : ref) {
    ref_max = std::max(ref_max, std::fabs(v));
  }
  // The size of a typical result. With few outputs all of them may be small by cancellation, which
  // does not make the rounding errors any smaller.
  const auto mean_square = [](std::span<const float> v) {
    return std::inner_product(v.begin(), v.end(), v.begin(), 0.0) / static_cast<double>(v.size());
  };
  ref_max =
      std::max(ref_max, static_cast<float>(std::sqrt(mean_square(x) * mean_square(weights) * c.k)));

  // k_gemm and k_gemm_few round weights to half in their tiles; k_gemv is exact, but for half
  // inputs.
  enum class Path : uint8_t { kGemm, kFew, kGemv, kGemvHalf };
  for (const Path path : {Path::kGemm, Path::kFew, Path::kGemv, Path::kGemvHalf}) {
    if (path == Path::kGemvHalf && c.rows > MetalOps::kHalfInputRowsMax) {
      continue;
    }
    if (path == Path::kFew && (c.rows < 2 || c.rows > SDX_GEMM_FEW_TOKENS)) {
      continue;
    }
    for (const bool specialized : {false, true}) {
      const auto run = run_matmul(rig, c, stored, x, path == Path::kGemm ? 2 : kNever,
                                  path == Path::kFew ? 2 : kNever, specialized,
                                  path == Path::kGemvHalf);
      CHECK(run.guard_ok);  // nothing written outside the n columns / past the last row
      const uint32_t y_stride = c.row0 + c.n + kYPad;
      if (run.y.size() < static_cast<size_t>(c.rows) * y_stride) {
        CHECK(false);
        return;
      }
      std::vector<float> got(ref.size());
      for (uint32_t t = 0; t < c.rows; ++t) {
        for (uint32_t n = 0; n < c.n; ++n) {
          got[static_cast<size_t>(t) * c.n + n] =
              run.y[static_cast<size_t>(t) * y_stride + c.row0 + n];
        }
      }
      const float max_err = sydrix::test::max_abs_diff(got, ref);
      const bool rounded = ((path == Path::kGemm || path == Path::kFew) && c.rows > 1) ||
                           path == Path::kGemvHalf;
      const double cos = sydrix::test::cosine(got, ref);
      const double rel = max_err / std::max(ref_max, 1e-30F);
      if (rounded) {
        worst.cos = std::min(worst.cos, cos);
        worst.rel = std::max(worst.rel, rel);
      }
      const bool ok = rounded ? cos >= 0.99999 && rel < 2e-3 : cos >= 0.999999 && rel < 1e-4;
      if (!ok) {
        std::fprintf(stderr, "  %s %s%s n=%u k=%u rows=%u row0=%u scale=%g: cos %.7f rel %.3g\n",
                     path == Path::kGemm   ? "gemm"
                     : path == Path::kFew  ? "gemm, few tokens"
                     : path == Path::kGemv ? "gemv"
                                           : "gemv, half x",
                     std::string(sydrix::format::traits(c.dtype).name).c_str(),
                     specialized ? " (specialized)" : "", c.n, c.k, c.rows, c.row0, c.x_scale, cos,
                     rel);
      }
      CHECK(ok);
    }
  }
}

TEST_CASE("gemm: a window of a stored matrix (inner rows, first columns) vs CPU") {
  auto rig = make_rig();
  if (!rig) {
    SKIP("GPU runtime / metallib unavailable");
  }
  std::mt19937_64 rng(2027);
  Worst worst;
  for (const SdxDtype d : {SdxDtype::kF16, SdxDtype::kQ8_0, SdxDtype::kQ5_0, SdxDtype::kQ4K,
                           SdxDtype::kQ5K, SdxDtype::kQ6K}) {
    for (const uint32_t n : {63U, 64U, 130U}) {
      for (const uint32_t rows : {1U, 2U, 3U, 5U, 8U, 9U, 33U}) {
        check_kernel_case(*rig, {d, n, 256, rows, 0, 1.0F, 7, 512}, rng, worst);
        check_kernel_case(*rig, {d, n, 512, rows, 3, 1.0F, 0, 256}, rng, worst);
        check_kernel_case(*rig, {d, n, 256, rows, 0, 1.0F, 64, 0}, rng, worst);
      }
    }
  }
}

TEST_CASE("gemm: generic and specialized kernels vs CPU, edge tiles, K tails, strided output") {
  auto rig = make_rig();
  if (!rig) {
    SKIP("GPU runtime / metallib unavailable");
  }
  std::mt19937_64 rng(2026);
  struct Dtype {
    SdxDtype id;
    std::vector<uint32_t> ks;
  };
  const std::vector<Dtype> dtypes = {
      {SdxDtype::kF16, {4, 36, 100, 256}},  // K tails: k % 32 != 0
      {SdxDtype::kQ8_0, {32, 96, 256}},    {SdxDtype::kQ5_0, {32, 96, 256}},
      {SdxDtype::kQ4K, {256, 768, 1280}},  {SdxDtype::kQ5K, {256, 768}},
      {SdxDtype::kQ6K, {256, 512}}};
  for (const auto& d : dtypes) {
    Worst worst;
    uint32_t cases = 0;
    for (const uint32_t k : d.ks) {
      for (const uint32_t n : {1U, 63U, 64U, 65U, 130U}) {
        for (const uint32_t rows : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 16U, 17U, 31U, 32U, 33U, 65U}) {
          // Odd n: the matrix part starts 3 columns into Y (unaligned output, like fused rows).
          check_kernel_case(*rig, {d.id, n, k, rows, (n % 2 == 1) ? 3U : 0U}, rng, worst);
          ++cases;
        }
      }
    }
    // Activations beyond the half range must not be narrowed in the x tile.
    check_kernel_case(*rig, {d.id, 70, d.ks.back(), 40, 0, 4.0e5F}, rng, worst);
    // Half inputs are scaled for the same reason.
    check_kernel_case(*rig, {d.id, 70, d.ks.back(), 2, 0, 4.0e5F}, rng, worst);
    std::fprintf(
        stderr, "  [%s] %u kernel cases + large-x case: worst cosine %.8f, max rel err %.3g\n",
        std::string(sydrix::format::traits(d.id).name).c_str(), cases, worst.cos, worst.rel);
  }
}

TEST_CASE("gemm: stacked matrices, each for its part of a row, vs CPU") {
  auto rig = make_rig();
  if (!rig) {
    SKIP("GPU runtime / metallib unavailable");
  }
  AutoreleaseScope pool;
  auto* gpu = rig->rt->gpu();
  std::mt19937_64 rng(2028);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  struct Case {
    SdxDtype dtype;
    sydrix::format::GroupedShape g;
  };
  // Of a part all values are read, or only the first ones.
  for (const auto& c :
       {Case{SdxDtype::kQ5_0, {4, 256, 32, 48}}, Case{SdxDtype::kQ4K, {3, 65, 256, 256}},
        Case{SdxDtype::kQ8_0, {16, 32, 64, 96}}, Case{SdxDtype::kQ5K, {3, 33, 256, 256}},
        Case{SdxDtype::kQ6K, {2, 7, 512, 512}}}) {
    const auto& g = c.g;
    const uint32_t n = g.groups * g.rows;
    const uint32_t x_width = g.groups * g.in_part;
    std::vector<float> values(size_t{n} * g.cols);
    std::ranges::generate(values, [&] { return dist(rng); });
    const auto& codec = sydrix::test::codec(c.dtype);
    const auto planes = codec.quantize_row(values);
    const std::vector<uint64_t> shape = {n, g.cols};
    const uint64_t bytes = sydrix::format::tensor_bytes(c.dtype, shape).value();
    auto weights = gpu->new_buffer(bytes).value();
    for (uint32_t i = 0; i < planes.size(); ++i) {
      std::memcpy(static_cast<uint8_t*>(weights->contents()) +
                      sydrix::format::plane_offset(c.dtype, values.size(), i),
                  planes[i].data(), planes[i].size());
    }
    const auto stored = codec.dequant_row(
        {c.dtype, static_cast<const uint8_t*>(weights->contents()), bytes, values.size()});
    for (const uint32_t rows : {1U, 2U, 3U, 4U, 8U, 9U, 16U, 37U}) {
      std::vector<float> x(size_t{rows} * x_width);
      std::ranges::generate(x, [&] { return dist(rng); });
      std::vector<float> want(size_t{rows} * n);
      for (uint32_t i = 0; i < g.groups; ++i) {
        std::vector<float> part(size_t{rows} * g.cols);
        for (uint32_t t = 0; t < rows; ++t) {
          std::copy_n(x.begin() + static_cast<ptrdiff_t>(size_t{t} * x_width + i * g.in_part),
                      g.cols, part.begin() + static_cast<ptrdiff_t>(t * g.cols));
        }
        sydrix::test::ref::matmul_naive(
            part, std::span(stored).subspan(size_t{i} * g.rows * g.cols, size_t{g.rows} * g.cols),
            std::span(want).subspan(size_t{i} * g.rows), rows, g.rows, g.cols, n);
      }
      auto xbuf = gpu->new_buffer(x.size() * sizeof(float)).value();
      std::memcpy(xbuf->contents(), x.data(), x.size() * sizeof(float));
      // The tile for many tokens, none, and the tile of few tokens.
      for (const auto [gemm_min_rows, few_min_rows] :
           {std::pair{2U, kNever}, std::pair{kNever, kNever}, std::pair{kNever, 2U}}) {
        if (few_min_rows != kNever && (rows < 2 || rows > SDX_GEMM_FEW_TOKENS)) {
          continue;
        }
        for (const bool specialized : {false, true}) {
          const auto schedule = gemm_from(gemm_min_rows, few_min_rows);
          const sydrix::format::MatrixShape s{.dtype = c.dtype,
                                              .rows = g.rows,
                                              .cols = g.cols,
                                              .out_width = n,
                                              .stored_cols = g.cols,
                                              .in_width = x_width,
                                              .groups = g.groups};
          auto kernels = specialized ? Kernels::load(*gpu, {.matrix_shapes = {s}}, schedule)
                                     : Kernels::load(*gpu, {.any_dtype = true}, schedule);
          REQUIRE(kernels.is_ok());
          sydrix::format::MatrixPart w{.w = {0, bytes, c.dtype, true},
                                       .row0 = 0,
                                       .rows = g.rows,
                                       .stored_rows = n,
                                       .stored_cols = g.cols};
          if (specialized) {
            w.shape = 0;
          }
          auto ybuf = gpu->new_buffer((want.size() + n) * sizeof(float)).value();
          auto* y = static_cast<float*>(ybuf->contents());
          std::fill_n(y, want.size() + n, kSentinel);
          // Half inputs are for one and two rows; an f32 input stays possible next to them.
          CommandStream stream(gpu->queue());
          MetalOps ops(stream, kernels.value(), weights.get(), rows <= MetalOps::kHalfInputRowsMax);
          ops.grouped_matmul({xbuf.get(), 0}, w, g, {ybuf.get(), 0}, rows,
                             sydrix::backends::metal::Input::kF32);
          CHECK(stream.sync().is_ok());
          const double cos = sydrix::test::cosine(std::span<const float>(y, want.size()), want);
          if (cos < 0.99999) {
            std::fprintf(stderr, "  %s x%u rows=%u gemm from %u, few from %u%s: cos %.7f\n",
                         std::string(sydrix::format::traits(c.dtype).name).c_str(), g.groups, rows,
                         gemm_min_rows, few_min_rows, specialized ? " (specialized)" : "", cos);
          }
          CHECK(cos >= 0.99999);
          CHECK(std::all_of(y + want.size(), y + want.size() + n,
                            [](float v) { return v == kSentinel; }));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Model level: prefill logits, k_gemm path vs CPU reference and vs the k_gemv path
// ---------------------------------------------------------------------------------------------

// Teacher-forced logits of every token of one chunk (rows = tokens.size()).
std::vector<float> all_logits(Model& model, std::span<const int32_t> tokens, uint32_t vocab) {
  SessionOptions o;
  o.max_context = 128;
  o.max_chunk = 512;
  o.max_logit_rows = static_cast<uint32_t>(tokens.size());
  auto s = Session::create(model, o);
  CHECK(s.is_ok());
  std::vector<float> out(tokens.size() * vocab, 0.0F);
  if (!s.is_ok()) {
    return out;
  }
  size_t seen = 0;
  CHECK(s.value()
            ->prefill_all_logits(tokens,
                                 [&](size_t first, uint32_t rows, const float* logits) {
                                   std::memcpy(out.data() + first * vocab, logits,
                                               static_cast<size_t>(rows) * vocab * sizeof(float));
                                   seen += rows;
                                 })
            .is_ok());
  CHECK(seen == tokens.size());
  return out;
}

void check_model(const TinyConfig& c, const std::string& name) {
  const auto path = sydrix::test::write_tiny_model(c, name + ".sdx");
  auto with_gemm = make_runtime();
  auto without = make_runtime();
  auto few_rt = make_runtime();
  if (!with_gemm || !without || !few_rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto a = Model::load(*with_gemm, path, {.schedule = gemm_from(2)});
  auto b = Model::load(*without, path, {.schedule = gemm_from(kNever)});
  auto f = Model::load(*few_rt, path, {.schedule = gemm_from(kNever, 3)});
  if (!a.is_ok() || !b.is_ok() || !f.is_ok()) {
    std::fprintf(stderr, "  load failed: %s\n",
                 (!a.is_ok() ? a.status() : (!b.is_ok() ? b.status() : f.status())).message().c_str());
    CHECK(false);
    return;
  }
  std::ifstream in(path, std::ios::binary);
  const std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
  double worst_cos = 1.0;
  float worst_diff = 0.0F;
  for (const size_t count : {16U, 17U, 31U, 32U, 33U, 63U, 64U, 65U, 96U}) {
    const auto tokens = token_seq(count, c.vocab, static_cast<uint32_t>(c.seed));
    const auto ref = sydrix::test::ref_forward(a.value()->plan(), file.data(), tokens, false);
    const auto got = all_logits(*a.value(), tokens, c.vocab);
    const auto base = all_logits(*b.value(), tokens, c.vocab);
    const double cos = sydrix::test::min_row_cosine(got, ref.logits, c.vocab);
    const float diff = sydrix::test::max_abs_diff(got, base);
    worst_cos = std::min(worst_cos, cos);
    worst_diff = std::max(worst_diff, diff);
    // Weights are rounded to half in the GEMM tile (1.2e-2 at most on these models; 1e-3 with f32).
    constexpr float kMaxDiff = SDX_GEMM_HALF_WEIGHTS ? 2e-2F : 1e-2F;
    if (cos < 0.9999 || diff >= kMaxDiff) {
      std::fprintf(stderr, "  [%s] %zu tokens: cosine %.7f, max |dlogit| vs gemv %.3g\n",
                   name.c_str(), count, cos, diff);
    }
    CHECK(cos >= 0.9999);
    CHECK(diff < kMaxDiff);
  }
  // Passes of 3 to 8 tokens run the tile of few tokens, which reads the weights once.
  for (const size_t count : {3U, 4U, 5U, 7U, 8U}) {
    const auto tokens = token_seq(count, c.vocab, static_cast<uint32_t>(c.seed));
    const auto ref = sydrix::test::ref_forward(f.value()->plan(), file.data(), tokens, false);
    const auto got = all_logits(*f.value(), tokens, c.vocab);
    const auto base = all_logits(*b.value(), tokens, c.vocab);
    const double cos = sydrix::test::min_row_cosine(got, ref.logits, c.vocab);
    const float diff = sydrix::test::max_abs_diff(got, base);
    worst_cos = std::min(worst_cos, cos);
    worst_diff = std::max(worst_diff, diff);
    constexpr float kMaxDiff = SDX_GEMM_HALF_WEIGHTS ? 2e-2F : 1e-2F;
    if (cos < 0.9999 || diff >= kMaxDiff) {
      std::fprintf(stderr, "  [%s] %zu tokens, few: cosine %.7f, max |dlogit| vs gemv %.3g\n",
                   name.c_str(), count, cos, diff);
    }
    CHECK(cos >= 0.9999);
    CHECK(diff < kMaxDiff);
  }
  std::fprintf(stderr,
               "  [%s] 14 prefill sizes: worst cosine vs CPU %.7f, max |dlogit| vs gemv %.3g\n",
               name.c_str(), worst_cos, worst_diff);
}

TinyConfig base_config() {
  TinyConfig c;
  c.n_heads = 3;  // fused qkv has (3 + 2) * 32 = 160 rows, not a multiple of 64
  c.n_kv_heads = 1;
  c.vocab = 131;
  c.seed = 5;
  return c;
}

// K-quant super-blocks are 256 wide: hidden, n_heads * head_dim and intermediate are multiples of
// 256; the qkv rows (8 + 2) * 32 and the head still leave non-multiples of 64 in parts / vocab.
TinyConfig k_quant_config() {
  TinyConfig c;
  c.hidden = 256;
  c.n_heads = 8;
  c.n_kv_heads = 1;
  c.head_dim = 32;
  c.intermediate = 512;
  c.vocab = 131;
  c.seed = 6;
  return c;
}

TEST_CASE("gemm: q8_0 model, odd output sizes, 16..96 prefill tokens") {
  TinyConfig c = base_config();
  c.hidden = 96;  // ffn.down writes 96 rows
  c.intermediate = 160;
  check_model(c, "gemm_q8_0");
}

TEST_CASE("gemm: f16 model with K tails (hidden 100, intermediate 84), 16..96 prefill tokens") {
  TinyConfig c = base_config();
  c.matrix_dtype = SdxDtype::kF16;
  c.hidden = 100;
  c.intermediate = 84;
  c.vocab = 130;
  check_model(c, "gemm_f16");
}

TEST_CASE("gemm: q4_k model, 16..96 prefill tokens") {
  TinyConfig c = k_quant_config();
  c.matrix_dtype = SdxDtype::kQ4K;
  check_model(c, "gemm_q4_k");
}

TEST_CASE("gemm: q6_k model, 16..96 prefill tokens") {
  TinyConfig c = k_quant_config();
  c.matrix_dtype = SdxDtype::kQ6K;
  check_model(c, "gemm_q6_k");
}

TEST_CASE("gemm: q4_k + q6_k part mix (q4_k_m like), 16..96 prefill tokens") {
  TinyConfig c = k_quant_config();
  c.matrix_dtype = SdxDtype::kQ4K;
  c.v_dtype = SdxDtype::kQ6K;  // attn.qkv = part0 (Q + K, 288 rows) + part1 (V, 32 rows)
  c.down_dtype = SdxDtype::kQ6K;
  c.head_dtype = SdxDtype::kQ6K;
  check_model(c, "gemm_q4_k_m");
}

}  // namespace
