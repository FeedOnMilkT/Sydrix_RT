// k_gemm_<dtype> (simdgroup_matrix prefill GEMM, ADR-008 ②) on synthetic data: the kernel against
// the CPU dequantizer and against k_matmul on the same planes (edge tiles, K tails, strided and
// offset outputs, guard cells), then whole synthetic models against the CPU reference and the
// k_matmul path. Nothing here loads a real model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/ops.hpp"
#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_forward.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "support/tiny_model.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::backends::metal::AutoreleaseScope;
using sydrix::backends::metal::BufView;
using sydrix::backends::metal::ChipProfile;
using sydrix::backends::metal::CommandStream;
using sydrix::backends::metal::Kernels;
using sydrix::backends::metal::MetalOps;
using sydrix::format::SdxDtype;
using sydrix::runtime::Model;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::TinyConfig;

constexpr uint32_t kNever = std::numeric_limits<uint32_t>::max();

ChipProfile gemm_chip(uint32_t min_rows) {
  ChipProfile chip;
  chip.gemm_min_rows.fill(min_rows);
  return chip;
}

std::unique_ptr<Runtime> make_runtime(const ChipProfile& chip) {
  sydrix::runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  cfg.chip = chip;
  auto rt = Runtime::create(cfg);
  if (!rt.is_ok()) {
    return nullptr;
  }
  // Keep synthetic kernel tests independent of host desktop memory pressure (as test_forward).
  constexpr uint64_t kGiB = 1ULL << 30;
  sydrix::runtime::SystemMemorySnapshot healthy;
  healthy.valid = true;
  healthy.total_bytes = 16 * kGiB;
  healthy.reclaimable_bytes = 10 * kGiB;
  rt.value()->watchdog().set_probe([healthy]() { return healthy; });
  rt.value()->watchdog().evaluate_now(healthy, sydrix::runtime::monotonic_seconds() + 10.0);
  rt.value()->memory().set_system_policy([healthy]() { return healthy; }, 2 * kGiB);
  rt.value()->memory().set_growth_veto(false);
  return std::move(rt.value());
}

// ---------------------------------------------------------------------------------------------
// Kernel level: one matrix, k_gemm vs the CPU dequantizer and vs k_matmul
// ---------------------------------------------------------------------------------------------

constexpr float kSentinel = -7777.0F;

struct KernelCase {
  SdxDtype dtype;
  uint32_t n;     // output rows of W (columns of Y written)
  uint32_t k;     // inner dimension
  uint32_t rows;  // tokens
  uint32_t row0;  // first output column of the matrix part inside Y
  float x_scale = 1.0F;
};

struct KernelRig {
  std::unique_ptr<Runtime> rt;
};

std::unique_ptr<KernelRig> make_rig() {
  auto rt = make_runtime({});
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
KernelResult run_matmul(KernelRig& rig, const KernelCase& c, const std::vector<uint8_t>& stored,
                        const std::vector<float>& x, uint32_t gemm_min_rows, bool specialized) {
  AutoreleaseScope pool;
  auto* gpu = rig.rt->gpu();
  constexpr uint64_t kWeightOffset = 256;  // weights do not start at buffer offset 0
  auto wbuf = gpu->new_buffer(kWeightOffset + stored.size()).value();
  std::memcpy(static_cast<uint8_t*>(wbuf->contents()) + kWeightOffset, stored.data(),
              stored.size());
  auto xbuf = gpu->new_buffer(x.size() * sizeof(float)).value();
  std::memcpy(xbuf->contents(), x.data(), x.size() * sizeof(float));
  const uint32_t y_stride = c.row0 + c.n + kYPad;
  const size_t y_cells = static_cast<size_t>(c.rows + kGuardRows) * y_stride;
  auto ybuf = gpu->new_buffer(y_cells * sizeof(float)).value();
  std::fill_n(static_cast<float*>(ybuf->contents()), y_cells, kSentinel);

  sydrix::format::MatrixRef w;
  w.parts.push_back({{kWeightOffset, stored.size(), c.dtype, true}, c.row0, c.n});
  // The row threshold is resolved into the kernel set, so each path needs its own set.
  const auto chip = gemm_chip(gemm_min_rows);
  const sydrix::format::MatrixShape shape{c.dtype, c.n, c.k, y_stride};
  auto loaded = specialized ? Kernels::load(*gpu, chip, {&shape, 1}) : Kernels::load(*gpu, chip);
  CHECK(loaded.is_ok());
  if (!loaded.is_ok()) {
    std::fprintf(stderr, "  kernels: %s\n", loaded.status().message().c_str());
    return {};
  }
  if (specialized) {
    w.parts[0].shape = 0;
  }
  CommandStream stream(gpu->queue());
  MetalOps ops(stream, loaded.value(), wbuf.get(), chip);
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
  std::vector<float> values(static_cast<size_t>(c.n) * c.k);
  for (auto& v : values) {
    v = dist(rng);
  }
  const auto& codec = sydrix::test::codec(c.dtype);
  const auto planes = codec.quantize_row(values);
  const std::vector<uint64_t> shape = {c.n, c.k};
  const uint64_t bytes = sydrix::format::tensor_bytes(c.dtype, shape).value();
  std::vector<uint8_t> stored(bytes, 0);
  for (uint32_t i = 0; i < planes.size(); ++i) {
    std::memcpy(stored.data() + sydrix::format::plane_offset(c.dtype, values.size(), i),
                planes[i].data(), planes[i].size());
  }
  const auto weights =
      codec.dequant_row({c.dtype, stored.data(), bytes, static_cast<size_t>(c.n) * c.k});
  std::vector<float> x(static_cast<size_t>(c.rows) * c.k);
  for (auto& v : x) {
    v = dist(rng) * 2.0F * c.x_scale;
  }

  std::vector<float> ref(static_cast<size_t>(c.rows) * c.n);
  float ref_max = 0.0F;
  for (uint32_t t = 0; t < c.rows; ++t) {
    for (uint32_t n = 0; n < c.n; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < c.k; ++k) {
        acc += static_cast<double>(x[static_cast<size_t>(t) * c.k + k]) *
               weights[static_cast<size_t>(n) * c.k + k];
      }
      ref[static_cast<size_t>(t) * c.n + n] = static_cast<float>(acc);
      ref_max = std::max(ref_max, std::fabs(static_cast<float>(acc)));
    }
  }

  // k_gemm rounds weights to half in its tile; k_matmul and k_gemv (one row) are exact.
  for (const bool use_gemm : {true, false}) {
    for (const bool specialized : {false, true}) {
      const auto run = run_matmul(rig, c, stored, x, use_gemm ? 2 : kNever, specialized);
      CHECK(run.guard_ok);  // nothing written outside the n columns / past the last row
      const uint32_t y_stride = c.row0 + c.n + kYPad;
      if (run.y.size() < static_cast<size_t>(c.rows) * y_stride) {
        CHECK(false);
        return;
      }
      std::vector<float> got(ref.size());
      float max_err = 0.0F;
      for (uint32_t t = 0; t < c.rows; ++t) {
        for (uint32_t n = 0; n < c.n; ++n) {
          const size_t i = static_cast<size_t>(t) * c.n + n;
          got[i] = run.y[static_cast<size_t>(t) * y_stride + c.row0 + n];
          max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        }
      }
      const bool rounded = use_gemm && c.rows > 1;
      const double cos = sydrix::test::cosine(got, ref);
      const double rel = max_err / std::max(ref_max, 1e-30F);
      if (rounded) {
        worst.cos = std::min(worst.cos, cos);
        worst.rel = std::max(worst.rel, rel);
      }
      const bool ok = rounded ? cos >= 0.99999 && rel < 2e-3 : cos >= 0.999999 && rel < 1e-4;
      if (!ok) {
        std::fprintf(stderr, "  %s %s%s n=%u k=%u rows=%u row0=%u scale=%g: cos %.7f rel %.3g\n",
                     c.rows == 1 ? "gemv" : (use_gemm ? "gemm" : "matmul"),
                     std::string(sydrix::format::traits(c.dtype).name).c_str(),
                     specialized ? " (specialized)" : "", c.n, c.k, c.rows, c.row0, c.x_scale, cos,
                     rel);
      }
      CHECK(ok);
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
  const std::vector<Dtype> dtypes = {{SdxDtype::kF16, {4, 36, 100, 256}},  // K tails: k % 32 != 0
                                     {SdxDtype::kQ8_0, {32, 96, 256}},
                                     {SdxDtype::kQ4K, {256, 768}},
                                     {SdxDtype::kQ6K, {256, 512}}};
  for (const auto& d : dtypes) {
    Worst worst;
    uint32_t cases = 0;
    for (const uint32_t k : d.ks) {
      for (const uint32_t n : {1U, 63U, 64U, 65U, 130U}) {
        for (const uint32_t rows : {1U, 16U, 17U, 31U, 32U, 33U, 65U}) {
          // Odd n: the matrix part starts 3 columns into Y (unaligned output, like fused rows).
          check_kernel_case(*rig, {d.id, n, k, rows, (n % 2 == 1) ? 3U : 0U}, rng, worst);
          ++cases;
        }
      }
    }
    // Activations beyond the half range must not be narrowed in the x tile.
    check_kernel_case(*rig, {d.id, 70, d.ks.back(), 40, 0, 4.0e5F}, rng, worst);
    std::fprintf(
        stderr, "  [%s] %u kernel cases + large-x case: worst cosine %.8f, max rel err %.3g\n",
        std::string(sydrix::format::traits(d.id).name).c_str(), cases, worst.cos, worst.rel);
  }
}

// ---------------------------------------------------------------------------------------------
// Model level: prefill logits, k_gemm path vs CPU reference and vs the k_matmul path
// ---------------------------------------------------------------------------------------------

std::vector<int32_t> token_seq(size_t n, uint32_t vocab, uint32_t seed) {
  std::vector<int32_t> t(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>((i * 37 + seed * 11 + (i * i) % 7) % vocab);
  }
  return t;
}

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
  auto with_gemm = make_runtime(gemm_chip(2));
  auto without = make_runtime(gemm_chip(kNever));
  if (!with_gemm || !without) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto a = Model::load(*with_gemm, path, {});
  auto b = Model::load(*without, path, {});
  if (!a.is_ok() || !b.is_ok()) {
    std::fprintf(stderr, "  load failed: %s\n",
                 (a.is_ok() ? b.status() : a.status()).message().c_str());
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
    float diff = 0.0F;
    for (size_t i = 0; i < got.size(); ++i) {
      diff = std::max(diff, std::fabs(got[i] - base[i]));
    }
    worst_cos = std::min(worst_cos, cos);
    worst_diff = std::max(worst_diff, diff);
    // Weights are rounded to half in the GEMM tile (1.2e-2 at most on these models; 1e-3 with f32).
    constexpr float kMaxDiff = SDX_GEMM_HALF_WEIGHTS ? 2e-2F : 1e-2F;
    if (cos < 0.9999 || diff >= kMaxDiff) {
      std::fprintf(stderr, "  [%s] %zu tokens: cosine %.7f, max |dlogit| vs matmul %.3g\n",
                   name.c_str(), count, cos, diff);
    }
    CHECK(cos >= 0.9999);
    CHECK(diff < kMaxDiff);
  }
  std::fprintf(stderr,
               "  [%s] 9 prefill sizes: worst cosine vs CPU %.7f, max |dlogit| vs matmul %.3g\n",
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
