// What the GPU prepares for a compute unit that takes its weights at run time (ADR-015): int8 rows
// of every quantized dtype against the CPU dequantizer, and the picking of a chunk's busiest
// experts, with the way of their tokens to that unit and back.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/ops.hpp"
#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"
#include "reference/dtype_codec.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::backends::metal::AutoreleaseScope;
using sydrix::backends::metal::BufView;
using sydrix::backends::metal::ChipProfile;
using sydrix::backends::metal::CommandStream;
using sydrix::backends::metal::Kernels;
using sydrix::backends::metal::MetalDevice;
using sydrix::backends::metal::MetalOps;
using sydrix::format::MatrixShape;
using sydrix::format::SdxDtype;

constexpr SdxDtype kQuantized[] = {SdxDtype::kQ8_0, SdxDtype::kQ5_0, SdxDtype::kQ4K,
                                   SdxDtype::kQ5K, SdxDtype::kQ6K};

struct Weights {
  std::vector<uint8_t> stored;
  std::vector<float> values;  // what the stored ones stand for
};

Weights random_weights(SdxDtype d, uint32_t rows, uint32_t cols, std::mt19937_64& rng) {
  std::normal_distribution<float> dist(0.0F, 0.02F);
  std::vector<float> values(static_cast<size_t>(rows) * cols);
  for (size_t i = 0; i < values.size(); ++i) {
    // Rows of very different sizes, and one of zeros.
    const auto row = static_cast<int>(i / cols);
    values[i] = row == 3 ? 0.0F : dist(rng) * std::ldexp(1.0F, row % 9 - 4);
  }
  const auto& codec = sydrix::test::codec(d);
  const auto planes = codec.quantize_row(values);
  const std::vector<uint64_t> shape = {rows, cols};
  Weights w;
  w.stored.resize(sydrix::format::tensor_bytes(d, shape).value());
  for (uint32_t i = 0; i < planes.size(); ++i) {
    std::memcpy(w.stored.data() + sydrix::format::plane_offset(d, values.size(), i),
                planes[i].data(), planes[i].size());
  }
  w.values = codec.dequant_row({d, w.stored.data(), w.stored.size(), values.size()});
  return w;
}

// Row `r` of the int8 rows stands for `want`: every weight is off by half a step at most, and the
// steps are not much larger than they have to be.
bool row_matches(const int8_t* q, float scale, std::span<const float> want, double& worst_step) {
  const float step = scale / 256.0F;
  float largest = 0.0F;
  bool ok = std::isfinite(scale) && scale > 0.0F;
  for (size_t i = 0; i < want.size(); ++i) {
    // The scale is rounded to f16 (relative 2^-11), and the shader's weights may be half.
    const float slack = 0.51F * step + 2e-3F * std::fabs(want[i]);
    ok = ok && std::fabs(static_cast<float>(q[i]) * step - want[i]) <= slack;
    largest = std::max(largest, std::fabs(want[i]));
  }
  if (largest > 1e-4F) {
    worst_step = std::max(worst_step, static_cast<double>(step) * 127.0 / largest);
  }
  return ok;
}

template <typename T>
T* data(const NS::SharedPtr<MTL::Buffer>& b) {
  return static_cast<T*>(b->contents());
}

TEST_CASE("unpack: int8 rows of every quantized dtype vs the CPU dequantizer") {
  auto rt = sydrix::test::make_runtime({});
  if (!rt || rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto* gpu = rt->gpu();
  std::mt19937_64 rng(5);
  const ChipProfile chip;
  constexpr uint32_t kK = 512;
  constexpr uint32_t kStride = kK + 64;  // as surfaces may have
  constexpr uint32_t kScaleStride = 32;
  for (const SdxDtype d : kQuantized) {
    // Experts 0 ... 4 of 40 rows. Taken as one matrix, as a window of it, and expert by expert.
    constexpr uint32_t kRows = 40;
    constexpr uint32_t kExperts = 5;
    const Weights w = random_weights(d, kExperts * kRows, kK, rng);
    AutoreleaseScope pool;
    auto wbuf = gpu->new_buffer(256 + w.stored.size()).value();
    std::memcpy(data<uint8_t>(wbuf) + 256, w.stored.data(), w.stored.size());
    auto kernels = Kernels::load(*gpu, chip);
    REQUIRE(kernels.is_ok());
    const sydrix::format::WeightRef ref{256, w.stored.size(), d, true};
    double worst_step = 0.0;

    const auto run = [&](uint32_t out_rows, const auto& encode, const auto& source_row) {
      auto rows = gpu->new_buffer(static_cast<uint64_t>(out_rows) * kStride).value();
      auto scales = gpu->new_buffer(uint64_t{out_rows} * kScaleStride * 2).value();
      std::memset(rows->contents(), 0x55, rows->length());
      std::memset(scales->contents(), 0x55, scales->length());
      CommandStream stream(gpu->queue());
      MetalOps ops(stream, kernels.value(), wbuf.get(), chip);
      encode(ops, sydrix::backends::metal::Int8Rows{
                      {rows.get()}, {scales.get()}, kStride, kScaleStride});
      CHECK(stream.sync().is_ok());
      for (uint32_t r = 0; r < out_rows; ++r) {
        const auto* q = data<int8_t>(rows) + static_cast<size_t>(r) * kStride;
        const int from = source_row(r);
        bool ok = true;
        if (from >= 0) {
          ok = row_matches(q, data<__fp16>(scales)[size_t{r} * kScaleStride],
                           std::span(w.values).subspan(static_cast<size_t>(from) * kK, kK),
                           worst_step);
        }
        for (uint32_t c = from >= 0 ? kK : 0; c < kStride; ++c) {
          ok = ok && q[c] == 0x55;  // nothing written past a row, or to a row without a source
        }
        CHECK(ok);
      }
    };

    // Two parts: rows 90 ... 129 of the tensor first, then rows 0 ... 49.
    sydrix::format::MatrixRef parts;
    parts.parts.push_back({.w = ref,
                           .row0 = 0,
                           .rows = 40,
                           .first_row = 90,
                           .stored_rows = kExperts * kRows,
                           .stored_cols = kK});
    parts.parts.push_back({.w = ref,
                           .row0 = 40,
                           .rows = 50,
                           .first_row = 0,
                           .stored_rows = kExperts * kRows,
                           .stored_cols = kK});
    run(
        90, [&](MetalOps& ops, const auto& to) { ops.unpack(parts, kK, to); },
        [](uint32_t r) { return static_cast<int>(r < 40 ? 90 + r : r - 40); });

    const sydrix::format::MatrixPart experts{
        .w = ref, .rows = kRows, .stored_rows = kExperts * kRows, .stored_cols = kK};
    auto picked = gpu->new_buffer(3 * sizeof(SdxMoeTile)).value();
    const SdxMoeTile picks[] = {{4, 0, 7}, {2, 0, 0}, {0, 0, 1}};  // the second one has no tokens
    std::memcpy(picked->contents(), picks, sizeof(picks));
    run(
        3 * kRows,
        [&](MetalOps& ops, const auto& to) { ops.unpack_experts(experts, {picked.get()}, 3, to); },
        [&](uint32_t r) {
          const auto& p = picks[r / kRows];
          return p.count == 0 ? -1 : static_cast<int>(p.expert * kRows + r % kRows);
        });
    std::fprintf(stderr, "  [%s] steps at most %.3f times the smallest possible\n",
                 std::string(sydrix::format::traits(d).name).c_str(), worst_step);
    CHECK(worst_step < 1.6);
  }
}

TEST_CASE("moe: the busiest experts' first tokens go to another unit and their results come back") {
  auto rt = sydrix::test::make_runtime({});
  if (!rt || rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto* gpu = rt->gpu();
  std::mt19937_64 rng(11);
  const ChipProfile chip;
  constexpr uint32_t kHidden = 32;
  constexpr uint32_t kStride = 48;
  const MatrixShape shape{.dtype = SdxDtype::kQ8_0,
                          .rows = 64,
                          .cols = kHidden,
                          .out_width = 64,
                          .stored_cols = kHidden,
                          .in_width = kHidden,
                          .use = sydrix::format::MatrixUse::kExpertGateUp};
  auto kernels = Kernels::load(*gpu, chip, {&shape, 1}, {},
                               sydrix::backends::metal::bit(sydrix::backends::metal::OpSet::kMoe));
  REQUIRE(kernels.is_ok());
  struct Case {
    uint32_t rows, n_experts, top_k, picks, pick_tokens;
  };
  for (const auto& c : {Case{100, 16, 4, 4, 16}, Case{33, 64, 8, 6, 40}, Case{7, 5, 2, 5, 8},
                        Case{64, 8, 1, 2, 5}, Case{50, 8, 2, 0, 0}}) {
    const uint32_t n = c.rows * c.top_k;
    // Low experts are chosen more often.
    std::vector<uint32_t> experts(n);
    for (uint32_t t = 0; t < c.rows; ++t) {
      std::vector<std::pair<float, uint32_t>> order(c.n_experts);
      for (uint32_t e = 0; e < c.n_experts; ++e) {
        order[e] = {std::uniform_real_distribution<float>()(rng) * static_cast<float>(e + 3), e};
      }
      std::ranges::sort(order);
      for (uint32_t s = 0; s < c.top_k; ++s) {
        experts[t * c.top_k + s] = order[s].second;
      }
    }
    AutoreleaseScope pool;
    const auto buffer = [&](uint64_t bytes) {
      auto b = gpu->new_buffer(std::max<uint64_t>(bytes, 16)).value();
      std::memset(b->contents(), 0, b->length());
      return b;
    };
    auto b_experts = buffer(n * 4);
    auto b_probs = buffer(n * 4);
    auto b_order = buffer(n * 4);
    auto b_place = buffer(n * 4);
    const uint32_t n_tiles = sdx_moe_tiles_at(n, c.n_experts, SDX_GEMM_SHAPES);
    auto b_tiles = buffer(n_tiles * sizeof(SdxMoeTile));
    auto b_grids = buffer(sydrix::backends::metal::MoeRouting::kGridsBytes);
    auto b_picked = buffer(c.n_experts * sizeof(SdxMoeTile));
    auto x = buffer(uint64_t{c.rows} * kHidden * 4);
    auto out = buffer(uint64_t{c.rows} * kHidden * 4);
    std::ranges::copy(experts, data<uint32_t>(b_experts));
    for (uint32_t i = 0; i < n; ++i) {
      data<float>(b_probs)[i] = static_cast<float>(i % 7 + 1) / 8.0F;
    }
    for (uint32_t i = 0; i < c.rows * kHidden; ++i) {
      data<float>(x)[i] = static_cast<float>(i % 1999);  // exact in f16
      data<float>(out)[i] = 0.5F;
    }
    sydrix::backends::metal::MoeRouting r;
    r.experts = {b_experts.get()};
    r.probs = {b_probs.get()};
    r.order = {b_order.get()};
    r.place = {b_place.get()};
    r.tiles = {b_tiles.get()};
    r.grids = {b_grids.get()};
    r.picked = {b_picked.get()};
    sydrix::backends::metal::MoeSpec spec{c.n_experts, c.top_k, kHidden, 32, true};
    spec.picks = c.picks;
    spec.pick_tokens = c.pick_tokens;

    // The picks in two calls of the unit, whose "result" is 2 x + 1.
    const uint32_t first_call = c.picks / 2;
    std::vector<sydrix::backends::metal::ExpertRows> calls;
    std::vector<NS::SharedPtr<MTL::Buffer>> surfaces;
    for (const auto& [first, count] :
         {std::pair{0U, first_call}, std::pair{first_call, c.picks - first_call}}) {
      if (count != 0) {
        surfaces.push_back(buffer(uint64_t{count} * kHidden * kStride * 2));
        std::memset(surfaces.back()->contents(), 0x7e, surfaces.back()->length());  // NaN
        calls.push_back({{surfaces.back().get()}, kStride, count, first});
      }
    }
    {
      CommandStream stream(gpu->queue());
      MetalOps ops(stream, kernels.value(), b_probs.get(), chip);
      ops.moe_sort(r, spec, c.rows);
      for (const auto& call : calls) {
        ops.moe_gather({x.get()}, r, call, spec, c.rows);
      }
      CHECK(stream.sync().is_ok());
    }

    // The picks: the most entries first, equal counts by index.
    std::vector<std::vector<uint32_t>> entries(c.n_experts);
    for (uint32_t i = 0; i < n; ++i) {
      entries[experts[i]].push_back(i);
    }
    std::vector<uint32_t> ranked(c.n_experts);
    std::iota(ranked.begin(), ranked.end(), 0U);
    std::ranges::stable_sort(
        ranked, [&](uint32_t a, uint32_t b) { return entries[a].size() > entries[b].size(); });
    const auto* picked = data<SdxMoeTile>(b_picked);
    std::vector<bool> elsewhere(n, false);
    bool ok = true;
    for (uint32_t p = 0; p < c.picks; ++p) {
      const auto& mine = entries[ranked[p]];
      const auto count = std::min<uint32_t>(static_cast<uint32_t>(mine.size()), c.pick_tokens);
      ok = ok && picked[p].expert == ranked[p] && picked[p].count == count;
      const auto call = std::ranges::find_if(
          calls, [&](const auto& s) { return p >= s.first_pick && p < s.first_pick + s.experts; });
      auto* y = static_cast<__fp16*>(call->rows.buf->contents()) +
                size_t{p - call->first_pick} * kHidden * kStride;
      for (uint32_t j = 0; j < c.pick_tokens; ++j) {
        if (j < count) {
          elsewhere[mine[j]] = true;
        }
        for (uint32_t h = 0; h < kHidden; ++h) {
          const float want = j < count ? data<float>(x)[mine[j] / c.top_k * kHidden + h] : 0.0F;
          auto& v = y[size_t{h} * kStride + j];
          ok = ok && static_cast<float>(v) == want;
          v = static_cast<__fp16>(2.0F * want + 1.0F);
        }
      }
    }
    CHECK(ok);

    // Every other entry is in exactly one tile of its expert, and place[] says where.
    std::vector<uint32_t> tiled(n, 0);
    for (uint32_t s = 0; s < SDX_GEMM_SHAPES; ++s) {
      const uint32_t tiles = data<uint32_t>(b_grids)[3 * s];
      for (uint32_t i = 0; i < tiles; ++i) {
        const auto& t = data<SdxMoeTile>(b_tiles)[sdx_moe_tiles_at(n, c.n_experts, s) + i];
        for (uint32_t j = t.first; j < t.first + t.count; ++j) {
          const uint32_t entry = data<uint32_t>(b_order)[j];
          ok = ok && experts[entry] == t.expert && data<uint32_t>(b_place)[entry] == j;
          ++tiled[entry];
        }
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      ok = ok && tiled[i] == (elsewhere[i] ? 0U : 1U);
    }
    CHECK(ok);

    {
      CommandStream stream(gpu->queue());
      MetalOps ops(stream, kernels.value(), b_probs.get(), chip);
      for (const auto& call : calls) {
        ops.moe_add_picked(call, r, {out.get()}, spec, c.rows);
      }
      CHECK(stream.sync().is_ok());
    }
    for (uint32_t t = 0; t < c.rows; ++t) {
      for (uint32_t h = 0; h < kHidden; ++h) {
        float want = 0.5F;
        for (uint32_t i = t * c.top_k; i < (t + 1) * c.top_k; ++i) {
          if (elsewhere[i]) {
            const auto v = static_cast<__fp16>(2.0F * data<float>(x)[t * kHidden + h] + 1.0F);
            want += data<float>(b_probs)[i] * static_cast<float>(v);
          }
        }
        ok = ok && std::fabs(data<float>(out)[t * kHidden + h] - want) <= 1e-5F * std::fabs(want);
      }
    }
    CHECK(ok);
  }
}

}  // namespace
