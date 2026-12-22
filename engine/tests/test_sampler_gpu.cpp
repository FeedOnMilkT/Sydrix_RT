// GPU sampling kernels (ADR-008 ⑤) against the CPU sampler on the same logits and seeds.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/ops.hpp"
#include "common/sdx_shared.h"
#include "sampling/sampler.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::runtime::Runtime;
using sydrix::sampling::SamplingParams;
using sydrix::test::make_runtime;

struct SamplerBench {
  std::unique_ptr<Runtime> rt;
  sydrix::backends::metal::Kernels kernels;
};

// One batch of rows: GPU draw for each, CPU draw for each, compared. Returns the mismatches.
struct Row {
  std::vector<float> logits;
  SamplingParams params;  // seed = the request seed; position below
  uint64_t position = 0;
};

size_t compare_batch(SamplerBench& sb, uint32_t vocab, const std::vector<Row>& rows,
                     std::vector<std::string>* report) {
  using sydrix::backends::metal::BufView;
  auto* gpu = sb.rt->gpu();
  const size_t n = rows.size();
  auto logits = gpu->new_buffer(static_cast<uint64_t>(n) * vocab * sizeof(float));
  auto scratch = gpu->new_buffer(uint64_t{SDX_SAMPLE_GROUPS} * SDX_SAMPLE_MAX_K * sizeof(SdxCand));
  auto out = gpu->new_buffer(n * sizeof(int32_t));
  CHECK(logits.is_ok() && scratch.is_ok() && out.is_ok());
  if (!logits.is_ok() || !scratch.is_ok() || !out.is_ok()) {
    return n;
  }
  auto* dst = static_cast<float*>(logits.value()->contents());
  for (size_t r = 0; r < n; ++r) {
    std::copy(rows[r].logits.begin(), rows[r].logits.end(), dst + r * vocab);
  }
  {
    sydrix::backends::metal::AutoreleaseScope pool;
    sydrix::backends::metal::CommandStream stream(gpu->queue());
    sydrix::backends::metal::MetalOps ops(stream, sb.kernels, nullptr, sb.rt->chip_profile());
    for (size_t r = 0; r < n; ++r) {
      const auto& p = rows[r].params;
      SdxSampleParams sp{};
      sp.vocab = vocab;
      sp.sampled = p.temperature != 0.0F ? 1U : 0U;
      sp.k = sp.sampled != 0 ? p.top_k : 1U;
      sp.inv_temperature = sp.sampled != 0 ? 1.0F / p.temperature : 0.0F;
      sp.top_p = p.top_p;
      sp.min_p = p.min_p;
      sp.uniform =
          std::min(static_cast<float>(sydrix::sampling::step_uniform(p.seed, rows[r].position)),
                   std::nextafter(1.0F, 0.0F));
      ops.sample(BufView{logits.value().get(), r * vocab * sizeof(float)},
                 BufView{scratch.value().get()}, BufView{out.value().get(), r * sizeof(int32_t)},
                 sp);
    }
    CHECK(stream.sync().is_ok());
  }
  const auto* got = static_cast<const int32_t*>(out.value()->contents());
  sydrix::sampling::Sampler cpu(vocab);
  size_t mismatches = 0;
  for (size_t r = 0; r < n; ++r) {
    auto row = rows[r].logits;
    auto p = rows[r].params;
    p.seed = sydrix::sampling::step_seed(p.seed, rows[r].position);
    const auto want = cpu.sample(row, p, {}, {});
    CHECK(want.is_ok());
    if (!want.is_ok() || want.value() != got[r]) {
      ++mismatches;
      if (report != nullptr && report->size() < 8) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "vocab %u row %zu: gpu %d cpu %d (T %.3f k %u p %.2f minp %.2f)", vocab, r,
                      got[r], want.is_ok() ? want.value() : -1, p.temperature, p.top_k, p.top_p,
                      p.min_p);
        report->push_back(buf);
      }
    }
  }
  return mismatches;
}

}  // namespace

TEST_CASE("generate: GPU top-k sampling equals the CPU sampler on the same logits and seeds") {
  SamplerBench sb;
  sb.rt = make_runtime();
  if (!sb.rt || sb.rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto kernels = sydrix::backends::metal::Kernels::load(*sb.rt->gpu(), sb.rt->chip_profile());
  CHECK(kernels.is_ok());
  if (!kernels.is_ok()) {
    return;
  }
  sb.kernels = kernels.value();

  std::mt19937_64 rng(0x5eed);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  const float temps[] = {0.3F, 0.7F, 1.0F, 1.3F, 2.0F};
  const float top_ps[] = {1.0F, 1.0F, 0.95F, 0.9F, 0.5F, 0.2F};
  const float min_ps[] = {0.0F, 0.0F, 0.01F, 0.05F, 0.2F};
  const float scales[] = {0.5F, 1.0F, 3.0F, 8.0F};

  struct Plan {
    uint32_t vocab;
    size_t rows;
    size_t batch;
  };
  // The last vocabulary is Qwen3's, 151936 = 64 * 2374; the odd ones leave the last group short.
  const Plan plans[] = {{96, 3000, 1000},   {1000, 5000, 1000}, {4099, 3000, 500},
                        {32001, 2000, 100}, {100003, 1000, 50}, {151936, 800, 50}};
  size_t total = 0;
  size_t mismatches = 0;
  std::vector<std::string> report;
  // SYDRIX_TEST_SAMPLER_SCALE=N multiplies the number of rows, to measure the mismatch rate.
  const char* scale_env = std::getenv("SYDRIX_TEST_SAMPLER_SCALE");
  const size_t row_scale = scale_env != nullptr ? std::max<size_t>(1, std::atoi(scale_env)) : 1;
  for (const auto& plan : plans) {
    for (size_t done = 0; done < plan.rows * row_scale; done += plan.batch) {
      std::vector<Row> rows(plan.batch);
      for (auto& row : rows) {
        row.logits.resize(plan.vocab);
        const float scale = scales[rng() % 4];
        for (auto& v : row.logits) {
          v = normal(rng) * scale;
        }
        auto& p = row.params;
        p.temperature = temps[rng() % 5];
        const auto pick = rng() % 10;
        p.top_k = pick == 0 ? 1U : pick == 1 ? 64U : 1U + static_cast<uint32_t>(rng() % 64);
        p.top_p = top_ps[rng() % 6];
        p.min_p = min_ps[rng() % 5];
        p.seed = rng();
        row.position = rng() % 4096;
      }
      mismatches += compare_batch(sb, plan.vocab, rows, &report);
      total += rows.size();
    }
  }
  std::fprintf(stderr, "  temperature + top_k sampling: %zu of %zu draws differ (rate %.2e)\n",
               mismatches, total, static_cast<double>(mismatches) / static_cast<double>(total));
  for (const auto& line : report) {
    std::fprintf(stderr, "    %s\n", line.c_str());
  }
  // f32 on the GPU against f64 on the CPU: only a draw landing within a few ulps of a top-p,
  // min-p or cumulative boundary can differ.
  CHECK(static_cast<double>(mismatches) <= 1e-3 * static_cast<double>(total));
}

TEST_CASE("generate: GPU argmax and top-k break ties towards the lowest index") {
  SamplerBench sb;
  sb.rt = make_runtime();
  if (!sb.rt || sb.rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto kernels = sydrix::backends::metal::Kernels::load(*sb.rt->gpu(), sb.rt->chip_profile());
  CHECK(kernels.is_ok());
  if (!kernels.is_ok()) {
    return;
  }
  sb.kernels = kernels.value();

  std::mt19937_64 rng(7);
  for (const uint32_t vocab : {96U, 4099U, 151936U}) {
    std::vector<Row> rows;
    const uint32_t slice = (vocab + SDX_SAMPLE_GROUPS - 1) / SDX_SAMPLE_GROUPS;
    // Everything equal; maxima that tie across a slice boundary; maxima in the last slice;
    // coarse values so that many tokens tie at and around the top-k cut.
    for (int kind = 0; kind < 4; ++kind) {
      for (int rep = 0; rep < 40; ++rep) {
        Row row;
        row.logits.assign(vocab, 1.5F);
        if (kind == 1) {
          std::fill(row.logits.begin(), row.logits.end(), 0.0F);
          row.logits[slice - 1] = 2.0F;
          row.logits[slice] = 2.0F;
          row.logits[vocab - 1] = 2.0F;
        } else if (kind == 2) {
          std::fill(row.logits.begin(), row.logits.end(), -1.0F);
          row.logits[vocab - 1] = 3.0F;
          row.logits[vocab - 2] = 3.0F;
        } else if (kind == 3) {
          for (auto& v : row.logits) {
            v = static_cast<float>(static_cast<int>(rng() % 9) - 4) * 0.25F;
          }
        }
        row.params.seed = rng();
        row.position = rng() % 1000;
        if (rep % 2 == 1) {  // sampled: ties inside the top-k and the draw
          row.params.temperature = 1.0F;
          row.params.top_k = 1U + static_cast<uint32_t>(rng() % 64);
          // No top-p here: with ties the probabilities are equal, so their cumulative sum lands
          // exactly on round thresholds, where f32 and f64 may legitimately round differently.
          row.params.min_p = rep % 4 == 1 ? 0.0F : 0.5F;
        }
        rows.push_back(std::move(row));
      }
    }
    std::vector<std::string> report;
    const auto bad = compare_batch(sb, vocab, rows, &report);
    for (const auto& line : report) {
      std::fprintf(stderr, "    %s\n", line.c_str());
    }
    CHECK(bad == 0);
  }
}
