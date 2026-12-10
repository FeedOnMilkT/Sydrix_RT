// P1 exit criteria on the real Qwen3-0.6B f16 conversion against the HF fp32 golden dumps
// (tests/golden/qwen3-0.6b.toml): per-layer cosine >= 0.999 and top-1 agreement >= 99%.
// Skipped when $SYDRIX_HOME/models/qwen3-0.6b/f16.sdx or .scratch/golden/qwen3-0.6b is absent.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "reference/ref_forward.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "support/npz.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

namespace fs = std::filesystem;
using sydrix::runtime::Model;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::test::Npz;

constexpr double kLayerCosineMin = 0.999;  // f16_layer_cosine_min
constexpr double kTop1Min = 0.99;          // top1_agreement_min

fs::path model_path() {
  const char* home = std::getenv("SYDRIX_HOME");
  const fs::path base =
      home != nullptr ? fs::path(home) : fs::path(std::getenv("HOME")) / ".sydrix";
  return base / "models" / "qwen3-0.6b" / "f16.sdx";
}

fs::path golden_dir() { return fs::path(SYDRIX_REPO_DIR) / ".scratch" / "golden" / "qwen3-0.6b"; }

struct Shared {
  std::unique_ptr<Runtime> runtime;
  std::unique_ptr<Model> model;
  std::unique_ptr<sydrix::format::MappedFile> file;
};

// Loaded once for all golden cases (1.2 GB).
Shared* shared() {
  static std::unique_ptr<Shared> s;
  static bool tried = false;
  if (tried) {
    return s.get();
  }
  tried = true;
  if (!fs::exists(model_path()) || !fs::exists(golden_dir() / "meta.json")) {
    return nullptr;
  }
  auto fx = std::make_unique<Shared>();
  sydrix::runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  auto rt = Runtime::create(cfg);
  if (!rt.is_ok()) {
    return nullptr;
  }
  fx->runtime = std::move(rt.value());
  auto model = Model::load(*fx->runtime, model_path(), {});
  if (!model.is_ok()) {
    std::fprintf(stderr, "  load failed: %s\n", model.status().message().c_str());
    return nullptr;
  }
  fx->model = std::move(model.value());
  auto file = sydrix::format::MappedFile::open(model_path());
  if (!file.is_ok()) {
    return nullptr;
  }
  fx->file = std::move(file.value());
  s = std::move(fx);
  return s.get();
}

class Collect : public sydrix::backends::metal::ForwardTap {
 public:
  void on_tensor(std::string_view name, const float* data, uint32_t rows, uint32_t width) override {
    taps[std::string(name)].assign(data, data + static_cast<size_t>(rows) * width);
  }
  std::map<std::string, std::vector<float>> taps;
};

int32_t argmax(const float* v, size_t n) {
  return static_cast<int32_t>(std::max_element(v, v + n) - v);
}

std::unique_ptr<Session> new_session(Model& m, uint32_t ctx, uint32_t logit_rows = 1) {
  sydrix::runtime::SessionOptions o;
  o.max_context = ctx;
  o.max_logit_rows = logit_rows;
  auto s = Session::create(m, o);
  if (!s.is_ok()) {
    std::fprintf(stderr, "  session: %s\n", s.status().message().c_str());
    return nullptr;
  }
  return std::move(s.value());
}

void check_prefill_case(const char* name) {
  auto* fx = shared();
  if (fx == nullptr) {
    SKIP("qwen3-0.6b f16.sdx or golden dumps not present");
  }
  const auto npz = Npz::open(golden_dir() / (std::string(name) + ".npz"));
  CHECK(npz.has_value());
  if (!npz) {
    return;
  }
  const auto tokens = npz->at("tokens").i32();
  const auto H = fx->model->plan().arch.hidden;
  const auto V = fx->model->plan().arch.vocab_size;

  auto s = new_session(*fx->model, 256, static_cast<uint32_t>(tokens.size()));
  CHECK(s != nullptr);
  if (!s) {
    return;
  }
  Collect tap;
  s->set_tap(&tap);
  std::vector<float> logits;
  CHECK(s->prefill_all_logits(tokens, [&](size_t, uint32_t rows, const float* l) {
           logits.assign(l, l + static_cast<size_t>(rows) * V);
         }).is_ok());

  double worst = 1.0;
  std::string worst_name;
  for (const auto& [tap_name, got] : tap.taps) {
    if (!npz->has(tap_name)) {
      continue;
    }
    const auto want = npz->at(tap_name).f32();
    const double c = sydrix::test::min_row_cosine(got, want, H);
    if (c < worst) {
      worst = c;
      worst_name = tap_name;
    }
  }
  const auto want_logits = npz->at("logits").f32();
  const double logit_cos = sydrix::test::min_row_cosine(logits, want_logits, V);
  size_t agree = 0;
  for (size_t t = 0; t < tokens.size(); ++t) {
    agree += argmax(logits.data() + t * V, V) == argmax(want_logits.data() + t * V, V) ? 1 : 0;
  }
  std::fprintf(stderr,
               "  [%s] %zu tokens: worst layer cosine %.6f (%s), logits cosine %.6f, top-1 "
               "%zu/%zu\n",
               name, tokens.size(), worst, worst_name.c_str(), logit_cos, agree, tokens.size());
  CHECK(tap.taps.size() == 2 + 3 * fx->model->plan().layers.size());
  CHECK(worst >= kLayerCosineMin);
  CHECK(logit_cos >= kLayerCosineMin);
  // The last position decides the next token: it must agree.
  CHECK(argmax(logits.data() + (tokens.size() - 1) * V, V) ==
        argmax(want_logits.data() + (tokens.size() - 1) * V, V));
}

}  // namespace

TEST_CASE("golden qwen3-0.6b: CPU reference reproduces the HF dump (oracle check)") {
  auto* fx = shared();
  if (fx == nullptr) {
    SKIP("qwen3-0.6b f16.sdx or golden dumps not present");
  }
  const auto npz = Npz::open(golden_dir() / "prefill-en.npz");
  CHECK(npz.has_value());
  const auto tokens = npz->at("tokens").i32();
  const auto ref = sydrix::test::ref_forward(fx->model->plan(), fx->file->data(), tokens, true);
  double worst = 1.0;
  for (const auto& [name, got] : ref.taps) {
    if (npz->has(name)) {
      worst = std::min(worst, sydrix::test::min_row_cosine(got, npz->at(name).f32(),
                                                           fx->model->plan().arch.hidden));
    }
  }
  std::fprintf(stderr, "  CPU fp32 reference vs HF: worst cosine %.8f\n", worst);
  CHECK(worst >= 0.99999);
}

TEST_CASE("golden qwen3-0.6b: prefill-en per-layer") { check_prefill_case("prefill-en"); }
TEST_CASE("golden qwen3-0.6b: prefill-zh per-layer") { check_prefill_case("prefill-zh"); }
TEST_CASE("golden qwen3-0.6b: prefill-code per-layer") { check_prefill_case("prefill-code"); }

TEST_CASE("golden qwen3-0.6b: tf-devplan top-1 agreement over 1024 tokens") {
  auto* fx = shared();
  if (fx == nullptr) {
    SKIP("qwen3-0.6b f16.sdx or golden dumps not present");
  }
  const auto npz = Npz::open(golden_dir() / "tf-devplan.npz");
  CHECK(npz.has_value());
  const auto tokens = npz->at("tokens").i32();
  const auto want = npz->at("argmax").i32();
  const auto lse_want = npz->at("logsumexp").f32();
  const auto V = fx->model->plan().arch.vocab_size;
  auto s = new_session(*fx->model, 2048, 64);
  CHECK(s != nullptr);
  size_t agree = 0;
  double max_lse = 0.0;
  CHECK(s->prefill_all_logits(tokens, [&](size_t first, uint32_t rows, const float* l) {
           for (uint32_t r = 0; r < rows; ++r) {
             const float* row = l + static_cast<size_t>(r) * V;
             agree += argmax(row, V) == want[first + r] ? 1 : 0;
             const float mx = *std::max_element(row, row + V);
             double sum = 0.0;
             for (size_t i = 0; i < V; ++i) {
               sum += std::exp(static_cast<double>(row[i] - mx));
             }
             max_lse = std::max(max_lse, std::fabs(mx + std::log(sum) - lse_want[first + r]));
           }
         }).is_ok());
  const double rate = static_cast<double>(agree) / static_cast<double>(tokens.size());
  std::fprintf(stderr, "  tf-devplan: top-1 %zu/%zu = %.4f, max |logsumexp diff| %.4f\n", agree,
               tokens.size(), rate, max_lse);
  CHECK(rate >= kTop1Min);
}

TEST_CASE("golden qwen3-0.6b: greedy-chat via the decode path") {
  auto* fx = shared();
  if (fx == nullptr) {
    SKIP("qwen3-0.6b f16.sdx or golden dumps not present");
  }
  const auto npz = Npz::open(golden_dir() / "greedy-chat.npz");
  CHECK(npz.has_value());
  const auto prompt = npz->at("prompt").i32();
  const auto generated = npz->at("generated").i32();
  const auto step_argmax = npz->at("step_argmax").i32();
  const auto V = fx->model->plan().arch.vocab_size;

  // 1. Teacher-forced through single-token forwards (the decode shape, KV cache reused).
  auto s = new_session(*fx->model, 512);
  CHECK(s->prefill(prompt).is_ok());
  size_t agree = 0;
  for (size_t i = 0; i < generated.size(); ++i) {
    const auto l = s->pending_logits();
    agree += argmax(l.data(), V) == step_argmax[i] ? 1 : 0;
    CHECK(s->prefill(std::span<const int32_t>(&generated[i], 1)).is_ok());
  }
  std::fprintf(stderr, "  greedy-chat teacher-forced decode top-1 %zu/%zu\n", agree,
               generated.size());
  CHECK(static_cast<double>(agree) >= kTop1Min * static_cast<double>(generated.size()));

  // 2. Free-running greedy decode through the C ABI path (sampler included).
  CHECK(s->truncate(0).is_ok());
  CHECK(s->prefill(prompt).is_ok());
  const sydrix::sampling::SamplingParams greedy;
  size_t prefix = 0;
  bool diverged = false;
  const double t0 = sydrix::runtime::monotonic_seconds();
  for (size_t i = 0; i < generated.size(); ++i) {
    const auto t = s->decode(greedy, {});
    CHECK(t.is_ok());
    if (!diverged && t.value() == generated[i]) {
      ++prefix;
    } else {
      diverged = true;
    }
  }
  const double dt = sydrix::runtime::monotonic_seconds() - t0;
  std::fprintf(stderr, "  greedy-chat free-running: identical for %zu/%zu tokens (%.1f tok/s)\n",
               prefix, generated.size(), static_cast<double>(generated.size()) / dt);
  CHECK(prefix == generated.size());
}
