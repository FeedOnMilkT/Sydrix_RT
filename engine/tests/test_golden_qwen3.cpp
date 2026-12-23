// P1 exit criteria on real Qwen3 models against HF fp32 golden dumps: per-layer cosine >= 0.999
// and top-1 agreement >= 99%, for every conversion below (tests/golden/<golden id>.toml). The
// references are the HF model running the GGUF's dequantized weights (ADR-002 Q7; only quantized
// models are a target, ADR-004):
//   qwen3-0.6b  q8_0    official Qwen/Qwen3-0.6B-GGUF Q8_0
//   qwen3-0.6b  q4_k_m  unsloth/Qwen3-0.6B-GGUF Q4_K_M (Q4_K + Q6_K, QKV row parts)
// Other Qwen3 sizes / quant files only get the smoke test (ADR-003): they run the same code.
// Prefill shared with the Neural Engine is checked for every size, against the GPU alone (ADR-010).
// Each variant is skipped when $SYDRIX_HOME/models/<model>/<file> or its .scratch/golden/<id>/
// dumps are absent.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/clock.hpp"
#include "reference/ref_forward.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "support/npz.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

namespace fs = std::filesystem;
using sydrix::runtime::Model;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::test::argmax;
using sydrix::test::CollectTap;
using sydrix::test::make_session;
using sydrix::test::Npz;

constexpr double kLayerCosineMin = 0.999;  // f16_layer_cosine_min
constexpr double kTop1Min = 0.99;          // top1_agreement_min
constexpr double kCloseTokensMin = 0.99;   // with the Neural Engine: tokens at kLayerCosineMin

struct Variant {
  const char* model;      // $SYDRIX_HOME/models/<model>/
  const char* label;      // quant; also the .sdx file name stem
  const char* golden_id;  // .scratch/golden/<id>/
};
constexpr Variant kVariants[] = {
    {"qwen3-0.6b", "q8_0", "qwen3-0.6b-q8_0"},
    {"qwen3-0.6b", "q4_k_m", "qwen3-0.6b-q4_k_m"},  // keep one variant per line
};
// The texts the split is judged on, taken together: one text of 1024 tokens passes or fails by a
// token or two.
constexpr const char* kSplitTexts[] = {"tf-devplan", "tf-en",      "tf-zh",
                                       "tf-code",    "tf-chat-en", "tf-chat-zh"};
// Without dumps of their own: only the token ids of another size are used (same tokenizer).
constexpr Variant kSplitOnly[] = {
    {"qwen3-1.7b", "q4_k_m", "qwen3-0.6b-q4_k_m"},
    {"qwen3-4b", "q4_k_m", "qwen3-0.6b-q4_k_m"},
};

fs::path model_path(const Variant& v) {
  const char* home = std::getenv("SYDRIX_HOME");
  const fs::path base =
      home != nullptr ? fs::path(home) : fs::path(std::getenv("HOME")) / ".sydrix";
  return base / "models" / v.model / (std::string(v.label) + ".sdx");
}

// "qwen3-0.6b q8_0", for log lines.
std::string tag(const Variant& v) { return std::string(v.model) + " " + v.label; }

fs::path golden_dir(const Variant& v) {
  return fs::path(SYDRIX_REPO_DIR) / ".scratch" / "golden" / v.golden_id;
}

struct Shared {
  std::unique_ptr<Runtime> runtime;
  std::unique_ptr<Model> model;
  std::unique_ptr<sydrix::format::MappedFile> file;
};

// nullptr when the model or its dumps are not on this machine, or when loading fails (reported).
std::unique_ptr<Shared> load_variant(const Variant& v,
                                     const sydrix::runtime::LoadOptions& options) {
  if (!fs::exists(model_path(v)) || !fs::exists(golden_dir(v) / "meta.json")) {
    return nullptr;
  }
  auto fx = std::make_unique<Shared>();
  sydrix::runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  auto rt = Runtime::create(cfg);
  if (!rt.is_ok()) {
    // Not an absent asset: the files exist, the GPU runtime does not. Fails under
    // SYDRIX_REQUIRE_GPU=1 (only the first case of the variant sees this; the rest skip).
    sydrix::test::report_skip("GPU runtime unavailable for the golden variant", true);
    return nullptr;
  }
  fx->runtime = std::move(rt.value());
  auto model = Model::load(*fx->runtime, model_path(v), options);
  if (!model.is_ok()) {
    std::fprintf(stderr, "  load failed: %s\n", model.status().message().c_str());
    CHECK(false);  // the file exists, so this is a bug, not a missing model
    return nullptr;
  }
  fx->model = std::move(model.value());
  auto file = sydrix::format::MappedFile::open(model_path(v));
  if (!file.is_ok()) {
    return nullptr;
  }
  fx->file = std::move(file.value());
  return fx;
}

// The model of one variant stays loaded for all of its cases (they run consecutively); asking
// for another variant, or for none, unloads it first, so at most one model is resident.
Shared* shared(const Variant* v) {
  static const Variant* current = nullptr;
  static std::unique_ptr<Shared> s;
  if (current != v) {
    current = v;
    s.reset();
    if (v != nullptr) {
      s = load_variant(*v, {});
    }
  }
  return s.get();
}

#define SHARED_OR_SKIP(fx, v)                                         \
  auto* fx = shared(&(v));                                            \
  if ((fx) == nullptr) {                                              \
    SKIP_ASSET("model file or golden dumps not present for variant"); \
  }

void check_prefill_case(const Variant& v, const char* name) {
  SHARED_OR_SKIP(fx, v);
  const auto npz = Npz::open(golden_dir(v) / (std::string(name) + ".npz"));
  REQUIRE(npz.has_value());
  const auto tokens = npz->at("tokens").i32();
  const auto H = fx->model->plan().arch.hidden;
  const auto V = fx->model->plan().arch.vocab_size;

  auto s = make_session(*fx->model, 256, 512, static_cast<uint32_t>(tokens.size()));
  REQUIRE(s != nullptr);
  CollectTap tap;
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
    agree += argmax({logits.data() + t * V, V}) == argmax({want_logits.data() + t * V, V}) ? 1 : 0;
  }
  std::fprintf(stderr,
               "  [%s %s] %zu tokens: worst layer cosine %.6f (%s), logits cosine %.6f, top-1 "
               "%zu/%zu\n",
               tag(v).c_str(), name, tokens.size(), worst, worst_name.c_str(), logit_cos, agree,
               tokens.size());
  CHECK(tap.taps.size() == 2 + 3 * fx->model->plan().layers.size());
  CHECK(worst >= kLayerCosineMin);
  CHECK(logit_cos >= kLayerCosineMin);
  // The last position decides the next token: it must agree.
  CHECK(argmax({logits.data() + (tokens.size() - 1) * V, V}) ==
        argmax({want_logits.data() + (tokens.size() - 1) * V, V}));
}

// The CPU reference forward on the .sdx weights must reproduce the HF dump: this validates the
// oracle, and for GGUF conversions that the .sdx planes hold exactly the GGUF values.
void check_oracle(const Variant& v) {
  SHARED_OR_SKIP(fx, v);
  const auto npz = Npz::open(golden_dir(v) / "prefill-en.npz");
  REQUIRE(npz.has_value());
  const auto tokens = npz->at("tokens").i32();
  const auto ref = sydrix::test::ref_forward(fx->model->plan(), fx->file->data(), tokens, true);
  double worst = 1.0;
  for (const auto& [name, got] : ref.taps) {
    if (npz->has(name)) {
      worst = std::min(worst, sydrix::test::min_row_cosine(got, npz->at(name).f32(),
                                                           fx->model->plan().arch.hidden));
    }
  }
  std::fprintf(stderr, "  [%s] CPU fp32 reference vs HF: worst cosine %.8f\n", tag(v).c_str(),
               worst);
  CHECK(worst >= 0.99999);
}

void check_teacher_forced(const Variant& v) {
  SHARED_OR_SKIP(fx, v);
  const auto npz = Npz::open(golden_dir(v) / "tf-devplan.npz");
  REQUIRE(npz.has_value());
  const auto tokens = npz->at("tokens").i32();
  const auto want = npz->at("argmax").i32();
  const auto lse_want = npz->at("logsumexp").f32();
  const auto V = fx->model->plan().arch.vocab_size;
  auto s = make_session(*fx->model, 2048, 512, 64);
  REQUIRE(s != nullptr);
  size_t agree = 0;
  double max_lse = 0.0;
  CHECK(s->prefill_all_logits(tokens, [&](size_t first, uint32_t rows, const float* l) {
           for (uint32_t r = 0; r < rows; ++r) {
             const float* row = l + static_cast<size_t>(r) * V;
             agree += argmax({row, V}) == want[first + r] ? 1 : 0;
             const float mx = *std::max_element(row, row + V);
             double sum = 0.0;
             for (size_t i = 0; i < V; ++i) {
               sum += std::exp(static_cast<double>(row[i] - mx));
             }
             max_lse = std::max(max_lse, std::fabs(mx + std::log(sum) - lse_want[first + r]));
           }
         }).is_ok());
  const double rate = static_cast<double>(agree) / static_cast<double>(tokens.size());
  std::fprintf(stderr, "  [%s] tf-devplan: top-1 %zu/%zu = %.4f, max |logsumexp diff| %.4f\n",
               tag(v).c_str(), agree, tokens.size(), rate, max_lse);
  CHECK(rate >= kTop1Min);
}

void check_greedy(const Variant& v) {
  SHARED_OR_SKIP(fx, v);
  const auto npz = Npz::open(golden_dir(v) / "greedy-chat.npz");
  REQUIRE(npz.has_value());
  const auto prompt = npz->at("prompt").i32();
  const auto generated = npz->at("generated").i32();
  const auto step_argmax = npz->at("step_argmax").i32();
  const auto V = fx->model->plan().arch.vocab_size;

  // 1. Teacher-forced through single-token forwards (the decode shape, KV cache reused).
  auto s = make_session(*fx->model, 512);
  CHECK(s->prefill(prompt).is_ok());
  size_t agree = 0;
  for (size_t i = 0; i < generated.size(); ++i) {
    const auto l = s->pending_logits();
    agree += argmax({l.data(), V}) == step_argmax[i] ? 1 : 0;
    CHECK(s->prefill(std::span<const int32_t>(&generated[i], 1)).is_ok());
  }
  std::fprintf(stderr, "  [%s] greedy-chat teacher-forced decode top-1 %zu/%zu\n", tag(v).c_str(),
               agree, generated.size());
  CHECK(static_cast<double>(agree) >= kTop1Min * static_cast<double>(generated.size()));

  // 2. Free-running greedy decode through the C ABI path (sampler included).
  CHECK(s->truncate(0).is_ok());
  CHECK(s->prefill(prompt).is_ok());
  const sydrix::sampling::SamplingParams greedy;
  size_t prefix = 0;
  bool diverged = false;
  const double t0 = sydrix::core::monotonic_seconds();
  for (size_t i = 0; i < generated.size(); ++i) {
    const auto t = s->decode(greedy, {});
    REQUIRE(t.is_ok());
    if (!diverged && t.value() == generated[i]) {
      ++prefix;
    } else {
      diverged = true;
    }
  }
  const double dt = sydrix::core::monotonic_seconds() - t0;
  std::fprintf(
      stderr, "  [%s] greedy-chat free-running: identical for %zu/%zu tokens (%.1f tok/s)\n",
      tag(v).c_str(), prefix, generated.size(), static_cast<double>(generated.size()) / dt);
  CHECK(prefix == generated.size());
}

struct PrefillRun {
  std::vector<int32_t> top1;
  double mean_nll = 0.0;
  std::map<std::string, std::vector<float>> outs;  // layer outputs of the first chunk
};

PrefillRun run_prefill(Session& s, size_t V, std::span<const int32_t> tokens, uint32_t chunk) {
  PrefillRun out;
  CHECK(s.truncate(0).is_ok());
  double nll = 0.0;
  CHECK(s.prefill_all_logits(tokens, [&](size_t first, uint32_t rows, const float* l) {
           for (uint32_t i = 0; i < rows; ++i) {
             const std::span<const float> row(l + size_t{i} * V, V);
             out.top1.push_back(argmax(row));
             if (first + i + 1 < tokens.size()) {
               const float mx = *std::max_element(row.begin(), row.end());
               double sum = 0.0;
               for (const float x : row) {
                 sum += std::exp(static_cast<double>(x - mx));
               }
               nll += mx + std::log(sum) - row[tokens[first + i + 1]];
             }
           }
         }).is_ok());
  out.mean_nll = nll / static_cast<double>(tokens.size() - 1);

  CollectTap tap;
  CHECK(s.truncate(0).is_ok());
  s.set_tap(&tap);
  CHECK(s.prefill_all_logits(tokens.first(chunk), [](size_t, uint32_t, const float*) {}).is_ok());
  s.set_tap(nullptr);
  for (auto& [name, x] : tap.taps) {
    if (name.ends_with(".out")) {
      out.outs[name] = std::move(x);
    }
  }
  return out;
}

size_t count_equal(std::span<const int32_t> a, std::span<const int32_t> b) {
  size_t same = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    same += a[i] == b[i] ? 1 : 0;
  }
  return same;
}

// Worst cosine over the layer outputs, per token. Judged per token: the small errors of the
// Neural Engine grow a lot in the odd token that sits between two attention patterns.
std::vector<double> worst_cosines(const PrefillRun& got, const PrefillRun& want, uint32_t tokens,
                                  size_t hidden) {
  std::vector<double> worst(tokens, 1.0);
  for (const auto& [name, x] : want.outs) {
    const std::span<const float> y = got.outs.at(name);
    for (size_t i = 0; i < tokens; ++i) {
      worst[i] = std::min(
          worst[i], sydrix::test::min_row_cosine(y.subspan(i * hidden, hidden),
                                                 std::span(x).subspan(i * hidden, hidden), hidden));
    }
  }
  return worst;
}

// Prefill shared with the Neural Engine (ADR-010), with the graphs installed on this machine,
// against the same model on the GPU alone, over all of kSplitTexts together. Top-1 is judged
// against `hf` where there is a dump of this very model. int4 is an option the user picks knowing
// that it is less accurate: reported, not judged.
void check_split(const Variant& v, uint32_t weight_bits, bool hf) {
  shared(nullptr);  // one model at a time
  const auto fx = load_variant(v, {.ane_weight_bits = weight_bits});
  if (fx == nullptr) {
    SKIP_ASSET("model file or golden dumps not present for variant");
  }
  Model& model = *fx->model;
  // One session for everything: another one could need the memory of the graphs.
  constexpr uint32_t chunk = 256;
  const auto session = make_session(model, 1025, 512, chunk);
  REQUIRE(session != nullptr);  // loads the graphs
  const size_t V = model.plan().arch.vocab_size;
  const auto shared_layers = std::ranges::count_if(
      model.plan().layers, [](const auto& layer) { return layer.ffn_shared; });
  if (shared_layers == 0) {
    SKIP_ASSET("no Neural Engine graphs for variant (scripts/dev ane-calibrate)");
  }
  if (model.offload() == nullptr || model.offload()->layers() != shared_layers) {
    SKIP_ASSET("not enough free memory to share every layer, which is what has to be judged");
  }
  REQUIRE(model.offload()->tokens() == chunk);

  struct Text {
    const char* name;
    std::vector<int32_t> tokens;
    std::vector<int32_t> hf_top1;
    PrefillRun split;
  };
  std::vector<Text> texts;
  for (const char* name : kSplitTexts) {
    const fs::path path = golden_dir(v) / (std::string(name) + ".npz");
    if (!fs::exists(path)) {
      SKIP_ASSET("golden dumps are older than tests/golden/qwen3-cases.toml (scripts/dev golden)");
    }
    const auto npz = Npz::open(path);
    REQUIRE(npz.has_value());
    texts.push_back({name, npz->at("tokens").i32(), npz->at("argmax").i32(), {}});
    REQUIRE(texts.back().tokens.size() % chunk == 0);  // every chunk is split
    REQUIRE(texts.back().tokens.size() < session->max_context());
  }
  for (Text& text : texts) {
    text.split = run_prefill(*session, V, text.tokens, chunk);
    REQUIRE(model.offload() != nullptr);  // no graph failed on the way
  }
  model.drop_offload("now the GPU alone");

  size_t tokens = 0;
  size_t same_gpu = 0;
  size_t same_hf = 0;
  size_t gpu_same_hf = 0;
  size_t measured = 0;
  size_t close = 0;
  for (const Text& text : texts) {
    const auto gpu = run_prefill(*session, V, text.tokens, chunk);
    const size_t n = text.tokens.size();
    REQUIRE(text.split.top1.size() == n && gpu.top1.size() == n && text.hf_top1.size() == n);
    REQUIRE(gpu.outs.size() == model.plan().layers.size());
    REQUIRE(text.split.outs.size() == gpu.outs.size());
    const auto worst = worst_cosines(text.split, gpu, chunk, model.plan().arch.hidden);
    const auto near = static_cast<size_t>(
        std::ranges::count_if(worst, [](double c) { return c >= kLayerCosineMin; }));
    const size_t with_gpu = count_equal(text.split.top1, gpu.top1);
    std::fprintf(stderr,
                 "  [%s] int%u split, %-10s: top-1 vs GPU %zu/%zu, mean NLL %.4f / %.4f; layer "
                 "outputs: %zu/%u tokens >= %.3f, worst %.6f\n",
                 tag(v).c_str(), weight_bits, text.name, with_gpu, n, text.split.mean_nll,
                 gpu.mean_nll, near, chunk, kLayerCosineMin, *std::ranges::min_element(worst));
    tokens += n;
    same_gpu += with_gpu;
    same_hf += count_equal(text.split.top1, text.hf_top1);
    gpu_same_hf += count_equal(gpu.top1, text.hf_top1);
    measured += chunk;
    close += near;
  }

  const auto share = [](size_t part, size_t all) {
    return static_cast<double>(part) / static_cast<double>(all);
  };
  std::fprintf(stderr,
               "  [%s] int%u split, all texts : top-1 vs GPU %.4f, tokens >= %.3f: %zu/%zu = "
               "%.4f\n",
               tag(v).c_str(), weight_bits, share(same_gpu, tokens), kLayerCosineMin, close,
               measured, share(close, measured));
  if (hf) {
    std::fprintf(stderr, "  [%s] int%u split, all texts : top-1 vs HF %.4f (GPU alone %.4f)\n",
                 tag(v).c_str(), weight_bits, share(same_hf, tokens), share(gpu_same_hf, tokens));
  }
  if (weight_bits == 8) {
    CHECK(share(close, measured) >= kCloseTokensMin);
    CHECK(share(hf ? same_hf : same_gpu, tokens) >= kTop1Min);
  }
}

// TEST_CASE names functions by __LINE__, so the per-variant cases are registered here.
const bool kRegistered = [] {
  static std::deque<std::string> names;  // registry() keeps const char*
  const auto add = [](const Variant& v, const std::string& what, std::function<void()> fn) {
    names.push_back("golden " + tag(v) + ": " + what);
    sydrix::test::registry().push_back({names.back().c_str(), std::move(fn)});
  };
  const auto add_split = [&](const Variant& v, uint32_t bits, bool hf) {
    add(v, "int" + std::to_string(bits) + " split with the Neural Engine",
        [&v, bits, hf] { check_split(v, bits, hf); });
  };
  for (const Variant& v : kVariants) {
    add(v, "CPU reference reproduces the HF dump (oracle check)", [&v] { check_oracle(v); });
    for (const char* c : {"prefill-en", "prefill-zh", "prefill-code"}) {
      add(v, std::string(c) + " per-layer", [&v, c] { check_prefill_case(v, c); });
    }
    add(v, "tf-devplan top-1 over 1024 tokens", [&v] { check_teacher_forced(v); });
    add(v, "greedy-chat via the decode path", [&v] { check_greedy(v); });
    add_split(v, 8, true);
    add_split(v, 4, true);
  }
  for (const Variant& v : kSplitOnly) {
    add_split(v, 8, false);
  }
  return true;
}();

}  // namespace
