// Matrix products of a prefill on the Neural Engine with weights that the GPU unpacks at run time
// (ADR-015). Driven by a stand-in framework that computes the products on the CPU, from the same
// int8 rows and scales: everything above backends/ane is tested without Core ML.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "backends/ane/product_graph.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/op_profiler.hpp"
#include "core/clock.hpp"
#include "core/trace.hpp"
#include "format/ane_products.hpp"
#include "format/sdx_file.hpp"
#include "format/weight_ref.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/memory_estimate.hpp"
#include "runtime/model_source.hpp"
#include "support/command_record.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using nlohmann::json;
using sydrix::Code;
using sydrix::Result;
using sydrix::Status;
using sydrix::backends::ane::Element;
using sydrix::backends::ane::Framework;
using sydrix::backends::ane::Port;
using sydrix::backends::ane::ProductGraph;
using sydrix::backends::ane::ProductGraphSpec;
using sydrix::backends::ane::Surface;
using sydrix::format::SdxDtype;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

constexpr size_t kPage = 16384;
constexpr uint32_t kTokens = 64;  // of the largest graphs
constexpr uint32_t kMinTokens = 40;

int g_runs = 0;
int g_loads = 0;
int g_fail_at = -1;                 // the run that fails; -1 = none
int g_overflow_at = -1;             // the run with a result that is not finite; -1 = none
std::map<uint32_t, int> g_runs_of;  // by tokens of the graph

using Bytes = std::shared_ptr<void>;

class FakeProductGraph final : public ProductGraph {
 public:
  explicit FakeProductGraph(const ProductGraphSpec& spec) : spec_(spec) {
    const auto* like = static_cast<const FakeProductGraph*>(spec.like);
    for (uint32_t i = 0; i < spec.instances; ++i) {
      auto& in = in_.emplace_back();
      for (size_t p = 0; p < spec.inputs.size(); ++p) {
        const Port& port = spec.inputs[p];
        if (port.shared && i != 0) {
          in.push_back(in_[0][p]);
        } else if (port.weights && like != nullptr) {
          in.push_back(like->in_.at(i)[p]);
        } else {
          in.push_back(allocate(port));
        }
      }
      out_.push_back(allocate(spec.output));
    }
  }

  [[nodiscard]] Surface input(uint32_t i, uint32_t port) const override {
    const Port& p = spec_.inputs[port];
    return {in_[i][port].get(), bytes(p), stride(p)};
  }
  [[nodiscard]] Surface output(uint32_t i) const override {
    return {out_[i].get(), bytes(spec_.output), stride(spec_.output)};
  }

  Status run(uint32_t i) override {
    if (g_runs++ == g_fail_at) {
      return {Code::kDevice, "injected failure"};
    }
    const uint32_t tokens = spec_.output.cols;
    ++g_runs_of[tokens];
    auto* y = static_cast<__fp16*>(out_[i].get());
    for (uint32_t e = 0; e < spec_.output.matrices; ++e) {
      std::vector<float> x = matrix(i, 0, e);
      std::vector<float> r;
      if (spec_.inputs.size() == 3) {
        r = times(i, 1, e, x, tokens);
      } else {
        const std::vector<float> wide = times(i, 1, e, x, tokens);
        const size_t half = wide.size() / 2;
        std::vector<float> act(half);
        for (size_t k = 0; k < half; ++k) {
          act[k] = wide[k] / (1.0F + std::exp(-wide[k])) * wide[half + k] / kShrink;
        }
        r = times(i, 3, e, act, tokens);
      }
      const uint32_t rows = spec_.output.rows;
      for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t t = 0; t < tokens; ++t) {
          y[(size_t{e} * rows + row) * stride(spec_.output) + t] =
              static_cast<__fp16>(r[size_t{row} * tokens + t]);
        }
      }
    }
    if (g_runs - 1 == g_overflow_at) {
      y[0] = INFINITY;
    }
    return Status::ok();
  }

  static constexpr float kShrink = 16.0F;

 private:
  // Rows are wider than what they hold, as those of surfaces are.
  static uint32_t stride(const Port& p) { return (p.cols + 63) / 64 * 64 + 64; }
  static size_t bytes(const Port& p) {
    const size_t n =
        size_t{stride(p)} * p.matrices * p.rows * (p.element == Element::kInt8 ? 1 : 2);
    return (n + kPage - 1) / kPage * kPage;
  }
  static Bytes allocate(const Port& p) {
    return {std::aligned_alloc(kPage, bytes(p)), [](void* data) { std::free(data); }};
  }

  // Matrix e of a port, as f32 [rows, cols].
  [[nodiscard]] std::vector<float> matrix(uint32_t i, uint32_t port, uint32_t e) const {
    const Port& p = spec_.inputs[port];
    std::vector<float> m(size_t{p.rows} * p.cols);
    for (size_t r = 0; r < p.rows; ++r) {
      const size_t from = (size_t{e} * p.rows + r) * stride(p);
      for (size_t c = 0; c < p.cols; ++c) {
        m[r * p.cols + c] =
            p.element == Element::kInt8
                ? static_cast<float>(static_cast<const int8_t*>(in_[i][port].get())[from + c])
                : static_cast<float>(static_cast<const __fp16*>(in_[i][port].get())[from + c]);
      }
    }
    return m;
  }

  // w / 256 * scale . x, w at `port` and its scales at the next one.
  [[nodiscard]] std::vector<float> times(uint32_t i, uint32_t port, uint32_t e,
                                         const std::vector<float>& x, uint32_t tokens) const {
    const std::vector<float> w = matrix(i, port, e);
    const std::vector<float> scale = matrix(i, port + 1, e);
    const size_t rows = spec_.inputs[port].rows;
    const size_t cols = spec_.inputs[port].cols;
    std::vector<float> y(rows * tokens);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < cols; ++c) {
        const float v = w[r * cols + c] / 256.0F * scale[r];
        for (size_t t = 0; t < tokens; ++t) {
          y[r * tokens + t] += v * x[c * tokens + t];
        }
      }
    }
    return y;
  }

  ProductGraphSpec spec_;
  std::vector<std::vector<Bytes>> in_;
  std::vector<Bytes> out_;
};

Result<std::unique_ptr<ProductGraph>> load_fake(const ProductGraphSpec& spec) {
  ++g_loads;
  return std::unique_ptr<ProductGraph>(std::make_unique<FakeProductGraph>(spec));
}
constexpr Framework kFake[] = {{"fake", [] { return true; }, &load_fake}};

TinyConfig mixture(SdxDtype matrices, SdxDtype down) {
  TinyConfig c;
  c.hidden = 256;
  c.n_heads = 4;
  c.n_kv_heads = 2;
  c.head_dim = 64;
  c.intermediate = 256;
  c.rotary_dim = 64;
  c.n_layers = 4;
  c.context_length = 512;
  c.matrix_dtype = matrices;
  c.down_dtype = down;
  c.n_experts = 8;
  c.top_k = 4;
  c.seed = 31;
  return c;
}

// For passes of `min_tokens` and more, which are fast whatever they hold: the plan takes as few of
// them as possible, with the smallest graphs that will do.
json product_set(const TinyConfig& c, uint32_t tokens, uint32_t graph_tokens, uint32_t min_tokens,
                 uint32_t calls) {
  const uint32_t qkv = (c.n_heads + 2 * c.n_kv_heads) * c.head_dim;
  const std::string t = std::to_string(graph_tokens);
  json graphs = {{{"kind", "product"},
                  {"rows", qkv},
                  {"cols", c.hidden},
                  {"tokens", graph_tokens},
                  {"file", "qkv" + t}},
                 {{"kind", "product"},
                  {"rows", c.hidden},
                  {"cols", c.n_heads * c.head_dim},
                  {"tokens", graph_tokens},
                  {"file", "o" + t}}};
  if (calls != 0) {
    graphs.push_back({{"kind", "experts"},
                      {"experts", 2},
                      {"hidden", c.hidden},
                      {"inter", c.intermediate},
                      {"tokens", graph_tokens / 2},
                      {"calls", calls},
                      {"shrink", static_cast<uint32_t>(FakeProductGraph::kShrink)},
                      {"file", "experts" + t}});
  }
  return {{"tokens", tokens},
          {"pass_ms", {{min_tokens, 1.0 + tokens / 128.0}, {2 * tokens, 1.0 + tokens / 128.0}}},
          {"context_ms", 0.0},
          {"experts_head", 6},
          {"graphs", graphs}};
}

constexpr uint32_t kExact = 6;  // first tokens of a context for the GPU alone

json manifest(json sets) {
  return {{"format", "sydrix-ane-products"},
          {"version", 3},
          {"framework", "fake"},
          {"alone_ms", {{10, 100.0}, {1000, 10000.0}}},
          {"context_ms", 0.0},
          {"wake_ms", 500.0},
          {"exact_first_tokens", kExact},
          {"sets", std::move(sets)}};
}

// As calibration leaves it for the engine.
json schedule_with(json plan) {
  plan["weight_bits"] = 8;
  return {{"format", "sydrix-schedule"},
          {"version", 1},
          {"sections", json::object()},
          {"neural_engine", std::move(plan)}};
}

struct Pair {
  std::unique_ptr<sydrix::runtime::Runtime> runtime;
  std::unique_ptr<sydrix::runtime::Model> plain, shared;
};

// The same model on the GPU alone and with the graphs; nullptr without GPU or metallib.
std::unique_ptr<Pair> load_pair(const TinyConfig& c, const std::string& stem, const json& m) {
  g_runs = g_loads = 0;
  g_fail_at = g_overflow_at = -1;
  auto fx = std::make_unique<Pair>();
  fx->runtime = sydrix::test::make_runtime();
  if (!fx->runtime ||
      (fx->runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    return nullptr;
  }
  const auto path = sydrix::test::write_tiny_model(c, stem + ".sdx");
  const auto calib = sydrix::test::test_tmp_dir() / (stem + "_calib");
  std::filesystem::remove_all(calib);
  std::filesystem::create_directories(calib);
  std::ofstream(calib / (stem + ".schedule.json")) << schedule_with(m).dump();
  sydrix::runtime::LoadOptions with;
  with.calib_dir = calib;
  with.ane_weight_bits = 8;
  with.ane_frameworks = kFake;
  auto plain = sydrix::runtime::Model::load(*fx->runtime, path, {});
  auto shared = sydrix::runtime::Model::load(*fx->runtime, path, with);
  if (!plain.is_ok() || !shared.is_ok()) {
    std::fprintf(stderr, "  load failed: %s %s\n", plain.status().message().c_str(),
                 shared.status().message().c_str());
    CHECK(false);
    return nullptr;
  }
  fx->plain = std::move(plain.value());
  fx->shared = std::move(shared.value());
  CHECK(make_session(*fx->shared, 512) != nullptr);  // loads the graphs
  return fx;
}

std::vector<float> prefill(sydrix::runtime::Model& model, std::span<const int32_t> tokens,
                           size_t first = 0) {
  auto s = make_session(model, 512);
  CHECK(s != nullptr);
  if (s == nullptr) {
    return {};
  }
  if (first != 0) {
    CHECK(s->prefill(tokens.first(first)).is_ok());
  }
  CHECK(s->prefill(tokens.subspan(first)).is_ok());
  const auto l = s->pending_logits();
  return {l.begin(), l.end()};
}

// Compares prefills of many lengths, shared by the graphs of `m`, with those of the GPU alone.
// False without GPU or metallib.
bool matches_alone(const TinyConfig& c, const std::string& stem, const json& m) {
  auto fx = load_pair(c, stem, m);
  if (!fx) {
    return false;
  }
  CHECK(fx->shared->products() != nullptr);
  const auto tokens = token_seq(2 * kTokens + 9, c.vocab, 5);
  for (const uint32_t n : {kMinTokens, kTokens, kTokens + 1, 2 * kTokens, 2 * kTokens + 9}) {
    const auto part = std::span(tokens).first(n);
    const auto want = prefill(*fx->plain, part);
    g_runs = 0;
    const double cos = sydrix::test::cosine(prefill(*fx->shared, part), want);
    std::fprintf(stderr, "  [%s] %u tokens: cosine %.6f, %d calls\n", stem.c_str(), n, cos, g_runs);
    CHECK(cos >= 0.99);  // random weights let int8's rounding grow from layer to layer
    CHECK(g_runs > 0);
  }

  // Before it has grown: the first layer, stopping between layers.
  std::map<std::string, std::vector<float>> taps[2];
  for (int i = 0; i < 2; ++i) {
    auto session = make_session(i == 0 ? *fx->plain : *fx->shared, 512);
    CHECK(session != nullptr);
    sydrix::test::CollectTap tap;
    session->set_tap(&tap);
    g_runs = 0;
    CHECK(session->prefill(std::span(tokens).first(kTokens)).is_ok());
    CHECK((g_runs > 0) == (i == 1));
    taps[i] = std::move(tap.taps);
  }
  for (const char* name : {"layers.0.attn_out", "layers.0.ffn_out"}) {
    const double first = sydrix::test::cosine(taps[1][name], taps[0][name]);
    std::fprintf(stderr, "  %s: cosine %.6f\n", name, first);
    CHECK(first >= 0.9998);
  }
  return true;
}

}  // namespace

TEST_CASE("ane products: a shared prefill matches the GPU alone") {
  for (const auto& [matrices, down] :
       {std::pair{SdxDtype::kQ4K, SdxDtype::kQ5_0}, std::pair{SdxDtype::kQ4K, SdxDtype::kQ8_0},
        std::pair{SdxDtype::kQ6K, SdxDtype::kQ8_0}}) {
    TinyConfig c = mixture(matrices, down);
    // All experts, so that a rounding error cannot make a token go to another one.
    c.top_k = c.n_experts;
    const std::string stem = "products_" + std::string(sydrix::format::traits(matrices).name) +
                             "_" + std::string(sydrix::format::traits(down).name);
    if (!matches_alone(c, stem, manifest({product_set(c, kTokens, kTokens, kMinTokens, 2)}))) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
  }
}

// Graphs that take the first rows of the matrices only, the GPU the others.
json rows_manifest(const TinyConfig& c) {
  json m = manifest({product_set(c, kTokens, kTokens, kMinTokens, 0)});
  m["version"] = 5;
  auto& graphs = m["sets"][0]["graphs"];
  for (auto& [rows, groups] : {std::pair{200, 3}, std::pair{33, 1}}) {
    json& g = graphs[groups == 1 ? 1 : 0];
    g["of"] = g["rows"];
    g["rows"] = rows;
    g["groups"] = groups;
  }
  return m;
}

TEST_CASE("ane products: a graph takes the first rows of a matrix, the GPU the others") {
  const TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ8_0);
  if (!matches_alone(c, "products_rows", rows_manifest(c))) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
}

TEST_CASE("ane products: two chunks at once compute what they compute one after the other") {
  const TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ8_0);
  auto fx = load_pair(c, "products_pair", manifest({product_set(c, kTokens, kTokens, 1, 2)}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  for (const uint32_t second : {1U, 7U, 31U, 32U}) {
    const auto tokens = token_seq(32 + second, c.vocab, 7);
    CHECK(prefill(*fx->shared, tokens) == prefill(*fx->shared, tokens, 32));
  }
}

TEST_CASE("ane products: a shared pass has the GPU do what its record says") {
  TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ4K);
  c.n_layers = 2;
  for (const auto& [name, graphs] :
       {std::pair{"shared-experts", manifest({product_set(c, kTokens, kTokens, 1, 2)})},
        std::pair{"shared-rows", rows_manifest(c)}}) {
    auto fx = load_pair(c, "products_commands", graphs);
    if (!fx) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
    const auto tokens = token_seq(2 * kTokens, c.vocab, 5);
    sydrix::test::CommandRecord record(*fx->runtime, name);
    for (const uint32_t n : {kTokens, 2 * kTokens}) {
      record.add(std::to_string(n) + " tokens", [&] {
        g_runs = 0;
        prefill(*fx->shared, std::span(tokens).first(n));
        CHECK(g_runs > 0);
      });
    }
    record.check();
  }
}

TEST_CASE("ane products: a deep model does not block itself") {
  // Everything stays open until the encoding thread serves the graphs: far more calls than the 64
  // command buffers that a queue has room for.
  TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.n_layers = 48;
  auto fx = load_pair(c, "products_deep",
                      manifest(json::array({product_set(c, kTokens, kTokens, kMinTokens, 1)})));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  g_runs = 0;
  CHECK(!prefill(*fx->shared, token_seq(2 * kTokens, c.vocab, 9), kExact).empty());
  CHECK(fx->shared->products() != nullptr);
  CHECK(g_runs > 64);
}

TEST_CASE("ane products: a pass takes the smallest graphs that hold its chunks") {
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  // The first two sets have their graphs in common, and all of them the surfaces of the weights.
  auto fx = load_pair(c, "products_sets",
                      manifest({product_set(c, 32, 64, 16, 1), product_set(c, 64, 64, 65, 2),
                                product_set(c, 128, 128, 129, 2)}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  CHECK(g_loads == 6);
  const auto products = fx->shared->products();
  REQUIRE(products != nullptr);
  const double now = sydrix::core::monotonic_seconds();
  CHECK(products->tokens() == 128);
  CHECK(!products->next_pass(15, 0, now).set);
  CHECK(products->next_pass(16, 0, now).set == 0U);
  CHECK(products->next_pass(256, 0, now).set == 2U);
  CHECK(!products->next_pass(40, 0, now + 60.0).set);  // asleep by then
  CHECK(products->next_pass(60, 0, now + 60.0).set == 0U);
  const auto tokens = token_seq(256, c.vocab, 5);
  // Calls of whole products and of experts per graph size: 4 layers, 2 chunks, 2 products each.
  for (const auto& [n, graph, calls] : {std::tuple{48U, 64U, 1}, std::tuple{128U, 64U, 2},
                                        std::tuple{160U, 128U, 2}, std::tuple{256U, 128U, 2}}) {
    const auto part = std::span(tokens).first(n);
    const auto want = prefill(*fx->plain, part);
    g_runs_of.clear();
    CHECK(sydrix::test::cosine(prefill(*fx->shared, part), want) >= 0.999);
    CHECK(g_runs_of[graph] == 16);
    const int experts = g_runs_of[graph / 2];
    CHECK(experts > 0 && experts <= 8 * calls);
    CHECK(g_runs_of.size() == 2);
  }
  products->share_only({});
  g_runs = 0;
  CHECK(prefill(*fx->shared, tokens) == prefill(*fx->plain, tokens));
  CHECK(g_runs == 0);
}

TEST_CASE("ane products: a trace has every op of both chunks and what the graphs are filled with") {
  using sydrix::core::TraceUnit;
  const TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ8_0);
  auto fx = load_pair(c, "products_trace", manifest({product_set(c, kTokens, kTokens, 1, 2)}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto profiler = sydrix::backends::metal::OpProfiler::create(*fx->runtime->gpu());
  if (!profiler.is_ok()) {
    SKIP("this GPU cannot time ops");
  }
  const auto tokens = token_seq(2 * kTokens, c.vocab, 3);
  // Embeds once per chunk; whole products use as much of their graphs as the chunk has tokens.
  for (const uint32_t n : {2 * kTokens, kTokens}) {
    auto s = make_session(*fx->shared, 512);
    REQUIRE(s != nullptr);
    sydrix::core::Trace trace(100'000);
    profiler.value()->reset();
    profiler.value()->set_trace(&trace);
    s->set_profiler(profiler.value().get());
    CHECK(s->prefill(std::span(tokens).first(n)).is_ok());
    CHECK(profiler.value()->dropped() == 0);
    uint64_t chunks = 0;
    for (const auto& op : profiler.value()->totals()) {
      chunks += op.op == "embed" ? op.count : 0;
    }
    CHECK(chunks == 2);
    double used = 0.0;
    double padded = 0.0;
    for (const auto& e : trace.events()) {
      if (e.unit == TraceUnit::kAne) {
        CHECK(e.flops <= e.padded_flops);
        const bool whole = e.name != "experts";
        used += whole ? static_cast<double>(e.flops) : 0.0;
        padded += whole ? static_cast<double>(e.padded_flops) : 0.0;
      }
    }
    CHECK(std::abs(used / padded - n / (2.0 * kTokens)) < 1e-9);
  }
}

TEST_CASE("ane products: a failing call and a result that is not finite leave it to the GPU") {
  const TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ8_0);
  const auto tokens = token_seq(2 * kTokens, c.vocab, 9);
  for (const bool overflow : {false, true}) {
    for (const int at : {0, 1, 5, 11}) {
      auto fx = load_pair(c, "products_fail",
                          manifest({product_set(c, kTokens, kTokens, kMinTokens, 2)}));
      if (!fx) {
        SKIP("GPU runtime / metallib / Neural Engine unavailable");
      }
      const auto want = prefill(*fx->plain, tokens);
      g_runs = 0;
      (overflow ? g_overflow_at : g_fail_at) = at;
      CHECK(prefill(*fx->shared, tokens) == want);
      g_fail_at = g_overflow_at = -1;
      if (!overflow) {
        CHECK(g_runs == at + 1);  // nothing runs after the failure
        CHECK(fx->shared->products() == nullptr);
        CHECK(fx->runtime->memory().usage().of(sydrix::resource::MemCategory::kNeuralEngine) == 0);
        CHECK(prefill(*fx->shared, tokens) == want);
      }
    }
  }
}

TEST_CASE("ane products: a pass that is given up leaves the session as it was") {
  const TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ8_0);
  auto fx = load_pair(c, "products_give_up", manifest({product_set(c, kTokens, kTokens, 1, 2)}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(kExact + 2 * kTokens, c.vocab, 9);
  const auto prompt = std::span(tokens);
  const auto want = prefill(*fx->shared, tokens, kExact);
  g_runs = 0;
  prefill(*fx->shared, tokens, kExact);
  const int whole = g_runs;
  // Before the pass, and before each of its layers.
  for (uint32_t before = 0; before <= c.n_layers; ++before) {
    auto s = make_session(*fx->shared, 512);
    REQUIRE(s != nullptr);
    REQUIRE(s->prefill(prompt.first(kExact)).is_ok());
    uint32_t left = before;
    g_runs = 0;
    CHECK(s->prefill(prompt.subspan(kExact),
                     {[](void* n) { return (*static_cast<uint32_t*>(n))-- > 0; }, &left})
              .is_ok());
    CHECK(g_runs < whole);
    CHECK(s->n_tokens() == kExact);
    CHECK(fx->shared->products() != nullptr);  // nothing has failed
    REQUIRE(s->prefill(prompt.subspan(kExact)).is_ok());
    CHECK(std::ranges::equal(s->pending_logits(), want));
  }
}

TEST_CASE("ane products: they may take the headroom down to its minimum") {
  constexpr uint64_t kMiB = 1ULL << 20;
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  json set = product_set(c, kTokens, kTokens, kMinTokens, 2);
  set["graphs"][0]["bytes"] = 300 * kMiB;  // what is said to be locked for it
  auto fx = load_pair(c, "products_headroom", manifest({set}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& rt = *fx->runtime;
  const auto path = sydrix::test::test_tmp_dir() / "products_headroom.sdx";
  sydrix::runtime::LoadOptions with;
  with.calib_dir = sydrix::test::test_tmp_dir() / "products_headroom_calib";
  with.ane_weight_bits = 8;
  with.ane_frameworks = kFake;
  fx->shared.reset();
  fx->plain.reset();
  for (const uint64_t spare : {900 * kMiB, 200 * kMiB}) {  // beyond the minimum
    sydrix::resource::SystemMemorySnapshot fake;
    fake.valid = true;
    fake.total_bytes = 16 * 1024 * kMiB;
    fake.pressure = sydrix::resource::PressureLevel::kNormal;
    fake.reclaimable_bytes = 1024 * kMiB + spare;  // the full headroom is out of reach
    rt.memory().set_system_policy([fake]() { return fake; }, 2048 * kMiB, 1024 * kMiB);
    auto model = sydrix::runtime::Model::load(rt, path, with);
    REQUIRE(model.is_ok());
    const auto session = make_session(*model.value(), 512);
    CHECK(session != nullptr);  // with or without them
    CHECK((model.value()->products() != nullptr) == (spare > 300 * kMiB));
    CHECK(rt.memory().headroom_bytes() >= 1024 * kMiB);
    CHECK(rt.memory().headroom_bytes() < 2048 * kMiB);
  }
}

TEST_CASE("ane products: the first tokens of a context are the GPU's own") {
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto fx = load_pair(c, "products_first", manifest({product_set(c, kTokens, kTokens, 1, 2)}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const sydrix::runtime::SessionOptions options{.max_context = 512, .max_chunk = 512};
  const size_t exact = kExact;
  const auto run = [&](sydrix::runtime::Model& model, std::initializer_list<size_t> ends) {
    auto s = sydrix::runtime::Session::create(model, options);
    CHECK(s.is_ok());
    if (!s.is_ok()) {
      return std::vector<float>{};
    }
    const auto tokens = token_seq(*(ends.end() - 1), c.vocab, 5);
    size_t from = 0;
    for (const size_t end : ends) {
      CHECK(s.value()->prefill(std::span(tokens).subspan(from, end - from)).is_ok());
      from = end;
    }
    const auto l = s.value()->pending_logits();
    return std::vector<float>(l.begin(), l.end());
  };
  g_runs = 0;
  CHECK(run(*fx->shared, {exact}) == run(*fx->plain, {exact}));
  CHECK(run(*fx->shared, {3, exact}) == run(*fx->plain, {3, exact}));
  CHECK(g_runs == 0);
  // The rest is shared, whether it comes in the same call or not.
  const auto want = run(*fx->shared, {exact, 2 * kTokens});
  CHECK(g_runs > 0);
  CHECK(run(*fx->shared, {2 * kTokens}) == want);
  CHECK(run(*fx->shared, {5, 2 * kTokens}) == run(*fx->shared, {5, exact, 2 * kTokens}));
}

TEST_CASE("ane products: a session's state goes first, then the fastest graphs that still fit") {
  using sydrix::resource::MemCategory;
  constexpr uint64_t kMiB = 1ULL << 20;
  TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.context_length = 1U << 16;
  json small = product_set(c, 64, 64, 16, 2);
  json large = product_set(c, 128, 128, 16, 2);  // twice the tokens in less than twice the time
  small["graphs"][0]["bytes"] = 100 * kMiB;
  large["graphs"][0]["bytes"] = 100 * kMiB;
  auto fx = load_pair(c, "products_choice", manifest({small, large}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& ledger = fx->runtime->memory();
  REQUIRE(fx->shared->products() != nullptr);
  CHECK(fx->shared->products()->sets() == 2);
  const uint64_t both = ledger.usage().of(MemCategory::kNeuralEngine);
  CHECK(both >= 200 * kMiB);
  ledger.set_budget(ledger.usage().total + 40 * kMiB);  // enough for a small session

  // This context fits only without the graphs; it leaves room for one of the two sets.
  const auto wanted = static_cast<uint32_t>((ledger.available() + 40 * kMiB) /
                                            fx->shared->plan().state_bytes_per_position);
  REQUIRE(wanted < c.context_length);
  {
    const auto session = make_session(*fx->shared, wanted);
    REQUIRE(session != nullptr);
    CHECK(session->max_context() == wanted);
    const auto products = fx->shared->products();
    REQUIRE(products != nullptr);
    CHECK(products->sets() == 1);
    CHECK(products->tokens() == 128);
    g_runs = 0;
    CHECK(session->prefill(token_seq(256, c.vocab, 5)).is_ok());
    CHECK(g_runs > 0);
  }
  // With the room back, all of them.
  CHECK(make_session(*fx->shared, 512) != nullptr);
  REQUIRE(fx->shared->products() != nullptr);
  CHECK(fx->shared->products()->sets() == 2);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == both);
}

TEST_CASE("ane products: the plan is in the schedule, or in a file of its own as it used to be") {
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  const auto calib = sydrix::test::test_tmp_dir() / "products_places";
  const auto dir = calib / "ane" / "products_places" / "fake-8bit";
  std::filesystem::remove_all(calib);
  std::filesystem::create_directories(dir);
  const json one = manifest({product_set(c, 32, 64, 16, 1)});
  const json two = manifest({product_set(c, 32, 64, 16, 1), product_set(c, 64, 64, 65, 2)});
  // The sets that are found; 0: nothing.
  const auto sets = [&](const json& plan, uint32_t bits = 8) -> size_t {
    const auto found = sydrix::runtime::find_products(plan, dir.parent_path(), bits, kFake);
    CHECK((!found || found->dir == dir));
    return found ? found->manifest.sets.size() : 0;
  };
  const auto in_schedule = [](const json& plan) {  // as it is read from a file
    return json::parse(schedule_with(plan).dump())["neural_engine"];
  };
  CHECK(sets(json()) == 0);
  CHECK(sets(in_schedule(two)) == 2);
  std::ofstream(dir / "products.json") << one.dump();
  CHECK(sets(json()) == 1);
  CHECK(sets(in_schedule(two)) == 2);  // the newer one
  CHECK(sets(in_schedule(two), 4) == 0);
  json other = in_schedule(two);
  other["framework"] = "another";
  CHECK(sets(other) == 0);
  json broken = in_schedule(two);
  broken["wake_ms"] = "long";
  CHECK(sets(broken) == 0);

  // A caller that says how the GPU works still gets the Neural Engine's part.
  auto runtime = sydrix::test::make_runtime();
  if (!runtime || (runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    SKIP("GPU runtime / Neural Engine unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(c, "products_places.sdx");
  std::ofstream(calib / "products_places.schedule.json") << schedule_with(two).dump();
  sydrix::runtime::LoadOptions with;
  with.calib_dir = calib;
  with.ane_weight_bits = 8;
  with.ane_frameworks = kFake;
  with.schedule.emplace();
  with.schedule->set("passes", "side_by_side", 1);
  const auto source = sydrix::runtime::find_model(*runtime, path, with);
  REQUIRE(source.is_ok());
  CHECK(source.value().schedule.sections().contains("passes"));
  REQUIRE(source.value().products.has_value());
  CHECK(source.value().products->manifest.sets.size() == 2);

  // Numbers for the GPU that this engine does not know say nothing against the Neural Engine's.
  json file = schedule_with(two);
  file["sections"]["passes"]["of_later"] = 1;
  std::ofstream(calib / "products_places.schedule.json") << file.dump();
  with.schedule.reset();
  auto model = sydrix::runtime::Model::load(*runtime, path, with);
  REQUIRE(model.is_ok());
  CHECK(make_session(*model.value(), 512) != nullptr);  // loads the graphs
  REQUIRE(model.value()->products() != nullptr);
  CHECK(model.value()->products()->sets() == 2);
}

TEST_CASE("ane products: products.json is checked") {
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  const auto path = sydrix::test::test_tmp_dir() / "products_check.json";
  const auto reads = [&](const char* key, const json& value) {
    json m = manifest({product_set(c, 32, 64, 16, 1), product_set(c, 64, 64, 65, 2)});
    if (key != nullptr) {
      m[json::json_pointer(key)] = value;
    }
    std::ofstream(path) << m.dump();
    return sydrix::format::read_ane_products(path).is_ok();
  };
  CHECK(reads(nullptr, nullptr));
  CHECK(!reads("/version", 2));
  CHECK(!reads("/alone_ms", json::array()));
  CHECK(!reads("/alone_ms/1/0", 10));  // not increasing
  CHECK(!reads("/alone_ms/1/1", -1.0));
  CHECK(!reads("/wake_ms", "long"));
  CHECK(!reads("/context_ms", nullptr));
  CHECK(reads("/exact_first_tokens", 0));
  CHECK(!reads("/exact_first_tokens", nullptr));
  CHECK(!reads("/exact_first_tokens", -1));
  CHECK(!reads("/sets/0/context_ms", -1.0));
  CHECK(!reads("/sets/0/pass_ms/1/0", 65));  // more than two chunks
  CHECK(!reads("/sets/0/pass_ms/0", 3));
  CHECK(!reads("/sets/0/experts_head", 9));
  CHECK(!reads("/framework", 3));
  CHECK(!reads("/sets", json::array()));
  CHECK(!reads("/sets/1/tokens", 31));  // decreasing
  CHECK(!reads("/sets/1/tokens", 65));  // more than its graphs hold
  CHECK(!reads("/sets/0/graphs", json::array()));
  CHECK(!reads("/sets/0/graphs/0/kind", "sum"));
  CHECK(!reads("/sets/0/graphs/0/rows", 0));
  CHECK(!reads("/sets/0/graphs/2/calls", 0));
  CHECK(!reads("/sets/0/graphs/2/shrink", 0));
  CHECK(!reads("/sets/0/graphs/0/file", "../x"));  // nothing outside the directory
  CHECK(!reads("/sets/0/graphs/0/file", ".."));
}

TEST_CASE("ane products: a product is cut into groups of rows, as far as it has rows") {
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  const auto path = sydrix::test::test_tmp_dir() / "products_groups.json";
  const uint32_t qkv_rows = (c.n_heads + 2 * c.n_kv_heads) * c.head_dim;
  // The first graph of the first set is a product of qkv_rows rows; `edit` changes the manifest.
  const auto read = [&](uint32_t version, const std::function<void(json&)>& edit) {
    json m = manifest({product_set(c, 32, 64, 16, 1), product_set(c, 64, 64, 65, 2)});
    m["version"] = version;
    edit(m);
    std::ofstream(path) << m.dump();
    return sydrix::format::read_ane_products(path);
  };
  const auto groups = [&](const json& value) {
    return [value](json& m) { m["sets"][0]["graphs"][0]["groups"] = value; };
  };
  const auto none = [](json&) {};

  // Version 4 keeps what it says, and a graph that says nothing is one block.
  auto r = read(4, groups(3));
  REQUIRE(r.is_ok());
  CHECK(r.value().sets[0].graphs[0].groups == 3);
  CHECK(r.value().sets[0].graphs[1].groups == 1);
  CHECK(r.value().sets[1].graphs[0].groups == 1);
  r = read(4, groups(qkv_rows));  // a row each is as far as it goes
  REQUIRE(r.is_ok());
  CHECK(r.value().sets[0].graphs[0].groups == qkv_rows);

  // Version 3 has no groups: its products are one block.
  r = read(3, none);
  REQUIRE(r.is_ok());
  CHECK(r.value().sets[0].graphs[0].groups == 1);
  r = read(4, none);
  REQUIRE(r.is_ok());
  CHECK(r.value().sets[0].graphs[0].groups == 1);

  // Version 5 says of how many rows the graph has the first ones; the others have all of them.
  const auto of = [&](const json& value) {
    return [value](json& m) { m["sets"][0]["graphs"][0]["of"] = value; };
  };
  r = read(5, of(qkv_rows + 1));
  REQUIRE(r.is_ok());
  CHECK(r.value().sets[0].graphs[0].rows == qkv_rows);
  CHECK(r.value().sets[0].graphs[0].of == qkv_rows + 1);
  CHECK(r.value().sets[0].graphs[1].of == r.value().sets[0].graphs[1].rows);
  CHECK(!read(5, of(qkv_rows - 1)).is_ok());
  CHECK(!read(5, of(0)).is_ok());
  CHECK(!read(5, of("all")).is_ok());

  // No block without a row, and no zero or other number of them that is not one.
  CHECK(!read(4, groups(qkv_rows + 1)).is_ok());
  CHECK(!read(4, groups(0)).is_ok());
  CHECK(!read(4, groups(-1)).is_ok());
  CHECK(!read(4, groups(2.5)).is_ok());
  CHECK(!read(4, groups("2")).is_ok());
  CHECK(!read(4, groups(nullptr)).is_ok());
  CHECK(!read(6, none).is_ok());  // newer than the reader
  CHECK(!read(2, none).is_ok());  // older than it reads
}

TEST_CASE("command stream: two streams take turns on one queue") {
  using sydrix::backends::metal::Interleaver;
  auto runtime = sydrix::test::make_runtime_without_kernels();
  if (!runtime) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto queue = NS::TransferPtr(runtime->gpu()->device()->newCommandQueue());
  auto cell =
      NS::TransferPtr(runtime->gpu()->device()->newBuffer(16, MTL::ResourceStorageModeShared));
  const auto write = [&](MTL::CommandBuffer* cb, uint8_t value) {
    auto* e = cb->blitCommandEncoder();
    e->fillBuffer(cell.get(), NS::Range(0, 16), value);
    e->endEncoding();
  };
  Interleaver order(queue.get(), /*lead=*/2);
  // Committed in the opposite order: 0, 0, 1, 0, 1 is the order on the queue.
  MTL::CommandBuffer* a = order.next(0);
  const uint32_t first = order.place(0);
  order.end_turn(0);
  MTL::CommandBuffer* b = order.next(0);
  const uint32_t second = order.place(0);
  order.end_turn(0);
  MTL::CommandBuffer* other = order.next(1);
  CHECK(first < second);
  CHECK(second < order.place(1));
  write(a, 1);
  write(b, 2);
  write(other, 3);
  other->commit();
  b->commit();
  CHECK(other->status() < MTL::CommandBufferStatusCompleted);
  a->commit();
  order.close(0);
  order.close(1);
  other->waitUntilCompleted();
  CHECK(static_cast<const uint8_t*>(cell->contents())[0] == 3);
}

TEST_CASE("command stream: the driver does not join the ops of a shared queue") {
  using sydrix::backends::metal::CommandStream;
  using sydrix::backends::metal::Encoding;
  using sydrix::backends::metal::Interleaver;
  auto runtime = sydrix::test::make_runtime();
  if (!runtime) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto samples = runtime->gpu()->new_timestamp_buffer(8);
  if (!samples.is_ok()) {
    SKIP("the GPU cannot time encoders");
  }
  auto queue = NS::TransferPtr(runtime->gpu()->device()->newCommandQueue());
  sydrix::backends::metal::AutoreleaseScope pool;
  // Metal hands out the same encoder again, label and all, when it joins two.
  const auto* name = NS::String::string("first", NS::UTF8StringEncoding);
  Interleaver order(queue.get(), /*lead=*/2);
  CommandStream shared(
      queue.get(),
      {.encoding = Encoding::kShared, .samples = samples.value().get(), .order = &order});
  shared.begin("a")->raw()->setLabel(name);
  CHECK(shared.begin("b")->raw()->label() == nullptr);
  shared.commit();
  order.close(0);
  order.close(1);
  CHECK(shared.sync().is_ok());
}

TEST_CASE("command stream: ops that are kept apart outlast the room for their times") {
  using sydrix::backends::metal::CommandStream;
  using sydrix::backends::metal::Encoding;
  auto runtime = sydrix::test::make_runtime();
  if (!runtime) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto samples = runtime->gpu()->new_timestamp_buffer(4);
  if (!samples.is_ok()) {
    SKIP("the GPU cannot time encoders");
  }
  auto queue = NS::TransferPtr(runtime->gpu()->device()->newCommandQueue());
  sydrix::backends::metal::AutoreleaseScope pool;
  const auto* name = NS::String::string("before", NS::UTF8StringEncoding);
  for (const bool apart : {false, true}) {
    CommandStream stream(queue.get(), {.encoding = apart ? Encoding::kApart : Encoding::kJoined,
                                       .samples = apart ? samples.value().get() : nullptr});
    for (int op = 0; op < 9; ++op) {  // more than there is room for
      auto* encoder = stream.begin("op")->raw();
      CHECK((encoder->label() == nullptr) == (apart || op == 0));
      encoder->setLabel(name);
    }
    CHECK(stream.sync().is_ok());
  }
}

TEST_CASE(
    "ane products: giving back a session's state gives the graphs back, and the next one has "
    "them") {
  using sydrix::resource::MemCategory;
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  json small = product_set(c, 64, 64, 16, 2);
  json large = product_set(c, 128, 128, 16, 2);
  small["graphs"][0]["bytes"] = 100ULL << 20;
  large["graphs"][0]["bytes"] = 100ULL << 20;
  auto fx = load_pair(c, "products_return", manifest({small, large}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& ledger = fx->runtime->memory();
  const auto s = make_session(*fx->shared, 512);
  REQUIRE(s != nullptr);
  REQUIRE(fx->shared->products() != nullptr);
  const uint32_t sets = fx->shared->products()->sets();
  const uint64_t held = ledger.usage().of(MemCategory::kNeuralEngine);
  CHECK(sets == 2);
  CHECK(held > 0);

  s->release_state();
  CHECK(ledger.usage().of(MemCategory::kState) == 0);
  CHECK(ledger.usage().of(MemCategory::kActivations) == 0);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == 0);
  CHECK(fx->shared->products() == nullptr);

  const auto again = make_session(*fx->shared, 512);
  REQUIRE(again != nullptr);
  REQUIRE(fx->shared->products() != nullptr);
  CHECK(fx->shared->products()->sets() == sets);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == held);
}

TEST_CASE(
    "ane products: memory pressure during a generation gives the graphs back like an idle "
    "release, and the next session has them") {
  using sydrix::resource::MemCategory;
  using sydrix::resource::PressureLevel;
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  json small = product_set(c, 64, 64, 16, 2);
  json large = product_set(c, 128, 128, 16, 2);
  small["graphs"][0]["bytes"] = 100ULL << 20;
  large["graphs"][0]["bytes"] = 100ULL << 20;
  auto fx = load_pair(c, "products_pressure", manifest({small, large}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& rt = *fx->runtime;
  auto& ledger = rt.memory();
  const auto s = make_session(*fx->shared, 512);
  REQUIRE(s != nullptr);
  REQUIRE(fx->shared->products() != nullptr);
  const uint32_t sets = fx->shared->products()->sets();
  const uint64_t held = ledger.usage().of(MemCategory::kNeuralEngine);
  CHECK(sets == 2);
  CHECK(held > 0);
  CHECK(s->prefill(token_seq(8, c.vocab, 2)).is_ok());

  // Critical pressure arrives while the second token is being accepted.
  uint32_t seen = 0;
  const auto on_token = [&](int32_t) {
    if (++seen == 2) {
      auto critical = sydrix::test::healthy_memory();
      critical.pressure = PressureLevel::kCritical;
      rt.watchdog().evaluate_now(critical, sydrix::core::monotonic_seconds() + 1.0);
    }
    return true;
  };
  sydrix::runtime::GenerateOptions options;
  options.max_tokens = 50;
  sydrix::runtime::GenerateResult result;
  const double t0 = sydrix::core::monotonic_seconds();
  CHECK(s->generate(options, on_token, result).is_ok());
  CHECK(sydrix::core::monotonic_seconds() - t0 < 1.0);
  CHECK(result.reason == sydrix::runtime::FinishReason::kMemoryPressure);
  CHECK(result.n_tokens == 2);
  CHECK(s->state_released());
  const auto usage = ledger.usage();
  CHECK(usage.of(MemCategory::kState) == 0);
  CHECK(usage.of(MemCategory::kActivations) == 0);
  CHECK(usage.of(MemCategory::kNeuralEngine) == 0);
  CHECK(usage.total == usage.of(MemCategory::kWeights));
  CHECK(fx->shared->products() == nullptr);

  // The pressure is over: the model was not reloaded, and the next session has what was given back.
  rt.watchdog().start_over();
  const auto again = make_session(*fx->shared, 512);
  REQUIRE(again != nullptr);
  REQUIRE(fx->shared->products() != nullptr);
  CHECK(fx->shared->products()->sets() == sets);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == held);
}

TEST_CASE("ane products: after a call has failed, no session gets any until the model is loaded") {
  using sydrix::resource::MemCategory;
  const TinyConfig c = mixture(SdxDtype::kQ4K, SdxDtype::kQ8_0);
  auto fx = load_pair(c, "products_failed_for_good",
                      manifest({product_set(c, kTokens, kTokens, kMinTokens, 2)}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto s = make_session(*fx->shared, 512);
  REQUIRE(s != nullptr);
  REQUIRE(fx->shared->products() != nullptr);
  g_runs = 0;
  g_fail_at = 1;
  CHECK(s->prefill(token_seq(2 * kTokens, c.vocab, 9)).is_ok());  // on the GPU alone from then on
  g_fail_at = -1;
  CHECK(fx->shared->products() == nullptr);

  s->release_state();
  const auto again = make_session(*fx->shared, 512);
  REQUIRE(again != nullptr);
  CHECK(fx->shared->products() == nullptr);
  CHECK(fx->runtime->memory().usage().of(MemCategory::kNeuralEngine) == 0);
}

TEST_CASE("ane products: the estimate equals what the graphs and the session hold, to the byte") {
  using sydrix::resource::MemCategory;
  constexpr uint64_t kMiB = 1ULL << 20;
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  json small = product_set(c, 64, 64, 16, 2);
  json large = product_set(c, 128, 128, 16, 2);
  small["graphs"][0]["bytes"] = 100 * kMiB;
  large["graphs"][0]["bytes"] = 100 * kMiB;
  auto fx = load_pair(c, "products_estimate", manifest({small, large}));
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto path = sydrix::test::test_tmp_dir() / "products_estimate.sdx";
  sydrix::runtime::LoadOptions with;
  with.calib_dir = sydrix::test::test_tmp_dir() / "products_estimate_calib";
  with.ane_weight_bits = 8;
  with.ane_frameworks = kFake;
  // What loading sees of the file, which is what the estimate starts from.
  const auto source = sydrix::runtime::find_model(*fx->runtime, path, with);
  REQUIRE(source.is_ok());
  CHECK(source.value().products.has_value());
  CHECK(source.value().plan.prefill_rows == fx->shared->plan().prefill_rows);
  CHECK(source.value().plan.scratch_bytes(source.value().plan.prefill_rows) ==
        fx->shared->plan().scratch_bytes(fx->shared->plan().prefill_rows));
  fx->shared.reset();
  fx->plain.reset();

  auto& ledger = fx->runtime->memory();
  const sydrix::runtime::SessionOptions asked{.max_context = 512, .max_chunk = 512};
  const auto alone = sydrix::runtime::estimate_memory(*fx->runtime, path, {}, asked);
  REQUIRE(alone.is_ok());
  CHECK(alone.value().neural_engine_bytes == 0);
  const uint64_t held = alone.value().total_bytes;
  const auto all = sydrix::runtime::estimate_memory(*fx->runtime, path, with, asked);
  REQUIRE(all.is_ok());
  const uint64_t both = all.value().neural_engine_bytes;
  CHECK(both >= 200 * kMiB);

  // Room for both sets of graphs, and then for one of them, but not for both.
  for (const uint64_t budget : {uint64_t{8} << 30, held + both - kMiB}) {
    ledger.set_budget(budget);
    const auto est = sydrix::runtime::estimate_memory(*fx->runtime, path, with, asked);
    REQUIRE(est.is_ok());
    CHECK(est.value().fits);
    CHECK((est.value().neural_engine_bytes == both) == (budget > held + both));
    CHECK(est.value().neural_engine_bytes > 0);
    auto model = sydrix::runtime::Model::load(*fx->runtime, path, with);
    REQUIRE(model.is_ok());
    auto session = sydrix::runtime::Session::create(*model.value(), asked);
    REQUIRE(session.is_ok());
    const auto usage = ledger.usage();
    CHECK(usage.of(MemCategory::kWeights) == est.value().weight_bytes);
    CHECK(usage.of(MemCategory::kActivations) == est.value().activations_bytes);
    CHECK(usage.of(MemCategory::kState) == est.value().state_bytes);
    CHECK(usage.of(MemCategory::kNeuralEngine) == est.value().neural_engine_bytes);
    CHECK(usage.total == est.value().total_bytes);
    // The four parts that sdx_stats reports are all there is.
    CHECK(usage.total == usage.of(MemCategory::kWeights) + usage.of(MemCategory::kState) +
                             usage.of(MemCategory::kActivations) +
                             usage.of(MemCategory::kNeuralEngine));
  }
}

TEST_CASE("ane products: the rows of a matrix of two parts, cut through their boundary") {
  using sydrix::format::MatrixRef;
  constexpr uint32_t kCols = 64;
  constexpr uint32_t kFirst = 40;  // rows of the first part; the second has 60
  MatrixRef m;
  m.parts.push_back({.w = {.offset = 0, .bytes = 1, .dtype = SdxDtype::kQ8_0, .present = true},
                     .row0 = 0,
                     .rows = kFirst});
  m.parts.push_back({.w = {.offset = 1000, .bytes = 1, .dtype = SdxDtype::kF16, .present = true},
                     .row0 = kFirst,
                     .rows = 60});
  const auto cut = [&](uint32_t first, uint32_t rows) {
    MatrixRef out;
    sydrix::format::append_rows(m, kCols, first, rows, first, out);
    return out;
  };
  // The graph's rows, then the GPU's: together every row once, as rows of the stored tensors.
  const MatrixRef head = cut(0, 50);
  const MatrixRef rest = cut(50, 50);
  REQUIRE(head.parts.size() == 2);
  REQUIRE(rest.parts.size() == 1);
  CHECK(head.parts[0].row0 == 0 && head.parts[0].rows == kFirst);
  CHECK(head.parts[0].first_row == 0 && head.parts[0].stored_rows == kFirst);
  CHECK(head.parts[1].row0 == kFirst && head.parts[1].rows == 10);
  CHECK(head.parts[1].first_row == 0 && head.parts[1].stored_rows == 60);
  CHECK(rest.parts[0].w.offset == 1000);
  CHECK(rest.parts[0].row0 == 50 && rest.parts[0].rows == 50);
  CHECK(rest.parts[0].first_row == 10 && rest.parts[0].stored_rows == 60);
  CHECK(rest.parts[0].stored_cols == kCols);
  // At the boundary itself, and in the first part only.
  const MatrixRef boundary = cut(kFirst, 60);
  REQUIRE(boundary.parts.size() == 1);
  CHECK(boundary.parts[0].first_row == 0 && boundary.parts[0].row0 == kFirst);
  const MatrixRef inside = cut(8, 16);
  REQUIRE(inside.parts.size() == 1);
  CHECK(inside.parts[0].row0 == 8 && inside.parts[0].first_row == 8 &&
        inside.parts[0].stored_rows == kFirst);
}

TEST_CASE("ane products: the estimate loads a graph again unless it is the same part of a matrix") {
  const TinyConfig c = mixture(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  const auto path = sydrix::test::write_tiny_model(c, "products_covers.sdx");
  const auto header = sydrix::format::read_sdx_header(path);
  REQUIRE(header.is_ok());
  const auto plan = sydrix::runtime::build_execution_plan(header.value());
  REQUIRE(plan.is_ok());
  const auto manifest_path = sydrix::test::test_tmp_dir() / "products_covers.json";
  // What the estimate says of sets of the same chunk size, whose first graph is `first` (the
  // second one is the same everywhere).
  const auto bytes = [&](const std::vector<json>& firsts) -> uint64_t {
    std::vector<json> sets;
    for (const json& first : firsts) {
      json set = product_set(c, kTokens, kTokens, kMinTokens, 0);
      set["graphs"][0] = first;
      sets.push_back(std::move(set));
    }
    json m = manifest(sets);
    m["version"] = 5;
    std::ofstream(manifest_path) << m.dump();
    const auto read = sydrix::format::read_ane_products(manifest_path);
    CHECK(read.is_ok());
    if (!read.is_ok()) {
      return 0;
    }
    return sydrix::runtime::AneProducts::bytes_of({nullptr, {}, read.value()}, plan.value());
  };
  const json whole = product_set(c, kTokens, kTokens, kMinTokens, 0)["graphs"][0];
  const auto graph = [&](const char* file, uint32_t rows, uint32_t of) {
    json g = whole;
    g["file"] = file;
    g["rows"] = rows;
    g["of"] = of;
    return g;
  };
  const uint32_t rows = whole["rows"].get<uint32_t>();
  const uint64_t first = bytes({whole});
  // The same graph in another set of the same chunk size is loaded once.
  CHECK(bytes({whole, whole}) == first);
  // Rows of the same file that are those of another matrix are a graph of their own, with weights
  // of their own, as rows of another file are; the same rows of the same matrix lend theirs.
  const uint64_t same_file = bytes({whole, graph("qkv64", rows, rows + 16)}) - first;
  const uint64_t other_file = bytes({whole, graph("other", rows, rows + 16)}) - first;
  const uint64_t same_rows = bytes({whole, graph("other", rows, rows)}) - first;
  CHECK(same_file > 0);
  CHECK(same_file == other_file);
  CHECK(same_rows < other_file);
}
