// Prefill shared with the Neural Engine (ADR-010): FFNs, QKV projections, experts. Driven by a
// stand-in framework that computes its share on the CPU: everything above backends/ane is tested
// without Core ML.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/ane/graph_set.hpp"
#include "core/clock.hpp"
#include "format/ane_manifest.hpp"
#include "format/sdx_file.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_forward.hpp"
#include "runtime/memory_estimate.hpp"
#include "runtime/model_source.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using nlohmann::json;
using sydrix::Code;
using sydrix::Result;
using sydrix::Status;
using sydrix::backends::ane::Framework;
using sydrix::backends::ane::GraphSet;
using sydrix::backends::ane::GraphSetSpec;
using sydrix::backends::ane::kSlots;
using sydrix::backends::ane::Surface;
using sydrix::format::SdxDtype;
using sydrix::test::EngineFixture;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

constexpr uint32_t kTokens = 64;  // the first prefill chunk of a session
constexpr uint32_t kMinTokens = 16;
constexpr uint32_t kMinTokensAsleep = 150;
constexpr uint32_t kUnits = 256;
constexpr size_t kPage = 16384;

int g_runs = 0;          // calls of FakeGraphSet::run
int g_fail_at = -1;      // the call that fails; -1 = none
int g_overflow_at = -1;  // the call whose result has one value that is not finite; -1 = none
bool g_available = true;

// A "graph" is a file of f32: `experts`, `units`, then with units == 0 one matrix [outputs,
// inputs], else gate [n, hidden], up [n, hidden], down [hidden, n]. n = units, or with experts != 0
// experts * units: input channel hidden + e then scales the units of expert e.
class FakeGraphSet final : public GraphSet {
 public:
  explicit FakeGraphSet(const GraphSetSpec& spec) : spec_(spec) {
    // A stride other than the token count, as surfaces have.
    stride_ = spec.tokens + 32;
    bytes_ = (static_cast<size_t>(stride_) * std::max(spec.channels, spec.out_channels) * 2 +
              kPage - 1) /
             kPage * kPage;
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      in_[slot] = std::aligned_alloc(kPage, bytes_);
      out_[slot] = std::aligned_alloc(kPage, bytes_);
    }
    for (const auto& path : spec.graphs) {
      std::ifstream f(path, std::ios::binary | std::ios::ate);
      auto& w = weights_.emplace_back(static_cast<size_t>(f.tellg()) / sizeof(float));
      f.seekg(0);
      f.read(reinterpret_cast<char*>(w.data()),
             static_cast<std::streamsize>(w.size() * sizeof(float)));
    }
  }
  ~FakeGraphSet() override {
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      std::free(in_[slot]);
      std::free(out_[slot]);
    }
  }
  FakeGraphSet(const FakeGraphSet&) = delete;
  FakeGraphSet& operator=(const FakeGraphSet&) = delete;

  [[nodiscard]] Surface input(uint32_t slot) const override { return {in_[slot], bytes_, stride_}; }
  [[nodiscard]] Surface output(uint32_t slot) const override {
    return {out_[slot], bytes_, stride_};
  }

  Status run(uint32_t index, uint32_t slot) override {
    if (g_runs++ == g_fail_at) {
      return {Code::kDevice, "injected failure"};
    }
    const auto& file = weights_[index];
    const auto experts = static_cast<uint32_t>(file[0]);
    const uint32_t units = static_cast<uint32_t>(file[1]) * std::max(experts, 1U);
    const float* w = file.data() + 2;
    if (units == 0) {
      project(w, slot);
    } else {
      swiglu(w, units, experts, slot);
    }
    // Spoils the last value of the output if this is the call to spoil.
    if (g_runs - 1 == g_overflow_at) {
      const size_t row = size_t{spec_.out_channels} - 1;
      static_cast<__fp16*>(out_[slot])[row * stride_ + spec_.tokens - 1] = -INFINITY;
    }
    return Status::ok();
  }

 private:
  void swiglu(const float* gate, uint32_t units, uint32_t experts, uint32_t slot) {
    const uint32_t H = spec_.out_channels;
    const float* up = gate + static_cast<size_t>(units) * H;
    const float* down = up + static_cast<size_t>(units) * H;
    const auto* x = static_cast<const __fp16*>(in_[slot]);
    auto* y = static_cast<__fp16*>(out_[slot]);
    std::vector<float> act(units);
    for (uint32_t t = 0; t < spec_.tokens; ++t) {
      for (uint32_t u = 0; u < units; ++u) {
        float g = 0.0F;
        float v = 0.0F;
        for (uint32_t c = 0; c < H; ++c) {
          const auto xc = static_cast<float>(x[static_cast<size_t>(c) * stride_ + t]);
          g += gate[static_cast<size_t>(u) * H + c] * xc;
          v += up[static_cast<size_t>(u) * H + c] * xc;
        }
        const size_t channel = H + (experts != 0 ? u / (units / experts) : 0);
        const float p = experts != 0 ? static_cast<float>(x[channel * stride_ + t]) : 1.0F;
        act[u] = p * g / (1.0F + std::exp(-g)) * v;
      }
      for (uint32_t c = 0; c < H; ++c) {
        float s = 0.0F;
        for (uint32_t u = 0; u < units; ++u) {
          s += down[static_cast<size_t>(c) * units + u] * act[u];
        }
        y[static_cast<size_t>(c) * stride_ + t] = static_cast<__fp16>(s);
      }
    }
  }

  void project(const float* w, uint32_t slot) {
    const uint32_t H = spec_.channels;
    const auto* x = static_cast<const __fp16*>(in_[slot]);
    auto* y = static_cast<__fp16*>(out_[slot]);
    for (size_t o = 0; o < spec_.out_channels; ++o) {
      for (uint32_t t = 0; t < spec_.tokens; ++t) {
        float s = 0.0F;
        for (size_t c = 0; c < H; ++c) {
          s += w[o * H + c] * static_cast<float>(x[c * stride_ + t]);
        }
        y[o * stride_ + t] = static_cast<__fp16>(s);
      }
    }
  }

  GraphSetSpec spec_;
  uint32_t stride_;
  size_t bytes_;
  void* in_[kSlots];
  void* out_[kSlots];
  std::vector<std::vector<float>> weights_;
};

Result<std::unique_ptr<GraphSet>> load_fake(const GraphSetSpec& spec) {
  return std::unique_ptr<GraphSet>(std::make_unique<FakeGraphSet>(spec));
}

constexpr Framework kFake[] = {{"fake", [] { return g_available; }, &load_fake}};

// Hidden and unit counts a K-quant can be split at; 4 layers, so that the first chunk is spread
// over several command buffers.
TinyConfig split_config(SdxDtype matrices, SdxDtype down) {
  TinyConfig c;
  c.hidden = 256;
  c.n_heads = 4;
  c.n_kv_heads = 2;
  c.head_dim = 64;
  c.intermediate = 768;
  c.rotary_dim = 64;
  c.n_layers = 4;
  c.context_length = 512;
  c.matrix_dtype = matrices;
  c.down_dtype = down;
  c.seed = 31;
  return c;
}

// What the graphs take over.
struct Shared {
  uint32_t units = kUnits;      // the last ones of the FFN of every layer but the last
  uint32_t experts = 0;         // instead: experts 1, 3, ... of every layer but the last
  bool projections = false;     // the QKV matrix of every layer
  uint64_t bytes = 1ULL << 20;  // of each graph, as the manifest says
};
constexpr Shared kProjections{.units = 0, .projections = true};

// Writes the graphs from the weights as stored in the .sdx.
void write_graphs(const std::filesystem::path& sdx, const TinyConfig& c,
                  const std::filesystem::path& calib_dir, const Shared& shared = {}) {
  const auto dir = calib_dir / "ane" / sdx.stem() / "fake-8bit";
  std::filesystem::remove_all(calib_dir);
  std::filesystem::create_directories(dir);
  const auto header = sydrix::format::read_sdx_header(sdx);
  REQUIRE(header.is_ok());
  std::ifstream in(sdx, std::ios::binary);
  const std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), {});
  const size_t H = c.hidden;
  const size_t I = c.intermediate;
  const uint32_t outputs = (c.n_heads + 2 * c.n_kv_heads) * c.head_dim;
  json graphs = json::array();
  json sources;
  std::vector<float> graph;
  const auto load = [&](const std::string& name) {
    for (const auto& t : header.value().tensors) {
      if (t.name == name) {
        sources[name] = t.xxh64;
        return sydrix::test::codec(t.dtype).dequant_row(
            {t.dtype, file.data() + header.value().file.data_offset + t.offset, t.bytes,
             static_cast<size_t>(t.shape[0] * t.shape[1])});
      }
    }
    return std::vector<float>();
  };
  const auto copy = [&](const std::vector<float>& m, size_t begin, size_t n) {
    graph.insert(graph.end(), m.begin() + static_cast<ptrdiff_t>(begin),
                 m.begin() + static_cast<ptrdiff_t>(begin + n));
  };
  const auto write = [&](uint32_t layer, const std::string& part, const json& experts) {
    const std::string name = part + std::to_string(layer) + ".bin";
    std::ofstream(dir / name, std::ios::binary)
        .write(reinterpret_cast<const char*>(graph.data()),
               static_cast<std::streamsize>(graph.size() * sizeof(float)));
    graphs.push_back({{"part", part},
                      {"layer", layer},
                      {"file", name},
                      {"bytes", shared.bytes},
                      {"sources", sources}});
    if (!experts.empty()) {
      graphs.back()["experts"] = experts;
    }
    sources.clear();
  };
  for (uint32_t li = 0; li < c.n_layers; ++li) {
    const std::string prefix = "layers." + std::to_string(li) + ".";
    if (shared.projections) {
      graph = {0.0F, 0.0F};
      const auto qkv = load(prefix + "attn.qkv");
      REQUIRE(qkv.size() == outputs * H);
      copy(qkv, 0, qkv.size());
      write(li, "qkv", {});
    }
    if (li + 1 == c.n_layers || shared.units + shared.experts == 0) {
      continue;
    }
    if (shared.experts != 0) {
      const auto gate_up = load(prefix + "ffn.experts.gate_up");
      const auto down = load(prefix + "ffn.experts.down");
      REQUIRE(gate_up.size() == c.n_experts * 2 * I * H && down.size() == c.n_experts * H * I);
      graph = {static_cast<float>(shared.experts), static_cast<float>(I)};
      json ids = json::array();
      for (uint32_t i = 0; i < shared.experts; ++i) {
        ids.push_back(2 * i + 1);
        copy(gate_up, ids.back().get<size_t>() * 2 * I * H, I * H);
      }
      for (const auto& e : ids) {
        copy(gate_up, (e.get<size_t>() * 2 + 1) * I * H, I * H);
      }
      for (size_t r = 0; r < H; ++r) {
        for (const auto& e : ids) {
          copy(down, (e.get<size_t>() * H + r) * I, I);
        }
      }
      write(li, "experts", ids);
      continue;
    }
    const uint32_t units = shared.units;
    const auto gate_up = load(prefix + "ffn.gate_up");
    const auto down = load(prefix + "ffn.down");
    REQUIRE(gate_up.size() == 2 * I * H && down.size() == H * I);
    graph = {0.0F, static_cast<float>(units)};
    copy(gate_up, (I - units) * H, units * H);
    copy(gate_up, (2 * I - units) * H, units * H);
    for (size_t r = 0; r < H; ++r) {
      copy(down, r * I + I - units, units);
    }
    write(li, "ffn", {});
  }
  json shares = json::object();
  if (shared.projections) {
    shares["qkv"] = {{"outputs", outputs}, {"min_tokens", kTokens + kMinTokens}};
  }
  if (shared.experts != 0) {
    // One more channel than any graph reads.
    shares["experts"] = {
        {"units", I}, {"max_experts", shared.experts + 1}, {"min_tokens", kMinTokens}};
  } else if (shared.units != 0) {
    shares["ffn"] = {{"units", shared.units}, {"min_tokens", kMinTokens}};
  }
  const json manifest = {{"format", "sydrix-ane"},
                         {"version", sydrix::format::kAneManifestVersion},
                         {"framework", "fake"},
                         {"weight_bits", 8},
                         {"hidden", c.hidden},
                         {"tokens", kTokens},
                         {"min_tokens_asleep", kMinTokensAsleep},
                         {"shares", shares},
                         {"graphs", graphs}};
  std::ofstream(dir / "manifest.json") << manifest.dump();
}

sydrix::runtime::LoadOptions split_options(const std::filesystem::path& calib_dir) {
  sydrix::runtime::LoadOptions o;
  o.calib_dir = calib_dir;
  o.ane_weight_bits = 8;
  o.ane_frameworks = kFake;
  return o;
}

struct SplitFixture {
  std::unique_ptr<sydrix::runtime::Runtime> runtime;
  std::unique_ptr<sydrix::runtime::Model> plain, split;
  std::vector<uint8_t> file;
};

// The same model twice: on the GPU alone and with the split; nullptr without GPU or metallib.
std::unique_ptr<SplitFixture> load_split(const TinyConfig& c, const std::string& stem,
                                         const Shared& shared = {}) {
  g_runs = 0;
  g_fail_at = -1;
  g_overflow_at = -1;
  g_available = true;
  auto fx = std::make_unique<SplitFixture>();
  fx->runtime = sydrix::test::make_runtime();
  if (!fx->runtime ||
      (fx->runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    return nullptr;
  }
  const auto path = sydrix::test::write_tiny_model(c, stem + ".sdx");
  const auto calib = sydrix::test::test_tmp_dir() / (stem + "_calib");
  write_graphs(path, c, calib, shared);
  auto plain = sydrix::runtime::Model::load(*fx->runtime, path, {});
  auto split = sydrix::runtime::Model::load(*fx->runtime, path, split_options(calib));
  if (!plain.is_ok() || !split.is_ok()) {
    std::fprintf(stderr, "  load failed: %s %s\n", plain.status().message().c_str(),
                 split.status().message().c_str());
    CHECK(false);
    return nullptr;
  }
  fx->plain = std::move(plain.value());
  fx->split = std::move(split.value());
  CHECK(fx->split->offload() == nullptr);  // loaded with the first session
  CHECK(make_session(*fx->split, kTokens) != nullptr);
  std::ifstream in(path, std::ios::binary);
  fx->file.assign(std::istreambuf_iterator<char>(in), {});
  return fx;
}

std::vector<float> prefill_logits(sydrix::runtime::Model& model, std::span<const int32_t> tokens) {
  auto s = make_session(model, 512);
  CHECK(s != nullptr);
  if (s == nullptr) {
    return {};
  }
  CHECK(s->prefill(tokens).is_ok());
  const auto l = s->pending_logits();
  return {l.begin(), l.end()};
}

}  // namespace

TEST_CASE("ane offload: a split prefill matches the GPU alone and the CPU reference") {
  for (const auto& [matrices, down] :
       {std::pair{SdxDtype::kQ8_0, SdxDtype::kQ8_0}, std::pair{SdxDtype::kQ4K, SdxDtype::kQ6K},
        std::pair{SdxDtype::kF16, SdxDtype::kF16}}) {
    const TinyConfig c = split_config(matrices, down);
    const std::string stem = "split_" + std::string(sydrix::format::traits(matrices).name);
    auto fx = load_split(c, stem);
    if (!fx) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
    CHECK(fx->plain->placed_units() == sydrix::runtime::kUnitGpu);
    CHECK(fx->split->placed_units() == (sydrix::runtime::kUnitGpu | sydrix::runtime::kUnitAne));
    CHECK(g_runs == 3);  // one warm-up call per graph

    // 64 split + 64 split + 9 on the GPU alone.
    const auto tokens = token_seq(2 * kTokens + 9, c.vocab, 5);
    const auto want = prefill_logits(*fx->plain, tokens);
    g_runs = 0;
    const auto got = prefill_logits(*fx->split, tokens);
    CHECK(g_runs == 6);  // two chunks, three of the four layers
    double cos = sydrix::test::cosine(got, want);

    // A last chunk that does not fill the graph, after one that did.
    for (const uint32_t tail : {kMinTokens, kTokens - 1}) {
      const std::span<const int32_t> part(tokens.data(), kTokens + tail);
      const auto want_part = prefill_logits(*fx->plain, part);
      g_runs = 0;
      cos = std::min(cos, sydrix::test::cosine(prefill_logits(*fx->split, part), want_part));
      CHECK(g_runs == 6);
    }

    // Stopping between layers: every activation of one chunk.
    const std::span<const int32_t> chunk(tokens.data(), kTokens);
    const auto ref = sydrix::test::ref_forward(fx->split->plan(), fx->file.data(), chunk, true);
    auto s = make_session(*fx->split, 512);
    REQUIRE(s != nullptr);
    sydrix::test::CollectTap tap;
    s->set_tap(&tap);
    g_runs = 0;
    CHECK(s->prefill(chunk).is_ok());
    CHECK(g_runs == 3);
    double worst = 1.0;
    for (const auto& [name, activation] : ref.taps) {
      if (name != "output_norm") {
        worst = std::min(worst, sydrix::test::min_row_cosine(tap.taps[name], activation, c.hidden));
      }
    }
    std::fprintf(stderr, "  [%s] logits cosine %.8f, worst tap cosine %.8f\n", stem.c_str(), cos,
                 worst);
    CHECK(cos >= 0.9999);
    CHECK(worst >= 0.9999);
  }
}

TEST_CASE("ane offload: the whole FFN may go to the Neural Engine") {
  const TinyConfig c = split_config(SdxDtype::kQ4K, SdxDtype::kQ6K);
  auto fx = load_split(c, "split_whole", {.units = c.intermediate});
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(2 * kTokens + kMinTokens, c.vocab, 5);
  const auto want = prefill_logits(*fx->plain, tokens);
  g_runs = 0;
  CHECK(sydrix::test::cosine(prefill_logits(*fx->split, tokens), want) >= 0.9999);
  CHECK(g_runs == 9);
}

TEST_CASE("ane offload: chunks side by side compute what they compute one after the other") {
  for (const uint32_t units : {kUnits, 768U}) {
    const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
    auto fx = load_split(c, "split_pair", {.units = units});
    if (!fx) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
    // A pass of 32 tokens is one chunk, one of 64 two of these.
    constexpr uint32_t kHalf = kTokens / 2;
    for (const uint32_t second : {kHalf, kMinTokens}) {
      const auto tokens = token_seq(kHalf + second, c.vocab, 7);
      auto s = make_session(*fx->split, 512);
      REQUIRE(s != nullptr);
      CHECK(s->prefill(std::span(tokens).first(kHalf)).is_ok());
      CHECK(s->prefill(std::span(tokens).subspan(kHalf)).is_ok());
      const auto want = s->pending_logits();
      CHECK(prefill_logits(*fx->split, tokens) == std::vector<float>(want.begin(), want.end()));
    }
  }
}

TEST_CASE("ane offload: what would fit into one chunk is cut into two halves") {
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto fx = load_split(c, "split_halves");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  // Graphs of 64 tokens. Never more than two chunks, the first one of whole tiles.
  const auto offload = fx->split->offload();
  for (const auto& [rows, first] : {std::pair{1U, 32U}, std::pair{33U, 32U}, std::pair{64U, 32U},
                                    std::pair{65U, 64U}, std::pair{128U, 64U}}) {
    CHECK(offload->chunk_rows(rows) == first);
  }
  const auto tokens = token_seq(kTokens, c.vocab, 5);
  const auto want = prefill_logits(*fx->plain, tokens);
  g_runs = 0;
  CHECK(sydrix::test::cosine(prefill_logits(*fx->split, tokens), want) >= 0.9999);
  CHECK(g_runs == 6);  // two chunks, three of the four layers
}

TEST_CASE("ane offload: the Neural Engine may take the QKV projections instead") {
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto fx = load_split(c, "split_qkv", kProjections);
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(2 * kTokens, c.vocab, 5);
  const auto prefill = [&](uint32_t n, int runs) {
    const auto part = std::span(tokens).first(n);
    const auto want = prefill_logits(*fx->plain, part);
    g_runs = 0;
    const auto got = prefill_logits(*fx->split, part);
    CHECK(g_runs == runs);
    CHECK(sydrix::test::cosine(got, want) >= 0.9999);
    return got;
  };
  prefill(kTokens + kMinTokens - 1, 0);  // too short to pay
  prefill(kTokens + kMinTokens, 8);      // the second chunk does not fill a graph
  const auto got = prefill(2 * kTokens, 8);

  // One chunk after the other: the second one is alone, so it stays on the GPU.
  auto s = make_session(*fx->split, 512);
  REQUIRE(s != nullptr);
  CHECK(s->prefill(std::span(tokens).first(kTokens)).is_ok());
  CHECK(s->prefill(std::span(tokens).subspan(kTokens)).is_ok());
  CHECK(sydrix::test::cosine(got, s->pending_logits()) >= 0.9999);

  // Stopping between layers: every activation.
  const auto pair = std::span(tokens).first(2 * kTokens);
  const auto ref = sydrix::test::ref_forward(fx->split->plan(), fx->file.data(), pair, true);
  CHECK(sydrix::test::cosine(got, std::span(ref.logits).last(c.vocab)) >= 0.9999);
}

TEST_CASE(
    "ane offload: the Neural Engine may take some experts, alone and next to the projections") {
  for (const auto& [top_k, norm_topk, projections] :
       {std::tuple{2U, true, false}, std::tuple{4U, false, true}, std::tuple{8U, true, true}}) {
    TinyConfig c = split_config(SdxDtype::kQ4K, SdxDtype::kQ5_0);
    c.intermediate = 256;
    c.n_experts = 8;
    c.top_k = top_k;
    c.norm_topk = norm_topk;
    auto fx = load_split(c, "split_experts" + std::to_string(top_k),
                         {.units = 0, .experts = 3, .projections = projections});
    if (!fx) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
    CHECK(fx->split->offload()->layers() == (projections ? 4 : 3));
    const auto tokens = token_seq(2 * kTokens, c.vocab, 5);
    // Too short a pass for the projections; the shortest one for them; two full chunks.
    for (const auto& [n, projected] :
         {std::pair{kTokens, 0}, std::pair{kTokens + kMinTokens, 8}, std::pair{2 * kTokens, 8}}) {
      const auto part = std::span(tokens).first(n);
      const auto want = prefill_logits(*fx->plain, part);
      g_runs = 0;
      const double cos = sydrix::test::cosine(prefill_logits(*fx->split, part), want);
      std::fprintf(stderr, "  top_k %u, %u tokens: cosine %.8f\n", top_k, n, cos);
      CHECK(cos >= 0.9999);
      CHECK(g_runs == 6 + (projections ? projected : 0));
    }

    // Stopping between layers: every activation of one chunk, next to those of the GPU alone.
    const auto chunk = std::span(tokens).first(kTokens);
    const auto ref = sydrix::test::ref_forward(fx->split->plan(), fx->file.data(), chunk, true);
    const auto worst = [&](sydrix::runtime::Model& model, int runs) {
      auto s = make_session(model, 512);
      if (s == nullptr) {
        return 0.0;
      }
      sydrix::test::CollectTap tap;
      s->set_tap(&tap);
      g_runs = 0;
      CHECK(s->prefill(chunk).is_ok());
      CHECK(g_runs == runs);
      double least = 1.0;
      for (const auto& [name, activation] : ref.taps) {
        if (name != "output_norm") {
          least =
              std::min(least, sydrix::test::min_row_cosine(tap.taps[name], activation, c.hidden));
        }
      }
      return least;
    };
    const double gpu = worst(*fx->plain, 0);
    const double both = worst(*fx->split, projections ? 7 : 3);
    std::fprintf(stderr, "  worst activation: GPU %.6f, split %.6f\n", gpu, both);
    CHECK(gpu >= 0.999);
    // The projections' f16 rounding is in every layer, and random weights let it grow.
    CHECK(both >= (projections ? 0.998 : 1.0 - 1.5 * (1.0 - gpu)));

    // Only some of the graphs: the first two are of layer 0, or of layers 0 and 1.
    const std::vector<uint32_t> two = {0, 1};
    fx->split->offload()->share_only(two);
    g_runs = 0;
    CHECK(sydrix::test::cosine(prefill_logits(*fx->split, tokens),
                               prefill_logits(*fx->plain, tokens)) >= 0.9999);
    CHECK(g_runs == 4);

    // None of them: the GPU computes what it computes without a Neural Engine, in whole passes.
    fx->split->offload()->share_only({});
    CHECK(!fx->split->offload()->pays(2 * kTokens, sydrix::core::monotonic_seconds()));
    g_runs = 0;
    CHECK(prefill_logits(*fx->split, tokens) == prefill_logits(*fx->plain, tokens));
    CHECK(g_runs == 0);
  }
}

TEST_CASE("ane offload: graphs of experts that do not fit the model are ignored") {
  TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.intermediate = 256;
  c.n_experts = 8;
  auto runtime = sydrix::test::make_runtime();
  if (!runtime || (runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(c, "experts_bad.sdx");
  const auto calib = sydrix::test::test_tmp_dir() / "experts_bad_calib";
  const auto manifest = calib / "ane" / "experts_bad" / "fake-8bit" / "manifest.json";
  const auto with = [&](const char* key, const json& value) {
    write_graphs(path, c, calib, {.units = 0, .experts = 2});
    std::ifstream in(manifest);
    json j = json::parse(in);
    j[json::json_pointer(key)] = value;
    std::ofstream(manifest) << j.dump();
    auto m = sydrix::runtime::Model::load(*runtime, path, split_options(calib));
    CHECK(m.is_ok());
    return m.is_ok() && make_session(*m.value(), kTokens) != nullptr &&
           m.value()->offload() != nullptr;
  };
  CHECK(with("/graphs/0/experts", {1, 3}));
  CHECK(!with("/graphs/0/experts", json::array()));
  CHECK(!with("/graphs/0/experts", {3, 1}));
  CHECK(!with("/graphs/0/experts", {1, 8}));        // there are 8
  CHECK(!with("/graphs/0/experts", {0, 1, 2, 3}));  // more than channels
  CHECK(!with("/shares/experts/max_experts", 0));
  CHECK(!with("/graphs/0/sources", {{"layers.0.ffn.experts.down", "0"}}));
}

TEST_CASE("ane offload: a sleeping Neural Engine is woken up for long prompts only") {
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto fx = load_split(c, "split_asleep");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  prefill_logits(*fx->split, token_seq(kTokens, c.vocab, 5));
  const auto offload = fx->split->offload();
  REQUIRE(offload != nullptr);
  const double now = sydrix::core::monotonic_seconds();
  CHECK(offload->pays(kMinTokens, now));
  CHECK(!offload->pays(kMinTokens - 1, now));
  const double later = now + 20.0;
  CHECK(!offload->pays(kMinTokensAsleep - 1, later));
  CHECK(offload->pays(kMinTokensAsleep, later));
}

TEST_CASE("ane offload: a failing graph falls back to the GPU with identical results") {
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  for (const int fail_at : {0, 1, 2, 5}) {
    auto fx = load_split(c, "split_fail");
    if (!fx) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
    const auto tokens = token_seq(2 * kTokens, c.vocab, 9);
    const auto want = prefill_logits(*fx->plain, tokens);
    g_runs = 0;
    g_fail_at = fail_at;
    const auto got = prefill_logits(*fx->split, tokens);
    CHECK(got == want);
    CHECK(g_runs == fail_at + 1);  // nothing runs after the failure
    CHECK(fx->split->offload() == nullptr);
    CHECK(fx->split->placed_units() == sydrix::runtime::kUnitGpu);
    CHECK(prefill_logits(*fx->split, tokens) == want);
    CHECK(fx->runtime->memory().usage().of(sydrix::resource::MemCategory::kNeuralEngine) == 0);
  }
}

TEST_CASE("ane offload: a result that is not finite is replaced by the GPU's") {
  auto fx = load_split(split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0), "split_overflow");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(2 * kTokens, fx->plain->plan().arch.vocab_size, 9);
  const auto want = prefill_logits(*fx->plain, tokens);
  g_runs = 0;
  g_overflow_at = 1;
  CHECK(prefill_logits(*fx->split, tokens) == want);
  CHECK(fx->split->offload() == nullptr);
}

TEST_CASE("ane offload: a value that is not finite is found in every output of a projection") {
  auto fx = load_split(split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0), "split_qkv_overflow",
                       kProjections);
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(2 * kTokens, fx->plain->plan().arch.vocab_size, 9);
  const auto want = prefill_logits(*fx->plain, tokens);
  g_runs = 0;
  g_overflow_at = 7;  // the last call: no later graph would stumble over it
  CHECK(prefill_logits(*fx->split, tokens) == want);
  CHECK(fx->split->offload() == nullptr);
}

TEST_CASE("ane offload: a deep model split after every layer does not block itself") {
  // Two command buffers per layer and chunk, all of them open until the encoding thread serves the
  // graphs.
  TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.n_layers = 48;
  auto fx = load_split(c, "split_deep");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto s = make_session(*fx->split, 512, 512, kTokens);
  REQUIRE(s != nullptr);
  fx->runtime->reset_stats();
  CHECK(s->prefill(token_seq(2 * kTokens, c.vocab, 9)).is_ok());
  CHECK(fx->split->offload() != nullptr);
  CHECK(fx->runtime->stats().command_buffer_count > 64);  // Metal's default limit per queue
}

TEST_CASE("ane offload: gives its memory back when a session needs it") {
  using sydrix::resource::MemCategory;
  TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.context_length = 1U << 16;
  constexpr uint64_t kGraph = 16ULL << 20;
  constexpr uint64_t kCopy = 3 * kGraph;
  auto fx = load_split(c, "split_memory", {.bytes = kGraph});
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& ledger = fx->runtime->memory();
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == kCopy);
  ledger.set_budget(ledger.usage().total + kCopy);
  {
    auto small = make_session(*fx->split, 512);
    CHECK(small != nullptr);
    CHECK(fx->split->offload() != nullptr);
  }
  // More positions than fit next to the copy, but fewer than fit without it.
  const uint64_t per_position = fx->split->plan().state_bytes_per_position;
  const auto wanted = static_cast<uint32_t>((ledger.available() + kCopy / 2) / per_position);
  REQUIRE(wanted < c.context_length);
  auto large = make_session(*fx->split, wanted);
  CHECK(large != nullptr);
  CHECK(large != nullptr && large->max_context() == wanted);
  CHECK(fx->split->offload() == nullptr);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == 0);
}

TEST_CASE("ane offload: takes only the memory a session leaves") {
  TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.context_length = 1U << 16;
  constexpr uint64_t kGraph = 16ULL << 20;
  constexpr uint64_t kCopy = 3 * kGraph;
  auto runtime = sydrix::test::make_runtime();
  if (!runtime || (runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(c, "split_rest.sdx");
  const auto calib = sydrix::test::test_tmp_dir() / "split_rest_calib";
  write_graphs(path, c, calib, {.bytes = kGraph});
  std::vector<float> want;
  {
    auto plain = sydrix::runtime::Model::load(*runtime, path, {});
    REQUIRE(plain.is_ok());
    want = prefill_logits(*plain.value(), token_seq(2 * kTokens, c.vocab, 3));
  }
  auto model = sydrix::runtime::Model::load(*runtime, path, split_options(calib));
  REQUIRE(model.is_ok());
  auto& ledger = runtime->memory();
  // Room for this context, but not for the copy next to it.
  constexpr uint32_t kContext = 32768;
  ledger.set_budget(ledger.usage().total + kCopy / 2 +
                    kContext * model.value()->plan().state_bytes_per_position);
  {
    auto large = make_session(*model.value(), kContext);
    REQUIRE(large != nullptr);
    CHECK(large->max_context() == kContext);
    // One of the three layers with a graph fits, so one is shared.
    REQUIRE(model.value()->offload() != nullptr);
    CHECK(model.value()->offload()->layers() == 1);
    CHECK(ledger.usage().of(sydrix::resource::MemCategory::kNeuralEngine) == kGraph);
    CHECK(large->prefill(token_seq(2 * kTokens, c.vocab, 3)).is_ok());
    const auto got = large->pending_logits();
    CHECK(sydrix::test::min_row_cosine(got, want, c.vocab) >= 0.9999);
  }
  auto small = make_session(*model.value(), 512);  // leaves enough for all of them
  CHECK(small != nullptr);
  REQUIRE(model.value()->offload() != nullptr);
  CHECK(model.value()->offload()->layers() == 3);
}

TEST_CASE("ane offload: releasing a session under pressure releases the copy too") {
  auto fx = load_split(split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0), "split_release");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto s = make_session(*fx->split, 512);
  REQUIRE(s != nullptr);
  s->release_state();
  CHECK(fx->split->offload() == nullptr);
}

TEST_CASE("ane offload: unusable graphs are ignored, the model still loads") {
  const TinyConfig c = split_config(SdxDtype::kQ4K, SdxDtype::kQ4K);
  auto runtime = sydrix::test::make_runtime();
  if (!runtime) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(c, "split_bad.sdx");
  const auto calib = sydrix::test::test_tmp_dir() / "split_bad_calib";
  const auto manifest = calib / "ane" / "split_bad" / "fake-8bit" / "manifest.json";
  const auto offloads = [&](sydrix::runtime::LoadOptions o) {
    auto m = sydrix::runtime::Model::load(*runtime, path, o);
    CHECK(m.is_ok());
    return m.is_ok() && make_session(*m.value(), kTokens) != nullptr &&
           m.value()->offload() != nullptr;
  };
  const auto with = [&](const char* key, const json& value) {
    write_graphs(path, c, calib);
    std::ifstream in(manifest);
    json j = json::parse(in);
    j[json::json_pointer(key)] = value;
    std::ofstream(manifest) << j.dump();
    return offloads(split_options(calib));
  };
  g_fail_at = -1;
  g_available = true;
  const bool ane = (runtime->device_info().available_units & sydrix::runtime::kUnitAne) != 0;
  CHECK(with("/version", sydrix::format::kAneManifestVersion) == ane);
  CHECK(!with("/version", sydrix::format::kAneManifestVersion - 1));
  CHECK(!with("/hidden", 128));
  CHECK(!with("/shares/ffn/units", 100));   // cuts a super-block
  CHECK(!with("/shares/ffn/units", 1024));  // more than there are
  CHECK(!with("/shares/ffn/min_tokens", 2 * kTokens + 1));
  CHECK(!with("/shares/other", json::object()));
  CHECK(!with("/shares/qkv", json::object()));  // without its outputs
  CHECK(!with("/min_tokens_asleep", kMinTokens - 1));
  CHECK(!with("/weight_bits", 4));
  CHECK(!with("/framework", "other"));
  CHECK(!with("/graphs/0/part", "qkv"));  // there is no such share
  CHECK(!with("/graphs/0/file", "../ffn0.bin"));
  CHECK(!with("/graphs/2/layer", 9));
  CHECK(!with("/graphs/2/layer", 1));  // twice
  CHECK(!with("/graphs/0/sources", {{"layers.0.ffn.down", "0"}}));
  CHECK(!with("/graphs/0/sources/layers.0.ffn.down", "0123456789abcdef"));
  CHECK(!with("/graphs/0/bytes", 1ULL << 40));
  CHECK(with("/fixed_bytes", 4096) == ane);
  CHECK(!with("/fixed_bytes", 1ULL << 40));  // no memory for it
  CHECK(!with("/fixed_bytes", -1));

  write_graphs(path, c, calib);
  auto four_bit = split_options(calib);
  four_bit.ane_weight_bits = 4;
  CHECK(!offloads(four_bit));
  auto off = split_options(calib);
  off.ane_weight_bits = 0;
  CHECK(!offloads(off));
  g_available = false;
  CHECK(!offloads(split_options(calib)));
  g_available = true;
}

TEST_CASE("ane offload: the framework table") {
  const auto table = sydrix::backends::ane::frameworks();
  CHECK(table.size() == 2);
  CHECK(table[0].name == "coreml" && table[1].name == "coreai");
  for (const auto& framework : table) {
    CHECK(!framework.load({}).is_ok());
  }
}

TEST_CASE(
    "ane offload: giving back a session's state gives the graphs back, and the next one has them") {
  using sydrix::resource::MemCategory;
  constexpr uint64_t kGraph = 16ULL << 20;
  auto fx =
      load_split(split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0), "split_return", {.bytes = kGraph});
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& ledger = fx->runtime->memory();
  const auto s = make_session(*fx->split, 512);
  REQUIRE(s != nullptr);
  REQUIRE(fx->split->offload() != nullptr);
  const uint32_t graphs = fx->split->offload()->graphs();
  const uint64_t held = ledger.usage().of(MemCategory::kNeuralEngine);
  CHECK(graphs > 0);
  CHECK(held == graphs * kGraph);

  s->release_state();
  CHECK(ledger.usage().of(MemCategory::kState) == 0);
  CHECK(ledger.usage().of(MemCategory::kActivations) == 0);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == 0);
  CHECK(fx->split->offload() == nullptr);
  CHECK(fx->split->placed_units() == sydrix::runtime::kUnitGpu);

  // Pressure is over: a session that has room takes up what it gave back, not less.
  const auto again = make_session(*fx->split, 512);
  REQUIRE(again != nullptr);
  REQUIRE(fx->split->offload() != nullptr);
  CHECK(fx->split->offload()->graphs() == graphs);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == held);
}

TEST_CASE(
    "ane offload: memory pressure during a generation gives the graphs back like an idle release, "
    "and the next session has them") {
  using sydrix::resource::MemCategory;
  using sydrix::resource::PressureLevel;
  constexpr uint64_t kGraph = 16ULL << 20;
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto fx = load_split(c, "split_pressure", {.bytes = kGraph});
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto& rt = *fx->runtime;
  auto& ledger = rt.memory();
  const auto s = make_session(*fx->split, 512);
  REQUIRE(s != nullptr);
  REQUIRE(fx->split->offload() != nullptr);
  const uint32_t graphs = fx->split->offload()->graphs();
  const uint64_t held = ledger.usage().of(MemCategory::kNeuralEngine);
  CHECK(graphs > 0);
  CHECK(held == graphs * kGraph);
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
  CHECK(fx->split->offload() == nullptr);
  CHECK(fx->split->placed_units() == sydrix::runtime::kUnitGpu);

  // The pressure is over: the model was not reloaded, and the next session has what was given back.
  rt.watchdog().start_over();
  const auto again = make_session(*fx->split, 512);
  REQUIRE(again != nullptr);
  REQUIRE(fx->split->offload() != nullptr);
  CHECK(fx->split->offload()->graphs() == graphs);
  CHECK(ledger.usage().of(MemCategory::kNeuralEngine) == held);
}

TEST_CASE("ane offload: after a graph has failed, no session gets any until the model is loaded") {
  using sydrix::resource::MemCategory;
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto fx = load_split(c, "split_failed_for_good");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto s = make_session(*fx->split, 512);
  REQUIRE(s != nullptr);
  REQUIRE(fx->split->offload() != nullptr);
  g_runs = 0;
  g_fail_at = 1;
  CHECK(s->prefill(token_seq(2 * kTokens, c.vocab, 9)).is_ok());  // on the GPU alone from then on
  g_fail_at = -1;
  CHECK(fx->split->offload() == nullptr);

  s->release_state();
  const auto again = make_session(*fx->split, 512);
  REQUIRE(again != nullptr);
  CHECK(fx->split->offload() == nullptr);
  CHECK(fx->split->placed_units() == sydrix::runtime::kUnitGpu);
  CHECK(fx->runtime->memory().usage().of(MemCategory::kNeuralEngine) == 0);
}

TEST_CASE("ane offload: the estimate equals what the graphs and the session hold, to the byte") {
  using sydrix::resource::MemCategory;
  constexpr uint64_t kGraph = 16ULL << 20;
  constexpr uint64_t kCopy = 3 * kGraph;
  const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  auto runtime = sydrix::test::make_runtime();
  if (!runtime || (runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  g_runs = 0;
  g_fail_at = -1;
  g_overflow_at = -1;
  g_available = true;
  const auto path = sydrix::test::write_tiny_model(c, "split_estimate.sdx");
  const auto calib = sydrix::test::test_tmp_dir() / "split_estimate_calib";
  write_graphs(path, c, calib, {.bytes = kGraph});
  const auto options = split_options(calib);
  const sydrix::runtime::SessionOptions asked{.max_context = 512, .max_chunk = 512};
  auto& ledger = runtime->memory();

  // The same file as the model sees it.
  const auto source = sydrix::runtime::find_model(*runtime, path, options);
  REQUIRE(source.is_ok());
  CHECK(source.value().split.has_value());
  CHECK(!source.value().products.has_value());
  const auto alone = sydrix::runtime::estimate_memory(*runtime, path, {}, asked);
  REQUIRE(alone.is_ok());
  CHECK(alone.value().neural_engine_bytes == 0);
  const uint64_t held = alone.value().total_bytes;

  // Room for all three graphs, then for one of them, which is what a session leaves.
  for (const uint64_t spare : {uint64_t{0}, kGraph + kGraph / 2}) {
    ledger.set_budget(spare == 0 ? 8ULL << 30 : held + spare);
    const auto est = sydrix::runtime::estimate_memory(*runtime, path, options, asked);
    REQUIRE(est.is_ok());
    CHECK(est.value().fits);
    CHECK(est.value().neural_engine_bytes == (spare == 0 ? kCopy : kGraph));
    auto model = sydrix::runtime::Model::load(*runtime, path, options);
    REQUIRE(model.is_ok());
    CHECK(model.value()->plan().prefill_rows == source.value().plan.prefill_rows);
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
