// The FFN split with the Neural Engine (ADR-010), driven by a stand-in framework that computes its
// share on the CPU: everything above backends/ane is tested without Core ML.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "backends/ane/graph_set.hpp"
#include "core/clock.hpp"
#include "format/ane_manifest.hpp"
#include "format/sdx_file.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_forward.hpp"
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

// A "graph" is a file of f32: gate [units, hidden], up [units, hidden], down [hidden, units].
class FakeGraphSet final : public GraphSet {
 public:
  explicit FakeGraphSet(const GraphSetSpec& spec) : spec_(spec) {
    // A stride other than the token count, as surfaces have.
    stride_ = spec.tokens + 32;
    bytes_ = (static_cast<size_t>(stride_) * spec.channels * 2 + kPage - 1) / kPage * kPage;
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
    const uint32_t H = spec_.channels;
    const auto& w = weights_[index];
    const auto units = static_cast<uint32_t>(w.size() / (3ULL * H));
    const float* gate = w.data();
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
        act[u] = g / (1.0F + std::exp(-g)) * v;
      }
      for (uint32_t c = 0; c < H; ++c) {
        float s = 0.0F;
        for (uint32_t u = 0; u < units; ++u) {
          s += down[static_cast<size_t>(c) * units + u] * act[u];
        }
        y[static_cast<size_t>(c) * stride_ + t] = static_cast<__fp16>(s);
      }
    }
    if (g_runs - 1 == g_overflow_at) {
      y[static_cast<size_t>(H - 1) * stride_ + spec_.tokens - 1] = -INFINITY;
    }
    return Status::ok();
  }

 private:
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

// Writes the graphs for every layer but the last, from the weights as stored in the .sdx.
void write_graphs(const std::filesystem::path& sdx, const TinyConfig& c,
                  const std::filesystem::path& calib_dir, uint64_t weight_bytes = 1 << 20,
                  uint32_t units = kUnits) {
  const auto dir = calib_dir / "ane" / sdx.stem() / "fake-8bit";
  std::filesystem::remove_all(calib_dir);
  std::filesystem::create_directories(dir);
  const auto header = sydrix::format::read_sdx_header(sdx);
  REQUIRE(header.is_ok());
  std::ifstream in(sdx, std::ios::binary);
  const std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), {});
  const size_t H = c.hidden;
  const size_t I = c.intermediate;
  json layers = json::array();
  for (uint32_t li = 0; li + 1 < c.n_layers; ++li) {
    const std::string prefix = "layers." + std::to_string(li) + ".ffn.";
    std::vector<float> graph;
    json sources;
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
    const auto gate_up = load(prefix + "gate_up");
    const auto down = load(prefix + "down");
    REQUIRE(gate_up.size() == 2 * I * H && down.size() == H * I);
    const auto copy = [&](const std::vector<float>& m, size_t begin, size_t n) {
      graph.insert(graph.end(), m.begin() + static_cast<ptrdiff_t>(begin),
                   m.begin() + static_cast<ptrdiff_t>(begin + n));
    };
    copy(gate_up, (I - units) * H, units * H);
    copy(gate_up, (2 * I - units) * H, units * H);
    for (size_t r = 0; r < H; ++r) {
      copy(down, r * I + I - units, units);
    }
    const std::string name = "l" + std::to_string(li) + ".bin";
    std::ofstream(dir / name, std::ios::binary)
        .write(reinterpret_cast<const char*>(graph.data()),
               static_cast<std::streamsize>(graph.size() * sizeof(float)));
    layers.push_back({{"layer", li}, {"file", name}, {"sources", sources}});
  }
  const json manifest = {{"format", "sydrix-ane-ffn"},
                         {"version", sydrix::format::kAneManifestVersion},
                         {"framework", "fake"},
                         {"weight_bits", 8},
                         {"tokens", kTokens},
                         {"min_tokens", kMinTokens},
                         {"min_tokens_asleep", kMinTokensAsleep},
                         {"hidden", c.hidden},
                         {"units", units},
                         {"weight_bytes", weight_bytes},
                         {"layers", layers}};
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
                                         uint64_t weight_bytes = 1 << 20,
                                         uint32_t units = kUnits) {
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
  write_graphs(path, c, calib, weight_bytes, units);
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

TEST_CASE("ffn offload: a split prefill matches the GPU alone and the CPU reference") {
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

TEST_CASE("ffn offload: the whole FFN may go to the Neural Engine") {
  const TinyConfig c = split_config(SdxDtype::kQ4K, SdxDtype::kQ6K);
  auto fx = load_split(c, "split_whole", 1 << 20, c.intermediate);
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(2 * kTokens + kMinTokens, c.vocab, 5);
  const auto want = prefill_logits(*fx->plain, tokens);
  g_runs = 0;
  CHECK(sydrix::test::cosine(prefill_logits(*fx->split, tokens), want) >= 0.9999);
  CHECK(g_runs == 9);
}

TEST_CASE("ffn offload: chunks side by side compute what they compute one after the other") {
  for (const uint32_t units : {kUnits, 768U}) {
    const TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
    auto fx = load_split(c, "split_pair", 1 << 20, units);
    if (!fx) {
      SKIP("GPU runtime / metallib / Neural Engine unavailable");
    }
    // Two full chunks; a full one and one that is shared too; one that stays on the GPU.
    for (const uint32_t second : {kTokens, kMinTokens, kMinTokens - 1}) {
      const auto tokens = token_seq(kTokens + second, c.vocab, 7);
      auto s = make_session(*fx->split, 512);
      REQUIRE(s != nullptr);
      CHECK(s->prefill(std::span(tokens).first(kTokens)).is_ok());
      CHECK(s->prefill(std::span(tokens).subspan(kTokens)).is_ok());
      const auto want = s->pending_logits();
      CHECK(prefill_logits(*fx->split, tokens) == std::vector<float>(want.begin(), want.end()));
    }
  }
}

TEST_CASE("ffn offload: a sleeping Neural Engine is woken up for long prompts only") {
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

TEST_CASE("ffn offload: a failing graph falls back to the GPU with identical results") {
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

TEST_CASE("ffn offload: a result that is not finite is replaced by the GPU's") {
  auto fx = load_split(split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0), "split_overflow");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto tokens = token_seq(kTokens, fx->plain->plan().arch.vocab_size, 9);
  const auto want = prefill_logits(*fx->plain, tokens);
  g_runs = 0;
  g_overflow_at = 1;
  CHECK(prefill_logits(*fx->split, tokens) == want);
  CHECK(fx->split->offload() == nullptr);
}

TEST_CASE("ffn offload: a deep model split after every layer does not block itself") {
  // Two command buffers per layer and chunk, all of them open until the encoding thread serves the graphs.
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

TEST_CASE("ffn offload: gives its memory back when a session needs it") {
  using sydrix::resource::MemCategory;
  TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.context_length = 1U << 16;
  constexpr uint64_t kCopy = 64ULL << 20;
  auto fx = load_split(c, "split_memory", kCopy);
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

TEST_CASE("ffn offload: takes only the memory a session leaves") {
  TinyConfig c = split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0);
  c.context_length = 1U << 16;
  constexpr uint64_t kCopy = 64ULL << 20;
  auto runtime = sydrix::test::make_runtime();
  if (!runtime || (runtime->device_info().available_units & sydrix::runtime::kUnitAne) == 0) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(c, "split_rest.sdx");
  const auto calib = sydrix::test::test_tmp_dir() / "split_rest_calib";
  write_graphs(path, c, calib, kCopy);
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
    CHECK(ledger.usage().of(sydrix::resource::MemCategory::kNeuralEngine) == kCopy / 3);
    CHECK(large->prefill(token_seq(2 * kTokens, c.vocab, 3)).is_ok());
    const auto got = large->pending_logits();
    CHECK(sydrix::test::min_row_cosine(got, want, c.vocab) >= 0.9999);
  }
  auto small = make_session(*model.value(), 512);  // leaves enough for all of them
  CHECK(small != nullptr);
  REQUIRE(model.value()->offload() != nullptr);
  CHECK(model.value()->offload()->layers() == 3);
}

TEST_CASE("ffn offload: releasing a session under pressure releases the copy too") {
  auto fx = load_split(split_config(SdxDtype::kQ8_0, SdxDtype::kQ8_0), "split_release");
  if (!fx) {
    SKIP("GPU runtime / metallib / Neural Engine unavailable");
  }
  auto s = make_session(*fx->split, 512);
  REQUIRE(s != nullptr);
  s->release_state();
  CHECK(fx->split->offload() == nullptr);
}

TEST_CASE("ffn offload: unusable graphs are ignored, the model still loads") {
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
  CHECK(!with("/units", 100));  // cuts a super-block
  CHECK(!with("/units", 1024));  // more than there are
  CHECK(!with("/weight_bits", 4));
  CHECK(!with("/framework", "other"));
  CHECK(!with("/layers/0/file", "../l0.bin"));
  CHECK(!with("/layers/2/layer", 9));
  CHECK(!with("/layers/0/sources", {{"layers.0.ffn.down", "0"}}));
  CHECK(!with("/layers/0/sources/layers.0.ffn.down", "0123456789abcdef"));
  CHECK(!with("/weight_bytes", 1ULL << 40));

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

TEST_CASE("ffn offload: the framework table") {
  const auto table = sydrix::backends::ane::frameworks();
  CHECK(table.size() == 2);
  CHECK(table[0].name == "coreml" && table[1].name == "coreai");
  for (const auto& framework : table) {
    CHECK(!framework.load({}).is_ok());
  }
}
