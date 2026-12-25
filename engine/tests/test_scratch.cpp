// The scratch of the Blocks (ADR-020 ①): Block::scratch_bytes() and the regions that encode() cuts
// come from one layout function. Without a GPU, what the size does as the chunk grows; with one,
// that no Block writes past the scratch that it asked for, on either side of each switch of
// algorithm.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backends/metal/command_stream.hpp"
#include "backends/metal/kernels.hpp"
#include "backends/metal/ops.hpp"
#include "blocks/attention/gated_mla.hpp"
#include "blocks/registry.hpp"
#include "core/arch_descriptor.hpp"
#include "format/sdx_file.hpp"
#include "runtime/execution_plan.hpp"
#include "support/engine_fixture.hpp"
#include "support/tiny_model.hpp"
#include "test_harness.hpp"

namespace {

using nlohmann::json;
using sydrix::backends::metal::AutoreleaseScope;
using sydrix::backends::metal::BufView;
using sydrix::backends::metal::ChipProfile;
using sydrix::backends::metal::CommandStream;
using sydrix::backends::metal::Kernels;
using sydrix::backends::metal::LatentSpec;
using sydrix::backends::metal::MetalOps;
using sydrix::blocks::Block;
using sydrix::blocks::BlockKind;
using sydrix::format::SdxDtype;
using sydrix::test::make_runtime;
using sydrix::test::TinyConfig;

constexpr uint32_t kMaxRows = 1024;  // of a chunk: runtime::kMaxPrefillRows
constexpr uint32_t kNever = std::numeric_limits<uint32_t>::max();

const char* name_of(BlockKind kind) {
  switch (kind) {
    case BlockKind::kGqa:
      return "gqa";
    case BlockKind::kDenseSwiglu:
      return "dense_swiglu";
    case BlockKind::kMoe:
      return "moe";
    case BlockKind::kDense:
      return "dense";
    case BlockKind::kDeltaNet:
      return "delta_net";
    case BlockKind::kMamba2:
      return "mamba2";
    case BlockKind::kGatedMla:
      return "gated_mla";
  }
  return "?";
}

// What the tests of the forward pass use: the sizes of k_quant_config() in test_forward.cpp.
TinyConfig wide_tiny() {
  TinyConfig c;
  c.hidden = 256;
  c.n_heads = 4;
  c.n_kv_heads = 2;
  c.head_dim = 64;
  c.intermediate = 512;
  c.rotary_dim = 64;
  return c;
}

// Kimi delta attention, gated latent attention and ordinary attention in turn, with a mixture of
// experts of which one is shared.
TinyConfig hybrid_tiny() {
  TinyConfig c = wide_tiny();
  c.matrix_dtype = SdxDtype::kQ4K;
  c.mixers = {"kda", "gated_mla", "gqa"};
  c.n_layers = 4;
  c.n_experts = 16;
  c.top_k = 4;
  c.expert_groups = 4;
  c.n_shared = 1;
  c.intermediate = 256;
  c.context_length = 1024;
  return c;
}

// Two kinds of recurrent mixers and attention with an output gate, with FFNs that have no gate.
TinyConfig gated_tiny() {
  TinyConfig c = wide_tiny();
  c.matrix_dtype = SdxDtype::kQ5K;
  c.mixers = {"gated_delta_net", "mamba2", "gqa"};
  c.n_layers = 3;
  c.output_gate = true;
  c.ffn_gate = false;
  c.context_length = 1024;
  return c;
}

// Mixtures that route by softmax, without groups.
TinyConfig softmax_moe_tiny() {
  TinyConfig c;
  c.n_experts = 8;
  c.top_k = 2;
  return c;
}

// Layers with a mixer only, with an FFN only, and with both.
TinyConfig partial_tiny() {
  TinyConfig c = hybrid_tiny();
  c.n_layers = 5;
  c.layer_parts = {"mixer", "ffn", "mixer", "mixer", "both"};
  return c;
}

// Every kind of Block, with the shapes of the tiny models of the tests.
std::vector<std::pair<std::string, TinyConfig>> tiny_configs() {
  std::vector<std::pair<std::string, TinyConfig>> out;
  out.emplace_back("tiny gqa and dense", TinyConfig{});
  TinyConfig kda;
  kda.mixers = {"kda"};
  out.emplace_back("tiny kda", kda);
  TinyConfig mla16 = wide_tiny();
  mla16.mixers = {"gated_mla"};
  mla16.n_heads = 16;
  mla16.context_length = 4096;
  out.emplace_back("tiny gated_mla, 16 heads", mla16);
  TinyConfig mla4 = mla16;
  mla4.n_heads = 4;
  out.emplace_back("tiny gated_mla, 4 heads", mla4);
  TinyConfig window = wide_tiny();
  window.n_layers = 3;
  window.window = 16;
  window.rope = "neox";
  out.emplace_back("tiny swa, yarn", window);
  out.emplace_back("tiny hybrid with experts", hybrid_tiny());
  out.emplace_back("tiny gated mixers, dense", gated_tiny());
  out.emplace_back("tiny softmax experts", softmax_moe_tiny());
  out.emplace_back("tiny layers with one Block", partial_tiny());
  return out;
}

// The shapes of Ling-3.0-tiny, Qwen3.5-4B and Nemotron-3-Nano-4B (one layer of each kind, as in the
// headers of their .sdx), and of a model with wide ordinary attention.
json real_arch(const std::string& which) {
  json j = sydrix::test::tiny_arch(TinyConfig{});
  const json rope = {
      {"kind", "neox"}, {"theta", 10000.0}, {"rotary_dim", 64}, {"scaling", nullptr}};
  json pattern = json::array();
  if (which == "ling") {
    j["hidden"] = 1536;
    const json kda = {{"kind", "kda"},
                      {"n_heads", 16},
                      {"head_dim", 128},
                      {"conv_kernel", 4},
                      {"decay_floor", -5.0}};
    const json mla = {{"kind", "gated_mla"}, {"n_heads", 16}, {"q_rank", 256}, {"kv_rank", 512},
                      {"nope_dim", 128},     {"v_dim", 128},  {"rope", rope}};
    const json dense = {{"kind", "dense_swiglu"}, {"intermediate", 4608}};
    const json moe = {{"kind", "moe"},
                      {"n_experts", 128},
                      {"top_k", 8},
                      {"n_shared", 1},
                      {"expert_intermediate", 512},
                      {"router",
                       {{"score", "sigmoid"},
                        {"norm_topk", true},
                        {"scale", 2.5},
                        {"bias", true},
                        {"groups", 8},
                        {"groups_used", 4}}}};
    pattern.push_back({{"mixer", kda}, {"ffn", dense}});
    pattern.push_back({{"mixer", kda}, {"ffn", moe}});
    pattern.push_back({{"mixer", mla}, {"ffn", moe}});
  } else if (which == "qwen35") {
    j["hidden"] = 2560;
    const json net = {{"kind", "gated_delta_net"},
                      {"n_heads", 32},
                      {"n_qk_heads", 16},
                      {"head_dim", 128},
                      {"conv_kernel", 4}};
    const json gqa = {{"kind", "gqa"},   {"n_heads", 16}, {"n_kv_heads", 4},     {"head_dim", 256},
                      {"qk_norm", true}, {"bias", false}, {"output_gate", true}, {"rope", rope}};
    const json dense = {{"kind", "dense_swiglu"}, {"intermediate", 9216}};
    pattern.push_back({{"mixer", net}, {"ffn", dense}});
    pattern.push_back({{"mixer", gqa}, {"ffn", dense}});
  } else if (which == "nemotron_h") {
    j["hidden"] = 3136;
    const json mamba = {{"kind", "mamba2"}, {"n_heads", 96}, {"head_dim", 80},
                        {"d_state", 128},   {"n_groups", 8}, {"conv_kernel", 4},
                        {"conv_bias", true}};
    const json gqa = {
        {"kind", "gqa"},    {"n_heads", 40}, {"n_kv_heads", 8},           {"head_dim", 128},
        {"qk_norm", false}, {"bias", false}, {"rope", {{"kind", "none"}}}};
    const json dense = {{"kind", "dense"}, {"intermediate", 12544}, {"activation", "relu2"}};
    pattern.push_back({{"mixer", mamba}});
    pattern.push_back({{"ffn", dense}});
    pattern.push_back({{"mixer", gqa}});
  } else {
    j["hidden"] = 2048;
    const json gqa = {{"kind", "gqa"},   {"n_heads", 32}, {"n_kv_heads", 8}, {"head_dim", 128},
                      {"qk_norm", true}, {"bias", false}, {"rope", rope}};
    json swa = gqa;
    swa["kind"] = "swa";
    swa["window"] = 4096;
    const json dense = {{"kind", "dense_swiglu"}, {"intermediate", 6144}};
    pattern.push_back({{"mixer", gqa}, {"ffn", dense}});
    pattern.push_back({{"mixer", swa}, {"ffn", dense}});
  }
  j["n_layers"] = pattern.size();
  j["layers"] = {{"pattern", pattern}, {"repeat", 1}};
  return j;
}

struct Named {
  std::string name;
  std::unique_ptr<Block> block;
};

// The Blocks of every layer of a model, for which the arch descriptor is the whole of the shape.
std::vector<Named> blocks_of(const std::string& what, const json& arch_json) {
  std::vector<Named> out;
  auto arch = sydrix::core::parse_arch_descriptor(arch_json);
  CHECK(arch.is_ok());
  if (!arch.is_ok()) {
    std::fprintf(stderr, "  %s: %s\n", what.c_str(), arch.status().message().c_str());
    return out;
  }
  const auto add = [&](const std::string& role, size_t layer,
                       sydrix::Result<std::unique_ptr<Block>> made) {
    CHECK(made.is_ok());
    if (made.is_ok()) {
      out.push_back(
          {what + ", layer " + std::to_string(layer) + " " + role, std::move(made.value())});
    } else {
      std::fprintf(stderr, "  %s: %s\n", what.c_str(), made.status().message().c_str());
    }
  };
  for (size_t i = 0; i < arch.value().layers.size(); ++i) {
    const auto& layer = arch.value().layers[i];
    if (layer.mixer.present()) {
      add("mixer", i, sydrix::blocks::make_mixer(layer.mixer, arch.value()));
    }
    if (layer.ffn.present()) {
      add("ffn", i, sydrix::blocks::make_ffn(layer.ffn, arch.value()));
    }
  }
  return out;
}

std::vector<Named> all_blocks() {
  std::vector<Named> out;
  const auto append = [&](std::vector<Named> more) {
    std::ranges::move(more, std::back_inserter(out));
  };
  for (const auto& [name, c] : tiny_configs()) {
    append(blocks_of(name, sydrix::test::tiny_arch(c)));
  }
  append(blocks_of("ling-like", real_arch("ling")));
  append(blocks_of("qwen3.5-like", real_arch("qwen35")));
  append(blocks_of("nemotron-h-like", real_arch("nemotron_h")));
  append(blocks_of("wide gqa", real_arch("gqa")));
  return out;
}

LatentSpec latent_spec(const sydrix::blocks::GatedMlaParams& p) {
  return {.n_heads = p.n_heads,
          .q_rank = p.q_rank,
          .kv_rank = p.kv_rank,
          .nope_dim = p.nope_dim,
          .v_dim = p.v_dim,
          .rotary_dim = p.rope.rotary_dim};
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Arithmetic: no GPU
// ---------------------------------------------------------------------------------------------

TEST_CASE("scratch: what a Block asks for never shrinks as the chunk grows") {
  const auto blocks = all_blocks();
  CHECK(blocks.size() > 30);
  for (const auto& [name, block] : blocks) {
    CHECK(block->scratch_bytes(1) > 0);
    uint64_t before = 0;
    for (uint32_t rows = 1; rows <= kMaxRows; ++rows) {
      const uint64_t bytes = block->scratch_bytes(rows);
      if (bytes < before) {
        std::fprintf(stderr, "  %s (%s): %u rows ask for %llu, one less for %llu\n", name.c_str(),
                     name_of(block->kind()), rows, static_cast<unsigned long long>(bytes),
                     static_cast<unsigned long long>(before));
        CHECK(bytes >= before);
        break;
      }
      before = bytes;
    }
  }
}

TEST_CASE("scratch: a Block without the experts of another unit needs no more than the whole") {
  size_t checked = 0;
  for (const auto& [name, block] : all_blocks()) {
    if (block->kind() != BlockKind::kMoe) {
      continue;
    }
    const std::array<uint32_t, 3> missing = {0, 3, 7};
    auto rest = block->without_experts(missing);
    CHECK(rest.is_ok());
    if (!rest.is_ok()) {
      continue;
    }
    ++checked;
    for (uint32_t rows = 1; rows <= kMaxRows; ++rows) {
      if (rest.value()->scratch_bytes(rows) > block->scratch_bytes(rows)) {
        std::fprintf(stderr, "  %s: %u rows\n", name.c_str(), rows);
        CHECK(rest.value()->scratch_bytes(rows) <= block->scratch_bytes(rows));
        break;
      }
    }
  }
  CHECK(checked >= 4);
}

TEST_CASE("scratch: latent attention goes the unfolded way for every chunk above max_folded_rows") {
  // scratch_bytes() relies on it: it counts the folded way for no more tokens than that.
  size_t unfolding = 0;
  for (const auto& [name, block] : all_blocks()) {
    if (block->kind() != BlockKind::kGatedMla) {
      continue;
    }
    const auto spec =
        latent_spec(static_cast<const sydrix::blocks::GatedMlaBlock&>(*block).params());
    const uint32_t few = spec.max_folded_rows();
    if (few == kNever) {
      for (const uint32_t pos0 : {0U, 1U, 100U, 1000U, 8000U}) {
        CHECK(!spec.unfolds(4 * kMaxRows, pos0));
      }
      continue;
    }
    ++unfolding;
    CHECK(!spec.unfolds(few, 0));
    for (uint32_t rows = few + 1; rows <= 4 * kMaxRows; ++rows) {
      for (const uint32_t pos0 : {0U, 1U, 100U, 1000U, 8000U}) {
        if (!spec.unfolds(rows, pos0)) {
          std::fprintf(stderr, "  %s: %u rows at %u do not unfold, max_folded_rows() is %u\n",
                       name.c_str(), rows, pos0, few);
          CHECK(spec.unfolds(rows, pos0));
          rows = 4 * kMaxRows;
          break;
        }
      }
    }
  }
  CHECK(unfolding >= 2);  // the tiny model with 16 heads, and the one of Ling's shape
}

TEST_CASE("scratch: a plan asks for as much as the neediest Block") {
  TinyConfig c = softmax_moe_tiny();
  c.mixers = {"kda", "gated_mla", "gqa"};
  c.n_layers = 3;
  c.n_experts = 16;
  c.top_k = 4;
  const auto path = sydrix::test::write_tiny_model(c, "scratch_plan.sdx");
  auto header = sydrix::format::read_sdx_header(path);
  REQUIRE(header.is_ok());
  auto plan = sydrix::runtime::build_execution_plan(header.value());
  REQUIRE(plan.is_ok());
  for (const uint32_t rows : {1U, 7U, 64U, kMaxRows}) {
    uint64_t most = 0;
    for (const auto& layer : plan.value().layers) {
      layer.each_block(
          [&](const Block& block) { most = std::max(most, block.scratch_bytes(rows)); });
    }
    CHECK(plan.value().scratch_bytes(rows) == most);
    CHECK(most > 0);
  }
}

// ---------------------------------------------------------------------------------------------
// Canaries: a guard behind the scratch, on the GPU
// ---------------------------------------------------------------------------------------------

namespace {

constexpr uint64_t kGuardBytes = 1ULL << 20;
constexpr uint8_t kGuardByte = 0xA5;

// A tiny model whose weights the Blocks of its plan read, and what it takes to encode one Block.
struct Rig {
  std::unique_ptr<sydrix::runtime::Runtime> runtime;
  ChipProfile chip;
  sydrix::runtime::ExecutionPlan plan;
  NS::SharedPtr<MTL::Buffer> weights;
  NS::SharedPtr<MTL::Buffer> rope;
  std::optional<Kernels> kernels;
};

std::unique_ptr<Rig> make_rig(const TinyConfig& c, const std::string& file_name,
                              const ChipProfile& chip) {
  auto rig = std::make_unique<Rig>();
  rig->chip = chip;
  rig->runtime = make_runtime(rig->chip);
  if (!rig->runtime || rig->runtime->gpu() == nullptr) {
    return nullptr;
  }
  auto* gpu = rig->runtime->gpu();
  const auto path = sydrix::test::write_tiny_model(c, file_name);
  auto header = sydrix::format::read_sdx_header(path);
  CHECK(header.is_ok());
  if (!header.is_ok()) {
    return nullptr;
  }
  auto plan = sydrix::runtime::build_execution_plan(header.value());
  CHECK(plan.is_ok());
  if (!plan.is_ok()) {
    return nullptr;
  }
  rig->plan = std::move(plan.value());
  // The weights are addressed by their place in the file.
  std::ifstream in(path, std::ios::binary);
  const std::vector<char> file((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
  auto weights = gpu->new_buffer(file.size());
  auto kernels = Kernels::load(*gpu, rig->chip, rig->plan.matrix_shapes, rig->plan.head_shapes,
                               rig->plan.op_sets);
  CHECK(weights.is_ok());
  CHECK(kernels.is_ok());
  if (!weights.is_ok() || !kernels.is_ok()) {
    return nullptr;
  }
  rig->weights = weights.value();
  std::memcpy(rig->weights->contents(), file.data(), file.size());
  rig->kernels = kernels.value();
  const auto table = sydrix::runtime::rope_inv_freq(rig->plan);
  auto rope = gpu->new_buffer(std::max<uint64_t>(256, table.size() * sizeof(float)));
  CHECK(rope.is_ok());
  if (!rope.is_ok()) {
    return nullptr;
  }
  rig->rope = rope.value();
  std::memcpy(rig->rope->contents(), table.data(), table.size() * sizeof(float));
  return rig;
}

struct Chunk {
  uint32_t rows = 0;
  uint32_t pos0 = 0;
  uint32_t sized_for = 0;  // the scratch is that of scratch_bytes(sized_for), which is >= rows
};

// Encodes one chunk through a Block that has a scratch of scratch_bytes(sized_for) and a guard
// behind it; false if anything wrote into the guard.
bool canary(Rig& rig, size_t layer, bool ffn, const Chunk& chunk) {
  AutoreleaseScope pool;
  auto* gpu = rig.runtime->gpu();
  const auto& plan_layer = rig.plan.layers[layer];
  if ((ffn ? plan_layer.ffn : plan_layer.mixer) == nullptr) {
    return true;  // the layer has no such Block
  }
  const Block& block = ffn ? *plan_layer.ffn : *plan_layer.mixer;
  const auto fp = block.footprint();
  const uint32_t hidden = rig.plan.arch.hidden;
  const uint64_t asked = block.scratch_bytes(chunk.sized_for);

  const auto buffer = [&](uint64_t bytes, uint8_t fill) {
    auto made = gpu->new_buffer(std::max<uint64_t>(bytes, 256));
    CHECK(made.is_ok());
    NS::SharedPtr<MTL::Buffer> buf = made.is_ok() ? made.value() : NS::SharedPtr<MTL::Buffer>();
    if (buf) {
      std::memset(buf->contents(), fill, buf->length());
    }
    return buf;
  };
  const auto scratch = buffer(asked + kGuardBytes, 0);
  const auto in = buffer(uint64_t{chunk.rows} * hidden * sizeof(float), 0);
  const auto out = buffer(uint64_t{chunk.rows} * hidden * sizeof(float), 0);
  const auto state = buffer(fp.state_bytes_per_position * (chunk.pos0 + chunk.rows), 0);
  const auto carry = buffer(fp.carry_bytes, 0);
  if (!scratch || !in || !out || !state || !carry) {
    return false;
  }
  std::memset(static_cast<uint8_t*>(scratch->contents()) + asked, kGuardByte, kGuardBytes);
  std::mt19937 rng(chunk.rows * 131 + chunk.pos0);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::generate_n(static_cast<float*>(in->contents()), static_cast<size_t>(chunk.rows) * hidden,
                  [&] { return dist(rng); });

  const sydrix::blocks::BlockIo io{
      .in = {in.get(), 0},
      .out = {out.get(), 0},
      .scratch = {scratch.get(), 0},
      .state = {state.get(), 0},
      .carry_in = {carry.get(), 0},
      .carry_out = {carry.get(), 0},
      .rope_inv_freq = BufView{rig.rope.get()}.f32_at(plan_layer.rope_offset),
      .rows = chunk.rows,
      .pos0 = chunk.pos0,
      .state_capacity = chunk.pos0 + chunk.rows,
  };
  CommandStream stream(gpu->queue());
  // As in a forward pass, where one or two tokens take kernels of their own.
  MetalOps ops(stream, *rig.kernels, rig.weights.get(), rig.chip,
               chunk.rows <= MetalOps::kHalfInputRows);
  block.encode(ops, io);
  const auto st = stream.sync();
  CHECK(st.is_ok());

  const auto* guard = static_cast<const uint8_t*>(scratch->contents()) + asked;
  uint64_t hit = 0;
  uint64_t first = kGuardBytes;
  for (uint64_t i = 0; i < kGuardBytes; ++i) {
    if (guard[i] != kGuardByte) {
      first = std::min(first, i);
      ++hit;
    }
  }
  if (hit != 0) {
    std::fprintf(stderr,
                 "  layer %zu %s (%s): %u rows at %u, scratch for %u rows (%llu bytes): %llu "
                 "bytes of the guard written, the first %llu behind the end\n",
                 layer, ffn ? "ffn" : "mixer", name_of(block.kind()), chunk.rows, chunk.pos0,
                 chunk.sized_for, static_cast<unsigned long long>(asked),
                 static_cast<unsigned long long>(hit), static_cast<unsigned long long>(first));
  }
  CHECK(hit == 0);
  return hit == 0;
}

// The chunks that every Block gets: short and long, a whole scratch and one that is larger than
// the chunk needs.
std::vector<Chunk> common_chunks() {
  std::vector<Chunk> out;
  for (const uint32_t rows : {1U, 2U, 7U, 8U, 9U, 15U, 16U, 17U, 33U, 64U, 200U, kMaxRows}) {
    for (const uint32_t pos0 : {0U, 40U}) {
      out.push_back({rows, pos0, rows});
    }
  }
  // A scratch for 64 rows, and one for the longest chunk, each of them used by shorter ones.
  for (const uint32_t rows : {1U, 7U, 33U, 64U}) {
    out.push_back({rows, 0, 64});
    out.push_back({rows, 40, 64});
  }
  for (const uint32_t rows : {1U, 33U, 500U}) {
    out.push_back({rows, 0, kMaxRows});
  }
  return out;
}

void canary_model(const TinyConfig& c, const std::string& file_name,
                  const std::vector<Chunk>& extra = {}, const ChipProfile& chip = {}) {
  auto rig = make_rig(c, file_name, chip);
  if (!rig) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto chunks = common_chunks();
  chunks.insert(chunks.end(), extra.begin(), extra.end());
  size_t bad = 0;
  for (size_t layer = 0; layer < rig->plan.layers.size(); ++layer) {
    for (const bool ffn : {false, true}) {
      for (const auto& chunk : chunks) {
        bad += canary(*rig, layer, ffn, chunk) ? 0 : 1;
      }
    }
  }
  CHECK(bad == 0);
}

// Chunks of a gated_mla layer on both sides of the switch between its two ways: the smallest one
// that unfolds and the one before, at positions where the way differs.
std::vector<Chunk> latent_chunks(const TinyConfig& c) {
  std::vector<Chunk> out;
  const auto blocks = blocks_of("mla", sydrix::test::tiny_arch(c));
  const auto mla = std::ranges::find_if(
      blocks, [](const Named& b) { return b.block->kind() == BlockKind::kGatedMla; });
  CHECK(mla != blocks.end());
  if (mla == blocks.end()) {
    return out;
  }
  const auto spec =
      latent_spec(static_cast<const sydrix::blocks::GatedMlaBlock&>(*mla->block).params());
  const uint32_t few = spec.max_folded_rows();
  if (few == kNever) {
    return out;
  }
  for (const uint32_t pos0 : {0U, 1U, 100U, 300U, 2000U}) {
    uint32_t first = 0;
    for (uint32_t rows = 1; rows <= kMaxRows && first == 0; ++rows) {
      first = spec.unfolds(rows, pos0) ? rows : 0;
    }
    if (first == 0) {
      continue;
    }
    for (const uint32_t sized_for : {first, kMaxRows}) {
      out.push_back({first, pos0, sized_for});
      if (first > 1) {
        out.push_back({first - 1, pos0, sized_for});
      }
    }
  }
  // The longest chunk that is folded at the start of a context, and the next one.
  out.push_back({few, 0, few});
  out.push_back({few + 1, 0, few + 1});
  out.push_back({few, 0, kMaxRows});
  return out;
}

}  // namespace

TEST_CASE("scratch canary: ordinary attention and a dense FFN, one token and many") {
  canary_model(TinyConfig{}, "scratch_gqa.sdx");
  TinyConfig window = wide_tiny();
  window.n_layers = 3;
  window.window = 16;
  window.rope = "neox";
  canary_model(window, "scratch_swa.sdx");
}

TEST_CASE("scratch canary: a single token that attends a long context") {
  // As many simdgroups as k_attention_token_matrix takes, for 5 and 9 query heads per KV head.
  ChipProfile chip;
  chip.attention_matrix_sgs = 100000;
  for (const uint32_t heads : {5U, 9U}) {
    TinyConfig c = wide_tiny();
    c.head_dim = 128;
    c.n_heads = heads;
    c.n_kv_heads = 1;
    c.context_length = 4096;
    canary_model(c, "scratch_long" + std::to_string(heads) + ".sdx",
                 {{1, 1599, 1}, {1, 2399, 1}, {1, 2399, kMaxRows}}, chip);
  }
}

TEST_CASE("scratch canary: recurrent mixers, whole and partial blocks of tokens") {
  for (const char* mixer : {"kda", "gated_delta_net", "mamba2"}) {
    TinyConfig c;
    c.mixers = {mixer};
    c.seed = 41;
    // 8 tokens make a block: below it, on it, and a block and a part.
    canary_model(c, std::string("scratch_") + mixer + ".sdx",
                 {{5, 0, 8}, {8, 0, 8}, {9, 0, 16}, {16, 0, 16}, {23, 0, 24}});
  }
}

TEST_CASE("scratch canary: attention with an output gate, FFNs without a gate") {
  canary_model(gated_tiny(), "scratch_gated.sdx");
}

TEST_CASE("scratch canary: mixture of experts, on both sides of moe_sort_min_rows") {
  TinyConfig c = hybrid_tiny();
  c.mixers = {"gqa"};
  c.n_layers = 2;
  const uint32_t at = ChipProfile{}.moe_sort_min_rows;
  std::vector<Chunk> around;
  for (const uint32_t rows : {at - 1, at, at + 1}) {
    around.push_back({rows, 0, rows});
    around.push_back({rows, 0, at + 1});
    around.push_back({rows, 0, kMaxRows});
  }
  canary_model(c, "scratch_moe.sdx", around);
  canary_model(softmax_moe_tiny(), "scratch_moe_softmax.sdx", around);
}

TEST_CASE("scratch canary: gated latent attention, folded and unfolded") {
  for (const uint32_t heads : {16U, 4U}) {
    TinyConfig c = wide_tiny();
    c.mixers = {"gated_mla"};
    c.n_heads = heads;
    c.n_layers = 1;
    c.context_length = 4096;
    c.matrix_dtype = SdxDtype::kQ4K;
    c.seed = 43 + heads;
    canary_model(c, "scratch_mla" + std::to_string(heads) + ".sdx", latent_chunks(c));
  }
}

TEST_CASE("scratch canary: every kind of Block in one model") {
  TinyConfig c = hybrid_tiny();
  c.n_heads = 16;
  c.context_length = 4096;
  canary_model(c, "scratch_hybrid.sdx", latent_chunks(c));
}

TEST_CASE("scratch canary: layers with only a mixer or only an FFN") {
  TinyConfig c = partial_tiny();
  c.n_heads = 16;
  c.context_length = 4096;
  canary_model(c, "scratch_partial.sdx", latent_chunks(c));
}
