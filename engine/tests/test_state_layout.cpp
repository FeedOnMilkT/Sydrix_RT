// Where the state of a layer's Blocks lies (runtime/state_layout.hpp): the regions of a layer's
// buffer, the capacity of a ring, and that the pool allocates what the layout says.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "blocks/block.hpp"
#include "common/sdx_params_attention.h"
#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/state_layout.hpp"
#include "runtime/state_pool.hpp"
#include "support/engine_fixture.hpp"
#include "support/tiny_model.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::runtime::BlockState;
using sydrix::runtime::ExecutionPlan;
using sydrix::runtime::kPassChunks;
using sydrix::runtime::LayerStateLayout;
using sydrix::runtime::state_layout;
using sydrix::runtime::StatePool;
using sydrix::runtime::StateShape;
using sydrix::test::TinyConfig;

constexpr uint64_t kAlign = 256;

// The plan of a tiny model; needs no GPU.
std::optional<ExecutionPlan> plan_of(const TinyConfig& c, const std::string& file_name) {
  const auto path = sydrix::test::write_tiny_model(c, file_name);
  const auto header = sydrix::format::read_sdx_header(path);
  if (!header.is_ok()) {
    std::fprintf(stderr, "  header: %s\n", header.status().message().c_str());
    CHECK(false);
    return std::nullopt;
  }
  auto plan = sydrix::runtime::build_execution_plan(header.value());
  if (!plan.is_ok()) {
    std::fprintf(stderr, "  plan: %s\n", plan.status().message().c_str());
    CHECK(false);
    return std::nullopt;
  }
  return std::move(plan.value());
}

// Attention layers that read all positions.
TinyConfig plain() {
  TinyConfig c;
  c.n_layers = 3;
  c.context_length = 1024;
  return c;
}

// The first two layers read the last 100 positions.
TinyConfig ring() {
  TinyConfig c;
  c.n_layers = 3;
  c.window = 100;
  c.rotary_dim = c.head_dim;
  c.context_length = 8192;
  return c;
}

// Layers of recurrent state only, and of a latent cache besides.
TinyConfig recurrent() {
  TinyConfig c;
  c.mixers = {"kda", "gated_mla"};
  c.context_length = 1024;
  c.seed = 50;
  return c;
}

// A ring, recurrent state, a latent cache and a whole cache in one model.
TinyConfig mixed() {
  TinyConfig c;
  c.n_layers = 4;
  c.mixers = {"gqa", "kda", "gated_mla", "gqa"};
  c.window = 45;
  c.head_dim = 128;
  c.rotary_dim = 128;
  c.context_length = 1024;
  return c;
}

// The recurrent mixers whose states have other shapes.
TinyConfig states() {
  TinyConfig c;
  c.n_layers = 3;
  c.mixers = {"gated_delta_net", "mamba2", "gqa"};
  c.context_length = 1024;
  c.seed = 53;
  return c;
}

// Mixers alone, an FFN alone, and both: the layers that keep nothing have no state at all.
TinyConfig partial() {
  TinyConfig c;
  c.n_layers = 5;
  c.mixers = {"gqa", "kda"};
  c.layer_parts = {"mixer", "ffn", "mixer", "mixer", "both"};
  c.context_length = 1024;
  c.seed = 51;
  return c;
}

// What a layer's Block declares; all zeros for one that the layer lacks.
sydrix::blocks::BlockFootprint footprint_of(const std::unique_ptr<sydrix::blocks::Block>& block) {
  return block != nullptr ? block->footprint() : sydrix::blocks::BlockFootprint{};
}

struct Case {
  const char* name;
  TinyConfig config;
};

std::vector<Case> cases() {
  return {{"plain", plain()}, {"ring", ring()},     {"recurrent", recurrent()},
          {"mixed", mixed()}, {"states", states()}, {"partial", partial()}};
}

std::vector<StateShape> shapes() {
  return {{.max_ctx = 1000, .max_rows = 64},
          {.max_ctx = 1000, .max_rows = 64, .rewind = 0, .carry_slots = 4},
          {.max_ctx = 1000, .max_rows = 512},
          {.max_ctx = 700, .max_rows = 512, .carry_slots = 2},
          {.max_ctx = 64, .max_rows = 16, .rewind = 8, .carry_slots = 3},
          {.max_ctx = 8000, .max_rows = 800, .rewind = 3000},
          {.max_ctx = 1, .max_rows = 1, .rewind = 0, .carry_slots = 2}};
}

// [begin, end) of every region of a layer's buffer, in the order of the buffer.
using Region = std::pair<uint64_t, uint64_t>;

void check_tiles(const LayerStateLayout& l, const std::vector<Region>& regions) {
  uint64_t end = 0;
  for (const auto& [from, to] : regions) {
    CHECK(from == end);  // no gap and no overlap
    CHECK(to >= from);
    end = to;
  }
  CHECK(end == l.bytes);
}

}  // namespace

TEST_CASE("state layout: the regions of a layer tile its buffer and end at its size") {
  bool saw_ring = false;
  bool saw_carry = false;
  bool saw_cache = false;
  bool saw_empty = false;
  for (const auto& [name, config] : cases()) {
    const auto plan = plan_of(config, std::string("layout_tiles_") + name + ".sdx");
    REQUIRE(plan.has_value());
    for (const auto& shape : shapes()) {
      for (const auto& layer : plan->layers) {
        const auto mixer = footprint_of(layer.mixer);
        const auto ffn = footprint_of(layer.ffn);
        const auto l = state_layout(layer, shape);

        // What the Blocks declare is what the layout holds.
        CHECK(l.mixer.bytes_per_position == mixer.state_bytes_per_position);
        CHECK(l.mixer.run_bytes == mixer.state_run_bytes);
        CHECK(l.mixer.window == mixer.state_window);
        CHECK(l.mixer.carry_bytes == mixer.carry_bytes);
        CHECK(l.ffn.bytes_per_position == ffn.state_bytes_per_position);
        CHECK(l.ffn.run_bytes == ffn.state_run_bytes);
        CHECK(l.ffn.window == ffn.state_window);
        CHECK(l.ffn.carry_bytes == ffn.carry_bytes);

        // The mixer's positions, the FFN's, then the slots.
        std::vector<Region> regions;
        const uint64_t mixer_end =
            l.mixer.offset + mixer.state_bytes_per_position * l.mixer.capacity;
        const uint64_t ffn_end = l.ffn.offset + ffn.state_bytes_per_position * l.ffn.capacity;
        CHECK(l.mixer.offset == 0);
        regions.emplace_back(l.mixer.offset, mixer_end);
        regions.emplace_back(l.ffn.offset, ffn_end);
        CHECK(l.carry_offset == ffn_end);
        for (uint32_t slot = 0; slot < shape.carry_slots; ++slot) {
          const uint64_t at = l.carry_offset + slot * l.carry_stride;
          regions.emplace_back(at, at + l.carry_stride);
        }
        check_tiles(l, regions);

        // Inside a slot the two Blocks do not meet, and the slots keep their alignment.
        const uint64_t carry = mixer.carry_bytes + ffn.carry_bytes;
        CHECK(l.carry_stride % kAlign == 0);
        CHECK(l.carry_stride >= carry);
        CHECK(l.carry_stride - carry < kAlign);
        CHECK(l.mixer.carry_offset == 0);
        CHECK(l.ffn.carry_offset == mixer.carry_bytes);
        CHECK(l.ffn.carry_offset + ffn.carry_bytes <= l.carry_stride);

        // A layer that keeps nothing has no buffer.
        const bool keeps = mixer.stateful() || ffn.stateful();
        CHECK((l.bytes != 0) == keeps);

        // Never more positions than the context has, and all of them without a window.
        const uint32_t all = sydrix::runtime::position_capacity(shape.max_ctx);
        CHECK(all >= shape.max_ctx);
        CHECK(all % 8 == 0);
        CHECK(all - shape.max_ctx < 8);
        const std::pair<const BlockState*, bool> parts[] = {{&l.mixer, layer.mixer != nullptr},
                                                            {&l.ffn, layer.ffn != nullptr}};
        for (const auto& [b, present] : parts) {
          CHECK(present || (b->capacity == 0 && b->bytes_per_position == 0));
          CHECK(b->capacity <= all);
          CHECK(!present || b->window != 0 || b->capacity == all);
          CHECK(b->window == 0 || b->capacity >= std::min<uint32_t>(b->window, all));
        }
        saw_ring = saw_ring || mixer.state_window != 0;
        saw_carry = saw_carry || l.carry_stride != 0;
        saw_cache = saw_cache || mixer.state_bytes_per_position != 0;
        saw_empty = saw_empty || l.bytes == 0;
      }
    }
  }
  // The cases above would prove little without all three kinds of state, and a layer with none.
  CHECK(saw_ring);
  CHECK(saw_carry);
  CHECK(saw_cache);
  CHECK(saw_empty);
}

TEST_CASE("state layout: a cache that reads all positions holds the whole context") {
  const auto plan = plan_of(plain(), "layout_plain.sdx");
  REQUIRE(plan.has_value());
  const StateShape shape{.max_ctx = 1000, .max_rows = 64};
  for (const auto& layer : plan->layers) {
    const auto l = state_layout(layer, shape);
    const uint64_t row = layer.mixer->footprint().state_bytes_per_position;
    CHECK(row != 0);
    CHECK(l.mixer.capacity == 1000);
    CHECK(l.bytes == row * 1000);
    CHECK(l.carry_stride == 0);
    CHECK(l.ffn.bytes_per_position == 0);
  }
  // Groups of 8, for the matrix attention kernel.
  const StateShape odd{.max_ctx = 997, .max_rows = 64};
  CHECK(state_layout(plan->layers[0], odd).mixer.capacity == 1000);
}

TEST_CASE("state layout: a ring holds the window and what a pass or a rewind writes besides") {
  const auto plan = plan_of(ring(), "layout_ring.sdx");
  REQUIRE(plan.has_value());
  REQUIRE(plan->layers.size() == 3);
  constexpr uint64_t kBlock = SDX_ATTN_MMA_KEY_BLOCK;
  constexpr uint32_t kWindow = 100;
  const auto expect = [&](uint32_t max_ctx, uint32_t rows, uint32_t rewind) {
    const uint64_t more = std::max<uint64_t>(uint64_t{kPassChunks} * rows, rewind);
    const uint64_t rounded = (kWindow + more + kBlock - 1) / kBlock * kBlock;
    const uint64_t all = (uint64_t{max_ctx} + 7) / 8 * 8;
    return static_cast<uint32_t>(std::min(rounded, all));
  };
  struct Try {
    uint32_t ctx, rows, rewind, capacity;
  };
  // The last column is worked out by hand, so the rule above cannot be wrong in the same way.
  for (const Try t : {Try{8000, 512, 1024, 1152},  // a rewind as long as two chunks
                      Try{8000, 800, 1024, 1728},  // two chunks of 800
                      Try{8000, 64, 3000, 3104},   // a longer rewind
                      Try{8000, 64, 0, 256},       // 100 + 128, in blocks of 32
                      Try{700, 512, 1024, 704},    // the context is shorter than the ring
                      Try{1000, 64, 1U << 20, 1000}}) {
    const StateShape shape{.max_ctx = t.ctx, .max_rows = t.rows, .rewind = t.rewind};
    CHECK(expect(t.ctx, t.rows, t.rewind) == t.capacity);
    for (size_t i = 0; i < plan->layers.size(); ++i) {
      const auto l = state_layout(plan->layers[i], shape);
      if (i + 1 < plan->layers.size()) {
        CHECK(l.mixer.window == kWindow);
        CHECK(l.mixer.capacity == t.capacity);
      } else {
        CHECK(l.mixer.window == 0);
        CHECK(l.mixer.capacity == (t.ctx + 7) / 8 * 8);
      }
      CHECK(l.mixer.capacity % 8 == 0);
    }
  }
}

TEST_CASE("state layout: slots of recurrent state are aligned and as many as the shape says") {
  const auto plan = plan_of(recurrent(), "layout_slots.sdx");
  REQUIRE(plan.has_value());
  bool saw_slots = false;
  for (const uint32_t slots : {2U, 3U, 4U, 8U}) {
    const StateShape shape{.max_ctx = 500, .max_rows = 64, .carry_slots = slots};
    for (const auto& layer : plan->layers) {
      const auto mixer = footprint_of(layer.mixer);
      const auto l = state_layout(layer, shape);
      if (mixer.carry_bytes == 0) {
        CHECK(l.carry_stride == 0);
        continue;
      }
      saw_slots = true;
      CHECK(l.carry_stride == (mixer.carry_bytes + kAlign - 1) / kAlign * kAlign);
      CHECK(l.bytes - l.carry_offset == l.carry_stride * slots);
    }
  }
  CHECK(saw_slots);
}

TEST_CASE("state layout: StatePool::state_bytes is the sum of the layers' buffers") {
  for (const auto& [name, config] : cases()) {
    const auto plan = plan_of(config, std::string("layout_sum_") + name + ".sdx");
    REQUIRE(plan.has_value());
    for (const auto& shape : shapes()) {
      uint64_t sum = 0;
      for (const auto& layer : plan->layers) {
        sum += state_layout(layer, shape).bytes;
      }
      CHECK(StatePool::state_bytes(*plan, shape) == sum);
    }
  }
}

TEST_CASE("state layout: the pool allocates what the layout says") {
  for (const auto& [name, config] : cases()) {
    auto fx = sydrix::test::load_tiny(config, std::string("layout_pool_") + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto& plan = fx->model->plan();
    const uint32_t ctx = 700;
    auto session = sydrix::test::make_session(*fx->model, ctx, 128);
    REQUIRE(session != nullptr);
    const StateShape shape{.max_ctx = ctx, .max_rows = 128};
    const auto& state = session->state_pool().gpu_state();
    REQUIRE(state.layer_state.size() == plan.layers.size());
    uint64_t allocated = 0;
    for (size_t i = 0; i < plan.layers.size(); ++i) {
      const auto& held = state.layer_state[i];
      const auto l = state_layout(plan.layers[i], shape);
      CHECK(held.layout.bytes == l.bytes);
      CHECK(held.layout.mixer.offset == l.mixer.offset);
      CHECK(held.layout.mixer.capacity == l.mixer.capacity);
      CHECK(held.layout.ffn.offset == l.ffn.offset);
      CHECK(held.layout.ffn.capacity == l.ffn.capacity);
      CHECK(held.layout.carry_offset == l.carry_offset);
      CHECK(held.layout.carry_stride == l.carry_stride);
      CHECK((held.buffer != nullptr) == (l.bytes != 0));
      if (held.buffer != nullptr) {
        CHECK(held.buffer->length() == l.bytes);
        allocated += held.buffer->length();
      }
    }
    CHECK(allocated == StatePool::state_bytes(plan, shape));
    // The windows that the session reads are those of the layouts.
    std::vector<StatePool::Window> windows;
    for (const auto& layer : plan.layers) {
      const auto l = state_layout(layer, shape);
      for (const BlockState* b : {&l.mixer, &l.ffn}) {
        const StatePool::Window w{b->window, b->capacity};
        if (w.window != 0 && std::ranges::find(windows, w) == windows.end()) {
          windows.push_back(w);
        }
      }
    }
    CHECK(std::ranges::equal(session->state_pool().windows(), windows));
  }
}
