// ADR-009 step 1 on synthetic models: state exported from one session and imported into another
// continues exactly like the session that was never interrupted.
#include <algorithm>
#include <cstddef>
#include <vector>

#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::runtime::GenerateOptions;
using sydrix::runtime::GenerateResult;
using sydrix::runtime::Session;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

std::vector<int32_t> generate(Session& s, uint32_t n) {
  std::vector<int32_t> out;
  GenerateResult result;
  CHECK(s.generate(
             {.max_tokens = n},
             [&](int32_t t) {
               out.push_back(t);
               return true;
             },
             result)
            .is_ok());
  return out;
}

// Copies the first `n` tokens of `from` to the end of `to`, `segment` at a time.
void move_state(const Session& from, Session& to, size_t n, size_t segment) {
  const auto info = from.state_info().value();
  for (size_t at = 0; at < n; at += segment) {
    const size_t count = std::min(segment, n - at);
    std::vector<std::byte> bytes(count * info.bytes_per_token);
    const auto whole = from.export_state(at, count, bytes);
    REQUIRE(whole.is_ok());
    REQUIRE(to.import_state(from.tokens().subspan(at, count), bytes, whole.value()).is_ok());
  }
}

// A session whose windowed layers keep the window, two chunks of 64 and `rewind` positions; with
// kWhole all of them.
constexpr uint32_t kWhole = 1U << 20;
std::unique_ptr<Session> ring_session(sydrix::runtime::Model& model, uint32_t rewind) {
  auto s = Session::create(
      model, {.max_context = 1000, .max_chunk = 64, .max_logit_rows = 64, .rewind = rewind});
  return s.is_ok() ? std::move(s.value()) : nullptr;
}

// Two of three layers read the last 45 positions, of which a ring_session() of 0 keeps 192.
TinyConfig windowed(uint32_t head_dim) {
  TinyConfig c;
  c.n_layers = 3;
  c.window = 45;
  c.head_dim = head_dim;
  c.rotary_dim = head_dim;
  c.context_length = 1024;
  return c;
}

std::vector<float> all_logits(Session& s, std::span<const int32_t> tokens) {
  std::vector<float> out;
  CHECK(s.prefill_all_logits(tokens, [&](size_t, uint32_t rows, const float* l) {
           out.insert(out.end(), l, l + size_t{rows} * 96);
         }).is_ok());
  return out;
}

}  // namespace

static void check_roundtrip(const TinyConfig& c, const std::string& file_name) {
  auto fx = load_tiny(c, file_name);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(70, 96, 5);
  auto a = make_session(*fx->model, 256);
  auto b = make_session(*fx->model, 157);  // another max_context: other strides
  auto c2 = make_session(*fx->model, 256);
  REQUIRE(a && b && c2);
  REQUIRE(a->prefill(prompt).is_ok());
  generate(*a, 26);
  REQUIRE(a->n_tokens() == 96);

  move_state(*a, *b, 96, 32);
  CHECK(b->n_tokens() == 96);
  CHECK(b->pending_logits().empty());
  // As in a session that was cut back to the same tokens.
  REQUIRE(a->truncate(96).is_ok());
  CHECK(generate(*a, 40) == generate(*b, 40));

  // A prefix from the export, the rest by prefill.
  move_state(*a, *c2, 64, 32);
  REQUIRE(c2->prefill(a->tokens().subspan(64, 40)).is_ok());
  REQUIRE(a->truncate(64).is_ok());
  const auto rest = std::vector<int32_t>(c2->tokens().begin() + 64, c2->tokens().end());
  REQUIRE(a->prefill(rest).is_ok());
  CHECK(generate(*a, 40) == generate(*c2, 40));
}

TEST_CASE("session state: export and import continue token for token") {
  check_roundtrip(TinyConfig{}, "state_roundtrip.sdx");
}

// A layer without a mixer keeps no state, and the layout id and the bytes per token follow from
// the Blocks that there are, so a model of such layers moves through the same export and import.
TEST_CASE("session state: layers with one Block export and import like the others") {
  TinyConfig c;
  c.n_layers = 5;
  c.layer_parts = {"mixer", "ffn", "mixer", "mixer", "both"};
  check_roundtrip(c, "state_roundtrip_parts.sdx");
  // Fewer bytes per token than a model with a mixer in every layer, and a layout of its own.
  const auto fx = load_tiny(c, "state_parts_info.sdx");
  const auto all = load_tiny(TinyConfig{.n_layers = 5}, "state_parts_all.sdx");
  if (!fx || !all) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto s = make_session(*fx->model, 64);
  auto t = make_session(*all->model, 64);
  REQUIRE(s != nullptr && t != nullptr);
  const auto per_token = t->state_info().value().bytes_per_token / 5;
  CHECK(s->state_info().value().bytes_per_token == 4 * per_token);
  CHECK(s->state_info().value().layout_id != t->state_info().value().layout_id);
}

// The matrix kernel reads keys in groups of 8. It has to be used up to the last position, whatever
// the context is: the kernel for the odd cases is several times slower, and rounds differently.
TEST_CASE("session state: a context fills up at full speed") {
  TinyConfig c;
  c.head_dim = 128;
  auto fx = load_tiny(c, "state_full_context.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(61, 96, 5);
  auto tight = make_session(*fx->model, 61);
  auto roomy = make_session(*fx->model, 256);
  REQUIRE(tight && roomy);
  CHECK(tight->max_context() == 61);
  REQUIRE(tight->prefill(prompt).is_ok());
  REQUIRE(roomy->prefill(prompt).is_ok());
  CHECK(std::ranges::equal(tight->pending_logits(), roomy->pending_logits()));
  CHECK(tight->prefill(std::vector<int32_t>{1}).code() == Code::kContextFull);
}

TEST_CASE("session state: the layout id tells models apart, errors change nothing") {
  TinyConfig small;
  auto fx = load_tiny(small, "state_errors.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto s = make_session(*fx->model, 40);
  REQUIRE(s != nullptr);
  const auto info = s->state_info().value();
  CHECK(info.bytes_per_token == fx->model->plan().state_bytes_per_position);
  const auto tokens = token_seq(33, 96, 9);
  REQUIRE(s->prefill(tokens).is_ok());
  std::vector<std::byte> bytes(32 * info.bytes_per_token);
  CHECK(s->export_state(2, 32, bytes).status().code() == Code::kInvalidArgument);  // past the end
  CHECK(s->export_state(0, 31, bytes).status().code() == Code::kInvalidArgument);  // wrong size
  REQUIRE(s->export_state(0, 32, bytes).is_ok());
  const auto more = std::span(tokens).first(32);
  CHECK(s->import_state(more, bytes).code() == Code::kContextFull);
  CHECK(s->n_tokens() == 33);
  CHECK(!s->pending_logits().empty());
  REQUIRE(s->truncate(0).is_ok());
  CHECK(s->import_state(more.first(31), bytes).code() == Code::kInvalidArgument);
  auto bad = std::vector<int32_t>(more.begin(), more.end());
  bad[3] = 96;  // outside of the vocabulary
  CHECK(s->import_state(bad, bytes).code() == Code::kInvalidArgument);
  CHECK(s->n_tokens() == 0);
  CHECK(s->import_state(more, bytes).is_ok());
  s->release_state();
  CHECK(s->export_state(0, 0, {}).status().code() == Code::kMemoryPressure);

  TinyConfig other;
  other.n_kv_heads = 1;
  other.head_dim = 64;  // as many bytes per token, cut into other arrays
  auto fx2 = load_tiny(other, "state_other_layout.sdx");
  REQUIRE(fx2 != nullptr);
  auto s2 = make_session(*fx2->model, 40);
  REQUIRE(s2 != nullptr);
  CHECK(s2->state_info().value().bytes_per_token == info.bytes_per_token);
  CHECK(s2->state_info().value().layout_id != info.layout_id);
}

TEST_CASE("session state: a ring of the window computes what the whole context does") {
  // On every attention kernel: matrix units, few tokens, and the plain one for what is between.
  for (const uint32_t head_dim : {128U, 64U}) {
    const auto c = windowed(head_dim);
    auto fx = load_tiny(c, "state_ring.sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    auto ring = ring_session(*fx->model, 0);
    auto whole = ring_session(*fx->model, kWhole);
    CHECK(ring->state_pool().windows()[0].capacity == 192);
    CHECK(whole->state_pool().windows()[0].capacity == 1000);
    CHECK(ring->state_info().value().window == 45);
    CHECK(ring->state_info().value().layout_id == whole->state_info().value().layout_id);
    const auto tokens = token_seq(700, c.vocab, 5);
    const std::span<const int32_t> all(tokens);
    constexpr size_t kRows[] = {64, 9, 33, 1, 64, 2, 31, 8, 64, 63, 5, 12};
    for (size_t at = 0, i = 0; at < all.size(); ++i) {
      const auto part = all.subspan(at, std::min(kRows[i % std::size(kRows)], all.size() - at));
      CHECK(all_logits(*ring, part) == all_logits(*whole, part));
      at += part.size();
    }
    // Two steps in flight, around the ring once more.
    CHECK(generate(*ring, 250) == generate(*whole, 250));
  }
}

TEST_CASE("session state: going back is possible as far as a ring reaches, else to the start") {
  const auto c = windowed(128);
  auto fx = load_tiny(c, "state_rewind.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(700, c.vocab, 5);
  const std::span<const int32_t> all(tokens);
  auto ring = ring_session(*fx->model, 0);
  auto whole = ring_session(*fx->model, kWhole);
  for (auto* s : {ring.get(), whole.get()}) {
    REQUIRE(s->prefill(all.first(500)).is_ok());
    const auto kept = s->truncate(353);  // reads from 308 on, 500 - 192
    CHECK(kept.is_ok() && kept.value() == 353);
    REQUIRE(s->prefill(all.subspan(400, 20)).is_ok());
  }
  CHECK(std::ranges::equal(ring->pending_logits(), whole->pending_logits()));
  // What counts is the most it ever held, not what it holds now.
  CHECK(whole->truncate(352).value() == 352);
  CHECK(ring->truncate(352).value() == 0);
  CHECK(ring->n_tokens() == 0);
  CHECK(ring->pending_logits().empty());
  for (auto* s : {ring.get(), whole.get()}) {
    REQUIRE(s->truncate(0).is_ok());
    REQUIRE(s->prefill(all.first(100)).is_ok());
    CHECK(s->truncate(1).value() == 1);  // never wrapped around: anywhere
    REQUIRE(s->prefill(all.first(70)).is_ok());
  }
  CHECK(std::ranges::equal(ring->pending_logits(), whole->pending_logits()));
}

TEST_CASE("session state: what a ring has lost is marked, and refused where it is needed") {
  const auto c = windowed(128);
  auto fx = load_tiny(c, "state_ring_export.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(500, c.vocab, 5);
  auto from = ring_session(*fx->model, 0);
  REQUIRE(from->prefill(tokens).is_ok());
  std::vector<std::byte> bytes(32 * from->state_info().value().bytes_per_token);
  CHECK(!from->export_state(288, 32, bytes).value());  // positions from 308 on are left
  CHECK(from->export_state(320, 32, bytes).value());

  for (const uint32_t rewind : {0U, kWhole}) {
    auto to = ring_session(*fx->model, rewind);
    move_state(*from, *to, 352, 32);
    CHECK(to->n_tokens() == 352);  // needs 307 to 351
    const std::vector<int32_t> more(10, 7);
    CHECK(to->prefill(more).code() == Code::kInvalidArgument);
    CHECK(to->decode({}, {}).status().code() == Code::kInvalidArgument);
    CHECK(to->truncate(352).value() == 0);

    move_state(*from, *to, 480, 32);
    auto same = ring_session(*fx->model, kWhole);
    REQUIRE(same->prefill(std::span(tokens).first(480)).is_ok());
    REQUIRE(to->prefill(more).is_ok());
    REQUIRE(same->prefill(more).is_ok());
    CHECK(sydrix::test::max_abs_diff(to->pending_logits(), same->pending_logits()) < 5e-3F);
    CHECK(to->truncate(100).value() == 0);
  }
}
