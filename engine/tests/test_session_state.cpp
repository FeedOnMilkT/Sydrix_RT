// ADR-009 step 1 on synthetic models: state exported from one session and imported into another
// continues exactly like the session that was never interrupted.
#include <algorithm>
#include <cstddef>
#include <vector>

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
  const auto info = from.state_info();
  for (size_t at = 0; at < n; at += segment) {
    const size_t count = std::min(segment, n - at);
    std::vector<std::byte> bytes(count * info.bytes_per_token);
    REQUIRE(from.export_state(at, count, bytes).is_ok());
    REQUIRE(to.import_state(from.tokens().subspan(at, count), bytes).is_ok());
  }
}

}  // namespace

TEST_CASE("session state: export and import continue token for token") {
  TinyConfig c;
  auto fx = load_tiny(c, "state_roundtrip.sdx");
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
  const auto info = s->state_info();
  CHECK(info.bytes_per_token == fx->model->plan().state_bytes_per_position);
  const auto tokens = token_seq(33, 96, 9);
  REQUIRE(s->prefill(tokens).is_ok());
  std::vector<std::byte> bytes(32 * info.bytes_per_token);
  CHECK(s->export_state(2, 32, bytes).code() == Code::kInvalidArgument);  // past the end
  CHECK(s->export_state(0, 31, bytes).code() == Code::kInvalidArgument);  // wrong size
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
  CHECK(s->export_state(0, 0, {}).code() == Code::kMemoryPressure);

  TinyConfig other;
  other.n_kv_heads = 1;
  other.head_dim = 64;  // as many bytes per token, cut into other arrays
  auto fx2 = load_tiny(other, "state_other_layout.sdx");
  REQUIRE(fx2 != nullptr);
  auto s2 = make_session(*fx2->model, 40);
  REQUIRE(s2 != nullptr);
  CHECK(s2->state_info().bytes_per_token == info.bytes_per_token);
  CHECK(s2->state_info().layout_id != info.layout_id);
}
