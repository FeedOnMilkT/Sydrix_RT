// Recurrent state (ADR-018): the slots it is kept in, and sessions that go back to one of them.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <set>
#include <span>
#include <vector>

#include "runtime/carry_book.hpp"
#include "runtime/state_layout.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::format::SdxDtype;
using sydrix::runtime::CarryBook;
using sydrix::runtime::GenerateOptions;
using sydrix::runtime::GenerateResult;
using sydrix::runtime::Session;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

TinyConfig hybrid() {
  TinyConfig c;
  c.mixers = {"kda", "gated_mla"};
  c.context_length = 1024;
  c.seed = 50;
  return c;
}

// Layers of a mixer only and of an FFN only: the recurrent state of the mixers has to be found in
// the right layer's slots, which a layer without state does not have.
TinyConfig hybrid_parts() {
  TinyConfig c = hybrid();
  c.n_layers = 5;
  c.mixers = {"kda", "gated_mla", "gqa"};
  c.layer_parts = {"mixer", "ffn", "mixer", "mixer", "both"};
  c.seed = 52;
  return c;
}

// The recurrent mixers that are not KDA, each beside attention as in the models that have them.
TinyConfig hybrid_of(const char* mixer, uint64_t seed) {
  TinyConfig c = hybrid();
  c.mixers = {mixer, "gqa"};
  c.n_layers = 4;
  c.seed = seed;
  return c;
}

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

}  // namespace

TEST_CASE("carry: a pass never writes the slot that it reads") {
  CarryBook book(3);
  size_t at = 0;
  for (const size_t n : {100U, 1U, 1U, 7U, 1U, 1U, 1U}) {
    const auto slots = book.advance(at, at + n);
    CHECK(at == 0 || slots.in != slots.out);
    CHECK(slots.in < 3 && slots.out < 3);
    at += n;
    CHECK(book.held(at) == at);
    CHECK(book.slot_of(at) == slots.out);
  }
  // Two passes in flight, the second of which is thrown away.
  const auto kept = book.advance(at, at + 1);
  const auto lost = book.advance(at + 1, at + 2);
  CHECK(lost.in == kept.out);
  book.drop_after(at + 1);
  CHECK(book.held(at + 5) == at + 1);
  CHECK(book.slot_of(at + 1) == kept.out);
}

TEST_CASE("carry: a pass can spare one more state, if there are slots enough") {
  for (const uint32_t slots : {2U, 3U, 4U, 8U}) {
    CarryBook book(slots);
    book.advance(0, 100);
    book.mark(100);
    size_t at = 100;
    for (int i = 0; i < 50; ++i, ++at) {
      book.advance(at, at + 1, at == 100 ? at : at - 1);
      CHECK(book.held(at + 1) == at + 1);
      CHECK(book.held(at) == at);
      CHECK((slots == 2 || at == 100 || book.held(at - 1) == at - 1));
    }
    CHECK((book.held(100) == 100) == (slots > 3));  // the place to go back to needs a slot too
  }
}

TEST_CASE("carry: no slots hold everything, and the state after no token always is held") {
  CarryBook none(0);
  CHECK(none.held(12345) == 12345);
  none.advance(0, 7);
  none.drop_after(3);
  CHECK(none.held(9) == 9);
  CarryBook book(CarryBook::kMinSlots);
  CHECK(book.held(50) == 0);
  book.advance(0, 60);
  CHECK(book.held(50) == 0);
  book.drop_after(0);
  CHECK(book.held(60) == 0);
}

// A conversation as the chat templates make it: the next prompt shares everything up to the end of
// the last one, then the reply is rendered anew.
TEST_CASE("carry: the ends of the last prompts are still held after long replies") {
  CarryBook book(8);
  size_t at = 0;
  size_t last_prompt = 0;
  for (int turn = 0; turn < 6; ++turn) {
    for (int chunk = 0; chunk < 3; ++chunk) {  // the prompt
      book.advance(at, at + 256);
      at += 256;
    }
    book.mark(at);
    const size_t prompt_end = at;
    for (int t = 0; t < 700; ++t) {  // the reply
      book.advance(at, at + 1);
      ++at;
    }
    CHECK(book.held(prompt_end) == prompt_end);
    CHECK(turn == 0 || book.held(last_prompt) == last_prompt);
    // Going back by a few tokens is cheap as well.
    CHECK(at - book.held(at - 1) <= 64);
    last_prompt = prompt_end;
    at = book.held(prompt_end + 20);
    CHECK(at == prompt_end);
    book.drop_after(at);
  }
}

// The template writes the start of a reply anew, a few tokens before the end of the prompt. A front
// end that prefills up to there first (c-abi.md §4.3) finds that place again after a whole turn of
// tool calls; the end of the prompt, which is of no use then, does not take a slot from it. (The
// ends of the later prompts do in the end: with 4 slots, after some 15 calls.)
TEST_CASE("carry: a prompt in two parts can go back to where they meet") {
  for (const size_t chunk : {256U, 2048U}) {
    CarryBook book(sydrix::runtime::kDefaultCarrySlots);
    size_t at = 0;
    const auto prefill = [&](size_t to) {
      while (at < to) {
        const size_t n = std::min(chunk, to - at);
        book.advance(at, at + n);
        at += n;
      }
      book.mark(at);
    };
    prefill(1519);
    prefill(1526);
    for (int turn = 0; turn < 10; ++turn) {
      for (int t = 0; t < 60; ++t, ++at) {
        book.advance(at, at + 1);
      }
      prefill(at + 200);
    }
    CHECK(book.held(1522) == 1519);
  }
}

static void check_goes_back(const TinyConfig& c, const std::string& file_name) {
  auto fx = load_tiny(c, file_name);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(150, 96, 5);
  const auto next = token_seq(40, 96, 6);
  auto a = make_session(*fx->model, 512);
  auto b = make_session(*fx->model, 512);
  REQUIRE(a && b);
  REQUIRE(a->prefill(prompt).is_ok());
  REQUIRE(b->prefill(prompt).is_ok());
  const auto reply = generate(*a, 90);
  CHECK(reply.size() == 90);

  // To the end of the prompt, a marked place, and on with other tokens.
  const auto kept = a->truncate(prompt.size() + 3);
  REQUIRE(kept.is_ok());
  CHECK(kept.value() == prompt.size());
  CHECK(a->n_tokens() == prompt.size());
  REQUIRE(a->prefill(next).is_ok());
  REQUIRE(b->prefill(next).is_ok());
  CHECK(std::ranges::equal(a->pending_logits(), b->pending_logits()));
  const auto more = generate(*a, 30);
  CHECK(more == generate(*b, 30));

  // Generation right after going back has to compute the logits again.
  const auto back = a->truncate(prompt.size() + next.size());
  REQUIRE(back.is_ok());
  CHECK(back.value() == prompt.size() + next.size());
  CHECK(generate(*a, 30) == more);
  REQUIRE(a->truncate(0).is_ok());
  REQUIRE(a->prefill(prompt).is_ok());
  CHECK(generate(*a, 90) == reply);
}

TEST_CASE("carry: a session goes back and continues like one that never went on") {
  check_goes_back(hybrid(), "carry_back.sdx");
  check_goes_back(hybrid_parts(), "carry_back_parts.sdx");
  check_goes_back(hybrid_of("gated_delta_net", 54), "carry_back_delta.sdx");
  check_goes_back(hybrid_of("mamba2", 56), "carry_back_mamba.sdx");
}

// A prompt given up after some passes, then sent again: as if nobody had left.
static void check_goes_on_after_giving_up(const TinyConfig& c, const std::string& file_name) {
  auto fx = load_tiny(c, file_name);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(300, 96, 5);
  auto a = make_session(*fx->model, 1024, 64);
  auto b = make_session(*fx->model, 1024, 64);
  REQUIRE(a && b);
  int passes_left = 2;
  const sydrix::runtime::GoOn two_passes{
      [](void* left) { return (*static_cast<int*>(left))-- > 0; }, &passes_left};
  REQUIRE(a->prefill(prompt, two_passes).is_ok());
  const size_t done = a->n_tokens();
  CHECK(done == 128);
  CHECK(a->pending_logits().empty());

  // The session is good as it is, too: it computes the logits of its last token again.
  REQUIRE(b->prefill(std::span(prompt).first(done)).is_ok());
  CHECK(generate(*a, 20) == generate(*b, 20));

  const auto kept = a->truncate(done);
  REQUIRE(kept.is_ok());
  REQUIRE(a->prefill(std::span(prompt).subspan(kept.value())).is_ok());
  REQUIRE(b->truncate(0).is_ok());
  REQUIRE(b->prefill(prompt).is_ok());
  CHECK(generate(*a, 40) == generate(*b, 40));

  // Nobody there from the start: nothing changes, not even the logits that are pending.
  const size_t before = a->n_tokens();
  const std::vector<float> logits(a->pending_logits().begin(), a->pending_logits().end());
  passes_left = 0;
  REQUIRE(a->prefill(prompt, two_passes).is_ok());
  CHECK(a->n_tokens() == before);
  CHECK(!logits.empty() && std::ranges::equal(a->pending_logits(), logits));
}

TEST_CASE("carry: a prompt that was given up goes on where it stopped") {
  TinyConfig attention;
  attention.context_length = 1024;
  check_goes_on_after_giving_up(attention, "give_up_attention.sdx");
  check_goes_on_after_giving_up(hybrid(), "give_up_hybrid.sdx");
  check_goes_on_after_giving_up(hybrid_of("gated_delta_net", 54), "give_up_delta.sdx");
  check_goes_on_after_giving_up(hybrid_of("mamba2", 56), "give_up_mamba.sdx");
}

// Copies what `to` needs to go on after the first `n` tokens of `from`, the recurrent state in
// pieces of `piece` bytes.
static void move_carry(const Session& from, Session& to, size_t n, size_t piece) {
  const uint64_t all = from.state_info().carry_bytes;
  for (uint64_t at = 0; at < all; at += piece) {
    std::vector<std::byte> bytes(std::min<uint64_t>(piece, all - at));
    REQUIRE(from.export_carry(n, at, bytes).is_ok());
    REQUIRE(to.import_carry(at, bytes).is_ok());
  }
}

static void move_tokens(const Session& from, Session& to, size_t n) {
  std::vector<std::byte> bytes(n * from.state_info().bytes_per_token);
  const auto whole = from.export_state(0, n, bytes);
  REQUIRE(whole.is_ok());
  REQUIRE(to.import_state(from.tokens().first(n), bytes, whole.value()).is_ok());
}

static void check_moves(const TinyConfig& c, const std::string& file_name) {
  auto fx = load_tiny(c, file_name);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(150, 96, 5);
  const auto next = token_seq(40, 96, 6);
  auto a = make_session(*fx->model, 512);
  auto b = make_session(*fx->model, 512);
  auto never_moved = make_session(*fx->model, 512);
  REQUIRE(a && b && never_moved);
  REQUIRE(a->prefill(prompt).is_ok());
  REQUIRE(never_moved->prefill(prompt).is_ok());
  const auto first_reply = generate(*a, 30);
  CHECK(first_reply.size() == 30);
  const auto info = a->state_info();
  CHECK(info.carry_bytes == fx->model->plan().carry_bytes);
  CHECK(info.carry_bytes > 0);

  // The end of the prompt is still there though the session went on, and asking changes nothing.
  CHECK(a->kept(prompt.size()) == prompt.size());
  const size_t earlier = a->kept(prompt.size() - 1);  // the end of a pass, or the start
  CHECK(earlier < prompt.size() - 1);
  CHECK(a->n_tokens() == prompt.size() + 30);
  std::vector<std::byte> some(100);
  CHECK(!a->export_carry(prompt.size() - 1, 0, some).is_ok());
  CHECK(!a->export_carry(prompt.size(), info.carry_bytes - 99, some).is_ok());

  move_tokens(*a, *b, prompt.size());
  // The recurrent state is missing; it begins at 0, has no gaps, and counts once all of it is there.
  CHECK(!b->prefill(next).is_ok());
  CHECK(!b->import_carry(100, some).is_ok());
  REQUIRE(b->import_carry(0, some).is_ok());
  CHECK(!b->import_carry(200, some).is_ok());
  CHECK(!b->prefill(next).is_ok());
  CHECK(b->kept(prompt.size()) == 0);
  move_carry(*a, *b, prompt.size(), 1000);
  CHECK(b->kept(prompt.size()) == prompt.size());

  // What comes out again is what went in.
  std::vector<std::byte> sent(info.carry_bytes);
  std::vector<std::byte> held(info.carry_bytes);
  REQUIRE(a->export_carry(prompt.size(), 0, sent).is_ok());
  REQUIRE(b->export_carry(prompt.size(), 0, held).is_ok());
  CHECK(sent == held);

  REQUIRE(b->prefill(next).is_ok());
  REQUIRE(never_moved->prefill(next).is_ok());
  CHECK(std::ranges::equal(b->pending_logits(), never_moved->pending_logits()));
  const auto reply = generate(*never_moved, 60);
  CHECK(generate(*b, 60) == reply);
  // The place it was brought to is one to go back to, like the end of a prompt.
  const auto back = b->truncate(prompt.size());
  REQUIRE(back.is_ok());
  CHECK(back.value() == prompt.size());
  REQUIRE(b->prefill(next).is_ok());
  CHECK(generate(*b, 60) == reply);

  // Without another token the engine has to start over, with the same result.
  REQUIRE(b->truncate(0).is_ok());
  move_tokens(*a, *b, prompt.size());
  move_carry(*a, *b, prompt.size(), info.carry_bytes);
  CHECK(generate(*b, 30) == first_reply);
  const auto gone_back = a->truncate(prompt.size() - 1);
  REQUIRE(gone_back.is_ok());
  CHECK(gone_back.value() == earlier);
}

TEST_CASE("carry: a session with recurrent state goes on in another one") {
  check_moves(hybrid(), "carry_move.sdx");
  check_moves(hybrid_parts(), "carry_move_parts.sdx");
  check_moves(hybrid_of("gated_delta_net", 54), "carry_move_delta.sdx");
  check_moves(hybrid_of("mamba2", 56), "carry_move_mamba.sdx");
}

TEST_CASE("carry: different mixers share scratch as large as the needier one needs") {
  TinyConfig c = hybrid();
  auto both = load_tiny(c, "scratch_both");
  c.mixers = {"kda"};
  auto kda = load_tiny(c, "scratch_kda");
  c.mixers = {"gated_mla"};
  auto mla = load_tiny(c, "scratch_mla");
  if (!both || !kda || !mla) {
    SKIP("GPU runtime / metallib unavailable");
  }
  for (const uint32_t rows : {1U, 64U, 1024U}) {  // the one needs more per token, the other at all
    CHECK(both->model->plan().scratch_bytes(rows) ==
          std::max(kda->model->plan().scratch_bytes(rows), mla->model->plan().scratch_bytes(rows)));
  }
}

static void check_early_end(const TinyConfig& c, const std::string& file_name) {
  auto fx = load_tiny(c, file_name);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(33, 96, 8);
  auto whole = make_session(*fx->model, 256);
  REQUIRE(whole != nullptr);
  REQUIRE(whole->prefill(prompt).is_ok());
  const auto want = generate(*whole, 60);
  // The pipelined steps after the last token are thrown away; what follows must not see them.
  for (const uint32_t piece : {1U, 2U, 3U, 7U}) {
    auto s = make_session(*fx->model, 256);
    REQUIRE(s != nullptr);
    REQUIRE(s->prefill(prompt).is_ok());
    std::vector<int32_t> got;
    GenerateResult result;
    while (got.size() < want.size()) {
      uint32_t left = piece;
      REQUIRE(s->generate(
                   {.max_tokens = 60},
                   [&](int32_t t) {
                     got.push_back(t);
                     return --left != 0 && got.size() < want.size();
                   },
                   result)
                  .is_ok());
    }
    CHECK(got == want);
  }
}

TEST_CASE("carry: replies that end early leave the state of their last token") {
  check_early_end(hybrid(), "carry_stop.sdx");
  check_early_end(hybrid_parts(), "carry_stop_parts.sdx");
  check_early_end(hybrid_of("gated_delta_net", 54), "carry_stop_delta.sdx");
  check_early_end(hybrid_of("mamba2", 56), "carry_stop_mamba.sdx");
}
