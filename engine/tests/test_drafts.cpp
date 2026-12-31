// Drafts (ADR-025): where the guesses come from, and that generate() with them leaves a session as
// if it had run one token after another, however many of them were right and wherever it ended.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/clock.hpp"
#include "reference/ref_forward.hpp"
#include "runtime/carry_book.hpp"
#include "runtime/drafts.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "support/tiny_configs.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::runtime::CarryBook;
using sydrix::runtime::Draft;
using sydrix::runtime::DraftIndex;
using sydrix::runtime::DraftPolicy;
using sydrix::runtime::FinishReason;
using sydrix::runtime::GenerateOptions;
using sydrix::runtime::GenerateResult;
using sydrix::runtime::Model;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::runtime::Verdict;
using sydrix::sampling::SamplingParams;
using sydrix::test::argmax;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::max_abs_diff;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

std::unique_ptr<Session> drafting(Model& model, uint32_t max_context) {
  SessionOptions o;
  o.max_context = max_context;
  o.max_chunk = 64;
  o.drafts = true;
  o.exact_first_tokens = 0;
  auto s = Session::create(model, o);
  CHECK(s.is_ok());
  return s.is_ok() ? std::move(s.value()) : nullptr;
}

// The models that differ in what it takes to go back: only caches, recurrent state of both kinds
// that can be replayed, layers without any state, and a cache that is a ring. The last one has a
// draft head as well, which guesses wherever the source of a test does not.
std::vector<std::pair<std::string, TinyConfig>> models() {
  TinyConfig attention;
  attention.context_length = 1024;
  TinyConfig gated = attention;
  gated.mixers = {"gated_delta_net", "gqa"};
  gated.n_layers = 4;
  gated.seed = 54;
  TinyConfig kda = attention;
  kda.mixers = {"kda", "gated_mla"};
  kda.seed = 50;
  TinyConfig parts = kda;
  parts.n_layers = 5;
  parts.mixers = {"gated_delta_net", "gated_mla", "gqa"};
  parts.layer_parts = {"mixer", "ffn", "mixer", "mixer", "both"};
  parts.seed = 52;
  TinyConfig ring = sydrix::test::wide_tiny();
  ring.n_layers = 3;
  ring.window = 16;
  ring.context_length = 4096;
  TinyConfig head = gated;
  head.mtp = true;
  head.mtp_mostly_right = true;
  head.seed = 55;
  return {{"attention", attention}, {"gated", gated}, {"kda", kda},
          {"parts", parts},         {"ring", ring},   {"head", head}};
}

std::vector<float> logits_of(const Session& s) {
  return {s.pending_logits().begin(), s.pending_logits().end()};
}

// The recurrent state after all tokens of the session.
std::vector<float> carry_of(const Session& s) {
  std::vector<float> out(s.state_info().carry_bytes / sizeof(float));
  if (!out.empty()) {
    CHECK(s.export_carry(s.n_tokens(), 0, std::as_writable_bytes(std::span(out))).is_ok());
  }
  return out;
}

std::vector<int32_t> decode_n(Session& s, const SamplingParams& p, size_t n) {
  std::vector<int32_t> out;
  for (size_t i = 0; i < n; ++i) {
    const auto t = s.decode(p, {});
    CHECK(t.is_ok());
    if (!t.is_ok()) {
      break;
    }
    out.push_back(t.value());
  }
  return out;
}

// Whether two texts are the same up to a place where the draw hangs on less than what passes of
// different sizes round differently: there the token that `got` has instead of that of `want` is
// next to it in the order of the candidates, and swaps places with it. `logits`: those that every
// token of `want` was drawn from. Tells where, and in how many texts, on stderr.
bool same_but_for_ties(const std::string& what, std::span<const int32_t> got,
                       std::span<const int32_t> want, const std::vector<std::vector<float>>& logits,
                       int& ties) {
  constexpr float kRounding = 2e-3F;
  if (std::ranges::equal(got, want)) {
    return true;
  }
  const auto at = static_cast<size_t>(std::ranges::mismatch(got, want).in1 - got.begin());
  if (got.size() != want.size() || at >= got.size()) {
    return false;
  }
  const float apart = std::abs(logits[at][static_cast<size_t>(got[at])] -
                               logits[at][static_cast<size_t>(want[at])]);
  std::fprintf(stderr, "  %s: token %zu is %d and not %d, whose logits are %.1e apart\n",
               what.c_str(), at, got[at], want[at], static_cast<double>(apart));
  ++ties;
  return apart < kRounding;
}

struct Guess {
  uint32_t count;
  uint32_t right;
};
// In an order in which one that is as right as it says leads to all of them, also to none, where
// the draft head guesses if there is one.
constexpr std::array<Guess, 7> kGuesses = {
    {{2, 2}, {0, 0}, {2, 0}, {1, 1}, {2, 1}, {1, 0}, {0, 0}}};

// Guesses `count` tokens of which `right` are, for a session that will write `text` after `prompt`
// tokens: at every place the next of `guesses`, starting with number `first`.
Session::DraftSource oracle(const std::vector<int32_t>& text, size_t prompt, uint32_t vocab,
                            std::vector<Guess> guesses, size_t first = 0) {
  return [&text, prompt, vocab, guesses = std::move(guesses), first](
             std::span<const int32_t> history, std::span<int32_t> out) -> uint32_t {
    const size_t at = history.size() - prompt;
    const Guess g = guesses[(at + first) % guesses.size()];
    uint32_t n = 0;
    for (; n < std::min<size_t>(g.count, out.size()) && at + n < text.size(); ++n) {
      out[n] = n < g.right ? text[at + n] : static_cast<int32_t>((text[at + n] + 1) % vocab);
    }
    return n;
  };
}

SamplingParams hot() {
  SamplingParams p;
  p.temperature = 0.9F;
  p.top_k = 40;
  p.seed = 11;
  return p;
}

}  // namespace

TEST_CASE("drafts: the index finds the latest place with the same last tokens") {
  std::vector<uint32_t> table(DraftIndex::kBytes / sizeof(uint32_t), 0xFFFFFFFFU);
  DraftIndex index{std::span(table)};
  std::vector<int32_t> h = {1, 2, 3, 4, 5, 9, 1, 2, 3};
  auto d = index.find(h, 2);
  CHECK(d.match == 3);
  CHECK(d.count == 2);
  CHECK(d.tokens[0] == 4 && d.tokens[1] == 5);
  CHECK(index.find(h, 1).count == 1);
  CHECK(index.find(h, 0).count == 0);
  h.insert(h.end(), {7, 8, 1, 2, 3});
  d = index.find(h, 2);
  CHECK(d.match == 3 && d.tokens[0] == 7 && d.tokens[1] == 8);  // the later one
  h.insert(h.end(), {7, 8, 1});
  d = index.find(h, 2);
  CHECK(d.match == 6 && d.tokens[0] == 2 && d.tokens[1] == 3);

  // Back to where only the first place counts, and on with other tokens.
  h.resize(9);
  index.drop_after(h.size());
  d = index.find(h, 2);
  CHECK(d.match == 3 && d.tokens[0] == 4);
  h = {1, 2, 3, 4};
  index.drop_after(0);
  CHECK(index.find(h, 2).match == 0);

  // A period shorter than the guess goes on with it.
  h = {5, 6, 6, 6, 6};
  index.drop_after(0);
  d = index.find(h, 2);
  CHECK(d.match == 3 && d.count == 2 && d.tokens[0] == 6 && d.tokens[1] == 6);
  for (const size_t n : {0U, 1U, 2U, 3U}) {
    index.drop_after(0);
    CHECK(index.find(std::span(h).first(n), 2).count == 0);
  }
}

// But for the few places that a later one with the same hash has replaced.
TEST_CASE("drafts: the index agrees with a search through the whole history") {
  std::vector<uint32_t> table(DraftIndex::kBytes / sizeof(uint32_t));
  DraftIndex index{std::span(table)};
  std::map<std::array<int32_t, 3>, size_t> want;
  std::vector<int32_t> h;
  uint32_t x = 1;
  size_t found = 0;
  size_t missed = 0;
  for (size_t n = 0; n < 20000; ++n) {
    x = x * 1664525U + 1013904223U;
    h.push_back(static_cast<int32_t>((x >> 16) % 12));
    if (h.size() < 4) {
      continue;
    }
    want[{h[n - 3], h[n - 2], h[n - 1]}] = n;
    if (n % 3 != 0) {  // the index catches up over several tokens as well
      continue;
    }
    const auto it = want.find({h[n - 2], h[n - 1], h[n]});
    const Draft d = index.find(h, 1);
    if (d.count == 1) {
      REQUIRE(it != want.end());
      CHECK(d.tokens[0] == h[it->second]);
      ++found;
    } else {
      missed += it != want.end() ? 1 : 0;
    }
  }
  CHECK(found > 6000);
  CHECK(missed < found / 100);
}

TEST_CASE("drafts: a guess is as long as it pays, and tried again after a while") {
  DraftPolicy policy;
  const DraftPolicy::PassSeconds unknown{};
  const DraftPolicy::PassSeconds cheap = {1.0, 1.2, 1.4};
  const DraftPolicy::PassSeconds steep = {1.0, 1.2, 2.4};    // the third row is dear
  const DraftPolicy::PassSeconds no_gain = {1.0, 2.0, 3.0};  // each row costs as much as a pass
  const auto length = [&](uint32_t match, uint32_t count, const DraftPolicy::PassSeconds& seconds) {
    const Draft draft = policy.choose({.count = count, .match = match}, 2, seconds, nullptr);
    CHECK(!draft.head);
    return draft.count;
  };
  CHECK(length(3, 2, unknown) == 2);
  CHECK(length(3, 2, cheap) == 2);
  CHECK(length(20, 1, cheap) == 1);
  CHECK(length(20, 0, cheap) == 0);
  CHECK(length(20, 2, steep) == 1);
  CHECK(length(20, 2, no_gain) == 0);
  // Text that only looks as if it repeated itself.
  int wrong = 0;
  for (; wrong < 200 && length(3, 2, cheap) != 0; ++wrong) {
    policy.learn({.count = 2, .match = 3}, 0);
  }
  CHECK(wrong > 5 && wrong < 100);
  CHECK(length(20, 2, cheap) == 2);  // says nothing about long matches
  int passed_up = 1;                 // the last one above
  while (passed_up < 1000 && length(3, 2, cheap) == 0) {
    ++passed_up;
  }
  CHECK(passed_up < 200);
  // A first token that is always right and a second that never is.
  for (int i = 0; i < 100; ++i) {
    policy.learn({.count = 2, .match = 3}, 1);
  }
  CHECK(length(3, 2, cheap) == 1);
}

TEST_CASE("drafts: the draft head guesses where that pays more than the context") {
  DraftPolicy policy;
  const DraftPolicy::PassSeconds plain = {1.0, 1.2, 1.4};
  const DraftPolicy::PassSeconds with_head = {0.0, 1.25, 1.5};
  const DraftPolicy::PassSeconds dear = {0.0, 2.0, 3.0};
  const Draft none;
  const Draft few{.count = 2, .match = 3};
  const Draft many{.count = 2, .match = 20};
  CHECK(policy.choose(none, 2, plain, nullptr).count == 0);
  const Draft draft = policy.choose(none, 2, plain, &with_head);
  CHECK(draft.head && draft.count == 2);
  CHECK(policy.choose(none, 1, plain, &with_head).count == 1);
  CHECK(policy.choose(none, 0, plain, &with_head).count == 0);
  CHECK(policy.choose(none, 2, plain, &dear).count == 0);
  CHECK(policy.choose(few, 2, plain, &with_head).head);
  CHECK(!policy.choose(many, 2, plain, &with_head).head);
  CHECK(!policy.choose(few, 2, plain, &dear).head);
  // A head that is never right, and then tried again.
  int wrong = 0;
  for (; wrong < 200 && policy.choose(none, 2, plain, &with_head).count != 0; ++wrong) {
    policy.learn({.count = 2, .head = true}, 0);
  }
  CHECK(wrong > 5 && wrong < 100);
  CHECK(!policy.choose(few, 2, plain, &with_head).head);
  int passed_up = 1;  // the last one above
  while (passed_up < 1000 && policy.choose(none, 2, plain, &with_head).count == 0) {
    ++passed_up;
  }
  CHECK(passed_up < 200);
}

TEST_CASE("drafts: the slot of a pass that was partly right is that of its right tokens") {
  CarryBook book(4);
  book.advance(0, 100);
  book.mark(100);
  size_t at = 100;
  for (int i = 0; i < 40; ++i) {
    const auto slots = book.advance(at, at + 3);
    CHECK(slots.in != slots.out);
    book.shorten(at + 3, at + 1);
    CHECK(book.held(at + 5) == at + 1);
    CHECK(book.slot_of(at + 1) == slots.out);
    CHECK(book.held(at) == at);  // what it is computed from
    at += 1;
  }
  CHECK(book.held(100) == 100);
  CarryBook none(0);
  none.shorten(5, 3);
  CHECK(none.held(4) == 4);
}

TEST_CASE("drafts: only a model that can go back takes them, and only then memory") {
  const auto held = [](Session& s, Model& model) {
    (void)s;
    return model.runtime().memory().usage().of(sydrix::resource::MemCategory::kActivations);
  };
  TinyConfig c;
  c.mixers = {"mamba2", "gqa"};  // no replay
  c.context_length = 1024;
  auto fx = load_tiny(c, "drafts_mamba.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  CHECK(fx->model->plan().draft_rows == 1);
  uint64_t without = 0;
  {
    auto s = make_session(*fx->model, 256, 64);
    without = held(*s, *fx->model);
  }
  auto s = drafting(*fx->model, 256);
  CHECK(held(*s, *fx->model) == without);
  CHECK(s->prefill(token_seq(20, c.vocab, 3)).is_ok());
  CHECK(decode_n(*s, {}, 3).size() == 3);
  s.reset();

  c.mixers = {"gated_delta_net", "gqa"};
  fx = load_tiny(c, "drafts_gated.sdx");
  REQUIRE(fx != nullptr);
  const auto& plan = fx->model->plan();
  CHECK(plan.draft_rows == 3);
  CHECK(plan.kept_bytes_per_token > 0);
  s = make_session(*fx->model, 256, 64);
  const uint64_t off = held(*s, *fx->model);
  CHECK(s->state_pool().gpu_state().draft_rows == 1);
  CHECK(s->state_pool().gpu_state().kept == nullptr);
  s.reset();
  s = drafting(*fx->model, 256);
  CHECK(held(*s, *fx->model) - off ==
        DraftIndex::kBytes + 3 * plan.kept_bytes_per_token + plan.arch.vocab_size * sizeof(float));

  s.reset();
  c.mtp = true;
  fx = load_tiny(c, "drafts_head_memory.sdx");
  REQUIRE(fx != nullptr);
  REQUIRE(fx->model->plan().draft_head);
  s = make_session(*fx->model, 256, 64);
  CHECK(s->state_pool().gpu_state().draft_head.tokens == nullptr);
  CHECK(held(*s, *fx->model) == off);
  s.reset();
  s = drafting(*fx->model, 256);
  CHECK(s->state_pool().gpu_state().draft_head.tokens != nullptr);
  // Without the option the block stays in the file.
  auto without_head =
      Model::load(*fx->runtime, sydrix::test::test_tmp_dir() / "drafts_head_memory.sdx", {});
  REQUIRE(without_head.is_ok());
  CHECK(!without_head.value()->plan().draft_head);
  CHECK(without_head.value()->plan().weights_end < fx->model->plan().weights_end);
}

// What passes with guesses from both sides leave for the head, by the plain way to do it: which
// rows it is run for, and what it guesses from them and all those before.
TEST_CASE("drafts: the head guesses what the CPU reference does") {
  TinyConfig random = models()[1].second;
  random.mtp = true;
  random.output_gate = true;
  for (const auto& [name, c] : {std::pair{std::string("random"), random}, models().back()}) {
    auto fx = load_tiny(c, "drafts_reference_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto& plan = fx->model->plan();
    REQUIRE(plan.draft_head);
    const uint32_t H = plan.arch.hidden;
    const auto prompt = token_seq(23, c.vocab, 5);
    constexpr uint32_t kTokens = 60;
    auto ref = make_session(*fx->model, 512, 64);
    REQUIRE(ref->prefill(prompt).is_ok());
    const auto text = decode_n(*ref, hot(), kTokens);
    std::vector<int32_t> all = prompt;
    all.insert(all.end(), text.begin(), text.end());
    const auto trunk =
        sydrix::test::ref_forward(plan, fx->file.data(), all, true).taps.at("output_norm");

    // Behind passes of which three, two or one of the rows are right.
    const std::vector<Guess> guesses = {{2, 2}, {2, 1}, {1, 1}, {0, 0}, {0, 0}};
    for (size_t first = 0; first < guesses.size(); ++first) {
      auto s = drafting(*fx->model, 512);
      REQUIRE(s->prefill(prompt).is_ok());
      s->set_draft_source(oracle(text, prompt.size(), c.vocab, guesses, first));
      // What the pass ran that a token was drawn in.
      std::vector<std::array<int32_t, 3>> ran;
      std::vector<int32_t> got;
      const auto* tokens =
          static_cast<const int32_t*>(s->state_pool().gpu_state().tokens->contents());
      GenerateResult result;
      REQUIRE(s->generate(
                   {.sampling = hot(), .max_tokens = kTokens},
                   [&](int32_t t) {
                     got.push_back(t);
                     ran.push_back({tokens[0], tokens[1], tokens[2]});
                     return true;
                   },
                   result)
                  .is_ok());
      CHECK(got == text);

      const auto guess_of = [&](size_t at) { return guesses[(at + first) % guesses.size()]; };
      std::vector<float> hidden;  // of all rows that the head was run for
      std::vector<int32_t> next;
      uint32_t rows = 0;  // of the last pass, that were right
      uint32_t compared = 0;
      uint32_t most_rows = 0;
      for (size_t at = 0; at + 4 < kTokens;) {  // text[at] is the next token to run
        const Guess g = at == 0 && guess_of(0).count == 0 ? Guess{} : guess_of(at + 1);
        uint32_t right = g.right;
        if (g.count == 0 && rows != 0) {
          const size_t from = at - rows;
          const auto x = trunk.begin() + static_cast<ptrdiff_t>((prompt.size() + from) * H);
          hidden.insert(hidden.end(), x, x + static_cast<ptrdiff_t>(rows * H));
          next.insert(next.end(), text.begin() + static_cast<ptrdiff_t>(from) + 1,
                      text.begin() + static_cast<ptrdiff_t>(at) + 1);
          auto h = hidden;
          auto n = next;
          most_rows = std::max(most_rows, rows);
          bool all_right = true;
          for (size_t i = 1; i <= 2; ++i) {
            const auto out = sydrix::test::ref_draft_head(plan, fx->file.data(), h, n);
            const auto logits = std::span(out.logits).last(plan.draft_head->vocab);
            const int32_t got_here = ran[at + 1][i];
            const auto best = static_cast<size_t>(argmax(logits));
            const float behind = logits[best] - logits[static_cast<size_t>(got_here)];
            if (behind != 0.0F) {
              std::fprintf(stderr, "  %s, %zu: guess %zu of token %zu is %.1e behind the best\n",
                           name.c_str(), first, i, at, static_cast<double>(behind));
            }
            CHECK(ran[at + 1][0] == text[at]);
            CHECK(behind < 2e-3F * logits[best]);  // rounding, between two that are nearly tied
            ++compared;
            h.insert(h.end(), out.hidden.end() - H, out.hidden.end());
            n.push_back(got_here);
            all_right = all_right && got_here == text[at + i];
            right += all_right ? 1 : 0;
          }
        }
        rows = right + 1;
        at += rows;
      }
      std::fprintf(stderr, "  %s, %zu: %u guesses compared, %u rows at most, %llu of %llu right\n",
                   name.c_str(), first, compared, most_rows, s->draft_stats().head_right,
                   s->draft_stats().head_tried);
      CHECK(compared > 10);
      CHECK(most_rows == 3);
      CHECK(s->draft_stats().head_tried >= compared);
    }
  }
}

// It counts its tokens on its own, and more of them than the context has when a conversation goes
// back to its start again and again.
TEST_CASE("drafts: the head goes on past the length of the context") {
  TinyConfig c = models().back().second;
  c.context_length = 128;
  auto fx = load_tiny(c, "drafts_head_wrap.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(20, c.vocab, 5);
  auto a = drafting(*fx->model, 128);
  auto b = make_session(*fx->model, 128, 64);
  a->set_draft_source([](auto, auto) { return 0U; });
  REQUIRE(a->prefill(prompt).is_ok());
  REQUIRE(b->prefill(prompt).is_ok());
  for (int turn = 0; turn < 5; ++turn) {
    std::vector<int32_t> got;
    GenerateResult result;
    REQUIRE(a->generate(
                 {.sampling = hot(), .max_tokens = 90},
                 [&](int32_t t) {
                   got.push_back(t);
                   return true;
                 },
                 result)
                .is_ok());
    CHECK(got == decode_n(*b, hot(), 90));
    const auto more = token_seq(3, c.vocab, 6 + static_cast<uint32_t>(turn));
    for (Session* s : {a.get(), b.get()}) {
      REQUIRE(s->truncate(0).is_ok());
      REQUIRE(s->prefill(prompt).is_ok());
      REQUIRE(s->prefill(more).is_ok());
    }
  }
  const auto& stats = a->draft_stats();
  CHECK(stats.head_tried == stats.tried);
  std::fprintf(stderr, "  %llu of %llu right\n", stats.head_right, stats.head_tried);
  CHECK(stats.head_right > stats.head_tried / 4);
  CHECK(stats.head_right < stats.head_tried);
}

// The heart of it: every number of right tokens, then the state itself. The other session runs the
// same tokens one by one; a third one runs them three at a time, as a prompt, which rounds in other
// places too and says how much of a difference is none.
TEST_CASE("drafts: the state after a guess is that of its right tokens") {
  for (const auto& [name, c] : models()) {
    auto fx = load_tiny(c, "drafts_state_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto prompt = token_seq(37, c.vocab, 3);
    auto ref = make_session(*fx->model, 512, 64);
    REQUIRE(ref->prefill(prompt).is_ok());
    const auto text = decode_n(*ref, {}, 64);
    for (const Guess g : kGuesses) {
      for (const uint32_t passes : {1U, 5U}) {
        auto a = drafting(*fx->model, 512);
        auto b = make_session(*fx->model, 512, 64);
        auto p = make_session(*fx->model, 512, 64);
        REQUIRE(a->prefill(prompt).is_ok());
        REQUIRE(b->prefill(prompt).is_ok());
        REQUIRE(p->prefill(prompt).is_ok());
        // The first token, then passes that all guess the same way: their right tokens and the one
        // that follows them.
        a->set_draft_source(oracle(text, prompt.size(), c.vocab, {g}));
        const uint32_t n = 1 + passes * (g.right + 1);
        GenerateResult result;
        std::vector<int32_t> tokens;
        const auto on_token = [&](int32_t t) {
          tokens.push_back(t);
          return true;
        };
        REQUIRE(a->generate({.max_tokens = n}, on_token, result).is_ok());
        CHECK(result.n_tokens == n);
        CHECK(tokens == decode_n(*b, {}, n));
        if (g.count != 0) {
          CHECK(a->draft_stats().tried > 0);
          CHECK((a->draft_stats().right > 0) == (g.right > 0));
        }
        for (size_t i = 0; i < tokens.size(); i += 3) {
          REQUIRE(p->prefill(std::span(tokens).subspan(i, std::min<size_t>(3, tokens.size() - i)))
                      .is_ok());
        }
        const float state = max_abs_diff(carry_of(*a), carry_of(*b));
        const float state_usual = max_abs_diff(carry_of(*p), carry_of(*b));
        const float logits = max_abs_diff(logits_of(*a), logits_of(*b));
        const float logits_usual = max_abs_diff(logits_of(*p), logits_of(*b));
        if (state > 2 * state_usual + 1e-5F || logits > 2 * logits_usual + 1e-4F) {
          std::fprintf(stderr, "  %s, %u of %u right, %u passes: state %g (%g), logits %g (%g)\n",
                       name.c_str(), g.right, g.count, passes, static_cast<double>(state),
                       static_cast<double>(state_usual), static_cast<double>(logits),
                       static_cast<double>(logits_usual));
        }
        CHECK(state <= 2 * state_usual + 1e-5F);
        CHECK(logits <= 2 * logits_usual + 1e-4F);
        CHECK(decode_n(*a, {}, 8) == decode_n(*b, {}, 8));
      }
    }
  }
}

TEST_CASE("drafts: the same text comes out as without them") {
  int ties = 0;
  for (const auto& [name, c] : models()) {
    auto fx = load_tiny(c, "drafts_text_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto prompt = token_seq(41, c.vocab, 7);
    for (const auto& p : {SamplingParams{}, hot()}) {
      auto b = make_session(*fx->model, 512, 64);
      REQUIRE(b->prefill(prompt).is_ok());
      std::vector<int32_t> text;
      std::vector<std::vector<float>> logits;
      for (int i = 0; i < 150; ++i) {
        logits.push_back(logits_of(*b));
        text.push_back(decode_n(*b, p, 1).at(0));
      }
      for (size_t first = 0; first < kGuesses.size(); ++first) {
        auto a = drafting(*fx->model, 512);
        REQUIRE(a->prefill(prompt).is_ok());
        a->set_draft_source(
            oracle(text, prompt.size(), c.vocab, {kGuesses.begin(), kGuesses.end()}, first));
        std::vector<int32_t> got;
        // In pieces, so that it starts and ends in many places.
        for (const uint32_t piece : {60U, 1U, 2U, 3U, 40U, 44U}) {
          GenerateResult result;
          REQUIRE(a->generate(
                       {.sampling = p, .max_tokens = piece},
                       [&](int32_t t) {
                         got.push_back(t);
                         return true;
                       },
                       result)
                      .is_ok());
          CHECK(result.n_tokens == piece);
          CHECK(result.discarded_steps == 0);
        }
        CHECK(same_but_for_ties(name, got, text, logits, ties));
        CHECK(a->draft_stats().right > 5);
        CHECK(a->draft_stats().passes < 150);
      }
    }
  }
  // Of 84 texts: those with the same prompt and seed meet the same tie.
  CHECK(ties <= 2 * static_cast<int>(kGuesses.size()));
}

// How a reply can end, at the first ... twelfth token: every place in a pass with any guess.
TEST_CASE("drafts: a reply can end at every token of a pass") {
  enum class End : uint8_t { kStopToken, kCallback, kRefuse, kMaxTokens, kContext };
  constexpr std::array kReasons = {FinishReason::kStopToken, FinishReason::kCallbackStop,
                                   FinishReason::kRefused, FinishReason::kMaxTokens,
                                   FinishReason::kContextFull};
  for (const auto& [name, c] : models()) {
    auto fx = load_tiny(c, "drafts_end_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto prompt = token_seq(29, c.vocab, 5);
    auto ref = make_session(*fx->model, 512, 64);
    REQUIRE(ref->prefill(prompt).is_ok());
    const auto text = decode_n(*ref, hot(), 40);
    for (const End end :
         {End::kStopToken, End::kCallback, End::kRefuse, End::kMaxTokens, End::kContext}) {
      for (uint32_t n = 1; n <= 12; ++n) {
        const std::array<int32_t, 1> stop = {text[n - 1]};
        if (end == End::kStopToken &&
            std::find(text.begin(), text.begin() + n - 1, stop[0]) != text.begin() + n - 1) {
          continue;  // it would end earlier
        }
        for (const size_t first : {0U, 1U, 4U}) {
          const uint32_t most =
              end == End::kContext ? static_cast<uint32_t>(prompt.size()) + n : 512;
          auto a = drafting(*fx->model, most);
          auto b = make_session(*fx->model, 512, 64);
          REQUIRE(a->prefill(prompt).is_ok());
          REQUIRE(b->prefill(prompt).is_ok());
          a->set_draft_source(
              oracle(text, prompt.size(), c.vocab, {kGuesses.begin(), kGuesses.end()}, first));
          GenerateOptions options;
          options.sampling = hot();
          options.max_tokens = end == End::kMaxTokens ? n : 100;
          if (end == End::kStopToken) {
            options.stop_tokens = stop;
          }
          std::vector<int32_t> got;
          GenerateResult result;
          const auto on_token = [&](int32_t t) {
            got.push_back(t);
            if (got.size() < n || end == End::kStopToken || end == End::kMaxTokens ||
                end == End::kContext) {
              return Verdict::kGoOn;
            }
            return end == End::kRefuse ? Verdict::kRefuse : Verdict::kStop;
          };
          REQUIRE(a->generate(options, on_token, result).is_ok());
          const uint32_t accepted = end == End::kRefuse ? n - 1 : n;
          CHECK(result.n_tokens == accepted);
          CHECK(result.reason == kReasons[static_cast<size_t>(end)]);
          CHECK(got == std::vector<int32_t>(text.begin(), text.begin() + n));
          CHECK(a->n_tokens() == prompt.size() + accepted);
          (void)decode_n(*b, hot(), accepted);
          CHECK(std::ranges::equal(a->tokens(), b->tokens()));
          CHECK(max_abs_diff(logits_of(*a), logits_of(*b)) < 1e-2F);
          CHECK(max_abs_diff(carry_of(*a), carry_of(*b)) < 1e-2F);
          if (end != End::kContext) {
            // On as if nothing had happened, with guesses and without.
            options.stop_tokens = {};
            options.max_tokens = 10;
            const auto collect = [&](int32_t t) {
              got.push_back(t);
              return true;
            };
            got.clear();
            REQUIRE(a->generate(options, collect, result).is_ok());
            CHECK(got == decode_n(*b, hot(), 10));
          }
        }
      }
    }
  }
}

// ADR-022: after a refused token the caller goes on under a mask, with another first token.
TEST_CASE("drafts: a refused token leaves its logits for a draw under a mask") {
  for (const auto& [name, c] : {models()[1], models().back()}) {
    auto fx = load_tiny(c, "drafts_mask_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto prompt = token_seq(29, c.vocab, 5);
    auto ref = make_session(*fx->model, 512, 64);
    REQUIRE(ref->prefill(prompt).is_ok());
    const auto text = decode_n(*ref, {}, 40);
    for (uint32_t n = 0; n < 9; ++n) {
      auto a = drafting(*fx->model, 512);
      auto b = make_session(*fx->model, 512, 64);
      REQUIRE(a->prefill(prompt).is_ok());
      REQUIRE(b->prefill(prompt).is_ok());
      a->set_draft_source(oracle(text, prompt.size(), c.vocab, {kGuesses.begin(), kGuesses.end()}));
      std::vector<int32_t> got;
      GenerateResult result;
      const auto refuse = [&](int32_t t) {
        if (got.size() == n) {
          return Verdict::kRefuse;
        }
        got.push_back(t);
        return Verdict::kGoOn;
      };
      REQUIRE(a->generate({}, refuse, result).is_ok());
      CHECK(result.reason == FinishReason::kRefused);
      CHECK(got == decode_n(*b, {}, n));
      std::vector<uint32_t> mask((c.vocab + 31) / 32, 0xFFFFFFFFU);
      const auto refused = static_cast<uint32_t>(text[n]);
      mask[refused / 32] &= ~(1U << (refused % 32));
      GenerateOptions options;
      options.first_mask = mask;
      options.max_tokens = 12;
      got.clear();
      REQUIRE(a->generate(
                   options,
                   [&](int32_t t) {
                     got.push_back(t);
                     return true;
                   },
                   result)
                  .is_ok());
      const auto first = b->decode({}, mask);
      REQUIRE(first.is_ok());
      std::vector<int32_t> want{first.value()};
      for (const int32_t t : decode_n(*b, {}, 11)) {
        want.push_back(t);
      }
      CHECK(got == want);
    }
  }
}

TEST_CASE("drafts: text that repeats itself is guessed from the context") {
  for (const auto& [name, c] : models()) {
    auto fx = load_tiny(c, "drafts_index_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    // What the model writes after the prompt, then the prompt again: it writes much the same.
    auto a = drafting(*fx->model, 1024);
    auto b = make_session(*fx->model, 1024, 64);
    std::vector<int32_t> got;
    std::vector<int32_t> want;
    for (const uint32_t turn : {0U, 1U, 2U}) {
      const auto prompt = token_seq(30, c.vocab, 3 + turn / 2);
      REQUIRE(a->prefill(prompt).is_ok());
      REQUIRE(b->prefill(prompt).is_ok());
      GenerateResult result;
      REQUIRE(a->generate(
                   {.max_tokens = 120},
                   [&](int32_t t) {
                     got.push_back(t);
                     return true;
                   },
                   result)
                  .is_ok());
      const auto more = decode_n(*b, {}, 120);
      want.insert(want.end(), more.begin(), more.end());
    }
    CHECK(got == want);
    const auto& stats = a->draft_stats();
    std::fprintf(stderr, "  %s: 360 tokens in %llu passes, %llu of %llu guesses right\n",
                 name.c_str(), stats.passes, stats.right, stats.tried);
    CHECK(stats.passes + stats.right >= 360);
    // Going back and on elsewhere: the index knows nothing of what is gone.
    REQUIRE(a->truncate(30).is_ok());
    REQUIRE(b->truncate(30).is_ok());
    const auto prompt = token_seq(20, c.vocab, 9);
    REQUIRE(a->prefill(prompt).is_ok());
    REQUIRE(b->prefill(prompt).is_ok());
    got.clear();
    GenerateResult result;
    REQUIRE(a->generate(
                 {.max_tokens = 60},
                 [&](int32_t t) {
                   got.push_back(t);
                   return true;
                 },
                 result)
                .is_ok());
    CHECK(got == decode_n(*b, {}, 60));
  }
}

TEST_CASE("drafts: memory pressure ends a reply at every token of a pass") {
  for (const auto& [name, c] : {models()[1], models().back()}) {
    using sydrix::resource::PressureLevel;
    for (uint32_t n = 1; n <= 6; ++n) {
      auto fx = load_tiny(c, "drafts_l3_" + name + ".sdx");  // a raised level stays for a while
      if (!fx) {
        SKIP("GPU runtime / metallib unavailable");
      }
      const auto prompt = token_seq(29, c.vocab, 5);
      auto ref = make_session(*fx->model, 512, 64);
      REQUIRE(ref->prefill(prompt).is_ok());
      const auto text = decode_n(*ref, {}, 40);
      ref.reset();
      auto s = drafting(*fx->model, 512);
      REQUIRE(s->prefill(prompt).is_ok());
      s->set_draft_source(oracle(text, prompt.size(), c.vocab, {kGuesses.begin(), kGuesses.end()}));
      std::vector<int32_t> got;
      GenerateResult result;
      const auto on_token = [&](int32_t t) {
        got.push_back(t);
        if (got.size() == n) {
          auto critical = sydrix::test::healthy_memory();
          critical.pressure = PressureLevel::kCritical;
          fx->runtime->watchdog().evaluate_now(critical, sydrix::core::monotonic_seconds() + 1.0);
        }
        return true;
      };
      REQUIRE(s->generate({.max_tokens = 50}, on_token, result).is_ok());
      CHECK(result.reason == FinishReason::kMemoryPressure);
      CHECK(result.n_tokens == got.size());
      CHECK(got.size() >= n && got.size() <= n + 2);  // the pass that it came in is still used
      CHECK(std::equal(got.begin(), got.end(), text.begin()));
      CHECK(s->state_released());
      CHECK(fx->runtime->memory().usage().of(sydrix::resource::MemCategory::kActivations) == 0);
      CHECK(s->generate({.max_tokens = 5}, on_token, result).is_ok());
      CHECK(result.reason == FinishReason::kMemoryPressure && result.n_tokens == 0);
    }
  }
}

TEST_CASE("drafts: passes split into command buffers and the heap stays as it is") {
  for (const auto& [name, c] : {models()[1], models().back()}) {
    auto fx = load_tiny(c, "drafts_split_" + name + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto prompt = token_seq(29, c.vocab, 5);
    auto ref = make_session(*fx->model, 512, 64);
    REQUIRE(ref->prefill(prompt).is_ok());
    const auto text = decode_n(*ref, {}, 200);
    sydrix::runtime::Pacing tiny;
    tiny.max_command_buffer_us = 50;
    fx->runtime->set_pacing(tiny);
    auto a = drafting(*fx->model, 512);
    REQUIRE(a->prefill(prompt).is_ok());
    a->set_draft_source(oracle(text, prompt.size(), c.vocab, {kGuesses.begin(), kGuesses.end()}));
    std::vector<int32_t> got;
    got.reserve(200);
    const auto on_token = [&](int32_t t) {
      got.push_back(t);
      return true;
    };
    GenerateResult result;
    REQUIRE(a->generate({.max_tokens = 100}, on_token, result).is_ok());
    // A command buffer over the limit is worth a warning, and its text takes memory.
    fx->runtime->set_pacing({});
    sydrix::test::classify_allocations(true);
    const auto before = sydrix::test::own_heap_allocations();
    const auto status = a->generate({.max_tokens = 60}, on_token, result);
    const auto own = sydrix::test::own_heap_allocations() - before;
    sydrix::test::classify_allocations(false);
    CHECK(status.is_ok());
    CHECK(own == 0);
    a->set_draft_source({});
    REQUIRE(a->generate({.max_tokens = 4}, on_token, result).is_ok());  // the index
    sydrix::test::classify_allocations(true);
    const auto before_index = sydrix::test::own_heap_allocations();
    const auto last = a->generate({.max_tokens = 36}, on_token, result);
    const auto own_index = sydrix::test::own_heap_allocations() - before_index;
    sydrix::test::classify_allocations(false);
    CHECK(last.is_ok());
    CHECK(own_index == 0);
    CHECK(got == text);
  }
}
