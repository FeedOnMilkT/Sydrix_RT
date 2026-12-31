// What every kind of Block has the GPU do, in every kind of pass (ADR-024): the ops, what may
// overlap, the kernels and their grids. Passes with the Neural Engine are in test_ane_products.cpp.
#include <algorithm>
#include <span>
#include <string>

#include "backends/metal/command_log.hpp"
#include "backends/metal/command_stream.hpp"
#include "support/command_record.hpp"
#include "support/engine_fixture.hpp"
#include "support/tiny_configs.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::test::CommandRecord;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

std::string file_name(std::string name) {
  std::string out;
  for (const char c : name) {
    if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
      out += c;
    } else if (!out.empty() && out.back() != '-') {
      out += '-';
    }
  }
  return out;
}

}  // namespace

TEST_CASE("command log: every Block has the GPU do what its record says") {
  for (const auto& [name, config] : sydrix::test::tiny_configs()) {
    const std::string file = file_name(name);
    auto fx = load_tiny(config, "commands-" + file + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    auto session = make_session(*fx->model, 256);
    REQUIRE(session != nullptr);
    const auto tokens = token_seq(64, config.vocab, 3);
    const auto prefill = [&](size_t first, size_t count) {
      return [&, first, count] {
        CHECK(session->prefill(std::span(tokens).subspan(first, count)).is_ok());
      };
    };
    CommandRecord record(*fx->runtime, file);
    record.add("40 tokens", prefill(0, 40));
    record.add("5 more", prefill(40, 5));
    record.add("1 more", prefill(45, 1));
    record.add("3 more", prefill(46, 3));  // half inputs, three tokens to a read of the weights
    record.add("2 drawn on the GPU", [&] {
      sydrix::runtime::GenerateOptions o;
      o.max_tokens = 2;
      sydrix::runtime::GenerateResult result;
      CHECK(session->generate(o, {}, result).is_ok());
    });
    record.check();
  }
}

// Drafts (ADR-025): the next token and two guesses in a pass that reads the weights once, a draw
// from each row, and the recurrent state brought back to the first of them before the next pass.
TEST_CASE("command log: passes with guesses") {
  TinyConfig c = sydrix::test::wide_tiny();
  c.mixers = {"gated_delta_net", "gqa"};
  c.context_length = 1024;
  auto fx = load_tiny(c, "commands-drafts.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  sydrix::runtime::SessionOptions options;
  options.max_context = 256;
  options.drafts = true;
  auto created = sydrix::runtime::Session::create(*fx->model, options);
  REQUIRE(created.is_ok());
  auto& session = *created.value();
  REQUIRE(session.prefill(token_seq(40, c.vocab, 3)).is_ok());
  const auto generate = [&](uint32_t n) {
    return [&, n] {
      sydrix::runtime::GenerateResult result;
      CHECK(session.generate({.max_tokens = n}, {}, result).is_ok());
    };
  };
  CommandRecord record(*fx->runtime, "drafts");
  session.set_draft_source([](auto, auto) { return 0U; });
  record.add("nothing to guess, 3 tokens", generate(3));
  // Token 0 is never what comes next here.
  session.set_draft_source([calls = 0](auto, std::span<int32_t> out) mutable {
    std::ranges::fill(out, 0);
    return calls++ == 0 ? 0U : 2U;  // not while the first token is being drawn
  });
  record.add("wrong guesses, 3 tokens", generate(3));
  CHECK(session.draft_stats().tried > 0 && session.draft_stats().right == 0);
  record.check();
}

// The guesses of the MTP block, at the start of the passes that run them.
TEST_CASE("command log: passes with guesses of the draft head") {
  TinyConfig c = sydrix::test::wide_tiny();
  c.mixers = {"gated_delta_net", "gqa"};
  c.context_length = 1024;
  c.mtp = true;
  c.mtp_mostly_right = true;
  auto fx = load_tiny(c, "commands-draft-head.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  sydrix::runtime::SessionOptions options;
  options.max_context = 256;
  options.drafts = true;
  auto created = sydrix::runtime::Session::create(*fx->model, options);
  REQUIRE(created.is_ok());
  auto& session = *created.value();
  REQUIRE(session.prefill(token_seq(40, c.vocab, 3)).is_ok());
  session.set_draft_source([](auto, auto) { return 0U; });
  CommandRecord record(*fx->runtime, "draft-head");
  record.add("8 tokens", [&] {
    sydrix::runtime::GenerateResult result;
    CHECK(session.generate({.max_tokens = 8}, {}, result).is_ok());
  });
  CHECK(session.draft_stats().head_tried > 0);
  record.check();
}

// The kernels for a single token on many keys, for each width of heads that they are made for.
TEST_CASE("command log: a token on a long context") {
  for (const uint32_t head_dim : {128U, 256U}) {
    TinyConfig c = sydrix::test::wide_tiny();
    c.head_dim = head_dim;
    c.rotary_dim = 64;
    c.n_layers = 1;
    c.context_length = 4096;
    const std::string file = "long-context-" + std::to_string(head_dim);
    auto fx = load_tiny(c, "commands-" + file + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    auto session = make_session(*fx->model, 2100);
    REQUIRE(session != nullptr);
    const auto tokens = token_seq(2060, c.vocab, 3);
    CHECK(session->prefill(std::span(tokens).first(1000)).is_ok());
    CommandRecord record(*fx->runtime, file);
    record.add("1 token behind 1000",
               [&] { CHECK(session->prefill(std::span(tokens).subspan(1000, 1)).is_ok()); });
    CHECK(session->prefill(std::span(tokens).subspan(1001, 1049)).is_ok());
    record.add("1 token behind 2050",
               [&] { CHECK(session->prefill(std::span(tokens).subspan(2050, 1)).is_ok()); });
    record.check();
  }
}

TEST_CASE("command log: what a pass is decides what may overlap") {
  using sydrix::backends::metal::CommandLog;
  using sydrix::backends::metal::CommandStream;
  using sydrix::backends::metal::Encoding;
  auto runtime = sydrix::test::make_runtime();
  if (!runtime) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto samples = runtime->gpu()->new_timestamp_buffer(32);
  if (!samples.is_ok()) {
    SKIP("the GPU cannot time encoders");
  }
  sydrix::backends::metal::AutoreleaseScope pool;
  const auto log_of = [&](Encoding encoding, bool timed, bool side_by_side = false) {
    CommandLog log(*runtime->gpu());
    CommandStream stream(runtime->gpu()->queue(),
                         {.encoding = encoding,
                          .side_by_side = side_by_side,
                          .samples = timed ? samples.value().get() : nullptr,
                          .log = &log});
    stream.begin("a");
    stream.begin("b");
    stream.begin("c", 0, 0, /*beside=*/true);
    CHECK(stream.sync().is_ok());
    return log.take();
  };
  const std::string joined = "0 concurrent encoder: a\n0 then: b\n0 beside: c\n0 -- commit\n";
  CHECK(log_of(Encoding::kJoined, false, /*side_by_side=*/true) == joined);
  CHECK(log_of(Encoding::kJoined, false) ==
        "0 serial encoder: a\n0 then: b\n0 beside: c\n0 -- commit\n");
  CHECK(log_of(Encoding::kApart, false) == joined);  // the driver would join them anyway
  CHECK(log_of(Encoding::kApart, true) ==
        "0 concurrent timed encoder: a\n0 concurrent timed encoder: b\n0 beside: c\n"
        "0 -- commit\n");
  // A pass that the Neural Engine waits for: gaps, also where the encoders are not timed.
  CHECK(log_of(Encoding::kShared, true) ==
        "0 serial timed encoder: a\n0 serial timed encoder: b\n0 beside: c\n0 -- commit\n");
  CHECK(log_of(Encoding::kShared, false) ==
        "0 serial encoder: a\n0 serial encoder: b\n0 beside: c\n0 -- commit\n");
}
