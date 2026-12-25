// What decides how the engine behaves on another Mac: chip ids, tuned kernel parameters and the
// resource policy (docs/dev/extending.md). The golden and reference tests cover correctness.
#include <algorithm>
#include <string>

#include "backends/metal/chip_id.hpp"
#include "backends/metal/chip_profile.hpp"
#include "resource/resource_policy.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::backends::metal::ChipProfile;
using sydrix::backends::metal::current_chip_id;
using sydrix::backends::metal::find_chip_profile;
using sydrix::backends::metal::make_chip_id;
using sydrix::backends::metal::tuned_chips;
using sydrix::backends::metal::validate;
using sydrix::resource::Profile;
using sydrix::resource::resource_policy;
using sydrix::test::argmax;
using sydrix::test::kGiB;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

}  // namespace

TEST_CASE("chip: ids name the chip and its GPU core count") {
  CHECK(make_chip_id("Apple M2 Pro", 16) == "apple-m2-pro-16gc");
  CHECK(make_chip_id("Apple M4", 10) == "apple-m4-10gc");
  CHECK(current_chip_id().ends_with("gc"));
}

TEST_CASE("chip: every tuned row is valid and listed once") {
  const auto rows = tuned_chips();
  for (const auto& row : rows) {
    CHECK(validate(row.profile).is_ok());
    CHECK(std::ranges::count(rows, row.id, &sydrix::backends::metal::TunedChip::id) == 1);
  }
}

TEST_CASE("chip: lookup prefers the exact chip, then a sibling, then the first row") {
  const auto exact = find_chip_profile("apple-m2-pro-16gc");
  CHECK(exact.exact && exact.tuned_on == "apple-m2-pro-16gc");
  const auto sibling = find_chip_profile("apple-m2-pro-19gc");
  CHECK(!sibling.exact && sibling.tuned_on == "apple-m2-pro-16gc");
  const auto unknown = find_chip_profile("apple-m9-ultra-200gc");
  CHECK(!unknown.exact && unknown.tuned_on == tuned_chips().front().id);
}

TEST_CASE("chip: profiles outside the kernels' range are refused at load") {
  ChipProfile p;
  p.gemv[2].rows_per_sg = 9;
  CHECK(validate(p).code() == Code::kInvalidArgument);
  p = {};
  p.gemv[2].narrow_rows_per_sg = 9;
  CHECK(validate(p).code() == Code::kInvalidArgument);
  p = {};
  p.attention_decode_min_sgs = p.attention_decode_max_sgs + 1;
  CHECK(validate(p).code() == Code::kInvalidArgument);
  p = {};
  p.attention_matrix_sgs = 0;
  CHECK(validate(p).code() == Code::kInvalidArgument);
  p = {};
  p.gemm_min_rows[3] = 0;
  CHECK(validate(p).code() == Code::kInvalidArgument);
}

TEST_CASE("chip: narrow matrices may have a launch shape of their own") {
  using sydrix::backends::metal::GemvShape;
  const GemvShape one{2, 1};
  CHECK(one.rows_for(1) == 2 && one.rows_for(SDX_GEMV_NARROW + 1) == 2);
  const GemvShape two{2, 1, 8};
  CHECK(two.rows_for(SDX_GEMV_NARROW) == 8 && two.rows_for(SDX_GEMV_NARROW + 1) == 2);
}

TEST_CASE("chip: a very different profile changes speed, not the tokens") {
  ChipProfile other;
  other.elementwise_threads = 64;
  other.gemv.fill({1, 1});
  other.gemm_min_rows.fill(2);
  other.attention_decode_max_rows = 1;
  other.attention_decode_min_sgs = 1;
  other.attention_decode_max_sgs = 4;
  other.attention_prefill_min_rows = 2;
  const TinyConfig c;
  auto a = load_tiny(c, "chip_a.sdx");
  auto b = load_tiny(c, "chip_b.sdx", other);
  if (!a || !b) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto sa = make_session(*a->model, 64);
  auto sb = make_session(*b->model, 64);
  const auto prompt = token_seq(21, c.vocab, 3);
  CHECK(sa->prefill(prompt).is_ok() && sb->prefill(prompt).is_ok());
  for (int i = 0; i < 16; ++i) {
    CHECK(argmax(sa->pending_logits()) == argmax(sb->pending_logits()));
    const auto ta = sa->decode({}, {});
    const auto tb = sb->decode({}, {});
    CHECK(ta.is_ok() && tb.is_ok() && ta.value() == tb.value());
  }
}

TEST_CASE("policy: budgets and headroom scale with the machine") {
  const auto working_set = [](uint64_t ram) { return ram / 4 * 3; };
  for (const uint64_t ram : {8 * kGiB, 16 * kGiB, 64 * kGiB, 192 * kGiB}) {
    for (const auto profile : {Profile::kDedicated, Profile::kCompanion}) {
      const auto p = resource_policy(profile, ram, working_set(ram));
      CHECK(p.memory_budget_bytes > 0 && p.memory_budget_bytes < ram);
      CHECK(p.headroom_bytes > 0 && p.headroom_bytes < ram);
      CHECK(p.max_command_buffer_us > 0);
    }
    CHECK(resource_policy(Profile::kCompanion, ram, working_set(ram)).memory_budget_bytes <
          resource_policy(Profile::kDedicated, ram, working_set(ram)).memory_budget_bytes);
  }
  // 16 GiB: headroom max(2 GiB, 12%) and max(4 GiB, 25%); 64 GiB: the percentages.
  const auto dedicated = resource_policy(Profile::kDedicated, 16 * kGiB, 12 * kGiB);
  const auto companion = resource_policy(Profile::kCompanion, 16 * kGiB, 12 * kGiB);
  CHECK(dedicated.headroom_bytes == 2 * kGiB);
  CHECK(companion.headroom_bytes == 4 * kGiB);
  // Dedicated gives up half of it for a model that needs it; the companion is there to leave room.
  CHECK(dedicated.min_headroom_bytes == 1 * kGiB);
  CHECK(companion.min_headroom_bytes == companion.headroom_bytes);
  CHECK(companion.memory_budget_bytes == 7 * kGiB);
  // The companion gives way: to the foreground all the time, and altogether when nobody uses it.
  CHECK(dedicated.gpu_duty_cycle_pct == 100 && companion.gpu_duty_cycle_pct <= 50);
  CHECK(!dedicated.release_model_on_pressure && companion.release_model_on_pressure);
  CHECK(dedicated.idle_release_s == 0 && companion.idle_release_s > 0);
  CHECK(resource_policy(Profile::kDedicated, 64 * kGiB, 0).headroom_bytes == 64 * kGiB * 12 / 100);
  CHECK(resource_policy(Profile::kCompanion, 64 * kGiB, 0).headroom_bytes == 16 * kGiB);
}

TEST_CASE("policy: a model can lower the least headroom, never raise it") {
  auto p = resource_policy(Profile::kDedicated, 16 * kGiB, 12 * kGiB);
  sydrix::resource::lower_min_headroom(p, 0);
  CHECK(p.min_headroom_bytes == 1 * kGiB);
  sydrix::resource::lower_min_headroom(p, 4096);
  CHECK(p.min_headroom_bytes == 1 * kGiB);
  sydrix::resource::lower_min_headroom(p, 256);
  CHECK(p.min_headroom_bytes == kGiB / 4);
  CHECK(p.headroom_bytes == 2 * kGiB);  // what everything else has to leave
}
