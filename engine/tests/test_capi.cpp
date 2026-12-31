// The C ABI: argument checks, runtime info, session lifecycle and generation (c-abi.md).
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "support/engine_fixture.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::test::argmax;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

// The parts that sdx_stats names; they are all there is.
uint64_t parts_of(const sdx_stats& st) {
  return st.weights_bytes + st.state_bytes + st.activations_bytes + st.neural_engine_bytes;
}

}  // namespace

TEST_CASE("capi: abi version and null-argument handling") {
  CHECK(sdx_abi_version() == SDX_ABI_VERSION);
  CHECK(sdx_runtime_create(nullptr, nullptr) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(std::strlen(sdx_last_error()) > 0);
}

TEST_CASE("capi: runtime reports the three compute units") {
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_device_info info;
  CHECK(sdx_runtime_device_info(rt, &info) == SDX_OK);
  CHECK(info.unified_memory_bytes > 0);
  CHECK(info.cpu_performance_cores > 0);
  CHECK((info.available_units & SDX_UNIT_CPU) != 0);
  CHECK((info.available_units & SDX_UNIT_GPU) != 0);
  CHECK(std::strlen(info.gpu_name) > 0);
  if ((info.available_units & SDX_UNIT_ANE) == 0) {
    std::fprintf(stderr, "  NOTE: Neural Engine not reported by Core ML\n");
  }
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: companion profile can disable units") {
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  cfg.profile = SDX_PROFILE_COMPANION;
  cfg.allowed_units = SDX_UNIT_CPU | SDX_UNIT_ANE;
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_device_info info;
  CHECK(sdx_runtime_device_info(rt, &info) == SDX_OK);
  CHECK((info.available_units & SDX_UNIT_GPU) == 0);
  CHECK(sdx_runtime_selftest(rt) == SDX_ERR_UNSUPPORTED);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: GPU selftest kernel") {
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  const auto st = sdx_runtime_selftest(rt);
  if (st == SDX_ERR_UNSUPPORTED) {
    sdx_runtime_destroy(rt);
    SKIP("metallib not built (Metal toolchain missing?)");
  }
  CHECK(st == SDX_OK);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: sampling values are checked without a runtime") {
  sdx_sampling s;
  sdx_sampling_init(&s);
  CHECK(sdx_sampling_check(&s) == SDX_OK);
  CHECK(sdx_sampling_check(nullptr) == SDX_ERR_INVALID_ARGUMENT);
  s.top_p = 0.0F;
  CHECK(sdx_sampling_check(&s) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(std::strstr(sdx_last_error(), "top_p") != nullptr);
  s.top_p = 1.0F;
  s.struct_size = 4;
  CHECK(sdx_sampling_check(&s) == SDX_ERR_INVALID_ARGUMENT);
}

// sdx_session_prefill_while on a session that may have any history: leaves it empty.
static void check_prefill_while(sdx_session* s, const std::vector<int32_t>& tokens) {
  size_t done = 99;
  CHECK(sdx_session_truncate(s, 0, &done) == SDX_OK);
  int asked = 0;
  const auto count = [](void* user) { return ++*static_cast<int*>(user); };
  const auto refuse = [](void*) { return 0; };
  done = 99;
  CHECK(sdx_session_prefill_while(s, tokens.data(), tokens.size(), refuse, nullptr, &done) ==
        SDX_OK);
  CHECK(done == 0 && sdx_session_n_tokens(s) == 0);
  CHECK(sdx_session_prefill_while(s, tokens.data(), tokens.size(), count, &asked, &done) == SDX_OK);
  CHECK(asked == 1);  // one pass
  CHECK(done == tokens.size() && sdx_session_n_tokens(s) == tokens.size());
  const std::vector<int32_t> too_many(sdx_session_max_context(s), 1);
  CHECK(sdx_session_prefill_while(s, too_many.data(), too_many.size(), nullptr, nullptr, &done) ==
        SDX_ERR_CONTEXT_FULL);
  CHECK(done == 0 && sdx_session_n_tokens(s) == tokens.size());
  CHECK(sdx_session_prefill_while(s, tokens.data(), 1, nullptr, nullptr, nullptr) ==
        SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_truncate(s, 0, &done) == SDX_OK);
}

TEST_CASE("capi: session lifecycle, greedy decode and stats") {
  size_t kept = 0;
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "capi_tiny.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  sdx_load_options lo;
  sdx_load_options_init(&lo);
  CHECK(lo.ane_weights == SDX_ANE_DEFAULT);
  lo.ane_weights = 99;
  CHECK(sdx_model_load(rt, path.c_str(), &lo, &model) == SDX_ERR_INVALID_ARGUMENT);
  const auto load_st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  if (load_st == SDX_ERR_UNSUPPORTED) {  // no metallib; any other error is a real failure
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  REQUIRE(load_st == SDX_OK);
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 64;
  sdx_session* s = nullptr;
  CHECK(sdx_session_create(model, &so, &s) == SDX_OK);
  so.kv_dtype = SDX_KV_Q8;
  sdx_session* q8 = nullptr;
  CHECK(sdx_session_create(model, &so, &q8) == SDX_ERR_UNSUPPORTED);
  so.kv_dtype = SDX_KV_F16;
  so.max_context = c.context_length + 1;
  CHECK(sdx_session_create(model, &so, &q8) == SDX_ERR_INVALID_ARGUMENT);

  const auto tokens = token_seq(10, c.vocab, 4);
  CHECK(sdx_session_prefill(s, tokens.data(), tokens.size()) == SDX_OK);
  sdx_sampling greedy;
  sdx_sampling_init(&greedy);
  int32_t a = -1;
  int32_t b = -1;
  CHECK(sdx_session_decode(s, &greedy, nullptr, 0, &a) == SDX_OK);
  CHECK(sdx_session_n_tokens(s) == 11);
  // Same prefix again via truncate -> same greedy token.
  CHECK(sdx_session_truncate(s, 10, &kept) == SDX_OK);
  CHECK(kept == 10);
  CHECK(sdx_session_truncate(s, 10, nullptr) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_decode(s, nullptr, nullptr, 0, &b) == SDX_OK);
  CHECK(a == b);

  // Seeded sampling is reproducible.
  sdx_sampling hot;
  sdx_sampling_init(&hot);
  hot.temperature = 1.5F;
  hot.seed = 1234;
  CHECK(sdx_session_truncate(s, 10, &kept) == SDX_OK);
  CHECK(sdx_session_decode(s, &hot, nullptr, 0, &a) == SDX_OK);
  CHECK(sdx_session_truncate(s, 10, &kept) == SDX_OK);
  CHECK(sdx_session_decode(s, &hot, nullptr, 0, &b) == SDX_OK);
  CHECK(a == b);
  hot.top_p = 0.0F;
  CHECK(sdx_session_decode(s, &hot, nullptr, 0, &b) == SDX_ERR_INVALID_ARGUMENT);
  check_prefill_while(s, tokens);

  sdx_stats stats;
  CHECK(sdx_runtime_stats(rt, &stats, 1) == SDX_OK);
  CHECK(stats.prefill_tokens == 10 + 10);  // the second by check_prefill_while
  CHECK(stats.decode_tokens == 4);
  CHECK(stats.resident_bytes > 0);
  CHECK(stats.unit_busy_fraction[1] > 0.0);
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.decode_tokens == 0);

  sdx_host_policy policy;
  CHECK(sdx_runtime_host_policy(rt, &policy) == SDX_OK);
  CHECK(policy.struct_size == sizeof(sdx_host_policy));
  CHECK(policy.release_model_on_pressure == 0 && policy.idle_release_seconds == 0);  // dedicated
  CHECK(sdx_runtime_host_policy(rt, nullptr) == SDX_ERR_INVALID_ARGUMENT);

  sdx_session_destroy(s);
  sdx_model_destroy(model);
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.resident_bytes == 0);
  sdx_runtime_destroy(rt);
}

namespace {

struct Collected {
  std::vector<int32_t> tokens;
  size_t stop_at = 0;    // 0 = never ask to stop
  size_t refuse_at = 0;  // 0 = never refuse
};

int collect_token(int32_t token, void* user) {
  auto* c = static_cast<Collected*>(user);
  if (c->refuse_at == c->tokens.size() + 1) {
    return SDX_TOKEN_REFUSE;
  }
  c->tokens.push_back(token);
  return c->stop_at != 0 && c->tokens.size() >= c->stop_at ? SDX_TOKEN_STOP : SDX_TOKEN_GO_ON;
}

}  // namespace

TEST_CASE("generate: C ABI sdx_session_generate") {
  size_t kept = 0;
  CHECK(SDX_ABI_VERSION == 8);
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "gen_capi.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  const auto load_st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  if (load_st == SDX_ERR_UNSUPPORTED) {  // no metallib; any other error is a real failure
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  REQUIRE(load_st == SDX_OK);
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 40;
  sdx_session* a = nullptr;
  sdx_session* b = nullptr;
  CHECK(sdx_session_create(model, &so, &a) == SDX_OK);
  CHECK(sdx_session_create(model, &so, &b) == SDX_OK);
  const auto prompt = token_seq(10, c.vocab, 4);
  CHECK(sdx_session_prefill(a, prompt.data(), prompt.size()) == SDX_OK);
  CHECK(sdx_session_prefill(b, prompt.data(), prompt.size()) == SDX_OK);

  sdx_generate_options opts;
  sdx_generate_options_init(&opts);
  CHECK(opts.struct_size == sizeof(sdx_generate_options));
  CHECK(opts.max_tokens == UINT32_MAX);
  Collected got;
  opts.max_tokens = 8;
  opts.on_token = collect_token;
  opts.user = &got;
  uint32_t n = 99;
  sdx_finish_reason why = SDX_FINISH_CALLBACK;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 8);
  CHECK(why == SDX_FINISH_MAX_TOKENS);
  CHECK(got.tokens.size() == 8);
  CHECK(sdx_session_n_tokens(a) == prompt.size() + 8);
  std::vector<int32_t> want;
  for (int i = 0; i < 8; ++i) {
    int32_t t = -1;
    CHECK(sdx_session_decode(b, nullptr, nullptr, 0, &t) == SDX_OK);
    want.push_back(t);
  }
  CHECK(got.tokens == want);

  // Stop token (the third of the next tokens), no callback.
  CHECK(sdx_session_truncate(a, prompt.size(), &kept) == SDX_OK);
  CHECK(sdx_session_truncate(b, prompt.size(), &kept) == SDX_OK);
  const int32_t stop[1] = {want[2]};
  const bool first_occurrence = want[0] != want[2] && want[1] != want[2];
  opts.on_token = nullptr;
  opts.stop_tokens = stop;
  opts.n_stop_tokens = 1;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  if (first_occurrence) {
    CHECK(n == 3);
  }
  CHECK(why == SDX_FINISH_STOP_TOKEN);
  CHECK(sdx_session_n_tokens(a) == prompt.size() + n);

  // Callback stop, a sampling struct, and max_tokens 0.
  CHECK(sdx_session_truncate(a, prompt.size(), &kept) == SDX_OK);
  sdx_sampling hot;
  sdx_sampling_init(&hot);
  hot.temperature = 0.8F;
  hot.top_k = 20;
  hot.seed = 5;
  Collected hot_tokens;
  hot_tokens.stop_at = 3;
  opts.sampling = &hot;
  opts.stop_tokens = nullptr;
  opts.n_stop_tokens = 0;
  opts.on_token = collect_token;
  opts.user = &hot_tokens;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 3 && why == SDX_FINISH_CALLBACK && hot_tokens.tokens.size() == 3);
  CHECK(sdx_session_truncate(b, prompt.size(), &kept) == SDX_OK);
  for (int i = 0; i < 3; ++i) {
    int32_t t = -1;
    CHECK(sdx_session_decode(b, &hot, nullptr, 0, &t) == SDX_OK);
    CHECK(t == hot_tokens.tokens[static_cast<size_t>(i)]);
  }
  opts.max_tokens = 0;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 0 && why == SDX_FINISH_MAX_TOKENS);

  // A refused token ends generation and is not in the context; the mask rules it out.
  Collected refusing;
  refusing.refuse_at = 1;
  opts.max_tokens = 1000;
  opts.sampling = nullptr;
  opts.user = &refusing;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 0 && why == SDX_FINISH_REFUSED);
  CHECK(sdx_session_n_tokens(a) == prompt.size() + 3);
  std::vector<uint32_t> mask((c.vocab + 31) / 32, 0U);
  mask[1] = 1U << 3;
  Collected masked;
  masked.stop_at = 1;
  opts.user = &masked;
  opts.first_mask = mask.data();
  opts.first_mask_words = mask.size();
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 1 && why == SDX_FINISH_CALLBACK);
  CHECK(masked.tokens == std::vector<int32_t>{35});
  opts.first_mask_words = 1;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  opts.first_mask = nullptr;
  opts.first_mask_words = 0;

  // Context full: 40 positions, 14 used.
  opts.max_tokens = 1000;
  opts.sampling = nullptr;
  opts.on_token = nullptr;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(why == SDX_FINISH_CONTEXT_FULL);
  CHECK(sdx_session_n_tokens(a) == 40);

  // Argument errors; out parameters are optional; errors leave the counts at zero.
  CHECK(sdx_session_generate(nullptr, &opts, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_generate(a, nullptr, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_generate(a, &opts, nullptr, nullptr) == SDX_OK);
  sdx_generate_options old = opts;
  old.struct_size = 4;
  CHECK(sdx_session_generate(a, &old, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  sdx_generate_options bad_stop = opts;
  bad_stop.stop_tokens = nullptr;
  bad_stop.n_stop_tokens = 2;
  CHECK(sdx_session_generate(a, &bad_stop, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_truncate(a, prompt.size(), &kept) == SDX_OK);
  sdx_sampling invalid = hot;
  invalid.top_p = 0.0F;
  opts.sampling = &invalid;
  n = 5;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(n == 0);

  sdx_stats stats;
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.decode_tokens > 0);
  sdx_session_destroy(a);
  sdx_session_destroy(b);
  sdx_model_destroy(model);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: the chip id is stable and names a directory") {
  const std::string id = sdx_chip_id();
  CHECK(!id.empty());
  CHECK(id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos);
  CHECK(sdx_chip_id() == id);
}

TEST_CASE("capi: the parts of the stats add up, and the estimate takes the load options") {
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "capi_parts.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);

  sdx_load_options lo;
  sdx_load_options_init(&lo);
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 64;
  sdx_memory_plan plan;
  sdx_memory_plan_init(&plan);
  CHECK(sdx_memory_estimate(rt, path.c_str(), &lo, &so, &plan) == SDX_OK);
  CHECK(plan.neural_engine_bytes == 0);  // no graphs for this file
  CHECK(plan.total_bytes ==
        plan.weight_bytes + plan.state_bytes + plan.activations_bytes + plan.neural_engine_bytes);
  // NULL means the defaults of sdx_load_options_init, whatever the options say elsewhere.
  sdx_memory_plan same;
  sdx_memory_plan_init(&same);
  CHECK(sdx_memory_estimate(rt, path.c_str(), nullptr, &so, &same) == SDX_OK);
  CHECK(same.total_bytes == plan.total_bytes && same.fits == plan.fits);
  // The options are checked as sdx_model_load checks them.
  lo.calib_dir = "/nonexistent/sydrix/calib";
  lo.ane_weights = SDX_ANE_OFF;
  CHECK(sdx_memory_estimate(rt, path.c_str(), &lo, &so, &same) == SDX_OK);
  CHECK(same.total_bytes == plan.total_bytes);
  lo.ane_weights = 99;
  CHECK(sdx_memory_estimate(rt, path.c_str(), &lo, &so, &same) == SDX_ERR_INVALID_ARGUMENT);
  lo.ane_weights = SDX_ANE_DEFAULT;
  lo.struct_size = 4;
  CHECK(sdx_memory_estimate(rt, path.c_str(), &lo, &so, &same) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_memory_estimate(nullptr, path.c_str(), nullptr, &so, &same) ==
        SDX_ERR_INVALID_ARGUMENT);

  sdx_model* model = nullptr;
  const auto load_st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  if (load_st == SDX_ERR_UNSUPPORTED) {  // no metallib; any other error is a real failure
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  REQUIRE(load_st == SDX_OK);
  sdx_session* s = nullptr;
  REQUIRE(sdx_session_create(model, &so, &s) == SDX_OK);
  sdx_stats st;
  REQUIRE(sdx_runtime_stats(rt, &st, 0) == SDX_OK);
  // What the estimate said is what the ledger holds, part by part.
  CHECK(st.weights_bytes == plan.weight_bytes);
  CHECK(st.state_bytes == plan.state_bytes);
  CHECK(st.activations_bytes == plan.activations_bytes);
  CHECK(st.neural_engine_bytes == plan.neural_engine_bytes);
  CHECK(st.resident_bytes == plan.total_bytes);
  CHECK(parts_of(st) == st.resident_bytes);
  sdx_session_destroy(s);
  sdx_model_destroy(model);
  CHECK(sdx_runtime_stats(rt, &st, 0) == SDX_OK);
  CHECK(parts_of(st) == 0 && st.resident_bytes == 0);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: sdx_session_release gives the state back and keeps the model") {
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "capi_release.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  const auto load_st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  if (load_st == SDX_ERR_UNSUPPORTED) {  // no metallib; any other error is a real failure
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  REQUIRE(load_st == SDX_OK);
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 64;
  sdx_session* s = nullptr;
  REQUIRE(sdx_session_create(model, &so, &s) == SDX_OK);
  const auto tokens = token_seq(10, c.vocab, 4);
  REQUIRE(sdx_session_prefill(s, tokens.data(), tokens.size()) == SDX_OK);

  sdx_stats before;
  REQUIRE(sdx_runtime_stats(rt, &before, 0) == SDX_OK);
  CHECK(before.state_bytes > 0);
  CHECK(before.activations_bytes > 0);
  CHECK(parts_of(before) == before.resident_bytes);

  CHECK(sdx_session_release(nullptr) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_release(s) == SDX_OK);
  sdx_stats after;
  REQUIRE(sdx_runtime_stats(rt, &after, 0) == SDX_OK);
  CHECK(after.state_bytes == 0);
  CHECK(after.activations_bytes == 0);
  CHECK(after.neural_engine_bytes == 0);
  CHECK(after.weights_bytes == before.weights_bytes);  // the model stays loaded
  CHECK(after.resident_bytes == after.weights_bytes);
  CHECK(parts_of(after) == after.resident_bytes);
  CHECK(sdx_session_n_tokens(s) == 0);

  // A second call is fine and changes nothing.
  CHECK(sdx_session_release(s) == SDX_OK);
  sdx_stats twice;
  REQUIRE(sdx_runtime_stats(rt, &twice, 0) == SDX_OK);
  CHECK(twice.resident_bytes == after.resident_bytes);

  // What needs the state says why it is gone.
  CHECK(sdx_session_prefill(s, tokens.data(), tokens.size()) == SDX_ERR_MEMORY_PRESSURE);
  int32_t token = -1;
  CHECK(sdx_session_decode(s, nullptr, nullptr, 0, &token) == SDX_ERR_MEMORY_PRESSURE);
  sdx_generate_options go;
  sdx_generate_options_init(&go);
  go.max_tokens = 4;
  uint32_t n = 99;
  sdx_finish_reason reason = SDX_FINISH_MAX_TOKENS;
  CHECK(sdx_session_generate(s, &go, &n, &reason) == SDX_OK);
  CHECK(n == 0 && reason == SDX_FINISH_MEMORY_PRESSURE);

  // The model works as before: a new session takes up the same memory and decodes.
  sdx_session* next = nullptr;
  REQUIRE(sdx_session_create(model, &so, &next) == SDX_OK);
  CHECK(sdx_session_prefill(next, tokens.data(), tokens.size()) == SDX_OK);
  CHECK(sdx_session_decode(next, nullptr, nullptr, 0, &token) == SDX_OK);
  sdx_stats again;
  REQUIRE(sdx_runtime_stats(rt, &again, 0) == SDX_OK);
  CHECK(again.state_bytes == before.state_bytes);
  CHECK(again.activations_bytes == before.activations_bytes);
  CHECK(parts_of(again) == again.resident_bytes);

  sdx_session_destroy(next);
  sdx_session_destroy(s);
  sdx_model_destroy(model);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: drafts are a flag of the session, and it counts them") {
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "capi_drafts.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  const auto load_st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  if (load_st == SDX_ERR_UNSUPPORTED) {  // no metallib; any other error is a real failure
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  REQUIRE(load_st == SDX_OK);
  // Greedy text of a tiny model soon repeats itself, which is what can be guessed.
  constexpr uint32_t kTokens = 60;
  const auto prompt = token_seq(10, c.vocab, 4);
  std::vector<std::vector<int32_t>> texts;
  for (const uint32_t flags : {0U, SDX_SESSION_DRAFTS}) {
    sdx_session_options so;
    sdx_session_options_init(&so);
    so.max_context = 96;
    so.flags = flags;
    sdx_memory_plan plan;
    sdx_memory_plan_init(&plan);
    REQUIRE(sdx_memory_estimate(rt, path.c_str(), nullptr, &so, &plan) == SDX_OK);
    sdx_session* s = nullptr;
    REQUIRE(sdx_session_create(model, &so, &s) == SDX_OK);
    sdx_stats st;
    REQUIRE(sdx_runtime_stats(rt, &st, 0) == SDX_OK);
    CHECK(st.state_bytes == plan.state_bytes && st.activations_bytes == plan.activations_bytes);
    REQUIRE(sdx_session_prefill(s, prompt.data(), prompt.size()) == SDX_OK);
    sdx_generate_options go;
    sdx_generate_options_init(&go);
    go.max_tokens = kTokens;
    auto& text = texts.emplace_back();
    go.user = &text;
    go.on_token = [](int32_t token, void* user) -> int {
      static_cast<std::vector<int32_t>*>(user)->push_back(token);
      return SDX_TOKEN_GO_ON;
    };
    REQUIRE(sdx_session_generate(s, &go, nullptr, nullptr) == SDX_OK);
    uint64_t passes = 1;
    uint64_t tried = 1;
    uint64_t right = 1;
    CHECK(sdx_session_drafts(s, &passes, &tried, nullptr) == SDX_ERR_INVALID_ARGUMENT);
    CHECK(sdx_session_drafts(nullptr, &passes, &tried, &right) == SDX_ERR_INVALID_ARGUMENT);
    REQUIRE(sdx_session_drafts(s, &passes, &tried, &right) == SDX_OK);
    if (flags == 0) {
      CHECK(passes == 0 && tried == 0 && right == 0);
    } else {
      CHECK(tried >= right && right > 0 && passes < kTokens);
    }
    sdx_session_destroy(s);
  }
  CHECK(texts[0].size() == kTokens);
  CHECK(texts[0] == texts[1]);
  sdx_model_destroy(model);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: the state of a session with recurrent layers goes to another one") {
  TinyConfig c;
  c.mixers = {"kda", "gated_mla"};
  const auto path = sydrix::test::write_tiny_model(c, "capi_carry.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  REQUIRE(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  const auto load_st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  if (load_st == SDX_ERR_UNSUPPORTED) {  // no metallib; any other error is a real failure
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  REQUIRE(load_st == SDX_OK);
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 128;
  sdx_session* a = nullptr;
  sdx_session* b = nullptr;
  REQUIRE(sdx_session_create(model, &so, &a) == SDX_OK);
  REQUIRE(sdx_session_create(model, &so, &b) == SDX_OK);

  const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  constexpr size_t kStored = 9;  // one is left to prefill
  REQUIRE(sdx_session_prefill(a, tokens.data(), kStored) == SDX_OK);
  uint64_t per_token = 0;
  uint64_t layout = 0;
  uint64_t carry = 0;
  uint32_t window = 0;
  CHECK(sdx_session_state_info(a, &per_token, &layout, &window, nullptr) ==
        SDX_ERR_INVALID_ARGUMENT);
  REQUIRE(sdx_session_state_info(a, &per_token, &layout, &window, &carry) == SDX_OK);
  REQUIRE(per_token > 0 && carry > 0);

  std::vector<std::byte> state(kStored * per_token);
  std::vector<std::byte> recurrent(carry);
  int32_t whole = 0;
  size_t kept = 0;
  REQUIRE(sdx_session_state_export(a, 0, kStored, state.data(), state.size(), &whole) == SDX_OK);
  CHECK(sdx_session_kept(a, kStored, &kept) == SDX_OK && kept == kStored);
  CHECK(sdx_session_kept(a, kStored, nullptr) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_carry_export(a, kStored, 0, nullptr, carry) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_carry_export(a, kStored, 1, recurrent.data(), carry) ==
        SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_carry_export(a, kStored, UINT64_MAX, recurrent.data(), carry) ==
        SDX_ERR_INVALID_ARGUMENT);
  REQUIRE(sdx_session_carry_export(a, kStored, 0, recurrent.data(), carry) == SDX_OK);

  CHECK(sdx_session_carry_import(b, 0, recurrent.data(), carry) == SDX_ERR_INVALID_ARGUMENT);
  REQUIRE(sdx_session_state_import(b, tokens.data(), kStored, state.data(), state.size(), whole) ==
          SDX_OK);
  const int32_t* next = tokens.data() + kStored;
  CHECK(sdx_session_prefill(b, next, 1) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_carry_import(b, 0, nullptr, carry) == SDX_ERR_INVALID_ARGUMENT);
  REQUIRE(sdx_session_carry_import(b, 0, recurrent.data(), carry) == SDX_OK);
  for (sdx_session* s : {a, b}) {
    REQUIRE(sdx_session_prefill(s, next, 1) == SDX_OK);
  }
  for (int i = 0; i < 8; ++i) {
    int32_t from_a = -1;
    int32_t from_b = -2;
    CHECK(sdx_session_decode(a, nullptr, nullptr, 0, &from_a) == SDX_OK);
    CHECK(sdx_session_decode(b, nullptr, nullptr, 0, &from_b) == SDX_OK);
    CHECK(from_a == from_b);
  }
  sdx_session_destroy(b);
  sdx_session_destroy(a);
  sdx_model_destroy(model);
  sdx_runtime_destroy(rt);
}
