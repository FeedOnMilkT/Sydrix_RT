// C ABI implementation. Converts Status into sdx_status + thread-local message; never throws.
#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "core/clock.hpp"
#include "core/log.hpp"
#include "format/sdx_file.hpp"
#include "runtime/memory_estimate.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "sydrix/sydrix.h"

#ifndef SYDRIX_DEFAULT_METALLIB
#define SYDRIX_DEFAULT_METALLIB ""
#endif
#ifndef SYDRIX_VERSION_STRING
#define SYDRIX_VERSION_STRING "0.0.0"
#endif

struct sdx_runtime {
  std::unique_ptr<sydrix::runtime::Runtime> impl;
};

struct sdx_model {
  std::unique_ptr<sydrix::runtime::Model> impl;
};

struct sdx_session {
  std::unique_ptr<sydrix::runtime::Session> impl;
};

// Layouts mirrored by crates/sydrix-sys (its tests assert the same sizes).
static_assert(sizeof(sdx_runtime_config) == 40);
static_assert(sizeof(sdx_device_info) == 104);
static_assert(sizeof(sdx_host_policy) == 12);
static_assert(sizeof(sdx_file_info) == 32);
static_assert(sizeof(sdx_load_options) == 24);
static_assert(sizeof(sdx_model_info) == 160);
static_assert(sizeof(sdx_session_options) == 16);
static_assert(sizeof(sdx_sampling) == 32);
static_assert(sizeof(sdx_memory_plan) == 104);
static_assert(sizeof(sdx_pacing) == 24);
static_assert(sizeof(sdx_stats) == 248);
static_assert(sizeof(sdx_generate_options) == 64);

namespace {

thread_local std::string g_last_error;

sdx_status report(const sydrix::Status& status) {
  if (status.is_ok()) {
    return SDX_OK;
  }
  g_last_error = status.message();
  return static_cast<sdx_status>(status.code());
}

sdx_status invalid(const char* what) {
  g_last_error = what;
  return SDX_ERR_INVALID_ARGUMENT;
}

// Every entry point that can reach C++ code runs through here: no exception crosses the ABI.
template <typename Body>
sdx_status guarded(const char* fn, Body&& body) noexcept {
  try {
    return body();
  } catch (const std::exception& e) {
    g_last_error = std::string(fn) + ": " + e.what();
  } catch (...) {
    g_last_error = std::string(fn) + ": unknown exception";
  }
  return SDX_ERR_INTERNAL;
}

// Copies a caller-provided input struct, honouring a smaller struct_size from an older caller:
// fields past struct_size keep the engine defaults in `out`.
template <typename T>
bool read_struct(const T* in, T& out) {
  if (in->struct_size < sizeof(uint32_t) * 2) {
    return false;
  }
  const size_t n = std::min<size_t>(in->struct_size, sizeof(T));
  std::memcpy(&out, in, n);
  out.struct_size = sizeof(T);
  return true;
}

sydrix::sampling::SamplingParams to_params(const sdx_sampling& s) {
  sydrix::sampling::SamplingParams p;
  p.temperature = s.temperature;
  p.top_p = s.top_p;
  p.top_k = s.top_k;
  p.min_p = s.min_p;
  p.repetition_penalty = s.repetition_penalty;
  p.seed = s.seed;
  return p;
}

sydrix::runtime::SessionOptions to_session_options(const sdx_session_options& o) {
  sydrix::runtime::SessionOptions so;
  so.max_context = o.max_context;
  so.kv_dtype = static_cast<sydrix::runtime::KvDtype>(o.kv_dtype);
  so.allow_clamp_context = (o.flags & SDX_SESSION_CLAMP_CONTEXT) != 0;
  so.drafts = (o.flags & SDX_SESSION_DRAFTS) != 0;
  return so;
}

// The options as read_struct left them: caller's values over the defaults. kInvalidArgument for
// values the engine does not know.
sydrix::Result<sydrix::runtime::LoadOptions> to_load_options(const sdx_load_options& o) {
  sydrix::runtime::LoadOptions lo;
  lo.verify_checksums = (o.flags & SDX_LOAD_VERIFY_CHECKSUMS) != 0;
  lo.draft_head = (o.flags & SDX_LOAD_DRAFT_HEAD) != 0;
  if (o.calib_dir != nullptr) {
    lo.calib_dir = o.calib_dir;
  }
  switch (o.ane_weights) {
    case SDX_ANE_DEFAULT:
    case SDX_ANE_INT8:
      lo.ane_weight_bits = 8;
      break;
    case SDX_ANE_OFF:
      lo.ane_weight_bits = 0;
      break;
    default:
      return sydrix::Status(sydrix::Code::kInvalidArgument, "unknown ane_weights");
  }
  return lo;
}

// Adapts the C callback to the engine's TokenCallback.
struct TokenSink {
  sdx_token_fn fn;
  void* user;
};

sydrix::runtime::Verdict call_token_sink(void* sink, int32_t token) {
  using sydrix::runtime::Verdict;
  const auto* s = static_cast<const TokenSink*>(sink);
  switch (s->fn(token, s->user)) {
    case SDX_TOKEN_GO_ON:
      return Verdict::kGoOn;
    case SDX_TOKEN_REFUSE:
      return Verdict::kRefuse;
    default:
      return Verdict::kStop;
  }
}

}  // namespace

extern "C" {

uint32_t sdx_abi_version(void) { return SDX_ABI_VERSION; }

const char* sdx_version_string(void) { return SYDRIX_VERSION_STRING; }

const char* sdx_chip_id(void) {
  static const std::string id = []() noexcept -> std::string {
    try {
      return sydrix::runtime::chip_id();
    } catch (...) {
      return {};
    }
  }();
  return id.c_str();
}

const char* sdx_last_error(void) { return g_last_error.c_str(); }

void sdx_runtime_config_init(sdx_runtime_config* config) {
  if (config == nullptr) {
    return;
  }
  *config = sdx_runtime_config{};
  config->struct_size = sizeof(sdx_runtime_config);
  config->profile = SDX_PROFILE_DEDICATED;
  config->allowed_units = SDX_UNIT_ALL;
  config->metallib_path = nullptr;
  config->memory_wait_seconds = 0;
  config->min_headroom_mib = 0;
  config->squeeze_mib = 0;
}

sdx_status sdx_runtime_create(const sdx_runtime_config* config, sdx_runtime** out_runtime) {
  return guarded("sdx_runtime_create", [&]() -> sdx_status {
    if (config == nullptr || out_runtime == nullptr) {
      return invalid("sdx_runtime_create: null argument");
    }
    sdx_runtime_config in;
    sdx_runtime_config_init(&in);
    if (!read_struct(config, in)) {
      return invalid("sdx_runtime_create: struct_size too small (call sdx_runtime_config_init)");
    }
    sydrix::runtime::RuntimeConfig cfg;
    cfg.profile = in.profile == SDX_PROFILE_COMPANION ? sydrix::resource::Profile::kCompanion
                                                      : sydrix::resource::Profile::kDedicated;
    cfg.allowed_units = in.allowed_units;
    cfg.metallib_path = in.metallib_path != nullptr ? in.metallib_path : SYDRIX_DEFAULT_METALLIB;
    cfg.memory_wait_seconds = in.memory_wait_seconds;
    cfg.min_headroom_mib = in.min_headroom_mib;
    cfg.squeeze_mib = in.squeeze_mib;

    auto rt = sydrix::runtime::Runtime::create(cfg);
    if (!rt.is_ok()) {
      return report(rt.status());
    }
    *out_runtime = new sdx_runtime{std::move(rt.value())};
    return SDX_OK;
  });
}

void sdx_runtime_destroy(sdx_runtime* runtime) { delete runtime; }

sdx_status sdx_runtime_device_info(const sdx_runtime* runtime, sdx_device_info* out_info) {
  return guarded("sdx_runtime_device_info", [&]() -> sdx_status {
    if (runtime == nullptr || out_info == nullptr) {
      return invalid("sdx_runtime_device_info: null argument");
    }
    const auto& info = runtime->impl->device_info();
    *out_info = sdx_device_info{};
    out_info->struct_size = sizeof(sdx_device_info);
    const auto n = std::min(info.gpu_name.size(), sizeof(out_info->gpu_name) - 1);
    std::memcpy(out_info->gpu_name, info.gpu_name.data(), n);
    out_info->unified_memory_bytes = info.unified_memory_bytes;
    out_info->gpu_recommended_working_set_bytes = info.gpu_recommended_working_set_bytes;
    out_info->cpu_performance_cores = info.cpu_performance_cores;
    out_info->cpu_efficiency_cores = info.cpu_efficiency_cores;
    out_info->ane_cores = info.ane_cores;
    out_info->available_units = info.available_units;
    return SDX_OK;
  });
}

sdx_status sdx_runtime_host_policy(const sdx_runtime* runtime, sdx_host_policy* out_policy) {
  return guarded("sdx_runtime_host_policy", [&]() -> sdx_status {
    if (runtime == nullptr || out_policy == nullptr) {
      return invalid("sdx_runtime_host_policy: null argument");
    }
    const auto& policy = runtime->impl->policy();
    *out_policy = {.struct_size = sizeof(sdx_host_policy),
                   .release_model_on_pressure = policy.release_model_on_pressure ? 1U : 0U,
                   .idle_release_seconds = policy.idle_release_s};
    return SDX_OK;
  });
}

sdx_status sdx_runtime_selftest(sdx_runtime* runtime) {
  return guarded("sdx_runtime_selftest", [&]() -> sdx_status {
    if (runtime == nullptr) {
      return invalid("sdx_runtime_selftest: null runtime");
    }
    return report(runtime->impl->selftest());
  });
}

sdx_status sdx_file_inspect(const char* path, sdx_file_info* out_info) {
  return guarded("sdx_file_inspect", [&]() -> sdx_status {
    if (path == nullptr || out_info == nullptr) {
      return invalid("sdx_file_inspect: null argument");
    }
    auto info = sydrix::format::inspect_sdx(path);
    if (!info.is_ok()) {
      return report(info.status());
    }
    *out_info = sdx_file_info{};
    out_info->struct_size = sizeof(sdx_file_info);
    out_info->format_version = info.value().format_version;
    out_info->header_bytes = info.value().header_bytes;
    out_info->data_offset = info.value().data_offset;
    out_info->file_bytes = info.value().file_bytes;
    return SDX_OK;
  });
}

void sdx_set_log_callback(sdx_log_fn fn, void* user, sdx_log_level min_level) {
  sydrix::log::set_sink(reinterpret_cast<sydrix::log::Sink>(fn), user,
                        static_cast<sydrix::log::Level>(min_level));
}

void sdx_load_options_init(sdx_load_options* options) {
  if (options == nullptr) {
    return;
  }
  *options = sdx_load_options{};
  options->struct_size = sizeof(sdx_load_options);
}

sdx_status sdx_model_load(sdx_runtime* runtime, const char* sdx_path,
                          const sdx_load_options* options, sdx_model** out_model) {
  return guarded("sdx_model_load", [&]() -> sdx_status {
    if (runtime == nullptr || sdx_path == nullptr || out_model == nullptr) {
      return invalid("sdx_model_load: null argument");
    }
    sdx_load_options opts;
    sdx_load_options_init(&opts);
    if (options != nullptr && !read_struct(options, opts)) {
      return invalid("sdx_model_load: struct_size too small (call sdx_load_options_init)");
    }
    auto lo = to_load_options(opts);
    if (!lo.is_ok()) {
      return invalid("sdx_model_load: unknown ane_weights");
    }
    auto model = sydrix::runtime::Model::load(*runtime->impl, sdx_path, lo.value());
    if (!model.is_ok()) {
      return report(model.status());
    }
    *out_model = new sdx_model{std::move(model.value())};
    return SDX_OK;
  });
}

void sdx_model_destroy(sdx_model* model) { delete model; }

sdx_status sdx_model_info_get(const sdx_model* model, sdx_model_info* out_info) {
  return guarded("sdx_model_info_get", [&]() -> sdx_status {
    if (model == nullptr || out_info == nullptr) {
      return invalid("sdx_model_info_get: null argument");
    }
    const auto& m = *model->impl;
    *out_info = sdx_model_info{};
    out_info->struct_size = sizeof(sdx_model_info);
    const auto n = std::min(m.model_id().size(), sizeof(out_info->model_id) - 1);
    std::memcpy(out_info->model_id, m.model_id().data(), n);
    out_info->vocab_size = m.plan().arch.vocab_size;
    out_info->n_layers = m.plan().arch.n_layers;
    out_info->context_length = m.plan().arch.context_length;
    out_info->placed_units = m.placed_units();
    out_info->weight_bytes = m.weight_bytes();
    return SDX_OK;
  });
}

void sdx_sampling_init(sdx_sampling* sampling) {
  if (sampling == nullptr) {
    return;
  }
  *sampling = sdx_sampling{};
  sampling->struct_size = sizeof(sdx_sampling);
  sampling->temperature = 0.0F;
  sampling->top_p = 1.0F;
  sampling->top_k = 0;
  sampling->min_p = 0.0F;
  sampling->repetition_penalty = 1.0F;
  sampling->seed = 0;
}

sdx_status sdx_sampling_check(const sdx_sampling* sampling) {
  return guarded("sdx_sampling_check", [&]() -> sdx_status {
    sdx_sampling s;
    sdx_sampling_init(&s);
    if (sampling == nullptr || !read_struct(sampling, s)) {
      return invalid("sdx_sampling_check: null or struct_size too small (call sdx_sampling_init)");
    }
    return report(sydrix::sampling::validate(to_params(s)));
  });
}

void sdx_session_options_init(sdx_session_options* options) {
  if (options == nullptr) {
    return;
  }
  *options = sdx_session_options{};
  options->struct_size = sizeof(sdx_session_options);
  options->max_context = 0;
  options->kv_dtype = SDX_KV_DEFAULT;
  options->flags = 0;
}

sdx_status sdx_session_create(sdx_model* model, const sdx_session_options* options,
                              sdx_session** out_session) {
  return guarded("sdx_session_create", [&]() -> sdx_status {
    if (model == nullptr || out_session == nullptr) {
      return invalid("sdx_session_create: null argument");
    }
    sdx_session_options opts;
    sdx_session_options_init(&opts);
    if (options != nullptr && !read_struct(options, opts)) {
      return invalid("sdx_session_create: struct_size too small (call sdx_session_options_init)");
    }
    if (opts.kv_dtype > SDX_KV_Q8) {
      return invalid("sdx_session_create: unknown kv_dtype");
    }
    auto session = sydrix::runtime::Session::create(*model->impl, to_session_options(opts));
    if (!session.is_ok()) {
      return report(session.status());
    }
    *out_session = new sdx_session{std::move(session.value())};
    return SDX_OK;
  });
}

void sdx_session_destroy(sdx_session* session) { delete session; }

sdx_status sdx_session_prefill(sdx_session* session, const int32_t* tokens, size_t n_tokens) {
  return guarded("sdx_session_prefill", [&]() -> sdx_status {
    if (session == nullptr || (tokens == nullptr && n_tokens != 0)) {
      return invalid("sdx_session_prefill: null argument");
    }
    return report(session->impl->prefill(std::span<const int32_t>(tokens, n_tokens)));
  });
}

sdx_status sdx_session_prefill_while(sdx_session* session, const int32_t* tokens, size_t n_tokens,
                                     sdx_go_on_fn go_on, void* user, size_t* out_n_tokens) {
  if (out_n_tokens != nullptr) {
    *out_n_tokens = 0;
  }
  return guarded("sdx_session_prefill_while", [&]() -> sdx_status {
    if (session == nullptr || (tokens == nullptr && n_tokens != 0) || out_n_tokens == nullptr) {
      return invalid("sdx_session_prefill_while: null argument");
    }
    struct Asked {
      sdx_go_on_fn go_on;
      void* user;
    } asked{go_on, user};
    sydrix::runtime::GoOn ask;
    if (go_on != nullptr) {
      ask = {[](void* p) {
               const auto* a = static_cast<const Asked*>(p);
               return a->go_on(a->user) != 0;
             },
             &asked};
    }
    auto& s = *session->impl;
    const size_t before = s.n_tokens();
    const auto status = s.prefill(std::span<const int32_t>(tokens, n_tokens), ask);
    // At L3 the engine has released the state, and nothing is left of what was there before either.
    *out_n_tokens = s.n_tokens() > before ? s.n_tokens() - before : 0;
    return report(status);
  });
}

sdx_status sdx_session_decode(sdx_session* session, const sdx_sampling* sampling,
                              const uint32_t* allowed_mask, size_t mask_words, int32_t* out_token) {
  return guarded("sdx_session_decode", [&]() -> sdx_status {
    if (session == nullptr || out_token == nullptr) {
      return invalid("sdx_session_decode: null argument");
    }
    sdx_sampling s;
    sdx_sampling_init(&s);
    if (sampling != nullptr && !read_struct(sampling, s)) {
      return invalid("sdx_session_decode: struct_size too small (call sdx_sampling_init)");
    }
    std::span<const uint32_t> mask;
    if (allowed_mask != nullptr) {
      mask = std::span<const uint32_t>(allowed_mask, mask_words);
    }
    auto token = session->impl->decode(to_params(s), mask);
    if (!token.is_ok()) {
      return report(token.status());
    }
    *out_token = token.value();
    return SDX_OK;
  });
}

void sdx_generate_options_init(sdx_generate_options* options) {
  if (options == nullptr) {
    return;
  }
  *options = sdx_generate_options{};
  options->struct_size = sizeof(sdx_generate_options);
  options->max_tokens = UINT32_MAX;
}

sdx_status sdx_session_generate(sdx_session* session, const sdx_generate_options* options,
                                uint32_t* out_n_tokens, sdx_finish_reason* out_reason) {
  if (out_n_tokens != nullptr) {
    *out_n_tokens = 0;
  }
  if (out_reason != nullptr) {
    *out_reason = SDX_FINISH_MAX_TOKENS;
  }
  return guarded("sdx_session_generate", [&]() -> sdx_status {
    if (session == nullptr || options == nullptr) {
      return invalid("sdx_session_generate: null argument");
    }
    sdx_generate_options opts;
    sdx_generate_options_init(&opts);
    if (!read_struct(options, opts)) {
      return invalid(
          "sdx_session_generate: struct_size too small (call sdx_generate_options_init)");
    }
    if (opts.stop_tokens == nullptr && opts.n_stop_tokens != 0) {
      return invalid("sdx_session_generate: stop_tokens is NULL but n_stop_tokens is not 0");
    }
    sdx_sampling sampling;
    sdx_sampling_init(&sampling);
    if (opts.sampling != nullptr && !read_struct(opts.sampling, sampling)) {
      return invalid(
          "sdx_session_generate: sampling struct_size too small (call sdx_sampling_init)");
    }
    sydrix::runtime::GenerateOptions go;
    go.sampling = to_params(sampling);
    go.max_tokens = opts.max_tokens;
    if (opts.n_stop_tokens != 0) {
      go.stop_tokens = std::span<const int32_t>(opts.stop_tokens, opts.n_stop_tokens);
    }
    if (opts.first_mask != nullptr) {
      go.first_mask = std::span<const uint32_t>(opts.first_mask, opts.first_mask_words);
    }
    TokenSink sink{opts.on_token, opts.user};
    const sydrix::runtime::TokenCallback callback =
        opts.on_token != nullptr ? sydrix::runtime::TokenCallback(call_token_sink, &sink)
                                 : sydrix::runtime::TokenCallback();
    sydrix::runtime::GenerateResult result;
    const auto status = session->impl->generate(go, callback, result);
    if (out_n_tokens != nullptr) {
      *out_n_tokens = result.n_tokens;
    }
    if (out_reason != nullptr) {
      *out_reason = static_cast<sdx_finish_reason>(result.reason);
    }
    return report(status);
  });
}

sdx_status sdx_session_truncate(sdx_session* session, size_t keep_tokens, size_t* out_kept) {
  return guarded("sdx_session_truncate", [&]() -> sdx_status {
    if (session == nullptr || out_kept == nullptr) {
      return invalid("sdx_session_truncate: null argument");
    }
    const auto kept = session->impl->truncate(keep_tokens);
    if (!kept.is_ok()) {
      return report(kept.status());
    }
    *out_kept = kept.value();
    return SDX_OK;
  });
}

sdx_status sdx_session_kept(const sdx_session* session, size_t keep_tokens, size_t* out_kept) {
  return guarded("sdx_session_kept", [&]() -> sdx_status {
    if (session == nullptr || out_kept == nullptr) {
      return invalid("sdx_session_kept: null argument");
    }
    *out_kept = session->impl->kept(keep_tokens);
    return SDX_OK;
  });
}

size_t sdx_session_n_tokens(const sdx_session* session) {
  return session == nullptr ? 0 : session->impl->n_tokens();
}

size_t sdx_session_max_context(const sdx_session* session) {
  return session == nullptr ? 0 : session->impl->max_context();
}

sdx_status sdx_session_drafts(const sdx_session* session, uint64_t* out_passes, uint64_t* out_tried,
                              uint64_t* out_right) {
  return guarded("sdx_session_drafts", [&]() -> sdx_status {
    if (session == nullptr || out_passes == nullptr || out_tried == nullptr ||
        out_right == nullptr) {
      return invalid("sdx_session_drafts: null argument");
    }
    const sydrix::runtime::DraftStats& stats = session->impl->draft_stats();
    *out_passes = stats.passes;
    *out_tried = stats.tried;
    *out_right = stats.right;
    return SDX_OK;
  });
}

sdx_status sdx_session_state_info(const sdx_session* session, uint64_t* out_bytes_per_token,
                                  uint64_t* out_layout_id, uint32_t* out_window,
                                  uint64_t* out_carry_bytes) {
  return guarded("sdx_session_state_info", [&]() -> sdx_status {
    if (session == nullptr || out_bytes_per_token == nullptr || out_layout_id == nullptr ||
        out_window == nullptr || out_carry_bytes == nullptr) {
      return invalid("sdx_session_state_info: null argument");
    }
    const auto info = session->impl->state_info();
    *out_bytes_per_token = info.bytes_per_token;
    *out_layout_id = info.layout_id;
    *out_window = info.window;
    *out_carry_bytes = info.carry_bytes;
    return SDX_OK;
  });
}

sdx_status sdx_session_state_export(const sdx_session* session, size_t first, size_t n, void* dst,
                                    size_t dst_bytes, int32_t* out_whole) {
  return guarded("sdx_session_state_export", [&]() -> sdx_status {
    if (session == nullptr || out_whole == nullptr || (dst == nullptr && dst_bytes != 0)) {
      return invalid("sdx_session_state_export: null argument");
    }
    const auto whole =
        session->impl->export_state(first, n, {static_cast<std::byte*>(dst), dst_bytes});
    if (!whole.is_ok()) {
      return report(whole.status());
    }
    *out_whole = whole.value() ? 1 : 0;
    return SDX_OK;
  });
}

sdx_status sdx_session_state_import(sdx_session* session, const int32_t* tokens, size_t n,
                                    const void* src, size_t src_bytes, int32_t whole) {
  return guarded("sdx_session_state_import", [&]() -> sdx_status {
    if (session == nullptr || (n != 0 && (tokens == nullptr || src == nullptr))) {
      return invalid("sdx_session_state_import: null argument");
    }
    return report(session->impl->import_state(
        {tokens, n}, {static_cast<const std::byte*>(src), src_bytes}, whole != 0));
  });
}

sdx_status sdx_session_carry_export(const sdx_session* session, size_t n_tokens, uint64_t offset,
                                    void* dst, size_t bytes) {
  return guarded("sdx_session_carry_export", [&]() -> sdx_status {
    if (session == nullptr || dst == nullptr) {
      return invalid("sdx_session_carry_export: null argument");
    }
    return report(
        session->impl->export_carry(n_tokens, offset, {static_cast<std::byte*>(dst), bytes}));
  });
}

sdx_status sdx_session_carry_import(sdx_session* session, uint64_t offset, const void* src,
                                    size_t bytes) {
  return guarded("sdx_session_carry_import", [&]() -> sdx_status {
    if (session == nullptr || src == nullptr) {
      return invalid("sdx_session_carry_import: null argument");
    }
    return report(
        session->impl->import_carry(offset, {static_cast<const std::byte*>(src), bytes}));
  });
}

sdx_status sdx_session_release(sdx_session* session) {
  return guarded("sdx_session_release", [&]() -> sdx_status {
    if (session == nullptr) {
      return invalid("sdx_session_release: null argument");
    }
    session->impl->release_state();
    return SDX_OK;
  });
}

void sdx_memory_plan_init(sdx_memory_plan* plan) {
  if (plan == nullptr) {
    return;
  }
  *plan = sdx_memory_plan{};
  plan->struct_size = sizeof(sdx_memory_plan);
}

sdx_status sdx_memory_estimate(const sdx_runtime* runtime, const char* sdx_path,
                               const sdx_load_options* load_options,
                               const sdx_session_options* options, sdx_memory_plan* out_plan) {
  return guarded("sdx_memory_estimate", [&]() -> sdx_status {
    if (runtime == nullptr || sdx_path == nullptr || out_plan == nullptr) {
      return invalid("sdx_memory_estimate: null argument");
    }
    sdx_load_options load;
    sdx_load_options_init(&load);
    if (load_options != nullptr && !read_struct(load_options, load)) {
      return invalid("sdx_memory_estimate: struct_size too small (call sdx_load_options_init)");
    }
    const auto lo = to_load_options(load);
    if (!lo.is_ok()) {
      return invalid("sdx_memory_estimate: unknown ane_weights");
    }
    sdx_session_options opts;
    sdx_session_options_init(&opts);
    if (options != nullptr && !read_struct(options, opts)) {
      return invalid("sdx_memory_estimate: struct_size too small (call sdx_session_options_init)");
    }
    const auto est = sydrix::runtime::estimate_memory(*runtime->impl, sdx_path, lo.value(),
                                                      to_session_options(opts));
    if (!est.is_ok()) {
      return report(est.status());
    }
    const auto& e = est.value();
    *out_plan = sdx_memory_plan{};
    out_plan->struct_size = sizeof(sdx_memory_plan);
    out_plan->max_context = e.max_context;
    out_plan->fit_context = e.fit_context;
    out_plan->model_context_length = e.model_context_length;
    out_plan->weight_bytes = e.weight_bytes;
    out_plan->state_bytes = e.state_bytes;
    out_plan->state_bytes_per_token = e.state_bytes_per_token;
    out_plan->activations_bytes = e.activations_bytes;
    out_plan->total_bytes = e.total_bytes;
    out_plan->available_bytes = e.admission.available;
    out_plan->profile_budget_bytes = e.admission.profile_budget;
    out_plan->system_reclaimable_bytes = e.admission.system_reclaimable;
    out_plan->headroom_bytes = e.admission.headroom;
    out_plan->fits = e.fits ? 1U : 0U;
    out_plan->pressure_level = static_cast<uint32_t>(e.admission.pressure);
    out_plan->neural_engine_bytes = e.neural_engine_bytes;
    return SDX_OK;
  });
}

void sdx_pacing_init(sdx_pacing* pacing) {
  if (pacing == nullptr) {
    return;
  }
  *pacing = sdx_pacing{};
  pacing->struct_size = sizeof(sdx_pacing);
}

sdx_status sdx_runtime_set_pacing(sdx_runtime* runtime, const sdx_pacing* pacing) {
  return guarded("sdx_runtime_set_pacing", [&]() -> sdx_status {
    if (runtime == nullptr || pacing == nullptr) {
      return invalid("sdx_runtime_set_pacing: null argument");
    }
    sdx_pacing p;
    sdx_pacing_init(&p);
    if (!read_struct(pacing, p)) {
      return invalid("sdx_runtime_set_pacing: struct_size too small (call sdx_pacing_init)");
    }
    if (p.gpu_duty_cycle_pct > 100) {
      return invalid("sdx_runtime_set_pacing: gpu_duty_cycle_pct must be in [0, 100]");
    }
    sydrix::runtime::Pacing pc;
    pc.max_command_buffer_us = p.max_command_buffer_us;
    pc.gpu_duty_cycle_pct = p.gpu_duty_cycle_pct;
    pc.memory_budget_bytes = p.memory_budget_bytes;
    runtime->impl->set_pacing(pc);
    return SDX_OK;
  });
}

sdx_status sdx_runtime_stats(const sdx_runtime* runtime, sdx_stats* out_stats, int reset) {
  return guarded("sdx_runtime_stats", [&]() -> sdx_status {
    if (runtime == nullptr || out_stats == nullptr) {
      return invalid("sdx_runtime_stats: null argument");
    }
    auto& rt = *runtime->impl;
    const auto& st = rt.stats();
    const auto usage = rt.memory().usage();
    const auto av = rt.memory().admission_view();
    *out_stats = sdx_stats{};
    out_stats->struct_size = sizeof(sdx_stats);
    out_stats->prefill_tokens = st.prefill_tokens;
    out_stats->decode_tokens = st.decode_tokens;
    out_stats->prefill_seconds = st.prefill_seconds;
    out_stats->decode_seconds = st.decode_seconds;
    out_stats->resident_bytes = usage.total;
    const double wall = sydrix::core::monotonic_seconds() - st.since;
    const auto busy = [&](double s) { return wall > 0.0 ? std::min(1.0, s / wall) : 0.0; };
    out_stats->unit_busy_fraction[1] = busy(st.gpu_seconds);
    out_stats->unit_busy_fraction[2] = busy(st.ane_seconds);
    out_stats->weights_bytes = usage.of(sydrix::resource::MemCategory::kWeights);
    out_stats->state_bytes = usage.of(sydrix::resource::MemCategory::kState);
    out_stats->activations_bytes = usage.of(sydrix::resource::MemCategory::kActivations);
    out_stats->neural_engine_bytes = usage.of(sydrix::resource::MemCategory::kNeuralEngine);
    out_stats->peak_resident_bytes = usage.peak;
    out_stats->memory_budget_bytes = av.profile_budget;
    out_stats->available_bytes = av.available;
    out_stats->system_reclaimable_bytes = av.system_reclaimable;
    out_stats->headroom_bytes = av.headroom;
    out_stats->swap_used_bytes = av.swap_used;
    const auto wd_state = rt.watchdog().state();
    out_stats->pressure_level = static_cast<uint32_t>(av.pressure);
    out_stats->watchdog_level = static_cast<uint32_t>(wd_state.level);
    std::memcpy(out_stats->watchdog_reason, wd_state.reason, sizeof(out_stats->watchdog_reason));
    out_stats->watchdog_reason[sizeof(out_stats->watchdog_reason) - 1] = '\0';
    out_stats->max_cb_gpu_us = static_cast<uint64_t>(st.max_cb_gpu_seconds * 1e6);
    out_stats->command_buffer_count = st.command_buffer_count;
    out_stats->cb_gap_seconds = st.cb_gap_seconds;
    if (reset != 0) {
      rt.reset_stats();
    }
    return SDX_OK;
  });
}

void sdx_set_memory_callback(sdx_runtime* runtime, sdx_memory_fn fn, void* user) {
  if (runtime == nullptr) {
    return;
  }
  if (fn == nullptr) {
    runtime->impl->watchdog().set_callback({});
    return;
  }
  runtime->impl->watchdog().set_callback([fn, user](sydrix::resource::WatchdogLevel level,
                                                    sydrix::resource::PressureLevel pressure,
                                                    const char* reason) {
    fn(static_cast<sdx_watchdog_level>(level), static_cast<sdx_memory_pressure>(pressure),
       reason != nullptr ? reason : "", user);
  });
}

}  // extern "C"
