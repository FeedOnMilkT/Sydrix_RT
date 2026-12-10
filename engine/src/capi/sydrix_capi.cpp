// C ABI implementation. Converts Status into sdx_status + thread-local message; never throws.
#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "core/log.hpp"
#include "format/sdx_file.hpp"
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
static_assert(sizeof(sdx_runtime_config) == 24);
static_assert(sizeof(sdx_device_info) == 104);
static_assert(sizeof(sdx_file_info) == 32);
static_assert(sizeof(sdx_load_options) == 16);
static_assert(sizeof(sdx_model_info) == 160);
static_assert(sizeof(sdx_session_options) == 12);
static_assert(sizeof(sdx_sampling) == 32);
static_assert(sizeof(sdx_pacing) == 24);
static_assert(sizeof(sdx_stats) == 72);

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

}  // namespace

extern "C" {

uint32_t sdx_abi_version(void) { return SDX_ABI_VERSION; }

const char* sdx_version_string(void) { return SYDRIX_VERSION_STRING; }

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
}

sdx_status sdx_runtime_create(const sdx_runtime_config* config, sdx_runtime** out_runtime) {
  return guarded("sdx_runtime_create", [&]() -> sdx_status {
    if (config == nullptr || out_runtime == nullptr) {
      return invalid("sdx_runtime_create: null argument");
    }
    if (config->struct_size < sizeof(sdx_runtime_config)) {
      return invalid("sdx_runtime_create: struct_size too small (call sdx_runtime_config_init)");
    }
    sydrix::runtime::RuntimeConfig cfg;
    cfg.profile = config->profile == SDX_PROFILE_COMPANION ? sydrix::runtime::Profile::kCompanion
                                                           : sydrix::runtime::Profile::kDedicated;
    cfg.allowed_units = config->allowed_units;
    cfg.metallib_path =
        config->metallib_path != nullptr ? config->metallib_path : SYDRIX_DEFAULT_METALLIB;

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
    sydrix::runtime::LoadOptions lo;
    lo.verify_checksums = (opts.flags & SDX_LOAD_VERIFY_CHECKSUMS) != 0;
    if (opts.calib_dir != nullptr) {
      lo.calib_dir = opts.calib_dir;
    }
    auto model = sydrix::runtime::Model::load(*runtime->impl, sdx_path, lo);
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

void sdx_session_options_init(sdx_session_options* options) {
  if (options == nullptr) {
    return;
  }
  *options = sdx_session_options{};
  options->struct_size = sizeof(sdx_session_options);
  options->max_context = 0;
  options->kv_dtype = SDX_KV_DEFAULT;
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
    sydrix::runtime::SessionOptions so;
    so.max_context = opts.max_context;
    so.kv_dtype = static_cast<sydrix::runtime::KvDtype>(opts.kv_dtype);
    auto session = sydrix::runtime::Session::create(*model->impl, so);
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

sdx_status sdx_session_truncate(sdx_session* session, size_t keep_tokens) {
  return guarded("sdx_session_truncate", [&]() -> sdx_status {
    if (session == nullptr) {
      return invalid("sdx_session_truncate: null session");
    }
    return report(session->impl->truncate(keep_tokens));
  });
}

size_t sdx_session_n_tokens(const sdx_session* session) {
  return session == nullptr ? 0 : session->impl->n_tokens();
}

void sdx_pacing_init(sdx_pacing* pacing) {
  if (pacing == nullptr) {
    return;
  }
  *pacing = sdx_pacing{};
  pacing->struct_size = sizeof(sdx_pacing);
  pacing->gpu_duty_cycle_pct = 100;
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
    if (p.gpu_duty_cycle_pct == 0 || p.gpu_duty_cycle_pct > 100) {
      return invalid("sdx_runtime_set_pacing: gpu_duty_cycle_pct must be in [1, 100]");
    }
    sydrix::runtime::Pacing pc;
    pc.max_command_buffer_us = p.max_command_buffer_us;
    pc.gpu_duty_cycle_pct = p.gpu_duty_cycle_pct;
    pc.memory_budget_bytes = p.memory_budget_bytes;
    if (pc.max_command_buffer_us == 0 &&
        runtime->impl->profile() == sydrix::runtime::Profile::kCompanion) {
      pc.max_command_buffer_us = 4000;
    }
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
    *out_stats = sdx_stats{};
    out_stats->struct_size = sizeof(sdx_stats);
    out_stats->prefill_tokens = st.prefill_tokens;
    out_stats->decode_tokens = st.decode_tokens;
    out_stats->prefill_seconds = st.prefill_seconds;
    out_stats->decode_seconds = st.decode_seconds;
    out_stats->resident_bytes = rt.resident_bytes();
    const double wall = sydrix::runtime::monotonic_seconds() - st.since;
    out_stats->unit_busy_fraction[1] = wall > 0.0 ? std::min(1.0, st.gpu_seconds / wall) : 0.0;
    if (reset != 0) {
      rt.reset_stats();
    }
    return SDX_OK;
  });
}

}  // extern "C"
