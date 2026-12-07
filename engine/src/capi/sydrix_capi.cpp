// C ABI implementation. Converts Status into sdx_status + thread-local message; never throws.
#include "sydrix/sydrix.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "format/sdx_file.hpp"
#include "runtime/runtime.hpp"

#ifndef SYDRIX_DEFAULT_METALLIB
#define SYDRIX_DEFAULT_METALLIB ""
#endif
#ifndef SYDRIX_VERSION_STRING
#define SYDRIX_VERSION_STRING "0.0.0"
#endif

struct sdx_runtime {
  std::unique_ptr<sydrix::runtime::Runtime> impl;
};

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

}  // extern "C"
