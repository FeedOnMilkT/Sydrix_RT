#include <cstring>

#include "sydrix/sydrix.h"
#include "test_harness.hpp"

TEST_CASE("capi: abi version and null-argument handling") {
  CHECK(sdx_abi_version() == SDX_ABI_VERSION);
  CHECK(sdx_runtime_create(nullptr, nullptr) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(std::strlen(sdx_last_error()) > 0);
}

TEST_CASE("capi: runtime reports the three compute units") {
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  CHECK(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  if (rt == nullptr) {
    return;
  }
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
  CHECK(sdx_runtime_create(&cfg, &rt) == SDX_OK);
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
  CHECK(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  const auto st = sdx_runtime_selftest(rt);
  if (st == SDX_ERR_UNSUPPORTED) {
    sdx_runtime_destroy(rt);
    SKIP("metallib not built (Metal toolchain missing?)");
  }
  CHECK(st == SDX_OK);
  sdx_runtime_destroy(rt);
}
