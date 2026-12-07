/*
 * Sydrix_RT public C ABI — the ONLY boundary between the C++ engine and any other language.
 * Spec: docs/specs/c-abi.md. Unstable until the end of P1 (SDX_ABI_VERSION will be bumped on change).
 *
 * Rules: no exceptions cross this boundary; all objects are opaque handles; every struct passed in
 * or out starts with `struct_size` so it can grow without breaking callers.
 */
#ifndef SYDRIX_SYDRIX_H
#define SYDRIX_SYDRIX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SDX_ABI_VERSION 1u

typedef enum sdx_status {
  SDX_OK = 0,
  SDX_ERR_INVALID_ARGUMENT = 1,
  SDX_ERR_IO = 2,
  SDX_ERR_FORMAT = 3,
  SDX_ERR_UNSUPPORTED = 4,
  SDX_ERR_DEVICE = 5,
  SDX_ERR_INTERNAL = 6,
} sdx_status;

/* Resource profile, see docs/dev/development-plan.md §6. Fixed at runtime creation. */
typedef enum sdx_profile {
  SDX_PROFILE_DEDICATED = 0,
  SDX_PROFILE_COMPANION = 1,
} sdx_profile;

/* Bit flags for compute units. */
#define SDX_UNIT_CPU (1u << 0)
#define SDX_UNIT_GPU (1u << 1)
#define SDX_UNIT_ANE (1u << 2)
#define SDX_UNIT_ALL (SDX_UNIT_CPU | SDX_UNIT_GPU | SDX_UNIT_ANE)

typedef struct sdx_runtime sdx_runtime;

typedef struct sdx_runtime_config {
  uint32_t struct_size;
  sdx_profile profile;
  uint32_t allowed_units;     /* SDX_UNIT_* mask; units not present on the machine are ignored */
  const char* metallib_path;  /* NULL = built-in default path */
} sdx_runtime_config;

typedef struct sdx_device_info {
  uint32_t struct_size;
  char gpu_name[64];
  uint64_t unified_memory_bytes;
  uint64_t gpu_recommended_working_set_bytes;
  uint32_t cpu_performance_cores;
  uint32_t cpu_efficiency_cores;
  uint32_t ane_cores;        /* 0 if the Neural Engine is not reachable through Core ML */
  uint32_t available_units;  /* SDX_UNIT_* mask, intersected with allowed_units */
} sdx_device_info;

typedef struct sdx_file_info {
  uint32_t struct_size;
  uint32_t format_version;
  uint64_t header_bytes; /* length of the JSON header */
  uint64_t data_offset;  /* 64 KiB aligned start of the tensor data blob */
  uint64_t file_bytes;
} sdx_file_info;

uint32_t sdx_abi_version(void);
const char* sdx_version_string(void);

/* Fills defaults (dedicated profile, all units, default metallib). */
void sdx_runtime_config_init(sdx_runtime_config* config);
sdx_status sdx_runtime_create(const sdx_runtime_config* config, sdx_runtime** out_runtime);
void sdx_runtime_destroy(sdx_runtime* runtime);
sdx_status sdx_runtime_device_info(const sdx_runtime* runtime, sdx_device_info* out_info);

/* Runs a tiny GPU kernel and checks the result. SDX_ERR_UNSUPPORTED if no metallib is available. */
sdx_status sdx_runtime_selftest(sdx_runtime* runtime);

/* Validates the fixed-size preamble of a .sdx file (docs/specs/sdx-format.md). */
sdx_status sdx_file_inspect(const char* path, sdx_file_info* out_info);

/* Message for the last non-OK status returned on the calling thread. Never NULL. */
const char* sdx_last_error(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SYDRIX_SYDRIX_H */
