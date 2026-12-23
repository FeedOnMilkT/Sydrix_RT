#pragma once

// The Swift half of the Core AI backend (coreai_bridge.swift): Core AI has no C or Objective-C
// interface, so the C++ side (coreai_graph_set.cpp) reaches it through these plain C functions.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sydrix_coreai sydrix_coreai;

// 1 when this macOS has the Core AI runtime and a Neural Engine to use it with.
int32_t sydrix_coreai_available(void);

// The chip architecture Core AI compiles for on this Mac ("h14s"), written into `out`; 0 on
// success.
int32_t sydrix_coreai_architecture(char* out, uint32_t length);

// Loads the compiled models `graphs[0..n_graphs)` (.aimodelc directories, one function "main",
// input "x" and output "y": [1, channels, 1, tokens] f16) for the Neural Engine. The surfaces are
// `slots` pairs of page-aligned host memory of `bytes` bytes each, rows of `stride` elements; they
// belong to the caller and must outlive the handle. Returns null and fills `error` on failure.
sydrix_coreai* sydrix_coreai_open(const char* const* graphs, uint32_t n_graphs, uint32_t channels,
                                  uint32_t tokens, uint32_t stride, uint32_t slots,
                                  void* const* inputs, void* const* outputs, uint64_t bytes,
                                  char* error, uint32_t error_len);

// Runs graph `index` from inputs[slot] to outputs[slot]; returns 0 when the output is complete.
int32_t sydrix_coreai_run(sydrix_coreai* handle, uint32_t index, uint32_t slot, char* error,
                          uint32_t error_len);

void sydrix_coreai_close(sydrix_coreai* handle);

#ifdef __cplusplus
}
#endif
