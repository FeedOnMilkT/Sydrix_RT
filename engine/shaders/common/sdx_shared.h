// Types shared by C++ host code and Metal shaders. Keep layout-stable: every struct here is
// checked with static_assert on the host side.
#ifndef SYDRIX_SDX_SHARED_H
#define SYDRIX_SDX_SHARED_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

struct SdxAddParams {
  uint32_t n;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxAddParams) == 4, "SdxAddParams layout changed");
#endif

#endif  // SYDRIX_SDX_SHARED_H
