#pragma once

#include <string>
#include <string_view>

namespace sydrix::backends::metal {

// Id of the chip this process runs on, e.g. "apple-m2-pro-16gc": the CPU brand string and the GPU
// core count, since one chip name is sold with several core counts. Same id as chip_metadata() in
// tools/bench/roofline/run_roofline.py, which names calibration directories and baselines.
std::string current_chip_id();

// The id for a brand string ("Apple M2 Pro") and a GPU core count.
std::string make_chip_id(std::string_view brand, int gpu_cores);

}  // namespace sydrix::backends::metal
