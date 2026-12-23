#include "backends/ane/coreai_graph_set.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backends/ane/coreai_bridge.h"

namespace sydrix::backends::ane {

namespace {

constexpr uint32_t kRowAlign = 32;  // elements; Core AI aligns the last dimension of its inputs

// What the bridge wrote, or `fallback` when it wrote nothing (the stub, a null handle).
std::string message(const char* written, const char* fallback) {
  return written[0] != '\0' ? written : fallback;
}

bool contains(const std::string& bytes, std::string_view what) {
  return bytes.find(what) != std::string::npos;
}

// Core AI places operations when the model is compiled, not when it is loaded, and the result is
// in the compiled directory: its MPSGraph names every region it made by the unit that runs it and
// marks a graph that the Neural Engine runs alone. True only for such graphs, built for this chip.
bool runs_on_neural_engine(const std::filesystem::path& model) {
  char arch[32] = {};
  std::error_code ec;
  if (sydrix_coreai_architecture(arch, sizeof arch) != 0 ||
      !std::filesystem::exists(model / (std::string("main-") + arch + ".mlirb"), ec)) {
    return false;
  }
  uint32_t graphs = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(model, ec)) {
    const std::string name = entry.path().filename().string();
    if (!name.starts_with("specialized_model_") || entry.path().extension() != ".mpsgraph") {
      continue;
    }
    std::ifstream in(entry.path(), std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!contains(bytes, "_ANE_region_") || !contains(bytes, "mps.fullyPlacedOnANE") ||
        contains(bytes, "_GPU_region_") || contains(bytes, "_CPU_region_")) {
      return false;
    }
    ++graphs;
  }
  return graphs != 0;
}

class CoreAiGraphSet final : public GraphSet {
 public:
  CoreAiGraphSet() = default;
  CoreAiGraphSet(const CoreAiGraphSet&) = delete;
  CoreAiGraphSet& operator=(const CoreAiGraphSet&) = delete;
  ~CoreAiGraphSet() override {
    sydrix_coreai_close(handle_);  // before the memory it wraps
    for (const Surface& s : surfaces_) {
      if (s.data != nullptr) {
        munmap(s.data, s.bytes);
      }
    }
  }

  Status load(const GraphSetSpec& spec) {
    if (spec.graphs.empty() || spec.channels == 0 || spec.tokens == 0) {
      return {Code::kInvalidArgument, "Core AI: nothing to load"};
    }
    if (spec.out_channels != spec.channels) {
      return {Code::kUnsupported, "Core AI: graphs with other outputs than inputs"};
    }
    // Each graph was placed when it was compiled, so each one is looked at: a layer that fell
    // back to the GPU or the CPU would slow the whole chunk down.
    for (const auto& graph : spec.graphs) {
      if (!runs_on_neural_engine(graph)) {
        return {Code::kUnsupported,
                "Core AI would not run " + graph.string() + " on the Neural Engine alone"};
      }
    }
    const uint32_t stride = (spec.tokens + kRowAlign - 1) / kRowAlign * kRowAlign;
    const auto page = static_cast<uint64_t>(getpagesize());
    const uint64_t bytes =
        (uint64_t{spec.channels} * stride * sizeof(uint16_t) + page - 1) / page * page;
    std::array<void*, kSlots> in{}, out{};
    for (uint32_t s = 0; s < kSlots; ++s) {
      for (auto [slot, kind] : {std::pair{&in[s], 0u}, std::pair{&out[s], 1u}}) {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) {
          return {Code::kOutOfMemory, "Core AI: cannot allocate a surface"};
        }
        *slot = p;
        surfaces_[2 * s + kind] = {p, bytes, stride};
      }
    }
    std::vector<std::string> paths;
    std::vector<const char*> names;
    for (const auto& g : spec.graphs) {
      paths.push_back(g.string());
    }
    for (const auto& p : paths) {
      names.push_back(p.c_str());
    }
    std::array<char, 512> error{};
    handle_ = sydrix_coreai_open(names.data(), static_cast<uint32_t>(names.size()), spec.channels,
                                 spec.tokens, stride, kSlots, in.data(), out.data(), bytes,
                                 error.data(), error.size());
    if (handle_ == nullptr) {
      return {Code::kDevice, message(error.data(), "Core AI: cannot load the graphs")};
    }
    return Status::ok();
  }

  [[nodiscard]] Surface input(uint32_t slot) const override { return surfaces_[2 * slot]; }
  [[nodiscard]] Surface output(uint32_t slot) const override { return surfaces_[2 * slot + 1]; }

  Status run(uint32_t index, uint32_t slot) override {
    std::array<char, 512> error{};
    if (handle_ == nullptr ||
        sydrix_coreai_run(handle_, index, slot, error.data(), error.size()) != 0) {
      return {Code::kDevice, message(error.data(), "Core AI: run failed")};
    }
    return Status::ok();
  }

 private:
  Surface surfaces_[2 * kSlots];  // input, output of slot 0, then of slot 1
  sydrix_coreai* handle_ = nullptr;
};

}  // namespace

bool coreai_available() { return sydrix_coreai_available() == 1; }

Result<std::unique_ptr<GraphSet>> load_coreai(const GraphSetSpec& spec) {
  auto set = std::make_unique<CoreAiGraphSet>();
  if (auto st = set->load(spec); !st.is_ok()) {
    return st;
  }
  return std::unique_ptr<GraphSet>(std::move(set));
}

}  // namespace sydrix::backends::ane
