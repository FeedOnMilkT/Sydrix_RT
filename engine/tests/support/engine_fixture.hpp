#pragma once
// What tests that run the engine share: a runtime that does not depend on how much memory the
// host has free, tiny models loaded into it, sessions, token sequences and an activation tap.
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "format/schedule.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "support/tiny_model.hpp"

namespace sydrix::test {

inline constexpr uint64_t kMiB = 1ULL << 20;
inline constexpr uint64_t kGiB = 1ULL << 30;

// A 16 GiB machine with 10 GiB reclaimable and no pressure.
resource::SystemMemorySnapshot healthy_memory();

// Whether the engine's kernels can run; says why if not, as on the GPU of a virtual machine.
bool runs_kernels(const runtime::Runtime& runtime);

// Runtime that sees healthy_memory() instead of the host; nullptr where the engine's kernels
// cannot run.
std::unique_ptr<runtime::Runtime> make_runtime();
// The same for tests that need a GPU, but no kernel of the engine; nullptr without a GPU.
std::unique_ptr<runtime::Runtime> make_runtime_without_kernels();

struct EngineFixture {
  std::unique_ptr<runtime::Runtime> runtime;
  std::unique_ptr<runtime::Model> model;
  std::vector<uint8_t> file;  // raw bytes of the .sdx, for the CPU reference
};

// Writes the tiny model `c` as `file_name` and loads it. nullptr where make_runtime() is; a model
// that does not load is a bug and fails the running test.
std::unique_ptr<EngineFixture> load_tiny(const TinyConfig& c, const std::string& file_name,
                                         const format::Schedule& schedule = {});

// nullptr when the session cannot be created (the reason goes to stderr).
std::unique_ptr<runtime::Session> make_session(runtime::Model& model, uint32_t max_context,
                                               uint32_t max_chunk = 512,
                                               uint32_t max_logit_rows = 1);

// Deterministic token ids below `vocab`.
std::vector<int32_t> token_seq(size_t n, uint32_t vocab, uint32_t seed);

int32_t argmax(std::span<const float> v);

// Keeps a copy of every tapped activation.
class CollectTap : public runtime::ForwardTap {
 public:
  void on_tensor(std::string_view name, const float* data, uint32_t rows, uint32_t width) override;
  std::map<std::string, std::vector<float>> taps;
};

}  // namespace sydrix::test
