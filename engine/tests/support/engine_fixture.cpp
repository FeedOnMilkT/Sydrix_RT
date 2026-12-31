#include "support/engine_fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <utility>

#include "core/clock.hpp"
#include "test_harness.hpp"

namespace sydrix::test {

resource::SystemMemorySnapshot healthy_memory() {
  resource::SystemMemorySnapshot s;
  s.valid = true;
  s.total_bytes = 16 * kGiB;
  s.reclaimable_bytes = 10 * kGiB;
  return s;
}

bool runs_kernels(const runtime::Runtime& runtime) {
  const auto st = runtime.gpu() != nullptr ? runtime.gpu()->runs_kernels()
                                           : Status(Code::kUnsupported, "no GPU");
  if (!st.is_ok()) {
    std::fprintf(stderr, "  %s\n", st.message().c_str());
  }
  return st.is_ok();
}

std::unique_ptr<runtime::Runtime> make_runtime() {
  auto rt = make_runtime_without_kernels();
  return rt && runs_kernels(*rt) ? std::move(rt) : nullptr;
}

std::unique_ptr<runtime::Runtime> make_runtime_without_kernels() {
  runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  auto created = runtime::Runtime::create(cfg);
  if (!created.is_ok() || created.value()->gpu() == nullptr) {
    return nullptr;
  }
  auto rt = std::move(created.value());
  rt->watchdog().set_probe(healthy_memory);
  rt->watchdog().evaluate_now(healthy_memory(), core::monotonic_seconds() + 10.0);
  rt->memory().set_system_policy(healthy_memory, 2 * kGiB, 1 * kGiB);
  rt->memory().set_growth_veto(false);
  return rt;
}

std::unique_ptr<EngineFixture> load_tiny(const TinyConfig& c, const std::string& file_name,
                                         const format::Schedule& schedule) {
  const auto path = write_tiny_model(c, file_name);
  auto fx = std::make_unique<EngineFixture>();
  fx->runtime = make_runtime();
  if (!fx->runtime) {
    return nullptr;
  }
  auto model =
      runtime::Model::load(*fx->runtime, path, {.draft_head = c.mtp, .schedule = schedule});
  if (!model.is_ok()) {
    std::fprintf(stderr, "  load failed: %s\n", model.status().message().c_str());
    CHECK(false);
    return nullptr;
  }
  fx->model = std::move(model.value());
  std::ifstream in(path, std::ios::binary);
  fx->file.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return fx;
}

std::unique_ptr<runtime::Session> make_session(runtime::Model& model, uint32_t max_context,
                                               uint32_t max_chunk, uint32_t max_logit_rows) {
  runtime::SessionOptions o;
  o.max_context = max_context;
  o.max_chunk = max_chunk;
  o.max_logit_rows = max_logit_rows;
  o.exact_first_tokens = 0;  // what a test shares with the Neural Engine is all of its tokens
  auto s = runtime::Session::create(model, o);
  if (!s.is_ok()) {
    std::fprintf(stderr, "  session: %s\n", s.status().message().c_str());
    return nullptr;
  }
  return std::move(s.value());
}

std::vector<int32_t> token_seq(size_t n, uint32_t vocab, uint32_t seed) {
  std::vector<int32_t> t(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>((i * 37 + seed * 11 + (i * i) % 7) % vocab);
  }
  return t;
}

int32_t argmax(std::span<const float> v) {
  return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

void CollectTap::on_tensor(std::string_view name, const float* data, uint32_t rows,
                           uint32_t width) {
  taps[std::string(name)].assign(data, data + static_cast<size_t>(rows) * width);
}

}  // namespace sydrix::test
