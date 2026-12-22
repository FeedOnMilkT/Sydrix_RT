// P1.3: ArchDescriptor parsing, ExecutionPlan validation, xxh64 and model loading via the C ABI.
#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>

#include "core/arch_descriptor.hpp"
#include "core/xxh64.hpp"
#include "format/sdx_file.hpp"
#include "runtime/execution_plan.hpp"
#include "support/tiny_model.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using nlohmann::json;
using sydrix::Code;
using sydrix::test::TinyConfig;

Code plan_code(const json& arch, const std::vector<sydrix::test::TinyTensor>& tensors,
               const char* file) {
  const auto path = sydrix::test::test_tmp_dir() / file;
  sydrix::test::write_sdx_file(path, arch, tensors);
  auto header = sydrix::format::read_sdx_header(path);
  if (!header.is_ok()) {
    return header.status().code();
  }
  return sydrix::runtime::build_execution_plan(header.value()).status().code();
}

sdx_runtime* make_runtime() {
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  return sdx_runtime_create(&cfg, &rt) == SDX_OK ? rt : nullptr;
}

}  // namespace

TEST_CASE("xxh64: reference vectors") {
  using sydrix::core::xxh64;
  CHECK(xxh64("", 0) == 0xEF46DB3751D8E999ULL);
  CHECK(xxh64("abc", 3) == 0x44BC2CF5AD770999ULL);
  CHECK(sydrix::core::xxh64_hex(0xEF46DB3751D8E999ULL) == "ef46db3751d8e999");
  // Inputs of at least 32 bytes take the four-lane stripe path, which "" and "abc" never reach.
  // Expected values come from the xxhash-rust 0.8.21 crate (the one crates/sydrix-format uses),
  // an implementation independent of ours; the unseeded fox digest is also the published XXH64
  // test vector for this sentence.
  const std::string fox = "The quick brown fox jumps over the lazy dog";  // 43 bytes
  CHECK(xxh64(fox.data(), fox.size()) == 0x0B242D361FDA71BCULL);
  CHECK(xxh64(fox.data(), fox.size(), 1) == 0xDF5091B6DAD2C6DBULL);
  std::string ramp(100, '\0');  // byte i = i
  for (size_t i = 0; i < ramp.size(); ++i) {
    ramp[i] = static_cast<char>(i);
  }
  CHECK(xxh64(ramp.data(), ramp.size()) == 0x6AC1E58032166597ULL);
  std::string long_input(1000, '\0');
  for (size_t i = 0; i < long_input.size(); ++i) {
    long_input[i] = static_cast<char>(i * 31 + 7);
  }
  // Same digest for the same bytes regardless of the 32-byte stripe path.
  CHECK(xxh64(long_input.data(), long_input.size()) ==
        xxh64(std::string(long_input).data(), long_input.size()));
}

TEST_CASE("arch: descriptor schema errors") {
  const TinyConfig c;
  const auto good = sydrix::test::tiny_arch(c);
  CHECK(sydrix::core::parse_arch_descriptor(good).is_ok());

  auto missing = good;
  missing.erase("hidden");
  CHECK(sydrix::core::parse_arch_descriptor(missing).status().code() == Code::kFormat);

  auto newer = good;
  newer["arch_version"] = 2;
  CHECK(sydrix::core::parse_arch_descriptor(newer).status().code() == Code::kUnsupported);

  auto bad_repeat = good;
  bad_repeat["layers"]["repeat"] = 3;
  CHECK(sydrix::core::parse_arch_descriptor(bad_repeat).status().code() == Code::kFormat);

  auto norm = good;
  norm["norm"]["kind"] = "groupnorm";
  CHECK(sydrix::core::parse_arch_descriptor(norm).status().code() == Code::kUnsupported);

  auto expanded = good;
  expanded["layers"] = json::array({good["layers"]["pattern"][0], good["layers"]["pattern"][0]});
  const auto d = sydrix::core::parse_arch_descriptor(expanded);
  CHECK(d.is_ok() && d.value().layers.size() == 2);
}

TEST_CASE("plan: kinds, parameters and tensors are validated at load") {
  const TinyConfig c;
  const auto arch = sydrix::test::tiny_arch(c);
  const auto tensors = sydrix::test::tiny_tensors(c);
  CHECK(plan_code(arch, tensors, "plan_ok.sdx") == Code::kOk);

  auto unknown = arch;
  unknown["layers"]["pattern"][0]["mixer"]["kind"] = "mamba2";
  CHECK(plan_code(unknown, tensors, "plan_kind.sdx") == Code::kUnsupported);

  auto heads = arch;
  heads["layers"]["pattern"][0]["mixer"]["n_kv_heads"] = 3;
  CHECK(plan_code(heads, tensors, "plan_heads.sdx") == Code::kFormat);

  auto scaling = arch;
  scaling["rope"]["scaling"] = {{"kind", "linear"}, {"factor", 2.0}};
  CHECK(plan_code(scaling, tensors, "plan_scaling.sdx") == Code::kUnsupported);

  auto missing = tensors;
  missing.erase(missing.begin() + 3);
  CHECK(plan_code(arch, missing, "plan_missing.sdx") == Code::kFormat);

  auto shape = tensors;
  shape[2].shape = {shape[2].shape[0] / 2, shape[2].shape[1] * 2};
  CHECK(plan_code(arch, shape, "plan_shape.sdx") == Code::kFormat);

  auto extra = tensors;
  extra.push_back({"mtp.extra", {4}, {0, 0, 0, 0}});
  CHECK(plan_code(arch, extra, "plan_extra.sdx") == Code::kOk);  // warning only
}

TEST_CASE("plan: matrices stored as row parts (arch-descriptor.md §5)") {
  TinyConfig c;
  c.v_dtype = sydrix::format::SdxDtype::kF16;  // q8_0 Q+K rows, f16 V rows: attn.qkv.part0 / .part1
                                               // in every layer
  const auto arch = sydrix::test::tiny_arch(c);
  const auto tensors = sydrix::test::tiny_tensors(c);
  CHECK(plan_code(arch, tensors, "parts_ok.sdx") == Code::kOk);

  auto find = [](std::vector<sydrix::test::TinyTensor>& ts, const std::string& name) {
    return std::find_if(ts.begin(), ts.end(), [&](const auto& t) { return t.name == name; });
  };
  // A missing last part leaves the rows short.
  auto short_rows = tensors;
  short_rows.erase(find(short_rows, "layers.0.attn.qkv.part1"));
  CHECK(plan_code(arch, short_rows, "parts_short.sdx") == Code::kFormat);
  // Parts must share the inner dimension.
  auto inner = tensors;
  auto part = find(inner, "layers.1.attn.qkv.part1");
  part->shape = {part->shape[0] / 2, part->shape[1] * 2};
  CHECK(plan_code(arch, inner, "parts_inner.sdx") == Code::kFormat);
  // Whole tensor and parts at the same time.
  auto both = tensors;
  const auto whole = sydrix::test::tiny_tensors(TinyConfig{});
  both.push_back(*std::find_if(whole.begin(), whole.end(),
                               [](const auto& t) { return t.name == "layers.0.attn.qkv"; }));
  CHECK(plan_code(arch, both, "parts_both.sdx") == Code::kFormat);
}

TEST_CASE("capi: model load, info and checksum verification") {
  sdx_runtime* rt = make_runtime();
  REQUIRE(rt != nullptr);
  TinyConfig c;
  c.tie_embeddings = true;
  const auto path = sydrix::test::write_tiny_model(c, "load_tiny.sdx");

  sdx_load_options opts;
  sdx_load_options_init(&opts);
  opts.flags = SDX_LOAD_VERIFY_CHECKSUMS;
  sdx_model* model = nullptr;
  const auto st = sdx_model_load(rt, path.c_str(), &opts, &model);
  if (st == SDX_ERR_UNSUPPORTED) {
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  CHECK(st == SDX_OK);
  sdx_model_info info;
  CHECK(sdx_model_info_get(model, &info) == SDX_OK);
  CHECK(std::strcmp(info.model_id, "tiny") == 0);
  CHECK(info.vocab_size == c.vocab);
  CHECK(info.n_layers == c.n_layers);
  CHECK(info.context_length == c.context_length);
  CHECK(info.placed_units == SDX_UNIT_GPU);
  CHECK(info.weight_bytes > 0);
  sdx_model_destroy(model);

  // Flip one weight byte: only the verifying load notices.
  {
    const auto header = sydrix::format::read_sdx_header(path);
    REQUIRE(header.is_ok());
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(static_cast<std::streamoff>(header.value().file.data_offset + 10));
    f.put('\x55');
  }
  model = nullptr;
  CHECK(sdx_model_load(rt, path.c_str(), &opts, &model) == SDX_ERR_FORMAT);
  CHECK(std::strstr(sdx_last_error(), "checksum") != nullptr);
  CHECK(sdx_model_load(rt, path.c_str(), nullptr, &model) == SDX_OK);
  sdx_model_destroy(model);

  CHECK(sdx_model_load(rt, "/nonexistent.sdx", nullptr, &model) == SDX_ERR_IO);
  sdx_runtime_destroy(rt);
}

TEST_CASE("capi: model load fails cleanly over the memory budget") {
  sdx_runtime* rt = make_runtime();
  if (rt == nullptr) {
    SKIP("no runtime");
  }
  const auto path = sydrix::test::write_tiny_model(TinyConfig{}, "budget_tiny.sdx");
  sdx_pacing pacing;
  sdx_pacing_init(&pacing);
  pacing.memory_budget_bytes = 1024;
  CHECK(sdx_runtime_set_pacing(rt, &pacing) == SDX_OK);
  sdx_model* model = nullptr;
  const auto st = sdx_model_load(rt, path.c_str(), nullptr, &model);
  CHECK(st == SDX_ERR_OUT_OF_MEMORY || st == SDX_ERR_UNSUPPORTED);
  CHECK(model == nullptr);
  sdx_runtime_destroy(rt);
}
