// P1.3: ArchDescriptor parsing, ExecutionPlan validation, xxh64 and model loading via the C ABI.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/sdx_params_mamba2.h"
#include "common/sdx_shared.h"
#include "core/arch_descriptor.hpp"
#include "core/xxh64.hpp"
#include "format/mapped_file.hpp"
#include "format/read_ahead.hpp"
#include "format/sdx_file.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/model.hpp"
#include "support/engine_fixture.hpp"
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

TEST_CASE("arch: a layer may lack its mixer or its FFN, but not both") {
  const auto good = sydrix::test::tiny_arch(TinyConfig{});
  const json mixer = good["layers"]["pattern"][0]["mixer"];
  const json ffn = good["layers"]["pattern"][0]["ffn"];
  const auto parse = [&](const std::vector<json>& layers) {
    auto arch = good;
    arch["n_layers"] = layers.size();
    arch["layers"] = json(layers);
    return sydrix::core::parse_arch_descriptor(arch);
  };
  // A layer with the keys that are given; json() is null.
  const auto layer = [](const std::vector<std::pair<std::string, json>>& keys) {
    auto l = json::object();
    for (const auto& [key, value] : keys) {
      l[key] = value;
    }
    return l;
  };

  // A missing key and null mean the same.
  const auto d = parse(
      {layer({{"mixer", mixer}}), layer({{"ffn", ffn}}), layer({{"mixer", mixer}, {"ffn", json()}}),
       layer({{"mixer", json()}, {"ffn", ffn}}), layer({{"mixer", mixer}, {"ffn", ffn}})});
  REQUIRE(d.is_ok());
  const auto& layers = d.value().layers;
  CHECK(layers[0].mixer.present() && !layers[0].ffn.present());
  CHECK(!layers[1].mixer.present() && layers[1].ffn.present());
  CHECK(layers[2].mixer.present() && !layers[2].ffn.present());
  CHECK(!layers[3].mixer.present() && layers[3].ffn.present());
  CHECK(layers[4].mixer.present() && layers[4].ffn.present());
  CHECK(layers[0].mixer.kind == "gqa");

  CHECK(parse({layer({})}).status().code() == Code::kFormat);
  CHECK(parse({layer({{"mixer", json()}, {"ffn", json()}})}).status().code() == Code::kFormat);
  CHECK(parse({layer({{"mixer", mixer}, {"ffn", 3}})}).status().code() == Code::kFormat);
  CHECK(parse({layer({{"mixer", mixer}, {"ffn", json::object()}})}).status().code() ==
        Code::kFormat);
  // A norm after a sub-block that is not there.
  CHECK(parse({layer({{"mixer", mixer}, {"post_ffn_norm", true}})}).status().code() ==
        Code::kFormat);
  CHECK(parse({layer({{"mixer", mixer}, {"post_mixer_norm", true}})}).is_ok());
  // The MTP head's layers follow the same rule.
  auto mtp = good;
  mtp["heads"]["mtp"] = {{"layers", json::array({json::object()})}};
  CHECK(sydrix::core::parse_arch_descriptor(mtp).status().code() == Code::kFormat);
}

TEST_CASE("plan: kinds, parameters and tensors are validated at load") {
  const TinyConfig c;
  const auto arch = sydrix::test::tiny_arch(c);
  const auto tensors = sydrix::test::tiny_tensors(c);
  CHECK(plan_code(arch, tensors, "plan_ok.sdx") == Code::kOk);

  auto unknown = arch;
  unknown["layers"]["pattern"][0]["mixer"]["kind"] = "nonesuch";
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

TEST_CASE("plan: a gated delta net says how its q/k heads map to value heads") {
  TinyConfig c;
  c.mixers = {"gated_delta_net"};
  const auto arch = sydrix::test::tiny_arch(c);
  const auto tensors = sydrix::test::tiny_tensors(c);
  CHECK(arch["layers"]["pattern"][0]["mixer"]["qk_layout"] == "tiled");
  CHECK(plan_code(arch, tensors, "delta_layout.sdx") == Code::kOk);

  auto old = arch;  // a file from before the parameter: what the kernel does
  old["layers"]["pattern"][0]["mixer"].erase("qk_layout");
  CHECK(plan_code(old, tensors, "delta_layout_old.sdx") == Code::kOk);

  auto grouped = arch;  // a layout that no kernel implements is not guessed at
  grouped["layers"]["pattern"][0]["mixer"]["qk_layout"] = "grouped";
  CHECK(plan_code(grouped, tensors, "delta_layout_grouped.sdx") == Code::kUnsupported);

  auto number = arch;
  number["layers"]["pattern"][0]["mixer"]["qk_layout"] = 1;
  CHECK(plan_code(number, tensors, "delta_layout_number.sdx") == Code::kFormat);
}

TEST_CASE("plan: the norm of the output of a recurrent mixer has an offset of its own") {
  for (const char* kind : {"kda", "gated_delta_net", "mamba2"}) {
    TinyConfig c;
    c.mixers = {kind};
    const auto tensors = sydrix::test::tiny_tensors(c);
    auto arch = sydrix::test::tiny_arch(c);
    const std::string file = std::string("o_norm_offset_") + kind;
    CHECK(plan_code(arch, tensors, (file + "_none.sdx").c_str()) == Code::kOk);
    arch["layers"]["pattern"][0]["mixer"]["o_norm_offset"] = 1.0;
    CHECK(plan_code(arch, tensors, (file + "_ok.sdx").c_str()) == Code::kOk);
    arch["layers"]["pattern"][0]["mixer"]["o_norm_offset"] = "1";
    CHECK(plan_code(arch, tensors, (file + "_text.sdx").c_str()) == Code::kFormat);
  }
}

TEST_CASE("plan: the head of a Mamba-2 layer is no wider than its kernel has threads for") {
  const auto code = [](uint32_t head_dim, const char* file) {
    TinyConfig c;
    c.mixers = {"mamba2"};
    c.mamba_head_dim = head_dim;
    return plan_code(sydrix::test::tiny_arch(c), sydrix::test::tiny_tensors(c), file);
  };
  CHECK(code(SDX_MAMBA_RECUR_DIMS, "mamba_head_least.sdx") == Code::kOk);
  CHECK(code(SDX_MAMBA_MAX_HEAD_DIM, "mamba_head_widest.sdx") == Code::kOk);
  // Whole simdgroups of the recurrence, but one more of k_mamba2_step than its pipeline may have.
  CHECK(code(SDX_MAMBA_MAX_HEAD_DIM + SDX_MAMBA_RECUR_DIMS, "mamba_head_wide.sdx") ==
        Code::kUnsupported);
  CHECK(code(2 * SDX_MAMBA_MAX_HEAD_DIM, "mamba_head_double.sdx") == Code::kUnsupported);
  // Not a multiple of what a simdgroup of the recurrence takes. The matrices are those of another
  // width: rows of an odd length could not even be stored, which is refused before the plan.
  TinyConfig c;
  c.mixers = {"mamba2"};
  auto odd = sydrix::test::tiny_arch(c);
  odd["layers"]["pattern"][0]["mixer"]["head_dim"] = SDX_MAMBA_RECUR_DIMS + 1;
  CHECK(plan_code(odd, sydrix::test::tiny_tensors(c), "mamba_head_odd.sdx") == Code::kUnsupported);
}

TEST_CASE("capi: the widest Mamba-2 head that is accepted also loads") {
  // Loading asks the pipelines for the threads of the widest head (kernels.cpp), so this is where a
  // limit of the GPU shows: a wider head than the parse accepts is refused, not dispatched.
  sdx_runtime* rt = make_runtime();
  REQUIRE(rt != nullptr);
  const auto load = [&](uint32_t head_dim, const char* file, sdx_model** model) {
    TinyConfig c;
    c.mixers = {"mamba2"};
    c.mamba_head_dim = head_dim;
    const auto path = sydrix::test::write_tiny_model(c, file);
    return sdx_model_load(rt, path.c_str(), nullptr, model);
  };
  sdx_model* model = nullptr;
  // What every machine without the metallib refuses, whatever the head.
  const auto usual = load(0, "load_mamba_usual.sdx", &model);
  if (usual == SDX_ERR_UNSUPPORTED) {
    sdx_runtime_destroy(rt);
    SKIP("metallib not built");
  }
  CHECK(usual == SDX_OK);
  sdx_model_destroy(model);

  model = nullptr;
  CHECK(load(SDX_MAMBA_MAX_HEAD_DIM, "load_mamba_widest.sdx", &model) == SDX_OK);
  sdx_model_destroy(model);

  model = nullptr;
  CHECK(load(SDX_MAMBA_MAX_HEAD_DIM + SDX_MAMBA_RECUR_DIMS, "load_mamba_wide.sdx", &model) ==
        SDX_ERR_UNSUPPORTED);
  CHECK(model == nullptr);
  sdx_runtime_destroy(rt);
}

TEST_CASE("plan: a parameter that no block knows is refused, not ignored") {
  int n = 0;
  // `edit` adds a key to the first layer of a model that loads; what it names must then refuse.
  const auto refuses = [&](const TinyConfig& c, const std::function<void(json&)>& edit) {
    const auto tensors = sydrix::test::tiny_tensors(c);
    auto arch = sydrix::test::tiny_arch(c);
    const std::string file = "unknown_key_" + std::to_string(n++) + ".sdx";
    CHECK(plan_code(arch, tensors, file.c_str()) == Code::kOk);
    edit(arch["layers"]["pattern"][0]);
    return plan_code(arch, tensors, file.c_str()) == Code::kUnsupported;
  };
  const auto mixer = [](const char* key) {
    return [key](json& layer) { layer["mixer"][key] = 1; };
  };
  const auto ffn = [](const char* key) { return [key](json& layer) { layer["ffn"][key] = 1; }; };

  for (const char* kind : {"gqa", "kda", "gated_delta_net", "mamba2", "gated_mla"}) {
    TinyConfig c;
    c.mixers = {kind};
    CHECK(refuses(c, mixer("n_head")));  // a misspelt optional key would take its default
    CHECK(refuses(c, mixer("window")));  // only of swa
  }
  TinyConfig swa;
  swa.n_layers = 2;
  swa.window = 64;  // the first layer is "swa", the second reads it all, with YaRN
  swa.rotary_dim = swa.head_dim;
  CHECK(refuses(swa, mixer("windows")));
  TinyConfig kda;
  kda.mixers = {"kda"};
  CHECK(refuses(kda, mixer("n_qk_heads")));  // of gated_delta_net
  TinyConfig delta;
  delta.mixers = {"gated_delta_net"};
  CHECK(refuses(delta, mixer("decay_floor")));  // of kda

  CHECK(refuses(TinyConfig{}, ffn("activation")));  // of dense
  TinyConfig plain;
  plain.ffn_gate = false;
  CHECK(refuses(plain, ffn("gate")));
  TinyConfig moe;
  moe.hidden = 256;
  moe.intermediate = 256;
  moe.n_experts = 8;
  CHECK(refuses(moe, ffn("n_expert")));
  CHECK(refuses(moe, [](json& layer) { layer["ffn"]["router"]["norm_topk_"] = true; }));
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

TEST_CASE("read ahead: the first bytes of a file are in the page cache afterwards") {
  using sydrix::format::ReadAhead;
  const auto path = sydrix::test::test_tmp_dir() / "read_ahead.bin";
  constexpr uint64_t kBytes = 80ULL << 20;  // more than one step
  {
    const std::vector<char> chunk(1U << 20, 'x');
    std::ofstream f(path, std::ios::binary);
    for (uint64_t at = 0; at < kBytes; at += chunk.size()) {
      f.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    }
  }
  const auto wait = [](const ReadAhead& r) {
    for (int i = 0; i < 1000 && !r.finished(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return r.finished();
  };
  // Shared, unlike the engine's own mapping: only then does msync() reach the cache.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  REQUIRE(fd >= 0);
  void* mapped = ::mmap(nullptr, kBytes, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  REQUIRE(mapped != MAP_FAILED);
  const auto cached = [&] {  // share of the pages
    std::vector<char> pages(kBytes / static_cast<uint64_t>(::getpagesize()));
    CHECK(::mincore(mapped, kBytes, pages.data()) == 0);
    const auto in = std::count_if(pages.begin(), pages.end(), [](char c) { return (c & 1) != 0; });
    return static_cast<double>(in) / static_cast<double>(pages.size());
  };
  REQUIRE(::msync(mapped, kBytes, MS_SYNC | MS_INVALIDATE) == 0);
  CHECK(cached() < 0.1);
  {
    ReadAhead all(path, kBytes, nullptr);
    REQUIRE(wait(all));
    CHECK(all.bytes() == kBytes);
  }
  CHECK(cached() > 0.9);
  ::munmap(mapped, kBytes);
  {
    ReadAhead stopped(path, kBytes, [] { return true; });
    REQUIRE(wait(stopped));
    CHECK(stopped.bytes() == 0);
  }
  ReadAhead missing(path / "nothing", kBytes, nullptr);
  CHECK(missing.finished());
  std::filesystem::remove(path);
}

TEST_CASE("model: weights that the plan does not need are neither mapped nor counted") {
  const TinyConfig c;
  const auto arch = sydrix::test::tiny_arch(c);
  auto tensors = sydrix::test::tiny_tensors(c);
  const auto plain = sydrix::test::test_tmp_dir() / "head_none.sdx";
  sydrix::test::write_sdx_file(plain, arch, tensors, "tiny");
  const std::vector<float> values(1U << 20, 0.5F);
  tensors.push_back({"mtp.0.eh_proj", {1U << 10, 1U << 10}, values, c.matrix_dtype});
  const auto with_head = sydrix::test::test_tmp_dir() / "head_mtp.sdx";
  sydrix::test::write_sdx_file(with_head, arch, tensors, "tiny");

  uint64_t sizes[2] = {1, 2};
  const auto measure = [](const std::filesystem::path& path, uint64_t& size) {
    const auto header = sydrix::format::read_sdx_header(path);
    REQUIRE(header.is_ok());
    const auto plan = sydrix::runtime::build_execution_plan(header.value());
    REQUIRE(plan.is_ok());
    const auto end = plan.value().weights_end;
    const auto file = sydrix::format::MappedFile::open(path, end);
    REQUIRE(file.is_ok());
    CHECK(file.value()->mapped_size() >= end);
    CHECK(file.value()->mapped_size() < end + 65536);
    CHECK(file.value()->size() == header.value().file.file_bytes);
    size = end - header.value().file.data_offset;
  };
  measure(plain, sizes[0]);
  measure(with_head, sizes[1]);
  CHECK(sizes[0] == sizes[1]);

  // A damaged head is no reason to refuse the model, not even with checksums.
  {
    std::fstream f(with_head, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(-100, std::ios::end);
    f.put('\x55');
  }
  const auto rt = sydrix::test::make_runtime();
  if (rt == nullptr) {
    SKIP("metallib not built");
  }
  sydrix::runtime::LoadOptions options;
  options.verify_checksums = true;
  const auto model = sydrix::runtime::Model::load(*rt, with_head, options);
  REQUIRE(model.is_ok());
  CHECK(model.value()->weight_bytes() == sizes[0]);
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
