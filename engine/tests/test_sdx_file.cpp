#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "format/sdx_file.hpp"
#include "test_harness.hpp"

namespace {

namespace fs = std::filesystem;
using sydrix::format::align_up;
using sydrix::format::kSdxDataAlignment;
using sydrix::format::kSdxPreambleBytes;

// Test files go to the build tree (temporary area per development-conventions.md §3).
fs::path tmp_file(const char* name) {
  fs::path dir = fs::path(SYDRIX_TEST_TMP_DIR);
  fs::create_directories(dir);
  return dir / name;
}

void write_sdx(const fs::path& path, const std::string& header, uint32_t version,
               uint64_t blob_bytes) {
  std::vector<char> bytes(kSdxPreambleBytes);
  std::memcpy(bytes.data(), "SYDX", 4);
  std::memcpy(bytes.data() + 4, &version, 4);
  const uint64_t header_len = header.size();
  std::memcpy(bytes.data() + 8, &header_len, 8);
  bytes.insert(bytes.end(), header.begin(), header.end());
  bytes.resize(align_up(bytes.size(), kSdxDataAlignment), '\0');
  bytes.resize(bytes.size() + blob_bytes, '\x7f');
  std::ofstream(path, std::ios::binary)
      .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

TEST_CASE("sdx: valid file round-trips through inspect") {
  const auto path = tmp_file("valid.sdx");
  const std::string header = R"({"format":"sdx","tensors":[]})";
  write_sdx(path, header, 1, 128);
  const auto info = sydrix::format::inspect_sdx(path);
  CHECK(info.is_ok());
  if (!info.is_ok()) {
    return;
  }
  CHECK(info.value().format_version == 1);
  CHECK(info.value().header_bytes == header.size());
  CHECK(info.value().data_offset == kSdxDataAlignment);
  CHECK(info.value().file_bytes == kSdxDataAlignment + 128);
}

TEST_CASE("sdx: bad magic is rejected") {
  const auto path = tmp_file("bad_magic.sdx");
  write_sdx(path, "{}", 1, 0);
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.write("GGUF", 4);
  }
  const auto info = sydrix::format::inspect_sdx(path);
  CHECK(!info.is_ok());
  CHECK(info.status().code() == sydrix::Code::kFormat);
}

TEST_CASE("sdx: unknown version is unsupported") {
  const auto path = tmp_file("v99.sdx");
  write_sdx(path, "{}", 99, 0);
  const auto info = sydrix::format::inspect_sdx(path);
  CHECK(info.status().code() == sydrix::Code::kUnsupported);
}

TEST_CASE("sdx: truncated header is rejected") {
  const auto path = tmp_file("truncated.sdx");
  std::ofstream out(path, std::ios::binary);
  const uint32_t version = 1;
  const uint64_t header_len = 1U << 20;
  out.write("SYDX", 4);
  out.write(reinterpret_cast<const char*>(&version), 4);
  out.write(reinterpret_cast<const char*>(&header_len), 8);
  out.write("{}", 2);
  out.close();
  const auto info = sydrix::format::inspect_sdx(path);
  CHECK(info.status().code() == sydrix::Code::kFormat);
}

// ---------------------------------------------------------------------------
// JSON header (sdx-format.md §2): read_sdx_header / tensor_bytes
// ---------------------------------------------------------------------------
namespace {

using nlohmann::json;
using sydrix::format::SdxDtype;

json tensor_entry(const char* name, const char* dtype, std::vector<uint64_t> shape, uint64_t offset,
                  uint64_t bytes) {
  return json{{"name", name},
              {"dtype", dtype},
              {"shape", shape},
              {"layout", "row_major"},
              {"offset", offset},
              {"bytes", bytes},
              {"xxh64", "0123456789abcdef"}};
}

json valid_header() {
  return json{
      {"format", "sdx"},
      {"model_id", "tiny-test"},
      {"converter", {{"name", "test"}, {"version", "0"}}},
      {"source", {{"kind", "hf"}, {"id", "test/tiny"}, {"revision", nullptr}}},
      {"arch", {{"arch_version", 1}}},
      {"tokenizer", {{"embedded", false}, {"files", json::array()}}},
      {"metadata", json::object()},
      {"tensors",
       {tensor_entry("norm", "f32", {64}, 0, 256), tensor_entry("w_f16", "f16", {2, 64}, 256, 256),
        // q8g128 [2,128]: qs 256 -> scales at 256, 2*1*2 = 4 bytes => 260
        tensor_entry("w_q8", "q8g128", {2, 128}, 512, 260),
        // q4g64 [2,128]: qs 128 B; scales at 256 (2 rows x 2 groups x 2 B = 8);
        // biases at 512 => 520
        tensor_entry("w_q4", "q4g64", {2, 128}, 1024, 520)}},
  };
}

constexpr uint64_t kValidBlobBytes = 1024 + 520;

sydrix::Code header_code(const char* file, const json& header, uint64_t blob = kValidBlobBytes) {
  const auto path = tmp_file(file);
  write_sdx(path, header.dump(), 1, blob);
  return sydrix::format::read_sdx_header(path).status().code();
}

}  // namespace

TEST_CASE("sdx: tensor_bytes matches spec §2.4") {
  using sydrix::format::tensor_bytes;
  const std::vector<uint64_t> embd = {151936, 1024};
  // Example from sdx-format.md §2.1.
  CHECK(tensor_bytes(SdxDtype::kQ4G64, embd).value() == 87515136);
  const std::vector<uint64_t> qkv = {4096, 1024};
  CHECK(tensor_bytes(SdxDtype::kQ8G128, qkv).value() == 4096ULL * 1024 + 4096ULL * 8 * 2);
  CHECK(tensor_bytes(SdxDtype::kF16, qkv).value() == 4096ULL * 1024 * 2);
  const std::vector<uint64_t> vec = {1024};
  CHECK(tensor_bytes(SdxDtype::kF32, vec).value() == 4096);
  CHECK(tensor_bytes(SdxDtype::kQ8G128, vec).status().code() == sydrix::Code::kFormat);
  const std::vector<uint64_t> odd = {8, 96};
  CHECK(tensor_bytes(SdxDtype::kQ4G64, odd).status().code() == sydrix::Code::kFormat);
  const std::vector<uint64_t> huge = {1ULL << 40, 1ULL << 40};
  CHECK(tensor_bytes(SdxDtype::kF16, huge).status().code() == sydrix::Code::kFormat);
}

TEST_CASE("sdx: valid JSON header parses") {
  const auto path = tmp_file("header_valid.sdx");
  write_sdx(path, valid_header().dump(), 1, kValidBlobBytes);
  const auto header = sydrix::format::read_sdx_header(path);
  CHECK(header.is_ok());
  if (!header.is_ok()) {
    std::fprintf(stderr, "  %s\n", header.status().message().c_str());
    return;
  }
  const auto& h = header.value();
  CHECK(h.model_id == "tiny-test");
  CHECK(h.arch.is_object());
  CHECK(h.tensors.size() == 4);
  CHECK(h.tensors[2].dtype == SdxDtype::kQ8G128);
  CHECK(h.tensors[3].dtype == SdxDtype::kQ4G64);
  CHECK(h.tensors[3].bytes == 520);
  CHECK(h.tensors[1].shape == (std::vector<uint64_t>{2, 64}));
}

TEST_CASE("sdx: header format errors") {
  using sydrix::Code;
  {
    const auto path = tmp_file("header_not_json.sdx");
    write_sdx(path, "{not json", 1, 0);
    CHECK(sydrix::format::read_sdx_header(path).status().code() == Code::kFormat);
  }
  auto h = valid_header();
  h["format"] = "gguf";
  CHECK(header_code("header_bad_format.sdx", h) == Code::kFormat);

  h = valid_header();
  h.erase("model_id");
  CHECK(header_code("header_no_model_id.sdx", h) == Code::kFormat);

  h = valid_header();
  h["arch"] = nullptr;
  CHECK(header_code("header_null_arch.sdx", h) == Code::kFormat);

  h = valid_header();
  h["tensors"][1]["bytes"] = 255;
  CHECK(header_code("header_bad_bytes.sdx", h) == Code::kFormat);

  h = valid_header();
  h["tensors"][1]["offset"] = 300;
  CHECK(header_code("header_misaligned.sdx", h) == Code::kFormat);

  h = valid_header();
  h["tensors"][1]["name"] = "norm";
  CHECK(header_code("header_dup_name.sdx", h) == Code::kFormat);

  h = valid_header();
  h["tensors"][2]["offset"] = 256;  // overlaps w_f16
  CHECK(header_code("header_overlap.sdx", h) == Code::kFormat);

  h = valid_header();
  h["tensors"][0]["xxh64"] = "ABC";
  CHECK(header_code("header_bad_hash.sdx", h) == Code::kFormat);

  h = valid_header();
  h["tensors"][0]["shape"] = json::array({0});
  CHECK(header_code("header_zero_dim.sdx", h) == Code::kFormat);

  CHECK(header_code("header_short_blob.sdx", valid_header(), kValidBlobBytes - 1) == Code::kFormat);
}

TEST_CASE("sdx: unknown dtype / layout are unsupported") {
  using sydrix::Code;
  auto h = valid_header();
  h["tensors"][1]["dtype"] = "q3k";
  CHECK(header_code("header_unknown_dtype.sdx", h) == Code::kUnsupported);

  h = valid_header();
  h["tensors"][1]["layout"] = "tile8x8";
  CHECK(header_code("header_unknown_layout.sdx", h) == Code::kUnsupported);
}

// ---------------------------------------------------------------------------
// Real converted model (skipped when $SYDRIX_HOME/models/qwen3-0.6b/f16.sdx is absent):
// the Rust converter's output must pass the C++ reader's format checks (sdx-format.md §2.6).
// ---------------------------------------------------------------------------
TEST_CASE("sdx: converted qwen3-0.6b f16 header") {
  const char* home_env = std::getenv("SYDRIX_HOME");
  const char* user_home = std::getenv("HOME");
  fs::path home = home_env != nullptr    ? fs::path(home_env)
                  : user_home != nullptr ? fs::path(user_home) / ".sydrix"
                                         : fs::path();
  const fs::path path = home / "models" / "qwen3-0.6b" / "f16.sdx";
  if (home.empty() || !fs::exists(path)) {
    std::fprintf(stderr, "  skip: %s not found (run `sydrix convert Qwen/Qwen3-0.6B`)\n",
                 path.c_str());
    return;
  }
  const auto header = sydrix::format::read_sdx_header(path);
  CHECK(header.is_ok());
  if (!header.is_ok()) {
    std::fprintf(stderr, "  %s\n", header.status().message().c_str());
    return;
  }
  const auto& h = header.value();
  CHECK(h.model_id == "qwen3-0.6b");
  CHECK(h.arch["hidden"] == 1024);
  CHECK(h.arch["layers"]["repeat"] == 28);
  CHECK(h.tensors.size() == 1 + 28 * 8 + 1);  // tok_embd, 8 per layer, output_norm (tied)
  bool saw_qkv = false;
  for (const auto& t : h.tensors) {
    CHECK(t.layout == sydrix::format::SdxLayout::kRowMajor);
    CHECK(t.dtype == (t.shape.size() == 1 ? SdxDtype::kF32 : SdxDtype::kF16));
    if (t.name == "layers.27.attn.qkv") {
      saw_qkv = true;
      CHECK(t.shape == (std::vector<uint64_t>{4096, 1024}));
    }
  }
  CHECK(saw_qkv);
  CHECK(h.file.data_offset + h.tensors.back().offset + h.tensors.back().bytes == h.file.file_bytes);
}
