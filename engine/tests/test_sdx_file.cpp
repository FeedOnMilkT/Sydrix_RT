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
  REQUIRE(info.is_ok());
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
        // q8_0 [2,128]: qs 256 B, scales at 256 (8 groups x 2 B) => 272
        tensor_entry("w_q8", "q8_0", {2, 128}, 512, 272),
        // q4_k [2,256]: one super-block per row: qs 256 B, scales at 256 (2 x 12 B),
        // dm at 512 (2 x 4 B) => 520
        tensor_entry("w_q4", "q4_k", {2, 256}, 1024, 520)}},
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
  // Planes are padded once per tensor: 4 super-blocks per row, 151936 * 4 * 144 bytes.
  CHECK(tensor_bytes(SdxDtype::kQ4K, embd).value() == 87515136);
  const std::vector<uint64_t> qkv = {4096, 1024};
  CHECK(tensor_bytes(SdxDtype::kQ8_0, qkv).value() == 4096ULL * 1024 + 4096ULL * 32 * 2);
  CHECK(tensor_bytes(SdxDtype::kF16, qkv).value() == 4096ULL * 1024 * 2);
  // q8_0: same numbers as crates/sydrix-convert/src/sdx.rs; the Qwen3-0.6B embedding is exactly
  // as large as its GGUF block_q8_0 form (34 bytes per 32 weights).
  const std::vector<uint64_t> small = {2, 128};
  CHECK(tensor_bytes(SdxDtype::kQ8_0, small).value() == 272);
  CHECK(tensor_bytes(SdxDtype::kQ8_0, embd).value() == 165306368);
  CHECK(tensor_bytes(SdxDtype::kQ8_0, std::vector<uint64_t>{2, 48}).status().code() ==
        sydrix::Code::kFormat);
  CHECK(sydrix::format::parse_dtype("q8_0") == SdxDtype::kQ8_0);
  // K-quants (same numbers as sdx.rs): padded planes for one super-block per row, GGUF size
  // (Q4_K 144 / Q6_K 210 bytes per 256 weights) for real tensors.
  const std::vector<uint64_t> one_block = {2, 256};
  CHECK(tensor_bytes(SdxDtype::kQ4K, one_block).value() == 520);
  CHECK(tensor_bytes(SdxDtype::kQ6K, one_block).value() == 772);
  CHECK(tensor_bytes(SdxDtype::kQ6K, small).status().code() == sydrix::Code::kFormat);
  CHECK(tensor_bytes(SdxDtype::kQ6K, embd).value() == 151936ULL * 4 * 210);
  CHECK(tensor_bytes(SdxDtype::kQ4K, qkv).value() == 4096ULL * 4 * 144);
  CHECK(sydrix::format::plane_offset(SdxDtype::kQ6K, 2 * 256, 3) == 768);
  CHECK(sydrix::format::parse_dtype("q4_k") == SdxDtype::kQ4K);
  CHECK(sydrix::format::parse_dtype("q6_k") == SdxDtype::kQ6K);
  const std::vector<uint64_t> vec = {1024};
  CHECK(tensor_bytes(SdxDtype::kF32, vec).value() == 4096);
  CHECK(tensor_bytes(SdxDtype::kQ8_0, vec).status().code() == sydrix::Code::kFormat);
  const std::vector<uint64_t> odd = {8, 96};  // 96 is not a multiple of the 256-wide super-block
  CHECK(tensor_bytes(SdxDtype::kQ4K, odd).status().code() == sydrix::Code::kFormat);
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
  CHECK(h.tensors[2].dtype == SdxDtype::kQ8_0);
  CHECK(h.tensors[3].dtype == SdxDtype::kQ4K);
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
// Real converted model (skipped when $SYDRIX_HOME/models/qwen3-0.6b/q4_k_m.sdx is absent):
// the Rust converter's output must pass the C++ reader's format checks (sdx-format.md §2.6).
// unsloth's Q4_K_M keeps Q6_K attn_v / ffn_down in 14 of 28 layers, so those layers store QKV as
// row parts (Q+K q4_k, V q6_k) and down as q6_k.
// ---------------------------------------------------------------------------
TEST_CASE("sdx: converted qwen3-0.6b q4_k_m header") {
  const char* home_env = std::getenv("SYDRIX_HOME");
  const char* user_home = std::getenv("HOME");
  fs::path home = home_env != nullptr    ? fs::path(home_env)
                  : user_home != nullptr ? fs::path(user_home) / ".sydrix"
                                         : fs::path();
  const fs::path path = home / "models" / "qwen3-0.6b" / "q4_k_m.sdx";
  if (home.empty() || !fs::exists(path)) {
    std::fprintf(stderr,
                 "  %s not found; create it with: sydrix convert unsloth/Qwen3-0.6B-GGUF "
                 "--gguf Qwen3-0.6B-Q4_K_M.gguf\n",
                 path.c_str());
    SKIP_ASSET("converted qwen3-0.6b q4_k_m model not installed");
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
  // tok_embd, output_norm (tied); 8 per layer, plus one more where QKV is split into two parts.
  CHECK(h.tensors.size() == 2 + 28 * 8 + 14);
  bool saw_qkv = false;
  bool saw_parts = false;
  for (const auto& t : h.tensors) {
    CHECK(t.layout == sydrix::format::SdxLayout::kRowMajor);
    if (t.shape.size() == 1) {
      CHECK(t.dtype == SdxDtype::kF32);
    } else {
      CHECK((t.dtype == SdxDtype::kQ4K || t.dtype == SdxDtype::kQ6K));
    }
    if (t.name == "layers.3.attn.qkv") {  // all Q4_K in layer 3
      saw_qkv = true;
      CHECK(t.shape == (std::vector<uint64_t>{4096, 1024}));
      CHECK(t.dtype == SdxDtype::kQ4K);
    }
    if (t.name == "layers.27.attn.qkv.part1") {  // V rows, Q6_K
      saw_parts = true;
      CHECK(t.shape == (std::vector<uint64_t>{1024, 1024}));
      CHECK(t.dtype == SdxDtype::kQ6K);
    }
  }
  CHECK(saw_parts);
  CHECK(saw_qkv);
  CHECK(h.file.data_offset + h.tensors.back().offset + h.tensors.back().bytes == h.file.file_bytes);
}
