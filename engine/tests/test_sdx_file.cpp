#include <cstdint>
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
  std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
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
