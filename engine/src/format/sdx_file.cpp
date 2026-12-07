#include "format/sdx_file.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <system_error>

namespace sydrix::format {

namespace {

// .sdx is little-endian; Apple Silicon is little-endian, so a plain copy is correct here.
template <typename T>
T read_le(const unsigned char* bytes) {
  T value{};
  std::memcpy(&value, bytes, sizeof(T));
  return value;
}

}  // namespace

Result<SdxFileInfo> inspect_sdx(const std::filesystem::path& path) {
  std::error_code ec;
  const auto file_bytes = std::filesystem::file_size(path, ec);
  if (ec) {
    return Status(Code::kIo, "cannot stat " + path.string() + ": " + ec.message());
  }
  if (file_bytes < kSdxPreambleBytes) {
    return Status(Code::kFormat, "file too small to be .sdx: " + path.string());
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(Code::kIo, "cannot open " + path.string());
  }
  std::array<unsigned char, kSdxPreambleBytes> preamble{};
  in.read(reinterpret_cast<char*>(preamble.data()), static_cast<std::streamsize>(preamble.size()));
  if (!in) {
    return Status(Code::kIo, "cannot read preamble of " + path.string());
  }

  if (std::memcmp(preamble.data(), kSdxMagic, sizeof(kSdxMagic)) != 0) {
    return Status(Code::kFormat, "bad magic (expected SYDX): " + path.string());
  }

  SdxFileInfo info;
  info.format_version = read_le<uint32_t>(preamble.data() + 4);
  info.header_bytes = read_le<uint64_t>(preamble.data() + 8);
  info.file_bytes = file_bytes;
  info.data_offset = align_up(kSdxPreambleBytes + info.header_bytes, kSdxDataAlignment);

  if (info.format_version != kSdxFormatVersion) {
    return Status(Code::kUnsupported,
                  "unsupported .sdx version " + std::to_string(info.format_version));
  }
  if (info.header_bytes == 0 || kSdxPreambleBytes + info.header_bytes > file_bytes) {
    return Status(Code::kFormat, "header length out of range in " + path.string());
  }
  if (info.data_offset > file_bytes) {
    return Status(Code::kFormat, "data blob offset beyond end of file in " + path.string());
  }

  char first = 0;
  in.read(&first, 1);
  if (!in || first != '{') {
    return Status(Code::kFormat, "header is not a JSON object in " + path.string());
  }
  return info;
}

}  // namespace sydrix::format
