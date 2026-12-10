#include "format/sdx_file.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <system_error>
#include <unordered_set>

namespace sydrix::format {

namespace {

using nlohmann::json;

// .sdx is little-endian; Apple Silicon is little-endian, so a plain copy is correct here.
template <typename T>
T read_le(const unsigned char* bytes) {
  T value{};
  std::memcpy(&value, bytes, sizeof(T));
  return value;
}

bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) { return !__builtin_mul_overflow(a, b, out); }
bool add_ok(uint64_t a, uint64_t b, uint64_t* out) { return !__builtin_add_overflow(a, b, out); }

Status format_error(const std::string& what) {
  return Status(Code::kFormat, ".sdx header: " + what);
}

// Accessors that never throw (development-conventions.md §5.1): look up `key` in object `obj`.
const json* field(const json& obj, const char* key) {
  const auto it = obj.find(key);
  return it == obj.end() ? nullptr : &*it;
}

const std::string* string_field(const json& obj, const char* key) {
  const json* v = field(obj, key);
  return (v != nullptr && v->is_string()) ? v->get_ptr<const std::string*>() : nullptr;
}

std::optional<uint64_t> uint_field(const json& obj, const char* key) {
  const json* v = field(obj, key);
  if (v == nullptr || !v->is_number_unsigned()) {
    return std::nullopt;
  }
  return *v->get_ptr<const json::number_unsigned_t*>();
}

bool is_hex16(const std::string& s) {
  const auto lower_hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
  return s.size() == 16 && std::all_of(s.begin(), s.end(), lower_hex);
}

Result<SdxTensor> parse_tensor(const json& entry, size_t index) {
  const std::string where = "tensors[" + std::to_string(index) + "]";
  if (!entry.is_object()) {
    return format_error(where + " is not an object");
  }
  SdxTensor t;
  const std::string* name = string_field(entry, "name");
  if (name == nullptr || name->empty()) {
    return format_error(where + ".name missing or not a non-empty string");
  }
  t.name = *name;
  const std::string label = "tensor '" + t.name + "'";

  const std::string* dtype = string_field(entry, "dtype");
  if (dtype == nullptr) {
    return format_error(label + ": dtype missing or not a string");
  }
  const auto parsed_dtype = parse_dtype(*dtype);
  if (!parsed_dtype) {
    return Status(Code::kUnsupported, ".sdx header: " + label + ": unknown dtype '" + *dtype + "'");
  }
  t.dtype = *parsed_dtype;

  const std::string* layout = string_field(entry, "layout");
  if (layout == nullptr) {
    return format_error(label + ": layout missing or not a string");
  }
  const auto parsed_layout = parse_layout(*layout);
  if (!parsed_layout) {
    return Status(Code::kUnsupported,
                  ".sdx header: " + label + ": unknown layout '" + *layout + "'");
  }
  t.layout = *parsed_layout;

  const json* shape = field(entry, "shape");
  if (shape == nullptr || !shape->is_array() || shape->empty()) {
    return format_error(label + ": shape missing or not a non-empty array");
  }
  for (const json& dim : *shape) {
    if (!dim.is_number_unsigned() || *dim.get_ptr<const json::number_unsigned_t*>() == 0) {
      return format_error(label + ": shape dims must be integers >= 1");
    }
    t.shape.push_back(*dim.get_ptr<const json::number_unsigned_t*>());
  }

  const auto offset = uint_field(entry, "offset");
  const auto bytes = uint_field(entry, "bytes");
  if (!offset || !bytes) {
    return format_error(label + ": offset/bytes missing or not unsigned integers");
  }
  t.offset = *offset;
  t.bytes = *bytes;
  if (t.offset % kSdxTensorAlignment != 0) {
    return format_error(label + ": offset " + std::to_string(t.offset) + " is not 256-aligned");
  }
  const auto expected = tensor_bytes(t.dtype, t.shape);
  if (!expected.is_ok()) {
    return format_error(label + ": " + expected.status().message());
  }
  if (expected.value() != t.bytes) {
    return format_error(label + ": bytes " + std::to_string(t.bytes) + " != expected " +
                        std::to_string(expected.value()));
  }

  const std::string* xxh = string_field(entry, "xxh64");
  if (xxh == nullptr || !is_hex16(*xxh)) {
    return format_error(label + ": xxh64 must be 16 lowercase hex chars");
  }
  t.xxh64 = *xxh;
  return t;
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

  if (info.format_version != kSdxFormatVersion) {
    return Status(Code::kUnsupported,
                  "unsupported .sdx version " + std::to_string(info.format_version));
  }
  if (info.header_bytes == 0 || info.header_bytes > file_bytes - kSdxPreambleBytes) {
    return Status(Code::kFormat, "header length out of range in " + path.string());
  }
  info.data_offset = align_up(kSdxPreambleBytes + info.header_bytes, kSdxDataAlignment);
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

std::optional<SdxDtype> parse_dtype(std::string_view name) {
  if (name == "f32") return SdxDtype::kF32;
  if (name == "f16") return SdxDtype::kF16;
  if (name == "q8_0") return SdxDtype::kQ8_0;
  if (name == "q4_k") return SdxDtype::kQ4K;
  if (name == "q6_k") return SdxDtype::kQ6K;
  if (name == "q8g128") return SdxDtype::kQ8G128;
  if (name == "q4g64") return SdxDtype::kQ4G64;
  return std::nullopt;
}

std::optional<SdxLayout> parse_layout(std::string_view name) {
  if (name == "row_major") return SdxLayout::kRowMajor;
  return std::nullopt;
}

Result<uint64_t> tensor_bytes(SdxDtype dtype, std::span<const uint64_t> shape) {
  const Status overflow(Code::kFormat, "tensor size overflows 64 bits");
  uint64_t n = 1;
  for (const uint64_t dim : shape) {
    if (dim == 0) {
      return Status(Code::kFormat, "shape dims must be >= 1");
    }
    if (!mul_ok(n, dim, &n)) {
      return overflow;
    }
  }

  uint64_t out = 0;
  switch (dtype) {
    case SdxDtype::kF32:
    case SdxDtype::kF16: {
      if (shape.size() != 1 && shape.size() != 2) {
        return Status(Code::kFormat, "f32/f16 tensors must be 1-D or 2-D");
      }
      const uint64_t elem = dtype == SdxDtype::kF32 ? 4 : 2;
      if (!mul_ok(n, elem, &out)) {
        return overflow;
      }
      return out;
    }
    case SdxDtype::kQ8_0:
    case SdxDtype::kQ4K:
    case SdxDtype::kQ6K:
    case SdxDtype::kQ8G128:
    case SdxDtype::kQ4G64: {
      const SdxPlanes planes = planes_of(dtype);
      if (shape.size() != 2) {
        return Status(Code::kFormat, "quantized tensors must be 2-D");
      }
      const uint64_t cols = shape[1];
      if (cols % planes.group != 0) {
        return Status(Code::kFormat, "inner dim " + std::to_string(cols) +
                                         " is not a multiple of " + std::to_string(planes.group));
      }
      // Every plane holds at most 1 byte per weight plus alignment padding, so no term below
      // overflows unless the total does.
      const uint64_t groups = n / planes.group;
      for (uint32_t i = 0; i < planes.count; ++i) {
        uint64_t plane = 0;
        if (!mul_ok(groups, planes.bytes[i], &plane) ||
            out > UINT64_MAX - plane - kSdxTensorAlignment) {
          return overflow;
        }
        out = (i == 0 ? 0 : align_up(out, kSdxTensorAlignment)) + plane;
      }
      return out;
    }
  }
  return Status(Code::kInternal, "unhandled dtype");
}

Result<SdxHeader> read_sdx_header(const std::filesystem::path& path) {
  auto info = inspect_sdx(path);
  if (!info.is_ok()) {
    return info.status();
  }
  SdxHeader header;
  header.file = info.value();

  std::string text(header.file.header_bytes, '\0');
  {
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(kSdxPreambleBytes));
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in) {
      return Status(Code::kIo, "cannot read JSON header of " + path.string());
    }
  }

  const json root = json::parse(text, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (root.is_discarded()) {
    return format_error("not valid JSON");
  }
  if (!root.is_object()) {
    return format_error("not a JSON object");
  }

  const std::string* format = string_field(root, "format");
  if (format == nullptr || *format != "sdx") {
    return format_error("\"format\" must be \"sdx\"");
  }
  const std::string* model_id = string_field(root, "model_id");
  if (model_id == nullptr || model_id->empty()) {
    return format_error("\"model_id\" missing or not a non-empty string");
  }
  header.model_id = *model_id;

  const json* converter = field(root, "converter");
  if (converter == nullptr || !converter->is_object() ||
      string_field(*converter, "name") == nullptr ||
      string_field(*converter, "version") == nullptr) {
    return format_error("\"converter\" must be {name: string, version: string}");
  }
  const json* source = field(root, "source");
  if (source == nullptr || !source->is_object() || string_field(*source, "kind") == nullptr ||
      string_field(*source, "id") == nullptr) {
    return format_error("\"source\" must be {kind: string, id: string, revision: string|null}");
  }
  if (const json* file = field(*source, "file"); file != nullptr && !file->is_string()) {
    return format_error("\"source.file\" must be a string");
  }
  for (const char* key : {"arch", "tokenizer", "metadata"}) {
    const json* v = field(root, key);
    if (v == nullptr || !v->is_object()) {
      return format_error(std::string("\"") + key + "\" missing or not an object");
    }
  }
  header.arch = *field(root, "arch");

  const json* tensors = field(root, "tensors");
  if (tensors == nullptr || !tensors->is_array()) {
    return format_error("\"tensors\" missing or not an array");
  }

  const uint64_t blob_bytes = header.file.file_bytes - header.file.data_offset;
  std::unordered_set<std::string> names;
  uint64_t prev_end = 0;
  header.tensors.reserve(tensors->size());
  for (size_t i = 0; i < tensors->size(); ++i) {
    auto tensor = parse_tensor((*tensors)[i], i);
    if (!tensor.is_ok()) {
      return tensor.status();
    }
    SdxTensor& t = tensor.value();
    if (!names.insert(t.name).second) {
      return format_error("duplicate tensor name '" + t.name + "'");
    }
    if (t.offset < prev_end) {
      return format_error("tensor '" + t.name + "' overlaps or is out of offset order");
    }
    uint64_t end = 0;
    if (!add_ok(t.offset, t.bytes, &end) || end > blob_bytes) {
      return format_error("tensor '" + t.name + "' extends beyond end of file");
    }
    prev_end = end;
    header.tensors.push_back(std::move(t));
  }
  return header;
}

}  // namespace sydrix::format
