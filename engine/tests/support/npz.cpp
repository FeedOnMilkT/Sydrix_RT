#include "support/npz.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace sydrix::test {

namespace {

uint16_t u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t u64(const uint8_t* p) { return u32(p) | (static_cast<uint64_t>(u32(p + 4)) << 32); }

bool parse_npy(const uint8_t* p, uint64_t n, NpyArray& out) {
  if (n < 10 || std::memcmp(p, "\x93NUMPY", 6) != 0) {
    return false;
  }
  const uint8_t major = p[6];
  uint64_t header_len = 0;
  uint64_t start = 0;
  if (major == 1) {
    header_len = u16(p + 8);
    start = 10;
  } else {
    header_len = u32(p + 8);
    start = 12;
  }
  if (start + header_len > n) {
    return false;
  }
  const std::string header(reinterpret_cast<const char*>(p + start), header_len);
  const auto d = header.find("'descr':");
  const auto q1 = header.find('\'', d + 8);
  const auto q2 = header.find('\'', q1 + 1);
  if (d == std::string::npos || q1 == std::string::npos || q2 == std::string::npos) {
    return false;
  }
  out.descr = header.substr(q1 + 1, q2 - q1 - 1);
  if (header.find("'fortran_order': False") == std::string::npos) {
    return false;
  }
  const auto s = header.find("'shape': (");
  const auto e = header.find(')', s);
  if (s == std::string::npos || e == std::string::npos) {
    return false;
  }
  std::string dims = header.substr(s + 10, e - s - 10);
  out.shape.clear();
  size_t pos = 0;
  while (pos < dims.size()) {
    while (pos < dims.size() && (dims[pos] == ' ' || dims[pos] == ',')) {
      ++pos;
    }
    if (pos >= dims.size()) {
      break;
    }
    size_t used = 0;
    out.shape.push_back(std::stoull(dims.substr(pos), &used));
    pos += used;
  }
  out.data.assign(p + start + header_len, p + n);
  return true;
}

}  // namespace

size_t NpyArray::size() const {
  size_t n = 1;
  for (const auto d : shape) {
    n *= d;
  }
  return n;
}

std::vector<float> NpyArray::f32() const {
  if (descr != "<f4" || data.size() != size() * 4) {
    std::fprintf(stderr, "npz: expected <f4, got %s\n", descr.c_str());
    std::abort();
  }
  std::vector<float> v(size());
  std::memcpy(v.data(), data.data(), data.size());
  return v;
}

std::vector<int32_t> NpyArray::i32() const {
  std::vector<int32_t> v(size());
  if (descr == "<i4" && data.size() == size() * 4) {
    std::memcpy(v.data(), data.data(), data.size());
  } else if (descr == "<i8" && data.size() == size() * 8) {
    for (size_t i = 0; i < v.size(); ++i) {
      v[i] = static_cast<int32_t>(static_cast<int64_t>(u64(data.data() + 8 * i)));
    }
  } else {
    std::fprintf(stderr, "npz: expected <i4/<i8, got %s\n", descr.c_str());
    std::abort();
  }
  return v;
}

std::optional<Npz> Npz::open(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::nullopt;
  }
  const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
  const uint64_t size = buf.size();
  const uint8_t* b = buf.data();
  // End of central directory record (no archive comment expected, but scan back anyway).
  int64_t eocd = -1;
  for (int64_t i = static_cast<int64_t>(size) - 22;
       i >= 0 && i + 65557 >= static_cast<int64_t>(size); --i) {
    if (u32(b + i) == 0x06054b50U) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) {
    std::fprintf(stderr, "npz: no end-of-central-directory in %s\n", path.c_str());
    return std::nullopt;
  }
  uint64_t entries = u16(b + eocd + 10);
  uint64_t cd_offset = u32(b + eocd + 16);
  if ((entries == 0xFFFF || cd_offset == 0xFFFFFFFFU) && eocd >= 20 &&
      u32(b + eocd - 20) == 0x07064b50U) {
    const uint64_t z64 = u64(b + eocd - 20 + 8);
    if (z64 + 56 > size || u32(b + z64) != 0x06064b50U) {
      return std::nullopt;
    }
    entries = u64(b + z64 + 32);
    cd_offset = u64(b + z64 + 48);
  }

  Npz npz;
  uint64_t p = cd_offset;
  for (uint64_t e = 0; e < entries; ++e) {
    if (p + 46 > size || u32(b + p) != 0x02014b50U) {
      return std::nullopt;
    }
    const uint16_t method = u16(b + p + 10);
    uint64_t comp = u32(b + p + 20);
    uint64_t uncomp = u32(b + p + 24);
    const uint16_t name_len = u16(b + p + 28);
    const uint16_t extra_len = u16(b + p + 30);
    const uint16_t comment_len = u16(b + p + 32);
    uint64_t local = u32(b + p + 42);
    std::string name(reinterpret_cast<const char*>(b + p + 46), name_len);
    // zip64 extended information: present fields replace the 0xFFFFFFFF placeholders, in order.
    const uint8_t* x = b + p + 46 + name_len;
    const uint8_t* x_end = x + extra_len;
    while (x + 4 <= x_end) {
      const uint16_t id = u16(x);
      const uint16_t len = u16(x + 2);
      if (id == 0x0001) {
        const uint8_t* f = x + 4;
        if (uncomp == 0xFFFFFFFFU) {
          uncomp = u64(f);
          f += 8;
        }
        if (comp == 0xFFFFFFFFU) {
          comp = u64(f);
          f += 8;
        }
        if (local == 0xFFFFFFFFU) {
          local = u64(f);
        }
      }
      x += 4 + len;
    }
    if (method != 0 || comp != uncomp) {
      std::fprintf(stderr, "npz: %s is compressed (use np.savez)\n", name.c_str());
      return std::nullopt;
    }
    if (local + 30 > size || u32(b + local) != 0x04034b50U) {
      return std::nullopt;
    }
    const uint64_t data = local + 30 + u16(b + local + 26) + u16(b + local + 28);
    if (data + comp > size) {
      return std::nullopt;
    }
    if (name.size() > 4 && name.ends_with(".npy")) {
      name.resize(name.size() - 4);
    }
    NpyArray arr;
    if (!parse_npy(b + data, comp, arr)) {
      std::fprintf(stderr, "npz: cannot parse %s\n", name.c_str());
      return std::nullopt;
    }
    npz.arrays_.emplace(name, std::move(arr));
    p += 46 + name_len + extra_len + comment_len;
  }
  return npz;
}

bool Npz::has(const std::string& name) const { return arrays_.count(name) != 0; }

const NpyArray& Npz::at(const std::string& name) const {
  const auto it = arrays_.find(name);
  if (it == arrays_.end()) {
    std::fprintf(stderr, "npz: no array named %s\n", name.c_str());
    std::abort();
  }
  return it->second;
}

}  // namespace sydrix::test
