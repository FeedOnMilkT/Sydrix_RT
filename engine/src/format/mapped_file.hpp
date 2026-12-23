#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "core/status.hpp"

namespace sydrix::format {

// Read-only mmap of a file or of its first bytes. The mapping length is rounded up to the VM page
// size so the region can back a no-copy Metal buffer; bytes past EOF in the last page read as zero.
class MappedFile {
 public:
  static Result<std::unique_ptr<MappedFile>> open(const std::filesystem::path& path,
                                                  uint64_t first_bytes = UINT64_MAX);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  [[nodiscard]] const uint8_t* data() const { return data_; }
  [[nodiscard]] uint64_t size() const { return size_; }                // file bytes
  [[nodiscard]] uint64_t mapped_size() const { return mapped_size_; }  // page-rounded

 private:
  MappedFile() = default;

  const uint8_t* data_ = nullptr;
  uint64_t size_ = 0;
  uint64_t mapped_size_ = 0;
};

}  // namespace sydrix::format
