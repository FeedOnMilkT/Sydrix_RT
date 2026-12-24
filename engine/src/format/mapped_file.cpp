#include "format/mapped_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>

namespace sydrix::format {

namespace {

std::string errno_text() { return std::strerror(errno); }

}  // namespace

Result<std::unique_ptr<MappedFile>> MappedFile::open(const std::filesystem::path& path,
                                                     uint64_t first_bytes) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return Status(Code::kIo, "cannot open " + path.string() + ": " + errno_text());
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const auto msg = errno_text();
    ::close(fd);
    return Status(Code::kIo, "cannot stat " + path.string() + ": " + msg);
  }
  if (st.st_size <= 0) {
    ::close(fd);
    return Status(Code::kFormat, path.string() + " is empty");
  }
  const auto page = static_cast<uint64_t>(::getpagesize());
  const auto size = static_cast<uint64_t>(st.st_size);
  const uint64_t mapped = (std::min(size, first_bytes) + page - 1) / page * page;
  // Shared, though nobody writes: the GPU driver locks pages as if it would, and a private mapping
  // answers that with a copy of every page, in memory that can only be compressed or swapped.
  // The ledger counts on it: see Reservation::mark_taken().
  void* addr = ::mmap(nullptr, mapped, PROT_READ, MAP_SHARED, fd, 0);
  const auto map_errno = errno;
  ::close(fd);
  if (addr == MAP_FAILED) {
    return Status(Code::kIo, "mmap failed for " + path.string() + ": " + std::strerror(map_errno));
  }
  std::unique_ptr<MappedFile> file(new MappedFile());
  file->data_ = static_cast<const uint8_t*>(addr);
  file->size_ = size;
  file->mapped_size_ = mapped;
  return file;
}

MappedFile::~MappedFile() {
  if (data_ != nullptr) {
    ::munmap(const_cast<uint8_t*>(data_), mapped_size_);
  }
}

}  // namespace sydrix::format
