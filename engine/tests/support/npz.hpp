#pragma once
// Minimal reader for numpy .npz archives written by np.savez (stored, uncompressed zip entries,
// zip64 allowed). Test-only: used to compare against tools/golden dumps.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sydrix::test {

struct NpyArray {
  std::string descr;  // e.g. "<f4", "<i4"
  std::vector<size_t> shape;
  std::vector<uint8_t> data;

  [[nodiscard]] size_t size() const;
  [[nodiscard]] std::vector<float> f32() const;    // requires "<f4"
  [[nodiscard]] std::vector<int32_t> i32() const;  // requires "<i4" (or "<i8", narrowed)
};

class Npz {
 public:
  // nullopt (with a message on stderr) if the file is missing or not a supported archive.
  static std::optional<Npz> open(const std::filesystem::path& path);

  [[nodiscard]] bool has(const std::string& name) const;
  // Name without the ".npy" suffix; aborts the test process if absent.
  [[nodiscard]] const NpyArray& at(const std::string& name) const;

 private:
  std::map<std::string, NpyArray> arrays_;
};

}  // namespace sydrix::test
