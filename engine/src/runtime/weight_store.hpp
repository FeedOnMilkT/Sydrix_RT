#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <utility>

#include "backends/metal/metal_device.hpp"
#include "backends/metal/residency.hpp"
#include "backends/metal/weight_views.hpp"
#include "core/status.hpp"
#include "format/mapped_file.hpp"
#include "format/read_ahead.hpp"
#include "format/sdx_file.hpp"
#include "resource/memory.hpp"

namespace sydrix::runtime {

// The weights of a model from the reservation to giving them back: the memory that the ledger
// granted for them, the mapped file, the read-ahead that fills the page cache, the Metal buffers
// around the mapping, and the keeper that holds them wired while the GPU is idle. The
// members are declared in the order that the implicit destructor needs: the keeper (a thread that
// reads the others) goes first and the reservation last, after the mapping is gone.
//
// Lives on the heap and never moves: the keeper's thread holds a pointer to it.
class WeightStore {
 public:
  struct Options {
    bool verify_checksums = false;  // xxh64 of every tensor (slow)
    // The weights stay wired for this long after the GPU last used them (0 = no keeper).
    double keep_seconds = 0.0;
    // Asked by the read-ahead and by the keeper, on their own threads: true makes them let go.
    std::function<bool()> throttled;
    // The time source of used(), which has to be the ledger's (MemoryLedger::set_clock). Empty:
    // core::monotonic_seconds. For tests.
    std::function<double()> clock;
  };

  // Maps the first `weights_end` bytes of `path`, which `header` describes, around `reservation`
  // (what the ledger granted for them; given back with the store). A file that is not what
  // `header` says, or whose checksums are wrong, is refused.
  static Result<std::unique_ptr<WeightStore>> open(backends::metal::MetalDevice& gpu,
                                                   const std::filesystem::path& path,
                                                   const format::SdxHeader& header,
                                                   uint64_t weights_end,
                                                   resource::Reservation reservation,
                                                   const Options& options);
  ~WeightStore() = default;
  WeightStore(const WeightStore&) = delete;
  WeightStore& operator=(const WeightStore&) = delete;

  [[nodiscard]] const backends::metal::WeightViews& views() const { return *views_; }
  // What the ledger holds for the weights.
  [[nodiscard]] uint64_t bytes() const { return reservation_.bytes(); }

  // The GPU has run over the weights, or is about to: the one place that says so. Tells the keeper,
  // and the ledger until when the system cannot take the memory back: the earliest time at which
  // it may, that is the last use plus what the keeper holds for, or without a keeper plus the
  // 9 s after which macOS lets go of what the GPU has not touched (residency.hpp). Too late would
  // count the memory twice, too early only refuses growth. Allocates nothing and makes no
  // system call: it runs for every token. It takes no lock either, but for the keeper's, held for
  // a moment by the first token after a pause, when the keeper is asleep. One thread at a time, as
  // the session that calls it.
  void used();
  // When used() last ran, on the clock of the ledger; 0 before the first call.
  [[nodiscard]] double last_used() const { return last_used_.load(std::memory_order_relaxed); }
  // Whether a keeper holds the weights wired between two uses.
  [[nodiscard]] bool keeping() const { return keeper_ != nullptr; }

  // How long macOS takes to let go of what the GPU has not touched, less a second.
  static constexpr double kLetGoSeconds = 9.0;

 private:
  explicit WeightStore(resource::Reservation reservation, const Options& options)
      : reservation_(std::move(reservation)),
        keep_seconds_(options.keep_seconds),
        throttled_(options.throttled),
        clock_(options.clock) {}
  [[nodiscard]] double now() const;
  // Runs on the keeper's thread: lets go under pressure, and says so to the ledger.
  bool yield_under_pressure();

  resource::Reservation reservation_;  // given back after the mapping is gone
  std::unique_ptr<format::MappedFile> file_;
  std::unique_ptr<format::ReadAhead> read_ahead_;        // reads the file that file_ maps
  std::unique_ptr<backends::metal::WeightViews> views_;  // of file_'s memory
  const double keep_seconds_;
  const std::function<bool()> throttled_;
  const std::function<double()> clock_;
  // Read by the keeper's thread as well, so atomic, and declared before the keeper.
  std::atomic<double> last_used_{0.0};
  std::atomic<bool> yielded_{false};  // the keeper has let go and is not asked to hold again
  std::unique_ptr<backends::metal::ResidencyKeeper> keeper_;  // of views_; goes first
};

}  // namespace sydrix::runtime
