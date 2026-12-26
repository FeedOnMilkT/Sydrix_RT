#include "runtime/ane_share.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

AneShare::AneShare(backends::metal::MetalDevice& gpu, resource::MemoryLedger& ledger,
                   const ExecutionPlan& plan, std::optional<ProductsArtifact> products,
                   double reclaimed_by)
    : gpu_(gpu), ledger_(ledger), plan_(plan), reclaimed_by_(reclaimed_by) {
  if (products) {
    found_ = std::make_shared<const ProductsArtifact>(std::move(*products));
  }
}

std::shared_ptr<AneProducts> AneShare::products() const {
  std::lock_guard lock(mu_);
  return products_;
}

bool AneShare::loaded() const {
  std::lock_guard lock(mu_);
  return products_ != nullptr;
}

void AneShare::wait_for(uint64_t bytes) const {
  ledger_.wait_available(bytes, std::max(0.0, reclaimed_by_ - core::monotonic_seconds()));
}

void AneShare::load() {
  {
    std::lock_guard lock(mu_);
    if (loading_) {
      return;
    }
    loading_ = true;
  }
  // Lets the next load() start once this one has returned, whichever way it returns.
  struct Done {
    AneShare& share;
    ~Done() {
      std::lock_guard lock(share.mu_);
      share.loading_ = false;
    }
  } done{*this};
  load_missing();
}

void AneShare::load_missing() {
  std::shared_ptr<const ProductsArtifact> found;
  std::shared_ptr<AneProducts> part;
  uint64_t epoch = 0;
  {
    std::lock_guard lock(mu_);
    found = found_;
    part = products_;
    epoch = epoch_;
  }
  if (found == nullptr) {
    return;
  }
  const size_t sets = found->manifest.sets.size();
  if (part != nullptr && part->sets() == sets) {
    return;
  }
  const uint64_t all = AneProducts::bytes_of(*found, plan_);
  if (part != nullptr) {
    // Some sets are loaded already; it takes room for all of them to start over.
    const uint64_t more = all - std::min(all, part->bytes());
    if (ledger_.admission_view(more, resource::Need::kUseful).available < more) {
      return;
    }
    std::shared_ptr<AneProducts> old;  // freed here, by the pass that uses it, or both
    {
      std::lock_guard lock(mu_);
      if (products_ == part) {
        old = std::move(products_);
      }
    }
    part.reset();
  }
  wait_for(all);
  auto created = AneProducts::create(gpu_, ledger_, plan_, *found);
  if (!created.is_ok()) {
    log::warn("prefill runs on the GPU alone: " + created.status().message());
    if (created.status().code() != Code::kOutOfMemory) {
      std::lock_guard lock(mu_);
      if (found_ == found) {
        found_.reset();
      }
    }
    return;
  }
  std::shared_ptr<AneProducts> products = std::move(created.value());
  const std::string text =
      "the Neural Engine takes matrix products of prefill (" + found->manifest.framework +
      ", graphs for " + std::to_string(products->sets()) + " chunk sizes, " +
      resource::format_bytes(products->bytes()) +
      (products->sets() == sets ? ")" : "; no memory for all " + std::to_string(sets) + ")");
  bool installed = false;
  {
    std::lock_guard lock(mu_);
    if (epoch_ == epoch) {
      products_ = std::move(products);
      installed = true;
    }
  }
  // Not installed: a yield or retire came first, and what was made is freed here.
  if (installed) {
    log::info(text);
  }
}

void AneShare::yield() {
  std::shared_ptr<AneProducts> products;  // freed outside the lock, or by the pass that uses it
  {
    std::lock_guard lock(mu_);
    products = std::move(products_);
    ++epoch_;
  }
  if (products != nullptr) {
    log::info("the Neural Engine gives its memory back");
  }
}

void AneShare::retire(std::string_view reason) {
  std::shared_ptr<AneProducts> products;  // freed outside the lock, or by the pass that uses it
  {
    std::lock_guard lock(mu_);
    found_.reset();
    products = std::move(products_);
    ++epoch_;
  }
  if (products != nullptr) {
    log::warn("prefill runs on the GPU alone from now on: " + std::string(reason));
  }
}

}  // namespace sydrix::runtime
