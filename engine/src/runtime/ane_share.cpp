#include "runtime/ane_share.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

AneShare::AneShare(backends::metal::MetalDevice& gpu, resource::MemoryLedger& ledger,
                   const ExecutionPlan& plan, std::optional<ProductsArtifact> products,
                   std::optional<OffloadArtifact> split, double reclaimed_by)
    : gpu_(gpu), ledger_(ledger), plan_(plan), reclaimed_by_(reclaimed_by) {
  if (products) {
    products_found_ = std::make_shared<const ProductsArtifact>(std::move(*products));
  }
  if (split) {
    split_ = std::make_shared<const OffloadArtifact>(std::move(*split));
  }
}

std::shared_ptr<AneOffload> AneShare::offload() const {
  std::lock_guard lock(mu_);
  return offload_;
}

std::shared_ptr<AneProducts> AneShare::products() const {
  std::lock_guard lock(mu_);
  return products_;
}

bool AneShare::loaded() const {
  std::lock_guard lock(mu_);
  return offload_ != nullptr || products_ != nullptr;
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
  load_products();
  load_graphs();
}

void AneShare::load_products() {
  std::shared_ptr<const ProductsArtifact> found;
  std::shared_ptr<AneProducts> part;
  uint64_t epoch = 0;
  {
    std::lock_guard lock(mu_);
    found = products_found_;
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
      if (products_found_ == found) {
        products_found_.reset();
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

void AneShare::load_graphs() {
  std::shared_ptr<const OffloadArtifact> found;
  std::shared_ptr<AneOffload> part;
  uint64_t yielded = 0;
  uint64_t epoch = 0;
  {
    std::lock_guard lock(mu_);
    found = split_;
    part = offload_;
    yielded = yielded_bytes_;
    epoch = epoch_;
  }
  if (found == nullptr) {
    return;
  }
  const auto& m = found->manifest;
  if (part != nullptr) {
    if (part->graphs() == m.graphs.size()) {
      return;
    }
    // Some graphs are loaded already; it takes room for all of them to start over.
    if (ledger_.available() + part->bytes() < m.bytes()) {
      return;
    }
    std::shared_ptr<AneOffload> old;
    {
      std::lock_guard lock(mu_);
      if (offload_ == part) {
        old = std::move(offload_);
      }
    }
    part.reset();
  } else if (ledger_.available() < yielded) {
    // A session has just pushed them out: not back in part, for the next session to push out.
    return;
  }
  wait_for(m.bytes());
  auto created = AneOffload::create(gpu_, ledger_, *found);
  if (!created.is_ok()) {
    log::warn("prefill runs on the GPU alone: " + created.status().message());
    if (created.status().code() != Code::kOutOfMemory) {
      std::lock_guard lock(mu_);
      if (split_ == found) {
        split_.reset();
      }
    }
    return;
  }
  std::shared_ptr<AneOffload> offload = std::move(created.value());
  const std::string text =
      "prefill shares " + std::to_string(offload->layers()) + " layers with the Neural Engine (" +
      m.framework + ", " + std::to_string(offload->graphs()) + " graphs, " +
      std::to_string(m.weight_bits) + "-bit weights, " + resource::format_bytes(offload->bytes()) +
      (offload->graphs() == m.graphs.size()
           ? ")"
           : "; no memory for all " + std::to_string(m.graphs.size()) + ")");
  bool installed = false;
  {
    std::lock_guard lock(mu_);
    if (epoch_ == epoch) {
      offload_ = std::move(offload);
      yielded_bytes_ = 0;
      installed = true;
    }
  }
  // Not installed: a yield or retire came first, and what was made is freed here.
  if (installed) {
    log::info(text);
  }
}

void AneShare::yield() {
  std::shared_ptr<AneOffload> graphs;  // freed outside the lock, or by the pass that still uses it
  std::shared_ptr<AneProducts> products;
  {
    std::lock_guard lock(mu_);
    graphs = std::move(offload_);
    products = std::move(products_);
    if (graphs != nullptr) {
      yielded_bytes_ = graphs->bytes();
    }
    ++epoch_;
  }
  if (graphs != nullptr || products != nullptr) {
    log::info("the Neural Engine gives its memory back");
  }
}

void AneShare::retire(std::string_view reason) {
  std::shared_ptr<AneOffload> graphs;  // freed outside the lock, or by the pass that still uses it
  std::shared_ptr<AneProducts> products;
  {
    std::lock_guard lock(mu_);
    products_found_.reset();
    split_.reset();
    graphs = std::move(offload_);
    products = std::move(products_);
    yielded_bytes_ = 0;
    ++epoch_;
  }
  if (graphs != nullptr || products != nullptr) {
    log::warn("prefill runs on the GPU alone from now on: " + std::string(reason));
  }
}

}  // namespace sydrix::runtime
