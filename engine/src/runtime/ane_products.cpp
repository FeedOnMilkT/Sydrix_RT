#include "runtime/ane_products.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

using backends::ane::Element;
using backends::ane::Port;
using backends::metal::BufView;
using backends::metal::CommandStream;
using backends::metal::ExpertRows;
using backends::metal::Int8Rows;
using backends::metal::MetalOps;
using backends::metal::MoeRouting;
using backends::metal::MoeSpec;
using format::AneProduct;

namespace {

// Longest wait for the GPU to reach a call; it only gets there if a command buffer has failed.
constexpr double kReadyTimeoutSeconds = 10.0;
// How often the thread that runs the graphs looks whether the GPU has reached the next one. Being
// notified (MTLSharedEventListener) is no way to wait: after 5 ms without work the notification
// came 7-10 ms late, a tenth of a prefill deep in a context (macOS 27.3.1).
constexpr auto kReadyPoll = std::chrono::microseconds(50);
// Two lanes take three turns per layer each (CommandStream::yield()):
//   1. the rest of the experts of the layer before, then the input of the attention's first product
//   2. the attention, up to the input of its last product
//   3. the routing, the input of the picked experts, and the first part of the other experts
// The first two end with work for the Neural Engine, during which the GPU has the rest of the other
// lane's experts to compute. How much of them is the first part, the calibration finds by trying
// (format::AneProductSet::experts_head).

// Order of the inputs, as in tools/ane/weightless.py.
enum ProductInput : uint8_t { kX, kW, kWScale };
enum ExpertsInput : uint8_t { kExpertsX, kGateUp, kGateUpScale, kDown, kDownScale };

// The rows of each block of a product graph; the rows of block c are the matrix's rows
// [c * block, (c + 1) * block), so that the unpacked weights and the results are as one matrix.
uint32_t block_rows(const AneProduct& g) { return (g.rows + g.groups - 1) / g.groups; }

backends::ane::ProductGraphSpec graph_spec(const AneProduct& g, const std::filesystem::path& dir) {
  backends::ane::ProductGraphSpec s{.path = dir / g.file};
  if (g.kind == AneProduct::Kind::kProduct) {
    const uint32_t block = block_rows(g);
    s.inputs = {{"x", Element::kF16, g.groups, g.cols, g.tokens},
                {"w", Element::kInt8, g.groups, block, g.cols, /*shared=*/true, /*weights=*/true},
                {"w_scale", Element::kF16, g.groups, block, 1, /*shared=*/true, /*weights=*/true}};
    s.output = {"y", Element::kF16, g.groups, block, g.tokens};
    s.instances = kLanes;
  } else {
    s.inputs = {{"x", Element::kF16, g.experts, g.hidden, g.tokens},
                {"gate_up", Element::kInt8, g.experts, 2 * g.inter, g.hidden, false, true},
                {"gate_up_scale", Element::kF16, g.experts, 2 * g.inter, 1, false, true},
                {"down", Element::kInt8, g.experts, g.hidden, g.inter, false, true},
                {"down_scale", Element::kF16, g.experts, g.hidden, 1, false, true}};
    s.output = {"y", Element::kF16, g.experts, g.hidden, g.tokens};
    s.instances = kLanes * g.calls;
  }
  return s;
}

uint64_t surface_bytes(const Port& p) {
  constexpr uint64_t kRowAlign = 64;
  constexpr uint64_t kPage = 16384;
  const uint64_t row = uint64_t{p.cols} * (p.element == Element::kInt8 ? 1 : 2);
  const uint64_t bytes = (row + kRowAlign - 1) / kRowAlign * kRowAlign * p.matrices * p.rows;
  return (bytes + kPage - 1) / kPage * kPage;
}

// `lent`: the weights are in the surfaces of another graph.
uint64_t surface_bytes(const backends::ane::ProductGraphSpec& s, bool lent) {
  uint64_t bytes = s.instances * surface_bytes(s.output);
  for (const auto& p : s.inputs) {
    if (!p.weights || !lent) {
      bytes += (p.shared ? 1 : s.instances) * surface_bytes(p);
    }
  }
  return bytes;
}

// Whether `a` has room for the weights of `b`, as graphs for chunks of different sizes have.
bool lends_weights(const AneProduct& a, const AneProduct& b) {
  return a.kind == b.kind && a.rows == b.rows && a.cols == b.cols && a.of == b.of &&
         a.groups == b.groups && a.experts == b.experts && a.hidden == b.hidden &&
         a.inter == b.inter && a.calls >= b.calls;
}
// Whether `b` is the same graph, with no more calls per layer.
bool covers(const AneProduct& a, const AneProduct& b) {
  return a.file == b.file && a.tokens == b.tokens && lends_weights(a, b);
}
// The graphs of all sets, those of the largest first: they have the most calls, so the others can
// borrow their surfaces.
std::vector<AneProduct> loading_order(const format::AneProducts& m) {
  std::vector<AneProduct> all;
  for (auto set = m.sets.rbegin(); set != m.sets.rend(); ++set) {
    all.insert(all.end(), set->graphs.begin(), set->graphs.end());
  }
  return all;
}

// Every choice of some of the sets, those first with which prompts of all lengths take the least
// part of the GPU's own time by the calibration. There is a handful of sets.
std::vector<std::vector<uint32_t>> best_choices(const format::AneProducts& m) {
  constexpr size_t kPrompts[] = {256, 512, 1024, 2048, 4096};
  struct Choice {
    std::vector<uint32_t> sets;
    double time = 0.0;
  };
  PassPlanner planner(m);
  const auto plan = [&](std::span<const uint32_t> sets, size_t prompt) {
    planner.share_only(sets);
    return planner.milliseconds(prompt, /*context=*/0, /*asleep=*/false);
  };
  std::vector<Choice> choices;
  for (uint32_t bits = 1; bits + 1 < 1U << m.sets.size(); ++bits) {
    Choice& c = choices.emplace_back();
    for (uint32_t i = 0; i < m.sets.size(); ++i) {
      if ((bits >> i & 1U) != 0) {
        c.sets.push_back(i);
      }
    }
    for (const size_t prompt : kPrompts) {
      c.time += plan(c.sets, prompt) / plan({}, prompt);
    }
  }
  std::ranges::stable_sort(choices, {}, &Choice::time);
  std::vector<std::vector<uint32_t>> sets;
  sets.reserve(choices.size());
  for (Choice& c : choices) {
    sets.push_back(std::move(c.sets));
  }
  return sets;
}

uint32_t most_tokens(const format::AneProducts& m) {
  uint32_t most = 0;
  for (const auto& set : m.sets) {
    most = std::max(most, set.tokens);
  }
  return most;
}

// Of xn.
uint64_t residual_bytes(const ExecutionPlan& plan, uint32_t rows) {
  return uint64_t{rows} * plan.arch.hidden * sizeof(float);
}

bool quantized(const format::WeightRef& w) { return format::planes_of(w.dtype).count != 0; }

// Rows [first, first + rows) of a matrix that is no window of another one, where they are.
format::MatrixRef rows_of(const format::MatrixRef& w, uint32_t cols, uint32_t first,
                          uint32_t rows) {
  format::MatrixRef out;
  format::append_rows(w, cols, first, rows, first, out);
  return out;
}

}  // namespace

std::optional<ProductsArtifact> find_products(
    const nlohmann::json& plan, const std::filesystem::path& root, uint32_t weight_bits,
    std::span<const backends::ane::Framework> frameworks) {
  if (!plan.is_null() && plan.value("weight_bits", nlohmann::json()) != weight_bits) {
    return std::nullopt;
  }
  for (const auto& fw : frameworks) {
    const auto dir = root / (std::string(fw.name) + "-" + std::to_string(weight_bits) + "bit");
    const auto old = dir / "products.json";
    std::error_code ec;
    const bool there = plan.is_null() ? std::filesystem::exists(old, ec)
                                      : plan.value("framework", nlohmann::json()) == fw.name;
    if (fw.load_product == nullptr || !there || !fw.available()) {
      continue;
    }
    auto manifest = plan.is_null() ? format::read_ane_products(old)
                                   : format::read_ane_products(plan, "the schedule, neural_engine");
    if (manifest.is_ok() && manifest.value().framework == fw.name) {
      return ProductsArtifact{&fw, dir, std::move(manifest.value())};
    }
    log::warn("ignoring the Neural Engine graphs in " + dir.string() + ": " +
              (manifest.is_ok() ? "made for another framework" : manifest.status().message()));
  }
  return std::nullopt;
}

uint64_t AneProducts::side_bytes(const ExecutionPlan& plan, uint32_t rows) {
  return residual_bytes(plan, rows) + plan.scratch_bytes(rows);
}

uint64_t AneProducts::bytes_of(const ProductsArtifact& artifact, const ExecutionPlan& plan) {
  uint64_t bytes = side_bytes(plan, most_tokens(artifact.manifest));
  const auto all = loading_order(artifact.manifest);
  for (auto g = all.begin(); g != all.end(); ++g) {
    const std::span<const AneProduct> before(all.begin(), g);
    if (std::ranges::any_of(before, [&](const AneProduct& other) { return covers(other, *g); })) {
      continue;
    }
    const bool lent = std::ranges::any_of(
        before, [&](const AneProduct& other) { return lends_weights(other, *g); });
    bytes += g->bytes + surface_bytes(graph_spec(*g, artifact.dir), lent);
  }
  return bytes;
}

AneProducts::Choice AneProducts::choose(const ProductsArtifact& artifact, const ExecutionPlan& plan,
                                        uint64_t available) {
  Choice all{artifact, bytes_of(artifact, plan)};
  if (all.bytes <= available) {
    return all;
  }
  for (const auto& sets : best_choices(artifact.manifest)) {
    Choice fewer{artifact, 0};
    fewer.artifact.manifest.sets.clear();
    for (const uint32_t i : sets) {
      fewer.artifact.manifest.sets.push_back(artifact.manifest.sets[i]);
    }
    fewer.bytes = bytes_of(fewer.artifact, plan);
    if (fewer.bytes <= available) {
      return fewer;
    }
  }
  return all;
}

Result<std::unique_ptr<AneProducts>> AneProducts::create(backends::metal::MetalDevice& gpu,
                                                         resource::MemoryLedger& ledger,
                                                         const ExecutionPlan& plan,
                                                         const ProductsArtifact& artifact) {
  using resource::MemoryLedger;
  // They hold no weights, so it is some hundred MiB, whatever the size of the model: next to one
  // that fills the machine they would never fit otherwise (ADR-016 ⑥).
  const MemoryLedger::Room room{.bytes = bytes_of(artifact, plan), .need = resource::Need::kUseful};
  std::optional<Choice> choice;
  auto granted = ledger.grant(
      "the Neural Engine's surfaces", room,
      [&](const resource::AdmissionView& v) -> Result<std::vector<MemoryLedger::Part>> {
        choice = choose(artifact, plan, v.available);
        return std::vector<MemoryLedger::Part>{
            {resource::MemCategory::kNeuralEngine, choice->bytes}};
      });
  if (!granted.is_ok()) {
    return granted.status();
  }
  std::unique_ptr<AneProducts> o(new AneProducts(choice->artifact.manifest));
  o->reservation_ = std::move(granted.value().front());
  if (auto st = o->load(gpu, plan, choice->artifact); !st.is_ok()) {
    return st;
  }
  o->reservation_.mark_taken();
  return o;
}

Status AneProducts::load(backends::metal::MetalDevice& gpu, const ExecutionPlan& plan,
                         const ProductsArtifact& artifact) {
  const uint32_t rows = most_tokens(artifact.manifest);
  for (const auto& [buffer, bytes] : {std::pair{&side_.xn, residual_bytes(plan, rows)},
                                      {&side_.scratch, plan.scratch_bytes(rows)}}) {
    auto allocated = gpu.new_buffer(bytes);
    if (!allocated.is_ok()) {
      return allocated.status();
    }
    *buffer = std::move(allocated.value());
  }
  const auto all = loading_order(artifact.manifest);
  auto first = static_cast<uint32_t>(all.size());
  for (const auto& set : artifact.manifest.sets) {
    first -= static_cast<uint32_t>(set.graphs.size());
    sets_.push_back(
        {set.tokens, set.experts_head, first, static_cast<uint32_t>(set.graphs.size())});
  }
  graphs_.reserve(all.size());
  for (const auto& g : all) {
    if (const auto same = std::ranges::find_if(
            graphs_, [&](const Graph& other) { return covers(other.spec, g); });
        same != graphs_.end()) {
      graphs_.push_back(*same);
      graphs_.back().spec = g;
      continue;
    }
    auto spec = graph_spec(g, artifact.dir);
    const auto like = std::ranges::find_if(
        graphs_, [&](const Graph& other) { return lends_weights(other.spec, g); });
    const auto lender = like - graphs_.begin();
    if (like != graphs_.end()) {
      spec.like = like->graph.get();
    }
    Graph& graph = graphs_.emplace_back();
    graph.spec = g;
    const uint64_t product = uint64_t{g.groups} * block_rows(g) * g.cols;
    graph.flops =
        2ULL * g.tokens *
        (g.kind == AneProduct::Kind::kProduct ? product : 3ULL * g.experts * g.hidden * g.inter);
    auto loaded = artifact.framework->load_product(spec);
    if (!loaded.is_ok()) {
      return loaded.status();
    }
    graph.graph = std::move(loaded.value());
    const auto wrap = [&](const backends::ane::Surface& s, NS::SharedPtr<MTL::Buffer>& buffer,
                          uint32_t& stride) {
      auto wrapped = gpu.wrap_host_memory(s.data, s.bytes);
      if (!wrapped.is_ok()) {
        return wrapped.status();
      }
      std::memset(s.data, 0, s.bytes);  // a new surface may hold anything
      buffer = std::move(wrapped.value());
      stride = s.stride;
      return Status::ok();
    };
    for (uint32_t i = 0; i < spec.instances; ++i) {
      Instance& in = graph.instances.emplace_back();
      for (uint32_t p = 0; p < spec.inputs.size(); ++p) {
        const Instance* from = spec.inputs[p].shared && i != 0 ? &graph.instances[0]
                               : spec.inputs[p].weights && spec.like != nullptr
                                   ? &graphs_[static_cast<size_t>(lender)].instances[i]
                                   : nullptr;
        if (from != nullptr) {
          in.in[p] = from->in[p];
          in.in_stride[p] = from->in_stride[p];
          continue;
        }
        if (auto st = wrap(graph.graph->input(i, p), in.in[p], in.in_stride[p]); !st.is_ok()) {
          return st;
        }
      }
      if (auto st = wrap(graph.graph->output(i), in.out, in.out_stride); !st.is_ok()) {
        return st;
      }
    }
  }
  bool ok = true;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    ready_[lane] = NS::TransferPtr(gpu.device()->newSharedEvent());
    done_[lane] = NS::TransferPtr(gpu.device()->newSharedEvent());
    ok = ok && ready_[lane] && done_[lane];
    // Two samples per encoder; past the end encoders go untimed.
    if (auto samples = gpu.new_timestamp_buffer(4 * backends::metal::kMaxPassCbs);
        samples.is_ok()) {
      encoder_samples_[lane] = std::move(samples.value());
    }
  }
  if (!ok) {
    return {Code::kDevice, "cannot create a Metal event"};
  }
  // The first call of a graph is slow.
  for (const auto& graph : graphs_) {
    if (auto st = run_call({.graph = &graph}, nullptr); !st.is_ok()) {
      return st;
    }
  }
  return Status::ok();
}

// Without what fills up the graph's fixed shape.
uint64_t AneProducts::used_flops(const Call& call) {
  const auto& g = call.graph->spec;
  uint64_t tokens = call.rows;
  for (uint32_t e = 0; call.picked != nullptr && e < g.experts; ++e) {
    tokens += call.picked[e].count;
  }
  return 2 * tokens *
         (g.kind == AneProduct::Kind::kProduct ? uint64_t{g.rows} * g.cols
                                               : 3ULL * g.hidden * g.inter);
}

Status AneProducts::run_call(const Call& call, core::Trace* trace) {
  const Graph& g = *call.graph;
  const double start = core::monotonic_seconds();
  Status st = g.graph->run(call.instance);
  const double end = core::monotonic_seconds();
  if (!st.is_ok()) {
    failed_ = true;
  }
  busy_seconds_ = busy_seconds_ + (end - start);
  last_used_ = end;
  if (trace != nullptr) {
    trace->add({core::TraceUnit::kAne,
                g.spec.kind == AneProduct::Kind::kProduct ? "product" + std::to_string(g.spec.rows)
                                                          : "experts",
                start, end, 0, used_flops(call), g.flops});
  }
  return st;
}

// ------------------------------------------------------------------------------------------ Lane

class AneProducts::Pass::Lane final : public blocks::ProductUnit {
 public:
  Lane(Pass& pass, uint32_t index, CommandStream& stream)
      : pass_(pass), o_(pass.o_), index_(index), stream_(stream) {}

  bool product(MetalOps& ops, BufView in, const format::MatrixRef& w, BufView out, uint32_t rows,
               uint32_t n, uint32_t k) override {
    const auto it = std::ranges::find_if(pass_.graphs_, [&](const Graph& g) {
      return g.spec.kind == AneProduct::Kind::kProduct && g.spec.of == n && g.spec.cols == k &&
             rows <= g.spec.tokens;
    });
    if (it == pass_.graphs_.end() ||
        !std::ranges::all_of(w.parts, [](const auto& p) { return quantized(p.w); })) {
      return false;
    }
    const uint32_t share = it->spec.rows;
    if (share != n &&
        std::ranges::any_of(w.parts, [](const auto& p) { return p.stored_rows != 0; })) {
      return false;  // a window of matrices: append_rows() cannot cut it again
    }
    const Instance& s = it->instances[index_];
    if (index_ == 0) {
      if (it->unpacked != nullptr) {
        return false;  // the second lane still needs the matrix that is there
      }
      stream_.start_after(it->used_place);
      ops.unpack(share == n ? w : rows_of(w, k, 0, share), k,
                 {{s.in[kW].get()}, {s.in[kWScale].get()}, s.in_stride[kW], s.in_stride[kWScale]});
      it->unpacked = pass_.lane_count_ > 1 ? &w : nullptr;
      it->unpacked_place = stream_.place();
    } else if (std::exchange(it->unpacked, nullptr) == &w) {
      stream_.start_after(it->unpacked_place);
    } else {
      return false;
    }
    // Every block multiplies its own copy of the input.
    const BufView x{s.in[kX].get()};
    for (uint32_t block = 0; block < it->spec.groups; ++block) {
      ops.to_channel_rows(in, x.bytes_at(uint64_t{block} * k * s.in_stride[kX] * sizeof(uint16_t)),
                          rows, k, s.in_stride[kX]);
    }
    add_call({.graph = &*it, .instance = index_, .rows = rows});
    hand_over();
    if (share != n) {
      ops.matmul(in, rows_of(w, k, share, n - share), out, rows, n, k);
    }
    stream_.yield();
    collect(o_.calls_[index_].size());
    if (index_ != 0) {
      it->used_place = stream_.place();
    }
    ops.from_channel_rows(out, {s.out.get()}, rows, share, s.out_stride, n);
    return true;
  }

  void begin_state() override {
    if (index_ != 0) {
      stream_.start_after(pass_.state_place_);
    }
  }
  void end_state() override {
    if (index_ == 0) {
      pass_.state_place_ = stream_.place();
    }
  }

  bool pick_experts(MoeSpec& spec) override {
    spec.head = pass_.lane_count_ > 1 ? pass_.set_.experts_head : 0;
    const auto it = std::ranges::find_if(pass_.graphs_, [&](const Graph& g) {
      return g.spec.kind == AneProduct::Kind::kExperts && g.spec.hidden == spec.hidden &&
             g.spec.inter == spec.inter && g.spec.experts * g.spec.calls <= spec.n_experts;
    });
    if (it == pass_.graphs_.end()) {
      return false;
    }
    experts_ = &*it;
    spec.picks = it->spec.experts * it->spec.calls;
    spec.pick_tokens = it->spec.tokens;
    return true;
  }

  void begin_experts(MetalOps& ops, BufView in, const format::MatrixPart& gate_up,
                     const format::MatrixPart& down, const MoeRouting& r, const MoeSpec& spec,
                     uint32_t rows) override {
    const Graph& g = *experts_;
    for (uint32_t c = 0; c < g.spec.calls; ++c) {
      const uint32_t instance = index_ * g.spec.calls + c;
      const Instance& s = g.instances[instance];
      const uint32_t first = c * g.spec.experts;
      const BufView picked = r.picked.bytes_at(first * sizeof(SdxMoeTile));
      ops.unpack_experts(gate_up, picked, g.spec.experts,
                         {{s.in[kGateUp].get()},
                          {s.in[kGateUpScale].get()},
                          s.in_stride[kGateUp],
                          s.in_stride[kGateUpScale]});
      ops.unpack_experts(down, picked, g.spec.experts,
                         {{s.in[kDown].get()},
                          {s.in[kDownScale].get()},
                          s.in_stride[kDown],
                          s.in_stride[kDownScale]});
      moe_gather(ops, in, r,
                 {{s.in[kExpertsX].get()}, s.in_stride[kExpertsX], g.spec.experts, first}, spec,
                 rows);
      const auto* tiles = static_cast<const uint8_t*>(picked.buf->contents());
      add_call({.graph = &g,
                .instance = instance,
                .picked = tiles == nullptr
                              ? nullptr
                              : reinterpret_cast<const SdxMoeTile*>(tiles + picked.offset)});
    }
    first_experts_call_ = o_.calls_[index_].size() - g.spec.calls + 1;
    hand_over();
  }

  void end_experts(MetalOps& ops, const MoeRouting& r, BufView out, const MoeSpec& spec,
                   uint32_t rows) override {
    const Graph& g = *experts_;
    for (uint32_t c = 0; c < g.spec.calls; ++c) {
      const Instance& s = g.instances[index_ * g.spec.calls + c];
      collect(first_experts_call_ + c);
      moe_add_picked(ops,
                     {{s.out.get()},
                      s.out_stride,
                      g.spec.experts,
                      c * g.spec.experts,
                      static_cast<float>(g.spec.shrink)},
                     r, out, spec, rows);
    }
  }

 private:
  // The inputs of `call` are encoded: it is the next one of the lane.
  void add_call(const Call& call) {
    o_.calls_[index_].push_back(call);
    if (pass_.stepwise_) {
      Status st = stream_.sync();
      if (st.is_ok()) {
        st = o_.run_call(call, nullptr);
      }
      if (pass_.status_.is_ok()) {
        pass_.status_ = st;
      }
    }
  }
  // The Neural Engine may start with the calls added so far.
  void hand_over() {
    if (!pass_.stepwise_) {
      stream_.signal(o_.ready_[index_].get(), o_.calls_before_[index_] + o_.calls_[index_].size());
    }
  }
  void collect(uint64_t call) {
    if (!pass_.stepwise_) {
      stream_.wait_for(o_.done_[index_].get(), o_.calls_before_[index_] + call);
    }
  }

  Pass& pass_;
  AneProducts& o_;
  uint32_t index_;
  CommandStream& stream_;
  const Graph* experts_ = nullptr;  // that pick_experts() chose
  uint64_t first_experts_call_ = 0;
};

// ------------------------------------------------------------------------------------------ Pass

AneProducts::Pass::Pass(AneProducts& products, uint32_t set, uint32_t lanes, bool stepwise,
                        core::Trace* trace)
    : lock_(products.mutex_),
      o_(products),
      set_(products.sets_[set]),
      graphs_(std::span(products.graphs_).subspan(set_.first_graph, set_.graph_count)),
      lane_count_(lanes),
      stepwise_(stepwise),
      trace_(trace) {
  for (auto& calls : o_.calls_) {
    calls.clear();
  }
  for (auto& graph : o_.graphs_) {
    graph.unpacked = nullptr;
    graph.used_place = 0;
  }
}

AneProducts::Pass::~Pass() = default;

blocks::ProductUnit* AneProducts::Pass::unit(uint32_t lane, CommandStream& stream) {
  lanes_[lane] = std::make_unique<Lane>(*this, lane, stream);
  return lanes_[lane].get();
}

Status AneProducts::Pass::serve(size_t count) {
  double idle_since = 0.0;
  while (!stepwise_ && status_.is_ok() && next_[0] + next_[1] < std::min(count, calls())) {
    // Whole products first: their lane has nothing to do without them, while the GPU computes the
    // other experts during those of the Neural Engine.
    int pick = -1;
    bool pick_whole = false;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      const auto& calls = o_.calls_[lane];
      const size_t next = next_[lane];
      if (next == calls.size() ||
          o_.ready_[lane]->signaledValue() < o_.calls_before_[lane] + next + 1) {
        continue;
      }
      const bool whole = calls[next].graph->spec.kind == AneProduct::Kind::kProduct;
      if (pick < 0 || (whole && !pick_whole)) {
        pick = static_cast<int>(lane);
        pick_whole = whole;
      }
    }
    if (pick >= 0) {
      status_ = o_.run_call(o_.calls_[pick][next_[pick]], trace_);
      if (status_.is_ok()) {
        o_.done_[pick]->setSignaledValue(o_.calls_before_[pick] + ++next_[pick]);
      }
      idle_since = 0.0;
    } else if (const double now = core::monotonic_seconds(); idle_since == 0.0) {
      idle_since = now;
    } else if (now - idle_since < kReadyTimeoutSeconds) {
      std::this_thread::sleep_for(kReadyPoll);
    } else {
      o_.failed_ = true;
      status_ = {Code::kDevice, "the GPU did not reach a product of the Neural Engine"};
    }
  }
  return status_;
}

Status AneProducts::Pass::finish() {
  (void)serve(calls());
  if (!stepwise_) {
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      o_.calls_before_[lane] += o_.calls_[lane].size();
      o_.done_[lane]->setSignaledValue(o_.calls_before_[lane]);  // for what waits after an error
    }
  }
  return status_;
}

}  // namespace sydrix::runtime
