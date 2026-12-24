// Raw observations of one model for the evaluation (ADR-011, ADR-013); run_eval.py drives it and
// analyze.py interprets the output.
//
//   sydrix_eval_probe <model.sdx> --out <file.json> [--ane-bits 8|4|0] [--calib-dir D]
//                     [--framework coreml|coreai] [--profile dedicated|companion]
//                     [--min-headroom-mib N]
//                     --scenarios scenarios.json [--words tokens.json] [--seconds 20]
//                     [--rounds 1] [--deep] [--graph-sets sets.json]
//                     [--inject-delay-ms MS] [--inject-error E] [--inject-graph N]
//   sydrix_eval_probe <model.sdx> --out <file.json> --texts tokens.json [--text-rows N]
//   [--graph-sets sets.json]
//                     [the graphs' options]
//   sydrix_eval_probe <model.sdx> --out <file.json> --words tokens.json --prompts 64,512,...
//                     [--graph-sets sets.json] [--rounds 5] [the graphs' options]
//   sydrix_eval_probe <model.sdx> --out <file.json> --routes tokens.json [--states file.f32]
//
// scenarios: whole conversations, turn after turn on one growing context, repeated for a while. A
//          turn is [prompt, answer] in tokens, or [prompt, answer, seconds to pause before]. The
//          timed rounds carry nothing but the engine's own counters; the hardware counters are read
//          before and after a round, outside the timed turns.
// words:   {"name": [token, ...]}: what the prompts consist of, one text after another. Without it
//          they are made up, which is as good unless the model has a mixture of experts.
// --deep:  two more plays of every conversation, never timed for the result: one reads the
//          hardware counters at the end of every phase and traces the decode pipeline, one has the
//          op profiler on (a trace of the prefill, a table of kernels per phase).
// texts:   {"name": [token, ...]}: the split prefill against the GPU alone, as in the engine test
//          "split with the Neural Engine", and nothing else. Next to it "decode": the
//          same tokens one by one, as the GPU decodes them. Its rounding differs from that of the
//          prefill too, so this is how far apart two accepted ways to compute the model are.
// graph sets: [[graph, ...], ...]: once per entry, with only these graphs of the manifest, or with
//          only these sets of graphs without weights. For the calibration. [] = the GPU alone.
// prompts: "available_bytes", what a session leaves of the memory; "with_headroom_bytes", the same
//          for those that may take headroom (graphs without weights); and the seconds that
//          prefilling so many tokens takes, with each set of graphs in turn, over and over in one
//          process: that is what makes small differences visible. [] = the GPU alone.
//          With --deep also "ops": the time of every GPU op, in one more run.
// routes:  over the texts, "share": {"layer": [part of the tokens that go to expert e, ...]},
//          "busiest": {"tokens of a chunk": [the same of the busiest expert of a chunk, of the
//          next one, ...]}, a mean over layers and chunks, and "largest", the largest value of any
//          FFN's result; "side_bytes": [[tokens, what AneProducts takes for a second chunk]].
//          With --states also what the FFNs read, before its norm, at the start of every text:
//          f32 [text][layer][128 tokens][hidden].
// --inject-*: faults the evaluation must find (its acceptance test): graph N (default: every one)
//          takes MS longer, or returns values off by a relative error E.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "backends/ane/graph_set.hpp"
#include "backends/metal/op_profiler.hpp"
#include "core/clock.hpp"
#include "core/trace.hpp"
#include "format/mapped_file.hpp"
#include "format/sdx_file.hpp"
#include "hw_counters.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"

namespace {

using nlohmann::json;
using sydrix::Result;
using sydrix::Status;
using sydrix::backends::ane::Framework;
using sydrix::backends::ane::GraphSet;
using sydrix::backends::ane::GraphSetSpec;
using sydrix::backends::ane::Surface;
using sydrix::backends::metal::OpProfiler;
using sydrix::core::monotonic_seconds;
using sydrix::core::Trace;
using sydrix::eval::HwCounters;
using sydrix::eval::HwSample;
using sydrix::runtime::Model;
using sydrix::runtime::Session;

constexpr size_t kTraceEvents = 200'000;
constexpr double kCloseCosine = 0.999;  // ADR-010

struct Args {
  std::string model, out, calib_dir, framework, texts, sets, scenarios, words, routes, states;
  std::vector<uint32_t> prompts;
  double seconds = 20.0;
  bool companion = false;
  bool deep = false;
  uint32_t ane_bits = 8;
  uint32_t min_headroom_mib = 0;  // as the model's card says; 0 = the profile's
  uint32_t rounds = 1;            // at least, besides --seconds
  uint32_t text_rows = 512;       // of --texts in a pass: all their logits are kept
};

double g_delay_ms = 0.0;
double g_error = 0.0;
int64_t g_graph = -1;  // the faulty one, -1 = all

[[noreturn]] void die(const std::string& message) {
  std::fprintf(stderr, "sydrix_eval_probe: %s\n", message.c_str());
  std::exit(1);
}

void check(const Status& status) {
  if (!status.is_ok()) {
    die(status.message());
  }
}

template <typename T>
T take(Result<T> result) {
  check(result.is_ok() ? Status::ok() : result.status());
  return std::move(result.value());
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (!arg.starts_with("--")) {
      a.model = arg;
      continue;
    }
    if (arg == "--deep") {
      a.deep = true;
      continue;
    }
    if (i + 1 >= argc) {
      die("missing value for " + arg);
    }
    const std::string value = argv[++i];
    const auto number = static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
    if (arg == "--out") {
      a.out = value;
    } else if (arg == "--ane-bits") {
      a.ane_bits = number;
    } else if (arg == "--calib-dir") {
      a.calib_dir = value;
    } else if (arg == "--framework") {
      a.framework = value;
    } else if (arg == "--texts") {
      a.texts = value;
    } else if (arg == "--text-rows") {
      a.text_rows = number;
    } else if (arg == "--graph-sets") {
      a.sets = value;
    } else if (arg == "--scenarios") {
      a.scenarios = value;
    } else if (arg == "--words") {
      a.words = value;
    } else if (arg == "--routes") {
      a.routes = value;
    } else if (arg == "--states") {
      a.states = value;
    } else if (arg == "--prompts") {
      for (const auto& n : json::parse("[" + value + "]")) {
        a.prompts.push_back(n.get<uint32_t>());
      }
    } else if (arg == "--rounds") {
      a.rounds = std::max(1U, number);
    } else if (arg == "--seconds") {
      a.seconds = std::strtod(value.c_str(), nullptr);
    } else if (arg == "--profile") {
      a.companion = value == "companion";
    } else if (arg == "--min-headroom-mib") {
      a.min_headroom_mib = number;
    } else if (arg == "--inject-delay-ms") {
      g_delay_ms = std::strtod(value.c_str(), nullptr);
    } else if (arg == "--inject-error") {
      g_error = std::strtod(value.c_str(), nullptr);
    } else if (arg == "--inject-graph") {
      g_graph = number;
    } else {
      die("unknown option " + arg);
    }
  }
  if (a.model.empty() || a.out.empty()) {
    die("usage: sydrix_eval_probe <model.sdx> --out <file.json> [options], see the file header");
  }
  return a;
}

// A framework's graphs with the faults of --inject-*.
class FaultyGraphs final : public GraphSet {
 public:
  FaultyGraphs(std::unique_ptr<GraphSet> graphs, const GraphSetSpec& spec)
      : graphs_(std::move(graphs)), channels_(spec.out_channels), tokens_(spec.tokens) {}
  [[nodiscard]] Surface input(uint32_t slot) const override { return graphs_->input(slot); }
  [[nodiscard]] Surface output(uint32_t slot) const override { return graphs_->output(slot); }
  Status run(uint32_t index, uint32_t slot) override {
    const Status st = graphs_->run(index, slot);
    if (g_graph >= 0 && g_graph != index) {
      return st;
    }
    if (g_delay_ms > 0.0) {
      std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(g_delay_ms));
    }
    if (g_error > 0.0) {
      const Surface s = graphs_->output(slot);
      auto* values = static_cast<_Float16*>(s.data);
      for (uint32_t c = 0; c < channels_; ++c) {
        const double factor = 1.0 + (c % 2 == 0 ? g_error : -g_error);
        for (uint32_t t = 0; t < tokens_; ++t) {
          auto& v = values[static_cast<size_t>(c) * s.stride + t];
          v = static_cast<_Float16>(static_cast<double>(v) * factor);
        }
      }
    }
    return st;
  }

 private:
  std::unique_ptr<GraphSet> graphs_;
  uint32_t channels_;
  uint32_t tokens_;
};

const Framework* g_framework = nullptr;  // behind the probe's own row

Result<std::unique_ptr<GraphSet>> load_faulty(const GraphSetSpec& spec) {
  auto graphs = g_framework->load(spec);
  if (!graphs.is_ok()) {
    return graphs.status();
  }
  return std::unique_ptr<GraphSet>(std::make_unique<FaultyGraphs>(std::move(graphs.value()), spec));
}

// The frameworks to load graphs from: all, or the one --framework names.
std::vector<Framework> choose_frameworks(const std::string& name) {
  std::vector<Framework> out;
  for (const auto& fw : sydrix::backends::ane::frameworks()) {
    if (name.empty() || fw.name == name) {
      out.push_back(fw);
    }
  }
  if (out.empty()) {
    die("unknown framework " + name);
  }
  if (g_delay_ms > 0.0 || g_error > 0.0) {
    if (name.empty()) {
      die("--inject-* needs --framework");
    }
    static Framework chosen;
    chosen = out.front();
    g_framework = &chosen;
    out.front().load = &load_faulty;
  }
  return out;
}

json read_json(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    die("cannot read " + path);
  }
  return json::parse(in);
}

// Where prompts come from: the texts of --words one after another, from the start again behind the
// last one; without them the synthetic prompt of tools/bench/kernels.
class Words {
 public:
  Words(const std::string& path, uint32_t vocab) : vocab_(vocab) {
    if (!path.empty()) {
      for (const auto& [name, ids] : read_json(path).items()) {
        for (const auto& id : ids) {
          tokens_.push_back(id.get<int32_t>());
        }
      }
    }
  }

  // The `n` tokens from `at` on.
  [[nodiscard]] std::vector<int32_t> take(size_t at, uint32_t n) const {
    std::vector<int32_t> t(n);
    for (uint32_t i = 0; i < n; ++i) {
      t[i] = tokens_.empty()
                 ? static_cast<int32_t>(1000 + (static_cast<uint64_t>(i) * 7919) % (vocab_ / 2))
                 : tokens_[(at + i) % tokens_.size()];
    }
    return t;
  }

 private:
  std::vector<int32_t> tokens_;
  uint32_t vocab_;
};

json to_json(const Trace& trace, double start, double end) {
  static constexpr const char* kUnits[] = {"cpu", "gpu", "ane"};
  json events = json::array();
  for (const auto& e : trace.events()) {
    // Microseconds from the start of the window.
    events.push_back({{"unit", kUnits[static_cast<size_t>(e.unit)]},
                      {"name", e.name},
                      {"start_us", (e.start - start) * 1e6},
                      {"end_us", (e.end - start) * 1e6},
                      {"bytes", e.bytes},
                      {"flops", e.flops},
                      {"padded_flops", std::max(e.flops, e.padded_flops)}});
  }
  return {{"wall_us", (end - start) * 1e6}, {"dropped", trace.dropped()}, {"events", events}};
}

json ops_json(const OpProfiler& profiler) {
  json ops = json::array();
  for (const auto& t : profiler.totals()) {
    ops.push_back({{"name", t.op},
                   {"seconds", t.seconds},
                   {"bytes", t.bytes},
                   {"flops", t.flops},
                   {"count", t.count}});
  }
  return ops;
}

json hw_json(const HwCounters& hw, const HwSample& from, const HwSample& to) {
  json out = json::object();
  for (const auto& [key, value] : hw.delta(from, to)) {
    out[key] = value;
  }
  return out;
}

// What of the Neural Engine takes part in prefill, once a session has loaded it.
json ane_json(const Model& model) {
  if (const auto products = model.products(); products != nullptr) {
    return {{"route", "products"},
            {"graphs", products->graphs()},
            {"sets", products->sets()},
            {"bytes", products->bytes()}};
  }
  if (const auto offload = model.offload(); offload != nullptr) {
    return {{"route", "offload"},
            {"graphs", offload->graphs()},
            {"layers", offload->layers()},
            {"bytes", offload->bytes()}};
  }
  return {{"route", "none"}, {"graphs", 0}};
}

// What the ledger says the model and its session take, in bytes.
json memory_json(const Model& model) {
  using sydrix::resource::MemCategory;
  const auto usage = model.runtime().memory().usage();
  return {{"weights", usage.of(MemCategory::kWeights)},
          {"state", usage.of(MemCategory::kState)},
          {"activations", usage.of(MemCategory::kActivations)},
          {"neural_engine", usage.of(MemCategory::kNeuralEngine)},
          {"total", usage.total}};
}

// Only these graphs, or sets of them, from now on; none = the GPU alone.
// `always`: also where the GPU alone would be faster.
void share_only(Model& model, const std::vector<uint32_t>& which, bool always = false) {
  if (const auto products = model.products(); products != nullptr) {
    products->share_only(which, always);
  } else if (const auto offload = model.offload(); offload != nullptr) {
    offload->share_only(which);
  } else if (!which.empty()) {
    die("no graphs are loaded");
  }
}

// What a play may attach. `hw`: counters around the whole play (timed) or around every phase
// (counters round). `pipeline`: trace of generate(). `profiler`: every op timed, which slows the
// play down and makes decode synchronous.
struct Rig {
  const HwCounters* hw = nullptr;
  bool per_phase = false;
  Trace* pipeline = nullptr;
  OpProfiler* profiler = nullptr;
  Trace* ops_trace = nullptr;  // events of the prefill, with `profiler`
};

// One conversation: every turn adds a prompt to what is there and generates an answer. The
// numbers of a turn are taken outside [t0, t2], which is what the result times.
json play(const json& turns, const Words& words, Model& model, Session& session,
          const Rig& rig = {}) {
  auto& stats = model.runtime().stats();
  check(session.truncate(0).status());
  json out = json::array();
  size_t said = 0;
  for (const auto& turn : turns) {
    const auto tokens = words.take(said, turn[0].get<uint32_t>());
    said += tokens.size();
    const sydrix::runtime::GenerateOptions options{.max_tokens = turn[1].get<uint32_t>()};
    const size_t context = session.n_tokens();
    const double pause = turn.size() > 2 ? turn[2].get<double>() : 0.0;
    std::this_thread::sleep_for(std::chrono::duration<double>(pause));
    json detail = json::object();
    HwSample before;
    if (rig.per_phase) {
      before = rig.hw->snapshot();
    }
    if (rig.profiler != nullptr) {
      rig.profiler->reset();
      rig.ops_trace->clear();
    }
    model.runtime().reset_stats();
    const double t0 = monotonic_seconds();
    check(session.prefill(tokens));
    const double t1 = monotonic_seconds();
    const double prefill_gpu = stats.gpu_seconds;
    const double prefill_cb_gap = stats.cb_gap_seconds;
    if (rig.per_phase) {
      const HwSample mid = rig.hw->snapshot();
      detail["hw_prefill"] = hw_json(*rig.hw, before, mid);
      before = rig.hw->snapshot();
    }
    double generate_from = monotonic_seconds();
    if (rig.profiler != nullptr) {
      detail["ops_prefill"] = ops_json(*rig.profiler);
      detail["trace_prefill"] = to_json(*rig.ops_trace, t0, t1);
      rig.profiler->reset();
      rig.profiler->set_trace(nullptr);
      generate_from = monotonic_seconds();
    }
    if (rig.pipeline != nullptr) {
      rig.pipeline->clear();
    }
    std::vector<double> at;
    std::vector<int32_t> reply;
    at.reserve(options.max_tokens);
    reply.reserve(options.max_tokens);
    sydrix::runtime::GenerateResult result;
    check(session.generate(
        options,
        [&](int32_t token) {
          at.push_back(monotonic_seconds());
          reply.push_back(token);
          return true;
        },
        result));
    const double t2 = monotonic_seconds();
    if (result.n_tokens != options.max_tokens) {
      die("a conversation stopped early");
    }
    if (rig.per_phase) {
      detail["hw_decode"] = hw_json(*rig.hw, before, rig.hw->snapshot());
    }
    if (rig.pipeline != nullptr) {
      detail["pipeline"] = to_json(*rig.pipeline, generate_from, t2);
    }
    if (rig.profiler != nullptr) {
      detail["ops_decode"] = ops_json(*rig.profiler);
      detail["dropped_ops"] = rig.profiler->dropped();
      rig.profiler->set_trace(rig.ops_trace);
    }
    json token_ms = json::array();
    for (size_t i = 1; i < at.size(); ++i) {
      token_ms.push_back((at[i] - at[i - 1]) * 1e3);
    }
    detail.update(json{{"pause_s", pause},
                       {"context", context},
                       {"prompt", tokens.size()},
                       {"generated", result.n_tokens},
                       {"reply", reply},
                       {"prefill_s", t1 - t0},
                       {"ttft_s", at.front() - t0},
                       {"wall_s", t2 - t0},
                       {"prefill_gpu_s", prefill_gpu},
                       {"prefill_cb_gap_s", prefill_cb_gap},
                       {"gpu_s", stats.gpu_seconds},
                       {"cb_gap_s", stats.cb_gap_seconds},
                       {"pressure_wait_s", stats.pressure_wait_seconds},
                       {"gpu_wait_s", stats.gpu_wait_seconds},
                       {"ane_s", stats.ane_seconds},
                       {"token_ms", token_ms}});
    out.push_back(std::move(detail));
  }
  return out;
}

// `no_memory`: the conversations that the system has no memory for right now, and the reason.
json probe_scenarios(const Args& a, Model& model, const HwCounters* hw, OpProfiler& profiler,
                     json& no_memory) {
  const json doc = read_json(a.scenarios);
  const Words words(a.words, model.plan().arch.vocab_size);
  json out = json::object();
  for (const auto& [name, scenario] : doc["scenarios"].items()) {
    const json& turns = scenario["turns"];
    sydrix::runtime::SessionOptions options;
    options.max_context = 1;
    for (const auto& turn : turns) {
      options.max_context += turn[0].get<uint32_t>() + turn[1].get<uint32_t>();
    }
    auto created = Session::create(model, options);
    if (!created.is_ok() && created.status().code() == sydrix::Code::kOutOfMemory) {
      no_memory[name] = created.status().message();
      continue;
    }
    const auto session = take(std::move(created));
    const json ane = ane_json(model);  // loaded with the session
    const json memory = memory_json(model);
    play(turns, words, model, *session);  // the pacer finds its chunk size
    const json sets = a.sets.empty() ? json::array({nullptr}) : read_json(a.sets);
    json rounds = json::array();
    const double start = monotonic_seconds();
    for (uint32_t done = 0; done < a.rounds || monotonic_seconds() - start < a.seconds; ++done) {
      for (size_t k = 0; k < sets.size(); ++k) {  // A B, B A, ...
        const json& set = sets[done % 2 == 0 ? k : sets.size() - 1 - k];
        if (!set.is_null()) {
          share_only(model, set.get<std::vector<uint32_t>>());
        }
        const HwSample from = hw != nullptr ? hw->snapshot() : HwSample();
        json round = {{"turns", play(turns, words, model, *session)}, {"graphs", set}};
        if (hw != nullptr) {
          round["hw"] = hw_json(*hw, from, hw->snapshot());
        }
        rounds.push_back(std::move(round));
      }
    }
    json deep = json::object();
    if (a.deep) {
      if (hw != nullptr) {
        Trace pipeline(kTraceEvents);
        session->set_pipeline_trace(&pipeline);
        deep["counters"] = play(turns, words, model, *session,
                                {.hw = hw, .per_phase = true, .pipeline = &pipeline});
        session->set_pipeline_trace(nullptr);
      }
      Trace trace(kTraceEvents);
      profiler.reset();
      profiler.set_trace(&trace);
      session->set_profiler(&profiler);
      deep["profile"] =
          play(turns, words, model, *session, {.profiler = &profiler, .ops_trace = &trace});
      session->set_profiler(nullptr);
      profiler.set_trace(nullptr);
    }
    if (ane_json(model) != ane) {
      die("the Neural Engine's part changed during the measurement of " + name);
    }
    out[name] = {{"rounds", rounds}, {"deep", deep}, {"ane", ane}, {"memory", memory}};
  }
  return out;
}

// The likeliest tokens at one position and their log probabilities; `rest` is what all others have.
struct Likely {
  std::array<std::pair<int32_t, float>, 64> tokens;
  double rest = 0.0;
};

struct Outputs {
  std::vector<int32_t> top1;
  double nll = 0.0;
  double kl = 0.0;                                   // from the reference, mean per token
  std::map<std::string, std::vector<float>> layers;  // of the first chunk
  std::vector<Likely> likely;                        // only of a reference
};

class LayerTap final : public sydrix::runtime::ForwardTap {
 public:
  explicit LayerTap(uint32_t chunk) : chunk_(chunk) {}
  std::map<std::string, std::vector<float>> layers;
  void on_tensor(std::string_view name, const float* data, uint32_t rows, uint32_t width) override {
    if (name.ends_with(".out")) {
      auto& rows_so_far = layers[std::string(name)];
      const size_t missing =
          size_t{chunk_} * width - std::min(rows_so_far.size(), size_t{chunk_} * width);
      rows_so_far.insert(rows_so_far.end(), data, data + std::min(missing, size_t{rows} * width));
    }
  }

 private:
  uint32_t chunk_;
};

Likely likeliest(const float* row, uint32_t vocab, double log_sum) {
  std::vector<int32_t> ids(vocab);
  std::iota(ids.begin(), ids.end(), 0);
  Likely out;
  const auto end = ids.begin() + static_cast<std::ptrdiff_t>(out.tokens.size());
  std::nth_element(ids.begin(), end, ids.end(),
                   [row](int32_t x, int32_t y) { return row[x] > row[y]; });
  double covered = 0.0;
  for (size_t i = 0; i < out.tokens.size(); ++i) {
    const double logp = row[ids[i]] - log_sum;
    out.tokens[i] = {ids[i], static_cast<float>(logp)};
    covered += std::exp(logp);
  }
  out.rest = std::max(1.0 - covered, 1e-12);
  return out;
}

double divergence(const Likely& want, const float* row, double log_sum) {
  double kl = 0.0;
  double covered = 0.0;
  for (const auto& [id, logp] : want.tokens) {
    const double logq = row[id] - log_sum;
    kl += std::exp(static_cast<double>(logp)) * (logp - logq);
    covered += std::exp(logq);
  }
  return kl + want.rest * std::log(want.rest / std::max(1.0 - covered, 1e-12));
}

// Runs `tokens` and keeps the layers of the first `chunk` (0: of none). Compares with `reference`,
// or becomes one if that is null. The tap sees two chunks: graphs may be for prompts longer than
// one.
Outputs evaluate(Session& session, uint32_t vocab, std::span<const int32_t> tokens, uint32_t chunk,
                 const Outputs* reference) {
  Outputs out;
  LayerTap tap(chunk);
  size_t done = 0;
  const auto on_logits = [&](size_t, uint32_t rows, const float* logits) {
    for (uint32_t i = 0; i < rows; ++i, ++done) {
      const float* row = logits + size_t{i} * vocab;
      const float best = *std::max_element(row, row + vocab);
      out.top1.push_back(static_cast<int32_t>(std::find(row, row + vocab, best) - row));
      float sum = 0.0F;
      for (uint32_t t = 0; t < vocab; ++t) {
        sum += std::exp(row[t] - best);
      }
      const double log_sum = best + std::log(static_cast<double>(sum));
      if (done + 1 < tokens.size()) {
        out.nll += log_sum - row[tokens[done + 1]];
      }
      if (reference == nullptr) {
        out.likely.push_back(likeliest(row, vocab, log_sum));
      } else {
        out.kl += divergence(reference->likely[done], row, log_sum);
      }
    }
  };
  if (chunk != 0) {
    check(session.truncate(0).status());
    session.set_tap(&tap);
    check(session.prefill_all_logits(tokens.first(std::min<size_t>(tokens.size(), 2 * chunk)),
                                     [](size_t, uint32_t, const float*) {}));
    session.set_tap(nullptr);
  }
  check(session.truncate(0).status());  // again without the tap: that is how prompts run
  check(session.prefill_all_logits(tokens, on_logits));
  out.nll /= static_cast<double>(tokens.size() - 1);
  out.kl /= static_cast<double>(tokens.size());
  out.layers = std::move(tap.layers);
  return out;
}

double cosine(const float* a, const float* b, size_t n) {
  double ab = 0.0;
  double aa = 0.0;
  double bb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  const double c = ab / std::sqrt(aa * bb);
  return std::isfinite(c) ? c : -1.0;
}

json compare_outputs(const std::string& text, const Outputs& gpu, const Outputs& got) {
  uint32_t same = 0;
  for (size_t i = 0; i < gpu.top1.size(); ++i) {
    same += gpu.top1[i] == got.top1[i] ? 1 : 0;
  }
  return {{"text", text},         {"tokens", gpu.top1.size()},
          {"same_top1", same},    {"split_top1", got.top1},
          {"nll_split", got.nll}, {"nll_gpu", gpu.nll},
          {"kl", got.kl}};
}

json compare_layers(const Outputs& gpu, const Outputs& got, uint32_t chunk,
                    const sydrix::runtime::ExecutionPlan& plan) {
  const size_t hidden = plan.arch.hidden;
  std::vector<double> worst(chunk, 1.0);
  json lost = json::object();  // layer -> tokens that are no longer close from there on
  double deviation = 0.0;      // 1 - cosine behind the last layer, mean per token
  for (size_t li = 0; li < plan.layers.size(); ++li) {
    const std::string layer = "layers." + std::to_string(li) + ".out";
    const auto& want = gpu.layers.at(layer);
    const auto& have = got.layers.at(layer);
    deviation = 0.0;
    for (size_t t = 0; t < chunk; ++t) {
      const double c = cosine(have.data() + t * hidden, want.data() + t * hidden, hidden);
      if (worst[t] >= kCloseCosine && c < kCloseCosine) {
        lost[std::to_string(li)].push_back(t);
      }
      worst[t] = std::min(worst[t], c);
      deviation += (1.0 - c) / chunk;
    }
  }
  return {
      {"deviation", deviation},
      {"layer_tokens", chunk},
      {"close_tokens", std::ranges::count_if(worst, [](double c) { return c >= kCloseCosine; })},
      {"lost_at_layer", lost},
      {"worst_cosine", *std::ranges::min_element(worst)}};
}

// Every text through the GPU alone and through the split: with all its graphs, or with each of the
// sets of graphs in the file --graph-sets.
void probe_quality(const Args& a, Model& model, json& out) {
  const json texts = read_json(a.texts);
  sydrix::runtime::SessionOptions options;
  for (const auto& [name, tokens] : texts.items()) {
    options.max_context = std::max(options.max_context, static_cast<uint32_t>(tokens.size()) + 1);
  }
  options.max_logit_rows = a.text_rows;
  const auto session = take(Session::create(model, options));
  out["ane"] = ane_json(model);
  const auto offload = model.offload();
  if (offload == nullptr && model.products() == nullptr) {
    die("nothing is loaded that shares prefill with the Neural Engine");
  }
  // Layer by layer only with graphs that hold their own weights, which can be picked one by one.
  const uint32_t chunk = offload != nullptr ? offload->tokens() : 0;
  if (chunk > a.text_rows) {
    die("graphs for " + std::to_string(chunk) + " tokens");
  }
  std::vector<uint32_t> all(offload != nullptr ? offload->graphs() : model.products()->sets());
  std::iota(all.begin(), all.end(), 0U);
  const json wanted = a.sets.empty() ? json::array({all}) : read_json(a.sets);
  json results(wanted.size(), json::array());
  json decode = json::array();
  options.max_chunk = options.max_logit_rows = 1;
  const auto one_by_one = a.sets.empty() ? take(Session::create(model, options)) : nullptr;
  const uint32_t vocab = model.plan().arch.vocab_size;
  for (const auto& [name, ids] : texts.items()) {  // one at a time: the layers take much memory
    const auto tokens = ids.get<std::vector<int32_t>>();
    const auto run = [&](const std::vector<uint32_t>& graphs, const Outputs* reference) {
      share_only(model, graphs, /*always=*/true);
      const double before = model.runtime().stats().ane_seconds;
      Outputs o = evaluate(*session, vocab, tokens, chunk, reference);
      if ((model.runtime().stats().ane_seconds > before) == graphs.empty()) {
        die(graphs.empty() ? "the reference was not computed by the GPU alone"
                           : "the graphs took no part in " + name);
      }
      return o;
    };
    const Outputs gpu = run({}, nullptr);
    if (one_by_one != nullptr) {
      decode.push_back(compare_outputs(name, gpu, evaluate(*one_by_one, vocab, tokens, 0, &gpu)));
    }
    for (size_t i = 0; i < wanted.size(); ++i) {
      const Outputs got = run(wanted[i].get<std::vector<uint32_t>>(), &gpu);
      results[i].push_back(compare_outputs(name, gpu, got));
      if (chunk != 0) {
        results[i].back().update(compare_layers(gpu, got, chunk, model.plan()));
      }
    }
  }
  if (ane_json(model) != out["ane"]) {
    die("the Neural Engine's part changed during the evaluation");
  }
  out[a.sets.empty() ? "quality" : "sets"] = a.sets.empty() ? results[0] : results;
  if (a.sets.empty()) {
    out["decode"] = decode;
  }
}

json probe_prompts(const Args& a, Model& model, json& about) {
  sydrix::runtime::SessionOptions options;
  options.max_context = *std::ranges::max_element(a.prompts) + 1;
  const auto session = take(Session::create(model, options));
  const json ane = ane_json(model);
  const auto& memory = model.runtime().memory();
  about["available_bytes"] = memory.available();  // next to model and session
  about["with_headroom_bytes"] = memory.admission_view(memory.budget()).available;
  const json sets = a.sets.empty() ? json::array({json::array()}) : read_json(a.sets);
  const Words words(a.words, model.plan().arch.vocab_size);
  json out = json::array();
  for (const uint32_t n : a.prompts) {
    for (const auto& set : sets) {
      out.push_back({{"graphs", set}, {"tokens", n}, {"seconds", json::array()}});
    }
  }
  // Round by round and not prompt by prompt: a disturbance then spoils one sample of several.
  for (uint32_t round = 0; round <= a.rounds; ++round) {  // the first one is not counted
    for (size_t i = 0; i < a.prompts.size(); ++i) {
      const uint32_t n = a.prompts[i];
      const auto tokens = words.take(size_t{round} * n, n);
      for (size_t k = 0; k < sets.size(); ++k) {
        // Forwards and backwards in turn, so that nobody always comes first.
        auto& r = out[i * sets.size() + (round % 2 == 0 ? k : sets.size() - 1 - k)];
        if (!a.sets.empty()) {
          share_only(model, r["graphs"].get<std::vector<uint32_t>>());
        }
        check(session->truncate(0).status());
        const auto before = model.runtime().stats();
        const double t = monotonic_seconds();
        check(session->prefill(tokens));
        const double seconds = monotonic_seconds() - t;
        if (round != 0) {
          const auto& after = model.runtime().stats();
          r["seconds"].push_back(seconds);
          for (const auto& [name, spent] :
               {std::pair{"ane_seconds", after.ane_seconds - before.ane_seconds},
                std::pair{"gpu_seconds", after.gpu_seconds - before.gpu_seconds},
                std::pair{"gpu_wait_seconds", after.gpu_wait_seconds - before.gpu_wait_seconds}}) {
            r[name] = r.value(name, 0.0) + spent;
          }
        }
      }
    }
  }
  if (ane_json(model) != ane) {
    die("the Neural Engine's part changed during the measurement");
  }
  return out;
}

constexpr uint32_t kStateTokens = 128;  // of every text, for --states
constexpr uint32_t kRouteChunks[] = {128, 256, 512, 768, 1024};

// Collects which experts the mixtures send the tokens to, and writes what every FFN reads for the
// first tokens, x + mixer(x), to a file.
class FfnTap final : public sydrix::runtime::ForwardTap {
 public:
  FfnTap(const std::string& states, const Model& model)
      : arch_(model.plan().arch), first_(states.empty() ? 0 : arch_.layers.size()) {
    if (!states.empty()) {
      states_.open(states, std::ios::binary);
    }
  }
  struct Layer {
    uint32_t per_token = 0;
    uint32_t experts = 0;
    std::vector<uint32_t> chosen;  // of the text at hand
  };
  std::map<size_t, Layer> routes;  // by layer
  float largest = 0.0F;            // value of any FFN's result

  void end_text() {
    for (auto& [index, layer] : routes) {
      layer.chosen.clear();
    }
    for (auto& layer : first_) {
      if (layer.size() != size_t{kStateTokens} * arch_.hidden) {
        die("--states needs longer texts");
      }
      states_.write(reinterpret_cast<const char*>(layer.data()),
                    static_cast<std::streamsize>(layer.size() * sizeof(float)));
      layer.clear();
    }
  }

  void on_tensor(std::string_view name, const float* data, uint32_t rows, uint32_t width) override {
    if (name == "embd" || name.ends_with(".out")) {
      x_.assign(data, data + size_t{rows} * width);
      layer_ = name == "embd" ? 0 : layer_ + 1;
      // A layer without a mixer sends x itself into its FFN.
      if (!first_.empty() && layer_ < arch_.layers.size() &&
          !arch_.layers[layer_].mixer.present()) {
        keep_first(x_, {}, width);
      }
      return;
    }
    if (name.ends_with(".ffn_out")) {
      for (size_t i = 0; i < size_t{rows} * width; ++i) {
        largest = std::max(largest, std::abs(data[i]));
      }
    }
    if (!name.ends_with(".attn_out") || first_.empty()) {
      return;
    }
    keep_first(x_, {data, size_t{rows} * width}, width);
  }

  void on_routes(std::span<const uint32_t> chosen, uint32_t per_token, uint32_t experts) override {
    auto& layer = routes[layer_];
    layer.per_token = per_token;
    layer.experts = experts;
    layer.chosen.insert(layer.chosen.end(), chosen.begin(), chosen.end());
  }

 private:
  // The first tokens of x + `delta` (x alone without one), of the layer at hand.
  void keep_first(const std::vector<float>& x, std::span<const float> delta, uint32_t width) {
    auto& first = first_[layer_];
    const size_t missing = size_t{kStateTokens} * width - first.size();
    for (size_t i = 0; i < std::min(missing, x.size()); ++i) {
      first.push_back(delta.empty() ? x[i] : x[i] + delta[i]);
    }
  }

  const sydrix::core::ArchDescriptor& arch_;
  std::ofstream states_;
  std::vector<std::vector<float>> first_;  // by layer, of the text at hand
  std::vector<float> x_;
  size_t layer_ = 0;
};

// The tokens that each of the experts gets out of some, the busiest first.
std::vector<double> loads(std::span<const uint32_t> chosen, uint32_t experts) {
  std::vector<double> count(experts);
  for (const uint32_t e : chosen) {
    count[e] += 1.0;
  }
  std::ranges::sort(count, std::greater<>());
  return count;
}

json probe_routes(const Args& a, Model& model) {
  const json texts = read_json(a.routes);
  sydrix::runtime::SessionOptions options;
  for (const auto& [name, tokens] : texts.items()) {
    options.max_context = std::max(options.max_context, static_cast<uint32_t>(tokens.size()) + 1);
  }
  const auto session = take(Session::create(model, options));
  share_only(model, {});
  FfnTap tap(a.states, model);
  session->set_tap(&tap);
  double tokens = 0.0;
  std::map<size_t, std::vector<double>> share;      // by layer: of the tokens, by expert
  std::map<uint32_t, std::vector<double>> busiest;  // by tokens of a chunk
  std::map<uint32_t, double> chunks;
  for (const auto& [name, ids] : texts.items()) {
    check(session->truncate(0).status());
    check(session->prefill(ids.get<std::vector<int32_t>>()));
    tokens += static_cast<double>(ids.size());
    for (const auto& [index, layer] : tap.routes) {
      const std::span<const uint32_t> all(layer.chosen);
      auto& s = share[index];
      s.resize(layer.experts);
      for (const uint32_t e : all) {
        s[e] += 1.0;
      }
      for (const uint32_t rows : kRouteChunks) {
        const size_t entries = size_t{rows} * layer.per_token;
        for (size_t at = 0; at + entries <= all.size(); at += entries) {
          const auto load = loads(all.subspan(at, entries), layer.experts);
          auto& sum = busiest[rows];
          sum.resize(std::max(sum.size(), load.size()));
          for (size_t r = 0; r < load.size(); ++r) {
            sum[r] += load[r] / rows;
          }
          chunks[rows] += 1.0;
        }
      }
    }
    tap.end_text();
  }
  json out = {{"share", json::object()},
              {"busiest", json::object()},
              {"largest", tap.largest},
              {"side_bytes", json::array()}};
  for (uint32_t rows = 64; rows <= kRouteChunks[std::size(kRouteChunks) - 1]; rows += 64) {
    out["side_bytes"].push_back(
        {rows, sydrix::runtime::AneProducts::side_bytes(model.plan(), rows)});
  }
  for (auto& [layer, s] : share) {
    for (auto& c : s) {
      c /= tokens;
    }
    out["share"][std::to_string(layer)] = s;
  }
  for (auto& [rows, sum] : busiest) {
    for (auto& c : sum) {
      c /= chunks[rows];
    }
    out["busiest"][std::to_string(rows)] = sum;
  }
  return out;
}

void write(const std::string& path, const json& out) {
  std::ofstream file(path);
  file << out.dump() << '\n';
  if (!file) {
    die("cannot write " + path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Args a = parse(argc, argv);
  sydrix::runtime::RuntimeConfig config;
  config.metallib_path = SYDRIX_METALLIB_PATH;
  config.memory_wait_seconds = 600;
  config.min_headroom_mib = a.min_headroom_mib;
  config.profile =
      a.companion ? sydrix::resource::Profile::kCompanion : sydrix::resource::Profile::kDedicated;
  const auto rt = take(sydrix::runtime::Runtime::create(config));
  const auto frameworks = choose_frameworks(a.framework);
  const auto model = take(Model::load(
      *rt, a.model,
      {.calib_dir = a.calib_dir, .ane_weight_bits = a.ane_bits, .ane_frameworks = frameworks}));
  json out;
  if (!a.texts.empty()) {
    probe_quality(a, *model, out);
    write(a.out, out);
    return 0;
  }
  if (!a.prompts.empty() || !a.routes.empty()) {
    if (!a.prompts.empty()) {
      out["prompts"] = probe_prompts(a, *model, out);
    }
    if (!a.routes.empty()) {
      out["routes"] = probe_routes(a, *model);
    }
    out["ane"] = ane_json(*model);
    write(a.out, out);
    return 0;
  }
  if (a.scenarios.empty()) {
    die("--scenarios, --texts, --prompts or --routes is needed");
  }
  std::string why;
  const auto hw = HwCounters::open(&why);
  json counters = {{"available", hw != nullptr}, {"missing", json::array()}};
  if (hw != nullptr) {
    for (const auto& m : hw->missing()) {
      counters["missing"].push_back(m);
    }
  } else {
    counters["missing"].push_back(why);
  }
  const auto profiler = take(OpProfiler::create(*rt->gpu()));
  out["counters"] = counters;
  out["no_memory"] = json::object();
  out["scenarios"] = probe_scenarios(a, *model, hw.get(), *profiler, out["no_memory"]);
  if (out["scenarios"].empty()) {
    die("no memory for any of the conversations: " + out["no_memory"].dump());
  }
  out["ane"] = ane_json(*model);
  write(a.out, out);
  return 0;
}
