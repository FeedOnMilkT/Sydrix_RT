// Raw observations of one model for the evaluation (ADR-011); run_eval.py drives it and
// analyze.py interprets the output.
//
//   sydrix_eval_probe <model.sdx> --out <file.json> [--ane-bits 8|4|0] [--calib-dir D]
//                     [--framework coreml|coreai] [--prefill 512] [--depths 0,1024] [--gen 64]
//                     [--reps 5] [--scenarios scenarios.json --seconds 20]
//                     [--profile dedicated|companion]
//                     [--inject-delay-ms MS] [--inject-error E] [--inject-graph N]
//   sydrix_eval_probe <model.sdx> --out <file.json> --texts tokens.json [the graphs' options]
//
// prefill: untraced times, then traced passes with every GPU op and every Neural Engine graph.
// decode:  untraced times and the command buffers of the real two-step pipeline, then one encoder
//          per op for the per-kernel numbers.
// scenarios: whole conversations, turn after turn on one growing context, repeated for a while. A
//          turn is [prompt, answer] in tokens, or [prompt, answer, seconds to pause before]. No
//          tracing: the engine's own counters say when both units worked and when one waited.
// texts:   {"name": [token, ...]}: the split prefill against the GPU alone, as in the engine test
//          "split with the Neural Engine", and nothing else: the graphs are gone afterwards.
// --inject-*: faults the evaluation must find (its acceptance test): graph N (default: every one)
//          takes MS longer, or returns values off by a relative error E.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "backends/ane/graph_set.hpp"
#include "backends/metal/op_profiler.hpp"
#include "core/clock.hpp"
#include "core/trace.hpp"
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
using sydrix::runtime::Model;
using sydrix::runtime::Session;

constexpr size_t kTraceEvents = 200'000;
constexpr uint32_t kTracedPasses = 3;
constexpr double kCloseCosine = 0.999;  // ADR-010
constexpr uint32_t kTextChunk = 256;    // logits kept at once: a chunk of the graphs

struct Args {
  std::string model, out, calib_dir, framework, texts, scenarios;
  double seconds = 20.0;
  bool companion = false;
  uint32_t ane_bits = 8;
  uint32_t prefill = 512;
  std::vector<uint32_t> depths = {0, 1024};
  uint32_t gen = 64;
  uint32_t reps = 5;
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
    } else if (arg == "--prefill") {
      a.prefill = number;
    } else if (arg == "--depths") {
      a.depths.clear();
      for (size_t at = 0; at < value.size();) {
        const size_t comma = std::min(value.find(',', at), value.size());
        a.depths.push_back(static_cast<uint32_t>(std::stoul(value.substr(at, comma - at))));
        at = comma + 1;
      }
    } else if (arg == "--gen") {
      a.gen = std::max(1U, number);
    } else if (arg == "--reps") {
      a.reps = std::max(1U, number);
    } else if (arg == "--texts") {
      a.texts = value;
    } else if (arg == "--scenarios") {
      a.scenarios = value;
    } else if (arg == "--seconds") {
      a.seconds = std::strtod(value.c_str(), nullptr);
    } else if (arg == "--profile") {
      a.companion = value == "companion";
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
      : graphs_(std::move(graphs)), channels_(spec.channels), tokens_(spec.tokens) {}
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

// The synthetic prompt of tools/bench/kernels.
std::vector<int32_t> prompt(uint32_t n, uint32_t vocab) {
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>(1000 + (static_cast<uint64_t>(i) * 7919) % (vocab / 2));
  }
  return t;
}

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
                      {"flops", e.flops}});
  }
  return {{"wall_us", (end - start) * 1e6}, {"dropped", trace.dropped()}, {"events", events}};
}

json probe_prefill(const Args& a, Model& model, Session& session, OpProfiler& profiler) {
  const auto tokens = prompt(a.prefill, model.plan().arch.vocab_size);
  auto& rt = model.runtime();
  const auto run = [&] {
    check(session.truncate(0));
    const double t0 = monotonic_seconds();
    check(session.prefill(tokens));
    return std::pair{t0, monotonic_seconds()};
  };
  for (int i = 0; i < 4; ++i) {  // the pacer finds its chunk size
    run();
  }
  json plain = json::array();
  json waits = json::array();
  json busy = json::array();
  for (uint32_t r = 0; r < a.reps; ++r) {
    rt.reset_stats();
    const auto [t0, t1] = run();
    plain.push_back(t1 - t0);
    waits.push_back(rt.stats().gpu_wait_seconds);
    busy.push_back(rt.stats().gpu_seconds);
  }
  Trace trace(kTraceEvents);
  profiler.set_trace(&trace);
  session.set_profiler(&profiler);
  json traced = json::array();
  for (uint32_t r = 0; r < kTracedPasses; ++r) {
    trace.clear();
    const auto [t0, t1] = run();
    traced.push_back(to_json(trace, t0, t1));
  }
  session.set_profiler(nullptr);
  profiler.set_trace(nullptr);
  profiler.reset();
  return {{"tokens", a.prefill},
          {"seconds", plain},
          {"gpu_wait_seconds", waits},
          {"gpu_seconds", busy},
          {"traced", traced}};
}

json probe_decode(const Args& a, uint32_t depth, Model& model, Session& session,
                  OpProfiler& profiler) {
  const auto context = prompt(std::max(1U, depth), model.plan().arch.vocab_size);
  const sydrix::runtime::GenerateOptions options{.max_tokens = a.gen};
  check(session.truncate(0));
  check(session.prefill(context));
  const auto run = [&] {
    check(session.truncate(context.size()));
    check(session.decode({}, {}).status());  // the logits that truncate() dropped
    sydrix::runtime::GenerateResult result;
    const double t0 = monotonic_seconds();
    check(session.generate(options, {}, result));
    if (result.n_tokens != a.gen) {
      die("generate stopped early");
    }
    return std::pair{t0, monotonic_seconds()};
  };
  run();
  json plain = json::array();
  for (uint32_t r = 0; r < a.reps; ++r) {
    const auto [t0, t1] = run();
    plain.push_back(t1 - t0);
  }
  Trace trace(kTraceEvents);
  session.set_pipeline_trace(&trace);
  const auto [t0, t1] = run();
  session.set_pipeline_trace(nullptr);

  profiler.reset();
  session.set_profiler(&profiler);  // one step at a time from here on
  run();
  session.set_profiler(nullptr);
  json ops = json::array();
  for (const auto& t : profiler.totals()) {
    ops.push_back({{"name", t.op},
                   {"seconds", t.seconds},
                   {"bytes", t.bytes},
                   {"flops", t.flops},
                   {"count", t.count}});
  }
  profiler.reset();
  return {{"depth", depth},
          {"tokens", a.gen},
          {"seconds", plain},
          {"pipeline", to_json(trace, t0, t1)},
          {"op_steps", a.gen + 1},  // with the one that recomputes the logits
          {"ops", ops}};
}

// One conversation: every turn adds a prompt to what is there and generates an answer.
json play(const json& turns, Model& model, Session& session) {
  auto& stats = model.runtime().stats();
  check(session.truncate(0));
  json out = json::array();
  for (const auto& turn : turns) {
    const auto tokens = prompt(turn[0].get<uint32_t>(), model.plan().arch.vocab_size);
    const sydrix::runtime::GenerateOptions options{.max_tokens = turn[1].get<uint32_t>()};
    const size_t context = session.n_tokens();
    if (turn.size() > 2) {
      std::this_thread::sleep_for(std::chrono::duration<double>(turn[2].get<double>()));
    }
    model.runtime().reset_stats();
    const double t0 = monotonic_seconds();
    check(session.prefill(tokens));
    const double t1 = monotonic_seconds();
    const double prefill_gpu = stats.gpu_seconds;
    std::vector<double> at;
    at.reserve(options.max_tokens);
    sydrix::runtime::GenerateResult result;
    check(session.generate(
        options,
        [&](int32_t) {
          at.push_back(monotonic_seconds());
          return true;
        },
        result));
    const double t2 = monotonic_seconds();
    if (result.n_tokens != options.max_tokens) {
      die("a conversation stopped early");
    }
    json token_ms = json::array();
    for (size_t i = 1; i < at.size(); ++i) {
      token_ms.push_back((at[i] - at[i - 1]) * 1e3);
    }
    out.push_back({{"context", context},
                   {"prompt", tokens.size()},
                   {"generated", result.n_tokens},
                   {"prefill_s", t1 - t0},
                   {"ttft_s", at.front() - t0},
                   {"wall_s", t2 - t0},
                   {"prefill_gpu_s", prefill_gpu},
                   {"gpu_s", stats.gpu_seconds},
                   {"gpu_wait_s", stats.gpu_wait_seconds},
                   {"ane_s", stats.ane_seconds},
                   {"token_ms", token_ms}});
  }
  return out;
}

json probe_scenarios(const Args& a, Model& model) {
  std::ifstream in(a.scenarios);
  const json doc = json::parse(in);
  json out = json::object();
  for (const auto& [name, scenario] : doc["scenarios"].items()) {
    const json& turns = scenario["turns"];
    sydrix::runtime::SessionOptions options;
    options.max_context = 1;
    for (const auto& turn : turns) {
      options.max_context += turn[0].get<uint32_t>() + turn[1].get<uint32_t>();
    }
    const auto session = take(Session::create(model, options));
    play(turns, model, *session);  // the pacer finds its chunk size
    json rounds = json::array();
    const double start = monotonic_seconds();
    do {
      rounds.push_back(play(turns, model, *session));
    } while (monotonic_seconds() - start < a.seconds);
    out[name] = rounds;
  }
  return out;
}

struct Outputs {
  std::vector<int32_t> top1;
  double nll = 0.0;
  std::map<std::string, std::vector<float>> layers;  // of the first chunk
};

class LayerTap final : public sydrix::runtime::ForwardTap {
 public:
  std::map<std::string, std::vector<float>> layers;
  void on_tensor(std::string_view name, const float* data, uint32_t rows, uint32_t width) override {
    if (name.ends_with(".out")) {
      layers.emplace(std::string(name), std::vector<float>(data, data + size_t{rows} * width));
    }
  }
};

Outputs evaluate(Session& session, uint32_t vocab, const std::vector<int32_t>& tokens,
                 uint32_t chunk) {
  Outputs out;
  check(session.truncate(0));
  check(session.prefill_all_logits(tokens, [&](size_t first, uint32_t rows, const float* logits) {
    for (uint32_t i = 0; i < rows; ++i) {
      const float* row = logits + size_t{i} * vocab;
      const float* best = std::max_element(row, row + vocab);
      out.top1.push_back(static_cast<int32_t>(best - row));
      if (first + i + 1 < tokens.size()) {
        double sum = 0.0;
        for (uint32_t t = 0; t < vocab; ++t) {
          sum += std::exp(static_cast<double>(row[t] - *best));
        }
        out.nll += *best + std::log(sum) - row[tokens[first + i + 1]];
      }
    }
  }));
  out.nll /= static_cast<double>(tokens.size() - 1);
  LayerTap tap;
  check(session.truncate(0));
  session.set_tap(&tap);
  check(session.prefill_all_logits(std::span(tokens).first(chunk),
                                   [](size_t, uint32_t, const float*) {}));
  session.set_tap(nullptr);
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

// Every text through the split and then, once the graphs are gone, through the GPU alone.
// They share one session: another one could need the memory of the graphs that are being judged.
void probe_quality(const std::string& path, Model& model, json& out) {
  std::ifstream in(path);
  const json texts = json::parse(in);
  sydrix::runtime::SessionOptions options;
  for (const auto& [name, tokens] : texts.items()) {
    options.max_context =
        std::max(options.max_context, static_cast<uint32_t>(tokens.size()) + 1);
  }
  options.max_logit_rows = kTextChunk;
  const auto session = take(Session::create(model, options));
  out["shared_layers"] = model.offload() != nullptr ? model.offload()->layers() : 0;
  if (model.offload() == nullptr) {
    return;
  }
  const uint32_t chunk = model.offload()->tokens();
  if (chunk != kTextChunk) {
    die("graphs for " + std::to_string(chunk) + " tokens");
  }
  const uint32_t vocab = model.plan().arch.vocab_size;
  std::map<std::string, Outputs> split;
  for (const auto& [name, tokens] : texts.items()) {
    split[name] = evaluate(*session, vocab, tokens.get<std::vector<int32_t>>(), chunk);
    if (model.offload() == nullptr) {
      die("the split was dropped while evaluating " + name);
    }
  }
  model.drop_offload("now the GPU alone");
  const size_t hidden = model.plan().arch.hidden;
  json& results = out["quality"] = json::array();
  for (const auto& [name, tokens] : texts.items()) {
    const Outputs gpu =
        evaluate(*session, vocab, tokens.get<std::vector<int32_t>>(), chunk);
    const Outputs& got = split[name];
    uint32_t same = 0;
    for (size_t i = 0; i < gpu.top1.size(); ++i) {
      same += gpu.top1[i] == got.top1[i] ? 1 : 0;
    }
    std::vector<double> worst(chunk, 1.0);
    json lost = json::object();  // layer -> tokens that are no longer close from there on
    for (size_t li = 0; li < model.plan().layers.size(); ++li) {
      const std::string layer = "layers." + std::to_string(li) + ".out";
      const auto& want = gpu.layers.at(layer);
      const auto& have = got.layers.at(layer);
      for (size_t t = 0; t < chunk; ++t) {
        const double c = cosine(have.data() + t * hidden, want.data() + t * hidden, hidden);
        if (worst[t] >= kCloseCosine && c < kCloseCosine) {
          lost[std::to_string(li)].push_back(t);
        }
        worst[t] = std::min(worst[t], c);
      }
    }
    results.push_back(
        {{"text", name},
         {"tokens", gpu.top1.size()},
         {"same_top1", same},
         {"split_top1", got.top1},
         {"nll_split", got.nll},
         {"nll_gpu", gpu.nll},
         {"layer_tokens", chunk},
         {"close_tokens", std::ranges::count_if(worst, [](double c) { return c >= kCloseCosine; })},
         {"lost_at_layer", lost},
         {"worst_cosine", *std::ranges::min_element(worst)}});
  }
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
  config.profile = a.companion ? sydrix::resource::Profile::kCompanion
                               : sydrix::resource::Profile::kDedicated;
  const auto rt = take(sydrix::runtime::Runtime::create(config));
  const auto frameworks = choose_frameworks(a.framework);
  const auto model = take(Model::load(
      *rt, a.model,
      {.calib_dir = a.calib_dir, .ane_weight_bits = a.ane_bits, .ane_frameworks = frameworks}));
  json out;
  if (!a.texts.empty()) {
    probe_quality(a.texts, *model, out);
    write(a.out, out);
    return 0;
  }
  {
    sydrix::runtime::SessionOptions options;
    const uint32_t deepest = a.depths.empty() ? 0 : *std::ranges::max_element(a.depths);
    options.max_context = std::max(std::max(1U, deepest) + a.gen + 2, a.prefill + 1);
    const auto session = take(Session::create(*model, options));
    const auto profiler = take(OpProfiler::create(*rt->gpu()));
    out["split"] = model->offload() != nullptr;
    out["shared_layers"] = model->offload() != nullptr ? model->offload()->layers() : 0;
    if (a.prefill != 0) {
      out["prefill"] = probe_prefill(a, *model, *session, *profiler);
    }
    out["decode"] = json::array();
    for (const uint32_t depth : a.depths) {
      out["decode"].push_back(probe_decode(a, depth, *model, *session, *profiler));
    }
    if (out["split"].get<bool>() && model->offload() == nullptr) {
      die("the split was dropped during the measurement");
    }
  }
  if (!a.scenarios.empty()) {
    out["scenarios"] = probe_scenarios(a, *model);
  }
  write(a.out, out);
  return 0;
}
