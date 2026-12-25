// Splits the GPU time of one model by kernel: which op costs what, and at which bandwidth.
//
//   sydrix_kernel_profile <model.sdx> [--depth D] [--tokens N] [--prefill P] [--reps R]
//                         [--text <file>] [--rows R] [--chunk C]
//                         [--gemv <dtype>=<rows_per_sg>x<sgs_per_tg>]...
//                         [--gemm-min-rows <dtype>=<rows>]... [--attn-sgs S] [--attn-keys-per-sg K]
//                         [--attn-matrix-min-keys K] [--attn-matrix-sgs S]
//                         [--attn-prefill-min-rows R] [--moe-sort-min-rows R]
//
// --text: int32 token ids to run instead of made-up ones. Which experts a token uses, and so what a
// MoE model costs, depends on the text. --rows feeds the N tokens after the first D in passes of R
// with logits for each (what verifies drafted tokens) instead of decoding. --chunk: tokens per
// prefill chunk.
//
// Every phase runs twice: without the profiler for the true speed, then with it for the split.
// --gemv, --gemm-min-rows, --moe-sort-min-rows and --attn-* override entries of this chip's
// ChipProfile, to tune launch shapes and kernel thresholds without rebuilding (tune_gpu.py drives
// them).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backends/metal/chip_id.hpp"
#include "backends/metal/op_profiler.hpp"
#include "core/clock.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"

namespace {

using sydrix::Status;
using sydrix::backends::metal::OpProfiler;

struct Args {
  std::string model;
  uint32_t depth = 0;
  uint32_t tokens = 32;
  uint32_t prefill = 0;
  uint32_t reps = 3;
  uint32_t rows = 0;
  uint32_t chunk = 0;  // what suits the model
  std::vector<int32_t> text;
  std::string chip_id = sydrix::backends::metal::current_chip_id();
  sydrix::backends::metal::ChipProfileMatch tuned =
      sydrix::backends::metal::find_chip_profile(chip_id);
  sydrix::backends::metal::ChipProfile chip = tuned.profile;
};

[[noreturn]] void die(const std::string& message) {
  std::fprintf(stderr, "sydrix_kernel_profile: %s\n", message.c_str());
  std::exit(1);
}

void check(const Status& status) {
  if (!status.is_ok()) {
    die(status.message());
  }
}

std::vector<int32_t> read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<int32_t> ids;
  for (int32_t id = 0; in.read(reinterpret_cast<char*>(&id), sizeof(id));) {
    ids.push_back(id);
  }
  return ids;
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--", 0) != 0) {
      a.model = arg;
      continue;
    }
    if (i + 1 >= argc) {
      die("missing value for " + arg);
    }
    const std::string value = argv[++i];
    const auto number = static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
    if (arg == "--depth") {
      a.depth = number;
    } else if (arg == "--tokens") {
      a.tokens = number;
    } else if (arg == "--prefill") {
      a.prefill = number;
    } else if (arg == "--reps") {
      a.reps = std::max(1U, number);
    } else if (arg == "--rows") {
      a.rows = number;
    } else if (arg == "--chunk") {
      a.chunk = number;
    } else if (arg == "--text") {
      a.text = read_text(value);
      if (a.text.empty()) {
        die("no token ids in " + value);
      }
    } else if (arg == "--gemv") {
      const auto eq = value.find('=');
      const auto dtype = sydrix::format::parse_dtype(value.substr(0, eq));
      unsigned rows = 0;
      unsigned sgs = 0;
      if (eq == std::string::npos || !dtype ||
          std::sscanf(value.c_str() + eq + 1, "%ux%u", &rows, &sgs) != 2) {
        die("--gemv expects <dtype>=<rows_per_sg>x<sgs_per_tg>");
      }
      a.chip.gemv[sydrix::format::index_of(*dtype)] = {rows, sgs, rows};
    } else if (arg == "--attn-sgs") {
      a.chip.attention_decode_min_sgs = number;
      a.chip.attention_decode_max_sgs = number;
    } else if (arg == "--attn-prefill-min-rows") {
      a.chip.attention_prefill_min_rows = number;
    } else if (arg == "--attn-keys-per-sg") {
      a.chip.attention_decode_keys_per_sg = std::max(1U, number);
    } else if (arg == "--attn-matrix-min-keys") {
      a.chip.attention_matrix_min_keys = number;
    } else if (arg == "--attn-matrix-sgs") {
      a.chip.attention_matrix_sgs = std::max(1U, number);
    } else if (arg == "--moe-sort-min-rows") {
      a.chip.moe_sort_min_rows = number;
    } else if (arg == "--gemm-min-rows") {
      const auto eq = value.find('=');
      const auto dtype = sydrix::format::parse_dtype(value.substr(0, eq));
      char* end = nullptr;
      const unsigned long rows =
          eq == std::string::npos ? 0 : std::strtoul(value.c_str() + eq + 1, &end, 10);
      if (!dtype || eq == std::string::npos || end == value.c_str() + eq + 1 || *end != '\0' ||
          rows == 0) {
        die("--gemm-min-rows expects <dtype>=<rows>");
      }
      a.chip.gemm_min_rows[sydrix::format::index_of(*dtype)] = static_cast<uint32_t>(rows);
    } else {
      die("unknown option " + arg);
    }
  }
  if (a.model.empty()) {
    die("usage: sydrix_kernel_profile <model.sdx> [options], see the file header");
  }
  return a;
}

std::vector<int32_t> prompt(const Args& a, uint32_t n, uint32_t vocab) {
  if (!a.text.empty()) {
    if (a.text.size() < n) {
      die("--text has fewer tokens than asked for");
    }
    return {a.text.begin(), a.text.begin() + n};
  }
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>(1000 + (static_cast<uint64_t>(i) * 7919) % (vocab / 2));
  }
  return t;
}

void print_table(const OpProfiler& profiler, uint32_t steps) {
  auto totals = profiler.totals();
  std::sort(totals.begin(), totals.end(),
            [](const auto& x, const auto& y) { return x.seconds > y.seconds; });
  double sum = 0.0;
  for (const auto& t : totals) {
    sum += t.seconds;
  }
  std::printf("  %-18s %10s %7s %9s %9s\n", "op", "ms/step", "share", "GB/s", "ops/step");
  for (const auto& t : totals) {
    std::printf("  %-18s %10.3f %6.1f%% ", t.op.c_str(), t.seconds * 1e3 / steps,
                100.0 * t.seconds / sum);
    if (t.bytes != 0) {
      std::printf("%9.1f", static_cast<double>(t.bytes) / t.seconds * 1e-9);
    } else {
      std::printf("%9s", "-");
    }
    std::printf(" %9.1f\n", static_cast<double>(t.count) / steps);
  }
  std::printf("  %-18s %10.3f\n", "sum", sum * 1e3 / steps);
  if (profiler.dropped() != 0) {
    std::printf("  (%llu ops not timed)\n", static_cast<unsigned long long>(profiler.dropped()));
  }
}

double seconds(const std::function<void()>& fn) {
  const double t0 = sydrix::core::monotonic_seconds();
  fn();
  return sydrix::core::monotonic_seconds() - t0;
}

}  // namespace

int main(int argc, char** argv) {
  const Args a = parse(argc, argv);
  sydrix::runtime::RuntimeConfig config;
  config.metallib_path = SYDRIX_METALLIB_PATH;
  config.memory_wait_seconds = 600;
  config.chip = a.chip;
  auto runtime = sydrix::runtime::Runtime::create(config);
  check(runtime.is_ok() ? Status::ok() : runtime.status());
  auto& rt = *runtime.value();
  auto model = sydrix::runtime::Model::load(rt, a.model, {});
  check(model.is_ok() ? Status::ok() : model.status());
  sydrix::runtime::SessionOptions options;
  options.max_context = std::max(a.depth + a.tokens + 2, a.prefill) + 1;
  options.max_chunk = a.chunk;
  options.max_logit_rows = std::max(1U, a.rows);
  auto created = sydrix::runtime::Session::create(*model.value(), options);
  check(created.is_ok() ? Status::ok() : created.status());
  auto& session = *created.value();
  auto profiler = OpProfiler::create(*rt.gpu());
  check(profiler.is_ok() ? Status::ok() : profiler.status());
  auto& prof = *profiler.value();
  const uint32_t vocab = model.value()->plan().arch.vocab_size;
  std::printf("chip %s, parameters of %.*s\n", a.chip_id.c_str(),
              static_cast<int>(a.tuned.tuned_on.size()), a.tuned.tuned_on.data());

  if (a.prefill != 0) {
    const auto tokens = prompt(a, a.prefill, vocab);
    double best = 1e30;
    for (uint32_t r = 0; r <= a.reps; ++r) {  // the first pass calibrates chunk sizes
      check(session.truncate(0).status());
      const double s = seconds([&] { check(session.prefill(tokens)); });
      best = r == 0 ? best : std::min(best, s);
    }
    std::printf("prefill %u tokens: %.1f tok/s (best of %u)\n", a.prefill, a.prefill / best,
                a.reps);
    session.set_profiler(&prof);
    check(session.truncate(0).status());
    check(session.prefill(tokens));
    session.set_profiler(nullptr);
    print_table(prof, 1);
    prof.reset();
  }
  if (a.tokens != 0) {
    const uint32_t depth = std::max(1U, a.depth);
    const auto tokens = prompt(a, a.rows == 0 ? depth : depth + a.tokens, vocab);
    const std::span<const int32_t> before(tokens.data(), depth);
    const std::span<const int32_t> after = std::span(tokens).subspan(depth);
    const sydrix::sampling::SamplingParams greedy;
    const auto rewind = [&] {
      // A model with recurrent state goes back to where it has kept one, which can be earlier.
      const auto kept = session.truncate(depth);
      check(kept.status());
      if (kept.value() < depth) {
        check(session.prefill(before.subspan(kept.value())));
      } else if (a.rows == 0) {
        check(session.decode(greedy, {}).status());  // recomputes the truncated logits
      }
    };
    const auto decode = [&] {
      if (a.rows != 0) {
        check(session.prefill_all_logits(after, [](size_t, uint32_t, const float*) {}));
        return;
      }
      for (uint32_t i = 0; i < a.tokens; ++i) {
        check(session.decode(greedy, {}).status());
      }
    };
    double best = 1e30;
    double gpu = 0.0;
    check(session.truncate(0).status());
    check(session.prefill(before));
    for (uint32_t r = 0; r < a.reps; ++r) {
      rewind();
      const double gpu0 = rt.stats().gpu_seconds;
      const double s = seconds(decode);
      if (s < best) {
        best = s;
        gpu = rt.stats().gpu_seconds - gpu0;
      }
    }
    const uint32_t rows = std::max(1U, a.rows);
    const uint32_t steps = (a.tokens + rows - 1) / rows;
    std::printf(
        "decode at depth %u, %u per pass: %.2f tok/s, %.3f ms/pass, GPU %.3f ms/pass (best of "
        "%u)\n",
        a.depth, rows, a.tokens / best, best * 1e3 / steps, gpu * 1e3 / steps, a.reps);
    rewind();
    session.set_profiler(&prof);
    decode();
    session.set_profiler(nullptr);
    print_table(prof, steps);
  }
  return 0;
}
