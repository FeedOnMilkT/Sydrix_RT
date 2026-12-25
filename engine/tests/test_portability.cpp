// What decides how the engine behaves on another Mac: chip ids, the schedule of the kernels and
// the resource policy (docs/dev/extending.md). The golden and reference tests cover correctness.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "backends/metal/chip_id.hpp"
#include "backends/metal/kernels.hpp"
#include "common/sdx_shared.h"
#include "format/schedule.hpp"
#include "resource/resource_policy.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::backends::metal::current_chip_id;
using sydrix::backends::metal::KernelLoader;
using sydrix::backends::metal::KernelNeeds;
using sydrix::backends::metal::Kernels;
using sydrix::backends::metal::load_family;
using sydrix::backends::metal::make_chip_id;
using sydrix::backends::metal::OpFamily;
using sydrix::format::Params;
using sydrix::format::Schedule;
using sydrix::format::ScheduleReader;
using sydrix::resource::Profile;
using sydrix::resource::resource_policy;
using sydrix::test::argmax;
using sydrix::test::kGiB;
using sydrix::test::load_tiny;
using sydrix::test::make_runtime;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

}  // namespace

TEST_CASE("chip: ids name the chip and its GPU core count") {
  CHECK(make_chip_id("Apple M2 Pro", 16) == "apple-m2-pro-16gc");
  CHECK(make_chip_id("Apple M4", 10) == "apple-m4-10gc");
  CHECK(current_chip_id().ends_with("gc"));
}

TEST_CASE("schedule: an entry is for everything that it does not rule out, the later one wins") {
  Schedule s;
  s.add("matmul", {{"gemm_min_rows", 2}, {"rows_per_sg", 4}});
  s.add("matmul", {{"dtype", "q5_0"}, {"cols", 896}, {"rows_per_sg", 8}});
  const nlohmann::json narrow = {{"dtype", "q5_0"}, {"rows", 2304}, {"cols", 896}};
  const nlohmann::json wide = {{"dtype", "q5_0"}, {"rows", 2304}, {"cols", 3136}};
  CHECK(s.find("matmul", narrow) == nlohmann::json({{"gemm_min_rows", 2}, {"rows_per_sg", 8}}));
  CHECK(s.find("matmul", wide) == nlohmann::json({{"gemm_min_rows", 2}, {"rows_per_sg", 4}}));
  CHECK(s.find("moe").empty() && s.find("moe", wide).empty());
}

TEST_CASE("schedule: a parameter keeps its default, and what nobody reads is refused") {
  const auto read = [](const nlohmann::json& given, uint32_t& value) {
    Params p("moe", given);
    p.number("sort_min_rows", value, 1, 100);
    return p;
  };
  uint32_t value = 16;
  CHECK(read(nlohmann::json::object(), value).used() == nlohmann::json({{"sort_min_rows", 16}}));
  CHECK(read({{"sort_min_rows", 100}}, value).status().is_ok() && value == 100);
  value = 16;
  const std::vector<nlohmann::json> refused = {{{"sort_min_rows", 0}},    {{"sort_min_rows", 101}},
                                               {{"sort_min_rows", -1}},   {{"sort_min_rows", 2.5}},
                                               {{"sort_min_rows", "9"}},  {{"sort_min_row", 9}},
                                               nlohmann::json::array({9})};
  for (const auto& given : refused) {
    CHECK(read(given, value).status().code() == Code::kInvalidArgument);
    CHECK(value == 16);
  }
}

TEST_CASE("schedule: the modules say what calibration can try, once for things that are alike") {
  const Schedule given;
  ScheduleReader reader(given);
  uint32_t lanes = 4;
  uint32_t from = 8;
  const auto declare = [&](Params& p) {
    p.number("lanes", lanes);
    p.number("from", from);
    p.try_each({"lanes"}, {{2}, {4}}, 1024);
    p.try_from("from", {2, 4, 8}, Params::Size::kRows);
  };
  reader.read("toy", {{"cols", 64}, {"rows", 1}}, {"cols"}, declare);
  reader.read("toy", {{"cols", 64}, {"rows", 2}}, {"cols"}, declare);
  reader.read("toy", {{"cols", 32}, {"rows", 2}}, {"cols"}, declare);
  CHECK(reader.status().is_ok());
  CHECK(reader.used().sections()["toy"].size() == 3);
  CHECK(reader.used().sections()["toy"][1] ==
        nlohmann::json({{"cols", 64}, {"rows", 2}, {"lanes", 4}, {"from", 8}}));
  CHECK(reader.trials().size() == 4);
  CHECK(reader.trials()[0] == nlohmann::json::parse(R"({"section": "toy", "where": {"cols": 64},
      "find": "fastest", "names": ["lanes"], "candidates": [[2], [4]], "context": 1024})"));
  CHECK(reader.trials()[1] == nlohmann::json::parse(R"({"section": "toy", "where": {"cols": 64},
      "find": "threshold", "names": ["from"], "candidates": [2, 4, 8], "size": "rows"})"));
}

namespace {

// A family of ops as a new kind of layer would bring it, all of it.
struct ToyKernels {
  MTL::ComputePipelineState* add = nullptr;
  uint32_t lanes = 4;
};
void load_toy(KernelLoader& l, Params& tuning, ToyKernels& k) {
  tuning.number("lanes", k.lanes, 1, 8);
  tuning.try_each({"lanes"}, {{2}, {4}, {8}}, Params::kNoContext);
  l.get("k_add_inplace_f32", l.line_threads(), k.add);
}
const OpFamily kToyOps = {"toy", &load_family<ToyKernels, load_toy>};

}  // namespace

TEST_CASE("schedule: a new family of ops brings everything itself, and every model has its own") {
  auto rt = make_runtime();
  if (!rt || rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  KernelNeeds with_toy;
  with_toy.add(kToyOps);
  Schedule eight;
  eight.set("toy", "lanes", 8);
  ScheduleReader reader(eight);
  const auto a = Kernels::load(*rt->gpu(), with_toy, reader);
  const auto b = Kernels::load(*rt->gpu(), with_toy);
  REQUIRE(a.is_ok() && b.is_ok() && reader.status().is_ok());
  const auto lanes = [](const Kernels& k) {
    return static_cast<const ToyKernels*>(k.of(kToyOps))->lanes;
  };
  CHECK(lanes(a.value()) == 8 && lanes(b.value()) == 4);
  CHECK(reader.trials().size() == 1 && reader.trials()[0]["section"] == "toy");
  // A model without it does not know the section.
  CHECK(!Kernels::load(*rt->gpu(), {}, eight).is_ok());
  CHECK(Kernels::load(*rt->gpu(), {}).value().of(kToyOps) == nullptr);
}

TEST_CASE("schedule: that of one model leaves the kernels of another alone") {
  auto rt = make_runtime();
  if (!rt || rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  // The same matrix in both models, on one GPU, whose pipelines are shared.
  const KernelNeeds needs{.matrix_shapes = {{.dtype = sydrix::format::SdxDtype::kQ4K,
                                             .rows = 512,
                                             .cols = 256,
                                             .out_width = 512,
                                             .stored_cols = 256,
                                             .in_width = 256}}};
  Schedule other;
  other.add("matmul", {{"rows_per_sg", 8}, {"sgs_per_tg", 1}, {"gemm_min_rows", 2}});
  const auto before = Kernels::load(*rt->gpu(), needs);
  const auto odd = Kernels::load(*rt->gpu(), needs, other);
  const auto after = Kernels::load(*rt->gpu(), needs);
  REQUIRE(before.is_ok() && odd.is_ok() && after.is_ok());
  const auto& a = before.value().shaped[0];
  const auto& b = odd.value().shaped[0];
  const auto& c = after.value().shaped[0];
  CHECK(b.gemm_min_rows == 2 && b.gemv.rows_per_tg == 8 && b.gemv.pso != a.gemv.pso);
  CHECK(c.gemm_min_rows == a.gemm_min_rows && c.gemv.rows_per_tg == a.gemv.rows_per_tg &&
        c.gemv.threads_per_tg == a.gemv.threads_per_tg && c.gemv.pso == a.gemv.pso);
}

TEST_CASE("schedule: what the kernels cannot run is refused at load") {
  auto rt = make_runtime();
  if (!rt || rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(TinyConfig{}, "schedule_bad.sdx");
  const auto refused = [&](const Schedule& s) {
    const auto model = sydrix::runtime::Model::load(*rt, path, {.schedule = s});
    return model.status().code() == Code::kInvalidArgument;
  };
  Schedule rows;
  rows.add("matmul", {{"rows_per_sg", SDX_GEMV_MAX_ROWS + 1}});
  CHECK(refused(rows));
  Schedule never;
  never.add("matmul", {{"gemm_min_rows", 0}});
  CHECK(refused(never));
  Schedule bounds;
  bounds.set("attention", "decode_min_sgs", 9);
  bounds.set("attention", "decode_max_sgs", 8);
  CHECK(refused(bounds));
  Schedule other_model;  // one without experts
  other_model.set("moe", "sort_min_rows", 8);
  CHECK(refused(other_model));
}

TEST_CASE("schedule: a model reads the one that calibration left for it, or does without") {
  auto rt = make_runtime();
  if (!rt || rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto path = sydrix::test::write_tiny_model(TinyConfig{}, "schedule_file.sdx");
  const auto dir = path.parent_path() / "schedule_calib";
  std::filesystem::create_directories(dir);
  // The number of rows from which the model of `path` uses a GEMM, with `text` as its schedule.
  const auto min_rows = [&](const std::string& text) {
    std::ofstream(dir / "schedule_file.schedule.json") << text;
    auto model = sydrix::runtime::Model::load(*rt, path, {.calib_dir = dir});
    CHECK(model.is_ok());
    if (!model.is_ok()) {
      return 0U;
    }
    const auto used = model.value()->forward().schedule().sections();
    return used["matmul"][0]["gemm_min_rows"].get<uint32_t>();
  };
  const auto file = [](const std::string& version, const std::string& sections) {
    return R"({"format": "sydrix-schedule", "version": )" + version + R"(, "sections": )" +
           sections + "}";
  };
  const uint32_t usual = min_rows(file("1", "{}"));
  CHECK(usual != 77);
  CHECK(min_rows(file("1", R"({"matmul": [{"gemm_min_rows": 77}]})")) == 77);
  // Another version, a parameter or a section that this engine does not have, no JSON at all.
  CHECK(min_rows(file("2", R"({"matmul": [{"gemm_min_rows": 77}]})")) == usual);
  CHECK(min_rows(file("1", R"({"matmul": [{"gemm_min_rows": 77, "more": 1}]})")) == usual);
  CHECK(min_rows(file("1", R"({"matmul": [{"gemm_min_rows": 77}], "more": {}})")) == usual);
  CHECK(min_rows("{") == usual);
  // In range, but more threads than a threadgroup of this GPU can have.
  CHECK(min_rows(file("1", R"({"matmul": [{"gemm_min_rows": 77, "sgs_per_tg": 1000}]})")) == usual);
  std::filesystem::remove_all(dir);
}

TEST_CASE("schedule: a very different one changes speed, not the tokens") {
  Schedule other;
  other.set("elementwise", "threads", 64);
  other.add("matmul", {{"rows_per_sg", 1}, {"sgs_per_tg", 1}, {"gemm_min_rows", 2}});
  other.set("attention", "decode_max_rows", 1);
  other.set("attention", "decode_min_sgs", 1);
  other.set("attention", "decode_max_sgs", 4);
  other.set("attention", "prefill_min_rows", 2);
  const TinyConfig c;
  auto a = load_tiny(c, "chip_a.sdx");
  auto b = load_tiny(c, "chip_b.sdx", other);
  if (!a || !b) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto sa = make_session(*a->model, 64);
  auto sb = make_session(*b->model, 64);
  const auto prompt = token_seq(21, c.vocab, 3);
  CHECK(sa->prefill(prompt).is_ok() && sb->prefill(prompt).is_ok());
  for (int i = 0; i < 16; ++i) {
    CHECK(argmax(sa->pending_logits()) == argmax(sb->pending_logits()));
    const auto ta = sa->decode({}, {});
    const auto tb = sb->decode({}, {});
    CHECK(ta.is_ok() && tb.is_ok() && ta.value() == tb.value());
  }
}

TEST_CASE("policy: budgets and headroom scale with the machine") {
  const auto working_set = [](uint64_t ram) { return ram / 4 * 3; };
  for (const uint64_t ram : {8 * kGiB, 16 * kGiB, 64 * kGiB, 192 * kGiB}) {
    for (const auto profile : {Profile::kDedicated, Profile::kCompanion}) {
      const auto p = resource_policy(profile, ram, working_set(ram));
      CHECK(p.memory_budget_bytes > 0 && p.memory_budget_bytes < ram);
      CHECK(p.headroom_bytes > 0 && p.headroom_bytes < ram);
      CHECK(p.max_command_buffer_us > 0);
    }
    CHECK(resource_policy(Profile::kCompanion, ram, working_set(ram)).memory_budget_bytes <
          resource_policy(Profile::kDedicated, ram, working_set(ram)).memory_budget_bytes);
  }
  // 16 GiB: headroom max(2 GiB, 12%) and max(4 GiB, 25%); 64 GiB: the percentages.
  const auto dedicated = resource_policy(Profile::kDedicated, 16 * kGiB, 12 * kGiB);
  const auto companion = resource_policy(Profile::kCompanion, 16 * kGiB, 12 * kGiB);
  CHECK(dedicated.headroom_bytes == 2 * kGiB);
  CHECK(companion.headroom_bytes == 4 * kGiB);
  // Dedicated gives up half of it for a model that needs it; the companion is there to leave room.
  CHECK(dedicated.min_headroom_bytes == 1 * kGiB);
  CHECK(companion.min_headroom_bytes == companion.headroom_bytes);
  CHECK(companion.memory_budget_bytes == 7 * kGiB);
  // The companion gives way: to the foreground all the time, and altogether when nobody uses it.
  CHECK(dedicated.gpu_duty_cycle_pct == 100 && companion.gpu_duty_cycle_pct <= 50);
  CHECK(!dedicated.release_model_on_pressure && companion.release_model_on_pressure);
  CHECK(dedicated.idle_release_s == 0 && companion.idle_release_s > 0);
  CHECK(resource_policy(Profile::kDedicated, 64 * kGiB, 0).headroom_bytes == 64 * kGiB * 12 / 100);
  CHECK(resource_policy(Profile::kCompanion, 64 * kGiB, 0).headroom_bytes == 16 * kGiB);
}

TEST_CASE("policy: a model can lower the least headroom, never raise it") {
  auto p = resource_policy(Profile::kDedicated, 16 * kGiB, 12 * kGiB);
  sydrix::resource::lower_min_headroom(p, 0);
  CHECK(p.min_headroom_bytes == 1 * kGiB);
  sydrix::resource::lower_min_headroom(p, 4096);
  CHECK(p.min_headroom_bytes == 1 * kGiB);
  sydrix::resource::lower_min_headroom(p, 256);
  CHECK(p.min_headroom_bytes == kGiB / 4);
  CHECK(p.headroom_bytes == 2 * kGiB);  // what everything else has to leave
}
