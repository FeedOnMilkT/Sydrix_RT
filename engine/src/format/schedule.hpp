#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"
#include "format/pass_time.hpp"

namespace sydrix::format {

// What suits one model on one chip, as calibration measured it (ADR-024): a section of numbers for
// each module of the GPU's work that has something to choose, and how the Neural Engine shares it.
// Every module reads its own section when the model is loaded, and nobody reads one while it runs.
// Speed depends on it, results do not.
class Schedule {
 public:
  // A section of plain numbers and tables.
  void set(const std::string& section, const std::string& name, nlohmann::json value) {
    sections_[section][name] = std::move(value);
  }
  // A section with entries for several things. The names of an entry that are also in the key of a
  // thing say which ones it is for, and an entry without any is for all of them.
  void add(const std::string& section, nlohmann::json entry) {
    sections_[section].push_back(std::move(entry));
  }

  // The numbers of a section of plain numbers, or of all entries for `key`, where the later ones
  // win. Empty if there are none.
  [[nodiscard]] nlohmann::json find(std::string_view section) const;
  [[nodiscard]] nlohmann::json find(std::string_view section, const nlohmann::json& key) const;

  [[nodiscard]] const nlohmann::json& sections() const { return sections_; }
  // For format::read_ane_products(); null if the Neural Engine has no part in this model.
  [[nodiscard]] const nlohmann::json& neural_engine() const { return neural_engine_; }

  // A file of format "sydrix-schedule" (docs/specs/schedule.md).
  static Result<Schedule> read(const std::filesystem::path& path);

 private:
  nlohmann::json sections_ = nlohmann::json::object();
  nlohmann::json neural_engine_;
};

// The parameters of one module while it is loaded. Each has its default already and keeps it unless
// the section names another value.
//
// The module also says here how calibration finds them: what to try, and what to time. The tool
// (tools/bench/kernels/tune_gpu.py) gets these trials from the engine and knows only the three
// kinds below, so a new parameter, or a new module, needs nothing outside the file that has it.
class Params {
 public:
  // `given`: what Schedule::find() returned for `section`.
  Params(std::string section, nlohmann::json given)
      : section_(std::move(section)), given_(std::move(given)) {}

  void number(const char* name, uint32_t& value, uint32_t least = 1, uint32_t most = UINT32_MAX);
  // How long passes of several sizes take; empty until somebody has measured it.
  void times(const char* name, std::vector<PassTime>& value);
  // For what several numbers have to fulfil together.
  void require(bool fulfilled, const std::string& what);

  // Tokens of context for a trial that has nothing to do with it: attention takes no time yet.
  static constexpr uint32_t kNoContext = 64;
  // To find: the fastest of `candidates`, each a value for every one of `names`, for a pass of
  // `rows` tokens (one: a single token) that comes after `context` others.
  void try_each(std::initializer_list<const char*> names,
                std::initializer_list<std::vector<uint32_t>> candidates, uint32_t context,
                uint32_t rows = 1);
  // To find: the size from which on another way of doing the work is the faster one, which is what
  // the number `name` says. `sizes` are in ascending order.
  enum class Size : uint8_t {
    kRows,     // the tokens of a pass
    kContext,  // the tokens before a single one
  };
  void try_from(const char* name, std::initializer_list<uint32_t> sizes, Size size);
  // To measure: the times() called `name`, of prefill passes over so many tokens.
  void time_passes(const char* name, const std::vector<uint32_t>& tokens);

  // The first number out of its range, unfulfilled requirement or name that no number has.
  [[nodiscard]] Status status() const;
  // All numbers and tables with the values that they got.
  [[nodiscard]] const nlohmann::json& used() const { return used_; }
  // As in docs/specs/schedule.md, without the section.
  [[nodiscard]] const nlohmann::json& trials() const { return trials_; }

 private:
  std::string section_;
  nlohmann::json given_;
  nlohmann::json used_ = nlohmann::json::object();
  nlohmann::json trials_ = nlohmann::json::array();
  std::string error_;
};

// Hands a schedule out to the modules of one model while it is loaded, and keeps what they made of
// it. The schedule has to outlive it.
class ScheduleReader {
 public:
  using Declare = std::function<void(Params&)>;
  explicit ScheduleReader(const Schedule& given) : given_(given) {}

  // `declare` names the parameters of the section, which have their values when it returns.
  void read(const std::string& section, const Declare& declare);
  // The same for one of several things. A trial is for all things that are `alike`: that have the
  // same of these names in their keys.
  void read(const std::string& section, const nlohmann::json& key,
            std::initializer_list<const char*> alike, const Declare& declare);

  // After the last module: the first error, or a section that none of them has read.
  [[nodiscard]] Status status() const;
  // The schedule with every number that was asked for, the defaults included.
  [[nodiscard]] const Schedule& used() const { return used_; }
  // What calibration can try for this model.
  [[nodiscard]] const nlohmann::json& trials() const { return trials_; }

 private:
  void keep(const std::string& section, const nlohmann::json& where, const Params& params);

  const Schedule& given_;
  Schedule used_;
  nlohmann::json trials_ = nlohmann::json::array();
  Status status_ = Status::ok();
};

}  // namespace sydrix::format
