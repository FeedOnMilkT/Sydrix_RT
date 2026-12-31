#include "format/schedule.hpp"

#include <algorithm>
#include <fstream>

namespace sydrix::format {

using nlohmann::json;

namespace {
constexpr int kVersion = 1;
}

json Schedule::find(std::string_view section) const {
  const auto it = sections_.find(section);
  return it == sections_.end() ? json::object() : *it;
}

json Schedule::find(std::string_view section, const json& key) const {
  json found = json::object();
  const auto entries = sections_.find(section);
  if (entries == sections_.end()) {
    return found;
  }
  for (const auto& entry : *entries) {
    json numbers = json::object();
    bool meant = true;
    for (const auto& [name, value] : entry.items()) {
      if (const auto k = key.find(name); k == key.end()) {
        numbers[name] = value;
      } else {
        meant = meant && *k == value;
      }
    }
    if (meant) {
      found.update(numbers);
    }
  }
  return found;
}

Result<Schedule> Schedule::read(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(Code::kIo, "cannot open " + path.string());
  }
  const json j = json::parse(in, nullptr, /*allow_exceptions=*/false);
  if (!j.is_object() || j.value("format", json()) != "sydrix-schedule" ||
      j.value("version", json()) != kVersion || !j.value("sections", json()).is_object() ||
      !(j.value("neural_engine", json()).is_null() || j["neural_engine"].is_object())) {
    return Status(Code::kFormat, path.string() + ": not a schedule of version " +
                                     std::to_string(kVersion) +
                                     " (scripts/dev tune-gpu makes one)");
  }
  Schedule s;
  s.sections_ = j["sections"];
  s.neural_engine_ = j.value("neural_engine", json());
  return s;
}

void Params::number(const char* name, uint32_t& value, uint32_t least, uint32_t most) {
  if (const auto it = given_.find(name); it != given_.end()) {
    if (!it->is_number_integer() || it->get<int64_t>() < least || it->get<int64_t>() > most) {
      require(false, std::string(name) + " is " + it->dump() + ", not in " + std::to_string(least) +
                         " .. " + std::to_string(most));
      return;
    }
    value = it->get<uint32_t>();
  }
  used_[name] = value;
}

void Params::times(const char* name, std::vector<PassTime>& value) {
  if (const auto it = given_.find(name); it != given_.end() && *it != json::array()) {
    if (!read_pass_times(*it, value)) {
      value.clear();
      require(false, std::string(name) + " is not a list of [tokens, ms] by increasing tokens");
      return;
    }
  }
  used_[name] = to_json(value);
}

void Params::require(bool fulfilled, const std::string& what) {
  if (!fulfilled && error_.empty()) {
    error_ = what;
  }
}

Status Params::status() const {
  std::string error = error_;
  if (error.empty() && !given_.is_object()) {
    error = "not a section of numbers";
  }
  if (error.empty()) {
    for (const auto& [name, value] : given_.items()) {
      if (!used_.contains(name)) {
        error = "there is no " + name;
        break;
      }
    }
  }
  return error.empty() ? Status::ok()
                       : Status(Code::kInvalidArgument, "schedule, " + section_ + ": " + error);
}

void Params::try_each(std::initializer_list<const char*> names,
                      std::initializer_list<std::vector<uint32_t>> candidates, uint32_t context,
                      uint32_t rows) {
  json trial = {{"find", "fastest"},
                {"names", std::vector<std::string>(names.begin(), names.end())},
                {"candidates", std::vector<std::vector<uint32_t>>(candidates)},
                {"context", context}};
  if (rows != 1) {  // trials written before have none
    trial["rows"] = rows;
  }
  trials_.push_back(std::move(trial));
}

void Params::try_from(const char* name, std::initializer_list<uint32_t> sizes, Size size) {
  trials_.push_back({{"find", "threshold"},
                     {"names", {name}},
                     {"candidates", std::vector<uint32_t>(sizes)},
                     {"size", size == Size::kRows ? "rows" : "context"}});
}

void Params::time_passes(const char* name, const std::vector<uint32_t>& tokens) {
  trials_.push_back(
      {{"find", "times"}, {"names", {name}}, {"candidates", tokens}, {"size", "rows"}});
}

void ScheduleReader::read(const std::string& section, const Declare& declare) {
  Params params(section, given_.find(section));
  declare(params);
  for (const auto& [name, value] : params.used().items()) {
    used_.set(section, name, value);
  }
  keep(section, json::object(), params);
}

void ScheduleReader::read(const std::string& section, const json& key,
                          std::initializer_list<const char*> alike, const Declare& declare) {
  Params params(section, given_.find(section, key));
  declare(params);
  json entry = key;
  entry.update(params.used());
  used_.add(section, std::move(entry));
  json where = json::object();
  for (const char* name : alike) {
    where[name] = key.at(name);
  }
  keep(section, where, params);
}

void ScheduleReader::keep(const std::string& section, const json& where, const Params& params) {
  if (status_.is_ok()) {
    status_ = params.status();
  }
  for (json trial : params.trials()) {
    trial["section"] = section;
    trial["where"] = where;
    if (std::ranges::find(trials_, trial) == trials_.end()) {
      trials_.push_back(std::move(trial));
    }
  }
}

Status ScheduleReader::status() const {
  if (!status_.is_ok()) {
    return status_;
  }
  for (const auto& [section, numbers] : given_.sections().items()) {
    if (!used_.sections().contains(section)) {
      return Status(Code::kInvalidArgument,
                    "schedule: the model has nothing to do with " + section);
    }
  }
  return Status::ok();
}

}  // namespace sydrix::format
