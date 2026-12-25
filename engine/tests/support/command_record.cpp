#include "support/command_record.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
#include <vector>

#include "backends/metal/command_log.hpp"
#include "test_harness.hpp"

namespace sydrix::test {

namespace {

std::vector<std::string> lines_of(const std::string& text) {
  std::vector<std::string> out;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) {
    out.push_back(line);
  }
  return out;
}

// The first difference, below the title of the pass it is in.
void show_difference(const std::string& file, const std::string& want, const std::string& got) {
  const auto a = lines_of(want);
  const auto b = lines_of(got);
  size_t at = 0;
  std::string title;
  for (; at < std::min(a.size(), b.size()) && a[at] == b[at]; ++at) {
    title = a[at].starts_with("## ") ? a[at] : title;
  }
  std::fprintf(stderr, "  %s, line %zu, %s\n", file.c_str(), at + 1, title.c_str());
  constexpr size_t kLines = 4;
  for (const auto& [mark, lines] : {std::pair{'-', &a}, std::pair{'+', &b}}) {
    for (size_t i = at; i < std::min(at + kLines, lines->size()); ++i) {
      std::fprintf(stderr, "  %c %s\n", mark, (*lines)[i].c_str());
    }
  }
}

}  // namespace

void CommandRecord::add(const std::string& title, const std::function<void()>& pass) {
  auto& gpu = *runtime_.gpu();
  backends::metal::CommandLog log(gpu);
  gpu.set_command_log(&log);
  pass();
  gpu.set_command_log(nullptr);
  text_ += "\n## " + title + "\n" + log.take();
}

void CommandRecord::check() const {
  const std::filesystem::path file =
      std::filesystem::path(SYDRIX_REPO_DIR) / "engine/tests/commands" / (name_ + ".txt");
  const std::string chip = "# " + runtime_.gpu()->name() + "\n";
  const char* update = std::getenv("SYDRIX_UPDATE_COMMANDS");
  if (update != nullptr && std::string_view(update) == "1") {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file) << chip << text_;
    return;
  }
  std::ifstream in(file);
  std::stringstream stored;
  stored << in.rdbuf();
  const std::string want = stored.str();
  if (!want.empty() && !want.starts_with(chip)) {
    SKIP("the records are of another GPU");
  }
  if (want == chip + text_) {
    return;
  }
  show_difference(file.string(), want, chip + text_);
  std::fprintf(stderr,
               "  This model now has the GPU do something else. If that is meant, measure the "
               "models it stands for (scripts/dev guard), then SYDRIX_UPDATE_COMMANDS=1.\n");
  CHECK(want == chip + text_);
}

}  // namespace sydrix::test
