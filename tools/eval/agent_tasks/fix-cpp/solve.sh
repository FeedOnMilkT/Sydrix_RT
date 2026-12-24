python3 - <<'EOF'
s = open("tokens.hpp").read()
s = s.replace("#include <string_view>\n", "#include <string_view>\n#include <vector>\n")
s = s.replace("split(std::string_view line);", "split(std::string_view line) const;")
open("tokens.hpp", "w").write(s)
s = open("tokens.cpp").read()
s = s.replace("quoted = true;", "quoted = !quoted;")
s = s.replace("if (!field.empty()) fields.push_back(field);", "fields.push_back(field);")
open("tokens.cpp", "w").write(s)
EOF
