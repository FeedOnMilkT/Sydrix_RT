python3 - <<'EOF'
import re
for p in ("users.py", "greet.py", "test_users.py", "README.md", "jobs.json"):
    s = open(p).read()
    open(p, "w").write(re.sub(r"\bfetch_user\b", "load_user", s))
s = open("CHANGELOG.md").read()
open("CHANGELOG.md", "w").write(s.replace("## Unreleased\n", "## Unreleased\n\n- Renamed `fetch_user` to `load_user`.\n", 1))
EOF
