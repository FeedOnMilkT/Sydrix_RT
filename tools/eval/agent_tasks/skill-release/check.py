import json as _json
from pathlib import Path as _P

p = _json.loads(read("package.json"))
log = read("CHANGELOG.md")
top, _, past = log.partition("## 1.4.2 (2026-11-30)")
check("the right number", lambda: load("app.py").VERSION == "1.5.0")
check("in the package too, and only there", lambda: p == {"name": "app", "version": "1.5.0", "engines": {"node": ">=1.4.2"}})
check("the new section", lambda: [x for x in top.splitlines() if x.strip()] == [
    "# Changelog", "## 1.5.0 (2026-12-24)", "- Add an export to CSV.",
    "- Fix the line height of the news.", "- Fix the colours in dark mode."])
check("the old sections stay", lambda: past.strip().endswith("- Fix the title.") and "empty input" in past)
check("the notes are used up", lambda: [x.name for x in _P("changes").iterdir()] == ["README.md"])
