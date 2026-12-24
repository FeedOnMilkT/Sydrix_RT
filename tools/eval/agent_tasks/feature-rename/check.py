import re as _re


def old_left():
    files = ("users.py", "greet.py", "test_users.py", "README.md", "jobs.json", "jobs.py")
    return [f for f in files if _re.search(r"\bfetch_user\b", read(f))]


log = read("CHANGELOG.md")
new, _, past = log.partition("## 1.1.0")
check("the tests pass", lambda: run("python3 -m unittest -q").returncode == 0)
check("the new name works", lambda: load("users.py").load_user(3) == "cat")
check("the old name is gone", lambda: old_left() == [])
check("the similar name is untouched", lambda: "def prefetch_user_ids" in read("users.py"))
check("the jobs still run", lambda: load("jobs.py").run_jobs() == {"owner": "ann", "warm-up": [1, 2]})
check("history is untouched", lambda: past.strip().splitlines() == [
    "- `fetch_user` returns None for unknown users instead of raising.", "", "## 1.0.0", "",
    "- First release with `fetch_user`."])
check("the change is noted", lambda: "load_user" in new and "## Unreleased" in new)
