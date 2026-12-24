import json as _json

write("t.txt", "b a b c a b Zoé")
out = lambda args: run("python3 count.py " + args).stdout
check("default output", lambda: out("t.txt") == "    3 b\n    2 a\n    1 c\n    1 zoé\n")
check("--top", lambda: out("t.txt --top 2") == "    3 b\n    2 a\n")
check("--json", lambda: list(_json.loads(out("t.txt --json")).items())
      == [("b", 3), ("a", 2), ("c", 1), ("zoé", 1)])
check("both, in front of the file", lambda: _json.loads(out("--json --top 1 t.txt")) == {"b": 3})
check("no file is still an error", lambda: run("python3 count.py").returncode != 0)
