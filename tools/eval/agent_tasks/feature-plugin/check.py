import json as _json


def render(rows):
    return run("python3 export.py markdown", _json.dumps(rows)).stdout


def table(rows):
    """The cells, whatever the padding; an escaped bar is part of its cell."""
    lines = render(rows).strip().splitlines()
    split = lambda x: [c.strip() for c in x.strip().strip("|").replace("\\|", "\0").split("|")]
    return [[c.replace("\0", "\\|") for c in split(x)] for x in lines]


check("rows and missing cells", lambda: [r for i, r in enumerate(table(
    [{"a": 1, "b": "x"}, {"b": "y", "c": 0}])) if i != 1]
    == [["a", "b", "c"], ["1", "x", ""], ["", "y", "0"]])
check("a rule under the head", lambda: all(set(c) <= set("-:") and "-" in c for c in table([{"a": 1}])[1]))
check("bars, line breaks, None", lambda: table([{"a": "x|y\nz", "b": None, "c": 1}])[2] == ["x\\|y<br>z", "", "1"])
check("one line break at the end, also of an empty table", lambda: all(
    t.endswith("\n") and not t.endswith("\n\n") for t in (render([{"a": 1}]), render([]))))
check("a module of its own", lambda: exists("exporters/markdown_format.py"))
check("the extension has no dot", lambda: load("exporters").FORMATS["markdown"].extension in ("md", "markdown"))
check("the README has a row behind json", lambda: read("README.md").find("`markdown`")
      > read("README.md").find("`json`") > 0)
check("tests exist and pass", lambda: exists("tests/test_markdown.py")
      and read("tests/test_markdown.py").count("def test") >= 3
      and run("python3 -m unittest discover -q tests").returncode == 0)
