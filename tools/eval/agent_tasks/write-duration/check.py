m = load("duration.py")
good = {"1h30m": 5400, "2d 4h": 187200, "250ms": 0.25, "1h1.5m": 3690, "-1m30s": -90, "0s": 0,
        "1d1h1m1s1ms": 90061.001, "90m": 5400}
check("examples", lambda: all(abs(m.parse_duration(t) - v) < 1e-6 for t, v in good.items()))
check("returns floats", lambda: isinstance(m.parse_duration("2s"), float))
for name, texts in {
    "empty": ["", " ", "-"],
    "wrong order or repeated": ["1m1h", "1h2h", "1ms1s"],
    "fraction before the end": ["1.5h1m"],
    "no unit, unknown unit": ["5", "1h30", "3w", "h"],
    "space inside a part": ["1 h"],
    "other signs and rubbish": ["--1h", "1h-1m", "+1h", "1h, 2m", "1h30mx"],
}.items():
    check("refuses: " + name, lambda t=texts: all(raises(ValueError, m.parse_duration, x) for x in t))
shown = {5400: "1h30m", 0: "0s", -90: "-1m30s", 86400: "1d", 90061: "1d1h1m1s", 59: "59s"}
check("format", lambda: all(m.format_duration(n) == t for n, t in shown.items()))
