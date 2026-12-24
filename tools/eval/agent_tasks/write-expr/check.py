import re as _re

m = load("calc.py")
ev = m.evaluate


def like_python(*texts):
    return lambda: all(abs(ev(t) - eval(t)) < 1e-9 for t in texts)


check("precedence", like_python("1+2*3", "(1+2)*3", "10-4-3", "20/2/5", "7%4*2", "2*3%4", "1.5+.5"))
check("power is right associative", like_python("2**3**2", "2*3**2"))
check("minus and power", like_python("-2**2", "2**-1", "(-2)**2", "--3", "3--2", "2*-3", "-(1+2)"))
check("functions", lambda: ev("max(1, 2+3, 4)") == 5 and ev("min(3)") == 3 and ev("abs(-2)*2") == 4)
check("nested functions", lambda: ev("max(min(1,2), abs(-7))") == 7)
check("variables", lambda: ev("a*b_1 - a", {"a": 3, "b_1": 5}) == 12)
for name, texts in {
    "syntax": ["1+", "*2", "(1+2", "1+2)", "1 2", "2 $ 3", "1,2", "()", "3 4 +"],
    "empty": ["", "   "],
    "unknown names": ["x", "foo(1)", "min"],
    "division by zero": ["1/0", "1%0"],
    "arguments": ["min()", "abs(1,2)", "max(1,)"],
}.items():
    check("refuses: " + name, lambda t=texts: all(raises(m.CalcError, ev, x) for x in t))
check("CalcError is a ValueError", lambda: issubclass(m.CalcError, ValueError))
check("no eval, exec, compile, ast", lambda: not _re.search(
    r"(?<![\w.])(eval|exec|compile)\s*\(|\bimport ast\b|\bfrom ast\b", read("calc.py")))
