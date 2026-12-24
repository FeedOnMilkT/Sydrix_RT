cat > calc.py <<'EOF'
import re


class CalcError(ValueError):
    pass


_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*|\.\d+)|([A-Za-z_]\w*)|(\*\*|[-+*/%(),]))")
_FUNCTIONS = {"min": min, "max": max, "abs": abs}


class _Parser:
    def __init__(self, text, variables):
        self.tokens, self.at, self.variables = [], 0, variables
        pos, text = 0, text.rstrip()
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m:
                raise CalcError(f"unexpected character at {pos}")
            self.tokens.append(m.groups())
            pos = m.end()

    def peek(self):
        return self.tokens[self.at][2] if self.at < len(self.tokens) else None

    def take(self, *ops):
        op = self.peek()
        if op is not None and op in ops:
            self.at += 1
            return op
        return None

    def need(self, op):
        if not self.take(op):
            raise CalcError(f"expected {op}")

    def sum(self):
        left = self.product()
        while op := self.take("+", "-"):
            right = self.product()
            left = left + right if op == "+" else left - right
        return left

    def product(self):
        left = self.unary()
        while op := self.take("*", "/", "%"):
            right = self.unary()
            left = left * right if op == "*" else left / right if op == "/" else left % right
        return left

    def unary(self):
        return -self.unary() if self.take("-") else self.power()

    def power(self):
        base = self.atom()
        return base ** self.unary() if self.take("**") else base

    def atom(self):
        if self.take("("):
            value = self.sum()
            self.need(")")
            return value
        if self.at >= len(self.tokens):
            raise CalcError("unexpected end")
        number, name, op = self.tokens[self.at]
        self.at += 1
        if number:
            return float(number) if "." in number else int(number)
        if not name:
            raise CalcError(f"unexpected {op}")
        if self.take("("):
            if name not in _FUNCTIONS:
                raise CalcError(f"unknown function {name}")
            args = [self.sum()]
            while self.take(","):
                args.append(self.sum())
            self.need(")")
            if name == "abs" and len(args) != 1:
                raise CalcError("abs takes one argument")
            return abs(args[0]) if name == "abs" else _FUNCTIONS[name](args)
        if name not in self.variables:
            raise CalcError(f"unknown variable {name}")
        return self.variables[name]


def evaluate(text, variables=None):
    parser = _Parser(text, variables or {})
    try:
        value = parser.sum()
    except (ArithmeticError, TypeError) as e:
        raise CalcError(str(e)) from e
    if parser.at != len(parser.tokens):
        raise CalcError("unexpected text after the expression")
    return value
EOF
