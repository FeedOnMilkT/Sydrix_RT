cat > duration.py <<'EOF'
import re

_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
_ORDER = list(_UNITS)
_PART = re.compile(r"\s*([0-9]+(?:\.[0-9]+)?)(ms|d|h|m|s)", re.ASCII)


def parse_duration(text):
    body = text.strip()
    sign = 1
    if body.startswith("-"):
        sign, body = -1, body[1:]
    at, last, total, fraction = 0, -1, 0.0, False
    if not body or body[0].isspace():
        raise ValueError(f"not a duration: {text!r}")
    while at < len(body):
        part = _PART.match(body, at)
        if not part or fraction:
            raise ValueError(f"not a duration: {text!r}")
        rank = _ORDER.index(part[2])
        if rank <= last:
            raise ValueError(f"units out of order: {text!r}")
        fraction = "." in part[1]
        total += float(part[1]) * _UNITS[part[2]]
        last, at = rank, part.end()
    return sign * total


def format_duration(seconds):
    if seconds == 0:
        return "0s"
    out, left = "-" if seconds < 0 else "", abs(seconds)
    for unit in "dhms":
        n, left = divmod(left, _UNITS[unit])
        if n:
            out += f"{n}{unit}"
    return out
EOF
