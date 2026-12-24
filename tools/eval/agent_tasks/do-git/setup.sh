python3 - <<'EOF'
import os, subprocess

GOOD = "return round(quantity * unit * 100) / 100"
BAD = "return int(quantity * unit * 100) / 100"
HEAD = '"""Usage: python3 price.py QUANTITY UNIT_PRICE"""\n\nimport sys\n\n\n'
TAIL = '\n\nif __name__ == "__main__":\n    print(f"{total(int(sys.argv[1]), float(sys.argv[2])):.2f}")\n'


def git(*args, day=1):
    when = f"2026-05-{day:02d}T12:00:00+00:00"
    env = dict(os.environ, GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    subprocess.run(["git", "-c", "user.name=dev", "-c", "user.email=dev@example.com", *args],
                   check=True, capture_output=True, env=env)


def price(line, helper):
    if helper:
        body = f"def to_cents(quantity, unit):\n    {line}\n\n\ndef total(quantity, unit):\n    return to_cents(quantity, unit)\n"
    else:
        body = f"def total(quantity, unit):\n    {line}\n"
    return HEAD + body + TAIL


git("init", "-q", "-b", "main")
words = "readme layout wording typos examples names comments spacing links titles".split()
for i in range(1, 25):
    open("price.py", "w").write(price(GOOD if i < 14 else BAD, i >= 19))
    open("NOTES.md", "a").write(f"- {words[i % 10]} {i}\n")
    git("add", "-A", day=i)
    git("commit", "-q", "-m", {1: "first version", 14: "tidy up numbers", 19: "move rounding to a helper"}.get(i, f"improve {words[i % 10]}"), day=i)
EOF
