python3 - <<'EOF'
def swap(p, a, b):
    s = open(p).read()
    assert a in s
    open(p, "w").write(s.replace(a, b))
swap("config.json", '"input"', '"input_dir"')
swap("scripts/clean.py", '            readings.setdefault(row["sensor"], []).append(float(row["value"]))\n',
     '            try:\n                value = float(row["value"])\n            except ValueError:\n                continue\n'
     '            readings.setdefault(row["sensor"], []).append(value)\n')
swap("scripts/render.py", 'config["ignored"]', 'config["ignore"]')
swap("scripts/render.py", 'Path("out/report.txt")', 'Path("out").mkdir(exist_ok=True)\nPath("out/report.txt")')
EOF
make report
