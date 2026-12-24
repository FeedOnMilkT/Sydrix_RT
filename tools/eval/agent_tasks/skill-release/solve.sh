python3 -m unittest -q
sed -i '' 's/VERSION = "1.4.2"/VERSION = "1.5.0"/' app.py
sed -i '' 's/"version": "1.4.2"/"version": "1.5.0"/' package.json
python3 - <<'EOF'
s = open("CHANGELOG.md").read()
new = "## 1.5.0 (2026-12-24)\n\n- Add an export to CSV.\n- Fix the line height of the news.\n- Fix the colours in dark mode.\n\n"
open("CHANGELOG.md", "w").write(s.replace("# Changelog\n\n", "# Changelog\n\n" + new, 1))
EOF
rm changes/f*.md
python3 -m unittest -q
