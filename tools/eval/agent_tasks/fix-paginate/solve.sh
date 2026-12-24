python3 - <<'EOF'
s = open("paginate.py").read()
open("paginate.py", "w").write(s.replace("return total // size + 1", "return -(-total // size)"))
EOF
