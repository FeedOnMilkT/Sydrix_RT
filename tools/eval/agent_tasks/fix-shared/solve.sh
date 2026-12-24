python3 - <<'EOF'
p = "app/session.py"
s = open(p).read()
s = s.replace("favourites=[]", "favourites=None")
s = s.replace("self.favourites = favourites\n", "self.favourites = list(favourites or [])\n")
open(p, "w").write(s)
p = "app/recent.py"
s = open(p).read()
s = s.replace("    limit = 5\n    items = []\n", "    limit = 5\n\n    def __init__(self):\n        self.items = []\n")
open(p, "w").write(s)
EOF
