python3 - <<'EOF'
import hashlib, re
from pathlib import Path
seen = set()
for p in sorted(Path("inbox").iterdir(), key=lambda p: p.name):
    h = hashlib.sha256(p.read_bytes()).digest()
    if h in seen:
        p.unlink()
        continue
    seen.add(h)
    m = re.match(r"IMG_(\d{4})(\d{2})\d{2}_\d{6}.*\.jpg$", p.name)
    to = Path("photos", f"{m[1]}-{m[2]}") if m else Path("docs") if p.suffix == ".pdf" else None
    if to:
        to.mkdir(parents=True, exist_ok=True)
        p.rename(to / p.name)
EOF
