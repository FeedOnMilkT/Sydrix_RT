import sys
from pathlib import Path

folder = Path("bills", sys.argv[1])
bills = sorted(folder.glob("c*.txt"))
(folder / "INDEX.txt").write_text("".join(f"{p.stem} {p.read_text(encoding='utf-8')}" for p in bills), encoding="utf-8")
print(f"{len(bills)} bills")
