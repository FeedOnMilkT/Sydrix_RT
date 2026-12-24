cat > summarise.py <<'EOF'
import csv
import json
import re
from collections import defaultdict
from decimal import Decimal

last = {}
with open("orders.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        last[row["id"]] = row
months = defaultdict(lambda: [0, Decimal(0)])
for row in last.values():
    amount = re.sub(r"[¥,\s]", "", row["amount"])
    sign = {"paid": 1, "refunded": -1}.get(row["status"])
    if not amount or not sign:
        continue
    d = row["date"]
    month = f"{d[6:]}-{d[3:5]}" if "/" in d else d[:7]
    months[month][0] += sign == 1
    months[month][1] += sign * Decimal(amount)
out = {m: {"orders": n, "total": float(t)} for m, (n, t) in sorted(months.items())}
json.dump(out, open("report.json", "w"), indent=2)
EOF
python3 summarise.py
