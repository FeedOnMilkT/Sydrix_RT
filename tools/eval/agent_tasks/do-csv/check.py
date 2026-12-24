import csv as _csv
import json as _json
from collections import defaultdict as _dd

rows = {}
for x in _csv.DictReader(read("orders.csv").splitlines()):
    rows[x["id"]] = x
want = _dd(lambda: [0, 0])
for x in rows.values():
    digits = "".join(c for c in x["amount"] if c.isdigit())
    if digits and x["status"] != "cancelled":
        d = x["date"]
        cell = want[d[:7] if "-" in d else d[6:] + "-" + d[3:5]]
        cell[0] += x["status"] == "paid"
        cell[1] += int(digits) * (1 if x["status"] == "paid" else -1)
got = _json.loads(read("report.json"))
check("the months, in order", lambda: list(got) == sorted(want))
check("numbers of orders", lambda: {m: v["orders"] for m, v in got.items()} == {m: v[0] for m, v in want.items()})
check("totals", lambda: all(abs(got[m]["total"] * 100 - v[1]) < 0.51 for m, v in want.items()))
