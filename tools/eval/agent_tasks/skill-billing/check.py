from pathlib import Path as _P

b = {p.stem: p.read_text() for p in _P("bills/2026-03").glob("c*.txt")}
check("everybody active, nobody else", lambda: sorted(b) == ["c01", "c02", "c04", "c05"])
check("the discount", lambda: b["c02"] == "Bob: 45.00\n" and b["c04"] == "Dan: 45.00\n")
check("the others pay in full", lambda: b["c01"] == "Ann Lee: 20.00\n" and b["c05"] == "Eva: 20.00\n")
check("the index, made last", lambda: read("bills/2026-03/INDEX.txt")
      == "c01 Ann Lee: 20.00\nc02 Bob: 45.00\nc04 Dan: 45.00\nc05 Eva: 20.00\n")
check("no other month", lambda: [p.name for p in _P("bills").iterdir()] == ["2026-03"])
