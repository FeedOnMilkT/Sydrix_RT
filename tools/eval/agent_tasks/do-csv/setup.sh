python3 - <<'EOF'
import random

r = random.Random(3)
rows = []
for i in range(1, 121):
    month, day = r.randint(1, 4), r.randint(1, 28)
    date = f"2026-{month:02d}-{day:02d}" if r.random() < 0.6 else f"{day:02d}/{month:02d}/2026"
    cents = r.randint(500, 450000)
    amount = r.choice(["{:.2f}", "¥{:.2f}", "¥ {:,.2f}", " {:,.2f} "]).format(cents / 100)
    if r.random() < 0.06:
        amount = ""
    rows.append([f"A{i:03d}", date, amount, r.choices(["paid", "refunded", "cancelled"], [7, 2, 1])[0]])
for i in (5, 17, 40, 77):
    again = list(rows[i])
    again[2], again[3] = "¥1,000.10", "paid" if i != 40 else "cancelled"
    rows.append(again)
with open("orders.csv", "w", encoding="utf-8") as f:
    f.write("id,date,amount,status\n")
    for x in rows:
        f.write(",".join(f'"{v}"' if "," in v else v for v in x) + "\n")
EOF
