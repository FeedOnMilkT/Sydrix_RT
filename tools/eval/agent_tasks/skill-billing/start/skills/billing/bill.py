import argparse
import csv
from pathlib import Path

PRICES = {"basic": 20, "vip": 50}

parser = argparse.ArgumentParser()
parser.add_argument("--client", required=True)
parser.add_argument("--month", required=True)
parser.add_argument("--discount", type=int, default=0)
args = parser.parse_args()
with open("clients.csv", encoding="utf-8") as f:
    client = next(row for row in csv.DictReader(f) if row["id"] == args.client)
amount = PRICES[client["plan"]] * (100 - args.discount) / 100
folder = Path("bills", args.month)
folder.mkdir(parents=True, exist_ok=True)
(folder / f"{args.client}.txt").write_text(f"{client['name']}: {amount:.2f}\n", encoding="utf-8")
print(f"{args.client}: {amount:.2f}")
