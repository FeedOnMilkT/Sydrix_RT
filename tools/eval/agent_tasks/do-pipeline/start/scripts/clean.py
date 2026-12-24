"""raw/*.csv -> build/clean.json: the readings by sensor."""

import csv
import json
from pathlib import Path

config = json.loads(Path("config.json").read_text())
readings = {}
for path in sorted(Path(config["input_dir"]).glob("*.csv")):
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            readings.setdefault(row["sensor"], []).append(float(row["value"]))
Path("build").mkdir(exist_ok=True)
Path("build/clean.json").write_text(json.dumps(readings))
