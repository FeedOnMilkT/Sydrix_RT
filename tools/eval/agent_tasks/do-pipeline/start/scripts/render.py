"""build/clean.json -> out/report.txt"""

import json
from pathlib import Path

config = json.loads(Path("config.json").read_text())
readings = json.loads(Path("build/clean.json").read_text())
lines = []
for sensor in sorted(readings):
    if sensor in config["ignored"]:
        continue
    values = readings[sensor]
    lines.append(f"{sensor} {sum(values) / len(values):.{config['decimals']}f} {len(values)}")
Path("out/report.txt").write_text("\n".join(lines) + "\n")
