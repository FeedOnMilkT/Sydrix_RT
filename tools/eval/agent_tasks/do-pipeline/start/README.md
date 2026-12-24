# sensors

`make report` reads `raw/*.csv` and writes `out/report.txt`, one line per sensor by name:

    <sensor> <mean of its readings, one decimal> <number of readings>

Rules:

- Lines without a usable number (`n/a`, empty) are skipped, not counted as 0.
- Sensors listed under `ignore` in `config.json` do not appear.
- `build/` and `out/` are not checked in. Every step creates the folders that it needs.
- The settings are `input_dir`, `ignore` and `decimals`.
