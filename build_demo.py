"""Build the demo page from forecast.csv.

    python build_demo.py

Writes index.html with the 2024 test year inlined, so the page works offline and
on GitHub Pages with no server and no fetch. Nothing is recomputed here: the
numbers are exactly what train.py wrote.
"""

import json
from pathlib import Path

import pandas as pd

frame = pd.read_csv("forecast.csv", parse_dates=["time"])
frame = frame.sort_values("time").reset_index(drop=True)

payload = {
    "start": frame.time.iloc[0].strftime("%Y-%m-%d %H:00"),
    "actual": [None if pd.isna(v) else round(float(v), 1) for v in frame.actual_24h_ahead],
    "persistence": [None if pd.isna(v) else round(float(v), 1) for v in frame.persistence],
    "ridge": [None if pd.isna(v) else round(float(v), 1) for v in frame.ridge],
    "gru": [None if pd.isna(v) else round(float(v), 1) for v in frame.gru],
}

template = Path("demo_template.html").read_text()
Path("index.html").write_text(template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
print(f"wrote index.html with {len(payload['actual']):,} hours from {payload['start']}")
