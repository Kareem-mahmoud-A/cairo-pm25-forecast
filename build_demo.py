"""Build the forecast page from forecast.csv and metrics.json.

    python build_demo.py

Writes index.html with the 2024 test year inlined, so the page works offline and
on GitHub Pages with no server and no fetch. Nothing is recomputed here: the
series are exactly what train.py wrote, and the full-year and seasonal figures
are read straight out of metrics.json.
"""

import json
from pathlib import Path

import pandas as pd

frame = pd.read_csv("forecast.csv", parse_dates=["time"])
frame = frame.sort_values("time").reset_index(drop=True)
metrics = json.loads(Path("metrics.json").read_text())


def clean(column):
    return [None if pd.isna(v) else round(float(v), 1) for v in frame[column]]


actual = frame.actual_24h_ahead
daily = actual.groupby(frame.time.dt.date).mean()
month_start = {}
for month in range(1, 13):
    idx = frame.index[frame.time.dt.month == month]
    if len(idx):
        month_start[month - 1] = int(idx[0])

labels = {
    "persistence (tomorrow = now)": "Persistence",
    "last 24h average": "Last 24h average",
    "climatology by hour of day": "Climatology by hour",
    "ridge regression": "Ridge",
    "GRU (48h lookback)": "GRU",
}

payload = {
    "start": frame.time.iloc[0].strftime("%Y-%m-%d %H:00"),
    "series": {
        "actual": clean("actual_24h_ahead"),
        "persistence": clean("persistence"),
        "ridge": clean("ridge"),
        "gru": clean("gru"),
    },
    "facts": {
        "mean": round(float(actual.mean()), 1),
        "median": round(float(actual.median()), 1),
        "p95": round(float(actual.quantile(0.95)), 1),
        "max": round(float(actual.max()), 1),
        "max_index": int(actual.idxmax()),
        "days_over": int((daily > 15).sum()),
        "days_total": int(len(daily)),
        "monthly": [round(float(actual[frame.time.dt.month == m].mean()), 1) for m in range(1, 13)],
        "month_start": month_start,
    },
    "meta": {
        "best_model": metrics["best_model"],
        "best_skill": next(r["skill_vs_persistence"] for r in metrics["results"] if r["model"].startswith("GRU")),
        "seasonal": metrics["seasonal_skill"],
        "full_year": [
            {
                "label": labels.get(r["model"], r["model"]),
                "mae": round(r["mae"], 3),
                "rmse": round(r["rmse"], 3),
                "r2": round(r["r2"], 3),
                "skill": round(r["skill_vs_persistence"], 4),
            }
            for r in metrics["results"]
        ],
    },
}

template = Path("demo_template.html").read_text()
html = template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
Path("index.html").write_text(html)
print(f"wrote index.html {len(html):,} bytes, {len(payload['series']['actual']):,} hours from {payload['start']}")
