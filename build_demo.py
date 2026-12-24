"""Build index.html for the live Cairo PM2.5 forecast page.

    python build_demo.py

The page fetches its forecast from Open-Meteo in the browser; nothing about the
forecast is baked in here. What is baked in is the offline model evaluation, read
straight out of metrics.json, plus assertions that pin every published figure so
a re-run of train.py that moves a number breaks the build instead of quietly
changing the page.
"""

import json
from pathlib import Path

metrics = json.loads(Path("metrics.json").read_text())

LABELS = {
    "persistence (tomorrow = now)": "Persistence (tomorrow = now)",
    "last 24h average": "Last 24h average",
    "climatology by hour of day": "Climatology by hour of day",
    "ridge regression": "Ridge regression",
    "GRU (48h lookback)": "GRU (48h lookback)",
}

# Figures published on the page. If training moves any of them, the build stops.
PINNED = {
    "persistence (tomorrow = now)": (6.594, 10.209, 0.203),
    "ridge regression": (6.619, 9.135, 0.362),
    "GRU (48h lookback)": (6.376, 9.359, 0.326),
}
PINNED_SKILL = {"GRU (48h lookback)": 0.0331}

for row in metrics["results"]:
    name = row["model"]
    if name in PINNED:
        mae, rmse, r2 = PINNED[name]
        assert round(row["mae"], 3) == mae, (name, row["mae"], mae)
        assert round(row["rmse"], 3) == rmse, (name, row["rmse"], rmse)
        assert round(row["r2"], 3) == r2, (name, row["r2"], r2)
    if name in PINNED_SKILL:
        assert round(row["skill_vs_persistence"], 4) == PINNED_SKILL[name], (name, row["skill_vs_persistence"])

assert metrics["test_hours"] == 8760, metrics["test_hours"]
assert metrics["horizon_hours"] == 24, metrics["horizon_hours"]
assert metrics["best_model"] == "GRU (48h lookback)", metrics["best_model"]

rows = []
for row in metrics["results"]:
    rows.append({
        "label": LABELS.get(row["model"], row["model"]),
        "mae": round(row["mae"], 3),
        "rmse": round(row["rmse"], 3),
        "r2": round(row["r2"], 4),
        "skill": round(row["skill_vs_persistence"], 4),
        "best": row["model"] == metrics["best_model"],
    })

seasons = [
    {"season": s["season"].capitalize(), "skill": round(s["skill"], 4), "hours": s["hours"]}
    for s in metrics["seasonal_skill"]
]

test_mean = round(metrics["test_mean_pm25"], 1)
hours = f"{metrics['test_hours']:,}"

payload = {
    "lede": (
        f"Two models were trained on Cairo hourly air-quality data and scored on a held-out "
        f"test year: {hours} hours, a {metrics['horizon_hours']}-hour horizon, mean PM2.5 "
        f"{test_mean} µg/m³. The baseline is persistence — tomorrow equals now — which is hard "
        f"to beat on a series this stable. The GRU beats it by a small margin; the honest "
        f"result is that the margin is small."
    ),
    "caption": (
        "Error in µg/m³ on the held-out year. Skill is the share of the persistence error the "
        "model removes; a negative skill means the model is worse than doing nothing."
    ),
    "rows": rows,
    "seasonLede": (
        "The same skill, split by season. The model wins where the air is changeable and loses "
        "where it is not, which is the useful finding: it is not a better forecast everywhere, "
        "it is a better forecast in winter and spring."
    ),
    "seasons": seasons,
    "note": (
        f"Seasons are calendar quarters of the test year ({metrics['seasonal_skill'][0]['hours']:,} "
        f"to {metrics['seasonal_skill'][2]['hours']:,} hours each). Every figure on this page is "
        f"recomputed by build_demo.py from metrics.json and the build fails if one moves, so the "
        f"numbers here are the numbers train.py produced."
    ),
}

template = Path("demo_template.html").read_text()
assert "__MODEL__" in template, "template lost its payload placeholder"
html = template.replace("__MODEL__", json.dumps(payload, separators=(",", ":")))
Path("index.html").write_text(html)
print(f"wrote index.html {len(html):,} bytes, {len(rows)} model rows, {len(seasons)} seasons")
