# Cairo air — a live PM2.5 forecast, and an honest score for a model of our own

A single static page that shows Cairo's PM2.5 forecast as the CAMS model has it, and — kept
strictly separate — how a model trained in this repository scored on a held-out year of real
measurements.

Live page: https://kareem-mahmoud-a.github.io/cairo-pm25-forecast/

## What the page does

- **Current conditions.** On load it calls the [Open-Meteo air-quality API](https://open-meteo.com/en/docs/air-quality-api)
  from the browser for Cairo (30.044 N, 31.236 E) and shows the CAMS value for the current hour
  plus PM10, dust, NO₂ and ozone. No API key, no server of ours, nothing proxied.
- **The next seven days.** Hourly PM2.5 with the WHO 24-hour guideline (15 µg/m³) drawn across it.
  The forecast does not always reach seven days: the service's coverage decides where the chart
  stops, the covered region is shaded and labelled, and days past the edge are shown as
  "outside the forecast" instead of being filled in.
- **Our model, scored offline.** A GRU and a ridge regression, trained on 2024 hourly data and
  scored on a held-out test year. This layer never appears on the forecast chart.

The three layers are separate on purpose. One is a forecast service, one is its own future
values, and one is an evaluation of a model that is not running anywhere.

## The model results

Held-out test year, 8,760 hours, 24-hour horizon, mean PM2.5 23.7 µg/m³:

| Model | MAE | RMSE | R² | Skill vs persistence |
| --- | --- | --- | --- | --- |
| Persistence (tomorrow = now) | 6.59 | 10.21 | 0.203 | — |
| Last 24h average | 7.75 | 11.34 | 0.016 | −17.5% |
| Climatology by hour of day | 9.13 | 11.55 | −0.020 | −38.4% |
| Ridge regression | 6.62 | 9.13 | 0.362 | −0.4% |
| **GRU (48h lookback)** | **6.38** | 9.36 | 0.326 | **+3.3%** |

The honest weakness: 3.3% is a small margin, and by season the GRU beats persistence only in
winter (+12.3%) and spring (+0.7%); it loses in summer (−7.2%) and autumn (−26.1%). The page says
so in plain words rather than burying it.

## Files

| File | What it is |
| --- | --- |
| `index.html` | The built page. Static, no dependencies, no key. |
| `demo_template.html` | Source template with a `__MODEL__` placeholder. |
| `build_demo.py` | Inlines the model payload and **asserts every published figure**; the build fails if a number moves. |
| `metrics.json` | Output of `train.py`: full-year and seasonal results. |
| `forecast.csv` | 2024 hourly series: actual 24h-ahead values and each model's forecast. |
| `cairo_hourly_air.csv` | The raw hourly air-quality data for Cairo. |
| `prepare_data.py`, `train.py` | Data preparation and training. `train.py` writes `metrics.json`. |
| `ridge.joblib`, `gru.pt` | Trained model weights. |
| `forecast-window.png`, `scatter.png`, `skill-by-season.png` | Figures produced by the training run. |

## Rebuilding

```bash
pip install -r requirements.txt
python prepare_data.py     # rebuilds cairo_hourly_air.csv from source
python train.py            # retrains, writes metrics.json and the figures
python build_demo.py       # writes index.html, asserting every published number
```

`build_demo.py` fails loudly if `metrics.json` disagrees with the figures pinned in the script,
so a retrain cannot silently change what the page claims.

## Where the data comes from

- Forecast and current values: Open-Meteo air-quality API, which serves the Copernicus
  Atmosphere Monitoring Service (CAMS) global forecast. Grid values for the cell containing
  Cairo, **not** ground-station measurements; the nearest monitor can read differently, and does
  on dust days. Open-Meteo data is CC BY 4.0.
- Training data: hourly PM2.5 for Cairo, 2024, from the same public source, cached in
  `cairo_hourly_air.csv` so the evaluation is reproducible offline.

## Limits, stated on the page too

- A CAMS cell is roughly 40 km across. Dust, traffic and street canyons vary inside it.
- CAMS is strongest for regional dust and weakest for local sources.
- The model score is a 2024 result. It says how the model did on that year, not how it would do
  today, and the model is not serving predictions.
- If the fetch fails the page shows the last successful reading with its timestamp, or nothing at
  all. It never invents a value.
