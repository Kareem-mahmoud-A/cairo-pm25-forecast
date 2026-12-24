# Cairo's air tomorrow: can a model beat "same as today"?

Three years of hourly PM2.5 for central Cairo, 2022-2024. The question is the one
an air-quality dashboard actually asks: **what will PM2.5 be 24 hours from now, and
is a model worth the trouble compared with just repeating today's reading?**

![The forecast page: three forecasts against what actually happened, with the error recomputed for the chosen window.](screenshot.png)

*The forecast page, recomputing the error for whatever fortnight you pick.*

**Live demo:** <https://kareem-mahmoud-a.github.io/cairo-pm25-forecast/> - every hour of
2024, with a month strip and a slider to inspect any fortnight, series toggles, the
error recomputed for the window, the seasonal skill breakdown and the distribution of
the whole year.

Short answer: barely. The best model beats persistence by **3.3%** on mean absolute
error, and it loses in two of the four seasons. The interesting part is where.

## The data

26,304 hours of hourly data for central Cairo (30.0444 N, 31.2357 E), downloaded
from Open-Meteo with `prepare_data.py`:

- pollution: PM2.5, PM10, NO2, ozone, CO
- weather: temperature, relative humidity, wind speed and direction

Both come from the CAMS reanalysis for that grid cell, not a street-level sensor.
That matters: these are modelled city-average values, smoother than what a single
monitor sees, which makes the forecast task easier than reality. Say it before
someone else does.

## The split

Train on 2022 and 2023 (17,472 hours). Test on the whole of 2024 (8,760 hours) -
a full year the model never sees, including a summer and an autumn it cannot have
memorised. No shuffling: a random split would let the model train on hours that
come after the ones it is scored on.

## Baselines first

Any of these needs no model, and all three are hard to beat:

| Forecast | MAE (µg/m³) | RMSE | R² |
| --- | --- | --- | --- |
| Persistence (tomorrow = today's reading) | 6.59 | 10.21 | 0.20 |
| Average of the last 24 hours | 7.75 | 11.34 | 0.02 |
| Climatology by hour of day | 9.13 | 11.55 | -0.02 |

## The models

| Model | MAE | RMSE | R² | Better than persistence (MAE) |
| --- | --- | --- | --- | --- |
| Ridge regression on 25 lag and weather features | 6.62 | **9.13** | **0.36** | -0.4% |
| GRU, 48 hours of history, predicting the change | **6.38** | 9.36 | 0.33 | **+3.3%** |

Two honest readings of the same table:

- **The GRU wins on MAE**, the metric that answers "how wrong is a typical forecast",
  by 3.3%. That is a real gain and a small one.
- **Ridge wins on RMSE and R².** It never has the huge miss the GRU occasionally has;
  it just misses the typical hour a little more often. If the use is a public warning,
  RMSE and the tail matter more than the average, and ridge is the better choice.
- Neither is impressive against persistence. That is the finding, not a failure of
  the experiment: 24 hours ahead, Cairo's PM2.5 is dominated by the day-to-day level,
  and the day-to-day level changes slowly.

## Where it helps and where it hurts

Skill against persistence by season (ridge, the model with the seasonal breakdown):

| Season | Model MAE | Persistence MAE | Skill |
| --- | --- | --- | --- |
| Winter | 9.50 | 10.83 | **+12.3%** |
| Spring | 7.20 | 7.25 | +0.7% |
| Summer | 4.06 | 3.79 | -7.2% |
| Autumn | 5.77 | 4.57 | **-26.1%** |

Winter is where the model earns its place: the dust and inversion episodes are
persistent enough to be predictable, and persistence alone is bad at them. Autumn is
where it should not be used at all - the model is worse than doing nothing, which is
exactly the kind of result a project should report rather than bury.

## What this does not do

- **It does not forecast a specific street.** CAMS grid values, not sensors.
- **It does not do 48 or 72 hours.** Skill against persistence shrinks fast with
  horizon; this repo measures 24 and nothing else.
- **It does not claim the GRU is "better" in general.** It is better on one metric on
  one year in one city, by 3.3%.
- **No uncertainty bands.** A single number per hour, no interval, so it cannot be
  used for a warning threshold on its own.
- **The autumn failure is unexplained beyond the numbers.** The next step would be to
  look at dust events and the boundary layer, which this data does not include.

## Files

| File | What it is |
| --- | --- |
| `prepare_data.py` | Downloads the three years of hourly data into `cairo_hourly_air.csv` |
| `train.py` | Builds the features, trains the baselines, ridge and the GRU, writes every number here |
| `metrics.json` | All the numbers, including the seasonal breakdown |
| `forecast.csv` | Every test hour of 2024: actual, persistence, ridge, GRU |
| `ridge.joblib`, `gru.pt` | The two saved models |
| `build_demo.py`, `demo_template.html`, `index.html` | The demo page and the script that fills it in |
| `forecast-window.png`, `scatter.png`, `skill-by-season.png` | The charts |

## Run it

```
pip install -r requirements.txt
python prepare_data.py    # only needed if you want to re-download the data
python train.py           # about 25 seconds on a CPU
```

## What the code does, line by line

1. `load()` reads the CSV and sorts it by time.
2. `build_features()` adds the PM2.5 lags (0, 1, 2, 3, 6, 12, 24, 48 hours), the
   6- and 24-hour rolling means and spread, the 24-hour mean wind, wind direction as
   a sine and cosine, and the calendar fields. The answer is `pm2_5.shift(-24)`.
3. `split()` cuts at the end of 2023 - no shuffling, ever.
4. `score()` computes MAE, RMSE and R²; `seasonal_skill()` repeats it per season.
5. `make_sequences()` turns the table into 48-hour windows for the GRU.
6. `train_gru()` standardises the channels, trains the GRU to predict the *change*
   from the current value rather than the level, then adds the current value back.
   Predicting the change is what lets a small network beat persistence at all.
