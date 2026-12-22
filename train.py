"""Next-day PM2.5 forecast for Cairo: can a model beat "tomorrow looks like today"?

    python train.py

Data: three years of hourly PM2.5 and weather for central Cairo (Open-Meteo,
CAMS reanalysis), 2022-01-01 to 2024-12-31, 26,304 hours.

The target is PM2.5 24 hours ahead. Everything is judged on 2024, a whole year
the model never sees, against three forecasts that need no model at all.

Writes metrics.json, forecast.csv, the two saved models and three charts.
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HORIZON = 24          # hours ahead
LOOKBACK = 48         # hours of history the GRU reads
TRAIN_END = "2023-12-31 23:00"
TEST_START = "2024-01-01 00:00"

CHANNELS = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "temperature_2m",
            "relative_humidity_2m", "wind_speed_10m"]

SEASONS = {12: "winter", 1: "winter", 2: "winter",
           3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer",
           9: "autumn", 10: "autumn", 11: "autumn"}


def load():
    df = pd.read_csv("cairo_hourly_air.csv", parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def build_features(df):
    """Everything known at time t, plus the answer at t+24."""
    out = df.copy()
    for lag in [0, 1, 2, 3, 6, 12, 24, 48]:
        out[f"pm25_lag{lag}"] = out["pm2_5"].shift(lag)
    out["pm25_mean6"] = out["pm2_5"].rolling(6).mean()
    out["pm25_mean24"] = out["pm2_5"].rolling(24).mean()
    out["pm25_std24"] = out["pm2_5"].rolling(24).std()
    out["wind_mean24"] = out["wind_speed_10m"].rolling(24).mean()
    out["wind_sin"] = np.sin(np.radians(out["wind_direction_10m"]))
    out["wind_cos"] = np.cos(np.radians(out["wind_direction_10m"]))
    out["hour"] = out["time"].dt.hour
    out["dow"] = out["time"].dt.dayofweek
    out["month"] = out["time"].dt.month

    # The answer: PM2.5 one day later.
    out["target"] = out["pm2_5"].shift(-HORIZON)
    return out


FEATURES = ["pm25_lag0", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag6",
            "pm25_lag12", "pm25_lag24", "pm25_lag48", "pm25_mean6",
            "pm25_mean24", "pm25_std24", "wind_mean24", "wind_sin", "wind_cos",
            "pm10", "nitrogen_dioxide", "ozone", "carbon_monoxide",
            "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
            "hour", "dow", "month"]


def split(frame):
    train = frame[frame.time <= TRAIN_END].dropna(subset=FEATURES + ["target"])
    test = frame[frame.time >= TEST_START].dropna(subset=FEATURES + ["target"])
    return train, test


def score(name, actual, predicted):
    return {
        "model": name,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def seasonal_skill(actual, predicted, persistence, months):
    """Where in the year does the model help, and where does it not?"""
    frame = pd.DataFrame({"actual": actual.values, "model": predicted,
                          "persistence": persistence, "month": months.values})
    frame["season"] = frame.month.map(SEASONS)
    rows = []
    for season, group in frame.groupby("season"):
        model_mae = mean_absolute_error(group.actual, group.model)
        base_mae = mean_absolute_error(group.actual, group.persistence)
        rows.append({"season": season, "hours": len(group),
                     "model_mae": float(model_mae),
                     "persistence_mae": float(base_mae),
                     "skill": float(1 - model_mae / base_mae)})
    order = {"winter": 0, "spring": 1, "summer": 2, "autumn": 3}
    return sorted(rows, key=lambda r: order[r["season"]])


def make_sequences(frame, channels):
    """Turn the hourly table into (48 hours of history -> the value 24h later)."""
    values = frame[channels].to_numpy(dtype=np.float32)
    target = frame["target"].to_numpy(dtype=np.float32)
    times = frame["time"].to_numpy()
    xs, ys, ts = [], [], []
    for end in range(LOOKBACK, len(frame) - HORIZON):
        xs.append(values[end - LOOKBACK:end])
        ys.append(target[end])
        ts.append(times[end])
    return np.stack(xs), np.array(ys), np.array(ts)


class GRUForecaster(torch.nn.Module):
    def __init__(self, n_channels, hidden=32):
        super().__init__()
        self.gru = torch.nn.GRU(n_channels, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_gru(frame_train, frame_test, channels, epochs=25, seed=0):
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(frame_train[channels])
    train = frame_train.copy()
    test = frame_test.copy()
    train[channels] = scaler.transform(train[channels])
    test[channels] = scaler.transform(test[channels])

    x_tr, y_tr, _ = make_sequences(train, channels)
    x_te, y_te, t_te = make_sequences(test, channels)

    # The network predicts the CHANGE from today's value, not the level.
    # Persistence is a strong forecast here, so learning the correction on top
    # of it is a fairer fight than asking the network to relearn the level.
    base_tr = train["pm25_lag0"].to_numpy(dtype=np.float32)[LOOKBACK:len(train) - HORIZON]
    base_te = test["pm25_lag0"].to_numpy(dtype=np.float32)[LOOKBACK:len(test) - HORIZON]
    y_tr = y_tr - base_tr

    model = GRUForecaster(len(channels))
    optimiser = torch.optim.Adam(model.parameters(), lr=5e-4)
    loss_fn = torch.nn.MSELoss()
    x_tensor = torch.from_numpy(x_tr)
    y_tensor = torch.from_numpy(y_tr)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tensor))
        total = 0.0
        for start in range(0, len(perm), 256):
            idx = perm[start:start + 256]
            optimiser.zero_grad()
            loss = loss_fn(model(x_tensor[idx]), y_tensor[idx])
            loss.backward()
            optimiser.step()
            total += float(loss) * len(idx)
        print(f"  epoch {epoch + 1:2d} train MSE {total / len(x_tensor):.2f}")

    model.eval()
    with torch.no_grad():
        predicted = model(torch.from_numpy(x_te)).numpy() + base_te
    return model, scaler, predicted, y_te, t_te


def main():
    df = load()
    frame = build_features(df)
    train, test = split(frame)
    print(f"train {len(train):,} hours ({train.time.min()} to {train.time.max()}), "
          f"test {len(test):,} hours ({test.time.min()} to {test.time.max()})")

    actual = test["target"]
    months = test["time"].dt.month

    # Baselines. None of these needs a model, which is the point.
    persistence = test["pm25_lag0"].to_numpy()
    flat_24h_mean = test["pm25_mean24"].to_numpy()
    climatology = train.groupby("hour")["target"].mean()
    climatology_pred = test["hour"].map(climatology).to_numpy()

    results = [
        score("persistence (tomorrow = now)", actual, persistence),
        score("last 24h average", actual, flat_24h_mean),
        score("climatology by hour of day", actual, climatology_pred),
    ]

    # Model 1: ridge regression on the lag and weather features.
    ridge = Pipeline([("scale", StandardScaler()),
                      ("model", Ridge(alpha=1.0))])
    ridge.fit(train[FEATURES], train["target"])
    ridge_pred = ridge.predict(test[FEATURES])
    results.append(score("ridge regression", actual, ridge_pred))

    # Model 2: a GRU reading the last 48 hours of eight channels.
    print("training the GRU...")
    gru, gru_scaler, gru_pred, gru_actual, gru_times = train_gru(train, test, CHANNELS)
    results.append(score("GRU (48h lookback)", gru_actual, gru_pred))

    # Skill against the forecast everyone would actually use.
    for row in results:
        row["skill_vs_persistence"] = float(1 - row["mae"] / results[0]["mae"])

    best = min(results[1:], key=lambda r: r["mae"])
    metrics = {
        "hours_total": int(len(df)),
        "train_hours": int(len(train)),
        "test_hours": int(len(test)),
        "horizon_hours": HORIZON,
        "test_mean_pm25": float(actual.mean()),
        "results": results,
        "seasonal_skill": seasonal_skill(actual, ridge_pred, persistence, months),
        "best_model": best["model"],
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    for row in results:
        print(f"{row['model']:<32} MAE {row['mae']:5.2f}  RMSE {row['rmse']:5.2f}"
              f"  R2 {row['r2']:+.2f}  skill {row['skill_vs_persistence']:+.1%}")

    forecast = pd.DataFrame({
        "time": test["time"].values,
        "actual_24h_ahead": actual.values,
        "persistence": persistence,
        "ridge": ridge_pred,
    })
    # The GRU covers every hour of the test year except the first 48.
    gru_frame = pd.DataFrame({"time": gru_times, "gru": gru_pred})
    forecast = forecast.merge(gru_frame, on="time", how="left")
    forecast.to_csv("forecast.csv", index=False)

    joblib.dump(ridge, "ridge.joblib")
    torch.save({"state_dict": gru.state_dict(),
                "scaler_mean": gru_scaler.mean_.tolist(),
                "scaler_scale": gru_scaler.scale_.tolist(),
                "channels": CHANNELS}, "gru.pt")

    # Chart 1: a fortnight of the test year.
    week = forecast.iloc[24 * 60:24 * 74]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(week.time, week.actual_24h_ahead, color="black", lw=1.4, label="what happened")
    ax.plot(week.time, week.persistence, color="grey", lw=1, ls="--", label="persistence")
    ax.plot(week.time, week.ridge, color="#0f766e", lw=1.2, label="ridge")
    ax.plot(week.time, week.gru, color="#b45309", lw=1.2, label="GRU")
    ax.set_ylabel("PM2.5, 24h ahead (ug/m3)")
    ax.set_title("Two months into 2024")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("forecast-window.png", dpi=150)

    # Chart 2: predicted against actual, one point per test hour.
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.scatter(actual, ridge_pred, s=3, alpha=0.25, color="#0f766e")
    limit = max(actual.max(), ridge_pred.max()) * 1.05
    ax.plot([0, limit], [0, limit], color="grey", lw=1)
    ax.set_xlabel("actual PM2.5")
    ax.set_ylabel("predicted PM2.5")
    ax.set_title("Ridge, 2024")
    fig.tight_layout()
    fig.savefig("scatter.png", dpi=150)

    # Chart 3: skill by season.
    seasons = metrics["seasonal_skill"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar([s["season"] for s in seasons], [s["skill"] * 100 for s in seasons],
           color="#0f766e")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("% better than persistence")
    ax.set_title("Where the model earns its keep")
    fig.tight_layout()
    fig.savefig("skill-by-season.png", dpi=150)

    print("wrote metrics.json, forecast.csv, ridge.joblib, gru.pt and three charts")


if __name__ == "__main__":
    main()
