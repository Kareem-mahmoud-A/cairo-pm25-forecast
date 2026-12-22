"""Download three years of hourly air-quality and weather data for Cairo.

    python prepare_data.py

Writes cairo_hourly_air.csv. The API is Open-Meteo, which needs no key and is
free for this use. Coordinates are central Cairo (30.0444 N, 31.2357 E).

The values are the CAMS model's reanalysis for that grid cell, not a single
street sensor - that matters for how the results should be read.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

LATITUDE, LONGITUDE = 30.0444, 31.2357
START, END = "2022-01-01", "2024-12-31"
AIR = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "carbon_monoxide"]
WEATHER = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
           "wind_direction_10m"]

def url(endpoint, variables):
    return endpoint + "?" + urllib.parse.urlencode({
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "hourly": ",".join(variables),
        "start_date": START, "end_date": END,
        "timezone": "Africa/Cairo",
    })


AIR_URL = url("https://air-quality-api.open-meteo.com/v1/air-quality", AIR)
WEATHER_URL = url("https://archive-api.open-meteo.com/v1/archive", WEATHER)


def main():
    # Two endpoints: pollution comes from the air-quality API, the weather
    # variables from the historical weather archive. Merged on the hour.
    frames = []
    for address in (AIR_URL, WEATHER_URL):
        print("downloading", address)
        with urllib.request.urlopen(address) as response:
            payload = json.load(response)
        part = pd.DataFrame(payload["hourly"])
        part["time"] = pd.to_datetime(part["time"])
        frames.append(part)

    frame = frames[0].merge(frames[1], on="time", how="inner")
    frame = frame.sort_values("time").reset_index(drop=True)
    frame.to_csv("cairo_hourly_air.csv", index=False)
    print(f"wrote cairo_hourly_air.csv: {len(frame):,} hours, "
          f"{frame.time.min()} to {frame.time.max()}")
    print(frame.head(3).to_string())


if __name__ == "__main__":
    main()
