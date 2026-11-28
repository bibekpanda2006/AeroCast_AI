
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# AEROCAST AI - FEATURE ENGINEERING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "cleaned_air_quality.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "feature_dataset.csv"

print("\n======================================")
print("     AEROCAST AI FEATURE ENGINEERING")
print("======================================")

# Load cleaned dataset
df = pd.read_csv(INPUT_FILE, parse_dates=["timestamp"])

df = df.sort_values(
    ["station", "timestamp"]
).reset_index(drop=True)

# Weather features measured at the current hour
weather_features = [
    "AT", "BP", "SR", "RH", "WS", "WD"
]

# Pollution history
lag_hours = [1, 3, 6, 12, 24]

station_frames = []

for station, group in df.groupby("station"):

    group = group.sort_values("timestamp").copy()
    group = group.reset_index(drop=True)

    print(f"\nCreating features: {station}")

    # Target: PM2.5 one hour into the future
    group["target_next_hour"] = group["PM2.5"].shift(-1)

    next_timestamp = group["timestamp"].shift(-1)

    # Ensure target is exactly one hour ahead
    valid_target = (
        next_timestamp - group["timestamp"]
        == pd.Timedelta(hours=1)
    )

    # Historical PM2.5 lag features
    for lag in lag_hours:

        group[f"PM25_lag_{lag}h"] = (
            group["PM2.5"].shift(lag)
        )

        previous_timestamp = group["timestamp"].shift(lag)

        valid_lag = (
            group["timestamp"] - previous_timestamp
            == pd.Timedelta(hours=lag)
        )

        group.loc[~valid_lag, f"PM25_lag_{lag}h"] = np.nan

    # Cyclical time features
    group["hour_sin"] = np.sin(
        2 * np.pi * group["timestamp"].dt.hour / 24
    )

    group["hour_cos"] = np.cos(
        2 * np.pi * group["timestamp"].dt.hour / 24
    )

    group["month_sin"] = np.sin(
        2 * np.pi * group["timestamp"].dt.month / 12
    )

    group["month_cos"] = np.cos(
        2 * np.pi * group["timestamp"].dt.month / 12
    )

    # Keep only valid one-hour-ahead targets
    group = group.loc[valid_target].copy()

    station_frames.append(group)

# Combine all station features
features = pd.concat(
    station_frames,
    ignore_index=True
)

# Remove rows without complete lag history
lag_columns = [
    f"PM25_lag_{lag}h" for lag in lag_hours
]

features = features.dropna(
    subset=lag_columns + ["target_next_hour"]
).copy()

# Save feature dataset
features.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# SUMMARY
# ==========================================

print("\n======================================")
print("       FEATURE ENGINEERING DONE")
print("======================================")

print("\nDataset shape:", features.shape)

print("\nFeature columns:")
print(weather_features + lag_columns + [
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
])

print("\nRecords per station:")
print(features["station"].value_counts())

print("\nTarget statistics:")
print(features["target_next_hour"].describe())

print("\nRemaining missing values:")
print(features.isnull().sum().sum())

print("\nSaved:", OUTPUT_FILE)

print("\nAEROCAST AI FEATURE ENGINEERING COMPLETE!")
