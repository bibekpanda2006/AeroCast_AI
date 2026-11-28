
import pandas as pd
import numpy as np

DATA_PATH = "data/processed/feature_dataset.csv"

print("\n==========================================")
print(" AEROCAST AI - VALIDATION REGIME ANALYSIS")
print("==========================================")

df = pd.read_csv(DATA_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Target timestamp is one hour after the feature timestamp
df["target_time"] = df["timestamp"] + pd.Timedelta(hours=1)

# Use only the validation period
validation = df[
    (df["target_time"] >= "2018-08-01") &
    (df["target_time"] < "2018-10-01")
].copy()

# Current observed PM2.5 at forecast issue time
validation["current_pm25"] = validation["PM25_lag_1h"]

# Define regimes using current PM2.5, not future target
bins = [-np.inf, 30, 60, 90, 120, 250, 500, np.inf]

labels = [
    "Below 30",
    "30-60",
    "60-90",
    "90-120",
    "120-250",
    "250-500",
    "Above 500"
]

validation["current_regime"] = pd.cut(
    validation["current_pm25"],
    bins=bins,
    labels=labels,
    right=False
)

print("\nVALIDATION PERIOD")
print("------------------------------------------")
print("Records:", len(validation))
print("Start:", validation["target_time"].min())
print("End:", validation["target_time"].max())

print("\nCURRENT PM2.5 REGIME DISTRIBUTION")
print("------------------------------------------")

current_summary = validation.groupby(
    "current_regime", observed=False
).agg(
    records=("current_pm25", "count"),
    mean_current=("current_pm25", "mean"),
    max_current=("current_pm25", "max")
)

current_summary["percentage"] = (
    current_summary["records"] / len(validation) * 100
)

print(current_summary.round(2).to_string())

# Also inspect the next-hour target distribution
validation["target_regime"] = pd.cut(
    validation["target_next_hour"],
    bins=bins,
    labels=labels,
    right=False
)

print("\nNEXT-HOUR TARGET PM2.5 DISTRIBUTION")
print("------------------------------------------")

target_summary = validation.groupby(
    "target_regime", observed=False
).agg(
    records=("target_next_hour", "count"),
    mean_target=("target_next_hour", "mean"),
    max_target=("target_next_hour", "max")
)

target_summary["percentage"] = (
    target_summary["records"] / len(validation) * 100
)

print(target_summary.round(2).to_string())

# Check whether each current regime has enough samples
print("\nREGIME SAMPLE SIZE CHECK")
print("------------------------------------------")

for regime, row in current_summary.iterrows():
    count = int(row["records"])

    if count < 100:
        status = "TOO FEW - avoid separate calibration"
    elif count < 300:
        status = "LIMITED - use cautiously"
    else:
        status = "SUFFICIENT for initial experiment"

    print(f"{regime}: {count} records | {status}")

print("\n==========================================")
print(" VALIDATION REGIME INSPECTION COMPLETE")
print("==========================================")
