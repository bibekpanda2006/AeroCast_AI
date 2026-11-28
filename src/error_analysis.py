
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# AEROCAST AI - PREDICTION ERROR ANALYSIS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "reports" / "station_wise_predictions.csv"
)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n==========================================")
print(" AEROCAST AI - ERROR ANALYSIS")
print("==========================================")


# ==========================================
# 1. LOAD PREDICTIONS
# ==========================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

required = [
    "station",
    "target_next_hour",
    "Predicted_PM2.5",
    "Baseline_Prediction"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

df = df.dropna(subset=required).copy()

df["Actual"] = df["target_next_hour"]

df["Error"] = df["Actual"] - df["Predicted_PM2.5"]

df["Absolute_Error"] = df["Error"].abs()

df["Percentage_Error"] = (
    df["Absolute_Error"] /
    df["Actual"].replace(0, np.nan)
) * 100

df["PM25_Range"] = pd.cut(
    df["Actual"],
    bins=[-np.inf, 30, 60, 90, 120, 250, np.inf],
    labels=[
        "Below 30",
        "30-60",
        "60-90",
        "90-120",
        "120-250",
        "Above 250"
    ]
)

print("\nTotal evaluated records:", len(df))


# ==========================================
# 2. OVERALL ERROR STATISTICS
# ==========================================

print("\n------------------------------------------")
print("OVERALL ERROR STATISTICS")
print("------------------------------------------")

print("Mean error:", round(df["Error"].mean(), 4))

print(
    "Mean absolute error:",
    round(df["Absolute_Error"].mean(), 4)
)

print(
    "RMSE:",
    round(
        np.sqrt((df["Error"] ** 2).mean()),
        4
    )
)

print(
    "Median absolute error:",
    round(df["Absolute_Error"].median(), 4)
)

print(
    "90th percentile absolute error:",
    round(df["Absolute_Error"].quantile(0.90), 4)
)

print(
    "95th percentile absolute error:",
    round(df["Absolute_Error"].quantile(0.95), 4)
)


# ==========================================
# 3. LARGE ERROR FREQUENCY
# ==========================================

print("\n------------------------------------------")
print("LARGE ERROR FREQUENCY")
print("------------------------------------------")

for threshold in [10, 20, 30, 50]:

    count = (
        df["Absolute_Error"] > threshold
    ).sum()

    percentage = count / len(df) * 100

    print(
        f"Error > {threshold}: "
        f"{count} records ({percentage:.2f}%)"
    )


# ==========================================
# 4. OVER / UNDER PREDICTION
# ==========================================

print("\n------------------------------------------")
print("OVER / UNDER PREDICTION")
print("------------------------------------------")

under = (df["Error"] > 0).sum()
over = (df["Error"] < 0).sum()
exact = (df["Error"] == 0).sum()

print("Underpredictions:", under)
print("Overpredictions:", over)
print("Exact predictions:", exact)

print(
    "Mean signed error:",
    round(df["Error"].mean(), 4)
)


# ==========================================
# 5. PERFORMANCE BY POLLUTION RANGE
# ==========================================

print("\n------------------------------------------")
print("ERROR BY PM2.5 CONCENTRATION RANGE")
print("------------------------------------------")

range_results = []

for category, group in df.groupby(
    "PM25_Range",
    observed=False
):

    if len(group) == 0:
        continue

    range_results.append({
        "PM2.5 Range": str(category),
        "Records": len(group),
        "MAE": round(
            mean_absolute_error(
                group["Actual"],
                group["Predicted_PM2.5"]
            ), 4
        ),
        "RMSE": round(
            np.sqrt(
                mean_squared_error(
                    group["Actual"],
                    group["Predicted_PM2.5"]
                )
            ), 4
        ),
        "Mean Error": round(
            group["Error"].mean(), 4
        )
    })

range_df = pd.DataFrame(range_results)

print(range_df.to_string(index=False))


# ==========================================
# 6. ERROR BY STATION
# ==========================================

print("\n------------------------------------------")
print("ERROR BY STATION")
print("------------------------------------------")

station_results = []

for station, group in df.groupby("station"):

    station_results.append({
        "Station": station,
        "Records": len(group),
        "MAE": round(
            group["Absolute_Error"].mean(), 4
        ),
        "Mean Error": round(
            group["Error"].mean(), 4
        ),
        "90th Percentile Error": round(
            group["Absolute_Error"].quantile(0.90), 4
        ),
        "Errors > 30": int(
            (group["Absolute_Error"] > 30).sum()
        )
    })

station_df = pd.DataFrame(station_results)

print(station_df.to_string(index=False))


# ==========================================
# 7. SAVE REPORTS
# ==========================================

range_path = REPORT_DIR / "error_by_pm25_range.csv"

station_path = REPORT_DIR / "error_by_station.csv"

detailed_path = REPORT_DIR / "detailed_error_analysis.csv"

range_df.to_csv(range_path, index=False)

station_df.to_csv(station_path, index=False)

df.to_csv(detailed_path, index=False)

print("\n==========================================")
print("       ERROR ANALYSIS COMPLETE")
print("==========================================")

print("Saved:", range_path)
print("Saved:", station_path)
print("Saved:", detailed_path)

