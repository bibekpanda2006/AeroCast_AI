
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# AEROCAST AI - TEMPORAL DRIFT ANALYSIS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_dataset.csv"
)

PREDICTION_PATH = (
    BASE_DIR / "reports"
    / "station_wise_predictions.csv"
)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_hour"


print("\n==========================================")
print(" AEROCAST AI - TEMPORAL DRIFT ANALYSIS")
print("==========================================")


# ==========================================
# 1. LOAD DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

if not PREDICTION_PATH.exists():
    raise FileNotFoundError(PREDICTION_PATH)

df = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PREDICTION_PATH)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

pred["timestamp"] = pd.to_datetime(
    pred["timestamp"], errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET], errors="coerce"
)

pred["target_next_hour"] = pd.to_numeric(
    pred["target_next_hour"], errors="coerce"
)

pred["Predicted_PM2.5"] = pd.to_numeric(
    pred["Predicted_PM2.5"], errors="coerce"
)

df = df.dropna(
    subset=["timestamp", TARGET, "station"]
).copy()

pred = pred.dropna(
    subset=[
        "timestamp",
        "target_next_hour",
        "Predicted_PM2.5"
    ]
).copy()


# ==========================================
# 2. RECREATE CHRONOLOGICAL SPLIT
# ==========================================

unique_times = np.sort(df["timestamp"].unique())

split_index = int(len(unique_times) * 0.80)

split_index = min(
    max(split_index, 1),
    len(unique_times) - 1
)

cutoff = pd.Timestamp(unique_times[split_index])

train_df = df[df["timestamp"] < cutoff].copy()
test_df = df[df["timestamp"] >= cutoff].copy()

print("\nTraining cutoff:", cutoff)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))


# ==========================================
# 3. CREATE TARGET MONTH
# ==========================================

# The target represents the next hour.
# Add one hour before assigning the target month.

train_df["target_time"] = (
    train_df["timestamp"] + pd.Timedelta(hours=1)
)

test_df["target_time"] = (
    test_df["timestamp"] + pd.Timedelta(hours=1)
)

pred["target_time"] = (
    pred["timestamp"] + pd.Timedelta(hours=1)
)

for part in [train_df, test_df, pred]:

    part["month"] = (
        part["target_time"].dt.to_period("M").astype(str)
    )


# ==========================================
# 4. MONTHLY TRAINING DISTRIBUTION
# ==========================================

train_monthly = (
    train_df.groupby("month")
    .agg(
        Training_Records=(TARGET, "count"),
        Training_Mean=(TARGET, "mean"),
        Training_Median=(TARGET, "median"),
        Training_Std=(TARGET, "std"),
        Training_Above_90=(
            TARGET,
            lambda x: (x > 90).sum()
        )
    )
    .reset_index()
)

train_monthly["Training_Above_90_Percent"] = (
    train_monthly["Training_Above_90"]
    / train_monthly["Training_Records"] * 100
)


# ==========================================
# 5. MONTHLY TESTING DISTRIBUTION
# ==========================================

test_monthly = (
    test_df.groupby("month")
    .agg(
        Testing_Records=(TARGET, "count"),
        Testing_Mean=(TARGET, "mean"),
        Testing_Median=(TARGET, "median"),
        Testing_Std=(TARGET, "std"),
        Testing_Above_90=(
            TARGET,
            lambda x: (x > 90).sum()
        )
    )
    .reset_index()
)

test_monthly["Testing_Above_90_Percent"] = (
    test_monthly["Testing_Above_90"]
    / test_monthly["Testing_Records"] * 100
)


# ==========================================
# 6. MONTHLY FORECASTING PERFORMANCE
# ==========================================

pred["Absolute_Error"] = (
    pred["target_next_hour"]
    - pred["Predicted_PM2.5"]
).abs()

pred["Squared_Error"] = (
    pred["target_next_hour"]
    - pred["Predicted_PM2.5"]
) ** 2

monthly_errors = []

for month, group in pred.groupby("month"):

    actual = group["target_next_hour"]
    predicted = group["Predicted_PM2.5"]

    monthly_errors.append({
        "month": month,
        "Prediction_Records": len(group),
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "Mean_Error": (
            actual - predicted
        ).mean()
    })

error_monthly = pd.DataFrame(monthly_errors)


# ==========================================
# 7. COMBINE MONTHLY REPORT
# ==========================================

monthly_report = (
    train_monthly
    .merge(test_monthly, on="month", how="outer")
    .merge(error_monthly, on="month", how="outer")
    .sort_values("month")
    .reset_index(drop=True)
)

numeric_columns = monthly_report.select_dtypes(
    include="number"
).columns

monthly_report[numeric_columns] = (
    monthly_report[numeric_columns].round(3)
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n------------------------------------------")
print("MONTHLY TRAINING / TESTING / ERROR REPORT")
print("------------------------------------------")

print(monthly_report.to_string(index=False))


# ==========================================
# 9. MONTHLY POLLUTION ABOVE 90
# ==========================================

print("\n------------------------------------------")
print("MONTHLY HIGH POLLUTION PERCENTAGE")
print("------------------------------------------")

print(
    monthly_report[
        [
            "month",
            "Training_Above_90_Percent",
            "Testing_Above_90_Percent"
        ]
    ].to_string(index=False)
)


# ==========================================
# 10. SAVE REPORT
# ==========================================

output_path = (
    REPORT_DIR / "temporal_drift_report.csv"
)

monthly_report.to_csv(
    output_path,
    index=False
)

print("\n==========================================")
print(" TEMPORAL DRIFT ANALYSIS COMPLETE")
print("==========================================")

print("Saved:", output_path)
