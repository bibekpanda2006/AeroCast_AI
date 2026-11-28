
import os
import json
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

print("\n==========================================")
print(" AEROCAST AI - WARNING THRESHOLD CALIBRATION")
print("==========================================")

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

DATA_PATH = "data/processed/feature_dataset.csv"

df = pd.read_csv(DATA_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["target_time"] = df["timestamp"] + pd.Timedelta(hours=1)

print("\nDATA")
print("------------------------------------------")

# Strict chronological split using target time
train = df[df["target_time"] < "2018-08-01"].copy()

validation = df[
    (df["target_time"] >= "2018-08-01") &
    (df["target_time"] < "2018-10-01")
].copy()

print("Training records:", len(train))
print("Validation records:", len(validation))

# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------

NUMERIC_FEATURES = [
    "AT", "BP", "SR", "RH", "WS", "WD",
    "PM25_lag_1h",
    "PM25_lag_3h",
    "PM25_lag_6h",
    "PM25_lag_12h",
    "PM25_lag_24h",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
]

# Create station dummy variables consistently
encoded = pd.get_dummies(
    df,
    columns=["station"],
    dtype=int
)

station_features = [
    col for col in encoded.columns
    if col.startswith("station_")
]

FEATURES = NUMERIC_FEATURES + station_features

# Match encoded rows to chronological split
train_encoded = encoded.loc[train.index].copy()
validation_encoded = encoded.loc[validation.index].copy()

X_train = train_encoded[FEATURES]
X_validation = validation_encoded[FEATURES]

# Residual learning target
y_train = (
    train_encoded["target_next_hour"] -
    train_encoded["PM25_lag_1h"]
)

# --------------------------------------------------
# 3. TRAIN RESIDUAL XGBOOST
# --------------------------------------------------

print("\nTRAINING RESIDUAL XGBOOST")
print("------------------------------------------")

imputer = SimpleImputer(strategy="median")

X_train_ready = imputer.fit_transform(X_train)
X_validation_ready = imputer.transform(X_validation)

model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_ready, y_train)

predicted_residual = model.predict(X_validation_ready)

# Previously selected alpha from validation calibration
ALPHA = 0.35

current_pm25 = validation["PM25_lag_1h"].to_numpy()
actual_pm25 = validation["target_next_hour"].to_numpy()

hybrid_prediction = (
    current_pm25 + ALPHA * predicted_residual
)

hybrid_prediction = np.maximum(hybrid_prediction, 0)

# --------------------------------------------------
# 4. VALIDATION DATA CHECK
# --------------------------------------------------

actual_event = actual_pm25 >= 120

print("\nVALIDATION DISTRIBUTION")
print("------------------------------------------")
print("Actual PM2.5 >= 120:", int(actual_event.sum()))
print("Actual PM2.5 < 120:", int((~actual_event).sum()))
print("Hybrid prediction minimum:", round(float(hybrid_prediction.min()), 2))
print("Hybrid prediction maximum:", round(float(hybrid_prediction.max()), 2))

# --------------------------------------------------
# 5. EVALUATE DIFFERENT WARNING TRIGGERS
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    precision = precision_score(
        actual, predicted, zero_division=0
    )
    recall = recall_score(
        actual, predicted, zero_division=0
    )
    f1 = f1_score(
        actual, predicted, zero_division=0
    )
    accuracy = accuracy_score(actual, predicted)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy
    }


results = []

# Test warning triggers from 60 to 140
for trigger in range(60, 141, 2):

    warning_prediction = hybrid_prediction >= trigger

    metrics = calculate_metrics(
        actual_event,
        warning_prediction
    )

    # Actual upward crossings:
    # current PM2.5 below 120, next-hour PM2.5 >= 120
    crossing_mask = (
        (current_pm25 < 120) &
        (actual_pm25 >= 120)
    )

    crossing_count = int(crossing_mask.sum())

    detected_crossings = int(
        np.sum(
            crossing_mask &
            warning_prediction
        )
    )

    crossing_recall = (
        detected_crossings / crossing_count
        if crossing_count > 0 else 0
    )

    results.append({
        "Trigger": trigger,
        **metrics,
        "Actual_Crossings": crossing_count,
        "Detected_Crossings": detected_crossings,
        "Crossing_Recall": crossing_recall
    })


results_df = pd.DataFrame(results)

# --------------------------------------------------
# 6. BASELINE COMPARISON
# --------------------------------------------------

baseline_prediction = current_pm25 >= 120

baseline_metrics = calculate_metrics(
    actual_event,
    baseline_prediction
)

fixed_hybrid_metrics = calculate_metrics(
    actual_event,
    hybrid_prediction >= 120
)

print("\nFIXED THRESHOLD COMPARISON")
print("------------------------------------------")

for name, metrics in [
    ("Persistence", baseline_metrics),
    ("Hybrid trigger = 120", fixed_hybrid_metrics)
]:
    print(f"\n{name}")
    print("Precision:", round(metrics["Precision"], 4))
    print("Recall:", round(metrics["Recall"], 4))
    print("F1:", round(metrics["F1"], 4))
    print("False positives:", metrics["FP"])
    print("Missed events:", metrics["FN"])

# --------------------------------------------------
# 7. SELECT CALIBRATED TRIGGER
# --------------------------------------------------

# Best F1 trigger
best_f1_row = results_df.sort_values(
    ["F1", "Precision"],
    ascending=[False, False]
).iloc[0]

# Best recall among triggers with at least 80% precision
eligible = results_df[
    results_df["Precision"] >= 0.80
]

if len(eligible) > 0:
    best_recall_row = eligible.sort_values(
        ["Recall", "F1"],
        ascending=[False, False]
    ).iloc[0]
else:
    best_recall_row = None

print("\nCALIBRATED WARNING TRIGGERS")
print("------------------------------------------")

print("\nBest F1 trigger:")
print("Trigger:", int(best_f1_row["Trigger"]))
print("Precision:", round(best_f1_row["Precision"], 4))
print("Recall:", round(best_f1_row["Recall"], 4))
print("F1:", round(best_f1_row["F1"], 4))
print("Crossing recall:", round(best_f1_row["Crossing_Recall"], 4))

if best_recall_row is not None:
    print("\nBest recall with precision >= 0.80:")
    print("Trigger:", int(best_recall_row["Trigger"]))
    print("Precision:", round(best_recall_row["Precision"], 4))
    print("Recall:", round(best_recall_row["Recall"], 4))
    print("F1:", round(best_recall_row["F1"], 4))
    print("Crossing recall:", round(best_recall_row["Crossing_Recall"], 4))
else:
    print("\nNo trigger achieved precision >= 0.80.")

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/warning_threshold_calibration.csv",
    index=False
)

summary = {
    "validation_records": int(len(validation)),
    "actual_events_120": int(actual_event.sum()),
    "alpha": ALPHA,
    "best_f1_trigger": int(best_f1_row["Trigger"]),
    "best_f1": float(best_f1_row["F1"]),
    "best_f1_precision": float(best_f1_row["Precision"]),
    "best_f1_recall": float(best_f1_row["Recall"]),
    "best_f1_crossing_recall": float(best_f1_row["Crossing_Recall"])
}

if best_recall_row is not None:
    summary["best_recall_trigger_precision_at_least_080"] = int(
        best_recall_row["Trigger"]
    )
    summary["best_recall_precision"] = float(
        best_recall_row["Precision"]
    )
    summary["best_recall_value"] = float(
        best_recall_row["Recall"]
    )
    summary["best_recall_f1"] = float(
        best_recall_row["F1"]
    )

with open(
    "reports/warning_threshold_calibration_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\n==========================================")
print(" WARNING CALIBRATION COMPLETE")
print("==========================================")
print("Saved:")
print("reports/warning_threshold_calibration.csv")
print("reports/warning_threshold_calibration_summary.json")
