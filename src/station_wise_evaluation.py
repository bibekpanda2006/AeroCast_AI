
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ==========================================
# AEROCAST AI - STATION-WISE EVALUATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "feature_dataset.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_hour"

FEATURES = [
    "AT", "BP", "SR", "RH", "WS", "WD",
    "PM25_lag_1h",
    "PM25_lag_3h",
    "PM25_lag_6h",
    "PM25_lag_12h",
    "PM25_lag_24h",
    "hour_sin", "hour_cos",
    "month_sin", "month_cos"
]


print("\n==========================================")
print(" AEROCAST AI - STATION-WISE EVALUATION")
print("==========================================")


# ==========================================
# 1. LOAD DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required = FEATURES + [TARGET, "timestamp", "station"]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET], errors="coerce"
)

df = df.dropna(
    subset=["timestamp", TARGET, "station"]
).copy()

df = df.sort_values("timestamp").reset_index(drop=True)

print("\nDataset records:", len(df))
print("Number of stations:", df["station"].nunique())


# ==========================================
# 2. CHRONOLOGICAL 80/20 SPLIT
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

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")


# ==========================================
# 3. ORIGINAL FEATURE ENCODING
# ==========================================

X_train = pd.get_dummies(
    train_df[FEATURES + ["station"]],
    columns=["station"],
    dtype=int
)

X_test = pd.get_dummies(
    test_df[FEATURES + ["station"]],
    columns=["station"],
    dtype=int
)

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

X_train = X_train.astype(float)
X_test = X_test.astype(float)

y_train = train_df[TARGET].astype(float)
y_test = test_df[TARGET].astype(float)

print("\nNumber of model features:", X_train.shape[1])


# ==========================================
# 4. TRAIN ORIGINAL XGBOOST MODEL
# ==========================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

print("Model training completed.")


# ==========================================
# 5. PREDICT TEST DATA
# ==========================================

predictions = model.predict(X_test)

evaluation_df = test_df[
    ["timestamp", "station", TARGET, "PM25_lag_1h"]
].copy()

evaluation_df["Predicted_PM2.5"] = predictions

evaluation_df["Absolute_Error"] = np.abs(
    evaluation_df[TARGET] -
    evaluation_df["Predicted_PM2.5"]
)

evaluation_df["Squared_Error"] = (
    evaluation_df[TARGET] -
    evaluation_df["Predicted_PM2.5"]
) ** 2

evaluation_df["Baseline_Prediction"] = (
    evaluation_df["PM25_lag_1h"]
)

evaluation_df["Baseline_Absolute_Error"] = np.abs(
    evaluation_df[TARGET] -
    evaluation_df["Baseline_Prediction"]
)

evaluation_df["Baseline_Squared_Error"] = (
    evaluation_df[TARGET] -
    evaluation_df["Baseline_Prediction"]
) ** 2


# ==========================================
# 6. STATION-WISE METRICS
# ==========================================

results = []

for station, group in evaluation_df.groupby("station"):

    actual = group[TARGET]
    predicted = group["Predicted_PM2.5"]

    baseline = group["Baseline_Prediction"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    baseline_mae = mean_absolute_error(
        actual, baseline
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual, baseline)
    )

    baseline_r2 = r2_score(actual, baseline)

    results.append({
        "Station": station,
        "Test Records": len(group),
        "XGBoost MAE": round(mae, 4),
        "XGBoost RMSE": round(rmse, 4),
        "XGBoost R2": round(r2, 4),
        "Baseline MAE": round(baseline_mae, 4),
        "Baseline RMSE": round(baseline_rmse, 4),
        "Baseline R2": round(baseline_r2, 4)
    })


# ==========================================
# 7. OVERALL METRICS
# ==========================================

overall_actual = evaluation_df[TARGET]
overall_predicted = evaluation_df["Predicted_PM2.5"]
overall_baseline = evaluation_df["Baseline_Prediction"]

overall_results = {
    "Station": "OVERALL",
    "Test Records": len(evaluation_df),
    "XGBoost MAE": round(
        mean_absolute_error(
            overall_actual, overall_predicted
        ), 4
    ),
    "XGBoost RMSE": round(
        np.sqrt(
            mean_squared_error(
                overall_actual, overall_predicted
            )
        ), 4
    ),
    "XGBoost R2": round(
        r2_score(overall_actual, overall_predicted), 4
    ),
    "Baseline MAE": round(
        mean_absolute_error(
            overall_actual, overall_baseline
        ), 4
    ),
    "Baseline RMSE": round(
        np.sqrt(
            mean_squared_error(
                overall_actual, overall_baseline
            )
        ), 4
    ),
    "Baseline R2": round(
        r2_score(overall_actual, overall_baseline), 4
    )
}

results.append(overall_results)

results_df = pd.DataFrame(results)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n==========================================")
print("       STATION-WISE MODEL PERFORMANCE")
print("==========================================")

print(results_df.to_string(index=False))


# ==========================================
# 9. SAVE REPORTS
# ==========================================

metrics_path = REPORT_DIR / "station_wise_metrics.csv"

predictions_path = REPORT_DIR / "station_wise_predictions.csv"

results_df.to_csv(metrics_path, index=False)

evaluation_df.to_csv(
    predictions_path,
    index=False
)

print("\n==========================================")
print("           EVALUATION COMPLETE")
print("==========================================")

print("\nMetrics saved to:")
print(metrics_path)

print("\nPredictions saved to:")
print(predictions_path)

print("\nAEROCAST AI STATION-WISE EVALUATION FINISHED!")
