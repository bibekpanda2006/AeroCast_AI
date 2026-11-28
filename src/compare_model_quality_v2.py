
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
# AEROCAST AI - FAIR DATA QUALITY EXPERIMENT
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "feature_dataset.csv"
QUALITY_PATH = (
    BASE_DIR / "data" / "processed"
    / "quality_flagged_dataset_v2.csv"
)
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

KEYS = ["station", "timestamp"]


# ==========================================
# 1. LOAD DATA
# ==========================================

print("\n==========================================")
print(" AEROCAST AI - FAIR QUALITY COMPARISON")
print("==========================================")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not QUALITY_PATH.exists():
    raise FileNotFoundError(f"Quality file not found: {QUALITY_PATH}")

df = pd.read_csv(DATA_PATH)
quality = pd.read_csv(QUALITY_PATH)

required = FEATURES + [TARGET] + KEYS

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns in feature dataset: {missing}")

for col in KEYS:
    if col not in quality.columns:
        raise ValueError(f"Missing {col} in quality dataset.")

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
quality["timestamp"] = pd.to_datetime(
    quality["timestamp"], errors="coerce"
)

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

df = df.dropna(subset=["timestamp", TARGET]).copy()
quality = quality.dropna(subset=["timestamp"]).copy()

# ==========================================
# 2. IDENTIFY QUALITY FLAGS
# ==========================================

flag_candidates = [
    "is_suspicious",
    "suspicious_flag",
    "quality_flag",
    "is_flagged",
    "flag_suspicious",
    "suspicious"
]

flag_column = next(
    (col for col in flag_candidates if col in quality.columns),
    None
)

if flag_column is not None:

    quality["is_suspicious"] = (
        quality[flag_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )

elif "linear_variable_count" in quality.columns:

    # Same screening rule used in the earlier experiment:
    # at least two variables flagged in a record.
    quality["is_suspicious"] = (
        pd.to_numeric(
            quality["linear_variable_count"],
            errors="coerce"
        ).fillna(0) >= 2
    )

else:
    raise ValueError(
        "Could not identify the quality flag. "
        "Expected a suspicious flag column or "
        "'linear_variable_count'."
    )

quality = quality[KEYS + ["is_suspicious"]].copy()

if quality.duplicated(KEYS).any():
    raise ValueError("Duplicate station/timestamp keys in quality file.")

df = df.merge(
    quality,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

if df["is_suspicious"].isna().any():
    raise ValueError(
        "Some feature records do not have matching quality flags."
    )

df["is_suspicious"] = df["is_suspicious"].astype(bool)

print("\nTotal records:", len(df))
print("Flagged records:", int(df["is_suspicious"].sum()))
print(
    "Unflagged records:",
    int((~df["is_suspicious"]).sum())
)
print(
    "Flagged percentage:",
    round(df["is_suspicious"].mean() * 100, 2),
    "%"
)

# ==========================================
# 3. SAME CHRONOLOGICAL 80/20 SPLIT
# ==========================================

df = df.sort_values(
    ["timestamp", "station"]
).reset_index(drop=True)

unique_times = np.sort(df["timestamp"].unique())

split_index = int(len(unique_times) * 0.80)
split_index = min(
    max(split_index, 1),
    len(unique_times) - 1
)

cutoff = pd.Timestamp(unique_times[split_index])

train_df = df[df["timestamp"] < cutoff].copy()
test_df = df[df["timestamp"] >= cutoff].copy()

print("\nChronological cutoff:", cutoff)
print("Original training records:", len(train_df))
print("Original testing records:", len(test_df))

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

# ==========================================
# 4. EXACT ORIGINAL FEATURE ENCODING
# ==========================================

# One-hot encode station, just like train_model.py.
# Build the same feature columns for every experiment.

X_all = pd.get_dummies(
    df[FEATURES + ["station"]],
    columns=["station"],
    dtype=int
).astype(float)

y_all = df[TARGET].astype(float)

train_mask = df["timestamp"] < cutoff
test_mask = df["timestamp"] >= cutoff

flagged_mask = df["is_suspicious"]

X_train_all = X_all.loc[train_mask].copy()
X_test_all = X_all.loc[test_mask].copy()

y_train_all = y_all.loc[train_mask].copy()
y_test_all = y_all.loc[test_mask].copy()

# Training records that passed the quality screen.
clean_train_mask = ~flagged_mask.loc[train_mask]

X_train_clean = X_train_all.loc[clean_train_mask].copy()
y_train_clean = y_train_all.loc[clean_train_mask].copy()

# Unflagged test records, for diagnostic experiment C.
clean_test_mask = ~flagged_mask.loc[test_mask]

X_test_clean = X_test_all.loc[clean_test_mask].copy()
y_test_clean = y_test_all.loc[clean_test_mask].copy()

print("\nNumber of model features:", X_all.shape[1])
print("Filtered training records:", len(X_train_clean))
print("Filtered testing records:", len(X_test_clean))

# ==========================================
# 5. DEFINE ORIGINAL XGBOOST MODEL
# ==========================================

def create_model():

    return Pipeline([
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


# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


results = []


def add_result(name, actual, predicted, train_count):

    metrics = calculate_metrics(actual, predicted)

    results.append({
        "Experiment": name,
        "Training Records": train_count,
        "Testing Records": len(actual),
        "MAE": round(metrics["MAE"], 4),
        "RMSE": round(metrics["RMSE"], 4),
        "R2": round(metrics["R2"], 4)
    })


# ==========================================
# 7. EXPERIMENT A - ORIGINAL MODEL
# ==========================================

print("\n------------------------------------------")
print("EXPERIMENT A: ALL TRAINING RECORDS")
print("------------------------------------------")

model_a = create_model()

model_a.fit(X_train_all, y_train_all)

pred_a = model_a.predict(X_test_all)

add_result(
    "A - All training / All testing",
    y_test_all,
    pred_a,
    len(X_train_all)
)

print("Experiment A completed.")


# ==========================================
# 8. EXPERIMENT B - FILTERED TRAINING
# ==========================================

print("\n------------------------------------------")
print("EXPERIMENT B: FILTERED TRAINING")
print("------------------------------------------")

model_b = create_model()

model_b.fit(X_train_clean, y_train_clean)

# IMPORTANT:
# Evaluate against the exact same complete test set as A.
pred_b = model_b.predict(X_test_all)

add_result(
    "B - Clean training / All testing",
    y_test_all,
    pred_b,
    len(X_train_clean)
)

print("Experiment B completed.")


# ==========================================
# 9. EXPERIMENT C - FILTERED DIAGNOSTIC
# ==========================================

print("\n------------------------------------------")
print("EXPERIMENT C: CLEAN TRAINING AND TESTING")
print("------------------------------------------")

if len(X_test_clean) == 0:
    raise ValueError("No unflagged test records available.")

pred_c = model_b.predict(X_test_clean)

add_result(
    "C - Clean training / Clean testing",
    y_test_clean,
    pred_c,
    len(X_train_clean)
)

print("Experiment C completed.")


# ==========================================
# 10. PERSISTENCE BASELINE
# ==========================================

print("\n------------------------------------------")
print("PERSISTENCE BASELINE")
print("------------------------------------------")

baseline_all = test_df["PM25_lag_1h"].astype(float).to_numpy()

add_result(
    "Persistence baseline / All testing",
    y_test_all,
    baseline_all,
    0
)

baseline_clean = test_df.loc[
    ~test_df["is_suspicious"],
    "PM25_lag_1h"
].astype(float).to_numpy()

add_result(
    "Persistence baseline / Clean testing",
    y_test_clean,
    baseline_clean,
    0
)


# ==========================================
# 11. DISPLAY AND SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n==========================================")
print("          FINAL EXPERIMENT RESULTS")
print("==========================================")

print(results_df.to_string(index=False))

output_path = REPORT_DIR / "quality_model_comparison_v2.csv"

results_df.to_csv(output_path, index=False)

print("\nResults saved to:")
print(output_path)

print("\n==========================================")
print("       EXPERIMENT COMPLETED")
print("==========================================")
