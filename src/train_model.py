
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# ==========================================
# AEROCAST AI - MODEL TRAINING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "feature_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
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

print("\n======================================")
print("      AEROCAST AI MODEL TRAINING")
print("======================================")

# ==========================================
# 1. LOAD DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Feature dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

required = FEATURES + [TARGET, "timestamp", "station"]
missing_columns = [
    col for col in required if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET], errors="coerce"
)

df = df.dropna(
    subset=["timestamp", TARGET]
).copy()

df = df.sort_values("timestamp").reset_index(drop=True)

print("\nDataset shape:", df.shape)
print("Stations:", df["station"].nunique())
print("Target:", TARGET)

# ==========================================
# 2. CHRONOLOGICAL TRAIN / TEST SPLIT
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
# 3. PREPARE FEATURES
# ==========================================

# Station is categorical. One-hot encode it.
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

# Keep exactly the same columns in both datasets.
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

y_train = train_df[TARGET]
y_test = test_df[TARGET]

# Ensure feature values are numeric.
X_train = X_train.astype(float)
X_test = X_test.astype(float)

print("\nNumber of model features:", X_train.shape[1])

# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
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
}

# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4)
    }

results = []

# ==========================================
# 6. PERSISTENCE BASELINE
# ==========================================

baseline_predictions = test_df["PM25_lag_1h"]

results.append(
    evaluate_model(
        "Persistence Baseline",
        y_test,
        baseline_predictions
    )
)

# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results.append(
        evaluate_model(
            name,
            y_test,
            predictions
        )
    )

    trained_models[name] = model

    print(f"{name} training and evaluation complete.")

# ==========================================
# 8. COMPARE MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n======================================")
print("          MODEL COMPARISON")
print("======================================")

print(results_df.to_string(index=False))

results_path = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(
    results_path,
    index=False
)

# ==========================================
# 9. SAVE BEST ML MODEL
# ==========================================

# Select the best of the three trained ML models.
ml_results = results_df[
    results_df["Model"].isin(models.keys())
]

best_name = ml_results.iloc[0]["Model"]
best_model = trained_models[best_name]

model_path = MODEL_DIR / "best_model.pkl"

joblib.dump(best_model, model_path)

metadata = {
    "project": "AeroCast AI",
    "target": TARGET,
    "best_model": best_name,
    "features": list(X_train.columns),
    "split_type": "Chronological 80/20",
    "training_cutoff": str(cutoff),
    "training_records": int(len(train_df)),
    "testing_records": int(len(test_df)),
    "metrics": results_df.to_dict(orient="records")
}

metadata_path = MODEL_DIR / "model_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n======================================")
print("         TRAINING COMPLETE")
print("======================================")

print("Best ML model:", best_name)
print("Saved model:", model_path)
print("Saved metadata:", metadata_path)
print("Saved comparison:", results_path)

print("\nAEROCAST AI MODEL TRAINING FINISHED!")
