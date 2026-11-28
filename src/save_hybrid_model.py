
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
MODEL_PATH = ROOT / "models" / "hybrid_residual_model.pkl"
METADATA_PATH = ROOT / "models" / "hybrid_model_metadata.json"

TRAIN_END = pd.Timestamp("2018-10-01")
ALPHA = 0.35

FEATURES = [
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


def main():

    print("\n==========================================")
    print(" AEROCAST AI - SAVE HYBRID MODEL")
    print("==========================================")

    # 1. Load feature dataset
    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target_time"] = (
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    # 2. Strict pre-winter training data
    training = df[
        df["target_time"] < TRAIN_END
    ].copy()

    if training.empty:
        raise ValueError("Training dataset is empty.")

    print("\nTRAINING DATA")
    print("------------------------------------------")
    print("Training records:", len(training))
    print("Last target time:", training["target_time"].max())
    print("Stations:", sorted(training["station"].unique()))

    # 3. Create station one-hot features
    X = training[FEATURES + ["station"]].copy()

    X = pd.get_dummies(
        X,
        columns=["station"],
        dtype=int
    )

    feature_columns = X.columns.tolist()

    # 4. Fit imputer only on training data
    imputer = SimpleImputer(strategy="median")

    X_ready = imputer.fit_transform(X)

    # 5. Learn next-hour PM2.5 change
    y = (
        training["target_next_hour"].values -
        training["PM25_lag_1h"].values
    )

    # 6. Train residual XGBoost
    print("\nTRAINING RESIDUAL XGBOOST")
    print("------------------------------------------")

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

    model.fit(X_ready, y)

    # 7. Save complete deployment artifact
    artifact = {
        "model": model,
        "imputer": imputer,
        "feature_columns": feature_columns,
        "numeric_features": FEATURES,
        "alpha": ALPHA,
        "target": "target_next_hour - PM25_lag_1h",
        "training_end": str(TRAIN_END),
        "training_records": int(len(training)),
        "model_type": "Residual XGBoost calibrated hybrid"
    }

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(artifact, MODEL_PATH)

    # 8. Save readable metadata
    metadata = {
        "project": "AeroCast AI",
        "model_type": "Residual XGBoost calibrated hybrid",
        "prediction_horizon": "1 hour ahead",
        "alpha": ALPHA,
        "training_records": int(len(training)),
        "training_target_time_end_exclusive": str(TRAIN_END),
        "feature_columns": feature_columns,
        "numeric_features": FEATURES,
        "target": "target_next_hour - PM25_lag_1h",
        "prediction_formula": (
            "current_PM25 + alpha * predicted_residual"
        ),
        "training_stations": sorted(
            training["station"].unique().tolist()
        ),
        "historical_dataset": True
    }

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)

    # 9. Verify saved artifact
    loaded = joblib.load(MODEL_PATH)

    assert loaded["alpha"] == ALPHA
    assert loaded["feature_columns"] == feature_columns
    assert loaded["model"] is not None

    print("\nMODEL SAVED SUCCESSFULLY")
    print("------------------------------------------")
    print("Model:", MODEL_PATH)
    print("Metadata:", METADATA_PATH)
    print("Alpha:", loaded["alpha"])
    print("Features:", len(feature_columns))
    print("Training records:", loaded["training_records"])

    print("\n==========================================")
    print(" HYBRID MODEL DEPLOYMENT ARTIFACT READY")
    print("==========================================")


if __name__ == "__main__":
    main()
