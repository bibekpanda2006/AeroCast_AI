
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

from pathlib import Path

DATA_FILE = Path("data/processed/feature_dataset.csv")
FLAG_FILE = Path("data/processed/quality_flagged_dataset_v2.csv")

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


def evaluate_model(train_df, test_df, feature_columns):

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET]

    X_test = test_df[feature_columns]
    y_test = test_df[TARGET]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
        "Train records": len(train_df),
        "Test records": len(test_df)
    }


def main():

    print("\nAEROCAST AI - MODEL QUALITY EXPERIMENT")
    print("=" * 65)

    df = pd.read_csv(DATA_FILE)
    flags = pd.read_csv(FLAG_FILE)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    flags["timestamp"] = pd.to_datetime(flags["timestamp"])

    df = df.merge(
        flags[
            ["station", "timestamp", "suspicious_linear_pattern"]
        ],
        on=["station", "timestamp"],
        how="left",
        validate="one_to_one"
    )

    df["suspicious_linear_pattern"] = (
        df["suspicious_linear_pattern"].fillna(False).astype(bool)
    )

    # Same chronological split as the original experiment
    timestamps = np.sort(df["timestamp"].unique())
    cutoff_index = int(len(timestamps) * 0.8)
    cutoff = timestamps[cutoff_index]

    train = df[df["timestamp"] < cutoff].copy()
    test = df[df["timestamp"] >= cutoff].copy()

    print(f"Chronological cutoff: {cutoff}")
    print(f"Original training records: {len(train)}")
    print(f"Original testing records: {len(test)}")

    # Experiment A: all records
    print("\nEXPERIMENT A: ALL RECORDS")

    result_a = evaluate_model(
        train,
        test,
        FEATURES
    )

    # Experiment B: remove flagged records from both partitions
    print("\nEXPERIMENT B: UNFLAGGED RECORDS ONLY")

    clean_train = train[
        ~train["suspicious_linear_pattern"]
    ].copy()

    clean_test = test[
        ~test["suspicious_linear_pattern"]
    ].copy()

    result_b = evaluate_model(
        clean_train,
        clean_test,
        FEATURES
    )

    results = pd.DataFrame(
        [result_a, result_b],
        index=["All records", "Unflagged records"]
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(results.round(4).to_string())

    results.to_csv(
        "reports/quality_model_comparison.csv"
    )

    print("\nSaved: reports/quality_model_comparison.csv")
    print("\nEXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
