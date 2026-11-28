
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
REPORT_PATH = ROOT / "reports" / "residual_correction_report.csv"

CUTOFF = pd.Timestamp("2018-10-01 00:00:00")
TEST_END = pd.Timestamp("2019-02-01 00:00:00")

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

TARGET = "target_next_hour"


def get_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


def main():

    print("\n==========================================")
    print(" AEROCAST AI - RESIDUAL CORRECTION")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Assign target to its actual forecast hour.
    df["target_time"] = (
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    # Strict chronological split.
    train = df[
        df["target_time"] < CUTOFF
    ].copy()

    test = df[
        (df["target_time"] >= CUTOFF) &
        (df["target_time"] < TEST_END)
    ].copy()

    print("\nTraining records:", len(train))
    print("Testing records:", len(test))

    # --------------------------------------
    # Create target changes
    # --------------------------------------

    train["target_delta"] = (
        train[TARGET] - train["PM25_lag_1h"]
    )

    test["target_delta"] = (
        test[TARGET] - test["PM25_lag_1h"]
    )

    print("\nTraining target-change statistics:")
    print(train["target_delta"].describe())

    # --------------------------------------
    # Prepare features
    # --------------------------------------

    X_train = train[FEATURES + ["station"]].copy()
    X_test = test[FEATURES + ["station"]].copy()

    X_train = pd.get_dummies(
        X_train,
        columns=["station"],
        dtype=int
    )

    X_test = pd.get_dummies(
        X_test,
        columns=["station"],
        dtype=int
    )

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    y_train_absolute = train[TARGET]
    y_train_delta = train["target_delta"]
    y_test = test[TARGET]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # --------------------------------------
    # Train direct XGBoost
    # --------------------------------------

    print("\nTraining direct XGBoost...")

    direct_model = XGBRegressor(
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

    direct_model.fit(
        X_train,
        y_train_absolute
    )

    direct_predictions = direct_model.predict(X_test)

    # --------------------------------------
    # Train residual/change XGBoost
    # --------------------------------------

    print("\nTraining residual-correction XGBoost...")

    residual_model = XGBRegressor(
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

    residual_model.fit(
        X_train,
        y_train_delta
    )

    predicted_delta = residual_model.predict(X_test)

    # Reconstruct next-hour PM2.5.
    residual_predictions = (
        test["PM25_lag_1h"].values +
        predicted_delta
    )

    # Persistence baseline.
    persistence_predictions = (
        test["PM25_lag_1h"].values
    )

    # --------------------------------------
    # Overall comparison
    # --------------------------------------

    predictions = {
        "Direct_XGBoost": direct_predictions,
        "Residual_XGBoost": residual_predictions,
        "Persistence": persistence_predictions
    }

    print("\n------------------------------------------")
    print(" WINTER MODEL COMPARISON")
    print("------------------------------------------")

    summary = []

    for name, predicted in predictions.items():

        metrics = get_metrics(y_test, predicted)

        row = {
            "model": name,
            **metrics
        }

        summary.append(row)

        print(f"\n{name}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    # --------------------------------------
    # Pollution-level comparison
    # --------------------------------------

    print("\n------------------------------------------")
    print(" PERFORMANCE BY POLLUTION LEVEL")
    print("------------------------------------------")

    actual = y_test.values

    bins = [
        0, 30, 60, 90, 120, 250, 500,
        float("inf")
    ]

    labels = [
        "0-30",
        "30-60",
        "60-90",
        "90-120",
        "120-250",
        "250-500",
        "Above 500"
    ]

    ranges = pd.cut(
        actual,
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    detailed_results = []

    for level in labels:

        mask = (ranges == level)

        if mask.sum() == 0:
            continue

        row = {
            "pollution_range": level,
            "records": int(mask.sum())
        }

        print(f"\n{level} | Records: {mask.sum()}")

        for name, predicted in predictions.items():

            mae = mean_absolute_error(
                actual[mask],
                predicted[mask]
            )

            row[name + "_MAE"] = mae

            print(f"{name} MAE: {mae:.4f}")

        detailed_results.append(row)

    # --------------------------------------
    # Save reports
    # --------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    overall_path = ROOT / "reports" / "residual_model_comparison.csv"
    range_path = ROOT / "reports" / "residual_pollution_comparison.csv"

    pd.DataFrame(summary).to_csv(
        overall_path,
        index=False
    )

    pd.DataFrame(detailed_results).to_csv(
        range_path,
        index=False
    )

    print("\n==========================================")
    print(" RESIDUAL EXPERIMENT COMPLETE")
    print("==========================================")

    print("Overall report:", overall_path)
    print("Pollution report:", range_path)


if __name__ == "__main__":
    main()
