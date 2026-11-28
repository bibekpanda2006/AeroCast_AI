
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
REPORT_PATH = ROOT / "reports" / "winter_failure_diagnosis.csv"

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


def describe_values(name, values):

    values = pd.Series(values)

    print(f"\n{name}")
    print("-" * 45)

    print("Records:", len(values))
    print("Mean:", round(values.mean(), 3))
    print("Median:", round(values.median(), 3))
    print("90th percentile:", round(values.quantile(0.90), 3))
    print("95th percentile:", round(values.quantile(0.95), 3))
    print("99th percentile:", round(values.quantile(0.99), 3))
    print("Maximum:", round(values.max(), 3))


def main():

    print("\n==========================================")
    print(" AEROCAST AI - WINTER FAILURE DIAGNOSIS")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Target belongs to the following hour.
    df["target_time"] = df["timestamp"] + pd.Timedelta(hours=1)

    # Strict target-time split.
    train = df[df["target_time"] < CUTOFF].copy()

    test = df[
        (df["target_time"] >= CUTOFF) &
        (df["target_time"] < TEST_END)
    ].copy()

    print("\nTraining records:", len(train))
    print("Testing records:", len(test))

    print("\nTraining target period:")
    print(train["target_time"].min(), "to", train["target_time"].max())

    print("\nTesting target period:")
    print(test["target_time"].min(), "to", test["target_time"].max())

    # --------------------------------------
    # Compare target distributions
    # --------------------------------------

    describe_values(
        "TRAINING TARGET DISTRIBUTION",
        train[TARGET]
    )

    describe_values(
        "WINTER TEST TARGET DISTRIBUTION",
        test[TARGET]
    )

    # --------------------------------------
    # Prepare model features
    # --------------------------------------

    X_train = train[FEATURES + ["station"]].copy()
    X_test = test[FEATURES + ["station"]].copy()

    X_train = pd.get_dummies(
        X_train, columns=["station"], dtype=int
    )

    X_test = pd.get_dummies(
        X_test, columns=["station"], dtype=int
    )

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    y_train = train[TARGET]
    y_test = test[TARGET]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # --------------------------------------
    # Train same XGBoost configuration
    # --------------------------------------

    print("\nTraining XGBoost...")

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

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    baseline = test["PM25_lag_1h"].values

    # --------------------------------------
    # Prediction distribution
    # --------------------------------------

    describe_values(
        "XGBOOST PREDICTION DISTRIBUTION",
        predictions
    )

    print("\nActual maximum:", round(y_test.max(), 3))
    print("XGBoost maximum prediction:", round(predictions.max(), 3))
    print("Persistence maximum prediction:", round(baseline.max(), 3))

    # --------------------------------------
    # Overall metrics
    # --------------------------------------

    print("\n------------------------------------------")
    print(" OVERALL METRICS")
    print("------------------------------------------")

    for name, predicted in [
        ("XGBoost", predictions),
        ("Persistence", baseline)
    ]:

        print(f"\n{name}")

        print(
            "MAE:",
            round(mean_absolute_error(y_test, predicted), 4)
        )

        print(
            "RMSE:",
            round(np.sqrt(mean_squared_error(y_test, predicted)), 4)
        )

        print(
            "R2:",
            round(r2_score(y_test, predicted), 4)
        )

    # --------------------------------------
    # Prediction bias
    # Positive error = underprediction
    # --------------------------------------

    results = pd.DataFrame({
        "actual": y_test.values,
        "xgb_prediction": predictions,
        "baseline_prediction": baseline
    })

    results["xgb_error"] = (
        results["actual"] - results["xgb_prediction"]
    )

    results["baseline_error"] = (
        results["actual"] - results["baseline_prediction"]
    )

    print("\n------------------------------------------")
    print(" PREDICTION BIAS")
    print("------------------------------------------")

    print(
        "XGBoost mean signed error:",
        round(results["xgb_error"].mean(), 4)
    )

    print(
        "Persistence mean signed error:",
        round(results["baseline_error"].mean(), 4)
    )

    print(
        "XGBoost underpredictions:",
        (results["xgb_error"] > 0).sum()
    )

    print(
        "XGBoost overpredictions:",
        (results["xgb_error"] < 0).sum()
    )

    # --------------------------------------
    # Actual pollution-level analysis
    # --------------------------------------

    bins = [0, 30, 60, 90, 120, 250, 500, float("inf")]

    labels = [
        "0-30",
        "30-60",
        "60-90",
        "90-120",
        "120-250",
        "250-500",
        "Above 500"
    ]

    results["pollution_range"] = pd.cut(
        results["actual"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    summary = []

    print("\n------------------------------------------")
    print(" ERROR BY ACTUAL POLLUTION LEVEL")
    print("------------------------------------------")

    for level, group in results.groupby(
        "pollution_range", observed=False
    ):

        if len(group) == 0:
            continue

        xgb_mae = mean_absolute_error(
            group["actual"], group["xgb_prediction"]
        )

        baseline_mae = mean_absolute_error(
            group["actual"], group["baseline_prediction"]
        )

        row = {
            "pollution_range": str(level),
            "records": len(group),
            "actual_mean": group["actual"].mean(),
            "xgb_prediction_mean": group["xgb_prediction"].mean(),
            "baseline_prediction_mean": group["baseline_prediction"].mean(),
            "xgb_MAE": xgb_mae,
            "baseline_MAE": baseline_mae,
            "xgb_mean_signed_error": group["xgb_error"].mean()
        }

        summary.append(row)

        print(f"\nRange: {level}")
        print("Records:", len(group))
        print("Actual mean:", round(row["actual_mean"], 3))
        print("XGBoost prediction mean:", round(row["xgb_prediction_mean"], 3))
        print("Baseline prediction mean:", round(row["baseline_prediction_mean"], 3))
        print("XGBoost MAE:", round(xgb_mae, 3))
        print("Baseline MAE:", round(baseline_mae, 3))
        print("XGBoost signed error:", round(row["xgb_mean_signed_error"], 3))

    # --------------------------------------
    # Save diagnostic report
    # --------------------------------------

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(summary).to_csv(
        REPORT_PATH,
        index=False
    )

    print("\n==========================================")
    print(" DIAGNOSIS COMPLETE")
    print("==========================================")

    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
