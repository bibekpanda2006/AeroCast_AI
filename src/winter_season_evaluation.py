
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# ==========================================
# AEROCAST AI - WINTER SEASON EVALUATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
REPORT_PATH = ROOT / "reports" / "winter_season_evaluation.csv"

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


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def main():

    print("\n==========================================")
    print(" AEROCAST AI - WINTER SEASON EVALUATION")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(["timestamp", "station"]).reset_index(drop=True)

    train = df[df["timestamp"] < CUTOFF].copy()

    test = df[
        (df["timestamp"] >= CUTOFF) &
        (df["timestamp"] < TEST_END)
    ].copy()

    print("\nTraining period: Before October 2018")
    print("Testing period: October 2018 - January 2019")

    print("\nTraining records:", len(train))
    print("Testing records:", len(test))

    if train.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    # --------------------------------------
    # Prepare features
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

    # --------------------------------------
    # Handle missing values
    # --------------------------------------

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # --------------------------------------
    # Train XGBoost
    # --------------------------------------

    print("\nTraining XGBoost model...")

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

    # --------------------------------------
    # Persistence baseline
    # --------------------------------------

    baseline = test["PM25_lag_1h"].values

    # --------------------------------------
    # Overall comparison
    # --------------------------------------

    xgb_metrics = calculate_metrics(y_test, predictions)
    base_metrics = calculate_metrics(y_test, baseline)

    print("\n------------------------------------------")
    print(" OVERALL WINTER PERFORMANCE")
    print("------------------------------------------")

    print("\nXGBoost:")
    for metric, value in xgb_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nPersistence Baseline:")
    for metric, value in base_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nImprovement over persistence baseline:")
    print(
        "MAE improvement:",
        f"{base_metrics['MAE'] - xgb_metrics['MAE']:.4f}"
    )

    # --------------------------------------
    # Pollution-level performance
    # --------------------------------------

    results = pd.DataFrame({
        "actual": y_test.values,
        "predicted": predictions,
        "baseline": baseline
    })

    results["absolute_error"] = abs(
        results["actual"] - results["predicted"]
    )

    results["target_time"] = (
        test["timestamp"].values +
        np.timedelta64(1, "h")
    )

    results["month"] = pd.to_datetime(
        results["target_time"]
    ).dt.strftime("%Y-%m")

    print("\n------------------------------------------")
    print(" POLLUTION LEVEL DISTRIBUTION")
    print("------------------------------------------")

    for threshold in [90, 120, 250, 500]:

        count = (results["actual"] > threshold).sum()

        print(
            f"Actual PM2.5 above {threshold}: "
            f"{count} records"
        )

        if count > 0:
            subset = results[
                results["actual"] > threshold
            ]

            print(
                f"  XGBoost MAE: "
                f"{mean_absolute_error(subset['actual'], subset['predicted']):.4f}"
            )

            print(
                f"  Baseline MAE: "
                f"{mean_absolute_error(subset['actual'], subset['baseline']):.4f}"
            )

    # --------------------------------------
    # Monthly performance
    # --------------------------------------

    print("\n------------------------------------------")
    print(" MONTHLY WINTER PERFORMANCE")
    print("------------------------------------------")

    monthly_results = []

    for month, group in results.groupby("month"):

        xgb_mae = mean_absolute_error(
            group["actual"], group["predicted"]
        )

        base_mae = mean_absolute_error(
            group["actual"], group["baseline"]
        )

        row = {
            "month": month,
            "records": len(group),
            "actual_mean": group["actual"].mean(),
            "actual_max": group["actual"].max(),
            "above_90": (group["actual"] > 90).sum(),
            "above_250": (group["actual"] > 250).sum(),
            "XGB_MAE": xgb_mae,
            "Baseline_MAE": base_mae,
            "XGB_RMSE": np.sqrt(
                mean_squared_error(
                    group["actual"], group["predicted"]
                )
            )
        }

        monthly_results.append(row)

        print(
            f"\n{month} | Records: {len(group)}"
            f"\nMean PM2.5: {row['actual_mean']:.2f}"
            f"\nMaximum PM2.5: {row['actual_max']:.2f}"
            f"\nAbove 90: {row['above_90']}"
            f"\nAbove 250: {row['above_250']}"
            f"\nXGBoost MAE: {xgb_mae:.4f}"
            f"\nBaseline MAE: {base_mae:.4f}"
        )

    # --------------------------------------
    # Save report
    # --------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    pd.DataFrame(monthly_results).to_csv(
        REPORT_PATH, index=False
    )

    print("\n==========================================")
    print(" WINTER EVALUATION COMPLETE")
    print("==========================================")

    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()

