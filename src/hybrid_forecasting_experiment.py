
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
REPORT_PATH = ROOT / "reports" / "hybrid_forecasting_report.csv"

VALIDATION_START = pd.Timestamp("2018-08-01")
TEST_START = pd.Timestamp("2018-10-01")
TEST_END = pd.Timestamp("2019-02-01")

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


def prepare_features(train, other):

    X_train = train[FEATURES + ["station"]].copy()
    X_other = other[FEATURES + ["station"]].copy()

    X_train = pd.get_dummies(
        X_train, columns=["station"], dtype=int
    )

    X_other = pd.get_dummies(
        X_other, columns=["station"], dtype=int
    )

    X_other = X_other.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_other = imputer.transform(X_other)

    return X_train, X_other


def train_residual_model(train, other):

    X_train, X_other = prepare_features(train, other)

    delta = (
        train[TARGET].values -
        train["PM25_lag_1h"].values
    )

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

    model.fit(X_train, delta)

    predicted_delta = model.predict(X_other)

    return predicted_delta


def metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


def main():

    print("\n==========================================")
    print(" AEROCAST AI - HYBRID FORECASTING")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Target-time-based split.
    df["target_time"] = (
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    training = df[
        df["target_time"] < VALIDATION_START
    ].copy()

    validation = df[
        (df["target_time"] >= VALIDATION_START) &
        (df["target_time"] < TEST_START)
    ].copy()

    final_training = df[
        df["target_time"] < TEST_START
    ].copy()

    winter_test = df[
        (df["target_time"] >= TEST_START) &
        (df["target_time"] < TEST_END)
    ].copy()

    print("\nValidation training records:", len(training))
    print("Validation records:", len(validation))
    print("Final training records:", len(final_training))
    print("Winter test records:", len(winter_test))

    # --------------------------------------
    # Stage 1: Choose alpha on validation
    # --------------------------------------

    print("\nTraining residual model for validation...")

    validation_delta = train_residual_model(
        training, validation
    )

    validation_baseline = (
        validation["PM25_lag_1h"].values
    )

    validation_actual = validation[TARGET].values

    best_alpha = None
    best_validation_mae = float("inf")

    print("\n------------------------------------------")
    print(" VALIDATION ALPHA SEARCH")
    print("------------------------------------------")

    for alpha in np.arange(0, 1.01, 0.05):

        prediction = (
            validation_baseline +
            alpha * validation_delta
        )

        mae = mean_absolute_error(
            validation_actual, prediction
        )

        print(f"Alpha: {alpha:.2f} | Validation MAE: {mae:.4f}")

        if mae < best_validation_mae:
            best_validation_mae = mae
            best_alpha = float(alpha)

    print("\nSelected alpha:", best_alpha)
    print("Best validation MAE:", round(best_validation_mae, 4))

    # --------------------------------------
    # Stage 2: Retrain using all pre-winter
    # data and evaluate once on winter.
    # --------------------------------------

    print("\nTraining final residual model...")

    winter_delta = train_residual_model(
        final_training, winter_test
    )

    winter_baseline = (
        winter_test["PM25_lag_1h"].values
    )

    winter_actual = winter_test[TARGET].values

    residual_prediction = (
        winter_baseline + winter_delta
    )

    hybrid_prediction = (
        winter_baseline +
        best_alpha * winter_delta
    )

    # --------------------------------------
    # Overall comparison
    # --------------------------------------

    predictions = {
        "Persistence": winter_baseline,
        "Residual_XGBoost": residual_prediction,
        "Calibrated_Hybrid": hybrid_prediction
    }

    print("\n------------------------------------------")
    print(" WINTER TEST COMPARISON")
    print("------------------------------------------")

    overall = []

    for name, prediction in predictions.items():

        result = metrics(winter_actual, prediction)

        row = {
            "model": name,
            "alpha": best_alpha if name == "Calibrated_Hybrid" else np.nan,
            **result
        }

        overall.append(row)

        print(f"\n{name}")

        for metric, value in result.items():
            print(f"{metric}: {value:.4f}")

    # --------------------------------------
    # Pollution-level comparison
    # --------------------------------------

    print("\n------------------------------------------")
    print(" PERFORMANCE BY POLLUTION LEVEL")
    print("------------------------------------------")

    bins = [
        0, 30, 60, 90, 120, 250, 500,
        float("inf")
    ]

    labels = [
        "0-30", "30-60", "60-90",
        "90-120", "120-250",
        "250-500", "Above 500"
    ]

    ranges = pd.cut(
        winter_actual,
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    detailed = []

    for level in labels:

        mask = (ranges == level)

        if mask.sum() == 0:
            continue

        row = {
            "pollution_range": level,
            "records": int(mask.sum())
        }

        print(f"\n{level} | Records: {mask.sum()}")

        for name, prediction in predictions.items():

            mae = mean_absolute_error(
                winter_actual[mask],
                prediction[mask]
            )

            row[name + "_MAE"] = mae

            print(f"{name} MAE: {mae:.4f}")

        detailed.append(row)

    # --------------------------------------
    # Save results
    # --------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    pd.DataFrame(overall).to_csv(
        REPORT_PATH, index=False
    )

    pd.DataFrame(detailed).to_csv(
        ROOT / "reports" / "hybrid_pollution_comparison.csv",
        index=False
    )

    print("\n==========================================")
    print(" HYBRID EXPERIMENT COMPLETE")
    print("==========================================")

    print("Selected alpha:", best_alpha)
    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
