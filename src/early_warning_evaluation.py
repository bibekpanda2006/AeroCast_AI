
import os
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    accuracy_score
)

DATA_PATH = "data/processed/feature_dataset.csv"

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

THRESHOLDS = [120, 250, 500]
GLOBAL_ALPHA = 0.35


def prepare_features(df):

    data = pd.get_dummies(
        df.copy(),
        columns=["station"],
        dtype=int
    )

    station_features = [
        col for col in data.columns
        if col.startswith("station_")
    ]

    return data[NUMERIC_FEATURES + station_features]


def evaluate_warning(actual, predicted, threshold):

    actual_warning = actual >= threshold
    predicted_warning = predicted >= threshold

    tn, fp, fn, tp = confusion_matrix(
        actual_warning,
        predicted_warning,
        labels=[False, True]
    ).ravel()

    return {
        "Threshold": threshold,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": precision_score(
            actual_warning,
            predicted_warning,
            zero_division=0
        ),
        "Recall": recall_score(
            actual_warning,
            predicted_warning,
            zero_division=0
        ),
        "F1": f1_score(
            actual_warning,
            predicted_warning,
            zero_division=0
        ),
        "Accuracy": accuracy_score(
            actual_warning,
            predicted_warning
        )
    }


def main():

    print("\n==========================================")
    print(" AEROCAST AI - EARLY WARNING EVALUATION")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["target_time"] = (
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    df["current_pm25"] = df["PM25_lag_1h"]

    # Strict chronological winter evaluation
    train = df[
        df["target_time"] < "2018-10-01"
    ].copy()

    test = df[
        (df["target_time"] >= "2018-10-01") &
        (df["target_time"] < "2019-02-01")
    ].copy()

    print("\nDATA")
    print("------------------------------------------")
    print("Training records:", len(train))
    print("Winter test records:", len(test))

    # Keep station columns consistent
    combined = pd.concat(
        [train, test],
        ignore_index=True
    )

    X = prepare_features(combined)

    X_train = X.iloc[:len(train)]
    X_test = X.iloc[len(train):]

    y_train = (
        train["target_next_hour"]
        - train["current_pm25"]
    )

    y_test = test["target_next_hour"].to_numpy()

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # Train residual model
    print("\nTraining residual XGBoost model...")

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

    predicted_delta = model.predict(X_test)

    current = test["current_pm25"].to_numpy()

    persistence_prediction = current

    hybrid_prediction = (
        current + GLOBAL_ALPHA * predicted_delta
    )

    actual = y_test

    predictions = {
        "Persistence": persistence_prediction,
        "Global_Hybrid": hybrid_prediction
    }

    # ------------------------------------------------
    # OVERALL WARNING METRICS
    # ------------------------------------------------

    print("\n==========================================")
    print(" OVERALL WARNING PERFORMANCE")
    print("==========================================")

    results = []

    for model_name, prediction in predictions.items():

        print(f"\nMODEL: {model_name}")
        print("------------------------------------------")

        for threshold in THRESHOLDS:

            result = evaluate_warning(
                actual,
                prediction,
                threshold
            )

            result["Model"] = model_name
            results.append(result)

            print(
                f"\nThreshold >= {threshold}"
            )

            print(
                f"TP: {result['TP']} | "
                f"FP: {result['FP']} | "
                f"FN: {result['FN']} | "
                f"TN: {result['TN']}"
            )

            print(
                f"Precision: {result['Precision']:.4f}"
            )

            print(
                f"Recall: {result['Recall']:.4f}"
            )

            print(
                f"F1: {result['F1']:.4f}"
            )

            print(
                f"Accuracy: {result['Accuracy']:.4f}"
            )

    # ------------------------------------------------
    # NEW THRESHOLD CROSSING DETECTION
    # ------------------------------------------------

    print("\n==========================================")
    print(" NEW POLLUTION THRESHOLD CROSSINGS")
    print("==========================================")

    crossing_results = []

    for threshold in THRESHOLDS:

        crossing_mask = (
            (current < threshold) &
            (actual >= threshold)
        )

        count = int(crossing_mask.sum())

        print(
            f"\nThreshold {threshold}: "
            f"{count} actual upward crossings"
        )

        for model_name, prediction in predictions.items():

            detected = (
                prediction[crossing_mask] >= threshold
            )

            detected_count = int(detected.sum())

            crossing_recall = (
                detected_count / count
                if count > 0 else 0
            )

            print(
                f"{model_name}: "
                f"{detected_count}/{count} detected "
                f"({crossing_recall:.4f} recall)"
            )

            crossing_results.append({
                "Threshold": threshold,
                "Model": model_name,
                "Actual_Crossings": count,
                "Detected_Crossings": detected_count,
                "Crossing_Recall": crossing_recall
            })

    # ------------------------------------------------
    # STATION-WISE HYBRID WARNING PERFORMANCE
    # ------------------------------------------------

    print("\n==========================================")
    print(" STATION-WISE HYBRID WARNING PERFORMANCE")
    print("==========================================")

    station_results = []

    for station in sorted(test["station"].unique()):

        mask = (
            test["station"].to_numpy() == station
        )

        print(f"\n{station}")
        print("------------------------------------------")

        for threshold in THRESHOLDS:

            result = evaluate_warning(
                actual[mask],
                hybrid_prediction[mask],
                threshold
            )

            print(
                f"Threshold {threshold} | "
                f"Precision: {result['Precision']:.3f} | "
                f"Recall: {result['Recall']:.3f} | "
                f"F1: {result['F1']:.3f}"
            )

            station_results.append({
                "Station": station,
                **result
            })

    # ------------------------------------------------
    # SAVE REPORTS
    # ------------------------------------------------

    os.makedirs("reports", exist_ok=True)

    pd.DataFrame(results).to_csv(
        "reports/early_warning_metrics.csv",
        index=False
    )

    pd.DataFrame(crossing_results).to_csv(
        "reports/early_warning_crossings.csv",
        index=False
    )

    pd.DataFrame(station_results).to_csv(
        "reports/station_warning_performance.csv",
        index=False
    )

    print("\n==========================================")
    print(" EARLY WARNING EVALUATION COMPLETE")
    print("==========================================")

    print("Saved:")
    print("reports/early_warning_metrics.csv")
    print("reports/early_warning_crossings.csv")
    print("reports/station_warning_performance.csv")


if __name__ == "__main__":
    main()
