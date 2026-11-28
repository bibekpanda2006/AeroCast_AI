
import os
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = "data/processed/feature_dataset.csv"

REPORT_PATH = "reports/regime_aware_hybrid_report.csv"
REGIME_PATH = "reports/regime_aware_pollution_comparison.csv"

ALPHA_GRID = np.round(np.arange(0, 1.01, 0.05), 2)

GLOBAL_ALPHA = 0.35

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


def prepare_features(df):
    data = df.copy()

    data = pd.get_dummies(
        data,
        columns=["station"],
        dtype=int
    )

    feature_columns = NUMERIC_FEATURES + [
        col for col in data.columns
        if col.startswith("station_")
    ]

    return data[feature_columns]


def get_regime(values):
    return pd.cut(
        values,
        bins=[-np.inf, 30, 60, 90, np.inf],
        labels=["Below 30", "30-60", "60-90", "90+"],
        right=False
    )


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def main():

    print("\n==========================================")
    print(" AEROCAST AI - REGIME-AWARE HYBRID")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target_time"] = (
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    df["current_pm25"] = df["PM25_lag_1h"]

    # Chronological validation split
    validation_train = df[
        df["target_time"] < "2018-08-01"
    ].copy()

    validation = df[
        (df["target_time"] >= "2018-08-01") &
        (df["target_time"] < "2018-10-01")
    ].copy()

    # Final pre-winter training and winter testing
    final_train = df[
        df["target_time"] < "2018-10-01"
    ].copy()

    winter_test = df[
        (df["target_time"] >= "2018-10-01") &
        (df["target_time"] < "2019-02-01")
    ].copy()

    print("\nDATA SPLIT")
    print("------------------------------------------")
    print("Validation training:", len(validation_train))
    print("Validation:", len(validation))
    print("Final training:", len(final_train))
    print("Winter test:", len(winter_test))

    # Prepare consistent features
    combined = pd.concat(
        [validation_train, validation, final_train, winter_test],
        ignore_index=True
    )

    X_all = prepare_features(combined)

    n1 = len(validation_train)
    n2 = len(validation)
    n3 = len(final_train)

    X_val_train = X_all.iloc[:n1].copy()
    X_validation = X_all.iloc[n1:n1+n2].copy()

    X_final_train = X_all.iloc[n1+n2:n1+n2+n3].copy()
    X_winter = X_all.iloc[n1+n2+n3:].copy()

    # ------------------------------------------------
    # VALIDATION MODEL
    # ------------------------------------------------

    print("\nTraining validation residual model...")

    y_val_train = (
        validation_train["target_next_hour"]
        - validation_train["current_pm25"]
    )

    imputer_val = SimpleImputer(strategy="median")

    X_val_train = imputer_val.fit_transform(X_val_train)
    X_validation = imputer_val.transform(X_validation)

    validation_model = XGBRegressor(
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

    validation_model.fit(X_val_train, y_val_train)

    validation_delta = validation_model.predict(X_validation)

    actual_val = validation["target_next_hour"].to_numpy()
    current_val = validation["current_pm25"].to_numpy()

    validation["regime"] = get_regime(
        validation["current_pm25"]
    ).astype(str)

    validation["predicted_delta"] = validation_delta

    validation["persistence"] = current_val

    # ------------------------------------------------
    # GLOBAL ALPHA CHECK
    # ------------------------------------------------

    global_results = []

    for alpha in ALPHA_GRID:

        prediction = current_val + alpha * validation_delta

        global_results.append({
            "alpha": alpha,
            "MAE": mean_absolute_error(actual_val, prediction)
        })

    global_best = min(
        global_results,
        key=lambda x: x["MAE"]
    )

    print("\nGLOBAL VALIDATION ALPHA")
    print("------------------------------------------")
    print("Best alpha:", global_best["alpha"])
    print("Best MAE:", round(global_best["MAE"], 4))

    # ------------------------------------------------
    # REGIME-SPECIFIC ALPHA SEARCH
    # ------------------------------------------------

    print("\nREGIME-SPECIFIC ALPHA SEARCH")
    print("------------------------------------------")

    selected_alphas = {}
    calibration_rows = []

    regimes = ["Below 30", "30-60", "60-90"]

    for regime in regimes:

        subset = validation[
            validation["regime"] == regime
        ]

        actual = subset["target_next_hour"].to_numpy()
        current = subset["current_pm25"].to_numpy()
        delta = subset["predicted_delta"].to_numpy()

        best_alpha = None
        best_mae = float("inf")

        for alpha in ALPHA_GRID:

            prediction = current + alpha * delta

            mae = mean_absolute_error(
                actual,
                prediction
            )

            if mae < best_mae:
                best_mae = mae
                best_alpha = alpha

        selected_alphas[regime] = best_alpha

        print(
            f"{regime:10s} | "
            f"Records: {len(subset):4d} | "
            f"Alpha: {best_alpha:.2f} | "
            f"MAE: {best_mae:.4f}"
        )

        calibration_rows.append({
            "regime": regime,
            "records": len(subset),
            "selected_alpha": best_alpha,
            "validation_MAE": best_mae
        })

    selected_alphas["90+"] = GLOBAL_ALPHA

    print("\nFINAL CALIBRATION RULES")
    print("------------------------------------------")

    for regime, alpha in selected_alphas.items():
        print(f"{regime:10s} -> alpha = {alpha:.2f}")

    # ------------------------------------------------
    # FINAL RESIDUAL MODEL
    # ------------------------------------------------

    print("\nTraining final residual model...")

    y_final_train = (
        final_train["target_next_hour"]
        - final_train["current_pm25"]
    )

    imputer_final = SimpleImputer(strategy="median")

    X_final_train = imputer_final.fit_transform(
        X_final_train
    )

    X_winter = imputer_final.transform(X_winter)

    final_model = XGBRegressor(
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

    final_model.fit(X_final_train, y_final_train)

    predicted_delta = final_model.predict(X_winter)

    actual = winter_test["target_next_hour"].to_numpy()
    current = winter_test["current_pm25"].to_numpy()

    winter_regimes = get_regime(
        winter_test["current_pm25"]
    ).astype(str).to_numpy()

    # Persistence
    persistence = current

    # Residual XGBoost
    residual_prediction = current + predicted_delta

    # Previously validated global hybrid
    global_hybrid = current + GLOBAL_ALPHA * predicted_delta

    # Regime-aware hybrid
    alpha_values = np.array([
        selected_alphas[regime]
        for regime in winter_regimes
    ])

    regime_hybrid = current + alpha_values * predicted_delta

    predictions = {
        "Persistence": persistence,
        "Residual_XGBoost": residual_prediction,
        "Global_Hybrid": global_hybrid,
        "Regime_Aware_Hybrid": regime_hybrid
    }

    # ------------------------------------------------
    # OVERALL RESULTS
    # ------------------------------------------------

    print("\n==========================================")
    print(" WINTER TEST RESULTS")
    print("==========================================")

    report_rows = []

    for name, prediction in predictions.items():

        metrics = calculate_metrics(
            actual,
            prediction
        )

        print(f"\n{name}")
        print("------------------------------------------")
        print("MAE:", round(metrics["MAE"], 4))
        print("RMSE:", round(metrics["RMSE"], 4))
        print("R2:", round(metrics["R2"], 4))

        report_rows.append({
            "Model": name,
            **metrics
        })

    # ------------------------------------------------
    # PERFORMANCE BY ACTUAL POLLUTION LEVEL
    # ------------------------------------------------

    print("\n==========================================")
    print(" PERFORMANCE BY ACTUAL POLLUTION LEVEL")
    print("==========================================")

    actual_regimes = get_regime(actual).astype(str)

    comparison_rows = []

    for regime in ["Below 30", "30-60", "60-90", "90+"]:

        mask = actual_regimes == regime

        if mask.sum() == 0:
            continue

        print(
            f"\n{regime} | Records: {mask.sum()}"
        )

        row = {
            "Actual_Regime": regime,
            "Records": int(mask.sum())
        }

        for name, prediction in predictions.items():

            mae = mean_absolute_error(
                actual[mask],
                prediction[mask]
            )

            row[name + "_MAE"] = mae

            print(f"{name} MAE: {mae:.4f}")

        comparison_rows.append(row)

    # ------------------------------------------------
    # SAVE REPORTS
    # ------------------------------------------------

    os.makedirs("reports", exist_ok=True)

    pd.DataFrame(report_rows).to_csv(
        REPORT_PATH,
        index=False
    )

    pd.DataFrame(comparison_rows).to_csv(
        REGIME_PATH,
        index=False
    )

    pd.DataFrame(calibration_rows).to_csv(
        "reports/regime_alpha_calibration.csv",
        index=False
    )

    print("\n==========================================")
    print(" REGIME-AWARE EXPERIMENT COMPLETE")
    print("==========================================")

    print("Saved:", REPORT_PATH)
    print("Saved:", REGIME_PATH)
    print("Saved: reports/regime_alpha_calibration.csv")


if __name__ == "__main__":
    main()
