
from flask import Flask, render_template, jsonify, request
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "hybrid_residual_model.pkl"
DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"

EPISODE_PATH = ROOT / "reports" / "pollution_episodes.csv"
EPISODE_SUMMARY_PATH = ROOT / "reports" / "pollution_episode_summary.csv"

POLLUTION_THRESHOLD = 60.0

# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
imputer = artifact["imputer"]
FEATURE_COLUMNS = artifact["feature_columns"]
NUMERIC_FEATURES = artifact["numeric_features"]
ALPHA = float(artifact["alpha"])

df = pd.read_csv(DATA_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["station", "timestamp"]
).reset_index(drop=True)

STATIONS = sorted(
    df["station"].dropna().unique().tolist()
)

# Load pollution episode reports.

episodes_df = pd.read_csv(EPISODE_PATH)
episode_summary_df = pd.read_csv(EPISODE_SUMMARY_PATH)

episodes_df["start_time"] = pd.to_datetime(
    episodes_df["start_time"]
)

episodes_df["end_time"] = pd.to_datetime(
    episodes_df["end_time"]
)

print("AeroCast AI hybrid model loaded.")
print("Historical records:", len(df))
print("Stations:", len(STATIONS))
print("Calibration alpha:", ALPHA)
print("Pollution episodes:", len(episodes_df))


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def error_response(message, status=400):
    return jsonify({"error": message}), status


def get_station_data(station):

    if not station:
        return None

    if station not in STATIONS:
        return None

    return df[df["station"] == station].copy()


# --------------------------------------------------
# DASHBOARD ROUTES
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


# --------------------------------------------------
# API 1: AVAILABLE STATIONS
# --------------------------------------------------

@app.route("/api/stations")
def get_stations():

    return jsonify({
        "stations": STATIONS,
        "station_count": len(STATIONS),
        "data_type": "Historical research dataset"
    })


# --------------------------------------------------
# API 2: STATION OBSERVATION RANGE
# --------------------------------------------------

@app.route("/api/observations")
def get_observations():

    station = request.args.get("station")
    station_data = get_station_data(station)

    if station_data is None:
        return error_response(
            "Valid station is required.", 400
        )

    return jsonify({
        "station": station,
        "first_observation": station_data["timestamp"].min().isoformat(),
        "last_observation": station_data["timestamp"].max().isoformat(),
        "available_records": int(len(station_data))
    })


# --------------------------------------------------
# API 3: MULTI-STATION SUMMARY
# --------------------------------------------------

@app.route("/api/station-summary")
def station_summary():

    results = []

    for station in STATIONS:

        station_data = df[df["station"] == station]

        latest = station_data.iloc[-1]
        values = station_data["PM25_lag_1h"].dropna()

        results.append({
            "station": station,
            "latest_pm25": round(float(latest["PM25_lag_1h"]), 2),
            "latest_observation": latest["timestamp"].isoformat(),
            "mean_pm25": round(float(values.mean()), 2),
            "max_pm25": round(float(values.max()), 2),
            "min_pm25": round(float(values.min()), 2),
            "records": int(len(station_data))
        })

    return jsonify({
        "stations": results,
        "station_count": len(results),
        "measurement": "PM2.5",
        "unit": "µg/m³",
        "data_type": "Historical research dataset",
        "disclaimer": (
            "Latest values are historical observations, "
            "not live measurements."
        )
    })


# --------------------------------------------------
# API 4: HISTORICAL PM2.5 TIME SERIES
# --------------------------------------------------

@app.route("/api/history")
def historical_data():

    station = request.args.get("station")
    station_data = get_station_data(station)

    if station_data is None:
        return error_response(
            "Valid station is required.", 400
        )

    start = request.args.get("start")
    end = request.args.get("end")

    try:

        if start:
            start_time = pd.to_datetime(start)
            station_data = station_data[
                station_data["timestamp"] >= start_time
            ]

        if end:
            end_time = pd.to_datetime(end)
            station_data = station_data[
                station_data["timestamp"] <= end_time
            ]

    except (ValueError, TypeError):
        return error_response("Invalid date range.", 400)

    if station_data.empty:
        return error_response(
            "No historical records found for this period.",
            404
        )

    try:
        max_points = int(
            request.args.get("limit", 300)
        )
    except ValueError:
        return error_response(
            "Limit must be an integer.", 400
        )

    max_points = max(10, min(max_points, 1000))

    if len(station_data) > max_points:

        indices = np.linspace(
            0,
            len(station_data) - 1,
            max_points,
            dtype=int
        )

        station_data = station_data.iloc[indices]

    records = []

    for _, row in station_data.iterrows():

        records.append({
            "timestamp": row["timestamp"].isoformat(),
            "pm25": round(float(row["PM25_lag_1h"]), 2)
        })

    return jsonify({
        "station": station,
        "measurement": "PM2.5",
        "unit": "µg/m³",
        "records": records,
        "returned_records": len(records),
        "data_type": "Historical research dataset"
    })


# --------------------------------------------------
# API 5: MODEL INFORMATION
# --------------------------------------------------

@app.route("/api/model-info")
def model_info():

    return jsonify({
        "project": "AeroCast AI",
        "model": "Calibrated Residual XGBoost",
        "model_type": (
            "Residual regression with calibrated "
            "persistence hybrid"
        ),
        "forecast_horizon": "1 hour",
        "calibration_alpha": ALPHA,
        "feature_count": len(FEATURE_COLUMNS),
        "training_records": artifact.get("training_records"),
        "training_end": artifact.get("training_end"),
        "stations": STATIONS,
        "dataset_records": len(df),
        "dataset_start": df["timestamp"].min().isoformat(),
        "dataset_end": df["timestamp"].max().isoformat(),
        "data_type": "Historical research dataset"
    })


# --------------------------------------------------
# API 6: ONE-HOUR HYBRID FORECAST
# --------------------------------------------------

@app.route("/api/forecast")
def forecast():

    station = request.args.get("station")
    timestamp_input = request.args.get("timestamp")

    if not station or not timestamp_input:
        return error_response(
            "Both station and timestamp are required."
        )

    if station not in STATIONS:
        return error_response("Unknown station.", 404)

    try:
        selected_time = pd.to_datetime(timestamp_input)
    except (ValueError, TypeError):
        return error_response(
            "Invalid timestamp format."
        )

    selected = df[
        (df["station"] == station) &
        (df["timestamp"] == selected_time)
    ]

    if selected.empty:
        return error_response(
            "No matching historical observation was found.",
            404
        )

    row = selected.iloc[[0]].copy()

    X = row[NUMERIC_FEATURES + ["station"]].copy()

    X = pd.get_dummies(
        X,
        columns=["station"],
        dtype=int
    )

    X = X.reindex(
        columns=FEATURE_COLUMNS,
        fill_value=0
    )

    X_ready = imputer.transform(X)

    predicted_residual = float(
        model.predict(X_ready)[0]
    )

    current_pm25 = float(
        row["PM25_lag_1h"].iloc[0]
    )

    predicted_pm25 = max(
        0.0,
        current_pm25 + ALPHA * predicted_residual
    )

    actual_value = row["target_next_hour"].iloc[0]

    actual_next_hour = (
        float(actual_value)
        if pd.notna(actual_value)
        else None
    )

    target_time = selected_time + pd.Timedelta(hours=1)

    return jsonify({
        "project": "AeroCast AI",
        "model": "Calibrated Residual XGBoost",
        "station": station,
        "observation_time": selected_time.isoformat(),
        "forecast_time": target_time.isoformat(),
        "forecast_horizon": "1 hour",
        "current_pm25": round(current_pm25, 2),
        "predicted_pm25": round(predicted_pm25, 2),
        "predicted_residual": round(predicted_residual, 4),
        "actual_next_hour_pm25": (
            round(actual_next_hour, 2)
            if actual_next_hour is not None
            else None
        ),
        "alpha": ALPHA,
        "temperature": round(float(row["AT"].iloc[0]), 2),
        "pressure": round(float(row["BP"].iloc[0]), 2),
        "relative_humidity": round(float(row["RH"].iloc[0]), 2),
        "wind_speed": round(float(row["WS"].iloc[0]), 2),
        "solar_radiation": round(float(row["SR"].iloc[0]), 2),
        "wind_direction": round(float(row["WD"].iloc[0]), 2),
        "data_type": "Historical observation replay",
        "disclaimer": (
            "Research prediction using historical data. "
            "Not a live measurement or official AQI forecast."
        )
    })


# --------------------------------------------------
# API 10: COUNTERFACTUAL WEATHER SIMULATOR
# --------------------------------------------------

@app.route("/api/simulate", methods=["POST"])
def simulate_weather():

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return error_response(
            "A valid JSON request body is required."
        )

    station = payload.get("station")
    timestamp_input = payload.get("timestamp")
    weather = payload.get("weather")

    if not station or not timestamp_input:
        return error_response(
            "Station and timestamp are required."
        )

    if station not in STATIONS:
        return error_response("Unknown station.", 404)

    if not isinstance(weather, dict):
        return error_response(
            "Weather must be provided as a JSON object."
        )

    # Dataset column names and their units.
    weather_fields = {
        "AT": "Temperature",
        "BP": "Pressure",
        "RH": "Relative humidity",
        "WS": "Wind speed",
        "SR": "Solar radiation",
        "WD": "Wind direction"
    }

    # Check that all six weather values are supplied.
    missing_fields = [
        field for field in weather_fields
        if field not in weather
    ]

    if missing_fields:
        return error_response(
            "Missing weather fields: " +
            ", ".join(missing_fields)
        )

    try:
        selected_time = pd.to_datetime(timestamp_input)
    except (ValueError, TypeError):
        return error_response("Invalid timestamp format.")

    selected = df[
        (df["station"] == station) &
        (df["timestamp"] == selected_time)
    ]

    if selected.empty:
        return error_response(
            "No matching historical observation was found.",
            404
        )

    original_row = selected.iloc[[0]].copy()
    scenario_row = original_row.copy()

    # Validate modified weather against the selected
    # station's observed historical range.
    scenario_weather = {}
    observed_ranges = {}

    for field, label in weather_fields.items():

        value = weather[field]

        if isinstance(value, bool):
            return error_response(
                f"{field} must be a numeric value."
            )

        try:
            value = float(value)
        except (ValueError, TypeError):
            return error_response(
                f"{field} must be a numeric value."
            )

        if not np.isfinite(value):
            return error_response(
                f"{field} must be a finite number."
            )

        station_values = df.loc[
            df["station"] == station,
            field
        ].dropna()

        minimum = float(station_values.min())
        maximum = float(station_values.max())

        observed_ranges[field] = {
            "minimum": round(minimum, 3),
            "maximum": round(maximum, 3)
        }

        if value < minimum or value > maximum:
            return error_response(
                f"{label} ({field}) must be between "
                f"{minimum:.3f} and {maximum:.3f} "
                f"for this station."
            )

        scenario_row.loc[:, field] = value
        scenario_weather[field] = value

    # Use exactly the same model preparation and
    # calibrated prediction formula for both cases.
    def calculate_prediction(input_row):

        X = input_row[
            NUMERIC_FEATURES + ["station"]
        ].copy()

        X = pd.get_dummies(
            X,
            columns=["station"],
            dtype=int
        )

        X = X.reindex(
            columns=FEATURE_COLUMNS,
            fill_value=0
        )

        X_ready = imputer.transform(X)

        predicted_residual = float(
            model.predict(X_ready)[0]
        )

        current_pm25 = float(
            input_row["PM25_lag_1h"].iloc[0]
        )

        predicted_pm25 = max(
            0.0,
            current_pm25 + ALPHA * predicted_residual
        )

        return {
            "predicted_residual": predicted_residual,
            "predicted_pm25": predicted_pm25
        }

    baseline = calculate_prediction(original_row)
    scenario = calculate_prediction(scenario_row)

    baseline_pm25 = baseline["predicted_pm25"]
    scenario_pm25 = scenario["predicted_pm25"]

    difference = scenario_pm25 - baseline_pm25

    actual_value = original_row[
        "target_next_hour"
    ].iloc[0]

    actual_next_hour = (
        float(actual_value)
        if pd.notna(actual_value)
        else None
    )

    return jsonify({
        "status": "success",
        "simulation_type": "Model-based counterfactual weather scenario",
        "station": station,
        "observation_time": selected_time.isoformat(),
        "forecast_time": (
            selected_time + pd.Timedelta(hours=1)
        ).isoformat(),

        "baseline": {
            "predicted_pm25": round(baseline_pm25, 2),
            "predicted_residual": round(
                baseline["predicted_residual"], 4
            )
        },

        "scenario": {
            "predicted_pm25": round(scenario_pm25, 2),
            "predicted_residual": round(
                scenario["predicted_residual"], 4
            ),
            "weather": {
                field: round(value, 3)
                for field, value in scenario_weather.items()
            }
        },

        "comparison": {
            "pm25_difference": round(difference, 2),
            "direction": (
                "increase" if difference > 0
                else "decrease" if difference < 0
                else "no change"
            )
        },

        "current_pm25": round(
            float(original_row["PM25_lag_1h"].iloc[0]), 2
        ),

        "actual_next_hour_pm25": (
            round(actual_next_hour, 2)
            if actual_next_hour is not None
            else None
        ),

        "calibration_alpha": ALPHA,
        "weather_observed_ranges": observed_ranges,
        "data_type": "Historical research data",

        "disclaimer": (
            "This is a model-based what-if scenario. "
            "It changes weather inputs while holding other "
            "model inputs constant. It does not establish "
            "causal effects or represent a real weather forecast."
        )
    })

# --------------------------------------------------
# API 7: GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

@app.route("/api/feature-importance")
def feature_importance():

    try:

        model_features = model.feature_importances_

        results = []

        for name, importance in zip(
            FEATURE_COLUMNS, model_features
        ):

            results.append({
                "feature": str(name),
                "importance": round(float(importance), 6),
                "percentage": round(float(importance) * 100, 2)
            })

        results.sort(
            key=lambda item: item["importance"],
            reverse=True
        )

        return jsonify({
            "status": "success",
            "method": "XGBoost feature_importances_",
            "interpretation": (
                "Global model importance, not causal influence "
                "or an individual prediction explanation."
            ),
            "total_features": len(results),
            "features": results
        })

    except Exception as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


# --------------------------------------------------
# API 8: POLLUTION EPISODE SUMMARY
# --------------------------------------------------

@app.route("/api/pollution-summary")
def pollution_summary():

    results = episode_summary_df.to_dict(
        orient="records"
    )

    total_episodes = int(
        episode_summary_df[
            "qualifying_episode_count"
        ].sum()
    )

    total_elevated_hours = int(
        episode_summary_df["elevated_hours"].sum()
    )

    total_valid_hours = int(
        episode_summary_df["valid_rolling_hours"].sum()
    )

    overall_percentage = (
        round(
            total_elevated_hours /
            total_valid_hours * 100,
            2
        )
        if total_valid_hours
        else 0
    )

    return jsonify({
        "status": "success",
        "threshold": POLLUTION_THRESHOLD,
        "unit": "µg/m³",
        "measurement": "24-hour rolling average PM2.5",
        "minimum_episode_hours": 6,
        "station_count": len(results),
        "total_episodes": total_episodes,
        "total_elevated_hours": total_elevated_hours,
        "total_valid_hours": total_valid_hours,
        "overall_elevated_percentage": overall_percentage,
        "stations": results,
        "data_type": "Historical research analysis",
        "disclaimer": (
            "Episodes are identified using a research-defined "
            "threshold and duration. They are not official "
            "pollution alerts or AQI classifications."
        )
    })


# --------------------------------------------------
# API 9: POLLUTION EPISODE DETAILS
# --------------------------------------------------

@app.route("/api/pollution-episodes")
def pollution_episodes():

    station = request.args.get("station")

    selected_episodes = episodes_df.copy()

    if station:

        if station not in STATIONS:
            return error_response(
                "Unknown station.", 404
            )

        selected_episodes = selected_episodes[
            selected_episodes["station"] == station
        ]

    try:
        limit = int(request.args.get("limit", 100))
    except ValueError:
        return error_response(
            "Limit must be an integer.", 400
        )

    limit = max(1, min(limit, 500))

    selected_episodes = selected_episodes.sort_values(
        "start_time",
        ascending=False
    ).head(limit)

    records = []

    for _, row in selected_episodes.iterrows():

        records.append({
            "station": row["station"],
            "start_time": row["start_time"].isoformat(),
            "end_time": row["end_time"].isoformat(),
            "duration_hours": int(row["duration_hours"]),
            "average_rolling_24h": float(
                row["average_rolling_24h"]
            ),
            "peak_rolling_24h": float(
                row["peak_rolling_24h"]
            ),
            "maximum_hourly_pm25": float(
                row["maximum_hourly_pm25"]
            )
        })

    return jsonify({
        "status": "success",
        "station": station if station else "All stations",
        "threshold": POLLUTION_THRESHOLD,
        "unit": "µg/m³",
        "total_matching_episodes": int(
            len(
                episodes_df[
                    episodes_df["station"] == station
                ]
            )
        ) if station else len(episodes_df),
        "returned_episodes": len(records),
        "episodes": records,
        "data_type": "Historical research analysis"
    })


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error": "Requested resource not found."
    }), 404


@app.errorhandler(500)
def server_error(error):

    return jsonify({
        "error": "Internal server error."
    }), 500


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )
