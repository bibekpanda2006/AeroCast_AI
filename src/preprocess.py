
from pathlib import Path
import pandas as pd

# ==========================================
# AEROCAST AI - DATA PREPROCESSING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw" / "air_quality"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Six monitoring stations
STATIONS = {
    "AshokVihar_Hourly.csv": "Ashok Vihar",
    "DCStadium_Hourly.csv": "DC Stadium",
    "DwarkaSec8_Hourly.csv": "Dwarka Sector 8",
    "Najafgarh_Hourly.csv": "Najafgarh",
    "NehruNagar_Hourly.csv": "Nehru Nagar",
    "Okhla_Hourly.csv": "Okhla"
}

all_data = []
report = []

print("\n======================================")
print("       AEROCAST AI PREPROCESSING")
print("======================================")

# ==========================================
# 1. READ AND PROCESS EACH STATION
# ==========================================

for filename, station_name in STATIONS.items():

    file_path = RAW_DIR / filename

    print(f"\nProcessing: {station_name}")

    if not file_path.exists():
        print("WARNING: File not found:", filename)
        continue

    df = pd.read_csv(file_path)

    original_rows = len(df)

    # Remove unnecessary index columns
    df = df.loc[
        :,
        ~df.columns.str.contains("^Unnamed")
    ].copy()

    # Standardise column names
    df.columns = df.columns.str.strip()

    # Convert measurement columns to numeric
    date_columns = ["year", "month", "day", "hour"]

    for column in df.columns:
        if column not in date_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # ======================================
    # 2. CREATE TIMESTAMP
    # ======================================

    df["timestamp"] = pd.to_datetime(
        {
            "year": df["year"],
            "month": df["month"],
            "day": df["day"],
            "hour": df["hour"]
        },
        errors="coerce"
    )

    invalid_dates = df["timestamp"].isna().sum()

    # Remove rows with invalid dates
    df = df.dropna(subset=["timestamp"]).copy()

    # ======================================
    # 3. ADD STATION IDENTIFICATION
    # ======================================

    df["station"] = station_name

    # ======================================
    # 4. REMOVE DUPLICATE RECORDS
    # ======================================

    duplicates = df.duplicated(
        subset=["station", "timestamp"]
    ).sum()

    df = df.drop_duplicates(
        subset=["station", "timestamp"],
        keep="first"
    )

    # ======================================
    # 5. VALIDATE PM2.5 TARGET
    # ======================================

    # PM2.5 cannot be negative.
    invalid_pm25 = (
        df["PM2.5"].notna() &
        (df["PM2.5"] < 0)
    ).sum()

    df.loc[df["PM2.5"] < 0, "PM2.5"] = float("nan")

    # Keep only records with a valid PM2.5 target.
    missing_target = df["PM2.5"].isna().sum()

    df = df.dropna(subset=["PM2.5"]).copy()

    # Sort chronologically
    df = df.sort_values("timestamp")

    # Record preprocessing statistics
    report.append({
        "Station": station_name,
        "Original Rows": original_rows,
        "Invalid Dates": invalid_dates,
        "Duplicate Records": duplicates,
        "Invalid PM2.5": invalid_pm25,
        "Missing PM2.5 Removed": missing_target,
        "Final Rows": len(df)
    })

    print("Original rows:", original_rows)
    print("Invalid dates:", invalid_dates)
    print("Duplicates:", duplicates)
    print("Invalid PM2.5:", invalid_pm25)
    print("Final rows:", len(df))

    all_data.append(df)

# ==========================================
# 6. COMBINE ALL STATIONS
# ==========================================

if not all_data:
    raise FileNotFoundError(
        "No station CSV files were successfully loaded. "
        "Check data/raw/air_quality/"
    )

combined = pd.concat(
    all_data,
    ignore_index=True
)

combined = combined.sort_values(
    ["timestamp", "station"]
).reset_index(drop=True)

# ==========================================
# 7. SAVE COMBINED DATA
# ==========================================

combined_path = (
    PROCESSED_DIR / "cleaned_air_quality.csv"
)

combined.to_csv(
    combined_path,
    index=False
)

# ==========================================
# 8. GENERATE PREPROCESSING REPORT
# ==========================================

report_df = pd.DataFrame(report)

report_path = (
    PROCESSED_DIR / "preprocessing_report.csv"
)

report_df.to_csv(
    report_path,
    index=False
)

print("\n======================================")
print("       PREPROCESSING COMPLETE")
print("======================================")

print("\nStation summary:")
print(report_df.to_string(index=False))

print("\nCombined dataset shape:", combined.shape)

print("\nDate range:")
print("Start:", combined["timestamp"].min())
print("End:", combined["timestamp"].max())

print("\nRemaining missing values:")
print(combined.isna().sum().to_string())

print("\nSaved files:")
print(combined_path)
print(report_path)

print("\nAEROCAST AI DATA PREPARATION FINISHED!")
