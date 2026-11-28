
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# AEROCAST AI - POLLUTION DISTRIBUTION STUDY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_dataset.csv"
)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_next_hour"

BINS = [-np.inf, 30, 60, 90, 120, 250, np.inf]

LABELS = [
    "Below 30",
    "30-60",
    "60-90",
    "90-120",
    "120-250",
    "Above 250"
]


print("\n==========================================")
print(" AEROCAST AI - POLLUTION DISTRIBUTION")
print("==========================================")


# ==========================================
# 1. LOAD DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET], errors="coerce"
)

df = df.dropna(
    subset=["timestamp", TARGET, "station"]
).copy()

df = df.sort_values("timestamp").reset_index(drop=True)


# ==========================================
# 2. RECREATE CHRONOLOGICAL SPLIT
# ==========================================

unique_times = np.sort(df["timestamp"].unique())

split_index = int(len(unique_times) * 0.80)

split_index = min(
    max(split_index, 1),
    len(unique_times) - 1
)

cutoff = pd.Timestamp(unique_times[split_index])

train_df = df[df["timestamp"] < cutoff].copy()
test_df = df[df["timestamp"] >= cutoff].copy()

print("\nTraining cutoff:", cutoff)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))


# ==========================================
# 3. ASSIGN POLLUTION RANGES
# ==========================================

train_df["PM25_Range"] = pd.cut(
    train_df[TARGET],
    bins=BINS,
    labels=LABELS,
    right=True
)

test_df["PM25_Range"] = pd.cut(
    test_df[TARGET],
    bins=BINS,
    labels=LABELS,
    right=True
)


# ==========================================
# 4. COMPARE TRAINING AND TEST DISTRIBUTION
# ==========================================

train_counts = (
    train_df["PM25_Range"]
    .value_counts(sort=False)
)

test_counts = (
    test_df["PM25_Range"]
    .value_counts(sort=False)
)

distribution = pd.DataFrame({
    "PM2.5 Range": LABELS,
    "Training Records": train_counts.reindex(
        LABELS, fill_value=0
    ).values,
    "Testing Records": test_counts.reindex(
        LABELS, fill_value=0
    ).values
})

distribution["Training %"] = (
    distribution["Training Records"]
    / len(train_df) * 100
)

distribution["Testing %"] = (
    distribution["Testing Records"]
    / len(test_df) * 100
)

print("\n------------------------------------------")
print("TRAINING VS TESTING POLLUTION DISTRIBUTION")
print("------------------------------------------")

print(
    distribution.round(2).to_string(index=False)
)


# ==========================================
# 5. EXTREME POLLUTION COUNTS
# ==========================================

print("\n------------------------------------------")
print("HIGH POLLUTION OBSERVATIONS")
print("------------------------------------------")

for threshold in [90, 120, 250, 500]:

    train_count = (
        train_df[TARGET] > threshold
    ).sum()

    test_count = (
        test_df[TARGET] > threshold
    ).sum()

    print(
        f"PM2.5 > {threshold}: "
        f"Train={train_count}, Test={test_count}"
    )


# ==========================================
# 6. STATION-WISE HIGH POLLUTION COUNTS
# ==========================================

print("\n------------------------------------------")
print("HIGH POLLUTION BY STATION")
print("------------------------------------------")

station_results = []

for station in sorted(df["station"].unique()):

    train_station = train_df[
        train_df["station"] == station
    ]

    test_station = test_df[
        test_df["station"] == station
    ]

    station_results.append({
        "Station": station,
        "Train Records": len(train_station),
        "Test Records": len(test_station),
        "Train > 90": int(
            (train_station[TARGET] > 90).sum()
        ),
        "Test > 90": int(
            (test_station[TARGET] > 90).sum()
        ),
        "Train > 120": int(
            (train_station[TARGET] > 120).sum()
        ),
        "Test > 120": int(
            (test_station[TARGET] > 120).sum()
        ),
        "Train > 250": int(
            (train_station[TARGET] > 250).sum()
        ),
        "Test > 250": int(
            (test_station[TARGET] > 250).sum()
        )
    })

station_df = pd.DataFrame(station_results)

print(station_df.to_string(index=False))


# ==========================================
# 7. TARGET STATISTICS
# ==========================================

print("\n------------------------------------------")
print("TARGET STATISTICS")
print("------------------------------------------")

for name, part in [
    ("Training", train_df),
    ("Testing", test_df)
]:

    print(f"\n{name}:")

    print(
        part[TARGET].describe(
            percentiles=[0.5, 0.9, 0.95, 0.99]
        ).round(3).to_string()
    )


# ==========================================
# 8. SAVE REPORTS
# ==========================================

distribution_path = (
    REPORT_DIR / "pollution_distribution.csv"
)

station_path = (
    REPORT_DIR / "high_pollution_by_station.csv"
)

distribution.to_csv(
    distribution_path,
    index=False
)

station_df.to_csv(
    station_path,
    index=False
)

print("\n==========================================")
print(" DISTRIBUTION ANALYSIS COMPLETE")
print("==========================================")

print("Saved:", distribution_path)
print("Saved:", station_path)
