
import pandas as pd

FILE_PATH = "data/processed/feature_dataset.csv"

df = pd.read_csv(FILE_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(["station", "timestamp"])

print("\n===== AEROCAST AI DATA VALIDATION =====")

# Check timestamp gaps within each station
df["time_difference"] = (
    df.groupby("station")["timestamp"].diff()
)

print("\nTimestamp gap distribution:")
print(df["time_difference"].value_counts().head(10))

# Check whether target corresponds to exactly one hour later
df["next_timestamp"] = (
    df.groupby("station")["timestamp"].shift(-1)
)

df["target_gap"] = (
    df["next_timestamp"] - df["timestamp"]
)

print("\nTarget horizon distribution:")
print(df["target_gap"].value_counts().head(10))

valid = df["target_gap"] == pd.Timedelta(hours=1)

print("\nExactly one-hour target rows:", valid.sum())
print("Other target horizon rows:", (~valid & df["target_gap"].notna()).sum())

# Check extreme PM2.5 values
print("\nHighest current PM2.5 readings:")
print(
    df.nlargest(10, "PM2.5")[
        ["station", "timestamp", "PM2.5", "target_next_hour"]
    ].to_string(index=False)
)

print("\n===== VALIDATION COMPLETE =====")
