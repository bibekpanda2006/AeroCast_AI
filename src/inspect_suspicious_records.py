
import pandas as pd

df = pd.read_csv("data/processed/feature_dataset.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["station", "timestamp"])

# Previous and next hourly readings
for col in ["WS", "BP", "PM2.5"]:
    df[f"{col}_previous"] = df.groupby("station")[col].shift(1)
    df[f"{col}_next"] = df.groupby("station")[col].shift(-1)

print("\n===== 1. HIGH WIND SPEED RECORDS =====")

wind = df[df["WS"] > 10]

print(
    wind[
        [
            "station", "timestamp",
            "WS_previous", "WS", "WS_next",
            "WD", "AT", "PM2.5"
        ]
    ].head(20).to_string(index=False)
)

print("\n===== 2. VERY LOW PRESSURE RECORDS =====")

pressure = df[df["BP"] < 900]

print(
    pressure[
        [
            "station", "timestamp",
            "BP_previous", "BP", "BP_next",
            "AT", "WS"
        ]
    ].to_string(index=False)
)

print("\n===== 3. EXTREME PM2.5 RECORDS =====")

pollution = df[df["PM2.5"] > 500]

print(
    pollution[
        [
            "station", "timestamp",
            "PM2.5_previous", "PM2.5", "PM2.5_next",
            "AT", "RH", "WS"
        ]
    ].head(20).to_string(index=False)
)

print("\n===== INSPECTION COMPLETE =====")
