
import pandas as pd

df = pd.read_csv("data/processed/feature_dataset.csv")

print("\n===== STATION-WISE DATA QUALITY =====")

# Wind speed
print("\n1. WIND SPEED SUMMARY")

print(
    df.groupby("station")["WS"].agg(
        ["count", "mean", "median", "min", "max", "std"]
    ).round(2)
)

print("\nWind speed above 10:")
print(
    df[df["WS"] > 10]
    .groupby("station")
    .size()
    .rename("count")
)

# Pressure
print("\n2. PRESSURE SUMMARY")

print(
    df.groupby("station")["BP"].agg(
        ["mean", "median", "min", "max", "std"]
    ).round(2)
)

# Solar radiation
print("\n3. SOLAR RADIATION SUMMARY")

print(
    df.groupby("station")["SR"].agg(
        ["mean", "median", "min", "max", "std"]
    ).round(2)
)

# PM2.5
print("\n4. EXTREME PM2.5 COUNTS")

print(
    df[df["PM2.5"] > 500]
    .groupby("station")
    .size()
    .rename("readings_above_500")
)

print("\n===== CHECK COMPLETE =====")
