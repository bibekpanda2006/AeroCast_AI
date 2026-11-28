
import os
import numpy as np
import pandas as pd

DATA_PATH = "data/processed/feature_dataset.csv"

print("\n==========================================")
print(" AEROCAST AI - EXTREME EPISODE ANALYSIS")
print("==========================================")

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["target_time"] = (
    df["timestamp"] + pd.Timedelta(hours=1)
)

# Winter period: October 2018 to January 2019
winter = df[
    (df["target_time"] >= "2018-10-01") &
    (df["target_time"] < "2019-02-01")
].copy()

winter = winter.sort_values(
    ["station", "target_time"]
).reset_index(drop=True)

# Previous and next-hour PM2.5
winter["current_pm25"] = winter["PM25_lag_1h"]
winter["next_pm25"] = winter["target_next_hour"]

# Hourly change
winter["pm25_change"] = (
    winter["next_pm25"] - winter["current_pm25"]
)

# Percentage change (avoid division by zero)
winter["percentage_change"] = np.where(
    winter["current_pm25"] > 0,
    winter["pm25_change"] / winter["current_pm25"] * 100,
    np.nan
)

print("\nWINTER DATASET")
print("------------------------------------------")
print("Records:", len(winter))
print("Stations:", winter["station"].nunique())
print("Start:", winter["target_time"].min())
print("End:", winter["target_time"].max())

# ------------------------------------------------
# 1. POLLUTION THRESHOLD DISTRIBUTION
# ------------------------------------------------

print("\n1. POLLUTION THRESHOLD DISTRIBUTION")
print("------------------------------------------")

thresholds = [120, 250, 500]

for threshold in thresholds:

    count = int(
        (winter["next_pm25"] >= threshold).sum()
    )

    percentage = count / len(winter) * 100

    print(
        f"PM2.5 >= {threshold}: "
        f"{count} records ({percentage:.2f}%)"
    )

# ------------------------------------------------
# 2. CONCENTRATION TRANSITIONS
# ------------------------------------------------

print("\n2. CONCENTRATION TRANSITIONS")
print("------------------------------------------")

bins = [-np.inf, 30, 60, 90, 120, 250, 500, np.inf]

labels = [
    "Below 30",
    "30-60",
    "60-90",
    "90-120",
    "120-250",
    "250-500",
    "Above 500"
]

winter["current_regime"] = pd.cut(
    winter["current_pm25"],
    bins=bins,
    labels=labels,
    right=False
)

winter["next_regime"] = pd.cut(
    winter["next_pm25"],
    bins=bins,
    labels=labels,
    right=False
)

transition = pd.crosstab(
    winter["current_regime"],
    winter["next_regime"]
)

print(transition.to_string())

# ------------------------------------------------
# 3. RISING POLLUTION EVENTS
# ------------------------------------------------

print("\n3. RISING POLLUTION EVENTS")
print("------------------------------------------")

for threshold in [120, 250, 500]:

    rising = winter[
        (winter["current_pm25"] < threshold) &
        (winter["next_pm25"] >= threshold)
    ]

    print(
        f"Crossings of {threshold}: "
        f"{len(rising)} events"
    )

# ------------------------------------------------
# 4. HOURLY INCREASE DISTRIBUTION
# ------------------------------------------------

print("\n4. HOURLY INCREASE DISTRIBUTION")
print("------------------------------------------")

print(
    winter["pm25_change"].describe(
        percentiles=[0.50, 0.90, 0.95, 0.99]
    ).round(2).to_string()
)

for increase in [20, 50, 100, 200]:

    count = int(
        (winter["pm25_change"] >= increase).sum()
    )

    print(
        f"Hourly increase >= {increase}: {count} records"
    )

# ------------------------------------------------
# 5. STATION-WISE EXTREME POLLUTION
# ------------------------------------------------

print("\n5. STATION-WISE EXTREME POLLUTION")
print("------------------------------------------")

station_summary = winter.groupby(
    "station"
).agg(
    records=("next_pm25", "count"),
    mean_pm25=("next_pm25", "mean"),
    maximum_pm25=("next_pm25", "max"),
    above_120=("next_pm25", lambda x: (x >= 120).sum()),
    above_250=("next_pm25", lambda x: (x >= 250).sum()),
    above_500=("next_pm25", lambda x: (x >= 500).sum())
)

print(station_summary.round(2).to_string())

# ------------------------------------------------
# 6. EPISODE DURATION
# ------------------------------------------------

print("\n6. EPISODE DURATION")
print("------------------------------------------")

for threshold in [120, 250, 500]:

    durations = []

    for station, group in winter.groupby("station"):

        group = group.sort_values("target_time")

        active = group["next_pm25"] >= threshold

        # Identify continuous hourly runs
        run_id = (
            (~active)
            .groupby((~active).cumsum())
            .cumsum()
        )

        # Simpler episode identification
        episode_id = (
            active.ne(active.shift(fill_value=False))
            .cumsum()
        )

        episodes = group[active].copy()
        episodes["episode_id"] = episode_id[active].values

        for _, episode in episodes.groupby("episode_id"):

            # Avoid counting a run as continuous across a time gap
            times = episode["target_time"].sort_values()

            if len(times) == 0:
                continue

            gaps = times.diff().dropna()

            segment_count = int(
                (gaps != pd.Timedelta(hours=1)).sum()
            ) + 1

            durations.extend(
                [1] * segment_count
            ) if segment_count > 1 else durations.append(len(times))

    if durations:
        print(
            f"Threshold >= {threshold}: "
            f"Episodes: {len(durations)}, "
            f"Mean duration: {np.mean(durations):.2f} hours, "
            f"Maximum duration: {np.max(durations)} hours"
        )

# ------------------------------------------------
# SAVE OUTPUT
# ------------------------------------------------

os.makedirs("reports", exist_ok=True)

station_summary.to_csv(
    "reports/winter_extreme_station_summary.csv"
)

transition.to_csv(
    "reports/winter_pollution_transition_matrix.csv"
)

print("\n==========================================")
print(" EXTREME EPISODE ANALYSIS COMPLETE")
print("==========================================")

print("Saved:")
print("reports/winter_extreme_station_summary.csv")
print("reports/winter_pollution_transition_matrix.csv")
