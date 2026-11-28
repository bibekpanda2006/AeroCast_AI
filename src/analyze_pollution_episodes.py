
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
REPORT_DIR = ROOT / "reports"

EPISODE_OUTPUT = REPORT_DIR / "pollution_episodes.csv"
SUMMARY_OUTPUT = REPORT_DIR / "pollution_episode_summary.csv"

THRESHOLD = 60.0
MIN_VALID_HOURS = 24
MIN_EPISODE_HOURS = 6

print("\n" + "=" * 68)
print(" AEROCAST AI - FINAL POLLUTION EPISODE ANALYSIS")
print("=" * 68)

df = pd.read_csv(DATA_PATH)

required = ["timestamp", "station", "PM25_lag_1h"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["PM25_lag_1h"] = pd.to_numeric(
    df["PM25_lag_1h"], errors="coerce"
)

df = df.dropna(subset=required)
df = df.sort_values(["station", "timestamp"])

episodes = []
summaries = []

for station, group in df.groupby("station"):

    group = group.sort_values("timestamp").copy()
    group = group.set_index("timestamp")

    # Require a complete 24-observation rolling window.
    group["rolling_24h"] = group["PM25_lag_1h"].rolling(
        window="24h",
        min_periods=MIN_VALID_HOURS
    ).mean()

    group["elevated"] = group["rolling_24h"] >= THRESHOLD

    previous_elevated = group["elevated"].shift(
        1, fill_value=False
    )

    time_gap = group.index.to_series().diff()
    missing_hour_gap = time_gap.gt(pd.Timedelta(hours=1))

    new_episode = group["elevated"] & (
        ~previous_elevated | missing_hour_gap
    )

    group["episode_id"] = new_episode.cumsum()

    elevated_rows = group[group["elevated"]]
    station_episodes = []

    for episode_id, episode in elevated_rows.groupby("episode_id"):

        duration = len(episode)

        if duration < MIN_EPISODE_HOURS:
            continue

        start = episode.index.min()
        end = episode.index.max()

        hourly_values = group.loc[
            start:end, "PM25_lag_1h"
        ]

        record = {
            "station": station,
            "start_time": start,
            "end_time": end,
            "duration_hours": duration,
            "average_rolling_24h": round(
                episode["rolling_24h"].mean(), 2
            ),
            "peak_rolling_24h": round(
                episode["rolling_24h"].max(), 2
            ),
            "maximum_hourly_pm25": round(
                hourly_values.max(), 2
            )
        }

        episodes.append(record)
        station_episodes.append(record)

    valid_hours = int(group["rolling_24h"].notna().sum())
    elevated_hours = int(group["elevated"].sum())

    longest_episode = max(
        [e["duration_hours"] for e in station_episodes],
        default=0
    )

    elevated_values = group.loc[
        group["elevated"], "rolling_24h"
    ]

    summaries.append({
        "station": station,
        "valid_rolling_hours": valid_hours,
        "elevated_hours": elevated_hours,
        "elevated_percentage": round(
            elevated_hours / valid_hours * 100, 2
        ) if valid_hours else 0,
        "qualifying_episode_count": len(station_episodes),
        "longest_episode_hours": longest_episode,
        "mean_elevated_rolling_pm25": round(
            elevated_values.mean(), 2
        ) if not elevated_values.empty else None,
        "peak_rolling_pm25": round(
            elevated_values.max(), 2
        ) if not elevated_values.empty else None
    })

    print(
        f"\n{station}: "
        f"{len(station_episodes)} qualifying episodes"
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)

episode_df = pd.DataFrame(episodes)
summary_df = pd.DataFrame(summaries)

if not episode_df.empty:
    episode_df = episode_df.sort_values(
        ["station", "start_time"]
    )

episode_df.to_csv(EPISODE_OUTPUT, index=False)
summary_df.to_csv(SUMMARY_OUTPUT, index=False)

print("\n" + "-" * 68)
print("STATION SUMMARY")
print("-" * 68)

print(summary_df.to_string(index=False))

print("\n" + "-" * 68)
print("OVERALL RESULTS")
print("-" * 68)

print(f"Stations analyzed: {len(summary_df)}")
print(f"Total qualifying episodes: {len(episode_df)}")
print(
    "Total elevated hours:",
    int(summary_df["elevated_hours"].sum())
)

print("\nTop 10 episodes by peak rolling PM2.5:")

if not episode_df.empty:
    print(
        episode_df.nlargest(
            10, "peak_rolling_24h"
        ).to_string(index=False)
    )

print("\nSaved reports:")
print(EPISODE_OUTPUT)
print(SUMMARY_OUTPUT)

print("\nFinal episode analysis completed.")
