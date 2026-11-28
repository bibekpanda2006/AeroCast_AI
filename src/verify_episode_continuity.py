
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"

THRESHOLD = 60.0

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["PM25_lag_1h"] = pd.to_numeric(
    df["PM25_lag_1h"], errors="coerce"
)

df = df.dropna(
    subset=["timestamp", "station", "PM25_lag_1h"]
)

print("\n" + "=" * 70)
print(" AEROCAST AI - EPISODE CONTINUITY VERIFICATION")
print("=" * 70)

for station, group in df.groupby("station"):

    group = group.sort_values("timestamp").copy()
    group = group.set_index("timestamp")

    rolling = group["PM25_lag_1h"].rolling(
        "24h",
        min_periods=18
    ).mean()

    elevated = rolling >= THRESHOLD

    longest_run = (
        elevated.ne(elevated.shift()).cumsum()
    )

    run_lengths = elevated.groupby(longest_run).sum()
    longest_id = run_lengths.idxmax()

    longest_mask = longest_run == longest_id

    longest_period = rolling[longest_mask]

    print(f"\nSTATION: {station}")
    print("-" * 55)

    print(
        "Hours with rolling average >= 60:",
        int(elevated.sum())
    )

    print(
        "Hours with rolling average < 60:",
        int((~elevated & rolling.notna()).sum())
    )

    print(
        "Overall minimum rolling average:",
        round(rolling.min(), 2)
    )

    print(
        "Longest consecutive elevated run:",
        int(run_lengths.max()), "hours"
    )

    print(
        "Longest run start:",
        longest_period.index.min()
    )

    print(
        "Longest run end:",
        longest_period.index.max()
    )

    print(
        "Minimum rolling average during longest run:",
        round(longest_period.min(), 2)
    )

print("\nVerification completed.")
