
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/air_quality")

periods = [
    ("2019-02-27 12:00", "2019-02-27 20:00"),
    ("2019-05-04 14:00", "2019-05-05 10:00"),
]

for start, end in periods:

    print("\n" + "=" * 85)
    print(f"COMMON PERIOD: {start} TO {end}")
    print("=" * 85)

    for file in sorted(DATA_DIR.glob("*.csv")):

        df = pd.read_csv(file)

        df["timestamp"] = pd.to_datetime(
            df[["year", "month", "day", "hour"]]
        )

        for col in ["PM2.5", "AT", "BP", "WS", "WD"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        selected = df[
            (df["timestamp"] >= pd.Timestamp(start)) &
            (df["timestamp"] <= pd.Timestamp(end))
        ]

        print(f"\nSTATION: {file.stem}")

        print(
            selected[
                ["timestamp", "PM2.5", "AT", "BP", "WS", "WD"]
            ].to_string(index=False)
        )

print("\nCOMMON PERIOD INSPECTION COMPLETE")
