
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw/air_quality")

checks = [
    {
        "file": "DwarkaSec8_Hourly.csv",
        "start": "2018-06-14 00:00",
        "end": "2018-06-15 05:00"
    },
    {
        "file": "AshokVihar_Hourly.csv",
        "start": "2018-06-25 00:00",
        "end": "2018-06-27 00:00"
    }
]

for item in checks:
    print("\n======================================")
    print("FILE:", item["file"])
    print("======================================")

    path = RAW_DIR / item["file"]
    df = pd.read_csv(path)

    df["timestamp"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]]
    )

    start = pd.Timestamp(item["start"])
    end = pd.Timestamp(item["end"])

    selected = df[
        (df["timestamp"] >= start) &
        (df["timestamp"] <= end)
    ]

    columns = [
        "timestamp", "PM2.5",
        "AT", "BP", "WS", "WD"
    ]

    print("\nORIGINAL CSV RECORDS:")
    print(selected[columns].to_string(index=False))

    print("\nDATA TYPES:")
    print(df[columns].dtypes)

print("\n===== RAW DATA COMPARISON COMPLETE =====")
