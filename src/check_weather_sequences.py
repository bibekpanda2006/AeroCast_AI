
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/air_quality")

files = list(DATA_DIR.glob("*.csv"))

weather_columns = ["AT", "BP", "SR", "RH", "WS", "WD"]

for file in files:
    print("\n" + "=" * 65)
    print("STATION:", file.name)
    print("=" * 65)

    df = pd.read_csv(file)

    for col in weather_columns:
        values = pd.to_numeric(df[col], errors="coerce")

        # Count consecutive identical readings
        repeated = values.eq(values.shift()).sum()

        # Count unusually smooth consecutive changes
        changes = values.diff().dropna()
        zero_changes = changes.eq(0).sum()

        print(
            f"{col:5} | "
            f"Repeated readings: {repeated:5} | "
            f"Zero changes: {zero_changes:5} | "
            f"Min: {values.min():.2f} | "
            f"Max: {values.max():.2f}"
        )

print("\nWEATHER SEQUENCE INVESTIGATION COMPLETE")
