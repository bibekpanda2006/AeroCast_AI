
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/raw/air_quality")

WEATHER_COLUMNS = ["AT", "BP", "SR", "RH", "WS", "WD"]

MIN_RUN = 6
TOLERANCE = 0.0001

for file in DATA_DIR.glob("*.csv"):

    print("\n" + "=" * 75)
    print("STATION:", file.name)
    print("=" * 75)

    df = pd.read_csv(file)

    df["timestamp"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    for col in WEATHER_COLUMNS:

        values = pd.to_numeric(df[col], errors="coerce")

        first_diff = values.diff()
        second_diff = first_diff.diff()

        # Nearly constant consecutive increments
        regular = second_diff.abs() <= TOLERANCE

        # Find consecutive runs of regular increments
        groups = (~regular).cumsum()

        run_lengths = regular.groupby(groups).transform("sum")

        suspicious = regular & (run_lengths >= MIN_RUN)

        positions = np.flatnonzero(suspicious.to_numpy())

        if len(positions) == 0:
            continue

        print(f"\nFeature: {col}")

        # Display a limited number of examples
        shown = 0
        previous_end = -1

        for pos in positions:

            if pos <= previous_end:
                continue

            group = groups.iloc[pos]
            run_positions = np.flatnonzero(
                (groups == group).to_numpy() & regular.to_numpy()
            )

            start = max(0, run_positions[0] - 1)
            end = min(len(df) - 1, run_positions[-1])

            print(
                f"{df.loc[start, 'timestamp']} to "
                f"{df.loc[end, 'timestamp']} | "
                f"Values: {values.iloc[start]:.5f} -> "
                f"{values.iloc[end]:.5f} | "
                f"Increment: {first_diff.iloc[pos]:.7f}"
            )

            previous_end = end
            shown += 1

            if shown >= 5:
                print("Additional sequences omitted.")
                break

print("\nLINEAR SEQUENCE INVESTIGATION COMPLETE")
