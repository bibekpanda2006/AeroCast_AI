
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/air_quality")

MIN_RUN = 6
TOLERANCE = 0.0001

for file in sorted(DATA_DIR.glob("*.csv")):

    print("\n" + "=" * 65)
    print("STATION:", file.name)
    print("=" * 65)

    df = pd.read_csv(file)

    df["timestamp"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    values = pd.to_numeric(df["PM2.5"], errors="coerce")

    second_diff = values.diff().diff()

    regular = second_diff.abs() <= TOLERANCE
    groups = (~regular).cumsum()

    run_lengths = regular.groupby(groups).transform("sum")

    suspicious = regular & (run_lengths >= MIN_RUN)

    positions = suspicious[suspicious].index.tolist()

    print("Suspicious linear-sequence points:", len(positions))

    shown = 0
    previous_end = -1

    for pos in positions:

        if pos <= previous_end:
            continue

        group = groups.iloc[pos]

        run_positions = (
            (groups == group) & regular
        ).to_numpy().nonzero()[0]

        start = max(0, run_positions[0] - 1)
        end = run_positions[-1]

        print(
            f"\nPeriod: {df.loc[start, 'timestamp']} "
            f"to {df.loc[end, 'timestamp']}"
        )

        print(
            f"PM2.5: {values.iloc[start]:.3f} "
            f"-> {values.iloc[end]:.3f}"
        )

        print(
            f"Hourly increment: "
            f"{values.diff().iloc[pos]:.6f}"
        )

        previous_end = end
        shown += 1

        if shown >= 5:
            print("\nFurther sequences omitted.")
            break

print("\nPM2.5 SEQUENCE INVESTIGATION COMPLETE")
