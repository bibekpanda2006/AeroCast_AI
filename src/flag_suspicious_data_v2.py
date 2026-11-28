
import pandas as pd
import numpy as np
from pathlib import Path

INPUT_FILE = Path("data/processed/feature_dataset.csv")
OUTPUT_FILE = Path("data/processed/quality_flagged_dataset_v2.csv")

MIN_RUN_POINTS = 7
TOLERANCE = 0.0001

CHECK_COLUMNS = ["PM2.5", "AT", "BP", "WS", "WD", "RH", "SR"]


def detect_linear_rows(series):
    values = pd.to_numeric(series, errors="coerce").to_numpy()
    flags = np.zeros(len(values), dtype=bool)

    if len(values) < MIN_RUN_POINTS:
        return flags

    differences = np.diff(values)
    i = 0

    while i < len(differences):
        if not np.isfinite(differences[i]):
            i += 1
            continue

        reference = differences[i]
        j = i + 1

        while (
            j < len(differences)
            and np.isfinite(differences[j])
            and abs(differences[j] - reference) <= TOLERANCE
        ):
            j += 1

        if j - i >= MIN_RUN_POINTS - 1:
            flags[i:j + 1] = True

        i = j

    return flags


def main():
    print("\nAEROCAST AI - QUALITY FLAGGING V2")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    required = {"station", "timestamp", *CHECK_COLUMNS}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    df = df.sort_values(
        ["station", "timestamp"]
    ).reset_index(drop=True)

    flag_columns = []

    for col in CHECK_COLUMNS:
        flag_name = f"linear_flag_{col.replace('.', '_')}"
        df[flag_name] = False
        flag_columns.append(flag_name)

    for station, group in df.groupby("station", sort=False):

        print(f"\nStation: {station}")

        # Start a new segment whenever timestamps are not
        # exactly one hour apart.
        time_difference = group["timestamp"].diff()

        segment_id = (
            time_difference.ne(pd.Timedelta(hours=1))
        ).cumsum()

        for _, segment in group.groupby(segment_id):

            for col in CHECK_COLUMNS:

                flags = detect_linear_rows(segment[col])

                flag_name = f"linear_flag_{col.replace('.', '_')}"

                df.loc[segment.index, flag_name] = flags

    df["linear_variable_count"] = df[flag_columns].sum(axis=1)

    df["suspicious_linear_pattern"] = (
        df["linear_variable_count"] >= 2
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("QUALITY FLAGGING V2 SUMMARY")
    print("=" * 65)

    total = len(df)
    suspicious = int(df["suspicious_linear_pattern"].sum())

    print(f"Total records: {total:,}")
    print(f"Flagged records: {suspicious:,}")
    print(f"Flagged percentage: {suspicious / total * 100:.2f}%")

    print("\nStation-wise summary:")

    summary = df.groupby("station").agg(
        total_records=("timestamp", "count"),
        flagged_records=("suspicious_linear_pattern", "sum")
    )

    summary["flagged_percentage"] = (
        summary["flagged_records"] / summary["total_records"] * 100
    )

    print(summary.round(2).to_string())

    print(f"\nSaved: {OUTPUT_FILE}")
    print("No records deleted.")
    print("QUALITY FLAGGING V2 COMPLETE")


if __name__ == "__main__":
    main()
