
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("data/processed/feature_dataset.csv")
OUTPUT_FILE = Path("data/processed/quality_flagged_dataset.csv")

MIN_RUN_POINTS = 7
TOLERANCE = 0.0001

CHECK_COLUMNS = [
    "PM2.5",
    "AT",
    "BP",
    "WS",
    "WD",
    "RH",
    "SR"
]


# --------------------------------------------------
# DETECT LINEAR SEQUENCES
# --------------------------------------------------

def detect_linear_rows(series, min_points=7, tolerance=0.0001):

    values = pd.to_numeric(series, errors="coerce").to_numpy()
    flagged = np.zeros(len(values), dtype=bool)

    if len(values) < min_points:
        return flagged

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
            and abs(differences[j] - reference) <= tolerance
        ):
            j += 1

        # j - i is the number of consecutive differences.
        # A run of 6 differences represents 7 data points.
        if j - i >= min_points - 1:
            flagged[i:j + 1] = True

        i = j

    return flagged


# --------------------------------------------------
# MAIN QUALITY CHECK
# --------------------------------------------------

def main():

    print("\nAEROCAST AI - DATA QUALITY FLAGGING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required = {"station", "timestamp", *CHECK_COLUMNS}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    df = df.sort_values(
        ["station", "timestamp"]
    ).reset_index(drop=True)

    # One flag column for each variable
    flag_columns = []

    for col in CHECK_COLUMNS:

        flag_name = f"linear_flag_{col.replace('.', '_')}"

        df[flag_name] = False
        flag_columns.append(flag_name)

    # Detect sequences independently for each station
    for station, group in df.groupby("station", sort=False):

        print(f"\nChecking station: {station}")

        indices = group.index

        for col in CHECK_COLUMNS:

            if col not in df.columns:
                continue

            flags = detect_linear_rows(
                group[col],
                min_points=MIN_RUN_POINTS,
                tolerance=TOLERANCE
            )

            df.loc[
                indices,
                f"linear_flag_{col.replace('.', '_')}"
            ] = flags

            count = int(flags.sum())

            if count:
                print(f"  {col}: {count} flagged rows")

    # Count how many variables are flagged at each row
    df["linear_variable_count"] = (
        df[flag_columns].sum(axis=1)
    )

    # Flag a record only when at least two variables
    # show linear behaviour at the same station/time.
    df["suspicious_linear_pattern"] = (
        df["linear_variable_count"] >= 2
    )

    # Save the complete dataset, including all original rows
    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    total = len(df)
    suspicious = int(
        df["suspicious_linear_pattern"].sum()
    )

    print("\n" + "=" * 65)
    print("QUALITY FLAGGING SUMMARY")
    print("=" * 65)

    print(f"Total records: {total:,}")
    print(f"Suspicious records: {suspicious:,}")
    print(
        f"Suspicious percentage: "
        f"{(suspicious / total * 100):.2f}%"
    )

    print("\nStation-wise summary:")

    summary = (
        df.groupby("station")
        .agg(
            total_records=("timestamp", "count"),
            suspicious_records=(
                "suspicious_linear_pattern", "sum"
            )
        )
    )

    summary["suspicious_percentage"] = (
        summary["suspicious_records"]
        / summary["total_records"] * 100
    )

    print(summary.round(2).to_string())

    print("\nFlagged variable combinations:")

    print(
        df.loc[
            df["suspicious_linear_pattern"],
            "linear_variable_count"
        ].value_counts().sort_index().to_string()
    )

    print(f"\nSaved dataset: {OUTPUT_FILE}")
    print("\nIMPORTANT: No records were deleted.")
    print("QUALITY FLAGGING COMPLETE")


if __name__ == "__main__":
    main()
