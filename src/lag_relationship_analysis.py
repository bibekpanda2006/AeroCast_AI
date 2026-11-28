
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_dataset.csv"
REPORT_PATH = ROOT / "reports" / "lag_relationship_analysis.csv"

CUTOFF = pd.Timestamp("2018-10-01 00:00:00")
TEST_END = pd.Timestamp("2019-02-01 00:00:00")


def main():

    print("\n==========================================")
    print(" AEROCAST AI - LAG RELATIONSHIP ANALYSIS")
    print("==========================================")

    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Assign target to its actual forecast hour.
    df["target_time"] = (
        df["timestamp"] + pd.Timedelta(hours=1)
    )

    train = df[df["target_time"] < CUTOFF].copy()

    test = df[
        (df["target_time"] >= CUTOFF) &
        (df["target_time"] < TEST_END)
    ].copy()

    results = []

    for name, data in [
        ("Training", train),
        ("Winter Testing", test)
    ]:

        print(f"\n{'=' * 45}")
        print(name.upper())
        print("=" * 45)

        actual = data["target_next_hour"]
        previous = data["PM25_lag_1h"]

        correlation = actual.corr(previous)

        print("Records:", len(data))
        print("Actual mean:", round(actual.mean(), 3))
        print("Previous-hour mean:", round(previous.mean(), 3))
        print("Actual maximum:", round(actual.max(), 3))
        print("Previous-hour maximum:", round(previous.max(), 3))
        print("Correlation:", round(correlation, 4))

        # Persistence prediction errors
        errors = actual - previous

        print("Persistence MAE:", round(errors.abs().mean(), 3))
        print("Mean signed error:", round(errors.mean(), 3))

        # Examine how well previous hour captures high values.
        data["lag_range"] = pd.cut(
            previous,
            bins=[-np.inf, 30, 60, 90, 120, 250, 500, np.inf],
            labels=[
                "Below 30",
                "30-60",
                "60-90",
                "90-120",
                "120-250",
                "250-500",
                "Above 500"
            ]
        )

        grouped = data.groupby(
            "lag_range", observed=False
        )

        for level, group in grouped:

            if group.empty:
                continue

            row = {
                "period": name,
                "previous_hour_range": str(level),
                "records": len(group),
                "previous_hour_mean": group["PM25_lag_1h"].mean(),
                "next_hour_mean": group["target_next_hour"].mean(),
                "mean_change": (
                    group["target_next_hour"] -
                    group["PM25_lag_1h"]
                ).mean(),
                "persistence_MAE": (
                    group["target_next_hour"] -
                    group["PM25_lag_1h"]
                ).abs().mean()
            }

            results.append(row)

            print(
                f"\n{level}: {len(group)} records"
                f"\nPrevious-hour mean: {row['previous_hour_mean']:.2f}"
                f"\nNext-hour mean: {row['next_hour_mean']:.2f}"
                f"\nMean change: {row['mean_change']:.2f}"
                f"\nPersistence MAE: {row['persistence_MAE']:.2f}"
            )

    # Station-wise winter correlation
    print("\n------------------------------------------")
    print(" WINTER STATION-WISE LAG CORRELATION")
    print("------------------------------------------")

    for station, group in test.groupby("station"):

        corr = group["target_next_hour"].corr(
            group["PM25_lag_1h"]
        )

        mae = (
            group["target_next_hour"] -
            group["PM25_lag_1h"]
        ).abs().mean()

        print(
            f"{station}: Correlation={corr:.4f}, "
            f"Persistence MAE={mae:.3f}, "
            f"Records={len(group)}"
        )

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    pd.DataFrame(results).to_csv(
        REPORT_PATH, index=False
    )

    print("\n==========================================")
    print(" LAG ANALYSIS COMPLETE")
    print("==========================================")

    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
