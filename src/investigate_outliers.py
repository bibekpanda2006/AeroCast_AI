
import pandas as pd

df = pd.read_csv("data/processed/feature_dataset.csv")

columns = ["AT", "BP", "SR", "RH", "WS", "WD", "PM2.5"]

print("\n===== AEROCAST AI OUTLIER INVESTIGATION =====")

for col in columns:
    print(f"\n--- {col} ---")

    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print("Q1:", round(q1, 2))
    print("Q3:", round(q3, 2))
    print("Lower threshold:", round(lower, 2))
    print("Upper threshold:", round(upper, 2))
    print("Potential outliers:", len(outliers))

    if len(outliers) > 0:
        print(
            outliers[
                ["station", "timestamp", col]
            ].nlargest(5, col).to_string(index=False)
        )

print("\n===== INVESTIGATION COMPLETE =====")
