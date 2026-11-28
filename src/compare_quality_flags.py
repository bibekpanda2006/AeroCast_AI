
import pandas as pd

v1 = pd.read_csv(
    "data/processed/quality_flagged_dataset.csv"
)

v2 = pd.read_csv(
    "data/processed/quality_flagged_dataset_v2.csv"
)

key = ["station", "timestamp"]

a = v1[key + ["suspicious_linear_pattern"]].copy()
b = v2[key + ["suspicious_linear_pattern"]].copy()

comparison = a.merge(
    b,
    on=key,
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

same = (
    comparison["suspicious_linear_pattern_v1"]
    == comparison["suspicious_linear_pattern_v2"]
)

print("\nAEROCAST AI - V1 VS V2 COMPARISON")
print("=" * 60)

print("Matching records:", int(same.sum()))
print("Different records:", int((~same).sum()))

print("\nV1 flagged:", int(
    comparison["suspicious_linear_pattern_v1"].sum()
))

print("V2 flagged:", int(
    comparison["suspicious_linear_pattern_v2"].sum()
))

print("\nExact row-level agreement:",
      f"{same.mean() * 100:.2f}%")

if same.all():
    print("\nRESULT: Both versions flag exactly the same records.")
else:
    print("\nDifferent records:")
    print(
        comparison.loc[~same].to_string(index=False)
    )

print("\nCOMPARISON COMPLETE")
