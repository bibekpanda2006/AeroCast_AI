
import pandas as pd

df = pd.read_csv("data/processed/feature_dataset.csv")

weather_columns = ["AT", "BP", "SR", "RH", "WS", "WD"]

print("\n===== WEATHER DATA QUALITY =====")

for col in weather_columns:
    print(f"\n{col}")
    print("Data type:", df[col].dtype)
    print("Missing:", df[col].isna().sum())
    print("Minimum:", df[col].min())
    print("Maximum:", df[col].max())
    print("Unique values:", df[col].nunique())

print("\n===== WEATHER VALIDATION COMPLETE =====")
