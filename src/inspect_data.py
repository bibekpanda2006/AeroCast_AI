
from pathlib import Path
import pandas as pd

# Dataset location
DATA_FOLDER = Path("data/raw/air_quality")

# Find CSV files
csv_files = list(DATA_FOLDER.glob("*.csv"))

print("\n========== AEROCAST AI ==========")
print("       DATA INSPECTION")
print("================================\n")

if not csv_files:
    print("No CSV files found!")
    print("Expected folder:", DATA_FOLDER.resolve())

else:
    print("Total CSV files:", len(csv_files))

    for file in csv_files:

        print("\n" + "=" * 65)
        print("STATION FILE:", file.name)
        print("=" * 65)

        try:
            df = pd.read_csv(file)

            print("\nDataset shape:", df.shape)

            print("\nColumn names:")
            for column in df.columns:
                print("-", column)

            print("\nFirst five records:")
            print(df.head().to_string())

            print("\nMissing values:")
            print(df.isnull().sum())

            print("\nData types:")
            print(df.dtypes)

        except Exception as error:
            print("Error reading file:", error)

print("\n========== INSPECTION FINISHED ==========")
