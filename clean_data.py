import pandas as pd
from pathlib import Path

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

input_file = DATA_DIR / "export (1).csv"
output_file = DATA_DIR / "healthcare_cleaned.csv"
missing_report = DATA_DIR / "missing_values_report.csv"

# 2. Load original dataset
print("Loading healthcare dataset...")

df = pd.read_csv(input_file, low_memory=False)

print("\nOriginal Dataset Shape:")
print(df.shape)

# 3. Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum().sort_values(ascending=False))

# 4. Check duplicate records
duplicates = df.duplicated().sum()

print("\nDuplicate Records:", duplicates)

# 5. Remove duplicate records
df = df.drop_duplicates()

# 6. Remove completely empty columns
empty_columns = df.columns[df.isnull().all()].tolist()

print("\nCompletely Empty Columns:")
print(empty_columns)

df = df.dropna(axis=1, how="all")

# 7. Convert important measurement columns
numeric_columns = [
    "DataValue",
    "DataValueAlt",
    "LowConfidenceLimit",
    "HighConfidenceLimit"
]

for column in numeric_columns:
    if column in df.columns:
        df[column + "Numeric"] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# 8. Create missing values report
missing_report_df = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values,
    "Missing Percentage": (
        df.isnull().mean().values * 100
    ).round(2)
})

missing_report_df = missing_report_df.sort_values(
    by="Missing Percentage",
    ascending=False
)

missing_report_df.to_csv(missing_report, index=False)

# 9. Save cleaned dataset
df.to_csv(output_file, index=False)

# 10. Display final results
print("\n========== CLEANING COMPLETE ==========")

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sort_values(ascending=False).head(10))

print("\nCleaned Dataset Saved At:")
print(output_file)

print("\nMissing Values Report Saved At:")
print(missing_report)


