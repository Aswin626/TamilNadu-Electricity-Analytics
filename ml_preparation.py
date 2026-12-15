
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Project paths
PROJECT_PATH = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_PATH
    / "data"
    / "cleaned"
    / "TamilNadu_Electricity_Cleaned.csv"
)

OUTPUT_PATH = PROJECT_PATH / "data" / "processed"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
print("\nLoading electricity dataset...")

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])

# 3. Sort records by date
df = df.sort_values("Date").reset_index(drop=True)

# 4. Create date-based features
df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["Day_of_Week"] = df["Date"].dt.dayofweek
df["Day_of_Year"] = df["Date"].dt.dayofyear
df["Is_Weekend"] = (
    df["Day_of_Week"].isin([5, 6]).astype(int)
)

# 5. Create historical consumption features
target = "Energy Met (MU)"

df["Previous_Day_Consumption"] = df[target].shift(1)

df["Previous_7_Day_Consumption"] = df[target].shift(7)

df["Previous_7_Day_Average"] = (
    df[target].shift(1).rolling(window=7).mean()
)

# 6. Remove rows without sufficient historical data
ml_data = df.dropna().copy()

# 7. Display dataset information
print("\n========== ML DATASET OVERVIEW ==========")

print("Original Records:", len(df))
print("ML Records:", len(ml_data))

print("\nFeatures:")
print(ml_data.columns.tolist())

print("\nFirst 10 ML Records:")
print(ml_data.head(10))

print("\nMissing Values:")
print(ml_data.isnull().sum())

# 8. Save prepared dataset
output_file = OUTPUT_PATH / "Electricity_ML_Dataset.csv"

ml_data.to_csv(output_file, index=False)

print("\nML dataset saved successfully!")
print("File:", output_file)

print("\n========== ML STEP 1 COMPLETED ==========")
