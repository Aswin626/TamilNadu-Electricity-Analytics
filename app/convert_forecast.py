
import pandas as pd
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Existing Excel forecast
EXCEL_PATH = (
    BASE_DIR
    / "reports"
    / "ml"
    / "15_Day_Electricity_Forecast.xlsx"
)

# New CSV output
CSV_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "15_Day_Electricity_Forecast.csv"
)

# Read Excel
df = pd.read_excel(EXCEL_PATH)

print("Excel file loaded successfully!")
print("\nAvailable columns:")
print(df.columns.tolist())

# Export CSV
df.to_csv(CSV_PATH, index=False)

print("\nCSV exported successfully!")
print("Total forecast records:", len(df))
print("Saved location:", CSV_PATH)

print("\nForecast preview:")
print(df.head())
