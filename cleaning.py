
import duckdb
import pandas as pd
import os

project_folder = r"C:\Users\Aswin\OneDrive\Desktop\Projects\Final"
db_path = os.path.join(project_folder, "electricity.duckdb")

con = duckdb.connect(db_path)

# Create cleaned data folder
cleaned_folder = os.path.join(
    project_folder, "data", "cleaned"
)
os.makedirs(cleaned_folder, exist_ok=True)

print("Exporting corrected electricity dataset...")

# Fetch corrected data
df = con.execute("""
    SELECT *
    FROM corrected_data
    ORDER BY Date
""").fetchdf()

# Export Excel
excel_path = os.path.join(
    cleaned_folder,
    "TamilNadu_Electricity_Cleaned.xlsx"
)

df.to_excel(excel_path, index=False)

# Export CSV
csv_path = os.path.join(
    cleaned_folder,
    "TamilNadu_Electricity_Cleaned.csv"
)

df.to_csv(csv_path, index=False)

con.close()

print("\nExport completed successfully!")
print("Total records:", len(df))
print("Excel file:", excel_path)
print("CSV file:", csv_path)
