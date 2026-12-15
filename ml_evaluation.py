
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_PATH = Path(__file__).resolve().parent

REPORT_PATH = PROJECT_PATH / "reports" / "ml" / "ML_Model_Comparison.xlsx"
OUTPUT_PATH = PROJECT_PATH / "reports" / "ml"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

print("Loading model prediction results...")

df = pd.read_excel(
    REPORT_PATH,
    sheet_name="Best Model Predictions"
)

df["Date"] = pd.to_datetime(df["Date"])

# Calculate prediction errors
df["Error"] = (
    df["Actual_Energy_MU"] -
    df["Predicted_Energy_MU"]
)

print("\n========== MODEL EVALUATION ==========")

print("Total Test Records:", len(df))

print(
    "Average Actual Consumption:",
    round(df["Actual_Energy_MU"].mean(), 2),
    "MU"
)

print(
    "Average Predicted Consumption:",
    round(df["Predicted_Energy_MU"].mean(), 2),
    "MU"
)

print(
    "Mean Absolute Error:",
    round(df["Absolute_Error"].mean(), 2),
    "MU"
)

print(
    "Maximum Prediction Error:",
    round(df["Absolute_Error"].max(), 2),
    "MU"
)

# 1. Actual vs Predicted chart
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Actual_Energy_MU"],
    label="Actual Consumption"
)

plt.plot(
    df["Date"],
    df["Predicted_Energy_MU"],
    label="Predicted Consumption"
)

plt.title("Actual vs Predicted Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Energy Met (MU)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "Actual_vs_Predicted.png",
    dpi=300
)

plt.close()

# 2. Prediction error over time
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Absolute_Error"]
)

plt.title("Prediction Error Over Time")
plt.xlabel("Date")
plt.ylabel("Absolute Error (MU)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "Prediction_Error.png",
    dpi=300
)

plt.close()

# 3. Error distribution
plt.figure(figsize=(8, 5))

plt.hist(
    df["Error"],
    bins=20,
    edgecolor="black"
)

plt.title("Distribution of Prediction Errors")
plt.xlabel("Error (Actual - Predicted) MU")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "Error_Distribution.png",
    dpi=300
)

plt.close()

# Export evaluation data
df.to_excel(
    OUTPUT_PATH / "Model_Evaluation.xlsx",
    index=False
)

print("\nEvaluation charts and Excel report saved.")
print("Output folder:", OUTPUT_PATH)

print("\n========== EVALUATION COMPLETED ==========")
