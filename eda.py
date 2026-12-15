import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
PROJECT_PATH = Path(__file__).parent

DATA_PATH = PROJECT_PATH / "data" / "cleaned" / "TamilNadu_Electricity_Cleaned.csv"

REPORT_PATH = PROJECT_PATH / "reports" / "eda"
REPORT_PATH.mkdir(parents=True, exist_ok=True)

# Load dataset
print("\nLoading electricity dataset...")

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

print("Dataset loaded successfully!")
print("Total records:", len(df))

print("\n========== ELECTRICITY CONSUMPTION ANALYSIS ==========")

# 1. Overall consumption statistics
average_energy = df["Energy Met (MU)"].mean()
maximum_energy = df["Energy Met (MU)"].max()
minimum_energy = df["Energy Met (MU)"].min()
total_energy = df["Energy Met (MU)"].sum()

print("\nOverall Electricity Consumption:")
print("Average Daily Consumption:", round(average_energy, 2), "MU")
print("Maximum Daily Consumption:", round(maximum_energy, 2), "MU")
print("Minimum Daily Consumption:", round(minimum_energy, 2), "MU")
print("Total Recorded Consumption:", round(total_energy, 2), "MU")

# 2. Highest and lowest consumption dates
highest_day = df.loc[df["Energy Met (MU)"].idxmax()]
lowest_day = df.loc[df["Energy Met (MU)"].idxmin()]

print("\nHighest Consumption Day:")
print(highest_day)

print("\nLowest Consumption Day:")
print(lowest_day)

# 3. Monthly average consumption
df["Month"] = df["Date"].dt.to_period("M").astype(str)

monthly_analysis = df.groupby("Month").agg(
    Average_Energy_MU=("Energy Met (MU)", "mean"),
    Maximum_Energy_MU=("Energy Met (MU)", "max"),
    Minimum_Energy_MU=("Energy Met (MU)", "min"),
    Total_Energy_MU=("Energy Met (MU)", "sum"),
    Average_Demand_MW=("Maximum Demand (MW)", "mean")
).round(2)

print("\n========== MONTHLY ANALYSIS ==========")
print(monthly_analysis)

# 4. Save analysis into Excel
output_file = REPORT_PATH / "Electricity_Consumption_Analysis.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

    monthly_analysis.to_excel(
        writer,
        sheet_name="Monthly Analysis"
    )

    df.drop(columns=["Month"]).to_excel(
        writer,
        sheet_name="Daily Data",
        index=False
    )

    overall_summary = pd.DataFrame({
        "Metric": [
            "Average Daily Consumption",
            "Maximum Daily Consumption",
            "Minimum Daily Consumption",
            "Total Recorded Consumption",
            "Highest Consumption Date",
            "Lowest Consumption Date"
        ],
        "Value": [
            round(average_energy, 2),
            round(maximum_energy, 2),
            round(minimum_energy, 2),
            round(total_energy, 2),
            highest_day["Date"].strftime("%Y-%m-%d"),
            lowest_day["Date"].strftime("%Y-%m-%d")
        ]
    })

    overall_summary.to_excel(
        writer,
        sheet_name="Overall Summary",
        index=False
    )

print("\nAnalysis report saved successfully!")
print("File:", output_file)

print("\n========== STEP 2 COMPLETED ==========")


# ==========================================
# STEP 3: DATA VISUALIZATION USING MATPLOTLIB
# ==========================================

import matplotlib.pyplot as plt

print("\n========== STEP 3: DATA VISUALIZATION ==========")

# Chart 1: Daily Electricity Consumption
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Energy Met (MU)"],
    label="Daily Energy Consumption"
)

plt.title("Tamil Nadu Daily Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Energy Met (MU)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(REPORT_PATH / "Daily_Electricity_Consumption.png", dpi=300)
plt.show()


# Chart 2: Monthly Average Electricity Consumption
plt.figure(figsize=(14, 6))

plt.bar(
    monthly_analysis.index,
    monthly_analysis["Average_Energy_MU"]
)

plt.title("Monthly Average Electricity Consumption")
plt.xlabel("Month")
plt.ylabel("Average Energy Met (MU)")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(REPORT_PATH / "Monthly_Average_Consumption.png", dpi=300)
plt.show()


# Chart 3: Maximum Electricity Demand Trend
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Maximum Demand (MW)"],
    label="Maximum Demand"
)

plt.title("Tamil Nadu Maximum Electricity Demand Trend")
plt.xlabel("Date")
plt.ylabel("Maximum Demand (MW)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(REPORT_PATH / "Maximum_Demand_Trend.png", dpi=300)
plt.show()


print("\nAll 3 charts saved successfully!")
print("Chart location:", REPORT_PATH)

print("\n========== STEP 3 COMPLETED ==========")



# ==========================================
# STEP 4: CORRELATION AND OUTLIER DETECTION
# ==========================================

print("\n========== STEP 4: STATISTICAL ANALYSIS ==========")

# 1. Correlation Analysis
correlation_data = df[
    ["Maximum Demand (MW)", "Energy Met (MU)", "Energy Shortage"]
]

correlation_matrix = correlation_data.corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(3))

# 2. Outlier Detection using IQR Method

Q1 = df["Energy Met (MU)"].quantile(0.25)
Q3 = df["Energy Met (MU)"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - (1.5 * IQR)
upper_limit = Q3 + (1.5 * IQR)

outliers = df[
    (df["Energy Met (MU)"] < lower_limit) |
    (df["Energy Met (MU)"] > upper_limit)
]

print("\n========== OUTLIER ANALYSIS ==========")

print("Q1:", round(Q1, 2))
print("Q3:", round(Q3, 2))
print("IQR:", round(IQR, 2))
print("Lower Limit:", round(lower_limit, 2))
print("Upper Limit:", round(upper_limit, 2))

print("\nTotal Outliers:", len(outliers))
print("Outlier Percentage:", round(len(outliers) / len(df) * 100, 2), "%")

print("\nOutlier Records:")
print(outliers[["Date", "Energy Met (MU)"]])

# 3. Correlation Heatmap
plt.figure(figsize=(8, 6))

plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=30,
    ha="right"
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j, i,
            round(correlation_matrix.iloc[i, j], 2),
            ha="center",
            va="center"
        )

plt.title("Electricity Data Correlation Heatmap")
plt.tight_layout()

plt.savefig(REPORT_PATH / "Correlation_Heatmap.png", dpi=300)
plt.show()

# 4. Consumption Outlier Boxplot
plt.figure(figsize=(9, 6))

plt.boxplot(df["Energy Met (MU)"].dropna())

plt.title("Electricity Consumption Outlier Analysis")
plt.ylabel("Energy Met (MU)")
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(REPORT_PATH / "Consumption_Outlier_Boxplot.png", dpi=300)
plt.show()

# 5. Save results into Excel

outlier_summary = pd.DataFrame({
    "Metric": [
        "Q1",
        "Q3",
        "IQR",
        "Lower Limit",
        "Upper Limit",
        "Total Outliers",
        "Outlier Percentage"
    ],
    "Value": [
        round(Q1, 2),
        round(Q3, 2),
        round(IQR, 2),
        round(lower_limit, 2),
        round(upper_limit, 2),
        len(outliers),
        round(len(outliers) / len(df) * 100, 2)
    ]
})

with pd.ExcelWriter(
    REPORT_PATH / "Statistical_Analysis.xlsx",
    engine="openpyxl"
) as writer:

    correlation_matrix.to_excel(
        writer,
        sheet_name="Correlation"
    )

    outlier_summary.to_excel(
        writer,
        sheet_name="Outlier Summary",
        index=False
    )

    outliers.to_excel(
        writer,
        sheet_name="Outlier Records",
        index=False
    )

print("\nStatistical analysis saved successfully!")
print("Excel: Statistical_Analysis.xlsx")
print("Charts: Correlation_Heatmap.png and Consumption_Outlier_Boxplot.png")

print("\n========== STEP 4 COMPLETED ==========")
