
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression


# ==========================================
# 1. LOAD DATA
# ==========================================

print("\nLoading electricity dataset...")

data_path = "data/cleaned/TamilNadu_Electricity_Cleaned.csv"

df = pd.read_csv(data_path)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

target = "Energy Met (MU)"

# Historical data for recursive forecasting
history = df[target].astype(float).tolist()

latest_date = df["Date"].max()

print("Total Historical Records:", len(df))
print("Latest Available Date:", latest_date.date())
print("Latest Actual Consumption:", history[-1], "MU")


# ==========================================
# 2. LOAD ML DATASET
# ==========================================

ml_data_path = "data/processed/Electricity_ML_Dataset.csv"

ml_df = pd.read_csv(ml_data_path)

features = [
    "Day",
    "Month",
    "Year",
    "Day_of_Week",
    "Day_of_Year",
    "Is_Weekend",
    "Previous_Day_Consumption",
    "Previous_7_Day_Consumption",
    "Previous_7_Day_Average"
]

X = ml_df[features]
y = ml_df[target]


# ==========================================
# 3. TRAIN FINAL LINEAR REGRESSION MODEL
# ==========================================

print("\n========== FINAL MODEL TRAINING ==========")

final_model = LinearRegression()

# Train using all available ML records
final_model.fit(X, y)

print("Linear Regression trained successfully!")
print("Training Records:", len(X))


# ==========================================
# 4. GENERATE NEXT 15 DAYS
# ==========================================

print("\n========== 15-DAY FORECAST STARTED ==========")

future_dates = pd.date_range(
    start=latest_date + pd.Timedelta(days=1),
    periods=15,
    freq="D"
)

forecast_results = []

for forecast_date in future_dates:

    # Calendar features
    day = forecast_date.day
    month = forecast_date.month
    year = forecast_date.year
    day_of_week = forecast_date.dayofweek
    day_of_year = forecast_date.dayofyear
    is_weekend = 1 if day_of_week >= 5 else 0

    # Historical and previously predicted values
    previous_day = history[-1]
    previous_7_day = history[-7]
    previous_7_day_average = np.mean(history[-7:])

    # Prepare model input
    input_data = pd.DataFrame([{
        "Day": day,
        "Month": month,
        "Year": year,
        "Day_of_Week": day_of_week,
        "Day_of_Year": day_of_year,
        "Is_Weekend": is_weekend,
        "Previous_Day_Consumption": previous_day,
        "Previous_7_Day_Consumption": previous_7_day,
        "Previous_7_Day_Average": previous_7_day_average
    }])

    # Predict electricity consumption
    prediction = final_model.predict(input_data[features])[0]

    # Store forecast
    forecast_results.append({
        "Date": forecast_date,
        "Predicted Energy Met (MU)": round(prediction, 2)
    })

    # Add prediction to history for the next forecast day
    history.append(prediction)

    print(
        forecast_date.strftime("%Y-%m-%d"),
        "| Predicted Consumption:",
        round(prediction, 2),
        "MU"
    )


# ==========================================
# 5. SAVE FORECAST RESULTS
# ==========================================

forecast_df = pd.DataFrame(forecast_results)

os.makedirs("reports/ml", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("ml/models", exist_ok=True)

excel_path = "reports/ml/15_Day_Electricity_Forecast.xlsx"

csv_path = "data/processed/15_Day_Electricity_Forecast.csv"

model_path = "ml/models/final_linear_regression_model.joblib"

forecast_df.to_excel(
    excel_path,
    index=False
)

forecast_df.to_csv(
    csv_path,
    index=False
)

joblib.dump(final_model, model_path)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n========== FORECAST COMPLETED ==========")

print("\nForecast Period:")
print(
    future_dates[0].date(),
    "to",
    future_dates[-1].date()
)

print("\nForecast Results:")
print(forecast_df.to_string(index=False))

print("\nExcel Report Saved:", excel_path)
print("CSV Report Saved:", csv_path)
print("Final Model Saved:", model_path)

print("\nTotal Forecast Days:", len(forecast_df))
print("Average Predicted Consumption:",
      round(forecast_df["Predicted Energy Met (MU)"].mean(), 2), "MU")
