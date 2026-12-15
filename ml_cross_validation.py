
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Project paths
PROJECT_PATH = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_PATH
    / "data"
    / "processed"
    / "Electricity_ML_Dataset.csv"
)

OUTPUT_PATH = PROJECT_PATH / "reports" / "ml"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# Load dataset
print("\nLoading ML dataset...")

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)


# Features and target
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

target = "Energy Met (MU)"

X = df[features]
y = df[target]


# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        random_state=42
    )
}


# Time-series cross-validation
tscv = TimeSeriesSplit(n_splits=5)

all_results = []

print("\n========== CROSS-VALIDATION STARTED ==========")

for model_name, model in models.items():

    print(f"\nTesting {model_name}...")

    fold_results = []

    for fold, (train_index, test_index) in enumerate(
        tscv.split(X), start=1
    ):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # Train model
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        mape = np.mean(
            np.abs(
                (y_test.to_numpy() - predictions)
                / y_test.to_numpy()
            )
        ) * 100

        r2 = r2_score(y_test, predictions)

        fold_results.append({
            "Model": model_name,
            "Fold": fold,
            "Training_Records": len(train_index),
            "Testing_Records": len(test_index),
            "Test_Start_Date": df.iloc[test_index[0]]["Date"],
            "Test_End_Date": df.iloc[test_index[-1]]["Date"],
            "MAE": mae,
            "RMSE": rmse,
            "MAPE_Percent": mape,
            "R2_Score": r2
        })

        print(
            f"Fold {fold} | "
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | "
            f"MAPE: {mape:.4f}% | "
            f"R2: {r2:.4f}"
        )

    all_results.extend(fold_results)


# Create detailed results
results_df = pd.DataFrame(all_results)


# Calculate average performance
summary_df = (
    results_df
    .groupby("Model")
    .agg({
        "MAE": "mean",
        "RMSE": "mean",
        "MAPE_Percent": "mean",
        "R2_Score": "mean"
    })
    .reset_index()
)

summary_df = summary_df.sort_values("RMSE")


# Display results
print("\n========== CROSS-VALIDATION SUMMARY ==========")

print(summary_df.to_string(index=False))


# Identify best model
best_model = summary_df.iloc[0]["Model"]

print("\nBest Model Based on Average RMSE:", best_model)


# Export Excel report
output_file = OUTPUT_PATH / "Time_Series_Cross_Validation.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

    summary_df.to_excel(
        writer,
        sheet_name="Model Summary",
        index=False
    )

    results_df.to_excel(
        writer,
        sheet_name="Fold Results",
        index=False
    )


print("\nExcel report saved successfully!")
print("Output:", output_file)

print("\n========== CROSS-VALIDATION COMPLETED ==========")
