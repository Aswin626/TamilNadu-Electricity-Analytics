
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading ML dataset...")

df = pd.read_csv("data/processed/Electricity_ML_Dataset.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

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


# ==========================================
# 2. CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

test_dates = df["Date"].iloc[split_index:]

print("\n========== DATA SPLIT ==========")
print("Total Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print(
    "Training Date Range:",
    df["Date"].iloc[0].date(),
    "to",
    df["Date"].iloc[split_index - 1].date()
)

print(
    "Testing Date Range:",
    df["Date"].iloc[split_index].date(),
    "to",
    df["Date"].iloc[-1].date()
)


# ==========================================
# 3. RANDOM FOREST HYPERPARAMETER TUNING
# ==========================================

print("\n========== RANDOM FOREST TUNING STARTED ==========")

parameter_grid = {
    "n_estimators": [200, 300, 500],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": [0.7, 1.0]
}

time_cv = TimeSeriesSplit(n_splits=5)

random_forest = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

grid_search = GridSearchCV(
    estimator=random_forest,
    param_grid=parameter_grid,
    cv=time_cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=1,
    refit=True
)

# IMPORTANT:
# Tuning uses only training records.
# The final testing records are not used here.

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\n========== BEST PARAMETERS ==========")
print(grid_search.best_params_)

print("\nBest Cross-Validation RMSE:")
print(round(-grid_search.best_score_, 4))


# ==========================================
# 4. EVALUATE MODELS ON UNTOUCHED TEST DATA
# ==========================================

print("\n========== FINAL HOLDOUT EVALUATION ==========")

models = {
    "Linear Regression": LinearRegression(),

    "Original Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "Tuned Random Forest": best_model
}

comparison_results = []
tuned_predictions = None

for model_name, model in models.items():

    print(f"\nEvaluating {model_name}...")

    # Train only on the first 370 records
    model.fit(X_train, y_train)

    # Predict the untouched final 93 records
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    mape = np.mean(
        np.abs(
            (y_test.to_numpy() - predictions) /
            y_test.to_numpy()
        )
    ) * 100

    r2 = r2_score(y_test, predictions)

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("MAPE:", round(mape, 4), "%")
    print("R2 Score:", round(r2, 4))

    comparison_results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "R2 Score": r2
    })

    if model_name == "Tuned Random Forest":

        tuned_predictions = pd.DataFrame({
            "Date": test_dates.to_numpy(),
            "Actual Energy (MU)": y_test.to_numpy(),
            "Predicted Energy (MU)": predictions,
            "Absolute Error": np.abs(
                y_test.to_numpy() - predictions
            ),
            "Percentage Error (%)": (
                np.abs(
                    y_test.to_numpy() - predictions
                ) / y_test.to_numpy()
            ) * 100
        })


# ==========================================
# 5. SAVE MODEL AND REPORTS
# ==========================================

os.makedirs("reports/ml", exist_ok=True)
os.makedirs("ml/models", exist_ok=True)

comparison_df = pd.DataFrame(comparison_results)

cv_results = pd.DataFrame(grid_search.cv_results_)
cv_results["CV_RMSE"] = -cv_results["mean_test_score"]

cv_results = cv_results.sort_values(
    "rank_test_score"
)

report_path = "reports/ml/Corrected_Random_Forest_Tuning.xlsx"

with pd.ExcelWriter(report_path, engine="openpyxl") as writer:

    comparison_df.to_excel(
        writer,
        sheet_name="Model Comparison",
        index=False
    )

    tuned_predictions.to_excel(
        writer,
        sheet_name="Tuned Predictions",
        index=False
    )

    cv_results.to_excel(
        writer,
        sheet_name="CV Results",
        index=False
    )

model_path = "ml/models/corrected_tuned_random_forest.joblib"

joblib.dump(best_model, model_path)

print("\n========== PROCESS COMPLETED ==========")

print("Corrected report saved:", report_path)
print("Corrected model saved:", model_path)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))
