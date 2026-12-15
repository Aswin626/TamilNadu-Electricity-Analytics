
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_PATH = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_PATH / "data" / "processed" /
    "Electricity_ML_Dataset.csv"
)

MODEL_PATH = PROJECT_PATH / "ml" / "models"
REPORT_PATH = PROJECT_PATH / "reports" / "ml"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading ML dataset...")

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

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
# 3. CHRONOLOGICAL TRAIN TEST SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

test_dates = df["Date"].iloc[split_index:]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================
# 4. INITIALIZE REGRESSION MODELS
# ==========================================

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

# ==========================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
predictions = {}

print("\n========== MODEL TRAINING STARTED ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    mape = mean_absolute_percentage_error(
        y_test, y_pred
    ) * 100

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE_Percent": round(mape, 4),
        "R2_Score": round(r2, 4)
    })

    predictions[name] = y_pred

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("MAPE:", round(mape, 4), "%")
    print("R2 Score:", round(r2, 4))

# ==========================================
# 6. MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="RMSE"
).reset_index(drop=True)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# ==========================================
# 7. SELECT BEST MODEL
# ==========================================

best_model_name = comparison.iloc[0]["Model"]
best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# ==========================================
# 8. SAVE BEST MODEL
# ==========================================

model_file = MODEL_PATH / "best_electricity_model.joblib"

joblib.dump(
    {
        "model": best_model,
        "features": features,
        "model_name": best_model_name
    },
    model_file
)

print("\nBest model saved:", model_file)

# ==========================================
# 9. SAVE PREDICTION RESULTS
# ==========================================

best_predictions = predictions[best_model_name]

prediction_results = pd.DataFrame({
    "Date": test_dates.values,
    "Actual_Energy_MU": y_test.values,
    "Predicted_Energy_MU": best_predictions,
    "Absolute_Error": np.abs(
        y_test.values - best_predictions
    ),
    "Percentage_Error": (
        np.abs(y_test.values - best_predictions)
        / y_test.values
    ) * 100
})

# ==========================================
# 10. EXPORT EXCEL REPORTS
# ==========================================

with pd.ExcelWriter(
    REPORT_PATH / "ML_Model_Comparison.xlsx",
    engine="openpyxl"
) as writer:

    comparison.to_excel(
        writer,
        sheet_name="Model Comparison",
        index=False
    )

    prediction_results.to_excel(
        writer,
        sheet_name="Best Model Predictions",
        index=False
    )

print("\nExcel report saved successfully!")

print("\n========== STEP 3 COMPLETED ==========")
