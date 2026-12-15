
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Project paths
PROJECT_PATH = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_PATH / "data" / "processed" /
    "Electricity_ML_Dataset.csv"
)

# 2. Load ML dataset
df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])

# 3. Select input features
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

# 4. Chronological 80/20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 5. Display results
print("\n========== TRAIN TEST SPLIT ==========")

print("Total Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nTraining Date Range:")
print(df["Date"].iloc[0], "to", df["Date"].iloc[split_index - 1])

print("\nTesting Date Range:")
print(df["Date"].iloc[split_index], "to", df["Date"].iloc[-1])

print("\nTraining and Testing split completed!")
