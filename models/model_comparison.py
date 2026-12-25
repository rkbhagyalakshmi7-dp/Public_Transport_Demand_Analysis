import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from xgboost import XGBRegressor

# Load dataset
data = pd.read_csv("data/passenger_data.csv")

# Prepare data
data["date"] = pd.to_datetime(data["date"])

data["month"] = data["date"].dt.month
data["day_number"] = data["date"].dt.dayofweek

data = pd.get_dummies(data, columns=["route"], dtype=int)

X = data.drop(
    ["date", "day", "passengers"],
    axis=1
)

y = data["passengers"]

# Split data chronologically
order = data.sort_values("date").index
split = int(len(order) * 0.8)

train_index = order[:split]
test_index = order[split:]

X_train = X.loc[train_index]
X_test = X.loc[test_index]

y_train = y.loc[train_index]
y_test = y.loc[test_index]

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []

# Train and evaluate models
for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, prediction
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, prediction)
    )

    r2 = r2_score(
        y_test, prediction
    )

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 3)
    })

# Display results
result_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(result_df.to_string(index=False))

# Save results
result_df.to_csv(
    "models/model_results.csv",
    index=False
)

print("\nComparison completed successfully!")