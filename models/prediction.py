import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib
# Load dataset
data = pd.read_csv("data/passenger_data.csv")

# Convert date into numerical features
data["date"] = pd.to_datetime(data["date"])

data["month"] = data["date"].dt.month

data["day_number"] = data["date"].dt.dayofweek

# Convert route names into numerical values
data = pd.get_dummies(data, columns=["route"], dtype=int)

# Select input features
X = data.drop(
    ["date", "day", "passengers"],
    axis=1
)

# Target variable
y = data["passengers"]

print("Dataset prepared successfully!")
print(X.head())
# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data:", len(X_train))
print("Testing data:", len(X_test))
# Create Linear Regression model
linear_model = LinearRegression()

# Train model
linear_model.fit(X_train, y_train)

# Predict passengers
linear_prediction = linear_model.predict(X_test)

print("\nLINEAR REGRESSION")
print("Prediction completed!")
# Create Random Forest model
random_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
random_model.fit(X_train, y_train)

# Predict passengers
random_prediction = random_model.predict(X_test)

print("\nRANDOM FOREST")
print("Prediction completed!")
# Evaluate Random Forest

mae = mean_absolute_error(
    y_test,
    random_prediction
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        random_prediction
    )
)

r2 = r2_score(
    y_test,
    random_prediction
)

print("\nMODEL PERFORMANCE")

print("MAE:", mae)

print("RMSE:", rmse)

print("R2 Score:", r2)
# Save trained model
joblib.dump(
    random_model,
    "models/passenger_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY!")