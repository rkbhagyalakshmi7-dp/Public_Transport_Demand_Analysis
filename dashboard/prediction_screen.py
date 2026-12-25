import streamlit as st
import pandas as pd
import joblib

st.title("🚌 Passenger Demand Prediction")

st.write("Predict future bus passenger demand")

# Load trained model
model = joblib.load("models/passenger_model.pkl")

# User inputs
route = st.selectbox(
    "Select Bus Route",
    ["Route A", "Route B"]
)

hour = st.selectbox(
    "Select Travel Hour",
    list(range(7, 11))
)

date = st.date_input("Select Travel Date")

temperature = st.number_input(
    "Temperature",
    min_value=0,
    max_value=50,
    value=25
)

rainfall = st.number_input(
    "Rainfall",
    min_value=0,
    max_value=100,
    value=2
)

# Prediction button
if st.button("Predict Passenger Demand"):

    month = date.month
    day_number = date.weekday()

    # Prepare input in the same feature order
    input_data = pd.DataFrame([{
        "hour": hour,
        "temperature": temperature,
        "rainfall": rainfall,
        "month": month,
        "day_number": day_number,
        "route_Route A": int(route == "Route A"),
        "route_Route B": int(route == "Route B")
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated Passengers: {max(0, round(prediction))}"
    )