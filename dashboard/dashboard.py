
import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="Transport Intelligence",
    page_icon="🚌",
    layout="wide"
)

# Load data
data = pd.read_csv("data/passenger_data.csv")

# Header
st.title("🚌 Transport Intelligence")
st.caption("Public Transport Demand Analytics Dashboard")

# Sidebar
st.sidebar.title("Dashboard Filters")

routes = st.sidebar.multiselect(
    "Select Routes",
    data["route"].unique(),
    default=list(data["route"].unique())
)

filtered = data[data["route"].isin(routes)]

if filtered.empty:
    st.warning("Please select at least one route.")
    st.stop()

# Summary cards
total = filtered["passengers"].sum()
average = round(filtered["passengers"].mean(), 2)
busy_hour = filtered.groupby("hour")["passengers"].sum().idxmax()

c1, c2, c3 = st.columns(3)

c1.metric("Total Passengers", total)
c2.metric("Average Passengers", average)
c3.metric("Busiest Hour", f"{busy_hour}:00")

st.divider()

# Route Analysis
st.subheader("1. Route Analysis")

route_data = (
    filtered.groupby("route")["passengers"]
    .sum().reset_index()
)

fig1 = px.bar(
    route_data,
    x="route",
    y="passengers",
    color="route",
    title="Passenger Demand by Route",
    text_auto=True
)

st.plotly_chart(fig1, width="stretch")

# Peak Hour Analysis
st.subheader("2. Peak Hour Analysis")

hour_data = (
    filtered.groupby("hour")["passengers"]
    .sum().reset_index()
)

fig2 = px.line(
    hour_data,
    x="hour",
    y="passengers",
    markers=True,
    title="Passenger Demand by Hour"
)

st.plotly_chart(fig2, width="stretch")

# Weather Analysis
st.subheader("3. Weather Analysis")

fig3 = px.scatter(
    filtered,
    x="rainfall",
    y="passengers",
    color="route",
    title="Rainfall vs Passenger Demand"
)

st.plotly_chart(fig3, use_container_width=True)

# Day Analysis
st.subheader("4. Day-wise Passenger Analysis")

day_data = (
    filtered.groupby("day")["passengers"]
    .sum().reset_index()
)

fig4 = px.bar(
    day_data,
    x="day",
    y="passengers",
    color="day",
    title="Passenger Demand by Day"
)

st.plotly_chart(fig4, use_container_width=True)

# Model Comparison
st.subheader("5. Machine Learning Model Comparison")

if os.path.exists("models/model_results.csv"):
    results = pd.read_csv("models/model_results.csv")
    st.dataframe(results, use_container_width=True)

    fig5 = px.bar(
        results,
        x="Model",
        y="MAE",
        color="Model",
        title="Model Error Comparison"
    )
    st.plotly_chart(fig5, use_container_width=True)
else:
    st.info("Run models/model_comparison.py to see model results.")

# About
st.divider()
st.subheader("About This Project")
st.write(
    "An intelligent public transport analytics system "
    "that studies passenger demand, busy routes, peak hours "
    "and machine learning predictions."
)

st.success("Transport Intelligence Dashboard Loaded!")
