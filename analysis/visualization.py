import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("data/passenger_data.csv")

# Set graph style
sns.set_theme(style="whitegrid")

# 1. Route-wise passenger analysis
plt.figure(figsize=(8, 5))

sns.barplot(
    data=data,
    x="route",
    y="passengers",
    estimator=sum
)

plt.title("Route Wise Passenger Demand")
plt.xlabel("Bus Routes")
plt.ylabel("Total Passengers")

plt.savefig("analysis/route_analysis.png")
plt.show()


# 2. Peak hour analysis
plt.figure(figsize=(8, 5))

hour_data = data.groupby("hour")["passengers"].sum()

hour_data.plot(kind="bar")

plt.title("Peak Hour Passenger Demand")
plt.xlabel("Travel Hour")
plt.ylabel("Total Passengers")

plt.savefig("analysis/peak_hour.png")
plt.show()


# 3. Passenger demand distribution
plt.figure(figsize=(8, 5))

sns.histplot(data["passengers"], bins=10, kde=True)

plt.title("Passenger Demand Distribution")
plt.xlabel("Number of Passengers")
plt.ylabel("Frequency")

plt.savefig("analysis/passenger_distribution.png")
plt.show()

print("All graphs created successfully!")