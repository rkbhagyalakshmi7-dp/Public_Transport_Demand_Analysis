import pandas as pd

# Load passenger dataset
data = pd.read_csv("data/passenger_data.csv")

# Display complete dataset
print("\nPASSENGER DATA")
print(data)

# Total passengers
total = data["passengers"].sum()

print("\nTotal Passengers:", total)

# Average passengers
average = data["passengers"].mean()

print("Average Passengers:", average)

# Route analysis
route_analysis = data.groupby("route")["passengers"].sum()

print("\nROUTE ANALYSIS")
print(route_analysis)

# Peak hour analysis
peak_hour = data.groupby("hour")["passengers"].sum()

print("\nPEAK HOUR ANALYSIS")
print(peak_hour)

print("\nDATA ANALYSIS COMPLETED!")