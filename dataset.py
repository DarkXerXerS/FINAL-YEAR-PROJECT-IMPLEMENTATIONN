import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

n_samples = 15000

data = pd.DataFrame()

start_date = datetime(2023, 1, 1)
data["Date"] = [start_date + timedelta(days=int(i % 1095)) for i in range(n_samples)]

data["Electricity_Usage"] = np.random.randint(4000, 25000, n_samples)
data["Generator_Diesel"] = np.random.randint(50, 2000, n_samples)
data["Staff_Count"] = np.random.randint(300, 2500, n_samples)
data["Student_Count"] = np.random.randint(2000, 18000, n_samples)
data["Vehicle_Count"] = np.random.randint(100, 1500, n_samples)
data["Petrol_Consumption"] = np.random.randint(20, 500, n_samples)
data["Water_Consumption"] = np.random.randint(20000, 300000, n_samples)
data["Waste_Generated"] = np.random.randint(100, 4000, n_samples)
data["Cafeteria_Gas"] = np.random.randint(10, 500, n_samples)
data["Renewable_Energy"] = np.random.randint(0, 5000, n_samples)
data["Temperature"] = np.round(np.random.uniform(24, 38, n_samples), 2)
data["Humidity"] = np.round(np.random.uniform(40, 95, n_samples), 2)
data["Academic_Activity_Level"] = np.random.randint(1, 6, n_samples)

electricity_emission = data["Electricity_Usage"] * 0.43
diesel_emission = data["Generator_Diesel"] * 2.68
petrol_emission = data["Petrol_Consumption"] * 2.31
waste_emission = data["Waste_Generated"] * 0.57
gas_emission = data["Cafeteria_Gas"] * 3.0
renewable_offset = data["Renewable_Energy"] * 0.43

noise = np.random.normal(0, 200, n_samples)

data["Carbon_Emission"] = (
    electricity_emission
    + diesel_emission
    + petrol_emission
    + waste_emission
    + gas_emission
    - renewable_offset
    + noise
).round(2)

data.to_csv("kwasu_carbon_emission_dataset_15000.csv", index=False)

print("Dataset generated successfully!")
print(data.head())
print(f"Shape: {data.shape}")