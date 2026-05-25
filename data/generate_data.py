"""
Generates synthetic vehicle data based on patterns from the
Canada Fuel Consumption dataset (Natural Resources Canada, public domain).
"""
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
n = 1500

engine_size = np.random.choice([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.5,
                                  3.0, 3.5, 4.0, 4.6, 5.0, 6.2], n, p=[
    0.05, 0.08, 0.10, 0.12, 0.12, 0.12, 0.08, 0.08,
    0.07, 0.07, 0.04, 0.03, 0.02, 0.02])
cylinders = np.where(engine_size <= 1.4, 3,
            np.where(engine_size <= 2.0, 4,
            np.where(engine_size <= 3.0, 6, 8)))
cylinders = cylinders + np.random.choice([0, 0, 0, 2], n)

fuel_type = np.random.choice(["X", "Z", "D", "E"], n, p=[0.55, 0.25, 0.12, 0.08])
vehicle_class = np.random.choice(
    ["Compact", "Mid-size", "Full-size", "SUV: Small", "SUV: Standard", "Pickup"],
    n, p=[0.20, 0.22, 0.12, 0.18, 0.15, 0.13])

# Fuel consumption correlated with engine size + noise
city_fc = 7.5 + engine_size * 1.8 + np.random.normal(0, 1.2, n)
city_fc = np.clip(city_fc, 5.0, 22.0)
hwy_fc = city_fc * np.random.uniform(0.65, 0.80, n)
combined_fc = 0.55 * city_fc + 0.45 * hwy_fc

# CO2 based on combined fuel consumption (roughly 2.31 * FC for gasoline)
co2_factor = np.where(fuel_type == "D", 2.68, np.where(fuel_type == "E", 1.61, 2.31))
co2 = combined_fc * co2_factor + np.random.normal(0, 4, n)
co2 = np.clip(co2, 96, 522).astype(int)

df = pd.DataFrame({
    "engine_size_l": engine_size,
    "cylinders": cylinders,
    "fuel_type": fuel_type,
    "vehicle_class": vehicle_class,
    "fuel_consumption_city": city_fc.round(1),
    "fuel_consumption_hwy": hwy_fc.round(1),
    "fuel_consumption_combined": combined_fc.round(1),
    "co2_emissions_g_per_km": co2,
})

Path("data").mkdir(exist_ok=True)
df.to_csv("data/co2_canada.csv", index=False)
print(f"Generated {len(df):,} vehicle records → data/co2_canada.csv")
