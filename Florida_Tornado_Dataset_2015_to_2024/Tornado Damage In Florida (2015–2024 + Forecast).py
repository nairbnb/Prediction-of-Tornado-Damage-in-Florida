import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# bring data
df = pd.read_csv("florida_storm_data_search_results_2015-2024.csv", encoding="cp1252")

# preprocessing
df["TOTAL_DAMAGE"] = df["DAMAGE_PROPERTY_NUM"].fillna(0) + df["DAMAGE_CROPS_NUM"].fillna(0)

# Extract year from date field
df["YEAR"] = pd.to_datetime(df["BEGIN_DATE"], errors='coerce').dt.year

# Aggregate total damage by year
yearly_dmg = (
    df[df["YEAR"].between(2015, 2024)]
    .groupby("YEAR")["TOTAL_DAMAGE"]
    .sum()
    .reset_index()
)

# Apply linear regression and generate predictions
X = yearly_dmg[["YEAR"]]
y = yearly_dmg["TOTAL_DAMAGE"]
model = LinearRegression().fit(X, y)
future_years = np.arange(2015, 2028).reshape(-1, 1)
predictions = model.predict(future_years)

# visualization
plt.figure(figsize=(10, 5))
plt.scatter(yearly_dmg["YEAR"], yearly_dmg["TOTAL_DAMAGE"] / 1e6, label="Total Damage (actual)", color="purple")
plt.plot(future_years, predictions / 1e6, label="Predicted Damage", color="purple", linestyle="--")
plt.title("Tornado Damage in Florida (2015–2024 + Forecast)")
plt.xlabel("Year")
plt.ylabel("Total Damage (Million USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()