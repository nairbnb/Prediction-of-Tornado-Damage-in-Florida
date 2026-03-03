import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load population data
pop_df = pd.read_csv("population_florida_2015-2024.csv")

# Clean column names and format
for col in pop_df.columns[1:]:
    pop_df[col] = pop_df[col].astype(str).str.replace(",", "").astype(int)

pop_long = pop_df.melt(id_vars=["NAME"], var_name="Year", value_name="Population")
pop_long["Year"] = pop_long["Year"].astype(int)
pop_long = pop_long[pop_long["Year"].between(2015, 2024)]

# Train model
X_pop = pop_long[["Year"]].values
y_pop = pop_long["Population"].values
model_pop = LinearRegression().fit(X_pop, y_pop)
predictions_pop = model_pop.predict(X_pop)

# Residuals
residuals_pop = y_pop - predictions_pop

# Plot residuals
plt.figure(figsize=(8, 4))
plt.scatter(predictions_pop, residuals_pop, color='purple', edgecolor='k')
plt.axhline(0, color='gray', linestyle='--')
plt.title("Residual Plot: Population Trend")
plt.xlabel("Predicted Population")
plt.ylabel("Residuals (Actual - Predicted)")
plt.grid(True)
plt.tight_layout()
plt.show()
