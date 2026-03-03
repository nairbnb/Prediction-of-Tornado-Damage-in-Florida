import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load housing data
housing_df = pd.read_csv("House Price Average.csv")
housing_df.columns = ["Year", "Housing_Index"]

# Prepare features and target
X = housing_df[["Year"]].values
y = housing_df["Housing_Index"].values

# Train model
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)

# Residuals
residuals = y - predictions

# Plot residuals
plt.figure(figsize=(8, 4))
plt.scatter(predictions, residuals, color='purple', edgecolor='k')
plt.axhline(0, color='gray', linestyle='--')
plt.title("Residual Plot: Housing Price Predictions")
plt.xlabel("Predicted Housing Index")
plt.ylabel("Residuals (Actual - Predicted)")
plt.grid(True)
plt.tight_layout()
plt.show()
