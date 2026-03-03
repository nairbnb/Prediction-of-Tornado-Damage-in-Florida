import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# bring data
housing_df = pd.read_csv("FLSTHPI.csv")
housing_df.columns = ["Year", "Housing_Index"]

# linear regression
X = housing_df[["Year"]].values
y = housing_df["Housing_Index"].values
model = LinearRegression()
model.fit(X, y)
years_extended = np.array(range(2015, 2028)).reshape(-1, 1)
predictions = model.predict(years_extended)

# Visualization
plt.figure(figsize=(10, 5))
plt.scatter(housing_df["Year"], housing_df["Housing_Index"], label="Housing Index (actual)", color="red")
plt.plot(years_extended, predictions, label="Housing Index (predicted)", color="red", linestyle="--")

plt.title("Florida Housing Price Index Trend (2015–2024 + Forecast)")
plt.xlabel("Year")
plt.ylabel("Housing Price Index")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


