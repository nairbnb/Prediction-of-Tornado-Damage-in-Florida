import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# bring data
population_df = pd.read_csv("population_florida.csv")

# preprocessing
for col in population_df.columns[1:]:
    population_df[col] = population_df[col].astype(str).str.replace(",", "").astype(int)

pop_long = population_df.melt(id_vars=["NAME"], var_name="Year", value_name="Population")
pop_long["Year"] = pop_long["Year"].astype(int)
pop_long = pop_long[pop_long["Year"] >= 2015]

# linear regression
X = pop_long[["Year"]].values
y = pop_long["Population"].values
model = LinearRegression()
model.fit(X, y)
years_extended = np.array(range(2015, 2028)).reshape(-1, 1)
predictions = model.predict(years_extended)

# visualization
plt.figure(figsize=(10, 5))
plt.scatter(pop_long["Year"], pop_long["Population"], label="Population (actual)", color="blue")
plt.plot(years_extended, predictions, label="Population (predicted)", color="blue", linestyle="--")

plt.title("Florida Population Trend (2015–2024 + Forecast)")
plt.xlabel("Year")
plt.ylabel("Population")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
