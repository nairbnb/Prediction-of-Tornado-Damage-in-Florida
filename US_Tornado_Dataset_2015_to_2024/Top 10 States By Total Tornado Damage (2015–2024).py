import pandas as pd
import matplotlib.pyplot as plt

# bring data
tornado_df = pd.read_excel("US_Tornado_Dataset_2015_to_2024.xlsx")

# Standardize column names (convert to uppercase)
tornado_df.columns = tornado_df.columns.str.upper()

# convert damage values from string to numeric format
def parse_damage(value):
    if pd.isna(value) or value == "":
        return 0
    value = str(value).upper().strip()
    if value.endswith("K"):
        return float(value[:-1]) * 1e3
    elif value.endswith("M"):
        return float(value[:-1]) * 1e6
    elif value.replace(".", "").isnumeric():
        return float(value)
    else:
        return 0

# Process and clean damage amount fields
tornado_df["DAMAGE_PROPERTY_NUM"] = tornado_df["DAMAGE_PROPERTY"].apply(parse_damage)
tornado_df["DAMAGE_CROPS_NUM"] = tornado_df["DAMAGE_CROPS"].apply(parse_damage)
tornado_df["TOTAL_DAMAGE"] = tornado_df["DAMAGE_PROPERTY_NUM"] + tornado_df["DAMAGE_CROPS_NUM"]

# Calculate total tornado damage by state
damage_by_state = (
    tornado_df.groupby("STATE")["TOTAL_DAMAGE"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

# Visualize the results
plt.figure(figsize=(12, 6))
plt.bar(damage_by_state["STATE"], damage_by_state["TOTAL_DAMAGE"] / 1e6, color="crimson")
plt.title("Top 10 States by Total Tornado Damage (2015–2024)")
plt.xlabel("State")
plt.ylabel("Total Damage (Million USD)")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.tight_layout()
plt.show()
