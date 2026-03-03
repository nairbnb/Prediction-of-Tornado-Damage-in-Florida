import pandas as pd
import matplotlib.pyplot as plt


# bring data
tornado_df = pd.read_excel("US_Tornado_Dataset_2015_to_2024.xlsx")

# preprocessing
tornado_df.columns = tornado_df.columns.str.upper()

# Occurance number of tornado by states
tornado_counts = (
    tornado_df.groupby("STATE")
    .size()
    .sort_values(ascending=False)
    .head(10)
    .reset_index(name="TORNADO_COUNT")
)

# visualization
plt.figure(figsize=(12, 6))
plt.bar(tornado_counts["STATE"], tornado_counts["TORNADO_COUNT"], color="darkorange")
plt.title("Top 10 States by Tornado Frequency (2015–2024)")
plt.xlabel("State")
plt.ylabel("Number of Tornadoes")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.tight_layout()
plt.show()
