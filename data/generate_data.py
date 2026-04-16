import pandas as pd
import numpy as np

np.random.seed(42)

dates = pd.date_range(start="2022-01-01", end="2023-12-31")
data = []

for store in range(1, 4):  # 3 stores
    for item in range(1, 6):  # 5 items
        base_demand = np.random.randint(20, 50)

        for date in dates:
            seasonality = 10 if date.month in [11, 12] else 0  # festive boost
            weekend = 5 if date.weekday() >= 5 else 0

            qty = base_demand + seasonality + weekend + np.random.randint(-5, 5)

            data.append([store, item, date, max(qty, 0)])

df = pd.DataFrame(data, columns=["store_id", "item_id", "date", "qty_sold"])

df.to_csv("data/retail_data.csv", index=False)

print("Dataset created successfully!")