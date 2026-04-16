import pandas as pd

def load_data(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna()
    df = df[df["qty_sold"] >= 0]
    return df