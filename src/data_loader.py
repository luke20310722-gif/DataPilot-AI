import pandas as pd

def load_data():
    df = pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")
    return df