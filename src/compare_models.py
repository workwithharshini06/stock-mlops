"""Model comparison: naive baseline vs best ML model vs LSTM, on the same held-out test days."""
import json, os, sys

import pandas as pd

from .config import model_dir


def compare(ticker="AAPL"):
    d = model_dir(ticker)
    m = json.load(open(os.path.join(d, "metrics.json")))
    rows = {"Naive (tomorrow = today)": {**m["naive"], "directional_acc": None}, m["best"] + " (best ML)": m["ml"]}
    for k, v in m["all_ml"].items():
        if k != m["best"]:
            rows[k] = v
    lp = os.path.join(d, "lstm_metrics.json")
    if os.path.exists(lp):
        rows["LSTM"] = json.load(open(lp))
    return pd.DataFrame(rows).T.rename(columns={"rmse": "RMSE", "mae": "MAE", "mape": "MAPE %", "directional_acc": "Direction acc"})


if __name__ == "__main__":
    print(compare(sys.argv[1] if len(sys.argv) > 1 else "AAPL").to_string())
