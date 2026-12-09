"""Step 3: train ML models (Random Forest, XGBoost) to predict the next-day return; keep the best."""
import json, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import security
from .config import FEATURES, data_path, model_dir

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None


def evaluate_prices(close, actual, pred):
    close, actual, pred = map(np.asarray, (close, actual, pred))
    return {"rmse": round(float(np.sqrt(np.mean((actual - pred) ** 2))), 4),
            "mae": round(float(np.mean(np.abs(actual - pred))), 4),
            "mape": round(float(np.mean(np.abs(actual - pred) / actual) * 100), 4),
            "directional_acc": round(float(np.mean(np.sign(pred - close) == np.sign(actual - close))), 4)}


def train(ticker="AAPL"):
    ticker = ticker.upper()
    df = pd.read_csv(data_path(ticker, "processed"), parse_dates=["Date"])
    d = df.dropna(subset=["Target"]).reset_index(drop=True)
    y_ret = d["Target"] / d["Close"] - 1
    split = int(len(d) * 0.8)                       # time-ordered split: never shuffle time series
    Xtr, Xte, ytr = d[FEATURES][:split], d[FEATURES][split:], y_ret[:split]
    close_te, actual_te = d["Close"][split:], d["Target"][split:]

    cands = {"RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)}
    if XGBRegressor:
        cands["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=.8, random_state=42, n_jobs=2)
    results = {}
    for name, m in cands.items():
        m.fit(Xtr, ytr)
        results[name] = evaluate_prices(close_te, actual_te, close_te * (1 + m.predict(Xte)))
    best = min(results, key=lambda k: results[k]["rmse"])
    naive = evaluate_prices(close_te, actual_te, close_te)   # "tomorrow = today" baseline to beat

    final = cands[best].fit(d[FEATURES], y_ret)              # refit on all data for deployment
    out = model_dir(ticker)
    joblib.dump({"model": final, "name": best, "features": FEATURES}, os.path.join(out, "model.pkl"))
    summary = {"best": best, "ml": results[best], "all_ml": results, "naive": naive,
               "train_rows": split, "test_rows": len(d) - split}
    json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    block = security.record_training(ticker, "ML", ["model.pkl", "metrics.json"], {"model": best, **results[best]})
    print(f"[{ticker}] best={best} RMSE={results[best]['rmse']} (naive {naive['rmse']}) block #{block['index']}")
    return summary


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "AAPL")
