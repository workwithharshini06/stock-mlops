"""Step 4: prediction. Verifies model hashes, uses hash-map model lookup and prediction cache, logs for monitoring."""
import json, os

import joblib
import pandas as pd

from . import security
from .config import FEATURES, SEQ_COLS, WINDOW, data_path, model_dir
from .fetch_data import data_source


def _pack(name, last_close, ret, rmse):
    price = last_close * (1 + ret)
    return {"model": name, "price": round(price, 2), "change_pct": round(ret * 100, 3),
            "low": round(price - 1.96 * rmse, 2), "high": round(price + 1.96 * rmse, 2)}


def _ml(ticker, df, last_close):
    key = f"{ticker}:ml"
    b = security.MODELS.get(key)
    if b is None:
        security.verify(ticker, "model.pkl")
        b = joblib.load(os.path.join(model_dir(ticker), "model.pkl"))
        security.MODELS.put(key, b)
    metrics = json.load(open(os.path.join(model_dir(ticker), "metrics.json")))
    ret = float(b["model"].predict(df.iloc[[-1]][b["features"]])[0])
    return _pack(b["name"], last_close, ret, metrics["ml"]["rmse"]), metrics


def _lstm(ticker, df, last_close):
    d = model_dir(ticker)
    if not os.path.exists(os.path.join(d, "lstm_model.keras")):
        return None
    try:
        from tensorflow import keras
    except ImportError:
        return None
    for f in ("lstm_model.keras", "scaler.pkl"):
        security.verify(ticker, f)
    key = f"{ticker}:lstm"
    b = security.MODELS.get(key)
    if b is None:
        b = {"m": keras.models.load_model(os.path.join(d, "lstm_model.keras")), "s": joblib.load(os.path.join(d, "scaler.pkl"))}
        security.MODELS.put(key, b)
    seq = b["s"].transform(df[SEQ_COLS].iloc[-WINDOW:])[None]
    ret = float(b["m"].predict(seq, verbose=0)[0, 0]) / 100
    rmse = json.load(open(os.path.join(d, "lstm_metrics.json")))["rmse"]
    return _pack("LSTM", last_close, ret, rmse)


def predict(ticker="AAPL", log=True):
    ticker = ticker.upper()
    path = data_path(ticker, "processed")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No data for {ticker}. Run the pipeline first.")
    df = pd.read_csv(path, parse_dates=["Date"])
    as_of, last_close = df["Date"].iloc[-1], float(df["Close"].iloc[-1])
    key = f"{ticker}:{as_of.date()}"
    hit = security.PREDICTIONS.get(key)
    if hit:
        security.CACHE_STATS["hits"] += 1
        return {**hit, "cached": True}
    security.CACHE_STATS["misses"] += 1
    ml, metrics = _ml(ticker, df, last_close)
    res = {"ticker": ticker, "as_of": str(as_of.date()), "last_close": round(last_close, 2), "ml": ml,
           "lstm": _lstm(ticker, df, last_close), "sentiment": round(float(df["sentiment"].iloc[-1]), 3),
           "data_source": data_source(ticker), "integrity": "verified (SHA-256 matches blockchain record)",
           "cached": False}
    security.PREDICTIONS.put(key, res)
    if log:
        from .monitor import log_prediction
        log_prediction(ticker, as_of, ml["model"], ml["price"])
    return res
