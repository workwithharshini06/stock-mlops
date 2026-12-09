"""Step 3b: LSTM on the last 60 days of features, predicting the next-day return."""
import json, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import security
from .config import SEQ_COLS, WINDOW, data_path, model_dir
from .train import evaluate_prices


def build_sequences(X, idxs):
    return np.array([X[i - WINDOW + 1: i + 1] for i in idxs])


def train_lstm(ticker="AAPL", epochs=25):
    try:
        from tensorflow import keras
    except ImportError:
        print("TensorFlow not installed: skipping LSTM (pip install tensorflow)")
        return None
    ticker = ticker.upper()
    df = pd.read_csv(data_path(ticker, "processed"), parse_dates=["Date"])
    n = len(df.dropna(subset=["Target"]))
    split = int(n * 0.8)                              # same test rows as the ML models -> fair comparison
    scaler = StandardScaler().fit(df[SEQ_COLS].iloc[:split])
    Xs = scaler.transform(df[SEQ_COLS])
    ret = ((df["Target"] / df["Close"] - 1) * 100).values   # percent, for stable training
    tr, te = list(range(WINDOW - 1, split)), list(range(split, n))
    Xtr, ytr, Xte = build_sequences(Xs, tr), ret[tr], build_sequences(Xs, te)

    keras.utils.set_random_seed(42)
    model = keras.Sequential([keras.layers.Input((WINDOW, len(SEQ_COLS))),
                              keras.layers.LSTM(48, return_sequences=True), keras.layers.Dropout(0.2),
                              keras.layers.LSTM(24), keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(Xtr, ytr, epochs=epochs, batch_size=32, validation_split=0.1, shuffle=False, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
    pred_ret = model.predict(Xte, verbose=0).ravel() / 100
    close_te, actual_te = df["Close"].values[te], df["Target"].values[te]
    metrics = evaluate_prices(close_te, actual_te, close_te * (1 + pred_ret))

    out = model_dir(ticker)
    model.save(os.path.join(out, "lstm_model.keras"))
    joblib.dump(scaler, os.path.join(out, "scaler.pkl"))
    json.dump(metrics, open(os.path.join(out, "lstm_metrics.json"), "w"), indent=2)
    block = security.record_training(ticker, "LSTM", ["lstm_model.keras", "scaler.pkl", "lstm_metrics.json"], metrics)
    print(f"[{ticker}] LSTM RMSE={metrics['rmse']} block #{block['index']}")
    return metrics


if __name__ == "__main__":
    train_lstm(sys.argv[1] if len(sys.argv) > 1 else "AAPL")
