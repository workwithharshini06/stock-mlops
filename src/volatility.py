"""Volatility forecasting: predict the next 5 days' realised volatility (HAR-style model),
evaluated by walk-forward testing against naive persistence baselines.
Unlike price direction, volatility clusters, so it is genuinely forecastable."""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .config import data_path

H = 5  # forecast horizon in trading days


def make_frame(ticker):
    df = pd.read_csv(data_path(ticker), parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    r = df["Close"].pct_change()
    f = pd.DataFrame({"Date": df["Date"], "v5": r.rolling(5).std(), "v20": r.rolling(20).std(),
                      "v60": r.rolling(60).std()})
    f["target"] = r.rolling(H).std().shift(-H)          # std of returns over the NEXT 5 days
    return f.dropna(subset=["v5", "v20", "v60"]).reset_index(drop=True)


def walk_forward_vol(ticker="AAPL", folds=5, min_train=500):
    f = make_frame(ticker)
    d = f.dropna(subset=["target"]).reset_index(drop=True)
    X, y = d[["v5", "v20", "v60"]].values, d["target"].values
    size, rows = (len(d) - min_train) // folds, []
    for k in range(folds):
        a = min_train + k * size
        b = len(d) if k == folds - 1 else a + size
        model = LinearRegression().fit(X[:a - H], y[:a - H])   # stop H rows early: no peeking into the test period
        rm = lambda p: float(np.sqrt(np.mean((y[a:b] - p) ** 2)) * 100)
        rows.append({"fold": k + 1, "test_from": d["Date"][a].date(), "test_to": d["Date"][b - 1].date(),
                     "model_rmse_%": round(rm(model.predict(X[a:b])), 4),
                     "naive_v5_%": round(rm(d["v5"][a:b].values), 4),
                     "naive_v20_%": round(rm(d["v20"][a:b].values), 4),
                     "long_run_mean_%": round(rm(y[:a - H].mean()), 4)})
    out = pd.DataFrame(rows)
    base = out[["naive_v5_%", "naive_v20_%", "long_run_mean_%"]].min(axis=1)   # strictest baseline per fold
    out["beats_all"] = out["model_rmse_%"] < base
    return out


def predict_next_vol(ticker="AAPL"):
    """Fit on all history and forecast the next 5-day volatility (daily %, and annualised %)."""
    f = make_frame(ticker)
    d = f.dropna(subset=["target"])
    m = LinearRegression().fit(d[["v5", "v20", "v60"]].values, d["target"].values)
    v = float(m.predict(f[["v5", "v20", "v60"]].tail(1).values)[0])
    return {"daily_vol_pct": round(v * 100, 3), "annualised_vol_pct": round(float(v * np.sqrt(252) * 100), 2)}


if __name__ == "__main__":
    t = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    res = walk_forward_vol(t)
    print(res.to_string(index=False))
    print(f"\n{t}: volatility model beat all 3 baselines in {int(res['beats_all'].sum())} of {len(res)} folds")
    print("Next 5-day volatility forecast:", predict_next_vol(t))