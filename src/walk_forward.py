"""Walk-forward evaluation: train on the past, test on the next block, roll forward, repeat."""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .config import FEATURES, data_path
from .train import evaluate_prices


def walk_forward(ticker="AAPL", folds=5, min_train=500):
    df = pd.read_csv(data_path(ticker, "processed"), parse_dates=["Date"])
    d = df.dropna(subset=["Target"]).reset_index(drop=True)
    ret = d["Target"] / d["Close"] - 1
    n = len(d)
    size = (n - min_train) // folds
    rows = []
    for k in range(folds):
        a = min_train + k * size                 # train on rows [0, a), test on rows [a, b)
        b = n if k == folds - 1 else a + size
        model = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=-1)
        model.fit(d[FEATURES][:a], ret[:a])
        close, actual = d["Close"][a:b], d["Target"][a:b]
        m = evaluate_prices(close, actual, close * (1 + model.predict(d[FEATURES][a:b])))
        base = evaluate_prices(close, actual, close)
        rows.append({"fold": k + 1, "test_from": d["Date"][a].date(), "test_to": d["Date"][b - 1].date(),
                     "model_rmse": m["rmse"], "naive_rmse": base["rmse"],
                     "direction_acc": m["directional_acc"], "beats_naive": m["rmse"] < base["rmse"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    res = walk_forward(t)
    print(res.to_string(index=False))
    print(f"\n{t}: model beat the naive baseline in {int(res['beats_naive'].sum())} of {len(res)} folds; "
          f"mean direction accuracy {res['direction_acc'].mean():.3f}")