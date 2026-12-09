"""Step 8: monitoring. Logs predictions, later compares with actual prices, flags degradation."""
import json, os, sys

import numpy as np
import pandas as pd

from .config import LOG_DIR, data_path, model_dir

LOG = os.path.join(LOG_DIR, "predictions.csv")


def log_prediction(ticker, as_of, model, predicted):
    row = pd.DataFrame([{"ticker": ticker.upper(), "as_of": pd.Timestamp(as_of).date(), "model": model, "predicted": predicted}])
    old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=row.columns)
    old = old[~((old["ticker"] == ticker.upper()) & (old["as_of"].astype(str) == str(row["as_of"][0])))]
    pd.concat([old, row]).to_csv(LOG, index=False)


def evaluate(ticker, window=30):
    ticker = ticker.upper()
    if not os.path.exists(LOG):
        return {"status": "INSUFFICIENT_DATA", "n": 0, "message": "No logged predictions yet."}
    log = pd.read_csv(LOG, parse_dates=["as_of"])
    log = log[log["ticker"] == ticker]
    prices = pd.read_csv(data_path(ticker), parse_dates=["Date"])
    rows = []
    for _, r in log.iterrows():
        later = prices[prices["Date"] > r["as_of"]]
        if len(later):
            actual = float(later["Close"].iloc[0])
            rows.append({"as_of": r["as_of"].date(), "predicted": r["predicted"], "actual": actual,
                         "ape_pct": abs(actual - r["predicted"]) / actual * 100})
    if len(rows) < 3:
        return {"status": "INSUFFICIENT_DATA", "n": len(rows),
                "message": f"Need 3+ resolved predictions (have {len(rows)}). They resolve as new trading days arrive."}
    recent = pd.DataFrame(rows).tail(window)
    train_mape = json.load(open(os.path.join(model_dir(ticker), "metrics.json")))["ml"]["mape"]
    live = float(recent["ape_pct"].mean())
    status = "DEGRADED" if live > max(2 * train_mape, train_mape + 1.0) else "HEALTHY"
    return {"status": status, "n": len(recent), "live_mape": round(live, 3), "train_mape": train_mape,
            "message": "Retrain recommended: live error is well above test error." if status == "DEGRADED" else "Live error is in line with training.",
            "rows": recent.round(3).astype(str).to_dict("records")}


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1] if len(sys.argv) > 1 else "AAPL"), indent=2, default=str))
