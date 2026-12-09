"""Step 1: fetch live daily prices (yfinance). Falls back to synthetic data if offline."""
import hashlib, os, sys

import numpy as np
import pandas as pd

from .config import data_path


def _synthetic(ticker, n=1300):
    r = np.random.default_rng(int(hashlib.sha256(ticker.encode()).hexdigest()[:8], 16))
    close = 100 * np.exp(np.cumsum(r.normal(0.0004, 0.015, n)))
    return pd.DataFrame({"Date": pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n),
                         "Open": close * (1 + r.normal(0, .003, n)), "High": close * 1.01, "Low": close * .99,
                         "Close": close, "Volume": r.integers(1_000_000, 50_000_000, n)})


def fetch_data(ticker="AAPL", period="5y", force_synthetic=False):
    ticker, df, source = ticker.upper(), None, "synthetic"
    if not force_synthetic:
        try:
            import yfinance as yf
            raw = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if len(raw) > 150:
                df, source = raw.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]], "yfinance"
        except Exception as e:
            print(f"yfinance failed ({e}); using synthetic data")
    if df is None:
        df = _synthetic(ticker)
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df.to_csv(data_path(ticker), index=False)
    with open(data_path(ticker, "source").replace(".csv", ".txt"), "w") as f:
        f.write(source)
    print(f"[{ticker}] {len(df)} rows saved (source: {source})")
    return df, source


def data_source(ticker):
    p = data_path(ticker, "source").replace(".csv", ".txt")
    return open(p).read().strip() if os.path.exists(p) else "unknown"


if __name__ == "__main__":
    fetch_data(sys.argv[1] if len(sys.argv) > 1 else "AAPL")
