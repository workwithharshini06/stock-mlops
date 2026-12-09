"""Step 2: clean data and create features (moving averages, returns, volatility, sentiment)."""
import os, sys

import pandas as pd

from .config import data_path


def preprocess(ticker="AAPL"):
    df = pd.read_csv(data_path(ticker), parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Return"].rolling(10).std()
    df["Dist_MA10"] = df["Close"] / df["MA10"] - 1
    df["Dist_MA50"] = df["Close"] / df["MA50"] - 1
    df["MA10_MA50"] = df["MA10"] / df["MA50"] - 1
    df = df.dropna().reset_index(drop=True)

    # Sentiment history comes from the daily log; days with no record are neutral (0)
    df["sentiment"] = 0.0
    sp = data_path(ticker, "sentiment")
    if os.path.exists(sp):
        log = pd.read_csv(sp, parse_dates=["Date"]).sort_values("Date")[["Date", "sentiment"]]
        m = pd.merge_asof(df[["Date"]].astype("datetime64[ns]"), log.astype({"Date": "datetime64[ns]"}),
                          on="Date", direction="backward", tolerance=pd.Timedelta(days=4))
        df["sentiment"] = m["sentiment"].fillna(0.0).values
        latest = log.iloc[-1]
        if 0 <= (latest["Date"] - df["Date"].iloc[-1]).days <= 4:
            df.loc[df.index[-1], "sentiment"] = latest["sentiment"]

    df["Target"] = df["Close"].shift(-1)  # next-day close (last row is NaN: that's the row we predict from)
    df.to_csv(data_path(ticker, "processed"), index=False)
    print(f"[{ticker.upper()}] processed {len(df)} rows")
    return df


if __name__ == "__main__":
    preprocess(sys.argv[1] if len(sys.argv) > 1 else "AAPL")
