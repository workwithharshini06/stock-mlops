"""One-command MLOps pipeline: fetch -> sentiment -> preprocess -> train -> (LSTM) -> audit chain."""
import argparse

from . import news_sentiment, security
from .fetch_data import fetch_data
from .preprocess import preprocess
from .train import train
from .train_lstm import train_lstm


def run(ticker="AAPL", lstm=True, force_synthetic=False):
    ticker = ticker.upper()
    _, source = fetch_data(ticker, force_synthetic=force_synthetic)
    sent = news_sentiment.daily_sentiment(ticker) if not force_synthetic else {"score": 0.0, "n": 0, "engine": "skipped"}
    preprocess(ticker)
    ml = train(ticker)
    lstm_m = train_lstm(ticker) if lstm else None
    security.invalidate(ticker)
    return {"ticker": ticker, "data_source": source, "sentiment": sent, "ml": ml, "lstm": lstm_m}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--no-lstm", action="store_true")
    a = p.parse_args()
    run(a.ticker, lstm=not a.no_lstm)
