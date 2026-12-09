"""Shared paths and constants."""
import os

ROOT = os.environ.get("STOCK_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR, MODEL_DIR, LOG_DIR = (os.path.join(ROOT, d) for d in ("data", "models", "logs"))
for _d in (DATA_DIR, MODEL_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

# Next-day-return model features (scale-free, so they work for any price level)
FEATURES = ["Return", "Volatility", "Dist_MA10", "Dist_MA50", "MA10_MA50", "sentiment"]
SEQ_COLS = ["Return", "Volatility", "Dist_MA10", "Dist_MA50"]   # LSTM input channels
WINDOW = 60                                                      # LSTM look-back (days)


def safe(ticker: str) -> str:
    return ticker.upper().strip().replace("/", "_").replace("^", "_")


def data_path(ticker, kind="stock"):
    return os.path.join(DATA_DIR, f"{safe(ticker)}_{kind}.csv")


def model_dir(ticker):
    d = os.path.join(MODEL_DIR, safe(ticker))
    os.makedirs(d, exist_ok=True)
    return d
