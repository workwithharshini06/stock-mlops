"""FastAPI backend. Run: uvicorn app.main:app --reload  ->  http://localhost:8000/docs"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from fastapi import FastAPI, HTTPException

from src import compare_models, monitor, pipeline, predict as P, security
from src.config import data_path

app = FastAPI(title="Stock Prediction MLOps API")


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except security.IntegrityError as e:
        raise HTTPException(409, f"Integrity check failed: {e}")


@app.get("/")
def home():
    return {"message": "Stock Prediction API", "docs": "/docs"}


@app.get("/predict")
def predict_stock(ticker: str = "AAPL"):
    return _guard(P.predict, ticker)


@app.get("/predict-lstm")
def predict_lstm(ticker: str = "AAPL"):
    r = _guard(P.predict, ticker)
    if not r["lstm"]:
        raise HTTPException(404, "No LSTM model (needs TensorFlow + pipeline run)")
    return r["lstm"]


@app.post("/pipeline")
def run_pipeline(ticker: str = "AAPL", lstm: bool = True):
    return pipeline.run(ticker, lstm=lstm)


@app.get("/compare")
def compare(ticker: str = "AAPL"):
    df = _guard(compare_models.compare, ticker).reset_index()
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.get("/monitor")
def monitor_status(ticker: str = "AAPL"):
    return _guard(monitor.evaluate, ticker)


@app.get("/history")
def history(ticker: str = "AAPL", n: int = 180):
    df = _guard(pd.read_csv, data_path(ticker, "processed"))
    return df[["Date", "Close", "MA10", "MA50"]].tail(n).to_dict("records")


@app.get("/chain")
def chain():
    c = security.Blockchain()
    return {"validation": c.validate(), "blocks": c.chain}


@app.get("/cache")
def cache():
    return {"models": security.MODELS.stats(), "predictions": security.PREDICTIONS.stats(), **security.CACHE_STATS}
