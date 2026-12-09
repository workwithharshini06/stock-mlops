![CI](https://github.com/workwithharshini06/stock-mlops/actions/workflows/main.yml/badge.svg)
# 📈 StockOps: AI Stock Prediction System with MLOps Pipeline

Next-day price forecasting with Random Forest, XGBoost and LSTM, news-sentiment NLP, FastAPI, a Streamlit
dashboard, Docker, CI/CD with daily retraining, monitoring, SHA-256 model integrity, a blockchain audit trail
and hash maps. Educational project, not financial advice. Stock prices are noisy: the goal is a robust,
honest pipeline, not a trading system.

## Architecture
    Ticker -> fetch (yfinance) -> sentiment (NLP) -> features (MA10/MA50/return/volatility)
           -> train RF / XGBoost / LSTM -> evaluate vs naive baseline
           -> SHA-256 of model files -> blockchain block
           -> API + dashboard (hash-map model lookup + prediction cache; hash verified on load)
           -> monitoring (live error vs test error) -> retrain

## Structure
    stock-mlops/
    ├── data/  models/  logs/
    ├── src/  fetch_data.py preprocess.py news_sentiment.py train.py train_lstm.py
    │         predict.py compare_models.py monitor.py security.py pipeline.py config.py
    ├── app/  main.py (FastAPI)  streamlit_app.py
    ├── tests/  .github/workflows/ (main.yml CI, retrain.yml daily)
    ├── Dockerfile  docker-compose.yml  requirements.txt

## Run locally (Chrome)
    pip install -r requirements.txt
    python -m src.pipeline --ticker AAPL        # fetch + train + audit (or click the button in the dashboard)
    streamlit run app/streamlit_app.py          # dashboard  http://localhost:8501
    uvicorn app.main:app --reload               # API docs   http://localhost:8000/docs

## Docker
    docker compose up --build                   # API :8000, dashboard :8501 (data/models/logs are mounted)

## API
    GET  /predict?ticker=AAPL     GET /predict-lstm?ticker=AAPL     POST /pipeline?ticker=AAPL
    GET  /compare  /monitor  /history  /chain  /cache

## Design choices (and why)
- **Predicts next-day return, not raw price**: tree models can't extrapolate beyond prices seen in training.
- **Time-ordered split + naive baseline**: a model must beat "tomorrow = today" to be worth anything.
- **Sentiment**: today's headlines are scored and logged daily; history builds up over time (older days count as neutral).
  Set `NEWS_API_KEY` for NewsAPI (else yfinance news). `pip install -r requirements-nlp.txt` for HuggingFace; otherwise a lexicon is used.
- **Blockchain**: one block per training run with model-file SHA-256 hashes; edits to history are detectable.
  A model file whose hash differs from its block is refused (never loaded).
- **Hash maps**: custom FNV-1a hash table for ticker->model lookup and (ticker, date) prediction caching.
- **Offline**: if Yahoo Finance is unreachable, synthetic prices are used and the dashboard warns you.

## Interview answers
- *Why blockchain?* Not for crypto: an immutable history of retraining and model hashes, so unauthorised changes are detectable.
- *Why a hash map?* Fast ticker->model lookup and caching repeated predictions.
- Say "robust ML pipeline for time-series forecasting", not "accurate trading system".
