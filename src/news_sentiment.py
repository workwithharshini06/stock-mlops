"""NLP: news headlines -> sentiment score in [-1, 1]. HuggingFace if installed, else a small lexicon."""
import os, re, time

import pandas as pd

from .config import data_path

POS = set("beat beats surge surges soar soars gain gains growth profit profits record strong upgrade upgrades rally rallies bullish win wins rise rises jump jumps buy outperform boost boosts higher best top optimism optimistic breakthrough expands demand approval approved".split())
NEG = set("miss misses fall falls drop drops plunge plunges loss losses weak downgrade downgrades lawsuit bearish cut cuts decline declines probe recall slump worst crash selloff fear fears risk risks warning warns lower layoffs fine fined ban bans delay delays concern concerns".split())
_hf = None


def _hf_pipeline():
    global _hf
    if _hf is None:
        try:
            from transformers import pipeline
            _hf = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        except Exception:
            _hf = False
    return _hf


def score_texts(texts):
    if not texts:
        return 0.0
    hf, scores = _hf_pipeline(), []
    for t in texts:
        if hf:
            r = hf(t[:512])[0]
            lab = r["label"].lower()
            scores.append(r["score"] if lab == "positive" else -r["score"] if lab == "negative" else 0.0)
            
        else:
            w = re.findall(r"[a-z]+", t.lower())
            p, n = sum(x in POS for x in w), sum(x in NEG for x in w)
            scores.append((p - n) / (p + n) if p + n else 0.0)
    return round(sum(scores) / len(scores), 4)


def fetch_headlines(ticker, limit=20):
    key = os.environ.get("NEWS_API_KEY")  # never hard-code keys
    if key:
        try:
            import requests
            r = requests.get("https://newsapi.org/v2/everything",
                             params={"q": ticker, "pageSize": limit, "apiKey": key}, timeout=10).json()
            out = [a["title"] for a in r.get("articles", []) if a.get("title")]
            if out:
                return out
            print("NewsAPI returned nothing:", r.get("message", r.get("status")), "- falling back to Yahoo")
        except Exception as e:
            print("NewsAPI failed:", e, "- falling back to Yahoo")
    try:
        import yfinance as yf
        out = []
        for item in (yf.Ticker(ticker).news or [])[:limit]:
            title = item.get("title") or item.get("content", {}).get("title")
            if title:
                out.append(title)
        return out
    except Exception as e:
        print("Yahoo news failed:", e)
        return []


def daily_sentiment(ticker):
    """Score today's headlines and append to the sentiment log (history builds up day by day)."""
    heads = []
    for _ in range(3):                      # Yahoo's feed is flaky: retry a few times
        heads = fetch_headlines(ticker)
        if heads:
            break
        time.sleep(2)
    if not heads:                           # don't log "no news" as "neutral"
        return {"score": 0.0, "headlines": [], "n": 0, "engine": "no headlines fetched, log not updated"}
    score, today = score_texts(heads), pd.Timestamp.today().normalize()
    path = data_path(ticker, "sentiment")
    log = pd.read_csv(path, parse_dates=["Date"]) if os.path.exists(path) else pd.DataFrame(columns=["Date", "sentiment", "n"])
    log = log[pd.to_datetime(log["Date"]) != today]
    log = pd.concat([log, pd.DataFrame([{"Date": today, "sentiment": score, "n": len(heads)}])])
    log.to_csv(path, index=False)
    return {"score": score, "headlines": heads[:5], "n": len(heads), "engine": "transformers" if _hf_pipeline() else "lexicon"}
