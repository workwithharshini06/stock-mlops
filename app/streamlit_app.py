"""Streamlit dashboard. Run: streamlit run app/streamlit_app.py  ->  http://localhost:8501"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import streamlit as st

from src import compare_models, monitor, pipeline, predict as P, security
from src.config import data_path

st.set_page_config(page_title="StockOps", page_icon="📈", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem} h1{font-family:ui-monospace,Consolas,monospace;letter-spacing:-.5px}
[data-testid=stMetric]{background:#131b2b;border:1px solid #22304a;border-radius:6px;padding:12px 16px}
</style>""", unsafe_allow_html=True)

st.title("📈 StockOps")
st.caption("Next-day price forecasting with an automated MLOps pipeline, SHA-256 model integrity and a blockchain audit trail. Educational project, not financial advice.")

# ---------------- sidebar
with st.sidebar:
    st.header("Controls")
    preset = st.selectbox("Popular tickers", ["AAPL", "TSLA", "MSFT", "GOOGL", "RELIANCE.NS", "TCS.NS", "INFY.NS"])
    ticker = st.text_input("Or type a ticker", preset).upper().strip()
    import importlib.util
    HAS_TF = importlib.util.find_spec("tensorflow") is not None
    use_lstm = st.checkbox("Train LSTM too (slower)", value=HAS_TF, disabled=not HAS_TF,
                           help=None if HAS_TF else "TensorFlow isn't installed on this server. Run locally for the LSTM.")
    if st.button("▶ Run full pipeline", type="primary", use_container_width=True):
        with st.spinner("Fetching data → sentiment → features → training → hashing → blockchain…"):
            try:
                st.session_state["run"] = pipeline.run(ticker, lstm=use_lstm)
                st.session_state.pop("chain", None)
                st.success("Pipeline complete")
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
    st.divider()
    st.caption("Pipeline: fetch → preprocess → train → evaluate → hash → chain → serve")

if not os.path.exists(data_path(ticker, "processed")):
    st.info(f"No data for **{ticker}** yet. Click **Run full pipeline** in the sidebar.")
    st.stop()

try:
    pred = P.predict(ticker)
except security.IntegrityError as e:
    st.error(f"🚨 Integrity check failed: {e}. Re-run the pipeline to retrain.")
    st.stop()
except FileNotFoundError as e:
    st.info(str(e)); st.stop()

if pred["data_source"] == "synthetic":
    st.warning("Prices are **synthetic** (Yahoo Finance was unreachable). Fine for testing the pipeline, meaningless as a forecast.")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Forecast", "📊 Models", "🩺 Monitoring", "🔐 Audit & hash map"])

# ---------------- forecast
with tab1:
    ml, lstm = pred["ml"], pred["lstm"]
    c = st.columns(4)
    c[0].metric(f"{ticker} last close ({pred['as_of']})", f"{pred['last_close']:,.2f}")
    c[1].metric(f"{ml['model']} next day", f"{ml['price']:,.2f}", f"{ml['change_pct']:+.2f}%")
    c[2].metric("LSTM next day", f"{lstm['price']:,.2f}" if lstm else "n/a", f"{lstm['change_pct']:+.2f}%" if lstm else None)
    c[3].metric("News sentiment", f"{pred['sentiment']:+.2f}")
    st.caption(f"Approx. 95% range from test error: {ml['low']:,.2f} to {ml['high']:,.2f}. Wide ranges are normal: daily prices are mostly noise.")
    hist = pd.read_csv(data_path(ticker, "processed"), parse_dates=["Date"]).tail(250).set_index("Date")
    st.line_chart(hist[["Close", "MA10", "MA50"]])

# ---------------- models
with tab2:
    cmp = compare_models.compare(ticker)
    st.dataframe(cmp, use_container_width=True)
    st.bar_chart(cmp["RMSE"])
    st.caption("A model is only useful if it beats the naive baseline (RMSE lower, direction accuracy above 0.5). Evaluated on the last 20% of days, never shuffled.")

# ---------------- monitoring
with tab3:
    mon = monitor.evaluate(ticker)
    colour = {"HEALTHY": "🟢", "DEGRADED": "🔴"}.get(mon["status"], "⚪")
    st.subheader(f"{colour} {mon['status']}")
    st.write(mon["message"])
    if mon["status"] == "INSUFFICIENT_DATA":
        st.info("Monitoring needs predictions logged on several different days. This free cloud demo resets its files on every restart, so live monitoring runs on the local deployment with the daily scheduled job.")
    if "live_mape" in mon:
        a, b = st.columns(2)
        a.metric("Live MAPE %", mon["live_mape"]); b.metric("Test-time MAPE %", mon["train_mape"])
        st.dataframe(pd.DataFrame(mon["rows"]), use_container_width=True)
    st.caption("Every prediction is logged; once the next trading day's price arrives it is scored. Rising live error triggers a retrain recommendation.")

# ---------------- audit
with tab4:
    if "chain" not in st.session_state:
        st.session_state["chain"] = security.Blockchain()
    chain = st.session_state["chain"]
    v = chain.validate()
    (st.success if v["valid"] else st.error)(("✓ " if v["valid"] else "✗ ") + v["reason"] + ("" if v["valid"] else f" (block #{v['broken_at']})"))
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Simulate tampering"):
        chain.tamper(1); st.rerun()
    if b2.button("Restore from disk"):
        chain.restore(); st.rerun()
    st.dataframe(pd.DataFrame([{"#": b["index"], "event": b["data"].get("event"), "ticker": b["data"].get("ticker", ""),
                                "kind": b["data"].get("kind", ""), "hash": b["hash"][:16] + "…", "prev": b["prev_hash"][:16] + "…",
                                "nonce": b["nonce"], "RMSE": (b["data"].get("metrics") or {}).get("rmse", "")} for b in chain.chain]),
                 use_container_width=True)
    st.markdown("**Hash maps** (custom FNV-1a, chaining): ticker→model lookup and ticker:date→prediction cache")
    st.json({"models": security.MODELS.stats(), "predictions": security.PREDICTIONS.stats(), **security.CACHE_STATS})
