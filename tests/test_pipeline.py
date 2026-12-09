import os, sys, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import security, pipeline, predict as P, monitor, compare_models
from src.config import model_dir, LOG_DIR


def test_hashmap():
    h = security.HashMap(2)
    for i in range(200):
        h.put(f"k{i}", i)
    assert h.get("k77") == 77 and h.size == 200 and h.delete("k77") and h.get("k77") is None


def test_blockchain_detects_tampering():
    c = security.Blockchain()
    c.add({"event": "TRAIN", "ticker": "X", "artifacts": {"a": "1"}})
    assert c.validate()["valid"]
    c.tamper(1)
    assert not c.validate()["valid"]
    c.restore()
    assert c.validate()["valid"]


def test_pipeline_predict_cache_and_integrity():
    pipeline.run("TEST", lstm=False, force_synthetic=True)
    r1 = P.predict("TEST", log=False)
    assert r1["ml"]["price"] > 0 and r1["cached"] is False
    assert P.predict("TEST", log=False)["cached"] is True      # hash-map cache hit
    assert "Naive (tomorrow = today)" in compare_models.compare("TEST").index
    # corrupt the model file -> SHA-256 check must refuse to load it
    security.invalidate("TEST")
    with open(os.path.join(model_dir("TEST"), "model.pkl"), "ab") as f:
        f.write(b"x")
    with pytest.raises(security.IntegrityError):
        P.predict("TEST", log=False)


def test_monitor_flags_degradation():
    pipeline.run("MON", lstm=False, force_synthetic=True)
    prices = pd.read_csv(os.path.join(os.environ["STOCK_HOME"], "data", "MON_stock.csv"), parse_dates=["Date"])
    rows = [{"ticker": "MON", "as_of": prices["Date"].iloc[-i - 2].date(), "model": "x", "predicted": prices["Close"].iloc[-i - 1] * 1.5}
            for i in range(5)]
    pd.DataFrame(rows).to_csv(monitor.LOG, index=False)
    assert monitor.evaluate("MON")["status"] == "DEGRADED"
