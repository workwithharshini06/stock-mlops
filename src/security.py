"""Integrity layer: SHA-256 file hashing, custom hash map, blockchain audit trail."""
import hashlib, json, os, time

from .config import MODEL_DIR, model_dir


class IntegrityError(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ Hash map
class HashMap:
    """Hash table: FNV-1a hash, separate chaining, automatic resize at load factor 0.75."""

    def __init__(self, capacity=16):
        self.buckets, self.size = [[] for _ in range(capacity)], 0

    @staticmethod
    def _hash(key):
        h = 0xcbf29ce484222325
        for b in str(key).encode():
            h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
        return h

    def _bucket(self, key):
        return self.buckets[self._hash(key) % len(self.buckets)]

    def put(self, key, value):
        b = self._bucket(key)
        for pair in b:
            if pair[0] == key:
                pair[1] = value
                return
        b.append([key, value])
        self.size += 1
        if self.size / len(self.buckets) > 0.75:
            items = list(self.items())
            self.buckets, self.size = [[] for _ in range(len(self.buckets) * 2)], 0
            for k, v in items:
                self.put(k, v)

    def get(self, key, default=None):
        for k, v in self._bucket(key):
            if k == key:
                return v
        return default

    def delete(self, key):
        b = self._bucket(key)
        for i, (k, _) in enumerate(b):
            if k == key:
                del b[i]
                self.size -= 1
                return True
        return False

    def items(self):
        return ((k, v) for b in self.buckets for k, v in b)

    def stats(self):
        return {"entries": self.size, "buckets": len(self.buckets),
                "load_factor": round(self.size / len(self.buckets), 3),
                "longest_chain": max(len(b) for b in self.buckets)}


# Hash map #1: ticker -> loaded model (instant model lookup). Hash map #2: ticker:date -> prediction cache.
MODELS, PREDICTIONS = HashMap(), HashMap()
CACHE_STATS = {"hits": 0, "misses": 0}


def invalidate(ticker):
    """Drop cached models/predictions for a ticker (called after retraining)."""
    for store in (MODELS, PREDICTIONS):
        for k in [k for k, _ in store.items() if str(k).startswith(ticker.upper() + ":")]:
            store.delete(k)


# ------------------------------------------------------------------ Blockchain
class Blockchain:
    """Tamper-evident log of training events: each block stores the SHA-256 of the model files."""

    def __init__(self, path=None, difficulty=3):
        self.path = path or os.path.join(MODEL_DIR, "chain.json")
        self.difficulty, self.chain = difficulty, []
        if os.path.exists(self.path):
            self.restore()
        else:
            self.chain = [self._mine({"event": "GENESIS"}, 0, "0" * 64)]
            self.save()

    @staticmethod
    def _digest(b):
        body = {k: b[k] for k in ("index", "timestamp", "data", "prev_hash", "nonce")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def _mine(self, data, index, prev):
        b = {"index": index, "timestamp": time.time(), "data": data, "prev_hash": prev, "nonce": 0}
        while not self._digest(b).startswith("0" * self.difficulty):
            b["nonce"] += 1
        b["hash"] = self._digest(b)
        return b

    def add(self, data):
        block = self._mine(data, len(self.chain), self.chain[-1]["hash"])
        self.chain.append(block)
        self.save()
        return block

    def validate(self):
        for i, b in enumerate(self.chain):
            if self._digest(b) != b["hash"]:
                return {"valid": False, "broken_at": i, "reason": "block contents changed after it was mined"}
            if i and b["prev_hash"] != self.chain[i - 1]["hash"]:
                return {"valid": False, "broken_at": i, "reason": "link to previous block is broken"}
        return {"valid": True, "broken_at": None, "reason": "all hashes and links verified"}

    def latest_hash(self, ticker, filename):
        for b in reversed(self.chain):
            d = b["data"]
            if d.get("ticker") == ticker.upper() and filename in d.get("artifacts", {}):
                return d["artifacts"][filename]
        return None

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.chain, f)

    def restore(self):
        with open(self.path) as f:
            self.chain = json.load(f)

    def tamper(self, index=1):
        """Demo only: edits a block in memory (not on disk) so validation fails."""
        if 0 < index < len(self.chain):
            self.chain[index]["data"]["tampered"] = True
            return True
        return False


def record_training(ticker, kind, files, metrics):
    """Hash model files and append one block to the audit chain."""
    d = model_dir(ticker)
    block = Blockchain().add({"event": "TRAIN", "kind": kind, "ticker": ticker.upper(), "metrics": metrics,
                              "artifacts": {f: sha256_file(os.path.join(d, f)) for f in files}})
    invalidate(ticker)
    return block


def verify(ticker, filename):
    """Raise IntegrityError unless the file's SHA-256 matches the on-chain record and the chain is valid."""
    path = os.path.join(model_dir(ticker), filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{filename} not found for {ticker}. Run the pipeline first.")
    chain = Blockchain()
    if not chain.validate()["valid"]:
        raise IntegrityError("audit chain is broken; refusing to load models")
    expected = chain.latest_hash(ticker, filename)
    if expected is None:
        raise IntegrityError(f"{filename}: no on-chain record")
    if sha256_file(path) != expected:
        raise IntegrityError(f"{filename}: SHA-256 mismatch, file was modified after training")
    return True
