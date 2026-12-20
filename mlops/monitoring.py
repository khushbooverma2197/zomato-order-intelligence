"""Prediction logging (JSON lines) and in-process metrics: counter, gauge and latency distribution."""
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np

from src.common import ROOT

LOG_PATH = ROOT / "logs" / "predictions.jsonl"


class Monitor:
    def __init__(self, window: int = 100):
        self._lock = threading.Lock()
        self.total_predictions = 0            # counter
        self.total_errors = 0                 # counter
        self._flags = deque(maxlen=window)    # gauge source: last N cancel-risk flags
        self._latencies_ms = []               # distribution

    def record(self, endpoint: str, latency_ms: float, flag: int | None = None, error: bool = False):
        with self._lock:
            if error:
                self.total_errors += 1
            else:
                self.total_predictions += 1
            self._latencies_ms.append(latency_ms)
            if flag is not None:
                self._flags.append(int(flag))

    @property
    def flagged_share_last_100(self) -> float:
        with self._lock:
            return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self) -> dict:
        with self._lock:
            lat = np.array(self._latencies_ms)
        if lat.size == 0:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
        return {"count": int(lat.size), "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                "p99_ms": float(np.percentile(lat, 99)), "mean_ms": float(lat.mean())}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share_last_100, "latency": self.latency_percentiles()}

    def reset(self):
        with self._lock:
            self.total_predictions = self.total_errors = 0
            self._flags.clear()
            self._latencies_ms.clear()


MONITOR = Monitor()


def log_prediction(endpoint: str, model_version: str, prediction, confidence, latency_ms: float, path=LOG_PATH):
    """One JSON line per request. Never the request body, personal data or keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000
