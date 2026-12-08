import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.stats import ks_2samp

from .model import LAB

REFERENCE_PATH = LAB / "training_reference.json"
WINDOW_SIZE = 200
P_THRESHOLD = 0.01


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class JsonlLog:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()

    def write(self, filename, record):
        line = json.dumps(record, allow_nan=False)
        with self.lock, (self.directory / filename).open("a", encoding="utf-8") as file:
            file.write(line + "\n")


class DriftMonitor:
    def __init__(self, reference, log, window_size=WINDOW_SIZE):
        self.reference = np.asarray(reference, dtype=np.float64)
        self.log = log
        self.window_size = window_size
        self.pending = []
        self.lock = Lock()

    def observe(self, mean_intensity):
        with self.lock:
            self.pending.append(mean_intensity)
            if len(self.pending) < self.window_size:
                return

            result = ks_2samp(self.reference, self.pending, method="asymp")
            self.pending.clear()
            alert = bool(result.pvalue < P_THRESHOLD)
            event = {
                "time": timestamp(),
                "event": "drift_alert" if alert else "drift_check",
                "feature": "mean_pixel_intensity",
                "window_size": self.window_size,
                "reference_size": len(self.reference),
                "ks_statistic": float(result.statistic),
                "p_value": float(result.pvalue),
                "p_threshold": P_THRESHOLD,
            }
            self.log.write("drift.jsonl", event)
            if alert:
                logging.getLogger("uvicorn.error").warning("Input drift detected: %s", event)
