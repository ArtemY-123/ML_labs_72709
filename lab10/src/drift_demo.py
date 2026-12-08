import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fastapi.testclient import TestClient

from .data import DATA_DIR, read_images
from .model import LAB
from .monitoring import REFERENCE_PATH, WINDOW_SIZE
from .service import create_app

REFERENCE_SEED = 2026
REFERENCE_SIZE = 1000


def main():
    parser = argparse.ArgumentParser(description="Send nominal and brighter images to the drift monitor.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Fashion-MNIST raw IDX directory")
    parser.add_argument("--output", type=Path, default=LAB / "results" / "drift_demo.jsonl")
    parser.add_argument("--build-reference", action="store_true")
    args = parser.parse_args()

    train_images = read_images(args.data_dir, "train")
    indices = np.random.default_rng(REFERENCE_SEED).choice(
        len(train_images), REFERENCE_SIZE + WINDOW_SIZE, replace=False
    )
    if args.build_reference:
        sample = train_images[indices[:REFERENCE_SIZE]].astype(np.float32) / np.float32(255)
        reference = {
            "dataset": "Fashion-MNIST training split",
            "seed": REFERENCE_SEED,
            "mean_pixel_intensity": sample.mean(axis=(1, 2), dtype=np.float64).round(8).tolist(),
        }
        REFERENCE_PATH.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")

    nominal = train_images[indices[REFERENCE_SIZE:]].astype(np.float32) / np.float32(255)
    bright = np.clip(nominal + np.float32(0.35), 0, 1)
    with TemporaryDirectory() as directory:
        with TestClient(create_app(log_dir=directory)) as client:
            for window in (nominal, bright):
                for pixels in window:
                    response = client.post("/predict", json={"pixels": pixels.tolist()})
                    response.raise_for_status()

        log = Path(directory) / "drift.jsonl"
        events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        if [event["event"] for event in events] != ["drift_check", "drift_alert"]:
            raise RuntimeError(f"Expected a nominal check followed by a drift alert; got {events}.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log, args.output)
        print(log.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
