import argparse
import csv
import json
from itertools import cycle
from pathlib import Path
from time import perf_counter

import gevent
from locust import HttpUser, task
from locust.env import Environment

import numpy as np

from .data import DATA_DIR, fixed_test_set
from .model import LAB

CONCURRENCIES = (1, 10, 50, 100)


class FashionUser(HttpUser):
    @task
    def predict(self):
        self.client.post(
            "/predict",
            data=next(self.environment.payloads),
            headers={"Content-Type": "application/json"},
            timeout=10,
        )


def run(host, users, payloads, warmup, duration):
    environment = Environment(user_classes=[FashionUser], host=host)
    environment.payloads = cycle(payloads)
    observations = []
    failures = 0
    collecting = False

    @environment.events.request.add_listener
    def record(response_time, exception, **kwargs):
        nonlocal failures
        if collecting:
            if exception is None:
                observations.append(response_time)
            else:
                failures += 1

    runner = environment.create_local_runner()
    try:
        runner.start(users, spawn_rate=users)
        runner.spawning_greenlet.join(timeout=15)
        if runner.user_count != users:
            raise RuntimeError(f"Locust started {runner.user_count} out of {users} users.")
        gevent.sleep(warmup)
        start = perf_counter()
        collecting = True
        gevent.sleep(duration)
        elapsed = perf_counter() - start
        collecting = False
    finally:
        runner.quit()

    if not observations:
        raise RuntimeError(f"No successful predictions at concurrency {users} ({failures} failures).")
    p50, p95, p99 = np.percentile(observations, [50, 95, 99])
    return {
        "concurrency": users,
        "successful": len(observations),
        "failed": failures,
        "requests_per_second": round((len(observations) + failures) / elapsed, 3),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure Fashion-MNIST HTTP latency with Locust.")
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=LAB / "results" / "load_test.csv")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--duration", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 0 or args.duration <= 0:
        parser.error("Use a nonnegative warm-up and a positive measurement duration.")

    images, _ = fixed_test_set(args.data_dir)
    payloads = [json.dumps({"pixels": image.tolist()}) for image in images]
    rows = [run(args.host, users, payloads, args.warmup, args.duration) for users in CONCURRENCIES]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
