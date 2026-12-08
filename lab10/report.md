# Lab 10 – Deployment and MLOps

## 1. Model and input contract

The service uses the [Lab 08 FP32 Fashion-MNIST CNN export](../lab08/results/baseline.onnx). Lab 08 measured **90.77%** test accuracy and validated the ONNX outputs against the original PyTorch model. Lab 09 benchmarked this same ONNX export offline. Reusing the export keeps the model and runtime consistent when comparing offline and HTTP latency. [Lab 08 comparison](../lab08/results/variant_comparison.csv) · [Lab 09 report](../lab09/report.md)

The request body contains a `pixels` array with 28 rows of 28 normalized grayscale values. The service validates finite values in `[0, 1]` and converts them to a `float32` tensor of shape `1 × 1 × 28 × 28`. Convert raw 8-bit pixels by dividing by 255 before calling the API. The softmax output contains 10 probabilities, in Fashion-MNIST label order from T-shirt/top through ankle boot. The response also includes the predicted class index and its probability as confidence.

## 2. Inference service

| Endpoint | Success response |
|---|---|
| `GET /health` | `200` with the status and loaded model name |
| `POST /predict` | `200` with class probabilities, prediction and confidence |

FastAPI loads one CPU ONNX Runtime session per process during startup. The prediction route reuses the loaded session for each request. Invalid JSON, shape, pixel types and ranges produce a `400` response with field-level details.

## 3. Tests and continuous integration

| Run | Accuracy gate | Result |
|---|---:|---|
| Local standard run | 88.77% | 16 passed, accuracy 91.80% |
| Local deliberate failure | 100.00% | 15 passed, accuracy test failed at 91.80% |

The normal gate subtracts two percentage points from the Lab 08 accuracy. The test selects 1,000 distinct Fashion-MNIST test images with seed 42. The first run downloads and verifies the official test files when they are missing. The other tests cover preprocessing, health, probabilities, invalid requests, request logging and the drift alert.

The [GitHub Actions workflow](../.github/workflows/lab10-ci.yml) installs the Lab 10 dependencies and runs pytest on every push. In **Actions → Lab 10 tests → Run workflow**, select the manual failure option to run the same suite with the 100% accuracy gate. Push runs use the normal gate.

## 4. Online latency

The benchmark used Locust with `1, 10, 50, 100` concurrent HTTP users against one local Uvicorn process. Each level used a five-second warm-up and a 20-second measurement on Windows 10 with an AMD Ryzen 5 4600H, Python 3.11.0, Locust 2.28.0 and ONNX Runtime 1.18.0. Users sent single images from the same fixed input pool with no artificial delay between calls. Response percentiles use successful calls, and request rate includes successes and failures.

| Measurement | Concurrent users | Successful | Failed | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lab 09 ONNX Runtime offline | — | — | — | — | 0.266 | 0.401 | 0.457 |
| Lab 10 HTTP | 1 | 2,926 | 0 | 146.28 | 7.239 | 9.615 | 11.448 |
| Lab 10 HTTP | 10 | 3,535 | 0 | 176.73 | 55.309 | 70.219 | 88.197 |
| Lab 10 HTTP | 50 | 3,500 | 0 | 175.00 | 283.001 | 329.946 | 357.736 |
| Lab 10 HTTP | 100 | 3,472 | 0 | 173.60 | 568.417 | 671.981 | 692.497 |

The single-user HTTP median was about 27 times the offline median. From 10 to 100 users, throughput stayed near 174–177 requests per second while p95 rose from 70.219 ms to 671.981 ms, consistent with requests queueing at this workload. Lab 09 measured a forward pass on a preloaded tensor. Locust measures the full HTTP round trip, including queueing, JSON handling, image validation, softmax, monitoring and logging. The client and server also shared the same laptop during the online run. [Lab 09 offline comparison](../lab09/report.md#7-pytorch-versus-onnx-runtime) · [Locust results](results/load_test.csv)

## 5. Monitoring and retraining

The service appends one JSON record per request to `lab10/logs/requests.jsonl`. Each record includes a UTC timestamp, route, HTTP status, SHA-256 hash of the normalized image, class index, confidence and server-side latency in milliseconds. Image-derived fields are null when an image is unavailable. The logs contain hashes and metrics only.

The reference distribution uses mean pixel intensities from 1,000 seeded Fashion-MNIST training images. The two-sample Kolmogorov–Smirnov test compares that reference against each window of 200 valid predictions. The service writes every comparison to `lab10/logs/drift.jsonl` and emits a warning when `p < 0.01`.

| Demo window | KS statistic | p-value | Logged event |
|---|---:|---:|---|
| 200 nominal images | 0.065 | 0.4614 | `drift_check` |
| 200 images brightened by 0.35 and clipped to 1 | 0.815 | 1.25 × 10⁻¹²¹ | `drift_alert` |

The two windows used the same 200 inputs, drawn from training images outside the reference sample. Both went through the prediction route. [Drift event log](results/drift_demo.jsonl)

**Retraining policy.** Open a retraining task after at least one drift alert per UTC day for three consecutive days, or when accuracy on a recent labeled evaluation set falls more than five percentage points below the 90.77% Lab 08 baseline. Use the same class definitions and a representative sample of recent labeled traffic. Review input quality first, compare a candidate with the current model on the fixed regression set and the recent labeled set, then approve and version the candidate before rollout.

## 6. Hidden technical debt

1. **Preprocessing dependencies across clients.** Each client must use the same resizing, grayscale conversion and division by 255. A client can send an inverted or differently resized image that still passes the schema. Version the preprocessing contract and keep shared example images with expected tensors and predictions.
2. **Monitoring coverage and state.** Mean brightness can miss shifts in class frequencies, texture or image geometry. Drift windows are in memory per process and reset on restart. Aggregate monitoring across processes, add checks for other image features, and track accuracy on recent labeled traffic.

## Reproduce

From the repository root in Python 3.11:

```bash
python -m pip install -r lab10/requirements.txt
python -m pytest -q -s lab10/tests
python -m uvicorn lab10.src.service:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
python -m lab10.src.benchmark --host http://127.0.0.1:8000
python -m lab10.src.drift_demo --data-dir path/to/FashionMNIST/raw
```

The drift demo requires the original training image IDX file or its gzip archive. Add `--build-reference` to regenerate the checked-in reference. For an existing test set, set `LAB10_DATA_DIR` before running pytest or use `--data-dir` with the benchmark. The interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
