import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import random
from pathlib import Path
from time import perf_counter_ns

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import psutil
import torch
from codecarbon import OfflineEmissionsTracker
from torch import nn
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
MODEL_DIR = REPO / "lab08" / "results"
SEED = 42
WARMUP = 10
REPETITIONS = 100
RUNTIME_BLOCKS = 10
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
MATRIX_SIZES = (128, 256, 512, 1024, 2048)
ADD_ELEMENTS = 32_000_000
BASE_CLOCK_GHZ = 3.0
CPU_CORES = 6
FLOATS_PER_FMA = 8
FMA_UNITS = 2
PEAK_GFLOPS = CPU_CORES * BASE_CLOCK_GHZ * FMA_UNITS * FLOATS_PER_FMA * 2
PEAK_GBPS = 3200 * 8 * 2 / 1000


def fashion_cnn():
    # Architecture of the FP32 baseline saved by Lab 08.
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 49, 320),
        nn.ReLU(),
        nn.Linear(320, 10),
    )


class Benchmarks:
    def __init__(self):
        self.samples = []

    def record(self, section, configuration, block, operation, repetitions,
               warmup=WARMUP):
        for _ in range(warmup):
            operation()

        timings = np.empty(repetitions, dtype=np.float64)
        for index in range(repetitions):
            start = perf_counter_ns()
            operation()
            timings[index] = (perf_counter_ns() - start) / 1e6

        self.samples.extend(
            (section, configuration, block, index + 1, duration)
            for index, duration in enumerate(timings)
        )
        return timings

    def save(self, path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("section", "configuration", "block", "call", "ms"))
            writer.writerows(self.samples)


def timing_summary(timings, batch=1):
    p50, p95, p99 = np.percentile(timings, (50, 95, 99))
    return {
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "images_per_s": float(batch * timings.size * 1000 / timings.sum()),
    }


def save_plot(figure, directory, filename):
    figure.tight_layout()
    figure.savefig(directory / filename, dpi=150)
    plt.close(figure)


@torch.inference_mode()
def latency_and_scaling(bench, model, images, directory, max_threads):
    sample = images[:1]
    cold = float(bench.record("cold", "pytorch", 1, lambda: model(sample),
                              repetitions=1, warmup=0)[0])
    warm = bench.record("latency", "pytorch", 1, lambda: model(sample), REPETITIONS)
    latency = timing_summary(warm)
    latency["first_forward_ms"] = cold
    latency["first_over_p50"] = cold / latency["p50_ms"]
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.hist(warm, bins=18, color="#23629a", edgecolor="white")
    for metric, color in zip(("p50_ms", "p95_ms", "p99_ms"),
                             ("#1e2b34", "#d17821", "#a33543")):
        ax.axvline(latency[metric], color=color, label=metric[:3], linestyle="--")
    ax.set(title="Warm single-image latency", xlabel="Latency (ms)", ylabel="Calls")
    ax.legend()
    save_plot(figure, directory, "latency_histogram.png")

    batches = []
    for size in BATCH_SIZES:
        batch = images[:size]
        times = bench.record("batch", size, 1, lambda: model(batch), REPETITIONS)
        batches.append({"batch": size, **timing_summary(times, size)})

    figure, ax = plt.subplots(figsize=(7, 4))
    ax.plot(BATCH_SIZES, [row["images_per_s"] for row in batches], "o-", color="#23629a")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCH_SIZES, labels=[str(size) for size in BATCH_SIZES])
    ax.set(title="CNN batch scaling on one CPU thread",
           xlabel="Batch size", ylabel="Throughput (images/s)")
    ax.grid(alpha=0.25)
    save_plot(figure, directory, "batch_throughput.png")

    thread_counts = sorted({min(n, max_threads) for n in (1, 2, 4, 8, max_threads)})
    threads = []
    for count in thread_counts:
        torch.set_num_threads(count)
        times = bench.record("threads", count, 1, lambda: model(sample), REPETITIONS)
        threads.append({"threads": count, **timing_summary(times)})

    for row in threads:
        row["speedup"] = threads[0]["p50_ms"] / row["p50_ms"]

    figure, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thread_counts, [row["speedup"] for row in threads], "o-", label="Measured")
    ax.plot(thread_counts, thread_counts, "--", color="#6a737d", label="Ideal linear")
    ax.set(xticks=thread_counts, xlabel="CPU threads", ylabel="Speedup vs. one thread",
           title="Thread scaling for one image")
    ax.grid(alpha=0.25)
    ax.legend()
    save_plot(figure, directory, "thread_speedup.png")
    return latency, batches, threads


def roofline(bench, directory, physical_threads):
    torch.set_num_threads(physical_threads)
    generator = torch.Generator().manual_seed(SEED)
    ridge = PEAK_GFLOPS / PEAK_GBPS
    rows = []
    for size in MATRIX_SIZES:
        left = torch.rand((size, size), generator=generator, dtype=torch.float32)
        right = torch.rand(left.shape, generator=generator, dtype=torch.float32)
        output = torch.empty_like(left)
        times = bench.record("roofline", f"matmul_{size}", 1,
                             lambda: torch.mm(left, right, out=output), REPETITIONS)
        median_ms = float(np.median(times))
        flops = 2 * size ** 3
        intensity = flops / (3 * 4 * size ** 2)
        rows.append({
            "operation": "matmul", "size": size, "p50_ms": median_ms,
            "intensity_flops_per_byte": intensity,
            "achieved_gflops": flops / (median_ms * 1e6),
            "bound": "compute" if intensity > ridge else "memory",
        })

    left = torch.rand(ADD_ELEMENTS, generator=generator, dtype=torch.float32)
    right = torch.rand(ADD_ELEMENTS, generator=generator, dtype=torch.float32)
    output = torch.empty_like(left)
    times = bench.record("roofline", f"add_{ADD_ELEMENTS}", 1,
                         lambda: torch.add(left, right, out=output), REPETITIONS)
    median_ms = float(np.median(times))
    operations = ADD_ELEMENTS
    byte_count = 3 * 4 * ADD_ELEMENTS
    rows.append({
        "operation": "add", "size": ADD_ELEMENTS, "p50_ms": median_ms,
        "intensity_flops_per_byte": operations / byte_count,
        "achieved_gflops": operations / (median_ms * 1e6),
        "achieved_gbps": byte_count / (median_ms * 1e6),
        "bound": "memory",
    })

    intensity = np.logspace(-2, 3.25, 300)
    figure, ax = plt.subplots(figsize=(8, 4.7))
    ax.loglog(intensity, np.minimum(PEAK_GFLOPS, PEAK_GBPS * intensity),
              color="#6a737d", label="Theoretical ceiling")
    ax.axvline(ridge, color="#d17821", linestyle=":", label="Ridge point")
    for row in rows:
        is_add = row["operation"] == "add"
        x, y = row["intensity_flops_per_byte"], row["achieved_gflops"]
        ax.scatter(x, y, color="#a33543" if is_add else "#23629a", zorder=3)
        offset = (-4, -14) if row["size"] in (512, 2048) else (5, 5)
        ax.annotate("Vector add" if is_add else str(row["size"]), (x, y),
                    xytext=offset, textcoords="offset points")
    ax.set(title="FP32 roofline for matrix multiplication and vector addition",
           xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Performance (GFLOP/s)")
    ax.grid(alpha=0.2, which="both")
    ax.legend()
    save_plot(figure, directory, "roofline.png")
    return {"threads": physical_threads, "peak_gflops": PEAK_GFLOPS,
            "peak_gbps": PEAK_GBPS, "ridge_flops_per_byte": ridge, "workloads": rows}


@torch.inference_mode()
def compare_runtimes(bench, model, images, directory):
    torch.set_num_threads(1)
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(MODEL_DIR / "baseline.onnx"),
                                   sess_options=session_options,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    expected = model(images[:32]).numpy()
    actual = session.run(None, {input_name: images[:32].numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))

    sample = images[:1]
    ort_input = {input_name: sample.numpy()}
    predictions = {
        "PyTorch": lambda: model(sample),
        "ONNX Runtime": lambda: session.run(None, ort_input),
    }
    calls = {name: [] for name in predictions}
    for block in range(1, RUNTIME_BLOCKS + 1):
        order = list(predictions) if block % 2 else list(reversed(predictions))
        for name in order:
            calls[name].append(
                bench.record("runtime", name, block, predictions[name], REPETITIONS)
            )

    medians = {name: np.median(blocks, axis=1) for name, blocks in calls.items()}
    differences = medians["PyTorch"] - medians["ONNX Runtime"]
    bootstrap = np.random.default_rng(SEED).choice(
        differences, size=(10_000, RUNTIME_BLOCKS), replace=True
    )
    interval = np.percentile(np.median(bootstrap, axis=1), (2.5, 97.5))
    runtimes = {}
    for name in predictions:
        q25, q75 = np.percentile(medians[name], (25, 75))
        runtimes[name] = {
            **timing_summary(np.concatenate(calls[name])),
            "block_medians_ms": medians[name].tolist(),
            "block_iqr_ms": float(q75 - q25),
        }

    effect = float(np.median(differences))
    variation = max(runtime["block_iqr_ms"] for runtime in runtimes.values())
    figure, ax = plt.subplots(figsize=(7, 4))
    for name, values in medians.items():
        ax.plot(range(1, RUNTIME_BLOCKS + 1), values, "o-", label=name)
    ax.set(xlabel="Paired block", ylabel="Median latency (ms)",
           title="Single-image latency across benchmark blocks")
    ax.set_xticks(range(1, RUNTIME_BLOCKS + 1))
    ax.grid(alpha=0.25)
    ax.legend()
    save_plot(figure, directory, "runtime_comparison.png")
    return {
        "runtimes": runtimes,
        "max_logit_error": float(np.max(np.abs(actual - expected))),
        "matching_predictions": int(len(actual)),
        "pytorch_minus_onnx_ms": effect,
        "paired_bootstrap_95pct_ms": interval.tolist(),
        "largest_block_iqr_ms": variation,
        "exceeds_run_to_run_variation": bool(
            (interval[0] > 0 or interval[1] < 0) and abs(effect) > variation
        ),
    }


def track(directory, name, operation):
    tracker = OfflineEmissionsTracker(
        country_iso_code="POL", measure_power_secs=1, tracking_mode="machine",
        output_dir=str(directory), output_file="emissions.csv",
        project_name=name, log_level="warning",
    )
    tracker.start()
    start = perf_counter_ns()
    try:
        operation()
    finally:
        duration = (perf_counter_ns() - start) / 1e9
        emissions_kg = tracker.stop()

    data = tracker.final_emissions_data
    return {
        "seconds": duration, "energy_kwh": float(data.energy_consumed),
        "emissions_kg_co2e": float(emissions_kg),
        "cpu_energy_kwh": float(data.cpu_energy),
        "ram_energy_kwh": float(data.ram_energy),
        "gpu_energy_kwh": float(data.gpu_energy),
    }


def energy_runs(directory, model, train_data, test_data, max_threads):
    torch.set_num_threads(min(4, max_threads))
    generator = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(train_data), generator=generator)[:2048]
    train_images = train_data.data[order].unsqueeze(1).float().div_(255)
    train_labels = train_data.targets[order]
    test_images = test_data.data.unsqueeze(1).float().div_(255)
    torch.manual_seed(SEED)
    learner = fashion_cnn().train()
    optimizer = torch.optim.Adam(learner.parameters())
    criterion = nn.CrossEntropyLoss()
    losses = []

    def train_epoch():
        for images, labels in zip(train_images.split(64), train_labels.split(64)):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(learner(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

    @torch.inference_mode()
    def infer_test_split():
        for image in test_images.split(1):
            model(image)

    training = track(directory, "lab09_train", train_epoch)
    training.update(samples=len(train_images), epochs=1,
                    threads=torch.get_num_threads(), mean_loss=float(np.mean(losses)))
    torch.set_num_threads(1)
    inference = track(directory, "lab09_inference", infer_test_split)
    inference.update(samples=len(test_images), batch_size=1, threads=1)
    return {"training": training, "inference": inference}


def machine_details(max_threads, physical_threads):
    battery = psutil.sensors_battery()
    ac_power = battery.power_plugged if battery is not None else None
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        power_status = (ctypes.c_ubyte * 12)()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power_status)):
            ac_power = {0: False, 1: True}.get(power_status[0])
    else:
        cpu_name = platform.processor() or platform.machine()

    from importlib.metadata import version

    return {
        "cpu": cpu_name, "physical_threads": physical_threads,
        "logical_threads": max_threads, "ram_bytes": psutil.virtual_memory().total,
        "ac_power": ac_power, "os": platform.platform(), "python": platform.python_version(),
        "versions": {package: version(package) for package in
                     ("torch", "torchvision", "onnxruntime", "codecarbon", "numpy")},
    }


def main():
    parser = argparse.ArgumentParser(description="Run the Lab 09 CPU benchmarks.")
    parser.add_argument("--data-dir", type=Path, default=REPO / "lab06" / "results" / "data")
    parser.add_argument("--results-dir", type=Path, default=LAB / "results")
    parser.add_argument("--download", action="store_true", help="Download Fashion-MNIST if missing.")
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    max_threads = os.cpu_count() or 1
    physical_threads = psutil.cpu_count(logical=False) or max_threads
    transform = ToTensor()
    train_data = FashionMNIST(args.data_dir, train=True, transform=transform,
                              download=args.download)
    test_data = FashionMNIST(args.data_dir, train=False, transform=transform,
                             download=args.download)
    order = torch.randperm(len(test_data), generator=torch.Generator().manual_seed(SEED))
    sample_indices = order[:max(BATCH_SIZES)].tolist()
    images = torch.stack([test_data[index][0] for index in sample_indices]).contiguous()
    model_path = MODEL_DIR / "baseline.pt"
    model = fashion_cnn()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    environment = machine_details(max_threads, physical_threads)
    bench = Benchmarks()
    print("Measuring latency, batches, and CPU threads", flush=True)
    latency, batches, threads = latency_and_scaling(
        bench, model, images, args.results_dir, max_threads
    )
    print("Comparing PyTorch and ONNX Runtime", flush=True)
    runtime = compare_runtimes(bench, model, images, args.results_dir)
    print("Running the roofline workloads", flush=True)
    roofline_results = roofline(bench, args.results_dir, physical_threads)
    bench.save(args.results_dir / "measurements.csv")
    print("Tracking training and inference emissions", flush=True)
    energy = energy_runs(args.results_dir, model, train_data, test_data, max_threads)
    metrics = {
        "environment": environment, "seed": SEED, "warmup": WARMUP,
        "repetitions": REPETITIONS, "sample_indices": sample_indices,
        "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256((MODEL_DIR / "baseline.onnx").read_bytes()).hexdigest(),
        "latency": latency, "batches": batches, "threads": threads,
        "runtime": runtime, "roofline": roofline_results, "energy": energy,
    }
    (args.results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results saved in {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
