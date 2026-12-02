#1

from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.ao import quantization as aq
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

SEED = 42
torch.manual_seed(SEED)
torch.set_num_threads(1)

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
REPO = next(
    folder for folder in (start, *start.parents)
    if (folder / "lab08" / "src").is_dir()
)
RESULTS = REPO / "lab08" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
LAB07 = REPO / "lab07" / "src"

train_data = FashionMNIST(LAB07 / "data", train=True, transform=ToTensor())
test_data = FashionMNIST(LAB07 / "data", train=False, transform=ToTensor())
test_loader = DataLoader(test_data, batch_size=128)
sample = test_data[0][0].unsqueeze(0)


def cnn(channels1, channels2, hidden):
    return nn.Sequential(
        nn.Conv2d(1, channels1, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(channels1, channels2, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(channels2 * 49, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 10),
    )


def load_checkpoint(model, filename):
    state = torch.load(
        LAB07 / "results" / filename, map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.eval()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@torch.inference_mode()
def accuracy(model):
    correct = 0
    for images, labels in test_loader:
        correct += (model(images).argmax(dim=1) == labels).sum().item()
    return 100 * correct / len(test_loader.dataset)


@torch.inference_mode()
def latency_ms(predict):
    for _ in range(20):
        predict()

    measurements = []
    for _ in range(100):
        start_time = perf_counter()
        predict()
        measurements.append((perf_counter() - start_time) * 1000)
    return median(measurements)


baseline = load_checkpoint(cnn(32, 64, 320), "baseline_cnn.pt")
distilled = load_checkpoint(cnn(16, 32, 60), "distilled_student_cnn.pt")
print(f"Results directory: {RESULTS}", flush=True)

#2

weights = baseline[3].weight.detach()
max_per_tensor = weights.abs().amax()
max_per_channel = weights.abs().amax(dim=(1, 2, 3), keepdim=True)
error_rows = []

for bits in (8, 4, 2):
    limit = 2 ** (bits - 1) - 1

    for method, maximum in (
        ("per_tensor", max_per_tensor),
        ("per_channel", max_per_channel),
    ):
        scale = maximum / limit
        divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
        integers = (weights / divisor).round().clamp(-limit, limit).to(torch.int8)
        reconstructed = integers.float() * scale

        error_rows.append({
            "bits": bits,
            "method": method,
            "zero_point": 0,
            "scale_min": scale.min().item(),
            "scale_max": scale.max().item(),
            "mse": (weights - reconstructed).square().mean().item(),
            "example_original": weights.flatten()[0].item(),
            "example_scale": scale.flatten()[0].item(),
            "example_integer": integers.flatten()[0].item(),
            "example_reconstructed": reconstructed.flatten()[0].item(),
        })

manual_results = pd.DataFrame(error_rows)
manual_results.to_csv(RESULTS / "manual_quantization.csv", index=False)
print(manual_results.to_string(index=False), flush=True)

#3

apple_silicon = (
    platform.system() == "Darwin"
    and platform.machine().lower() in {"arm64", "aarch64"}
)
preferred_backend = "qnnpack" if apple_silicon else "fbgemm"
engines = torch.backends.quantized.supported_engines

backend = next(
    (name for name in (preferred_backend, "x86", "onednn", "qnnpack") if name in engines),
    None,
)
if backend is None:
    raise RuntimeError(f"No supported quantization backend in this PyTorch build: {engines}")

torch.backends.quantized.engine = backend
print(f"Quantization backend: {backend} (manual requests {preferred_backend})", flush=True)

dynamic_quant = aq.quantize_dynamic(baseline, {nn.Linear}, dtype=torch.qint8)

calibration_indices = torch.randperm(
    len(train_data), generator=torch.Generator().manual_seed(SEED)
)[:500].tolist()
calibration_loader = DataLoader(Subset(train_data, calibration_indices), batch_size=50)

write_json(RESULTS / "calibration.json", {
    "backend": backend,
    "preferred_backend": preferred_backend,
    "seed": SEED,
    "training_indices": calibration_indices,
})


@torch.inference_mode()
def static_ptq(model):
    fused = aq.fuse_modules(
        deepcopy(model).eval(),
        [["0", "1"], ["3", "4"], ["7", "8"]],
    )
    wrapped = nn.Sequential(aq.QuantStub(), fused, aq.DeQuantStub()).eval()
    wrapped.qconfig = aq.get_default_qconfig(backend)

    prepared = aq.prepare(wrapped)
    for images, _ in calibration_loader:
        prepared(images)

    return aq.convert(prepared).eval()


static_quant = static_ptq(baseline)
print("Dynamic and static PTQ complete.", flush=True)

#4

from inspect import signature

import onnx
import onnxruntime as ort

onnx_path = RESULTS / "baseline.onnx"
onnx_input = next(iter(test_loader))[0][:32].contiguous()

export_options = {}
if "dynamo" in signature(torch.onnx.export).parameters:
    export_options["dynamo"] = False

with torch.no_grad():
    torch.onnx.export(
        baseline,
        (sample,),
        str(onnx_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        **export_options,
    )
    expected = baseline(onnx_input).numpy()

onnx.checker.check_model(str(onnx_path))

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession(
    str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
)

actual = session.run(["logits"], {"images": onnx_input.numpy()})[0]
sample_input = {"images": sample.numpy()}
max_error = float(np.max(np.abs(expected - actual)))

onnx_metrics = {
    "validation_images": len(onnx_input),
    "max_absolute_error": max_error,
    "absolute_tolerance": 1e-4,
    "passed": max_error <= 1e-4,
    "latency_ms": latency_ms(lambda: session.run(["logits"], sample_input)),
    "size_kib": onnx_path.stat().st_size / 1024,
}

write_json(RESULTS / "onnx_validation.json", onnx_metrics)
if not onnx_metrics["passed"]:
    raise AssertionError(f"ONNX validation failed: {max_error:.6g}")

print(json.dumps(onnx_metrics, indent=2), flush=True)

#5

def kept_channels(layer):
    scores = layer.weight.detach().flatten(1).norm(dim=1)
    keep_count = round(0.75 * layer.out_channels)
    return scores.topk(keep_count).indices.sort().values


pruned_channels1 = kept_channels(baseline[0])
pruned_channels2 = kept_channels(baseline[3])
pruned = cnn(len(pruned_channels1), len(pruned_channels2), 320)
columns = (pruned_channels2[:, None] * 49 + torch.arange(49)).flatten()

with torch.no_grad():
    pruned[0].weight.copy_(baseline[0].weight[pruned_channels1])
    pruned[0].bias.copy_(baseline[0].bias[pruned_channels1])
    pruned[3].weight.copy_(baseline[3].weight[pruned_channels2][:, pruned_channels1])
    pruned[3].bias.copy_(baseline[3].bias[pruned_channels2])
    pruned[7].weight.copy_(baseline[7].weight[:, columns])
    pruned[7].bias.copy_(baseline[7].bias)
    pruned[9].load_state_dict(baseline[9].state_dict())

train_loader = DataLoader(
    train_data,
    batch_size=128,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
)
optimizer = torch.optim.Adam(pruned.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

print("Fine-tuning the pruned model for one epoch...", flush=True)
pruned.train()

for images, labels in train_loader:
    optimizer.zero_grad()
    loss = criterion(pruned(images), labels)
    loss.backward()
    optimizer.step()

pruned.eval()

variants = {
    "baseline": baseline,
    "pruned": pruned,
    "distilled": distilled,
    "dynamic_quant": dynamic_quant,
    "static_quant": static_quant,
    "pruned_plus_quant": static_ptq(pruned),
    "distilled_plus_quant": static_ptq(distilled),
}

rows = []
for name, model in variants.items():
    path = RESULTS / f"{name}.pt"
    torch.save(model.state_dict(), path)
    rows.append({
        "variant": name,
        "accuracy_pct": accuracy(model),
        "latency_ms": latency_ms(lambda: model(sample)),
        "size_kib": path.stat().st_size / 1024,
        "backend": backend if "quant" in name else "pytorch_float_cpu",
    })
    print(f"Benchmarked {name}", flush=True)

comparison = pd.DataFrame(rows)
comparison.to_csv(RESULTS / "variant_comparison.csv", index=False)
print(comparison.round(3).to_string(index=False), flush=True)

for metric, label in (
    ("latency_ms", "Median CPU latency (ms/image)"),
    ("size_kib", "Checkpoint size (KiB)"),
):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for row in rows:
        ax.scatter(row[metric], row["accuracy_pct"], s=55, label=row["variant"])
    ax.set(xlabel=label, ylabel="Test accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(RESULTS / f"accuracy_vs_{metric}.png", dpi=180)
    plt.close(fig)

minimum_accuracy = rows[0]["accuracy_pct"] - 1.0
tinyml_budget_kib = 256
eligible = comparison[comparison["accuracy_pct"] >= minimum_accuracy]
tiny = comparison[comparison["size_kib"] <= tinyml_budget_kib]

cloud = comparison.sort_values(["accuracy_pct", "latency_ms"], ascending=[False, True])
edge = eligible.sort_values(["latency_ms", "size_kib"])
mobile = eligible.sort_values(["size_kib", "latency_ms"])
tiny = tiny.sort_values(["size_kib", "latency_ms"])

deployment = {
    "edge_mobile_minimum_accuracy_pct": minimum_accuracy,
    "tinyml_checkpoint_budget_kib": tinyml_budget_kib,
    "cloud": cloud.iloc[0]["variant"],
    "edge": edge.iloc[0]["variant"],
    "mobile": mobile.iloc[0]["variant"],
    "tinyml_candidate": None if tiny.empty else tiny.iloc[0]["variant"],
    "benchmark": "CPU, one thread, one test image per timed inference",
    "note": "The TinyML candidate needs runtime, flash, and working RAM checks on the target device.",
}

write_json(RESULTS / "deployment_choices.json", deployment)
print(json.dumps(deployment, indent=2), flush=True)

#6

from contextlib import chdir
from importlib import import_module
import sys

import joblib
import yaml
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

lab04_source = REPO / "lab04" / "src"
if str(lab04_source) not in sys.path:
    sys.path.insert(0, str(lab04_source))

with chdir(lab04_source):
    lab04 = import_module("lab04")

config = yaml.safe_load(
    (lab04_source / "config.yaml").read_text(encoding="utf-8")
)["pipeline"]

seed = int(config["seed"])
target = config["target_column"]
raw = fetch_openml(name="adult", version=2, as_frame=True, parser="auto").frame
labels = raw[target].astype("string").str.strip().str.rstrip(".").eq(">50K").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    raw.drop(columns=[target]),
    labels,
    test_size=config["test_size"],
    random_state=seed,
    stratify=labels,
)

keep = ~X_train.assign(**{target: y_train}).duplicated()
project_baseline = lab04.make_pipeline(
    config["numeric_features"],
    config["categorical_features"],
    seed,
    engineered=False,
)
project_baseline.fit(X_train.loc[keep], y_train.loc[keep])
predictions = project_baseline.predict(X_test)

project_results = RESULTS / "project"
project_results.mkdir(exist_ok=True)
joblib.dump(project_baseline, project_results / "baseline_pipeline.joblib")

project_metrics = {
    "dataset": "UCI Adult (OpenML adult v2)",
    "model": "LogisticRegression",
    "seed": seed,
    "train_rows": int(keep.sum()),
    "test_rows": len(X_test),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "f1": float(f1_score(y_test, predictions)),
}

write_json(project_results / "metrics.json", project_metrics)
print(json.dumps(project_metrics, indent=2), flush=True)