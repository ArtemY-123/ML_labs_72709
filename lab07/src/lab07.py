import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.nn.utils import prune
from torch.utils.benchmark import Timer
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from copy import deepcopy
from pathlib import Path

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epochs = 5
batch_size = 128

transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=transform
)
test_dataset = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

baseline_model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 320),
    nn.ReLU(),
    nn.Linear(320, 10),
).to(device)

optimizer = optim.Adam(baseline_model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print(f"Training on {device}")

for epoch in range(1, epochs + 1):
    baseline_model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = baseline_model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    print(f"Epoch {epoch}/{epochs} | Train loss: {total_loss / len(train_dataset):.4f}")

baseline_model.eval()
correct = 0

with torch.inference_mode():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        predictions = baseline_model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()

test_accuracy = 100 * correct / len(test_dataset)
parameter_count = sum(parameter.numel() for parameter in baseline_model.parameters())

cpu_model = deepcopy(baseline_model).cpu()
sample_image = test_dataset[0][0].unsqueeze(0)

with torch.inference_mode():
    latency = Timer(
        stmt="model(image)",
        globals={"model": cpu_model, "image": sample_image},
        num_threads=1,
    ).blocked_autorange(min_run_time=0.5)

results_dir = Path("../results/results")
results_dir.mkdir(exist_ok=True)

checkpoint_path = results_dir / "baseline_cnn.pt"
torch.save(cpu_model.state_dict(), checkpoint_path)

baseline_results = {
    "Model": "Baseline CNN",
    "Test accuracy (%)": round(test_accuracy, 2),
    "Parameters": parameter_count,
    "Checkpoint size (MiB)": round(checkpoint_path.stat().st_size / 1024**2, 3),
    "Median CPU latency (ms/image)": round(latency.median * 1000, 3),
}

print()
print(pd.DataFrame([baseline_results]).to_string(index=False))

unstructured_targets = [0, 0.25, 0.50, 0.75, 0.90, 0.95]
structured_targets = [0.10, 0.25, 0.50]
fine_tune_epochs = 3

baseline_cpu = deepcopy(baseline_model).cpu().eval()
weight_layer_types = (nn.Conv2d, nn.Linear)
baseline_weight_count = sum(
    layer.weight.numel()
    for layer in baseline_cpu.modules()
    if isinstance(layer, weight_layer_types)
)

pruned_models = {}
pruning_runs = []


def fine_tune_and_evaluate(model):
    model.to(device)
    pruning_optimizer = optim.Adam(model.parameters(), lr=0.0001)

    fine_tune_loader = DataLoader(
        train_dataset,
        batch_size=train_loader.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    model.train()

    for _ in range(fine_tune_epochs):
        for images, labels in fine_tune_loader:
            images, labels = images.to(device), labels.to(device)

            pruning_optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            pruning_optimizer.step()

    model.eval()
    correct = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()

    return 100 * correct / len(test_dataset)


def keep_filters(layer, target):
    remove_count = round(layer.out_channels * target)
    keep_count = layer.out_channels - remove_count
    norms = torch.linalg.vector_norm(layer.weight.detach().flatten(1), dim=1)
    return norms.topk(keep_count).indices.sort().values


def build_structured_model(target):
    model = deepcopy(baseline_cpu)
    conv1, conv2, dense = baseline_cpu[0], baseline_cpu[3], baseline_cpu[7]

    keep1 = keep_filters(conv1, target)
    keep2 = keep_filters(conv2, target)

    spatial_size = dense.in_features // conv2.out_channels
    dense_columns = (
        keep2[:, None] * spatial_size + torch.arange(spatial_size)
    ).flatten()

    model[0] = nn.Conv2d(
        conv1.in_channels, len(keep1), conv1.kernel_size, padding=conv1.padding
    )
    model[3] = nn.Conv2d(
        len(keep1), len(keep2), conv2.kernel_size, padding=conv2.padding
    )
    model[7] = nn.Linear(len(dense_columns), dense.out_features)

    with torch.no_grad():
        model[0].weight.copy_(conv1.weight[keep1])
        model[0].bias.copy_(conv1.bias[keep1])

        model[3].weight.copy_(conv2.weight[keep2][:, keep1])
        model[3].bias.copy_(conv2.bias[keep2])

        model[7].weight.copy_(dense.weight[:, dense_columns])
        model[7].bias.copy_(dense.bias)

    return model


def record_pruning_run(model, method, target, accuracy):
    model.cpu()
    nonzero_weights = sum(
        torch.count_nonzero(layer.weight).item()
        for layer in model.modules()
        if isinstance(layer, weight_layer_types)
    )
    weight_reduction = 100 * (1 - nonzero_weights / baseline_weight_count)

    pruned_models[(method, target)] = model
    pruning_runs.append(
        {
            "Method": method,
            "Target (%)": 100 * target,
            "Weights zeroed or removed (%)": weight_reduction,
            "Test accuracy (%)": accuracy,
        }
    )


print("Training the shared 0% control...", flush=True)
control_model = deepcopy(baseline_cpu)
control_accuracy = fine_tune_and_evaluate(control_model)

for method in ("Global", "Layer-wise"):
    record_pruning_run(control_model, method, 0, control_accuracy)

    for target in unstructured_targets[1:]:
        print(f"Fine-tuning {method} pruning at {target:.0%}...", flush=True)
        model = deepcopy(baseline_cpu)
        parameters_to_prune = [
            (layer, "weight")
            for layer in model.modules()
            if isinstance(layer, weight_layer_types)
        ]

        if method == "Global":
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=target,
            )
        else:
            for layer, name in parameters_to_prune:
                prune.l1_unstructured(layer, name=name, amount=target)

        accuracy = fine_tune_and_evaluate(model)

        for layer, name in parameters_to_prune:
            prune.remove(layer, name)

        record_pruning_run(model, method, target, accuracy)

for target in structured_targets:
    print(f"Fine-tuning structured pruning at {target:.0%}...", flush=True)
    model = build_structured_model(target)
    accuracy = fine_tune_and_evaluate(model)
    record_pruning_run(model, "Structured", target, accuracy)

pruning_results = pd.DataFrame(pruning_runs)
print()
print(pruning_results.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))

for method, results in pruning_results.groupby("Method", sort=False):
    results = results.sort_values("Weights zeroed or removed (%)")
    ax.plot(
        results["Weights zeroed or removed (%)"],
        results["Test accuracy (%)"],
        marker="o",
        label=method,
    )

ax.set(
    title="Fashion-MNIST accuracy after pruning",
    xlabel="Baseline weights zeroed or removed (%)",
    ylabel="Test accuracy (%)",
)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(results_dir / "pruning_accuracy.png", dpi=200, bbox_inches="tight")
plt.show()


from tempfile import TemporaryDirectory


def measure_cpu_latency_ms(model):
    model.cpu().eval()

    with torch.inference_mode():
        measurement = Timer(
            stmt="model(image)",
            globals={"model": model, "image": sample_image.cpu()},
            num_threads=1,
        ).blocked_autorange(min_run_time=0.5)

    return measurement.median * 1000


def measure_checkpoint_sizes(model, checkpoint_dir):
    dense_state = model.state_dict()
    sparse_state = {}

    for name, tensor in dense_state.items():
        if tensor.ndim >= 2:
            sparse_state[name] = {
                "shape": tuple(tensor.shape),
                "weight": tensor.flatten(start_dim=1).to_sparse_csr(),
            }
        else:
            sparse_state[name] = tensor

    dense_path = checkpoint_dir / "dense.pt"
    sparse_path = checkpoint_dir / "sparse.pt"

    torch.save(dense_state, dense_path)
    torch.save(sparse_state, sparse_path)

    return dense_path.stat().st_size, sparse_path.stat().st_size


models_to_benchmark = {("Baseline", 0): baseline_cpu, **pruned_models}
baseline_latency_ms = measure_cpu_latency_ms(baseline_cpu)
benchmark_rows = []

with TemporaryDirectory() as checkpoint_directory:
    checkpoint_dir = Path(checkpoint_directory)

    for (method, target), model in models_to_benchmark.items():
        latency_ms = (
            baseline_latency_ms
            if method == "Baseline"
            else measure_cpu_latency_ms(model)
        )
        dense_bytes, sparse_bytes = measure_checkpoint_sizes(model, checkpoint_dir)

        benchmark_rows.append(
            {
                "Method": method,
                "Pruning target (%)": target * 100,
                "Median CPU latency (ms/image)": latency_ms,
                "Speedup vs baseline (x)": baseline_latency_ms / latency_ms,
                "Dense checkpoint (KiB)": dense_bytes / 1024,
                "Sparse CSR checkpoint (KiB)": sparse_bytes / 1024,
                "Storage saved with CSR (%)": 100 * (1 - sparse_bytes / dense_bytes),
            }
        )

task3_results = pd.DataFrame(benchmark_rows)
task3_results.to_csv(results_dir / "latency_and_storage.csv", index=False)
print(task3_results.round(3).to_string(index=False))

torch.manual_seed(42)

temperature = 4.0
alpha = 0.5
student_epochs = 5

teacher_model = baseline_model.to(device).eval()

student_template = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 60),
    nn.ReLU(),
    nn.Linear(60, 10),
)

plain_student = deepcopy(student_template)
distilled_student = deepcopy(student_template)


def train_student(model, model_name, teacher=None):
    model.to(device).train()
    student_optimizer = optim.Adam(model.parameters(), lr=0.001)

    student_train_loader = DataLoader(
        train_dataset,
        batch_size=train_loader.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    for epoch in range(1, student_epochs + 1):
        total_loss = 0.0

        for images, labels in student_train_loader:
            images, labels = images.to(device), labels.to(device)

            student_optimizer.zero_grad()
            student_logits = model(images)
            label_loss = criterion(student_logits, labels)
            loss = label_loss

            if teacher is not None:
                with torch.no_grad():
                    teacher_log_probs = F.log_softmax(
                        teacher(images) / temperature, dim=1
                    )

                student_log_probs = F.log_softmax(
                    student_logits / temperature, dim=1
                )
                kl_loss = (
                    student_log_probs.exp() * (student_log_probs - teacher_log_probs)
                ).sum(dim=1).mean()

                loss = alpha * label_loss + (1 - alpha) * temperature**2 * kl_loss

            loss.backward()
            student_optimizer.step()
            total_loss += loss.item() * labels.size(0)

        average_loss = total_loss / len(train_dataset)
        print(f"{model_name} | Epoch {epoch}/{student_epochs} | Loss: {average_loss:.4f}")


def measure_test_accuracy(model):
    model.eval()
    correct = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()

    return 100 * correct / len(test_dataset)


train_student(plain_student, "Plain student")
train_student(distilled_student, "Distilled student", teacher=teacher_model)

plain_accuracy = measure_test_accuracy(plain_student)
distilled_accuracy = measure_test_accuracy(distilled_student)

plain_latency_ms = measure_cpu_latency_ms(plain_student)
distilled_latency_ms = measure_cpu_latency_ms(distilled_student)

plain_checkpoint = results_dir / "plain_student_cnn.pt"
distilled_checkpoint = results_dir / "distilled_student_cnn.pt"

torch.save(plain_student.state_dict(), plain_checkpoint)
torch.save(distilled_student.state_dict(), distilled_checkpoint)

comparison_models = [
    ("Teacher (baseline)", baseline_cpu, test_accuracy, checkpoint_path, baseline_latency_ms),
    ("Plain student", plain_student, plain_accuracy, plain_checkpoint, plain_latency_ms),
    (
        "Distilled student",
        distilled_student,
        distilled_accuracy,
        distilled_checkpoint,
        distilled_latency_ms,
    ),
]

task4_results = pd.DataFrame(
    [
        {
            "Model": name,
            "Test accuracy (%)": accuracy,
            "Parameters": sum(parameter.numel() for parameter in model.parameters()),
            "Checkpoint size (KiB)": path.stat().st_size / 1024,
            "Median CPU latency (ms/image)": latency_ms,
        }
        for name, model, accuracy, path, latency_ms in comparison_models
    ]
)

task4_results.to_csv(results_dir / "distillation_comparison.csv", index=False)

print()
print(task4_results.round(3).to_string(index=False))
print(f"\nDistilled minus plain accuracy: {distilled_accuracy - plain_accuracy:+.2f} pp")