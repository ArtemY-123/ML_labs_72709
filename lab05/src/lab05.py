import math
import time
import statistics
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler


torch.set_num_threads(1)
torch.manual_seed(42)
np.random.seed(42)

class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = tuple(parents)
        self.op = op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    __rmul__ = __mul__

    def __pow__(self, power):
        out = Value(self.data ** power, (self,), f"**{power}")

        def backward():
            if power != 0:
                self.grad += power * self.data ** (power - 1) * out.grad

        out._backward = backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "ReLU")

        def backward():
            self.grad += (self.data > 0) * out.grad

        out._backward = backward
        return out

    def sigmoid(self):
        if self.data >= 0:
            e = math.exp(-self.data)
            s = 1 / (1 + e)
        else:
            e = math.exp(self.data)
            s = e / (1 + e)

        out = Value(s, (self,), "sigmoid")

        def backward():
            self.grad += s * (1 - s) * out.grad

        out._backward = backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def backward():
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    def sum(self):
        out = Value(self.data, (self,), "sum")

        def backward():
            self.grad += out.grad

        out._backward = backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1

    def __rtruediv__(self, other):
        return other * self ** -1

    def backward(self):
        topo = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)
                for parent in node.parents:
                    build(parent)
                topo.append(node)

        build(self)

        for node in topo:
            node.grad = 0.0

        self.grad = 1.0

        for node in reversed(topo):
            node._backward()


print("=" * 65)
print("TASKS 1-3: AUTOMATIC DIFFERENTIATION")
print("=" * 65)

a = Value(2.0)
b = Value(3.0)
c = Value(1.0)

result = ((a * b + c) ** 2).relu().sum()
result.backward()

print("Forward result:", result.data)
print("Gradient a:", a.grad)
print("Gradient b:", b.grad)
print("Gradient c:", c.grad)

assert result.data == 49.0
assert a.grad == 42.0
assert b.grad == 28.0
assert c.grad == 14.0

x = Value(2.0)
shared = (x * x + x).relu()
shared.backward()

assert x.grad == 5.0

print("Shared-node gradient:", x.grad)
print("Automatic differentiation: PASSED")


print("\n" + "=" * 65)
print("TASK 4: GRADIENT VERIFICATION")
print("=" * 65)

def custom_gradients(a, b, c):
    va, vb, vc = Value(a), Value(b), Value(c)
    output = ((va * vb + vc) ** 2).relu().sum()
    output.backward()
    return np.array([va.grad, vb.grad, vc.grad])

def pytorch_gradients(a, b, c):
    values = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True)
        for v in [a, b, c]
    ]

    a, b, c = values
    output = ((a * b + c) ** 2).relu().sum()
    output.backward()

    return np.array([v.grad.item() for v in values])

def numerical_gradients(a, b, c, eps=1e-6):
    values = np.array([a, b, c], dtype=np.float64)
    gradients = np.zeros(3)

    def f(v):
        return max(0.0, (v[0] * v[1] + v[2]) ** 2)

    for i in range(3):
        plus = values.copy()
        minus = values.copy()

        plus[i] += eps
        minus[i] -= eps

        gradients[i] = (f(plus) - f(minus)) / (2 * eps)

    return gradients

test_cases = [
    (1.3, -0.7, 2.2),
    (-2.0, 0.9, 0.7),
    (0.5, 2.0, -1.2)
]

max_difference = 0.0

for a, b, c in test_cases:
    custom = custom_gradients(a, b, c)
    pytorch = pytorch_gradients(a, b, c)
    numerical = numerical_gradients(a, b, c)

    diff_torch = np.max(np.abs(custom - pytorch))
    diff_numerical = np.max(np.abs(custom - numerical))

    max_difference = max(
        max_difference,
        diff_torch,
        diff_numerical
    )

    print(f"\nInputs: {a}, {b}, {c}")
    print("Custom:", custom)
    print("PyTorch:", pytorch)
    print("Numerical:", numerical)
    print("Difference PyTorch:", diff_torch)
    print("Difference numerical:", diff_numerical)

print("\nMaximum absolute difference:", max_difference)

assert max_difference < 1e-6
print("Gradient verification: PASSED")


print("\n" + "=" * 65)
print("TASK 5: MAKE_MOONS NEURAL NETWORK TRAINING")
print("=" * 65)

X, y = make_moons(
    n_samples=100,
    noise=0.15,
    random_state=42
)

X = StandardScaler().fit_transform(X).astype(np.float64)
y = y.astype(np.float64)

rng = np.random.default_rng(42)

initial = {
    "w1": rng.normal(0, 0.5, (2, 8)),
    "b1": np.zeros(8),
    "w2": rng.normal(0, 0.5, (8, 1)),
    "b2": np.zeros(1)
}

epochs = 20
learning_rate = 0.5

def train_custom():
    w1 = [
        [Value(initial["w1"][i, j]) for j in range(8)]
        for i in range(2)
    ]

    b1 = [Value(v) for v in initial["b1"]]
    w2 = [Value(v) for v in initial["w2"][:, 0]]
    b2 = Value(initial["b2"][0])

    parameters = [*w1[0], *w1[1], *b1, *w2, b2]
    losses = []

    start = time.perf_counter()

    for epoch in range(epochs):
        total_loss = Value(0.0)

        for row, target in zip(X, y):
            hidden = [
                (
                    row[0] * w1[0][j]
                    + row[1] * w1[1][j]
                    + b1[j]
                ).relu()
                for j in range(8)
            ]

            logit = sum(
                (hidden[j] * w2[j] for j in range(8)),
                b2
            )

            prediction = logit.sigmoid()

            loss = -(
                target * prediction.log()
                + (1 - target) * (1 - prediction).log()
            )

            total_loss = total_loss + loss

        average_loss = total_loss / len(X)
        losses.append(average_loss.data)

        average_loss.backward()

        for parameter in parameters:
            parameter.data -= learning_rate * parameter.grad

    elapsed = time.perf_counter() - start

    W1 = np.array([
        [w1[i][j].data for j in range(8)]
        for i in range(2)
    ])

    B1 = np.array([p.data for p in b1])
    W2 = np.array([p.data for p in w2]).reshape(8, 1)

    logits = np.maximum(0, X @ W1 + B1) @ W2 + b2.data
    predictions = 1 / (1 + np.exp(-logits))

    accuracy = np.mean((predictions[:, 0] >= 0.5) == y)

    return elapsed, losses, accuracy


def train_pytorch():
    xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float64)

    w1 = torch.nn.Parameter(
        torch.tensor(initial["w1"], dtype=torch.float64)
    )

    b1 = torch.nn.Parameter(
        torch.tensor(initial["b1"], dtype=torch.float64)
    )

    w2 = torch.nn.Parameter(
        torch.tensor(initial["w2"], dtype=torch.float64)
    )

    b2 = torch.nn.Parameter(
        torch.tensor(initial["b2"], dtype=torch.float64)
    )

    optimizer = torch.optim.SGD(
        [w1, b1, w2, b2],
        lr=learning_rate
    )

    losses = []
    start = time.perf_counter()

    for epoch in range(epochs):
        optimizer.zero_grad()

        hidden = torch.relu(xt @ w1 + b1)
        predictions = torch.sigmoid(hidden @ w2 + b2)

        loss = torch.nn.functional.binary_cross_entropy(
            predictions, yt
        )

        losses.append(loss.item())

        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - start

    with torch.no_grad():
        predictions = torch.sigmoid(
            torch.relu(xt @ w1 + b1) @ w2 + b2
        )

        accuracy = (
            (predictions >= 0.5) == yt
        ).double().mean().item()

    return elapsed, losses, accuracy


custom_times = []
torch_times = []

for run in range(5):
    custom_time, custom_losses, custom_acc = train_custom()
    torch_time, torch_losses, torch_acc = train_pytorch()

    custom_times.append(custom_time)
    torch_times.append(torch_time)

    print(f"\nRun {run + 1}")
    print(f"Custom autograd: {custom_time:.4f} s")
    print(f"PyTorch autograd: {torch_time:.4f} s")

custom_median = statistics.median(custom_times)
torch_median = statistics.median(torch_times)

print("\nMedian of 5 runs")
print(f"Custom: {custom_median:.6f} s")
print(f"PyTorch: {torch_median:.6f} s")
print(f"Speed ratio: {custom_median / torch_median:.2f}x")
print(f"Custom accuracy: {custom_acc:.4f}")
print(f"PyTorch accuracy: {torch_acc:.4f}")


print("\n" + "=" * 65)
print("TASK 6: EAGER VS TRACED EXECUTION")
print("=" * 65)

model = torch.nn.Sequential(
    torch.nn.Linear(2, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 1),
    torch.nn.Sigmoid()
)

model.eval()

example = torch.randn(256, 2, requires_grad=True)
output = model(example)

traced_model = torch.jit.trace(
    model,
    example.detach()
)

print("Model output shape:", output.shape)
print("Model output dtype:", output.dtype)
print("Autograd function:", output.grad_fn)

print("\nTraced computation graph:")
print(traced_model.inlined_graph)

with torch.no_grad():
    difference = (
        model(example.detach())
        - traced_model(example.detach())
    ).abs().max().item()

print("Maximum output difference:", difference)
assert difference < 1e-6

def benchmark(function, repeats=5, iterations=200, warmup=20):
    with torch.no_grad():
        for _ in range(warmup):
            function()

        times = []

        for _ in range(repeats):
            start = time.perf_counter()

            for _ in range(iterations):
                function()

            elapsed = time.perf_counter() - start
            times.append(elapsed * 1000 / iterations)

    return statistics.median(times)

benchmark_input = torch.randn(2048, 2)

eager_time = benchmark(lambda: model(benchmark_input))
traced_time = benchmark(
    lambda: traced_model(benchmark_input)
)

print("\nMedian execution times")
print(f"Eager: {eager_time:.6f} ms")
print(f"Traced: {traced_time:.6f} ms")
print(f"Speed ratio: {eager_time / traced_time:.2f}x")


print("\n" + "=" * 65)
print("TASK 6: TENSOR CONTIGUITY")
print("=" * 65)

base = torch.randn(1024, 1024)

noncontiguous = base[:, ::2]
contiguous = noncontiguous.contiguous()

print("\nContiguous tensor")
print("Shape:", contiguous.shape)
print("Dtype:", contiguous.dtype)
print("Stride:", contiguous.stride())
print("Contiguous:", contiguous.is_contiguous())

print("\nNon-contiguous tensor")
print("Shape:", noncontiguous.shape)
print("Dtype:", noncontiguous.dtype)
print("Stride:", noncontiguous.stride())
print("Contiguous:", noncontiguous.is_contiguous())

assert torch.equal(contiguous, noncontiguous)

def operation(tensor):
    return (tensor * 1.2).relu().sum(dim=1)

contiguous_time = benchmark(
    lambda: operation(contiguous)
)

noncontiguous_time = benchmark(
    lambda: operation(noncontiguous)
)

print("\nMedian operation times")
print(f"Contiguous: {contiguous_time:.6f} ms")
print(f"Non-contiguous: {noncontiguous_time:.6f} ms")

print(
    "Speed ratio:",
    round(noncontiguous_time / contiguous_time, 2)
)


print("\n" + "=" * 65)
print("RESULTS VISUALIZATION")
print("=" * 65)

comparisons = [
    (
        "Custom Autograd vs PyTorch",
        ["Custom", "PyTorch"],
        [custom_median * 1000, torch_median * 1000],
        "Training time (ms)"
    ),
    (
        "Eager vs Traced Execution",
        ["Eager", "Traced"],
        [eager_time, traced_time],
        "Execution time (ms)"
    ),
    (
        "Contiguous vs Non-Contiguous",
        ["Contiguous", "Non-contiguous"],
        [contiguous_time, noncontiguous_time],
        "Operation time (ms)"
    )
]

for title, labels, values, ylabel in comparisons:
    plt.figure(figsize=(7, 4))

    bars = plt.bar(labels, values)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

    plt.ylim(0, max(values) * 1.2)
    plt.tight_layout()
    plt.show()


plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    custom_losses,
    label="Custom Autograd",
    marker="o"
)

plt.plot(
    range(1, epochs + 1),
    torch_losses,
    label="PyTorch",
    linestyle="--"
)

plt.title("Neural Network Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


print("\n" + "=" * 65)
print("FINAL LAB SUMMARY")
print("=" * 65)

print("Tasks 1-3: Automatic differentiation completed")
print("Task 4: Gradient verification passed")
print("Task 5: Neural network training completed")
print("Task 6: Execution and tensor benchmarks completed")

print(f"\nMaximum gradient error: {max_difference:.10f}")
print(f"Custom training accuracy: {custom_acc:.4f}")
print(f"PyTorch training accuracy: {torch_acc:.4f}")

if traced_time < eager_time:
    print("Tracing reduced execution time in this benchmark.")
else:
    print("Tracing did not reduce execution time in this benchmark.")

if noncontiguous_time > contiguous_time:
    print("The non-contiguous view was slower for this operation.")
else:
    print("The non-contiguous view was not slower for this operation.")

print("\nCompilation or tracing can reduce repeated execution overhead.")
print("Benefits depend on model size, workload, hardware and warm-up.")
print("Non-contiguous memory layouts can affect operation performance.")
print("All lab tasks completed.")
