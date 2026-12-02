
from pathlib import Path
from contextlib import nullcontext
import random
import time
import copy

import yaml
import mlflow
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.profiler import profile, record_function, ProfilerActivity
from torchvision import datasets, transforms

with open("config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

ROOT = Path(CFG["results_dir"])
PLOTS = ROOT / "plots"
TABLES = ROOT / "tables"
CHECKPOINTS = ROOT / "checkpoints"
PROFILE = ROOT / "profile"

for folder in [ROOT, PLOTS, TABLES, CHECKPOINTS, PROFILE]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all():
    random.seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG["seed"])


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = F.unfold(x, 7, stride=7).transpose(1, 2)
        return self.head(self.encoder(self.proj(x)).mean(1))


def model_new():
    return {
        "cnn": CNN,
        "mlp": MLP,
        "attention": Attention
    }[CFG["model"]]().to(DEVICE)


def make_optimizer(model, name):
    if name == "SGD":
        return torch.optim.SGD(
            model.parameters(),
            lr=CFG["sgd_lr"],
            momentum=CFG["momentum"]
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=CFG["adam_lr"]
    )


def make_scheduler(opt, name, epochs):
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(opt, 3, 0.5)
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    if name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=2
        )
    return None


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def data_loader(data, batch, workers=0, shuffle=False, epoch=0):
    return DataLoader(
        data,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=DEVICE.type == "cuda",
        generator=torch.Generator().manual_seed(CFG["seed"] + epoch)
    )


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    correct, total, loss_sum = 0, 0, 0

    for x, y in data_loader(data, 512):
        x, y = x.to(DEVICE), y.to(DEVICE)
        output = model(x)
        loss_sum += F.cross_entropy(output, y, reduction="sum").item()
        correct += (output.argmax(1) == y).sum().item()
        total += len(y)

    return loss_sum / total, correct / total


def train_epoch(model, data, optimizer, accumulation=1, timing=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    correct, total, loss_sum = 0, 0, 0
    process = psutil.Process()

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    peak_memory = process.memory_info().rss / 2**20
    iterator = iter(data)
    sync()
    start = time.perf_counter()

    for i in range(len(data)):
        t = time.perf_counter()

        with record_function("data_loading"):
            x, y = next(iterator)
            x, y = x.to(DEVICE), y.to(DEVICE)

        sync()
        if timing is not None:
            timing["data_loading"] += time.perf_counter() - t

        t = time.perf_counter()

        with record_function("forward"):
            output = model(x)
            loss = F.cross_entropy(output, y, reduction="sum")

        sync()
        if timing is not None:
            timing["forward"] += time.perf_counter() - t

        t = time.perf_counter()

        group_start = (i // accumulation) * accumulation * data.batch_size
        group_size = min(
            accumulation * data.batch_size,
            len(data.dataset) - group_start
        )

        with record_function("backward"):
            (loss / group_size).backward()

        sync()
        if timing is not None:
            timing["backward"] += time.perf_counter() - t

        t = time.perf_counter()

        if (i + 1) % accumulation == 0 or i + 1 == len(data):
            with record_function("optimizer_step"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        sync()
        if timing is not None:
            timing["optimizer_step"] += time.perf_counter() - t

        loss_sum += loss.item()
        correct += (output.argmax(1) == y).sum().item()
        total += len(y)

        peak_memory = max(
            peak_memory,
            process.memory_info().rss / 2**20
        )

    sync()
    seconds = time.perf_counter() - start

    if DEVICE.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated() / 2**20

    return {
        "loss": loss_sum / total,
        "accuracy": correct / total,
        "throughput": total / seconds,
        "seconds": seconds,
        "memory_mb": peak_memory
    }


def experiment(
    name, train, val, test, epochs=5, batch=128,
    workers=0, optimizer_name="Adam",
    scheduler_name="None", accumulation=1, interrupt=None
):
    seed_all()
    model = model_new()
    opt = make_optimizer(model, optimizer_name)
    scheduler = make_scheduler(opt, scheduler_name, epochs)
    checkpoint = CHECKPOINTS / f"{name}.pt"
    history = []

    with mlflow.start_run(run_name=name):
        mlflow.log_params({
            "model": CFG["model"],
            "seed": CFG["seed"],
            "batch": batch,
            "workers": workers,
            "epochs": epochs,
            "optimizer": optimizer_name,
            "scheduler": scheduler_name,
            "accumulation": accumulation
        })

        for epoch in range(1, epochs + 1):
            if interrupt and epoch == interrupt + 1:
                saved = torch.load(
                    checkpoint, map_location=DEVICE, weights_only=False
                )
                model = model_new()
                opt = make_optimizer(model, optimizer_name)
                scheduler = make_scheduler(opt, scheduler_name, epochs)
                model.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])

                if scheduler:
                    scheduler.load_state_dict(saved["scheduler"])

                history = saved["history"]
                random.setstate(saved["python_rng"])
                np.random.set_state(saved["numpy_rng"])
                torch.set_rng_state(saved["torch_rng"])

                if DEVICE.type == "cuda":
                    torch.cuda.set_rng_state_all(saved["cuda_rng"])

                print(f"{name}: resumed from epoch {interrupt}")

            data = data_loader(train, batch, workers, True, epoch)
            metrics = train_epoch(model, data, opt, accumulation)
            val_loss, val_acc = evaluate(model, val)

            row = {
                "epoch": epoch,
                **metrics,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "lr": opt.param_groups[0]["lr"]
            }
            history.append(row)

            mlflow.log_metrics(
                {k: v for k, v in row.items() if k != "epoch"},
                step=epoch
            )

            if scheduler_name == "ReduceLROnPlateau":
                scheduler.step(val_loss)
            elif scheduler:
                scheduler.step()

            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "history": history,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if DEVICE.type == "cuda" else None
            }, checkpoint)

            print(
                f"{name} | Epoch {epoch}/{epochs} | "
                f"Train: {metrics['accuracy']:.4f} | Val: {val_acc:.4f}"
            )

        test_loss, test_acc = evaluate(model, test)
        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_accuracy": test_acc
        })

        df = pd.DataFrame(history)
        path = TABLES / f"{name}.csv"
        df.to_csv(path, index=False)
        mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(checkpoint))

    return {
        "accuracy": test_acc,
        "history": df,
        "throughput": len(train) * epochs / df.seconds.sum(),
        "memory": df.memory_mb.max()
    }


def plot(name, x, curves, xlabel, ylabel):
    plt.figure(figsize=(8, 5))
    for label, values in curves.items():
        plt.plot(x, values, marker="o", label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(name.replace("_", " ").title())
    if len(curves) > 1:
        plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS / f"{name}.png", dpi=150)
    plt.close()


def main():
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment(CFG["experiment_name"])
    seed_all()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    full = datasets.FashionMNIST(
        CFG["data_dir"], train=True,
        download=True, transform=transform
    )
    test = datasets.FashionMNIST(
        CFG["data_dir"], train=False,
        download=True, transform=transform
    )
    train, val = random_split(
        full, [55000, 5000],
        generator=torch.Generator().manual_seed(CFG["seed"])
    )

    print("TASK 1: BASELINE")
    experiment("baseline", train, val, test, CFG["baseline_epochs"])

    print("TASK 2: PROFILING")
    seed_all()
    model = model_new()
    opt = make_optimizer(model, "Adam")
    times = dict.fromkeys(
        ["data_loading", "forward", "backward", "optimizer_step"], 0.0
    )
    activities = [ProfilerActivity.CPU]
    if DEVICE.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, profile_memory=True) as prof:
        train_epoch(
            model, data_loader(train, 128, 0, True), opt, timing=times
        )

    prof.export_chrome_trace(str(PROFILE / "trace.json"))
    (PROFILE / "operators.txt").write_text(
        prof.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=30
        ),
        encoding="utf-8"
    )

    profile_df = pd.DataFrame({
        "phase": list(times),
        "seconds": list(times.values())
    })
    profile_df["percent"] = (
        profile_df.seconds / profile_df.seconds.sum() * 100
    )
    profile_df.to_csv(TABLES / "profiling.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.bar(profile_df.phase, profile_df.percent)
    plt.xticks(rotation=20)
    plt.ylabel("Time (%)")
    plt.tight_layout()
    plt.savefig(PLOTS / "profiling.png", dpi=150)
    plt.close()

    with mlflow.start_run(run_name="profiler"):
        mlflow.log_metrics({
            f"{r.phase}_percent": r.percent
            for r in profile_df.itertuples()
        })
        mlflow.log_artifacts(str(PROFILE), artifact_path="profile")
        mlflow.log_artifact(str(TABLES / "profiling.csv"))

    print(profile_df)

    print("TASK 3: WORKER STUDY")
    worker_rows = []

    for workers in CFG["worker_study"]:
        r = experiment(
            f"workers_{workers}", train, val, test,
            epochs=1, workers=workers
        )
        worker_rows.append({
            "workers": workers,
            "throughput": r["throughput"]
        })

    wd = pd.DataFrame(worker_rows)
    wd.to_csv(TABLES / "workers.csv", index=False)
    plot(
        "worker_throughput", wd.workers,
        {"Throughput": wd.throughput},
        "Workers", "Samples/s"
    )
    print(wd)

    print("TASK 4: BATCH SIZE STUDY")
    batch_rows = []

    for batch in CFG["batch_study"]:
        r = experiment(
            f"batch_{batch}", train, val, test,
            epochs=CFG["batch_study_epochs"], batch=batch
        )
        batch_rows.append({
            "batch": batch,
            "throughput": r["throughput"],
            "memory_mb": r["memory"],
            "accuracy": r["accuracy"]
        })

    bd = pd.DataFrame(batch_rows)
    bd.to_csv(TABLES / "batches.csv", index=False)

    for metric in ["throughput", "memory_mb", "accuracy"]:
        plot(
            f"batch_{metric}", bd.batch,
            {metric: bd[metric]},
            "Batch size", metric
        )

    print(bd)

    print("TASK 5: OPTIMIZERS AND SCHEDULERS")
    schedule_rows = []
    schedule_curves = {}

    for optimizer_name in ["SGD", "Adam"]:
        for scheduler_name in [
            "StepLR", "CosineAnnealingLR", "ReduceLROnPlateau"
        ]:
            name = f"{optimizer_name}_{scheduler_name}"
            r = experiment(
                name, train, val, test,
                epochs=CFG["scheduler_study_epochs"],
                optimizer_name=optimizer_name,
                scheduler_name=scheduler_name
            )
            schedule_rows.append({
                "optimizer": optimizer_name,
                "scheduler": scheduler_name,
                "accuracy": r["accuracy"]
            })
            schedule_curves[name] = r["history"].val_accuracy

    sd = pd.DataFrame(schedule_rows)
    sd.to_csv(TABLES / "schedulers.csv", index=False)
    plot(
        "scheduler_comparison",
        range(1, CFG["scheduler_study_epochs"] + 1),
        schedule_curves, "Epoch", "Validation accuracy"
    )
    print(sd)

    print("TASK 6: GRADIENT ACCUMULATION")
    normal = experiment(
        "normal_256", train, val, test,
        CFG["accumulation_epochs"], batch=256
    )
    accumulated = experiment(
        "accumulation_64x4", train, val, test,
        CFG["accumulation_epochs"], batch=64, accumulation=4
    )

    plot(
        "gradient_accumulation",
        normal["history"].epoch,
        {
            "Batch 256": normal["history"].val_accuracy,
            "Batch 64 x 4": accumulated["history"].val_accuracy
        },
        "Epoch", "Validation accuracy"
    )

    accumulation_df = pd.DataFrame({
        "method": ["batch_256", "batch_64_accum_4"],
        "test_accuracy": [normal["accuracy"], accumulated["accuracy"]]
    })
    accumulation_df.to_csv(
        TABLES / "accumulation.csv", index=False
    )
    print(accumulation_df)

    print("TASK 7: CHECKPOINT RESUME")
    continuous = experiment(
        "continuous", train, val, test,
        CFG["resume_epochs"]
    )
    resumed = experiment(
        "resumed", train, val, test,
        CFG["resume_epochs"], interrupt=CFG["resume_at"]
    )

    plot(
        "checkpoint_resume",
        continuous["history"].epoch,
        {
            "Continuous": continuous["history"].val_accuracy,
            "Resumed": resumed["history"].val_accuracy
        },
        "Epoch", "Validation accuracy"
    )

    difference = np.max(np.abs(
        continuous["history"].val_accuracy.to_numpy() -
        resumed["history"].val_accuracy.to_numpy()
    ))

    pd.DataFrame({
        "epoch": continuous["history"].epoch,
        "continuous": continuous["history"].val_accuracy,
        "resumed": resumed["history"].val_accuracy
    }).to_csv(TABLES / "resume.csv", index=False)

    print("Resume maximum difference:", difference)
    print("All experiments completed.")
    print("Results:", ROOT.resolve())


if __name__ == "__main__":
    main()
