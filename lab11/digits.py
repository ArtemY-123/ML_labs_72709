from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent


def certify(model, images, labels, radius):
    logits = model.decision_function(images)
    gaps = logits[np.arange(len(labels)), labels, None] - logits
    weights = model.coef_
    sensitivity = np.abs(weights[:, None, :] - weights[None, :, :]).sum(axis=2)
    lower_margin = gaps - radius * sensitivity[labels]
    lower_margin[np.arange(len(labels)), labels] = np.inf
    return (lower_margin.min(axis=1) > 0).mean()


def main():
    data = load_digits()
    train, test, y_train, y_test = train_test_split(
        data.images / 16, data.target, stratify=data.target, test_size=0.25, random_state=42
    )
    x_train = train.reshape(len(train), -1)
    x_test = test.reshape(len(test), -1)
    baseline = LogisticRegression(C=1, max_iter=1500).fit(x_train, y_train)
    sparse = LogisticRegression(C=1, l1_ratio=1, solver="saga", max_iter=3000,
                                tol=0.0001, random_state=42).fit(x_train, y_train)
    noise = np.random.default_rng(42).standard_normal(test.shape)
    experiments = {
        "Gaussian noise": ([0, 0.05, 0.1, 0.2], lambda s: np.clip(test + s * noise, 0, 1)),
        "Gaussian blur": ([0, 1, 2], lambda s: gaussian_filter(test, sigma=(0, s, s), mode="reflect")),
        "Brightness": ([0.5, 0.75, 1, 1.25, 1.5], lambda s: np.clip(test * s, 0, 1)),
    }
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    units = ["Noise standard deviation", "Blur radius (pixels, Gaussian sigma)", "Brightness factor"]
    for ax, (kind, (levels, transform)), unit in zip(axes, experiments.items(), units):
        accuracy = [baseline.score(transform(level).reshape(len(test), -1), y_test) for level in levels]
        rows.extend((kind, level, acc) for level, acc in zip(levels, accuracy))
        ax.plot(levels, accuracy, "o-", color="#246b68")
        ax.set(title=kind, xlabel=unit, ylim=(0, 1.04), xticks=levels)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test accuracy")
    fig.savefig(OUT / "robustness.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows, columns=["corruption", "severity", "accuracy"]).to_csv(
        OUT / "corruptions.csv", index=False)
    rows = [(name, eps, model.score(x_test, y_test), certify(model, x_test, y_test, eps))
            for name, model in [("Baseline", baseline), ("Sparse", sparse)]
            for eps in [0, 0.01, 0.02, 0.05, 0.1]]
    pd.DataFrame(rows, columns=["model", "epsilon", "clean_accuracy", "certified_accuracy"]).to_csv(
        OUT / "certificates.csv", index=False)


if __name__ == "__main__":
    main()
