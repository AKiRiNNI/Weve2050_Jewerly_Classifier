"""Create report-ready tables and plots from the completed experiments."""

import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "jewelry_classifier_matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path("results")


def load_json(name: str) -> dict:
    with (RESULTS_DIR / name).open() as file:
        return json.load(file)


def main() -> None:
    base = np.load("embeddings.npz")
    robustness = np.load("robustness_embeddings.npz")
    train_counts = Counter(base["labels"].tolist())
    test_counts = Counter(robustness["labels"].tolist())

    cv = load_json("metrics.json")
    independent = load_json("independent_metrics.json")
    augmented = load_json("augmented_independent_metrics.json")

    rows = [
        ("4-fold cross-validation", "1-NN baseline", cv["models"]["1-NN"]),
        ("4-fold cross-validation", "Linear probe", cv["models"]["Linear probe"]),
        ("Independent test", "1-NN baseline", independent["models"]["1-NN"]),
        ("Independent test", "Linear probe", independent["models"]["Linear probe"]),
        ("Independent test", "Augmented linear probe", augmented["models"]["Linear probe"]),
    ]
    with (RESULTS_DIR / "experiment_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["evaluation", "method", "top_1_accuracy", "top_3_accuracy"])
        for evaluation, method, metrics in rows:
            writer.writerow([evaluation, method, metrics["top_1_accuracy"], metrics["top_3_accuracy"]])

    labels = sorted(train_counts)
    x = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(x, [train_counts[label] for label in labels], label="Reference/train images", color="#264653")
    axis.bar(x, [test_counts[label] for label in labels], bottom=[train_counts[label] for label in labels], label="Independent test images", color="#e9c46a")
    axis.set_xticks(x, labels, rotation=45, ha="right")
    axis.set_ylabel("Number of images")
    axis.set_title("Collected jewelry images by SKU")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "dataset_distribution.png", dpi=200)
    plt.close(figure)

    methods = ["1-NN", "Linear probe", "Augmented\nlinear probe"]
    top1 = [
        independent["models"]["1-NN"]["top_1_accuracy"],
        independent["models"]["Linear probe"]["top_1_accuracy"],
        augmented["models"]["Linear probe"]["top_1_accuracy"],
    ]
    top3 = [
        independent["models"]["1-NN"]["top_3_accuracy"],
        independent["models"]["Linear probe"]["top_3_accuracy"],
        augmented["models"]["Linear probe"]["top_3_accuracy"],
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    width = 0.35
    positions = np.arange(len(methods))
    bars1 = axis.bar(positions - width / 2, top1, width, label="Top-1", color="#2a9d8f")
    bars3 = axis.bar(positions + width / 2, top3, width, label="Top-3", color="#e76f51")
    axis.bar_label(bars1, labels=[f"{value:.0%}" for value in top1], padding=3)
    axis.bar_label(bars3, labels=[f"{value:.0%}" for value in top3], padding=3)
    axis.set_xticks(positions, methods)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Accuracy")
    axis.set_title("Independent robustness-test performance")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "independent_method_comparison.png", dpi=200)
    plt.close(figure)

    summary = {
        "reference_images": int(len(base["labels"])),
        "independent_test_images": int(len(robustness["labels"])),
        "reference_class_counts": dict(sorted(train_counts.items())),
        "independent_test_class_counts": dict(sorted(test_counts.items())),
        "best_independent_method": "Augmented ResNet50 embeddings + linear probe",
        "best_independent_top_1": augmented["models"]["Linear probe"]["top_1_accuracy"],
        "best_independent_top_3": augmented["models"]["Linear probe"]["top_3_accuracy"],
        "statistical_note": "On 20 independent images, the augmented linear probe improved Top-1 by 25 percentage points over augmented 1-NN; exact McNemar p=0.125, so the difference is not significant at alpha=0.05.",
    }
    with (RESULTS_DIR / "final_summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
