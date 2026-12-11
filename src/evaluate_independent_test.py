"""Evaluate trained SKU classifiers on the independent robustness images."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_embeddings import (
    RANDOM_STATE,
    bootstrap_accuracy_difference,
    exact_mcnemar_pvalue,
    nearest_class_rankings,
    top_k_accuracy,
)
import matplotlib.pyplot as plt


TRAIN_EMBEDDINGS_PATH = Path("embeddings.npz")
TEST_EMBEDDINGS_PATH = Path("robustness_embeddings.npz")
RESULTS_DIR = Path("results")


def evaluate_independent_test(
    train_embeddings_path: Path = TRAIN_EMBEDDINGS_PATH,
    result_prefix: str = "independent",
) -> None:
    train = np.load(train_embeddings_path)
    test = np.load(TEST_EMBEDDINGS_PATH)
    train_x, train_y = train["embeddings"], train["labels"]
    test_x, test_y = test["embeddings"], test["labels"]
    test_paths = test["image_paths"]
    classes = np.unique(train_y)

    unknown_labels = set(test_y) - set(classes)
    if unknown_labels:
        raise ValueError(f"Test labels absent from training data: {sorted(unknown_labels)}")

    rankings: dict[str, np.ndarray] = {}
    rankings["1-NN"] = nearest_class_rankings(
        train_x, train_y, test_x, classes
    )

    linear_probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5_000, random_state=RANDOM_STATE),
    )
    linear_probe.fit(train_x, train_y)
    probabilities = linear_probe.predict_proba(test_x)
    probability_order = np.argsort(probabilities, axis=1)[:, ::-1]
    rankings["Linear probe"] = linear_probe.classes_[probability_order]

    predictions = {name: ranked[:, 0] for name, ranked in rankings.items()}
    metrics: dict[str, object] = {
        "evaluation": {
            "method": "independent robustness test",
            "training_images": int(len(train_y)),
            "test_images": int(len(test_y)),
            "training_classes": int(len(classes)),
            "test_class_counts": {
                label: int(np.sum(test_y == label)) for label in np.unique(test_y)
            },
        },
        "models": {},
    }

    for name in predictions:
        metrics["models"][name] = {
            "top_1_accuracy": accuracy_score(test_y, predictions[name]),
            "top_3_accuracy": top_k_accuracy(test_y, rankings[name], 3),
            "per_class_top_1": {
                label: accuracy_score(
                    test_y[test_y == label], predictions[name][test_y == label]
                )
                for label in np.unique(test_y)
            },
        }

    nn_correct = predictions["1-NN"] == test_y
    linear_correct = predictions["Linear probe"] == test_y
    metrics["comparison"] = {
        "linear_minus_1nn_top_1": float(linear_correct.mean() - nn_correct.mean()),
        "paired_bootstrap_95_percent_ci": list(
            bootstrap_accuracy_difference(nn_correct, linear_correct)
        ),
        "exact_mcnemar_p_value": exact_mcnemar_pvalue(nn_correct, linear_correct),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / f"{result_prefix}_metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)

    with (RESULTS_DIR / f"{result_prefix}_predictions.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_path",
                "true_label",
                "1nn_top1",
                "1nn_top3",
                "linear_probe_top1",
                "linear_probe_top3",
            ]
        )
        for index in range(len(test_y)):
            writer.writerow(
                [
                    test_paths[index],
                    test_y[index],
                    predictions["1-NN"][index],
                    ";".join(rankings["1-NN"][index, :3]),
                    predictions["Linear probe"][index],
                    ";".join(rankings["Linear probe"][index, :3]),
                ]
            )

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, name in zip(axes, predictions):
        matrix = confusion_matrix(test_y, predictions[name], labels=classes)
        ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
            ax=axis, cmap="Greens", colorbar=False, xticks_rotation=45
        )
        axis.set_title(name)
    figure.suptitle("Independent robustness-test predictions")
    figure.tight_layout()
    figure.savefig(
        RESULTS_DIR / f"{result_prefix}_confusion_matrices.png", dpi=200
    )
    plt.close(figure)

    print(json.dumps(metrics, indent=2))
    print(f"Saved independent-test results to: {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-embeddings", type=Path, default=TRAIN_EMBEDDINGS_PATH
    )
    parser.add_argument("--result-prefix", default="independent")
    arguments = parser.parse_args()
    evaluate_independent_test(arguments.train_embeddings, arguments.result_prefix)
