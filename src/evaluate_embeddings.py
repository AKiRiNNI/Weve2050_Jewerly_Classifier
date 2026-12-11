"""Compare frozen-feature 1-NN and linear-probe SKU classifiers."""

import csv
import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "jewelry_classifier_matplotlib")
)
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "jewelry_classifier_cache")
)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize


EMBEDDINGS_PATH = Path("embeddings.npz")
RESULTS_DIR = Path("results")
N_SPLITS = 4
RANDOM_STATE = 42


def top_k_accuracy(y_true: np.ndarray, ranked_labels: np.ndarray, k: int) -> float:
    return float(np.mean([label in predictions[:k] for label, predictions in zip(y_true, ranked_labels)]))


def nearest_class_rankings(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """Rank classes by their nearest cosine-distance training example."""
    train_normalized = normalize(train_embeddings)
    test_normalized = normalize(test_embeddings)
    cosine_distances = 1.0 - test_normalized @ train_normalized.T

    class_distances = np.column_stack(
        [cosine_distances[:, train_labels == label].min(axis=1) for label in classes]
    )
    return classes[np.argsort(class_distances, axis=1)]


def exact_mcnemar_pvalue(first_correct: np.ndarray, second_correct: np.ndarray) -> float:
    """Two-sided exact McNemar p-value for paired correctness outcomes."""
    first_only = int(np.sum(first_correct & ~second_correct))
    second_only = int(np.sum(~first_correct & second_correct))
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(first_only, second_only) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def bootstrap_accuracy_difference(
    first_correct: np.ndarray,
    second_correct: np.ndarray,
    samples: int = 10_000,
) -> tuple[float, float]:
    """Return a paired 95% bootstrap CI for second minus first accuracy."""
    rng = np.random.default_rng(RANDOM_STATE)
    differences = second_correct.astype(float) - first_correct.astype(float)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrap_means = differences[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)


def evaluate() -> None:
    data = np.load(EMBEDDINGS_PATH)
    embeddings = data["embeddings"]
    labels = data["labels"]
    image_paths = data["image_paths"]
    classes = np.unique(labels)

    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    predictions = {
        "1-NN": np.empty(len(labels), dtype=labels.dtype),
        "Linear probe": np.empty(len(labels), dtype=labels.dtype),
    }
    rankings = {
        name: np.empty((len(labels), len(classes)), dtype=labels.dtype)
        for name in predictions
    }
    fold_ids = np.empty(len(labels), dtype=int)

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(embeddings, labels), start=1
    ):
        train_x, test_x = embeddings[train_indices], embeddings[test_indices]
        train_y = labels[train_indices]
        fold_ids[test_indices] = fold

        nn_ranked = nearest_class_rankings(train_x, train_y, test_x, classes)
        rankings["1-NN"][test_indices] = nn_ranked
        predictions["1-NN"][test_indices] = nn_ranked[:, 0]

        linear_probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=5_000, random_state=RANDOM_STATE),
        )
        linear_probe.fit(train_x, train_y)
        probabilities = linear_probe.predict_proba(test_x)
        probability_order = np.argsort(probabilities, axis=1)[:, ::-1]
        linear_ranked = linear_probe.classes_[probability_order]
        rankings["Linear probe"][test_indices] = linear_ranked
        predictions["Linear probe"][test_indices] = linear_ranked[:, 0]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, object] = {
        "evaluation": {
            "method": f"{N_SPLITS}-fold stratified cross-validation",
            "random_state": RANDOM_STATE,
            "images": int(len(labels)),
            "classes": int(len(classes)),
        },
        "models": {},
    }

    for name in predictions:
        metrics["models"][name] = {
            "top_1_accuracy": accuracy_score(labels, predictions[name]),
            "top_3_accuracy": top_k_accuracy(labels, rankings[name], 3),
        }

    nn_correct = predictions["1-NN"] == labels
    linear_correct = predictions["Linear probe"] == labels
    metrics["comparison"] = {
        "linear_minus_1nn_top_1": float(linear_correct.mean() - nn_correct.mean()),
        "paired_bootstrap_95_percent_ci": list(
            bootstrap_accuracy_difference(nn_correct, linear_correct)
        ),
        "exact_mcnemar_p_value": exact_mcnemar_pvalue(nn_correct, linear_correct),
    }

    with (RESULTS_DIR / "metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)

    with (RESULTS_DIR / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_path",
                "true_label",
                "fold",
                "1nn_top1",
                "1nn_top3",
                "linear_probe_top1",
                "linear_probe_top3",
            ]
        )
        for index in range(len(labels)):
            writer.writerow(
                [
                    image_paths[index],
                    labels[index],
                    fold_ids[index],
                    predictions["1-NN"][index],
                    ";".join(rankings["1-NN"][index, :3]),
                    predictions["Linear probe"][index],
                    ";".join(rankings["Linear probe"][index, :3]),
                ]
            )

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, name in zip(axes, predictions):
        matrix = confusion_matrix(labels, predictions[name], labels=classes)
        ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
            ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45
        )
        axis.set_title(name)
    figure.suptitle("Out-of-fold SKU predictions")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=200)
    plt.close(figure)

    print(json.dumps(metrics, indent=2))
    print(f"Saved results to: {RESULTS_DIR}")


if __name__ == "__main__":
    evaluate()
