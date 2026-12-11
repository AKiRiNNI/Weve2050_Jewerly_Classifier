"""Predict the Top-3 jewelry SKUs for one image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from extract_embeddings import choose_device


TRAIN_EMBEDDINGS_PATH = Path("augmented_embeddings.npz")
RANDOM_STATE = 42


def predict(image_path: Path, embeddings_path: Path = TRAIN_EMBEDDINGS_PATH) -> None:
    register_heif_opener()
    training_data = np.load(embeddings_path)
    train_x = training_data["embeddings"]
    train_y = training_data["labels"]

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5_000, random_state=RANDOM_STATE),
    )
    classifier.fit(train_x, train_y)

    device = choose_device()
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)

    with Image.open(image_path) as image:
        input_tensor = (
            weights.transforms()(image.convert("RGB")).unsqueeze(0).to(device)
        )

    with torch.no_grad():
        embedding = model(input_tensor).cpu().numpy()

    probabilities = classifier.predict_proba(embedding)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]

    print(f"Image: {image_path}")
    print("Top-3 predictions:")
    for rank, index in enumerate(top_indices, start=1):
        print(
            f"  {rank}. {classifier.classes_[index]} "
            f"({probabilities[index] * 100:.1f}%)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a JPG, JPEG, PNG, or HEIC image")
    parser.add_argument(
        "--embeddings", type=Path, default=TRAIN_EMBEDDINGS_PATH
    )
    arguments = parser.parse_args()
    predict(arguments.image, arguments.embeddings)
