"""Extract pretrained ResNet50 embeddings from the collected JPEG images."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50


IMAGE_ROOT = Path("data/collected")
OUTPUT_PATH = Path("embeddings.npz")
SKU_LABELS = {f"SKU_{index:02d}" for index in range(1, 11)}
EMBEDDING_SIZE = 2048


def find_images(image_root: Path) -> list[Path]:
    """Return JPG images from SKU_01 through SKU_10 in stable order."""
    return sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".jpg"
        and path.relative_to(image_root).parts[0] in SKU_LABELS
    )


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_embeddings(
    image_root: Path = IMAGE_ROOT,
    output_path: Path = OUTPUT_PATH,
    augmentations_per_image: int = 0,
) -> None:
    image_paths = find_images(image_root)
    device = choose_device()

    weights = ResNet50_Weights.DEFAULT
    preprocess = weights.transforms()
    augmented_preprocess = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                224, scale=(0.55, 1.0), ratio=(0.8, 1.2), antialias=True
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(
                brightness=0.35, contrast=0.35, saturation=0.2
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=preprocess.mean, std=preprocess.std),
        ]
    )
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)

    embeddings: list[np.ndarray] = []
    labels: list[str] = []
    saved_paths: list[str] = []
    variants: list[str] = []

    torch.manual_seed(42)

    with torch.no_grad():
        for image_path in image_paths:
            with Image.open(image_path) as image:
                rgb_image = image.convert("RGB")
                input_tensors = [preprocess(rgb_image)]
                input_tensors.extend(
                    augmented_preprocess(rgb_image)
                    for _ in range(augmentations_per_image)
                )

            batch = torch.stack(input_tensors).to(device)
            batch_embeddings = model(batch).cpu().numpy()
            label = image_path.relative_to(image_root).parts[0]
            embeddings.extend(batch_embeddings)
            labels.extend([label] * len(batch_embeddings))
            saved_paths.extend([str(image_path)] * len(batch_embeddings))
            variants.append("original")
            variants.extend(
                f"augmentation_{index + 1}"
                for index in range(augmentations_per_image)
            )

    embedding_array = (
        np.stack(embeddings).astype(np.float32)
        if embeddings
        else np.empty((0, EMBEDDING_SIZE), dtype=np.float32)
    )
    label_array = np.asarray(labels)
    path_array = np.asarray(saved_paths)

    np.savez_compressed(
        output_path,
        embeddings=embedding_array,
        labels=label_array,
        image_paths=path_array,
        variants=np.asarray(variants),
    )

    print(f"Images loaded: {len(image_paths)}")
    print(f"Embeddings generated: {len(embedding_array)}")
    print(f"Embedding shape: {embedding_array.shape}")
    print(f"Class counts: {dict(sorted(Counter(labels).items()))}")
    print(f"Saved embeddings to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--augmentations-per-image", type=int, default=0)
    arguments = parser.parse_args()
    extract_embeddings(
        arguments.image_root,
        arguments.output,
        arguments.augmentations_per_image,
    )
