"""Recursively convert dataset HEIC images to neighboring JPEG files."""

from pathlib import Path

from PIL import Image
from pillow_heif import register_heif_opener


DATA_ROOT = Path("data")


def convert_heic_images(
    data_root: Path = DATA_ROOT,
) -> int:
    """Convert HEIC files below data_root to neighboring JPG files."""
    register_heif_opener()
    converted_count = 0

    for source_path in sorted(data_root.rglob("*")):
        if not source_path.is_file() or source_path.suffix.lower() != ".heic":
            continue

        output_path = source_path.with_suffix(".jpg")

        with Image.open(source_path) as image:
            image.convert("RGB").save(output_path, "JPEG", quality=95)

        converted_count += 1
        print(f"Converted: {source_path} -> {output_path}")

    print(f"Total converted: {converted_count}")
    return converted_count


if __name__ == "__main__":
    convert_heic_images()
