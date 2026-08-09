from pathlib import Path
from PIL import Image


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_DIR = PROJECT_ROOT / "datasets" / "raw"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# Utility Functions
# ============================================================

def is_image_file(path: Path) -> bool:
    """Return True if the file has a supported image extension."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def validate_image(image_path: Path) -> bool:
    """
    Check whether an image can be opened and verified.

    Returns:
        True  -> valid image
        False -> corrupted/unreadable image
    """
    try:
        with Image.open(image_path) as image:
            image.verify()

        return True

    except Exception:
        return False


def validate_dataset(dataset_path: Path):
    """Validate one dataset and print statistics."""

    print("\n" + "=" * 70)
    print(f"DATASET: {dataset_path.name}")
    print("=" * 70)

    if not dataset_path.exists():
        print(f"ERROR: Dataset not found: {dataset_path}")
        return

    class_directories = sorted(
        [directory for directory in dataset_path.iterdir() if directory.is_dir()]
    )

    if not class_directories:
        print("WARNING: No class directories found.")
        return

    total_images = 0
    valid_images = 0
    invalid_images = 0

    print(f"Classes found: {len(class_directories)}\n")

    for class_directory in class_directories:

        image_files = [
            file
            for file in class_directory.iterdir()
            if file.is_file() and is_image_file(file)
        ]

        class_valid = 0
        class_invalid = 0

        for image_path in image_files:

            total_images += 1

            if validate_image(image_path):
                valid_images += 1
                class_valid += 1
            else:
                invalid_images += 1
                class_invalid += 1

        print(
            f"{class_directory.name:20} "
            f"Images: {len(image_files):6} | "
            f"Valid: {class_valid:6} | "
            f"Invalid: {class_invalid:6}"
        )

    print("\n" + "-" * 70)
    print("SUMMARY")
    print("-" * 70)

    print(f"Classes        : {len(class_directories)}")
    print(f"Total images   : {total_images}")
    print(f"Valid images   : {valid_images}")
    print(f"Invalid images : {invalid_images}")

    if invalid_images == 0:
        print("\nStatus: ALL IMAGES VALID")
    else:
        print("\nStatus: INVALID IMAGES FOUND")


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AccessBridge - Sign Language Dataset Validation")
    print("=" * 70)

    print(f"\nRaw dataset directory:")
    print(RAW_DATASET_DIR)

    if not RAW_DATASET_DIR.exists():
        print("\nERROR: datasets/raw directory does not exist.")
        return

    datasets = sorted(
        [
            directory
            for directory in RAW_DATASET_DIR.iterdir()
            if directory.is_dir()
        ]
    )

    if not datasets:
        print("\nERROR: No datasets found inside datasets/raw/")
        return

    print(f"\nDatasets found: {len(datasets)}")

    for dataset in datasets:
        validate_dataset(dataset)

    print("\n" + "=" * 70)
    print("Dataset validation completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()