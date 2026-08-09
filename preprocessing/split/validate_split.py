"""
AccessBridge - Split Dataset Validation

Validates the train/validation/test split.

Checks:
1. Expected datasets exist
2. Expected classes exist
3. No duplicate samples between splits
4. Images are readable
5. Reports image counts
"""

from pathlib import Path
from PIL import Image


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "datasets" / "split"

DATASETS = {
    "asl_characters": 36,
    "asl_words": 12,
    "isl_characters": 35,
}

SPLITS = [
    "train",
    "validation",
    "test",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# Utility Functions
# ============================================================

def get_images(directory):
    """Return all supported image files recursively."""

    if not directory.exists():
        return []

    return [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def validate_image(image_path):
    """Check whether an image can be opened."""

    try:

        with Image.open(image_path) as image:
            image.verify()

        return True

    except Exception:

        return False


# ============================================================
# Dataset Validation
# ============================================================

def validate_dataset(dataset_name, expected_classes):

    dataset_dir = SPLIT_DIR / dataset_name

    print()
    print("=" * 70)
    print(f"Dataset: {dataset_name.upper()}")
    print("=" * 70)

    if not dataset_dir.exists():

        print(
            f"[ERROR] Dataset directory not found: "
            f"{dataset_dir}"
        )

        return False

    all_split_samples = {}

    dataset_success = True

    # --------------------------------------------------------
    # Check each split
    # --------------------------------------------------------

    for split_name in SPLITS:

        split_dir = dataset_dir / split_name

        if not split_dir.exists():

            print(
                f"[ERROR] Missing split: "
                f"{split_name}"
            )

            dataset_success = False
            continue

        class_dirs = [
            directory
            for directory in split_dir.iterdir()
            if directory.is_dir()
        ]

        print()
        print(split_name.upper())
        print("-" * 70)

        print(
            f"Classes found: "
            f"{len(class_dirs)}"
        )

        if len(class_dirs) != expected_classes:

            print(
                f"[WARNING] Expected "
                f"{expected_classes} classes "
                f"but found "
                f"{len(class_dirs)}"
            )

            dataset_success = False

        total_images = 0

        split_samples = set()

        for class_dir in sorted(class_dirs):

            images = get_images(class_dir)

            total_images += len(images)

            invalid_images = []

            for image in images:

                if not validate_image(image):

                    invalid_images.append(image)

            if invalid_images:

                print(
                    f"[ERROR] {class_dir.name}: "
                    f"{len(invalid_images)} "
                    f"invalid images"
                )

                dataset_success = False

            # ------------------------------------------------
            # IMPORTANT:
            # Store class + filename instead of filename only.
            #
            # Example:
            # A/image.jpg
            # B/image.jpg
            #
            # These are different samples.
            # ------------------------------------------------

            for image in images:

                relative_sample = (
                    f"{class_dir.name}/"
                    f"{image.name}"
                )

                split_samples.add(
                    relative_sample
                )

            print(
                f"{class_dir.name:20}"
                f" Images: {len(images):6}"
            )

        all_split_samples[split_name] = split_samples

        print(
            f"Total images: "
            f"{total_images}"
        )

    # ========================================================
    # Duplicate Check
    # ========================================================

    print()
    print("DUPLICATE CHECK")
    print("-" * 70)

    duplicate_found = False

    for i in range(len(SPLITS)):

        for j in range(i + 1, len(SPLITS)):

            split_a = SPLITS[i]
            split_b = SPLITS[j]

            samples_a = all_split_samples.get(
                split_a,
                set()
            )

            samples_b = all_split_samples.get(
                split_b,
                set()
            )

            duplicates = (
                samples_a.intersection(
                    samples_b
                )
            )

            if duplicates:

                print(
                    f"[ERROR] "
                    f"{split_a} ↔ {split_b}: "
                    f"{len(duplicates)} "
                    f"duplicate samples"
                )

                duplicate_found = True
                dataset_success = False

            else:

                print(
                    f"[OK] "
                    f"{split_a} ↔ {split_b}: "
                    f"No duplicate samples"
                )

    # ========================================================
    # Dataset Result
    # ========================================================

    print()
    print("-" * 70)

    if dataset_success:

        print(
            "STATUS: DATASET SPLIT VALID"
        )

    else:

        print(
            "STATUS: DATASET SPLIT HAS ISSUES"
        )

    return dataset_success


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AccessBridge - Split Dataset Validation")
    print("=" * 70)

    print()
    print("Split directory:")
    print(SPLIT_DIR)

    overall_success = True

    for dataset_name, expected_classes in DATASETS.items():

        result = validate_dataset(
            dataset_name,
            expected_classes
        )

        if not result:

            overall_success = False

    print()
    print("=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    if overall_success:

        print(
            "STATUS: ALL DATASET SPLITS VALID"
        )

    else:

        print(
            "STATUS: DATASET SPLITS "
            "REQUIRE ATTENTION"
        )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()