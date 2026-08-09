"""
AccessBridge - Image Resizing Pipeline

Reads images from datasets/raw/
and saves resized images to datasets/processed/.
"""

from pathlib import Path
import cv2


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

IMAGE_SIZE = (128, 128)

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# Image Processing
# ============================================================

def resize_image(image_path: Path, output_path: Path) -> bool:
    """
    Read an image, resize it to IMAGE_SIZE,
    and save it to the output path.

    Returns:
        True if successful, otherwise False.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"[WARNING] Could not read: {image_path}")
        return False

    resized = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        resized
    )

    if not success:
        print(f"[WARNING] Could not save: {output_path}")
        return False

    return True


# ============================================================
# Dataset Processing
# ============================================================

def process_dataset():
    """
    Process all supported images inside datasets/raw/.
    The original directory structure is preserved.
    """

    if not RAW_DIR.exists():
        print(f"[ERROR] Raw dataset directory not found:")
        print(RAW_DIR)
        return

    total = 0
    processed = 0
    failed = 0

    print("=" * 60)
    print("AccessBridge - Image Preprocessing")
    print("=" * 60)

    print(f"Input : {RAW_DIR}")
    print(f"Output: {PROCESSED_DIR}")
    print(f"Size  : {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}")
    print()

    for image_path in RAW_DIR.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        total += 1

        relative_path = image_path.relative_to(RAW_DIR)
        output_path = PROCESSED_DIR / relative_path

        if resize_image(image_path, output_path):
            processed += 1
        else:
            failed += 1

    print()
    print("=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    print(f"Total images : {total}")
    print(f"Processed    : {processed}")
    print(f"Failed       : {failed}")

    if failed == 0:
        print("\nStatus: ALL IMAGES PROCESSED SUCCESSFULLY")
    else:
        print("\nStatus: SOME IMAGES FAILED")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    process_dataset()