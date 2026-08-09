"""
AccessBridge - Dataset Splitter

Splits processed datasets into:
70% Training
15% Validation
15% Testing

ASL Characters:
    Image-level splitting.

ISL Characters:
    Image-level splitting.

AWSL / ASL Words:
    Group-aware splitting based on source-video information
    where possible.

AWSL filenames may follow two patterns:

1. Source-video based:
   example:
   3Kjuweur83_Trim_mp4-13_jpg....
   3Kjuweur83_Trim_mp4-14_jpg....

   These are grouped by:
   3Kjuweur83_Trim_mp4

2. Generic frame-based:
   example:
   frame_00040.jpg
   frame_00041.jpg
   ...
   frame_00135.jpg

   Consecutive frame sequences are treated as groups.

If an AWSL class does not contain enough independent groups
for a meaningful group-aware split, image-level splitting is
used as a fallback.
"""

from pathlib import Path
import random
import shutil
import re


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
SPLIT_DIR = PROJECT_ROOT / "datasets" / "split"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

# Minimum number of groups required for group-aware splitting.
# With fewer groups, image-level splitting is used.
MIN_GROUPS_FOR_GROUP_SPLIT = 4

# Maximum allowed frame-number gap for considering frames
# part of the same generic frame sequence.
FRAME_SEQUENCE_MAX_GAP = 1


# ============================================================
# Utility Functions
# ============================================================

def get_images(directory):
    """Return all supported image files inside a directory."""

    return sorted(
        [
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def split_items(items):
    """
    Split a list into train, validation and test sets.

    Split:
        70% train
        15% validation
        15% test
    """

    items = list(items)

    random.shuffle(items)

    total = len(items)

    train_end = int(total * TRAIN_RATIO)

    val_end = train_end + int(total * VAL_RATIO)

    train_items = items[:train_end]
    val_items = items[train_end:val_end]
    test_items = items[val_end:]

    return train_items, val_items, test_items


def copy_files(files, output_dir):
    """Copy files to the specified output directory."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for file_path in files:
        shutil.copy2(
            file_path,
            output_dir / file_path.name
        )


def clear_split_directory():
    """Remove the previous split dataset."""

    if SPLIT_DIR.exists():

        print()
        print("Removing previous split directory...")

        shutil.rmtree(SPLIT_DIR)

        print("Previous split removed.")


# ============================================================
# Standard Image Dataset Split
# ============================================================

def split_image_dataset(dataset_name):
    """
    Split ASL Characters or ISL Characters
    using image-level splitting.
    """

    dataset_dir = PROCESSED_DIR / dataset_name

    if not dataset_dir.exists():

        print(
            f"[ERROR] Dataset not found: {dataset_dir}"
        )

        return

    print()
    print("=" * 60)
    print(f"Processing dataset: {dataset_name.upper()}")
    print("Using image-level splitting")
    print("=" * 60)

    total_count = 0

    class_directories = [
        directory
        for directory in dataset_dir.iterdir()
        if directory.is_dir()
    ]

    for class_dir in sorted(class_directories):

        images = get_images(class_dir)

        if not images:
            continue

        train, val, test = split_items(images)

        copy_files(
            train,
            SPLIT_DIR
            / dataset_name
            / "train"
            / class_dir.name
        )

        copy_files(
            val,
            SPLIT_DIR
            / dataset_name
            / "validation"
            / class_dir.name
        )

        copy_files(
            test,
            SPLIT_DIR
            / dataset_name
            / "test"
            / class_dir.name
        )

        total_count += len(images)

        print(
            f"{class_dir.name:20}"
            f"Total: {len(images):5}"
            f" | Train: {len(train):5}"
            f" | Val: {len(val):5}"
            f" | Test: {len(test):5}"
        )

    print()
    print(f"Total images processed: {total_count}")


# ============================================================
# AWSL Source Video Group Detection
# ============================================================

def get_source_video_group(filename):
    """
    Extract source-video group from AWSL filenames.

    Example:

        3Kjuweur83_Trim_mp4-13_jpg....
        3Kjuweur83_Trim_mp4-14_jpg....

    Both become:

        3Kjuweur83_Trim_mp4
    """

    stem = Path(filename).stem

    match = re.match(
        r"(.+?_mp4)-\d+",
        stem,
        re.IGNORECASE
    )

    if match:
        return match.group(1)

    return None


# ============================================================
# Generic Frame Detection
# ============================================================

def get_frame_number(filename):
    """
    Extract frame number from filenames such as:

        frame_00040.jpg
        frame_00135.jpg
        frame_00200.jpg
    """

    stem = Path(filename).stem

    match = re.match(
        r"frame_(\d+)$",
        stem,
        re.IGNORECASE
    )

    if match:
        return int(match.group(1))

    return None


def create_frame_groups(images):
    """
    Group generic frame files into contiguous frame sequences.

    Example:

        frame_00040
        frame_00041
        ...
        frame_00135

    becomes one group.

    A large gap such as:

        frame_00135
        frame_00200

    starts a new group.
    """

    frame_items = []

    for image in images:

        frame_number = get_frame_number(
            image.name
        )

        if frame_number is not None:

            frame_items.append(
                (frame_number, image)
            )

    if not frame_items:
        return {}

    frame_items.sort(
        key=lambda item: item[0]
    )

    groups = {}

    group_index = 1

    current_group = []

    previous_frame = None

    for frame_number, image in frame_items:

        if previous_frame is None:

            current_group = [image]

        elif (
            frame_number - previous_frame
            <= FRAME_SEQUENCE_MAX_GAP
        ):

            current_group.append(image)

        else:

            group_name = (
                f"frame_sequence_{group_index}"
            )

            groups[group_name] = current_group

            group_index += 1

            current_group = [image]

        previous_frame = frame_number

    if current_group:

        group_name = (
            f"frame_sequence_{group_index}"
        )

        groups[group_name] = current_group

    return groups


# ============================================================
# AWSL Group Creation
# ============================================================

def build_awsl_groups(images):
    """
    Build AWSL groups.

    Priority:

    1. Source-video filenames
    2. Generic frame sequences
    3. Individual files as fallback
    """

    groups = {}

    source_video_images = []

    generic_frame_images = []

    other_images = []

    for image in images:

        source_group = get_source_video_group(
            image.name
        )

        if source_group is not None:

            source_video_images.append(
                (source_group, image)
            )

            continue

        frame_number = get_frame_number(
            image.name
        )

        if frame_number is not None:

            generic_frame_images.append(
                image
            )

            continue

        other_images.append(image)

    # --------------------------------------------------------
    # Source-video groups
    # --------------------------------------------------------

    for group_name, image in source_video_images:

        groups.setdefault(
            group_name,
            []
        ).append(image)

    # --------------------------------------------------------
    # Generic frame sequences
    # --------------------------------------------------------

    frame_groups = create_frame_groups(
        generic_frame_images
    )

    for group_name, group_images in frame_groups.items():

        groups[group_name] = group_images

    # --------------------------------------------------------
    # Unknown filename fallback
    # --------------------------------------------------------

    for image in other_images:

        groups[
            f"individual_{image.name}"
        ] = [image]

    return groups


# ============================================================
# AWSL Group-Aware Split
# ============================================================

def split_awsl_dataset():
    """
    Split AWSL / ASL Words.

    Uses group-aware splitting when enough independent
    groups are available.

    Otherwise falls back to image-level splitting.
    """

    dataset_name = "asl_words"

    dataset_dir = PROCESSED_DIR / dataset_name

    if not dataset_dir.exists():

        print(
            f"[ERROR] Dataset not found: {dataset_dir}"
        )

        return

    print()
    print("=" * 60)
    print("Processing dataset: AWSL / ASL WORDS")
    print("=" * 60)

    total_count = 0

    class_directories = [
        directory
        for directory in dataset_dir.iterdir()
        if directory.is_dir()
    ]

    for class_dir in sorted(class_directories):

        images = get_images(class_dir)

        if not images:
            continue

        groups = build_awsl_groups(
            images
        )

        total_groups = len(groups)

        # ====================================================
        # Case 1: Enough groups
        # ====================================================

        if total_groups >= MIN_GROUPS_FOR_GROUP_SPLIT:

            group_names = list(
                groups.keys()
            )

            random.shuffle(group_names)

            train_group_end = max(
                1,
                int(
                    total_groups
                    * TRAIN_RATIO
                )
            )

            val_group_end = max(
                train_group_end + 1,
                train_group_end
                + int(
                    total_groups
                    * VAL_RATIO
                )
            )

            # Make sure test receives at least one group
            if val_group_end >= total_groups:

                val_group_end = (
                    total_groups - 1
                )

            train_groups = group_names[
                :train_group_end
            ]

            val_groups = group_names[
                train_group_end:val_group_end
            ]

            test_groups = group_names[
                val_group_end:
            ]

            train = [
                image
                for group in train_groups
                for image in groups[group]
            ]

            val = [
                image
                for group in val_groups
                for image in groups[group]
            ]

            test = [
                image
                for group in test_groups
                for image in groups[group]
            ]

            split_method = "GROUP"

        # ====================================================
        # Case 2: Too few groups
        # ====================================================

        else:

            train, val, test = split_items(
                images
            )

            split_method = (
                "IMAGE FALLBACK"
            )

        # ====================================================
        # Copy files
        # ====================================================

        copy_files(
            train,
            SPLIT_DIR
            / dataset_name
            / "train"
            / class_dir.name
        )

        copy_files(
            val,
            SPLIT_DIR
            / dataset_name
            / "validation"
            / class_dir.name
        )

        copy_files(
            test,
            SPLIT_DIR
            / dataset_name
            / "test"
            / class_dir.name
        )

        total_count += len(images)

        print(
            f"{class_dir.name:20}"
            f"Total: {len(images):5}"
            f" | Train: {len(train):5}"
            f" | Val: {len(val):5}"
            f" | Test: {len(test):5}"
            f" | Groups: {total_groups:4}"
            f" | Method: {split_method}"
        )

    print()
    print(
        f"Total images processed: {total_count}"
    )


# ============================================================
# Main
# ============================================================

def main():

    random.seed(SEED)

    print("=" * 60)
    print("AccessBridge - Dataset Splitting")
    print("=" * 60)

    print()
    print(f"Input : {PROCESSED_DIR}")
    print(f"Output: {SPLIT_DIR}")

    print()
    print("Split:")
    print("  Train      : 70%")
    print("  Validation : 15%")
    print("  Test       : 15%")

    print()
    print(f"Random seed : {SEED}")

    # --------------------------------------------------------
    # Remove previous split
    # --------------------------------------------------------

    clear_split_directory()

    # --------------------------------------------------------
    # ASL Characters
    # --------------------------------------------------------

    split_image_dataset(
        "asl_characters"
    )

    # --------------------------------------------------------
    # ASL Words / AWSL
    # --------------------------------------------------------

    split_awsl_dataset()

    # --------------------------------------------------------
    # ISL Characters
    # --------------------------------------------------------

    split_image_dataset(
        "isl_characters"
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("DATASET SPLITTING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()