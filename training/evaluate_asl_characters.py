"""
AccessBridge - ASL Character Model Evaluation

Evaluates the trained ASL character recognition model
using the held-out test dataset.
"""

from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "split"
    / "asl_characters"
    / "test"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "asl_characters"
    / "asl_character_final.keras"
)

CLASS_NAMES_PATH = (
    PROJECT_ROOT
    / "models"
    / "asl_characters"
    / "class_names.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "asl_characters"
    / "evaluation"
)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
SEED = 42


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AccessBridge - ASL Character Model Evaluation")
    print("=" * 70)

    print(f"\nTest dataset:")
    print(TEST_DIR)

    print(f"\nModel:")
    print(MODEL_PATH)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not TEST_DIR.exists():
        print("\n[ERROR] Test dataset not found.")
        return

    if not MODEL_PATH.exists():
        print("\n[ERROR] Model file not found.")
        return

    if not CLASS_NAMES_PATH.exists():
        print("\n[ERROR] Class names file not found.")
        return

    # --------------------------------------------------------
    # Load class names
    # --------------------------------------------------------

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    print(f"\nClasses: {len(class_names)}")

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading trained model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    y_true = []
    y_pred = []

    for images, labels in test_dataset:

        predictions = model.predict(
            images,
            verbose=0
        )

        predicted_classes = np.argmax(
            predictions,
            axis=1
        )

        y_true.extend(labels.numpy())
        y_pred.extend(predicted_classes)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print(f"\nTest Accuracy: {accuracy:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(report)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    print("\n" + "=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    print(cm)

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = OUTPUT_DIR / "classification_report.txt"
    matrix_path = OUTPUT_DIR / "confusion_matrix.csv"
    metrics_path = OUTPUT_DIR / "evaluation_metrics.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    np.savetxt(
        matrix_path,
        cm,
        delimiter=",",
        fmt="%d"
    )

    metrics = {
        "test_accuracy": float(accuracy),
        "test_samples": int(len(y_true)),
        "number_of_classes": int(len(class_names)),
    }

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    print("\nGenerated files:")

    print(f"Classification report:")
    print(report_path)

    print(f"\nConfusion matrix:")
    print(matrix_path)

    print(f"\nEvaluation metrics:")
    print(metrics_path)


if __name__ == "__main__":
    main()