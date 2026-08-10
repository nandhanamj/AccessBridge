"""
AccessBridge - ASL Character Recognition Training

Trains a 36-class ASL character recognition model
using MobileNetV2 transfer learning.

Classes:
    0-9
    A-Z

Dataset:
    datasets/split/asl_characters/

Output:
    models/asl_characters/
    outputs/asl_characters/
"""

from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "datasets" / "split" / "asl_characters"

MODEL_DIR = PROJECT_ROOT / "models" / "asl_characters"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "asl_characters"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16

EPOCHS = 20

SEED = 42

NUM_CLASSES = 36


# ============================================================
# Reproducibility
# ============================================================

tf.random.set_seed(SEED)


# ============================================================
# Directory Setup
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Dataset Loading
# ============================================================

def load_dataset(directory, shuffle):
    """
    Load images from a directory using class subdirectories.
    """

    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED
    )


# ============================================================
# Main Training Function
# ============================================================

def main():

    print("=" * 70)
    print("AccessBridge - ASL Character Recognition Training")
    print("=" * 70)

    print(f"\nDataset:")
    print(DATASET_DIR)

    print(f"\nImage size : {IMAGE_SIZE}")
    print(f"Batch size : {BATCH_SIZE}")
    print(f"Epochs     : {EPOCHS}")
    print(f"Classes    : {NUM_CLASSES}")
    print(f"Seed       : {SEED}")

    # --------------------------------------------------------
    # Verify dataset directories
    # --------------------------------------------------------

    for directory in [TRAIN_DIR, VAL_DIR, TEST_DIR]:

        if not directory.exists():

            print(
                f"\n[ERROR] Dataset directory not found:"
            )

            print(directory)

            return

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print("\nLoading training dataset...")

    train_dataset = load_dataset(
        TRAIN_DIR,
        shuffle=True
    )

    print("\nLoading validation dataset...")

    validation_dataset = load_dataset(
        VAL_DIR,
        shuffle=False
    )

    print("\nLoading test dataset...")

    test_dataset = load_dataset(
        TEST_DIR,
        shuffle=False
    )

    # --------------------------------------------------------
    # Get class names
    # --------------------------------------------------------

    class_names = train_dataset.class_names

    print("\nClasses detected:")

    for index, class_name in enumerate(class_names):

        print(
            f"{index:2} -> {class_name}"
        )

    if len(class_names) != NUM_CLASSES:

        print(
            f"\n[ERROR] Expected {NUM_CLASSES} classes "
            f"but found {len(class_names)}."
        )

        return

    # Save class names for inference later

    class_names_path = (
        MODEL_DIR / "class_names.json"
    )

    with open(
        class_names_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            class_names,
            file,
            indent=4
        )

    print(
        f"\nClass names saved to:"
    )

    print(class_names_path)

    # --------------------------------------------------------
    # Dataset performance
    # --------------------------------------------------------

    AUTOTUNE = tf.data.AUTOTUNE

    train_dataset = train_dataset.prefetch(
        AUTOTUNE
    )

    validation_dataset = validation_dataset.prefetch(
        AUTOTUNE
    )

    test_dataset = test_dataset.prefetch(
        AUTOTUNE
    )

    # --------------------------------------------------------
    # Data augmentation
    # --------------------------------------------------------

    data_augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.08),

            layers.RandomZoom(
                height_factor=0.1,
                width_factor=0.1
            ),

            layers.RandomTranslation(
                height_factor=0.1,
                width_factor=0.1
            ),
        ],
        name="data_augmentation"
    )

    # --------------------------------------------------------
    # MobileNetV2 Base Model
    # --------------------------------------------------------

    print("\nLoading MobileNetV2...")

    base_model = keras.applications.MobileNetV2(
        input_shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        ),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers

    base_model.trainable = False

    # --------------------------------------------------------
    # Build Model
    # --------------------------------------------------------

    inputs = keras.Input(
        shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        )
    )

    x = data_augmentation(inputs)

    # MobileNetV2 preprocessing

    x = keras.applications.mobilenet_v2.preprocess_input(
        x
    )

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = keras.Model(
        inputs,
        outputs,
        name="asl_character_mobilenetv2"
    )

    # --------------------------------------------------------
    # Model Summary
    # --------------------------------------------------------

    print("\nModel architecture:")

    model.summary()

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    best_model_path = (
        MODEL_DIR / "asl_character_best.keras"
    )

    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=best_model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr
        ]
    )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    final_model_path = (
        MODEL_DIR / "asl_character_final.keras"
    )

    model.save(final_model_path)

    print(
        f"\nFinal model saved to:"
    )

    print(final_model_path)

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_path = (
        OUTPUT_DIR / "training_history.json"
    )

    history_data = {
        key: [
            float(value)
            for value in values
        ]
        for key, values in history.history.items()
    }

    with open(
        history_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history_data,
            file,
            indent=4
        )

    print(
        f"Training history saved to:"
    )

    print(history_path)

    # --------------------------------------------------------
    # Evaluate on Test Dataset
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TEST SET EVALUATION")
    print("=" * 70)

    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        verbose=1
    )

    print(
        f"\nTest Loss     : {test_loss:.4f}"
    )

    print(
        f"Test Accuracy : {test_accuracy:.4f}"
    )

    print(
        f"Test Accuracy : {test_accuracy * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("ASL CHARACTER TRAINING COMPLETE")
    print("=" * 70)

    print("\nGenerated files:")

    print(
        f"Best model    : {best_model_path}"
    )

    print(
        f"Final model   : {final_model_path}"
    )

    print(
        f"Class mapping : {class_names_path}"
    )

    print(
        f"History       : {history_path}"
    )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()