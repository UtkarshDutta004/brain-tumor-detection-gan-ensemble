"""Train the CNN + MobileNetV2 classifier and save its best weights."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint

from src.cnn_model import (
    build_classifier,
    compile_classifier,
    create_training_callbacks,
)
from src.data_loader import (
    create_augmentation_generator,
    load_class_images,
    load_synthetic_class_images,
)


def train(
    data_dir: str = "data/raw",
    model_dir: str = "models",
    epochs: int = 30,
    batch_size: int = 32,
    validation_size: float = 0.2,
) -> Path:
    """Train the model, returning the path to its best checkpoint."""
    class_images = load_class_images(data_dir)
    class_names = sorted(class_images)
    images = np.concatenate([class_images[name] for name in class_names], axis=0)
    labels = np.concatenate(
        [
            np.full(len(class_images[name]), index, dtype=np.int64)
            for index, name in enumerate(class_names)
        ]
    )
    class_counts = {
        name: int((labels == index).sum()) for index, name in enumerate(class_names)
    }
    if min(class_counts.values()) < 2:
        raise ValueError(
            "Every class needs at least two images for a stratified train/validation split."
        )

    train_images, validation_images, train_labels, validation_labels = train_test_split(
        images,
        labels,
        test_size=validation_size,
        random_state=42,
        stratify=labels,
    )

    synthetic_images = load_synthetic_class_images("data/synthetic", class_names)
    if synthetic_images:
        synthetic_train_images = []
        synthetic_train_labels = []
        for class_index, class_name in enumerate(class_names):
            class_synthetic_images = synthetic_images.get(class_name)
            if class_synthetic_images is not None:
                synthetic_train_images.extend(class_synthetic_images)
                synthetic_train_labels.extend(
                    [class_index] * len(class_synthetic_images)
                )
        if synthetic_train_images:
            train_images = np.concatenate(
                (train_images, np.asarray(synthetic_train_images, dtype=np.float32))
            )
            train_labels = np.concatenate(
                (train_labels, np.asarray(synthetic_train_labels, dtype=np.int64))
            )
            print(
                "Added {} synthetic training images; validation uses real images only.".format(
                    len(synthetic_train_images)
                )
            )

    output_directory = Path(model_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_directory / "best_cnn.weights.h5"

    model = build_classifier(num_classes=len(class_names))
    compile_classifier(model)
    checkpoint = ModelCheckpoint(
        str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )
    augmenter = create_augmentation_generator()
    model.fit(
        augmenter.flow(train_images, train_labels, batch_size=batch_size),
        steps_per_epoch=max(1, len(train_images) // batch_size),
        validation_data=(validation_images, validation_labels),
        epochs=epochs,
        callbacks=create_training_callbacks() + [checkpoint],
    )
    print("Class order (label index): {}".format(class_names))
    print("Best model weights saved to {}".format(checkpoint_path))
    return checkpoint_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse command-line options and start classifier training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-size", type=float, default=0.2)
    args = parser.parse_args(argv)
    train(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_size=args.validation_size,
    )


if __name__ == "__main__":
    main()
