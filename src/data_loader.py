"""Image loading, MRI preprocessing, and training-time augmentation helpers."""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator


IMAGE_SIZE = (224, 224)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TRAINING_FOLDER_NAMES = ("training", "train")


def preprocess_image(
    image_path: str, image_size: Tuple[int, int] = IMAGE_SIZE
) -> np.ndarray:
    """Read and preprocess one MRI image into an RGB float array in [0, 1].

    The image is resized, denoised with a 5x5 Gaussian blur, enhanced with
    CLAHE on its luminance channel, and normalized.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read image: {}".format(image_path))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (5, 5), sigmaX=1.0)

    lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    luminance, channel_a, channel_b = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_luminance = clahe.apply(luminance)
    enhanced_lab = cv2.merge((enhanced_luminance, channel_a, channel_b))
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    return enhanced_rgb.astype(np.float32) / 255.0


def _find_class_root(data_dir: Path) -> Path:
    """Choose the training split when present, otherwise use the supplied root."""
    for folder_name in TRAINING_FOLDER_NAMES:
        candidate = data_dir / folder_name
        if candidate.is_dir():
            return candidate
    return data_dir


def load_class_images(
    data_dir: str = "data/raw",
) -> Dict[str, np.ndarray]:
    """Load images from one-folder-per-class directories beneath ``data_dir``.

    Kaggle datasets that contain a ``Training`` or ``train`` folder are loaded
    from that folder; otherwise class folders are read directly from ``data_dir``.
    """
    root = _find_class_root(Path(data_dir))
    if not root.is_dir():
        raise FileNotFoundError(
            "Dataset directory not found: {}. See README.md for setup.".format(root)
        )

    class_images: Dict[str, np.ndarray] = {}
    class_directories = sorted(path for path in root.iterdir() if path.is_dir())
    for class_directory in class_directories:
        image_paths = sorted(
            path
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if image_paths:
            class_images[class_directory.name] = np.stack(
                [preprocess_image(str(path)) for path in image_paths]
            )

    if not class_images:
        raise ValueError(
            "No class images found under {}. Expected "
            "<dataset>/<class_name>/<image>.".format(root)
        )
    return class_images


def load_synthetic_class_images(
    synthetic_dir: str, class_names: List[str]
) -> Dict[str, np.ndarray]:
    """Load available synthetic images whose folders match known class names.

    An absent or empty synthetic directory is valid when GAN augmentation has
    not been run yet. Synthetic folders for unknown classes are ignored.
    """
    root = Path(synthetic_dir)
    if not root.is_dir():
        return {}

    synthetic_images: Dict[str, np.ndarray] = {}
    for class_name in class_names:
        class_directory = root / class_name
        if not class_directory.is_dir():
            continue
        image_paths = sorted(
            path
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if image_paths:
            synthetic_images[class_name] = np.stack(
                [preprocess_image(str(path)) for path in image_paths]
            )
    return synthetic_images


def load_dataset(
    data_dir: str = "data/raw",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load MRI images and integer labels, returning images, labels, and names."""
    class_images = load_class_images(data_dir)
    class_names = sorted(class_images)
    images = np.concatenate([class_images[name] for name in class_names], axis=0)
    labels = np.concatenate(
        [
            np.full(len(class_images[name]), index, dtype=np.int64)
            for index, name in enumerate(class_names)
        ]
    )
    return images, labels, class_names


def create_augmentation_generator() -> ImageDataGenerator:
    """Create the requested image augmentation pipeline for training batches."""
    return ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        horizontal_flip=True,
    )
