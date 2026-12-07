"""DCGAN model builders for class-specific MRI image generation."""

from typing import Tuple

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Conv2DTranspose,
    Dense,
    Dropout,
    Flatten,
    Input,
    LeakyReLU,
    Reshape,
)
from tensorflow.keras.models import Sequential


def build_generator(
    latent_dim: int = 100,
    image_shape: Tuple[int, int, int] = (224, 224, 3),
) -> Model:
    """Build a DCGAN generator that maps latent vectors to images in [-1, 1]."""
    height, width, channels = image_shape
    if height != 224 or width != 224:
        raise ValueError("The generator currently supports 224x224 images only.")

    model = Sequential(name="dcgan_generator")
    model.add(Input(shape=(latent_dim,)))
    model.add(Dense(7 * 7 * 512, use_bias=False))
    model.add(BatchNormalization())
    model.add(LeakyReLU(alpha=0.2))
    model.add(Reshape((7, 7, 512)))

    for filters in (256, 128, 64, 32, channels):
        model.add(
            Conv2DTranspose(
                filters,
                kernel_size=4,
                strides=2,
                padding="same",
                use_bias=False,
            )
        )
        if filters != channels:
            model.add(BatchNormalization())
            model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2D(channels, kernel_size=3, padding="same", activation="tanh"))
    return model


def build_discriminator(
    image_shape: Tuple[int, int, int] = (224, 224, 3),
) -> Model:
    """Build a DCGAN discriminator with dropout regularization."""
    model = Sequential(name="dcgan_discriminator")
    model.add(Input(shape=image_shape))
    model.add(Conv2D(64, 4, strides=2, padding="same"))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dropout(0.3))

    for filters in (128, 256, 512, 512):
        model.add(Conv2D(filters, 4, strides=2, padding="same", use_bias=False))
        model.add(BatchNormalization())
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dropout(0.3))

    model.add(Flatten())
    model.add(Dense(1, activation="sigmoid"))
    return model
