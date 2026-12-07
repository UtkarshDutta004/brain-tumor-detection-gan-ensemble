"""Train class-specific DCGANs for minority classes and save synthetic images."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam

from src.data_loader import load_class_images
from src.gan_model import build_discriminator, build_generator


def train_class_gan(
    images: np.ndarray,
    class_name: str,
    output_dir: str = "data/synthetic",
    epochs: int = 100,
    batch_size: int = 32,
    samples_to_generate: int = 100,
    latent_dim: int = 100,
) -> Path:
    """Train one GAN on a minority class and save generated PNG samples."""
    if len(images) == 0:
        raise ValueError("Cannot train a GAN without class images.")
    if epochs < 1 or batch_size < 1 or samples_to_generate < 1:
        raise ValueError("epochs, batch_size, and samples_to_generate must be positive.")

    generator = build_generator(latent_dim=latent_dim)
    discriminator = build_discriminator()
    discriminator.compile(
        loss="binary_crossentropy",
        optimizer=Adam(learning_rate=2e-4, beta_1=0.5),
        metrics=["accuracy"],
    )

    discriminator.trainable = False
    noise_input = generator.input
    generated_image = generator(noise_input)
    validity = discriminator(generated_image)
    combined = Model(noise_input, validity, name="dcgan")
    combined.compile(
        loss="binary_crossentropy",
        optimizer=Adam(learning_rate=2e-4, beta_1=0.5),
    )

    training_images = images * 2.0 - 1.0
    training_images = training_images.astype(np.float32)
    steps_per_epoch = max(1, len(training_images) // batch_size)
    for epoch in range(epochs):
        for _ in range(steps_per_epoch):
            batch_indices = np.random.randint(0, len(training_images), batch_size)
            real_images = training_images[batch_indices]
            noise = np.random.normal(0, 1, (batch_size, latent_dim)).astype(np.float32)
            fake_images = generator.predict(noise, verbose=0)

            discriminator.train_on_batch(
                real_images, np.ones((batch_size, 1), dtype=np.float32)
            )
            discriminator.train_on_batch(
                fake_images, np.zeros((batch_size, 1), dtype=np.float32)
            )
            noise = np.random.normal(0, 1, (batch_size, latent_dim)).astype(np.float32)
            combined.train_on_batch(noise, np.ones((batch_size, 1), dtype=np.float32))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                "Class {}: completed epoch {}/{}".format(class_name, epoch + 1, epochs)
            )

    class_output_dir = Path(output_dir) / class_name
    class_output_dir.mkdir(parents=True, exist_ok=True)
    remaining = samples_to_generate
    sample_index = 0
    while remaining:
        current_batch = min(batch_size, remaining)
        noise = np.random.normal(0, 1, (current_batch, latent_dim)).astype(np.float32)
        generated_images = generator.predict(noise, verbose=0)
        for generated in generated_images:
            rgb_image = np.clip((generated + 1.0) * 127.5, 0, 255).astype(np.uint8)
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            image_path = class_output_dir / "synthetic_{:05d}.png".format(sample_index)
            if not cv2.imwrite(str(image_path), bgr_image):
                raise OSError("Could not save generated image: {}".format(image_path))
            sample_index += 1
        remaining -= current_batch

    return class_output_dir


def train_minority_class_gans(
    data_dir: str = "data/raw",
    output_dir: str = "data/synthetic",
    epochs: int = 100,
    batch_size: int = 32,
    samples_to_generate: int = 100,
) -> None:
    """Train GANs only for classes whose image count is below the largest class."""
    class_images = load_class_images(data_dir)
    largest_class_count = max(len(images) for images in class_images.values())
    minority_classes = {
        name: images
        for name, images in class_images.items()
        if len(images) < largest_class_count
    }

    if not minority_classes:
        print("No minority classes found; no synthetic images were generated.")
        return

    for class_name, images in minority_classes.items():
        print(
            "Training minority class {!r}: {} images (largest class: {}).".format(
                class_name, len(images), largest_class_count
            )
        )
        train_class_gan(
            images=images,
            class_name=class_name,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            samples_to_generate=samples_to_generate,
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse command-line options and start minority-class GAN training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-to-generate", type=int, default=100)
    args = parser.parse_args(argv)
    train_minority_class_gans(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_to_generate=args.samples_to_generate,
    )


if __name__ == "__main__":
    main()
