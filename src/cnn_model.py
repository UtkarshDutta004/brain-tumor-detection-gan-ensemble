"""CNN and MobileNetV2 transfer-learning classifier."""

from typing import List, Tuple

from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
    Rescaling,
)
from tensorflow.keras.optimizers import Adam


def build_classifier(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    fine_tune_layers: int = 30,
    pretrained_weights: str = "imagenet",
) -> Model:
    """Build a custom-CNN and MobileNetV2 ensemble-style classifier.

    MobileNetV2's pretrained base is frozen except for its final
    ``fine_tune_layers`` layers. Pass ``pretrained_weights=None`` to avoid
    downloading ImageNet weights (useful for offline smoke tests).
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if fine_tune_layers < 0:
        raise ValueError("fine_tune_layers cannot be negative.")

    inputs = Input(shape=input_shape, name="mri_image")

    custom_branch = Conv2D(32, 3, padding="same", activation="relu")(inputs)
    custom_branch = MaxPooling2D()(custom_branch)
    custom_branch = Conv2D(64, 3, padding="same", activation="relu")(custom_branch)
    custom_branch = MaxPooling2D()(custom_branch)
    custom_branch = Conv2D(128, 3, padding="same", activation="relu")(custom_branch)
    custom_branch = GlobalAveragePooling2D()(custom_branch)

    mobilenet_input = Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescaling")(
        inputs
    )
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=pretrained_weights,
    )
    base_model.trainable = True
    frozen_layer_count = max(0, len(base_model.layers) - fine_tune_layers)
    for layer in base_model.layers[:frozen_layer_count]:
        layer.trainable = False
    for layer in base_model.layers:
        if layer.__class__.__name__ == "BatchNormalization":
            layer.trainable = False

    transfer_branch = base_model(mobilenet_input, training=False)
    transfer_branch = GlobalAveragePooling2D()(transfer_branch)

    combined = Concatenate()([custom_branch, transfer_branch])
    combined = Dense(256, activation="relu")(combined)
    combined = Dropout(0.4)(combined)
    outputs = Dense(num_classes, activation="softmax", name="class_probabilities")(
        combined
    )
    return Model(inputs=inputs, outputs=outputs, name="brain_tumor_classifier")


def compile_classifier(model: Model, learning_rate: float = 1e-4) -> None:
    """Compile the classifier for integer-encoded multiclass labels."""
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def create_training_callbacks() -> List[object]:
    """Create callbacks that stop overfitting and reduce a stalled learning rate."""
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
