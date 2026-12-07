"""Evaluate a classifier and save its confusion-matrix figure."""

from pathlib import Path
from typing import Dict, List, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tensorflow.keras import Model


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    output_path: str = "reports/figures/confusion_matrix.png",
) -> Dict[str, Union[float, np.ndarray]]:
    """Calculate accuracy, macro F1, and confusion matrix; save a plot."""
    true_labels = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true
    predicted_labels = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else y_pred
    class_indices = np.arange(len(class_names))

    accuracy = float(accuracy_score(true_labels, predicted_labels))
    macro_f1 = float(
        f1_score(
            true_labels,
            predicted_labels,
            labels=class_indices,
            average="macro",
            zero_division=0,
        )
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=class_indices)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=class_indices,
        yticks=class_indices,
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)

    print("Accuracy: {:.4f}".format(accuracy))
    print("Macro F1-score: {:.4f}".format(macro_f1))
    print("Confusion matrix:\n{}".format(matrix))
    print("Confusion matrix plot saved to {}".format(destination))
    return {"accuracy": accuracy, "f1_score": macro_f1, "confusion_matrix": matrix}


def evaluate_model(
    model: Model,
    images: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_path: str = "reports/figures/confusion_matrix.png",
) -> Dict[str, Union[float, np.ndarray]]:
    """Run model inference and evaluate its output against integer or one-hot labels."""
    probabilities = model.predict(images, verbose=0)
    return evaluate_predictions(labels, probabilities, class_names, output_path)
