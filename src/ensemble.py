"""Prediction combination helpers for two multiclass models."""

from typing import Tuple

import numpy as np
from tensorflow.keras import Model


def majority_vote(
    predictions_a: np.ndarray, predictions_b: np.ndarray
) -> np.ndarray:
    """Combine two class-probability arrays, resolving ties by confidence.

    With two voters a disagreement is a tie, so the prediction with the larger
    maximum class probability wins. Exact confidence ties prefer model A.
    """
    if predictions_a.shape != predictions_b.shape:
        raise ValueError("Both models must return arrays with matching shapes.")
    if predictions_a.ndim != 2 or predictions_a.shape[1] < 2:
        raise ValueError("Predictions must have shape (samples, classes>=2).")

    classes_a = np.argmax(predictions_a, axis=1)
    classes_b = np.argmax(predictions_b, axis=1)
    confidence_a = np.max(predictions_a, axis=1)
    confidence_b = np.max(predictions_b, axis=1)
    use_a = (classes_a == classes_b) | (confidence_a >= confidence_b)
    return np.where(use_a, classes_a, classes_b)


def predict_with_ensemble(
    model_a: Model, model_b: Model, images: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each model's probabilities and the combined predicted labels."""
    probabilities_a = model_a.predict(images, verbose=0)
    probabilities_b = model_b.predict(images, verbose=0)
    combined_labels = majority_vote(probabilities_a, probabilities_b)
    return probabilities_a, probabilities_b, combined_labels
