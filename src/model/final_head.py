"""The final model's classifier head and confidence logic, in plain NumPy.

After training, the network's last layer is replaced by
standardize -> PCA -> class-balanced logistic regression (see model.pca).
The fitted head is stored as a few arrays instead of a pickled scikit-learn
object, so loading the model needs neither pickle nor a matching scikit-learn
version. This module has no torch dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline


def export_head(pipeline: Pipeline) -> dict[str, np.ndarray]:
    """Copy the numbers of a fitted standardize -> [PCA] -> logistic regression pipeline."""
    steps = pipeline.named_steps
    scaler, classifier = steps["scale"], steps["classifier"]
    arrays = {
        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64),
        "coef": np.asarray(classifier.coef_, dtype=np.float64),
        "intercept": np.asarray(classifier.intercept_, dtype=np.float64),
        "classes": np.asarray(classifier.classes_, dtype=np.int64),
    }
    if "pca" in steps:
        pca = steps["pca"]
        if getattr(pca, "whiten", False):
            raise ValueError("Whitened PCA is not supported by the exported head")
        arrays["pca_mean"] = np.asarray(pca.mean_, dtype=np.float64)
        arrays["pca_components"] = np.asarray(pca.components_, dtype=np.float64)
    n_classes = len(arrays["classes"])
    if not np.array_equal(arrays["classes"], np.arange(n_classes)):
        raise ValueError(f"Head classes must be 0..N-1, found {arrays['classes'].tolist()}")
    if arrays["coef"].shape[0] != n_classes:
        raise ValueError("Expected one row of coefficients per class (multinomial logistic regression)")
    return arrays


def head_logits(arrays: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    values = (np.asarray(features, dtype=np.float64) - arrays["scaler_mean"]) / arrays["scaler_scale"]
    if "pca_components" in arrays:
        values = (values - arrays["pca_mean"]) @ arrays["pca_components"].T
    return values @ arrays["coef"].T + arrays["intercept"]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


def head_probabilities(arrays: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    """Class probabilities for a batch of embeddings (same as the pipeline's predict_proba)."""
    return softmax(head_logits(arrays, features))


# ---------------------------------------------------------------------------
# Low-confidence threshold
# ---------------------------------------------------------------------------


def select_confidence_threshold(
    confidence: np.ndarray,
    correct: np.ndarray,
    target_accuracy: float,
) -> dict[str, Any]:
    """Lowest threshold at which the predictions that are NOT flagged reach the target accuracy.

    A prediction is flagged as low confidence when its top confidence is below
    the threshold. Choosing the lowest threshold that meets the target flags as
    few predictions as possible. Use validation data only.

    - If every prediction already meets the target, the threshold is the lowest
      validation confidence, so no validation image is flagged.
    - If not even the most confident predictions reach the target, the threshold
      is set just above the highest confidence, so everything is flagged, and
      `target_reached` is False.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if confidence.shape != correct.shape or confidence.ndim != 1 or len(confidence) == 0:
        raise ValueError("confidence and correct must be non-empty 1-D arrays of the same length")
    if not 0.0 < target_accuracy <= 1.0:
        raise ValueError("target_accuracy must be in (0, 1]")

    order = np.argsort(-confidence, kind="stable")
    sorted_confidence = confidence[order]
    sorted_correct = correct[order]
    accepted = np.arange(1, len(confidence) + 1)
    accuracy_if_accepted = np.cumsum(sorted_correct) / accepted
    # Accepting the k most confident predictions is only possible with one
    # threshold if the k-th and (k+1)-th confidences differ (ties move together).
    block_end = np.append(sorted_confidence[1:] < sorted_confidence[:-1], True)
    meets = block_end & (accuracy_if_accepted >= target_accuracy - 1e-12)

    n = len(confidence)
    if np.any(meets):
        k = int(np.nonzero(meets)[0][-1] + 1)          # most predictions kept
        threshold = float(sorted_confidence[k - 1])
        target_reached = True
    else:
        k = 0
        threshold = float(np.nextafter(sorted_confidence[0], np.inf))
        target_reached = False
    report = confidence_report(confidence, correct, threshold)
    return {
        "threshold": threshold,
        "target_accuracy": float(target_accuracy),
        "target_reached": target_reached,
        "rule": "lowest threshold where validation predictions with confidence >= threshold "
        "reach the target accuracy",
        **{f"val_{key}": value for key, value in report.items()},
        "val_accepted_expected": k,
        "val_count": n,
    }


def confidence_report(confidence: np.ndarray, correct: np.ndarray, threshold: float) -> dict[str, Any]:
    """How many predictions a threshold flags, and how accurate each side is."""
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    accepted = confidence >= threshold
    flagged = ~accepted
    return {
        "coverage": float(np.mean(accepted)),
        "flagged_share": float(np.mean(flagged)),
        "flagged_count": int(flagged.sum()),
        "accuracy_not_flagged": float(np.mean(correct[accepted])) if accepted.any() else None,
        "accuracy_flagged": float(np.mean(correct[flagged])) if flagged.any() else None,
    }


# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------


def top_k_predictions(
    probabilities: np.ndarray,
    class_names: list[str],
    group_of: dict[str, str],
    threshold: float,
    k: int = 3,
) -> dict[str, Any]:
    """Format one image's probabilities as the inference output.

    {
      "predictions": [{"mineral": "quartz", "confidence": 0.71, "group": "high"}, ...],  # k entries, most likely first
      "low_confidence": False,   # True when the top confidence is below the threshold
      "threshold": 0.43
    }
    """
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    if len(probabilities) != len(class_names):
        raise ValueError(f"Expected {len(class_names)} probabilities, found {len(probabilities)}")
    k = min(int(k), len(class_names))
    order = np.argsort(-probabilities, kind="stable")[:k]
    predictions = [
        {
            "mineral": class_names[index],
            "confidence": float(probabilities[index]),
            "group": group_of[class_names[index]],
        }
        for index in order
    ]
    return {
        "predictions": predictions,
        "low_confidence": bool(predictions[0]["confidence"] < threshold),
        "threshold": float(threshold),
    }
