"""PCA helpers used these by:

1. PCA diagnostic: project the model's 1280-number image summaries (embeddings)
   to a few principal components to see which minerals overlap.
2. PCA head: compress the embeddings with PCA and train a small logistic
   regression classifier on top of the frozen network.
3. PCA color augmentation ("Fancy PCA"): find the main directions in which
   pixel colors vary and randomly shift training images along them.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Color PCA (experiment: pca_color)
# ---------------------------------------------------------------------------


def rgb_pca_statistics(pixels: np.ndarray) -> dict[str, list]:
    """Return the principal color directions of an (N, 3) array of RGB pixels.

    Pixels must be in the [0, 1] range, matching torchvision's ToTensor output.
    `standard_deviations` are the square roots of the covariance eigenvalues.
    This follows the widely used "Lighting" convention for [0, 1] images, where
    the random shift is eigenvectors @ (alpha * standard_deviations).
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 3:
        raise ValueError(f"Expected an (N, 3) pixel array, found {pixels.shape}")
    if len(pixels) < 3:
        raise ValueError("At least three pixels are required to estimate color covariance")
    covariance = np.cov(pixels, rowvar=False)
    # eigh is the correct solver for symmetric matrices and returns ascending
    # eigenvalues, so reverse them to put the strongest color direction first.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    eigenvectors = eigenvectors[:, order]
    # Eigenvector signs are arbitrary. Making the largest entry positive keeps
    # the saved statistics identical between runs and machines.
    for column in range(3):
        if eigenvectors[np.argmax(np.abs(eigenvectors[:, column])), column] < 0:
            eigenvectors[:, column] *= -1
    return {
        "mean_rgb": pixels.mean(axis=0).tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "standard_deviations": np.sqrt(eigenvalues).tolist(),
        # Column i is the i-th principal color direction.
        "eigenvectors": eigenvectors.tolist(),
        "explained_variance_ratio": (eigenvalues / max(eigenvalues.sum(), 1e-12)).tolist(),
        "pixels_used": int(len(pixels)),
    }


def fancy_pca_shift(statistics: dict[str, list], alphas: np.ndarray) -> np.ndarray:
    """Compute the per-channel RGB offset for one image (NumPy reference version)."""
    eigenvectors = np.asarray(statistics["eigenvectors"], dtype=np.float64)
    deviations = np.asarray(statistics["standard_deviations"], dtype=np.float64)
    return eigenvectors @ (np.asarray(alphas, dtype=np.float64) * deviations)


def non_padding_pixels(
    image: np.ndarray,
    pad_color: list[int],
    tolerance: int = 6,
) -> np.ndarray:
    """Return the (N, 3) pixels of a uint8 image that are not letterbox padding.

    The shared cache pads non-square photos with one constant gray. Including
    those pixels would make "gray" look like a dominant mineral color. JPEG
    compression changes the padding slightly, so a small tolerance is used.
    """
    pixels = np.asarray(image, dtype=np.int16).reshape(-1, 3)
    distance = np.abs(pixels - np.asarray(pad_color, dtype=np.int16)).max(axis=1)
    return pixels[distance > tolerance].astype(np.uint8)


# ---------------------------------------------------------------------------
# Embedding PCA (experiments: pca_diagnostic and pca_head)
# ---------------------------------------------------------------------------


def components_for_variance(
    explained_variance_ratio: np.ndarray,
    thresholds: tuple[float, ...] = (0.80, 0.90, 0.95, 0.99),
) -> dict[str, int]:
    """Smallest number of components that keeps each share of the variance."""
    cumulative = np.cumsum(explained_variance_ratio)
    result = {}
    for threshold in thresholds:
        reached = np.nonzero(cumulative >= threshold - 1e-12)[0]
        result[f"{threshold:.2f}"] = int(reached[0] + 1) if len(reached) else int(len(cumulative))
    return result


def fit_embedding_pca(train_features: np.ndarray, seed: int) -> Pipeline:
    """Standardize, then fit a full PCA on the training embeddings only.

    Fitting on training data alone keeps validation and test images unseen, the
    same rule the trainer follows when it selects checkpoints.
    """
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("pca", PCA(svd_solver="full", random_state=seed)),
        ]
    )
    pipeline.fit(train_features)
    return pipeline


def class_separability(
    reference_projected: np.ndarray,
    reference_labels: np.ndarray,
    query_projected: np.ndarray,
    query_labels: np.ndarray,
    class_names: list[str],
    n_neighbors: int = 10,
) -> dict[str, Any]:
    """Measure how much each mineral overlaps with the others in PCA space.

    For every query image (validation split), look at its nearest training
    images. "neighbor_purity" is the share of those neighbors with the same
    mineral. Low purity means the network's embeddings for that mineral sit
    among other minerals, which is where classification mistakes come from.
    """
    finder = NearestNeighbors(n_neighbors=n_neighbors).fit(reference_projected)
    _, indices = finder.kneighbors(query_projected)
    neighbor_labels = reference_labels[indices]
    n_classes = len(class_names)

    per_class: dict[str, Any] = {}
    for label, name in enumerate(class_names):
        rows = neighbor_labels[query_labels == label]
        if len(rows) == 0:
            continue
        counts = np.bincount(rows.ravel(), minlength=n_classes).astype(np.float64)
        shares = counts / counts.sum()
        others = [(class_names[index], float(shares[index])) for index in range(n_classes) if index != label]
        nearest_other = max(others, key=lambda item: item[1])
        per_class[name] = {
            "neighbor_purity": float(shares[label]),
            "most_overlapping_class": nearest_other[0],
            "overlap_share": nearest_other[1],
            "neighbor_share_by_class": {class_names[index]: float(shares[index]) for index in range(n_classes)},
        }

    # Distances between class centers in the same space. Small numbers mean
    # two minerals are summarized almost the same way by the network.
    centroids = np.stack(
        [reference_projected[reference_labels == label].mean(axis=0) for label in range(n_classes)]
    )
    distances = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    return {
        "n_neighbors": n_neighbors,
        "mean_neighbor_purity": float(np.mean([value["neighbor_purity"] for value in per_class.values()])),
        "per_class": per_class,
        "centroid_distance_matrix": distances.tolist(),
    }


def _head_pipeline(n_components: int | None, regularization: float, seed: int) -> Pipeline:
    steps: list[tuple[str, Any]] = [("scale", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, svd_solver="full", random_state=seed)))
    # class_weight="balanced" mirrors the trainer's inverse-frequency weighted
    # cross-entropy, so the head treats small minerals the same way.
    steps.append(
        (
            "classifier",
            LogisticRegression(
                C=regularization,
                class_weight="balanced",
                max_iter=3000,
                random_state=seed,
            ),
        )
    )
    return Pipeline(steps)


def select_pca_head(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    components_grid: list[int | None],
    regularization_grid: list[float],
    seed: int,
) -> dict[str, Any]:
    """Try every (components, C) pair and keep the best validation macro F1.

    `None` in components_grid means "no PCA". It is selected separately so the
    report can tell apart the gain from the new classifier and the gain from PCA.
    The test split is never used here.
    """
    max_components = min(train_features.shape)
    trials = []
    for n_components, regularization in product(components_grid, regularization_grid):
        if n_components is not None and n_components > max_components:
            continue
        pipeline = _head_pipeline(n_components, regularization, seed)
        pipeline.fit(train_features, train_labels)
        predictions = pipeline.predict(val_features)
        trials.append(
            {
                "n_components": n_components,
                "C": float(regularization),
                "val_macro_f1": float(f1_score(val_labels, predictions, average="macro", zero_division=0)),
            }
        )
    if not trials:
        raise ValueError("No valid head configurations were evaluated")

    def best(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        # Ties go to fewer components, then stronger regularization (smaller C),
        # because the simpler head is less likely to overfit.
        return max(
            candidates,
            key=lambda trial: (
                round(trial["val_macro_f1"], 6),
                -(trial["n_components"] or max_components + 1),
                -trial["C"],
            ),
        )

    with_pca = [trial for trial in trials if trial["n_components"] is not None]
    without_pca = [trial for trial in trials if trial["n_components"] is None]
    return {
        "trials": trials,
        "best_with_pca": best(with_pca) if with_pca else None,
        "best_without_pca": best(without_pca) if without_pca else None,
    }


def fit_head(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    n_components: int | None,
    regularization: float,
    seed: int,
) -> Pipeline:
    pipeline = _head_pipeline(n_components, regularization, seed)
    pipeline.fit(train_features, train_labels)
    return pipeline


def head_retained_variance(pipeline: Pipeline) -> float | None:
    if "pca" not in pipeline.named_steps:
        return None
    return float(np.sum(pipeline.named_steps["pca"].explained_variance_ratio_))
