"""Save, load, and run the final 15-class mineral model.

A saved model is one folder with three files:

    network.pt   EfficientNet-B0 weights (state_dict) of the best validation epoch
    head.npz     the PCA + logistic regression head as plain arrays (model.final_head)
    model.json   class list, priority groups, preprocessing, color statistics,
                 confidence threshold, selection details, results and SHA-256 of
                 the two files above

Usage:

    from model.final_model import load_final_model
    classifier = load_final_model("/content/drive/MyDrive/CSE_Capstone_Data/final_model/efficientnet_b0_15class")
    result = classifier.predict("photo.jpg")      # path, bytes, file object or PIL image
    # {"predictions": [{"mineral": "quartz", "confidence": 0.71, "group": "high"}, ...3 entries],
    #  "low_confidence": False, "threshold": 0.43, "background_removed": True}

If model.json lists background removal (preprocessing.background_removal), the
same rembg model runs on every photo first; rembg must then be installed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torchvision import transforms

from .background import BackgroundRemover, BackgroundSettings
from .data import sha256_file
from .features import split_backbone
from .final_head import head_probabilities, top_k_predictions
from .models import build_model
from .preprocess import ImageSource, open_image, prepare_image


FORMAT_VERSION = 1
NETWORK_FILE = "network.pt"
HEAD_FILE = "head.npz"
METADATA_FILE = "model.json"
REQUIRED_METADATA = (
    "format_version",
    "model_name",
    "classes",
    "groups",
    "preprocessing",
    "confidence_threshold",
)


def save_final_model(
    directory: str | Path,
    *,
    network_checkpoint: str | Path,
    head_arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> Path:
    """Write network.pt, head.npz and model.json to `directory` and return it.

    `metadata` must contain at least model_name, classes, groups, preprocessing
    and confidence_threshold; file hashes and the format version are added here.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    missing = [key for key in REQUIRED_METADATA if key != "format_version" and key not in metadata]
    if missing:
        raise ValueError(f"Final model metadata is missing: {missing}")
    if len(metadata["classes"]) != head_arrays["coef"].shape[0]:
        raise ValueError("The head and the class list have a different number of classes")

    network_path = directory / NETWORK_FILE
    if Path(network_checkpoint).resolve() != network_path.resolve():
        shutil.copyfile(network_checkpoint, network_path)
    head_path = directory / HEAD_FILE
    with head_path.open("wb") as stream:
        np.savez(stream, **{key: np.asarray(value) for key, value in head_arrays.items()})

    full_metadata = {
        **metadata,
        "format_version": FORMAT_VERSION,
        "files": {
            NETWORK_FILE: {"sha256": sha256_file(network_path)},
            HEAD_FILE: {"sha256": sha256_file(head_path)},
        },
    }
    with (directory / METADATA_FILE).open("w", encoding="utf-8") as stream:
        json.dump(full_metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return directory


def load_metadata(directory: str | Path) -> dict[str, Any]:
    with (Path(directory) / METADATA_FILE).open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    missing = [key for key in REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ValueError(f"{METADATA_FILE} is missing: {missing}")
    if int(metadata["format_version"]) != FORMAT_VERSION:
        raise ValueError(f"Unsupported final model format {metadata['format_version']}; expected {FORMAT_VERSION}")
    return metadata


def load_final_model(
    directory: str | Path,
    device: str | torch.device = "cpu",
    background_providers: list[str] | None = None,
) -> "MineralClassifier":
    """Load a saved final model, checking both files against their recorded SHA-256.

    `background_providers` (e.g. ["CPUExecutionProvider"]) chooses where rembg runs;
    by default ONNX Runtime uses the GPU when one is available.
    """
    directory = Path(directory)
    metadata = load_metadata(directory)
    for name in (NETWORK_FILE, HEAD_FILE):
        expected = metadata["files"][name]["sha256"]
        actual = sha256_file(directory / name)
        if actual != expected:
            raise ValueError(f"{name} has SHA-256 {actual}, but {METADATA_FILE} expects {expected}")

    device = torch.device(device)
    network = build_model(metadata["model_name"], num_classes=len(metadata["classes"]))
    network.load_state_dict(torch.load(directory / NETWORK_FILE, map_location="cpu", weights_only=True))
    backbone, _ = split_backbone(metadata["model_name"], network)
    with np.load(directory / HEAD_FILE, allow_pickle=False) as stored:
        head_arrays = {key: stored[key] for key in stored.files}
    settings = BackgroundSettings.from_dict(metadata["preprocessing"].get("background_removal"))
    background = BackgroundRemover(settings, providers=background_providers) if settings else None
    return MineralClassifier(backbone, head_arrays, metadata, device, background)


class MineralClassifier:
    """Network backbone + PCA/logistic-regression head, with the evaluation preprocessing."""

    def __init__(
        self,
        backbone: nn.Module,
        head_arrays: dict[str, np.ndarray],
        metadata: dict[str, Any],
        device,
        background: BackgroundRemover | None = None,
    ):
        self.device = torch.device(device)
        self.background = background
        self.backbone = backbone.to(self.device).eval()
        self.head_arrays = head_arrays
        self.metadata = metadata
        self.classes: list[str] = list(metadata["classes"])
        self.groups: dict[str, list[str]] = metadata["groups"]
        self.group_of = {name: group for group, names in self.groups.items() for name in names}
        self.threshold = float(metadata["confidence_threshold"])
        preprocessing = metadata["preprocessing"]
        self.image_size = int(preprocessing["image_size"])
        self.pad_color = list(preprocessing["pad_color"])
        self.jpeg_quality = preprocessing.get("jpeg_quality")
        # Same as the evaluation transform in data.build_transforms: no augmentation.
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(preprocessing["normalization_mean"], preprocessing["normalization_std"]),
            ]
        )

    def preprocess(self, source: ImageSource) -> tuple[torch.Tensor, dict[str, Any]]:
        """(normalized tensor, {"background_removed", "foreground_share"}) for one photo."""
        image, info = prepare_image(
            open_image(source), self.image_size, self.pad_color, self.jpeg_quality, self.background
        )
        return self.to_tensor(image), info

    @torch.inference_mode()
    def embed(self, batch: torch.Tensor) -> np.ndarray:
        """Embeddings for an already preprocessed (N, 3, H, W) batch."""
        return self.backbone(batch.to(self.device)).float().cpu().numpy()

    def predict_proba(self, sources: Iterable[ImageSource], batch_size: int = 32) -> np.ndarray:
        """Class probabilities, one row per image, columns in `self.classes` order."""
        return self._predict(sources, batch_size)[0]

    def _predict(self, sources: Iterable[ImageSource], batch_size: int = 32) -> tuple[np.ndarray, list[dict]]:
        sources = list(sources)
        rows, infos = [], []
        for start in range(0, len(sources), batch_size):
            prepared = [self.preprocess(source) for source in sources[start : start + batch_size]]
            infos.extend(info for _, info in prepared)
            batch = torch.stack([tensor for tensor, _ in prepared])
            rows.append(head_probabilities(self.head_arrays, self.embed(batch)))
        if not rows:
            return np.zeros((0, len(self.classes))), []
        return np.concatenate(rows), infos

    def predict(self, source: ImageSource, top_k: int = 3) -> dict[str, Any]:
        """The `top_k` most likely minerals with their confidence, and the low-confidence flag."""
        return self.predict_batch([source], top_k)[0]

    def predict_batch(self, sources: Iterable[ImageSource], top_k: int = 3) -> list[dict[str, Any]]:
        probabilities, infos = self._predict(sources)
        return [
            {
                **top_k_predictions(row, self.classes, self.group_of, self.threshold, top_k),
                # None: this model uses no background removal; False: nothing was found, so the photo was used as is.
                "background_removed": info["background_removed"] if self.background is not None else None,
            }
            for row, info in zip(probabilities, infos)
        ]
