"""Extract embeddings from an already-trained checkpoint.

The PCA diagnostic and PCA head experiments do not retrain the network. They
reuse the best checkpoint saved by trainer.py, read the 1280-number summary the
network builds for each image just before its final layer, and cache those
numbers on Drive so later experiments do not have to recompute them.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from .data import build_transforms, prepare_group_cache, sha256_file
from .metrics import classification_metrics
from .models import build_model


SPLITS = ("train", "val", "test")


def run_directory(seed: int) -> str:
    return f"seed_{seed}"


def checkpoint_path(checkpoint_root: str | Path, model_name: str, group: str, seed: int) -> Path:
    # Same layout trainer.run_group uses when it saves best_model.pt.
    return Path(checkpoint_root) / model_name / group / run_directory(seed) / "best_model.pt"


def load_source_summary(results_root: str | Path, model_name: str, group: str, seed: int) -> dict[str, Any]:
    path = Path(results_root) / model_name / group / run_directory(seed) / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Source summary not found: {path}")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def verify_checkpoint(path: Path, summary: dict[str, Any], allow_mismatch: bool) -> str:
    """Confirm that the checkpoint on Drive is the one the summary reports.

    Without this check, an overwritten or retrained checkpoint could be analyzed
    while the report still quotes the original run's numbers.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    actual = sha256_file(path)
    expected = summary.get("checkpoint_sha256")
    if expected and actual != expected:
        message = f"Checkpoint {path} has SHA-256 {actual}, but the source summary expects {expected}"
        if not allow_mismatch:
            raise ValueError(message)
        print(f"WARNING: {message}")
    return actual


def split_backbone(model_name: str, model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return (backbone that outputs embeddings, original final classifier)."""
    backbone = copy.deepcopy(model)
    if model_name.startswith("efficientnet"):
        # torchvision EfficientNet: features -> avgpool -> flatten -> classifier.
        # Replacing the classifier leaves the pooled embedding as the output.
        classifier = copy.deepcopy(model.classifier)
        backbone.classifier = nn.Identity()
    elif model_name == "resnet18":
        classifier = copy.deepcopy(model.fc)
        backbone.fc = nn.Identity()
    else:
        raise ValueError(f"Unsupported model {model_name!r}")
    return backbone, classifier


def build_evaluation_loaders(
    group_root: Path,
    group_meta: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, DataLoader], list[str]]:
    """Loaders for all three splits with NO augmentation and NO shuffling.

    The training split uses the evaluation transform here because PCA should
    describe the images themselves, not random flips and rotations of them.
    """
    _, evaluation_transform = build_transforms(config)
    expected_labels = {name: int(label) for name, label in group_meta["labels"].items()}
    loaders = {}
    for split in SPLITS:
        dataset = datasets.ImageFolder(group_root / split, transform=evaluation_transform)
        # Same safety checks as data.build_dataloaders.
        if dataset.class_to_idx != expected_labels:
            raise ValueError(
                f"{split} class mapping differs from cache metadata: "
                f"expected {expected_labels}, found {dataset.class_to_idx}"
            )
        if len(dataset) != int(group_meta["counts"][split]):
            raise ValueError(
                f"{split} contains {len(dataset)} images, but cache metadata expects "
                f"{group_meta['counts'][split]}"
            )
        loaders[split] = DataLoader(
            dataset,
            batch_size=64,
            shuffle=False,
            num_workers=int(config["data"]["num_workers"]),
            pin_memory=torch.cuda.is_available(),
        )
    class_names = [name for name, _ in sorted(expected_labels.items(), key=lambda item: item[1])]
    return loaders, class_names


@torch.inference_mode()
def _extract_split(backbone: nn.Module, classifier: nn.Module, loader: DataLoader, device: torch.device):
    features, logits, labels = [], [], []
    for images, targets in loader:
        # Full precision keeps the embeddings numerically stable for PCA.
        embedding = backbone(images.to(device, non_blocking=True)).float()
        features.append(embedding.cpu().numpy())
        logits.append(classifier(embedding).float().cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(features), np.concatenate(logits), np.concatenate(labels)


def extract_split(backbone: nn.Module, classifier: nn.Module, loader: DataLoader, device: torch.device):
    """(embeddings, original-classifier logits, labels) for one un-shuffled split."""
    return _extract_split(backbone, classifier, loader, device)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


def load_or_extract_features(
    *,
    model_name: str,
    group: str,
    config: dict[str, Any],
    cache_dir: str | Path,
    cache_meta_path: str | Path,
    splits_meta_path: str | Path,
    extract_root: str | Path,
    checkpoint_root: str | Path,
    source_results_root: str | Path,
    features_root: str | Path,
    allow_checkpoint_mismatch: bool = False,
) -> dict[str, Any]:
    """Return cached embeddings for one group, extracting them if needed.

    The returned dict contains train/val/test features, labels, and the original
    classifier's logits, plus the class names and a sanity check that the
    recomputed test macro F1 matches the source summary.
    """
    seed = int(config["seed"])
    summary = load_source_summary(source_results_root, model_name, group, seed)
    source_checkpoint = checkpoint_path(checkpoint_root, model_name, group, seed)
    checkpoint_hash = verify_checkpoint(source_checkpoint, summary, allow_checkpoint_mismatch)

    cache_key = hashlib.sha256(f"{checkpoint_hash}:{Path(splits_meta_path).name}".encode()).hexdigest()[:12]
    output_dir = Path(features_root) / model_name / group / run_directory(seed)
    features_file = output_dir / f"features_{cache_key}.npz"
    meta_file = output_dir / f"features_{cache_key}.json"

    if features_file.is_file() and meta_file.is_file():
        print(f"Reusing cached embeddings: {features_file}")
        with meta_file.open(encoding="utf-8") as stream:
            meta = json.load(stream)
        arrays = dict(np.load(features_file))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        group_root, group_meta = prepare_group_cache(
            cache_dir,
            cache_meta_path,
            splits_meta_path,
            extract_root,
            group,
            expected_seed=seed,
            expected_image_size=int(config["data"]["image_size"]),
            expected_pad_color=list(config["data"]["cache_pad_color"]),
        )
        loaders, class_names = build_evaluation_loaders(group_root, group_meta, config)
        if class_names != summary["classes"]:
            raise ValueError(f"Class order {class_names} differs from source summary {summary['classes']}")

        model = build_model(model_name, num_classes=len(class_names))
        model.load_state_dict(torch.load(source_checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        backbone, classifier = split_backbone(model_name, model)
        backbone, classifier = backbone.to(device).eval(), classifier.to(device).eval()

        arrays = {}
        for split in SPLITS:
            print(f"Extracting {group}/{split} embeddings...")
            features, logits, labels = _extract_split(backbone, classifier, loaders[split], device)
            arrays[f"{split}_features"] = features.astype(np.float32)
            arrays[f"{split}_logits"] = logits.astype(np.float32)
            arrays[f"{split}_labels"] = labels.astype(np.int64)

        meta = {
            "model": model_name,
            "group": group,
            "seed": seed,
            "classes": class_names,
            "checkpoint_path": str(source_checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "splits_meta": str(splits_meta_path),
            "embedding_size": int(arrays["train_features"].shape[1]),
            "counts": {split: int(len(arrays[f"{split}_labels"])) for split in SPLITS},
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(features_file, **arrays)
        with meta_file.open("w", encoding="utf-8") as stream:
            json.dump(meta, stream, indent=2, sort_keys=True)
            stream.write("\n")

    # Sanity check: the frozen network's own predictions on the test split
    # must reproduce the macro F1 recorded in the source summary.
    recomputed = classification_metrics(
        arrays["test_labels"],
        _softmax(arrays["test_logits"].astype(np.float64)),
        meta["classes"],
        int(config["evaluation"]["calibration_bins"]),
    )
    reported = float(summary["test_metrics"]["macro_f1"])
    difference = abs(recomputed["macro_f1"] - reported)
    if difference > 0.005:
        print(
            f"WARNING: recomputed test macro F1 {recomputed['macro_f1']:.4f} differs from the "
            f"source summary {reported:.4f}. Check that the cache and checkpoint match."
        )

    return {
        **arrays,
        "classes": meta["classes"],
        "meta": meta,
        "source_summary": summary,
        "source_test_metrics_recomputed": recomputed,
        "source_macro_f1_difference": difference,
    }
