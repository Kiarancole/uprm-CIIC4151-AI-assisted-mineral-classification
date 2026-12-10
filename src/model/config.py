"""Load and validate the frozen preliminary-experiment configuration."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


SUPPORTED_MODELS = {"resnet18", "efficientnet_b0", "efficientnet_b3"}
SUPPORTED_GROUPS = {"high", "medium", "low"}


def load_config(path: str | Path) -> dict[str, Any]:
    # Keeping experiment choices in one committed file prevents teammates from
    # silently training with different learning rates, epochs, or augmentations.
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    # Fail early if a setting no longer matches the agreed preliminary protocol.
    # This is safer than discovering an unfair comparison after hours of training.
    required = {
        "protocol_version",
        "seed",
        "groups",
        "models",
        "data",
        "training",
        "evaluation",
        "priority_weights",
        "selection",
        "success_thresholds",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Configuration is missing fields: {sorted(missing)}")

    if set(config["models"]) != SUPPORTED_MODELS:
        raise ValueError(f"models must contain exactly {sorted(SUPPORTED_MODELS)}")
    if set(config["groups"]) != SUPPORTED_GROUPS:
        raise ValueError(f"groups must contain exactly {sorted(SUPPORTED_GROUPS)}")
    if config["data"]["image_size"] != 224:
        raise ValueError("The shared cache and preliminary protocol require 224x224 images")
    if list(config["data"]["cache_pad_color"]) != [124, 116, 104]:
        raise ValueError("cache_pad_color must match the merged 224x224 cache metadata")
    if config["training"]["optimizer"].lower() != "adamw":
        raise ValueError("The preliminary protocol currently supports AdamW only")
    if config["training"]["loss"] != "balanced_cross_entropy":
        raise ValueError("The preliminary protocol requires balanced_cross_entropy")
    if int(config["training"]["epochs"]) <= 0 or int(config["data"]["batch_size"]) <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if int(config["evaluation"]["calibration_bins"]) != 10:
        raise ValueError("The proposal defines ECE using exactly 10 confidence bins")
    if set(config["priority_weights"]) != SUPPORTED_GROUPS:
        raise ValueError("priority_weights must contain high, medium, and low")

    priority_total = sum(float(value) for value in config["priority_weights"].values())
    if abs(priority_total - 1.0) > 1e-9:
        raise ValueError("priority_weights must add up to 1.0")


def load_final_config(path: str | Path) -> dict[str, Any]:
    """Load configs/final_model.json: the shared protocol plus a final_model block."""
    config = load_config(path)
    validate_final_config(config)
    return config


def validate_final_config(config: dict[str, Any]) -> None:
    final = config.get("final_model")
    if not final:
        raise ValueError("The final model configuration needs a 'final_model' block")
    if final.get("model") not in SUPPORTED_MODELS:
        raise ValueError(f"final_model.model must be one of {sorted(SUPPORTED_MODELS)}")
    components = final["head"]["components"]
    if not components or any(int(value) <= 0 for value in components):
        raise ValueError("final_model.head.components must be a non-empty list of positive integers")
    if not final["head"]["C"] or any(float(value) <= 0 for value in final["head"]["C"]):
        raise ValueError("final_model.head.C must be a non-empty list of positive numbers")
    target = float(final["confidence"]["target_accuracy"])
    if not 0.0 < target <= 1.0:
        raise ValueError("final_model.confidence.target_accuracy must be in (0, 1]")
    if int(final.get("top_k", 3)) < 1:
        raise ValueError("final_model.top_k must be at least 1")
    background = config["data"].get("background_removal")
    if background is not None:
        if not isinstance(background.get("model"), str) or not background["model"]:
            raise ValueError("data.background_removal.model must name a rembg model (e.g. 'u2net')")
        if not 0.0 <= float(background.get("min_foreground", 0.02)) < 1.0:
            raise ValueError("data.background_removal.min_foreground must be in [0, 1)")
    pca_color = config["data"]["augmentation"].get("pca_color")
    if not pca_color or float(pca_color["alpha_std"]) <= 0:
        raise ValueError("The final model trains with PCA color augmentation (data.augmentation.pca_color)")


def smoke_test_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy for pipeline verification, never for official results."""
    updated = deepcopy(config)
    updated["training"]["epochs"] = 1
    updated["smoke_test"] = True
    return updated

