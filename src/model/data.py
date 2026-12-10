"""Verify, extract, and load the shared 224x224 caches.

prepare_group_cache: one archive per priority group (preliminary protocol).
prepare_full_cache:  one archive with all 15 classes (final model).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from .reproducibility import seed_worker, seeded_generator


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_cache_metadata(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _safe_extract(zip_path: Path, destination: Path) -> None:
    # Reject archive entries that try to write outside the chosen cache folder.
    destination_root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            member_path = (destination / member.filename).resolve()
            if destination_root not in member_path.parents and member_path != destination_root:
                raise ValueError(f"Unsafe path in cache archive: {member.filename}")
        archive.extractall(destination)


def prepare_group_cache(
    cache_dir: str | Path,
    cache_meta_path: str | Path,
    splits_meta_path: str | Path,
    extract_root: str | Path,
    group: str,
    expected_seed: int,
    expected_image_size: int,
    expected_pad_color: list[int],
) -> tuple[Path, dict[str, Any]]:
    metadata = load_cache_metadata(cache_meta_path)
    splits_metadata = load_cache_metadata(splits_meta_path)
    # Confirm that the merged cache notebook produced data compatible with this
    # training protocol before spending time hashing or training.
    if int(splits_metadata["seed"]) != expected_seed:
        raise ValueError(
            f"Dataset split seed is {splits_metadata['seed']}, but the protocol expects "
            f"{expected_seed}"
        )
    if metadata["splits_csv_sha256"] != splits_metadata["splits_csv_sha256"]:
        raise ValueError("Cache metadata was created from a different splits.csv file")
    if int(metadata["img_size"]) != expected_image_size:
        raise ValueError(
            f"Cache image size is {metadata['img_size']}, but the protocol expects "
            f"{expected_image_size}"
        )
    if list(metadata["pad_color"]) != list(expected_pad_color):
        raise ValueError(
            f"Cache pad color is {metadata['pad_color']}, but the protocol expects "
            f"{expected_pad_color}"
        )
    if group not in metadata["groups"]:
        raise ValueError(f"Unknown group {group!r}; choose from {sorted(metadata['groups'])}")

    group_meta = metadata["groups"][group]
    if set(group_meta["labels"]) != set(splits_metadata["groups"][group]):
        raise ValueError(f"Cache and split metadata disagree about the minerals in {group}")
    zip_path = Path(cache_dir) / group_meta["zip"]
    if not zip_path.is_file():
        raise FileNotFoundError(f"Cache archive not found: {zip_path}")

    # A checksum proves that everyone is using the exact same cached images.
    actual_hash = sha256_file(zip_path)
    expected_hash = group_meta["zip_sha256"]
    if actual_hash != expected_hash:
        raise ValueError(f"Checksum mismatch for {zip_path.name}: expected {expected_hash}, found {actual_hash}")

    # Colab trains faster when the archive is copied/extracted to its temporary
    # local disk instead of reading every image directly from Google Drive.
    group_root = Path(extract_root) / group
    complete_marker = group_root / f".complete-{expected_hash}"
    if not complete_marker.exists():
        if group_root.exists():
            shutil.rmtree(group_root)
        group_root.mkdir(parents=True, exist_ok=True)
        _safe_extract(zip_path, group_root)
        complete_marker.touch()

    return group_root, group_meta


def prepare_full_cache(
    cache_dir: str | Path,
    cache_meta_path: str | Path,
    splits_meta_path: str | Path,
    extract_root: str | Path,
    expected_seed: int,
    expected_image_size: int,
    expected_pad_color: list[int],
    expected_background: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Verify and extract the single 15-class archive written by 02_make_cache.

    `expected_background` is the config's data.background_removal block (None =
    no background removal); the cache must have been built with the same settings.

    Returns the extracted folder (<split>/<class>/<id>.jpg) and a dataset
    metadata dict with the same "labels" and "counts" keys as one group of the
    per-group cache, so build_dataloaders and build_evaluation_loaders accept it
    unchanged. "groups" maps each priority group to its minerals.
    """
    metadata = load_cache_metadata(cache_meta_path)
    splits_metadata = load_cache_metadata(splits_meta_path)
    if "archive" not in metadata:
        raise ValueError(
            f"{cache_meta_path} is a per-group cache. The 15-class model needs the metadata of the "
            "single archive (notebooks/cache_224_v2/cache_meta.json)."
        )
    if int(splits_metadata["seed"]) != expected_seed:
        raise ValueError(
            f"Dataset split seed is {splits_metadata['seed']}, but the protocol expects {expected_seed}"
        )
    if metadata["splits_csv_sha256"] != splits_metadata["splits_csv_sha256"]:
        raise ValueError("Cache metadata was created from a different splits.csv file")
    if int(metadata["img_size"]) != expected_image_size:
        raise ValueError(
            f"Cache image size is {metadata['img_size']}, but the protocol expects {expected_image_size}"
        )
    if list(metadata["pad_color"]) != list(expected_pad_color):
        raise ValueError(
            f"Cache pad color is {metadata['pad_color']}, but the protocol expects {expected_pad_color}"
        )
    cache_background = background_settings_key(metadata.get("background_removal"))
    if cache_background != background_settings_key(expected_background):
        raise ValueError(
            f"Cache background removal is {cache_background}, but the configuration expects "
            f"{background_settings_key(expected_background)}"
        )

    labels = {name: int(label) for name, label in metadata["labels"].items()}
    # Labels must be 0..N-1 in alphabetical order, the order ImageFolder uses.
    if labels != {name: index for index, name in enumerate(sorted(labels))}:
        raise ValueError(f"Cache labels are not 0..N-1 in alphabetical order: {labels}")
    groups = {group: sorted(classes) for group, classes in splits_metadata["groups"].items()}
    if {group: sorted(classes) for group, classes in metadata["groups"].items()} != groups:
        raise ValueError("Cache and split metadata disagree about the priority groups")
    grouped = sorted(name for classes in groups.values() for name in classes)
    if grouped != sorted(labels):
        raise ValueError(f"Every class must belong to exactly one group; classes {sorted(labels)}, grouped {grouped}")

    archive = metadata["archive"]
    zip_path = Path(cache_dir) / archive["zip"]
    if not zip_path.is_file():
        raise FileNotFoundError(f"Cache archive not found: {zip_path}")
    actual_hash = sha256_file(zip_path)
    expected_hash = archive["zip_sha256"]
    if actual_hash != expected_hash:
        raise ValueError(f"Checksum mismatch for {zip_path.name}: expected {expected_hash}, found {actual_hash}")

    dataset_root = Path(extract_root) / Path(archive["zip"]).stem
    complete_marker = dataset_root / f".complete-{expected_hash}"
    if not complete_marker.exists():
        if dataset_root.exists():
            shutil.rmtree(dataset_root)
        dataset_root.mkdir(parents=True, exist_ok=True)
        _safe_extract(zip_path, dataset_root)
        complete_marker.touch()

    dataset_meta = {
        "labels": labels,
        "counts": {split: int(count) for split, count in archive["counts"].items()},
        "groups": groups,
        "zip": archive["zip"],
        "zip_sha256": expected_hash,
        "splits_csv_sha256": metadata["splits_csv_sha256"],
        "background_removal": metadata.get("background_removal"),
    }
    return dataset_root, dataset_meta


def background_settings_key(values: dict[str, Any] | None) -> dict[str, Any] | None:
    """The settings that change the images (ignores extra details such as versions or counts)."""
    if not values:
        return None
    return {
        "model": str(values["model"]),
        "post_process_mask": bool(values.get("post_process_mask", False)),
        "min_foreground": float(values.get("min_foreground", 0.02)),
    }


class PCALighting:
    """"Fancy PCA" color augmentation (Krizhevsky et al., 2012).

    Each call draws three random numbers and shifts every pixel of the image by
    the same RGB offset along the dataset's principal color directions. This
    imitates the same specimen photographed under slightly different lighting
    or white balance. It runs after ToTensor, so pixels are in [0, 1].
    """

    def __init__(self, alpha_std: float, statistics: dict[str, Any]):
        self.alpha_std = float(alpha_std)
        self.eigenvectors = torch.tensor(statistics["eigenvectors"], dtype=torch.float32)
        self.deviations = torch.tensor(statistics["standard_deviations"], dtype=torch.float32)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if self.alpha_std <= 0:
            return image
        # torch's generator is seeded per DataLoader worker, so this stays
        # reproducible with the trainer's seeded loaders.
        alphas = torch.randn(3) * self.alpha_std
        shift = self.eigenvectors @ (alphas * self.deviations)
        return (image + shift.view(3, 1, 1)).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(alpha_std={self.alpha_std})"


def compute_color_pca(
    train_root: Path,
    pad_color: list[int],
    sample_images: int,
    pixels_per_image: int,
    seed: int,
) -> dict[str, Any]:
    """Estimate the principal RGB directions from a seeded sample of training images.

    Only the training split is used, so no validation or test information leaks
    into the augmentation. Letterbox padding pixels are excluded.
    """
    from PIL import Image

    from .pca import non_padding_pixels, rgb_pca_statistics

    # Sorted paths plus a fixed seed make the sample identical on every run.
    paths = sorted(path for path, _ in datasets.ImageFolder(train_root).samples)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(paths), size=min(sample_images, len(paths)), replace=False)
    collected = []
    for index in sorted(chosen):
        with Image.open(paths[index]) as image:
            pixels = non_padding_pixels(np.asarray(image.convert("RGB")), pad_color)
        if len(pixels) == 0:
            continue
        take = rng.choice(len(pixels), size=min(pixels_per_image, len(pixels)), replace=False)
        collected.append(pixels[take])
    statistics = rgb_pca_statistics(np.concatenate(collected).astype(np.float64) / 255.0)
    statistics["images_sampled"] = len(collected)
    return statistics


def build_transforms(
    config: dict[str, Any],
    color_statistics: dict[str, Any] | None = None,
) -> tuple[transforms.Compose, transforms.Compose]:
    data_config = config["data"]
    augmentation = data_config["augmentation"]
    # Normalization rescales color channels to a stable numeric range. Using the
    # common ImageNet mean/std does NOT load ImageNet weights; models still use
    # random initialization because models.py passes weights=None.
    normalize = transforms.Normalize(
        mean=data_config["normalization_mean"],
        std=data_config["normalization_std"],
    )
    # Optional experiment: PCA color augmentation. The preliminary config has no
    # "pca_color" entry, so baseline runs are unchanged.
    color_steps = []
    if color_statistics is not None:
        color_steps.append(PCALighting(augmentation["pca_color"]["alpha_std"], color_statistics))
    # Random augmentation is training-only. Validation and test images must stay
    # unchanged so every model is measured on the same inputs.
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(augmentation["horizontal_flip_probability"]),
            transforms.RandomVerticalFlip(augmentation["vertical_flip_probability"]),
            transforms.RandomRotation(
                augmentation["rotation_degrees"],
                interpolation=InterpolationMode.BILINEAR,
                fill=tuple(augmentation["rotation_fill"]),
            ),
            transforms.ToTensor(),
            *color_steps,
            normalize,
        ]
    )
    evaluation_transform = transforms.Compose([transforms.ToTensor(), normalize])
    return train_transform, evaluation_transform


def build_dataloaders(
    group_root: Path,
    group_meta: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, DataLoader], list[str], torch.Tensor]:
    color_statistics = None
    pca_color = config["data"]["augmentation"].get("pca_color")
    if pca_color:
        color_statistics = compute_color_pca(
            group_root / "train",
            list(config["data"]["cache_pad_color"]),
            sample_images=int(pca_color["sample_images"]),
            pixels_per_image=int(pca_color["pixels_per_image"]),
            seed=int(config["seed"]),
        )
        # Kept on the config copy so the trainer's summary.json records the
        # exact color directions this run used.
        pca_color["computed_statistics"] = {
            key: color_statistics[key]
            for key in ("eigenvectors", "standard_deviations", "explained_variance_ratio", "images_sampled")
        }
        print(f"PCA color statistics: {pca_color['computed_statistics']}")
    train_transform, evaluation_transform = build_transforms(config, color_statistics)
    # ImageFolder infers labels from the directory layout:
    # <group>/<split>/<mineral-name>/<image>.jpg
    datasets_by_split = {
        "train": datasets.ImageFolder(group_root / "train", transform=train_transform),
        "val": datasets.ImageFolder(group_root / "val", transform=evaluation_transform),
        "test": datasets.ImageFolder(group_root / "test", transform=evaluation_transform),
    }

    # Verify label numbers rather than assuming alphabetical folders always match
    # the metadata produced by the shared cache notebook.
    expected_labels = {name: int(label) for name, label in group_meta["labels"].items()}
    for split, dataset in datasets_by_split.items():
        if dataset.class_to_idx != expected_labels:
            raise ValueError(
                f"{split} class mapping differs from cache metadata: "
                f"expected {expected_labels}, found {dataset.class_to_idx}"
            )
        expected_count = int(group_meta["counts"][split])
        if len(dataset) != expected_count:
            raise ValueError(
                f"{split} contains {len(dataset)} images, but cache metadata expects "
                f"{expected_count}"
            )

    seed = int(config["seed"])
    batch_size = int(config["data"]["batch_size"])
    workers = int(config["data"]["num_workers"])
    # Only the training loader shuffles. The seeded generator and worker setup
    # make the batch order and random augmentations reproducible.
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=seeded_generator(seed),
            persistent_workers=workers > 0,
        )
        for split, dataset in datasets_by_split.items()
    }

    targets = np.asarray(datasets_by_split["train"].targets)
    counts = np.bincount(targets, minlength=len(expected_labels))
    if np.any(counts == 0):
        raise ValueError(f"Training split has an empty class: {counts.tolist()}")
    # Inverse-frequency weights give minerals with fewer training images more
    # influence in the loss instead of letting the largest class dominate.
    class_weights = len(targets) / (len(counts) * counts)
    class_names = [name for name, _ in sorted(expected_labels.items(), key=lambda item: item[1])]
    return loaders, class_names, torch.tensor(class_weights, dtype=torch.float32)

