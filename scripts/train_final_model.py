#!/usr/bin/env python3
"""Build the final 15-class mineral model (issue #24).

Steps, all with seed 42:
1. Train EfficientNet-B0 from scratch on all 15 classes with PCA color
   augmentation. Same protocol as the experiments otherwise (224x224
   letterbox, class-weighted loss, best epoch by validation macro F1).
   The test split is not used.
2. Extract the network's embeddings for train, val and test (no augmentation).
3. Fit standardize -> PCA -> class-balanced logistic regression on the training
   embeddings. Components and C are chosen on validation only.
4. Choose the low-confidence threshold on validation only.
5. Evaluate the test split ONCE with the final model.
6. Save the final model (network.pt, head.npz, model.json), reload it and check
   that the inference path reproduces the evaluation probabilities.

Training resumes from the saved checkpoint if one exists (use --retrain to
start over), so a disconnected Colab session does not lose the trained network.

Example:
    python scripts/train_final_model.py \
        --cache-dir /content/drive/MyDrive/CSE_Capstone_Data/cache_224_v2 \
        --checkpoint-dir /content/drive/MyDrive/CSE_Capstone_Data/checkpoints \
        --output-dir /content/drive/MyDrive/CSE_Capstone_Data/final_model
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
import torchvision

from model.config import load_final_config, smoke_test_config
from model.data import background_settings_key, build_dataloaders, prepare_full_cache, sha256_file
from model.experiments import ROOT, write_json
from model.features import build_evaluation_loaders, extract_split, split_backbone
from model.final_head import confidence_report, export_head, head_probabilities, select_confidence_threshold, softmax
from model.final_model import load_final_model, save_final_model
from model.metrics import classification_metrics, group_macro_f1, priority_weighted_score
from model.models import build_model, count_parameters
from model.pca import fit_head, head_retained_variance, select_pca_head
from model.reproducibility import seed_everything
from model.trainer import _git_commit, fit_network


SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=ROOT / "configs/final_model.json")
    parser.add_argument("--cache-dir", required=True, help="Drive folder with all15_224.zip (cache_224_v2)")
    parser.add_argument("--cache-meta", default=ROOT / "notebooks/cache_224_v2/cache_meta.json")
    parser.add_argument("--splits-meta", default=ROOT / "notebooks/splits/splits_meta.json")
    parser.add_argument("--extract-dir", default="/content/mineral_cache")
    parser.add_argument("--checkpoint-dir", required=True, help="Shared Drive checkpoints folder (final/<model>/seed_<seed>/ is appended)")
    parser.add_argument("--output-dir", required=True, help="Drive folder where the final model folder is written")
    parser.add_argument("--results-dir", default=ROOT / "results/final")
    parser.add_argument("--retrain", action="store_true", help="Train again even if a finished checkpoint exists")
    parser.add_argument("--check-images", type=int, default=200, help="Validation images used to check the saved model")
    parser.add_argument(
        "--data-root",
        default=None,
        help="CSE_Capstone_Data folder with the original photos. When given, the inference check and the CPU "
        "latency use the original photos (full preprocessing, including background removal) instead of the cache.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="One epoch and a small head grid; never for official results")
    return parser.parse_args()


def training_fingerprint(config, dataset_meta) -> dict:
    """What a finished training run must match to be reused: same images and same training settings."""
    return {
        "cache_zip_sha256": dataset_meta["zip_sha256"],
        "training": config["training"],
        "augmentation": config["data"]["augmentation"],
        "background_removal": background_settings_key(config["data"].get("background_removal")),
    }


def train_or_resume(args, config, model_name, loaders, class_names, class_weights, device, run_dir, fingerprint):
    """Step 1. Returns the training record (history, best epoch, checkpoint hash)."""
    checkpoint_path = run_dir / "best_model.pt"
    record_path = run_dir / "training.json"
    if record_path.is_file() and checkpoint_path.is_file() and not args.retrain:
        with record_path.open(encoding="utf-8") as stream:
            record = json.load(stream)
        # Drop the computed color statistics: they are derived from the images, which the cache hash covers.
        saved = json.loads(json.dumps(record.get("fingerprint")))
        current = json.loads(json.dumps(fingerprint))
        for item in (saved, current):
            if item:
                item.get("augmentation", {}).get("pca_color", {}).pop("computed_statistics", None)
        if saved != current:
            print("The saved training run used different images or settings; training again")
        elif sha256_file(checkpoint_path) != record["checkpoint_sha256"]:
            print("WARNING: checkpoint does not match training.json; training again")
        else:
            print(f"Reusing the finished training run in {run_dir} (pass --retrain to start over)")
            return record

    model = build_model(model_name, num_classes=len(class_names)).to(device)
    fitted = fit_network(
        model=model,
        loaders=loaders,
        class_names=class_names,
        class_weights=class_weights,
        config=config,
        device=device,
        checkpoint_path=checkpoint_path,
    )
    record = {
        **fitted,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "fingerprint": fingerprint,
        "complexity": count_parameters(model),
        "color_statistics": config["data"]["augmentation"]["pca_color"]["computed_statistics"],
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json(record_path, record)
    return record


def extract_or_load_embeddings(config, model_name, dataset_root, dataset_meta, checkpoint_path, checkpoint_hash, device, run_dir):
    """Step 2. Embeddings and original-classifier logits for every split, cached next to the checkpoint."""
    cache_file = run_dir / f"embeddings_{checkpoint_hash[:12]}.npz"
    loaders, class_names = build_evaluation_loaders(dataset_root, dataset_meta, config)
    if cache_file.is_file():
        print(f"Reusing cached embeddings: {cache_file}")
        with np.load(cache_file, allow_pickle=False) as stored:
            return {key: stored[key] for key in stored.files}, loaders, class_names
    network = build_model(model_name, num_classes=len(class_names))
    network.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    network.eval()
    backbone, classifier = split_backbone(model_name, network)
    backbone, classifier = backbone.to(device).eval(), classifier.to(device).eval()
    arrays = {}
    for split in SPLITS:
        print(f"Extracting {split} embeddings...")
        features, logits, labels = extract_split(backbone, classifier, loaders[split], device)
        arrays[f"{split}_features"] = features.astype(np.float32)
        arrays[f"{split}_logits"] = logits.astype(np.float32)
        arrays[f"{split}_labels"] = labels.astype(np.int64)
    np.savez_compressed(cache_file, **arrays)
    return arrays, loaders, class_names


def original_paths(cache_dir, dataset_meta, dataset_root, cached_paths, data_root):
    """Map extracted cache files back to the original photos through the cache index."""
    import pandas as pd

    index_path = Path(cache_dir) / f"{Path(dataset_meta['zip']).stem}_index.csv"
    index = pd.read_csv(index_path).set_index("zip_path")["rel_path"]
    return [str(Path(data_root) / index[Path(path).relative_to(dataset_root).as_posix()]) for path in cached_paths]


def cpu_latency(classifier, paths, samples: int) -> dict[str, float]:
    """End-to-end time for one image on CPU: open, background removal (if any), letterbox, network and head."""
    paths = paths[:samples]
    for path in paths[:5]:
        classifier.predict(path)
    timings = []
    for path in paths:
        start = time.perf_counter()
        classifier.predict(path)
        timings.append(time.perf_counter() - start)
    return {
        "samples": len(timings),
        "mean_seconds": float(statistics.fmean(timings)),
        "median_seconds": float(statistics.median(timings)),
        "p95_seconds": float(np.percentile(timings, 95)),
    }


def background_details(config) -> dict | None:
    settings = background_settings_key(config["data"].get("background_removal"))
    if settings is None:
        return None
    from importlib.metadata import PackageNotFoundError, version

    try:
        rembg_version = version("rembg")
    except PackageNotFoundError:
        rembg_version = None
    return {**settings, "library": "rembg", "rembg_version": rembg_version}


def write_report(path: Path, summary: dict) -> None:
    test = summary["test"]["metrics"]
    groups = summary["test"]["group_macro_f1"]
    checks = summary["success_checks"]
    low = summary["test"]["low_confidence"]
    head = summary["head"]
    lines = [
        f"# Final model: {summary['name']}",
        "",
        f"EfficientNet-B0 trained from scratch on 15 classes with PCA color augmentation; best epoch {summary['training']['best_epoch']} "
        f"(validation macro F1 {summary['training']['best_validation_macro_f1']:.4f}). Head: standardize -> PCA ({head['n_components']} components, "
        f"{head['retained_variance']:.1%} of variance) -> logistic regression (C = {head['C']}). Split SHA-256 `{summary['data']['splits_csv_sha256'][:12]}…`.",
        "",
        "## Test results (evaluated once)",
        "",
        "| Metric | Value | Target |",
        "| --- | --- | --- |",
        f"| Macro F1 (15 classes) | {test['macro_f1']:.4f} | ≥ {checks['macro_f1']['target']} |",
        f"| Accuracy | {test['accuracy']:.4f} | |",
        f"| Top-3 accuracy | {test['top3_accuracy']:.4f} | ≥ {checks['top3_accuracy']['target']} |",
        f"| ECE (10 bins) | {test['expected_calibration_error']:.4f} | ≤ {checks['expected_calibration_error']['target']} |",
        f"| Priority-Weighted Score | {summary['test']['priority_weighted_score']:.4f} | |",
        f"| High / medium / low macro F1 | {groups['high']:.4f} / {groups['medium']:.4f} / {groups['low']:.4f} | |",
        f"| Cross-group SD | {summary['test']['cross_group_standard_deviation']:.4f} | ≤ {checks['cross_group_standard_deviation']['target']} |",
        f"| CPU latency, mean per image ({summary['cpu_inference_latency']['source']}) | {summary['cpu_inference_latency']['mean_seconds']:.3f} s | ≤ {checks['cpu_inference_mean_seconds']['target']} s |",
        "",
        f"Low-confidence threshold: **{summary['confidence']['threshold']:.4f}** (validation: {summary['confidence']['val_coverage']:.1%} of predictions not flagged, "
        f"{summary['confidence']['val_accuracy_not_flagged'] or 0:.1%} of those correct). On test: {low['flagged_share']:.1%} flagged; "
        f"accuracy {low['accuracy_not_flagged'] or 0:.1%} when not flagged, {low['accuracy_flagged'] or 0:.1%} when flagged.",
        "",
        "Single 15-class model: mistakes across groups count, so these numbers are not directly comparable with the per-group preliminary results.",
        "",
        "## Per class (test)",
        "",
        "| Mineral | Group | Precision | Recall | F1 | Support |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    group_of = {name: group for group, names in summary["groups"].items() for name in names}
    for name, values in test["per_class"].items():
        lines.append(
            f"| {name} | {group_of[name]} | {values['precision']:.3f} | {values['recall']:.3f} | {values['f1']:.3f} | {values['support']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_final_config(args.config)
    if args.smoke_test:
        config = smoke_test_config(config)
        config["final_model"]["head"]["components"] = config["final_model"]["head"]["components"][:2]
        config["final_model"]["head"]["C"] = config["final_model"]["head"]["C"][:1]
    final = config["final_model"]
    model_name = final["model"]
    seed = int(config["seed"])
    bins = int(config["evaluation"]["calibration_bins"])
    suffix = "_smoke" if args.smoke_test else ""
    name = f"{final['name']}{suffix}"

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_root, dataset_meta = prepare_full_cache(
        args.cache_dir,
        args.cache_meta,
        args.splits_meta,
        args.extract_dir,
        expected_seed=seed,
        expected_image_size=int(config["data"]["image_size"]),
        expected_pad_color=list(config["data"]["cache_pad_color"]),
        expected_background=config["data"].get("background_removal"),
    )
    groups = dataset_meta["groups"]
    # Also computes the PCA color directions from the training images and stores
    # them in config["data"]["augmentation"]["pca_color"]["computed_statistics"].
    loaders, class_names, class_weights = build_dataloaders(dataset_root, dataset_meta, config)
    print(f"{len(class_names)} classes: {class_names}")

    # 1. Train (or resume)
    # Folders are named after final_model.name, so a new version (e.g. with background removal) never
    # reuses or overwrites an earlier one.
    run_dir = Path(args.checkpoint_dir) / "final" / final["name"] / f"seed_{seed}{suffix}"
    fingerprint = training_fingerprint(config, dataset_meta)
    training = train_or_resume(
        args, config, model_name, loaders, class_names, class_weights, device, run_dir, fingerprint
    )
    checkpoint_path = run_dir / "best_model.pt"
    color_statistics = config["data"]["augmentation"]["pca_color"]["computed_statistics"]
    if color_statistics != training["color_statistics"]:
        print("WARNING: the recomputed color statistics differ from the ones used in training; saving the training ones")
    color_statistics = training["color_statistics"]
    del loaders  # free the training workers before extraction

    # 2. Embeddings
    arrays, eval_loaders, eval_classes = extract_or_load_embeddings(
        config, model_name, dataset_root, dataset_meta, checkpoint_path, training["checkpoint_sha256"], device, run_dir
    )
    if eval_classes != class_names:
        raise ValueError(f"Class order differs between training {class_names} and evaluation {eval_classes}")
    network_val_metrics = classification_metrics(
        arrays["val_labels"], softmax(arrays["val_logits"].astype(np.float64)), class_names, bins
    )
    print(f"Network alone, validation macro F1: {network_val_metrics['macro_f1']:.4f}")

    # 3. Head, chosen on validation only
    print(f"Searching {len(final['head']['components'])} component settings x {len(final['head']['C'])} C values...")
    selection = select_pca_head(
        arrays["train_features"],
        arrays["train_labels"],
        arrays["val_features"],
        arrays["val_labels"],
        components_grid=[int(value) for value in final["head"]["components"]],
        regularization_grid=[float(value) for value in final["head"]["C"]],
        seed=seed,
    )
    choice = selection["best_with_pca"]
    pipeline = fit_head(arrays["train_features"], arrays["train_labels"], choice["n_components"], choice["C"], seed)
    head_arrays = export_head(pipeline)
    val_probabilities = head_probabilities(head_arrays, arrays["val_features"])
    # Compared in float64, the exported head and scikit-learn agree to rounding error.
    val_features64 = arrays["val_features"].astype(np.float64)
    difference = float(np.max(np.abs(val_probabilities - pipeline.predict_proba(val_features64))))
    if difference > 1e-8:
        raise ValueError(f"Exported head differs from the fitted pipeline by {difference}")
    val_metrics = classification_metrics(arrays["val_labels"], val_probabilities, class_names, bins)
    val_groups = group_macro_f1(val_metrics["per_class"], groups)
    print(
        f"Head: {choice['n_components']} components, C={choice['C']}; validation macro F1 {val_metrics['macro_f1']:.4f}, "
        f"PWS {priority_weighted_score(val_groups, config['priority_weights']):.4f}"
    )

    # 4. Low-confidence threshold, validation only
    val_correct = val_probabilities.argmax(axis=1) == arrays["val_labels"]
    confidence = select_confidence_threshold(
        val_probabilities.max(axis=1), val_correct, float(final["confidence"]["target_accuracy"])
    )
    print(
        f"Confidence threshold {confidence['threshold']:.4f}: {confidence['val_flagged_share']:.1%} of validation flagged, "
        f"{confidence['val_accuracy_not_flagged'] or 0:.1%} correct when not flagged"
    )
    if not confidence["target_reached"]:
        print("WARNING: no threshold reaches the target accuracy; every prediction will be flagged")

    # 5. The one test evaluation
    test_probabilities = head_probabilities(head_arrays, arrays["test_features"])
    test_metrics = classification_metrics(arrays["test_labels"], test_probabilities, class_names, bins)
    test_groups = group_macro_f1(test_metrics["per_class"], groups)
    test_pws = priority_weighted_score(test_groups, config["priority_weights"])
    test_correct = test_probabilities.argmax(axis=1) == arrays["test_labels"]
    test_low_confidence = confidence_report(test_probabilities.max(axis=1), test_correct, confidence["threshold"])

    # 6. Save, reload and check the inference path
    output_dir = Path(args.output_dir) / name
    thresholds = config["success_thresholds"]
    metadata = {
        "name": name,
        "model_name": model_name,
        "classes": class_names,
        "groups": groups,
        "top_k": int(final["top_k"]),
        "confidence_threshold": confidence["threshold"],
        "confidence": confidence,
        "preprocessing": {
            "image_size": int(config["data"]["image_size"]),
            "pad_color": list(config["data"]["cache_pad_color"]),
            "resize": "letterbox: EXIF rotate, long side to image_size (bicubic), centered, pad with pad_color",
            "jpeg_quality": 95,
            "jpeg_subsampling": "4:4:4",
            "normalization_mean": list(config["data"]["normalization_mean"]),
            "normalization_std": list(config["data"]["normalization_std"]),
            "background_removal": background_details(config),
        },
        "color_statistics": color_statistics,
        "head": {
            "n_components": choice["n_components"],
            "C": choice["C"],
            "retained_variance": head_retained_variance(pipeline),
            "val_macro_f1": choice["val_macro_f1"],
        },
        "training": {
            "checkpoint_sha256": training["checkpoint_sha256"],
            "best_epoch": training["best_epoch"],
            "best_validation_macro_f1": training["best_validation_macro_f1"],
            "seed": seed,
            "protocol_version": config["protocol_version"],
        },
        "data": {
            "splits_csv_sha256": dataset_meta["splits_csv_sha256"],
            "cache_zip": dataset_meta["zip"],
            "cache_zip_sha256": dataset_meta["zip_sha256"],
            "counts": dataset_meta["counts"],
        },
        "test_summary": {
            "macro_f1": test_metrics["macro_f1"],
            "accuracy": test_metrics["accuracy"],
            "top3_accuracy": test_metrics["top3_accuracy"],
            "expected_calibration_error": test_metrics["expected_calibration_error"],
            "priority_weighted_score": test_pws,
        },
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    save_final_model(output_dir, network_checkpoint=checkpoint_path, head_arrays=head_arrays, metadata=metadata)
    print(f"Saved the final model to {output_dir}")

    # The API runs on a CPU, so background removal is asked to run on the CPU too.
    classifier = load_final_model(output_dir, device="cpu", background_providers=["CPUExecutionProvider"])
    background_providers = classifier.background.providers if classifier.background else []
    val_paths = [path for path, _ in eval_loaders["val"].dataset.samples]
    test_paths = [path for path, _ in eval_loaders["test"].dataset.samples]
    source = "cached images"
    if args.data_root:
        val_paths = original_paths(args.cache_dir, dataset_meta, dataset_root, val_paths, args.data_root)
        test_paths = original_paths(args.cache_dir, dataset_meta, dataset_root, test_paths, args.data_root)
        source = "original photos"
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(len(val_paths), size=min(args.check_images, len(val_paths)), replace=False))
    reloaded = classifier.predict_proba([val_paths[index] for index in picks])
    inference_check = {
        "images": int(len(picks)),
        "source": source,
        "top1_agreement": float(np.mean(reloaded.argmax(axis=1) == val_probabilities[picks].argmax(axis=1))),
        "max_probability_difference": float(np.max(np.abs(reloaded - val_probabilities[picks]))),
        "note": "small differences come from re-encoding JPEGs (and, on cached images, from running the "
        "background step on an image that was already processed)",
    }
    print(f"Inference check on {inference_check['images']} validation {source}: {inference_check}")
    if inference_check["top1_agreement"] < 0.95:
        print("WARNING: the saved model's inference path disagrees with the evaluation; check preprocessing")
    latency = {
        **cpu_latency(classifier, test_paths, int(config["evaluation"]["latency_samples"])),
        "source": source,
        "background_providers": background_providers,
    }
    if any("CUDA" in provider for provider in background_providers):
        print("WARNING: background removal ran on the GPU, so the latency is not a CPU measurement")

    # Results
    summary = {
        "name": name,
        "issue": 24,
        "model": model_name,
        "seed": seed,
        "classes": class_names,
        "groups": groups,
        "final_model_dir": str(output_dir),
        "data": metadata["data"],
        "training": {key: training[key] for key in ("best_epoch", "best_validation_macro_f1", "training_seconds", "checkpoint_sha256", "complexity", "device", "gpu")},
        "color_statistics": color_statistics,
        "network_only_validation_metrics": network_val_metrics,
        "head": {**metadata["head"], "selection_rule": final["head"]["selection"], "selection_trials": selection["trials"]},
        "validation": {
            "metrics": val_metrics,
            "group_macro_f1": val_groups,
            "priority_weighted_score": priority_weighted_score(val_groups, config["priority_weights"]),
        },
        "confidence": confidence,
        "test": {
            "metrics": test_metrics,
            "group_macro_f1": test_groups,
            "priority_weighted_score": test_pws,
            "cross_group_standard_deviation": statistics.pstdev(test_groups.values()),
            "low_confidence": test_low_confidence,
        },
        "success_checks": {
            "macro_f1": {"value": test_metrics["macro_f1"], "target": thresholds["macro_f1_minimum"], "passed": test_metrics["macro_f1"] >= thresholds["macro_f1_minimum"]},
            "top3_accuracy": {"value": test_metrics["top3_accuracy"], "target": thresholds["top3_accuracy_minimum"], "passed": test_metrics["top3_accuracy"] >= thresholds["top3_accuracy_minimum"]},
            "expected_calibration_error": {"value": test_metrics["expected_calibration_error"], "target": thresholds["expected_calibration_error_maximum"], "passed": test_metrics["expected_calibration_error"] <= thresholds["expected_calibration_error_maximum"]},
            "cross_group_standard_deviation": {"value": statistics.pstdev(test_groups.values()), "target": thresholds["cross_group_standard_deviation_maximum"], "passed": statistics.pstdev(test_groups.values()) <= thresholds["cross_group_standard_deviation_maximum"]},
            "cpu_inference_mean_seconds": {"value": latency["mean_seconds"], "target": thresholds["cpu_inference_mean_seconds_maximum"], "passed": latency["mean_seconds"] <= thresholds["cpu_inference_mean_seconds_maximum"]},
        },
        "inference_check": inference_check,
        "cpu_inference_latency": latency,
        "git_commit": metadata["git_commit"],
        "versions": metadata["versions"],
        "smoke_test": bool(args.smoke_test),
        "shared_config": config,
    }
    result_dir = Path(args.results_dir) / final["name"] / f"seed_{seed}{suffix}"
    write_json(result_dir / "history.json", training["history"])
    write_json(result_dir / "summary.json", summary)
    write_json(result_dir / "model.json", metadata)
    write_report(result_dir / "report.md", summary)
    print((result_dir / "report.md").read_text(encoding="utf-8"))
    print(f"Wrote results to {result_dir}")


if __name__ == "__main__":
    main()
