#!/usr/bin/env python3
"""Experiment B: replace the final layer with PCA + logistic regression.

The trained network stays frozen. Its embeddings are compressed with PCA and a
class-balanced logistic regression is trained on the compressed version.

Three variants are reported for every group so the gain can be attributed:
- source:        the original network, unchanged (reference),
- head_no_pca:   logistic regression on the full embeddings (control),
- head_pca:      PCA followed by logistic regression (the experiment).

If head_pca beats head_no_pca, the gain comes from PCA. If both beat source
equally, the gain comes from re-fitting the last layer, not from PCA.

Components and regularization are chosen on the validation split only. The
test split is evaluated once per variant after selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model.config import load_config
from model.experiments import add_source_arguments, build_aggregate, write_json
from model.features import load_or_extract_features
from model.metrics import classification_metrics
from model.pca import fit_head, head_retained_variance, select_pca_head


EXPERIMENT = "pca_head"
DEFAULT_COMPONENTS = [8, 16, 32, 64, 128, 256, 512]
DEFAULT_C = [0.01, 0.1, 1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_arguments(parser)
    parser.add_argument("--experiment-name", default=EXPERIMENT, help="Change when re-running on another checkpoint")
    parser.add_argument("--components", nargs="+", type=int, default=DEFAULT_COMPONENTS)
    parser.add_argument("--C", nargs="+", type=float, default=DEFAULT_C, dest="regularization")
    return parser.parse_args()


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    bins = int(config["evaluation"]["calibration_bins"])
    groups = args.groups or config["groups"]

    variant_f1: dict[str, dict[str, float]] = {"source": {}, "head_no_pca": {}, "head_pca": {}}
    variant_val_f1: dict[str, dict[str, float]] = {"source": {}, "head_no_pca": {}, "head_pca": {}}
    for group in groups:
        data = load_or_extract_features(
            model_name=args.model,
            group=group,
            config=config,
            cache_dir=args.cache_dir,
            cache_meta_path=args.cache_meta,
            splits_meta_path=args.splits_meta,
            extract_root=args.extract_dir,
            checkpoint_root=args.checkpoint_dir,
            source_results_root=args.source_results_dir,
            features_root=args.features_dir,
            allow_checkpoint_mismatch=args.allow_checkpoint_mismatch,
        )
        classes = data["classes"]
        print(f"\n[{group}] searching {len(args.components) + 1} component settings x {len(args.regularization)} C values...")
        selection = select_pca_head(
            data["train_features"],
            data["train_labels"],
            data["val_features"],
            data["val_labels"],
            components_grid=[*args.components, None],
            regularization_grid=args.regularization,
            seed=seed,
        )

        results = {}
        for variant, choice in (("head_no_pca", selection["best_without_pca"]), ("head_pca", selection["best_with_pca"])):
            head = fit_head(data["train_features"], data["train_labels"], choice["n_components"], choice["C"], seed)
            results[variant] = {
                "n_components": choice["n_components"],
                "C": choice["C"],
                "retained_variance": head_retained_variance(head),
                "val_metrics": classification_metrics(data["val_labels"], head.predict_proba(data["val_features"]), classes, bins),
                "test_metrics": classification_metrics(data["test_labels"], head.predict_proba(data["test_features"]), classes, bins),
            }
        results["source"] = {
            "val_metrics": classification_metrics(data["val_labels"], softmax(data["val_logits"].astype(np.float64)), classes, bins),
            "test_metrics": data["source_test_metrics_recomputed"],
        }
        for variant, values in results.items():
            variant_f1[variant][group] = values["test_metrics"]["macro_f1"]
            variant_val_f1[variant][group] = values["val_metrics"]["macro_f1"]

        summary = {
            "experiment": args.experiment_name,
            "model": args.model,
            "group": group,
            "seed": seed,
            "classes": classes,
            "source_checkpoint_sha256": data["meta"]["checkpoint_sha256"],
            "source_results_dir": str(args.source_results_dir),
            "selection_rule": "highest validation macro F1; ties -> fewer components, then smaller C",
            "selection_trials": selection["trials"],
            "variants": results,
            # The experiment's headline numbers, in the same place the trainer
            # stores them, so compare_experiments.py can read every experiment alike.
            "test_metrics": results["head_pca"]["test_metrics"],
            "best_validation_macro_f1": results["head_pca"]["val_metrics"]["macro_f1"],
            "shared_config": config,
        }
        output_dir = Path(args.results_dir) / args.experiment_name / args.model / group / f"seed_{seed}"
        write_json(output_dir / "summary.json", summary)
        for variant in ("source", "head_no_pca", "head_pca"):
            extra = ""
            if variant == "head_pca":
                extra = f"  (k={results[variant]['n_components']}, C={results[variant]['C']}, keeps {results[variant]['retained_variance']:.1%} variance)"
            print(
                f"  {variant:<12} val macro F1 {results[variant]['val_metrics']['macro_f1']:.4f}   "
                f"test macro F1 {results[variant]['test_metrics']['macro_f1']:.4f}{extra}"
            )

    aggregate = build_aggregate(
        experiment=args.experiment_name,
        description="Frozen network; PCA-compressed embeddings + class-balanced logistic regression head",
        model=args.model,
        seed=seed,
        group_macro_f1=variant_f1["head_pca"],
        config=config,
        extra={
            "variants_test_macro_f1": variant_f1,
            "variants_val_macro_f1": variant_val_f1,
            "source_results_dir": str(args.source_results_dir),
        },
    )
    output = Path(args.results_dir) / args.experiment_name / args.model / "aggregate.json"
    write_json(output, aggregate)
    print(f"\nWrote aggregate results to {output}")


if __name__ == "__main__":
    main()
