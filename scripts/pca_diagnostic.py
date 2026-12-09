#!/usr/bin/env python3
"""Experiment A: PCA diagnostic of a trained model's embeddings (no retraining).

For each group this script:
1. extracts the 1280-number embedding of every image from the best checkpoint,
2. fits PCA on the training embeddings,
3. reports how many components hold 80/90/95/99% of the variance,
4. measures which minerals overlap (nearest-neighbor purity on validation images),
5. saves two figures: a PC1-vs-PC2 scatter and the cumulative variance curve.

Changes nothing about the model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model.config import load_config
from model.experiments import add_source_arguments, write_json
from model.features import load_or_extract_features
from model.pca import class_separability, components_for_variance, fit_embedding_pca


EXPERIMENT = "pca_diagnostic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_arguments(parser)
    parser.add_argument("--neighbor-components", type=int, default=50, help="PCA components used for the overlap measure")
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args()


def save_figures(output_dir: Path, group: str, classes, projected_val, val_labels, explained_ratio) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    for label, name in enumerate(classes):
        points = projected_val[val_labels == label]
        axis.scatter(points[:, 0], points[:, 1], s=6, alpha=0.5, label=name)
    axis.set_xlabel(f"PC1 ({explained_ratio[0]:.1%} of variance)")
    axis.set_ylabel(f"PC2 ({explained_ratio[1]:.1%} of variance)")
    axis.set_title(f"{group} group: validation embeddings, first two components")
    axis.legend(markerscale=3, frameon=False)
    figure.tight_layout()
    scatter_path = output_dir / "pca_scatter_val.png"
    figure.savefig(scatter_path, dpi=150)
    plt.close(figure)
    written.append(scatter_path.name)

    figure, axis = plt.subplots(figsize=(6.5, 4))
    cumulative = np.cumsum(explained_ratio)
    axis.plot(np.arange(1, len(cumulative) + 1), cumulative)
    for threshold in (0.90, 0.95):
        axis.axhline(threshold, linestyle="--", linewidth=0.8, color="gray")
    axis.set_xscale("log")
    axis.set_xlabel("Number of components (log scale)")
    axis.set_ylabel("Cumulative share of variance")
    axis.set_title(f"{group} group: variance kept by PCA")
    figure.tight_layout()
    variance_path = output_dir / "pca_cumulative_variance.png"
    figure.savefig(variance_path, dpi=150)
    plt.close(figure)
    written.append(variance_path.name)
    return written


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    groups = args.groups or config["groups"]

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
        pipeline = fit_embedding_pca(data["train_features"], seed)
        pca = pipeline.named_steps["pca"]
        explained = pca.explained_variance_ratio_
        projected_train = pipeline.transform(data["train_features"])
        projected_val = pipeline.transform(data["val_features"])

        k = min(args.neighbor_components, projected_train.shape[1])
        separability = class_separability(
            projected_train[:, :k],
            data["train_labels"],
            projected_val[:, :k],
            data["val_labels"],
            classes,
            n_neighbors=args.neighbors,
        )
        source_metrics = data["source_summary"]["test_metrics"]

        output_dir = Path(args.results_dir) / EXPERIMENT / args.model / group / f"seed_{seed}"
        figures = [] if args.no_figures else save_figures(output_dir, group, classes, projected_val, data["val_labels"], explained)
        summary = {
            "experiment": EXPERIMENT,
            "model": args.model,
            "group": group,
            "seed": seed,
            "classes": classes,
            "source_checkpoint_sha256": data["meta"]["checkpoint_sha256"],
            "source_results_dir": str(args.source_results_dir),
            "embedding_size": data["meta"]["embedding_size"],
            "components_for_variance": components_for_variance(explained),
            "explained_variance_ratio_first_20": explained[:20].tolist(),
            "overlap_measured_in_components": k,
            "separability_val": separability,
            # Side by side with the overlap numbers so the report can connect
            # "these classes overlap in embedding space" to "these get confused".
            "source_test_per_class_f1": {name: values["f1"] for name, values in source_metrics["per_class"].items()},
            "source_test_confusion_matrix": source_metrics["confusion_matrix"],
            "source_macro_f1_recomputation_difference": data["source_macro_f1_difference"],
            "figures": figures,
        }
        write_json(output_dir / "summary.json", summary)

        print(f"\n[{group}] components for 90% / 95% variance: "
              f"{summary['components_for_variance']['0.90']} / {summary['components_for_variance']['0.95']}")
        for name, values in separability["per_class"].items():
            print(
                f"  {name:<14} neighbor purity {values['neighbor_purity']:.2f}  "
                f"overlaps most with {values['most_overlapping_class']} ({values['overlap_share']:.2f})"
            )
        print(f"  wrote {output_dir}")


if __name__ == "__main__":
    main()
