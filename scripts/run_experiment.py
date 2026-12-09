#!/usr/bin/env python3
"""Retrain model with an experiment configuration, isolated from the baseline.

Same training loop as run_preliminary.py (trainer.run_group), but:
- --experiment is required and every output goes under results/experiments/<experiment>/,
- checkpoints go to <checkpoint-dir>/experiments/<experiment>/..., so the
  preliminary best_model.pt files can never be overwritten,
- the config must declare an "experiment" block naming what changed.

Example (PCA color augmentation):
    python scripts/run_experiment.py --experiment pca_color \
        --config configs/experiments/pca_color_augmentation.json \
        --model efficientnet_b0 --cache-dir ... --checkpoint-dir ...
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from model.config import load_config, smoke_test_config
from model.experiments import EXPERIMENTS_ROOT, ROOT, build_aggregate, write_json
from model.trainer import run_group


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, help="Short name, e.g. pca_color")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", default="efficientnet_b0", choices=["resnet18", "efficientnet_b0", "efficientnet_b3"])
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--cache-meta", default=ROOT / "notebooks/cache_224/cache_meta.json")
    parser.add_argument("--splits-meta", default=ROOT / "notebooks/preliminary_splits/splits_meta.json")
    parser.add_argument("--extract-dir", default="/content/mineral_cache")
    parser.add_argument("--results-dir", default=EXPERIMENTS_ROOT)
    parser.add_argument("--checkpoint-dir", required=True, help="Shared Drive checkpoints folder (experiments/<name>/ is appended)")
    parser.add_argument("--groups", nargs="+", choices=["high", "medium", "low"])
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    experiment_block = config.get("experiment")
    if not experiment_block or experiment_block.get("name") != args.experiment:
        raise ValueError(
            f"Config {args.config} must contain an 'experiment' block whose name is {args.experiment!r}"
        )
    if args.smoke_test:
        config = smoke_test_config(config)
    groups = args.groups or config["groups"]

    results_root = Path(args.results_dir) / args.experiment
    checkpoint_root = Path(args.checkpoint_dir) / "experiments" / args.experiment

    summaries = {}
    for group in groups:
        # A fresh copy per group: data-dependent settings (such as the PCA color
        # directions) are recorded per group and must not leak between groups.
        summaries[group] = run_group(
            model_name=args.model,
            group=group,
            config=deepcopy(config),
            cache_dir=args.cache_dir,
            cache_meta_path=args.cache_meta,
            splits_meta_path=args.splits_meta,
            extract_root=args.extract_dir,
            results_root=results_root,
            checkpoint_root=checkpoint_root,
        )

    group_f1 = {group: summary["test_metrics"]["macro_f1"] for group, summary in summaries.items()}
    aggregate = build_aggregate(
        experiment=args.experiment,
        description=experiment_block.get("description", ""),
        model=args.model,
        seed=int(config["seed"]),
        group_macro_f1=group_f1,
        config=config,
        extra={
            "changes_from_baseline": experiment_block.get("changes", []),
            "group_val_macro_f1": {group: summary["best_validation_macro_f1"] for group, summary in summaries.items()},
            "checkpoint_root": str(checkpoint_root),
            "smoke_test": bool(args.smoke_test),
        },
    )
    name = "aggregate_smoke.json" if args.smoke_test else "aggregate.json"
    output = results_root / args.model / name
    write_json(output, aggregate)
    print(f"Wrote aggregate results to {output}")


if __name__ == "__main__":
    main()
