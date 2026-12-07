"""Shared bookkeeping for post-preliminary experiments.

Every experiment writes the same aggregate.json layout so compare_experiments.py
can line them up against the frozen preliminary baseline:

results/experiments/<experiment>/<model>/
├── aggregate.json
└── <group>/seed_42/summary.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from .metrics import priority_weighted_score


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = ROOT / "results/experiments"
BASELINE_ROOT = ROOT / "results/preliminary"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments for experiments that reuse an existing trained checkpoint."""
    parser.add_argument("--model", default="efficientnet_b0", choices=["resnet18", "efficientnet_b0", "efficientnet_b3"])
    parser.add_argument("--cache-dir", required=True, help="Drive folder containing the <group>_224.zip archives")
    parser.add_argument("--cache-meta", default=ROOT / "notebooks/cache_224/cache_meta.json")
    parser.add_argument("--splits-meta", default=ROOT / "notebooks/preliminary_splits/splits_meta.json")
    parser.add_argument("--config", default=ROOT / "configs/preliminary_experiment.json")
    parser.add_argument("--extract-dir", default="/content/mineral_cache")
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Drive folder holding <model>/<group>/seed_42/best_model.pt of the network to analyze",
    )
    parser.add_argument(
        "--source-results-dir",
        default=BASELINE_ROOT,
        help="Results folder of the run that produced those checkpoints (default: the preliminary baseline)",
    )
    parser.add_argument(
        "--features-dir",
        required=True,
        help="Drive folder used to cache extracted embeddings between experiments",
    )
    parser.add_argument("--results-dir", default=EXPERIMENTS_ROOT)
    parser.add_argument("--groups", nargs="+", choices=["high", "medium", "low"])
    parser.add_argument(
        "--allow-checkpoint-mismatch",
        action="store_true",
        help="Continue even if the checkpoint hash differs from the source summary (not for official results)",
    )


def build_aggregate(
    *,
    experiment: str,
    description: str,
    model: str,
    seed: int,
    group_macro_f1: dict[str, float],
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {
        "experiment": experiment,
        "description": description,
        "model": model,
        "seed": seed,
        "groups_completed": list(group_macro_f1),
        "group_macro_f1": group_macro_f1,
    }
    if set(group_macro_f1) == set(config["groups"]):
        aggregate["priority_weighted_score"] = priority_weighted_score(group_macro_f1, config["priority_weights"])
        aggregate["cross_group_macro_f1_standard_deviation"] = statistics.pstdev(group_macro_f1.values())
    if extra:
        aggregate.update(extra)
    return aggregate
