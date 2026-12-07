#!/usr/bin/env python3
"""Build the experiment log: every experiment's gain over the frozen baseline.

Reads the preliminary baseline for one model and every
results/experiments/<experiment>/<model>/aggregate.json, then writes:

- results/experiments/<model>_ledger.json
- results/experiments/<model>_ledger.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from model.config import load_config
from model.experiments import BASELINE_ROOT, EXPERIMENTS_ROOT, ROOT, write_json
from model.metrics import priority_weighted_score


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="efficientnet_b0")
    parser.add_argument("--baseline-dir", default=BASELINE_ROOT)
    parser.add_argument("--experiments-dir", default=EXPERIMENTS_ROOT)
    parser.add_argument("--config", default=ROOT / "configs/preliminary_experiment.json")
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.01,
        help="Validation PWS gain needed to mark a change as 'helps' (smaller gains are within run-to-run noise)",
    )
    return parser.parse_args()


def group_rows(summaries: dict[str, dict], metrics_key=lambda summary: summary["test_metrics"]) -> dict[str, Any]:
    return {
        group: {
            "test_macro_f1": metrics_key(summary)["macro_f1"],
            "per_class_f1": {name: values["f1"] for name, values in metrics_key(summary)["per_class"].items()},
        }
        for group, summary in summaries.items()
    }


def make_row(name, description, groups, val_f1, weights) -> dict[str, Any]:
    test_f1 = {group: values["test_macro_f1"] for group, values in groups.items()}
    row = {"experiment": name, "description": description, "groups": groups, "val_macro_f1": val_f1, "test_macro_f1": test_f1}
    if set(test_f1) == set(weights):
        row["test_pws"] = priority_weighted_score(test_f1, weights)
    if set(val_f1) == set(weights):
        row["val_pws"] = priority_weighted_score(val_f1, weights)
    return row


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    weights = config["priority_weights"]
    groups = config["groups"]
    seed_dir = f"seed_{config['seed']}"

    baseline_summaries = {
        group: read_json(Path(args.baseline_dir) / args.model / group / seed_dir / "summary.json") for group in groups
    }
    rows = [
        make_row(
            "baseline",
            "Preliminary protocol 1.0 (frozen reference)",
            group_rows(baseline_summaries),
            {group: summary["best_validation_macro_f1"] for group, summary in baseline_summaries.items()},
            weights,
        )
    ]

    for aggregate_path in sorted(Path(args.experiments_dir).glob(f"*/{args.model}/aggregate.json")):
        aggregate = read_json(aggregate_path)
        folder = aggregate_path.parent
        summaries = {
            group: read_json(folder / group / seed_dir / "summary.json")
            for group in aggregate["groups_completed"]
            if (folder / group / seed_dir / "summary.json").is_file()
        }
        name = aggregate["experiment"]
        if any("variants" in summary for summary in summaries.values()):
            # PCA head runs also carry the no-PCA control. Listing it as its own
            # row shows how much of the gain is PCA versus the new classifier.
            rows.append(
                make_row(
                    f"{name}:control_no_pca",
                    "Frozen network + logistic regression on full embeddings (control, no PCA)",
                    group_rows(summaries, lambda summary: summary["variants"]["head_no_pca"]["test_metrics"]),
                    {g: s["variants"]["head_no_pca"]["val_metrics"]["macro_f1"] for g, s in summaries.items()},
                    weights,
                )
            )
        rows.append(
            make_row(
                name,
                aggregate.get("description", ""),
                group_rows(summaries),
                {group: summary["best_validation_macro_f1"] for group, summary in summaries.items()},
                weights,
            )
        )

    baseline = rows[0]
    for row in rows[1:]:
        row["delta_test_macro_f1"] = {
            group: row["test_macro_f1"][group] - baseline["test_macro_f1"][group] for group in row["test_macro_f1"]
        }
        row["delta_per_class_f1"] = {
            group: {
                name: row["groups"][group]["per_class_f1"][name] - baseline["groups"][group]["per_class_f1"][name]
                for name in row["groups"][group]["per_class_f1"]
            }
            for group in row["groups"]
        }
        if "val_pws" in row:
            row["delta_val_pws"] = row["val_pws"] - baseline["val_pws"]
            row["helps_on_validation"] = row["delta_val_pws"] >= args.min_gain
        if "test_pws" in row:
            row["delta_test_pws"] = row["test_pws"] - baseline["test_pws"]

    output_dir = Path(args.experiments_dir)
    write_json(output_dir / f"{args.model}_ledger.json", {"model": args.model, "min_gain": args.min_gain, "rows": rows})
    markdown = render_markdown(args.model, rows, groups, args.min_gain)
    (output_dir / f"{args.model}_ledger.md").write_text(markdown, encoding="utf-8")
    print(markdown)


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def render_markdown(model: str, rows: list[dict], groups: list[str], min_gain: float) -> str:
    lines = [
        f"# Experiment ledger: {model}",
        "",
        "Generated by `scripts/compare_experiments.py`. Decide using the validation columns; "
        f"a change \"helps\" when validation PWS improves by at least {min_gain:.2f}.",
        "",
        "## Summary",
        "",
        "| Experiment | " + " | ".join(f"{g} test F1" for g in groups) + " | Test PWS | Δ test PWS | Val PWS | Δ val PWS | Helps? |",
        "|---" * (len(groups) + 6) + "|",
    ]
    for row in rows:
        cells = [row["experiment"]]
        for group in groups:
            value = row["test_macro_f1"].get(group)
            delta = row.get("delta_test_macro_f1", {}).get(group)
            cells.append(_fmt(value) + (f" ({_fmt(delta, True)})" if delta is not None else ""))
        cells += [
            _fmt(row.get("test_pws")),
            _fmt(row.get("delta_test_pws"), True),
            _fmt(row.get("val_pws")),
            _fmt(row.get("delta_val_pws"), True),
            {True: "yes", False: "no"}.get(row.get("helps_on_validation"), "reference"),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Per-class test F1 change vs. baseline", ""]
    for group in groups:
        classes = list(rows[0]["groups"][group]["per_class_f1"])
        lines += [f"### {group}", "", "| Experiment | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|"]
        lines.append("| baseline (F1) | " + " | ".join(_fmt(rows[0]["groups"][group]["per_class_f1"][c]) for c in classes) + " |")
        for row in rows[1:]:
            if group in row.get("delta_per_class_f1", {}):
                deltas = row["delta_per_class_f1"][group]
                lines.append(f"| {row['experiment']} | " + " | ".join(_fmt(deltas[c], True) for c in classes) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
